"""Train FontNetV3 / FontEmbedder on aligned_desp glyph caches and select on the dev lyrics set.

Target metric: 93-class font ranking on dev framework glyphs (Top-1 / Top-3 / Top-10), both
cosine-classifier logits and embedding cosine to clean empirical prototypes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
CACHE = HERE / "cache"
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402


def load_mm(name: str) -> np.memmap:
    p = CACHE / f"{name}.npy"
    n = p.stat().st_size // (96 * 96)
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(n, 96, 96))


def read_meta(name: str):
    with (CACHE / f"{name}_meta.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rank_metrics(scores: torch.Tensor, y: torch.Tensor):
    order = scores.argsort(dim=1, descending=True)
    rank = (order == y[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    n = len(y)
    return {
        "n": int(n),
        "top1": float((rank <= 1).float().mean()),
        "top3": float((rank <= 3).float().mean()),
        "top10": float((rank <= 10).float().mean()),
        "mean_rank": float(rank.float().mean()),
    }


@torch.inference_mode()
def embed_batches(model, arr: np.ndarray, device, bs: int = 512, amp: bool = True):
    model.eval()
    embs, logits = [], []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            e, l = model(x)
        embs.append(e.float().cpu())
        logits.append(l.float().cpu())
    return torch.cat(embs), torch.cat(logits)


def build_prototypes(embs: torch.Tensor, labels: torch.Tensor, n_classes: int):
    d = embs.shape[1]
    sums = torch.zeros(n_classes, d)
    cnt = torch.zeros(n_classes)
    sums.index_add_(0, labels, embs)
    cnt.index_add_(0, labels, torch.ones(len(labels)))
    return F.normalize(sums / cnt[:, None].clamp_min(1), dim=1), cnt


def gpu_augment(x: torch.Tensor):
    """Light GPU augmentation on ink=1/bg=0 96x96 tensors."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * (3.0 * math.pi / 180.0)
    scale = 1.0 + (torch.rand(B, device=dev) * 2 - 1) * 0.08
    tx = (torch.rand(B, device=dev) * 2 - 1) * (2.5 / 48.0)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (2.5 / 48.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos / scale
    theta[:, 0, 1] = -sin / scale
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin / scale
    theta[:, 1, 1] = cos / scale
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # gamma / contrast jitter
    m = torch.rand(B, 1, 1, 1, device=dev) < 0.3
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.25)
    gamma = torch.where(m, g, torch.ones_like(g))
    x = x.clamp(0, 1).pow(gamma)
    # additive noise
    m2 = torch.rand(B, 1, 1, 1, device=dev) < 0.2
    x = torch.where(m2, (x + torch.randn_like(x) * 0.04).clamp(0, 1), x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--arch", default="fontnet_v3", choices=["fontnet_v3", "font_embedder"])
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples-per-epoch", type=int, default=372000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--sources", default="uta,yw,lyrics")
    ap.add_argument("--source-weights", default="", help="e.g. uta=0.25,yw=0.05,lyrics=0.22,uta_extra=0.08,tiny=0.40")
    ap.add_argument("--tiny-val", action="store_true")
    ap.add_argument("--select-on", choices=["dev_proto", "tiny_logits"], default="dev_proto")
    ap.add_argument("--guard-dev-proto", type=float, default=0.0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--out-root", type=Path, default=HERE / "models_v3")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--proto-per-class", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-epochs", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(args.threads)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name
    out_dir.mkdir(parents=True, exist_ok=False)

    uta_ck = torch.load(PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt", map_location="cpu", weights_only=False)
    font_names = list(uta_ck["font_names"]); c2i = {n: i for i, n in enumerate(font_names)}
    n_classes = len(font_names)

    # ---------------- assemble training arrays ----------------
    src_names = [s.strip() for s in args.sources.split(",") if s.strip()]
    arrays = {}; labels_by_src = {}; metas = {}
    for s in src_names:
        if s == "uta":
            arrays[s] = load_mm("uta_train"); metas[s] = read_meta("uta_train")
        elif s == "yw":
            arrays[s] = load_mm("yw_train"); metas[s] = read_meta("yw_train")
        elif s == "lyrics":
            arrays[s] = load_mm("lyrics_train"); metas[s] = read_meta("lyrics_train")
        elif s == "uta_extra":
            arrays[s] = load_mm("uta_extra"); metas[s] = read_meta("uta_extra")
        elif s == "tiny":
            arrays[s] = load_mm("tiny_train"); metas[s] = read_meta("tiny_train")
        else:
            raise ValueError(s)
        labels_by_src[s] = np.array([int(r["slot"]) for r in metas[s]], dtype=np.int16)
    offsets = {}; total = 0
    for s in src_names:
        offsets[s] = (total, total + len(arrays[s])); total += len(arrays[s])
    all_labels = np.concatenate([labels_by_src[s] for s in src_names])

    def get_batch(global_idx: np.ndarray):
        # gather across sources
        out = np.empty((len(global_idx), 96, 96), dtype=np.uint8)
        for s in src_names:
            lo, hi = offsets[s]
            m = (global_idx >= lo) & (global_idx < hi)
            if m.any():
                out[m] = arrays[s][global_idx[m] - lo]
        return out

    class_rows = [np.where(all_labels == c)[0] for c in range(n_classes)]
    class_counts = [len(x) for x in class_rows]
    src_weights = {}
    if args.source_weights:
        for part in args.source_weights.split(","):
            k, v = part.split("="); src_weights[k.strip()] = float(v)
        assert abs(sum(src_weights.values()) - 1.0) < 1e-6, src_weights
        assert set(src_weights) <= set(src_names), (src_weights, src_names)
    class_rows_by_src = {}
    for s in src_names:
        lo, _ = offsets[s]; lab = labels_by_src[s]
        class_rows_by_src[s] = [lo + np.where(lab == c)[0] for c in range(n_classes)]
    print("sources", {s: len(arrays[s]) for s in src_names}, "total", total, "weights", src_weights, "per-class min/med/max", min(class_counts), int(np.median(class_counts)), max(class_counts), flush=True)

    # clean prototype pool: per class, up to proto_per_class clean samples (balanced across sources)
    proto_idx = []; proto_y = []
    for c in range(n_classes):
        picked = []
        for s, kinds in (("lyrics", {"clean128"}), ("uta", {"clean"}), ("yw", {None})):
            if s not in src_names:
                continue
            lo, _ = offsets[s]
            cand = [lo + i for i, r in enumerate(metas[s]) if int(r["slot"]) == c and (kinds == {None} or r.get("kind", r.get("variant")) in kinds)]
            take = min(len(cand), args.proto_per_class // 3 + 1)
            if take:
                sel = np.random.default_rng(12345 + c * 17 + len(s)).choice(len(cand), size=take, replace=False)
                picked.extend(cand[j] for j in sel)
        proto_idx.extend(picked); proto_y.extend([c] * len(picked))
    proto_idx = np.array(proto_idx, dtype=np.int64); proto_y_t = torch.tensor(proto_y, dtype=torch.long)
    proto_arr = get_batch(proto_idx)
    print("proto pool", proto_arr.shape, flush=True)

    # ---------------- eval sets ----------------
    dev_arr = np.load(CACHE / "dev_framework.npy"); dev_y = torch.tensor(np.load(CACHE / "dev_framework_labels.npy").astype(np.int64))
    uta_val_arr = load_mm("uta_val_clean"); uta_val_y = torch.tensor(np.load(CACHE / "uta_val_clean_labels.npy").astype(np.int64))
    tiny_val_arr = load_mm("tiny_val") if args.tiny_val else None
    tiny_val_y = torch.tensor(np.load(CACHE / "tiny_val_labels.npy").astype(np.int64)) if args.tiny_val else None
    print("dev", dev_arr.shape, "uta_val", uta_val_arr.shape, "tiny_val", None if tiny_val_arr is None else tiny_val_arr.shape, flush=True)

    # ---------------- model ----------------
    model_config = {"arch": args.arch, "embedding_dim": args.embedding_dim, "image_size": 96,
                    "width": args.width, "dropout": args.dropout}
    model = build_model(model_config, n_classes).to(device)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"], strict=True)
        print("initialized from", args.init_from, flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print("model", args.arch, "params", n_params, flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = args.samples_per_epoch // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, t)))

    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(args.seed)
    per_class = args.samples_per_epoch // n_classes
    history = []; best = -1.0; best_epoch = 0
    meta_info = {
        "run_name": args.run_name, "args": vars(args) | {"out_root": str(args.out_root)},
        "params": n_params, "sources": {s: len(arrays[s]) for s in src_names}, "total_train": total,
        "font_names": font_names, "model_config": model_config, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    @torch.inference_mode()
    def evaluate(epoch, tag=""):
        t0 = time.time()
        pe, _ = embed_batches(model, proto_arr, device)
        proto, cnt = build_prototypes(pe, proto_y_t, n_classes)
        de, dl = embed_batches(model, dev_arr, device)
        dev_logits = rank_metrics(dl, dev_y)
        dev_proto = rank_metrics(de @ proto.T, dev_y)
        ue, ul = embed_batches(model, uta_val_arr, device)
        uta_proto = rank_metrics(ue @ proto.T, uta_val_y)
        uta_logits = rank_metrics(ul, uta_val_y)
        ev = {"epoch": epoch, "dev_logits": dev_logits, "dev_proto": dev_proto,
              "uta_val_proto": uta_proto, "uta_val_logits": uta_logits}
        if tiny_val_arr is not None:
            te, tl = embed_batches(model, tiny_val_arr, device)
            ev["tiny_logits"] = rank_metrics(tl, tiny_val_y)
            ev["tiny_proto"] = rank_metrics(te @ proto.T, tiny_val_y)
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto, ev

    def save_ckpt(path, epoch, proto, ev):
        md = {"run_name": args.run_name, "arch": args.arch, "trained_on": src_names,
              "preprocessing": "review_preprocess.preprocess_web_image (aligned_desp)",
              "selection": args.select_on, "dev_metrics": ev["dev_proto"],
              "dev_logits": ev["dev_logits"], "uta_val_proto": ev["uta_val_proto"]}
        if "tiny_logits" in ev:
            md["tiny_val_logits"] = ev["tiny_logits"]; md["tiny_val_proto"] = ev["tiny_proto"]
        torch.save({
            "state_dict": model.state_dict(), "font_names": font_names, "class_to_id": c2i,
            "model_config": model_config, "epoch": epoch,
            "metadata": md,
            "prototypes": proto.numpy().astype(np.float32),
            "prototype_meta": {"source": "clean training glyphs (lyrics clean128 + uta clean + youwang train), aligned_desp",
                               "per_class_target": args.proto_per_class},
        }, path)

    gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # balanced per-class sample indices
        idx_parts = []
        if src_weights:
            for c in range(n_classes):
                remaining = per_class
                for si, s in enumerate(src_names):
                    if si == len(src_names) - 1:
                        k = remaining
                    else:
                        k = int(round(per_class * src_weights.get(s, 0.0)))
                    k = max(0, min(k, remaining)); remaining -= k
                    if k > 0:
                        rc = class_rows_by_src[s][c]
                        if len(rc) == 0:
                            raise RuntimeError(f"no rows for source {s} class {c}")
                        idx_parts.append(rng.choice(rc, size=k, replace=len(rc) < k))
        else:
            for c in range(n_classes):
                rows_c = class_rows[c]
                idx_parts.append(rng.choice(rows_c, size=per_class, replace=len(rows_c) < per_class))
        epoch_idx = np.concatenate(idx_parts)
        rng.shuffle(epoch_idx)
        t_ep = time.time(); loss_sum = 0.0; acc_sum = 0; n_sum = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups:
                g["lr"] = lr
            batch_idx = epoch_idx[step * args.batch_size:(step + 1) * args.batch_size]
            xb = torch.from_numpy(get_batch(batch_idx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(all_labels[batch_idx].astype(np.int64)).to(device, non_blocking=True)
            if not args.no_augment:
                xb = gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            gstep += 1
            loss_sum += float(loss.detach()) * len(yb)
            acc_sum += int((logits.detach().argmax(1) == yb).sum())
            n_sum += len(yb)
            if (step + 1) % 200 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} loss {loss_sum/n_sum:.4f} acc {acc_sum/n_sum*100:.2f}% lr {lr:.2e} elapsed {time.time()-t_ep:.1f}s", flush=True)
            if args.max_steps and gstep >= args.max_steps:
                break
        row = {"epoch": epoch, "loss": loss_sum / max(1, n_sum), "train_acc": acc_sum / max(1, n_sum),
               "lr": lr, "train_seconds": round(time.time() - t_ep, 1)}
        if epoch % args.eval_every == 0 or epoch == args.epochs or (args.max_steps and gstep >= args.max_steps):
            proto, ev = evaluate(epoch)
            keys = ["dev_logits", "dev_proto", "uta_val_proto", "uta_val_logits"] + (["tiny_logits", "tiny_proto"] if "tiny_logits" in ev else [])
            row.update({k: ev[k] for k in keys + ["eval_seconds"]})
            score = ev["tiny_logits"]["top1"] if (args.select_on == "tiny_logits" and "tiny_logits" in ev) else ev["dev_proto"]["top1"]
            row["score"] = score
            row["score_dev_proto_top1"] = ev["dev_proto"]["top1"]
            extra = ""
            if "tiny_logits" in ev:
                extra = f" | tiny_logits {ev['tiny_logits']['top1']*100:.2f}/{ev['tiny_logits']['top3']*100:.2f}/{ev['tiny_logits']['top10']*100:.2f} tiny_proto {ev['tiny_proto']['top1']*100:.2f}"
            print(f"EVAL epoch {epoch}: dev_logits {ev['dev_logits']['top1']*100:.2f}/{ev['dev_logits']['top3']*100:.2f}/{ev['dev_logits']['top10']*100:.2f} | "
                  f"dev_proto {ev['dev_proto']['top1']*100:.2f}/{ev['dev_proto']['top3']*100:.2f}/{ev['dev_proto']['top10']*100:.2f} | "
                  f"uta_val_proto {ev['uta_val_proto']['top1']*100:.2f}/{ev['uta_val_proto']['top3']*100:.2f}/{ev['uta_val_proto']['top10']*100:.2f}{extra} ({ev['eval_seconds']}s)", flush=True)
            save_ckpt(out_dir / "last_model.pt", epoch, proto, ev)
            if args.save_epochs:
                save_ckpt(out_dir / f"epoch_{epoch:02d}.pt", epoch, proto, ev)
            guard_ok = ev["dev_proto"]["top1"] >= args.guard_dev_proto
            if score > best and guard_ok:
                best = score; best_epoch = epoch
                save_ckpt(out_dir / "best_model.pt", epoch, proto, ev)
                row["best"] = True
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.max_steps and gstep >= args.max_steps:
            break

    summary = {"run_name": args.run_name, "best_dev_proto_top1": best, "best_epoch": best_epoch,
               "final": {k: history[-1].get(k) for k in ("dev_logits", "dev_proto", "uta_val_proto", "uta_val_logits")},
               "elapsed_seconds": round(time.time() - float(0), 1)}
    (out_dir / "summary.json").write_text(json.dumps({"best_dev_proto_top1": best, "best_epoch": best_epoch, "last": history[-1]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAIN_DONE", args.run_name, "select_on", args.select_on, "best", round(best * 100, 2), "best_epoch", best_epoch, flush=True)


if __name__ == "__main__":
    main()
