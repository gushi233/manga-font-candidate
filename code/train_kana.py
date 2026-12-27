"""Train the KANA font embedder (FontNetV3 backbone, init from V3.1) on the kana font library.

IMPORTANT design (per user): the model is a FEATURE EXTRACTOR; recognition = embedding + cosine
search against a prototype library built from clean renders. The cosine classifier over the
115 design-group classes is ONLY a training proxy. At inference the prototypes are the library,
so new fonts can be added by rendering clean glyphs and appending prototypes (no retraining).

Selection metric: kana_val prototype retrieval Top-1 (degraded tiny kana -> clean prototypes).

Outputs: lyrics_font_v3/models_kana/<run_name>/{best_model.pt,last_model.pt,history.json,run_meta.json}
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
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402
from train_v3 import gpu_augment, rank_metrics, build_prototypes  # noqa: E402

INIT_CKPT = HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt"


def load_mm(name):
    p = CACHE / f"{name}.npy"
    n = p.stat().st_size // (96 * 96)
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(n, 96, 96))


@torch.inference_mode()
def embed_batches(model, arr, device, bs=512, amp=True):
    model.eval()
    embs, logits = [], []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            e, l = model(x)
        embs.append(e.float().cpu()); logits.append(l.float().cpu())
    return torch.cat(embs), torch.cat(logits)


def gpu_augment_kana(x: torch.Tensor):
    """train_v3.gpu_augment + ink dilation/erosion (simulates scan ink spread / thinning on tiny glyphs)."""
    x = gpu_augment(x)
    B = x.shape[0]
    r = torch.rand(B, device=x.device)
    dil = (r < 0.25).view(B, 1, 1, 1)
    ero = ((r >= 0.25) & (r < 0.40)).view(B, 1, 1, 1)
    if dil.any():
        xd = F.max_pool2d(x, 3, stride=1, padding=1)
        x = torch.where(dil, xd, x)
    if ero.any():
        xe = -F.max_pool2d(-x, 3, stride=1, padding=1)
        x = torch.where(ero, xe, x)
    return x.clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="kana_r1")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=69000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--source-weights", default="kana_tiny=0.7,kana_clean=0.3")
    ap.add_argument("--init-from", default=str(INIT_CKPT))
    ap.add_argument("--out-root", type=Path, default=HERE / "models_kana")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--ink-augment", action="store_true")
    ap.add_argument("--exclude-classes", default="", help="comma-separated class postscripts held out from training (open-set test)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(args.threads)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name
    out_dir.mkdir(parents=True, exist_ok=False)

    kc = json.loads((HERE / "kana_classes.json").read_text(encoding="utf-8"))
    classes = kc["classes"]; n_classes = len(classes)
    slot2ps = {c["slot"]: c["postscript"] for c in classes}
    exclude_ps = {s.strip() for s in args.exclude_classes.split(",") if s.strip()}
    excluded_slots = {c["slot"] for c in classes if c["postscript"] in exclude_ps}
    assert len(excluded_slots) == len(exclude_ps), (exclude_ps, excluded_slots)
    train_slots = [c["slot"] for c in classes if c["slot"] not in excluded_slots]
    print(f"train classes={len(train_slots)} held-out={sorted(exclude_ps)}", flush=True)

    # ---------------- assemble training arrays ----------------
    src_w = {}
    for part in args.source_weights.split(","):
        k, v = part.split("="); src_w[k.strip()] = float(v)
    src_names = list(src_w.keys())
    assert abs(sum(src_w.values()) - 1.0) < 1e-6
    arrays = {}; labels = {}; offsets = {}; total = 0
    for s in src_names:
        arrays[s] = load_mm(s)
        labels[s] = np.load(CACHE / f"{s}_labels.npy").astype(np.int16)
        offsets[s] = (total, total + len(arrays[s])); total += len(arrays[s])
    all_labels = np.concatenate([labels[s] for s in src_names])

    def get_batch(gidx):
        out = np.empty((len(gidx), 96, 96), dtype=np.uint8)
        for s in src_names:
            lo, hi = offsets[s]
            m = (gidx >= lo) & (gidx < hi)
            if m.any():
                out[m] = arrays[s][gidx[m] - lo]
        return out

    rows_by_src = {}
    for s in src_names:
        lo, _ = offsets[s]; lab = labels[s]
        rows_by_src[s] = [lo + np.where(lab == c)[0] for c in range(n_classes)]
    counts = {s: [len(rows_by_src[s][c]) for c in range(n_classes)] for s in src_names}
    print("sources", {s: len(arrays[s]) for s in src_names}, "classes", n_classes, "per-class rows",
          {s: (min(counts[s]), int(np.median(counts[s])), max(counts[s])) for s in src_names}, flush=True)

    # ---------------- eval sets + prototype pool ----------------
    clean_arr = load_mm("kana_clean"); clean_y = torch.tensor(np.load(CACHE / "kana_clean_labels.npy").astype(np.int64))
    val_arr = load_mm("kana_val"); val_y = torch.tensor(np.load(CACHE / "kana_val_labels.npy").astype(np.int64))
    print("clean pool", clean_arr.shape, "val", val_arr.shape, flush=True)

    # ---------------- model ----------------
    model_config = {"arch": "fontnet_v3", "embedding_dim": 256, "image_size": 96, "width": args.width, "dropout": 0.1}
    model = build_model(model_config, n_classes).to(device)
    init_info = ""
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in ck0["state_dict"].items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not m.startswith("classifier.")]
        assert not missing, missing
        assert not [u for u in unexpected if not u.startswith("classifier.")], unexpected
        init_info = args.init_from
        print("backbone initialized from", args.init_from, "| new classifier head for", n_classes, "classes", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print("model params", n_params, flush=True)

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
    per_class = args.samples_per_epoch // len(train_slots)
    meta_info = {
        "run_name": args.run_name, "args": vars(args) | {"out_root": str(args.out_root), "init_from": init_info},
        "params": n_params, "n_classes": n_classes, "kana_classes": "kana_classes.json",
        "sources": {s: len(arrays[s]) for s in src_names}, "total_train": total,
        "model_config": model_config, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    tr_cols = torch.tensor(train_slots, dtype=torch.long)
    col_of = {s: k for k, s in enumerate(train_slots)}

    @torch.inference_mode()
    def evaluate():
        t0 = time.time()
        ce, _ = embed_batches(model, clean_arr, device)
        proto, _ = build_prototypes(ce, clean_y, n_classes)
        ve, vl = embed_batches(model, val_arr, device)
        sp = ve @ proto.T
        rows = torch.isin(val_y, tr_cols)
        ytr = torch.tensor([col_of[int(s)] for s in val_y[rows]], dtype=torch.long)
        ev = {"val_logits": rank_metrics(vl[rows][:, tr_cols], ytr),
              "val_proto": rank_metrics(sp[rows][:, tr_cols], ytr)}
        # local vs external classes (closed-set, train classes only)
        for name, src in (("local93", "local93"), ("external", "external")):
            idx = torch.tensor([c["slot"] for c in classes if c["source"] == src and c["slot"] not in excluded_slots], dtype=torch.long)
            m = torch.isin(val_y, idx)
            if m.any():
                ym = torch.tensor([col_of[int(s)] for s in val_y[m]], dtype=torch.long)
                ev[f"val_proto_{name}"] = rank_metrics(sp[m][:, tr_cols], ym)
                ev[f"val_logits_{name}"] = rank_metrics(vl[m][:, tr_cols], ym)
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto, ev

    def save_ckpt(path, epoch, proto, ev):
        md = {"run_name": args.run_name, "arch": "fontnet_v3", "trained_on": src_names,
              "preprocessing": "review_preprocess.preprocess_web_image (aligned_desp)",
              "selection": "kana_val_proto_top1", "kana_val_proto": ev["val_proto"], "kana_val_logits": ev["val_logits"],
              "excluded_classes": sorted(exclude_ps),
              "inference": "embed query kana glyphs -> cosine vs clean-render prototypes (library search)"}
        torch.save({
            "state_dict": model.state_dict(), "kana_classes": classes, "class_to_slot": {c["postscript"]: c["slot"] for c in classes},
            "model_config": model_config, "epoch": epoch, "metadata": md,
            "prototypes": proto.numpy().astype(np.float32),
            "prototype_meta": {"source": "kana_clean: every library font x every supported kana char, clean 128px render, aligned_desp",
                               "class": "design group (identical kana designs share one class)"},
        }, path)

    history = []; best = -1.0; best_epoch = 0; gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        idx_parts = []
        for c in train_slots:
            remaining = per_class
            for si, s in enumerate(src_names):
                k = remaining if si == len(src_names) - 1 else int(round(per_class * src_w.get(s, 0.0)))
                k = max(0, min(k, remaining)); remaining -= k
                if k > 0:
                    rc = rows_by_src[s][c]
                    idx_parts.append(rng.choice(rc, size=k, replace=len(rc) < k))
        epoch_idx = np.concatenate(idx_parts); rng.shuffle(epoch_idx)
        t_ep = time.time(); loss_sum = 0.0; acc_sum = 0; n_sum = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups:
                g["lr"] = lr
            bidx = epoch_idx[step * args.batch_size:(step + 1) * args.batch_size]
            xb = torch.from_numpy(get_batch(bidx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(all_labels[bidx].astype(np.int64)).to(device, non_blocking=True)
            if not args.no_augment:
                xb = gpu_augment_kana(xb) if args.ink_augment else gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            gstep += 1
            loss_sum += float(loss.detach()) * len(yb); acc_sum += int((logits.detach().argmax(1) == yb).sum()); n_sum += len(yb)
            if (step + 1) % 50 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} loss {loss_sum/n_sum:.4f} acc {acc_sum/n_sum*100:.2f}% lr {lr:.2e} elapsed {time.time()-t_ep:.1f}s", flush=True)
        proto, ev = evaluate()
        vp = ev["val_proto"]; vl = ev["val_logits"]
        row = {"epoch": epoch, "loss": loss_sum / max(1, n_sum), "train_acc": acc_sum / max(1, n_sum), "lr": lr,
               "train_seconds": round(time.time() - t_ep, 1), "val_proto": vp, "val_logits": vl,
               "val_proto_local93": ev.get("val_proto_local93"), "val_proto_external": ev.get("val_proto_external"),
               "eval_seconds": ev["eval_seconds"]}
        print(f"EVAL epoch {epoch}: val_proto {vp['top1']*100:.2f}/{vp['top3']*100:.2f}/{vp['top10']*100:.2f} | val_logits {vl['top1']*100:.2f}/{vl['top3']*100:.2f}/{vl['top10']*100:.2f}"
              + (f" | local {ev['val_proto_local93']['top1']*100:.2f} ext {ev['val_proto_external']['top1']*100:.2f}" if "val_proto_external" in ev else "")
              + f" ({ev['eval_seconds']}s)", flush=True)
        save_ckpt(out_dir / "last_model.pt", epoch, proto, ev)
        score = vp["top1"]
        if score > best:
            best = score; best_epoch = epoch; row["best"] = True
            save_ckpt(out_dir / "best_model.pt", epoch, proto, ev)
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    (out_dir / "summary.json").write_text(json.dumps({
        "run_name": args.run_name, "best_val_proto_top1": best, "best_epoch": best_epoch, "last": history[-1],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("KANA_TRAIN_DONE", args.run_name, "best_val_proto_top1", round(best * 100, 2), "best_epoch", best_epoch, flush=True)


if __name__ == "__main__":
    main()
