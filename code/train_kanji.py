"""Scheme B (kanji half): distill V3.1 into a compact KANJI-ONLY single-head model (FontNetV3 width 32).

  data    : only kanji glyph rows from existing caches (uta_train, yw_train, lyrics_train, uta_extra, tiny_train)
  teacher : V3.1 logits (soft labels, T=2, alpha=0.5)
  per-epoch validation: dev_framework / tiny_val / uta_val_clean kanji subsets (logits & prototype Top-1/3/10)
  only best epoch checkpoint is kept (failed epochs discarded)

Outputs: lyrics_font_v3/models_kanji/<run_name>/{best_model.pt, history.json, run_meta.json, summary.json}
"""
from __future__ import annotations

import argparse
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
from train_dual import (Pool, sample_epoch, materialize_kanji_proto, is_kanji, load_mm, read_meta,  # noqa: E402
                        V31_CKPT, UTA_CKPT, SameCharWeightSampler)
from weight_loss import WeightHierarchy, supcon_loss  # noqa: E402


@torch.inference_mode()
def embed_single(model, arr, bs=512, want_logits=True):
    model.eval()
    embs, logits = [], []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            e, l = model(x)
        embs.append(e.float().cpu())
        if want_logits: logits.append(l.float().cpu())
    return (torch.cat(embs), torch.cat(logits)) if want_logits else torch.cat(embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="kanji_w32_r1")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--samples-per-epoch", type=int, default=180000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--kanji-weights", default="uta_train=0.25,yw_train=0.05,lyrics_train=0.22,uta_extra=0.08,tiny_train=0.40")
    ap.add_argument("--guard-dev", type=float, default=0.90)
    ap.add_argument("--guard-tiny", type=float, default=0.88)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--weight-aware", action="store_true")
    ap.add_argument("--lambda-fam", type=float, default=0.3)
    ap.add_argument("--lambda-weight", type=float, default=0.5)
    ap.add_argument("--contrastive", action="store_true")
    ap.add_argument("--lambda-sup", type=float, default=0.3)
    ap.add_argument("--sup-temp", type=float, default=0.1)
    ap.add_argument("--structured-frac", type=float, default=0.5)
    ap.add_argument("--out-root", type=Path, default=HERE / "models_kanji")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(args.threads)
    device = torch.device("cuda"); assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)

    uta_ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    kanji_names = list(uta_ck["font_names"]); kc2i = {n: i for i, n in enumerate(kanji_names)}
    n_kanji = len(kanji_names)

    kw = []
    for part in args.kanji_weights.split(","):
        k, v = part.split("="); kw.append((k.strip(), float(v)))
    assert abs(sum(w for _, w in kw) - 1.0) < 1e-6
    print("building kanji pool...", flush=True)
    pool = Pool(kw, n_kanji, kanji_only=True)
    print("  kanji rows:", pool.sizes, "total", pool.total, flush=True)

    dev_arr_all = np.load(CACHE / "dev_framework.npy"); dev_y_all = np.load(CACHE / "dev_framework_labels.npy").astype(np.int64)
    dev_meta = json.loads((CACHE / "dev_framework_meta.json").read_text(encoding="utf-8"))
    dev_mask = np.array([is_kanji(m["charspot_char"]) for m in dev_meta], dtype=bool)
    dev_k = dev_arr_all[dev_mask]; dev_ky = torch.tensor(dev_y_all[dev_mask])

    def subset_kanji(name):
        mm = load_mm(name); y = np.load(CACHE / f"{name}_labels.npy").astype(np.int64)
        meta = read_meta(name)
        idx = np.where(np.array([is_kanji(r["character"]) for r in meta], dtype=bool))[0]
        return np.stack([mm[i] for i in idx]), torch.tensor(y[idx])

    tiny_k, tiny_ky = subset_kanji("tiny_val")
    uta_k, uta_ky = subset_kanji("uta_val_clean")
    proto_arr, proto_y = materialize_kanji_proto(rng); proto_y_t = torch.tensor(proto_y)
    print(f"eval: dev_k={len(dev_k)} tiny_k={len(tiny_k)} uta_k={len(uta_k)} proto_k={len(proto_arr)}", flush=True)

    t31 = torch.load(V31_CKPT, map_location="cpu", weights_only=False)
    teacher = build_model(t31["model_config"], n_kanji); teacher.load_state_dict(t31["state_dict"], strict=True); teacher = teacher.cuda().eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    # teacher baselines
    t31p = F.normalize(torch.tensor(np.asarray(t31["prototypes"], dtype=np.float32)), dim=1)
    base = {}
    for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky)):
        e, l = embed_single(teacher, arr)
        base[f"{nm}_logits"] = rank_metrics(l, y); base[f"{nm}_proto"] = rank_metrics(e @ t31p.T, y)
        print(f"TEACHER {nm}: logits {base[f'{nm}_logits']['top1']*100:.2f} proto {base[f'{nm}_proto']['top1']*100:.2f}", flush=True)

    model_config = {"arch": "fontnet_v3", "embedding_dim": args.embedding_dim, "image_size": 96, "width": args.width, "dropout": 0.1}
    model = build_model(model_config, n_kanji).cuda()
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"], strict=True)
        print("initialized from", args.init_from, "epoch", ck0.get("epoch"), flush=True)
    wh = WeightHierarchy(device=device) if args.weight_aware else None
    sampler = SameCharWeightSampler(pool, wh, rng) if (args.contrastive and wh is not None) else None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student {model_config} params {n_params:,} weight_aware={args.weight_aware} (families={wh.n_families if wh else '-'}, multi_weight={len(wh.multi) if wh else '-'}) contrastive={sampler is not None}", flush=True)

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
    meta_info = {"run_name": args.run_name, "args": vars(args) | {"out_root": str(args.out_root)}, "params": n_params,
                 "model_config": model_config, "kanji_rows": pool.sizes, "teacher_baselines": base,
                 "device": torch.cuda.get_device_name(0), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    @torch.inference_mode()
    def evaluate():
        t0 = time.time(); model.eval()
        pe = embed_single(model, proto_arr, want_logits=False)
        proto, _ = build_prototypes(pe, proto_y_t, n_kanji)
        ev = {}
        for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky)):
            e, l = embed_single(model, arr)
            ev[f"{nm}_logits"] = rank_metrics(l, y); ev[f"{nm}_proto"] = rank_metrics(e @ proto.T, y)
            if wh is not None:
                fam, wm = wh.metrics(l, y)
                ev[f"{nm}_family_logits"] = fam; ev[f"{nm}_weight"] = wm
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto, ev

    def save_ckpt(path, epoch, proto, ev):
        md = {"run_name": args.run_name, "arch": "fontnet_v3", "width": args.width,
              "trained": "kanji-only rows, distilled from V3.1 (soft labels T=2 alpha=0.5)" + (" + weight-aware hierarchical losses" if args.weight_aware else ""),
              "init_from": args.init_from, "weight_aware": args.weight_aware,
              "lambda_fam": args.lambda_fam, "lambda_weight": args.lambda_weight,
              "contrastive": args.contrastive, "lambda_sup": args.lambda_sup,
              "preprocessing": "review_preprocess.preprocess_web_image (aligned_desp)", "selection": "dev_proto_top1",
              "epoch": epoch, "dev_proto": ev["dev_proto"], "teacher_baselines": base}
        torch.save({"state_dict": model.state_dict(), "model_config": model_config, "epoch": epoch,
                    "font_names": kanji_names, "class_to_id": kc2i,
                    "prototypes": proto.numpy().astype(np.float32),
                    "prototype_meta": {"source": "kanji clean pool: lyrics clean128 + uta clean + yw (kanji rows only)"},
                    "metadata": md}, path)

    history = []; best = -1.0; best_epoch = 0; gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        n_struct = int(steps_per_epoch * args.structured_frac) if sampler is not None else 0
        struct_batches = [sampler.sample(args.batch_size) for _ in range(n_struct)]
        idx = sample_epoch(pool, (steps_per_epoch - n_struct) * args.batch_size, rng) if n_struct < steps_per_epoch else np.zeros(0, dtype=np.int64)
        t_ep = time.time(); loss_sum = 0.0; acc_sum = 0; n_sum = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups: g["lr"] = lr
            if step < n_struct:
                bidx = struct_batches[step]
            else:
                o = (step - n_struct) * args.batch_size
                bidx = idx[o:o + args.batch_size]
            xb = torch.from_numpy(pool.get_batch(bidx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(pool.labels[bidx].astype(np.int64)).to(device, non_blocking=True)
            xb = gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                if wh is not None:
                    l_fam, l_w = wh.losses(logits, yb)
                    loss = loss + args.lambda_fam * l_fam + args.lambda_weight * l_w
                    if sampler is not None and args.lambda_sup > 0:
                        loss = loss + args.lambda_sup * supcon_loss(emb.float(), yb, args.sup_temp)
                if args.kd_alpha > 0:
                    with torch.no_grad():
                        tl = teacher(xb)[1].float()
                    T = args.kd_temp
                    loss = loss + args.kd_alpha * F.kl_div(F.log_softmax(logits.float() / T, dim=1), F.softmax(tl / T, dim=1), reduction="batchmean") * (T * T)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            gstep += 1
            loss_sum += float(loss.detach()) * len(yb); acc_sum += int((logits.detach().argmax(1) == yb).sum()); n_sum += len(yb)
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} loss {loss_sum/n_sum:.4f} acc {acc_sum/n_sum*100:.2f}% lr {lr:.2e} {time.time()-t_ep:.1f}s", flush=True)
        proto, ev = evaluate()
        score = (ev["dev_proto"]["top1"] + ev["tiny_val_proto"]["top1"] + ev["uta_val_proto"]["top1"]) / 3.0
        guard_ok = (ev["dev_proto"]["top1"] >= args.guard_dev) and (ev["tiny_val_proto"]["top1"] >= args.guard_tiny)
        keep = bool(guard_ok and score > best)
        if keep:
            best = score; best_epoch = epoch
            save_ckpt(out_dir / "best_model.pt", epoch, proto, ev)
        row = {"epoch": epoch, "train_seconds": round(time.time() - t_ep, 1), "loss": loss_sum / max(1, n_sum),
               "train_acc": acc_sum / max(1, n_sum), "score": score, "guard_ok": guard_ok, "kept": keep, **ev}
        history.append(row)
        extra = ""
        if wh is not None:
            extra = f" | dev fam {ev['dev_family_logits']['top1']*100:.2f} wt {ev['dev_weight']['top1']*100:.2f} | tiny fam {ev['tiny_val_family_logits']['top1']*100:.2f} wt {ev['tiny_val_weight']['top1']*100:.2f}"
        print(f"EVAL epoch {epoch}: dev proto {ev['dev_proto']['top1']*100:.2f}/{ev['dev_proto']['top3']*100:.2f} logits {ev['dev_logits']['top1']*100:.2f} | tiny_val proto {ev['tiny_val_proto']['top1']*100:.2f}/{ev['tiny_val_proto']['top3']*100:.2f} | uta_val proto {ev['uta_val_proto']['top1']*100:.2f} | score {score*100:.2f} guard {'OK' if guard_ok else 'FAIL'} -> {'KEPT' if keep else 'discarded'}{extra}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in history: row["kept"] = (row["epoch"] == best_epoch)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({
        "run_name": args.run_name, "params": n_params, "best_epoch": best_epoch, "best_score": best,
        "kept_epochs": ([best_epoch] if best_epoch else []), "discarded_epochs": [r["epoch"] for r in history if r["epoch"] != best_epoch],
        "teacher_baselines": base, "best_row": next((r for r in history if r["epoch"] == best_epoch), None),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"KANJI_TRAIN_DONE {args.run_name} params {n_params:,} best_epoch {best_epoch} score {best*100:.2f} (discarded {len(history)-1} epochs)", flush=True)


if __name__ == "__main__":
    main()
