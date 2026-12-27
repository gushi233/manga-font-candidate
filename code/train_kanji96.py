"""96-class kanji-only fine-tune: extend kanji_w32_w_r1 (93) to 96 classes (+YWBaManTi-Bold, YWLiZhiTi-Regular, YWShaoNvTi-Medium).

  data    : old kanji caches (5 sources) + newfonts_kanji (3 new fonts, clean128 x1 + tiny x4 per kanji char)
  init    : backbone + old 93 classifier rows copied from kanji_w32_w_r1; 3 new rows random
  losses  : CE + weight-aware hierarchical losses (weight_table_96); no KD (teacher is 93-class)
  eval    : old val sets (dev/tiny_val/uta_val) + new_val (held-out 24 chars/font x 3 degraded renders)
  selection: 0.8 * mean(dev_proto, tiny_proto, uta_proto) + 0.2 * new_val_proto ; guards on both ; only best kept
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
from train_dual import Pool, sample_epoch, materialize_kanji_proto, is_kanji, load_mm, read_meta  # noqa: E402
from weight_loss import WeightHierarchy  # noqa: E402

INIT_CKPT = HERE / "models_kanji" / "kanji_w32_w_r1" / "best_model.pt"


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


def extend_head_state(model_sd, old_sd, prefix="classifier."):
    new_sd = {}
    for k, v in model_sd.items():
        if k.startswith(prefix):
            old = old_sd[k]
            if old.shape == v.shape:
                new_sd[k] = old.clone()
            else:
                nv = v.clone()
                if old.ndim == 2:
                    nv[:old.shape[0], :old.shape[1]] = old
                    nv[old.shape[0]:] = torch.randn_like(nv[old.shape[0]:]) * 0.02
                elif old.ndim == 1:
                    nv[:old.shape[0]] = old
                new_sd[k] = nv
        else:
            new_sd[k] = old_sd[k].clone()
    return new_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="kanji_w32_96_r1")
    ap.add_argument("--init-from", default=str(INIT_CKPT))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--samples-per-epoch", type=int, default=180000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lambda-fam", type=float, default=0.3)
    ap.add_argument("--lambda-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--source-weights", default="uta_train=0.22,yw_train=0.04,lyrics_train=0.20,uta_extra=0.07,tiny_train=0.35,newfonts_kanji=0.12")
    ap.add_argument("--out-root", type=Path, default=HERE / "models_kanji")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True; torch.set_num_threads(args.threads)
    device = torch.device("cuda"); assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name; out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)

    fl = json.loads((HERE / "font_list_96.json").read_text(encoding="utf-8"))
    fonts = fl["fonts"]; n_kanji = len(fonts)
    font_names = [f["font_id"] for f in fonts]
    kw = []
    for part in args.source_weights.split(","):
        k, v = part.split("="); kw.append((k.strip(), float(v)))
    assert abs(sum(w for _, w in kw) - 1.0) < 1e-6
    print("building pools...", flush=True)
    pool = Pool(kw, n_kanji, kanji_only=True)
    print("  rows:", pool.sizes, flush=True)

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
    new_val = load_mm("newfonts_kanji_val"); new_vy = torch.tensor(np.load(CACHE / "newfonts_kanji_val_labels.npy").astype(np.int64))

    # prototypes: old clean pool + 60 clean rows per new class
    proto_arr, proto_y = materialize_kanji_proto(rng)
    meta_new = read_meta("newfonts_kanji")
    mm_new = load_mm("newfonts_kanji")
    add_a = []; add_y = []
    for c in (93, 94, 95):
        cand = [i for i, r in enumerate(meta_new) if int(r["slot"]) == c and r["kind"] == "clean128"]
        sel = rng.choice(len(cand), size=min(60, len(cand)), replace=False)
        add_a.append(np.stack([mm_new[cand[j]] for j in sel])); add_y.append(np.full(len(sel), c, dtype=np.int64))
    proto_arr = np.concatenate([proto_arr] + add_a); proto_y = np.concatenate([proto_y] + add_y)
    proto_y_t = torch.tensor(proto_y)
    print(f"eval: dev={len(dev_k)} tiny={len(tiny_k)} uta={len(uta_k)} new_val={len(new_val)} | proto={len(proto_arr)} (new classes 93-95)", flush=True)

    wh = WeightHierarchy(HERE / "weight_table_96.json", device=device)
    model_config = {"arch": "fontnet_v3", "embedding_dim": 256, "image_size": 96, "width": 32, "dropout": 0.1}
    model = build_model(model_config, n_kanji).cuda()
    ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model.load_state_dict(extend_head_state(model.state_dict(), ck0["state_dict"]), strict=True)
    print("initialized from", args.init_from, "(93 rows copied, 3 new rows random)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = args.samples_per_epoch // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def lr_at(step):
        if step < warmup_steps: return args.lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, t)))

    scaler = torch.amp.GradScaler("cuda")
    meta_info = {"run_name": args.run_name, "args": vars(args) | {"out_root": str(args.out_root)}, "params": n_params,
                 "n_classes": n_kanji, "model_config": model_config, "rows": pool.sizes, "init_from": args.init_from,
                 "device": torch.cuda.get_device_name(0), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    @torch.inference_mode()
    def evaluate():
        t0 = time.time(); model.eval()
        pe = embed_single(model, proto_arr, want_logits=False)
        proto, _ = build_prototypes(pe, proto_y_t, n_kanji)
        ev = {}
        for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky), ("new_val", new_val, new_vy)):
            e, l = embed_single(model, arr)
            ev[f"{nm}_logits"] = rank_metrics(l, y); ev[f"{nm}_proto"] = rank_metrics(e @ proto.T, y)
            if nm != "new_val":
                fam, wm = wh.metrics(l, y); ev[f"{nm}_family_logits"] = fam; ev[f"{nm}_weight"] = wm
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto, ev

    def save_ckpt(path, epoch, proto, ev):
        md = {"run_name": args.run_name, "arch": "fontnet_v3", "width": 32, "n_classes": n_kanji,
              "trained": "96-class kanji-only fine-tune (added YWBaManTi-Bold, YWLiZhiTi-Regular, YWShaoNvTi-Medium) + weight-aware",
              "init_from": args.init_from, "epoch": epoch, "dev_proto": ev["dev_proto"], "tiny_val_proto": ev["tiny_val_proto"],
              "new_val_proto": ev["new_val_proto"], "new_val_logits": ev["new_val_logits"]}
        torch.save({"state_dict": model.state_dict(), "model_config": model_config, "epoch": epoch,
                    "font_names": font_names, "class_to_id": {n: i for i, n in enumerate(font_names)},
                    "prototypes": proto.numpy().astype(np.float32), "metadata": md}, path)

    history = []; best = -1.0; best_epoch = 0; gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        idx = sample_epoch(pool, args.samples_per_epoch, rng)
        t_ep = time.time(); loss_sum = 0.0; acc_sum = 0; n_sum = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups: g["lr"] = lr
            bidx = idx[step * args.batch_size:(step + 1) * args.batch_size]
            xb = torch.from_numpy(pool.get_batch(bidx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(pool.labels[bidx].astype(np.int64)).to(device, non_blocking=True)
            xb = gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                l_fam, l_w = wh.losses(logits, yb)
                loss = loss + args.lambda_fam * l_fam + args.lambda_weight * l_w
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            gstep += 1
            loss_sum += float(loss.detach()) * len(yb); acc_sum += int((logits.detach().argmax(1) == yb).sum()); n_sum += len(yb)
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} loss {loss_sum/n_sum:.4f} acc {acc_sum/n_sum*100:.2f}% lr {lr:.2e} {time.time()-t_ep:.1f}s", flush=True)
        proto, ev = evaluate()
        old_score = (ev["dev_proto"]["top1"] + ev["tiny_val_proto"]["top1"] + ev["uta_val_proto"]["top1"]) / 3.0
        new_top1 = ev["new_val_proto"]["top1"]
        score = 0.8 * old_score + 0.2 * new_top1
        guard_ok = (old_score >= 0.93) and (new_top1 >= 0.60)
        keep = bool(guard_ok and score > best)
        if keep:
            best = score; best_epoch = epoch; save_ckpt(out_dir / "best_model.pt", epoch, proto, ev)
        row = {"epoch": epoch, "train_seconds": round(time.time() - t_ep, 1), "loss": loss_sum / max(1, n_sum), "train_acc": acc_sum / max(1, n_sum),
               "old_score": old_score, "new_val_top1": new_top1, "score": score, "guard_ok": guard_ok, "kept": keep, **ev}
        history.append(row)
        print(f"EVAL epoch {epoch}: old(dev {ev['dev_proto']['top1']*100:.2f}/tiny {ev['tiny_val_proto']['top1']*100:.2f}/uta {ev['uta_val_proto']['top1']*100:.2f}) = {old_score*100:.2f} | NEW val proto {new_top1*100:.2f} logits {ev['new_val_logits']['top1']*100:.2f} | score {score*100:.2f} guard {'OK' if guard_ok else 'FAIL'} -> {'KEPT' if keep else 'discarded'}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in history: row["kept"] = (row["epoch"] == best_epoch)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"run_name": args.run_name, "params": n_params, "best_epoch": best_epoch, "best_score": best,
        "kept_epochs": ([best_epoch] if best_epoch else []), "discarded_epochs": [r["epoch"] for r in history if r["epoch"] != best_epoch],
        "best_row": next((r for r in history if r["epoch"] == best_epoch), None)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"KANJI96_DONE {args.run_name} best_epoch {best_epoch} score {best*100:.2f} (discarded {len(history)-1} epochs)", flush=True)


if __name__ == "__main__":
    main()
