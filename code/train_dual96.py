"""96-class dual-head fine-tune: extend dual_w32_w_r1 (kanji 93) to 96 kanji classes (+3 missing 攸望 fonts), kana head 115 unchanged."""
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
from model_dual import build_dual  # noqa: E402
from train_v3 import gpu_augment, rank_metrics, build_prototypes  # noqa: E402
from train_dual import (Pool, sample_epoch, materialize_kanji_proto, materialize_kana_proto, is_kanji,  # noqa: E402
                        load_mm, read_meta, run_model, KANA_CKPT)
from weight_loss import WeightHierarchy  # noqa: E402

INIT_CKPT = HERE / "models_dual" / "dual_w32_w_r1" / "best_model.pt"


def extend_dual_state(model_sd, old_sd):
    new_sd = {}
    for k, v in model_sd.items():
        if k.startswith("classifier_kanji."):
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


@torch.inference_mode()
def embed_only(model, arr, bs=512):
    model.eval(); embs = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            e = model(x)[0]
        embs.append(e.float().cpu())
    return torch.cat(embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="dual_w32_96_r1")
    ap.add_argument("--init-from", default=str(INIT_CKPT))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--samples-per-epoch", type=int, default=180000)
    ap.add_argument("--kanji-frac", type=float, default=0.80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lambda-fam", type=float, default=0.3)
    ap.add_argument("--lambda-weight", type=float, default=0.5)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--kanji-weights", default="uta_train=0.22,yw_train=0.04,lyrics_train=0.20,uta_extra=0.07,tiny_train=0.35,newfonts_kanji=0.12")
    ap.add_argument("--kana-weights", default="kana_tiny=0.7,kana_clean=0.3")
    ap.add_argument("--out-root", type=Path, default=HERE / "models_dual")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True; torch.set_num_threads(args.threads)
    device = torch.device("cuda"); assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name; out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)

    fl = json.loads((HERE / "font_list_96.json").read_text(encoding="utf-8"))
    fonts = fl["fonts"]; n_kanji = len(fonts); kanji_names = [f["font_id"] for f in fonts]
    kc = json.loads((HERE / "kana_classes.json").read_text(encoding="utf-8"))
    kana_classes = kc["classes"]; n_kana = len(kana_classes)

    def parse_w(s):
        out = []
        for part in s.split(","):
            k, v = part.split("="); out.append((k.strip(), float(v)))
        assert abs(sum(w for _, w in out) - 1.0) < 1e-6
        return out

    kw = parse_w(args.kanji_weights); aw = parse_w(args.kana_weights)
    print("building pools...", flush=True)
    kpool = Pool(kw, n_kanji, kanji_only=True); apool = Pool(aw, n_kana, kanji_only=False)
    print("  kanji rows:", kpool.sizes, "| kana rows:", apool.sizes, flush=True)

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
    kana_val = load_mm("kana_val"); kana_vy = torch.tensor(np.load(CACHE / "kana_val_labels.npy").astype(np.int64))

    proto_k_arr, proto_k_y = materialize_kanji_proto(rng)
    meta_new = read_meta("newfonts_kanji"); mm_new = load_mm("newfonts_kanji")
    add_a = []; add_y = []
    for c in (93, 94, 95):
        cand = [i for i, r in enumerate(meta_new) if int(r["slot"]) == c and r["kind"] == "clean128"]
        sel = rng.choice(len(cand), size=min(60, len(cand)), replace=False)
        add_a.append(np.stack([mm_new[cand[j]] for j in sel])); add_y.append(np.full(len(sel), c, dtype=np.int64))
    proto_k_arr = np.concatenate([proto_k_arr] + add_a); proto_k_y = np.concatenate([proto_k_y] + add_y)
    proto_a_arr, proto_a_y = materialize_kana_proto(rng)
    proto_k_y_t = torch.tensor(proto_k_y); proto_a_y_t = torch.tensor(proto_a_y)
    print(f"eval: dev={len(dev_k)} tiny={len(tiny_k)} uta={len(uta_k)} new_val={len(new_val)} kana_val={len(kana_val)} | proto_k={len(proto_k_arr)} proto_a={len(proto_a_arr)}", flush=True)

    # kana teacher for KD on kana stream only
    tk = torch.load(KANA_CKPT, map_location="cpu", weights_only=False)
    t_kana = build_model(tk["model_config"], n_kana); t_kana.load_state_dict(tk["state_dict"], strict=True); t_kana.cuda().eval()
    for p in t_kana.parameters(): p.requires_grad_(False)

    wh = WeightHierarchy(HERE / "weight_table_96.json", device=device)
    model_config = {"arch": "fontnet_v3_dual", "embedding_dim": 256, "image_size": 96, "width": 32, "dropout": 0.1}
    model = build_dual(model_config, n_kanji, n_kana).cuda()
    ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model.load_state_dict(extend_dual_state(model.state_dict(), ck0["state_dict"]), strict=True)
    print("initialized from", args.init_from, "(kanji head 93 rows copied + 3 new rows; kana head copied)", flush=True)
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
                 "n_kanji": n_kanji, "n_kana": n_kana, "model_config": model_config, "kanji_rows": kpool.sizes, "kana_rows": apool.sizes,
                 "init_from": args.init_from, "device": torch.cuda.get_device_name(0), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    @torch.inference_mode()
    def evaluate():
        t0 = time.time(); model.eval()
        pe = embed_only(model, proto_k_arr); proto_k, _ = build_prototypes(pe, proto_k_y_t, n_kanji)
        pa = embed_only(model, proto_a_arr); proto_a, _ = build_prototypes(pa, proto_a_y_t, n_kana)
        ev = {}
        for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky), ("new_val", new_val, new_vy)):
            e, lk, la = run_model(model, arr)
            ev[f"kanji_{nm}_logits"] = rank_metrics(lk, y); ev[f"kanji_{nm}_proto"] = rank_metrics(e @ proto_k.T, y)
            if nm != "new_val":
                fam, wm = wh.metrics(lk, y); ev[f"kanji_{nm}_family_logits"] = fam; ev[f"kanji_{nm}_weight"] = wm
        e, lk, la = run_model(model, kana_val)
        ev["kana_val_logits"] = rank_metrics(la, kana_vy); ev["kana_val_proto"] = rank_metrics(e @ proto_a.T, kana_vy)
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto_k, proto_a, ev

    def save_ckpt(path, epoch, proto_k, proto_a, ev):
        md = {"run_name": args.run_name, "arch": "fontnet_v3_dual", "width": 32, "n_kanji": n_kanji, "n_kana": n_kana,
              "trained": "96-class kanji head fine-tune (+3 missing fonts) + kana head unchanged; weight-aware",
              "init_from": args.init_from, "epoch": epoch, "kanji_dev_proto": ev["kanji_dev_proto"], "kanji_tiny_val_proto": ev["kanji_tiny_val_proto"],
              "kanji_new_val_proto": ev["kanji_new_val_proto"], "kana_val_proto": ev["kana_val_proto"]}
        torch.save({"state_dict": model.state_dict(), "model_config": model_config, "epoch": epoch,
                    "font_names": kanji_names, "class_to_id": {n: i for i, n in enumerate(kanji_names)},
                    "kana_classes": kana_classes, "class_to_slot": {c["postscript"]: c["slot"] for c in kana_classes},
                    "prototypes_kanji": proto_k.numpy().astype(np.float32), "prototypes_kana": proto_a.numpy().astype(np.float32),
                    "metadata": md}, path)

    history = []; best = -1.0; best_epoch = 0; gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        nk = int(round(steps_per_epoch * args.kanji_frac)); na = steps_per_epoch - nk
        sched = np.array([0] * nk + [1] * na); rng.shuffle(sched)
        k_idx = sample_epoch(kpool, nk * args.batch_size, rng)
        a_idx = sample_epoch(apool, na * args.batch_size, rng)
        pos_k = pos_a = 0; t_ep = time.time()
        loss_k = loss_a = 0.0; acc_k = acc_a = 0; n_k = n_a = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups: g["lr"] = lr
            if sched[step] == 0:
                bidx = k_idx[pos_k:pos_k + args.batch_size]; pos_k += args.batch_size; pool, head = kpool, 0
            else:
                bidx = a_idx[pos_a:pos_a + args.batch_size]; pos_a += args.batch_size; pool, head = apool, 1
            xb = torch.from_numpy(pool.get_batch(bidx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(pool.labels[bidx].astype(np.int64)).to(device, non_blocking=True)
            xb = gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, lk, la = model(xb)
                logits = lk if head == 0 else la
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                if head == 0:
                    l_fam, l_w = wh.losses(lk, yb)
                    loss = loss + args.lambda_fam * l_fam + args.lambda_weight * l_w
                elif args.kd_alpha > 0:
                    with torch.no_grad():
                        tl = t_kana(xb)[1].float()
                    T = args.kd_temp
                    loss = loss + args.kd_alpha * F.kl_div(F.log_softmax(logits.float() / T, dim=1), F.softmax(tl / T, dim=1), reduction="batchmean") * (T * T)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            gstep += 1
            lv = float(loss.detach()); acc = int((logits.detach().argmax(1) == yb).sum())
            if head == 0: loss_k += lv * len(yb); acc_k += acc; n_k += len(yb)
            else: loss_a += lv * len(yb); acc_a += acc; n_a += len(yb)
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} | kanji loss {loss_k/max(1,n_k):.4f} acc {acc_k/max(1,n_k)*100:.2f}% | kana loss {loss_a/max(1,n_a):.4f} acc {acc_a/max(1,n_a)*100:.2f}% | lr {lr:.2e} {time.time()-t_ep:.1f}s", flush=True)
        proto_k, proto_a, ev = evaluate()
        old3 = (ev["kanji_dev_proto"]["top1"] + ev["kanji_tiny_val_proto"]["top1"] + ev["kana_val_proto"]["top1"]) / 3.0
        new_top1 = ev["kanji_new_val_proto"]["top1"]
        score = 0.8 * old3 + 0.2 * new_top1
        guard_ok = (ev["kanji_dev_proto"]["top1"] >= 0.90) and (ev["kanji_tiny_val_proto"]["top1"] >= 0.88) and (ev["kana_val_proto"]["top1"] >= 0.78) and (new_top1 >= 0.60)
        keep = bool(guard_ok and score > best)
        if keep:
            best = score; best_epoch = epoch; save_ckpt(out_dir / "best_model.pt", epoch, proto_k, proto_a, ev)
        row = {"epoch": epoch, "train_seconds": round(time.time() - t_ep, 1), "old3": old3, "new_val_top1": new_top1, "score": score,
               "guard_ok": guard_ok, "kept": keep, **ev}
        history.append(row)
        print(f"EVAL epoch {epoch}: kanji dev {ev['kanji_dev_proto']['top1']*100:.2f} tiny {ev['kanji_tiny_val_proto']['top1']*100:.2f} | kana {ev['kana_val_proto']['top1']*100:.2f} | old3 {old3*100:.2f} | NEW val proto {new_top1*100:.2f} logits {ev['kanji_new_val_logits']['top1']*100:.2f} | score {score*100:.2f} guard {'OK' if guard_ok else 'FAIL'} -> {'KEPT' if keep else 'discarded'}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in history: row["kept"] = (row["epoch"] == best_epoch)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"run_name": args.run_name, "params": n_params, "best_epoch": best_epoch, "best_score": best,
        "kept_epochs": ([best_epoch] if best_epoch else []), "discarded_epochs": [r["epoch"] for r in history if r["epoch"] != best_epoch],
        "best_row": next((r for r in history if r["epoch"] == best_epoch), None)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DUAL96_DONE {args.run_name} best_epoch {best_epoch} score {best*100:.2f} (discarded {len(history)-1} epochs)", flush=True)


if __name__ == "__main__":
    main()
