"""Scheme A: distill a compact DUAL-HEAD model (shared width-32 backbone) from V3.1 (kanji) + kana_r1 (kana).

  kanji stream : ONLY kanji glyph rows from existing caches (uta_train, yw_train, lyrics_train, uta_extra, tiny_train)
                 labels = 93 faces; teacher = V3.1 logits (soft labels, T=2, alpha=0.5)
  kana stream  : kana_tiny + kana_clean; labels = 115 kana design groups; teacher = kana_r1 logits

Per-epoch validation (discard failed epochs: only best checkpoint is ever written to disk):
  kanji : dev_framework / tiny_val / uta_val_clean kanji subsets -> logits & prototype Top-1/3/10
  kana  : kana_val -> logits & prototype Top-1/3/10
  selection score = mean(kanji dev_proto top1, kana_val proto top1), with guards on both.

Outputs: lyrics_font_v3/models_dual/<run_name>/{best_model.pt, history.json, run_meta.json, summary.json}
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
from model_dual import build_dual  # noqa: E402
from train_v3 import gpu_augment, rank_metrics, build_prototypes  # noqa: E402
from weight_loss import WeightHierarchy, supcon_loss  # noqa: E402

V31_CKPT = HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt"
KANA_CKPT = HERE / "models_kana" / "kana_r1" / "best_model.pt"
UTA_CKPT = PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt"


def is_kanji(ch: str) -> bool:
    c = ch[0]
    return 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF


def load_mm(name: str) -> np.memmap:
    p = CACHE / f"{name}.npy"
    n = p.stat().st_size // (96 * 96)
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(n, 96, 96))


def read_meta(name: str):
    with (CACHE / f"{name}_meta.csv").open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


class Pool:
    """Multi-source glyph pool with per-class sampling over a virtual global index space."""

    def __init__(self, sources, n_classes: int, kanji_only: bool):
        self.names = [n for n, _ in sources]
        self.w = {n: float(w) for n, w in sources}
        self.n_classes = n_classes
        self.arrays = {}; self.rows = {}; self.offset = {}; self.by_class = {}
        total = 0; labels = []
        for name in self.names:
            mm = load_mm(name)
            lab = np.load(CACHE / f"{name}_labels.npy").astype(np.int16)
            meta = read_meta(name)
            if kanji_only:
                keep = np.array([is_kanji(r["character"]) for r in meta], dtype=bool)
            else:
                keep = np.ones(len(lab), dtype=bool)
            idxs = np.where(keep)[0]
            base = total
            self.arrays[name] = mm; self.rows[name] = idxs
            self.offset[name] = (base, base + len(idxs)); total += len(idxs)
            lk = lab[idxs]
            g = base + np.arange(len(idxs))
            self.by_class[name] = [g[lk == c] for c in range(n_classes)]
            labels.append(lk)
        self.total = total
        self.labels = np.concatenate(labels)
        self.sizes = {n: len(self.rows[n]) for n in self.names}

    def get_batch(self, gidx: np.ndarray) -> np.ndarray:
        out = np.empty((len(gidx), 96, 96), dtype=np.uint8)
        for name in self.names:
            lo, hi = self.offset[name]
            m = (gidx >= lo) & (gidx < hi)
            if m.any():
                out[m] = self.arrays[name][self.rows[name][gidx[m] - lo]]
        return out


def sample_epoch(pool: Pool, n_samples: int, rng) -> np.ndarray:
    per_class = max(1, n_samples // pool.n_classes)
    parts = []
    for c in range(pool.n_classes):
        avail = [name for name in pool.names if len(pool.by_class[name][c]) > 0]
        if not avail:
            raise RuntimeError(f"no rows for class {c}")
        wsum = sum(pool.w[name] for name in avail)
        remaining = per_class
        for si, name in enumerate(avail):
            k = remaining if si == len(avail) - 1 else int(round(per_class * pool.w[name] / wsum))
            k = max(0, min(k, remaining)); remaining -= k
            if k > 0:
                rc = pool.by_class[name][c]
                parts.append(rng.choice(rc, size=k, replace=len(rc) < k))
    idx = np.concatenate(parts); rng.shuffle(idx)
    return idx


def materialize_kanji_proto(rng):
    """Clean kanji glyphs for student prototypes (same spirit as V3.1 proto pool)."""
    specs = [("lyrics_train", lambda r: r.get("kind") == "clean128", 30),
             ("uta_train", lambda r: r.get("variant") == "clean", 30),
             ("yw_train", lambda r: True, 20)]
    arrs = []; ys = []
    for name, cond, cap in specs:
        mm = load_mm(name); meta = read_meta(name)
        lab = np.load(CACHE / f"{name}_labels.npy").astype(np.int16)
        by = {}
        for i, r in enumerate(meta):
            if is_kanji(r["character"]) and cond(r):
                by.setdefault(int(lab[i]), []).append(i)
        for c, lst in sorted(by.items()):
            take = min(len(lst), cap)
            sel = rng.choice(len(lst), size=take, replace=False)
            arrs.append(np.stack([mm[lst[j]] for j in sel])); ys.append(np.full(take, c, dtype=np.int64))
    return np.concatenate(arrs), np.concatenate(ys)


def materialize_kana_proto(rng):
    mm = load_mm("kana_clean"); y = np.load(CACHE / "kana_clean_labels.npy").astype(np.int64)
    n_cls = int(y.max()) + 1
    arrs = []; ys = []
    for c in range(n_cls):
        cand = np.where(y == c)[0]
        take = min(len(cand), 60)
        sel = rng.choice(cand, size=take, replace=False)
        arrs.append(np.stack([mm[j] for j in sel])); ys.append(np.full(take, c, dtype=np.int64))
    return np.concatenate(arrs), np.concatenate(ys)


def init_from_teachers(model, t31_sd, kana_sd, width):
    """Channel-slice the V3.1 backbone (width 48) to the student width and copy both classifier heads."""
    w = width
    rules = {}
    def add(prefix, out_k, in_k=None):
        rules[prefix] = (out_k, in_k)
    add("stem.3", w, 32); add("stem.4", w)
    for st, c_in, c_out in (("stage1.0", w, w), ("stage1.1", w, w), ("stage2.0", w, 2 * w), ("stage2.1", 2 * w, 2 * w),
                            ("stage3.0", 2 * w, 4 * w), ("stage3.1", 4 * w, 4 * w), ("stage4.0", 4 * w, 5 * w), ("stage4.1", 5 * w, 5 * w)):
        add(st + ".conv1", c_out, c_in); add(st + ".bn1", c_out)
        add(st + ".conv2", c_out, c_out); add(st + ".bn2", c_out)
        if st.endswith(".0"):  # first block of each stage has stride 2 -> shortcut always exists
            add(st + ".shortcut.0", c_out, c_in); add(st + ".shortcut.1", c_out)
    new = {}
    for k, v in model.state_dict().items():
        mod = k.rsplit(".", 1)[0]
        if k == "stem.0.weight" or mod == "stem.1":
            new[k] = t31_sd[k].clone()
        elif mod in rules:
            out_k, in_k = rules[mod]
            t = t31_sd[k]
            if t.ndim == 4:
                new[k] = t[:out_k, :in_k].clone()
            elif t.ndim == 1:
                new[k] = t[:out_k].clone()
            else:
                new[k] = t.clone()
        elif k == "project.2.weight":
            old = t31_sd[k]; old_w = old.shape[1] // 2; new_w = v.shape[1] // 2
            new[k] = torch.cat([old[:, :new_w], old[:, old_w:old_w + new_w]], dim=1).clone()
        elif k.startswith("project."):
            new[k] = t31_sd[k].clone()
        elif k.startswith("classifier_kanji."):
            new[k] = t31_sd["classifier." + k.split(".", 1)[1]].clone()
        elif k.startswith("classifier_kana."):
            src = kana_sd["classifier." + k.split(".", 1)[1]]
            new[k] = src.clone() if src.shape == v.shape else v.clone()
        else:
            raise KeyError(k)
    model.load_state_dict(new, strict=True)
    return model


class SameCharWeightSampler:
    """Structured batches: the SAME char across ALL weights of a multi-weight family (hard negatives)."""

    def __init__(self, pool, wh, rng, reps=2):
        self.pool = pool; self.rng = rng; self.reps = reps
        self.multi = [(fid, slots) for fid, slots in wh.multi]
        self.by_cc = {}
        for name in pool.names:
            meta = read_meta(name)
            rows = pool.rows[name]; lo, _ = pool.offset[name]
            d = {}
            for p_, idx in enumerate(rows):
                ch = meta[idx]["character"]
                slot = int(pool.labels[lo + p_])
                d.setdefault(slot, {}).setdefault(ch, []).append(lo + p_)
            self.by_cc[name] = {s_: {ch: np.array(v, dtype=np.int64) for ch, v in dd.items()} for s_, dd in d.items()}
        self.fam_chars = {}
        for fid, slots in self.multi:
            common = None
            for s_ in slots:
                chars = set()
                for name in pool.names:
                    chars.update(self.by_cc[name].get(s_, {}).keys())
                common = chars if common is None else (common & chars)
            self.fam_chars[fid] = sorted(common) if common else []
        p_ = np.array([len(slots) for _, slots in self.multi], dtype=np.float64); self.fam_p = p_ / p_.sum()

    def sample(self, batch_size):
        out = []
        while len(out) < batch_size:
            k = int(self.rng.choice(len(self.multi), p=self.fam_p))
            fid, slots = self.multi[k]
            chars = self.fam_chars[fid]
            ch = chars[int(self.rng.integers(len(chars)))]
            for slot in slots:
                for _ in range(self.reps):
                    cand = []; ws = []
                    for name in self.pool.names:
                        arr = self.by_cc[name].get(slot, {}).get(ch)
                        if arr is not None and len(arr):
                            cand.append(arr); ws.append(self.pool.w[name])
                    if not cand: continue
                    ws = np.array(ws); ws /= ws.sum()
                    arr = cand[int(self.rng.choice(len(cand), p=ws))]
                    out.append(int(arr[int(self.rng.integers(len(arr)))]))
        return np.array(out[:batch_size], dtype=np.int64)


@torch.inference_mode()
def run_model(model, arr, bs=512, want_logits=True):
    model.eval()
    embs, lks, las = [], [], []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            emb, lk, la = model(x)
        embs.append(emb.float().cpu())
        if want_logits:
            lks.append(lk.float().cpu()); las.append(la.float().cpu())
    if want_logits:
        return torch.cat(embs), torch.cat(lks), torch.cat(las)
    return torch.cat(embs)


@torch.inference_mode()
def run_single_teacher(model, arr, bs=512):
    model.eval()
    L = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            e, l = model(x)
        L.append((e.float().cpu(), l.float().cpu()))
    return torch.cat([a for a, _ in L]), torch.cat([b for _, b in L])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="dual_w32_r1")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--samples-per-epoch", type=int, default=180000)
    ap.add_argument("--kanji-frac", type=float, default=0.72)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--kanji-weights", default="uta_train=0.25,yw_train=0.05,lyrics_train=0.22,uta_extra=0.08,tiny_train=0.40")
    ap.add_argument("--kana-weights", default="kana_tiny=0.7,kana_clean=0.3")
    ap.add_argument("--guard-kanji", type=float, default=0.90)
    ap.add_argument("--guard-kanji-tiny", type=float, default=0.88)
    ap.add_argument("--guard-kana", type=float, default=0.78)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--weight-aware", action="store_true")
    ap.add_argument("--lambda-fam", type=float, default=0.3)
    ap.add_argument("--lambda-weight", type=float, default=0.5)
    ap.add_argument("--contrastive", action="store_true")
    ap.add_argument("--lambda-sup", type=float, default=0.3)
    ap.add_argument("--sup-temp", type=float, default=0.1)
    ap.add_argument("--structured-frac", type=float, default=0.5)
    ap.add_argument("--out-root", type=Path, default=HERE / "models_dual")
    ap.add_argument("--init-from-teachers", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(args.threads)
    device = torch.device("cuda"); assert torch.cuda.is_available()
    out_dir = args.out_root / args.run_name
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)

    # ---------------- labels / classes ----------------
    uta_ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    kanji_names = list(uta_ck["font_names"]); kc2i = {n: i for i, n in enumerate(kanji_names)}
    n_kanji = len(kanji_names)
    kc = json.loads((HERE / "kana_classes.json").read_text(encoding="utf-8"))
    kana_classes = kc["classes"]; n_kana = len(kana_classes)
    kana_slot2ps = {c["slot"]: c["postscript"] for c in kana_classes}

    def parse_w(s):
        out = {}
        for part in s.split(","):
            k, v = part.split("="); out[k.strip()] = float(v)
        assert abs(sum(out.values()) - 1.0) < 1e-6, out
        return list(out.items())

    kw = parse_w(args.kanji_weights); aw = parse_w(args.kana_weights)
    print("building kanji pool...", flush=True)
    kpool = Pool(kw, n_kanji, kanji_only=True)
    print("  kanji rows per source:", kpool.sizes, "total", kpool.total, flush=True)
    print("building kana pool...", flush=True)
    apool = Pool(aw, n_kana, kanji_only=False)
    print("  kana rows per source:", apool.sizes, "total", apool.total, flush=True)

    # ---------------- eval sets ----------------
    dev_arr_all = np.load(CACHE / "dev_framework.npy"); dev_y_all = np.load(CACHE / "dev_framework_labels.npy").astype(np.int64)
    dev_meta = json.loads((CACHE / "dev_framework_meta.json").read_text(encoding="utf-8"))
    dev_mask = np.array([is_kanji(m["charspot_char"]) for m in dev_meta], dtype=bool)
    dev_k = dev_arr_all[dev_mask]; dev_ky = torch.tensor(dev_y_all[dev_mask])

    def subset_kanji(name):
        mm = load_mm(name); y = np.load(CACHE / f"{name}_labels.npy").astype(np.int64)
        meta = read_meta(name)
        m = np.array([is_kanji(r["character"]) for r in meta], dtype=bool)
        idx = np.where(m)[0]
        return np.stack([mm[i] for i in idx]), torch.tensor(y[idx])

    tiny_k, tiny_ky = subset_kanji("tiny_val")
    uta_k, uta_ky = subset_kanji("uta_val_clean")
    kana_val = load_mm("kana_val"); kana_vy = torch.tensor(np.load(CACHE / "kana_val_labels.npy").astype(np.int64))
    proto_k_arr, proto_k_y = materialize_kanji_proto(rng)
    proto_a_arr, proto_a_y = materialize_kana_proto(rng)
    proto_k_y_t = torch.tensor(proto_k_y); proto_a_y_t = torch.tensor(proto_a_y)
    print(f"eval: dev_k={len(dev_k)} tiny_k={len(tiny_k)} uta_k={len(uta_k)} kana_val={len(kana_val)} | proto_k={len(proto_k_arr)} proto_a={len(proto_a_arr)}", flush=True)

    # ---------------- teachers ----------------
    t31 = torch.load(V31_CKPT, map_location="cpu", weights_only=False)
    t_kanji = build_model(t31["model_config"], n_kanji); t_kanji.load_state_dict(t31["state_dict"], strict=True); t_kanji.cuda().eval()
    for p in t_kanji.parameters(): p.requires_grad_(False)
    tk = torch.load(KANA_CKPT, map_location="cpu", weights_only=False)
    t_kana = build_model(tk["model_config"], n_kana); t_kana.load_state_dict(tk["state_dict"], strict=True); t_kana.cuda().eval()
    for p in t_kana.parameters(): p.requires_grad_(False)

    # teacher baselines on the same val subsets (reference for the student)
    def eval_teacher():
        out = {}
        t31p = F.normalize(torch.tensor(np.asarray(t31["prototypes"], dtype=np.float32)), dim=1)
        for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky)):
            e, l = run_single_teacher(t_kanji, arr)
            out[f"kanji_{nm}_logits"] = rank_metrics(l, y); out[f"kanji_{nm}_proto"] = rank_metrics(e @ t31p.T, y)
        kp = F.normalize(torch.tensor(np.asarray(tk["prototypes"], dtype=np.float32)), dim=1)
        e, l = run_single_teacher(t_kana, kana_val)
        out["kana_val_logits"] = rank_metrics(l, kana_vy); out["kana_val_proto"] = rank_metrics(e @ kp.T, kana_vy)
        return out

    base = eval_teacher()
    print("TEACHER BASELINES:", flush=True)
    for k, v in base.items():
        print(f"  {k:22s} T1 {v['top1']*100:6.2f} T3 {v['top3']*100:6.2f} T10 {v['top10']*100:6.2f}", flush=True)

    # ---------------- student ----------------
    model_config = {"arch": "fontnet_v3_dual", "embedding_dim": args.embedding_dim, "image_size": 96,
                    "width": args.width, "dropout": 0.1}
    model = build_dual(model_config, n_kanji, n_kana).cuda()
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"], strict=True)
        print("initialized from", args.init_from, "epoch", ck0.get("epoch"), flush=True)
    elif args.init_from_teachers:
        init_from_teachers(model, t31["state_dict"], tk["state_dict"], args.width)
        print("student initialized: backbone channel-sliced from V3.1, kanji head from V3.1, kana head from kana_r1", flush=True)
    wh = WeightHierarchy(device=device) if args.weight_aware else None
    sampler = SameCharWeightSampler(kpool, wh, rng) if (args.contrastive and wh is not None) else None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student {model_config} params {n_params:,} contrastive={sampler is not None}", flush=True)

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
    meta_info = {
        "run_name": args.run_name, "args": vars(args) | {"out_root": str(args.out_root)},
        "params": n_params, "n_kanji": n_kanji, "n_kana": n_kana, "model_config": model_config,
        "kanji_rows": kpool.sizes, "kana_rows": apool.sizes,
        "kanji_eval_sizes": {"dev": len(dev_k), "tiny_val": len(tiny_k), "uta_val": len(uta_k), "kana_val": len(kana_val)},
        "teacher_baselines": base, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8")

    @torch.inference_mode()
    def evaluate():
        t0 = time.time()
        model.eval()
        pe = run_model(model, proto_k_arr, want_logits=False)
        proto_k, _ = build_prototypes(pe, proto_k_y_t, n_kanji)
        pa = run_model(model, proto_a_arr, want_logits=False)
        proto_a, _ = build_prototypes(pa, proto_a_y_t, n_kana)
        ev = {}
        for nm, arr, y in (("dev", dev_k, dev_ky), ("tiny_val", tiny_k, tiny_ky), ("uta_val", uta_k, uta_ky)):
            e, lk, la = run_model(model, arr)
            ev[f"kanji_{nm}_logits"] = rank_metrics(lk, y)
            ev[f"kanji_{nm}_proto"] = rank_metrics(e @ proto_k.T, y)
            if wh is not None:
                fam, wm = wh.metrics(lk, y)
                ev[f"kanji_{nm}_family_logits"] = fam; ev[f"kanji_{nm}_weight"] = wm
        e, lk, la = run_model(model, kana_val)
        ev["kana_val_logits"] = rank_metrics(la, kana_vy)
        ev["kana_val_proto"] = rank_metrics(e @ proto_a.T, kana_vy)
        ev["eval_seconds"] = round(time.time() - t0, 1)
        return proto_k, proto_a, ev

    def save_ckpt(path, epoch, proto_k, proto_a, ev):
        md = {"run_name": args.run_name, "arch": "fontnet_v3_dual", "width": args.width,
              "trained": "kanji-only stream distilled from V3.1 + kana stream distilled from kana_r1" + (" + weight-aware hierarchical losses" if args.weight_aware else ""),
              "init_from": args.init_from, "weight_aware": args.weight_aware,
              "lambda_fam": args.lambda_fam, "lambda_weight": args.lambda_weight,
              "preprocessing": "review_preprocess.preprocess_web_image (aligned_desp)",
              "selection": "mean(kanji_dev_proto_top1, kana_val_proto_top1)",
              "epoch": epoch, "kana_val_proto": ev["kana_val_proto"], "kanji_dev_proto": ev["kanji_dev_proto"],
              "teacher_baselines": base}
        torch.save({
            "state_dict": model.state_dict(), "model_config": model_config, "epoch": epoch,
            "font_names": kanji_names, "class_to_id": kc2i,
            "kana_classes": kana_classes, "class_to_slot": {c["postscript"]: c["slot"] for c in kana_classes},
            "prototypes_kanji": proto_k.numpy().astype(np.float32),
            "prototypes_kana": proto_a.numpy().astype(np.float32),
            "metadata": md,
        }, path)

    history = []; best = -1.0; best_epoch = 0; gstep = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        nk = int(round(steps_per_epoch * args.kanji_frac)); na = steps_per_epoch - nk
        sched = np.array([0] * nk + [1] * na); rng.shuffle(sched)
        n_struct = int(nk * args.structured_frac) if sampler is not None else 0
        k_struct = [sampler.sample(args.batch_size) for _ in range(n_struct)]
        k_idx = sample_epoch(kpool, (nk - n_struct) * args.batch_size, rng) if nk - n_struct > 0 else np.zeros(0, dtype=np.int64)
        a_idx = sample_epoch(apool, na * args.batch_size, rng)
        pos_k = pos_a = 0
        t_ep = time.time()
        loss_k = loss_a = 0.0; acc_k = acc_a = 0; n_k = n_a = 0
        for step in range(steps_per_epoch):
            lr = lr_at(gstep)
            for g in optimizer.param_groups: g["lr"] = lr
            if sched[step] == 0:
                if pos_k < n_struct:
                    bidx = k_struct[pos_k]; pos_k += 1
                else:
                    o = (pos_k - n_struct) * args.batch_size
                    bidx = k_idx[o:o + args.batch_size]; pos_k += 1
                pool, head = kpool, 0
            else:
                bidx = a_idx[pos_a:pos_a + args.batch_size]; pos_a += args.batch_size
                pool, head = apool, 1
            xb = torch.from_numpy(pool.get_batch(bidx).astype(np.float32) / 255.0).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(pool.labels[bidx].astype(np.int64)).to(device, non_blocking=True)
            xb = gpu_augment(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                emb, lk, la = model(xb)
                logits = lk if head == 0 else la
                loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                if head == 0 and wh is not None:
                    l_fam, l_w = wh.losses(lk, yb)
                    loss = loss + args.lambda_fam * l_fam + args.lambda_weight * l_w
                    if sampler is not None and args.lambda_sup > 0:
                        loss = loss + args.lambda_sup * supcon_loss(emb.float(), yb, args.sup_temp)
                if args.kd_alpha > 0:
                    with torch.no_grad():
                        tl = (t_kanji(xb)[1] if head == 0 else t_kana(xb)[1]).float()
                    T = args.kd_temp
                    kl = F.kl_div(F.log_softmax(logits.float() / T, dim=1), F.softmax(tl / T, dim=1), reduction="batchmean") * (T * T)
                    loss = loss + args.kd_alpha * kl
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            gstep += 1
            lv = float(loss.detach()); acc = int((logits.detach().argmax(1) == yb).sum())
            if head == 0:
                loss_k += lv * len(yb); acc_k += acc; n_k += len(yb)
            else:
                loss_a += lv * len(yb); acc_a += acc; n_a += len(yb)
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch}/{args.epochs} step {step+1}/{steps_per_epoch} | kanji loss {loss_k/max(1,n_k):.4f} acc {acc_k/max(1,n_k)*100:.2f}% | kana loss {loss_a/max(1,n_a):.4f} acc {acc_a/max(1,n_a)*100:.2f}% | lr {lr:.2e} {time.time()-t_ep:.1f}s", flush=True)

        proto_k, proto_a, ev = evaluate()
        kd = ev["kanji_dev_proto"]; kv = ev["kana_val_proto"]
        score = (kd["top1"] + ev["kanji_tiny_val_proto"]["top1"] + kv["top1"]) / 3.0
        guard_ok = (kd["top1"] >= args.guard_kanji) and (ev["kanji_tiny_val_proto"]["top1"] >= args.guard_kanji_tiny) and (kv["top1"] >= args.guard_kana)
        keep = bool(guard_ok and score > best)
        if keep:
            best = score; best_epoch = epoch
            save_ckpt(out_dir / "best_model.pt", epoch, proto_k, proto_a, ev)
        row = {"epoch": epoch, "train_seconds": round(time.time() - t_ep, 1),
               "kanji_loss": loss_k / max(1, n_k), "kanji_acc": acc_k / max(1, n_k),
               "kana_loss": loss_a / max(1, n_a), "kana_acc": acc_a / max(1, n_a),
               "score": score, "guard_ok": bool(guard_ok), "kept": keep, **ev}
        history.append(row)
        extra = ""
        if wh is not None:
            extra = f" | dev fam {ev['kanji_dev_family_logits']['top1']*100:.2f} wt {ev['kanji_dev_weight']['top1']*100:.2f} | tiny fam {ev['kanji_tiny_val_family_logits']['top1']*100:.2f} wt {ev['kanji_tiny_val_weight']['top1']*100:.2f}"
        print(f"EVAL epoch {epoch}: kanji dev proto {kd['top1']*100:.2f}/{kd['top3']*100:.2f} logits {ev['kanji_dev_logits']['top1']*100:.2f} | tiny_val proto {ev['kanji_tiny_val_proto']['top1']*100:.2f}/{ev['kanji_tiny_val_proto']['top3']*100:.2f} | uta_val proto {ev['kanji_uta_val_proto']['top1']*100:.2f} | kana_val proto {kv['top1']*100:.2f}/{kv['top3']*100:.2f} | score {score*100:.2f} guard {'OK' if guard_ok else 'FAIL'} -> {'KEPT' if keep else 'discarded'}{extra}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # finalize: only best epoch is kept; mark the rest as discarded
    for row in history:
        row["kept"] = (row["epoch"] == best_epoch)
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({
        "run_name": args.run_name, "params": n_params, "best_epoch": best_epoch, "best_score": best,
        "kept_epochs": ([best_epoch] if best_epoch else []), "discarded_epochs": [r["epoch"] for r in history if r["epoch"] != best_epoch],
        "teacher_baselines": base, "best_row": next((r for r in history if r["epoch"] == best_epoch), None),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DUAL_TRAIN_DONE {args.run_name} params {n_params:,} best_epoch {best_epoch} score {best*100:.2f} (discarded {len(history)-1} epochs)", flush=True)


if __name__ == "__main__":
    main()
