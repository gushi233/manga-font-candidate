"""P0 caches:
  1) uta_extra : Uta train variants outline / shadow / texture_halftone_scanline / occlusion (aligned_desp)
  2) tiny_train: 93 fonts x inventory chars x 2 degraded tiny glyphs (10-38px render + blur/JPEG/noise/rotate -> aligned_desp)
  3) tiny_val  : 93 fonts x 24 chars degraded tiny glyphs for P0 model selection (synthetic, not test3)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import prepare_cache as PC

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
UTA_DIR = PC.UTA_DIR
EXTRA_VARIANTS = ("outline", "shadow", "texture_halftone_scanline", "occlusion")
SIZES = list(range(12, 39))
SIZE_WEIGHTS = []
for s in SIZES:
    if s <= 17:
        SIZE_WEIGHTS.append(1.0)
    elif s <= 23:
        SIZE_WEIGHTS.append(2.2)
    elif s <= 29:
        SIZE_WEIGHTS.append(2.6)
    elif s <= 35:
        SIZE_WEIGHTS.append(1.2)
    else:
        SIZE_WEIGHTS.append(0.5)

_FC = {}
_FO = []
CFG = {}


def _init(cache_dir: str):
    CFG["cache"] = cache_dir
    CFG["mm"] = {}


def _mem(name):
    mm = CFG["mm"].get(name)
    if mm is None:
        p = Path(CFG["cache"]) / f"{name}.npy"
        n = p.stat().st_size // (96 * 96)
        mm = np.memmap(p, dtype=np.uint8, mode="r+", shape=(n, 96, 96))
        CFG["mm"][name] = mm
    return mm


def _font(path, face, size):
    k = (path, face, size)
    f = _FC.get(k)
    if f is None:
        if len(_FO) >= 48:
            old = _FO.pop(0); _FC.pop(old, None)
        f = ImageFont.truetype(path, size, index=face)
        _FC[k] = f; _FO.append(k)
    return f


def render_tiny(path, face, ch, size, seed):
    """Render one char at small px size on a small white canvas, then degrade like a tiny manga glyph."""
    rng = random.Random(seed)
    f = _font(path, face, size)
    box = f.getbbox(ch)
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 1 or h < 1:
        return None
    margin = 5
    im = Image.new("L", (w + 2 * margin, h + 2 * margin), 255)
    ImageDraw.Draw(im).text((margin - box[0], margin - box[1]), ch, font=f, fill=0)
    # slight rotation sometimes
    if rng.random() < 0.25:
        im = im.rotate(rng.uniform(-2.0, 2.0), resample=Image.Resampling.BILINEAR, fillcolor=255)
    # blur (at small scale this is strong after upscaling)
    if rng.random() < 0.7:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.85)))
    # JPEG
    if rng.random() < 0.7:
        buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=rng.randint(35, 85)); buf.seek(0)
        im = Image.open(buf).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    if rng.random() < 0.5:
        arr = arr + np.random.default_rng(seed + 17).normal(0.0, rng.uniform(1.0, 6.0), arr.shape)
    if rng.random() < 0.3:
        g = rng.uniform(0.85, 1.18)
        arr = (arr - 255.0) * g + 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _do_extra(items):
    mm = _mem("uta_extra")
    for idx, rel in items:
        im = Image.open(UTA_DIR / rel).convert("L")
        mm[idx] = PC.prep(im)
    return len(items)


def _do_tiny(items):
    for name, idx, path, face, ch, size, seed in items:
        im = render_tiny(path, face, ch, size, seed)
        _mem(name)[idx] = 0 if im is None else PC.prep(im)
    return len(items)


def _run(pool, fn, items, label, chunk=400):
    t0 = time.time(); chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]; done = 0
    for got in pool.map(fn, chunks):
        done += got
        if done % 20000 < chunk:
            print(f"  {label}: {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  {label}: DONE {done}/{len(items)} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", default="all")  # all | extra | tiny
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    import torch
    ck = torch.load(PC.UTA_CKPT, map_location="cpu", weights_only=False)
    font_names = list(ck["font_names"]); c2i = {n: i for i, n in enumerate(font_names)}
    fonts = PC.load_fonts()
    inv = json.loads((HERE / "char_inventory.json").read_text(encoding="utf-8"))["chars"]

    # ---------------- extra Uta variants ----------------
    extra_rows = [r for r in csv.DictReader(open(UTA_DIR / "train.csv", encoding="utf-8-sig", newline="")) if r["variant"] in EXTRA_VARIANTS]
    # ---------------- tiny train jobs ----------------
    tiny_meta = []; tiny_jobs = []
    t0 = time.time()
    for fi, fid in enumerate(font_names):
        f = fonts[fid]; cm = PC.font_cmap(f["path"], f["face"])
        for ch in inv:
            if ord(ch) not in cm:
                continue
            for rep in range(2):
                rng = random.Random(810000 + fi * 100003 + ord(ch) * 7 + rep)
                size = rng.choices(SIZES, weights=SIZE_WEIGHTS)[0]
                seed = 910000 + fi * 7919 + ord(ch) * 31 + rep * 104729
                idx = len(tiny_meta)
                tiny_meta.append({"index": idx, "font_id": fid, "postscript": f["postscript"], "slot": c2i[fid],
                                  "character": ch, "codepoint": f"U+{ord(ch):04X}", "font_size": size, "kind": "tiny_degraded", "seed": seed})
                tiny_jobs.append(("tiny_train", idx, f["path"], f["face"], ch, size, seed))
    # ---------------- tiny val jobs ----------------
    val_meta = []; val_jobs = []
    for fi, fid in enumerate(font_names):
        f = fonts[fid]; cm = PC.font_cmap(f["path"], f["face"])
        supported = [ch for ch in inv if ord(ch) in cm]
        rng = random.Random(550000 + fi)
        chars = rng.sample(supported, min(24, len(supported)))
        for j, ch in enumerate(chars):
            size = rng.choices(SIZES, weights=SIZE_WEIGHTS)[0]
            seed = 660000 + fi * 7919 + j * 104729
            idx = len(val_meta)
            val_meta.append({"index": idx, "font_id": fid, "postscript": f["postscript"], "slot": c2i[fid],
                             "character": ch, "codepoint": f"U+{ord(ch):04X}", "font_size": size, "kind": "tiny_val", "seed": seed})
            val_jobs.append(("tiny_val", idx, f["path"], f["face"], ch, size, seed))
    print(f"extra={len(extra_rows)} tiny_train={len(tiny_jobs)} tiny_val={len(val_jobs)} (prep {time.time()-t0:.1f}s)", flush=True)

    only = args.only
    if only in ("all", "extra"):
        n = len(extra_rows)
        np.memmap(CACHE / "uta_extra.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / "uta_extra_labels.npy", np.array([c2i[r["font_id"]] for r in extra_rows], dtype=np.int16))
        with (CACHE / "uta_extra_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["index", "font_id", "slot", "variant", "character", "group", "codepoint", "relative_path"])
            w.writeheader()
            for i, r in enumerate(extra_rows):
                w.writerow({"index": i, "font_id": r["font_id"], "slot": c2i[r["font_id"]], "variant": r["variant"],
                            "character": r["character"], "group": r["group"], "codepoint": r["codepoint"], "relative_path": r["relative_path"]})
    if only in ("all", "tiny"):
        for name, meta in (("tiny_train", tiny_meta), ("tiny_val", val_meta)):
            n = len(meta)
            np.memmap(CACHE / f"{name}.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
            np.save(CACHE / f"{name}_labels.npy", np.array([m["slot"] for m in meta], dtype=np.int16))
            with (CACHE / f"{name}_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(meta[0].keys())); w.writeheader(); w.writerows(meta)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(str(CACHE),)) as pool:
        if only in ("all", "extra"):
            _run(pool, _do_extra, [(i, r["relative_path"]) for i, r in enumerate(extra_rows)], "uta_extra")
        if only in ("all", "tiny"):
            _run(pool, _do_tiny, tiny_jobs, "tiny_train")
            _run(pool, _do_tiny, val_jobs, "tiny_val")
    print("P0_CACHE_DONE", flush=True)


if __name__ == "__main__":
    main()
