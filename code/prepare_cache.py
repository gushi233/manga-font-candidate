"""Precompute aligned_desp 96x96 uint8 tensors for all training/validation sources.

Sources:
  uta_train     : Uta train.csv rows, 5 clean/mild variants (aligned_desp)
  uta_val_clean : Uta validation.csv variant=clean (monitoring only)
  yw_train      : youwang_training_dataset train split (aligned_desp)
  lyrics_train  : newly rendered lyrics-inventory glyphs for all 93 fonts:
                  clean128 + small(44..56px, like the lyrics test lines)
                  + (non-Uta-pool chars) size_small_tight / blur_gray / jpeg_lowres

Writes memmaps under lyrics_font_v3/cache/ and *_meta.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
CACHE = HERE / "cache"
UTA_DIR = Path("data/youwang_uta_single_v1/dataset")  # optional local training data, not shipped
UTA_INFO = PROJ / "youwang_uta_single_v1" / "dataset" / "dataset_info.json"
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
YW_DIR = PROJ / "youwang_training_dataset"
UTA_CKPT = PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt"

sys.path.insert(0, str(PROJ))
from review_preprocess import preprocess_web_image  # noqa: E402

UTA_VARIANTS = ("clean", "size_small_tight", "size_large_loose_aspect_rotate", "blur_gray", "jpeg_lowres")
SMALL_SIZES = (44, 48, 52, 56)
CELL = 160


def load_fonts():
    fonts = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        fid = r["font_id"]
        if fid not in fonts:
            fonts[fid] = {"font_id": fid, "family": r["family"], "postscript": r["postscript"],
                          "path": r["source_file"], "face": int(r["face"])}
    return fonts


def font_cmap(path, face):
    ft = TTFont(path, fontNumber=face, lazy=True)
    cm = set()
    for t in ft["cmap"].tables:
        cm.update(t.cmap.keys())
    ft.close()
    return cm


_FONT_CACHE = {}
_FONT_ORDER = []


def _get_font(path, face, size):
    key = (path, face, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        if len(_FONT_ORDER) >= 12:
            old = _FONT_ORDER.pop(0)
            _FONT_CACHE.pop(old, None)
        f = ImageFont.truetype(path, size, index=face)
        _FONT_CACHE[key] = f
        _FONT_ORDER.append(key)
    return f


def render_clean128(path, face, ch, size=128):
    f = _get_font(path, face, size)
    box = f.getbbox(ch)
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 1 or h < 1 or w > CELL * 2 or h > CELL * 2:
        return None
    im = Image.new("L", (CELL, CELL), 255)
    ImageDraw.Draw(im).text(((CELL - w) // 2 - box[0], (CELL - h) // 2 - box[1]), ch, font=f, fill=0)
    return im


def render_small(path, face, ch, size):
    f = _get_font(path, face, size)
    box = f.getbbox(ch)
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 1 or h < 1:
        return None
    canvas = size * 2 + 80
    im = Image.new("L", (canvas, canvas), 255)
    ImageDraw.Draw(im).text(((canvas - w) // 2 - box[0], (canvas - h) // 2 - box[1]), ch, font=f, fill=0)
    return im


def augment(im, variant, rng):
    if variant == "clean":
        return im
    if variant == "size_small_tight":
        box = Image.eval(im, lambda v: 255 if v < 225 else 0).getbbox()
        if not box:
            return im
        glyph = im.crop(box)
        scale = rng.uniform(.65, .9)
        margin = rng.randint(2, 7)
        sx = scale * rng.uniform(.9, 1.1)
        sy = scale * rng.uniform(.9, 1.1)
        glyph = glyph.resize((max(1, int(glyph.width * sx)), max(1, int(glyph.height * sy))), Image.Resampling.LANCZOS)
        maxdim = CELL - 2 * margin
        fit = min(1, maxdim / max(glyph.size))
        glyph = glyph.resize((max(1, int(glyph.width * fit)), max(1, int(glyph.height * fit))), Image.Resampling.LANCZOS)
        out = Image.new("L", (CELL, CELL), 255)
        out.paste(glyph, ((CELL - glyph.width) // 2, (CELL - glyph.height) // 2))
        return out.rotate(rng.uniform(-.8, .8), resample=Image.Resampling.BILINEAR, fillcolor=255)
    if variant == "blur_gray":
        return ImageEnhance.Contrast(im.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .65)))).enhance(rng.uniform(.72, 1.22))
    if variant == "jpeg_lowres":
        scale = rng.uniform(.58, .88)
        sm = im.resize((int(CELL * scale), int(CELL * scale)), Image.Resampling.BILINEAR)
        b = io.BytesIO()
        sm.save(b, "JPEG", quality=rng.randint(58, 88))
        b.seek(0)
        return Image.open(b).convert("L").resize((CELL, CELL), Image.Resampling.BILINEAR)
    return im


def prep(im):
    t, _ = preprocess_web_image(im)
    return np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_CFG = {}


def _init(cache_dir: str):
    _CFG["cache"] = cache_dir
    _CFG["mm"] = {}


def _memmap(name, shape=None, dtype=np.uint8):
    mm = _CFG["mm"].get(name)
    if mm is None:
        path = Path(_CFG["cache"]) / f"{name}.npy"
        if shape is None:
            n = path.stat().st_size // (96 * 96)
            shape = (n, 96, 96)
        mm = np.memmap(path, dtype=dtype, mode="r+", shape=shape)
        _CFG["mm"][name] = mm
    return mm


def _do_uta(items):
    mm = _memmap("uta_train") if items[0][0] == "uta_train" else _memmap("uta_val_clean")
    for dst, idx, rel_path in items:
        im = Image.open(UTA_DIR / rel_path).convert("L")
        mm[idx] = prep(im)
    return len(items)


def _do_yw(items):
    mm = _memmap("yw_train")
    for dst, idx, rel_path in items:
        im = Image.open(YW_DIR / rel_path).convert("L")
        mm[idx] = prep(im)
    return len(items)


def _do_lyrics(items):
    mm = _memmap("lyrics_train")
    for dst, idx, path, face, ch, kind, size, seed in items:
        if kind == "clean128":
            im = render_clean128(path, face, ch, 128)
        elif kind == "small":
            im = render_small(path, face, ch, size)
        else:
            base = render_clean128(path, face, ch, 128)
            im = augment(base, kind, random.Random(seed)) if base is not None else None
        if im is None:
            mm[idx] = 0
        else:
            mm[idx] = prep(im)
    return len(items)


def _run(pool, fn, items, label, chunk=400):
    t0 = time.time()
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    done = 0
    for got in pool.map(fn, chunks):
        done += got
        if done % 20000 < chunk:
            print(f"  {label}: {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  {label}: DONE {done}/{len(items)} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", default="all")  # all | uta | yw | lyrics
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    import torch
    ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    font_names = list(ck["font_names"])
    c2i = {n: i for i, n in enumerate(font_names)}
    fonts = load_fonts()
    assert set(font_names) == set(fonts)

    # ---------------- metadata / job lists ----------------
    # Uta train
    uta_rows = [r for r in csv.DictReader(open(UTA_DIR / "train.csv", encoding="utf-8-sig", newline="")) if r["variant"] in UTA_VARIANTS]
    uta_val_rows = [r for r in csv.DictReader(open(UTA_DIR / "validation.csv", encoding="utf-8-sig", newline="")) if r["variant"] == "clean"]
    yw_rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")) if r["split"] == "train"]
    inv = json.loads((HERE / "char_inventory.json").read_text(encoding="utf-8"))["chars"]
    uta_pool = {ch for g in json.loads(UTA_INFO.read_text(encoding="utf-8"))["char_counts"].values() for ch in g}
    print(f"uta_train={len(uta_rows)} uta_val={len(uta_val_rows)} yw_train={len(yw_rows)} inventory={len(inv)}", flush=True)

    # Lyrics jobs
    lyr_meta = []
    lyr_jobs = []
    t0 = time.time()
    for fi, fid in enumerate(font_names):
        f = fonts[fid]
        cm = font_cmap(f["path"], f["face"])
        for ch in inv:
            if ord(ch) not in cm:
                continue
            rng = random.Random(900000 + fi * 100003 + ord(ch))
            size = rng.choice(SMALL_SIZES)
            kinds = [("clean128", 0), ("small", size)]
            if ch not in uta_pool:
                kinds += [("size_small_tight", 0), ("blur_gray", 0), ("jpeg_lowres", 0)]
            for kind, sz in kinds:
                idx = len(lyr_meta)
                seed = 700000 + fi * 7919 + ord(ch) * 31 + len(kind)
                lyr_meta.append({"index": idx, "font_id": fid, "postscript": f["postscript"], "slot": c2i[fid],
                                 "character": ch, "codepoint": f"U+{ord(ch):04X}", "kind": kind,
                                 "font_size": sz, "in_uta_pool": int(ch in uta_pool)})
                lyr_jobs.append((idx, f["path"], f["face"], ch, kind, sz, seed))
    print(f"lyrics jobs={len(lyr_jobs)} (prep {time.time()-t0:.1f}s)", flush=True)

    only = args.only
    if only in ("all", "uta"):
        n = len(uta_rows)
        np.memmap(CACHE / "uta_train.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / "uta_train_labels.npy", np.array([c2i[r["font_id"]] for r in uta_rows], dtype=np.int16))
        with (CACHE / "uta_train_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["index", "font_id", "slot", "variant", "character", "group", "codepoint", "relative_path"])
            w.writeheader()
            for i, r in enumerate(uta_rows):
                w.writerow({"index": i, "font_id": r["font_id"], "slot": c2i[r["font_id"]], "variant": r["variant"],
                            "character": r["character"], "group": r["group"], "codepoint": r["codepoint"], "relative_path": r["relative_path"]})
        nv = len(uta_val_rows)
        np.memmap(CACHE / "uta_val_clean.npy", dtype=np.uint8, mode="w+", shape=(nv, 96, 96))
        np.save(CACHE / "uta_val_clean_labels.npy", np.array([c2i[r["font_id"]] for r in uta_val_rows], dtype=np.int16))
        with (CACHE / "uta_val_clean_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["index", "font_id", "slot", "character", "group", "codepoint", "relative_path"])
            w.writeheader()
            for i, r in enumerate(uta_val_rows):
                w.writerow({"index": i, "font_id": r["font_id"], "slot": c2i[r["font_id"]], "character": r["character"],
                            "group": r["group"], "codepoint": r["codepoint"], "relative_path": r["relative_path"]})
    if only in ("all", "yw"):
        n = len(yw_rows)
        np.memmap(CACHE / "yw_train.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / "yw_train_labels.npy", np.array([c2i[r["font_id"]] for r in yw_rows], dtype=np.int16))
        with (CACHE / "yw_train_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["index", "font_id", "slot", "character", "group", "relative_image"])
            w.writeheader()
            for i, r in enumerate(yw_rows):
                w.writerow({"index": i, "font_id": r["font_id"], "slot": c2i[r["font_id"]], "character": r["character"],
                            "group": r["group"], "relative_image": r["relative_image"]})
    if only in ("all", "lyrics"):
        n = len(lyr_meta)
        np.memmap(CACHE / "lyrics_train.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / "lyrics_train_labels.npy", np.array([m["slot"] for m in lyr_meta], dtype=np.int16))
        with (CACHE / "lyrics_train_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(lyr_meta[0].keys()))
            w.writeheader(); w.writerows(lyr_meta)

    # flush header writes before workers map them
    for name in ("uta_train", "uta_val_clean", "yw_train", "lyrics_train"):
        p = CACHE / f"{name}.npy"
        if p.exists() and only in ("all", name.replace("uta_val_clean", "uta").replace("yw_train", "yw").replace("lyrics_train", "lyrics")):
            # ensure file size allocated
            mm = np.memmap(p, dtype=np.uint8, mode="r+")
            del mm

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(str(CACHE),)) as pool:
        if only in ("all", "uta"):
            _run(pool, _do_uta, [("uta_train", i, r["relative_path"]) for i, r in enumerate(uta_rows)], "uta_train")
            _run(pool, _do_uta, [("uta_val_clean", i, r["relative_path"]) for i, r in enumerate(uta_val_rows)], "uta_val_clean")
        if only in ("all", "yw"):
            _run(pool, _do_yw, [("yw_train", i, r["relative_image"]) for i, r in enumerate(yw_rows)], "yw_train")
        if only in ("all", "lyrics"):
            _run(pool, _do_lyrics, [("lyrics_train", idx, path, face, ch, kind, sz, seed) for (idx, path, face, ch, kind, sz, seed) in lyr_jobs], "lyrics_train")

    info = {
        "uta_train": len(uta_rows), "uta_val_clean": len(uta_val_rows), "yw_train": len(yw_rows),
        "lyrics_train": len(lyr_meta),
        "lyrics_kinds": {k: sum(1 for m in lyr_meta if m["kind"] == k) for k in sorted({m["kind"] for m in lyr_meta})},
    }
    (CACHE / "cache_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("CACHE_DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
