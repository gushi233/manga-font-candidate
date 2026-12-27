"""Render training/val caches for the 3 new fonts (slots 93-95) in the same format as existing caches.

  cache/newfonts_kanji      : clean128 x1 + tiny degraded x4 per inventory kanji char (train chars only)
  cache/newfonts_kanji_val  : held-out 24 chars per font x 3 tiny degraded renders
"""
from __future__ import annotations

import csv
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import prepare_cache as PC
import prepare_p0_cache as P0

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
FL = json.loads((HERE / "font_list_96.json").read_text(encoding="utf-8"))
NEW = [f for f in FL["fonts"] if f["source"] == "added96"]
N_TINY = 4
VAL_CHARS = 24


def is_kanji(ch):
    c = ch[0]
    return 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF


_CFG = {}


def _init(cache_dir):
    _CFG["cache"] = cache_dir; _CFG["mm"] = {}


def _mem(name):
    mm = _CFG["mm"].get(name)
    if mm is None:
        p = Path(_CFG["cache"]) / f"{name}.npy"
        n = p.stat().st_size // (96 * 96)
        mm = np.memmap(p, dtype=np.uint8, mode="r+", shape=(n, 96, 96)); _CFG["mm"][name] = mm
    return mm


def _do(items):
    for name, idx, path, face, ch, size, seed, kind in items:
        try:
            if kind == "clean128":
                im = PC.render_clean128(path, face, ch, 128)
            else:
                im = P0.render_tiny(path, face, ch, size, seed)
            _mem(name)[idx] = 0 if im is None else PC.prep(im)
        except Exception:
            _mem(name)[idx] = 0
    return len(items)


def _run(pool, items, label, chunk=400):
    t0 = time.time(); chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]; done = 0
    for got in pool.map(_do, chunks):
        done += got
    print(f"  {label}: DONE {done}/{len(items)} in {time.time()-t0:.1f}s", flush=True)


def main():
    inv = [ch for ch in json.loads((HERE / "char_inventory.json").read_text(encoding="utf-8"))["chars"] if is_kanji(ch)]
    meta = {"newfonts_kanji": [], "newfonts_kanji_val": []}
    jobs = {"newfonts_kanji": [], "newfonts_kanji_val": []}
    for k, f in enumerate(NEW):
        cm = PC.font_cmap(f["path"], f["face"])
        chars = [ch for ch in inv if ord(ch) in cm]
        rng = random.Random(770000 + k)
        val_chars = set(rng.sample(chars, min(VAL_CHARS, len(chars))))
        train_chars = [ch for ch in chars if ch not in val_chars]
        for ch in train_chars:
            idx = len(meta["newfonts_kanji"])
            meta["newfonts_kanji"].append({"index": idx, "font_id": f["font_id"], "postscript": f["postscript"], "slot": f["slot"],
                                           "character": ch, "codepoint": f"U+{ord(ch):04X}", "kind": "clean128", "font_size": 128, "seed": 0})
            jobs["newfonts_kanji"].append(("newfonts_kanji", idx, f["path"], f["face"], ch, 128, 0, "clean128"))
            for rep in range(N_TINY):
                r2 = random.Random(990000 + k * 100003 + ord(ch) * 7 + rep)
                size = r2.choices(P0.SIZES, weights=P0.SIZE_WEIGHTS)[0]
                seed = 991000 + k * 7919 + ord(ch) * 31 + rep * 104729
                idx = len(meta["newfonts_kanji"])
                meta["newfonts_kanji"].append({"index": idx, "font_id": f["font_id"], "postscript": f["postscript"], "slot": f["slot"],
                                               "character": ch, "codepoint": f"U+{ord(ch):04X}", "kind": "tiny_degraded", "font_size": size, "seed": seed})
                jobs["newfonts_kanji"].append(("newfonts_kanji", idx, f["path"], f["face"], ch, size, seed, "tiny"))
        for ch in sorted(val_chars):
            for rep in range(3):
                r2 = random.Random(550000 + k * 7919 + ord(ch) * 3 + rep)
                size = r2.choices(P0.SIZES, weights=P0.SIZE_WEIGHTS)[0]
                seed = 551000 + k * 7919 + ord(ch) * 31 + rep * 104729
                idx = len(meta["newfonts_kanji_val"])
                meta["newfonts_kanji_val"].append({"index": idx, "font_id": f["font_id"], "postscript": f["postscript"], "slot": f["slot"],
                                                   "character": ch, "codepoint": f"U+{ord(ch):04X}", "kind": "tiny_val", "font_size": size, "seed": seed})
                jobs["newfonts_kanji_val"].append(("newfonts_kanji_val", idx, f["path"], f["face"], ch, size, seed, "tiny"))
    for name, rows in meta.items():
        print(name, len(rows), flush=True)
        n = len(rows)
        np.memmap(CACHE / f"{name}.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / f"{name}_labels.npy", np.array([r["slot"] for r in rows], dtype=np.int16))
        with (CACHE / f"{name}_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with ProcessPoolExecutor(max_workers=10, initializer=_init, initargs=(str(CACHE),)) as pool:
        for name in ("newfonts_kanji", "newfonts_kanji_val"):
            _run(pool, jobs[name], name)
    for name in ("newfonts_kanji", "newfonts_kanji_val"):
        mm = np.memmap(CACHE / f"{name}.npy", dtype=np.uint8, mode="r", shape=(len(meta[name]), 96, 96))
        valid = np.array([bool(mm[i].any()) for i in range(len(mm))], dtype=bool)
        print(f"  {name}: valid {int(valid.sum())}/{len(valid)}", flush=True)
    print("NEWFONTS_CACHE_DONE")


if __name__ == "__main__":
    main()
