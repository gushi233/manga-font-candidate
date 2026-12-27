"""Build KANA training caches for the kana font library (design-group classes).

Sources written under lyrics_font_v3/cache/:
  kana_clean : every library font x every supported kana char, clean 128px render (prototypes)
  kana_tiny  : same chars x N_REPS P0-style tiny degraded renders (12-38px + blur/JPEG/noise/rotate)
  kana_val   : per font 24 sampled chars x 1 tiny degraded render (synthetic selection only)
Also writes kana_classes.json (class = identical kana design group) and kana_valid.npy.

Kana chars exclude 'ー' (U+30FC) and '・' (U+30FB) (they carry weight 0 in the sentence policy).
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
LIB = HERE / "kana_font_lib.json"

N_REPS = 5
VAL_CHARS = 24
HIRA = [chr(c) for c in range(0x3041, 0x3097)]
KATA = [chr(c) for c in range(0x30A1, 0x30FB)]
KANA_TRAIN = HIRA + KATA

_CFG = {}


def _init(cache_dir: str):
    _CFG["cache"] = cache_dir
    _CFG["mm"] = {}


def _mem(name):
    mm = _CFG["mm"].get(name)
    if mm is None:
        p = Path(_CFG["cache"]) / f"{name}.npy"
        n = p.stat().st_size // (96 * 96)
        mm = np.memmap(p, dtype=np.uint8, mode="r+", shape=(n, 96, 96))
        _CFG["mm"][name] = mm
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
        if done % 20000 < chunk:
            print(f"  {label}: {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  {label}: DONE {done}/{len(items)} in {time.time()-t0:.1f}s", flush=True)


def main():
    lib = json.loads(LIB.read_text(encoding="utf-8"))
    fonts = lib["fonts"]
    # ---- classes = design groups (identical kana designs share one class) ----
    groups = {}
    for f in fonts:
        groups.setdefault(f["design_group"], []).append(f)
    def gkey(g):
        fs = groups[g]
        return (0 if any(x["source"] == "local93" for x in fs) else 1, min(x["postscript"] for x in fs))
    ordered = sorted(groups, key=gkey)
    classes = []
    for slot, g in enumerate(ordered):
        fs = groups[g]
        classes.append({
            "slot": slot, "design_group": g,
            "postscript": fs[0]["postscript"],
            "members": [x["postscript"] for x in fs],
            "kana_ids": [x["kana_id"] for x in fs],
            "source": "local93" if any(x["source"] == "local93" for x in fs) else "external",
        })
    g2slot = {c["design_group"]: c["slot"] for c in classes}
    for f in fonts:
        f["slot"] = g2slot[f["design_group"]]
    (HERE / "kana_classes.json").write_text(json.dumps({
        "n_classes": len(classes), "classes": classes,
        "n_fonts": len(fonts),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"kana classes (design groups) = {len(classes)}  fonts = {len(fonts)}", flush=True)

    # ---- job lists ----
    meta = {"kana_clean": [], "kana_tiny": [], "kana_val": []}
    jobs = {"kana_clean": [], "kana_tiny": [], "kana_val": []}
    t0 = time.time()
    for f in fonts:
        cm = PC.font_cmap(f["path"], f["face"])
        chars = [ch for ch in KANA_TRAIN if ord(ch) in cm]
        if not chars:
            continue
        fid = f["kana_id"]; ps = f["postscript"]; slot = f["slot"]
        for ch in chars:
            idx = len(meta["kana_clean"])
            meta["kana_clean"].append({"index": idx, "kana_id": fid, "postscript": ps, "source": f["source"],
                                       "slot": slot, "character": ch, "codepoint": f"U+{ord(ch):04X}",
                                       "kind": "clean128", "font_size": 128, "seed": 0})
            jobs["kana_clean"].append(("kana_clean", idx, f["path"], f["face"], ch, 128, 0, "clean128"))
            for rep in range(N_REPS):
                rng = random.Random(420000 + fid * 100003 + ord(ch) * 7 + rep)
                size = rng.choices(P0.SIZES, weights=P0.SIZE_WEIGHTS)[0]
                seed = 520000 + fid * 7919 + ord(ch) * 31 + rep * 104729
                idx = len(meta["kana_tiny"])
                meta["kana_tiny"].append({"index": idx, "kana_id": fid, "postscript": ps, "source": f["source"],
                                          "slot": slot, "character": ch, "codepoint": f"U+{ord(ch):04X}",
                                          "kind": "tiny_degraded", "font_size": size, "seed": seed})
                jobs["kana_tiny"].append(("kana_tiny", idx, f["path"], f["face"], ch, size, seed, "tiny"))
        rng = random.Random(310000 + fid)
        val_chars = rng.sample(chars, min(VAL_CHARS, len(chars)))
        for j, ch in enumerate(val_chars):
            size = rng.choices(P0.SIZES, weights=P0.SIZE_WEIGHTS)[0]
            seed = 380000 + fid * 7919 + j * 104729
            idx = len(meta["kana_val"])
            meta["kana_val"].append({"index": idx, "kana_id": fid, "postscript": ps, "source": f["source"],
                                     "slot": slot, "character": ch, "codepoint": f"U+{ord(ch):04X}",
                                     "kind": "tiny_val", "font_size": size, "seed": seed})
            jobs["kana_val"].append(("kana_val", idx, f["path"], f["face"], ch, size, seed, "tiny"))
    for k, v in meta.items():
        print(f"  {k}: {len(v)} rows", flush=True)
    print(f"prep {time.time()-t0:.1f}s", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    for name, rows in meta.items():
        n = len(rows)
        np.memmap(CACHE / f"{name}.npy", dtype=np.uint8, mode="w+", shape=(n, 96, 96))
        np.save(CACHE / f"{name}_labels.npy", np.array([r["slot"] for r in rows], dtype=np.int16))
        with (CACHE / f"{name}_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    with ProcessPoolExecutor(max_workers=10, initializer=_init, initargs=(str(CACHE),)) as pool:
        for name in ("kana_clean", "kana_tiny", "kana_val"):
            _run(pool, jobs[name], name)

    # ---- validity mask (blank/failed renders) ----
    for name in ("kana_clean", "kana_tiny", "kana_val"):
        mm = np.memmap(CACHE / f"{name}.npy", dtype=np.uint8, mode="r", shape=(len(meta[name]), 96, 96))
        valid = np.array([bool(mm[i].any()) for i in range(len(mm))], dtype=bool)
        np.save(CACHE / f"{name}_valid.npy", valid)
        print(f"  {name}: valid {int(valid.sum())}/{len(valid)}", flush=True)
    print("KANA_CACHE_DONE", flush=True)


if __name__ == "__main__":
    main()
