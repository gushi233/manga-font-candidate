"""Build the KANA font library (fonts that actually contain kana glyphs).

Library = local 93 Youwang faces (manifest) + external installed fonts (ReQing / FZCuYuan / FZY4K).
Fonts WITHOUT kana coverage (e.g. 熱情儷中宋/粗圓/粗宋/粗黑/細黑/金黑) are detected via cmap and
EXCLUDED from the kana library (they stay in the kanji library only).

Also detects identical kana designs (e.g. several faces sharing one kana set) via a render hash
of a few sample kana, recorded as `design_group`.

Output: lyrics_font_v3/kana_font_lib.json
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
OUT = HERE / "kana_font_lib.json"

# kana ranges: hiragana U+3041..U+3096, katakana U+30A1..U+30FA (ー U+30FC and ・ U+30FB excluded)
HIRA = [chr(c) for c in range(0x3041, 0x3097)]
KATA = [chr(c) for c in range(0x30A1, 0x30FB)]
KANA_TRAIN = HIRA + KATA
SAMPLE = ["あ", "い", "う", "か", "き", "く", "ア", "イ", "ウ", "カ", "キ", "ク"]

FONT_DIRS = [str(PROJ / "fonts")]


def cmap_of(path: str, face: int = 0) -> set[int]:
    ft = TTFont(path, fontNumber=face, lazy=True)
    try:
        cm = set()
        for t in ft["cmap"].tables:
            cm.update(t.cmap.keys())
        return cm
    finally:
        ft.close()


def kana_coverage(path: str, face: int = 0):
    cm = cmap_of(path, face)
    nh = sum(1 for c in HIRA if ord(c) in cm)
    nk = sum(1 for c in KATA if ord(c) in cm)
    return nh, nk


def renders_kana(path: str, face: int = 0) -> bool:
    """cmap coverage is not enough: some fonts declare kana but draw blank glyphs (e.g. 熱情俪中黑V1.0).
    Require at least 2 of 4 probe kana to actually produce ink."""
    try:
        f = ImageFont.truetype(path, 48, index=face)
    except Exception:
        return False
    ok = 0
    for ch in ("あ", "い", "ア", "イ"):
        im = Image.new("L", (96, 96), 255)
        try:
            ImageDraw.Draw(im).text((16, 8), ch, font=f, fill=0)
        except Exception:
            continue
        if (np.asarray(im) < 128).sum() >= 8:
            ok += 1
    return ok >= 2


def find_external():
    ext = []
    for d in FONT_DIRS:
        for p in glob.glob(os.path.join(d, "*.ttf")) + glob.glob(os.path.join(d, "*.TTF")) + glob.glob(os.path.join(d, "*.otf")) + glob.glob(os.path.join(d, "*.OTF")):
            name = os.path.basename(p)
            if name.startswith("熱情") or "FZY4K" in name or "FZCuYuan" in name:
                ext.append((name, p))
    # dedupe by basename (same font installed in both user + system dirs)
    seen = {}
    for name, p in sorted(ext):
        seen.setdefault(name, p)
    return sorted(seen.items())


def design_hash(path: str, face: int = 0):
    """md5 of rendered sample kana (binary 64px) -> identical kana designs share a group."""
    h = hashlib.md5()
    try:
        f = ImageFont.truetype(path, 64, index=face)
    except Exception:
        return None
    for ch in SAMPLE:
        im = Image.new("L", (96, 96), 255)
        try:
            ImageDraw.Draw(im).text((16, 8), ch, font=f, fill=0)
        except Exception:
            return None
        h.update(im.tobytes())
    return h.hexdigest()[:12]


def main():
    lib = []
    seen_ps = set()
    # ---- local 93 (manifest, unique postscript) ----
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps = r["postscript"]
        if ps in seen_ps:
            continue
        seen_ps.add(ps)
        path = r["source_file"]
        face = int(r["face"])
        try:
            nh, nk = kana_coverage(path, face)
        except Exception as e:
            nh, nk = 0, 0
            print("  [warn] local cmap fail", ps, e, flush=True)
        lib.append({
            "source": "local93", "postscript": ps, "family": r["family"],
            "path": path, "face": face,
            "n_hira": nh, "n_kata": nk, "has_kana": (nh + nk) > 0 and renders_kana(path, face),
            "kana_total": nh + nk,
        })
    print("local fonts:", len(lib), "with kana:", sum(1 for x in lib if x["has_kana"]), flush=True)

    # ---- external ----
    ext = find_external()
    print("external files:", len(ext), flush=True)
    for name, path in ext:
        try:
            nh, nk = kana_coverage(path, 0)
        except Exception as e:
            nh, nk = 0, 0
            print("  [warn] external cmap fail", name, e, flush=True)
        lib.append({
            "source": "external", "postscript": os.path.splitext(name)[0], "family": os.path.splitext(name)[0],
            "path": path, "face": 0,
            "n_hira": nh, "n_kata": nk, "has_kana": (nh + nk) > 0 and renders_kana(path, 0),
            "kana_total": nh + nk,
        })

    # ---- exclude fonts without kana ----
    excluded = [x for x in lib if not x["has_kana"]]
    lib = [x for x in lib if x["has_kana"]]
    for x in excluded:
        print("  EXCLUDED (no kana):", x["source"], x["postscript"], flush=True)

    # ---- design hash + dedupe groups ----
    for x in lib:
        x["design_hash"] = design_hash(x["path"], x["face"])
    # assign kana_id sorted: local first then external, stable by postscript
    lib.sort(key=lambda x: (0 if x["source"] == "local93" else 1, x["postscript"]))
    groups = {}
    for x in lib:
        dh = x["design_hash"] or ("nohash_" + x["postscript"])
        x["design_group"] = dh
        groups.setdefault(dh, []).append(x["postscript"])
    for i, x in enumerate(lib):
        x["kana_id"] = i
    # mark duplicate designs (group size > 1)
    for x in lib:
        g = groups[x["design_group"]]
        x["design_group_size"] = len(g)
        x["design_group_members"] = g

    out = {
        "kana_chars": {"hira": HIRA, "kata": KATA, "n_hira": len(HIRA), "n_kata": len(KATA)},
        "excluded_no_kana": [{"source": x["source"], "postscript": x["postscript"], "path": x["path"]} for x in excluded],
        "n_fonts": len(lib),
        "n_local": sum(1 for x in lib if x["source"] == "local93"),
        "n_external": sum(1 for x in lib if x["source"] == "external"),
        "n_design_groups": len(groups),
        "fonts": lib,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"KANA_LIB fonts={len(lib)} local={out['n_local']} external={out['n_external']} groups={len(groups)} excluded={len(excluded)}", flush=True)
    for x in lib:
        if x["source"] == "external":
            print(f"  ext {x['postscript']:28s} hira={x['n_hira']:2d} kata={x['n_kata']:2d} group={x['design_group']} size={x['design_group_size']}", flush=True)
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    print("duplicate kana design groups:", json.dumps(dups, ensure_ascii=False)[:2000], flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
