"""Audit external candidate fonts (ReQing / FZCuYuan etc. installed locally) against test3 real glyphs,
split by annotated face and script (kanji/kata/hira). Complements audit_reference.py (93 local Youwang faces).

Output: review_output/test3_reference_audit/audit_external_fonts.csv
"""
from __future__ import annotations

import csv
import glob
import io
import os
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
from review_preprocess import preprocess_web_image  # noqa: E402

QIETU = Path("data/qietu")  # optional local benchmark data, not shipped
AUDIT = PROJ / "review_output" / "test3_reference_audit"
BUCKETS = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64]
PROJ_PUNCT = set("。、，．！？!?「」『』（）()［］【】…ー・〜～：；／-")


def is_punct(ch):
    ch = ch.strip()
    return len(ch) >= 1 and all((c in PROJ_PUNCT) or unicodedata.category(c)[0] in ("P", "S") for c in ch)


def script(ch):
    c = ch[0]
    if 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF: return "kanji"
    if 0x30A0 <= ord(c) <= 0x30FF: return "kata"
    if 0x3040 <= ord(c) <= 0x309F: return "hira"
    return "other"


def bucket(raw):
    return min(BUCKETS, key=lambda s: abs(s - raw / 0.88))


def norm(canvas):
    ink = (255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0
    v = ink.ravel() - ink.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def main():
    ext = []
    for pat in (str(PROJ / "fonts" / "*.ttf"), str(PROJ / "fonts" / "*.TTF")):
        for p in glob.glob(pat):
            name = os.path.basename(p)
            if name.startswith("熱情") or "FZY4K" in name or "FZCuYuan" in name:
                ext.append((name, p))
    ext = sorted(set(ext))
    print("external fonts:", len(ext), flush=True)

    glyphs = list(csv.DictReader(open(AUDIT / "audit_glyphs.csv", encoding="utf-8-sig", newline="")))
    glyphs = [g for g in glyphs if len(g["char"]) == 1]
    man = {r["glyph_id"]: r for r in csv.DictReader(open(QIETU / "manifest.csv", encoding="utf-8-sig", newline=""))}
    z = zipfile.ZipFile(QIETU / "crops.zip")
    cache = {}
    def render_vec(name, path, ch, size):
        k = (name, size, ch)
        if k in cache: return cache[k]
        try:
            f = ImageFont.truetype(path, size)
        except Exception:
            cache[k] = None; return None
        bb = f.getbbox(ch); w, h = bb[2] - bb[0], bb[3] - bb[1]
        if w < 1 or h < 1:
            cache[k] = None; return None
        im = Image.new("L", (w + 16, h + 16), 255); ImageDraw.Draw(im).text((8 - bb[0], 8 - bb[1]), ch, font=f, fill=0)
        try:
            _, canvas = preprocess_web_image(im)
        except Exception:
            cache[k] = None; return None
        v = norm(canvas); cache[k] = v; return v

    by = defaultdict(list)
    for g in glyphs:
        g["_script"] = script(g["char"]); g["_size"] = bucket(int(g["raw_max"]))
        by[(g["annot_postscript"], g["_script"])].append(g)
    rows = []
    for (face, sc), gs in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1])):
        sims = defaultdict(list)
        for g in gs:
            actual = norm(Image.open(io.BytesIO(z.read(man[g["glyph_id"]]["preprocessed_path"]))).convert("L"))
            for name, p in ext:
                v = render_vec(name, p, g["char"], g["_size"])
                if v is not None:
                    sims[name].append(float(actual @ v))
        ranked = sorted([(float(np.mean(v)), name) for name, v in sims.items() if len(v) >= max(1, len(gs) // 2)], reverse=True)[:3]
        rows.append({"annot_postscript": face, "script": sc, "n": len(gs),
                     "local_annot_sim": round(float(np.mean([float(g["annot_sim"]) for g in gs])), 4),
                     "local_nearest_postscript": max(set(g["nearest_local_postscript"] for g in gs), key=[g["nearest_local_postscript"] for g in gs].count),
                     "local_nearest_sim": round(float(np.mean([float(g["nearest_sim"]) for g in gs])), 4),
                     "external_top1": f"{ranked[0][1]}:{ranked[0][0]:.4f}" if ranked else "",
                     "external_top2": f"{ranked[1][1]}:{ranked[1][0]:.4f}" if len(ranked) > 1 else "",
                     "external_top3": f"{ranked[2][1]}:{ranked[2][0]:.4f}" if len(ranked) > 2 else ""})
    with (AUDIT / "audit_external_fonts.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["n"] >= 10 or r["annot_postscript"] in ("YWHeiTI-Medium", "YWYuanTi-Medium", "YWYuanTi-Light", "YWZhuTi-Regular", "YWLeiGuiTi-Bold", "YWYaSongTi-Medium"):
            print(f"{r['annot_postscript']:22s} {r['script']:5s} n={r['n']:3d} | local annot {r['local_annot_sim']:.3f} nearest93 {r['local_nearest_postscript']}:{r['local_nearest_sim']:.3f} | ext {r['external_top1']} ; {r['external_top2']}")
    print("wrote", AUDIT / "audit_external_fonts.csv")


if __name__ == "__main__":
    main()
