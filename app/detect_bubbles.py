"""Speech-bubble based text-box detection: white enclosed regions that contain sparse small glyph components."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect_boxes import ccl, stats  # noqa: E402


def glyph_mask(gray, dark_thr=150, stroke_k=7):
    dark = gray < dark_thr
    ink = Image.fromarray((dark * 255).astype(np.uint8))
    gmask = np.asarray(ink.filter(ImageFilter.MaxFilter(stroke_k))) > 0
    glab, gn = ccl(gmask)
    x0, x1, y0, y1, area = stats(glab, gn)
    w = x1 - x0 + 1; h = y1 - y0 + 1
    good = np.zeros(gn + 1, bool)
    good[1:] = (area[1:] >= 18) & (w[1:] >= 5) & (h[1:] >= 5) & (w[1:] <= 80) & (h[1:] <= 80) & \
               (np.maximum(w[1:], h[1:]) / np.maximum(1, np.minimum(w[1:], h[1:])) <= 4.5)
    gids = np.where(good)[0]
    cx = (x0[gids] + x1[gids]) // 2; cy = (y0[gids] + y1[gids]) // 2
    gw = w[gids]; gh = h[gids]; ga = area[gids]
    return gids, cx, cy, gw, gh, ga


def detect_bubbles(gray, dark_thr=150, white_thr=170, close_k=3):
    H, W = gray.shape
    # dark mask slightly dilated to close outline gaps
    dark = gray < dark_thr
    dark_d = np.asarray(Image.fromarray((dark * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(close_k))) > 0
    white = (~dark_d) & (gray >= white_thr)
    wlab, wn = ccl(white)
    wx0, wx1, wy0, wy1, warea = stats(wlab, wn)
    gids, cx, cy, gw, gh, ga = glyph_mask(gray, dark_thr=dark_thr)
    # assign glyphs to white components by centroid pixel
    comp_glyphs = defaultdict(list)
    for k in range(len(gids)):
        y = int(cy[k]); x = int(cx[k])
        if 0 <= y < H and 0 <= x < W:
            l = int(wlab[y, x])
            if l > 0:
                comp_glyphs[l].append(k)
    out = []
    for l in range(1, wn + 1):
        a = int(warea[l])
        if a < 1800 or a > 160000:
            continue
        x0, x1, y0, y1 = int(wx0[l]), int(wx1[l]), int(wy0[l]), int(wy1[l])
        w = x1 - x0 + 1; h = y1 - y0 + 1
        if x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3:
            continue
        if w < 45 or h < 45 or w > 520 or h > 620:
            continue
        gl = comp_glyphs.get(l, [])
        if len(gl) < 2:
            continue
        garea = int(sum(int(ga[k]) for k in gl))
        fill = a / (w * h)
        # exclude regions that are mostly large artwork (glyph coverage too high) or too empty
        if fill < 0.30 or garea / a > 0.30:
            continue
        # glyphs must be reasonably sized (text-like), not tiny specks: median glyph diag
        med = float(np.median([max(int(gw[k]), int(gh[k])) for k in gl]))
        if med < 9:
            continue
        out.append({"box": [max(0, x0 - 5), max(0, y0 - 5), min(W, x1 + 6), min(H, y1 + 6)],
                    "n_glyphs": len(gl), "white_area": a, "fill": round(float(fill), 3), "glyph_cov": round(garea / a, 3),
                    "med_glyph": round(med, 1), "comp": l})
    # merge overlapping boxes
    out.sort(key=lambda d: (d["box"][1], d["box"][0]))
    merged = []
    for b in out:
        placed = False
        for m in merged:
            ax0, ay0, ax1, ay1 = b["box"]; bx0, by0, bx1, by1 = m["box"]
            ix = max(0, min(ax1, bx1) - max(ax0, bx0)); iy = max(0, min(ay1, by1) - max(ay0, by0))
            inter = ix * iy
            if inter > 0.5 * min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)):
                m["box"] = [min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)]
                m["n_glyphs"] += b["n_glyphs"]; placed = True; break
        if not placed:
            merged.append(dict(b))
    merged.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return merged


def main():
    src = HERE.parent / "samples" / "14" / "input.jpg"
    out_dir = HERE.parent / "out" / "debug"; out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    gray = np.asarray(im.convert("L"))
    for thr in (170, 190):
        boxes = detect_bubbles(gray, white_thr=thr)
        print(f"white_thr={thr}: {len(boxes)} bubbles:", [(b["box"], b["n_glyphs"], b["fill"]) for b in boxes], flush=True)
        vis = im.copy(); d = ImageDraw.Draw(vis)
        for k, b in enumerate(boxes):
            x0, y0, x1, y1 = b["box"]
            d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
            d.text((x0 + 3, max(0, y0 - 14)), f"B{k+1} n={b['n_glyphs']}", fill=(255, 0, 0))
        vis.save(out_dir / f"bubbles_w{thr}.png")
        (out_dir / f"bubbles_w{thr}.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
