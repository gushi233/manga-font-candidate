"""Text-box detection v2: glyph components (light stroke merge) -> column/line grouping -> CharSpot verification."""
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


def glyph_components(gray, dark_thr=150, stroke_k=3):
    dark = gray < dark_thr
    ink = Image.fromarray((dark * 255).astype(np.uint8))
    gmask = np.asarray(ink.filter(ImageFilter.MaxFilter(stroke_k))) > 0
    glab, gn = ccl(gmask)
    x0, x1, y0, y1, area = stats(glab, gn)
    w = x1 - x0 + 1; h = y1 - y0 + 1
    good = np.zeros(gn + 1, bool)
    fill = area / np.maximum(1, w * h)
    good[1:] = (area[1:] >= 12) & (w[1:] >= 5) & (h[1:] >= 5) & (w[1:] <= 62) & (h[1:] <= 62) & \
               (np.maximum(w[1:], h[1:]) / np.maximum(1, np.minimum(w[1:], h[1:])) <= 4.5) & (fill[1:] >= 0.06)
    ids = np.where(good)[0]
    return {"ids": ids, "x0": x0[ids], "x1": x1[ids], "y0": y0[ids], "y1": y1[ids], "w": w[ids], "h": h[ids], "area": area[ids]}


def group_columns(G, v_gap_factor=1.0, v_gap_max=26, h_gap_factor=0.9, h_gap_max=26):
    x0, x1, y0, y1, w, h = G["x0"], G["x1"], G["y0"], G["y1"], G["w"], G["h"]
    n = len(x0)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb

    order = np.argsort(x0)
    for ii in range(n):
        i = int(order[ii])
        for jj in range(ii + 1, n):
            j = int(order[jj])
            if x0[j] > x1[i] + h_gap_max:
                break
            xov = min(x1[i], x1[j]) - max(x0[i], x0[j]) + 1
            yov = min(y1[i], y1[j]) - max(y0[i], y0[j]) + 1
            # vertical neighbours (same column)
            vgap = max(y0[i], y0[j]) - min(y1[i], y1[j]) - 1
            if xov >= 0.30 * min(w[i], w[j]) and vgap <= min(v_gap_max, v_gap_factor * max(h[i], h[j])):
                union(i, j); continue
            # horizontal neighbours (same row)
            hgap = max(x0[i], x0[j]) - min(x1[i], x1[j]) - 1
            if yov >= 0.35 * min(h[i], h[j]) and hgap <= min(h_gap_max, h_gap_factor * max(w[i], w[j])):
                union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    blocks = []
    for _, members in groups.items():
        if len(members) < 2: continue
        bx0 = int(min(x0[k] for k in members)); bx1 = int(max(x1[k] for k in members))
        by0 = int(min(y0[k] for k in members)); by1 = int(max(y1[k] for k in members))
        blocks.append({"box": [bx0, by0, bx1, by1], "n_glyphs": len(members),
                       "glyphs": [[int(x0[k]), int(y0[k]), int(x1[k]), int(y1[k])] for k in members]})
    blocks.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return blocks


def detect_columns(gray, dark_thr=150, stroke_k=3):
    G = glyph_components(gray, dark_thr=dark_thr, stroke_k=stroke_k)
    blocks = group_columns(G)
    return blocks, G


def main():
    src = HERE.parent / "samples" / "14" / "input.jpg"
    out_dir = HERE.parent / "out" / "debug"; out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    gray = np.asarray(im.convert("L"))
    blocks, G = detect_columns(gray)
    print(f"candidate blocks: {len(blocks)}")
    for k, b in enumerate(blocks):
        print(f"  C{k+1} box={b['box']} ng={b['n_glyphs']}")
    vis = im.copy(); d = ImageDraw.Draw(vis)
    for k, b in enumerate(blocks):
        x0, y0, x1, y1 = b["box"]
        d.rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], outline=(255, 0, 0), width=2)
        d.text((x0, max(0, y0 - 14)), f"C{k+1} n={b['n_glyphs']}", fill=(255, 0, 0))
    vis.save(out_dir / "detect_v2.png")
    (out_dir / "detect_v2.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
