"""Page-level text-box detection for manga page (no cv2/scipy): stroke->glyph merge -> glyph-block merge via dilation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent


def ccl(mask: np.ndarray):
    """Run-length union-find connected components (4-conn). mask: bool HxW -> labels int32 (0 bg, 1..N), N"""
    H, W = mask.shape
    parent = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    labels = np.zeros((H, W), dtype=np.int32)
    runs_prev = []
    nxt = 0
    for y in range(H):
        row = mask[y]
        if not row.any():
            runs_prev = []
            continue
        idx = np.flatnonzero(row)
        breaks = np.flatnonzero(np.diff(idx) > 1)
        starts = np.concatenate(([idx[0]], idx[breaks + 1]))
        ends = np.concatenate((idx[breaks] + 1, [idx[-1] + 1]))
        runs_cur = []
        pi = 0
        for s, e in zip(starts, ends):
            s = int(s); e = int(e)
            while pi < len(runs_prev) and runs_prev[pi][1] <= s:
                pi += 1
            k = pi; overlapping = []
            while k < len(runs_prev) and runs_prev[k][0] < e:
                overlapping.append(runs_prev[k][2]); k += 1
            if overlapping:
                lab = find(min(overlapping))
                for o in overlapping:
                    ro = find(o)
                    if ro != lab:
                        parent[ro] = lab
                lab = find(lab)
            else:
                lab = nxt; nxt += 1; parent.append(lab)
            runs_cur.append((s, e, lab))
            labels[y, s:e] = lab + 1
        runs_prev = runs_cur
    root = np.array([find(i) for i in range(nxt)], dtype=np.int32) + 1
    out = np.zeros_like(labels)
    nz = labels > 0
    out[nz] = root[labels[nz] - 1]
    return out, nxt


def stats(lab, n):
    ys, xs = np.nonzero(lab)
    x0 = np.full(n + 1, 10 ** 9); x1 = np.zeros(n + 1, int)
    y0 = np.full(n + 1, 10 ** 9); y1 = np.zeros(n + 1, int)
    np.minimum.at(x0, lab[ys, xs], xs); np.maximum.at(x1, lab[ys, xs], xs)
    np.minimum.at(y0, lab[ys, xs], ys); np.maximum.at(y1, lab[ys, xs], ys)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    return x0, x1, y0, y1, area


def detect(gray: np.ndarray, dark_thr=140, stroke_k=7, block_r=13, min_glyphs=2):
    dark = gray < dark_thr
    ink = Image.fromarray((dark * 255).astype(np.uint8))
    # 1) stroke -> glyph
    gmask = np.asarray(ink.filter(ImageFilter.MaxFilter(stroke_k))) > 0
    glab, gn = ccl(gmask)
    x0, x1, y0, y1, area = stats(glab, gn)
    w = x1 - x0 + 1; h = y1 - y0 + 1
    good = np.zeros(gn + 1, bool)
    good[1:] = (area[1:] >= 20) & (w[1:] >= 5) & (h[1:] >= 5) & (w[1:] <= 75) & (h[1:] <= 75) & \
               (np.maximum(w[1:], h[1:]) / np.maximum(1, np.minimum(w[1:], h[1:])) <= 4.0)
    keep = good[glab]
    # 2) glyph -> block
    km = Image.fromarray((keep * 255).astype(np.uint8))
    bmask = np.asarray(km.filter(ImageFilter.MaxFilter(2 * block_r + 1))) > 0
    blab, bn = ccl(bmask)
    bx0, bx1, by0, by1, barea = stats(blab, bn)
    boxes = []
    # count distinct glyph labels per block via glyph centroids
    gcx = (x0 + x1) // 2; gcy = (y0 + y1) // 2
    gids = np.where(good)[0]
    # map each good glyph to block label at its dilated location: use glab mask position; simpler: block label at centroid of dilated glyph
    # use any pixel of the glyph mask: take first pixel of each good glyph in glab -> not in bmask index space? same coords, bmask includes dilated glyphs
    # sample block label at glyph centroid (dilated mask covers it)
    for g in gids:
        cy = min(max(int(gcy[g]), 0), gray.shape[0] - 1); cx = min(max(int(gcx[g]), 0), gray.shape[1] - 1)
        bl = int(blab[cy, cx])
        if bl > 0:
            boxes.append((bl, g, int(gcx[g]), int(gcy[g]), int(w[g]), int(h[g])))
    from collections import defaultdict
    blk = defaultdict(list)
    for bl, g, cx, cy, gw, gh in boxes:
        blk[bl].append((cx, cy, gw, gh, g))
    out = []
    for bl, items in blk.items():
        if len(items) < min_glyphs: continue
        xs_ = [it[0] for it in items]; ys_ = [it[1] for it in items]
        gx0, gx1 = min(xs_), max(xs_); gy0, gy1 = min(ys_), max(ys_)
        # use block bbox clipped to glyph extent + margin (avoid dilated padding inflation)
        pad = 8
        bx = [max(0, gx0 - pad), max(0, gy0 - pad), min(gray.shape[1], gx1 + pad), min(gray.shape[0], gy1 + pad)]
        # glyph size stats (median) to filter noise
        med_w = float(np.median([it[2] for it in items])); med_h = float(np.median([it[3] for it in items]))
        out.append({"box": bx, "n_glyphs": len(items), "med_glyph": [round(med_w, 1), round(med_h, 1)],
                    "glyphs": [(it[0], it[1], it[2], it[3]) for it in items]})
    out.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return out, glab, keep


def main():
    src = HERE.parent / "samples" / "14" / "input.jpg"
    out_dir = HERE.parent / "out" / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    gray = np.asarray(im.convert("L"))
    for block_r in (11, 14):
        boxes, glab, keep = detect(gray, block_r=block_r)
        print(f"block_r={block_r}: {len(boxes)} boxes:", [(b["box"], b["n_glyphs"]) for b in boxes], flush=True)
        vis = im.copy(); d = ImageDraw.Draw(vis)
        for k, b in enumerate(boxes):
            x0, y0, x1, y1 = b["box"]
            d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
            d.text((x0 + 2, max(0, y0 - 14)), f"B{k+1}", fill=(255, 0, 0))
        vis.save(out_dir / f"detect_r{block_r}.png")
        (out_dir / f"detect_r{block_r}.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
