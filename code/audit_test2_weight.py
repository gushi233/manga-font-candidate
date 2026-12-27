"""Audit test2 kanji boxes: is the 'predicted one step heavier' error a model bias or a label/render mismatch?
For each kanji box (multi-weight families), compare the real glyph canvases with clean renders of ALL weights
of the annotated family (pixel template correlation, matched bucket size) -> template-nearest weight.
Compare with annotated weight and with the model prediction (predictions_stack_context_dual_w32_w.csv).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from review_preprocess import preprocess_web_image  # noqa: E402
from eval_dual import load_test2, is_punct, script  # noqa: E402

BUCKETS = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64]


def bucket(raw):
    return min(BUCKETS, key=lambda s: abs(s - raw / 0.88))


def norm(canvas):
    ink = (255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0
    v = ink.ravel() - ink.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def main():
    wt = json.loads((HERE / "weight_table.json").read_text(encoding="utf-8"))
    ps2fam = {}
    for f in wt["families"]:
        for m in f["members"]:
            ps2fam[m["postscript"]] = (f["base"], m["weight"], m["weight_idx"], [x["postscript"] for x in f["members"]], [x["weight"] for x in f["members"]])
    man = {}
    for r in csv.DictReader(open(PROJ / "youwang_training_dataset" / "manifest.csv", encoding="utf-8-sig", newline="")):
        man.setdefault(r["postscript"], (r["source_file"], int(r["face"])))
    preds = {}
    for r in csv.DictReader(open(PROJ / "review_output" / "dual_eval" / "predictions_stack_context_dual_w32_w.csv", encoding="utf-8-sig")):
        if r["dataset"] == "test2" and r["mode"] == "kanji":
            preds[r["text_box_id"]] = r["pred_postscript"]

    g = load_test2()
    by = defaultdict(list)
    for i, x in enumerate(g): by[x["box"]].append(i)
    act = [not is_punct(x["ch"]) for x in g]
    cache = {}
    def rvec(ps, ch, size):
        k = (ps, ch, size)
        if k in cache: return cache[k]
        path, face = man[ps]
        try:
            ft = ImageFont.truetype(path, size, index=face)
            bb = ft.getbbox(ch); w_, h_ = bb[2] - bb[0], bb[3] - bb[1]
            if w_ < 1 or h_ < 1: raise ValueError
            im = Image.new("L", (w_ + 16, h_ + 16), 255); ImageDraw.Draw(im).text((8 - bb[0], 8 - bb[1]), ch, font=ft, fill=0)
            _, cv = preprocess_web_image(im); v = norm(cv)
        except Exception:
            v = None
        cache[k] = v; return v

    rows = []; agree_annot = 0; agree_model = 0; n_boxes = 0
    for b in sorted(by):
        idx = by[b]; ki = [i for i in idx if act[i] and script(g[i]["ch"]) == "kanji"]
        if not ki: continue
        ps_true = g[idx[0]]["ps"]
        if ps_true not in ps2fam: continue
        base, wtname, widx, members, wnames = ps2fam[ps_true]
        if len(members) < 2: continue
        scores = defaultdict(list)
        for i in ki:
            actual = norm(g[i]["canvas"]); size = bucket(g[i]["raw"])
            for mps in members:
                v = rvec(mps, g[i]["ch"], size)
                if v is not None: scores[mps].append(float(actual @ v))
        if not scores: continue
        ranked = sorted([(float(np.mean(v)), k, len(v)) for k, v in scores.items() if len(v) >= max(1, len(ki) // 2)], reverse=True)
        if not ranked: continue
        tpl_top = ranked[0][1]
        model_top = preds.get(b, "")
        n_boxes += 1
        agree_annot += int(tpl_top == ps_true); agree_model += int(tpl_top == model_top)
        rows.append({"text_box_id": b, "page": g[idx[0]]["page"], "chars": "".join(g[i]["ch"] for i in ki),
                     "annotated": ps_true, "model_pred": model_top, "template_top1": tpl_top,
                     "template_ranking": [(k, round(s, 3)) for s, k, n in ranked]})
    print(f"test2 multi-weight kanji boxes n={n_boxes} | template-nearest == annotated: {agree_annot}/{n_boxes} | template-nearest == model_pred: {agree_model}/{n_boxes}")
    print("\nboxes where model_pred != annotated:")
    for r in rows:
        if r["model_pred"] != r["annotated"]:
            print(f"  {r['text_box_id']:6s} {r['chars'][:6]:8s} annot {r['annotated']:18s} model {r['model_pred']:18s} tpl_top {r['template_top1']:18s} | " + ", ".join(f"{k.split('-')[-1]}:{s}" for k, s in r["template_ranking"]))
    out = {"n_boxes": n_boxes, "template_eq_annotated": agree_annot, "template_eq_model": agree_model, "rows": rows}
    (PROJ / "review_output" / "dual_eval" / "weight_label_audit_test2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote weight_label_audit_test2.json")


if __name__ == "__main__":
    main()
