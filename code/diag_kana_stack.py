"""Diagnose kana font-stack behaviour: for a dataset+face's kana-only boxes, compare
  (a) kana embedder top classes (mean weighted box cosine)
  (b) pixel template matching (aligned_desp normalized correlation, render at matched bucket size)
against all 120 library fonts, plus the annotated face's own TTF kana class.

Output: review_output/kana_font_eval/stack_diag.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from review_preprocess import preprocess_web_image  # noqa: E402
from eval_kana_boxes import load_test2, load_test3, is_punct, script, embed_kana, build_model  # noqa: E402

BUCKETS = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64]
TARGETS = [("test2", "YWHeiTI-Medium"), ("test2", "YWSongTi-Light"), ("test2", "YWHeiTi-SemiBold"),
           ("test3", "YWHeiTI-Medium"), ("test3", "YWSongTi-Heavy"), ("test3", "YWHeiTi-Bold")]


def bucket(raw):
    return min(BUCKETS, key=lambda s: abs(s - raw / 0.88))


def norm(canvas):
    ink = (255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0
    v = ink.ravel() - ink.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def main():
    lib = json.loads((HERE / "kana_font_lib.json").read_text(encoding="utf-8"))
    kc = json.loads((HERE / "kana_classes.json").read_text(encoding="utf-8"))
    slot2ps = {c["slot"]: c["postscript"] for c in kc["classes"]}
    ck = torch.load(HERE / "models_kana" / "kana_r1" / "best_model.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["model_config"], len(kc["classes"])); m.load_state_dict(ck["state_dict"], strict=True); m = m.cuda().eval()
    P = F.normalize(torch.tensor(np.asarray(ck["prototypes"], dtype=np.float32)), dim=1)

    data = {"test2": load_test2(), "test3": load_test3()}
    out = {}
    for ds, face in TARGETS:
        g = data[ds]
        by = defaultdict(list)
        for i, x in enumerate(g): by[x["box"]].append(i)
        active = [not is_punct(x["ch"]) for x in g]
        sel = [b for b in sorted(by) if g[by[b][0]]["ps"] == face and not any(script(g[i]["ch"]) == "kanji" for i in by[b] if active[i])]
        if not sel:
            continue
        gidx = [i for b in sel for i in by[b] if active[i]]
        emb = embed_kana(m, np.stack([g[i]["arr"] for i in gidx]))
        sim = (emb @ P.T).numpy()
        pos = {gi: k for k, gi in enumerate(gidx)}
        ms = defaultdict(list)
        for b in sel:
            idx = [i for i in by[b] if active[i]]
            w = np.array([g[i]["raw"] * g[i]["score"] for i in idx], dtype=np.float32); w /= w.sum()
            sc = (sim[[pos[i] for i in idx]] * w[:, None]).sum(0)
            for s, v in enumerate(sc): ms[s].append(float(v))
        mt = sorted([(float(np.mean(v)), slot2ps[s]) for s, v in ms.items()], reverse=True)
        # pixel template matching
        cache = {}
        def rvec(f, ch, size):
            k = (f["kana_id"], ch, size)
            if k in cache: return cache[k]
            try:
                ft = ImageFont.truetype(f["path"], size, index=f["face"])
                bb = ft.getbbox(ch); w_, h_ = bb[2] - bb[0], bb[3] - bb[1]
                if w_ < 1 or h_ < 1: raise ValueError
                im = Image.new("L", (w_ + 16, h_ + 16), 255); ImageDraw.Draw(im).text((8 - bb[0], 8 - bb[1]), ch, font=ft, fill=0)
                _, cv = preprocess_web_image(im)
                v = norm(cv)
            except Exception:
                v = None
            cache[k] = v; return v
        ps_sc = defaultdict(list)
        for b in sel:
            for i in [j for j in by[b] if active[j]]:
                actual = norm(255 - g[i]["arr"]); size = bucket(g[i]["raw"])
                for f in lib["fonts"]:
                    v = rvec(f, g[i]["ch"], size)
                    if v is not None: ps_sc[f["postscript"]].append(float(actual @ v))
        pt = sorted([(float(np.mean(v)), k, len(v)) for k, v in ps_sc.items() if len(v) >= max(3, len(gidx) // 10)], reverse=True)
        own_pt = next((s for s, k, n in pt if k == face), None)
        own_m = next((s for s, k in mt if k == face), None)
        out[f"{ds}:{face}"] = {
            "n_boxes": len(sel), "n_glyphs": len(gidx),
            "model_top8": [(k, round(s, 4)) for s, k in mt[:8]],
            "model_rank_of_own_ttf_kana": [k for s, k in mt].index(face) + 1,
            "model_sim_own_ttf_kana": round(own_m, 4) if own_m is not None else None,
            "pixel_top10": [(k, round(s, 4)) for s, k, n in pt[:10]],
            "pixel_sim_own_ttf_kana": round(own_pt, 4) if own_pt is not None else None,
        }
        print(f"{ds}:{face} boxes={len(sel)} glyphs={len(gidx)} | model top3 {out[f'{ds}:{face}']['model_top8'][:3]} | own ttf kana sim {own_m:.3f} rank {out[f'{ds}:{face}']['model_rank_of_own_ttf_kana']} | pixel top3 {out[f'{ds}:{face}']['pixel_top10'][:3]} own {own_pt}", flush=True)
    (PROJ / "review_output" / "kana_font_eval" / "stack_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote stack_diag.json")


if __name__ == "__main__":
    main()
