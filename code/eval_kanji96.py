"""Regression eval for 96-class kanji models on test2/test3 kanji boxes (exact / family / weight)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from eval_dual import load_test2, load_test3, is_punct, script, stats  # noqa: E402
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402

FL = json.loads((HERE / "font_list_96.json").read_text(encoding="utf-8"))
WT = json.loads((HERE / "weight_table_96.json").read_text(encoding="utf-8"))
SLOT2PS = {int(k): v for k, v in WT["slot2ps"].items()}
SLOT_FAM = WT["slot_family"]; SLOT_WIDX = WT["slot_weight_idx"]; SLOT_NW = WT["slot_n_weights"]
FAM_SLOTS = [f["slots"] for f in WT["families"]]


@torch.inference_mode()
def logits_of(ck, canvases, bs=512):
    if "kana_classes" in ck:
        m = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    else:
        m = build_model(ck["model_config"], len(ck["font_names"]))
    m.load_state_dict(ck["state_dict"], strict=True); m = m.cuda().eval()
    out = []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            _, lk, *_ = m(x)
        out.append(lk.float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    assert len(ck["font_names"]) == 96, len(ck["font_names"])
    res = {"tag": args.tag, "ckpt": str(args.ckpt), "epoch": int(ck.get("epoch", 0)), "datasets": {}}
    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        g = loader(); by = defaultdict(list)
        for i, x in enumerate(g): by[x["box"]].append(i)
        act = [not is_punct(x["ch"]) for x in g]
        boxes = [b for b in sorted(by) if any(act[i] and script(g[i]["ch"]) == "kanji" for i in by[b])]
        lg = logits_of(ck, np.stack([x["canvas"] for x in g]))
        ex = []; famr = []; w_ok = []; w_mae = []; conf = Counter(); newpred = 0
        for b in boxes:
            idx = by[b]; ki = [i for i in idx if act[i] and script(g[i]["ch"]) == "kanji"]
            w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
            sc = (lg[ki] * w[:, None]).sum(0)
            ps_true = g[idx[0]]["ps"]
            # true slot from postscript
            vt = next(s for s, p in SLOT2PS.items() if p == ps_true)
            tfam = SLOT_FAM[vt]
            order = np.argsort(-sc)
            r_ex = int(np.where(order == vt)[0][0]) + 1
            fam_sc = np.array([sc[slots].max() for slots in FAM_SLOTS])
            r_fam = int((fam_sc > fam_sc[tfam]).sum()) + 1
            ex.append(r_ex); famr.append(r_fam)
            if int(order[0]) >= 93: newpred += 1
            if r_ex != 1 and SLOT_FAM[int(order[0])] == tfam: conf[(ps_true, SLOT2PS[int(order[0])])] += 1
            if SLOT_NW[vt] > 1:
                pwid = int(np.argmax(sc[FAM_SLOTS[tfam]])); twid = SLOT_WIDX[vt]
                w_ok.append(int(pwid == twid)); w_mae.append(abs(pwid - twid))
        d = {"n": len(boxes), "exact": stats(ex), "family": stats(famr), "weight_top1": float(np.mean(w_ok)) if w_ok else None,
             "weight_mae": float(np.mean(w_mae)) if w_mae else None, "pred_new_class_boxes": newpred,
             "confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in conf.most_common(8)]}
        res["datasets"][ds] = d
        print(f"[{args.tag}] {ds}: kanji boxes={len(boxes)} exact T1 {d['exact']['top1']*100:.2f} T3 {d['exact']['top3']*100:.2f} | family T1 {d['family']['top1']*100:.2f} | weight {d['weight_top1']*100:.2f} MAE {d['weight_mae']:.2f} | new-class preds {newpred}", flush=True)
    (HERE.parent / "review_output" / "dual_eval" / f"kanji96_{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
