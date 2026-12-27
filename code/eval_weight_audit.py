"""Weight-level audit on real test2/test3 kanji boxes: exact / family / within-family weight accuracy,
weight MAE & direction (predicted heavier or lighter), top within-family confusions.

Usage:
  python eval_weight_audit.py --single-ckpt models_kanji/kanji_w32_w_r1/best_model.pt --tag kanji_w32_w_r1
  python eval_weight_audit.py --dual-ckpt   models_dual/dual_w32_w_r1/best_model.pt   --tag dual_w32_w_r1
Output: review_output/dual_eval/weight_audit_<tag>.json
"""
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
from eval_dual import load_test2, load_test3, is_punct, script, fam, stats, MANIFEST  # noqa: E402
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402

WT = json.loads((HERE / "weight_table.json").read_text(encoding="utf-8"))
SLOT_FAM = WT["slot_family"]; SLOT_WIDX = WT["slot_weight_idx"]; SLOT_NW = WT["slot_n_weights"]
FAM_SLOTS = [f["slots"] for f in WT["families"]]
PS = WT["slot2ps"]


@torch.inference_mode()
def logits_single(ck, canvases, bs=512):
    model = build_model(ck["model_config"], len(ck["font_names"]))
    model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    out = []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        out.append(model(x)[1].float().cpu())
    return torch.cat(out)


@torch.inference_mode()
def logits_dual(ck, canvases, bs=512):
    model = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    out = []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        out.append(model(x)[1].float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-ckpt", type=Path, default=None)
    ap.add_argument("--dual-ckpt", type=Path, default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", type=Path, default=PROJ / "review_output" / "dual_eval")
    args = ap.parse_args()
    ck = torch.load(args.single_ckpt or args.dual_ckpt, map_location="cpu", weights_only=False)
    kanji_names = list(ck["font_names"]); kc2i = {n: i for i, n in enumerate(kanji_names)}
    ps2fid = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
    res = {"tag": args.tag, "ckpt": str(args.single_ckpt or args.dual_ckpt), "epoch": int(ck.get("epoch", 0)), "datasets": {}}
    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        g = loader()
        by = defaultdict(list)
        for i, x in enumerate(g): by[x["box"]].append(i)
        act = [not is_punct(x["ch"]) for x in g]
        boxes = [b for b in sorted(by) if any(act[i] and script(g[i]["ch"]) == "kanji" for i in by[b])]
        arr = np.stack([x["canvas"] for x in g])
        lg = (logits_dual(ck, arr) if args.dual_ckpt else logits_single(ck, arr)).numpy()
        ex = []; famr = []; w_ok = []; w_mae = []; w_dir = []; conf = Counter(); per_face = defaultdict(lambda: {"n": 0, "exact": 0, "w_n": 0, "w_ok": 0, "w_dir": Counter()})
        for b in boxes:
            idx = by[b]; ki = [i for i in idx if act[i] and script(g[i]["ch"]) == "kanji"]
            w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
            sc = (lg[ki] * w[:, None]).sum(0)
            ps_true = g[idx[0]]["ps"]; vt = kc2i[ps2fid[ps_true]]; tfam = SLOT_FAM[vt]
            order = np.argsort(-sc)
            r_ex = int(np.where(order == vt)[0][0]) + 1
            fam_sc = np.array([sc[slots].max() for slots in FAM_SLOTS])
            r_fam = int((fam_sc > fam_sc[tfam]).sum()) + 1
            ex.append(r_ex); famr.append(r_fam)
            pred = int(order[0])
            pf = per_face[ps_true]; pf["n"] += 1; pf["exact"] += int(r_ex == 1)
            if r_ex != 1 and SLOT_FAM[pred] == tfam:
                conf[(ps_true, PS[str(pred)])] += 1
            if SLOT_NW[vt] > 1:
                slots = FAM_SLOTS[tfam]
                sub = sc[slots]
                pwid = int(np.argmax(sub)); twid = SLOT_WIDX[vt]
                w_ok.append(int(pwid == twid)); w_mae.append(abs(pwid - twid)); w_dir.append(pwid - twid)
                pf["w_n"] += 1; pf["w_ok"] += int(pwid == twid); pf["w_dir"][pwid - twid] += 1
        res["datasets"][ds] = {
            "n_kanji_boxes": len(boxes), "exact": stats(ex), "family": stats(famr),
            "multiweight_boxes": len(w_ok), "weight_top1": float(np.mean(w_ok)) if w_ok else None,
            "weight_mae": float(np.mean(w_mae)) if w_ok else None,
            "weight_direction": dict(Counter(w_dir)),
            "within_family_confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in conf.most_common(12)],
            "by_face": {ps: {"n": v["n"], "exact": v["exact"], "multiweight_boxes": v["w_n"], "weight_top1": (v["w_ok"] / v["w_n"] if v["w_n"] else None), "weight_direction": dict(v["w_dir"])} for ps, v in per_face.items()},
        }
        d = res["datasets"][ds]
        print(f"[{args.tag}] {ds}: kanji boxes={len(boxes)} exact T1 {d['exact']['top1']*100:.2f} T3 {d['exact']['top3']*100:.2f} | family T1 {d['family']['top1']*100:.2f} | multi-weight boxes={d['multiweight_boxes']} weight_top1 {d['weight_top1']*100:.2f} MAE {d['weight_mae']:.2f} dir {d['weight_direction']}", flush=True)
        print("   confusions:", [(c["true"], c["pred"], c["count"]) for c in d["within_family_confusions"][:6]], flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"weight_audit_{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
