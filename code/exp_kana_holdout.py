"""Open-set test: fonts HELD OUT of kana training, then registered in the library only by rendering
clean glyphs (clean-render prototypes). Shows that recognition = embedding + library search:
a new font needs no retraining, while the closed-set classifier head cannot know it.

Usage: python exp_kana_holdout.py --ckpt models_kana/kana_holdout/best_model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from train_kana import load_mm, embed_batches  # noqa: E402
from model_v3 import build_model  # noqa: E402


def topk(scores, y):
    order = scores.argsort(dim=1, descending=True)
    rank = (order == y[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    return {"n": int(len(y)), "top1": float((rank <= 1).float().mean()), "top3": float((rank <= 3).float().mean()),
            "top10": float((rank <= 10).float().mean()), "mrr": float((1.0 / rank.float()).mean())}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE.parent / "review_output" / "kana_font_eval" / "holdout_metrics.json")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes = ck["kana_classes"]; n = len(classes)
    excluded = set(ck["metadata"].get("excluded_classes", []))
    ex_slots = sorted(c["slot"] for c in classes if c["postscript"] in excluded)
    tr_slots = [c["slot"] for c in classes if c["postscript"] not in excluded]
    model = build_model(ck["model_config"], n); model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    proto = torch.tensor(np.asarray(ck["prototypes"], dtype=np.float32)); proto = F.normalize(proto, dim=1)

    dev = torch.device("cuda")
    clean = load_mm("kana_clean"); val = load_mm("kana_val")
    ce, _ = embed_batches(model, clean, dev)
    ve, vl = embed_batches(model, val, dev)
    yv = torch.tensor(np.load(HERE / "cache" / "kana_val_labels.npy").astype(np.int64))
    P = F.normalize(proto, dim=1)  # 115 prototypes incl. held-out classes (registered from clean renders)
    m = torch.isin(yv, torch.tensor(ex_slots))
    y_ex = yv[m]
    # 1) library search among ALL 115 classes (held-out classes compete with everything)
    all_scores = ve[m] @ P.T
    res = {"ckpt": str(args.ckpt), "excluded_classes": sorted(excluded), "n_heldout_classes": len(ex_slots),
           "n_heldout_val_glyphs": int(m.sum()),
           "library_search_all115": topk(all_scores, y_ex),
           "library_search_heldout_only": topk((ve[m] @ P[ex_slots].T), torch.tensor([ex_slots.index(int(s)) for s in y_ex])),
           "classifier_head_all115": topk(vl[m], y_ex),
           "classifier_head_heldout_only": topk(vl[m][:, ex_slots], torch.tensor([ex_slots.index(int(s)) for s in y_ex]))}
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
