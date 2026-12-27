"""Ablation: which prototype source works best on REAL tiny kana glyphs?
  clean : mean embedding of clean 128px renders (current)
  tiny  : mean embedding of P0-degraded tiny renders
  mix   : normalized average of clean & tiny prototypes
Evaluates kana_val (synthetic degraded), test2 kana-only boxes, test3 kana-only boxes.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_kana_boxes import build_model, embed_kana, load_test2, load_test3, is_punct, script  # noqa: E402


def load_mm(name):
    p = HERE / "cache" / f"{name}.npy"
    n = p.stat().st_size // (96 * 96)
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(n, 96, 96))


def make_protos(emb, y, n_cls):
    sums = torch.zeros(n_cls, emb.shape[1]); cnt = torch.zeros(n_cls)
    sums.index_add_(0, y, emb); cnt.index_add_(0, y, torch.ones(len(y)))
    return F.normalize(sums / cnt[:, None].clamp_min(1), dim=1)


@torch.inference_mode()
def main():
    ck = torch.load(HERE / "models_kana" / "kana_r1" / "best_model.pt", map_location="cpu", weights_only=False)
    n_cls = len(ck["kana_classes"])
    m = build_model(ck["model_config"], n_cls); m.load_state_dict(ck["state_dict"], strict=True); m = m.cuda().eval()

    embs = {}
    for name in ("kana_clean", "kana_tiny", "kana_val"):
        arr = load_mm(name)
        embs[name] = embed_kana(m, arr)
    y = {n: torch.tensor(np.load(HERE / "cache" / f"{n}_labels.npy").astype(np.int64)) for n in embs}
    proto = {
        "clean": make_protos(embs["kana_clean"], y["kana_clean"], n_cls),
        "tiny": make_protos(embs["kana_tiny"], y["kana_tiny"], n_cls),
    }
    proto["mix"] = F.normalize(proto["clean"] + proto["tiny"], dim=1)

    def topk(scores, yy):
        order = scores.argsort(dim=1, descending=True)
        rank = (order == yy[:, None]).nonzero(as_tuple=False)[:, 1] + 1
        return float((rank <= 1).float().mean()), float((rank <= 3).float().mean()), float((rank <= 10).float().mean())

    print("== kana_val (synthetic degraded, 2880 glyphs) ==")
    for pn, P in proto.items():
        print(f"  {pn:6s} T1/T3/T10 = {topk(embs['kana_val'] @ P.T, y['kana_val'])}")

    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        glyphs = loader()
        by = defaultdict(list)
        for i, g in enumerate(glyphs): by[g["box"]].append(i)
        active = [not is_punct(g["ch"]) for g in glyphs]
        kboxes = [b for b in sorted(by) if (lambda act: act and not any(script(glyphs[i]["ch"]) == "kanji" for i in act))([i for i in by[b] if active[i]])]
        gidx = [i for b in kboxes for i in by[b] if active[i]]
        arr = np.stack([glyphs[i]["arr"] for i in gidx])
        e = embed_kana(m, arr)
        sims = {pn: (e @ P.T).numpy() for pn, P in proto.items()}
        pos = {gi: k for k, gi in enumerate(gidx)}
        slot = {mm: c["slot"] for c in ck["kana_classes"] for mm in c["members"]}
        print(f"== {ds} kana-only boxes={len(kboxes)} glyphs={len(gidx)} ==")
        for pn, sim in sims.items():
            r1, r3 = [], []
            for b in kboxes:
                idx = [i for i in by[b] if active[i]]
                w = np.array([glyphs[i]["raw"] * glyphs[i]["score"] for i in idx], dtype=np.float32); w /= w.sum()
                sc = (sim[[pos[i] for i in idx]] * w[:, None]).sum(0)
                ts = slot[glyphs[idx[0]]["ps"]]
                r = int((sc > sc[ts]).sum()) + 1
                r1.append(r <= 1); r3.append(r <= 3)
            print(f"  {pn:6s} class T1 {np.mean(r1)*100:5.2f} T3 {np.mean(r3)*100:5.2f}")


if __name__ == "__main__":
    main()
