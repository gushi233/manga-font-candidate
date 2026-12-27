"""Evaluate probability-ensemble of kanji heads (V3.1 / dual_w32_w / kanji_w32_w) on test2/test3 kanji boxes."""
from __future__ import annotations

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from eval_dual import load_test2, load_test3, is_punct, script, fam, stats, MANIFEST  # noqa: E402
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402

WT = None


def load_kanji_logits(name, ckpt_path, kind, canvases, bs=512):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if kind == "dual":
        m = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    else:
        m = build_model(ck["model_config"], len(ck["font_names"]))
    m.load_state_dict(ck["state_dict"], strict=True); m = m.cuda().eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(canvases), bs):
            x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                _, lk, *_ = (m(x) if kind == "dual" else (*m(x), None))
            out.append(lk.float().cpu())
    return torch.cat(out).numpy()


MODELS = {
    "v31": (HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt", "single"),
    "dual_w": (HERE / "models_dual" / "dual_w32_w_r1" / "best_model.pt", "dual"),
    "kanji_w": (HERE / "models_kanji" / "kanji_w32_w_r1" / "best_model.pt", "single"),
}


def main():
    from weight_table import family_base
    ps2fid = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
    ck0 = torch.load(MODELS["v31"][0], map_location="cpu", weights_only=False)
    kc2i = {n: i for i, n in enumerate(ck0["font_names"])}
    slot2ps = {}
    for ps, fid in ps2fid.items():
        if fid in kc2i: slot2ps[kc2i[fid]] = ps
    slotfam = {s: family_base(p) for s, p in slot2ps.items()}

    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        g = loader(); by = defaultdict(list)
        for i, x in enumerate(g): by.setdefault(x["box"], []).append(i)
        act = [not is_punct(x["ch"]) for x in g]
        boxes = [b for b in sorted(by) if any(act[i] and script(g[i]["ch"]) == "kanji" for i in by[b])]
        canv = np.stack([x["canvas"] for x in g])
        logits = {n: load_kanji_logits(n, p, k, canv) for n, (p, k) in MODELS.items()}
        print(f"== {ds}: kanji boxes={len(boxes)}")
        names = list(MODELS)
        for r in range(1, len(names) + 1):
            for combo in itertools.combinations(names, r):
                ex = []; famr = []
                for b in boxes:
                    idx = by[b]; ki = [i for i in idx if act[i] and script(g[i]["ch"]) == "kanji"]
                    w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
                    p_avg = 0
                    for n in combo:
                        L = (logits[n][ki] * w[:, None]).sum(0)
                        p = np.exp(L - L.max()); p /= p.sum(); p_avg = p_avg + p
                    sc = p_avg / len(combo)
                    vt = kc2i[ps2fid[g[idx[0]]["ps"]]]; tf = family_base(g[idx[0]]["ps"])
                    order = np.argsort(-sc)
                    ex.append(int(np.where(order == vt)[0][0]) + 1)
                    famr.append(next(j for j, s in enumerate(order) if slotfam[int(s)] == tf) + 1)
                e = stats(ex); f = stats(famr)
                print(f"  {'+'.join(combo):28s} exact T1 {e['top1']*100:5.2f} T3 {e['top3']*100:5.2f} | family T1 {f['top1']*100:5.2f} T3 {f['top3']*100:5.2f}", flush=True)


if __name__ == "__main__":
    main()
