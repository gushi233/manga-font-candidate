"""Test blending kanji-head logits with kanji-prototype cosine (both from the dual model) on test2/test3 kanji boxes."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from eval_dual import load_test2, load_test3, is_punct, script, fam, stats, MANIFEST, run_dual  # noqa: E402
from model_dual import build_dual  # noqa: E402

ck = torch.load(HERE / "models_dual" / "dual_w32_r1" / "best_model.pt", map_location="cpu", weights_only=False)
model = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
kanji_names = list(ck["font_names"]); kc2i = {n: i for i, n in enumerate(kanji_names)}
ps2fid = {}; slot2ps = {}
for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig")):
    ps2fid[r["postscript"]] = r["font_id"]
    if r["font_id"] in kc2i: slot2ps[kc2i[r["font_id"]]] = r["postscript"]
slotfam = {s: fam(p) for s, p in slot2ps.items()}
pk = F.normalize(torch.tensor(np.asarray(ck["prototypes_kanji"], dtype=np.float32)), dim=1)

for ds, loader in (("test2", load_test2), ("test3", load_test3)):
    g = loader(); by = {}
    for i, x in enumerate(g): by.setdefault(x["box"], []).append(i)
    act = [not is_punct(x["ch"]) for x in g]
    emb, lk, pa = run_dual(model, np.stack([x["canvas"] for x in g]))
    sim_k = (emb @ pk.T).numpy()
    boxes = [b for b in sorted(by) if any(act[i] and script(g[i]["ch"]) == "kanji" for i in by[b])]
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        rex = []; rfam = []
        for b in boxes:
            idx = by[b]; ki = [i for i in idx if act[i] and script(g[i]["ch"]) == "kanji"]
            w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
            L = (lk[ki].numpy() * w[:, None]).sum(0); P = (sim_k[ki] * w[:, None]).sum(0)
            pl = np.exp(L - L.max()); pl /= pl.sum()
            pp = np.exp((P - P.max()) / 0.1); pp /= pp.sum()
            sc = (1 - alpha) * pl + alpha * pp
            vt = kc2i[ps2fid[g[idx[0]]["ps"]]]; tf = fam(g[idx[0]]["ps"])
            order = np.argsort(-sc)
            rex.append(int(np.where(order == vt)[0][0]) + 1)
            rfam.append(next(j for j, s in enumerate(order) if slotfam[int(s)] == tf) + 1)
        e = stats(rex); f = stats(rfam)
        print(f"{ds} alpha(proto)={alpha}: exact T1 {e['top1']*100:.2f} T3 {e['top3']*100:.2f} | family T1 {f['top1']*100:.2f}", flush=True)
