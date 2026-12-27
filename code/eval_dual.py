"""Evaluate the compact DUAL-HEAD model (kanji head + kana head, shared width-32 backbone)
on test2 / test3: kanji boxes (FINAL kanji-only aggregation), kana-only boxes (kana prototype search),
and combined sentence-level metrics vs V3.1 / kana_r1 baselines.

Outputs: review_output/dual_eval/{metrics_dual_eval.json, predictions_dual_boxes.csv, DUAL_MODEL_REPORT.md}
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_dual import build_dual  # noqa: E402

RUN2 = PROJ / "review_output" / "test2_charspot_cuda"
QIETU = Path("data/qietu")  # optional local benchmark data, not shipped
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
DEFAULT_CKPT = HERE / "models_dual" / "dual_w32_r1" / "best_model.pt"
OUT = PROJ / "review_output" / "dual_eval"
PROJ_PUNCT = set("。、，．！？!?「」『』（）()［］【】…ー・〜～：；／-")
FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}
FAMILY_FALLBACK = {"YW DanGuYin": "YWDanGuYin-Medium", "YW LeiGuiTi": "YWLeiGuiTi-Bold"}


def fam(ps):
    b = ps.split("-")[0].lower()
    return FAMILY_ALIAS.get(b, b)


def is_punct(ch):
    ch = ch.strip()
    return len(ch) >= 1 and all((c in PROJ_PUNCT) or unicodedata.category(c)[0] in ("P", "S") for c in ch)


def script(ch):
    c = ch[0]
    if 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF: return "kanji"
    if 0x30A0 <= ord(c) <= 0x30FF: return "kata"
    if 0x3040 <= ord(c) <= 0x309F: return "hira"
    return "other"


def stats(ranks):
    r = np.asarray(ranks, dtype=np.float64)
    return {"n": int(len(r)), "top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()),
            "top10": float((r <= 10).mean()), "mrr": float((1.0 / r).mean()), "mean_rank": float(r.mean())}


def rank_of(vec, idx):
    return int((vec > vec[idx]).sum()) + 1


def load_test2():
    rows = list(csv.DictReader(open(RUN2 / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(RUN2 / "crops.zip")
    out = []
    for r in rows:
        canvas = np.asarray(Image.open(io.BytesIO(z.read(f"preprocessed_96/{r['glyph_id']}.png"))).convert("L"), dtype=np.uint8)
        out.append({"box": r["text_box_id"], "page": int(r["page_index"]), "ps": r["inherited_postscript_face"].strip(),
                    "ch": r["charspot_char"].strip(), "score": float(r["charspot_score"]),
                    "raw": max(int(r["glyph_width"]), int(r["glyph_height"])), "canvas": canvas})
    return out


def load_test3():
    rows = list(csv.DictReader(open(QIETU / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(QIETU / "crops.zip")
    out = []
    for r in rows:
        ps = r["inherited_postscript_face"].strip() or FAMILY_FALLBACK[r["inherited_font_family"].strip()]
        canvas = np.asarray(Image.open(io.BytesIO(z.read(r["preprocessed_path"]))).convert("L"), dtype=np.uint8)
        out.append({"box": r["text_box_id"], "page": int(r["page_index"]), "ps": ps,
                    "ch": r["charspot_char"].strip(), "score": float(r["charspot_score"]),
                    "raw": max(int(r["glyph_width"]), int(r["glyph_height"])), "canvas": canvas})
    return out


@torch.inference_mode()
def run_dual(model, canvases, bs=512):
    embs, lks, las = [], [], []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        e, lk, la = model(x)
        embs.append(e.float().cpu()); lks.append(lk.float().cpu()); las.append(la.float().cpu())
    return torch.cat(embs), torch.cat(lks), torch.cat(las)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--cluster-tau", type=float, default=0.95)
    args = ap.parse_args()
    out_dir = args.out_dir.resolve(); out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    n_params = sum(p.numel() for p in model.parameters())
    kanji_names = list(ck["font_names"]); kc2i = {n: i for i, n in enumerate(kanji_names)}
    kana_classes = ck["kana_classes"]; n_kana = len(kana_classes)
    kslot2ps = {c["slot"]: c["postscript"] for c in kana_classes}
    kslot2fam = {c["slot"]: fam(c["postscript"]) for c in kana_classes}
    kps2slot = {m: c["slot"] for c in kana_classes for m in c["members"]}
    pk = F.normalize(torch.tensor(np.asarray(ck["prototypes_kanji"], dtype=np.float32)), dim=1)
    pa = F.normalize(torch.tensor(np.asarray(ck["prototypes_kana"], dtype=np.float32)), dim=1)

    # 93-class slot -> postscript / family
    ps2fid = {}; slot2ps93 = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
        if r["font_id"] in kc2i:
            slot2ps93[kc2i[r["font_id"]]] = r["postscript"]
    slotfam93 = {s: fam(p) for s, p in slot2ps93.items()}

    # kana design clusters (for reporting)
    S = (pa @ pa.T).numpy()
    parent = list(range(n_kana))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in np.dstack(np.unravel_index(np.argsort(-S, axis=None), S.shape))[0]:
        if i >= j or S[i, j] < args.cluster_tau: continue
        ri, rj = find(int(i)), find(int(j))
        if ri != rj: parent[ri] = rj
    roots = {}
    for i in range(n_kana): roots.setdefault(find(i), []).append(i)
    kcid = {}; kclusters = []
    for k, (_, mem) in enumerate(sorted(roots.items(), key=lambda kv: min(kv[1]))):
        for m in mem: kcid[m] = k
        kclusters.append(sorted(mem))
    klib = json.loads((HERE / "kana_font_lib.json").read_text(encoding="utf-8"))
    local_ps = [f["postscript"] for f in klib["fonts"] if f["source"] == "local93"]
    local_slot = {ps: kps2slot[ps] for ps in local_ps}
    fams_sorted = sorted(set(kslot2fam.values()))
    fam_slots = {f: [s for s in range(n_kana) if kslot2fam[s] == f] for f in fams_sorted}

    metrics = {"ckpt": str(args.ckpt), "params": n_params, "model_config": ck["model_config"],
               "epoch": int(ck.get("epoch", 0)), "metadata": ck.get("metadata", {}), "datasets": {}}
    rows_out = []
    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        g = loader()
        by = defaultdict(list)
        for i, x in enumerate(g): by[x["box"]].append(i)
        active = [not is_punct(x["ch"]) for x in g]
        boxes = sorted(by)
        kboxes = [b for b in boxes if any(active[i] and script(g[i]["ch"]) == "kanji" for i in by[b])]
        pboxes = [b for b in boxes if b not in kboxes and any(active[i] for i in by[b])]
        arr = np.stack([x["canvas"] for x in g])
        emb, lk, la = run_dual(model, arr)
        sim_k = (emb @ pk.T).numpy()   # (n_glyphs, 93)
        sim_a = (emb @ pa.T).numpy()   # (n_glyphs, 115)
        cscore_a = np.full((len(g), len(kclusters)), -1.0, dtype=np.float32)
        for k, mem in enumerate(kclusters): cscore_a[:, k] = sim_a[:, mem].max(axis=1)
        print(f"\n== {ds}: glyphs={len(g)} boxes={len(boxes)} kanji_boxes={len(kboxes)} kana_only_boxes={len(pboxes)}", flush=True)

        res = {"n_glyphs": len(g), "n_boxes": len(boxes), "n_kanji_boxes": len(kboxes), "n_kana_only_boxes": len(pboxes),
               "kanji_boxes": {}, "kana_boxes": {}, "overall": {}}
        # accumulators
        acc = {"kanji_logits_exact": [], "kanji_logits_family": [], "kanji_proto_exact": [], "kanji_proto_family": [],
               "kana_class": [], "kana_cluster": [], "kana_family": [], "kana_face_stack": [],
               "ov_exact": [], "ov_family": [], "ov_kana_exact": [], "ov_kana_family": []}
        kanji_by_face = defaultdict(list); kana_by_face = defaultdict(lambda: {"boxes": 0, "kana_class": [], "kana_family": [], "kana_face_stack": [], "pred": Counter()})

        for b in boxes:
            idx = by[b]; act = [i for i in idx if active[i]]
            if not act: continue
            ps_true = g[idx[0]]["ps"]; tfam = fam(ps_true)
            w_all = np.array([g[i]["raw"] * g[i]["score"] for i in act], dtype=np.float32); w_all /= w_all.sum()
            ki = [i for i in act if script(g[i]["ch"]) == "kanji"]
            if ki:
                w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
                sc_l = (lk[ki].numpy() * w[:, None]).sum(0)
                sc_p = (sim_k[ki] * w[:, None]).sum(0)
                vt = kc2i[ps2fid[ps_true]]
                r_l = rank_of(sc_l, vt); r_lf = next(j for j, s in enumerate(np.argsort(-sc_l)) if slotfam93[int(s)] == tfam) + 1
                r_p = rank_of(sc_p, vt); r_pf = next(j for j, s in enumerate(np.argsort(-sc_p)) if slotfam93[int(s)] == tfam) + 1
                acc["kanji_logits_exact"].append(r_l); acc["kanji_logits_family"].append(r_lf)
                acc["kanji_proto_exact"].append(r_p); acc["kanji_proto_family"].append(r_pf)
                acc["ov_exact"].append(r_l); acc["ov_family"].append(r_lf)
                kanji_by_face[ps_true].append((r_l, r_lf))
                top1 = slot2ps93[int(np.argmax(sc_l))]
                rows_out.append({"dataset": ds, "text_box_id": b, "page_index": g[idx[0]]["page"], "true_postscript": ps_true, "true_family": tfam,
                                 "mode": "kanji", "n_glyphs": len(idx), "n_pool": len(ki), "chars": "".join(g[i]["ch"] for i in idx),
                                 "pred_postscript": top1, "pred_family": slotfam93[int(np.argmax(sc_l))],
                                 "exact_rank": r_l, "family_rank": r_lf, "proto_exact_rank": r_p, "proto_family_rank": r_pf,
                                 "top3": ";".join(slot2ps93[int(s)] for s in np.argsort(-sc_l)[:3])})
            else:
                sc_a = (sim_a[act] * w_all[:, None]).sum(0)
                sc_c = (cscore_a[act] * w_all[:, None]).sum(0)
                tslot = kps2slot[ps_true]; tcid = kcid[tslot]
                r_cls = rank_of(sc_a, tslot); r_clus = rank_of(sc_c, tcid)
                fam_sc = np.array([sc_a[fam_slots[f]].max() for f in fams_sorted]); tfam0 = fam(ps_true)
                r_kf = int((fam_sc > fam_sc[fams_sorted.index(tfam0)]).sum()) + 1
                fscore = np.array([sc_a[local_slot[p]] for p in local_ps])
                r_face = int((fscore > fscore[local_ps.index(ps_true)]).sum()) + 1
                acc["kana_class"].append(r_cls); acc["kana_cluster"].append(r_clus); acc["kana_family"].append(r_kf); acc["kana_face_stack"].append(r_face)
                acc["ov_kana_exact"].append(r_cls); acc["ov_kana_family"].append(r_kf)
                acc["ov_exact"].append(r_cls); acc["ov_family"].append(r_kf)
                top1_slot = int(np.argmax(sc_a)); top1_c = int(np.argmax(sc_c))
                f = kana_by_face[ps_true]; f["boxes"] += 1; f["kana_class"].append(r_cls); f["kana_family"].append(r_kf); f["kana_face_stack"].append(r_face)
                f["pred"][kslot2ps[top1_slot]] += 1
                rows_out.append({"dataset": ds, "text_box_id": b, "page_index": g[idx[0]]["page"], "true_postscript": ps_true, "true_family": tfam,
                                 "mode": "kana", "n_glyphs": len(idx), "n_pool": len(act), "chars": "".join(g[i]["ch"] for i in idx),
                                 "pred_postscript": kslot2ps[top1_slot], "pred_family": kslot2fam[top1_slot],
                                 "exact_rank": r_cls, "family_rank": r_kf, "proto_exact_rank": r_clus, "proto_family_rank": r_kf,
                                 "top3": ";".join(kslot2ps[int(s)] for s in np.argsort(-sc_a)[:3])})

        res["kanji_boxes"] = {"n": len(kboxes), "logits_exact": stats(acc["kanji_logits_exact"]), "logits_family": stats(acc["kanji_logits_family"]),
                              "proto_exact": stats(acc["kanji_proto_exact"]), "proto_family": stats(acc["kanji_proto_family"]),
                              "by_face": {ps: {"n": len(v), "exact": stats([x[0] for x in v]), "family": stats([x[1] for x in v])} for ps, v in kanji_by_face.items()}}
        res["kana_boxes"] = {"n": len(pboxes), "kana_class": stats(acc["kana_class"]), "kana_cluster": stats(acc["kana_cluster"]),
                             "kana_family": stats(acc["kana_family"]), "face_stack": stats(acc["kana_face_stack"]),
                             "by_face": {ps: {"boxes": v["boxes"], "kana_class": stats(v["kana_class"]), "kana_family": stats(v["kana_family"]),
                                              "face_stack": stats(v["kana_face_stack"]), "pred_top1": dict(v["pred"])} for ps, v in kana_by_face.items()}}
        res["overall"] = {"n": len(boxes), "exact": stats(acc["ov_exact"]), "family": stats(acc["ov_family"]),
                          "kana_part_exact": stats(acc["ov_kana_exact"]), "kana_part_family": stats(acc["ov_kana_family"])}
        metrics["datasets"][ds] = res

        def line(name, v):
            print(f"  {name:24s} n={v['n']:3d} T1 {v['top1']*100:5.2f} T3 {v['top3']*100:5.2f} T10 {v['top10']*100:5.2f} MRR {v['mrr']:.3f}", flush=True)
        line("kanji_logits_exact", res["kanji_boxes"]["logits_exact"]); line("kanji_logits_family", res["kanji_boxes"]["logits_family"])
        line("kanji_proto_exact", res["kanji_boxes"]["proto_exact"]); line("kanji_proto_family", res["kanji_boxes"]["proto_family"])
        line("kana_class", res["kana_boxes"]["kana_class"]); line("kana_family", res["kana_boxes"]["kana_family"])
        line("kana_face_stack", res["kana_boxes"]["face_stack"])
        line("overall_exact", res["overall"]["exact"]); line("overall_family", res["overall"]["family"])

    with (out_dir / "predictions_dual_boxes.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    (out_dir / "metrics_dual_eval.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
