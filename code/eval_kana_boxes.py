"""Evaluate the KANA embedder + prototype-library search on REAL manga kana-only text boxes.

Datasets:
  test2 : review_output/test2_charspot_cuda  (147 boxes, 4 faces; 46 kana-only boxes)
test3 : data/qietu (72 boxes; 18 kana-only boxes; optional local benchmark, not shipped)

For each kana-only box (no kanji among non-punctuation glyphs; symbols incl. 'ー' weight 0):
  glyph embeddings -> cosine vs clean-render prototypes (115 kana design classes)
  box score_c = sum_i w_i * cos(e_i, proto_c) / sum_i w_i,  w_i = raw_size_i * CharSpot_score_i
Metrics:
  - kana design-class retrieval: Top-1/3/10, MRR vs the annotated face's own kana design class
  - kana design-cluster retrieval (near-duplicate designs merged, proto cos >= 0.95)
  - face-stack resolution: rank of the true face among the 93 local faces scored by sim to its own kana class
  - baseline: V3.1 kanji-head 93-class logits with the FINAL sentence policy on the same boxes
Outputs: review_output/kana_font_eval/{metrics_kana_eval.json, predictions_kana_boxes.csv, KANA_FONT_EVAL_REPORT.md}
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
from model_v3 import build_model  # noqa: E402

RUN2 = PROJ / "review_output" / "test2_charspot_cuda"
QIETU = Path("data/qietu")
OUT = PROJ / "review_output" / "kana_font_eval"
KANA_CKPT = HERE / "models_kana" / "kana_r1" / "best_model.pt"
V31_CKPT = HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt"
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
PROJ_PUNCT = set("。、，．！？!?「」『』（）()［］【】…ー・〜～：；／-")
FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}
FAMILY_FALLBACK = {"YW DanGuYin": "YWDanGuYin-Medium", "YW LeiGuiTi": "YWLeiGuiTi-Bold"}
CLUSTER_TAU = 0.95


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


def build_clusters(S, tau):
    n = S.shape[0]
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    order = np.dstack(np.unravel_index(np.argsort(-S, axis=None), S.shape))[0]
    for i, j in order:
        if i >= j or S[i, j] < tau:
            continue
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[ri] = rj
    roots = {}
    for i in range(n):
        roots.setdefault(find(i), []).append(i)
    cid = {}
    clusters = []
    for k, (_, mem) in enumerate(sorted(roots.items(), key=lambda kv: min(kv[1]))):
        for m in mem:
            cid[m] = k
        clusters.append(sorted(mem))
    return cid, clusters


def load_test2():
    rows = list(csv.DictReader(open(RUN2 / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(RUN2 / "crops.zip")
    out = []
    for r in rows:
        canvas = np.asarray(Image.open(io.BytesIO(z.read(f"preprocessed_96/{r['glyph_id']}.png"))).convert("L"), dtype=np.uint8)
        ch = r["charspot_char"].strip()
        out.append({"ds": "test2", "box": r["text_box_id"], "page": int(r["page_index"]), "glyph_id": r["glyph_id"],
                    "ps": r["inherited_postscript_face"].strip(), "ch": ch, "score": float(r["charspot_score"]),
                    "raw": max(int(r["glyph_width"]), int(r["glyph_height"])), "arr": 255 - canvas})
    return out


def load_test3():
    rows = list(csv.DictReader(open(QIETU / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(QIETU / "crops.zip")
    out = []
    for r in rows:
        ps = r["inherited_postscript_face"].strip()
        if not ps:
            ps = FAMILY_FALLBACK[r["inherited_font_family"].strip()]
        canvas = np.asarray(Image.open(io.BytesIO(z.read(r["preprocessed_path"]))).convert("L"), dtype=np.uint8)
        ch = r["charspot_char"].strip()
        out.append({"ds": "test3", "box": r["text_box_id"], "page": int(r["page_index"]), "glyph_id": r["glyph_id"],
                    "ps": ps, "ch": ch, "score": float(r["charspot_score"]),
                    "raw": max(int(r["glyph_width"]), int(r["glyph_height"])), "arr": 255 - canvas})
    return out


@torch.inference_mode()
def embed_kana(model, arr, bs=512):
    embs = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        e, _ = model(x)
        embs.append(e.float().cpu())
    return torch.cat(embs)


@torch.inference_mode()
def logits_v31(model, arr, bs=512):
    L = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32) / 255.0).unsqueeze(1).cuda()
        _, l = model(x)  # float32 like eval_test2_sentence
        L.append(l.float().cpu())
    return torch.cat(L)


def rank_of(vec, idx):
    return int((vec > vec[idx]).sum()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=KANA_CKPT)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    kc = json.loads((HERE / "kana_classes.json").read_text(encoding="utf-8"))
    classes = kc["classes"]; n_cls = len(classes)
    ps2slot = {m: c["slot"] for c in classes for m in c["members"]}
    slot2ps = {c["slot"]: c["postscript"] for c in classes}
    slot2fam = {c["slot"]: fam(c["postscript"]) for c in classes}
    klib = json.loads((HERE / "kana_font_lib.json").read_text(encoding="utf-8"))
    local_ps = [f["postscript"] for f in klib["fonts"] if f["source"] == "local93"]
    local_slot = {ps: ps2slot[ps] for ps in local_ps}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    kmodel = build_model(ck["model_config"], n_cls)
    kmodel.load_state_dict(ck["state_dict"], strict=True); kmodel = kmodel.cuda().eval()
    P = torch.tensor(np.asarray(ck["prototypes"], dtype=np.float32)); P = F.normalize(P, dim=1)
    S = (P @ P.T).numpy()
    cid, clusters = build_clusters(S, CLUSTER_TAU)
    print(f"kana classes={n_cls} design clusters(tau={CLUSTER_TAU})={len(clusters)}", flush=True)
    for v in clusters:
        if len(v) > 1:
            print("   cluster:", [slot2ps[i] for i in v], flush=True)

    # V3.1 kanji-head baseline
    v31ck = torch.load(V31_CKPT, map_location="cpu", weights_only=False)
    vnames = list(v31ck["font_names"]); vc2i = {n: i for i, n in enumerate(vnames)}
    slot2ps93 = {}
    ps2fid = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
        if r["font_id"] in vc2i:
            slot2ps93[vc2i[r["font_id"]]] = r["postscript"]
    slotfam93 = {s: fam(p) for s, p in slot2ps93.items()}
    vmodel = build_model(v31ck["model_config"], len(vnames))
    vmodel.load_state_dict(v31ck["state_dict"], strict=True); vmodel = vmodel.cuda().eval()

    metrics = {"kana_ckpt": str(args.ckpt), "kana_best_epoch": int(ck.get("epoch", 0)),
               "kana_val_proto": ck["metadata"].get("kana_val_proto"),
               "n_classes": n_cls, "cluster_tau": CLUSTER_TAU, "n_clusters": len(clusters),
               "clusters": [[slot2ps[i] for i in v] for v in clusters if len(v) > 1],
               "datasets": {}}
    rows_out = []

    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        glyphs = loader()
        by = defaultdict(list)
        for i, g in enumerate(glyphs):
            by[g["box"]].append(i)
        active = [not is_punct(g["ch"]) for g in glyphs]
        kboxes = []
        for b, idx in by.items():
            act = [i for i in idx if active[i]]
            if act and not any(script(glyphs[i]["ch"]) == "kanji" for i in act):
                kboxes.append(b)
        kboxes = sorted(kboxes)
        gidx = [i for b in kboxes for i in by[b] if active[i]]
        arr = np.stack([glyphs[i]["arr"] for i in gidx])
        emb = embed_kana(kmodel, arr)
        sim = (emb @ P.T).numpy()  # (ng, n_cls)
        lg = logits_v31(vmodel, arr).numpy()  # (ng, 93)
        pos = {gi: k for k, gi in enumerate(gidx)}
        print(f"\n== {ds}: glyphs={len(glyphs)} boxes={len(by)} kana-only boxes={len(kboxes)} active kana glyphs={len(gidx)}", flush=True)

        # cluster score helper: max over member classes
        cscore = np.full((len(gidx), len(clusters)), -1.0, dtype=np.float32)
        for k, mem in enumerate(clusters):
            cscore[:, k] = sim[:, mem].max(axis=1)

        ds_res = {"n_kana_only_boxes": len(kboxes), "n_active_glyphs": len(gidx),
                  "faces": dict(Counter(glyphs[by[b][0]]["ps"] for b in kboxes)),
                  "kana_class": {"rank": []}, "kana_cluster": {"rank": []}, "kana_family": {"rank": []}, "face_stack": {"rank": [], "cluster_hit": []},
                  "baseline_v31_exact": {"rank": []}, "baseline_v31_family": {"rank": []}}
        by_face = defaultdict(lambda: {"boxes": 0, "kana_class": [], "kana_cluster": [], "kana_family": [], "face_stack": [], "v31_exact": [], "v31_fam": [], "pred_top1": Counter()})
        fams_sorted = sorted(set(slot2fam.values()))
        fam_slots = {f: [s for s in range(n_cls) if slot2fam[s] == f] for f in fams_sorted}

        for b in kboxes:
            idx = [i for i in by[b] if active[i]]
            w = np.array([glyphs[i]["raw"] * glyphs[i]["score"] for i in idx], dtype=np.float32); w = w / w.sum()
            rows_p = np.array([pos[i] for i in idx])
            sc = (sim[rows_p] * w[:, None]).sum(0)          # kana class scores
            sc_c = (cscore[rows_p] * w[:, None]).sum(0)     # kana cluster scores
            sc_v = (lg[rows_p] * w[:, None]).sum(0)         # V3.1 logits
            ps_true = glyphs[idx[0]]["ps"]
            tslot = ps2slot[ps_true]; tcid = cid[tslot]
            # kana class rank
            r_cls = rank_of(sc, tslot)
            # kana family rank (weight-tolerant: SongTi-Bold vs SongTi-Heavy share family)
            fam_sc = np.array([sc[fam_slots[f]].max() for f in fams_sorted])
            tfam0 = fam(ps_true)
            r_kfam = int((fam_sc > fam_sc[fams_sorted.index(tfam0)]).sum()) + 1
            # cluster rank
            r_clus = rank_of(sc_c, tcid)
            # face-stack: 93 local faces scored by similarity to their own kana class
            fscore = np.array([sc[local_slot[p]] for p in local_ps])
            r_face = int((fscore > fscore[local_ps.index(ps_true)]).sum()) + 1
            top_face_ps = local_ps[int(np.argmax(fscore))]
            top_face_cluster_hit = int(cid[local_slot[top_face_ps]] == tcid)
            # V3.1 baseline
            v_true = vc2i[ps2fid[ps_true]]; vfam = fam(ps_true)
            r_v = int((sc_v > sc_v[v_true]).sum()) + 1
            order_v = np.argsort(-sc_v)
            r_vf = next(j for j, s in enumerate(order_v) if slotfam93[int(s)] == vfam) + 1
            top1_slot = int(np.argmax(sc)); top1_c = int(np.argmax(sc_c))
            ds_res["kana_class"]["rank"].append(r_cls); ds_res["kana_cluster"]["rank"].append(r_clus)
            ds_res["kana_family"]["rank"].append(r_kfam)
            ds_res["face_stack"]["rank"].append(r_face); ds_res["face_stack"]["cluster_hit"].append(top_face_cluster_hit)
            ds_res["baseline_v31_exact"]["rank"].append(r_v); ds_res["baseline_v31_family"]["rank"].append(r_vf)
            f = by_face[ps_true]
            f["boxes"] += 1; f["kana_class"].append(r_cls); f["kana_cluster"].append(r_clus); f["kana_family"].append(r_kfam); f["face_stack"].append(r_face)
            f["v31_exact"].append(r_v); f["v31_fam"].append(r_vf); f["pred_top1"][slot2ps[top1_slot]] += 1
            rows_out.append({
                "dataset": ds, "text_box_id": b, "page_index": glyphs[idx[0]]["page"], "true_postscript": ps_true,
                "true_family": fam(ps_true), "n_glyphs": len(idx), "chars": "".join(glyphs[i]["ch"] for i in idx),
                "pred_kana_postscript": slot2ps[top1_slot], "pred_kana_cluster": ";".join(slot2ps[j] for j in clusters[top1_c]),
                "kana_class_rank": r_cls, "kana_cluster_rank": r_clus, "kana_family_rank": r_kfam, "true_kana_class": slot2ps[tslot],
                "pred_kana_family": slot2fam[top1_slot],
                "top3_kana": ";".join(slot2ps[int(s)] for s in np.argsort(-sc)[:3]),
                "top1_sim": round(float(sc[top1_slot]), 4), "true_class_sim": round(float(sc[tslot]), 4),
                "face_stack_rank": r_face, "face_stack_top1": top_face_ps, "face_stack_cluster_hit": top_face_cluster_hit,
                "v31_top1_postscript": slot2ps93[int(np.argmax(sc_v))], "v31_exact_rank": r_v, "v31_family_rank": r_vf,
            })

        ds_res["kana_class"] = stats(ds_res["kana_class"]["rank"])
        ds_res["kana_cluster"] = stats(ds_res["kana_cluster"]["rank"])
        ds_res["kana_family"] = stats(ds_res["kana_family"]["rank"])
        fs = ds_res["face_stack"]; ds_res["face_stack"] = {"rank": stats(fs["rank"]), "cluster_hit_top1_rate": float(np.mean(fs["cluster_hit"]))}
        ds_res["baseline_v31_exact"] = stats(ds_res["baseline_v31_exact"]["rank"])
        ds_res["baseline_v31_family"] = stats(ds_res["baseline_v31_family"]["rank"])
        ds_res["by_face"] = {}
        for ps, f in by_face.items():
            ds_res["by_face"][ps] = {
                "boxes": f["boxes"],
                "kana_class": stats(f["kana_class"]), "kana_cluster": stats(f["kana_cluster"]), "kana_family": stats(f["kana_family"]),
                "face_stack": stats(f["face_stack"]), "v31_exact": stats(f["v31_exact"]), "v31_family": stats(f["v31_fam"]),
                "pred_kana_top1": dict(f["pred_top1"]),
            }
        metrics["datasets"][ds] = ds_res

        def line(name, v):
            print(f"  {name:24s} n={v['n']:3d} T1 {v['top1']*100:5.2f} T3 {v['top3']*100:5.2f} T10 {v['top10']*100:5.2f} MRR {v['mrr']:.3f} mean {v['mean_rank']:.2f}", flush=True)
        line("kana_class", ds_res["kana_class"]); line("kana_cluster", ds_res["kana_cluster"]); line("kana_family", ds_res["kana_family"])
        line("face_stack", ds_res["face_stack"]["rank"]); line("baseline_v31_exact", ds_res["baseline_v31_exact"]); line("baseline_v31_family", ds_res["baseline_v31_family"])
        print(f"  face_stack cluster-hit@1 {ds_res['face_stack']['cluster_hit_top1_rate']*100:.1f}%", flush=True)
        print("  by face:", flush=True)
        for ps, v in ds_res["by_face"].items():
            print(f"    {ps:22s} boxes={v['boxes']:3d} kana_class T1 {v['kana_class']['top1']*100:5.1f} kana_cluster T1 {v['kana_cluster']['top1']*100:5.1f} kana_family T1 {v['kana_family']['top1']*100:5.1f} face_stack T1 {v['face_stack']['top1']*100:5.1f} | v31 exact T1 {v['v31_exact']['top1']*100:5.1f} fam T1 {v['v31_family']['top1']*100:5.1f} | pred top1 {v['pred_kana_top1']}", flush=True)
        print("  per-box:", flush=True)
        for r in [x for x in rows_out if x["dataset"] == ds]:
            print(f"    {r['text_box_id']:6s} {r['true_postscript']:20s} {r['chars'][:8]:10s} -> {r['pred_kana_postscript']:22s} cls_rank {r['kana_class_rank']:3d} clus_rank {r['kana_cluster_rank']:3d} sim {r['top1_sim']:.3f}/{r['true_class_sim']:.3f} | v31 {r['v31_top1_postscript']} ({r['v31_exact_rank']}/{r['v31_family_rank']})", flush=True)

    with (out_dir / "predictions_kana_boxes.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    (out_dir / "metrics_kana_eval.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
