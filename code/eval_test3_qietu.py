"""Evaluate old / Uta-base / FontNetV3 on the REAL manga test3 single-glyph crops from
data/qietu (612 CharSpot glyphs from 72 human-annotated text boxes; optional local benchmark, not shipped).

Inputs: qietu/manifest.csv + qietu/crops.zip (preprocessed_96/*.png, glyphs/*.png).
Labels: text-box level human font annotations inherited to glyphs (weak glyph labels);
        4 text boxes have empty postscript_name and are resolved by unique family mapping:
          YW DanGuYin / Default -> YWDanGuYin-Medium
          YW LeiGuiTi / Default -> YWLeiGuiTi-Bold
Outputs: predictions_test3.csv, metrics_test3.json, report_test3.md in --out-dir (fresh).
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
from PIL import Image
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402
from review_preprocess import preprocess_web_image  # noqa: E402

QIETU = Path("data/qietu")
ANNOT = Path("data/test3_annotations.csv")
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
OLD_CKPT = PROJ / "models" / "youwang_style_v1" / "best_model.pt"
UTA_CKPT = PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt"
V3_CKPT = HERE / "runs" / "final_ckpt.pt"
UTA_PROTO = HERE / "_uta_proto_aligned.npy"

FAMILY_FALLBACK = {
    "YW DanGuYin": "YWDanGuYin-Medium",
    "YW LeiGuiTi": "YWLeiGuiTi-Bold",
}


def rank_stats(ranks):
    r = torch.as_tensor(ranks, dtype=torch.float32)
    n = len(r)
    return {
        "n": int(n),
        "top1_hits": int((r <= 1).sum()), "top1_rate": float((r <= 1).float().mean()),
        "top3_hits": int((r <= 3).sum()), "top3_rate": float((r <= 3).float().mean()),
        "top10_hits": int((r <= 10).sum()), "top10_rate": float((r <= 10).float().mean()),
        "mrr": float((1.0 / r).mean()), "mean_rank": float(r.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PROJ / "review_output" / "test3_qietu_v3_eval")
    ap.add_argument("--keep-choonpu", action="store_true", help="keep 'ー' (treat as kana, not punctuation)")
    args = ap.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---- punctuation filter (project punctuation set + Unicode P*/S*) ----
    PROJ_PUNCT = set("。、，．！？!?「」『』（）()［］【】…ー・〜～：；／-")
    if args.keep_choonpu:
        PROJ_PUNCT.discard("ー")
    def is_punct(ch: str) -> bool:
        return len(ch) >= 1 and all((c in PROJ_PUNCT) or unicodedata.category(c)[0] in ("P", "S") for c in ch)

    # ---- class mapping from Uta base checkpoint (same 93 classes as V3) ----
    uta_ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    names = list(uta_ck["font_names"]); c2i = {n: i for i, n in enumerate(names)}
    ps2fid = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]

    # ---- qietu manifest + labels ----
    all_rows = list(csv.DictReader(open(QIETU / "manifest.csv", encoding="utf-8-sig", newline="")))
    excluded_rows = [r for r in all_rows if is_punct(r["charspot_char"].strip())]
    rows = [r for r in all_rows if not is_punct(r["charspot_char"].strip())]
    excl_counts = Counter(r["charspot_char"] for r in excluded_rows)
    print(f"punctuation filter: kept {len(rows)} / {len(all_rows)}, excluded {len(excluded_rows)} {dict(excl_counts)}", flush=True)
    n = len(rows)
    label_source = []
    for r in rows:
        ps = r["inherited_postscript_face"].strip()
        src = "postscript_name"
        if not ps:
            ps = FAMILY_FALLBACK[r["inherited_font_family"].strip()]
            src = "family_fallback"
        r["_ps"] = ps; r["_fid"] = ps2fid[ps]; r["_slot"] = c2i[r["_fid"]]; r["_label_source"] = src
        label_source.append(src)

    # ---- inputs from qietu preprocessed_96 ----
    arr = np.zeros((n, 96, 96), dtype=np.uint8)
    with zipfile.ZipFile(QIETU / "crops.zip") as z:
        for i, r in enumerate(rows):
            with Image.open(io.BytesIO(z.read(r["preprocessed_path"]))) as im:
                canvas = np.asarray(im.convert("L"), dtype=np.uint8)
                assert canvas.shape == (96, 96)
                arr[i] = 255 - canvas
        # consistency check: recompute preprocess from glyph crops for 24 samples
        mism = 0
        for i in range(0, n, max(1, n // 24)):
            with Image.open(io.BytesIO(z.read(rows[i]["glyph_path"]))) as gim:
                t, _ = preprocess_web_image(gim.convert("L"))
            rec = np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)
            if not np.array_equal(rec, arr[i]):
                mism += 1
        print("preprocess consistency mismatches on sampled glyphs:", mism)
    y = torch.tensor([r["_slot"] for r in rows], dtype=torch.long)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.inference_mode()
    def infer(model, bs=512):
        embs, logits = [], []
        model.eval()
        for i in range(0, n, bs):
            x = torch.from_numpy(arr[i:i + bs].astype(np.float32) / 255.0).unsqueeze(1).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                e, l = model(x)
            embs.append(e.float().cpu()); logits.append(l.float().cpu())
        return torch.cat(embs), torch.cat(logits)

    def ranks_from_scores(scores):
        order = scores.argsort(dim=1, descending=True)
        rank = (order == y[:, None]).nonzero(as_tuple=False)[:, 1] + 1
        return rank.numpy(), order.numpy()

    preds = {}
    orders = {}
    # old
    old_ck = torch.load(OLD_CKPT, map_location="cpu", weights_only=False)
    old_m = build_model({"arch": "font_embedder", "embedding_dim": int(old_ck["model_config"]["embedding_dim"])}, len(names))
    old_m.load_state_dict(old_ck["state_dict"], strict=True); old_m = old_m.to(dev)
    _, old_logits = infer(old_m)
    preds["old_logits"], orders["old_logits"] = ranks_from_scores(old_logits)
    # uta base
    uta_m = build_model({"arch": "font_embedder", "embedding_dim": int(uta_ck["model_config"]["embedding_dim"])}, len(names))
    uta_m.load_state_dict(uta_ck["state_dict"], strict=True); uta_m = uta_m.to(dev)
    uta_emb, uta_logits = infer(uta_m)
    preds["uta_base_logits"], orders["uta_base_logits"] = ranks_from_scores(uta_logits)
    up = torch.tensor(np.load(UTA_PROTO), dtype=torch.float32)
    up = F.normalize(up, dim=1)
    preds["uta_base_proto"], orders["uta_base_proto"] = ranks_from_scores(uta_emb @ up.T)
    # v3
    v3_ck = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
    v3_m = build_model(v3_ck["model_config"], len(names))
    v3_m.load_state_dict(v3_ck["state_dict"], strict=True); v3_m = v3_m.to(dev)
    v3_emb, v3_logits = infer(v3_m)
    preds["v3_logits"], orders["v3_logits"] = ranks_from_scores(v3_logits)
    vp = torch.tensor(np.asarray(v3_ck["prototypes"], dtype=np.float32))
    vp = F.normalize(vp, dim=1)
    preds["v3_proto"], orders["v3_proto"] = ranks_from_scores(v3_emb @ vp.T)

    def subset(mask):
        idx = np.where(mask)[0]
        return {k: rank_stats(v[idx]) for k, v in preds.items()}

    masks = {
        "all": np.ones(n, dtype=bool),
        "resolved_postscript_only": np.array([s == "postscript_name" for s in label_source]),
        "family_fallback_only": np.array([s == "family_fallback" for s in label_source]),
        "clean_no_flags": np.array([not r["review_flags"] for r in rows]),
        "flagged": np.array([bool(r["review_flags"]) for r in rows]),
        "flag_low_score": np.array([r["flag_low_score"] == "true" for r in rows]),
        "flag_parent_overlap": np.array([r["flag_parent_overlap"] == "true" for r in rows]),
    }
    metrics = {"n": n, "overall": subset(masks["all"]),
               "excluded_punctuation": {"n": len(excluded_rows), "chars": dict(excl_counts),
                                        "rule": "CharSpot predicted char is punctuation/symbol (project punctuation set + Unicode P*/S*); 'ー' kept" if args.keep_choonpu else "CharSpot predicted char is punctuation/symbol (project punctuation set incl. 'ー' + Unicode P*/S*)"},
               "subsets": {k: {"n": int(masks[k].sum()), **subset(masks[k])} for k in masks if k != "all"},
               "label_source_counts": dict(Counter(label_source))}
    # by font face
    by_face = {}
    for ps in sorted({r["_ps"] for r in rows}):
        m = np.array([r["_ps"] == ps for r in rows])
        by_face[ps] = {"n": int(m.sum()), "n_text_boxes": len({rows[i]["text_box_id"] for i in np.where(m)[0]}),
                       "label_source": sorted({rows[i]["_label_source"] for i in np.where(m)[0]}),
                       **subset(m)}
    metrics["by_face"] = by_face
    # by page
    by_page = {}
    for pg in sorted({int(r["page_index"]) for r in rows}):
        m = np.array([int(r["page_index"]) == pg for r in rows])
        by_page[str(pg)] = {"n": int(m.sum()), "n_text_boxes": len({rows[i]["text_box_id"] for i in np.where(m)[0]}), **subset(m)}
    metrics["by_page"] = by_page
    # ---- family-level (same-family accepted) diagnostics ----
    slot2ps = {c2i[ps2fid[p]]: p for p in ps2fid}
    FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}
    def fam(ps):
        base = ps.split("-")[0].lower()
        return FAMILY_ALIAS.get(base, base)
    true_fams = [fam(r["_ps"]) for r in rows]
    slot_fam = {s: fam(p) for s, p in slot2ps.items()}
    present_slots = {int(r["_slot"]) for r in rows}
    fam_metrics = {}; restricted = {}; fam_orders = {}; fam_ranks = {}; fam_by_face = {}; fam_by_page = {}; fam_conf = {}
    for key, order in orders.items():
        fr = []; fo = []
        for i in range(n):
            tf = true_fams[i]
            seq = [slot_fam[int(s)] for s in order[i]]
            pos = seq.index(tf)
            fr.append(pos + 1); fo.append(seq[0])
        fam_orders[key] = fo; fam_ranks[key] = fr
        fam_metrics[key] = rank_stats(fr)
        rr = []
        for i in range(n):
            seq = [int(s) for s in order[i] if int(s) in present_slots]
            rr.append(seq.index(int(y[i])) + 1)
        restricted[key] = rank_stats(rr)
        # family-level breakdowns
        for ps in sorted({r["_ps"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["_ps"] == ps]
            fam_by_face.setdefault(ps, {"n": len(idx), "family": fam(ps), "n_text_boxes": len({rows[i]["text_box_id"] for i in idx}),
                                        "label_source": sorted({rows[i]["_label_source"] for i in idx})})
            fam_by_face[ps][key] = rank_stats([fr[i] for i in idx])
        for pg in sorted({int(r["page_index"]) for r in rows}):
            idx = [i for i, r in enumerate(rows) if int(r["page_index"]) == pg]
            fam_by_page.setdefault(str(pg), {"n": len(idx), "n_text_boxes": len({rows[i]["text_box_id"] for i in idx})})
            fam_by_page[str(pg)][key] = rank_stats([fr[i] for i in idx])
        c = Counter()
        for i in range(n):
            if fo[i] != true_fams[i]:
                c[(true_fams[i], fo[i])] += 1
        fam_conf[key] = [{"true_family": t, "pred_family": p, "count": cnt} for (t, p), cnt in c.most_common(15)]
    metrics["family_level"] = fam_metrics
    metrics["family_level_by_face"] = fam_by_face
    metrics["family_level_by_page"] = fam_by_page
    metrics["family_level_top_confusions"] = fam_conf
    metrics["restricted_to_test3_faces"] = {"n_faces": len(present_slots), **restricted}
    metrics["n_families_all93"] = len({fam(p) for p in ps2fid})
    metrics["n_families_in_test3"] = len(set(true_fams))

    # confusions for v3 logits
    conf = Counter()
    for i in range(n):
        p = int(orders["v3_logits"][i, 0])
        if p != int(y[i]):
            conf[(rows[i]["_ps"], slot2ps[p])] += 1
    metrics["v3_top_confusions"] = [{"true": t, "pred": p, "count": c} for (t, p), c in conf.most_common(20)]
    # predictions CSV
    fields = ["glyph_id", "text_box_id", "sample_id", "page_index", "reading_order", "charspot_char", "charspot_score",
              "review_flags", "inherited_font_family", "true_postscript", "true_family", "label_source",
              "old_logits_rank", "uta_base_logits_rank", "uta_base_proto_rank", "v3_logits_rank", "v3_proto_rank",
              "old_logits_family_rank", "uta_base_logits_family_rank", "v3_logits_family_rank", "v3_proto_family_rank",
              "v3_logits_top1", "v3_logits_top1_family", "v3_proto_top1"]
    with (out / "predictions_test3.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({
                "glyph_id": r["glyph_id"], "text_box_id": r["text_box_id"], "sample_id": r["sample_id"],
                "page_index": r["page_index"], "reading_order": r["reading_order"],
                "charspot_char": r["charspot_char"], "charspot_score": r["charspot_score"], "review_flags": r["review_flags"],
                "inherited_font_family": r["inherited_font_family"], "true_postscript": r["_ps"], "true_family": true_fams[i],
                "label_source": r["_label_source"],
                "old_logits_rank": int(preds["old_logits"][i]), "uta_base_logits_rank": int(preds["uta_base_logits"][i]),
                "uta_base_proto_rank": int(preds["uta_base_proto"][i]), "v3_logits_rank": int(preds["v3_logits"][i]),
                "v3_proto_rank": int(preds["v3_proto"][i]),
                "old_logits_family_rank": int(fam_ranks["old_logits"][i]), "uta_base_logits_family_rank": int(fam_ranks["uta_base_logits"][i]),
                "v3_logits_family_rank": int(fam_ranks["v3_logits"][i]), "v3_proto_family_rank": int(fam_ranks["v3_proto"][i]),
                "v3_logits_top1": slot2ps[int(orders["v3_logits"][i, 0])], "v3_logits_top1_family": fam_orders["v3_logits"][i],
                "v3_proto_top1": slot2ps[int(orders["v3_proto"][i, 0])],
            })
    (out / "metrics_test3.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- print summary ----
    o = metrics["overall"]
    print(f"n={n}  label sources={metrics['label_source_counts']}")
    for k in ("old_logits", "uta_base_logits", "uta_base_proto", "v3_logits", "v3_proto"):
        m = o[k]
        print(f"  {k:16s} Top-1 {m['top1_rate']*100:6.2f}%  Top-3 {m['top3_rate']*100:6.2f}%  Top-10 {m['top10_rate']*100:6.2f}%  mean {m['mean_rank']:.2f}  MRR {m['mrr']:.3f}")
    print("subsets (v3_logits):")
    for k, v in metrics["subsets"].items():
        print(f"  {k:24s} n={v['n']:3d} Top-1 {v['v3_logits']['top1_rate']*100:6.2f}%  Top-3 {v['v3_logits']['top3_rate']*100:6.2f}%  | uta_base Top-1 {v['uta_base_logits']['top1_rate']*100:6.2f}%  old Top-1 {v['old_logits']['top1_rate']*100:6.2f}%")
    print("by face:")
    for ps, v in sorted(by_face.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {ps:24s} n={v['n']:3d} boxes={v['n_text_boxes']:2d} old {v['old_logits']['top1_rate']*100:5.1f} uta {v['uta_base_logits']['top1_rate']*100:5.1f} v3log {v['v3_logits']['top1_rate']*100:5.1f} v3proto {v['v3_proto']['top1_rate']*100:5.1f} v3top3 {v['v3_logits']['top3_rate']*100:5.1f}")
    print("by page (v3_logits top1/top3):")
    for pg, v in by_page.items():
        print(f"  p{pg}: n={v['n']:3d} v3 {v['v3_logits']['top1_rate']*100:5.1f}/{v['v3_logits']['top3_rate']*100:5.1f}  uta {v['uta_base_logits']['top1_rate']*100:5.1f} old {v['old_logits']['top1_rate']*100:5.1f}")
    print(f"family-level (same-family accepted; 93 classes -> {metrics['n_families_all93']} families; test3 has {metrics['n_families_in_test3']} families):")
    for k in ("old_logits", "uta_base_logits", "uta_base_proto", "v3_logits", "v3_proto"):
        f = fam_metrics[k]; r = restricted[k]
        print(f"  {k:16s} FAM Top-1 {f['top1_rate']*100:6.2f}% Top-3 {f['top3_rate']*100:6.2f}% Top-10 {f['top10_rate']*100:6.2f}% MRR {f['mrr']:.3f} mean {f['mean_rank']:.2f} | restricted-12 exact Top-1 {r['top1_rate']*100:6.2f}% Top-3 {r['top3_rate']*100:6.2f}%")
    print("family-level by face:")
    for ps, v in sorted(fam_by_face.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {ps:24s} fam={v['family']:14s} n={v['n']:3d} old {v['old_logits']['top1_rate']*100:5.1f} uta {v['uta_base_logits']['top1_rate']*100:5.1f} v3log {v['v3_logits']['top1_rate']*100:5.1f}/{v['v3_logits']['top3_rate']*100:5.1f} v3proto {v['v3_proto']['top1_rate']*100:5.1f}")
    print("family-level by page (v3_logits top1/top3):")
    for pg, v in fam_by_page.items():
        print(f"  p{pg}: n={v['n']:3d} v3 {v['v3_logits']['top1_rate']*100:5.1f}/{v['v3_logits']['top3_rate']*100:5.1f}  uta {v['uta_base_logits']['top1_rate']*100:5.1f} old {v['old_logits']['top1_rate']*100:5.1f}")
    print("top family confusions (v3_logits):", metrics["family_level_top_confusions"]["v3_logits"][:8])
    print("top exact confusions:", metrics["v3_top_confusions"][:8])
    print("wrote", out)


if __name__ == "__main__":
    main()
