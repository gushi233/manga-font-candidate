"""Sentence-level combination of KANJI + KANA recognition with page-level font-stack context.

  kanji boxes      : kanji head logits, FINAL aggregation (kanji glyphs only, w=size*score)
  kana-only boxes  : kana prototype search over 115 kana design classes -> per-face kana support
                     + page context boost from kanji boxes predicted on the SAME page
                     score_ctx[F] = sim_kana(F's own kana design) + B * count_page(F)/max_count
  (B=0 -> isolated kana model only; B>0 -> multi-recognition with stack context)

Supports either a dual checkpoint (--dual-ckpt) or separate kanji/kana checkpoints (--kanji-ckpt + --kana-ckpt).
Outputs: <out-dir>/{metrics_stack_context.json, predictions_stack_context.csv}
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402
from eval_dual import load_test2, load_test3, is_punct, script, fam, stats, rank_of, MANIFEST  # noqa: E402

OUT = PROJ / "review_output" / "dual_eval"


@torch.inference_mode()
def run_dual(ck, canvases, bs=512):
    model = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    embs, lks = [], []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        e, lk, la = model(x)
        embs.append(e.float().cpu()); lks.append(lk.float().cpu())
    return torch.cat(embs), torch.cat(lks), F.normalize(torch.tensor(np.asarray(ck["prototypes_kana"], dtype=np.float32)), dim=1)


@torch.inference_mode()
def run_pair(kck, akck, canvases, bs=512):
    km = build_model(kck["model_config"], len(kck["font_names"]))
    km.load_state_dict(kck["state_dict"], strict=True); km = km.cuda().eval()
    am = build_model(akck["model_config"], len(akck["kana_classes"]))
    am.load_state_dict(akck["state_dict"], strict=True); am = am.cuda().eval()
    lks, embs_a = [], []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            _, lk = km(x)
            ea, _ = am(x)
        lks.append(lk.float().cpu()); embs_a.append(ea.float().cpu())
    pa = F.normalize(torch.tensor(np.asarray(akck["prototypes"], dtype=np.float32)), dim=1)
    return torch.cat(embs_a), torch.cat(lks), pa


@torch.inference_mode()
def kanji_logits_of(path, canvases, bs=512):
    """Kanji-head logits for any checkpoint (single FontNetV3 or dual)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "kana_classes" in ck:
        m = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    else:
        m = build_model(ck["model_config"], len(ck["font_names"]))
    m.load_state_dict(ck["state_dict"], strict=True); m = m.cuda().eval()
    out = []
    for i in range(0, len(canvases), bs):
        x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            _, lk = m(x)[:2]
        out.append(lk.float().cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual-ckpt", type=Path, default=None)
    ap.add_argument("--kanji-ckpt", type=Path, default=None)
    ap.add_argument("--kana-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--boost", type=float, default=2.0)
    ap.add_argument("--page-prior", type=float, default=0.15)
    ap.add_argument("--tag", default="dual_w32")
    ap.add_argument("--kanji-ckpts", default="", help="comma-separated kanji checkpoints (single or dual) for probability ensemble")
    args = ap.parse_args()
    k_paths = [Path(x.strip()) for x in args.kanji_ckpts.split(",") if x.strip()]
    out_dir = args.out_dir.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    if args.dual_ckpt:
        ck = torch.load(args.dual_ckpt, map_location="cpu", weights_only=False)
        kana_classes = ck["kana_classes"]; kanji_names = list(ck["font_names"]); kana_ck = None
    else:
        assert args.kanji_ckpt and args.kana_ckpt
        ck = torch.load(args.kanji_ckpt, map_location="cpu", weights_only=False)
        kana_ck = torch.load(args.kana_ckpt, map_location="cpu", weights_only=False)
        kana_classes = kana_ck["kana_classes"]; kanji_names = list(ck["font_names"])
    kc2i = {n: i for i, n in enumerate(kanji_names)}
    ps2fid = {}; slot2ps93 = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
        if r["font_id"] in kc2i: slot2ps93[kc2i[r["font_id"]]] = r["postscript"]
    slotfam93 = {s: fam(p) for s, p in slot2ps93.items()}
    kslot2ps = {c["slot"]: c["postscript"] for c in kana_classes}
    kps2slot = {m: c["slot"] for c in kana_classes for m in c["members"]}
    kslot2fam = {c["slot"]: fam(c["postscript"]) for c in kana_classes}
    klib = json.loads((HERE / "kana_font_lib.json").read_text(encoding="utf-8"))
    local_ps = [f["postscript"] for f in klib["fonts"] if f["source"] == "local93"]
    local_slot = {ps: kps2slot[ps] for ps in local_ps}
    fams_sorted = sorted(set(kslot2fam.values()))
    fam_slots = {f: [s for s in range(len(kana_classes)) if kslot2fam[s] == f] for f in fams_sorted}

    metrics = {"tag": args.tag, "boost": args.boost, "kanji_ckpts": [str(x) for x in k_paths] if k_paths else None,
               "dual_ckpt": str(args.dual_ckpt) if args.dual_ckpt else None,
               "kanji_ckpt": str(args.kanji_ckpt) if args.kanji_ckpt else None,
               "kana_ckpt": str(args.kana_ckpt) if args.kana_ckpt else None, "datasets": {}}
    rows_out = []
    for ds, loader in (("test2", load_test2), ("test3", load_test3)):
        g = loader()
        by = defaultdict(list)
        for i, x in enumerate(g): by[x["box"]].append(i)
        active = [not is_punct(x["ch"]) for x in g]
        boxes = sorted(by)
        arr = np.stack([x["canvas"] for x in g])
        emb_a, lk, pa = (run_dual(ck, arr) if args.dual_ckpt else run_pair(ck, kana_ck, arr))
        sim_a = (emb_a @ pa.T).numpy()
        lg_ens = [kanji_logits_of(p, arr) for p in k_paths] if k_paths else None
        print(f"\n== {ds}: glyphs={len(g)} boxes={len(boxes)}", flush=True)

        # ---- first pass: kanji boxes -> ranking & page face counts ----
        box_info = {}
        page_face_counts = defaultdict(Counter)
        page_face_w = defaultdict(lambda: defaultdict(float))
        for b in boxes:
            idx = by[b]; act = [i for i in idx if active[i]]
            if not act: continue
            ps_true = g[idx[0]]["ps"]; tfam = fam(ps_true)
            ki = [i for i in act if script(g[i]["ch"]) == "kanji"]
            if ki:
                w = np.array([g[i]["raw"] * g[i]["score"] for i in ki], dtype=np.float32); w /= w.sum()
                if lg_ens is not None:
                    sc = np.zeros(lk.shape[1], dtype=np.float32)
                    for L in lg_ens:
                        s_ = (L[ki] * w[:, None]).sum(0)
                        e_ = np.exp(s_ - s_.max()); sc += e_ / e_.sum()
                    sc /= len(lg_ens)
                else:
                    sc = (lk[ki].numpy() * w[:, None]).sum(0)
                order = np.argsort(-sc); vt = kc2i[ps2fid[ps_true]]
                r_ex = int(np.where(order == vt)[0][0]) + 1
                r_fam = next(j for j, s in enumerate(order) if slotfam93[int(s)] == tfam) + 1
                top1_ps = slot2ps93[int(order[0])]
                page_face_counts[g[idx[0]]["page"]][top1_ps] += 1
                ex = np.exp(sc - sc.max()); prob = ex / ex.sum()
                page_face_w[g[idx[0]]["page"]][top1_ps] += float(prob[int(order[0])])
                box_info[b] = {"mode": "kanji", "ps": ps_true, "fam": tfam, "page": g[idx[0]]["page"], "chars": "".join(g[i]["ch"] for i in idx),
                               "order": order, "sc": sc, "r_ex": r_ex, "r_fam": r_fam, "pred": top1_ps,
                               "pred_fam": slotfam93[int(order[0])], "top3": [slot2ps93[int(s)] for s in order[:3]]}
            else:
                box_info[b] = {"mode": "kana", "ps": ps_true, "fam": tfam, "page": g[idx[0]]["page"], "chars": "".join(g[i]["ch"] for i in idx), "act": act}

        # ---- second pass: kana-only boxes with page context ----
        acc = {"kana_exact_iso": [], "kana_fam_iso": [], "kana_exact_ctx": [], "kana_fam_ctx": [], "kana_top3_ctx": [], "kana_top3_fam_ctx": [],
               "ov_exact": [], "ov_fam": [], "ov_exact_iso": [], "ov_fam_iso": []}
        modes = Counter(); kana_by_face = defaultdict(lambda: {"boxes": 0, "exact_ctx": [], "fam_ctx": [], "pred": Counter(), "modes": Counter()})
        for b in boxes:
            inf = box_info.get(b)
            if inf is None: continue
            if inf["mode"] == "kanji":
                acc["ov_exact"].append(inf["r_ex"]); acc["ov_fam"].append(inf["r_fam"])
                acc["ov_exact_iso"].append(inf["r_ex"]); acc["ov_fam_iso"].append(inf["r_fam"])
                rows_out.append({"dataset": ds, "text_box_id": b, "page_index": inf["page"], "mode": "kanji", "true_postscript": inf["ps"], "true_family": inf["fam"],
                                 "chars": inf["chars"], "resolved_by": "kanji_head", "pred_postscript": inf["pred"], "pred_family": inf["pred_fam"],
                                 "exact_rank": inf["r_ex"], "family_rank": inf["r_fam"], "top3": ";".join(inf["top3"]),
                                 "kana_top1": "", "isolated_exact_rank": "", "page_faces": ""})
                continue
            idx = by[b]; act = [i for i in idx if active[i]]
            w_all = np.array([g[i]["raw"] * g[i]["score"] for i in act], dtype=np.float32); w_all /= w_all.sum()
            sc_a = (sim_a[act] * w_all[:, None]).sum(0)
            # isolated kana-model face ranking
            fscore_iso = np.array([sc_a[local_slot[p]] for p in local_ps])
            order_iso = np.argsort(-fscore_iso)
            tslot = kps2slot[inf["ps"]]; tfam = inf["fam"]
            r_ex_iso = int(np.where(order_iso == local_ps.index(inf["ps"]))[0][0]) + 1
            r_fam_iso = next(j for j, k in enumerate(order_iso) if fam(local_ps[int(k)]) == tfam) + 1
            # ---- two-stage page context combination ----
            page = inf["page"]; pc = page_face_counts.get(page, Counter()); pw = page_face_w.get(page, {})
            f_iso_ps = local_ps[int(order_iso[0])]; s_iso = float(fscore_iso[order_iso[0]])
            page_fs = {F: float(fscore_iso[local_ps.index(F)]) for F in pw if F in local_ps}
            max_page_fs = max(page_fs.values()) if page_fs else 0.0
            stack_case = bool(pw) and (max_page_fs < 0.5 * s_iso) and (r_ex_iso > 10 or s_iso < 0.80)
            fscore_ctx = fscore_iso.copy()
            if pw:
                mx = max(pw.values())
                B = args.boost if stack_case else args.page_prior
                for F, wv in pw.items():
                    if F in local_ps:
                        fscore_ctx[local_ps.index(F)] += B * (wv / mx)
            order_ctx = np.argsort(-fscore_ctx)
            r_ex_ctx = int(np.where(order_ctx == local_ps.index(inf["ps"]))[0][0]) + 1
            r_fam_ctx = next(j for j, k in enumerate(order_ctx) if fam(local_ps[int(k)]) == tfam) + 1
            top1_ctx = local_ps[int(order_ctx[0])]; top3_ctx = [local_ps[int(k)] for k in order_ctx[:3]]
            kana_top1_slot = int(np.argmax(sc_a)); kana_top1_ps = kslot2ps[kana_top1_slot]
            if stack_case and top1_ctx in pw:
                mode = "page_stack_fallback"
            elif top1_ctx == f_iso_ps:
                mode = "kana_direct"
            elif top1_ctx in pw and fam(top1_ctx) == fam(f_iso_ps):
                mode = "kana_family+page"
            else:
                mode = "kana_model"
            modes[mode] += 1
            acc["kana_exact_iso"].append(r_ex_iso); acc["kana_fam_iso"].append(r_fam_iso)
            acc["kana_exact_ctx"].append(r_ex_ctx); acc["kana_fam_ctx"].append(r_fam_ctx)
            acc["kana_top3_ctx"].append(r_ex_ctx <= 3); acc["kana_top3_fam_ctx"].append(r_fam_ctx <= 3)
            acc["ov_exact"].append(r_ex_ctx); acc["ov_fam"].append(r_fam_ctx)
            acc["ov_exact_iso"].append(r_ex_iso); acc["ov_fam_iso"].append(r_fam_iso)
            f = kana_by_face[inf["ps"]]; f["boxes"] += 1; f["exact_ctx"].append(r_ex_ctx); f["fam_ctx"].append(r_fam_ctx); f["pred"][top1_ctx] += 1; f["modes"][mode] += 1
            rows_out.append({"dataset": ds, "text_box_id": b, "page_index": page, "mode": "kana", "true_postscript": inf["ps"], "true_family": tfam,
                             "chars": inf["chars"], "resolved_by": mode, "pred_postscript": top1_ctx, "pred_family": fam(top1_ctx),
                             "exact_rank": r_ex_ctx, "family_rank": r_fam_ctx, "top3": ";".join(top3_ctx),
                             "kana_top1": kana_top1_ps, "isolated_exact_rank": r_ex_iso, "page_faces": ";".join(f"{k}x{v}" for k, v in pc.most_common())})

        res = {"n_boxes": len([b for b in boxes if b in box_info]),
               "kana_only": {"n": len(acc["kana_exact_ctx"]), "exact_isolated": stats(acc["kana_exact_iso"]), "family_isolated": stats(acc["kana_fam_iso"]),
                             "exact_ctx": stats(acc["kana_exact_ctx"]), "family_ctx": stats(acc["kana_fam_ctx"]),
                             "top3_exact_rate": float(np.mean(acc["kana_top3_ctx"])), "top3_family_rate": float(np.mean(acc["kana_top3_fam_ctx"])),
                             "resolution_modes": dict(modes),
                             "by_face": {ps: {"boxes": v["boxes"], "exact_ctx": stats(v["exact_ctx"]), "family_ctx": stats(v["fam_ctx"]),
                                              "pred_top1": dict(v["pred"]), "modes": dict(v["modes"])} for ps, v in kana_by_face.items()}},
               "overall": {"n": len(acc["ov_exact"]), "exact": stats(acc["ov_exact"]), "family": stats(acc["ov_fam"]),
                           "exact_isolated": stats(acc["ov_exact_iso"]), "family_isolated": stats(acc["ov_fam_iso"])}}
        metrics["datasets"][ds] = res

        def line(name, v):
            print(f"  {name:26s} n={v['n']:3d} T1 {v['top1']*100:5.2f} T3 {v['top3']*100:5.2f} T10 {v['top10']*100:5.2f} MRR {v['mrr']:.3f}", flush=True)
        k = res["kana_only"]
        line("kana exact (isolated)", k["exact_isolated"]); line("kana family (isolated)", k["family_isolated"])
        line("kana exact (+page ctx)", k["exact_ctx"]); line("kana family (+page ctx)", k["family_ctx"])
        print(f"  kana ctx top3: exact {k['top3_exact_rate']*100:.2f}% family {k['top3_family_rate']*100:.2f}% modes {dict(modes)}", flush=True)
        line("OVERALL exact (+ctx)", res["overall"]["exact"]); line("OVERALL family (+ctx)", res["overall"]["family"])
        line("OVERALL exact (isolated)", res["overall"]["exact_isolated"]); line("OVERALL family (isolated)", res["overall"]["family_isolated"])
        print("  kana by face:", flush=True)
        for ps, v in k["by_face"].items():
            print(f"    {ps:20s} boxes={v['boxes']:3d} exact_ctx T1 {v['exact_ctx']['top1']*100:5.1f} fam_ctx T1 {v['family_ctx']['top1']*100:5.1f} pred {v['pred_top1']} modes {v['modes']}", flush=True)

    with (out_dir / f"predictions_stack_context_{args.tag}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    (out_dir / f"metrics_stack_context_{args.tag}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", out_dir, args.tag, flush=True)


if __name__ == "__main__":
    main()
