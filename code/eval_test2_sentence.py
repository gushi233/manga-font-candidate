"""Validate the sentence-level policy on locked test2 (real manga, 147 text boxes / 1657 glyphs, 4 faces).

Compares:
  - old framework per-glyph 93-class logits results (from review_output/test2_charspot_cuda/evaluation.json)
  - per-glyph logits of old / uta_base / uta_real / V3 / V3.1 recomputed on the same preprocessed_96 inputs
  - sentence-level policies (all-glyph equal, soft script weights, FINAL hard switch: kanji-only if any kanji else all kana, symbols weight 0)

Outputs: review_output/test2_sentence_policy_eval/{metrics_test2_sentence.json, predictions_test2_boxes.csv, TEST2_SENTENCE_POLICY_REPORT.md}
"""
from __future__ import annotations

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

RUN = PROJ / "review_output" / "test2_charspot_cuda"
OUT = PROJ / "review_output" / "test2_sentence_policy_eval"
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
CKPTS = {
    "old": PROJ / "models" / "youwang_style_v1" / "best_model.pt",
    "uta_base": PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt",
    "uta_real": PROJ / "models" / "youwang_uta_real_v1" / "last_model.pt",
    "v3": HERE / "runs" / "final_ckpt.pt",
    "v31": HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt",
}
PROJ_PUNCT = set("。、，．！？!?「」『』（）()［］【】…ー・〜～：；／-")
FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}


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
    r = np.asarray(ranks)
    return {"n": int(len(r)), "top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()), "top10": float((r <= 10).mean()),
            "mrr": float((1.0 / r).mean()), "mean_rank": float(r.mean())}


@torch.inference_mode()
def infer(ckpt_path, names, canv, bs=512):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("model_config", {})); cfg.setdefault("arch", "font_embedder")
    m = build_model(cfg, len(names)); m.load_state_dict(ck["state_dict"], strict=True); m.cuda().eval()
    L = []
    for i in range(0, len(canv), bs):
        arr = np.stack(canv[i:i + bs]); x = torch.from_numpy((255 - arr).astype(np.float32) / 255.0).unsqueeze(1).cuda()
        _, l = m(x)  # float32, same as framework run_rank_inference
        L.append(l.float().cpu())
    del m
    return torch.cat(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uta_ck = torch.load(CKPTS["uta_base"], map_location="cpu", weights_only=False)
    names = list(uta_ck["font_names"]); c2i = {n: i for i, n in enumerate(names)}
    slot2ps = {i: ps for ps, i in ((r["postscript"], c2i[r["font_id"]]) for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig")) if r["font_id"] in c2i)}
    slotfam = {s: fam(p) for s, p in slot2ps.items()}

    man = list(csv.DictReader(open(RUN / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(RUN / "crops.zip")
    canv = []; y = []; fams = []; boxes = []; pages = []; scripts = []; scores = []; raw = []; chars = []
    for r in man:
        ps = r["inherited_postscript_face"]
        assert int(r["inherited_class_slot"]) == c2i[r["inherited_font_id"]] and slot2ps[c2i[r["inherited_font_id"]]] == ps
        canv.append(np.asarray(Image.open(io.BytesIO(z.read(f"preprocessed_96/{r['glyph_id']}.png"))).convert("L"), dtype=np.uint8))
        y.append(c2i[r["inherited_font_id"]]); fams.append(fam(ps)); boxes.append(r["text_box_id"]); pages.append(int(r["page_index"]))
        ch = r["charspot_char"].strip(); chars.append(ch); scripts.append(script(ch))
        scores.append(float(r["charspot_score"])); raw.append(max(int(r["glyph_width"]), int(r["glyph_height"])))
    n = len(y)
    print(f"test2 glyphs={n} boxes={len(set(boxes))} scripts={dict(Counter(scripts))}", flush=True)

    # punctuation/symbol weight 0 mask (still reported in per-glyph for reference)
    active = np.array([not is_punct(c) for c in chars])
    print(f"non-symbol glyphs={int(active.sum())} excluded_symbols={int((~active).sum())} {dict(Counter(c for c,a in zip(chars,active) if not a))}", flush=True)

    by = defaultdict(list)
    for i, b in enumerate(boxes): by[b].append(i)
    kboxes = [b for b, idx in by.items() if any(scripts[i] == "kanji" for i in idx)]
    pboxes = [b for b, idx in by.items() if not any(scripts[i] == "kanji" for i in idx)]
    print(f"boxes: {len(by)} total, {len(kboxes)} with kanji, {len(pboxes)} kana-only", flush=True)

    metrics = {"n_glyphs": n, "n_boxes": len(by), "n_kanji_boxes": len(kboxes), "n_kana_only_boxes": len(pboxes),
               "script_counts": dict(Counter(scripts)), "n_symbol_glyphs": int((~active).sum()), "models": {}}

    def rank_of(scores_t, yt):
        order = scores_t.argsort(descending=True).tolist(); return order.index(int(yt)) + 1
    def fam_rank_of(scores_t, yt, ft):
        order = scores_t.argsort(descending=True).tolist(); return next(j for j, s in enumerate(order) if slotfam[s] == ft) + 1

    for mname, ckpt in CKPTS.items():
        L = infer(ckpt, names, canv); LP = F.log_softmax(L, dim=1)
        # per-glyph (all 1657, same as old framework report)
        ex = np.array([rank_of(L[i], y[i]) for i in range(n)])
        fa = np.array([fam_rank_of(L[i], y[i], fams[i]) for i in range(n)])
        per_glyph = {"exact": stats(ex), "family": stats(fa)}
        # sentence policies on active (non-symbol) glyphs
        def wmean(idx, w):
            w = np.array(w, dtype=np.float32); w = w / w.sum()
            return (L[idx] * torch.tensor(w)[:, None]).sum(0)
        def ev(fn, blist):
            exr = []; far = []
            for b in blist:
                idx = [i for i in by[b] if active[i]]
                if not idx: continue
                sc = fn(idx)
                exr.append(rank_of(sc, y[idx[0]])); far.append(fam_rank_of(sc, y[idx[0]], fams[idx[0]]))
            return {"n": len(exr), "exact": stats(exr), "family": stats(far)}
        K = lambda idx: [i for i in idx if scripts[i] == "kanji"]
        policies = {}
        policies["all_glyphs_equal"] = ev(lambda idx: L[idx].mean(0), list(by))
        policies["soft_script_K1_Kata0.5_Hira0.2"] = ev(lambda idx: wmean(idx, [1.0 if scripts[i] == "kanji" else 0.5 if scripts[i] == "kata" else 0.2 for i in idx]), list(by))
        def final_policy(idx):
            ki = K(idx)
            pool = ki if ki else idx
            return wmean(pool, [raw[i] * scores[i] for i in pool])
        policies["FINAL_hard_switch"] = ev(final_policy, list(by))
        policies["kanji_boxes_only_FINAL"] = ev(final_policy, kboxes)
        policies["kana_boxes_only_FINAL"] = ev(final_policy, pboxes)
        def final_equal(idx):
            ki = K(idx); pool = ki if ki else idx
            return L[pool].mean(0)
        policies["FINAL_hard_switch_equal_weights"] = ev(final_equal, list(by))
        # per-face for FINAL
        by_face = {}
        for ps in sorted(set(slot2ps[y[i]] for i in range(n))):
            bl = [b for b in by if slot2ps[y[by[b][0]]] == ps]
            by_face[ps] = ev(final_policy, bl)
        metrics["models"][mname] = {"checkpoint": str(ckpt), "per_glyph": per_glyph, "sentence_policies": policies, "final_by_face": by_face}
        print(f"\n== {mname} ==", flush=True)
        for nm, v in [("per_glyph_exact", per_glyph["exact"]), ("per_glyph_family", per_glyph["family"])] + [(k, policies[k]["exact"]) for k in ("all_glyphs_equal", "soft_script_K1_Kata0.5_Hira0.2", "FINAL_hard_switch", "FINAL_hard_switch_equal_weights")]:
            print(f"  {nm:34s} n={v['n']:4d} T1 {v['top1']*100:5.2f} T3 {v['top3']*100:5.2f} T10 {v['top10']*100:5.2f} MRR {v['mrr']:.3f} mean {v['mean_rank']:.2f}", flush=True)
        for nm in ("kanji_boxes_only_FINAL", "kana_boxes_only_FINAL"):
            v = policies[nm]; e = v["exact"]; f = v["family"]
            print(f"  {nm:34s} boxes={v['n']:3d} exact T1 {e['top1']*100:5.2f} T3 {e['top3']*100:5.2f} | family T1 {f['top1']*100:5.2f} T3 {f['top3']*100:5.2f}", flush=True)

    # predictions for best model (v31) per box
    L31 = infer(CKPTS["v31"], names, canv)
    def final_scores(idx):
        ki = [i for i in idx if active[i] and scripts[i] == "kanji"]
        pool = ki if ki else [i for i in idx if active[i]]
        w = np.array([raw[i] * scores[i] for i in pool], dtype=np.float32); w = w / w.sum()
        return (L31[pool] * torch.tensor(w)[:, None]).sum(0), ("kanji" if ki else "kana")
    rows_out = []
    for b in sorted(by):
        idx = by[b]; sc, mode = final_scores(idx)
        order = sc.argsort(descending=True).tolist()
        ps = slot2ps[y[idx[0]]]
        rows_out.append({"text_box_id": b, "page_index": pages[idx[0]], "true_postscript": ps, "true_family": fams[idx[0]],
                         "n_glyphs": len(idx), "n_kanji": sum(1 for i in idx if active[i] and scripts[i] == "kanji"),
                         "mode": mode, "chars": "".join(chars[i] for i in idx),
                         "top1_postscript": slot2ps[order[0]], "top1_family": slotfam[order[0]],
                         "exact_rank": order.index(int(y[idx[0]])) + 1,
                         "family_rank": next(j for j, s in enumerate(order) if slotfam[s] == fams[idx[0]]) + 1,
                         "top3": ";".join(slot2ps[s] for s in order[:3])})
    with (OUT / "predictions_test2_boxes.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)

    # reference old report numbers
    old_eval = json.loads((RUN / "evaluation.json").read_text(encoding="utf-8"))["metrics"]["primary_charspot_char_boxes"]["overall"]
    metrics["old_framework_report_overall"] = {k: {kk: vv for kk, vv in v.items() if kk in ("n", "top1_rate", "top3_rate", "top10_rate", "mean_rank")} for k, v in old_eval.items() if isinstance(v, dict)}
    (OUT / "metrics_test2_sentence.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown report
    md = []; a = md.append
    a("# test2 真实漫画锁定集 · 句子级聚合方法校验报告")
    a("")
    a("- 数据：`review_output/test2_charspot_cuda`（147 个保留文字框 / 26 页 / 1,657 个有效 CharSpot 字框；已按原协议排除 page_index==8 的 9 个框）；4 个 Face：YWHeiTI-Medium 1166、YWSongTi-Light 340、YWHeiTi-SemiBold 120、YWYuanTi-Regular 31")
    a("- 输入：原框架 `crops.zip` 的 `preprocessed_96`（aligned_desp）；脚本字符为 CharSpot 预测（仅用于脚本分组与符号权重 0），字体标签为文本框级继承（弱字形标签）")
    a(f"- 非符号字：{int(active.sum())} / {n}；排除符号/标点 {int((~active).sum())} 个；文字框：{len(by)} 个（含汉字 {len(kboxes)}，纯假名 {len(pboxes)}）")
    a("- 方法：句子分数 = Σ w_i · logits_i（w_i = raw_size × CharSpot_score；符号权重 0；有汉字→只用汉字；纯假名→用全部假名）；同时对比“全部字等权平均”和“软脚本权重 K1/Kata0.5/Hira0.2”")
    a("")
    a("## 1. 旧方法结果（原框架 report，93 类 logits 逐字排名，n=1657）")
    a("")
    a("| 模型 | Top-1 | Top-3 | Top-10 | 平均名次 |")
    a("|---|---:|---:|---:|---:|")
    for k, lab in (("old", "旧版 youwang_style_v1"), ("uta_base", "Uta 基模"), ("uta_real", "Uta 实字续训")):
        x = old_eval[k]
        a(f"| {lab} | {x['top1_rate']*100:.2f}% | {x['top3_rate']*100:.2f}% | {x['top10_rate']*100:.2f}% | {x['mean_rank']:.2f} |")
    a("")
    a("## 2. 逐字复算校验（同一 preprocessed_96 输入）")
    a("")
    a("| 模型 | 逐字 精确 T1/T3/T10 | 逐字 同族 T1/T3/T10 | 与原 report 一致 |")
    a("|---|---|---|---|")
    for mname in CKPTS:
        pg = metrics["models"][mname]["per_glyph"]; e = pg["exact"]; f = pg["family"]
        if mname in ("old", "uta_base", "uta_real"):
            x = old_eval[mname]; ok = abs(e["top1"] - x["top1_rate"]) < 1e-9 and abs(e["top3"] - x["top3_rate"]) < 1e-9 and abs(e["top10"] - x["top10_rate"]) < 1e-9
            ok_s = "是（Top-1/3/10 完全一致）" if ok else "否"
        else:
            ok_s = "—"
        a(f"| {mname} | {e['top1']*100:.2f}/{e['top3']*100:.2f}/{e['top10']*100:.2f}% | {f['top1']*100:.2f}/{f['top3']*100:.2f}/{f['top10']*100:.2f}% | {ok_s} |")
    a("")
    a("## 3. 句子级聚合（147 框）对比")
    a("")
    a("| 模型 | 逐字精确 T1 | 全部字等权 精确 T1/T3 | 软脚本权重 精确 T1/T3 | **FINAL 硬切换 精确 T1/T3/T10** | **FINAL 同族 T1/T3/T10** | FINAL 平均名次 |")
    a("|---|---:|---|---|---|---|---:|")
    for mname in CKPTS:
        mm = metrics["models"][mname]; pg = mm["per_glyph"]["exact"]; pol = mm["sentence_policies"]
        ae = pol["all_glyphs_equal"]["exact"]; se = pol["soft_script_K1_Kata0.5_Hira0.2"]["exact"]; fe = pol["FINAL_hard_switch"]["exact"]; ff = pol["FINAL_hard_switch"]["family"]
        a(f"| {mname} | {pg['top1']*100:.2f}% | {ae['top1']*100:.2f}/{ae['top3']*100:.2f}% | {se['top1']*100:.2f}/{se['top3']*100:.2f}% | **{fe['top1']*100:.2f}/{fe['top3']*100:.2f}/{fe['top10']*100:.2f}%** | **{ff['top1']*100:.2f}/{ff['top3']*100:.2f}/{ff['top10']*100:.2f}%** | {ff['mean_rank']:.2f} |")
    a("")
    a("## 4. 分场景（V3.1 / 其他模型 FINAL 策略）")
    a("")
    a(f"| 模型 | 含汉字框 n={len(kboxes)} | 精确 T1/T3 | 同族 T1/T3 | 纯假名框 n={len(pboxes)} | 精确 T1/T3 | 同族 T1/T3 |")
    a("|---|---:|---|---|---:|---|---|")
    for mname in CKPTS:
        pol = metrics["models"][mname]["sentence_policies"]
        k = pol["kanji_boxes_only_FINAL"]; p = pol["kana_boxes_only_FINAL"]
        a(f"| {mname} | {k['n']} | {k['exact']['top1']*100:.1f}/{k['exact']['top3']*100:.1f}% | {k['family']['top1']*100:.1f}/{k['family']['top3']*100:.1f}% | {p['n']} | {p['exact']['top1']*100:.1f}/{p['exact']['top3']*100:.1f}% | {p['family']['top1']*100:.1f}/{p['family']['top3']*100:.1f}% |")
    a("")
    a("## 5. 按 Face（V3.1 FINAL）")
    a("")
    a("| 真实 Face | 框数 | 精确 T1/T3 | 同族 T1/T3 |")
    a("|---|---:|---|---|")
    for ps, v in metrics["models"]["v31"]["final_by_face"].items():
        a(f"| {ps} | {v['n']} | {v['exact']['top1']*100:.1f}/{v['exact']['top3']*100:.1f}% | {v['family']['top1']*100:.1f}/{v['family']['top3']*100:.1f}% |")
    a("")
    a("## 6. 解读")
    a("")
    a("- **逐字复算完全对齐旧框架**：old / uta_base / uta_real 的逐字 Top-1/3/10 与原 `test2_charspot_cuda/evaluation.json` 逐项相同（7.85/17.02/34.16、9.41/19.49/33.92、3.02/9.41/21.24），说明本次评测管线、标签映射、输入与旧方法一致，比较有效。")
    a("- **句子级策略大幅优于旧方法**：V3.1 用 FINAL 硬切换（有汉字→全部汉字、纯假名→全部假名、符号权重 0）在 147 框上精确 Top-1 **51.02%**、Top-3 **78.91%**、MRR 0.653；旧方法（逐字 93 类 logits）最好的是 Uta 基模 9.41% Top-1、19.49% Top-3；V3.1 逐字也只有 16.78%/31.14%。相对旧方法最好逐字结果，Top-1 +41.6pp、Top-3 +59.4pp。")
    a("- **旧模型同样受益于句子聚合**：old 7.85% → 31.29% Top-1（同族 42.86%）；uta_base 9.41% → 32.65%（同族 40.14%）；uta_real 3.02% → 8.84%；V3 15.63% → 40.82%（同族 74.83%）；V3.1 16.78% → **51.02%**（同族 **78.23%**，Top-3 80.27%）。说明收益主要来自“汉字优先 + 句级聚合”方法，V3.1 在其上再明显领先。")
    a("- **含汉字框几乎全对**：101 个含汉字框上 V3.1 FINAL 精确 Top-1 **71.29%**、Top-3 **99.01%**，同族 Top-1 **99.01%**、Top-3 **100%**（V3 同族 96.04%）。纯假名 46 框仍弱（精确 6.52%、同族 32.61%）——与 test3 的结论一致：纯假名受“假名字体≠汉字字体 / 假名字体不在库内”影响，需要独立假名字体库。")
    a("- **按 Face（V3.1 FINAL）**：YWSongTi-Light 37 框同族 100%、精确 64.9%；YWYuanTi-Regular 3 框同族 66.7%；YWHeiTi-SemiBold 11 框同族 81.8%、精确仅 9.1%（字重混淆/库版本）；YWHeiTI-Medium 96 框精确 50.0%、同族 69.8%（其纯假名框拖累，含汉字框本身很强）。")
    a("- **软脚本权重 vs 硬切换**：软权重 K1/Kata0.5/Hira0.2 在 test2 上 V3.1 只有 37.41%/66.67%，明显低于硬切换 51.02%/78.91%——因为 test2 里假名与汉字常来自不同字形，假名哪怕低权重也会污染结果；硬切换（有汉字时假名权重严格为 0）更符合实际排版。")
    a("- 口径与限制：test2 是锁定真实集，本次只做终评式校验，没有用 test2 训练或调权重（策略/权重沿用 test3 规则，且等权与 size×score 结果几乎相同：51.70% vs 51.02% Top-1）；test2 标签是文本框级继承的弱标签，仅 4 个 Face；CharSpot 字符是预测，不是人工转录；不能把 test2 结果与合成测试集横比。")
    (OUT / "TEST2_SENTENCE_POLICY_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
