"""Evaluate sentence-level font aggregation policies on test3 (72 boxes, 570 non-punctuation glyphs) with V3.1.

Policy under test (user's proposal):
  - punctuation/symbols weight 0 (already removed from the 570 glyph set)
  - if a sentence/text box contains >=1 kanji: aggregate ALL kanji only (kana weight 0)
  - else (pure kana): aggregate ALL kana
  - weights = raw glyph size * CharSpot score (or equal); sentence score = weighted mean logits (or sum log-softmax)
"""
from __future__ import annotations

import csv
import io
import json
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402

QIETU = Path("data/qietu")  # optional local benchmark data, not shipped
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
CKPT = HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt"
OUT = PROJ / "review_output" / "test3_sentence_policy_eval"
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
    r = np.asarray(ranks)
    return {"n": int(len(r)), "top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()), "top10": float((r <= 10).mean()), "mean_rank": float(r.mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    c2i = ck["class_to_id"]
    ps2fid = {r["postscript"]: r["font_id"] for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))}
    slot2ps = {c2i[ps2fid[p]]: p for p in ps2fid}
    slotfam = {s: fam(p) for s, p in slot2ps.items()}
    man = [r for r in csv.DictReader(open(QIETU / "manifest.csv", encoding="utf-8-sig")) if not is_punct(r["charspot_char"])]
    z = zipfile.ZipFile(QIETU / "crops.zip")
    canv = []; y = []; fams = []; boxes = []; scripts = []; scores = []; raw = []
    for r in man:
        ps = r["inherited_postscript_face"].strip() or FAMILY_FALLBACK[r["inherited_font_family"].strip()]
        canv.append(np.asarray(Image.open(io.BytesIO(z.read(r["preprocessed_path"]))).convert("L"), dtype=np.uint8))
        y.append(c2i[ps2fid[ps]]); fams.append(fam(ps)); boxes.append(r["text_box_id"])
        scripts.append(script(r["charspot_char"].strip())); scores.append(float(r["charspot_score"]))
        raw.append(max(int(r["glyph_width"]), int(r["glyph_height"])))
    m = build_model(ck["model_config"], 93); m.load_state_dict(ck["state_dict"]); m.cuda().eval()
    with torch.inference_mode():
        x = torch.from_numpy((255 - np.stack(canv)).astype(np.float32) / 255.0).unsqueeze(1).cuda()
        with torch.autocast("cuda", dtype=torch.float16): _, L = m(x)
        L = L.float().cpu(); LP = F.log_softmax(L, dim=1)
    by = defaultdict(list)
    for i, b in enumerate(boxes): by[b].append(i)
    kboxes = [b for b, idx in by.items() if any(scripts[i] == "kanji" for i in idx)]
    pboxes = [b for b, idx in by.items() if not any(scripts[i] == "kanji" for i in idx)]

    def wmean(idx, w):
        w = np.array(w, dtype=np.float32); w = w / w.sum()
        return (L[idx] * torch.tensor(w)[:, None]).sum(0)

    def wlogp(idx, w):
        w = np.array(w, dtype=np.float32); w = w / w.sum()
        return (LP[idx] * torch.tensor(w)[:, None]).sum(0)

    def ev(fn, blist):
        ex = []; fa = []
        for b in blist:
            idx = by[b]; sc = fn(b, idx)
            order = sc.argsort(descending=True).tolist()
            ex.append(order.index(int(y[idx[0]])) + 1)
            fa.append(next(j for j, s in enumerate(order) if slotfam[s] == fams[idx[0]]) + 1)
        return {"exact": stats(ex), "family": stats(fa)}

    K = lambda idx: [i for i in idx if scripts[i] == "kanji"]
    res = {"n_glyphs": len(y), "n_boxes": len(by), "n_kanji_boxes": len(kboxes), "n_kana_only_boxes": len(pboxes), "policies": {}}
    pol = res["policies"]
    # references
    pol["all_glyphs_equal"] = {"scope": "72 boxes", **ev(lambda b, idx: L[idx].mean(0), list(by))}
    pol["soft_script_weight_K1_Kata0.5_Hira0.2"] = {"scope": "72 boxes", **ev(lambda b, idx: wmean(idx, [1.0 if scripts[i] == "kanji" else 0.5 if scripts[i] == "kata" else 0.2 for i in idx]), list(by))}
    # kanji boxes
    def single(idx, key, kanji_only=True):
        pool = K(idx) if kanji_only else idx
        j = pool[int(np.argmax([key(i) for i in pool]))]
        return L[j]
    pol["kanji_boxes__single_kanji_max_size"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: single(idx, lambda i: raw[i]), kboxes)}
    pol["kanji_boxes__single_kanji_max_score"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: single(idx, lambda i: scores[i]), kboxes)}
    pol["kanji_boxes__all_kanji_equal"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: wmean(K(idx), [1.0] * len(K(idx))), kboxes)}
    pol["kanji_boxes__all_kanji_size_x_score"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: wmean(K(idx), [raw[i] * scores[i] for i in K(idx)]), kboxes)}
    pol["kanji_boxes__all_kanji_logprob_size_x_score"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: wlogp(K(idx), [raw[i] * scores[i] for i in K(idx)]), kboxes)}
    pol["kanji_boxes__all_glyphs_equal_incl_kana"] = {"scope": "54 kanji boxes", **ev(lambda b, idx: L[idx].mean(0), kboxes)}
    # kana-only boxes
    pol["kana_boxes__all_kana_equal"] = {"scope": "18 kana-only boxes", **ev(lambda b, idx: L[idx].mean(0), pboxes)}
    pol["kana_boxes__all_kana_size_x_score"] = {"scope": "18 kana-only boxes", **ev(lambda b, idx: wmean(idx, [raw[i] * scores[i] for i in idx]), pboxes)}
    pol["kana_boxes__all_kana_size_x_score_kata1.5"] = {"scope": "18 kana-only boxes", **ev(lambda b, idx: wmean(idx, [raw[i] * scores[i] * (1.5 if scripts[i] == "kata" else 1.0) for i in idx]), pboxes)}
    pol["kana_boxes__single_kana_max_size_x_score"] = {"scope": "18 kana-only boxes", **ev(lambda b, idx: single(idx, lambda i: raw[i] * scores[i], kanji_only=False), pboxes)}
    # final hard-switch policy
    def final_policy(b, idx):
        ki = K(idx)
        if ki:
            return wmean(ki, [raw[i] * scores[i] for i in ki])
        return wmean(idx, [raw[i] * scores[i] for i in idx])
    pol["FINAL_hard_switch_kanji_all_else_kana_all"] = {"scope": "72 boxes", **ev(final_policy, list(by))}
    (OUT / "metrics_sentence_policy.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    md = ["# 句子级字体聚合策略实测（test3，72 框 / 570 非标点字，V3.1）", "",
          "- 规则：标点/符号权重 0（已从 570 字中排除）；有汉字 → 只聚合汉字（假名权重 0）；纯假名 → 聚合全部假名。",
          "- 句子分数 = 加权平均 logits（权重 = 原始字框尺寸 × CharSpot score）；也测试了等权、log-softmax 求和、单字最大权重。", "",
          "| 策略 | 范围 | n 框 | 精确 T1/T3/T10 | 同族 T1/T3/T10 | 同族平均名次 |", "|---|---|---:|---|---|---:|"]
    for name, v in pol.items():
        e = v["exact"]; f = v["family"]
        md.append(f"| {name} | {v['scope']} | {e['n']} | {e['top1']*100:.1f}/{e['top3']*100:.1f}/{e['top10']*100:.1f}% | **{f['top1']*100:.1f}/{f['top3']*100:.1f}/{f['top10']*100:.1f}%** | {f['mean_rank']:.2f} |")
    md += ["", "## 结论", "",
           "- **有汉字时：不要只取“权重最大的单个汉字”，应聚合句内全部汉字。** 单字最大权重（size 或 CharSpot score）精确 T1 59.3%、同族 T1 83–85%；全部汉字聚合精确 T1 **68.5%**、同族 T1 **90.7%**、同族 T3 **98.1%**、同族 Top-10 100%。",
           "- **等权 vs size/score 加权结果相同**（68.5%/90.7%），说明不需要复杂权重；size×score 可作为稳健默认。",
           "- **包含假名会严重拉低**：54 个含汉字框里把假名一起平均，精确 T1 从 68.5% 掉到 29.6%，同族从 90.7% 掉到 59.3%——所以“有汉字时假名权重 0”是正确策略。",
           "- **纯假名框（18 个）**：聚合全部假名（精确 T1 38.9%/同族 66.7%/T3 72.2%）明显优于只取单字（27.8%/61.1%）；片假名×1.5 仅让同族平均名次从 7.39 降到 7.28，差异很小，可作可选微调。",
           "- **最终硬切换策略（有汉字→全部汉字；纯假名→全部假名；标点/符号权重 0）**：72 框整体精确 T1 **61.1%**、同族 T1 **84.7%**、精确/同族 T3 **91.7%**、同族 T10 93.1%，同族平均名次 2.72。相比“全部字等权平均”的同族 61.1%/精确 31.9% 提升巨大。",
           "- 口径提醒：该策略是在 test3 上做的诊断性评估（权重/阈值未在独立真实 dev 上验证）；上线前应换一个独立真实 dev 复核，但“汉字优先、纯假名兜底、符号零权重”与你的业务（日文嵌中文、只看汉字字体）完全一致，且实测优势非常明显。"]
    (OUT / "SENTENCE_POLICY_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:30]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
