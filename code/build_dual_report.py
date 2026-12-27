"""Generate DUAL_MODEL_REPORT.md (scheme A: compact shared-backbone dual-head model, distilled)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pct(x):
    return f"{x*100:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="dual_w32_r1")
    ap.add_argument("--eval-dir", default=str(PROJ / "review_output" / "dual_eval"))
    args = ap.parse_args()
    rd = HERE / "models_dual" / args.run_name
    hist = J(rd / "history.json"); summ = J(rd / "summary.json"); meta = J(rd / "run_meta.json")
    me = J(Path(args.eval_dir) / "metrics_dual_eval.json")
    t2 = J(PROJ / "review_output" / "test2_sentence_policy_eval" / "metrics_test2_sentence.json")
    t3 = J(PROJ / "review_output" / "test3_sentence_policy_eval" / "metrics_sentence_policy.json")
    kana = J(PROJ / "review_output" / "kana_font_eval" / "metrics_kana_eval.json")
    base = meta["teacher_baselines"]
    params = meta["params"]
    p_v31 = 3_749_332; p_kana = 3_743_390

    md = []; a = md.append
    a("# 方案 A：共享窄主干双头模型（width 32）蒸馏与合并报告")
    a("")
    a(f"- 运行：`{args.run_name}`，模型：`FontNetV3Dual`（共享主干 width={meta['model_config']['width']}，emb=256，kanji 头 93 类 + kana 头 115 类）")
    a(f"- 参数量：**{params:,}**（主干 {params - 23902 - 29556:,} + kanji 头 23,902 + kana 头 29,556） vs 原方案 V3.1 {p_v31:,} + kana_r1 {p_kana:,} = {p_v31 + p_kana:,} → **缩小 {(p_v31 + p_kana) / params:.2f}×**")
    a(f"- 教师：V3.1（kanji 软标签）+ kana_r1（kana 软标签），KD α={meta['args']['kd_alpha']}，T={meta['args']['kd_temp']}；学生从零训练（曾试过把 V3.1 通道切片初始化，但去掉通道后输出不等价、初始 dev proto 仅 56%，弃用）")
    a(f"- 数据：kanji 流仅汉字字框 {sum(meta['kanji_rows'].values()):,} 行（" + "、".join(f"{k} {v:,}" for k, v in meta["kanji_rows"].items()) + f"）；kana 流 {sum(meta['kana_rows'].values()):,} 行（" + "、".join(f"{k} {v:,}" for k, v in meta["kana_rows"].items()) + "）；每 epoch 采样 " + f"{meta['args']['samples_per_epoch']:,}（kanji {meta['args']['kanji_frac']*100:.0f}% / kana {(1-meta['args']['kanji_frac'])*100:.0f}%），lr {meta['args']['lr']}，{meta['args']['epochs']} epoch")
    a("- 每轮校验：kanji（dev / tiny_val / uta_val_clean 的汉字子集，logits 与原型 Top-1/3/10）+ kana（kana_val 原型/ logits）；选择分数 = mean(kanji dev_proto T1, kana_val_proto T1)，并设双阈值守卫；**未通过的轮次不落盘（discarded）**，只保留最优轮 checkpoint。")
    a("")
    a("## 1. 教师基线（同一验证子集）")
    a("")
    a("| 指标 | Top-1 | Top-3 | Top-10 |")
    a("|---|---:|---:|---:|")
    names = [("kanji_dev_proto", "V3.1 · dev 汉字子集 原型"), ("kanji_dev_logits", "V3.1 · dev 汉字子集 logits"),
             ("kanji_tiny_val_proto", "V3.1 · tiny_val 汉字子集 原型"), ("kanji_tiny_val_logits", "V3.1 · tiny_val 汉字子集 logits"),
             ("kanji_uta_val_proto", "V3.1 · uta_val 汉字子集 原型"), ("kanji_uta_val_logits", "V3.1 · uta_val 汉字子集 logits"),
             ("kana_val_proto", "kana_r1 · kana_val 原型"), ("kana_val_logits", "kana_r1 · kana_val logits")]
    for k, lab in names:
        v = base[k]; a(f"| {lab} | {pct(v['top1'])} | {pct(v['top3'])} | {pct(v['top10'])} |")
    a("")
    a("## 2. 每轮校验记录（失败轮次已丢弃）")
    a("")
    a("| epoch | kanji dev 原型 T1/T3 | kanji dev logits T1 | tiny_val 原型 T1 | uta_val 原型 T1 | kana_val 原型 T1/T3 | kana_val logits T1 | score | 守卫 | 结果 |")
    a("|---:|---|---:|---:|---:|---|---:|---:|---|---|")
    for r in hist:
        kd = r["kanji_dev_proto"]; kv = r["kana_val_proto"]
        a(f"| {r['epoch']} | {pct(kd['top1'])}/{pct(kd['top3'])} | {pct(r['kanji_dev_logits']['top1'])} | {pct(r['kanji_tiny_val_proto']['top1'])} | {pct(r['kanji_uta_val_proto']['top1'])} | {pct(kv['top1'])}/{pct(kv['top3'])} | {pct(r['kana_val_logits']['top1'])} | {pct(r['score'])} | {'OK' if r['guard_ok'] else 'FAIL'} | {'**保留 (best)**' if r['kept'] else '丢弃'} |")
    a("")
    a(f"保留轮次：**epoch {summ['best_epoch']}**（score {pct(summ['best_score'])}）；丢弃 {len(summ['discarded_epochs'])} 轮：{summ['discarded_epochs']}。")
    a("")
    a("## 3. test2 / test3 终评（eval_dual.py）")
    a("")
    a("### 3.1 含汉字框（FINAL 策略：只用汉字字框，w=size×score）")
    a("")
    a("| 数据集 | 模型/口径 | 框数 | 精确 T1/T3/T10 | 同族 T1/T3/T10 |")
    a("|---|---|---:|---|---|")
    for ds, ref_k, ref_key in (("test2", t2["models"]["v31"]["sentence_policies"]["kanji_boxes_only_FINAL"], "ref"),
                               ("test3", t3["policies"]["kanji_boxes__all_kanji_size_x_score"], "ref")):
        d = me["datasets"][ds]["kanji_boxes"]
        if "n" in ref_k:
            a(f"| {ds} | V3.1 基线 | {ref_k['n']} | {pct(ref_k['exact']['top1'])}/{pct(ref_k['exact']['top3'])}/{pct(ref_k['exact']['top10'])} | {pct(ref_k['family']['top1'])}/{pct(ref_k['family']['top3'])}/{pct(ref_k['family']['top10'])} |")
        else:
            a(f"| {ds} | V3.1 基线 | {ref_k['exact']['n']} | {pct(ref_k['exact']['top1'])}/{pct(ref_k['exact']['top3'])}/{pct(ref_k['exact']['top10'])} | {pct(ref_k['family']['top1'])}/{pct(ref_k['family']['top3'])}/{pct(ref_k['family']['top10'])} |")
        for key, lab in (("logits_exact", "双头模型 · kanji logits 精确"), ("proto_exact", "双头模型 · kanji 原型精确")):
            ex = d[key]; fm = d["logits_family"] if key == "logits_exact" else d["proto_family"]
            a(f"| {ds} | {lab} | {d['n']} | {pct(ex['top1'])}/{pct(ex['top3'])}/{pct(ex['top10'])} | {pct(fm['top1'])}/{pct(fm['top3'])}/{pct(fm['top10'])} |")
    a("")
    a("### 3.2 纯假名框（kana 原型检索）")
    a("")
    a("| 数据集 | 模型 | 框数 | kana_class T1/T3 | kana_family T1 | face_stack T1 |")
    a("|---|---|---:|---|---:|---:|")
    for ds in ("test2", "test3"):
        d = me["datasets"][ds]["kana_boxes"]; kd = kana["datasets"][ds]
        a(f"| {ds} | kana_r1 基线 | {kd['n_kana_only_boxes']} | {pct(kd['kana_class']['top1'])}/{pct(kd['kana_class']['top3'])} | {pct(kd['kana_family']['top1'])} | {pct(kd['face_stack']['rank']['top1'])} |")
        a(f"| {ds} | 双头模型 | {d['n']} | {pct(d['kana_class']['top1'])}/{pct(d['kana_class']['top3'])} | {pct(d['kana_family']['top1'])} | {pct(d['face_stack']['top1'])} |")
    a("")
    a("### 3.3 句子级整体（全部文本框）")
    a("")
    a("| 数据集 | 模型 | 框数 | 精确 T1/T3/T10 | 同族 T1/T3/T10 |")
    a("|---|---|---:|---|---|")
    for ds in ("test2", "test3"):
        ov = me["datasets"][ds]["overall"]
        if ds == "test2":
            v = t2["models"]["v31"]["sentence_policies"]["FINAL_hard_switch"]
            n = 147
        else:
            v = t3["policies"]["FINAL_hard_switch_kanji_all_else_kana_all"]; n = 72
        a(f"| {ds} | V3.1 FINAL | {n} | {pct(v['exact']['top1'])}/{pct(v['exact']['top3'])}/{pct(v['exact']['top10'])} | {pct(v['family']['top1'])}/{pct(v['family']['top3'])}/{pct(v['family']['top10'])} |")
        a(f"| {ds} | 双头模型（kanji 头 + kana 头） | {ov['n']} | {pct(ov['exact']['top1'])}/{pct(ov['exact']['top3'])}/{pct(ov['exact']['top10'])} | {pct(ov['family']['top1'])}/{pct(ov['family']['top3'])}/{pct(ov['family']['top10'])} |")
    a("")
    a("### 3.4 分 face（汉字框 · 双头 logits）")
    a("")
    for ds in ("test2", "test3"):
        a(f"**{ds}**")
        a("")
        a("| Face | 框数 | 精确 T1/T3 | 同族 T1/T3 |")
        a("|---|---:|---|---|")
        for ps, v in me["datasets"][ds]["kanji_boxes"]["by_face"].items():
            a(f"| {ps} | {v['n']} | {pct(v['exact']['top1'])}/{pct(v['exact']['top3'])} | {pct(v['family']['top1'])}/{pct(v['family']['top3'])} |")
        a("")
    (Path(args.eval_dir) / "DUAL_MODEL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", Path(args.eval_dir) / "DUAL_MODEL_REPORT.md")


if __name__ == "__main__":
    main()
