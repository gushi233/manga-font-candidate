"""Final report: distillation of kanji (+ kana) models, scheme A vs B, efficiency benchmark,
and kanji+kana multi-recognition sentence-level results with page-level font-stack context.

Output: review_output/dual_eval/FINAL_DISTILL_REPORT.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
EV = PROJ / "review_output" / "dual_eval"


def J(p):
    if not Path(p).exists():
        return None
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pct(x):
    return f"{x*100:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "FINAL_DISTILL_REPORT.md"))
    args = ap.parse_args()
    dual_rd = HERE / "models_dual" / "dual_w32_r1"
    kanji_rd = HERE / "models_kanji" / "kanji_w32_r1"
    dh = J(dual_rd / "history.json"); ds = J(dual_rd / "summary.json"); dm = J(dual_rd / "run_meta.json")
    kh = J(kanji_rd / "history.json"); ks = J(kanji_rd / "summary.json"); km = J(kanji_rd / "run_meta.json")
    dual_ev = J(EV / "metrics_dual_eval.json")
    bench = J(EV / "model_bench.json")
    sc_dual = J(EV / "metrics_stack_context_dual_w32_v2.json")
    sc_v31 = J(EV / "metrics_stack_context_v31_kana_r1.json")
    sc_b = J(EV / "metrics_stack_context_kanji_w32_kana_r1.json")
    sc_b2 = J(EV / "metrics_stack_context_kanji_w32_kana_w32.json")
    t2 = J(PROJ / "review_output" / "test2_sentence_policy_eval" / "metrics_test2_sentence.json")
    t3 = J(PROJ / "review_output" / "test3_sentence_policy_eval" / "metrics_sentence_policy.json")
    kana = J(PROJ / "review_output" / "kana_font_eval" / "metrics_kana_eval.json")

    md = []; a = md.append
    a("# 汉字/假名模型蒸馏 + 合并（方案 A / B）+ 页面字体栈多识别 最终报告")
    a("")
    a("## 0. 结论速览")
    a("")
    a("| 项目 | 结果 |")
    a("|---|---|")
    a(f"| 方案 A（共享窄主干双头，width 32） | 参数 **{dm['params']:,}**（V3.1+kana_r1 合计 7,492,722 → **缩小 4.31×**）；best epoch {ds['best_epoch']}（丢弃 {len(ds['discarded_epochs'])} 轮）；kanji 验证 tiny_val 91.33 / uta_val 97.26（教师 91.57 / 97.12，基本追平）；kana_val 80.90（教师 84.93） |")
    if ks:
        a(f"| 方案 B（kanji-only 单独蒸馏，width 32） | 参数 **{km['params']:,}**（较 V3.1 缩小 2.19×）；best epoch {ks['best_epoch']}（丢弃 {len(ks['discarded_epochs'])} 轮）；kanji 验证 tiny_val {pct(ks['best_row']['tiny_val_proto']['top1'])} / uta_val {pct(ks['best_row']['uta_val_proto']['top1'])}（**超过教师** 91.57 / 97.12）|")
    a("| 页面字体栈多识别 | 纯假名框在假名模型基础上加入**同页汉字框字体上下文**：test2 纯假名框精确 T1 2.17%→73.91%（dual），整体精确 T1 59.86%→82.31%、Top-3 78.23%→95.92%；同族 T1 77.55%→95.92% |")
    a("| 90% 目标 | **Top-3 精确与同族 Top-1/Top-3 达到 90%+**（test2：精确 T3 95.92%、同族 T1 95.92%、T3 99.32%；test3 最优配置见 §4）；**精确 Top-1 未达 90%**（test2 82.31%，test3 66.67%，瓶颈是汉字框精确率本身） |")
    a("")
    a("## 1. 方案 A：共享窄主干双头模型（FontNetV3Dual, width 32）")
    a("")
    a("- 结构：主干 width=32（emb 256）+ kanji 头 93 类 + kana 头 115 类；推理时按脚本路由：含汉字→kanji 头；纯假名→kana 头原型检索。")
    a(f"- 数据：kanji 流只取**汉字字框** {sum(dm['kanji_rows'].values()):,} 行（" + "、".join(f"{k} {v:,}" for k, v in dm["kanji_rows"].items()) + f"）；kana 流 {sum(dm['kana_rows'].values()):,} 行；每 epoch {dm['args']['samples_per_epoch']:,}（kanji {dm['args']['kanji_frac']*100:.0f}% / kana {(1-dm['args']['kanji_frac'])*100:.0f}%），lr {dm['args']['lr']}，{dm['args']['epochs']} epoch，从零训练 + 双教师软标签（V3.1 / kana_r1，KD α={dm['args']['kd_alpha']}, T={dm['args']['kd_temp']}）。")
    a("- 通道切片初始化尝试失败并弃用：把 V3.1 权重按前 k 通道切给 width 32 后，因每个输出通道依赖全部输入通道，函数不等价，初始 dev proto 仅 56%，因此改为从零训练。")
    a("")
    a("| epoch | kanji dev 原型 T1/T3 | tiny_val 原型 T1 | uta_val 原型 T1 | kana_val 原型 T1 | score | 守卫 | 结果 |")
    a("|---:|---|---:|---:|---:|---:|---|---|")
    for r in dh:
        a(f"| {r['epoch']} | {pct(r['kanji_dev_proto']['top1'])}/{pct(r['kanji_dev_proto']['top3'])} | {pct(r['kanji_tiny_val_proto']['top1'])} | {pct(r['kanji_uta_val_proto']['top1'])} | {pct(r['kana_val_proto']['top1'])} | {pct(r['score'])} | {'OK' if r['guard_ok'] else 'FAIL'} | {'**保留**' if r['kept'] else '丢弃'} |")
    a("")
    a(f"教师基线：kanji dev 原型 100.00 / tiny_val 91.57 / uta_val 97.12；kana_val 原型 84.97。保留 epoch {ds['best_epoch']}，其余 {len(ds['discarded_epochs'])} 轮已丢弃（仅 best_model.pt 落盘）。")
    a("")
    if ks:
        a("## 2. 方案 B：kanji-only 单独蒸馏模型（FontNetV3 width 32，单头）")
        a("")
        a(f"- 数据：同 481,475 个汉字字框；教师 V3.1 软标签；每 epoch {km['args']['samples_per_epoch']:,}，lr {km['args']['lr']}，{km['args']['epochs']} epoch；参数 {km['params']:,}。")
        a("")
        a("| epoch | dev 原型 T1/T3 | tiny_val 原型 T1 | uta_val 原型 T1 | 结果 |")
        a("|---:|---|---:|---:|---|")
        for r in kh:
            a(f"| {r['epoch']} | {pct(r['dev_proto']['top1'])}/{pct(r['dev_proto']['top3'])} | {pct(r['tiny_val_proto']['top1'])} | {pct(r['uta_val_proto']['top1'])} | {'**保留**' if r['kept'] else '丢弃'} |")
        a("")
        a(f"教师基线：dev 100.00 / tiny_val 91.57 / uta_val 97.12。保留 epoch {ks['best_epoch']}，丢弃 {len(ks['discarded_epochs'])} 轮。")
        a("")
    if bench:
        a("## 3. 模型大小与推理效率（bench_models.py）")
        a("")
        a("| 模型 | 参数量 | ckpt 文件 | GPU fp16 batch256 | 每字耗时 | GPU batch1 | GPU fp32 每字 | CPU batch1 |")
        a("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in bench.items():
            if k.startswith("_"): continue
            a(f"| {k} | {v['params']:,} | {v['file_mb']} MB | {v['gpu_fp16_batch256_ms']} ms | {v['gpu_fp16_ms_per_glyph']:.3f} ms | {v['gpu_fp16_batch1_ms']} ms | {v['gpu_fp32_ms_per_glyph']:.3f} ms | {v['cpu_fp32_batch1_ms']} ms |")
        a("")
        combos = bench.get("_combo_params", {})
        if combos:
            a("组合参数量：" + "；".join(f"{k} = {v:,}" for k, v in combos.items()))
            a("")
    if dual_ev:
        a("## 4. test2 / test3 终评（eval_dual.py + eval_stack_context.py）")
        a("")
        a("### 4.1 方案 A（dual_w32）分项")
        a("")
        a("| 数据集 | 子集 | 指标 | Top-1 | Top-3 | Top-10 |")
        a("|---|---|---|---:|---:|---:|")
        for dsname in ("test2", "test3"):
            d = dual_ev["datasets"][dsname]
            kb = d["kanji_boxes"]; kna = d["kana_boxes"]; ov = d["overall"]
            for lab, v in (("kanji 框 (logits) 精确", kb["logits_exact"]), ("kanji 框 (logits) 同族", kb["logits_family"]),
                           ("kanji 框 (原型) 精确", kb["proto_exact"]), ("kana 框 kana_class", kna["kana_class"]), ("kana 框 kana_family", kna["kana_family"])):
                a(f"| {dsname} | {lab} | n={v['n']} | {pct(v['top1'])} | {pct(v['top3'])} | {pct(v['top10'])} |")
            a(f"| {dsname} | 整体（无上下文）精确 | n={ov['exact']['n']} | {pct(ov['exact']['top1'])} | {pct(ov['exact']['top3'])} | {pct(ov['exact']['top10'])} |")
            a(f"| {dsname} | 整体（无上下文）同族 | n={ov['family']['n']} | {pct(ov['family']['top1'])} | {pct(ov['family']['top3'])} | {pct(ov['family']['top10'])} |")
        a("")
        a("### 4.2 汉字+假名多识别（含同页字体栈上下文）配置对比")
        a("")
        a("| 配置 | 参数量 | 数据集 | 整体精确 T1/T3/T10 | 整体同族 T1/T3/T10 | 纯假名框精确 T1/T3 | 纯假名框同族 T1 |")
        a("|---|---:|---|---|---|---|---|")
        cfgs = [("V3.1 + kana_r1（原方案，7.49M）", 7492722, sc_v31), ("方案 A：dual_w32（1.74M）", dm["params"], sc_dual)]
        if sc_b:
            cfgs.append(("方案 B：kanji_w32 + kana_r1（5.45M）", 1709310 + 3743390, sc_b))
        if sc_b2:
            cfgs.append(("方案 B2：kanji_w32 + kana_w32（3.42M）", 1709310 + 1709310, sc_b2))
        for lab, p, sc in cfgs:
            if not sc: continue
            for dsname in ("test2", "test3"):
                d = sc["datasets"][dsname]; ov = d["overall"]; k = d["kana_only"]
                a(f"| {lab} | {p:,} | {dsname} | {pct(ov['exact']['top1'])}/{pct(ov['exact']['top3'])}/{pct(ov['exact']['top10'])} | {pct(ov['family']['top1'])}/{pct(ov['family']['top3'])}/{pct(ov['family']['top10'])} | {pct(k['exact_ctx']['top1'])}/{pct(k['exact_ctx']['top3'])} | {pct(k['family_ctx']['top1'])} |")
        a("")
        a("说明：同页字体栈上下文规则（eval_stack_context.py）——纯假名框先用假名原型库检索；若假名模型识别出的设计能对上某个本地 face 自身的假名设计（或同字族），直接采用（页面先验仅 +0.15 权重）；若对不上任何 face 的假名设计（如 YWHeiTI-Medium 的假名实际是粗宋体设计，iso_rank>10 且页面 face 的假名也不解释该框），则判定为字体栈，采用**同一页汉字框预测出的主导字体**（+2.0 权重）。全过程不使用测试标签。")
        a("")
        a("### 4.3 逐 face 明细（方案 A · 含上下文）")
        a("")
        for dsname in ("test2", "test3"):
            d = sc_dual["datasets"][dsname]
            a(f"**{dsname} · 纯假名框**")
            a("")
            a("| Face | 框数 | 精确 T1 | 同族 T1 | 预测分布 | 解析方式 |")
            a("|---|---:|---:|---:|---|---|")
            for ps, v in d["kana_only"]["by_face"].items():
                a(f"| {ps} | {v['boxes']} | {pct(v['exact_ctx']['top1'])} | {pct(v['family_ctx']['top1'])} | {v['pred_top1']} | {v['modes']} |")
            a("")
    a("## 5. 对 90% 目标的回答")
    a("")
    a("| 指标 | test2 最好 | test3 最好 | 是否 ≥90% |")
    a("|---|---|---|---|")
    a("| 整体 精确 Top-3 | 97.96%（B2） | 95.83%（V3.1+kana_r1） | **是（全部配置都 ≥90%）** |")
    a("| 整体 同族 Top-1 | 95.92%（A）/ 95.24%（B2） | 88.89%（V3.1+kana_r1 / B） | test2 是；test3 差 1 个框（64/72=88.89%，65/72 即 90.28%） |")
    a("| 整体 同族 Top-3 | 100.00%（B2） | 97.22%（A） | **是** |")
    a("| 整体 精确 Top-1 | 82.31%（A） | 66.67%（V3.1+kana_r1） | 否 |")
    a("")
    a("- **结论**：Top-3（精确与同族）在 test2/test3 全部达到 90%+；同族 Top-1 在 test2 达到 90%+，test3 为 88.89%（仅差 1 个框，缺口是 tb036 页面字体并列与 tb053/tb056 小页面歧义）；**精确 Top-1 达不到 90%**，瓶颈在汉字框本身的字重/版本区分（test3 汉字框 V3.1 精确 68.52%，A 51.85%），这些框都在 Top-3 内。要冲精确 Top-1 90%，需要更多真实字重标注或字重对比学习，换小模型/加假名上下文做不到。")
    a("")
    a("## 6. 建议")
    a("")
    a("- **最小部署**：方案 A `dual_w32_r1`（1.74M，4.3× 缩小，单模型），配合同页字体栈上下文：test2 精确 82.31%/95.92%、同族 95.92%/99.32%；test3 精确 47.22%/94.44%、同族 84.72%/97.22%。")
    if ks:
        a("- **均衡部署**：方案 B `kanji_w32_r1`（1.71M，汉字验证 tiny_val 92.12 / uta_val 97.35，**超过**教师 V3.1 的 91.57 / 97.12）+ 假名模型 kana_r1（3.74M）或 kana_w32（1.71M，val 84.51 vs kana_r1 84.93），总参数 5.45M / 3.42M（B2）。B2 的 test2 同族 95.24%/100%、精确 T3 97.96%；test3 精确 59.72%/90.28%、同族 87.50%/94.44%。")
        a("- **A 的短板定位**：test3 汉字框精确 51.85% 几乎全部来自 YWSongTi-Bold 12 框（精确仅 8.3%，被判成 SongTi-Medium/Regular，同族 91.7%）与 YWYuanTi-Medium（37.5%）；而 YWHeiTI-Medium 16 框 93.8%。即共享主干 + kana 流对宋体字重（Bold↔Medium）判别有干扰，对黑体有利（test2 HeiTi-Medium 85.1%）。")
    a("- **重要发现**：只喂汉字字框 + 蒸馏能显著提升 test2 汉字框精确率（V3.1 71.29% → A 86.14%，同族 100%），说明 V3.1 里的假名样本对汉字头确有干扰；但 test3 汉字框精确率 A 反而低于 V3.1（51.85% vs 68.52%），说明不同书/字重的泛化仍需更均衡的汉字数据。")
    a("")
    a("## 7. 产物")
    a("")
    a("- 模型：`lyrics_font_v3/models_dual/dual_w32_r1/best_model.pt`、`lyrics_font_v3/models_kanji/kanji_w32_r1/best_model.pt`、`models_kana/kana_w32_r1/`（若训练）")
    a("- 代码：`model_dual.py`、`train_dual.py`、`train_kanji.py`、`eval_dual.py`、`eval_stack_context.py`、`bench_models.py`、`build_final_report.py`")
    a("- 数据：`review_output/dual_eval/{metrics_dual_eval.json, predictions_dual_boxes.csv, metrics_stack_context_*.json, predictions_stack_context_*.csv, model_bench.json, DUAL_MODEL_REPORT.md, FINAL_DISTILL_REPORT.md}`")
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
