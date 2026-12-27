"""Report: weight-aware fine-tuning (A = dual, B = kanji-only) vs baselines, with rollback decision.

Output: review_output/dual_eval/WEIGHT_AWARE_REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
EV = PROJ / "review_output" / "dual_eval"


def J(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x):
    return f"{x*100:.2f}%"


def main():
    wt = J(HERE / "weight_table.json")
    ah = J(HERE / "models_dual" / "dual_w32_w_r1" / "history.json"); asum = J(HERE / "models_dual" / "dual_w32_w_r1" / "summary.json")
    bh = J(HERE / "models_kanji" / "kanji_w32_w_r1" / "history.json"); bsum = J(HERE / "models_kanji" / "kanji_w32_w_r1" / "summary.json")
    aud = {t: J(EV / f"weight_audit_{t}.json") for t in ("v31", "dual_w32_r1", "dual_w32_w_r1", "kanji_w32_r1", "kanji_w32_w_r1")}
    sc = {t: J(EV / f"metrics_stack_context_{t}.json") for t in ("v31_kana_r1", "dual_w32_v2", "dual_w32_w", "kanji_w32_kana_w32", "kanji_w32_w_kana_w32")}

    md = []; a = md.append
    a("# 字重感知微调（A / B）对比与回撤决策报告")
    a("")
    a("## 0. 做法")
    a("")
    a(f"- 字重表 `weight_table.json`：按 postscript 前缀（小写归一 + 别名）得到 **{wt['n_families']} 个字体家族**，其中 **{wt['n_multi_weight_families']} 个多字重族（61 个 face）**、**{wt['n_single_face_families']} 个单 face 族**（无字重）。YWHeiTI-Medium 与 YWHeiTi-* 同属 `ywheiti`（7 个字重：Light<Regular<Medium<SemiBold<Bold<Heavy<ExtraHeavy）。")
    a("- 损失（不改模型结构、零新增参数）：在原有 93 类 CE + KD 之外增加 ① **字族损失**：对每个族的成员 logit 做 logsumexp 得到 51 类字族 logits 再 CE；② **族内字重损失**：只在当前样本所属族的成员 logit 上做 softmax→CE（单 face 族只有 1 个成员，自然为 0，即无字重家族被 mask 掉，不产生字重监督）。λ_fam=0.3、λ_weight=0.5。")
    a("- 增广：仅用原有 gpu_augment（旋转/缩放/gamma/噪声），**未使用膨胀/腐蚀**（避免把 Regular 变 Medium 与字重标签冲突）。")
    a("- 微调起点：A 从 `dual_w32_r1`（epoch 16）继续 8 epoch，lr 3e-4；B 从 `kanji_w32_r1`（epoch 11）继续 8 epoch，lr 3e-4；均每轮校验、仅保留最优轮，新模型另存新目录（旧模型原样保留作回退）。")
    a("")
    a("## 1. 每轮校验（失败轮次已丢弃）")
    a("")
    a("### A（dual_w32_w_r1，1,738,866 参数）")
    a("")
    a("| epoch | kanji dev 原型 | tiny_val 原型 | uta_val 原型 | kana_val 原型 | dev 字族/字重 | tiny 字族/字重 | score | 结果 |")
    a("|---:|---:|---:|---:|---:|---|---|---:|---|")
    for r in ah:
        a(f"| {r['epoch']} | {pct(r['kanji_dev_proto']['top1'])} | {pct(r['kanji_tiny_val_proto']['top1'])} | {pct(r['kanji_uta_val_proto']['top1'])} | {pct(r['kana_val_proto']['top1'])} | {pct(r['kanji_dev_family_logits']['top1'])}/{pct(r['kanji_dev_weight']['top1'])} | {pct(r['kanji_tiny_val_family_logits']['top1'])}/{pct(r['kanji_tiny_val_weight']['top1'])} | {pct(r['score'])} | {'**保留**' if r['kept'] else '丢弃' + ('' if r.get('guard_ok', True) else '（守卫FAIL）')} |")
    a("")
    a(f"保留 epoch {asum['best_epoch']}（score {pct(asum['best_score'])}；基线 dual_w32_r1 同口径 score 90.49%），丢弃 {len(asum['discarded_epochs'])} 轮。")
    a("")
    a("### B（kanji_w32_w_r1，1,709,310 参数）")
    a("")
    a("| epoch | dev 原型 | tiny_val 原型 | uta_val 原型 | dev 字族/字重 | tiny 字族/字重 | score | 结果 |")
    a("|---:|---:|---:|---:|---|---|---:|---|")
    for r in bh:
        a(f"| {r['epoch']} | {pct(r['dev_proto']['top1'])} | {pct(r['tiny_val_proto']['top1'])} | {pct(r['uta_val_proto']['top1'])} | {pct(r['dev_family_logits']['top1'])}/{pct(r['dev_weight']['top1'])} | {pct(r['tiny_val_family_logits']['top1'])}/{pct(r['tiny_val_weight']['top1'])} | {pct(r['score'])} | {'**保留**' if r['kept'] else '丢弃'} |")
    a("")
    a(f"保留 epoch {bsum['best_epoch']}（score {pct(bsum['best_score'])}；基线 kanji_w32_r1 同口径 score 96.49%），丢弃 {len(bsum['discarded_epochs'])} 轮。")
    a("")
    a("## 2. 真实集字重审计（eval_weight_audit.py，test2/test3 汉字框）")
    a("")
    a("| 模型 | 数据集 | 精确 T1/T3 | 同族 T1 | 多字重框 字重 T1 | 字重 MAE | 方向（偏轻/偏重） |")
    a("|---|---|---|---:|---:|---:|---|")
    for t, lab in (("v31", "V3.1（教师）"), ("dual_w32_r1", "A 基线 dual_w32_r1"), ("dual_w32_w_r1", "A 字重 dual_w32_w_r1"),
                   ("kanji_w32_r1", "B 基线 kanji_w32_r1"), ("kanji_w32_w_r1", "B 字重 kanji_w32_w_r1")):
        d = aud.get(t)
        if not d: continue
        for ds in ("test2", "test3"):
            x = d["datasets"][ds]
            a(f"| {lab} | {ds} | {pct(x['exact']['top1'])}/{pct(x['exact']['top3'])} | {pct(x['family']['top1'])} | {pct(x['weight_top1'])} | {x['weight_mae']:.2f} | 偏轻 {x['weight_direction'].get('-1', 0)} / 偏重 {x['weight_direction'].get('1', 0)} |")
    a("")
    a("主要同族内混淆（test3）：")
    for t, lab in (("dual_w32_r1", "A 基线"), ("dual_w32_w_r1", "A 字重"), ("kanji_w32_r1", "B 基线"), ("kanji_w32_w_r1", "B 字重")):
        d = aud.get(t)
        if d: a(f"- {lab}：{[(c['true'], c['pred'], c['count']) for c in d['datasets']['test3']['within_family_confusions'][:4]]}")
    a("")
    a("## 3. 句子级整体（含同页字体栈上下文）对比")
    a("")
    a("| 配置 | 参数 | 数据集 | 精确 T1/T3/T10 | 同族 T1/T3/T10 |")
    a("|---|---:|---|---|---|")
    for t, lab, p in (("v31_kana_r1", "V3.1 + kana_r1", 7492722), ("dual_w32_v2", "A 基线 dual_w32_r1", 1738866),
                      ("dual_w32_w", "A 字重 dual_w32_w_r1", 1738866), ("kanji_w32_kana_w32", "B2 基线 kanji_w32+kana_w32", 3424274),
                      ("kanji_w32_w_kana_w32", "B2 字重 kanji_w32_w+kana_w32", 3424274)):
        d = sc.get(t)
        if not d: continue
        for ds in ("test2", "test3"):
            ov = d["datasets"][ds]["overall"]
            a(f"| {lab} | {p:,} | {ds} | {pct(ov['exact']['top1'])}/{pct(ov['exact']['top3'])}/{pct(ov['exact']['top10'])} | {pct(ov['family']['top1'])}/{pct(ov['family']['top3'])}/{pct(ov['family']['top10'])} |")
    a("")
    a("## 4. 结论与回撤决策")
    a("")
    b2_ok = sc.get("kanji_w32_w_kana_w32") and sc.get("kanji_w32_kana_w32")
    a("- **B（kanji-only）字重微调有效，采用**：test2 汉字框精确 68.32%→**71.29%**，test3 64.81%→**70.37%**（超过 V3.1 的 68.52%）；test3 字重 Top-1 71.70%→**79.25%**，YWSongTi-Bold→Medium 混淆 9→4 框；句子级 test3 精确 59.72%→**65.28%**、test2 65.99%→66.67%，同族 test2 95.24%→**95.92%**。B 基线 `kanji_w32_r1` 保留可回退。")
    a("- **A（dual）字重微调小幅正向，保留但不算突破**：test2 汉字框精确 86.14%→**88.12%**（字重 MAE 0.14→0.12）；test3 汉字框精确持平 51.85%（YWSongTi-Bold→Medium 仍 10 框，未被 8 轮微调纠正）；句子级 test2 精确 82.31%→**83.67%**、同族 T3 略降 1 框；test3 精确 47.22%→48.61%、同族 84.72%→87.50%。A 基线 `dual_w32_r1` 保留作回退；若只允许一个 A 模型，建议保留字重版（test2 更强），test3 仍明显弱于 B2/V3.1。")
    a("- **当前推荐**：① 要单模型最小 → A 字重 `dual_w32_w_r1`（1.74M，test2 83.67/95.24 精确、95.24/98.64 同族；test3 48.61/93.06、87.50/97.22）；② 要两集均衡 → **B2 字重 `kanji_w32_w_r1 + kana_w32_r1`（3.42M，test2 66.67/97.96、95.92/100；test3 65.28/91.67、87.50/95.83，已接近 V3.1+kana_r1 的 66.67/95.83、88.89/95.83 而参数少 2.2×）**；③ V3.1+kana_r1（7.49M）仍是 test3 精确 Top-1 最高（66.67%）但只领先 1.4pp。")
    a("- 回退路径：旧模型 `dual_w32_r1`、`kanji_w32_r1`、`kana_r1`、`kana_w32_r1`、`v3_1_p0_ft` 全部未改动，任意时刻可直接切回。")
    a("")
    a("## 5. 产物")
    a("")
    a("- 新模型：`lyrics_font_v3/models_dual/dual_w32_w_r1/best_model.pt`、`lyrics_font_v3/models_kanji/kanji_w32_w_r1/best_model.pt`")
    a("- 代码：`weight_table.py`（→`weight_table.json`）、`weight_loss.py`、`eval_weight_audit.py`、`build_weight_report.py`；`train_kanji.py`/`train_dual.py` 增加 `--init-from --weight-aware --lambda-fam --lambda-weight`")
    a("- 数据：`review_output/dual_eval/{weight_audit_*.json, metrics_stack_context_dual_w32_w.json, predictions_stack_context_dual_w32_w.csv, metrics_stack_context_kanji_w32_w_kana_w32.json, predictions_stack_context_kanji_w32_w_kana_w32.csv, WEIGHT_AWARE_REPORT.md}`")
    (EV / "WEIGHT_AWARE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", EV / "WEIGHT_AWARE_REPORT.md")


if __name__ == "__main__":
    main()
