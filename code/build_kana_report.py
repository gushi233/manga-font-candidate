"""Generate KANA_FONT_EVAL_REPORT.md from the kana pipeline artifacts."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
OUT = PROJ / "review_output" / "kana_font_eval"


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pct(x):
    return f"{x*100:.2f}%"


def main():
    lib = J(HERE / "kana_font_lib.json")
    kc = J(HERE / "kana_classes.json")
    r1s = J(HERE / "models_kana" / "kana_r1" / "summary.json")
    r1h = J(HERE / "models_kana" / "kana_r1" / "history.json")
    r2s = J(HERE / "models_kana" / "kana_r2" / "summary.json")
    hos = J(HERE / "models_kana" / "kana_holdout_r1" / "summary.json")
    me = J(OUT / "metrics_kana_eval.json")
    me2 = J(PROJ / "review_output" / "kana_font_eval_r2" / "metrics_kana_eval.json")
    ho = J(OUT / "holdout_metrics.json")
    sd = J(OUT / "stack_diag.json")
    t2 = J(PROJ / "review_output" / "test2_sentence_policy_eval" / "metrics_test2_sentence.json")["models"]["v31"]["sentence_policies"]
    t3 = J(PROJ / "review_output" / "test3_sentence_policy_eval" / "metrics_sentence_policy.json")["policies"]
    k2 = t2["kanji_boxes_only_FINAL"]; k3 = t3["kanji_boxes__all_kanji_size_x_score"]
    k2n = k2.get("n", k2["exact"]["n"]); k3n = k3.get("n", k3["exact"]["n"])
    d2 = me["datasets"]["test2"]; d3 = me["datasets"]["test3"]
    d2r = me2["datasets"]["test2"]; d3r = me2["datasets"]["test3"]

    md = []; a = md.append
    a("# 假名字体库 + 假名 embedder（特征分析 + 字体库检索）评估报告")
    a("")
    a("> 目标：为**纯假名文本框**单独建立「假名字体库 + 假名特征模型」。不改动 V3.1 汉字头；推理是**先提特征、再在字体库里做余弦检索**（开集，可随时加字体），不是闭集分类器输出字体名。")
    a("")
    a("## 0. 字体库构建（kana_font_lib.json）")
    a("")
    a(f"- 假名字体库共 **{lib['n_fonts']} 个字体**：本地 93 个攸望 face（全部含假名）+ 外部已安装字体 27 个（熱情*/FZCuYuan/FZY4K）。")
    a(f"- **被剔除的无假名字体 {len(lib['excluded_no_kana'])} 个**（cmap 无假名，或声明了假名但渲染为空白）：" + "、".join(x["postscript"] for x in lib["excluded_no_kana"]) + "。它们只留在汉字库。")
    a(f"- 字符集：平假名 {lib['kana_chars']['n_hira']} 个（U+3041–U+3096）+ 片假名 {lib['kana_chars']['n_kata']} 个（U+30A1–U+30FA）；`ー`(U+30FC)、`・`(U+30FB) 不入库（句子策略里权重为 0）。")
    dups = [c for c in kc["classes"] if len(c["members"]) > 1]
    a(f"- 分类单元 = **假名设计组**（同一套假名字形只算一个类）：共 {kc['n_classes']} 个类。共享假名设计的字重：" + "；".join(f"{c['postscript']}（{len(c['members'])} 个字重共享：{', '.join(c['members'])}）" for c in dups) + "。")
    a(f"- 近重复设计簇（原型余弦 ≥ {me['cluster_tau']}，用于把本地字体与其假名来源的熱情字体合并判定）：{me['n_clusters']} 簇，合并 {len(me['clusters'])} 组：" + "；".join("=".join(c) for c in me["clusters"]) + "。")
    a("")
    a("## 1. 假名模型训练（train_kana.py）")
    a("")
    a("- 结构：FontNetV3（~3.74M 参数，由 V3.1 汉字头初始化，仅替换分类头）；**余弦分类头（115 类）只作为训练代理**；推理时只用 embedding 与「干净渲染原型」做余弦检索。")
    a("- 训练数据（P0 风格降质，见 prepare_kana_cache.py）：kana_clean 20,500（每字体 × 每个可用假名 × 128px 干净渲染，用于建原型）；kana_tiny 102,500（12–38px 小字号渲染 + 旋转 ±2° + 高斯模糊 + JPEG + 噪声 + 对比度，每字 5 份）；kana_val 2,880（每字体 24 字 × 1 份降质渲染，仅用于选模型，不用真实测试集选型）。")
    a("- 训练配比 tiny:clean = 0.7:0.3，按类均衡采样；选择指标 = kana_val 原型检索 Top-1。")
    a("")
    a("| 运行 | 最佳 epoch | kana_val 原型 Top-1/3/10 | 本地 93 | 外部 27 | 说明 |")
    a("|---|---:|---|---:|---:|---|")
    for name, s, hist in (("kana_r1", r1s, r1h), ("kana_r2", r2s, None)):
        best = s["best_epoch"]; row = next((h for h in hist if h["epoch"] == best), None) if hist else None
        if row is None:
            row = s["last"]
        vp = row["val_proto"]
        a(f"| {name} | {best} | {pct(vp['top1'])}/{pct(vp['top3'])}/{pct(vp['top10'])} | {pct(row['val_proto_local93']['top1'])} | {pct(row['val_proto_external']['top1'])} | {'主模型（12 epoch, 69k/epoch）' if name == 'kana_r1' else '消融：加墨迹膨胀/腐蚀增广, 16 epoch, 80.5k/epoch（真实框未提升，不采用）'} |")
    a("")
    a("原型来源消融（kana_r1，exp_kana_protos.py）：干净原型 / 降质原型 / 两者混合 在 kana_val 上 Top-1 为 84.97% / 85.03% / 86.32%，在真实框上几乎无差异 → 原型来源不是瓶颈，瓶颈是真实漫画的字体栈。")
    a("")
    a("## 2. 真实纯假名框评测（eval_kana_boxes.py）")
    a("")
    a("口径：只取「非标点字中不含汉字」的文本框（test2：46 框 / 278 个假名字；test3：18 框 / 74 个假名字）。每个字 embedding → 与 115 个类原型余弦；框分数 = Σ wᵢ·simᵢ（wᵢ = 字框尺寸 × CharSpot 分数，与句子策略一致）。")
    a("")
    a("指标：")
    a("- **kana_class**：预测假名设计类 == 标注 face 自身 TTF 假名设计类（严格）；")
    a("- **kana_cluster**：近重复设计簇一致（合并本地↔熱情同设计）；")
    a("- **kana_family**：同字族（容忍字重差，如 SongTi-Light↔SongTi-Regular）；")
    a("- **face_stack**：把 93 个本地 face 按「框对 face 自身假名设计的相似度」排序，看真实 face 的名次；")
    a("- **baseline V3.1**：现有汉字头 93 类 logits 在同一批框上的 FINAL 句子策略结果（exact / family）。")
    a("")
    a("| 数据集 | 模型 | kana_class T1/T3/T10 | kana_cluster T1 | kana_family T1/T3 | face_stack T1 | 基线 V3.1 exact T1/T3 | 基线 V3.1 family T1/T3 |")
    a("|---|---|---|---:|---|---:|---|---|")
    for ds, d, base in (("test2 (46 框)", d2, d2), ("test3 (18 框)", d3, d3)):
        for tag, dd in (("kana_r1", d), ("kana_r2（消融）", d2r if ds.startswith("test2") else d3r)):
            a(f"| {ds} | {tag} | {pct(dd['kana_class']['top1'])}/{pct(dd['kana_class']['top3'])}/{pct(dd['kana_class']['top10'])} | {pct(dd['kana_cluster']['top1'])} | {pct(dd['kana_family']['top1'])}/{pct(dd['kana_family']['top3'])} | {pct(dd['face_stack']['rank']['top1'])} | {pct(dd['baseline_v31_exact']['top1'])}/{pct(dd['baseline_v31_exact']['top3'])} | {pct(dd['baseline_v31_family']['top1'])}/{pct(dd['baseline_v31_family']['top3'])} |")
    a("")
    a("### 2.1 分 face 明细（kana_r1 vs V3.1 基线）")
    a("")
    for ds, d in (("test2", d2), ("test3", d3)):
        a(f"**{ds}**")
        a("")
        a("| 标注 face | 纯假名框 | kana_class T1 | kana_family T1 | face_stack T1 | V3.1 exact T1 | V3.1 family T1 | 假名模型 top-1 预测分布 |")
        a("|---|---:|---:|---:|---:|---:|---:|---|")
        for ps, v in d["by_face"].items():
            dist = "、".join(f"{k}×{n}" for k, n in sorted(v["pred_kana_top1"].items(), key=lambda kv: -kv[1]))
            a(f"| {ps} | {v['boxes']} | {pct(v['kana_class']['top1'])} | {pct(v['kana_family']['top1'])} | {pct(v['face_stack']['top1'])} | {pct(v['v31_exact']['top1'])} | {pct(v['v31_family']['top1'])} | {dist} |")
        a("")
    a("### 2.2 字体栈诊断（stack_diag.json：模型检索 vs 像素模板匹配 vs 标注 face 自身 TTF 假名）")
    a("")
    a("| 数据集:face | 框/字 | 模型 top-3（余弦） | 模型对自身 TTF 假名 sim（名次） | 像素模板 top-3（相关） | 像素模板对自身 TTF 假名 |")
    a("|---|---:|---|---:|---|---:|")
    for k, v in sd.items():
        mt = "、".join(f"{k2} {s:.3f}" for k2, s in v["model_top8"][:3])
        pt = "、".join(f"{k2} {s:.3f}" for k2, s in v["pixel_top10"][:3])
        a(f"| {k} | {v['n_boxes']}/{v['n_glyphs']} | {mt} | {v['model_sim_own_ttf_kana']:.3f}（第 {v['model_rank_of_own_ttf_kana']} 名） | {pt} | {v['pixel_sim_own_ttf_kana']:.3f} |")
    a("")
    a("**解读**：")
    a("- **单字体 face（假名与标注 face 的 TTF 假名一致）→ 假名模型表现好**：test3 的 YWSongTi-Bold 3/3（sim 0.54–0.69）、YWLeiGuiTi-Bold 2/2（sim 0.93–0.95）；YWHeiTi-Bold 5 框中 2 框第 1、其余 3 框第 2（全部指向同族 YWHeiTi-SemiBold，属字重差）；test2 的 YWSongTi-Light 9 框中 7 框判到同族（Light/Regular），YWHeiTi-SemiBold 8 框中 6 框判到同族（Bold）。")
    a("- **复合字体（字体栈）face → 假名本来就不是标注 face 的 TTF 假名**，假名模型如实指向真实假名设计：test2 的 YWHeiTI-Medium **29/29 框全部判为 `YWSongTi-Bold`**（均值 sim 0.678），其自身 TTF 假名 sim 仅 0.008（第 98 名）；像素模板同样显示真实假名最像粗宋体（YWSongTi-Heavy 0.802 / Ultra 0.790 / Bold 0.790，自身仅 0.635）。test3 的 YWSongTi-Heavy 两框模型与像素模板都指向 `熱情超明體v1.0`（0.706 / 0.835，自身 0.282 / 0.797）→ 也是字体栈。")
    a("- 所以真实框上的「低分」集中在**字体栈**和**字重差**两类，不是模型把假名认错；按标注 face 自身 TTF 假名作 GT 会系统性惩罚字体栈样本（test2 46 框里 29 框属于这一类）。")
    a("- 与 V3.1 汉字头对比：两者在纯假名框上的严格 T1 相同（test2 3/46；test3 7/18），V3.1 的 family T1 略高（test2 32.61% vs 28.26%；test3 66.67% vs 55.56%）。即：**单独用假名模型替换 V3.1 在纯假名框上没有净收益**（V3.1 训练数据里已含 kana），它的价值在开集字体库、可解释的相似度、以及零样本注册（见第 3 节）。")
    a("")
    a("## 3. 开集验证：零样本字体注册（exp_kana_holdout.py）")
    a("")
    a(f"留出 {ho['n_heldout_classes']} 个本地字体（训练完全不采样）：" + "、".join(ho["excluded_classes"]) + f"；仅把它们每个字的干净渲染（kana_clean）算成原型加入字体库，不重训任何参数；在 {ho['n_heldout_val_glyphs']} 个留出字体的降质假名字上检索：")
    a("")
    a("| 方式 | 候选范围 | Top-1 | Top-3 | Top-10 |")
    a("|---|---|---:|---:|---:|")
    a(f"| 字体库检索（原型余弦） | 全部 {me['n_classes']} 类（含 103 个训练过的类） | {pct(ho['library_search_all115']['top1'])} | {pct(ho['library_search_all115']['top3'])} | {pct(ho['library_search_all115']['top10'])} |")
    a(f"| 字体库检索（原型余弦） | 仅 12 个留出类 | {pct(ho['library_search_heldout_only']['top1'])} | {pct(ho['library_search_heldout_only']['top3'])} | {pct(ho['library_search_heldout_only']['top10'])} |")
    a(f"| 闭集分类头 logits | 全部 {me['n_classes']} 类 | {pct(ho['classifier_head_all115']['top1'])} | {pct(ho['classifier_head_all115']['top3'])} | {pct(ho['classifier_head_all115']['top10'])} |")
    a(f"| 闭集分类头 logits | 仅 12 个留出类 | {pct(ho['classifier_head_heldout_only']['top1'])} | {pct(ho['classifier_head_heldout_only']['top3'])} | {pct(ho['classifier_head_heldout_only']['top10'])} |")
    a("")
    a("结论：**新字体只需渲染干净假名字形、算一个原型加入库即可被识别（全库 115 类中 Top-1 75.69%、Top-3 94.10%；只看留出类 Top-1 96.18%），闭集分类头对留出类全库 Top-1 为 0%**——这验证了「特征分析 + 字体库检索」的架构约束。运行时接口见 `kana_recognizer.py`（`KanaRecognizer.recognize()` / `.register_font()`）。")
    a("")
    a("## 4. 接入句子级流程与总体影响")
    a("")
    a("- 路由规则不变：**含汉字的框 → V3.1 汉字头 + FINAL 聚合**（test2 含汉字 101 框 exact 71.29%/T3 99.01%，family 99.01%/100%；test3 含汉字 54 框 exact 68.52%/98.15%，family 90.74%/98.15%，完全保留）；**纯假名框 → 假名 embedder + 字体库检索**，输出假名字体（及近重复设计簇）。")
    comb2_exact = (k2n * k2["exact"]["top1"] + d2["kana_class"]["top1"] * d2["n_kana_only_boxes"]) / (k2n + d2["n_kana_only_boxes"])
    comb2_fam = (k2n * k2["family"]["top1"] + d2["kana_family"]["top1"] * d2["n_kana_only_boxes"]) / (k2n + d2["n_kana_only_boxes"])
    comb3_exact = (k3n * k3["exact"]["top1"] + d3["kana_class"]["top1"] * d3["n_kana_only_boxes"]) / (k3n + d3["n_kana_only_boxes"])
    comb3_fam = (k3n * k3["family"]["top1"] + d3["kana_family"]["top1"] * d3["n_kana_only_boxes"]) / (k3n + d3["n_kana_only_boxes"])
    a(f"- 合并后句子级精确 Top-1：test2 {pct(comb2_exact)}（原 V3.1 FINAL 51.02%，持平）；test3 {pct(comb3_exact)}（原 61.11%，持平）。同族 Top-1：test2 {pct(comb2_fam)}（原 78.23%）、test3 {pct(comb3_fam)}（原 84.72%）——纯假名框换用假名模型后**总体没有提升**，原因是假名框的瓶颈是字体栈与字重差，不是模型容量。")
    a("- 建议的落地用法：")
    a("  1. 含汉字框：继续用 V3.1 汉字头（不变）。")
    a("  2. 纯假名框：用假名模型给出**假名字体**（及相似度）；若预测类与标注 face 自身假名类/簇一致（如 YWSongTi-Bold、YWLeiGuiTi-Bold），直接作为该句字体；若不一致（字体栈，如 YWHeiTI-Medium 的假名指向 YWSongTi-Bold 设计），输出「假名字体 = 库内最像设计 + 栈提示」，交由同页/同书含汉字框的字体结果消歧（同一页/同一书里该假名设计通常只对应一个汉字字体）。")
    a("  3. 字体库可扩展：新增字体只需渲染假名字形注册原型（无需重训）；`kana_font_lib.json` 已排除无假名字体，新字体若 cmap 有假名但渲染为空也会被 `renders_kana` 检测剔除。")
    a("")
    a("## 5. 产物清单")
    a("")
    a("- `lyrics_font_v3/kana_font_lib.py` → `kana_font_lib.json`（字体库，含排除项与设计组）")
    a("- `lyrics_font_v3/prepare_kana_cache.py` → `cache/kana_{clean,tiny,val}.npy` + `kana_classes.json`")
    a("- `lyrics_font_v3/train_kana.py` → `models_kana/kana_r1/`（主模型）、`kana_r2/`（增广消融）、`kana_holdout_r1/`（零样本）")
    a("- `lyrics_font_v3/eval_kana_boxes.py` → `review_output/kana_font_eval/{metrics_kana_eval.json, predictions_kana_boxes.csv}`")
    a("- `lyrics_font_v3/exp_kana_protos.py`（原型消融）、`exp_kana_holdout.py`（零样本）、`diag_kana_stack.py`（栈诊断）、`kana_recognizer.py`（运行时接口）")
    a("- `lyrics_font_v3/build_kana_report.py` → 本报告")
    (OUT / "KANA_FONT_EVAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / "KANA_FONT_EVAL_REPORT.md")


if __name__ == "__main__":
    main()
