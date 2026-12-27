# 漫画字体候选识别

面向日文漫画嵌字工作的字体候选模型：输入单页漫画图片，自动寻找文字区域，识别日文原文，再从本机字体库中给出字形相似的字体名称候选。

## 1. 这个版本包含什么

| 目录/文件 | 作用 |
|---|---|
| `app/` | 整页推理、文本框检测、字体模型与预处理 |
| `models/` | 仅当前默认推理流程使用的 4 个模型权重 |
| `libs/` | 字体编号、字体家族/字重、假名字体映射等元数据，
| `charspot/manga-ocr-charspot-small/` | 第三方日文 OCR/拆字库、权重及完整原始许可和署名 |
| `samples/14/` | 使用本次提供的 `14.jpg` 重新生成的示例 |
| `code/` | 原始训练/评估/研究脚本，供查阅；其本地数据集未随仓库发布 |
| `config.json` | 模型集成、阈值、输出等默认配置 |
| `THIRD_PARTY_NOTICES.md` | 第三方署名、许可和本地字体授权说明 |

环境与安装

需要 支持CUDA的 GPU；仅安装 CPU 版 PyTorch 不能直接运行整页流程。

PowerShell 示例（在本目录执行）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

依赖说明：

- `app/run_page.py` 直接使用 PyTorch、NumPy、Pillow；
- CharSpot 的 CUDA 后端使用 PyTorch 与 `safetensors`；
- `onnxruntime` 仅在改用 CharSpot CPU 后端时需要；当前整页脚本仍要求 CUDA；
- `fontTools` 主要用于字体库构建/训练脚本，已列在 `code/requirements.txt`。

##快速运行

在 `asset2` 根目录执行：

```powershell
$env:PYTHONUTF8 = "1"
python .\app\run_page.py --src .\samples\14\input.jpg --out .\out\14
```

也可以只给输入图片，输出默认写到 `out/<图片名>/`：

```powershell
python .\app\run_page.py --src .\samples\14\input.jpg
```

自定义配置：

```powershell
python .\app\run_page.py --src .\page.jpg --out .\out\page1 --config .\config.json
```

`config.json` 内模型、CharSpot、字库路径都由 `app/asset_config.py` 相对于配置所在根目录解析，无需修改成某个人的本机路径。

### 输入与输出

- 输入：已经裁切好的单页 PNG/JPG；当前不支持直接输入 PDF/CBZ。
- `report.html`：交互式查看叠加标注、逐框文本与 top 候选项。
- `page_overlay.png`：原尺寸检测框、逐字框和预测标签。
- `result.json`：机器可读的逐框结果、模型投票、字体 top-k、假名上下文结果。
- `glyphs/`：用于模型的 96×96 规范化字形画布。

## 模型与配置

只复制了当前默认配置实际加载的四个 checkpoint，其他旧回退/基座权重未发布。

| 配置键 / 目录 | 模型 | 用途 | 状态 |
|---|---|---|---|
| `v31` / `models/kanji/v3_1_p0_ft/` | FontNetV3，93 类汉字 | 汉字字体主集成教师模型 | 当前使用 |
| `kanji_w32_96` / `models/kanji/kanji_w32_96_r1/` | FontNetV3，96 类汉字 | 当前主分类器，新增字体类别判定 | 当前使用 |
| `dual_w32_96` / `models/dual/dual_w32_96_r1/` | FontNetV3Dual，96 汉字头 / 115 假名头 | 汉字+假名参考结构 | 当前配置会加载 |
| `kana_r1` / `models/kana/kana_r1/` | FontNetV3，115 个假名设计组原型 | 纯假名框检索 | 当前使用 |

默认规则：汉字框把 `v31` 与 `kanji_w32_96` 的 softmax 概率按配置权重集成；新类别规则由 `kanji_w32_96` 判定；纯假名框先用 `kana_r1` 原型相似度，再加同页汉字字体上下文。

