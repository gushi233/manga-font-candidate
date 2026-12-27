# 第三方署名与许可

本仓库包含第三方组件，原组件的署名和许可文件随目录保留。以下说明不修改、不替代原许可文本。

## CharSpot

- 组件：`manga-ocr-charspot-small`，日文漫画文字检测、逐字 OCR 和阅读顺序模型。
- 作者/上游署名：`muscgab`
- 上游代码：<https://github.com/muscgab/manga-ocr-charspot>
- 上游模型页：<https://huggingface.co/muscgab/manga-ocr-charspot-small>
- ModelScope：<https://modelscope.cn/models/muscgab/manga-ocr-charspot-small>
- 推理代码：Apache License 2.0，见 `charspot/manga-ocr-charspot-small/LICENSE`。
- 模型权重（`model.safetensors`、`model.onnx`）：Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International（CC BY-NC-SA 4.0），见 `charspot/manga-ocr-charspot-small/LICENSE_MODEL`。
- 商用需要另行取得授权；再分发请保留署名和许可，并遵守相同方式共享等条款。
- 训练数据、上游依赖等详细出处见 `charspot/manga-ocr-charspot-small/NOTICE.md` 与 `README_zh.md`。
- 本次整理未修改 CharSpot 源码和权重，只排除了自动生成的 `__pycache__`、`.pyc` 和 `.egg-info` 缓存。
