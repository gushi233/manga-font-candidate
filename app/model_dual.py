"""FontNetV3Dual: one compact shared backbone (default width 32) with TWO cosine heads:
  - kanji head : 93 Youwang faces (trained on kanji glyphs only, distilled from V3.1)
  - kana head  : 115 kana design groups (trained on kana glyphs, distilled from kana_r1)

Inference: embed glyph -> cosine search in the matching prototype bank (kanji / kana) by script.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from model_v3 import BasicBlock, CosineClassifier


class FontNetV3Dual(nn.Module):
    def __init__(self, n_kanji: int = 93, n_kana: int = 115, embedding_dim: int = 256, width: int = 32, dropout: float = 0.1):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, w, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(w), nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(BasicBlock(w, w, stride=2), BasicBlock(w, w, stride=1))
        self.stage2 = nn.Sequential(BasicBlock(w, w * 2, stride=2), BasicBlock(w * 2, w * 2, stride=1))
        self.stage3 = nn.Sequential(BasicBlock(w * 2, w * 4, stride=2), BasicBlock(w * 4, w * 4, stride=1))
        self.stage4 = nn.Sequential(BasicBlock(w * 4, w * 5, stride=2), BasicBlock(w * 5, w * 5, stride=1))
        feat = w * 5
        self.project = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(feat * 2, embedding_dim), nn.LayerNorm(embedding_dim)
        )
        self.classifier_kanji = CosineClassifier(embedding_dim, n_kanji)
        self.classifier_kana = CosineClassifier(embedding_dim, n_kana)

    def features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        return torch.cat([avg, mx], dim=1)

    def embed(self, x):
        return F.normalize(self.project(self.features(x)), p=2, dim=1)

    def forward(self, x):
        emb = self.embed(x)
        return emb, self.classifier_kanji(emb), self.classifier_kana(emb)


def build_dual(model_config: dict, n_kanji: int, n_kana: int):
    assert model_config.get("arch") == "fontnet_v3_dual", model_config
    return FontNetV3Dual(n_kanji, n_kana, int(model_config.get("embedding_dim", 256)),
                         int(model_config.get("width", 32)), float(model_config.get("dropout", 0.1)))
