"""FontNetV3: residual CNN font embedder with cosine classifier for 93-class glyph font recognition."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + self.shortcut(x))


class CosineClassifier(nn.Module):
    def __init__(self, in_dim: int, classes: int, scale_init: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(classes, in_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(classes))
        self.logit_scale = nn.Parameter(torch.tensor(float(scale_init)).log())

    def forward(self, emb: torch.Tensor):
        w = F.normalize(self.weight, dim=1)
        return (emb @ w.t()) * self.logit_scale.exp() + self.bias


class FontNetV3(nn.Module):
    """Residual CNN ~4M params. Returns (l2-normalised embedding, cosine-classifier logits)."""

    def __init__(self, classes: int = 93, embedding_dim: int = 256, width: int = 48, dropout: float = 0.1):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, w, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(w), nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(BasicBlock(w, w, stride=2), BasicBlock(w, w, stride=1))            # 48
        self.stage2 = nn.Sequential(BasicBlock(w, w * 2, stride=2), BasicBlock(w * 2, w * 2, stride=1))  # 24
        self.stage3 = nn.Sequential(BasicBlock(w * 2, w * 4, stride=2), BasicBlock(w * 4, w * 4, stride=1))  # 12
        self.stage4 = nn.Sequential(BasicBlock(w * 4, w * 5, stride=2), BasicBlock(w * 5, w * 5, stride=1))  # 6
        feat = w * 5
        self.project = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(feat * 2, embedding_dim), nn.LayerNorm(embedding_dim)
        )
        self.classifier = CosineClassifier(embedding_dim, classes)

    def features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        return torch.cat([avg, mx], dim=1)

    def forward(self, x):
        emb = F.normalize(self.project(self.features(x)), p=2, dim=1)
        logits = self.classifier(emb)
        return emb, logits


def build_model(model_config: dict, classes: int):
    arch = model_config.get("arch", "font_embedder")
    if arch == "fontnet_v3":
        return FontNetV3(classes, int(model_config.get("embedding_dim", 256)), int(model_config.get("width", 48)),
                         float(model_config.get("dropout", 0.1)))
    if arch == "font_embedder":
        from train_font_embedder import FontEmbedder
        return FontEmbedder(classes, int(model_config.get("embedding_dim", 128)))
    raise ValueError(f"unknown arch {arch}")
