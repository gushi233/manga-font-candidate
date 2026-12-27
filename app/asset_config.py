"""Config loader for the Asset pipeline. All paths in config.json are relative to the Asset root."""
from __future__ import annotations

import json
from pathlib import Path

ASSET_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ASSET_ROOT / "config.json"


class Config:
    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_CONFIG
        self.root = self.path.resolve().parent
        self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def p(self, rel) -> Path:
        q = Path(rel)
        return q if q.is_absolute() else (self.root / q)

    # ---- paths ----
    @property
    def charspot_dir(self) -> Path: return self.p(self.data["paths"]["charspot_dir"])
    @property
    def font_list(self) -> Path: return self.p(self.data["paths"]["font_list"])
    @property
    def weight_table(self) -> Path: return self.p(self.data["paths"]["weight_table"])
    @property
    def kana_font_lib(self) -> Path: return self.p(self.data["paths"]["kana_font_lib"])
    @property
    def kana_classes(self) -> Path: return self.p(self.data["paths"]["kana_classes"])

    # ---- models ----
    @property
    def kanji_models(self):
        out = []
        for m in self.data["kanji_models"]:
            out.append({"name": m["name"], "path": self.p(m["path"]), "weight": float(m.get("ensemble_weight", 0.0))})
        return out

    def model_by_name(self, name):
        for m in self.kanji_models:
            if m["name"] == name:
                return m
        raise KeyError(f"unknown kanji model: {name}")

    @property
    def primary_ensemble(self): return list(self.data["primary_ensemble"])
    @property
    def reference_ensemble(self): return list(self.data["reference_ensemble"])
    @property
    def new_class_model(self): return self.data.get("new_class_model")
    @property
    def kana_model(self):
        k = self.data["kana_model"]
        return {"name": k["name"], "path": self.p(k["path"])}

    # ---- rules ----
    @property
    def rules(self): return self.data["rules"]
    @property
    def punct(self): return set(self.data["punct"])
    @property
    def default_out_dir(self): return self.p(self.data.get("output", {}).get("default_dir", "out"))


def load_config(path=None) -> Config:
    return Config(path)
