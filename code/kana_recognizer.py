"""Runtime kana-font recognizer: feature extraction + cosine search over the kana font library.

Recognition is open-set retrieval, NOT a closed-set classifier:
  embed kana glyphs -> cosine vs prototypes (clean renders of library fonts) -> weighted mean over glyphs.
A new font is added by rendering clean kana glyphs and appending its prototype (no retraining).

Usage:
  from kana_recognizer import KanaRecognizer
  rec = KanaRecognizer()                       # default: kana_r1 best ckpt
  res = rec.recognize(canvases_96x96_uint8, weights=None, topk=5)
    rec.register_font("fonts/example.ttf", postscript="MyFont-Regular")   # in-memory library extension
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402

DEFAULT_CKPT = HERE / "models_kana" / "kana_r1" / "best_model.pt"
KANA_CHARS = [chr(c) for c in range(0x3041, 0x3097)] + [chr(c) for c in range(0x30A1, 0x30FB)]


class KanaRecognizer:
    def __init__(self, ckpt: Path | str = DEFAULT_CKPT, device: str = "cuda"):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes = ck["kana_classes"]
        self.model = build_model(ck["model_config"], len(self.classes))
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.to(self.dev).eval()
        self.protos = F.normalize(torch.tensor(np.asarray(ck["prototypes"], dtype=np.float32), device=self.dev), dim=1)
        self.ps = [c["postscript"] for c in self.classes]

    @torch.inference_mode()
    def embed_canvas(self, canvases: np.ndarray, bs: int = 256) -> torch.Tensor:
        """canvases: (n,96,96) uint8 white-background aligned_desp canvas (255-ink)."""
        embs = []
        for i in range(0, len(canvases), bs):
            x = torch.from_numpy((255.0 - np.asarray(canvases[i:i + bs], dtype=np.float32)) / 255.0).unsqueeze(1).to(self.dev)
            e, _ = self.model(x)
            embs.append(e.float())
        return torch.cat(embs)

    @torch.inference_mode()
    def embed_tensor(self, x_ink01: torch.Tensor) -> torch.Tensor:
        """x_ink01: (n,1,96,96) float ink=1/background=0 (training-cache convention)."""
        e, _ = self.model(x_ink01.to(self.dev))
        return e.float()

    @torch.inference_mode()
    def recognize(self, canvases: np.ndarray, weights: np.ndarray | None = None, topk: int = 5):
        emb = self.embed_canvas(canvases)
        sim = (emb @ self.protos.T).cpu().numpy()  # (n_glyphs, n_classes)
        w = np.ones(len(sim), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        w = w / max(1e-9, w.sum())
        sc = (sim * w[:, None]).sum(0)
        order = np.argsort(-sc)[:topk]
        return [{"postscript": self.ps[int(s)], "slot": int(s), "score": float(sc[s]),
                 "members": self.classes[int(s)]["members"]} for s in order]

    @torch.inference_mode()
    def register_font(self, path: str, postscript: str, face: int = 0, chars=None, prep=None):
        """Add a font to the in-memory library by rendering clean kana glyphs -> mean prototype."""
        import prepare_cache as PC
        if prep is None:
            prep = PC.prep
        chars = chars or KANA_CHARS
        arrs = []
        for ch in chars:
            try:
                im = PC.render_clean128(path, face, ch, 128)
                if im is not None:
                    arrs.append(prep(im))
            except Exception:
                continue
        if not arrs:
            raise RuntimeError(f"no kana rendered for {path}")
        x = torch.from_numpy(np.stack(arrs).astype(np.float32) / 255.0).unsqueeze(1).to(self.dev)
        emb = F.normalize(self.embed_tensor(x).mean(0), dim=0)
        self.protos = torch.cat([self.protos, emb[None]], dim=0)
        self.classes.append({"slot": len(self.classes), "postscript": postscript, "members": [postscript],
                             "source": "registered", "design_group": "registered_" + postscript})
        self.ps.append(postscript)
        return len(self.classes) - 1


if __name__ == "__main__":
    import csv, io, zipfile
    from PIL import Image as _I
    rec = KanaRecognizer()
    print("library classes:", len(rec.classes))
    # quick smoke test: one test3 kana-only box (YWLeiGuiTi-Bold, tb064)
    q = Path("data/qietu")  # optional local benchmark data, not shipped
    man = list(csv.DictReader(open(q / "manifest.csv", encoding="utf-8-sig", newline="")))
    z = zipfile.ZipFile(q / "crops.zip")
    from eval_kana_boxes import is_punct
    rows = [r for r in man if r["text_box_id"] == "tb064" and not is_punct(r["charspot_char"].strip())]
    arrs = [np.asarray(_I.open(io.BytesIO(z.read(r["preprocessed_path"]))).convert("L"), dtype=np.uint8) for r in rows]
    w = [max(int(r["glyph_width"]), int(r["glyph_height"])) * float(r["charspot_score"]) for r in rows]
    print("tb064:", "".join(r["charspot_char"] for r in rows), "->", rec.recognize(np.stack(arrs), np.array(w)))
