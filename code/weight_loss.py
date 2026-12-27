"""Weight-aware hierarchical losses & metrics built on the 93-class logits (no extra params).

  family logits : logsumexp of the member-face logits of each family (51 families)
  within-family weight loss : softmax over the family's member logits -> CE against weight_idx
                              (single-face families have 1 member -> no term, i.e. masked out)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_TABLE = HERE / "weight_table.json"


class WeightHierarchy:
    def __init__(self, path=DEFAULT_TABLE, device="cuda"):
        t = json.loads(Path(path).read_text(encoding="utf-8"))
        self.n_families = t["n_families"]
        self.families = [f["slots"] for f in t["families"]]
        self.multi = [(f["family_id"], f["slots"]) for f in t["families"] if f["multi_weight"]]
        self.slot_family = torch.tensor(t["slot_family"], dtype=torch.long, device=device)
        self.slot_widx = torch.tensor(t["slot_weight_idx"], dtype=torch.long, device=device)
        self.slot_nw = torch.tensor(t["slot_n_weights"], dtype=torch.long, device=device)
        self.slot2ps = {int(k): v for k, v in t["slot2ps"].items()}
        self.multi_mask = self.slot_nw > 1

    def family_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.stack([logits[:, slots].logsumexp(dim=1) for slots in self.families], dim=1)

    def losses(self, logits: torch.Tensor, y: torch.Tensor):
        fam_y = self.slot_family[y]
        l_fam = F.cross_entropy(self.family_logits(logits), fam_y)
        terms = []
        for f, slots in self.multi:
            m = fam_y == f
            if m.any():
                terms.append(F.cross_entropy(logits[m][:, slots], self.slot_widx[y[m]]))
        l_w = torch.stack(terms).mean() if terms else logits.new_zeros(())
        return l_fam, l_w

    @torch.inference_mode()
    def metrics(self, logits: torch.Tensor, y: torch.Tensor):
        """family-level T1/T3/T10 and within-family weight accuracy (multi-weight rows only)."""
        dev = self.slot_family.device
        logits = logits.to(dev); y = y.to(dev)
        fl = self.family_logits(logits)
        fy = self.slot_family[y]
        order = fl.argsort(dim=1, descending=True)
        rank = (order == fy[:, None]).nonzero(as_tuple=False)[:, 1] + 1
        fam = {"n": int(len(y)), "top1": float((rank <= 1).float().mean()), "top3": float((rank <= 3).float().mean()),
               "top10": float((rank <= 10).float().mean()), "mean_rank": float(rank.float().mean())}
        correct = 0; total = 0; err = 0.0
        for f, slots in self.multi:
            m = fy == f
            if not m.any(): continue
            sub = logits[m][:, slots]
            tw = self.slot_widx[y[m]]
            pred = sub.argmax(dim=1)
            correct += int((pred == tw).sum()); total += int(m.sum())
            err += float((pred - tw).abs().float().sum())
        w = {"n_multiweight_rows": total, "top1": float(correct / max(1, total)), "mae": float(err / max(1, total))}
        return fam, w


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss on L2-normalised embeddings (positives = same face/slot). fp32, autocast-safe."""
    with torch.autocast(device_type=emb.device.type, enabled=False):
        emb = emb.float()
        sim = (emb @ emb.T) / temp
        B = emb.shape[0]
        eye = torch.eye(B, dtype=torch.bool, device=emb.device)
        sim = sim.masked_fill(eye, -1e4)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos = (labels[:, None] == labels[None, :]) & (~eye)
        pos_cnt = pos.sum(1)
        valid = pos_cnt > 0
        if not valid.any():
            return emb.new_zeros(())
        return -(log_prob * pos.float()).sum(1)[valid].div(pos_cnt[valid]).mean()
