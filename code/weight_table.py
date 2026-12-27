"""Build the weight-aware hierarchy table for the 93 kanji faces.

  family  = postscript base, lower-cased, with alias fixes (ywyaoyangt / ywyaoyangtibold -> ywyaoyangti)
            NOTE: manifest `family` column embeds the weight (e.g. "YW HeiTI Medium" vs "YW HeiTi Bold"),
                  so it MUST NOT be used for family grouping (it yields 91 fake families instead of 51).
  weight  = postscript suffix mapped to a canonical ordinal (Heavy=800 < ExtraHeavy/Ultra=950), sorted within family.
  single-face families have n_weights=1 (no weight supervision; weight loss masked out).

Output: lyrics_font_v3/weight_table.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
MANIFEST = PROJ / "youwang_training_dataset" / "manifest.csv"
UTA_CKPT = PROJ / "models" / "youwang_uta_single_v1" / "best_model.pt"
OUT = HERE / "weight_table.json"

FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}
# canonical ordinal weight levels (postscript suffix -> rank). Heavy=800 < ExtraHeavy/Ultra=950
WEIGHT_RANK = {"ExtraLight": 200, "Light": 300, "Regular": 400, "Medium": 500, "SemiBold": 600, "DemiBold": 600,
               "Bold": 700, "Heavy": 800, "ExtraHeavy": 950, "Ultra": 950}


def family_base(ps: str) -> str:
    b = ps.split("-")[0].lower()
    return FAMILY_ALIAS.get(b, b)


def weight_name(ps: str) -> str:
    return ps.split("-", 1)[1] if "-" in ps else "Regular"


def build():
    import torch
    ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    font_names = list(ck["font_names"]); c2i = {n: i for i, n in enumerate(font_names)}
    ps2fid = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")):
        ps2fid[r["postscript"]] = r["font_id"]
    slot2ps = {}
    for ps, fid in ps2fid.items():
        if fid in c2i:
            slot2ps[c2i[fid]] = ps
    assert len(slot2ps) == len(font_names), (len(slot2ps), len(font_names))

    by_fam = defaultdict(list)
    for slot, ps in slot2ps.items():
        by_fam[family_base(ps)].append((slot, ps, weight_name(ps)))
    families = []
    slot_family = [-1] * len(font_names); slot_widx = [0] * len(font_names); slot_nw = [1] * len(font_names)
    for fid, (base, items) in enumerate(sorted(by_fam.items())):
        items.sort(key=lambda t: (WEIGHT_RANK.get(t[2], 999), t[2]))
        members = []
        for wi, (slot, ps, wname) in enumerate(items):
            slot_family[slot] = fid; slot_widx[slot] = wi; slot_nw[slot] = len(items)
            members.append({"slot": slot, "postscript": ps, "weight": wname, "weight_rank": WEIGHT_RANK.get(wname), "weight_idx": wi})
        families.append({"family_id": fid, "base": base, "n_weights": len(items),
                         "multi_weight": len(items) > 1, "slots": [m["slot"] for m in members], "members": members})
    table = {
        "n_families": len(families),
        "n_multi_weight_families": sum(1 for f in families if f["multi_weight"]),
        "n_single_face_families": sum(1 for f in families if not f["multi_weight"]),
        "slot2ps": {str(k): v for k, v in slot2ps.items()},
        "slot_family": slot_family, "slot_weight_idx": slot_widx, "slot_n_weights": slot_nw,
        "families": families,
    }
    OUT.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    return table


if __name__ == "__main__":
    t = build()
    print(f"families={t['n_families']} multi_weight={t['n_multi_weight_families']} single_face={t['n_single_face_families']}")
    for f in t["families"]:
        if f["multi_weight"]:
            print(f"  {f['base']:14s} n={f['n_weights']}: " + " < ".join(f"{m['weight']}({m['weight_rank']})" for m in f["members"]))
    print("wrote", OUT)
