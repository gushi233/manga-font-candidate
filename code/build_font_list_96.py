"""Extend the 93-class font list to 96 classes by adding the 3 installed 攸望 faces missing from the manifest:
  YWBaManTi-Bold (攸望霸蛮体-粗), YWLiZhiTi-Regular (攸望荔枝体-准), YWShaoNvTi-Medium (攸望少女体-中).
Outputs: lyrics_font_v3/font_list_96.json, lyrics_font_v3/weight_table_96.json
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
FONT_DIR = PROJ / "fonts"
NEW_FONTS = {
    "YWBaManTi-Bold": FONT_DIR / "攸望霸蛮体-粗（简繁-AI）V3.2.ttf",
    "YWLiZhiTi-Regular": FONT_DIR / "攸望荔枝体-准（简）V3.2.ttf",
    "YWShaoNvTi-Medium": FONT_DIR / "攸望少女体-中（简繁）V3.2.ttf",
}
FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}
WEIGHT_RANK = {"ExtraLight": 200, "Light": 300, "Regular": 400, "Medium": 500, "SemiBold": 600, "DemiBold": 600,
               "Bold": 700, "Heavy": 800, "ExtraHeavy": 950, "Ultra": 950}


def family_base(ps):
    b = ps.split("-")[0].lower()
    return FAMILY_ALIAS.get(b, b)


def weight_name(ps):
    return ps.split("-", 1)[1] if "-" in ps else "Regular"


def main():
    import torch
    ck = torch.load(UTA_CKPT, map_location="cpu", weights_only=False)
    names93 = list(ck["font_names"])
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig", newline="")))
    fid2info = {}
    for r in rows:
        fid2info.setdefault(r["font_id"], {"postscript": r["postscript"], "family": r["family"], "path": r["source_file"], "face": int(r["face"])})
    fonts = []
    for fid in names93:
        info = fid2info[fid]
        fonts.append({"slot": len(fonts), "font_id": fid, "postscript": info["postscript"], "family": info["family"],
                      "path": info["path"], "face": info["face"], "source": "manifest93"})
    for ps, path in NEW_FONTS.items():
        assert path.exists(), path
        fonts.append({"slot": len(fonts), "font_id": "new_" + ps, "postscript": ps, "family": ps.split("-")[0],
                      "path": str(path), "face": 0, "source": "added96"})
    assert len(fonts) == 96

    # weight hierarchy over 96 slots
    by_fam = defaultdict(list)
    for f in fonts:
        by_fam[family_base(f["postscript"])].append(f)
    slot_family = [-1] * 96; slot_widx = [0] * 96; slot_nw = [1] * 96
    families = []
    for fid_, (base, items) in enumerate(sorted(by_fam.items())):
        items.sort(key=lambda t: (WEIGHT_RANK.get(weight_name(t["postscript"]), 999), weight_name(t["postscript"])))
        members = []
        for wi, f in enumerate(items):
            slot_family[f["slot"]] = fid_; slot_widx[f["slot"]] = wi; slot_nw[f["slot"]] = len(items)
            members.append({"slot": f["slot"], "postscript": f["postscript"], "weight": weight_name(f["postscript"]),
                            "weight_rank": WEIGHT_RANK.get(weight_name(f["postscript"])), "weight_idx": wi})
        families.append({"family_id": fid_, "base": base, "n_weights": len(items), "multi_weight": len(items) > 1,
                         "slots": [m["slot"] for m in members], "members": members})

    (HERE / "font_list_96.json").write_text(json.dumps({"n_classes": 96, "n_old": 93, "fonts": fonts}, ensure_ascii=False, indent=2), encoding="utf-8")
    wt = {"n_families": len(families), "n_multi_weight_families": sum(1 for f in families if f["multi_weight"]),
          "n_single_face_families": sum(1 for f in families if not f["multi_weight"]),
          "slot2ps": {str(f["slot"]): f["postscript"] for f in fonts},
          "slot_family": slot_family, "slot_weight_idx": slot_widx, "slot_n_weights": slot_nw, "families": families}
    (HERE / "weight_table_96.json").write_text(json.dumps(wt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"fonts=96 families={len(families)} multi={wt['n_multi_weight_families']} single={wt['n_single_face_families']}")
    for f in families:
        if f["base"] in ("ywbamanti", "ywlizhiti", "ywshaonvti"):
            print("  ", f["base"], "n=", f["n_weights"], [m["postscript"] for m in f["members"]])
    print("wrote font_list_96.json, weight_table_96.json")


if __name__ == "__main__":
    main()
