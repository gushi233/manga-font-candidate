"""End-to-end page pipeline (config-driven): text-column detection -> CharSpot OCR/拆字 -> aligned_desp -> font recognition.

All model paths, libraries and rules come from config.json (see asset_config.py), so models / font libraries
can be swapped without touching code.

Usage:
  python run_page.py --src <page.png|jpg> [--out <dir>] [--config <config.json>]
Outputs (out dir): report.html, page_overlay.png, result.json, glyphs/*.png
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from asset_config import load_config  # noqa: E402
from review_preprocess import preprocess_web_image  # noqa: E402
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402
from detect_boxes_v2 import detect_columns  # noqa: E402

FAMILY_ALIAS = {"ywyaoyangt": "ywyaoyangti", "ywyaoyangtibold": "ywyaoyangti"}


def fam(ps):
    b = ps.split("-")[0].lower()
    return FAMILY_ALIAS.get(b, b)


def script(ch):
    c = ch[0]
    if 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF: return "kanji"
    if 0x30A0 <= ord(c) <= 0x30FF: return "kata"
    if 0x3040 <= ord(c) <= 0x309F: return "hira"
    return "other"


def b64_png(im: Image.Image) -> str:
    buf = io.BytesIO(); im.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()


def b64_jpg(im: Image.Image, q: int = 80) -> str:
    buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=q); return base64.b64encode(buf.getvalue()).decode()


@torch.inference_mode()
def run_kanji_models(cfg, canvases):
    """Run all configured kanji models (single-head or dual-head auto-detected from the checkpoint)."""
    arr = np.stack(canvases)
    x = torch.from_numpy((255.0 - arr.astype(np.float32)) / 255.0).unsqueeze(1).cuda()
    out = {}
    for m in cfg.kanji_models:
        ck = torch.load(m["path"], map_location="cpu", weights_only=False)
        if "kana_classes" in ck:
            model = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
        else:
            model = build_model(ck["model_config"], len(ck["font_names"]))
        model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
        with torch.autocast("cuda", dtype=torch.float16):
            emb, lk, *_ = model(x)
        out[m["name"]] = {"logits": lk.float().cpu().numpy(), "font_names": list(ck["font_names"])}
        del model
    return out


@torch.inference_mode()
def run_kana_model(cfg, canvases):
    ck = torch.load(cfg.kana_model["path"], map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"], len(ck["kana_classes"]))
    model.load_state_dict(ck["state_dict"], strict=True); model = model.cuda().eval()
    arr = np.stack(canvases)
    x = torch.from_numpy((255.0 - arr.astype(np.float32)) / 255.0).unsqueeze(1).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        emb, _ = model(x)
    emb = F.normalize(emb.float().cpu(), dim=1).numpy()
    protos = F.normalize(torch.tensor(np.asarray(ck["prototypes"], dtype=np.float32)), dim=1).numpy()
    return emb @ protos.T, ck["kana_classes"]


def main(src=None, out=None, config=None):
    cfg = load_config(config)
    if str(cfg.charspot_dir) not in sys.path:
        sys.path.insert(0, str(cfg.charspot_dir))
    from manga_ocr_charspot_small import MangaOcrCharspotSmall

    SRC = Path(src) if src else None
    if SRC is None:
        raise SystemExit("--src is required")
    OUT = Path(out) if out else (cfg.default_out_dir / SRC.stem)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "glyphs").mkdir(exist_ok=True)

    punct = cfg.punct
    rules = cfg.rules

    def is_punct(ch):
        ch = ch.strip()
        if not ch: return True
        return all((c in punct) or unicodedata.category(c)[0] in ("P", "S") for c in ch)

    im = Image.open(SRC).convert("RGB")
    gray = np.asarray(im.convert("L"))
    H, W = gray.shape

    # 1) candidate text columns from glyph components
    blocks, _ = detect_columns(gray)
    print(f"candidate columns: {len(blocks)}", flush=True)

    # 2) CharSpot verification + per-char OCR
    ocr = MangaOcrCharspotSmall(model_dir=str(cfg.charspot_dir))
    bubbles = []
    for b in blocks:
        x0, y0, x1, y1 = b["box"]; pad = 7
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        crop = im.crop((cx0, cy0, cx1, cy1))
        r = ocr.read(crop)
        chars = r["chars"]
        if not chars: continue
        scores = [float(c["score"]) for c in chars]
        mean_s = float(np.mean(scores))
        active_n = sum(1 for c in chars if not is_punct(str(c["char"])))
        if len(chars) < int(rules["charspot_verify_min_chars"]) or mean_s < float(rules["charspot_verify_min_mean_score"]) or active_n == 0:
            continue
        chars_out = []
        for c in chars:
            cx_, cy_, cx1_, cy1_ = [float(v) for v in c["box"]]
            chars_out.append({"char": str(c["char"]), "box": [cx_, cy_, cx1_, cy1_], "score": float(c["score"]),
                              "gx0": cx0 + cx_, "gy0": cy0 + cy_, "gx1": cx0 + cx1_, "gy1": cy0 + cy1_})
        bubbles.append({"id": 0, "box": [x0, y0, x1, y1], "crop": [cx0, cy0, cx1, cy1], "text": r["text"], "chars": chars_out, "mean_score": mean_s})
    bubbles.sort(key=lambda d: (d["box"][1], d["box"][0]))
    for k, b in enumerate(bubbles): b["id"] = k + 1
    for b in bubbles:
        print(f"B{b['id']} {b['box']} text={b['text']!r} chars={len(b['chars'])} mean={b['mean_score']:.2f}", flush=True)
    print(f"verified text boxes: {len(bubbles)}", flush=True)

    # 3) glyph crops + aligned_desp preprocessing
    canvases = []
    for bi, b in enumerate(bubbles):
        for ci, c in enumerate(b["chars"]):
            if is_punct(c["char"]):
                c["canvas_idx"] = None; c["script"] = "punct"; continue
            pad = 2
            gx0 = max(0, int(round(c["gx0"])) - pad); gy0 = max(0, int(round(c["gy0"])) - pad)
            gx1 = min(W, int(round(c["gx1"])) + pad); gy1 = min(H, int(round(c["gy1"])) + pad)
            if gx1 - gx0 < 4 or gy1 - gy0 < 4:
                c["canvas_idx"] = None; c["script"] = "other"; continue
            gim = im.crop((gx0, gy0, gx1, gy1)).convert("L")
            try:
                _, canvas = preprocess_web_image(gim)
            except Exception:
                c["canvas_idx"] = None; c["script"] = "other"; continue
            c["canvas_idx"] = len(canvases); c["script"] = script(c["char"])
            c["glyph_box"] = [gx0, gy0, gx1, gy1]; c["raw"] = max(gx1 - gx0, gy1 - gy0)
            c["canvas"] = np.asarray(canvas, dtype=np.uint8)
            canvases.append(c["canvas"])
            gim.save(OUT / "glyphs" / f"B{bi+1}_{ci+1}_{ord(c['char'][0]):04X}.png")
    print(f"glyph canvases: {len(canvases)}", flush=True)
    if not canvases:
        print("no active glyphs found; stop"); return

    # 4) models
    mo = run_kanji_models(cfg, canvases)
    sim_kana, kana_classes = run_kana_model(cfg, canvases)
    kslot2ps = {c["slot"]: c["postscript"] for c in kana_classes}
    kps2slot = {m: c["slot"] for c in kana_classes for m in c["members"]}
    kslot2fam = {c["slot"]: fam(c["postscript"]) for c in kana_classes}
    klib = json.loads(cfg.kana_font_lib.read_text(encoding="utf-8"))
    local_ps = [f["postscript"] for f in klib["fonts"] if f["source"] == "local93"]
    local_slot = {ps: kps2slot[ps] for ps in local_ps}

    fl = json.loads(cfg.font_list.read_text(encoding="utf-8"))
    slot2ps = {f["slot"]: f["postscript"] for f in fl["fonts"]}
    n_cls = len(slot2ps)
    model_names = [m["name"] for m in cfg.kanji_models]
    weights = {m["name"]: m["weight"] for m in cfg.kanji_models}

    def ensemble_probs(probs, names):
        ws = np.array([weights[n] for n in names], dtype=np.float64)
        ws = ws / max(1e-12, ws.sum())
        return sum(w * probs[n] for w, n in zip(ws, names))

    # 5) recognition
    page_face_w = defaultdict(float)
    for b in bubbles:
        act = [c for c in b["chars"] if c.get("canvas_idx") is not None]
        ki = [c for c in act if c["script"] == "kanji"]
        b["mode"] = "kanji" if ki else ("kana" if act else "empty")
        if b["mode"] != "kanji": continue
        w = np.array([c["raw"] * c["score"] for c in ki], dtype=np.float32); w /= w.sum()
        ci = [c["canvas_idx"] for c in ki]
        probs = {}
        for mname in model_names:
            L = (mo[mname]["logits"][ci] * w[:, None]).sum(0)
            e = np.exp(L - L.max()); e = e / e.sum()
            if len(e) < n_cls:
                e = np.concatenate([e, np.zeros(n_cls - len(e))])
            elif len(e) > n_cls:
                e = e[:n_cls]
            probs[mname] = e
        ens = ensemble_probs(probs, cfg.primary_ensemble)
        ens2 = ensemble_probs(probs, cfg.reference_ensemble)
        decision_rule = "primary_ensemble"
        ncm = cfg.new_class_model
        if ncm and ncm in probs:
            top_new = int(np.argmax(probs[ncm]))
            if top_new >= int(rules["new_class_slot_min"]) and probs[ncm][top_new] >= float(rules["new_class_defer_prob"]):
                ens = probs[ncm]; ens2 = probs[ncm]; decision_rule = f"{ncm}_new_class"
        order = np.argsort(-ens); top1 = int(order[0])
        b["kanji_result"] = {
            "decision_rule": decision_rule,
            "ensemble_v31_kanjiw": [{"postscript": slot2ps[int(s)], "p": float(ens[s])} for s in order[:5]],
            "ensemble_v31_dualw": [{"postscript": slot2ps[int(s)], "p": float(ens2[int(s)])} for s in np.argsort(-ens2)[:3]],
            "per_model_top1": {mname: slot2ps[int(np.argmax(probs[mname]))] for mname in model_names},
            "per_model_top3": {mname: [slot2ps[int(s)] for s in np.argsort(-probs[mname])[:3]] for mname in model_names},
        }
        page_face_w[slot2ps[top1]] += float(ens[top1])
    for b in bubbles:
        if b["mode"] != "kana": continue
        act = [c for c in b["chars"] if c.get("canvas_idx") is not None]
        w = np.array([c["raw"] * c["score"] for c in act], dtype=np.float32); w /= w.sum()
        ci = [c["canvas_idx"] for c in act]
        sc_a = (sim_kana[ci] * w[:, None]).sum(0)
        fscore_iso = np.array([sc_a[local_slot[p]] for p in local_ps])
        order_iso = np.argsort(-fscore_iso)
        f_iso = local_ps[int(order_iso[0])]; s_iso = float(fscore_iso[order_iso[0]])
        r_iso = int(np.where(order_iso == local_ps.index(f_iso))[0][0]) + 1
        page_fs = {F: float(fscore_iso[local_ps.index(F)]) for F in page_face_w if F in local_ps}
        max_page_fs = max(page_fs.values()) if page_fs else 0.0
        stack_case = bool(page_face_w) and (max_page_fs < float(rules["stack_case_max_page_face_ratio"]) * s_iso) and \
                     (r_iso > int(rules["stack_case_rank_min"]) or s_iso < float(rules["stack_case_sim_max"]))
        fscore_ctx = fscore_iso.copy()
        if page_face_w:
            mx = max(page_face_w.values())
            B = float(rules["page_stack_boost"]) if stack_case else float(rules["page_prior_boost"])
            for F, wv in page_face_w.items():
                if F in local_ps: fscore_ctx[local_ps.index(F)] += B * (wv / mx)
        order_ctx = np.argsort(-fscore_ctx); kana_cls_order = np.argsort(-sc_a)
        b["kana_result"] = {
            "isolated_top3": [{"postscript": local_ps[int(k)], "sim": float(fscore_iso[int(k)])} for k in order_iso[:3]],
            "kana_class_top3": [{"postscript": kslot2ps[int(s)], "sim": float(sc_a[int(s)])} for s in kana_cls_order[:3]],
            "page_ctx_top3": [{"postscript": local_ps[int(k)], "score": float(fscore_ctx[int(k)])} for k in order_ctx[:3]],
            "stack_case": bool(stack_case),
            "resolved_by": ("page_stack_fallback" if stack_case else ("kana_model" if not page_face_w else "kana+page_prior")),
        }

    # 6) overlay
    vis = im.copy(); d = ImageDraw.Draw(vis)
    try:
        from PIL import ImageFont
        font_file = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"
        fnt = ImageFont.truetype(str(font_file), 16) if font_file.is_file() else ImageFont.load_default()
    except Exception:
        fnt = None
    for b in bubbles:
        x0, y0, x1, y1 = b["box"]
        if b["mode"] == "kanji":
            col = (220, 0, 0); lab = f"B{b['id']} {b['kanji_result']['ensemble_v31_kanjiw'][0]['postscript']} {b['kanji_result']['ensemble_v31_kanjiw'][0]['p']*100:.0f}%"
        elif b["mode"] == "kana":
            col = (0, 90, 220); lab = f"B{b['id']} [kana] {b['kana_result']['page_ctx_top3'][0]['postscript']}"
        else:
            col = (120, 120, 120); lab = f"B{b['id']} (symbols)"
        d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        ty = max(0, y0 - 20)
        d.rectangle([x0, ty, x0 + 8 * len(lab) + 10, ty + 19], fill=(255, 255, 255))
        d.text((x0 + 3, ty + 1), lab, fill=col, font=fnt)
        for c in b["chars"]:
            if c.get("glyph_box"):
                gx0, gy0, gx1, gy1 = c["glyph_box"]
                d.rectangle([gx0, gy0, gx1, gy1], outline=(0, 160, 60), width=1)
    vis.save(OUT / "page_overlay.png")

    # 7) HTML report
    page_b64 = b64_jpg(im, 82); overlay_b64 = b64_jpg(vis, 85)
    ens_label = "+".join(cfg.primary_ensemble)
    html = ["<!doctype html><html><head><meta charset='utf-8'><title>" + SRC.name + " 字体识别报告</title>",
            "<style>body{font-family:system-ui,'Microsoft YaHei',sans-serif;margin:16px;background:#f5f5f5;color:#111}",
            "h1{font-size:20px} .wrap{display:flex;gap:16px;align-items:flex-start} .page{flex:0 0 620px} .page img{width:100%;border:1px solid #999}",
            ".tbl{flex:1} table{border-collapse:collapse;width:100%;background:#fff;font-size:13px} td,th{border:1px solid #ccc;padding:4px 6px;vertical-align:top}",
            "th{background:#eee} .k{color:#c00;font-weight:600} .a{color:#0057c2;font-weight:600} .strip img{height:34px;margin:1px;border:1px solid #ddd;background:#fff}",
            ".small{color:#666;font-size:12px}</style></head><body>",
            f"<h1>字体识别报告 · {SRC.name}</h1>",
            f"<p class='small'>流程：字形连通域→列分组→CharSpot 校验并逐字识别（拆字）→ aligned_desp 96×96 → 汉字：{ens_label} 概率集成（只用汉字字框，w=字框尺寸×CharSpot 分数）；假名：{cfg.kana_model['name']} 原型检索 + 同页字体栈上下文。红框=汉字框，蓝框=假名框，绿框=CharSpot 切出的单字框。</p>",
            "<div class='wrap'><div class='page'><h3>检测与标注（原图叠加）</h3>",
            f"<img src='data:image/jpeg;base64,{overlay_b64}'/></div><div class='tbl'><h3>逐框结果</h3>",
            "<table><tr><th>#</th><th>类型</th><th>CharSpot 识别文本</th><th>字体 top-1</th><th>top-3</th><th>各模型 top-1</th><th>拆字条</th></tr>"]
    for b in bubbles:
        strip = []
        for c in b["chars"]:
            if c.get("canvas_idx") is not None:
                gim = Image.fromarray(255 - c["canvas"])
                strip.append(f"<img src='data:image/png;base64,{b64_png(gim)}' title='{c['char']} score={c['score']:.2f}'/>")
            else:
                strip.append(f"<span class='small'>[{c['char']}]</span>")
        if b["mode"] == "kanji":
            kr = b["kanji_result"]; t1 = kr["ensemble_v31_kanjiw"][0]
            top3 = "、".join(f"{x['postscript']}({x['p']*100:.0f}%)" for x in kr["ensemble_v31_kanjiw"][:3])
            votes = " / ".join(f"{m}:{kr['per_model_top1'][m]}" for m in model_names)
            html.append(f"<tr><td>B{b['id']}</td><td class='k'>汉字框</td><td>{b['text']}</td><td class='k'>{t1['postscript']} ({t1['p']*100:.1f}%)</td><td>{top3}</td><td class='small'>{votes}<br/>ref: {kr['ensemble_v31_dualw'][0]['postscript']}</td><td class='strip'>{''.join(strip)}</td></tr>")
        elif b["mode"] == "kana":
            kr = b["kana_result"]; t1 = kr["page_ctx_top3"][0]
            top3 = "、".join(f"{x['postscript']}({x['score']:.2f})" for x in kr["page_ctx_top3"])
            iso = "、".join(f"{x['postscript']}({x['sim']:.2f})" for x in kr["isolated_top3"])
            html.append(f"<tr><td>B{b['id']}</td><td class='a'>假名框</td><td>{b['text']}</td><td class='a'>{t1['postscript']}</td><td>{top3}</td><td class='small'>孤立检索: {iso}<br/>解析: {kr['resolved_by']}</td><td class='strip'>{''.join(strip)}</td></tr>")
        else:
            html.append(f"<tr><td>B{b['id']}</td><td>符号</td><td>{b['text']}</td><td>—</td><td>—</td><td class='small'>仅标点/符号</td><td class='strip'>{''.join(strip)}</td></tr>")
    html.append("</table></div></div>")
    html.append("<h3>原图</h3><div class='page'><img src='data:image/jpeg;base64," + page_b64 + "'/></div></body></html>")
    (OUT / "report.html").write_text("\n".join(html), encoding="utf-8")

    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if k not in ("canvas",)}
        if isinstance(o, list): return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return float(o)
        return o
    def release_path(p):
        # Never persist an absolute local path in the shared result file.
        try:
            return Path(p).resolve().relative_to(cfg.root.resolve()).as_posix()
        except ValueError:
            return Path(p).name
    (OUT / "result.json").write_text(json.dumps(clean({
        "page": release_path(SRC), "config": {"path": release_path(cfg.path), "version": cfg.data.get("config_version")},
        "models": {"kanji": model_names, "primary_ensemble": cfg.primary_ensemble, "reference_ensemble": cfg.reference_ensemble,
                   "kana": cfg.kana_model["name"], "font_list": cfg.font_list.name},
        "bubbles": bubbles}), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "report.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    main(a.src, a.out, a.config)
