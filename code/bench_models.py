"""Benchmark model size & inference speed: V3.1, kana_r1, dual (A), kanji-only (B) and combos.

Measures: params, checkpoint MB, GPU latency per glyph (batch 256 & batch 1, fp16 autocast, fp32),
CPU latency per glyph (batch 1, fp32, 8 threads).
Output: review_output/dual_eval/model_bench.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(HERE))
from model_v3 import build_model  # noqa: E402
from model_dual import build_dual  # noqa: E402

OUT = PROJ / "review_output" / "dual_eval"
CKPTS = {
    "v31_w48": (HERE / "models_v3" / "v3_1_p0_ft" / "best_model.pt", "single93"),
    "kana_r1_w48": (HERE / "models_kana" / "kana_r1" / "best_model.pt", "single115"),
    "dual_w32": (HERE / "models_dual" / "dual_w32_r1" / "best_model.pt", "dual"),
    "kanji_w32": (HERE / "models_kanji" / "kanji_w32_r1" / "best_model.pt", "single93"),
    "kanji_w40": (HERE / "models_kanji" / "kanji_w40_r1" / "best_model.pt", "single93"),
    "kana_w32": (HERE / "models_kana" / "kana_w32_r1" / "best_model.pt", "single115"),
}


def load_any(path: Path, kind: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if kind == "dual":
        m = build_dual(ck["model_config"], len(ck["font_names"]), len(ck["kana_classes"]))
    else:
        n = len(ck["font_names"]) if "font_names" in ck else len(ck.get("kana_classes", []))
        m = build_model(ck["model_config"], n)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m, ck


def time_fn(fn, iters, warmup=10):
    for _ in range(warmup): fn()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "model_bench.json")
    args = ap.parse_args()
    res = {}
    torch.set_num_threads(8)
    for name, (path, kind) in CKPTS.items():
        if not path.exists():
            print("skip (missing)", name, path, flush=True); continue
        m, ck = load_any(path, kind)
        params = sum(p.numel() for p in m.parameters())
        mb = path.stat().st_size / 1e6
        entry = {"ckpt": str(path), "params": params, "file_mb": round(mb, 2), "epoch": int(ck.get("epoch", 0))}
        # GPU fp16 / fp32, batch 256 and 1
        m = m.cuda().eval()
        xb = torch.randn(256, 1, 96, 96, device="cuda"); x1 = xb[:1]
        def run_batch():
            with torch.autocast("cuda", dtype=torch.float16):
                with torch.no_grad(): m(xb)
        def run_one():
            with torch.autocast("cuda", dtype=torch.float16):
                with torch.no_grad(): m(x1)
        def run_batch32():
            with torch.no_grad(): m(xb)
        tb = time_fn(run_batch, 100)
        t1 = time_fn(run_one, 100)
        tb32 = time_fn(run_batch32, 100)
        entry["gpu_fp16_batch256_ms"] = round(tb * 1000, 2)
        entry["gpu_fp16_ms_per_glyph"] = round(tb * 1000 / 256, 4)
        entry["gpu_fp16_batch1_ms"] = round(t1 * 1000, 2)
        entry["gpu_fp32_batch256_ms"] = round(tb32 * 1000, 2)
        entry["gpu_fp32_ms_per_glyph"] = round(tb32 * 1000 / 256, 4)
        # CPU batch 1 fp32
        mc = m.cpu().eval(); xc = x1.cpu()
        def run_cpu():
            with torch.no_grad(): mc(xc)
        tc = time_fn(run_cpu, 30, warmup=5)
        entry["cpu_fp32_batch1_ms"] = round(tc * 1000, 2)
        res[name] = entry
        print(f"{name:12s} params {params:9,d} file {mb:5.1f}MB | GPU fp16 256: {entry['gpu_fp16_batch256_ms']:6.2f}ms ({entry['gpu_fp16_ms_per_glyph']:.3f} ms/glyph) | batch1 {entry['gpu_fp16_batch1_ms']:5.2f}ms | fp32 256: {entry['gpu_fp32_batch256_ms']:6.2f}ms | CPU b1 {entry['cpu_fp32_batch1_ms']:6.2f}ms", flush=True)
    # combos
    def get(n): return res.get(n, {}).get("params")
    combos = {}
    if get("v31_w48") and get("kana_r1_w48"):
        combos["current_v31+kana_r1"] = get("v31_w48") + get("kana_r1_w48")
    if get("dual_w32"):
        combos["A_dual_w32"] = get("dual_w32")
    if get("kanji_w32") and get("kana_r1_w48"):
        combos["B_kanji_w32+kana_r1"] = get("kanji_w32") + get("kana_r1_w48")
    if get("kanji_w32") and get("kana_w32"):
        combos["B_kanji_w32+kana_w32"] = get("kanji_w32") + get("kana_w32")
    if get("kanji_w40") and get("kana_r1_w48"):
        combos["B_kanji_w40+kana_r1"] = get("kanji_w40") + get("kana_r1_w48")
    res["_combo_params"] = combos
    print("combo params:", combos, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
