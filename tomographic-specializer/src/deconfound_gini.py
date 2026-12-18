#!/usr/bin/env python3
"""Metric-basis deconfounding of the expert Gini ramp across the NVFP4->MXFP8
format boundary (layers 19->20).

Computes identical continuous dequantized relative Frobenius norm (rel_frob)
on NVFP4 layers 0, 10, 18, 19 (w2_weight) vs MXFP8 layers 20, 21, 22, 23
(w2_weight), using exact FP4 E2M1 and OCP FP8 E4M3FN lookup tables with
E8M0 shared-exponent dequantization. This places all layers on the same
continuous measurement basis, removing the bounded-binary vs continuous
confound that produced an apparent discontinuity.

Usage:
  python3 deconfound_gini.py --base <base.safetensors> --post <post.safetensors> \
      [--report <discovery_report.json>]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np

# Exact FP4 E2M1 LUT (16 codes: sign bit 3, exp bits 2:1, mant bit 0)
FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Exact OCP FP8 E4M3FN LUT
FP8_LUT = np.zeros(256, dtype=np.float32)
for _c in range(256):
    _s, _e, _m = (_c >> 7) & 1, (_c >> 3) & 0xF, _c & 7
    if _e == 15 and _m == 7:
        _v = np.nan
    elif _e == 0:
        _v = (_m / 8.0) * (2.0 ** -6)
    else:
        _v = (1.0 + _m / 8.0) * (2.0 ** (_e - 7))
    FP8_LUT[_c] = -_v if (_s and not np.isnan(_v)) else _v


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1) / n)


def read_arr(f, data_off, hdr, name):
    info = hdr[name]
    s0, s1 = info["data_offsets"]
    f.seek(data_off + s0)
    dt = np.uint8 if info["dtype"] in ("U8", "F8_E4M3") else np.float32
    return np.frombuffer(f.read(s1 - s0), dtype=dt).reshape(info["shape"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Base model safetensors path")
    parser.add_argument("--post", required=True, help="Post-training safetensors path")
    parser.add_argument("--report", default=None,
                        help="Optional discovery report JSON for raw Gini comparison")
    args = parser.parse_args()

    conc = None
    if args.report:
        with open(args.report) as f:
            rep = json.loads(f.read())
        conc = rep["scan1_expert_census"]["concentration"]

    with open(args.base, "rb") as fb, open(args.post, "rb") as fp:
        hlen = struct.unpack("<Q", fb.read(8))[0]
        hdr = json.loads(fb.read(hlen))
        data_off = 8 + hlen
        print("LAYER FMT    DEQ_RF_MEAN  DEQ_GINI  TOP10/BOT10  ORIG_RAW_GINI")
        for L in [0, 10, 18, 19]:
            wn = f"model.llm.layers.{L}.mlp.experts.w2_weight"
            sn = f"model.llm.layers.{L}.mlp.experts.w2_weight_scale"
            gn = next((k for k in hdr if f"layers.{L}.mlp.experts.w2" in k
                       and ("scale_2" in k or "global" in k or "amax" in k)), None)
            wb = read_arr(fb, data_off, hdr, wn)
            wp = read_arr(fp, data_off, hdr, wn)
            sb = read_arr(fb, data_off, hdr, sn)
            sp = read_arr(fp, data_off, hdr, sn)
            gb = read_arr(fb, data_off, hdr, gn) if gn else np.ones(wb.shape[0], dtype=np.float32)
            gp = read_arr(fp, data_off, hdr, gn) if gn else np.ones(wp.shape[0], dtype=np.float32)
            rfs = []
            for e in range(wb.shape[0]):
                b_lo = FP4_LUT[wb[e] & 0xF]
                b_hi = FP4_LUT[(wb[e] >> 4) & 0xF]
                p_lo = FP4_LUT[wp[e] & 0xF]
                p_hi = FP4_LUT[(wp[e] >> 4) & 0xF]
                b_f = np.stack([b_lo, b_hi], axis=-1).reshape(wb.shape[1], sb.shape[2], 16)
                p_f = np.stack([p_lo, p_hi], axis=-1).reshape(wp.shape[1], sp.shape[2], 16)
                b_d = b_f * FP8_LUT[sb[e]][..., None] * float(gb[e] if gb.ndim == 1 else gb.flat[0])
                p_d = p_f * FP8_LUT[sp[e]][..., None] * float(gp[e] if gp.ndim == 1 else gp.flat[0])
                nb = float(np.linalg.norm(b_d))
                rfs.append(float(np.linalg.norm(p_d - b_d) / nb) if nb > 0 else 0.0)
            rfs = np.array(rfs)
            s = np.sort(rfs)
            raw = f"{conc[f'layer_{L}']['gini']:.5f}" if conc else "n/a"
            print(f"L{L:2d}   NVFP4  {rfs.mean():.5f}      {gini(rfs):.5f}   "
                  f"{s[-13:].mean()/s[:13].mean():.4f}       {raw}")
        for L in [20, 21, 22, 23]:
            wn = f"model.llm.layers.{L}.mlp.experts.w2_weight"
            sn = f"model.llm.layers.{L}.mlp.experts.w2_weight_scale"
            wb = read_arr(fb, data_off, hdr, wn)
            wp = read_arr(fp, data_off, hdr, wn)
            sb = read_arr(fb, data_off, hdr, sn)
            sp = read_arr(fp, data_off, hdr, sn)
            rfs = []
            for e in range(wb.shape[0]):
                b_f = FP8_LUT[wb[e]].reshape(wb.shape[1], sb.shape[2], -1)
                p_f = FP8_LUT[wp[e]].reshape(wp.shape[1], sp.shape[2], -1)
                b_s = np.exp2(sb[e].astype(np.float32) - 127.0)[..., None]
                p_s = np.exp2(sp[e].astype(np.float32) - 127.0)[..., None]
                b_d = b_f * b_s
                p_d = p_f * p_s
                nb = float(np.linalg.norm(b_d))
                rfs.append(float(np.linalg.norm(p_d - b_d) / nb) if nb > 0 else 0.0)
            rfs = np.array(rfs)
            s = np.sort(rfs)
            raw = f"{conc[f'layer_{L}']['gini']:.5f}" if conc else "n/a"
            print(f"L{L:2d}   MXFP8  {rfs.mean():.5f}      {gini(rfs):.5f}   "
                  f"{s[-13:].mean()/s[:13].mean():.4f}       {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
