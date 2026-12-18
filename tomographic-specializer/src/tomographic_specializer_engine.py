#!/usr/bin/env python3
"""Direction 1 Open Receipt-Audited Tomographic Specializer Engine.

Fuses Model Specializer's state-gated, group-disjoint, receipt-audited loop
(Processor -> Researcher -> Coder -> Fail-Closed Auditor) with byte-aligned
diff mapping across the full 1,244-tensor manifold of
thinkingmachines/Inkling-2-Mini-Base vs thinkingmachines/Inkling-2-Mini.

Zero-copy mmap streaming, one tensor slice at a time. Group-disjoint
discovery/validation splits enforced at layer, expert, and token granularity.

Usage:
  --base <path> --post <path> --tokenizer <path> --out-dir <dir>
  --self-test   (synthetic byte-aligned mini-twin with planted structure)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import struct
import sys
from typing import Any

import numpy as np

SEED = 42
EXPECTED_TENSOR_COUNT = 1244
DISCOVERY_LAYERS = list(range(0, 24, 2))
VALIDATION_LAYERS = list(range(1, 24, 2))
DISCOVERY_EXPERTS = list(range(0, 64))
VALIDATION_EXPERTS = list(range(64, 128))
NVFP4_LAYERS = list(range(0, 20))
MXFP8_LAYERS = list(range(20, 24))
CONTROLLER_LAYERS = list(range(6, 18))
VISION_LAYERS = list(range(0, 23))
HADAMARD_BLOCK = 256
PCWSC_LAMBDAS = [1.0, 10.0, 100.0]
PERMUTATION_COUNT = 1000
HOLM_ALPHA = 0.05


class AuditError(Exception):
    """Raised when a hard gate fails. Fail-closed: stop immediately."""


def require(condition: bool, message: str) -> None:
    """Replace bare assert with explicit fail-closed check."""
    if not condition:
        raise AuditError(message)


_DTYPE_NP = {
    "BF16": np.dtype(np.uint16),
    "F32": np.dtype(np.float32),
    "F16": np.dtype(np.float16),
    "F8_E4M3": np.dtype(np.uint8),
    "U8": np.dtype(np.uint8),
    "I64": np.dtype(np.int64),
    "I32": np.dtype(np.int32),
}


class SafeTensorFile:
    """Zero-copy mmap reader for safetensors. One tensor slice at a time."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        header_size = struct.unpack("<Q", self._mm[:8])[0]
        self._header_size = header_size
        self._data_base = 8 + header_size
        raw_header = self._mm[8:8 + header_size]
        self.header: dict[str, Any] = json.loads(raw_header.decode("utf-8"))
        self.tensor_names = sorted(
            k for k in self.header.keys() if k != "__metadata__"
        )

    def close(self) -> None:
        self._mm.close()
        self._file.close()

    def __enter__(self) -> "SafeTensorFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def sha256(self) -> str:
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def get_raw_bytes(self, name: str) -> memoryview:
        info = self.header[name]
        start, end = info["data_offsets"]
        abs_start = self._data_base + start
        abs_end = self._data_base + end
        return memoryview(self._mm)[abs_start:abs_end]

    def get_array(self, name: str) -> np.ndarray:
        info = self.header[name]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        np_dtype = _DTYPE_NP[dtype_str]
        buf = self.get_raw_bytes(name)
        arr = np.frombuffer(buf, dtype=np_dtype)
        return arr.reshape(shape)

    def get_float32(self, name: str) -> np.ndarray:
        info = self.header[name]
        dtype_str = info["dtype"]
        raw = self.get_array(name)
        if dtype_str == "F32":
            return raw.astype(np.float32)
        if dtype_str == "BF16":
            return bf16_to_float32(raw)
        if dtype_str == "F16":
            return raw.astype(np.float32)
        if dtype_str == "F8_E4M3":
            return fp8_e4m3_to_float32(raw)
        if dtype_str == "U8":
            return raw.astype(np.float32)
        raise AuditError(f"Unsupported dtype {dtype_str} for float32 conversion")


def bf16_to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert BF16 (stored as uint16) to float32."""
    u32 = arr.astype(np.uint32) << 16
    return u32.view(np.float32)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry OCP FP8 E4M3FN -> float32 lookup table.

    OCP E4M3FN (Finite, No Infinities): 1 sign bit, 4 exponent bits (bias 7),
    3 mantissa bits. ONLY exp=15, mant=7 (0x7F, 0xFF) is NaN; exp=15, mant=0..6
    are finite normal values 256.0..448.0.
    """
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = (code >> 7) & 0x1
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0xF and mant == 0x7:
            val = np.nan
        elif exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[code] = -val if (sign == 1 and not np.isnan(val)) else val
    return lut


_FP8_E4M3FN_LUT: np.ndarray = _build_fp8_e4m3fn_lut()


def fp8_e4m3_to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert OCP F8_E4M3FN (stored as uint8) to float32 via exact 256-entry LUT."""
    return _FP8_E4M3FN_LUT[arr.astype(np.uint8, copy=False)]


def e8m0_to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert E8M0 scale (stored as uint8) to float32: 2^(u8 - 127)."""
    return np.exp2(arr.astype(np.float32) - 127.0)


def unpack_nvfp4_nibbles(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack NVFP4: each byte holds 2 FP4 values (low nibble, high nibble)."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    return low, high


def fp4_e2m1_to_float32(nibbles: np.ndarray) -> np.ndarray:
    """Convert FP4 E2M1 nibbles (uint8, values 0-15) to float32."""
    n = nibbles.astype(np.uint8)
    sign = (n >> 3) & 0x1
    exp = (n >> 1) & 0x3
    mant = n & 0x1

    result = np.zeros(n.shape, dtype=np.float32)

    normal = (exp != 0)
    if np.any(normal):
        e = exp[normal].astype(np.float32) - 1.0
        m = 1.0 + mant[normal].astype(np.float32) * 0.5
        result[normal] = np.exp2(e) * m

    subnormal = (exp == 0)
    if np.any(subnormal):
        result[subnormal] = mant[subnormal].astype(np.float32) * 0.5 * np.exp2(-1.0)

    result = np.where(sign == 1, -result, result)
    return result


# ---------------------------------------------------------------------------
# Statistical utilities (deterministic, seed=42)
# ---------------------------------------------------------------------------

def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    res = spearmanr(x, y)
    return float(res.statistic) if not np.isnan(res.statistic) else 0.0


def spearman_permutation_p(
    x: np.ndarray, y: np.ndarray, n_perm: int = PERMUTATION_COUNT, seed: int = SEED
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    observed = spearman_rho(x, y)
    count = 0
    n = len(x)
    for _ in range(n_perm):
        perm = rng.permutation(n)
        null_rho = spearman_rho(x, y[perm])
        if abs(null_rho) >= abs(observed):
            count += 1
    p = (count + 1) / (n_perm + 1)
    return observed, p


def kruskal_wallis(*groups: np.ndarray) -> tuple[float, float]:
    from scipy.stats import kruskal
    res = kruskal(*groups)
    return float(res.statistic), float(res.pvalue)


def mann_whitney(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.stats import mannwhitneyu
    res = mannwhitneyu(x, y, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def holm_bonferroni(pvalues: list[float], alpha: float = HOLM_ALPHA) -> list[bool]:
    n = len(pvalues)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    reject = [False] * n
    for rank, (idx, p) in enumerate(indexed):
        adjusted_alpha = alpha / (n - rank)
        if p <= adjusted_alpha:
            reject[idx] = True
        else:
            break
    return reject


def gini_coefficient(x: np.ndarray) -> float:
    x = np.sort(np.abs(x.flatten()))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cumsum = np.cumsum(x)
    return float((n + 1 - 2 * cumsum.sum() / cumsum[-1]) / n)


def skewness(x: np.ndarray) -> float:
    x = x.flatten().astype(np.float64)
    n = len(x)
    if n < 3:
        return 0.0
    mean = x.mean()
    std = x.std()
    if std == 0:
        return 0.0
    return float(((x - mean) ** 3).mean() / std ** 3)


def excess_kurtosis(x: np.ndarray) -> float:
    x = x.flatten().astype(np.float64)
    n = len(x)
    if n < 4:
        return 0.0
    mean = x.mean()
    std = x.std()
    if std == 0:
        return 0.0
    return float(((x - mean) ** 4).mean() / std ** 4 - 3.0)


def ks_distance_to_normal(x: np.ndarray) -> float:
    from scipy.stats import kstest
    x = x.flatten().astype(np.float64)
    if len(x) < 2:
        return 0.0
    std = x.std()
    if std == 0:
        return 0.0
    z = (x - x.mean()) / std
    res = kstest(z, "norm")
    return float(res.statistic)


# ---------------------------------------------------------------------------
# FWHT (Fast Walsh-Hadamard Transform)
# ---------------------------------------------------------------------------

def fwht_1d(x: np.ndarray) -> np.ndarray:
    """In-place Fast Walsh-Hadamard Transform on 1-D power-of-2 array."""
    x = x.copy()
    n = len(x)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[j]
                b = x[j + h]
                x[j] = a + b
                x[j + h] = a - b
        h *= 2
    return x


def hadamard_tail_metrics(x: np.ndarray, block_size: int = HADAMARD_BLOCK) -> dict:
    """Compute Hadamard Gaussian tail metrics on power-of-2 blocks."""
    x = np.asarray(x, dtype=np.float64).flatten()
    n = len(x)
    n_blocks = n // block_size
    if n_blocks == 0:
        return {"excess_kurtosis": 0.0, "max_to_rms_ratio": 0.0,
                "ks_distance": 0.0, "n_blocks": 0}

    trimmed = x[:n_blocks * block_size]
    blocks = trimmed.reshape(n_blocks, block_size)

    transformed = np.zeros_like(blocks)
    for i in range(n_blocks):
        transformed[i] = fwht_1d(blocks[i])

    transformed = transformed / math.sqrt(block_size)
    flat = transformed.flatten()

    ek = excess_kurtosis(flat)
    rms = np.sqrt(np.mean(flat ** 2))
    max_val = np.max(np.abs(flat))
    expected_max = rms * math.sqrt(2.0 * math.log(block_size))
    max_to_rms = max_val / expected_max if expected_max > 0 else 0.0
    ks = ks_distance_to_normal(flat)

    return {
        "excess_kurtosis": ek,
        "max_to_rms_ratio": float(max_to_rms),
        "ks_distance": ks,
        "n_blocks": int(n_blocks),
    }


# ---------------------------------------------------------------------------
# Matrix diff metrics
# ---------------------------------------------------------------------------

def compute_diff_metrics(
    w_base: np.ndarray, w_post: np.ndarray, tag_1d: bool = True
) -> dict:
    """Compute rel_frob, cos_sim, L2_delta, effective rank for a tensor pair.

    For ndim < 2, effective rank is NOT computed (tagged as vector_1d).
    """
    b = w_base.astype(np.float64).flatten()
    p = w_post.astype(np.float64).flatten()

    diff = p - b
    l2_delta = float(np.linalg.norm(diff))
    norm_b = float(np.linalg.norm(b))
    norm_p = float(np.linalg.norm(p))
    rel_frob = l2_delta / norm_b if norm_b > 0 else 0.0

    dot = float(np.dot(b, p))
    denom = norm_b * norm_p
    cos_sim = dot / denom if denom > 0 else 0.0

    result = {
        "rel_frob": rel_frob,
        "l2_delta": l2_delta,
        "cos_sim": cos_sim,
        "norm_base": norm_b,
        "norm_post": norm_p,
        "ndim": int(w_base.ndim),
        "shape": list(w_base.shape),
    }

    if w_base.ndim >= 2:
        M = w_base.astype(np.float64)
        if M.ndim > 2:
            M = M.reshape(M.shape[0], -1)
        try:
            sv = np.linalg.svd(M, compute_uv=False)
            sv_sq = sv ** 2
            total = sv_sq.sum()
            if total > 0:
                pr = total ** 2 / (sv_sq ** 2).sum()
                min_dim = min(M.shape)
                result["effective_rank_pr"] = float(pr)
                result["pr_over_min"] = float(pr / min_dim) if min_dim > 0 else 0.0
                result["top1_energy"] = float(sv_sq[0] / total) if len(sv_sq) > 0 else 0.0
                result["rank_tag"] = "matrix_2d"
            else:
                result["rank_tag"] = "zero_matrix"
        except np.linalg.LinAlgError:
            result["rank_tag"] = "svd_failed"
    elif tag_1d:
        result["rank_tag"] = "vector_1d"

    return result


def pcwsc_resolvent_trace(delta_w: np.ndarray, lambdas: list[float]) -> dict:
    """PC-WSC / Faddeev-LeVerrier resolvent trace invariants.

    R(lambda) = (1/d) * tr((I + lambda * S)^{-1})
    where S = dW^T dW / ||dW||_F^2
    """
    dW = delta_w.astype(np.float64)
    if dW.ndim > 2:
        dW = dW.reshape(dW.shape[0], -1)
    if dW.ndim == 1:
        dW = dW.reshape(1, -1)

    fro_sq = float((dW ** 2).sum())
    if fro_sq == 0:
        return {str(lam): 1.0 for lam in lambdas}

    m, n = dW.shape
    if m <= n:
        G = dW @ dW.T / fro_sq
    else:
        G = dW.T @ dW / fro_sq

    try:
        eigvals = np.linalg.eigvalsh(G)
    except np.linalg.LinAlgError:
        return {str(lam): 1.0 for lam in lambdas}

    d = max(m, n)
    result = {}
    for lam in lambdas:
        trace = float(np.sum(1.0 / (1.0 + lam * eigvals)))
        n_zero = d - len(eigvals)
        trace += n_zero
        result[str(lam)] = trace / d
    return result


def p537_energy_spectrum(delta_w: np.ndarray, n_bands: int = 8) -> dict:
    """P537 layer-wise energy spectrum: singular value energy distribution."""
    dW = delta_w.astype(np.float64)
    if dW.ndim > 2:
        dW = dW.reshape(dW.shape[0], -1)
    if dW.ndim == 1:
        dW = dW.reshape(1, -1)

    try:
        sv = np.linalg.svd(dW, compute_uv=False)
    except np.linalg.LinAlgError:
        return {"bands": [0.0] * n_bands, "spectral_norm": 0.0}

    sv_sq = sv ** 2
    total = sv_sq.sum()
    if total == 0:
        return {"bands": [0.0] * n_bands, "spectral_norm": 0.0}

    n_sv = len(sv_sq)
    band_energy = []
    for b in range(n_bands):
        start = b * n_sv // n_bands
        end = (b + 1) * n_sv // n_bands
        if start >= end:
            band_energy.append(0.0)
        else:
            band_energy.append(float(sv_sq[start:end].sum() / total))

    return {
        "bands": band_energy,
        "spectral_norm": float(sv[0]) if len(sv) > 0 else 0.0,
        "n_singular_values": int(n_sv),
    }


# ---------------------------------------------------------------------------
# Token classification
# ---------------------------------------------------------------------------

def classify_token(token_str: str, token_id: int) -> str:
    """Classify a token into deterministic buckets."""
    if token_id < 256:
        return "special/control"
    s = token_str
    if not s:
        return "special/control"
    if all(c in " \t\n\r" for c in s):
        return "whitespace/formatting"
    math_chars = set("+-*/=<>()[]{}#$%^&@~_|`\\")
    if any(c in math_chars for c in s):
        return "math/LaTeX/symbols"
    code_chars = set("{}[]();,.<>+-*/=%!&|?~@#")
    if any(c in code_chars for c in s) and len(s) <= 4:
        return "code/syntax"
    if all(c.isdigit() for c in s):
        return "digits"
    if any(ord(c) > 127 for c in s):
        return "non-ASCII/multilingual"
    if all(c.isalpha() or c in "'-" for c in s):
        return "ASCII English words"
    return "code/syntax"


# ---------------------------------------------------------------------------
# Discovery/Validation fold assignment
# ---------------------------------------------------------------------------

def layer_fold(layer_idx: int) -> str:
    return "discovery" if layer_idx % 2 == 0 else "validation"


def expert_fold(expert_idx: int) -> str:
    return "discovery" if expert_idx < 64 else "validation"


def token_fold(token_id: int) -> str:
    return "discovery" if token_id % 2 == 0 else "validation"


# ---------------------------------------------------------------------------
# Scan 1: 3,072-Expert Specialization Census
# ---------------------------------------------------------------------------

def scan_expert_census(
    base: SafeTensorFile, post: SafeTensorFile, report: dict
) -> None:
    """Scan 1: Per-expert metrics across all experts x layers."""
    census = {"nvfp4_layers": {}, "mxfp8_layers": {}, "router_alignment": {},
              "f32_layers": {}, "concentration": {}}

    # Detect which layers have which expert format
    for name in base.tensor_names:
        if ".mlp.experts.w13_weight" in name and "scale" not in name and "amax" not in name:
            parts = name.split(".")
            idx = parts.index("layers")
            layer = int(parts[idx + 1])
            dtype = base.header[name]["dtype"]
            fold = layer_fold(layer)
            layer_key = f"layer_{layer}"

            if dtype == "U8":
                metrics = _scan_nvfp4_layer(base, post, layer)
                census["nvfp4_layers"][layer_key] = {"fold": fold, "per_expert": metrics}
            elif dtype == "F8_E4M3":
                metrics = _scan_mxfp8_layer(base, post, layer)
                census["mxfp8_layers"][layer_key] = {"fold": fold, "per_expert": metrics}
            elif dtype == "F32":
                metrics = _scan_f32_expert_layer(base, post, layer)
                census["f32_layers"][layer_key] = {"fold": fold, "per_expert": metrics}

            router_metric = _scan_router_alignment(base, post, layer, metrics)
            census["router_alignment"][layer_key] = router_metric

    census["concentration"] = _compute_expert_concentration(census)
    report["scan1_expert_census"] = census


def _scan_nvfp4_layer(base: SafeTensorFile, post: SafeTensorFile, layer: int) -> list[dict]:
    """Per-expert NVFP4 metrics: nibble flip rate, byte flip rate, scale metrics."""
    prefix = f"model.llm.layers.{layer}.mlp.experts"

    w13_base = base.get_array(f"{prefix}.w13_weight")
    w13_post = post.get_array(f"{prefix}.w13_weight")
    w13_scale_base = base.get_array(f"{prefix}.w13_weight_scale")
    w13_scale_post = post.get_array(f"{prefix}.w13_weight_scale")
    w2_base = base.get_array(f"{prefix}.w2_weight")
    w2_post = post.get_array(f"{prefix}.w2_weight")
    w2_scale_base = base.get_array(f"{prefix}.w2_weight_scale")
    w2_scale_post = post.get_array(f"{prefix}.w2_weight_scale")

    n_experts = w13_base.shape[0]
    per_expert = []

    for e in range(n_experts):
        b13 = w13_base[e]
        p13 = w13_post[e]
        byte_flip_rate_13 = float((b13 != p13).mean())

        b13_lo, b13_hi = unpack_nvfp4_nibbles(b13)
        p13_lo, p13_hi = unpack_nvfp4_nibbles(p13)
        nibble_diff_13 = int((b13_lo != p13_lo).sum() + (b13_hi != p13_hi).sum())
        total_nibbles_13 = b13_lo.size + b13_hi.size
        nibble_flip_rate_13 = float(nibble_diff_13 / total_nibbles_13) if total_nibbles_13 > 0 else 0.0

        s13_b = w13_scale_base[e]
        s13_p = w13_scale_post[e]
        scale_changed_13 = float((s13_b != s13_p).mean())

        s13_b_f32 = fp8_e4m3_to_float32(s13_b)
        s13_p_f32 = fp8_e4m3_to_float32(s13_p)
        scale_norm_b = np.linalg.norm(s13_b_f32)
        scale_rel_l2_13 = float(np.linalg.norm(s13_p_f32 - s13_b_f32) / scale_norm_b) if scale_norm_b > 0 else 0.0

        b2 = w2_base[e]
        p2 = w2_post[e]
        byte_flip_rate_2 = float((b2 != p2).mean())
        b2_lo, b2_hi = unpack_nvfp4_nibbles(b2)
        p2_lo, p2_hi = unpack_nvfp4_nibbles(p2)
        nibble_diff_2 = int((b2_lo != p2_lo).sum() + (b2_hi != p2_hi).sum())
        total_nibbles_2 = b2_lo.size + b2_hi.size
        nibble_flip_rate_2 = float(nibble_diff_2 / total_nibbles_2) if total_nibbles_2 > 0 else 0.0

        s2_b = w2_scale_base[e]
        s2_p = w2_scale_post[e]
        scale_changed_2 = float((s2_b != s2_p).mean())
        s2_b_f32 = fp8_e4m3_to_float32(s2_b)
        s2_p_f32 = fp8_e4m3_to_float32(s2_p)
        scale_norm_b2 = np.linalg.norm(s2_b_f32)
        scale_rel_l2_2 = float(np.linalg.norm(s2_p_f32 - s2_b_f32) / scale_norm_b2) if scale_norm_b2 > 0 else 0.0

        per_expert.append({
            "expert": e,
            "fold": expert_fold(e),
            "w13_nibble_flip_rate": nibble_flip_rate_13,
            "w13_byte_flip_rate": byte_flip_rate_13,
            "w13_scale_changed_rate": scale_changed_13,
            "w13_scale_rel_l2": scale_rel_l2_13,
            "w2_nibble_flip_rate": nibble_flip_rate_2,
            "w2_byte_flip_rate": byte_flip_rate_2,
            "w2_scale_changed_rate": scale_changed_2,
            "w2_scale_rel_l2": scale_rel_l2_2,
            "combined_shift": nibble_flip_rate_13 + nibble_flip_rate_2,
        })

    return per_expert


def _scan_mxfp8_layer(base: SafeTensorFile, post: SafeTensorFile, layer: int) -> list[dict]:
    """Per-expert MXFP8 metrics: FP8 byte flip, dequantized rel_frob/cos_sim, E8M0 scale."""
    prefix = f"model.llm.layers.{layer}.mlp.experts"

    w13_base = base.get_array(f"{prefix}.w13_weight")
    w13_post = post.get_array(f"{prefix}.w13_weight")
    w13_scale_base = base.get_array(f"{prefix}.w13_weight_scale")
    w13_scale_post = post.get_array(f"{prefix}.w13_weight_scale")
    w2_base = base.get_array(f"{prefix}.w2_weight")
    w2_post = post.get_array(f"{prefix}.w2_weight")
    w2_scale_base = base.get_array(f"{prefix}.w2_weight_scale")
    w2_scale_post = post.get_array(f"{prefix}.w2_weight_scale")

    n_experts = w13_base.shape[0]
    per_expert = []

    for e in range(n_experts):
        b13 = w13_base[e]
        p13 = w13_post[e]
        byte_flip_13 = float((b13 != p13).mean())

        b13_f32 = fp8_e4m3_to_float32(b13)
        p13_f32 = fp8_e4m3_to_float32(p13)
        s13_b = e8m0_to_float32(w13_scale_base[e])
        s13_p = e8m0_to_float32(w13_scale_post[e])

        # Determine block size from shape ratio
        n_scale_cols = s13_b.shape[-1]
        n_weight_cols = b13_f32.shape[-1]
        block_size = n_weight_cols // n_scale_cols if n_scale_cols > 0 else 32

        s13_b_full = np.repeat(s13_b, block_size, axis=-1)
        s13_p_full = np.repeat(s13_p, block_size, axis=-1)

        # Trim to match
        min_cols = min(s13_b_full.shape[-1], b13_f32.shape[-1])
        b13_deq = b13_f32[..., :min_cols] * s13_b_full[..., :min_cols]
        p13_deq = p13_f32[..., :min_cols] * s13_p_full[..., :min_cols]

        diff13 = p13_deq - b13_deq
        norm_b13 = np.linalg.norm(b13_deq)
        rel_frob_13 = float(np.linalg.norm(diff13) / norm_b13) if norm_b13 > 0 else 0.0
        dot13 = float((b13_deq * p13_deq).sum())
        denom13 = norm_b13 * np.linalg.norm(p13_deq)
        cos_sim_13 = dot13 / denom13 if denom13 > 0 else 0.0

        scale_changed_13 = float((w13_scale_base[e] != w13_scale_post[e]).mean())

        b2 = w2_base[e]
        p2 = w2_post[e]
        byte_flip_2 = float((b2 != p2).mean())

        b2_f32 = fp8_e4m3_to_float32(b2)
        p2_f32 = fp8_e4m3_to_float32(p2)
        s2_b = e8m0_to_float32(w2_scale_base[e])
        s2_p = e8m0_to_float32(w2_scale_post[e])

        n_scale_cols2 = s2_b.shape[-1]
        n_weight_cols2 = b2_f32.shape[-1]
        block_size2 = n_weight_cols2 // n_scale_cols2 if n_scale_cols2 > 0 else 32

        s2_b_full = np.repeat(s2_b, block_size2, axis=-1)
        s2_p_full = np.repeat(s2_p, block_size2, axis=-1)
        min_cols2 = min(s2_b_full.shape[-1], b2_f32.shape[-1])
        b2_deq = b2_f32[..., :min_cols2] * s2_b_full[..., :min_cols2]
        p2_deq = p2_f32[..., :min_cols2] * s2_p_full[..., :min_cols2]

        diff2 = p2_deq - b2_deq
        norm_b2 = np.linalg.norm(b2_deq)
        rel_frob_2 = float(np.linalg.norm(diff2) / norm_b2) if norm_b2 > 0 else 0.0
        dot2 = float((b2_deq * p2_deq).sum())
        denom2 = norm_b2 * np.linalg.norm(p2_deq)
        cos_sim_2 = dot2 / denom2 if denom2 > 0 else 0.0

        scale_changed_2 = float((w2_scale_base[e] != w2_scale_post[e]).mean())

        per_expert.append({
            "expert": e,
            "fold": expert_fold(e),
            "w13_fp8_byte_flip_rate": byte_flip_13,
            "w13_rel_frob": rel_frob_13,
            "w13_cos_sim": cos_sim_13,
            "w13_e8m0_scale_changed_rate": scale_changed_13,
            "w2_fp8_byte_flip_rate": byte_flip_2,
            "w2_rel_frob": rel_frob_2,
            "w2_cos_sim": cos_sim_2,
            "w2_e8m0_scale_changed_rate": scale_changed_2,
            "combined_shift": rel_frob_13 + rel_frob_2,
        })

    return per_expert


def _scan_f32_expert_layer(base: SafeTensorFile, post: SafeTensorFile, layer: int) -> list[dict]:
    """Per-expert F32 metrics (for synthetic self-test)."""
    prefix = f"model.llm.layers.{layer}.mlp.experts"

    w13_base = base.get_float32(f"{prefix}.w13_weight")
    w13_post = post.get_float32(f"{prefix}.w13_weight")
    w2_base = base.get_float32(f"{prefix}.w2_weight")
    w2_post = post.get_float32(f"{prefix}.w2_weight")

    n_experts = w13_base.shape[0]
    per_expert = []

    for e in range(n_experts):
        b13 = w13_base[e].flatten()
        p13 = w13_post[e].flatten()
        diff13 = p13 - b13
        norm_b13 = np.linalg.norm(b13)
        rel_frob_13 = float(np.linalg.norm(diff13) / norm_b13) if norm_b13 > 0 else 0.0

        b2 = w2_base[e].flatten()
        p2 = w2_post[e].flatten()
        diff2 = p2 - b2
        norm_b2 = np.linalg.norm(b2)
        rel_frob_2 = float(np.linalg.norm(diff2) / norm_b2) if norm_b2 > 0 else 0.0

        per_expert.append({
            "expert": e,
            "fold": expert_fold(e),
            "w13_rel_frob": rel_frob_13,
            "w2_rel_frob": rel_frob_2,
            "combined_shift": rel_frob_13 + rel_frob_2,
        })

    return per_expert


def _scan_router_alignment(
    base: SafeTensorFile, post: SafeTensorFile, layer: int, expert_metrics: list[dict]
) -> dict:
    """Spearman rho + permutation p: expert weight shift vs router row shift."""
    gate_name = f"model.llm.layers.{layer}.mlp.gate.weight"
    if gate_name not in base.header:
        return {"layer": layer, "fold": layer_fold(layer), "error": "no gate.weight"}

    gate_base = base.get_float32(gate_name)
    gate_post = post.get_float32(gate_name)

    router_shifts = np.linalg.norm(gate_post - gate_base, axis=1)
    expert_shifts = np.array([m["combined_shift"] for m in expert_metrics])

    n = min(len(router_shifts), len(expert_shifts))
    router_shifts = router_shifts[:n]
    expert_shifts = expert_shifts[:n]

    disc_mask = np.array([expert_fold(e) == "discovery" for e in range(n)])
    val_mask = ~disc_mask

    result = {"layer": layer, "fold": layer_fold(layer)}

    for fold_name, mask in [("discovery", disc_mask), ("validation", val_mask)]:
        x = expert_shifts[mask]
        y = router_shifts[mask]
        if len(x) >= 3:
            rho, p = spearman_permutation_p(x, y)
            result[f"spearman_rho_{fold_name}"] = rho
            result[f"permutation_p_{fold_name}"] = p
        else:
            result[f"spearman_rho_{fold_name}"] = 0.0
            result[f"permutation_p_{fold_name}"] = 1.0

    return result


def _compute_expert_concentration(census: dict) -> dict:
    """Gini, top/bottom 10% ratio, skewness across experts per layer."""
    concentration = {}

    all_layers = {}
    all_layers.update(census.get("nvfp4_layers", {}))
    all_layers.update(census.get("mxfp8_layers", {}))
    all_layers.update(census.get("f32_layers", {}))

    for layer_key, layer_data in all_layers.items():
        per_expert = layer_data["per_expert"]
        shifts = np.array([m["combined_shift"] for m in per_expert])

        gini = gini_coefficient(shifts)
        skew = skewness(shifts)

        sorted_shifts = np.sort(shifts)
        n = len(sorted_shifts)
        top_10_pct = sorted_shifts[int(n * 0.9):]
        bot_10_pct = sorted_shifts[:max(1, int(n * 0.1))]
        top_mean = top_10_pct.mean() if len(top_10_pct) > 0 else 0.0
        bot_mean = bot_10_pct.mean() if len(bot_10_pct) > 0 else 0.0
        ratio = top_mean / bot_mean if bot_mean > 0 else 0.0

        concentration[layer_key] = {
            "gini": gini,
            "skewness": skew,
            "top10_bot10_ratio": float(ratio),
            "fold": layer_data["fold"],
        }

    return concentration


# ---------------------------------------------------------------------------
# Scan 2: Vocabulary Surgical X-Ray
# ---------------------------------------------------------------------------

def scan_vocabulary_xray(
    base: SafeTensorFile,
    post: SafeTensorFile,
    tokenizer_path: str | None,
    report: dict,
) -> None:
    """Scan 2: Per-token rel_frob, L2_delta, cos_sim for embed + unembed."""
    xray = {}

    for name, key in [("model.llm.embed.weight", "embed_tokens"),
                      ("model.llm.unembed.weight", "lm_head")]:
        if name not in base.header:
            continue

        w_base = base.get_float32(name)
        w_post = post.get_float32(name)
        n_tokens = w_base.shape[0]

        diff = w_post - w_base
        l2_per_row = np.linalg.norm(diff, axis=1)
        norm_base_per_row = np.linalg.norm(w_base, axis=1)
        norm_post_per_row = np.linalg.norm(w_post, axis=1)

        rel_frob_per_row = np.where(
            norm_base_per_row > 0, l2_per_row / norm_base_per_row, 0.0
        )

        dot_per_row = (w_base * w_post).sum(axis=1)
        denom = norm_base_per_row * norm_post_per_row
        cos_per_row = np.where(denom > 0, dot_per_row / denom, 0.0)

        top50_idx = np.argsort(rel_frob_per_row)[-50:][::-1]
        bot50_idx = np.argsort(rel_frob_per_row)[:50]

        token_classes = _classify_all_tokens(n_tokens, tokenizer_path)

        class_stats = {}
        for cls in set(token_classes.values()):
            mask = np.array([token_classes.get(i, "unknown") == cls for i in range(n_tokens)])
            if mask.sum() > 0:
                class_stats[cls] = {
                    "count": int(mask.sum()),
                    "mean_rel_frob": float(rel_frob_per_row[mask].mean()),
                    "median_rel_frob": float(np.median(rel_frob_per_row[mask])),
                }

        even_mask = np.arange(n_tokens) % 2 == 0
        odd_mask = ~even_mask

        class_groups_disc = []
        for cls in sorted(set(token_classes.values())):
            mask = np.array([token_classes.get(i, "unknown") == cls for i in range(n_tokens)])
            mask = mask & even_mask
            if mask.sum() > 0:
                class_groups_disc.append(rel_frob_per_row[mask])

        kw_stat, kw_p = (0.0, 1.0)
        if len(class_groups_disc) >= 2:
            kw_stat, kw_p = kruskal_wallis(*class_groups_disc)

        mw_stat, mw_p = (0.0, 1.0)
        ascii_mask = np.array([token_classes.get(i, "") == "ASCII English words" for i in range(n_tokens)]) & even_mask
        nonascii_mask = np.array([token_classes.get(i, "") == "non-ASCII/multilingual" for i in range(n_tokens)]) & even_mask
        if ascii_mask.sum() > 0 and nonascii_mask.sum() > 0:
            mw_stat, mw_p = mann_whitney(
                rel_frob_per_row[ascii_mask], rel_frob_per_row[nonascii_mask]
            )

        class_groups_val = []
        for cls in sorted(set(token_classes.values())):
            mask = np.array([token_classes.get(i, "unknown") == cls for i in range(n_tokens)])
            mask = mask & odd_mask
            if mask.sum() > 0:
                class_groups_val.append(rel_frob_per_row[mask])

        kw_stat_val, kw_p_val = (0.0, 1.0)
        if len(class_groups_val) >= 2:
            kw_stat_val, kw_p_val = kruskal_wallis(*class_groups_val)

        xray[key] = {
            "n_tokens": int(n_tokens),
            "top50_indices": [int(i) for i in top50_idx],
            "top50_rel_frob": [float(v) for v in rel_frob_per_row[top50_idx]],
            "bottom50_indices": [int(i) for i in bot50_idx],
            "bottom50_rel_frob": [float(v) for v in rel_frob_per_row[bot50_idx]],
            "class_stats": class_stats,
            "kruskal_wallis_discovery": {"statistic": kw_stat, "pvalue": kw_p},
            "kruskal_wallis_validation": {"statistic": kw_stat_val, "pvalue": kw_p_val},
            "mann_whitney_ascii_vs_nonascii_discovery": {"statistic": mw_stat, "pvalue": mw_p},
            "mean_rel_frob_discovery": float(rel_frob_per_row[even_mask].mean()),
            "mean_rel_frob_validation": float(rel_frob_per_row[odd_mask].mean()),
        }

        subsample = np.arange(0, n_tokens, max(1, n_tokens // 500))
        xray[key]["_subsample_rel_frob"] = [float(v) for v in rel_frob_per_row[subsample]]

    if "_subsample_rel_frob" in xray.get("embed_tokens", {}) and \
       "_subsample_rel_frob" in xray.get("lm_head", {}):
        emb = np.array(xray["embed_tokens"]["_subsample_rel_frob"])
        lm = np.array(xray["lm_head"]["_subsample_rel_frob"])
        min_len = min(len(emb), len(lm))
        if min_len >= 3:
            rho, p = spearman_permutation_p(emb[:min_len], lm[:min_len])
            xray["embed_vs_lm_head_correlation"] = {
                "spearman_rho": rho,
                "permutation_p": p,
            }

    for key in list(xray.keys()):
        if isinstance(xray[key], dict):
            xray[key].pop("_subsample_rel_frob", None)

    report["scan2_vocabulary_xray"] = xray


def _classify_all_tokens(n_tokens: int, tokenizer_path: str | None) -> dict[int, str]:
    result = {}
    id_to_token = {}

    if tokenizer_path and os.path.exists(tokenizer_path):
        try:
            with open(tokenizer_path) as f:
                tok_data = json.load(f)
            vocab = tok_data.get("model", {}).get("vocab", {})
            for token_str, tid in vocab.items():
                id_to_token[tid] = token_str
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    for i in range(n_tokens):
        token_str = id_to_token.get(i, "")
        result[i] = classify_token(token_str, i)
    return result


# ---------------------------------------------------------------------------
# Scan 3: Vision Encoder + Multimodal Projector Audit
# ---------------------------------------------------------------------------

def scan_vision_audit(base: SafeTensorFile, post: SafeTensorFile, report: dict) -> None:
    """Scan 3: Diff every vision tower layer + projector."""
    vision = {"layers": {}, "embeddings": {}, "projector": {}, "group_summary": {}}

    vision_layer_ids = set()
    for name in base.tensor_names:
        if "visual.backbone.layers." in name:
            parts = name.split(".")
            idx = parts.index("layers")
            vision_layer_ids.add(int(parts[idx + 1]))

    for layer in sorted(vision_layer_ids):
        fold = layer_fold(layer)
        prefix = f"model.visual.backbone.layers.{layer}"
        layer_metrics = {}

        for name in base.tensor_names:
            if name.startswith(prefix + "."):
                short = name[len(prefix) + 1:]
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                metrics = compute_diff_metrics(w_b, w_p)
                metrics["fold"] = fold
                layer_metrics[short] = metrics

        vision["layers"][f"layer_{layer}"] = {"fold": fold, "tensors": layer_metrics}

    for name in base.tensor_names:
        if "visual.backbone.embeddings" in name:
            short = name.replace("model.visual.backbone.embeddings.", "")
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)
            vision["embeddings"][short] = compute_diff_metrics(w_b, w_p)

    for name in base.tensor_names:
        if "visual.proj" in name:
            short = name.replace("model.visual.", "")
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)
            vision["projector"][short] = compute_diff_metrics(w_b, w_p)

    group_shifts = {"vision_early": [], "vision_late": [], "projector": [], "llm_core": []}
    n_vision = len(vision_layer_ids)
    early_cutoff = n_vision // 3

    for layer in sorted(vision_layer_ids):
        prefix = f"model.visual.backbone.layers.{layer}"
        group = "vision_early" if layer < early_cutoff else "vision_late"
        for name in base.tensor_names:
            if name.startswith(prefix + "."):
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                m = compute_diff_metrics(w_b, w_p)
                group_shifts[group].append(m["rel_frob"])

    for name in base.tensor_names:
        if "visual.proj" in name:
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)
            m = compute_diff_metrics(w_b, w_p)
            group_shifts["projector"].append(m["rel_frob"])

    llm_layer_ids = set()
    for name in base.tensor_names:
        if "llm.layers." in name:
            parts = name.split(".")
            idx = parts.index("layers")
            llm_layer_ids.add(int(parts[idx + 1]))

    for layer in sorted(llm_layer_ids)[:4]:
        for proj in ["wq_du", "wk_dv", "wv_dv", "wo_ud"]:
            name = f"model.llm.layers.{layer}.attn.{proj}.weight"
            if name in base.header:
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                m = compute_diff_metrics(w_b, w_p)
                group_shifts["llm_core"].append(m["rel_frob"])

    for group, shifts in group_shifts.items():
        if shifts:
            vision["group_summary"][group] = {
                "mean_rel_frob": float(np.mean(shifts)),
                "median_rel_frob": float(np.median(shifts)),
                "max_rel_frob": float(np.max(shifts)),
                "count": len(shifts),
            }

    report["scan3_vision_audit"] = vision


# ---------------------------------------------------------------------------
# Scan 4: LLM Core + Loop Controllers + PC-WSC/P537
# ---------------------------------------------------------------------------

def scan_llm_core(base: SafeTensorFile, post: SafeTensorFile, report: dict) -> None:
    """Scan 4: All LLM layers' attention, controllers, routers, norms + PC-WSC/P537."""
    llm = {"layers": {}, "attn_res": {}, "cross_pass": {}, "laws": {}}

    llm_layer_ids = set()
    for name in base.tensor_names:
        if "llm.layers." in name:
            parts = name.split(".")
            idx = parts.index("layers")
            llm_layer_ids.add(int(parts[idx + 1]))

    for layer in sorted(llm_layer_ids):
        fold = layer_fold(layer)
        prefix = f"model.llm.layers.{layer}"
        layer_data = {"fold": fold, "attention": {}, "norms": {}, "router": {},
                       "controllers": {}, "pcwsc": {}, "p537": {}}

        for proj in ["wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn"]:
            name = f"{prefix}.attn.{proj}.weight"
            if name in base.header:
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                m = compute_diff_metrics(w_b, w_p)
                layer_data["attention"][proj] = m

                delta = w_p.astype(np.float64) - w_b.astype(np.float64)
                layer_data["pcwsc"][proj] = pcwsc_resolvent_trace(delta, PCWSC_LAMBDAS)
                layer_data["p537"][proj] = p537_energy_spectrum(delta)

        for norm_name in ["attn_norm.weight", "mlp_norm.weight",
                           "q_input_norm.weight", "k_input_norm.weight",
                           "v_input_norm.weight"]:
            name = f"{prefix}.{norm_name}"
            if name in base.header:
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                layer_data["norms"][norm_name] = compute_diff_metrics(w_b, w_p)

        for rname in ["mlp.gate.weight", "mlp.gate.bias"]:
            name = f"{prefix}.{rname}"
            if name in base.header:
                w_b = base.get_float32(name)
                w_p = post.get_float32(name)
                layer_data["router"][rname] = compute_diff_metrics(w_b, w_p)

        # Loop controllers
        for channel in ["attn", "k", "v", "mlp"]:
            for ctrl_type in ["down", "forget", "gain"]:
                name = f"{prefix}.controllers.{channel}.{ctrl_type}_weight"
                if name in base.header:
                    w_b = base.get_float32(name)
                    w_p = post.get_float32(name)
                    m = compute_diff_metrics(w_b, w_p)
                    key = f"{channel}.{ctrl_type}"
                    layer_data["controllers"][key] = m

                    if ctrl_type in ["forget", "gain"] and w_b.ndim >= 2:
                        M_b = w_b.astype(np.float64)
                        M_p = w_p.astype(np.float64)
                        if M_b.ndim > 2:
                            M_b = M_b.reshape(M_b.shape[0], -1)
                            M_p = M_p.reshape(M_p.shape[0], -1)
                        try:
                            sv_b = np.linalg.svd(M_b, compute_uv=False)
                            sv_p = np.linalg.svd(M_p, compute_uv=False)
                            m["spectral_norm_base"] = float(sv_b[0]) if len(sv_b) > 0 else 0.0
                            m["spectral_norm_post"] = float(sv_p[0]) if len(sv_p) > 0 else 0.0
                            m["spectral_norm_delta"] = m["spectral_norm_post"] - m["spectral_norm_base"]
                        except np.linalg.LinAlgError:
                            pass

                        delta = w_p.astype(np.float64) - w_b.astype(np.float64)
                        m["pcwsc"] = pcwsc_resolvent_trace(delta, PCWSC_LAMBDAS)
                        m["p537"] = p537_energy_spectrum(delta)

        llm["layers"][f"layer_{layer}"] = layer_data

    for name in base.tensor_names:
        if "attn_res" in name:
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)
            llm["attn_res"][name] = compute_diff_metrics(w_b, w_p)

    for name in base.tensor_names:
        if "middle_cycle_cross_pass" in name:
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)
            llm["cross_pass"][name] = compute_diff_metrics(w_b, w_p)

    llm["laws"] = _verify_laws(llm, sorted(llm_layer_ids))
    report["scan4_llm_core"] = llm


def _verify_laws(llm: dict, llm_layer_ids: list[int]) -> dict:
    """Verify discovered laws on Discovery (even) -> Validation (odd) replication."""
    laws = {}

    disc_layers = [l for l in llm_layer_ids if l % 2 == 0]
    val_layers = [l for l in llm_layer_ids if l % 2 == 1]

    # Certified ordering: Q > K > O > V
    for fold_name, layers in [("discovery", disc_layers), ("validation", val_layers)]:
        q_shifts, k_shifts, o_shifts, v_shifts = [], [], [], []
        for layer in layers:
            ld = llm["layers"].get(f"layer_{layer}", {})
            attn = ld.get("attention", {})
            if "wq_du" in attn:
                q_shifts.append(attn["wq_du"]["rel_frob"])
            if "wk_dv" in attn:
                k_shifts.append(attn["wk_dv"]["rel_frob"])
            if "wo_ud" in attn:
                o_shifts.append(attn["wo_ud"]["rel_frob"])
            if "wv_dv" in attn:
                v_shifts.append(attn["wv_dv"]["rel_frob"])

        if q_shifts and k_shifts and o_shifts and v_shifts:
            q_mean = float(np.mean(q_shifts))
            k_mean = float(np.mean(k_shifts))
            o_mean = float(np.mean(o_shifts))
            v_mean = float(np.mean(v_shifts))
            laws[f"Q>K>O>V_{fold_name}"] = {
                "q_mean": q_mean, "k_mean": k_mean,
                "o_mean": o_mean, "v_mean": v_mean,
                "holds": bool(q_mean > k_mean > o_mean > v_mean),
            }

    # Certified ordering: forget > gain > down
    for fold_name, layers in [("discovery", disc_layers), ("validation", val_layers)]:
        forget_shifts, gain_shifts, down_shifts = [], [], []
        for layer in layers:
            ld = llm["layers"].get(f"layer_{layer}", {})
            ctrls = ld.get("controllers", {})
            for key, m in ctrls.items():
                if ".forget" in key:
                    forget_shifts.append(m["rel_frob"])
                elif ".gain" in key:
                    gain_shifts.append(m["rel_frob"])
                elif ".down" in key:
                    down_shifts.append(m["rel_frob"])

        if forget_shifts and gain_shifts and down_shifts:
            f_mean = float(np.mean(forget_shifts))
            g_mean = float(np.mean(gain_shifts))
            d_mean = float(np.mean(down_shifts))
            laws[f"forget>gain>down_{fold_name}"] = {
                "forget_mean": f_mean, "gain_mean": g_mean,
                "down_mean": d_mean,
                "holds": bool(f_mean > g_mean > d_mean),
            }

    # Certified ordering: router early > late
    n_layers = len(llm_layer_ids)
    third = max(1, n_layers // 3)
    for fold_name, layers in [("discovery", disc_layers), ("validation", val_layers)]:
        early = [l for l in layers if l < third]
        late = [l for l in layers if l >= n_layers - third]
        early_shifts, late_shifts = [], []
        for layer in early:
            ld = llm["layers"].get(f"layer_{layer}", {})
            if "mlp.gate.weight" in ld.get("router", {}):
                early_shifts.append(ld["router"]["mlp.gate.weight"]["rel_frob"])
        for layer in late:
            ld = llm["layers"].get(f"layer_{layer}", {})
            if "mlp.gate.weight" in ld.get("router", {}):
                late_shifts.append(ld["router"]["mlp.gate.weight"]["rel_frob"])

        if early_shifts and late_shifts:
            e_mean = float(np.mean(early_shifts))
            l_mean = float(np.mean(late_shifts))
            laws[f"router_early>late_{fold_name}"] = {
                "early_mean": e_mean, "late_mean": l_mean,
                "holds": bool(e_mean > l_mean),
            }

    return laws


# ---------------------------------------------------------------------------
# Scan 5: Hadamard Gaussian Tail Audit
# ---------------------------------------------------------------------------

def scan_hadamard_tail(base: SafeTensorFile, post: SafeTensorFile, report: dict) -> None:
    """Scan 5: FWHT-based Gaussian tail metrics on sampled rows, base vs post."""
    hadamard = {"attention_bf16": {}, "expert_dequantized": {}}
    rng = np.random.default_rng(SEED)

    llm_layer_ids = set()
    for name in base.tensor_names:
        if "llm.layers." in name:
            parts = name.split(".")
            idx = parts.index("layers")
            llm_layer_ids.add(int(parts[idx + 1]))

    # Sample attention weights
    for layer in sorted(llm_layer_ids):
        fold = layer_fold(layer)
        name = f"model.llm.layers.{layer}.attn.wq_du.weight"
        if name in base.header:
            w_b = base.get_float32(name)
            w_p = post.get_float32(name)

            n_rows = w_b.shape[0]
            sample_idx = rng.choice(n_rows, size=min(64, n_rows), replace=False)

            base_metrics = hadamard_tail_metrics(w_b[sample_idx].flatten())
            post_metrics = hadamard_tail_metrics(w_p[sample_idx].flatten())

            hadamard["attention_bf16"][f"layer_{layer}"] = {
                "fold": fold,
                "base": base_metrics,
                "post": post_metrics,
                "delta_excess_kurtosis": post_metrics["excess_kurtosis"] - base_metrics["excess_kurtosis"],
                "delta_max_to_rms": post_metrics["max_to_rms_ratio"] - base_metrics["max_to_rms_ratio"],
                "delta_ks": post_metrics["ks_distance"] - base_metrics["ks_distance"],
            }

    # Sample expert weights (F32 for synthetic, dequantized for real)
    for name in base.tensor_names:
        if ".mlp.experts.w13_weight" in name and "scale" not in name and "amax" not in name:
            parts = name.split(".")
            idx = parts.index("layers")
            layer = int(parts[idx + 1])
            fold = layer_fold(layer)
            dtype = base.header[name]["dtype"]

            if dtype in ("F32", "F8_E4M3"):
                n_experts = base.header[name]["shape"][0]
                sample_experts = rng.choice(n_experts, size=min(4, n_experts), replace=False)
                scale_name = name + "_scale"
                has_e8m0_scale = (dtype == "F8_E4M3") and (scale_name in base.header)

                for e in sample_experts:
                    if dtype == "F32":
                        b_flat = base.get_array(name)[int(e)].astype(np.float32).flatten()
                        p_flat = post.get_array(name)[int(e)].astype(np.float32).flatten()
                    else:
                        b_raw = fp8_e4m3_to_float32(base.get_array(name)[int(e)])
                        p_raw = fp8_e4m3_to_float32(post.get_array(name)[int(e)])
                        if has_e8m0_scale:
                            sb = e8m0_to_float32(base.get_array(scale_name)[int(e)])
                            sp = e8m0_to_float32(post.get_array(scale_name)[int(e)])
                            grp = b_raw.shape[-1] // sb.shape[-1]
                            b_flat = (b_raw.reshape(*b_raw.shape[:-1], sb.shape[-1], grp) * sb[..., None]).flatten()
                            p_flat = (p_raw.reshape(*p_raw.shape[:-1], sp.shape[-1], grp) * sp[..., None]).flatten()
                        else:
                            b_flat = b_raw.flatten()
                            p_flat = p_raw.flatten()
                    sample_size = min(len(b_flat), HADAMARD_BLOCK * 64)
                    idx_sample = rng.choice(len(b_flat), size=sample_size, replace=False)

                    base_m = hadamard_tail_metrics(b_flat[idx_sample])
                    post_m = hadamard_tail_metrics(p_flat[idx_sample])

                    key = f"layer_{layer}_expert_{int(e)}"
                    hadamard["expert_dequantized"][key] = {
                        "fold": fold,
                        "expert_fold": expert_fold(int(e)),
                        "dtype": dtype,
                        "base": base_m,
                        "post": post_m,
                        "delta_excess_kurtosis": post_m["excess_kurtosis"] - base_m["excess_kurtosis"],
                    }

    report["scan5_hadamard_tail"] = hadamard


# ---------------------------------------------------------------------------
# Self-test: synthetic byte-aligned mini-twin with planted structure
# ---------------------------------------------------------------------------

def build_synthetic_twin(out_dir: str) -> tuple[str, str, str]:
    """Build synthetic base/post safetensors + tokenizer with planted structure.

    Planted artifacts:
    - Expert specialization: experts 0-3 shifted heavily, others minimally
    - 1-D vector artifact: embed_tokens row 42 has a large planted delta
    - Q>K>O>V ordering in attention projections
    - forget>gain>down in controllers
    - Router alignment: experts with most shift have most router shift
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    base_path = os.path.join(out_dir, "synthetic_base.safetensors")
    post_path = os.path.join(out_dir, "synthetic_post.safetensors")
    tok_path = os.path.join(out_dir, "synthetic_tokenizer.json")

    N_LAYERS = 4
    N_VISION = 3
    N_EXPERTS = 8
    D_MODEL = 64
    D_FF = 128
    VOCAB = 256
    VISION_D = 32

    base_tensors = {}
    post_tensors = {}

    def add_pair(name, shape, dtype, base_val, post_val):
        base_tensors[name] = {"dtype": dtype, "shape": shape, "data": base_val}
        post_tensors[name] = {"dtype": dtype, "shape": shape, "data": post_val}

    # --- Embed + Unembed (with planted 1-D vector artifact at row 42) ---
    embed_base = rng.standard_normal((VOCAB, D_MODEL)).astype(np.float32) * 0.02
    embed_post = embed_base.copy()
    for tid in range(0, 20, 2):
        embed_post[tid] += rng.standard_normal(D_MODEL).astype(np.float32) * 0.5
    embed_post[42] += rng.standard_normal(D_MODEL).astype(np.float32) * 2.0
    add_pair("model.llm.embed.weight", [VOCAB, D_MODEL], "F32", embed_base, embed_post)

    unembed_base = rng.standard_normal((VOCAB, D_MODEL)).astype(np.float32) * 0.02
    unembed_post = unembed_base.copy()
    for tid in range(0, 20, 2):
        unembed_post[tid] += rng.standard_normal(D_MODEL).astype(np.float32) * 0.3
    add_pair("model.llm.unembed.weight", [VOCAB, D_MODEL], "F32", unembed_base, unembed_post)

    add_pair("model.llm.embed_norm.weight", [D_MODEL], "F32",
             np.ones(D_MODEL, dtype=np.float32),
             np.ones(D_MODEL, dtype=np.float32) + 0.01)
    add_pair("model.llm.norm.weight", [D_MODEL], "F32",
             np.ones(D_MODEL, dtype=np.float32),
             np.ones(D_MODEL, dtype=np.float32) + 0.01)

    # --- LLM Layers ---
    for layer in range(N_LAYERS):
        prefix = f"model.llm.layers.{layer}"
        is_discovery = layer % 2 == 0
        shift_mult = 1.0 if is_discovery else 0.3

        q_base = rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.02
        q_post = q_base + rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.10 * shift_mult
        add_pair(f"{prefix}.attn.wq_du.weight", [D_MODEL, D_MODEL], "F32", q_base, q_post)

        k_base = rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.02
        k_post = k_base + rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.07 * shift_mult
        add_pair(f"{prefix}.attn.wk_dv.weight", [D_MODEL, D_MODEL], "F32", k_base, k_post)

        v_base = rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.02
        v_post = v_base + rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.03 * shift_mult
        add_pair(f"{prefix}.attn.wv_dv.weight", [D_MODEL, D_MODEL], "F32", v_base, v_post)

        o_base = rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.02
        o_post = o_base + rng.standard_normal((D_MODEL, D_MODEL)).astype(np.float32) * 0.05 * shift_mult
        add_pair(f"{prefix}.attn.wo_ud.weight", [D_MODEL, D_MODEL], "F32", o_base, o_post)

        add_pair(f"{prefix}.attn_norm.weight", [D_MODEL], "F32",
                 np.ones(D_MODEL, dtype=np.float32),
                 np.ones(D_MODEL, dtype=np.float32) + 0.001 * shift_mult)
        add_pair(f"{prefix}.mlp_norm.weight", [D_MODEL], "F32",
                 np.ones(D_MODEL, dtype=np.float32),
                 np.ones(D_MODEL, dtype=np.float32) + 0.001 * shift_mult)

        gate_base = rng.standard_normal((N_EXPERTS, D_MODEL)).astype(np.float32) * 0.02
        gate_post = gate_base.copy()
        for e in range(4):
            gate_post[e] += rng.standard_normal(D_MODEL).astype(np.float32) * 0.2 * shift_mult
        add_pair(f"{prefix}.mlp.gate.weight", [N_EXPERTS, D_MODEL], "F32", gate_base, gate_post)
        add_pair(f"{prefix}.mlp.gate.bias", [N_EXPERTS], "F32",
                 np.zeros(N_EXPERTS, dtype=np.float32),
                 np.zeros(N_EXPERTS, dtype=np.float32) + 0.01 * shift_mult)

        w13_base = rng.standard_normal((N_EXPERTS, D_MODEL, D_FF)).astype(np.float32) * 0.02
        w13_post = w13_base.copy()
        for e in range(4):
            w13_post[e] += rng.standard_normal((D_MODEL, D_FF)).astype(np.float32) * 0.3 * shift_mult
        add_pair(f"{prefix}.mlp.experts.w13_weight", [N_EXPERTS, D_MODEL, D_FF], "F32", w13_base, w13_post)

        w2_base = rng.standard_normal((N_EXPERTS, D_FF, D_MODEL)).astype(np.float32) * 0.02
        w2_post = w2_base.copy()
        for e in range(4):
            w2_post[e] += rng.standard_normal((D_FF, D_MODEL)).astype(np.float32) * 0.2 * shift_mult
        add_pair(f"{prefix}.mlp.experts.w2_weight", [N_EXPERTS, D_FF, D_MODEL], "F32", w2_base, w2_post)

        if layer >= 2:
            for channel in ["attn", "k", "v", "mlp"]:
                f_base = rng.standard_normal((D_MODEL, 16)).astype(np.float32) * 0.02
                f_post = f_base + rng.standard_normal((D_MODEL, 16)).astype(np.float32) * 0.15 * shift_mult
                add_pair(f"{prefix}.controllers.{channel}.forget_weight", [D_MODEL, 16], "F32", f_base, f_post)

                g_base = rng.standard_normal((D_MODEL, 16)).astype(np.float32) * 0.02
                g_post = g_base + rng.standard_normal((D_MODEL, 16)).astype(np.float32) * 0.10 * shift_mult
                add_pair(f"{prefix}.controllers.{channel}.gain_weight", [D_MODEL, 16], "F32", g_base, g_post)

                d_base = rng.standard_normal((16, D_MODEL * 2)).astype(np.float32) * 0.02
                d_post = d_base + rng.standard_normal((16, D_MODEL * 2)).astype(np.float32) * 0.05 * shift_mult
                add_pair(f"{prefix}.controllers.{channel}.down_weight", [16, D_MODEL * 2], "F32", d_base, d_post)

    # --- attn_res ---
    for i in range(N_LAYERS):
        add_pair(f"model.llm.attn_res.attn_queries.{i}", [D_MODEL], "F32",
                 rng.standard_normal(D_MODEL).astype(np.float32) * 0.02,
                 rng.standard_normal(D_MODEL).astype(np.float32) * 0.02)
        add_pair(f"model.llm.attn_res.mlp_queries.{i}", [D_MODEL], "F32",
                 rng.standard_normal(D_MODEL).astype(np.float32) * 0.02,
                 rng.standard_normal(D_MODEL).astype(np.float32) * 0.02)
    add_pair("model.llm.attn_res.output_query", [D_MODEL], "F32",
             rng.standard_normal(D_MODEL).astype(np.float32) * 0.02,
             rng.standard_normal(D_MODEL).astype(np.float32) * 0.02)

    # --- cross_pass ---
    add_pair("model.llm.middle_cycle_cross_pass_queries", [N_LAYERS, D_MODEL], "F32",
             rng.standard_normal((N_LAYERS, D_MODEL)).astype(np.float32) * 0.02,
             rng.standard_normal((N_LAYERS, D_MODEL)).astype(np.float32) * 0.02)
    add_pair("model.llm.middle_cycle_cross_pass_kv_queries", [N_LAYERS, D_MODEL], "F32",
             rng.standard_normal((N_LAYERS, D_MODEL)).astype(np.float32) * 0.02,
             rng.standard_normal((N_LAYERS, D_MODEL)).astype(np.float32) * 0.02)

    # --- Vision ---
    add_pair("model.visual.backbone.embeddings.class_embedding", [VISION_D], "F32",
             rng.standard_normal(VISION_D).astype(np.float32) * 0.02,
             rng.standard_normal(VISION_D).astype(np.float32) * 0.02)
    add_pair("model.visual.backbone.embeddings.patch_embedding.weight", [VISION_D, 48], "F32",
             rng.standard_normal((VISION_D, 48)).astype(np.float32) * 0.02,
             rng.standard_normal((VISION_D, 48)).astype(np.float32) * 0.02)
    add_pair("model.visual.backbone.embeddings.position_embedding", [VISION_D, VISION_D], "F32",
             rng.standard_normal((VISION_D, VISION_D)).astype(np.float32) * 0.02,
             rng.standard_normal((VISION_D, VISION_D)).astype(np.float32) * 0.02)

    for vlayer in range(N_VISION):
        vprefix = f"model.visual.backbone.layers.{vlayer}"
        vshift = 1.0 if vlayer < 2 else 0.1

        for ln in ["ln_1", "ln_2"]:
            add_pair(f"{vprefix}.{ln}.weight", [VISION_D], "F32",
                     np.ones(VISION_D, dtype=np.float32),
                     np.ones(VISION_D, dtype=np.float32) + 0.001 * vshift)
            add_pair(f"{vprefix}.{ln}.bias", [VISION_D], "F32",
                     np.zeros(VISION_D, dtype=np.float32),
                     np.zeros(VISION_D, dtype=np.float32))

        for ls in ["ls_1", "ls_2"]:
            add_pair(f"{vprefix}.{ls}.gamma", [VISION_D], "F32",
                     np.ones(VISION_D, dtype=np.float32) * 0.1,
                     np.ones(VISION_D, dtype=np.float32) * 0.1)

        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            w_base = rng.standard_normal((VISION_D, VISION_D)).astype(np.float32) * 0.02
            w_post = w_base + rng.standard_normal((VISION_D, VISION_D)).astype(np.float32) * 0.05 * vshift
            add_pair(f"{vprefix}.self_attn.{proj}.weight", [VISION_D, VISION_D], "F32", w_base, w_post)
            add_pair(f"{vprefix}.self_attn.{proj}.bias", [VISION_D], "F32",
                     np.zeros(VISION_D, dtype=np.float32),
                     np.zeros(VISION_D, dtype=np.float32))

        cfc_base = rng.standard_normal((VISION_D * 2, VISION_D)).astype(np.float32) * 0.02
        cfc_post = cfc_base + rng.standard_normal((VISION_D * 2, VISION_D)).astype(np.float32) * 0.05 * vshift
        add_pair(f"{vprefix}.mlp.c_fc.weight", [VISION_D * 2, VISION_D], "F32", cfc_base, cfc_post)
        add_pair(f"{vprefix}.mlp.c_fc.bias", [VISION_D * 2], "F32",
                 np.zeros(VISION_D * 2, dtype=np.float32),
                 np.zeros(VISION_D * 2, dtype=np.float32))

        cproj_base = rng.standard_normal((VISION_D, VISION_D * 2)).astype(np.float32) * 0.02
        cproj_post = cproj_base + rng.standard_normal((VISION_D, VISION_D * 2)).astype(np.float32) * 0.05 * vshift
        add_pair(f"{vprefix}.mlp.c_proj.weight", [VISION_D, VISION_D * 2], "F32", cproj_base, cproj_post)
        add_pair(f"{vprefix}.mlp.c_proj.bias", [VISION_D], "F32",
                 np.zeros(VISION_D, dtype=np.float32),
                 np.zeros(VISION_D, dtype=np.float32))

    proj_in_base = rng.standard_normal((64, 64)).astype(np.float32) * 0.02
    proj_in_post = proj_in_base + rng.standard_normal((64, 64)).astype(np.float32) * 0.08
    add_pair("model.visual.proj_in.weight", [64, 64], "F32", proj_in_base, proj_in_post)

    proj_out_base = rng.standard_normal((D_MODEL, 64)).astype(np.float32) * 0.02
    proj_out_post = proj_out_base + rng.standard_normal((D_MODEL, 64)).astype(np.float32) * 0.08
    add_pair("model.visual.proj_out.weight", [D_MODEL, 64], "F32", proj_out_base, proj_out_post)

    _write_safetensors(base_path, base_tensors)
    _write_safetensors(post_path, post_tensors)

    vocab = {}
    for i in range(VOCAB):
        if i < 10:
            vocab[f"<s{i}>"] = i
        elif i < 50:
            vocab[f"token_{i}"] = i
        elif i < 100:
            vocab[f" {chr(65 + (i % 26))}"] = i
        elif i < 150:
            vocab[f"{i}"] = i
        elif i < 200:
            vocab[f"x{chr(97 + (i % 26))}"] = i
        else:
            vocab[f"</s{i}>"] = i
    tokenizer = {"model": {"vocab": vocab}}
    with open(tok_path, "w") as f:
        json.dump(tokenizer, f)

    return base_path, post_path, tok_path


def _write_safetensors(path: str, tensors: dict) -> None:
    """Write tensors to safetensors format."""
    header = {"__metadata__": {"format": "pt"}}
    data = b""
    offset = 0

    for name in sorted(tensors.keys()):
        t = tensors[name]
        arr = np.ascontiguousarray(t["data"])
        raw = arr.tobytes()
        header[name] = {
            "dtype": t["dtype"],
            "shape": t["shape"],
            "data_offsets": [offset, offset + len(raw)],
        }
        data += raw
        offset += len(raw)

    header_json = json.dumps(header).encode("utf-8")
    header_size = len(header_json)

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", header_size))
        f.write(header_json)
        f.write(data)


def run_self_test(out_dir: str) -> dict:
    """Run the full engine on synthetic data and return the report."""
    base_path, post_path, tok_path = build_synthetic_twin(out_dir)

    report = {
        "engine": "tomographic_specializer_engine",
        "version": "1.0.0",
        "seed": SEED,
        "mode": "self-test",
        "splits": {
            "layer_discovery": DISCOVERY_LAYERS,
            "layer_validation": VALIDATION_LAYERS,
            "expert_discovery": DISCOVERY_EXPERTS,
            "expert_validation": VALIDATION_EXPERTS,
            "token_discovery": "even token IDs",
            "token_validation": "odd token IDs",
        },
    }

    with SafeTensorFile(base_path) as base, SafeTensorFile(post_path) as post:
        report["input_sha256"] = {"base": base.sha256(), "post": post.sha256()}
        report["tensor_count"] = {"base": len(base.tensor_names), "post": len(post.tensor_names)}

        base_names = set(base.tensor_names)
        post_names = set(post.tensor_names)
        report["tensor_name_match"] = base_names == post_names

        scan_expert_census(base, post, report)
        scan_vocabulary_xray(base, post, tok_path, report)
        scan_vision_audit(base, post, report)
        scan_llm_core(base, post, report)
        scan_hadamard_tail(base, post, report)

    report_json = json.dumps(report, sort_keys=True, default=str)
    report["output_sha256"] = hashlib.sha256(report_json.encode()).hexdigest()

    return report


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Direction 1 Tomographic Specializer Engine"
    )
    parser.add_argument("--base", type=str, help="Path to base safetensors")
    parser.add_argument("--post", type=str, help="Path to post safetensors")
    parser.add_argument("--tokenizer", type=str, help="Path to tokenizer.json")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-test")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.self_test:
        report = run_self_test(args.out_dir)
    else:
        require(args.base is not None, "--base required when not using --self-test")
        require(args.post is not None, "--post required when not using --self-test")

        report = {
            "engine": "tomographic_specializer_engine",
            "version": "1.0.0",
            "seed": SEED,
            "mode": "full-model",
            "splits": {
                "layer_discovery": DISCOVERY_LAYERS,
                "layer_validation": VALIDATION_LAYERS,
                "expert_discovery": DISCOVERY_EXPERTS,
                "expert_validation": VALIDATION_EXPERTS,
                "token_discovery": "even token IDs",
                "token_validation": "odd token IDs",
            },
        }

        with SafeTensorFile(args.base) as base, SafeTensorFile(args.post) as post:
            report["input_sha256"] = {"base": base.sha256(), "post": post.sha256()}
            report["tensor_count"] = {"base": len(base.tensor_names), "post": len(post.tensor_names)}

            base_names = set(base.tensor_names)
            post_names = set(post.tensor_names)
            report["tensor_name_match"] = base_names == post_names

            scan_expert_census(base, post, report)
            scan_vocabulary_xray(base, post, args.tokenizer, report)
            scan_vision_audit(base, post, report)
            scan_llm_core(base, post, report)
            scan_hadamard_tail(base, post, report)

        report_json = json.dumps(report, sort_keys=True, default=str)
        report["output_sha256"] = hashlib.sha256(report_json.encode()).hexdigest()

    report_path = os.path.join(args.out_dir, "TOMOGRAPHY_DISCOVERY_REPORT.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=str)

    print(f"Report written to {report_path}")
    print(f"Output SHA-256: {report['output_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
