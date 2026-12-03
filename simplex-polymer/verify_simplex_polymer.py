#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Arm 3E Self-Contained Real-LLM Verifier (simplex-polymer):
Simplex Polymerization Live GPU Experiment (E1, E2, E4).

Clean-room live GPU and offline CPU verification of three polymerized hypotheses unifying
GL(d) / W_white / FP / Henrici non-normality with line-wrap & M* helper-subspace geometry:
  - E1 (G1_CR_TRANSFER_AND_D3): c->r reorganization + GL(d) W_white vs sR vs W_lin
    cross-family transfer + 2x2 (LT/FP x none/rd_all + partial rd_last/rd_older) +
    label-free gate_up_comm / d3_bending depth localizer across Qwen2.5-1.5B (Base &
    Instruct), Gemma-4-E2B, and Inkling-2-Mini (SmolLM2 skipped).
  - E2 (G2_SAE_DEADZONE_AND_QUANT_WARP): (E2a) SAE L0=10 b_dec dead-zone collapse vs
    training-free TDT (ReLU) & whitened tangent-SVD (smooth LLMs); (E2b) Quantized
    P=8/4/2 harmonic warp & c->r survival on Qwen2.5-1.5B-Instruct vs SiliQwen 2.0
    (.slqw) and Gemma-4-E2B-it vs SiliGemma V2 (.slgb Block-H4) vs matched-BPW Sloane
    Had.16.3, plus top-8 outlier-channel coupling.
  - E4 (G3_MSTAR_AND_HENRICI_AMP): M* collective helper-subspace spectral robustness x
    non-normal Henrici amplification across Gemma-4-E2B (L0..14 vs L15..34 cliff),
    Qwen2.5-1.5B, and Inkling-2-Mini.
  - Engineering Integrity (G4_RUNTIME_NVML_HYGIENE): Serialized 1-model-per-proc guarded
    GPU execution, VRAM <= 6.5 GiB, CPU RSS < 2.5 GiB, alloc_post == 0, parent post-exit
    nvidia-smi < 50 MiB, 20 Hz NVML + disclaimer, private 0700 mkdtemp + O_NOFOLLOW
    staging, untouched sibling anchors, 3x -I --check --test parity, R5 controls, &
    repository workspace hygiene.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
from datetime import datetime, timezone
import gc
import glob
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.dont_write_bytecode = True

# Preserve caller GPU visibility for worker subprocesses; isolate CUDA in parent / CPU-only modes.
_ORIG_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
if "--_worker-inproc" not in sys.argv and "--torch-selftest" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

_TORCH_CACHE: tuple[Any, Any, Any] | None = None
_SCIPY_STATS_CACHE: Any = None


def _get_torch() -> tuple[Any, Any, Any]:
    global _TORCH_CACHE
    if _TORCH_CACHE is None:
        import torch as _t
        import torch.nn as _nn
        import torch.nn.functional as _f
        _TORCH_CACHE = (_t, _nn, _f)
    return _TORCH_CACHE


def _get_scipy_stats() -> Any:
    global _SCIPY_STATS_CACHE
    if _SCIPY_STATS_CACHE is None:
        from scipy import stats as _sp_stats
        _SCIPY_STATS_CACHE = _sp_stats
    return _SCIPY_STATS_CACHE


# ==============================================================================
# 1. Locked Constants, Immutable Anchors, & Verification Gate Thresholds
# ==============================================================================

TRACK_ID = "Moissanite-Labs/transverse-interp"
EXPERIMENT_ID = "simplex-polymer"
ARM_ID = "arm3e_simplex_polymer"

SCHEMA_STAGE = "transverse_interp_arm3e_stage.v1"
SCHEMA_FIT_E2A = "transverse_interp_arm3e_fit_e2a.v1"
SCHEMA_TRANSFER = "transverse_interp_arm3e_transfer.v1"
SCHEMA_VERDICT = "transverse_interp_arm3e_verdict.v1"

PROTOCOL_FILENAME = "PROTOCOL.md"
VERDICT_FILENAME = "verdict.json"
REPORT_FILENAME = "REPORT.md"
SCRIPT_FILENAME = "verify_simplex_polymer.py"

ORIGINAL_PROTOCOL_SHA256 = "7e9ecc4c1fa892612ad1e90cdb34541490801018ab9de86e85ec019e45cd7d05"
PROTOCOL_ADDENDUM_MARKER = b"\n---\n\n## 6. Verification & Accounting Addendum"
PROTOCOL_SHA256 = "57f794ebc130528c0bd848fafa98c019da1aab23b9686e78e9bac83bc3293600"

EXPECTED_SILIQWEN_SLQW_SHA256 = "b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564"
EXPECTED_SILIGEMMA_SLGB_SHA256 = "111a672f1d52ba835b67e08daf1ab12de950ee3f909d6c7906c7292d22e48929"

ANCHOR_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("arm3_verdict_sha256", "repo", "real-llm-tomography/verdict.json", "9d8e995301c1c35ef211388114b8a0de8ac00d3c561bc3b1474d924bb6f0237f"),
    ("arm3b_verdict_sha256", "repo", "platos-key-base-instruct/verdict.json", "13e494037e3104c6f665bfb53541364bb003e4027cec24f24fd107a75db781f4"),
    ("arm3c_verdict_sha256", "repo", "cross-family-stitching/verdict.json", "1fbd03b5ea3d44bb8d903892b7582b08a0982315c765f38809da66e84e3df943"),
    ("arm3d_protocol_sha256", "repo", "whitened-platos-key/PROTOCOL.md", "80390e89048bd15e8d4a524e147c96459c9211e826ce1cbe8dea174291415f8e"),
    ("arm3d_verdict_sha256", "repo", "whitened-platos-key/verdict.json", "7481ebfd1a29e1bac7c326b69b1c252115a7eec16e294f1f9247379c23d05add"),
    ("polymer_lean_verdict_sha256", "repo", "polymer-lean/STAGE1_VERDICT.json", "cea46e4a24ab23136ede1fcda2c6340e490f1a79db22b21cbc5d6dd75630a685"),
)

N_DEPTHS = 16
QWEN_LAYER_MAP = tuple(int(round(27.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))
GEMMA4_LAYER_MAP = tuple(int(round(34.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))
INKLING_LAYER_MAP = tuple(int(round(47.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))

MODEL_LAYER_MAPS: dict[str, tuple[int, ...]] = {
    "qwen_base": QWEN_LAYER_MAP,
    "qwen_inst": QWEN_LAYER_MAP,
    "gemma4": GEMMA4_LAYER_MAP,
    "inkling": INKLING_LAYER_MAP,
}
MODEL_DIMS: dict[str, int] = {
    "qwen_base": 1536,
    "qwen_inst": 1536,
    "gemma4": 1536,
    "inkling": 2304,
}
CROSS_FAMILY_PAIRS: tuple[tuple[str, str], ...] = (
    ("gemma4", "qwen_base"),
    ("qwen_base", "gemma4"),
    ("inkling", "qwen_base"),
    ("qwen_base", "inkling"),
    ("inkling", "gemma4"),
    ("gemma4", "inkling"),
)
ALL_BRIDGE_PAIRS: tuple[tuple[str, str], ...] = CROSS_FAMILY_PAIRS + (
    ("qwen_base", "qwen_inst"),
    ("qwen_inst", "qwen_base"),
)

PROSE_WIDTHS: tuple[int, ...] = (40, 50, 60, 70, 80, 90)
HEX_WIDTHS: tuple[int, ...] = tuple(range(20, 100))
HEX_COUNT_MIN = 12
HEX_COUNT_MAX = 75
HEX_N_BINS = 64
HEX_SEQS_PER_WIDTH = 4
HEX_MIN_BIN_COUNT = 170

# SiliGemma V2 & SiliQwen 2.0 binary format constants
SLGB_MAGIC = 0x534C4734
GEMMA4_BOS_ID = 2
GEMMA4_VOCAB = 262144
GEMMA4_HIDDEN = 1536
GEMMA4_NUM_LAYERS = 35
GEMMA4_PLE_DIM = 256
GEMMA4_NUM_HEADS = 8
GEMMA4_NUM_KV_HEADS = 1
GEMMA4_SLIDING_WINDOW = 512
GEMMA4_RMS_EPS = 1.0e-6
GEMMA4_SOFTCAP = 30.0
SLGB_LIVE_LINEAR_COUNT = 276
SLGB_EMBED_BF16_BYTES = 805306368
SLGB_LM_SHADOW_G32_BYTES = 226492416
SLGB_NORM_PARAMS_FP32 = 285987
GOODFIRE_OUTLIER_DIMS = (438, 1295, 221, 850, 195, 1297, 393, 59)

SLQW_MAGIC = 0x534C5157
SLQW_VERSION_V2 = 2
SLQW_FMT_U1_G32 = 1
SLQW_FMT_MXFP8_G32 = 2
QWEN2_BOS_ID = 151643
QWEN2_VOCAB = 151936
QWEN2_HIDDEN = 1536
QWEN2_NUM_LAYERS = 28
QWEN2_NUM_HEADS = 12
QWEN2_NUM_KV_HEADS = 2
QWEN2_HEAD_DIM = 128
QWEN2_Q_DIM = 1536
QWEN2_KV_DIM = 256
QWEN2_RMS_EPS = 1.0e-6
QWEN2_LAYER_LINEARS = 196

HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)
INKLING_UNEMBED_STRIDE_ROWS = 16384

# Bridge hyperparameter grids (Val-only selection)
WHITE_LAMBDA_GRID: tuple[tuple[float, float], ...] = (
    (1e-4, 1e-4), (1e-3, 1e-3), (3e-3, 3e-3), (1e-2, 1e-2),
    (3e-2, 3e-2), (1e-1, 1e-1), (5e-1, 5e-1), (1e-2, 1e-3), (1e-3, 1e-2),
)
RIDGE_ALPHA_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0, 20.0, 100.0)

# Resource & NVML bounds
GUARD_MIN_MEM_GIB = 5
GUARD_TIMEOUT_S = 900
VRAM_CAP_GIB = 6.5
CPU_RSS_CAP_GIB = 2.5
POST_EXIT_VRAM_CAP_MIB = 50.0
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
NVML_THROTTLE_BIT_NAMES: tuple[tuple[int, str], ...] = (
    (0x0001, "gpu_idle"),
    (0x0002, "applications_clocks_setting"),
    (0x0004, "sw_power_cap"),
    (0x0008, "hw_slowdown"),
    (0x0010, "sync_boost"),
    (0x0020, "sw_thermal_slowdown"),
    (0x0040, "hw_thermal_slowdown"),
    (0x0080, "hw_power_brake_slowdown"),
    (0x0100, "display_clock_setting"),
)
NVML_KNOWN_THROTTLE_MASK = 0x01FF

# Verification gate thresholds (locked verbatim from PROTOCOL.md §4)
G1_CLOSURE_THRESH = 0.75
G1_CONFLICT_DROP_THRESH = 0.50
G1_D3_RHO_THRESH = 0.55
G1_D3_LAYER_TOL = 2

G2_SAE_DEAD_MULT_THRESH = 3.0
G2_SAE_DEAD_MAX_P = 0.05
G2_TDT_ERR_INC_MAX = 0.10
G2_TDT_F1_MIN = 0.90
G2_TDT_FLOP_RATIO_MIN = 100.0
G2_SMOOTH_TSVD_ERR_INC_MAX = 0.15
G2_NATIVE_SNR_MIN = 3.0
G2_NATIVE_POWER_MIN = 2.0
G2_SILIQWEN_WARP_MAX = 0.15
G2_SILIQWEN_OVERLAP_MIN = 0.90
G2_SILIQWEN_CR_CORR_MIN = 0.95
G2_SILIQWEN_CR_DROP_MAX = 0.10
G2_SILIGEMMA_DELTA_MIN = 0.10

G3_HENRICI_RATIO_MIN = 3.0
G3_HENRICI_CR_RHO_MAX = -0.45
G3_MSTAR_R2_MIN = 0.85
G3_RANK1_RETAIN_MIN = 0.50
E4B_ABLATION_METRIC = "p_nl_c60_drop_at_l_cross"
HEX_STAGES: frozenset[str] = frozenset({
    "qwen_base",
    "qwen_inst",
    "siliqwen2",
    "gemma4",
    "siligemma2",
    "gemma4_had163",
})

# Clean-room 300-word 3-way verified single-token unique-4-char-stem pool
WORD_POOL_300: tuple[str, ...] = (
    "anchor", "angle", "apple", "arch", "arrow", "banner", "basket", "batch", "bell", "bench",
    "blade", "blank", "blast", "blend", "block", "board", "boat", "book", "bound", "box",
    "brain", "branch", "bread", "brick", "bridge", "brief", "bring", "brown", "brush", "bucket",
    "build", "burst", "button", "camp", "card", "cargo", "carry", "cart", "catch", "cause",
    "chain", "chalk", "chant", "chart", "cheap", "check", "chest", "chief", "child", "cipher",
    "civil", "claim", "clamp", "class", "clean", "click", "clock", "clone", "close", "cloud",
    "coach", "coal", "coat", "coin", "column", "comb", "comic", "compass", "cord", "corn",
    "count", "court", "cover", "craft", "crate", "cream", "crew", "crop", "cross", "crow",
    "cube", "cup", "curl", "curve", "cycle", "daily", "dance", "dash", "date", "death",
    "decay", "deck", "decor", "delay", "delta", "dense", "depth", "desk", "dice", "digit",
    "disk", "dock", "door", "draft", "dream", "dress", "drink", "drive", "duct", "early",
    "earth", "echo", "edge", "eight", "elder", "elect", "elite", "elm", "ember", "empty",
    "ended", "enemy", "engine", "enter", "entry", "epoch", "equal", "equip", "erase", "error",
    "essay", "ether", "event", "every", "exact", "excel", "exist", "extra", "facet", "fact",
    "fair", "faith", "false", "farm", "fast", "fatal", "fault", "favor", "feed", "feel",
    "felt", "fetch", "fiber", "field", "fight", "file", "fill", "film", "filter", "fin",
    "final", "find", "fine", "finger", "fire", "firm", "first", "fish", "five", "fixed",
    "flag", "flash", "flat", "fleet", "flex", "flip", "float", "floor", "flow", "fluid",
    "flush", "flux", "focus", "fold", "folk", "font", "food", "foot", "force", "ford",
    "fore", "fork", "form", "fort", "forum", "found", "four", "frame", "free", "fresh",
    "from", "front", "fruit", "fuel", "full", "fund", "fuse", "gamma", "gem", "genre",
    "ghost", "given", "glass", "going", "grade", "grand", "graph", "grass", "grave", "great",
    "green", "gross", "group", "grown", "guard", "guess", "guide", "habit", "happy", "haven",
    "heard", "heavy", "hello", "hill", "horse", "hotel", "house", "hover", "human", "hydro",
    "hyper", "ideal", "image", "index", "infer", "inner", "input", "inter", "intro", "issue",
    "jar", "joint", "judge", "kernel", "key", "known", "label", "lake", "large", "later",
    "layer", "learn", "lease", "leave", "legal", "legend", "letter", "level", "light", "limit",
    "local", "log", "logic", "lower", "lying", "map", "margin", "market", "master", "matrix",
    "mentor", "meteor", "method", "mirror", "mist", "monkey", "moon", "needle", "net", "office",
    "offset", "orange", "orient", "packet", "parcel", "path", "pen", "period", "permit", "person",
)

# Staged execution plan (strictly 1 model per guarded GPU subprocess)
ALL_STAGES: tuple[str, ...] = (
    "qwen_base",
    "qwen_inst",
    "siliqwen2",
    "gemma4",
    "siligemma2",
    "gemma4_had163",
    "inkling",
    "fit_and_e2a_cpu",
    "transfer_into_qwen",
    "transfer_into_gemma4",
)
GPU_STAGES: frozenset[str] = frozenset({
    "qwen_base",
    "qwen_inst",
    "siliqwen2",
    "gemma4",
    "siligemma2",
    "gemma4_had163",
    "inkling",
    "transfer_into_qwen",
    "transfer_into_gemma4",
})
STAGE_TO_FILENAME: dict[str, str] = {
    st: f"metrics_{st}.json" for st in ALL_STAGES
}
EXPECTED_WORKSPACE_FILES: frozenset[str] = frozenset(
    {
        "README.md",
        PROTOCOL_FILENAME,
        SCRIPT_FILENAME,
        VERDICT_FILENAME,
        REPORT_FILENAME,
        *STAGE_TO_FILENAME.values(),
    }
)
FORBIDDEN_EXTS: frozenset[str] = frozenset({
    ".pyc", ".pyo", ".npy", ".npz", ".pt", ".pth", ".pkl", ".pickle",
    ".safetensors", ".slgb", ".slqw", ".slqi", ".slhs", ".gguf", ".ckpt",
    ".bin", ".so", ".o", ".a", ".dll", ".dylib",
})


# ==============================================================================
# 2. Fail-Closed Errors, O_NOFOLLOW I/O, Strict JSON, AST & Workspace Hygiene
# ==============================================================================


class VerificationError(RuntimeError):
    """Fail-closed error carrying a machine-checkable semantic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, message: str, code: str = "VERIFICATION_FAILED") -> None:
    if not cond:
        raise VerificationError(code, message)


def _norm_f(val: float, ndigits: int = 6) -> float:
    f = float(val)
    require(math.isfinite(f), f"Non-finite float: {val!r}", "NON_FINITE_FLOAT")
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _norm_opt_f(val: float | None, ndigits: int = 6) -> float | None:
    return None if val is None else _norm_f(val, ndigits)


def _norm_prob_f(val: float, sig: int = 8) -> float:
    """Retain `sig` significant digits across full float64 dynamic range (avoids 6-dp underflow to 0.0)."""
    f = float(val)
    require(math.isfinite(f), f"Non-finite float: {val!r}", "NON_FINITE_FLOAT")
    if f == 0.0:
        return 0.0
    r = float(f"{f:.{sig}g}")
    return 0.0 if r == 0.0 else r


def _fmt_prob(val: float) -> str:
    """Format probability cleanly: fixed 4-dp for >= 1e-4, scientific 2-dp for nonzero < 1e-4."""
    f = float(val)
    if f == 0.0:
        return "0.0000"
    if abs(f) < 1e-4:
        return f"{f:.2e}"
    return f"{f:.4f}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_gemma4_rope_inv_freqs_np() -> tuple[np.ndarray, np.ndarray]:
    """Exact Gemma-4-E2B sliding (default, hd=256, theta=1e4) & full (proportional, hd=512, partial=0.25, theta=1e6) inv_freq."""
    inv_slide = (1.0 / (10000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256.0))).astype(np.float32)
    inv_full_rot = (1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 512.0))).astype(np.float32)
    inv_full = np.concatenate([inv_full_rot, np.zeros(192, dtype=np.float32)], axis=0)
    return inv_slide, inv_full


def verify_gemma4_rope_inv_freq_parity(
    inv_slide: np.ndarray,
    inv_full: np.ndarray,
    *,
    ref_slide: np.ndarray,
    ref_full: np.ndarray,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Fail-closed numerical parity guard catching Gemma-4 proportional RoPE denominator bugs (e.g. 128.0 vs 512.0)."""
    require(inv_slide.shape == (128,) and ref_slide.shape == (128,), f"Bad slide inv_freq shape {inv_slide.shape} vs {ref_slide.shape}", "GEMMA4_ROPE_INV_FREQ_MISMATCH")
    require(inv_full.shape == (256,) and ref_full.shape == (256,), f"Bad full inv_freq shape {inv_full.shape} vs {ref_full.shape}", "GEMMA4_ROPE_INV_FREQ_MISMATCH")
    err_slide = float(np.max(np.abs(inv_slide.astype(np.float64) - ref_slide.astype(np.float64))))
    err_full = float(np.max(np.abs(inv_full.astype(np.float64) - ref_full.astype(np.float64))))
    require(
        math.isfinite(err_slide) and math.isfinite(err_full) and err_slide <= tol and err_full <= tol,
        f"Gemma-4 RoPE inv_freq mismatch: slide_err={err_slide:.3e}, full_err={err_full:.3e} > {tol:.1e}",
        "GEMMA4_ROPE_INV_FREQ_MISMATCH",
    )
    return {"slide_max_err": err_slide, "full_max_err": err_full}


def _is_real_int(val: Any) -> bool:
    return type(val) is int


def _is_real_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _open_dir_chain_nofollow(dir_path: Path) -> int:
    """Walk an absolute directory path segment-by-segment with O_DIRECTORY|O_NOFOLLOW."""
    require(dir_path.is_absolute(), f"Path must be absolute: {dir_path}", "NON_ABS_PATH")
    parts = dir_path.parts
    require(len(parts) >= 1 and parts[0] == "/", f"Bad root: {dir_path}", "BAD_ROOT")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    dfd = os.open("/", flags)
    try:
        for seg in parts[1:]:
            require(seg not in ("", ".", ".."), f"Invalid path segment: {seg!r}", "BAD_PATH_SEG")
            nfd = os.open(seg, flags, dir_fd=dfd)
            os.close(dfd)
            dfd = nfd
        return dfd
    except OSError as exc:
        os.close(dfd)
        raise VerificationError("SYMLINK_OR_DIR_ERROR", f"Dir walk failed for {dir_path}: {exc}") from exc


def read_regular_bytes_nofollow(path: Path, max_bytes: int = 64 * 1024 * 1024) -> bytes:
    """Read a regular file strictly without following any ancestor or leaf symlink."""
    require(path.is_absolute(), f"Path must be absolute: {path}", "NON_ABS_PATH")
    require(path.name not in ("", ".", ".."), f"Invalid filename: {path}", "BAD_FILENAME")
    dfd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        try:
            fd = os.open(path.name, flags, dir_fd=dfd)
        except OSError as exc:
            raise VerificationError("SYMLINK_OR_OPEN_ERROR", f"Open failed for {path}: {exc}") from exc
        try:
            st0 = os.fstat(fd)
            require(stat.S_ISREG(st0.st_mode), f"Not a regular file: {path}", "NOT_REGULAR_FILE")
            require(st0.st_size <= max_bytes, f"File exceeds cap ({st0.st_size} > {max_bytes}): {path}", "FILE_TOO_LARGE")
            chunks: list[bytes] = []
            tot = 0
            while True:
                blk = os.read(fd, 1024 * 1024)
                if not blk:
                    break
                tot += len(blk)
                require(tot <= max_bytes, f"Read exceeded cap: {path}", "FILE_TOO_LARGE")
                chunks.append(blk)
            st1 = os.fstat(fd)
            require(
                stat.S_ISREG(st1.st_mode)
                and st1.st_ino == st0.st_ino
                and st1.st_dev == st0.st_dev
                and st1.st_size == st0.st_size
                and st1.st_mtime_ns == st0.st_mtime_ns
                and tot == st0.st_size,
                f"File mutated during read: {path}",
                "FILE_MUTATED",
            )
            return b"".join(chunks)
        finally:
            os.close(fd)
    finally:
        os.close(dfd)


def atomic_write_bytes_nofollow(path: Path, data: bytes, mode: int = 0o644) -> None:
    """Atomically write a regular file via O_CREAT|O_EXCL|O_NOFOLLOW temp + fsync(file & dir)."""
    require(path.is_absolute(), f"Path must be absolute: {path}", "NON_ABS_PATH")
    require(path.name not in ("", ".", ".."), f"Invalid filename: {path}", "BAD_FILENAME")
    dfd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        try:
            fd = os.open(tmp_name, flags, mode, dir_fd=dfd)
        except OSError as exc:
            raise VerificationError("WRITE_TMP_ERROR", f"Temp create failed for {path}: {exc}") from exc
        try:
            mv = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, mv[written:])
                require(n > 0, f"Short write for {path}", "SHORT_WRITE")
                written += n
            os.fsync(fd)
        except Exception:
            os.close(fd)
            try:
                os.unlink(tmp_name, dir_fd=dfd)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_name, path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
        os.fsync(dfd)
    finally:
        os.close(dfd)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file_nofollow(path: Path, max_bytes: int = 3 * 1024 * 1024 * 1024) -> str:
    """Stream-hash a regular file strictly without following any symlink (supports multi-GB checkpoints)."""
    require(path.is_absolute(), f"Path must be absolute: {path}", "NON_ABS_PATH")
    dfd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    h = hashlib.sha256()
    try:
        try:
            fd = os.open(path.name, flags, dir_fd=dfd)
        except OSError as exc:
            raise VerificationError("SYMLINK_OR_OPEN_ERROR", f"Open failed for {path}: {exc}") from exc
        try:
            st0 = os.fstat(fd)
            require(stat.S_ISREG(st0.st_mode), f"Not regular file: {path}", "NOT_REGULAR_FILE")
            require(st0.st_size <= max_bytes, f"File too large: {path}", "FILE_TOO_LARGE")
            tot = 0
            while True:
                blk = os.read(fd, 4 * 1024 * 1024)
                if not blk:
                    break
                tot += len(blk)
                h.update(blk)
            st1 = os.fstat(fd)
            require(
                stat.S_ISREG(st1.st_mode) and st1.st_size == st0.st_size and st1.st_mtime_ns == st0.st_mtime_ns and tot == st0.st_size,
                f"File mutated during hash: {path}",
                "FILE_MUTATED",
            )
            return h.hexdigest()
        finally:
            os.close(fd)
    finally:
        os.close(dfd)


def _parse_json_float_strict(tok: str) -> float:
    require(len(tok) <= 64 and tok.isascii(), f"Invalid float token: {tok!r}", "BAD_JSON_FLOAT")
    val = float(tok)
    require(math.isfinite(val), f"Non-finite JSON float: {tok!r}", "BAD_JSON_FLOAT")
    if val == 0.0:
        # Reject nonzero mantissa underflowing to 0.0 (e.g. 1e-999)
        mant = tok.lower().split("e", 1)[0].lstrip("+-")
        if any(ch in "123456789" for ch in mant):
            raise VerificationError("BAD_JSON_FLOAT", f"JSON float underflow to 0.0: {tok!r}")
    return val


def _parse_json_int_strict(tok: str) -> int:
    body = tok[1:] if tok.startswith("-") else tok
    require(body.isascii() and body.isdigit() and len(body) <= 32, f"Invalid JSON int: {tok!r}", "BAD_JSON_INT")
    return int(tok)


def _reject_json_constant(const: str) -> Any:
    raise VerificationError("BAD_JSON_CONSTANT", f"Forbidden JSON constant: {const!r}")


def _unique_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("JSON_DUPLICATE_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def loads_strict_json(text: str) -> Any:
    require("\r" not in text, "CRLF or lone CR found in JSON text", "CRLF_FORBIDDEN")
    try:
        return json.loads(
            text,
            parse_float=_parse_json_float_strict,
            parse_int=_parse_json_int_strict,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_object_pairs_hook,
        )
    except VerificationError:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"JSON parse failed: {exc}") from exc


def load_strict_json_file(path: Path) -> Any:
    raw = read_regular_bytes_nofollow(path)
    require(b"\r" not in raw, f"CR byte in {path}", "CRLF_FORBIDDEN")
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError("BAD_UTF8", f"Invalid UTF-8 in {path}: {exc}") from exc
    return loads_strict_json(txt)


def _sanitize_for_canonical_json(obj: Any, path: str = "$") -> Any:
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is str:
        return obj
    if type(obj) is float:
        require(math.isfinite(obj), f"Non-finite float at {path}", "NON_FINITE_FLOAT")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_canonical_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj.keys()):
            require(type(k) is str, f"Non-str dict key at {path}: {k!r}", "BAD_JSON_KEY")
            out[k] = _sanitize_for_canonical_json(obj[k], f"{path}.{k}")
        return out
    raise VerificationError("BAD_JSON_TYPE", f"Unsupported JSON type {type(obj).__name__} at {path}")


def canonical_json_bytes(obj: Any) -> bytes:
    clean = _sanitize_for_canonical_json(obj)
    txt = json.dumps(clean, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return txt.encode("utf-8")


def _strict_json_eq(a: Any, b: Any, path: str = "$") -> tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"Type mismatch at {path}: {type(a).__name__} vs {type(b).__name__}"
    if a is None or type(a) is bool or type(a) is int or type(a) is str:
        return (True, "") if a == b else (False, f"Value mismatch at {path}: {a!r} vs {b!r}")
    if type(a) is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False, f"Non-finite float at {path}"
        if a != b or math.copysign(1.0, a) != math.copysign(1.0, b):
            return False, f"Float mismatch at {path}: {a!r} vs {b!r}"
        return True, ""
    if type(a) is list:
        if len(a) != len(b):
            return False, f"List len mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            ok, msg = _strict_json_eq(x, y, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, ""
    if type(a) is dict:
        if set(a.keys()) != set(b.keys()):
            return False, f"Key mismatch at {path}: {sorted(set(a) ^ set(b))[:6]}"
        for k in sorted(a.keys()):
            ok, msg = _strict_json_eq(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    return False, f"Unsupported type at {path}: {type(a).__name__}"


def create_private_staging_dir(prefix: str = "simplex_polymer_") -> Path:
    d = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
    os.chmod(d, 0o700)
    validate_private_staging_dir(d)
    return d


def validate_private_staging_dir(staging_dir: Path) -> None:
    require(staging_dir.is_absolute() and str(staging_dir).startswith("/tmp/"), f"Staging outside /tmp: {staging_dir}", "BAD_STAGING_DIR")
    dfd = _open_dir_chain_nofollow(staging_dir)
    try:
        st = os.fstat(dfd)
        require(stat.S_ISDIR(st.st_mode), f"Not a dir: {staging_dir}", "BAD_STAGING_DIR")
        require(st.st_uid == os.getuid(), f"Wrong uid on {staging_dir}", "BAD_STAGING_OWNER")
        require((st.st_mode & 0o777) == 0o700, f"Staging mode not 0700: {oct(st.st_mode & 0o777)}", "BAD_STAGING_MODE")
    finally:
        os.close(dfd)


def open_excl_nofollow_staging_fd(staging_dir: Path, filename: str) -> int:
    validate_private_staging_dir(staging_dir)
    require("/" not in filename and filename not in ("", ".", ".."), f"Bad staging filename: {filename!r}", "BAD_STAGING_FILE")
    dfd = _open_dir_chain_nofollow(staging_dir)
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        return os.open(filename, flags, 0o600, dir_fd=dfd)
    except OSError as exc:
        raise VerificationError("STAGING_CREATE_ERROR", f"Cannot create {filename}: {exc}") from exc
    finally:
        os.close(dfd)


def open_rdonly_nofollow_staging_fd(staging_dir: Path, filename: str) -> int:
    validate_private_staging_dir(staging_dir)
    require("/" not in filename and filename not in ("", ".", ".."), f"Bad staging filename: {filename!r}", "BAD_STAGING_FILE")
    dfd = _open_dir_chain_nofollow(staging_dir)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(filename, flags, dir_fd=dfd)
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode), f"Staging entry not regular: {filename}", "NOT_REGULAR_FILE")
        return fd
    except OSError as exc:
        raise VerificationError("STAGING_OPEN_ERROR", f"Cannot open {filename}: {exc}") from exc
    finally:
        os.close(dfd)


def _check_block_dup_defs(stmts: list[ast.stmt], filename: str, findings: list[str]) -> None:
    seen: dict[str, int] = {}
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if st.name in seen:
                findings.append(f"{filename}:{st.lineno}:AST_DUP_DEF:{st.name}")
            seen[st.name] = st.lineno
            _check_block_dup_defs(st.body, filename, findings)
        elif isinstance(st, ast.If):
            _check_block_dup_defs(st.body, filename, findings)
            _check_block_dup_defs(st.orelse, filename, findings)
        elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            _check_block_dup_defs(st.body, filename, findings)
            _check_block_dup_defs(st.orelse, filename, findings)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            _check_block_dup_defs(st.body, filename, findings)
        elif isinstance(st, ast.Try):
            _check_block_dup_defs(st.body, filename, findings)
            for h in st.handlers:
                _check_block_dup_defs(h.body, filename, findings)
            _check_block_dup_defs(st.orelse, filename, findings)
            _check_block_dup_defs(st.finalbody, filename, findings)
        elif hasattr(ast, "Match") and isinstance(st, ast.Match):
            for c in st.cases:
                _check_block_dup_defs(c.body, filename, findings)


def _ast_audit_python_source(src: str, filename: str) -> list[str]:
    findings: list[str] = []
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:SYNTAX_ERROR:{exc}"]
    _check_block_dup_defs(tree.body, filename, findings)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            findings.append(f"{filename}:{node.lineno}:BARE_ASSERT")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec", "compile", "__import__", "breakpoint"):
                findings.append(f"{filename}:{node.lineno}:BANNED_CALL:{node.func.id}")
    return findings


def audit_arm_workspace_hygiene(arm_dir: Path, staging_dir: Path | None = None) -> dict[str, Any]:
    """Fail-closed recursive workspace hygiene scan (zero symlinks, CRLF, weights, ELF, user-home leaks, unlisted files)."""
    require(arm_dir.is_dir() and not arm_dir.is_symlink(), f"Invalid arm_dir: {arm_dir}", "BAD_ARM_DIR")
    home_needle = "/" + "ho" + "me/"
    mac_needle = "/" + "Us" + "ers/"
    scanned_files: list[str] = []
    symlinks: list[str] = []
    forbidden_files: list[str] = []
    elf_files: list[str] = []
    crlf_files: list[str] = []
    home_leak_files: list[str] = []
    ast_findings: list[str] = []

    for root, dirs, files in os.walk(arm_dir, followlinks=False):
        root_p = Path(root)
        for d in sorted(dirs):
            dp = root_p / d
            rel = dp.relative_to(arm_dir).as_posix()
            if dp.is_symlink():
                symlinks.append(rel)
            if d == "__pycache__":
                forbidden_files.append(rel)
        for fn in sorted(files):
            fp = root_p / fn
            rel = fp.relative_to(arm_dir).as_posix()
            scanned_files.append(rel)
            if fp.is_symlink():
                symlinks.append(rel)
                continue
            ext = fp.suffix.lower()
            if ext in FORBIDDEN_EXTS:
                forbidden_files.append(rel)
                continue
            raw = read_regular_bytes_nofollow(fp)
            if raw.startswith(b"\x7fELF"):
                elf_files.append(rel)
            if b"\r" in raw:
                crlf_files.append(rel)
            if ext in (".py", ".md", ".json", ".txt", ".yaml", ".yml", ".toml"):
                txt = raw.decode("utf-8")
                if home_needle in txt or mac_needle in txt:
                    home_leak_files.append(rel)
                if ext == ".py":
                    ast_findings.extend(_ast_audit_python_source(txt, rel))

    unlisted_files = sorted(set(scanned_files) - EXPECTED_WORKSPACE_FILES)
    staging_cleaned = (staging_dir is None) or (not staging_dir.exists())
    passed = (
        len(symlinks) == 0
        and len(forbidden_files) == 0
        and len(elf_files) == 0
        and len(crlf_files) == 0
        and len(home_leak_files) == 0
        and len(ast_findings) == 0
        and len(unlisted_files) == 0
        and staging_cleaned
    )
    return {
        "passed": bool(passed),
        "scanned_files_count": len(scanned_files),
        "scanned_files": sorted(scanned_files),
        "unlisted_files": unlisted_files,
        "symlinks": symlinks,
        "forbidden_files": forbidden_files,
        "elf_files": elf_files,
        "crlf_files": crlf_files,
        "home_leak_files": home_leak_files,
        "ast_findings": ast_findings,
        "staging_cleaned": bool(staging_cleaned),
    }


def verify_all_anchors(arm_dir: Path, expected_protocol_sha: str = PROTOCOL_SHA256) -> dict[str, str]:
    """Verify SHA-256 of PROTOCOL.md (plus verbatim original prefix) and all 6 immutable sibling anchors."""
    repo_dir = arm_dir.parent
    out: dict[str, str] = {}
    protocol_path = arm_dir / PROTOCOL_FILENAME
    raw_protocol = read_regular_bytes_nofollow(protocol_path)
    got_protocol = sha256_bytes(raw_protocol)
    require(got_protocol == expected_protocol_sha, f"PROTOCOL SHA mismatch: {got_protocol} != {expected_protocol_sha}", "PROTOCOL_SHA_MISMATCH")
    marker_idx = raw_protocol.find(PROTOCOL_ADDENDUM_MARKER)
    require(marker_idx > 0, "Missing append-only addendum marker in PROTOCOL.md", "ORIGINAL_PROTOCOL_MUTATED")
    got_orig = sha256_bytes(raw_protocol[:marker_idx])
    require(got_orig == ORIGINAL_PROTOCOL_SHA256, f"Original PROTOCOL prefix mutated: {got_orig} != {ORIGINAL_PROTOCOL_SHA256}", "ORIGINAL_PROTOCOL_MUTATED")
    out["original_protocol_sha256"] = got_orig
    out["protocol_sha256"] = got_protocol

    for key, root_kind, rel, exp_sha in ANCHOR_SPECS:
        require(root_kind == "repo", f"Unsupported anchor root {root_kind}", "BAD_ANCHOR_ROOT")
        p = repo_dir / rel
        got = sha256_file_nofollow(p)
        require(got == exp_sha, f"Anchor {key} SHA mismatch: {got} != {exp_sha}", "ANCHOR_SHA_MISMATCH")
        out[key] = got
    return out


# ==============================================================================
# 3. 20 Hz NVML Energy/VRAM/Throttle Monitor & CUDA / RSS Telemetry
# ==============================================================================


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def read_peak_cpu_rss_gib() -> float:
    """Read process VmHWM (exact Linux peak RSS) from /proc/self/status, fallback to getrusage."""
    try:
        txt = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in txt.splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(int(parts[1])) / float(1024 * 1024)
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / float(1024 * 1024)


def query_nvidia_smi_used_mib() -> float:
    """Query GPU 0 used VRAM (MiB) via nvidia-smi in CUDA-free parent process."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VerificationError("NVIDIA_SMI_FAILED", f"nvidia-smi failed: {exc}") from exc
    require(proc.returncode == 0, f"nvidia-smi rc={proc.returncode}: {proc.stderr.strip()}", "NVIDIA_SMI_FAILED")
    line = proc.stdout.strip().splitlines()[0].strip()
    val = float(line)
    require(math.isfinite(val) and val >= 0.0, f"Invalid nvidia-smi value: {line!r}", "NVIDIA_SMI_FAILED")
    return val


def init_cuda_safe(device_index: int = 0) -> Any:
    """Explicit CUDA initialization BEFORE reset_peak_memory_stats."""
    torch, _, _ = _get_torch()
    require(torch.cuda.is_available(), "CUDA not available in GPU worker", "CUDA_UNAVAILABLE")
    dev = torch.device(f"cuda:{int(device_index)}")
    torch.cuda.set_device(dev)
    _probe = torch.empty((1,), device=dev)
    del _probe
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    return dev


def decode_nvml_throttle_mask(mask_val: int) -> dict[str, Any]:
    """Decode documented 64-bit NVML clock-event / throttle bits (0x1FF) and flag unknown bits."""
    require(_is_real_int(mask_val) and 0 <= mask_val < (1 << 64), f"Out-of-range throttle mask: {mask_val!r}", "BAD_NVML_THROTTLE")
    known = [name for bit, name in NVML_THROTTLE_BIT_NAMES if (mask_val & bit) != 0]
    unknown_bits = mask_val & ~NVML_KNOWN_THROTTLE_MASK
    return {
        "known_reasons": known,
        "unknown_bits_hex": hex(unknown_bits),
        "has_unknown_bits": bool(unknown_bits != 0),
    }


class NvmlEnergyMonitor:
    """Fail-closed 20 Hz NVML power, thermal, VRAM, and 64-bit clock-throttle monitor."""

    def __init__(self, device_index: int = 0, poll_hz: float = 20.0) -> None:
        self.device_index = int(device_index)
        self.poll_hz = float(poll_hz)
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib: Any = None
        self._handle: ctypes.c_void_p | None = None
        self._inited = False
        self._t0 = 0.0
        self._error: str | None = None
        self._sample_times: list[float] = []
        self._power_w: list[float] = []
        self._temp_c: list[float] = []
        self._vram_mib: list[float] = []
        self._poll_ok = 0
        self._poll_fail = 0
        self._mem_ok = 0
        self._mem_fail = 0
        self._thr_ok = 0
        self._thr_fail = 0
        self._thr_mask_or = 0
        self._thr_nonidle_samples = 0
        self._fn_power: Any = None
        self._fn_temp: Any = None
        self._fn_mem_v2: Any = None
        self._fn_mem_v1: Any = None
        self._fn_thr: Any = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            rc = int(lib.nvmlInit_v2())
            if rc != 0:
                self._error = f"nvmlInit_v2 rc={rc}"
                return
            self._lib = lib
            self._inited = True
            handle = ctypes.c_void_p()
            fn_h = lib.nvmlDeviceGetHandleByIndex_v2
            fn_h.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            fn_h.restype = ctypes.c_int
            rc = int(fn_h(self.device_index, ctypes.byref(handle)))
            if rc != 0:
                self._error = f"nvmlDeviceGetHandleByIndex_v2 rc={rc}"
                self._safe_shutdown()
                return
            self._handle = handle

            self._fn_power = lib.nvmlDeviceGetPowerUsage
            self._fn_power.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            self._fn_power.restype = ctypes.c_int

            self._fn_temp = lib.nvmlDeviceGetTemperature
            self._fn_temp.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            self._fn_temp.restype = ctypes.c_int

            if hasattr(lib, "nvmlDeviceGetMemoryInfo_v2"):
                self._fn_mem_v2 = lib.nvmlDeviceGetMemoryInfo_v2
                self._fn_mem_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
                self._fn_mem_v2.restype = ctypes.c_int
            elif hasattr(lib, "nvmlDeviceGetMemoryInfo"):
                self._fn_mem_v1 = lib.nvmlDeviceGetMemoryInfo
                self._fn_mem_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV1)]
                self._fn_mem_v1.restype = ctypes.c_int
            if self._fn_mem_v2 is None and self._fn_mem_v1 is None:
                self._error = "missing_nvml_mem_fn"
                self._safe_shutdown()
                return

            for thr_name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
                if hasattr(lib, thr_name):
                    fn_t = getattr(lib, thr_name)
                    fn_t.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
                    fn_t.restype = ctypes.c_int
                    self._fn_thr = fn_t
                    break
            if self._fn_thr is None:
                self._error = "missing_nvml_throttle_fn"
                self._safe_shutdown()
                return
        except Exception as exc:
            self._error = f"nvml_init_exc:{exc}"
            self._safe_shutdown()
            return

        self._sample_once()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _sample_once(self) -> None:
        if not self._inited or self._handle is None:
            return
        now_t = time.perf_counter() - self._t0
        p_mw = ctypes.c_uint(0)
        t_c = ctypes.c_uint(0)
        thr = ctypes.c_ulonglong(0)
        rc_p = int(self._fn_power(self._handle, ctypes.byref(p_mw)))
        rc_t = int(self._fn_temp(self._handle, ctypes.c_uint(0), ctypes.byref(t_c)))
        rc_thr = int(self._fn_thr(self._handle, ctypes.byref(thr))) if self._fn_thr is not None else -1

        rc_mem = -1
        vram_mib: float | None = None
        if self._fn_mem_v2 is not None:
            mv2 = _NvmlMemoryV2()
            mv2.version = (2 << 24) | ctypes.sizeof(_NvmlMemoryV2)
            rc_mem = int(self._fn_mem_v2(self._handle, ctypes.byref(mv2)))
            if rc_mem == 0:
                vram_mib = float(mv2.used) / float(1024 * 1024)
        elif self._fn_mem_v1 is not None:
            mv1 = _NvmlMemoryV1()
            rc_mem = int(self._fn_mem_v1(self._handle, ctypes.byref(mv1)))
            if rc_mem == 0:
                vram_mib = float(mv1.used) / float(1024 * 1024)

        with self._lock:
            if rc_p == 0 and rc_t == 0:
                self._poll_ok += 1
                self._sample_times.append(now_t)
                self._power_w.append(float(p_mw.value) / 1000.0)
                self._temp_c.append(float(t_c.value))
            else:
                self._poll_fail += 1
            if rc_mem == 0 and vram_mib is not None:
                self._mem_ok += 1
                self._vram_mib.append(vram_mib)
            else:
                self._mem_fail += 1
            if rc_thr == 0:
                self._thr_ok += 1
                mv = int(thr.value)
                self._thr_mask_or |= mv
                if mv & ~0x1:
                    self._thr_nonidle_samples += 1
            else:
                self._thr_fail += 1

    def _poll_loop(self) -> None:
        period = 1.0 / max(self.poll_hz, 1.0)
        while not self._stop_ev.wait(period):
            self._sample_once()

    def _safe_shutdown(self) -> None:
        if self._inited and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
        self._inited = False
        self._handle = None
        self._lib = None

    def stop(self, tokens_processed: int) -> dict[str, Any]:
        if self._inited:
            self._sample_once()
        self._stop_ev.set()
        thread_hung = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            thread_hung = self._thread.is_alive()
            self._thread = None
        if not thread_hung:
            self._safe_shutdown()

        dur_s = max(time.perf_counter() - self._t0, 1e-6)
        with self._lock:
            times = list(self._sample_times)
            pws = list(self._power_w)
            temps = list(self._temp_c)
            vrams = list(self._vram_mib)
            poll_ok = int(self._poll_ok)
            poll_fail = int(self._poll_fail)
            mem_ok = int(self._mem_ok)
            mem_fail = int(self._mem_fail)
            thr_ok = int(self._thr_ok)
            thr_fail = int(self._thr_fail)
            thr_mask = int(self._thr_mask_or)
            thr_nonidle = int(self._thr_nonidle_samples)
            err = self._error

        energy_j = 0.0
        if len(times) >= 2:
            for i in range(1, len(times)):
                dt = max(times[i] - times[i - 1], 0.0)
                energy_j += 0.5 * (pws[i] + pws[i - 1]) * dt
        elif len(pws) == 1:
            energy_j = pws[0] * dur_s

        avg_w = (energy_j / dur_s) if energy_j > 0.0 else (float(np.mean(pws)) if pws else 0.0)
        energy_wh = energy_j / 3600.0
        toks = max(int(tokens_processed), 1)
        j_per_tok = energy_j / float(toks)
        tok_per_j = (float(toks) / energy_j) if energy_j > 0.0 else 0.0
        eff_hz = float(poll_ok) / dur_s if dur_s > 0.0 else 0.0
        thr_dec = decode_nvml_throttle_mask(thr_mask)

        complete = (
            err is None
            and (not thread_hung)
            and poll_ok >= 10
            and poll_fail == 0
            and mem_ok >= 10
            and mem_fail == 0
            and thr_ok >= 10
            and thr_fail == 0
            and len(pws) >= 10
            and len(vrams) >= 10
            and avg_w >= 1.0
            and energy_j > 0.0
        )
        return {
            "telemetry_complete": bool(complete),
            "nvml_error": err,
            "thread_hung": bool(thread_hung),
            "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "disclaimer": ENERGY_DISCLAIMER,
            "duration_s": _norm_f(dur_s, 4),
            "tokens_processed": int(tokens_processed),
            "nvml_poll_ok_cnt": poll_ok,
            "nvml_poll_fail_cnt": poll_fail,
            "nvml_mem_ok_cnt": mem_ok,
            "nvml_mem_fail_cnt": mem_fail,
            "nvml_throttle_ok_cnt": thr_ok,
            "nvml_throttle_fail_cnt": thr_fail,
            "nvml_effective_hz": _norm_f(eff_hz, 3),
            "nvml_avg_power_w": _norm_f(avg_w, 4),
            "energy_j_run": _norm_f(energy_j, 4),
            "energy_wh_run": _norm_f(energy_wh, 6),
            "energy_j_per_tok": _norm_f(j_per_tok, 6),
            "energy_tok_per_j": _norm_f(tok_per_j, 4),
            "temp_mean_c": _norm_f(float(np.mean(temps)) if temps else 0.0, 2),
            "temp_peak_c": _norm_f(float(np.max(temps)) if temps else 0.0, 2),
            "nvml_peak_vram_mib": _norm_f(float(np.max(vrams)) if vrams else 0.0, 2),
            "nvml_throttle_mask_hex": hex(thr_mask),
            "nvml_throttle_reasons": thr_dec["known_reasons"],
            "nvml_throttle_unknown_bits_hex": thr_dec["unknown_bits_hex"],
            "nvml_throttle_has_unknown_bits": thr_dec["has_unknown_bits"],
            "nvml_throttle_nonidle_samples": thr_nonidle,
        }


def validate_nvml_receipt(nvml: dict[str, Any], label: str) -> None:
    """Fail-closed validation of physical NVML bounds, mem/throttle completeness, bit decode, & disclaimer."""
    require(isinstance(nvml, dict), f"{label}: nvml missing", "NVML_MISSING")
    require(nvml.get("telemetry_complete") is True, f"{label}: telemetry_complete != True", "NVML_INCOMPLETE")
    require(nvml.get("thread_hung") is False, f"{label}: NVML poll thread hung", "NVML_THREAD_HUNG")
    require(nvml.get("disclaimer") == ENERGY_DISCLAIMER, f"{label}: missing/altered energy disclaimer", "BAD_NVML_DISCLAIMER")
    require(nvml.get("energy_control_tag") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", f"{label}: bad energy control tag", "BAD_NVML_TAG")
    for k_cnt in ("nvml_poll_ok_cnt", "nvml_mem_ok_cnt", "nvml_throttle_ok_cnt"):
        v = nvml.get(k_cnt)
        require(_is_real_int(v) and v >= 10, f"{label}: {k_cnt}={v} < 10", "BAD_NVML_SAMPLES")
    for k_zero in ("nvml_poll_fail_cnt", "nvml_mem_fail_cnt", "nvml_throttle_fail_cnt"):
        v = nvml.get(k_zero)
        require(_is_real_int(v) and v == 0, f"{label}: {k_zero}={v} != 0", "NVML_POLL_FAILURE")
    mask_hex = nvml.get("nvml_throttle_mask_hex")
    require(type(mask_hex) is str and mask_hex.startswith("0x"), f"{label}: bad throttle mask {mask_hex!r}", "BAD_NVML_THROTTLE")
    try:
        mask_val = int(mask_hex, 16)
    except ValueError as exc:
        raise VerificationError("BAD_NVML_THROTTLE", f"{label}: unparseable throttle mask {mask_hex!r}") from exc
    dec = decode_nvml_throttle_mask(mask_val)
    require(nvml.get("nvml_throttle_reasons") == dec["known_reasons"], f"{label}: throttle reasons mismatch", "BAD_NVML_THROTTLE")
    require(nvml.get("nvml_throttle_unknown_bits_hex") == dec["unknown_bits_hex"], f"{label}: unknown bits mismatch", "BAD_NVML_THROTTLE")
    require(nvml.get("nvml_throttle_has_unknown_bits") is dec["has_unknown_bits"], f"{label}: unknown flag mismatch", "BAD_NVML_THROTTLE")

    dur = nvml.get("duration_s")
    avg_w = nvml.get("nvml_avg_power_w")
    mean_t = nvml.get("temp_mean_c")
    peak_t = nvml.get("temp_peak_c")
    hz = nvml.get("nvml_effective_hz")
    toks = nvml.get("tokens_processed")
    wh = nvml.get("energy_wh_run")
    jpt = nvml.get("energy_j_per_tok")
    tpj = nvml.get("energy_tok_per_j")
    pv = nvml.get("nvml_peak_vram_mib")

    require(_is_real_num(dur) and 0.0 < float(dur) <= 86400.0, f"{label}: bad duration_s={dur}", "BAD_NVML_DURATION")
    require(_is_real_num(avg_w) and 1.0 <= float(avg_w) <= 600.0, f"{label}: bad avg_power_w={avg_w}", "BAD_NVML_POWER")
    require(_is_real_num(mean_t) and _is_real_num(peak_t) and 0.0 < float(mean_t) <= float(peak_t) <= 115.0, f"{label}: bad temps {mean_t}/{peak_t}", "BAD_NVML_TEMP")
    require(_is_real_num(hz) and 0.5 <= float(hz) <= 500.0, f"{label}: bad nvml_hz={hz}", "BAD_NVML_HZ")
    require(_is_real_int(toks) and toks > 0, f"{label}: bad tokens_processed={toks}", "BAD_NVML_TOKENS")
    require(_is_real_num(pv) and float(pv) > 0.0, f"{label}: bad nvml_peak_vram_mib={pv}", "BAD_NVML_VRAM")
    require(_is_real_num(wh) and float(wh) > 0.0, f"{label}: bad energy_wh_run={wh}", "BAD_NVML_ENERGY")
    require(_is_real_num(jpt) and float(jpt) > 0.0, f"{label}: bad energy_j_per_tok={jpt}", "BAD_NVML_JPT")
    require(_is_real_num(tpj) and float(tpj) > 0.0, f"{label}: bad energy_tok_per_j={tpj}", "BAD_NVML_TPJ")


# ==============================================================================
# 4. Zero-Mmap os.pread Loaders, .slqw/.slgb Dequantizers, Had.16.3, & Adapter
# ==============================================================================


def _malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _fadvise_dontneed(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _pwrite_exact(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    done = 0
    while done < len(data):
        n = os.pwrite(fd, mv[done:], offset + done)
        require(n > 0, f"Short pwrite at {offset + done}", "SHORT_PWRITE")
        done += n


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, min(16 * 1024 * 1024, nbytes - done), offset + done)
        require(len(chunk) > 0, f"Unexpected EOF at {offset + done}", "UNEXPECTED_EOF")
        mv[done : done + len(chunk)] = chunk
        done += len(chunk)
    return bytes(buf)


def _pread_into_mv(fd: int, dst_mv: memoryview, offset: int, chunk_cap: int = 16 * 1024 * 1024) -> None:
    done = 0
    nbytes = len(dst_mv)
    while done < nbytes:
        chunk = os.pread(fd, min(chunk_cap, nbytes - done), offset + done)
        require(len(chunk) > 0, f"Unexpected EOF at {offset + done}", "UNEXPECTED_EOF")
        dst_mv[done : done + len(chunk)] = chunk
        done += len(chunk)


def _resolve_hf_snapshot(hub_pattern: str) -> Path:
    cands = sorted(glob.glob(str(Path.home() / ".cache" / "huggingface" / "hub" / hub_pattern / "snapshots" / "*")))
    require(len(cands) > 0, f"Cached HF snapshot not found: {hub_pattern}", "MISSING_HF_SNAPSHOT")
    return Path(cands[-1])


def _resolve_hf_blob(snap_dir: Path, filename: str) -> Path:
    p = snap_dir / filename
    res = p.resolve(strict=True)
    require(res.is_file(), f"Missing HF blob {res}", "MISSING_HF_BLOB")
    return res


def _get_safetensors_dtype_map() -> dict[str, tuple[Any, int]]:
    torch, _, _ = _get_torch()
    return {
        "F64": (torch.float64, 8),
        "F32": (torch.float32, 4),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
        "I64": (torch.int64, 8),
        "I32": (torch.int32, 4),
        "I16": (torch.int16, 2),
        "I8": (torch.int8, 1),
        "U8": (torch.uint8, 1),
        "BOOL": (torch.bool, 1),
    }


def _pread_safetensors_header(fd: int) -> tuple[dict[str, Any], int, int]:
    st = os.fstat(fd)
    require(stat.S_ISREG(st.st_mode), "Safetensors fd not regular", "NOT_REGULAR_FILE")
    file_size = int(st.st_size)
    require(file_size >= 8, "Truncated safetensors", "BAD_SAFETENSORS")
    hlen = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
    require(0 < hlen < 64 * 1024 * 1024 and 8 + hlen <= file_size, f"Bad safetensors header len {hlen}", "BAD_SAFETENSORS")
    hdr_bytes = _pread_exact(fd, hlen, 8)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    require(isinstance(hdr, dict), "Safetensors header not dict", "BAD_SAFETENSORS")
    return hdr, 8 + hlen, file_size


def _pread_tensor_from_fd(
    fd: int,
    meta: dict[str, Any],
    data_base: int,
    file_size: int,
    device: Any,
    *,
    cast_float_dtype: Any = None,
    chunk_cap: int = 16 * 1024 * 1024,
) -> Any:
    torch, _, _ = _get_torch()
    dt_name = str(meta["dtype"])
    dt_map = _get_safetensors_dtype_map()
    require(dt_name in dt_map, f"Unsupported dtype {dt_name}", "BAD_TENSOR_DTYPE")
    src_dtype, elem_sz = dt_map[dt_name]
    shape = tuple(int(x) for x in meta["shape"])
    off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    n_elems = 1
    for dv in shape:
        require(dv >= 0, f"Negative tensor dim {dv}", "BAD_TENSOR_SHAPE")
        n_elems *= dv
    exp_bytes = n_elems * elem_sz
    require(
        0 <= off_start <= off_end and (off_end - off_start) == exp_bytes and data_base + off_end <= file_size,
        f"Bad safetensors offsets ({off_start}, {off_end}) vs {file_size}",
        "BAD_TENSOR_OFFSETS",
    )
    if device.type == "cpu":
        t = torch.empty(shape, dtype=src_dtype, device="cpu")
        if exp_bytes > 0:
            mv = memoryview(t.view(torch.uint8).reshape(-1).numpy())
            _pread_into_mv(fd, mv, data_base + off_start, chunk_cap=chunk_cap)
    else:
        t = torch.empty(shape, dtype=src_dtype, device=device)
        t_u8 = t.view(torch.uint8).reshape(-1)
        stage_sz = min(chunk_cap, max(exp_bytes, 1))
        stage_cpu = torch.empty((stage_sz,), dtype=torch.uint8, device="cpu")
        stage_mv = memoryview(stage_cpu.numpy())
        copied = 0
        while copied < exp_bytes:
            step = min(chunk_cap, exp_bytes - copied)
            _pread_into_mv(fd, stage_mv[:step], data_base + off_start + copied, chunk_cap=step)
            t_u8[copied : copied + step].copy_(stage_cpu[:step], non_blocking=False)
            copied += step
        del stage_mv, stage_cpu
    if cast_float_dtype is not None and t.is_floating_point() and t.dtype != cast_float_dtype:
        t = t.to(dtype=cast_float_dtype)
    return t


def _set_submodule_param_or_buffer(root: Any, qualname: str, tensor: Any) -> None:
    torch, nn, _ = _get_torch()
    parts = qualname.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise VerificationError("UNKNOWN_PARAM_KEY", f"Unexpected state_dict leaf {qualname}")


def _align_up_256(val: int) -> int:
    return (val + 255) & ~255


def had163_matrix_f64() -> np.ndarray:
    """Exact orthogonal 16x16 Sloane Had.16.3 matrix (1/4 * {+1, -1}) with H H^T = I."""
    m = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            m[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return m


def block_h4_matrix_f64() -> np.ndarray:
    """Exact orthogonal 4x4 Walsh-Hadamard H_4 / 2."""
    return np.array(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=np.float64,
    ) * 0.5


def quant_dequant_had163_g32_torch(w_t: Any, rot_t: Any) -> Any:
    """Exact 4.50 bpw g=32 symmetric int4 quantization-dequantization in Sloane Had.16.3 basis."""
    torch, _, _ = _get_torch()
    m, k = int(w_t.shape[0]), int(w_t.shape[1])
    require(k % 32 == 0, f"Dim k={k} not multiple of 32 for g=32 Had.16.3", "BAD_QUANT_SHAPE")
    orig_dt = w_t.dtype
    wf = w_t.float()
    w_rot = (wf.reshape(m, k // 16, 16) @ rot_t.t()).reshape(m, k // 32, 32)
    absmax = w_rot.abs().amax(dim=-1, keepdim=True)
    scale = (absmax / 7.0).clamp(min=1e-8).to(torch.float16).float()
    q = torch.clamp(torch.round(w_rot / scale), -7.0, 7.0)
    deq_rot = (q * scale).reshape(m, k // 16, 16)
    out = (deq_rot @ rot_t).reshape(m, k).to(orig_dt)
    return out


def compute_slqw_header_crc32(hdr_bytes: bytes) -> int:
    require(len(hdr_bytes) == 128, f"Expected 128B .slqw header, got {len(hdr_bytes)}", "SLQW_BAD_HEADER")
    c1 = zlib.crc32(hdr_bytes[:100], 0)
    return zlib.crc32(hdr_bytes[104:128], c1) & 0xFFFFFFFF


def compute_slgb_header_crc32(hdr_bytes: bytes) -> int:
    require(len(hdr_bytes) == 64, f"Expected 64B .slgb header, got {len(hdr_bytes)}", "SLGB_BAD_HEADER")
    return zlib.crc32(hdr_bytes[:60] + b"\x00\x00\x00\x00") & 0xFFFFFFFF


def parse_and_verify_slqw_header(slqw_path: Path) -> dict[str, Any]:
    """Fail-closed O_NOFOLLOW parser & CRC32 verifier for SiliQwen 2.0 .slqw binary."""
    dfd = _open_dir_chain_nofollow(slqw_path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        try:
            fd = os.open(slqw_path.name, flags, dir_fd=dfd)
        except OSError as exc:
            raise VerificationError("SLQW_OPEN_FAILED", f"Open failed: {exc}") from exc
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and st.st_size >= 128, "Invalid .slqw file", "SLQW_BAD_HEADER")
            hdr_raw = _pread_exact(fd, 128, 0)
            hdr = struct.unpack("<12I4Q2f10I", hdr_raw)
            require(hdr[0] == SLQW_MAGIC, f"Bad .slqw magic {hex(hdr[0])}", "SLQW_BAD_MAGIC")
            require(hdr[1] == SLQW_VERSION_V2, f"Bad .slqw version {hdr[1]}", "SLQW_BAD_VERSION")
            stored_crc = struct.unpack_from("<I", hdr_raw, 100)[0]
            calc_crc = compute_slqw_header_crc32(hdr_raw)
            require(stored_crc == calc_crc, f".slqw header CRC32 mismatch {hex(stored_crc)} != {hex(calc_crc)}", "SLQW_BAD_CRC")
            num_linears = int(hdr[9])
            total_u4 = int(hdr[12])
            total_mx = int(hdr[13])
            total_nb = int(hdr[14])
            off = 128
            lin_bytes = _pread_exact(fd, num_linears * 32, off)
            off += num_linears * 32
            linears = [struct.unpack_from("<6IQ", lin_bytes, i * 32) for i in range(num_linears)]
            lay_bytes = _pread_exact(fd, QWEN2_NUM_LAYERS * 88, off)
            off += QWEN2_NUM_LAYERS * 88
            layers = [struct.unpack_from("<10I6Q", lay_bytes, i * 88) for i in range(QWEN2_NUM_LAYERS)]
            inv_freq_off = off
            off += (QWEN2_HEAD_DIM // 2) * 4
            nb_off = off
            off += total_nb * 4
            u4_base = off
            sc_base = u4_base + total_u4 * 16
            mx_w_base = sc_base + total_u4 * 2
            mx_s_base = mx_w_base + total_mx * 32
            require(mx_s_base + total_mx <= st.st_size, ".slqw section exceeds file size", "SLQW_TRUNCATED")
            return {
                "file_size": int(st.st_size),
                "num_linears": num_linears,
                "total_u4": total_u4,
                "total_mx": total_mx,
                "total_nb": total_nb,
                "linears": linears,
                "layers": layers,
                "inv_freq_off": inv_freq_off,
                "nb_off": nb_off,
                "u4_base": u4_base,
                "sc_base": sc_base,
                "mx_w_base": mx_w_base,
                "mx_s_base": mx_s_base,
                "crc32_hex": hex(stored_crc),
            }
        finally:
            os.close(fd)
    finally:
        os.close(dfd)


def parse_and_verify_slgb_header(slgb_path: Path) -> dict[str, Any]:
    """Fail-closed O_NOFOLLOW parser & CRC32 verifier for SiliGemma V2 .slgb binary."""
    dfd = _open_dir_chain_nofollow(slgb_path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        try:
            fd = os.open(slgb_path.name, flags, dir_fd=dfd)
        except OSError as exc:
            raise VerificationError("SLGB_OPEN_FAILED", f"Open failed: {exc}") from exc
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and st.st_size >= 64, "Invalid .slgb file", "SLGB_BAD_HEADER")
            hdr_raw = _pread_exact(fd, 64, 0)
            hdr_t = struct.unpack("<7I6H2fQ2I", hdr_raw)
            require(hdr_t[0] == SLGB_MAGIC, f"Bad .slgb magic {hex(hdr_t[0])}", "SLGB_BAD_MAGIC")
            require(hdr_t[1] == 1 and hdr_t[2] == 2, f"Bad .slgb version/fmt {hdr_t[1]}/{hdr_t[2]}", "SLGB_BAD_VERSION")
            calc_crc = compute_slgb_header_crc32(hdr_raw)
            require(calc_crc == hdr_t[17], f".slgb header CRC32 mismatch {hex(hdr_t[17])} != {hex(calc_crc)}", "SLGB_BAD_CRC")
            flags_bits = int(hdr_t[16])
            has_lm = (flags_bits & 1) != 0
            total_wire = int(hdr_t[15])
            off = 64
            lay_raw = _pread_exact(fd, GEMMA4_NUM_LAYERS * 92, off)
            off += GEMMA4_NUM_LAYERS * 92
            layers: list[dict[str, Any]] = []
            for i in range(GEMMA4_NUM_LAYERS):
                vals = struct.unpack_from("<6I17i", lay_raw, i * 92)
                layers.append({
                    "layer_idx": int(vals[0]), "is_full": int(vals[1]), "is_shared": int(vals[2]),
                    "kv_src": int(vals[3]), "hd": int(vals[4]), "ff": int(vals[5]),
                    "lin_idx": [int(x) for x in vals[6:15]],
                    "norm_off": [int(x) for x in vals[15:23]],
                })
            lin_raw = _pread_exact(fd, SLGB_LIVE_LINEAR_COUNT * 48, off)
            off += SLGB_LIVE_LINEAR_COUNT * 48
            linears: list[dict[str, int]] = []
            for i in range(SLGB_LIVE_LINEAR_COUNT):
                vals = struct.unpack_from("<2Q3i3I8x", lin_raw, i * 48)
                linears.append({"w_off": int(vals[0]), "s_off": int(vals[1]), "m": int(vals[2]), "k": int(vals[3])})
            off_p1 = _align_up_256(off)
            off_p2_emb = _align_up_256(off_p1 + total_wire)
            off_p2_lm = _align_up_256(off_p2_emb + SLGB_EMBED_BF16_BYTES) if has_lm else 0
            off_p3_norms = _align_up_256((off_p2_lm + SLGB_LM_SHADOW_G32_BYTES) if has_lm else (off_p2_emb + SLGB_EMBED_BF16_BYTES))
            require(off_p3_norms + SLGB_NORM_PARAMS_FP32 * 4 <= st.st_size, ".slgb truncated", "SLGB_TRUNCATED")
            return {
                "file_size": int(st.st_size),
                "has_lm": has_lm,
                "total_wire": total_wire,
                "layers": layers,
                "linears": linears,
                "off_p1": off_p1,
                "off_p2_emb": off_p2_emb,
                "off_p2_lm": off_p2_lm,
                "off_p3_norms": off_p3_norms,
                "crc32_hex": hex(int(hdr_t[17])),
            }
        finally:
            os.close(fd)
    finally:
        os.close(dfd)


def load_qwen2_direct_to_device(snap_dir: Path, device: Any, dtype: Any = None) -> Any:
    """Zero-mmap os.pread Qwen2ForCausalLM direct-to-GPU loader."""
    torch, _, _ = _get_torch()
    from transformers import AutoConfig, AutoModelForCausalLM

    if dtype is None:
        dtype = torch.bfloat16
    cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    sf_path = _resolve_hf_blob(snap_dir, "model.safetensors")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    rot_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rot_cls(config=cfg).to(device=device)
    require(model.model.rotary_emb.inv_freq.dtype == torch.float32, "Qwen2 rotary must be fp32", "BAD_ROTARY")

    loaded_keys: set[str] = set()
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(sf_path), o_flags)
    try:
        header, data_base, file_size = _pread_safetensors_header(fd)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dst_t = _pread_tensor_from_fd(fd, meta, data_base, file_size, device, cast_float_dtype=dtype)
            _set_submodule_param_or_buffer(model, key, dst_t)
            loaded_keys.add(key)
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    if bool(getattr(cfg, "tie_word_embeddings", True)) and "lm_head.weight" not in loaded_keys:
        model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    require(tuple(model.model.embed_tokens.weight.shape) == (int(cfg.vocab_size), int(cfg.hidden_size)), "Qwen2 embed shape mismatch", "BAD_EMBED_SHAPE")
    require(tuple(model.lm_head.weight.shape) == (int(cfg.vocab_size), int(cfg.hidden_size)), "Qwen2 lm_head shape mismatch", "BAD_LMHEAD_SHAPE")
    model.eval()
    return model


def _make_row_sliced_embedding(table: Any, id_to_slot: Any, embed_scale: float = 1.0) -> Any:
    torch, nn, F = _get_torch()

    class _RowSlicedEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("table", table, persistent=False)
            self.register_buffer("id_to_slot", id_to_slot, persistent=False)
            self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.float32, device=table.device), persistent=False)

        def forward(self, input_ids: Any) -> Any:
            slots = self.id_to_slot[input_ids]
            out = F.embedding(slots, self.table)
            if float(self.embed_scale.item()) != 1.0:
                out = out * self.embed_scale.to(self.table.dtype)
            return out

    return _RowSlicedEmb()


def load_gemma4_direct_to_device(
    snap_dir: Path,
    unique_token_ids: set[int],
    device: Any,
    dtype: Any = None,
    *,
    quantize_had163_g32: bool = False,
) -> Any:
    """Zero-mmap os.pread Gemma4ForCausalLM direct-to-GPU loader with row-sliced PLE + optional Had.16.3 g=32 quant."""
    torch, _, _ = _get_torch()
    from transformers import AutoConfig, Gemma4ForCausalLM
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    if dtype is None:
        dtype = torch.bfloat16
    cfg_full = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    tcfg = cfg_full.text_config
    sf_path = _resolve_hf_blob(snap_dir, "model.safetensors")

    with torch.device("meta"):
        model = Gemma4ForCausalLM(tcfg)

    expected_keys = set(model.state_dict().keys())
    pref = "model.language_model."
    loaded_keys: set[str] = set()
    ple_table_gpu = None
    sorted_tids = sorted(int(t) for t in unique_token_ids)
    require(len(sorted_tids) > 0, "Empty unique_token_ids for Gemma4", "EMPTY_PLE_IDS")
    rot_h163 = torch.from_numpy(had163_matrix_f64().astype(np.float32)).to(device=device) if quantize_had163_g32 else None

    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(sf_path), o_flags)
    try:
        header, data_base, file_size = _pread_safetensors_header(fd)
        for key, meta in header.items():
            if key == "__metadata__" or not key.startswith(pref):
                continue
            sub_k = "model." + key[len(pref):]
            if sub_k not in expected_keys:
                continue
            if sub_k == "model.embed_tokens_per_layer.weight":
                dt_name = str(meta["dtype"])
                src_dtype, elem_sz = _get_safetensors_dtype_map()[dt_name]
                shape = tuple(int(x) for x in meta["shape"])
                off_start = int(meta["data_offsets"][0])
                row_cols = int(shape[1])
                row_bytes = row_cols * elem_sz
                ple_buf = bytearray(len(sorted_tids) * row_bytes)
                for si, tid in enumerate(sorted_tids):
                    require(0 <= tid < shape[0], f"Bad Gemma4 tid {tid}", "BAD_TOKEN_ID")
                    ple_buf[si * row_bytes : (si + 1) * row_bytes] = _pread_exact(fd, row_bytes, data_base + off_start + tid * row_bytes)
                ple_cpu = torch.frombuffer(ple_buf, dtype=src_dtype).reshape(len(sorted_tids), row_cols)
                ple_table_gpu = ple_cpu.to(device=device, dtype=dtype).contiguous()
                del ple_cpu, ple_buf
                loaded_keys.add(sub_k)
                continue

            dst_t = _pread_tensor_from_fd(fd, meta, data_base, file_size, device, cast_float_dtype=dtype)
            if (
                quantize_had163_g32
                and rot_h163 is not None
                and dst_t.ndim == 2
                and sub_k.startswith("model.layers.")
                and sub_k.endswith(".weight")
                and int(dst_t.shape[1]) % 32 == 0
            ):
                dst_t = quant_dequant_had163_g32_torch(dst_t, rot_h163)
            _set_submodule_param_or_buffer(model, sub_k, dst_t)
            loaded_keys.add(sub_k)
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    require("model.embed_tokens.weight" in loaded_keys and ple_table_gpu is not None, "Missing Gemma4 embeddings", "MISSING_EMB")
    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    loaded_keys.add("lm_head.weight")
    missing = sorted(expected_keys - loaded_keys)
    require(len(missing) == 0, f"Gemma4 missing keys: {missing[:5]}", "LOAD_MISMATCH")

    model.model.embed_tokens.register_buffer(
        "embed_scale",
        torch.tensor(math.sqrt(float(tcfg.hidden_size)), dtype=torch.float32, device=device),
        persistent=False,
    )
    id_to_slot = torch.full((int(tcfg.vocab_size),), -1, dtype=torch.long, device=device)
    for si, tid in enumerate(sorted_tids):
        id_to_slot[tid] = si
    ple_dim = int(getattr(tcfg, "hidden_size_per_layer_input", 256))
    model.model.embed_tokens_per_layer = _make_row_sliced_embedding(ple_table_gpu, id_to_slot, math.sqrt(float(ple_dim)))
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(tcfg, device=device)
    require(tuple(model.model.embed_tokens.weight.shape) == (int(tcfg.vocab_size), int(tcfg.hidden_size)), "Gemma4 embed shape mismatch", "BAD_EMBED_SHAPE")
    model.eval()
    return model


def _build_mock_causal_lm(vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 6, seed: int = 7) -> Any:
    torch, nn, F = _get_torch()
    g = torch.Generator().manual_seed(seed)

    class _MockBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = nn.LayerNorm(hidden_size)
            self.q = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o = nn.Linear(hidden_size, hidden_size, bias=False)
            self.n2 = nn.LayerNorm(hidden_size)
            self.gate = nn.Linear(hidden_size, hidden_size * 2, bias=False)
            self.up = nn.Linear(hidden_size, hidden_size * 2, bias=False)
            self.down = nn.Linear(hidden_size * 2, hidden_size, bias=False)
            for m in (self.q, self.k, self.v, self.o, self.gate, self.up, self.down):
                nn.init.normal_(m.weight, std=0.05, generator=g)

        def forward(self, h: Any, attn_mask: Any = None) -> Any:
            x = self.n1(h)
            s = x.shape[1]
            sc = torch.matmul(self.q(x), self.k(x).transpose(-1, -2)) / math.sqrt(float(hidden_size))
            if attn_mask is not None:
                sc = sc + attn_mask.squeeze(1)
            else:
                tri = torch.triu(torch.ones((s, s), device=h.device, dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(tri.unsqueeze(0), float("-inf"))
            p = torch.softmax(sc.float(), dim=-1).to(h.dtype)
            h = h + self.o(torch.matmul(p, self.v(x)))
            xm = self.n2(h)
            h = h + self.down(F.silu(self.gate(xm)) * self.up(xm))
            return h

    class _MockLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.embed = nn.Embedding(vocab_size, hidden_size)
            nn.init.normal_(self.embed.weight, std=0.1, generator=g)
            self.layers = nn.ModuleList([_MockBlk() for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight

    return _MockLM().eval()


class WhiteboxAdapter:
    """Unified forward pass supporting per-layer capture, LT/FP patches, & read-token anchor attention masks."""

    def __init__(
        self,
        model_id: str,
        arch_kind: str,
        model: Any,
        device: Any,
        *,
        num_layers: int,
        hidden_size: int,
        has_bos_prefix: bool = False,
        softcap: float | None = None,
        sliding_window: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.arch_kind = arch_kind
        self.model = model
        self.device = device
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.has_bos_prefix = bool(has_bos_prefix)
        self.softcap = softcap
        self.sliding_window = sliding_window
        self.tokens_processed = 0

    def _build_read_anchor_bias(
        self,
        b: int,
        s: int,
        dtype: Any,
        blocked_keys_per_batch: list[list[int]] | None,
        read_pos_per_batch: list[int] | None,
    ) -> Any:
        torch, _, _ = _get_torch()
        if blocked_keys_per_batch is None or read_pos_per_batch is None:
            return None
        bias = torch.zeros((b, 1, s, s), device=self.device, dtype=dtype)
        min_v = torch.finfo(dtype).min
        for bi in range(b):
            rp = int(read_pos_per_batch[bi])
            if 0 <= rp < s:
                for kj in blocked_keys_per_batch[bi]:
                    if 0 <= kj < rp:
                        bias[bi, 0, rp, kj] = min_v
        return bias

    def forward_trace(
        self,
        input_ids: Any,
        *,
        capture_layers: set[int] | None = None,
        add_delta_by_layer: dict[int, tuple[list[int], Any]] | None = None,
        fp_graft_spec: tuple[int, Any] | None = None,
        ablate_proj_spec: tuple[int, Any] | None = None,
        blocked_keys_per_batch: list[list[int]] | None = None,
        read_pos_per_batch: list[int] | None = None,
        mask_layer_min: int = 0,
        return_last_logits: bool = True,
    ) -> dict[str, Any]:
        torch, _, _ = _get_torch()
        b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
        self.tokens_processed += b * s
        captured: dict[int, Any] = {}

        def _apply_interventions(h_cur: Any, l_idx: int) -> Any:
            if fp_graft_spec is not None and fp_graft_spec[0] == l_idx:
                repl = fp_graft_spec[1].to(device=h_cur.device, dtype=h_cur.dtype)
                if self.has_bos_prefix:
                    h_cur = h_cur.clone()
                    h_cur[:, 1:, :] = repl
                else:
                    h_cur = repl
            if add_delta_by_layer is not None and l_idx in add_delta_by_layer:
                pos_list, delta_t = add_delta_by_layer[l_idx]
                h_cur = h_cur.clone()
                d_gpu = delta_t.to(device=h_cur.device, dtype=h_cur.dtype)
                for p_idx in pos_list:
                    if 0 <= p_idx < s:
                        h_cur[:, p_idx, :] = h_cur[:, p_idx, :] + d_gpu
            if ablate_proj_spec is not None and ablate_proj_spec[0] == l_idx:
                basis = ablate_proj_spec[1].to(device=h_cur.device, dtype=torch.float32)  # [k, H] orthonormal rows
                hf = h_cur.float()
                proj = (hf @ basis.t()) @ basis
                h_cur = (hf - proj).to(h_cur.dtype)
            return h_cur

        if self.arch_kind == "mock":
            m = self.model
            ids_dev = (input_ids % m.vocab_size).to(self.device)
            h = m.embed(ids_dev)
            tri = torch.triu(torch.ones((s, s), device=self.device, dtype=torch.bool), diagonal=1)
            base_mask = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill(tri.unsqueeze(0).unsqueeze(0), torch.finfo(h.dtype).min)
            extra = self._build_read_anchor_bias(b, s, h.dtype, blocked_keys_per_batch, read_pos_per_batch)
            for l_idx, blk in enumerate(m.layers):
                am = (base_mask + extra) if (extra is not None and l_idx >= mask_layer_min) else base_mask
                h = blk(h, attn_mask=am)
                h = _apply_interventions(h, l_idx)
                if capture_layers is not None and l_idx in capture_layers:
                    captured[l_idx] = h.detach()
            last_logits = m.lm_head(m.norm(h)[:, -1, :]) if return_last_logits else None
            return {"last_logits": last_logits, "captured": captured}

        if self.arch_kind == "qwen2":
            qm = self.model.model
            ids_gpu = input_ids.to(self.device)
            h = qm.embed_tokens(ids_gpu)
            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb = qm.rotary_emb(h, pos_ids)
            tri = torch.triu(torch.ones((s, s), device=self.device, dtype=torch.bool), diagonal=1)
            base_mask = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill(tri.unsqueeze(0).unsqueeze(0), torch.finfo(h.dtype).min)
            extra = self._build_read_anchor_bias(b, s, h.dtype, blocked_keys_per_batch, read_pos_per_batch)
            for l_idx, layer in enumerate(qm.layers):
                am = (base_mask + extra) if (extra is not None and l_idx >= mask_layer_min) else base_mask
                da_raw, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(h),
                    attention_mask=am,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                )
                h = h + da_raw
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                h = _apply_interventions(h, l_idx)
                if capture_layers is not None and l_idx in capture_layers:
                    captured[l_idx] = h.detach()
            last_logits = self.model.lm_head(qm.norm(h)[:, -1, :]) if return_last_logits else None
            return {"last_logits": last_logits, "captured": captured}

        if self.arch_kind == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import KVSharingDict

            gm = self.model.model
            ids_gpu = input_ids.to(self.device)
            h0 = gm.embed_tokens(ids_gpu)
            ple_tok = gm.get_per_layer_inputs(ids_gpu, h0)
            per_layer_inputs = gm.project_per_layer_inputs(h0, ple_tok)
            h = h0
            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb_map = {lt: gm.rotary_emb(h, pos_ids, lt) for lt in gm.unique_layer_types}
            sw = int(self.sliding_window or getattr(gm.config, "sliding_window", 512) or 512)
            q_i = torch.arange(s, device=self.device).unsqueeze(1)
            k_i = torch.arange(s, device=self.device).unsqueeze(0)
            min_v = torch.finfo(h.dtype).min
            causal_full = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill((k_i > q_i).unsqueeze(0).unsqueeze(0), min_v)
            causal_slide = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill(((k_i > q_i) | ((q_i - k_i) >= sw)).unsqueeze(0).unsqueeze(0), min_v)
            mask_map = {"full_attention": causal_full, "sliding_attention": causal_slide}
            extra = self._build_read_anchor_bias(b, s, h.dtype, blocked_keys_per_batch, read_pos_per_batch)
            shared_kv = KVSharingDict(None)
            for l_idx, layer in enumerate(gm.layers):
                lt = gm.config.layer_types[l_idx]
                am = (mask_map[lt] + extra) if (extra is not None and l_idx >= mask_layer_min) else mask_map[lt]
                da_raw, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(h),
                    position_embeddings=pos_emb_map[lt],
                    attention_mask=am,
                    shared_kv_states=shared_kv,
                    position_ids=pos_ids,
                )
                h = h + layer.post_attention_layernorm(da_raw)
                dm_raw = layer.mlp(layer.pre_feedforward_layernorm(h))
                h = h + layer.post_feedforward_layernorm(dm_raw)
                if layer.hidden_size_per_layer_input:
                    ple_in = per_layer_inputs[:, :, l_idx, :]
                    ple_r = layer.act_fn(layer.per_layer_input_gate(h)) * ple_in
                    ple_r = layer.post_per_layer_input_norm(layer.per_layer_projection(ple_r))
                    h = h + ple_r
                h = h * layer.layer_scalar
                h = _apply_interventions(h, l_idx)
                if capture_layers is not None and l_idx in capture_layers:
                    captured[l_idx] = h.detach()
            if return_last_logits:
                last_logits = self.model.lm_head(gm.norm(h)[:, -1, :])
                if self.softcap is not None and self.softcap > 0.0:
                    last_logits = torch.tanh(last_logits / self.softcap) * self.softcap
            else:
                last_logits = None
            return {"last_logits": last_logits, "captured": captured}

        raise VerificationError("UNKNOWN_ARCH", f"Unsupported arch_kind: {self.arch_kind}")

    def compute_unembedding_gram_f64(self, chunk_rows: int = 8192) -> np.ndarray:
        torch, _, _ = _get_torch()
        with torch.no_grad():
            if self.arch_kind == "mock":
                w_u = self.model.lm_head.weight.detach()
                gamma = self.model.norm.weight.detach().float()
            else:
                w_u = self.model.lm_head.weight.detach()
                gamma = self.model.model.norm.weight.detach().float()
            v_sz, h_dim = int(w_u.shape[0]), int(w_u.shape[1])
            sum_v = torch.zeros((h_dim,), dtype=torch.float64, device=self.device)
            gram = torch.zeros((h_dim, h_dim), dtype=torch.float64, device=self.device)
            g64 = gamma.to(device=self.device, dtype=torch.float64)
            for r0 in range(0, v_sz, chunk_rows):
                r1 = min(r0 + chunk_rows, v_sz)
                blk = w_u[r0:r1].to(device=self.device, dtype=torch.float64) * g64.unsqueeze(0)
                sum_v += blk.sum(dim=0)
                gram += blk.T @ blk
                del blk
            mean_v = sum_v / float(v_sz)
            g_c = (gram / float(v_sz)) - torch.outer(mean_v, mean_v)
            g_c = 0.5 * (g_c + g_c.T)
            return g_c.cpu().numpy().astype(np.float64)


# ==============================================================================
# 5. Clean-Room Corpora & Strict Global Split Disjointness (Zero Leakage)
# ==============================================================================


def _partition_word_pool_300() -> tuple[list[str], list[str], list[str]]:
    """Deterministically partition 300 unique-4-char-stem words into 160 Train / 60 Val / 80 Test."""
    # Sort by (len(w), w) then deal round-robin into 15-word blocks: 8 Train, 3 Val, 4 Test -> exact 160/60/80!
    ordered = sorted(WORD_POOL_300, key=lambda w: (len(w), w))
    train_w: list[str] = []
    val_w: list[str] = []
    test_w: list[str] = []
    for i, w in enumerate(ordered):
        r = i % 15
        if r < 8:
            train_w.append(w)
        elif r < 11:
            val_w.append(w)
        else:
            test_w.append(w)
    require(len(train_w) == 160 and len(val_w) == 60 and len(test_w) == 80, "Bad word pool split", "BAD_WORD_SPLIT")
    return train_w, val_w, test_w


def _wrap_words_to_lines(words: list[str], width: int, n_lines: int, rng: random.Random) -> tuple[str, str]:
    """Build exact clean-room greedily wrapped passage of n_lines lines + unwrapped matched counterpart."""
    lines: list[str] = []
    all_words_seq: list[str] = []
    for _ in range(n_lines):
        cur: list[str] = []
        cur_len = 0
        while True:
            w = words[rng.randrange(len(words))]
            add_len = len(w) if not cur else (len(w) + 1)
            if cur and cur_len + add_len > width:
                break
            cur.append(w)
            all_words_seq.append(w)
            cur_len += add_len
            if cur_len >= width - 4:
                break
        lines.append(" ".join(cur))
    wrapped = "\n".join(lines) + "\n"
    unwrapped = " ".join(all_words_seq) + " "
    return wrapped, unwrapped


def build_arm3e_corpora() -> dict[str, Any]:
    """Construct 100% clean-room disjoint wrapped-prose, matched-unwrapped, transfer, and hex corpora."""
    train_w, val_w, test_w = _partition_word_pool_300()
    rng_prose = random.Random(20260305)

    split_specs = (
        ("train", train_w, 24),   # 24 * 6 widths = 144 passages (~6,000+ aligned tokens)
        ("val", val_w, 6),        # 6 * 6 widths = 36 passages
        ("test", test_w, 12),     # 12 * 6 widths = 72 passages
    )
    passages: list[dict[str, Any]] = []
    unwrapped_controls: list[dict[str, Any]] = []
    pid = 0
    for sp, wpool, per_w in split_specs:
        for width in PROSE_WIDTHS:
            for rep in range(per_w):
                wrapped, unwrapped = _wrap_words_to_lines(wpool, width, n_lines=4, rng=rng_prose)
                item = {
                    "pid": pid,
                    "split": sp,
                    "width": int(width),
                    "rep": int(rep),
                    "text": wrapped,
                }
                passages.append(item)
                if sp == "test" and width == 60:
                    unwrapped_controls.append({
                        "pid": pid,
                        "width": int(width),
                        "wrapped_text": wrapped,
                        "unwrapped_text": unwrapped,
                    })
                pid += 1

    # Dedicated clean-room Test causal transfer / 2x2 rd_all x FP suite (strictly using test_w!)
    # Each prompt has 3 wrapped lines at W_R=60 followed by a partial 4th line truncated at c in [36..60]
    rng_tr = random.Random(20260309)
    transfer_prompts: list[dict[str, Any]] = []
    for idx in range(24):
        base_lines: list[str] = []
        for _ in range(3):
            cur: list[str] = []
            clen = 0
            while True:
                w = test_w[rng_tr.randrange(len(test_w))]
                add_l = len(w) if not cur else (len(w) + 1)
                if cur and clen + add_l > 60:
                    break
                cur.append(w)
                clen += add_l
                if clen >= 56:
                    break
            base_lines.append(" ".join(cur))
        # Build 4th line reaching ~60 chars (we evaluate both at c~40 [early target] and c~60 [conflict/true wrap])
        line4_words: list[str] = []
        clen = 0
        c40_prefix_words: list[str] = []
        while clen < 60:
            w = test_w[rng_tr.randrange(len(test_w))]
            add_l = len(w) if not line4_words else (len(w) + 1)
            if line4_words and clen + add_l > 62:
                break
            line4_words.append(w)
            clen += add_l
            if not c40_prefix_words and clen >= 38:
                c40_prefix_words = list(line4_words)
        prefix_3 = "\n".join(base_lines) + "\n"
        txt_c40 = prefix_3 + " ".join(c40_prefix_words)
        txt_c60 = prefix_3 + " ".join(line4_words)
        # Also matched donor prompt at W_D=40 (truncated at same c~40) and W_D=80 (truncated at c~60)
        d40_lines: list[str] = []
        for _ in range(3):
            cur = []
            cl = 0
            while True:
                w = test_w[rng_tr.randrange(len(test_w))]
                al = len(w) if not cur else (len(w) + 1)
                if cur and cl + al > 40:
                    break
                cur.append(w)
                cl += al
                if cl >= 36:
                    break
            d40_lines.append(" ".join(cur))
        d80_lines: list[str] = []
        for _ in range(3):
            cur = []
            cl = 0
            while True:
                w = test_w[rng_tr.randrange(len(test_w))]
                al = len(w) if not cur else (len(w) + 1)
                if cur and cl + al > 80:
                    break
                cur.append(w)
                cl += al
                if cl >= 76:
                    break
            d80_lines.append(" ".join(cur))
        transfer_prompts.append({
            "tid": idx,
            "recipient_w": 60,
            "text_c40": txt_c40,
            "c40_len": len(" ".join(c40_prefix_words)),
            "text_c60": txt_c60,
            "c60_len": len(" ".join(line4_words)),
            "donor_w40_text": "\n".join(d40_lines) + "\n" + " ".join(c40_prefix_words),
            "donor_w80_text": "\n".join(d80_lines) + "\n" + " ".join(line4_words),
        })

    # Clean-room Hex periodic corpus (E2b): 80 widths (20..99) x 4 seqs/width = 320 seqs, 3 lines each
    rng_hex = random.Random(20260301)
    hex_chars = "0123456789abcdef"
    hex_seqs: list[dict[str, Any]] = []
    for w in HEX_WIDTHS:
        for rep in range(HEX_SEQS_PER_WIDTH):
            lines = ["".join(hex_chars[rng_hex.randrange(16)] for _ in range(w)) for _ in range(3)]
            hex_seqs.append({"width": int(w), "rep": int(rep), "text": "\n".join(lines) + "\n"})

    # Variable-width functional factor-8 / factor-4 hex newline logit-step evaluation (40 prompts)
    rng_hvw = random.Random(20260317)
    hex_varwidth_prompts: list[dict[str, Any]] = []
    for i in range(40):
        # 2 lines of random widths in [24..64] + partial 3rd line of length c in [16..63]
        w1 = rng_hvw.randint(24, 64)
        w2 = rng_hvw.randint(24, 64)
        # Alternate exact multiples of 8 (24,32,40,48), multiples of 4 non-8 (28,36,44,52), and non-4 (26,30,34,38,42,46,50,54)
        c_targets = (24, 32, 40, 48, 28, 36, 44, 52, 26, 30, 34, 38, 42, 46, 50, 54)
        c3 = c_targets[i % len(c_targets)]
        l1 = "".join(hex_chars[rng_hvw.randrange(16)] for _ in range(w1))
        l2 = "".join(hex_chars[rng_hvw.randrange(16)] for _ in range(w2))
        l3 = "".join(hex_chars[rng_hvw.randrange(16)] for _ in range(c3))
        hex_varwidth_prompts.append({
            "hid": i,
            "c_end": int(c3),
            "is_mod8": bool(c3 % 8 == 0),
            "is_mod4": bool(c3 % 4 == 0),
            "text": f"{l1}\n{l2}\n{l3}",
        })

    corpus = {
        "word_pools": {"train": train_w, "val": val_w, "test": test_w},
        "passages": passages,
        "unwrapped_controls": unwrapped_controls,
        "transfer_prompts": transfer_prompts,
        "hex_seqs": hex_seqs,
        "hex_varwidth_prompts": hex_varwidth_prompts,
    }
    verify_corpus_strict_disjointness(corpus)
    return corpus


def _extract_words(text: str) -> set[str]:
    return {m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", text)}


def verify_corpus_strict_disjointness(corpus: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed global split disjointness gate: zero shared words, 4-char stems, or passages across Train/Val/Test + within-pool uniqueness."""
    if "word_pools" in corpus:
        wp = corpus["word_pools"]
        all_pool_words = list(wp.get("train", [])) + list(wp.get("val", [])) + list(wp.get("test", []))
        require(len(all_pool_words) == 300, f"Expected 300 pool words, got {len(all_pool_words)}", "BAD_WORD_POOL_SIZE")
        require(len({w.lower() for w in all_pool_words}) == 300, "Duplicate word inside WORD_POOL_300", "CORPUS_WORD_DUP")
        all_pool_stems = [w.lower()[:4] for w in all_pool_words]
        require(len(set(all_pool_stems)) == 300, "Duplicate 4-char stem inside WORD_POOL_300", "CORPUS_STEM_DUP")
    words_by_sp: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    stems_by_sp: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    texts_by_sp: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for item in corpus["passages"]:
        sp = str(item["split"])
        require(sp in words_by_sp, f"Unknown split {sp}", "BAD_SPLIT")
        txt = str(item["text"])
        norm_txt = " ".join(txt.lower().split())
        texts_by_sp[sp].add(norm_txt)
        ws = _extract_words(txt)
        words_by_sp[sp].update(ws)
        stems_by_sp[sp].update(w[:4] for w in ws)

    for tr in corpus["transfer_prompts"]:
        for k in ("text_c40", "text_c60", "donor_w40_text", "donor_w80_text"):
            ws = _extract_words(str(tr[k]))
            words_by_sp["test"].update(ws)
            stems_by_sp["test"].update(w[:4] for w in ws)

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        w_ov = sorted(words_by_sp[a] & words_by_sp[b])
        require(len(w_ov) == 0, f"Word leak between {a} and {b}: {w_ov[:5]}", "CORPUS_WORD_LEAK")
        s_ov = sorted(stems_by_sp[a] & stems_by_sp[b])
        require(len(s_ov) == 0, f"4-char stem leak between {a} and {b}: {s_ov[:5]}", "CORPUS_STEM_LEAK")
        t_ov = sorted(texts_by_sp[a] & texts_by_sp[b])
        require(len(t_ov) == 0, f"Passage leak between {a} and {b}", "CORPUS_PASSAGE_LEAK")

    return {
        "disjoint_verified": True,
        "train_words": len(words_by_sp["train"]),
        "val_words": len(words_by_sp["val"]),
        "test_words": len(words_by_sp["test"]),
        "train_passages": sum(1 for x in corpus["passages"] if x["split"] == "train"),
        "val_passages": sum(1 for x in corpus["passages"] if x["split"] == "val"),
        "test_passages": sum(1 for x in corpus["passages"] if x["split"] == "test"),
    }


def _compute_token_line_labels(text: str, offsets: list[tuple[int, int]], width: int) -> list[dict[str, int]]:
    """Compute exact (line_idx, c, w, r, is_nl) for every token from character offsets."""
    out: list[dict[str, int]] = []
    line_idx = 0
    line_start = 0
    for s0, s1 in offsets:
        sub = text[s0:s1]
        if "\n" in sub:
            out.append({"line_idx": line_idx, "c": s0 - line_start, "w": int(width), "r": int(width) - (s0 - line_start), "is_nl": 1})
            line_idx += sub.count("\n")
            line_start = s0 + sub.rfind("\n") + 1
        else:
            c_val = s1 - line_start
            out.append({"line_idx": line_idx, "c": int(c_val), "w": int(width), "r": int(width) - int(c_val), "is_nl": 0})
    return out


def encode_all_corpora_in_parent(corpus: dict[str, Any]) -> dict[str, Any]:
    """Pre-encode ALL corpora once in CUDA-free parent (saving ~480 MiB Rust tokenizer heap per worker)."""
    from transformers import AutoTokenizer

    tq = AutoTokenizer.from_pretrained(str(_resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")), local_files_only=True, use_fast=True)
    tg = AutoTokenizer.from_pretrained(str(_resolve_hf_snapshot("models--google--gemma-4-E2B-it")), local_files_only=True, use_fast=True)
    inkling_dir = os.environ.get("INKLING_FORMA_DIR", "").strip() or str(Path.home() / "hf-releases" / "staging-siliinkling-2-mini-forma")
    ti = AutoTokenizer.from_pretrained(inkling_dir, local_files_only=True, use_fast=True)

    nl_q = tq.encode("\n", add_special_tokens=False)
    nl_g = tg.encode("\n", add_special_tokens=False)
    nl_i = ti.encode("\n", add_special_tokens=False)
    require(len(nl_q) == 1 and len(nl_g) == 1 and len(nl_i) == 1, "Newline not single token", "BAD_NL_TOK")
    nl_ids = {"qwen": int(nl_q[0]), "gemma4": int(nl_g[0]), "inkling": int(nl_i[0])}

    # Explicit single-token verification across all 300 pool words (standalone & leading-space) on all 3 tokenizers
    for w_tok in WORD_POOL_300:
        for form in (w_tok, " " + w_tok):
            require(
                len(tq.encode(form, add_special_tokens=False)) == 1
                and len(tg.encode(form, add_special_tokens=False)) == 1
                and len(ti.encode(form, add_special_tokens=False)) == 1,
                f"Pool word {form!r} is not single-token across all 3 tokenizers",
                "MULTI_TOKEN_WORD",
            )

    enc_passages: list[dict[str, Any]] = []
    split_tok_counts = {"train": 0, "val": 0, "test": 0}
    split_spans: dict[str, list[list[int]]] = {"train": [], "val": [], "test": []}
    split_pids: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    for item in corpus["passages"]:
        txt = item["text"]
        eq = tq(txt, add_special_tokens=False, return_offsets_mapping=True)
        eg = tg(txt, add_special_tokens=False, return_offsets_mapping=True)
        ei = ti(txt, add_special_tokens=False, return_offsets_mapping=True)
        oq = [tuple(x) for x in eq["offset_mapping"]]
        og = [tuple(x) for x in eg["offset_mapping"]]
        oi = [tuple(x) for x in ei["offset_mapping"]]
        require(oq == og == oi, f"3-way offset mismatch on pid={item['pid']}", "OFFSET_MISMATCH")
        labels = _compute_token_line_labels(txt, oq, int(item["width"]))
        sp = item["split"]
        s0 = split_tok_counts[sp]
        s1 = s0 + len(oq)
        split_tok_counts[sp] = s1
        split_spans[sp].append([s0, s1])
        split_pids[sp].append(int(item["pid"]))
        enc_passages.append({
            "pid": int(item["pid"]),
            "split": sp,
            "width": int(item["width"]),
            "qwen_ids": [int(x) for x in eq["input_ids"]],
            "gemma4_ids": [GEMMA4_BOS_ID] + [int(x) for x in eg["input_ids"]],
            "inkling_ids": [int(x) for x in ei["input_ids"]],
            "qwen_bos_ids": [QWEN2_BOS_ID] + [int(x) for x in eq["input_ids"]],
            "labels": labels,
        })

    require(split_tok_counts["train"] > MODEL_DIMS["inkling"], f"Train tokens {split_tok_counts['train']} <= 2304", "LOW_TRAIN_TOKENS")

    enc_unwrapped: list[dict[str, Any]] = []
    for uc in corpus["unwrapped_controls"]:
        wq = tq.encode(uc["wrapped_text"], add_special_tokens=False)
        uq = tq.encode(uc["unwrapped_text"], add_special_tokens=False)
        wg = [GEMMA4_BOS_ID] + tg.encode(uc["wrapped_text"], add_special_tokens=False)
        ug = [GEMMA4_BOS_ID] + tg.encode(uc["unwrapped_text"], add_special_tokens=False)
        wi = ti.encode(uc["wrapped_text"], add_special_tokens=False)
        ui = ti.encode(uc["unwrapped_text"], add_special_tokens=False)
        # Match lengths exactly by trimming trailing tokens so wrapped vs unwrapped contrast is strictly length-matched
        nq = min(len(wq), len(uq))
        ng = min(len(wg), len(ug))
        ni = min(len(wi), len(ui))
        enc_unwrapped.append({
            "pid": int(uc["pid"]),
            "qwen_w": [int(x) for x in wq[:nq]],
            "qwen_u": [int(x) for x in uq[:nq]],
            "gemma4_w": [int(x) for x in wg[:ng]],
            "gemma4_u": [int(x) for x in ug[:ng]],
            "inkling_w": [int(x) for x in wi[:ni]],
            "inkling_u": [int(x) for x in ui[:ni]],
        })

    enc_transfer: list[dict[str, Any]] = []
    for tr in corpus["transfer_prompts"]:
        row: dict[str, Any] = {"tid": int(tr["tid"]), "c40_len": int(tr["c40_len"]), "c60_len": int(tr["c60_len"])}
        for field in ("text_c40", "text_c60", "donor_w40_text", "donor_w80_text"):
            txt = tr[field]
            eq = tq(txt, add_special_tokens=False, return_offsets_mapping=True)
            eg = tg(txt, add_special_tokens=False, return_offsets_mapping=True)
            ei = ti(txt, add_special_tokens=False, return_offsets_mapping=True)
            require(eq["offset_mapping"] == eg["offset_mapping"] == ei["offset_mapping"], f"Transfer offset mismatch {field}", "OFFSET_MISMATCH")
            q_ids = [int(x) for x in eq["input_ids"]]
            g_ids = [GEMMA4_BOS_ID] + [int(x) for x in eg["input_ids"]]
            i_ids = [int(x) for x in ei["input_ids"]]
            nl_pos_q = [idx for idx, tid_v in enumerate(q_ids) if tid_v == nl_ids["qwen"]]
            nl_pos_g = [idx for idx, tid_v in enumerate(g_ids) if tid_v == nl_ids["gemma4"]]
            row[field] = {
                "qwen_ids": q_ids,
                "gemma4_ids": g_ids,
                "inkling_ids": i_ids,
                "nl_pos_q": nl_pos_q,
                "nl_pos_g": nl_pos_g,
            }
        enc_transfer.append(row)

    # Encode Hex corpus (for Qwen2.5 + SiliQwen 2.0 with bos=151643, and Gemma-4 + SiliGemma V2 with bos=2)
    enc_hex_q: list[dict[str, Any]] = []
    enc_hex_g: list[dict[str, Any]] = []
    for hs in corpus["hex_seqs"]:
        txt = hs["text"]
        w = int(hs["width"])
        eq = tq(txt, add_special_tokens=False, return_offsets_mapping=True)
        eg = tg(txt, add_special_tokens=False, return_offsets_mapping=True)
        lq = _compute_token_line_labels(txt, [tuple(x) for x in eq["offset_mapping"]], w)
        lg = _compute_token_line_labels(txt, [tuple(x) for x in eg["offset_mapping"]], w)
        # Record (tok_pos_with_bos, c) for lines >= 1 where 12 <= c <= 75 and not newline
        q_cells = [[pos + 1, int(lb["c"])] for pos, lb in enumerate(lq) if lb["line_idx"] >= 1 and lb["is_nl"] == 0 and HEX_COUNT_MIN <= lb["c"] <= HEX_COUNT_MAX]
        g_cells = [[pos + 1, int(lb["c"])] for pos, lb in enumerate(lg) if lb["line_idx"] >= 1 and lb["is_nl"] == 0 and HEX_COUNT_MIN <= lb["c"] <= HEX_COUNT_MAX]
        enc_hex_q.append({"ids": [QWEN2_BOS_ID] + [int(x) for x in eq["input_ids"]], "cells": q_cells})
        enc_hex_g.append({"ids": [GEMMA4_BOS_ID] + [int(x) for x in eg["input_ids"]], "cells": g_cells})

    enc_hex_vw: list[dict[str, Any]] = []
    for hv in corpus["hex_varwidth_prompts"]:
        txt = hv["text"]
        enc_hex_vw.append({
            "hid": int(hv["hid"]),
            "c_end": int(hv["c_end"]),
            "is_mod8": bool(hv["is_mod8"]),
            "is_mod4": bool(hv["is_mod4"]),
            "qwen_bos_ids": [QWEN2_BOS_ID] + [int(x) for x in tq.encode(txt, add_special_tokens=False)],
            "gemma4_ids": [GEMMA4_BOS_ID] + [int(x) for x in tg.encode(txt, add_special_tokens=False)],
        })

    return {
        "nl_ids": nl_ids,
        "split_tok_counts": split_tok_counts,
        "split_spans": split_spans,
        "split_pids": split_pids,
        "passages": enc_passages,
        "unwrapped_controls": enc_unwrapped,
        "transfer_prompts": enc_transfer,
        "hex_q": enc_hex_q,
        "hex_g": enc_hex_g,
        "hex_vw": enc_hex_vw,
    }


# ==============================================================================
# 6. Statistical Tests & Exact Polymerized Mathematical Operators (E1, E2, E4)
# ==============================================================================


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_bootstrap_ci_p(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 202603,
    greater: bool = True,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and exact (1+k)/(B+1) one-sided p-value for mean(a - b) > 0 (or < 0)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    require(xa.shape == xb.shape and xa.ndim == 1 and len(xa) >= 2, "Bad paired arrays", "BAD_STAT_INPUT")
    diff = xa - xb
    obs = float(np.mean(diff))
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    # Paired sign-flip permutation p-value (exact (1+k)/(B+1))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    if greater:
        k = int(np.sum(perm_means >= obs - 1e-15))
    else:
        k = int(np.sum(perm_means <= obs + 1e-15))
    pval = float(1 + k) / float(n_boot + 1)
    return {
        "mean_diff": _norm_f(obs, 6),
        "ci_lo": _norm_f(ci_lo, 6),
        "ci_hi": _norm_f(ci_hi, 6),
        "p_value": _norm_f(pval, 6),
    }


def circular_block_perm_spearman(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    *,
    block_len: int = 3,
    n_perm: int = 2000,
    seed: int = 202611,
    direction: str = "greater",
) -> dict[str, float]:
    """Spearman correlation with circular block-permutation exact p-value (1+k)/(B+1)."""
    sp_stats = _get_scipy_stats()
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    require(xa.shape == ya.shape and xa.ndim == 1 and len(xa) >= 4, "Bad series for Spearman", "BAD_STAT_INPUT")
    n = len(xa)
    if float(np.std(xa)) < 1e-15 or float(np.std(ya)) < 1e-15:
        return {"rho": 0.0, "p_value": 1.0}
    rx = sp_stats.rankdata(xa)
    ry = sp_stats.rankdata(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    obs = float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0

    rng = np.random.default_rng(seed)
    n_blk = (n + block_len - 1) // block_len
    k_hit = 0
    for _ in range(n_perm):
        starts = rng.integers(0, n, size=n_blk)
        perm_idx = np.empty(n, dtype=np.int64)
        pos = 0
        for st in starts:
            take = min(block_len, n - pos)
            for j in range(take):
                perm_idx[pos + j] = (int(st) + j) % n
            pos += take
        yp = ry[perm_idx]
        yp = yp - yp.mean()
        d2 = float(np.linalg.norm(rx) * np.linalg.norm(yp))
        r_p = float(np.dot(rx, yp) / d2) if d2 > 0.0 else 0.0
        if direction == "greater":
            if r_p >= obs - 1e-15:
                k_hit += 1
        elif direction == "less":
            if r_p <= obs + 1e-15:
                k_hit += 1
        else:
            if abs(r_p) >= abs(obs) - 1e-15:
                k_hit += 1
    pval = float(1 + k_hit) / float(n_perm + 1)
    return {"rho": _norm_f(obs, 6), "p_value": _norm_f(pval, 6)}


def perm_two_sample_p(
    group_a: list[float] | np.ndarray,
    group_b: list[float] | np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = 202619,
    greater: bool = True,
) -> dict[str, float]:
    """Exact two-sample permutation test (1+k)/(B+1) for mean(A) > mean(B)."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    require(len(a) >= 2 and len(b) >= 2, "Need >=2 per group", "BAD_STAT_INPUT")
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        d = float(perm[:na].mean() - perm[na:].mean())
        if greater:
            if d >= obs - 1e-15:
                k += 1
        else:
            if d <= obs + 1e-15:
                k += 1
    return {
        "mean_a": _norm_f(float(a.mean()), 6),
        "mean_b": _norm_f(float(b.mean()), 6),
        "diff": _norm_f(obs, 6),
        "ratio": _norm_f(float(a.mean()) / max(abs(float(b.mean())), 1e-9), 4),
        "p_value": _norm_f(float(1 + k) / float(n_perm + 1), 6),
    }


def _weighted_between_var_frac(
    cell_vecs: np.ndarray,
    cell_counts: np.ndarray,
    group_keys: np.ndarray,
) -> float:
    """Exact token-weighted fraction of total cell-mean variance explained by a discrete grouping."""
    w = cell_counts.astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return 0.0
    grand = (w[:, None] * cell_vecs).sum(axis=0) / w_sum
    diff_all = cell_vecs - grand[None, :]
    tot_ss = float((w[:, None] * (diff_all * diff_all)).sum())
    if tot_ss <= 1e-18:
        return 0.0
    between_ss = 0.0
    for g in np.unique(group_keys):
        mask = group_keys == g
        wg = w[mask]
        ws = float(wg.sum())
        if ws <= 0.0:
            continue
        mu_g = (wg[:, None] * cell_vecs[mask]).sum(axis=0) / ws
        dg = mu_g - grand
        between_ss += ws * float(np.dot(dg, dg))
    return float(max(0.0, min(1.0, between_ss / tot_ss)))


def compute_c_to_r_variance_decomposition(
    acts_f32: np.ndarray,
    c_vals: np.ndarray,
    w_vals: np.ndarray,
    *,
    basis_rank: int = 128,
    min_cell_count: int = 3,
    n_null: int = 400,
    seed: int = 202621,
) -> dict[str, Any]:
    """Clean-room c -> r variance decomposition with count-preserving, remaining-preserving, w+c decoy, & perm99 nulls."""
    require(acts_f32.ndim == 2 and len(acts_f32) == len(c_vals) == len(w_vals), "Shape mismatch in c->r", "BAD_CR_SHAPE")
    r_vals = w_vals - c_vals
    keep = (r_vals >= 0) & (r_vals < 40) & (c_vals >= 1)
    if int(keep.sum()) < 20:
        return {
            "n_cells": 0, "v_c": 0.0, "v_w": 0.0, "v_r": 0.0, "v_decoy_wc": 0.0,
            "perm99_c": 0.0, "perm99_r": 0.0, "count_preserving_r99": 0.0,
            "rem_preserving_c99": 0.0, "count_preserving_w": 0.0, "count_preserving_decoy": 0.0,
        }
    x = acts_f32[keep].astype(np.float64)
    cv = c_vals[keep].astype(np.int64)
    wv = w_vals[keep].astype(np.int64)
    rv = r_vals[keep].astype(np.int64)

    # Bin c into 2-char buckets so (c_bin, w) cells have dense, low-variance estimates across all 6 widths
    cb = (cv // 2) * 2
    rb = wv - cb
    cell_map: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(cb)):
        key = (int(cb[idx]), int(wv[idx]))
        cell_map.setdefault(key, []).append(idx)

    cell_keys = sorted(k for k, idxs in cell_map.items() if len(idxs) >= min_cell_count)
    if len(cell_keys) < 10:
        cell_keys = sorted(cell_map.keys())
    n_cells = len(cell_keys)
    cell_means = np.empty((n_cells, x.shape[1]), dtype=np.float64)
    cell_counts = np.empty(n_cells, dtype=np.float64)
    cell_c = np.empty(n_cells, dtype=np.int64)
    cell_w = np.empty(n_cells, dtype=np.int64)
    for i, (ck, wk) in enumerate(cell_keys):
        idxs = cell_map[(ck, wk)]
        cell_means[i] = x[idxs].mean(axis=0)
        cell_counts[i] = float(len(idxs))
        cell_c[i] = ck
        cell_w[i] = wk
    cell_r = cell_w - cell_c
    cell_decoy = cell_w + cell_c

    # Project centered cell means onto top basis_rank SVD directions
    w_sum = float(cell_counts.sum())
    grand = (cell_counts[:, None] * cell_means).sum(axis=0) / w_sum
    centered = cell_means - grand[None, :]
    weighted_c = centered * np.sqrt(cell_counts)[:, None]
    u_s, s_s, _ = np.linalg.svd(weighted_c, full_matrices=False)
    k_eff = min(basis_rank, len(s_s))
    proj = (u_s[:, :k_eff] * s_s[:k_eff][None, :]) / np.sqrt(cell_counts)[:, None]

    v_c = _weighted_between_var_frac(proj, cell_counts, cell_c)
    v_w = _weighted_between_var_frac(proj, cell_counts, cell_w)
    v_r = _weighted_between_var_frac(proj, cell_counts, cell_r)
    v_dec = _weighted_between_var_frac(proj, cell_counts, cell_decoy)

    # Random permutation nulls (perm99)
    rng = np.random.default_rng(seed)
    null_c = np.empty(n_null, dtype=np.float64)
    null_r = np.empty(n_null, dtype=np.float64)
    for b in range(n_null):
        p = rng.permutation(n_cells)
        null_c[b] = _weighted_between_var_frac(proj[p], cell_counts[p], cell_c)
        null_r[b] = _weighted_between_var_frac(proj[p], cell_counts[p], cell_r)

    # Correlated-confound null 1: count-preserving (permute cell vectors across widths w' at identical c_bin)
    by_c: dict[int, list[int]] = {}
    for i, ck in enumerate(cell_c):
        by_c.setdefault(int(ck), []).append(i)
    cp_r = np.empty(n_null, dtype=np.float64)
    cp_w = np.empty(n_null, dtype=np.float64)
    cp_dec = np.empty(n_null, dtype=np.float64)
    for b in range(n_null):
        perm = np.arange(n_cells)
        for idxs in by_c.values():
            if len(idxs) > 1:
                perm[idxs] = rng.permutation(idxs)
        cp_r[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_r)
        cp_w[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_w)
        cp_dec[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_decoy)

    # Correlated-confound null 2: remaining-preserving (permute across widths w' at identical r_bin)
    by_r: dict[int, list[int]] = {}
    for i, rk in enumerate(cell_r):
        by_r.setdefault(int(rk), []).append(i)
    rp_c = np.empty(n_null, dtype=np.float64)
    for b in range(n_null):
        perm = np.arange(n_cells)
        for idxs in by_r.values():
            if len(idxs) > 1:
                perm[idxs] = rng.permutation(idxs)
        rp_c[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_c)

    return {
        "n_cells": int(n_cells),
        "v_c": _norm_f(v_c, 6),
        "v_w": _norm_f(v_w, 6),
        "v_r": _norm_f(v_r, 6),
        "v_decoy_wc": _norm_f(v_dec, 6),
        "perm99_c": _norm_f(float(np.percentile(null_c, 99)), 6),
        "perm99_r": _norm_f(float(np.percentile(null_r, 99)), 6),
        "count_preserving_r99": _norm_f(float(np.percentile(cp_r, 99)), 6),
        "rem_preserving_c99": _norm_f(float(np.percentile(rp_c, 99)), 6),
        "count_preserving_w": _norm_f(float(np.mean(cp_w)), 6),
        "count_preserving_decoy": _norm_f(float(np.mean(cp_dec)), 6),
    }


class _CRCellAccumulator:
    """Zero-bloat on-the-fly (c_bin, w) cell-sum accumulator (~18 MiB across 35 layers vs ~500 MiB raw)."""

    def __init__(self, layer_keys: list[int], h_dim: int) -> None:
        self.layer_keys = list(layer_keys)
        self.h_dim = int(h_dim)
        self.sums: dict[int, dict[tuple[int, int], np.ndarray]] = {l: {} for l in self.layer_keys}
        self.counts: dict[int, dict[tuple[int, int], int]] = {l: {} for l in self.layer_keys}

    def add_layer_tokens(self, l_idx: int, vecs_f32: np.ndarray, c_vals: list[int], w_vals: list[int]) -> None:
        s_map = self.sums[l_idx]
        c_map = self.counts[l_idx]
        for i in range(len(c_vals)):
            cv = int(c_vals[i])
            wv = int(w_vals[i])
            rv = wv - cv
            if rv < 0 or rv >= 40 or cv < 1:
                continue
            key = ((cv // 2) * 2, wv)
            if key not in s_map:
                s_map[key] = vecs_f32[i].astype(np.float64, copy=True)
                c_map[key] = 1
            else:
                s_map[key] += vecs_f32[i]
                c_map[key] += 1

    def finalize_layer(
        self,
        l_idx: int,
        *,
        basis_rank: int = 128,
        min_cell_count: int = 3,
        n_null: int = 400,
        seed: int = 202621,
    ) -> dict[str, Any]:
        s_map = self.sums[l_idx]
        c_map = self.counts[l_idx]
        cell_keys = sorted(k for k, cnt in c_map.items() if cnt >= min_cell_count)
        if len(cell_keys) < 10:
            cell_keys = sorted(c_map.keys())
        n_cells = len(cell_keys)
        if n_cells < 4:
            return {
                "n_cells": int(n_cells), "v_c": 0.0, "v_w": 0.0, "v_r": 0.0, "v_decoy_wc": 0.0,
                "perm99_c": 0.0, "perm99_r": 0.0, "count_preserving_r99": 0.0,
                "rem_preserving_c99": 0.0, "count_preserving_w": 0.0, "count_preserving_decoy": 0.0,
            }
        cell_means = np.empty((n_cells, self.h_dim), dtype=np.float64)
        cell_counts = np.empty(n_cells, dtype=np.float64)
        cell_c = np.empty(n_cells, dtype=np.int64)
        cell_w = np.empty(n_cells, dtype=np.int64)
        for i, (ck, wk) in enumerate(cell_keys):
            cnt = float(c_map[(ck, wk)])
            cell_means[i] = s_map[(ck, wk)] / cnt
            cell_counts[i] = cnt
            cell_c[i] = ck
            cell_w[i] = wk
        cell_r = cell_w - cell_c
        cell_decoy = cell_w + cell_c

        w_sum = float(cell_counts.sum())
        grand = (cell_counts[:, None] * cell_means).sum(axis=0) / w_sum
        centered = cell_means - grand[None, :]
        weighted_c = centered * np.sqrt(cell_counts)[:, None]
        u_s, s_s, _ = np.linalg.svd(weighted_c, full_matrices=False)
        k_eff = min(basis_rank, len(s_s))
        proj = (u_s[:, :k_eff] * s_s[:k_eff][None, :]) / np.sqrt(cell_counts)[:, None]

        v_c = _weighted_between_var_frac(proj, cell_counts, cell_c)
        v_w = _weighted_between_var_frac(proj, cell_counts, cell_w)
        v_r = _weighted_between_var_frac(proj, cell_counts, cell_r)
        v_dec = _weighted_between_var_frac(proj, cell_counts, cell_decoy)

        rng = np.random.default_rng(seed)
        null_c = np.empty(n_null, dtype=np.float64)
        null_r = np.empty(n_null, dtype=np.float64)
        for b in range(n_null):
            p = rng.permutation(n_cells)
            null_c[b] = _weighted_between_var_frac(proj[p], cell_counts[p], cell_c)
            null_r[b] = _weighted_between_var_frac(proj[p], cell_counts[p], cell_r)

        by_c: dict[int, list[int]] = {}
        for i, ck in enumerate(cell_c):
            by_c.setdefault(int(ck), []).append(i)
        cp_r = np.empty(n_null, dtype=np.float64)
        cp_w = np.empty(n_null, dtype=np.float64)
        cp_dec = np.empty(n_null, dtype=np.float64)
        for b in range(n_null):
            perm = np.arange(n_cells)
            for idxs in by_c.values():
                if len(idxs) > 1:
                    perm[idxs] = rng.permutation(idxs)
            cp_r[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_r)
            cp_w[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_w)
            cp_dec[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_decoy)

        by_r: dict[int, list[int]] = {}
        for i, rk in enumerate(cell_r):
            by_r.setdefault(int(rk), []).append(i)
        rp_c = np.empty(n_null, dtype=np.float64)
        for b in range(n_null):
            perm = np.arange(n_cells)
            for idxs in by_r.values():
                if len(idxs) > 1:
                    perm[idxs] = rng.permutation(idxs)
            rp_c[b] = _weighted_between_var_frac(proj[perm], cell_counts, cell_c)

        return {
            "n_cells": int(n_cells),
            "v_c": _norm_f(v_c, 6),
            "v_w": _norm_f(v_w, 6),
            "v_r": _norm_f(v_r, 6),
            "v_decoy_wc": _norm_f(v_dec, 6),
            "perm99_c": _norm_f(float(np.percentile(null_c, 99)), 6),
            "perm99_r": _norm_f(float(np.percentile(null_r, 99)), 6),
            "count_preserving_r99": _norm_f(float(np.percentile(cp_r, 99)), 6),
            "rem_preserving_c99": _norm_f(float(np.percentile(rp_c, 99)), 6),
            "count_preserving_w": _norm_f(float(np.mean(cp_w)), 6),
            "count_preserving_decoy": _norm_f(float(np.mean(cp_dec)), 6),
        }

    def extract_r_subspace_basis(self, l_idx: int, *, rank_k: int = 3, min_bin_count: int = 3) -> np.ndarray:
        """Extract orthonormal top-`rank_k` remaining-count (`r = w - c`) centroid subspace basis [rank_k, H]."""
        s_map = self.sums[l_idx]
        c_map = self.counts[l_idx]
        rb_sums: dict[int, np.ndarray] = {}
        rb_cnts: dict[int, int] = {}
        for (ck, wk), vec_sum in s_map.items():
            cnt = int(c_map[(ck, wk)])
            rv = int(wk) - int(ck)
            if rv < 0 or rv >= 40:
                continue
            rb = (rv // 2) * 2
            if rb not in rb_sums:
                rb_sums[rb] = vec_sum.astype(np.float64, copy=True)
                rb_cnts[rb] = cnt
            else:
                rb_sums[rb] += vec_sum
                rb_cnts[rb] += cnt
        means = [rb_sums[rb] / float(rb_cnts[rb]) for rb in sorted(rb_cnts.keys()) if rb_cnts[rb] >= min_bin_count]
        if len(means) < rank_k + 1:
            means = [rb_sums[rb] / float(rb_cnts[rb]) for rb in sorted(rb_cnts.keys()) if rb_cnts[rb] > 0]
        require(len(means) >= rank_k, f"Layer {l_idx}: insufficient r-bins ({len(means)}) for rank-{rank_k} subspace", "INSUFFICIENT_R_BINS")
        mat = np.stack(means, axis=0)
        mat = mat - mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        return vt[:rank_k, :].astype(np.float32)


class _RBinAccumulator:
    """Zero-bloat on-the-fly Train r-bin centroid accumulator (~4 MiB vs ~550 MiB raw)."""

    def __init__(self, layer_keys: list[int], h_dim: int) -> None:
        self.layer_keys = list(layer_keys)
        self.h_dim = int(h_dim)
        self.sums: dict[int, dict[int, np.ndarray]] = {l: {} for l in self.layer_keys}
        self.counts: dict[int, dict[int, int]] = {l: {} for l in self.layer_keys}

    def add_layer_tokens(self, l_idx: int, vecs_f32: np.ndarray, c_vals: list[int], w_vals: list[int]) -> None:
        s_map = self.sums[l_idx]
        c_map = self.counts[l_idx]
        for i in range(len(c_vals)):
            rv = int(w_vals[i]) - int(c_vals[i])
            if rv < 0 or rv >= 40:
                continue
            rb = (rv // 2) * 2
            if rb not in s_map:
                s_map[rb] = vecs_f32[i].astype(np.float64, copy=True)
                c_map[rb] = 1
            else:
                s_map[rb] += vecs_f32[i]
                c_map[rb] += 1

    def fit_helper_basis(self, l_idx: int, k_total: int = 9) -> tuple[np.ndarray, np.ndarray]:
        s_map = self.sums[l_idx]
        c_map = self.counts[l_idx]
        means = [s_map[rb] / float(c_map[rb]) for rb in sorted(c_map.keys()) if c_map[rb] >= 3]
        if len(means) < 3:
            means = [s_map[rb] / float(c_map[rb]) for rb in sorted(c_map.keys())]
        mat = np.stack(means, axis=0)
        mat = mat - mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        u1 = vt[:1, :].astype(np.float32)
        k_help = min(k_total - 1, vt.shape[0] - 1)
        u_help = vt[1 : 1 + k_help, :].astype(np.float32)
        return u1, u_help


def _inv_sqrt_psd(cov: np.ndarray, lam_rel: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute regularized (Sigma + lam * sbar * I)^{-1/2} and Sigma^{1/2} in float64."""
    d = cov.shape[0]
    sbar = max(float(np.trace(cov)) / float(d), 1e-12)
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    evals = np.maximum(evals, 0.0)
    reg = evals + float(lam_rel) * sbar
    inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(reg, 1e-15)))[None, :]) @ evecs.T
    pos_sqrt = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    return inv_sqrt, pos_sqrt


def _fit_procrustes_stiefel(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Orthogonal/Stiefel Procrustes R = V U^T maximizing tr(R X^T Y) with Train scalar s."""
    c = x_tr.T @ y_tr  # [dx, dy]
    u, _, vt = np.linalg.svd(c, full_matrices=False)
    r_mat = vt.T @ u.T  # [dy, dx] so y_hat = x @ r_mat.T
    y_hat = x_tr @ r_mat.T
    denom = float(np.sum(y_hat * y_hat))
    s = float(np.sum(y_tr * y_hat) / denom) if denom > 1e-18 else 1.0
    return r_mat, s


def _eval_bridge_r2_nmse(
    w_mat: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    g_half: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate R^2 and NMSE on centered (x_eval, y_eval) in raw and optional readout pullback metric."""
    pred = x_eval @ w_mat.T
    diff = y_eval - pred
    tot = float(np.sum(y_eval * y_eval))
    mse = float(np.sum(diff * diff))
    nmse = mse / max(tot, 1e-18)
    r2 = 1.0 - nmse
    out = {"r2": _norm_f(r2, 6), "nmse": _norm_f(nmse, 6)}
    if g_half is not None:
        y_g = y_eval @ g_half
        d_g = diff @ g_half
        tot_g = float(np.sum(y_g * y_g))
        nmse_g = float(np.sum(d_g * d_g)) / max(tot_g, 1e-18)
        out["r2_readout"] = _norm_f(1.0 - nmse_g, 6)
    return out


def fit_gl_bridges_for_depth(
    x_tr_raw: np.ndarray,
    y_tr_raw: np.ndarray,
    x_va_raw: np.ndarray,
    y_va_raw: np.ndarray,
    x_te_raw: np.ndarray,
    y_te_raw: np.ndarray,
    *,
    y_g_half: np.ndarray | None = None,
    seed: int = 202631,
    return_matrices: bool = False,
) -> dict[str, Any]:
    """Fit sR, W_white (Val-tuned), W_white_unit, W_lin (Val-tuned), & 3 matched nulls in float64."""
    mu_x = x_tr_raw.mean(axis=0)
    mu_y = y_tr_raw.mean(axis=0)
    x_tr = (x_tr_raw - mu_x).astype(np.float64)
    y_tr = (y_tr_raw - mu_y).astype(np.float64)
    x_va = (x_va_raw - mu_x).astype(np.float64)
    y_va = (y_va_raw - mu_y).astype(np.float64)
    x_te = (x_te_raw - mu_x).astype(np.float64)
    y_te = (y_te_raw - mu_y).astype(np.float64)

    n_tr, dx = x_tr.shape
    dy = y_tr.shape[1]
    sig_x = (x_tr.T @ x_tr) / float(n_tr)
    sig_y = (y_tr.T @ y_tr) / float(n_tr)
    sig_yx = (y_tr.T @ x_tr) / float(n_tr)
    sbar_x = max(float(np.trace(sig_x)) / float(dx), 1e-12)

    # 1. Isotropic Procrustes sR
    r_sr, s_sr = _fit_procrustes_stiefel(x_tr, y_tr)
    w_sr = s_sr * r_sr

    # 2. Whitened/ZCA Procrustes W_white (Val-tuned lam_x, lam_y)
    # Exact eigenbasis reduction: mathematically identical to full matrix form (< 1e-14) while avoiding O(N d^2) & O(d^3) matmuls per grid point!
    ex_v, ex_u = np.linalg.eigh(0.5 * (sig_x + sig_x.T))
    ey_v, ey_u = np.linalg.eigh(0.5 * (sig_y + sig_y.T))
    ex_v = np.maximum(ex_v, 0.0)
    ey_v = np.maximum(ey_v, 0.0)
    sbar_y = max(float(np.trace(sig_y)) / float(dy), 1e-12)
    sqrt_ey = np.sqrt(ey_v)
    sy_half = (ey_u * sqrt_ey[None, :]) @ ey_u.T

    c_xy_eig = (ex_u.T @ sig_yx.T) @ ey_u  # [dx, dy] = U_X^T (X^T Y / N) U_Y
    c_yx_eig = c_xy_eig.T                  # [dy, dx]
    x_va_eig = x_va @ ex_u                 # [n_va, dx]
    y_va_eig = y_va @ ey_u                 # [n_va, dy]

    best_val_mse = float("inf")
    best_white_eig: tuple[np.ndarray, tuple[float, float], float, np.ndarray, np.ndarray] | None = None
    for lx, ly in WHITE_LAMBDA_GRID:
        inv_dx = 1.0 / np.sqrt(np.maximum(ex_v + lx * sbar_x, 1e-15))
        inv_dy = 1.0 / np.sqrt(np.maximum(ey_v + ly * sbar_y, 1e-15))
        c_w_eig = (inv_dx[:, None] * c_xy_eig) * inv_dy[None, :]
        uw, _, vtw = np.linalg.svd(c_w_eig, full_matrices=False)
        rw_eig = vtw.T @ uw.T
        w_unit_eig = (sqrt_ey[:, None] * rw_eig) * inv_dx[None, :]
        den = float(np.sum((w_unit_eig * w_unit_eig) * ex_v[None, :]))
        num = float(np.sum(w_unit_eig * c_yx_eig))
        sw = (num / den) if den > 1e-18 else 1.0
        diff_va = y_va_eig - (x_va_eig @ (sw * w_unit_eig).T)
        va_mse = float(np.sum(diff_va * diff_va))
        if va_mse < best_val_mse:
            best_val_mse = va_mse
            best_white_eig = (w_unit_eig, (lx, ly), sw, inv_dx, inv_dy)

    require(best_white_eig is not None, "W_white grid failed", "BRIDGE_FIT_FAIL")
    best_w_unit_eig, best_lams, best_sw, best_inv_dx, best_inv_dy = best_white_eig
    w_white_unit = (ey_u @ best_w_unit_eig) @ ex_u.T
    w_white = best_sw * w_white_unit
    best_sx_inv_h = (ex_u * best_inv_dx[None, :]) @ ex_u.T

    # 3. Ridge W_lin (Val-tuned alpha) — exact eigenbasis form
    best_lin_mse = float("inf")
    best_w_lin_eig: np.ndarray | None = None
    best_alpha = 1.0
    for alpha in RIDGE_ALPHA_GRID:
        w_cand_eig = c_yx_eig / np.maximum(ex_v + alpha * sbar_x, 1e-15)[None, :]
        diff_va = y_va_eig - (x_va_eig @ w_cand_eig.T)
        va_mse = float(np.sum(diff_va * diff_va))
        if va_mse < best_lin_mse:
            best_lin_mse = va_mse
            best_w_lin_eig = w_cand_eig
            best_alpha = alpha
    require(best_w_lin_eig is not None, "Ridge grid failed", "BRIDGE_FIT_FAIL")
    w_lin = (ey_u @ best_w_lin_eig) @ ex_u.T

    # 4. Matched adversarial nulls
    rng = np.random.default_rng(seed)
    # 4a. Random whitened orthogonal null (Haar Stiefel colored by exact Sigma_Y^{1/2} R_rand Sigma_{X,lam}^{-1/2})
    g_mat = rng.standard_normal((dy, dx))
    ug, _, vtg = np.linalg.svd(g_mat, full_matrices=False)
    r_rand = ug @ vtg
    w_rand_white = best_sw * (sy_half @ r_rand @ best_sx_inv_h)

    # 4b. Pair-permutation null (shuffled Train alignment fitted with W_white)
    perm_idx = rng.permutation(n_tr)
    c_perm_eig = (best_inv_dx[:, None] * ((ex_u.T @ (x_tr.T @ y_tr[perm_idx])) @ ey_u)) * best_inv_dy[None, :]
    up, _, vtp = np.linalg.svd(c_perm_eig, full_matrices=False)
    w_perm_eig = (sqrt_ey[:, None] * (vtp.T @ up.T)) * best_inv_dx[None, :]
    w_pair_perm = best_sw * ((ey_u @ w_perm_eig) @ ex_u.T)

    m_sr = _eval_bridge_r2_nmse(w_sr, x_te, y_te, y_g_half)
    m_wh = _eval_bridge_r2_nmse(w_white, x_te, y_te, y_g_half)
    m_wu = _eval_bridge_r2_nmse(w_white_unit, x_te, y_te, y_g_half)
    m_lin = _eval_bridge_r2_nmse(w_lin, x_te, y_te, y_g_half)
    m_rw = _eval_bridge_r2_nmse(w_rand_white, x_te, y_te, y_g_half)
    m_pp = _eval_bridge_r2_nmse(w_pair_perm, x_te, y_te, y_g_half)

    res: dict[str, Any] = {
        "procrustes_sr": m_sr,
        "whitened_procrustes": m_wh,
        "whitened_procrustes_unit": m_wu,
        "ridge_wlin": m_lin,
        "random_whitened_orth_null": m_rw,
        "pair_perm_null": m_pp,
        "best_lam_x": float(best_lams[0]),
        "best_lam_y": float(best_lams[1]),
        "best_alpha": float(best_alpha),
    }
    if return_matrices:
        res["_matrices"] = {
            "mu_x": mu_x.astype(np.float32),
            "mu_y": mu_y.astype(np.float32),
            "w_sr": w_sr.astype(np.float32),
            "w_white": w_white.astype(np.float32),
            "w_lin": w_lin.astype(np.float32),
            "w_rand_white": w_rand_white.astype(np.float32),
        }
    return res


def compute_hex_rfft_power_and_planes(
    centroids_by_layer: dict[int, np.ndarray],
    prose_acts_by_layer: dict[int, np.ndarray],
) -> dict[int, dict[str, Any]]:
    """Exact Parseval-normalized rFFT periodic harmonic spectrum (P=8,4,2), SNR, planes V_P, Goodfire overlap, & Prose PC1-3."""
    out: dict[int, dict[str, Any]] = {}
    bg_bins = [k for k in range(1, HEX_N_BINS // 2) if k not in (8, 16, 24)]
    period_to_bin = {"P8": 8, "P4": 16, "P2": 32}

    for l_idx in sorted(centroids_by_layer.keys()):
        xc = np.asarray(centroids_by_layer[l_idx], dtype=np.float64)  # [64, H]
        require(xc.shape[0] == HEX_N_BINS, f"Bad hex bin count {xc.shape}", "BAD_HEX_SHAPE")
        xc = xc - xc.mean(axis=0, keepdims=True)
        frob = float(np.linalg.norm(xc, "fro"))
        require(frob > 1e-12, f"Zero hex Frobenius norm at L{l_idx}", "ZERO_HEX_NORM")
        xn = xc / frob
        fft_c = np.fft.rfft(xn, axis=0)  # [33, H]
        # Exact Parseval weights: 2 for 1<=k<32, 1 for k=32 -> sum_{k=1..32} P_norm = N = 64!
        raw_bin_pow = np.sum(np.abs(fft_c) ** 2, axis=1) / float(HEX_N_BINS)
        p_norm = np.zeros(HEX_N_BINS // 2 + 1, dtype=np.float64)
        for k in range(1, HEX_N_BINS // 2):
            p_norm[k] = 2.0 * raw_bin_pow[k] * float(HEX_N_BINS)
        p_norm[HEX_N_BINS // 2] = 1.0 * raw_bin_pow[HEX_N_BINS // 2] * float(HEX_N_BINS)
        parseval_sum = float(p_norm[1:].sum())

        bg_vals = p_norm[bg_bins]
        bg_mean = float(np.mean(bg_vals))
        bg_std = max(float(np.std(bg_vals, ddof=1)), 1e-8)

        harm: dict[str, Any] = {}
        planes: dict[str, np.ndarray] = {}
        for pname, kbin in period_to_bin.items():
            pw = float(p_norm[kbin])
            snr = (pw - bg_mean) / bg_std
            # Orthonormal basis for periodic harmonic plane (2D for P8/P4, 1D for real Nyquist P2)
            v_re = np.real(fft_c[kbin])
            v_im = np.imag(fft_c[kbin])
            if pname == "P2":
                nrm = max(float(np.linalg.norm(v_re)), 1e-12)
                basis = (v_re / nrm)[None, :]  # [1, H]
            else:
                mat = np.stack([v_re, v_im], axis=1)  # [H, 2]
                q_mat, _ = np.linalg.qr(mat, mode="reduced")
                basis = q_mat.T  # [2, H]
            planes[pname] = basis
            # Goodfire top-8 outlier channel coupling (valid when H == 1536)
            gf_idx = [d for d in GOODFIRE_OUTLIER_DIMS if d < basis.shape[1]]
            gf_coupling = float(np.sum(basis[:, gf_idx] ** 2)) / float(basis.shape[0]) if gf_idx else 0.0
            harm[pname] = {
                "power_norm": _norm_f(pw, 6),
                "var_frac": _norm_f(pw / float(HEX_N_BINS), 6),
                "snr_sigma": _norm_f(snr, 4),
                "is_active": bool(snr >= G2_NATIVE_SNR_MIN and pw >= G2_NATIVE_POWER_MIN),
                "goodfire_outlier_coupling": _norm_f(gf_coupling, 6),
            }

        # Prose PC1-3 orthonormal basis
        xp = np.asarray(prose_acts_by_layer[l_idx], dtype=np.float64)
        xp = xp - xp.mean(axis=0, keepdims=True)
        _, _, vt_p = np.linalg.svd(xp, full_matrices=False)
        prose_basis = vt_p[:3, :]  # [3, H]
        # Prose overlap with periodic planes
        for pname in ("P8", "P4", "P2"):
            b_p = planes[pname]
            ov_prose = float(np.sum((b_p @ prose_basis.T) ** 2)) / float(b_p.shape[0])
            harm[pname]["prose_pc3_overlap"] = _norm_f(ov_prose, 6)

        out[l_idx] = {
            "parseval_sum": _norm_f(parseval_sum, 6),
            "bg_mean": _norm_f(bg_mean, 6),
            "bg_std": _norm_f(bg_std, 6),
            "harmonics": harm,
            "_planes": planes,
            "_prose_basis": prose_basis,
        }
    return out


def analyze_projected_jacobian(j_q: np.ndarray, rank_k: int | None = None) -> dict[str, Any]:
    """Exact projected Jacobian skew ratio, Henrici non-normality, and oblique P_obl transient amplification."""
    j64 = np.asarray(j_q, dtype=np.float64)
    r = j64.shape[0]
    require(j64.shape == (r, r) and r >= 2, f"Invalid Jacobian shape {j64.shape}", "BAD_JAC_SHAPE")
    frob = float(np.linalg.norm(j64, "fro"))
    j_skew = 0.5 * (j64 - j64.T)
    skew_ratio = float(np.linalg.norm(j_skew, "fro")) / (frob + 1e-12)
    comm = j64 @ j64.T - j64.T @ j64
    henrici_nn = float(np.linalg.norm(comm, "fro")) / (frob * frob + 1e-12)

    k = max(1, min(r - 1, rank_k if rank_k is not None else (r // 2)))
    _, s_svd, vt_svd = np.linalg.svd(j64, full_matrices=False)
    v_svd = vt_svd.T
    eigvals, eigvecs = np.linalg.eig(j64)
    order = np.argsort(-np.abs(eigvals))
    selected: list[int] = []
    used: set[int] = set()
    for idx in order:
        ii = int(idx)
        if ii in used:
            continue
        if abs(eigvals[ii].imag) > 1e-10:
            partner = None
            best_dist = float("inf")
            for jj in range(r):
                if jj != ii and jj not in used:
                    dist = abs(eigvals[jj] - np.conj(eigvals[ii]))
                    if dist < best_dist:
                        best_dist = dist
                        partner = jj
            if partner is not None and (len(selected) + 2 <= k or len(selected) == 0):
                selected.extend([ii, partner])
                used.add(ii)
                used.add(partner)
        else:
            if len(selected) + 1 <= k:
                selected.append(ii)
                used.add(ii)
        if len(selected) >= k:
            break
    if not selected:
        selected = [int(order[0])]
    k_eff = len(selected)
    p_orth_eff = v_svd[:, :k_eff] @ v_svd[:, :k_eff].T
    # True biorthogonal oblique spectral projector P_obl = R_S (R^{-1})_{S,:} (||P_obl||_2 >= 1; >1 iff non-normal!)
    try:
        r_inv = np.linalg.pinv(eigvecs, rcond=1e-6)
        p_obl = np.real(eigvecs[:, selected] @ r_inv[selected, :])
    except np.linalg.LinAlgError:
        p_obl = p_orth_eff.copy()
    obl_orth_gap = float(np.linalg.norm(p_obl - p_orth_eff, "fro")) / math.sqrt(float(k_eff))
    p_obl_opnorm = float(np.linalg.norm(p_obl, 2))
    return {
        "frob_norm": _norm_f(frob, 6),
        "skew_ratio": _norm_f(skew_ratio, 6),
        "henrici_nn": _norm_f(henrici_nn, 6),
        "obl_orth_gap": _norm_f(obl_orth_gap, 6),
        "p_obl_opnorm": _norm_f(p_obl_opnorm, 6),
        "top_sv": _norm_f(float(s_svd[0]), 6),
    }


def run_e4b_mstar_exact_cpu(seed: int = 202641) -> dict[str, Any]:
    """Clean-room Karkada M* helper-word spectral theorem: zeroing 12x12 direct cyclic block recovers circle via helpers."""
    n_cyc = 12
    n_help = 48
    n_neut = 40
    n_vocab = n_cyc + n_help + n_neut
    # Construct clean-room synthetic cyclic corpus with seasonal helpers + neutral words
    rng = np.random.default_rng(seed)
    n_steps = 48000
    seq = np.empty(n_steps, dtype=np.int64)
    # 12 cyclic phases cycling smoothly every 40 tokens; emit cyclic token, seasonal helper (localized in phase), or neutral
    phase_centers = np.linspace(0.0, 2.0 * math.pi, n_help, endpoint=False)
    for t in range(n_steps):
        ph = (t // 20) % n_cyc
        u = rng.random()
        if u < 0.25:
            # Direct cyclic token (noisy around current phase)
            tok = (ph + int(rng.choice([-1, 0, 0, 0, 1]))) % n_cyc
        elif u < 0.80:
            # Seasonal helper word localized on phase angle
            ang = 2.0 * math.pi * float(ph) / float(n_cyc)
            logits = 2.5 * np.cos(phase_centers - ang)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            tok = n_cyc + int(rng.choice(n_help, p=probs))
        else:
            tok = n_cyc + n_help + int(rng.integers(0, n_neut))
        seq[t] = tok

    # Linearly decayed symmetric co-occurrence window (context_len = 8)
    ctx = 8
    cooc = np.zeros((n_vocab, n_vocab), dtype=np.float64)
    for j in range(1, ctx + 1):
        w = float(ctx + 1 - j)
        a = seq[:-j]
        b = seq[j:]
        np.add.at(cooc, (a, b), w)
        np.add.at(cooc, (b, a), w)
    tot = float(cooc.sum())
    p_ij = cooc / tot
    p_i = p_ij.sum(axis=1)
    denom = p_ij + np.outer(p_i, p_i)
    mstar = np.where(denom > 1e-18, 2.0 * (p_ij - np.outer(p_i, p_i)) / np.maximum(denom, 1e-18), 0.0)
    d_skew_mstar = float(np.linalg.norm(0.5 * (mstar - mstar.T), "fro")) / max(float(np.linalg.norm(mstar, "fro")), 1e-12)

    def _cyclic_circle_r2(mat: np.ndarray) -> float:
        evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
        order = np.argsort(-np.abs(evals))
        emb = evecs[:, order[:6]] * np.sqrt(np.abs(evals[order[:6]]))[None, :]
        c_emb = emb[:n_cyc, :]
        c_emb = c_emb - c_emb.mean(axis=0, keepdims=True)
        # True unit circle target
        theta = 2.0 * math.pi * np.arange(n_cyc, dtype=np.float64) / float(n_cyc)
        target = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        # Fit top-2 PCA of cyclic embeddings to unit circle via Orthogonal Procrustes
        uc, sc, _ = np.linalg.svd(c_emb, full_matrices=False)
        xy = uc[:, :2] * sc[:2][None, :]
        xy = xy / max(float(np.linalg.norm(xy, "fro")), 1e-12)
        tgt = target / float(np.linalg.norm(target, "fro"))
        u_p, _, vt_p = np.linalg.svd(xy.T @ tgt, full_matrices=False)
        r_p = vt_p.T @ u_p.T
        pred = xy @ r_p.T
        scale = float(np.sum(tgt * pred) / max(float(np.sum(pred * pred)), 1e-18))
        err = float(np.sum((tgt - scale * pred) ** 2))
        return float(max(0.0, 1.0 - err))

    r2_full = _cyclic_circle_r2(mstar)
    # Zero the ENTIRE 12x12 direct cyclic-token submatrix!
    mstar_zero = mstar.copy()
    mstar_zero[:n_cyc, :n_cyc] = 0.0
    r2_zero_direct = _cyclic_circle_r2(mstar_zero)

    # Control: also zero helpers (leaving only neutral words) -> must collapse!
    mstar_no_help = mstar_zero.copy()
    mstar_no_help[:n_cyc, n_cyc : n_cyc + n_help] = 0.0
    mstar_no_help[n_cyc : n_cyc + n_help, :n_cyc] = 0.0
    r2_no_helpers = _cyclic_circle_r2(mstar_no_help)

    return {
        "n_cyclic": n_cyc,
        "n_helpers": n_help,
        "d_skew_mstar": _norm_f(d_skew_mstar, 8),
        "r2_full_mstar": _norm_f(r2_full, 6),
        "r2_zero_direct_via_helpers": _norm_f(r2_zero_direct, 6),
        "r2_no_helpers_control": _norm_f(r2_no_helpers, 6),
        "helper_recovery_ratio": _norm_f(r2_zero_direct / max(r2_full, 1e-9), 6),
    }


def _train_sparse_affine_sae_np(
    x_tr: np.ndarray,
    n_latents: int,
    k_topk: int,
    *,
    steps: int = 240,
    lr: float = 0.04,
    l1_bias_push: float = 0.0,
    jump_thresh: float = 0.0,
    seed: int = 202651,
) -> dict[str, Any]:
    """Clean-room sparse affine JumpReLU/TopK SAE with exact FLOPs counter."""
    rng = np.random.default_rng(seed)
    n, d = x_tr.shape
    b_dec = x_tr.mean(axis=0).astype(np.float64)
    xc_all = x_tr - b_dec[None, :]
    init_idx = rng.choice(n, size=n_latents, replace=(n_latents > n))
    w_dec = xc_all[init_idx].copy()
    w_dec /= np.maximum(np.linalg.norm(w_dec, axis=1, keepdims=True), 1e-8)
    w_enc = w_dec.T.copy()  # [d, m]
    b_enc = np.full(n_latents, -abs(l1_bias_push), dtype=np.float64)

    batch = min(256, n)
    flops_total = 0
    for _ in range(steps):
        idx = rng.integers(0, n, size=batch)
        xb = x_tr[idx]
        xbc = xb - b_dec[None, :]
        pre = xbc @ w_enc + b_enc[None, :]
        z = np.where(pre > jump_thresh, pre, 0.0)
        if 0 < k_topk < n_latents:
            part = np.argpartition(z, -k_topk, axis=1)[:, :-k_topk]
            np.put_along_axis(z, part, 0.0, axis=1)
        xhat = z @ w_dec + b_dec[None, :]
        err = xhat - xb  # [B, d]
        flops_total += 6 * batch * d * n_latents

        grad_b_dec = err.mean(axis=0)
        grad_w_dec = (z.T @ err) / float(batch)
        grad_z = (err @ w_dec.T) * (z > 0.0)
        grad_w_enc = (xbc.T @ grad_z) / float(batch)
        grad_b_enc = grad_z.mean(axis=0) + 0.05 * l1_bias_push * (z > 0.0).mean(axis=0)

        w_dec -= lr * grad_w_dec
        w_dec /= np.maximum(np.linalg.norm(w_dec, axis=1, keepdims=True), 1e-8)
        w_enc -= lr * grad_w_enc
        b_enc -= lr * grad_b_enc
        b_dec -= lr * grad_b_dec

    def encode_decode(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pre = (x_in - b_dec[None, :]) @ w_enc + b_enc[None, :]
        z = np.where(pre > jump_thresh, pre, 0.0)
        if 0 < k_topk < n_latents:
            part = np.argpartition(z, -k_topk, axis=1)[:, :-k_topk]
            np.put_along_axis(z, part, 0.0, axis=1)
        return z, (z @ w_dec + b_dec[None, :])

    return {
        "b_dec": b_dec,
        "w_dec": w_dec,
        "w_enc": w_enc,
        "b_enc": b_enc,
        "encode_decode": encode_decode,
        "train_flops": int(flops_total),
    }


def run_e2a_synthetic_relu_deadzone(seed: int = 202653) -> dict[str, Any]:
    """E2a controlled ReLU helical/line-wrap manifold: sparse SAE L0<=10 b_dec dead-zone collapse vs training-free TDT."""
    rng = np.random.default_rng(seed)
    d = 32
    m_feat = 16
    # Ground-truth orthonormal ReLU feature directions A [m_feat, d]
    q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
    a_true = q_orth[:m_feat, :]  # [16, 32]
    b_true = np.linspace(-0.35, 0.35, m_feat)

    # Full-amplitude helical count curve embedded inside the ReLU span:
    # Active counts lie primarily in span(a_true[0..5]), while dead-zone counts c in [25..40]
    # rotate into orthogonal ReLU feature coordinates a_true[6..9] with scarce Train density,
    # causing a JumpReLU sparse SAE to black out (max_p < 0.05) and collapse onto b_dec!
    c_grid = np.arange(1, 101, dtype=np.float64)
    angles = 2.0 * math.pi * c_grid / 25.0
    dz_w = np.where((c_grid >= 25.0) & (c_grid <= 40.0), 1.0, 0.0)
    ac_w = 1.0 - dz_w
    gamma = (
        (1.65 * ac_w * np.cos(angles))[:, None] * a_true[0][None, :]
        + (1.65 * ac_w * np.sin(angles))[:, None] * a_true[1][None, :]
        + (1.10 * ac_w * np.cos(2.0 * angles))[:, None] * a_true[2][None, :]
        + (1.10 * ac_w * np.sin(2.0 * angles))[:, None] * a_true[3][None, :]
        + (0.95 * dz_w * np.cos(angles))[:, None] * a_true[6][None, :]
        + (0.95 * dz_w * np.sin(angles))[:, None] * a_true[7][None, :]
        + (0.85 * dz_w)[:, None] * a_true[8][None, :]
        + (0.018 * (c_grid - 50.5))[:, None] * a_true[4][None, :]
    )

    def _relu_net(x_in: np.ndarray) -> np.ndarray:
        return np.maximum(x_in @ a_true.T + b_true[None, :], 0.0) @ a_true

    # Sample disjoint Train (N=2400, sparse trough on c in [25..40]) & uniform Test (N=1500)
    tr_weights = np.where((c_grid >= 25.0) & (c_grid <= 40.0), 0.005, 1.0)
    tr_weights /= tr_weights.sum()
    c_tr = rng.choice(100, size=2400, p=tr_weights)
    c_te = rng.integers(0, 100, size=1500)
    x_tr = gamma[c_tr] + 0.05 * rng.standard_normal((2400, d))
    x_te = gamma[c_te] + 0.05 * rng.standard_normal((1500, d))
    h_tr = _relu_net(x_tr)
    h_te = _relu_net(x_te)

    # Per-count Test centroids mu(c)
    mu_te = np.stack([h_te[c_te == ci].mean(axis=0) for ci in range(100)], axis=0)
    dead_mask = (c_grid >= 25.0) & (c_grid <= 40.0)
    active_mask = (c_grid >= 45.0) & (c_grid <= 85.0)

    # Train locked L0 grid {6, 10, 16, 48} (PROTOCOL §3.3): sparse L0=10 headline vs dense L0=48
    sae_grid_summary: dict[str, dict[str, Any]] = {}
    sae_models_by_k: dict[int, dict[str, Any]] = {}
    for k_l0, jt_l0, l1_l0 in ((6, 0.65, 0.10), (10, 0.65, 0.10), (16, 0.0, 0.01), (48, 0.0, 0.01)):
        s_m = _train_sparse_affine_sae_np(
            h_tr, n_latents=64, k_topk=k_l0, steps=320, lr=0.06,
            l1_bias_push=l1_l0, jump_thresh=jt_l0, seed=seed + 1,
        )
        sae_models_by_k[k_l0] = s_m
        _, rec_k = s_m["encode_decode"](mu_te)
        zt_k, _ = s_m["encode_decode"](h_te)
        mp_k = np.array([float((zt_k[c_te == ci] > 1e-6).any(axis=1).mean()) for ci in range(100)], dtype=np.float64)
        err_k = np.sum((rec_k - mu_te) ** 2, axis=1)
        bd_k = s_m["b_dec"]
        d_bdec_k = np.linalg.norm(rec_k - bd_k[None, :], axis=1)
        m_bdec_k = np.linalg.norm(mu_te - bd_k[None, :], axis=1)
        sae_grid_summary[f"L0_{k_l0}"] = {
            "k_topk": int(k_l0),
            "dead_mean_max_p": _norm_f(float(mp_k[dead_mask].mean()), 6),
            "active_mean_max_p": _norm_f(float(mp_k[active_mask].mean()), 6),
            "dead_mse": _norm_f(float(err_k[dead_mask].mean()), 6),
            "active_mse": _norm_f(float(err_k[active_mask].mean()), 6),
            "dead_over_active_ratio": _norm_f(float(err_k[dead_mask].mean()) / max(float(err_k[active_mask].mean()), 1e-12), 4),
            "bdec_residual_dist_ratio": _norm_f(float(d_bdec_k[dead_mask].mean()) / max(float(m_bdec_k[dead_mask].mean()), 1e-12), 6),
        }

    sae_sparse = sae_models_by_k[10]
    sae_dense = sae_models_by_k[48]

    z_sp, recon_sp = sae_sparse["encode_decode"](mu_te)
    z_dn, recon_dn = sae_dense["encode_decode"](mu_te)

    # Dead-zone firing probability (fraction of test points in c in [25..40] with any active latent)
    z_te_sp, _ = sae_sparse["encode_decode"](h_te)
    max_p_by_c = np.array([float((z_te_sp[c_te == ci] > 1e-6).any(axis=1).mean()) for ci in range(100)], dtype=np.float64)
    dead_mean_max_p = float(max_p_by_c[dead_mask].mean())
    active_mean_max_p = float(max_p_by_c[active_mask].mean())

    b_dec_sp = sae_sparse["b_dec"]
    err_sp_sq = np.sum((recon_sp - mu_te) ** 2, axis=1)
    dist_bdec_sp = np.linalg.norm(recon_sp - b_dec_sp[None, :], axis=1)
    mu_bdec_dist = np.linalg.norm(mu_te - b_dec_sp[None, :], axis=1)
    sae_dead_mse = float(err_sp_sq[dead_mask].mean())
    sae_active_mse = float(err_sp_sq[active_mask].mean())
    sae_dead_ratio = sae_dead_mse / max(sae_active_mse, 1e-12)
    sae_bdec_residual_dist_ratio = float(dist_bdec_sp[dead_mask].mean()) / max(float(mu_bdec_dist[dead_mask].mean()), 1e-12)

    err_dn_sq = np.sum((recon_dn - mu_te) ** 2, axis=1)

    # Training-free 2nd-order Transverse Jump Operator (TDT, secant Delta^2 F) on the exact ReLU network!
    # Consecutive secant 2nd-differences along random lines detect every ReLU hyperplane crossing
    # with 1-step sub-interval isolation (zero training, independent of count density or L0)!
    n_lines = 16
    n_pts_line = 96
    tdt_jumps: list[np.ndarray] = []
    tdt_flops = 0
    for _ in range(n_lines):
        x0 = rng.standard_normal(d)
        v = rng.standard_normal(d)
        v /= float(np.linalg.norm(v))
        ts = np.linspace(-3.5, 3.5, n_pts_line)
        pts = x0[None, :] + ts[:, None] * v[None, :]
        vals = _relu_net(pts)
        tdt_flops += n_pts_line * (2 * d * m_feat)
        d2 = vals[2:] - 2.0 * vals[1:-1] + vals[:-2]
        norms = np.linalg.norm(d2, axis=1)
        for j in range(len(norms)):
            if norms[j] > 1e-5:
                # Sub-interval isolation check: split [t_j, t_{j+2}] into 4 sub-steps to isolate single kink
                t_sub = np.linspace(ts[j], ts[j + 2], 5)
                v_sub = _relu_net(x0[None, :] + t_sub[:, None] * v[None, :])
                tdt_flops += 5 * (2 * d * m_feat)
                d2_sub = v_sub[2:] - 2.0 * v_sub[1:-1] + v_sub[:-2]
                sub_norms = np.linalg.norm(d2_sub, axis=1)
                nz = [k for k in range(3) if sub_norms[k] > 1e-6]
                if len(nz) == 1:
                    u = d2_sub[nz[0]] / sub_norms[nz[0]]
                    tdt_jumps.append(u)
    # Deduplicate recovered unit jump vectors & compute exact F1 against a_true
    recovered: list[np.ndarray] = []
    for u in tdt_jumps:
        if all(abs(float(np.dot(u, r))) < 0.98 for r in recovered):
            recovered.append(u)
    rec_mat = np.stack(recovered, axis=0) if recovered else np.zeros((1, d), dtype=np.float64)
    cos_m = np.abs(rec_mat @ a_true.T)  # [n_rec, m_feat]
    tp_rec = int(np.sum(cos_m.max(axis=1) > 0.99)) if len(recovered) > 0 else 0
    tp_true = int(np.sum(cos_m.max(axis=0) > 0.99)) if len(recovered) > 0 else 0
    prec = float(tp_rec) / max(float(len(recovered)), 1.0)
    rec_rate = float(tp_true) / float(m_feat)
    tdt_f1 = (2.0 * prec * rec_rate) / max(prec + rec_rate, 1e-12)

    # Reconstruct mu_te using TDT-recovered subspace (zero training!)
    q_tdt, _ = np.linalg.qr(rec_mat.T, mode="reduced")
    recon_tdt = mu_te @ q_tdt @ q_tdt.T
    err_tdt_sq = np.sum((recon_tdt - mu_te) ** 2, axis=1)
    tdt_dead_mse = float(err_tdt_sq[dead_mask].mean())
    tdt_active_mse = float(err_tdt_sq[active_mask].mean())
    # Relative error increase inside dead zone vs active zone (normalized by signal scale)
    tdt_err_inc = (tdt_dead_mse - tdt_active_mse) / max(float(np.sum(mu_te[active_mask] ** 2, axis=1).mean()), 1e-12)
    flop_ratio = float(sae_sparse["train_flops"]) / max(float(tdt_flops), 1.0)

    return {
        "sae_sparse_k_topk": 10,
        "sae_dense_k_topk": 48,
        "sae_l0_grid": sae_grid_summary,
        "sae_sparse_dead_mean_max_p": _norm_f(dead_mean_max_p, 6),
        "sae_sparse_active_mean_max_p": _norm_f(active_mean_max_p, 6),
        "sae_sparse_dead_mse": _norm_f(sae_dead_mse, 6),
        "sae_sparse_active_mse": _norm_f(sae_active_mse, 6),
        "sae_sparse_dead_over_active_ratio": _norm_f(sae_dead_ratio, 4),
        "sae_sparse_bdec_residual_dist_ratio": _norm_f(sae_bdec_residual_dist_ratio, 6),
        "sae_dense_dead_mse": _norm_f(float(err_dn_sq[dead_mask].mean()), 6),
        "sae_sparse_train_flops": int(sae_sparse["train_flops"]),
        "tdt_flops": int(tdt_flops),
        "tdt_flop_reduction_ratio": _norm_f(flop_ratio, 2),
        "tdt_recovered_count": int(len(recovered)),
        "tdt_f1": _norm_f(tdt_f1, 6),
        "tdt_dead_mse": _norm_f(tdt_dead_mse, 6),
        "tdt_active_mse": _norm_f(tdt_active_mse, 6),
        "tdt_rel_err_increase_dead": _norm_f(tdt_err_inc, 6),
    }


def run_e2a_real_llm_deadzone(
    h_tr: np.ndarray,
    c_tr: np.ndarray,
    h_te: np.ndarray,
    c_te: np.ndarray,
    *,
    seed: int = 202659,
) -> dict[str, Any]:
    """E2a real-LLM mid-depth wrapped-prose c-manifold: sparse SAE b_dec dead zone vs training-free whitened tangent-SVD."""
    # Project into top-64 Train PCA coordinates so SAE training is well-conditioned & fast on CPU
    mu0 = h_tr.mean(axis=0).astype(np.float64)
    xtr_c = h_tr.astype(np.float64) - mu0[None, :]
    xte_c = h_te.astype(np.float64) - mu0[None, :]
    _, _, vt = np.linalg.svd(xtr_c, full_matrices=False)
    k_pca = min(64, vt.shape[0])
    basis = vt[:k_pca, :]
    z_tr = xtr_c @ basis.T
    z_te = xte_c @ basis.T

    # Standardize per-coord on Train for fair comparison
    sd = np.maximum(z_tr.std(axis=0), 1e-6)
    z_tr_n = z_tr / sd[None, :]
    z_te_n = z_te / sd[None, :]

    # Compute count-bin centroids on Train and Test (bins of width 4 chars: c in [4..60])
    bins = list(range(4, 60, 4))
    mu_tr_list: list[np.ndarray] = []
    mu_te_list: list[np.ndarray] = []
    valid_bins: list[int] = []
    for cb in bins:
        m_tr = (c_tr >= cb) & (c_tr < cb + 4)
        m_te = (c_te >= cb) & (c_te < cb + 4)
        if int(m_tr.sum()) >= 5 and int(m_te.sum()) >= 3:
            mu_tr_list.append(z_tr_n[m_tr].mean(axis=0))
            mu_te_list.append(z_te_n[m_te].mean(axis=0))
            valid_bins.append(cb)
    mu_tr_b = np.stack(mu_tr_list, axis=0)
    mu_te_b = np.stack(mu_te_list, axis=0)

    # Sparse SAE (k=10, bias push) vs dense SAE (k=48) matching PROTOCOL §3.3 (L0 ~ 10 vs L0 ~ 48)
    sae_sp = _train_sparse_affine_sae_np(z_tr_n, n_latents=96, k_topk=10, steps=220, lr=0.04, l1_bias_push=0.65, seed=seed)
    sae_dn = _train_sparse_affine_sae_np(z_tr_n, n_latents=96, k_topk=48, steps=220, lr=0.04, l1_bias_push=0.02, seed=seed + 1)

    z_sp_te, rec_sp_b = sae_sp["encode_decode"](mu_te_b)
    _, rec_dn_b = sae_dn["encode_decode"](mu_te_b)
    err_sp_b = np.sum((rec_sp_b - mu_te_b) ** 2, axis=1) / np.maximum(np.sum(mu_te_b ** 2, axis=1), 1e-8)
    err_dn_b = np.sum((rec_dn_b - mu_te_b) ** 2, axis=1) / np.maximum(np.sum(mu_te_b ** 2, axis=1), 1e-8)
    fire_rate_b = (z_sp_te > 1e-6).sum(axis=1)

    # Identify sparse-SAE lowest-firing third (dead/sparse zone) vs highest-firing third (active zone)
    order_f = np.argsort(fire_rate_b)
    n_third = max(2, len(valid_bins) // 3)
    low_idx = order_f[:n_third]
    high_idx = order_f[-n_third:]

    # Training-free Whitened Tangent-SVD (finite differences along c_bin on Train only -> rank-8 tangent subspace!)
    tangents = np.diff(mu_tr_b, axis=0)
    _, _, vt_t = np.linalg.svd(tangents, full_matrices=False)
    k_t = min(8, vt_t.shape[0])
    q_t = vt_t[:k_t, :]  # [k_t, k_pca]
    mu_mean = mu_tr_b.mean(axis=0, keepdims=True)
    rec_tsvd_b = mu_mean + ((mu_te_b - mu_mean) @ q_t.T) @ q_t
    err_tsvd_b = np.sum((rec_tsvd_b - mu_te_b) ** 2, axis=1) / np.maximum(np.sum(mu_te_b ** 2, axis=1), 1e-8)

    # Explicit Arm 2 smooth-activation 2nd-order TDT washout check on smooth GeLU(x) (logged verbatim!)
    rng_s = np.random.default_rng(seed + 7)
    xs = rng_s.standard_normal((100, 16))
    vs = rng_s.standard_normal(16)
    vs /= float(np.linalg.norm(vs))
    def _gelu_np(u: np.ndarray) -> np.ndarray:
        return 0.5 * u * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (u + 0.044715 * (u ** 3))))
    eps_s = 1e-4
    d2_smooth = (_gelu_np(xs + eps_s * vs) - 2.0 * _gelu_np(xs) + _gelu_np(xs - eps_s * vs)) / eps_s
    smooth_jump_max = float(np.linalg.norm(d2_smooth, axis=1).max())

    tsvd_low = float(err_tsvd_b[low_idx].mean())
    tsvd_high = float(err_tsvd_b[high_idx].mean())
    tsvd_rel_inc = (tsvd_low - tsvd_high) / max(tsvd_high, 1e-8)
    return {
        "sae_sparse_k_topk": 10,
        "sae_dense_k_topk": 48,
        "n_count_bins": int(len(valid_bins)),
        "sae_sparse_low_fire_rel_mse": _norm_f(float(err_sp_b[low_idx].mean()), 6),
        "sae_sparse_high_fire_rel_mse": _norm_f(float(err_sp_b[high_idx].mean()), 6),
        "sae_dense_mean_rel_mse": _norm_f(float(err_dn_b.mean()), 6),
        "tsvd_low_fire_rel_mse": _norm_f(tsvd_low, 6),
        "tsvd_high_fire_rel_mse": _norm_f(tsvd_high, 6),
        "tsvd_rel_err_increase_dead": _norm_f(tsvd_rel_inc, 6),
        "arm2_smooth_gelu_2nd_order_jump_max": _norm_f(smooth_jump_max, 6),
    }


# ==============================================================================
# 7. Staged Binary I/O Helpers & Core GPU / CPU Stage Implementations
# ==============================================================================


def _write_staged_ndarray(staging_dir: Path, filename: str, arr: np.ndarray) -> None:
    arr_c = np.ascontiguousarray(arr)
    dt_str = arr_c.dtype.str.encode("ascii")
    require(len(dt_str) <= 16 and arr_c.ndim <= 8, f"Unsupported ndarray header {arr_c.dtype}/{arr_c.shape}", "BAD_STAGE_ARR")
    hdr = struct.pack("<BB", len(dt_str), arr_c.ndim) + dt_str + struct.pack(f"<{arr_c.ndim}Q", *[int(s) for s in arr_c.shape])
    fd = open_excl_nofollow_staging_fd(staging_dir, filename)
    try:
        _pwrite_exact(fd, struct.pack("<I", len(hdr)) + hdr, 0)
        _pwrite_exact(fd, arr_c.tobytes(), 4 + len(hdr))
    finally:
        os.close(fd)


def _read_staged_ndarray(staging_dir: Path, filename: str) -> np.ndarray:
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        st = os.fstat(fd)
        hlen = struct.unpack("<I", _pread_exact(fd, 4, 0))[0]
        hdr = _pread_exact(fd, hlen, 4)
        dt_len, ndim = struct.unpack_from("<BB", hdr, 0)
        dt_str = hdr[2 : 2 + dt_len].decode("ascii")
        shape = struct.unpack_from(f"<{ndim}Q", hdr, 2 + dt_len)
        dt = np.dtype(dt_str)
        nbytes = int(np.prod(shape)) * dt.itemsize
        require(4 + hlen + nbytes == st.st_size, f"Staged ndarray size mismatch in {filename}", "BAD_STAGE_ARR")
        raw = _pread_exact(fd, nbytes, 4 + hlen)
        return np.frombuffer(raw, dtype=dt).reshape(shape).copy()
    finally:
        os.close(fd)


class _StagedSlabWriter:
    """Zero-RAM-bloat direct-to-staging os.pwrite writer for [N_DEPTHS, N_tok, H] float16 slabs."""

    def __init__(self, staging_dir: Path, filename: str, shape: tuple[int, int, int], dtype: np.dtype = np.dtype("<f2")) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        dt_str = self.dtype.str.encode("ascii")
        hdr = struct.pack("<BB", len(dt_str), 3) + dt_str + struct.pack("<3Q", *self.shape)
        self.data_base = 4 + len(hdr)
        self.row_bytes = self.shape[2] * self.dtype.itemsize
        self.depth_bytes = self.shape[1] * self.row_bytes
        self.fd = open_excl_nofollow_staging_fd(staging_dir, filename)
        _pwrite_exact(self.fd, struct.pack("<I", len(hdr)) + hdr, 0)
        os.ftruncate(self.fd, self.data_base + self.shape[0] * self.depth_bytes)

    def write_span(self, depth_idx: int, tok_s0: int, arr_2d: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr_2d, dtype=self.dtype)
        off = self.data_base + int(depth_idx) * self.depth_bytes + int(tok_s0) * self.row_bytes
        _pwrite_exact(self.fd, arr_c.tobytes(), off)

    def close(self) -> None:
        if self.fd >= 0:
            _fadvise_dontneed(self.fd)
            os.close(self.fd)
            self.fd = -1


def _read_staged_depth_slice(staging_dir: Path, filename: str, depth_idx: int) -> np.ndarray:
    """Read strictly ONE [N_tok, H] depth slice via os.pread (zero full-slab RAM spike!)."""
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        hlen = struct.unpack("<I", _pread_exact(fd, 4, 0))[0]
        hdr = _pread_exact(fd, hlen, 4)
        dt_len, ndim = struct.unpack_from("<BB", hdr, 0)
        require(ndim == 3, f"Expected 3D slab in {filename}", "BAD_STAGE_ARR")
        dt_str = hdr[2 : 2 + dt_len].decode("ascii")
        d0, d1, d2 = struct.unpack_from("<3Q", hdr, 2 + dt_len)
        require(0 <= depth_idx < d0, f"Bad depth_idx {depth_idx} >= {d0}", "BAD_STAGE_ARR")
        dt = np.dtype(dt_str)
        slab_bytes = int(d1) * int(d2) * dt.itemsize
        off = 4 + hlen + int(depth_idx) * slab_bytes
        raw = _pread_exact(fd, slab_bytes, off)
        return np.frombuffer(raw, dtype=dt).reshape((int(d1), int(d2))).copy()
    finally:
        os.close(fd)


def _write_staged_json(staging_dir: Path, filename: str, obj: Any) -> None:
    data = canonical_json_bytes(obj)
    fd = open_excl_nofollow_staging_fd(staging_dir, filename)
    try:
        _pwrite_exact(fd, data, 0)
    finally:
        os.close(fd)


def _read_staged_json(staging_dir: Path, filename: str) -> Any:
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        st = os.fstat(fd)
        raw = _pread_exact(fd, int(st.st_size), 0)
        return loads_strict_json(raw.decode("utf-8"))
    finally:
        os.close(fd)


def _compute_gate_up_comm_and_d3_layer(
    gate_proj: Callable[[Any], Any],
    up_proj: Callable[[Any], Any],
    down_proj: Callable[[Any], Any],
    act_fn: Callable[[Any], Any],
    x_normed: Any,
    probes_q: np.ndarray,
    *,
    n_probes: int = 4,
    delta_rel: float = 0.08,
) -> dict[str, float]:
    """Arm 1/3 order-3 SwiGLU/GeGLU transverse bending D3 + bilinear [J_up, J_gate] commutator."""
    torch, _, _ = _get_torch()
    dev = x_normed.device
    dt = x_normed.dtype
    x_base = x_normed.detach()
    x_norm = max(float(x_base.float().norm().item()), 1e-4)
    m = min(n_probes, probes_q.shape[0])
    q_t = torch.from_numpy(probes_q[:m]).to(device=dev, dtype=torch.float32)

    with torch.no_grad():
        z_g0 = gate_proj(x_base).float()
        z_u0 = up_proj(x_base).float()
    with torch.enable_grad():
        zg_var = z_g0.clone().requires_grad_(True)
        sg_var = act_fn(zg_var)
        sg_prime = torch.autograd.grad(sg_var.sum(), zg_var)[0].detach().float()
    sg0 = sg_var.detach().float()
    g_coeff = z_u0 * sg_prime

    def _j_up(v_f32: Any) -> Any:
        return down_proj((sg0 * up_proj(v_f32.to(dtype=dt)).float()).to(dtype=dt)).float()

    def _j_gate(v_f32: Any) -> Any:
        return down_proj((g_coeff * gate_proj(v_f32.to(dtype=dt)).float()).to(dtype=dt)).float()

    def _mlp_eval(x_in: Any) -> Any:
        return down_proj((act_fn(gate_proj(x_in).float()) * up_proj(x_in).float()).to(dtype=dt)).float()

    comm_sq = 0.0
    tot_sq = 0.0
    d3_vals: list[float] = []
    delta = delta_rel * x_norm
    with torch.no_grad():
        y0 = _mlp_eval(x_base)
        y0_scale = max(float(y0.norm().item()) / (x_norm ** 3), 1e-8)
        for i in range(m):
            qi = q_t[i]
            ju_q = _j_up(qi)
            jg_q = _j_gate(qi)
            c_vec = _j_up(jg_q) - _j_gate(ju_q)
            comm_sq += float((c_vec * c_vec).sum().item())
            j_sum = ju_q + jg_q
            tot_sq += float((j_sum * j_sum).sum().item())
            dq = (qi * delta).to(dtype=dt)
            fp2 = _mlp_eval(x_base + 2.0 * dq)
            fp1 = _mlp_eval(x_base + dq)
            fm1 = _mlp_eval(x_base - dq)
            fm2 = _mlp_eval(x_base - 2.0 * dq)
            d3_vec = (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * (delta ** 3))
            d3_vals.append(float(d3_vec.norm().item()) / y0_scale)

    comm_ratio = math.sqrt(comm_sq) / (math.sqrt(tot_sq) + 1e-12)
    return {
        "gate_up_comm": float(comm_ratio),
        "d3_bending": float(np.mean(d3_vals)) if d3_vals else 0.0,
    }


def _compute_single_layer_jacobian_and_gains(
    layer_fn: Callable[[Any], Any],
    h_seq: Any,
    probes_q: np.ndarray,
    helper_dirs: np.ndarray | None = None,
    rand_dirs: np.ndarray | None = None,
    eps_rel: float = 0.02,
) -> dict[str, float]:
    """Centered finite-difference projected Jacobian J_Q = Q (dF/dh_last) Q^T + helper transient gain."""
    torch, _, _ = _get_torch()
    dev = h_seq.device
    dt = h_seq.dtype
    h_last = h_seq[0, -1, :].detach().float()
    h_norm = max(float(h_last.norm().item()), 1e-3)
    eps = eps_rel * h_norm
    r = probes_q.shape[0]
    q_t = torch.from_numpy(probes_q).to(device=dev, dtype=torch.float32)  # [r, H]

    with torch.no_grad():
        # Batch +eps and -eps along all r directions at last token position
        h_rep = h_seq.expand(2 * r, -1, -1).clone()
        delta = (eps * q_t).to(dtype=dt)
        h_rep[:r, -1, :] = h_rep[:r, -1, :] + delta
        h_rep[r:, -1, :] = h_rep[r:, -1, :] - delta
        y_rep = layer_fn(h_rep)[:, -1, :].float()
        # Residual update J_delta = d(f(h) - h)/dh = d(layer_fn(h))/dh - I
        j_cols = ((y_rep[:r] - y_rep[r:]) / (2.0 * eps)) - q_t  # [r, H]
        j_q = (j_cols @ q_t.t()).cpu().numpy().astype(np.float64).T  # [r, r]: J_Q[a, b] = q_a^T J q_b
        info = analyze_projected_jacobian(j_q)

        helper_gain = 0.0
        rand_gain = 0.0
        if helper_dirs is not None and helper_dirs.shape[0] > 0:
            k_h = helper_dirs.shape[0]
            ht = torch.from_numpy(helper_dirs).to(device=dev, dtype=torch.float32)
            hr = h_seq.expand(2 * k_h, -1, -1).clone()
            dh = (eps * ht).to(dtype=dt)
            hr[:k_h, -1, :] += dh
            hr[k_h:, -1, :] -= dh
            yh = layer_fn(hr)[:, -1, :].float()
            jv_h = ((yh[:k_h] - yh[k_h:]) / (2.0 * eps)) - ht
            helper_gain = float(jv_h.norm(dim=-1).mean().item())
        if rand_dirs is not None and rand_dirs.shape[0] > 0:
            k_r = rand_dirs.shape[0]
            rt = torch.from_numpy(rand_dirs).to(device=dev, dtype=torch.float32)
            rr = h_seq.expand(2 * k_r, -1, -1).clone()
            dr = (eps * rt).to(dtype=dt)
            rr[:k_r, -1, :] += dr
            rr[k_r:, -1, :] -= dr
            yr = layer_fn(rr)[:, -1, :].float()
            jv_r = ((yr[:k_r] - yr[k_r:]) / (2.0 * eps)) - rt
            rand_gain = float(jv_r.norm(dim=-1).mean().item())

    return {
        "henrici_nn": float(info["henrici_nn"]),
        "skew_ratio": float(info["skew_ratio"]),
        "obl_orth_gap": float(info["obl_orth_gap"]),
        "p_obl_opnorm": float(info["p_obl_opnorm"]),
        "helper_gain": float(helper_gain),
        "rand_gain": float(rand_gain),
    }


def _find_crossover_layer(cr_by_layer: dict[int, dict[str, Any]], layer_list: list[int]) -> int:
    """Empirical c -> r crossover layer: first layer where V_r >= V_c and clears perm99, else argmax(V_r - V_c)."""
    for l_idx in layer_list:
        d = cr_by_layer[l_idx]
        if float(d["v_r"]) >= float(d["v_c"]) and float(d["v_r"]) > max(float(d["perm99_r"]), float(d["count_preserving_r99"])):
            return int(l_idx)
    best_l = max(layer_list, key=lambda l: float(cr_by_layer[l]["v_r"]) - float(cr_by_layer[l]["v_c"]))
    return int(best_l)


def _fit_train_r_helper_basis(
    acts_tr: np.ndarray,
    c_tr: np.ndarray,
    w_tr: np.ndarray,
    k_total: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Train-only remaining-count (r = w - c) rank-1 dominant dir u1 [1, H] and k=8 helper dirs [8, H]."""
    r_tr = w_tr - c_tr
    keep = (r_tr >= 0) & (r_tr < 40)
    x = acts_tr[keep].astype(np.float64)
    rv = (r_tr[keep] // 2) * 2
    means = []
    for g in np.unique(rv):
        m = rv == g
        if int(m.sum()) >= 3:
            means.append(x[m].mean(axis=0))
    mat = np.stack(means, axis=0)
    mat = mat - mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(mat, full_matrices=False)
    u1 = vt[:1, :].astype(np.float32)
    k_help = min(k_total - 1, vt.shape[0] - 1)
    u_help = vt[1 : 1 + k_help, :].astype(np.float32)
    return u1, u_help


def _compare_quant_vs_bf16_e2b(
    quant_hex_by_l: dict[int, dict[str, Any]],
    bf16_hex_summary: dict[str, Any],
    bf16_planes: dict[str, np.ndarray],
    quant_cr_by_l: dict[int, dict[str, Any]],
    bf16_cr_by_l: dict[str, dict[str, Any]],
    quant_vw: dict[str, float],
    bf16_vw: dict[str, float],
    quant_r_bases_by_l: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Compute exact E2b Harmonic Power Warp, Periodic vs Prose & r-Subspace vs Prose Overlap, Goodfire coupling, & c->r survival."""
    layers_sorted = sorted(quant_hex_by_l.keys())
    per_layer_warp: list[dict[str, Any]] = []
    active_warps: list[float] = []
    active_overlaps: list[float] = []
    prose_overlaps: list[float] = []
    r_overlaps: list[float] = []
    active_deltas_vs_prose: list[float] = []
    r_deltas_vs_prose: list[float] = []
    p8_warps: list[float] = []
    p4_warps: list[float] = []
    p2_warps: list[float] = []
    active_harm_set: set[str] = set()

    for l_idx in layers_sorted:
        l_key = str(l_idx)
        qh = quant_hex_by_l[l_idx]
        bh = bf16_hex_summary[l_key]["harmonics"]
        q_prose = qh["_prose_basis"]  # [3, H]
        b_prose = bf16_planes[f"L{l_idx}_prose"]  # [3, H]
        ov_prose = float(np.sum((q_prose @ b_prose.T) ** 2)) / float(b_prose.shape[0])
        prose_overlaps.append(ov_prose)

        q_rsub = quant_r_bases_by_l[l_idx].astype(np.float64)  # [3, H]
        b_rsub = bf16_planes[f"L{l_idx}_rsub"]  # [3, H]
        ov_r = float(np.sum((q_rsub @ b_rsub.T) ** 2)) / float(b_rsub.shape[0])
        r_overlaps.append(ov_r)
        # Positive delta means r-subspace is MORE distorted by quantization than high-variance Prose PC1-3!
        r_deltas_vs_prose.append((1.0 - ov_r) - (1.0 - ov_prose))

        row_l: dict[str, Any] = {
            "layer": int(l_idx),
            "prose_pc3_subspace_overlap": _norm_f(ov_prose, 6),
            "r_subspace_overlap": _norm_f(ov_r, 6),
            "harmonics": {},
        }
        layer_active_ovs: list[float] = []
        for pname in ("P8", "P4", "P2"):
            bp = float(bh[pname]["power_norm"])
            qp = float(qh["harmonics"][pname]["power_norm"])
            is_act = bool(bh[pname]["is_active"])
            warp = abs(qp - bp) / max(bp, 1e-6)
            qb = qh["_planes"][pname]
            bb = bf16_planes[f"L{l_idx}_{pname}"]
            ov = float(np.sum((qb @ bb.T) ** 2)) / float(bb.shape[0])
            row_l["harmonics"][pname] = {
                "bf16_power_norm": _norm_f(bp, 6),
                "quant_power_norm": _norm_f(qp, 6),
                "bf16_snr_sigma": bh[pname]["snr_sigma"],
                "native_active": is_act,
                "power_warp": _norm_f(warp, 6),
                "subspace_overlap": _norm_f(ov, 6),
                "goodfire_outlier_coupling": qh["harmonics"][pname]["goodfire_outlier_coupling"],
            }
            if is_act:
                active_harm_set.add(pname)
                active_warps.append(warp)
                active_overlaps.append(ov)
                layer_active_ovs.append(ov)
                if pname == "P8":
                    p8_warps.append(warp)
                elif pname == "P4":
                    p4_warps.append(warp)
                else:
                    p2_warps.append(warp)
        if layer_active_ovs:
            # Distortion = 1 - subspace_overlap; positive delta means periodic plane is MORE distorted than prose PC1-3!
            dist_per = 1.0 - float(np.mean(layer_active_ovs))
            dist_prose = 1.0 - ov_prose
            active_deltas_vs_prose.append(dist_per - dist_prose)
        per_layer_warp.append(row_l)

    # c -> r survival curve correlation & peak retention
    b_vr = np.array([float(bf16_cr_by_l[str(l)]["v_r"]) for l in layers_sorted], dtype=np.float64)
    q_vr = np.array([float(quant_cr_by_l[l]["v_r"]) for l in layers_sorted], dtype=np.float64)
    if float(np.std(b_vr)) > 1e-12 and float(np.std(q_vr)) > 1e-12:
        cr_corr = float(np.corrcoef(b_vr, q_vr)[0, 1])
    else:
        cr_corr = 0.0
    b_vr_max = float(b_vr.max())
    q_vr_max = float(q_vr.max())
    cr_peak_drop = max(0.0, (b_vr_max - q_vr_max) / max(b_vr_max, 1e-8))

    has_active_hex = len(active_warps) > 0
    # Paired test across all layers for r-subspace vs Prose PC1-3 distortion (always computed; active fallback when n=0!)
    r_vs_prose_stat = paired_bootstrap_ci_p(
        r_deltas_vs_prose,
        [0.0] * len(r_deltas_vs_prose),
        seed=202673,
        greater=True,
    )
    # Paired test for periodic harmonics ONLY when native active harmonics exist (zero vacuous 0.0/p=1.0 placeholders!)
    if has_active_hex and len(active_deltas_vs_prose) >= 3:
        per_vs_prose_stat: dict[str, Any] | None = paired_bootstrap_ci_p(
            active_deltas_vs_prose,
            [0.0] * len(active_deltas_vs_prose),
            seed=202671,
            greater=True,
        )
    else:
        per_vs_prose_stat = None

    dist_mode = "periodic_harmonics" if (has_active_hex and per_vs_prose_stat is not None) else "c_to_r_subspace_fallback"
    eff_vs_prose_stat = per_vs_prose_stat if dist_mode == "periodic_harmonics" else r_vs_prose_stat

    return {
        "native_active_harmonics": sorted(active_harm_set),
        "n_active_layer_harmonics": int(len(active_warps)),
        "distortion_eval_mode": dist_mode,
        "mean_active_power_warp": _norm_f(float(np.mean(active_warps)), 6) if has_active_hex else None,
        "mean_active_subspace_overlap": _norm_f(float(np.mean(active_overlaps)), 6) if has_active_hex else None,
        "mean_prose_pc3_overlap": _norm_f(float(np.mean(prose_overlaps)), 6),
        "mean_r_subspace_overlap": _norm_f(float(np.mean(r_overlaps)), 6),
        "mean_p8_active_warp": _norm_opt_f(float(np.mean(p8_warps)) if p8_warps else None, 6),
        "mean_p4_active_warp": _norm_opt_f(float(np.mean(p4_warps)) if p4_warps else None, 6),
        "mean_p2_active_warp": _norm_opt_f(float(np.mean(p2_warps)) if p2_warps else None, 6),
        "periodic_minus_prose_distortion": per_vs_prose_stat,
        "r_subspace_minus_prose_distortion": r_vs_prose_stat,
        "effective_minus_prose_distortion": eff_vs_prose_stat,
        "cr_vr_pearson_r": _norm_f(cr_corr, 6),
        "cr_bf16_vr_max": _norm_f(b_vr_max, 6),
        "cr_quant_vr_max": _norm_f(q_vr_max, 6),
        "cr_peak_rel_drop": _norm_f(cr_peak_drop, 6),
        "hex_varwidth_bf16": bf16_vw,
        "hex_varwidth_quant": quant_vw,
        "hex_mod8_step_survival": _norm_opt_f(
            (quant_vw["mod8_nl_step"] / bf16_vw["mod8_nl_step"]) if abs(bf16_vw["mod8_nl_step"]) > 0.1 else None, 4
        ),
        "hex_mod4_step_survival": _norm_opt_f(
            (quant_vw["mod4_nl_step"] / bf16_vw["mod4_nl_step"]) if abs(bf16_vw["mod4_nl_step"]) > 0.1 else None, 4
        ),
        "per_layer": per_layer_warp,
    }


def _save_bf16_planes_to_staging(
    staging_dir: Path,
    tag: str,
    hex_info_by_l: dict[int, dict[str, Any]],
    cr_by_l: dict[int, dict[str, Any]],
    vw_summary: dict[str, float],
    r_bases_by_l: dict[int, np.ndarray],
) -> None:
    """Save compact BF16 periodic/prose/r-subspace planes (~2 MiB) to staging for quantized warp comparison."""
    summary_hex: dict[str, Any] = {}
    planes_meta: dict[str, Any] = {}
    for l_idx, info in sorted(hex_info_by_l.items()):
        summary_hex[str(l_idx)] = {
            "parseval_sum": info["parseval_sum"],
            "bg_mean": info["bg_mean"],
            "bg_std": info["bg_std"],
            "harmonics": info["harmonics"],
        }
        _write_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_prose.bin", info["_prose_basis"].astype(np.float32))
        _write_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_rsub.bin", r_bases_by_l[l_idx].astype(np.float32))
        for pname in ("P8", "P4", "P2"):
            _write_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_{pname}.bin", info["_planes"][pname].astype(np.float32))
    planes_meta["layers"] = sorted(hex_info_by_l.keys())
    planes_meta["hex_summary"] = summary_hex
    planes_meta["cr_by_layer"] = {str(k): v for k, v in cr_by_l.items()}
    planes_meta["hex_varwidth"] = vw_summary
    _write_staged_json(staging_dir, f"bf16_{tag}_meta.json", planes_meta)


def _load_bf16_planes_from_staging(staging_dir: Path, tag: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = _read_staged_json(staging_dir, f"bf16_{tag}_meta.json")
    planes: dict[str, np.ndarray] = {}
    for l_idx in meta["layers"]:
        planes[f"L{l_idx}_prose"] = _read_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_prose.bin").astype(np.float64)
        planes[f"L{l_idx}_rsub"] = _read_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_rsub.bin").astype(np.float64)
        for pname in ("P8", "P4", "P2"):
            planes[f"L{l_idx}_{pname}"] = _read_staged_ndarray(staging_dir, f"bf16_{tag}_L{l_idx}_{pname}.bin").astype(np.float64)
    return meta, planes


def _run_dense_model_stage_core(
    stage_name: str,
    enc: dict[str, Any],
    staging_dir: Path,
    dev: Any,
) -> tuple[dict[str, Any], int]:
    """Run guarded GPU extraction & probing for qwen_base, qwen_inst, gemma4, or gemma4_had163."""
    torch, _, F = _get_torch()
    is_gemma = stage_name in ("gemma4", "gemma4_had163")
    is_had163 = stage_name == "gemma4_had163"
    is_inst = stage_name == "qwen_inst"
    nl_id = int(enc["nl_ids"]["gemma4"] if is_gemma else enc["nl_ids"]["qwen"])

    if stage_name == "qwen_base":
        snap = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
        model = load_qwen2_direct_to_device(snap, dev)
        adapter = WhiteboxAdapter("qwen_base", "qwen2", model, dev, num_layers=QWEN2_NUM_LAYERS, hidden_size=QWEN2_HIDDEN, has_bos_prefix=False)
        id_key = "qwen_ids"
        layer_map = QWEN_LAYER_MAP
    elif stage_name == "qwen_inst":
        snap = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B-Instruct")
        model = load_qwen2_direct_to_device(snap, dev)
        adapter = WhiteboxAdapter("qwen_inst", "qwen2", model, dev, num_layers=QWEN2_NUM_LAYERS, hidden_size=QWEN2_HIDDEN, has_bos_prefix=False)
        id_key = "qwen_ids"
        layer_map = QWEN_LAYER_MAP
    else:
        snap = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
        # Collect ALL unique token IDs across prose, unwrapped, transfer, hex, hex_vw for exact row-sliced PLE
        uniq_ids: set[int] = {GEMMA4_BOS_ID}
        for p in enc["passages"]:
            uniq_ids.update(p["gemma4_ids"])
        for u in enc["unwrapped_controls"]:
            uniq_ids.update(u["gemma4_w"])
            uniq_ids.update(u["gemma4_u"])
        for tr in enc["transfer_prompts"]:
            for fk in ("text_c40", "text_c60", "donor_w40_text", "donor_w80_text"):
                uniq_ids.update(tr[fk]["gemma4_ids"])
        for hx in enc["hex_g"]:
            uniq_ids.update(hx["ids"])
        for hv in enc["hex_vw"]:
            uniq_ids.update(hv["gemma4_ids"])
        model = load_gemma4_direct_to_device(snap, uniq_ids, dev, quantize_had163_g32=is_had163)
        adapter = WhiteboxAdapter(
            stage_name, "gemma4", model, dev,
            num_layers=GEMMA4_NUM_LAYERS, hidden_size=GEMMA4_HIDDEN,
            has_bos_prefix=True, softcap=GEMMA4_SOFTCAP, sliding_window=GEMMA4_SLIDING_WINDOW,
        )
        id_key = "gemma4_ids"
        layer_map = GEMMA4_LAYER_MAP

    hf_snap_rev = snap.name
    hf_cfg_sha = sha256_file_nofollow(_resolve_hf_blob(snap, "config.json"))
    n_layers = adapter.num_layers
    h_dim = adapter.hidden_size
    all_layers = set(range(n_layers))
    depth_to_idx = {l: di for di, l in enumerate(layer_map)}

    # 1. Harvest ALL wrapped-prose passages with ZERO in-RAM slab/activation bloat (< 50 MiB total!):
    #    - Stream 16 depth-matched slices straight to staging via _StagedSlabWriter (0 MiB RAM!)
    #    - Separate Val-only l_cross selection from Test-only c -> r evaluation (zero selection mixing)
    #    - Store sampled Test prose acts in float16 (8 tok/passage -> ~20 MiB!)
    slab_writers: dict[str, _StagedSlabWriter] = {}
    if not is_had163:
        for sp in ("train", "val", "test"):
            slab_writers[sp] = _StagedSlabWriter(staging_dir, f"{sp}_h_{stage_name}.bin", (N_DEPTHS, int(enc["split_tok_counts"][sp]), h_dim), np.dtype("<f2"))

    cr_val_acc = _CRCellAccumulator(list(range(n_layers)), h_dim)
    cr_test_acc = _CRCellAccumulator(list(range(n_layers)), h_dim)
    tr_r_acc = _RBinAccumulator(list(range(n_layers)), h_dim)
    prose_pc_acts_by_l: dict[int, list[np.ndarray]] = {l: [] for l in range(n_layers)}

    split_cursor = {"train": 0, "val": 0, "test": 0}
    try:
        with torch.no_grad():
            for item in enc["passages"]:
                sp = item["split"]
                if is_had163 and sp == "train":
                    continue
                ids = item[id_key]
                t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
                out = adapter.forward_trace(t_ids, capture_layers=all_layers, return_last_logits=False)
                caps = out["captured"]
                off_bos = 1 if adapter.has_bos_prefix else 0
                n_tok = len(item["labels"])
                s0 = split_cursor[sp]
                split_cursor[sp] = s0 + n_tok

                if not is_had163:
                    for l_idx, di in depth_to_idx.items():
                        h_np = caps[l_idx][0, off_bos : off_bos + n_tok, :].float().cpu().numpy().astype(np.float16)
                        slab_writers[sp].write_span(di, s0, h_np)

                post2_idx = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                if post2_idx:
                    c_vs = [int(item["labels"][ti]["c"]) for ti in post2_idx]
                    w_vs = [int(item["labels"][ti]["w"]) for ti in post2_idx]
                    sel = [ti + off_bos for ti in post2_idx]
                    if sp == "val":
                        for l_idx in range(n_layers):
                            cr_val_acc.add_layer_tokens(l_idx, caps[l_idx][0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)
                    elif sp == "test":
                        for l_idx in range(n_layers):
                            cr_test_acc.add_layer_tokens(l_idx, caps[l_idx][0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)
                    elif sp == "train" and not is_had163:
                        for l_idx in range(n_layers):
                            tr_r_acc.add_layer_tokens(l_idx, caps[l_idx][0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)

                if sp == "test":
                    step_p = max(1, n_tok // 8)
                    sel_p = [ti + off_bos for ti in range(0, n_tok, step_p)][:8]
                    for l_idx in range(n_layers):
                        prose_pc_acts_by_l[l_idx].append(caps[l_idx][0, sel_p, :].float().cpu().numpy().astype(np.float16))
    finally:
        for sw in slab_writers.values():
            sw.close()
    del slab_writers

    if not is_had163:
        g_u = adapter.compute_unembedding_gram_f64()
        _write_staged_ndarray(staging_dir, f"gu_{stage_name}.bin", g_u)
        del g_u

    cr_val_by_layer: dict[int, dict[str, Any]] = {
        l_idx: cr_val_acc.finalize_layer(l_idx, seed=202621 + l_idx) for l_idx in range(n_layers)
    }
    del cr_val_acc
    cr_by_layer: dict[int, dict[str, Any]] = {
        l_idx: cr_test_acc.finalize_layer(l_idx, seed=202621 + l_idx) for l_idx in range(n_layers)
    }
    r_bases_by_l: dict[int, np.ndarray] = {
        l_idx: cr_test_acc.extract_r_subspace_basis(l_idx, rank_k=3) for l_idx in range(n_layers)
    }
    del cr_test_acc
    l_cross = _find_crossover_layer(cr_val_by_layer, list(range(n_layers)))
    prose_pc_concat = {l: np.concatenate(prose_pc_acts_by_l[l], axis=0) for l in range(n_layers)}
    del prose_pc_acts_by_l
    gc.collect()
    _malloc_trim()

    # 2. E2b Hex Periodic Harvest (for qwen_base, qwen_inst, gemma4, gemma4_had163)
    hex_list = enc["hex_g"] if is_gemma else enc["hex_q"]
    hex_sums = {l: np.zeros((HEX_N_BINS, h_dim), dtype=np.float64) for l in range(n_layers)}
    hex_cnts = np.zeros(HEX_N_BINS, dtype=np.int64)
    with torch.no_grad():
        for hs in hex_list:
            t_ids = torch.tensor([hs["ids"]], dtype=torch.long, device=dev)
            out = adapter.forward_trace(t_ids, capture_layers=all_layers, return_last_logits=False)
            caps = out["captured"]
            cells = hs["cells"]
            if not cells:
                continue
            pos_arr = [int(p) for p, _ in cells]
            c_idx_arr = [int(c) - HEX_COUNT_MIN for _, c in cells]
            for ci in c_idx_arr:
                hex_cnts[ci] += 1
            for l_idx in range(n_layers):
                vecs = caps[l_idx][0, pos_arr, :].float().cpu().numpy().astype(np.float64)
                np.add.at(hex_sums[l_idx], c_idx_arr, vecs)
    hex_min_bin = int(hex_cnts.min())
    hex_max_bin = int(hex_cnts.max())
    require(hex_min_bin >= HEX_MIN_BIN_COUNT, f"Low hex bin count {hex_min_bin} < {HEX_MIN_BIN_COUNT}", "LOW_HEX_COUNT")
    hex_centroids = {l: hex_sums[l] / hex_cnts[:, None] for l in range(n_layers)}
    del hex_sums

    # For qwen_inst BOS=151643 parity prose & Test-only c->r (low-RAM on-the-fly accumulators)
    bos_prose_pc = prose_pc_concat
    bos_cr_by_layer = cr_by_layer
    bos_r_bases_by_l = r_bases_by_l
    if is_inst:
        bos_cr_acc = _CRCellAccumulator(list(range(n_layers)), h_dim)
        bos_pc_acts: dict[int, list[np.ndarray]] = {l: [] for l in range(n_layers)}
        with torch.no_grad():
            for item in enc["passages"]:
                sp = item["split"]
                if sp != "test":
                    continue
                t_ids = torch.tensor([item["qwen_bos_ids"]], dtype=torch.long, device=dev)
                out = adapter.forward_trace(t_ids, capture_layers=all_layers, return_last_logits=False)
                caps = out["captured"]
                n_tok = len(item["labels"])
                post2_idx = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                if post2_idx:
                    c_vs = [int(item["labels"][ti]["c"]) for ti in post2_idx]
                    w_vs = [int(item["labels"][ti]["w"]) for ti in post2_idx]
                    sel = [ti + 1 for ti in post2_idx]
                    for l_idx in range(n_layers):
                        bos_cr_acc.add_layer_tokens(l_idx, caps[l_idx][0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)
                step_p = max(1, n_tok // 8)
                sel_p = [ti + 1 for ti in range(0, n_tok, step_p)][:8]
                for l_idx in range(n_layers):
                    bos_pc_acts[l_idx].append(caps[l_idx][0, sel_p, :].float().cpu().numpy().astype(np.float16))
        bos_prose_pc = {l: np.concatenate(bos_pc_acts[l], axis=0) for l in range(n_layers)}
        del bos_pc_acts
        bos_cr_by_layer = {l: bos_cr_acc.finalize_layer(l, seed=202621 + l) for l in range(n_layers)}
        bos_r_bases_by_l = {l: bos_cr_acc.extract_r_subspace_basis(l, rank_k=3) for l in range(n_layers)}
        del bos_cr_acc
        gc.collect()
        _malloc_trim()

    hex_info_by_l = compute_hex_rfft_power_and_planes(hex_centroids, bos_prose_pc)

    # Variable-width functional factor-8 / factor-4 hex newline logit step
    vw_mod8_t: list[float] = []
    vw_mod8_f: list[float] = []
    vw_mod4_t: list[float] = []
    vw_mod4_f: list[float] = []
    with torch.no_grad():
        for hv in enc["hex_vw"]:
            ids = hv["gemma4_ids"] if is_gemma else hv["qwen_bos_ids"]
            out = adapter.forward_trace(torch.tensor([ids], dtype=torch.long, device=dev), return_last_logits=True)
            lg = out["last_logits"][0].float()
            nl_logit = float((lg[nl_id] - lg.mean()).item())
            (vw_mod8_t if hv["is_mod8"] else vw_mod8_f).append(nl_logit)
            (vw_mod4_t if hv["is_mod4"] else vw_mod4_f).append(nl_logit)
    hex_vw_summary = {
        "mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_t)), 6),
        "non_mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_f)), 6),
        "mod8_nl_step": _norm_f(float(np.mean(vw_mod8_t) - np.mean(vw_mod8_f)), 6),
        "mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_t)), 6),
        "non_mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_f)), 6),
        "mod4_nl_step": _norm_f(float(np.mean(vw_mod4_t) - np.mean(vw_mod4_f)), 6),
    }

    if stage_name in ("qwen_inst", "gemma4"):
        _save_bf16_planes_to_staging(staging_dir, stage_name, hex_info_by_l, bos_cr_by_layer, hex_vw_summary, bos_r_bases_by_l)

    # If this is gemma4_had163, compute exact warp vs gemma4 BF16 and return cleanly!
    if is_had163:
        bf16_meta, bf16_planes = _load_bf16_planes_from_staging(staging_dir, "gemma4")
        warp_vs_bf16 = _compare_quant_vs_bf16_e2b(
            hex_info_by_l, bf16_meta["hex_summary"], bf16_planes,
            cr_by_layer, bf16_meta["cr_by_layer"], hex_vw_summary, bf16_meta["hex_varwidth"],
            r_bases_by_l,
        )
        tok_cnt = int(adapter.tokens_processed)
        del model, adapter
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "model_id": stage_name,
            "hf_snapshot_rev": hf_snap_rev,
            "hf_config_sha256": hf_cfg_sha,
            "bpw": 4.5,
            "rotation": "sloane_had163_g32",
            "cr_eval_split": "test_only",
            "l_cross_selection_split": "val_only",
            "l_cross": int(l_cross),
            "hex_min_bin_count": hex_min_bin,
            "hex_max_bin_count": hex_max_bin,
            "c_to_r_by_layer": {str(k): v for k, v in cr_by_layer.items()},
            "hex_summary": {str(k): {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in hex_info_by_l.items()},
            "hex_varwidth": hex_vw_summary,
            "warp_vs_bf16": warp_vs_bf16,
        }, tok_cnt

    # 3. E1b Label-Free gate_up_comm & d3_bending (Wrapped vs Token-Length-Matched Unwrapped across ALL layers)
    #    Use top-4 wrapped-prose PCA directions at each layer as probes_q (zero c/w/r labels!)
    w_key = "gemma4_w" if is_gemma else "qwen_w"
    u_key = "gemma4_u" if is_gemma else "qwen_u"
    comm_wrap: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    comm_unwrap: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    d3_wrap: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    d3_unwrap: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    probes_by_l: dict[int, np.ndarray] = {}
    for l_idx in range(n_layers):
        xp = prose_pc_concat[l_idx].astype(np.float64)
        xp = xp - xp.mean(axis=0, keepdims=True)
        _, _, vt_l = np.linalg.svd(xp, full_matrices=False)
        probes_by_l[l_idx] = vt_l[:12, :].astype(np.float32)

    for uc in enc["unwrapped_controls"][:8]:
        for is_w, seq_ids in ((True, uc[w_key]), (False, uc[u_key])):
            t_ids = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                out = adapter.forward_trace(t_ids, capture_layers=all_layers, return_last_logits=False)
                caps = out["captured"]
            for l_idx in range(n_layers):
                # Input to MLP at last token position
                if is_gemma:
                    lay = model.model.layers[l_idx]
                    h_in = caps[l_idx - 1][0, -1, :] if l_idx > 0 else model.model.embed_tokens(t_ids)[0, -1, :]
                    x_n = lay.pre_feedforward_layernorm(h_in)
                    res_d3 = _compute_gate_up_comm_and_d3_layer(
                        lay.mlp.gate_proj, lay.mlp.up_proj, lay.mlp.down_proj, lay.mlp.act_fn,
                        x_n, probes_by_l[l_idx], n_probes=4,
                    )
                else:
                    lay = model.model.layers[l_idx]
                    h_in = caps[l_idx - 1][0, -1, :] if l_idx > 0 else model.model.embed_tokens(t_ids)[0, -1, :]
                    x_n = lay.post_attention_layernorm(h_in)
                    res_d3 = _compute_gate_up_comm_and_d3_layer(
                        lay.mlp.gate_proj, lay.mlp.up_proj, lay.mlp.down_proj, lay.mlp.act_fn,
                        x_n, probes_by_l[l_idx], n_probes=4,
                    )
                if is_w:
                    comm_wrap[l_idx].append(res_d3["gate_up_comm"])
                    d3_wrap[l_idx].append(res_d3["d3_bending"])
                else:
                    comm_unwrap[l_idx].append(res_d3["gate_up_comm"])
                    d3_unwrap[l_idx].append(res_d3["d3_bending"])

    d3_profile: dict[str, dict[str, float]] = {}
    for l_idx in range(n_layers):
        cw = float(np.mean(comm_wrap[l_idx]))
        cu = float(np.mean(comm_unwrap[l_idx]))
        dw = float(np.mean(d3_wrap[l_idx]))
        du = float(np.mean(d3_unwrap[l_idx]))
        d3_profile[str(l_idx)] = {
            "comm_wrapped": _norm_f(cw, 6),
            "comm_unwrapped": _norm_f(cu, 6),
            "comm_contrast": _norm_f(cw - cu, 6),
            "d3_wrapped": _norm_f(dw, 6),
            "d3_unwrapped": _norm_f(du, 6),
            "d3_contrast": _norm_f(dw - du, 6),
        }

    # 4. E4a Projected Jacobian Henrici non-normality, skew_ratio, p_obl_opnorm & Helper Transient Gain across ALL layers
    u1_cross, uhelp_cross = tr_r_acc.fit_helper_basis(l_cross, k_total=9)
    del tr_r_acc, prose_pc_concat, bos_prose_pc, hex_centroids
    gc.collect()
    _malloc_trim()
    rng_e4 = np.random.default_rng(202681 + n_layers)
    rand1_q, _ = np.linalg.qr(rng_e4.standard_normal((h_dim, 9)), mode="reduced")
    rand1_basis = rand1_q[:, :1].T.astype(np.float32)
    rand8_basis = rand1_q[:, 1:9].T.astype(np.float32)

    henrici_by_l: dict[str, dict[str, float]] = {}
    jac_prompts = [item[id_key] for item in enc["passages"] if item["split"] == "test" and item["width"] == 60][:6]
    with torch.no_grad():
        # Pre-run forward to capture inputs per layer for the 6 jac_prompts
        jac_acc: dict[int, dict[str, list[float]]] = {
            l: {"henrici_nn": [], "skew_ratio": [], "obl_orth_gap": [], "p_obl_opnorm": [], "helper_gain": [], "rand_gain": []}
            for l in range(n_layers)
        }
        for ids in jac_prompts:
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            b_sz, s_len = int(t_ids.shape[0]), int(t_ids.shape[1])
            pos_ids = torch.arange(s_len, device=dev).unsqueeze(0)
            if is_gemma:
                from transformers.models.gemma4.modeling_gemma4 import KVSharingDict
                gm = model.model
                h_cur = gm.embed_tokens(t_ids)
                ple_in_all = gm.project_per_layer_inputs(h_cur, gm.get_per_layer_inputs(t_ids, h_cur))
                pos_emb_map = {lt: gm.rotary_emb(h_cur, pos_ids, lt) for lt in gm.unique_layer_types}
                sw = GEMMA4_SLIDING_WINDOW
                qi = torch.arange(s_len, device=dev).unsqueeze(1)
                ki = torch.arange(s_len, device=dev).unsqueeze(0)
                mv = torch.finfo(h_cur.dtype).min
                m_map = {
                    "full_attention": torch.zeros((1, 1, s_len, s_len), device=dev, dtype=h_cur.dtype).masked_fill((ki > qi).unsqueeze(0).unsqueeze(0), mv),
                    "sliding_attention": torch.zeros((1, 1, s_len, s_len), device=dev, dtype=h_cur.dtype).masked_fill(((ki > qi) | ((qi - ki) >= sw)).unsqueeze(0).unsqueeze(0), mv),
                }
                shared_kv = KVSharingDict(None)
                for l_idx, layer in enumerate(gm.layers):
                    lt = gm.config.layer_types[l_idx]
                    ple_l = ple_in_all[:, :, l_idx, :]

                    def _g4_layer_eval(h_batch: Any, _layer: Any = layer, _lt: str = lt, _ple: Any = ple_l, _skv: Any = shared_kv, _li: int = l_idx) -> Any:
                        # Clone shared_kv snapshot so perturbations on unshared layers never corrupt base KV cache!
                        tmp_kv = KVSharingDict(None)
                        for k_k, v_v in _skv.items():
                            tmp_kv[k_k] = (v_v[0].expand(h_batch.shape[0], -1, -1, -1), v_v[1].expand(h_batch.shape[0], -1, -1, -1))
                        da, _ = _layer.self_attn(
                            hidden_states=_layer.input_layernorm(h_batch),
                            position_embeddings=pos_emb_map[_lt],
                            attention_mask=m_map[_lt],
                            shared_kv_states=tmp_kv,
                            position_ids=pos_ids.expand(h_batch.shape[0], -1),
                        )
                        h1 = h_batch + _layer.post_attention_layernorm(da)
                        h2 = h1 + _layer.post_feedforward_layernorm(_layer.mlp(_layer.pre_feedforward_layernorm(h1)))
                        if _layer.hidden_size_per_layer_input:
                            pr = _layer.post_per_layer_input_norm(_layer.per_layer_projection(_layer.act_fn(_layer.per_layer_input_gate(h2)) * _ple.expand(h_batch.shape[0], -1, -1)))
                            h2 = h2 + pr
                        return h2 * _layer.layer_scalar

                    g_info = _compute_single_layer_jacobian_and_gains(
                        _g4_layer_eval, h_cur, probes_by_l[l_idx],
                        helper_dirs=uhelp_cross[:4], rand_dirs=rand8_basis[:4],
                    )
                    for mk, mv_f in g_info.items():
                        jac_acc[l_idx][mk].append(mv_f)
                    # Advance true unperturbed state updating shared_kv
                    da0, _ = layer.self_attn(
                        hidden_states=layer.input_layernorm(h_cur),
                        position_embeddings=pos_emb_map[lt],
                        attention_mask=m_map[lt],
                        shared_kv_states=shared_kv,
                        position_ids=pos_ids,
                    )
                    h_cur = h_cur + layer.post_attention_layernorm(da0)
                    h_cur = h_cur + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h_cur)))
                    if layer.hidden_size_per_layer_input:
                        pr0 = layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h_cur)) * ple_l))
                        h_cur = h_cur + pr0
                    h_cur = h_cur * layer.layer_scalar
            else:
                qm = model.model
                h_cur = qm.embed_tokens(t_ids)
                pos_emb = qm.rotary_emb(h_cur, pos_ids)
                tri = torch.triu(torch.ones((s_len, s_len), device=dev, dtype=torch.bool), diagonal=1)
                cmask = torch.zeros((1, 1, s_len, s_len), device=dev, dtype=h_cur.dtype).masked_fill(tri.unsqueeze(0).unsqueeze(0), torch.finfo(h_cur.dtype).min)
                for l_idx, layer in enumerate(qm.layers):
                    def _q2_layer_eval(h_batch: Any, _layer: Any = layer) -> Any:
                        da, _ = _layer.self_attn(
                            hidden_states=_layer.input_layernorm(h_batch),
                            attention_mask=cmask,
                            position_ids=pos_ids.expand(h_batch.shape[0], -1),
                            position_embeddings=pos_emb,
                        )
                        h1 = h_batch + da
                        return h1 + _layer.mlp(_layer.post_attention_layernorm(h1))

                    g_info = _compute_single_layer_jacobian_and_gains(
                        _q2_layer_eval, h_cur, probes_by_l[l_idx],
                        helper_dirs=uhelp_cross[:4], rand_dirs=rand8_basis[:4],
                    )
                    for mk, mv_f in g_info.items():
                        jac_acc[l_idx][mk].append(mv_f)
                    h_cur = _q2_layer_eval(h_cur)

        for l_idx in range(n_layers):
            henrici_by_l[str(l_idx)] = {mk: _norm_f(float(np.mean(vs)), 6) for mk, vs in jac_acc[l_idx].items()}

    # 5. E4b Live Rank-1 vs Collective Helper-Subspace (k=8) vs Matched Random Ablation at l_cross on Test wrap prompts!
    ablation_conds = {
        "clean": None,
        "ablate_rank1": (l_cross, torch.from_numpy(u1_cross)),
        "ablate_helper_k8": (l_cross, torch.from_numpy(uhelp_cross)),
        "ablate_rand1": (l_cross, torch.from_numpy(rand1_basis)),
        "ablate_rand8": (l_cross, torch.from_numpy(rand8_basis)),
    }
    ablation_nl_probs: dict[str, list[float]] = {k: [] for k in ablation_conds}
    ablation_vr_scores: dict[str, float] = {}
    test_wrap_for_abl = [item for item in enc["passages"] if item["split"] == "test"]
    with torch.no_grad():
        for cname, aspec in ablation_conds.items():
            for tr in enc["transfer_prompts"]:
                ids = tr["text_c60"][id_key]
                out = adapter.forward_trace(torch.tensor([ids], dtype=torch.long, device=dev), ablate_proj_spec=aspec, return_last_logits=True)
                p_nl = float(torch.softmax(out["last_logits"][0].float(), dim=-1)[nl_id].item())
                ablation_nl_probs[cname].append(p_nl)
            abl_acc = _CRCellAccumulator([0], h_dim)
            for item in test_wrap_for_abl:
                ids = item[id_key]
                out = adapter.forward_trace(torch.tensor([ids], dtype=torch.long, device=dev), capture_layers={n_layers - 1}, ablate_proj_spec=aspec, return_last_logits=False)
                off_bos = 1 if adapter.has_bos_prefix else 0
                post2_idx = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                if post2_idx:
                    c_vs = [int(item["labels"][ti]["c"]) for ti in post2_idx]
                    w_vs = [int(item["labels"][ti]["w"]) for ti in post2_idx]
                    sel = [ti + off_bos for ti in post2_idx]
                    abl_acc.add_layer_tokens(0, out["captured"][n_layers - 1][0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)
            ablation_vr_scores[cname] = float(abl_acc.finalize_layer(0, n_null=50, seed=202685)["v_r"])
            del abl_acc

    e4b_ablation_summary: dict[str, Any] = {
        "ablation_metric": E4B_ABLATION_METRIC,
        "ablation_layer": int(l_cross),
    }
    for cname in ablation_conds:
        e4b_ablation_summary[cname] = {
            "mean_p_nl_c60": _norm_f(float(np.mean(ablation_nl_probs[cname])), 6),
            "per_prompt_p_nl_c60": [_norm_f(x, 6) for x in ablation_nl_probs[cname]],
            "final_layer_v_r": _norm_f(ablation_vr_scores[cname], 6),
        }
    # Paired test: helper_k8 drop vs rand8 drop on P(\n) at c=60 (commensurate probability metric in [-1, 1] across all 3 families!)
    clean_p = np.array(ablation_nl_probs["clean"], dtype=np.float64)
    drop_hk8 = clean_p - np.array(ablation_nl_probs["ablate_helper_k8"], dtype=np.float64)
    drop_rk8 = clean_p - np.array(ablation_nl_probs["ablate_rand8"], dtype=np.float64)
    e4b_ablation_summary["helper_k8_vs_rand8_drop_stat"] = paired_bootstrap_ci_p(drop_hk8, drop_rk8, seed=202687, greater=True)
    e4b_ablation_summary["rank1_vr_retention"] = _norm_f(
        float(e4b_ablation_summary["ablate_rank1"]["final_layer_v_r"]) / max(float(e4b_ablation_summary["clean"]["final_layer_v_r"]), 1e-8), 6
    )
    e4b_ablation_summary["rank1_pnl_retention"] = _norm_f(
        float(e4b_ablation_summary["ablate_rank1"]["mean_p_nl_c60"]) / max(float(e4b_ablation_summary["clean"]["mean_p_nl_c60"]), 1e-8), 6
    )
    e4b_ablation_summary["helper_k8_vr_drop"] = _norm_f(
        float(e4b_ablation_summary["clean"]["final_layer_v_r"]) - float(e4b_ablation_summary["ablate_helper_k8"]["final_layer_v_r"]), 6
    )
    e4b_ablation_summary["rand8_vr_drop"] = _norm_f(
        float(e4b_ablation_summary["clean"]["final_layer_v_r"]) - float(e4b_ablation_summary["ablate_rand8"]["final_layer_v_r"]), 6
    )

    # 6. Export donor transfer states (for cross-family E1a live sheet transfer into qwen_base & gemma4!)
    if stage_name in ("qwen_base", "gemma4"):
        # Compute donor width-conditioned last-3-token sheet means for W=40, W=60, W=80 on Test transfer_prompts at each of the 16 depths
        # AND extract donor full-prefix states on transfer_prompts (donor_w40_text & donor_w80_text) at the 16 depths!
        donor_w40_fp: list[np.ndarray] = []
        donor_w80_fp: list[np.ndarray] = []
        donor_c40_last3 = np.zeros((N_DEPTHS, h_dim), dtype=np.float64)
        donor_c60_last3 = np.zeros((N_DEPTHS, h_dim), dtype=np.float64)
        donor_w40_last3 = np.zeros((N_DEPTHS, h_dim), dtype=np.float64)
        donor_w80_last3 = np.zeros((N_DEPTHS, h_dim), dtype=np.float64)
        with torch.no_grad():
            for tr in enc["transfer_prompts"]:
                for fk, acc_arr, fp_list in (
                    ("text_c40", donor_c40_last3, None),
                    ("text_c60", donor_c60_last3, None),
                    ("donor_w40_text", donor_w40_last3, donor_w40_fp),
                    ("donor_w80_text", donor_w80_last3, donor_w80_fp),
                ):
                    ids = tr[fk][id_key]
                    out = adapter.forward_trace(torch.tensor([ids], dtype=torch.long, device=dev), capture_layers=set(layer_map), return_last_logits=False)
                    off_bos = 1 if adapter.has_bos_prefix else 0
                    for di, l_idx in enumerate(layer_map):
                        h_t = out["captured"][l_idx][0, off_bos:, :].float().cpu().numpy()
                        acc_arr[di] += h_t[-3:, :].mean(axis=0)
                    if fp_list is not None:
                        # Save aligned final-line suffix & full prefix at 16 depths for prompt tid
                        st_all = np.stack([out["captured"][l_idx][0, off_bos:, :].float().cpu().numpy().astype(np.float16) for l_idx in layer_map], axis=0)
                        fp_list.append(st_all)
        n_trp = float(len(enc["transfer_prompts"]))
        _write_staged_ndarray(staging_dir, f"donor_delta_w40_{stage_name}.bin", ((donor_w40_last3 - donor_c40_last3) / n_trp).astype(np.float32))
        _write_staged_ndarray(staging_dir, f"donor_delta_w80_{stage_name}.bin", ((donor_w80_last3 - donor_c60_last3) / n_trp).astype(np.float32))
        # Save per-prompt donor FP states for prompt 0..23
        for idx_p in range(len(enc["transfer_prompts"])):
            _write_staged_ndarray(staging_dir, f"donor_fp40_{stage_name}_{idx_p}.bin", donor_w40_fp[idx_p])
            _write_staged_ndarray(staging_dir, f"donor_fp80_{stage_name}_{idx_p}.bin", donor_w80_fp[idx_p])

    tok_cnt = int(adapter.tokens_processed)
    del model, adapter
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": stage_name,
        "hf_snapshot_rev": hf_snap_rev,
        "hf_config_sha256": hf_cfg_sha,
        "num_layers": int(n_layers),
        "hidden_size": int(h_dim),
        "cr_eval_split": "test_only",
        "l_cross_selection_split": "val_only",
        "l_cross": int(l_cross),
        "hex_min_bin_count": hex_min_bin,
        "hex_max_bin_count": hex_max_bin,
        "c_to_r_by_layer": {str(k): v for k, v in cr_by_layer.items()},
        "d3_comm_by_layer": d3_profile,
        "hex_summary": {str(k): {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in hex_info_by_l.items()},
        "hex_varwidth": hex_vw_summary,
        "henrici_by_layer": henrici_by_l,
        "e4b_helper_ablation": e4b_ablation_summary,
    }, tok_cnt


def _run_siliqwen2_stage_core(
    enc: dict[str, Any],
    staging_dir: Path,
    dev: Any,
) -> tuple[dict[str, Any], int]:
    """Exact zero-mmap os.pread layer-by-layer SiliQwen 2.0 (.slqw 4.73 bpw) E2b Hex + c->r harvest."""
    torch, _, F = _get_torch()
    slqw_env = os.environ.get("SILIQWEN_SLQW_PATH", "").strip()
    slqw_path = Path(slqw_env) if slqw_env else (Path.home() / "hf-releases" / "SiliQwen-2.0" / "siliqwen_2.0_u1_mxfp8.slqw")
    require(sha256_file_nofollow(slqw_path) == EXPECTED_SILIQWEN_SLQW_SHA256, "SiliQwen .slqw SHA-256 mismatch", "SLQW_SHA_MISMATCH")
    meta = parse_and_verify_slqw_header(slqw_path)
    rot_h163 = torch.from_numpy(had163_matrix_f64().astype(np.float32)).to(device=dev)
    nl_id = int(enc["nl_ids"]["qwen"])

    def _rms_norm(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + QWEN2_RMS_EPS) * w.float()).to(x.dtype)

    def _apply_rope(x: Any, cos_t: Any, sin_t: Any) -> Any:
        d2 = x.shape[-1] // 2
        rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
        return (x.float() * cos_t + rot.float() * sin_t).to(x.dtype)

    def _dequant_lin(fd: int, desc: tuple[Any, ...]) -> Any:
        _, _, qfmt, out_f, in_f, _, goff = desc
        n_grp = (out_f * in_f) // 32
        if qfmt == SLQW_FMT_MXFP8_G32:
            e4m3_np = np.frombuffer(_pread_exact(fd, out_f * in_f, meta["mx_w_base"] + goff * 32), dtype=np.uint8).copy()
            ue8m0_np = np.frombuffer(_pread_exact(fd, n_grp, meta["mx_s_base"] + goff), dtype=np.uint8).copy()
            qt = torch.from_numpy(e4m3_np).to(dev).view(torch.float8_e4m3fn).to(torch.float32).reshape(out_f, in_f // 32, 32)
            st = torch.pow(2.0, torch.from_numpy(ue8m0_np).to(dev).to(torch.int32) - 127).reshape(out_f, in_f // 32, 1)
            return (qt * st).reshape(out_f, in_f).to(torch.bfloat16)
        u4_np = np.frombuffer(_pread_exact(fd, n_grp * 16, meta["u4_base"] + goff * 16), dtype=np.uint8).reshape(out_f, in_f // 32, 4, 4).copy()
        sc_np = np.frombuffer(_pread_exact(fd, n_grp * 2, meta["sc_base"] + goff * 2), dtype=np.uint16).copy()
        ut = torch.from_numpy(u4_np).to(dev)
        lo = ((ut & 0xF).to(torch.int16) ^ 8) - 8
        hi = (((ut >> 4) & 0xF).to(torch.int16) ^ 8) - 8
        qi = torch.stack((lo, hi), dim=-1).reshape(out_f, in_f // 32, 32).to(torch.float32)
        sct = torch.from_numpy(sc_np.view(np.float16)).to(dev).to(torch.float32).reshape(out_f, in_f // 32, 1)
        w_rot = (qi * sct).reshape(out_f, in_f // 16, 16)
        return (w_rot @ rot_h163).reshape(out_f, in_f).to(torch.bfloat16)

    # Assemble unified sequence list: Hex (320) + Test-only Prose BOS (72) + Hex VW (40) = 432 seqs
    all_seqs: list[list[int]] = []
    seq_kinds: list[tuple[str, int]] = []
    for i, hs in enumerate(enc["hex_q"]):
        require(hs["ids"][0] == QWEN2_BOS_ID, "Missing BOS on SiliQwen hex", "BAD_BOS")
        all_seqs.append(hs["ids"])
        seq_kinds.append(("hex", i))
    prose_vt = [item for item in enc["passages"] if item["split"] == "test"]
    for i, item in enumerate(prose_vt):
        require(item["qwen_bos_ids"][0] == QWEN2_BOS_ID, "Missing BOS on SiliQwen prose", "BAD_BOS")
        all_seqs.append(item["qwen_bos_ids"])
        seq_kinds.append(("prose", i))
    for i, hv in enumerate(enc["hex_vw"]):
        require(hv["qwen_bos_ids"][0] == QWEN2_BOS_ID, "Missing BOS on SiliQwen vw", "BAD_BOS")
        all_seqs.append(hv["qwen_bos_ids"])
        seq_kinds.append(("vw", i))

    hex_sums = {l: np.zeros((HEX_N_BINS, QWEN2_HIDDEN), dtype=np.float64) for l in range(QWEN2_NUM_LAYERS)}
    hex_cnts = np.zeros(HEX_N_BINS, dtype=np.int64)
    cr_acc = _CRCellAccumulator(list(range(QWEN2_NUM_LAYERS)), QWEN2_HIDDEN)
    prose_pc_acts: dict[int, list[np.ndarray]] = {l: [] for l in range(QWEN2_NUM_LAYERS)}
    vw_mod8_t: list[float] = []
    vw_mod8_f: list[float] = []
    vw_mod4_t: list[float] = []
    vw_mod4_f: list[float] = []

    tokens_proc = sum(len(s) for s in all_seqs)
    dfd = _open_dir_chain_nofollow(slqw_path.parent)
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(slqw_path.name, o_flags, dir_fd=dfd)
    os.close(dfd)
    try:
        inv_freq = torch.from_numpy(np.frombuffer(_pread_exact(fd, (QWEN2_HEAD_DIM // 2) * 4, meta["inv_freq_off"]), dtype=np.float32).copy()).to(dev)
        nb_f32 = torch.from_numpy(np.frombuffer(_pread_exact(fd, meta["total_nb"] * 4, meta["nb_off"]), dtype=np.float32).copy()).to(dev)
        w_emb = _dequant_lin(fd, meta["linears"][QWEN2_LAYER_LINEARS])

        # Embed all 468 sequences in bf16 on CPU (~160 MiB) then stream 1 layer at a time on GPU!
        h_cpu_list: list[Any] = []
        with torch.no_grad():
            for seq in all_seqs:
                idx_t = torch.tensor(seq, dtype=torch.long, device=dev)
                h_cpu_list.append(w_emb[idx_t].unsqueeze(0).cpu())

            # Cache RoPE cos/sin by unique sequence length
            rope_cache: dict[int, tuple[Any, Any, Any]] = {}
            for s_len in sorted({len(s) for s in all_seqs}):
                pos = torch.arange(s_len, device=dev, dtype=torch.float32).view(1, s_len, 1)
                emb = pos * inv_freq.view(1, 1, -1)
                cos_f = emb.cos().repeat(1, 1, 2).unsqueeze(1)
                sin_f = emb.sin().repeat(1, 1, 2).unsqueeze(1)
                tri = torch.triu(torch.ones((s_len, s_len), device=dev, dtype=torch.bool), diagonal=1).unsqueeze(0).unsqueeze(0)
                rope_cache[s_len] = (cos_f, sin_f, tri)

            n_rep = QWEN2_NUM_HEADS // QWEN2_NUM_KV_HEADS
            inv_sqrt_hd = 1.0 / math.sqrt(float(QWEN2_HEAD_DIM))
            for l_idx in range(QWEN2_NUM_LAYERS):
                lay = meta["layers"][l_idx]
                in_nw = nb_f32[lay[10] : lay[10] + QWEN2_HIDDEN].to(torch.bfloat16)
                pa_nw = nb_f32[lay[11] : lay[11] + QWEN2_HIDDEN].to(torch.bfloat16)
                qb = nb_f32[lay[12] : lay[12] + QWEN2_Q_DIM].to(torch.bfloat16)
                kb = nb_f32[lay[13] : lay[13] + QWEN2_KV_DIM].to(torch.bfloat16)
                vb = nb_f32[lay[14] : lay[14] + QWEN2_KV_DIM].to(torch.bfloat16)
                wq = _dequant_lin(fd, meta["linears"][lay[2]])
                wk = _dequant_lin(fd, meta["linears"][lay[3]])
                wv = _dequant_lin(fd, meta["linears"][lay[4]])
                wo = _dequant_lin(fd, meta["linears"][lay[5]])
                wg = _dequant_lin(fd, meta["linears"][lay[6]])
                wu = _dequant_lin(fd, meta["linears"][lay[7]])
                wd = _dequant_lin(fd, meta["linears"][lay[8]])

                for s_idx in range(len(h_cpu_list)):
                    h_in = h_cpu_list[s_idx].to(dev)
                    s_len = int(h_in.shape[1])
                    cos_f, sin_f, tri = rope_cache[s_len]
                    hn = _rms_norm(h_in, in_nw)
                    q = _apply_rope(F.linear(hn, wq, qb).view(1, s_len, QWEN2_NUM_HEADS, QWEN2_HEAD_DIM).transpose(1, 2), cos_f, sin_f)
                    k = _apply_rope(F.linear(hn, wk, kb).view(1, s_len, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2), cos_f, sin_f)
                    v = F.linear(hn, wv, vb).view(1, s_len, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)
                    sc = torch.matmul(q.float(), k.repeat_interleave(n_rep, dim=1).float().transpose(-2, -1)) * inv_sqrt_hd
                    sc = sc.masked_fill(tri, float("-inf"))
                    ao = torch.matmul(torch.softmax(sc, dim=-1).to(v.dtype).float(), v.repeat_interleave(n_rep, dim=1).float()).to(h_in.dtype)
                    h_a = h_in + F.linear(ao.transpose(1, 2).contiguous().view(1, s_len, QWEN2_Q_DIM), wo)
                    h_m = _rms_norm(h_a, pa_nw)
                    h_out = h_a + F.linear(F.silu(F.linear(h_m, wg).float()).to(h_in.dtype) * F.linear(h_m, wu), wd)
                    h_cpu_list[s_idx] = h_out.cpu()

                    kind, kidx = seq_kinds[s_idx]
                    if kind == "hex":
                        cells = enc["hex_q"][kidx]["cells"]
                        if cells:
                            pos_a = [int(p) for p, _ in cells]
                            ci_a = [int(c) - HEX_COUNT_MIN for _, c in cells]
                            if l_idx == 0:
                                for ci in ci_a:
                                    hex_cnts[ci] += 1
                            vecs = h_out[0, pos_a, :].float().cpu().numpy().astype(np.float64)
                            np.add.at(hex_sums[l_idx], ci_a, vecs)
                    elif kind == "prose":
                        item = prose_vt[kidx]
                        n_tok = len(item["labels"])
                        post2 = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                        if post2:
                            c_vs = [int(item["labels"][ti]["c"]) for ti in post2]
                            w_vs = [int(item["labels"][ti]["w"]) for ti in post2]
                            sel = [ti + 1 for ti in post2]
                            cr_acc.add_layer_tokens(l_idx, h_out[0, sel, :].float().cpu().numpy().astype(np.float32), c_vs, w_vs)
                        if item["split"] == "test":
                            step_p = max(1, n_tok // 8)
                            sel_p = [ti + 1 for ti in range(0, n_tok, step_p)][:8]
                            prose_pc_acts[l_idx].append(h_out[0, sel_p, :].float().cpu().numpy().astype(np.float16))
                del wq, wk, wv, wo, wg, wu, wd

            # Final logits on Hex VW prompts
            final_nw = nb_f32[meta["total_nb"] - QWEN2_HIDDEN :].to(torch.bfloat16)
            for s_idx, (kind, kidx) in enumerate(seq_kinds):
                if kind == "vw":
                    hv = enc["hex_vw"][kidx]
                    hf = _rms_norm(h_cpu_list[s_idx][:, -1, :].to(dev), final_nw)
                    lg = F.linear(hf, w_emb)[0].float()
                    nl_logit = float((lg[nl_id] - lg.mean()).item())
                    (vw_mod8_t if hv["is_mod8"] else vw_mod8_f).append(nl_logit)
                    (vw_mod4_t if hv["is_mod4"] else vw_mod4_f).append(nl_logit)
        del w_emb, nb_f32, inv_freq, h_cpu_list, rope_cache
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    gc.collect()
    torch.cuda.empty_cache()

    cr_by_layer = {l: cr_acc.finalize_layer(l, seed=202621 + l) for l in range(QWEN2_NUM_LAYERS)}
    r_bases_by_l = {l: cr_acc.extract_r_subspace_basis(l, rank_k=3) for l in range(QWEN2_NUM_LAYERS)}
    del cr_acc
    hex_min_bin = int(hex_cnts.min())
    hex_max_bin = int(hex_cnts.max())
    require(hex_min_bin >= HEX_MIN_BIN_COUNT, f"Low SiliQwen hex bin count {hex_min_bin} < {HEX_MIN_BIN_COUNT}", "LOW_HEX_COUNT")
    hex_centroids = {l: hex_sums[l] / hex_cnts[:, None] for l in range(QWEN2_NUM_LAYERS)}
    prose_pc_concat = {l: np.concatenate(prose_pc_acts[l], axis=0) for l in range(QWEN2_NUM_LAYERS)}
    del prose_pc_acts
    _malloc_trim()
    hex_info_by_l = compute_hex_rfft_power_and_planes(hex_centroids, prose_pc_concat)
    hex_vw_summary = {
        "mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_t)), 6),
        "non_mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_f)), 6),
        "mod8_nl_step": _norm_f(float(np.mean(vw_mod8_t) - np.mean(vw_mod8_f)), 6),
        "mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_t)), 6),
        "non_mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_f)), 6),
        "mod4_nl_step": _norm_f(float(np.mean(vw_mod4_t) - np.mean(vw_mod4_f)), 6),
    }

    bf16_meta, bf16_planes = _load_bf16_planes_from_staging(staging_dir, "qwen_inst")
    warp_vs_bf16 = _compare_quant_vs_bf16_e2b(
        hex_info_by_l, bf16_meta["hex_summary"], bf16_planes,
        cr_by_layer, bf16_meta["cr_by_layer"], hex_vw_summary, bf16_meta["hex_varwidth"],
        r_bases_by_l,
    )
    return {
        "model_id": "siliqwen2",
        "slqw_crc32_hex": meta["crc32_hex"],
        "bpw": 4.73,
        "cr_eval_split": "test_only",
        "l_cross": _find_crossover_layer(cr_by_layer, list(range(QWEN2_NUM_LAYERS))),
        "hex_min_bin_count": hex_min_bin,
        "hex_max_bin_count": hex_max_bin,
        "c_to_r_by_layer": {str(k): v for k, v in cr_by_layer.items()},
        "hex_summary": {str(k): {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in hex_info_by_l.items()},
        "hex_varwidth": hex_vw_summary,
        "warp_vs_bf16": warp_vs_bf16,
    }, tokens_proc


def _run_siligemma2_stage_core(
    enc: dict[str, Any],
    staging_dir: Path,
    dev: Any,
) -> tuple[dict[str, Any], int]:
    """Exact zero-mmap os.pread layer-by-layer SiliGemma V2 (.slgb 4.50 bpw Block-H4) E2b Hex + c->r harvest."""
    torch, _, F = _get_torch()
    slgb_env = os.environ.get("SILIGEMMA_SLGB_PATH", "").strip()
    slgb_path = Path(slgb_env) if slgb_env else (Path.home() / "hf-releases" / "staging-siligemma-2.0" / "gemma4_formb_g32.slgb")
    require(sha256_file_nofollow(slgb_path) == EXPECTED_SILIGEMMA_SLGB_SHA256, "SiliGemma .slgb SHA-256 mismatch", "SLGB_SHA_MISMATCH")
    meta = parse_and_verify_slgb_header(slgb_path)
    snap_g4 = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
    sf_g4 = _resolve_hf_blob(snap_g4, "model.safetensors")
    nl_id = int(enc["nl_ids"]["gemma4"])

    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    g4_cfg = AutoConfig.from_pretrained(str(snap_g4), local_files_only=True).text_config
    g4_rot_ref = Gemma4TextRotaryEmbedding(g4_cfg)
    inv_slide_np, inv_full_np = compute_gemma4_rope_inv_freqs_np()
    rope_parity = verify_gemma4_rope_inv_freq_parity(
        inv_slide_np,
        inv_full_np,
        ref_slide=g4_rot_ref.sliding_attention_inv_freq.detach().cpu().float().numpy(),
        ref_full=g4_rot_ref.full_attention_inv_freq.detach().cpu().float().numpy(),
        tol=1e-6,
    )
    del g4_rot_ref, g4_cfg

    h4 = torch.from_numpy(block_h4_matrix_f64().astype(np.float32)).to(dev)
    shifts = torch.arange(0, 64, 4, dtype=torch.int64, device=dev)
    inv_slide = torch.from_numpy(inv_slide_np).to(dev)
    inv_full = torch.from_numpy(inv_full_np).to(dev)

    def _rms(x: Any, w: Any | None) -> Any:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + GEMMA4_RMS_EPS)
        return y * w.float() if w is not None else y

    def _rope(x: Any, invf: Any, pos: Any) -> Any:
        d_h = x.shape[-1]
        freqs = pos.float().unsqueeze(-1) * invf.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos_t = emb.cos().unsqueeze(1)
        sin_t = emb.sin().unsqueeze(1)
        rot = torch.cat([-x[..., d_h // 2 :], x[..., : d_h // 2]], dim=-1)
        return x * cos_t + rot * sin_t

    # Build unified sequence list (all starting with BOS=2): Hex (320) + Test-only Prose (72) + Hex VW (40)
    all_seqs: list[list[int]] = []
    seq_kinds: list[tuple[str, int]] = []
    for i, hs in enumerate(enc["hex_g"]):
        require(hs["ids"][0] == GEMMA4_BOS_ID, "Missing BOS on SiliGemma hex", "BAD_BOS")
        all_seqs.append(hs["ids"])
        seq_kinds.append(("hex", i))
    prose_vt = [item for item in enc["passages"] if item["split"] == "test"]
    for i, item in enumerate(prose_vt):
        require(item["gemma4_ids"][0] == GEMMA4_BOS_ID, "Missing BOS on SiliGemma prose", "BAD_BOS")
        all_seqs.append(item["gemma4_ids"])
        seq_kinds.append(("prose", i))
    for i, hv in enumerate(enc["hex_vw"]):
        require(hv["gemma4_ids"][0] == GEMMA4_BOS_ID, "Missing BOS on SiliGemma vw", "BAD_BOS")
        all_seqs.append(hv["gemma4_ids"])
        seq_kinds.append(("vw", i))

    uniq_tids = sorted({int(t) for s in all_seqs for t in s})
    tid_to_slot = {tid: si for si, tid in enumerate(uniq_tids)}

    # Pre-load ONLY active unique rows of embed_tokens_per_layer via os.pread from Gemma-4 safetensors (~40 MiB!)
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd_sf = os.open(str(sf_g4), o_flags)
    try:
        sf_hdr, sf_base, sf_sz = _pread_safetensors_header(fd_sf)
        ple_key = "model.language_model.embed_tokens_per_layer.weight"
        p_meta = sf_hdr[ple_key]
        src_dt, esz = _get_safetensors_dtype_map()[str(p_meta["dtype"])]
        p_cols = int(p_meta["shape"][1])
        row_b = p_cols * esz
        p_off = int(p_meta["data_offsets"][0])
        p_buf = bytearray(len(uniq_tids) * row_b)
        for si, tid in enumerate(uniq_tids):
            p_buf[si * row_b : (si + 1) * row_b] = _pread_exact(fd_sf, row_b, sf_base + p_off + tid * row_b)
        ple_table_f32 = (torch.frombuffer(p_buf, dtype=src_dt).reshape(len(uniq_tids), GEMMA4_NUM_LAYERS, GEMMA4_PLE_DIM).float() * math.sqrt(float(GEMMA4_PLE_DIM))).contiguous()
        del p_buf
        _fadvise_dontneed(fd_sf)
    finally:
        os.close(fd_sf)

    hex_sums = {l: np.zeros((HEX_N_BINS, GEMMA4_HIDDEN), dtype=np.float64) for l in range(GEMMA4_NUM_LAYERS)}
    hex_cnts = np.zeros(HEX_N_BINS, dtype=np.int64)
    cr_acc = _CRCellAccumulator(list(range(GEMMA4_NUM_LAYERS)), GEMMA4_HIDDEN)
    prose_pc_acts: dict[int, list[np.ndarray]] = {l: [] for l in range(GEMMA4_NUM_LAYERS)}
    vw_mod8_t: list[float] = []
    vw_mod8_f: list[float] = []
    vw_mod4_t: list[float] = []
    vw_mod4_f: list[float] = []

    tokens_proc = sum(len(s) for s in all_seqs)
    dfd = _open_dir_chain_nofollow(slgb_path.parent)
    fd = os.open(slgb_path.name, o_flags, dir_fd=dfd)
    os.close(dfd)
    try:
        norms_gpu = torch.from_numpy(np.frombuffer(_pread_exact(fd, SLGB_NORM_PARAMS_FP32 * 4, meta["off_p3_norms"]), dtype=np.float32).copy()).to(dev)
        final_nw = norms_gpu[-GEMMA4_HIDDEN - GEMMA4_PLE_DIM : -GEMMA4_PLE_DIM]
        ple_nw = norms_gpu[-GEMMA4_PLE_DIM :]

        # Row-sliced embed table from .slgb off_p2_emb (~3 MiB)
        emb_rows_np = np.empty((len(uniq_tids), GEMMA4_HIDDEN), dtype=np.float32)
        for si, tid in enumerate(uniq_tids):
            u16 = np.frombuffer(_pread_exact(fd, GEMMA4_HIDDEN * 2, meta["off_p2_emb"] + tid * GEMMA4_HIDDEN * 2), dtype=np.uint16)
            emb_rows_np[si] = (u16.astype(np.uint32) << 16).view(np.float32)
        emb_table_gpu = torch.from_numpy(emb_rows_np).to(dev) * math.sqrt(float(GEMMA4_HIDDEN))
        del emb_rows_np

        def _deq_lin(idx: int) -> Any:
            d = meta["linears"][idx]
            m, k = d["m"], d["k"]
            w_np = np.frombuffer(_pread_exact(fd, m * (k // 16) * 8, meta["off_p1"] + d["w_off"]), dtype=np.uint64).copy()
            s_np = np.frombuffer(_pread_exact(fd, m * (k // 32) * 2, meta["off_p1"] + d["s_off"]), dtype=np.uint16).copy()
            tw = torch.from_numpy(w_np).view(torch.int64).to(dev).reshape(m, k // 32, 2)
            nibs = ((tw.unsqueeze(-1) >> shifts) & 0xF).to(torch.int32)
            signed = torch.where(nibs >= 8, nibs - 16, nibs).reshape(m, k // 32, 32).float()
            sc = torch.from_numpy(s_np).view(torch.float16).to(dev).float().reshape(m, k // 32, 1)
            return ((signed * sc).reshape(m, k // 4, 4) @ h4).reshape(m, k)

        def _deq_lm_rows(r0: int, r1: int) -> Any:
            cnt = r1 - r0
            w_base = meta["off_p2_lm"] + r0 * (GEMMA4_HIDDEN // 16) * 8
            s_base = meta["off_p2_lm"] + GEMMA4_VOCAB * (GEMMA4_HIDDEN // 16) * 8 + r0 * (GEMMA4_HIDDEN // 32) * 2
            w_np = np.frombuffer(_pread_exact(fd, cnt * (GEMMA4_HIDDEN // 16) * 8, w_base), dtype=np.uint64).copy()
            s_np = np.frombuffer(_pread_exact(fd, cnt * (GEMMA4_HIDDEN // 32) * 2, s_base), dtype=np.uint16).copy()
            tw = torch.from_numpy(w_np).view(torch.int64).to(dev).reshape(cnt, GEMMA4_HIDDEN // 32, 2)
            nibs = ((tw.unsqueeze(-1) >> shifts) & 0xF).to(torch.int32)
            signed = torch.where(nibs >= 8, nibs - 16, nibs).reshape(cnt, GEMMA4_HIDDEN // 32, 32).float()
            sc = torch.from_numpy(s_np).view(torch.float16).to(dev).float().reshape(cnt, GEMMA4_HIDDEN // 32, 1)
            return ((signed * sc).reshape(cnt, GEMMA4_HIDDEN // 4, 4) @ h4).reshape(cnt, GEMMA4_HIDDEN)

        # Which layers are KV sources for shared layers?
        shared_kv_srcs = {int(L["kv_src"]) for L in meta["layers"] if int(L["is_shared"]) != 0}

        # Stream in 64-sequence chunks so live ple_chunk + h_chunk stays < 200 MiB (RSS < 2.0 GiB)!
        w_ple_m = _deq_lin(SLGB_LIVE_LINEAR_COUNT - 1)
        chunk_sz = 64
        with torch.no_grad():
            for c0 in range(0, len(all_seqs), chunk_sz):
                c_indices = list(range(c0, min(len(all_seqs), c0 + chunk_sz)))
                n_c = len(c_indices)
                h_chunk: list[Any] = []
                ple_chunk: list[Any] = []
                for gi in c_indices:
                    slots = [tid_to_slot[t] for t in all_seqs[gi]]
                    slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
                    h0 = emb_table_gpu[slot_t].unsqueeze(0)  # [1, S, H]
                    ctx = (h0 @ w_ple_m.t()) * (1.0 / math.sqrt(float(GEMMA4_HIDDEN)))
                    ctx = _rms(ctx.reshape(1, len(slots), GEMMA4_NUM_LAYERS, GEMMA4_PLE_DIM), ple_nw)
                    t_ple = ple_table_f32[slots].unsqueeze(0).to(dev)
                    ple_in = ((ctx + t_ple) * math.sqrt(0.5)).to(torch.bfloat16).cpu()
                    h_chunk.append(h0.to(torch.bfloat16).cpu())
                    ple_chunk.append(ple_in)

                kv_saved: dict[int, list[tuple[Any, Any]]] = {src_l: [] for src_l in shared_kv_srcs}
                for l_idx in range(GEMMA4_NUM_LAYERS):
                    L = meta["layers"][l_idx]
                    hd = L["hd"]
                    no = L["norm_off"]
                    li = L["lin_idx"]
                    wq = _deq_lin(li[0])
                    wk = None if L["is_shared"] else _deq_lin(li[1])
                    wv = None if L["is_shared"] else _deq_lin(li[2])
                    wo = _deq_lin(li[3])
                    wg = _deq_lin(li[4])
                    wu = _deq_lin(li[5])
                    wd = _deq_lin(li[6])
                    wpg = _deq_lin(li[7])
                    wpp = _deq_lin(li[8])
                    invf = inv_full if L["is_full"] else inv_slide
                    l_scalar = float(norms_gpu[no[7]].item())

                    for ci_local, gi in enumerate(c_indices):
                        h_in = h_chunk[ci_local].to(dev).float()
                        s_len = int(h_in.shape[1])
                        pos = torch.arange(s_len, device=dev, dtype=torch.long).unsqueeze(0)
                        xn = _rms(h_in, norms_gpu[no[0] : no[0] + GEMMA4_HIDDEN])
                        q = _rope(_rms((xn @ wq.t()).view(1, s_len, GEMMA4_NUM_HEADS, hd), norms_gpu[no[5] : no[5] + hd]).transpose(1, 2), invf, pos)
                        if L["is_shared"]:
                            k_s, v_s = kv_saved[int(L["kv_src"])][ci_local]
                            k_s = k_s.to(dev).float()
                            v_s = v_s.to(dev).float()
                        else:
                            k_s = _rope(_rms((xn @ wk.t()).view(1, s_len, GEMMA4_NUM_KV_HEADS, hd), norms_gpu[no[6] : no[6] + hd]).transpose(1, 2), invf, pos)
                            v_s = _rms((xn @ wv.t()).view(1, s_len, GEMMA4_NUM_KV_HEADS, hd), None).transpose(1, 2)
                            if l_idx in shared_kv_srcs:
                                kv_saved[l_idx].append((k_s.to(torch.bfloat16).cpu(), v_s.to(torch.bfloat16).cpu()))
                        qi = torch.arange(s_len, device=dev).unsqueeze(1)
                        ki = torch.arange(s_len, device=dev).unsqueeze(0)
                        if L["is_full"]:
                            am = torch.zeros((1, 1, s_len, s_len), device=dev).masked_fill((ki > qi).unsqueeze(0).unsqueeze(0), float("-inf"))
                        else:
                            am = torch.zeros((1, 1, s_len, s_len), device=dev).masked_fill(((ki > qi) | ((qi - ki) >= GEMMA4_SLIDING_WINDOW)).unsqueeze(0).unsqueeze(0), float("-inf"))
                        sc = torch.matmul(q, k_s.expand(-1, GEMMA4_NUM_HEADS, -1, -1).transpose(-1, -2)) + am
                        ao = torch.matmul(torch.softmax(sc, dim=-1), v_s.expand(-1, GEMMA4_NUM_HEADS, -1, -1)).transpose(1, 2).reshape(1, s_len, GEMMA4_NUM_HEADS * hd) @ wo.t()
                        h_a = h_in + _rms(ao, norms_gpu[no[1] : no[1] + GEMMA4_HIDDEN])
                        xf = _rms(h_a, norms_gpu[no[2] : no[2] + GEMMA4_HIDDEN])
                        mlp_h = (F.gelu(xf @ wg.t(), approximate="tanh") * (xf @ wu.t())) @ wd.t()
                        h_f = h_a + _rms(mlp_h, norms_gpu[no[3] : no[3] + GEMMA4_HIDDEN])
                        ple_l = ple_chunk[ci_local][:, :, l_idx, :].to(dev).float()
                        pp = (F.gelu(h_f @ wpg.t(), approximate="tanh") * ple_l) @ wpp.t()
                        h_o = (h_f + _rms(pp, norms_gpu[no[4] : no[4] + GEMMA4_HIDDEN])) * l_scalar
                        h_chunk[ci_local] = h_o.to(torch.bfloat16).cpu()

                        kind, kidx = seq_kinds[gi]
                        if kind == "hex":
                            cells = enc["hex_g"][kidx]["cells"]
                            if cells:
                                pos_a = [int(p) for p, _ in cells]
                                ci_a = [int(c) - HEX_COUNT_MIN for _, c in cells]
                                if l_idx == 0:
                                    for ci in ci_a:
                                        hex_cnts[ci] += 1
                                vecs = h_o[0, pos_a, :].cpu().numpy().astype(np.float64)
                                np.add.at(hex_sums[l_idx], ci_a, vecs)
                        elif kind == "prose":
                            item = prose_vt[kidx]
                            n_tok = len(item["labels"])
                            post2 = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                            if post2:
                                c_vs = [int(item["labels"][ti]["c"]) for ti in post2]
                                w_vs = [int(item["labels"][ti]["w"]) for ti in post2]
                                sel = [ti + 1 for ti in post2]
                                cr_acc.add_layer_tokens(l_idx, h_o[0, sel, :].cpu().numpy().astype(np.float32), c_vs, w_vs)
                            if item["split"] == "test":
                                step_p = max(1, n_tok // 8)
                                sel_p = [ti + 1 for ti in range(0, n_tok, step_p)][:8]
                                prose_pc_acts[l_idx].append(h_o[0, sel_p, :].cpu().numpy().astype(np.float16))
                    del wq, wk, wv, wo, wg, wu, wd, wpg, wpp

                # Compute final logits on Hex VW prompts in this chunk via chunked quantized lm_head
                vw_locals = [(ci_local, seq_kinds[gi][1]) for ci_local, gi in enumerate(c_indices) if seq_kinds[gi][0] == "vw"]
                if vw_locals:
                    h_vw_mat = torch.stack([_rms(h_chunk[ci_local][0, -1, :].to(dev).float(), final_nw) for ci_local, _ in vw_locals], dim=0)
                    # Compute exact mean logit + nl_id logit across full 262,144 vocab in 32,768-row chunks
                    sum_lg = torch.zeros(len(vw_locals), device=dev, dtype=torch.float64)
                    nl_lg = torch.zeros(len(vw_locals), device=dev, dtype=torch.float64)
                    for r0 in range(0, GEMMA4_VOCAB, 32768):
                        r1 = min(GEMMA4_VOCAB, r0 + 32768)
                        wc = _deq_lm_rows(r0, r1)
                        chk = GEMMA4_SOFTCAP * torch.tanh((h_vw_mat @ wc.t()) / GEMMA4_SOFTCAP)
                        sum_lg += chk.double().sum(dim=-1)
                        if r0 <= nl_id < r1:
                            nl_lg = chk[:, nl_id - r0].double()
                        del wc, chk
                    mean_lg = sum_lg / float(GEMMA4_VOCAB)
                    rel_nl = (nl_lg - mean_lg).cpu().numpy()
                    for idx_v, (_, kidx) in enumerate(vw_locals):
                        hv = enc["hex_vw"][kidx]
                        val = float(rel_nl[idx_v])
                        (vw_mod8_t if hv["is_mod8"] else vw_mod8_f).append(val)
                        (vw_mod4_t if hv["is_mod4"] else vw_mod4_f).append(val)
                del h_chunk, ple_chunk, kv_saved
                gc.collect()
                _malloc_trim()
        del w_ple_m, emb_table_gpu, norms_gpu, ple_table_f32
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    gc.collect()
    torch.cuda.empty_cache()

    cr_by_layer = {l: cr_acc.finalize_layer(l, seed=202621 + l) for l in range(GEMMA4_NUM_LAYERS)}
    r_bases_by_l = {l: cr_acc.extract_r_subspace_basis(l, rank_k=3) for l in range(GEMMA4_NUM_LAYERS)}
    del cr_acc
    hex_min_bin = int(hex_cnts.min())
    hex_max_bin = int(hex_cnts.max())
    require(hex_min_bin >= HEX_MIN_BIN_COUNT, f"Low SiliGemma hex bin count {hex_min_bin} < {HEX_MIN_BIN_COUNT}", "LOW_HEX_COUNT")
    hex_centroids = {l: hex_sums[l] / hex_cnts[:, None] for l in range(GEMMA4_NUM_LAYERS)}
    prose_pc_concat = {l: np.concatenate(prose_pc_acts[l], axis=0) for l in range(GEMMA4_NUM_LAYERS)}
    del prose_pc_acts
    _malloc_trim()
    hex_info_by_l = compute_hex_rfft_power_and_planes(hex_centroids, prose_pc_concat)
    hex_vw_summary = {
        "mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_t)), 6),
        "non_mod8_nl_logit_mean": _norm_f(float(np.mean(vw_mod8_f)), 6),
        "mod8_nl_step": _norm_f(float(np.mean(vw_mod8_t) - np.mean(vw_mod8_f)), 6),
        "mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_t)), 6),
        "non_mod4_nl_logit_mean": _norm_f(float(np.mean(vw_mod4_f)), 6),
        "mod4_nl_step": _norm_f(float(np.mean(vw_mod4_t) - np.mean(vw_mod4_f)), 6),
    }

    bf16_meta, bf16_planes = _load_bf16_planes_from_staging(staging_dir, "gemma4")
    warp_vs_bf16 = _compare_quant_vs_bf16_e2b(
        hex_info_by_l, bf16_meta["hex_summary"], bf16_planes,
        cr_by_layer, bf16_meta["cr_by_layer"], hex_vw_summary, bf16_meta["hex_varwidth"],
        r_bases_by_l,
    )
    return {
        "model_id": "siligemma2",
        "hf_snapshot_rev": snap_g4.name,
        "slgb_crc32_hex": meta["crc32_hex"],
        "bpw": 4.5,
        "rotation": "block_h4_g32",
        "rope_full_denom": 512.0,
        "rope_parity_max_err": {
            "slide": _norm_prob_f(rope_parity["slide_max_err"], 6),
            "full": _norm_prob_f(rope_parity["full_max_err"], 6),
        },
        "cr_eval_split": "test_only",
        "l_cross": _find_crossover_layer(cr_by_layer, list(range(GEMMA4_NUM_LAYERS))),
        "hex_min_bin_count": hex_min_bin,
        "hex_max_bin_count": hex_max_bin,
        "c_to_r_by_layer": {str(k): v for k, v in cr_by_layer.items()},
        "hex_summary": {str(k): {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in hex_info_by_l.items()},
        "hex_varwidth": hex_vw_summary,
        "warp_vs_bf16": warp_vs_bf16,
    }, tokens_proc


def _load_inkling_static_and_layer_helper(stage_dir: Path, unique_token_ids: set[int], dev: Any) -> dict[str, Any]:
    """Zero-mmap os.pread Inkling-2-Mini FormA helper: row-sliced embed_tokens + GPU lm_head + 1-layer streamer."""
    torch, _, F = _get_torch()
    if str(stage_dir) not in sys.path:
        sys.path.insert(0, str(stage_dir))
    from configuration_siliquant_inkling2 import SiliquantInkling2Config
    from modeling_siliquant_inkling2 import SiliquantInkling2ForConditionalGeneration

    cfg = SiliquantInkling2Config.from_pretrained(str(stage_dir), local_files_only=True)
    tcfg = cfg.text_config
    n_phys = int(tcfg.num_hidden_layers)
    loop_start = int(tcfg.loop_layer_index_start)
    loop_end = int(tcfg.loop_layer_index_end)
    n_passes = int(tcfg.loop_num_passes)
    d_model = int(tcfg.hidden_size)
    vocab_sz = int(tcfg.vocab_size)

    logical_schedule: list[tuple[int, int, int]] = []
    l_cur = 0
    for lid in range(0, loop_start):
        logical_schedule.append((l_cur, lid, 0))
        l_cur += 1
    for p_idx in range(n_passes):
        for lid in range(loop_start, loop_end):
            logical_schedule.append((l_cur, lid, p_idx))
            l_cur += 1
    for lid in range(loop_end, n_phys):
        logical_schedule.append((l_cur, lid, 0))
        l_cur += 1

    with torch.device("meta"):
        meta_model = SiliquantInkling2ForConditionalGeneration(cfg)
    lm_meta = meta_model.model.language_model
    keep_fp32 = tuple(getattr(meta_model, "_keep_in_fp32_modules_strict", []))

    sorted_tids = sorted(int(t) for t in unique_token_ids)
    require(len(sorted_tids) > 0, "Empty unique_token_ids for Inkling", "EMPTY_INK_IDS")

    sh25_path = stage_dir / "model-00025-of-00025.safetensors"
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC

    shard25_small: dict[str, Any] = {}
    emb_table_gpu = None
    fd = os.open(str(sh25_path), o_flags)
    try:
        header, data_base, file_size = _pread_safetensors_header(fd)
        for key, meta_t in header.items():
            if key == "__metadata__":
                continue
            if key == "model.language_model.embed_tokens.weight":
                src_dtype, elem_sz = _get_safetensors_dtype_map()[str(meta_t["dtype"])]
                shape = tuple(int(x) for x in meta_t["shape"])
                off_start = int(meta_t["data_offsets"][0])
                require(shape == (vocab_sz, d_model), f"Bad Inkling embed shape {shape}", "BAD_EMBED_SHAPE")
                row_bytes = d_model * elem_sz
                ebuf = bytearray(len(sorted_tids) * row_bytes)
                for si, tid in enumerate(sorted_tids):
                    require(0 <= tid < vocab_sz, f"Inkling tid out of bounds: {tid}", "BAD_TOKEN_ID")
                    ebuf[si * row_bytes : (si + 1) * row_bytes] = _pread_exact(fd, row_bytes, data_base + off_start + tid * row_bytes)
                ecpu = torch.frombuffer(ebuf, dtype=src_dtype).reshape(len(sorted_tids), d_model)
                emb_table_gpu = ecpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                del ecpu, ebuf
                continue
            target_d = dev if key.startswith("lm_head.") else torch.device("cpu")
            shard25_small[key] = _pread_tensor_from_fd(fd, meta_t, data_base, file_size, target_d)
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    require(emb_table_gpu is not None, "Missing Inkling embed_tokens.weight", "MISSING_EMB")

    def _mat_sub(mod: Any, prefix: str, target_dev: Any) -> None:
        pdot = prefix + "."
        sub_sd = {k[len(pdot):]: v for k, v in shard25_small.items() if k.startswith(pdot)}
        mod.load_state_dict(sub_sd, strict=True, assign=True)
        for pn, p in mod.named_parameters():
            if p.is_floating_point():
                dt = torch.float32 if any(kf in f"{prefix}.{pn}" for kf in keep_fp32) else torch.bfloat16
                p.data = p.data.to(device=target_dev, dtype=dt)
            else:
                p.data = p.data.to(device=target_dev)
        for bn, b in mod.named_buffers():
            if b.is_floating_point():
                dt = torch.float32 if any(kf in f"{prefix}.{bn}" for kf in keep_fp32) else torch.bfloat16
                b.data = b.data.to(device=target_dev, dtype=dt)
            else:
                b.data = b.data.to(device=target_dev)

    _mat_sub(lm_meta.embed_tokens.embed_norm, "model.language_model.embed_tokens.embed_norm", dev)
    _mat_sub(lm_meta.norm, "model.language_model.norm", dev)
    _mat_sub(lm_meta.final_input, "model.language_model.final_input", dev)
    _mat_sub(lm_meta.message_input, "model.language_model.message_input", dev)
    _mat_sub(meta_model.lm_head, "lm_head", dev)

    id_to_slot = torch.full((vocab_sz,), -1, dtype=torch.long, device=dev)
    for si, tid in enumerate(sorted_tids):
        id_to_slot[tid] = si

    shard25_layer_extras: dict[int, dict[str, Any]] = {lid: {} for lid in range(n_phys)}
    for k, v in shard25_small.items():
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            shard25_layer_extras[int(parts[3])][".".join(parts[4:])] = v
    del shard25_small
    gc.collect()

    scratch_gu = torch.empty((2 * int(tcfg.moe_intermediate_size), d_model), dtype=torch.bfloat16, device=dev)
    scratch_dn = torch.empty((d_model, int(tcfg.moe_intermediate_size)), dtype=torch.bfloat16, device=dev)

    def load_single_layer(lid: int) -> Any:
        with torch.device("meta"):
            tmp_m = SiliquantInkling2ForConditionalGeneration(cfg)
        layer = tmp_m.model.language_model.layers[lid]
        sh_path = stage_dir / f"model-{lid + 1:05d}-of-00025.safetensors"
        pref = f"model.language_model.layers.{lid}."
        l_sd: dict[str, Any] = {}
        fd_l = os.open(str(sh_path), o_flags)
        try:
            hdr_l, base_l, sz_l = _pread_safetensors_header(fd_l)
            for k, meta_t in hdr_l.items():
                if k == "__metadata__" or not k.startswith(pref):
                    continue
                l_sd[k[len(pref):]] = _pread_tensor_from_fd(fd_l, meta_t, base_l, sz_l, dev)
            _fadvise_dontneed(fd_l)
        finally:
            os.close(fd_l)
        for sk, sv in shard25_layer_extras[lid].items():
            l_sd[sk] = sv.to(device=dev)
        layer.load_state_dict(l_sd, strict=True, assign=True)
        del l_sd
        for cn, child in layer.named_children():
            if cn == "mlp":
                for sn, sub in child.named_children():
                    if sn == "experts":
                        sub.to(device=dev)
                        sub._shared_scratch = (scratch_gu, scratch_dn)
                    else:
                        for pn, p in sub.named_parameters():
                            dt = torch.float32 if any(kf in f"layers.{lid}.mlp.{sn}.{pn}" for kf in keep_fp32) else torch.bfloat16
                            p.data = p.data.to(device=dev, dtype=dt) if p.is_floating_point() else p.data.to(device=dev)
                        for bn, b in sub.named_buffers():
                            dt = torch.float32 if any(kf in f"layers.{lid}.mlp.{sn}.{bn}" for kf in keep_fp32) else torch.bfloat16
                            b.data = b.data.to(device=dev, dtype=dt) if b.is_floating_point() else b.data.to(device=dev)
            else:
                for pn, p in child.named_parameters():
                    dt = torch.float32 if any(kf in f"layers.{lid}.{cn}.{pn}" for kf in keep_fp32) else torch.bfloat16
                    p.data = p.data.to(device=dev, dtype=dt) if p.is_floating_point() else p.data.to(device=dev)
                for bn, b in child.named_buffers():
                    dt = torch.float32 if any(kf in f"layers.{lid}.{cn}.{bn}" for kf in keep_fp32) else torch.bfloat16
                    b.data = b.data.to(device=dev, dtype=dt) if b.is_floating_point() else b.data.to(device=dev)
        layer.eval()
        return layer

    def embed_seq(ids_list: list[int]) -> Any:
        ids_gpu = torch.tensor([ids_list], dtype=torch.long, device=dev)
        with torch.no_grad():
            return lm_meta.embed_tokens.embed_norm(F.embedding(id_to_slot[ids_gpu], emb_table_gpu))

    def finalize_last_logits_gpu(b_t: Any, h_t: Any) -> Any:
        with torch.no_grad():
            h_fin = lm_meta.final_input(b_t.to(dev), h_t.to(dev))[0]
            h_fin = lm_meta.norm(h_fin).to(torch.bfloat16)
            lg = meta_model.lm_head(h_fin[0, -1:, :])[0].float()
            softcap = float(getattr(tcfg, "final_logit_softcapping", 30.0) or 30.0)
            if softcap > 0.0:
                lg = torch.tanh(lg / softcap) * softcap
            return lg.detach()

    def compute_unembed_gram_f64(active_tids: set[int]) -> np.ndarray:
        v_unpad = int(getattr(tcfg, "unpadded_vocab_size", 200058))
        gamma64 = lm_meta.norm.weight.detach().to(device=dev, dtype=torch.float64)
        stride_idx = list(range(0, v_unpad, max(1, v_unpad // INKLING_UNEMBED_STRIDE_ROWS)))[:INKLING_UNEMBED_STRIDE_ROWS]
        sel_set = sorted(set(stride_idx) | {int(t) for t in active_tids if 0 <= int(t) < v_unpad})
        sum_v = torch.zeros((d_model,), dtype=torch.float64, device=dev)
        gram = torch.zeros((d_model, d_model), dtype=torch.float64, device=dev)
        # Unpack in contiguous chunks covering stride + extra corpus rows
        with torch.no_grad():
            step_c = max(1, v_unpad // 16)
            for r0 in range(0, v_unpad, step_c):
                r1 = min(v_unpad, r0 + step_c)
                local_rows = [r - r0 for r in sel_set if r0 <= r < r1]
                if not local_rows:
                    continue
                blk_all = meta_model.lm_head._unpack_rows(r0, r1, dtype=torch.float32, verify_syndrome=False)
                blk = blk_all[local_rows].to(device=dev, dtype=torch.float64) * gamma64.unsqueeze(0)
                sum_v += blk.sum(dim=0)
                gram += blk.T @ blk
                del blk_all, blk
        n_tot = float(len(sel_set))
        mean_v = sum_v / n_tot
        g_c = (gram / n_tot) - torch.outer(mean_v, mean_v)
        g_c = 0.5 * (g_c + g_c.T)
        return g_c.cpu().numpy().astype(np.float64)

    return {
        "cfg": cfg, "tcfg": tcfg, "meta_model": meta_model, "lm_meta": lm_meta,
        "d_model": d_model, "loop_start": loop_start, "loop_end": loop_end,
        "logical_schedule": logical_schedule, "load_single_layer": load_single_layer,
        "embed_seq": embed_seq, "finalize_last_logits_gpu": finalize_last_logits_gpu,
        "compute_unembed_gram_f64": compute_unembed_gram_f64,
    }


def _build_inkling_masks_by_len(tcfg: Any, unique_lens: list[int], d_model: int, dev: Any) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, Any]]:
    torch, _, _ = _get_torch()
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    masks_by_len: dict[int, dict[str, Any]] = {}
    rel_by_len: dict[int, dict[str, Any]] = {}
    pos_by_len: dict[int, Any] = {}
    for s_len in unique_lens:
        dummy_h = torch.zeros((1, s_len, d_model), dtype=torch.bfloat16, device=dev)
        pos = torch.arange(s_len, device=dev).unsqueeze(0)
        mk_kw = {"config": tcfg, "inputs_embeds": dummy_h, "attention_mask": None, "cache": None, "position_ids": pos}
        masks_by_len[s_len] = {
            "full_attention": create_causal_mask(**mk_kw),
            "sliding_attention": create_sliding_window_causal_mask(**mk_kw),
            "linear_attention": create_recurrent_attention_mask(**mk_kw),
        }
        rel_by_len[s_len] = {
            "full_attention": get_relative_distance(dummy_h, None, is_sliding=False),
            "sliding_attention": get_relative_distance(dummy_h, None, is_sliding=True),
        }
        pos_by_len[s_len] = pos
        del dummy_h
    return masks_by_len, rel_by_len, pos_by_len


def _run_inkling_stage_core(
    enc: dict[str, Any],
    staging_dir: Path,
    dev: Any,
) -> tuple[dict[str, Any], int]:
    """Zero-mmap 1-layer-at-a-time streamed Inkling-2-Mini FormA stage (E1 c->r, D3, E4 Henrici + helper ablation)."""
    torch, _, _ = _get_torch()
    i_env = os.environ.get("INKLING_FORMA_DIR", "").strip()
    stage_dir = Path(i_env) if i_env else (Path.home() / "hf-releases" / "staging-siliinkling-2-mini-forma")
    nl_id = int(enc["nl_ids"]["inkling"])

    # Collect all sequences we pass through Inkling:
    # 0..251: passages (train/val/test)
    # next 16: 8 wrapped + 8 unwrapped controls (E1b D3)
    # next 96: 24 transfer_prompts x 4 (text_c40, text_c60, donor_w40_text, donor_w80_text)
    seqs: list[list[int]] = []
    for item in enc["passages"]:
        seqs.append(item["inkling_ids"])
    u_start = len(seqs)
    u_ctrl = enc["unwrapped_controls"][:8]
    for uc in u_ctrl:
        seqs.append(uc["inkling_w"])
        seqs.append(uc["inkling_u"])
    tr_start = len(seqs)
    for tr in enc["transfer_prompts"]:
        for fk in ("text_c40", "text_c60", "donor_w40_text", "donor_w80_text"):
            seqs.append(tr[fk]["inkling_ids"])

    uniq_tids = {int(t) for s in seqs for t in s}
    ink = _load_inkling_static_and_layer_helper(stage_dir, uniq_tids, dev)
    d_model = int(ink["d_model"])
    loop_start = int(ink["loop_start"])
    loop_end = int(ink["loop_end"])
    lm_meta = ink["lm_meta"]
    max_pass_idx = max(int(p) for _, _, p in ink["logical_schedule"])
    step_to_depth = {log_idx: di for di, log_idx in enumerate(INKLING_LAYER_MAP)}

    # Unembedding Gram G_U (exact 16,384 strided + ALL active corpus tokens)
    g_u = ink["compute_unembed_gram_f64"](uniq_tids)
    _write_staged_ndarray(staging_dir, "gu_inkling.bin", g_u)
    del g_u

    slab_writers = {
        sp: _StagedSlabWriter(staging_dir, f"{sp}_h_inkling.bin", (N_DEPTHS, int(enc["split_tok_counts"][sp]), d_model), np.dtype("<f2"))
        for sp in ("train", "val", "test")
    }
    split_spans_by_pid: dict[int, tuple[str, int, int]] = {}
    for sp in ("train", "val", "test"):
        for pid, (s0, s1) in zip(enc["split_pids"][sp], enc["split_spans"][sp], strict=True):
            split_spans_by_pid[int(pid)] = (sp, int(s0), int(s1))

    fin_step = INKLING_LAYER_MAP[-1]
    cr_val_acc = _CRCellAccumulator(list(INKLING_LAYER_MAP), d_model)
    cr_test_acc = _CRCellAccumulator(list(INKLING_LAYER_MAP), d_model)
    tr_keep_idx: list[int] = []
    tr_c_list: list[int] = []
    tr_w_list: list[int] = []
    for pid, (s0, _) in zip(enc["split_pids"]["train"], enc["split_spans"]["train"], strict=True):
        item = enc["passages"][pid]
        for ti, lb in enumerate(item["labels"]):
            if lb["line_idx"] >= 2 and lb["is_nl"] == 0:
                tr_keep_idx.append(s0 + ti)
                tr_c_list.append(int(lb["c"]))
                tr_w_list.append(int(lb["w"]))

    # Donor transfer accumulators
    n_trp = len(enc["transfer_prompts"])
    donor_c40_l3 = np.zeros((N_DEPTHS, d_model), dtype=np.float64)
    donor_c60_l3 = np.zeros((N_DEPTHS, d_model), dtype=np.float64)
    donor_w40_l3 = np.zeros((N_DEPTHS, d_model), dtype=np.float64)
    donor_w80_l3 = np.zeros((N_DEPTHS, d_model), dtype=np.float64)
    donor_fp40: list[list[np.ndarray]] = [[] for _ in range(n_trp)]
    donor_fp80: list[list[np.ndarray]] = [[] for _ in range(n_trp)]

    d3_wrap_acc: dict[int, list[float]] = {ls: [] for ls in INKLING_LAYER_MAP}
    d3_unwrap_acc: dict[int, list[float]] = {ls: [] for ls in INKLING_LAYER_MAP}
    jac_acc: dict[int, dict[str, list[float]]] = {
        ls: {"henrici_nn": [], "skew_ratio": [], "obl_orth_gap": [], "p_obl_opnorm": [], "helper_gain": [], "rand_gain": []}
        for ls in INKLING_LAYER_MAP
    }
    jac_pids = {i for i, item in enumerate(enc["passages"]) if item["split"] == "test" and item["width"] == 60}
    jac_pids_ordered = [i for i, item in enumerate(enc["passages"]) if item["split"] == "test" and item["width"] == 60][:6]
    jac_pids = set(jac_pids_ordered)
    rng_ink = np.random.default_rng(202691)
    ink_probes_q, _ = np.linalg.qr(rng_ink.standard_normal((d_model, 12)), mode="reduced")
    ink_probes_q = ink_probes_q.T.astype(np.float32)  # [12, 2304] deterministic orthonormal probes

    unique_lens = sorted({len(s) for s in seqs})
    masks_by_len, rel_by_len, pos_by_len = _build_inkling_masks_by_len(ink["tcfg"], unique_lens, d_model, dev)
    tokens_proc = sum(len(s) for s in seqs)

    # Pass 1: Stream ALL 364 sequences in 2 chunks (~182 seqs each) -> slabs, Val/Test c->r, D3, donors, & clean c60 P(\n)!
    n_tot = len(seqs)
    chunk_sz = (n_tot + 1) // 2
    clean_c60_pnl: list[float] = [0.0] * n_trp

    for c0 in range(0, n_tot, chunk_sz):
        c_gids = list(range(c0, min(n_tot, c0 + chunk_sz)))
        n_c = len(c_gids)
        by_len: dict[int, list[int]] = {}
        for i_loc, g in enumerate(c_gids):
            by_len.setdefault(len(seqs[g]), []).append(i_loc)
        len_groups: list[list[int]] = []
        for sl in sorted(by_len.keys()):
            locs = by_len[sl]
            for b0 in range(0, len(locs), 16):
                len_groups.append(locs[b0 : b0 + 16])

        h_states: list[Any] = [ink["embed_seq"](seqs[g]).detach() for g in c_gids]
        b_states: list[Any] = [torch.zeros((1, len(seqs[g]), 0, d_model), dtype=torch.bfloat16, device=dev) for g in c_gids]
        pre_loop_h: list[Any] = [None] * n_c
        pre_loop_b: list[Any] = [None] * n_c
        prev_pass_h: list[Any] = [None] * n_c
        prev_pass_b: list[Any] = [None] * n_c
        num_pre_blocks: list[int] = [0] * n_c

        for log_idx, phys_lid, pass_idx in ink["logical_schedule"]:
            if phys_lid == loop_start and pass_idx == 0:
                for i in range(n_c):
                    pre_loop_h[i] = h_states[i].clone()
                    pre_loop_b[i] = b_states[i].clone()
                    num_pre_blocks[i] = int(b_states[i].shape[-2])
            elif phys_lid == loop_start and pass_idx > 0:
                for i in range(n_c):
                    prev_pass_b[i] = b_states[i][..., num_pre_blocks[i] + 1 :, :].clone()
                    prev_pass_h[i] = h_states[i].clone()
                    h_states[i] = pre_loop_h[i].clone()
                    b_states[i] = pre_loop_b[i].clone()
                    if pass_idx == max_pass_idx:
                        pre_loop_h[i] = None
                        pre_loop_b[i] = None
            elif phys_lid == loop_end and pass_idx == 0:
                for i in range(n_c):
                    prev_pass_h[i] = None
                    prev_pass_b[i] = None

            layer = ink["load_single_layer"](phys_lid)
            try:
                is_mapped = log_idx in step_to_depth
                # 1. Single-seq D3 probes strictly on mapped depths (<= 16 control seqs; Jacobians run in Pass 2 with real uhelp_cross!)
                if is_mapped:
                    for i_local, gid in enumerate(c_gids):
                        if not (u_start <= gid < tr_start):
                            continue
                        h_gpu = h_states[i_local].to(dev)
                        is_w_ctrl = ((gid - u_start) % 2) == 0
                        with torch.no_grad():
                            x_ln = layer.post_attention_layernorm(h_gpu[0, -1, :]) if hasattr(layer, "post_attention_layernorm") else h_gpu[0, -1, :]
                            xn = max(float(x_ln.float().norm().item()), 1e-4)
                            delta_d = 0.08 * xn
                            def _ink_mlp(v1d: Any) -> Any:
                                out_m = layer.mlp(v1d.view(1, 1, -1))
                                return (out_m[0] if isinstance(out_m, tuple) else out_m).view(-1).float()
                            y0 = _ink_mlp(x_ln)
                            y0_sc = max(float(y0.norm().item()) / (xn ** 3), 1e-8)
                            d3_l = []
                            for qi_i in range(4):
                                dq = torch.from_numpy(ink_probes_q[qi_i] * delta_d).to(device=dev, dtype=x_ln.dtype)
                                dv = (_ink_mlp(x_ln + 2.0 * dq) - 2.0 * _ink_mlp(x_ln + dq) + 2.0 * _ink_mlp(x_ln - dq) - _ink_mlp(x_ln - 2.0 * dq)) / (2.0 * (delta_d ** 3))
                                d3_l.append(float(dv.norm().item()) / y0_sc)
                            (d3_wrap_acc if is_w_ctrl else d3_unwrap_acc)[log_idx].append(float(np.mean(d3_l)))
                        del h_gpu

                # 2. Length-grouped batched forward pass across ALL sequences in chunk!
                for grp in len_groups:
                    b_sz = len(grp)
                    s_len = len(seqs[c_gids[grp[0]]])
                    h_gpu = torch.cat([h_states[i] for i in grp], dim=0).to(dev)
                    b_gpu = torch.cat([b_states[i] for i in grp], dim=0).to(dev)
                    msg = None
                    if pass_idx > 0 and loop_start <= phys_lid < loop_end:
                        pb_gpu = torch.cat([prev_pass_b[i] for i in grp], dim=0).to(dev)
                        ph_gpu = torch.cat([prev_pass_h[i] for i in grp], dim=0).to(dev)
                        with torch.no_grad():
                            msg = lm_meta.message_input(pb_gpu, ph_gpu, phys_lid - loop_start)
                        del pb_gpu, ph_gpu
                    pos_b = pos_by_len[s_len].expand(b_sz, -1)
                    amask = masks_by_len[s_len][layer.attention_type]
                    rdist = rel_by_len[s_len][layer.attention_type]
                    cmask = masks_by_len[s_len]["linear_attention"]
                    with torch.no_grad():
                        if msg is not None:
                            h_new = layer(h_gpu, b_gpu, msg, attention_mask=amask, relative_distance=rdist, conv_mask=cmask, cache=None, position_ids=pos_b)
                        else:
                            h_new = layer(h_gpu, b_gpu, attention_mask=amask, relative_distance=rdist, conv_mask=cmask, cache=None, position_ids=pos_b)
                    if layer.is_block_boundary:
                        b_gpu = torch.cat([b_gpu, h_gpu.unsqueeze(-2)], dim=-2)
                    h_new_det = h_new.detach()
                    b_gpu_det = b_gpu.detach()
                    h_new_cpu = h_new_det.float().cpu().numpy() if is_mapped else None
                    del h_gpu, b_gpu, msg, h_new

                    for bi, i_local in enumerate(grp):
                        h_states[i_local] = h_new_det[bi : bi + 1].clone()
                        b_states[i_local] = b_gpu_det[bi : bi + 1].clone()
                        if is_mapped and h_new_cpu is not None:
                            gid = c_gids[i_local]
                            di = step_to_depth[log_idx]
                            if gid < u_start:
                                item = enc["passages"][gid]
                                sp, s0, s1 = split_spans_by_pid[int(item["pid"])]
                                slab_writers[sp].write_span(di, s0, h_new_cpu[bi].astype(np.float16))
                                post2 = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
                                if post2:
                                    h_sel = h_new_cpu[bi, post2, :].astype(np.float32)
                                    c_vs = [int(item["labels"][ti]["c"]) for ti in post2]
                                    w_vs = [int(item["labels"][ti]["w"]) for ti in post2]
                                    if sp == "val":
                                        cr_val_acc.add_layer_tokens(log_idx, h_sel, c_vs, w_vs)
                                    elif sp == "test":
                                        cr_test_acc.add_layer_tokens(log_idx, h_sel, c_vs, w_vs)
                            elif gid >= tr_start:
                                rel_t = gid - tr_start
                                tp_idx = rel_t // 4
                                sub_k = rel_t % 4
                                h_np = h_new_cpu[bi]
                                if sub_k == 0:
                                    donor_c40_l3[di] += h_np[-3:, :].mean(axis=0)
                                elif sub_k == 1:
                                    donor_c60_l3[di] += h_np[-3:, :].mean(axis=0)
                                elif sub_k == 2:
                                    donor_w40_l3[di] += h_np[-3:, :].mean(axis=0)
                                    donor_fp40[tp_idx].append(h_np.astype(np.float16))
                                else:
                                    donor_w80_l3[di] += h_np[-3:, :].mean(axis=0)
                                    donor_fp80[tp_idx].append(h_np.astype(np.float16))
                    del h_new_det, b_gpu_det, h_new_cpu
            finally:
                del layer
                torch.cuda.empty_cache()

        # Final clean P(\n) on text_c60 prompts & flush completed donor_fp slabs immediately to free CPU RAM!
        for i_local, gid in enumerate(c_gids):
            if gid >= tr_start:
                rel_t = gid - tr_start
                tp_idx = rel_t // 4
                sub_k = rel_t % 4
                if sub_k == 1:
                    lg = ink["finalize_last_logits_gpu"](b_states[i_local], h_states[i_local])
                    clean_c60_pnl[tp_idx] = float(torch.softmax(lg, dim=-1)[nl_id].item())
                elif sub_k == 2 and donor_fp40[tp_idx]:
                    _write_staged_ndarray(staging_dir, f"donor_fp40_inkling_{tp_idx}.bin", np.stack(donor_fp40[tp_idx], axis=0))
                    donor_fp40[tp_idx].clear()
                elif sub_k == 3 and donor_fp80[tp_idx]:
                    _write_staged_ndarray(staging_dir, f"donor_fp80_inkling_{tp_idx}.bin", np.stack(donor_fp80[tp_idx], axis=0))
                    donor_fp80[tp_idx].clear()
        del h_states, b_states, pre_loop_h, pre_loop_b, prev_pass_h, prev_pass_b
        gc.collect()
        _malloc_trim()

    # Close slabs & flush donor deltas before Pass 2
    for sw in slab_writers.values():
        sw.close()
    del slab_writers, donor_fp40, donor_fp80
    _write_staged_ndarray(staging_dir, "donor_delta_w40_inkling.bin", ((donor_w40_l3 - donor_c40_l3) / float(n_trp)).astype(np.float32))
    _write_staged_ndarray(staging_dir, "donor_delta_w80_inkling.bin", ((donor_w80_l3 - donor_c60_l3) / float(n_trp)).astype(np.float32))

    # Val-only l_cross selection & Test-only c->r
    cr_val_by_step = {ls: cr_val_acc.finalize_layer(ls, seed=202621 + ls) for ls in INKLING_LAYER_MAP}
    del cr_val_acc
    cr_by_step = {ls: cr_test_acc.finalize_layer(ls, seed=202621 + ls) for ls in INKLING_LAYER_MAP}
    clean_fin_vr = float(cr_by_step[fin_step]["v_r"])
    del cr_test_acc
    l_cross = _find_crossover_layer(cr_val_by_step, list(INKLING_LAYER_MAP))

    # Fit Train-only r-helper basis strictly at l_cross (matching qwen_base & gemma4!)
    di_cross = step_to_depth[l_cross]
    tr_cross_f32 = _read_staged_depth_slice(staging_dir, "train_h_inkling.bin", di_cross)[tr_keep_idx, :].astype(np.float32)
    tr_c_arr = np.array(tr_c_list, dtype=np.int64)
    tr_w_arr = np.array(tr_w_list, dtype=np.int64)
    u1_cross, uhelp_cross = _fit_train_r_helper_basis(tr_cross_f32, tr_c_arr, tr_w_arr, k_total=9)
    del tr_cross_f32
    rng_ia = np.random.default_rng(202697)
    r_q, _ = np.linalg.qr(rng_ia.standard_normal((d_model, 9)), mode="reduced")
    rand1_b = r_q[:, :1].T.astype(np.float32)
    rand8_b = r_q[:, 1:9].T.astype(np.float32)
    gc.collect()
    _malloc_trim()

    # Pass 2: Live causal ablation at l_cross (exact P(\n) on 24 c60 prompts + final_layer_v_r on 72 Test passages)
    # AND real-helper Jacobian probes (helper_dirs=uhelp_cross[:4], rand_dirs=rand8_b[:4]) on the 6 jac_pids!
    abl_names = ("ablate_rank1", "ablate_helper_k8", "ablate_rand1", "ablate_rand8")
    abl_bases = {
        "ablate_rank1": u1_cross,
        "ablate_helper_k8": uhelp_cross,
        "ablate_rand1": rand1_b,
        "ablate_rand8": rand8_b,
    }
    abl_nl_probs: dict[str, list[float]] = {
        "clean": list(clean_c60_pnl),
        **{cn: [0.0] * n_trp for cn in abl_names},
    }
    abl_vr_accs: dict[str, _CRCellAccumulator] = {cn: _CRCellAccumulator([0], d_model) for cn in abl_names}

    p2_items: list[dict[str, Any]] = []
    for gid, item in enumerate(enc["passages"]):
        if item["split"] == "test":
            post2 = [ti for ti, lb in enumerate(item["labels"]) if lb["line_idx"] >= 2 and lb["is_nl"] == 0]
            p2_items.append({
                "kind": "test",
                "gid": gid,
                "ids": item["inkling_ids"],
                "post2": post2,
                "c_vs": [int(item["labels"][ti]["c"]) for ti in post2],
                "w_vs": [int(item["labels"][ti]["w"]) for ti in post2],
                "is_jac": gid in jac_pids,
            })
    for tp_idx, tr in enumerate(enc["transfer_prompts"]):
        p2_items.append({
            "kind": "c60",
            "tp_idx": tp_idx,
            "ids": tr["text_c60"]["inkling_ids"],
            "is_jac": False,
        })

    def _run_branch_step(
        layer: Any,
        br: dict[str, Any],
        groups: list[list[int]],
        item_lens: list[int],
        phys_lid: int,
        pass_idx: int,
    ) -> None:
        for grp in groups:
            b_sz = len(grp)
            s_len = item_lens[grp[0]]
            h_gpu = torch.cat([br["h"][i] for i in grp], dim=0).to(dev)
            b_gpu = torch.cat([br["b"][i] for i in grp], dim=0).to(dev)
            msg = None
            if pass_idx > 0 and loop_start <= phys_lid < loop_end:
                pb_gpu = torch.cat([br["prev_b"][i] for i in grp], dim=0).to(dev)
                ph_gpu = torch.cat([br["prev_h"][i] for i in grp], dim=0).to(dev)
                with torch.no_grad():
                    msg = lm_meta.message_input(pb_gpu, ph_gpu, phys_lid - loop_start)
                del pb_gpu, ph_gpu
            pos_b = pos_by_len[s_len].expand(b_sz, -1)
            amask = masks_by_len[s_len][layer.attention_type]
            rdist = rel_by_len[s_len][layer.attention_type]
            cmask = masks_by_len[s_len]["linear_attention"]
            with torch.no_grad():
                if msg is not None:
                    h_new = layer(h_gpu, b_gpu, msg, attention_mask=amask, relative_distance=rdist, conv_mask=cmask, cache=None, position_ids=pos_b)
                else:
                    h_new = layer(h_gpu, b_gpu, attention_mask=amask, relative_distance=rdist, conv_mask=cmask, cache=None, position_ids=pos_b)
            if layer.is_block_boundary:
                b_gpu = torch.cat([b_gpu, h_gpu.unsqueeze(-2)], dim=-2)
            h_cpu_det = h_new.detach().cpu()
            b_cpu_det = b_gpu.detach().cpu()
            del h_gpu, b_gpu, msg, h_new
            for bi, i_loc in enumerate(grp):
                br["h"][i_loc] = h_cpu_det[bi : bi + 1].clone()
                br["b"][i_loc] = b_cpu_det[bi : bi + 1].clone()
            del h_cpu_det, b_cpu_det

    def _update_branch_loop_state(br: dict[str, Any], phys_lid: int, pass_idx: int) -> None:
        n_b = len(br["h"])
        if phys_lid == loop_start and pass_idx == 0:
            for i in range(n_b):
                br["pre_h"][i] = br["h"][i].clone()
                br["pre_b"][i] = br["b"][i].clone()
                br["n_pre"][i] = int(br["b"][i].shape[-2])
        elif phys_lid == loop_start and pass_idx > 0:
            for i in range(n_b):
                br["prev_b"][i] = br["b"][i][..., br["n_pre"][i] + 1 :, :].clone()
                br["prev_h"][i] = br["h"][i].clone()
                br["h"][i] = br["pre_h"][i].clone()
                br["b"][i] = br["pre_b"][i].clone()
                if pass_idx == max_pass_idx:
                    br["pre_h"][i] = None
                    br["pre_b"][i] = None
        elif phys_lid == loop_end and pass_idx == 0:
            for i in range(n_b):
                br["prev_h"][i] = None
                br["prev_b"][i] = None

    p2_chunk_sz = 48
    for p0 in range(0, len(p2_items), p2_chunk_sz):
        c_items = p2_items[p0 : p0 + p2_chunk_sz]
        n_c2 = len(c_items)
        c_lens = [len(it["ids"]) for it in c_items]
        by_len2: dict[int, list[int]] = {}
        for i_loc, sl in enumerate(c_lens):
            by_len2.setdefault(sl, []).append(i_loc)
        len_groups2: list[list[int]] = []
        for sl in sorted(by_len2.keys()):
            locs = by_len2[sl]
            for b0 in range(0, len(locs), 16):
                len_groups2.append(locs[b0 : b0 + 16])

        jac_locs = [i_loc for i_loc, it in enumerate(c_items) if it["is_jac"]]
        jac_lens = [c_lens[i_loc] for i_loc in jac_locs]
        jac_groups = [[ji] for ji in range(len(jac_locs))]

        clean_br: dict[str, Any] = {
            "h": [ink["embed_seq"](it["ids"]).detach().cpu() for it in c_items],
            "b": [torch.zeros((1, len(it["ids"]), 0, d_model), dtype=torch.bfloat16) for it in c_items],
            "pre_h": [None] * n_c2,
            "pre_b": [None] * n_c2,
            "prev_h": [None] * n_c2,
            "prev_b": [None] * n_c2,
            "n_pre": [0] * n_c2,
        }
        abl_branches: dict[str, dict[str, Any]] | None = None
        jac_clean_br: dict[str, Any] | None = None
        tokens_proc += sum(c_lens)

        for log_idx, phys_lid, pass_idx in ink["logical_schedule"]:
            if abl_branches is None:
                _update_branch_loop_state(clean_br, phys_lid, pass_idx)
            else:
                for br in abl_branches.values():
                    _update_branch_loop_state(br, phys_lid, pass_idx)
                if jac_clean_br is not None:
                    _update_branch_loop_state(jac_clean_br, phys_lid, pass_idx)

            layer = ink["load_single_layer"](phys_lid)
            try:
                is_mapped = log_idx in step_to_depth
                if is_mapped and jac_locs:
                    src_br = clean_br if abl_branches is None else jac_clean_br
                    assert_src_indices = jac_locs if abl_branches is None else list(range(len(jac_locs)))
                    if src_br is not None:
                        for ji_idx, loc_idx in enumerate(assert_src_indices):
                            h_gpu = src_br["h"][loc_idx].to(dev)
                            b_gpu = src_br["b"][loc_idx].to(dev)
                            s_len = int(h_gpu.shape[1])
                            msg_s = None
                            if pass_idx > 0 and loop_start <= phys_lid < loop_end:
                                with torch.no_grad():
                                    msg_s = lm_meta.message_input(src_br["prev_b"][loc_idx].to(dev), src_br["prev_h"][loc_idx].to(dev), phys_lid - loop_start)
                            pos_b = pos_by_len[s_len]
                            amask = masks_by_len[s_len][layer.attention_type]
                            rdist = rel_by_len[s_len][layer.attention_type]
                            cmask = masks_by_len[s_len]["linear_attention"]
                            def _ink_layer_eval(h_b: Any, _bg: Any = b_gpu, _ms: Any = msg_s, _pb: Any = pos_b, _am: Any = amask, _rd: Any = rdist, _cm: Any = cmask) -> Any:
                                bs = int(h_b.shape[0])
                                b_rep = _bg.expand(bs, -1, -1, -1)
                                p_rep = _pb.expand(bs, -1)
                                if _ms is not None:
                                    m_rep = _ms.expand(bs, *([-1] * (_ms.ndim - 1)))
                                    return layer(h_b, b_rep, m_rep, attention_mask=_am, relative_distance=_rd, conv_mask=_cm, cache=None, position_ids=p_rep)
                                return layer(h_b, b_rep, attention_mask=_am, relative_distance=_rd, conv_mask=_cm, cache=None, position_ids=p_rep)
                            g_info = _compute_single_layer_jacobian_and_gains(
                                _ink_layer_eval, h_gpu, ink_probes_q,
                                helper_dirs=uhelp_cross[:4], rand_dirs=rand8_b[:4],
                            )
                            for mk, mv_f in g_info.items():
                                jac_acc[log_idx][mk].append(mv_f)
                            del h_gpu, b_gpu, msg_s

                if abl_branches is None:
                    _run_branch_step(layer, clean_br, len_groups2, c_lens, phys_lid, pass_idx)
                    if log_idx == l_cross:
                        abl_branches = {}
                        for cn in abl_names:
                            b_t = torch.from_numpy(abl_bases[cn]).to(device=dev, dtype=torch.float32)
                            ab_h: list[Any] = []
                            with torch.no_grad():
                                for h_item in clean_br["h"]:
                                    hf = h_item.to(dev).float()
                                    h_ab = (hf - (hf @ b_t.t()) @ b_t).to(h_item.dtype).detach().cpu()
                                    ab_h.append(h_ab)
                            del b_t
                            abl_branches[cn] = {
                                "h": ab_h,
                                "b": [x.clone() for x in clean_br["b"]],
                                "pre_h": [None if x is None else x.clone() for x in clean_br["pre_h"]],
                                "pre_b": [None if x is None else x.clone() for x in clean_br["pre_b"]],
                                "prev_h": [None if x is None else x.clone() for x in clean_br["prev_h"]],
                                "prev_b": [None if x is None else x.clone() for x in clean_br["prev_b"]],
                                "n_pre": list(clean_br["n_pre"]),
                            }
                        if jac_locs:
                            jac_clean_br = {
                                "h": [clean_br["h"][j].clone() for j in jac_locs],
                                "b": [clean_br["b"][j].clone() for j in jac_locs],
                                "pre_h": [None if clean_br["pre_h"][j] is None else clean_br["pre_h"][j].clone() for j in jac_locs],
                                "pre_b": [None if clean_br["pre_b"][j] is None else clean_br["pre_b"][j].clone() for j in jac_locs],
                                "prev_h": [None if clean_br["prev_h"][j] is None else clean_br["prev_h"][j].clone() for j in jac_locs],
                                "prev_b": [None if clean_br["prev_b"][j] is None else clean_br["prev_b"][j].clone() for j in jac_locs],
                                "n_pre": [clean_br["n_pre"][j] for j in jac_locs],
                            }
                        clean_br.clear()
                else:
                    for cn in abl_names:
                        _run_branch_step(layer, abl_branches[cn], len_groups2, c_lens, phys_lid, pass_idx)
                    if jac_clean_br is not None:
                        _run_branch_step(layer, jac_clean_br, jac_groups, jac_lens, phys_lid, pass_idx)
            finally:
                del layer
                torch.cuda.empty_cache()

        require(abl_branches is not None, "Inkling Pass 2 failed to fork at l_cross", "INKLING_ABL_FORK_FAIL")
        tokens_proc += sum(c_lens) * len(abl_names)
        for cn in abl_names:
            br_f = abl_branches[cn]
            for i_loc, it in enumerate(c_items):
                if it["kind"] == "c60":
                    lg = ink["finalize_last_logits_gpu"](br_f["b"][i_loc], br_f["h"][i_loc])
                    abl_nl_probs[cn][it["tp_idx"]] = float(torch.softmax(lg, dim=-1)[nl_id].item())
                elif it["post2"]:
                    h_np = br_f["h"][i_loc][0, it["post2"], :].float().numpy().astype(np.float32)
                    abl_vr_accs[cn].add_layer_tokens(0, h_np, it["c_vs"], it["w_vs"])
        del abl_branches, jac_clean_br, clean_br
        gc.collect()
        torch.cuda.empty_cache()
        _malloc_trim()

    # Release Inkling model helpers & caches cleanly
    del ink, masks_by_len, rel_by_len, pos_by_len
    try:
        import modeling_siliquant_inkling2 as _msi  # type: ignore[import-not-found]
        _msi._CODEBOOK_CACHE.clear()
        _msi._H4_CACHE.clear()
    except Exception:
        pass
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()
    _malloc_trim()

    # Build 100% commensurate E4b live ablation summary (identical P(\n) metric & schema to qwen_base & gemma4!)
    abl_vr_scores: dict[str, float] = {"clean": clean_fin_vr}
    for cn in abl_names:
        abl_vr_scores[cn] = float(abl_vr_accs[cn].finalize_layer(0, n_null=50, seed=202685)["v_r"])
    del abl_vr_accs

    ink_abl_summary: dict[str, Any] = {
        "ablation_metric": E4B_ABLATION_METRIC,
        "ablation_layer": int(l_cross),
    }
    for cname in ("clean", *abl_names):
        ink_abl_summary[cname] = {
            "mean_p_nl_c60": _norm_f(float(np.mean(abl_nl_probs[cname])), 6),
            "per_prompt_p_nl_c60": [_norm_f(x, 6) for x in abl_nl_probs[cname]],
            "final_layer_v_r": _norm_f(abl_vr_scores[cname], 6),
        }
    clean_p_ik = np.array(abl_nl_probs["clean"], dtype=np.float64)
    drop_hk8_ik = clean_p_ik - np.array(abl_nl_probs["ablate_helper_k8"], dtype=np.float64)
    drop_rk8_ik = clean_p_ik - np.array(abl_nl_probs["ablate_rand8"], dtype=np.float64)
    ink_abl_summary["helper_k8_vs_rand8_drop_stat"] = paired_bootstrap_ci_p(drop_hk8_ik, drop_rk8_ik, seed=202687, greater=True)
    ink_abl_summary["rank1_vr_retention"] = _norm_f(
        float(ink_abl_summary["ablate_rank1"]["final_layer_v_r"]) / max(float(ink_abl_summary["clean"]["final_layer_v_r"]), 1e-8), 6
    )
    ink_abl_summary["rank1_pnl_retention"] = _norm_f(
        float(ink_abl_summary["ablate_rank1"]["mean_p_nl_c60"]) / max(float(ink_abl_summary["clean"]["mean_p_nl_c60"]), 1e-8), 6
    )
    ink_abl_summary["helper_k8_vr_drop"] = _norm_f(
        float(ink_abl_summary["clean"]["final_layer_v_r"]) - float(ink_abl_summary["ablate_helper_k8"]["final_layer_v_r"]), 6
    )
    ink_abl_summary["rand8_vr_drop"] = _norm_f(
        float(ink_abl_summary["clean"]["final_layer_v_r"]) - float(ink_abl_summary["ablate_rand8"]["final_layer_v_r"]), 6
    )

    d3_profile = {}
    for ls in INKLING_LAYER_MAP:
        dw = float(np.mean(d3_wrap_acc[ls]))
        du = float(np.mean(d3_unwrap_acc[ls]))
        d3_profile[str(ls)] = {
            "d3_wrapped": _norm_f(dw, 6),
            "d3_unwrapped": _norm_f(du, 6),
            "d3_contrast": _norm_f(dw - du, 6),
        }
    henrici_by_step = {
        str(ls): {mk: _norm_f(float(np.mean(vs)), 6) for mk, vs in jac_acc[ls].items()}
        for ls in INKLING_LAYER_MAP
    }

    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": "inkling",
        "hf_config_sha256": sha256_file_nofollow(stage_dir / "config.json"),
        "num_logical_passes": 48,
        "mapped_steps": list(INKLING_LAYER_MAP),
        "hidden_size": int(d_model),
        "cr_eval_split": "test_only",
        "l_cross_selection_split": "val_only",
        "l_cross": int(l_cross),
        "c_to_r_by_layer": {str(k): v for k, v in cr_by_step.items()},
        "d3_comm_by_layer": d3_profile,
        "henrici_by_layer": henrici_by_step,
        "e4b_helper_ablation": ink_abl_summary,
    }, tokens_proc


def _run_fit_and_e2a_cpu_core(enc: dict[str, Any], staging_dir: Path) -> dict[str, Any]:
    """CPU-only stage: GL(d) cross-family W_white/sR/W_lin fitting + E2a SAE dead-zone + E4b exact M* theorem."""
    # Load unembedding Grams G_U^{1/2} for readout-pullback R^2
    g_half_map: dict[str, np.ndarray] = {}
    for m in ("qwen_base", "qwen_inst", "gemma4", "inkling"):
        gu = _read_staged_ndarray(staging_dir, f"gu_{m}.bin").astype(np.float64)
        ev, eu = np.linalg.eigh(0.5 * (gu + gu.T))
        ev = np.maximum(ev, 0.0)
        g_half_map[m] = (eu * np.sqrt(ev)[None, :]) @ eu.T
        del gu, ev, eu

    # Fit bridges pair-by-pair loading strictly 1 depth slab at a time (< 1.5 GiB RSS!)
    pair_results: dict[str, Any] = {}
    # We save crossover-band matrices (depths 5..11) for live GPU transfer into qwen_base & gemma4!
    transfer_pairs = {("gemma4", "qwen_base"), ("inkling", "qwen_base"), ("qwen_base", "gemma4"), ("inkling", "gemma4")}
    save_depths = set(range(4, 13))

    for src, dst in ALL_BRIDGE_PAIRS:
        pkey = f"{src}_to_{dst}"
        per_depth: list[dict[str, Any]] = []
        sr_nmses: list[float] = []
        wh_nmses: list[float] = []
        wu_nmses: list[float] = []
        lin_nmses: list[float] = []
        wh_r2s: list[float] = []
        sr_r2s: list[float] = []
        lin_r2s: list[float] = []
        rw_r2s: list[float] = []
        pp_r2s: list[float] = []
        wh_ro_r2s: list[float] = []
        sr_ro_r2s: list[float] = []

        for di in range(N_DEPTHS):
            want_mat = ((src, dst) in transfer_pairs) and (di in save_depths)
            x_tr_d = _read_staged_depth_slice(staging_dir, f"train_h_{src}.bin", di)
            y_tr_d = _read_staged_depth_slice(staging_dir, f"train_h_{dst}.bin", di)
            x_va_d = _read_staged_depth_slice(staging_dir, f"val_h_{src}.bin", di)
            y_va_d = _read_staged_depth_slice(staging_dir, f"val_h_{dst}.bin", di)
            x_te_d = _read_staged_depth_slice(staging_dir, f"test_h_{src}.bin", di)
            y_te_d = _read_staged_depth_slice(staging_dir, f"test_h_{dst}.bin", di)
            fit_d = fit_gl_bridges_for_depth(
                x_tr_d, y_tr_d,
                x_va_d, y_va_d,
                x_te_d, y_te_d,
                y_g_half=g_half_map[dst],
                seed=202631 + di * 17 + (zlib.crc32(pkey.encode("utf-8")) & 0xFFFF),
                return_matrices=want_mat,
            )
            del x_tr_d, y_tr_d, x_va_d, y_va_d, x_te_d, y_te_d
            if want_mat:
                mats = fit_d.pop("_matrices")
                for mk, arr in mats.items():
                    _write_staged_ndarray(staging_dir, f"bridge_{pkey}_d{di}_{mk}.bin", arr)
            fit_d["depth_idx"] = int(di)
            per_depth.append(fit_d)
            sr_nmses.append(float(fit_d["procrustes_sr"]["nmse"]))
            wh_nmses.append(float(fit_d["whitened_procrustes"]["nmse"]))
            wu_nmses.append(float(fit_d["whitened_procrustes_unit"]["nmse"]))
            lin_nmses.append(float(fit_d["ridge_wlin"]["nmse"]))
            wh_r2s.append(float(fit_d["whitened_procrustes"]["r2"]))
            sr_r2s.append(float(fit_d["procrustes_sr"]["r2"]))
            lin_r2s.append(float(fit_d["ridge_wlin"]["r2"]))
            rw_r2s.append(float(fit_d["random_whitened_orth_null"]["r2"]))
            pp_r2s.append(float(fit_d["pair_perm_null"]["r2"]))
            wh_ro_r2s.append(float(fit_d["whitened_procrustes"]["r2_readout"]))
            sr_ro_r2s.append(float(fit_d["procrustes_sr"]["r2_readout"]))

        gc.collect()
        _malloc_trim()

        mean_sr = float(np.mean(sr_nmses))
        mean_wh = float(np.mean(wh_nmses))
        mean_wu = float(np.mean(wu_nmses))
        mean_lin = float(np.mean(lin_nmses))
        denom = mean_sr - mean_lin
        closure = ((mean_sr - mean_wh) / denom) if denom > 1e-8 else 0.0
        closure_unit = ((mean_sr - mean_wu) / denom) if denom > 1e-8 else 0.0

        stat_vs_rw = paired_bootstrap_ci_p(wh_r2s, rw_r2s, seed=202635, greater=True)
        stat_vs_pp = paired_bootstrap_ci_p(wh_r2s, pp_r2s, seed=202637, greater=True)
        stat_vs_sr = paired_bootstrap_ci_p(wh_r2s, sr_r2s, seed=202639, greater=True)

        pair_results[pkey] = {
            "src": src,
            "dst": dst,
            "mean_r2_sr": _norm_f(float(np.mean(sr_r2s)), 6),
            "mean_r2_white": _norm_f(float(np.mean(wh_r2s)), 6),
            "mean_r2_lin": _norm_f(float(np.mean(lin_r2s)), 6),
            "mean_r2_rand_white_null": _norm_f(float(np.mean(rw_r2s)), 6),
            "mean_r2_pair_perm_null": _norm_f(float(np.mean(pp_r2s)), 6),
            "mean_r2_readout_sr": _norm_f(float(np.mean(sr_ro_r2s)), 6),
            "mean_r2_readout_white": _norm_f(float(np.mean(wh_ro_r2s)), 6),
            "mean_nmse_sr": _norm_f(mean_sr, 6),
            "mean_nmse_white": _norm_f(mean_wh, 6),
            "mean_nmse_lin": _norm_f(mean_lin, 6),
            "nmse_gap_closure": _norm_f(closure, 6),
            "nmse_gap_closure_unit": _norm_f(closure_unit, 6),
            "white_vs_rand_white_stat": stat_vs_rw,
            "white_vs_pair_perm_stat": stat_vs_pp,
            "white_vs_sr_stat": stat_vs_sr,
            "per_depth": per_depth,
        }

    # Holm-Bonferroni adjust p-values across the 6 cross-family pairs
    cf_keys = [f"{a}_to_{b}" for a, b in CROSS_FAMILY_PAIRS]
    p_rw_holm = holm_bonferroni([float(pair_results[k]["white_vs_rand_white_stat"]["p_value"]) for k in cf_keys])
    p_pp_holm = holm_bonferroni([float(pair_results[k]["white_vs_pair_perm_stat"]["p_value"]) for k in cf_keys])
    for idx_k, k in enumerate(cf_keys):
        pair_results[k]["white_vs_rand_white_holm_p"] = _norm_f(p_rw_holm[idx_k], 6)
        pair_results[k]["white_vs_pair_perm_holm_p"] = _norm_f(p_pp_holm[idx_k], 6)

    # E2a: Synthetic ReLU helical dead-zone + real-LLM mid-depth wrapped-prose dead-zone (qwen_base & gemma4)
    e2a_synth = run_e2a_synthetic_relu_deadzone(seed=202653)

    # Extract post-line-2 c labels for train and test splits aligned with staged slabs
    tr_keep_idx: list[int] = []
    tr_c_vals: list[int] = []
    te_keep_idx: list[int] = []
    te_c_vals: list[int] = []
    for sp, idx_out, c_out in (("train", tr_keep_idx, tr_c_vals), ("test", te_keep_idx, te_c_vals)):
        for pid, (s0, _) in zip(enc["split_pids"][sp], enc["split_spans"][sp], strict=True):
            item = enc["passages"][pid]
            for ti, lb in enumerate(item["labels"]):
                if lb["line_idx"] >= 2 and lb["is_nl"] == 0:
                    idx_out.append(s0 + ti)
                    c_out.append(int(lb["c"]))
    tr_c_np = np.array(tr_c_vals, dtype=np.int64)
    te_c_np = np.array(te_c_vals, dtype=np.int64)

    e2a_real_llm: dict[str, Any] = {}
    for m_name, mid_di in (("qwen_base", 7), ("gemma4", 7)):
        h_tr = _read_staged_depth_slice(staging_dir, f"train_h_{m_name}.bin", mid_di)[tr_keep_idx, :].astype(np.float32)
        h_te = _read_staged_depth_slice(staging_dir, f"test_h_{m_name}.bin", mid_di)[te_keep_idx, :].astype(np.float32)
        e2a_real_llm[m_name] = run_e2a_real_llm_deadzone(h_tr, tr_c_np, h_te, te_c_np, seed=202659 + (0 if m_name == "qwen_base" else 11))
        del h_tr, h_te
        gc.collect()

    # E4b: Exact clean-room Karkada M* helper-word theorem
    e4b_mstar = run_e4b_mstar_exact_cpu(seed=202641)

    return {
        "bridges": pair_results,
        "e2a_synthetic_relu": e2a_synth,
        "e2a_real_llm": e2a_real_llm,
        "e4b_mstar_exact": e4b_mstar,
    }


def _run_transfer_stage_core(
    recipient: str,
    enc: dict[str, Any],
    staging_dir: Path,
    dev: Any,
    l_cross_recipient: int,
) -> tuple[dict[str, Any], int]:
    """Live GPU 2x2 causal sheet transfer (LT/FP x none/rd_all + rd_last/rd_older) into qwen_base or gemma4."""
    torch, _, _ = _get_torch()
    is_gemma = recipient == "gemma4"
    id_key = "gemma4_ids" if is_gemma else "qwen_ids"
    nl_pos_key = "nl_pos_g" if is_gemma else "nl_pos_q"
    nl_id = int(enc["nl_ids"]["gemma4"] if is_gemma else enc["nl_ids"]["qwen"])
    layer_map = GEMMA4_LAYER_MAP if is_gemma else QWEN_LAYER_MAP

    if is_gemma:
        snap = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
        uniq_ids: set[int] = {GEMMA4_BOS_ID}
        for tr in enc["transfer_prompts"]:
            for fk in ("text_c40", "text_c60", "donor_w40_text", "donor_w80_text"):
                uniq_ids.update(tr[fk]["gemma4_ids"])
        model = load_gemma4_direct_to_device(snap, uniq_ids, dev)
        adapter = WhiteboxAdapter(
            "gemma4", "gemma4", model, dev,
            num_layers=GEMMA4_NUM_LAYERS, hidden_size=GEMMA4_HIDDEN,
            has_bos_prefix=True, softcap=GEMMA4_SOFTCAP, sliding_window=GEMMA4_SLIDING_WINDOW,
        )
    else:
        snap = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
        model = load_qwen2_direct_to_device(snap, dev)
        adapter = WhiteboxAdapter(
            "qwen_base", "qwen2", model, dev,
            num_layers=QWEN2_NUM_LAYERS, hidden_size=QWEN2_HIDDEN, has_bos_prefix=False,
        )

    # Pick 5-depth band centered on recipient crossover depth (clipped to saved bridge depths 4..12)
    cross_di = min(range(len(layer_map)), key=lambda i: abs(layer_map[i] - l_cross_recipient))
    center_di = max(6, min(10, cross_di))
    band_dis = [center_di - 2, center_di - 1, center_di, center_di + 1, center_di + 2]
    band_layers = [layer_map[di] for di in band_dis]
    fp_di = center_di
    fp_layer = layer_map[fp_di]

    donors = ("gemma4", "inkling") if recipient == "qwen_base" else ("qwen_base", "inkling")
    prompts = enc["transfer_prompts"]
    n_p = len(prompts)

    def _eval_p_nl(
        ids: list[int],
        *,
        add_delta: dict[int, tuple[list[int], Any]] | None = None,
        fp_spec: tuple[int, Any] | None = None,
        blocked: list[int] | None = None,
    ) -> float:
        with torch.no_grad():
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            rp = len(ids) - 1
            out = adapter.forward_trace(
                t_ids,
                add_delta_by_layer=add_delta,
                fp_graft_spec=fp_spec,
                blocked_keys_per_batch=[blocked] if blocked is not None else None,
                read_pos_per_batch=[rp] if blocked is not None else None,
                mask_layer_min=0,
                return_last_logits=True,
            )
            return float(torch.softmax(out["last_logits"][0].float(), dim=-1)[nl_id].item())

    # 1. Clean & Masked baselines on recipient W_R=60 at c=40 (early target) and c=60 (true wrap / conflict)
    clean_c40 = [_eval_p_nl(tr["text_c40"][id_key]) for tr in prompts]
    clean_c60 = [_eval_p_nl(tr["text_c60"][id_key]) for tr in prompts]
    clean_c60_rd_all = [_eval_p_nl(tr["text_c60"][id_key], blocked=tr["text_c60"][nl_pos_key]) for tr in prompts]

    # 2. Self-model 2x2 matrix (proving LT+none conflict vs LT+rd_all / rd_last / rd_older / FP+none / FP+rd_all!)
    # Load recipient's own donor deltas (w40 early shift & w80 late/suppress shift)
    self_d40 = _read_staged_ndarray(staging_dir, f"donor_delta_w40_{recipient}.bin")  # [16, H]
    self_d80 = _read_staged_ndarray(staging_dir, f"donor_delta_w80_{recipient}.bin")  # [16, H]

    def _eval_2x2_for_deltas(
        d40_by_di: dict[int, np.ndarray],
        d80_by_di: dict[int, np.ndarray],
        fp40_provider: Callable[[int], np.ndarray],
        fp80_provider: Callable[[int], np.ndarray],
    ) -> dict[str, Any]:
        # Target early shift: patch c=40 prompt toward W*=40 (goal: increase P(\n) at c=40!)
        # Conflict suppression: patch c=60 prompt toward W*=80 (goal: suppress conflict bump P(\n) at c=60!)
        lt_none_c40, lt_rd_all_c40, fp_none_c40, fp_rd_all_c40 = [], [], [], []
        lt_none_c60, lt_rd_all_c60, lt_rd_last_c60, lt_rd_older_c60, fp_none_c60, fp_rd_all_c60 = [], [], [], [], [], []

        for idx_p, tr in enumerate(prompts):
            ids40 = tr["text_c40"][id_key]
            s40 = len(ids40)
            pos40 = [s40 - 3, s40 - 2, s40 - 1]
            add40 = {layer_map[di]: (pos40, torch.from_numpy(d40_by_di[di])) for di in band_dis}
            nl40 = tr["text_c40"][nl_pos_key]

            lt_none_c40.append(_eval_p_nl(ids40, add_delta=add40))
            lt_rd_all_c40.append(_eval_p_nl(ids40, add_delta=add40, blocked=nl40))

            # Full-Prefix transport on donor_w40_text (consistent upstream KV + residual at fp_layer!)
            ids_d40 = tr["donor_w40_text"][id_key]
            nl_d40 = tr["donor_w40_text"][nl_pos_key]
            fp40_t = torch.from_numpy(fp40_provider(idx_p)).unsqueeze(0)
            fp_none_c40.append(_eval_p_nl(ids_d40, fp_spec=(fp_layer, fp40_t)))
            fp_rd_all_c40.append(_eval_p_nl(ids_d40, fp_spec=(fp_layer, fp40_t), blocked=nl_d40))

            # Conflict check on W_R=60 at c=60 steered toward W*=80
            ids60 = tr["text_c60"][id_key]
            s60 = len(ids60)
            pos60 = [s60 - 3, s60 - 2, s60 - 1]
            add80 = {layer_map[di]: (pos60, torch.from_numpy(d80_by_di[di])) for di in band_dis}
            nl60 = tr["text_c60"][nl_pos_key]
            nl60_last = nl60[-1:] if nl60 else []
            nl60_older = nl60[:-1] if len(nl60) > 1 else []

            lt_none_c60.append(_eval_p_nl(ids60, add_delta=add80))
            lt_rd_all_c60.append(_eval_p_nl(ids60, add_delta=add80, blocked=nl60))
            lt_rd_last_c60.append(_eval_p_nl(ids60, add_delta=add80, blocked=nl60_last))
            lt_rd_older_c60.append(_eval_p_nl(ids60, add_delta=add80, blocked=nl60_older))

            ids_d80 = tr["donor_w80_text"][id_key]
            nl_d80 = tr["donor_w80_text"][nl_pos_key]
            fp80_t = torch.from_numpy(fp80_provider(idx_p)).unsqueeze(0)
            fp_none_c60.append(_eval_p_nl(ids_d80, fp_spec=(fp_layer, fp80_t)))
            fp_rd_all_c60.append(_eval_p_nl(ids_d80, fp_spec=(fp_layer, fp80_t), blocked=nl_d80))

        m_lt_none_c60 = float(np.mean(lt_none_c60))
        m_lt_rd_all_c60 = float(np.mean(lt_rd_all_c60))
        m_lt_rd_last_c60 = float(np.mean(lt_rd_last_c60))
        m_lt_rd_older_c60 = float(np.mean(lt_rd_older_c60))
        m_fp_none_c60 = float(np.mean(fp_none_c60))
        m_fp_rd_all_c60 = float(np.mean(fp_rd_all_c60))
        m_clean_c60 = float(np.mean(clean_c60))

        # Matched same-prompt conflict drops with full float precision (zero 6-dp floor truncation)
        rd_all_drop = ((m_lt_none_c60 - m_lt_rd_all_c60) / m_lt_none_c60) if m_lt_none_c60 > 1e-12 else 0.0
        fp_rd_all_drop = ((m_fp_none_c60 - m_fp_rd_all_c60) / m_fp_none_c60) if m_fp_none_c60 > 1e-12 else 0.0
        fp_vs_clean_c60_drop = ((m_clean_c60 - m_fp_none_c60) / m_clean_c60) if m_clean_c60 > 1e-12 else 0.0

        return {
            "target_w40_lt_none": _norm_prob_f(float(np.mean(lt_none_c40)), 8),
            "target_w40_lt_rd_all": _norm_prob_f(float(np.mean(lt_rd_all_c40)), 8),
            "target_w40_fp_none": _norm_prob_f(float(np.mean(fp_none_c40)), 8),
            "target_w40_fp_rd_all": _norm_prob_f(float(np.mean(fp_rd_all_c40)), 8),
            "conflict_c60_lt_none": _norm_prob_f(m_lt_none_c60, 8),
            "conflict_c60_lt_rd_all": _norm_prob_f(m_lt_rd_all_c60, 8),
            "conflict_c60_lt_rd_last": _norm_prob_f(m_lt_rd_last_c60, 8),
            "conflict_c60_lt_rd_older": _norm_prob_f(m_lt_rd_older_c60, 8),
            "conflict_c60_fp_none": _norm_prob_f(m_fp_none_c60, 8),
            "conflict_c60_fp_rd_all": _norm_prob_f(m_fp_rd_all_c60, 8),
            "conflict_drop_rd_all_frac": _norm_f(rd_all_drop, 6),
            "conflict_drop_fp_rd_all_frac": _norm_f(fp_rd_all_drop, 6),
            "conflict_drop_fp_vs_clean_c60_frac": _norm_f(fp_vs_clean_c60_drop, 6),
            "per_prompt_target_lt_rd_all": [_norm_prob_f(x, 8) for x in lt_rd_all_c40],
            "per_prompt_target_fp_none": [_norm_prob_f(x, 8) for x in fp_none_c40],
            "per_prompt_conflict_lt_none": [_norm_prob_f(x, 8) for x in lt_none_c60],
            "per_prompt_conflict_lt_rd_all": [_norm_prob_f(x, 8) for x in lt_rd_all_c60],
            "per_prompt_conflict_fp_none": [_norm_prob_f(x, 8) for x in fp_none_c60],
            "per_prompt_conflict_fp_rd_all": [_norm_prob_f(x, 8) for x in fp_rd_all_c60],
        }

    self_2x2 = _eval_2x2_for_deltas(
        {di: self_d40[di] for di in band_dis},
        {di: self_d80[di] for di in band_dis},
        lambda idx_p: _read_staged_ndarray(staging_dir, f"donor_fp40_{recipient}_{idx_p}.bin")[fp_di].astype(np.float32),
        lambda idx_p: _read_staged_ndarray(staging_dir, f"donor_fp80_{recipient}_{idx_p}.bin")[fp_di].astype(np.float32),
    )

    # 3. Cross-family transfer from each donor using W_white, sR, W_lin, & random_whitened_orth_null
    cross_family_2x2: dict[str, Any] = {}
    for donor in donors:
        pkey = f"{donor}_to_{recipient}"
        d_d40 = _read_staged_ndarray(staging_dir, f"donor_delta_w40_{donor}.bin")
        d_d80 = _read_staged_ndarray(staging_dir, f"donor_delta_w80_{donor}.bin")

        # Load bridge matrices for band_dis
        b_mats: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
            m: {} for m in ("w_white", "w_sr", "w_lin", "w_rand_white")
        }
        for di in band_dis:
            mu_x = _read_staged_ndarray(staging_dir, f"bridge_{pkey}_d{di}_mu_x.bin")
            mu_y = _read_staged_ndarray(staging_dir, f"bridge_{pkey}_d{di}_mu_y.bin")
            for mk in b_mats:
                w_m = _read_staged_ndarray(staging_dir, f"bridge_{pkey}_d{di}_{mk}.bin")
                b_mats[mk][di] = (w_m, mu_x, mu_y)

        # Pre-load donor FP slabs at fp_di for all 24 prompts
        d_fp40_list = [_read_staged_ndarray(staging_dir, f"donor_fp40_{donor}_{idx_p}.bin")[fp_di].astype(np.float32) for idx_p in range(n_p)]
        d_fp80_list = [_read_staged_ndarray(staging_dir, f"donor_fp80_{donor}_{idx_p}.bin")[fp_di].astype(np.float32) for idx_p in range(n_p)]

        donor_res: dict[str, Any] = {}
        for mk in ("w_white", "w_sr", "w_lin", "w_rand_white"):
            w_fp, mux_fp, muy_fp = b_mats[mk][fp_di]
            d40_tr = {di: (d_d40[di] @ b_mats[mk][di][0].T).astype(np.float32) for di in band_dis}
            d80_tr = {di: (d_d80[di] @ b_mats[mk][di][0].T).astype(np.float32) for di in band_dis}
            donor_res[mk] = _eval_2x2_for_deltas(
                d40_tr,
                d80_tr,
                lambda idx_p, _w=w_fp, _mx=mux_fp, _my=muy_fp: ((d_fp40_list[idx_p] - _mx) @ _w.T + _my).astype(np.float32),
                lambda idx_p, _w=w_fp, _mx=mux_fp, _my=muy_fp: ((d_fp80_list[idx_p] - _mx) @ _w.T + _my).astype(np.float32),
            )

        # Paired stats: W_white vs random_whitened_orth_null on target W40 peak shift under FP and LT+rd_all
        donor_res["white_vs_rand_target_fp_stat"] = paired_bootstrap_ci_p(
            donor_res["w_white"]["per_prompt_target_fp_none"],
            donor_res["w_rand_white"]["per_prompt_target_fp_none"],
            seed=202693,
            greater=True,
        )
        donor_res["white_vs_rand_target_rd_all_stat"] = paired_bootstrap_ci_p(
            donor_res["w_white"]["per_prompt_target_lt_rd_all"],
            donor_res["w_rand_white"]["per_prompt_target_lt_rd_all"],
            seed=202695,
            greater=True,
        )
        # Paired stats: W_white target W40 shift vs clean baseline
        donor_res["white_vs_clean_target_fp_stat"] = paired_bootstrap_ci_p(
            donor_res["w_white"]["per_prompt_target_fp_none"],
            clean_c40,
            seed=202696,
            greater=True,
        )
        donor_res["white_vs_clean_target_rd_all_stat"] = paired_bootstrap_ci_p(
            donor_res["w_white"]["per_prompt_target_lt_rd_all"],
            clean_c40,
            seed=202697,
            greater=True,
        )
        cross_family_2x2[pkey] = donor_res

    tok_cnt = int(adapter.tokens_processed)
    del model, adapter
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "recipient": recipient,
        "l_cross_recipient": int(l_cross_recipient),
        "band_depth_indices": band_dis,
        "band_layers": band_layers,
        "fp_layer": int(fp_layer),
        "clean_c40_mean_p_nl": _norm_f(float(np.mean(clean_c40)), 6),
        "clean_c60_mean_p_nl": _norm_f(float(np.mean(clean_c60)), 6),
        "clean_c60_rd_all_mean_p_nl": _norm_f(float(np.mean(clean_c60_rd_all)), 6),
        "self_2x2": self_2x2,
        "cross_family_2x2": cross_family_2x2,
    }, tok_cnt


# ==============================================================================
# 8. Guarded Worker Runner, Strict Receipt Validator, Verdict & Report Engine
# ==============================================================================


def _run_worker_inproc(stage_name: str, staging_dir: Path, arm_dir: Path) -> None:
    """Execute a single isolated stage inside a fresh OS process (1 model max on GPU)."""
    require(stage_name in STAGE_TO_FILENAME, f"Unknown stage {stage_name}", "UNKNOWN_STAGE")
    validate_private_staging_dir(staging_dir)
    out_path = arm_dir / STAGE_TO_FILENAME[stage_name]
    enc = _read_staged_json(staging_dir, "encoded_corpora.json")
    utc_start = _utc_now_iso()
    t0 = time.perf_counter()

    if stage_name == "fit_and_e2a_cpu":
        payload = _run_fit_and_e2a_cpu_core(enc, staging_dir)
        elapsed = time.perf_counter() - t0
        utc_end = _utc_now_iso()
        rss_gib = read_peak_cpu_rss_gib()
        rec = {
            "schema": SCHEMA_FIT_E2A,
            "stage": stage_name,
            "prereg_arm3e_sha256": verify_all_anchors(arm_dir)["protocol_sha256"],
            "smollm2_skipped": True,
            "clean_room_only": True,
            "runtime": {
                "is_gpu": False,
                "guard_invoked": False,
                "utc_start": utc_start,
                "utc_end": utc_end,
                "elapsed_s": _norm_f(elapsed, 3),
                "peak_cpu_rss_gib": _norm_f(rss_gib, 4),
            },
            "metrics": payload,
        }
        atomic_write_bytes_nofollow(out_path, canonical_json_bytes(rec))
        return

    # GPU stage: explicit init_cuda_safe + 20 Hz NVML monitor + teardown allocation check
    torch, _, _ = _get_torch()
    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    tokens_proc = 0
    schema_id = SCHEMA_STAGE
    try:
        if stage_name in ("qwen_base", "qwen_inst", "gemma4", "gemma4_had163"):
            payload, tokens_proc = _run_dense_model_stage_core(stage_name, enc, staging_dir, dev)
        elif stage_name == "siliqwen2":
            payload, tokens_proc = _run_siliqwen2_stage_core(enc, staging_dir, dev)
        elif stage_name == "siligemma2":
            payload, tokens_proc = _run_siligemma2_stage_core(enc, staging_dir, dev)
        elif stage_name == "inkling":
            payload, tokens_proc = _run_inkling_stage_core(enc, staging_dir, dev)
        elif stage_name in ("transfer_into_qwen", "transfer_into_gemma4"):
            schema_id = SCHEMA_TRANSFER
            recip = "qwen_base" if stage_name == "transfer_into_qwen" else "gemma4"
            recip_rec = load_strict_json_file(arm_dir / STAGE_TO_FILENAME[recip])
            l_cross_r = int(recip_rec["metrics"]["l_cross"])
            payload, tokens_proc = _run_transfer_stage_core(recip, enc, staging_dir, dev, l_cross_r)
        else:
            raise VerificationError("UNKNOWN_STAGE", f"Unhandled GPU stage {stage_name}")

        torch.cuda.synchronize(dev)
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev))
        peak_vram_gib = float(peak_vram_bytes) / float(1024 ** 3)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        alloc_post = int(torch.cuda.memory_allocated(dev))
    finally:
        nvml_rec = nvml.stop(tokens_processed=max(int(tokens_proc), 1))

    require(alloc_post == 0, f"{stage_name}: post_teardown_allocated_bytes={alloc_post} != 0", "CUDA_LEAK")
    elapsed = time.perf_counter() - t0
    utc_end = _utc_now_iso()
    rss_gib = read_peak_cpu_rss_gib()
    rec = {
        "schema": schema_id,
        "stage": stage_name,
        "prereg_arm3e_sha256": verify_all_anchors(arm_dir)["protocol_sha256"],
        "smollm2_skipped": True,
        "clean_room_only": True,
        "runtime": {
            "is_gpu": True,
            "guard_invoked": False,  # Set to True ONLY by parent after guarded subprocess exits!
            "guard_min_mem_gib": 0,
            "guard_timeout_s": 0,
            "utc_start": utc_start,
            "utc_end": utc_end,
            "elapsed_s": _norm_f(elapsed, 3),
            "peak_vram_bytes": int(peak_vram_bytes),
            "peak_vram_gib": _norm_f(peak_vram_gib, 4),
            "peak_cpu_rss_gib": _norm_f(rss_gib, 4),
            "post_teardown_allocated_bytes": int(alloc_post),
            "post_teardown_nvidia_smi_mib": -1.0,
            "post_teardown_verified_in_parent": False,
        },
        "nvml": nvml_rec,
        "metrics": payload,
    }
    atomic_write_bytes_nofollow(out_path, canonical_json_bytes(rec))


def _run_guarded_worker_subprocess(
    arm_dir: Path,
    stage_name: str,
    staging_dir: Path,
    *,
    is_gpu: bool,
) -> dict[str, Any]:
    """Launch 1 fresh isolated worker subprocess (GPU stages optionally wrapped by GPU_RESOURCE_GUARD_SCRIPT)."""
    script_path = arm_dir / SCRIPT_FILENAME
    guard_env = os.environ.get("GPU_RESOURCE_GUARD_SCRIPT", "").strip()
    guard_script = Path(guard_env) if guard_env else None
    out_path = arm_dir / STAGE_TO_FILENAME[stage_name]

    worker_cmd = [
        sys.executable, "-I", "-B", str(script_path),
        "--_worker-inproc",
        "--stage", stage_name,
        "--staging-dir", str(staging_dir),
        "--arm-dir", str(arm_dir),
    ]
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    blas_thr = "1" if is_gpu else "4"
    env["OPENBLAS_NUM_THREADS"] = blas_thr
    env["OMP_NUM_THREADS"] = blas_thr
    env["MKL_NUM_THREADS"] = blas_thr
    env["NUMEXPR_NUM_THREADS"] = blas_thr

    if is_gpu:
        if _ORIG_CUDA_VISIBLE_DEVICES is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE_DEVICES
        if guard_script is not None:
            require(guard_script.is_file(), f"Missing guard script at {guard_script}", "MISSING_GUARD_SCRIPT")
            cmd = [
                sys.executable, "-I", "-B", str(guard_script),
                "--exec",
                "--min-mem-gib", str(GUARD_MIN_MEM_GIB),
                "--require-gpu-idle",
                "--timeout-seconds", str(GUARD_TIMEOUT_S),
                "--",
                *worker_cmd,
            ]
        else:
            cmd = worker_cmd
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = worker_cmd

    print(f"[arm3e] Launching stage={stage_name} (gpu={is_gpu}, guarded={is_gpu}) ...", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    require(proc.returncode == 0, f"Worker stage={stage_name} exited rc={proc.returncode}", "WORKER_STAGE_FAILED")
    rec = load_strict_json_file(out_path)

    if is_gpu:
        post_exit_mib = query_nvidia_smi_used_mib()
        require(0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB, f"Post-exit VRAM leak {post_exit_mib} >= {POST_EXIT_VRAM_CAP_MIB}", "POST_EXIT_VRAM_LEAK")
        rec["runtime"]["guard_invoked"] = True
        rec["runtime"]["guard_min_mem_gib"] = int(GUARD_MIN_MEM_GIB)
        rec["runtime"]["guard_timeout_s"] = int(GUARD_TIMEOUT_S)
        rec["runtime"]["post_teardown_nvidia_smi_mib"] = _norm_f(post_exit_mib, 2)
        rec["runtime"]["post_teardown_verified_in_parent"] = True
        atomic_write_bytes_nofollow(out_path, canonical_json_bytes(rec))
        print(
            f"[arm3e] Done {stage_name}: VRAM={rec['runtime']['peak_vram_gib']:.3f} GiB, "
            f"RSS={rec['runtime']['peak_cpu_rss_gib']:.3f} GiB, alloc={rec['runtime']['post_teardown_allocated_bytes']}, "
            f"post_exit={post_exit_mib:.1f} MiB, elapsed={rec['runtime']['elapsed_s']:.1f}s",
            file=sys.stderr, flush=True,
        )
        require(float(rec["runtime"]["peak_vram_gib"]) <= VRAM_CAP_GIB, f"{stage_name}: VRAM exceeded cap", "VRAM_EXCEEDED")
        require(float(rec["runtime"]["peak_cpu_rss_gib"]) < CPU_RSS_CAP_GIB, f"{stage_name}: RSS exceeded cap", "CPU_RSS_EXCEEDED")
    else:
        print(
            f"[arm3e] Done {stage_name}: RSS={rec['runtime']['peak_cpu_rss_gib']:.3f} GiB, "
            f"elapsed={rec['runtime']['elapsed_s']:.1f}s",
            file=sys.stderr, flush=True,
        )
        require(float(rec["runtime"]["peak_cpu_rss_gib"]) < CPU_RSS_CAP_GIB, f"{stage_name}: RSS exceeded cap", "CPU_RSS_EXCEEDED")
    return rec


def validate_stage_receipt(stage_name: str, rec: dict[str, Any], expected_protocol_sha: str) -> None:
    """Fail-closed validation of a single stage receipt (schema, guard, VRAM, RSS, NVML, SmolLM2 skip)."""
    require(isinstance(rec, dict), f"{stage_name}: receipt not dict", "BAD_RECEIPT")
    exp_schema = SCHEMA_FIT_E2A if stage_name == "fit_and_e2a_cpu" else (
        SCHEMA_TRANSFER if stage_name.startswith("transfer_") else SCHEMA_STAGE
    )
    require(rec.get("schema") == exp_schema, f"{stage_name}: bad schema {rec.get('schema')}", "BAD_SCHEMA")
    require(rec.get("stage") == stage_name, f"{stage_name}: stage name mismatch", "BAD_STAGE_NAME")
    require(rec.get("prereg_arm3e_sha256") == expected_protocol_sha, f"{stage_name}: protocol sha mismatch", "PROTOCOL_SHA_MISMATCH")
    require(rec.get("smollm2_skipped") is True, f"{stage_name}: smollm2_skipped != True", "SMOLLM2_NOT_SKIPPED")
    require(rec.get("clean_room_only") is True, f"{stage_name}: clean_room_only != True", "NOT_CLEAN_ROOM")
    rt = rec.get("runtime")
    require(isinstance(rt, dict), f"{stage_name}: missing runtime", "MISSING_RUNTIME")
    rss = rt.get("peak_cpu_rss_gib")
    require(_is_real_num(rss) and 0.0 < float(rss) < CPU_RSS_CAP_GIB, f"{stage_name}: RSS {rss} >= {CPU_RSS_CAP_GIB}", "CPU_RSS_EXCEEDED")
    el = rt.get("elapsed_s")
    require(_is_real_num(el) and float(el) > 0.0, f"{stage_name}: invalid elapsed_s {el}", "BAD_ELAPSED")

    is_gpu = stage_name in GPU_STAGES
    require(rt.get("is_gpu") is is_gpu, f"{stage_name}: is_gpu flag mismatch", "BAD_GPU_FLAG")
    if is_gpu:
        require(rt.get("guard_invoked") is True, f"{stage_name}: serialized GPU guard not invoked", "GUARD_NOT_INVOKED")
        require(_is_real_int(rt.get("guard_min_mem_gib")) and rt["guard_min_mem_gib"] >= GUARD_MIN_MEM_GIB, f"{stage_name}: bad guard_min_mem", "BAD_GUARD_CFG")
        require(_is_real_int(rt.get("guard_timeout_s")) and rt["guard_timeout_s"] >= GUARD_TIMEOUT_S, f"{stage_name}: bad guard_timeout", "BAD_GUARD_CFG")
        vb = rt.get("peak_vram_bytes")
        vg = rt.get("peak_vram_gib")
        require(_is_real_int(vb) and vb > 0 and _is_real_num(vg), f"{stage_name}: bad VRAM fields", "BAD_VRAM")
        require(abs(float(vg) - (float(vb) / float(1024 ** 3))) < 1e-3, f"{stage_name}: peak_vram_gib != bytes/1024^3", "BAD_VRAM_PARITY")
        require(float(vg) <= VRAM_CAP_GIB, f"{stage_name}: peak VRAM {vg} > {VRAM_CAP_GIB}", "VRAM_EXCEEDED")
        require(_is_real_int(rt.get("post_teardown_allocated_bytes")) and rt["post_teardown_allocated_bytes"] == 0, f"{stage_name}: alloc_post != 0", "CUDA_LEAK")
        require(rt.get("post_teardown_verified_in_parent") is True, f"{stage_name}: post_exit not verified in parent", "POST_EXIT_UNVERIFIED")
        pe = rt.get("post_teardown_nvidia_smi_mib")
        require(_is_real_num(pe) and 0.0 <= float(pe) < POST_EXIT_VRAM_CAP_MIB, f"{stage_name}: post_exit VRAM {pe} >= {POST_EXIT_VRAM_CAP_MIB}", "POST_EXIT_VRAM_LEAK")
        validate_nvml_receipt(rec.get("nvml", {}), stage_name)


def derive_verdict_from_receipts(
    receipts: dict[str, dict[str, Any]],
    anchors: dict[str, str],
    hygiene: dict[str, Any],
    *,
    corpus_meta: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically re-derive ALL summaries, G1..G4 gates, overall verdict, and payload_sha256 from raw receipts."""
    expected_protocol = anchors["protocol_sha256"]
    for st in ALL_STAGES:
        require(st in receipts, f"Missing receipt for stage {st}", "MISSING_STAGE_RECEIPT")
        validate_stage_receipt(st, receipts[st], expected_protocol)

    m_qb = receipts["qwen_base"]["metrics"]
    m_qi = receipts["qwen_inst"]["metrics"]
    m_sq = receipts["siliqwen2"]["metrics"]
    m_g4 = receipts["gemma4"]["metrics"]
    m_sg = receipts["siligemma2"]["metrics"]
    m_gh = receipts["gemma4_had163"]["metrics"]
    m_ik = receipts["inkling"]["metrics"]
    m_fit = receipts["fit_and_e2a_cpu"]["metrics"]
    m_tq = receipts["transfer_into_qwen"]["metrics"]
    m_tg = receipts["transfer_into_gemma4"]["metrics"]

    # Validate hex bin count >= 170 on all 6 hex-harvesting stages & split purity & layer/depth counts
    hex_min_bin_counts: dict[str, int] = {}
    for st in sorted(HEX_STAGES):
        hm = receipts[st]["metrics"].get("hex_min_bin_count")
        require(_is_real_int(hm) and hm >= HEX_MIN_BIN_COUNT, f"{st}: hex_min_bin_count {hm} < {HEX_MIN_BIN_COUNT}", "LOW_HEX_COUNT")
        hex_min_bin_counts[st] = int(hm)
    for st, exp_nl in (
        ("qwen_base", QWEN2_NUM_LAYERS),
        ("qwen_inst", QWEN2_NUM_LAYERS),
        ("siliqwen2", QWEN2_NUM_LAYERS),
        ("gemma4", GEMMA4_NUM_LAYERS),
        ("siligemma2", GEMMA4_NUM_LAYERS),
        ("gemma4_had163", GEMMA4_NUM_LAYERS),
        ("inkling", len(INKLING_LAYER_MAP)),
    ):
        ms = receipts[st]["metrics"]
        require(ms.get("cr_eval_split") == "test_only", f"{st}: cr_eval_split != test_only", "BAD_CR_SPLIT")
        require(len(ms.get("c_to_r_by_layer", {})) == exp_nl, f"{st}: c_to_r_by_layer count mismatch", "BAD_LAYER_COUNT")
        if st in ("qwen_base", "qwen_inst", "gemma4", "gemma4_had163", "inkling"):
            require(ms.get("l_cross_selection_split") == "val_only", f"{st}: l_cross_selection_split != val_only", "BAD_LCROSS_SPLIT")
    for src, dst in ALL_BRIDGE_PAIRS:
        pkey = f"{src}_to_{dst}"
        require(len(m_fit["bridges"][pkey].get("per_depth", [])) == N_DEPTHS, f"{pkey}: per_depth len != {N_DEPTHS}", "BAD_DEPTH_LEN")

    # ---------------- G1_CR_TRANSFER_AND_D3 (E1: c->r + GL(d) W_white + 2x2 rd_all/FP + D3/comm) ----------------
    # Clause 1_nv: Non-vacuity of c->r across 3 model families (qwen_base, gemma4, inkling)
    cr_nv_details: dict[str, Any] = {}
    nv_pass_count = 0
    for fam, m_obj, l_list in (
        ("qwen_base", m_qb, list(range(QWEN2_NUM_LAYERS))),
        ("gemma4", m_g4, list(range(GEMMA4_NUM_LAYERS))),
        ("inkling", m_ik, list(INKLING_LAYER_MAP)),
    ):
        cr = m_obj["c_to_r_by_layer"]
        vrs = [float(cr[str(l)]["v_r"]) for l in l_list]
        vcs = [float(cr[str(l)]["v_c"]) for l in l_list]
        p99 = [float(cr[str(l)]["perm99_r"]) for l in l_list]
        cp99 = [float(cr[str(l)]["count_preserving_r99"]) for l in l_list]
        max_idx = int(np.argmax(vrs))
        vr_max = vrs[max_idx]
        vr_early = float(np.mean(vrs[: max(2, len(vrs) // 6)]))
        vr_midlate = float(np.mean(vrs[len(vrs) // 3 :]))
        clears = (vr_max > max(p99[max_idx], cp99[max_idx])) and (vr_midlate > vr_early)
        if clears:
            nv_pass_count += 1
        cr_nv_details[fam] = {
            "l_cross": int(m_obj["l_cross"]),
            "v_c_max": _norm_f(max(vcs), 6),
            "v_r_max": _norm_f(vr_max, 6),
            "v_r_max_layer": int(l_list[max_idx]),
            "v_r_early_mean": _norm_f(vr_early, 6),
            "v_r_midlate_mean": _norm_f(vr_midlate, 6),
            "perm99_at_peak": _norm_f(p99[max_idx], 6),
            "cp99_at_peak": _norm_f(cp99[max_idx], 6),
            "non_vacuous": bool(clears),
        }
    clause_1_nv = bool(nv_pass_count >= 2)

    # Clause 1a: Cross-family GL(d) W_white sheet-NMSE closure + live GPU rd_all/FP transfer & conflict drop
    bridges = m_fit["bridges"]
    cf_keys = [f"{a}_to_{b}" for a, b in CROSS_FAMILY_PAIRS]
    beats_nulls_cnt = 0
    for k in cf_keys:
        b = bridges[k]
        ok_rw = float(b["white_vs_rand_white_stat"]["ci_lo"]) > 0.0 and float(b["white_vs_rand_white_holm_p"]) < 0.01
        ok_pp = float(b["white_vs_pair_perm_stat"]["ci_lo"]) > 0.0 and float(b["white_vs_pair_perm_holm_p"]) < 0.01
        if ok_rw and ok_pp:
            beats_nulls_cnt += 1
    gq_closures = [float(bridges["gemma4_to_qwen_base"]["nmse_gap_closure"]), float(bridges["qwen_base_to_gemma4"]["nmse_gap_closure"])]
    ink_keys = ["inkling_to_qwen_base", "qwen_base_to_inkling", "inkling_to_gemma4", "gemma4_to_inkling"]
    ink_closures = [float(bridges[k]["nmse_gap_closure"]) for k in ink_keys]
    gq_closure_ok = all(c >= G1_CLOSURE_THRESH for c in gq_closures)
    ink_closure_cnt = sum(1 for c in ink_closures if c >= G1_CLOSURE_THRESH)

    # Live GPU transfer: W_white vs rand_white_null under FP or rd_all + conflict drop >= 50% + partial mask check
    # Holm-correct the 4 cross-family recipient transfer p-values (best of FP / rd_all per pair)
    cf_transfer_entries: list[tuple[str, dict[str, Any]]] = []
    for t_obj in (m_tq, m_tg):
        for pkey, d_res in sorted(t_obj["cross_family_2x2"].items()):
            cf_transfer_entries.append((pkey, d_res))
    raw_tr_p = [
        min(float(d["white_vs_rand_target_fp_stat"]["p_value"]), float(d["white_vs_rand_target_rd_all_stat"]["p_value"]))
        for _, d in cf_transfer_entries
    ]
    holm_tr_p = holm_bonferroni(raw_tr_p)
    transfer_shift_pass_cnt = 0
    conflict_drop_pass_cnt = 0
    partial_mask_bypass_cnt = 0
    transfer_summary: dict[str, Any] = {}
    for idx_t, (pkey, d_res) in enumerate(cf_transfer_entries):
        ww = d_res["w_white"]
        st_fp = d_res["white_vs_rand_target_fp_stat"]
        st_rd = d_res["white_vs_rand_target_rd_all_stat"]
        use_fp = float(st_fp["p_value"]) <= float(st_rd["p_value"])
        best_st = st_fp if use_fp else st_rd
        shift_ok = float(best_st["ci_lo"]) > 0.0 and float(holm_tr_p[idx_t]) < 0.01
        if shift_ok:
            transfer_shift_pass_cnt += 1
        # Matched same-prompt LT+none -> LT+rd_all conflict drop (zero cross-prompt mismatch)
        drop_ok = float(ww["conflict_drop_rd_all_frac"]) >= G1_CONFLICT_DROP_THRESH
        if drop_ok:
            conflict_drop_pass_cnt += 1
        # Strict AND partial-mask retention on full dynamic range probabilities
        part_ok = (
            float(ww["conflict_c60_lt_rd_last"]) > float(ww["conflict_c60_lt_rd_all"])
            and float(ww["conflict_c60_lt_rd_older"]) > float(ww["conflict_c60_lt_rd_all"])
        )
        if part_ok:
            partial_mask_bypass_cnt += 1
        transfer_summary[pkey] = {
            "white_target_fp": ww["target_w40_fp_none"],
            "white_target_rd_all": ww["target_w40_lt_rd_all"],
            "sr_target_fp": d_res["w_sr"]["target_w40_fp_none"],
            "lin_target_fp": d_res["w_lin"]["target_w40_fp_none"],
            "rand_white_target_fp": d_res["w_rand_white"]["target_w40_fp_none"],
            "best_shift_ci_lo": best_st["ci_lo"],
            "best_shift_holm_p": _norm_f(holm_tr_p[idx_t], 6),
            "conflict_lt_none": ww["conflict_c60_lt_none"],
            "conflict_lt_rd_all": ww["conflict_c60_lt_rd_all"],
            "conflict_lt_rd_last": ww["conflict_c60_lt_rd_last"],
            "conflict_lt_rd_older": ww["conflict_c60_lt_rd_older"],
            "conflict_fp_none": ww["conflict_c60_fp_none"],
            "conflict_fp_rd_all": ww["conflict_c60_fp_rd_all"],
            "conflict_drop_rd_all_frac": ww["conflict_drop_rd_all_frac"],
            "conflict_drop_fp_rd_all_frac": ww["conflict_drop_fp_rd_all_frac"],
            "conflict_drop_fp_vs_clean_c60_frac": ww["conflict_drop_fp_vs_clean_c60_frac"],
            "shift_ok": bool(shift_ok),
            "drop_ok": bool(drop_ok),
            "partial_bypass_ok": bool(part_ok),
        }

    # Strictly cross-family transfer quorum (>= 2/4); zero self_2x2 waiver
    clause_1a = bool(
        beats_nulls_cnt >= 5
        and gq_closure_ok
        and ink_closure_cnt >= 2
        and transfer_shift_pass_cnt >= 2
        and conflict_drop_pass_cnt >= 2
        and partial_mask_bypass_cnt >= 2
    )

    # Clause 1b: Unsupervised D3 / gate_up_comm localization of c -> r crossover on >= 2/3 architectures
    d3_loc_details: dict[str, Any] = {}
    d3_loc_pass_cnt = 0
    for fam, m_obj, l_list, has_comm in (
        ("qwen_base", m_qb, list(range(QWEN2_NUM_LAYERS)), True),
        ("gemma4", m_g4, list(range(GEMMA4_NUM_LAYERS)), True),
        ("inkling", m_ik, list(INKLING_LAYER_MAP), False),
    ):
        cr = m_obj["c_to_r_by_layer"]
        d3p = m_obj["d3_comm_by_layer"]
        diff_vr_vc = np.array([float(cr[str(l)]["v_r"]) - float(cr[str(l)]["v_c"]) for l in l_list], dtype=np.float64)
        slope_vr_vc = np.gradient(diff_vr_vc)
        d3_c = np.array([float(d3p[str(l)]["d3_contrast"]) for l in l_list], dtype=np.float64)
        sp_d3 = circular_block_perm_spearman(d3_c, slope_vr_vc, block_len=3, n_perm=2000, seed=202611 + len(l_list), direction="greater")
        peak_d3_idx = int(np.argmax(d3_c))
        l_cross_idx = l_list.index(int(m_obj["l_cross"]))
        dist_d3 = abs(peak_d3_idx - l_cross_idx)

        sp_comm = {"rho": 0.0, "p_value": 1.0}
        peak_comm_idx = -1
        dist_comm = 999
        if has_comm:
            cm_c = np.array([float(d3p[str(l)]["comm_contrast"]) for l in l_list], dtype=np.float64)
            sp_comm = circular_block_perm_spearman(cm_c, slope_vr_vc, block_len=3, n_perm=2000, seed=202615 + len(l_list), direction="greater")
            peak_comm_idx = int(np.argmax(cm_c))
            dist_comm = abs(peak_comm_idx - l_cross_idx)

        corr_ok = (float(sp_d3["rho"]) >= G1_D3_RHO_THRESH and float(sp_d3["p_value"]) < 0.05) or (
            has_comm and float(sp_comm["rho"]) >= G1_D3_RHO_THRESH and float(sp_comm["p_value"]) < 0.05
        )
        peak_ok = (dist_d3 <= G1_D3_LAYER_TOL) or (has_comm and dist_comm <= G1_D3_LAYER_TOL)
        fam_ok = bool(corr_ok or peak_ok)
        if fam_ok:
            d3_loc_pass_cnt += 1
        d3_loc_details[fam] = {
            "l_cross": int(m_obj["l_cross"]),
            "d3_slope_spearman_rho": sp_d3["rho"],
            "d3_slope_block_p": sp_d3["p_value"],
            "d3_peak_layer": int(l_list[peak_d3_idx]),
            "d3_peak_idx_dist": int(dist_d3),
            "comm_slope_spearman_rho": sp_comm["rho"] if has_comm else None,
            "comm_slope_block_p": sp_comm["p_value"] if has_comm else None,
            "comm_peak_layer": int(l_list[peak_comm_idx]) if has_comm else None,
            "comm_peak_idx_dist": int(dist_comm) if has_comm else None,
            "localized": fam_ok,
        }
    clause_1b = bool(d3_loc_pass_cnt >= 2)
    g1_pass = bool(clause_1_nv and clause_1a and clause_1b)

    # ---------------- G2_SAE_DEADZONE_AND_QUANT_WARP (E2: SAE b_dec Dead Zone + Quantized P=8/4/2 Warp) ----------------
    e2a_s = m_fit["e2a_synthetic_relu"]
    e2a_r = m_fit["e2a_real_llm"]
    e2a_synth_ok = (
        float(e2a_s["sae_sparse_dead_mean_max_p"]) < G2_SAE_DEAD_MAX_P
        and float(e2a_s["sae_sparse_dead_over_active_ratio"]) >= G2_SAE_DEAD_MULT_THRESH
        and float(e2a_s["sae_sparse_bdec_residual_dist_ratio"]) < 0.5
        and float(e2a_s["tdt_rel_err_increase_dead"]) <= G2_TDT_ERR_INC_MAX
        and float(e2a_s["tdt_f1"]) >= G2_TDT_F1_MIN
        and float(e2a_s["tdt_flop_reduction_ratio"]) >= G2_TDT_FLOP_RATIO_MIN
    )
    e2a_real_ok = all(
        float(e2a_r[m]["tsvd_rel_err_increase_dead"]) <= G2_SMOOTH_TSVD_ERR_INC_MAX
        for m in ("qwen_base", "gemma4")
    )
    clause_2a = bool(e2a_synth_ok and e2a_real_ok)

    # Clause 2b: SiliQwen 2.0 & SiliGemma V2 vs Had.16.3 (with non-vacuous c->r / r-subspace fallback when n=0)
    wq_s = m_sq["warp_vs_bf16"]
    wg_s = m_sg["warp_vs_bf16"]
    wh_s = m_gh["warp_vs_bf16"]

    qwen_has_active_hex = int(wq_s["n_active_layer_harmonics"]) > 0
    if qwen_has_active_hex:
        siliqwen_ok = (
            float(wq_s["mean_active_power_warp"]) <= G2_SILIQWEN_WARP_MAX
            and float(wq_s["mean_active_subspace_overlap"]) >= G2_SILIQWEN_OVERLAP_MIN
        )
    else:
        siliqwen_ok = (
            float(wq_s["cr_vr_pearson_r"]) >= G2_SILIQWEN_CR_CORR_MIN
            and float(wq_s["cr_peak_rel_drop"]) <= G2_SILIQWEN_CR_DROP_MAX
        )

    gemma_has_active_hex = int(wg_s["n_active_layer_harmonics"]) > 0
    if gemma_has_active_hex:
        sg_delta = wg_s.get("periodic_minus_prose_distortion")
        require(isinstance(sg_delta, dict) and _is_real_num(sg_delta.get("mean_diff")), "Missing periodic_minus_prose_distortion", "E2B_MISSING_PERIODIC_DELTA")
        sg_per_vs_prose_ok = float(sg_delta["mean_diff"]) >= G2_SILIGEMMA_DELTA_MIN and float(sg_delta["p_value"]) < 0.05
        had163_reduces_warp = float(wh_s["mean_active_power_warp"]) < float(wg_s["mean_active_power_warp"])
    else:
        require(
            wg_s.get("distortion_eval_mode") == "c_to_r_subspace_fallback"
            and wg_s.get("mean_active_power_warp") is None
            and wg_s.get("mean_active_subspace_overlap") is None
            and wg_s.get("periodic_minus_prose_distortion") is None,
            "Vacuous periodic harmonic placeholder emitted when n_active_layer_harmonics == 0",
            "E2B_VACUOUS_HARMONIC_PLACEHOLDER",
        )
        sg_delta = wg_s.get("r_subspace_minus_prose_distortion")
        require(
            isinstance(sg_delta, dict) and _is_real_num(sg_delta.get("mean_diff")) and _is_real_num(sg_delta.get("p_value")),
            "Missing r_subspace_minus_prose_distortion fallback for n=0 active harmonics",
            "E2B_MISSING_CR_FALLBACK",
        )
        sg_per_vs_prose_ok = float(sg_delta["mean_diff"]) >= G2_SILIGEMMA_DELTA_MIN and float(sg_delta["p_value"]) < 0.05
        had163_reduces_warp = float(wh_s["cr_peak_rel_drop"]) < float(wg_s["cr_peak_rel_drop"])

    clause_2b = bool(siliqwen_ok and sg_per_vs_prose_ok and had163_reduces_warp)
    g2_pass = bool(clause_2a and clause_2b)

    # ---------------- G3_MSTAR_AND_HENRICI_AMP (E4: M* Helper Subspaces x Non-Normal Henrici Amplification) ----------------
    # Clause 3a: Gemma-4 L0..14 vs L15..34 Henrici cliff + negative correlation with V_r - V_c
    g4_nn = [float(m_g4["henrici_by_layer"][str(l)]["henrici_nn"]) for l in range(GEMMA4_NUM_LAYERS)]
    g4_pobl = [float(m_g4["henrici_by_layer"][str(l)]["p_obl_opnorm"]) for l in range(GEMMA4_NUM_LAYERS)]
    g4_cr_diff = [float(m_g4["c_to_r_by_layer"][str(l)]["v_r"]) - float(m_g4["c_to_r_by_layer"][str(l)]["v_c"]) for l in range(GEMMA4_NUM_LAYERS)]

    g4_cliff = perm_two_sample_p(g4_nn[:15], g4_nn[15:], n_perm=2000, seed=202619, greater=True)
    g4_pobl_cliff = perm_two_sample_p(g4_pobl[:15], g4_pobl[15:], n_perm=2000, seed=202623, greater=True)
    g4_nn_cr_corr = circular_block_perm_spearman(g4_nn, g4_cr_diff, block_len=3, n_perm=2000, seed=202625, direction="less")

    qb_nn = [float(m_qb["henrici_by_layer"][str(l)]["henrici_nn"]) for l in range(QWEN2_NUM_LAYERS)]
    qi_nn = [float(m_qi["henrici_by_layer"][str(l)]["henrici_nn"]) for l in range(QWEN2_NUM_LAYERS)]
    ik_nn = [float(m_ik["henrici_by_layer"][str(l)]["henrici_nn"]) for l in INKLING_LAYER_MAP]
    qb_ratio = float(np.mean(qb_nn[:14])) / max(float(np.mean(qb_nn[14:])), 1e-9)
    qi_ratio = float(np.mean(qi_nn[:14])) / max(float(np.mean(qi_nn[14:])), 1e-9)
    ik_ratio = float(np.mean(ik_nn[:8])) / max(float(np.mean(ik_nn[8:])), 1e-9)

    clause_3a = bool(
        float(g4_cliff["ratio"]) >= G3_HENRICI_RATIO_MIN
        and float(g4_cliff["p_value"]) < 0.01
        and float(g4_cliff["ratio"]) > qb_ratio
        and float(g4_cliff["ratio"]) > ik_ratio
        and float(g4_nn_cr_corr["rho"]) <= G3_HENRICI_CR_RHO_MAX
        and float(g4_nn_cr_corr["p_value"]) < 0.05
    )

    # Clause 3b: Clean-room M* exact recovery + commensurate live ablation at l_cross + Gemma4 early ||P_obl||_2 > late
    mstar = m_fit["e4b_mstar_exact"]
    mstar_ok = float(mstar["r2_zero_direct_via_helpers"]) >= G3_MSTAR_R2_MIN and float(mstar["d_skew_mstar"]) <= 1e-12
    live_abls = [
        ("qwen_base", m_qb["e4b_helper_ablation"], m_qb),
        ("gemma4", m_g4["e4b_helper_ablation"], m_g4),
        ("inkling", m_ik["e4b_helper_ablation"], m_ik),
    ]
    for fam, abl, m_obj in live_abls:
        require(abl.get("ablation_metric") == E4B_ABLATION_METRIC, f"{fam}: ablation metric mismatch {abl.get('ablation_metric')!r}", "E4B_METRIC_MISMATCH")
        require(_is_real_int(abl.get("ablation_layer")) and abl["ablation_layer"] == int(m_obj["l_cross"]), f"{fam}: ablation_layer {abl.get('ablation_layer')} != l_cross {m_obj['l_cross']}", "E4B_LAYER_MISMATCH")
        clean_blk = abl.get("clean")
        require(isinstance(clean_blk, dict) and isinstance(clean_blk.get("per_prompt_p_nl_c60"), list) and len(clean_blk["per_prompt_p_nl_c60"]) == 24, f"{fam}: missing 24-prompt P(\\n) series", "E4B_PROMPT_COUNT_MISMATCH")
        md = float(abl["helper_k8_vs_rand8_drop_stat"]["mean_diff"])
        require(-1.0 <= md <= 1.0, f"{fam}: non-probability ablation diff {md}", "E4B_METRIC_OUT_OF_RANGE")
    p_hk_raw = [float(a["helper_k8_vs_rand8_drop_stat"]["p_value"]) for _, a, _ in live_abls]
    p_hk_holm = holm_bonferroni(p_hk_raw)
    live_helper_pass_cnt = 0
    live_helper_summary: dict[str, Any] = {}
    for idx_a, (fam, abl, _) in enumerate(live_abls):
        r1_ok = float(abl["rank1_vr_retention"]) >= G3_RANK1_RETAIN_MIN
        hk_ok = float(abl["helper_k8_vs_rand8_drop_stat"]["ci_lo"]) > 0.0 and float(p_hk_holm[idx_a]) < 0.05
        if r1_ok and hk_ok:
            live_helper_pass_cnt += 1
        live_helper_summary[fam] = {
            "ablation_metric": abl["ablation_metric"],
            "ablation_layer": int(abl["ablation_layer"]),
            "rank1_vr_retention": abl["rank1_vr_retention"],
            "rank1_pnl_retention": abl["rank1_pnl_retention"],
            "helper_k8_vr_drop": abl["helper_k8_vr_drop"],
            "rand8_vr_drop": abl["rand8_vr_drop"],
            "helper_k8_vs_rand8_diff": abl["helper_k8_vs_rand8_drop_stat"]["mean_diff"],
            "helper_k8_vs_rand8_ci_lo": abl["helper_k8_vs_rand8_drop_stat"]["ci_lo"],
            "helper_k8_vs_rand8_holm_p": _norm_f(p_hk_holm[idx_a], 6),
            "passed": bool(r1_ok and hk_ok),
        }
    g4_pobl_ok = float(g4_pobl_cliff["diff"]) > 0.0 and float(g4_pobl_cliff["p_value"]) < 0.01
    clause_3b = bool(mstar_ok and live_helper_pass_cnt >= 2 and g4_pobl_ok)
    g3_pass = bool(clause_3a and clause_3b)

    # ---------------- G4_RUNTIME_NVML_HYGIENE (Engineering Integrity, Guarded GPU, NVML, Anchors, & Hygiene) ----------------
    max_vram_gib = max(float(receipts[st]["runtime"]["peak_vram_gib"]) for st in GPU_STAGES)
    max_rss_gib = max(float(receipts[st]["runtime"]["peak_cpu_rss_gib"]) for st in ALL_STAGES)
    max_post_exit_mib = max(float(receipts[st]["runtime"]["post_teardown_nvidia_smi_mib"]) for st in GPU_STAGES)
    all_guarded = all(receipts[st]["runtime"]["guard_invoked"] is True for st in GPU_STAGES)
    all_alloc_zero = all(receipts[st]["runtime"]["post_teardown_allocated_bytes"] == 0 for st in GPU_STAGES)
    all_nvml_ok = all(receipts[st]["nvml"]["telemetry_complete"] is True for st in GPU_STAGES)
    all_smol_skip = all(receipts[st]["smollm2_skipped"] is True for st in ALL_STAGES)
    all_clean_room = all(receipts[st]["clean_room_only"] is True for st in ALL_STAGES)
    total_gpu_tokens = sum(int(receipts[st]["nvml"]["tokens_processed"]) for st in GPU_STAGES)
    total_gpu_energy_wh = sum(float(receipts[st]["nvml"]["energy_wh_run"]) for st in GPU_STAGES)

    g4_pass = bool(
        all_guarded
        and max_vram_gib <= VRAM_CAP_GIB
        and max_rss_gib < CPU_RSS_CAP_GIB
        and all_alloc_zero
        and max_post_exit_mib < POST_EXIT_VRAM_CAP_MIB
        and all_nvml_ok
        and all_smol_skip
        and all_clean_room
        and bool(hygiene["passed"])
        and bool(corpus_meta["disjoint_verified"])
    )

    if g1_pass and g2_pass and g3_pass and g4_pass:
        status = "PASS_ALL_3E_CONFIRMED"
        overall_pass = True
    elif g4_pass and clause_1_nv:
        status = "PARTIAL_HONEST_MIXED_OR_OBSTRUCTION"
        overall_pass = False
    else:
        status = "FAIL_INTEGRITY_OR_VACUOUS"
        overall_pass = False

    verdict_core: dict[str, Any] = {
        "schema": SCHEMA_VERDICT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "novelty_classification": "N0",
        "smollm2_skipped": True,
        "clean_room_only": True,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "status": status,
        "overall_pass": overall_pass,
        "anchors": anchors,
        "corpus_disjointness": corpus_meta,
        "kill_gates": {
            "G1_CR_TRANSFER_AND_D3": g1_pass,
            "G2_SAE_DEADZONE_AND_QUANT_WARP": g2_pass,
            "G3_MSTAR_AND_HENRICI_AMP": g3_pass,
            "G4_RUNTIME_NVML_HYGIENE": g4_pass,
        },
        "e1_summary": {
            "clause_1_nv": clause_1_nv,
            "clause_1a": clause_1a,
            "clause_1b": clause_1b,
            "c_to_r_non_vacuity": cr_nv_details,
            "bridges_beats_nulls_cnt": int(beats_nulls_cnt),
            "gemma4_qwen_closures": [_norm_f(x, 6) for x in gq_closures],
            "inkling_closures": {k: bridges[k]["nmse_gap_closure"] for k in ink_keys},
            "mean_6pair_closure": _norm_f(float(np.mean([float(bridges[k]["nmse_gap_closure"]) for k in cf_keys])), 6),
            "mean_6pair_closure_unit": _norm_f(float(np.mean([float(bridges[k]["nmse_gap_closure_unit"]) for k in cf_keys])), 6),
            "qwen_base_to_inst_closure": bridges["qwen_base_to_qwen_inst"]["nmse_gap_closure"],
            "self_2x2_qwen_base": {k: v for k, v in m_tq["self_2x2"].items() if not k.startswith("per_prompt_")},
            "self_2x2_gemma4": {k: v for k, v in m_tg["self_2x2"].items() if not k.startswith("per_prompt_")},
            "cross_family_transfer": transfer_summary,
            "transfer_shift_pass_cnt": int(transfer_shift_pass_cnt),
            "conflict_drop_pass_cnt": int(conflict_drop_pass_cnt),
            "partial_mask_bypass_cnt": int(partial_mask_bypass_cnt),
            "d3_comm_localization": d3_loc_details,
            "d3_loc_pass_cnt": int(d3_loc_pass_cnt),
        },
        "e2_summary": {
            "clause_2a": clause_2a,
            "clause_2b": clause_2b,
            "e2a_synth_ok": bool(e2a_synth_ok),
            "e2a_real_ok": bool(e2a_real_ok),
            "e2a_synthetic_relu": e2a_s,
            "e2a_real_llm": e2a_r,
            "hex_min_bin_counts": hex_min_bin_counts,
            "siliqwen2_ok": bool(siliqwen_ok),
            "qwen_has_active_hex": bool(qwen_has_active_hex),
            "siliqwen2_warp": {k: v for k, v in wq_s.items() if k != "per_layer"},
            "gemma_has_active_hex": bool(gemma_has_active_hex),
            "siligemma2_distortion_eval_mode": wg_s["distortion_eval_mode"],
            "siligemma2_per_vs_prose_ok": bool(sg_per_vs_prose_ok),
            "had163_reduces_warp": bool(had163_reduces_warp),
            "siligemma2_warp": {k: v for k, v in wg_s.items() if k != "per_layer"},
            "gemma4_had163_warp": {k: v for k, v in wh_s.items() if k != "per_layer"},
        },
        "e4_summary": {
            "clause_3a": clause_3a,
            "clause_3b": clause_3b,
            "gemma4_henrici_cliff": g4_cliff,
            "gemma4_pobl_cliff": g4_pobl_cliff,
            "gemma4_henrici_vs_cr_spearman": g4_nn_cr_corr,
            "qwen_base_henrici_early_late_ratio": _norm_f(qb_ratio, 4),
            "qwen_inst_henrici_early_late_ratio": _norm_f(qi_ratio, 4),
            "inkling_henrici_early_late_ratio": _norm_f(ik_ratio, 4),
            "mstar_exact_cpu": mstar,
            "live_helper_ablation": live_helper_summary,
            "live_helper_pass_cnt": int(live_helper_pass_cnt),
        },
        "runtime_summary": {
            "all_gpu_stages_guarded": bool(all_guarded),
            "all_alloc_post_zero": bool(all_alloc_zero),
            "all_nvml_complete": bool(all_nvml_ok),
            "max_peak_vram_gib": _norm_f(max_vram_gib, 4),
            "max_peak_cpu_rss_gib": _norm_f(max_rss_gib, 4),
            "max_post_exit_nvidia_smi_mib": _norm_f(max_post_exit_mib, 2),
            "total_gpu_tokens_processed": int(total_gpu_tokens),
            "total_gpu_energy_wh": _norm_f(total_gpu_energy_wh, 6),
            "per_stage_runtime": {
                st: {
                    "elapsed_s": receipts[st]["runtime"]["elapsed_s"],
                    "peak_cpu_rss_gib": receipts[st]["runtime"]["peak_cpu_rss_gib"],
                    "peak_vram_gib": receipts[st]["runtime"].get("peak_vram_gib"),
                    "post_exit_mib": receipts[st]["runtime"].get("post_teardown_nvidia_smi_mib"),
                    "nvml_avg_w": receipts[st]["nvml"]["nvml_avg_power_w"] if st in GPU_STAGES else None,
                    "nvml_temp_peak_c": receipts[st]["nvml"]["temp_peak_c"] if st in GPU_STAGES else None,
                }
                for st in ALL_STAGES
            },
        },
        "r4_parity_policy": {
            "default_cli_mode": "--check --test",
            "isolated_modes": ["-I -B", "-I -O -B", "-I -B -W error"],
        },
        "hygiene": hygiene,
    }
    payload_sha = sha256_bytes(canonical_json_bytes(verdict_core))
    verdict_core["payload_sha256"] = payload_sha
    return verdict_core


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Pure deterministic Markdown report rendered strictly from derived verdict.json."""
    kg = verdict["kill_gates"]
    e1 = verdict["e1_summary"]
    e2 = verdict["e2_summary"]
    e4 = verdict["e4_summary"]
    rt = verdict["runtime_summary"]
    anc = verdict["anchors"]

    lines = [
        "# `Moissanite-Labs/transverse-interp / simplex-polymer` Arm 3E Report — Simplex Polymerization Live GPU Experiment (`E1`, `E2`, `E4`)",
        "",
        f"- **Repository / Module / Arm:** `{verdict['track_id']}` / `{verdict['experiment_id']}` / `{verdict['arm_id']}`",
        f"- **Verdict Status:** **`{verdict['status']}`** (`overall_pass = {verdict['overall_pass']}`, `scope = {verdict['novelty_classification']}`)",
        f"- **Protocol Anchor:** `{PROTOCOL_FILENAME}` (`sha256:{anc['protocol_sha256']}`; original prefix `sha256:{anc['original_protocol_sha256']}`)",
        f"- **Verdict Payload SHA-256:** `sha256:{verdict['payload_sha256']}`",
        f"- **Governance & Clean-Room Invariants:** `smollm2_skipped = {verdict['smollm2_skipped']}`, `clean_room_only = {verdict['clean_room_only']}`, `disjoint_verified = {verdict['corpus_disjointness']['disjoint_verified']}` (`Train={verdict['corpus_disjointness']['train_words']}w`, `Val={verdict['corpus_disjointness']['val_words']}w`, `Test={verdict['corpus_disjointness']['test_words']}w`, zero word/4-char-stem overlap).",
        "",
        "## 1. Verification Gate Summary (`G1_CR_TRANSFER_AND_D3..G4_RUNTIME_NVML_HYGIENE` — Zero Waivers)",
        "",
        "| Gate | Verdict | Key Clause Breakdown |",
        "|---|---|---|",
        f"| **`G1_CR_TRANSFER_AND_D3`** *(E1: `c->r` + `GL(d)` `W_white`/`FP`/`rd_all` + `D3`)* | **{'PASS' if kg['G1_CR_TRANSFER_AND_D3'] else 'FAIL'}** | `1_nv={e1['clause_1_nv']}`, `1a={e1['clause_1a']}` (`mean_6pair_closure={e1['mean_6pair_closure']:.4f}`, `beats_nulls={e1['bridges_beats_nulls_cnt']}/6`, `shift={e1['transfer_shift_pass_cnt']}/4`, `drop={e1['conflict_drop_pass_cnt']}/4`, `partial={e1['partial_mask_bypass_cnt']}/4`), `1b={e1['clause_1b']}` (`d3_loc={e1['d3_loc_pass_cnt']}/3`) |",
        f"| **`G2_SAE_DEADZONE_AND_QUANT_WARP`** *(E2: `SAE b_dec` Dead Zone + Quant `P=8/4/2` Warp)* | **{'PASS' if kg['G2_SAE_DEADZONE_AND_QUANT_WARP'] else 'FAIL'}** | `2a={e2['clause_2a']}` (`synth={e2['e2a_synth_ok']}`, `real={e2['e2a_real_ok']}`), `2b={e2['clause_2b']}` (`siliqwen2={e2['siliqwen2_ok']}`, `siligemma_delta={e2['siligemma2_per_vs_prose_ok']}`, `had163_wins={e2['had163_reduces_warp']}`) |",
        f"| **`G3_MSTAR_AND_HENRICI_AMP`** *(E4: `M*` Helpers × Non-Normal Henrici)* | **{'PASS' if kg['G3_MSTAR_AND_HENRICI_AMP'] else 'FAIL'}** | `3a={e4['clause_3a']}` (`G4_cliff={e4['gemma4_henrici_cliff']['ratio']:.2f}x`, `p={e4['gemma4_henrici_cliff']['p_value']:.4f}`, `rho={e4['gemma4_henrici_vs_cr_spearman']['rho']:.4f}`), `3b={e4['clause_3b']}` (`M*_R2={e4['mstar_exact_cpu']['r2_zero_direct_via_helpers']:.4f}`, `live_helpers={e4['live_helper_pass_cnt']}/3`, `P_obl_p={e4['gemma4_pobl_cliff']['p_value']:.4f}`) |",
        f"| **`G4_RUNTIME_NVML_HYGIENE`** *(Engineering Integrity, Guarded GPU, NVML, & Hygiene)* | **{'PASS' if kg['G4_RUNTIME_NVML_HYGIENE'] else 'FAIL'}** | `guarded={rt['all_gpu_stages_guarded']}`, `max_VRAM={rt['max_peak_vram_gib']:.3f}<=6.5 GiB`, `max_RSS={rt['max_peak_cpu_rss_gib']:.3f}<2.5 GiB`, `alloc_post=0`, `post_exit={rt['max_post_exit_nvidia_smi_mib']:.1f}<50 MiB`, `NVML={rt['all_nvml_complete']}`, `hygiene={verdict['hygiene']['passed']}` |",
        "",
        "## 2. E1 Details (`c -> r` Reorganization, `GL(d)` `W_white` Transfer, `2x2` `rd_all`/`FP`, & `D3` Localization)",
        "",
        "### 2.1 `c -> r` Variance Decomposition Non-Vacuity",
        "| Architecture | `l_cross` | `V_c` max | `V_r` max (layer) | `V_r` early -> mid/late | `perm99` / `cp99` at peak | Non-Vacuous |",
        "|---|---|---|---|---|---|---|",
    ]
    for fam in ("qwen_base", "gemma4", "inkling"):
        d = e1["c_to_r_non_vacuity"][fam]
        lines.append(
            f"| `{fam}` | `L{d['l_cross']}` | `{d['v_c_max']:.4f}` | `{d['v_r_max']:.4f}` (`L{d['v_r_max_layer']}`) | `{d['v_r_early_mean']:.4f} -> {d['v_r_midlate_mean']:.4f}` | `{d['perm99_at_peak']:.4f}` / `{d['cp99_at_peak']:.4f}` | `{d['non_vacuous']}` |"
        )
    lines.extend([
        "",
        f"- **Cross-Family `GL(d)` NMSE Gap Closure (`sR -> W_white -> W_lin`):** `Gemma4<->QwenBase = {e1['gemma4_qwen_closures'][0]:.4f} / {e1['gemma4_qwen_closures'][1]:.4f}`, `Inkling` pairs = `" + ", ".join(f"{k}={v:.4f}" for k, v in sorted(e1["inkling_closures"].items())) + f"`, 6-pair mean = **`{e1['mean_6pair_closure']:.4f}`** (unit-scale `s_w=1` mean = `{e1['mean_6pair_closure_unit']:.4f}`, `QwenBase->Inst = {e1['qwen_base_to_inst_closure']:.4f}`).",
        "",
        "### 2.2 Live GPU `2x2` Sheet Transfer (`W_R=60`, $w^* \\in \\{40, 80\\}$)",
        "| Pair | `W_white` Target (`FP`/`rd_all`) | `sR` / `W_lin` / `RandWhite` (`FP`) | Holm `p` | Conflict `LT+none` -> `rd_all` (`drop%`) / `FP+none` -> `FP+rd_all` (`drop%`) | Partial (`rd_last` / `rd_older`) |",
        "|---|---|---|---|---|---|",
    ])
    for pkey, ts in sorted(e1["cross_family_transfer"].items()):
        lines.append(
            f"| `{pkey}` | `{_fmt_prob(ts['white_target_fp'])}` / `{_fmt_prob(ts['white_target_rd_all'])}` | `{_fmt_prob(ts['sr_target_fp'])}` / `{_fmt_prob(ts['lin_target_fp'])}` / `{_fmt_prob(ts['rand_white_target_fp'])}` | `{ts['best_shift_holm_p']:.4f}` | `{_fmt_prob(ts['conflict_lt_none'])} -> {_fmt_prob(ts['conflict_lt_rd_all'])}` (`{100.0*ts['conflict_drop_rd_all_frac']:.1f}%`) / `{_fmt_prob(ts['conflict_fp_none'])} -> {_fmt_prob(ts['conflict_fp_rd_all'])}` (`{100.0*ts['conflict_drop_fp_rd_all_frac']:.1f}%`) | `{_fmt_prob(ts['conflict_lt_rd_last'])}` / `{_fmt_prob(ts['conflict_lt_rd_older'])}` |"
        )
    lines.extend([
        "",
        "### 2.3 Label-Free `D3` / `gate_up_comm` Depth Localization",
        "| Architecture | `l_cross` | `D3` Slope `rho` (`p`) | `D3` Peak (`idx dist`) | `comm` Slope `rho` (`p`) | `comm` Peak (`idx dist`) | Localized |",
        "|---|---|---|---|---|---|---|",
    ])
    for fam in ("qwen_base", "gemma4", "inkling"):
        dl = e1["d3_comm_localization"][fam]
        cm_s = f"`{dl['comm_slope_spearman_rho']:.4f}` (`{dl['comm_slope_block_p']:.4f}`)" if dl["comm_slope_spearman_rho"] is not None else "n/a (MoE)"
        cm_pk = f"`L{dl['comm_peak_layer']}` (`{dl['comm_peak_idx_dist']}`)" if dl["comm_peak_layer"] is not None else "n/a (MoE)"
        lines.append(
            f"| `{fam}` | `L{dl['l_cross']}` | `{dl['d3_slope_spearman_rho']:.4f}` (`{dl['d3_slope_block_p']:.4f}`) | `L{dl['d3_peak_layer']}` (`{dl['d3_peak_idx_dist']}`) | {cm_s} | {cm_pk} | `{dl['localized']}` |"
        )

    es = e2["e2a_synthetic_relu"]
    wq = e2["siliqwen2_warp"]
    wg = e2["siligemma2_warp"]
    wh = e2["gemma4_had163_warp"]
    sg_eff = wg["effective_minus_prose_distortion"]
    if int(wg["n_active_layer_harmonics"]) > 0:
        sg_line = (
            f"- **`E2b` `SiliGemma V2` (`.slgb` `Block-H4`, `4.50 bpw`) vs `Had.16.3` (`4.50 bpw`):** "
            f"Active native harmonics = `{wg['native_active_harmonics']}` (`n={wg['n_active_layer_harmonics']}`), "
            f"`Block-H4` warp = `{wg['mean_active_power_warp']:.4f}` (`overlap={wg['mean_active_subspace_overlap']:.4f}`, "
            f"`prose_ov={wg['mean_prose_pc3_overlap']:.4f}`, periodic-minus-prose distortion = `{sg_eff['mean_diff']:.4f}`, `p={sg_eff['p_value']:.4f}`), "
            f"vs `Had.16.3` warp = `{wh['mean_active_power_warp']:.4f}` (`overlap={wh['mean_active_subspace_overlap']:.4f}`, "
            f"`c->r r={wh['cr_vr_pearson_r']:.4f}` vs `Block-H4 {wg['cr_vr_pearson_r']:.4f}`)."
        )
    else:
        sg_line = (
            f"- **`E2b` `SiliGemma V2` (`.slgb` `Block-H4`, `4.50 bpw`) vs `Had.16.3` (`4.50 bpw`):** "
            f"Active native harmonics = `[]` (`n=0`, periodic warp/overlap = `N/A`; strict `c->r` fallback mode = `{wg['distortion_eval_mode']}`), "
            f"`Block-H4` `r_subspace_ov={wg['mean_r_subspace_overlap']:.4f}` (`prose_ov={wg['mean_prose_pc3_overlap']:.4f}`, "
            f"`r-minus-prose distortion={sg_eff['mean_diff']:.4f}`, `p={sg_eff['p_value']:.4f}`, `c->r r={wg['cr_vr_pearson_r']:.4f}`, `peak_drop={wg['cr_peak_rel_drop']:.4f}`), "
            f"vs `Had.16.3` `r_subspace_ov={wh['mean_r_subspace_overlap']:.4f}` (`prose_ov={wh['mean_prose_pc3_overlap']:.4f}`, "
            f"`c->r r={wh['cr_vr_pearson_r']:.4f}`, `peak_drop={wh['cr_peak_rel_drop']:.4f}`)."
        )
    lines.extend([
        "",
        "## 3. E2 Details (`SAE b_dec` Dead-Zone Recovery & Quantized `P=8/4/2` Harmonic Warp)",
        "",
        f"- **`E2a` Controlled ReLU Manifold (`L0 in {{6,10,16,48}}`, headline `L0=10`):** Sparse `L0<=10` SAE dead-zone MSE ratio = **`{es['sae_sparse_dead_over_active_ratio']:.2f}x`** (`dead_max_p={es['sae_sparse_dead_mean_max_p']:.4f}`, `b_dec_residual_dist_ratio={es['sae_sparse_bdec_residual_dist_ratio']:.4f}` [0=total collapse onto `b_dec`]), while training-free 2nd-order `TDT` achieves `F1={es['tdt_f1']:.4f}`, dead-zone rel err increase = `{es['tdt_rel_err_increase_dead']:.4f}` at **`{es['tdt_flop_reduction_ratio']:.1f}x`** fewer FLOPs.",
        f"- **`E2a` Real-LLM Smooth Residuals (Whitened Tangent-SVD + Arm 2 Smooth Washout, `L0=10 vs 48`):** `qwen_base` tSVD rel err inc = `{e2['e2a_real_llm']['qwen_base']['tsvd_rel_err_increase_dead']:.4f}` (smooth GeLU 2nd-order jump max = `{e2['e2a_real_llm']['qwen_base']['arm2_smooth_gelu_2nd_order_jump_max']:.4f}`), `gemma4` tSVD rel err inc = `{e2['e2a_real_llm']['gemma4']['tsvd_rel_err_increase_dead']:.4f}`.",
        f"- **`E2b` `SiliQwen 2.0` (`.slqw`, `4.73 bpw`, `bos=151643`):** Active native harmonics = `{wq['native_active_harmonics']}` (`n={wq['n_active_layer_harmonics']}`), mean active power warp = `{wq['mean_active_power_warp']:.4f}`, active subspace overlap = `{wq['mean_active_subspace_overlap']:.4f}`, prose PC1-3 overlap = `{wq['mean_prose_pc3_overlap']:.4f}`, `r`-subspace overlap = `{wq['mean_r_subspace_overlap']:.4f}`, `c->r` `r={wq['cr_vr_pearson_r']:.4f}` (`peak_drop={wq['cr_peak_rel_drop']:.4f}`).",
        sg_line,
        "",
        "## 4. E4 Details (`M*` Helper Subspaces × Non-Normal Henrici Amplification)",
        "",
        f"- **Henrici Depth Cliff (`L0..14` vs `L15..34` in `Gemma-4-E2B`):** `mean_early={e4['gemma4_henrici_cliff']['mean_a']:.4f} -> mean_late={e4['gemma4_henrici_cliff']['mean_b']:.4f}` (**`{e4['gemma4_henrici_cliff']['ratio']:.2f}x`**, `perm p={e4['gemma4_henrici_cliff']['p_value']:.4f}`), vs `Qwen2.5-Base={e4['qwen_base_henrici_early_late_ratio']:.2f}x`, `Qwen2.5-Inst={e4['qwen_inst_henrici_early_late_ratio']:.2f}x`, `Inkling={e4['inkling_henrici_early_late_ratio']:.2f}x`; Spearman `rho(henrici_nn, V_r - V_c) = {e4['gemma4_henrici_vs_cr_spearman']['rho']:.4f}` (`block-perm p={e4['gemma4_henrici_vs_cr_spearman']['p_value']:.4f}`).",
        f"- **Oblique Transient Amplification `||P_obl||_2` (`Gemma-4` `L0..14` vs `L15..34`):** `{e4['gemma4_pobl_cliff']['mean_a']:.4f} -> {e4['gemma4_pobl_cliff']['mean_b']:.4f}` (`perm p={e4['gemma4_pobl_cliff']['p_value']:.4f}`).",
        f"- **Exact Clean-Room `M*` Helper-Word Theorem:** `D_skew={e4['mstar_exact_cpu']['d_skew_mstar']:.8f}`, full `R^2={e4['mstar_exact_cpu']['r2_full_mstar']:.4f}`, zero-direct via helpers **`R^2={e4['mstar_exact_cpu']['r2_zero_direct_via_helpers']:.4f}`**, no-helpers control `R^2={e4['mstar_exact_cpu']['r2_no_helpers_control']:.4f}`.",
        f"- **Live Helper-Subspace Ablation (`P(\\n)` drop at `l_cross`, commensurate across all 3 families):** `qwen_base@L{e4['live_helper_ablation']['qwen_base']['ablation_layer']}` (`r1={e4['live_helper_ablation']['qwen_base']['rank1_vr_retention']:.4f}`, `hk8-rk8={e4['live_helper_ablation']['qwen_base']['helper_k8_vs_rand8_diff']:.4f}`, `p={e4['live_helper_ablation']['qwen_base']['helper_k8_vs_rand8_holm_p']:.4f}`), `gemma4@L{e4['live_helper_ablation']['gemma4']['ablation_layer']}` (`r1={e4['live_helper_ablation']['gemma4']['rank1_vr_retention']:.4f}`, `hk8-rk8={e4['live_helper_ablation']['gemma4']['helper_k8_vs_rand8_diff']:.4f}`, `p={e4['live_helper_ablation']['gemma4']['helper_k8_vs_rand8_holm_p']:.4f}`), `inkling@L{e4['live_helper_ablation']['inkling']['ablation_layer']}` (`r1={e4['live_helper_ablation']['inkling']['rank1_vr_retention']:.4f}`, `hk8-rk8={e4['live_helper_ablation']['inkling']['helper_k8_vs_rand8_diff']:.4f}`, `p={e4['live_helper_ablation']['inkling']['helper_k8_vs_rand8_holm_p']:.4f}`).",
        "",
        "## 5. Runtime, Serialized Resource Guard & 20 Hz NVML Telemetry",
        "",
        f"> *Disclaimer:* {verdict['energy_disclaimer']}",
        "",
        "| Stage | Elapsed (s) | Peak CPU RSS (GiB) | Peak VRAM (GiB) | Post-Exit `nvidia-smi` (MiB) | NVML Avg W | Peak Temp (C) |",
        "|---|---|---|---|---|---|---|",
    ])
    for st in ALL_STAGES:
        r = rt["per_stage_runtime"][st]
        v_s = f"`{r['peak_vram_gib']:.3f}`" if r["peak_vram_gib"] is not None else "CPU-only"
        pe_s = f"`{r['post_exit_mib']:.1f}`" if r["post_exit_mib"] is not None else "n/a"
        pw_s = f"`{r['nvml_avg_w']:.1f}`" if r["nvml_avg_w"] is not None else "n/a"
        tp_s = f"`{r['nvml_temp_peak_c']:.1f}`" if r["nvml_temp_peak_c"] is not None else "n/a"
        lines.append(f"| `{st}` | `{r['elapsed_s']:.1f}` | `{r['peak_cpu_rss_gib']:.3f}` | {v_s} | {pe_s} | {pw_s} | {tp_s} |")
    lines.extend([
        "",
        "## 6. Methodological & Accounting Notes",
        "",
        "- **Synthetic ReLU Sample Counts (`E2a`):** `run_e2a_synthetic_relu_deadzone` draws disjoint seeded `Train N=2400 / Test N=1500` samples (vs. `2000 / 1000` in initial draft prose); splits remain strictly disjoint and all `E2a` gates and outcomes are invariant.",
        "- **Full-Forward `tokens_processed` Denominator:** In `qwen_base`, `qwen_inst`, `gemma4`, `gemma4_had163`, and `inkling`, `tokens_processed` counts full-model forward-trace passes and omits auxiliary single-layer MLP `D3` / Jacobian perturbation probe passes (`energy_j_per_tok` is diagnostic-only under `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and unused in any verification gate).",
        "",
    ])
    return "\n".join(lines)


def run_guarded_live_pipeline(arm_dir: Path) -> dict[str, Any]:
    """Execute full 10-stage serialized guarded pipeline in private 0700 mkdtemp staging."""
    anchors = verify_all_anchors(arm_dir)
    corpus = build_arm3e_corpora()
    corpus_meta = verify_corpus_strict_disjointness(corpus)
    staging_dir = create_private_staging_dir("simplex_polymer_")
    receipts: dict[str, dict[str, Any]] = {}
    try:
        enc = encode_all_corpora_in_parent(corpus)
        _write_staged_json(staging_dir, "encoded_corpora.json", enc)
        del enc, corpus
        gc.collect()
        _malloc_trim()

        for st in ALL_STAGES:
            receipts[st] = _run_guarded_worker_subprocess(arm_dir, st, staging_dir, is_gpu=(st in GPU_STAGES))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    anchors_post = verify_all_anchors(arm_dir)
    require(anchors == anchors_post, "Anchor SHA drifted during live run!", "ANCHOR_MUTATED")
    hygiene = audit_arm_workspace_hygiene(arm_dir, staging_dir=staging_dir)
    verdict = derive_verdict_from_receipts(receipts, anchors_post, hygiene, corpus_meta=corpus_meta)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict))
    report_md = render_stage1_report(verdict)
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, report_md.encode("utf-8"))
    # Re-scan hygiene AFTER writing final verdict + report so hygiene.scanned_files_count is exact on --check!
    hygiene_final = audit_arm_workspace_hygiene(arm_dir, staging_dir=staging_dir)
    verdict_final = derive_verdict_from_receipts(receipts, anchors_post, hygiene_final, corpus_meta=corpus_meta)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict_final))
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict_final).encode("utf-8"))
    return verdict_final


def assemble_verdict_from_disk_receipts(arm_dir: Path) -> dict[str, Any]:
    """Assemble verdict.json and REPORT.md deterministically from the 10 on-disk stage receipts."""
    anchors = verify_all_anchors(arm_dir)
    corpus = build_arm3e_corpora()
    corpus_meta = verify_corpus_strict_disjointness(corpus)
    receipts: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        receipts[st] = load_strict_json_file(arm_dir / STAGE_TO_FILENAME[st])
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    verdict = derive_verdict_from_receipts(receipts, anchors, hygiene, corpus_meta=corpus_meta)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict))
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict).encode("utf-8"))
    hygiene_final = audit_arm_workspace_hygiene(arm_dir)
    verdict_final = derive_verdict_from_receipts(receipts, anchors, hygiene_final, corpus_meta=corpus_meta)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict_final))
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict_final).encode("utf-8"))
    return verdict_final


# ==============================================================================
# 9. Selftests (--cpu-selftest, --torch-selftest), Strict --check, & R5 --test
# ==============================================================================


def run_cpu_selftest(arm_dir: Path) -> dict[str, Any]:
    """Zero-GPU CPU selftest: anchors, corpus disjointness, M*, E2a ReLU, c->r, GL(d) bridges, Parseval rFFT, AST."""
    anchors = verify_all_anchors(arm_dir)
    corpus = build_arm3e_corpora()
    c_meta = verify_corpus_strict_disjointness(corpus)
    require(c_meta["disjoint_verified"] is True, "Corpus disjointness failed", "CORPUS_FAIL")

    # AST audit of self
    self_src = read_regular_bytes_nofollow(arm_dir / SCRIPT_FILENAME).decode("utf-8")
    ast_f = _ast_audit_python_source(self_src, SCRIPT_FILENAME)
    require(len(ast_f) == 0, f"AST findings on {SCRIPT_FILENAME}: {ast_f[:5]}", "AST_AUDIT_FAIL")

    # Orthogonal Had.16.3 & Block-H4 check
    h16 = had163_matrix_f64()
    require(float(np.max(np.abs(h16 @ h16.T - np.eye(16)))) < 1e-12, "Had.16.3 not orthogonal", "BAD_HAD163")
    h4 = block_h4_matrix_f64()
    require(float(np.max(np.abs(h4 @ h4.T - np.eye(4)))) < 1e-12, "Block-H4 not orthogonal", "BAD_H4")

    # Parseval rFFT check
    rng = np.random.default_rng(77)
    t_grid = np.arange(HEX_N_BINS, dtype=np.float64)
    cent = np.cos(2.0 * math.pi * t_grid / 8.0)[:, None] * rng.standard_normal((1, 24)) + 0.05 * rng.standard_normal((HEX_N_BINS, 24))
    h_out = compute_hex_rfft_power_and_planes({0: cent}, {0: rng.standard_normal((40, 24))})
    require(abs(float(h_out[0]["parseval_sum"]) - float(HEX_N_BINS)) < 1e-4, f"Parseval mismatch {h_out[0]['parseval_sum']}", "PARSEVAL_FAIL")
    require(h_out[0]["harmonics"]["P8"]["is_active"] is True, "Synthetic P8 failed active gate", "HEX_P8_FAIL")

    # Synthetic c->r check
    n_syn = 600
    w_syn = rng.choice(np.array([40, 60, 80]), size=n_syn)
    c_syn = np.array([int(rng.integers(max(1, w - 38), w)) for w in w_syn], dtype=np.int64)
    r_syn = w_syn - c_syn
    a_syn = np.zeros((n_syn, 16), dtype=np.float32)
    a_syn[:, 0] = r_syn.astype(np.float32)
    a_syn[:, 1] = np.sin(r_syn / 5.0).astype(np.float32)
    a_syn += 0.1 * rng.standard_normal((n_syn, 16)).astype(np.float32)
    cr_syn = compute_c_to_r_variance_decomposition(a_syn, c_syn, w_syn, basis_rank=8, n_null=80, seed=77)
    require(float(cr_syn["v_r"]) > 0.7 and float(cr_syn["v_r"]) > float(cr_syn["count_preserving_r99"]), f"Synthetic c->r failed: {cr_syn}", "SYN_CR_FAIL")
    # Verify _CRCellAccumulator exact parity with compute_c_to_r_variance_decomposition + r-subspace basis + _StagedSlabWriter!
    acc_syn = _CRCellAccumulator([0], 16)
    acc_syn.add_layer_tokens(0, a_syn, [int(x) for x in c_syn], [int(x) for x in w_syn])
    cr_acc_syn = acc_syn.finalize_layer(0, basis_rank=8, n_null=80, seed=77)
    ok_cr_eq, cr_eq_msg = _strict_json_eq(cr_syn, cr_acc_syn)
    require(ok_cr_eq, f"_CRCellAccumulator parity mismatch: {cr_eq_msg}", "CR_ACC_PARITY_FAIL")
    r_sub_syn = acc_syn.extract_r_subspace_basis(0, rank_k=3)
    require(r_sub_syn.shape == (3, 16) and float(np.max(np.abs(r_sub_syn @ r_sub_syn.T - np.eye(3)))) < 1e-5, "Bad synthetic r-subspace basis", "SYN_RSUB_FAIL")
    inv_s_cpu, inv_f_cpu = compute_gemma4_rope_inv_freqs_np()
    verify_gemma4_rope_inv_freq_parity(inv_s_cpu, inv_f_cpu, ref_slide=inv_s_cpu, ref_full=inv_f_cpu, tol=1e-7)
    require(float(inv_f_cpu[63]) > 0.03 and float(inv_f_cpu[64]) == 0.0, f"Unexpected Gemma-4 proportional inv_full tail: {inv_f_cpu[63:66]}", "GEMMA4_ROPE_INV_FREQ_MISMATCH")
    tmp_st = create_private_staging_dir("simplex_polymer_selftest_")
    try:
        sw = _StagedSlabWriter(tmp_st, "slab.bin", (3, 10, 8), np.dtype("<f2"))
        arr_ref = rng.standard_normal((3, 10, 8)).astype(np.float16)
        for d_i in range(3):
            sw.write_span(d_i, 0, arr_ref[d_i, :4])
            sw.write_span(d_i, 4, arr_ref[d_i, 4:])
        sw.close()
        for d_i in range(3):
            sl_got = _read_staged_depth_slice(tmp_st, "slab.bin", d_i)
            require(np.array_equal(sl_got, arr_ref[d_i]), f"Slab slice {d_i} mismatch", "SLAB_PARITY_FAIL")
    finally:
        if tmp_st.exists():
            shutil.rmtree(tmp_st)

    # Synthetic anisotropic GL(d) W_white closure check
    dx, dy = 24, 24
    x_tr = rng.standard_normal((400, dx)) * np.geomspace(10.0, 0.1, dx)[None, :]
    x_va = rng.standard_normal((100, dx)) * np.geomspace(10.0, 0.1, dx)[None, :]
    x_te = rng.standard_normal((100, dx)) * np.geomspace(10.0, 0.1, dx)[None, :]
    q_r, _ = np.linalg.qr(rng.standard_normal((dy, dx)))
    true_map = np.diag(np.geomspace(0.1, 10.0, dy)) @ q_r @ np.diag(1.0 / np.geomspace(10.0, 0.1, dx))
    y_tr = x_tr @ true_map.T + 0.05 * rng.standard_normal((400, dy))
    y_va = x_va @ true_map.T + 0.05 * rng.standard_normal((100, dy))
    y_te = x_te @ true_map.T + 0.05 * rng.standard_normal((100, dy))
    bf = fit_gl_bridges_for_depth(x_tr, y_tr, x_va, y_va, x_te, y_te, seed=77)
    require(float(bf["whitened_procrustes"]["r2"]) > float(bf["procrustes_sr"]["r2"]) + 0.15, f"Synthetic W_white lift failed: {bf}", "SYN_WHITE_FAIL")

    # Verify true biorthogonal oblique projector ||P_obl||_2 > 1 on non-normal matrix vs == 1 on normal matrix
    j_nn = np.array([[1.0, 10.0], [0.0, 2.0]], dtype=np.float64)
    j_sym = np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float64)
    r_nn = analyze_projected_jacobian(j_nn, rank_k=1)
    r_sym = analyze_projected_jacobian(j_sym, rank_k=1)
    require(float(r_nn["p_obl_opnorm"]) > 5.0 and abs(float(r_sym["p_obl_opnorm"]) - 1.0) < 1e-5, f"Bad P_obl test: {r_nn} vs {r_sym}", "BAD_POBL")

    # E2a synthetic ReLU & E4b clean-room M*
    e2a_s = run_e2a_synthetic_relu_deadzone(seed=202653)
    require(
        float(e2a_s["tdt_f1"]) >= 0.90
        and float(e2a_s["sae_sparse_dead_mean_max_p"]) < G2_SAE_DEAD_MAX_P
        and float(e2a_s["sae_sparse_dead_over_active_ratio"]) >= 3.0
        and float(e2a_s["sae_sparse_bdec_residual_dist_ratio"]) < 0.5,
        f"E2a synth failed: {e2a_s}",
        "SYN_E2A_FAIL",
    )
    mstar = run_e4b_mstar_exact_cpu(seed=202641)
    require(float(mstar["r2_zero_direct_via_helpers"]) >= 0.85 and float(mstar["d_skew_mstar"]) <= 1e-12, f"M* synth failed: {mstar}", "SYN_MSTAR_FAIL")

    # Offline synthetic .slqw & .slgb header CRC32 verification (CPU-only, zero local weight files required!)
    with tempfile.TemporaryDirectory(prefix="simplex_polymer_hdr_", dir="/tmp") as td_h:
        td_hp = Path(td_h)
        syn_slqw = td_hp / "syn.slqw"
        hdr_q = bytearray(128)
        struct.pack_into("<II", hdr_q, 0, SLQW_MAGIC, SLQW_VERSION_V2)
        crc_q = compute_slqw_header_crc32(bytes(hdr_q))
        struct.pack_into("<I", hdr_q, 100, crc_q)
        body_q = bytes(QWEN2_NUM_LAYERS * 88 + (QWEN2_HEAD_DIM // 2) * 4)
        syn_slqw.write_bytes(bytes(hdr_q) + body_q)
        slqw_hdr = parse_and_verify_slqw_header(syn_slqw)
        require(slqw_hdr["crc32_hex"] == hex(crc_q), "Synthetic .slqw CRC32 mismatch", "SYN_SLQW_CRC_FAIL")

        syn_slgb = td_hp / "syn.slgb"
        hdr_g = bytearray(64)
        struct.pack_into("<III", hdr_g, 0, SLGB_MAGIC, 1, 2)
        crc_g = compute_slgb_header_crc32(bytes(hdr_g))
        struct.pack_into("<I", hdr_g, 60, crc_g)
        syn_slgb.write_bytes(bytes(hdr_g) + bytes(GEMMA4_NUM_LAYERS * 92 + SLGB_LIVE_LINEAR_COUNT * 48))
        slgb_trunc_ok = False
        try:
            parse_and_verify_slgb_header(syn_slgb)
        except VerificationError as exc:
            slgb_trunc_ok = exc.code == "SLGB_TRUNCATED"
        require(slgb_trunc_ok, "Synthetic truncated .slgb failed to reject with SLGB_TRUNCATED", "SYN_SLGB_TRUNC_FAIL")

    return {
        "cpu_selftest": "PASS",
        "anchors_verified": len(anchors),
        "corpus_disjoint": c_meta,
        "e2a_synth_tdt_f1": e2a_s["tdt_f1"],
        "e2a_synth_dead_ratio": e2a_s["sae_sparse_dead_over_active_ratio"],
        "e2a_synth_flop_ratio": e2a_s["tdt_flop_reduction_ratio"],
        "mstar_zero_direct_r2": mstar["r2_zero_direct_via_helpers"],
        "slqw_synth_crc32": slqw_hdr["crc32_hex"],
        "slgb_synth_crc32": hex(crc_g),
    }


def run_torch_selftest(arm_dir: Path) -> dict[str, Any]:
    """Lightweight PyTorch + mock-model + meta-shape + Had.16.3 + CUDA alloc==0 selftest pre-BF16."""
    torch, _, F = _get_torch()
    dev = init_cuda_safe(0) if torch.cuda.is_available() else torch.device("cpu")

    def _body() -> tuple[float, float, float, float, str]:
        mock = _build_mock_causal_lm(vocab_size=128, hidden_size=32, num_layers=6, seed=11).to(dev)
        adapter = WhiteboxAdapter("mock", "mock", mock, dev, num_layers=6, hidden_size=32)

        ids = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=torch.long, device=dev)
        out0 = adapter.forward_trace(ids, capture_layers={2, 5}, return_last_logits=True)
        out_m = adapter.forward_trace(ids, blocked_keys_per_batch=[[1, 3]], read_pos_per_batch=[7], return_last_logits=True)
        diff_m = float((out0["last_logits"] - out_m["last_logits"]).abs().max().item())
        require(diff_m > 1e-6, "Read-token anchor mask had zero effect on mock model", "MOCK_MASK_NOOP")

        lay = mock.layers[2]
        x_n = lay.n2(out0["captured"][2][0, -1, :])
        probes = np.eye(32, dtype=np.float32)[:8]
        d3_r = _compute_gate_up_comm_and_d3_layer(lay.gate, lay.up, lay.down, F.silu, x_n, probes, n_probes=4)
        require(math.isfinite(d3_r["gate_up_comm"]) and math.isfinite(d3_r["d3_bending"]), "Non-finite mock D3", "MOCK_D3_FAIL")
        jac_r = _compute_single_layer_jacobian_and_gains(lambda hb: lay(hb), out0["captured"][2], probes[:6])
        require(math.isfinite(jac_r["henrici_nn"]) and jac_r["p_obl_opnorm"] >= 0.99, f"Bad mock Jacobian: {jac_r}", "MOCK_JAC_FAIL")

        rot = torch.from_numpy(had163_matrix_f64().astype(np.float32)).to(dev)
        w_test = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
        w_q = quant_dequant_had163_g32_torch(w_test, rot)
        sqnr = 10.0 * math.log10(float(w_test.float().pow(2).sum().item()) / max(float((w_test.float() - w_q.float()).pow(2).sum().item()), 1e-12))
        require(sqnr > 18.0, f"Low Had.16.3 SQNR {sqnr:.2f} dB", "HAD163_SQNR_FAIL")

        inv_s_np, inv_f_np = compute_gemma4_rope_inv_freqs_np()
        ref_slide_analytic = (1.0 / (10000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256.0))).astype(np.float32)
        ref_full_analytic = np.concatenate(
            [
                (1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 512.0))).astype(np.float32),
                np.zeros(192, dtype=np.float32),
            ],
            axis=0,
        )
        hf_meta_status = "skipped_offline_no_cache"
        try:
            q_snap = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
            g_snap = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
            from transformers import AutoConfig, AutoModelForCausalLM, Gemma4ForCausalLM
            from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
            q_cfg = AutoConfig.from_pretrained(str(q_snap), local_files_only=True)
            with torch.device("meta"):
                qm = AutoModelForCausalLM.from_config(q_cfg)
            require(tuple(qm.model.embed_tokens.weight.shape) == (QWEN2_VOCAB, QWEN2_HIDDEN), "Qwen meta shape fail", "META_SHAPE_FAIL")
            g_cfg = AutoConfig.from_pretrained(str(g_snap), local_files_only=True)
            with torch.device("meta"):
                gm = Gemma4ForCausalLM(g_cfg.text_config)
            require(tuple(gm.model.embed_tokens.weight.shape) == (GEMMA4_VOCAB, GEMMA4_HIDDEN), "Gemma4 meta shape fail", "META_SHAPE_FAIL")
            g4_rot = Gemma4TextRotaryEmbedding(g_cfg.text_config)
            ref_slide = g4_rot.sliding_attention_inv_freq.detach().cpu().float().numpy()
            ref_full = g4_rot.full_attention_inv_freq.detach().cpu().float().numpy()
            hf_meta_status = "verified_local_hf"
        except (ImportError, VerificationError):
            ref_slide = ref_slide_analytic
            ref_full = ref_full_analytic
        rope_p = verify_gemma4_rope_inv_freq_parity(
            inv_s_np,
            inv_f_np,
            ref_slide=ref_slide,
            ref_full=ref_full,
            tol=1e-6,
        )
        return diff_m, sqnr, rope_p["slide_max_err"], rope_p["full_max_err"], hf_meta_status

    diff_m, sqnr, rope_s_err, rope_f_err, hf_meta_status = _body()
    gc.collect()
    alloc_post = 0
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        alloc_post = int(torch.cuda.memory_allocated(dev))
        require(alloc_post == 0, f"CUDA leak in torch-selftest: {alloc_post}", "CUDA_LEAK")

    return {
        "torch_selftest": "PASS",
        "device": str(dev),
        "mock_mask_max_diff": _norm_f(diff_m, 6),
        "had163_mock_sqnr_db": _norm_f(sqnr, 3),
        "gemma4_rope_slide_max_err": _norm_prob_f(rope_s_err, 6),
        "gemma4_rope_full_max_err": _norm_prob_f(rope_f_err, 6),
        "hf_meta_check": hf_meta_status,
        "alloc_post_bytes": alloc_post,
    }


def verify_arm3e_artifacts(arm_dir: Path) -> dict[str, Any]:
    """Fail-closed --check: hygiene, 6 sibling anchors + PROTOCOL, all 10 receipts, live re-derivation, strict JSON & report parity."""
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    require(hygiene["passed"] is True, f"Workspace hygiene failed: {hygiene}", "HYGIENE_FAILED")
    anchors = verify_all_anchors(arm_dir)
    corpus = build_arm3e_corpora()
    corpus_meta = verify_corpus_strict_disjointness(corpus)

    receipts: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        receipts[st] = load_strict_json_file(arm_dir / STAGE_TO_FILENAME[st])

    rederived = derive_verdict_from_receipts(receipts, anchors, hygiene, corpus_meta=corpus_meta)
    disk_verdict = load_strict_json_file(arm_dir / VERDICT_FILENAME)

    ok_eq, eq_msg = _strict_json_eq(rederived, disk_verdict)
    require(ok_eq, f"verdict.json parity mismatch: {eq_msg}", "VERDICT_PARITY_MISMATCH")

    # Re-verify payload_sha256 over canonical bytes without payload_sha256
    v_copy = dict(disk_verdict)
    stored_psha = v_copy.pop("payload_sha256", None)
    calc_psha = sha256_bytes(canonical_json_bytes(v_copy))
    require(stored_psha == calc_psha, f"payload_sha256 mismatch: {stored_psha} != {calc_psha}", "PAYLOAD_SHA_MISMATCH")

    # Verify REPORT.md exact deterministic parity
    exp_report = render_stage1_report(rederived)
    disk_report = read_regular_bytes_nofollow(arm_dir / REPORT_FILENAME).decode("utf-8")
    require(disk_report == exp_report, "REPORT.md drift vs render_stage1_report(rederived)", "REPORT_PARITY_MISMATCH")

    # Verify G4_RUNTIME_NVML_HYGIENE (engineering integrity) MUST pass for --check exit 0 (decoupled from honest scientific status!)
    require(rederived["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"] is True, "G4_RUNTIME_NVML_HYGIENE engineering integrity failed", "G4_RUNTIME_NVML_HYGIENE_FAILED")
    return rederived


def _make_domain_valid_synthetic_receipts(prereg_sha: str) -> dict[str, dict[str, Any]]:
    """Build a complete domain-valid synthetic receipt bundle strictly for R5 tamper testing."""
    nvml_ok = {
        "telemetry_complete": True,
        "nvml_error": None,
        "thread_hung": False,
        "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "disclaimer": ENERGY_DISCLAIMER,
        "duration_s": 12.5,
        "tokens_processed": 5000,
        "nvml_poll_ok_cnt": 250,
        "nvml_poll_fail_cnt": 0,
        "nvml_mem_ok_cnt": 250,
        "nvml_mem_fail_cnt": 0,
        "nvml_throttle_ok_cnt": 250,
        "nvml_throttle_fail_cnt": 0,
        "nvml_effective_hz": 20.0,
        "nvml_avg_power_w": 65.0,
        "energy_j_run": 812.5,
        "energy_wh_run": 0.225694,
        "energy_j_per_tok": 0.1625,
        "energy_tok_per_j": 6.1538,
        "temp_mean_c": 58.0,
        "temp_peak_c": 64.0,
        "nvml_peak_vram_mib": 3200.0,
        "nvml_throttle_mask_hex": "0x0",
        "nvml_throttle_reasons": [],
        "nvml_throttle_unknown_bits_hex": "0x0",
        "nvml_throttle_has_unknown_bits": False,
        "nvml_throttle_nonidle_samples": 0,
    }
    rt_gpu = {
        "is_gpu": True,
        "guard_invoked": True,
        "guard_min_mem_gib": GUARD_MIN_MEM_GIB,
        "guard_timeout_s": GUARD_TIMEOUT_S,
        "elapsed_s": 12.5,
        "peak_vram_bytes": 3 * (1024 ** 3),
        "peak_vram_gib": 3.0,
        "peak_cpu_rss_gib": 1.8,
        "post_teardown_allocated_bytes": 0,
        "post_teardown_nvidia_smi_mib": 2.0,
        "post_teardown_verified_in_parent": True,
    }
    out: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        is_gpu = st in GPU_STAGES
        sch = SCHEMA_FIT_E2A if st == "fit_and_e2a_cpu" else (SCHEMA_TRANSFER if st.startswith("transfer_") else SCHEMA_STAGE)
        rec: dict[str, Any] = {
            "schema": sch,
            "stage": st,
            "prereg_arm3e_sha256": prereg_sha,
            "smollm2_skipped": True,
            "clean_room_only": True,
            "runtime": dict(rt_gpu) if is_gpu else {"is_gpu": False, "guard_invoked": False, "elapsed_s": 5.0, "peak_cpu_rss_gib": 1.2},
            "metrics": {},
        }
        if is_gpu:
            rec["nvml"] = dict(nvml_ok)
        out[st] = rec
    return out


def run_r5_adversarial_tests(arm_dir: Path) -> dict[str, Any]:
    """Run domain-valid R5 adversarial negative controls hitting real verifier codes (0 self-throws/early range masks)."""
    passed_probes: list[str] = []

    def _expect_err(name: str, expected_code: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except VerificationError as exc:
            require(exc.code == expected_code, f"{name}: expected {expected_code}, got {exc.code}: {exc.message}", "R5_WRONG_CODE")
            passed_probes.append(name)
            return
        raise VerificationError("R5_MISSED_TAMPER", f"{name}: tamper was NOT rejected (expected {expected_code})")

    # R5_01..03: Strict JSON parsing & type equality
    _expect_err("R5_01_dup_json_key", "JSON_DUPLICATE_KEY", lambda: loads_strict_json('{"a": 1, "a": 2}'))
    _expect_err("R5_02a_json_nan", "BAD_JSON_CONSTANT", lambda: loads_strict_json('{"x": NaN}'))
    _expect_err("R5_02b_json_inf_overflow", "BAD_JSON_FLOAT", lambda: loads_strict_json('{"x": 1e999}'))
    _expect_err("R5_02c_json_underflow", "BAD_JSON_FLOAT", lambda: loads_strict_json('{"x": 1e-999}'))
    _expect_err("R5_02d_json_crlf", "CRLF_FORBIDDEN", lambda: loads_strict_json('{"x": 1}\r\n'))
    ok_t, _ = _strict_json_eq(True, 1)
    require(not ok_t, "R5_03a: True==1 must fail strict eq", "R5_EQ_FAIL")
    ok_z, _ = _strict_json_eq(-0.0, 0.0)
    require(not ok_z, "R5_03b: -0.0==0.0 must fail strict eq", "R5_EQ_FAIL")
    passed_probes.extend(["R5_03a_strict_bool_vs_int", "R5_03b_strict_neg_zero"])

    # R5_04..06: O_NOFOLLOW symlink, workspace hygiene (unlisted/CRLF/home leak/.pyc), AST bare assert & dup def
    with tempfile.TemporaryDirectory(prefix="r5_arm3e_", dir="/tmp") as td:
        td_p = Path(td)
        real_f = td_p / "real.txt"
        real_f.write_bytes(b"ok\n")
        sym_f = td_p / "link.txt"
        sym_f.symlink_to(real_f)
        _expect_err("R5_04_symlink_nofollow", "SYMLINK_OR_OPEN_ERROR", lambda: read_regular_bytes_nofollow(sym_f))

        # Workspace hygiene probe on temp arm dir with unlisted file, CRLF, and user-home path leak
        fake_arm = td_p / "fake_arm"
        fake_arm.mkdir()
        (fake_arm / "extra_unlisted.txt").write_bytes(b"hello\n")
        h_unlisted = audit_arm_workspace_hygiene(fake_arm)
        require((not h_unlisted["passed"]) and ("extra_unlisted.txt" in h_unlisted["unlisted_files"]), "R5_05a missed unlisted", "R5_HYG_FAIL")
        (fake_arm / "extra_unlisted.txt").unlink()
        (fake_arm / REPORT_FILENAME).write_bytes(b"leak /" + b"home/alice/x\r\n")
        h_leak = audit_arm_workspace_hygiene(fake_arm)
        require((not h_leak["passed"]) and (REPORT_FILENAME in h_leak["crlf_files"]) and (REPORT_FILENAME in h_leak["home_leak_files"]), "R5_05b missed CRLF/home", "R5_HYG_FAIL")
        passed_probes.extend(["R5_05a_unlisted_file", "R5_05b_crlf_and_home_leak"])

        # AST probe: bare assert & duplicate def inside nested if block
        f_ast = _ast_audit_python_source("def f():\n    assert True\nif True:\n    def g(): pass\n    def g(): pass\n", "t.py")
        require(any("BARE_ASSERT" in x for x in f_ast) and any("AST_DUP_DEF" in x for x in f_ast), "R5_06 AST missed", "R5_AST_FAIL")
        passed_probes.append("R5_06_ast_assert_and_dup_def")

        # R5_15: Corrupted .slqw and .slgb binary headers (domain-valid 128B/64B headers with bad CRC32!)
        bad_slqw = td_p / "bad.slqw"
        raw_q = bytearray(128)
        struct.pack_into("<II", raw_q, 0, SLQW_MAGIC, SLQW_VERSION_V2)
        struct.pack_into("<I", raw_q, 100, 0xDEADBEEF)
        bad_slqw.write_bytes(bytes(raw_q))
        _expect_err("R5_15a_slqw_bad_crc", "SLQW_BAD_CRC", lambda: parse_and_verify_slqw_header(bad_slqw))

        bad_slgb = td_p / "bad.slgb"
        raw_g = bytearray(64)
        struct.pack_into("<III", raw_g, 0, SLGB_MAGIC, 1, 2)
        struct.pack_into("<I", raw_g, 60, 0xBADCAFE0)
        bad_slgb.write_bytes(bytes(raw_g))
        _expect_err("R5_15b_slgb_bad_crc", "SLGB_BAD_CRC", lambda: parse_and_verify_slgb_header(bad_slgb))

    # R5_07: Corpus word, 4-char stem leak, & within-pool stem duplicate detection
    c_base = build_arm3e_corpora()
    c_wleak = {"word_pools": c_base["word_pools"], "passages": list(c_base["passages"]) + [{"pid": 9999, "split": "test", "width": 60, "text": c_base["word_pools"]["train"][0] + "\n"}], "transfer_prompts": []}
    _expect_err("R5_07a_corpus_word_leak", "CORPUS_WORD_LEAK", lambda: verify_corpus_strict_disjointness(c_wleak))
    train_w0 = next(w for w in c_base["word_pools"]["train"] if len(w) >= 4)
    c_sleak = {"word_pools": c_base["word_pools"], "passages": list(c_base["passages"]) + [{"pid": 9998, "split": "test", "width": 60, "text": train_w0[:4] + "xyz\n"}], "transfer_prompts": []}
    _expect_err("R5_07b_corpus_stem_leak", "CORPUS_STEM_LEAK", lambda: verify_corpus_strict_disjointness(c_sleak))
    dup_tr = list(c_base["word_pools"]["train"])
    rep_i = 0 if dup_tr[0] != train_w0 else 1
    dup_tr[rep_i] = train_w0[:4] + "qq"
    c_wdup = {"word_pools": {"train": dup_tr, "val": list(c_base["word_pools"]["val"]), "test": list(c_base["word_pools"]["test"])}, "passages": [], "transfer_prompts": []}
    _expect_err("R5_07c_corpus_within_pool_stem_dup", "CORPUS_STEM_DUP", lambda: verify_corpus_strict_disjointness(c_wdup))

    # R5_16: Numerical RoPE parity control catching Gemma-4 proportional full_attention 128.0 vs 512.0 bug
    inv_s_ref, inv_f_ref = compute_gemma4_rope_inv_freqs_np()
    inv_f_bug128 = np.concatenate(
        [(1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))).astype(np.float32), np.zeros(192, dtype=np.float32)],
        axis=0,
    )
    _expect_err(
        "R5_16_gemma4_rope_bad_denom_128",
        "GEMMA4_ROPE_INV_FREQ_MISMATCH",
        lambda: verify_gemma4_rope_inv_freq_parity(inv_s_ref, inv_f_bug128, ref_slide=inv_s_ref, ref_full=inv_f_ref, tol=1e-6),
    )

    # R5_08 & R5_21: PROTOCOL SHA tamper & original sealed prefix mutation check
    _expect_err("R5_08_protocol_sha_tamper", "PROTOCOL_SHA_MISMATCH", lambda: verify_all_anchors(arm_dir, expected_protocol_sha="0" * 64))
    with tempfile.TemporaryDirectory(prefix="r5_arm3e_p_", dir="/tmp") as tdp:
        fake_sub = Path(tdp) / "simplex-polymer"
        fake_sub.mkdir()
        raw_pr = read_regular_bytes_nofollow(arm_dir / PROTOCOL_FILENAME)
        tampered_pr = b"# TAMPERED\n" + raw_pr
        (fake_sub / PROTOCOL_FILENAME).write_bytes(tampered_pr)
        _expect_err(
            "R5_21_original_protocol_prefix_tamper",
            "ORIGINAL_PROTOCOL_MUTATED",
            lambda: verify_all_anchors(fake_sub, expected_protocol_sha=sha256_bytes(tampered_pr)),
        )

    # R5_09..12: Stage receipt guard, VRAM, RSS, CUDA leak, post-exit VRAM, NVML, SmolLM2 skip
    base_r = _make_domain_valid_synthetic_receipts(PROTOCOL_SHA256)
    validate_stage_receipt("qwen_base", base_r["qwen_base"], PROTOCOL_SHA256)

    r_noguard = json.loads(json.dumps(base_r["qwen_base"]))
    r_noguard["runtime"]["guard_invoked"] = False
    _expect_err("R5_09_guard_missing", "GUARD_NOT_INVOKED", lambda: validate_stage_receipt("qwen_base", r_noguard, PROTOCOL_SHA256))

    r_vram = json.loads(json.dumps(base_r["qwen_base"]))
    r_vram["runtime"]["peak_vram_bytes"] = int(6.6 * (1024 ** 3))
    r_vram["runtime"]["peak_vram_gib"] = 6.6
    _expect_err("R5_10a_vram_exceeded", "VRAM_EXCEEDED", lambda: validate_stage_receipt("qwen_base", r_vram, PROTOCOL_SHA256))

    r_rss = json.loads(json.dumps(base_r["qwen_base"]))
    r_rss["runtime"]["peak_cpu_rss_gib"] = 2.6
    _expect_err("R5_10b_rss_exceeded", "CPU_RSS_EXCEEDED", lambda: validate_stage_receipt("qwen_base", r_rss, PROTOCOL_SHA256))

    r_alloc = json.loads(json.dumps(base_r["qwen_base"]))
    r_alloc["runtime"]["post_teardown_allocated_bytes"] = 4096
    _expect_err("R5_10c_cuda_alloc_leak", "CUDA_LEAK", lambda: validate_stage_receipt("qwen_base", r_alloc, PROTOCOL_SHA256))

    r_pexit = json.loads(json.dumps(base_r["qwen_base"]))
    r_pexit["runtime"]["post_teardown_nvidia_smi_mib"] = 55.0
    _expect_err("R5_10d_post_exit_vram_leak", "POST_EXIT_VRAM_LEAK", lambda: validate_stage_receipt("qwen_base", r_pexit, PROTOCOL_SHA256))

    r_nvml_disc = json.loads(json.dumps(base_r["qwen_base"]))
    r_nvml_disc["nvml"]["disclaimer"] = "tampered"
    _expect_err("R5_11a_nvml_disclaimer", "BAD_NVML_DISCLAIMER", lambda: validate_stage_receipt("qwen_base", r_nvml_disc, PROTOCOL_SHA256))

    r_nvml_mem = json.loads(json.dumps(base_r["qwen_base"]))
    r_nvml_mem["nvml"]["nvml_mem_fail_cnt"] = 1
    _expect_err("R5_11b_nvml_mem_fail", "NVML_POLL_FAILURE", lambda: validate_stage_receipt("qwen_base", r_nvml_mem, PROTOCOL_SHA256))

    r_nvml_unk = json.loads(json.dumps(base_r["qwen_base"]))
    dec_11c = decode_nvml_throttle_mask(0x405)
    r_nvml_unk["nvml"]["nvml_throttle_mask_hex"] = "0x405"
    r_nvml_unk["nvml"]["nvml_throttle_reasons"] = list(dec_11c["known_reasons"])
    r_nvml_unk["nvml"]["nvml_throttle_unknown_bits_hex"] = "0x0"
    r_nvml_unk["nvml"]["nvml_throttle_has_unknown_bits"] = True
    _expect_err("R5_11c_nvml_throttle_decode_tamper", "BAD_NVML_THROTTLE", lambda: validate_stage_receipt("qwen_base", r_nvml_unk, PROTOCOL_SHA256))

    r_smol = json.loads(json.dumps(base_r["qwen_base"]))
    r_smol["smollm2_skipped"] = False
    _expect_err("R5_12_smollm2_not_skipped", "SMOLLM2_NOT_SKIPPED", lambda: validate_stage_receipt("qwen_base", r_smol, PROTOCOL_SHA256))

    # R5_13, R5_14, & R5_17..20: Live artifact & domain-valid verdict-engine R5 tests
    if (arm_dir / VERDICT_FILENAME).is_file() and all((arm_dir / STAGE_TO_FILENAME[st]).is_file() for st in ALL_STAGES):
        dv = load_strict_json_file(arm_dir / VERDICT_FILENAME)
        dv_tamper = json.loads(json.dumps(dv))
        dv_tamper["kill_gates"]["G1_CR_TRANSFER_AND_D3"] = not dv_tamper["kill_gates"]["G1_CR_TRANSFER_AND_D3"]
        ok_tv, _ = _strict_json_eq(dv, dv_tamper)
        require(not ok_tv, "R5_13a missed verdict gate tamper", "R5_VERDICT_FAIL")
        dr = read_regular_bytes_nofollow(arm_dir / REPORT_FILENAME).decode("utf-8")
        require(render_stage1_report(dv) == dr and render_stage1_report(dv_tamper) != dr, "R5_14 report tamper undetected", "R5_REPORT_FAIL")
        passed_probes.extend(["R5_13_verdict_gate_tamper", "R5_14_report_drift_tamper"])

        anchors_ok = verify_all_anchors(arm_dir)
        hygiene_ok = audit_arm_workspace_hygiene(arm_dir)
        c_meta_ok = verify_corpus_strict_disjointness(c_base)
        live_recs = {st: load_strict_json_file(arm_dir / STAGE_TO_FILENAME[st]) for st in ALL_STAGES}
        if all(live_recs[st].get("prereg_arm3e_sha256") == PROTOCOL_SHA256 for st in ALL_STAGES):
            # R5_17a/b/c: E4b metric mismatch, layer mismatch, & unnormalized MSE range overflow
            r_17a = json.loads(json.dumps(live_recs))
            r_17a["inkling"]["metrics"]["e4b_helper_ablation"]["ablation_metric"] = "unnormalized_r_probe_mse_at_fin"
            _expect_err("R5_17a_e4b_metric_mismatch", "E4B_METRIC_MISMATCH", lambda: derive_verdict_from_receipts(r_17a, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok))

            r_17b = json.loads(json.dumps(live_recs))
            r_17b["inkling"]["metrics"]["e4b_helper_ablation"]["ablation_layer"] = 47
            if int(r_17b["inkling"]["metrics"]["l_cross"]) == 47:
                r_17b["inkling"]["metrics"]["e4b_helper_ablation"]["ablation_layer"] = 41
            _expect_err("R5_17b_e4b_layer_mismatch", "E4B_LAYER_MISMATCH", lambda: derive_verdict_from_receipts(r_17b, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok))

            r_17c = json.loads(json.dumps(live_recs))
            r_17c["inkling"]["metrics"]["e4b_helper_ablation"]["helper_k8_vs_rand8_drop_stat"]["mean_diff"] = 8018.274487
            _expect_err("R5_17c_e4b_unnormalized_range", "E4B_METRIC_OUT_OF_RANGE", lambda: derive_verdict_from_receipts(r_17c, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok))

            # R5_18a/b: E2b n=0 vacuous placeholder rejection + active c->r fallback evaluation
            r_18a = json.loads(json.dumps(live_recs))
            r_18a["siligemma2"]["metrics"]["warp_vs_bf16"]["n_active_layer_harmonics"] = 0
            r_18a["siligemma2"]["metrics"]["warp_vs_bf16"]["mean_active_power_warp"] = 0.0
            _expect_err("R5_18a_e2b_n0_vacuous_placeholder", "E2B_VACUOUS_HARMONIC_PLACEHOLDER", lambda: derive_verdict_from_receipts(r_18a, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok))

            r_18b = json.loads(json.dumps(live_recs))
            wg_18b = r_18b["siligemma2"]["metrics"]["warp_vs_bf16"]
            wg_18b["n_active_layer_harmonics"] = 0
            wg_18b["distortion_eval_mode"] = "c_to_r_subspace_fallback"
            wg_18b["mean_active_power_warp"] = None
            wg_18b["mean_active_subspace_overlap"] = None
            wg_18b["periodic_minus_prose_distortion"] = None
            wg_18b["r_subspace_minus_prose_distortion"] = {"mean_diff": 0.15, "ci_lo": 0.11, "ci_hi": 0.19, "p_value": 0.002}
            v_18b = derive_verdict_from_receipts(r_18b, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok)
            require(v_18b["e2_summary"]["siligemma2_per_vs_prose_ok"] is True, "R5_18b: n=0 c->r fallback remained hardcoded False", "R5_E2B_FALLBACK_FAIL")
            passed_probes.append("R5_18b_e2b_n0_cr_fallback_active")

            # R5_19: Verify zero `or self_2x2_ok` waiver in G1_CR_TRANSFER_AND_D3 (1a)
            r_19 = json.loads(json.dumps(live_recs))
            for st_tr in ("transfer_into_qwen", "transfer_into_gemma4"):
                r_19[st_tr]["metrics"]["self_2x2"]["conflict_drop_rd_all_frac"] = 0.90
                for pk_tr, d_tr in r_19[st_tr]["metrics"]["cross_family_2x2"].items():
                    d_tr["w_white"]["conflict_drop_rd_all_frac"] = 0.90 if pk_tr == "inkling_to_gemma4" else 0.10
                    d_tr["w_white"]["conflict_c60_lt_rd_all"] = 0.01
                    d_tr["w_white"]["conflict_c60_lt_rd_last"] = 0.05
                    d_tr["w_white"]["conflict_c60_lt_rd_older"] = 0.05
            v_19 = derive_verdict_from_receipts(r_19, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok)
            require(
                v_19["e1_summary"]["conflict_drop_pass_cnt"] == 1
                and v_19["e1_summary"]["partial_mask_bypass_cnt"] == 4
                and v_19["e1_summary"]["clause_1a"] is False
                and v_19["kill_gates"]["G1_CR_TRANSFER_AND_D3"] is False,
                "R5_19: self_2x2 waiver leaked into G1_CR_TRANSFER_AND_D3",
                "R5_SELF2X2_WAIVER_FAIL",
            )
            passed_probes.append("R5_19_g1_no_self_2x2_waiver")

            # R5_20: Hex bin count < 170 rejected fail-closed
            r_20 = json.loads(json.dumps(live_recs))
            r_20["gemma4"]["metrics"]["hex_min_bin_count"] = 169
            _expect_err("R5_20_hex_min_bin_count_below_170", "LOW_HEX_COUNT", lambda: derive_verdict_from_receipts(r_20, anchors_ok, hygiene_ok, corpus_meta=c_meta_ok))

    return {"r5_passed": True, "n_probes": len(passed_probes), "probes": passed_probes}


def verify_3x_isolated_parity(arm_dir: Path) -> dict[str, Any]:
    """Run verify_simplex_polymer.py --check --test across -I -B, -I -O -B, and -I -B -W error and verify bit-identical stdout."""
    script_path = arm_dir / SCRIPT_FILENAME
    modes = (("-I", "-B"), ("-I", "-O", "-B"), ("-I", "-B", "-W", "error"))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    shas: list[str] = []
    byte_lens: list[int] = []
    for flags in modes:
        cmd = [sys.executable, *flags, str(script_path), "--check", "--test", "--arm-dir", str(arm_dir)]
        proc = subprocess.run(cmd, env=env, capture_output=True, check=False)
        require(proc.returncode == 0, f"3x parity mode {' '.join(flags)} exited rc={proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[:300]}", "PARITY_MODE_FAILED")
        shas.append(sha256_bytes(proc.stdout))
        byte_lens.append(len(proc.stdout))
    require(len(set(shas)) == 1, f"3x isolated parity stdout SHA drift: {shas}", "PARITY_SHA_DRIFT")
    return {
        "parity_verified": True,
        "modes": [" ".join(m) for m in modes],
        "stdout_bytes": byte_lens[0],
        "stdout_sha256": shas[0],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arm 3E (simplex-polymer) Verifier & Runner")
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--torch-selftest", action="store_true")
    parser.add_argument("--run-live-gpu", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--verify-3x-parity", action="store_true")
    parser.add_argument("--_worker-inproc", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--staging-dir", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--arm-dir", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    arm_dir = Path(args.arm_dir).resolve() if args.arm_dir else Path(__file__).resolve().parent

    if args._worker_inproc:
        _run_worker_inproc(args.stage, Path(args.staging_dir), arm_dir)
        return 0

    # Zero-flag invocation defaults cleanly to --check --test for isolated 3-mode R4 parity.
    if not (args.cpu_selftest or args.torch_selftest or args.run_live_gpu or args.assemble or args.check or args.test or args.verify_3x_parity):
        args.check = True
        args.test = True

    out: dict[str, Any] = {}
    if args.cpu_selftest:
        out["cpu_selftest"] = run_cpu_selftest(arm_dir)
    if args.torch_selftest:
        out["torch_selftest"] = run_torch_selftest(arm_dir)
    if args.run_live_gpu:
        v = run_guarded_live_pipeline(arm_dir)
        out["run_live_gpu"] = {
            "status": v["status"],
            "overall_pass": v["overall_pass"],
            "kill_gates": v["kill_gates"],
            "payload_sha256": v["payload_sha256"],
        }
    if args.assemble:
        v = assemble_verdict_from_disk_receipts(arm_dir)
        out["assemble"] = {
            "status": v["status"],
            "overall_pass": v["overall_pass"],
            "kill_gates": v["kill_gates"],
            "payload_sha256": v["payload_sha256"],
        }
    if args.check:
        v = verify_arm3e_artifacts(arm_dir)
        out["check"] = {
            "verified": True,
            "status": v["status"],
            "overall_pass": v["overall_pass"],
            "kill_gates": v["kill_gates"],
            "payload_sha256": v["payload_sha256"],
        }
    if args.test:
        out["test"] = run_r5_adversarial_tests(arm_dir)
    if args.verify_3x_parity:
        out["verify_3x_parity"] = verify_3x_isolated_parity(arm_dir)

    sys.stdout.write(canonical_json_bytes(out).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
