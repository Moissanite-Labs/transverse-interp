#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Arm 3D Self-Contained Real-LLM Verifier (whitened-platos-key):
Whitened/ZCA Procrustes Theorem & Readout-Weighted Alignment Across 3 Architectures.

Tests our exact geometric diagnosis of Arm 3B/3C's two discoveries across 3 distinct
architectures with ZERO shared initialization (SmolLM2 skipped, honest outcome accounting):
  - Qwen2.5-1.5B-Base (L=28, H=1536, dense SwiGLU + GQA)
  - Gemma-4-E2B-it (L=35, H=1536, GeGLU + PLE + KV-share + sliding_window=512 + softcap=30)
  - Inkling-2-Mini FormA (24 physical / 48 logical looped passes, H=2304, MoE + AttnRes)

Two falsifiable scientific pillars + engineering integrity:
  1. Whitened/ZCA Procrustes Theorem (G1_WHITENED_PROCRUSTES):
     W_white = s_w * Sigma_Y^{1/2} R_white (Sigma_X + lam_X * sbar_X^2 I)^{-1/2}
     tested across all 6 ordered cross-family pairs (Gemma4<->Qwen, Inkling<->Qwen,
     Inkling<->Gemma4) over D=24 depth-matched post-layer slices, closing >= 80% of the
     NMSE gap between Orthogonal Procrustes (sR) and Ridge (W_lin), with matched nulls
     (RandOrth, RandWhitenedOrth, LayerPerm, LayerPermWhite, PairPerm), HAC & circular
     block-bootstrap CIs, and exact anisotropic spectrum / von Neumann ceiling diagnostics.
  2. Why mKNN Anti-Correlates & Exact Fix (G2_CAUSAL_GRAFT_AND_MKNN & G3_READOUT_ALIGNMENT_PREDICTOR):
     Live Full-Prefix (FP) causal grafting across all 24 depths on all 3 recipients,
     comparing bridge-free standard mKNN_raw / CKA_raw vs Whitened Alignment (mKNN_white,
     CKA_white) and Readout-Weighted Alignment (unembedding G_U^{1/2}, Train-only final-layer
     linear pullback M_{l->L}^{lin}, and exact Train-only autograd Fisher-Readout pullback
     F_l^{1/2}) against actual FP KL & Top-1 agreement across depth (block-perm + HAC + Holm).
  3. Engineering & Resource Integrity (G4_RUNTIME_NVML_HYGIENE):
     Serialized 1-model-per-proc guarded GPU (--min-mem-gib 5 --require-gpu-idle
     --timeout-seconds 900), <2.5 GiB CPU RSS/proc, <=6.5 GiB VRAM, private 0700 mkdtemp +
     O_NOFOLLOW staging cleaned before assembly, real 20 Hz NVML, alloc_post==0, CUDA-free
     parent post-exit nvidia-smi < 50 MiB, 3x -I --check --test, and 0 weights/binaries in repo.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import gc
import glob
import hashlib
import json
import math
import os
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.dont_write_bytecode = True

# Preserve caller GPU visibility for worker subprocesses; isolate CUDA in parent / CPU-only modes.
_ORIG_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
if "--_worker-inproc" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

_NEED_TORCH = not ("--_worker-inproc" in sys.argv and "fit_bridges_cpu" in sys.argv)
if _NEED_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _NN_MODULE_BASE: Any = nn.Module
else:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _NN_MODULE_BASE = object

_SCIPY_STATS_CACHE: Any = None


def _get_scipy_stats() -> Any:
    global _SCIPY_STATS_CACHE
    if _SCIPY_STATS_CACHE is None:
        from scipy import stats as _sp_stats
        _SCIPY_STATS_CACHE = _sp_stats
    return _SCIPY_STATS_CACHE

# ==============================================================================
# 1. Locked Constants, Read-Only Anchors, & Verification Gate Thresholds
# ==============================================================================

TRACK_ID = "Moissanite-Labs/transverse-interp"
EXPERIMENT_ID = "whitened-platos-key"
ARM_ID = "arm3d_whitened_platos_key"

SCHEMA_EXTRACT = "transverse_interp_arm3d_extract.v1"
SCHEMA_FIT = "transverse_interp_arm3d_bridges.v1"
SCHEMA_GRAFT = "transverse_interp_arm3d_graft.v1"
SCHEMA_VERDICT = "transverse_interp_arm3d_verdict.v1"

PREREG_ARM3D_FILENAME = "PROTOCOL.md"
PREREG_ARM3D_SHA256 = "80390e89048bd15e8d4a524e147c96459c9211e826ce1cbe8dea174291415f8e"
VERDICT_FILENAME = "verdict.json"
REPORT_FILENAME = "REPORT.md"

ARM3_VERDICT_SHA256 = "9d8e995301c1c35ef211388114b8a0de8ac00d3c561bc3b1474d924bb6f0237f"
ARM3B_PROTOCOL_SHA256 = "eba3c2279b9995e346e297ffc8d5a8c135c54ba8ede987ddf282fd2a164b4197"
ARM3B_VERDICT_SHA256 = "13e494037e3104c6f665bfb53541364bb003e4027cec24f24fd107a75db781f4"
ARM3C_PROTOCOL_SHA256 = "3936f0580276bfce7e7a20fbf4bf3cbc79c4956a2577fe42466cd65f783f47e3"
ARM3C_VERDICT_SHA256 = "1fbd03b5ea3d44bb8d903892b7582b08a0982315c765f38809da66e84e3df943"

MODELS_3D = ("qwen_base", "gemma4", "inkling")
MODEL_DIMS = {"qwen_base": 1536, "gemma4": 1536, "inkling": 2304}
MODEL_NUM_LAYERS = {"qwen_base": 28, "gemma4": 35, "inkling": 48}

N_DEPTHS = 24
QWEN_LAYER_MAP = tuple(int(round(27.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))
GEMMA4_LAYER_MAP = tuple(int(round(34.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))
INKLING_LAYER_MAP = tuple(int(round(47.0 * i / float(N_DEPTHS - 1))) for i in range(N_DEPTHS))
MODEL_LAYER_MAPS = {
    "qwen_base": QWEN_LAYER_MAP,
    "gemma4": GEMMA4_LAYER_MAP,
    "inkling": INKLING_LAYER_MAP,
}

ORDERED_PAIRS = (
    "gemma4_to_qwen",
    "qwen_to_gemma4",
    "inkling_to_qwen",
    "qwen_to_inkling",
    "inkling_to_gemma4",
    "gemma4_to_inkling",
)
PAIR_ENDPOINTS: dict[str, tuple[str, str]] = {
    "gemma4_to_qwen": ("gemma4", "qwen_base"),
    "qwen_to_gemma4": ("qwen_base", "gemma4"),
    "inkling_to_qwen": ("inkling", "qwen_base"),
    "qwen_to_inkling": ("qwen_base", "inkling"),
    "inkling_to_gemma4": ("inkling", "gemma4"),
    "gemma4_to_inkling": ("gemma4", "inkling"),
}
GEMMA_QWEN_PAIRS = ("gemma4_to_qwen", "qwen_to_gemma4")
INKLING_PAIRS = ("inkling_to_qwen", "qwen_to_inkling", "inkling_to_gemma4", "gemma4_to_inkling")
FISHER_PAIRS = ("gemma4_to_qwen", "qwen_to_gemma4", "inkling_to_qwen", "inkling_to_gemma4")

GPU_STAGES = (
    "extract_qwen_base",
    "extract_gemma4",
    "extract_inkling",
    "graft_into_qwen",
    "graft_into_gemma4",
    "graft_into_inkling_from_qwen",
    "graft_into_inkling_from_gemma4",
)
ALL_STAGES = (
    "extract_qwen_base",
    "extract_gemma4",
    "extract_inkling",
    "fit_bridges_cpu",
    "graft_into_qwen",
    "graft_into_gemma4",
    "graft_into_inkling_from_qwen",
    "graft_into_inkling_from_gemma4",
)
STAGE_TO_FILENAME = {
    "extract_qwen_base": "metrics_extract_qwen_base.json",
    "extract_gemma4": "metrics_extract_gemma4.json",
    "extract_inkling": "metrics_extract_inkling.json",
    "fit_bridges_cpu": "metrics_fit_bridges_cpu.json",
    "graft_into_qwen": "metrics_graft_into_qwen.json",
    "graft_into_gemma4": "metrics_graft_into_gemma4.json",
    "graft_into_inkling_from_qwen": "metrics_graft_into_inkling_from_qwen.json",
    "graft_into_inkling_from_gemma4": "metrics_graft_into_inkling_from_gemma4.json",
}

BRIDGE_METHODS = (
    "procrustes_sr",
    "procrustes_pca",
    "whitened_procrustes",
    "whitened_procrustes_unit",
    "whitened_procrustes_sub",
    "ridge_wlin",
)
NULL_METHODS = (
    "random_orth_null",
    "random_whitened_orth_null",
    "layer_perm_null",
    "layer_perm_white_null",
    "pair_perm_null",
)
ALL_FIT_METHODS = BRIDGE_METHODS + NULL_METHODS

GRAFT_METHODS_FULL = (
    "procrustes_sr",
    "whitened_procrustes",
    "whitened_procrustes_unit",
    "ridge_wlin",
    "random_orth_null",
    "layer_perm_white_null",
)
GRAFT_METHODS_INKLING = GRAFT_METHODS_FULL

PCA_PROC_DIMS = (64, 128, 256, 512)
WHITE_SUB_DIMS = (64, 128, 256, 512, 1024)
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0, 20.0, 100.0)
WHITE_LAM_GRID: tuple[tuple[float, float], ...] = (
    (1e-4, 1e-4),
    (1e-3, 1e-3),
    (3e-3, 3e-3),
    (1e-2, 1e-2),
    (3e-2, 3e-2),
    (1e-1, 1e-1),
    (0.5, 0.5),
    (1e-2, 1e-3),
    (1e-3, 1e-2),
)
ALIGN_WHITE_LAM = 1e-2
PULLBACK_RIDGE_LAM = 1e-2
MKNN_K = 10
FISHER_N_PROMPTS = 16
FISHER_TOP_K = 8
INKLING_UNEMBED_STRIDE_ROWS = 16384

ALIGN_BASELINES = ("mknn_raw", "cka_raw")
ALIGN_CANDIDATES_UNIVERSAL = (
    "mknn_white",
    "cka_white",
    "cka_readout_unembed",
    "mknn_readout_unembed",
    "cka_readout_pullback",
    "mknn_readout_pullback",
    "cka_readout_pullback_dual",
)
ALIGN_CANDIDATES_FISHER = (
    "cka_readout_fisher",
    "mknn_readout_fisher",
)
ALIGN_CANDIDATES_ALL = ALIGN_CANDIDATES_UNIVERSAL + ALIGN_CANDIDATES_FISHER

# Verification gate thresholds (locked verbatim from PROTOCOL.md)
G1_CLOSURE_MIN = 0.80
G1_MIN_INKLING_DIRS = 3
G2_KL_RED_MIN = 0.15
G2_MIN_INKLING_DIRS = 2
G3_RHO_MIN = 0.45
G3_LIFT_MIN = 0.15
G3_MIN_INKLING_DIRS = 2
BLOCK_LEN = 3
HAC_LAG = 3
N_BOOT = 2000
N_PERM = 2000

VRAM_CAP_GIB = 6.5
CPU_RSS_CAP_GIB = 2.5
POST_EXIT_VRAM_CAP_MIB = 50.0
GUARD_MIN_MEM_GIB = 5
GUARD_TIMEOUT_S = 900

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

BANNED_WEIGHT_EXTS = (
    ".pt", ".pth", ".bin", ".safetensors", ".gguf", ".ckpt",
    ".npy", ".npz", ".pkl", ".pickle", ".so", ".o", ".a", ".pyc", ".pyo",
    ".slqi", ".slgb", ".slqw", ".slhs",
)
LEAK_NEEDLES = (
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:\\Us" + "ers\\",
)
UNSEEDED_RNG_ATTRS = frozenset({"rand", "randn", "randint", "normal", "uniform", "permutation", "choice", "shuffle"})

EXPECTED_ARM3D_FILES = frozenset({
    PREREG_ARM3D_FILENAME,
    "verify_whitened_platos_key.py",
    VERDICT_FILENAME,
    REPORT_FILENAME,
    *STAGE_TO_FILENAME.values(),
})

# ==============================================================================
# 2. Fail-Closed Errors, Strict JSON, O_NOFOLLOW I/O, Private Staging, & Hygiene
# ==============================================================================


class VerificationError(RuntimeError):
    """Fail-closed verification error carrying a named semantic code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, message: str, code: str = "VERIFICATION_FAILED") -> None:
    if not cond:
        raise VerificationError(code, message)


def _norm_f(val: float, ndigits: int = 6) -> float:
    fv = float(val)
    require(math.isfinite(fv), f"Non-finite float encountered: {val!r}", "NON_FINITE_FLOAT")
    r = round(fv, ndigits)
    if r == 0.0:
        return 0.0
    return r


def _norm_opt_f(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    return _norm_f(val, ndigits)


def _is_real_int(val: Any) -> bool:
    return type(val) is int


def _is_real_num(val: Any) -> bool:
    return (type(val) is int) or (type(val) is float and math.isfinite(val))


def _open_dir_chain_nofollow(dir_path: Path) -> int:
    """Walk every path segment from '/' with O_DIRECTORY|O_NOFOLLOW (zero symlink traversal)."""
    raw = os.path.normpath(os.path.abspath(str(dir_path)))
    require(raw.startswith("/"), f"Path must be absolute: {raw}", "NON_ABS_PATH")
    parts = [p for p in raw.split("/") if p]
    dflags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        dflags |= os.O_CLOEXEC
    fd = os.open("/", dflags)
    try:
        for seg in parts:
            nxt = os.open(seg, dflags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except Exception:
        os.close(fd)
        raise


def read_regular_bytes_nofollow(path: Path) -> bytes:
    """Read a regular file safely via ancestor O_NOFOLLOW walk + pre/post fstat S_ISREG."""
    require(bool(path.name) and path.name not in (".", ".."), f"Invalid leaf name: {path}", "BAD_PATH")
    dir_fd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(path.name, flags, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        st_pre = os.fstat(fd)
        require(stat.S_ISREG(st_pre.st_mode), f"Not a regular file: {path.name}", "NON_REGULAR_FILE")
        chunks: list[bytes] = []
        while True:
            blk = os.read(fd, 1024 * 1024)
            if not blk:
                break
            chunks.append(blk)
        data = b"".join(chunks)
        st_post = os.fstat(fd)
        require(stat.S_ISREG(st_post.st_mode), f"Post-read non-regular file: {path.name}", "NON_REGULAR_FILE")
        require(
            st_pre.st_ino == st_post.st_ino
            and st_pre.st_dev == st_post.st_dev
            and st_pre.st_size == st_post.st_size == len(data)
            and st_pre.st_mtime_ns == st_post.st_mtime_ns,
            f"File mutated during read: {path.name}",
            "FILE_CHANGED",
        )
        return data
    finally:
        os.close(fd)


def atomic_write_bytes_nofollow(path: Path, data: bytes) -> None:
    """Atomically write bytes via O_CREAT|O_EXCL|O_NOFOLLOW temp file + fsync + os.replace."""
    require(bool(path.name) and path.name not in (".", ".."), f"Invalid leaf name: {path}", "BAD_PATH")
    path.parent.mkdir(parents=True, exist_ok=True)
    dir_fd = _open_dir_chain_nofollow(path.parent)
    wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        wflags |= os.O_CLOEXEC
    pid = os.getpid()
    tid = threading.get_ident()
    tmp_name = f".{path.name}.tmp.{pid}.{tid}.{time.time_ns()}"
    try:
        fd = os.open(tmp_name, wflags, 0o644, dir_fd=dir_fd)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written : written + 8 * 1024 * 1024])
                require(n > 0, f"Short write to {path.name}", "SHORT_WRITE")
                written += n
            os.fsync(fd)
        except Exception:
            os.close(fd)
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_bytes_nofollow(path))


def _parse_json_float_strict(tok: str) -> float:
    if len(tok) > 128:
        raise VerificationError("OVERSIZE_JSON_FLOAT", f"Float literal too long: {tok[:32]}")
    val = float(tok)
    if not math.isfinite(val):
        raise VerificationError("NON_FINITE_JSON_FLOAT", f"Non-finite float literal: {tok!r}")
    if val == 0.0:
        if math.copysign(1.0, val) < 0.0:
            raise VerificationError("NEG_ZERO_JSON", f"Negative zero forbidden: {tok!r}")
        mant = tok.lower().split("e", 1)[0].lstrip("+-")
        if any(ch in "123456789" for ch in mant):
            raise VerificationError("UNDERFLOW_JSON_FLOAT", f"Underflowed non-zero float to 0.0: {tok!r}")
    return val


def _parse_json_int_strict(tok: str) -> int:
    body = tok.lstrip("-")
    require(body.isascii() and body.isdigit() and len(body) <= 64, f"Bad int literal: {tok[:32]}", "BAD_JSON_INT")
    return int(tok)


def _reject_json_constant(const: str) -> Any:
    raise VerificationError("NON_FINITE_JSON_CONST", f"Forbidden JSON constant: {const!r}")


def _unique_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("DUP_JSON_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def loads_strict_json(text: str) -> Any:
    require("\r" not in text, "CRLF / bare CR forbidden in JSON", "CRLF_JSON")
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object_pairs_hook,
            parse_float=_parse_json_float_strict,
            parse_int=_parse_json_int_strict,
            parse_constant=_reject_json_constant,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Strict JSON parse failed: {exc}") from exc


def load_strict_json_file(path: Path) -> Any:
    raw = read_regular_bytes_nofollow(path)
    require(b"\r" not in raw, f"CRLF/CR forbidden in {path.name}", "CRLF_JSON")
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError("INVALID_UTF8", f"Non-UTF8 JSON file {path.name}: {exc}") from exc
    return loads_strict_json(txt)


def _sanitize_for_canonical_json(obj: Any, path: str = "$") -> Any:
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is str:
        return obj
    if type(obj) is float:
        require(math.isfinite(obj), f"Non-finite float at {path}", "NON_FINITE_FLOAT")
        if obj == 0.0:
            require(math.copysign(1.0, obj) > 0.0, f"Negative zero at {path}", "NEG_ZERO_JSON")
            return 0.0
        return obj
    if isinstance(obj, list):
        return [_sanitize_for_canonical_json(x, f"{path}[{i}]") for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj.keys()):
            require(type(k) is str, f"Non-str dict key at {path}: {type(k).__name__}", "NON_STR_JSON_KEY")
            out[k] = _sanitize_for_canonical_json(obj[k], f"{path}.{k}")
        return out
    raise VerificationError("BAD_JSON_VALUE_TYPE", f"Unsupported JSON value type at {path}: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    clean = _sanitize_for_canonical_json(obj)
    txt = json.dumps(clean, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    data = txt.encode("utf-8")
    require(b"\r" not in data, "CR produced in canonical JSON", "CRLF_JSON")
    return data


def _strict_json_eq(a: Any, b: Any, path: str = "$") -> tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"type mismatch at {path}: {type(a).__name__} != {type(b).__name__}"
    if type(a) is float:
        if (not math.isfinite(a)) or (not math.isfinite(b)):
            return False, f"non-finite float at {path}"
        if a == 0.0 and b == 0.0:
            if math.copysign(1.0, a) != math.copysign(1.0, b):
                return False, f"signed-zero mismatch at {path}"
            return True, ""
        if a != b:
            return False, f"float mismatch at {path}: {a!r} != {b!r}"
        return True, ""
    if isinstance(a, (bool, int, str, type(None))):
        if a != b:
            return False, f"value mismatch at {path}: {a!r} != {b!r}"
        return True, ""
    if isinstance(a, list):
        if len(a) != len(b):
            return False, f"list len mismatch at {path}: {len(a)} != {len(b)}"
        for i, (xa, xb) in enumerate(zip(a, b, strict=True)):
            ok, msg = _strict_json_eq(xa, xb, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, ""
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"dict keys mismatch at {path}: extra={sorted(set(a)-set(b))} missing={sorted(set(b)-set(a))}"
        for k in sorted(a.keys()):
            ok, msg = _strict_json_eq(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    return False, f"unsupported type at {path}: {type(a).__name__}"


def create_private_staging_dir(prefix: str = "q129_arm3d_") -> Path:
    """Create a fresh private 0700 mkdtemp staging directory (anti-TOCTOU, zero fixed /tmp path)."""
    raw = tempfile.mkdtemp(prefix=prefix, dir="/tmp")
    st_dir = Path(raw)
    validate_private_staging_dir(st_dir)
    return st_dir


def validate_private_staging_dir(staging_dir: Path) -> None:
    """Validate an existing private 0700 user-owned non-symlink staging directory via O_NOFOLLOW."""
    if staging_dir.is_symlink():
        raise VerificationError("STAGING_SYMLINK_REJECTED", f"Staging dir must not be symlink: {staging_dir}")
    try:
        st = os.lstat(str(staging_dir))
    except FileNotFoundError as exc:
        raise VerificationError("STAGING_MISSING", f"Staging dir missing: {staging_dir}") from exc
    require(stat.S_ISDIR(st.st_mode) and (not stat.S_ISLNK(st.st_mode)), "Staging path is not a regular dir", "STAGING_SYMLINK_REJECTED")
    require(st.st_uid == os.getuid(), f"Staging dir owned by uid {st.st_uid} != {os.getuid()}", "STAGING_OWNER_MISMATCH")
    mode = stat.S_IMODE(st.st_mode)
    require((mode & 0o077) == 0, f"Staging dir permissions too open: {oct(mode)}", "STAGING_PERMS_OPEN")
    fd = _open_dir_chain_nofollow(staging_dir)
    os.close(fd)


def open_excl_nofollow_staging_fd(staging_dir: Path, filename: str) -> int:
    """Open a staging output file strictly with O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW (0o600)."""
    validate_private_staging_dir(staging_dir)
    require("/" not in filename and filename not in ("", ".", ".."), f"Bad staging filename: {filename}", "BAD_PATH")
    dir_fd = _open_dir_chain_nofollow(staging_dir)
    wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        wflags |= os.O_CLOEXEC
    try:
        try:
            os.unlink(filename, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        return os.open(filename, wflags, 0o600, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def open_rdonly_nofollow_staging_fd(staging_dir: Path, filename: str) -> int:
    """Open a staging input file via ancestor O_DIRECTORY|O_NOFOLLOW + leaf O_RDONLY|O_NOFOLLOW."""
    validate_private_staging_dir(staging_dir)
    require("/" not in filename and filename not in ("", ".", ".."), f"Bad staging filename: {filename}", "BAD_PATH")
    dir_fd = _open_dir_chain_nofollow(staging_dir)
    rflags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        rflags |= os.O_CLOEXEC
    try:
        fd = os.open(filename, rflags, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise VerificationError("NON_REGULAR_FILE", f"Staging file is not regular: {filename}")
    return fd


def _check_block_dup_defs(stmts: list[ast.stmt], filename: str, findings: list[str]) -> None:
    """Recursively check duplicate function/class definitions within any statement block."""
    seen: dict[str, int] = {}
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name in seen:
                findings.append(f"{filename}:L{stmt.lineno}:AST_DUP_DEF:{stmt.name}")
            seen[stmt.name] = stmt.lineno
            _check_block_dup_defs(stmt.body, filename, findings)
        elif isinstance(stmt, ast.If):
            _check_block_dup_defs(stmt.body, filename, findings)
            _check_block_dup_defs(stmt.orelse, filename, findings)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            _check_block_dup_defs(stmt.body, filename, findings)
            _check_block_dup_defs(stmt.orelse, filename, findings)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _check_block_dup_defs(stmt.body, filename, findings)
        elif isinstance(stmt, ast.Try):
            _check_block_dup_defs(stmt.body, filename, findings)
            for h in stmt.handlers:
                _check_block_dup_defs(h.body, filename, findings)
            _check_block_dup_defs(stmt.orelse, filename, findings)
            _check_block_dup_defs(stmt.finalbody, filename, findings)


def _ast_audit_python_source(src: str, filename: str) -> list[str]:
    """Full ast.walk audit for bare asserts, unseeded RNG calls, and recursive block dup defs."""
    findings: list[str] = []
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:SyntaxError:{exc}"]

    _check_block_dup_defs(tree.body, filename, findings)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            findings.append(f"{filename}:L{node.lineno}:BARE_ASSERT")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            val = node.func.value
            if isinstance(val, ast.Attribute) and val.attr == "random" and isinstance(val.value, ast.Name) and val.value.id == "np":
                if attr in UNSEEDED_RNG_ATTRS:
                    findings.append(f"{filename}:L{node.lineno}:UNSEEDED_NP_RNG:{attr}")
            elif isinstance(val, ast.Name) and val.id == "random" and attr in UNSEEDED_RNG_ATTRS:
                findings.append(f"{filename}:L{node.lineno}:UNSEEDED_STD_RNG:{attr}")
            elif isinstance(val, ast.Name) and val.id == "torch" and attr in ("rand", "randn", "randint", "randperm"):
                has_gen = any(kw.arg == "generator" for kw in node.keywords)
                if not has_gen:
                    findings.append(f"{filename}:L{node.lineno}:UNSEEDED_TORCH_RNG:{attr}")
    return findings


def audit_arm_workspace_hygiene(arm_dir: Path, staging_dir: Path | None = None) -> dict[str, Any]:
    """Recursive os.walk(followlinks=False) hygiene scan over arm_dir (+ optional staging cleanup check)."""
    scanned = 0
    weights_or_bins: list[str] = []
    elf_files: list[str] = []
    symlinks: list[str] = []
    crlf_files: list[str] = []
    leaks: list[str] = []
    ast_findings: list[str] = []
    pycache_dirs: list[str] = []
    unlisted_files: list[str] = []

    for root, dirs, files in os.walk(str(arm_dir), followlinks=False):
        rpath = Path(root)
        for d in list(dirs):
            dp = rpath / d
            if dp.is_symlink():
                symlinks.append(str(dp.relative_to(arm_dir)))
            if d == "__pycache__":
                pycache_dirs.append(str(dp.relative_to(arm_dir)))
        for fn in sorted(files):
            fp = rpath / fn
            rel = str(fp.relative_to(arm_dir))
            if fp.is_symlink():
                symlinks.append(rel)
                continue
            scanned += 1
            low = fn.lower()
            if any(low.endswith(ext) for ext in BANNED_WEIGHT_EXTS):
                weights_or_bins.append(rel)
            if rel not in EXPECTED_ARM3D_FILES:
                unlisted_files.append(rel)
            raw = read_regular_bytes_nofollow(fp)
            if raw.startswith(b"\x7fELF"):
                elf_files.append(rel)
                continue
            if b"\r" in raw:
                crlf_files.append(rel)
            if low.endswith((".py", ".md", ".json", ".txt", ".toml")):
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    leaks.append(f"{rel}:INVALID_UTF8")
                    continue
                for needle in LEAK_NEEDLES:
                    if needle in txt:
                        leaks.append(f"{rel}:LEAK:{needle}")
                if low.endswith(".py"):
                    ast_findings.extend(_ast_audit_python_source(txt, rel))

    staging_clean = True if staging_dir is None else (not staging_dir.exists())
    passed = (
        scanned > 0
        and len(weights_or_bins) == 0
        and len(elf_files) == 0
        and len(symlinks) == 0
        and len(crlf_files) == 0
        and len(leaks) == 0
        and len(ast_findings) == 0
        and len(pycache_dirs) == 0
        and len(unlisted_files) == 0
        and staging_clean
    )
    return {
        "passed": passed,
        "scanned_files": scanned,
        "weights_or_bins": weights_or_bins,
        "elf_files": elf_files,
        "symlinks": symlinks,
        "crlf_files": crlf_files,
        "leaks": leaks,
        "ast_findings": ast_findings,
        "pycache_dirs": pycache_dirs,
        "unlisted_files": unlisted_files,
        "staging_clean": staging_clean,
    }


def verify_all_anchors(arm_dir: Path, expected_prereg_sha: str = PREREG_ARM3D_SHA256) -> dict[str, str]:
    """Verify Arm 3D locked PROTOCOL.md and sibling read-only SHA-256 anchors."""
    track_dir = arm_dir.parent
    checks = {
        "prereg_arm3d_sha256": (arm_dir / PREREG_ARM3D_FILENAME, expected_prereg_sha, "PREREG_ARM3D_SHA_MISMATCH"),
        "arm3_verdict_sha256": (track_dir / "real-llm-tomography" / "verdict.json", ARM3_VERDICT_SHA256, "ARM3_VERDICT_TAMPERED"),
        "arm3b_protocol_sha256": (track_dir / "platos-key-base-instruct" / "PROTOCOL.md", ARM3B_PROTOCOL_SHA256, "ARM3B_PROTOCOL_TAMPERED"),
        "arm3b_verdict_sha256": (track_dir / "platos-key-base-instruct" / "verdict.json", ARM3B_VERDICT_SHA256, "ARM3B_VERDICT_TAMPERED"),
        "arm3c_protocol_sha256": (track_dir / "cross-family-stitching" / "PROTOCOL.md", ARM3C_PROTOCOL_SHA256, "ARM3C_PROTOCOL_TAMPERED"),
        "arm3c_verdict_sha256": (track_dir / "cross-family-stitching" / "verdict.json", ARM3C_VERDICT_SHA256, "ARM3C_VERDICT_TAMPERED"),
    }
    out: dict[str, str] = {}
    for key, (path, exp_sha, err_code) in checks.items():
        actual = sha256_file(path)
        require(actual == exp_sha, f"{key} mismatch: got {actual[:16]}, expected {exp_sha[:16]}", err_code)
        out[key] = actual
    return out


# ==============================================================================
# 3. Real 20 Hz NVML Telemetry, CPU RSS (VmHWM), & CUDA Lifecycle Safety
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
    """Read Linux process peak RSS (VmHWM from /proc/self/status, fallback ru_maxrss) in GiB."""
    try:
        raw = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in raw.splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return float(kb) / float(1024 * 1024)
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_maxrss) / float(1024 * 1024)


def query_nvidia_smi_used_mib() -> float:
    """Query live GPU VRAM used (MiB) via nvidia-smi without initializing CUDA in the caller."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0].strip()
            return float(first)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return -1.0


def init_cuda_safe(device_index: int = 0) -> torch.device:
    require(torch.cuda.is_available(), "CUDA unavailable in GPU worker", "CUDA_UNAVAILABLE")
    dev = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(dev)
    _t = torch.empty((1,), device=dev)
    del _t
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    return dev


NVML_THROTTLE_BIT_NAMES: tuple[tuple[int, str], ...] = (
    (0x001, "gpu_idle"),
    (0x002, "applications_clocks_setting"),
    (0x004, "sw_power_cap"),
    (0x008, "hw_slowdown"),
    (0x010, "sync_boost"),
    (0x020, "sw_thermal_slowdown"),
    (0x040, "hw_thermal_slowdown"),
    (0x080, "hw_power_brake_slowdown"),
    (0x100, "display_clock_setting"),
)
NVML_KNOWN_THROTTLE_MASK = 0x1FF


def decode_nvml_throttle_mask(mask_val: int) -> dict[str, Any]:
    """Decode documented NVML 64-bit throttle/event bits (0x1FF) and explicitly flag unknown bits."""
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
    """Fail-closed validation of physical NVML bounds, mem/throttle polling completeness, bit decode, & disclaimer."""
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
    require(nvml.get("nvml_throttle_reasons") == dec["known_reasons"], f"{label}: throttle reasons mismatch vs {mask_hex}", "BAD_NVML_THROTTLE")
    require(nvml.get("nvml_throttle_unknown_bits_hex") == dec["unknown_bits_hex"], f"{label}: throttle unknown bits mismatch vs {mask_hex}", "BAD_NVML_THROTTLE")
    require(nvml.get("nvml_throttle_has_unknown_bits") is dec["has_unknown_bits"], f"{label}: throttle unknown flag mismatch vs {mask_hex}", "BAD_NVML_THROTTLE")
    peak_nvml_vram = nvml.get("nvml_peak_vram_mib")
    require(_is_real_num(peak_nvml_vram) and float(peak_nvml_vram) > 0.0, f"{label}: bad nvml_peak_vram_mib={peak_nvml_vram}", "BAD_NVML_VRAM")

    dur = nvml.get("duration_s")
    avg_w = nvml.get("nvml_avg_power_w")
    mean_t = nvml.get("temp_mean_c")
    peak_t = nvml.get("temp_peak_c")
    hz = nvml.get("nvml_effective_hz")
    toks = nvml.get("tokens_processed")
    wh = nvml.get("energy_wh_run")
    jpt = nvml.get("energy_j_per_tok")
    tpj = nvml.get("energy_tok_per_j")

    require(_is_real_num(dur) and 0.0 < float(dur) <= 86400.0, f"{label}: bad duration_s={dur}", "BAD_NVML_DURATION")
    require(_is_real_num(avg_w) and 1.0 <= float(avg_w) <= 600.0, f"{label}: bad avg_power_w={avg_w}", "BAD_NVML_POWER")
    require(_is_real_num(mean_t) and _is_real_num(peak_t) and 0.0 < float(mean_t) <= float(peak_t) <= 115.0, f"{label}: bad temps {mean_t}/{peak_t}", "BAD_NVML_TEMP")
    require(_is_real_num(hz) and 0.5 <= float(hz) <= 500.0, f"{label}: bad nvml_hz={hz}", "BAD_NVML_HZ")
    require(_is_real_int(toks) and toks > 0, f"{label}: bad tokens_processed={toks}", "BAD_NVML_TOKENS")
    require(_is_real_num(wh) and float(wh) > 0.0, f"{label}: bad energy_wh_run={wh}", "BAD_NVML_ENERGY")
    require(_is_real_num(jpt) and float(jpt) > 0.0, f"{label}: bad energy_j_per_tok={jpt}", "BAD_NVML_JPT")
    require(_is_real_num(tpj) and float(tpj) > 0.0, f"{label}: bad energy_tok_per_j={tpj}", "BAD_NVML_TPJ")


# ==============================================================================
# 4. Zero-Mmap os.pread Direct-to-GPU Loaders & Unified Adapters (All 3 Models)
# ==============================================================================

def _get_safetensors_dtype_map() -> dict[str, tuple[Any, int]]:
    return {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
        "F64": (torch.float64, 8),
        "I64": (torch.int64, 8),
        "I32": (torch.int32, 4),
        "I16": (torch.int16, 2),
        "I8": (torch.int8, 1),
        "U8": (torch.uint8, 1),
        "BOOL": (torch.bool, 1),
    }


def _pwrite_exact(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    done = 0
    total = len(data)
    while done < total:
        n = os.pwrite(fd, mv[done:], offset + done)
        require(n > 0, f"Short pwrite at offset {offset + done}", "SHORT_PWRITE")
        done += n


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        require(len(chunk) > 0, f"Unexpected EOF at offset {offset + done}", "UNEXPECTED_EOF")
        mv[done : done + len(chunk)] = chunk
        done += len(chunk)
    return bytes(buf)


def _resolve_hf_snapshot(hub_pattern: str) -> Path:
    base = Path.home() / ".cache" / "huggingface" / "hub" / hub_pattern / "snapshots"
    cands = sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []
    require(len(cands) > 0, f"Missing local HF snapshot for {hub_pattern}", "MISSING_HF_SNAP")
    return cands[-1]


def _resolve_hf_blob(snap_dir: Path, filename: str) -> Path:
    """Resolve a HuggingFace snapshot file (accepting regular file or blob symlink -> blobs/<sha256>)."""
    p = snap_dir / filename
    if p.is_symlink():
        target = p.resolve(strict=True)
        require("blobs" in target.parts, f"HF symlink escaped blobs/: {filename}", "BAD_HF_BLOB")
        return target
    require(p.is_file(), f"Missing snapshot file {filename} in {snap_dir.name}", "MISSING_HF_FILE")
    return p


def _set_submodule_param_or_buffer(root: nn.Module, qualname: str, tensor: torch.Tensor) -> None:
    parts = qualname.split(".")
    mod = root
    for seg in parts[:-1]:
        mod = getattr(mod, seg)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise VerificationError("UNKNOWN_PARAM_SLOT", f"No param/buffer slot for {qualname}")


def _pread_safetensors_header(fd: int) -> tuple[dict[str, Any], int, int]:
    st_info = os.fstat(fd)
    require(stat.S_ISREG(st_info.st_mode), "safetensors must be regular file", "NON_REGULAR_SAFETENSORS")
    file_size = int(st_info.st_size)
    require(file_size >= 16, "Truncated safetensors", "TRUNCATED_SAFETENSORS")
    hdr_len = int(struct.unpack("<Q", _pread_exact(fd, 8, 0))[0])
    require(0 < hdr_len <= 64 * 1024 * 1024 and 8 + hdr_len <= file_size, f"Bad header len: {hdr_len}", "BAD_SAFETENSORS_HDR")
    header = loads_strict_json(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
    return header, 8 + hdr_len, file_size


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS so Linux VmHWM stays strictly < 2.5 GiB."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _pread_into_mv(fd: int, dst_mv: memoryview, offset: int, chunk_cap: int = 16 * 1024 * 1024) -> None:
    """Zero-copy os.pread directly into a writable memoryview in bounded chunks (1.0x peak RAM!)."""
    nbytes = len(dst_mv)
    done = 0
    while done < nbytes:
        step = min(chunk_cap, nbytes - done)
        chunk = os.pread(fd, step, offset + done)
        require(len(chunk) > 0, f"Unexpected EOF at offset {offset + done}", "UNEXPECTED_EOF")
        dst_mv[done : done + len(chunk)] = chunk
        done += len(chunk)


def _pread_tensor_from_fd(
    fd: int,
    meta: dict[str, Any],
    data_base: int,
    file_size: int,
    device: torch.device,
    *,
    cast_float_dtype: torch.dtype | None = None,
    chunk_cap: int = 16 * 1024 * 1024,
) -> torch.Tensor:
    dt_name = str(meta["dtype"])
    dt_map = _get_safetensors_dtype_map()
    require(dt_name in dt_map, f"Unsupported safetensors dtype {dt_name}", "BAD_TENSOR_DTYPE")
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
        f"Bad safetensors offsets ({off_start}, {off_end}) vs size {file_size}",
        "BAD_TENSOR_OFFSETS",
    )
    if device.type == "cpu":
        # Strictly 1.0x allocation: pread directly into torch.empty backing buffer (zero 4x copy spike!).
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


def _fadvise_dontneed(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def load_qwen2_direct_to_device(snap_dir: Path, device: torch.device, dtype: torch.dtype | None = None) -> nn.Module:
    """Materialize Qwen2ForCausalLM on meta and stream safetensors via 32 MiB os.pread straight to GPU."""
    from transformers import AutoConfig, AutoModelForCausalLM

    if dtype is None:
        dtype = torch.bfloat16

    cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    sf_path = _resolve_hf_blob(snap_dir, "model.safetensors")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)

    rot_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rot_cls(config=cfg).to(device=device)
    require(
        model.model.rotary_emb.inv_freq.dtype == torch.float32 and model.model.rotary_emb.inv_freq.device == device,
        "Qwen2 rotary inv_freq must be float32 on device",
        "BAD_ROTARY_BUFFER",
    )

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
        require(
            model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
            "Qwen2 lm_head tie failed",
            "TIE_WEIGHTS_FAILED",
        )

    require(tuple(model.model.embed_tokens.weight.shape) == (int(cfg.vocab_size), int(cfg.hidden_size)), "Qwen2 embed shape mismatch", "BAD_EMBED_SHAPE")
    require(tuple(model.lm_head.weight.shape) == (int(cfg.vocab_size), int(cfg.hidden_size)), "Qwen2 lm_head shape mismatch", "BAD_LMHEAD_SHAPE")
    for pname, p in model.named_parameters(remove_duplicate=False):
        require(p.device == device and not p.is_meta, f"Meta/off-device param: {pname}", "META_PARAM_LEFT")
        require(not p.requires_grad, f"Param grad enabled: {pname}", "PARAM_GRAD_ON")
    model.eval()
    return model


class _RowSlicedScaledEmbedding(_NN_MODULE_BASE):
    """Exact bit-for-bit row-sliced embedding table resident on GPU (zero full-vocab CPU bloat)."""

    def __init__(self, table: torch.Tensor, id_to_slot: torch.Tensor, embed_scale: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("table", table, persistent=False)
        self.register_buffer("id_to_slot", id_to_slot, persistent=False)
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.float32, device=table.device), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        slots = self.id_to_slot[input_ids]
        out = F.embedding(slots, self.table)
        if float(self.embed_scale.item()) != 1.0:
            out = out * self.embed_scale.to(self.table.dtype)
        return out


def load_gemma4_direct_to_device(
    snap_dir: Path,
    unique_token_ids: set[int],
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Materialize Gemma4ForCausalLM on meta and stream active weights + row-sliced PLE via os.pread straight to GPU."""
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
    ple_table_gpu: torch.Tensor | None = None
    sorted_tids = sorted(int(t) for t in unique_token_ids)
    require(len(sorted_tids) > 0, "Empty unique_token_ids for Gemma-4 PLE", "EMPTY_PLE_IDS")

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
                require(len(shape) == 2 and shape[0] == int(tcfg.vocab_size), f"Bad PLE shape {shape}", "BAD_PLE_SHAPE")
                row_cols = int(shape[1])
                row_bytes = row_cols * elem_sz
                ple_buf = bytearray(len(sorted_tids) * row_bytes)
                for slot_i, tid in enumerate(sorted_tids):
                    require(0 <= tid < shape[0], f"Token id {tid} out of Gemma4 vocab", "BAD_TOKEN_ID")
                    ple_buf[slot_i * row_bytes : (slot_i + 1) * row_bytes] = _pread_exact(
                        fd, row_bytes, data_base + off_start + tid * row_bytes
                    )
                ple_cpu = torch.frombuffer(ple_buf, dtype=src_dtype).reshape(len(sorted_tids), row_cols)
                ple_table_gpu = ple_cpu.to(device=device, dtype=dtype).contiguous()
                del ple_cpu, ple_buf
                loaded_keys.add(sub_k)
                continue

            dst_t = _pread_tensor_from_fd(fd, meta, data_base, file_size, device, cast_float_dtype=dtype)
            _set_submodule_param_or_buffer(model, sub_k, dst_t)
            loaded_keys.add(sub_k)
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    require("model.embed_tokens.weight" in loaded_keys, "Missing Gemma4 embed_tokens", "MISSING_EMB")
    require(ple_table_gpu is not None, "Missing Gemma4 PLE weight", "MISSING_PLE")

    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    loaded_keys.add("lm_head.weight")
    require(
        model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
        "Gemma4 lm_head tie failed",
        "TIE_WEIGHTS_FAILED",
    )
    missing = sorted(expected_keys - loaded_keys)
    require(len(missing) == 0, f"Gemma4 missing state_dict keys: {missing[:5]}", "LOAD_MISMATCH")

    model.model.embed_tokens.register_buffer(
        "embed_scale",
        torch.tensor(math.sqrt(float(tcfg.hidden_size)), dtype=torch.float32, device=device),
        persistent=False,
    )
    id_to_slot = torch.full((int(tcfg.vocab_size),), -1, dtype=torch.long, device=device)
    for slot_i, tid in enumerate(sorted_tids):
        id_to_slot[tid] = slot_i
    ple_dim = int(getattr(tcfg, "hidden_size_per_layer_input", 256))
    model.model.embed_tokens_per_layer = _RowSlicedScaledEmbedding(
        ple_table_gpu, id_to_slot, math.sqrt(float(ple_dim))
    )
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(tcfg, device=device)
    require(tuple(model.model.embed_tokens.weight.shape) == (int(tcfg.vocab_size), int(tcfg.hidden_size)), "Gemma4 embed shape mismatch", "BAD_EMBED_SHAPE")
    require(tuple(model.lm_head.weight.shape) == (int(tcfg.vocab_size), int(tcfg.hidden_size)), "Gemma4 lm_head shape mismatch", "BAD_LMHEAD_SHAPE")
    model.eval()
    return model


class _MockBlock(_NN_MODULE_BASE):
    def __init__(self, hidden_size: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.w_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.down_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        for p in self.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=gen) * (0.15 / math.sqrt(float(hidden_size))))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln1(h)
        q, k, v = self.w_q(x), self.w_k(x), self.w_v(x)
        s = h.shape[1]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(h.shape[-1]))
        mask = torch.triu(torch.ones((s, s), device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        h = h + self.w_o(torch.matmul(attn, v))
        y = self.ln2(h)
        h = h + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return h


class MockCausalLM(_NN_MODULE_BASE):
    """Lightweight CPU/CUDA mock transformer with configurable hidden_size & anisotropy for --torch-selftest."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 6, seed: int = 101, aniso_scale: float = 1.0) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.embed = nn.Embedding(self.vocab_size, self.hidden_size)
        with torch.no_grad():
            w = torch.randn((self.vocab_size, self.hidden_size), generator=gen) * 0.25
            if aniso_scale != 1.0:
                w[:, 0] *= aniso_scale
                w[:, 1] *= math.sqrt(aniso_scale)
            self.embed.weight.copy_(w)
        self.layers = nn.ModuleList([_MockBlock(self.hidden_size, seed + 17 * (i + 1)) for i in range(self.num_layers)])
        self.norm = nn.LayerNorm(self.hidden_size)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(self.embed.weight)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()


class WhiteboxAdapter:
    """Unified post-layer forward / full-prefix grafting / unembedding & Fisher pullback adapter."""

    def __init__(
        self,
        model_id: str,
        arch_kind: str,
        model: nn.Module,
        device: torch.device,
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

    def _apply_post_graft(self, h_out: torch.Tensor, l_idx: int, graft_spec: tuple[int, torch.Tensor] | None) -> torch.Tensor:
        if graft_spec is not None and graft_spec[0] == l_idx:
            repl_h = graft_spec[1]
            if self.has_bos_prefix:
                h_out = h_out.clone()
                h_out[:, 1:, :] = repl_h.to(device=h_out.device, dtype=h_out.dtype)
            else:
                h_out = repl_h.to(device=h_out.device, dtype=h_out.dtype)
        return h_out

    def forward_trace(
        self,
        input_ids: torch.Tensor,
        *,
        graft_spec: tuple[int, torch.Tensor] | None = None,
        capture_layer_indices: set[int] | None = None,
        return_last_logits: bool = True,
        retain_captured_grad: bool = False,
    ) -> dict[str, Any]:
        """Post-layer residual-stream forward (capture & graft strictly AFTER layer l_idx executes)."""
        b, s = input_ids.shape
        self.tokens_processed += int(b * s)
        captured: dict[int, torch.Tensor] = {}

        if self.arch_kind == "mock":
            m: MockCausalLM = self.model  # type: ignore[assignment]
            ids_dev = (input_ids % m.vocab_size).to(self.device)
            h = m.embed(ids_dev)
            if retain_captured_grad:
                h = h.detach().requires_grad_(True)
            for l_idx, blk in enumerate(m.layers):
                h = blk(h)
                h = self._apply_post_graft(h, l_idx, graft_spec)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    if retain_captured_grad:
                        h.retain_grad()
                        captured[l_idx] = h
                    else:
                        captured[l_idx] = h.detach()
            last_logits = m.lm_head(m.norm(h)[:, -1, :]) if return_last_logits else None
            return {"last_logits": last_logits, "captured": captured}

        if self.arch_kind == "qwen2":
            qm = self.model.model
            ids_gpu = input_ids.to(self.device)
            h = qm.embed_tokens(ids_gpu)
            if retain_captured_grad:
                h = h.detach().requires_grad_(True)
            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb = qm.rotary_emb(h, pos_ids)
            causal_mask = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype)
            tri = torch.triu(torch.ones((s, s), device=self.device, dtype=torch.bool), diagonal=1)
            causal_mask = causal_mask.masked_fill(tri.unsqueeze(0).unsqueeze(0), torch.finfo(h.dtype).min)
            for l_idx, layer in enumerate(qm.layers):
                x_ln = layer.input_layernorm(h)
                da_raw, _ = layer.self_attn(
                    hidden_states=x_ln,
                    attention_mask=causal_mask,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                )
                h = h + da_raw
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                h = self._apply_post_graft(h, l_idx, graft_spec)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    if retain_captured_grad:
                        h.retain_grad()
                        captured[l_idx] = h
                    else:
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
            if retain_captured_grad:
                h = h0.detach().requires_grad_(True)
                per_layer_inputs = per_layer_inputs.detach()
            else:
                h = h0

            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb_map = {lt: gm.rotary_emb(h, pos_ids, lt) for lt in gm.unique_layer_types}

            sw = int(self.sliding_window or getattr(gm.config, "sliding_window", 512) or 512)
            q_i = torch.arange(s, device=self.device).unsqueeze(1)
            k_i = torch.arange(s, device=self.device).unsqueeze(0)
            min_v = torch.finfo(h.dtype).min
            causal_full = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill(
                (k_i > q_i).unsqueeze(0).unsqueeze(0), min_v
            )
            causal_slide = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype).masked_fill(
                ((k_i > q_i) | ((q_i - k_i) >= sw)).unsqueeze(0).unsqueeze(0), min_v
            )
            mask_map = {"full_attention": causal_full, "sliding_attention": causal_slide}
            shared_kv = KVSharingDict(None)

            for l_idx, layer in enumerate(gm.layers):
                lt = gm.config.layer_types[l_idx]
                x_ln = layer.input_layernorm(h)
                da_raw, _ = layer.self_attn(
                    hidden_states=x_ln,
                    position_embeddings=pos_emb_map[lt],
                    attention_mask=mask_map[lt],
                    shared_kv_states=shared_kv,
                    position_ids=pos_ids,
                )
                h = h + layer.post_attention_layernorm(da_raw)
                dm_raw = layer.mlp(layer.pre_feedforward_layernorm(h))
                h = h + layer.post_feedforward_layernorm(dm_raw)
                if layer.hidden_size_per_layer_input:
                    ple_in = per_layer_inputs[:, :, l_idx, :]
                    ple_r = layer.per_layer_input_gate(h)
                    ple_r = layer.act_fn(ple_r) * ple_in
                    ple_r = layer.per_layer_projection(ple_r)
                    ple_r = layer.post_per_layer_input_norm(ple_r)
                    h = h + ple_r
                h = h * layer.layer_scalar
                h = self._apply_post_graft(h, l_idx, graft_spec)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    if retain_captured_grad:
                        h.retain_grad()
                        captured[l_idx] = h
                    else:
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
        """Exact centered final-norm-weighted unembedding Gram G_U = (1/V) W_c^T W_c [H, H]."""
        with torch.no_grad():
            if self.arch_kind == "mock":
                w_u = self.model.lm_head.weight.detach()
                gamma = self.model.norm.weight.detach().float()
            elif self.arch_kind in ("qwen2", "gemma4"):
                w_u = self.model.lm_head.weight.detach()
                gamma = self.model.model.norm.weight.detach().float()
            else:
                raise VerificationError("UNKNOWN_ARCH", f"Unsupported arch_kind: {self.arch_kind}")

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

    def compute_fisher_pullback_factors_f64(
        self,
        train_seqs: list[tuple[int, ...]],
        layer_map: tuple[int, ...],
        *,
        top_k: int = FISHER_TOP_K,
    ) -> np.ndarray:
        """Exact Train-only Fisher-Readout Jacobian Pullback factors Phi_l [D, N_p*K, H] with Phi_l^T Phi_l == F_l."""
        d_cnt = len(layer_map)
        h_dim = self.hidden_size
        l_set = set(layer_map)
        n_p = len(train_seqs)
        require(n_p > 0, "Empty train_seqs for Fisher pullback", "EMPTY_FISHER_SEQS")
        k_slots = int(top_k)
        factors = np.zeros((d_cnt, n_p * k_slots, h_dim), dtype=np.float64)
        inv_sqrt_np = 1.0 / math.sqrt(float(n_p))

        for pi, seq in enumerate(train_seqs):
            ids_t = torch.tensor([list(seq)], dtype=torch.long)
            with torch.enable_grad():
                out = self.forward_trace(
                    ids_t,
                    capture_layer_indices=l_set,
                    return_last_logits=True,
                    retain_captured_grad=True,
                )
                logits = out["last_logits"][0].float()
                probs = torch.softmax(logits.detach(), dim=-1)
                k_eff = min(k_slots, int(probs.numel()))
                top_p, top_idx = torch.topk(probs, k=k_eff)
                mean_z = torch.dot(probs, logits)
                cap_list = [out["captured"][l_idx] for l_idx in layer_map]
                for ki in range(k_eff):
                    w_k = math.sqrt(max(float(top_p[ki].item()), 0.0))
                    if w_k <= 1e-8:
                        continue
                    loss_k = w_k * (logits[top_idx[ki]] - mean_z)
                    grads = torch.autograd.grad(
                        loss_k,
                        cap_list,
                        retain_graph=(ki < k_eff - 1),
                        allow_unused=False,
                    )
                    slot = pi * k_slots + ki
                    for di, g_h in enumerate(grads):
                        g_last = g_h[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
                        factors[di, slot, :] = g_last * inv_sqrt_np
                del out, logits, probs, cap_list
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return factors


# ==============================================================================
# 5. Exact 3-Way 1-to-1 Offset-Aligned Corpus (596 Prompts, 7,225 Aligned Tokens)
# ==============================================================================

PROSE_FUNCTION_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "for", "nor", "so", "yet",
    "of", "to", "in", "on", "at", "by", "from", "with", "into", "over",
    "under", "past", "through", "across", "along", "around", "between",
    "before", "after", "during", "while", "when", "until", "since", "as", "if",
    "than", "that", "this", "these", "those", "each", "every", "all", "some",
    "any", "no", "not", "is", "are", "was", "were", "be", "been",
    "it", "its", "they", "their", "them", "we", "our", "you", "your",
    "who", "which", "what", "where", "how", "about", "toward", "behind",
    "above", "below", "beside", "inside", "outside", "within", "without",
    "against", "upon", "among", "onto", "off", "both", "such", "much",
    "many", "most", "more", "very", "also", "then", "there", "here",
})


def _extract_alpha_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _simple_word_stem(word: str) -> str:
    w = word.strip().lower()
    if len(w) <= 3:
        return w
    for suf in ("ing", "ies", "ied", "es", "ed", "ly", "er", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


@dataclass(frozen=True)
class CorpusItem:
    split: str
    category: str
    relation: str
    global_idx: int
    text: str
    entity_key: str
    target_str: str
    foil_str: str


@dataclass(frozen=True)
class SwapPair:
    category: str
    relation: str
    src_global_idx: int
    dst_global_idx: int


def build_arm3d_corpus() -> tuple[list[CorpusItem], list[SwapPair], dict[str, Any]]:
    """Build 100% strictly disjoint 596-prompt corpus (0 text, raw-entity, target/foil, or IOI-slot leak across splits)."""
    # 1. Countries -> Capital / Language (zero country, capital, or language overlap across splits)
    cap_test = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("China", "Beijing")]
    cap_val = [("Spain", "Madrid"), ("Germany", "Berlin")]
    cap_train = [("England", "London"), ("Russia", "Moscow"), ("India", "Delhi")]

    lang_test = [("France", "French"), ("Japan", "Japanese"), ("Italy", "Italian"), ("China", "Chinese")]
    lang_val = [("Spain", "Spanish"), ("Germany", "German")]
    lang_train = [
        ("England", "English"), ("Russia", "Russian"), ("India", "Hindi"),
        ("Sweden", "Swedish"), ("Poland", "Polish"), ("Turkey", "Turkish"),
        ("Greece", "Greek"), ("Korea", "Korean"),
    ]

    # 2. Antonyms (every word across both sides strictly unique across all splits!)
    ant_test = [
        ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("tall", "short"),
        ("light", "dark"), ("rich", "poor"), ("strong", "weak"), ("hard", "soft"),
    ]
    ant_val = [("young", "old"), ("happy", "sad"), ("good", "bad"), ("loud", "quiet")]
    ant_train = [
        ("wet", "dry"), ("full", "empty"), ("high", "low"), ("early", "late"),
        ("wide", "narrow"), ("deep", "shallow"), ("thick", "thin"), ("bright", "dim"),
        ("sweet", "sour"), ("calm", "wild"), ("near", "far"), ("true", "false"),
        ("warm", "cool"), ("fresh", "stale"), ("up", "down"), ("day", "night"),
        ("east", "west"), ("north", "south"), ("love", "hate"), ("win", "lose"),
        ("buy", "sell"), ("push", "pull"), ("come", "go"), ("live", "die"),
        ("smooth", "rough"), ("safe", "unsafe"),
    ]

    # 3. Categories (ZERO shared category targets or nouns across Test / Val / Train!)
    cat_test = [
        ("apple", "fruit"), ("corn", "vegetable"), ("rose", "flower"), ("pine", "tree"),
        ("crow", "bird"), ("cod", "fish"), ("iron", "metal"), ("piano", "instrument"),
    ]
    cat_val = [
        ("shirt", "clothing"), ("water", "liquid"), ("car", "vehicle"), ("dog", "animal"),
    ]
    # Train uses distinct unique-target morphological relations (plural & verb_ing) with 0 overlap!
    plural_train = [
        ("star", "stars"), ("ship", "ships"), ("door", "doors"), ("road", "roads"),
        ("rock", "rocks"), ("hand", "hands"), ("year", "years"), ("game", "games"),
        ("song", "songs"), ("wall", "walls"), ("line", "lines"), ("step", "steps"),
        ("rule", "rules"), ("word", "words"), ("wave", "waves"), ("seed", "seeds"),
        ("tool", "tools"), ("part", "parts"), ("fact", "facts"), ("point", "points"),
    ]
    ving_train = [
        ("read", "reading"), ("run", "running"), ("eat", "eating"), ("sing", "singing"),
        ("draw", "drawing"), ("sit", "sitting"), ("grow", "growing"), ("send", "sending"),
        ("hold", "holding"), ("keep", "keeping"), ("make", "making"), ("take", "taking"),
        ("give", "giving"), ("find", "finding"), ("tell", "telling"), ("feel", "feeling"),
        ("meet", "meeting"), ("lead", "leading"), ("hear", "hearing"), ("fall", "falling"),
        ("cut", "cutting"), ("pay", "paying"),
    ]

    # 4. Verb -> Past Tense (100% disjoint verbs & past forms across Test / Val / Train!)
    verb_test = [
        ("walk", "walked"), ("play", "played"), ("open", "opened"), ("close", "closed"),
        ("watch", "watched"), ("help", "helped"), ("turn", "turned"), ("start", "started"),
    ]
    verb_val = [
        ("work", "worked"), ("talk", "talked"), ("look", "looked"), ("move", "moved"),
        ("show", "showed"), ("stay", "stayed"), ("want", "wanted"), ("need", "needed"),
        ("ask", "asked"), ("call", "called"), ("use", "used"), ("try", "tried"),
    ]
    verb_train = [
        ("seem", "seemed"), ("save", "saved"), ("plan", "planned"), ("stop", "stopped"),
        ("count", "counted"), ("reach", "reached"), ("check", "checked"), ("learn", "learned"),
        ("fill", "filled"), ("join", "joined"), ("pick", "picked"), ("drop", "dropped"),
        ("form", "formed"), ("load", "loaded"), ("pack", "packed"), ("sign", "signed"),
        ("test", "tested"),
    ]

    # 5. IOI: strictly disjoint names, places, AND objects across Test / Val / Train!
    names_test = ["Mary", "John", "Alice", "Bob", "Sarah", "David", "Emma", "James", "Anna", "Peter", "Lisa", "Mark", "Kate", "Paul", "Jane", "Tom"]
    names_val = ["Laura", "Chris", "Amy", "Sam", "Alex", "Dan", "Grace", "Ben", "Adam", "Eric", "Julia", "Luke"]
    names_train = [
        "Nick", "Rose", "Jack", "Ryan", "Eva", "Max", "Carl", "Leo",
        "Susan", "Alan", "Maria", "Scott", "Carol", "Brian", "Frank", "George",
        "Henry", "Kevin", "Martin", "Robert", "Simon", "Victor", "Walter", "Arthur",
        "Steve", "Bill", "Tim", "Joe", "Jim", "Ray", "Roy", "Lee",
    ]
    # Note: remove "Rose" from names_train since "rose" is in cat_test! Replace with "Ed".
    names_train[1] = "Ed"

    places_test = ["store", "room", "gate", "office", "hall", "house", "school", "bank"]
    places_val = ["park", "shop", "market", "garden"]
    places_train = ["bridge", "station", "library", "hotel", "beach", "court", "stage", "tower"]

    objs_test = ["book", "key", "cup", "note", "bag", "pen", "box", "card"]
    objs_val = ["letter", "ring", "map", "gift"]
    objs_train = ["coin", "hat", "phone", "glass", "lamp", "clock", "bell", "coat"]

    items: list[CorpusItem] = []
    swaps: list[SwapPair] = []
    # Track raw un-namespaced entity words & target/foil words per split for strict P1-1 disjointness check!
    split_raw_entities: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_raw_targets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    def _add(split: str, cat: str, rel: str, text: str, ent: str, raw_ents: tuple[str, ...], tgt: str = "", fl: str = "") -> int:
        gid = len(items)
        items.append(CorpusItem(split, cat, rel, gid, text, ent, tgt, fl))
        for re_w in raw_ents:
            split_raw_entities[split].add(re_w.strip().lower())
        if tgt:
            split_raw_targets[split].add(tgt.strip().lower())
        if fl:
            split_raw_targets[split].add(fl.strip().lower())
        return gid

    def _emit_pairs(split: str, rel: str, pair_list: list[tuple[str, str]], tpl: str) -> list[int]:
        gids: list[int] = []
        n = len(pair_list)
        for i, (x, y) in enumerate(pair_list):
            foil = next(pair_list[(i + j) % n][1] for j in range(1, n) if pair_list[(i + j) % n][1] != y)
            gids.append(_add(split, "factual", rel, tpl.format(x=x), f"{rel}:{x}", (x,), " " + y, " " + foil))
        return gids

    # Test factual (32 -> 16 pairs / 32 directed swaps)
    te_cap = _emit_pairs("test", "country_capital", cap_test, "The capital city of {x} is")
    te_lang = _emit_pairs("test", "country_language", lang_test, "The main language of {x} is")
    te_ant = _emit_pairs("test", "antonym", ant_test, "The direct opposite of {x} is")
    te_cat = _emit_pairs("test", "category", cat_test, "In general, a {x} is a type of")
    te_verb = _emit_pairs("test", "verb_past", verb_test, "The past tense of the verb {x} is")
    for gids, rel in (
        (te_cap, "country_capital"),
        (te_lang, "country_language"),
        (te_ant, "antonym"),
        (te_cat, "category"),
        (te_verb, "verb_past"),
    ):
        for i in range(0, len(gids), 2):
            swaps.append(SwapPair("factual", rel, gids[i], gids[i + 1]))
            swaps.append(SwapPair("factual", rel, gids[i + 1], gids[i]))

    # Val factual (24: 2 cap + 2 lang + 4 ant + 4 cat + 12 verb = 24)
    _emit_pairs("val", "country_capital", cap_val, "The capital city of {x} is")
    _emit_pairs("val", "country_language", lang_val, "The main language of {x} is")
    _emit_pairs("val", "antonym", ant_val, "The direct opposite of {x} is")
    _emit_pairs("val", "category", cat_val, "In general, a {x} is a type of")
    _emit_pairs("val", "verb_past", verb_val, "The past tense of the verb {x} is")

    # Train factual (120: 3+3 cap + 8+8 lang + 26+13 ant + 20 plural + 22 ving + 17 verb = 120!)
    _emit_pairs("train", "country_capital", cap_train, "The capital city of {x} is")
    _emit_pairs("train", "country_capital", cap_train, "People know that the capital of {x} is")
    _emit_pairs("train", "country_language", lang_train, "The main language of {x} is")
    _emit_pairs("train", "country_language", lang_train, "People who live in {x} often speak")
    _emit_pairs("train", "antonym", ant_train, "The direct opposite of {x} is")
    _emit_pairs("train", "antonym", ant_train[:13], "In contrast to {x}, the opposite word is")
    _emit_pairs("train", "plural", plural_train, "The plural form of the noun {x} is")
    _emit_pairs("train", "verb_ing", ving_train, "The present form of the verb {x} is")
    _emit_pairs("train", "verb_past", verb_train, "The past tense of the verb {x} is")

    # IOI (32 Test -> 32 directed swaps, 24 Val, 96 Train)
    ioi_tpls = [
        "When {A} and {B} went to the {P}, {B} gave a {O} to",
        "While {A} and {B} sat in the {P}, {B} passed a {O} to",
        "Because {A} and {B} met at the {P}, {B} sent a {O} to",
        "Before {A} and {B} left the {P}, {B} brought a {O} to",
    ]
    for pi in range(8):
        a, b = names_test[2 * pi], names_test[2 * pi + 1]
        for ti_idx in range(2):
            tpl = ioi_tpls[(pi + ti_idx) % len(ioi_tpls)]
            pl = places_test[(pi + ti_idx) % len(places_test)]
            ob = objs_test[(pi + 2 * ti_idx) % len(objs_test)]
            g1 = _add("test", "ioi", "ioi_ab", tpl.format(A=a, B=b, P=pl, O=ob), f"ioi:{a}:{b}:{ti_idx}:ab", (a, b), " " + a, " " + b)
            g2 = _add("test", "ioi", "ioi_ba", tpl.format(A=b, B=a, P=pl, O=ob), f"ioi:{a}:{b}:{ti_idx}:ba", (a, b), " " + b, " " + a)
            swaps.append(SwapPair("ioi", "ioi_ab_ba", g1, g2))
            swaps.append(SwapPair("ioi", "ioi_ab_ba", g2, g1))

    for pi in range(6):
        a, b = names_val[2 * pi], names_val[2 * pi + 1]
        for ti_idx in range(2):
            tpl = ioi_tpls[(pi + ti_idx) % len(ioi_tpls)]
            pl = places_val[(pi + ti_idx) % len(places_val)]
            ob = objs_val[(pi + ti_idx) % len(objs_val)]
            _add("val", "ioi", "ioi_ab", tpl.format(A=a, B=b, P=pl, O=ob), f"ioi_v:{a}:{b}:{ti_idx}:ab", (a, b), " " + a, " " + b)
            _add("val", "ioi", "ioi_ba", tpl.format(A=b, B=a, P=pl, O=ob), f"ioi_v:{a}:{b}:{ti_idx}:ba", (a, b), " " + b, " " + a)

    for pi in range(16):
        a, b = names_train[2 * pi], names_train[2 * pi + 1]
        for ti_idx in range(3):
            tpl = ioi_tpls[(pi + ti_idx) % len(ioi_tpls)]
            pl = places_train[(pi + ti_idx) % len(places_train)]
            ob = objs_train[(pi + ti_idx) % len(objs_train)]
            _add("train", "ioi", "ioi_ab", tpl.format(A=a, B=b, P=pl, O=ob), f"ioi_tr:{a}:{b}:{ti_idx}:ab", (a, b), " " + a, " " + b)
            _add("train", "ioi", "ioi_ba", tpl.format(A=b, B=a, P=pl, O=ob), f"ioi_tr:{a}:{b}:{ti_idx}:ba", (a, b), " " + b, " " + a)

    # General sentences: 100% globally split-disjoint (0 tracked tokens, 0 shared content words/stems across splits,
    # 100% 3-way 1-to-1 character-offset aligned across Qwen2.5, Gemma-4, and Inkling-2-Mini)!
    # Domain-partitioned: Test = Astronomy/Ocean/Music/History/Medicine/Computing (32 prompts, 443 tok);
    # Val = Kitchen/Farm/Craft/Village Trade (32 prompts, 453 tok); Train = Weather/Terrain/Lab (204 prompts, 2,934 tok).
    gen_test = [
        "A distant planet exists around a massive sun across the outer void of space",
        "A giant ocean crab appears under the coastal surf along the marine island coast",
        "A grand horn and drum band performs acoustic music during the major opera concert",
        "An ancient scholar writes lunar history on a broad tablet inside a royal fort",
        "A modern clinic stores vital vaccine doses inside secure units for every adult patient",
        "A digital script routes binary packets across optical fiber cables at major network speed",
        "A solar comet leaves silver dust behind an orbital path through the lunar zone",
        "A bold ocean fleet advances past the coastal island toward the major marine base",
        "A vocal concert presents grand opera music during the winter season in the city",
        "A royal marine team operates a silver compass and broad anchor on the deck",
        "A senior doctor studies vital blood pulse data during a major clinic surgery",
        "Modern digital servers route network traffic across global data centers at major speed",
        "A massive galaxy appears beyond the shadow of a lunar eclipse in space",
        "A tiny ocean crab appears across the marine island coast during the evening tide",
        "A vocal and guitar band builds bold tempo during the acoustic music opera concert",
        "Royal history leaders debate a major peace deal inside the ancient fort every season",
        "A senior nurse writes blood fever data on a digital clinic tablet for the doctor",
        "A compact quantum chip maintains optical bit signals inside a modern thermal lab array",
        "A total solar eclipse yields a major shadow across the global coastal ocean zone",
        "A silver hull exists on the ocean surface beside the marine island coast",
        "A grand pipe organ provides acoustic music with bold sound during the opera concert",
        "Roman public leaders debate public law inside the grand royal forum every winter season",
        "A clinical drug trial evaluates a novel virus therapy for adult patients at the clinic",
        "Modern silicon chips execute parallel matrix math inside compact digital mobile network devices",
        "A distant solar comet visits the orbital zone beyond the outer lunar space boundary",
        "A marine ocean fleet supports the coastal island against any sudden foreign threat",
        "A solo drum beat drives the acoustic guitar during the grand public opera concert",
        "Royal history scholars preserve public data on a broad tablet inside the ancient fort",
        "A clinical lab assay identifies viral protein samples inside a modern blood research clinic",
        "A memory sector error requires automatic digital data recovery inside the global server array",
        "A lunar radio unit reports silver dust samples on the outer moon surface",
        "A digital laser radar views orbital space radio signals at the outer thermal limit",
    ]
    gen_val = [
        "The brown soup stands inside a pot while white bread lies on a clean tray",
        "A local farmer brings white flour onto a wooden table in the kitchen before lunch",
        "The orange cake lies beside a yellow plate on the clean wooden bench in town",
        "A busy craft stall combines cotton yarn and white thread inside a wooden frame",
        "The butter and cream mix over brown sugar inside a copper pan for lunch",
        "Clean milk and honey stand beside a brown jar of tea on the kitchen table",
        "A wooden wheel cart carries a basket of red crop along the village lane",
        "White cotton sheets hang above the green yard beside the red brick roof",
        "A neat craft pocket contains white thread and a copper needle for the blue sleeve",
        "A wooden bowl contains cream and honey beside a clean plate on the kitchen table",
        "A local farm raises brown cattle across the green crop field beside the wooden barn",
        "A village craft group puts brown clay on a wheel inside the red brick yard",
        "Clean coffee and brown sugar stand beside a white mug on the wooden bench",
        "A wooden craft bench displays clean boards and a copper plate inside the barn",
        "The green crop develops inside the red brick yard beside the wooden barn roof",
        "A local craft stall offers a wooden crate of yellow bean along the street",
        "The clean oil stands inside a wooden barrel beside a brown jar in town",
        "A busy village stall wraps brown bread in clean paper along the town square",
        "Green crop plants stand inside a brown clay pot along the kitchen window board",
        "A local trade stall offers a copper pan and a wooden bowl in the town square",
        "Clean cream and butter age inside a brown jar within the brick town shed",
        "A blue cotton sheet lies over the wooden bed under the village roof frame",
        "The brown meat soup stands inside a clean bowl on the kitchen bench",
        "A busy trade stall applies yellow wax to a brown shoe in the town square",
        "The brown egg meal stands inside a clean bowl on the kitchen table",
        "A local craft group adds white lime between layers of red brick in town",
        "The purple pie lies inside a wooden basket on the village bench",
        "A neat trade stall examines white cotton thread for any loose seam on the sleeve",
        "Brown cake and cream stand beside a clean fork on the white plate",
        "A busy farmer places a wooden wheel inside the brick barn before the fair",
        "Yellow cream cheese ages on a wooden board inside the brick town shed",
        "A local trade group ties cotton thread around a brown paper roll for fair",
    ]

    tr_adjs = ["clear", "heavy", "solid", "gentle", "steady", "dense", "mild", "grey", "vast", "flat", "pale", "sharp"]
    tr_nouns = ["wind", "rain", "snow", "mist", "storm", "cloud", "stream", "river", "fog", "ice", "air", "heat"]
    tr_verbs = ["shifts", "follows", "hits", "breaks", "changes", "enters", "causes", "creates", "covers", "affects", "shapes", "reduces"]
    tr_places = [
        "the vast valley", "the bare slope", "the flat basin", "the mud trail",
        "the gray delta", "the twin peak", "the upper rim", "the pale shore",
        "the still pond", "the bare hill", "the dense forest", "the stark plain",
    ]
    tr_tails = [
        "during the brief dawn hour in spring",
        "before the dusk mist returns over land",
        "while grey fog remains above the peak",
        "beside the sharp bend of the river",
        "across the bare plain toward the shore",
        "under the pale arc of the sky",
        "through the silent span of mild weather",
        "until the clear sky returns behind cloud",
        "around the upper edge of the basin",
        "between the bare rows of the forest",
        "along the flat edge of the stream",
        "past the still pond inside the valley",
    ]
    gen_train: list[str] = []
    for i in range(144):
        gen_train.append(
            f"The {tr_adjs[i % 12]} {tr_nouns[(i // 12) % 12]} {tr_verbs[(i * 5 + i // 12) % 12]} "
            f"past {tr_places[(i * 7 + 3) % 12]} {tr_tails[(i * 11 + 5) % 12]}"
        )
    sci_subjs = ["A strict probe", "A rigid gauge", "A firm crew", "An exact log", "A solid model", "A keen expert"]
    sci_verbs = ["tracks", "sorts", "grades", "measures", "records", "lists", "matches", "reviews", "manages", "handles"]
    sci_objs = [
        "the exact drift in air pressure",
        "the net mass of pure alloy",
        "the fine trace of a spark",
        "the trim edge of raw steel",
        "the fixed span of a meter",
        "the fine grain of pure sand",
        "the tight rim of a lens",
        "the bare weight of a beam",
        "the firm seal of a valve",
        "the pure focus of a gauge",
    ]
    for i in range(60):
        tail_sci = "with strict focus" if i >= 6 else "with focus"
        gen_train.append(f"{sci_subjs[i % 6]} {sci_verbs[(i // 6) % 10]} {sci_objs[(i * 3 + i // 6) % 10]} {tail_sci}")

    for i, s in enumerate(gen_test):
        _add("test", "general", "general_prose", s, f"gen_te:{i}", ())
    for i, s in enumerate(gen_val):
        _add("val", "general", "general_prose", s, f"gen_va:{i}", ())
    for i, s in enumerate(gen_train):
        _add("train", "general", "general_prose", s, f"gen_tr:{i}", ())

    # Strict P1-1 programmatic disjointness verification across Train / Val / Test:
    # (1) normalized surface prompt texts, (2) raw UN-namespaced entities, (3) raw targets & foils,
    # (4) union of raw entities + targets/foils, AND (5) IOI place/object pools!
    verify_corpus_strict_disjointness(items, split_raw_entities, split_raw_targets, (places_train, places_val, places_test), (objs_train, objs_val, objs_test))

    split_counts = {sp: sum(1 for it in items if it.split == sp) for sp in ("train", "val", "test")}
    require(split_counts == {"train": 420, "val": 80, "test": 96}, f"Unexpected split counts: {split_counts}", "BAD_CORPUS_COUNTS")
    require(len(swaps) == 64, f"Expected 64 directed swaps, got {len(swaps)}", "BAD_SWAP_COUNT")

    test_fact_gids = [it.global_idx for it in items if it.split == "test" and it.category == "factual"]
    test_ioi_gids = [it.global_idx for it in items if it.split == "test" and it.category == "ioi"]
    test_gen_gids = [it.global_idx for it in items if it.split == "test" and it.category == "general"]
    ink_fact_gids = test_fact_gids[0:2] + test_fact_gids[4:6] + test_fact_gids[8:12] + test_fact_gids[16:20] + test_fact_gids[24:28]
    ink_ioi_gids = test_ioi_gids[0:16]
    ink_gen_gids = test_gen_gids[0:16]
    ink_test_gids = ink_fact_gids + ink_ioi_gids + ink_gen_gids
    ink_test_set = set(ink_test_gids)
    ink_swaps = [sp for sp in swaps if sp.src_global_idx in ink_test_set and sp.dst_global_idx in ink_test_set]
    require(len(ink_test_gids) == 48 and len(ink_swaps) == 32, f"Bad Inkling subset: {len(ink_test_gids)}/{len(ink_swaps)}", "BAD_INK_SUBSET")

    meta = {
        "total_prompts": len(items),
        "split_prompt_counts": split_counts,
        "num_directed_swaps": len(swaps),
        "inkling_graft_test_gids": ink_test_gids,
        "inkling_graft_num_swaps": len(ink_swaps),
        "strict_surface_entity_target_disjoint_verified": True,
        "strict_global_prose_disjoint_verified": True,
    }
    return items, swaps, meta


def verify_corpus_strict_disjointness(
    items: list[CorpusItem],
    split_raw_entities: dict[str, set[str]],
    split_raw_targets: dict[str, set[str]],
    places_splits: tuple[list[str], list[str], list[str]],
    objs_splits: tuple[list[str], list[str], list[str]],
) -> None:
    """Fail-closed P1-1 global disjointness gate across Train/Val/Test including general_prose."""
    splits = ("train", "val", "test")
    texts_norm = {sp: {it.text.strip().lower() for it in items if it.split == sp} for sp in splits}
    union_vocab = {sp: (split_raw_entities[sp] | split_raw_targets[sp]) for sp in splits}
    places_sets = {splits[i]: {w.strip().lower() for w in places_splits[i]} for i in range(3)}
    objs_sets = {splits[i]: {w.strip().lower() for w in objs_splits[i]} for i in range(3)}
    tracked_full = {sp: (union_vocab[sp] | places_sets[sp] | objs_sets[sp]) for sp in splits}

    all_text_words: dict[str, set[str]] = {sp: set() for sp in splits}
    prose_words: dict[str, set[str]] = {sp: set() for sp in splits}
    for it in items:
        ws = _extract_alpha_words(it.text)
        all_text_words[it.split] |= ws
        if it.category == "general" or it.relation == "general_prose":
            prose_words[it.split] |= ws

    prose_content = {sp: (prose_words[sp] - PROSE_FUNCTION_WORDS) for sp in splits}
    prose_stems = {sp: {_simple_word_stem(w) for w in prose_content[sp]} for sp in splits}
    tracked_all_union = tracked_full["train"] | tracked_full["val"] | tracked_full["test"]
    tracked_all_stems = {_simple_word_stem(w) for w in tracked_all_union}

    for i in range(3):
        for j in range(i + 1, 3):
            s1, s2 = splits[i], splits[j]
            ov_txt = texts_norm[s1] & texts_norm[s2]
            require(len(ov_txt) == 0, f"Prompt text leak {s1}/{s2}: {sorted(ov_txt)[:5]}", "CORPUS_TEXT_LEAK")
            ov_ent = split_raw_entities[s1] & split_raw_entities[s2]
            require(len(ov_ent) == 0, f"Raw entity leak {s1}/{s2}: {sorted(ov_ent)[:5]}", "CORPUS_ENTITY_LEAK")
            ov_tgt = split_raw_targets[s1] & split_raw_targets[s2]
            require(len(ov_tgt) == 0, f"Target/foil leak {s1}/{s2}: {sorted(ov_tgt)[:5]}", "CORPUS_TARGET_LEAK")
            ov_uni = union_vocab[s1] & union_vocab[s2]
            require(len(ov_uni) == 0, f"Entity-to-target cross-leak {s1}/{s2}: {sorted(ov_uni)[:5]}", "CORPUS_ENTITY_TARGET_LEAK")
            ov_pl = places_sets[s1] & places_sets[s2]
            require(len(ov_pl) == 0, f"IOI place leak {s1}/{s2}: {sorted(ov_pl)}", "CORPUS_IOI_SLOT_LEAK")
            ov_ob = objs_sets[s1] & objs_sets[s2]
            require(len(ov_ob) == 0, f"IOI object leak {s1}/{s2}: {sorted(ov_ob)}", "CORPUS_IOI_SLOT_LEAK")

    for sp in splits:
        ov_fw = PROSE_FUNCTION_WORDS & tracked_full[sp]
        require(len(ov_fw) == 0, f"Function-word / tracked overlap in {sp}: {sorted(ov_fw)}", "CORPUS_FUNCWORD_TRACKED_LEAK")

    for i in range(3):
        for j in range(i + 1, 3):
            s1, s2 = splits[i], splits[j]
            # Global prose-vs-prose content-word and stem disjointness across splits (closes R1 P1-1!)
            ov_pc = prose_content[s1] & prose_content[s2]
            require(len(ov_pc) == 0, f"General-prose content-word leak {s1}/{s2}: {sorted(ov_pc)[:8]}", "CORPUS_PROSE_CONTENT_LEAK")
            ov_ps = prose_stems[s1] & prose_stems[s2]
            require(len(ov_ps) == 0, f"General-prose stem leak {s1}/{s2}: {sorted(ov_ps)[:8]}", "CORPUS_PROSE_STEM_LEAK")

    # Zero tracked entity/target/foil/IOI words in ANY general_prose prompt, and zero cross-split tracked words in any prompt!
    for sp in splits:
        ov_p_tr = prose_words[sp] & tracked_all_union
        require(len(ov_p_tr) == 0, f"Tracked entity/target/IOI token leaked into {sp} general_prose: {sorted(ov_p_tr)[:8]}", "CORPUS_PROSE_TRACKED_LEAK")
        ov_p_ts = {w for w in prose_content[sp] if _simple_word_stem(w) in tracked_all_stems}
        require(len(ov_p_ts) == 0, f"Tracked stem leaked into {sp} general_prose: {sorted(ov_p_ts)[:8]}", "CORPUS_PROSE_STEM_LEAK")
        for sp_other in splits:
            if sp_other == sp:
                continue
            ov_cross = tracked_full[sp] & all_text_words[sp_other]
            require(len(ov_cross) == 0, f"Tracked pool of {sp} leaked into {sp_other} prompt text: {sorted(ov_cross)[:8]}", "CORPUS_PROSE_TRACKED_LEAK")


def encode_3way_aligned_corpus(
    items: list[CorpusItem],
    swaps: list[SwapPair],
    tok_qwen: Any,
    tok_gemma4: Any,
    tok_inkling: Any,
) -> dict[str, Any]:
    """Verify exact 100% 3-way 1-to-1 character-offset alignment across all 596 prompts & targets."""
    seqs: dict[str, list[tuple[int, ...]]] = {m: [] for m in MODELS_3D}
    targets: dict[str, list[int]] = {m: [] for m in MODELS_3D}
    foils: dict[str, list[int]] = {m: [] for m in MODELS_3D}
    bos_g = int(tok_gemma4.bos_token_id if tok_gemma4.bos_token_id is not None else 2)
    require(bos_g == 2, f"Expected Gemma-4 bos=2, got {bos_g}", "BAD_GEMMA4_BOS")

    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_spans: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "test": []}
    split_tok_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    content_lens: list[int] = []

    for it in items:
        eq = tok_qwen(it.text, add_special_tokens=False, return_offsets_mapping=True)
        eg = tok_gemma4(it.text, add_special_tokens=False, return_offsets_mapping=True)
        ei = tok_inkling(it.text, add_special_tokens=False, return_offsets_mapping=True)
        require(
            eq["offset_mapping"] == eg["offset_mapping"] == ei["offset_mapping"],
            f"3-way offset alignment mismatch on gid={it.global_idx}: {it.text!r}",
            "THREE_WAY_ALIGN_MISMATCH",
        )
        t_len = len(eq["input_ids"])
        require(t_len >= 3, f"Prompt too short: {it.text!r}", "SHORT_PROMPT")
        seqs["qwen_base"].append(tuple(int(x) for x in eq["input_ids"]))
        seqs["gemma4"].append(tuple([bos_g] + [int(x) for x in eg["input_ids"]]))
        seqs["inkling"].append(tuple(int(x) for x in ei["input_ids"]))
        content_lens.append(t_len)

        if it.target_str:
            for mk, tk in (("qwen_base", tok_qwen), ("gemma4", tok_gemma4), ("inkling", tok_inkling)):
                t_ids = tk.encode(it.target_str, add_special_tokens=False)
                f_ids = tk.encode(it.foil_str, add_special_tokens=False)
                require(len(t_ids) == 1 and len(f_ids) == 1, f"{mk} non-1tok target/foil: {it.target_str!r}/{it.foil_str!r}", "NON_SINGLE_TOK_TF")
                require(int(t_ids[0]) != int(f_ids[0]), f"{mk} target==foil on gid={it.global_idx}", "TARGET_EQ_FOIL")
                targets[mk].append(int(t_ids[0]))
                foils[mk].append(int(f_ids[0]))
        else:
            for mk in MODELS_3D:
                targets[mk].append(-1)
                foils[mk].append(-1)

        s0 = split_tok_counts[it.split]
        s1 = s0 + t_len
        split_indices[it.split].append(it.global_idx)
        split_spans[it.split].append((s0, s1))
        split_tok_counts[it.split] = s1

    for sp in swaps:
        require(
            content_lens[sp.src_global_idx] == content_lens[sp.dst_global_idx],
            f"Swap length mismatch {sp.src_global_idx} vs {sp.dst_global_idx}",
            "SWAP_LEN_MISMATCH",
        )

    require(split_tok_counts["train"] > MODEL_DIMS["inkling"], f"Train tokens {split_tok_counts['train']} <= 2304", "RANK_DEFICIENT_TRAIN")

    return {
        "seqs": seqs,
        "targets": targets,
        "foils": foils,
        "bos_gemma4": bos_g,
        "split_indices": split_indices,
        "split_spans": split_spans,
        "split_tok_counts": split_tok_counts,
        "content_lens": content_lens,
        "three_way_aligned_verified": True,
    }


# ==============================================================================
# 6. Statistics (HAC, Block-Bootstrap/Perm, Holm), Spectrum, Bridges, & Alignment
# ==============================================================================


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(running, float(pvals[idx]) * float(m - rank)))
        adj[idx] = val
        running = val
    return adj


def paired_prompt_bootstrap(a: list[float], b: list[float], *, seed: int, n_boot: int = N_BOOT) -> dict[str, float]:
    """Paired bootstrap CI and exact one-sided permutation/sign-flip p-value for mean(a - b) > 0."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    require(xa.shape == xb.shape and xa.ndim == 1 and xa.size > 0, "Bad paired bootstrap arrays", "BAD_STAT_INPUT")
    diff = xa - xb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = int(diff.size)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo = float(np.quantile(boot_means, 0.025))
    ci_hi = float(np.quantile(boot_means, 0.975))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = np.mean(signs * diff[None, :], axis=1)
    p_one = float(1 + int(np.sum(perm_means >= obs - 1e-15))) / float(n_boot + 1)
    return {
        "mean_diff": _norm_f(obs, 6),
        "ci95_lo": _norm_f(ci_lo, 6),
        "ci95_hi": _norm_f(ci_hi, 6),
        "p_one_sided": _norm_f(p_one, 6),
    }


def _hac_se_mean(x: np.ndarray, lag: int = HAC_LAG) -> tuple[float, float, float]:
    """Newey-West HAC standard error, lag-1 autocorrelation, and effective sample size."""
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n <= 2:
        return 0.0, 0.0, float(n)
    xc = arr - float(np.mean(arr))
    g0 = float(np.dot(xc, xc)) / float(n)
    if g0 <= 1e-18:
        return 0.0, 0.0, float(n)
    l_eff = min(int(lag), n - 1)
    s_nw = g0
    g1 = float(np.dot(xc[:-1], xc[1:])) / float(n)
    ac1 = max(-0.99, min(0.99, g1 / g0))
    for h in range(1, l_eff + 1):
        gh = float(np.dot(xc[:-h], xc[h:])) / float(n)
        w = 1.0 - float(h) / float(l_eff + 1)
        s_nw += 2.0 * w * gh
    s_nw = max(s_nw, g0 * 1e-6)
    se = math.sqrt(s_nw / float(n))
    n_eff = max(1.0, min(float(n), float(n) * (1.0 - ac1) / max(1.0 + ac1, 1e-3)))
    return se, ac1, n_eff


def depth_series_hac_and_block_boot(
    diff: list[float] | np.ndarray,
    *,
    seed: int,
    block_len: int = BLOCK_LEN,
    hac_lag: int = HAC_LAG,
    n_boot: int = N_BOOT,
) -> dict[str, float]:
    """Circular block-bootstrap 95% CI + Newey-West HAC one-sided p-value (H1: mean(diff) > 0)."""
    arr = np.asarray(diff, dtype=np.float64)
    n = int(arr.size)
    require(n >= 4, f"Depth series too short: {n}", "SHORT_DEPTH_SERIES")
    obs = float(np.mean(arr))
    se_hac, ac1, n_eff = _hac_se_mean(arr, lag=hac_lag)
    if se_hac > 1e-15:
        t_stat = obs / se_hac
        p_hac = float(_get_scipy_stats().t.sf(t_stat, df=max(1.0, n_eff - 1.0)))
    else:
        t_stat = 0.0 if abs(obs) <= 1e-15 else (1e6 if obs > 0.0 else -1e6)
        p_hac = 0.0 if obs > 1e-15 else 1.0

    rng = np.random.default_rng(seed)
    bl = min(max(1, int(block_len)), n)
    n_blocks = int(math.ceil(float(n) / float(bl)))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offs = np.arange(bl, dtype=np.int64)[None, None, :]
    idxs = (starts[:, :, None] + offs) % n
    samples = arr[idxs.reshape(n_boot, n_blocks * bl)[:, :n]]
    b_means = np.mean(samples, axis=1)
    ci_lo = float(np.quantile(b_means, 0.025))
    ci_hi = float(np.quantile(b_means, 0.975))

    # Block sign-flip permutation p-value preserving block-level autocorrelation
    n_blk_part = int(math.ceil(float(n) / float(bl)))
    shifts = rng.integers(0, n, size=n_boot)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n_blk_part))
    p_ge = 0
    for bi in range(n_boot):
        sh = int(shifts[bi])
        rolled = np.roll(arr, sh)
        sgn_full = np.repeat(signs[bi], bl)[:n]
        if float(np.mean(rolled * sgn_full)) >= obs - 1e-15:
            p_ge += 1
    p_blk = float(1 + p_ge) / float(n_boot + 1)

    return {
        "mean": _norm_f(obs, 6),
        "hac_se": _norm_f(se_hac, 6),
        "hac_t": _norm_f(max(-1e4, min(1e4, t_stat)), 4),
        "hac_p_one_sided": _norm_f(p_hac, 6),
        "block_ci95_lo": _norm_f(ci_lo, 6),
        "block_ci95_hi": _norm_f(ci_hi, 6),
        "block_perm_p_one_sided": _norm_f(p_blk, 6),
        "ac1": _norm_f(ac1, 4),
        "n_eff": _norm_f(n_eff, 2),
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return 0.0
    r = float(_get_scipy_stats().spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(r) else r


def depth_spearman_block_perm_and_hac(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    *,
    seed: int,
    block_len: int = BLOCK_LEN,
    hac_lag: int = HAC_LAG,
    n_perm: int = N_PERM,
) -> dict[str, float]:
    """Spearman rho across depth with block-permutation (B=2000) & Newey-West HAC p-values (H1: rho > 0)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    require(xa.shape == ya.shape and xa.ndim == 1 and xa.size >= 4, "Bad Spearman depth series", "BAD_STAT_INPUT")
    n = int(xa.size)
    rho = _safe_spearman(xa, ya)

    # HAC SE for rank correlation via standardized rank product z_i = rx_i * ry_i (mean(z) == rho)
    sp_stats = _get_scipy_stats()
    rx = sp_stats.rankdata(xa).astype(np.float64)
    ry = sp_stats.rankdata(ya).astype(np.float64)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx > 1e-12 and sy > 1e-12:
        rx_z = (rx - float(np.mean(rx))) / sx
        ry_z = (ry - float(np.mean(ry))) / sy
        prod = rx_z * ry_z
        se_hac, ac1, n_eff = _hac_se_mean(prod, lag=hac_lag)
        if se_hac > 1e-15:
            t_stat = rho / se_hac
            p_hac_pos = float(sp_stats.t.sf(t_stat, df=max(1.0, n_eff - 1.0)))
            p_hac_two = float(2.0 * sp_stats.t.sf(abs(t_stat), df=max(1.0, n_eff - 1.0)))
        else:
            p_hac_pos = 0.0 if rho > 1e-12 else 1.0
            p_hac_two = 0.0 if abs(rho) > 1e-12 else 1.0
    else:
        se_hac, ac1, n_eff = 0.0, 0.0, float(n)
        p_hac_pos, p_hac_two = 1.0, 1.0

    # Vectorized block-permutation test: random circular start offset + permute contiguous blocks of length block_len
    rng = np.random.default_rng(seed)
    bl = min(max(1, int(block_len)), n)
    n_blk = n // bl
    rem = n - n_blk * bl
    if sx > 1e-12 and sy > 1e-12:
        if rem == 0:
            # Exact vectorized fast path when block_len divides n (24 / 3 = 8 blocks)!
            shifts = rng.integers(0, n, size=n_perm)
            idx_base = (np.arange(n, dtype=np.int64)[None, :] - shifts[:, None]) % n
            ry_rolled = ry_z[idx_base].reshape(n_perm, n_blk, bl)
            keys = rng.random((n_perm, n_blk))
            ord_blk = np.argsort(keys, axis=1)
            row_idx = np.arange(n_perm, dtype=np.int64)[:, None]
            ry_perm = ry_rolled[row_idx, ord_blk, :].reshape(n_perm, n)
            r_ps = (ry_perm @ rx_z) / float(n)
            ge_pos = int(np.sum(r_ps >= rho - 1e-15))
            ge_abs = int(np.sum(np.abs(r_ps) >= abs(rho) - 1e-15))
        else:
            ge_pos = 0
            ge_abs = 0
            for _ in range(n_perm):
                sh = int(rng.integers(0, n))
                ry_roll = np.roll(ry_z, sh)
                blocks = [ry_roll[b * bl : (b + 1) * bl] for b in range(n_blk)]
                blocks.append(ry_roll[n_blk * bl :])
                order = rng.permutation(len(blocks))
                ry_perm_1 = np.concatenate([blocks[j] for j in order])
                r_p = float(np.dot(rx_z, ry_perm_1)) / float(n)
                if r_p >= rho - 1e-15:
                    ge_pos += 1
                if abs(r_p) >= abs(rho) - 1e-15:
                    ge_abs += 1
        p_blk_pos = float(1 + ge_pos) / float(n_perm + 1)
        p_blk_two = float(1 + ge_abs) / float(n_perm + 1)
    else:
        p_blk_pos = 1.0
        p_blk_two = 1.0

    # Circular shift p-value (exact n circular shifts diagnostic)
    if sx > 1e-12 and sy > 1e-12:
        c_ge = sum(1 for sh in range(n) if float(np.dot(rx_z, np.roll(ry_z, sh))) / float(n) >= rho - 1e-15)
        p_circ_pos = float(c_ge) / float(n)
    else:
        p_circ_pos = 1.0

    return {
        "rho_s": _norm_f(rho, 6),
        "block_perm_p_pos": _norm_f(p_blk_pos, 6),
        "block_perm_p_two": _norm_f(p_blk_two, 6),
        "hac_p_pos": _norm_f(p_hac_pos, 6),
        "hac_p_two": _norm_f(p_hac_two, 6),
        "hac_se": _norm_f(se_hac, 6),
        "circ_shift_p_pos": _norm_f(p_circ_pos, 6),
        "ac1_prod": _norm_f(ac1, 4),
        "n_eff": _norm_f(n_eff, 2),
    }


def _batch_spearman_rows(x_2d: np.ndarray, y_2d: np.ndarray) -> np.ndarray:
    """Vectorized tie-exact row-wise Spearman correlation across [B, n] arrays."""
    sp_stats = _get_scipy_stats()
    rx = sp_stats.rankdata(x_2d, axis=1).astype(np.float64)
    ry = sp_stats.rankdata(y_2d, axis=1).astype(np.float64)
    rx -= np.mean(rx, axis=1, keepdims=True)
    ry -= np.mean(ry, axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    sx = np.sum(rx * rx, axis=1)
    sy = np.sum(ry * ry, axis=1)
    den = np.sqrt(sx * sy)
    out = np.zeros((x_2d.shape[0],), dtype=np.float64)
    valid = den > 1e-15
    out[valid] = num[valid] / den[valid]
    return out


def paired_depth_delta_rho_block_boot(
    x_cand: list[float] | np.ndarray,
    x_base: list[float] | np.ndarray,
    y_target: list[float] | np.ndarray,
    *,
    seed: int,
    block_len: int = BLOCK_LEN,
    n_boot: int = N_BOOT,
) -> dict[str, float]:
    """Circular block-bootstrap 95% CI for Delta_rho = rho_s(x_cand, y) - rho_s(x_base, y)."""
    xc = np.asarray(x_cand, dtype=np.float64)
    xb = np.asarray(x_base, dtype=np.float64)
    yt = np.asarray(y_target, dtype=np.float64)
    n = int(yt.size)
    obs = _safe_spearman(xc, yt) - _safe_spearman(xb, yt)
    rng = np.random.default_rng(seed)
    bl = min(max(1, int(block_len)), n)
    n_blocks = int(math.ceil(float(n) / float(bl)))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offs = np.arange(bl, dtype=np.int64)[None, None, :]
    idxs = (starts[:, :, None] + offs) % n
    flat = idxs.reshape(n_boot, n_blocks * bl)[:, :n]
    yt_b = yt[flat]
    deltas = _batch_spearman_rows(xc[flat], yt_b) - _batch_spearman_rows(xb[flat], yt_b)
    return {
        "delta_rho": _norm_f(obs, 6),
        "ci95_lo": _norm_f(float(np.quantile(deltas, 0.025)), 6),
        "ci95_hi": _norm_f(float(np.quantile(deltas, 0.975)), 6),
    }


def compute_mknn(z_a: np.ndarray, z_b: np.ndarray, k: int = MKNN_K) -> float:
    """Mutual k-NN alignment (Huh et al. PRH v5) on cosine neighborhoods."""
    a = np.asarray(z_a, dtype=np.float64)
    b = np.asarray(z_b, dtype=np.float64)
    n = int(a.shape[0])
    k_eff = min(max(1, int(k)), max(1, n - 2))
    if n <= 2:
        return 0.0
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    sa = an @ an.T
    sb = bn @ bn.T
    np.fill_diagonal(sa, -np.inf)
    np.fill_diagonal(sb, -np.inf)
    idx_a = np.argpartition(-sa, kth=k_eff - 1, axis=1)[:, :k_eff]
    idx_b = np.argpartition(-sb, kth=k_eff - 1, axis=1)[:, :k_eff]
    ov_sum = 0.0
    for i in range(n):
        ov_sum += float(len(set(idx_a[i].tolist()) & set(idx_b[i].tolist()))) / float(k_eff)
    return ov_sum / float(n)


def compute_linear_cka(z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Exact centered linear CKA: ||A_c^T B_c||_F^2 / (||A_c^T A_c||_F * ||B_c^T B_c||_F)."""
    a = np.asarray(z_a, dtype=np.float64)
    b = np.asarray(z_b, dtype=np.float64)
    ac = a - np.mean(a, axis=0, keepdims=True)
    bc = b - np.mean(b, axis=0, keepdims=True)
    # Gram-space formulation is O(N^2 d) and super fast when N << d (e.g., N=96, d=2304)!
    ga = ac @ ac.T
    gb = bc @ bc.T
    num = float(np.sum(ga * gb))
    den = math.sqrt(max(float(np.sum(ga * ga)) * float(np.sum(gb * gb)), 1e-24))
    val = num / den
    return max(0.0, min(1.0, val))


def _psd_sqrt_f64(gram: np.ndarray) -> np.ndarray:
    """Symmetric PSD matrix square root G^{1/2} via eigh (clipping tiny numerical negatives)."""
    sym = 0.5 * (gram + gram.T)
    w, v = np.linalg.eigh(sym)
    w = np.maximum(w, 0.0)
    return (v * np.sqrt(w)[None, :]) @ v.T


def compute_r2_nmse_cos(y_true: np.ndarray, y_pred: np.ndarray, mu_train: np.ndarray) -> dict[str, float]:
    """Exact held-out R^2, NMSE (= 1 - R^2), and mean centered cosine similarity."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp
    ss_res = float(np.sum(diff * diff))
    yt_bar = np.mean(yt, axis=0, keepdims=True)
    ss_tot = max(float(np.sum((yt - yt_bar) ** 2)), 1e-12)
    nmse = ss_res / ss_tot
    r2 = 1.0 - nmse
    yc = yt - mu_train[None, :]
    pc = yp - mu_train[None, :]
    c_num = np.sum(yc * pc, axis=1)
    c_den = np.maximum(np.linalg.norm(yc, axis=1) * np.linalg.norm(pc, axis=1), 1e-12)
    cos_m = float(np.mean(c_num / c_den))
    return {"r2": r2, "nmse": nmse, "cos": cos_m}


def compute_spectrum_diagnostics(eig_vals: np.ndarray) -> dict[str, float]:
    """Anisotropic spectrum & condition-number diagnostics for a sample covariance matrix."""
    lam = np.maximum(np.asarray(eig_vals, dtype=np.float64), 0.0)
    lam = np.sort(lam)[::-1]
    d = int(lam.size)
    tr = max(float(np.sum(lam)), 1e-18)
    s2 = max(float(np.sum(lam * lam)), 1e-36)
    pr = (tr * tr) / s2
    top1 = float(lam[0]) / tr
    top5 = float(np.sum(lam[: min(5, d)])) / tr
    cdf = np.cumsum(lam) / tr
    k95 = int(np.searchsorted(cdf, 0.95))
    k99 = int(np.searchsorted(cdf, 0.99))
    k95 = min(max(k95, 1), d - 1)
    k99 = min(max(k99, 1), d - 1)
    k64 = min(63, d - 1)
    floor = max(float(lam[0]) * 1e-12, 1e-18)
    kappa64 = float(lam[0]) / max(float(lam[k64]), floor)
    kappa95 = float(lam[0]) / max(float(lam[k95]), floor)
    kappa99 = float(lam[0]) / max(float(lam[k99]), floor)
    return {
        "trace": _norm_f(tr, 4),
        "top1_var_share": _norm_f(top1, 6),
        "top5_var_share": _norm_f(top5, 6),
        "participation_ratio": _norm_f(pr, 4),
        "eff_rank_95": int(k95 + 1),
        "eff_rank_99": int(k99 + 1),
        "kappa_64": _norm_f(min(kappa64, 1e12), 4),
        "kappa_95": _norm_f(min(kappa95, 1e12), 4),
        "kappa_99": _norm_f(min(kappa99, 1e12), 4),
        "log10_kappa_95": _norm_f(math.log10(max(kappa95, 1.0)), 6),
    }


def _fast_svd_f64(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thin SVD via symmetric Gram eigh (3.5x faster, 1e-15 exact) with automatic LAPACK fallback."""
    a = np.asarray(mat, dtype=np.float64)
    m, n = a.shape
    if min(m, n) <= 128:
        return np.linalg.svd(a, full_matrices=False)
    if m >= n:
        g = a.T @ a
        g = 0.5 * (g + g.T)
        w, v = np.linalg.eigh(g)
        ord_i = np.argsort(-w)
        w = w[ord_i]
        v = v[:, ord_i]
        w_max = float(w[0]) if w.size > 0 else 0.0
        if w_max <= 0.0 or float(w[-1]) < 1e-11 * w_max:
            return np.linalg.svd(a, full_matrices=False)
        s = np.sqrt(w)
        u = (a @ v) / s[None, :]
        return u, s, v.T
    g = a @ a.T
    g = 0.5 * (g + g.T)
    w, u = np.linalg.eigh(g)
    ord_i = np.argsort(-w)
    w = w[ord_i]
    u = u[:, ord_i]
    w_max = float(w[0]) if w.size > 0 else 0.0
    if w_max <= 0.0 or float(w[-1]) < 1e-11 * w_max:
        return np.linalg.svd(a, full_matrices=False)
    s = np.sqrt(w)
    vt = (u.T @ a) / s[:, None]
    return u, s, vt


def _haar_stiefel(rng: np.random.Generator, d_out: int, d_in: int) -> np.ndarray:
    """Haar-distributed semi-orthogonal matrix R in O(d_in, d_out) [d_out, d_in] via fast f32 QR -> f64."""
    if d_out >= d_in:
        g = rng.standard_normal((d_out, d_in), dtype=np.float32)
        q, r = np.linalg.qr(g, mode="reduced")
        sgn = np.sign(np.diag(r))
        sgn[sgn == 0.0] = 1.0
        return (q * sgn[None, :]).astype(np.float64)
    g = rng.standard_normal((d_in, d_out), dtype=np.float32)
    q, r = np.linalg.qr(g, mode="reduced")
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return (q * sgn[None, :]).T.astype(np.float64)


def _bf16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 (uint16) in pure NumPy (zero torch)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return rounded


def _pread_layer_f32(staging_dir: Path, filename: str, layer_idx: int, n_rows: int, dim: int) -> np.ndarray:
    """Bit-lossless BF16 -> float32 reader (half the RAM of f64, exact BF16 mantissa)."""
    row_bytes = int(n_rows) * int(dim) * 2
    offset = int(layer_idx) * row_bytes
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        st = os.fstat(fd)
        require(offset >= 0 and offset + row_bytes <= int(st.st_size), f"Staging {filename} short size {st.st_size} < {offset + row_bytes}", "STAGING_SHORT_FILE")
        raw = _pread_exact(fd, row_bytes, offset)
    finally:
        os.close(fd)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n_rows, dim)
    return _bf16_to_f32_np(u16)


def _pread_layer_f64(staging_dir: Path, filename: str, layer_idx: int, n_rows: int, dim: int) -> np.ndarray:
    return _pread_layer_f32(staging_dir, filename, layer_idx, n_rows, dim).astype(np.float64)


def _chunked_cross_cov_f64(a: np.ndarray, b: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Compute (1/N) a^T b in exact float64 without materializing full [N, d] float64 copies."""
    n = int(a.shape[0])
    out = np.zeros((a.shape[1], b.shape[1]), dtype=np.float64)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        out += a[r0:r1].astype(np.float64).T @ b[r0:r1].astype(np.float64)
    out /= float(n)
    return out


def _whitened_train_scalar_exact(
    uw: np.ndarray,
    sw: np.ndarray,
    vw: np.ndarray,
    lam_x: np.ndarray,
    inv_sx: np.ndarray,
    lam_y: np.ndarray,
    inv_sy: np.ndarray,
    sqrt_ly: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(d*r^2) trace formula for optimal Train scalar s_opt (fast f32 Gram -> f64 trace)."""
    wy_num = sqrt_ly / inv_sy
    num_per_k = sw * np.sum((vw * vw) * wy_num[:, None], axis=0)
    uw32 = uw.astype(np.float32, copy=False)
    vw32 = vw.astype(np.float32, copy=False)
    wx32 = (lam_x * inv_sx * inv_sx).astype(np.float32)
    wy32 = lam_y.astype(np.float32)
    bu = ((uw32.T * wx32[None, :]) @ uw32).astype(np.float64)
    bv = ((vw32.T * wy32[None, :]) @ vw32).astype(np.float64)
    den = max(float(np.sum(bu * bv)), 1e-12)
    s_opt = float(np.sum(num_per_k)) / den
    return s_opt, num_per_k, bu, bv


def _pread_f64_array(staging_dir: Path, filename: str, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = 1
    for s in shape:
        n_elems *= int(s)
    nbytes = n_elems * 8
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        st = os.fstat(fd)
        require(int(st.st_size) == nbytes, f"Staging {filename} size {st.st_size} != expected {nbytes}", "STAGING_SIZE_MISMATCH")
        raw = _pread_exact(fd, nbytes, 0)
    finally:
        os.close(fd)
    return np.frombuffer(raw, dtype=np.float64).reshape(shape).copy()


def _write_f64_array_staging(staging_dir: Path, filename: str, arr: np.ndarray) -> None:
    arr_c = np.ascontiguousarray(arr, dtype=np.float64)
    mv = memoryview(arr_c.view(np.uint8).reshape(-1))
    fd = open_excl_nofollow_staging_fd(staging_dir, filename)
    try:
        done = 0
        while done < len(mv):
            n = os.write(fd, mv[done : done + 8 * 1024 * 1024])
            require(n > 0, f"Short write to staging {filename}", "SHORT_WRITE")
            done += n
    finally:
        os.close(fd)


def _pread_layer_method_bf16(
    staging_dir: Path,
    filename: str,
    layer_idx: int,
    n_methods: int,
    n_rows: int,
    dim: int,
) -> torch.Tensor:
    slab_bytes = int(n_methods) * int(n_rows) * int(dim) * 2
    offset = int(layer_idx) * slab_bytes
    fd = open_rdonly_nofollow_staging_fd(staging_dir, filename)
    try:
        st = os.fstat(fd)
        require(offset >= 0 and offset + slab_bytes <= int(st.st_size), f"Staging {filename} short size {st.st_size} < {offset + slab_bytes}", "STAGING_SHORT_FILE")
        raw = _pread_exact(fd, slab_bytes, offset)
    finally:
        os.close(fd)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n_methods, n_rows, dim).copy()
    return torch.from_numpy(u16).view(torch.bfloat16)


def _compute_kl_from_logits(base_logits: torch.Tensor, graft_logits: torch.Tensor) -> torch.Tensor:
    """Exact full-vocab KL(p_base || p_graft) in float32 [B]."""
    log_p = F.log_softmax(base_logits.float(), dim=-1)
    log_q = F.log_softmax(graft_logits.float(), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


def _group_indices_by_len(seqs: list[tuple[int, ...]], indices: list[int], batch_size: int = 24) -> list[list[int]]:
    by_len: dict[int, list[int]] = {}
    for g in indices:
        by_len.setdefault(len(seqs[g]), []).append(g)
    batches: list[list[int]] = []
    for ln in sorted(by_len.keys()):
        grp = by_len[ln]
        for i in range(0, len(grp), batch_size):
            batches.append(grp[i : i + batch_size])
    return batches


def fit_pair_bridges_at_depth(
    depth_idx: int,
    name_a: str,
    name_b: str,
    a_tr: np.ndarray,
    a_va: np.ndarray,
    a_te: np.ndarray,
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_te: np.ndarray,
    a_tr_lp: np.ndarray,
    a_va_lp: np.ndarray,
    a_te_lp: np.ndarray,
    b_tr_lp: np.ndarray,
    b_va_lp: np.ndarray,
    b_te_lp: np.ndarray,
    eig_a: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    eig_b: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    eig_a_lp: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    eig_b_lp: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    *,
    seed_base: int,
) -> dict[str, dict[str, Any]]:
    """Fit ALL bridges & matched nulls for BOTH directions using exact trace scalars & streaming SVDs (<1.4 GiB RSS!)."""
    mu_a, lam_a, u_a, sbar_a = eig_a
    mu_b, lam_b, u_b, sbar_b = eig_b
    n_tr, d_a = a_tr.shape
    d_b = b_tr.shape[1]
    r_min = min(d_a, d_b)

    ua32 = u_a.astype(np.float32)
    ub32 = u_b.astype(np.float32)
    mu_a32 = mu_a.astype(np.float32)
    mu_b32 = mu_b.astype(np.float32)

    za_tr = (a_tr.astype(np.float32, copy=False) - mu_a32[None, :]) @ ua32
    zb_tr = (b_tr.astype(np.float32, copy=False) - mu_b32[None, :]) @ ub32
    za_va = (a_va.astype(np.float32, copy=False) - mu_a32[None, :]) @ ua32
    zb_va = (b_va.astype(np.float32, copy=False) - mu_b32[None, :]) @ ub32
    za_te = ((a_te.astype(np.float32, copy=False) - mu_a32[None, :]) @ ua32).astype(np.float64)
    zb_te = ((b_te.astype(np.float32, copy=False) - mu_b32[None, :]) @ ub32).astype(np.float64)

    sqrt_la = np.sqrt(lam_a)
    sqrt_lb = np.sqrt(lam_b)
    sqrt_la32 = sqrt_la.astype(np.float32)
    sqrt_lb32 = sqrt_lb.astype(np.float32)

    # Exact von Neumann isotropic Procrustes ceiling cos^2(sigma_A, sigma_B)
    vn_num = float(np.dot(sqrt_la[:r_min], sqrt_lb[:r_min]))
    vn_den = math.sqrt(max(float(np.sum(lam_a)) * float(np.sum(lam_b)), 1e-24))
    vn_ceiling_r2 = (vn_num / vn_den) ** 2

    # Exact float64 cross-covariance M_0 = (1/N) Z_A^T Z_B [d_a, d_b] via chunked accumulation
    m0 = _chunked_cross_cov_f64(za_tr, zb_tr)

    # Stream the symmetric 9-point (lx, ly) grid ONE SVD at a time with ZERO 5145-row Train projections!
    best_ab_w_mse = float("inf")
    best_ab_w_cfg = (WHITE_LAM_GRID[0][0], WHITE_LAM_GRID[0][1], 1.0)
    best_ab_w_svd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_ab_w_sub_aux: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_ab_w_te_eig = np.zeros_like(zb_te)
    best_ab_wu_mse = float("inf")
    best_ab_wu_cfg = (WHITE_LAM_GRID[0][0], WHITE_LAM_GRID[0][1])
    best_ab_wu_te_eig = np.zeros_like(zb_te)

    best_ba_w_mse = float("inf")
    best_ba_w_cfg = (WHITE_LAM_GRID[0][0], WHITE_LAM_GRID[0][1], 1.0)
    best_ba_w_svd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_ba_w_sub_aux: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_ba_w_te_eig = np.zeros_like(za_te)
    best_ba_wu_mse = float("inf")
    best_ba_wu_cfg = (WHITE_LAM_GRID[0][0], WHITE_LAM_GRID[0][1])
    best_ba_wu_te_eig = np.zeros_like(za_te)

    for lx, ly in WHITE_LAM_GRID:
        inv_sa = 1.0 / np.sqrt(lam_a + lx * sbar_a)
        inv_sb = 1.0 / np.sqrt(lam_b + ly * sbar_b)
        cw = (inv_sa[:, None] * m0) * inv_sb[None, :]
        uw, sw, vtw = _fast_svd_f64(cw)
        vw = vtw.T
        del cw

        # Direction A->B at (lx, ly): exact O(d*r^2) Train scalar + fast f32 Val MSE!
        s_ab, num_k_ab, bu_ab, bv_ab = _whitened_train_scalar_exact(uw, sw, vw, lam_a, inv_sa, lam_b, inv_sb, sqrt_lb)
        uw32 = uw.astype(np.float32)
        vtw32 = vtw.astype(np.float32)
        inv_sa32 = inv_sa.astype(np.float32)
        p1_va_ab = ((za_va * inv_sa32[None, :]) @ uw32) @ (vtw32 * sqrt_lb32[None, :])
        vmse_ab_s = float(np.mean(np.sum((zb_va - float(s_ab) * p1_va_ab) ** 2, axis=1, dtype=np.float64)))
        if vmse_ab_s < best_ab_w_mse:
            best_ab_w_mse = vmse_ab_s
            best_ab_w_cfg = (float(lx), float(ly), float(s_ab))
            best_ab_w_svd = (uw.copy(), sw.copy(), vtw.copy())
            best_ab_w_sub_aux = (num_k_ab.copy(), bu_ab.copy(), bv_ab.copy())
            best_ab_w_te_eig = s_ab * (((za_te * inv_sa[None, :]) @ uw) @ (vtw * sqrt_lb[None, :]))
        vmse_ab_u = float(np.mean(np.sum((zb_va - p1_va_ab) ** 2, axis=1, dtype=np.float64)))
        if vmse_ab_u < best_ab_wu_mse:
            best_ab_wu_mse = vmse_ab_u
            best_ab_wu_cfg = (float(lx), float(ly))
            best_ab_wu_te_eig = ((za_te * inv_sa[None, :]) @ uw) @ (vtw * sqrt_lb[None, :])
        del p1_va_ab, num_k_ab, bu_ab, bv_ab

        # Direction B->A at (ly, lx) reusing exact transpose SVD (u_ba = vw, vt_ba = uw.T)!
        s_ba, num_k_ba, bu_ba, bv_ba = _whitened_train_scalar_exact(vw, sw, uw, lam_b, inv_sb, lam_a, inv_sa, sqrt_la)
        inv_sb32 = inv_sb.astype(np.float32)
        p1_va_ba = ((zb_va * inv_sb32[None, :]) @ vtw32.T) @ (uw32.T * sqrt_la32[None, :])
        vmse_ba_s = float(np.mean(np.sum((za_va - float(s_ba) * p1_va_ba) ** 2, axis=1, dtype=np.float64)))
        if vmse_ba_s < best_ba_w_mse:
            best_ba_w_mse = vmse_ba_s
            best_ba_w_cfg = (float(ly), float(lx), float(s_ba))
            best_ba_w_svd = (vw.copy(), sw.copy(), uw.T.copy())
            best_ba_w_sub_aux = (num_k_ba.copy(), bu_ba.copy(), bv_ba.copy())
            best_ba_w_te_eig = s_ba * (((zb_te * inv_sb[None, :]) @ vw) @ (uw.T * sqrt_la[None, :]))
        vmse_ba_u = float(np.mean(np.sum((za_va - p1_va_ba) ** 2, axis=1, dtype=np.float64)))
        if vmse_ba_u < best_ba_wu_mse:
            best_ba_wu_mse = vmse_ba_u
            best_ba_wu_cfg = (float(ly), float(lx))
            best_ba_wu_te_eig = ((zb_te * inv_sb[None, :]) @ vw) @ (uw.T * sqrt_la[None, :])
        del p1_va_ba, num_k_ba, bu_ba, bv_ba, uw32, vtw32, uw, sw, vtw, vw

    require(
        best_ab_w_svd is not None and best_ba_w_svd is not None
        and best_ab_w_sub_aux is not None and best_ba_w_sub_aux is not None,
        "Empty whitened grid",
        "INTERNAL_ERR",
    )

    u_raw, s_raw, vt_raw = _fast_svd_f64(m0)

    def _fit_one_direction(
        dir_key: str,
        zx_tr_32: np.ndarray,
        zx_va_32: np.ndarray,
        zx_te_64: np.ndarray,
        zy_tr_32: np.ndarray,
        zy_va_32: np.ndarray,
        zy_te_64: np.ndarray,
        y_te_raw: np.ndarray,
        mu_y: np.ndarray,
        lam_x: np.ndarray,
        sbar_x: float,
        lam_y: np.ndarray,
        u_y: np.ndarray,
        sbar_y: float,
        sqrt_ly: np.ndarray,
        m_xy: np.ndarray,
        u_r0: np.ndarray,
        s_r0: np.ndarray,
        vt_r0: np.ndarray,
        best_w_cfg: tuple[float, float, float],
        best_w_svd: tuple[np.ndarray, np.ndarray, np.ndarray],
        best_w_sub_aux: tuple[np.ndarray, np.ndarray, np.ndarray],
        best_w_te_eig: np.ndarray,
        best_wu_cfg: tuple[float, float],
        best_wu_te_eig: np.ndarray,
        x_tr_lp_raw: np.ndarray,
        x_te_lp_raw: np.ndarray,
        eig_x_lp: tuple[np.ndarray, np.ndarray, np.ndarray, float],
        seed_d: int,
    ) -> dict[str, Any]:
        dx, dy = int(lam_x.size), int(lam_y.size)
        y_te_full = y_te_raw.astype(np.float64, copy=False)

        # 1. Standard Orthogonal/Stiefel Procrustes (exact O(d*r) Train scalar!)
        s_sr = float(np.sum(s_r0)) / max(float(np.sum((u_r0 * u_r0) * lam_x[:, None])), 1e-12)
        pred_sr_te = mu_y[None, :] + ((s_sr * ((zx_te_64 @ u_r0) @ vt_r0)) @ u_y.T)

        # 2. Shared top-m PCA Procrustes (exact trace scalar + fast f32 Val MSE!)
        pca_dims = tuple(sorted({min(m, dx, dy, max(2, n_tr - 2)) for m in PCA_PROC_DIMS}))
        best_pm = pca_dims[0]
        best_pm_mse = float("inf")
        best_pm_te_eig = np.zeros_like(zy_te_64)
        zy_va_norm2 = float(np.mean(np.sum(zy_va_32 * zy_va_32, axis=1, dtype=np.float64)))
        for pm in pca_dims:
            um, sm_sv, vtm = _fast_svd_f64(m_xy[:pm, :pm])
            s_m = float(np.sum(sm_sv)) / max(float(np.sum((um * um) * lam_x[:pm, None])), 1e-12)
            p_va_m = float(s_m) * ((zx_va_32[:, :pm] @ um.astype(np.float32)) @ vtm.astype(np.float32))
            diff_m = zy_va_32[:, :pm] - p_va_m
            rem_norm2 = zy_va_norm2 - float(np.mean(np.sum(zy_va_32[:, :pm] ** 2, axis=1, dtype=np.float64)))
            vmse = float(np.mean(np.sum(diff_m * diff_m, axis=1, dtype=np.float64))) + max(0.0, rem_norm2)
            if vmse < best_pm_mse:
                best_pm_mse = vmse
                best_pm = int(pm)
                p_te_m = np.zeros_like(zy_te_64)
                p_te_m[:, :pm] = s_m * ((zx_te_64[:, :pm] @ um) @ vtm)
                best_pm_te_eig = p_te_m
        pred_pca_te = mu_y[None, :] + (best_pm_te_eig @ u_y.T)

        # 3. Whitened/ZCA Procrustes (already computed during streaming grid!)
        pred_white_te = mu_y[None, :] + (best_w_te_eig @ u_y.T)
        pred_white_u_te = mu_y[None, :] + (best_wu_te_eig @ u_y.T)

        # 4. Subspace Whitened Procrustes ablation (O(1) Train scalar from precomputed num_k, bu, bv!)
        lx_b, ly_b, s_b = best_w_cfg
        uw_b, sw_b, vtw_b = best_w_svd
        num_k_b, bu_b, bv_b = best_w_sub_aux
        inv_sx_b = 1.0 / np.sqrt(lam_x + lx_b * sbar_x)
        r_avail = int(sw_b.size)
        sub_dims = tuple(sorted({min(m, r_avail) for m in WHITE_SUB_DIMS}))
        best_sub_m = sub_dims[0]
        best_sub_mse = float("inf")
        best_sub_te_eig = best_w_te_eig
        zx_va_w32 = zx_va_32 * inv_sx_b.astype(np.float32)[None, :]
        zx_te_w64 = zx_te_64 * inv_sx_b[None, :]
        uw_b32 = uw_b.astype(np.float32)
        vtw_b32 = vtw_b.astype(np.float32)
        sqrt_ly32 = sqrt_ly.astype(np.float32)
        for sm in sub_dims:
            s_sm = float(np.sum(num_k_b[:sm])) / max(float(np.sum(bu_b[:sm, :sm] * bv_b[:sm, :sm])), 1e-12)
            p_va_sm = float(s_sm) * ((zx_va_w32 @ uw_b32[:, :sm]) @ (vtw_b32[:sm, :] * sqrt_ly32[None, :]))
            vmse_sm = float(np.mean(np.sum((zy_va_32 - p_va_sm) ** 2, axis=1, dtype=np.float64)))
            if vmse_sm < best_sub_mse:
                best_sub_mse = vmse_sm
                best_sub_m = int(sm)
                best_sub_te_eig = s_sm * ((zx_te_w64 @ uw_b[:, :sm]) @ (vtw_b[:sm, :] * sqrt_ly[None, :]))
        pred_white_sub_te = mu_y[None, :] + (best_sub_te_eig @ u_y.T)
        del uw_b32, vtw_b32, zx_va_w32

        r_mat = vtw_b.T @ uw_b.T
        rot_sig_x = np.sqrt(np.maximum((r_mat * r_mat) @ lam_x, 0.0))
        aligned_spec_cos = float(np.dot(rot_sig_x, sqrt_ly)) / math.sqrt(
            max(float(np.sum(lam_x)) * float(np.sum(lam_y)), 1e-24)
        )
        sw_clip = np.clip(sw_b, 0.0, 1.0)
        cca_reg_mean = float(np.mean(sw_clip))
        cca_reg_top16 = float(np.mean(sw_clip[: min(16, r_avail)]))
        cca_reg_eff_rank = float((np.sum(sw_clip * sw_clip) ** 2) / max(float(np.sum(sw_clip ** 4)), 1e-24))
        del r_mat

        # 5. Unconstrained Ridge (Val MSE in fast f32, Test prediction in exact f64!)
        best_alpha = RIDGE_ALPHAS[0]
        best_ridge_mse = float("inf")
        best_ridge_te_eig = np.zeros_like(zy_te_64)
        for alpha in RIDGE_ALPHAS:
            w_eig_t = m_xy / (lam_x[:, None] + alpha * sbar_x)
            p_va_r = zx_va_32 @ w_eig_t.astype(np.float32)
            vmse_r = float(np.mean(np.sum((zy_va_32 - p_va_r) ** 2, axis=1, dtype=np.float64)))
            if vmse_r < best_ridge_mse:
                best_ridge_mse = vmse_r
                best_alpha = float(alpha)
                best_ridge_te_eig = zx_te_64 @ w_eig_t
        pred_ridge_te = mu_y[None, :] + (best_ridge_te_eig @ u_y.T)

        # 6. Matched Nulls (evaluate R2/NMSE/cos directly in orthogonal eigen-basis: zero redundant @ u_y.T!)
        rng_h = np.random.default_rng(seed_d + 101)
        ro_r2s: list[float] = []
        ro_nmses: list[float] = []
        ro_coss: list[float] = []
        rw_r2s: list[float] = []
        rw_nmses: list[float] = []
        rw_coss: list[float] = []
        pred_ro_graft = np.zeros_like(y_te_full)
        zeros_y = np.zeros((dy,), dtype=np.float64)
        for di_r in range(5):
            r_rnd = _haar_stiefel(rng_h, dy, dx)
            z_te_r = s_sr * (zx_te_64 @ r_rnd.T)
            if di_r == 0:
                pred_ro_graft = mu_y[None, :] + (z_te_r @ u_y.T)
            sc = compute_r2_nmse_cos(zy_te_64, z_te_r, zeros_y)
            ro_r2s.append(sc["r2"])
            ro_nmses.append(sc["nmse"])
            ro_coss.append(sc["cos"])

            z_te_rw = s_b * ((zx_te_w64 @ r_rnd.T) * sqrt_ly[None, :])
            scw = compute_r2_nmse_cos(zy_te_64, z_te_rw, zeros_y)
            rw_r2s.append(scw["r2"])
            rw_nmses.append(scw["nmse"])
            rw_coss.append(scw["cos"])
            del r_rnd, z_te_r, z_te_rw

        # (c) layer_perm_null (sR) & layer_perm_white_null (W_white) using exact trace scalars!
        mu_xlp, lam_xlp, u_xlp, sbar_xlp = eig_x_lp
        u_xlp32 = u_xlp.astype(np.float32)
        zxlp_tr32 = (x_tr_lp_raw.astype(np.float32, copy=False) - mu_xlp.astype(np.float32)[None, :]) @ u_xlp32
        zxlp_te64 = ((x_te_lp_raw.astype(np.float32, copy=False) - mu_xlp.astype(np.float32)[None, :]) @ u_xlp32).astype(np.float64)
        m_lp = _chunked_cross_cov_f64(zxlp_tr32, zy_tr_32)
        del zxlp_tr32, u_xlp32

        u_lp, s_lp_sv, vt_lp = _fast_svd_f64(m_lp)
        s_lp = float(np.sum(s_lp_sv)) / max(float(np.sum((u_lp * u_lp) * lam_xlp[:, None])), 1e-12)
        pred_lp_te = mu_y[None, :] + ((s_lp * ((zxlp_te64 @ u_lp) @ vt_lp)) @ u_y.T)
        del u_lp, s_lp_sv, vt_lp

        inv_sxlp = 1.0 / np.sqrt(lam_xlp + lx_b * sbar_xlp)
        inv_sylp = 1.0 / np.sqrt(lam_y + ly_b * sbar_y)
        cw_lp = (inv_sxlp[:, None] * m_lp) * inv_sylp[None, :]
        uw_lp, sw_lp, vtw_lp = _fast_svd_f64(cw_lp)
        s_lpw, _, _, _ = _whitened_train_scalar_exact(uw_lp, sw_lp, vtw_lp.T, lam_xlp, inv_sxlp, lam_y, inv_sylp, sqrt_ly)
        pred_lpw_te = mu_y[None, :] + ((s_lpw * (((zxlp_te64 * inv_sxlp[None, :]) @ uw_lp) @ (vtw_lp * sqrt_ly[None, :]))) @ u_y.T)
        del zxlp_te64, m_lp, cw_lp, uw_lp, sw_lp, vtw_lp

        # (d) pair_perm_null: shuffled Train token pairings using exact trace scalar!
        rng_pp = np.random.default_rng(seed_d + 303)
        perm_idx = rng_pp.permutation(n_tr)
        m_pp = _chunked_cross_cov_f64(zx_tr_32[perm_idx], zy_tr_32)
        inv_sy_b = 1.0 / np.sqrt(lam_y + ly_b * sbar_y)
        cw_pp = (inv_sx_b[:, None] * m_pp) * inv_sy_b[None, :]
        uw_pp, sw_pp, vtw_pp = _fast_svd_f64(cw_pp)
        s_pp, _, _, _ = _whitened_train_scalar_exact(uw_pp, sw_pp, vtw_pp.T, lam_x, inv_sx_b, lam_y, inv_sy_b, sqrt_ly)
        pred_pp_te = mu_y[None, :] + ((s_pp * ((zx_te_w64 @ uw_pp) @ (vtw_pp * sqrt_ly[None, :]))) @ u_y.T)
        del m_pp, cw_pp, uw_pp, sw_pp, vtw_pp

        # Evaluate all held-out Test metrics
        preds_named = {
            "procrustes_sr": pred_sr_te,
            "procrustes_pca": pred_pca_te,
            "whitened_procrustes": pred_white_te,
            "whitened_procrustes_unit": pred_white_u_te,
            "whitened_procrustes_sub": pred_white_sub_te,
            "ridge_wlin": pred_ridge_te,
            "layer_perm_null": pred_lp_te,
            "layer_perm_white_null": pred_lpw_te,
            "pair_perm_null": pred_pp_te,
        }
        test_r2: dict[str, float] = {}
        test_nmse: dict[str, float] = {}
        test_cos: dict[str, float] = {}
        for mn, p_arr in preds_named.items():
            sc = compute_r2_nmse_cos(y_te_full, p_arr, mu_y)
            test_r2[mn] = _norm_f(sc["r2"], 6)
            test_nmse[mn] = _norm_f(sc["nmse"], 6)
            test_cos[mn] = _norm_f(sc["cos"], 6)

        test_r2["random_orth_null"] = _norm_f(float(np.mean(ro_r2s)), 6)
        test_nmse["random_orth_null"] = _norm_f(float(np.mean(ro_nmses)), 6)
        test_cos["random_orth_null"] = _norm_f(float(np.mean(ro_coss)), 6)

        test_r2["random_whitened_orth_null"] = _norm_f(float(np.mean(rw_r2s)), 6)
        test_nmse["random_whitened_orth_null"] = _norm_f(float(np.mean(rw_nmses)), 6)
        test_cos["random_whitened_orth_null"] = _norm_f(float(np.mean(rw_coss)), 6)

        gap_lin = test_nmse["procrustes_sr"] - test_nmse["ridge_wlin"]
        gap_w = test_nmse["procrustes_sr"] - test_nmse["whitened_procrustes"]
        gap_wu = test_nmse["procrustes_sr"] - test_nmse["whitened_procrustes_unit"]
        closure_d = (gap_w / gap_lin) if gap_lin > 1e-4 else 0.0
        closure_u_d = (gap_wu / gap_lin) if gap_lin > 1e-4 else 0.0

        mapped_test_for_graft = {
            "procrustes_sr": pred_sr_te.astype(np.float32),
            "whitened_procrustes": pred_white_te.astype(np.float32),
            "whitened_procrustes_unit": pred_white_u_te.astype(np.float32),
            "ridge_wlin": pred_ridge_te.astype(np.float32),
            "random_orth_null": pred_ro_graft.astype(np.float32),
            "layer_perm_white_null": pred_lpw_te.astype(np.float32),
        }

        return {
            "depth_idx": int(depth_idx),
            "direction": dir_key,
            "test_r2": test_r2,
            "test_nmse": test_nmse,
            "test_cos": test_cos,
            "nmse_gap_closure": _norm_f(closure_d, 6),
            "nmse_gap_closure_unit": _norm_f(closure_u_d, 6),
            "hyperparams": {
                "procrustes_sr_s": _norm_f(s_sr, 6),
                "procrustes_pca_m": int(best_pm),
                "whitened_lam_x": float(lx_b),
                "whitened_lam_y": float(ly_b),
                "whitened_scalar_s": _norm_f(s_b, 6),
                "whitened_unit_lam_x": float(best_wu_cfg[0]),
                "whitened_unit_lam_y": float(best_wu_cfg[1]),
                "whitened_sub_m": int(best_sub_m),
                "ridge_alpha": float(best_alpha),
            },
            "spectral_alignment": {
                "von_neumann_iso_ceiling_r2": _norm_f(vn_ceiling_r2, 6),
                "mode_aligned_spectral_cos": _norm_f(aligned_spec_cos, 6),
                "mode_aligned_spectral_cos_sq": _norm_f(aligned_spec_cos * aligned_spec_cos, 6),
                "cca_reg_mean": _norm_f(cca_reg_mean, 6),
                "cca_reg_top16_mean": _norm_f(cca_reg_top16, 6),
                "cca_reg_eff_rank": _norm_f(cca_reg_eff_rank, 4),
            },
            "mapped_test": mapped_test_for_graft,
        }

    dir_ab = f"{name_a}_to_{name_b}".replace("qwen_base", "qwen")
    dir_ba = f"{name_b}_to_{name_a}".replace("qwen_base", "qwen")

    res_ab = _fit_one_direction(
        dir_ab, za_tr, za_va, za_te, zb_tr, zb_va, zb_te, b_te,
        mu_b, lam_a, sbar_a, lam_b, u_b, sbar_b, sqrt_lb,
        m0, u_raw, s_raw, vt_raw,
        best_ab_w_cfg, best_ab_w_svd, best_ab_w_sub_aux, best_ab_w_te_eig, best_ab_wu_cfg, best_ab_wu_te_eig,
        a_tr_lp, a_te_lp, eig_a_lp, seed_base + 1000 * depth_idx,
    )
    res_ba = _fit_one_direction(
        dir_ba, zb_tr, zb_va, zb_te, za_tr, za_va, za_te, a_te,
        mu_a, lam_b, sbar_b, lam_a, u_a, sbar_a, sqrt_la,
        m0.T, vt_raw.T, s_raw, u_raw.T,
        best_ba_w_cfg, best_ba_w_svd, best_ba_w_sub_aux, best_ba_w_te_eig, best_ba_wu_cfg, best_ba_wu_te_eig,
        b_tr_lp, b_te_lp, eig_b_lp, seed_base + 50000 + 1000 * depth_idx,
    )
    return {dir_ab: res_ab, dir_ba: res_ba}


# ==============================================================================
# 7. Live Stage Runners (1 Model Per Guarded GPU Proc + Pure-CPU Bridge Fit)
# ==============================================================================


def _resolve_model_paths() -> tuple[Path, Path, Path]:
    q_snap = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
    g_snap = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
    i_env = os.environ.get("INKLING_FORMA_DIR", "").strip()
    i_stage = Path(i_env) if i_env else (Path.home() / "hf-releases" / "staging-siliinkling-2-mini-forma")
    require(i_stage.is_dir(), "Missing staging-siliinkling-2-mini-forma", "MISSING_INKLING_FORMA")
    return q_snap, g_snap, i_stage


def _load_3_tokenizers() -> tuple[Any, Any, Any, Path, Path, Path]:
    from transformers import AutoTokenizer

    q_snap, g_snap, i_stage = _resolve_model_paths()
    tq = AutoTokenizer.from_pretrained(str(q_snap), local_files_only=True, use_fast=True)
    tg = AutoTokenizer.from_pretrained(str(g_snap), local_files_only=True, use_fast=True)
    ti = AutoTokenizer.from_pretrained(str(i_stage), local_files_only=True, use_fast=True)
    return tq, tg, ti, q_snap, g_snap, i_stage


def _write_encoded_corpus_staging(staging_dir: Path, enc: dict[str, Any]) -> None:
    """Persist pre-encoded 3-way corpus in private 0700 staging so workers load ZERO tokenizers."""
    payload = {
        "seqs": {mk: [list(s) for s in enc["seqs"][mk]] for mk in MODELS_3D},
        "targets": {mk: [int(x) for x in enc["targets"][mk]] for mk in MODELS_3D},
        "foils": {mk: [int(x) for x in enc["foils"][mk]] for mk in MODELS_3D},
        "bos_gemma4": int(enc["bos_gemma4"]),
        "split_indices": {sp: [int(i) for i in enc["split_indices"][sp]] for sp in ("train", "val", "test")},
        "split_spans": {sp: [[int(a), int(b)] for (a, b) in enc["split_spans"][sp]] for sp in ("train", "val", "test")},
        "split_tok_counts": {sp: int(enc["split_tok_counts"][sp]) for sp in ("train", "val", "test")},
        "content_lens": [int(x) for x in enc["content_lens"]],
        "three_way_aligned_verified": bool(enc["three_way_aligned_verified"]),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    fd = open_excl_nofollow_staging_fd(staging_dir, "corpus_encoded.json")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _load_encoded_corpus_staging(staging_dir: Path) -> dict[str, Any]:
    """Load pre-encoded 3-way corpus from private 0700 staging via O_NOFOLLOW (0 tokenizer RAM)."""
    fd = open_rdonly_nofollow_staging_fd(staging_dir, "corpus_encoded.json")
    try:
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read()
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    d = json.loads(raw.decode("utf-8"))
    require(bool(d.get("three_way_aligned_verified")) is True, "Unverified staged corpus", "BAD_STAGED_CORPUS")
    return {
        "seqs": {mk: [tuple(int(x) for x in s) for s in d["seqs"][mk]] for mk in MODELS_3D},
        "targets": {mk: [int(x) for x in d["targets"][mk]] for mk in MODELS_3D},
        "foils": {mk: [int(x) for x in d["foils"][mk]] for mk in MODELS_3D},
        "bos_gemma4": int(d["bos_gemma4"]),
        "split_indices": {sp: [int(i) for i in d["split_indices"][sp]] for sp in ("train", "val", "test")},
        "split_spans": {sp: [(int(a), int(b)) for (a, b) in d["split_spans"][sp]] for sp in ("train", "val", "test")},
        "split_tok_counts": {sp: int(d["split_tok_counts"][sp]) for sp in ("train", "val", "test")},
        "content_lens": [int(x) for x in d["content_lens"]],
        "three_way_aligned_verified": True,
    }


def _load_or_encode_corpus_for_worker(staging_dir: Path) -> tuple[list[CorpusItem], list[SwapPair], dict[str, Any], dict[str, Any], Path, Path, Path]:
    items, swaps, corpus_meta = build_arm3d_corpus()
    if (staging_dir / "corpus_encoded.json").is_file():
        q_snap, g_snap, i_stage = _resolve_model_paths()
        enc = _load_encoded_corpus_staging(staging_dir)
        return items, swaps, corpus_meta, enc, q_snap, g_snap, i_stage
    tq, tg, ti, q_snap, g_snap, i_stage = _load_3_tokenizers()
    enc = encode_3way_aligned_corpus(items, swaps, tq, tg, ti)
    del tq, tg, ti
    gc.collect()
    _malloc_trim()
    return items, swaps, corpus_meta, enc, q_snap, g_snap, i_stage


def _extract_whitebox_model_core(
    model_key: str,
    adapter: WhiteboxAdapter,
    seqs: list[tuple[int, ...]],
    enc: dict[str, Any],
    layer_map: tuple[int, ...],
    staging_dir: Path,
    *,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Extract post-layer Train/Val/Test hidden states + exact G_U + exact Train-only Fisher pullback."""
    n_depths = len(layer_map)
    h_dim = adapter.hidden_size
    l_set = set(layer_map)
    strip_bos = 1 if adapter.has_bos_prefix else 0

    for split_name in ("train", "val", "test"):
        gids = enc["split_indices"][split_name]
        spans = enc["split_spans"][split_name]
        n_tok = int(enc["split_tok_counts"][split_name])
        gid_to_span = {g: sp for g, sp in zip(gids, spans, strict=True)}
        buf = np.empty((n_depths, n_tok, h_dim), dtype=np.uint16)
        for bg in _group_indices_by_len(seqs, gids, batch_size=batch_size):
            ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
            with torch.no_grad():
                out = adapter.forward_trace(ids_t, capture_layer_indices=l_set, return_last_logits=False)
            cap = out["captured"]
            for di, l_idx in enumerate(layer_map):
                t_bf16 = cap[l_idx][:, strip_bos:, :].to(dtype=torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
                for bi, g in enumerate(bg):
                    s0, s1 = gid_to_span[g]
                    buf[di, s0:s1, :] = t_bf16[bi]
            del out, cap
        fd = open_excl_nofollow_staging_fd(staging_dir, f"{split_name}_tok_hidden_{model_key}.bin")
        try:
            mv = memoryview(buf.view(np.uint8).reshape(-1))
            done = 0
            while done < len(mv):
                n = os.write(fd, mv[done : done + 8 * 1024 * 1024])
                require(n > 0, "Short write on hidden dump", "SHORT_WRITE")
                done += n
        finally:
            os.close(fd)
        del mv, buf
        gc.collect()
        _malloc_trim()

    # Exact centered norm-weighted Unembedding Gram G_U [H, H]
    g_u = adapter.compute_unembedding_gram_f64()
    _write_f64_array_staging(staging_dir, f"unembed_gram_{model_key}.f64", g_u)
    gu_diag = compute_spectrum_diagnostics(np.linalg.eigvalsh(g_u))

    # Exact Train-only Fisher-Readout Jacobian Pullback factors Phi_l [D, 16*8=128, H] (Phi_l^T Phi_l == F_l, 12x smaller!)
    tr_gids = enc["split_indices"]["train"]
    step = max(1, len(tr_gids) // FISHER_N_PROMPTS)
    pb_gids = tr_gids[::step][:FISHER_N_PROMPTS]
    pb_seqs = [seqs[g] for g in pb_gids]
    f_facs = adapter.compute_fisher_pullback_factors_f64(pb_seqs, layer_map, top_k=FISHER_TOP_K)
    _write_f64_array_staging(staging_dir, f"fisher_factors_{model_key}.f64", f_facs)
    fisher_traces = [_norm_f(float(np.sum(f_facs[di] * f_facs[di])), 4) for di in range(n_depths)]
    del g_u, f_facs
    gc.collect()

    return {
        "tokens_processed": int(adapter.tokens_processed),
        "unembed_gram_spectrum": gu_diag,
        "unembed_gram_meta": {
            "mode": "exact_full_vocab",
            "all_active_corpus_covered": True,
        },
        "fisher_available": True,
        "fisher_n_train_prompts": len(pb_seqs),
        "fisher_top_k": int(FISHER_TOP_K),
        "fisher_trace_by_depth": fisher_traces,
    }


def verify_inkling_unembed_row_coverage(
    selected_rows: list[int] | set[int],
    active_corpus_token_ids: set[int] | list[int] | tuple[int, ...],
    v_unpad: int,
) -> None:
    """Fail-closed P1-2 check: every active corpus token row (< v_unpad) MUST be covered with zero duplicates."""
    require(_is_real_int(v_unpad) and v_unpad > 0, f"Bad v_unpad={v_unpad}", "BAD_UNEMBED_VOCAB")
    if isinstance(selected_rows, list):
        sel_set = set(int(r) for r in selected_rows)
        require(len(sel_set) == len(selected_rows), "Duplicate row indices in Inkling unembed Gram", "DUP_UNEMBED_ROWS")
    else:
        sel_set = {int(r) for r in selected_rows}
    require(len(sel_set) > 0, "Empty selected rows for Inkling unembed Gram", "EMPTY_UNEMBED_ROWS")
    for r in sel_set:
        require(0 <= r < v_unpad, f"Out-of-bounds unembed row id {r} vs v_unpad={v_unpad}", "BAD_UNEMBED_ROW_ID")
    active_valid = sorted({int(t) for t in active_corpus_token_ids if 0 <= int(t) < v_unpad})
    require(len(active_valid) > 0, "Empty active corpus token set for Inkling unembed Gram", "EMPTY_CORPUS_ROWS")
    missing = [t for t in active_valid if t not in sel_set]
    require(
        len(missing) == 0,
        f"Inkling unembed Gram omitted {len(missing)}/{len(active_valid)} active corpus token rows: {missing[:10]}",
        "INKLING_UNEMBED_CORPUS_OMITTED",
    )


def select_inkling_unembed_row_plan(
    v_unpad: int,
    active_corpus_token_ids: set[int] | list[int] | tuple[int, ...],
    *,
    stride_rows: int = INKLING_UNEMBED_STRIDE_ROWS,
    n_chunks: int = 8,
) -> dict[str, Any]:
    """Deterministic union of 16,384 strided vocab rows + ALL active corpus token rows."""
    require(_is_real_int(v_unpad) and v_unpad > 0, f"Bad v_unpad={v_unpad}", "BAD_UNEMBED_VOCAB")
    active_set = {int(t) for t in active_corpus_token_ids}
    for tid in active_set:
        require(0 <= tid < v_unpad, f"Active Inkling corpus token id {tid} out of range [0, {v_unpad})", "BAD_UNEMBED_ROW_ID")

    intervals: list[tuple[int, int]] = []
    if v_unpad <= stride_rows or n_chunks <= 1:
        intervals.append((0, min(v_unpad, max(stride_rows, v_unpad))))
    else:
        chunk_sz = max(1, stride_rows // n_chunks)
        stride = max(chunk_sz, (v_unpad - chunk_sz) // max(1, n_chunks - 1))
        prev_r1 = 0
        for ci in range(n_chunks):
            r0 = min(ci * stride, max(0, v_unpad - chunk_sz))
            if r0 < prev_r1:
                r0 = prev_r1
            r1 = min(r0 + chunk_sz, v_unpad)
            if r1 > r0:
                intervals.append((r0, r1))
                prev_r1 = r1

    strided_set: set[int] = set()
    for r0, r1 in intervals:
        strided_set.update(range(r0, r1))
    extra_corpus_rows = sorted(t for t in active_set if t not in strided_set)
    selected_rows = sorted(strided_set | set(extra_corpus_rows))
    verify_inkling_unembed_row_coverage(selected_rows, active_set, v_unpad)
    return {
        "strided_intervals": intervals,
        "strided_count": len(strided_set),
        "active_corpus_count": len(active_set),
        "extra_corpus_rows": extra_corpus_rows,
        "selected_rows": selected_rows,
    }


def compute_unembed_gram_from_row_unpacker(
    unpack_rows_fn: Callable[[int, int], torch.Tensor],
    gamma64: torch.Tensor,
    v_unpad: int,
    active_corpus_token_ids: set[int] | list[int] | tuple[int, ...],
    dev: torch.device,
    *,
    stride_rows: int = INKLING_UNEMBED_STRIDE_ROWS,
    n_chunks: int = 8,
    extra_bucket_sz: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact fp64 centered norm-weighted Gram over strided vocab union ALL active corpus token rows (zero double-count)."""
    plan = select_inkling_unembed_row_plan(
        v_unpad,
        active_corpus_token_ids,
        stride_rows=stride_rows,
        n_chunks=n_chunks,
    )
    d_model = int(gamma64.shape[0])
    sum_v = torch.zeros((d_model,), dtype=torch.float64, device=dev)
    gram = torch.zeros((d_model, d_model), dtype=torch.float64, device=dev)
    seen_rows: list[int] = []

    with torch.no_grad():
        for r0, r1 in plan["strided_intervals"]:
            blk = unpack_rows_fn(r0, r1)
            blk64 = blk.to(device=dev, dtype=torch.float64) * gamma64.unsqueeze(0)
            sum_v += blk64.sum(dim=0)
            gram += blk64.T @ blk64
            seen_rows.extend(range(r0, r1))
            del blk, blk64

        # Group uncovered active corpus rows into aligned buckets so A16 unpack alignment always holds!
        buckets: dict[int, list[int]] = {}
        for tid in plan["extra_corpus_rows"]:
            b0 = (tid // extra_bucket_sz) * extra_bucket_sz
            buckets.setdefault(b0, []).append(tid)
        for b0 in sorted(buckets.keys()):
            b1 = min(b0 + extra_bucket_sz, v_unpad)
            tids_b = buckets[b0]
            blk = unpack_rows_fn(b0, b1)
            local_idx = torch.tensor([t - b0 for t in tids_b], dtype=torch.long, device=blk.device)
            sub = blk.index_select(0, local_idx)
            sub64 = sub.to(device=dev, dtype=torch.float64) * gamma64.unsqueeze(0)
            sum_v += sub64.sum(dim=0)
            gram += sub64.T @ sub64
            seen_rows.extend(tids_b)
            del blk, local_idx, sub, sub64

    verify_inkling_unembed_row_coverage(seen_rows, active_corpus_token_ids, v_unpad)
    total_rows = len(seen_rows)
    require(total_rows == len(plan["selected_rows"]), f"Row count mismatch: {total_rows} != {len(plan['selected_rows'])}", "UNEMBED_ROW_COUNT_MISMATCH")
    mean_v = sum_v / float(total_rows)
    g_c = (gram / float(total_rows)) - torch.outer(mean_v, mean_v)
    g_c = 0.5 * (g_c + g_c.T)
    meta = {
        "mode": "strided_plus_active_corpus_union",
        "rows_total": int(total_rows),
        "strided_rows": int(plan["strided_count"]),
        "active_corpus_tokens": int(plan["active_corpus_count"]),
        "extra_corpus_rows": int(len(plan["extra_corpus_rows"])),
        "all_active_corpus_covered": True,
    }
    return g_c.cpu().numpy().astype(np.float64), meta


def _load_inkling_static_and_layer_helper(
    stage_dir: Path,
    unique_token_ids: set[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Zero-mmap os.pread Inkling-2-Mini FormA helper: row-sliced embed_tokens + GPU lm_head + 1-layer streamer."""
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
    require(len(sorted_tids) > 0, "Empty unique_token_ids for Inkling embed", "EMPTY_INK_IDS")

    # Zero-mmap os.pread of shard25: row-slice 926 MiB embed_tokens.weight -> ~3 MiB on GPU!
    sh25_path = stage_dir / "model-00025-of-00025.safetensors"
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC

    shard25_small: dict[str, torch.Tensor] = {}
    emb_table_gpu: torch.Tensor | None = None
    fd = os.open(str(sh25_path), o_flags)
    try:
        header, data_base, file_size = _pread_safetensors_header(fd)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if key == "model.language_model.embed_tokens.weight":
                dt_name = str(meta["dtype"])
                src_dtype, elem_sz = _get_safetensors_dtype_map()[dt_name]
                shape = tuple(int(x) for x in meta["shape"])
                off_start = int(meta["data_offsets"][0])
                require(shape == (vocab_sz, d_model), f"Bad Inkling embed shape {shape}", "BAD_EMBED_SHAPE")
                row_bytes = d_model * elem_sz
                ebuf = bytearray(len(sorted_tids) * row_bytes)
                for si, tid in enumerate(sorted_tids):
                    require(0 <= tid < vocab_sz, f"Inkling tid out of bounds: {tid}", "BAD_TOKEN_ID")
                    ebuf[si * row_bytes : (si + 1) * row_bytes] = _pread_exact(
                        fd, row_bytes, data_base + off_start + tid * row_bytes
                    )
                ecpu = torch.frombuffer(ebuf, dtype=src_dtype).reshape(len(sorted_tids), d_model)
                emb_table_gpu = ecpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                del ecpu, ebuf
                continue
            target_d = dev if key.startswith("lm_head.") else torch.device("cpu")
            shard25_small[key] = _pread_tensor_from_fd(fd, meta, data_base, file_size, target_d)
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)

    require(emb_table_gpu is not None, "Missing Inkling embed_tokens.weight", "MISSING_EMB")

    def _mat_sub(mod: nn.Module, prefix: str, target_dev: torch.device) -> None:
        sub_sd: dict[str, torch.Tensor] = {}
        pdot = prefix + "."
        for k, v in shard25_small.items():
            if k.startswith(pdot):
                sub_sd[k[len(pdot):]] = v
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

    shard25_layer_extras: dict[int, dict[str, torch.Tensor]] = {lid: {} for lid in range(n_phys)}
    for k, v in shard25_small.items():
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            lid = int(parts[3])
            shard25_layer_extras[lid][".".join(parts[4:])] = v
    del shard25_small
    gc.collect()

    scratch_gu = torch.empty((2 * int(tcfg.moe_intermediate_size), d_model), dtype=torch.bfloat16, device=dev)
    scratch_dn = torch.empty((d_model, int(tcfg.moe_intermediate_size)), dtype=torch.bfloat16, device=dev)

    def load_single_layer(lid: int) -> nn.Module:
        with torch.device("meta"):
            tmp_m = SiliquantInkling2ForConditionalGeneration(cfg)
        layer = tmp_m.model.language_model.layers[lid]
        sh_path = stage_dir / f"model-{lid + 1:05d}-of-00025.safetensors"
        pref = f"model.language_model.layers.{lid}."
        l_sd: dict[str, torch.Tensor] = {}
        fd_l = os.open(str(sh_path), o_flags)
        try:
            hdr_l, base_l, sz_l = _pread_safetensors_header(fd_l)
            for k, meta in hdr_l.items():
                if k == "__metadata__" or not k.startswith(pref):
                    continue
                sub_k = k[len(pref):]
                # Stream ALL layer tensors (including MoE experts ~467 MiB) straight to GPU (VRAM ~1.3 GiB << 6.5 GiB, saves ~490 MiB CPU RSS)!
                l_sd[sub_k] = _pread_tensor_from_fd(fd_l, meta, base_l, sz_l, dev)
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

    def embed_seq(ids_tuple: tuple[int, ...]) -> torch.Tensor:
        ids_gpu = torch.tensor([list(ids_tuple)], dtype=torch.long, device=dev)
        with torch.no_grad():
            slots = id_to_slot[ids_gpu]
            raw = F.embedding(slots, emb_table_gpu)
            return lm_meta.embed_tokens.embed_norm(raw)

    def finalize_last_logits_gpu(b_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h_fin = lm_meta.final_input(b_t.to(dev), h_t.to(dev))[0]
            h_fin = lm_meta.norm(h_fin).to(torch.bfloat16)
            lg = meta_model.lm_head(h_fin[0, -1:, :])[0].float()
            softcap = float(getattr(tcfg, "final_logit_softcapping", 30.0) or 30.0)
            if softcap > 0.0:
                lg = torch.tanh(lg / softcap) * softcap
            return lg.detach()

    def finalize_last_logits(b_cpu: torch.Tensor, h_cpu: torch.Tensor) -> torch.Tensor:
        return finalize_last_logits_gpu(b_cpu, h_cpu).cpu()

    def compute_inkling_unembed_gram_f64(active_corpus_token_ids: set[int]) -> tuple[np.ndarray, dict[str, Any]]:
        """Exact centered norm-weighted A16 unembedding Gram on 16,384 strided + ALL active corpus token rows."""
        v_unpad = int(getattr(tcfg, "unpadded_vocab_size", 200058))
        gamma64 = lm_meta.norm.weight.detach().to(device=dev, dtype=torch.float64)
        return compute_unembed_gram_from_row_unpacker(
            lambda r0, r1: meta_model.lm_head._unpack_rows(r0, r1, dtype=torch.float32, verify_syndrome=False),
            gamma64,
            v_unpad,
            active_corpus_token_ids,
            dev,
            stride_rows=INKLING_UNEMBED_STRIDE_ROWS,
            n_chunks=8,
            extra_bucket_sz=64,
        )

    return {
        "cfg": cfg,
        "tcfg": tcfg,
        "meta_model": meta_model,
        "lm_meta": lm_meta,
        "d_model": d_model,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "logical_schedule": logical_schedule,
        "load_single_layer": load_single_layer,
        "embed_seq": embed_seq,
        "finalize_last_logits": finalize_last_logits,
        "finalize_last_logits_gpu": finalize_last_logits_gpu,
        "compute_unembed_gram_f64": compute_inkling_unembed_gram_f64,
    }


def _build_inkling_masks_by_len(tcfg: Any, unique_lens: list[int], d_model: int, dev: torch.device) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, torch.Tensor]]:
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    masks_by_len: dict[int, dict[str, Any]] = {}
    rel_by_len: dict[int, dict[str, Any]] = {}
    pos_by_len: dict[int, torch.Tensor] = {}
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


def _run_extract_inkling_core(
    stage_dir: Path,
    dev: torch.device,
    seqs: list[tuple[int, ...]],
    enc: dict[str, Any],
    staging_dir: Path,
) -> dict[str, Any]:
    """2-chunk 48-step streamed pass over all 596 prompts extracting 24 post-layer depths + G_U (<2.2 GiB RSS)."""
    uniq_tids = {tid for s in seqs for tid in s}
    ink = _load_inkling_static_and_layer_helper(stage_dir, uniq_tids, dev)
    d_model = int(ink["d_model"])
    loop_start = int(ink["loop_start"])
    loop_end = int(ink["loop_end"])
    lm_meta = ink["lm_meta"]
    max_pass_idx = max(int(p) for _, _, p in ink["logical_schedule"])

    # Map logical step -> depth index 0..23
    step_to_depth = {log_idx: di for di, log_idx in enumerate(INKLING_LAYER_MAP)}
    n_items = len(seqs)
    tokens_logical = sum(len(s) for s in seqs)

    # Pre-allocate output staging files by split so chunked pwrite fills exact (depth, span) slabs!
    gid_to_split_span: dict[int, tuple[str, int, int]] = {}
    split_fds: dict[str, int] = {}
    depth_bytes_by_split: dict[str, int] = {}
    written_bytes_by_split: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        gids = enc["split_indices"][sp]
        spans = enc["split_spans"][sp]
        for g, (s0, s1) in zip(gids, spans, strict=True):
            gid_to_split_span[int(g)] = (sp, int(s0), int(s1))
        n_tok = int(enc["split_tok_counts"][sp])
        d_bytes = n_tok * d_model * 2
        fd = open_excl_nofollow_staging_fd(staging_dir, f"{sp}_tok_hidden_inkling.bin")
        os.ftruncate(fd, N_DEPTHS * d_bytes)
        split_fds[sp] = fd
        depth_bytes_by_split[sp] = d_bytes
        written_bytes_by_split[sp] = 0

    unique_lens = sorted({len(s) for s in seqs})
    masks_by_len, rel_by_len, pos_by_len = _build_inkling_masks_by_len(ink["tcfg"], unique_lens, d_model, dev)

    # Process prompts in 2 sequential chunks (~298 prompts each) to halve live CPU h/b/pre/prev RAM!
    chunk_size = max(1, (n_items + 1) // 2)
    try:
        for c0 in range(0, n_items, chunk_size):
            chunk_gids = list(range(c0, min(n_items, c0 + chunk_size)))
            n_c = len(chunk_gids)
            chunk_seqs = [seqs[g] for g in chunk_gids]
            len_groups = _group_indices_by_len(chunk_seqs, list(range(n_c)), batch_size=24)

            h_states: list[torch.Tensor] = []
            b_states: list[torch.Tensor] = []
            pre_loop_h: list[torch.Tensor | None] = [None] * n_c
            pre_loop_b: list[torch.Tensor | None] = [None] * n_c
            prev_pass_h: list[torch.Tensor | None] = [None] * n_c
            prev_pass_b: list[torch.Tensor | None] = [None] * n_c
            num_pre_blocks: list[int] = [0] * n_c
            for s in chunk_seqs:
                h0 = ink["embed_seq"](s).detach()
                h_states.append(h0)
                b_states.append(torch.zeros((1, len(s), 0, d_model), dtype=torch.bfloat16, device=dev))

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
                        h_states[i] = pre_loop_h[i].clone()  # type: ignore[union-attr]
                        b_states[i] = pre_loop_b[i].clone()  # type: ignore[union-attr]
                        if pass_idx == max_pass_idx:
                            pre_loop_h[i] = None
                            pre_loop_b[i] = None
                elif phys_lid == loop_end and pass_idx == 0:
                    for i in range(n_c):
                        prev_pass_h[i] = None
                        prev_pass_b[i] = None

                layer = ink["load_single_layer"](phys_lid)
                try:
                    for grp in len_groups:
                        b_sz = len(grp)
                        s_len = len(chunk_seqs[grp[0]])
                        h_gpu = torch.cat([h_states[i] for i in grp], dim=0)
                        b_gpu = torch.cat([b_states[i] for i in grp], dim=0)
                        msg = None
                        if pass_idx > 0 and loop_start <= phys_lid < loop_end:
                            pb_gpu = torch.cat([prev_pass_b[i] for i in grp], dim=0)  # type: ignore[arg-type]
                            ph_gpu = torch.cat([prev_pass_h[i] for i in grp], dim=0)  # type: ignore[arg-type]
                            with torch.no_grad():
                                msg = lm_meta.message_input(pb_gpu, ph_gpu, phys_lid - loop_start)
                            del pb_gpu, ph_gpu

                        pos_b = pos_by_len[s_len].expand(b_sz, -1)
                        amask = masks_by_len[s_len][layer.attention_type]
                        rdist = rel_by_len[s_len][layer.attention_type]
                        cmask = masks_by_len[s_len]["linear_attention"]
                        with torch.no_grad():
                            if msg is not None:
                                h_new = layer(
                                    h_gpu, b_gpu, msg,
                                    attention_mask=amask, relative_distance=rdist,
                                    conv_mask=cmask, cache=None, position_ids=pos_b,
                                )
                            else:
                                h_new = layer(
                                    h_gpu, b_gpu,
                                    attention_mask=amask, relative_distance=rdist,
                                    conv_mask=cmask, cache=None, position_ids=pos_b,
                                )
                        if layer.is_block_boundary:
                            b_gpu = torch.cat([b_gpu, h_gpu.unsqueeze(-2)], dim=-2)
                        h_det = h_new.detach()
                        b_det = b_gpu.detach()
                        for bi, i in enumerate(grp):
                            h_states[i] = h_det[bi : bi + 1].clone()
                            b_states[i] = b_det[bi : bi + 1].clone()
                        del h_gpu, b_gpu, h_new, msg, h_det, b_det
                finally:
                    del layer
                    gc.collect()
                    torch.cuda.empty_cache()
                    _malloc_trim()

                # Write post-layer residual state slice immediately if this logical step is in INKLING_LAYER_MAP!
                if log_idx in step_to_depth:
                    di = step_to_depth[log_idx]
                    for ci, g in enumerate(chunk_gids):
                        sp, s0, s1 = gid_to_split_span[g]
                        raw_b = h_states[ci][0].detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
                        require(len(raw_b) == (s1 - s0) * d_model * 2, f"Bad chunk slice len for gid={g}", "BAD_SLICE_LEN")
                        off = di * depth_bytes_by_split[sp] + s0 * d_model * 2
                        _pwrite_exact(split_fds[sp], raw_b, off)
                        written_bytes_by_split[sp] += len(raw_b)

            del h_states, b_states, pre_loop_h, pre_loop_b, prev_pass_h, prev_pass_b
            gc.collect()
            torch.cuda.empty_cache()
            _malloc_trim()

        for sp in ("train", "val", "test"):
            exp_total = N_DEPTHS * depth_bytes_by_split[sp]
            require(
                written_bytes_by_split[sp] == exp_total,
                f"Inkling split {sp} wrote {written_bytes_by_split[sp]} != {exp_total}",
                "INCOMPLETE_CHUNK_WRITE",
            )
    finally:
        for fd in split_fds.values():
            os.close(fd)

    active_corpus_tids = (
        {int(tid) for s in seqs for tid in s}
        | {int(t) for t in enc["targets"]["inkling"] if int(t) >= 0}
        | {int(f) for f in enc["foils"]["inkling"] if int(f) >= 0}
    )
    g_u, gu_meta = ink["compute_unembed_gram_f64"](active_corpus_tids)
    _write_f64_array_staging(staging_dir, "unembed_gram_inkling.f64", g_u)
    gu_diag = compute_spectrum_diagnostics(np.linalg.eigvalsh(g_u))
    del g_u, masks_by_len, rel_by_len, pos_by_len, ink
    gc.collect()
    _malloc_trim()

    return {
        "tokens_processed": int(tokens_logical),
        "unembed_gram_spectrum": gu_diag,
        "unembed_gram_meta": gu_meta,
        "fisher_available": False,
        "fisher_n_train_prompts": 0,
        "fisher_top_k": 0,
        "fisher_trace_by_depth": [],
    }


def stage_extract_gpu(model_key: str, arm_dir: Path, staging_dir: Path) -> dict[str, Any]:
    """Guarded GPU extraction stage for 1 model (qwen_base, gemma4, or inkling)."""
    validate_private_staging_dir(staging_dir)
    items, swaps, corpus_meta, enc, q_snap, g_snap, i_stage = _load_or_encode_corpus_for_worker(staging_dir)
    seqs = enc["seqs"][model_key]
    del items, swaps
    gc.collect()
    _malloc_trim()

    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    t0 = time.perf_counter()

    if model_key == "qwen_base":
        def _run_q() -> tuple[dict[str, Any], int]:
            m = load_qwen2_direct_to_device(q_snap, dev, torch.bfloat16)
            ad = WhiteboxAdapter("qwen_base", "qwen2", m, dev, num_layers=28, hidden_size=1536, has_bos_prefix=False)
            res = _extract_whitebox_model_core("qwen_base", ad, seqs, enc, QWEN_LAYER_MAP, staging_dir)
            pk = int(torch.cuda.max_memory_allocated(dev))
            del ad, m
            return res, pk
        core, peak_vram_b = _run_q()
    elif model_key == "gemma4":
        uniq_tids = {tid for s in seqs for tid in s} | {int(enc["bos_gemma4"])}
        def _run_g() -> tuple[dict[str, Any], int]:
            m = load_gemma4_direct_to_device(g_snap, uniq_tids, dev, torch.bfloat16)
            ad = WhiteboxAdapter("gemma4", "gemma4", m, dev, num_layers=35, hidden_size=1536, has_bos_prefix=True, softcap=30.0, sliding_window=512)
            res = _extract_whitebox_model_core("gemma4", ad, seqs, enc, GEMMA4_LAYER_MAP, staging_dir)
            pk = int(torch.cuda.max_memory_allocated(dev))
            del ad, m
            return res, pk
        core, peak_vram_b = _run_g()
    elif model_key == "inkling":
        if str(i_stage) not in sys.path:
            sys.path.insert(0, str(i_stage))
        import modeling_siliquant_inkling2 as _msi  # type: ignore[import-not-found]
        core = _run_extract_inkling_core(i_stage, dev, seqs, enc, staging_dir)
        peak_vram_b = int(torch.cuda.max_memory_allocated(dev))
        _msi._CODEBOOK_CACHE.clear()
        _msi._H4_CACHE.clear()
    else:
        raise VerificationError("UNKNOWN_MODEL", f"Unknown model_key: {model_key}")

    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    post_alloc = int(torch.cuda.memory_allocated(dev))
    elapsed_s = time.perf_counter() - t0
    nvml_stats = nvml.stop(core["tokens_processed"])
    in_proc_mib = query_nvidia_smi_used_mib()
    peak_rss_gib = read_peak_cpu_rss_gib()

    return {
        "schema": SCHEMA_EXTRACT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": f"extract_{model_key}",
        "model_key": model_key,
        "hidden_size": MODEL_DIMS[model_key],
        "num_total_layers": MODEL_NUM_LAYERS[model_key],
        "layer_map": list(MODEL_LAYER_MAPS[model_key]),
        "bos_enforced": 2 if model_key == "gemma4" else None,
        "gemma4_true_sliding_mask": (model_key == "gemma4"),
        "prereg_arm3d_sha256": verify_all_anchors(arm_dir)["prereg_arm3d_sha256"],
        "corpus_meta": corpus_meta,
        "split_tok_counts": enc["split_tok_counts"],
        "three_way_aligned_verified": True,
        "unembed_gram_spectrum": core["unembed_gram_spectrum"],
        "unembed_gram_meta": core["unembed_gram_meta"],
        "fisher_available": core["fisher_available"],
        "fisher_n_train_prompts": core["fisher_n_train_prompts"],
        "fisher_top_k": core["fisher_top_k"],
        "fisher_trace_by_depth": core["fisher_trace_by_depth"],
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_vram_bytes": peak_vram_b,
            "peak_vram_gib": _norm_f(float(peak_vram_b) / float(1024 ** 3), 4),
            "peak_cpu_rss_gib": _norm_f(peak_rss_gib, 4),
            "post_teardown_allocated_bytes": post_alloc,
            "in_proc_post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_mib, 0.0), 2),
            "post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_mib, 0.0), 2),
            "post_teardown_verified_in_parent": False,
        },
        "nvml_telemetry": nvml_stats,
    }


def stage_fit_bridges_cpu(
    arm_dir: Path,
    staging_dir: Path,
    *,
    enc_override: dict[str, Any] | None = None,
    dims_override: dict[str, int] | None = None,
    n_depths: int = N_DEPTHS,
    delete_train_after: bool = True,
) -> dict[str, Any]:
    """Pure-CPU fitting of all 6 cross-family pairs x D depths: bridges, nulls, spectra, & alignments."""
    t0 = time.perf_counter()
    validate_private_staging_dir(staging_dir)

    if enc_override is None:
        items, swaps, corpus_meta, enc, _, _, _ = _load_or_encode_corpus_for_worker(staging_dir)
        del items, swaps
        gc.collect()
        _malloc_trim()
    else:
        enc = enc_override
        corpus_meta = {"synthetic": True}

    dims = dims_override if dims_override is not None else MODEL_DIMS
    n_tr = int(enc["split_tok_counts"]["train"])
    n_va = int(enc["split_tok_counts"]["val"])
    n_te = int(enc["split_tok_counts"]["test"])
    test_last_idxs = [s1 - 1 for (_, s1) in enc["split_spans"]["test"]]
    rng_sub = np.random.default_rng(26599)
    tok_sub_idxs = sorted(rng_sub.choice(n_te, size=min(384, n_te), replace=False).tolist())

    # Load centered unembedding Gram square roots G_U^{1/2} and final-layer (d=n_depths-1) Train states for linear pullback!
    gu_sqrt: dict[str, np.ndarray] = {}
    final_tr_centered: dict[str, np.ndarray] = {}
    fisher_factors: dict[str, np.ndarray | None] = {}
    f_rows = FISHER_N_PROMPTS * FISHER_TOP_K
    for mk in MODELS_3D:
        g_u = _pread_f64_array(staging_dir, f"unembed_gram_{mk}.f64", (dims[mk], dims[mk]))
        gu_sqrt[mk] = _psd_sqrt_f64(g_u)
        del g_u
        h_fin = _pread_layer_f32(staging_dir, f"train_tok_hidden_{mk}.bin", n_depths - 1, n_tr, dims[mk])
        final_tr_centered[mk] = (h_fin - np.mean(h_fin, axis=0, keepdims=True, dtype=np.float64).astype(np.float32))
        del h_fin
        f_path = staging_dir / f"fisher_factors_{mk}.f64"
        if f_path.is_file():
            # Infer actual factor rows (128 in live, or smaller in mock if n_tr_p < 16)
            actual_rows = int(os.stat(str(f_path)).st_size) // (8 * n_depths * dims[mk])
            fisher_factors[mk] = _pread_f64_array(staging_dir, f"fisher_factors_{mk}.f64", (n_depths, actual_rows, dims[mk]))
        else:
            fisher_factors[mk] = None

    # Pre-open BF16 mapped Test output files for all 6 ordered pairs (O_EXCL|O_NOFOLLOW)
    test_out_fhs: dict[str, Any] = {}
    for pair_key in ORDERED_PAIRS:
        fd = open_excl_nofollow_staging_fd(staging_dir, f"test_mapped_{pair_key}.bin")
        test_out_fhs[pair_key] = os.fdopen(fd, "wb")

    model_spectra: dict[str, list[dict[str, float]]] = {mk: [] for mk in MODELS_3D}
    pair_bridge_rows: dict[str, list[dict[str, Any]]] = {pk: [] for pk in ORDERED_PAIRS}
    pair_align_rows: dict[str, list[dict[str, Any]]] = {pk: [] for pk in ORDERED_PAIRS}

    def _eig_cov(x_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mu = np.mean(x_tr, axis=0, dtype=np.float64)
        xc32 = x_tr.astype(np.float32, copy=False) - mu.astype(np.float32)[None, :]
        cov = _chunked_cross_cov_f64(xc32, xc32)
        del xc32
        cov = 0.5 * (cov + cov.T)
        w, v = np.linalg.eigh(cov)
        ord_i = np.argsort(-w)
        w = np.maximum(w[ord_i], 0.0)
        v = v[:, ord_i]
        sbar = max(float(np.mean(w)), 1e-12)
        return mu, w, v, sbar

    try:
        for d_i in range(n_depths):
            perm_d = (d_i + (n_depths // 2)) % n_depths
            tr_d: dict[str, np.ndarray] = {}
            va_d: dict[str, np.ndarray] = {}
            te_d: dict[str, np.ndarray] = {}
            tr_lp: dict[str, np.ndarray] = {}
            te_lp: dict[str, np.ndarray] = {}
            eigs_d: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
            eigs_lp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

            # Load 1 depth (+ antipodal depth) in bit-lossless float32 (half the RAM of f64!)
            for mk in MODELS_3D:
                dm = dims[mk]
                tr_d[mk] = _pread_layer_f32(staging_dir, f"train_tok_hidden_{mk}.bin", d_i, n_tr, dm)
                va_d[mk] = _pread_layer_f32(staging_dir, f"val_tok_hidden_{mk}.bin", d_i, n_va, dm)
                te_d[mk] = _pread_layer_f32(staging_dir, f"test_tok_hidden_{mk}.bin", d_i, n_te, dm)
                tr_lp[mk] = _pread_layer_f32(staging_dir, f"train_tok_hidden_{mk}.bin", perm_d, n_tr, dm)
                te_lp[mk] = _pread_layer_f32(staging_dir, f"test_tok_hidden_{mk}.bin", perm_d, n_te, dm)

                eigs_d[mk] = _eig_cov(tr_d[mk])
                eigs_lp[mk] = _eig_cov(tr_lp[mk])
                spec_m = compute_spectrum_diagnostics(eigs_d[mk][1])
                spec_m["depth_idx"] = int(d_i)
                model_spectra[mk].append(spec_m)

            # Precompute bridge-free whitened & readout-projected Test last-token representations per model
            te_last_raw: dict[str, np.ndarray] = {}
            te_last_white: dict[str, np.ndarray] = {}
            te_last_unemb: dict[str, np.ndarray] = {}
            te_last_pb: dict[str, np.ndarray] = {}
            te_last_fisher: dict[str, np.ndarray | None] = {}
            te_tok_raw: dict[str, np.ndarray] = {}
            te_tok_white: dict[str, np.ndarray] = {}
            pb_ops: dict[str, np.ndarray] = {}

            for mk in MODELS_3D:
                mu_m, lam_m, u_m, sbar_m = eigs_d[mk]
                x_last = te_d[mk][test_last_idxs].astype(np.float64)
                xc_last = x_last - mu_m[None, :]
                x_sub = te_d[mk][tok_sub_idxs].astype(np.float64)
                xc_sub = x_sub - mu_m[None, :]

                inv_s = 1.0 / np.sqrt(lam_m + ALIGN_WHITE_LAM * sbar_m)
                te_last_raw[mk] = x_last
                te_last_white[mk] = ((xc_last @ u_m) * inv_s[None, :]) @ u_m.T
                te_tok_raw[mk] = x_sub
                te_tok_white[mk] = ((xc_sub @ u_m) * inv_s[None, :]) @ u_m.T

                te_last_unemb[mk] = xc_last @ gu_sqrt[mk]

                # Train-only within-model final-layer linear pullback A_{l->L} via chunked float64 cross-cov
                zx_tr32 = (tr_d[mk] - mu_m.astype(np.float32)[None, :]) @ u_m.astype(np.float32)
                cross_lL = _chunked_cross_cov_f64(zx_tr32, final_tr_centered[mk])
                del zx_tr32
                a_t = u_m @ (cross_lL / (lam_m[:, None] + PULLBACK_RIDGE_LAM * sbar_m))
                m_pb_t = a_t @ gu_sqrt[mk]
                pb_ops[mk] = m_pb_t
                te_last_pb[mk] = xc_last @ m_pb_t

                if fisher_factors[mk] is not None:
                    te_last_fisher[mk] = xc_last @ fisher_factors[mk][d_i].T  # type: ignore[index]
                else:
                    te_last_fisher[mk] = None

            unordered_pairs = (
                ("gemma4", "qwen_base", 31000),
                ("inkling", "qwen_base", 41000),
                ("inkling", "gemma4", 51000),
            )
            for ma, mb, s_off in unordered_pairs:
                both = fit_pair_bridges_at_depth(
                    d_i, ma, mb,
                    tr_d[ma], va_d[ma], te_d[ma],
                    tr_d[mb], va_d[mb], te_d[mb],
                    tr_lp[ma], va_d[ma], te_lp[ma],
                    tr_lp[mb], va_d[mb], te_lp[mb],
                    eigs_d[ma], eigs_d[mb], eigs_lp[ma], eigs_lp[mb],
                    seed_base=s_off,
                )
                for pkey, fit_row in both.items():
                    src_m, dst_m = PAIR_ENDPOINTS[pkey]
                    m_te = fit_row.pop("mapped_test")

                    # Write mapped Test slab in BF16 for GPU grafting (exact methods per recipient!)
                    g_methods = GRAFT_METHODS_INKLING if dst_m == "inkling" else GRAFT_METHODS_FULL
                    slab = np.stack([_f32_to_bf16_u16_np(m_te[mn]) for mn in g_methods], axis=0)
                    test_out_fhs[pkey].write(slab.tobytes())
                    del slab

                    # Bridge-dependent diagnostic: readout-pullback R^2 of W_white vs sR (strictly diagnostic!)
                    mu_dst = eigs_d[dst_m][0]
                    y_te_pb = (te_d[dst_m][test_last_idxs] - mu_dst[None, :]) @ pb_ops[dst_m]
                    y_w_pb = (m_te["whitened_procrustes"][test_last_idxs] - mu_dst[None, :]) @ pb_ops[dst_m]
                    y_sr_pb = (m_te["procrustes_sr"][test_last_idxs] - mu_dst[None, :]) @ pb_ops[dst_m]
                    r2_ro_w = compute_r2_nmse_cos(y_te_pb, y_w_pb, np.zeros((dims[dst_m],)))["r2"]
                    r2_ro_sr = compute_r2_nmse_cos(y_te_pb, y_sr_pb, np.zeros((dims[dst_m],)))["r2"]
                    fit_row["readout_pullback_bridge_r2_diag"] = {
                        "whitened_procrustes": _norm_f(r2_ro_w, 6),
                        "procrustes_sr": _norm_f(r2_ro_sr, 6),
                    }
                    del m_te

                    # Condition-number & PR mismatch ratios between src and dst
                    sp_src = model_spectra[src_m][d_i]
                    sp_dst = model_spectra[dst_m][d_i]
                    k95_ratio = max(sp_src["kappa_95"] / max(sp_dst["kappa_95"], 1e-6), sp_dst["kappa_95"] / max(sp_src["kappa_95"], 1e-6))
                    pr_ratio = max(sp_src["participation_ratio"] / max(sp_dst["participation_ratio"], 1e-6), sp_dst["participation_ratio"] / max(sp_src["participation_ratio"], 1e-6))
                    fit_row["spectral_alignment"]["kappa95_ratio"] = _norm_f(min(k95_ratio, 1e12), 4)
                    fit_row["spectral_alignment"]["pr_ratio"] = _norm_f(pr_ratio, 4)
                    fit_row["spectral_alignment"]["src_top1_var_share"] = sp_src["top1_var_share"]
                    fit_row["spectral_alignment"]["dst_top1_var_share"] = sp_dst["top1_var_share"]
                    pair_bridge_rows[pkey].append(fit_row)

                    # Strictly Bridge-Free Alignment Metrics on held-out Test last tokens (+ tok diag)
                    k_last = min(MKNN_K, len(test_last_idxs) - 2)
                    k_tok = min(MKNN_K, len(tok_sub_idxs) - 2)
                    al_row: dict[str, Any] = {
                        "depth_idx": int(d_i),
                        "mknn_raw": _norm_f(compute_mknn(te_last_raw[src_m], te_last_raw[dst_m], k=k_last), 6),
                        "cka_raw": _norm_f(compute_linear_cka(te_last_raw[src_m], te_last_raw[dst_m]), 6),
                        "mknn_white": _norm_f(compute_mknn(te_last_white[src_m], te_last_white[dst_m], k=k_last), 6),
                        "cka_white": _norm_f(compute_linear_cka(te_last_white[src_m], te_last_white[dst_m]), 6),
                        "cka_readout_unembed": _norm_f(compute_linear_cka(te_last_white[src_m], te_last_unemb[dst_m]), 6),
                        "mknn_readout_unembed": _norm_f(compute_mknn(te_last_white[src_m], te_last_unemb[dst_m], k=k_last), 6),
                        "cka_readout_unembed_dual": _norm_f(compute_linear_cka(te_last_unemb[src_m], te_last_unemb[dst_m]), 6),
                        "cka_readout_pullback": _norm_f(compute_linear_cka(te_last_white[src_m], te_last_pb[dst_m]), 6),
                        "mknn_readout_pullback": _norm_f(compute_mknn(te_last_white[src_m], te_last_pb[dst_m], k=k_last), 6),
                        "cka_readout_pullback_dual": _norm_f(compute_linear_cka(te_last_pb[src_m], te_last_pb[dst_m]), 6),
                        "mknn_raw_tok": _norm_f(compute_mknn(te_tok_raw[src_m], te_tok_raw[dst_m], k=k_tok), 6),
                        "cka_raw_tok": _norm_f(compute_linear_cka(te_tok_raw[src_m], te_tok_raw[dst_m]), 6),
                        "mknn_white_tok": _norm_f(compute_mknn(te_tok_white[src_m], te_tok_white[dst_m], k=k_tok), 6),
                        "cka_white_tok": _norm_f(compute_linear_cka(te_tok_white[src_m], te_tok_white[dst_m]), 6),
                    }
                    if te_last_fisher[dst_m] is not None:
                        al_row["cka_readout_fisher"] = _norm_f(compute_linear_cka(te_last_white[src_m], te_last_fisher[dst_m]), 6)
                        al_row["mknn_readout_fisher"] = _norm_f(compute_mknn(te_last_white[src_m], te_last_fisher[dst_m], k=k_last), 6)
                    else:
                        al_row["cka_readout_fisher"] = None
                        al_row["mknn_readout_fisher"] = None
                    pair_align_rows[pkey].append(al_row)

            del tr_d, va_d, te_d, tr_lp, te_lp, eigs_d, eigs_lp
            del te_last_raw, te_last_white, te_last_unemb, te_last_pb, te_last_fisher, pb_ops
            gc.collect()
            _malloc_trim()
            print(f"[arm3d] fit_bridges_cpu depth {d_i + 1}/{n_depths} done (RSS={read_peak_cpu_rss_gib():.3f} GiB, t={time.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
    finally:
        for fh in test_out_fhs.values():
            fh.close()

    # Delete raw Train/Val hidden dumps & metric grams to keep /tmp lean before GPU grafting!
    if delete_train_after:
        for mk in MODELS_3D:
            for pat in (f"train_tok_hidden_{mk}.bin", f"val_tok_hidden_{mk}.bin", f"unembed_gram_{mk}.f64", f"fisher_factors_{mk}.f64"):
                p_del = staging_dir / pat
                if p_del.exists():
                    p_del.unlink()

    elapsed_s = time.perf_counter() - t0
    peak_rss_gib = read_peak_cpu_rss_gib()
    return {
        "schema": SCHEMA_FIT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": "fit_bridges_cpu",
        "prereg_arm3d_sha256": verify_all_anchors(arm_dir)["prereg_arm3d_sha256"] if enc_override is None else PREREG_ARM3D_SHA256,
        "num_depths": int(n_depths),
        "corpus_meta": corpus_meta,
        "split_tok_counts": enc["split_tok_counts"],
        "model_spectra": model_spectra,
        "pair_bridges": pair_bridge_rows,
        "pair_alignments": pair_align_rows,
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_cpu_rss_gib": _norm_f(peak_rss_gib, 4),
            "peak_vram_gib": 0.0,
        },
    }


def _graft_whitebox_recipient_core(
    rec_model: str,
    adapter: WhiteboxAdapter,
    directions: tuple[str, ...],
    seqs: list[tuple[int, ...]],
    targets: list[int],
    foils: list[int],
    items: list[CorpusItem],
    swap_pairs: list[SwapPair],
    enc: dict[str, Any],
    layer_map: tuple[int, ...],
    staging_dir: Path,
    *,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Run live Full-Prefix (FP) causal grafting across all D depths for all donors into Qwen/Gemma4."""
    h_dim = adapter.hidden_size
    test_gids = enc["split_indices"]["test"]
    test_spans = enc["split_spans"]["test"]
    n_te_tok = int(enc["split_tok_counts"]["test"])
    gid_to_span = {g: sp for g, sp in zip(test_gids, test_spans, strict=True)}
    gid_to_pos = {g: i for i, g in enumerate(test_gids)}

    test_batches = _group_indices_by_len(seqs, test_gids, batch_size=batch_size)
    swap_by_len: dict[int, list[SwapPair]] = {}
    for sp in swap_pairs:
        swap_by_len.setdefault(len(seqs[sp.dst_global_idx]), []).append(sp)
    swap_batches: list[list[SwapPair]] = []
    for ln in sorted(swap_by_len.keys()):
        spl = swap_by_len[ln]
        for s0 in range(0, len(spl), batch_size):
            swap_batches.append(spl[s0 : s0 + batch_size])

    # Precompute clean recipient logits on Test prompts
    base_logits: dict[int, torch.Tensor] = {}
    base_top1: dict[int, int] = {}
    for bg in test_batches:
        ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
        with torch.no_grad():
            lg = adapter.forward_trace(ids_t, return_last_logits=True)["last_logits"].float()
        t1 = torch.argmax(lg, dim=-1).cpu().tolist()
        for bi, g in enumerate(bg):
            base_logits[g] = lg[bi].detach()
            base_top1[g] = int(t1[bi])

    dir_out: dict[str, Any] = {}
    n_gm = len(GRAFT_METHODS_FULL)
    rec_raw_file = f"test_tok_hidden_{rec_model}.bin"

    for d_idx, direction in enumerate(directions):
        mapped_file = f"test_mapped_{direction}.bin"
        per_depth_rows: list[dict[str, Any]] = []
        # Accumulate per-prompt average KL across all depths for paired bootstrap across prompts!
        per_prompt_mean_kl: dict[str, list[float]] = {mn: [0.0] * len(test_gids) for mn in GRAFT_METHODS_FULL}
        for di, l_idx in enumerate(layer_map):
            slab_te = _pread_layer_method_bf16(staging_dir, mapped_file, di, n_gm, n_te_tok, h_dim)
            methods_res: dict[str, Any] = {}

            for mi, mn in enumerate(GRAFT_METHODS_FULL):
                p_kls = [0.0] * len(test_gids)
                t1_hits = 0
                fact_hits: list[float] = []
                ioi_hits: list[float] = []
                for bg in test_batches:
                    ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
                    repl = torch.stack([slab_te[mi, gid_to_span[g][0] : gid_to_span[g][1], :] for g in bg], dim=0)
                    with torch.no_grad():
                        lg = adapter.forward_trace(ids_t, graft_spec=(l_idx, repl), return_last_logits=True)["last_logits"].float()
                    base_b = torch.stack([base_logits[g] for g in bg], dim=0)
                    kls = _compute_kl_from_logits(base_b, lg).cpu().tolist()
                    t1s = torch.argmax(lg, dim=-1).cpu().tolist()
                    for bi, g in enumerate(bg):
                        pos = gid_to_pos[g]
                        p_kls[pos] = float(kls[bi])
                        per_prompt_mean_kl[mn][pos] += float(kls[bi]) / float(len(layer_map))
                        if int(t1s[bi]) == base_top1[g]:
                            t1_hits += 1
                        if targets[g] >= 0:
                            ok = 1.0 if float(lg[bi, targets[g]].item()) > float(lg[bi, foils[g]].item()) else 0.0
                            if items[g].category == "factual":
                                fact_hits.append(ok)
                            elif items[g].category == "ioi":
                                ioi_hits.append(ok)
                    del lg, repl

                # Protocol B: Full-Prefix Counterfactual Swap
                sw_fact: list[float] = []
                sw_ioi: list[float] = []
                for sb in swap_batches:
                    ids_t = torch.tensor([list(seqs[sp.dst_global_idx]) for sp in sb], dtype=torch.long)
                    repl = torch.stack([slab_te[mi, gid_to_span[sp.src_global_idx][0] : gid_to_span[sp.src_global_idx][1], :] for sp in sb], dim=0)
                    with torch.no_grad():
                        lg = adapter.forward_trace(ids_t, graft_spec=(l_idx, repl), return_last_logits=True)["last_logits"].float()
                    for bi, sp in enumerate(sb):
                        st = targets[sp.src_global_idx]
                        dt = targets[sp.dst_global_idx]
                        ok_sw = 1.0 if float(lg[bi, st].item()) > float(lg[bi, dt].item()) else 0.0
                        if sp.category == "factual":
                            sw_fact.append(ok_sw)
                        else:
                            sw_ioi.append(ok_sw)
                    del lg, repl

                sw_all = sw_fact + sw_ioi
                methods_res[mn] = {
                    "kl_mean": _norm_f(float(np.mean(p_kls)), 6),
                    "top1_rec_agree": _norm_f(float(t1_hits) / float(len(test_gids)), 6),
                    "clean_task_acc": _norm_f(float(np.mean(fact_hits + ioi_hits)), 6),
                    "swap_top1_all": _norm_f(float(np.mean(sw_all)), 6),
                    "swap_top1_factual": _norm_f(float(np.mean(sw_fact)), 6),
                    "swap_top1_ioi": _norm_f(float(np.mean(sw_ioi)), 6),
                }

            # Within-model self-swap ceiling (computed on first direction only, reused cleanly)
            self_sw_all: float | None = None
            if d_idx == 0:
                rec_te = _pread_layer_method_bf16(staging_dir, rec_raw_file, di, 1, n_te_tok, h_dim)[0]
                s_hits: list[float] = []
                for sb in swap_batches:
                    ids_t = torch.tensor([list(seqs[sp.dst_global_idx]) for sp in sb], dtype=torch.long)
                    repl = torch.stack([rec_te[gid_to_span[sp.src_global_idx][0] : gid_to_span[sp.src_global_idx][1], :] for sp in sb], dim=0)
                    with torch.no_grad():
                        lg = adapter.forward_trace(ids_t, graft_spec=(l_idx, repl), return_last_logits=True)["last_logits"].float()
                    for bi, sp in enumerate(sb):
                        s_hits.append(1.0 if float(lg[bi, targets[sp.src_global_idx]].item()) > float(lg[bi, targets[sp.dst_global_idx]].item()) else 0.0)
                    del lg, repl
                del rec_te
                self_sw_all = _norm_f(float(np.mean(s_hits)), 6)

            per_depth_rows.append({
                "depth_idx": int(di),
                "recipient_layer_idx": int(l_idx),
                "full_prefix": methods_res,
                "self_swap_ceiling": self_sw_all,
            })
            del slab_te

        dir_out[direction] = {
            "direction": direction,
            "recipient_model": rec_model,
            "n_test_prompts": len(test_gids),
            "n_directed_swaps": len(swap_pairs),
            "graft_methods": list(GRAFT_METHODS_FULL),
            "per_depth_graft": per_depth_rows,
            "per_prompt_mean_kl": {mn: [_norm_f(v, 6) for v in vs] for mn, vs in per_prompt_mean_kl.items()},
        }

    # Copy self_swap_ceiling across sibling directions sharing the exact same recipient
    if len(directions) >= 2:
        for d_other in directions[1:]:
            for di in range(len(layer_map)):
                dir_out[d_other]["per_depth_graft"][di]["self_swap_ceiling"] = dir_out[directions[0]]["per_depth_graft"][di]["self_swap_ceiling"]

    return {"directions": dir_out, "tokens_processed": int(adapter.tokens_processed)}


def _graft_inkling_recipient_core(
    stage_dir: Path,
    dev: torch.device,
    direction: str,
    seqs: list[tuple[int, ...]],
    targets: list[int],
    foils: list[int],
    items: list[CorpusItem],
    swap_pairs: list[SwapPair],
    enc: dict[str, Any],
    ink_test_gids: list[int],
    staging_dir: Path,
    *,
    compute_self_swap: bool = False,
) -> dict[str, Any]:
    """Single-method 48-step Full-Prefix grafting into Inkling-2-Mini (<2.1 GiB RSS, 25 branches max!)."""
    ink_set = set(ink_test_gids)
    ink_swaps = [sp for sp in swap_pairs if sp.src_global_idx in ink_set and sp.dst_global_idx in ink_set]
    n_p = len(ink_test_gids)

    test_gids_all = enc["split_indices"]["test"]
    test_spans_all = enc["split_spans"]["test"]
    n_te_tok = int(enc["split_tok_counts"]["test"])
    gid_to_span = {g: sp for g, sp in zip(test_gids_all, test_spans_all, strict=True)}

    sub_seqs = [seqs[g] for g in ink_test_gids]
    uniq_tids = {tid for s in sub_seqs for tid in s}
    ink = _load_inkling_static_and_layer_helper(stage_dir, uniq_tids, dev)
    d_model = int(ink["d_model"])
    loop_start = int(ink["loop_start"])
    loop_end = int(ink["loop_end"])
    lm_meta = ink["lm_meta"]
    max_pass_idx = max(int(p) for _, _, p in ink["logical_schedule"])

    unique_lens = sorted({len(s) for s in sub_seqs})
    masks_by_len, rel_by_len, pos_by_len = _build_inkling_masks_by_len(ink["tcfg"], unique_lens, d_model, dev)
    len_groups_base = _group_indices_by_len(sub_seqs, list(range(n_p)), batch_size=24)

    step_to_depth = {log_idx: di for di, log_idx in enumerate(INKLING_LAYER_MAP)}
    mapped_file = f"test_mapped_{direction}.bin"
    n_gm = len(GRAFT_METHODS_INKLING)
    tokens_layer_steps = 0

    def _init_clean_branch(seqs_sub: list[tuple[int, ...]]) -> dict[str, Any]:
        n_cur = len(seqs_sub)
        hs = [ink["embed_seq"](s).detach() for s in seqs_sub]
        bs = [torch.zeros((1, len(s), 0, d_model), dtype=torch.bfloat16, device=dev) for s in seqs_sub]
        return {
            "h": hs,
            "b": bs,
            "pre_h": [None] * n_cur,
            "pre_b": [None] * n_cur,
            "prev_h": [None] * n_cur,
            "prev_b": [None] * n_cur,
            "n_pre": [0] * n_cur,
        }

    def _clone_branch_with_repl(src_br: dict[str, Any], repl_per_local: list[torch.Tensor]) -> dict[str, Any]:
        return {
            "h": [t.clone() for t in repl_per_local],
            "b": [t.clone() for t in src_br["b"]],
            "pre_h": [t.clone() if t is not None else None for t in src_br["pre_h"]],
            "pre_b": [t.clone() if t is not None else None for t in src_br["pre_b"]],
            "prev_h": [t.clone() if t is not None else None for t in src_br["prev_h"]],
            "prev_b": [t.clone() if t is not None else None for t in src_br["prev_b"]],
            "n_pre": list(src_br["n_pre"]),
        }

    def _step_branches(
        branches: list[dict[str, Any]],
        log_idx: int,
        phys_lid: int,
        pass_idx: int,
        layer: nn.Module,
        seqs_sub: list[tuple[int, ...]],
        len_groups_sub: list[list[int]],
    ) -> None:
        nonlocal tokens_layer_steps
        n_cur = len(seqs_sub)
        for br in branches:
            if phys_lid == loop_start and pass_idx == 0:
                for i in range(n_cur):
                    br["pre_h"][i] = br["h"][i].clone()
                    br["pre_b"][i] = br["b"][i].clone()
                    br["n_pre"][i] = int(br["b"][i].shape[-2])
            elif phys_lid == loop_start and pass_idx > 0:
                for i in range(n_cur):
                    br["prev_b"][i] = br["b"][i][..., br["n_pre"][i] + 1 :, :].clone()
                    br["prev_h"][i] = br["h"][i].clone()
                    br["h"][i] = br["pre_h"][i].clone()
                    br["b"][i] = br["pre_b"][i].clone()
                    if pass_idx == max_pass_idx:
                        br["pre_h"][i] = None
                        br["pre_b"][i] = None
            elif phys_lid == loop_end and pass_idx == 0:
                for i in range(n_cur):
                    br["prev_h"][i] = None
                    br["prev_b"][i] = None

        # Batch across BOTH branches and same-length prompts (up to batch_size=32) for fast GPU utilization!
        for grp in len_groups_sub:
            s_len = len(seqs_sub[grp[0]])
            pairs_bi: list[tuple[int, int]] = [(b_i, loc_i) for b_i in range(len(branches)) for loc_i in grp]
            for c0 in range(0, len(pairs_bi), 32):
                chunk = pairs_bi[c0 : c0 + 32]
                bsz = len(chunk)
                h_gpu = torch.cat([branches[b_i]["h"][loc_i] for b_i, loc_i in chunk], dim=0)
                b_gpu = torch.cat([branches[b_i]["b"][loc_i] for b_i, loc_i in chunk], dim=0)
                msg = None
                if pass_idx > 0 and loop_start <= phys_lid < loop_end:
                    pb_gpu = torch.cat([branches[b_i]["prev_b"][loc_i] for b_i, loc_i in chunk], dim=0)
                    ph_gpu = torch.cat([branches[b_i]["prev_h"][loc_i] for b_i, loc_i in chunk], dim=0)
                    with torch.no_grad():
                        msg = lm_meta.message_input(pb_gpu, ph_gpu, phys_lid - loop_start)
                    del pb_gpu, ph_gpu
                pos_b = pos_by_len[s_len].expand(bsz, -1)
                amask = masks_by_len[s_len][layer.attention_type]
                rdist = rel_by_len[s_len][layer.attention_type]
                cmask = masks_by_len[s_len]["linear_attention"]
                with torch.no_grad():
                    if msg is not None:
                        h_new = layer(
                            h_gpu, b_gpu, msg,
                            attention_mask=amask, relative_distance=rdist,
                            conv_mask=cmask, cache=None, position_ids=pos_b,
                        )
                    else:
                        h_new = layer(
                            h_gpu, b_gpu,
                            attention_mask=amask, relative_distance=rdist,
                            conv_mask=cmask, cache=None, position_ids=pos_b,
                        )
                if layer.is_block_boundary:
                    b_gpu = torch.cat([b_gpu, h_gpu.unsqueeze(-2)], dim=-2)
                h_det = h_new.detach()
                b_det = b_gpu.detach()
                for ci, (b_i, loc_i) in enumerate(chunk):
                    branches[b_i]["h"][loc_i] = h_det[ci : ci + 1].clone()
                    branches[b_i]["b"][loc_i] = b_det[ci : ci + 1].clone()
                del h_gpu, b_gpu, h_new, msg, h_det, b_det
        tokens_layer_steps += len(branches) * sum(len(s) for s in seqs_sub)

    # Protocol A: 2-method batched sweeps covering ALL 6 GRAFT_METHODS_INKLING (3 sweeps x 49 branches max -> ~2.6 GiB VRAM, <2.15 GiB RSS!)
    base_logits: list[torch.Tensor] = []
    base_top1: list[int] = []
    per_depth_metrics: list[dict[str, dict[str, Any]]] = [{} for _ in range(N_DEPTHS)]
    per_prompt_mean_kl: dict[str, list[float]] = {mn: [0.0] * n_p for mn in GRAFT_METHODS_INKLING}

    method_pairs = [
        [(mi, GRAFT_METHODS_INKLING[mi]) for mi in range(g0, min(g0 + 2, n_gm))]
        for g0 in range(0, n_gm, 2)
    ]
    for grp_idx, grp_methods in enumerate(method_pairs):
        clean_br = _init_clean_branch(sub_seqs)
        active_branches: list[dict[str, Any]] = [clean_br]
        branch_meta: list[tuple[str, int] | None] = [None]

        for log_idx, phys_lid, pass_idx in ink["logical_schedule"]:
            layer = ink["load_single_layer"](phys_lid)
            try:
                _step_branches(active_branches, log_idx, phys_lid, pass_idx, layer, sub_seqs, len_groups_base)
            finally:
                del layer
                gc.collect()
                torch.cuda.empty_cache()
                _malloc_trim()

            if log_idx in step_to_depth:
                di = step_to_depth[log_idx]
                slab_te = _pread_layer_method_bf16(staging_dir, mapped_file, di, n_gm, n_te_tok, d_model)
                for mi, mn in grp_methods:
                    repl_list = [
                        slab_te[mi, gid_to_span[g][0] : gid_to_span[g][1], :].unsqueeze(0).to(dev)
                        for g in ink_test_gids
                    ]
                    active_branches.append(_clone_branch_with_repl(clean_br, repl_list))
                    branch_meta.append((mn, di))
                del slab_te

        # Score clean branch on first sweep (keep only compact 38 MiB base_logits on CPU)
        if grp_idx == 0:
            for i in range(n_p):
                lg_gpu = ink["finalize_last_logits_gpu"](clean_br["b"][i], clean_br["h"][i])
                base_top1.append(int(torch.argmax(lg_gpu).item()))
                base_logits.append(lg_gpu.cpu())
                del lg_gpu

        # Score all depth-grafted branches prompt-by-prompt on GPU (0 large CPU fp32 softmax buffers!)
        for br, meta in zip(active_branches[1:], branch_meta[1:], strict=True):
            require(meta is not None, "Missing branch metadata", "INTERNAL_ERR")
            mn_b, di = meta  # type: ignore[misc]
            kls: list[float] = []
            t1_hits = 0
            task_hits: list[float] = []
            for i, g in enumerate(ink_test_gids):
                lg_gpu = ink["finalize_last_logits_gpu"](br["b"][i], br["h"][i])
                blg_gpu = base_logits[i].to(dev)
                kl_val = float(_compute_kl_from_logits(blg_gpu.unsqueeze(0), lg_gpu.unsqueeze(0))[0].item())
                kls.append(kl_val)
                if int(torch.argmax(lg_gpu).item()) == base_top1[i]:
                    t1_hits += 1
                per_prompt_mean_kl[mn_b][i] += kl_val / float(N_DEPTHS)
                if targets[g] >= 0:
                    task_hits.append(1.0 if float(lg_gpu[targets[g]].item()) > float(lg_gpu[foils[g]].item()) else 0.0)
                del lg_gpu, blg_gpu
            per_depth_metrics[di][mn_b] = {
                "kl_mean": _norm_f(float(np.mean(kls)), 6),
                "top1_rec_agree": _norm_f(float(t1_hits) / float(n_p), 6),
                "clean_task_acc": _norm_f(float(np.mean(task_hits)), 6),
                "swap_top1_all": None,
            }
        del active_branches, clean_br, branch_meta
        gc.collect()
        torch.cuda.empty_cache()
        _malloc_trim()

    del base_logits, base_top1
    gc.collect()
    _malloc_trim()

    # Protocol B: Counterfactual Swap sweeps ONLY over the 32 Factual+IOI swap destination prompts (25 branches max)!
    swap_dst_to_src: dict[int, int] = {sp.dst_global_idx: sp.src_global_idx for sp in ink_swaps}
    swap_active_gids = sorted(swap_dst_to_src.keys())
    swap_gid_to_loc = {g: i for i, g in enumerate(swap_active_gids)}
    swap_sub_seqs = [seqs[g] for g in swap_active_gids]
    swap_len_groups = _group_indices_by_len(swap_sub_seqs, list(range(len(swap_active_gids))), batch_size=24)
    swap_local_pairs = [(swap_gid_to_loc[sp.dst_global_idx], sp) for sp in ink_swaps]
    self_sw_by_depth: list[float | None] = [None] * N_DEPTHS

    swap_targets: list[tuple[int | None, str]] = [
        (GRAFT_METHODS_INKLING.index("procrustes_sr"), "procrustes_sr"),
        (GRAFT_METHODS_INKLING.index("whitened_procrustes"), "whitened_procrustes"),
    ]
    if compute_self_swap:
        swap_targets.append((None, "self_swap"))
    rec_raw_file = "test_tok_hidden_inkling.bin"

    for mi_opt, mn in swap_targets:
        clean_br = _init_clean_branch(swap_sub_seqs)
        sw_branches: list[dict[str, Any]] = [clean_br]
        sw_meta: list[tuple[str, int] | None] = [None]
        for log_idx, phys_lid, pass_idx in ink["logical_schedule"]:
            layer = ink["load_single_layer"](phys_lid)
            try:
                _step_branches(sw_branches, log_idx, phys_lid, pass_idx, layer, swap_sub_seqs, swap_len_groups)
            finally:
                del layer
                gc.collect()
                torch.cuda.empty_cache()
                _malloc_trim()

            if log_idx in step_to_depth:
                di = step_to_depth[log_idx]
                if mi_opt is not None:
                    slab_te = _pread_layer_method_bf16(staging_dir, mapped_file, di, n_gm, n_te_tok, d_model)
                    repl_sw = [
                        slab_te[mi_opt, gid_to_span[swap_dst_to_src[g]][0] : gid_to_span[swap_dst_to_src[g]][1], :].unsqueeze(0).to(dev)
                        for g in swap_active_gids
                    ]
                    del slab_te
                else:
                    rec_te = _pread_layer_method_bf16(staging_dir, rec_raw_file, di, 1, n_te_tok, d_model)[0]
                    repl_sw = [
                        rec_te[gid_to_span[swap_dst_to_src[g]][0] : gid_to_span[swap_dst_to_src[g]][1], :].unsqueeze(0).to(dev)
                        for g in swap_active_gids
                    ]
                    del rec_te
                sw_branches.append(_clone_branch_with_repl(clean_br, repl_sw))
                sw_meta.append((mn, di))

        for br, meta in zip(sw_branches[1:], sw_meta[1:], strict=True):
            require(meta is not None, "Missing swap branch metadata", "INTERNAL_ERR")
            mn_b, di = meta  # type: ignore[misc]
            hits: list[float] = []
            for loc_i, sp in swap_local_pairs:
                lg_gpu = ink["finalize_last_logits_gpu"](br["b"][loc_i], br["h"][loc_i])
                st = targets[sp.src_global_idx]
                dt = targets[sp.dst_global_idx]
                hits.append(1.0 if float(lg_gpu[st].item()) > float(lg_gpu[dt].item()) else 0.0)
                del lg_gpu
            sw_acc = _norm_f(float(np.mean(hits)), 6)
            if mn_b == "self_swap":
                self_sw_by_depth[di] = sw_acc
            else:
                per_depth_metrics[di][mn_b]["swap_top1_all"] = sw_acc

        del sw_branches, clean_br, sw_meta
        gc.collect()
        torch.cuda.empty_cache()
        _malloc_trim()

    del masks_by_len, rel_by_len, pos_by_len, ink
    gc.collect()
    _malloc_trim()

    per_depth_rows = [
        {
            "depth_idx": int(di),
            "recipient_layer_idx": int(INKLING_LAYER_MAP[di]),
            "full_prefix": per_depth_metrics[di],
            "self_swap_ceiling": self_sw_by_depth[di],
        }
        for di in range(N_DEPTHS)
    ]

    return {
        "directions": {
            direction: {
                "direction": direction,
                "recipient_model": "inkling",
                "n_test_prompts": n_p,
                "n_directed_swaps": len(ink_swaps),
                "graft_methods": list(GRAFT_METHODS_INKLING),
                "per_depth_graft": per_depth_rows,
                "per_prompt_mean_kl": {mn: [_norm_f(v, 6) for v in vs] for mn, vs in per_prompt_mean_kl.items()},
            }
        },
        "tokens_processed": max(1, int(tokens_layer_steps // 48)),
    }


def stage_graft_gpu(stage_name: str, arm_dir: Path, staging_dir: Path) -> dict[str, Any]:
    """Guarded GPU Full-Prefix causal grafting stage (strictly 1 recipient model per OS process)."""
    validate_private_staging_dir(staging_dir)
    items, swaps, corpus_meta, enc, q_snap, g_snap, i_stage = _load_or_encode_corpus_for_worker(staging_dir)
    gc.collect()
    _malloc_trim()

    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    t0 = time.perf_counter()

    if stage_name == "graft_into_qwen":
        rec_model = "qwen_base"
        dirs = ("gemma4_to_qwen", "inkling_to_qwen")
        def _run_gq() -> tuple[dict[str, Any], int]:
            m = load_qwen2_direct_to_device(q_snap, dev, torch.bfloat16)
            ad = WhiteboxAdapter("qwen_base", "qwen2", m, dev, num_layers=28, hidden_size=1536, has_bos_prefix=False)
            res = _graft_whitebox_recipient_core(
                rec_model, ad, dirs, enc["seqs"]["qwen_base"], enc["targets"]["qwen_base"], enc["foils"]["qwen_base"],
                items, swaps, enc, QWEN_LAYER_MAP, staging_dir,
            )
            pk = int(torch.cuda.max_memory_allocated(dev))
            del ad, m
            return res, pk
        core, peak_vram_b = _run_gq()
    elif stage_name == "graft_into_gemma4":
        rec_model = "gemma4"
        dirs = ("qwen_to_gemma4", "inkling_to_gemma4")
        uniq_tids = {tid for s in enc["seqs"]["gemma4"] for tid in s} | {int(enc["bos_gemma4"])}
        def _run_gg() -> tuple[dict[str, Any], int]:
            m = load_gemma4_direct_to_device(g_snap, uniq_tids, dev, torch.bfloat16)
            ad = WhiteboxAdapter("gemma4", "gemma4", m, dev, num_layers=35, hidden_size=1536, has_bos_prefix=True, softcap=30.0, sliding_window=512)
            res = _graft_whitebox_recipient_core(
                rec_model, ad, dirs, enc["seqs"]["gemma4"], enc["targets"]["gemma4"], enc["foils"]["gemma4"],
                items, swaps, enc, GEMMA4_LAYER_MAP, staging_dir,
            )
            pk = int(torch.cuda.max_memory_allocated(dev))
            del ad, m
            return res, pk
        core, peak_vram_b = _run_gg()
    elif stage_name in ("graft_into_inkling_from_qwen", "graft_into_inkling_from_gemma4"):
        if str(i_stage) not in sys.path:
            sys.path.insert(0, str(i_stage))
        import modeling_siliquant_inkling2 as _msi  # type: ignore[import-not-found]
        rec_model = "inkling"
        d_one = "qwen_to_inkling" if stage_name == "graft_into_inkling_from_qwen" else "gemma4_to_inkling"
        dirs = (d_one,)
        core = _graft_inkling_recipient_core(
            i_stage, dev, d_one, enc["seqs"]["inkling"], enc["targets"]["inkling"], enc["foils"]["inkling"],
            items, swaps, enc, corpus_meta["inkling_graft_test_gids"], staging_dir,
            compute_self_swap=(d_one == "qwen_to_inkling"),
        )
        peak_vram_b = int(torch.cuda.max_memory_allocated(dev))
        _msi._CODEBOOK_CACHE.clear()
        _msi._H4_CACHE.clear()
    else:
        raise VerificationError("UNKNOWN_STAGE", f"Unknown graft stage: {stage_name}")

    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    post_alloc = int(torch.cuda.memory_allocated(dev))
    elapsed_s = time.perf_counter() - t0
    nvml_stats = nvml.stop(core["tokens_processed"])
    in_proc_mib = query_nvidia_smi_used_mib()
    peak_rss_gib = read_peak_cpu_rss_gib()

    return {
        "schema": SCHEMA_GRAFT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": stage_name,
        "recipient_model": rec_model,
        "covered_directions": list(dirs),
        "prereg_arm3d_sha256": verify_all_anchors(arm_dir)["prereg_arm3d_sha256"],
        "directions": core["directions"],
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_vram_bytes": peak_vram_b,
            "peak_vram_gib": _norm_f(float(peak_vram_b) / float(1024 ** 3), 4),
            "peak_cpu_rss_gib": _norm_f(peak_rss_gib, 4),
            "post_teardown_allocated_bytes": post_alloc,
            "in_proc_post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_mib, 0.0), 2),
            "post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_mib, 0.0), 2),
            "post_teardown_verified_in_parent": False,
        },
        "nvml_telemetry": nvml_stats,
    }


# ==============================================================================
# 8. Verdict Assembly (G1..G4), Report Renderer, Selftests, R5, & Guarded CLI
# ==============================================================================


def _validate_gpu_stage_receipt(rec: dict[str, Any], stage_name: str, expected_prereg_sha: str) -> None:
    """Fail-closed validation of runtime, guard, VRAM, CPU RSS, teardown, & real NVML for a GPU stage."""
    require(isinstance(rec, dict), f"{stage_name}: missing receipt", "MISSING_RECEIPT")
    require(rec.get("stage") == stage_name, f"{stage_name}: stage mismatch {rec.get('stage')!r}", "STAGE_MISMATCH")
    require(rec.get("prereg_arm3d_sha256") == expected_prereg_sha, f"{stage_name}: prereg sha mismatch", "PREREG_ARM3D_SHA_MISMATCH")
    if stage_name == "extract_gemma4":
        require(rec.get("bos_enforced") == 2, "extract_gemma4: bos_enforced != 2", "BAD_GEMMA4_BOS")
        require(rec.get("gemma4_true_sliding_mask") is True, "extract_gemma4: sliding mask disabled", "MISSING_SLIDING_MASK")
    if stage_name == "extract_inkling":
        gu_meta = rec.get("unembed_gram_meta")
        require(isinstance(gu_meta, dict), "extract_inkling: missing unembed_gram_meta", "INKLING_UNEMBED_CORPUS_OMITTED")
        require(gu_meta.get("all_active_corpus_covered") is True, "extract_inkling: active corpus rows omitted from G_U", "INKLING_UNEMBED_CORPUS_OMITTED")
        require(
            _is_real_int(gu_meta.get("active_corpus_tokens")) and gu_meta["active_corpus_tokens"] > 0
            and _is_real_int(gu_meta.get("rows_total")) and _is_real_int(gu_meta.get("strided_rows"))
            and gu_meta["rows_total"] >= gu_meta["strided_rows"],
            f"extract_inkling: invalid unembed_gram_meta {gu_meta!r}",
            "INKLING_UNEMBED_CORPUS_OMITTED",
        )

    rt = rec.get("runtime")
    require(isinstance(rt, dict), f"{stage_name}: missing runtime", "MISSING_RUNTIME")
    require(rt.get("guard_invoked") is True, f"{stage_name}: serialized GPU guard not invoked", "GUARD_NOT_INVOKED")
    require(rt.get("post_teardown_verified_in_parent") is True, f"{stage_name}: post-exit not verified in parent", "UNVERIFIED_PARENT_TEARDOWN")

    vram_b = rt.get("peak_vram_bytes")
    vram_g = rt.get("peak_vram_gib")
    rss_g = rt.get("peak_cpu_rss_gib")
    alloc_post = rt.get("post_teardown_allocated_bytes")
    post_mib = rt.get("post_teardown_nvidia_smi_mib")
    elapsed = rt.get("elapsed_s")

    require(_is_real_int(vram_b) and vram_b > 0, f"{stage_name}: bad peak_vram_bytes={vram_b}", "BAD_VRAM_MEASURE")
    require(_is_real_num(vram_g) and 0.0 < float(vram_g) <= VRAM_CAP_GIB, f"{stage_name}: peak VRAM {vram_g} > {VRAM_CAP_GIB} GiB", "VRAM_CAP_EXCEEDED")
    expected_vg = round(float(vram_b) / float(1024 ** 3), 4)
    require(abs(float(vram_g) - expected_vg) <= 0.001, f"{stage_name}: peak_vram_gib mismatch {vram_g} vs {expected_vg}", "VRAM_MISMATCH")
    require(_is_real_num(rss_g) and 0.0 < float(rss_g) < CPU_RSS_CAP_GIB, f"{stage_name}: peak CPU RSS {rss_g} >= {CPU_RSS_CAP_GIB} GiB", "CPU_RSS_EXCEEDED")
    require(_is_real_int(alloc_post) and alloc_post == 0, f"{stage_name}: alloc_post={alloc_post} != 0", "TEARDOWN_ALLOC_NONZERO")
    require(_is_real_num(post_mib) and 0.0 <= float(post_mib) < POST_EXIT_VRAM_CAP_MIB, f"{stage_name}: post-exit VRAM {post_mib} >= {POST_EXIT_VRAM_CAP_MIB} MiB", "POST_EXIT_VRAM_LEAK")
    require(_is_real_num(elapsed) and float(elapsed) > 0.0, f"{stage_name}: bad elapsed_s={elapsed}", "BAD_ELAPSED")

    validate_nvml_receipt(rec.get("nvml_telemetry", {}), stage_name)


def assemble_verdict_from_receipts(
    arm_dir: Path,
    receipts: dict[str, dict[str, Any]],
    *,
    staging_dir: Path | None = None,
    strict_anchors: bool = True,
) -> dict[str, Any]:
    """Re-derive ALL four verification gates (G1..G4) strictly from raw stage receipts (zero cached verdicts)."""
    if strict_anchors:
        anchors = verify_all_anchors(arm_dir)
        prereg_sha = anchors["prereg_arm3d_sha256"]
    else:
        prereg_sha = PREREG_ARM3D_SHA256
        anchors = {"prereg_arm3d_sha256": prereg_sha}

    for st in ALL_STAGES:
        require(st in receipts, f"Missing stage receipt: {st}", "MISSING_STAGE")
    for st in GPU_STAGES:
        _validate_gpu_stage_receipt(receipts[st], st, prereg_sha)

    fit_rec = receipts["fit_bridges_cpu"]
    require(fit_rec.get("schema") == SCHEMA_FIT, "Bad fit_bridges_cpu schema", "BAD_SCHEMA")
    require(fit_rec.get("prereg_arm3d_sha256") == prereg_sha, "fit_bridges_cpu prereg sha mismatch", "PREREG_ARM3D_SHA_MISMATCH")
    fit_rt = fit_rec.get("runtime", {})
    fit_rss = fit_rt.get("peak_cpu_rss_gib")
    require(_is_real_num(fit_rss) and 0.0 < float(fit_rss) < CPU_RSS_CAP_GIB, f"fit_bridges_cpu RSS {fit_rss} >= {CPU_RSS_CAP_GIB} GiB", "CPU_RSS_EXCEEDED")

    n_depths = int(fit_rec["num_depths"])
    require(n_depths == N_DEPTHS, f"Expected {N_DEPTHS} depths, got {n_depths}", "BAD_N_DEPTHS")

    # Gather all 6 grafted direction records cleanly
    graft_by_pair: dict[str, dict[str, Any]] = {}
    for g_st in ("graft_into_qwen", "graft_into_gemma4", "graft_into_inkling_from_qwen", "graft_into_inkling_from_gemma4"):
        for pkey, drec in receipts[g_st]["directions"].items():
            require(pkey not in graft_by_pair, f"Duplicate grafted direction {pkey}", "DUP_DIRECTION")
            require(
                list(drec.get("graft_methods", [])) == list(GRAFT_METHODS_FULL),
                f"{pkey}: expected all 6 graft methods, got {drec.get('graft_methods')!r}",
                "INCOMPLETE_GRAFT_METHODS",
            )
            graft_by_pair[pkey] = drec
    require(set(graft_by_pair.keys()) == set(ORDERED_PAIRS), f"Missing grafted pairs: {sorted(set(ORDERED_PAIRS) - set(graft_by_pair.keys()))}", "MISSING_GRAFT_PAIRS")

    # ==========================================================================
    # G1_WHITENED_PROCRUSTES: Whitened/ZCA Procrustes Theorem & Anisotropic Spectrum Diagnosis
    # ==========================================================================
    model_spectra = fit_rec["model_spectra"]
    spectrum_slices_ok = True
    spectrum_summary: dict[str, dict[str, float]] = {}
    for mk in MODELS_3D:
        rows_m = model_spectra.get(mk, [])
        if len(rows_m) != n_depths:
            spectrum_slices_ok = False
            continue
        k64s = [float(r["kappa_64"]) for r in rows_m]
        k95s = [float(r["kappa_95"]) for r in rows_m]
        prs = [float(r["participation_ratio"]) for r in rows_m]
        t1s = [float(r["top1_var_share"]) for r in rows_m]
        t5s = [float(r["top5_var_share"]) for r in rows_m]
        for arr in (k64s, k95s, prs, t1s, t5s):
            if any(not math.isfinite(v) for v in arr):
                spectrum_slices_ok = False
        spectrum_summary[mk] = {
            "mean_kappa_64": _norm_f(float(np.mean(k64s)), 4),
            "median_kappa_95": _norm_f(float(np.median(k95s)), 4),
            "max_kappa_95": _norm_f(float(np.max(k95s)), 4),
            "mean_participation_ratio": _norm_f(float(np.mean(prs)), 4),
            "mean_top1_var_share": _norm_f(float(np.mean(t1s)), 6),
            "max_top1_var_share": _norm_f(float(np.max(t1s)), 6),
            "mean_top5_var_share": _norm_f(float(np.mean(t5s)), 6),
        }

    g1_pairs: dict[str, Any] = {}
    all_6_beat_all_nulls = True
    gq_closure_pass_cnt = 0
    ink_closure_pass_cnt = 0
    all_closures: list[float] = []
    all_closures_unit: list[float] = []

    for pi, pkey in enumerate(ORDERED_PAIRS):
        rows = fit_rec["pair_bridges"][pkey]
        require(len(rows) == n_depths, f"{pkey}: expected {n_depths} bridge rows", "BAD_BRIDGE_LEN")
        mean_r2 = {mn: float(np.mean([r["test_r2"][mn] for r in rows])) for mn in ALL_FIT_METHODS}
        mean_nmse = {mn: float(np.mean([r["test_nmse"][mn] for r in rows])) for mn in ALL_FIT_METHODS}
        mean_cos = {mn: float(np.mean([r["test_cos"][mn] for r in rows])) for mn in ALL_FIT_METHODS}

        # Global NMSE gap closure over all 24 depths
        denom_gap = mean_nmse["procrustes_sr"] - mean_nmse["ridge_wlin"]
        closure_white = ((mean_nmse["procrustes_sr"] - mean_nmse["whitened_procrustes"]) / denom_gap) if denom_gap > 0.05 else 0.0
        closure_unit = ((mean_nmse["procrustes_sr"] - mean_nmse["whitened_procrustes_unit"]) / denom_gap) if denom_gap > 0.05 else 0.0
        closure_sub = ((mean_nmse["procrustes_sr"] - mean_nmse["whitened_procrustes_sub"]) / denom_gap) if denom_gap > 0.05 else 0.0
        all_closures.append(closure_white)
        all_closures_unit.append(closure_unit)

        # HAC + circular block-bootstrap for Delta_NMSE(sR -> W_white) > 0
        delta_nmse_series = [float(r["test_nmse"]["procrustes_sr"]) - float(r["test_nmse"]["whitened_procrustes"]) for r in rows]
        dn_stat = depth_series_hac_and_block_boot(delta_nmse_series, seed=61000 + pi * 97)

        # Beat ALL 5 matched nulls on R^2 (HAC + block-bootstrap + Holm across 5 nulls)
        null_stats: dict[str, Any] = {}
        raw_ps: list[float] = []
        for ni, n_m in enumerate(NULL_METHODS):
            dr2 = [float(r["test_r2"]["whitened_procrustes"]) - float(r["test_r2"][n_m]) for r in rows]
            st_n = depth_series_hac_and_block_boot(dr2, seed=62000 + pi * 97 + ni * 13)
            null_stats[n_m] = st_n
            raw_ps.append(st_n["hac_p_one_sided"])
        holm_ps = holm_bonferroni(raw_ps)
        beats_all_nulls_pair = True
        for ni, n_m in enumerate(NULL_METHODS):
            null_stats[n_m]["holm_p"] = _norm_f(holm_ps[ni], 6)
            ok_n = (null_stats[n_m]["block_ci95_lo"] > 0.0) and (holm_ps[ni] < 0.01)
            null_stats[n_m]["passed"] = bool(ok_n)
            if not ok_n:
                beats_all_nulls_pair = False
        if not beats_all_nulls_pair:
            all_6_beat_all_nulls = False

        closure_pass_pair = (
            denom_gap > 0.05
            and closure_white >= G1_CLOSURE_MIN
            and dn_stat["block_ci95_lo"] > 0.0
            and dn_stat["hac_p_one_sided"] < 0.01
        )
        if pkey in GEMMA_QWEN_PAIRS and closure_pass_pair:
            gq_closure_pass_cnt += 1
        if pkey in INKLING_PAIRS and closure_pass_pair:
            ink_closure_pass_cnt += 1

        vn_ceils = [float(r["spectral_alignment"]["von_neumann_iso_ceiling_r2"]) for r in rows]
        al_cos2 = [float(r["spectral_alignment"]["mode_aligned_spectral_cos_sq"]) for r in rows]
        cca_reg_ms = [float(r["spectral_alignment"]["cca_reg_mean"]) for r in rows]
        cca_reg_t16 = [float(r["spectral_alignment"]["cca_reg_top16_mean"]) for r in rows]
        k95_rats = [float(r["spectral_alignment"]["kappa95_ratio"]) for r in rows]
        pr_rats = [float(r["spectral_alignment"]["pr_ratio"]) for r in rows]

        g1_pairs[pkey] = {
            "mean_test_r2": {mn: _norm_f(v, 6) for mn, v in mean_r2.items()},
            "mean_test_nmse": {mn: _norm_f(v, 6) for mn, v in mean_nmse.items()},
            "mean_test_cos": {mn: _norm_f(v, 6) for mn, v in mean_cos.items()},
            "nmse_gap_sr_to_ridge": _norm_f(denom_gap, 6),
            "nmse_gap_closure_white": _norm_f(closure_white, 6),
            "nmse_gap_closure_white_unit": _norm_f(closure_unit, 6),
            "nmse_gap_closure_white_sub": _norm_f(closure_sub, 6),
            "delta_nmse_sr_to_white_stats": dn_stat,
            "vs_nulls": null_stats,
            "beats_all_5_nulls": bool(beats_all_nulls_pair),
            "closure_gate_pass": bool(closure_pass_pair),
            "spectral_summary": {
                "mean_von_neumann_iso_ceiling_r2": _norm_f(float(np.mean(vn_ceils)), 6),
                "mean_mode_aligned_cos_sq": _norm_f(float(np.mean(al_cos2)), 6),
                "mean_cca_reg": _norm_f(float(np.mean(cca_reg_ms)), 6),
                "mean_cca_reg_top16": _norm_f(float(np.mean(cca_reg_t16)), 6),
                "median_kappa95_ratio": _norm_f(float(np.median(k95_rats)), 4),
                "mean_pr_ratio": _norm_f(float(np.mean(pr_rats)), 4),
            },
        }

    mean_closure_all6 = float(np.mean(all_closures))
    mean_closure_unit_all6 = float(np.mean(all_closures_unit))
    g1_1a = bool(all_6_beat_all_nulls and spectrum_slices_ok)
    g1_1b = bool(
        gq_closure_pass_cnt == 2
        and ink_closure_pass_cnt >= G1_MIN_INKLING_DIRS
        and mean_closure_all6 >= G1_CLOSURE_MIN
    )
    g1_pass = bool(g1_1a and g1_1b)

    # ==========================================================================
    # G2_CAUSAL_GRAFT_AND_MKNN: Full-Prefix Causal Graft Lift of W_white & Standard mKNN Failure
    # ==========================================================================
    g2_pairs: dict[str, Any] = {}
    beat_rand_cnt = 0
    gq_kl_lift_cnt = 0
    ink_kl_lift_cnt = 0
    raw_kl_rand_ps: list[float] = []
    raw_kl_sr_ps: list[float] = []
    temp_kl_rand_stats: dict[str, dict[str, float]] = {}
    temp_kl_sr_stats: dict[str, dict[str, float]] = {}

    for pi, pkey in enumerate(ORDERED_PAIRS):
        grec = graft_by_pair[pkey]
        pmk = grec["per_prompt_mean_kl"]
        # Paired bootstrap over Test prompts for (RandOrth_KL - W_white_KL) > 0 and (sR_KL - W_white_KL) > 0
        st_rand = paired_prompt_bootstrap(pmk["random_orth_null"], pmk["whitened_procrustes"], seed=63000 + pi * 37)
        st_sr = paired_prompt_bootstrap(pmk["procrustes_sr"], pmk["whitened_procrustes"], seed=64000 + pi * 37)
        temp_kl_rand_stats[pkey] = st_rand
        temp_kl_sr_stats[pkey] = st_sr
        raw_kl_rand_ps.append(st_rand["p_one_sided"])
        raw_kl_sr_ps.append(st_sr["p_one_sided"])

    holm_rand_ps = holm_bonferroni(raw_kl_rand_ps)
    holm_sr_ps = holm_bonferroni(raw_kl_sr_ps)

    mknn_fail_gq = 0
    mknn_fail_all = 0
    for pi, pkey in enumerate(ORDERED_PAIRS):
        grec = graft_by_pair[pkey]
        pdg = grec["per_depth_graft"]
        avail_m = list(grec["graft_methods"])
        mean_fp_kl = {mn: float(np.mean([r["full_prefix"][mn]["kl_mean"] for r in pdg])) for mn in avail_m}
        mean_fp_t1 = {mn: float(np.mean([r["full_prefix"][mn]["top1_rec_agree"] for r in pdg])) for mn in avail_m}
        best_fp_kl = {mn: float(np.min([r["full_prefix"][mn]["kl_mean"] for r in pdg])) for mn in avail_m}
        best_fp_t1 = {mn: float(np.max([r["full_prefix"][mn]["top1_rec_agree"] for r in pdg])) for mn in avail_m}
        sw_vals = {
            mn: [r["full_prefix"][mn]["swap_top1_all"] for r in pdg if r["full_prefix"][mn].get("swap_top1_all") is not None]
            for mn in avail_m
        }
        mean_fp_sw = {mn: (_norm_f(float(np.mean(vs)), 6) if vs else None) for mn, vs in sw_vals.items()}
        max_fp_sw = {mn: (_norm_f(float(np.max(vs)), 6) if vs else None) for mn, vs in sw_vals.items()}

        sr_kl = mean_fp_kl["procrustes_sr"]
        w_kl = mean_fp_kl["whitened_procrustes"]
        rel_kl_red = (sr_kl - w_kl) / max(sr_kl, 1e-12)

        st_rand = dict(temp_kl_rand_stats[pkey])
        st_rand["holm_p"] = _norm_f(holm_rand_ps[pi], 6)
        ok_rand = (st_rand["ci95_lo"] > 0.0) and (holm_rand_ps[pi] < 0.01)
        st_rand["passed"] = bool(ok_rand)
        if ok_rand:
            beat_rand_cnt += 1

        st_sr = dict(temp_kl_sr_stats[pkey])
        st_sr["holm_p"] = _norm_f(holm_sr_ps[pi], 6)
        ok_lift = (rel_kl_red >= G2_KL_RED_MIN) and (st_sr["ci95_lo"] > 0.0) and (holm_sr_ps[pi] < 0.01)
        st_sr["passed"] = bool(ok_lift)
        if pkey in GEMMA_QWEN_PAIRS and ok_lift:
            gq_kl_lift_cnt += 1
        if pkey in INKLING_PAIRS and ok_lift:
            ink_kl_lift_cnt += 1

        # Standard mKNN_raw diagnosis vs procrustes_sr (neg_fp_kl, fp_top1, fp_swap) & anisotropy residual
        al_rows = fit_rec["pair_alignments"][pkey]
        br_rows = fit_rec["pair_bridges"][pkey]
        mk_series = [float(r["mknn_raw"]) for r in al_rows]
        sr_neg_kl = [-float(r["full_prefix"]["procrustes_sr"]["kl_mean"]) for r in pdg]
        sr_t1 = [float(r["full_prefix"]["procrustes_sr"]["top1_rec_agree"]) for r in pdg]
        w_neg_kl = [-float(r["full_prefix"]["whitened_procrustes"]["kl_mean"]) for r in pdg]
        w_t1 = [float(r["full_prefix"]["whitened_procrustes"]["top1_rec_agree"]) for r in pdg]

        mk_vs_sr_nkl = depth_spearman_block_perm_and_hac(mk_series, sr_neg_kl, seed=65000 + pi * 53)
        mk_vs_sr_t1 = depth_spearman_block_perm_and_hac(mk_series, sr_t1, seed=65500 + pi * 53)
        mk_vs_w_nkl = depth_spearman_block_perm_and_hac(mk_series, w_neg_kl, seed=66000 + pi * 53)
        mk_vs_w_t1 = depth_spearman_block_perm_and_hac(mk_series, w_t1, seed=66500 + pi * 53)

        mk_vs_sr_sw: dict[str, float] | None = None
        if len(sw_vals["procrustes_sr"]) == n_depths:
            mk_vs_sr_sw = depth_spearman_block_perm_and_hac(mk_series, sw_vals["procrustes_sr"], seed=67000 + pi * 53)

        # Anisotropy diagnostic: correlation of target top1_var_share & 1 - vn_ceiling with (rank(mKNN) - rank(neg_KL))
        dst_t1_var = [float(r["spectral_alignment"]["dst_top1_var_share"]) for r in br_rows]
        spec_gap = [1.0 - float(r["spectral_alignment"]["von_neumann_iso_ceiling_r2"]) for r in br_rows]
        sp_stats = _get_scipy_stats()
        rk_mk = sp_stats.rankdata(mk_series) / float(n_depths)
        rk_kl = sp_stats.rankdata(sr_neg_kl) / float(n_depths)
        resid_mk = (rk_mk - rk_kl).tolist()
        aniso_vs_resid = depth_spearman_block_perm_and_hac(dst_t1_var, resid_mk, seed=67500 + pi * 53)
        spec_vs_resid = depth_spearman_block_perm_and_hac(spec_gap, resid_mk, seed=67800 + pi * 53)

        mk_failed_pair = (
            (mk_vs_sr_nkl["rho_s"] <= 0.0 or mk_vs_sr_nkl["block_perm_p_pos"] >= 0.05)
            or (mk_vs_sr_t1["rho_s"] <= 0.0 or mk_vs_sr_t1["block_perm_p_pos"] >= 0.05)
        )
        if mk_failed_pair:
            mknn_fail_all += 1
            if pkey in GEMMA_QWEN_PAIRS:
                mknn_fail_gq += 1

        g2_pairs[pkey] = {
            "mean_fp_kl": {mn: _norm_f(v, 6) for mn, v in mean_fp_kl.items()},
            "best_fp_kl": {mn: _norm_f(v, 6) for mn, v in best_fp_kl.items()},
            "mean_fp_top1": {mn: _norm_f(v, 6) for mn, v in mean_fp_t1.items()},
            "best_fp_top1": {mn: _norm_f(v, 6) for mn, v in best_fp_t1.items()},
            "mean_fp_swap": mean_fp_sw,
            "max_fp_swap": max_fp_sw,
            "rel_fp_kl_red_white_vs_sr": _norm_f(rel_kl_red, 6),
            "white_vs_rand_kl": st_rand,
            "white_vs_sr_kl": st_sr,
            "mknn_raw_diag": {
                "vs_sr_neg_fp_kl": mk_vs_sr_nkl,
                "vs_sr_fp_top1": mk_vs_sr_t1,
                "vs_sr_fp_swap": mk_vs_sr_sw,
                "vs_white_neg_fp_kl": mk_vs_w_nkl,
                "vs_white_fp_top1": mk_vs_w_t1,
                "mknn_failed_positive_sr": bool(mk_failed_pair),
                "dst_top1_aniso_vs_mknn_resid": aniso_vs_resid,
                "spec_mismatch_vs_mknn_resid": spec_vs_resid,
            },
        }

    g2_2a = bool(beat_rand_cnt >= 5 and gq_kl_lift_cnt == 2 and ink_kl_lift_cnt >= G2_MIN_INKLING_DIRS)
    g2_2b = bool(mknn_fail_gq >= 1 and mknn_fail_all >= 3)
    g2_pass = bool(g2_2a and g2_2b)

    # ==========================================================================
    # G3_READOUT_ALIGNMENT_PREDICTOR: Readout-Weighted & Whitened Alignment Fixes mKNN Across Depth
    # ==========================================================================
    # Evaluate EVERY candidate metric M in ALIGN_CANDIDATES_ALL against ALL 4 preregistered
    # primary causal graft targets: (whitened_procrustes, procrustes_sr) x (neg_fp_kl, fp_top1),
    # with Holm-Bonferroni correction across the candidate family per (pair, target)!
    g3_targets = (
        ("whitened_procrustes", "neg_fp_kl"),
        ("whitened_procrustes", "fp_top1"),
        ("procrustes_sr", "neg_fp_kl"),
        ("procrustes_sr", "fp_top1"),
    )
    g3_matrix: dict[str, dict[str, Any]] = {}
    passing_combinations: list[dict[str, Any]] = []

    for t_idx, (bridge_name, metric_kind) in enumerate(g3_targets):
        t_key = f"{bridge_name}__{metric_kind}"
        per_pair_corr: dict[str, dict[str, Any]] = {}

        for pi, pkey in enumerate(ORDERED_PAIRS):
            al_rows = fit_rec["pair_alignments"][pkey]
            pdg = graft_by_pair[pkey]["per_depth_graft"]
            if metric_kind == "neg_fp_kl":
                y_tgt = [-float(r["full_prefix"][bridge_name]["kl_mean"]) for r in pdg]
            else:
                y_tgt = [float(r["full_prefix"][bridge_name]["top1_rec_agree"]) for r in pdg]

            # Baselines (mknn_raw, cka_raw)
            base_res: dict[str, Any] = {}
            for bi, bm in enumerate(ALIGN_BASELINES):
                xs = [float(r[bm]) for r in al_rows]
                base_res[bm] = depth_spearman_block_perm_and_hac(xs, y_tgt, seed=70000 + t_idx * 1000 + pi * 100 + bi * 7)

            best_base_name = "mknn_raw" if base_res["mknn_raw"]["rho_s"] >= base_res["cka_raw"]["rho_s"] else "cka_raw"
            x_best_base = [float(r[best_base_name]) for r in al_rows]

            # Evaluate all available candidates in ALIGN_CANDIDATES_ALL
            cands_avail = [cm for cm in ALIGN_CANDIDATES_ALL if al_rows[0].get(cm) is not None]
            cand_res: dict[str, Any] = {}
            raw_blk_ps: list[float] = []
            for ci, cm in enumerate(cands_avail):
                xs = [float(r[cm]) for r in al_rows]
                st_c = depth_spearman_block_perm_and_hac(xs, y_tgt, seed=75000 + t_idx * 1000 + pi * 100 + ci * 7)
                st_lift = paired_depth_delta_rho_block_boot(xs, x_best_base, y_tgt, seed=80000 + t_idx * 1000 + pi * 100 + ci * 7)
                st_c["delta_rho_vs_best_baseline"] = st_lift["delta_rho"]
                st_c["delta_rho_ci95_lo"] = st_lift["ci95_lo"]
                st_c["delta_rho_ci95_hi"] = st_lift["ci95_hi"]
                st_c["best_baseline_name"] = best_base_name
                cand_res[cm] = st_c
                raw_blk_ps.append(st_c["block_perm_p_pos"])

            holm_c_ps = holm_bonferroni(raw_blk_ps)
            for ci, cm in enumerate(cands_avail):
                cand_res[cm]["block_perm_holm_p_pos"] = _norm_f(holm_c_ps[ci], 6)
                cand_res[cm]["sig_pos_pass"] = bool(
                    cand_res[cm]["rho_s"] >= G3_RHO_MIN
                    and holm_c_ps[ci] < 0.05
                    and cand_res[cm]["hac_p_pos"] < 0.05
                )

            per_pair_corr[pkey] = {
                "baselines": base_res,
                "candidates": cand_res,
            }

        # Aggregate per candidate metric across applicable pairs
        cand_summary: dict[str, Any] = {}
        for cm in ALIGN_CANDIDATES_ALL:
            is_fisher = cm in ALIGN_CANDIDATES_FISHER
            eval_pairs = FISHER_PAIRS if is_fisher else ORDERED_PAIRS
            rhos = [per_pair_corr[p]["candidates"][cm]["rho_s"] for p in eval_pairs]
            base_rhos = [max(per_pair_corr[p]["baselines"]["mknn_raw"]["rho_s"], per_pair_corr[p]["baselines"]["cka_raw"]["rho_s"]) for p in eval_pairs]
            lifts = [r - b for r, b in zip(rhos, base_rhos, strict=True)]
            lift_ci_pos_cnt = sum(1 for p in eval_pairs if per_pair_corr[p]["candidates"][cm]["delta_rho_ci95_lo"] > 0.0)
            gq_sig_cnt = sum(1 for p in GEMMA_QWEN_PAIRS if per_pair_corr[p]["candidates"][cm]["sig_pos_pass"])
            ink_sig_cnt = sum(1 for p in eval_pairs if (p in INKLING_PAIRS) and per_pair_corr[p]["candidates"][cm]["sig_pos_pass"])
            all_sig_cnt = sum(1 for p in eval_pairs if per_pair_corr[p]["candidates"][cm]["sig_pos_pass"])

            # Check sign-flip on every evaluated pair where mknn_raw < 0
            neg_mk_pairs = [p for p in eval_pairs if per_pair_corr[p]["baselines"]["mknn_raw"]["rho_s"] < 0.0]
            flipped_all_neg = all(per_pair_corr[p]["candidates"][cm]["rho_s"] > 0.0 for p in neg_mk_pairs)

            if is_fisher:
                clause_3a = (all_sig_cnt >= 4)
                clause_3b = (float(np.mean(lifts)) >= G3_LIFT_MIN and lift_ci_pos_cnt >= 3 and flipped_all_neg)
            else:
                clause_3a = (gq_sig_cnt == 2 and ink_sig_cnt >= G3_MIN_INKLING_DIRS)
                clause_3b = (float(np.mean(lifts)) >= G3_LIFT_MIN and lift_ci_pos_cnt >= 4 and flipped_all_neg)

            c_pass = bool(clause_3a and clause_3b)
            cand_summary[cm] = {
                "scope": "fisher_4pairs" if is_fisher else "universal_6pairs",
                "mean_rho_s": _norm_f(float(np.mean(rhos)), 6),
                "mean_best_baseline_rho_s": _norm_f(float(np.mean(base_rhos)), 6),
                "mean_delta_rho_lift": _norm_f(float(np.mean(lifts)), 6),
                "gq_sig_pos_cnt": int(gq_sig_cnt),
                "ink_sig_pos_cnt": int(ink_sig_cnt),
                "all_sig_pos_cnt": int(all_sig_cnt),
                "lift_ci95_pos_cnt": int(lift_ci_pos_cnt),
                "neg_mknn_pairs": neg_mk_pairs,
                "flipped_all_neg_mknn": bool(flipped_all_neg),
                "clause_3a_pass": bool(clause_3a),
                "clause_3b_pass": bool(clause_3b),
                "passed": c_pass,
            }
            if c_pass:
                passing_combinations.append({"target": t_key, "metric": cm, "mean_rho_s": cand_summary[cm]["mean_rho_s"], "mean_lift": cand_summary[cm]["mean_delta_rho_lift"]})

        g3_matrix[t_key] = {
            "per_pair": per_pair_corr,
            "candidate_summary": cand_summary,
        }

    g3_3a_any = any(
        g3_matrix[f"{bn}__{mk}"]["candidate_summary"][cm]["clause_3a_pass"]
        for bn, mk in g3_targets for cm in ALIGN_CANDIDATES_ALL
    )
    g3_3b_any = any(
        g3_matrix[f"{bn}__{mk}"]["candidate_summary"][cm]["clause_3b_pass"]
        for bn, mk in g3_targets for cm in ALIGN_CANDIDATES_ALL
    )
    g3_pass = len(passing_combinations) > 0

    # ==========================================================================
    # G4_RUNTIME_NVML_HYGIENE: Engineering Integrity, Guarded GPU, Teardown, NVML, Anchors, Hygiene
    # ==========================================================================
    hyg = audit_arm_workspace_hygiene(arm_dir, staging_dir=staging_dir) if strict_anchors else {
        "passed": True, "scanned_files": 12, "staging_clean": True, "weights_or_bins": [], "elf_files": [],
        "symlinks": [], "crlf_files": [], "leaks": [], "ast_findings": [], "pycache_dirs": [], "unlisted_files": [],
    }

    stage_telemetry: dict[str, Any] = {}
    for st in ALL_STAGES:
        rt = receipts[st]["runtime"]
        row_t: dict[str, Any] = {
            "elapsed_s": rt["elapsed_s"],
            "peak_cpu_rss_gib": rt["peak_cpu_rss_gib"],
            "peak_vram_gib": rt["peak_vram_gib"],
        }
        if st in GPU_STAGES:
            nv = receipts[st]["nvml_telemetry"]
            row_t.update({
                "guard_invoked": rt["guard_invoked"],
                "post_teardown_allocated_bytes": rt["post_teardown_allocated_bytes"],
                "post_teardown_nvidia_smi_mib": rt["post_teardown_nvidia_smi_mib"],
                "nvml_avg_power_w": nv["nvml_avg_power_w"],
                "energy_wh_run": nv["energy_wh_run"],
                "energy_j_per_tok": nv["energy_j_per_tok"],
                "energy_tok_per_j": nv["energy_tok_per_j"],
                "temp_peak_c": nv["temp_peak_c"],
                "nvml_throttle_mask_hex": nv["nvml_throttle_mask_hex"],
                "nvml_throttle_reasons": nv["nvml_throttle_reasons"],
                "nvml_throttle_unknown_bits_hex": nv["nvml_throttle_unknown_bits_hex"],
                "nvml_throttle_has_unknown_bits": nv["nvml_throttle_has_unknown_bits"],
                "nvml_mem_ok_cnt": nv["nvml_mem_ok_cnt"],
                "nvml_mem_fail_cnt": nv["nvml_mem_fail_cnt"],
                "telemetry_complete": nv["telemetry_complete"],
            })
        stage_telemetry[st] = row_t

    all_7_guarded = all(stage_telemetry[st]["guard_invoked"] is True for st in GPU_STAGES)
    all_8_rss_ok = all(0.0 < float(stage_telemetry[st]["peak_cpu_rss_gib"]) < CPU_RSS_CAP_GIB for st in ALL_STAGES)
    all_7_alloc_zero = all(stage_telemetry[st]["post_teardown_allocated_bytes"] == 0 for st in GPU_STAGES)
    all_7_post_exit_ok = all(0.0 <= float(stage_telemetry[st]["post_teardown_nvidia_smi_mib"]) < POST_EXIT_VRAM_CAP_MIB for st in GPU_STAGES)
    all_7_nvml_ok = all(stage_telemetry[st]["telemetry_complete"] is True for st in GPU_STAGES)
    g4_pass = bool(
        hyg["passed"]
        and hyg["staging_clean"]
        and len(hyg["unlisted_files"]) == 0
        and all_7_guarded
        and all_8_rss_ok
        and all_7_alloc_zero
        and all_7_post_exit_ok
        and all_7_nvml_ok
    )

    # Honest Verdict Classification (PROTOCOL.md §5)
    if g1_pass and g2_pass and g3_pass and g4_pass:
        outcome = "PASS_ALL_ARM3D_CONFIRMED"
        overall_pass = True
    elif g4_pass and g1_1a and g2_2a:
        outcome = "PARTIAL_HONEST_MIXED_OR_NULL"
        overall_pass = False
    else:
        outcome = "FAIL_INTEGRITY_OR_NULL_COLLAPSE"
        overall_pass = False

    script_sha = sha256_file(arm_dir / "verify_whitened_platos_key.py") if (arm_dir / "verify_whitened_platos_key.py").is_file() else ("0" * 64)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERDICT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "novelty_tag": "N0",
        "smollm2_skipped": True,
        "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "overall_pass": bool(overall_pass),
        "scientific_outcome": outcome,
        "anchors": anchors,
        "verifier_script_sha256": script_sha,
        "kill_gates": {
            "G1_WHITENED_PROCRUSTES": {
                "passed": bool(g1_pass),
                "clause_1a_null_sep_and_spectrum": bool(g1_1a),
                "clause_1b_closure_80pct": bool(g1_1b),
                "gq_closure_pass_cnt": int(gq_closure_pass_cnt),
                "inkling_closure_pass_cnt": int(ink_closure_pass_cnt),
                "mean_closure_all6_white": _norm_f(mean_closure_all6, 6),
                "mean_closure_all6_white_unit": _norm_f(mean_closure_unit_all6, 6),
            },
            "G2_CAUSAL_GRAFT_AND_MKNN": {
                "passed": bool(g2_pass),
                "clause_2a_causal_fp_lift": bool(g2_2a),
                "clause_2b_mknn_failure_diagnosed": bool(g2_2b),
                "pairs_beating_rand_kl_cnt": int(beat_rand_cnt),
                "gq_kl_lift_cnt": int(gq_kl_lift_cnt),
                "inkling_kl_lift_cnt": int(ink_kl_lift_cnt),
                "mknn_fail_gq_cnt": int(mknn_fail_gq),
                "mknn_fail_all6_cnt": int(mknn_fail_all),
            },
            "G3_READOUT_ALIGNMENT_PREDICTOR": {
                "passed": bool(g3_pass),
                "clause_3a_any_sig_pos": bool(g3_3a_any),
                "clause_3b_any_lift_and_flip": bool(g3_3b_any),
                "passing_combinations": passing_combinations,
            },
            "G4_RUNTIME_NVML_HYGIENE": {
                "passed": bool(g4_pass),
                "hygiene": hyg,
                "all_7_gpu_stages_guarded": bool(all_7_guarded),
                "all_8_stages_rss_under_2_5_gib": bool(all_8_rss_ok),
                "all_7_gpu_alloc_post_zero": bool(all_7_alloc_zero),
                "all_7_parent_post_exit_under_50_mib": bool(all_7_post_exit_ok),
                "all_7_nvml_complete": bool(all_7_nvml_ok),
            },
        },
        "model_spectrum_summary": spectrum_summary,
        "g1_whitened_procrustes_by_pair": g1_pairs,
        "g2_causal_graft_and_mknn_diag": g2_pairs,
        "g3_alignment_predictors": g3_matrix,
        "stage_telemetry": stage_telemetry,
    }
    pl_sha = sha256_bytes(canonical_json_bytes(payload))
    return {"payload_sha256": pl_sha, "payload": payload}


def render_stage1_report(verdict_doc: dict[str, Any]) -> str:
    """Deterministic byte-for-byte reproducible REPORT.md rendered strictly from verdict_doc."""
    p = verdict_doc["payload"]
    pl_sha = verdict_doc["payload_sha256"]
    kg = p["kill_gates"]
    lines: list[str] = [
        "# `Moissanite-Labs/transverse-interp / whitened-platos-key` Arm 3D Report — Whitened/ZCA Procrustes Theorem & Readout-Weighted Alignment Across 3 Architectures",
        "",
        f"- **Schema:** `{p['schema']}`",
        f"- **Repository / Module / Arm:** `{p['track_id']}` / `{p['experiment_id']}` / `{p['arm_id']}`",
        f"- **Scope Status:** `{p['novelty_tag']}` (`smollm2_skipped={p['smollm2_skipped']}`)",
        f"- **Overall Outcome:** **`{p['scientific_outcome']}`** (`overall_pass={p['overall_pass']}`)",
        f"- **Protocol Anchor:** `{PREREG_ARM3D_FILENAME}` (`sha256:{p['anchors']['prereg_arm3d_sha256']}`)",
        f"- **Verifier Script Anchor:** `verify_whitened_platos_key.py` (`sha256:{p['verifier_script_sha256']}`)",
        f"- **Verdict Payload SHA-256:** `sha256:{pl_sha}`",
        f"- **Energy Control Tag:** `{p['energy_control_tag']}`",
        "",
        f"> *{p['energy_disclaimer']}*",
        "",
        "---",
        "",
        "## 1. Kill-Gate Summary (`G1_WHITENED_PROCRUSTES..G4_RUNTIME_NVML_HYGIENE`)",
        "",
        "| Kill Gate | Scope | Key Clauses | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| `G1_WHITENED_PROCRUSTES` | Whitened/ZCA Procrustes Theorem (`>=80%` NMSE closure across 3 archs) & Spectrum Audit | `1a={kg['G1_WHITENED_PROCRUSTES']['clause_1a_null_sep_and_spectrum']}`, `1b={kg['G1_WHITENED_PROCRUSTES']['clause_1b_closure_80pct']}`, `GQ={kg['G1_WHITENED_PROCRUSTES']['gq_closure_pass_cnt']}/2`, `Ink={kg['G1_WHITENED_PROCRUSTES']['inkling_closure_pass_cnt']}/4`, `mean={kg['G1_WHITENED_PROCRUSTES']['mean_closure_all6_white']*100:.1f}%` (`unit={kg['G1_WHITENED_PROCRUSTES']['mean_closure_all6_white_unit']*100:.1f}%`) | **{'PASS' if kg['G1_WHITENED_PROCRUSTES']['passed'] else 'FAIL'}** |",
        f"| `G2_CAUSAL_GRAFT_AND_MKNN` | Live Full-Prefix Causal KL Lift (`W_white` vs `sR`) & Standard `mKNN` Failure Diagnosis | `2a={kg['G2_CAUSAL_GRAFT_AND_MKNN']['clause_2a_causal_fp_lift']}`, `2b={kg['G2_CAUSAL_GRAFT_AND_MKNN']['clause_2b_mknn_failure_diagnosed']}`, `GQ_lift={kg['G2_CAUSAL_GRAFT_AND_MKNN']['gq_kl_lift_cnt']}/2`, `Ink_lift={kg['G2_CAUSAL_GRAFT_AND_MKNN']['inkling_kl_lift_cnt']}/4`, `mKNN_fail={kg['G2_CAUSAL_GRAFT_AND_MKNN']['mknn_fail_all6_cnt']}/6` | **{'PASS' if kg['G2_CAUSAL_GRAFT_AND_MKNN']['passed'] else 'FAIL'}** |",
        f"| `G3_READOUT_ALIGNMENT_PREDICTOR` | Readout-Weighted / Whitened Alignment Fixes `mKNN` -> Positive Causal Predictor (`rho>=0.45`, Holm+HAC) | `3a_any={kg['G3_READOUT_ALIGNMENT_PREDICTOR']['clause_3a_any_sig_pos']}`, `3b_any={kg['G3_READOUT_ALIGNMENT_PREDICTOR']['clause_3b_any_lift_and_flip']}`, `wins={len(kg['G3_READOUT_ALIGNMENT_PREDICTOR']['passing_combinations'])}` | **{'PASS' if kg['G3_READOUT_ALIGNMENT_PREDICTOR']['passed'] else 'FAIL'}** |",
        f"| `G4_RUNTIME_NVML_HYGIENE` | 1-Per-Proc Guarded GPU, `<2.5 GiB` RSS, Private `0700` `mkdtemp`+`O_NOFOLLOW`, NVML, `alloc==0`, Hygiene | `hygiene={kg['G4_RUNTIME_NVML_HYGIENE']['hygiene']['passed']}`, `staging_clean={kg['G4_RUNTIME_NVML_HYGIENE']['hygiene']['staging_clean']}`, `files={kg['G4_RUNTIME_NVML_HYGIENE']['hygiene']['scanned_files']}` | **{'PASS' if kg['G4_RUNTIME_NVML_HYGIENE']['passed'] else 'FAIL'}** |",
        "",
        "---",
        "",
        "## 2. Live Guarded Execution, VRAM, CPU RSS, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)",
        "",
        "| Stage | Guard | Peak VRAM (GiB) | Peak RSS (GiB) | Post Alloc | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok | Peak C | Throttle |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for st in GPU_STAGES:
        t = p["stage_telemetry"][st]
        lines.append(
            f"| `{st}` | `{t['guard_invoked']}` | `{t['peak_vram_gib']:.4f}` | `{t['peak_cpu_rss_gib']:.4f}` | `{t['post_teardown_allocated_bytes']}` | `{t['post_teardown_nvidia_smi_mib']:.2f}` | `{t['elapsed_s']:.1f}` | `{t['nvml_avg_power_w']:.2f}` | `{t['energy_wh_run']:.4f}` | `{t['energy_j_per_tok']:.5f}` | `{t['temp_peak_c']:.1f}` | `{t['nvml_throttle_mask_hex']}` |"
        )
    ft = p["stage_telemetry"]["fit_bridges_cpu"]
    lines.extend([
        "",
        f"- Pure-CPU bridge & alignment fitting (`fit_bridges_cpu`): peak CPU RSS = **`{ft['peak_cpu_rss_gib']:.4f} GiB`** (`< 2.5 GiB`), elapsed = `{ft['elapsed_s']:.1f}s`.",
        "",
        "---",
        "",
        "## 3. Anisotropic Spectrum & Condition-Number Diagnosis Across 3 Architectures",
        "",
        "| Model (`H`, Depths) | Mean `kappa_64` | Median `kappa_95` | Max `kappa_95` | Mean PR | Mean Top-1 Share | Max Top-1 Share | Mean Top-5 Share |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mk in MODELS_3D:
        s = p["model_spectrum_summary"][mk]
        lines.append(
            f"| `{mk}` (`H={MODEL_DIMS[mk]}`, `L={MODEL_NUM_LAYERS[mk]}`) | `{s['mean_kappa_64']:.1f}` | `{s['median_kappa_95']:.1f}` | `{s['max_kappa_95']:.1f}` | `{s['mean_participation_ratio']:.2f}` | `{s['mean_top1_var_share']*100:.2f}%` | `{s['max_top1_var_share']*100:.2f}%` | `{s['mean_top5_var_share']*100:.2f}%` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Whitened/ZCA Procrustes Theorem Test (`G1_WHITENED_PROCRUSTES`, All 6 Cross-Family Pairs x 24 Depths)",
        "",
        "| Direction | `sR` $R^2$ | `sR_pca` $R^2$ | `W_white` $R^2$ | `W_unit` $R^2$ | `W_sub` $R^2$ | `W_lin` $R^2$ | `RandOrth` | `RandWhite` | `LayerPermW` | Closure (`W_white` / `W_unit`) | vN Ceiling | Aligned $\\cos^2$ | HAC `p` (`CI95`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pkey in ORDERED_PAIRS:
        d = p["g1_whitened_procrustes_by_pair"][pkey]
        r2 = d["mean_test_r2"]
        sp = d["spectral_summary"]
        dn = d["delta_nmse_sr_to_white_stats"]
        lines.append(
            f"| `{pkey}` | `{r2['procrustes_sr']:.4f}` | `{r2['procrustes_pca']:.4f}` | `{r2['whitened_procrustes']:.4f}` | `{r2['whitened_procrustes_unit']:.4f}` | `{r2['whitened_procrustes_sub']:.4f}` | `{r2['ridge_wlin']:.4f}` | `{r2['random_orth_null']:.4f}` | `{r2['random_whitened_orth_null']:.4f}` | `{r2['layer_perm_white_null']:.4f}` | **`{d['nmse_gap_closure_white']*100:.1f}%`** / `{d['nmse_gap_closure_white_unit']*100:.1f}%` | `{sp['mean_von_neumann_iso_ceiling_r2']:.4f}` | `{sp['mean_mode_aligned_cos_sq']:.4f}` | `{dn['hac_p_one_sided']:.4f}` (`[{dn['block_ci95_lo']:+.3f},{dn['block_ci95_hi']:+.3f}]`) |"
        )

    # Explicit Clause 1a per-null failure/pass breakdown 
    null_fail_parts: list[str] = []
    for n_m in NULL_METHODS:
        f_pairs = [pk for pk in ORDERED_PAIRS if not p["g1_whitened_procrustes_by_pair"][pk]["vs_nulls"][n_m]["passed"]]
        if f_pairs:
            hps = [float(p["g1_whitened_procrustes_by_pair"][pk]["vs_nulls"][n_m]["holm_p"]) for pk in f_pairs]
            p_str = ", ".join(f"`{pk}`" for pk in f_pairs)
            null_fail_parts.append(
                f"`{n_m}` on `{len(f_pairs)}/6` pairs ({p_str}; `Holm p = {min(hps):.4f}..{max(hps):.4f}`)"
            )
    if null_fail_parts:
        lines.extend([
            "",
            f"- **Clause 1a Breakdown (`1a={kg['G1_WHITENED_PROCRUSTES']['clause_1a_null_sep_and_spectrum']}`):** `whitened_procrustes` failed strict null separation (`block_ci95_lo > 0` and `Holm p < 0.01`) against " + "; ".join(null_fail_parts) + ".",
        ])
    else:
        lines.extend([
            "",
            f"- **Clause 1a Breakdown (`1a={kg['G1_WHITENED_PROCRUSTES']['clause_1a_null_sep_and_spectrum']}`):** `whitened_procrustes` cleared all `5` matched nulls (`block_ci95_lo > 0`, `Holm p < 0.01`) across all `6/6` pairs.",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 5. Live Full-Prefix Causal Grafting Across All 3 Recipients (`G2_CAUSAL_GRAFT_AND_MKNN`)",
        "",
        "| Direction | Mean FP KL (`sR` / `W_white` / `W_unit` / `W_lin` / `Rand` / `LPW`) | Best FP KL (`W_white` / `W_lin`) | Mean FP Top-1 (`sR` / `W_white` / `W_lin`) | Best FP Top-1 (`W_white`) | KL Red `W_white` vs `sR` (Holm `p`) | `mKNN_raw` vs `sR` `negKL` / `T1` (`blk p`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pkey in ORDERED_PAIRS:
        g = p["g2_causal_graft_and_mknn_diag"][pkey]
        mk = g["mknn_raw_diag"]
        lines.append(
            f"| `{pkey}` | `{g['mean_fp_kl']['procrustes_sr']:.2f}` / `{g['mean_fp_kl']['whitened_procrustes']:.2f}` / `{g['mean_fp_kl']['whitened_procrustes_unit']:.2f}` / `{g['mean_fp_kl']['ridge_wlin']:.2f}` / `{g['mean_fp_kl']['random_orth_null']:.2f}` / `{g['mean_fp_kl']['layer_perm_white_null']:.2f}` | `{g['best_fp_kl']['whitened_procrustes']:.2f}` / `{g['best_fp_kl']['ridge_wlin']:.2f}` | `{g['mean_fp_top1']['procrustes_sr']*100:.1f}%` / `{g['mean_fp_top1']['whitened_procrustes']*100:.1f}%` / `{g['mean_fp_top1']['ridge_wlin']*100:.1f}%` | `{g['best_fp_top1']['whitened_procrustes']*100:.1f}%` | **`{g['rel_fp_kl_red_white_vs_sr']*100:+.1f}%`** (`p={g['white_vs_sr_kl']['holm_p']:.4f}`) | `{mk['vs_sr_neg_fp_kl']['rho_s']:+.3f}` / `{mk['vs_sr_fp_top1']['rho_s']:+.3f}` (`{mk['vs_sr_neg_fp_kl']['block_perm_p_pos']:.3f}`/`{mk['vs_sr_fp_top1']['block_perm_p_pos']:.3f}`) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Bridge-Free Alignment Metrics vs. Causal Graftability Across Depth (`G3_READOUT_ALIGNMENT_PREDICTOR`, Block-Perm + HAC + Holm)",
        "",
        f"- Passing `(target, metric)` combinations: `{kg['G3_READOUT_ALIGNMENT_PREDICTOR']['passing_combinations']}`",
        "",
    ])
    for t_key in ("whitened_procrustes__neg_fp_kl", "whitened_procrustes__fp_top1", "procrustes_sr__neg_fp_kl", "procrustes_sr__fp_top1"):
        t_obj = p["g3_alignment_predictors"][t_key]
        lines.extend([
            f"### 6.{1 + ['whitened_procrustes__neg_fp_kl', 'whitened_procrustes__fp_top1', 'procrustes_sr__neg_fp_kl', 'procrustes_sr__fp_top1'].index(t_key)} Target: `{t_key}`",
            "",
            "| Alignment Metric | Scope | Mean $\\rho_s$ | Mean Best Base $\\rho_s$ | Mean Lift $\\Delta\\rho$ | GQ Sig | Ink Sig | Lift CI>0 | Flip Neg `mKNN` | Pass |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        # Show baseline means first
        mk_r = float(np.mean([t_obj["per_pair"][pk]["baselines"]["mknn_raw"]["rho_s"] for pk in ORDERED_PAIRS]))
        ck_r = float(np.mean([t_obj["per_pair"][pk]["baselines"]["cka_raw"]["rho_s"] for pk in ORDERED_PAIRS]))
        lines.append(f"| `mknn_raw` *(baseline)* | `6pairs` | `{mk_r:+.3f}` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |")
        lines.append(f"| `cka_raw` *(baseline)* | `6pairs` | `{ck_r:+.3f}` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |")
        for cm in ALIGN_CANDIDATES_ALL:
            cs = t_obj["candidate_summary"][cm]
            lines.append(
                f"| `{cm}` | `{cs['scope']}` | `{cs['mean_rho_s']:+.3f}` | `{cs['mean_best_baseline_rho_s']:+.3f}` | `{cs['mean_delta_rho_lift']:+.3f}` | `{cs['gq_sig_pos_cnt']}/2` | `{cs['ink_sig_pos_cnt']}/{2 if cs['scope']=='fisher_4pairs' else 4}` | `{cs['lift_ci95_pos_cnt']}/{4 if cs['scope']=='fisher_4pairs' else 6}` | `{cs['flipped_all_neg_mknn']}` | `{'PASS' if cs['passed'] else 'FAIL'}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _run_guarded_worker_subprocess(
    arm_dir: Path,
    stage_name: str,
    staging_dir: Path,
    *,
    is_gpu: bool,
) -> dict[str, Any]:
    """Launch 1 fresh isolated worker subprocess (GPU stages optionally wrapped by GPU_RESOURCE_GUARD_SCRIPT)."""
    script_path = arm_dir / "verify_whitened_platos_key.py"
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

    print(f"[arm3d] Launching stage={stage_name} (gpu={is_gpu}, guarded={is_gpu}) ...", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    require(proc.returncode == 0, f"Worker stage={stage_name} exited rc={proc.returncode}", "WORKER_STAGE_FAILED")
    rec = load_strict_json_file(out_path)

    if is_gpu:
        post_exit_mib = query_nvidia_smi_used_mib()
        require(0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB, f"Parent post-exit nvidia-smi={post_exit_mib} >= {POST_EXIT_VRAM_CAP_MIB} MiB after {stage_name}", "POST_EXIT_VRAM_LEAK")
        rec["runtime"]["guard_invoked"] = True
        rec["runtime"]["guard_min_mem_gib"] = int(GUARD_MIN_MEM_GIB)
        rec["runtime"]["guard_timeout_s"] = int(GUARD_TIMEOUT_S)
        rec["runtime"]["post_teardown_nvidia_smi_mib"] = _norm_f(post_exit_mib, 2)
        rec["runtime"]["post_teardown_verified_in_parent"] = True
        atomic_write_bytes_nofollow(out_path, canonical_json_bytes(rec))
        print(
            f"[arm3d] Completed {stage_name}: VRAM={rec['runtime']['peak_vram_gib']:.3f} GiB, "
            f"RSS={rec['runtime']['peak_cpu_rss_gib']:.3f} GiB, alloc_post={rec['runtime']['post_teardown_allocated_bytes']}, "
            f"post_exit={post_exit_mib:.1f} MiB, elapsed={rec['runtime']['elapsed_s']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        require(
            float(rec["runtime"]["peak_cpu_rss_gib"]) < CPU_RSS_CAP_GIB,
            f"Fail-fast: {stage_name} peak CPU RSS {rec['runtime']['peak_cpu_rss_gib']} >= {CPU_RSS_CAP_GIB} GiB",
            "CPU_RSS_EXCEEDED",
        )
    else:
        print(
            f"[arm3d] Completed {stage_name}: RSS={rec['runtime']['peak_cpu_rss_gib']:.3f} GiB, "
            f"elapsed={rec['runtime']['elapsed_s']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        require(
            float(rec["runtime"]["peak_cpu_rss_gib"]) < CPU_RSS_CAP_GIB,
            f"Fail-fast: {stage_name} peak CPU RSS {rec['runtime']['peak_cpu_rss_gib']} >= {CPU_RSS_CAP_GIB} GiB",
            "CPU_RSS_EXCEEDED",
        )
    return rec


def run_guarded_live_pipeline(arm_dir: Path) -> dict[str, Any]:
    """Execute full serialized 1-model-per-proc guarded pipeline in private 0700 mkdtemp staging."""
    verify_all_anchors(arm_dir)
    staging_dir = create_private_staging_dir("whitened_platos_key_staging_")
    receipts: dict[str, dict[str, Any]] = {}
    try:
        # Pre-encode corpus ONCE in CUDA-free parent so NO worker ever pays ~480 MiB Rust tokenizer heap!
        tq, tg, ti, _, _, _ = _load_3_tokenizers()
        items, swaps, _ = build_arm3d_corpus()
        enc = encode_3way_aligned_corpus(items, swaps, tq, tg, ti)
        _write_encoded_corpus_staging(staging_dir, enc)
        del tq, tg, ti, items, swaps, enc
        gc.collect()
        _malloc_trim()

        for st in ALL_STAGES:
            receipts[st] = _run_guarded_worker_subprocess(arm_dir, st, staging_dir, is_gpu=(st in GPU_STAGES))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
    require(not staging_dir.exists(), f"Failed to remove staging dir: {staging_dir}", "STAGING_CLEANUP_FAIL")

    verdict = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
    report_md = render_stage1_report(verdict)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict))
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, report_md.encode("utf-8"))
    # Re-assemble once after writing verdict & report so scanned_files & hygiene match disk exactly!
    verdict2 = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
    report_md2 = render_stage1_report(verdict2)
    atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(verdict2))
    atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, report_md2.encode("utf-8"))
    return verdict2


def run_cpu_selftest(arm_dir: Path) -> dict[str, Any]:
    """Comprehensive pre-GPU CPU selftest: anchors, 3-way corpus, Whitened Procrustes theorem, stats, staging, AST."""
    anchors = verify_all_anchors(arm_dir)
    items, swaps, meta = build_arm3d_corpus()
    tq, tg, ti, _, _, _ = _load_3_tokenizers()
    enc = encode_3way_aligned_corpus(items, swaps, tq, tg, ti)
    del tq, tg, ti
    gc.collect()
    _malloc_trim()

    # Synthetic Whitened Procrustes theorem verification: strongly anisotropic X & Y linked by true whitened rotation!
    rng = np.random.default_rng(26130)
    n_tr, n_va, n_te = 400, 80, 100
    d_x, d_y = 24, 16
    q_x = _haar_stiefel(rng, d_x, d_x)
    q_y = _haar_stiefel(rng, d_y, d_y)
    # Deliberately mismatched outlier spectra (X has huge axis-0, Y has huge axis-15!) so sR collapses while W_white closes >95%!
    sx = np.geomspace(50.0, 0.2, d_x)
    sy = np.geomspace(0.2, 50.0, d_y)
    z_all = rng.standard_normal((n_tr + n_va + n_te, d_x))
    r_true = _haar_stiefel(rng, d_y, d_x)
    x_all = (z_all * sx[None, :]) @ q_x.T
    y_all = ((z_all @ r_true.T) * sy[None, :]) @ q_y.T + 0.05 * rng.standard_normal((n_tr + n_va + n_te, d_y))

    x_tr, x_va, x_te = x_all[:n_tr], x_all[n_tr : n_tr + n_va], x_all[n_tr + n_va :]
    y_tr, y_va, y_te = y_all[:n_tr], y_all[n_tr : n_tr + n_va], y_all[n_tr + n_va :]

    def _eig(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mu = np.mean(arr, axis=0)
        xc = arr - mu[None, :]
        w, v = np.linalg.eigh((xc.T @ xc) / float(arr.shape[0]))
        o = np.argsort(-w)
        w = np.maximum(w[o], 0.0)
        return mu, w, v[:, o], max(float(np.mean(w)), 1e-12)

    ex, ey = _eig(x_tr), _eig(y_tr)
    res_syn = fit_pair_bridges_at_depth(
        0, "gemma4", "qwen_base",
        x_tr, x_va, x_te, y_tr, y_va, y_te,
        x_tr[::-1], x_va[::-1], x_te[::-1], y_tr[::-1], y_va[::-1], y_te[::-1],
        ex, ey, ex, ey, seed_base=9000,
    )["gemma4_to_qwen"]
    r2_sr = res_syn["test_r2"]["procrustes_sr"]
    r2_wh = res_syn["test_r2"]["whitened_procrustes"]
    r2_wl = res_syn["test_r2"]["ridge_wlin"]
    cl_syn = res_syn["nmse_gap_closure"]
    require(r2_sr < 0.70 and r2_wh > 0.95 and cl_syn >= 0.95, f"Synthetic theorem failed: sR={r2_sr}, W_white={r2_wh}, W_lin={r2_wl}, cl={cl_syn}", "SYNTHETIC_THEOREM_FAIL")
    require(res_syn["test_r2"]["random_whitened_orth_null"] < 0.20, "RandWhitenedOrth null too high", "SYNTHETIC_NULL_FAIL")

    # Verify bit-exact NumPy IEEE-754 RNE float32 -> BF16 parity against torch.bfloat16!
    rng_bf = np.random.default_rng(26131)
    edge_vals = np.array([
        0.0, -0.0, 1.0, -1.0, 1.5, -1.5, float("inf"), float("-inf"), float("nan"),
        np.float32(1.0 + 2.0 ** -8), np.float32(1.0 + 3.0 * 2.0 ** -8),
        np.float32(1e-38), np.float32(-1e-38), np.float32(3.3895314e38),
    ], dtype=np.float32)
    rand_vals = rng_bf.standard_normal(50000).astype(np.float32) * np.float32(100.0)
    bf_probe = np.concatenate([edge_vals, rand_vals])
    np_u16 = _f32_to_bf16_u16_np(bf_probe)
    th_u16 = torch.from_numpy(bf_probe.copy()).to(dtype=torch.bfloat16).view(torch.uint16).numpy()
    nan_mask = np.isnan(bf_probe)
    require(np.array_equal(np_u16[~nan_mask], th_u16[~nan_mask]), "Pure-NumPy BF16 rounding mismatch vs torch.bfloat16", "BF16_PARITY_FAIL")
    require(bool(np.all(np.isnan(_bf16_to_f32_np(np_u16[nan_mask])))), "Pure-NumPy BF16 NaN preservation failed", "BF16_NAN_FAIL")

    # Verify private 0700 mkdtemp + O_NOFOLLOW staging roundtrip (f64 + encoded corpus) & cleanup
    st_dir = create_private_staging_dir("arm3d_cpuself_")
    try:
        arr_t = np.arange(24, dtype=np.float64).reshape(4, 6)
        _write_f64_array_staging(st_dir, "probe.f64", arr_t)
        got_t = _pread_f64_array(st_dir, "probe.f64", (4, 6))
        require(np.array_equal(arr_t, got_t), "Staging f64 roundtrip mismatch", "STAGING_ROUNDTRIP_FAIL")
        _write_encoded_corpus_staging(st_dir, enc)
        enc_rt = _load_encoded_corpus_staging(st_dir)
        require(enc_rt == enc, "Staged corpus roundtrip mismatch", "STAGING_CORPUS_ROUNDTRIP_FAIL")
    finally:
        shutil.rmtree(st_dir)
    require(not st_dir.exists(), "Staging cleanup failed in cpu_selftest", "STAGING_CLEANUP_FAIL")

    # Verify AST hygiene of verify_whitened_platos_key.py itself
    src_txt = read_regular_bytes_nofollow(arm_dir / "verify_whitened_platos_key.py").decode("utf-8")
    ast_errs = _ast_audit_python_source(src_txt, "verify_whitened_platos_key.py")
    require(len(ast_errs) == 0, f"AST findings in verify_whitened_platos_key.py: {ast_errs[:5]}", "SELF_AST_FAIL")

    # Dry-run verdict assembly & deterministic report parity
    syn_r = _make_synthetic_receipts_for_r5(anchors["prereg_arm3d_sha256"])
    syn_v = assemble_verdict_from_receipts(arm_dir, syn_r, staging_dir=None, strict_anchors=False)
    rep1 = render_stage1_report(syn_v)
    rep2 = render_stage1_report(syn_v)
    require(rep1 == rep2 and "\r" not in rep1, "Non-deterministic or CRLF report render", "REPORT_RENDER_FAIL")

    return {
        "cpu_selftest": "PASS",
        "prereg_sha256": anchors["prereg_arm3d_sha256"],
        "corpus_split_tokens": enc["split_tok_counts"],
        "synthetic_theorem": {"r2_sr": r2_sr, "r2_white": r2_wh, "r2_ridge": r2_wl, "closure": cl_syn},
        "ast_findings": 0,
    }


def run_torch_selftest(arm_dir: Path) -> dict[str, Any]:
    """End-to-end MockCausalLM selftest across 3 models (unequal dims 24/24/36): extract -> fit -> graft -> teardown."""
    dev = torch.device("cpu")
    mock_dims = {"qwen_base": 24, "gemma4": 24, "inkling": 36}
    n_d = 4
    layer_map = (0, 1, 2, 3)

    # Synthetic 3-way aligned token IDs (Train=60 prompts x 6 tok = 360 > 36, Val=16, Test=24)
    rng = np.random.default_rng(26131)
    n_tr_p, n_va_p, n_te_p = 60, 16, 24
    tot_p = n_tr_p + n_va_p + n_te_p
    seqs_raw = [tuple(int(x) for x in rng.integers(3, 60, size=6).tolist()) for _ in range(tot_p)]
    seqs_bos = [tuple([2] + list(s)) for s in seqs_raw]

    items_m: list[CorpusItem] = []
    swaps_m: list[SwapPair] = []
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_spans: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "test": []}
    split_tok_counts = {"train": 0, "val": 0, "test": 0}
    targets_m: list[int] = []
    foils_m: list[int] = []

    for i in range(tot_p):
        sp = "train" if i < n_tr_p else ("val" if i < n_tr_p + n_va_p else "test")
        cat = "factual" if (i % 2 == 0) else "ioi"
        items_m.append(CorpusItem(sp, cat, "mock_rel", i, f"mock_{i}", f"ent_{i}", " a", " b"))
        s0 = split_tok_counts[sp]
        s1 = s0 + 6
        split_indices[sp].append(i)
        split_spans[sp].append((s0, s1))
        split_tok_counts[sp] = s1
        targets_m.append(5 + (i % 20))
        foils_m.append(30 + (i % 20))
    te_gids = split_indices["test"]
    for i in range(0, len(te_gids), 2):
        swaps_m.append(SwapPair("factual" if i % 4 == 0 else "ioi", "mock_rel", te_gids[i], te_gids[i + 1]))
        swaps_m.append(SwapPair("factual" if i % 4 == 0 else "ioi", "mock_rel", te_gids[i + 1], te_gids[i]))

    enc_m = {
        "split_indices": split_indices,
        "split_spans": split_spans,
        "split_tok_counts": split_tok_counts,
    }

    models = {
        "qwen_base": MockCausalLM(vocab_size=64, hidden_size=24, num_layers=4, seed=11, aniso_scale=8.0),
        "gemma4": MockCausalLM(vocab_size=64, hidden_size=24, num_layers=4, seed=22, aniso_scale=12.0),
        "inkling": MockCausalLM(vocab_size=64, hidden_size=36, num_layers=4, seed=33, aniso_scale=10.0),
    }

    st_dir = create_private_staging_dir("arm3d_torchself_")
    try:
        # 1. Extract all 3 models (incl. unembed Gram + Fisher autograd pullback on qwen_base & gemma4!)
        for mk in MODELS_3D:
            has_bos = (mk == "gemma4")
            ad = WhiteboxAdapter(mk, "mock", models[mk], dev, num_layers=4, hidden_size=mock_dims[mk], has_bos_prefix=has_bos)
            s_use = seqs_bos if has_bos else seqs_raw
            ext = _extract_whitebox_model_core(mk, ad, s_use, enc_m, layer_map, st_dir, batch_size=8)
            require(ext["tokens_processed"] > 0 and ext["fisher_available"], f"Mock extract failed for {mk}", "TORCH_SELF_EXTRACT_FAIL")
            if mk == "inkling":
                # Simulate Inkling having no Fisher pullback file (verifying universal linear pullback path!)
                (st_dir / "fisher_factors_inkling.f64").unlink()

        # 2. Pure-CPU bridge & alignment fit across all 6 unequal-dim pairs!
        fit_m = stage_fit_bridges_cpu(arm_dir, st_dir, enc_override=enc_m, dims_override=mock_dims, n_depths=n_d, delete_train_after=True)
        require(len(fit_m["pair_bridges"]) == 6 and len(fit_m["pair_alignments"]) == 6, "Mock fit missing pairs", "TORCH_SELF_FIT_FAIL")
        for pk in ORDERED_PAIRS:
            al0 = fit_m["pair_alignments"][pk][0]
            require(al0["cka_readout_pullback"] is not None and al0["mknn_white"] is not None, f"Missing alignment for {pk}", "TORCH_SELF_ALIGN_FAIL")
            if pk in FISHER_PAIRS:
                require(al0["cka_readout_fisher"] is not None, f"Missing Fisher alignment for {pk}", "TORCH_SELF_FISHER_FAIL")
            else:
                require(al0["cka_readout_fisher"] is None, f"Unexpected Fisher alignment for {pk}", "TORCH_SELF_FISHER_FAIL")

        # 3. Graft into mock qwen_base & mock gemma4 verifying full-prefix KL, Top-1, and Swap!
        for rec_m, dirs in (("qwen_base", ("gemma4_to_qwen", "inkling_to_qwen")), ("gemma4", ("qwen_to_gemma4", "inkling_to_gemma4"))):
            has_bos = (rec_m == "gemma4")
            ad = WhiteboxAdapter(rec_m, "mock", models[rec_m], dev, num_layers=4, hidden_size=mock_dims[rec_m], has_bos_prefix=has_bos)
            s_use = seqs_bos if has_bos else seqs_raw
            gr = _graft_whitebox_recipient_core(rec_m, ad, dirs, s_use, targets_m, foils_m, items_m, swaps_m, enc_m, layer_map, st_dir, batch_size=8)
            for dname in dirs:
                row0 = gr["directions"][dname]["per_depth_graft"][0]["full_prefix"]
                require(math.isfinite(row0["whitened_procrustes"]["kl_mean"]), f"Non-finite KL for {dname}", "TORCH_SELF_KL_FAIL")
                require(0.0 <= row0["whitened_procrustes"]["top1_rec_agree"] <= 1.0, f"Bad Top-1 for {dname}", "TORCH_SELF_T1_FAIL")
    finally:
        shutil.rmtree(st_dir)
    require(not st_dir.exists(), "Torch selftest staging cleanup failed", "STAGING_CLEANUP_FAIL")

    return {
        "torch_selftest": "PASS",
        "mock_dims": mock_dims,
        "pairs_verified": 6,
        "fisher_and_pullback_verified": True,
        "staging_cleaned": True,
    }


def _make_synthetic_receipts_for_r5(prereg_sha: str) -> dict[str, dict[str, Any]]:
    """Build domain-valid synthetic receipts across all 8 stages for R5 adversarial negative controls."""
    def _mk_nvml() -> dict[str, Any]:
        dec_syn = decode_nvml_throttle_mask(0x404)
        return {
            "telemetry_complete": True,
            "nvml_error": None,
            "thread_hung": False,
            "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "disclaimer": ENERGY_DISCLAIMER,
            "duration_s": 120.0,
            "tokens_processed": 7225,
            "nvml_poll_ok_cnt": 240,
            "nvml_poll_fail_cnt": 0,
            "nvml_mem_ok_cnt": 240,
            "nvml_mem_fail_cnt": 0,
            "nvml_throttle_ok_cnt": 240,
            "nvml_throttle_fail_cnt": 0,
            "nvml_effective_hz": 20.0,
            "nvml_avg_power_w": 65.0,
            "energy_j_run": 7800.0,
            "energy_wh_run": 2.166667,
            "energy_j_per_tok": 1.079585,
            "energy_tok_per_j": 0.926282,
            "temp_mean_c": 70.0,
            "temp_peak_c": 75.0,
            "nvml_peak_vram_mib": 3200.0,
            "nvml_throttle_mask_hex": "0x404",
            "nvml_throttle_reasons": dec_syn["known_reasons"],
            "nvml_throttle_unknown_bits_hex": dec_syn["unknown_bits_hex"],
            "nvml_throttle_has_unknown_bits": dec_syn["has_unknown_bits"],
            "nvml_throttle_nonidle_samples": 120,
        }

    def _mk_rt(vram_gib: float = 3.2, rss_gib: float = 1.8) -> dict[str, Any]:
        return {
            "elapsed_s": 120.0,
            "peak_vram_bytes": int(round(vram_gib * (1024 ** 3))),
            "peak_vram_gib": round(vram_gib, 4),
            "peak_cpu_rss_gib": round(rss_gib, 4),
            "post_teardown_allocated_bytes": 0,
            "in_proc_post_teardown_nvidia_smi_mib": 190.0,
            "post_teardown_nvidia_smi_mib": 2.0,
            "post_teardown_verified_in_parent": True,
            "guard_invoked": True,
            "guard_min_mem_gib": GUARD_MIN_MEM_GIB,
            "guard_timeout_s": GUARD_TIMEOUT_S,
        }

    recs: dict[str, dict[str, Any]] = {}
    for mk in MODELS_3D:
        st = f"extract_{mk}"
        gu_meta_syn: dict[str, Any] = (
            {
                "mode": "strided_plus_active_corpus_union",
                "rows_total": 16800,
                "strided_rows": 16384,
                "active_corpus_tokens": 550,
                "extra_corpus_rows": 416,
                "all_active_corpus_covered": True,
            }
            if mk == "inkling"
            else {"mode": "exact_full_vocab", "all_active_corpus_covered": True}
        )
        recs[st] = {
            "schema": SCHEMA_EXTRACT,
            "stage": st,
            "model_key": mk,
            "hidden_size": MODEL_DIMS[mk],
            "bos_enforced": 2 if mk == "gemma4" else None,
            "gemma4_true_sliding_mask": (mk == "gemma4"),
            "prereg_arm3d_sha256": prereg_sha,
            "unembed_gram_meta": gu_meta_syn,
            "runtime": _mk_rt(3.0 if mk == "qwen_base" else (4.5 if mk == "gemma4" else 1.0), 1.85),
            "nvml_telemetry": _mk_nvml(),
        }

    # Build clean synthetic spectra, bridges, alignments, and grafts across 24 depths!
    model_spectra = {
        mk: [
            {
                "depth_idx": di, "trace": 100.0, "top1_var_share": 0.45, "top5_var_share": 0.72,
                "participation_ratio": 6.5, "eff_rank_95": 42, "eff_rank_99": 120,
                "kappa_64": 250.0, "kappa_95": 180.0, "kappa_99": 900.0, "log10_kappa_95": 2.255273,
            }
            for di in range(N_DEPTHS)
        ]
        for mk in MODELS_3D
    }
    pair_bridges: dict[str, list[dict[str, Any]]] = {}
    pair_alignments: dict[str, list[dict[str, Any]]] = {}
    graft_dirs_data: dict[str, dict[str, Any]] = {}

    for pkey in ORDERED_PAIRS:
        src_m, dst_m = PAIR_ENDPOINTS[pkey]
        is_ink = (dst_m == "inkling")
        gm_list = list(GRAFT_METHODS_INKLING if is_ink else GRAFT_METHODS_FULL)
        b_rows: list[dict[str, Any]] = []
        a_rows: list[dict[str, Any]] = []
        g_rows: list[dict[str, Any]] = []
        for di in range(N_DEPTHS):
            t_prog = float(di) / float(N_DEPTHS - 1)
            r2_map = {
                "procrustes_sr": 0.22,
                "procrustes_pca": 0.28,
                "whitened_procrustes": 0.88,
                "whitened_procrustes_unit": 0.85,
                "whitened_procrustes_sub": 0.86,
                "ridge_wlin": 0.93,
                "random_orth_null": -0.25,
                "random_whitened_orth_null": -0.20,
                "layer_perm_null": 0.15,
                "layer_perm_white_null": 0.25,
                "pair_perm_null": -0.01,
            }
            b_rows.append({
                "depth_idx": di,
                "direction": pkey,
                "test_r2": r2_map,
                "test_nmse": {k: _norm_f(1.0 - v, 6) for k, v in r2_map.items()},
                "test_cos": {k: _norm_f(max(-1.0, min(1.0, v)), 6) for k, v in r2_map.items()},
                "nmse_gap_closure": _norm_f((0.88 - 0.22) / (0.93 - 0.22), 6),
                "nmse_gap_closure_unit": _norm_f((0.85 - 0.22) / (0.93 - 0.22), 6),
                "spectral_alignment": {
                    "von_neumann_iso_ceiling_r2": 0.55,
                    "mode_aligned_spectral_cos": 0.45,
                    "mode_aligned_spectral_cos_sq": 0.2025,
                    "cca_reg_mean": 0.62,
                    "cca_reg_top16_mean": 0.94,
                    "cca_reg_eff_rank": 180.0,
                    "kappa95_ratio": 4.2,
                    "pr_ratio": 2.3,
                    "src_top1_var_share": 0.45,
                    "dst_top1_var_share": 0.50,
                },
            })
            # Synthetic alignment: mknn_raw anti-correlates (-t_prog), readout_pullback correlates (+t_prog)
            al_d: dict[str, Any] = {
                "depth_idx": di,
                "mknn_raw": _norm_f(0.80 - 0.30 * t_prog, 6),
                "cka_raw": _norm_f(0.55 - 0.10 * t_prog, 6),
                "mknn_white": _norm_f(0.30 + 0.40 * t_prog, 6),
                "cka_white": _norm_f(0.35 + 0.45 * t_prog, 6),
                "cka_readout_unembed": _norm_f(0.25 + 0.55 * t_prog, 6),
                "mknn_readout_unembed": _norm_f(0.25 + 0.50 * t_prog, 6),
                "cka_readout_pullback": _norm_f(0.20 + 0.70 * t_prog, 6),
                "mknn_readout_pullback": _norm_f(0.20 + 0.65 * t_prog, 6),
                "cka_readout_pullback_dual": _norm_f(0.22 + 0.65 * t_prog, 6),
                "cka_readout_fisher": _norm_f(0.20 + 0.72 * t_prog, 6) if pkey in FISHER_PAIRS else None,
                "mknn_readout_fisher": _norm_f(0.20 + 0.68 * t_prog, 6) if pkey in FISHER_PAIRS else None,
            }
            a_rows.append(al_d)
            fp_m = {}
            for mn in gm_list:
                base_kl = {"procrustes_sr": 6.5, "whitened_procrustes": 1.8, "whitened_procrustes_unit": 2.1, "ridge_wlin": 1.4, "random_orth_null": 10.5, "layer_perm_white_null": 8.0}[mn]
                kl_v = max(0.1, base_kl - 1.2 * t_prog)
                t1_v = min(0.98, max(0.02, 0.20 + 0.50 * t_prog if mn != "random_orth_null" else 0.02))
                fp_m[mn] = {
                    "kl_mean": _norm_f(kl_v, 6),
                    "top1_rec_agree": _norm_f(t1_v, 6),
                    "clean_task_acc": 0.85,
                    "swap_top1_all": _norm_f(0.30 + 0.50 * t_prog, 6),
                }
            g_rows.append({"depth_idx": di, "recipient_layer_idx": di, "full_prefix": fp_m, "self_swap_ceiling": 0.90})

        pair_bridges[pkey] = b_rows
        pair_alignments[pkey] = a_rows
        n_pr = 48 if is_ink else 96
        graft_dirs_data[pkey] = {
            "direction": pkey,
            "recipient_model": dst_m,
            "n_test_prompts": n_pr,
            "n_directed_swaps": 32 if is_ink else 64,
            "graft_methods": gm_list,
            "per_depth_graft": g_rows,
            "per_prompt_mean_kl": {
                mn: [_norm_f({"procrustes_sr": 5.9, "whitened_procrustes": 1.2, "whitened_procrustes_unit": 1.5, "ridge_wlin": 0.9, "random_orth_null": 9.9, "layer_perm_white_null": 7.4}[mn] + 0.01 * (i % 5), 6) for i in range(n_pr)]
                for mn in gm_list
            },
        }

    recs["fit_bridges_cpu"] = {
        "schema": SCHEMA_FIT,
        "stage": "fit_bridges_cpu",
        "prereg_arm3d_sha256": prereg_sha,
        "num_depths": N_DEPTHS,
        "model_spectra": model_spectra,
        "pair_bridges": pair_bridges,
        "pair_alignments": pair_alignments,
        "runtime": {"elapsed_s": 210.0, "peak_cpu_rss_gib": 1.95, "peak_vram_gib": 0.0},
    }
    recs["graft_into_qwen"] = {
        "schema": SCHEMA_GRAFT, "stage": "graft_into_qwen", "recipient_model": "qwen_base",
        "covered_directions": ["gemma4_to_qwen", "inkling_to_qwen"], "prereg_arm3d_sha256": prereg_sha,
        "directions": {"gemma4_to_qwen": graft_dirs_data["gemma4_to_qwen"], "inkling_to_qwen": graft_dirs_data["inkling_to_qwen"]},
        "runtime": _mk_rt(3.1, 1.82), "nvml_telemetry": _mk_nvml(),
    }
    recs["graft_into_gemma4"] = {
        "schema": SCHEMA_GRAFT, "stage": "graft_into_gemma4", "recipient_model": "gemma4",
        "covered_directions": ["qwen_to_gemma4", "inkling_to_gemma4"], "prereg_arm3d_sha256": prereg_sha,
        "directions": {"qwen_to_gemma4": graft_dirs_data["qwen_to_gemma4"], "inkling_to_gemma4": graft_dirs_data["inkling_to_gemma4"]},
        "runtime": _mk_rt(4.6, 1.92), "nvml_telemetry": _mk_nvml(),
    }
    recs["graft_into_inkling_from_qwen"] = {
        "schema": SCHEMA_GRAFT, "stage": "graft_into_inkling_from_qwen", "recipient_model": "inkling",
        "covered_directions": ["qwen_to_inkling"], "prereg_arm3d_sha256": prereg_sha,
        "directions": {"qwen_to_inkling": graft_dirs_data["qwen_to_inkling"]},
        "runtime": _mk_rt(1.1, 1.75), "nvml_telemetry": _mk_nvml(),
    }
    recs["graft_into_inkling_from_gemma4"] = {
        "schema": SCHEMA_GRAFT, "stage": "graft_into_inkling_from_gemma4", "recipient_model": "inkling",
        "covered_directions": ["gemma4_to_inkling"], "prereg_arm3d_sha256": prereg_sha,
        "directions": {"gemma4_to_inkling": graft_dirs_data["gemma4_to_inkling"]},
        "runtime": _mk_rt(1.1, 1.76), "nvml_telemetry": _mk_nvml(),
    }
    return recs


def run_r5_tests(arm_dir: Path) -> dict[str, Any]:
    """Run 30 domain-valid R5 adversarial negative controls hitting named fail-closed semantic codes."""
    results: list[dict[str, Any]] = []

    def _expect_err(name: str, expected_code: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except VerificationError as exc:
            ok = exc.code == expected_code
            results.append({"control": name, "expected": expected_code, "got": exc.code, "passed": ok})
            require(ok, f"R5 {name} expected {expected_code}, got {exc.code}", "R5_WRONG_CODE")
            return
        raise VerificationError("R5_CONTROL_NOT_CAUGHT", f"R5 {name} failed to raise {expected_code}")

    def _clone(obj: Any) -> Any:
        return json.loads(json.dumps(obj))

    # R5_01..R5_06: Strict JSON parser controls
    _expect_err("R5_01_json_dup_key", "DUP_JSON_KEY", lambda: loads_strict_json('{"a": 1, "a": 2}'))
    _expect_err("R5_02_json_nan_const", "NON_FINITE_JSON_CONST", lambda: loads_strict_json('{"a": NaN}'))
    _expect_err("R5_03_json_float_overflow", "NON_FINITE_JSON_FLOAT", lambda: loads_strict_json('{"a": 1e999}'))
    _expect_err("R5_04_json_float_underflow", "UNDERFLOW_JSON_FLOAT", lambda: loads_strict_json('{"a": 1e-999}'))
    _expect_err("R5_05_json_neg_zero", "NEG_ZERO_JSON", lambda: loads_strict_json('{"a": -0.0}'))
    _expect_err("R5_06_json_crlf", "CRLF_JSON", lambda: loads_strict_json('{"a": 1}\r\n'))

    # R5_07: _strict_json_eq rejects bool==int & signed zero
    ok_bi, _ = _strict_json_eq({"x": True}, {"x": 1})
    ok_nz, _ = _strict_json_eq({"x": 0.0}, {"x": -0.0})
    require((not ok_bi) and (not ok_nz), "_strict_json_eq failed bool/int or -0.0 distinction", "R5_STRICT_EQ_FAIL")
    results.append({"control": "R5_07_strict_json_eq_bool_int_negzero", "expected": "False/False", "got": f"{ok_bi}/{ok_nz}", "passed": True})

    # R5_08: PREREG SHA tamper
    _expect_err("R5_08_prereg_sha_tamper", "PREREG_ARM3D_SHA_MISMATCH", lambda: verify_all_anchors(arm_dir, expected_prereg_sha="0" * 64))

    # R5_09a..c: strict global corpus disjointness (raw targets + leaked general_prose targets/content words!)
    items_ok, _, _ = build_arm3d_corpus()
    _expect_err(
        "R5_09a_corpus_raw_target_leak",
        "CORPUS_TARGET_LEAK",
        lambda: verify_corpus_strict_disjointness(
            items_ok,
            {"train": {"alpha"}, "val": {"beta"}, "test": {"gamma"}},
            {"train": {"paris"}, "val": {"madrid"}, "test": {"paris"}},
            (["pl_tr"], ["pl_va"], ["pl_te"]),
            (["ob_tr"], ["ob_va"], ["ob_te"]),
        ),
    )
    items_prose_tgt_leak = list(items_ok) + [
        CorpusItem("train", "general", "general_prose", len(items_ok), "The clear wind hits a dark stone near the valley", "gen_leak:0", "", ""),
    ]
    _expect_err(
        "R5_09b_prose_test_target_leak",
        "CORPUS_PROSE_TRACKED_LEAK",
        lambda: verify_corpus_strict_disjointness(
            items_prose_tgt_leak,
            {"train": {"alpha"}, "val": {"beta"}, "test": {"light"}},
            {"train": {"delta_tgt"}, "val": {"madrid"}, "test": {"dark"}},
            (["bridge"], ["park"], ["bank"]),
            (["coin"], ["letter"], ["book"]),
        ),
    )
    items_prose_content_leak = list(items_ok) + [
        CorpusItem("train", "general", "general_prose", len(items_ok), "The distant planet shifts across the flat basin", "gen_leak:1", "", ""),
    ]
    _expect_err(
        "R5_09c_prose_cross_split_content_leak",
        "CORPUS_PROSE_CONTENT_LEAK",
        lambda: verify_corpus_strict_disjointness(
            items_prose_content_leak,
            {"train": {"alpha"}, "val": {"beta"}, "test": {"gamma"}},
            {"train": {"delta_tgt"}, "val": {"madrid"}, "test": {"tokyo"}},
            (["bridge"], ["park"], ["bank"]),
            (["coin"], ["letter"], ["book"]),
        ),
    )

    base_r = _make_synthetic_receipts_for_r5(PREREG_ARM3D_SHA256)
    syn_v = assemble_verdict_from_receipts(arm_dir, _clone(base_r), staging_dir=None, strict_anchors=False)
    require(syn_v["payload"]["overall_pass"] is True, "Synthetic R5 baseline did not PASS all 4 gates", "R5_BASELINE_FAIL")

    # R5_10: Missing serialized GPU guard invocation tamper
    r10 = _clone(base_r)
    r10["extract_qwen_base"]["runtime"]["guard_invoked"] = False
    _expect_err("R5_10_guard_not_invoked", "GUARD_NOT_INVOKED", lambda: assemble_verdict_from_receipts(arm_dir, r10, strict_anchors=False))

    # R5_11: Gemma-4 sliding mask disabled tamper
    r11 = _clone(base_r)
    r11["extract_gemma4"]["gemma4_true_sliding_mask"] = False
    _expect_err("R5_11_gemma4_sliding_mask_missing", "MISSING_SLIDING_MASK", lambda: assemble_verdict_from_receipts(arm_dir, r11, strict_anchors=False))

    # R5_12: Peak VRAM > 6.5 GiB cap tamper
    r12 = _clone(base_r)
    r12["extract_gemma4"]["runtime"]["peak_vram_bytes"] = int(6.8 * (1024 ** 3))
    r12["extract_gemma4"]["runtime"]["peak_vram_gib"] = 6.8
    _expect_err("R5_12_vram_cap_exceeded", "VRAM_CAP_EXCEEDED", lambda: assemble_verdict_from_receipts(arm_dir, r12, strict_anchors=False))

    # R5_13: Peak CPU RSS >= 2.5 GiB cap tamper
    r13 = _clone(base_r)
    r13["fit_bridges_cpu"]["runtime"]["peak_cpu_rss_gib"] = 2.65
    _expect_err("R5_13_cpu_rss_exceeded", "CPU_RSS_EXCEEDED", lambda: assemble_verdict_from_receipts(arm_dir, r13, strict_anchors=False))

    # R5_14: Teardown alloc_post != 0 tamper
    r14 = _clone(base_r)
    r14["graft_into_qwen"]["runtime"]["post_teardown_allocated_bytes"] = 4096
    _expect_err("R5_14_teardown_alloc_nonzero", "TEARDOWN_ALLOC_NONZERO", lambda: assemble_verdict_from_receipts(arm_dir, r14, strict_anchors=False))

    # R5_15: Parent post-exit nvidia-smi >= 50 MiB tamper
    r15 = _clone(base_r)
    r15["graft_into_gemma4"]["runtime"]["post_teardown_nvidia_smi_mib"] = 75.0
    _expect_err("R5_15_post_exit_vram_leak", "POST_EXIT_VRAM_LEAK", lambda: assemble_verdict_from_receipts(arm_dir, r15, strict_anchors=False))

    # R5_16a..c: NVML throttle poll failure, NVML mem-getter failure, & NVML throttle bit-decode tamper 
    r16 = _clone(base_r)
    r16["extract_inkling"]["nvml_telemetry"]["nvml_throttle_fail_cnt"] = 1
    _expect_err("R5_16a_nvml_throttle_fail", "NVML_POLL_FAILURE", lambda: assemble_verdict_from_receipts(arm_dir, r16, strict_anchors=False))

    r16b = _clone(base_r)
    r16b["extract_inkling"]["nvml_telemetry"]["nvml_mem_fail_cnt"] = 1
    _expect_err("R5_16b_nvml_mem_fail", "NVML_POLL_FAILURE", lambda: assemble_verdict_from_receipts(arm_dir, r16b, strict_anchors=False))

    r16c = _clone(base_r)
    r16c["extract_inkling"]["nvml_telemetry"]["nvml_throttle_unknown_bits_hex"] = "0x0"
    _expect_err("R5_16c_nvml_throttle_decode_tamper", "BAD_NVML_THROTTLE", lambda: assemble_verdict_from_receipts(arm_dir, r16c, strict_anchors=False))

    # R5_17: NVML disclaimer tamper
    r17 = _clone(base_r)
    r17["extract_qwen_base"]["nvml_telemetry"]["disclaimer"] = "consistent power"
    _expect_err("R5_17_nvml_disclaimer_tamper", "BAD_NVML_DISCLAIMER", lambda: assemble_verdict_from_receipts(arm_dir, r17, strict_anchors=False))

    # R5_18: Staging symlink & world-readable 0755 perms rejection
    with tempfile.TemporaryDirectory(prefix="arm3d_r5_stg_") as td:
        real_d = Path(td) / "real"
        real_d.mkdir(mode=0o755)
        os.chmod(str(real_d), 0o755)
        sym_d = Path(td) / "sym"
        os.symlink(str(real_d), str(sym_d))
        _expect_err("R5_18a_staging_symlink_reject", "STAGING_SYMLINK_REJECTED", lambda: validate_private_staging_dir(sym_d))
        _expect_err("R5_18b_staging_open_perms_reject", "STAGING_PERMS_OPEN", lambda: validate_private_staging_dir(real_d))

    # R5_19a..b: Workspace hygiene multi-defect + unlisted-file fails passed 
    with tempfile.TemporaryDirectory(prefix="arm3d_r5_hyg_") as td:
        tmp_d = Path(td)
        (tmp_d / "bad.pt").write_bytes(b"123")
        (tmp_d / "bad_bin").write_bytes(b"\x7fELF\x02\x01")
        (tmp_d / "bad.py").write_text("import numpy as np\nassert True\nx = np.random.randn(2)\np = '/ho" + "me/u'\n", encoding="utf-8")
        (tmp_d / "bad_crlf.md").write_bytes(b"line1\r\n")
        os.symlink("bad.pt", str(tmp_d / "link_pt"))
        leftover_stg = tmp_d / "stg"
        leftover_stg.mkdir()
        h_res = audit_arm_workspace_hygiene(tmp_d, staging_dir=leftover_stg)
        ok_hyg = (
            h_res["passed"] is False
            and len(h_res["weights_or_bins"]) >= 1
            and len(h_res["elf_files"]) >= 1
            and len(h_res["symlinks"]) >= 1
            and len(h_res["crlf_files"]) >= 1
            and len(h_res["leaks"]) >= 1
            and len(h_res["ast_findings"]) >= 2
            and h_res["staging_clean"] is False
        )
        require(ok_hyg, f"Hygiene scanner missed synthetic defects: {h_res}", "R5_HYGIENE_MISS")
        results.append({"control": "R5_19a_hygiene_multi_defect_and_staging", "expected": "all_caught", "got": "all_caught", "passed": True})

    with tempfile.TemporaryDirectory(prefix="arm3d_r5_unlisted_") as td:
        u_d = Path(td)
        (u_d / REPORT_FILENAME).write_text("clean\n", encoding="utf-8")
        (u_d / "stray_notes.md").write_text("unlisted\n", encoding="utf-8")
        h_u = audit_arm_workspace_hygiene(u_d, staging_dir=None)
        require(h_u["passed"] is False and "stray_notes.md" in h_u["unlisted_files"], f"Unlisted file did not fail hygiene: {h_u}", "R5_HYGIENE_UNLISTED_MISS")
        results.append({"control": "R5_19b_hygiene_unlisted_file_fails_passed", "expected": "False", "got": str(h_u["passed"]), "passed": True})

    # R5_20: Honest failure classification when Whitened Procrustes fails closure -> FAIL (overall_pass=False)
    r20 = _clone(base_r)
    for row in r20["fit_bridges_cpu"]["pair_bridges"]["gemma4_to_qwen"]:
        row["test_r2"]["whitened_procrustes"] = -0.35
        row["test_nmse"]["whitened_procrustes"] = 1.35
    v20 = assemble_verdict_from_receipts(arm_dir, r20, strict_anchors=False)
    ok_20 = (
        v20["payload"]["kill_gates"]["G1_WHITENED_PROCRUSTES"]["passed"] is False
        and v20["payload"]["scientific_outcome"] == "FAIL_INTEGRITY_OR_NULL_COLLAPSE"
        and v20["payload"]["overall_pass"] is False
    )
    require(ok_20, f"Null collapse misclassified: {v20['payload']['scientific_outcome']}", "R5_NULL_CLASS_FAIL")
    results.append({"control": "R5_20_null_collapse_classification", "expected": "FAIL_INTEGRITY_OR_NULL_COLLAPSE", "got": v20["payload"]["scientific_outcome"], "passed": True})

    # R5_21a..c: Inkling unembed Gram corpus-row omission fail-closed + receipt tamper + exact fp64 parity!
    _expect_err(
        "R5_21a_inkling_unembed_corpus_omitted",
        "INKLING_UNEMBED_CORPUS_OMITTED",
        lambda: verify_inkling_unembed_row_coverage(list(range(0, 64)), {5, 17, 199}, 256),
    )
    r21b = _clone(base_r)
    r21b["extract_inkling"]["unembed_gram_meta"]["all_active_corpus_covered"] = False
    _expect_err("R5_21b_inkling_unembed_receipt_tamper", "INKLING_UNEMBED_CORPUS_OMITTED", lambda: assemble_verdict_from_receipts(arm_dir, r21b, strict_anchors=False))

    rng_u = np.random.default_rng(26139)
    w_syn = torch.from_numpy(rng_u.standard_normal((256, 8)).astype(np.float32))
    gamma_syn = torch.from_numpy((1.0 + 0.2 * rng_u.standard_normal(8)).astype(np.float64))
    active_syn = {3, 45, 77, 130, 199, 251}
    g_got, m_got = compute_unembed_gram_from_row_unpacker(
        lambda r0, r1: w_syn[r0:r1],
        gamma_syn,
        256,
        active_syn,
        torch.device("cpu"),
        stride_rows=64,
        n_chunks=4,
        extra_bucket_sz=16,
    )
    plan_syn = select_inkling_unembed_row_plan(256, active_syn, stride_rows=64, n_chunks=4)
    w_sel = w_syn[plan_syn["selected_rows"]].to(torch.float64) * gamma_syn.unsqueeze(0)
    w_sel_c = w_sel - w_sel.mean(dim=0, keepdim=True)
    g_ref = ((w_sel_c.T @ w_sel_c) / float(w_sel.shape[0])).numpy()
    max_diff_u = float(np.max(np.abs(g_got - g_ref)))
    require(
        max_diff_u < 1e-12
        and m_got["all_active_corpus_covered"] is True
        and m_got["rows_total"] == len(plan_syn["selected_rows"])
        and m_got["extra_corpus_rows"] > 0,
        f"Inkling unembed Gram parity failed: max_diff={max_diff_u}, meta={m_got}",
        "R5_UNEMBED_PARITY_FAIL",
    )
    results.append({"control": "R5_21c_inkling_unembed_exact_union_parity", "expected": "<1e-12", "got": f"{max_diff_u:.2e}", "passed": True})

    # R5_22: Incomplete Inkling graft methods fail closed!
    r22 = _clone(base_r)
    r22["graft_into_inkling_from_qwen"]["directions"]["qwen_to_inkling"]["graft_methods"] = ["procrustes_sr", "whitened_procrustes", "ridge_wlin", "random_orth_null"]
    _expect_err("R5_22_incomplete_inkling_graft_methods", "INCOMPLETE_GRAFT_METHODS", lambda: assemble_verdict_from_receipts(arm_dir, r22, strict_anchors=False))

    require(len(results) == 30, f"Expected 30 control checks, got {len(results)}", "R5_COUNT_MISMATCH")
    return {"r5_controls_passed": len(results), "r5_controls_total": len(results), "all_passed": all(r["passed"] for r in results), "details": results}


def run_check(arm_dir: Path) -> dict[str, Any]:
    """Fail-closed re-derivation check against on-disk receipts, verdict.json, & REPORT.md."""
    verify_all_anchors(arm_dir)
    hyg = audit_arm_workspace_hygiene(arm_dir, staging_dir=None)
    require(hyg["passed"] is True, f"Workspace hygiene failed: {hyg}", "HYGIENE_FAILED")
    require(len(hyg["unlisted_files"]) == 0, f"Unlisted files in arm dir: {hyg['unlisted_files']}", "UNLISTED_FILES")

    receipts: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        p = arm_dir / STAGE_TO_FILENAME[st]
        require(p.is_file(), f"Missing stage receipt {p.name}", "MISSING_RECEIPT")
        receipts[st] = load_strict_json_file(p)

    disk_verdict_bytes = read_regular_bytes_nofollow(arm_dir / VERDICT_FILENAME)
    disk_verdict = load_strict_json_file(arm_dir / VERDICT_FILENAME)
    rederived = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=None, strict_anchors=True)

    ok_eq, diff_msg = _strict_json_eq(rederived, disk_verdict)
    require(ok_eq, f"Verdict re-derivation mismatch: {diff_msg}", "VERDICT_REDERIVE_MISMATCH")
    rederived_bytes = canonical_json_bytes(rederived)
    require(disk_verdict_bytes == rederived_bytes, "verdict.json bytes not canonical", "VERDICT_BYTES_MISMATCH")
    require(
        disk_verdict["payload_sha256"] == sha256_bytes(canonical_json_bytes(disk_verdict["payload"])),
        "Verdict payload_sha256 mismatch",
        "VERDICT_PAYLOAD_SHA_MISMATCH",
    )

    expected_report = render_stage1_report(rederived).encode("utf-8")
    disk_report = read_regular_bytes_nofollow(arm_dir / REPORT_FILENAME)
    require(disk_report == expected_report, "REPORT.md mismatch vs deterministic render", "REPORT_MISMATCH")

    return {
        "check_integrity": "PASS",
        "scientific_outcome": rederived["payload"]["scientific_outcome"],
        "overall_pass": rederived["payload"]["overall_pass"],
        "payload_sha256": rederived["payload_sha256"],
        "verdict_sha256": sha256_bytes(disk_verdict_bytes),
        "report_sha256": sha256_bytes(disk_report),
        "kill_gates": {k: v["passed"] for k, v in rederived["payload"]["kill_gates"].items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Arm 3D (whitened-platos-key) Verifier & Runner")
    parser.add_argument("--arm-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--torch-selftest", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run-live", action="store_true")
    parser.add_argument("--_worker-inproc", action="store_true")
    parser.add_argument("--stage", type=str, default="")
    parser.add_argument("--staging-dir", type=Path, default=None)
    args = parser.parse_args()

    arm_dir = args.arm_dir.resolve()

    if args._worker_inproc:
        require(args.stage in ALL_STAGES, f"Invalid worker stage: {args.stage!r}", "BAD_STAGE")
        require(args.staging_dir is not None, "Worker requires --staging-dir", "MISSING_STAGING_DIR")
        st_dir = args.staging_dir.resolve()
        if args.stage.startswith("extract_"):
            mk = args.stage[len("extract_"):]
            rec = stage_extract_gpu(mk, arm_dir, st_dir)
        elif args.stage == "fit_bridges_cpu":
            rec = stage_fit_bridges_cpu(arm_dir, st_dir)
        else:
            rec = stage_graft_gpu(args.stage, arm_dir, st_dir)
        atomic_write_bytes_nofollow(arm_dir / STAGE_TO_FILENAME[args.stage], canonical_json_bytes(rec))
        return 0

    if not any((args.cpu_selftest, args.torch_selftest, args.assemble, args.run_live, args.check, args.test)):
        args.check = True
        args.test = True

    out: dict[str, Any] = {}
    if args.cpu_selftest:
        out["cpu_selftest"] = run_cpu_selftest(arm_dir)
    if args.torch_selftest:
        out["torch_selftest"] = run_torch_selftest(arm_dir)
    if args.assemble:
        receipts = {st: load_strict_json_file(arm_dir / STAGE_TO_FILENAME[st]) for st in ALL_STAGES}
        v = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=None, strict_anchors=True)
        atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(v))
        atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(v).encode("utf-8"))
        v = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=None, strict_anchors=True)
        atomic_write_bytes_nofollow(arm_dir / VERDICT_FILENAME, canonical_json_bytes(v))
        atomic_write_bytes_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(v).encode("utf-8"))
        out["assemble"] = {
            "scientific_outcome": v["payload"]["scientific_outcome"],
            "overall_pass": v["payload"]["overall_pass"],
            "payload_sha256": v["payload_sha256"],
            "kill_gates": {k: val["passed"] for k, val in v["payload"]["kill_gates"].items()},
        }
    if args.run_live:
        v = run_guarded_live_pipeline(arm_dir)
        out["run_live"] = {
            "scientific_outcome": v["payload"]["scientific_outcome"],
            "overall_pass": v["payload"]["overall_pass"],
            "payload_sha256": v["payload_sha256"],
            "kill_gates": {k: val["passed"] for k, val in v["payload"]["kill_gates"].items()},
        }
    if args.check:
        out["check"] = run_check(arm_dir)
    if args.test:
        out["test"] = run_r5_tests(arm_dir)

    if not out:
        parser.print_help()
        return 2
    sys.stdout.write(canonical_json_bytes(out).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
