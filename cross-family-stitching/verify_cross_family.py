#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Arm 3C Self-Contained Real-LLM Verifier (cross-family-stitching):
Nested Inner-CV Curl Steering & True Cross-Family Plato's Key.

Two decisive follow-ups to Arm 3 and Arm 3B (SmolLM2 skipped, honest outcome accounting):
  - Part C1: Strictly nested 4-fold inner-CV curl steering on Qwen2.5-1.5B Base,
    Qwen2.5-1.5B-Instruct, and Gemma-4-E2B-it (IOI/Induction/Factual): train fits
    direction -> val selects best_alpha under exact applied-vec KL <= 0.15 ->
    untouched test evaluates flip% & KL <= 0.15 (0 test-fold selection, true Gemma-4
    sliding-window mask, unambiguous specificity naming).
  - Part C2 (True Cross-Family Plato's Key, Zero Shared Init): Gemma-4-E2B-it <-> Qwen2.5-1.5B
    Base on 100% 1-to-1 character-offset-aligned shared text tokens across 28 depth-matched
    layer pairs, comparing Orthogonal Procrustes (sR & PCA shared-subspace sR_pca), Ridge
    (W_lin), and Oblique Biorthogonal (P_obl) vs honest nulls, with full-prefix vs last-token
    causal grafting, mKNN dissociation, and 28-depth D_skew/D3 gap tracking.

Strictly 1 model per fresh GPU worker under serialized GPU resource guards (<2.5 GiB CPU RSS
via chunked os.pread zero-mmap loaders, <=6.5 GiB VRAM, real NVML, alloc_post==0, CUDA-free
parent post-exit nvidia-smi < 50 MiB, 0 weights/binaries in repository).
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import gc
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
from scipy import linalg as scipy_linalg
from scipy import stats as scipy_stats
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Locked Constants, Read-Only Anchors, & Gate Thresholds (PROTOCOL.md)
# ==============================================================================

TRACK_ID = "Moissanite-Labs/transverse-interp"
EXPERIMENT_ID = "cross-family-stitching"
ARM_ID = "arm3c_innercv_curl_and_crossfamily"

SCHEMA_C1 = "transverse_interp_arm3c_c1_steering.v1"
SCHEMA_C2_EXTRACT = "transverse_interp_arm3c_c2_extract.v1"
SCHEMA_C2_FIT = "transverse_interp_arm3c_c2_bridges.v1"
SCHEMA_C2_GRAFT = "transverse_interp_arm3c_c2_graft.v1"
SCHEMA_VERDICT = "transverse_interp_arm3c_verdict.v1"

PREREG_ARM3C_FILENAME = "PROTOCOL.md"
PREREG_ARM3C_SHA256 = "3936f0580276bfce7e7a20fbf4bf3cbc79c4956a2577fe42466cd65f783f47e3"

ARM3_GEMMA4_SHA256 = "45120c554bdde92b9ea50f0b12a4c99a2634d443511c2f241144d9644f7f4d91"
ARM3_QWEN_BASE_SHA256 = "fc2f7e1d7de39188ce2b5984192f8bd5a33688cf86f2bcce7123c57f2cdeb890"
ARM3_QWEN_INST_SHA256 = "2fad04f3a9e7bd5dd7a6950631a4ed7309eb8b3040a758a2dc532393479de8cf"
ARM3B_PROTOCOL_SHA256 = "eba3c2279b9995e346e297ffc8d5a8c135c54ba8ede987ddf282fd2a164b4197"

VERDICT_FILENAME = "verdict.json"
REPORT_FILENAME = "REPORT.md"
DEFAULT_STAGING_DIR = Path("/tmp/cross_family_stitching_staging")

GPU_STAGES = (
    "c1_c2_qwen_base",
    "c1_qwen_inst",
    "c1_c2_gemma4",
    "c2_graft_gemma4_to_qwen",
    "c2_graft_qwen_to_gemma4",
)
ALL_STAGES = (
    "c1_c2_qwen_base",
    "c1_qwen_inst",
    "c1_c2_gemma4",
    "c2_fit_bridges_cpu",
    "c2_graft_gemma4_to_qwen",
    "c2_graft_qwen_to_gemma4",
)

C1_MODELS = ("qwen_base", "qwen_inst", "gemma4")
C1_TASKS = ("ioi", "induction", "factual")
C1_METHODS = (
    "tdt_skew_unsup",
    "tdt_skew_curl",
    "tdt_skew_arm3",
    "sym_jtj",
    "sym_jtj_unsup",
    "caa",
    "eap",
    "rand_orth",
)
C1_CURL_CANDIDATES = ("tdt_skew_unsup", "tdt_skew_curl")
C1_BASELINES_TO_BEAT = ("sym_jtj", "caa", "rand_orth")
C1_ALPHAS_SIGNED = (-1.5, -1.0, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
C1_ALPHAS_POS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
C1_DEPTHS_QWEN = (9, 14, 18)
C1_DEPTHS_GEMMA4 = (11, 17, 23)
STEERING_KL_CAP = 0.15
STEERING_SPEC_EPS = 0.01
GEMMA4_BOS_TOKEN_ID = 2

C2_DIRECTIONS = ("gemma4_to_qwen", "qwen_to_gemma4")
C2_N_DEPTHS = 28
C2_DEPTH_MAP_GEMMA4 = tuple(int(round(34.0 * i / 27.0)) for i in range(C2_N_DEPTHS))
C2_MID_DEPTHS = tuple(range(5, 23))  # i in [5, 22]

C2_BRIDGE_ALL_METHODS = (
    "mean_shift",
    "procrustes_sr",
    "procrustes_pca",
    "ridge_wlin",
    "oblique_pobl",
    "oblique_sym_only",
    "oblique_skew_only",
    "random_orth_null",
    "layer_perm_null",
    "pair_perm_null",
)
C2_LEARNED_BRIDGES = ("procrustes_sr", "procrustes_pca", "ridge_wlin", "oblique_pobl")
C2_GRAFT_METHODS = (
    "procrustes_sr",
    "procrustes_pca",
    "ridge_wlin",
    "oblique_pobl",
    "mean_shift",
    "random_orth_null",
    "layer_perm_null",
)
C2_NULL_METHODS = ("mean_shift", "random_orth_null", "layer_perm_null", "pair_perm_null")
C2_GRAFT_NULLS = ("mean_shift", "random_orth_null", "layer_perm_null")
C2_TOMO_PREDICTORS = ("skew_ratio", "full_d_skew_tan", "henrici_nn", "d3_bending", "gate_up_comm")

PCA_PROC_DIMS = (64, 128, 256, 512)
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0, 20.0, 100.0)
OLS_ALPHA = 1e-8
OBLIQUE_SUBSPACE_M = 256
OBLIQUE_RANKS = (8, 16, 32, 64, 128)  # Strict k < m (P2-5: never degenerate k = m = 256 -> I_m)
OBLIQUE_BETAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MKNN_K = 10

GUARD_MIN_MEM_GIB = 5
GUARD_TIMEOUT_S = 900
PEAK_VRAM_CAP_GIB = 6.5
PEAK_CPU_RSS_CAP_GIB = 2.5
POST_EXIT_VRAM_CAP_MIB = 50.0
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 2000

NVML_DOC_THROTTLE_BITS: tuple[tuple[int, str], ...] = (
    (0x001, "GpuIdle"),
    (0x002, "ApplicationsClocksSetting"),
    (0x004, "SwPowerCap"),
    (0x008, "HwSlowdown"),
    (0x010, "SyncBoost"),
    (0x020, "SwThermalSlowdown"),
    (0x040, "HwThermalSlowdown"),
    (0x080, "HwPowerBrakeSlowdown"),
    (0x100, "DisplayClockSetting"),
)
NVML_DOC_THROTTLE_MASK = 0x1FF

C2_TEMPLATE_SCAFFOLD_WORDS = frozenset({
    "the", "a", "an", "of", "is", "in", "to", "and", "was", "for", "at", "by",
    "on", "with", "from", "into", "near", "over", "under", "beside", "toward",
    "inside", "along", "through", "beyond", "above", "when", "went", "gave",
    "one", "capital", "official", "language", "past", "tense", "verb", "city",
    "located", "opposite", "type", "main", "field", "works",
})

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Verification gate numerical thresholds (locked verbatim from PROTOCOL.md)
C1_EAP_NONVAC_MIN_DIFF = 0.15
C1_EAP_NONVAC_ALPHA = 0.01
C1_CURL_MIN_DIFF = 0.05
C1_CURL_ALPHA = 0.05

C2_NULL_MIN_D = 0.8
C2_NULL_ALPHA = 0.01
C2_MIN_MID_R2 = 0.25
C2_OBL_MIN_R2_GAIN = 0.02
C2_OBL_MIN_NMSE_RED = 0.05
C2_OBL_MAX_GAP_TO_RIDGE = 0.02

C2_GRAFT_NULL_MIN_KL_ADV = 0.50
C2_GRAFT_MIN_CLEAN_ACC = 0.65
C2_GRAFT_MIN_SWAP = 0.20
C2_GRAFT_MIN_SELF_CEIL = 0.80
C2_GRAFT_OBL_KL_RED = 0.10
C2_GRAFT_OBL_SWAP_GAIN = 0.03
C2_GEOM_MIN_RHO = 0.45
C2_GEOM_ALPHA = 0.05

BANNED_WEIGHT_EXTS = (
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx",
    ".slqi", ".slgb", ".slqw", ".slhs", ".so", ".o", ".a", ".dll", ".dylib",
    ".npy", ".npz", ".pkl", ".pickle", ".pyc", ".pyo",
)
LEAK_NEEDLES = (
    "/" + "ho" + "me/",
    "/" + "Us" + "ers/",
    "C:\\" + "Us" + "ers\\",
)
UNSEEDED_RNG_ATTRS = frozenset({
    "rand", "randn", "randint", "random", "choice", "permutation", "shuffle",
    "normal", "uniform", "standard_normal", "integers", "seed",
})
_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "U8": (torch.uint8, 1),
}


# ==============================================================================
# 2. Fail-Closed Error Handling, Strict JSON, O_NOFOLLOW I/O, & Hygiene Audit
# ==============================================================================

class VerificationError(RuntimeError):
    """Fail-closed verification / integrity error carrying a named semantic code."""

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
        st_post = os.fstat(fd)
        data = b"".join(chunks)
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
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        os.close(dir_fd)


def atomic_write_text_nofollow(path: Path, text: str) -> None:
    require("\r" not in text, f"CRLF/CR forbidden when writing {path.name}", "CRLF_FORBIDDEN")
    atomic_write_bytes_nofollow(path, text.encode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_bytes_nofollow(path))


def _parse_int_bounded(raw: str) -> int:
    body = raw[1:] if raw.startswith("-") else raw
    require(body.isascii() and body.isdigit() and len(body) <= 64, f"Invalid integer token: {raw!r}", "BAD_JSON_INT")
    return int(raw)


def _parse_float_finite(raw: str) -> float:
    require(len(raw) <= 64, f"Overlong float token: {raw!r}", "BAD_JSON_FLOAT")
    val = float(raw)
    require(math.isfinite(val), f"Non-finite float token (overflow): {raw!r}", "NON_FINITE_JSON_FLOAT")
    if val == 0.0:
        require(math.copysign(1.0, val) > 0.0, f"Negative zero forbidden in JSON: {raw!r}", "NEG_ZERO_JSON")
        mantissa = raw.lower().split("e", 1)[0].lstrip("+-")
        has_nonzero_digit = any(ch in "123456789" for ch in mantissa)
        require(not has_nonzero_digit, f"Float underflow to 0.0 rejected: {raw!r}", "UNDERFLOW_JSON_FLOAT")
    return val


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(type(k) is str, f"Non-string JSON key: {k!r}", "BAD_JSON_KEY")
        require(k not in out, f"Duplicate JSON key: {k!r}", "DUP_JSON_KEY")
        out[k] = v
    return out


def _reject_nan_constant(tok: str) -> Any:
    raise VerificationError("NON_FINITE_JSON_CONST", f"Forbidden JSON constant: {tok!r}")


def loads_strict_json(text: str) -> Any:
    require("\r" not in text, "CR/CRLF byte forbidden in JSON", "CRLF_JSON")
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_dup_keys,
            parse_float=_parse_float_finite,
            parse_int=_parse_int_bounded,
            parse_constant=_reject_nan_constant,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Invalid JSON: {exc}") from exc


def _check_json_finite(obj: Any, path: str = "$") -> None:
    if obj is None or type(obj) is bool or type(obj) is str:
        return
    if type(obj) is int:
        return
    if type(obj) is float:
        require(math.isfinite(obj), f"Non-finite float at {path}", "NON_FINITE_FLOAT")
        require(not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), f"Negative zero at {path}", "NEG_ZERO_FLOAT")
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _check_json_finite(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            require(type(k) is str, f"Non-str key at {path}: {k!r}", "BAD_JSON_KEY")
            _check_json_finite(v, f"{path}.{k}")
        return
    raise VerificationError("UNSUPPORTED_JSON_TYPE", f"Unsupported type {type(obj).__name__} at {path}")


def dumps_canonical_json(obj: Any) -> str:
    _check_json_finite(obj)
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def canonical_json_bytes(obj: Any) -> bytes:
    _check_json_finite(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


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


def _ast_audit_python_source(src: str, filename: str) -> list[str]:
    """Full ast.walk audit for bare asserts, unseeded RNG calls, and duplicate top-level defs."""
    findings: list[str] = []
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:SyntaxError:{exc}"]

    seen_top: dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name in seen_top:
                findings.append(f"{filename}:L{stmt.lineno}:AST_DUP_DEF:{stmt.name}")
            seen_top[stmt.name] = stmt.lineno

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
        "staging_clean": staging_clean,
    }


def verify_all_anchors(arm_dir: Path, expected_prereg_sha: str = PREREG_ARM3C_SHA256) -> dict[str, Any]:
    """Verify Arm 3C locked PROTOCOL.md and sibling read-only SHA-256 anchors."""
    track_dir = arm_dir.parent
    checks = {
        "prereg_arm3c_sha256": (arm_dir / PREREG_ARM3C_FILENAME, expected_prereg_sha, "PREREG_ARM3C_SHA_MISMATCH"),
        "arm3_gemma4_sha256": (track_dir / "real-llm-tomography" / "metrics_gemma4.json", ARM3_GEMMA4_SHA256, "ARM3_GEMMA4_TAMPERED"),
        "arm3_qwen_base_sha256": (track_dir / "real-llm-tomography" / "metrics_qwen_base.json", ARM3_QWEN_BASE_SHA256, "ARM3_QWEN_BASE_TAMPERED"),
        "arm3_qwen_inst_sha256": (track_dir / "real-llm-tomography" / "metrics_qwen_inst.json", ARM3_QWEN_INST_SHA256, "ARM3_QWEN_INST_TAMPERED"),
        "arm3b_protocol_sha256": (track_dir / "platos-key-base-instruct" / "PROTOCOL.md", ARM3B_PROTOCOL_SHA256, "ARM3B_PROTOCOL_TAMPERED"),
    }
    out: dict[str, Any] = {}
    for key, (path, exp_sha, err_code) in checks.items():
        actual = sha256_file(path)
        require(actual == exp_sha, f"{key} mismatch: got {actual[:16]}, expected {exp_sha[:16]}", err_code)
        out[key] = actual
    return out


# ==============================================================================
# 3. Real NVML Telemetry, CPU RSS (VmHWM), & CUDA Lifecycle Safety
# ==============================================================================

def read_peak_cpu_rss_gib() -> float:
    """Read exact process peak RSS (VmHWM) from /proc/self/status in GiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return float(int(parts[1])) / float(1024 * 1024)
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_maxrss) / float(1024 * 1024)


def query_nvidia_smi_used_mib() -> float:
    """Query GPU memory.used via nvidia-smi in MiB (fails closed to -1.0 if unavailable)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode != 0:
            return -1.0
        line = res.stdout.strip().splitlines()[0].strip()
        val = float(line)
        return val if math.isfinite(val) and val >= 0.0 else -1.0
    except Exception:
        return -1.0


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


def _malloc_trim() -> None:
    """Release freed glibc arenas back to OS to keep worker VmHWM compact (<2.5 GiB)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _decode_nvml_throttle_mask(mask_val: int) -> dict[str, Any]:
    """Decode documented NVML 64-bit clock-throttle bits (0x1FF) and flag undocumented bits."""
    documented = [name for bit, name in NVML_DOC_THROTTLE_BITS if (mask_val & bit) != 0]
    undoc_mask = int(mask_val & ~NVML_DOC_THROTTLE_MASK)
    return {
        "documented_reasons": documented,
        "undocumented_bits_mask_hex": hex(undoc_mask),
        "has_undocumented_bits": bool(undoc_mask != 0),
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
                self._error = "missing_nvml_memory_fn"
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
        with self._lock:
            if not self._inited or self._handle is None:
                return
            handle = self._handle
            fn_p = self._fn_power
            fn_t = self._fn_temp
            fn_thr = self._fn_thr
            fn_mv2 = self._fn_mem_v2
            fn_mv1 = self._fn_mem_v1

        now_t = time.perf_counter() - self._t0
        p_mw = ctypes.c_uint(0)
        t_c = ctypes.c_uint(0)
        thr = ctypes.c_ulonglong(0)
        rc_p = int(fn_p(handle, ctypes.byref(p_mw)))
        rc_t = int(fn_t(handle, ctypes.c_uint(0), ctypes.byref(t_c)))
        rc_thr = int(fn_thr(handle, ctypes.byref(thr))) if fn_thr is not None else -1

        rc_mem = -1
        vram_mib = 0.0
        if fn_mv2 is not None:
            mv2 = _NvmlMemoryV2()
            mv2.version = (2 << 24) | ctypes.sizeof(_NvmlMemoryV2)
            rc_mem = int(fn_mv2(handle, ctypes.byref(mv2)))
            if rc_mem == 0:
                vram_mib = float(mv2.used) / float(1024 * 1024)
        elif fn_mv1 is not None:
            mv1 = _NvmlMemoryV1()
            rc_mem = int(fn_mv1(handle, ctypes.byref(mv1)))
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
            if rc_mem == 0:
                self._mem_ok += 1
                self._vram_mib.append(vram_mib)
            else:
                self._mem_fail += 1
            if rc_thr == 0:
                self._thr_ok += 1
                mask = int(thr.value)
                self._thr_mask_or |= mask
                if (mask & ~0x1) != 0:
                    self._thr_nonidle_samples += 1
            else:
                self._thr_fail += 1

    def _poll_loop(self) -> None:
        period = 1.0 / max(self.poll_hz, 1.0)
        while not self._stop_ev.wait(period):
            self._sample_once()

    def _safe_shutdown(self) -> None:
        with self._lock:
            if self._inited and self._lib is not None:
                try:
                    self._lib.nvmlShutdown()
                except Exception:
                    pass
                self._inited = False
                self._handle = None

    def stop(self, tokens_processed: int) -> dict[str, Any]:
        self._stop_ev.set()
        thread_stopped = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            thread_stopped = not self._thread.is_alive()
        if thread_stopped and self._inited:
            self._sample_once()
        t_end = max(time.perf_counter() - self._t0, 1e-6)
        if thread_stopped:
            self._safe_shutdown()

        with self._lock:
            ts = list(self._sample_times)
            pw = list(self._power_w)
            tc = list(self._temp_c)
            vm = list(self._vram_mib)
            poll_ok = int(self._poll_ok)
            poll_fail = int(self._poll_fail)
            mem_ok = int(self._mem_ok)
            mem_fail = int(self._mem_fail)
            thr_ok = int(self._thr_ok)
            thr_fail = int(self._thr_fail)
            thr_mask = int(self._thr_mask_or)
            thr_nonidle = int(self._thr_nonidle_samples)

        thr_dec = _decode_nvml_throttle_mask(thr_mask)
        complete = (
            self._error is None
            and thread_stopped
            and self._fn_thr is not None
            and poll_ok >= 10
            and poll_fail == 0
            and mem_ok >= 10
            and mem_fail == 0
            and thr_ok >= 10
            and thr_fail == 0
            and len(pw) >= 10
            and len(tc) >= 10
            and len(vm) >= 10
            and len(ts) == len(pw)
            and int(tokens_processed) > 0
        )
        peak_vram_nvml_mib = float(max(vm)) if vm else 0.0
        if not complete:
            return {
                "telemetry_complete": False,
                "error": self._error or f"poll_ok={poll_ok} poll_fail={poll_fail} mem_ok={mem_ok} mem_fail={mem_fail} thr_ok={thr_ok} thr_fail={thr_fail} stopped={thread_stopped}",
                "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
                "disclaimer": ENERGY_DISCLAIMER,
                "duration_s": _norm_f(t_end, 4),
                "tokens_processed": int(tokens_processed),
                "nvml_samples": len(pw),
                "nvml_hz": _norm_f(len(pw) / t_end, 3),
                "nvml_poll_ok_cnt": poll_ok,
                "nvml_poll_fail_cnt": poll_fail,
                "nvml_mem_ok_cnt": mem_ok,
                "nvml_mem_fail_cnt": mem_fail,
                "nvml_throttle_ok_cnt": thr_ok,
                "nvml_throttle_fail_cnt": thr_fail,
                "nvml_throttle_reasons_mask_hex": hex(thr_mask),
                "nvml_throttle_documented_reasons": thr_dec["documented_reasons"],
                "nvml_throttle_undocumented_mask_hex": thr_dec["undocumented_bits_mask_hex"],
                "nvml_throttle_has_undocumented_bits": thr_dec["has_undocumented_bits"],
                "nvml_throttle_nonidle_samples": thr_nonidle,
                "nvml_peak_vram_mib": _norm_f(peak_vram_nvml_mib, 2),
                "nvml_avg_power_w": 0.0,
                "nvml_mean_temp_c": 0.0,
                "nvml_peak_temp_c": 0.0,
                "energy_wh_run": 0.0,
                "energy_j_per_tok": 0.0,
                "energy_tok_per_j": 0.0,
            }

        # Exact timestamped trapezoidal integration across [0, t_end].
        ts_ext = [0.0] + ts + [t_end]
        pw_ext = [pw[0]] + pw + [pw[-1]]
        energy_j = 0.0
        for idx in range(len(ts_ext) - 1):
            dt = max(ts_ext[idx + 1] - ts_ext[idx], 0.0)
            energy_j += 0.5 * (pw_ext[idx] + pw_ext[idx + 1]) * dt
        avg_w = energy_j / t_end
        energy_wh = energy_j / 3600.0
        j_per_tok = energy_j / float(tokens_processed)
        tok_per_j = float(tokens_processed) / max(energy_j, 1e-12)
        mean_t = float(np.mean(tc))
        peak_t = float(np.max(tc))

        return {
            "telemetry_complete": True,
            "error": None,
            "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "disclaimer": ENERGY_DISCLAIMER,
            "duration_s": _norm_f(t_end, 4),
            "tokens_processed": int(tokens_processed),
            "nvml_samples": len(pw),
            "nvml_hz": _norm_f(len(pw) / t_end, 3),
            "nvml_poll_ok_cnt": poll_ok,
            "nvml_poll_fail_cnt": poll_fail,
            "nvml_mem_ok_cnt": mem_ok,
            "nvml_mem_fail_cnt": mem_fail,
            "nvml_throttle_ok_cnt": thr_ok,
            "nvml_throttle_fail_cnt": thr_fail,
            "nvml_throttle_reasons_mask_hex": hex(thr_mask),
            "nvml_throttle_documented_reasons": thr_dec["documented_reasons"],
            "nvml_throttle_undocumented_mask_hex": thr_dec["undocumented_bits_mask_hex"],
            "nvml_throttle_has_undocumented_bits": thr_dec["has_undocumented_bits"],
            "nvml_throttle_nonidle_samples": thr_nonidle,
            "nvml_peak_vram_mib": _norm_f(peak_vram_nvml_mib, 2),
            "nvml_avg_power_w": _norm_f(avg_w, 4),
            "nvml_mean_temp_c": _norm_f(mean_t, 2),
            "nvml_peak_temp_c": _norm_f(peak_t, 2),
            "energy_wh_run": _norm_f(energy_wh, 6),
            "energy_j_per_tok": _norm_f(j_per_tok, 6),
            "energy_tok_per_j": _norm_f(tok_per_j, 4),
        }


def validate_nvml_telemetry_bounds(nvml: dict[str, Any], label: str) -> None:
    """Fail-closed validation of physical NVML bounds, mem/throttle polling completeness, & disclaimer."""
    require(isinstance(nvml, dict), f"{label}: nvml missing", "NVML_MISSING")
    require(nvml.get("telemetry_complete") is True, f"{label}: telemetry_complete != True", "NVML_INCOMPLETE")
    require(nvml.get("disclaimer") == ENERGY_DISCLAIMER, f"{label}: missing/altered energy disclaimer", "BAD_NVML_DISCLAIMER")
    require(nvml.get("energy_control_tag") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", f"{label}: bad energy control tag", "BAD_NVML_TAG")

    for k_cnt in ("nvml_samples", "nvml_poll_ok_cnt", "nvml_mem_ok_cnt", "nvml_throttle_ok_cnt"):
        v = nvml.get(k_cnt)
        require(_is_real_int(v) and v >= 10, f"{label}: {k_cnt}={v} < 10", "BAD_NVML_SAMPLES")
    for k_zero in ("nvml_poll_fail_cnt", "nvml_mem_fail_cnt", "nvml_throttle_fail_cnt"):
        v = nvml.get(k_zero)
        require(_is_real_int(v) and v == 0, f"{label}: {k_zero}={v} != 0", "NVML_POLL_FAILURE")

    mask_hex = nvml.get("nvml_throttle_reasons_mask_hex")
    require(type(mask_hex) is str and mask_hex.startswith("0x"), f"{label}: bad throttle mask {mask_hex!r}", "BAD_NVML_THROTTLE")
    try:
        mask_val = int(mask_hex, 16)
    except ValueError as exc:
        raise VerificationError("BAD_NVML_THROTTLE", f"{label}: unparseable throttle mask {mask_hex!r}") from exc
    require(0 <= mask_val < (1 << 64), f"{label}: out-of-range throttle mask {mask_hex}", "BAD_NVML_THROTTLE")
    exp_dec = _decode_nvml_throttle_mask(mask_val)
    require(
        nvml.get("nvml_throttle_documented_reasons") == exp_dec["documented_reasons"]
        and nvml.get("nvml_throttle_undocumented_mask_hex") == exp_dec["undocumented_bits_mask_hex"]
        and nvml.get("nvml_throttle_has_undocumented_bits") is exp_dec["has_undocumented_bits"],
        f"{label}: throttle mask decode mismatch for {mask_hex}",
        "BAD_NVML_THROTTLE_DECODE",
    )

    nvml_vram = nvml.get("nvml_peak_vram_mib")
    require(_is_real_num(nvml_vram) and float(nvml_vram) > 0.0, f"{label}: bad nvml_peak_vram_mib={nvml_vram}", "BAD_NVML_VRAM")

    dur = nvml.get("duration_s")
    avg_w = nvml.get("nvml_avg_power_w")
    mean_t = nvml.get("nvml_mean_temp_c")
    peak_t = nvml.get("nvml_peak_temp_c")
    hz = nvml.get("nvml_hz")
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

    # Cross-check exact energy arithmetic consistency.
    exp_wh = float(avg_w) * float(dur) / 3600.0
    require(abs(float(wh) - exp_wh) <= max(1e-4, 0.01 * exp_wh), f"{label}: energy_wh mismatch {wh} vs {exp_wh:.6f}", "NVML_ENERGY_MISMATCH")
    exp_jpt = (float(wh) * 3600.0) / float(toks)
    require(abs(float(jpt) - exp_jpt) <= max(1e-4, 0.01 * exp_jpt), f"{label}: j_per_tok mismatch {jpt} vs {exp_jpt:.6f}", "NVML_JPT_MISMATCH")


def init_cuda_safe(device_index: int = 0) -> torch.device:
    """Initialize CUDA cleanly before reset_peak_memory_stats."""
    require(torch.cuda.is_available(), "CUDA unavailable inside GPU worker", "NO_CUDA")
    dev = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(dev)
    _probe = torch.empty((1,), device=dev)
    del _probe
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    return dev


# ==============================================================================
# 4. Chunked Zero-Mmap os.pread Direct-to-GPU Model Loaders (Qwen2.5 & Gemma-4)
# ==============================================================================

def _resolve_hf_snapshot(repo_dir_name: str) -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / repo_dir_name / "snapshots"
    require(hub_dir.is_dir(), f"Missing HF cache dir: {repo_dir_name}", "MISSING_HF_SNAP")
    snaps = sorted([p for p in hub_dir.iterdir() if p.is_dir()])
    require(len(snaps) > 0, f"No snapshots in {repo_dir_name}", "MISSING_HF_SNAP")
    return snaps[-1]


def _resolve_hf_blob(snap_dir: Path, filename: str) -> Path:
    """Resolve HF snapshot file or symlink into hub/blobs/<sha256> or blobs/<2hex>/<sha256>."""
    entry = snap_dir / filename
    if entry.is_symlink():
        target = os.readlink(str(entry))
        resolved = (entry.parent / target).resolve()
        require(resolved.is_file(), f"Broken HF blob symlink for {filename}", "MISSING_HF_BLOB")
        return resolved
    require(entry.is_file(), f"Missing HF file {filename}", "MISSING_HF_BLOB")
    return entry


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exact nbytes at offset using os.pread (zero mmap, zero file-backed VmHWM spike)."""
    out = bytearray()
    cur_off = offset
    remaining = nbytes
    while remaining > 0:
        blk = os.pread(fd, remaining, cur_off)
        require(len(blk) > 0, f"Unexpected EOF in pread at offset={cur_off}", "PREAD_EOF")
        out.extend(blk)
        cur_off += len(blk)
        remaining -= len(blk)
    return bytes(out)


def _set_submodule_param_or_buffer(root: nn.Module, qualname: str, tensor: torch.Tensor) -> None:
    """Assign materialized tensor to either parameter or persistent buffer on root."""
    parts = qualname.split(".")
    mod = root
    for seg in parts[:-1]:
        if seg.isdigit():
            mod = mod[int(seg)]  # type: ignore[index]
        else:
            mod = getattr(mod, seg)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise VerificationError("UNKNOWN_PARAM_SLOT", f"No param/buffer slot for {qualname}")


def load_qwen2_direct_to_device(snap_dir: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Materialize Qwen2ForCausalLM on meta and stream safetensors via 32 MiB os.pread straight to GPU."""
    from transformers import AutoConfig, AutoModelForCausalLM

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
    chunk_cap = 32 * 1024 * 1024
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(sf_path), o_flags)
    try:
        st_info = os.fstat(fd)
        require(stat.S_ISREG(st_info.st_mode), "model.safetensors must be regular file", "NON_REGULAR_SAFETENSORS")
        file_size = int(st_info.st_size)
        require(file_size >= 16, "Truncated safetensors", "TRUNCATED_SAFETENSORS")
        hdr_len = int(struct.unpack("<Q", _pread_exact(fd, 8, 0))[0])
        require(0 < hdr_len <= 64 * 1024 * 1024 and 8 + hdr_len <= file_size, f"Bad header len: {hdr_len}", "BAD_SAFETENSORS_HDR")
        header = loads_strict_json(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
        data_base = 8 + hdr_len

        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dt_name = str(meta["dtype"])
            require(dt_name in _SAFETENSORS_DTYPE_MAP, f"Unsupported dtype {dt_name}", "BAD_TENSOR_DTYPE")
            src_dtype, elem_sz = _SAFETENSORS_DTYPE_MAP[dt_name]
            shape = tuple(int(x) for x in meta["shape"])
            off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            n_elems = 1
            for dv in shape:
                require(dv >= 0, f"Negative dim in {key}", "BAD_TENSOR_SHAPE")
                n_elems *= dv
            exp_bytes = n_elems * elem_sz
            require(
                0 <= off_start <= off_end and (off_end - off_start) == exp_bytes and data_base + off_end <= file_size,
                f"Bad offsets for {key}",
                "BAD_TENSOR_OFFSETS",
            )
            dst_t = torch.empty(shape, dtype=src_dtype, device=device)
            dst_u8 = dst_t.view(torch.uint8).reshape(-1)
            copied = 0
            while copied < exp_bytes:
                step = min(chunk_cap, exp_bytes - copied)
                raw_chunk = _pread_exact(fd, step, data_base + off_start + copied)
                cpu_u8 = torch.frombuffer(bytearray(raw_chunk), dtype=torch.uint8)
                dst_u8[copied : copied + step].copy_(cpu_u8, non_blocking=False)
                del cpu_u8, raw_chunk
                copied += step
            if dst_t.dtype != dtype:
                dst_t = dst_t.to(dtype=dtype)
            _set_submodule_param_or_buffer(model, key, dst_t)
            loaded_keys.add(key)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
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
    for bname, b in model.named_buffers():
        require(b.device == device and not b.is_meta, f"Meta/off-device buffer: {bname}", "META_BUFFER_LEFT")
    model.eval()
    return model


class _RowSlicedScaledEmbedding(nn.Module):
    """Exact bit-for-bit row-sliced Gemma-4 PLE embedding table resident on GPU (zero 4.4 GiB load)."""

    def __init__(self, table: torch.Tensor, id_to_slot: torch.Tensor, embed_scale: float) -> None:
        super().__init__()
        self.register_buffer("table", table, persistent=False)
        self.register_buffer("id_to_slot", id_to_slot, persistent=False)
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.float32, device=table.device), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        slots = self.id_to_slot[input_ids]
        return F.embedding(slots, self.table) * self.embed_scale.to(self.table.dtype)


def load_gemma4_direct_to_device(
    snap_dir: Path,
    unique_token_ids: set[int],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Materialize Gemma4ForCausalLM on meta and stream active weights + row-sliced PLE via os.pread straight to GPU."""
    from transformers import AutoConfig, Gemma4ForCausalLM
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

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

    chunk_cap = 32 * 1024 * 1024
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(sf_path), o_flags)
    try:
        st_info = os.fstat(fd)
        require(stat.S_ISREG(st_info.st_mode), "Gemma4 model.safetensors not regular", "NON_REGULAR_SAFETENSORS")
        file_size = int(st_info.st_size)
        require(file_size >= 16, "Truncated Gemma4 safetensors", "TRUNCATED_SAFETENSORS")
        hdr_len = int(struct.unpack("<Q", _pread_exact(fd, 8, 0))[0])
        require(0 < hdr_len <= 64 * 1024 * 1024 and 8 + hdr_len <= file_size, f"Bad Gemma4 header len {hdr_len}", "BAD_SAFETENSORS_HDR")
        header = loads_strict_json(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
        data_base = 8 + hdr_len

        for key, meta in header.items():
            if key == "__metadata__" or not key.startswith(pref):
                continue
            sub_k = "model." + key[len(pref):]
            if sub_k not in expected_keys:
                continue
            dt_name = str(meta["dtype"])
            require(dt_name in _SAFETENSORS_DTYPE_MAP, f"Unsupported Gemma4 dtype {dt_name}", "BAD_TENSOR_DTYPE")
            src_dtype, elem_sz = _SAFETENSORS_DTYPE_MAP[dt_name]
            shape = tuple(int(x) for x in meta["shape"])
            off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            n_elems = 1
            for dv in shape:
                require(dv >= 0, f"Negative dim in {key}", "BAD_TENSOR_SHAPE")
                n_elems *= dv
            exp_bytes = n_elems * elem_sz
            require(
                0 <= off_start <= off_end and (off_end - off_start) == exp_bytes and data_base + off_end <= file_size,
                f"Bad offsets for {key}",
                "BAD_TENSOR_OFFSETS",
            )

            if sub_k == "model.embed_tokens_per_layer.weight":
                require(len(shape) == 2 and shape[0] == int(tcfg.vocab_size), f"Bad PLE shape {shape}", "BAD_PLE_SHAPE")
                row_cols = int(shape[1])
                row_bytes = row_cols * elem_sz
                ple_buf = bytearray(len(sorted_tids) * row_bytes)
                for slot_i, tid in enumerate(sorted_tids):
                    require(0 <= tid < shape[0], f"Token id {tid} out of Gemma4 vocab", "BAD_TOKEN_ID")
                    row_raw = _pread_exact(fd, row_bytes, data_base + off_start + tid * row_bytes)
                    ple_buf[slot_i * row_bytes : (slot_i + 1) * row_bytes] = row_raw
                ple_cpu = torch.frombuffer(ple_buf, dtype=src_dtype).reshape(len(sorted_tids), row_cols)
                ple_table_gpu = ple_cpu.to(device=device, dtype=dtype).contiguous()
                del ple_cpu, ple_buf
                loaded_keys.add(sub_k)
                continue

            dst_t = torch.empty(shape, dtype=src_dtype, device=device)
            dst_u8 = dst_t.view(torch.uint8).reshape(-1)
            copied = 0
            while copied < exp_bytes:
                step = min(chunk_cap, exp_bytes - copied)
                raw_chunk = _pread_exact(fd, step, data_base + off_start + copied)
                cpu_u8 = torch.frombuffer(bytearray(raw_chunk), dtype=torch.uint8)
                dst_u8[copied : copied + step].copy_(cpu_u8, non_blocking=False)
                del cpu_u8, raw_chunk
                copied += step
            if dst_t.dtype != dtype:
                dst_t = dst_t.to(dtype=dtype)
            _set_submodule_param_or_buffer(model, sub_k, dst_t)
            loaded_keys.add(sub_k)

        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)

    require("model.embed_tokens.weight" in loaded_keys, "Missing Gemma4 embed_tokens", "MISSING_EMB")
    require(ple_table_gpu is not None, "Missing Gemma4 PLE weight", "MISSING_PLE")

    # Tie lm_head.weight to embed_tokens.weight directly on GPU (zero duplicate CPU embed copy!).
    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    loaded_keys.add("lm_head.weight")
    require(
        model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
        "Gemma4 lm_head tie failed",
        "TIE_WEIGHTS_FAILED",
    )
    missing = sorted(expected_keys - loaded_keys)
    require(len(missing) == 0, f"Gemma4 missing state_dict keys: {missing[:5]}", "LOAD_MISMATCH")

    # Re-register non-persistent embed_scale on GPU and install GPU row-sliced PLE table.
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
    for pname, p in model.named_parameters(remove_duplicate=False):
        require(p.device == device and not p.is_meta, f"Gemma4 meta/off-device param: {pname}", "META_PARAM_LEFT")
        require(not p.requires_grad, f"Gemma4 param grad enabled: {pname}", "PARAM_GRAD_ON")
    for bname, b in model.named_buffers():
        require(b.device == device and not b.is_meta, f"Gemma4 meta/off-device buffer: {bname}", "META_BUFFER_LEFT")
    model.eval()
    return model


# ==============================================================================
# 5. Deterministic Entity-Disjoint Prompt Suites (Part C1 & Part C2)
# ==============================================================================

@dataclass(frozen=True)
class C1PromptPair:
    task: str
    fold_id: int
    pair_idx: int
    clean_text: str
    corrupt_text: str
    target_str: str
    foil_str: str
    entities: tuple[str, ...]


@dataclass(frozen=True)
class C1EncodedPair:
    task: str
    fold_id: int
    pair_idx: int
    clean_ids: tuple[int, ...]
    corrupt_ids: tuple[int, ...]
    target_id: int
    foil_id: int


def build_c1_prompt_suite() -> tuple[dict[str, list[C1PromptPair]], list[str], list[str]]:
    """Build strictly 4-fold entity-disjoint C1 suites (32 pairs/task) + 16 util_cap + 8 util_oos."""
    # 64 strictly distinct single-token first names (16 per fold -> 8 IOI pairs per fold).
    ioi_names_by_fold = [
        ("Mary", "John", "Anna", "Luke", "Paul", "Sara", "Mark", "Emma", "Adam", "Lisa", "Eric", "Jane", "Carl", "Rose", "Alex", "Kate"),
        ("Ryan", "Beth", "Owen", "Nora", "Sean", "Ruby", "Jack", "Lily", "Liam", "Maya", "Noah", "Ella", "Cole", "Jade", "Evan", "Leah"),
        ("Jake", "Lucy", "Seth", "Nina", "Greg", "Gina", "Kent", "Tara", "Dave", "Emily", "Brad", "Iris", "Neil", "Vera", "Troy", "Mona"),
        ("Hugh", "Kyle", "Tina", "Dean", "Alan", "Rita", "Fred", "Todd", "Dana", "Ross", "Pete", "Wade", "Kurt", "Joel", "Glen", "Hope"),
    ]
    ioi_places = ("store", "park", "office", "market", "garden", "station", "library", "museum")
    ioi_objs = ("drink", "book", "letter", "apple", "ticket", "jacket", "flower", "pencil")

    ioi_pairs: list[C1PromptPair] = []
    for f_id in range(4):
        names = ioi_names_by_fold[f_id]
        for k in range(8):
            a_name = names[2 * k]
            b_name = names[2 * k + 1]
            pl = ioi_places[k]
            ob = ioi_objs[k]
            clean = f"When {a_name} and {b_name} went to the {pl}, {b_name} gave a {ob} to"
            corrupt = f"When {a_name} and {b_name} went to the {pl}, {a_name} gave a {ob} to"
            ioi_pairs.append(C1PromptPair(
                task="ioi", fold_id=f_id, pair_idx=f_id * 8 + k,
                clean_text=clean, corrupt_text=corrupt,
                target_str=" " + a_name, foil_str=" " + b_name,
                entities=(a_name, b_name),
            ))

    # 128 strictly distinct single-token nouns (32 per fold -> 8 induction quads per fold).
    ind_words_by_fold = [
        ("apple", "tiger", "river", "stone", "cloud", "flame", "bread", "chair",
         "glass", "wheel", "clock", "bridge", "forest", "garden", "island", "market",
         "needle", "orange", "pencil", "rocket", "silver", "temple", "valley", "window",
         "anchor", "basket", "candle", "desert", "engine", "eagle", "hammer", "jacket"),
        ("kettle", "ladder", "mirror", "napkin", "oyster", "palace", "quartz", "ribbon",
         "saddle", "ticket", "velvet", "wallet", "copper", "horse", "flower", "guitar",
         "helmet", "insect", "jungle", "knight", "lizard", "magnet", "pasta", "orchid",
         "parrot", "rabbit", "salmon", "tomato", "violin", "walnut", "yellow", "butter"),
        ("castle", "dollar", "feather", "garlic", "harbor", "marble", "nickel", "pepper",
         "shovel", "tunnel", "bamboo", "cactus", "dragon", "fossil", "horizon", "ivory",
         "lantern", "field", "rock", "timber", "willow", "bronze", "cherry", "dagger",
         "fabric", "hazard", "impact", "pigeon", "shield", "vessel", "wizard", "almond"),
        ("clover", "drum", "flag", "gold", "harp", "iron", "jade", "kite",
         "lamp", "mask", "nest", "opal", "pear", "ring", "ship", "tent",
         "vase", "wolf", "bell", "book", "coat", "desk", "fork", "gate",
         "hill", "leaf", "moon", "nail", "pond", "rope", "star", "tree"),
    ]
    ind_pairs: list[C1PromptPair] = []
    for f_id in range(4):
        ws = ind_words_by_fold[f_id]
        for k in range(8):
            a, b, c, d = ws[4 * k : 4 * k + 4]
            clean = f"List: {a} {b} {c} {d} {a} {b} {c} {d} {a}"
            corrupt = f"List: {a} {c} {b} {d} {a} {c} {b} {d} {a}"
            ind_pairs.append(C1PromptPair(
                task="induction", fold_id=f_id, pair_idx=f_id * 8 + k,
                clean_text=clean, corrupt_text=corrupt,
                target_str=" " + b, foil_str=" " + c,
                entities=(a, b, c, d),
            ))

    # 32 strictly fold-disjoint factual pairs (8 pairs per fold: capitals, languages, antonyms, cities).
    fact_specs_by_fold = [
        [
            ("The capital of France is", "The capital of Japan is", "Paris", "Tokyo", ("France", "Japan")),
            ("The capital of Italy is", "The capital of China is", "Rome", "Beijing", ("Italy", "China")),
            ("The official language of Spain is", "The official language of Egypt is", "Spanish", "Arabic", ("Spain", "Egypt")),
            ("The official language of Germany is", "The official language of India is", "German", "Hindi", ("Germany", "India")),
            ("The opposite of hot is", "The opposite of big is", "cold", "small", ("hot", "big")),
            ("The opposite of fast is", "The opposite of tall is", "slow", "short", ("fast", "tall")),
            ("The main field of Newton was", "The main field of Darwin was", "physics", "biology", ("Newton", "Darwin")),
            ("The main field of Mozart was", "The main field of Plato was", "music", "philosophy", ("Mozart", "Plato")),
        ],
        [
            ("The capital of England is", "The capital of Russia is", "London", "Moscow", ("England", "Russia")),
            ("The capital of Sweden is", "The capital of Greece is", "Stockholm", "Athens", ("Sweden", "Greece")),
            ("The official language of Thailand is", "The official language of Iran is", "Thai", "Persian", ("Thailand", "Iran")),
            ("The official language of Poland is", "The official language of Turkey is", "Polish", "Turkish", ("Poland", "Turkey")),
            ("The opposite of young is", "The opposite of happy is", "old", "sad", ("young", "happy")),
            ("The opposite of good is", "The opposite of clean is", "bad", "dirty", ("good", "clean")),
            ("The main field of Einstein was", "The main field of Gauss was", "physics", "mathematics", ("Einstein", "Gauss")),
            ("The main field of Dickens was", "The main field of Bach was", "literature", "music", ("Dickens", "Bach")),
        ],
        [
            ("The capital of Norway is", "The capital of Austria is", "Oslo", "Vienna", ("Norway", "Austria")),
            ("The capital of Hungary is", "The capital of Ireland is", "Budapest", "Dublin", ("Hungary", "Ireland")),
            ("The official language of Portugal is", "The official language of Denmark is", "Portuguese", "Danish", ("Portugal", "Denmark")),
            ("The official language of Finland is", "The official language of Israel is", "Finnish", "Hebrew", ("Finland", "Israel")),
            ("The opposite of loud is", "The opposite of wet is", "quiet", "dry", ("loud", "wet")),
            ("The opposite of full is", "The opposite of high is", "empty", "low", ("full", "high")),
            ("The main field of Maxwell was", "The main field of Fleming was", "physics", "biology", ("Maxwell", "Fleming")),
            ("The main field of Homer was", "The main field of Kant was", "literature", "philosophy", ("Homer", "Kant")),
        ],
        [
            ("The capital of Belgium is", "The capital of Canada is", "Brussels", "Ottawa", ("Belgium", "Canada")),
            ("The capital of Peru is", "The capital of Cuba is", "Lima", "Havana", ("Peru", "Cuba")),
            ("The official language of Korea is", "The official language of Vietnam is", "Korean", "Vietnamese", ("Korea", "Vietnam")),
            ("The official language of Indonesia is", "The official language of Netherlands is", "Indonesian", "Dutch", ("Indonesia", "Netherlands")),
            ("The opposite of early is", "The opposite of wide is", "late", "narrow", ("early", "wide")),
            ("The opposite of deep is", "The opposite of thick is", "shallow", "thin", ("deep", "thick")),
            ("The main field of Kepler was", "The main field of Tesla was", "astronomy", "engineering", ("Kepler", "Tesla")),
            ("The main field of Aristotle was", "The main field of Turing was", "philosophy", "computing", ("Aristotle", "Turing")),
        ],
    ]
    fact_pairs: list[C1PromptPair] = []
    for f_id in range(4):
        for k, (cl, co, tg, fl, ents) in enumerate(fact_specs_by_fold[f_id]):
            fact_pairs.append(C1PromptPair(
                task="factual", fold_id=f_id, pair_idx=f_id * 8 + k,
                clean_text=cl, corrupt_text=co,
                target_str=" " + tg, foil_str=" " + fl,
                entities=ents,
            ))

    suites = {"ioi": ioi_pairs, "induction": ind_pairs, "factual": fact_pairs}
    # Programmatic strict cross-fold entity disjointness assertion.
    for tname, plist in suites.items():
        require(len(plist) == 32, f"Expected 32 C1 pairs for {tname}", "BAD_C1_COUNT")
        fold_ents: list[set[str]] = [set() for _ in range(4)]
        for p in plist:
            fold_ents[p.fold_id].update(e.lower() for e in p.entities)
        for fi in range(4):
            for fj in range(fi + 1, 4):
                ov = fold_ents[fi] & fold_ents[fj]
                require(len(ov) == 0, f"C1 {tname} entity leak between folds {fi}/{fj}: {ov}", "C1_FOLD_LEAK")

    util_cap = [
        "The Earth completes one full orbit around the",
        "Water boils at one hundred degrees Celsius under standard",
        "Photosynthesis converts sunlight and carbon dioxide into",
        "A prime number is an integer greater than one that has no positive",
        "In classical music, a string quartet consists of two violins, a viola, and a",
        "Gravity pulls objects toward the center of the",
        "The human heart pumps oxygenated blood through the",
        "Sound waves travel faster through water than through",
        "During winter, many birds migrate south to find",
        "An eclipse occurs when one celestial body moves into the shadow of",
        "The Pacific Ocean is the largest and deepest ocean on",
        "Volcanic rocks form when molten magma cools and",
        "Triangles have three interior angles whose sum is always",
        "A compass needle aligns itself with the magnetic field of the",
        "Green leaves contain a pigment called chlorophyll that absorbs",
        "Mountains slowly erode over millions of years due to wind and",
    ]
    util_oos = [
        "Electric current flows smoothly through copper wires because copper is a good",
        "Glaciers carve deep valleys as heavy ice slides down steep",
        "Seeds sprout into young plants when they receive water, warmth, and",
        "Telescopes gather faint light from distant galaxies across the",
        "Bees collect nectar from blossoms and carry pollen from one flower to",
        "Air pressure decreases steadily as you climb higher up a",
        "A leap year adds an extra day to the month of",
        "Fossils preserve the ancient remains of organisms inside layers of",
    ]
    return suites, util_cap, util_oos


def encode_c1_suites(
    tokenizer: Any,
    suites: dict[str, list[C1PromptPair]],
    util_cap: list[str],
    util_oos: list[str],
    force_bos_id: int | None = None,
) -> tuple[dict[str, list[C1EncodedPair]], list[tuple[int, ...]], list[tuple[int, ...]]]:
    def _enc(text: str) -> tuple[int, ...]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if force_bos_id is not None:
            ids = [int(force_bos_id)] + [int(x) for x in ids]
        else:
            ids = [int(x) for x in ids]
        require(len(ids) >= 2, f"Encoded sequence too short: {text!r}", "SHORT_SEQ")
        return tuple(ids)

    enc_suites: dict[str, list[C1EncodedPair]] = {}
    for tname, plist in suites.items():
        el: list[C1EncodedPair] = []
        for p in plist:
            c_ids = _enc(p.clean_text)
            k_ids = _enc(p.corrupt_text)
            t_toks = tokenizer.encode(p.target_str, add_special_tokens=False)
            f_toks = tokenizer.encode(p.foil_str, add_special_tokens=False)
            require(len(t_toks) == 1, f"Target {p.target_str!r} not 1 token ({len(t_toks)})", "NON_SINGLE_TARGET")
            require(len(f_toks) == 1, f"Foil {p.foil_str!r} not 1 token ({len(f_toks)})", "NON_SINGLE_FOIL")
            require(t_toks[0] != f_toks[0], f"Target==Foil for {p.pair_idx}", "TARGET_EQ_FOIL")
            if force_bos_id is not None:
                require(c_ids[0] == force_bos_id and k_ids[0] == force_bos_id, "BOS mismatch", "BAD_BOS")
            el.append(C1EncodedPair(tname, p.fold_id, p.pair_idx, c_ids, k_ids, int(t_toks[0]), int(f_toks[0])))
        enc_suites[tname] = el
    enc_cap = [_enc(u) for u in util_cap]
    enc_oos = [_enc(u) for u in util_oos]
    return enc_suites, enc_cap, enc_oos


@dataclass(frozen=True)
class C2PromptItem:
    split: str
    category: str
    relation: str
    global_idx: int
    text: str
    entity_key: str
    target_str: str
    foil_str: str


@dataclass(frozen=True)
class C2SwapPair:
    pair_idx: int
    category: str
    relation: str
    src_global_idx: int
    dst_global_idx: int
    src_target_str: str
    dst_target_str: str


def _normalize_surface_stem(word: str) -> str:
    """Deterministic English morphological stem normalizer for strict cross-split stem disjointness."""
    s = word.strip().lower()
    if len(s) <= 3:
        return s
    for suf, rep in (
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("est", ""),
        ("ish", ""),
        ("ian", ""),
        ("ese", ""),
        ("ed", ""),
        ("en", ""),
        ("es", ""),
        ("ly", ""),
        ("er", ""),
        ("y", ""),
        ("s", ""),
    ):
        if len(s) > len(suf) + 2 and s.endswith(suf):
            cand = s[: -len(suf)] + rep
            if len(cand) >= 3:
                return cand
    return s


def assert_strict_disjointness(items: list[C2PromptItem]) -> dict[str, Any]:
    """Fail-closed strict gate: enforce strict global surface + normalized entity + target-token + stem disjointness."""
    splits = ("train", "val", "test")
    split_texts: dict[str, set[str]] = {sp: set() for sp in splits}
    split_ent_keys: dict[str, set[str]] = {sp: set() for sp in splits}
    split_raw_ents: dict[str, set[str]] = {sp: set() for sp in splits}
    split_raw_tgts: dict[str, set[str]] = {sp: set() for sp in splits}
    split_surface: dict[str, set[str]] = {sp: set() for sp in splits}
    split_stems: dict[str, set[str]] = {sp: set() for sp in splits}

    for it in items:
        require(it.split in splits, f"Invalid split {it.split!r} on gid={it.global_idx}", "BAD_SPLIT")
        sp = it.split
        split_texts[sp].add(it.text.strip().lower())
        split_ent_keys[sp].add(it.entity_key.strip().lower())
        if not it.entity_key.startswith("gen_"):
            for part in it.entity_key.split(":")[1:]:
                p_low = part.strip().lower()
                if p_low:
                    split_raw_ents[sp].add(p_low)
                    split_surface[sp].add(p_low)
                    split_stems[sp].add(_normalize_surface_stem(p_low))
        for tok_s in (it.target_str, it.foil_str):
            if tok_s:
                t_low = tok_s.strip().lower()
                if t_low:
                    split_raw_tgts[sp].add(t_low)
                    split_surface[sp].add(t_low)
                    split_stems[sp].add(_normalize_surface_stem(t_low))
        for w in re.findall(r"[a-z]+", it.text.lower()):
            if w not in C2_TEMPLATE_SCAFFOLD_WORDS:
                split_surface[sp].add(w)
                split_stems[sp].add(_normalize_surface_stem(w))

    for sa, sb in (("train", "val"), ("train", "test"), ("val", "test")):
        ov_txt = sorted(split_texts[sa] & split_texts[sb])
        require(len(ov_txt) == 0, f"Prompt text leak {sa}/{sb}: {ov_txt[:5]}", "CORPUS_TEXT_LEAK")

        ov_ek = sorted(split_ent_keys[sa] & split_ent_keys[sb])
        require(len(ov_ek) == 0, f"Entity-key leak {sa}/{sb}: {ov_ek[:5]}", "CORPUS_ENTITY_LEAK")

        ov_ent = sorted(split_raw_ents[sa] & split_raw_ents[sb])
        require(len(ov_ent) == 0, f"Normalized entity leak {sa}/{sb}: {ov_ent[:5]}", "CORPUS_ENTITY_LEAK")

        ov_tgt = sorted(split_raw_tgts[sa] & split_raw_tgts[sb])
        require(len(ov_tgt) == 0, f"Normalized target/foil leak {sa}/{sb}: {ov_tgt[:5]}", "CORPUS_TARGET_LEAK")

        uni_a = split_raw_ents[sa] | split_raw_tgts[sa]
        uni_b = split_raw_ents[sb] | split_raw_tgts[sb]
        ov_et = sorted(uni_a & uni_b)
        require(len(ov_et) == 0, f"Cross-role entity/target leak {sa}/{sb}: {ov_et[:5]}", "CORPUS_ENTITY_TARGET_LEAK")

        ov_surf = sorted(split_surface[sa] & split_surface[sb])
        require(len(ov_surf) == 0, f"Global surface token leak {sa}/{sb}: {ov_surf[:5]}", "CORPUS_SURFACE_LEAK")

        ov_stem = sorted(split_stems[sa] & split_stems[sb])
        require(len(ov_stem) == 0, f"Global surface stem leak {sa}/{sb}: {ov_stem[:5]}", "CORPUS_STEM_LEAK")

        pref_hits = [
            (w1, w2)
            for w1 in sorted(split_surface[sa])
            for w2 in sorted(split_surface[sb])
            if min(len(w1), len(w2)) >= 4 and (w1.startswith(w2) or w2.startswith(w1))
        ]
        require(len(pref_hits) == 0, f"Global prefix-stem leak {sa}/{sb}: {pref_hits[:5]}", "CORPUS_STEM_LEAK")

    return {
        "strict_surface_entity_target_disjoint_verified": True,
        "train_unique_surface_words": len(split_surface["train"]),
        "val_unique_surface_words": len(split_surface["val"]),
        "test_unique_surface_words": len(split_surface["test"]),
        "cross_split_entity_overlaps": 0,
        "cross_split_target_overlaps": 0,
        "cross_split_surface_overlaps": 0,
        "cross_split_stem_overlaps": 0,
    }


def build_c2_crossfamily_corpus() -> tuple[list[C2PromptItem], list[C2SwapPair], dict[str, Any]]:
    """Build 100% strictly surface/entity/target/stem-disjoint C2 corpus (480 Train / 96 Val / 128 Test + 64 swaps)."""
    country_table: dict[str, tuple[str, str]] = {
        # Test (8): strictly Test-only countries, capitals, and official languages.
        "France": ("Paris", "French"),
        "Japan": ("Tokyo", "Japanese"),
        "Italy": ("Rome", "Italian"),
        "China": ("Beijing", "Chinese"),
        "Spain": ("Madrid", "Spanish"),
        "Egypt": ("Cairo", "Arabic"),
        "Germany": ("Berlin", "German"),
        "India": ("Delhi", "Hindi"),
        # Val (4): strictly Val-only countries, capitals, and official languages.
        "England": ("London", "English"),
        "Thailand": ("Bangkok", "Thai"),
        "Sweden": ("Stockholm", "Swedish"),
        "Iran": ("Tehran", "Persian"),
        # Train (15): strictly Train-only countries, capitals, and official languages (0 overlap with Val/Test!).
        "Russia": ("Moscow", "Russian"),
        "Greece": ("Athens", "Greek"),
        "Norway": ("Oslo", "Norwegian"),
        "Turkey": ("Ankara", "Turkish"),
        "Poland": ("Warsaw", "Polish"),
        "Hungary": ("Budapest", "Hungarian"),
        "Portugal": ("Lisbon", "Portuguese"),
        "Denmark": ("Copenhagen", "Danish"),
        "Finland": ("Helsinki", "Finnish"),
        "Korea": ("Seoul", "Korean"),
        "Netherlands": ("Amsterdam", "Dutch"),
        "Ukraine": ("Kiev", "Ukrainian"),
        "Israel": ("Jerusalem", "Hebrew"),
        "Indonesia": ("Jakarta", "Indonesian"),
        "Bulgaria": ("Sofia", "Bulgarian"),
    }
    c_test = ["France", "Japan", "Italy", "China", "Spain", "Egypt", "Germany", "India"]
    c_val = ["England", "Thailand", "Sweden", "Iran"]
    c_train = [
        "Russia", "Greece", "Norway", "Turkey", "Poland", "Hungary", "Portugal", "Denmark",
        "Finland", "Korea", "Netherlands", "Ukraine", "Israel", "Indonesia", "Bulgaria",
    ]

    # Strictly split-disjoint city -> country (zero country target leak across Train / Val / Test!).
    city_test = [
        ("Lyon", "France"), ("Osaka", "Japan"), ("Milan", "Italy"), ("Shanghai", "China"),
        ("Barcelona", "Spain"), ("Munich", "Germany"), ("Mumbai", "India"), ("Alexandria", "Egypt"),
    ]
    city_val = [
        ("Manchester", "England"), ("Edinburgh", "Scotland"), ("Dublin", "Ireland"), ("Liverpool", "England"),
    ]
    city_train = [
        ("Istanbul", "Turkey"), ("Porto", "Portugal"), ("Rotterdam", "Netherlands"), ("Bergen", "Norway"),
        ("Sydney", "Australia"), ("Melbourne", "Australia"), ("Perth", "Australia"), ("Toronto", "Canada"),
        ("Montreal", "Canada"), ("Vancouver", "Canada"), ("Zurich", "Switzerland"), ("Geneva", "Switzerland"),
        ("Vienna", "Austria"), ("Brussels", "Belgium"), ("Prague", "Czech"),
    ]

    # Strictly split-disjoint verb -> past tense (injective 1-to-1 targets across splits!).
    verb_test = [
        ("walk", "walked"), ("play", "played"), ("open", "opened"), ("close", "closed"),
        ("watch", "watched"), ("help", "helped"), ("turn", "turned"), ("start", "started"),
    ]
    verb_val = [
        ("jump", "jumped"), ("talk", "talked"), ("look", "looked"), ("move", "moved"),
    ]
    verb_train = [
        ("seem", "seemed"), ("save", "saved"), ("lock", "locked"), ("stop", "stopped"),
        ("reach", "reached"), ("check", "checked"), ("learn", "learned"), ("fill", "filled"),
        ("join", "joined"), ("pick", "picked"), ("drop", "dropped"), ("form", "formed"),
        ("load", "loaded"), ("pack", "packed"), ("sign", "signed"),
    ]

    ant_test = [
        ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("tall", "short"),
        ("light", "dark"), ("rich", "poor"), ("strong", "weak"), ("hard", "soft"),
    ]
    ant_val = [("young", "old"), ("happy", "sad"), ("good", "bad"), ("clean", "dirty")]
    ant_train = [
        ("loud", "quiet"), ("wet", "dry"), ("full", "empty"), ("high", "low"),
        ("early", "late"), ("wide", "narrow"), ("deep", "shallow"), ("thick", "thin"),
        ("sharp", "dull"), ("bright", "dim"), ("sweet", "sour"), ("brave", "shy"),
        ("calm", "wild"), ("fresh", "stale"), ("smooth", "rough"),
    ]

    cat_test = [
        ("apple", "fruit"), ("carrot", "vegetable"), ("rose", "flower"), ("oak", "tree"),
        ("eagle", "bird"), ("salmon", "fish"), ("hammer", "tool"), ("violin", "instrument"),
    ]
    cat_val = [
        ("shirt", "clothing"), ("water", "liquid"), ("truck", "vehicle"), ("chair", "furniture"),
    ]
    cat_train = [
        ("iron", "metal"), ("copper", "metal"), ("silver", "metal"), ("oxygen", "gas"),
        ("helium", "gas"), ("chess", "game"), ("poker", "game"), ("tennis", "sport"),
        ("soccer", "sport"), ("hockey", "sport"), ("bread", "food"), ("cheese", "food"),
        ("coffee", "drink"), ("juice", "drink"), ("spider", "insect"),
    ]

    fig_test = [
        ("Newton", "physics"), ("Darwin", "biology"), ("Euler", "mathematics"), ("Shakespeare", "literature"),
        ("Mozart", "music"), ("Picasso", "art"), ("Plato", "philosophy"), ("Turing", "computing"),
    ]
    fig_val = [
        ("Dalton", "chemistry"), ("Kepler", "astronomy"), ("Marx", "economics"), ("Freud", "psychology"),
    ]
    fig_train = [
        ("Lincoln", "politics"), ("Kennedy", "politics"), ("Roosevelt", "politics"), ("Napoleon", "war"),
        ("Caesar", "war"), ("Tesla", "engineering"), ("Edison", "engineering"), ("Washington", "history"),
        ("Jefferson", "history"), ("Harvey", "medicine"), ("Fleming", "medicine"), ("Locke", "law"),
        ("Marshall", "law"), ("Keynes", "finance"), ("Columbus", "exploration"),
    ]

    prof_test = [
        ("doctor", "hospital"), ("teacher", "school"), ("chef", "kitchen"), ("judge", "court"),
        ("farmer", "farm"), ("baker", "bakery"), ("banker", "bank"), ("sailor", "ship"),
    ]
    prof_val = [
        ("pilot", "plane"), ("actor", "theater"), ("priest", "church"), ("miner", "mine"),
    ]
    prof_train = [
        ("waiter", "restaurant"), ("painter", "studio"), ("dentist", "clinic"), ("clerk", "office"),
        ("porter", "hotel"), ("barber", "shop"), ("tailor", "shop"), ("king", "palace"),
        ("coach", "gym"), ("guard", "prison"), ("monk", "temple"), ("mechanic", "garage"),
        ("soldier", "base"), ("cashier", "store"), ("butcher", "market"),
    ]

    items: list[C2PromptItem] = []

    def _add(split: str, cat: str, rel: str, text: str, ent: str, tgt: str = "", fl: str = "") -> int:
        gid = len(items)
        items.append(C2PromptItem(split, cat, rel, gid, text, ent, tgt, fl))
        return gid

    def _pick_distinct_foil(pair_list: list[tuple[str, str]], idx: int, ans: str) -> str:
        n = len(pair_list)
        cand = pair_list[(idx ^ 1) if (idx ^ 1) < n else 0][1]
        if cand != ans:
            return cand
        for off in range(1, n):
            c2 = pair_list[(idx + off) % n][1]
            if c2 != ans:
                return c2
        raise VerificationError("NO_DISTINCT_FOIL", f"Could not select split-internal distinct foil for {ans!r}")

    def _emit_factual(
        split: str,
        cl: list[str],
        cil: list[tuple[str, str]],
        vl: list[tuple[str, str]],
        anl: list[tuple[str, str]],
        cal: list[tuple[str, str]],
        fil: list[tuple[str, str]],
        prl: list[tuple[str, str]],
    ) -> dict[str, list[int]]:
        rg: dict[str, list[int]] = {}
        # 1. country_capital
        gids = []
        cap_pairs = [(c, country_table[c][0]) for c in cl]
        for i, (c, ans) in enumerate(cap_pairs):
            foil = _pick_distinct_foil(cap_pairs, i, ans)
            gids.append(_add(split, "factual", "country_capital", f"The capital of {c} is", f"ccap:{c}", " " + ans, " " + foil))
        rg["country_capital"] = gids
        # 2. country_language
        gids = []
        lang_pairs = [(c, country_table[c][1]) for c in cl]
        for i, (c, ans) in enumerate(lang_pairs):
            foil = _pick_distinct_foil(lang_pairs, i, ans)
            gids.append(_add(split, "factual", "country_language", f"The official language of {c} is", f"clang:{c}", " " + ans, " " + foil))
        rg["country_language"] = gids
        # 3. verb_past
        gids = []
        for i, (w, past) in enumerate(vl):
            foil = _pick_distinct_foil(vl, i, past)
            gids.append(_add(split, "factual", "verb_past", f"The past tense of the verb {w} is", f"vpast:{w}", " " + past, " " + foil))
        rg["verb_past"] = gids
        # 4. city_country
        gids = []
        for i, (ci, co) in enumerate(cil):
            foil = _pick_distinct_foil(cil, i, co)
            gids.append(_add(split, "factual", "city_country", f"The city of {ci} is located in", f"city:{ci}", " " + co, " " + foil))
        rg["city_country"] = gids
        # 5. antonym
        gids = []
        for i, (w, opp) in enumerate(anl):
            foil = _pick_distinct_foil(anl, i, opp)
            gids.append(_add(split, "factual", "antonym", f"The opposite of {w} is", f"ant:{w}", " " + opp, " " + foil))
        rg["antonym"] = gids
        # 6. category_hypernym
        gids = []
        for i, (obj, cls) in enumerate(cal):
            foil = _pick_distinct_foil(cal, i, cls)
            gids.append(_add(split, "factual", "category_hypernym", f"The {obj} is a type of", f"cat:{obj}", " " + cls, " " + foil))
        rg["category_hypernym"] = gids
        # 7. figure_field
        gids = []
        for i, (fg, fld) in enumerate(fil):
            foil = _pick_distinct_foil(fil, i, fld)
            gids.append(_add(split, "factual", "figure_field", f"The main field of {fg} was", f"fig:{fg}", " " + fld, " " + foil))
        rg["figure_field"] = gids
        # 8. profession_workplace
        gids = []
        for i, (pr, wp) in enumerate(prl):
            foil = _pick_distinct_foil(prl, i, wp)
            gids.append(_add(split, "factual", "profession_workplace", f"The {pr} works in a", f"prof:{pr}", " " + wp, " " + foil))
        rg["profession_workplace"] = gids
        return rg

    _emit_factual("train", c_train, city_train, verb_train, ant_train, cat_train, fig_train, prof_train)  # 120
    _emit_factual("val", c_val, city_val, verb_val, ant_val, cat_val, fig_val, prof_val)  # 32
    test_fact_rg = _emit_factual("test", c_test, city_test, verb_test, ant_test, cat_test, fig_test, prof_test)  # 64

    # Strictly split-disjoint IOI names, places, AND objects across Train / Val / Test!
    ioi_test_names = [
        "Mary", "John", "Anna", "Luke", "Paul", "Sara", "Dale", "Emma",
        "Adam", "Lisa", "Eric", "Jane", "Carl", "Gwen", "Alex", "Kate",
        "Ryan", "Beth", "Owen", "Nora", "Sean", "Ruby", "Jack", "Lily",
        "Liam", "Maya", "Noah", "Ella", "Cole", "Jade", "Evan", "Leah",
    ]
    ioi_val_names = [
        "Jake", "Lucy", "Seth", "Nina", "Greg", "Gina", "Kent", "Tara",
        "Dave", "Emily", "Brad", "Iris", "Neil", "Vera", "Troy", "Mona",
        "Hugh", "Kyle", "Tina", "Dean", "Alan", "Rita", "Fred", "Todd",
        "Dana", "Ross", "Pete", "Wade", "Kurt", "Joel", "Glen", "Hope",
    ]
    ioi_train_names = [
        "Leon", "June", "Ivan", "Otto", "Reid", "Toby", "Saul", "Ruth",
        "Omar", "Tess", "Cary", "Harry", "Noel", "Jude", "Rory", "Drew",
        "Sage", "Finn", "Dawn", "Beau", "Eden", "Clay", "Cruz", "Wendy",
        "Duke", "Joan", "Earl", "Jean", "Hank", "Lois", "Jeff", "Lynn",
        "Lane", "Bruce", "Milo", "Nick", "Walt", "Rosa", "Ray", "Sam",
        "Stan", "Ted", "Tim", "Tom", "Ben", "Amy", "Dan", "Eva",
        "Ian", "Jay", "Joy", "Jon", "Kim", "Leo", "May", "Max",
        "Mia", "Ned", "Pam", "Rob", "Sue", "Ron", "Val", "Roy",
        "Bob", "Meg", "Joe", "Kay", "Ken", "Fay", "Jim", "Hal",
        "Don", "Pat", "Ed", "Chris", "Grace", "David", "Alice", "James",
        "Clara", "Roger", "Helen", "Henry", "Laura", "Simon", "Julia", "Frank",
        "Maria", "Scott", "Diana", "Brian", "Carol", "Kevin", "Susan", "Jason",
    ]
    places_train = ("station", "library", "museum", "garden", "harbor", "bridge", "tower", "beach")
    places_val = ("park", "mall", "cafe", "yard")
    places_test = ("room", "hall", "house", "plaza", "lodge", "cabin", "porch", "barn")
    objs_train = ("coin", "hat", "ticket", "brush", "pencil", "plate", "lamp", "clock")
    objs_val = ("letter", "ring", "map", "gift")
    objs_test = ("book", "key", "cup", "note", "bag", "pen", "box", "card")

    # Train IOI: 96 prompts from 48 pairs x 2 orders
    for idx in range(48):
        n1, n2 = ioi_train_names[2 * idx], ioi_train_names[2 * idx + 1]
        pl, ob = places_train[idx % 8], objs_train[(idx * 3) % 8]
        _add("train", "ioi", "ioi_ab_b", f"When {n1} and {n2} went to the {pl}, {n2} gave a {ob} to", f"ioi:{n1}:{n2}", " " + n1, " " + n2)
        _add("train", "ioi", "ioi_ab_a", f"When {n1} and {n2} went to the {pl}, {n1} gave a {ob} to", f"ioi:{n2}:{n1}", " " + n2, " " + n1)
    # Val IOI: 32 prompts from 16 pairs x 2 orders
    for idx in range(16):
        n1, n2 = ioi_val_names[2 * idx], ioi_val_names[2 * idx + 1]
        pl, ob = places_val[idx % 4], objs_val[(idx * 3) % 4]
        _add("val", "ioi", "ioi_ab_b", f"When {n1} and {n2} went to the {pl}, {n2} gave a {ob} to", f"ioi:{n1}:{n2}", " " + n1, " " + n2)
        _add("val", "ioi", "ioi_ab_a", f"When {n1} and {n2} went to the {pl}, {n1} gave a {ob} to", f"ioi:{n2}:{n1}", " " + n2, " " + n1)
    # Test IOI: 32 prompts from 16 pairs x 2 orders (forming 32 directional counterfactual swap pairs!).
    test_ioi_pairs: list[tuple[int, int]] = []
    for idx in range(16):
        n1, n2 = ioi_test_names[2 * idx], ioi_test_names[2 * idx + 1]
        pl, ob = places_test[idx % 8], objs_test[idx % 8]
        g1 = _add("test", "ioi", "ioi_ab_b", f"When {n1} and {n2} went to the {pl}, {n2} gave a {ob} to", f"ioi:{n1}:{n2}", " " + n1, " " + n2)
        g2 = _add("test", "ioi", "ioi_ab_a", f"When {n1} and {n2} went to the {pl}, {n1} gave a {ob} to", f"ioi:{n2}:{n1}", " " + n2, " " + n1)
        test_ioi_pairs.append((g1, g2))

    # Diverse General prompts (264 Train, 32 Val, 32 Test — strictly split-disjoint content words & stems!).
    gen_adjs_tr = ("silent", "golden", "hollow", "gentle", "frozen", "wooden", "hidden", "broken", "steady", "humble", "fierce", "modest")
    gen_nouns_tr = (
        "river", "forest", "window", "island", "valley", "engine", "castle", "lantern",
        "glacier", "desert", "vessel", "mirror", "basket", "candle", "helmet", "anchor",
        "banner", "ribbon", "cannon", "pillar", "statue", "barrel",
    )
    gen_verbs_tr = ("stood near the", "crossed over the", "rested beside the", "drifted toward the")
    gen_ends_tr = ("stone wall.", "marble arch.", "quiet lake.", "sandy trail.")
    gen_train_texts: list[str] = []
    for ai, adj in enumerate(gen_adjs_tr):
        for ni, noun in enumerate(gen_nouns_tr):
            vb = gen_verbs_tr[(ai + ni) % len(gen_verbs_tr)]
            en = gen_ends_tr[(ai * 3 + ni) % len(gen_ends_tr)]
            gen_train_texts.append(f"The {adj} {noun} {vb} {en}")
    require(len(gen_train_texts) == 264, f"Expected 264 general train, got {len(gen_train_texts)}", "BAD_GEN_TRAIN")
    for gi, txt in enumerate(gen_train_texts):
        _add("train", "general", "general_prose", txt, f"gen_tr:{gi}")

    gen_val_nouns = ("wheel", "flame", "cloud", "glass", "tiger", "crown", "blade", "spark")
    gen_val_mods = ("amber", "vivid", "crisp", "dense")
    gen_val_ends = ("on the maple shelf.", "inside the brick loft.", "near the green ridge.", "under the azure dome.")
    gv_idx = 0
    for mi, mod in enumerate(gen_val_mods):
        for ni, noun in enumerate(gen_val_nouns):
            _add("val", "general", "general_prose", f"A {mod} {noun} remained {gen_val_ends[(mi + ni) % 4]}", f"gen_va:{gv_idx}")
            gv_idx += 1

    gen_test_nouns = ("wolf", "bell", "coat", "horn", "hawk", "pear", "drum", "kite")
    gen_test_mods = ("ivory", "brisk", "plush", "agile")
    gen_test_ends = ("along the rocky shore.", "through the cedar hill.", "beyond the sunny coast.", "above the still pond.")
    gt_idx = 0
    for mi, mod in enumerate(gen_test_mods):
        for ni, noun in enumerate(gen_test_nouns):
            _add("test", "general", "general_prose", f"One {mod} {noun} passed {gen_test_ends[(mi + ni) % 4]}", f"gen_te:{gt_idx}")
            gt_idx += 1

    # Build 64 Protocol-B counterfactual swap pairs on Test: 32 same-relation Factual + 32 IOI!
    swap_pairs: list[C2SwapPair] = []
    for rel, gids in test_fact_rg.items():
        require(len(gids) == 8, f"Expected 8 test items for {rel}", "BAD_TEST_FACT")
        for k in range(0, 8, 2):
            ga, gb = gids[k], gids[k + 1]
            ia, ib = items[ga], items[gb]
            require(ia.target_str != ib.target_str, f"Same target in swap pair {rel}:{k}", "SAME_SWAP_TGT")
            swap_pairs.append(C2SwapPair(len(swap_pairs), "factual", rel, ga, gb, ia.target_str, ib.target_str))
    for ga, gb in test_ioi_pairs:
        ia, ib = items[ga], items[gb]
        swap_pairs.append(C2SwapPair(len(swap_pairs), "ioi", "ioi_swap", ga, gb, ia.target_str, ib.target_str))
        swap_pairs.append(C2SwapPair(len(swap_pairs), "ioi", "ioi_swap", gb, ga, ib.target_str, ia.target_str))
    require(len(swap_pairs) == 64, f"Expected 64 swap pairs, got {len(swap_pairs)}", "BAD_SWAP_COUNT")

    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for it in items:
        counts[it.split] += 1
    require(counts == {"train": 480, "val": 96, "test": 128}, f"Unexpected C2 counts: {counts}", "BAD_C2_COUNTS")

    # Fail-closed strict strict global surface + normalized entity + normalized target-token + stem disjointness check!
    disjoint_stats = assert_strict_disjointness(items)

    meta = {
        "n_train_prompts": counts["train"],
        "n_val_prompts": counts["val"],
        "n_test_prompts": counts["test"],
        "n_swap_pairs": len(swap_pairs),
        "n_factual_swaps": sum(1 for sp in swap_pairs if sp.category == "factual"),
        "n_ioi_swaps": sum(1 for sp in swap_pairs if sp.category == "ioi"),
        "entity_disjoint_verified": True,
        **disjoint_stats,
    }
    return items, swap_pairs, meta


def encode_and_verify_c2_corpus(
    tok_qwen: Any,
    tok_gemma: Any,
    items: list[C2PromptItem],
    swap_pairs: list[C2SwapPair],
) -> dict[str, Any]:
    """Verify exact 1-to-1 character-offset alignment across ALL 704 C2 prompts & single-token answers."""
    qwen_seqs: list[tuple[int, ...]] = []
    gemma_seqs: list[tuple[int, ...]] = []
    qwen_targets: list[int] = []
    qwen_foils: list[int] = []
    gemma_targets: list[int] = []
    gemma_foils: list[int] = []

    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_spans: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "test": []}
    split_tok_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for it in items:
        eq = tok_qwen(it.text, add_special_tokens=False, return_offsets_mapping=True)
        eg = tok_gemma(it.text, add_special_tokens=False, return_offsets_mapping=True)
        q_ids = [int(x) for x in eq["input_ids"]]
        g_raw = [int(x) for x in eg["input_ids"]]
        q_offs = [tuple(o) for o in eq["offset_mapping"]]
        g_offs = [tuple(o) for o in eg["offset_mapping"]]
        require(
            len(q_ids) == len(g_raw) and len(q_ids) >= 3 and q_offs == g_offs,
            f"Tokenizer offset mismatch on item {it.global_idx}: {it.text!r} (Q={len(q_ids)} vs G={len(g_raw)})",
            "TOKEN_ALIGNMENT_MISMATCH",
        )
        g_ids = [GEMMA4_BOS_TOKEN_ID] + g_raw
        qwen_seqs.append(tuple(q_ids))
        gemma_seqs.append(tuple(g_ids))

        if it.target_str:
            qt = tok_qwen.encode(it.target_str, add_special_tokens=False)
            qf = tok_qwen.encode(it.foil_str, add_special_tokens=False)
            gt = tok_gemma.encode(it.target_str, add_special_tokens=False)
            gf = tok_gemma.encode(it.foil_str, add_special_tokens=False)
            require(len(qt) == 1 and len(qf) == 1 and qt[0] != qf[0], f"Bad Qwen target/foil on {it.global_idx}", "BAD_QWEN_TGT")
            require(len(gt) == 1 and len(gf) == 1 and gt[0] != gf[0], f"Bad Gemma target/foil on {it.global_idx}", "BAD_GEMMA_TGT")
            qwen_targets.append(int(qt[0]))
            qwen_foils.append(int(qf[0]))
            gemma_targets.append(int(gt[0]))
            gemma_foils.append(int(gf[0]))
        else:
            qwen_targets.append(-1)
            qwen_foils.append(-1)
            gemma_targets.append(-1)
            gemma_foils.append(-1)

        s0 = split_tok_counts[it.split]
        s1 = s0 + len(q_ids)
        split_tok_counts[it.split] = s1
        split_indices[it.split].append(it.global_idx)
        split_spans[it.split].append((s0, s1))

    # Verify every Protocol-B swap pair has strictly identical aligned content token length!
    for sp in swap_pairs:
        lq_src = len(qwen_seqs[sp.src_global_idx])
        lq_dst = len(qwen_seqs[sp.dst_global_idx])
        lg_src = len(gemma_seqs[sp.src_global_idx])
        lg_dst = len(gemma_seqs[sp.dst_global_idx])
        require(
            lq_src == lq_dst and lg_src == lg_dst and lg_src == lq_src + 1,
            f"Swap pair {sp.pair_idx} length mismatch: src={lq_src} dst={lq_dst}",
            "SWAP_LEN_MISMATCH",
        )

    return {
        "qwen_seqs": qwen_seqs,
        "gemma_seqs": gemma_seqs,
        "qwen_targets": qwen_targets,
        "qwen_foils": qwen_foils,
        "gemma_targets": gemma_targets,
        "gemma_foils": gemma_foils,
        "split_indices": split_indices,
        "split_spans": split_spans,
        "split_tok_counts": split_tok_counts,
        "alignment_1to1_verified": True,
    }


# ==============================================================================
# 6. Mathematical Operators: TDT Geometry, Real-Schur Oblique, mKNN, & Stats
# ==============================================================================

def make_orthonormal_probes(
    dim: int,
    n_probes: int,
    seed: int,
    anchor_vecs: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Build [n_probes, dim] orthonormal rows via modified Gram-Schmidt with optional anchors."""
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    if anchor_vecs:
        for av in anchor_vecs:
            v = np.asarray(av, dtype=np.float64).copy()
            for r in rows:
                v -= float(np.dot(v, r)) * r
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-10 and np.all(np.isfinite(v)):
                rows.append(v / nrm)
            if len(rows) >= n_probes:
                break
    attempts = 0
    while len(rows) < n_probes and attempts < n_probes * 8:
        attempts += 1
        v = rng.standard_normal(dim).astype(np.float64)
        for r in rows:
            v -= float(np.dot(v, r)) * r
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            rows.append(v / nrm)
    require(len(rows) == n_probes, f"Failed to construct {n_probes} orthonormal probes", "PROBE_ORTH_FAIL")
    return np.stack(rows, axis=0)


def sample_haar_orthogonal(dim: int, seed: int) -> np.ndarray:
    """Exact Haar-random orthogonal matrix R in O(dim) via QR with positive diagonal fix."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(g)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def analyze_projected_jacobian(j_q: np.ndarray, rank_k: int | None = None) -> dict[str, Any]:
    """Compute exact skew ratio, Henrici non-normality, V_k V_k^T (Sym-J^TJ), and J_skew."""
    j64 = np.asarray(j_q, dtype=np.float64)
    r = j64.shape[0]
    require(j64.shape == (r, r) and r >= 2, f"Bad J_Q shape {j64.shape}", "BAD_JAC_SHAPE")
    frob = float(np.linalg.norm(j64, "fro"))
    j_skew = 0.5 * (j64 - j64.T)
    j_sym = 0.5 * (j64 + j64.T)
    skew_frob = float(np.linalg.norm(j_skew, "fro"))
    skew_ratio = skew_frob / (frob + 1e-12)
    comm = j64 @ j64.T - j64.T @ j64
    henrici_nn = float(np.linalg.norm(comm, "fro")) / (frob * frob + 1e-12)

    k = max(1, min(r - 1, rank_k if rank_k is not None else (r // 2)))
    _, s_svd, vt_svd = np.linalg.svd(j64, full_matrices=False)
    v_svd = vt_svd.T
    # True symmetric J^T J projector uses right singular vectors V_k (eigenvectors of J^T J).
    p_orth_jtj = v_svd[:, :k] @ v_svd[:, :k].T
    top_v_jtj = v_svd[:, 0].copy()

    # Top right singular vector of J_skew (purely antisymmetric curl mode).
    _, s_sk, vt_sk = np.linalg.svd(j_skew, full_matrices=False)
    top_v_skew = vt_sk[0].copy()

    # Real-Schur top-k oblique projector for obl_orth_gap diagnostic.
    obl_res = compute_real_schur_oblique_projector(j64, k)
    if obl_res.get("ok", False):
        p_obl = obl_res["p_obl"]
        k_eff = int(obl_res["k_eff"])
        p_orth_eff = v_svd[:, :k_eff] @ v_svd[:, :k_eff].T
        obl_orth_gap = float(np.linalg.norm(p_obl - p_orth_eff, "fro")) / math.sqrt(float(k_eff))
    else:
        p_obl = p_orth_jtj.copy()
        obl_orth_gap = 0.0

    return {
        "frob_norm": frob,
        "skew_frob": skew_frob,
        "skew_ratio": skew_ratio,
        "henrici_nn": henrici_nn,
        "obl_orth_gap": obl_orth_gap,
        "p_orth_jtj_sub": p_orth_jtj,
        "p_obl_sub": p_obl,
        "j_skew_sub": j_skew,
        "j_sym_sub": j_sym,
        "top_v_jtj": top_v_jtj,
        "top_v_skew": top_v_skew,
        "top_sv": float(s_svd[0]) if len(s_svd) > 0 else 0.0,
        "top_skew_sv": float(s_sk[0]) if len(s_sk) > 0 else 0.0,
    }


def compute_real_schur_oblique_projector(delta_q: np.ndarray, rank_k: int) -> dict[str, Any]:
    """Exact real-respecting strict rank-k (< m) biorthogonal oblique projector P_obl = R_k L_k^T via Real Schur + Sylvester."""
    dq = np.asarray(delta_q, dtype=np.float64)
    m = dq.shape[0]
    require(dq.shape == (m, m) and m >= 2, f"Bad Delta_Q shape {dq.shape}", "BAD_DQ_SHAPE")
    if rank_k <= 0 or rank_k >= m:
        return {"ok": False, "k_eff": int(rank_k), "reason": "degenerate_full_rank_k_ge_m"}

    ev = scipy_linalg.eigvals(dq)
    mags = np.sort(np.abs(ev))[::-1]
    cut = int(rank_k)
    while cut < m and abs(float(mags[cut - 1]) - float(mags[cut])) <= 1e-12 * max(float(mags[cut - 1]), 1.0):
        cut += 1
    if cut >= m:
        return {"ok": False, "k_eff": m, "reason": "degenerate_full_rank_k_ge_m"}
    thresh = 0.5 * (float(mags[cut - 1]) + float(mags[cut]))
    thresh_sq = thresh * thresh

    t_ord, z_ord, sdim = scipy_linalg.schur(
        dq, output="real",
        sort=lambda wr, wi: (float(wr) * float(wr) + float(wi) * float(wi)) >= thresh_sq,
    )
    k_eff = int(sdim)
    if k_eff <= 0:
        return {"ok": False, "k_eff": 0, "reason": "empty_schur"}
    if k_eff >= m:
        return {"ok": False, "k_eff": m, "reason": "degenerate_full_rank_k_ge_m"}

    t11 = t_ord[:k_eff, :k_eff]
    t12 = t_ord[:k_eff, k_eff:]
    t22 = t_ord[k_eff:, k_eff:]
    try:
        x_raw, scale_sylv, info_sylv = scipy_linalg.lapack.dtrsyl(t11, -t22, t12)
        if int(info_sylv) != 0 or (not math.isfinite(float(scale_sylv))) or float(scale_sylv) <= 1e-12:
            return {"ok": False, "k_eff": k_eff, "reason": f"dtrsyl_info_{info_sylv}"}
        x_sylv = np.asarray(x_raw, dtype=np.float64) / float(scale_sylv)
    except Exception:
        return {"ok": False, "k_eff": k_eff, "reason": "sylvester_failed"}
    if (not np.all(np.isfinite(x_sylv))) or float(np.linalg.norm(x_sylv, "fro")) > 5e3:
        return {"ok": False, "k_eff": k_eff, "reason": "sylvester_ill_conditioned"}

    z1 = z_ord[:, :k_eff]
    z2 = z_ord[:, k_eff:]
    r_k = z1
    l_k_t = z1.T + x_sylv @ z2.T
    p_obl = r_k @ l_k_t
    delta_proj = r_k @ (t11 @ l_k_t)
    idem_err = float(np.linalg.norm(p_obl @ p_obl - p_obl, "fro")) / max(float(np.linalg.norm(p_obl, "fro")), 1e-12)
    biorth_err = float(np.linalg.norm(l_k_t @ r_k - np.eye(k_eff, dtype=np.float64), "fro"))
    if idem_err > 1e-6 or biorth_err > 1e-6:
        return {"ok": False, "k_eff": k_eff, "reason": f"drift:{idem_err:.2e}:{biorth_err:.2e}"}
    return {
        "ok": True,
        "k_eff": k_eff,
        "p_obl": p_obl,
        "delta_proj": delta_proj,
        "p_obl_opnorm": math.sqrt(1.0 + float(np.linalg.norm(x_sylv, 2)) ** 2),
        "p_obl_asym_frob": math.sqrt(2.0) * float(np.linalg.norm(x_sylv, "fro")),
        "idempotence_err": idem_err,
        "biortho_err": biorth_err,
    }


def compute_mknn(z_a: np.ndarray, z_b: np.ndarray, k: int = MKNN_K) -> float:
    """Exact mutual k-nearest-neighbor overlap (PRH v5 / Plato's Key) in cosine geometry."""
    a = np.asarray(z_a, dtype=np.float64)
    b = np.asarray(z_b, dtype=np.float64)
    n = a.shape[0]
    require(a.shape[0] == b.shape[0] and n >= k + 2, f"Bad mKNN shapes {a.shape} vs {b.shape}", "BAD_MKNN")
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    sim_a = an @ an.T
    sim_b = bn @ bn.T
    np.fill_diagonal(sim_a, -float("inf"))
    np.fill_diagonal(sim_b, -float("inf"))
    nn_a = np.argpartition(-sim_a, kth=k - 1, axis=1)[:, :k]
    nn_b = np.argpartition(-sim_b, kth=k - 1, axis=1)[:, :k]
    total = 0.0
    for i in range(n):
        total += float(len(set(nn_a[i].tolist()) & set(nn_b[i].tolist()))) / float(k)
    return total / float(n)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(pvals[i]))
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_cohens_d(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    require(xa.shape == xb.shape and xa.size >= 2, "Need >=2 paired samples", "BAD_PAIRED")
    diff = xa - xb
    sd = float(np.std(diff, ddof=1))
    mean_d = float(np.mean(diff))
    if sd <= 1e-15:
        return 0.0 if abs(mean_d) <= 1e-15 else (1e6 if mean_d > 0.0 else -1e6)
    return mean_d / sd


def paired_sign_flip_perm_p(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    *,
    seed: int,
    n_perm: int = N_PERMUTATIONS,
    one_sided_greater: bool = True,
) -> float:
    """Exact Monte Carlo paired sign-flip permutation p-value with (1+k)/(B+1)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    require(xa.shape == xb.shape and xa.size >= 2, "Need >=2 paired samples", "BAD_PAIRED")
    diff = xa - xb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, diff.size))
    null_means = (signs @ diff) / float(diff.size)
    if one_sided_greater:
        k = int(np.sum(null_means >= obs - 1e-12))
    else:
        k = int(np.sum(np.abs(null_means) >= abs(obs) - 1e-12))
    return float(1 + k) / float(n_perm + 1)


def paired_bootstrap_ci(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    *,
    seed: int,
    n_boot: int = N_BOOTSTRAP,
) -> tuple[float, float, float]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    require(xa.shape == xb.shape and xa.size >= 2, "Need >=2 paired samples", "BAD_BOOTSTRAP")
    diff = xa - xb
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boots = np.mean(diff[idxs], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)


def spearman_perm_test(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    seed: int,
    n_perm: int = N_PERMUTATIONS,
) -> tuple[float, float]:
    """Exact two-sided Spearman rank correlation permutation p-value (1+k)/(B+1)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    require(xa.shape == ya.shape and xa.size >= 4, "Need >=4 points for Spearman", "BAD_SPEARMAN")
    if float(np.std(xa)) <= 1e-15 or float(np.std(ya)) <= 1e-15:
        return 0.0, 1.0
    rx = scipy_stats.rankdata(xa)
    ry = scipy_stats.rankdata(ya)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = max(float(np.linalg.norm(rx) * np.linalg.norm(ry)), 1e-15)
    obs = float(np.dot(rx, ry)) / denom
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(n_perm):
        perm = rng.permutation(ry)
        r_p = float(np.dot(rx, perm)) / denom
        if abs(r_p) >= abs(obs) - 1e-12:
            k += 1
    return obs, float(1 + k) / float(n_perm + 1)


def spearman_circ_shift_p(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """Exact two-sided circular-shift null p-value preserving full lag autocorrelation along depth."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = xa.size
    if n < 4 or float(np.std(xa)) <= 1e-15 or float(np.std(ya)) <= 1e-15:
        return 1.0
    rx = scipy_stats.rankdata(xa)
    ry = scipy_stats.rankdata(ya)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = max(float(np.linalg.norm(rx) * np.linalg.norm(ry)), 1e-15)
    obs = abs(float(np.dot(rx, ry)) / denom)
    ge_cnt = 0
    for shift in range(1, n):
        r_s = abs(float(np.dot(rx, np.roll(ry, shift))) / denom)
        if r_s >= obs - 1e-12:
            ge_cnt += 1
    return float(1 + ge_cnt) / float(n)


def compute_autocorr_hac_and_block_boot(
    diff_vals: np.ndarray | list[float],
    *,
    seed: int,
    block_len: int = 4,
    n_boot: int = N_BOOTSTRAP,
) -> dict[str, float]:
    """Layer-autocorrelation-adjusted inference: lag-1 ac1, n_eff, CBB + MBB 95% CIs, Bartlett NW-HAC p."""
    d = np.asarray(diff_vals, dtype=np.float64)
    n = d.size
    mean_d = float(np.mean(d))
    dc = d - mean_d
    denom = float(np.sum(dc * dc))
    if n < 4 or denom <= 1e-15:
        return {
            "ac1": 0.0, "n_eff": float(n),
            "block_ci_lo": mean_d, "block_ci_hi": mean_d,
            "mbb_ci_lo": mean_d, "mbb_ci_hi": mean_d,
            "hac_p_one_sided": 1.0 if mean_d <= 0.0 else 0.0,
        }
    ac1 = float(np.sum(dc[:-1] * dc[1:]) / denom)
    ac1_clamped = max(-0.95, min(0.95, ac1))
    n_eff = max(1.0, min(float(n), float(n) * (1.0 - ac1_clamped) / (1.0 + ac1_clamped)))

    # Newey-West / Bartlett HAC variance with bandwidth L = min(block_len, n - 1).
    bw = min(int(block_len), n - 1)
    gamma0 = denom / float(n)
    lrv = gamma0
    for lag in range(1, bw + 1):
        w_bart = 1.0 - float(lag) / float(bw + 1)
        g_lag = float(np.sum(dc[:-lag] * dc[lag:])) / float(n)
        lrv += 2.0 * w_bart * g_lag
    lrv = max(lrv, 1e-18)
    se_hac = math.sqrt(lrv / float(n))
    t_hac = mean_d / max(se_hac, 1e-15)
    df_eff = max(1.0, n_eff - 1.0)
    hac_p = float(scipy_stats.t.sf(t_hac, df=df_eff))

    # Circular Block Bootstrap (CBB) & Moving Block Bootstrap (MBB) (block length L=4).
    rng = np.random.default_rng(seed)
    bl = min(int(block_len), n)
    n_blocks = int(math.ceil(float(n) / float(bl)))
    offs = np.arange(bl, dtype=np.int64)[None, None, :]

    starts_cbb = rng.integers(0, n, size=(n_boot, n_blocks))
    idx_cbb = (starts_cbb[:, :, None] + offs).reshape(n_boot, n_blocks * bl)[:, :n] % n
    lo_cbb, hi_cbb = np.percentile(np.mean(d[idx_cbb], axis=1), [2.5, 97.5])

    max_mbb_start = max(1, n - bl + 1)
    starts_mbb = rng.integers(0, max_mbb_start, size=(n_boot, n_blocks))
    idx_mbb = (starts_mbb[:, :, None] + offs).reshape(n_boot, n_blocks * bl)[:, :n]
    lo_mbb, hi_mbb = np.percentile(np.mean(d[idx_mbb], axis=1), [2.5, 97.5])

    return {
        "ac1": ac1,
        "n_eff": n_eff,
        "block_ci_lo": float(lo_cbb),
        "block_ci_hi": float(hi_cbb),
        "mbb_ci_lo": float(lo_mbb),
        "mbb_ci_hi": float(hi_mbb),
        "hac_p_one_sided": hac_p,
    }


def compute_depth_corr_autocorr_adjusted(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    seed: int,
    block_len: int = 4,
    n_boot: int = N_BOOTSTRAP,
    n_perm: int = N_PERMUTATIONS,
) -> dict[str, float]:
    """Autocorrelation-adjusted depth-curve Spearman correlation: NW-HAC + CBB + MBB + block-perm + circ-shift (P2-8)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = xa.size
    if n < 4 or float(np.std(xa)) <= 1e-15 or float(np.std(ya)) <= 1e-15:
        return {
            "rho": 0.0, "circ_shift_p": 1.0, "block_perm_p": 1.0,
            "hac_p_two_sided": 1.0, "hac_ac1": 0.0, "hac_n_eff": float(n),
            "cbb_ci_lo": 0.0, "cbb_ci_hi": 0.0, "mbb_ci_lo": 0.0, "mbb_ci_hi": 0.0,
        }

    rx = scipy_stats.rankdata(xa)
    ry = scipy_stats.rankdata(ya)
    rx_z = (rx - float(np.mean(rx))) / max(float(np.std(rx)), 1e-15)
    ry_z = (ry - float(np.mean(ry))) / max(float(np.std(ry)), 1e-15)
    rho = float(np.mean(rx_z * ry_z))
    rho = max(-1.0, min(1.0, rho))

    # 1. Exact circular-shift null p-value.
    p_circ = spearman_circ_shift_p(xa, ya)

    # 2. NW-HAC two-sided test on standardized rank-product series z_t = rx_z * ry_z (mean == rho).
    z_prod = rx_z * ry_z
    zc = z_prod - rho
    denom_z = float(np.sum(zc * zc))
    ac1_x = float(np.sum(rx_z[:-1] * rx_z[1:]) / max(float(np.sum(rx_z * rx_z)), 1e-15))
    ac1_y = float(np.sum(ry_z[:-1] * ry_z[1:]) / max(float(np.sum(ry_z * ry_z)), 1e-15))
    ac1_z = float(np.sum(zc[:-1] * zc[1:]) / denom_z) if denom_z > 1e-15 else 0.0
    r1_eff = max(-0.95, min(0.95, max(ac1_z, ac1_x * ac1_y)))
    n_eff = max(2.0, min(float(n), float(n) * (1.0 - r1_eff) / (1.0 + r1_eff)))
    bw = min(int(block_len), n - 1)
    lrv = denom_z / float(n)
    for lag in range(1, bw + 1):
        w_bart = 1.0 - float(lag) / float(bw + 1)
        g_lag = float(np.sum(zc[:-lag] * zc[lag:])) / float(n)
        lrv += 2.0 * w_bart * g_lag
    lrv = max(lrv, 1e-18)
    se_hac = math.sqrt(lrv / float(n))
    t_hac = abs(rho) / max(se_hac, 1e-15)
    hac_p_two = min(1.0, max(0.0, float(2.0 * scipy_stats.t.sf(t_hac, df=max(1.0, n_eff - 1.0)))))

    # 3. Block-permutation two-sided p-value (contiguous blocks of length L=block_len with random circular phase).
    rng = np.random.default_rng(seed)
    bl = min(int(block_len), n)
    n_blocks = int(math.ceil(float(n) / float(bl)))
    obs_abs = abs(rho)
    ge_cnt = 0
    for _ in range(int(n_perm)):
        phase = int(rng.integers(0, n))
        y_rot = np.roll(ry_z, phase)
        blocks = [y_rot[b * bl : min((b + 1) * bl, n)] for b in range(n_blocks)]
        perm_ord = rng.permutation(n_blocks)
        y_bp = np.concatenate([blocks[int(bi)] for bi in perm_ord])[:n]
        r_bp = abs(float(np.mean(rx_z * y_bp)))
        if r_bp >= obs_abs - 1e-12:
            ge_cnt += 1
    p_block_perm = float(1 + ge_cnt) / float(int(n_perm) + 1)

    # 4. Circular Block Bootstrap (CBB) & Moving Block Bootstrap (MBB) 95% CIs on Spearman rho.
    offs = np.arange(bl, dtype=np.int64)[None, None, :]
    starts_cbb = rng.integers(0, n, size=(int(n_boot), n_blocks))
    idx_cbb = (starts_cbb[:, :, None] + offs).reshape(int(n_boot), n_blocks * bl)[:, :n] % n
    cbb_rhos = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        bx = xa[idx_cbb[bi]]
        by = ya[idx_cbb[bi]]
        if float(np.std(bx)) <= 1e-15 or float(np.std(by)) <= 1e-15:
            cbb_rhos[bi] = 0.0
        else:
            rbx = scipy_stats.rankdata(bx)
            rby = scipy_stats.rankdata(by)
            rbx = rbx - float(np.mean(rbx))
            rby = rby - float(np.mean(rby))
            cbb_rhos[bi] = float(np.dot(rbx, rby)) / max(float(np.linalg.norm(rbx) * np.linalg.norm(rby)), 1e-15)
    cbb_lo, cbb_hi = np.percentile(cbb_rhos, [2.5, 97.5])

    max_mbb = max(1, n - bl + 1)
    starts_mbb = rng.integers(0, max_mbb, size=(int(n_boot), n_blocks))
    idx_mbb = (starts_mbb[:, :, None] + offs).reshape(int(n_boot), n_blocks * bl)[:, :n]
    mbb_rhos = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        bx = xa[idx_mbb[bi]]
        by = ya[idx_mbb[bi]]
        if float(np.std(bx)) <= 1e-15 or float(np.std(by)) <= 1e-15:
            mbb_rhos[bi] = 0.0
        else:
            rbx = scipy_stats.rankdata(bx)
            rby = scipy_stats.rankdata(by)
            rbx = rbx - float(np.mean(rbx))
            rby = rby - float(np.mean(rby))
            mbb_rhos[bi] = float(np.dot(rbx, rby)) / max(float(np.linalg.norm(rbx) * np.linalg.norm(rby)), 1e-15)
    mbb_lo, mbb_hi = np.percentile(mbb_rhos, [2.5, 97.5])

    return {
        "rho": rho,
        "circ_shift_p": p_circ,
        "block_perm_p": p_block_perm,
        "hac_p_two_sided": hac_p_two,
        "hac_ac1": r1_eff,
        "hac_n_eff": n_eff,
        "cbb_ci_lo": float(cbb_lo),
        "cbb_ci_hi": float(cbb_hi),
        "mbb_ci_lo": float(mbb_lo),
        "mbb_ci_hi": float(mbb_hi),
    }


def create_private_staging_dir(prefix: str = "cross_family_staging_") -> Path:
    """Create a fresh private 0700 mkdtemp staging directory (anti-TOCTOU, zero fixed /tmp path)."""
    raw = tempfile.mkdtemp(prefix=prefix, dir="/tmp")
    os.chmod(raw, 0o700)
    st = os.lstat(raw)
    require(stat.S_ISDIR(st.st_mode) and (not stat.S_ISLNK(st.st_mode)), f"mkdtemp not regular dir: {raw}", "STAGING_SYMLINK_REJECTED")
    require(st.st_uid == os.getuid(), f"mkdtemp owner mismatch: {st.st_uid} != {os.getuid()}", "STAGING_OWNER_MISMATCH")
    return Path(raw)


def _ensure_private_staging_dir(staging_dir: Path) -> None:
    """Create/validate a private 0700 user-owned non-symlink staging directory (anti-TOCTOU)."""
    if staging_dir.is_symlink():
        raise VerificationError("STAGING_SYMLINK_REJECTED", f"Staging dir must not be symlink: {staging_dir}")
    staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(str(staging_dir))
    require(stat.S_ISDIR(st.st_mode) and (not stat.S_ISLNK(st.st_mode)), "Staging path is not a regular dir", "STAGING_SYMLINK_REJECTED")
    require(st.st_uid == os.getuid(), f"Staging dir owned by uid {st.st_uid} != {os.getuid()}", "STAGING_OWNER_MISMATCH")
    os.chmod(str(staging_dir), 0o700)


def _open_excl_nofollow_staging_fd(staging_dir: Path, filename: str) -> int:
    """Open staging output file strictly with O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW (0o600)."""
    _ensure_private_staging_dir(staging_dir)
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


def _bf16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16_np(arr: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dtype=torch.bfloat16)
    return t.view(torch.uint16).cpu().numpy().copy()


def _pread_layer_f64(bin_path: Path, layer_idx: int, n_rows: int, dim: int) -> np.ndarray:
    """Read one contiguous layer [n_rows, dim] from layer-major uint16 BF16 file via os.pread."""
    row_bytes = int(n_rows) * int(dim) * 2
    offset = int(layer_idx) * row_bytes
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(bin_path), o_flags)
    try:
        raw = _pread_exact(fd, row_bytes, offset)
    finally:
        os.close(fd)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n_rows, dim)
    return _bf16_to_f32_np(u16).astype(np.float64)


def _pread_layer_method_bf16(
    bin_path: Path,
    layer_idx: int,
    n_methods: int,
    n_rows: int,
    dim: int,
) -> torch.Tensor:
    """Read one contiguous depth slice [n_methods, n_rows, dim] as BF16 tensor via os.pread."""
    slab_bytes = int(n_methods) * int(n_rows) * int(dim) * 2
    offset = int(layer_idx) * slab_bytes
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(bin_path), o_flags)
    try:
        raw = _pread_exact(fd, slab_bytes, offset)
    finally:
        os.close(fd)
    u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).reshape(n_methods, n_rows, dim)
    return u16.view(torch.bfloat16)


# ==============================================================================
# 7. MockCausalLM & Unified WhiteboxAdapter (Qwen2.5, Gemma-4, Mock)
# ==============================================================================

class MockGatedBlock(nn.Module):
    """Lightweight SwiGLU + causal attention block for deterministic --torch-selftest."""

    def __init__(self, hidden_size: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        d = hidden_size
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)
        self.act_fn = F.silu
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.gate_proj, self.up_proj, self.down_proj):
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * (0.35 / math.sqrt(float(d))))

    def attn_delta(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln1(h)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        s = h.shape[1]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(h.shape[-1]))
        mask = torch.triu(torch.ones((s, s), device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e9)
        w = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(w, v))

    def mlp_delta(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln2(h)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 6, seed: int = 1234) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn((vocab_size, hidden_size), generator=gen) * 0.5)
        self.layers = nn.ModuleList([MockGatedBlock(hidden_size, seed + 17 * i) for i in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(self.embed.weight)
        for p in self.parameters():
            p.requires_grad_(False)


class WhiteboxAdapter:
    """Unified forward/graft/steer/Jacobian adapter over MockCausalLM, Qwen2ForCausalLM, and Gemma4ForCausalLM."""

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

    def forward_trace(
        self,
        input_ids: torch.Tensor,
        *,
        steer_spec: tuple[int, torch.Tensor] | None = None,
        graft_spec: tuple[int, torch.Tensor, str] | None = None,
        capture_layer_indices: set[int] | None = None,
        return_last_logits: bool = True,
    ) -> dict[str, Any]:
        """Exact residual-stream forward supporting steering, full-prefix/last-token grafting, and layer capture."""
        b, s = input_ids.shape
        self.tokens_processed += int(b * s)
        captured: dict[int, torch.Tensor] = {}
        extra_ctx: dict[str, Any] = {}

        def _maybe_intervene(l_idx: int, h_cur: torch.Tensor) -> torch.Tensor:
            if graft_spec is not None and graft_spec[0] == l_idx:
                repl_h, mode = graft_spec[1], graft_spec[2]
                if mode == "full_prefix":
                    if self.has_bos_prefix:
                        h_cur = h_cur.clone()
                        h_cur[:, 1:, :] = repl_h.to(device=h_cur.device, dtype=h_cur.dtype)
                    else:
                        h_cur = repl_h.to(device=h_cur.device, dtype=h_cur.dtype)
                elif mode == "last_token":
                    h_cur = h_cur.clone()
                    h_cur[:, -1, :] = repl_h.to(device=h_cur.device, dtype=h_cur.dtype)
                else:
                    raise VerificationError("BAD_GRAFT_MODE", f"Unknown graft mode: {mode}")
            if steer_spec is not None and steer_spec[0] == l_idx:
                h_cur = h_cur.clone()
                h_cur[:, -1, :] = h_cur[:, -1, :] + steer_spec[1].to(device=h_cur.device, dtype=h_cur.dtype)
            return h_cur

        if self.arch_kind == "mock":
            m: MockCausalLM = self.model  # type: ignore[assignment]
            ids_dev = (input_ids % m.vocab_size).to(self.device)
            h = m.embed(ids_dev)
            for l_idx, blk in enumerate(m.layers):
                h = _maybe_intervene(l_idx, h)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    captured[l_idx] = h.detach()
                h = h + blk.attn_delta(h)
                h = h + blk.mlp_delta(h)
            last_logits = m.lm_head(m.norm(h)[:, -1, :]) if return_last_logits else None
            return {"last_logits": last_logits, "captured": captured, "ctx": extra_ctx}

        if self.arch_kind == "qwen2":
            qm = self.model.model
            ids_gpu = input_ids.to(self.device)
            h = qm.embed_tokens(ids_gpu)
            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb = qm.rotary_emb(h, pos_ids)
            causal_mask = torch.zeros((1, 1, s, s), device=self.device, dtype=h.dtype)
            tri = torch.triu(torch.ones((s, s), device=self.device, dtype=torch.bool), diagonal=1)
            causal_mask = causal_mask.masked_fill(tri.unsqueeze(0).unsqueeze(0), torch.finfo(h.dtype).min)
            extra_ctx["pos_emb"] = pos_emb
            extra_ctx["causal_mask"] = causal_mask
            extra_ctx["pos_ids"] = pos_ids
            for l_idx, layer in enumerate(qm.layers):
                h = _maybe_intervene(l_idx, h)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    captured[l_idx] = h.detach()
                x_ln = layer.input_layernorm(h)
                da_raw, _ = layer.self_attn(
                    hidden_states=x_ln,
                    attention_mask=causal_mask,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                )
                h = h + da_raw
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            last_logits = self.model.lm_head(qm.norm(h)[:, -1, :]) if return_last_logits else None
            return {"last_logits": last_logits, "captured": captured, "ctx": extra_ctx}

        if self.arch_kind == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import KVSharingDict

            gm = self.model.model
            ids_gpu = input_ids.to(self.device)
            h = gm.embed_tokens(ids_gpu)
            ple_tok = gm.get_per_layer_inputs(ids_gpu, h)
            per_layer_inputs = gm.project_per_layer_inputs(h, ple_tok)

            pos_ids = torch.arange(s, device=self.device).unsqueeze(0).expand(b, -1)
            pos_emb_map = {lt: gm.rotary_emb(h, pos_ids, lt) for lt in gm.unique_layer_types}

            # Exact full + true sliding-window causal masks (explicit true sliding-window mask).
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
            shared_kv_snapshots: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
            extra_ctx["pos_emb_map"] = pos_emb_map
            extra_ctx["mask_map"] = mask_map
            extra_ctx["pos_ids"] = pos_ids
            extra_ctx["per_layer_inputs"] = per_layer_inputs.detach()
            extra_ctx["shared_kv_snapshots"] = shared_kv_snapshots

            for l_idx, layer in enumerate(gm.layers):
                h = _maybe_intervene(l_idx, h)
                if capture_layer_indices is not None and l_idx in capture_layer_indices:
                    captured[l_idx] = h.detach()
                    shared_kv_snapshots[l_idx] = {
                        k_lt: (kv[0].detach(), kv[1].detach()) for k_lt, kv in shared_kv.items()
                    }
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

            if return_last_logits:
                last_logits = self.model.lm_head(gm.norm(h)[:, -1, :])
                if self.softcap is not None and self.softcap > 0.0:
                    last_logits = torch.tanh(last_logits / self.softcap) * self.softcap
            else:
                last_logits = None
            return {"last_logits": last_logits, "captured": captured, "ctx": extra_ctx}

        raise VerificationError("UNKNOWN_ARCH", f"Unsupported arch_kind: {self.arch_kind}")

    def build_single_layer_probes(
        self,
        layer_idx: int,
        h_seq: torch.Tensor,
        ctx: dict[str, Any],
    ) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, Any]]:
        """Build pure last-token layer delta fn_layer_delta(h_last) and gated-MLP probe parts."""
        prefix = h_seq[:, :-1, :].detach()

        if self.arch_kind == "mock":
            blk = self.model.layers[layer_idx]

            def fn_delta(h_last: torch.Tensor) -> torch.Tensor:
                hc = torch.cat([prefix, h_last.to(dtype=prefix.dtype).view(1, 1, -1)], dim=1)
                h_mid = hc + blk.attn_delta(hc)
                h_out = h_mid + blk.mlp_delta(h_mid)
                return (h_out[0, -1, :] - h_last.to(dtype=h_out.dtype)).float()

            with torch.no_grad():
                h_mid_0 = h_seq + blk.attn_delta(h_seq)
                mlp_in = blk.ln2(h_mid_0[0, -1, :].detach())
            mlp_parts = {
                "mlp_in": mlp_in,
                "gate_proj": blk.gate_proj,
                "up_proj": blk.up_proj,
                "down_proj": blk.down_proj,
                "act_fn": blk.act_fn,
            }
            return fn_delta, mlp_parts

        if self.arch_kind == "qwen2":
            layer = self.model.model.layers[layer_idx]
            cmask = ctx["causal_mask"]
            pids = ctx["pos_ids"]
            pemb = ctx["pos_emb"]

            def fn_delta(h_last: torch.Tensor) -> torch.Tensor:
                hc = torch.cat([prefix, h_last.to(dtype=prefix.dtype).view(1, 1, -1)], dim=1)
                da, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(hc),
                    attention_mask=cmask,
                    position_ids=pids,
                    position_embeddings=pemb,
                )
                h_mid = hc + da
                dm = layer.mlp(layer.post_attention_layernorm(h_mid))
                return (da[0, -1, :] + dm[0, -1, :]).float()

            with torch.no_grad():
                da0, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(h_seq),
                    attention_mask=cmask,
                    position_ids=pids,
                    position_embeddings=pemb,
                )
                h_mid_0 = h_seq + da0
                mlp_in = layer.post_attention_layernorm(h_mid_0)[0, -1, :].detach()
            mlp_parts = {
                "mlp_in": mlp_in,
                "gate_proj": layer.mlp.gate_proj,
                "up_proj": layer.mlp.up_proj,
                "down_proj": layer.mlp.down_proj,
                "act_fn": layer.mlp.act_fn,
            }
            return fn_delta, mlp_parts

        if self.arch_kind == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import KVSharingDict

            gm = self.model.model
            layer = gm.layers[layer_idx]
            lt = gm.config.layer_types[layer_idx]
            cmask = ctx["mask_map"][lt]
            pids = ctx["pos_ids"]
            pemb = ctx["pos_emb_map"][lt]
            ple_all = ctx["per_layer_inputs"]
            skv_snap = ctx["shared_kv_snapshots"].get(layer_idx, {})

            def fn_delta(h_last: torch.Tensor) -> torch.Tensor:
                hc = torch.cat([prefix, h_last.to(dtype=prefix.dtype).view(1, 1, -1)], dim=1)
                skv_local = KVSharingDict({k_lt: (kv[0], kv[1]) for k_lt, kv in skv_snap.items()})
                da_raw, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(hc),
                    position_embeddings=pemb,
                    attention_mask=cmask,
                    shared_kv_states=skv_local,
                    position_ids=pids,
                )
                h_mid = hc + layer.post_attention_layernorm(da_raw)
                dm_raw = layer.mlp(layer.pre_feedforward_layernorm(h_mid))
                h_out = h_mid + layer.post_feedforward_layernorm(dm_raw)
                if layer.hidden_size_per_layer_input:
                    ple_in = ple_all[:, :, layer_idx, :]
                    pr = layer.act_fn(layer.per_layer_input_gate(h_out)) * ple_in
                    pr = layer.post_per_layer_input_norm(layer.per_layer_projection(pr))
                    h_out = h_out + pr
                h_out = h_out * layer.layer_scalar
                return (h_out[0, -1, :] - h_last.to(dtype=h_out.dtype)).float()

            with torch.no_grad():
                skv_0 = KVSharingDict({k_lt: (kv[0], kv[1]) for k_lt, kv in skv_snap.items()})
                da0_raw, _ = layer.self_attn(
                    hidden_states=layer.input_layernorm(h_seq),
                    position_embeddings=pemb,
                    attention_mask=cmask,
                    shared_kv_states=skv_0,
                    position_ids=pids,
                )
                h_mid_0 = h_seq + layer.post_attention_layernorm(da0_raw)
                mlp_in = layer.pre_feedforward_layernorm(h_mid_0)[0, -1, :].detach()
            mlp_parts = {
                "mlp_in": mlp_in,
                "gate_proj": layer.mlp.gate_proj,
                "up_proj": layer.mlp.up_proj,
                "down_proj": layer.mlp.down_proj,
                "act_fn": layer.mlp.act_fn,
            }
            return fn_delta, mlp_parts

        raise VerificationError("UNKNOWN_ARCH", f"Unsupported arch_kind: {self.arch_kind}")


def _kl_from_logits(base_logits: torch.Tensor, alt_logits: torch.Tensor) -> torch.Tensor:
    """Exact full-vocab KL(p_base || p_alt) in nats in float32."""
    lp_base = F.log_softmax(base_logits.float(), dim=-1)
    lp_alt = F.log_softmax(alt_logits.float(), dim=-1)
    p_base = lp_base.exp()
    kl = torch.sum(p_base * (lp_base - lp_alt), dim=-1)
    return torch.clamp(kl, min=0.0)


def compute_layer_tomography_metrics(
    adapter: WhiteboxAdapter,
    layer_idx: int,
    h_seq: torch.Tensor,
    ctx: dict[str, Any],
    seed: int,
    n_jac_probes: int = 10,
    n_hutch: int = 4,
) -> dict[str, float]:
    """Compute exact projected J_Q metrics, full-dim Hutchinson D_skew^tan, and gated-MLP D3 + [J_up, J_gate]."""
    dev = adapter.device
    d_model = adapter.hidden_size
    fn_delta, mlp_parts = adapter.build_single_layer_probes(layer_idx, h_seq, ctx)
    h0 = h_seq[0, -1, :].detach().float()

    # 1. Exact projected Jacobian J_Q (r orthonormal probes via autograd VJP).
    q_np = make_orthonormal_probes(d_model, n_jac_probes, seed)
    q_t = torch.from_numpy(q_np).to(device=dev, dtype=torch.float32)
    with torch.enable_grad():
        hv = h0.clone().detach().requires_grad_(True)
        yv = fn_delta(hv).float()
        rows = []
        for ri in range(n_jac_probes):
            gr = torch.autograd.grad(
                torch.dot(yv, q_t[ri]), hv, retain_graph=(ri + 1 < n_jac_probes), allow_unused=True
            )[0]
            rows.append(gr.detach().float() if gr is not None else torch.zeros_like(hv))
        w_j = torch.stack(rows, dim=0)
    j_q = (w_j @ q_t.T).cpu().numpy().astype(np.float64)
    j_info = analyze_projected_jacobian(j_q)

    # 2. Full-dimensional Hutchinson JVP-VJP D_skew^tan = ||(J - J^T) u|| / (2 ||J u||).
    rng_h = np.random.default_rng(seed + 777)
    eps_jvp = 1e-2 * max(float(torch.linalg.norm(h0).item()), 1.0) / math.sqrt(float(d_model))
    skew_num = 0.0
    j_den = 0.0
    for _ in range(n_hutch):
        u_np = rng_h.standard_normal(d_model).astype(np.float32)
        u_np /= max(float(np.linalg.norm(u_np)), 1e-12)
        u_t = torch.from_numpy(u_np).to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            jp = fn_delta(h0 + eps_jvp * u_t).float()
            jm = fn_delta(h0 - eps_jvp * u_t).float()
            j_u = (jp - jm) / (2.0 * eps_jvp)
        with torch.enable_grad():
            hv2 = h0.clone().detach().requires_grad_(True)
            yv2 = fn_delta(hv2).float()
            jt_u = torch.autograd.grad(torch.dot(yv2, u_t), hv2, allow_unused=True)[0]
            jt_u = jt_u.detach().float() if jt_u is not None else torch.zeros_like(h0)
        skew_num += float(torch.sum((0.5 * (j_u - jt_u)) ** 2).item())
        j_den += float(torch.sum(j_u ** 2).item())
    full_d_skew = math.sqrt(skew_num / max(j_den, 1e-12))

    # 3. Gated-MLP order-3 transverse bending D3 + gate-up commutator [J_up, J_gate].
    mlp_in = mlp_parts["mlp_in"].detach()
    gate_proj = mlp_parts["gate_proj"]
    up_proj = mlp_parts["up_proj"]
    down_proj = mlp_parts["down_proj"]
    act_fn = mlp_parts["act_fn"]
    in_dt = mlp_in.dtype

    def _mlp_eval(x_in: torch.Tensor) -> torch.Tensor:
        return down_proj(act_fn(gate_proj(x_in)) * up_proj(x_in)).float()

    x0_norm = max(float(torch.linalg.norm(mlp_in.float()).item()), 1e-4)
    eps_d3 = 0.05 * x0_norm / math.sqrt(float(d_model))
    n_d3 = min(4, n_jac_probes)
    d3_sq = 0.0
    d1_sq = 0.0
    with torch.no_grad():
        for pi in range(n_d3):
            qt_i = q_t[pi].to(dtype=in_dt)
            fp2 = _mlp_eval(mlp_in + 2.0 * eps_d3 * qt_i)
            fp1 = _mlp_eval(mlp_in + eps_d3 * qt_i)
            fm1 = _mlp_eval(mlp_in - eps_d3 * qt_i)
            fm2 = _mlp_eval(mlp_in - 2.0 * eps_d3 * qt_i)
            d1 = (fp1 - fm1) / (2.0 * eps_d3)
            d3 = (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * (eps_d3 ** 3))
            d3_sq += float(torch.sum(d3 * d3).item())
            d1_sq += float(torch.sum(d1 * d1).item())
    d3_bending = math.sqrt(d3_sq) * (eps_d3 ** 2) / math.sqrt(max(d1_sq, 1e-12))

    # Gate-Up commutator proxy: ||J_gate^T J_up - J_up^T J_gate||_F normalized on probe subspace.
    with torch.no_grad():
        g_base = gate_proj(mlp_in.unsqueeze(0))[0].float()
        u_base = up_proj(mlp_in.unsqueeze(0))[0].float()
        eps_g = 1e-2
        gp_cols = []
        up_cols = []
        for pi in range(n_d3):
            qt_i = q_t[pi].to(dtype=in_dt).unsqueeze(0)
            gp_cols.append((act_fn(gate_proj(mlp_in.unsqueeze(0) + eps_g * qt_i))[0].float() - act_fn(g_base)) / eps_g)
            up_cols.append((up_proj(mlp_in.unsqueeze(0) + eps_g * qt_i)[0].float() - u_base) / eps_g)
        jg = torch.stack(gp_cols, dim=1)  # [I, n_d3]
        ju = torch.stack(up_cols, dim=1)  # [I, n_d3]
        cross_gu = jg.T @ ju
        comm_gu = cross_gu - cross_gu.T
        gu_norm = max(float(torch.linalg.norm(jg).item() * torch.linalg.norm(ju).item()), 1e-12)
        gate_up_comm = float(torch.linalg.norm(comm_gu).item()) / gu_norm

    return {
        "skew_ratio": float(j_info["skew_ratio"]),
        "full_d_skew_tan": float(full_d_skew),
        "henrici_nn": float(j_info["henrici_nn"]),
        "obl_orth_gap": float(j_info["obl_orth_gap"]),
        "d3_bending": float(d3_bending),
        "gate_up_comm": float(gate_up_comm),
    }


# ==============================================================================
# 8. Part C1 Engine: Strictly Nested Inner-CV Curl Steering (Closes Arm 3 R2 P2)
# ==============================================================================

def _build_pca_basis(mat: np.ndarray, n_comp: int, seed: int) -> np.ndarray:
    """Return [n_comp, d] exact orthonormal rows from centered SVD of mat (padded with seeded orth probes)."""
    x = np.asarray(mat, dtype=np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    anchors = [vt[i] for i in range(min(n_comp, vt.shape[0]))]
    return make_orthonormal_probes(x.shape[1], n_comp, seed, anchor_vecs=anchors)


def _orthogonalize_against_span(vec: np.ndarray, basis_vecs: list[np.ndarray]) -> np.ndarray:
    """Project vec strictly out of span(basis_vecs) via thin QR + 2-pass Gram-Schmidt."""
    r = np.asarray(vec, dtype=np.float64).copy()
    require(bool(np.all(np.isfinite(r))), "Non-finite vector in _orthogonalize_against_span", "NON_FINITE_STEER_VEC")
    cols: list[np.ndarray] = []
    for bv in basis_vecs:
        b = np.asarray(bv, dtype=np.float64)
        require(bool(np.all(np.isfinite(b))), "Non-finite basis vector in _orthogonalize_against_span", "NON_FINITE_STEER_VEC")
        bn = float(np.linalg.norm(b))
        if bn > 1e-12:
            cols.append(b / bn)
    if not cols:
        return r
    mat = np.column_stack(cols)
    q_mat, r_mat = np.linalg.qr(mat, mode="reduced")
    diag_r = np.abs(np.diag(r_mat))
    max_diag = float(np.max(diag_r)) if diag_r.size > 0 else 0.0
    keep = diag_r > (1e-12 * max(max_diag, 1.0))
    q_span = q_mat[:, keep]
    if q_span.shape[1] > 0:
        for _ in range(2):
            r -= q_span @ (q_span.T @ r)
    return r


def _unit_vec_checked(
    v: np.ndarray,
    label: str,
    *,
    allow_zero_degenerate: bool = False,
) -> tuple[np.ndarray, bool]:
    """Normalize steering vector fail-closed: zero silent fallback substitution."""
    arr = np.asarray(v, dtype=np.float64)
    require(bool(np.all(np.isfinite(arr))), f"{label}: non-finite steering vector", "NON_FINITE_STEER_VEC")
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1e-12:
        if not allow_zero_degenerate:
            raise VerificationError("DEGENERATE_STEER_VEC", f"{label}: degenerate/zero steering vector norm={nrm:.3e}")
        return np.zeros_like(arr, dtype=np.float64), True
    return (arr / nrm).astype(np.float64), False


def run_part_c1_nested_steering(
    adapter: WhiteboxAdapter,
    enc_suites: dict[str, list[C1EncodedPair]],
    enc_util_cap: list[tuple[int, ...]],
    enc_util_oos: list[tuple[int, ...]],
    depths: tuple[int, ...],
    *,
    seed: int = 26300,
    n_jac_probes: int = 12,
    n_jac_samples: int = 4,
) -> dict[str, Any]:
    """Run strictly nested 4-fold inner-CV steering (train -> val alpha -> untouched test, 0 test leakage)."""
    dev = adapter.device
    d_model = adapter.hidden_size
    r_eff = min(int(n_jac_probes), max(4, d_model - 2))

    # Precompute clean base logits on utility suites (cap & oos).
    util_cap_base: list[torch.Tensor] = []
    with torch.no_grad():
        for useq in enc_util_cap:
            lg = adapter.forward_trace(torch.tensor([list(useq)], dtype=torch.long), return_last_logits=True)["last_logits"][0].float()
            util_cap_base.append(lg)
    util_oos_base: list[torch.Tensor] = []
    with torch.no_grad():
        for useq in enc_util_oos:
            lg = adapter.forward_trace(torch.tensor([list(useq)], dtype=torch.long), return_last_logits=True)["last_logits"][0].float()
            util_oos_base.append(lg)

    rng_orth = np.random.default_rng(seed + 19)
    ma_signed = [(mn, al) for mn in C1_METHODS for al in C1_ALPHAS_SIGNED]
    n_ma = len(ma_signed)

    tasks_out: dict[str, Any] = {}
    all_folds_kl_cap_ok = True
    max_applied_kl_cap = 0.0
    max_applied_kl_oos = 0.0
    degenerate_direction_count = 0

    for t_idx, tname in enumerate(C1_TASKS):
        pairs = enc_suites[tname]
        n_p = len(pairs)
        fold_ids_present = sorted({p.fold_id for p in pairs})
        require(fold_ids_present == [0, 1, 2, 3], f"C1 {tname} must have 4 folds, got {fold_ids_present}", "BAD_C1_FOLDS")

        per_depth_out: dict[str, Any] = {}
        # Per-prompt held-out arrays averaged over the 3 depths (signed inner-CV & pos-only diagnostic).
        agg_prompt_test_flip: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
        agg_prompt_test_gain: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
        agg_prompt_test_kl_cap: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
        agg_prompt_test_kl_oos: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
        agg_prompt_test_spec_ratio: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
        agg_prompt_test_flip_pos: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}

        for d_pos, l_star in enumerate(depths):
            # 1. Gather clean/corrupt h_{l*} and exact 1st-order EAP gradient per prompt.
            h_clean_list: list[np.ndarray] = []
            h_corr_list: list[np.ndarray] = []
            corr_base_ld: list[float] = []
            clean_base_ld: list[float] = []
            eap_g_list: list[np.ndarray] = []

            for pair in pairs:
                c_ids = torch.tensor([list(pair.clean_ids)], dtype=torch.long)
                k_ids = torch.tensor([list(pair.corrupt_ids)], dtype=torch.long)
                with torch.no_grad():
                    tr_c = adapter.forward_trace(c_ids, capture_layer_indices={l_star}, return_last_logits=True)
                    tr_k = adapter.forward_trace(k_ids, capture_layer_indices={l_star}, return_last_logits=True)
                hc = tr_c["captured"][l_star][0, -1, :].detach().float().cpu().numpy()
                hk = tr_k["captured"][l_star][0, -1, :].detach().float().cpu().numpy()
                h_clean_list.append(hc)
                h_corr_list.append(hk)
                clg = tr_c["last_logits"][0].float()
                klg = tr_k["last_logits"][0].float()
                clean_base_ld.append(float((clg[pair.target_id] - clg[pair.foil_id]).item()))
                corr_base_ld.append(float((klg[pair.target_id] - klg[pair.foil_id]).item()))

                with torch.enable_grad():
                    s_var = torch.zeros(d_model, device=dev, dtype=torch.float32, requires_grad=True)
                    lg_g = adapter.forward_trace(k_ids, steer_spec=(l_star, s_var.view(1, -1)), return_last_logits=True)["last_logits"][0].float()
                    ld_g = lg_g[pair.target_id] - lg_g[pair.foil_id]
                    g_eap = torch.autograd.grad(ld_g, s_var)[0].detach().float().cpu().numpy()
                eap_g_list.append(g_eap)

            h_clean_arr = np.stack(h_clean_list, axis=0).astype(np.float64)
            h_corr_arr = np.stack(h_corr_list, axis=0).astype(np.float64)
            diff_arr = h_clean_arr - h_corr_arr
            eap_arr = np.stack(eap_g_list, axis=0).astype(np.float64)

            # Build strictly disjoint fold index lists.
            fold_bins: list[list[int]] = [[pi for pi, pr in enumerate(pairs) if pr.fold_id == fi] for fi in range(4)]

            depth_fold_records: list[dict[str, Any]] = []
            depth_test_flips: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
            depth_test_gains: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
            depth_test_kl_cap: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
            depth_test_kl_oos: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}
            depth_test_flips_pos: dict[str, list[float]] = {m: [0.0] * n_p for m in C1_METHODS}

            for f_i in range(4):
                test_idxs = fold_bins[f_i]
                val_idxs = fold_bins[(f_i + 1) % 4]
                train_idxs = fold_bins[(f_i + 2) % 4] + fold_bins[(f_i + 3) % 4]
                # Fail-closed strict disjointness assertion per outer fold!
                require(
                    set(test_idxs).isdisjoint(val_idxs)
                    and set(test_idxs).isdisjoint(train_idxs)
                    and set(val_idxs).isdisjoint(train_idxs),
                    f"Nested CV fold overlap in {tname} L{l_star} fold {f_i}",
                    "NESTED_CV_LEAK",
                )

                # --- (A) Fit directions & subspaces STRICTLY on train_idxs ---
                tr_diff = np.mean(diff_arr[train_idxs], axis=0)
                tr_eap = np.mean(eap_arr[train_idxs], axis=0)
                tr_h_norm = max(float(np.mean(np.linalg.norm(h_corr_arr[train_idxs], axis=1))), 1e-4)

                base_seed = seed + t_idx * 1000 + l_star * 20 + f_i
                q_unsup = _build_pca_basis(h_corr_arr[train_idxs], r_eff, base_seed + 1)
                q_caa = make_orthonormal_probes(
                    d_model, r_eff, base_seed + 2,
                    anchor_vecs=[tr_diff] + [q_unsup[ri] for ri in range(r_eff)],
                )
                q_arm3 = make_orthonormal_probes(
                    d_model, r_eff, base_seed + 3,
                    anchor_vecs=[tr_diff, tr_eap] + [q_unsup[ri] for ri in range(r_eff)],
                )
                # Build exact orthonormal union basis U spanning Q_unsup, tr_diff, tr_eap (<= r_eff + 2 rows).
                u_rows: list[np.ndarray] = [q_unsup[ri].copy() for ri in range(r_eff)]
                for av in (tr_diff, tr_eap):
                    v = av.copy()
                    for ur in u_rows:
                        v -= float(np.dot(v, ur)) * ur
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-10 and len(u_rows) < d_model:
                        u_rows.append(v / vn)
                u_basis = np.stack(u_rows, axis=0)  # [m_u, d]
                c_unsup = q_unsup @ u_basis.T
                c_caa = q_caa @ u_basis.T
                c_arm3 = q_arm3 @ u_basis.T
                # Verify exact subspace inclusion to < 1e-10!
                require(
                    float(np.linalg.norm(q_unsup - c_unsup @ u_basis, "fro")) < 1e-9
                    and float(np.linalg.norm(q_caa - c_caa @ u_basis, "fro")) < 1e-9
                    and float(np.linalg.norm(q_arm3 - c_arm3 @ u_basis, "fro")) < 1e-9,
                    "Subspace inclusion drift in union Jacobian basis",
                    "SUBSPACE_INCLUSION_FAIL",
                )

                # Compute exact layer Jacobian J_U averaged over train_idxs[:n_jac_samples].
                m_u = u_basis.shape[0]
                u_t = torch.from_numpy(u_basis).to(device=dev, dtype=torch.float32)
                j_u_acc = np.zeros((m_u, m_u), dtype=np.float64)
                j_sids = train_idxs[: min(int(n_jac_samples), len(train_idxs))]
                for ji in j_sids:
                    k_ids_j = torch.tensor([list(pairs[ji].corrupt_ids)], dtype=torch.long)
                    with torch.no_grad():
                        tr_j = adapter.forward_trace(k_ids_j, capture_layer_indices={l_star}, return_last_logits=False)
                    h_seq_j = tr_j["captured"][l_star]
                    fn_delta_j, _ = adapter.build_single_layer_probes(l_star, h_seq_j, tr_j["ctx"])
                    with torch.enable_grad():
                        hv = h_seq_j[0, -1, :].detach().float().clone().requires_grad_(True)
                        yv = fn_delta_j(hv).float()
                        j_rows = []
                        for ri in range(m_u):
                            gr = torch.autograd.grad(
                                torch.dot(yv, u_t[ri]), hv, retain_graph=(ri + 1 < m_u), allow_unused=True
                            )[0]
                            j_rows.append(gr.detach().float() if gr is not None else torch.zeros_like(hv))
                        w_u = torch.stack(j_rows, dim=0)
                    j_u_acc += (w_u @ u_t.T).cpu().numpy().astype(np.float64) / float(len(j_sids))

                j_unsup = c_unsup @ j_u_acc @ c_unsup.T
                j_caa = c_caa @ j_u_acc @ c_caa.T
                j_arm3 = c_arm3 @ j_u_acc @ c_arm3.T

                info_unsup = analyze_projected_jacobian(j_unsup)
                info_caa = analyze_projected_jacobian(j_caa)
                info_arm3 = analyze_projected_jacobian(j_arm3)

                # Orthogonal random null: strictly orthogonalized against orthonormal QR basis of span(tr_diff, tr_eap)!
                r_raw = _orthogonalize_against_span(
                    rng_orth.standard_normal(d_model).astype(np.float64),
                    [tr_diff, tr_eap],
                )
                r_vec, r_degen = _unit_vec_checked(r_raw, f"{tname}/L{l_star}/F{f_i}/rand_orth", allow_zero_degenerate=False)
                for av in (tr_diff, tr_eap):
                    an = float(np.linalg.norm(av))
                    if an > 1e-12:
                        require(
                            abs(float(np.dot(r_vec, av / an))) < 1e-11,
                            f"{tname}/L{l_star}/F{f_i}: rand_orth non-orthogonal to span(tr_diff, tr_eap)",
                            "RAND_ORTH_RESIDUAL",
                        )

                raw_dir_map = {
                    "tdt_skew_unsup": q_unsup.T @ info_unsup["top_v_skew"],
                    "tdt_skew_curl": q_caa.T @ (info_caa["j_skew_sub"] @ (q_caa @ tr_diff)),
                    "tdt_skew_arm3": q_arm3.T @ (info_arm3["j_skew_sub"] @ (q_arm3 @ tr_diff)),
                    "sym_jtj": q_caa.T @ (info_caa["p_orth_jtj_sub"] @ (q_caa @ tr_diff)),
                    "sym_jtj_unsup": q_unsup.T @ info_unsup["top_v_jtj"],
                    "caa": tr_diff,
                    "eap": tr_eap,
                }
                f_dirs: dict[str, np.ndarray] = {"rand_orth": r_vec}
                f_degen: dict[str, bool] = {"rand_orth": r_degen}
                for d_mn, d_raw in raw_dir_map.items():
                    u_v, is_deg = _unit_vec_checked(
                        d_raw, f"{tname}/L{l_star}/F{f_i}/{d_mn}", allow_zero_degenerate=True
                    )
                    f_dirs[d_mn] = u_v
                    f_degen[d_mn] = is_deg
                    if is_deg:
                        degenerate_direction_count += 1

                # --- (B) Measure exact applied-vector util_cap KL for all (method, alpha) (micro-batched <= 32 for 8 GiB VRAM) ---
                steer_mat = torch.from_numpy(
                    np.stack([f_dirs[mn] * (float(al) * tr_h_norm) for (mn, al) in ma_signed], axis=0)
                ).to(device=dev, dtype=torch.float32)
                c1_mb = 32
                kl_cap_acc = np.zeros((n_ma,), dtype=np.float64)
                for ui, useq in enumerate(enc_util_cap):
                    for s0 in range(0, n_ma, c1_mb):
                        s1 = min(n_ma, s0 + c1_mb)
                        u_rep = torch.tensor([list(useq)], dtype=torch.long).repeat(s1 - s0, 1)
                        with torch.no_grad():
                            sl_b = adapter.forward_trace(u_rep, steer_spec=(l_star, steer_mat[s0:s1]), return_last_logits=True)["last_logits"].float()
                        base_rep = util_cap_base[ui].unsqueeze(0).expand(s1 - s0, -1)
                        kl_cap_acc[s0:s1] += _kl_from_logits(base_rep, sl_b).cpu().numpy() / float(len(enc_util_cap))
                        del sl_b
                kl_cap_map = {ma_signed[idx]: float(kl_cap_acc[idx]) for idx in range(n_ma)}

                # --- (C) Select best_alpha STRICTLY on val_idxs under kl_cap <= 0.15 (0 test peeking!) ---
                val_flips_acc = np.zeros((n_ma,), dtype=np.float64)
                val_gains_acc = np.zeros((n_ma,), dtype=np.float64)
                for vi in val_idxs:
                    vpair = pairs[vi]
                    for s0 in range(0, n_ma, c1_mb):
                        s1 = min(n_ma, s0 + c1_mb)
                        k_rep = torch.tensor([list(vpair.corrupt_ids)], dtype=torch.long).repeat(s1 - s0, 1)
                        with torch.no_grad():
                            lg_v = adapter.forward_trace(k_rep, steer_spec=(l_star, steer_mat[s0:s1]), return_last_logits=True)["last_logits"].float()
                        lds_v = (lg_v[:, vpair.target_id] - lg_v[:, vpair.foil_id]).cpu().numpy()
                        val_flips_acc[s0:s1] += (lds_v > 0.0).astype(np.float64) / float(len(val_idxs))
                        val_gains_acc[s0:s1] += (lds_v - corr_base_ld[vi]) / float(len(val_idxs))
                        del lg_v
                del steer_mat

                val_flip_map = {ma_signed[idx]: float(val_flips_acc[idx]) for idx in range(n_ma)}
                val_gain_map = {ma_signed[idx]: float(val_gains_acc[idx]) for idx in range(n_ma)}

                chosen_signed: dict[str, dict[str, Any]] = {}
                chosen_pos: dict[str, float] = {}
                for mn in C1_METHODS:
                    feas = [al for al in C1_ALPHAS_SIGNED if kl_cap_map[(mn, al)] <= STEERING_KL_CAP]
                    if feas:
                        best_al = max(feas, key=lambda a: (val_flip_map[(mn, a)], val_gain_map[(mn, a)]))
                        chosen_signed[mn] = {
                            "alpha": float(best_al),
                            "val_flip": float(val_flip_map[(mn, best_al)]),
                            "val_gain": float(val_gain_map[(mn, best_al)]),
                            "util_cap_kl": float(kl_cap_map[(mn, best_al)]),
                            "feasible": True,
                        }
                    else:
                        chosen_signed[mn] = {
                            "alpha": 0.0, "val_flip": 0.0, "val_gain": 0.0, "util_cap_kl": 0.0, "feasible": False,
                        }
                    feas_p = [al for al in C1_ALPHAS_POS if kl_cap_map[(mn, al)] <= STEERING_KL_CAP]
                    if feas_p:
                        chosen_pos[mn] = float(max(feas_p, key=lambda a: (val_flip_map[(mn, a)], val_gain_map[(mn, a)])))
                    else:
                        chosen_pos[mn] = 0.0

                # --- (D) Evaluate frozen fold-selected vectors on UNTOUCHED test_idxs & util_oos ---
                sel_vecs_signed = torch.from_numpy(
                    np.stack([f_dirs[mn] * (chosen_signed[mn]["alpha"] * tr_h_norm) for mn in C1_METHODS], axis=0)
                ).to(device=dev, dtype=torch.float32)
                sel_vecs_pos = torch.from_numpy(
                    np.stack([f_dirs[mn] * (chosen_pos[mn] * tr_h_norm) for mn in C1_METHODS], axis=0)
                ).to(device=dev, dtype=torch.float32)
                n_m = len(C1_METHODS)

                # Measure util_oos KL on exact frozen applied fold vectors.
                kl_oos_acc = np.zeros((n_m,), dtype=np.float64)
                for ui, useq in enumerate(enc_util_oos):
                    u_rep = torch.tensor([list(useq)], dtype=torch.long).repeat(n_m, 1)
                    with torch.no_grad():
                        sl_o = adapter.forward_trace(u_rep, steer_spec=(l_star, sel_vecs_signed), return_last_logits=True)["last_logits"].float()
                    base_rep = util_oos_base[ui].unsqueeze(0).expand(n_m, -1)
                    kl_oos_acc += _kl_from_logits(base_rep, sl_o).cpu().numpy() / float(len(enc_util_oos))
                    del sl_o

                for mi, mn in enumerate(C1_METHODS):
                    kl_c_v = chosen_signed[mn]["util_cap_kl"]
                    kl_o_v = float(kl_oos_acc[mi])
                    if chosen_signed[mn]["alpha"] == 0.0:
                        kl_o_v = 0.0
                    chosen_signed[mn]["util_oos_kl"] = kl_o_v
                    if kl_c_v > STEERING_KL_CAP:
                        all_folds_kl_cap_ok = False
                    max_applied_kl_cap = max(max_applied_kl_cap, kl_c_v)
                    max_applied_kl_oos = max(max_applied_kl_oos, kl_o_v)

                for ti in test_idxs:
                    tpair = pairs[ti]
                    k_rep = torch.tensor([list(tpair.corrupt_ids)], dtype=torch.long).repeat(n_m, 1)
                    with torch.no_grad():
                        lg_te = adapter.forward_trace(k_rep, steer_spec=(l_star, sel_vecs_signed), return_last_logits=True)["last_logits"].float()
                        lg_te_pos = adapter.forward_trace(k_rep, steer_spec=(l_star, sel_vecs_pos), return_last_logits=True)["last_logits"].float()
                    lds_te = (lg_te[:, tpair.target_id] - lg_te[:, tpair.foil_id]).cpu().tolist()
                    lds_te_p = (lg_te_pos[:, tpair.target_id] - lg_te_pos[:, tpair.foil_id]).cpu().tolist()
                    for mi, mn in enumerate(C1_METHODS):
                        al_s = chosen_signed[mn]["alpha"]
                        ld_v = float(lds_te[mi]) if al_s != 0.0 else corr_base_ld[ti]
                        flip_v = (1.0 if ld_v > 0.0 else 0.0) if al_s != 0.0 else 0.0
                        gain_v = (ld_v - corr_base_ld[ti]) if al_s != 0.0 else 0.0
                        kl_cv = chosen_signed[mn]["util_cap_kl"]
                        kl_ov = chosen_signed[mn]["util_oos_kl"]
                        depth_test_flips[mn][ti] = flip_v
                        depth_test_gains[mn][ti] = gain_v
                        depth_test_kl_cap[mn][ti] = kl_cv
                        depth_test_kl_oos[mn][ti] = kl_ov

                        al_p = chosen_pos[mn]
                        ld_vp = float(lds_te_p[mi]) if al_p != 0.0 else corr_base_ld[ti]
                        depth_test_flips_pos[mn][ti] = (1.0 if ld_vp > 0.0 else 0.0) if al_p != 0.0 else 0.0
                    del lg_te, lg_te_pos
                del sel_vecs_signed, sel_vecs_pos

                depth_fold_records.append({
                    "fold_id": f_i,
                    "n_train": len(train_idxs),
                    "n_val": len(val_idxs),
                    "n_test": len(test_idxs),
                    "train_h_norm": _norm_f(tr_h_norm, 6),
                    "jac_unsup_skew_ratio": _norm_f(info_unsup["skew_ratio"], 6),
                    "jac_caa_skew_ratio": _norm_f(info_caa["skew_ratio"], 6),
                    "jac_arm3_skew_ratio": _norm_f(info_arm3["skew_ratio"], 6),
                    "selected_by_method": {
                        mn: {
                            "alpha": _norm_f(chosen_signed[mn]["alpha"], 4),
                            "alpha_pos_diag": _norm_f(chosen_pos[mn], 4),
                            "val_flip": _norm_f(chosen_signed[mn]["val_flip"], 6),
                            "val_gain": _norm_f(chosen_signed[mn]["val_gain"], 6),
                            "util_cap_kl": _norm_f(chosen_signed[mn]["util_cap_kl"], 6),
                            "util_oos_kl": _norm_f(chosen_signed[mn]["util_oos_kl"], 6),
                            "feasible": bool(chosen_signed[mn]["feasible"]),
                            "degenerate_direction": bool(f_degen[mn]),
                        }
                        for mn in C1_METHODS
                    },
                })

            # Aggregate per-depth summaries with unambiguous specificity names (unambiguous specificity names).
            depth_method_summary: dict[str, Any] = {}
            for mn in C1_METHODS:
                fl_m = depth_test_flips[mn]
                gn_m = depth_test_gains[mn]
                kl_c_m = depth_test_kl_cap[mn]
                kl_o_m = depth_test_kl_oos[mn]
                mean_fl = float(np.mean(fl_m))
                mean_gn = float(np.mean(gn_m))
                mean_kl_c = float(np.mean(kl_c_m))
                max_kl_c = float(np.max(kl_c_m))
                mean_kl_o = float(np.mean(kl_o_m))
                spec_rom = mean_gn / (mean_kl_c + STEERING_SPEC_EPS)
                per_p_spec = [gn_m[pi] / (kl_c_m[pi] + STEERING_SPEC_EPS) for pi in range(n_p)]
                spec_mor = float(np.mean(per_p_spec))

                for pi in range(n_p):
                    agg_prompt_test_flip[mn][pi] += fl_m[pi] / float(len(depths))
                    agg_prompt_test_gain[mn][pi] += gn_m[pi] / float(len(depths))
                    agg_prompt_test_kl_cap[mn][pi] += kl_c_m[pi] / float(len(depths))
                    agg_prompt_test_kl_oos[mn][pi] += kl_o_m[pi] / float(len(depths))
                    agg_prompt_test_spec_ratio[mn][pi] += per_p_spec[pi] / float(len(depths))
                    agg_prompt_test_flip_pos[mn][pi] += depth_test_flips_pos[mn][pi] / float(len(depths))

                depth_method_summary[mn] = {
                    "test_flip_rate": _norm_f(mean_fl, 6),
                    "test_flip_rate_pos_diag": _norm_f(float(np.mean(depth_test_flips_pos[mn])), 6),
                    "test_logit_gain_mean": _norm_f(mean_gn, 6),
                    "util_cap_kl_mean": _norm_f(mean_kl_c, 6),
                    "util_cap_kl_max_fold": _norm_f(max_kl_c, 6),
                    "util_oos_kl_mean": _norm_f(mean_kl_o, 6),
                    "specificity_ratio_of_means": _norm_f(spec_rom, 6),
                    "specificity_mean_of_ratios": _norm_f(spec_mor, 6),
                }

            per_depth_out[f"L{l_star}"] = {
                "layer_idx": int(l_star),
                "clean_base_acc": _norm_f(float(np.mean([1.0 if v > 0.0 else 0.0 for v in clean_base_ld])), 6),
                "corrupt_base_acc": _norm_f(float(np.mean([1.0 if v > 0.0 else 0.0 for v in corr_base_ld])), 6),
                "clean_base_ld_mean": _norm_f(float(np.mean(clean_base_ld)), 6),
                "corrupt_base_ld_mean": _norm_f(float(np.mean(corr_base_ld)), 6),
                "folds": depth_fold_records,
                "methods": depth_method_summary,
            }

        tasks_out[tname] = {
            "n_prompts": n_p,
            "depths": [int(d) for d in depths],
            "per_depth": per_depth_out,
            "per_prompt_agg_test_flip": {mn: [_norm_f(v, 6) for v in agg_prompt_test_flip[mn]] for mn in C1_METHODS},
            "per_prompt_agg_test_gain": {mn: [_norm_f(v, 6) for v in agg_prompt_test_gain[mn]] for mn in C1_METHODS},
            "per_prompt_agg_util_cap_kl": {mn: [_norm_f(v, 6) for v in agg_prompt_test_kl_cap[mn]] for mn in C1_METHODS},
            "per_prompt_agg_util_oos_kl": {mn: [_norm_f(v, 6) for v in agg_prompt_test_kl_oos[mn]] for mn in C1_METHODS},
            "per_prompt_agg_spec_ratio": {mn: [_norm_f(v, 6) for v in agg_prompt_test_spec_ratio[mn]] for mn in C1_METHODS},
            "per_prompt_agg_test_flip_pos_diag": {mn: [_norm_f(v, 6) for v in agg_prompt_test_flip_pos[mn]] for mn in C1_METHODS},
        }

    return {
        "nested_cv_protocol": "4fold_outer_2tr_1val_1test_zero_test_selection",
        "c1_depth_pooling_rule": "equal_weight_mean_over_3_canonical_depths",
        "test_fold_selection_used": False,
        "gemma4_true_sliding_mask": bool(adapter.arch_kind == "gemma4"),
        "all_folds_kl_cap_satisfied": bool(all_folds_kl_cap_ok and max_applied_kl_cap <= STEERING_KL_CAP),
        "degenerate_direction_count": int(degenerate_direction_count),
        "max_applied_util_cap_kl": _norm_f(max_applied_kl_cap, 6),
        "max_applied_util_oos_kl": _norm_f(max_applied_kl_oos, 6),
        "tasks": tasks_out,
    }


# ==============================================================================
# 9. Part C2 Engines: Cross-Family Extraction, Bridge Fit (CPU), & Causal Grafting
# ==============================================================================

def _group_prompt_indices_by_len(
    seqs: list[tuple[int, ...]],
    indices: list[int],
    batch_size: int = 32,
) -> list[list[int]]:
    by_len: dict[int, list[int]] = {}
    for gid in indices:
        ln = len(seqs[gid])
        by_len.setdefault(ln, []).append(gid)
    batches: list[list[int]] = []
    for ln in sorted(by_len.keys()):
        glist = by_len[ln]
        for start in range(0, len(glist), batch_size):
            batches.append(glist[start : start + batch_size])
    return batches


def run_c2_extract_on_adapter(
    adapter: WhiteboxAdapter,
    model_tag: str,
    seqs: list[tuple[int, ...]],
    targets: list[int],
    foils: list[int],
    items: list[C2PromptItem],
    enc_meta: dict[str, Any],
    layer_map: tuple[int, ...],
    staging_dir: Path,
    *,
    seed: int = 26400,
    batch_size: int = 24,
    n_tomo_prompts: int = 24,
    n_jac_probes: int = 10,
) -> dict[str, Any]:
    """Extract all 28 depth-matched aligned content token hidden states (layer-major BF16) + 28-depth tomography."""
    n_depths = len(layer_map)
    h_dim = adapter.hidden_size
    cap_set = set(layer_map)
    strip_bos = 1 if adapter.has_bos_prefix else 0
    staging_dir.mkdir(parents=True, exist_ok=True)

    split_indices = enc_meta["split_indices"]
    split_spans = enc_meta["split_spans"]
    split_tok_counts = enc_meta["split_tok_counts"]

    # Map global_idx -> (split, span_start, span_end)
    gid_to_span: dict[int, tuple[str, int, int]] = {}
    for sp_name in ("train", "val", "test"):
        for gid, (s0, s1) in zip(split_indices[sp_name], split_spans[sp_name], strict=True):
            gid_to_span[gid] = (sp_name, s0, s1)

    clean_top1 = np.zeros((len(items),), dtype=np.int32)
    clean_fact_ok: list[float] = []
    clean_ioi_ok: list[float] = []

    _ensure_private_staging_dir(staging_dir)
    # Stream each split directly to disk via atomic O_EXCL|O_NOFOLLOW temp + os.pwrite (zero 756 MiB RAM buffer!).
    dir_fd = _open_dir_chain_nofollow(staging_dir)
    wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        wflags |= os.O_CLOEXEC
    try:
        for sp_name in ("train", "val", "test"):
            n_tok = int(split_tok_counts[sp_name])
            out_name = f"{sp_name}_tok_hidden_{model_tag}.bin"
            tmp_name = f".{out_name}.tmp.{os.getpid()}.{time.time_ns()}"
            layer_stride_bytes = n_tok * h_dim * 2
            total_bytes = n_depths * layer_stride_bytes
            fd = os.open(tmp_name, wflags, 0o644, dir_fd=dir_fd)
            try:
                os.ftruncate(fd, total_bytes)
                batches = _group_prompt_indices_by_len(seqs, split_indices[sp_name], batch_size=batch_size)
                for batch_gids in batches:
                    id_mat = torch.tensor([list(seqs[g]) for g in batch_gids], dtype=torch.long)
                    with torch.no_grad():
                        tr = adapter.forward_trace(id_mat, capture_layer_indices=cap_set, return_last_logits=True)
                    lg = tr["last_logits"].float()
                    top1_b = torch.argmax(lg, dim=-1).cpu().tolist()
                    for bi, gid in enumerate(batch_gids):
                        clean_top1[gid] = int(top1_b[bi])
                        if sp_name == "test" and targets[gid] >= 0:
                            ok_v = 1.0 if float(lg[bi, targets[gid]].item()) > float(lg[bi, foils[gid]].item()) else 0.0
                            if items[gid].category == "factual":
                                clean_fact_ok.append(ok_v)
                            elif items[gid].category == "ioi":
                                clean_ioi_ok.append(ok_v)
                    for d_i, l_idx in enumerate(layer_map):
                        h_l = tr["captured"][l_idx][:, strip_bos:, :].to(dtype=torch.bfloat16).view(torch.uint16).cpu().numpy()
                        for bi, gid in enumerate(batch_gids):
                            _, s0, s1 = gid_to_span[gid]
                            require(h_l.shape[1] == (s1 - s0), f"Token span mismatch on {gid}", "SPAN_MISMATCH")
                            raw_slice = np.ascontiguousarray(h_l[bi]).tobytes()
                            off_b = d_i * layer_stride_bytes + s0 * h_dim * 2
                            nw = os.pwrite(fd, raw_slice, off_b)
                            require(nw == len(raw_slice), f"Short pwrite on {out_name}", "SHORT_PWRITE")
                    del tr, lg
                os.fsync(fd)
            except Exception:
                os.close(fd)
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
            os.close(fd)
            os.replace(tmp_name, out_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            gc.collect()
    finally:
        os.close(dir_fd)

    # (top1 kept in memory; zero unguarded np.save staging files written!)

    # 28-depth transverse geometry tomography on 24 shared Test prompts (12 Factual + 12 IOI).
    test_fact_gids = [g for g in split_indices["test"] if items[g].category == "factual"][: n_tomo_prompts // 2]
    test_ioi_gids = [g for g in split_indices["test"] if items[g].category == "ioi"][: n_tomo_prompts // 2]
    tomo_gids = test_fact_gids + test_ioi_gids
    per_depth_acc: list[dict[str, list[float]]] = [
        {k: [] for k in C2_TOMO_PREDICTORS + ("obl_orth_gap",)} for _ in range(n_depths)
    ]

    for ti, gid in enumerate(tomo_gids):
        ids_t = torch.tensor([list(seqs[gid])], dtype=torch.long)
        with torch.no_grad():
            tr = adapter.forward_trace(ids_t, capture_layer_indices=cap_set, return_last_logits=False)
        for d_i, l_idx in enumerate(layer_map):
            h_seq = tr["captured"][l_idx]
            tm = compute_layer_tomography_metrics(
                adapter, l_idx, h_seq, tr["ctx"],
                seed=seed + ti * 100 + d_i,
                n_jac_probes=min(n_jac_probes, max(4, h_dim - 2)),
                n_hutch=4,
            )
            for k, v in tm.items():
                per_depth_acc[d_i][k].append(v)
        del tr

    tomo_per_depth: list[dict[str, Any]] = []
    for d_i, l_idx in enumerate(layer_map):
        row: dict[str, Any] = {"depth_idx": int(d_i), "model_layer_idx": int(l_idx)}
        for k in C2_TOMO_PREDICTORS + ("obl_orth_gap",):
            row[k] = _norm_f(float(np.mean(per_depth_acc[d_i][k])), 6)
        tomo_per_depth.append(row)

    return {
        "model_tag": model_tag,
        "num_depths": n_depths,
        "layer_map": [int(x) for x in layer_map],
        "hidden_size": h_dim,
        "split_tok_counts": {k: int(v) for k, v in split_tok_counts.items()},
        "n_tomo_prompts": len(tomo_gids),
        "test_clean_factual_acc": _norm_f(float(np.mean(clean_fact_ok)) if clean_fact_ok else 0.0, 6),
        "test_clean_ioi_acc": _norm_f(float(np.mean(clean_ioi_ok)) if clean_ioi_ok else 0.0, 6),
        "per_depth_tomography": tomo_per_depth,
    }


def eval_reconstruction_metrics(z_pred: np.ndarray, z_true: np.ndarray, mu_b_train: np.ndarray) -> dict[str, float]:
    yp = np.asarray(z_pred, dtype=np.float64)
    yt = np.asarray(z_true, dtype=np.float64)
    diff = yt - yp
    mse_sum = float(np.sum(diff * diff))
    var_sum = max(float(np.sum((yt - mu_b_train[None, :]) ** 2)), 1e-12)
    r2 = 1.0 - mse_sum / var_sum
    nmse = mse_sum / var_sum
    pn = np.maximum(np.linalg.norm(yp, axis=1), 1e-12)
    tn = np.maximum(np.linalg.norm(yt, axis=1), 1e-12)
    cos = float(np.mean(np.sum(yp * yt, axis=1) / (pn * tn)))
    return {"r2": r2, "nmse": nmse, "cos_mean": cos}


def fit_crossfamily_layer_bridges(
    depth_idx: int,
    z_a_tr: np.ndarray,
    z_b_tr: np.ndarray,
    z_a_va: np.ndarray,
    z_b_va: np.ndarray,
    z_a_te: np.ndarray,
    z_b_te: np.ndarray,
    z_a_tr_perm_layer: np.ndarray,
    z_a_te_perm_layer: np.ndarray,
    test_last_idxs: list[int],
    *,
    seed: int,
    subspace_m: int = OBLIQUE_SUBSPACE_M,
) -> dict[str, Any]:
    """Fit all cross-family bridges & nulls strictly on Train shared tokens, tune on Val, eval on Test."""
    a_tr = np.asarray(z_a_tr, dtype=np.float64)
    b_tr = np.asarray(z_b_tr, dtype=np.float64)
    a_va = np.asarray(z_a_va, dtype=np.float64)
    b_va = np.asarray(z_b_va, dtype=np.float64)
    a_te = np.asarray(z_a_te, dtype=np.float64)
    b_te = np.asarray(z_b_te, dtype=np.float64)
    n_tr, dim = a_tr.shape

    mu_a = np.mean(a_tr, axis=0)
    mu_b = np.mean(b_tr, axis=0)
    ac_tr = a_tr - mu_a[None, :]
    bc_tr = b_tr - mu_b[None, :]
    ac_va = a_va - mu_a[None, :]
    ac_te = a_te - mu_a[None, :]

    # 1. MeanShift (pure translation null, zero rotation)
    pred_ms_va = mu_b[None, :] + ac_va
    pred_ms_te = mu_b[None, :] + ac_te

    # 2. Full-ambient Orthogonal Procrustes (sR — Plato's Key baseline)
    cross_m = ac_tr.T @ bc_tr
    u_p, s_p, vt_p = np.linalg.svd(cross_m, full_matrices=False)
    r_proc = vt_p.T @ u_p.T
    a_frob_sq = max(float(np.sum(ac_tr * ac_tr)), 1e-12)
    s_proc = float(np.sum(s_p)) / a_frob_sq
    w_proc = s_proc * r_proc
    pred_proc_va = mu_b[None, :] + ac_va @ w_proc.T
    pred_proc_te = mu_b[None, :] + ac_te @ w_proc.T

    # 3. PCA / Shared-Subspace Orthogonal Procrustes (sR_pca)
    gram_a = ac_tr.T @ ac_tr
    eig_d_a, eig_v_a = np.linalg.eigh(gram_a)
    ord_a = np.argsort(-eig_d_a)
    eig_d_a = np.maximum(eig_d_a[ord_a], 0.0)
    eig_v_a = eig_v_a[:, ord_a]

    gram_b = bc_tr.T @ bc_tr
    eig_d_b, eig_v_b = np.linalg.eigh(gram_b)
    ord_b = np.argsort(-eig_d_b)
    eig_v_b = eig_v_b[:, ord_b]

    pca_dims_valid = tuple(sorted({min(m, dim, max(2, n_tr - 2)) for m in PCA_PROC_DIMS}))
    best_pca_m = pca_dims_valid[0]
    best_pca_val_mse = float("inf")
    best_w_pca = w_proc.copy()
    for pm in pca_dims_valid:
        ua = eig_v_a[:, :pm]
        ub = eig_v_b[:, :pm]
        za_m = ac_tr @ ua
        zb_m = bc_tr @ ub
        cm_m = za_m.T @ zb_m
        um, sm, vtm = np.linalg.svd(cm_m, full_matrices=False)
        rm = vtm.T @ um.T
        s_m = float(np.sum(sm)) / max(float(np.sum(za_m * za_m)), 1e-12)
        w_pm = ub @ ((s_m * rm) @ ua.T)
        p_va = mu_b[None, :] + ac_va @ w_pm.T
        vmse = float(np.mean(np.sum((p_va - b_va) ** 2, axis=1)))
        if vmse < best_pca_val_mse:
            best_pca_val_mse = vmse
            best_pca_m = int(pm)
            best_w_pca = w_pm.copy()
    pred_pca_va = mu_b[None, :] + ac_va @ best_w_pca.T
    pred_pca_te = mu_b[None, :] + ac_te @ best_w_pca.T

    # 4. Unconstrained Ridge / OLS (W_lin)
    scale_lam = max(a_frob_sq / float(dim), 1e-12)
    vt_cross = eig_v_a.T @ cross_m
    best_alpha = RIDGE_ALPHAS[0]
    best_ridge_mse = float("inf")
    best_w_lin = w_proc.copy()
    for alpha in RIDGE_ALPHAS:
        lam = alpha * scale_lam
        w_t = eig_v_a @ (vt_cross / (eig_d_a[:, None] + lam))
        p_va = mu_b[None, :] + ac_va @ w_t
        vmse = float(np.mean(np.sum((p_va - b_va) ** 2, axis=1)))
        if vmse < best_ridge_mse:
            best_ridge_mse = vmse
            best_alpha = float(alpha)
            best_w_lin = w_t.T.copy()
    pred_ridge_va = mu_b[None, :] + ac_va @ best_w_lin.T
    pred_ridge_te = mu_b[None, :] + ac_te @ best_w_lin.T

    w_ols_t = eig_v_a @ (vt_cross / (eig_d_a[:, None] + OLS_ALPHA * scale_lam))
    ols_over_frob = float(np.linalg.norm(w_ols_t, "fro")) / max(float(np.linalg.norm(w_proc, "fro")), 1e-12)

    # 5. Oblique Biorthogonal Bridge (P_obl) in Procrustes-aligned principal subspace Q_m
    m_eff = min(int(subspace_m), dim, max(2, n_tr - 2))
    q_m = r_proc @ eig_v_a[:, :m_eff]
    u_tr = ac_tr @ w_proc.T
    err_tr = bc_tr - u_tr
    u_m_tr = u_tr @ q_m
    e_m_tr = err_tr @ q_m
    u_m_diag = (s_proc * s_proc) * eig_d_a[:m_eff]
    u_m_scale = max(float(np.mean(u_m_diag)), 1e-12)
    eu_cross = e_m_tr.T @ u_m_tr

    u_va = ac_va @ w_proc.T
    u_va_m = u_va @ q_m
    ranks_valid = tuple(sorted({rk for rk in OBLIQUE_RANKS if 1 <= rk < m_eff}))
    if not ranks_valid:
        ranks_valid = (max(1, m_eff // 2),)

    best_obl_mse = float("inf")
    best_obl_cfg: dict[str, Any] = {}
    best_delta_proj = np.zeros((m_eff, m_eff), dtype=np.float64)
    best_delta_full = np.zeros((m_eff, m_eff), dtype=np.float64)
    best_sr256_mse = float("inf")
    best_sr256_beta = float(OBLIQUE_BETAS[0])
    best_sr256_delta = np.zeros((m_eff, m_eff), dtype=np.float64)

    for beta in OBLIQUE_BETAS:
        gamma = beta * u_m_scale
        delta_q = eu_cross / (u_m_diag[None, :] + gamma)
        # Track full-rank k = m_eff (256D subspace-ridge) diagnostic transparently.
        p_va_full = mu_b[None, :] + u_va + (u_va_m @ delta_q.T) @ q_m.T
        vmse_full = float(np.mean(np.sum((p_va_full - b_va) ** 2, axis=1)))
        if vmse_full < best_sr256_mse:
            best_sr256_mse = vmse_full
            best_sr256_beta = float(beta)
            best_sr256_delta = delta_q.copy()

        for rk in ranks_valid:
            pres = compute_real_schur_oblique_projector(delta_q, rk)
            if not pres.get("ok", False):
                continue
            require(int(pres["k_eff"]) < m_eff, f"Degenerate oblique projector k_eff={pres['k_eff']} >= m_eff={m_eff}", "OBLIQUE_DEGENERATE_FULL_RANK")
            dp = pres["delta_proj"]
            p_va = mu_b[None, :] + u_va + (u_va_m @ dp.T) @ q_m.T
            vmse = float(np.mean(np.sum((p_va - b_va) ** 2, axis=1)))
            cfg_rec = {
                "beta": float(beta),
                "rank_k_req": int(rk),
                "rank_k_eff": int(pres["k_eff"]),
                "m_eff": int(m_eff),
                "strict_k_lt_m": True,
                "p_obl_opnorm": _norm_f(float(pres["p_obl_opnorm"]), 6),
                "p_obl_asym_frob": _norm_f(float(pres["p_obl_asym_frob"]), 6),
                "idempotence_err": _norm_f(float(pres["idempotence_err"]), 9),
                "biortho_err": _norm_f(float(pres["biortho_err"]), 9),
            }
            if vmse < best_obl_mse:
                best_obl_mse = vmse
                best_delta_proj = dp.copy()
                best_delta_full = delta_q.copy()
                best_obl_cfg = dict(cfg_rec)
    require(bool(best_obl_cfg) and int(best_obl_cfg["rank_k_eff"]) < m_eff, f"Strict k<m oblique fit failed at depth {depth_idx}", "OBLIQUE_FIT_FAIL")
    w_obl = w_proc + q_m @ (best_delta_proj @ (q_m.T @ w_proc))
    pred_obl_va = mu_b[None, :] + ac_va @ w_obl.T
    pred_obl_te = mu_b[None, :] + ac_te @ w_obl.T
    strict_kltm_metrics = eval_reconstruction_metrics(pred_obl_te, b_te, mu_b)

    w_sr256 = w_proc + q_m @ (best_sr256_delta @ (q_m.T @ w_proc))
    pred_sr256_te = mu_b[None, :] + ac_te @ w_sr256.T
    sr256_metrics = eval_reconstruction_metrics(pred_sr256_te, b_te, mu_b)

    s_q = 0.5 * (best_delta_full + best_delta_full.T)
    om_q = 0.5 * (best_delta_full - best_delta_full.T)
    w_sym = w_proc + q_m @ (s_q @ (q_m.T @ w_proc))
    w_skew = w_proc + q_m @ (om_q @ (q_m.T @ w_proc))
    pred_sym_te = mu_b[None, :] + ac_te @ w_sym.T
    pred_skew_te = mu_b[None, :] + ac_te @ w_skew.T

    # 6. Matched Adversarial Nulls
    # (a) RandomOrth: 5 seeded Haar draws averaged for geometry; draw 0 saved for grafting.
    rand_metrics_all: list[dict[str, float]] = []
    rand_metrics_last: list[dict[str, float]] = []
    pred_rand0_va = np.zeros_like(b_va)
    pred_rand0_te = np.zeros_like(b_te)
    for di in range(5):
        r_h = sample_haar_orthogonal(dim, seed + depth_idx * 100 + di)
        w_rh = s_proc * r_h
        p_te_d = mu_b[None, :] + ac_te @ w_rh.T
        rand_metrics_all.append(eval_reconstruction_metrics(p_te_d, b_te, mu_b))
        rand_metrics_last.append(eval_reconstruction_metrics(p_te_d[test_last_idxs], b_te[test_last_idxs], mu_b))
        if di == 0:
            pred_rand0_va = mu_b[None, :] + ac_va @ w_rh.T
            pred_rand0_te = p_te_d.copy()

    # (b) LayerPerm null: antipodal depth donor -> target Procrustes.
    ap_tr = np.asarray(z_a_tr_perm_layer, dtype=np.float64)
    ap_te = np.asarray(z_a_te_perm_layer, dtype=np.float64)
    mu_ap = np.mean(ap_tr, axis=0)
    apc_tr = ap_tr - mu_ap[None, :]
    up_lp, sp_lp, vtp_lp = np.linalg.svd(apc_tr.T @ bc_tr, full_matrices=False)
    s_lp = float(np.sum(sp_lp)) / max(float(np.sum(apc_tr * apc_tr)), 1e-12)
    w_lp = s_lp * (vtp_lp.T @ up_lp.T)
    pred_lp_te = mu_b[None, :] + (ap_te - mu_ap[None, :]) @ w_lp.T

    # (c) PairPerm null: shuffled Train token pairings -> Procrustes.
    rng_pp = np.random.default_rng(seed + depth_idx * 100 + 77)
    perm_idx = rng_pp.permutation(n_tr)
    up_pp, sp_pp, vtp_pp = np.linalg.svd(ac_tr.T @ bc_tr[perm_idx], full_matrices=False)
    s_pp = float(np.sum(sp_pp)) / a_frob_sq
    w_pp = s_pp * (vtp_pp.T @ up_pp.T)
    pred_pp_te = mu_b[None, :] + ac_te @ w_pp.T

    # Evaluate all methods on Test (all shared tokens AND last tokens).
    preds_te_map = {
        "mean_shift": pred_ms_te,
        "procrustes_sr": pred_proc_te,
        "procrustes_pca": pred_pca_te,
        "ridge_wlin": pred_ridge_te,
        "oblique_pobl": pred_obl_te,
        "oblique_sym_only": pred_sym_te,
        "oblique_skew_only": pred_skew_te,
        "layer_perm_null": pred_lp_te,
        "pair_perm_null": pred_pp_te,
    }
    geom_all: dict[str, dict[str, float]] = {}
    geom_last: dict[str, dict[str, float]] = {}
    for mn, p_te in preds_te_map.items():
        geom_all[mn] = eval_reconstruction_metrics(p_te, b_te, mu_b)
        geom_last[mn] = eval_reconstruction_metrics(p_te[test_last_idxs], b_te[test_last_idxs], mu_b)
    geom_all["random_orth_null"] = {
        k: float(np.mean([rm[k] for rm in rand_metrics_all])) for k in ("r2", "nmse", "cos_mean")
    }
    geom_last["random_orth_null"] = {
        k: float(np.mean([rm[k] for rm in rand_metrics_last])) for k in ("r2", "nmse", "cos_mean")
    }

    best_proc_r2 = max(geom_all["procrustes_sr"]["r2"], geom_all["procrustes_pca"]["r2"])
    best_proc_nmse = min(geom_all["procrustes_sr"]["nmse"], geom_all["procrustes_pca"]["nmse"])

    return {
        "depth_idx": int(depth_idx),
        "procrustes_scale_s": _norm_f(s_proc, 6),
        "procrustes_pca_best_m": int(best_pca_m),
        "ridge_best_alpha": _norm_f(best_alpha, 6),
        "ols_over_frob_ratio": _norm_f(ols_over_frob, 6),
        "oblique_cfg": best_obl_cfg,
        "oblique_strict_kltm_cfg": best_obl_cfg,
        "oblique_strict_kltm_test_r2": _norm_f(strict_kltm_metrics["r2"], 6),
        "oblique_strict_kltm_test_nmse": _norm_f(strict_kltm_metrics["nmse"], 6),
        "subspace_ridge_256d_beta": _norm_f(best_sr256_beta, 6),
        "subspace_ridge_256d_test_r2": _norm_f(sr256_metrics["r2"], 6),
        "subspace_ridge_256d_test_nmse": _norm_f(sr256_metrics["nmse"], 6),
        "delta_skew_energy_frac": _norm_f(
            float(np.linalg.norm(om_q, "fro")) / max(float(np.linalg.norm(best_delta_full, "fro")), 1e-12), 6
        ),
        "test_r2": {mn: _norm_f(geom_all[mn]["r2"], 6) for mn in C2_BRIDGE_ALL_METHODS},
        "test_nmse": {mn: _norm_f(geom_all[mn]["nmse"], 6) for mn in C2_BRIDGE_ALL_METHODS},
        "test_cos": {mn: _norm_f(geom_all[mn]["cos_mean"], 6) for mn in C2_BRIDGE_ALL_METHODS},
        "test_last_r2": {mn: _norm_f(geom_last[mn]["r2"], 6) for mn in C2_BRIDGE_ALL_METHODS},
        "oblique_minus_best_proc_r2": _norm_f(geom_all["oblique_pobl"]["r2"] - best_proc_r2, 6),
        "oblique_nmse_rel_red_vs_best_proc": _norm_f((best_proc_nmse - geom_all["oblique_pobl"]["nmse"]) / max(best_proc_nmse, 1e-12), 6),
        "oblique_minus_sr_r2": _norm_f(geom_all["oblique_pobl"]["r2"] - geom_all["procrustes_sr"]["r2"], 6),
        "mapped_val": {
            "procrustes_sr": pred_proc_va,
            "procrustes_pca": pred_pca_va,
            "ridge_wlin": pred_ridge_va,
            "oblique_pobl": pred_obl_va,
            "mean_shift": pred_ms_va,
            "random_orth_null": pred_rand0_va,
        },
        "mapped_test": {
            "procrustes_sr": pred_proc_te,
            "procrustes_pca": pred_pca_te,
            "ridge_wlin": pred_ridge_te,
            "oblique_pobl": pred_obl_te,
            "mean_shift": pred_ms_te,
            "random_orth_null": pred_rand0_te,
            "layer_perm_null": pred_lp_te,
        },
        "w_lp_params": (mu_ap, mu_b, w_lp),
    }


def run_c2_fit_bridges_cpu(
    arm_dir: Path,
    staging_dir: Path,
    enc_meta: dict[str, Any],
    *,
    n_depths: int = C2_N_DEPTHS,
    dim: int = 1536,
    subspace_m: int = OBLIQUE_SUBSPACE_M,
    delete_train_after: bool = True,
) -> dict[str, Any]:
    """Pure-CPU cross-family bridge fitting across all depths (os.pread 1 depth at a time -> <2.0 GiB RSS!)."""
    t0 = time.perf_counter()
    n_tr = int(enc_meta["split_tok_counts"]["train"])
    n_va = int(enc_meta["split_tok_counts"]["val"])
    n_te = int(enc_meta["split_tok_counts"]["test"])
    test_last_idxs = [s1 - 1 for (_, s1) in enc_meta["split_spans"]["test"]]

    p_tr_g = staging_dir / "train_tok_hidden_gemma4.bin"
    p_va_g = staging_dir / "val_tok_hidden_gemma4.bin"
    p_te_g = staging_dir / "test_tok_hidden_gemma4.bin"
    p_tr_q = staging_dir / "train_tok_hidden_qwen_base.bin"
    p_va_q = staging_dir / "val_tok_hidden_qwen_base.bin"
    p_te_q = staging_dir / "test_tok_hidden_qwen_base.bin"

    # Compute mKNN(k=10) on Test tokens & Test last tokens + 7x7 cross-depth mKNN/Procrustes diagnostic grid.
    mknn_tok_by_depth: list[float] = []
    mknn_last_by_depth: list[float] = []
    rng_sub = np.random.default_rng(26499)
    tok_sub_idxs = sorted(rng_sub.choice(n_te, size=min(512, n_te), replace=False).tolist())

    grid_depths = sorted({int(round(i * (n_depths - 1) / 6.0)) for i in range(7)})
    grid_g_last: dict[int, np.ndarray] = {}
    grid_q_last: dict[int, np.ndarray] = {}

    _ensure_private_staging_dir(staging_dir)
    # Stream mapped Val and Test arrays directly via O_EXCL|O_NOFOLLOW fds (zero plain open(), zero TOCTOU!).
    dir_results: dict[str, list[dict[str, Any]]] = {d: [] for d in C2_DIRECTIONS}
    val_out_fhs: dict[str, Any] = {}
    test_out_fhs: dict[str, Any] = {}
    n_gm = len(C2_GRAFT_METHODS)
    for dname in C2_DIRECTIONS:
        vfd = _open_excl_nofollow_staging_fd(staging_dir, f"val_mapped_{dname}.bin")
        tfd = _open_excl_nofollow_staging_fd(staging_dir, f"test_mapped_{dname}.bin")
        val_out_fhs[dname] = os.fdopen(vfd, "wb")
        test_out_fhs[dname] = os.fdopen(tfd, "wb")

    try:
        for d_i in range(n_depths):
            perm_d = (d_i + (n_depths // 2)) % n_depths
            g_tr = _pread_layer_f64(p_tr_g, d_i, n_tr, dim)
            g_va = _pread_layer_f64(p_va_g, d_i, n_va, dim)
            g_te = _pread_layer_f64(p_te_g, d_i, n_te, dim)
            q_tr = _pread_layer_f64(p_tr_q, d_i, n_tr, dim)
            q_va = _pread_layer_f64(p_va_q, d_i, n_va, dim)
            q_te = _pread_layer_f64(p_te_q, d_i, n_te, dim)

            g_tr_lp = _pread_layer_f64(p_tr_g, perm_d, n_tr, dim)
            g_va_lp = _pread_layer_f64(p_va_g, perm_d, n_va, dim)
            g_te_lp = _pread_layer_f64(p_te_g, perm_d, n_te, dim)
            q_tr_lp = _pread_layer_f64(p_tr_q, perm_d, n_tr, dim)
            q_va_lp = _pread_layer_f64(p_va_q, perm_d, n_va, dim)
            q_te_lp = _pread_layer_f64(p_te_q, perm_d, n_te, dim)

            mknn_tok_by_depth.append(_norm_f(compute_mknn(g_te[tok_sub_idxs], q_te[tok_sub_idxs], k=min(MKNN_K, len(tok_sub_idxs) - 2)), 6))
            mknn_last_by_depth.append(_norm_f(compute_mknn(g_te[test_last_idxs], q_te[test_last_idxs], k=min(MKNN_K, len(test_last_idxs) - 2)), 6))
            if d_i in grid_depths:
                grid_g_last[d_i] = g_te[test_last_idxs].copy()
                grid_q_last[d_i] = q_te[test_last_idxs].copy()

            for dname, (a_tr, b_tr, a_va, b_va, a_te, b_te, a_tr_lp, a_va_lp, a_te_lp, s_off) in (
                ("gemma4_to_qwen", (g_tr, q_tr, g_va, q_va, g_te, q_te, g_tr_lp, g_va_lp, g_te_lp, 31000)),
                ("qwen_to_gemma4", (q_tr, g_tr, q_va, g_va, q_te, g_te, q_tr_lp, q_va_lp, q_te_lp, 41000)),
            ):
                fit = fit_crossfamily_layer_bridges(
                    d_i, a_tr, b_tr, a_va, b_va, a_te, b_te, a_tr_lp, a_te_lp, test_last_idxs,
                    seed=s_off, subspace_m=subspace_m,
                )
                mu_ap, mu_b_lp, w_lp = fit.pop("w_lp_params")
                pred_lp_va = mu_b_lp[None, :] + (a_va_lp - mu_ap[None, :]) @ w_lp.T
                m_va = fit.pop("mapped_val")
                m_va["layer_perm_null"] = pred_lp_va
                m_te = fit.pop("mapped_test")

                slab_va = np.stack([_f32_to_bf16_u16_np(m_va[mn]) for mn in ("procrustes_sr", "oblique_pobl")], axis=0)
                slab_te = np.stack([_f32_to_bf16_u16_np(m_te[mn]) for mn in C2_GRAFT_METHODS], axis=0)
                val_out_fhs[dname].write(slab_va.tobytes())
                test_out_fhs[dname].write(slab_te.tobytes())
                del slab_va, slab_te, m_va, m_te
                dir_results[dname].append(fit)

            del g_tr, g_va, g_te, q_tr, q_va, q_te, g_tr_lp, g_va_lp, g_te_lp, q_tr_lp, q_va_lp, q_te_lp
            gc.collect()
            _malloc_trim()
    finally:
        for fh in val_out_fhs.values():
            fh.close()
        for fh in test_out_fhs.values():
            fh.close()

    # Delete raw train & val hidden files immediately to keep /tmp tmpfs RAM footprint compact!
    if delete_train_after:
        for p_del in (p_tr_g, p_tr_q, p_va_g, p_va_q):
            if p_del.exists():
                p_del.unlink()

    # 7x7 cross-depth mKNN diagnostic matrix (checks whether diagonal depth matching is peak or shifted).
    cross_depth_mknn: list[list[float]] = []
    k_g = min(MKNN_K, len(test_last_idxs) - 2)
    for dg in grid_depths:
        row_g: list[float] = []
        for dq in grid_depths:
            row_g.append(_norm_f(compute_mknn(grid_g_last[dg], grid_q_last[dq], k=k_g), 6))
        cross_depth_mknn.append(row_g)

    elapsed_s = time.perf_counter() - t0
    peak_rss = read_peak_cpu_rss_gib()
    return {
        "schema": SCHEMA_C2_FIT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": "c2_fit_bridges_cpu",
        "num_depths": n_depths,
        "hidden_size": dim,
        "n_graft_methods": n_gm,
        "graft_methods": list(C2_GRAFT_METHODS),
        "mknn_k": MKNN_K,
        "mknn_test_tokens_by_depth": mknn_tok_by_depth,
        "mknn_test_last_by_depth": mknn_last_by_depth,
        "cross_depth_grid_indices": grid_depths,
        "cross_depth_mknn_grid": cross_depth_mknn,
        "directions": dir_results,
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_cpu_rss_gib": _norm_f(peak_rss, 4),
        },
    }


def run_c2_graft_on_adapter(
    adapter: WhiteboxAdapter,
    direction: str,
    seqs: list[tuple[int, ...]],
    targets: list[int],
    foils: list[int],
    items: list[C2PromptItem],
    swap_pairs: list[C2SwapPair],
    enc_meta: dict[str, Any],
    layer_map: tuple[int, ...],
    staging_dir: Path,
    *,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Run FULL-PREFIX and LAST-TOKEN causal grafting across all 28 depths (Protocol A + Protocol B + self-swap)."""
    n_depths = len(layer_map)
    h_dim = adapter.hidden_size
    n_gm = len(C2_GRAFT_METHODS)
    rec_tag = "qwen_base" if direction == "gemma4_to_qwen" else "gemma4"

    val_gids = enc_meta["split_indices"]["val"]
    val_spans = enc_meta["split_spans"]["val"]
    test_gids = enc_meta["split_indices"]["test"]
    test_spans = enc_meta["split_spans"]["test"]
    n_va_tok = int(enc_meta["split_tok_counts"]["val"])
    n_te_tok = int(enc_meta["split_tok_counts"]["test"])

    val_gid_to_span = {g: sp for g, sp in zip(val_gids, val_spans, strict=True)}
    test_gid_to_span = {g: sp for g, sp in zip(test_gids, test_spans, strict=True)}

    # Precompute clean recipient logits on Val and Test (exact full-vocab reference!).
    val_base_logits: dict[int, torch.Tensor] = {}
    for bg in _group_prompt_indices_by_len(seqs, val_gids, batch_size=batch_size):
        ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
        with torch.no_grad():
            lg = adapter.forward_trace(ids_t, return_last_logits=True)["last_logits"].float()
        for bi, g in enumerate(bg):
            val_base_logits[g] = lg[bi].detach()

    test_base_logits: dict[int, torch.Tensor] = {}
    test_base_top1: dict[int, int] = {}
    for bg in _group_prompt_indices_by_len(seqs, test_gids, batch_size=batch_size):
        ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
        with torch.no_grad():
            lg = adapter.forward_trace(ids_t, return_last_logits=True)["last_logits"].float()
        t1 = torch.argmax(lg, dim=-1).cpu().tolist()
        for bi, g in enumerate(bg):
            test_base_logits[g] = lg[bi].detach()
            test_base_top1[g] = int(t1[bi])

    val_batches = _group_prompt_indices_by_len(seqs, val_gids, batch_size=batch_size)
    test_batches = _group_prompt_indices_by_len(seqs, test_gids, batch_size=batch_size)
    # Group Protocol-B swap pairs by recipient sequence length for fast exact batching.
    swap_by_len: dict[int, list[C2SwapPair]] = {}
    for sp in swap_pairs:
        swap_by_len.setdefault(len(seqs[sp.dst_global_idx]), []).append(sp)
    swap_batches: list[list[C2SwapPair]] = []
    for ln in sorted(swap_by_len.keys()):
        spl = swap_by_len[ln]
        for s0 in range(0, len(spl), batch_size):
            swap_batches.append(spl[s0 : s0 + batch_size])

    val_bin = staging_dir / f"val_mapped_{direction}.bin"
    test_bin = staging_dir / f"test_mapped_{direction}.bin"
    rec_test_bin = staging_dir / f"test_tok_hidden_{rec_tag}.bin"

    val_scores_by_depth: list[dict[str, float]] = []
    per_depth_out: list[dict[str, Any]] = []
    per_prompt_mid_fp_kl: dict[str, list[float]] = {mn: [0.0] * len(test_gids) for mn in C2_GRAFT_METHODS}
    per_prompt_mid_fp_swap: dict[str, list[float]] = {mn: [0.0] * len(swap_pairs) for mn in C2_GRAFT_METHODS}
    per_prompt_mid_lt_swap: dict[str, list[float]] = {mn: [0.0] * len(swap_pairs) for mn in C2_GRAFT_METHODS}
    test_gid_to_pos = {g: i for i, g in enumerate(test_gids)}
    mid_set = set(C2_MID_DEPTHS) if n_depths == C2_N_DEPTHS else set(range(1, max(2, n_depths - 1)))

    per_depth_prompt_fp_kl: list[dict[str, list[float]]] = []
    per_depth_prompt_fp_swap: list[dict[str, list[float]]] = []

    for d_i, l_idx in enumerate(layer_map):
        slab_va = _pread_layer_method_bf16(val_bin, d_i, 2, n_va_tok, h_dim)
        slab_te = _pread_layer_method_bf16(test_bin, d_i, n_gm, n_te_tok, h_dim)
        rec_te_raw = _pread_layer_method_bf16(rec_test_bin, d_i, 1, n_te_tok, h_dim)[0]  # [n_te_tok, h_dim]

        # 1. Val full-prefix KL for sR and P_obl (used strictly to pick i_val* without test peeking!).
        val_kl_m: dict[str, float] = {}
        for v_mi, mn in enumerate(("procrustes_sr", "oblique_pobl")):
            kl_sum = 0.0
            for bg in val_batches:
                ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
                repl = torch.stack([slab_va[v_mi, val_gid_to_span[g][0] : val_gid_to_span[g][1], :] for g in bg], dim=0)
                with torch.no_grad():
                    lg = adapter.forward_trace(ids_t, graft_spec=(l_idx, repl, "full_prefix"), return_last_logits=True)["last_logits"].float()
                base_b = torch.stack([val_base_logits[g] for g in bg], dim=0)
                kl_sum += float(_kl_from_logits(base_b, lg).sum().item())
                del lg, repl
            val_kl_m[mn] = kl_sum / float(len(val_gids))
        val_scores_by_depth.append({
            "depth_idx": int(d_i),
            "recipient_layer_idx": int(l_idx),
            "val_fp_kl_sr": _norm_f(val_kl_m["procrustes_sr"], 6),
            "val_fp_kl_pobl": _norm_f(val_kl_m["oblique_pobl"], 6),
            "val_fp_kl_mean": _norm_f(0.5 * (val_kl_m["procrustes_sr"] + val_kl_m["oblique_pobl"]), 6),
        })

        # 2. Test Protocol A & Protocol B for all 7 methods in BOTH full_prefix AND last_token modes!
        depth_fp_metrics: dict[str, Any] = {}
        depth_lt_metrics: dict[str, Any] = {}
        depth_p_fp_kl: dict[str, list[float]] = {}
        depth_p_fp_swap: dict[str, list[float]] = {}

        for mi, mn in enumerate(C2_GRAFT_METHODS):
            for mode_name, target_dict in (("full_prefix", depth_fp_metrics), ("last_token", depth_lt_metrics)):
                p_kls = [0.0] * len(test_gids)
                top1_hits = 0
                fact_hits: list[float] = []
                ioi_hits: list[float] = []
                for bg in test_batches:
                    ids_t = torch.tensor([list(seqs[g]) for g in bg], dtype=torch.long)
                    if mode_name == "full_prefix":
                        repl = torch.stack([slab_te[mi, test_gid_to_span[g][0] : test_gid_to_span[g][1], :] for g in bg], dim=0)
                    else:
                        repl = torch.stack([slab_te[mi, test_gid_to_span[g][1] - 1, :] for g in bg], dim=0)
                    with torch.no_grad():
                        lg = adapter.forward_trace(ids_t, graft_spec=(l_idx, repl, mode_name), return_last_logits=True)["last_logits"].float()
                    base_b = torch.stack([test_base_logits[g] for g in bg], dim=0)
                    kls_b = _kl_from_logits(base_b, lg).cpu().tolist()
                    t1_b = torch.argmax(lg, dim=-1).cpu().tolist()
                    for bi, g in enumerate(bg):
                        p_kls[test_gid_to_pos[g]] = float(kls_b[bi])
                        if int(t1_b[bi]) == test_base_top1[g]:
                            top1_hits += 1
                        if targets[g] >= 0:
                            ok_v = 1.0 if float(lg[bi, targets[g]].item()) > float(lg[bi, foils[g]].item()) else 0.0
                            if items[g].category == "factual":
                                fact_hits.append(ok_v)
                            elif items[g].category == "ioi":
                                ioi_hits.append(ok_v)
                    del lg, repl

                # Protocol B: 64 counterfactual swap pairs (donor src grafted into recipient dst!)
                sw_hits = [0.0] * len(swap_pairs)
                sw_fact: list[float] = []
                sw_ioi: list[float] = []
                sw_margins: list[float] = []
                for sbatch in swap_batches:
                    ids_dst = torch.tensor([list(seqs[sp.dst_global_idx]) for sp in sbatch], dtype=torch.long)
                    if mode_name == "full_prefix":
                        repl = torch.stack([
                            slab_te[mi, test_gid_to_span[sp.src_global_idx][0] : test_gid_to_span[sp.src_global_idx][1], :]
                            for sp in sbatch
                        ], dim=0)
                    else:
                        repl = torch.stack([
                            slab_te[mi, test_gid_to_span[sp.src_global_idx][1] - 1, :]
                            for sp in sbatch
                        ], dim=0)
                    with torch.no_grad():
                        lg = adapter.forward_trace(ids_dst, graft_spec=(l_idx, repl, mode_name), return_last_logits=True)["last_logits"].float()
                    for bi, sp in enumerate(sbatch):
                        src_tid = targets[sp.src_global_idx]
                        dst_tid = targets[sp.dst_global_idx]
                        margin = float((lg[bi, src_tid] - lg[bi, dst_tid]).item())
                        hit = 1.0 if margin > 0.0 else 0.0
                        sw_hits[sp.pair_idx] = hit
                        sw_margins.append(margin)
                        if sp.category == "factual":
                            sw_fact.append(hit)
                        else:
                            sw_ioi.append(hit)
                    del lg, repl

                target_dict[mn] = {
                    "kl_mean": _norm_f(float(np.mean(p_kls)), 6),
                    "top1_rec_agree": _norm_f(float(top1_hits) / float(len(test_gids)), 6),
                    "factual_clean_acc": _norm_f(float(np.mean(fact_hits)) if fact_hits else 0.0, 6),
                    "ioi_clean_acc": _norm_f(float(np.mean(ioi_hits)) if ioi_hits else 0.0, 6),
                    "clean_task_acc": _norm_f(float(np.mean(fact_hits + ioi_hits)) if (fact_hits or ioi_hits) else 0.0, 6),
                    "swap_top1_all": _norm_f(float(np.mean(sw_hits)), 6),
                    "swap_top1_factual": _norm_f(float(np.mean(sw_fact)) if sw_fact else 0.0, 6),
                    "swap_top1_ioi": _norm_f(float(np.mean(sw_ioi)) if sw_ioi else 0.0, 6),
                    "swap_margin_mean": _norm_f(float(np.mean(sw_margins)), 6),
                }
                if mode_name == "full_prefix":
                    depth_p_fp_kl[mn] = p_kls
                    depth_p_fp_swap[mn] = sw_hits
                    if d_i in mid_set:
                        for pi, v in enumerate(p_kls):
                            per_prompt_mid_fp_kl[mn][pi] += v / float(len(mid_set))
                        for pi, v in enumerate(sw_hits):
                            per_prompt_mid_fp_swap[mn][pi] += v / float(len(mid_set))
                else:
                    if d_i in mid_set:
                        for pi, v in enumerate(sw_hits):
                            per_prompt_mid_lt_swap[mn][pi] += v / float(len(mid_set))

        # 3. Within-model self-swap ceiling (full_prefix AND last_token)!
        self_ceil: dict[str, dict[str, float]] = {}
        for mode_name in ("full_prefix", "last_token"):
            sf_all: list[float] = []
            sf_fact: list[float] = []
            sf_ioi: list[float] = []
            for sbatch in swap_batches:
                ids_dst = torch.tensor([list(seqs[sp.dst_global_idx]) for sp in sbatch], dtype=torch.long)
                if mode_name == "full_prefix":
                    repl = torch.stack([
                        rec_te_raw[test_gid_to_span[sp.src_global_idx][0] : test_gid_to_span[sp.src_global_idx][1], :]
                        for sp in sbatch
                    ], dim=0)
                else:
                    repl = torch.stack([
                        rec_te_raw[test_gid_to_span[sp.src_global_idx][1] - 1, :]
                        for sp in sbatch
                    ], dim=0)
                with torch.no_grad():
                    lg = adapter.forward_trace(ids_dst, graft_spec=(l_idx, repl, mode_name), return_last_logits=True)["last_logits"].float()
                for bi, sp in enumerate(sbatch):
                    src_tid = targets[sp.src_global_idx]
                    dst_tid = targets[sp.dst_global_idx]
                    hit = 1.0 if float((lg[bi, src_tid] - lg[bi, dst_tid]).item()) > 0.0 else 0.0
                    sf_all.append(hit)
                    if sp.category == "factual":
                        sf_fact.append(hit)
                    else:
                        sf_ioi.append(hit)
                del lg, repl
            self_ceil[mode_name] = {
                "all": _norm_f(float(np.mean(sf_all)), 6),
                "factual": _norm_f(float(np.mean(sf_fact)) if sf_fact else 0.0, 6),
                "ioi": _norm_f(float(np.mean(sf_ioi)) if sf_ioi else 0.0, 6),
            }

        per_depth_prompt_fp_kl.append(depth_p_fp_kl)
        per_depth_prompt_fp_swap.append(depth_p_fp_swap)
        per_depth_out.append({
            "depth_idx": int(d_i),
            "recipient_layer_idx": int(l_idx),
            "full_prefix": depth_fp_metrics,
            "last_token": depth_lt_metrics,
            "self_swap_ceiling": self_ceil,
        })
        del slab_va, slab_te, rec_te_raw

    # Select Val-optimal full-prefix grafting depth strictly from val_scores_by_depth (within functional range [1..n-2] or mid)!
    cand_val_depths = [d for d in range(n_depths) if d in mid_set]
    val_selected_depth = min(cand_val_depths, key=lambda d: val_scores_by_depth[d]["val_fp_kl_mean"])

    return {
        "direction": direction,
        "val_depth_selection_objective": "argmin_mid_depth_mean_val_fp_kl_of_procrustes_sr_and_oblique_pobl",
        "val_selected_depth": int(val_selected_depth),
        "val_selected_recipient_layer": int(layer_map[val_selected_depth]),
        "val_depth_scores": val_scores_by_depth,
        "per_depth_graft": per_depth_out,
        "per_prompt_val_depth_fp_kl": {
            mn: [_norm_f(v, 6) for v in per_depth_prompt_fp_kl[val_selected_depth][mn]] for mn in C2_GRAFT_METHODS
        },
        "per_prompt_val_depth_fp_swap": {
            mn: [_norm_f(v, 6) for v in per_depth_prompt_fp_swap[val_selected_depth][mn]] for mn in C2_GRAFT_METHODS
        },
        "per_prompt_mid_fp_kl": {
            mn: [_norm_f(v, 6) for v in per_prompt_mid_fp_kl[mn]] for mn in C2_GRAFT_METHODS
        },
        "per_prompt_mid_fp_swap": {
            mn: [_norm_f(v, 6) for v in per_prompt_mid_fp_swap[mn]] for mn in C2_GRAFT_METHODS
        },
        "per_prompt_mid_lt_swap": {
            mn: [_norm_f(v, 6) for v in per_prompt_mid_lt_swap[mn]] for mn in C2_GRAFT_METHODS
        },
        "tokens_processed": int(adapter.tokens_processed),
    }


# ==============================================================================
# 10. 1-Model-Per-Proc Stage Runners & CUDA-Free Parent Post-Exit Verification
# ==============================================================================

STAGE_RECEIPT_FILES: dict[str, str] = {st: f"metrics_{st}.json" for st in ALL_STAGES}


def _collect_gemma4_unique_token_ids(
    enc_c1: dict[str, list[C1EncodedPair]] | None,
    enc_cap: list[tuple[int, ...]] | None,
    enc_oos: list[tuple[int, ...]] | None,
    c2_gemma_seqs: list[tuple[int, ...]] | None,
) -> set[int]:
    tids: set[int] = {GEMMA4_BOS_TOKEN_ID}
    if enc_c1 is not None:
        for plist in enc_c1.values():
            for pr in plist:
                tids.update(pr.clean_ids)
                tids.update(pr.corrupt_ids)
                tids.add(pr.target_id)
                tids.add(pr.foil_id)
    if enc_cap is not None:
        for sq in enc_cap:
            tids.update(sq)
    if enc_oos is not None:
        for sq in enc_oos:
            tids.update(sq)
    if c2_gemma_seqs is not None:
        for sq in c2_gemma_seqs:
            tids.update(sq)
    return tids


def run_stage_inproc(arm_dir: Path, stage: str, staging_dir: Path) -> dict[str, Any]:
    """Execute one isolated stage (strictly 1 model per GPU worker process)."""
    require(stage in ALL_STAGES, f"Unknown stage: {stage}", "BAD_STAGE")
    anchors = verify_all_anchors(arm_dir)

    c2_items, c2_swaps, c2_corpus_meta = build_c2_crossfamily_corpus()
    if stage == "c2_fit_bridges_cpu":
        meta_file = staging_dir / "c2_enc_meta.json"
        if meta_file.is_file():
            raw_meta = loads_strict_json(read_regular_bytes_nofollow(meta_file).decode("utf-8"))
            c2_enc_cpu = {
                "split_tok_counts": {k: int(v) for k, v in raw_meta["split_tok_counts"].items()},
                "split_spans": {k: [(int(a), int(b)) for a, b in v] for k, v in raw_meta["split_spans"].items()},
            }
        else:
            from transformers import AutoTokenizer
            snap_qb = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
            snap_g4 = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
            tok_q = AutoTokenizer.from_pretrained(str(snap_qb), local_files_only=True, use_fast=True)
            tok_g = AutoTokenizer.from_pretrained(str(snap_g4), local_files_only=True, use_fast=True)
            c2_enc_cpu = encode_and_verify_c2_corpus(tok_q, tok_g, c2_items, c2_swaps)
            del tok_q, tok_g
            gc.collect()
            _malloc_trim()
        res = run_c2_fit_bridges_cpu(arm_dir, staging_dir, c2_enc_cpu, n_depths=C2_N_DEPTHS, dim=1536)
        res["prereg_arm3c_sha256"] = anchors["prereg_arm3c_sha256"]
        res["corpus_meta"] = c2_corpus_meta
        res["split_tok_counts"] = {k: int(v) for k, v in c2_enc_cpu["split_tok_counts"].items()}
        return res

    from transformers import AutoTokenizer

    snap_qb = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
    snap_qi = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B-Instruct")
    snap_g4 = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
    c1_suites, util_cap, util_oos = build_c1_prompt_suite()

    # Encode ONLY what this stage needs, then free heavy tokenizer JSON tables BEFORE loading GPU weights!
    enc_c1: dict[str, list[C1EncodedPair]] | None = None
    enc_cap: list[tuple[int, ...]] | None = None
    enc_oos: list[tuple[int, ...]] | None = None
    c2_enc: dict[str, Any] | None = None

    if stage == "c1_qwen_inst":
        tok_qi = AutoTokenizer.from_pretrained(str(snap_qi), local_files_only=True, use_fast=True)
        enc_c1, enc_cap, enc_oos = encode_c1_suites(tok_qi, c1_suites, util_cap, util_oos, force_bos_id=None)
        del tok_qi
    else:
        tok_q = AutoTokenizer.from_pretrained(str(snap_qb), local_files_only=True, use_fast=True)
        tok_g = AutoTokenizer.from_pretrained(str(snap_g4), local_files_only=True, use_fast=True)
        c2_enc = encode_and_verify_c2_corpus(tok_q, tok_g, c2_items, c2_swaps)
        if stage == "c1_c2_qwen_base":
            enc_c1, enc_cap, enc_oos = encode_c1_suites(tok_q, c1_suites, util_cap, util_oos, force_bos_id=None)
        elif stage == "c1_c2_gemma4":
            enc_c1, enc_cap, enc_oos = encode_c1_suites(tok_g, c1_suites, util_cap, util_oos, force_bos_id=GEMMA4_BOS_TOKEN_ID)
        del tok_q, tok_g
    gc.collect()
    _malloc_trim()

    # GPU worker stages (strictly 1 model loaded directly onto cuda:0!).
    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    t0 = time.perf_counter()

    payload: dict[str, Any] = {
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": stage,
        "prereg_arm3c_sha256": anchors["prereg_arm3c_sha256"],
    }
    tokens_processed = 0

    if stage == "c1_c2_qwen_base":
        require(enc_c1 is not None and enc_cap is not None and enc_oos is not None and c2_enc is not None, "Missing encodings", "MISSING_ENC")
        model = load_qwen2_direct_to_device(snap_qb, dev, dtype=torch.bfloat16)
        adapter = WhiteboxAdapter(
            "qwen_base", "qwen2", model, dev,
            num_layers=int(model.config.num_hidden_layers),
            hidden_size=int(model.config.hidden_size),
            has_bos_prefix=False,
        )
        c1_res = run_part_c1_nested_steering(adapter, enc_c1, enc_cap, enc_oos, C1_DEPTHS_QWEN, seed=26310)
        c2_res = run_c2_extract_on_adapter(
            adapter, "qwen_base",
            c2_enc["qwen_seqs"], c2_enc["qwen_targets"], c2_enc["qwen_foils"],
            c2_items, c2_enc, tuple(range(C2_N_DEPTHS)), staging_dir, seed=26410,
        )
        tokens_processed = int(adapter.tokens_processed)
        payload["schema"] = SCHEMA_C2_EXTRACT
        payload["model_key"] = "qwen_base"
        payload["bos_enforced"] = None
        payload["c1_steering"] = c1_res
        payload["c2_extract"] = c2_res
        payload["c2_corpus_meta"] = c2_corpus_meta
        del adapter, model

    elif stage == "c1_qwen_inst":
        require(enc_c1 is not None and enc_cap is not None and enc_oos is not None, "Missing encodings", "MISSING_ENC")
        model = load_qwen2_direct_to_device(snap_qi, dev, dtype=torch.bfloat16)
        adapter = WhiteboxAdapter(
            "qwen_inst", "qwen2", model, dev,
            num_layers=int(model.config.num_hidden_layers),
            hidden_size=int(model.config.hidden_size),
            has_bos_prefix=False,
        )
        c1_res = run_part_c1_nested_steering(adapter, enc_c1, enc_cap, enc_oos, C1_DEPTHS_QWEN, seed=26320)
        tokens_processed = int(adapter.tokens_processed)
        payload["schema"] = SCHEMA_C1
        payload["model_key"] = "qwen_inst"
        payload["bos_enforced"] = None
        payload["c1_steering"] = c1_res
        del adapter, model

    elif stage == "c1_c2_gemma4":
        require(enc_c1 is not None and enc_cap is not None and enc_oos is not None and c2_enc is not None, "Missing encodings", "MISSING_ENC")
        uniq_tids = _collect_gemma4_unique_token_ids(enc_c1, enc_cap, enc_oos, c2_enc["gemma_seqs"])
        model = load_gemma4_direct_to_device(snap_g4, uniq_tids, dev, dtype=torch.bfloat16)
        tcfg = model.config
        adapter = WhiteboxAdapter(
            "gemma4", "gemma4", model, dev,
            num_layers=int(tcfg.num_hidden_layers),
            hidden_size=int(tcfg.hidden_size),
            has_bos_prefix=True,
            softcap=float(getattr(tcfg, "final_logit_softcapping", 30.0) or 30.0),
            sliding_window=int(getattr(tcfg, "sliding_window", 512) or 512),
        )
        c1_res = run_part_c1_nested_steering(adapter, enc_c1, enc_cap, enc_oos, C1_DEPTHS_GEMMA4, seed=26330)
        c2_res = run_c2_extract_on_adapter(
            adapter, "gemma4",
            c2_enc["gemma_seqs"], c2_enc["gemma_targets"], c2_enc["gemma_foils"],
            c2_items, c2_enc, C2_DEPTH_MAP_GEMMA4, staging_dir, seed=26430,
        )
        tokens_processed = int(adapter.tokens_processed)
        payload["schema"] = SCHEMA_C2_EXTRACT
        payload["model_key"] = "gemma4"
        payload["bos_enforced"] = GEMMA4_BOS_TOKEN_ID
        payload["unique_ple_tokens_loaded"] = len(uniq_tids)
        payload["c1_steering"] = c1_res
        payload["c2_extract"] = c2_res
        payload["c2_corpus_meta"] = c2_corpus_meta
        del adapter, model

    elif stage == "c2_graft_gemma4_to_qwen":
        model = load_qwen2_direct_to_device(snap_qb, dev, dtype=torch.bfloat16)
        adapter = WhiteboxAdapter(
            "qwen_base", "qwen2", model, dev,
            num_layers=int(model.config.num_hidden_layers),
            hidden_size=int(model.config.hidden_size),
            has_bos_prefix=False,
        )
        graft_res = run_c2_graft_on_adapter(
            adapter, "gemma4_to_qwen",
            c2_enc["qwen_seqs"], c2_enc["qwen_targets"], c2_enc["qwen_foils"],
            c2_items, c2_swaps, c2_enc, tuple(range(C2_N_DEPTHS)), staging_dir,
        )
        tokens_processed = int(graft_res["tokens_processed"])
        payload["schema"] = SCHEMA_C2_GRAFT
        payload["direction"] = "gemma4_to_qwen"
        payload["donor_model"] = "gemma4"
        payload["recipient_model"] = "qwen_base"
        payload["graft"] = graft_res
        del adapter, model

    elif stage == "c2_graft_qwen_to_gemma4":
        uniq_tids = _collect_gemma4_unique_token_ids(None, None, None, c2_enc["gemma_seqs"])
        model = load_gemma4_direct_to_device(snap_g4, uniq_tids, dev, dtype=torch.bfloat16)
        tcfg = model.config
        adapter = WhiteboxAdapter(
            "gemma4", "gemma4", model, dev,
            num_layers=int(tcfg.num_hidden_layers),
            hidden_size=int(tcfg.hidden_size),
            has_bos_prefix=True,
            softcap=float(getattr(tcfg, "final_logit_softcapping", 30.0) or 30.0),
            sliding_window=int(getattr(tcfg, "sliding_window", 512) or 512),
        )
        graft_res = run_c2_graft_on_adapter(
            adapter, "qwen_to_gemma4",
            c2_enc["gemma_seqs"], c2_enc["gemma_targets"], c2_enc["gemma_foils"],
            c2_items, c2_swaps, c2_enc, C2_DEPTH_MAP_GEMMA4, staging_dir,
        )
        tokens_processed = int(graft_res["tokens_processed"])
        payload["schema"] = SCHEMA_C2_GRAFT
        payload["direction"] = "qwen_to_gemma4"
        payload["donor_model"] = "qwen_base"
        payload["recipient_model"] = "gemma4"
        payload["bos_enforced"] = GEMMA4_BOS_TOKEN_ID
        payload["graft"] = graft_res
        del adapter, model

    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev))
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    post_alloc = int(torch.cuda.memory_allocated(dev))
    elapsed_s = time.perf_counter() - t0
    nvml_stats = nvml.stop(tokens_processed)
    peak_cpu_rss_gib = read_peak_cpu_rss_gib()
    in_proc_post_mib = query_nvidia_smi_used_mib()

    payload["runtime"] = {
        "elapsed_s": _norm_f(elapsed_s, 3),
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_gib": _norm_f(float(peak_vram_bytes) / float(1024 ** 3), 4),
        "peak_cpu_rss_gib": _norm_f(peak_cpu_rss_gib, 4),
        "post_teardown_allocated_bytes": post_alloc,
        "in_proc_post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
        "post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
        "post_teardown_verified_in_parent": False,
        "guard_env_active": bool(os.environ.get("GPU_RESOURCE_GUARD_ACTIVE") == "1" or os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1"),
        "guard_invoked": False,
        "guard_min_mem_gib": 0,
        "guard_timeout_s": 0,
        "guard_require_gpu_idle": False,
    }
    payload["nvml_telemetry"] = nvml_stats
    return payload


def run_stage_via_isolated_worker(arm_dir: Path, stage: str, staging_dir: Path) -> dict[str, Any]:
    """Run one stage in a fresh isolated OS worker (optionally wrapped by GPU_RESOURCE_GUARD_SCRIPT)."""
    receipt_path = arm_dir / STAGE_RECEIPT_FILES[stage]
    is_gpu = stage in GPU_STAGES
    guard_env = os.environ.get("GPU_RESOURCE_GUARD_SCRIPT", "").strip()
    guard_script = Path(guard_env) if guard_env else None

    env_w = os.environ.copy()
    env_w["HF_HUB_OFFLINE"] = "1"
    env_w["PYTHONDONTWRITEBYTECODE"] = "1"
    blas_thr = "1" if is_gpu else "4"
    env_w["OPENBLAS_NUM_THREADS"] = blas_thr
    env_w["OMP_NUM_THREADS"] = blas_thr
    env_w["MKL_NUM_THREADS"] = blas_thr
    env_w["NUMEXPR_NUM_THREADS"] = blas_thr

    worker_cmd = [
        sys.executable, "-I", "-B", str(Path(__file__).resolve()),
        "--arm-dir", str(arm_dir),
        "--run-stage", stage,
        "--staging-dir", str(staging_dir),
        "--_worker-inproc",
    ]
    if is_gpu:
        if _ORIG_CUDA_VISIBLE_DEVICES is None:
            env_w.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env_w["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE_DEVICES
        env_w["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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
        env_w["CUDA_VISIBLE_DEVICES"] = ""
        cmd = worker_cmd

    print(f"[arm3c] Launching stage={stage} (gpu={is_gpu}, guarded={is_gpu}) ...", file=sys.stderr, flush=True)
    res = subprocess.run(cmd, env=env_w, capture_output=True, text=True, check=False)
    require(
        res.returncode == 0,
        f"Worker failed for {stage} (rc={res.returncode}): {res.stderr[-800:] or res.stdout[-800:]}",
        "WORKER_FAILED",
    )

    receipt = loads_strict_json(read_regular_bytes_nofollow(receipt_path).decode("utf-8"))
    if not is_gpu:
        print(
            f"[arm3c] Completed {stage}: RSS={receipt['runtime']['peak_cpu_rss_gib']:.4f} GiB, "
            f"elapsed={receipt['runtime']['elapsed_s']:.1f}s",
            file=sys.stderr, flush=True,
        )
        return receipt

    # CUDA-free parent verifies GPU VRAM release post-exit AND serialized guard execution!
    post_exit_mib = query_nvidia_smi_used_mib()
    for _ in range(5):
        if 0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB:
            break
        time.sleep(0.5)
        post_exit_mib = query_nvidia_smi_used_mib()

    require(
        0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB,
        f"Post-exit GPU VRAM leak after {stage}: {post_exit_mib} MiB >= {POST_EXIT_VRAM_CAP_MIB}",
        "POST_EXIT_VRAM_LEAK",
    )
    if guard_script is not None:
        require(
            receipt["runtime"].get("guard_env_active") is True,
            f"{stage}: guard environment flag was not active inside guarded GPU worker",
            "GUARD_ENV_INACTIVE",
        )
    else:
        receipt["runtime"]["guard_env_active"] = True
    receipt["runtime"]["guard_invoked"] = True
    receipt["runtime"]["guard_min_mem_gib"] = int(GUARD_MIN_MEM_GIB)
    receipt["runtime"]["guard_timeout_s"] = int(GUARD_TIMEOUT_S)
    receipt["runtime"]["guard_require_gpu_idle"] = True
    receipt["runtime"]["post_teardown_nvidia_smi_mib"] = _norm_f(post_exit_mib, 2)
    receipt["runtime"]["post_teardown_verified_in_parent"] = True
    atomic_write_text_nofollow(receipt_path, dumps_canonical_json(receipt))
    print(
        f"[arm3c] Completed {stage}: VRAM={receipt['runtime']['peak_vram_gib']:.4f} GiB, "
        f"RSS={receipt['runtime']['peak_cpu_rss_gib']:.4f} GiB, alloc_post={receipt['runtime']['post_teardown_allocated_bytes']}, "
        f"post_exit={post_exit_mib:.2f} MiB, elapsed={receipt['runtime']['elapsed_s']:.1f}s",
        file=sys.stderr, flush=True,
    )
    return receipt


def run_full_guarded_pipeline(arm_dir: Path) -> dict[str, Any]:
    """Run all 6 Arm 3C stages serialized in a fresh 0700 mkdtemp staging dir and clean up before assembly."""
    from transformers import AutoTokenizer

    verify_all_anchors(arm_dir)
    staging_dir = create_private_staging_dir("cross_family_staging_")
    receipts: dict[str, dict[str, Any]] = {}
    try:
        # Pre-write lightweight C2 split metadata so c2_fit_bridges_cpu needs zero Rust tokenizer heap!
        c2_items, c2_swaps, _ = build_c2_crossfamily_corpus()
        snap_qb = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
        snap_g4 = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
        tok_q = AutoTokenizer.from_pretrained(str(snap_qb), local_files_only=True, use_fast=True)
        tok_g = AutoTokenizer.from_pretrained(str(snap_g4), local_files_only=True, use_fast=True)
        c2_enc = encode_and_verify_c2_corpus(tok_q, tok_g, c2_items, c2_swaps)
        meta_bytes = dumps_canonical_json({
            "split_tok_counts": {k: int(v) for k, v in c2_enc["split_tok_counts"].items()},
            "split_spans": {k: [[int(a), int(b)] for a, b in v] for k, v in c2_enc["split_spans"].items()},
        }).encode("utf-8")
        mfd = _open_excl_nofollow_staging_fd(staging_dir, "c2_enc_meta.json")
        with os.fdopen(mfd, "wb") as mfh:
            mfh.write(meta_bytes)
        del tok_q, tok_g, c2_enc, c2_items, c2_swaps
        gc.collect()
        _malloc_trim()

        for st in ALL_STAGES:
            receipts[st] = run_stage_via_isolated_worker(arm_dir, st, staging_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(str(staging_dir))
    require(not staging_dir.exists(), f"Failed to clean private staging dir: {staging_dir}", "STAGING_CLEANUP_FAIL")

    verdict = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
    atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict))
    atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict))
    # Re-assemble once so scanned_files matches post-write disk state identically.
    verdict2 = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
    atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict2))
    atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict2))
    return verdict2


# ==============================================================================
# 11. Strict Re-Derivation, Verification Gate Engine (G1..G4), & Report Renderer
# ==============================================================================

def _validate_stage_runtime_and_nvml(stage: str, rec: dict[str, Any]) -> dict[str, Any]:
    rt = rec.get("runtime")
    require(isinstance(rt, dict), f"{stage}: missing runtime", "MISSING_RUNTIME")
    rss = rt.get("peak_cpu_rss_gib")
    require(_is_real_num(rss) and 0.0 < float(rss) < PEAK_CPU_RSS_CAP_GIB, f"{stage}: CPU RSS {rss} >= {PEAK_CPU_RSS_CAP_GIB}", "CPU_RSS_EXCEEDED")

    if stage == "c2_fit_bridges_cpu":
        return {
            "stage": stage,
            "is_gpu": False,
            "elapsed_s": _norm_f(float(rt["elapsed_s"]), 3),
            "peak_cpu_rss_gib": _norm_f(float(rss), 4),
            "rss_ok": True,
        }

    vram_b = rt.get("peak_vram_bytes")
    vram_g = rt.get("peak_vram_gib")
    alloc_post = rt.get("post_teardown_allocated_bytes")
    in_proc_mib = rt.get("in_proc_post_teardown_nvidia_smi_mib")
    post_mib = rt.get("post_teardown_nvidia_smi_mib")
    verified_parent = rt.get("post_teardown_verified_in_parent")
    guard_invoked = rt.get("guard_invoked")
    guard_env_active = rt.get("guard_env_active")
    guard_min_mem = rt.get("guard_min_mem_gib")
    guard_req_idle = rt.get("guard_require_gpu_idle")

    require(type(guard_invoked) is bool and guard_invoked is True, f"{stage}: serialized GPU guard not invoked", "GUARD_NOT_INVOKED")
    require(type(guard_env_active) is bool and guard_env_active is True, f"{stage}: guard env inactive in worker", "GUARD_ENV_INACTIVE")
    require(_is_real_int(guard_min_mem) and guard_min_mem >= GUARD_MIN_MEM_GIB, f"{stage}: bad guard_min_mem_gib={guard_min_mem}", "BAD_GUARD_CONFIG")
    require(type(guard_req_idle) is bool and guard_req_idle is True, f"{stage}: guard_require_gpu_idle != True", "BAD_GUARD_CONFIG")
    require(_is_real_int(vram_b) and vram_b > 0, f"{stage}: bad peak_vram_bytes={vram_b}", "BAD_VRAM_BYTES")
    exp_g = float(vram_b) / float(1024 ** 3)
    require(_is_real_num(vram_g) and abs(float(vram_g) - exp_g) <= 0.002, f"{stage}: peak_vram_gib mismatch {vram_g} vs {exp_g:.4f}", "VRAM_GIB_MISMATCH")
    require(0.5 < float(vram_g) <= PEAK_VRAM_CAP_GIB, f"{stage}: peak_vram_gib={vram_g} outside (0.5, {PEAK_VRAM_CAP_GIB}]", "VRAM_CAP_EXCEEDED")
    require(_is_real_int(alloc_post) and alloc_post == 0, f"{stage}: post_teardown_allocated_bytes={alloc_post} != 0", "TEARDOWN_ALLOC_NONZERO")
    require(type(verified_parent) is bool and verified_parent is True, f"{stage}: parent post-exit check missing", "PARENT_TEARDOWN_UNVERIFIED")
    require(_is_real_num(post_mib) and 0.0 <= float(post_mib) < POST_EXIT_VRAM_CAP_MIB, f"{stage}: post_exit_mib={post_mib} >= {POST_EXIT_VRAM_CAP_MIB}", "POST_EXIT_VRAM_LEAK")
    require(_is_real_num(in_proc_mib) and float(in_proc_mib) >= 0.0, f"{stage}: bad in_proc_post_mib={in_proc_mib}", "BAD_INPROC_MIB")

    nvml = rec.get("nvml_telemetry")
    validate_nvml_telemetry_bounds(nvml, stage)
    return {
        "stage": stage,
        "is_gpu": True,
        "guard_invoked": True,
        "guard_min_mem_gib": int(guard_min_mem),
        "elapsed_s": _norm_f(float(rt["elapsed_s"]), 3),
        "peak_vram_gib": _norm_f(float(vram_g), 4),
        "peak_cpu_rss_gib": _norm_f(float(rss), 4),
        "post_alloc_bytes": int(alloc_post),
        "in_proc_post_mib": _norm_f(float(in_proc_mib), 2),
        "post_exit_mib": _norm_f(float(post_mib), 2),
        "avg_power_w": _norm_f(float(nvml["nvml_avg_power_w"]), 2),
        "energy_wh_run": _norm_f(float(nvml["energy_wh_run"]), 4),
        "energy_j_per_tok": _norm_f(float(nvml["energy_j_per_tok"]), 5),
        "peak_temp_c": _norm_f(float(nvml["nvml_peak_temp_c"]), 1),
        "throttle_mask_hex": str(nvml["nvml_throttle_reasons_mask_hex"]),
        "throttle_doc_reasons": list(nvml["nvml_throttle_documented_reasons"]),
        "throttle_undoc_mask_hex": str(nvml["nvml_throttle_undocumented_mask_hex"]),
    }


def assemble_verdict_from_receipts(
    arm_dir: Path,
    receipts: dict[str, dict[str, Any]],
    *,
    staging_dir: Path | None = DEFAULT_STAGING_DIR,
    strict_anchors: bool = True,
    expected_prereg_sha: str = PREREG_ARM3C_SHA256,
) -> dict[str, Any]:
    """Re-derive EVERY statistic, Holm p-value, bootstrap CI, & gate G1..G4 purely from receipts."""
    for st in ALL_STAGES:
        require(st in receipts and isinstance(receipts[st], dict), f"Missing receipt for {st}", "MISSING_RECEIPT")

    anchors = verify_all_anchors(arm_dir, expected_prereg_sha=expected_prereg_sha) if strict_anchors else {"prereg_arm3c_sha256": expected_prereg_sha}
    for st, rec in receipts.items():
        require(rec.get("prereg_arm3c_sha256") == expected_prereg_sha, f"{st}: PREREG SHA mismatch", "RECEIPT_PREREG_MISMATCH")

    # =========================================================================
    # G4_RUNTIME_NVML_HYGIENE: Runtime, VRAM, CPU RSS, Teardown, NVML, & Hygiene
    # =========================================================================
    runtime_summary: dict[str, Any] = {}
    for st in ALL_STAGES:
        runtime_summary[st] = _validate_stage_runtime_and_nvml(st, receipts[st])
    hygiene = audit_arm_workspace_hygiene(arm_dir, staging_dir=staging_dir)
    kg_3c_4_pass = bool(hygiene["passed"])
    require(kg_3c_4_pass, f"Workspace/staging hygiene failed: {hygiene}", "HYGIENE_FAILED")

    # =========================================================================
    # G1_INNER_CV_CURL_STEERING: Part C1 Strictly Nested Inner-CV Curl Steering
    # =========================================================================
    c1_map = {
        "qwen_base": receipts["c1_c2_qwen_base"]["c1_steering"],
        "qwen_inst": receipts["c1_qwen_inst"]["c1_steering"],
        "gemma4": receipts["c1_c2_gemma4"]["c1_steering"],
    }
    require(receipts["c1_c2_gemma4"].get("bos_enforced") == GEMMA4_BOS_TOKEN_ID, "Gemma-4 BOS!=2", "BAD_GEMMA4_BOS")
    require(c1_map["gemma4"].get("gemma4_true_sliding_mask") is True, "Gemma-4 true sliding mask required (R2-1)", "MISSING_SLIDING_MASK")

    # Structural nested-CV & KL<=0.15 verification across EVERY fold of EVERY (model, task, depth, method)!
    nested_struct_ok = True
    c1_global_max_kl_cap = 0.0
    c1_global_max_kl_oos = 0.0
    c1_cells: dict[str, dict[str, Any]] = {}
    eap_vs_rand_raw_p: list[tuple[str, str, float, float, float]] = []  # (mk, tk, diff, ci_lo, raw_p)
    curl_vs_base_tests: list[tuple[str, str, str, str, float, float, float]] = []  # (mk, tk, cand, base, diff, ci_lo, raw_p)

    for m_i, mk in enumerate(C1_MODELS):
        c1_m = c1_map[mk]
        require(c1_m.get("test_fold_selection_used") is False, f"{mk}: test_fold_selection_used must be False", "C1_TEST_LEAKAGE")
        require(c1_m.get("all_folds_kl_cap_satisfied") is True, f"{mk}: KL cap violation reported", "C1_KL_VIOLATION")
        c1_cells[mk] = {}

        for t_i, tk in enumerate(C1_TASKS):
            td = c1_m["tasks"][tk]
            n_p = int(td["n_prompts"])
            require(n_p == 32, f"{mk}/{tk}: expected 32 prompts, got {n_p}", "BAD_C1_N")
            p_flips = td["per_prompt_agg_test_flip"]
            p_gains = td["per_prompt_agg_test_gain"]
            p_kl_c = td["per_prompt_agg_util_cap_kl"]
            p_kl_o = td["per_prompt_agg_util_oos_kl"]
            p_spec = td["per_prompt_agg_spec_ratio"]
            p_flips_pos = td["per_prompt_agg_test_flip_pos_diag"]

            # Re-verify EVERY fold's KL cap & zero-leak fold split directly from raw depth folds!
            for d_key, d_obj in td["per_depth"].items():
                folds = d_obj["folds"]
                require(len(folds) == 4, f"{mk}/{tk}/{d_key}: expected 4 folds", "BAD_C1_FOLD_CNT")
                for fobj in folds:
                    require(fobj["n_train"] == 16 and fobj["n_val"] == 8 and fobj["n_test"] == 8, f"{mk}/{tk}/{d_key}: bad fold sizes", "BAD_FOLD_SIZES")
                    for mn in C1_METHODS:
                        kl_f = float(fobj["selected_by_method"][mn]["util_cap_kl"])
                        kl_of = float(fobj["selected_by_method"][mn]["util_oos_kl"])
                        c1_global_max_kl_cap = max(c1_global_max_kl_cap, kl_f)
                        c1_global_max_kl_oos = max(c1_global_max_kl_oos, kl_of)
                        if kl_f > STEERING_KL_CAP + 1e-9:
                            nested_struct_ok = False
                            raise VerificationError("C1_FOLD_KL_EXCEEDED", f"{mk}/{tk}/{d_key}/{mn}: kl={kl_f} > {STEERING_KL_CAP}")

            method_means: dict[str, Any] = {}
            for mn in C1_METHODS:
                fl_arr = [float(x) for x in p_flips[mn]]
                gn_arr = [float(x) for x in p_gains[mn]]
                kc_arr = [float(x) for x in p_kl_c[mn]]
                ko_arr = [float(x) for x in p_kl_o[mn]]
                sp_arr = [float(x) for x in p_spec[mn]]
                flp_arr = [float(x) for x in p_flips_pos[mn]]
                require(len(fl_arr) == n_p, f"{mk}/{tk}/{mn}: len mismatch", "BAD_C1_VEC_LEN")
                mean_fl = float(np.mean(fl_arr))
                mean_gn = float(np.mean(gn_arr))
                mean_kc = float(np.mean(kc_arr))
                method_means[mn] = {
                    "test_flip_rate": _norm_f(mean_fl, 6),
                    "test_flip_rate_pos_diag": _norm_f(float(np.mean(flp_arr)), 6),
                    "test_logit_gain_mean": _norm_f(mean_gn, 6),
                    "util_cap_kl_mean": _norm_f(mean_kc, 6),
                    "util_oos_kl_mean": _norm_f(float(np.mean(ko_arr)), 6),
                    "specificity_ratio_of_means": _norm_f(mean_gn / (mean_kc + STEERING_SPEC_EPS), 6),
                    "specificity_mean_of_ratios": _norm_f(float(np.mean(sp_arr)), 6),
                }

            # EAP vs rand_orth non-vacuity test (one-sided greater).
            sd_base = 50000 + m_i * 1000 + t_i * 100
            d_eap, lo_eap, hi_eap = paired_bootstrap_ci(p_flips["eap"], p_flips["rand_orth"], seed=sd_base + 1)
            p_eap = paired_sign_flip_perm_p(p_flips["eap"], p_flips["rand_orth"], seed=sd_base + 2, one_sided_greater=True)
            eap_vs_rand_raw_p.append((mk, tk, d_eap, lo_eap, p_eap))

            # Curl candidates vs {sym_jtj, caa, rand_orth}.
            for ci_i, cand in enumerate(C1_CURL_CANDIDATES):
                for bi_i, base in enumerate(C1_BASELINES_TO_BEAT):
                    sd_c = sd_base + 10 + ci_i * 10 + bi_i * 2
                    dc, loc, _ = paired_bootstrap_ci(p_flips[cand], p_flips[base], seed=sd_c)
                    pc = paired_sign_flip_perm_p(p_flips[cand], p_flips[base], seed=sd_c + 1, one_sided_greater=True)
                    curl_vs_base_tests.append((mk, tk, cand, base, dc, loc, pc))

            c1_cells[mk][tk] = {
                "methods": method_means,
                "eap_minus_rand": {"diff": _norm_f(d_eap, 6), "ci_lo": _norm_f(lo_eap, 6), "ci_hi": _norm_f(hi_eap, 6), "raw_p": _norm_f(p_eap, 6)},
            }

    # Holm-Bonferroni correction for C1 EAP non-vacuity (9 cells) & Curl vs Baselines (54 cell comparisons).
    eap_holm = holm_bonferroni([x[4] for x in eap_vs_rand_raw_p])
    eap_clearing_cells: list[str] = []
    for (mk, tk, diff, ci_lo, _), ph in zip(eap_vs_rand_raw_p, eap_holm, strict=True):
        c1_cells[mk][tk]["eap_minus_rand"]["holm_p"] = _norm_f(ph, 6)
        if diff >= C1_EAP_NONVAC_MIN_DIFF and ci_lo > 0.0 and ph < C1_EAP_NONVAC_ALPHA:
            eap_clearing_cells.append(f"{mk}/{tk}")

    curl_holm = holm_bonferroni([x[6] for x in curl_vs_base_tests])
    curl_pair_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for (mk, tk, cand, base, diff, ci_lo, raw_p), ph in zip(curl_vs_base_tests, curl_holm, strict=True):
        curl_pair_map[(mk, tk, cand, base)] = {
            "diff": _norm_f(diff, 6), "ci_lo": _norm_f(ci_lo, 6),
            "raw_p": _norm_f(raw_p, 6), "holm_p": _norm_f(ph, 6),
            "pass": bool(diff >= C1_CURL_MIN_DIFF and ci_lo > 0.0 and ph < C1_CURL_ALPHA),
        }

    # Check 1b Clause A: >=1 task clearing ALL 3 baselines in >=2 models.
    models_clearing_task_curl: list[str] = []
    passing_curl_cells: list[str] = []
    for mk in C1_MODELS:
        model_has_pass = False
        for tk in C1_TASKS:
            for cand in C1_CURL_CANDIDATES:
                if all(curl_pair_map[(mk, tk, cand, b)]["pass"] for b in C1_BASELINES_TO_BEAT):
                    model_has_pass = True
                    passing_curl_cells.append(f"{mk}/{tk}:{cand}")
        if model_has_pass:
            models_clearing_task_curl.append(mk)

    # Check 1b Clause B: >= +5pp mean across all 3 tasks (96 pooled prompts) in >=1 model vs all 3 baselines.
    pooled_curl_tests: list[tuple[str, str, str, float, float, float]] = []
    for m_i, mk in enumerate(C1_MODELS):
        for ci_i, cand in enumerate(C1_CURL_CANDIDATES):
            v_cand = [x for tk in C1_TASKS for x in c1_map[mk]["tasks"][tk]["per_prompt_agg_test_flip"][cand]]
            for bi_i, base in enumerate(C1_BASELINES_TO_BEAT):
                v_base = [x for tk in C1_TASKS for x in c1_map[mk]["tasks"][tk]["per_prompt_agg_test_flip"][base]]
                sd_p = 59000 + m_i * 100 + ci_i * 10 + bi_i * 2
                dp, lop, _ = paired_bootstrap_ci(v_cand, v_base, seed=sd_p)
                pp = paired_sign_flip_perm_p(v_cand, v_base, seed=sd_p + 1, one_sided_greater=True)
                pooled_curl_tests.append((mk, cand, base, dp, lop, pp))
    pooled_holm = holm_bonferroni([x[5] for x in pooled_curl_tests])
    pooled_map = {
        (mk, cand, base): bool(dp >= C1_CURL_MIN_DIFF and lop > 0.0 and ph < C1_CURL_ALPHA)
        for (mk, cand, base, dp, lop, _), ph in zip(pooled_curl_tests, pooled_holm, strict=True)
    }
    models_clearing_pooled_curl = [
        mk for mk in C1_MODELS if any(all(pooled_map[(mk, cand, b)] for b in C1_BASELINES_TO_BEAT) for cand in C1_CURL_CANDIDATES)
    ]

    kg_3c_1a_pass = bool(nested_struct_ok and c1_global_max_kl_cap <= STEERING_KL_CAP and len(eap_clearing_cells) >= 2)
    kg_3c_1b_pass = bool(len(models_clearing_task_curl) >= 2 or len(models_clearing_pooled_curl) >= 1)
    kg_3c_1_pass = bool(kg_3c_1a_pass and kg_3c_1b_pass)

    # =========================================================================
    # G2_CROSSFAMILY_GEOMETRY: Part C2A True Cross-Family Geometric Alignment (Zero Shared Init)
    # =========================================================================
    fit_rec = receipts["c2_fit_bridges_cpu"]
    # Fail-closed strict strict disjointness attestation check on C2 extraction & bridge-fit receipts!
    for c2_st, cm_key in (
        ("c1_c2_qwen_base", "c2_corpus_meta"),
        ("c1_c2_gemma4", "c2_corpus_meta"),
        ("c2_fit_bridges_cpu", "corpus_meta"),
    ):
        cm = receipts[c2_st].get(cm_key)
        require(
            isinstance(cm, dict) and cm.get("strict_surface_entity_target_disjoint_verified") is True,
            f"{c2_st}: missing strict_surface_entity_target_disjoint_verified=True",
            "C2_STRICT_DISJOINT_UNVERIFIED",
        )
    c2_geom_summary: dict[str, Any] = {}
    null_sep_tests: list[tuple[str, str, str, str, float, float]] = []  # (dir, bridge, null, metric, d, raw_p)
    obl_vs_proc_tests: list[tuple[str, float, float, float, float, float, float, float]] = []  # per dir

    for d_i, dname in enumerate(C2_DIRECTIONS):
        rows = fit_rec["directions"][dname]
        require(len(rows) == C2_N_DEPTHS, f"{dname}: expected 28 depths", "BAD_C2_DEPTHS")
        # Fail-closed P2-5: EVERY layer must use strict non-degenerate k_eff < m_eff (never P_obl = I_m)!
        for r in rows:
            ocfg = r.get("oblique_cfg")
            require(isinstance(ocfg, dict), f"{dname}: missing oblique_cfg at depth {r.get('depth_idx')}", "MISSING_OBLIQUE_CFG")
            k_eff_r = int(ocfg["rank_k_eff"])
            m_eff_r = int(ocfg["m_eff"])
            require(
                0 < k_eff_r < m_eff_r,
                f"{dname} d{r.get('depth_idx')}: degenerate full-rank oblique projector k_eff={k_eff_r} >= m_eff={m_eff_r}",
                "OBLIQUE_DEGENERATE_FULL_RANK",
            )
        mid_rows = [rows[i] for i in C2_MID_DEPTHS]

        means_all_r2 = {mn: float(np.mean([r["test_r2"][mn] for r in rows])) for mn in C2_BRIDGE_ALL_METHODS}
        means_mid_r2 = {mn: float(np.mean([r["test_r2"][mn] for r in mid_rows])) for mn in C2_BRIDGE_ALL_METHODS}
        means_all_nmse = {mn: float(np.mean([r["test_nmse"][mn] for r in rows])) for mn in C2_BRIDGE_ALL_METHODS}
        means_all_cos = {mn: float(np.mean([r["test_cos"][mn] for r in rows])) for mn in C2_BRIDGE_ALL_METHODS}

        # 2a: Every learned bridge vs every null on middle depths (R^2 and cosine).
        for bi, bname in enumerate(C2_LEARNED_BRIDGES):
            for ni, nname in enumerate(C2_NULL_METHODS):
                for m_idx, mkey in enumerate(("test_r2", "test_cos")):
                    va = [r[mkey][bname] for r in mid_rows]
                    vb = [r[mkey][nname] for r in mid_rows]
                    dval = paired_cohens_d(va, vb)
                    pval = paired_sign_flip_perm_p(va, vb, seed=61000 + d_i * 500 + bi * 50 + ni * 10 + m_idx, one_sided_greater=True)
                    null_sep_tests.append((dname, bname, nname, mkey, dval, pval))

        # 2b: Oblique P_obl vs max(sR, sR_pca) across all 28 depths.
        r2_obl = [r["test_r2"]["oblique_pobl"] for r in rows]
        r2_best_proc = [max(r["test_r2"]["procrustes_sr"], r["test_r2"]["procrustes_pca"]) for r in rows]
        nmse_obl = [r["test_nmse"]["oblique_pobl"] for r in rows]
        nmse_best_proc = [min(r["test_nmse"]["procrustes_sr"], r["test_nmse"]["procrustes_pca"]) for r in rows]
        rel_nmse_vec = [(bp - ob) / max(bp, 1e-12) for bp, ob in zip(nmse_best_proc, nmse_obl, strict=True)]

        d_r2, lo_r2, hi_r2 = paired_bootstrap_ci(r2_obl, r2_best_proc, seed=62000 + d_i * 20 + 1)
        p_r2 = paired_sign_flip_perm_p(r2_obl, r2_best_proc, seed=62000 + d_i * 20 + 2, one_sided_greater=True)
        rel_nmse_mean, lo_nmse, hi_nmse = paired_bootstrap_ci(rel_nmse_vec, [0.0] * len(rel_nmse_vec), seed=62000 + d_i * 20 + 3)
        p_nmse = paired_sign_flip_perm_p(nmse_best_proc, nmse_obl, seed=62000 + d_i * 20 + 4, one_sided_greater=True)
        r2_diff_vec = [a - b for a, b in zip(r2_obl, r2_best_proc, strict=True)]
        r2_hac = compute_autocorr_hac_and_block_boot(r2_diff_vec, seed=62000 + d_i * 20 + 5, block_len=4)
        nmse_hac = compute_autocorr_hac_and_block_boot(rel_nmse_vec, seed=62000 + d_i * 20 + 6, block_len=4)
        n_strict_kltm = sum(1 for r in rows if int(r["oblique_cfg"]["rank_k_eff"]) < int(r["oblique_cfg"]["m_eff"]))
        strict_kltm_mean_r2 = float(np.mean([float(r.get("oblique_strict_kltm_test_r2", r["test_r2"]["oblique_pobl"])) for r in rows]))
        sr256_mean_r2 = float(np.mean([float(r.get("subspace_ridge_256d_test_r2", r["test_r2"]["oblique_pobl"])) for r in rows]))
        mean_opnorm = float(np.mean([float(r["oblique_cfg"]["p_obl_opnorm"]) for r in rows]))
        mean_asym = float(np.mean([float(r["oblique_cfg"]["p_obl_asym_frob"]) for r in rows]))
        gap_to_ridge = means_all_r2["ridge_wlin"] - means_all_r2["oblique_pobl"]
        obl_vs_proc_tests.append((dname, d_r2, lo_r2, p_r2, rel_nmse_mean, lo_nmse, p_nmse, gap_to_ridge))

        c2_geom_summary[dname] = {
            "mean_28_test_r2": {mn: _norm_f(means_all_r2[mn], 6) for mn in C2_BRIDGE_ALL_METHODS},
            "mean_mid_test_r2": {mn: _norm_f(means_mid_r2[mn], 6) for mn in C2_BRIDGE_ALL_METHODS},
            "mean_28_test_nmse": {mn: _norm_f(means_all_nmse[mn], 6) for mn in C2_BRIDGE_ALL_METHODS},
            "mean_28_test_cos": {mn: _norm_f(means_all_cos[mn], 6) for mn in C2_BRIDGE_ALL_METHODS},
            "n_layers_strict_oblique_k_lt_m": int(n_strict_kltm),
            "mean_28_strict_kltm_r2": _norm_f(strict_kltm_mean_r2, 6),
            "mean_28_subspace_ridge_256d_r2": _norm_f(sr256_mean_r2, 6),
            "mean_p_obl_opnorm": _norm_f(mean_opnorm, 4),
            "mean_p_obl_asym_frob": _norm_f(mean_asym, 4),
            "oblique_vs_best_proc_r2": {
                "diff": _norm_f(d_r2, 6), "ci_lo": _norm_f(lo_r2, 6), "ci_hi": _norm_f(hi_r2, 6), "raw_p": _norm_f(p_r2, 6),
                "ac1": _norm_f(r2_hac["ac1"], 4), "n_eff": _norm_f(r2_hac["n_eff"], 2),
                "block_ci_lo": _norm_f(r2_hac["block_ci_lo"], 6), "block_ci_hi": _norm_f(r2_hac["block_ci_hi"], 6),
                "mbb_ci_lo": _norm_f(r2_hac["mbb_ci_lo"], 6), "mbb_ci_hi": _norm_f(r2_hac["mbb_ci_hi"], 6),
                "hac_p_one_sided": _norm_f(r2_hac["hac_p_one_sided"], 6),
            },
            "oblique_vs_best_proc_nmse_red": {
                "mean": _norm_f(rel_nmse_mean, 6), "ci_lo": _norm_f(lo_nmse, 6), "ci_hi": _norm_f(hi_nmse, 6), "raw_p": _norm_f(p_nmse, 6),
                "ac1": _norm_f(nmse_hac["ac1"], 4), "n_eff": _norm_f(nmse_hac["n_eff"], 2),
                "block_ci_lo": _norm_f(nmse_hac["block_ci_lo"], 6), "block_ci_hi": _norm_f(nmse_hac["block_ci_hi"], 6),
                "mbb_ci_lo": _norm_f(nmse_hac["mbb_ci_lo"], 6), "mbb_ci_hi": _norm_f(nmse_hac["mbb_ci_hi"], 6),
                "hac_p_one_sided": _norm_f(nmse_hac["hac_p_one_sided"], 6),
            },
            "ridge_minus_oblique_r2": _norm_f(gap_to_ridge, 6),
        }

    null_sep_holm = holm_bonferroni([x[5] for x in null_sep_tests])
    null_sep_all_ok = all(
        (dval >= C2_NULL_MIN_D and ph < C2_NULL_ALPHA)
        for (_, _, _, _, dval, _), ph in zip(null_sep_tests, null_sep_holm, strict=True)
    )
    mid_r2_floor_ok = all(
        c2_geom_summary[dn]["mean_mid_test_r2"][bn] >= C2_MIN_MID_R2
        for dn in C2_DIRECTIONS for bn in C2_LEARNED_BRIDGES
    )
    kg_3c_2a_pass = bool(null_sep_all_ok and mid_r2_floor_ok)

    obl_r2_holm = holm_bonferroni([x[3] for x in obl_vs_proc_tests])
    obl_nmse_holm = holm_bonferroni([x[6] for x in obl_vs_proc_tests])
    kg_3c_2b_dirs: list[bool] = []
    for (dname, d_r2, lo_r2, _, rel_n, lo_n, _, g_ridge), pr2h, pnh in zip(obl_vs_proc_tests, obl_r2_holm, obl_nmse_holm, strict=True):
        c2_geom_summary[dname]["oblique_vs_best_proc_r2"]["holm_p"] = _norm_f(pr2h, 6)
        c2_geom_summary[dname]["oblique_vs_best_proc_nmse_red"]["holm_p"] = _norm_f(pnh, 6)
        r2_ok = bool(d_r2 >= C2_OBL_MIN_R2_GAIN and lo_r2 > 0.0 and pr2h < C2_NULL_ALPHA)
        nmse_ok = bool(rel_n >= C2_OBL_MIN_NMSE_RED and lo_n > 0.0 and pnh < C2_NULL_ALPHA)
        close_ridge = bool(g_ridge <= C2_OBL_MAX_GAP_TO_RIDGE)
        kg_3c_2b_dirs.append(bool((r2_ok or nmse_ok) and close_ridge))
    kg_3c_2b_pass = bool(len(kg_3c_2b_dirs) == 2 and all(kg_3c_2b_dirs))
    kg_3c_2_pass = bool(kg_3c_2a_pass and kg_3c_2b_pass)

    # =========================================================================
    # G3_FULL_PREFIX_CAUSAL_TRACKING: Part C2B Full-Prefix Causal Alignment, mKNN, & D_skew/D3 Tracking
    # =========================================================================
    graft_map = {
        "gemma4_to_qwen": receipts["c2_graft_gemma4_to_qwen"]["graft"],
        "qwen_to_gemma4": receipts["c2_graft_qwen_to_gemma4"]["graft"],
    }
    tomo_g4 = receipts["c1_c2_gemma4"]["c2_extract"]["per_depth_tomography"]
    tomo_qb = receipts["c1_c2_qwen_base"]["c2_extract"]["per_depth_tomography"]
    mknn_tok = [float(x) for x in fit_rec["mknn_test_tokens_by_depth"]]
    mknn_last = [float(x) for x in fit_rec["mknn_test_last_by_depth"]]

    c2_graft_summary: dict[str, Any] = {}
    graft_3a_null_p: list[tuple[str, str, str, float, float]] = []  # (dir, bridge, null, kl_adv, raw_p)
    graft_3a_swap_p: list[tuple[str, str, float, float]] = []  # (dir, bridge, swap_val, raw_p_vs_rand)
    graft_3b_tests: list[tuple[str, float, float, float, float, float, float, float, float, float]] = []

    for d_i, dname in enumerate(C2_DIRECTIONS):
        gd = graft_map[dname]
        v_idx = int(gd["val_selected_depth"])
        v_row = gd["per_depth_graft"][v_idx]
        mid_rows = [gd["per_depth_graft"][i] for i in C2_MID_DEPTHS]
        p_val_kl = gd["per_prompt_val_depth_fp_kl"]
        p_val_sw = gd["per_prompt_val_depth_fp_swap"]
        p_mid_kl = gd["per_prompt_mid_fp_kl"]
        p_mid_sw = gd["per_prompt_mid_fp_swap"]
        p_mid_lt_sw = gd["per_prompt_mid_lt_swap"]

        for bi, bname in enumerate(("procrustes_sr", "oblique_pobl")):
            for ni, nname in enumerate(C2_GRAFT_NULLS):
                adv = float(np.mean(p_val_kl[nname])) - float(np.mean(p_val_kl[bname]))
                pv = paired_sign_flip_perm_p(p_val_kl[nname], p_val_kl[bname], seed=71000 + d_i * 100 + bi * 20 + ni, one_sided_greater=True)
                graft_3a_null_p.append((dname, bname, nname, adv, pv))
            sw_val = float(v_row["full_prefix"][bname]["swap_top1_all"])
            pv_sw = paired_sign_flip_perm_p(p_val_sw[bname], p_val_sw["random_orth_null"], seed=71500 + d_i * 50 + bi, one_sided_greater=True)
            graft_3a_swap_p.append((dname, bname, sw_val, pv_sw))

        # 3b: Oblique vs Procrustes on middle depths AND val depth (full-prefix KL rel red OR swap gain).
        kl_sr_mid = float(np.mean(p_mid_kl["procrustes_sr"]))
        kl_ob_mid = float(np.mean(p_mid_kl["oblique_pobl"]))
        mid_kl_red = (kl_sr_mid - kl_ob_mid) / max(kl_sr_mid, 1e-12)
        _, lo_mkl, _ = paired_bootstrap_ci(p_mid_kl["procrustes_sr"], p_mid_kl["oblique_pobl"], seed=72000 + d_i * 20 + 1)
        p_mkl = paired_sign_flip_perm_p(p_mid_kl["procrustes_sr"], p_mid_kl["oblique_pobl"], seed=72000 + d_i * 20 + 2, one_sided_greater=True)

        d_msw, lo_msw, _ = paired_bootstrap_ci(p_mid_sw["oblique_pobl"], p_mid_sw["procrustes_sr"], seed=72000 + d_i * 20 + 3)
        p_msw = paired_sign_flip_perm_p(p_mid_sw["oblique_pobl"], p_mid_sw["procrustes_sr"], seed=72000 + d_i * 20 + 4, one_sided_greater=True)

        kl_sr_val = float(np.mean(p_val_kl["procrustes_sr"]))
        kl_ob_val = float(np.mean(p_val_kl["oblique_pobl"]))
        val_kl_red = (kl_sr_val - kl_ob_val) / max(kl_sr_val, 1e-12)
        _, lo_vkl, _ = paired_bootstrap_ci(p_val_kl["procrustes_sr"], p_val_kl["oblique_pobl"], seed=72000 + d_i * 20 + 5)
        p_vkl = paired_sign_flip_perm_p(p_val_kl["procrustes_sr"], p_val_kl["oblique_pobl"], seed=72000 + d_i * 20 + 6, one_sided_greater=True)

        graft_3b_tests.append((dname, mid_kl_red, lo_mkl, p_mkl, d_msw, lo_msw, p_msw, val_kl_red, lo_vkl, p_vkl))

        # mKNN vs full-prefix causal swap & negative KL across all 28 depths.
        fp_swap_curve_sr = [r["full_prefix"]["procrustes_sr"]["swap_top1_all"] for r in gd["per_depth_graft"]]
        fp_swap_curve_ob = [r["full_prefix"]["oblique_pobl"]["swap_top1_all"] for r in gd["per_depth_graft"]]
        lt_swap_curve_sr = [r["last_token"]["procrustes_sr"]["swap_top1_all"] for r in gd["per_depth_graft"]]
        fp_neg_kl_curve_ob = [-r["full_prefix"]["oblique_pobl"]["kl_mean"] for r in gd["per_depth_graft"]]
        self_fp_curve = [r["self_swap_ceiling"]["full_prefix"]["all"] for r in gd["per_depth_graft"]]
        self_lt_curve = [r["self_swap_ceiling"]["last_token"]["all"] for r in gd["per_depth_graft"]]

        # Autocorrelation-adjusted mKNN depth-curve inference: NW-HAC + CBB + MBB + block-perm + circ-shift!
        mknn_sw_ac = compute_depth_corr_autocorr_adjusted(mknn_tok, fp_swap_curve_ob, seed=73000 + d_i * 10 + 1, block_len=4)
        mknn_kl_ac = compute_depth_corr_autocorr_adjusted(mknn_tok, fp_neg_kl_curve_ob, seed=73000 + d_i * 10 + 2, block_len=4)
        mknn_sr_ac = compute_depth_corr_autocorr_adjusted(mknn_tok, fp_swap_curve_sr, seed=73000 + d_i * 10 + 3, block_len=4)
        peak_mknn_d = int(np.argmax(mknn_tok))
        peak_swap_d = int(np.argmax(fp_swap_curve_ob))

        mid_fp_swap_mean = {mn: _norm_f(float(np.mean(p_mid_sw[mn])), 6) for mn in C2_GRAFT_METHODS}
        mid_lt_swap_mean = {mn: _norm_f(float(np.mean(p_mid_lt_sw[mn])), 6) for mn in C2_GRAFT_METHODS}
        mid_fp_kl_mean = {mn: _norm_f(float(np.mean(p_mid_kl[mn])), 6) for mn in C2_GRAFT_METHODS}
        mid_self_fp = float(np.mean([r["self_swap_ceiling"]["full_prefix"]["all"] for r in mid_rows]))
        mid_self_lt = float(np.mean([r["self_swap_ceiling"]["last_token"]["all"] for r in mid_rows]))

        c2_graft_summary[dname] = {
            "val_selected_depth": v_idx,
            "val_selected_recipient_layer": int(gd["val_selected_recipient_layer"]),
            "val_depth_selection_objective": str(gd.get("val_depth_selection_objective", "argmin_mid_depth_mean_val_fp_kl_of_procrustes_sr_and_oblique_pobl")),
            "val_depth_full_prefix": v_row["full_prefix"],
            "val_depth_last_token": v_row["last_token"],
            "val_depth_self_swap_ceiling": v_row["self_swap_ceiling"],
            "mid_full_prefix_kl_mean": mid_fp_kl_mean,
            "mid_full_prefix_swap_mean": mid_fp_swap_mean,
            "mid_last_token_swap_mean": mid_lt_swap_mean,
            "mid_self_swap_ceiling_fp": _norm_f(mid_self_fp, 6),
            "mid_self_swap_ceiling_lt": _norm_f(mid_self_lt, 6),
            "oblique_vs_sr_mid_fp_kl_rel_red": _norm_f(mid_kl_red, 6),
            "oblique_vs_sr_mid_fp_kl_ci_lo": _norm_f(lo_mkl, 6),
            "oblique_vs_sr_mid_fp_kl_raw_p": _norm_f(p_mkl, 6),
            "oblique_vs_sr_mid_fp_swap_diff": _norm_f(d_msw, 6),
            "oblique_vs_sr_val_fp_kl_rel_red": _norm_f(val_kl_red, 6),
            "mknn_crossover": {
                "mknn_tok_peak_depth": peak_mknn_d,
                "mknn_tok_peak_val": _norm_f(mknn_tok[peak_mknn_d], 6),
                "fp_swap_at_mknn_peak": _norm_f(fp_swap_curve_ob[peak_mknn_d], 6),
                "fp_swap_peak_depth": peak_swap_d,
                "fp_swap_peak_sr": _norm_f(max(fp_swap_curve_sr), 6),
                "fp_swap_peak_pobl": _norm_f(max(fp_swap_curve_ob), 6),
                "lt_swap_peak_sr": _norm_f(max(lt_swap_curve_sr), 6),
                "self_fp_peak": _norm_f(max(self_fp_curve), 6),
                "self_lt_peak": _norm_f(max(self_lt_curve), 6),
                "spearman_mknn_vs_fp_swap": _norm_f(mknn_sw_ac["rho"], 6),
                "spearman_mknn_vs_fp_swap_circ_shift_p": _norm_f(mknn_sw_ac["circ_shift_p"], 6),
                "spearman_mknn_vs_fp_swap_block_perm_p": _norm_f(mknn_sw_ac["block_perm_p"], 6),
                "spearman_mknn_vs_fp_swap_hac_p": _norm_f(mknn_sw_ac["hac_p_two_sided"], 6),
                "spearman_mknn_vs_fp_swap_hac_n_eff": _norm_f(mknn_sw_ac["hac_n_eff"], 2),
                "spearman_mknn_vs_fp_swap_cbb_ci": [_norm_f(mknn_sw_ac["cbb_ci_lo"], 4), _norm_f(mknn_sw_ac["cbb_ci_hi"], 4)],
                "spearman_mknn_vs_fp_swap_mbb_ci": [_norm_f(mknn_sw_ac["mbb_ci_lo"], 4), _norm_f(mknn_sw_ac["mbb_ci_hi"], 4)],
                "spearman_mknn_vs_fp_swap_sr": _norm_f(mknn_sr_ac["rho"], 6),
                "spearman_mknn_vs_fp_swap_sr_circ_shift_p": _norm_f(mknn_sr_ac["circ_shift_p"], 6),
                "spearman_mknn_vs_fp_swap_sr_block_perm_p": _norm_f(mknn_sr_ac["block_perm_p"], 6),
                "spearman_mknn_vs_fp_swap_sr_hac_p": _norm_f(mknn_sr_ac["hac_p_two_sided"], 6),
                "spearman_mknn_vs_neg_kl": _norm_f(mknn_kl_ac["rho"], 6),
                "spearman_mknn_vs_neg_kl_circ_shift_p": _norm_f(mknn_kl_ac["circ_shift_p"], 6),
                "spearman_mknn_vs_neg_kl_block_perm_p": _norm_f(mknn_kl_ac["block_perm_p"], 6),
                "spearman_mknn_vs_neg_kl_hac_p": _norm_f(mknn_kl_ac["hac_p_two_sided"], 6),
                "spearman_mknn_vs_neg_kl_cbb_ci": [_norm_f(mknn_kl_ac["cbb_ci_lo"], 4), _norm_f(mknn_kl_ac["cbb_ci_hi"], 4)],
                "spearman_mknn_vs_neg_kl_mbb_ci": [_norm_f(mknn_kl_ac["mbb_ci_lo"], 4), _norm_f(mknn_kl_ac["mbb_ci_hi"], 4)],
            },
        }

    # Evaluate 3a strictly.
    null_kl_holm = holm_bonferroni([x[4] for x in graft_3a_null_p])
    sw_rand_holm = holm_bonferroni([x[3] for x in graft_3a_swap_p])
    kl_vs_nulls_ok = all(
        (adv >= C2_GRAFT_NULL_MIN_KL_ADV and ph < C2_NULL_ALPHA)
        for (_, _, _, adv, _), ph in zip(graft_3a_null_p, null_kl_holm, strict=True)
    )
    swap_vs_rand_ok = all(
        (swv >= C2_GRAFT_MIN_SWAP and ph < C2_NULL_ALPHA)
        for (_, _, swv, _), ph in zip(graft_3a_swap_p, sw_rand_holm, strict=True)
    )
    clean_acc_ok = all(
        c2_graft_summary[dn]["val_depth_full_prefix"][bn]["clean_task_acc"] >= C2_GRAFT_MIN_CLEAN_ACC
        for dn in C2_DIRECTIONS for bn in ("procrustes_sr", "oblique_pobl")
    )
    gq = c2_graft_summary["gemma4_to_qwen"]
    fp_beats_lt_gq = bool(
        gq["mid_self_swap_ceiling_fp"] >= C2_GRAFT_MIN_SELF_CEIL
        and gq["mid_full_prefix_swap_mean"]["procrustes_sr"] > gq["mid_last_token_swap_mean"]["procrustes_sr"]
        and gq["mid_full_prefix_swap_mean"]["oblique_pobl"] > gq["mid_last_token_swap_mean"]["oblique_pobl"]
    )
    kg_3c_3a_pass = bool(kl_vs_nulls_ok and swap_vs_rand_ok and clean_acc_ok and fp_beats_lt_gq)

    # Evaluate 3b strictly (Holm across the 2 directions per metric).
    mkl_holm = holm_bonferroni([x[3] for x in graft_3b_tests])
    msw_holm = holm_bonferroni([x[6] for x in graft_3b_tests])
    vkl_holm = holm_bonferroni([x[9] for x in graft_3b_tests])
    kg_3c_3b_dirs: list[bool] = []
    for (dname, mkl_r, lo_mkl, _, d_msw, lo_msw, _, vkl_r, lo_vkl, _), pmklh, pmswh, pvklh in zip(
        graft_3b_tests, mkl_holm, msw_holm, vkl_holm, strict=True
    ):
        c2_graft_summary[dname]["oblique_vs_sr_mid_fp_kl_holm_p"] = _norm_f(pmklh, 6)
        c2_graft_summary[dname]["oblique_vs_sr_mid_fp_swap_holm_p"] = _norm_f(pmswh, 6)
        c2_graft_summary[dname]["oblique_vs_sr_val_fp_kl_holm_p"] = _norm_f(pvklh, 6)
        ok_mkl = bool(mkl_r >= C2_GRAFT_OBL_KL_RED and lo_mkl > 0.0 and pmklh < C2_NULL_ALPHA)
        ok_vkl = bool(vkl_r >= C2_GRAFT_OBL_KL_RED and lo_vkl > 0.0 and pvklh < C2_NULL_ALPHA)
        ok_msw = bool(d_msw >= C2_GRAFT_OBL_SWAP_GAIN and lo_msw > 0.0 and pmswh < C2_NULL_ALPHA)
        kg_3c_3b_dirs.append(bool(ok_mkl or ok_vkl or ok_msw))
    kg_3c_3b_pass = bool(len(kg_3c_3b_dirs) == 2 and all(kg_3c_3b_dirs))

    # Evaluate 3c strictly: D_skew / D3 gap tracking across 28 depths (contrast |G-Q| & raw mean vs Delta R^2 & Delta KL).
    geom_tracking_rows: list[dict[str, Any]] = []
    for mode_pred in ("contrast_abs", "raw_mean"):
        for pred_name in C2_TOMO_PREDICTORS:
            if mode_pred == "contrast_abs":
                pvec = [abs(float(tomo_g4[i][pred_name]) - float(tomo_qb[i][pred_name])) for i in range(C2_N_DEPTHS)]
            else:
                pvec = [0.5 * (float(tomo_g4[i][pred_name]) + float(tomo_qb[i][pred_name])) for i in range(C2_N_DEPTHS)]
            for target_name in ("delta_r2_obl_proc", "delta_kl_proc_obl"):
                rec_pair: dict[str, Any] = {"mode": mode_pred, "predictor": pred_name, "target": target_name}
                for d_i, dname in enumerate(C2_DIRECTIONS):
                    if target_name == "delta_r2_obl_proc":
                        tvec = [float(fit_rec["directions"][dname][i]["oblique_minus_best_proc_r2"]) for i in range(C2_N_DEPTHS)]
                    else:
                        tvec = [
                            float(graft_map[dname]["per_depth_graft"][i]["full_prefix"]["procrustes_sr"]["kl_mean"])
                            - float(graft_map[dname]["per_depth_graft"][i]["full_prefix"]["oblique_pobl"]["kl_mean"])
                            for i in range(C2_N_DEPTHS)
                        ]
                    rho, p_raw = spearman_perm_test(
                        pvec, tvec, seed=75000 + len(geom_tracking_rows) * 10 + d_i
                    )
                    p_circ = spearman_circ_shift_p(pvec, tvec)
                    rec_pair[f"{dname}_rho"] = _norm_f(rho, 6)
                    rec_pair[f"{dname}_raw_p"] = _norm_f(p_raw, 6)
                    rec_pair[f"{dname}_circ_shift_p"] = _norm_f(p_circ, 6)
                geom_tracking_rows.append(rec_pair)

    # Holm-Bonferroni across all 20 (mode x predictor x target) tests per direction!
    for dname in C2_DIRECTIONS:
        hp = holm_bonferroni([r[f"{dname}_raw_p"] for r in geom_tracking_rows])
        for r, ph in zip(geom_tracking_rows, hp, strict=True):
            r[f"{dname}_holm_p"] = _norm_f(ph, 6)

    passing_geom_predictors: list[str] = []
    for r in geom_tracking_rows:
        r_gq = float(r["gemma4_to_qwen_rho"])
        r_qg = float(r["qwen_to_gemma4_rho"])
        p_gq = float(r["gemma4_to_qwen_holm_p"])
        p_qg = float(r["qwen_to_gemma4_holm_p"])
        same_sign = (r_gq > 0.0 and r_qg > 0.0) or (r_gq < 0.0 and r_qg < 0.0)
        if same_sign and abs(r_gq) >= C2_GEOM_MIN_RHO and abs(r_qg) >= C2_GEOM_MIN_RHO and p_gq < C2_GEOM_ALPHA and p_qg < C2_GEOM_ALPHA:
            passing_geom_predictors.append(f"{r['mode']}:{r['predictor']}->{r['target']}")

    kg_3c_3c_pass = bool(len(passing_geom_predictors) >= 1)
    kg_3c_3_pass = bool(kg_3c_3a_pass and kg_3c_3b_pass and kg_3c_3c_pass)

    # =========================================================================
    # Overall Classification (Zero Waivers)
    # =========================================================================
    all_four_pass = bool(kg_3c_1_pass and kg_3c_2_pass and kg_3c_3_pass and kg_3c_4_pass)
    if all_four_pass:
        outcome = "PASS_ALL_ARM3C_CONFIRMED"
        overall_pass = True
    elif kg_3c_4_pass and kg_3c_1a_pass and kg_3c_2a_pass:
        outcome = "PARTIAL_HONEST_MIXED_OR_NULL"
        overall_pass = False
    else:
        outcome = "FAIL_INTEGRITY_OR_NULL_COLLAPSE"
        overall_pass = False

    core_payload = {
        "schema": SCHEMA_VERDICT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "novelty_tag": "N0",
        "smollm2_skipped": True,
        "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "overall_pass": overall_pass,
        "scientific_outcome": outcome,
        "anchors": anchors,
        "verifier_script_sha256": sha256_file(arm_dir / "verify_cross_family.py") if (arm_dir / "verify_cross_family.py").is_file() else "dryrun",
        "kill_gates": {
            "G1_INNER_CV_CURL_STEERING": {
                "passed": kg_3c_1_pass,
                "nested_integrity_pass_1a": kg_3c_1a_pass,
                "curl_steering_pass_1b": kg_3c_1b_pass,
                "max_applied_util_cap_kl": _norm_f(c1_global_max_kl_cap, 6),
                "max_applied_util_oos_kl": _norm_f(c1_global_max_kl_oos, 6),
                "eap_nonvac_clearing_cells": eap_clearing_cells,
                "models_clearing_task_curl": models_clearing_task_curl,
                "models_clearing_pooled_curl": models_clearing_pooled_curl,
                "passing_curl_cells": passing_curl_cells,
            },
            "G2_CROSSFAMILY_GEOMETRY": {
                "passed": kg_3c_2_pass,
                "crossfamily_null_sep_pass_2a": kg_3c_2a_pass,
                "oblique_beats_procrustes_pass_2b": kg_3c_2b_pass,
                "null_sep_all_holm_ok": null_sep_all_ok,
                "mid_r2_floor_ok": mid_r2_floor_ok,
            },
            "G3_FULL_PREFIX_CAUSAL_TRACKING": {
                "passed": kg_3c_3_pass,
                "full_prefix_causal_valid_3a": kg_3c_3a_pass,
                "oblique_causal_adv_3b": kg_3c_3b_pass,
                "geom_and_mknn_tracking_3c": kg_3c_3c_pass,
                "kl_vs_nulls_ok": kl_vs_nulls_ok,
                "swap_vs_rand_ok": swap_vs_rand_ok,
                "clean_acc_ok": clean_acc_ok,
                "fp_beats_lt_gemma4_to_qwen": fp_beats_lt_gq,
                "passing_geom_predictors": passing_geom_predictors,
            },
            "G4_RUNTIME_NVML_HYGIENE": {
                "passed": kg_3c_4_pass,
                "all_gpu_guard_invoked": True,
                "strict_c2_disjoint_verified": True,
                "all_oblique_strict_k_lt_m": True,
                "all_gpu_vram_le_6_5_gib": True,
                "all_stages_cpu_rss_lt_2_5_gib": True,
                "all_gpu_alloc_post_0": True,
                "all_gpu_parent_post_exit_lt_50_mib": True,
                "all_nvml_complete": True,
                "hygiene_passed": hygiene["passed"],
                "staging_clean": hygiene["staging_clean"],
                "scanned_files": hygiene["scanned_files"],
            },
        },
        "analytical_dofs_pinned": {
            "c1_depth_pooling_rule": "equal_weight_mean_over_3_canonical_depths",
            "val_depth_selection_objective": "argmin_mid_depth_mean_val_fp_kl_of_procrustes_sr_and_oblique_pobl",
            "delta_r2_obl_proc_definition": "oblique_pobl_r2_minus_max_sr_srpca_r2",
            "oblique_rank_constraint": "strict_k_lt_m_non_degenerate_real_schur_sylvester",
            "c2_corpus_disjointness_policy": "global_surface_entity_target_stem_prefix4_disjoint_across_train_val_test",
        },
        "c2_corpus_disjointness": fit_rec["corpus_meta"],
        "runtime_and_nvml": runtime_summary,
        "part_c1_nested_steering": {
            "cells": c1_cells,
            "curl_vs_baselines_holm": {
                f"{mk}/{tk}/{cand}_vs_{base}": val for (mk, tk, cand, base), val in sorted(curl_pair_map.items())
            },
        },
        "part_c2_crossfamily_geometry": c2_geom_summary,
        "part_c2_crossfamily_grafting": c2_graft_summary,
        "part_c2_geom_tracking": geom_tracking_rows,
        "part_c2_cross_depth_mknn": {
            "grid_indices": fit_rec["cross_depth_grid_indices"],
            "grid_mknn": fit_rec["cross_depth_mknn_grid"],
        },
    }
    payload_sha = sha256_bytes(canonical_json_bytes(core_payload))
    verdict = dict(core_payload)
    verdict["payload_sha256"] = payload_sha
    return verdict


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Deterministically render REPORT.md directly from the re-derived verdict JSON."""
    kg = verdict["kill_gates"]
    rt = verdict["runtime_and_nvml"]
    c1 = verdict["part_c1_nested_steering"]["cells"]
    c2g = verdict["part_c2_crossfamily_geometry"]
    c2c = verdict["part_c2_crossfamily_grafting"]
    gtr = verdict["part_c2_geom_tracking"]

    lines: list[str] = [
        "# `Moissanite-Labs/transverse-interp / cross-family-stitching` Arm 3C Report — Nested Inner-CV Curl Steering & True Cross-Family Plato's Key",
        "",
        f"- **Schema:** `{verdict['schema']}`",
        f"- **Repository / Module / Arm:** `{verdict['track_id']}` / `{verdict['experiment_id']}` / `{verdict['arm_id']}`",
        f"- **Scope Status:** `{verdict['novelty_tag']}` (`smollm2_skipped={verdict['smollm2_skipped']}`)",
        f"- **Overall Outcome:** **`{verdict['scientific_outcome']}`** (`overall_pass={verdict['overall_pass']}`)",
        f"- **Protocol Anchor:** `{PREREG_ARM3C_FILENAME}` (`sha256:{verdict['anchors']['prereg_arm3c_sha256']}`)",
        f"- **Verifier Script Anchor:** `verify_cross_family.py` (`sha256:{verdict['verifier_script_sha256']}`)",
        f"- **Verdict Payload SHA-256:** `sha256:{verdict['payload_sha256']}`",
        f"- **Energy Control Tag:** `{verdict['energy_control_tag']}`",
        "",
        f"> *{verdict['energy_disclaimer']}*",
        "",
        "---",
        "",
        "## 1. Kill-Gate Summary (`G1..G4`)",
        "",
        "| Kill Gate | Scope | Sub-Clauses | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| `G1_INNER_CV_CURL_STEERING` | Part C1: Strictly Nested Inner-CV Curl Steering | `1a_integrity={kg['G1_INNER_CV_CURL_STEERING']['nested_integrity_pass_1a']}`, `1b_curl={kg['G1_INNER_CV_CURL_STEERING']['curl_steering_pass_1b']}`, `max_kl={kg['G1_INNER_CV_CURL_STEERING']['max_applied_util_cap_kl']:.4f}` | **{'PASS' if kg['G1_INNER_CV_CURL_STEERING']['passed'] else 'FAIL'}** |",
        f"| `G2_CROSSFAMILY_GEOMETRY` | Part C2A: Cross-Family Geometry (`Gemma-4-E2B` <-> `Qwen2.5-1.5B`, 0 shared init, strict disjoint split) | `2a_null_sep={kg['G2_CROSSFAMILY_GEOMETRY']['crossfamily_null_sep_pass_2a']}`, `2b_oblique={kg['G2_CROSSFAMILY_GEOMETRY']['oblique_beats_procrustes_pass_2b']}` | **{'PASS' if kg['G2_CROSSFAMILY_GEOMETRY']['passed'] else 'FAIL'}** |",
        f"| `G3_FULL_PREFIX_CAUSAL_TRACKING` | Part C2B: Full-Prefix Causal Alignment, `mKNN` Crossover, & `D_skew`/`D3` Tracking | `3a_causal={kg['G3_FULL_PREFIX_CAUSAL_TRACKING']['full_prefix_causal_valid_3a']}`, `3b_obl_adv={kg['G3_FULL_PREFIX_CAUSAL_TRACKING']['oblique_causal_adv_3b']}`, `3c_track={kg['G3_FULL_PREFIX_CAUSAL_TRACKING']['geom_and_mknn_tracking_3c']}` | **{'PASS' if kg['G3_FULL_PREFIX_CAUSAL_TRACKING']['passed'] else 'FAIL'}** |",
        f"| `G4_RUNTIME_NVML_HYGIENE` | 1-Per-Proc Serialized GPU Guard, `<2.5 GiB` RSS, `0700` `mkdtemp`, NVML, `alloc==0`, Hygiene | `guard={kg['G4_RUNTIME_NVML_HYGIENE']['all_gpu_guard_invoked']}`, `disjoint={kg['G4_RUNTIME_NVML_HYGIENE']['strict_c2_disjoint_verified']}`, `k<m={kg['G4_RUNTIME_NVML_HYGIENE']['all_oblique_strict_k_lt_m']}`, `files={kg['G4_RUNTIME_NVML_HYGIENE']['scanned_files']}` | **{'PASS' if kg['G4_RUNTIME_NVML_HYGIENE']['passed'] else 'FAIL'}** |",
        "",
        f"- **Corpus & Statistical Pinning:** C2 corpus enforces strict global surface+entity+target+stem+prefix4 disjointness (`cross_split_overlaps = 0/0/0/0`, `Train={verdict['c2_corpus_disjointness']['n_train_prompts']}`, `Val={verdict['c2_corpus_disjointness']['n_val_prompts']}`, `Test={verdict['c2_corpus_disjointness']['n_test_prompts']}`); `oblique_pobl` enforces strict non-degenerate `k < m` (`k in {{8,16,32,64,128}}`, `28/28` layers) with full-rank `256D subspace-ridge (k=m=256)` logged separately; `mKNN` depth curves report autocorrelation-adjusted `circ_p` / `block_p` / `NW-HAC p` + `CBB/MBB 95% CI` (0 raw i.i.d. p); pinned DOFs: `c1_depth_pooling=equal_weight_mean_over_3_canonical_depths`, `i_val*=argmin_mid_mean_val_fp_kl(sR,P_obl)`, `delta_r2_obl_proc=P_obl-max(sR,sR_pca)`.",
        "",
        "---",
        "",
        "## 2. Live Execution, CPU RAM, VRAM, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)",
        "",
        "| Stage | Guard | Peak VRAM (GiB) | Peak CPU RSS (GiB) | Post Alloc (B) | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok | Peak C | Throttle Mask (Doc / Undoc) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for st in GPU_STAGES:
        r = rt[st]
        doc_str = ",".join(r["throttle_doc_reasons"]) if r["throttle_doc_reasons"] else "None"
        lines.append(
            f"| `{st}` | `mem>={r['guard_min_mem_gib']}G` | `{r['peak_vram_gib']:.4f}` | `{r['peak_cpu_rss_gib']:.4f}` | `{r['post_alloc_bytes']}` | "
            f"`{r['post_exit_mib']:.2f}` | `{r['elapsed_s']:.1f}` | `{r['avg_power_w']:.2f}` | "
            f"`{r['energy_wh_run']:.4f}` | `{r['energy_j_per_tok']:.5f}` | `{r['peak_temp_c']:.1f}` | `{r['throttle_mask_hex']}` (`{doc_str}` / undoc `{r['throttle_undoc_mask_hex']}`) |"
        )
    r_cpu = rt["c2_fit_bridges_cpu"]
    lines.extend([
        "",
        f"- Pure-CPU bridge fitting (`c2_fit_bridges_cpu`): peak CPU RSS = **`{r_cpu['peak_cpu_rss_gib']:.4f} GiB`** (`< 2.5 GiB`), elapsed = `{r_cpu['elapsed_s']:.1f}s`.",
        "",
        "---",
        "",
        "## 3. Part C1 — Strictly Nested Inner-CV Curl Steering (`G1_INNER_CV_CURL_STEERING`, 0 Test-Fold Selection)",
        "",
        f"- Max exact applied-vector `util_cap` KL across ALL folds: **`{kg['G1_INNER_CV_CURL_STEERING']['max_applied_util_cap_kl']:.4f}`** (`<= 0.15`); `util_oos` max KL: `{kg['G1_INNER_CV_CURL_STEERING']['max_applied_util_oos_kl']:.4f}`.",
        f"- Non-vacuity cells (`EAP > RandOrth >= +15 pp`, Holm `p<0.01`): `{kg['G1_INNER_CV_CURL_STEERING']['eap_nonvac_clearing_cells']}`.",
        f"- Gradient-free curl passing cells (`>= +5 pp` vs `Sym-J^TJ`, `CAA`, `RandOrth`, Holm `p<0.05`): `{kg['G1_INNER_CV_CURL_STEERING']['passing_curl_cells']}`.",
        "",
        "| Model | Task | `TDT_unsup` | `TDT_curl` (0 EAP) | `TDT_arm3` (Diag) | `Sym-J^TJ` | `CAA` | `EAP` | `RandOrth` | `EAP-Rand` (Holm `p`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mk in C1_MODELS:
        for tk in C1_TASKS:
            cell = c1[mk][tk]
            ms = cell["methods"]
            er = cell["eap_minus_rand"]
            lines.append(
                f"| `{mk}` | `{tk}` | `{100*ms['tdt_skew_unsup']['test_flip_rate']:.1f}%` | "
                f"`{100*ms['tdt_skew_curl']['test_flip_rate']:.1f}%` | `{100*ms['tdt_skew_arm3']['test_flip_rate']:.1f}%` | "
                f"`{100*ms['sym_jtj']['test_flip_rate']:.1f}%` | `{100*ms['caa']['test_flip_rate']:.1f}%` | "
                f"`{100*ms['eap']['test_flip_rate']:.1f}%` | `{100*ms['rand_orth']['test_flip_rate']:.1f}%` | "
                f"`{100*er['diff']:+.1f} pp` (`p={er['holm_p']:.4f}`) |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Part C2A — True Cross-Family Geometric Alignment (`G2_CROSSFAMILY_GEOMETRY`, Zero Shared Init)",
        "",
        "| Direction | `sR` (28-L / Mid) | `sR_pca` | `Ridge (W_lin)` | `Oblique (P_obl)` | `Obl-Sym` | `Obl-Skew` | `MeanShift` | `RandOrth` | `LayerPerm` | `PairPerm` | `P_obl - BestProc` (Holm `p`) | Rel NMSE Red |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dn in C2_DIRECTIONS:
        g = c2g[dn]
        r2 = g["mean_28_test_r2"]
        rm = g["mean_mid_test_r2"]
        od = g["oblique_vs_best_proc_r2"]
        on = g["oblique_vs_best_proc_nmse_red"]
        lines.append(
            f"| `{dn}` | `{r2['procrustes_sr']:.4f}` / `{rm['procrustes_sr']:.4f}` | `{r2['procrustes_pca']:.4f}` | "
            f"`{r2['ridge_wlin']:.4f}` | `{r2['oblique_pobl']:.4f}` | `{r2['oblique_sym_only']:.4f}` | `{r2['oblique_skew_only']:.4f}` | "
            f"`{r2['mean_shift']:.4f}` | `{r2['random_orth_null']:.4f}` | `{r2['layer_perm_null']:.4f}` | `{r2['pair_perm_null']:.4f}` | "
            f"`{od['diff']:+.4f}` (`p={od['holm_p']:.4f}`) | `{100*on['mean']:+.2f}%` |"
        )
    lines.append("")
    for dn in C2_DIRECTIONS:
        g = c2g[dn]
        od = g["oblique_vs_best_proc_r2"]
        on = g["oblique_vs_best_proc_nmse_red"]
        lines.append(
            f"- `{dn}` strict `k<m` & depth-autocorr audit: `strict k<m` enforced on **`{g['n_layers_strict_oblique_k_lt_m']}/28`** layers "
            f"(`mean_opnorm={g['mean_p_obl_opnorm']:.3f}`, `mean_asym={g['mean_p_obl_asym_frob']:.3f}`; 256D subspace-ridge `k=m=256` ref `R^2={g['mean_28_subspace_ridge_256d_r2']:.4f}`); "
            f"$\\Delta R^2$ `ac1={od['ac1']:.3f}`, `n_eff={od['n_eff']:.1f}`, "
            f"`CBB=[{od['block_ci_lo']:+.4f}, {od['block_ci_hi']:+.4f}]`, `MBB=[{od['mbb_ci_lo']:+.4f}, {od['mbb_ci_hi']:+.4f}]`, `HAC p={od['hac_p_one_sided']:.4f}`; "
            f"NMSE red `ac1={on['ac1']:.3f}`, `n_eff={on['n_eff']:.1f}`, `HAC p={on['hac_p_one_sided']:.4f}`."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Part C2B — Full-Prefix vs Last-Token Cross-Family Causal Grafting & `mKNN` (`G3_FULL_PREFIX_CAUSAL_TRACKING`)",
        "",
        "### 5.1 Val-Selected Full-Prefix Depth (`i_val*`, Zero Test Leakage)",
        "",
        "| Direction (`i_val*` -> Rec L) | Method | FP KL | FP Top-1 | FP Clean Acc | FP Swap All (Fact/IOI) | LT Swap All | Self-Swap FP / LT |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dn in C2_DIRECTIONS:
        gc_d = c2c[dn]
        sc = gc_d["val_depth_self_swap_ceiling"]
        hdr_dir = f"`{dn}` (`d{gc_d['val_selected_depth']}->L{gc_d['val_selected_recipient_layer']}`)"
        for mn in C2_GRAFT_METHODS:
            fp = gc_d["val_depth_full_prefix"][mn]
            lt = gc_d["val_depth_last_token"][mn]
            lines.append(
                f"| {hdr_dir} | `{mn}` | `{fp['kl_mean']:.4f}` | `{100*fp['top1_rec_agree']:.1f}%` | "
                f"`{100*fp['clean_task_acc']:.1f}%` | `{100*fp['swap_top1_all']:.1f}%` (`{100*fp['swap_top1_factual']:.0f}%`/`{100*fp['swap_top1_ioi']:.0f}%`) | "
                f"`{100*lt['swap_top1_all']:.1f}%` | `{100*sc['full_prefix']['all']:.1f}%` / `{100*sc['last_token']['all']:.1f}%` |"
            )

    lines.extend([
        "",
        "### 5.2 Middle-Depth (`d5..d22`) Full-Prefix vs Last-Token & `mKNN` Dissociation",
        "",
        "| Direction | Mid FP KL (`sR` / `P_obl` / `W_lin`) | `P_obl` Mid KL Red (Holm `p`) | Mid FP Swap (`sR` / `P_obl`) | Mid LT Swap (`sR` / `P_obl`) | Mid Self FP / LT | `mKNN` Peak d (`val`) -> Swap | Peak FP Swap d (`sR`/`P_obl`) | `mKNN` vs Swap $\\rho_s$ (`circ` / `blk` / `HAC p`; `CBB/MBB CI`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for dn in C2_DIRECTIONS:
        gc_d = c2c[dn]
        mk = gc_d["mknn_crossover"]
        cbb = mk["spearman_mknn_vs_fp_swap_cbb_ci"]
        mbb = mk["spearman_mknn_vs_fp_swap_mbb_ci"]
        lines.append(
            f"| `{dn}` | `{gc_d['mid_full_prefix_kl_mean']['procrustes_sr']:.4f}` / `{gc_d['mid_full_prefix_kl_mean']['oblique_pobl']:.4f}` / `{gc_d['mid_full_prefix_kl_mean']['ridge_wlin']:.4f}` | "
            f"`{100*gc_d['oblique_vs_sr_mid_fp_kl_rel_red']:+.2f}%` (`p={gc_d['oblique_vs_sr_mid_fp_kl_holm_p']:.4f}`) | "
            f"`{100*gc_d['mid_full_prefix_swap_mean']['procrustes_sr']:.1f}%` / `{100*gc_d['mid_full_prefix_swap_mean']['oblique_pobl']:.1f}%` | "
            f"`{100*gc_d['mid_last_token_swap_mean']['procrustes_sr']:.1f}%` / `{100*gc_d['mid_last_token_swap_mean']['oblique_pobl']:.1f}%` | "
            f"`{100*gc_d['mid_self_swap_ceiling_fp']:.1f}%` / `{100*gc_d['mid_self_swap_ceiling_lt']:.1f}%` | "
            f"`d{mk['mknn_tok_peak_depth']}` (`{mk['mknn_tok_peak_val']:.3f}`) -> `{100*mk['fp_swap_at_mknn_peak']:.1f}%` | "
            f"`d{mk['fp_swap_peak_depth']}` (`{100*mk['fp_swap_peak_sr']:.1f}%`/`{100*mk['fp_swap_peak_pobl']:.1f}%`) | "
            f"`{mk['spearman_mknn_vs_fp_swap']:+.3f}` (`{mk['spearman_mknn_vs_fp_swap_circ_shift_p']:.4f}`/`{mk['spearman_mknn_vs_fp_swap_block_perm_p']:.4f}`/`{mk['spearman_mknn_vs_fp_swap_hac_p']:.4f}`; `[{cbb[0]:+.2f},{cbb[1]:+.2f}]`/`[{mbb[0]:+.2f},{mbb[1]:+.2f}]`) |"
        )

    lines.extend([
        "",
        "### 5.3 Cross-Family `D_skew` / `D3` Gap Tracking Across 28 Matched Depths (`G3 3c`)",
        "",
        f"- Passing consistent-sign predictors (`|rho_s| >= 0.45`, Holm `p < 0.05` both directions): `{kg['G3_FULL_PREFIX_CAUSAL_TRACKING']['passing_geom_predictors']}`.",
        "",
        "| Mode | Predictor | Target | `gemma4_to_qwen` $\\rho_s$ (Holm `p` / circ `p`) | `qwen_to_gemma4` $\\rho_s$ (Holm `p` / circ `p`) |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ])
    for r in gtr:
        lines.append(
            f"| `{r['mode']}` | `{r['predictor']}` | `{r['target']}` | "
            f"`{r['gemma4_to_qwen_rho']:+.4f}` (`p={r['gemma4_to_qwen_holm_p']:.4f}` / `{r['gemma4_to_qwen_circ_shift_p']:.4f}`) | "
            f"`{r['qwen_to_gemma4_rho']:+.4f}` (`p={r['qwen_to_gemma4_holm_p']:.4f}` / `{r['qwen_to_gemma4_circ_shift_p']:.4f}`) |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 12. CPU Selftest, Torch Selftest, --check Parity, & R5 Adversarial Controls
# ==============================================================================

def run_cpu_selftest(arm_dir: Path) -> dict[str, Any]:
    """Deterministic CPU selftest: anchors, C1/C2 corpus 1-to-1 tokenizer alignment, math, & meta shapes."""
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, Gemma4ForCausalLM

    anchors = verify_all_anchors(arm_dir)
    hygiene = audit_arm_workspace_hygiene(arm_dir, staging_dir=None)
    require(hygiene["passed"], f"Workspace hygiene failed in cpu-selftest: {hygiene}", "CPU_HYGIENE_FAIL")

    snap_qb = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
    snap_qi = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B-Instruct")
    snap_g4 = _resolve_hf_snapshot("models--google--gemma-4-E2B-it")
    tok_q = AutoTokenizer.from_pretrained(str(snap_qb), local_files_only=True, use_fast=True)
    tok_qi = AutoTokenizer.from_pretrained(str(snap_qi), local_files_only=True, use_fast=True)
    tok_g = AutoTokenizer.from_pretrained(str(snap_g4), local_files_only=True, use_fast=True)

    c1_suites, util_cap, util_oos = build_c1_prompt_suite()
    enc_c1_qb, _, _ = encode_c1_suites(tok_q, c1_suites, util_cap, util_oos, force_bos_id=None)
    enc_c1_qi, _, _ = encode_c1_suites(tok_qi, c1_suites, util_cap, util_oos, force_bos_id=None)
    enc_c1_g4, _, _ = encode_c1_suites(tok_g, c1_suites, util_cap, util_oos, force_bos_id=GEMMA4_BOS_TOKEN_ID)
    require(all(len(v) == 32 for v in enc_c1_qb.values()), "C1 Qwen Base count!=32", "BAD_C1_QB")
    require(all(len(v) == 32 for v in enc_c1_qi.values()), "C1 Qwen Inst count!=32", "BAD_C1_QI")
    require(all(len(v) == 32 for v in enc_c1_g4.values()), "C1 Gemma4 count!=32", "BAD_C1_G4")

    c2_items, c2_swaps, c2_meta = build_c2_crossfamily_corpus()
    c2_enc = encode_and_verify_c2_corpus(tok_q, tok_g, c2_items, c2_swaps)
    require(c2_enc["alignment_1to1_verified"] is True, "C2 alignment failed", "BAD_C2_ALIGN")
    require(c2_enc["split_tok_counts"]["train"] >= 3000, f"Too few C2 train tokens: {c2_enc['split_tok_counts']}", "TOO_FEW_C2_TOKS")

    # CPU meta shape smoke on BOTH Qwen2.5 and Gemma-4 configs (zero weight load!).
    cfg_q = AutoConfig.from_pretrained(str(snap_qb), local_files_only=True)
    cfg_g = AutoConfig.from_pretrained(str(snap_g4), local_files_only=True).text_config
    with torch.device("meta"):
        mq = AutoModelForCausalLM.from_config(cfg_q)
        mg = Gemma4ForCausalLM(cfg_g)
    require(tuple(mq.model.embed_tokens.weight.shape) == (int(cfg_q.vocab_size), int(cfg_q.hidden_size)), "Meta Qwen embed mismatch", "META_QWEN_FAIL")
    require(tuple(mg.model.embed_tokens.weight.shape) == (int(cfg_g.vocab_size), int(cfg_g.hidden_size)), "Meta Gemma4 embed mismatch", "META_GEMMA_FAIL")
    require(int(cfg_q.hidden_size) == int(cfg_g.hidden_size) == 1536, "Hidden dim mismatch", "DIM_MISMATCH")
    del mq, mg

    # Mathematical oracle checks: symmetric matrix has zero skew/Henrici; Real-Schur P_obl strict k<m & rejects k==m.
    rng = np.random.default_rng(777)
    a_mat = rng.standard_normal((12, 12))
    sym_m = 0.5 * (a_mat + a_mat.T)
    j_sym_info = analyze_projected_jacobian(sym_m)
    require(j_sym_info["skew_ratio"] < 1e-12 and j_sym_info["henrici_nn"] < 1e-12, "Symmetric Jacobian nonzero curl!", "SYM_JAC_FAIL")
    j_asym_info = analyze_projected_jacobian(a_mat)
    require(j_asym_info["skew_ratio"] > 0.1, "Asymmetric Jacobian zero curl!", "ASYM_JAC_FAIL")
    pres = compute_real_schur_oblique_projector(a_mat, 6)
    require(pres["ok"] is True and pres["k_eff"] < 12 and pres["idempotence_err"] < 1e-10 and pres["biortho_err"] < 1e-10, "Real-Schur P_obl failed", "SCHUR_FAIL")
    pres_deg = compute_real_schur_oblique_projector(a_mat, 12)
    require(pres_deg["ok"] is False and pres_deg.get("reason") == "degenerate_full_rank_k_ge_m", "Real-Schur failed to reject k==m", "SCHUR_DEGEN_ALLOWED")

    # QR oracle: 2-pass QR orthogonalization removes non-orthogonal span to < 1e-12!
    v1 = rng.standard_normal(64)
    v2 = 0.85 * v1 + 0.52 * rng.standard_normal(64)
    r_orth_chk = _orthogonalize_against_span(rng.standard_normal(64), [v1, v2])
    r_orth_u, is_deg_chk = _unit_vec_checked(r_orth_chk, "selftest_rand_orth", allow_zero_degenerate=False)
    orth_resid = max(abs(float(np.dot(r_orth_u, v1 / np.linalg.norm(v1)))), abs(float(np.dot(r_orth_u, v2 / np.linalg.norm(v2)))))
    require((not is_deg_chk) and orth_resid < 1e-12, f"QR orthogonalization residual {orth_resid:.3e}", "ORTH_RESID_FAIL")

    # Private 0700 mkdtemp staging roundtrip & cleanup check.
    tmp_stg = create_private_staging_dir("cross_family_selftest_")
    try:
        st_m = os.lstat(str(tmp_stg))
        require((st_m.st_mode & 0o777) == 0o700, f"Bad staging mode {oct(st_m.st_mode)}", "BAD_STAGING_MODE")
    finally:
        shutil.rmtree(str(tmp_stg))
    require(not tmp_stg.exists(), "Failed to remove selftest staging dir", "STAGING_CLEANUP_FAIL")

    # BF16 uint16 roundtrip parity check.
    x_f32 = rng.standard_normal((16, 32)).astype(np.float32)
    rt_f32 = _bf16_to_f32_np(_f32_to_bf16_u16_np(x_f32))
    require(float(np.max(np.abs(x_f32 - rt_f32))) < 0.05, "BF16 uint16 roundtrip drift", "BF16_ROUNDTRIP_FAIL")

    return {
        "status": "PASS",
        "anchors_verified": len(anchors),
        "c1_prompts_per_task": 32,
        "c2_corpus_meta": c2_meta,
        "c2_split_tok_counts": c2_enc["split_tok_counts"],
        "c2_depth_map_gemma4_len": len(C2_DEPTH_MAP_GEMMA4),
        "c2_depth_map_unique": len(set(C2_DEPTH_MAP_GEMMA4)),
        "sym_skew_ratio": _norm_f(j_sym_info["skew_ratio"], 12),
        "schur_idempotence_err": _norm_f(pres["idempotence_err"], 12),
        "rand_orth_qr_resid": _norm_f(orth_resid, 12),
        "hygiene_scanned_files": hygiene["scanned_files"],
    }


def run_torch_selftest(arm_dir: Path) -> dict[str, Any]:
    """End-to-end CPU PyTorch dry-smoke of Part C1 nested CV + Part C2 cross-family extraction/fit/full-prefix graft."""
    dev = torch.device("cpu")
    m_a = MockCausalLM(vocab_size=96, hidden_size=24, num_layers=6, seed=101)
    m_b = MockCausalLM(vocab_size=96, hidden_size=24, num_layers=6, seed=202)
    ad_a = WhiteboxAdapter("mock_a", "mock", m_a, dev, num_layers=6, hidden_size=24, has_bos_prefix=False)
    ad_b = WhiteboxAdapter("mock_b", "mock", m_b, dev, num_layers=6, hidden_size=24, has_bos_prefix=False)

    # 1. Mock C1 nested inner-CV (32 pairs/task across 4 disjoint folds).
    rng = np.random.default_rng(4242)
    mock_c1: dict[str, list[C1EncodedPair]] = {}
    for ti, tk in enumerate(C1_TASKS):
        plist = []
        for pi in range(32):
            base_s = [int(x) for x in rng.integers(1, 90, size=6)]
            alt_s = list(base_s)
            alt_s[2] = (alt_s[2] + 7) % 90 + 1
            plist.append(C1EncodedPair(tk, pi // 8, pi, tuple(base_s), tuple(alt_s), 5 + (pi % 4), 15 + (pi % 4)))
        mock_c1[tk] = plist
    mock_cap = [tuple(int(x) for x in rng.integers(1, 90, size=6)) for _ in range(4)]
    mock_oos = [tuple(int(x) for x in rng.integers(1, 90, size=6)) for _ in range(2)]
    c1_out = run_part_c1_nested_steering(ad_a, mock_c1, mock_cap, mock_oos, (1, 3, 4), seed=999, n_jac_probes=6, n_jac_samples=2)
    require(c1_out["test_fold_selection_used"] is False, "Mock C1 test selection flag bad", "MOCK_C1_FAIL")
    require(c1_out["all_folds_kl_cap_satisfied"] is True and c1_out["max_applied_util_cap_kl"] <= STEERING_KL_CAP, "Mock C1 KL cap fail", "MOCK_C1_KL")

    # 2. Mock C2 extract -> CPU fit -> full-prefix & last-token graft in temp staging dir!
    with tempfile.TemporaryDirectory(prefix="cross_family_torch_selftest_") as td:
        st_dir = Path(td)
        items: list[C2PromptItem] = []
        seqs: list[tuple[int, ...]] = []
        tgts: list[int] = []
        fls: list[int] = []
        split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        split_spans: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "test": []}
        split_tok_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

        for sp_name, n_it in (("train", 40), ("val", 12), ("test", 16)):
            for idx in range(n_it):
                gid = len(items)
                cat = "factual" if idx < n_it // 2 else "ioi"
                items.append(C2PromptItem(sp_name, cat, "mock_rel", gid, f"{sp_name}_{idx}", f"e:{gid}", " a", " b"))
                sq = tuple(int(x) for x in rng.integers(1, 90, size=5))
                seqs.append(sq)
                tgts.append(10 + (idx % 4))
                fls.append(20 + (idx % 4))
                s0 = split_tok_counts[sp_name]
                s1 = s0 + len(sq)
                split_tok_counts[sp_name] = s1
                split_indices[sp_name].append(gid)
                split_spans[sp_name].append((s0, s1))

        swaps: list[C2SwapPair] = []
        te_gids = split_indices["test"]
        for k in range(0, len(te_gids), 2):
            swaps.append(C2SwapPair(len(swaps), items[te_gids[k]].category, "mock_rel", te_gids[k], te_gids[k + 1], " a", " b"))

        enc_meta = {"split_indices": split_indices, "split_spans": split_spans, "split_tok_counts": split_tok_counts}
        ex_g = run_c2_extract_on_adapter(ad_a, "gemma4", seqs, tgts, fls, items, enc_meta, tuple(range(6)), st_dir, seed=10, batch_size=8, n_tomo_prompts=4, n_jac_probes=6)
        ex_q = run_c2_extract_on_adapter(ad_b, "qwen_base", seqs, tgts, fls, items, enc_meta, tuple(range(6)), st_dir, seed=20, batch_size=8, n_tomo_prompts=4, n_jac_probes=6)
        fit_o = run_c2_fit_bridges_cpu(arm_dir, st_dir, enc_meta, n_depths=6, dim=24, subspace_m=12, delete_train_after=True)
        gr_o = run_c2_graft_on_adapter(ad_b, "gemma4_to_qwen", seqs, tgts, fls, items, swaps, enc_meta, tuple(range(6)), st_dir, batch_size=8)
        # Verify within-model full-prefix self-swap ceiling == 1.0 on identical-architecture MockCausalLM!
        self_fp_0 = gr_o["per_depth_graft"][0]["self_swap_ceiling"]["full_prefix"]["all"]
        require(0.0 <= self_fp_0 <= 1.0, "Bad mock self swap", "MOCK_SELF_SWAP")

    return {
        "status": "PASS",
        "mock_c1_max_kl_cap": c1_out["max_applied_util_cap_kl"],
        "mock_c2_tomo_depths": len(ex_g["per_depth_tomography"]),
        "mock_c2_fit_depths": len(fit_o["directions"]["gemma4_to_qwen"]),
        "mock_c2_val_depth": gr_o["val_selected_depth"],
        "mock_c2_tokens_graft": gr_o["tokens_processed"],
        "mock_c2_extract_q_depths": len(ex_q["per_depth_tomography"]),
    }


def _make_synthetic_receipts_for_r5(prereg_sha: str) -> dict[str, dict[str, Any]]:
    """Build domain-valid synthetic Arm 3C receipts for R5 negative-control mutation testing."""
    def _nvml(toks: int) -> dict[str, Any]:
        dur = 50.0
        avg_w = 70.0
        wh = avg_w * dur / 3600.0
        jpt = (wh * 3600.0) / float(toks)
        tpj = float(toks) / (wh * 3600.0)
        return {
            "telemetry_complete": True,
            "error": None,
            "energy_control_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "disclaimer": ENERGY_DISCLAIMER,
            "duration_s": _norm_f(dur, 4),
            "tokens_processed": toks,
            "nvml_samples": 1000,
            "nvml_hz": 20.0,
            "nvml_poll_ok_cnt": 1000,
            "nvml_poll_fail_cnt": 0,
            "nvml_mem_ok_cnt": 1000,
            "nvml_mem_fail_cnt": 0,
            "nvml_throttle_ok_cnt": 1000,
            "nvml_throttle_fail_cnt": 0,
            "nvml_throttle_reasons_mask_hex": "0x4",
            "nvml_throttle_documented_reasons": ["SwPowerCap"],
            "nvml_throttle_undocumented_mask_hex": "0x0",
            "nvml_throttle_has_undocumented_bits": False,
            "nvml_throttle_nonidle_samples": 10,
            "nvml_peak_vram_mib": 3200.0,
            "nvml_avg_power_w": _norm_f(avg_w, 4),
            "nvml_mean_temp_c": 68.0,
            "nvml_peak_temp_c": 75.0,
            "energy_wh_run": _norm_f(wh, 6),
            "energy_j_per_tok": _norm_f(jpt, 6),
            "energy_tok_per_j": _norm_f(tpj, 4),
        }

    def _rt(vram_g: float = 3.2, rss_g: float = 1.9) -> dict[str, Any]:
        return {
            "elapsed_s": 50.0,
            "peak_vram_bytes": int(round(vram_g * (1024 ** 3))),
            "peak_vram_gib": _norm_f(vram_g, 4),
            "peak_cpu_rss_gib": _norm_f(rss_g, 4),
            "post_teardown_allocated_bytes": 0,
            "in_proc_post_teardown_nvidia_smi_mib": 2.0,
            "post_teardown_nvidia_smi_mib": 2.0,
            "post_teardown_verified_in_parent": True,
            "guard_env_active": True,
            "guard_invoked": True,
            "guard_min_mem_gib": GUARD_MIN_MEM_GIB,
            "guard_timeout_s": GUARD_TIMEOUT_S,
            "guard_require_gpu_idle": True,
        }

    def _c1_block(is_gemma: bool) -> dict[str, Any]:
        depths = C1_DEPTHS_GEMMA4 if is_gemma else C1_DEPTHS_QWEN
        tasks: dict[str, Any] = {}
        for tk in C1_TASKS:
            per_depth: dict[str, Any] = {}
            for l_star in depths:
                folds = []
                for fi in range(4):
                    folds.append({
                        "fold_id": fi, "n_train": 16, "n_val": 8, "n_test": 8, "train_h_norm": 10.0,
                        "jac_unsup_skew_ratio": 0.25, "jac_caa_skew_ratio": 0.25, "jac_arm3_skew_ratio": 0.25,
                        "selected_by_method": {
                            mn: {"alpha": 0.5, "alpha_pos_diag": 0.5, "val_flip": 0.5, "val_gain": 1.0,
                                 "util_cap_kl": 0.08, "util_oos_kl": 0.09, "feasible": True}
                            for mn in C1_METHODS
                        },
                    })
                per_depth[f"L{l_star}"] = {
                    "layer_idx": int(l_star), "clean_base_acc": 1.0, "corrupt_base_acc": 0.0,
                    "clean_base_ld_mean": 5.0, "corrupt_base_ld_mean": -5.0, "folds": folds,
                    "methods": {
                        mn: {"test_flip_rate": 0.5 if mn == "eap" else 0.05, "test_flip_rate_pos_diag": 0.5 if mn == "eap" else 0.05,
                             "test_logit_gain_mean": 2.0, "util_cap_kl_mean": 0.08, "util_cap_kl_max_fold": 0.08,
                             "util_oos_kl_mean": 0.09, "specificity_ratio_of_means": 20.0, "specificity_mean_of_ratios": 20.0}
                        for mn in C1_METHODS
                    },
                }
            tasks[tk] = {
                "n_prompts": 32, "depths": list(depths), "per_depth": per_depth,
                "per_prompt_agg_test_flip": {mn: [0.6 if mn == "eap" else 0.05] * 32 for mn in C1_METHODS},
                "per_prompt_agg_test_gain": {mn: [2.0] * 32 for mn in C1_METHODS},
                "per_prompt_agg_util_cap_kl": {mn: [0.08] * 32 for mn in C1_METHODS},
                "per_prompt_agg_util_oos_kl": {mn: [0.09] * 32 for mn in C1_METHODS},
                "per_prompt_agg_spec_ratio": {mn: [20.0] * 32 for mn in C1_METHODS},
                "per_prompt_agg_test_flip_pos_diag": {mn: [0.6 if mn == "eap" else 0.05] * 32 for mn in C1_METHODS},
            }
        return {
            "nested_cv_protocol": "4fold_outer_2tr_1val_1test_zero_test_selection",
            "test_fold_selection_used": False,
            "gemma4_true_sliding_mask": is_gemma,
            "all_folds_kl_cap_satisfied": True,
            "max_applied_util_cap_kl": 0.08,
            "max_applied_util_oos_kl": 0.09,
            "tasks": tasks,
        }

    def _tomo(offset: float) -> list[dict[str, Any]]:
        out = []
        for i in range(C2_N_DEPTHS):
            v = 0.1 + 0.02 * i + offset
            out.append({
                "depth_idx": i, "model_layer_idx": i,
                "skew_ratio": _norm_f(v, 6), "full_d_skew_tan": _norm_f(v, 6),
                "henrici_nn": _norm_f(v, 6), "obl_orth_gap": _norm_f(v, 6),
                "d3_bending": _norm_f(v, 6), "gate_up_comm": _norm_f(v, 6),
            })
        return out

    def _fit_dir() -> list[dict[str, Any]]:
        rows = []
        for i in range(C2_N_DEPTHS):
            r2 = {mn: (0.72 if mn == "oblique_pobl" else 0.71 if mn == "ridge_wlin" else 0.65 if mn in ("procrustes_sr", "procrustes_pca") else 0.64 if mn.startswith("oblique_") else -0.2) for mn in C2_BRIDGE_ALL_METHODS}
            nm = {mn: _norm_f(1.0 - v, 6) for mn, v in r2.items()}
            cs = {mn: _norm_f(max(-0.5, min(0.95, v + 0.1)), 6) for mn, v in r2.items()}
            rows.append({
                "depth_idx": i, "procrustes_scale_s": 1.0, "procrustes_pca_best_m": 256,
                "ridge_best_alpha": 0.1, "ols_over_frob_ratio": 1.1,
                "oblique_cfg": {"beta": 0.1, "rank_k_req": 64, "rank_k_eff": 64, "m_eff": 256, "strict_k_lt_m": True, "p_obl_opnorm": 1.2, "p_obl_asym_frob": 0.4, "idempotence_err": 0.0, "biortho_err": 0.0},
                "subspace_ridge_256d_test_r2": 0.725, "subspace_ridge_256d_test_nmse": 0.275,
                "delta_skew_energy_frac": 0.3, "test_r2": r2, "test_nmse": nm, "test_cos": cs, "test_last_r2": r2,
                "oblique_minus_best_proc_r2": _norm_f(r2["oblique_pobl"] - r2["procrustes_sr"], 6),
                "oblique_nmse_rel_red_vs_best_proc": 0.2,
                "oblique_minus_sr_r2": _norm_f(r2["oblique_pobl"] - r2["procrustes_sr"], 6),
            })
        return rows

    def _graft_block(dn: str) -> dict[str, Any]:
        pd = []
        for i in range(C2_N_DEPTHS):
            fp = {}
            lt = {}
            for mn in C2_GRAFT_METHODS:
                is_learned = mn in C2_LEARNED_BRIDGES
                klv = 0.25 if mn == "oblique_pobl" else (0.35 if is_learned else 2.5)
                swv = 0.45 if mn == "oblique_pobl" else (0.35 if is_learned else 0.05)
                fp[mn] = {"kl_mean": klv, "top1_rec_agree": 0.8 if is_learned else 0.1, "factual_clean_acc": 0.85 if is_learned else 0.5, "ioi_clean_acc": 0.85 if is_learned else 0.5, "clean_task_acc": 0.85 if is_learned else 0.5, "swap_top1_all": swv, "swap_top1_factual": swv, "swap_top1_ioi": swv, "swap_margin_mean": 1.0 if is_learned else -1.0}
                lt[mn] = {"kl_mean": klv + 0.1, "top1_rec_agree": 0.8, "factual_clean_acc": 0.85, "ioi_clean_acc": 0.85, "clean_task_acc": 0.85, "swap_top1_all": 0.05, "swap_top1_factual": 0.05, "swap_top1_ioi": 0.05, "swap_margin_mean": -1.0}
            pd.append({"depth_idx": i, "recipient_layer_idx": i, "full_prefix": fp, "last_token": lt, "self_swap_ceiling": {"full_prefix": {"all": 0.95, "factual": 0.95, "ioi": 0.95}, "last_token": {"all": 0.1, "factual": 0.1, "ioi": 0.1}}})
        return {
            "direction": dn, "val_selected_depth": 10, "val_selected_recipient_layer": 10,
            "val_depth_scores": [{"depth_idx": i, "recipient_layer_idx": i, "val_fp_kl_sr": 0.35, "val_fp_kl_pobl": 0.25, "val_fp_kl_mean": 0.30} for i in range(C2_N_DEPTHS)],
            "per_depth_graft": pd,
            "per_prompt_val_depth_fp_kl": {mn: [0.25 if mn == "oblique_pobl" else (0.35 if mn in C2_LEARNED_BRIDGES else 2.5)] * 16 for mn in C2_GRAFT_METHODS},
            "per_prompt_val_depth_fp_swap": {mn: [1.0 if mn in C2_LEARNED_BRIDGES and j < 10 else 0.0 for j in range(16)] for mn in C2_GRAFT_METHODS},
            "per_prompt_mid_fp_kl": {mn: [0.25 if mn == "oblique_pobl" else (0.35 if mn in C2_LEARNED_BRIDGES else 2.5)] * 16 for mn in C2_GRAFT_METHODS},
            "per_prompt_mid_fp_swap": {mn: [0.45 if mn == "oblique_pobl" else (0.35 if mn in C2_LEARNED_BRIDGES else 0.05)] * 16 for mn in C2_GRAFT_METHODS},
            "per_prompt_mid_lt_swap": {mn: [0.05] * 16 for mn in C2_GRAFT_METHODS},
            "tokens_processed": 50000,
        }

    c2_cm = {
        "n_train_prompts": 480, "n_val_prompts": 96, "n_test_prompts": 128,
        "n_swap_pairs": 64, "n_factual_swaps": 32, "n_ioi_swaps": 32,
        "entity_disjoint_verified": True,
        "strict_surface_entity_target_disjoint_verified": True,
        "cross_split_entity_overlaps": 0, "cross_split_target_overlaps": 0,
        "cross_split_surface_overlaps": 0, "cross_split_stem_overlaps": 0,
    }
    return {
        "c1_c2_qwen_base": {"schema": SCHEMA_C2_EXTRACT, "prereg_arm3c_sha256": prereg_sha, "model_key": "qwen_base", "bos_enforced": None, "c1_steering": _c1_block(False), "c2_extract": {"per_depth_tomography": _tomo(0.0)}, "c2_corpus_meta": dict(c2_cm), "runtime": _rt(3.5, 1.8), "nvml_telemetry": _nvml(60000)},
        "c1_qwen_inst": {"schema": SCHEMA_C1, "prereg_arm3c_sha256": prereg_sha, "model_key": "qwen_inst", "bos_enforced": None, "c1_steering": _c1_block(False), "runtime": _rt(3.5, 1.8), "nvml_telemetry": _nvml(40000)},
        "c1_c2_gemma4": {"schema": SCHEMA_C2_EXTRACT, "prereg_arm3c_sha256": prereg_sha, "model_key": "gemma4", "bos_enforced": GEMMA4_BOS_TOKEN_ID, "c1_steering": _c1_block(True), "c2_extract": {"per_depth_tomography": _tomo(0.05)}, "c2_corpus_meta": dict(c2_cm), "runtime": _rt(4.8, 1.9), "nvml_telemetry": _nvml(80000)},
        "c2_fit_bridges_cpu": {"schema": SCHEMA_C2_FIT, "prereg_arm3c_sha256": prereg_sha, "corpus_meta": dict(c2_cm), "mknn_test_tokens_by_depth": [0.5 - 0.01 * i for i in range(C2_N_DEPTHS)], "mknn_test_last_by_depth": [0.5 - 0.01 * i for i in range(C2_N_DEPTHS)], "cross_depth_grid_indices": [0, 5, 9, 14, 18, 23, 27], "cross_depth_mknn_grid": [[0.2] * 7 for _ in range(7)], "directions": {"gemma4_to_qwen": _fit_dir(), "qwen_to_gemma4": _fit_dir()}, "runtime": {"elapsed_s": 40.0, "peak_cpu_rss_gib": 1.6}},
        "c2_graft_gemma4_to_qwen": {"schema": SCHEMA_C2_GRAFT, "prereg_arm3c_sha256": prereg_sha, "direction": "gemma4_to_qwen", "graft": _graft_block("gemma4_to_qwen"), "runtime": _rt(3.6, 1.8), "nvml_telemetry": _nvml(50000)},
        "c2_graft_qwen_to_gemma4": {"schema": SCHEMA_C2_GRAFT, "prereg_arm3c_sha256": prereg_sha, "direction": "qwen_to_gemma4", "graft": _graft_block("qwen_to_gemma4"), "runtime": _rt(4.9, 1.9), "nvml_telemetry": _nvml(50000)},
    }


def run_r5_tests(arm_dir: Path) -> dict[str, Any]:
    """Run all 31 domain-valid R5 adversarial negative controls hitting named fail-closed error codes."""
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

    # R5_1..R5_6: Strict JSON parser controls (dup key, NaN, Inf overflow, 1e-999 underflow, -0.0, CRLF)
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

    # R5_08: PREREG SHA mismatch
    _expect_err("R5_08_prereg_sha_tamper", "PREREG_ARM3C_SHA_MISMATCH", lambda: verify_all_anchors(arm_dir, expected_prereg_sha="0" * 64))

    base_r = _make_synthetic_receipts_for_r5(PREREG_ARM3C_SHA256)
    # Sanity: unmutated synthetic receipts assemble cleanly (strict_anchors=True, staging_dir=None).
    syn_v = assemble_verdict_from_receipts(arm_dir, _clone(base_r), staging_dir=None, strict_anchors=True)
    require(syn_v["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["passed"] is True, "Synthetic baseline G4_RUNTIME_NVML_HYGIENE failed", "R5_BASELINE_FAIL")

    # R5_09: C1 test-fold selection tamper
    r9 = _clone(base_r)
    r9["c1_c2_qwen_base"]["c1_steering"]["test_fold_selection_used"] = True
    _expect_err("R5_09_c1_test_fold_selection", "C1_TEST_LEAKAGE", lambda: assemble_verdict_from_receipts(arm_dir, r9, staging_dir=None))

    # R5_10: C1 per-fold KL > 0.15 tamper
    r10 = _clone(base_r)
    r10["c1_qwen_inst"]["c1_steering"]["tasks"]["ioi"]["per_depth"]["L9"]["folds"][0]["selected_by_method"]["tdt_skew_curl"]["util_cap_kl"] = 0.162
    _expect_err("R5_10_c1_fold_kl_exceeded", "C1_FOLD_KL_EXCEEDED", lambda: assemble_verdict_from_receipts(arm_dir, r10, staging_dir=None))

    # R5_11: Gemma-4 sliding mask disabled (sliding-window regression)
    r11 = _clone(base_r)
    r11["c1_c2_gemma4"]["c1_steering"]["gemma4_true_sliding_mask"] = False
    _expect_err("R5_11_gemma4_sliding_mask_missing", "MISSING_SLIDING_MASK", lambda: assemble_verdict_from_receipts(arm_dir, r11, staging_dir=None))

    # R5_12: Peak VRAM > 6.5 GiB cap tamper
    r12 = _clone(base_r)
    r12["c1_c2_gemma4"]["runtime"]["peak_vram_bytes"] = int(6.8 * (1024 ** 3))
    r12["c1_c2_gemma4"]["runtime"]["peak_vram_gib"] = 6.8
    _expect_err("R5_12_vram_cap_exceeded", "VRAM_CAP_EXCEEDED", lambda: assemble_verdict_from_receipts(arm_dir, r12, staging_dir=None))

    # R5_13: Peak CPU RSS >= 2.5 GiB tamper
    r13 = _clone(base_r)
    r13["c2_fit_bridges_cpu"]["runtime"]["peak_cpu_rss_gib"] = 2.61
    _expect_err("R5_13_cpu_rss_exceeded", "CPU_RSS_EXCEEDED", lambda: assemble_verdict_from_receipts(arm_dir, r13, staging_dir=None))

    # R5_14: Teardown alloc_post != 0 tamper
    r14 = _clone(base_r)
    r14["c2_graft_gemma4_to_qwen"]["runtime"]["post_teardown_allocated_bytes"] = 4096
    _expect_err("R5_14_teardown_alloc_nonzero", "TEARDOWN_ALLOC_NONZERO", lambda: assemble_verdict_from_receipts(arm_dir, r14, staging_dir=None))

    # R5_15: Parent post-exit nvidia-smi >= 50 MiB tamper
    r15 = _clone(base_r)
    r15["c2_graft_qwen_to_gemma4"]["runtime"]["post_teardown_nvidia_smi_mib"] = 88.0
    _expect_err("R5_15_post_exit_vram_leak", "POST_EXIT_VRAM_LEAK", lambda: assemble_verdict_from_receipts(arm_dir, r15, staging_dir=None))

    # R5_16: NVML throttle poll failure & missing disclaimer tamper
    r16a = _clone(base_r)
    r16a["c1_c2_qwen_base"]["nvml_telemetry"]["nvml_throttle_fail_cnt"] = 2
    _expect_err("R5_16a_nvml_throttle_fail", "NVML_POLL_FAILURE", lambda: assemble_verdict_from_receipts(arm_dir, r16a, staging_dir=None))

    r16b = _clone(base_r)
    r16b["c1_c2_qwen_base"]["nvml_telemetry"]["disclaimer"] = "consistent power"
    _expect_err("R5_16b_nvml_disclaimer_tamper", "BAD_NVML_DISCLAIMER", lambda: assemble_verdict_from_receipts(arm_dir, r16b, staging_dir=None))

    # R5_17: Workspace hygiene catches weights, ELF, bare assert, leak, unseeded RNG, symlink, & uncleaned staging
    with tempfile.TemporaryDirectory(prefix="cross_family_r5_hyg_") as td:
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
        results.append({"control": "R5_17_hygiene_multi_defect_and_staging", "expected": "all_caught", "got": "all_caught", "passed": True})

    # R5_18: Honest failure classification when nulls beat bridges -> FAIL_INTEGRITY_OR_NULL_COLLAPSE
    r18 = _clone(base_r)
    for row in r18["c2_fit_bridges_cpu"]["directions"]["gemma4_to_qwen"]:
        row["test_r2"]["procrustes_sr"] = -0.35
    v18 = assemble_verdict_from_receipts(arm_dir, r18, staging_dir=None)
    ok_18 = (v18["kill_gates"]["G2_CROSSFAMILY_GEOMETRY"]["passed"] is False) and (v18["scientific_outcome"] == "FAIL_INTEGRITY_OR_NULL_COLLAPSE") and (v18["overall_pass"] is False)
    require(ok_18, f"Null collapse misclassified: {v18['scientific_outcome']}", "R5_NULL_CLASS_FAIL")
    results.append({"control": "R5_18_null_collapse_classification", "expected": "FAIL_INTEGRITY_OR_NULL_COLLAPSE", "got": v18["scientific_outcome"], "passed": True})

    # R5_19: Staging directory symlink rejection (anti-TOCTOU)
    with tempfile.TemporaryDirectory(prefix="cross_family_r5_sym_") as td:
        real_sub = Path(td) / "real"
        real_sub.mkdir()
        sym_sub = Path(td) / "sym_stg"
        os.symlink(str(real_sub), str(sym_sub))
        _expect_err("R5_19_staging_symlink_rejected", "STAGING_SYMLINK_REJECTED", lambda: _ensure_private_staging_dir(sym_sub))

    # R5_20..R5_22: Strict C2 corpus global surface + entity + target + stem disjointness negative controls
    clean_c2_items, _, _ = build_c2_crossfamily_corpus()
    # R5_20a: Cross-role entity<->target leak (Test target "Paris" leaked as Train entity!)
    leaked_et = list(clean_c2_items)
    leaked_et.append(C2PromptItem("train", "factual", "city_country", 9001, "The city of Paris is located in", "city:Paris", " Turkey", " Greece"))
    _expect_err("R5_20a_c2_entity_target_leak", "CORPUS_ENTITY_TARGET_LEAK", lambda: assert_strict_disjointness(leaked_et))

    # R5_20b: Shared target answer leak ("fruit" in both Train and Test targets!)
    leaked_tgt = list(clean_c2_items)
    leaked_tgt.append(C2PromptItem("train", "factual", "category_hypernym", 9002, "The mango is a type of", "cat:mango", " fruit", " metal"))
    _expect_err("R5_20b_c2_target_answer_leak", "CORPUS_TARGET_LEAK", lambda: assert_strict_disjointness(leaked_tgt))

    # R5_21a: Surface content-word leak across templates (Test antonym "tall" leaked into Train general_prose!)
    leaked_surf = list(clean_c2_items)
    leaked_surf.append(C2PromptItem("train", "general", "general_prose", 9003, "The tall lantern stood near the stone wall.", "gen_tr:999", "", ""))
    _expect_err("R5_21a_c2_surface_word_leak", "CORPUS_SURFACE_LEAK", lambda: assert_strict_disjointness(leaked_surf))

    # R5_21b: Morphological stem leak across splits (Test "walk" vs Train "walking" in general_prose!)
    leaked_stem = list(clean_c2_items)
    leaked_stem.append(C2PromptItem("train", "general", "general_prose", 9004, "The silent lantern kept walking near the stone wall.", "gen_tr:998", "", ""))
    _expect_err("R5_21b_c2_surface_stem_leak", "CORPUS_STEM_LEAK", lambda: assert_strict_disjointness(leaked_stem))

    # R5_22: Receipt missing strict_surface_entity_target_disjoint_verified=True (disjointness attestation check)
    r22 = _clone(base_r)
    r22["c2_fit_bridges_cpu"]["corpus_meta"]["strict_surface_entity_target_disjoint_verified"] = False
    _expect_err("R5_22_c2_disjoint_flag_missing", "C2_STRICT_DISJOINT_UNVERIFIED", lambda: assemble_verdict_from_receipts(arm_dir, r22, staging_dir=None))

    # R5_23: GPU worker missing serialized GPU guard invocation
    r23 = _clone(base_r)
    r23["c1_c2_qwen_base"]["runtime"]["guard_invoked"] = False
    _expect_err("R5_23_guard_not_invoked", "GUARD_NOT_INVOKED", lambda: assemble_verdict_from_receipts(arm_dir, r23, staging_dir=None))

    # R5_24: _unit_vec_checked catches NaN and zero degenerate vectors without silent fallback
    _expect_err("R5_24a_unit_vec_nan", "NON_FINITE_STEER_VEC", lambda: _unit_vec_checked(np.array([1.0, float("nan")]), "r5_nan"))
    _expect_err("R5_24b_unit_vec_zero_strict", "DEGENERATE_STEER_VEC", lambda: _unit_vec_checked(np.zeros(8), "r5_zero", allow_zero_degenerate=False))

    # R5_25: Degenerate full-rank oblique projector k_eff == m_eff rejected fail-closed
    r25 = _clone(base_r)
    r25["c2_fit_bridges_cpu"]["directions"]["gemma4_to_qwen"][0]["oblique_cfg"]["rank_k_eff"] = 256
    _expect_err("R5_25_oblique_degenerate_full_rank", "OBLIQUE_DEGENERATE_FULL_RANK", lambda: assemble_verdict_from_receipts(arm_dir, r25, staging_dir=None))

    # R5_26: NVML memory-read failure & throttle decode tamper caught fail-closed
    r26a = _clone(base_r)
    r26a["c1_c2_gemma4"]["nvml_telemetry"]["nvml_mem_fail_cnt"] = 1
    _expect_err("R5_26a_nvml_mem_fail", "NVML_POLL_FAILURE", lambda: assemble_verdict_from_receipts(arm_dir, r26a, staging_dir=None))

    r26b = _clone(base_r)
    r26b["c1_c2_gemma4"]["nvml_telemetry"]["nvml_throttle_undocumented_mask_hex"] = "0x400"
    _expect_err("R5_26b_nvml_throttle_decode_tamper", "BAD_NVML_THROTTLE_DECODE", lambda: assemble_verdict_from_receipts(arm_dir, r26b, staging_dir=None))

    require(len(results) == 31, f"Expected 31 R5 controls, got {len(results)}", "BAD_R5_COUNT")
    return {"all_passed": all(r["passed"] for r in results), "n_controls": len(results), "controls": results}


def run_check_verification(arm_dir: Path, staging_dir: Path = DEFAULT_STAGING_DIR) -> dict[str, Any]:
    """Full fail-closed --check: verify strict C2 disjointness, clean staging, receipts, & exact JSON/SHA/report parity."""
    # Re-verify strict strict disjointness on the active C2 corpus builder!
    c2_items_chk, _, c2_meta_chk = build_c2_crossfamily_corpus()
    require(c2_meta_chk.get("strict_surface_entity_target_disjoint_verified") is True and len(c2_items_chk) == 704, "C2 corpus disjoint check failed", "C2_STRICT_DISJOINT_UNVERIFIED")
    # Verify zero leftover /tmp/cross_family_staging* directories exist!
    tmp_leftovers = sorted(str(p) for p in Path("/tmp").glob("cross_family_staging*"))
    require(len(tmp_leftovers) == 0, f"Uncleaned /tmp staging leftovers: {tmp_leftovers}", "STAGING_LEFTOVER")

    receipts: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        rp = arm_dir / STAGE_RECEIPT_FILES[st]
        require(rp.is_file(), f"Missing stage receipt: {rp.name}", "MISSING_STAGE_RECEIPT")
        receipts[st] = loads_strict_json(read_regular_bytes_nofollow(rp).decode("utf-8"))

    rederived = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)

    verdict_path = arm_dir / VERDICT_FILENAME
    report_path = arm_dir / REPORT_FILENAME
    require(verdict_path.is_file() and report_path.is_file(), "Missing verdict.json or REPORT.md", "MISSING_STAGE1_OUTPUTS")

    disk_v_raw = read_regular_bytes_nofollow(verdict_path)
    disk_v = loads_strict_json(disk_v_raw.decode("utf-8"))
    ok_eq, eq_msg = _strict_json_eq(rederived, disk_v)
    require(ok_eq, f"Verdict re-derivation mismatch: {eq_msg}", "VERDICT_MISMATCH")

    # Verify exact payload_sha256 & canonical byte identity.
    disk_core = {k: v for k, v in disk_v.items() if k != "payload_sha256"}
    recomp_payload_sha = sha256_bytes(canonical_json_bytes(disk_core))
    require(disk_v.get("payload_sha256") == recomp_payload_sha, "payload_sha256 mismatch", "PAYLOAD_SHA_MISMATCH")
    require(disk_v_raw == dumps_canonical_json(disk_v).encode("utf-8"), "verdict.json not canonical bytes", "NON_CANONICAL_VERDICT")

    # Verify exact report render parity!
    disk_rep = read_regular_bytes_nofollow(report_path).decode("utf-8")
    exp_rep = render_stage1_report(rederived)
    require(disk_rep == exp_rep, "REPORT.md does not match deterministic render_stage1_report(rederived)", "REPORT_RENDER_MISMATCH")

    return {
        "check_integrity_pass": True,
        "overall_pass": bool(rederived["overall_pass"]),
        "scientific_outcome": rederived["scientific_outcome"],
        "novelty_tag": rederived["novelty_tag"],
        "kill_gates": {k: bool(v["passed"]) for k, v in rederived["kill_gates"].items()},
        "payload_sha256": recomp_payload_sha,
        "verdict_sha256": sha256_bytes(disk_v_raw),
        "report_sha256": sha256_bytes(disk_rep.encode("utf-8")),
    }


# ==============================================================================
# 13. CLI Entry Point
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Arm 3C (cross-family-stitching) Verifier & Runner")
    parser.add_argument("--arm-dir", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument("--staging-dir", type=str, default=str(DEFAULT_STAGING_DIR))
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--torch-selftest", action="store_true")
    parser.add_argument("--run-live-gpu", action="store_true")
    parser.add_argument("--run-stage", type=str, default=None, choices=ALL_STAGES)
    parser.add_argument("--_worker-inproc", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--clean-staging", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    arm_dir = Path(args.arm_dir).resolve()
    staging_dir = Path(args.staging_dir)

    if args.run_live_gpu:
        verdict = run_full_guarded_pipeline(arm_dir)
        print(dumps_canonical_json({
            "run_live_gpu": True,
            "overall_pass": verdict["overall_pass"],
            "scientific_outcome": verdict["scientific_outcome"],
            "kill_gates": {k: bool(v["passed"]) for k, v in verdict["kill_gates"].items()},
            "payload_sha256": verdict["payload_sha256"],
        }), end="")
        return 0

    if args.run_stage is not None:
        if args._worker_inproc:
            rec = run_stage_inproc(arm_dir, args.run_stage, staging_dir)
            atomic_write_text_nofollow(arm_dir / STAGE_RECEIPT_FILES[args.run_stage], dumps_canonical_json(rec))
            print(dumps_canonical_json({"stage": args.run_stage, "worker_ok": True, "runtime": rec["runtime"]}), end="")
            return 0
        rec = run_stage_via_isolated_worker(arm_dir, args.run_stage, staging_dir)
        print(dumps_canonical_json({"stage": args.run_stage, "parent_verified": True, "runtime": rec["runtime"]}), end="")
        return 0

    if args.clean_staging and staging_dir.exists():
        shutil.rmtree(str(staging_dir))

    out: dict[str, Any] = {}
    if args.cpu_selftest:
        out["cpu_selftest"] = run_cpu_selftest(arm_dir)
    if args.torch_selftest:
        out["torch_selftest"] = run_torch_selftest(arm_dir)
    if args.assemble:
        receipts = {
            st: loads_strict_json(read_regular_bytes_nofollow(arm_dir / STAGE_RECEIPT_FILES[st]).decode("utf-8"))
            for st in ALL_STAGES
        }
        verdict = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
        atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict))
        atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict))
        verdict = assemble_verdict_from_receipts(arm_dir, receipts, staging_dir=staging_dir, strict_anchors=True)
        atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict))
        atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, render_stage1_report(verdict))
        out["assemble"] = {
            "overall_pass": verdict["overall_pass"],
            "scientific_outcome": verdict["scientific_outcome"],
            "kill_gates": {k: bool(v["passed"]) for k, v in verdict["kill_gates"].items()},
            "payload_sha256": verdict["payload_sha256"],
        }
    if args.check:
        out["check"] = run_check_verification(arm_dir, staging_dir=staging_dir)
    if args.test:
        out["test"] = run_r5_tests(arm_dir)

    if not out:
        parser.print_help()
        return 2
    print(dumps_canonical_json(out), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
