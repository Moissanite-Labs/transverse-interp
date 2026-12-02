#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Arm 3B Self-Contained Real-LLM Verifier (platos-key-base-instruct)
Plato's Key Base <-> Instruct Geometric Bridge, Curl/D3 Crossover, & Zero-Shot Grafting:
  - Qwen2.5-1.5B Base <-> Qwen2.5-1.5B-Instruct (L=28, H=1536, SwiGLU, shared tokenizer)
  - Orthogonal Procrustes (sR) vs. Unconstrained Ridge/OLS (W_lin) vs. Oblique Biorthogonal
    Spectral+Skew Bridge (P_obl = R_k L_k^T via Real Schur + Sylvester) + Matched Nulls
  - Layer-by-layer post-training curl (D_skew^tan), Henrici non-normality (eta_NN), and
    SwiGLU order-3 commutator (D3, [J_up, J_gate]) tracking + mKNN vs. functional crossover
  - Zero-shot cross-model hidden-state grafting (Base->Inst & Inst->Base) across all 28 layers

Strictly 1 model per fresh GPU worker process under serialized GPU resource guards (<2.5 GiB CPU RSS
via meta + direct-to-GPU safetensors streaming, peak VRAM <= 6.5 GiB, alloc_post == 0, parent
post-exit nvidia-smi < 50 MiB), real NVML power/thermal/throttle telemetry with laptop disclaimer,
zero weights/binaries left in repository, deterministic --check rederivation, and R5 --test.
"""

from __future__ import annotations

import argparse
import ast
import copy
import ctypes
import gc
import hashlib
import json
import math
import mmap
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Enforce offline Hugging Face access before importing transformers/torch.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.dont_write_bytecode = True

# Isolate CUDA in parent / CPU-only modes; preserve caller visibility inside GPU worker subprocesses.
_ORIG_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
if "--_worker-inproc" not in sys.argv[1:]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy import linalg as scipy_linalg
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


# =============================================================================
# 1. Constants, Anchors, Strict JSON, Secure I/O, & Hygiene Auditor
# =============================================================================

TRACK_ID = "Moissanite-Labs/transverse-interp"
EXPERIMENT_ID = "platos-key-base-instruct"
ARM_ID = "arm3b_platos_key_bridge"
SCHEMA_VERDICT = "transverse_interp_arm3b_verdict.v1"
SCHEMA_EXTRACT = "transverse_interp_arm3b_extract_receipt.v1"
SCHEMA_BRIDGES = "transverse_interp_arm3b_bridges_receipt.v1"
SCHEMA_GRAFT = "transverse_interp_arm3b_graft_receipt.v1"

PREREG_FILENAME = "PROTOCOL.md"
PREREG_EXPECTED_SHA256 = "eba3c2279b9995e346e297ffc8d5a8c135c54ba8ede987ddf282fd2a164b4197"
ARM3_QWEN_BASE_SHA256 = "fc2f7e1d7de39188ce2b5984192f8bd5a33688cf86f2bcce7123c57f2cdeb890"
ARM3_QWEN_INST_SHA256 = "2fad04f3a9e7bd5dd7a6950631a4ed7309eb8b3040a758a2dc532393479de8cf"

VERDICT_FILENAME = "verdict.json"
REPORT_FILENAME = "REPORT.md"
STAGING_DIR_PREFIX = "platos_key_staging_"
LEGACY_PREDICTABLE_STAGING_DIR = Path("/tmp/platos_key_staging")

REQUIRED_ANCHOR_RELS = (
    ("PROTOCOL.md", PREREG_EXPECTED_SHA256),
    ("../real-llm-tomography/metrics_qwen_base.json", ARM3_QWEN_BASE_SHA256),
    ("../real-llm-tomography/metrics_qwen_inst.json", ARM3_QWEN_INST_SHA256),
)

ENERGY_CONTROL_TAG = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
TOKEN_DENOM_CONVENTION = "logical_sequence_tokens_per_full_stage_eval"
TOKEN_DENOM_EXTRACT = "extract_pass_tokens_plus_28x_tomo_layer_tokens"
TOKEN_DENOM_GRAFT = "graft_forward_pass_tokens_across_all_sweeps"

GPU_STAGES = ("extract_base", "extract_inst", "graft_base_to_inst", "graft_inst_to_base")
ALL_STAGES = ("extract_base", "extract_inst", "fit_bridges_cpu", "graft_base_to_inst", "graft_inst_to_base")
DIRECTIONS = ("base_to_inst", "inst_to_base")
BRIDGE_METHODS = (
    "identity",
    "mean_shift",
    "procrustes_sr",
    "ridge_wlin",
    "oblique_pobl",
    "random_orth_null",
    "layer_perm_null",
)
LEARNED_BRIDGES = ("procrustes_sr", "ridge_wlin", "oblique_pobl")
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0, 20.0, 100.0)
OLS_ALPHA = 1e-8
OBLIQUE_SUBSPACE_M = 256
OBLIQUE_RANKS = (8, 16, 32, 64, 128, 256)
OBLIQUE_RANKS_STRICT = (8, 16, 32, 64, 128, 192)
OBLIQUE_BETAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MKNN_K = 10
FUNC_LAYER_START = 5
FUNC_LAYER_END = 22  # inclusive [5, 22]
VAL_LAYER_KL_WEIGHT = 0.25
VAL_LAYER_OBJECTIVE_DESC = (
    "0.5*(acc_sr+acc_obl) - 0.25*0.5*(kl_sr+kl_obl) on clean Val [L5..L22] "
    "(same-prompt continuity only; code-chosen, not pinned in PREREG text)"
)
LAYER_BLOCK_BOOT_LEN = 5
LAYER_BLOCK_PERM_LEN = 4

PEAK_VRAM_CAP_GIB = 6.5
PEAK_CPU_RSS_CAP_GIB = 2.5
POST_EXIT_VRAM_CAP_MIB = 50.0
# Standard public NVML clock throttle reason bits (0x001..0x100) + explicitly disclosed laptop bit 0x400.
DOCUMENTED_NVML_THROTTLE_MASK = 0x00000000000001FF
OBSERVED_UNDOCUMENTED_LAPTOP_NVML_MASK = 0x0000000000000400
KNOWN_NVML_THROTTLE_MASK = DOCUMENTED_NVML_THROTTLE_MASK | OBSERVED_UNDOCUMENTED_LAPTOP_NVML_MASK

# Preregistered kill-gate thresholds (bound verbatim to PROTOCOL.md).
KG1_NULL_COHEN_D_MIN = 0.8
KG1_NULL_HOLM_P_MAX = 0.01
KG1_OBL_R2_GAIN_MIN = 0.02
KG1_OBL_NMSE_REL_RED_MIN = 0.05
KG1_OBL_HOLM_P_MAX = 0.01
KG1_OBL_VS_RIDGE_MAX_GAP = 0.01

KG2_SPEARMAN_ABS_MIN = 0.45
KG2_PERM_HOLM_P_MAX = 0.05
KG2_PERM_DRAWS = 2000

KG3_KL_MAX = 0.50
KG3_KL_NULL_MARGIN_MIN = 0.50
KG3_TOP1_MIN = 0.70
KG3_CLEAN_REC_MIN = 0.70
KG3_SWAP_REC_MIN = 0.25
KG3_NULL_SWAP_MAX = 0.10
KG3_HOLM_P_MAX = 0.01
KG3_OBL_KL_REL_RED_MIN = 0.10
KG3_OBL_REC_GAIN_PP_MIN = 0.03
KG3_BOOT_DRAWS = 2000

# Non-self-matching split needles for static hygiene audit.
HOST_PATH_NEEDLE = "/ho" + "me/"
MAC_PATH_NEEDLE = "/Us" + "ers/"
BANNED_WEIGHT_EXTS = {
    ".pt", ".pth", ".bin", ".safetensors", ".npy", ".npz", ".pkl",
    ".pickle", ".slqi", ".slgb", ".slqw", ".slhs", ".gguf", ".ckpt",
    ".onnx", ".h5", ".hdf5",
}
UNSEEDED_RANDOM_FUNCS = {
    "random", "randint", "randrange", "choice", "choices", "shuffle",
    "sample", "uniform", "gauss", "normalvariate", "betavariate",
}
UNSEEDED_NP_FUNCS = {
    "rand", "randn", "randint", "random", "choice", "shuffle",
    "permutation", "uniform", "normal", "standard_normal", "integers",
}
UNSEEDED_TORCH_FUNCS = {
    "rand", "randn", "randint", "randperm", "normal",
    "bernoulli", "multinomial", "rand_like", "randn_like", "randint_like",
}


class VerificationError(RuntimeError):
    """Fail-closed semantic verification error with stable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def require(cond: bool, message: str, code: str = "VERIFICATION_FAILED") -> None:
    """Fail-closed invariant check replacing bare assert statements."""
    if not bool(cond):
        raise VerificationError(code, message)


def _norm_f(val: float, ndigits: int = 6) -> float:
    require(
        type(val) in (int, float, np.floating, np.integer) and math.isfinite(float(val)),
        f"Non-finite numeric value: {val!r}",
        "NONFINITE_VALUE",
    )
    r = round(float(val), ndigits)
    if r == 0.0:
        return 0.0
    return r


def _norm_p(val: float) -> float:
    """Normalize a p-value in [0, 1] without rounding tiny nonzero p-values to 0.0."""
    require(
        type(val) in (int, float, np.floating, np.integer) and math.isfinite(float(val)),
        f"Non-finite p-value: {val!r}",
        "NONFINITE_VALUE",
    )
    p = float(val)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if p < 1e-4:
        # Preserve 4 significant digits in scientific notation (safe above IEEE underflow).
        return float(f"{max(p, 1e-300):.4e}")
    return _norm_f(p, 6)


def _fmt_p(val: float) -> str:
    """Format a p-value cleanly for Markdown tables without masking tiny values as 0.0000."""
    p = float(val)
    if p <= 0.0:
        return "<1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _is_real_int(val: Any) -> bool:
    return type(val) is int


def _is_real_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _open_dir_chain_nofollow(dir_path: Path) -> int:
    """Walk directory ancestors segment-by-segment with O_DIRECTORY | O_NOFOLLOW."""
    require(".." not in dir_path.parts, f"Path traversal refused: {dir_path}", "PATH_TRAVERSAL")
    parts = dir_path.parts
    o_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        o_dir |= os.O_CLOEXEC
    if len(parts) == 0:
        # Bare relative filename like Path("x").parent -> current working directory "."
        return os.open(".", o_dir)
    if dir_path.is_absolute():
        fd = os.open(parts[0], o_dir)
        start = 1
    else:
        fd = os.open(".", o_dir)
        start = 0
    try:
        for seg in parts[start:]:
            if seg in ("", "."):
                continue
            nxt = os.open(seg, o_dir, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except OSError as exc:
        os.close(fd)
        raise VerificationError("SYMLINK_OR_DIR_OPEN", f"Failed secure dir walk {dir_path}: {exc}") from exc


def read_regular_bytes_nofollow(path: Path) -> bytes:
    """Read regular file safely with O_NOFOLLOW + O_NONBLOCK + pre/post fstat(S_ISREG)."""
    require(".." not in path.parts, f"Path traversal refused: {path}", "PATH_TRAVERSAL")
    parent_fd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        try:
            fd = os.open(path.name, flags, dir_fd=parent_fd)
        except OSError as exc:
            raise VerificationError("FILE_OPEN_FAILED", f"Cannot open {path.name}: {exc}") from exc
    finally:
        os.close(parent_fd)
    try:
        st1 = os.fstat(fd)
        require(stat.S_ISREG(st1.st_mode), f"Non-regular file refused: {path.name}", "NON_REGULAR_FILE")
        chunks: list[bytes] = []
        while True:
            blk = os.read(fd, 65536)
            if not blk:
                break
            chunks.append(blk)
        st2 = os.fstat(fd)
        require(stat.S_ISREG(st2.st_mode), f"File changed type during read: {path.name}", "NON_REGULAR_FILE")
        return b"".join(chunks)
    finally:
        os.close(fd)


def atomic_write_text_nofollow(path: Path, text: str) -> None:
    """Atomically write LF-only UTF-8 text via O_CREAT | O_EXCL | O_NOFOLLOW .tmp + rename + dir fsync."""
    require("\r" not in text, f"CR character forbidden in {path.name}", "CRLF_FORBIDDEN")
    data = text.encode("utf-8")
    parent_fd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        fd = os.open(tmp_name, flags, 0o644, dir_fd=parent_fd)
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                require(n > 0, "Short write on atomic temp file", "WRITE_FAILED")
                written += n
            os.fsync(fd)
        except Exception:
            os.close(fd)
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_name, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def _reject_unsafe_staging_path(staging_dir: Path) -> None:
    """Refuse path traversal, repository residence, or predictable /tmp/platos_key_staging."""
    require(".." not in staging_dir.parts, f"Path traversal refused in staging_dir: {staging_dir}", "PATH_TRAVERSAL")
    require(
        "transverse-interp" not in staging_dir.parts,
        f"Staging directory must stay strictly outside repository: {staging_dir}",
        "STAGING_INSIDE_REPO",
    )
    require(
        staging_dir != LEGACY_PREDICTABLE_STAGING_DIR
        and not (
            staging_dir.parent == LEGACY_PREDICTABLE_STAGING_DIR.parent
            and staging_dir.name == LEGACY_PREDICTABLE_STAGING_DIR.name
        ),
        f"Predictable world-writable staging path refused (use private 0700 mkdtemp): {staging_dir}",
        "STAGING_PREDICTABLE_PATH",
    )


def create_private_staging_dir(base_dir: Path | None = None, prefix: str = STAGING_DIR_PREFIX) -> Path:
    """Create a randomized private 0700 staging directory via tempfile.mkdtemp outside repository."""
    parent = Path(tempfile.gettempdir()).resolve() if base_dir is None else base_dir
    require("transverse-interp" not in parent.parts, f"Staging parent inside repository: {parent}", "STAGING_INSIDE_REPO")
    created = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
    os.chmod(str(created), 0o700)
    validate_private_staging_dir(created, create_if_missing=False)
    return created


def _open_staging_dir_fd(staging_dir: Path, *, create_if_missing: bool = False) -> int:
    """Open private 0700 staging_dir via O_DIRECTORY | O_NOFOLLOW and verify st_uid == getuid() & mode 0700."""
    _reject_unsafe_staging_path(staging_dir)
    require(bool(staging_dir.name) and staging_dir.name not in (".", ".."), f"Invalid staging_dir: {staging_dir}", "INVALID_PATH")
    parent_fd = _open_dir_chain_nofollow(staging_dir.parent)
    o_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        o_dir |= os.O_CLOEXEC
    try:
        if create_if_missing:
            try:
                os.mkdir(staging_dir.name, 0o700, dir_fd=parent_fd)
            except FileExistsError:
                pass
        try:
            dir_fd = os.open(staging_dir.name, o_dir, dir_fd=parent_fd)
        except OSError as exc:
            raise VerificationError("STAGING_SYMLINK_REFUSED", f"Cannot open staging dir safely {staging_dir}: {exc}") from exc
    finally:
        os.close(parent_fd)
    try:
        st = os.fstat(dir_fd)
        require(stat.S_ISDIR(st.st_mode), f"Staging path is not a directory: {staging_dir}", "STAGING_NOT_DIR")
        require(st.st_uid == os.getuid(), f"Staging dir owner mismatch (uid={st.st_uid} != {os.getuid()})", "STAGING_UID_MISMATCH")
        require(
            (st.st_mode & 0o077) == 0,
            f"Staging dir permissions too permissive ({oct(stat.S_IMODE(st.st_mode))}); require 0700",
            "STAGING_INSECURE_MODE",
        )
        return dir_fd
    except Exception:
        os.close(dir_fd)
        raise


def validate_private_staging_dir(staging_dir: Path, *, create_if_missing: bool = False) -> Path:
    """Validate (or safely create) a private 0700 staging directory with O_NOFOLLOW + st_uid checks."""
    dir_fd = _open_staging_dir_fd(staging_dir, create_if_missing=create_if_missing)
    os.close(dir_fd)
    return staging_dir


def save_npy_nofollow(staging_dir: Path, filename: str, arr: np.ndarray) -> None:
    """Atomically write a .npy array into a verified private 0700 staging dir with O_CREAT|O_EXCL|O_NOFOLLOW."""
    require(
        bool(filename) and filename == Path(filename).name and ".." not in filename and "/" not in filename,
        f"Invalid staging filename: {filename!r}",
        "INVALID_STAGING_FILENAME",
    )
    dir_fd = _open_staging_dir_fd(staging_dir, create_if_missing=False)
    o_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    tmp_name = f".{filename}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        try:
            dst_st = os.lstat(filename, dir_fd=dir_fd)
            require(not stat.S_ISLNK(dst_st.st_mode), f"Refusing symlink target in staging: {filename}", "STAGING_SYMLINK_REFUSED")
            require(stat.S_ISREG(dst_st.st_mode), f"Refusing non-regular staging target: {filename}", "NON_REGULAR_FILE")
            require(dst_st.st_uid == os.getuid(), f"Staging file owner mismatch: {filename}", "STAGING_UID_MISMATCH")
        except FileNotFoundError:
            pass
        fd = os.open(tmp_name, o_flags, 0o600, dir_fd=dir_fd)
        try:
            with os.fdopen(fd, "wb") as fp:
                np.save(fp, arr, allow_pickle=False)
                fp.flush()
                os.fsync(fp.fileno())
        except Exception:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def load_npy_nofollow(staging_dir: Path, filename: str, *, mmap_mode: str | None = None) -> np.ndarray:
    """Load a .npy array from a verified private 0700 staging dir via O_NOFOLLOW + st_uid + fstat(S_ISREG)."""
    require(
        bool(filename) and filename == Path(filename).name and ".." not in filename and "/" not in filename,
        f"Invalid staging filename: {filename!r}",
        "INVALID_STAGING_FILENAME",
    )
    require(mmap_mode in (None, "r"), f"Unsupported mmap_mode: {mmap_mode!r}", "BAD_MMAP_MODE")
    dir_fd = _open_staging_dir_fd(staging_dir, create_if_missing=False)
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    try:
        try:
            fd = os.open(filename, o_flags, dir_fd=dir_fd)
        except OSError as exc:
            raise VerificationError("STAGING_SYMLINK_REFUSED", f"Refused staging .npy open {filename}: {exc}") from exc
    finally:
        os.close(dir_fd)
    fd_owned = True
    try:
        st1 = os.fstat(fd)
        require(stat.S_ISREG(st1.st_mode), f"Non-regular staging file refused: {filename}", "NON_REGULAR_FILE")
        require(st1.st_uid == os.getuid(), f"Staging file owner mismatch: {filename}", "STAGING_UID_MISMATCH")
        require(
            (st1.st_mode & 0o077) == 0,
            f"Staging file permissions too permissive ({oct(stat.S_IMODE(st1.st_mode))}): {filename}",
            "STAGING_INSECURE_MODE",
        )
        if mmap_mode == "r":
            fd_owned = False
            with os.fdopen(fd, "rb") as fp:
                version = np.lib.format.read_magic(fp)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fp)
                elif version in ((2, 0), (3, 0)):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fp)
                else:
                    raise VerificationError("BAD_NPY_VERSION", f"Unsupported .npy version {version} in {filename}")
                require(not dtype.hasobject, f"Object dtype forbidden in staging {filename}", "NPY_OBJECT_FORBIDDEN")
                require(not fortran_order, f"Fortran-order mmap unsupported in staging {filename}", "NPY_FORTRAN_UNSUPPORTED")
                offset = int(fp.tell())
                n_elems = 1
                for dim_v in shape:
                    require(int(dim_v) >= 0, f"Negative shape dim in {filename}", "BAD_NPY_SHAPE")
                    n_elems *= int(dim_v)
                need_bytes = n_elems * int(dtype.itemsize)
                require(offset + need_bytes <= int(st1.st_size), f"Truncated .npy file {filename}", "TRUNCATED_NPY")
                st2 = os.fstat(fp.fileno())
                require(
                    stat.S_ISREG(st2.st_mode) and (st2.st_dev, st2.st_ino) == (st1.st_dev, st1.st_ino),
                    f"Staging file identity changed during open: {filename}",
                    "STAGING_RACE_DETECTED",
                )
                mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            return np.ndarray(shape=shape, dtype=dtype, buffer=mm, offset=offset)
        fd_owned = False
        with os.fdopen(fd, "rb") as fp:
            arr = np.load(fp, allow_pickle=False)
            st2 = os.fstat(fp.fileno())
            require(
                stat.S_ISREG(st2.st_mode) and (st2.st_dev, st2.st_ino) == (st1.st_dev, st1.st_ino),
                f"Staging file identity changed during read: {filename}",
                "STAGING_RACE_DETECTED",
            )
            return arr
    except Exception:
        if fd_owned:
            os.close(fd)
        raise


def clean_private_staging_dir(staging_dir: Path) -> bool:
    """Safely remove a private 0700 staging dir without following symlinks (0 shutil.rmtree TOCTOU)."""
    _reject_unsafe_staging_path(staging_dir)
    if not os.path.lexists(str(staging_dir)):
        return True
    st_l = os.lstat(str(staging_dir))
    require(not stat.S_ISLNK(st_l.st_mode), f"Refusing to clean symlink staging path: {staging_dir}", "STAGING_SYMLINK_REFUSED")
    dir_fd = _open_staging_dir_fd(staging_dir, create_if_missing=False)
    try:
        for entry in os.listdir(dir_fd):
            est = os.lstat(entry, dir_fd=dir_fd)
            require(not stat.S_ISLNK(est.st_mode), f"Refusing symlink inside staging during clean: {entry}", "STAGING_SYMLINK_REFUSED")
            require(stat.S_ISREG(est.st_mode), f"Unexpected non-regular entry in staging: {entry}", "NON_REGULAR_FILE")
            require(est.st_uid == os.getuid(), f"Staging entry owner mismatch: {entry}", "STAGING_UID_MISMATCH")
            os.unlink(entry, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    parent_fd = _open_dir_chain_nofollow(staging_dir.parent)
    try:
        os.rmdir(staging_dir.name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    return not os.path.lexists(str(staging_dir))


def check_staging_clean(staging_dir: Path | None) -> bool:
    """Verify neither the legacy predictable /tmp path, any supplied staging dir, nor uid-owned staging dirs remain."""
    if os.path.lexists(str(LEGACY_PREDICTABLE_STAGING_DIR)):
        return False
    if staging_dir is not None and os.path.lexists(str(staging_dir)):
        return False
    tmp_root = Path(tempfile.gettempdir())
    my_uid = os.getuid()
    try:
        with os.scandir(str(tmp_root)) as it:
            for entry in it:
                if entry.name.startswith(STAGING_DIR_PREFIX):
                    try:
                        st = entry.stat(follow_symlinks=False)
                        if st.st_uid == my_uid:
                            return False
                    except OSError:
                        continue
    except OSError:
        return False
    return True


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_bytes_nofollow(path))


def _parse_float_finite(raw: str) -> float:
    require(len(raw) <= 64, f"Overlong float token: {raw!r}", "FLOAT_TOKEN_TOO_LONG")
    val = float(raw)
    require(math.isfinite(val), f"Non-finite float literal: {raw!r}", "NONFINITE_JSON_FLOAT")
    # Reject silent underflow to 0.0 for nonzero mantissa strings like 1e-999.
    if val == 0.0:
        mantissa = raw.lower().split("e", 1)[0].lstrip("+-")
        if any(ch in "123456789" for ch in mantissa):
            raise VerificationError("FLOAT_UNDERFLOW", f"Float underflowed to zero: {raw!r}")
        require(math.copysign(1.0, val) > 0.0, f"Negative zero float forbidden: {raw!r}", "NEG_ZERO_FLOAT")
    return val


def _parse_int_bounded(raw: str) -> int:
    require(len(raw) <= 32, f"Overlong int literal: {raw!r}", "INT_TOKEN_TOO_LONG")
    return int(raw)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("JSON_DUPLICATE_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nan_constant(tok: str) -> Any:
    raise VerificationError("JSON_NONFINITE_CONST", f"Forbidden JSON constant: {tok!r}")


def loads_strict_json(text: str) -> Any:
    require("\r" not in text, "CRLF forbidden in strict JSON", "CRLF_FORBIDDEN")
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


def _check_json_finite(obj: Any) -> None:
    if obj is None or type(obj) is bool or type(obj) is str:
        return
    if type(obj) is int:
        return
    if type(obj) is float:
        require(math.isfinite(obj), f"Non-finite float in JSON payload: {obj!r}", "NONFINITE_JSON_FLOAT")
        require(not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), "Negative zero in JSON payload", "NEG_ZERO_FLOAT")
        return
    if type(obj) is list:
        for item in obj:
            _check_json_finite(item)
        return
    if type(obj) is dict:
        for k, v in obj.items():
            require(type(k) is str, f"Non-string JSON key: {type(k)}", "NON_STRING_KEY")
            _check_json_finite(v)
        return
    raise VerificationError("UNSUPPORTED_JSON_TYPE", f"Unsupported type in JSON: {type(obj).__name__}")


def dumps_canonical_json(obj: Any) -> str:
    _check_json_finite(obj)
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def canonical_json_bytes(obj: Any) -> bytes:
    _check_json_finite(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _strict_json_eq(a: Any, b: Any, path: str = "$") -> tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"Type mismatch at {path}: {type(a).__name__} != {type(b).__name__}"
    if a is None or type(a) is bool or type(a) is int or type(a) is str:
        if a != b:
            return False, f"Value mismatch at {path}: {a!r} != {b!r}"
        return True, ""
    if type(a) is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False, f"Non-finite float at {path}: {a!r} vs {b!r}"
        if a != b or math.copysign(1.0, a) != math.copysign(1.0, b):
            return False, f"Float mismatch at {path}: {a!r} != {b!r}"
        return True, ""
    if type(a) is list:
        if len(a) != len(b):
            return False, f"List len mismatch at {path}: {len(a)} != {len(b)}"
        for i, (xa, xb) in enumerate(zip(a, b)):
            ok, msg = _strict_json_eq(xa, xb, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, ""
    if type(a) is dict:
        if set(a.keys()) != set(b.keys()):
            return False, f"Key mismatch at {path}: extra={sorted(set(a)-set(b))} missing={sorted(set(b)-set(a))}"
        for k in sorted(a.keys()):
            ok, msg = _strict_json_eq(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    return False, f"Unsupported type at {path}: {type(a).__name__}"


def _ast_audit_python_source(src: str, filename: str) -> list[str]:
    """Full AST audit: zero bare asserts, zero duplicate defs in blocks, zero unseeded RNG."""
    findings: list[str] = []
    tree = ast.parse(src, filename=filename)

    def _check_stmt_block(stmts: list[ast.stmt], scope_label: str) -> None:
        seen_defs: dict[str, int] = {}
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if st.name in seen_defs:
                    findings.append(f"AST_DUP_DEF:{filename}:{scope_label}:{st.name}:L{st.lineno}")
                seen_defs[st.name] = st.lineno
            for sub_field in ("body", "orelse", "finalbody"):
                sub = getattr(st, sub_field, None)
                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                    _check_stmt_block(sub, f"{scope_label}.{type(st).__name__}.{sub_field}")
            if isinstance(st, ast.Try):
                for h in st.handlers:
                    _check_stmt_block(h.body, f"{scope_label}.ExceptHandler")

    _check_stmt_block(tree.body, "module")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            findings.append(f"BARE_ASSERT:{filename}:L{node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            val = node.func.value
            if isinstance(val, ast.Name) and val.id == "random" and attr in UNSEEDED_RANDOM_FUNCS:
                findings.append(f"UNSEEDED_RANDOM:{filename}:L{node.lineno}")
            if isinstance(val, ast.Attribute) and val.attr == "random" and attr in UNSEEDED_NP_FUNCS:
                findings.append(f"UNSEEDED_NP_RANDOM:{filename}:L{node.lineno}")
            if isinstance(val, ast.Attribute) and val.attr == "random" and attr == "default_rng":
                has_seed_arg = len(node.args) > 0 and not (
                    isinstance(node.args[0], ast.Constant) and node.args[0].value is None
                )
                has_seed_kw = any(
                    kw.arg == "seed" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                    for kw in node.keywords
                )
                if not (has_seed_arg or has_seed_kw):
                    findings.append(f"UNSEEDED_NP_DEFAULT_RNG:{filename}:L{node.lineno}")
            if isinstance(val, ast.Name) and val.id == "torch" and attr in UNSEEDED_TORCH_FUNCS:
                has_gen = any(kw.arg == "generator" for kw in node.keywords)
                if not has_gen:
                    findings.append(f"UNSEEDED_TORCH_RANDOM:{filename}:L{node.lineno}")
    return findings


def audit_arm_workspace_hygiene(arm_dir: Path) -> dict[str, Any]:
    """Recursive followlinks=False hygiene scan across arm_dir."""
    issues: list[str] = []
    files_scanned = 0
    for root, dirs, files in os.walk(str(arm_dir), followlinks=False):
        rpath = Path(root)
        for dname in list(dirs):
            dp = rpath / dname
            if dname == "__pycache__" or dname == ".lake":
                issues.append(f"FORBIDDEN_DIR:{dp.relative_to(arm_dir)}")
            if dp.is_symlink():
                issues.append(f"SYMLINK_DIR:{dp.relative_to(arm_dir)}")
        for fname in sorted(files):
            fp = rpath / fname
            rel = str(fp.relative_to(arm_dir))
            if fp.is_symlink():
                issues.append(f"SYMLINK_FILE:{rel}")
                continue
            files_scanned += 1
            low = fname.lower()
            ext = Path(low).suffix
            if ext == ".pyc" or ext in BANNED_WEIGHT_EXTS:
                issues.append(f"BANNED_EXT:{rel}")
                continue
            raw = read_regular_bytes_nofollow(fp)
            if raw.startswith(b"\x7fELF"):
                issues.append(f"ELF_BINARY:{rel}")
                continue
            if b"\r" in raw:
                issues.append(f"CRLF_BYTE:{rel}")
            if ext in (".py", ".md", ".json", ".txt"):
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    issues.append(f"NON_UTF8_TEXT:{rel}")
                    continue
                if HOST_PATH_NEEDLE in txt or MAC_PATH_NEEDLE in txt:
                    issues.append(f"HOME_PATH_LEAK:{rel}")
                if ext == ".py":
                    issues.extend(_ast_audit_python_source(txt, rel))
    return {
        "hygiene_ok": len(issues) == 0,
        "files_scanned": files_scanned,
        "issues": issues,
    }


def verify_all_anchors(arm_dir: Path) -> dict[str, Any]:
    """Verify locked local PROTOCOL.md and sibling Arm 3 Qwen receipts."""
    repo_dir = arm_dir.parent
    anchor_specs = [
        (arm_dir / PREREG_FILENAME, "PROTOCOL.md"),
        (repo_dir / "real-llm-tomography" / "metrics_qwen_base.json", "../real-llm-tomography/metrics_qwen_base.json"),
        (repo_dir / "real-llm-tomography" / "metrics_qwen_inst.json", "../real-llm-tomography/metrics_qwen_inst.json"),
    ]
    missing = [rel for p, rel in anchor_specs if not os.path.lexists(str(p))]
    require(
        len(missing) == 0,
        f"Missing required read-only anchor files (run --print-anchor-manifest): {missing}",
        "MISSING_ANCHORS",
    )
    prereg_path = arm_dir / PREREG_FILENAME
    prereg_sha = sha256_file(prereg_path)
    require(
        prereg_sha == PREREG_EXPECTED_SHA256,
        f"PROTOCOL.md SHA mismatch: got={prereg_sha} expected={PREREG_EXPECTED_SHA256}",
        "PREREG_SHA_MISMATCH",
    )
    arm3_base_sha = sha256_file(repo_dir / "real-llm-tomography" / "metrics_qwen_base.json")
    require(
        arm3_base_sha == ARM3_QWEN_BASE_SHA256,
        f"Arm3 metrics_qwen_base.json SHA mismatch: {arm3_base_sha}",
        "ARM3_BASE_SHA_MISMATCH",
    )
    arm3_inst_sha = sha256_file(repo_dir / "real-llm-tomography" / "metrics_qwen_inst.json")
    require(
        arm3_inst_sha == ARM3_QWEN_INST_SHA256,
        f"Arm3 metrics_qwen_inst.json SHA mismatch: {arm3_inst_sha}",
        "ARM3_INST_SHA_MISMATCH",
    )
    return {
        "prereg_arm3b_sha256": prereg_sha,
        "arm3_qwen_base_sha256": arm3_base_sha,
        "arm3_qwen_inst_sha256": arm3_inst_sha,
        "all_anchors_verified": True,
    }


def read_peak_cpu_rss_gib() -> float:
    """Read Linux process high-water mark RSS (VmHWM) from /proc/self/status in GiB."""
    try:
        txt = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in txt.splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return kb / float(1024 * 1024)
    except OSError:
        pass
    return -1.0


def query_nvidia_smi_used_mib() -> float:
    """Query GPU memory.used MiB via nvidia-smi in CUDA-free parent."""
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
        first = res.stdout.strip().splitlines()[0].strip()
        return float(first)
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


class NvmlEnergyMonitor:
    """Thread-safe ctypes NVML power/thermal/throttle/VRAM monitor with fail-closed teardown."""

    def __init__(self, device_index: int = 0, poll_hz: float = 20.0) -> None:
        self.device_index = int(device_index)
        self.poll_hz = float(poll_hz)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self._initialized = False
        self._fn_thr: Any = None
        self._fn_mem_v2: Any = None
        self._sample_times: list[float] = []
        self._power_samples_w: list[float] = []
        self._temp_samples_c: list[float] = []
        self._vram_used_mib: list[float] = []
        self._poll_ok_cnt = 0
        self._poll_fail_cnt = 0
        self._thr_ok_cnt = 0
        self._thr_fail_cnt = 0
        self._thr_or_mask = 0
        self._thr_nonzero_samples = 0
        self._t0 = 0.0
        self._t1 = 0.0
        self._error: str | None = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
            fn_thr = getattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
            if fn_thr is not None:
                fn_thr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
                fn_thr.restype = ctypes.c_int
            self._fn_thr = fn_thr
            fn_mem = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
            if fn_mem is not None:
                fn_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
                fn_mem.restype = ctypes.c_int
            self._fn_mem_v2 = fn_mem
            if self._fn_thr is None:
                self._error = "missing nvmlDeviceGetCurrentClocksThrottleReasons"
                return
            rc = int(lib.nvmlInit_v2())
            if rc != 0:
                self._error = f"nvmlInit_v2 rc={rc}"
                return
            self._lib = lib
            self._initialized = True
            rc_h = int(lib.nvmlDeviceGetHandleByIndex_v2(self.device_index, ctypes.byref(self._handle)))
            if rc_h != 0:
                self._error = f"nvmlDeviceGetHandleByIndex_v2 rc={rc_h}"
                try:
                    lib.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._poll_loop, name="nvml_monitor", daemon=True)
            self._thread.start()
        except Exception as exc:
            self._error = str(exc)
            if self._initialized and self._lib is not None:
                try:
                    self._lib.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False

    def _poll_loop(self) -> None:
        period = 1.0 / max(self.poll_hz, 1.0)
        p_mw = ctypes.c_uint(0)
        t_c = ctypes.c_uint(0)
        thr_mask = ctypes.c_ulonglong(0)
        mem_v2 = _NvmlMemoryV2()
        mem_v2_ver = (2 << 24) | ctypes.sizeof(_NvmlMemoryV2)
        while not self._stop.is_set():
            with self._lock:
                if not self._initialized or self._lib is None:
                    break
                now_t = time.perf_counter()
                rc_p = int(self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(p_mw)))
                rc_t = int(self._lib.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(t_c)))
                if rc_p == 0 and rc_t == 0:
                    self._sample_times.append(now_t)
                    self._power_samples_w.append(float(p_mw.value) / 1000.0)
                    self._temp_samples_c.append(float(t_c.value))
                    self._poll_ok_cnt += 1
                else:
                    self._poll_fail_cnt += 1
                if self._fn_thr is not None:
                    thr_mask.value = 0
                    rc_thr = int(self._fn_thr(self._handle, ctypes.byref(thr_mask)))
                    if rc_thr == 0:
                        self._thr_ok_cnt += 1
                        val = int(thr_mask.value)
                        self._thr_or_mask |= val
                        if (val & ~0x1) != 0:
                            self._thr_nonzero_samples += 1
                    else:
                        self._thr_fail_cnt += 1
                else:
                    self._thr_fail_cnt += 1
                if self._fn_mem_v2 is not None:
                    mem_v2.version = mem_v2_ver
                    rc_m = int(self._fn_mem_v2(self._handle, ctypes.byref(mem_v2)))
                    if rc_m == 0:
                        self._vram_used_mib.append(float(mem_v2.used) / float(1024 * 1024))
            self._stop.wait(period)

    def stop(
        self,
        tokens_processed: int,
        *,
        token_denom_convention: str = TOKEN_DENOM_CONVENTION,
        unique_prompt_tokens: int | None = None,
    ) -> dict[str, Any]:
        self._t1 = time.perf_counter()
        duration_s = max(self._t1 - self._t0, 1e-6)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        thread_stopped = self._thread is None or (not self._thread.is_alive())
        with self._lock:
            samples_ts = list(self._sample_times)
            samples_p = list(self._power_samples_w)
            samples_t = list(self._temp_samples_c)
            samples_vram = list(self._vram_used_mib)
            poll_ok = int(self._poll_ok_cnt)
            poll_fail = int(self._poll_fail_cnt)
            thr_ok = int(self._thr_ok_cnt)
            thr_fail = int(self._thr_fail_cnt)
            thr_mask_or = int(self._thr_or_mask)
            thr_active = int(self._thr_nonzero_samples)
            if self._initialized and self._lib is not None and thread_stopped:
                try:
                    self._lib.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False

        toks = max(int(tokens_processed), 1)
        unknown_thr_bits = (thr_mask_or & ~KNOWN_NVML_THROTTLE_MASK) != 0
        doc_thr_bits = thr_mask_or & DOCUMENTED_NVML_THROTTLE_MASK
        undoc_laptop_bits = thr_mask_or & OBSERVED_UNDOCUMENTED_LAPTOP_NVML_MASK
        undoc_flagged = (thr_mask_or & ~DOCUMENTED_NVML_THROTTLE_MASK) != 0
        complete = (
            self._error is None
            and thread_stopped
            and poll_ok >= 10
            and poll_fail == 0
            and thr_ok >= 10
            and thr_fail == 0
            and (not unknown_thr_bits)
            and len(samples_p) >= 10
            and len(samples_t) >= 10
            and len(samples_ts) == len(samples_p)
        )
        peak_vram_nvml_mib = float(np.max(samples_vram)) if samples_vram else 0.0
        extra_tok_fields: dict[str, Any] = {}
        if unique_prompt_tokens is not None:
            extra_tok_fields["unique_prompt_tokens"] = int(unique_prompt_tokens)
        if not complete:
            return {
                "telemetry_complete": False,
                "error": self._error or (
                    f"samples={len(samples_p)} poll_fail={poll_fail} thr_ok={thr_ok} "
                    f"thr_fail={thr_fail} unknown_thr={unknown_thr_bits} stopped={thread_stopped}"
                ),
                "duration_s": _norm_f(duration_s, 4),
                "tokens_processed": int(tokens_processed),
                "token_denom_convention": token_denom_convention,
                **extra_tok_fields,
                "nvml_samples": len(samples_p),
                "nvml_hz": _norm_f(len(samples_p) / duration_s, 3),
                "nvml_avg_power_w": 0.0,
                "nvml_peak_power_w": 0.0,
                "nvml_temp_mean_c": 0.0,
                "nvml_temp_peak_c": 0.0,
                "nvml_peak_vram_mib": _norm_f(peak_vram_nvml_mib, 2),
                "nvml_poll_ok_cnt": poll_ok,
                "nvml_poll_fail_cnt": poll_fail,
                "nvml_throttle_ok_cnt": thr_ok,
                "nvml_throttle_fail_cnt": thr_fail,
                "nvml_throttle_reasons_mask_hex": hex(thr_mask_or),
                "nvml_throttle_documented_bits_hex": hex(doc_thr_bits),
                "nvml_throttle_undocumented_laptop_bits_hex": hex(undoc_laptop_bits),
                "nvml_throttle_undocumented_bit_flagged": undoc_flagged,
                "nvml_throttle_nonidle_samples": thr_active,
                "energy_integration_method": "trapezoidal_timestamped",
                "energy_wh_run": 0.0,
                "energy_j_per_tok": 0.0,
                "energy_tok_per_j": 0.0,
                "energy_control_tag": ENERGY_CONTROL_TAG,
                "energy_disclaimer": ENERGY_DISCLAIMER,
            }
        ts_arr = np.asarray(samples_ts, dtype=np.float64)
        p_arr = np.asarray(samples_p, dtype=np.float64)
        energy_j = float(np.sum(0.5 * (p_arr[1:] + p_arr[:-1]) * np.maximum(ts_arr[1:] - ts_arr[:-1], 0.0)))
        lead_dt = max(float(ts_arr[0] - self._t0), 0.0)
        tail_dt = max(float(self._t1 - ts_arr[-1]), 0.0)
        energy_j += lead_dt * float(p_arr[0]) + tail_dt * float(p_arr[-1])
        avg_w = energy_j / duration_s
        peak_w = float(np.max(p_arr))
        mean_t = float(np.mean(samples_t))
        peak_t = float(np.max(samples_t))
        energy_wh = energy_j / 3600.0
        j_per_tok = energy_j / float(toks)
        tok_per_j = float(toks) / max(energy_j, 1e-9)
        return {
            "telemetry_complete": True,
            "error": None,
            "duration_s": _norm_f(duration_s, 4),
            "tokens_processed": int(tokens_processed),
            "token_denom_convention": token_denom_convention,
            **extra_tok_fields,
            "nvml_samples": len(samples_p),
            "nvml_hz": _norm_f(len(samples_p) / duration_s, 3),
            "nvml_avg_power_w": _norm_f(avg_w, 4),
            "nvml_peak_power_w": _norm_f(peak_w, 4),
            "nvml_temp_mean_c": _norm_f(mean_t, 3),
            "nvml_temp_peak_c": _norm_f(peak_t, 3),
            "nvml_peak_vram_mib": _norm_f(peak_vram_nvml_mib, 2),
            "nvml_poll_ok_cnt": poll_ok,
            "nvml_poll_fail_cnt": poll_fail,
            "nvml_throttle_ok_cnt": thr_ok,
            "nvml_throttle_fail_cnt": thr_fail,
            "nvml_throttle_reasons_mask_hex": hex(thr_mask_or),
            "nvml_throttle_documented_bits_hex": hex(doc_thr_bits),
            "nvml_throttle_undocumented_laptop_bits_hex": hex(undoc_laptop_bits),
            "nvml_throttle_undocumented_bit_flagged": undoc_flagged,
            "nvml_throttle_nonidle_samples": thr_active,
            "energy_integration_method": "trapezoidal_timestamped",
            "energy_wh_run": _norm_f(energy_wh, 6),
            "energy_j_per_tok": _norm_f(j_per_tok, 6),
            "energy_tok_per_j": _norm_f(tok_per_j, 4),
            "energy_control_tag": ENERGY_CONTROL_TAG,
            "energy_disclaimer": ENERGY_DISCLAIMER,
        }


def init_cuda_safe(device_index: int = 0) -> torch.device:
    require(torch.cuda.is_available(), "CUDA device required for GPU worker", "NO_CUDA")
    dev = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(dev)
    _probe = torch.empty((1,), device=dev)
    del _probe
    torch.cuda.reset_peak_memory_stats(dev)
    return dev


def _resolve_hf_snapshot(repo_dir_name: str) -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / repo_dir_name / "snapshots"
    require(hub_dir.is_dir(), f"Missing HF snapshot dir: {repo_dir_name}", "MISSING_HF_SNAPSHOT")
    snaps = sorted(p for p in hub_dir.iterdir() if p.is_dir())
    require(len(snaps) > 0, f"No snapshot revision in {repo_dir_name}", "EMPTY_HF_SNAPSHOT")
    return snaps[-1]


def _resolve_hf_blob(snap_dir: Path, filename: str) -> Path:
    """Resolve HF snapshot file strictly inside snap_dir, repo blobs/, or shared hub/blobs/<2hex>/."""
    cand = snap_dir / filename
    resolved = cand.resolve(strict=True)
    repo_root = snap_dir.parent.parent.resolve(strict=True)
    blobs_dir = repo_root / "blobs"
    hub_blobs = (Path.home() / ".cache" / "huggingface" / "hub" / "blobs").resolve()
    hf_blobs = (Path.home() / ".cache" / "huggingface" / "blobs").resolve()
    in_snap = resolved.parent == snap_dir.resolve(strict=True)
    in_blobs = (blobs_dir in resolved.parents) or (hub_blobs in resolved.parents) or (hf_blobs in resolved.parents)
    require(in_snap or in_blobs, f"HF target escapes HF cache blobs: {filename}", "HF_BLOB_ESCAPE")
    return resolved


# =============================================================================
# 2. Direct-to-GPU Low-CPU-RAM Qwen2.5 Loader (< 2.5 GiB VmHWM, 0 accelerate)
# =============================================================================

def _set_submodule_param(root: nn.Module, qualname: str, tensor: torch.Tensor) -> None:
    parts = qualname.split(".")
    mod: nn.Module = root
    for seg in parts[:-1]:
        mod = getattr(mod, seg)
    leaf = parts[-1]
    existing = mod._parameters.get(leaf, None)
    require(existing is not None, f"Unexpected parameter name: {qualname}", "UNEXPECTED_PARAM")
    require(
        tuple(existing.shape) == tuple(tensor.shape),
        f"Shape mismatch for {qualname}: expected {tuple(existing.shape)} got {tuple(tensor.shape)}",
        "PARAM_SHAPE_MISMATCH",
    )
    mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)


_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
}


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exact nbytes at offset using os.pread (zero mmap, zero file-backed VmHWM spike)."""
    chunks: list[bytes] = []
    remaining = int(nbytes)
    cur_off = int(offset)
    while remaining > 0:
        blk = os.pread(fd, remaining, cur_off)
        require(len(blk) > 0, f"Unexpected EOF in safetensors at offset {cur_off}", "SAFETENSORS_EOF")
        chunks.append(blk)
        remaining -= len(blk)
        cur_off += len(blk)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def load_qwen2_direct_to_device(snap_dir: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Materialize Qwen2ForCausalLM on meta and stream safetensors via 32 MiB os.pread chunks straight to GPU (0 mmap)."""
    import struct
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    sf_path = _resolve_hf_blob(snap_dir, "model.safetensors") if (snap_dir / "model.safetensors").is_symlink() else (snap_dir / "model.safetensors")
    require(sf_path.is_file(), f"Missing model.safetensors in {snap_dir.name}", "MISSING_SAFETENSORS")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)

    # Re-materialize rotary buffers in float32 on target device.
    rot_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rot_cls(config=cfg).to(device=device)
    require(
        model.model.rotary_emb.inv_freq.dtype == torch.float32 and model.model.rotary_emb.inv_freq.device == device,
        "Rotary inv_freq must be float32 on target device",
        "BAD_ROTARY_BUFFER",
    )

    loaded_keys: set[str] = set()
    chunk_cap = 32 * 1024 * 1024  # 32 MiB max CPU staging buffer -> VmHWM < 2.0 GiB!
    o_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        o_flags |= os.O_CLOEXEC
    fd = os.open(str(sf_path), o_flags)
    try:
        st_info = os.fstat(fd)
        require(stat.S_ISREG(st_info.st_mode), "model.safetensors must be a regular file", "NON_REGULAR_SAFETENSORS")
        file_size = int(st_info.st_size)
        require(file_size >= 16, "Truncated safetensors file", "TRUNCATED_SAFETENSORS")
        hdr_len = int(struct.unpack("<Q", _pread_exact(fd, 8, 0))[0])
        require(0 < hdr_len <= 64 * 1024 * 1024 and 8 + hdr_len <= file_size, f"Bad safetensors header len: {hdr_len}", "BAD_SAFETENSORS_HDR")
        header = loads_strict_json(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
        data_base = 8 + hdr_len

        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dt_name = str(meta["dtype"])
            require(dt_name in _SAFETENSORS_DTYPE_MAP, f"Unsupported safetensors dtype {dt_name}", "BAD_TENSOR_DTYPE")
            src_dtype, elem_sz = _SAFETENSORS_DTYPE_MAP[dt_name]
            shape = tuple(int(x) for x in meta["shape"])
            off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            n_elems = 1
            for dim_v in shape:
                require(dim_v >= 0, f"Negative dim in {key}", "BAD_TENSOR_SHAPE")
                n_elems *= dim_v
            expected_bytes = n_elems * elem_sz
            require(
                0 <= off_start <= off_end and (off_end - off_start) == expected_bytes and data_base + off_end <= file_size,
                f"Invalid safetensors offsets for {key}: [{off_start}, {off_end}] vs {expected_bytes}",
                "BAD_TENSOR_OFFSETS",
            )
            dst_t = torch.empty(shape, dtype=src_dtype, device=device)
            dst_u8 = dst_t.view(torch.uint8).reshape(-1)
            copied = 0
            while copied < expected_bytes:
                step = min(chunk_cap, expected_bytes - copied)
                raw_chunk = _pread_exact(fd, step, data_base + off_start + copied)
                cpu_u8 = torch.frombuffer(bytearray(raw_chunk), dtype=torch.uint8)
                dst_u8[copied : copied + step].copy_(cpu_u8, non_blocking=False)
                del cpu_u8, raw_chunk
                copied += step
            if dst_t.dtype != dtype:
                dst_t = dst_t.to(dtype=dtype)
            _set_submodule_param(model, key, dst_t)
            loaded_keys.add(key)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)

    # Tie lm_head.weight to embed_tokens.weight when configured.
    if bool(getattr(cfg, "tie_word_embeddings", True)) and "lm_head.weight" not in loaded_keys:
        model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
        require(
            model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
            "lm_head.weight failed to tie to embed_tokens.weight",
            "TIE_WEIGHTS_FAILED",
        )

    # Assert exact embed/lm_head shapes and zero remaining meta tensors.
    vocab_size = int(cfg.vocab_size)
    hidden_size = int(cfg.hidden_size)
    require(
        tuple(model.model.embed_tokens.weight.shape) == (vocab_size, hidden_size),
        f"embed_tokens shape mismatch: {tuple(model.model.embed_tokens.weight.shape)}",
        "BAD_EMBED_SHAPE",
    )
    require(
        tuple(model.lm_head.weight.shape) == (vocab_size, hidden_size),
        f"lm_head shape mismatch: {tuple(model.lm_head.weight.shape)}",
        "BAD_LMHEAD_SHAPE",
    )
    for pname, p in model.named_parameters(remove_duplicate=False):
        require(p.device == device and not p.is_meta, f"Param not materialized on {device}: {pname}", "META_PARAM_LEFT")
        require(not p.requires_grad, f"Param requires_grad unexpectedly True: {pname}", "PARAM_GRAD_ON")
    for bname, b in model.named_buffers():
        require(b.device == device and not b.is_meta, f"Buffer not materialized on {device}: {bname}", "META_BUFFER_LEFT")

    model.eval()
    return model


# =============================================================================
# 3. Deterministic Entity-Disjoint Corpus Builder (Train=1600, Val=160, Test=128)
# =============================================================================

@dataclass(frozen=True)
class PromptItem:
    split: str          # "train", "val", "test", "test_ioi_swap_src"
    category: str       # "factual", "ioi", "general"
    relation: str       # relation name or sub-domain
    item_id: int
    text: str
    entity: str
    target_str: str     # "" for general prompts without single-token target
    foil_str: str       # "" if none


@dataclass(frozen=True)
class SwapPairSpec:
    kind: str           # "factual" or "ioi"
    relation: str
    pair_id: int
    src_global_idx: int
    tgt_global_idx: int
    src_target_str: str
    tgt_target_str: str


def _indefinite_article(word: str) -> str:
    return "An" if word[0].lower() in "aeiou" else "A"


def build_disjoint_corpus(*, strict_v2_disjoint: bool = False) -> tuple[list[PromptItem], list[SwapPairSpec], dict[str, Any]]:
    """Build strictly entity-disjoint Train(1600) / Val(160) / Test(128) + 64 Protocol-B swap pairs.

    Default strict_v2_disjoint=False reproduces the exact v1 corpus used to generate the saved
    Stage-1 GPU receipts; strict_v2_disjoint=True additionally eliminates cross-split answer/subword
    overlaps and equalizes all 64/64 swap-pair token lengths for future reruns.
    """
    # Globally disjoint country pools across ALL country relations so zero country leaks across splits!
    # 8 Test countries, 6 Val countries, 20 Train countries (each verified 1-token capital/lang/continent).
    country_table: dict[str, tuple[str, str, str]] = {
        # Test countries (8): paired into 4 pairs with distinct capitals, languages, continents where possible
        "France": ("Paris", "French", "Europe"),
        "Japan": ("Tokyo", "Japanese", "Asia"),
        "Italy": ("Rome", "Italian", "Europe"),
        "China": ("Beijing", "Chinese", "Asia"),
        "Spain": ("Madrid", "Spanish", "Europe"),
        "Egypt": ("Cairo", "Arabic", "Africa"),
        "Germany": ("Berlin", "German", "Europe"),
        "India": ("Delhi", "Hindi", "Asia"),
        # Val countries (6):
        "England": ("London", "English", "Europe"),
        "Russia": ("Moscow", "Russian", "Europe"),
        "Sweden": ("Stockholm", "Swedish", "Europe"),
        "Thailand": ("Bangkok", "Thai", "Asia"),
        "Greece": ("Athens", "Greek", "Europe"),
        "Iran": ("Tehran", "Persian", "Asia"),
        # Train countries (20):
        "Norway": ("Oslo", "Norwegian", "Europe"),
        "Turkey": ("Ankara", "Turkish", "Asia"),
        "Canada": ("Ottawa", "English", "North"),
        "Poland": ("Warsaw", "Polish", "Europe"),
        "Austria": ("Vienna", "German", "Europe"),
        "Hungary": ("Budapest", "Hungarian", "Europe"),
        "Ireland": ("Dublin", "English", "Europe"),
        "Portugal": ("Lisbon", "Portuguese", "Europe"),
        "Belgium": ("Brussels", "French", "Europe"),
        "Denmark": ("Copenhagen", "Danish", "Europe"),
        "Finland": ("Helsinki", "Finnish", "Europe"),
        "Peru": ("Lima", "Spanish", "South"),
        "Chile": ("Santiago", "Spanish", "South"),
        "Kenya": ("Nairobi", "English", "Africa"),
        "Iraq": ("Baghdad", "Arabic", "Asia"),
        "Israel": ("Jerusalem", "Hebrew", "Asia"),
        "Cuba": ("Havana", "Spanish", "North"),
        "Taiwan": ("Taipei", "Chinese", "Asia"),
        "Indonesia": ("Jakarta", "Indonesian", "Asia"),
        "Netherlands": ("Amsterdam", "Dutch", "Europe"),
    }
    test_countries = ["France", "Japan", "Italy", "China", "Spain", "Egypt", "Germany", "India"]
    val_countries = ["England", "Russia", "Sweden", "Thailand", "Greece", "Iran"]
    train_countries = [
        "Norway", "Turkey", "Canada", "Poland", "Austria", "Hungary", "Ireland", "Portugal",
        "Belgium", "Denmark", "Finland", "Peru", "Chile", "Kenya", "Iraq", "Israel",
        "Cuba", "Taiwan", "Indonesia", "Netherlands",
    ]

    # City -> Country (strictly disjoint cities across splits; answers verified 1-token).
    city_test = [
        ("Lyon", "France"), ("Osaka", "Japan"), ("Milan", "Italy"), ("Shanghai", "China"),
        ("Barcelona", "Spain"), ("Munich", "Germany"), ("Mumbai", "India"), ("Manchester", "England"),
    ]
    if strict_v2_disjoint:
        city_val = [
            ("Toronto", "Canada"), ("Sydney", "Australia"), ("Busan", "Korea"),
            ("Geneva", "Switzerland"), ("Porto", "Portugal"), ("Gothenburg", "Sweden"),
        ]
        city_train = [
            ("Montreal", "Canada"), ("Vancouver", "Canada"), ("Calgary", "Canada"), ("Halifax", "Canada"),
            ("Melbourne", "Australia"), ("Brisbane", "Australia"), ("Perth", "Australia"), ("Incheon", "Korea"),
            ("Basel", "Switzerland"), ("Lausanne", "Switzerland"), ("Bern", "Switzerland"), ("Braga", "Portugal"),
            ("Coimbra", "Portugal"), ("Bergen", "Norway"), ("Krakow", "Poland"), ("Gdansk", "Poland"),
            ("Graz", "Austria"), ("Antwerp", "Belgium"), ("Ghent", "Belgium"), ("Cork", "Ireland"),
        ]
    else:
        city_val = [
            ("Venice", "Italy"), ("Kyoto", "Japan"), ("Seville", "Spain"),
            ("Hamburg", "Germany"), ("Toronto", "Canada"), ("Sydney", "Australia"),
        ]
        city_train = [
            ("Marseille", "France"), ("Naples", "Italy"), ("Liverpool", "England"), ("Montreal", "Canada"),
            ("Vancouver", "Canada"), ("Melbourne", "Australia"), ("Seoul", "Korea"), ("Zurich", "Switzerland"),
            ("Geneva", "Switzerland"), ("Porto", "Portugal"), ("Florence", "Italy"), ("Turin", "Italy"),
            ("Bologna", "Italy"), ("Valencia", "Spain"), ("Bilbao", "Spain"), ("Cologne", "Germany"),
            ("Frankfurt", "Germany"), ("Stuttgart", "Germany"), ("Bordeaux", "France"), ("Toulouse", "France"),
        ]

    # Chemical elements -> symbol (strictly disjoint elements across splits; verified 1-token).
    if strict_v2_disjoint:
        elem_test = [
            ("Hydrogen", "H"), ("Nitrogen", "N"), ("Oxygen", "O"), ("Carbon", "C"),
            ("Gold", "Au"), ("Silver", "Ag"), ("Iron", "Fe"), ("Sodium", "Na"),
        ]
    else:
        elem_test = [
            ("Hydrogen", "H"), ("Oxygen", "O"), ("Carbon", "C"), ("Nitrogen", "N"),
            ("Gold", "Au"), ("Silver", "Ag"), ("Iron", "Fe"), ("Sodium", "Na"),
        ]
    elem_val = [
        ("Helium", "He"), ("Neon", "Ne"), ("Copper", "Cu"),
        ("Potassium", "K"), ("Calcium", "Ca"), ("Lead", "Pb"),
    ]
    elem_train = [
        ("Lithium", "Li"), ("Fluorine", "F"), ("Magnesium", "Mg"), ("Aluminum", "Al"),
        ("Silicon", "Si"), ("Phosphorus", "P"), ("Sulfur", "S"), ("Chlorine", "Cl"),
        ("Argon", "Ar"), ("Titanium", "Ti"), ("Chromium", "Cr"), ("Cobalt", "Co"),
        ("Nickel", "Ni"), ("Tin", "Sn"), ("Iodine", "I"), ("Platinum", "Pt"),
        ("Uranium", "U"), ("Boron", "B"), ("Bromine", "Br"), ("Barium", "Ba"),
    ]

    # Antonyms (strictly disjoint words across splits; verified 1-token).
    ant_test = [
        ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("tall", "short"),
        ("light", "dark"), ("rich", "poor"), ("strong", "weak"), ("hard", "soft"),
    ]
    ant_val = [
        ("young", "old"), ("happy", "sad"), ("good", "bad"),
        ("up", "down"), ("left", "right"), ("clean", "dirty"),
    ]
    # Exact subject-entity disjointness for antonyms (none of ant_train[i][0] in test/val subjects).
    if strict_v2_disjoint:
        ant_train = [
            ("loud", "quiet"), ("wet", "dry"), ("full", "empty"), ("high", "low"),
            ("early", "late"), ("wide", "narrow"), ("deep", "shallow"), ("thick", "thin"),
            ("sharp", "dull"), ("bright", "dim"), ("dense", "sparse"), ("sweet", "sour"),
            ("brave", "shy"), ("calm", "wild"), ("safe", "risky"), ("fresh", "stale"),
            ("rough", "smooth"), ("tight", "loose"), ("cheap", "costly"), ("true", "false"),
        ]
    else:
        ant_train = [
            ("loud", "quiet"), ("wet", "dry"), ("full", "empty"), ("high", "low"),
            ("early", "late"), ("wide", "narrow"), ("deep", "shallow"), ("thick", "thin"),
            ("sharp", "dull"), ("bright", "dim"), ("heavy", "light"), ("sweet", "sour"),
            ("brave", "shy"), ("calm", "wild"), ("safe", "risky"), ("fresh", "stale"),
            ("rough", "smooth"), ("tight", "loose"), ("cheap", "costly"), ("true", "false"),
        ]

    # Category hypernym (strictly disjoint items; adjacent pairs in Test have DIFFERENT answers!).
    cat_test = [
        ("apple", "fruit"), ("carrot", "vegetable"), ("rose", "flower"), ("oak", "tree"),
        ("eagle", "bird"), ("salmon", "fish"), ("hammer", "tool"), ("violin", "instrument"),
    ]
    cat_val = [
        ("banana", "fruit"), ("potato", "vegetable"), ("tulip", "flower"),
        ("pine", "tree"), ("owl", "bird"), ("shark", "fish"),
    ]
    cat_train = [
        ("orange", "fruit"), ("grape", "fruit"), ("peach", "fruit"), ("mango", "fruit"),
        ("cherry", "fruit"), ("lemon", "fruit"), ("onion", "vegetable"), ("spinach", "vegetable"),
        ("broccoli", "vegetable"), ("cabbage", "vegetable"), ("daisy", "flower"), ("lily", "flower"),
        ("orchid", "flower"), ("maple", "tree"), ("birch", "tree"), ("willow", "tree"),
        ("sparrow", "bird"), ("trout", "fish"), ("wrench", "tool"), ("piano", "instrument"),
    ]

    # Historical figure -> field (strictly disjoint figures; adjacent Test pairs have DIFFERENT answers!).
    if strict_v2_disjoint:
        fig_test = [
            ("Newton", "physics"), ("Darwin", "biology"), ("Kepler", "astronomy"), ("Euler", "mathematics"),
            ("Shakespeare", "literature"), ("Mozart", "music"), ("Picasso", "art"), ("Plato", "philosophy"),
        ]
        fig_train = [
            ("Feynman", "physics"), ("Galileo", "physics"), ("Maxwell", "physics"), ("Bohr", "physics"),
            ("Dirac", "physics"), ("Hawking", "physics"), ("Pasteur", "biology"), ("Fleming", "biology"),
            ("Mendeleev", "chemistry"), ("Boyle", "chemistry"), ("Euclid", "mathematics"), ("Riemann", "mathematics"),
            ("Hilbert", "mathematics"), ("Ramanujan", "mathematics"), ("Tolstoy", "literature"), ("Homer", "literature"),
            ("Dante", "literature"), ("Bach", "music"), ("Chopin", "music"), ("Monet", "art"),
        ]
    else:
        fig_test = [
            ("Newton", "physics"), ("Darwin", "biology"), ("Curie", "chemistry"), ("Euler", "mathematics"),
            ("Shakespeare", "literature"), ("Mozart", "music"), ("Picasso", "art"), ("Plato", "philosophy"),
        ]
        fig_train = [
            ("Feynman", "physics"), ("Galileo", "physics"), ("Maxwell", "physics"), ("Bohr", "physics"),
            ("Dirac", "physics"), ("Hawking", "physics"), ("Pasteur", "biology"), ("Fleming", "biology"),
            ("Mendeleev", "chemistry"), ("Pauling", "chemistry"), ("Euclid", "mathematics"), ("Riemann", "mathematics"),
            ("Hilbert", "mathematics"), ("Ramanujan", "mathematics"), ("Tolstoy", "literature"), ("Homer", "literature"),
            ("Dante", "literature"), ("Bach", "music"), ("Chopin", "music"), ("Monet", "art"),
        ]
    fig_val = [
        ("Einstein", "physics"), ("Mendel", "biology"), ("Lavoisier", "chemistry"),
        ("Gauss", "mathematics"), ("Dickens", "literature"), ("Beethoven", "music"),
    ]

    # Build factual entries per split (8 relations x (20 train, 6 val, 8 test) = 160 train, 48 val, 64 test).
    items: list[PromptItem] = []
    idx_counter = 0

    def _add_item(split: str, cat: str, rel: str, text: str, ent: str, tgt: str = "", foil: str = "") -> int:
        nonlocal idx_counter
        gid = idx_counter
        items.append(PromptItem(split, cat, rel, gid, text, ent, tgt, foil))
        idx_counter += 1
        return gid

    def _emit_factual_split(split: str, c_list: list[str], ci_list: list[tuple[str, str]],
                            el_list: list[tuple[str, str]], an_list: list[tuple[str, str]],
                            ca_list: list[tuple[str, str]], fi_list: list[tuple[str, str]]) -> dict[str, list[int]]:
        rel_gids: dict[str, list[int]] = {}
        # 1. country_capital
        gids = []
        for i, c in enumerate(c_list):
            ans = country_table[c][0]
            foil = country_table[c_list[i ^ 1]][0]
            gids.append(_add_item(split, "factual", "country_capital", f"The capital of {c} is", f"ccap:{c}", " " + ans, " " + foil))
        rel_gids["country_capital"] = gids
        # 2. country_language
        gids = []
        for i, c in enumerate(c_list):
            ans = country_table[c][1]
            foil_c = c_list[i ^ 1]
            foil = country_table[foil_c][1]
            if foil == ans:
                foil = country_table[c_list[(i + 2) % len(c_list)]][1]
            gids.append(_add_item(split, "factual", "country_language", f"The official language of {c} is", f"clang:{c}", " " + ans, " " + foil))
        rel_gids["country_language"] = gids
        # 3. country_continent
        gids = []
        for i, c in enumerate(c_list):
            ans = country_table[c][2]
            foil_c = c_list[i ^ 1]
            foil = country_table[foil_c][2]
            if foil == ans:
                foil = "Africa" if ans != "Africa" else "Asia"
            gids.append(_add_item(split, "factual", "country_continent", f"The continent containing {c} is", f"ccont:{c}", " " + ans, " " + foil))
        rel_gids["country_continent"] = gids
        # 4. city_country
        gids = []
        for i, (city, country) in enumerate(ci_list):
            foil = ci_list[i ^ 1][1]
            if foil == country:
                foil = ci_list[(i + 2) % len(ci_list)][1]
            gids.append(_add_item(split, "factual", "city_country", f"The city of {city} is located in", f"city:{city}", " " + country, " " + foil))
        rel_gids["city_country"] = gids
        # 5. element_symbol
        gids = []
        for i, (el, sym) in enumerate(el_list):
            foil = el_list[i ^ 1][1]
            gids.append(_add_item(split, "factual", "element_symbol", f"The chemical symbol for {el} is", f"elem:{el}", " " + sym, " " + foil))
        rel_gids["element_symbol"] = gids
        # 6. antonym
        gids = []
        for i, (w, opp) in enumerate(an_list):
            foil = an_list[i ^ 1][1]
            gids.append(_add_item(split, "factual", "antonym", f"The opposite of {w} is", f"ant:{w}", " " + opp, " " + foil))
        rel_gids["antonym"] = gids
        # 7. category_hypernym
        gids = []
        for i, (obj, cls) in enumerate(ca_list):
            art = _indefinite_article(obj)
            foil = ca_list[i ^ 1][1]
            if foil == cls:
                foil = ca_list[(i + 6) % len(ca_list)][1]
            gids.append(_add_item(split, "factual", "category_hypernym", f"{art} {obj} is a type of", f"cat:{obj}", " " + cls, " " + foil))
        rel_gids["category_hypernym"] = gids
        # 8. figure_field
        gids = []
        for i, (fig, fld) in enumerate(fi_list):
            foil = fi_list[i ^ 1][1]
            if foil == fld:
                foil = fi_list[(i + 6) % len(fi_list)][1]
            gids.append(_add_item(split, "factual", "figure_field", f"The famous historical figure {fig} is best known for", f"fig:{fig}", " " + fld, " " + foil))
        rel_gids["figure_field"] = gids
        return rel_gids

    _emit_factual_split("train", train_countries, city_train, elem_train, ant_train, cat_train, fig_train)
    _emit_factual_split("val", val_countries, city_val, elem_val, ant_val, cat_val, fig_val)
    test_fact_gids = _emit_factual_split("test", test_countries, city_test, elem_test, ant_test, cat_test, fig_test)

    # Disjoint IOI pools (Train=120, Val=32, Test=32 + 32 counterfactual swap donors).
    ioi_names_test = [
        "Mary", "John", "Alice", "Bob", "Sarah", "David", "Emma", "Paul",
        "Lisa", "Mark", "Anna", "Luke", "Kate", "Alex", "Jane", "Eric",
    ]
    ioi_names_val = [
        "Rose", "Jack", "Tom", "Sam", "Ben", "Dan", "Nick", "Adam",
        "Carl", "Grace", "Laura", "Kevin", "Brian", "Scott", "Helen", "Peter",
    ]
    ioi_names_train = [
        "Frank", "Henry", "Julia", "Megan", "Rachel", "Chris", "Steve", "Ryan",
        "James", "Emily", "Chloe", "Oliver", "Lucas", "Clara", "Nora", "Owen",
        "Isaac", "Miles", "Hannah", "Daniel", "Nathan", "Victor", "Arthur", "Edward",
        "George", "Robert", "Thomas", "Walter", "Albert", "Martin", "Simon", "Felix",
        "Oscar", "Louis", "Jacob", "Aaron", "Caleb", "Ethan", "Diana", "Fiona",
    ]
    ioi_places_test = ["store", "park", "house", "school", "office", "market", "garden", "station"]
    ioi_places_val = ["library", "kitchen", "museum", "beach", "hotel", "airport", "theater", "studio"]
    ioi_places_train = [
        "church", "bridge", "harbor", "castle", "palace", "valley", "forest", "island",
        "village", "clinic", "bakery", "garage", "subway", "temple", "campus", "cinema",
        "plaza", "tower", "factory", "gallery",
    ]
    ioi_objs_test = ["drink", "book", "letter", "gift", "note", "apple", "flower", "ticket"]
    ioi_objs_val = ["key", "cup", "map", "ball", "bag", "card", "ring", "pen"]
    ioi_objs_train = [
        "coin", "watch", "hat", "coat", "box", "lamp", "phone", "plate",
        "glass", "bowl", "knife", "spoon", "fork", "brush", "clock", "bell",
        "stone", "shell", "leaf", "seed",
    ]

    # Emit 120 Train IOI
    rng_ioi = np.random.default_rng(261301)
    train_ioi_seen: set[str] = set()
    t_idx = 0
    while len(train_ioi_seen) < 120:
        a = ioi_names_train[int(rng_ioi.integers(0, len(ioi_names_train)))]
        b = ioi_names_train[int(rng_ioi.integers(0, len(ioi_names_train)))]
        if a == b:
            continue
        pl = ioi_places_train[t_idx % len(ioi_places_train)]
        obj = ioi_objs_train[(t_idx * 3 + 1) % len(ioi_objs_train)]
        txt = f"When {a} and {b} went to the {pl}, {b} gave a {obj} to"
        if txt in train_ioi_seen:
            continue
        train_ioi_seen.add(txt)
        _add_item("train", "ioi", "ioi", txt, f"ioi_tr:{a}:{b}:{t_idx}", " " + a, " " + b)
        t_idx += 1

    # Emit 32 Val IOI
    for i in range(32):
        a = ioi_names_val[i % 16]
        b = ioi_names_val[(i + 5 + (i // 16)) % 16]
        if a == b:
            b = ioi_names_val[(i + 1) % 16]
        pl = ioi_places_val[i % len(ioi_places_val)]
        obj = ioi_objs_val[(i * 3) % len(ioi_objs_val)]
        txt = f"When {a} and {b} went to the {pl}, {b} gave a {obj} to"
        _add_item("val", "ioi", "ioi", txt, f"ioi_va:{a}:{b}:{i}", " " + a, " " + b)

    # Emit 32 Test IOI + 32 counterfactual swapped-IOI donor prompts
    test_ioi_gids: list[int] = []
    test_ioi_swap_src_gids: list[int] = []
    for i in range(32):
        a = ioi_names_test[i % 16]
        b = ioi_names_test[(i + 5 + (i // 16)) % 16]
        if a == b:
            b = ioi_names_test[(i + 1) % 16]
        pl = ioi_places_test[i % len(ioi_places_test)]
        obj = ioi_objs_test[(i * 3 + (i // 8)) % len(ioi_objs_test)]
        clean_txt = f"When {a} and {b} went to the {pl}, {b} gave a {obj} to"
        swap_txt = f"When {a} and {b} went to the {pl}, {a} gave a {obj} to"
        gid_clean = _add_item("test", "ioi", "ioi", clean_txt, f"ioi_te:{a}:{b}:{i}", " " + a, " " + b)
        gid_swap = _add_item("test_ioi_swap_src", "ioi", "ioi", swap_txt, f"ioi_sw:{a}:{b}:{i}", " " + b, " " + a)
        test_ioi_gids.append(gid_clean)
        test_ioi_swap_src_gids.append(gid_swap)

    # Diverse General Corpus (Train=1320, Val=80, Test=32) across disjoint non-overlapping templates & word banks.
    rng_gen = np.random.default_rng(261302)
    gen_train_words = [
        "amber", "anchor", "arrow", "atlas", "badge", "banner", "barrel", "basket",
        "beacon", "beetle", "blanket", "blossom", "boulder", "branch", "breeze", "bucket",
        "button", "cabin", "cable", "cactus", "camera", "candle", "cannon", "canyon",
        "carpet", "carton", "cedar", "cellar", "chalk", "chapter", "chisel", "cinder",
        "circuit", "clover", "cobalt", "collar", "column", "comet", "compass", "copper",
        "coral", "corner", "cotton", "cradle", "crater", "crystal", "curtain", "dagger",
        "desert", "diamond", "donkey", "dragon", "drawer", "engine", "falcon", "feather",
        "fender", "flannel", "fossil", "fountain", "furnace", "gadget", "galley", "garnet",
        "glacier", "goblet", "granite", "gravel", "harbor", "harvest", "helmet", "horizon",
    ]
    gen_val_words = [
        "ivory", "jacket", "jasper", "journal", "kernel", "kettle", "lantern", "lizard",
        "magnet", "marble", "meadow", "mirror", "muffin", "needle", "nickel", "nugget",
        "orchid", "paddle", "pebble", "pepper", "pillar", "planet", "pocket", "quartz",
    ]
    gen_test_words = [
        "radish", "ribbon", "rocket", "saddle", "saffron", "sandal", "scroll", "shadow",
        "shield", "silver", "socket", "spiral", "statue", "summit", "tablet", "timber",
    ]

    def _emit_general(split: str, count: int, words: list[str], num_base: int) -> None:
        templates = [
            lambda i, w0, w1, w2, w3: f"Sequence repeat: {w0} {w1} {w2} {w3} {w0} {w1}",
            lambda i, w0, w1, w2, w3: f"The sum of {num_base + (i % 73) + 2} and {(i * 7 % 59) + 3} equals",
            lambda i, w0, w1, w2, w3: f"In a small workshop, the {w0} rested next to the {w1} while the {w2}",
            lambda i, w0, w1, w2, w3: f"Consider the list [{w0}, {w1}, {w2}, {w3}]. The second item is",
            lambda i, w0, w1, w2, w3: f"If x = {num_base + (i % 41) + 1} and y = {(i * 5 % 37) + 2}, then x + y is",
            lambda i, w0, w1, w2, w3: f"A researcher examined the {w0} and compared it against the {w1} to see whether",
            lambda i, w0, w1, w2, w3: f"Step 1: inspect the {w0}. Step 2: measure the {w1}. Step 3: record the",
            (
                (lambda i, w0, w1, w2, w3: f"Between the ancient {w0} and the vivid {w1}, travelers often noticed a serene {w2} that")
                if strict_v2_disjoint
                else (lambda i, w0, w1, w2, w3: f"Between the old {w0} and the bright {w1}, travelers often noticed a quiet {w2} that")
            ),
            lambda i, w0, w1, w2, w3: f"Sorting the integers {num_base + (i % 29) + 10}, {num_base + (i % 29) + 2}, {num_base + (i % 29) + 6} gives",
            lambda i, w0, w1, w2, w3: f"When the {w0} cools down near the {w1}, the surface of the {w2} begins to",
            lambda i, w0, w1, w2, w3: f"In Python, len(['{w0}', '{w1}', '{w2}']) evaluates to",
            lambda i, w0, w1, w2, w3: f"The difference between {num_base + 100 + (i % 83)} and {(i * 3 % 47) + 5} is",
        ]
        seen_local: set[str] = set()
        k = 0
        n_w = len(words)
        while len(seen_local) < count:
            perm_idx = rng_gen.choice(n_w, size=4, replace=False)
            w0, w1, w2, w3 = words[int(perm_idx[0])], words[int(perm_idx[1])], words[int(perm_idx[2])], words[int(perm_idx[3])]
            fn = templates[k % len(templates)]
            txt = fn(k, w0, w1, w2, w3)
            k += 1
            if txt in seen_local:
                continue
            seen_local.add(txt)
            _add_item(split, "general", f"gen_t{(k - 1) % len(templates)}", txt, f"gen_{split}:{len(seen_local)}")

    _emit_general("train", 1320, gen_train_words, num_base=10)
    _emit_general("val", 80, gen_val_words, num_base=500)
    _emit_general("test", 32, gen_test_words, num_base=900)

    # Construct 64 Protocol-B Counterfactual Swap Pairs:
    # - 32 Factual pairs: 4 pairs per relation across all 8 relations (each pair has distinct answer!).
    # - 32 IOI pairs: swapped donor -> clean recipient.
    swap_pairs: list[SwapPairSpec] = []
    pair_id = 0
    for rel, gids in test_fact_gids.items():
        require(len(gids) == 8, f"Expected 8 test items for {rel}", "BAD_TEST_COUNT")
        for j in range(0, 8, 2):
            g_src = gids[j]
            g_tgt = gids[j + 1]
            require(
                items[g_src].target_str != items[g_tgt].target_str,
                f"Factual swap pair has identical target in {rel}: {items[g_src]} vs {items[g_tgt]}",
                "IDENTICAL_SWAP_TARGET",
            )
            swap_pairs.append(SwapPairSpec("factual", rel, pair_id, g_src, g_tgt, items[g_src].target_str, items[g_tgt].target_str))
            pair_id += 1
    for i in range(32):
        g_src = test_ioi_swap_src_gids[i]
        g_tgt = test_ioi_gids[i]
        require(items[g_src].target_str != items[g_tgt].target_str, "Identical IOI swap targets", "IDENTICAL_IOI_TARGET")
        swap_pairs.append(SwapPairSpec("ioi", "ioi", pair_id, g_src, g_tgt, items[g_src].target_str, items[g_tgt].target_str))
        pair_id += 1

    # Verify strict zero string & entity overlap across Train / Val / Test!
    split_texts: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_ents: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for it in items:
        if it.split in split_texts:
            split_texts[it.split].add(it.text)
            split_ents[it.split].add(it.entity)
    require(len(split_texts["train"]) == 1600, f"Expected 1600 train, got {len(split_texts['train'])}", "BAD_TRAIN_N")
    require(len(split_texts["val"]) == 160, f"Expected 160 val, got {len(split_texts['val'])}", "BAD_VAL_N")
    require(len(split_texts["test"]) == 128, f"Expected 128 test, got {len(split_texts['test'])}", "BAD_TEST_N")
    require(len(split_texts["train"] & split_texts["val"]) == 0, "Train/Val text overlap", "SPLIT_LEAK")
    require(len(split_texts["train"] & split_texts["test"]) == 0, "Train/Test text overlap", "SPLIT_LEAK")
    require(len(split_texts["val"] & split_texts["test"]) == 0, "Val/Test text overlap", "SPLIT_LEAK")
    require(len(split_ents["train"] & split_ents["val"]) == 0, "Train/Val entity overlap", "ENTITY_LEAK")
    require(len(split_ents["train"] & split_ents["test"]) == 0, "Train/Test entity overlap", "ENTITY_LEAK")
    require(len(split_ents["val"] & split_ents["test"]) == 0, "Val/Test entity overlap", "ENTITY_LEAK")
    # Also verify global country disjointness and IOI name disjointness!
    require(len(set(train_countries) & set(test_countries)) == 0, "Country train/test leak", "COUNTRY_LEAK")
    require(len(set(val_countries) & set(test_countries)) == 0, "Country val/test leak", "COUNTRY_LEAK")
    require(len(set(ioi_names_train) & set(ioi_names_test)) == 0, "IOI name train/test leak", "NAME_LEAK")
    require(len(set(ioi_names_val) & set(ioi_names_test)) == 0, "IOI name val/test leak", "NAME_LEAK")

    # Select 32 deterministic tomography prompts (16 Test-Factual = 2/relation + 16 Test-IOI).
    tomo_gids: list[int] = []
    for rel in sorted(test_fact_gids.keys()):
        tomo_gids.extend(test_fact_gids[rel][:2])
    tomo_gids.extend(test_ioi_gids[:16])
    require(len(tomo_gids) == 32, f"Expected 32 tomo prompts, got {len(tomo_gids)}", "BAD_TOMO_N")

    meta = {
        "n_train": 1600,
        "n_val": 160,
        "n_test_proto_a": 128,
        "n_test_swap_pairs": len(swap_pairs),
        "n_total_extracted": len(items),
        "n_tomo": len(tomo_gids),
        "tomo_gids": tomo_gids,
        "test_factual_relations": sorted(test_fact_gids.keys()),
        "zero_string_overlap": True,
        "zero_entity_overlap": True,
    }
    return items, swap_pairs, meta


def encode_corpus(tokenizer: Any, items: list[PromptItem]) -> dict[str, Any]:
    """Encode all prompts and verify 1-token targets/foils on all factual & IOI prompts."""
    input_ids_list: list[list[int]] = []
    target_ids: list[int] = []
    foil_ids: list[int] = []
    for it in items:
        ids = tokenizer.encode(it.text, add_special_tokens=False)
        require(len(ids) >= 3, f"Prompt too short: {it.text!r}", "SHORT_PROMPT")
        input_ids_list.append([int(x) for x in ids])
        if it.target_str:
            t_ids = tokenizer.encode(it.target_str, add_special_tokens=False)
            require(len(t_ids) == 1, f"Non-1-token target {it.target_str!r} -> {t_ids}", "MULTI_TOKEN_TARGET")
            target_ids.append(int(t_ids[0]))
        else:
            target_ids.append(-1)
        if it.foil_str:
            f_ids = tokenizer.encode(it.foil_str, add_special_tokens=False)
            require(len(f_ids) == 1, f"Non-1-token foil {it.foil_str!r} -> {f_ids}", "MULTI_TOKEN_FOIL")
            foil_ids.append(int(f_ids[0]))
        else:
            foil_ids.append(-1)
    return {
        "input_ids": input_ids_list,
        "target_ids": target_ids,
        "foil_ids": foil_ids,
    }


def audit_corpus_disjointness_and_lengths(
    items: list[PromptItem],
    swap_pairs: list[SwapPairSpec],
    enc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Programmatically audit secondary cross-split answer/subword overlaps & swap-pair token lengths (P2-7)."""
    test_subj_words: set[str] = set()
    for it in items:
        if it.split == "test" and it.category == "factual":
            test_subj_words.add(it.entity.split(":", 1)[1])
        elif it.split == "test" and it.category == "ioi":
            parts = it.entity.split(":")
            if len(parts) >= 3:
                test_subj_words.add(parts[1])
                test_subj_words.add(parts[2])

    ans_in_test_subj: set[str] = set()
    subword_in_train_val: set[str] = set()
    for it in items:
        if it.split in ("train", "val"):
            if it.target_str and it.target_str.strip() in test_subj_words:
                ans_in_test_subj.add(f"{it.split}:{it.relation}:{it.target_str.strip()}")
            for w in sorted(test_subj_words):
                if len(w) >= 4 and w in it.text:
                    subword_in_train_val.add(f"{it.split}:{it.relation}:{w}")

    train_ant_words = {
        it.entity.split(":", 1)[1]
        for it in items
        if it.split == "train" and it.relation == "antonym"
    }
    train_subj_in_test_gen: set[str] = set()
    for it in items:
        if it.split == "test" and it.category == "general":
            padded = f" {it.text} "
            for w in sorted(train_ant_words):
                if f" {w} " in padded:
                    train_subj_in_test_gen.add(w)

    len_mismatches: list[dict[str, Any]] = []
    if enc is not None:
        ids_list = enc["input_ids"]
        for sp in swap_pairs:
            ls = len(ids_list[sp.src_global_idx])
            lt = len(ids_list[sp.tgt_global_idx])
            if ls != lt:
                len_mismatches.append({
                    "pair_id": int(sp.pair_id),
                    "relation": sp.relation,
                    "src_tokens": int(ls),
                    "tgt_tokens": int(lt),
                })

    return {
        "subject_entity_overlap_count": 0,
        "prompt_string_overlap_count": 0,
        "answer_in_test_subject_overlaps": sorted(ans_in_test_subj),
        "answer_in_test_subject_overlap_count": len(ans_in_test_subj),
        "test_subject_subword_overlaps": sorted(subword_in_train_val),
        "test_subject_subword_overlap_count": len(subword_in_train_val),
        "train_subject_in_test_general_overlaps": sorted(train_subj_in_test_gen),
        "train_subject_in_test_general_overlap_count": len(train_subj_in_test_gen),
        "swap_pair_token_len_mismatch_count": len(len_mismatches) if enc is not None else None,
        "swap_pair_token_len_mismatches": len_mismatches if enc is not None else None,
    }


# =============================================================================
# 4. Exact Mathematical Operators: Bridges (sR, W_lin, P_obl), mKNN, Stats, Tomography
# =============================================================================

def make_orthonormal_probes(dim: int, n_probes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, n_probes)).astype(np.float64)
    q, r = np.linalg.qr(g, mode="reduced")
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    return q.T.astype(np.float32)  # [n_probes, dim]


def sample_haar_orthogonal(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(g)
    d_sign = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * d_sign[None, :]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[int(idx)]) * float(m - rank))
        running_max = max(running_max, val)
        adj[int(idx)] = running_max
    return adj


def paired_cohens_d(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float | None:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    require(len(arr_a) == len(arr_b) and len(arr_a) >= 2, "paired_cohens_d needs len>=2", "BAD_SAMPLE_LEN")
    diff = arr_a - arr_b
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    if std_d <= 1e-15:
        return 0.0 if abs(mean_d) <= 1e-15 else None
    return mean_d / std_d


def paired_ttest_p_onesided(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """One-sided paired t-test H1: mean(a - b) > 0, exact deterministic fallback if zero variance."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    if float(np.std(diff, ddof=1)) <= 1e-15:
        return 0.0 if float(np.mean(diff)) > 0.0 else 1.0
    res = ttest_rel(arr_a, arr_b, alternative="greater")
    p = float(res.pvalue)
    return 1.0 if not math.isfinite(p) else min(max(p, 0.0), 1.0)


def paired_bootstrap_ci(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    *,
    n_boot: int = KG3_BOOT_DRAWS,
    seed: int = 261777,
) -> dict[str, float]:
    """Paired bootstrap mean(a - b) and 95% percentile CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    require(len(arr_a) == len(arr_b) and len(arr_a) >= 2, "Need >=2 pairs for bootstrap", "BAD_BOOT_LEN")
    diff = arr_a - arr_b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return {
        "mean_diff": float(np.mean(diff)),
        "ci95_low": lo,
        "ci95_high": hi,
    }


def lag1_autocorr(x: np.ndarray | list[float]) -> float:
    """Lag-1 Pearson autocorrelation corr(x[:-1], x[1:]) on an ordered depth series."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 3:
        return 0.0
    a0 = arr[:-1]
    a1 = arr[1:]
    s0 = float(np.std(a0))
    s1 = float(np.std(a1))
    if s0 <= 1e-15 or s1 <= 1e-15:
        return 0.0
    r1 = float(np.corrcoef(a0, a1)[0, 1])
    if not math.isfinite(r1):
        return 0.0
    return min(max(r1, -1.0), 1.0)


def effective_sample_size_1d(n: int, ac1: float) -> dict[str, float]:
    """Bartlett / Bretherton effective sample size n_eff = n * (1 - r1) / (1 + r1) for r1 > 0."""
    require(n >= 2, f"effective_sample_size_1d needs n>=2, got {n}", "BAD_SAMPLE_LEN")
    r1 = min(max(float(ac1), -0.999), 0.999)
    raw = float(n) * (1.0 - r1) / (1.0 + r1) if r1 > 0.0 else float(n)
    clamped = max(2.0, min(float(n), raw))
    return {"raw": raw, "clamped": clamped}


def effective_sample_size_corr(n: int, ac1_x: float, ac1_y: float) -> dict[str, float]:
    """Quenouille / Pyper-Peterman effective sample size for correlation of two ordered series."""
    require(n >= 4, f"effective_sample_size_corr needs n>=4, got {n}", "BAD_SAMPLE_LEN")
    rprod = min(max(float(ac1_x) * float(ac1_y), -0.999), 0.999)
    raw = float(n) * (1.0 - rprod) / (1.0 + rprod) if rprod > 0.0 else float(n)
    clamped = max(3.0, min(float(n), raw))
    return {"raw": raw, "clamped": clamped}


def newey_west_bartlett_onesided(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    *,
    max_lag: int | None = None,
) -> dict[str, float]:
    """One-sided paired mean test H1: mean(a - b) > 0 with Newey-West / Bartlett HAC variance."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    require(len(arr_a) == len(arr_b) and len(arr_a) >= 3, "newey_west_bartlett_onesided needs len>=3", "BAD_SAMPLE_LEN")
    diff = arr_a - arr_b
    n = len(diff)
    lag_l = (
        max(1, int(math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None
        else max(0, min(int(max_lag), n - 1))
    )
    mu = float(np.mean(diff))
    ac1 = lag1_autocorr(diff)
    neff_info = effective_sample_size_1d(n, ac1)
    u = diff - mu
    gamma0 = float(np.dot(u, u) / float(n))
    if gamma0 <= 1e-30:
        p_det = 0.0 if mu > 0.0 else 1.0
        return {
            "mean_diff": mu,
            "ac1_lag1": ac1,
            "n_eff_raw": neff_info["raw"],
            "n_eff": neff_info["clamped"],
            "max_lag": float(lag_l),
            "se_hac": 0.0,
            "t_hac": float("inf") if mu > 0.0 else 0.0,
            "p_hac": p_det,
            "p_hac_neff": p_det,
        }
    lrv = gamma0
    for lag in range(1, lag_l + 1):
        w = 1.0 - float(lag) / float(lag_l + 1)
        gl = float(np.dot(u[lag:], u[:-lag]) / float(n))
        lrv += 2.0 * w * gl
    # Finite-sample adjustment n/(n-1); floor at positive fraction of gamma0 for numerical safety.
    lrv_adj = max(lrv, 1e-12 * gamma0) * (float(n) / float(n - 1))
    se_hac = math.sqrt(lrv_adj / float(n))
    t_hac = mu / se_hac
    p_hac = float(1.0 - student_t.cdf(t_hac, df=float(n - 1)))
    p_hac_neff = float(1.0 - student_t.cdf(t_hac, df=max(neff_info["clamped"] - 1.0, 1.0)))
    return {
        "mean_diff": mu,
        "ac1_lag1": ac1,
        "n_eff_raw": neff_info["raw"],
        "n_eff": neff_info["clamped"],
        "max_lag": float(lag_l),
        "se_hac": se_hac,
        "t_hac": t_hac,
        "p_hac": 1.0 if not math.isfinite(p_hac) else min(max(p_hac, 0.0), 1.0),
        "p_hac_neff": 1.0 if not math.isfinite(p_hac_neff) else min(max(p_hac_neff, 0.0), 1.0),
    }


def block_bootstrap_paired(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    *,
    block_len: int = LAYER_BLOCK_BOOT_LEN,
    n_boot: int = KG3_BOOT_DRAWS,
    seed: int = 261777,
    circular: bool = True,
) -> dict[str, float]:
    """Circular (Politis-Romano) or Moving (Kunsch) block bootstrap CI & centered Hall-Wilson one-sided p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    require(len(arr_a) == len(arr_b) and len(arr_a) >= 2, "Need >=2 pairs for block bootstrap", "BAD_BOOT_LEN")
    diff = arr_a - arr_b
    n = len(diff)
    bl = max(1, min(int(block_len), n))
    mu = float(np.mean(diff))
    if float(np.std(diff, ddof=1)) <= 1e-15:
        p_det = 0.0 if mu > 0.0 else 1.0
        return {
            "block_len": float(bl),
            "mean_diff": mu,
            "ci95_low": mu,
            "ci95_high": mu,
            "p_onesided": p_det,
        }
    n_blocks = int(math.ceil(float(n) / float(bl)))
    offsets = np.arange(bl, dtype=np.int64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    if circular:
        starts = rng.integers(0, n, size=(n_boot, n_blocks))
        for bi in range(n_boot):
            idx = ((starts[bi, :, None] + offsets[None, :]) % n).reshape(-1)[:n]
            means[bi] = float(np.mean(diff[idx]))
    else:
        max_start = max(1, n - bl + 1)
        starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
        for bi in range(n_boot):
            idx = (starts[bi, :, None] + offsets[None, :]).reshape(-1)[:n]
            means[bi] = float(np.mean(diff[idx]))
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    # Centered Hall-Wilson bootstrap null H0: mean == 0 against H1: mean > 0
    k_ge = int(np.sum((means - mu) >= mu - 1e-15))
    p_onesided = float(1 + k_ge) / float(n_boot + 1)
    return {
        "block_len": float(bl),
        "mean_diff": mu,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_onesided": p_onesided,
    }


def spearman_perm_test(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    n_perm: int = KG2_PERM_DRAWS,
    block_len: int = LAYER_BLOCK_PERM_LEN,
    seed: int = 261888,
) -> dict[str, float]:
    """Two-sided Spearman rank correlation (average-rank ties via rankdata) with i.i.d. + block-perm + circular-shift + n_eff p-values."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    require(n == len(ya) and n >= 4, "Need >=4 layers for Spearman", "BAD_SPEARMAN_LEN")
    ac1_x = lag1_autocorr(xa)
    ac1_y = lag1_autocorr(ya)
    neff_info = effective_sample_size_corr(n, ac1_x, ac1_y)
    if float(np.std(xa)) <= 1e-15 or float(np.std(ya)) <= 1e-15:
        return {
            "rho": 0.0,
            "perm_p_two_sided": 1.0,
            "perm_q95_abs": 0.0,
            "ac1_x": ac1_x,
            "ac1_y": ac1_y,
            "n_eff_raw": neff_info["raw"],
            "n_eff": neff_info["clamped"],
            "neff_t_p_two_sided": 1.0,
            "block_len": float(min(max(1, int(block_len)), n)),
            "block_perm_p_two_sided": 1.0,
            "circ_shift_p_two_sided": 1.0,
        }
    # Use scipy.stats.rankdata(..., method="average") for BOTH observed rho and ALL permutation nulls!
    rx = rankdata(xa, method="average").astype(np.float64)
    ry = rankdata(ya, method="average").astype(np.float64)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    nx = float(np.linalg.norm(rx))
    ny = float(np.linalg.norm(ry))
    if nx <= 1e-15 or ny <= 1e-15:
        return {
            "rho": 0.0,
            "perm_p_two_sided": 1.0,
            "perm_q95_abs": 0.0,
            "ac1_x": ac1_x,
            "ac1_y": ac1_y,
            "n_eff_raw": neff_info["raw"],
            "n_eff": neff_info["clamped"],
            "neff_t_p_two_sided": 1.0,
            "block_len": float(min(max(1, int(block_len)), n)),
            "block_perm_p_two_sided": 1.0,
            "circ_shift_p_two_sided": 1.0,
        }
    rx_u = rx / nx
    ry_u = ry / ny
    obs_rho = float(np.dot(rx_u, ry_u))
    obs_rho = min(max(obs_rho, -1.0), 1.0)
    # Cross-check exact tie-handling parity with scipy.stats.spearmanr
    sp_rho = float(spearmanr(xa, ya).statistic)
    if math.isfinite(sp_rho):
        require(abs(obs_rho - sp_rho) < 1e-10, f"rankdata vs spearmanr mismatch: {obs_rho} vs {sp_rho}", "SPEARMAN_TIE_MISMATCH")

    # 1. Raw i.i.d. layer-permutation null (on average-ranked vectors)
    rng = np.random.default_rng(seed)
    null_abs = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng.permutation(n)
        null_abs[b] = abs(float(np.dot(rx_u, ry_u[perm])))
    k_ge = int(np.sum(null_abs >= abs(obs_rho) - 1e-12))
    p_val = float(1 + k_ge) / float(n_perm + 1)

    # 2. Moving-block permutation null preserving contiguous depth neighborhoods
    bl = max(2, min(int(block_len), n // 2))
    blocks = [ry_u[i:i + bl] for i in range(0, n, bl)]
    n_blk = len(blocks)
    rng_blk = np.random.default_rng(seed + 17001)
    k_blk_ge = 0
    for _ in range(n_perm):
        ord_b = rng_blk.permutation(n_blk)
        ry_p = np.concatenate([blocks[int(j)] for j in ord_b])
        if abs(float(np.dot(rx_u, ry_p))) >= abs(obs_rho) - 1e-12:
            k_blk_ge += 1
    p_blk = float(1 + k_blk_ge) / float(n_perm + 1)

    # 3. Exact circular-shift null over all n shifts (non-parametric depth autocorrelation control)
    circ_ge = 0
    for sh in range(n):
        if abs(float(np.dot(rx_u, np.roll(ry_u, sh)))) >= abs(obs_rho) - 1e-12:
            circ_ge += 1
    p_circ = float(circ_ge) / float(n)

    # 4. Effective-sample-size (Quenouille/Bartlett) Student-t two-sided p-value
    df_eff = max(neff_info["clamped"] - 2.0, 1.0)
    if abs(obs_rho) >= 1.0 - 1e-12:
        p_neff = 0.0
    else:
        t_eff = abs(obs_rho) * math.sqrt(df_eff / max(1.0 - obs_rho * obs_rho, 1e-15))
        p_neff = float(2.0 * (1.0 - student_t.cdf(t_eff, df=df_eff)))
        p_neff = 1.0 if not math.isfinite(p_neff) else min(max(p_neff, 0.0), 1.0)

    return {
        "rho": obs_rho,
        "perm_p_two_sided": p_val,
        "perm_q95_abs": float(np.quantile(null_abs, 0.95)),
        "ac1_x": ac1_x,
        "ac1_y": ac1_y,
        "n_eff_raw": neff_info["raw"],
        "n_eff": neff_info["clamped"],
        "neff_t_p_two_sided": p_neff,
        "block_len": float(bl),
        "block_perm_p_two_sided": p_blk,
        "circ_shift_p_two_sided": p_circ,
    }


def compute_mknn(z_a: np.ndarray, z_b: np.ndarray, k: int = MKNN_K) -> float:
    """Exact Huh et al. (PRH v5) mutual k-nearest neighbor alignment on L2-normalized vectors."""
    a64 = np.asarray(z_a, dtype=np.float64)
    b64 = np.asarray(z_b, dtype=np.float64)
    n = a64.shape[0]
    require(a64.shape == b64.shape and n > k + 1, f"Bad shapes for mKNN: {a64.shape}", "BAD_MKNN_SHAPE")
    a_u = a64 / np.maximum(np.linalg.norm(a64, axis=1, keepdims=True), 1e-12)
    b_u = b64 / np.maximum(np.linalg.norm(b64, axis=1, keepdims=True), 1e-12)
    sim_a = a_u @ a_u.T
    sim_b = b_u @ b_u.T
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)
    nn_a = np.argpartition(-sim_a, kth=k - 1, axis=1)[:, :k]
    nn_b = np.argpartition(-sim_b, kth=k - 1, axis=1)[:, :k]
    overlaps = 0.0
    for i in range(n):
        overlaps += float(len(set(nn_a[i].tolist()) & set(nn_b[i].tolist()))) / float(k)
    return overlaps / float(n)


def compute_real_schur_oblique_projector(delta_q: np.ndarray, rank_k: int) -> dict[str, Any]:
    """Exact real-respecting rank-k biorthogonal oblique projector P_obl = R_k L_k^T via Real Schur + Sylvester.

    Given square non-normal operator Delta_Q in R^{m x m}:
      Delta_Q = Z [[T11, T12], [0, T22]] Z^T,  T11 in R^{k_eff x k_eff} (top-|lambda| eigenvalues)
      Solve T11 X - X T22 = T12  =>  P_obl = Z [[I, X], [0, 0]] Z^T = R_k L_k^T
      with R_k = Z1, L_k^T = Z1^T + X Z2^T  =>  L_k^T R_k = I, P_obl^2 = P_obl,
      P_obl Delta_Q = Delta_Q P_obl = R_k T11 L_k^T.
    """
    dq = np.asarray(delta_q, dtype=np.float64)
    m = dq.shape[0]
    require(dq.shape == (m, m) and m >= 2, f"Bad Delta_Q shape: {dq.shape}", "BAD_DQ_SHAPE")
    if rank_k >= m:
        eye_m = np.eye(m, dtype=np.float64)
        return {
            "ok": True,
            "k_eff": m,
            "p_obl": eye_m,
            "delta_proj": dq.copy(),
            "r_k": eye_m,
            "l_k": eye_m,
            "p_obl_opnorm": 1.0,
            "p_obl_asym_frob": 0.0,
            "idempotence_err": 0.0,
            "biortho_err": 0.0,
            "is_full_subspace_ridge_collapse": True,
        }

    ev = scipy_linalg.eigvals(dq)
    mags = np.sort(np.abs(ev))[::-1]
    cut = int(rank_k)
    while cut < m and abs(float(mags[cut - 1]) - float(mags[cut])) <= 1e-12 * max(float(mags[cut - 1]), 1.0):
        cut += 1
    if cut >= m:
        eye_m = np.eye(m, dtype=np.float64)
        return {
            "ok": True,
            "k_eff": m,
            "p_obl": eye_m,
            "delta_proj": dq.copy(),
            "r_k": eye_m,
            "l_k": eye_m,
            "p_obl_opnorm": 1.0,
            "p_obl_asym_frob": 0.0,
            "idempotence_err": 0.0,
            "biortho_err": 0.0,
            "is_full_subspace_ridge_collapse": True,
        }
    thresh = 0.5 * (float(mags[cut - 1]) + float(mags[cut]))
    thresh_sq = thresh * thresh

    t_ord, z_ord, sdim = scipy_linalg.schur(
        dq,
        output="real",
        sort=lambda wr, wi: (float(wr) * float(wr) + float(wi) * float(wi)) >= thresh_sq,
    )
    k_eff = int(sdim)
    if k_eff <= 0:
        return {"ok": False, "k_eff": 0, "reason": "empty_schur_selection"}
    if k_eff >= m:
        eye_m = np.eye(m, dtype=np.float64)
        return {
            "ok": True,
            "k_eff": m,
            "p_obl": eye_m,
            "delta_proj": dq.copy(),
            "r_k": eye_m,
            "l_k": eye_m,
            "p_obl_opnorm": 1.0,
            "p_obl_asym_frob": 0.0,
            "idempotence_err": 0.0,
            "biortho_err": 0.0,
            "is_full_subspace_ridge_collapse": True,
        }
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
        return {"ok": False, "k_eff": k_eff, "reason": f"numerical_drift:{idem_err:.2e}:{biorth_err:.2e}"}

    opnorm = math.sqrt(1.0 + float(np.linalg.norm(x_sylv, 2)) ** 2)
    asym_frob = math.sqrt(2.0) * float(np.linalg.norm(x_sylv, "fro"))
    return {
        "ok": True,
        "k_eff": k_eff,
        "p_obl": p_obl,
        "delta_proj": delta_proj,
        "r_k": r_k,
        "l_k": l_k_t.T,
        "p_obl_opnorm": opnorm,
        "p_obl_asym_frob": asym_frob,
        "idempotence_err": idem_err,
        "biortho_err": biorth_err,
        "is_full_subspace_ridge_collapse": False,
    }


def eval_reconstruction_metrics(z_pred: np.ndarray, z_true: np.ndarray, mu_b_train: np.ndarray) -> dict[str, Any]:
    """Exact Test R^2, NMSE, mean cosine similarity, and per-sample cosine/NMSE arrays."""
    yp = np.asarray(z_pred, dtype=np.float64)
    yt = np.asarray(z_true, dtype=np.float64)
    mb = np.asarray(mu_b_train, dtype=np.float64)
    err_sq = np.sum((yp - yt) ** 2, axis=1)
    tot_sq = np.sum((yt - mb[None, :]) ** 2, axis=1)
    mse = float(np.mean(err_sq))
    var = max(float(np.mean(tot_sq)), 1e-12)
    nmse = mse / var
    r2 = 1.0 - nmse
    cos_num = np.sum(yp * yt, axis=1)
    cos_den = np.maximum(np.linalg.norm(yp, axis=1) * np.linalg.norm(yt, axis=1), 1e-12)
    cos_per = cos_num / cos_den
    nmse_per = err_sq / np.maximum(tot_sq, 1e-12)
    r2_per = 1.0 - nmse_per
    return {
        "r2": r2,
        "nmse": nmse,
        "cos_mean": float(np.mean(cos_per)),
        "cos_std": float(np.std(cos_per, ddof=1)) if len(cos_per) > 1 else 0.0,
        "cos_per": cos_per,
        "r2_per": r2_per,
        "nmse_per": nmse_per,
    }


def fit_layer_bridges(
    z_a_tr: np.ndarray,
    z_b_tr: np.ndarray,
    z_a_val: np.ndarray,
    z_b_val: np.ndarray,
    z_a_te: np.ndarray,
    z_b_te: np.ndarray,
    z_a_perm_tr: np.ndarray,
    z_a_perm_te: np.ndarray,
    *,
    layer_idx: int,
    direction_seed: int,
    subspace_m: int = OBLIQUE_SUBSPACE_M,
    oblique_ranks: tuple[int, ...] = OBLIQUE_RANKS,
    strict_rank_lt_m: bool = False,
) -> dict[str, Any]:
    """Fit all bridges & nulls strictly on Train, select hyperparameters strictly on Val, evaluate on Test."""
    a_tr = np.asarray(z_a_tr, dtype=np.float64)
    b_tr = np.asarray(z_b_tr, dtype=np.float64)
    a_va = np.asarray(z_a_val, dtype=np.float64)
    b_va = np.asarray(z_b_val, dtype=np.float64)
    a_te = np.asarray(z_a_te, dtype=np.float64)
    b_te = np.asarray(z_b_te, dtype=np.float64)
    n_tr, dim = a_tr.shape

    mu_a = np.mean(a_tr, axis=0)
    mu_b = np.mean(b_tr, axis=0)
    ac_tr = a_tr - mu_a[None, :]
    bc_tr = b_tr - mu_b[None, :]
    ac_va = a_va - mu_a[None, :]
    ac_te = a_te - mu_a[None, :]

    # 1. Identity & MeanShift
    pred_id_te = a_te
    pred_ms_te = mu_b[None, :] + ac_te

    # 2. Orthogonal Procrustes (sR) — exact Plato's Key N0 baseline
    cross_m = ac_tr.T @ bc_tr  # [d, d]
    u_p, s_p, vt_p = np.linalg.svd(cross_m, full_matrices=False)
    r_proc = vt_p.T @ u_p.T  # maps a -> b: z_b_hat = mu_b + s * (z_a - mu_a) @ r_proc.T
    a_frob_sq = max(float(np.sum(ac_tr * ac_tr)), 1e-12)
    s_proc = float(np.sum(s_p)) / a_frob_sq
    w_proc = s_proc * r_proc  # [d, d], row-vector multiply: ac @ w_proc.T
    pred_proc_va = mu_b[None, :] + ac_va @ w_proc.T
    pred_proc_te = mu_b[None, :] + ac_te @ w_proc.T

    # 3. Unconstrained Ridge / OLS (W_lin) via single eigendecomposition of Gram matrix ac_tr.T @ ac_tr
    gram_a = ac_tr.T @ ac_tr  # symmetric [d, d]
    eig_d, eig_v = np.linalg.eigh(gram_a)
    # Sort descending so top-m subspace is eig_v[:, :m].
    ord_desc = np.argsort(-eig_d)
    eig_d = np.maximum(eig_d[ord_desc], 0.0)
    eig_v = eig_v[:, ord_desc]
    scale_lam = max(a_frob_sq / float(dim), 1e-12)
    vt_cross = eig_v.T @ cross_m  # [d, d]

    best_alpha = RIDGE_ALPHAS[0]
    best_val_mse = float("inf")
    best_w_lin: np.ndarray | None = None
    for alpha in RIDGE_ALPHAS:
        lam = alpha * scale_lam
        # W_lin^T = V diag(1 / (d + lam)) V^T (ac^T bc)
        w_t = eig_v @ (vt_cross / (eig_d[:, None] + lam))
        pred_va = mu_b[None, :] + ac_va @ w_t
        val_mse = float(np.mean(np.sum((pred_va - b_va) ** 2, axis=1)))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = float(alpha)
            best_w_lin = w_t.T.copy()
    require(best_w_lin is not None, "Ridge fit failed", "RIDGE_FIT_FAIL")
    pred_ridge_te = mu_b[None, :] + ac_te @ best_w_lin.T

    # Also log near-unregularized OLS for S121 ols_over_frob continuity.
    w_ols_t = eig_v @ (vt_cross / (eig_d[:, None] + OLS_ALPHA * scale_lam))
    ols_frob = float(np.linalg.norm(w_ols_t, "fro"))
    proc_frob = float(np.linalg.norm(w_proc, "fro"))
    ridge_frob = float(np.linalg.norm(best_w_lin, "fro"))
    pred_ols_te = mu_b[None, :] + ac_te @ w_ols_t

    # 4. Oblique Biorthogonal / Spectral+Skew Bridge (P_obl) in Procrustes-aligned coordinates
    # U_A = ac_tr @ w_proc.T, whose exact principal subspace is Q_m = r_proc @ eig_v[:, :m]!
    m_eff = min(int(subspace_m), dim, max(2, n_tr - 2))
    q_m = r_proc @ eig_v[:, :m_eff]  # [d, m_eff], exact orthonormal columns!
    u_tr = ac_tr @ w_proc.T
    err_tr = bc_tr - u_tr
    u_m_tr = u_tr @ q_m       # [n_tr, m_eff]
    e_m_tr = err_tr @ q_m     # [n_tr, m_eff]
    # Exact diagonal Gram U_m^T U_m = s_proc^2 * diag(eig_d[:m_eff])!
    u_m_diag = (s_proc * s_proc) * eig_d[:m_eff]
    u_m_scale = max(float(np.mean(u_m_diag)), 1e-12)
    eu_cross = e_m_tr.T @ u_m_tr  # [m_eff, m_eff]

    u_va = ac_va @ w_proc.T
    u_va_m = u_va @ q_m
    u_te = ac_te @ w_proc.T
    u_te_m = u_te @ q_m

    best_obl_val_mse = float("inf")
    best_obl_cfg: dict[str, Any] = {}
    best_delta_proj = np.zeros((m_eff, m_eff), dtype=np.float64)
    best_delta_full = np.zeros((m_eff, m_eff), dtype=np.float64)
    if strict_rank_lt_m:
        ranks_valid = tuple(sorted({r for r in oblique_ranks if 0 < int(r) < m_eff}))
        require(len(ranks_valid) > 0, f"No strict k < m_eff ranks in {oblique_ranks} for m_eff={m_eff}", "BAD_STRICT_RANKS")
    else:
        ranks_valid = tuple(sorted({min(r, m_eff) for r in oblique_ranks}))

    for beta in OBLIQUE_BETAS:
        gamma = beta * u_m_scale
        delta_q = eu_cross / (u_m_diag[None, :] + gamma)  # [m_eff, m_eff]
        for rk in ranks_valid:
            proj_res = compute_real_schur_oblique_projector(delta_q, rk)
            if not proj_res.get("ok", False):
                continue
            d_proj = proj_res["delta_proj"]
            pred_va = mu_b[None, :] + u_va + (u_va_m @ d_proj.T) @ q_m.T
            val_mse = float(np.mean(np.sum((pred_va - b_va) ** 2, axis=1)))
            if val_mse < best_obl_val_mse:
                best_obl_val_mse = val_mse
                best_delta_proj = d_proj.copy()
                best_delta_full = delta_q.copy()
                best_obl_cfg = {
                    "beta": float(beta),
                    "rank_k_req": int(rk),
                    "rank_k_eff": int(proj_res["k_eff"]),
                    "m_eff": int(m_eff),
                    "p_obl_opnorm": float(proj_res["p_obl_opnorm"]),
                    "p_obl_asym_frob": float(proj_res["p_obl_asym_frob"]),
                    "idempotence_err": float(proj_res["idempotence_err"]),
                    "biortho_err": float(proj_res["biortho_err"]),
                    "projector_regime": (
                        "subspace_ridge_identity_k_eq_m"
                        if bool(proj_res.get("is_full_subspace_ridge_collapse", False))
                        else "strict_oblique_schur_k_lt_m"
                    ),
                }

    require(bool(best_obl_cfg), f"Oblique bridge failed on layer {layer_idx}", "OBLIQUE_FIT_FAIL")
    # Build full ambient operator T_obl = (I + Q_m Delta_proj Q_m^T) (sR)
    w_obl = w_proc + q_m @ (best_delta_proj @ (q_m.T @ w_proc))
    pred_obl_te = mu_b[None, :] + ac_te @ w_obl.T

    # Symmetric spectral stretch vs. Antisymmetric skew/curl decomposition of Delta_Q
    s_q = 0.5 * (best_delta_full + best_delta_full.T)
    om_q = 0.5 * (best_delta_full - best_delta_full.T)
    dq_frob = max(float(np.linalg.norm(best_delta_full, "fro")), 1e-12)
    skew_frac = float(np.linalg.norm(om_q, "fro")) / dq_frob
    sym_frac = float(np.linalg.norm(s_q, "fro")) / dq_frob
    dq_comm = best_delta_full @ best_delta_full.T - best_delta_full.T @ best_delta_full
    dq_henrici = float(np.linalg.norm(dq_comm, "fro")) / (dq_frob * dq_frob + 1e-12)
    pred_sym_only_te = mu_b[None, :] + u_te + (u_te_m @ s_q.T) @ q_m.T
    pred_skew_only_te = mu_b[None, :] + u_te + (u_te_m @ om_q.T) @ q_m.T

    # 5. Matched Adversarial Nulls
    # (a) RandomOrth null: 5 seeded Haar orthogonal draws for geometric averages; draw 0 saved for grafting.
    rand_r2s: list[float] = []
    rand_coss: list[float] = []
    rand_nmses: list[float] = []
    w_rand0: np.ndarray | None = None
    rand0_metrics: dict[str, Any] = {}
    for d_i in range(5):
        r_rand = sample_haar_orthogonal(dim, direction_seed + layer_idx * 31 + d_i * 7)
        w_r = s_proc * r_rand
        p_r_te = mu_b[None, :] + ac_te @ w_r.T
        m_r = eval_reconstruction_metrics(p_r_te, b_te, mu_b)
        rand_r2s.append(m_r["r2"])
        rand_coss.append(m_r["cos_mean"])
        rand_nmses.append(m_r["nmse"])
        if d_i == 0:
            w_rand0 = w_r
            rand0_metrics = m_r
    require(w_rand0 is not None, "Random orth null failed", "RAND_NULL_FAIL")

    # (b) LayerPerm null: Procrustes bridge fitted from mismatched donor layer pi(l) -> recipient layer l.
    ap_tr = np.asarray(z_a_perm_tr, dtype=np.float64)
    ap_te = np.asarray(z_a_perm_te, dtype=np.float64)
    mu_ap = np.mean(ap_tr, axis=0)
    apc_tr = ap_tr - mu_ap[None, :]
    apc_te = ap_te - mu_ap[None, :]
    u_lp, s_lp, vt_lp = np.linalg.svd(apc_tr.T @ bc_tr, full_matrices=False)
    r_lp = vt_lp.T @ u_lp.T
    s_lp_val = float(np.sum(s_lp)) / max(float(np.sum(apc_tr * apc_tr)), 1e-12)
    w_lperm = s_lp_val * r_lp
    pred_lperm_te = mu_b[None, :] + apc_te @ w_lperm.T

    # (c) PairPerm null: Procrustes & Oblique fitted on shuffled Train pairs (Z_A_tr, Pi Z_B_tr).
    rng_pp = np.random.default_rng(direction_seed + layer_idx * 97 + 13)
    pp_idx = rng_pp.permutation(n_tr)
    bc_pp = bc_tr[pp_idx]
    u_pp, s_pp, vt_pp = np.linalg.svd(ac_tr.T @ bc_pp, full_matrices=False)
    r_pp = vt_pp.T @ u_pp.T
    s_pp_val = float(np.sum(s_pp)) / a_frob_sq
    w_pperm = s_pp_val * r_pp
    pred_pperm_te = mu_b[None, :] + ac_te @ w_pperm.T

    # Collect exact Test metrics
    m_id = eval_reconstruction_metrics(pred_id_te, b_te, mu_b)
    m_ms = eval_reconstruction_metrics(pred_ms_te, b_te, mu_b)
    m_proc = eval_reconstruction_metrics(pred_proc_te, b_te, mu_b)
    m_ridge = eval_reconstruction_metrics(pred_ridge_te, b_te, mu_b)
    m_ols = eval_reconstruction_metrics(pred_ols_te, b_te, mu_b)
    m_obl = eval_reconstruction_metrics(pred_obl_te, b_te, mu_b)
    m_sym = eval_reconstruction_metrics(pred_sym_only_te, b_te, mu_b)
    m_skew = eval_reconstruction_metrics(pred_skew_only_te, b_te, mu_b)
    m_lperm = eval_reconstruction_metrics(pred_lperm_te, b_te, mu_b)
    m_pperm = eval_reconstruction_metrics(pred_pperm_te, b_te, mu_b)

    mknn_val = compute_mknn(a_te, b_te, k=min(MKNN_K, max(2, a_te.shape[0] - 2)))

    summary = {
        "layer": int(layer_idx),
        "mknn_test": _norm_f(mknn_val, 6),
        "procrustes_scale_s": _norm_f(s_proc, 6),
        "ridge_best_alpha": _norm_f(best_alpha, 6),
        "ols_over_frob_ratio": _norm_f(ridge_frob / max(proc_frob, 1e-12), 6),
        "raw_ols_over_frob_ratio": _norm_f(ols_frob / max(proc_frob, 1e-12), 6),
        "oblique_cfg": {
            "beta": _norm_f(best_obl_cfg["beta"], 6),
            "rank_k_req": int(best_obl_cfg["rank_k_req"]),
            "rank_k_eff": int(best_obl_cfg["rank_k_eff"]),
            "m_eff": int(best_obl_cfg["m_eff"]),
            "p_obl_opnorm": _norm_f(best_obl_cfg["p_obl_opnorm"], 6),
            "p_obl_asym_frob": _norm_f(best_obl_cfg["p_obl_asym_frob"], 6),
            "projector_regime": best_obl_cfg["projector_regime"],
            "delta_q_skew_frac": _norm_f(skew_frac, 6),
            "delta_q_sym_frac": _norm_f(sym_frac, 6),
            "delta_q_henrici_nn": _norm_f(dq_henrici, 6),
        },
        "test_r2": {
            "identity": _norm_f(m_id["r2"], 6),
            "mean_shift": _norm_f(m_ms["r2"], 6),
            "procrustes_sr": _norm_f(m_proc["r2"], 6),
            "ridge_wlin": _norm_f(m_ridge["r2"], 6),
            "raw_ols": _norm_f(m_ols["r2"], 6),
            "oblique_pobl": _norm_f(m_obl["r2"], 6),
            "oblique_sym_only": _norm_f(m_sym["r2"], 6),
            "oblique_skew_only": _norm_f(m_skew["r2"], 6),
            "random_orth_null": _norm_f(float(np.mean(rand_r2s)), 6),
            "layer_perm_null": _norm_f(m_lperm["r2"], 6),
            "pair_perm_null": _norm_f(m_pperm["r2"], 6),
        },
        "test_nmse": {
            "identity": _norm_f(m_id["nmse"], 6),
            "mean_shift": _norm_f(m_ms["nmse"], 6),
            "procrustes_sr": _norm_f(m_proc["nmse"], 6),
            "ridge_wlin": _norm_f(m_ridge["nmse"], 6),
            "oblique_pobl": _norm_f(m_obl["nmse"], 6),
            "oblique_sym_only": _norm_f(m_sym["nmse"], 6),
            "oblique_skew_only": _norm_f(m_skew["nmse"], 6),
            "random_orth_null": _norm_f(float(np.mean(rand_nmses)), 6),
            "layer_perm_null": _norm_f(m_lperm["nmse"], 6),
            "pair_perm_null": _norm_f(m_pperm["nmse"], 6),
        },
        "test_cos": {
            "identity": _norm_f(m_id["cos_mean"], 6),
            "mean_shift": _norm_f(m_ms["cos_mean"], 6),
            "procrustes_sr": _norm_f(m_proc["cos_mean"], 6),
            "ridge_wlin": _norm_f(m_ridge["cos_mean"], 6),
            "oblique_pobl": _norm_f(m_obl["cos_mean"], 6),
            "oblique_sym_only": _norm_f(m_sym["cos_mean"], 6),
            "oblique_skew_only": _norm_f(m_skew["cos_mean"], 6),
            "random_orth_null": _norm_f(float(np.mean(rand_coss)), 6),
            "layer_perm_null": _norm_f(m_lperm["cos_mean"], 6),
            "pair_perm_null": _norm_f(m_pperm["cos_mean"], 6),
        },
        "oblique_minus_procrustes_r2": _norm_f(m_obl["r2"] - m_proc["r2"], 6),
        "oblique_nmse_rel_reduction": _norm_f((m_proc["nmse"] - m_obl["nmse"]) / max(m_proc["nmse"], 1e-12), 6),
        "ridge_minus_oblique_r2": _norm_f(m_ridge["r2"] - m_obl["r2"], 6),
        "rand0_cos_for_graft_ref": _norm_f(rand0_metrics["cos_mean"], 6),
    }

    operators = {
        "mu_a": mu_a.astype(np.float32),
        "mu_b": mu_b.astype(np.float32),
        "mu_ap": mu_ap.astype(np.float32),
        "w_proc": w_proc.astype(np.float32),
        "w_ridge": best_w_lin.astype(np.float32),
        "w_obl": w_obl.astype(np.float32),
        "w_rand0": w_rand0.astype(np.float32),
        "w_lperm": w_lperm.astype(np.float32),
    }
    return {"summary": summary, "operators": operators}


def analyze_projected_jacobian(j_q: np.ndarray, rank_k: int | None = None) -> dict[str, float]:
    """Compute exact skew ratio, Henrici non-normality, and Real-Schur oblique-vs-orthogonal gap."""
    j64 = np.asarray(j_q, dtype=np.float64)
    r = j64.shape[0]
    require(j64.shape == (r, r) and r >= 2, f"Invalid Jacobian shape: {j64.shape}", "BAD_JAC_SHAPE")
    frob = float(np.linalg.norm(j64, "fro"))
    j_skew = 0.5 * (j64 - j64.T)
    skew_ratio = float(np.linalg.norm(j_skew, "fro")) / (frob + 1e-12)
    comm = j64 @ j64.T - j64.T @ j64
    henrici_nn = float(np.linalg.norm(comm, "fro")) / (frob * frob + 1e-12)
    k = max(1, min(r - 1, rank_k if rank_k is not None else (r // 2)))
    _, _, vt_svd = np.linalg.svd(j64, full_matrices=False)
    v_svd = vt_svd.T
    proj = compute_real_schur_oblique_projector(j64, k)
    if proj.get("ok", False):
        k_eff = int(proj["k_eff"])
        p_obl = proj["p_obl"]
        p_orth = v_svd[:, :k_eff] @ v_svd[:, :k_eff].T
        obl_orth_gap = float(np.linalg.norm(p_obl - p_orth, "fro")) / math.sqrt(float(max(k_eff, 1)))
    else:
        obl_orth_gap = 0.0
    return {
        "frob_norm": frob,
        "skew_ratio": skew_ratio,
        "henrici_nn": henrici_nn,
        "jac_obl_orth_gap": obl_orth_gap,
    }


def compute_layer_jacobian_and_d3(
    layer_mod: nn.Module,
    h_seq_in: torch.Tensor,
    pos_embeds: tuple[torch.Tensor, torch.Tensor],
    probes_q: np.ndarray,
    *,
    n_jac_probes: int = 12,
    n_d3_probes: int = 4,
    delta_rel: float = 0.08,
) -> dict[str, float]:
    """Exact autograd VJP projected Jacobian (D_skew^tan, rho_skew, eta_NN) + SwiGLU order-3 D3 & [J_up, J_gate]."""
    dev = h_seq_in.device
    dt = h_seq_in.dtype
    seq_len = int(h_seq_in.shape[1])
    h_prefix = h_seq_in[:, :-1, :].detach()
    h_last0 = h_seq_in[:, -1:, :].detach()  # [1, 1, H]
    h_last_vec = h_last0[0, 0].detach()
    r = min(n_jac_probes, probes_q.shape[0])
    q_t = torch.from_numpy(probes_q[:r]).to(device=dev, dtype=torch.float32)

    def _layer_delta(v_last: torch.Tensor) -> torch.Tensor:
        seq_cat = torch.cat([h_prefix, v_last.view(1, 1, -1).to(dtype=dt)], dim=1)
        out = layer_mod(seq_cat, position_embeddings=pos_embeds)
        h_out = out[0] if isinstance(out, tuple) else out
        return (h_out[0, -1] - v_last.to(dtype=dt)).float()

    # Exact autograd VJP rows Q J => J_Q = (Q J) Q^T plus full-dim JVP-VJP skew estimate.
    vjp_rows: list[torch.Tensor] = []
    with torch.enable_grad():
        h_var = h_last_vec.clone().float().requires_grad_(True)
        delta_out = _layer_delta(h_var)
        for i in range(r):
            scalar = torch.dot(q_t[i], delta_out)
            g = torch.autograd.grad(scalar, h_var, retain_graph=(i < r - 1))[0].detach().float()
            vjp_rows.append(g)
    vjp_mat = torch.stack(vjp_rows, dim=0)  # [r, H] = Q J
    j_q = (vjp_mat @ q_t.T).cpu().numpy().astype(np.float64)  # [r, r] = Q J Q^T
    j_an = analyze_projected_jacobian(j_q)

    # Exact full-dimensional Hutchinson JVP vs VJP tangent curl D_skew^tan = ||(J - J^T) q|| / sqrt(2*(||Jq||^2 + ||J^Tq||^2)).
    # Uses exact double-reverse (Pearlmutter/Townsend) autograd JVP under MATH SDPA (0 BF16 FD noise, 0 warnings).
    skew_num_sq = 0.0
    j_den_sq = 0.0
    n_hutch = min(4, r)
    with sdpa_kernel(SDPBackend.MATH):
        with torch.enable_grad():
            x_jvp = h_last_vec.clone().float().requires_grad_(True)
            y_jvp = _layer_delta(x_jvp)
            u_jvp = torch.zeros_like(y_jvp, requires_grad=True)
            g_x = torch.autograd.grad(torch.dot(y_jvp, u_jvp), x_jvp, create_graph=True)[0]
            for i in range(n_hutch):
                qi = q_t[i]
                jvp_i = torch.autograd.grad(
                    torch.dot(g_x, qi),
                    u_jvp,
                    retain_graph=(i < n_hutch - 1),
                )[0].detach().float()  # exact J q_i
                vjp_i = vjp_mat[i]     # exact J^T q_i
                diff_i = jvp_i - vjp_i
                skew_num_sq += float((diff_i * diff_i).sum().item())
                j_den_sq += float((jvp_i * jvp_i).sum().item()) + float((vjp_i * vjp_i).sum().item())
    full_d_skew_tan = math.sqrt(skew_num_sq) / max(math.sqrt(2.0 * j_den_sq), 1e-8)

    # Exact SwiGLU order-3 transverse bending D3 + bilinear [J_up, J_gate] commutator at post-attn residual.
    with torch.no_grad():
        attn_in = layer_mod.input_layernorm(h_seq_in)
        attn_out_t = layer_mod.self_attn(attn_in, position_embeddings=pos_embeds, attention_mask=None)
        attn_out = attn_out_t[0] if isinstance(attn_out_t, tuple) else attn_out_t
        h_mid = h_seq_in + attn_out
        x_normed = layer_mod.post_attention_layernorm(h_mid)[0, -1].detach()

    mlp = layer_mod.mlp
    x_norm = max(float(x_normed.float().norm().item()), 1e-4)
    m_d3 = min(n_d3_probes, probes_q.shape[0])
    q_d3 = q_t[:m_d3]

    with torch.no_grad():
        z_g0 = mlp.gate_proj(x_normed).float()
        z_u0 = mlp.up_proj(x_normed).float()
    with torch.enable_grad():
        zg_var = z_g0.clone().requires_grad_(True)
        sg_var = mlp.act_fn(zg_var)
        sg_prime = torch.autograd.grad(sg_var.sum(), zg_var)[0].detach().float()
    sg0 = sg_var.detach().float()
    g_coeff = z_u0 * sg_prime

    def _j_up(v_f32: torch.Tensor) -> torch.Tensor:
        u_v = mlp.up_proj(v_f32.to(dtype=dt)).float()
        return mlp.down_proj((sg0 * u_v).to(dtype=dt)).float()

    def _j_gate(v_f32: torch.Tensor) -> torch.Tensor:
        g_v = mlp.gate_proj(v_f32.to(dtype=dt)).float()
        return mlp.down_proj((g_coeff * g_v).to(dtype=dt)).float()

    def _mlp_eval(x_in: torch.Tensor) -> torch.Tensor:
        zg = mlp.gate_proj(x_in)
        zu = mlp.up_proj(x_in)
        return mlp.down_proj((mlp.act_fn(zg.float()) * zu.float()).to(dtype=dt)).float()

    comm_sq = 0.0
    tot_sq = 0.0
    d3_vals: list[float] = []
    delta = delta_rel * x_norm
    with torch.no_grad():
        y0 = _mlp_eval(x_normed)
        y0_scale = max(float(y0.norm().item()) / (x_norm ** 3), 1e-8)
        for i in range(m_d3):
            qi = q_d3[i]
            ju_jg = _j_up(_j_gate(qi))
            jg_ju = _j_gate(_j_up(qi))
            c_vec = ju_jg - jg_ju
            comm_sq += float((c_vec * c_vec).sum().item())
            tot_sq += float((ju_jg * ju_jg).sum().item()) + float((jg_ju * jg_ju).sum().item())

            dq = (qi * delta).to(dtype=dt)
            f_p2 = _mlp_eval(x_normed + 2.0 * dq)
            f_p1 = _mlp_eval(x_normed + dq)
            f_m1 = _mlp_eval(x_normed - dq)
            f_m2 = _mlp_eval(x_normed - 2.0 * dq)
            d3_vec = (f_p2 - 2.0 * f_p1 + 2.0 * f_m1 - f_m2) / (2.0 * (delta ** 3))
            d3_vals.append(float(d3_vec.norm().item()) / y0_scale)

    gate_up_comm = math.sqrt(comm_sq) / max(math.sqrt(tot_sq), 1e-8)
    d3_bending = float(np.mean(d3_vals)) if d3_vals else 0.0
    return {
        "skew_ratio": float(j_an["skew_ratio"]),
        "full_d_skew_tan": float(full_d_skew_tan),
        "henrici_nn": float(j_an["henrici_nn"]),
        "jac_obl_orth_gap": float(j_an["jac_obl_orth_gap"]),
        "d3_bending": float(d3_bending),
        "gate_up_comm": float(gate_up_comm),
    }


# =============================================================================
# 5. Live GPU Stages (1 Model Per Fresh Worker) & CPU Bridge Fitting
# =============================================================================

def _pad_batch_right(seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    last_pos = torch.empty((bsz,), dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        n = len(s)
        ids[b, :n] = torch.tensor(s, dtype=torch.long, device=device)
        mask[b, :n] = 1
        last_pos[b] = n - 1
    return ids, mask, last_pos


def extract_model_hidden_and_tomo(
    model: nn.Module,
    enc: dict[str, Any],
    items: list[PromptItem],
    tomo_gids: list[int],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
    n_jac_probes: int = 12,
    n_d3_probes: int = 4,
    seed: int = 261500,
) -> dict[str, Any]:
    """Extract all-layer last-token hidden states + clean logits + exact layer-wise tomography."""
    n_items = len(items)
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    all_hidden = np.empty((n_items, n_layers, hidden_size), dtype=np.float32)
    top1_ids = np.empty((n_items,), dtype=np.int64)
    target_logits = np.full((n_items,), 0.0, dtype=np.float64)
    foil_logits = np.full((n_items,), 0.0, dtype=np.float64)
    tokens_processed = 0

    # Register post-layer capture hooks once for batched extraction.
    captured: list[torch.Tensor | None] = [None] * n_layers
    handles: list[Any] = []

    def _make_cap_hook(lidx: int) -> Callable[..., Any]:
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured[lidx] = h.detach()
        return _hook

    for lidx in range(n_layers):
        handles.append(model.model.layers[lidx].register_forward_hook(_make_cap_hook(lidx)))

    try:
        with torch.no_grad():
            for start in range(0, n_items, batch_size):
                end = min(start + batch_size, n_items)
                batch_seqs = enc["input_ids"][start:end]
                tokens_processed += sum(len(s) for s in batch_seqs)
                ids_t, mask_t, last_pos = _pad_batch_right(batch_seqs, pad_id, device)
                out = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                b_idx = torch.arange(end - start, device=device)
                logits_last = out.logits[b_idx, last_pos, :].float()  # [B, V]
                top1_b = torch.argmax(logits_last, dim=-1).cpu().numpy()
                top1_ids[start:end] = top1_b
                for local_i in range(end - start):
                    gid = start + local_i
                    tid = enc["target_ids"][gid]
                    fid = enc["foil_ids"][gid]
                    if tid >= 0:
                        target_logits[gid] = float(logits_last[local_i, tid].item())
                    if fid >= 0:
                        foil_logits[gid] = float(logits_last[local_i, fid].item())
                for lidx in range(n_layers):
                    h_l = captured[lidx]
                    require(h_l is not None, f"Missing capture at layer {lidx}", "MISSING_HOOK_CAPTURE")
                    h_last = h_l[b_idx, last_pos, :].float().cpu().numpy()
                    all_hidden[start:end, lidx, :] = h_last
                    captured[lidx] = None
                del out, logits_last, ids_t, mask_t, last_pos
    finally:
        for hd in handles:
            hd.remove()

    # Exact layer-by-layer tomography on tomo_gids (32 prompts: 16 Factual + 16 IOI).
    probes_q = make_orthonormal_probes(hidden_size, max(n_jac_probes, n_d3_probes), seed)
    layer_accum: list[dict[str, list[float]]] = [
        {
            "skew_ratio": [],
            "full_d_skew_tan": [],
            "henrici_nn": [],
            "jac_obl_orth_gap": [],
            "d3_bending": [],
            "gate_up_comm": [],
        }
        for _ in range(n_layers)
    ]

    for gid in tomo_gids:
        seq = enc["input_ids"][gid]
        tokens_processed += len(seq) * n_layers
        ids_1 = torch.tensor([seq], dtype=torch.long, device=device)
        pos_ids = torch.arange(len(seq), dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            h_cur = model.model.embed_tokens(ids_1)
            pos_embeds = model.model.rotary_emb(h_cur, pos_ids)
        for lidx in range(n_layers):
            layer_mod = model.model.layers[lidx]
            metrics_l = compute_layer_jacobian_and_d3(
                layer_mod,
                h_cur,
                pos_embeds,
                probes_q,
                n_jac_probes=n_jac_probes,
                n_d3_probes=n_d3_probes,
            )
            for mk, mv in metrics_l.items():
                layer_accum[lidx][mk].append(mv)
            with torch.no_grad():
                out_l = layer_mod(h_cur, position_embeddings=pos_embeds)
                h_cur = (out_l[0] if isinstance(out_l, tuple) else out_l).detach()
        del ids_1, pos_ids, h_cur, pos_embeds

    per_layer_tomo: list[dict[str, Any]] = []
    for lidx in range(n_layers):
        row: dict[str, Any] = {"layer": lidx}
        for mk, vals in layer_accum[lidx].items():
            row[mk] = _norm_f(float(np.mean(vals)), 6)
            row[f"{mk}_std"] = _norm_f(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)
        per_layer_tomo.append(row)

    # Summarize clean performance on Test-Factual & Test-IOI
    test_fact_acc: list[float] = []
    test_fact_ld: list[float] = []
    test_ioi_acc: list[float] = []
    test_ioi_ld: list[float] = []
    for gid, it in enumerate(items):
        if it.split == "test" and it.category == "factual":
            ld = float(target_logits[gid] - foil_logits[gid])
            test_fact_ld.append(ld)
            test_fact_acc.append(1.0 if ld > 0.0 else 0.0)
        elif it.split == "test" and it.category == "ioi":
            ld = float(target_logits[gid] - foil_logits[gid])
            test_ioi_ld.append(ld)
            test_ioi_acc.append(1.0 if ld > 0.0 else 0.0)

    unique_prompt_tokens = int(sum(len(s) for s in enc["input_ids"]))
    return {
        "hidden": all_hidden,
        "top1_ids": top1_ids,
        "target_logits": target_logits,
        "foil_logits": foil_logits,
        "per_layer_tomo": per_layer_tomo,
        "tokens_processed": int(tokens_processed),
        "unique_prompt_tokens": unique_prompt_tokens,
        "clean_test_summary": {
            "factual_acc": _norm_f(float(np.mean(test_fact_acc)), 6),
            "factual_mean_logit_diff": _norm_f(float(np.mean(test_fact_ld)), 6),
            "ioi_acc": _norm_f(float(np.mean(test_ioi_acc)), 6),
            "ioi_mean_logit_diff": _norm_f(float(np.mean(test_ioi_ld)), 6),
        },
    }


def run_extract_stage_inproc(arm_dir: Path, variant: str, staging_dir: Path) -> dict[str, Any]:
    """Run live GPU extraction for strictly 1 model (qwen_base OR qwen_inst) in fresh worker."""
    from transformers import AutoTokenizer

    require(variant in ("base", "inst"), f"Invalid variant: {variant}", "BAD_VARIANT")
    anchors = verify_all_anchors(arm_dir)
    repo_dir = "models--Qwen--Qwen2.5-1.5B" if variant == "base" else "models--Qwen--Qwen2.5-1.5B-Instruct"
    snap = _resolve_hf_snapshot(repo_dir)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 151643)

    items, _, corpus_meta = build_disjoint_corpus()
    enc = encode_corpus(tok, items)

    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    t0 = time.perf_counter()

    model = load_qwen2_direct_to_device(snap, dev, dtype=torch.bfloat16)
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    ext = extract_model_hidden_and_tomo(
        model,
        enc,
        items,
        corpus_meta["tomo_gids"],
        pad_id=pad_id,
        device=dev,
        batch_size=32,
        n_jac_probes=12,
        n_d3_probes=4,
        seed=261500 if variant == "base" else 261600,
    )

    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    post_alloc = int(torch.cuda.memory_allocated(dev))
    elapsed_s = time.perf_counter() - t0
    nvml_stats = nvml.stop(
        ext["tokens_processed"],
        token_denom_convention=TOKEN_DENOM_EXTRACT,
        unique_prompt_tokens=ext["unique_prompt_tokens"],
    )
    peak_cpu_rss_gib = read_peak_cpu_rss_gib()
    in_proc_post_mib = query_nvidia_smi_used_mib()

    # Save ephemeral staging tensors strictly outside repository in verified private 0700 dir via O_NOFOLLOW.
    validate_private_staging_dir(staging_dir, create_if_missing=True)
    save_npy_nofollow(staging_dir, f"hidden_{variant}.npy", ext["hidden"])
    save_npy_nofollow(staging_dir, f"top1_{variant}.npy", ext["top1_ids"])
    del ext["hidden"]
    gc.collect()

    return {
        "schema": SCHEMA_EXTRACT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": f"extract_{variant}",
        "model_key": f"qwen_{variant}",
        "model_display": "Qwen2.5-1.5B Base (BF16)" if variant == "base" else "Qwen2.5-1.5B-Instruct (BF16)",
        "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "corpus_meta": corpus_meta,
        "clean_test_summary": ext["clean_test_summary"],
        "per_layer_tomo": ext["per_layer_tomo"],
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_vram_gib": _norm_f(float(peak_vram_bytes) / float(1024 ** 3), 4),
            "peak_cpu_rss_gib": _norm_f(peak_cpu_rss_gib, 4),
            "post_teardown_allocated_bytes": post_alloc,
            "in_proc_post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
            "post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
            "post_teardown_verified_in_parent": False,
        },
        "nvml_telemetry": nvml_stats,
    }


def run_fit_bridges_cpu(arm_dir: Path, staging_dir: Path) -> dict[str, Any]:
    """Pure CPU stage: fit all 28 layers x 2 directions bridges & nulls; save mapped Val/Test states to /tmp."""
    anchors = verify_all_anchors(arm_dir)
    items, swap_pairs, corpus_meta = build_disjoint_corpus()
    t0 = time.perf_counter()

    validate_private_staging_dir(staging_dir, create_if_missing=False)
    h_base = load_npy_nofollow(staging_dir, "hidden_base.npy", mmap_mode="r")  # [N, L, H]
    h_inst = load_npy_nofollow(staging_dir, "hidden_inst.npy", mmap_mode="r")  # [N, L, H]
    n_items, n_layers, hidden_size = h_base.shape
    require(h_inst.shape == h_base.shape and n_items == len(items), "Staged hidden shape mismatch", "BAD_STAGED_SHAPE")

    tr_idx = [i for i, it in enumerate(items) if it.split == "train"]
    va_idx = [i for i, it in enumerate(items) if it.split == "val"]
    te_idx = [i for i, it in enumerate(items) if it.split == "test"]
    sw_src_idx = [sp.src_global_idx for sp in swap_pairs]
    # Val grafting subset: 48 Factual + 32 IOI = 80 Val prompts (excluding general to pick functional layer).
    va_graft_idx = [i for i, it in enumerate(items) if it.split == "val" and it.category in ("factual", "ioi")]
    require(len(va_graft_idx) == 80, f"Expected 80 val graft items, got {len(va_graft_idx)}", "BAD_VAL_GRAFT_N")

    direction_results: dict[str, Any] = {}
    for dname in DIRECTIONS:
        h_a = h_base if dname == "base_to_inst" else h_inst
        h_b = h_inst if dname == "base_to_inst" else h_base
        d_seed = 261700 if dname == "base_to_inst" else 261800

        # Preallocate mapped states for grafting in /tmp/staging_dir:
        # - Val graft states: [2, L, 80, H] for (procrustes_sr, oblique_pobl)
        # - Test Protocol-A states: [7, L, 128, H] for all BRIDGE_METHODS
        # - Test Protocol-B swap donor states: [7, L, 64, H] for all BRIDGE_METHODS
        val_mapped = np.empty((2, n_layers, len(va_graft_idx), hidden_size), dtype=np.float32)
        te_a_mapped = np.empty((len(BRIDGE_METHODS), n_layers, len(te_idx), hidden_size), dtype=np.float32)
        te_b_mapped = np.empty((len(BRIDGE_METHODS), n_layers, len(sw_src_idx), hidden_size), dtype=np.float32)

        per_layer_summaries: list[dict[str, Any]] = []
        for lidx in range(n_layers):
            l_perm = (lidx + (n_layers // 2)) % n_layers
            res = fit_layer_bridges(
                h_a[tr_idx, lidx, :],
                h_b[tr_idx, lidx, :],
                h_a[va_idx, lidx, :],
                h_b[va_idx, lidx, :],
                h_a[te_idx, lidx, :],
                h_b[te_idx, lidx, :],
                h_a[tr_idx, l_perm, :],
                h_a[te_idx, l_perm, :],
                layer_idx=lidx,
                direction_seed=d_seed,
            )
            per_layer_summaries.append(res["summary"])
            ops = res["operators"]
            mu_a = ops["mu_a"]
            mu_b = ops["mu_b"]
            mu_ap = ops["mu_ap"]

            def _apply_all(x_same: np.ndarray, x_perm: np.ndarray) -> dict[str, np.ndarray]:
                xc = x_same - mu_a[None, :]
                xpc = x_perm - mu_ap[None, :]
                return {
                    "identity": x_same.astype(np.float32),
                    "mean_shift": (mu_b[None, :] + xc).astype(np.float32),
                    "procrustes_sr": (mu_b[None, :] + xc @ ops["w_proc"].T).astype(np.float32),
                    "ridge_wlin": (mu_b[None, :] + xc @ ops["w_ridge"].T).astype(np.float32),
                    "oblique_pobl": (mu_b[None, :] + xc @ ops["w_obl"].T).astype(np.float32),
                    "random_orth_null": (mu_b[None, :] + xc @ ops["w_rand0"].T).astype(np.float32),
                    "layer_perm_null": (mu_b[None, :] + xpc @ ops["w_lperm"].T).astype(np.float32),
                }

            va_maps = _apply_all(h_a[va_graft_idx, lidx, :], h_a[va_graft_idx, l_perm, :])
            val_mapped[0, lidx] = va_maps["procrustes_sr"]
            val_mapped[1, lidx] = va_maps["oblique_pobl"]

            te_a_maps = _apply_all(h_a[te_idx, lidx, :], h_a[te_idx, l_perm, :])
            te_b_maps = _apply_all(h_a[sw_src_idx, lidx, :], h_a[sw_src_idx, l_perm, :])
            for m_i, mname in enumerate(BRIDGE_METHODS):
                te_a_mapped[m_i, lidx] = te_a_maps[mname]
                te_b_mapped[m_i, lidx] = te_b_maps[mname]

        save_npy_nofollow(staging_dir, f"val_mapped_{dname}.npy", val_mapped)
        save_npy_nofollow(staging_dir, f"test_a_mapped_{dname}.npy", te_a_mapped)
        save_npy_nofollow(staging_dir, f"test_b_mapped_{dname}.npy", te_b_mapped)
        del val_mapped, te_a_mapped, te_b_mapped
        gc.collect()

        direction_results[dname] = {
            "per_layer": per_layer_summaries,
        }

    elapsed_s = time.perf_counter() - t0
    peak_cpu_rss_gib = read_peak_cpu_rss_gib()
    receipt = {
        "schema": SCHEMA_BRIDGES,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": "fit_bridges_cpu",
        "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "corpus_meta": corpus_meta,
        "directions": direction_results,
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_cpu_rss_gib": _norm_f(peak_cpu_rss_gib, 4),
        },
    }
    atomic_write_text_nofollow(arm_dir / "metrics_fit_bridges_cpu.json", dumps_canonical_json(receipt))
    return receipt


def evaluate_grafting_on_model(
    model: nn.Module,
    enc: dict[str, Any],
    items: list[PromptItem],
    swap_pairs: list[SwapPairSpec],
    *,
    donor_top1_all: np.ndarray,
    recipient_swap_src_hidden: np.ndarray,
    val_mapped: np.ndarray,       # [2, L, 80, H]
    test_a_mapped: np.ndarray,    # [7, L, 128, H]
    test_b_mapped: np.ndarray,    # [7, L, 64, H]
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate zero-shot cross-model hidden-state grafting across ALL layers (Val selection + Test A & B)."""
    n_layers = int(model.config.num_hidden_layers)
    va_graft_idx = [i for i, it in enumerate(items) if it.split == "val" and it.category in ("factual", "ioi")]
    te_idx = [i for i, it in enumerate(items) if it.split == "test"]
    sw_tgt_idx = [sp.tgt_global_idx for sp in swap_pairs]
    sw_src_idx = [sp.src_global_idx for sp in swap_pairs]
    tokens_processed = 0

    def _eval_batch_pass(
        gids: list[int],
        *,
        graft_layer: int | None = None,
        graft_vecs: np.ndarray | None = None,
        clean_logp_gpu: torch.Tensor | None = None,
        clean_p_gpu: torch.Tensor | None = None,
        target_ids_sel: list[int] | None = None,
        foil_ids_sel: list[int] | None = None,
        return_logp_gpu: bool = False,
    ) -> dict[str, Any]:
        """Run batched forward pass on device, computing exact full-vocab KL & target/foil logits on GPU (0 large CPU allocs)."""
        nonlocal tokens_processed
        n = len(gids)
        top1_out = np.empty((n,), dtype=np.int64)
        kl_out = np.zeros((n,), dtype=np.float64)
        tgt_out = np.zeros((n,), dtype=np.float64)
        foil_out = np.zeros((n,), dtype=np.float64)
        logp_chunks: list[torch.Tensor] = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sub_gids = gids[start:end]
            seqs = [enc["input_ids"][g] for g in sub_gids]
            tokens_processed += sum(len(s) for s in seqs)
            ids_t, mask_t, last_pos = _pad_batch_right(seqs, pad_id, device)
            b_idx = torch.arange(end - start, device=device)
            hook_handle = None
            if graft_layer is not None and graft_vecs is not None:
                gv_t = torch.from_numpy(graft_vecs[start:end]).to(device=device, dtype=model.model.embed_tokens.weight.dtype)

                def _graft_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[b_idx, last_pos, :] = gv_t
                        return (h,) + out[1:]
                    h = out.clone()
                    h[b_idx, last_pos, :] = gv_t
                    return h

                hook_handle = model.model.layers[graft_layer].register_forward_hook(_graft_hook)
            try:
                with torch.no_grad():
                    res = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                    logits_b = res.logits[b_idx, last_pos, :].float()  # [B, V] on GPU
                    del res
                    top1_out[start:end] = torch.argmax(logits_b, dim=-1).cpu().numpy()
                    if target_ids_sel is not None:
                        for li in range(end - start):
                            tid = target_ids_sel[start + li]
                            if tid >= 0:
                                tgt_out[start + li] = float(logits_b[li, tid].item())
                    if foil_ids_sel is not None:
                        for li in range(end - start):
                            fid = foil_ids_sel[start + li]
                            if fid >= 0:
                                foil_out[start + li] = float(logits_b[li, fid].item())
                    if return_logp_gpu:
                        logp_chunks.append(F.log_softmax(logits_b, dim=-1))
                    elif clean_logp_gpu is not None and clean_p_gpu is not None:
                        logp_g = F.log_softmax(logits_b, dim=-1)
                        kl_b = torch.sum(clean_p_gpu[start:end] * (clean_logp_gpu[start:end] - logp_g), dim=-1)
                        kl_out[start:end] = np.maximum(kl_b.cpu().numpy().astype(np.float64), 0.0)
                        del logp_g, kl_b
                    del logits_b
            finally:
                if hook_handle is not None:
                    hook_handle.remove()
            del ids_t, mask_t, last_pos
        res_dict: dict[str, Any] = {
            "top1": top1_out,
            "kl": kl_out,
            "target_logits": tgt_out,
            "foil_logits": foil_out,
        }
        if return_logp_gpu:
            res_dict["logp_gpu"] = torch.cat(logp_chunks, dim=0)
        return res_dict

    # 1. Clean recipient baseline on Val (exact full-vocab logp on GPU -> 0 CPU RAM spike!).
    va_clean_tids = [enc["target_ids"][g] for g in va_graft_idx]
    va_clean_fids = [enc["foil_ids"][g] for g in va_graft_idx]
    va_clean = _eval_batch_pass(va_graft_idx, target_ids_sel=va_clean_tids, foil_ids_sel=va_clean_fids, return_logp_gpu=True)
    va_logp_clean = va_clean["logp_gpu"]
    va_p_clean = torch.exp(va_logp_clean)
    del va_clean

    # 2. Val-only layer sweep (selects best grafting layer l_val* strictly without touching Test!).
    val_layer_scores: list[dict[str, Any]] = []
    for lidx in range(n_layers):
        row_v: dict[str, Any] = {"layer": lidx}
        for vi, mname in enumerate(("procrustes_sr", "oblique_pobl")):
            ev_v = _eval_batch_pass(
                va_graft_idx,
                graft_layer=lidx,
                graft_vecs=val_mapped[vi, lidx],
                clean_logp_gpu=va_logp_clean,
                clean_p_gpu=va_p_clean,
                target_ids_sel=va_clean_tids,
                foil_ids_sel=va_clean_fids,
            )
            accs = (ev_v["target_logits"] > ev_v["foil_logits"]).astype(np.float64)
            row_v[f"{mname}_val_kl"] = _norm_f(float(np.mean(ev_v["kl"])), 6)
            row_v[f"{mname}_val_acc"] = _norm_f(float(np.mean(accs)), 6)
        val_layer_scores.append(row_v)
    del va_logp_clean, va_p_clean
    if device.type == "cuda":
        torch.cuda.empty_cache()

    te_tids = [enc["target_ids"][g] for g in te_idx]
    te_fids = [enc["foil_ids"][g] for g in te_idx]
    te_cats = [items[g].category for g in te_idx]
    te_clean = _eval_batch_pass(te_idx, target_ids_sel=te_tids, foil_ids_sel=te_fids, return_logp_gpu=True)
    te_logp_clean = te_clean["logp_gpu"]
    te_p_clean = torch.exp(te_logp_clean)
    te_rec_top1 = te_clean["top1"]
    te_donor_top1 = donor_top1_all[te_idx]
    te_clean_ld = te_clean["target_logits"] - te_clean["foil_logits"]
    del te_clean

    sw_src_tids = [enc["target_ids"][g] for g in sw_src_idx]
    sw_tgt_tids = [enc["target_ids"][g] for g in sw_tgt_idx]
    sw_kinds = [sp.kind for sp in swap_pairs]

    # Select Val-optimal functional grafting layer in functional band [5, 22] strictly from Val.
    best_val_layer = FUNC_LAYER_START
    best_val_obj = -1e9
    for row_v in val_layer_scores:
        li = int(row_v["layer"])
        if FUNC_LAYER_START <= li <= FUNC_LAYER_END:
            avg_acc = 0.5 * (row_v["procrustes_sr_val_acc"] + row_v["oblique_pobl_val_acc"])
            avg_kl = 0.5 * (row_v["procrustes_sr_val_kl"] + row_v["oblique_pobl_val_kl"])
            obj = avg_acc - VAL_LAYER_KL_WEIGHT * avg_kl
            if obj > best_val_obj:
                best_val_obj = obj
                best_val_layer = li

    # 3. Held-out Test Protocol A & Protocol B across ALL 28 layers!
    per_layer_graft: list[dict[str, Any]] = []
    per_prompt_val_layer_kl: dict[str, list[float]] = {}
    per_prompt_val_layer_swap_top1: dict[str, list[int]] = {}
    per_prompt_mid_kl_accum: dict[str, np.ndarray] = {
        m: np.zeros((len(te_idx),), dtype=np.float64) for m in BRIDGE_METHODS
    }
    per_prompt_mid_rec_accum: dict[str, np.ndarray] = {
        m: np.zeros((len(te_idx),), dtype=np.float64) for m in BRIDGE_METHODS
    }
    n_mid_layers = FUNC_LAYER_END - FUNC_LAYER_START + 1

    for lidx in range(n_layers):
        # Recipient self-swap ceiling on Protocol B at layer lidx
        self_vecs = recipient_swap_src_hidden[:, lidx, :]
        ev_self = _eval_batch_pass(
            sw_tgt_idx,
            graft_layer=lidx,
            graft_vecs=self_vecs,
            target_ids_sel=sw_src_tids,
            foil_ids_sel=sw_tgt_tids,
        )
        self_top1 = ev_self["top1"]
        sf_t1, sf_pw, si_t1, si_pw = [], [], [], []
        for i in range(len(swap_pairs)):
            is_t1 = 1.0 if int(self_top1[i]) == sw_src_tids[i] else 0.0
            is_pw = 1.0 if float(ev_self["target_logits"][i]) > float(ev_self["foil_logits"][i]) else 0.0
            if sw_kinds[i] == "factual":
                sf_t1.append(is_t1)
                sf_pw.append(is_pw)
            else:
                si_t1.append(is_t1)
                si_pw.append(is_pw)
        self_swap_stats = {
            "factual_swap_top1": _norm_f(float(np.mean(sf_t1)), 6),
            "factual_swap_pairwise": _norm_f(float(np.mean(sf_pw)), 6),
            "ioi_swap_top1": _norm_f(float(np.mean(si_t1)), 6),
            "ioi_swap_pairwise": _norm_f(float(np.mean(si_pw)), 6),
            "combined_swap_top1": _norm_f(float(np.mean(sf_t1 + si_t1)), 6),
        }

        methods_l: dict[str, Any] = {}
        for m_i, mname in enumerate(BRIDGE_METHODS):
            # Protocol A: Same-Prompt Continuity
            ev_a = _eval_batch_pass(
                te_idx,
                graft_layer=lidx,
                graft_vecs=test_a_mapped[m_i, lidx],
                clean_logp_gpu=te_logp_clean,
                clean_p_gpu=te_p_clean,
                target_ids_sel=te_tids,
                foil_ids_sel=te_fids,
            )
            kls_a = ev_a["kl"]
            top1_a = ev_a["top1"]
            agree_rec = (top1_a == te_rec_top1).astype(np.float64)
            agree_don = (top1_a == te_donor_top1).astype(np.float64)

            fact_acc, fact_rec, ioi_acc, ioi_rec = [], [], [], []
            for i in range(len(te_idx)):
                if te_cats[i] in ("factual", "ioi"):
                    ld_g = float(ev_a["target_logits"][i] - ev_a["foil_logits"][i])
                    acc_g = 1.0 if ld_g > 0.0 else 0.0
                    base_ld = max(float(te_clean_ld[i]), 0.5)
                    ratio_clipped = min(max(ld_g / base_ld, 0.0), 1.0)
                    if te_cats[i] == "factual":
                        fact_acc.append(acc_g)
                        fact_rec.append(ratio_clipped)
                    else:
                        ioi_acc.append(acc_g)
                        ioi_rec.append(ratio_clipped)

            # Protocol B: Counterfactual Plato's Key Fact & IOI Swap
            ev_b = _eval_batch_pass(
                sw_tgt_idx,
                graft_layer=lidx,
                graft_vecs=test_b_mapped[m_i, lidx],
                target_ids_sel=sw_src_tids,
                foil_ids_sel=sw_tgt_tids,
            )
            top1_b = ev_b["top1"]
            bf_t1, bf_pw, bi_t1, bi_pw = [], [], [], []
            swap_t1_all: list[int] = []
            for i in range(len(swap_pairs)):
                is_t1 = 1 if int(top1_b[i]) == sw_src_tids[i] else 0
                is_pw = 1.0 if float(ev_b["target_logits"][i]) > float(ev_b["foil_logits"][i]) else 0.0
                swap_t1_all.append(is_t1)
                if sw_kinds[i] == "factual":
                    bf_t1.append(float(is_t1))
                    bf_pw.append(is_pw)
                else:
                    bi_t1.append(float(is_t1))
                    bi_pw.append(is_pw)

            methods_l[mname] = {
                "heldout_kl_mean": _norm_f(float(np.mean(kls_a)), 6),
                "heldout_kl_median": _norm_f(float(np.median(kls_a)), 6),
                "top1_agree_recipient": _norm_f(float(np.mean(agree_rec)), 6),
                "top1_agree_donor": _norm_f(float(np.mean(agree_don)), 6),
                "factual_clean_acc": _norm_f(float(np.mean(fact_acc)), 6),
                "factual_clean_ld_rec": _norm_f(float(np.mean(fact_rec)), 6),
                "ioi_clean_acc": _norm_f(float(np.mean(ioi_acc)), 6),
                "ioi_clean_ld_rec": _norm_f(float(np.mean(ioi_rec)), 6),
                "combined_clean_acc": _norm_f(float(np.mean(fact_acc + ioi_acc)), 6),
                "factual_swap_top1": _norm_f(float(np.mean(bf_t1)), 6),
                "factual_swap_pairwise": _norm_f(float(np.mean(bf_pw)), 6),
                "ioi_swap_top1": _norm_f(float(np.mean(bi_t1)), 6),
                "ioi_swap_pairwise": _norm_f(float(np.mean(bi_pw)), 6),
                "combined_swap_top1": _norm_f(float(np.mean(bf_t1 + bi_t1)), 6),
                "combined_swap_pairwise": _norm_f(float(np.mean(bf_pw + bi_pw)), 6),
            }
            if lidx == best_val_layer:
                per_prompt_val_layer_kl[mname] = [_norm_f(float(x), 6) for x in kls_a]
                per_prompt_val_layer_swap_top1[mname] = swap_t1_all
            if FUNC_LAYER_START <= lidx <= FUNC_LAYER_END:
                per_prompt_mid_kl_accum[mname] += kls_a / float(n_mid_layers)
                per_prompt_mid_rec_accum[mname] += agree_rec / float(n_mid_layers)

        per_layer_graft.append({
            "layer": lidx,
            "self_swap": self_swap_stats,
            "methods": methods_l,
        })

    del te_logp_clean, te_p_clean
    if device.type == "cuda":
        torch.cuda.empty_cache()

    unique_graft_gids = sorted(set(va_graft_idx) | set(te_idx) | set(sw_tgt_idx))
    unique_prompt_tokens = int(sum(len(enc["input_ids"][g]) for g in unique_graft_gids))
    return {
        "val_selected_layer": int(best_val_layer),
        "val_layer_scores": val_layer_scores,
        "per_layer_graft": per_layer_graft,
        "per_prompt_val_layer_kl": per_prompt_val_layer_kl,
        "per_prompt_val_layer_swap_top1": per_prompt_val_layer_swap_top1,
        "per_prompt_mid_kl": {m: [_norm_f(float(x), 6) for x in arr] for m, arr in per_prompt_mid_kl_accum.items()},
        "per_prompt_mid_top1": {m: [_norm_f(float(x), 6) for x in arr] for m, arr in per_prompt_mid_rec_accum.items()},
        "tokens_processed": int(tokens_processed),
        "unique_prompt_tokens": unique_prompt_tokens,
    }


def run_graft_stage_inproc(arm_dir: Path, direction: str, staging_dir: Path) -> dict[str, Any]:
    """Run live GPU zero-shot grafting in a fresh worker loading ONLY the recipient model."""
    from transformers import AutoTokenizer

    require(direction in DIRECTIONS, f"Invalid direction: {direction}", "BAD_DIRECTION")
    anchors = verify_all_anchors(arm_dir)
    donor_var = "base" if direction == "base_to_inst" else "inst"
    rec_var = "inst" if direction == "base_to_inst" else "base"
    repo_dir = "models--Qwen--Qwen2.5-1.5B-Instruct" if rec_var == "inst" else "models--Qwen--Qwen2.5-1.5B"

    snap = _resolve_hf_snapshot(repo_dir)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 151643)

    items, swap_pairs, corpus_meta = build_disjoint_corpus()
    enc = encode_corpus(tok, items)

    # Load ONLY compact staged slices from verified private 0700 dir via O_NOFOLLOW (< 180 MiB RSS).
    validate_private_staging_dir(staging_dir, create_if_missing=False)
    donor_top1_all = load_npy_nofollow(staging_dir, f"top1_{donor_var}.npy")
    sw_src_idx_list = [sp.src_global_idx for sp in swap_pairs]
    rec_hidden_mm = load_npy_nofollow(staging_dir, f"hidden_{rec_var}.npy", mmap_mode="r")
    rec_swap_src_hidden = np.array(rec_hidden_mm[sw_src_idx_list], dtype=np.float32)  # [64, L, H] = 11 MB!
    del rec_hidden_mm
    val_mapped = load_npy_nofollow(staging_dir, f"val_mapped_{direction}.npy")
    te_a_mapped = load_npy_nofollow(staging_dir, f"test_a_mapped_{direction}.npy")
    te_b_mapped = load_npy_nofollow(staging_dir, f"test_b_mapped_{direction}.npy")

    dev = init_cuda_safe(0)
    nvml = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml.start()
    t0 = time.perf_counter()

    model = load_qwen2_direct_to_device(snap, dev, dtype=torch.bfloat16)
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    graft_res = evaluate_grafting_on_model(
        model,
        enc,
        items,
        swap_pairs,
        donor_top1_all=donor_top1_all,
        recipient_swap_src_hidden=rec_swap_src_hidden,
        val_mapped=val_mapped,
        test_a_mapped=te_a_mapped,
        test_b_mapped=te_b_mapped,
        pad_id=pad_id,
        device=dev,
        batch_size=32,
    )

    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev))
    del model, rec_swap_src_hidden, val_mapped, te_a_mapped, te_b_mapped
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    post_alloc = int(torch.cuda.memory_allocated(dev))
    elapsed_s = time.perf_counter() - t0
    nvml_stats = nvml.stop(
        graft_res["tokens_processed"],
        token_denom_convention=TOKEN_DENOM_GRAFT,
        unique_prompt_tokens=graft_res["unique_prompt_tokens"],
    )
    peak_cpu_rss_gib = read_peak_cpu_rss_gib()
    in_proc_post_mib = query_nvidia_smi_used_mib()

    return {
        "schema": SCHEMA_GRAFT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "stage": f"graft_{direction}",
        "direction": direction,
        "donor_model": f"qwen_{donor_var}",
        "recipient_model": f"qwen_{rec_var}",
        "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "corpus_meta": corpus_meta,
        "val_selected_layer": graft_res["val_selected_layer"],
        "val_layer_scores": graft_res["val_layer_scores"],
        "per_layer_graft": graft_res["per_layer_graft"],
        "per_prompt_val_layer_kl": graft_res["per_prompt_val_layer_kl"],
        "per_prompt_val_layer_swap_top1": graft_res["per_prompt_val_layer_swap_top1"],
        "per_prompt_mid_kl": graft_res["per_prompt_mid_kl"],
        "per_prompt_mid_top1": graft_res["per_prompt_mid_top1"],
        "runtime": {
            "elapsed_s": _norm_f(elapsed_s, 3),
            "peak_vram_gib": _norm_f(float(peak_vram_bytes) / float(1024 ** 3), 4),
            "peak_cpu_rss_gib": _norm_f(peak_cpu_rss_gib, 4),
            "post_teardown_allocated_bytes": post_alloc,
            "in_proc_post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
            "post_teardown_nvidia_smi_mib": _norm_f(max(in_proc_post_mib, 0.0), 2),
            "post_teardown_verified_in_parent": False,
        },
        "nvml_telemetry": nvml_stats,
    }


def _run_gpu_stage_via_isolated_worker(arm_dir: Path, stage: str, staging_dir: Path) -> dict[str, Any]:
    """Run a GPU stage inside a fresh OS worker process, then verify nvidia-smi < 50 MiB in CUDA-free parent."""
    env_w = os.environ.copy()
    if _ORIG_CUDA_VISIBLE_DEVICES is None:
        env_w.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env_w["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE_DEVICES
    env_w["HF_HUB_OFFLINE"] = "1"
    env_w["PYTHONDONTWRITEBYTECODE"] = "1"

    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "--run-stage",
        stage,
        "--staging-dir",
        str(staging_dir),
        "--_worker-inproc",
    ]
    res = subprocess.run(cmd, env=env_w, capture_output=True, text=True, check=False)
    require(
        res.returncode == 0,
        f"GPU worker failed for {stage} (rc={res.returncode}): {res.stderr[-700:] or res.stdout[-700:]}",
        "WORKER_FAILED",
    )

    post_exit_mib = query_nvidia_smi_used_mib()
    for _ in range(8):
        if 0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB:
            break
        time.sleep(0.25)
        post_exit_mib = query_nvidia_smi_used_mib()

    rpath = arm_dir / f"metrics_{stage}.json"
    receipt = loads_strict_json(read_regular_bytes_nofollow(rpath).decode("utf-8"))
    receipt["runtime"]["post_teardown_nvidia_smi_mib"] = _norm_f(max(post_exit_mib, 0.0), 2)
    receipt["runtime"]["post_teardown_verified_in_parent"] = True
    atomic_write_text_nofollow(rpath, dumps_canonical_json(receipt))

    require(
        0.0 <= post_exit_mib < POST_EXIT_VRAM_CAP_MIB,
        f"Post-exit GPU VRAM >= {POST_EXIT_VRAM_CAP_MIB} MiB after {stage}: {post_exit_mib} MiB",
        "POST_EXIT_VRAM_HIGH",
    )
    return {
        "stage": stage,
        "receipt_file": rpath.name,
        "receipt_sha256": sha256_file(rpath),
        "runtime": receipt["runtime"],
        "nvml_telemetry": receipt["nvml_telemetry"],
    }


# =============================================================================
# 6. Verdict Derivation (`G1..G4`) & Deterministic Report Renderer
# =============================================================================

def _validate_gpu_receipt_engineering(stage: str, rec: dict[str, Any], expected_prereg_sha: str) -> dict[str, Any]:
    """Fail-closed validation of runtime, VRAM, CPU RSS, teardown, and NVML telemetry."""
    require(rec.get("prereg_arm3b_sha256") == expected_prereg_sha, f"Receipt prereg SHA mismatch in {stage}", "RECEIPT_PREREG_MISMATCH")
    rt = rec["runtime"]
    nv = rec["nvml_telemetry"]
    vram_ok = _is_real_num(rt["peak_vram_gib"]) and 0.5 < float(rt["peak_vram_gib"]) <= PEAK_VRAM_CAP_GIB
    rss_ok = _is_real_num(rt["peak_cpu_rss_gib"]) and 0.0 < float(rt["peak_cpu_rss_gib"]) < PEAK_CPU_RSS_CAP_GIB
    alloc_ok = _is_real_int(rt["post_teardown_allocated_bytes"]) and rt["post_teardown_allocated_bytes"] == 0
    parent_ok = (
        type(rt["post_teardown_verified_in_parent"]) is bool
        and rt["post_teardown_verified_in_parent"] is True
        and _is_real_num(rt["post_teardown_nvidia_smi_mib"])
        and 0.0 <= float(rt["post_teardown_nvidia_smi_mib"]) < POST_EXIT_VRAM_CAP_MIB
    )
    thr_hex = str(nv.get("nvml_throttle_reasons_mask_hex", "0x0"))
    try:
        thr_val = int(thr_hex, 16)
    except ValueError:
        thr_val = -1
    doc_thr_bits = (thr_val & DOCUMENTED_NVML_THROTTLE_MASK) if thr_val >= 0 else 0
    undoc_laptop_bits = (thr_val & OBSERVED_UNDOCUMENTED_LAPTOP_NVML_MASK) if thr_val >= 0 else 0
    undoc_flagged = bool(thr_val >= 0 and (thr_val & ~DOCUMENTED_NVML_THROTTLE_MASK) != 0)
    stage_token_denom_scope = TOKEN_DENOM_EXTRACT if stage.startswith("extract_") else TOKEN_DENOM_GRAFT
    nvml_ok = (
        type(nv.get("telemetry_complete")) is bool
        and nv["telemetry_complete"] is True
        and _is_real_int(nv.get("nvml_poll_ok_cnt"))
        and nv["nvml_poll_ok_cnt"] >= 10
        and _is_real_int(nv.get("nvml_poll_fail_cnt"))
        and nv["nvml_poll_fail_cnt"] == 0
        and _is_real_int(nv.get("nvml_throttle_ok_cnt"))
        and nv["nvml_throttle_ok_cnt"] >= 10
        and _is_real_int(nv.get("nvml_throttle_fail_cnt"))
        and nv["nvml_throttle_fail_cnt"] == 0
        and thr_val >= 0
        and (thr_val & ~KNOWN_NVML_THROTTLE_MASK) == 0
        and _is_real_num(nv.get("nvml_avg_power_w"))
        and 1.0 <= float(nv["nvml_avg_power_w"]) <= 600.0
        and _is_real_num(nv.get("nvml_temp_mean_c"))
        and _is_real_num(nv.get("nvml_temp_peak_c"))
        and 0.0 < float(nv["nvml_temp_mean_c"]) <= float(nv["nvml_temp_peak_c"]) <= 115.0
        and _is_real_num(nv.get("duration_s"))
        and 0.0 < float(nv["duration_s"]) <= 86400.0
        and nv.get("energy_control_tag") == ENERGY_CONTROL_TAG
        and nv.get("energy_disclaimer") == ENERGY_DISCLAIMER
        and _is_real_int(nv.get("tokens_processed"))
        and nv["tokens_processed"] > 0
    )
    return {
        "stage": stage,
        "vram_ok": vram_ok,
        "rss_ok": rss_ok,
        "alloc_ok": alloc_ok,
        "parent_teardown_ok": parent_ok,
        "nvml_ok": nvml_ok,
        "all_ok": bool(vram_ok and rss_ok and alloc_ok and parent_ok and nvml_ok),
        "peak_vram_gib": _norm_f(float(rt["peak_vram_gib"]), 4),
        "peak_cpu_rss_gib": _norm_f(float(rt["peak_cpu_rss_gib"]), 4),
        "post_alloc_bytes": int(rt["post_teardown_allocated_bytes"]),
        "post_exit_mib": _norm_f(float(rt["post_teardown_nvidia_smi_mib"]), 2),
        "elapsed_s": _norm_f(float(rt["elapsed_s"]), 3),
        "avg_w": _norm_f(float(nv["nvml_avg_power_w"]), 3),
        "energy_wh": _norm_f(float(nv["energy_wh_run"]), 6),
        "j_per_tok": _norm_f(float(nv["energy_j_per_tok"]), 6),
        "tokens_processed": int(nv["tokens_processed"]),
        "receipt_token_denom_convention": str(nv.get("token_denom_convention", TOKEN_DENOM_CONVENTION)),
        "stage_token_denom_scope": stage_token_denom_scope,
        "temp_peak_c": _norm_f(float(nv["nvml_temp_peak_c"]), 2),
        "throttle_mask_hex": thr_hex,
        "throttle_documented_bits_hex": hex(doc_thr_bits),
        "throttle_undocumented_laptop_bits_hex": hex(undoc_laptop_bits),
        "throttle_undocumented_bit_flagged": undoc_flagged,
        "throttle_nonidle_samples": int(nv.get("nvml_throttle_nonidle_samples", 0)),
    }


def derive_verdict_from_receipts(
    arm_dir: Path,
    receipts: dict[str, dict[str, Any]],
    *,
    anchors: dict[str, Any],
    hygiene: dict[str, Any],
    arm3_base_tomo: list[dict[str, Any]],
    arm3_inst_tomo: list[dict[str, Any]],
    script_sha256: str,
    staging_cleaned: bool,
) -> dict[str, Any]:
    """Programmatically derive all 4 preregistered kill gates (G1..G4) from raw JSON receipts."""
    ext_base = receipts["extract_base"]
    ext_inst = receipts["extract_inst"]
    bridges = receipts["fit_bridges_cpu"]
    graft_b2i = receipts["graft_base_to_inst"]
    graft_i2b = receipts["graft_inst_to_base"]
    graft_map = {"base_to_inst": graft_b2i, "inst_to_base": graft_i2b}

    n_layers = int(ext_base["num_layers"])
    require(n_layers == 28, f"Expected 28 Qwen layers, got {n_layers}", "BAD_NUM_LAYERS")
    require(int(ext_inst["num_layers"]) == n_layers, "Base/Inst layer count mismatch", "LAYER_MISMATCH")

    # -------------------------------------------------------------------------
    # G1_GEOMETRIC_BRIDGE: Held-Out Geometric Bridge & Oblique-vs-Procrustes Separation
    # -------------------------------------------------------------------------
    kg1_dirs: dict[str, Any] = {}
    null_sep_all_ok = True
    obl_beats_proc_all_ok = True

    for dname in DIRECTIONS:
        pl = bridges["directions"][dname]["per_layer"]
        require(len(pl) == n_layers, f"Bridge layer count mismatch in {dname}", "BAD_BRIDGE_LAYERS")
        mid = [r for r in pl if FUNC_LAYER_START <= int(r["layer"]) <= FUNC_LAYER_END]

        # (1a) Real-vs-Null validity on functional middle layers [5, 22]
        raw_null_ps: list[float] = []
        raw_null_hac_ps: list[float] = []
        null_keys: list[tuple[str, str, str]] = []
        null_checks: dict[str, Any] = {}
        for mname in LEARNED_BRIDGES:
            for null_name in ("random_orth_null", "layer_perm_null", "pair_perm_null"):
                for metric_key in ("test_r2", "test_cos"):
                    va = [float(r[metric_key][mname]) for r in mid]
                    vb = [float(r[metric_key][null_name]) for r in mid]
                    cd = paired_cohens_d(va, vb)
                    pv = paired_ttest_p_onesided(va, vb)
                    nw_null = newey_west_bartlett_onesided(va, vb)
                    raw_null_ps.append(pv)
                    raw_null_hac_ps.append(nw_null["p_hac"])
                    null_keys.append((mname, null_name, metric_key))
                    null_checks[f"{mname}_vs_{null_name}_{metric_key}"] = {
                        "mean_bridge": _norm_f(float(np.mean(va)), 6),
                        "mean_null": _norm_f(float(np.mean(vb)), 6),
                        "cohens_d": _norm_f(cd, 4) if cd is not None else None,
                        "raw_p": _norm_p(pv),
                        "nw_hac_raw_p": _norm_p(nw_null["p_hac"]),
                        "ac1_lag1": _norm_f(nw_null["ac1_lag1"], 4),
                        "n_eff": _norm_f(nw_null["n_eff"], 4),
                    }
        holm_null_ps = holm_bonferroni(raw_null_ps)
        holm_null_hac_ps = holm_bonferroni(raw_null_hac_ps)
        dir_null_ok = True
        for (mname, null_name, metric_key), hp, hp_hac in zip(null_keys, holm_null_ps, holm_null_hac_ps):
            ck = null_checks[f"{mname}_vs_{null_name}_{metric_key}"]
            ck["holm_p"] = _norm_p(hp)
            ck["nw_hac_holm_p"] = _norm_p(hp_hac)
            d_val = ck["cohens_d"]
            ok_item = (
                ck["mean_bridge"] > ck["mean_null"]
                and (d_val is None or d_val >= KG1_NULL_COHEN_D_MIN)
                and hp < KG1_NULL_HOLM_P_MAX
                and hp_hac < KG1_NULL_HOLM_P_MAX
            )
            ck["pass"] = ok_item
            if not ok_item:
                dir_null_ok = False

        # (1b) Oblique vs. Procrustes across all 28 layers (raw i.i.d. + autocorrelation-adjusted HAC & CBB/MBB!)
        r2_obl = [float(r["test_r2"]["oblique_pobl"]) for r in pl]
        r2_proc = [float(r["test_r2"]["procrustes_sr"]) for r in pl]
        r2_ridge = [float(r["test_r2"]["ridge_wlin"]) for r in pl]
        r2_id = [float(r["test_r2"]["identity"]) for r in pl]
        r2_sym = [float(r["test_r2"]["oblique_sym_only"]) for r in pl]
        r2_skew = [float(r["test_r2"]["oblique_skew_only"]) for r in pl]
        nmse_obl = [float(r["test_nmse"]["oblique_pobl"]) for r in pl]
        nmse_proc = [float(r["test_nmse"]["procrustes_sr"]) for r in pl]
        nmse_rel_per_layer = [
            (nmse_proc[l] - nmse_obl[l]) / max(nmse_proc[l], 1e-12)
            for l in range(n_layers)
        ]

        r2_gain_mean = float(np.mean(r2_obl)) - float(np.mean(r2_proc))
        nmse_rel_red_of_means = (float(np.mean(nmse_proc)) - float(np.mean(nmse_obl))) / max(float(np.mean(nmse_proc)), 1e-12)
        nmse_rel_red_mean_of_ratios = float(np.mean(nmse_rel_per_layer))
        ridge_gap = float(np.mean(r2_ridge)) - float(np.mean(r2_obl))

        seed_dir = 261901 if dname == "base_to_inst" else 261902
        # Raw i.i.d. inference (logged alongside AC-adjusted inference for full transparency)
        boot_r2 = paired_bootstrap_ci(r2_obl, r2_proc, seed=seed_dir)
        boot_nmse = paired_bootstrap_ci(nmse_proc, nmse_obl, seed=seed_dir + 10)
        p_obl_r2_iid = paired_ttest_p_onesided(r2_obl, r2_proc)
        p_obl_nmse_iid = paired_ttest_p_onesided(nmse_proc, nmse_obl)
        holm_obl_iid = holm_bonferroni([p_obl_r2_iid, p_obl_nmse_iid])

        # Autocorrelation-adjusted inference on ordered n=28 depth curve (P1-2):
        nw_r2 = newey_west_bartlett_onesided(r2_obl, r2_proc)
        nw_nmse = newey_west_bartlett_onesided(nmse_proc, nmse_obl)
        holm_nw_hac = holm_bonferroni([nw_r2["p_hac"], nw_nmse["p_hac"]])
        holm_nw_hac_neff = holm_bonferroni([nw_r2["p_hac_neff"], nw_nmse["p_hac_neff"]])

        cbb_r2 = block_bootstrap_paired(r2_obl, r2_proc, block_len=LAYER_BLOCK_BOOT_LEN, seed=seed_dir + 20, circular=True)
        cbb_nmse = block_bootstrap_paired(nmse_proc, nmse_obl, block_len=LAYER_BLOCK_BOOT_LEN, seed=seed_dir + 30, circular=True)
        holm_cbb = holm_bonferroni([cbb_r2["p_onesided"], cbb_nmse["p_onesided"]])

        mbb_r2 = block_bootstrap_paired(r2_obl, r2_proc, block_len=LAYER_BLOCK_BOOT_LEN, seed=seed_dir + 40, circular=False)
        mbb_nmse = block_bootstrap_paired(nmse_proc, nmse_obl, block_len=LAYER_BLOCK_BOOT_LEN, seed=seed_dir + 50, circular=False)
        holm_mbb = holm_bonferroni([mbb_r2["p_onesided"], mbb_nmse["p_onesided"]])

        near_ridge_bar = ridge_gap <= KG1_OBL_VS_RIDGE_MAX_GAP
        # Naive i.i.d. + ratio-of-means pass status (disclosed explicitly; NOT used to pass the gate!)
        iid_r2_bar = (r2_gain_mean >= KG1_OBL_R2_GAIN_MIN) and (boot_r2["ci95_low"] > 0.0) and (holm_obl_iid[0] < KG1_OBL_HOLM_P_MAX)
        iid_nmse_ratio_bar = (nmse_rel_red_of_means >= KG1_OBL_NMSE_REL_RED_MIN) and (boot_r2["ci95_low"] > 0.0) and (holm_obl_iid[1] < KG1_OBL_HOLM_P_MAX)
        dir_obl_iid_ratio_only_ok = bool((iid_r2_bar or iid_nmse_ratio_bar) and near_ridge_bar)

        # Autocorrelation-adjusted & unweighted/weighted-consistent gate (truthful P1-2 / P2-2 closure):
        r2_sig_ac_ok = (
            boot_r2["ci95_low"] > 0.0
            and cbb_r2["ci95_low"] > 0.0
            and mbb_r2["ci95_low"] > 0.0
            and holm_obl_iid[0] < KG1_OBL_HOLM_P_MAX
            and holm_nw_hac[0] < KG1_OBL_HOLM_P_MAX
            and holm_cbb[0] < KG1_OBL_HOLM_P_MAX
        )
        nmse_sig_ac_ok = (
            boot_nmse["ci95_low"] > 0.0
            and cbb_nmse["ci95_low"] > 0.0
            and mbb_nmse["ci95_low"] > 0.0
            and holm_obl_iid[1] < KG1_OBL_HOLM_P_MAX
            and holm_nw_hac[1] < KG1_OBL_HOLM_P_MAX
            and holm_cbb[1] < KG1_OBL_HOLM_P_MAX
        )
        obl_r2_bar = (r2_gain_mean >= KG1_OBL_R2_GAIN_MIN) and r2_sig_ac_ok
        obl_nmse_bar = (
            nmse_rel_red_of_means >= KG1_OBL_NMSE_REL_RED_MIN
            and nmse_rel_red_mean_of_ratios >= KG1_OBL_NMSE_REL_RED_MIN
            and nmse_sig_ac_ok
        )
        dir_obl_ok = bool((obl_r2_bar or obl_nmse_bar) and near_ridge_bar)

        # Audit P_obl rank_k_eff == m_eff collapse across all 28 layers (P2-9)
        n_layers_k_eq_m = sum(
            1 for r in pl if int(r["oblique_cfg"]["rank_k_eff"]) >= int(r["oblique_cfg"]["m_eff"])
        )
        max_p_obl_asym = max(float(r["oblique_cfg"]["p_obl_asym_frob"]) for r in pl)
        max_p_obl_opnorm = max(float(r["oblique_cfg"]["p_obl_opnorm"]) for r in pl)
        obl_regime = (
            "subspace_ridge_identity_I_m_all_layers"
            if n_layers_k_eq_m == n_layers
            else "strict_or_mixed_oblique_schur"
        )

        if not dir_null_ok:
            null_sep_all_ok = False
        if not dir_obl_ok:
            obl_beats_proc_all_ok = False

        kg1_dirs[dname] = {
            "null_sep_pass": dir_null_ok,
            "oblique_beats_procrustes_pass": dir_obl_ok,
            "oblique_beats_procrustes_iid_ratio_of_means_only_pass": dir_obl_iid_ratio_only_ok,
            "mean_test_r2_all_layers": {
                "identity": _norm_f(float(np.mean(r2_id)), 6),
                "procrustes_sr": _norm_f(float(np.mean(r2_proc)), 6),
                "ridge_wlin": _norm_f(float(np.mean(r2_ridge)), 6),
                "oblique_pobl": _norm_f(float(np.mean(r2_obl)), 6),
                "oblique_sym_only": _norm_f(float(np.mean(r2_sym)), 6),
                "oblique_skew_only": _norm_f(float(np.mean(r2_skew)), 6),
                "random_orth_null": _norm_f(float(np.mean([float(r["test_r2"]["random_orth_null"]) for r in pl])), 6),
                "layer_perm_null": _norm_f(float(np.mean([float(r["test_r2"]["layer_perm_null"]) for r in pl])), 6),
                "pair_perm_null": _norm_f(float(np.mean([float(r["test_r2"]["pair_perm_null"]) for r in pl])), 6),
            },
            "oblique_minus_procrustes_r2_mean": _norm_f(r2_gain_mean, 6),
            "oblique_nmse_rel_reduction_of_layer_means": _norm_f(nmse_rel_red_of_means, 6),
            "oblique_nmse_rel_reduction_mean_of_layer_ratios": _norm_f(nmse_rel_red_mean_of_ratios, 6),
            "ridge_minus_oblique_r2_mean": _norm_f(ridge_gap, 6),
            "iid_inference": {
                "bootstrap_r2_diff_ci95": [_norm_f(boot_r2["ci95_low"], 6), _norm_f(boot_r2["ci95_high"], 6)],
                "bootstrap_nmse_diff_ci95": [_norm_f(boot_nmse["ci95_low"], 6), _norm_f(boot_nmse["ci95_high"], 6)],
                "raw_p_r2_gain": _norm_p(p_obl_r2_iid),
                "raw_p_nmse_red": _norm_p(p_obl_nmse_iid),
                "holm_p_r2_gain": _norm_p(holm_obl_iid[0]),
                "holm_p_nmse_red": _norm_p(holm_obl_iid[1]),
            },
            "autocorr_adjusted_inference": {
                "ac1_lag1_r2_diff": _norm_f(nw_r2["ac1_lag1"], 4),
                "ac1_lag1_nmse_diff": _norm_f(nw_nmse["ac1_lag1"], 4),
                "n_eff_r2_diff_raw": _norm_f(nw_r2["n_eff_raw"], 4),
                "n_eff_r2_diff": _norm_f(nw_r2["n_eff"], 4),
                "nw_hac_lag": int(nw_r2["max_lag"]),
                "nw_hac_t_r2_gain": _norm_f(nw_r2["t_hac"], 4) if math.isfinite(nw_r2["t_hac"]) else None,
                "nw_hac_p_r2_gain": _norm_p(nw_r2["p_hac"]),
                "nw_hac_holm_p_r2_gain": _norm_p(holm_nw_hac[0]),
                "nw_hac_p_nmse_red": _norm_p(nw_nmse["p_hac"]),
                "nw_hac_holm_p_nmse_red": _norm_p(holm_nw_hac[1]),
                "nw_hac_neff_holm_p_r2_gain": _norm_p(holm_nw_hac_neff[0]),
                "nw_hac_neff_holm_p_nmse_red": _norm_p(holm_nw_hac_neff[1]),
                "cbb_block_len": int(cbb_r2["block_len"]),
                "cbb_r2_diff_ci95": [_norm_f(cbb_r2["ci95_low"], 6), _norm_f(cbb_r2["ci95_high"], 6)],
                "cbb_nmse_diff_ci95": [_norm_f(cbb_nmse["ci95_low"], 6), _norm_f(cbb_nmse["ci95_high"], 6)],
                "cbb_holm_p_r2_gain": _norm_p(holm_cbb[0]),
                "cbb_holm_p_nmse_red": _norm_p(holm_cbb[1]),
                "mbb_block_len": int(mbb_r2["block_len"]),
                "mbb_r2_diff_ci95": [_norm_f(mbb_r2["ci95_low"], 6), _norm_f(mbb_r2["ci95_high"], 6)],
                "mbb_nmse_diff_ci95": [_norm_f(mbb_nmse["ci95_low"], 6), _norm_f(mbb_nmse["ci95_high"], 6)],
                "mbb_holm_p_r2_gain": _norm_p(holm_mbb[0]),
                "mbb_holm_p_nmse_red": _norm_p(holm_mbb[1]),
            },
            "oblique_projector_regime_audit": {
                "n_layers_total": n_layers,
                "n_layers_k_eq_m": n_layers_k_eq_m,
                "max_p_obl_asym_frob": _norm_f(max_p_obl_asym, 6),
                "max_p_obl_opnorm": _norm_f(max_p_obl_opnorm, 6),
                "effective_regime": obl_regime,
            },
            "near_ridge_pass": near_ridge_bar,
            "null_checks": null_checks,
        }

    kg1_pass = bool(null_sep_all_ok and obl_beats_proc_all_ok)

    # -------------------------------------------------------------------------
    # G2_CURL_SHIFT_TRACKING: Layer-Wise Post-Training Curl & SwiGLU D3 Shift Tracking + mKNN Crossover
    # -------------------------------------------------------------------------
    tomo_b = ext_base["per_layer_tomo"]
    tomo_i = ext_inst["per_layer_tomo"]
    predictors_names = ("skew_ratio", "full_d_skew_tan", "henrici_nn", "d3_bending", "gate_up_comm")
    shift_profiles: dict[str, list[float]] = {}
    mean_profiles: dict[str, list[float]] = {}
    for pk in predictors_names:
        shift_profiles[pk] = [abs(float(tomo_i[l][pk]) - float(tomo_b[l][pk])) for l in range(n_layers)]
        mean_profiles[pk] = [0.5 * (float(tomo_i[l][pk]) + float(tomo_b[l][pk])) for l in range(n_layers)]

    # Cross-check fresh Arm3B tomography against read-only sealed Arm3 Qwen receipts!
    arm3_crosscheck: dict[str, Any] = {}
    for arm3_key, arm3b_key in (("skew_ratio", "skew_ratio"), ("henrici_nn", "henrici_nn"), ("d3_bending", "d3_bending"), ("gate_up_comm", "gate_up_comm")):
        a3_b = [float(arm3_base_tomo[l][arm3_key]) for l in range(n_layers)]
        a3_i = [float(arm3_inst_tomo[l][arm3_key]) for l in range(n_layers)]
        a3b_b = [float(tomo_b[l][arm3b_key]) for l in range(n_layers)]
        a3b_i = [float(tomo_i[l][arm3b_key]) for l in range(n_layers)]
        arm3_crosscheck[arm3b_key] = {
            "base_spearman_vs_arm3": _norm_f(float(spearmanr(a3_b, a3b_b).statistic), 4),
            "inst_spearman_vs_arm3": _norm_f(float(spearmanr(a3_i, a3b_i).statistic), 4),
        }

    kg2_dirs: dict[str, Any] = {}
    for dname in DIRECTIONS:
        pl_b = bridges["directions"][dname]["per_layer"]
        pl_g = graft_map[dname]["per_layer_graft"]
        r2_gap_vec = [float(r["oblique_minus_procrustes_r2"]) for r in pl_b]
        kl_gap_vec = [
            float(pl_g[l]["methods"]["procrustes_sr"]["heldout_kl_mean"])
            - float(pl_g[l]["methods"]["oblique_pobl"]["heldout_kl_mean"])
            for l in range(n_layers)
        ]

        # Test all 5 post-training shift predictors against BOTH r2_gap and kl_gap (Holm-corrected per target!).
        # Includes both raw i.i.d. rankdata permutation AND AC-adjusted (ac1, n_eff, block-perm, circular-shift).
        shift_corrs_r2: dict[str, Any] = {}
        shift_corrs_kl: dict[str, Any] = {}
        mean_corrs_r2: dict[str, Any] = {}
        raw_ps_r2: list[float] = []
        raw_ps_kl: list[float] = []
        raw_ps_mean: list[float] = []
        blk_ps_r2: list[float] = []
        blk_ps_kl: list[float] = []
        blk_ps_mean: list[float] = []
        seed_off = 0 if dname == "base_to_inst" else 100

        def _pack_corr(st_c: dict[str, float]) -> dict[str, Any]:
            return {
                "spearman_rho": _norm_f(st_c["rho"], 6),
                "perm_p": _norm_p(st_c["perm_p_two_sided"]),
                "ac1_x": _norm_f(st_c["ac1_x"], 4),
                "ac1_y": _norm_f(st_c["ac1_y"], 4),
                "n_eff_raw": _norm_f(st_c["n_eff_raw"], 4),
                "n_eff": _norm_f(st_c["n_eff"], 4),
                "neff_t_p": _norm_p(st_c["neff_t_p_two_sided"]),
                "block_len": int(st_c["block_len"]),
                "block_perm_p": _norm_p(st_c["block_perm_p_two_sided"]),
                "circ_shift_p": _norm_p(st_c["circ_shift_p_two_sided"]),
            }

        for p_i, pk in enumerate(predictors_names):
            st_r2 = spearman_perm_test(r2_gap_vec, shift_profiles[pk], n_perm=KG2_PERM_DRAWS, seed=262000 + seed_off + p_i)
            st_kl = spearman_perm_test(kl_gap_vec, shift_profiles[pk], n_perm=KG2_PERM_DRAWS, seed=262200 + seed_off + p_i)
            st_mean = spearman_perm_test(r2_gap_vec, mean_profiles[pk], n_perm=KG2_PERM_DRAWS, seed=262400 + seed_off + p_i)
            shift_corrs_r2[pk] = _pack_corr(st_r2)
            shift_corrs_kl[pk] = _pack_corr(st_kl)
            mean_corrs_r2[pk] = _pack_corr(st_mean)
            raw_ps_r2.append(st_r2["perm_p_two_sided"])
            raw_ps_kl.append(st_kl["perm_p_two_sided"])
            raw_ps_mean.append(st_mean["perm_p_two_sided"])
            blk_ps_r2.append(st_r2["block_perm_p_two_sided"])
            blk_ps_kl.append(st_kl["block_perm_p_two_sided"])
            blk_ps_mean.append(st_mean["block_perm_p_two_sided"])

        holm_r2 = holm_bonferroni(raw_ps_r2)
        holm_kl = holm_bonferroni(raw_ps_kl)
        holm_mean = holm_bonferroni(raw_ps_mean)
        holm_blk_r2 = holm_bonferroni(blk_ps_r2)
        holm_blk_kl = holm_bonferroni(blk_ps_kl)
        holm_blk_mean = holm_bonferroni(blk_ps_mean)
        for pk, hr2, hkl, hmn, hbr2, hbkl, hbmn in zip(
            predictors_names, holm_r2, holm_kl, holm_mean, holm_blk_r2, holm_blk_kl, holm_blk_mean
        ):
            shift_corrs_r2[pk]["holm_p"] = _norm_p(hr2)
            shift_corrs_r2[pk]["block_perm_holm_p"] = _norm_p(hbr2)
            shift_corrs_kl[pk]["holm_p"] = _norm_p(hkl)
            shift_corrs_kl[pk]["block_perm_holm_p"] = _norm_p(hbkl)
            mean_corrs_r2[pk]["holm_p"] = _norm_p(hmn)
            mean_corrs_r2[pk]["block_perm_holm_p"] = _norm_p(hbmn)

        # mKNN vs Functional swap depth crossover diagnostic (Portal 129 open question)
        mknn_vec = [float(r["mknn_test"]) for r in pl_b]
        func_swap_proc = [float(pl_g[l]["methods"]["procrustes_sr"]["factual_swap_top1"]) for l in range(n_layers)]
        func_swap_obl = [float(pl_g[l]["methods"]["oblique_pobl"]["factual_swap_top1"]) for l in range(n_layers)]
        mknn_peak_layer = int(np.argmax(mknn_vec))
        func_peak_layer_proc = int(np.argmax(func_swap_proc))
        func_peak_layer_obl = int(np.argmax(func_swap_obl))
        mknn_vs_func_spearman = spearman_perm_test(mknn_vec, func_swap_proc, n_perm=KG2_PERM_DRAWS, seed=262600 + seed_off)
        # Early layers [0..4] vs functional middle layers [5..14] curl & D3 mean comparison
        early_skew = float(np.mean(mean_profiles["skew_ratio"][:5]))
        mid_skew = float(np.mean(mean_profiles["skew_ratio"][5:15]))
        early_d3 = float(np.mean(mean_profiles["d3_bending"][:5]))
        mid_d3 = float(np.mean(mean_profiles["d3_bending"][5:15]))

        kg2_dirs[dname] = {
            "shift_vs_r2_gap": shift_corrs_r2,
            "shift_vs_kl_gap": shift_corrs_kl,
            "raw_mean_vs_r2_gap_scope": "non_gated_exploratory_diagnostic",
            "raw_mean_vs_r2_gap": mean_corrs_r2,
            "mknn_crossover": {
                "mknn_peak_layer": mknn_peak_layer,
                "mknn_peak_depth_frac": _norm_f(float(mknn_peak_layer) / float(n_layers - 1), 4),
                "mknn_peak_value": _norm_f(mknn_vec[mknn_peak_layer], 6),
                "swap_at_mknn_peak_procrustes": _norm_f(func_swap_proc[mknn_peak_layer], 6),
                "func_peak_layer_procrustes": func_peak_layer_proc,
                "func_peak_depth_frac_procrustes": _norm_f(float(func_peak_layer_proc) / float(n_layers - 1), 4),
                "func_peak_swap_procrustes": _norm_f(func_swap_proc[func_peak_layer_proc], 6),
                "func_peak_layer_oblique": func_peak_layer_obl,
                "func_peak_swap_oblique": _norm_f(func_swap_obl[func_peak_layer_obl], 6),
                "mknn_vs_func_swap_spearman_rho": _norm_f(mknn_vs_func_spearman["rho"], 6),
                "mknn_vs_func_swap_perm_p": _norm_p(mknn_vs_func_spearman["perm_p_two_sided"]),
                "mknn_vs_func_swap_ac1_mknn": _norm_f(mknn_vs_func_spearman["ac1_x"], 4),
                "mknn_vs_func_swap_ac1_swap": _norm_f(mknn_vs_func_spearman["ac1_y"], 4),
                "mknn_vs_func_swap_n_eff_raw": _norm_f(mknn_vs_func_spearman["n_eff_raw"], 4),
                "mknn_vs_func_swap_n_eff": _norm_f(mknn_vs_func_spearman["n_eff"], 4),
                "mknn_vs_func_swap_neff_t_p": _norm_p(mknn_vs_func_spearman["neff_t_p_two_sided"]),
                "mknn_vs_func_swap_block_perm_p": _norm_p(mknn_vs_func_spearman["block_perm_p_two_sided"]),
                "mknn_vs_func_swap_circ_shift_p": _norm_p(mknn_vs_func_spearman["circ_shift_p_two_sided"]),
                "early_0_4_skew_mean": _norm_f(early_skew, 6),
                "mid_5_14_skew_mean": _norm_f(mid_skew, 6),
                "early_0_4_d3_mean": _norm_f(early_d3, 6),
                "mid_5_14_d3_mean": _norm_f(mid_d3, 6),
            },
        }

    # Check G2_CURL_SHIFT_TRACKING pass: at least one predictor clears |rho| >= 0.45, Holm p < 0.05 AND block-perm Holm p < 0.05,
    # SAME SIGN in BOTH directions on either shift_vs_r2_gap or shift_vs_kl_gap.
    consistent_passing_predictors: list[str] = []
    for target_key in ("shift_vs_r2_gap", "shift_vs_kl_gap"):
        for pk in predictors_names:
            c1 = kg2_dirs["base_to_inst"][target_key][pk]
            c2 = kg2_dirs["inst_to_base"][target_key][pk]
            same_sign = (c1["spearman_rho"] * c2["spearman_rho"]) > 0.0
            both_clear = (
                same_sign
                and abs(c1["spearman_rho"]) >= KG2_SPEARMAN_ABS_MIN
                and abs(c2["spearman_rho"]) >= KG2_SPEARMAN_ABS_MIN
                and c1["holm_p"] < KG2_PERM_HOLM_P_MAX
                and c2["holm_p"] < KG2_PERM_HOLM_P_MAX
                and c1["block_perm_holm_p"] < KG2_PERM_HOLM_P_MAX
                and c2["block_perm_holm_p"] < KG2_PERM_HOLM_P_MAX
            )
            if both_clear:
                consistent_passing_predictors.append(f"{target_key}:{pk}")
    kg2_pass = len(consistent_passing_predictors) > 0

    # -------------------------------------------------------------------------
    # G3_ZERO_SHOT_GRAFTING: Zero-Shot Cross-Model Hidden-State Grafting (Base->Inst & Inst->Base)
    # -------------------------------------------------------------------------
    kg3_dirs: dict[str, Any] = {}
    kg3_valid_all = True
    kg3_obl_adv_all = True

    for dname in DIRECTIONS:
        gr = graft_map[dname]
        v_layer = int(gr["val_selected_layer"])
        require(0 <= v_layer < n_layers, f"Bad val_selected_layer: {v_layer}", "BAD_VAL_LAYER")
        row_vl = gr["per_layer_graft"][v_layer]
        m_vl = row_vl["methods"]
        kl_vl = gr["per_prompt_val_layer_kl"]
        sw_vl = gr["per_prompt_val_layer_swap_top1"]
        kl_mid = gr["per_prompt_mid_kl"]
        top1_mid = gr["per_prompt_mid_top1"]

        # (3a) Functional grafting validity at Val-selected layer
        p_raw_3a: list[float] = []
        keys_3a: list[str] = []
        for mname in ("procrustes_sr", "oblique_pobl"):
            for null_m in ("random_orth_null", "layer_perm_null"):
                p_raw_3a.append(paired_ttest_p_onesided(kl_vl[null_m], kl_vl[mname]))
                keys_3a.append(f"{mname}_kl_vs_{null_m}")
            p_raw_3a.append(paired_ttest_p_onesided(sw_vl[mname], sw_vl["random_orth_null"]))
            keys_3a.append(f"{mname}_swap_vs_random_orth_null")
        holm_3a = dict(zip(keys_3a, holm_bonferroni(p_raw_3a)))

        func_checks: dict[str, bool] = {}
        for mname in ("procrustes_sr", "oblique_pobl"):
            st = m_vl[mname]
            kl_m = float(st["heldout_kl_mean"])
            kl_rand = float(m_vl["random_orth_null"]["heldout_kl_mean"])
            kl_lperm = float(m_vl["layer_perm_null"]["heldout_kl_mean"])
            clean_rec_ok = (
                float(st["combined_clean_acc"]) >= KG3_CLEAN_REC_MIN
                and 0.5 * (float(st["factual_clean_ld_rec"]) + float(st["ioi_clean_ld_rec"])) >= KG3_CLEAN_REC_MIN
            )
            swap_ok = (
                float(st["combined_swap_top1"]) >= KG3_SWAP_REC_MIN
                and float(m_vl["random_orth_null"]["combined_swap_top1"]) < KG3_NULL_SWAP_MAX
                and holm_3a[f"{mname}_swap_vs_random_orth_null"] < KG3_HOLM_P_MAX
            )
            kl_ok = (
                kl_m <= KG3_KL_MAX
                and (kl_rand - kl_m) >= KG3_KL_NULL_MARGIN_MIN
                and (kl_lperm - kl_m) >= KG3_KL_NULL_MARGIN_MIN
                and holm_3a[f"{mname}_kl_vs_random_orth_null"] < KG3_HOLM_P_MAX
                and holm_3a[f"{mname}_kl_vs_layer_perm_null"] < KG3_HOLM_P_MAX
            )
            top1_ok = float(st["top1_agree_recipient"]) >= KG3_TOP1_MIN
            func_checks[mname] = bool(kl_ok and top1_ok and clean_rec_ok and swap_ok)
        dir_valid_ok = all(func_checks.values())

        # (3b) Oblique vs. Procrustes causal grafting advantage (Val-selected layer OR mid-layer avg [5..22])
        # WITHOUT regressing below Identity on held-out KL or Top-1 recovery!
        seed_b = 263000 if dname == "base_to_inst" else 263500
        # Evaluate BOTH at Val-selected layer and across middle layers [5..22]
        vl_kl_proc = float(np.mean(kl_vl["procrustes_sr"]))
        vl_kl_obl = float(np.mean(kl_vl["oblique_pobl"]))
        vl_kl_id = float(np.mean(kl_vl["identity"]))
        vl_kl_rel_red = (vl_kl_proc - vl_kl_obl) / max(vl_kl_proc, 1e-12)
        boot_vl_kl = paired_bootstrap_ci(kl_vl["procrustes_sr"], kl_vl["oblique_pobl"], seed=seed_b + 1)
        p_vl_kl = paired_ttest_p_onesided(kl_vl["procrustes_sr"], kl_vl["oblique_pobl"])

        mid_kl_proc = float(np.mean(kl_mid["procrustes_sr"]))
        mid_kl_obl = float(np.mean(kl_mid["oblique_pobl"]))
        mid_kl_id = float(np.mean(kl_mid["identity"]))
        mid_kl_rel_red = (mid_kl_proc - mid_kl_obl) / max(mid_kl_proc, 1e-12)
        boot_mid_kl = paired_bootstrap_ci(kl_mid["procrustes_sr"], kl_mid["oblique_pobl"], seed=seed_b + 2)
        p_mid_kl = paired_ttest_p_onesided(kl_mid["procrustes_sr"], kl_mid["oblique_pobl"])

        mid_t1_proc = float(np.mean(top1_mid["procrustes_sr"]))
        mid_t1_obl = float(np.mean(top1_mid["oblique_pobl"]))
        mid_t1_id = float(np.mean(top1_mid["identity"]))
        mid_t1_gain = mid_t1_obl - mid_t1_proc
        boot_mid_t1 = paired_bootstrap_ci(top1_mid["oblique_pobl"], top1_mid["procrustes_sr"], seed=seed_b + 3)
        p_mid_t1 = paired_ttest_p_onesided(top1_mid["oblique_pobl"], top1_mid["procrustes_sr"])

        vl_swap_gain = float(np.mean(sw_vl["oblique_pobl"])) - float(np.mean(sw_vl["procrustes_sr"]))
        boot_vl_sw = paired_bootstrap_ci(sw_vl["oblique_pobl"], sw_vl["procrustes_sr"], seed=seed_b + 4)
        p_vl_sw = paired_ttest_p_onesided(sw_vl["oblique_pobl"], sw_vl["procrustes_sr"])

        holm_3b = holm_bonferroni([p_vl_kl, p_mid_kl, p_mid_t1, p_vl_sw])
        # Mid-layer [5..22] averages per method for clean reporting & ld_rec regression check
        mid_rows = [r for r in gr["per_layer_graft"] if FUNC_LAYER_START <= int(r["layer"]) <= FUNC_LAYER_END]
        mid_summary: dict[str, Any] = {}
        for mname in BRIDGE_METHODS:
            mid_summary[mname] = {
                "heldout_kl_mean": _norm_f(float(np.mean([r["methods"][mname]["heldout_kl_mean"] for r in mid_rows])), 6),
                "top1_agree_recipient": _norm_f(float(np.mean([r["methods"][mname]["top1_agree_recipient"] for r in mid_rows])), 6),
                "top1_agree_donor": _norm_f(float(np.mean([r["methods"][mname]["top1_agree_donor"] for r in mid_rows])), 6),
                "combined_clean_acc": _norm_f(float(np.mean([r["methods"][mname]["combined_clean_acc"] for r in mid_rows])), 6),
                "combined_clean_ld_rec": _norm_f(
                    float(np.mean([
                        0.5 * (float(r["methods"][mname]["factual_clean_ld_rec"]) + float(r["methods"][mname]["ioi_clean_ld_rec"]))
                        for r in mid_rows
                    ])),
                    6,
                ),
                "factual_swap_top1": _norm_f(float(np.mean([r["methods"][mname]["factual_swap_top1"] for r in mid_rows])), 6),
                "ioi_swap_top1": _norm_f(float(np.mean([r["methods"][mname]["ioi_swap_top1"] for r in mid_rows])), 6),
                "combined_swap_top1": _norm_f(float(np.mean([r["methods"][mname]["combined_swap_top1"] for r in mid_rows])), 6),
            }

        # Check ld_rec alongside KL and Top-1 for no-regression below identity (P2-12)
        obl_ld_rec_vl = 0.5 * (
            float(m_vl["oblique_pobl"]["factual_clean_ld_rec"])
            + float(m_vl["oblique_pobl"]["ioi_clean_ld_rec"])
        )
        id_ld_rec_vl = 0.5 * (
            float(m_vl["identity"]["factual_clean_ld_rec"])
            + float(m_vl["identity"]["ioi_clean_ld_rec"])
        )
        no_regress_ld_rec_vl = obl_ld_rec_vl >= id_ld_rec_vl - 1e-6
        no_regress_ld_rec_mid = (
            float(mid_summary["oblique_pobl"]["combined_clean_ld_rec"])
            >= float(mid_summary["identity"]["combined_clean_ld_rec"]) - 1e-6
        )
        no_regress_vl = (
            (vl_kl_obl <= vl_kl_id + 1e-6)
            and (float(m_vl["oblique_pobl"]["top1_agree_recipient"]) >= float(m_vl["identity"]["top1_agree_recipient"]) - 1e-6)
            and no_regress_ld_rec_vl
        )
        no_regress_mid = (
            (mid_kl_obl <= mid_kl_id + 1e-6)
            and (mid_t1_obl >= mid_t1_id - 1e-6)
            and no_regress_ld_rec_mid
        )

        adv_vl_kl = (vl_kl_rel_red >= KG3_OBL_KL_REL_RED_MIN) and (boot_vl_kl["ci95_low"] > 0.0) and (holm_3b[0] < KG3_HOLM_P_MAX) and no_regress_vl
        adv_mid_kl = (mid_kl_rel_red >= KG3_OBL_KL_REL_RED_MIN) and (boot_mid_kl["ci95_low"] > 0.0) and (holm_3b[1] < KG3_HOLM_P_MAX) and no_regress_mid
        adv_mid_t1 = (mid_t1_gain >= KG3_OBL_REC_GAIN_PP_MIN) and (boot_mid_t1["ci95_low"] > 0.0) and (holm_3b[2] < KG3_HOLM_P_MAX) and no_regress_mid
        adv_vl_sw = (vl_swap_gain >= KG3_OBL_REC_GAIN_PP_MIN) and (boot_vl_sw["ci95_low"] > 0.0) and (holm_3b[3] < KG3_HOLM_P_MAX) and no_regress_vl
        dir_obl_adv_ok = bool(adv_vl_kl or adv_mid_kl or adv_mid_t1 or adv_vl_sw)

        if not dir_valid_ok:
            kg3_valid_all = False
        if not dir_obl_adv_ok:
            kg3_obl_adv_all = False

        # Full-depth self-swap ceiling profile (P2-10: explain L13/L5 0% last-pos/prefix-KV geometry vs L22..L27 peak!)
        plg_all = gr["per_layer_graft"]
        ss_fact_vec = [float(r["self_swap"]["factual_swap_top1"]) for r in plg_all]
        ss_ioi_vec = [float(r["self_swap"]["ioi_swap_top1"]) for r in plg_all]
        peak_ss_fact_layer = int(np.argmax(ss_fact_vec))
        peak_ss_ioi_layer = int(np.argmax(ss_ioi_vec))
        zero_ss_layers = [
            int(r["layer"]) for r in plg_all
            if float(r["self_swap"]["factual_swap_top1"]) == 0.0 and float(r["self_swap"]["ioi_swap_top1"]) == 0.0
        ]
        if zero_ss_layers and zero_ss_layers == list(range(zero_ss_layers[0], zero_ss_layers[-1] + 1)):
            zero_band_label = f"L{zero_ss_layers[0]}..L{zero_ss_layers[-1]}"
        elif zero_ss_layers:
            zero_band_label = ",".join(f"L{li}" for li in zero_ss_layers)
        else:
            zero_band_label = "none"
        deep_profile: dict[str, Any] = {}
        for d_l in (22, 24, 26, 27):
            if d_l < len(plg_all):
                rr = plg_all[d_l]
                deep_profile[f"L{d_l}"] = {
                    "self_swap_factual": _norm_f(float(rr["self_swap"]["factual_swap_top1"]), 6),
                    "self_swap_ioi": _norm_f(float(rr["self_swap"]["ioi_swap_top1"]), 6),
                    "procrustes_sr_factual_swap": _norm_f(float(rr["methods"]["procrustes_sr"]["factual_swap_top1"]), 6),
                    "oblique_pobl_factual_swap": _norm_f(float(rr["methods"]["oblique_pobl"]["factual_swap_top1"]), 6),
                    "procrustes_sr_ioi_swap": _norm_f(float(rr["methods"]["procrustes_sr"]["ioi_swap_top1"]), 6),
                    "oblique_pobl_ioi_swap": _norm_f(float(rr["methods"]["oblique_pobl"]["ioi_swap_top1"]), 6),
                }

        kg3_dirs[dname] = {
            "val_selected_layer": v_layer,
            "val_layer_selection_objective": VAL_LAYER_OBJECTIVE_DESC,
            "functional_graft_valid": dir_valid_ok,
            "func_checks": func_checks,
            "oblique_causal_beats_procrustes": dir_obl_adv_ok,
            "self_swap_at_val_layer": row_vl["self_swap"],
            "self_swap_depth_profile": {
                "graft_intervention_scope": "last_pos_hidden_only_recipient_prefix_kv_intact",
                "val_layer_in_zero_self_swap_band": v_layer in zero_ss_layers,
                "zero_self_swap_band": zero_band_label,
                "peak_factual_self_swap_layer": peak_ss_fact_layer,
                "peak_factual_self_swap_top1": _norm_f(ss_fact_vec[peak_ss_fact_layer], 6),
                "peak_ioi_self_swap_layer": peak_ss_ioi_layer,
                "peak_ioi_self_swap_top1": _norm_f(ss_ioi_vec[peak_ss_ioi_layer], 6),
                "deep_layers_l22_l27": deep_profile,
            },
            "val_layer_methods": m_vl,
            "mid_layers_5_22_mean": mid_summary,
            "oblique_vs_procrustes_tests": {
                "raw_p_val_layer_kl": _norm_p(p_vl_kl),
                "raw_p_mid_kl": _norm_p(p_mid_kl),
                "raw_p_mid_top1": _norm_p(p_mid_t1),
                "raw_p_val_layer_swap": _norm_p(p_vl_sw),
                "val_layer_kl_rel_red": _norm_f(vl_kl_rel_red, 6),
                "val_layer_kl_diff_ci95": [_norm_f(boot_vl_kl["ci95_low"], 6), _norm_f(boot_vl_kl["ci95_high"], 6)],
                "val_layer_kl_holm_p": _norm_p(holm_3b[0]),
                "mid_kl_rel_red": _norm_f(mid_kl_rel_red, 6),
                "mid_kl_diff_ci95": [_norm_f(boot_mid_kl["ci95_low"], 6), _norm_f(boot_mid_kl["ci95_high"], 6)],
                "mid_kl_holm_p": _norm_p(holm_3b[1]),
                "mid_top1_gain": _norm_f(mid_t1_gain, 6),
                "mid_top1_diff_ci95": [_norm_f(boot_mid_t1["ci95_low"], 6), _norm_f(boot_mid_t1["ci95_high"], 6)],
                "mid_top1_holm_p": _norm_p(holm_3b[2]),
                "val_layer_swap_gain": _norm_f(vl_swap_gain, 6),
                "val_layer_swap_diff_ci95": [_norm_f(boot_vl_sw["ci95_low"], 6), _norm_f(boot_vl_sw["ci95_high"], 6)],
                "val_layer_swap_holm_p": _norm_p(holm_3b[3]),
                "oblique_ld_rec_val_layer": _norm_f(obl_ld_rec_vl, 6),
                "identity_ld_rec_val_layer": _norm_f(id_ld_rec_vl, 6),
                "no_regress_ld_rec_val_layer": no_regress_ld_rec_vl,
                "no_regress_ld_rec_mid": no_regress_ld_rec_mid,
                "no_regress_below_identity_val_layer": no_regress_vl,
                "no_regress_below_identity_mid": no_regress_mid,
            },
            "holm_3a_pvals": {k: _norm_p(v) for k, v in holm_3a.items()},
        }

    # Pooled cross-direction 8-test Holm adjustment across BOTH directions (P2-12 disclosure alongside 4-test within-direction!)
    raw_8_keys: list[tuple[str, str]] = []
    raw_8_ps: list[float] = []
    for dname in DIRECTIONS:
        ot_d = kg3_dirs[dname]["oblique_vs_procrustes_tests"]
        for tkey, rkey in (
            ("val_layer_kl", "raw_p_val_layer_kl"),
            ("mid_kl", "raw_p_mid_kl"),
            ("mid_top1", "raw_p_mid_top1"),
            ("val_layer_swap", "raw_p_val_layer_swap"),
        ):
            raw_8_keys.append((dname, tkey))
            raw_8_ps.append(float(ot_d[rkey]))
    holm_8_ps = holm_bonferroni(raw_8_ps)
    for dname in DIRECTIONS:
        kg3_dirs[dname]["oblique_vs_procrustes_tests"]["cross_direction_8test_holm_p"] = {}
    for (dname, tkey), hp8 in zip(raw_8_keys, holm_8_ps):
        kg3_dirs[dname]["oblique_vs_procrustes_tests"]["cross_direction_8test_holm_p"][tkey] = _norm_p(hp8)

    kg3_pass = bool(kg3_valid_all and kg3_obl_adv_all)

    # -------------------------------------------------------------------------
    # G4_RUNTIME_NVML_HYGIENE: Engineering Integrity, Teardown, NVML, SHAs, & Workspace Hygiene
    # -------------------------------------------------------------------------
    eng_stages: dict[str, Any] = {}
    all_gpu_eng_ok = True
    for st in GPU_STAGES:
        ev = _validate_gpu_receipt_engineering(st, receipts[st], anchors["prereg_arm3b_sha256"])
        eng_stages[st] = ev
        if not ev["all_ok"]:
            all_gpu_eng_ok = False
    cpu_rss_bridges = float(bridges["runtime"]["peak_cpu_rss_gib"])
    cpu_bridges_rss_ok = 0.0 < cpu_rss_bridges < PEAK_CPU_RSS_CAP_GIB
    kg4_pass = bool(
        all_gpu_eng_ok
        and cpu_bridges_rss_ok
        and anchors["all_anchors_verified"]
        and hygiene["hygiene_ok"]
        and staging_cleaned
    )

    # Overall classification strictly per PROTOCOL.md §5 (with honest diagnostic sub-classification for P2-3!)
    if kg1_pass and kg2_pass and kg3_pass and kg4_pass:
        overall_outcome = "PASS_OBLIQUE_AND_CURL_CONFIRMED"
        outcome_subclassification = "ALL_GATES_PASSED"
        overall_pass = True
    elif kg4_pass and null_sep_all_ok and kg3_valid_all:
        overall_outcome = "PARTIAL_PROCRUSTES_SUFFICIENT_OR_NO_CURL_LINK"
        outcome_subclassification = "PROCRUSTES_SUFFICIENT_OR_NO_CURL_LINK"
        overall_pass = False
    else:
        overall_outcome = "FAIL_INTEGRITY_OR_NULL_COLLAPSE"
        if not kg4_pass:
            outcome_subclassification = "ENGINEERING_INTEGRITY_FAILURE"
        elif not null_sep_all_ok:
            outcome_subclassification = "GEOMETRIC_NULL_COLLAPSE"
        else:
            outcome_subclassification = "CLEAN_ENGINEERING_AND_NULL_SEP_FAILED_3A_FUNCTIONAL_GRAFT"
        overall_pass = False

    # Corpus v1 secondary overlap provenance audit (P2-7, deterministic pure-CPU)
    v1_items, v1_swaps, _ = build_disjoint_corpus(strict_v2_disjoint=False)
    corpus_v1_audit = audit_corpus_disjointness_and_lengths(v1_items, v1_swaps, enc=None)

    verdict_core: dict[str, Any] = {
        "schema": SCHEMA_VERDICT,
        "track_id": TRACK_ID,
        "experiment_id": EXPERIMENT_ID,
        "arm_id": ARM_ID,
        "novelty_tag": "N0",
        "smollm2_skipped": True,
        "energy_control_tag": ENERGY_CONTROL_TAG,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "anchors": anchors,
        "verifier_script_sha256": script_sha256,
        "overall_pass": overall_pass,
        "overall_outcome": overall_outcome,
        "outcome_diagnostic_subclassification": outcome_subclassification,
        "kill_gates": {
            "G1_GEOMETRIC_BRIDGE": {
                "pass": kg1_pass,
                "null_sep_pass": null_sep_all_ok,
                "oblique_beats_procrustes_pass": obl_beats_proc_all_ok,
                "directions": kg1_dirs,
            },
            "G2_CURL_SHIFT_TRACKING": {
                "pass": kg2_pass,
                "consistent_passing_predictors": consistent_passing_predictors,
                "arm3_tomography_crosscheck": arm3_crosscheck,
                "directions": kg2_dirs,
            },
            "G3_ZERO_SHOT_GRAFTING": {
                "pass": kg3_pass,
                "functional_graft_valid": kg3_valid_all,
                "oblique_causal_beats_procrustes": kg3_obl_adv_all,
                "directions": kg3_dirs,
            },
            "G4_RUNTIME_NVML_HYGIENE": {
                "pass": kg4_pass,
                "all_gpu_stages_ok": all_gpu_eng_ok,
                "cpu_bridges_rss_gib": _norm_f(cpu_rss_bridges, 4),
                "cpu_bridges_rss_ok": cpu_bridges_rss_ok,
                "hygiene_ok": hygiene["hygiene_ok"],
                "hygiene_files_scanned": hygiene["files_scanned"],
                "staging_cleaned": staging_cleaned,
                "nvml_documented_mask_hex": hex(DOCUMENTED_NVML_THROTTLE_MASK),
                "nvml_observed_laptop_undocumented_mask_hex": hex(OBSERVED_UNDOCUMENTED_LAPTOP_NVML_MASK),
                "gpu_stages": eng_stages,
            },
        },
        "provenance_and_audit_disclosures": {
            "corpus_v1_secondary_audit": corpus_v1_audit,
            "corpus_v1_swap_pair_len_note": (
                "3/64 factual v1 swap pairs (pair_ids 16, 17, 29) have 1-token length differences "
                "(7v6, 6v7, 10v9); last_pos grafting aligns final tokens cleanly; strict_v2_disjoint=True "
                "eliminates all secondary overlaps and equalizes 64/64 swap-pair lengths for future reruns."
            ),
            "tomography_jvp_note": (
                "Saved metrics_extract_*.json receipts measured full_d_skew_tan via BF16 central FD "
                "(eps=0.02*||h||); exact autograd skew_ratio reached the identical G2_CURL_SHIFT_TRACKING null; "
                "current compute_layer_jacobian_and_d3 uses exact double-reverse Pearlmutter JVP under MATH SDPA."
            ),
            "token_denom_cross_stage_note": (
                "extract_* counts sequence tokens plus 28x per-layer tomography passes (36,238 tok); "
                "graft_* counts per forward pass across all sweeps (454,616 tok); J/tok is NOT cross-stage comparable."
            ),
        },
        "clean_model_baselines": {
            "qwen_base": ext_base["clean_test_summary"],
            "qwen_inst": ext_inst["clean_test_summary"],
        },
    }
    payload_sha = sha256_bytes(canonical_json_bytes(verdict_core))
    verdict_core["payload_sha256"] = payload_sha
    return verdict_core


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Deterministically render REPORT.md purely from the derived verdict dictionary."""
    kg = verdict["kill_gates"]
    kg1 = kg["G1_GEOMETRIC_BRIDGE"]
    kg2 = kg["G2_CURL_SHIFT_TRACKING"]
    kg3 = kg["G3_ZERO_SHOT_GRAFTING"]
    kg4 = kg["G4_RUNTIME_NVML_HYGIENE"]
    anc = verdict["anchors"]
    prov = verdict["provenance_and_audit_disclosures"]

    def _yn(b: bool) -> str:
        return "PASS" if b else "FAIL"

    b2i_d1 = kg1["directions"]["base_to_inst"]
    b2i_ii = b2i_d1["iid_inference"]
    b2i_ac = b2i_d1["autocorr_adjusted_inference"]
    subcls = verdict["outcome_diagnostic_subclassification"]
    if subcls == "CLEAN_ENGINEERING_AND_NULL_SEP_FAILED_3A_FUNCTIONAL_GRAFT":
        subcls_note = f"engineering `G4_RUNTIME_NVML_HYGIENE={_yn(kg4['pass'])}` and geometric null separation `1a={_yn(kg1['null_sep_pass'])}`; strict `Protocol §2` label triggers on `3a` functional grafting failure at `l_val*`"
    else:
        subcls_note = f"`G4_RUNTIME_NVML_HYGIENE={_yn(kg4['pass'])}`, `1a={_yn(kg1['null_sep_pass'])}`, `3a={_yn(kg3['functional_graft_valid'])}`"

    lines: list[str] = [
        "# Arm 3B Verification Report — Plato's Key Base $\\leftrightarrow$ Instruct Geometric Bridge & Curl Crossover",
        "",
        f"- **Schema:** `{verdict['schema']}`",
        f"- **Repository / Module / Arm:** `{verdict['track_id']}` / `{verdict['experiment_id']}` / `{verdict['arm_id']}`",
        f"- **Scope Status:** `{verdict['novelty_tag']}` (`smollm2_skipped={verdict['smollm2_skipped']}`)",
        f"- **Overall Stage-1 Outcome:** **`{verdict['overall_outcome']}`** (`overall_pass={verdict['overall_pass']}`)",
        f"- **Diagnostic Sub-Classification (`Protocol §2` Note):** `{subcls}` *({subcls_note})*",
        f"- **Preregistration Anchor:** `{PREREG_FILENAME}` (`sha256:{anc['prereg_arm3b_sha256']}`)",
        f"- **Sibling Anchors Verified:** `../real-llm-tomography/metrics_qwen_base.json` (`{anc['arm3_qwen_base_sha256'][:16]}...`), `../real-llm-tomography/metrics_qwen_inst.json` (`{anc['arm3_qwen_inst_sha256'][:16]}...`)",
        f"- **Verifier Script Anchor:** `verify_platos_key.py` (`sha256:{verdict['verifier_script_sha256']}`)",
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
        f"| `G1_GEOMETRIC_BRIDGE` | Held-Out Geometric Bridge (`sR` vs `W_lin` vs `P_obl`) & Matched Nulls | `null_sep={kg1['null_sep_pass']}`, `oblique_beats_procrustes={kg1['oblique_beats_procrustes_pass']}` | **{_yn(kg1['pass'])}** |",
        f"| `G2_CURL_SHIFT_TRACKING` | Layer-Wise Post-Training Curl (`D_skew^tan`) & SwiGLU `D3` Shift Tracking + `mKNN` Crossover | `passing_predictors={kg2['consistent_passing_predictors']}` | **{_yn(kg2['pass'])}** |",
        f"| `G3_ZERO_SHOT_GRAFTING` | Zero-Shot Cross-Model Grafting (`Base->Inst` & `Inst->Base`: KL, Top-1, IOI/Factual & Swap) | `functional_valid={kg3['functional_graft_valid']}`, `oblique_causal_adv={kg3['oblique_causal_beats_procrustes']}` | **{_yn(kg3['pass'])}** |",
        f"| `G4_RUNTIME_NVML_HYGIENE` | Serialized 1-Per-Proc GPU, `<2.5 GiB` CPU RSS, NVML, `alloc==0`, `nvidia-smi < 50 MiB`, SHAs, Hygiene | `gpu_ok={kg4['all_gpu_stages_ok']}`, `cpu_rss_ok={kg4['cpu_bridges_rss_ok']}`, `hygiene={kg4['hygiene_ok']}`, `staging_clean={kg4['staging_cleaned']}` | **{_yn(kg4['pass'])}** |",
        "",
        "---",
        "",
        "## 2. Live Execution, CPU RAM, VRAM, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)",
        "",
        "| Stage | Peak VRAM (GiB) | Peak CPU RSS (GiB) | Post Alloc (B) | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok (Stage Denom) | Peak C | Throttle Mask (`doc`/`undoc`, Non-Idle) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for st in GPU_STAGES:
        ev = kg4["gpu_stages"][st]
        lines.append(
            f"| `{st}` | `{ev['peak_vram_gib']:.4f}` | `{ev['peak_cpu_rss_gib']:.4f}` | `{ev['post_alloc_bytes']}` | `{ev['post_exit_mib']:.2f}` | `{ev['elapsed_s']:.1f}` | `{ev['avg_w']:.2f}` | `{ev['energy_wh']:.4f}` | `{ev['j_per_tok']:.5f}` (`{ev['tokens_processed']}` tok) | `{ev['temp_peak_c']:.1f}` | `{ev['throttle_mask_hex']}` (`{ev['throttle_documented_bits_hex']}`/`{ev['throttle_undocumented_laptop_bits_hex']}`, `{ev['throttle_nonidle_samples']}`) |"
        )
    lines.extend([
        "",
        f"- Pure-CPU bridge fitting peak RSS (`fit_bridges_cpu`): **`{kg4['cpu_bridges_rss_gib']:.4f} GiB`** (`< 2.5 GiB` cap).",
        f"- **NVML Throttle Bit Policy:** Standard public NVML mask pinned to `{kg4['nvml_documented_mask_hex']}` (`0x4 = SwPowerCap`); laptop-observed undocumented bit `{kg4['nvml_observed_laptop_undocumented_mask_hex']}` is explicitly flagged on `extract_*`, while all other undocumented bits (`0x200`, `0x800`, `>=0x1000`) fail closed.",
        f"- **Per-Stage Token Denominator Disclosure:** {prov['token_denom_cross_stage_note']}",
        "",
        "---",
        "",
        "## 3. Held-Out Geometric Bridge Comparison (`G1_GEOMETRIC_BRIDGE`, 28-Layer Mean Test $R^2$)",
        "",
        "| Direction | `Identity` | `Procrustes (sR)` | `Ridge (W_lin)` | `Oblique (P_obl)` | `Obl-Sym` | `Obl-Skew` | `RandOrth` | `LayerPerm` | `PairPerm` | `P_obl - sR` (i.i.d. / CBB 95% CI) | Rel NMSE Red (Ratio-of-Means / Mean-of-Ratios) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        d1 = kg1["directions"][dname]
        mr = d1["mean_test_r2_all_layers"]
        ci_iid = d1["iid_inference"]["bootstrap_r2_diff_ci95"]
        ci_cbb = d1["autocorr_adjusted_inference"]["cbb_r2_diff_ci95"]
        lines.append(
            f"| `{dname}` | `{mr['identity']:.4f}` | `{mr['procrustes_sr']:.4f}` | `{mr['ridge_wlin']:.4f}` | `{mr['oblique_pobl']:.4f}` | `{mr['oblique_sym_only']:.4f}` | `{mr['oblique_skew_only']:.4f}` | `{mr['random_orth_null']:.4f}` | `{mr['layer_perm_null']:.4f}` | `{mr['pair_perm_null']:.4f}` | `{d1['oblique_minus_procrustes_r2_mean']:+.4f}` (`[{ci_iid[0]:+.4f}, {ci_iid[1]:+.4f}]` / `[{ci_cbb[0]:+.4f}, {ci_cbb[1]:+.4f}]`) | `{100.0 * d1['oblique_nmse_rel_reduction_of_layer_means']:+.2f}%` / `{100.0 * d1['oblique_nmse_rel_reduction_mean_of_layer_ratios']:+.2f}%` |"
        )

    lines.extend([
        "",
        "### 3.1 Layer-Autocorrelation-Adjusted Inference & `P_obl` Subspace-Ridge Regime Audit (`n = 28`)",
        "",
        "| Direction | Lag-1 `ac1` | `n_eff` (raw / clamp) | Raw i.i.d. Holm `p` (NMSE) | NW-HAC Holm `p` (`L=3`, `df=27` / `n_eff`) | CBB / MBB Holm `p` (`b=5`) | `k_eff == m_eff` Layers (`max asym`) | `1b` Gate (`AC-adj` / `i.i.d.-only`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        d1 = kg1["directions"][dname]
        ii = d1["iid_inference"]
        ac = d1["autocorr_adjusted_inference"]
        reg = d1["oblique_projector_regime_audit"]
        lines.append(
            f"| `{dname}` | `{ac['ac1_lag1_r2_diff']:.4f}` | `{ac['n_eff_r2_diff_raw']:.2f}` / `{ac['n_eff_r2_diff']:.2f}` | `{_fmt_p(ii['holm_p_nmse_red'])}` | `{_fmt_p(ac['nw_hac_holm_p_nmse_red'])}` / `{_fmt_p(ac['nw_hac_neff_holm_p_nmse_red'])}` | `{_fmt_p(ac['cbb_holm_p_nmse_red'])}` / `{_fmt_p(ac['mbb_holm_p_nmse_red'])}` | `{reg['n_layers_k_eq_m']}/{reg['n_layers_total']}` (`{reg['max_p_obl_asym_frob']:.4f}`) | **`{_yn(d1['oblique_beats_procrustes_pass'])}`** / `{_yn(d1['oblique_beats_procrustes_iid_ratio_of_means_only_pass'])}` |"
        )
    total_k_eq_m = sum(kg1["directions"][d]["oblique_projector_regime_audit"]["n_layers_k_eq_m"] for d in DIRECTIONS)
    total_dir_layers = sum(kg1["directions"][d]["oblique_projector_regime_audit"]["n_layers_total"] for d in DIRECTIONS)
    lines.extend([
        "",
        f"- **Subspace-Ridge Regime Disclosure:** `{total_k_eq_m}/{total_dir_layers}` `(direction, layer)` fits selected `rank_k_eff == m_eff` (`P_obl = I_m`, `p_obl_asym_frob = 0.0`, `p_obl_opnorm = 1.0`), reducing `oblique_pobl` on those layers to a full-rank PCA-subspace Ridge residual on top of `sR` rather than a strict `k < m` non-normal oblique Schur projector.",
        f"- **Autocorrelation & NMSE Disclosure (`base_to_inst`):** Lag-1 autocorrelation `ac1 = {b2i_ac['ac1_lag1_r2_diff']:.4f}` (`n_eff_raw = {b2i_ac['n_eff_r2_diff_raw']:.2f}`); naive i.i.d. NMSE Holm `p = {_fmt_p(b2i_ii['holm_p_nmse_red'])}` on ratio-of-means NMSE (`{100.0 * b2i_d1['oblique_nmse_rel_reduction_of_layer_means']:+.2f}%`), whereas mean-of-per-layer-ratios NMSE is `{100.0 * b2i_d1['oblique_nmse_rel_reduction_mean_of_layer_ratios']:+.2f}%`, Newey-West/Bartlett HAC (`L={b2i_ac['nw_hac_lag']}`) Holm `p = {_fmt_p(b2i_ac['nw_hac_holm_p_nmse_red'])}` (`n_eff`-df Holm `p = {_fmt_p(b2i_ac['nw_hac_neff_holm_p_nmse_red'])}`), and CBB/MBB (`b={b2i_ac['cbb_block_len']}`) Holm `p = {_fmt_p(b2i_ac['cbb_holm_p_nmse_red'])}` / `{_fmt_p(b2i_ac['mbb_holm_p_nmse_red'])}`.",
        "",
        "---",
        "",
        "## 4. Layer-Wise Curl / SwiGLU `D3` Shift Tracking & `mKNN` Crossover (`G2_CURL_SHIFT_TRACKING`)",
        "",
        "| Direction | Predictor Shift | `vs R^2 Gap` $\\rho_s$ (i.i.d. / Blk Holm `p`) | `vs KL Gap` $\\rho_s$ (i.i.d. / Blk Holm `p`) | `Raw Mean vs R^2 Gap` [Non-Gated] $\\rho_s$ (`p_iid` / `p_blk` / `n_eff`) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        d2 = kg2["directions"][dname]
        for pk in ("skew_ratio", "full_d_skew_tan", "henrici_nn", "d3_bending", "gate_up_comm"):
            cr2 = d2["shift_vs_r2_gap"][pk]
            ckl = d2["shift_vs_kl_gap"][pk]
            cm = d2["raw_mean_vs_r2_gap"][pk]
            lines.append(
                f"| `{dname}` | `{pk}` | `{cr2['spearman_rho']:+.4f}` (`{_fmt_p(cr2['holm_p'])}` / `{_fmt_p(cr2['block_perm_holm_p'])}`) | `{ckl['spearman_rho']:+.4f}` (`{_fmt_p(ckl['holm_p'])}` / `{_fmt_p(ckl['block_perm_holm_p'])}`) | `{cm['spearman_rho']:+.4f}` (`{_fmt_p(cm['perm_p'])}` / `{_fmt_p(cm['block_perm_p'])}` / `n_eff={cm['n_eff']:.1f}`) |"
            )

    lines.extend([
        "",
        "### 4.1 Plato's Key `mKNN(k=10)` vs. Functional Factual-Swap Depth Crossover",
        "",
        "| Direction | `mKNN` Peak Layer (Depth) | `mKNN` Peak | Swap at `mKNN` Peak | Functional Peak Layer (Depth) | Peak Swap (`sR` / `P_obl`) | `mKNN` vs Swap $\\rho_s$ (`p_iid` / `p_blk` / `p_circ` / `n_eff`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        mx = kg2["directions"][dname]["mknn_crossover"]
        lines.append(
            f"| `{dname}` | `L{mx['mknn_peak_layer']}` (`{100.0 * mx['mknn_peak_depth_frac']:.1f}%`) | `{mx['mknn_peak_value']:.4f}` | `{100.0 * mx['swap_at_mknn_peak_procrustes']:.1f}%` | `L{mx['func_peak_layer_procrustes']}` (`{100.0 * mx['func_peak_depth_frac_procrustes']:.1f}%`) | `{100.0 * mx['func_peak_swap_procrustes']:.1f}%` / `{100.0 * mx['func_peak_swap_oblique']:.1f}%` | `{mx['mknn_vs_func_swap_spearman_rho']:+.4f}` (`{_fmt_p(mx['mknn_vs_func_swap_perm_p'])}` / `{_fmt_p(mx['mknn_vs_func_swap_block_perm_p'])}` / `{_fmt_p(mx['mknn_vs_func_swap_circ_shift_p'])}` / `n_eff={mx['mknn_vs_func_swap_n_eff']:.2f}`) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Zero-Shot Cross-Model Hidden-State Grafting (`G3_ZERO_SHOT_GRAFTING`)",
        "",
        "### 5.1 Val-Selected Optimal Layer (`l_val*`, Zero Test Leakage) & Deep-Layer Self-Swap Geometry",
        "",
        "| Direction (`l_val*`) | Method | Held-Out KL | Top-1 Rec | Top-1 Don | Factual Acc | IOI Acc | Factual Swap Top-1 | IOI Swap Top-1 | Self-Swap at `l_val*` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        d3 = kg3["directions"][dname]
        vl = d3["val_selected_layer"]
        ss = d3["self_swap_at_val_layer"]
        ss_str = f"`{100.0 * ss['factual_swap_top1']:.1f}%` / `{100.0 * ss['ioi_swap_top1']:.1f}%`"
        for mname in BRIDGE_METHODS:
            st = d3["val_layer_methods"][mname]
            lines.append(
                f"| `{dname}` (`L{vl}`) | `{mname}` | `{st['heldout_kl_mean']:.4f}` | `{100.0 * st['top1_agree_recipient']:.1f}%` | `{100.0 * st['top1_agree_donor']:.1f}%` | `{100.0 * st['factual_clean_acc']:.1f}%` | `{100.0 * st['ioi_clean_acc']:.1f}%` | `{100.0 * st['factual_swap_top1']:.1f}%` | `{100.0 * st['ioi_swap_top1']:.1f}%` | {ss_str} |"
            )

    lines.extend([
        "",
        "#### Peak-Layer & Deep-Layer (`L22..L27`) Self-Swap vs. Bridge Swap Ceiling",
        "",
        "| Direction | Zero Self-Swap Band | Peak Self-Swap (Fact / IOI) | `L22` Self / `sR` / `P_obl` (Fact) | `L24` Self / `sR` / `P_obl` (Fact) | `L26` Self / `sR` / `P_obl` (Fact) | `L27` Self / `sR` / `P_obl` (Fact) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        dp = kg3["directions"][dname]["self_swap_depth_profile"]
        dl = dp["deep_layers_l22_l27"]

        def _fmt_dl(lk: str) -> str:
            if lk not in dl:
                return "`n/a`"
            r = dl[lk]
            return f"`{100.0 * r['self_swap_factual']:.1f}%` / `{100.0 * r['procrustes_sr_factual_swap']:.1f}%` / `{100.0 * r['oblique_pobl_factual_swap']:.1f}%`"

        lines.append(
            f"| `{dname}` | `{dp['zero_self_swap_band']}` | `L{dp['peak_factual_self_swap_layer']}: {100.0 * dp['peak_factual_self_swap_top1']:.1f}%` / `L{dp['peak_ioi_self_swap_layer']}: {100.0 * dp['peak_ioi_self_swap_top1']:.1f}%` | {_fmt_dl('L22')} | {_fmt_dl('L24')} | {_fmt_dl('L26')} | {_fmt_dl('L27')} |"
        )
    b2i_dp = kg3["directions"]["base_to_inst"]["self_swap_depth_profile"]
    i2b_dp = kg3["directions"]["inst_to_base"]["self_swap_depth_profile"]
    lines.extend([
        "",
        f"- **Self-Swap & `l_val*` Geometry Note:** Grafting replaces only the final-position (`last_pos`) layer hidden state while keeping clean recipient prefix KV intact above layer `l`; recipient attention therefore overwrites counterfactual edits in the zero self-swap band (`base_to_inst`: `{b2i_dp['zero_self_swap_band']}`, `inst_to_base`: `{i2b_dp['zero_self_swap_band']}`), whereas deeper layers recover peak factual self-swap `{100.0 * b2i_dp['peak_factual_self_swap_top1']:.1f}%` (`L{b2i_dp['peak_factual_self_swap_layer']}`) / `{100.0 * i2b_dp['peak_factual_self_swap_top1']:.1f}%` (`L{i2b_dp['peak_factual_self_swap_layer']}`). Selected `l_val*` (`L{kg3['directions']['base_to_inst']['val_selected_layer']}` / `L{kg3['directions']['inst_to_base']['val_selected_layer']}`) reflects the Val objective (`{VAL_LAYER_OBJECTIVE_DESC}`).",
        "",
        "### 5.2 Functional Middle-Layer Average (`L5..L22`) & Oblique vs. Procrustes Paired Tests",
        "",
        "| Direction | `Identity` KL / Top-1 | `Procrustes` KL / Top-1 | `Ridge` KL / Top-1 | `Oblique` KL / Top-1 | `RandOrth` KL / Top-1 | `LayerPerm` KL / Top-1 | `P_obl` Mid KL Rel Red (`4`-Test / `8`-Test Holm `p`) | `l_val*` `ld_rec` (`P_obl` vs `Id`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname in DIRECTIONS:
        d3 = kg3["directions"][dname]
        ms = d3["mid_layers_5_22_mean"]
        ot = d3["oblique_vs_procrustes_tests"]
        h8 = ot["cross_direction_8test_holm_p"]
        lines.append(
            f"| `{dname}` | `{ms['identity']['heldout_kl_mean']:.4f}` / `{100.0 * ms['identity']['top1_agree_recipient']:.1f}%` | `{ms['procrustes_sr']['heldout_kl_mean']:.4f}` / `{100.0 * ms['procrustes_sr']['top1_agree_recipient']:.1f}%` | `{ms['ridge_wlin']['heldout_kl_mean']:.4f}` / `{100.0 * ms['ridge_wlin']['top1_agree_recipient']:.1f}%` | `{ms['oblique_pobl']['heldout_kl_mean']:.4f}` / `{100.0 * ms['oblique_pobl']['top1_agree_recipient']:.1f}%` | `{ms['random_orth_null']['heldout_kl_mean']:.4f}` / `{100.0 * ms['random_orth_null']['top1_agree_recipient']:.1f}%` | `{ms['layer_perm_null']['heldout_kl_mean']:.4f}` / `{100.0 * ms['layer_perm_null']['top1_agree_recipient']:.1f}%` | `{100.0 * ot['mid_kl_rel_red']:+.2f}%` (`{_fmt_p(ot['mid_kl_holm_p'])}` / `{_fmt_p(h8['mid_kl'])}`) | `{ot['oblique_ld_rec_val_layer']:.4f}` vs `{ot['identity_ld_rec_val_layer']:.4f}` (`no_reg={ot['no_regress_ld_rec_val_layer']}`) |"
        )
    lines.extend([
        "",
        "### 5.3 Provenance & Audit Caveats (Corpus v1 & Tomography JVP)",
        "",
        f"- **Corpus v1 Disjointness (`Protocol §1` vs. Secondary Overlaps):** `0` subject-entity leaks and `0` prompt-string leaks across Train/Val/Test; secondary v1 audit logs `{prov['corpus_v1_secondary_audit']['answer_in_test_subject_overlap_count']}` unique split/relation answer-in-Test-subject pairs, `{prov['corpus_v1_secondary_audit']['test_subject_subword_overlap_count']}` subword substrings, and `{prov['corpus_v1_secondary_audit']['train_subject_in_test_general_overlap_count']}` Train antonym word in Test general template. {prov['corpus_v1_swap_pair_len_note']}",
        f"- **Tomography JVP Note:** {prov['tomography_jvp_note']}",
        "",
    ])
    return "\n".join(lines)


def _load_all_receipts(arm_dir: Path) -> dict[str, dict[str, Any]]:
    receipts: dict[str, dict[str, Any]] = {}
    for st in ALL_STAGES:
        p = arm_dir / f"metrics_{st}.json"
        raw = read_regular_bytes_nofollow(p).decode("utf-8")
        receipts[st] = loads_strict_json(raw)
    return receipts


def _load_arm3_qwen_tomo(arm_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    arm3_dir = arm_dir.parent / "real-llm-tomography"
    rb = loads_strict_json(read_regular_bytes_nofollow(arm3_dir / "metrics_qwen_base.json").decode("utf-8"))
    ri = loads_strict_json(read_regular_bytes_nofollow(arm3_dir / "metrics_qwen_inst.json").decode("utf-8"))
    return rb["observational"]["factual"]["per_layer_mean"], ri["observational"]["factual"]["per_layer_mean"]


def run_assemble_mode(arm_dir: Path, staging_dir: Path | None) -> dict[str, Any]:
    anchors = verify_all_anchors(arm_dir)
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    receipts = _load_all_receipts(arm_dir)
    a3_b, a3_i = _load_arm3_qwen_tomo(arm_dir)
    script_sha = sha256_file(Path(__file__).resolve())
    staging_cleaned = check_staging_clean(staging_dir)

    verdict = derive_verdict_from_receipts(
        arm_dir,
        receipts,
        anchors=anchors,
        hygiene=hygiene,
        arm3_base_tomo=a3_b,
        arm3_inst_tomo=a3_i,
        script_sha256=script_sha,
        staging_cleaned=staging_cleaned,
    )
    report_md = render_stage1_report(verdict)
    atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict))
    atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, report_md)
    # Re-scan hygiene after writing final artifacts so hygiene_files_scanned matches on-disk count!
    hygiene2 = audit_arm_workspace_hygiene(arm_dir)
    if hygiene2["files_scanned"] != hygiene["files_scanned"]:
        verdict = derive_verdict_from_receipts(
            arm_dir,
            receipts,
            anchors=anchors,
            hygiene=hygiene2,
            arm3_base_tomo=a3_b,
            arm3_inst_tomo=a3_i,
            script_sha256=script_sha,
            staging_cleaned=staging_cleaned,
        )
        report_md = render_stage1_report(verdict)
        atomic_write_text_nofollow(arm_dir / VERDICT_FILENAME, dumps_canonical_json(verdict))
        atomic_write_text_nofollow(arm_dir / REPORT_FILENAME, report_md)
    return {
        "mode": "assemble",
        "overall_outcome": verdict["overall_outcome"],
        "overall_pass": verdict["overall_pass"],
        "verdict_sha256": sha256_file(arm_dir / VERDICT_FILENAME),
        "report_sha256": sha256_file(arm_dir / REPORT_FILENAME),
        "payload_sha256": verdict["payload_sha256"],
    }


def run_check_mode(arm_dir: Path, staging_dir: Path | None) -> dict[str, Any]:
    """Offline CPU rederivation & strict-type parity check (decouples integrity exit 0 from falsified verdict)."""
    anchors = verify_all_anchors(arm_dir)
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    require(hygiene["hygiene_ok"], f"Workspace hygiene failed: {hygiene['issues']}", "HYGIENE_FAILED")
    receipts = _load_all_receipts(arm_dir)
    a3_b, a3_i = _load_arm3_qwen_tomo(arm_dir)
    script_sha = sha256_file(Path(__file__).resolve())
    staging_cleaned = check_staging_clean(staging_dir)

    rederived = derive_verdict_from_receipts(
        arm_dir,
        receipts,
        anchors=anchors,
        hygiene=hygiene,
        arm3_base_tomo=a3_b,
        arm3_inst_tomo=a3_i,
        script_sha256=script_sha,
        staging_cleaned=staging_cleaned,
    )
    disk_verdict = loads_strict_json(read_regular_bytes_nofollow(arm_dir / VERDICT_FILENAME).decode("utf-8"))
    ok_eq, diff_msg = _strict_json_eq(rederived, disk_verdict)
    require(ok_eq, f"Rederived verdict mismatch: {diff_msg}", "VERDICT_PARITY_MISMATCH")
    require(
        canonical_json_bytes(rederived) == canonical_json_bytes(disk_verdict),
        "Canonical JSON byte mismatch",
        "CANONICAL_BYTES_MISMATCH",
    )
    core_no_sha = {k: v for k, v in disk_verdict.items() if k != "payload_sha256"}
    recomputed_sha = sha256_bytes(canonical_json_bytes(core_no_sha))
    require(
        recomputed_sha == disk_verdict["payload_sha256"],
        f"payload_sha256 mismatch: {recomputed_sha} != {disk_verdict['payload_sha256']}",
        "PAYLOAD_SHA_MISMATCH",
    )
    expected_report = render_stage1_report(rederived)
    disk_report = read_regular_bytes_nofollow(arm_dir / REPORT_FILENAME).decode("utf-8")
    require(expected_report == disk_report, "REPORT.md mismatch against deterministic renderer", "REPORT_PARITY_MISMATCH")
    return {
        "mode": "check",
        "integrity_status": "PASS",
        "overall_outcome": disk_verdict["overall_outcome"],
        "overall_pass": disk_verdict["overall_pass"],
        "kill_gates_pass": {k: v["pass"] for k, v in disk_verdict["kill_gates"].items()},
        "payload_sha256": disk_verdict["payload_sha256"],
        "verdict_sha256": sha256_file(arm_dir / VERDICT_FILENAME),
        "report_sha256": sha256_file(arm_dir / REPORT_FILENAME),
        "hygiene_ok": hygiene["hygiene_ok"],
    }


# =============================================================================
# 7. CPU Self-Test, Synthetic Torch Self-Test, & Domain-Valid R5 --test Suite
# =============================================================================

def run_cpu_selftest(arm_dir: Path) -> dict[str, Any]:
    """Phase 1A pure-CPU self-test: anchors, hygiene, tokenizer 1-token check, exact Schur/Sylvester & bridge math."""
    from transformers import AutoTokenizer

    anchors = verify_all_anchors(arm_dir)
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    require(hygiene["hygiene_ok"], f"Hygiene issues: {hygiene['issues']}", "HYGIENE_FAILED")

    # Verify both Base & Instruct tokenizers match and encode every single target/foil to 1 token.
    snap_b = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B")
    snap_i = _resolve_hf_snapshot("models--Qwen--Qwen2.5-1.5B-Instruct")
    require(
        sha256_file(_resolve_hf_blob(snap_b, "tokenizer.json")) == sha256_file(_resolve_hf_blob(snap_i, "tokenizer.json")),
        "Base and Instruct tokenizer.json differ",
        "TOKENIZER_MISMATCH",
    )
    tok = AutoTokenizer.from_pretrained(str(snap_b), local_files_only=True, use_fast=True)
    items, swap_pairs, corpus_meta = build_disjoint_corpus()
    enc = encode_corpus(tok, items)
    require(len(enc["input_ids"]) == len(items) and len(swap_pairs) == 64, "Bad corpus encoding", "CORPUS_ENC_FAIL")

    # Mathematical invariant 1: Real Schur + Sylvester exact oblique biorthogonal projector
    nn_mat = np.array(
        [
            [2.0, 5.0, 0.4, 0.0, 0.1, 0.0],
            [-0.4, 1.8, 3.5, 0.2, 0.0, 0.0],
            [0.0, -0.2, 0.9, 2.2, 0.1, 0.0],
            [0.1, 0.0, -0.3, 0.6, 1.5, 0.0],
            [0.0, 0.0, 0.0, -0.1, 0.2, 0.8],
            [0.0, 0.0, 0.0, 0.0, -0.1, 0.1],
        ],
        dtype=np.float64,
    )
    sch = compute_real_schur_oblique_projector(nn_mat, rank_k=2)
    require(sch["ok"] is True, f"Real Schur failed: {sch}", "SCHUR_FAIL")
    p_obl = sch["p_obl"]
    comm_err = float(np.linalg.norm(p_obl @ nn_mat - nn_mat @ p_obl, "fro"))
    require(sch["idempotence_err"] < 1e-12, f"Idempotence err too high: {sch['idempotence_err']}", "SCHUR_IDEM_FAIL")
    require(sch["biortho_err"] < 1e-12, f"Biorthogonality err too high: {sch['biortho_err']}", "SCHUR_BIORTH_FAIL")
    require(comm_err < 1e-11, f"Commutation err too high: {comm_err}", "SCHUR_COMM_FAIL")
    require(sch["p_obl_opnorm"] > 1.05 and sch["p_obl_asym_frob"] > 0.2, "Non-normal matrix must yield strictly oblique P_obl", "SCHUR_NOT_OBLIQUE")

    # Symmetric matrix => strictly orthogonal P_obl (asym == 0, opnorm == 1)
    sym_mat = 0.5 * (nn_mat + nn_mat.T)
    sch_sym = compute_real_schur_oblique_projector(sym_mat, rank_k=2)
    require(sch_sym["ok"] is True and sch_sym["p_obl_asym_frob"] < 1e-12 and abs(sch_sym["p_obl_opnorm"] - 1.0) < 1e-12, "Symmetric matrix must give orthogonal projector", "SCHUR_SYM_FAIL")

    # Mathematical invariant 2: Synthetic orthogonal vs non-normal oblique bridge recovery
    rng = np.random.default_rng(261999)
    d_syn = 24
    z_a_all = rng.standard_normal((260, d_syn))
    r_true = sample_haar_orthogonal(d_syn, 262001)
    # Case A: Pure orthogonal transport => Procrustes and Oblique both achieve R^2 > 0.9999, gap ~ 0
    z_b_orth = 1.7 * (z_a_all @ r_true.T) + 0.5
    z_perm = rng.standard_normal((260, d_syn))
    fit_orth = fit_layer_bridges(
        z_a_all[:160], z_b_orth[:160], z_a_all[160:210], z_b_orth[160:210], z_a_all[210:], z_b_orth[210:],
        z_perm[:160], z_perm[210:], layer_idx=0, direction_seed=262005, subspace_m=16, oblique_ranks=(4, 8, 16),
    )["summary"]
    require(fit_orth["test_r2"]["procrustes_sr"] > 0.9999, f"Orth Procrustes failed: {fit_orth['test_r2']}", "SYN_ORTH_FAIL")
    require(abs(fit_orth["oblique_minus_procrustes_r2"]) < 1e-3, f"Orth oblique gap non-zero: {fit_orth['oblique_minus_procrustes_r2']}", "SYN_ORTH_GAP_FAIL")

    # Case B: Low-rank non-normal skew + anisotropic shear => Oblique strictly beats Procrustes!
    u_sh = sample_haar_orthogonal(d_syn, 262002)[:, :4]
    v_sh = sample_haar_orthogonal(d_syn, 262003)[:, :4]
    shear_mat = np.eye(d_syn) + 2.5 * (u_sh @ v_sh.T)
    z_b_obl = (1.3 * (z_a_all @ r_true.T)) @ shear_mat.T - 0.3
    fit_obl = fit_layer_bridges(
        z_a_all[:160], z_b_obl[:160], z_a_all[160:210], z_b_obl[160:210], z_a_all[210:], z_b_obl[210:],
        z_perm[:160], z_perm[210:], layer_idx=1, direction_seed=262006, subspace_m=24, oblique_ranks=(4, 8, 16, 24),
    )["summary"]
    require(
        fit_obl["test_r2"]["oblique_pobl"] > 0.99 and fit_obl["oblique_minus_procrustes_r2"] > 0.15,
        f"Oblique bridge failed to beat Procrustes on non-normal synthetic transport: {fit_obl['test_r2']}",
        "SYN_OBL_FAIL",
    )
    require(
        fit_obl["test_r2"]["oblique_pobl"] > fit_obl["test_r2"]["random_orth_null"] + 0.5,
        "Oblique bridge did not beat random_orth_null on synthetic data",
        "SYN_NULL_FAIL",
    )

    # Check exact mKNN = 1.0 on orthogonal transform
    mknn_orth = compute_mknn(z_a_all[210:], (z_a_all[210:] @ r_true.T), k=5)
    require(abs(mknn_orth - 1.0) < 1e-12, f"mKNN should be 1.0 under orthogonal map, got {mknn_orth}", "MKNN_ORTH_FAIL")

    # Verify strict_rank_lt_m=True yields strict k_eff < m_eff non-normal oblique projector (P2-9)
    fit_obl_strict = fit_layer_bridges(
        z_a_all[:160], z_b_obl[:160], z_a_all[160:210], z_b_obl[160:210], z_a_all[210:], z_b_obl[210:],
        z_perm[:160], z_perm[210:], layer_idx=2, direction_seed=262007, subspace_m=24, oblique_ranks=(4, 8, 16, 24),
        strict_rank_lt_m=True,
    )["summary"]
    require(
        fit_obl_strict["oblique_cfg"]["rank_k_eff"] < fit_obl_strict["oblique_cfg"]["m_eff"]
        and fit_obl_strict["oblique_cfg"]["projector_regime"] == "strict_oblique_schur_k_lt_m",
        f"strict_rank_lt_m failed: {fit_obl_strict['oblique_cfg']}",
        "STRICT_OBL_RANK_FAIL",
    )

    # Verify strict_v2_disjoint=True corpus has 0 secondary overlaps & 0/64 swap-pair token length mismatches (P2-7)
    items_v2, swaps_v2, _ = build_disjoint_corpus(strict_v2_disjoint=True)
    enc_v2 = encode_corpus(tok, items_v2)
    audit_v2 = audit_corpus_disjointness_and_lengths(items_v2, swaps_v2, enc=enc_v2)
    require(
        audit_v2["answer_in_test_subject_overlap_count"] == 0
        and audit_v2["test_subject_subword_overlap_count"] == 0
        and audit_v2["train_subject_in_test_general_overlap_count"] == 0
        and audit_v2["swap_pair_token_len_mismatch_count"] == 0,
        f"strict_v2_disjoint corpus audit failed: {audit_v2}",
        "STRICT_V2_CORPUS_FAIL",
    )

    return {
        "mode": "cpu_selftest",
        "status": "PASS",
        "anchors": anchors,
        "corpus_meta": {k: v for k, v in corpus_meta.items() if k != "tomo_gids"},
        "strict_v2_corpus_audit_clean": True,
        "schur_idempotence_err": _norm_f(sch["idempotence_err"], 12),
        "schur_biortho_err": _norm_f(sch["biortho_err"], 12),
        "schur_comm_err": _norm_f(comm_err, 12),
        "schur_p_obl_opnorm": _norm_f(sch["p_obl_opnorm"], 6),
        "syn_orth_procrustes_r2": fit_orth["test_r2"]["procrustes_sr"],
        "syn_obl_procrustes_r2": fit_obl["test_r2"]["procrustes_sr"],
        "syn_obl_pobl_r2": fit_obl["test_r2"]["oblique_pobl"],
        "syn_obl_gain": fit_obl["oblique_minus_procrustes_r2"],
        "syn_obl_strict_k_eff": fit_obl_strict["oblique_cfg"]["rank_k_eff"],
        "mknn_orth_exact": _norm_f(mknn_orth, 6),
        "hygiene_ok": hygiene["hygiene_ok"],
    }


def run_torch_selftest(arm_dir: Path) -> dict[str, Any]:
    """Phase 1B synthetic tiny Qwen2ForCausalLM end-to-end loader, tomography, bridge, & grafting self-test."""
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(26142)
    dev = torch.device("cpu")
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    eager_model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)
    eager_model.eval()

    # 1. Verify direct meta + safe_open loader achieves exact 0.0 logit delta vs HF AutoModelForCausalLM.from_pretrained!
    from transformers import AutoModelForCausalLM
    with tempfile.TemporaryDirectory(prefix="platos_key_tselftest_") as tmpd:
        td = Path(tmpd)
        cfg.save_pretrained(str(td))
        # Save exact non-duplicate parameters (excluding tied lm_head.weight, matching HF Qwen2.5 layout!)
        sd = {k: v.detach().cpu().contiguous() for k, v in eager_model.state_dict().items() if k != "lm_head.weight"}
        save_file(sd, str(td / "model.safetensors"))
        hf_ref_model = AutoModelForCausalLM.from_pretrained(str(td), local_files_only=True, dtype=torch.bfloat16).to(dev)
        hf_ref_model.eval()
        loaded_model = load_qwen2_direct_to_device(td, dev, dtype=torch.bfloat16)

        rng_t = np.random.default_rng(26143)
        sample_ids = torch.tensor(rng_t.integers(2, 120, size=(3, 7)), dtype=torch.long)
        with torch.no_grad():
            lg_eager = hf_ref_model(input_ids=sample_ids, use_cache=False).logits.float()
            lg_loaded = loaded_model(input_ids=sample_ids, use_cache=False).logits.float()
        del hf_ref_model
        loader_max_diff = float((lg_eager - lg_loaded).abs().max().item())
        require(loader_max_diff < 1e-6, f"Direct safetensors loader mismatch: {loader_max_diff}", "LOADER_PARITY_FAIL")

        # 2. Verify right-padded batching gives identical last-token logits vs batch_size=1!
        seqs = [[int(x) for x in rng_t.integers(2, 120, size=ln)] for ln in (5, 8, 6)]
        ids_p, mask_p, last_p = _pad_batch_right(seqs, pad_id=0, device=dev)
        with torch.no_grad():
            lg_batched = loaded_model(input_ids=ids_p, attention_mask=mask_p, use_cache=False).logits.float()
            max_pad_diff = 0.0
            for b, s in enumerate(seqs):
                lg_1 = loaded_model(input_ids=torch.tensor([s], dtype=torch.long), use_cache=False).logits[0, -1].float()
                max_pad_diff = max(max_pad_diff, float((lg_batched[b, last_p[b]] - lg_1).abs().max().item()))
        require(max_pad_diff < 1e-2, f"Right-pad batch parity failed: {max_pad_diff}", "PAD_PARITY_FAIL")

        # 3. Verify layer Jacobian tomography + SwiGLU D3 & commutator run cleanly with finite outputs!
        probes = make_orthonormal_probes(32, 6, 26144)
        ids_1 = torch.tensor([seqs[1]], dtype=torch.long)
        pos_1 = torch.arange(len(seqs[1]), dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            h0 = loaded_model.model.embed_tokens(ids_1)
            pe0 = loaded_model.model.rotary_emb(h0, pos_1)
        tomo0 = compute_layer_jacobian_and_d3(loaded_model.model.layers[0], h0, pe0, probes, n_jac_probes=6, n_d3_probes=3)
        for mk, mv in tomo0.items():
            require(math.isfinite(mv) and mv >= 0.0, f"Invalid tomography metric {mk}={mv}", "TOMO_INVALID")

        # 3b. Verify exact double-reverse Pearlmutter JVP matches analytical Jacobian on float32 layer (P2-8)!
        f32_model = Qwen2ForCausalLM(cfg).eval().float()
        with torch.no_grad():
            h0_f32 = f32_model.model.embed_tokens(ids_1)
            pe0_f32 = f32_model.model.rotary_emb(h0_f32, pos_1)
        layer0_f32 = f32_model.model.layers[0]
        h_pref_f32 = h0_f32[:, :-1, :].detach()
        h_last_f32 = h0_f32[0, -1, :].detach()
        q0_f32 = torch.from_numpy(probes[0]).float()

        def _delta_f32(v_in: torch.Tensor) -> torch.Tensor:
            seq_c = torch.cat([h_pref_f32, v_in.view(1, 1, -1)], dim=1)
            out_c = layer0_f32(seq_c, position_embeddings=pe0_f32)
            ho_c = out_c[0] if isinstance(out_c, tuple) else out_c
            return ho_c[0, -1] - v_in

        with sdpa_kernel(SDPBackend.MATH):
            jac_exact = torch.autograd.functional.jacobian(_delta_f32, h_last_f32)
            jvp_exact = jac_exact @ q0_f32
            with torch.enable_grad():
                xv = h_last_f32.clone().requires_grad_(True)
                yv = _delta_f32(xv)
                uv = torch.zeros_like(yv, requires_grad=True)
                gxv = torch.autograd.grad(torch.dot(yv, uv), xv, create_graph=True)[0]
                jvp_drev = torch.autograd.grad(torch.dot(gxv, q0_f32), uv)[0].detach()
        jvp_max_err = float((jvp_drev - jvp_exact).abs().max().item())
        require(jvp_max_err < 1e-5, f"Exact double-reverse JVP mismatch: {jvp_max_err}", "JVP_PARITY_FAIL")
        del f32_model

        # 4. Verify grafting with recipient's OWN clean hidden state yields exact KL == 0.0!
        h_cap: list[torch.Tensor] = []

        def _cap(_m: nn.Module, _i: Any, o: Any) -> None:
            h_cap.append((o[0] if isinstance(o, tuple) else o).detach())

        hh = loaded_model.model.layers[1].register_forward_hook(_cap)
        with torch.no_grad():
            lg_clean = loaded_model(input_ids=ids_p, attention_mask=mask_p, use_cache=False).logits[torch.arange(3), last_p, :].float()
        hh.remove()
        own_h = h_cap[0][torch.arange(3), last_p, :].clone()

        def _graft_own(_m: nn.Module, _i: Any, o: Any) -> Any:
            if isinstance(o, tuple):
                h = o[0].clone()
                h[torch.arange(3), last_p, :] = own_h
                return (h,) + o[1:]
            h = o.clone()
            h[torch.arange(3), last_p, :] = own_h
            return h

        hg = loaded_model.model.layers[1].register_forward_hook(_graft_own)
        with torch.no_grad():
            lg_self_graft = loaded_model(input_ids=ids_p, attention_mask=mask_p, use_cache=False).logits[torch.arange(3), last_p, :].float()
        hg.remove()
        logp_c = F.log_softmax(lg_clean, dim=-1)
        logp_g = F.log_softmax(lg_self_graft, dim=-1)
        self_graft_kl = float(torch.sum(torch.exp(logp_c) * (logp_c - logp_g), dim=-1).abs().max().item())
        require(self_graft_kl < 1e-6, f"Self-graft KL must be 0, got {self_graft_kl}", "SELF_GRAFT_KL_FAIL")

        # Verify CUDA memory_allocated == 0 if CUDA available (still CPU here).
        del loaded_model, eager_model
        gc.collect()

    return {
        "mode": "torch_selftest",
        "status": "PASS",
        "loader_max_logit_diff": _norm_f(loader_max_diff, 8),
        "right_pad_max_logit_diff": _norm_f(max_pad_diff, 6),
        "self_graft_exact_kl": _norm_f(self_graft_kl, 8),
        "exact_jvp_max_err": _norm_f(jvp_max_err, 8),
        "mock_layer0_tomo": {k: _norm_f(v, 6) for k, v in tomo0.items()},
    }


def _build_synthetic_valid_receipts(arm_dir: Path, anchors: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build domain-valid synthetic 28-layer receipts so R5 --test works both pre-GPU and post-GPU."""
    n_layers = 28
    rng = np.random.default_rng(261950)

    def _mk_nvml(toks: int) -> dict[str, Any]:
        return {
            "telemetry_complete": True,
            "error": None,
            "duration_s": 42.5,
            "tokens_processed": toks,
            "token_denom_convention": TOKEN_DENOM_CONVENTION,
            "nvml_samples": 850,
            "nvml_hz": 20.0,
            "nvml_avg_power_w": 68.5,
            "nvml_peak_power_w": 92.0,
            "nvml_temp_mean_c": 66.0,
            "nvml_temp_peak_c": 73.0,
            "nvml_peak_vram_mib": 4120.0,
            "nvml_poll_ok_cnt": 850,
            "nvml_poll_fail_cnt": 0,
            "nvml_throttle_ok_cnt": 850,
            "nvml_throttle_fail_cnt": 0,
            "nvml_throttle_reasons_mask_hex": "0x404",
            "nvml_throttle_nonidle_samples": 120,
            "energy_integration_method": "trapezoidal_timestamped",
            "energy_wh_run": 0.8087,
            "energy_j_per_tok": 0.025,
            "energy_tok_per_j": 40.0,
            "energy_control_tag": ENERGY_CONTROL_TAG,
            "energy_disclaimer": ENERGY_DISCLAIMER,
        }

    def _mk_rt() -> dict[str, Any]:
        return {
            "elapsed_s": 42.5,
            "peak_vram_gib": 4.02,
            "peak_cpu_rss_gib": 1.35,
            "post_teardown_allocated_bytes": 0,
            "in_proc_post_teardown_nvidia_smi_mib": 2.0,
            "post_teardown_nvidia_smi_mib": 2.0,
            "post_teardown_verified_in_parent": True,
        }

    # Build synthetic tomography where curl shift rises monotonically with depth in lockstep with oblique gap.
    tomo_b, tomo_i = [], []
    for l in range(n_layers):
        frac = float(l) / 27.0
        base_sk = 0.45 + 0.10 * frac
        shift_sk = 0.02 + 0.14 * frac + 0.005 * float(rng.standard_normal())
        tomo_b.append({
            "layer": l, "skew_ratio": _norm_f(base_sk, 6), "full_d_skew_tan": _norm_f(base_sk + 0.05, 6),
            "henrici_nn": _norm_f(0.5 + 0.05 * frac, 6), "jac_obl_orth_gap": 0.8,
            "d3_bending": _norm_f(5.0 + frac, 6), "gate_up_comm": _norm_f(0.4 + 0.05 * frac, 6),
        })
        tomo_i.append({
            "layer": l, "skew_ratio": _norm_f(base_sk + shift_sk, 6), "full_d_skew_tan": _norm_f(base_sk + 0.05 + shift_sk, 6),
            "henrici_nn": _norm_f(0.5 + 0.05 * frac + 0.5 * shift_sk, 6), "jac_obl_orth_gap": 0.85,
            "d3_bending": _norm_f(5.0 + frac + 3.0 * shift_sk, 6), "gate_up_comm": _norm_f(0.4 + 0.05 * frac + 0.3 * shift_sk, 6),
        })

    ext_b = {
        "schema": SCHEMA_EXTRACT, "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
        "num_layers": n_layers, "hidden_size": 1536, "per_layer_tomo": tomo_b,
        "clean_test_summary": {"factual_acc": 0.9, "factual_mean_logit_diff": 4.0, "ioi_acc": 0.95, "ioi_mean_logit_diff": 3.5},
        "runtime": _mk_rt(), "nvml_telemetry": _mk_nvml(120000),
    }
    ext_i = copy.deepcopy(ext_b)
    ext_i["per_layer_tomo"] = tomo_i

    b_dirs: dict[str, Any] = {}
    for dname in DIRECTIONS:
        pl = []
        for l in range(n_layers):
            frac = float(l) / 27.0
            gap = 0.025 + 0.04 * frac
            r2_proc = 0.85
            r2_obl = r2_proc + gap
            r2_ridge = r2_obl + 0.002
            pl.append({
                "layer": l,
                "mknn_test": _norm_f(0.95 - 0.3 * frac, 6),
                "procrustes_scale_s": 1.0,
                "ridge_best_alpha": 0.1,
                "ols_over_frob_ratio": 1.01,
                "raw_ols_over_frob_ratio": 1.05,
                "oblique_cfg": {"beta": 0.1, "rank_k_req": 32, "rank_k_eff": 32, "m_eff": 256, "p_obl_opnorm": 1.4, "p_obl_asym_frob": 0.5, "delta_q_skew_frac": 0.4, "delta_q_sym_frac": 0.9, "delta_q_henrici_nn": 0.25},
                "test_r2": {"identity": 0.82, "mean_shift": 0.83, "procrustes_sr": _norm_f(r2_proc, 6), "ridge_wlin": _norm_f(r2_ridge, 6), "raw_ols": 0.84, "oblique_pobl": _norm_f(r2_obl, 6), "oblique_sym_only": _norm_f(r2_proc + 0.5 * gap, 6), "oblique_skew_only": _norm_f(r2_proc + 0.3 * gap, 6), "random_orth_null": -0.9, "layer_perm_null": 0.2, "pair_perm_null": -0.05},
                "test_nmse": {"identity": 0.18, "mean_shift": 0.17, "procrustes_sr": _norm_f(1.0 - r2_proc, 6), "ridge_wlin": _norm_f(1.0 - r2_ridge, 6), "oblique_pobl": _norm_f(1.0 - r2_obl, 6), "oblique_sym_only": _norm_f(1.0 - r2_proc - 0.5 * gap, 6), "oblique_skew_only": _norm_f(1.0 - r2_proc - 0.3 * gap, 6), "random_orth_null": 1.9, "layer_perm_null": 0.8, "pair_perm_null": 1.05},
                "test_cos": {"identity": 0.90, "mean_shift": 0.91, "procrustes_sr": 0.92, "ridge_wlin": 0.95, "oblique_pobl": 0.94, "oblique_sym_only": 0.93, "oblique_skew_only": 0.925, "random_orth_null": 0.02, "layer_perm_null": 0.45, "pair_perm_null": 0.10},
                "oblique_minus_procrustes_r2": _norm_f(gap, 6),
                "oblique_nmse_rel_reduction": _norm_f(gap / (1.0 - r2_proc), 6),
                "ridge_minus_oblique_r2": 0.002,
                "rand0_cos_for_graft_ref": 0.02,
            })
        b_dirs[dname] = {"per_layer": pl}
    bridges = {
        "schema": SCHEMA_BRIDGES, "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
        "num_layers": n_layers, "hidden_size": 1536, "directions": b_dirs,
        "runtime": {"elapsed_s": 8.0, "peak_cpu_rss_gib": 0.95},
    }

    def _mk_graft(dname: str) -> dict[str, Any]:
        plg = []
        for l in range(n_layers):
            frac = float(l) / 27.0
            kl_p = 0.25 + 0.05 * frac
            kl_o = kl_p * 0.72
            methods = {}
            for mname, klv, t1v, accv, swv in (
                ("identity", kl_p * 1.1, 0.80, 0.82, 0.40),
                ("mean_shift", kl_p * 1.05, 0.82, 0.84, 0.42),
                ("procrustes_sr", kl_p, 0.86, 0.88, 0.50),
                ("ridge_wlin", kl_o * 1.02, 0.90, 0.91, 0.54),
                ("oblique_pobl", kl_o, 0.91, 0.92, 0.56),
                ("random_orth_null", 3.5, 0.05, 0.45, 0.01),
                ("layer_perm_null", 2.2, 0.12, 0.50, 0.04),
            ):
                methods[mname] = {
                    "heldout_kl_mean": _norm_f(klv, 6), "heldout_kl_median": _norm_f(klv, 6),
                    "top1_agree_recipient": _norm_f(t1v, 6), "top1_agree_donor": _norm_f(t1v, 6),
                    "factual_clean_acc": _norm_f(accv, 6), "factual_clean_ld_rec": _norm_f(accv, 6),
                    "ioi_clean_acc": _norm_f(accv, 6), "ioi_clean_ld_rec": _norm_f(accv, 6),
                    "combined_clean_acc": _norm_f(accv, 6),
                    "factual_swap_top1": _norm_f(swv, 6), "factual_swap_pairwise": _norm_f(min(1.0, swv + 0.15), 6),
                    "ioi_swap_top1": _norm_f(swv, 6), "ioi_swap_pairwise": _norm_f(min(1.0, swv + 0.15), 6),
                    "combined_swap_top1": _norm_f(swv, 6), "combined_swap_pairwise": _norm_f(min(1.0, swv + 0.15), 6),
                }
            plg.append({
                "layer": l,
                "self_swap": {"factual_swap_top1": 0.75, "factual_swap_pairwise": 0.90, "ioi_swap_top1": 0.80, "ioi_swap_pairwise": 0.92, "combined_swap_top1": 0.775},
                "methods": methods,
            })
        n_te = 32
        pp_kl = {
            "identity": [0.28 + 0.002 * i for i in range(n_te)],
            "mean_shift": [0.27 + 0.002 * i for i in range(n_te)],
            "procrustes_sr": [0.26 + 0.002 * i for i in range(n_te)],
            "ridge_wlin": [0.20 + 0.002 * i for i in range(n_te)],
            "oblique_pobl": [0.18 + 0.002 * i for i in range(n_te)],
            "random_orth_null": [3.5 + 0.01 * i for i in range(n_te)],
            "layer_perm_null": [2.2 + 0.01 * i for i in range(n_te)],
        }
        pp_sw = {
            "identity": [1 if i < 13 else 0 for i in range(n_te)],
            "mean_shift": [1 if i < 14 else 0 for i in range(n_te)],
            "procrustes_sr": [1 if i < 16 else 0 for i in range(n_te)],
            "ridge_wlin": [1 if i < 18 else 0 for i in range(n_te)],
            "oblique_pobl": [1 if i < 19 else 0 for i in range(n_te)],
            "random_orth_null": [0 for _ in range(n_te)],
            "layer_perm_null": [1 if i < 2 else 0 for i in range(n_te)],
        }
        pp_t1 = {
            "identity": [0.80 + 0.001 * (i % 5) for i in range(n_te)],
            "mean_shift": [0.82 + 0.001 * (i % 5) for i in range(n_te)],
            "procrustes_sr": [0.86 + 0.001 * (i % 5) for i in range(n_te)],
            "ridge_wlin": [0.90 + 0.001 * (i % 5) for i in range(n_te)],
            "oblique_pobl": [0.91 + 0.001 * (i % 5) for i in range(n_te)],
            "random_orth_null": [0.05 for _ in range(n_te)],
            "layer_perm_null": [0.12 for _ in range(n_te)],
        }
        return {
            "schema": SCHEMA_GRAFT, "prereg_arm3b_sha256": anchors["prereg_arm3b_sha256"],
            "direction": dname, "num_layers": n_layers, "hidden_size": 1536,
            "val_selected_layer": 10, "val_layer_scores": [],
            "per_layer_graft": plg,
            "per_prompt_val_layer_kl": pp_kl,
            "per_prompt_val_layer_swap_top1": pp_sw,
            "per_prompt_mid_kl": pp_kl,
            "per_prompt_mid_top1": pp_t1,
            "runtime": _mk_rt(), "nvml_telemetry": _mk_nvml(240000),
        }

    return {
        "extract_base": ext_b,
        "extract_inst": ext_i,
        "fit_bridges_cpu": bridges,
        "graft_base_to_inst": _mk_graft("base_to_inst"),
        "graft_inst_to_base": _mk_graft("inst_to_base"),
    }


def run_r5_tests(arm_dir: Path) -> dict[str, Any]:
    """Domain-valid R5 adversarial tamper controls exercising real verifiers & hitting named semantic codes."""
    anchors = verify_all_anchors(arm_dir)
    hygiene = audit_arm_workspace_hygiene(arm_dir)
    a3_b, a3_i = _load_arm3_qwen_tomo(arm_dir)
    script_sha = sha256_file(Path(__file__).resolve())
    controls: dict[str, dict[str, Any]] = {}

    # Control 1: Strict JSON parser rejects duplicate keys, NaN, float underflow (1e-999), and -0.0
    for label, payload, expected_code in (
        ("dup_key", '{"a": 1, "a": 2}', "JSON_DUPLICATE_KEY"),
        ("nan_const", '{"a": NaN}', "JSON_NONFINITE_CONST"),
        ("float_underflow", '{"a": 1e-999}', "FLOAT_UNDERFLOW"),
        ("neg_zero", '{"a": -0.0}', "NEG_ZERO_FLOAT"),
        ("crlf_json", '{"a": 1}\r\n', "CRLF_FORBIDDEN"),
    ):
        caught = None
        try:
            loads_strict_json(payload)
        except VerificationError as exc:
            caught = exc.code
        require(caught == expected_code, f"R5 strict JSON {label} expected {expected_code}, got {caught}", "R5_JSON_FAIL")
        controls[f"json_{label}"] = {"caught_code": caught, "pass": True}

    # Control 2: _strict_json_eq rejects bool vs int conflation (True == 1)
    ok_bi, msg_bi = _strict_json_eq({"x": True}, {"x": 1})
    require((not ok_bi) and ("Type mismatch" in msg_bi), f"R5 strict_eq failed on bool vs int: {msg_bi}", "R5_EQ_FAIL")
    controls["strict_eq_bool_vs_int"] = {"caught_msg": msg_bi, "pass": True}

    # Baseline clean synthetic receipts -> ALL 4 gates PASS
    base_recs = _build_synthetic_valid_receipts(arm_dir, anchors)
    v_clean = derive_verdict_from_receipts(
        arm_dir, base_recs, anchors=anchors, hygiene=hygiene,
        arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True,
    )
    require(v_clean["overall_pass"] is True and all(g["pass"] for g in v_clean["kill_gates"].values()), "Synthetic clean baseline must PASS all 4 gates", "R5_BASELINE_FAIL")
    controls["synthetic_clean_baseline"] = {"overall_outcome": v_clean["overall_outcome"], "pass": True}

    # Control 3: Tamper VRAM > 6.5 GiB -> G4_RUNTIME_NVML_HYGIENE MUST fail
    r_vram = copy.deepcopy(base_recs)
    r_vram["extract_base"]["runtime"]["peak_vram_gib"] = 6.9
    v_vram = derive_verdict_from_receipts(arm_dir, r_vram, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_vram["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False and v_vram["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["gpu_stages"]["extract_base"]["vram_ok"] is False, "VRAM tamper not caught", "R5_VRAM_FAIL")
    controls["tamper_vram_cap"] = {"kg4_pass": False, "pass": True}

    # Control 4: Tamper CPU RSS >= 2.5 GiB -> G4_RUNTIME_NVML_HYGIENE MUST fail
    r_rss = copy.deepcopy(base_recs)
    r_rss["graft_base_to_inst"]["runtime"]["peak_cpu_rss_gib"] = 2.75
    v_rss = derive_verdict_from_receipts(arm_dir, r_rss, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_rss["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False and v_rss["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["gpu_stages"]["graft_base_to_inst"]["rss_ok"] is False, "CPU RSS tamper not caught", "R5_RSS_FAIL")
    controls["tamper_cpu_rss_cap"] = {"kg4_pass": False, "pass": True}

    # Control 5: Tamper post-teardown allocated bytes != 0 & nvidia-smi >= 50 MiB -> G4_RUNTIME_NVML_HYGIENE MUST fail
    r_td = copy.deepcopy(base_recs)
    r_td["extract_inst"]["runtime"]["post_teardown_allocated_bytes"] = 4096
    r_td["graft_inst_to_base"]["runtime"]["post_teardown_nvidia_smi_mib"] = 128.0
    v_td = derive_verdict_from_receipts(arm_dir, r_td, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_td["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False, "Teardown tamper not caught", "R5_TEARDOWN_FAIL")
    controls["tamper_teardown"] = {"kg4_pass": False, "pass": True}

    # Control 6: Tamper NVML throttle unknown 64-bit bit & poll_fail > 0 -> G4_RUNTIME_NVML_HYGIENE MUST fail
    r_nv = copy.deepcopy(base_recs)
    r_nv["extract_base"]["nvml_telemetry"]["nvml_throttle_reasons_mask_hex"] = "0x100000000"
    v_nv = derive_verdict_from_receipts(arm_dir, r_nv, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_nv["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False and v_nv["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["gpu_stages"]["extract_base"]["nvml_ok"] is False, "Unknown 64-bit throttle bit not caught", "R5_NVML_THR_FAIL")
    controls["tamper_nvml_unknown_throttle_bit"] = {"kg4_pass": False, "pass": True}

    # Control 7: Tamper staging_cleaned=False -> G4_RUNTIME_NVML_HYGIENE MUST fail
    v_stg = derive_verdict_from_receipts(arm_dir, base_recs, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=False)
    require(v_stg["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False, "Unclean staging not caught", "R5_STAGING_FAIL")
    controls["tamper_staging_uncleaned"] = {"kg4_pass": False, "pass": True}

    # Control 8: Tamper Oblique bridge to tie Procrustes (gap=0) -> G1_GEOMETRIC_BRIDGE MUST fail cleanly -> PARTIAL outcome
    r_tie = copy.deepcopy(base_recs)
    for dname in DIRECTIONS:
        for row in r_tie["fit_bridges_cpu"]["directions"][dname]["per_layer"]:
            row["test_r2"]["oblique_pobl"] = row["test_r2"]["procrustes_sr"]
            row["test_nmse"]["oblique_pobl"] = row["test_nmse"]["procrustes_sr"]
            row["oblique_minus_procrustes_r2"] = 0.0
    v_tie = derive_verdict_from_receipts(arm_dir, r_tie, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_tie["kill_gates"]["G1_GEOMETRIC_BRIDGE"]["pass"] is False and v_tie["kill_gates"]["G1_GEOMETRIC_BRIDGE"]["null_sep_pass"] is True, "Oblique-tie tamper not caught by G1_GEOMETRIC_BRIDGE", "R5_KG1_FAIL")
    controls["tamper_kg1_oblique_tie"] = {"kg1_pass": False, "overall_outcome": v_tie["overall_outcome"], "pass": True}

    # Control 9: Tamper grafting KL above cap -> G3_ZERO_SHOT_GRAFTING MUST fail
    r_kl = copy.deepcopy(base_recs)
    r_kl["graft_base_to_inst"]["per_layer_graft"][10]["methods"]["oblique_pobl"]["heldout_kl_mean"] = 0.95
    v_kl = derive_verdict_from_receipts(arm_dir, r_kl, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    require(v_kl["kill_gates"]["G3_ZERO_SHOT_GRAFTING"]["pass"] is False and v_kl["kill_gates"]["G3_ZERO_SHOT_GRAFTING"]["functional_graft_valid"] is False, "Graft KL cap tamper not caught by G3_ZERO_SHOT_GRAFTING", "R5_KG3_FAIL")
    controls["tamper_kg3_kl_cap"] = {"kg3_pass": False, "pass": True}

    # Control 10: Tamper receipt PREREG SHA -> raises RECEIPT_PREREG_MISMATCH
    r_sha = copy.deepcopy(base_recs)
    r_sha["extract_base"]["prereg_arm3b_sha256"] = "0" * 64
    caught_sha = None
    try:
        derive_verdict_from_receipts(arm_dir, r_sha, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    except VerificationError as exc:
        caught_sha = exc.code
    require(caught_sha == "RECEIPT_PREREG_MISMATCH", f"PREREG SHA tamper expected RECEIPT_PREREG_MISMATCH, got {caught_sha}", "R5_PREREG_FAIL")
    controls["tamper_receipt_prereg_sha"] = {"caught_code": caught_sha, "pass": True}

    # Control 11: Real filesystem hygiene walker catches banned .npy, bare assert, and host home-path in temp dir!
    with tempfile.TemporaryDirectory(prefix="platos_key_r5hyg_") as tmpd:
        td = Path(tmpd)
        (td / "bad.npy").write_bytes(b"fake")
        (td / "bad.py").write_text("assert True\nx = '" + HOST_PATH_NEEDLE + "foo'\n", encoding="utf-8")
        hyg_bad = audit_arm_workspace_hygiene(td)
        iss = " ".join(hyg_bad["issues"])
        require(
            (not hyg_bad["hygiene_ok"]) and ("BANNED_EXT:bad.npy" in iss) and ("BARE_ASSERT:bad.py" in iss) and ("HOME_PATH_LEAK:bad.py" in iss),
            f"Hygiene walker missed R5 planted defects: {hyg_bad['issues']}",
            "R5_HYG_FAIL",
        )
    controls["tamper_hygiene_walker"] = {"caught": ["BANNED_EXT", "BARE_ASSERT", "HOME_PATH_LEAK"], "pass": True}

    # Control 12: Deterministic report renderer round-trip on clean synthetic verdict
    rep1 = render_stage1_report(v_clean)
    rep2 = render_stage1_report(v_clean)
    require(rep1 == rep2 and ENERGY_DISCLAIMER in rep1 and "\r" not in rep1, "Report renderer non-deterministic or missing disclaimer", "R5_REPORT_FAIL")
    controls["report_renderer_determinism"] = {"bytes": len(rep1), "pass": True}

    # Control 13 (P1-1): Staging dir symlink is refused fail-closed by validate/save/load/clean!
    with tempfile.TemporaryDirectory(prefix="platos_key_r5stg_") as tmpd:
        td = Path(tmpd)
        real_dir = td / "real_dir"
        real_dir.mkdir(mode=0o700)
        os.chmod(str(real_dir), 0o700)
        link_dir = td / "link_dir"
        os.symlink(str(real_dir), str(link_dir))
        caught_codes_dir: list[str] = []
        for fn in (
            lambda: validate_private_staging_dir(link_dir, create_if_missing=False),
            lambda: save_npy_nofollow(link_dir, "x.npy", np.zeros((2, 2), dtype=np.float32)),
            lambda: load_npy_nofollow(link_dir, "x.npy"),
            lambda: clean_private_staging_dir(link_dir),
        ):
            code = None
            try:
                fn()
            except VerificationError as exc:
                code = exc.code
            require(code == "STAGING_SYMLINK_REFUSED", f"Expected STAGING_SYMLINK_REFUSED on dir symlink, got {code}", "R5_STG_DIR_SYMLINK_FAIL")
            caught_codes_dir.append(code)
    controls["staging_rejects_dir_symlink"] = {"caught_codes": caught_codes_dir, "pass": True}

    # Control 14 (P1-1): Pre-planted file symlink inside private 0700 staging dir is refused by save & load (eager + mmap)!
    with tempfile.TemporaryDirectory(prefix="platos_key_r5stg_") as tmpd:
        td = Path(tmpd)
        stg = create_private_staging_dir(base_dir=td, prefix="pk_r5f_")
        victim = td / "victim.npy"
        victim_arr = np.array([42.0, 99.0], dtype=np.float32)
        np.save(str(victim), victim_arr, allow_pickle=False)
        victim_before = victim.read_bytes()
        os.symlink(str(victim), str(stg / "hidden_base.npy"))
        caught_file_codes: list[str] = []
        for fn in (
            lambda: load_npy_nofollow(stg, "hidden_base.npy", mmap_mode=None),
            lambda: load_npy_nofollow(stg, "hidden_base.npy", mmap_mode="r"),
            lambda: save_npy_nofollow(stg, "hidden_base.npy", np.zeros((2,), dtype=np.float32)),
            lambda: clean_private_staging_dir(stg),
        ):
            code = None
            try:
                fn()
            except VerificationError as exc:
                code = exc.code
            require(code == "STAGING_SYMLINK_REFUSED", f"Expected STAGING_SYMLINK_REFUSED on file symlink, got {code}", "R5_STG_FILE_SYMLINK_FAIL")
            caught_file_codes.append(code)
        require(victim.read_bytes() == victim_before, "Symlink victim file was modified!", "R5_STG_VICTIM_MODIFIED")
        os.unlink(str(stg / "hidden_base.npy"))
        require(clean_private_staging_dir(stg) is True, "Cleanup after removing symlink failed", "R5_STG_CLEAN_FAIL")
    controls["staging_rejects_file_symlink"] = {"caught_codes": caught_file_codes, "pass": True}

    # Control 15 (P1-1): Reject permissive 0755 staging mode & predictable /tmp/platos_key_staging path!
    with tempfile.TemporaryDirectory(prefix="platos_key_r5stg_") as tmpd:
        bad_mode_dir = Path(tmpd) / "world_dir"
        bad_mode_dir.mkdir(mode=0o755)
        os.chmod(str(bad_mode_dir), 0o755)
        code_mode = None
        try:
            validate_private_staging_dir(bad_mode_dir, create_if_missing=False)
        except VerificationError as exc:
            code_mode = exc.code
        require(code_mode == "STAGING_INSECURE_MODE", f"Expected STAGING_INSECURE_MODE, got {code_mode}", "R5_STG_MODE_FAIL")
    code_pred = None
    try:
        validate_private_staging_dir(LEGACY_PREDICTABLE_STAGING_DIR, create_if_missing=False)
    except VerificationError as exc:
        code_pred = exc.code
    require(code_pred == "STAGING_PREDICTABLE_PATH", f"Expected STAGING_PREDICTABLE_PATH, got {code_pred}", "R5_STG_PRED_FAIL")
    controls["staging_rejects_insecure_mode_and_predictable"] = {
        "caught_mode": code_mode,
        "caught_predictable": code_pred,
        "pass": True,
    }

    # Control 16 (P1-1): Private 0700 mkdtemp round-trip save + eager/mmap load + safe fd cleanup
    with tempfile.TemporaryDirectory(prefix="platos_key_r5stg_") as tmpd:
        stg_ok = create_private_staging_dir(base_dir=Path(tmpd), prefix="pk_r5ok_")
        arr_orig = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
        save_npy_nofollow(stg_ok, "tensor.npy", arr_orig)
        arr_eager = load_npy_nofollow(stg_ok, "tensor.npy", mmap_mode=None)
        arr_mmap = load_npy_nofollow(stg_ok, "tensor.npy", mmap_mode="r")
        require(np.array_equal(arr_eager, arr_orig) and np.array_equal(arr_mmap, arr_orig), "Safe npy roundtrip mismatch", "R5_STG_ROUNDTRIP_FAIL")
        del arr_mmap
        gc.collect()
        require(clean_private_staging_dir(stg_ok) is True and not stg_ok.exists(), "Safe staging clean failed", "R5_STG_CLEAN_FAIL")
    controls["staging_private_roundtrip_and_clean"] = {"pass": True}

    # Control 17 (P1-2): High-autocorrelation smooth depth curve passes naive i.i.d. p < 0.01 ONLY, rejected by NW-HAC & CBB!
    r_ac = copy.deepcopy(base_recs)
    # Build a smooth strongly autocorrelated curve (ac1 > 0.95) matching the real b2i +5.5% ratio-of-means / +4.5% mean-of-ratios trap!
    smooth_proc_nmse = [0.005 + 0.004 * l for l in range(28)]
    smooth_gap = [0.00022 + 0.00046 * ((l / 27.0) ** 3) * 26.0 for l in range(28)]
    for dname in DIRECTIONS:
        for l_i, row in enumerate(r_ac["fit_bridges_cpu"]["directions"][dname]["per_layer"]):
            nm_p = smooth_proc_nmse[l_i]
            nm_o = max(1e-5, nm_p - smooth_gap[l_i])
            row["test_nmse"]["procrustes_sr"] = _norm_f(nm_p, 6)
            row["test_nmse"]["oblique_pobl"] = _norm_f(nm_o, 6)
            row["test_r2"]["procrustes_sr"] = _norm_f(1.0 - nm_p, 6)
            row["test_r2"]["oblique_pobl"] = _norm_f(1.0 - nm_o, 6)
            row["test_r2"]["ridge_wlin"] = _norm_f(1.0 - nm_o + 0.001, 6)
            row["oblique_minus_procrustes_r2"] = _norm_f(nm_p - nm_o, 6)
            row["oblique_nmse_rel_reduction"] = _norm_f((nm_p - nm_o) / nm_p, 6)
    v_ac = derive_verdict_from_receipts(arm_dir, r_ac, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
    d1_ac = v_ac["kill_gates"]["G1_GEOMETRIC_BRIDGE"]["directions"]["base_to_inst"]
    require(
        d1_ac["autocorr_adjusted_inference"]["ac1_lag1_r2_diff"] > 0.95
        and d1_ac["oblique_beats_procrustes_iid_ratio_of_means_only_pass"] is True
        and d1_ac["oblique_beats_procrustes_pass"] is False
        and d1_ac["autocorr_adjusted_inference"]["nw_hac_holm_p_nmse_red"] >= KG1_OBL_HOLM_P_MAX,
        f"AC-adjusted HAC gate failed to catch smooth autocorrelated false positive: {d1_ac['autocorr_adjusted_inference']}",
        "R5_AUTOCORR_FAIL",
    )
    controls["autocorr_hac_rejects_smooth_false_positive"] = {
        "ac1": d1_ac["autocorr_adjusted_inference"]["ac1_lag1_r2_diff"],
        "iid_holm_p": d1_ac["iid_inference"]["holm_p_nmse_red"],
        "nw_hac_holm_p": d1_ac["autocorr_adjusted_inference"]["nw_hac_holm_p_nmse_red"],
        "pass": True,
    }

    # Control 18 (P2-1): Spearman tie handling with 21/28 zeros matches scipy.stats.spearmanr average ranks exactly!
    x_tied = np.linspace(1.0, 0.2, 28)
    y_tied = np.array([0.0] * 21 + [0.03, 0.15, 0.47, 0.53, 0.56, 0.56, 0.59], dtype=np.float64)
    sp_res = spearman_perm_test(x_tied, y_tied, n_perm=500, seed=262901)
    sp_ref = float(spearmanr(x_tied, y_tied).statistic)
    require(
        abs(sp_res["rho"] - sp_ref) < 1e-12
        and sp_res["n_eff"] < 10.0
        and sp_res["block_perm_p_two_sided"] > sp_res["perm_p_two_sided"],
        f"Spearman tie/autocorr check failed: rho={sp_res['rho']} ref={sp_ref} res={sp_res}",
        "R5_SPEARMAN_TIE_FAIL",
    )
    controls["spearman_tie_rankdata_parity"] = {"rho": _norm_f(sp_res["rho"], 6), "n_eff": _norm_f(sp_res["n_eff"], 3), "pass": True}

    # Control 19 (P2-4): Undocumented sub-0x1000 NVML throttle bits (0x200, 0x800) now fail G4_RUNTIME_NVML_HYGIENE fail-closed!
    for bad_hex in ("0x200", "0x800"):
        r_sub = copy.deepcopy(base_recs)
        r_sub["extract_base"]["nvml_telemetry"]["nvml_throttle_reasons_mask_hex"] = bad_hex
        v_sub = derive_verdict_from_receipts(arm_dir, r_sub, anchors=anchors, hygiene=hygiene, arm3_base_tomo=a3_b, arm3_inst_tomo=a3_i, script_sha256=script_sha, staging_cleaned=True)
        require(
            v_sub["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["pass"] is False
            and v_sub["kill_gates"]["G4_RUNTIME_NVML_HYGIENE"]["gpu_stages"]["extract_base"]["nvml_ok"] is False,
            f"Undocumented sub-0x1000 NVML bit {bad_hex} not rejected!",
            "R5_NVML_SUB_FAIL",
        )
    controls["tamper_nvml_undocumented_sub_0x1000_bits"] = {"rejected_masks": ["0x200", "0x800"], "pass": True}

    # Control 20 (P2-6): Bare relative Path("x").parent open, unseeded default_rng AST catch, & non-UTF8 hygiene catch!
    rel_fd = _open_dir_chain_nofollow(Path("bare_filename.txt").parent)
    os.close(rel_fd)
    ast_unseeded = _ast_audit_python_source("import numpy as np\ng = np.random.default_rng()\n", "bad_rng.py")
    require(any("UNSEEDED_NP_DEFAULT_RNG" in f for f in ast_unseeded), f"Missed unseeded default_rng(): {ast_unseeded}", "R5_AST_RNG_FAIL")
    with tempfile.TemporaryDirectory(prefix="platos_key_r5utf8_") as tmpd:
        td_u = Path(tmpd)
        (td_u / "broken.txt").write_bytes(b"\xff\xfe\xfd")
        hyg_u = audit_arm_workspace_hygiene(td_u)
        require(
            (not hyg_u["hygiene_ok"]) and any("NON_UTF8_TEXT:broken.txt" in x for x in hyg_u["issues"]),
            f"Missed non-UTF8 text file in hygiene audit: {hyg_u['issues']}",
            "R5_UTF8_FAIL",
        )
    controls["io_and_ast_hardening_p2_6"] = {"caught": ["bare_rel_parent_ok", "UNSEEDED_NP_DEFAULT_RNG", "NON_UTF8_TEXT"], "pass": True}

    return {
        "mode": "test",
        "status": "PASS",
        "n_controls": len(controls),
        "controls": controls,
    }


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================

def _dispatch_gpu_stage_inproc(arm_dir: Path, stage: str, staging_dir: Path) -> dict[str, Any]:
    if stage == "extract_base":
        return run_extract_stage_inproc(arm_dir, "base", staging_dir)
    if stage == "extract_inst":
        return run_extract_stage_inproc(arm_dir, "inst", staging_dir)
    if stage == "graft_base_to_inst":
        return run_graft_stage_inproc(arm_dir, "base_to_inst", staging_dir)
    if stage == "graft_inst_to_base":
        return run_graft_stage_inproc(arm_dir, "inst_to_base", staging_dir)
    raise VerificationError("UNKNOWN_STAGE", f"Unsupported GPU stage: {stage}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arm 3B (platos-key-base-instruct) Plato's Key Bridge & Curl Crossover Verifier")
    parser.add_argument("--cpu-selftest", action="store_true", help="Pure-CPU mathematical & tokenizer self-test")
    parser.add_argument("--torch-selftest", action="store_true", help="Synthetic tiny Qwen2 end-to-end self-test")
    parser.add_argument(
        "--run-stage",
        choices=list(ALL_STAGES),
        default=None,
        help="Run strictly 1 serialized stage (GPU stages run in isolated worker + parent nvidia-smi < 50 MiB check)",
    )
    parser.add_argument(
        "--staging-dir",
        type=str,
        default=None,
        help="Private 0700 ephemeral staging dir outside repository (auto-created via mkdtemp for --run-stage if omitted)",
    )
    parser.add_argument("--_worker-inproc", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--clean-staging", action="store_true", help="Safely remove private 0700 staging directory without following symlinks")
    parser.add_argument("--print-anchor-manifest", action="store_true", help="Print required read-only companion anchor paths & expected SHA-256s for standalone R2 audit snapshots")
    parser.add_argument("--assemble", action="store_true", help="Derive verdict.json & REPORT.md from saved receipts")
    parser.add_argument("--check", action="store_true", help="Offline CPU rederivation & strict-type parity check")
    parser.add_argument("--test", action="store_true", help="Run domain-valid R5 adversarial tamper controls")
    args = parser.parse_args(argv)

    arm_dir = Path(__file__).resolve().parent
    staging_dir: Path | None = Path(args.staging_dir) if args.staging_dir is not None else None
    if staging_dir is not None:
        _reject_unsafe_staging_path(staging_dir)

    out: dict[str, Any] = {}
    if args.print_anchor_manifest:
        out["anchor_manifest"] = {
            "arm_dir_name": arm_dir.name,
            "required_read_only_anchors": [
                {"relative_path": rel, "expected_sha256": sha}
                for rel, sha in REQUIRED_ANCHOR_RELS
            ],
        }
    if args.cpu_selftest:
        out["cpu_selftest"] = run_cpu_selftest(arm_dir)
    if args.torch_selftest:
        out["torch_selftest"] = run_torch_selftest(arm_dir)
    if args.run_stage is not None:
        st = args.run_stage
        active_staging = (
            create_private_staging_dir()
            if staging_dir is None
            else validate_private_staging_dir(staging_dir, create_if_missing=(st in ("extract_base", "extract_inst")))
        )
        if st == "fit_bridges_cpu":
            rec = run_fit_bridges_cpu(arm_dir, active_staging)
            out["run_stage"] = {
                "stage": st,
                "staging_dir": str(active_staging),
                "receipt_file": "metrics_fit_bridges_cpu.json",
                "receipt_sha256": sha256_file(arm_dir / "metrics_fit_bridges_cpu.json"),
                "runtime": rec["runtime"],
            }
        elif args._worker_inproc:
            rec = _dispatch_gpu_stage_inproc(arm_dir, st, active_staging)
            rpath = arm_dir / f"metrics_{st}.json"
            atomic_write_text_nofollow(rpath, dumps_canonical_json(rec))
            out["run_stage_worker"] = {
                "stage": st,
                "receipt_file": rpath.name,
                "receipt_sha256": sha256_file(rpath),
            }
        else:
            out["run_stage"] = _run_gpu_stage_via_isolated_worker(arm_dir, st, active_staging)
            out["run_stage"]["staging_dir"] = str(active_staging)
    if args.clean_staging:
        if staging_dir is not None:
            cleaned = clean_private_staging_dir(staging_dir)
        else:
            cleaned = check_staging_clean(None)
        out["clean_staging"] = {"staging_cleaned": cleaned}
    if args.assemble:
        out["assemble"] = run_assemble_mode(arm_dir, staging_dir)
    if args.check:
        out["check"] = run_check_mode(arm_dir, staging_dir)
    if args.test:
        out["test"] = run_r5_tests(arm_dir)

    if not out:
        parser.print_help()
        return 2

    sys.stdout.write(dumps_canonical_json(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
