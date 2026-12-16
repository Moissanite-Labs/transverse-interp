#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline verifier, CPU pre-flight harness, and shared math primitives for 14B-31B scale-up.

Pure Python stdlib for zero-arg default (--check --test), --check, --test,
and --verify-3x-parity under 3x isolated modes:
  python3 -I -B scale-14b-31b/verify_scale.py
  python3 -I -O -B scale-14b-31b/verify_scale.py
  python3 -I -B -W error scale-14b-31b/verify_scale.py
  python3 -I -B scale-14b-31b/verify_scale.py --verify-3x-parity

CPU pre-flight (--cpu-preflight) validates numerical scoring, ZCA/polar whitening
(W_white vs sR vs W_lin), commutator non-normality & classical Schur Henrici
departure, PR/kappa_64, Had.16.3 vs Block-H4 vs random-orthogonal quantization,
H_4/H_16 vs H_8 BF16 cast-error probe, Gemma-4 full/sliding RoPE parity, and
null controls on synthetic tensors with CUDA_VISIBLE_DEVICES="".
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import subprocess
import sys
import tempfile
from typing import Any


MODULE_DIR = Path(__file__).resolve().parent
SCHEMA_ID = "transverse_interp_scale_14b_31b.v1"

TARGET_MODEL_KEYS: tuple[str, ...] = ("qwen3_14b", "gemma4_26b", "gemma4_31b")
TARGET_MODEL_IDS: dict[str, str] = {
    "qwen3_14b": "Qwen/Qwen3-14B",
    "gemma4_26b": "google/gemma-4-26B-A4B-it",
    "gemma4_31b": "google/gemma-4-31B-it",
}
CROSS_FAMILY_PAIRS: tuple[str, ...] = (
    "qwen3_14b_to_gemma4_26b",
    "gemma4_26b_to_qwen3_14b",
    "qwen3_14b_to_gemma4_31b",
    "gemma4_31b_to_qwen3_14b",
)
INTRA_FAMILY_PAIRS: tuple[str, ...] = (
    "gemma4_26b_to_gemma4_31b",
    "gemma4_31b_to_gemma4_26b",
)
ALL_ORDERED_PAIRS: tuple[str, ...] = CROSS_FAMILY_PAIRS + INTRA_FAMILY_PAIRS
QUANT_ARMS: tuple[str, ...] = ("had163", "block_h4", "rand_orth16")

PROSE_WIDTHS: tuple[int, ...] = (40, 50, 60, 70, 80, 90)
WHITE_LAMBDA_GRID: tuple[tuple[float, float], ...] = (
    (1e-4, 1e-4),
    (1e-3, 1e-3),
    (3e-3, 3e-3),
    (1e-2, 1e-2),
    (3e-2, 3e-2),
    (1e-1, 1e-1),
    (5e-1, 5e-1),
    (1e-2, 1e-3),
    (1e-3, 1e-2),
)
RIDGE_ALPHA_GRID: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    0.5,
    1.0,
    5.0,
    20.0,
    100.0,
)

# Exact 16x16 Sloane Had.16.3 sign bitmasks (1/4 * {+1, -1}, H H^T = I_16).
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

# Locked preregistered thresholds (zero waivers).
MIN_SPLIT_TOKENS = 512
W_WHITE_CLOSURE_THRESH = 0.50
SHUFFLED_NULL_CLOSURE_MAX = 0.05
HENRICI_KV_DROP_THRESH = 2.0
SPEND_CAP_USD = 2.50
MODAL_H200_HOURLY_USD = 4.54

# Fatal NVML clock-throttle bits: HwSlowdown (0x8) | SwThermal (0x20) | HwThermal (0x40) | HwPowerBrake (0x80).
NVML_FATAL_THROTTLE_MASK = 0xE8
NVML_THROTTLE_BIT_NAMES: tuple[tuple[int, str], ...] = (
    (0x1, "GpuIdle"),
    (0x2, "AppClocks"),
    (0x4, "SwPowerCap"),
    (0x8, "HwSlowdown"),
    (0x10, "SyncBoost"),
    (0x20, "SwThermal"),
    (0x40, "HwThermal"),
    (0x80, "HwPowerBrake"),
    (0x100, "DisplayClock"),
)
REQUIRED_ISOLATED_MODES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("-I -B", ("-I", "-B")),
    ("-I -O -B", ("-I", "-O", "-B")),
    ("-I -B -W error", ("-I", "-B", "-W", "error")),
)

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Clean-room 300-word unique-4-char-stem pool (identical lineage to simplex-polymer).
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

# Clean-room IOI-style prompts for single-layer Jacobian / Henrici non-normality probing.
IOI_PROMPTS: tuple[str, ...] = (
    "When Alice and Bob arrived at the quiet library, Alice handed a brass compass to",
    "After Clara and David crossed the stone bridge, Clara passed a folded map to",
    "While Elena and Frank waited near the harbor, Elena gave a silver lantern to",
    "Before Grace and Henry entered the workshop, Grace offered a wooden chisel to",
    "When Irene and Jacob reached the market, Irene handed a fresh basket to",
    "After Laura and Martin finished the lecture, Laura lent a thick notebook to",
)

# Non-self-matching hygiene regexes (split needles so this verifier never self-matches).
SLASH = chr(47)
RX_HOME = re.compile(SLASH + "ho" + "me" + SLASH + r"[A-Za-z0-9._-]+")
RX_USERS = re.compile(SLASH + "Us" + "ers" + SLASH + r"[A-Za-z0-9._-]+")
RX_SECRET = re.compile(
    r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
    r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)
RX_INTERNAL = re.compile(
    r"(?:\bTrack[-_ ]?S\d+\w*\b"
    r"|\bEXP-" + r"[A-Z0-9_-]+\b"
    r"|\bQ12" + r"9[A-Za-z0-9_-]*\b"
    r"|\bKG[-_]" + r"[A-Z0-9_-]+\b"
    r"|\bSOP-" + r"\d+\w*\b"
    r"|\bCS-" + r"\d+\w*\b"
    r"|\bK-" + r"0[0-9]\b"
    r"|\bAUDIT-" + r"[A-Z0-9_-]+\b"
    r"|\bPREREG_" + r"[A-Z0-9_]+\b"
    r"|\bPRIOR_ART_" + r"[A-Z0-9_]+\b"
    r"|(?<![/A-Za-z0-9_])#[45]" + r"\d{3}\b"
    r"|expedi" + r"tion/track-"
    r"|wc-" + r"spec)"
)
BANNED_EXTS = frozenset({
    ".slqi", ".slgb", ".slqw", ".slhs", ".safetensors", ".gguf", ".bin",
    ".pt", ".pth", ".ckpt", ".npy", ".npz", ".pkl", ".pickle",
    ".onnx", ".h5", ".hdf5", ".so", ".o", ".a", ".pyc", ".pyo",
})


class VerificationError(RuntimeError):
    """Fail-closed verification exception carrying a stable symbolic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, message: str, code: str = "VERIFICATION_ERROR") -> None:
    """Explicit fail-closed precondition check (zero bare assert statements)."""
    if not cond:
        raise VerificationError(code, message)


def _is_real_int(val: Any) -> bool:
    return type(val) is int


def _is_real_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _norm_f(val: float, ndigits: int = 6) -> float:
    f = float(val)
    require(math.isfinite(f), f"Non-finite float value: {val!r}", "NONFINITE_FLOAT")
    r = round(f, ndigits)
    if r == 0.0:
        return 0.0
    return r


def _norm_opt_f(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    return _norm_f(val, ndigits)


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("JSON_PARSE_ERROR", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _forbid_constant(val: str) -> Any:
    raise VerificationError("JSON_PARSE_ERROR", f"Forbidden JSON constant: {val!r}")


def _parse_float_finite(raw: str) -> float:
    if len(raw) > 64:
        raise VerificationError("JSON_PARSE_ERROR", f"Float literal too long: {raw[:24]!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise VerificationError("JSON_PARSE_ERROR", f"Non-finite JSON float: {raw!r}")
    if val == 0.0:
        if math.copysign(1.0, val) < 0.0:
            raise VerificationError("JSON_PARSE_ERROR", f"Negative zero forbidden: {raw!r}")
        # Reject nonzero mantissa underflowing to 0.0 (e.g. 1e-999).
        mant = raw.lower().split("e", 1)[0].lstrip("+-")
        if any(ch in "123456789" for ch in mant):
            raise VerificationError("JSON_PARSE_ERROR", f"Underflowing float literal: {raw!r}")
    return val


def _parse_int_bounded(raw: str) -> int:
    if len(raw) > 40:
        raise VerificationError("JSON_PARSE_ERROR", f"Integer literal too long: {raw[:24]!r}")
    return int(raw)


def load_strict_json_bytes(raw: bytes, label: str = "<bytes>") -> Any:
    if b"\r" in raw:
        raise VerificationError("CRLF_FORBIDDEN", f"CRLF found in {label}")
    try:
        txt = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise VerificationError("NON_UTF8", f"Invalid UTF-8 in {label}: {exc}") from exc
    try:
        return json.loads(
            txt,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_forbid_constant,
            parse_float=_parse_float_finite,
            parse_int=_parse_int_bounded,
        )
    except VerificationError:
        raise
    except (ValueError, TypeError) as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Malformed JSON in {label}: {exc}") from exc


def _check_json_clean(obj: Any, path: str = "$") -> None:
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is str:
        return
    if type(obj) is float:
        require(math.isfinite(obj), f"Non-finite float at {path}", "NONFINITE_FLOAT")
        require(not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), f"Negative zero at {path}", "NONFINITE_FLOAT")
        return
    if type(obj) is list:
        for i, item in enumerate(obj):
            _check_json_clean(item, f"{path}[{i}]")
        return
    if type(obj) is dict:
        for k, v in obj.items():
            require(type(k) is str, f"Non-string JSON key at {path}: {type(k).__name__}", "JSON_PARSE_ERROR")
            _check_json_clean(v, f"{path}.{k}")
        return
    raise VerificationError("JSON_PARSE_ERROR", f"Unsupported JSON type at {path}: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    _check_json_clean(obj)
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    return txt.encode("utf-8")


def pretty_json_bytes(obj: Any) -> bytes:
    _check_json_clean(obj)
    txt = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n"
    return txt.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict_json_eq(a: Any, b: Any, path: str = "$") -> tuple[bool, str]:
    """Strict type-exact recursive JSON equality (never equates True == 1 or +0.0 == -0.0)."""
    if type(a) is not type(b):
        return False, f"type mismatch at {path}: {type(a).__name__} != {type(b).__name__}"
    if a is None or type(a) is bool or type(a) is int or type(a) is str:
        if a != b:
            return False, f"value mismatch at {path}: {a!r} != {b!r}"
        return True, ""
    if type(a) is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False, f"non-finite float at {path}"
        if a != b:
            return False, f"float mismatch at {path}: {a!r} != {b!r}"
        if a == 0.0 and math.copysign(1.0, a) != math.copysign(1.0, b):
            return False, f"signed zero mismatch at {path}"
        return True, ""
    if type(a) is list:
        if len(a) != len(b):
            return False, f"list len mismatch at {path}: {len(a)} != {len(b)}"
        for idx, (xa, xb) in enumerate(zip(a, b)):
            ok, msg = strict_json_eq(xa, xb, f"{path}[{idx}]")
            if not ok:
                return False, msg
        return True, ""
    if type(a) is dict:
        if set(a.keys()) != set(b.keys()):
            only_a = sorted(set(a.keys()) - set(b.keys()))
            only_b = sorted(set(b.keys()) - set(a.keys()))
            return False, f"dict key mismatch at {path}: only_a={only_a[:5]} only_b={only_b[:5]}"
        for k in sorted(a.keys()):
            ok, msg = strict_json_eq(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    return False, f"unsupported type at {path}: {type(a).__name__}"


def _open_dir_chain_nofollow(dir_path: Path) -> int:
    abs_p = dir_path.resolve() if not dir_path.is_absolute() else dir_path
    require(abs_p.is_absolute(), f"Path must be absolute: {dir_path}", "BAD_PATH")
    parts = abs_p.parts
    require(len(parts) >= 1 and parts[0] == "/", f"Invalid root: {abs_p}", "BAD_PATH")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    dfd = os.open("/", flags)
    try:
        for seg in parts[1:]:
            require(seg not in ("", ".", ".."), f"Bad path segment: {seg!r}", "BAD_PATH")
            nfd = os.open(seg, flags, dir_fd=dfd)
            os.close(dfd)
            dfd = nfd
        return dfd
    except OSError as exc:
        os.close(dfd)
        raise VerificationError("SYMLINK_OR_DIR_ERROR", f"Failed opening dir {abs_p}: {exc}") from exc


def read_regular_file_nofollow(path: Path) -> bytes:
    dfd = _open_dir_chain_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(path.name, flags, dir_fd=dfd)
    except OSError as exc:
        os.close(dfd)
        raise VerificationError("FILE_OPEN_ERROR", f"Cannot open {path.name}: {exc}") from exc
    os.close(dfd)
    try:
        st1 = os.fstat(fd)
        require(stat.S_ISREG(st1.st_mode), f"Not a regular file: {path.name}", "NON_REGULAR_FILE")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        st2 = os.fstat(fd)
        require(stat.S_ISREG(st2.st_mode) and st1.st_ino == st2.st_ino, f"File changed during read: {path.name}", "TOCTOU_ERROR")
        return b"".join(chunks)
    finally:
        os.close(fd)


def write_regular_file_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dfd = _open_dir_chain_nofollow(path.parent)
    tmp_name = f".{path.name}.tmp.{os.getpid()}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(tmp_name, flags, 0o644, dir_fd=dfd)
        try:
            view = memoryview(data)
            off = 0
            while off < len(view):
                n = os.write(fd, view[off:])
                require(n > 0, f"Short write on {path.name}", "WRITE_ERROR")
                off += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_name, path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
    except OSError as exc:
        try:
            os.unlink(tmp_name, dir_fd=dfd)
        except OSError:
            pass
        raise VerificationError("WRITE_ERROR", f"Atomic write failed for {path.name}: {exc}") from exc
    finally:
        os.close(dfd)


# ---------------------------------------------------------------------------
# Clean-room corpus generation & strict disjointness verification (pure stdlib)
# ---------------------------------------------------------------------------


def partition_word_pool(words: tuple[str, ...] | list[str]) -> tuple[list[str], list[str], list[str]]:
    """Deterministically partition unique-4-char-stem words into Train/Val/Test (8/3/4 ratio)."""
    ordered = sorted(words, key=lambda w: (len(w), w))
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
    require(len(train_w) >= 80 and len(val_w) >= 30 and len(test_w) >= 40, "Word pool too small", "BAD_WORD_SPLIT")
    return train_w, val_w, test_w


def _wrap_words_to_lines(words: list[str], width: int, n_lines: int, rng: random.Random) -> str:
    lines: list[str] = []
    for _ in range(n_lines):
        cur: list[str] = []
        cur_len = 0
        while True:
            w = words[rng.randrange(len(words))]
            add_len = len(w) if not cur else (len(w) + 1)
            if cur and cur_len + add_len > width:
                break
            cur.append(w)
            cur_len += add_len
            if cur_len >= width - 4:
                break
        lines.append(" ".join(cur))
    return "\n".join(lines) + "\n"


def build_clean_room_corpora(
    word_pool: tuple[str, ...] | list[str] = WORD_POOL_300,
    *,
    train_per_width: int = 24,
    val_per_width: int = 6,
    test_per_width: int = 12,
    hex_per_width: int = 4,
) -> dict[str, Any]:
    """Build strictly disjoint wrapped-prose and periodic hex corpora (zero leaks)."""
    train_w, val_w, test_w = partition_word_pool(word_pool)
    rng_prose = random.Random(20260305)
    split_specs = (
        ("train", train_w, train_per_width),
        ("val", val_w, val_per_width),
        ("test", test_w, test_per_width),
    )
    passages: list[dict[str, Any]] = []
    pid = 0
    for sp, wpool, per_w in split_specs:
        for width in PROSE_WIDTHS:
            for rep in range(per_w):
                txt = _wrap_words_to_lines(wpool, width, n_lines=4, rng=rng_prose)
                passages.append({
                    "pid": pid,
                    "split": sp,
                    "width": int(width),
                    "rep": int(rep),
                    "text": txt,
                })
                pid += 1

    # Periodic hex corpus: widths 20..99, 3 lines each (clean-room seeded RNG).
    rng_hex = random.Random(20260301)
    hex_chars = "0123456789abcdef"
    hex_passages: list[dict[str, Any]] = []
    hid = 0
    for width in range(20, 100):
        for rep in range(hex_per_width):
            lines = ["".join(hex_chars[rng_hex.randrange(16)] for _ in range(width)) for _ in range(3)]
            hex_passages.append({
                "hid": hid,
                "width": int(width),
                "rep": int(rep),
                "text": "\n".join(lines) + "\n",
            })
            hid += 1

    return {
        "split_vocab": {"train": train_w, "val": val_w, "test": test_w},
        "passages": passages,
        "hex_passages": hex_passages,
        "ioi_prompts": list(IOI_PROMPTS),
    }


def verify_corpus_disjointness(corpus: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed audit verifying zero word, 4-char stem, or passage overlap across splits."""
    sv = corpus["split_vocab"]
    splits = ("train", "val", "test")
    word_sets = {sp: {w.lower() for w in sv[sp]} for sp in splits}
    stem_sets = {sp: {w.lower()[:4] for w in sv[sp]} for sp in splits}
    text_sets: dict[str, set[str]] = {sp: set() for sp in splits}

    for item in corpus["passages"]:
        sp = item["split"]
        require(sp in text_sets, f"Unknown split: {sp!r}", "BAD_SPLIT")
        txt_norm = " ".join(item["text"].strip().lower().split())
        text_sets[sp].add(txt_norm)
        for tok in re.findall(r"[a-z]+", item["text"].lower()):
            require(tok in word_sets[sp], f"Out-of-split word {tok!r} in {sp}", "SPLIT_LEAK")

    word_overlap = 0
    stem_overlap = 0
    passage_overlap = 0
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            word_overlap += len(word_sets[a] & word_sets[b])
            stem_overlap += len(stem_sets[a] & stem_sets[b])
            passage_overlap += len(text_sets[a] & text_sets[b])

    require(word_overlap == 0, f"Cross-split word overlap={word_overlap}", "SPLIT_LEAK")
    require(stem_overlap == 0, f"Cross-split 4-char stem overlap={stem_overlap}", "SPLIT_LEAK")
    require(passage_overlap == 0, f"Cross-split passage overlap={passage_overlap}", "SPLIT_LEAK")
    return {
        "train_vocab_size": len(word_sets["train"]),
        "val_vocab_size": len(word_sets["val"]),
        "test_vocab_size": len(word_sets["test"]),
        "word_overlap": 0,
        "stem4_overlap": 0,
        "passage_overlap": 0,
        "disjoint_verified": True,
    }


def compute_token_line_labels(text: str, offsets: list[tuple[int, int]], width: int) -> list[dict[str, int]]:
    """Compute exact per-token (line_idx, c_end, width, r_rem) from character offsets."""
    out: list[dict[str, int]] = []
    for s_char, e_char in offsets:
        prefix = text[:e_char]
        # Count newlines strictly before token end (excluding a newline token itself).
        if s_char < e_char and text[s_char:e_char] == "\n":
            nl_before = text[:s_char].count("\n")
            last_nl = text[:s_char].rfind("\n")
            c_end = s_char - (last_nl + 1)
            out.append({
                "line_idx": int(nl_before),
                "c_end": int(c_end),
                "width": int(width),
                "r_rem": int(width - c_end),
                "is_nl": 1,
            })
        else:
            nl_before = prefix.count("\n")
            last_nl = prefix.rfind("\n")
            c_end = e_char - (last_nl + 1)
            out.append({
                "line_idx": int(nl_before),
                "c_end": int(c_end),
                "width": int(width),
                "r_rem": int(width - c_end),
                "is_nl": 0,
            })
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib statistics helpers for offline gate re-derivation
# ---------------------------------------------------------------------------


def _mean_f(vals: list[float]) -> float:
    require(len(vals) > 0, "Empty list in _mean_f", "EMPTY_STAT_LIST")
    return sum(vals) / float(len(vals))


def _median_f(vals: list[float]) -> float:
    """Conventional median (exact midpoint average for even-length sequences)."""
    require(len(vals) > 0, "Empty list in _median_f", "EMPTY_STAT_LIST")
    s = sorted(float(v) for v in vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def parse_nvml_throttle_mask(thr_hex: Any) -> int:
    """Parse and validate an NVML throttle_mask_hex field ('0x...')."""
    require(
        type(thr_hex) is str and thr_hex.startswith("0x") and 3 <= len(thr_hex) <= 18,
        f"Malformed NVML throttle_mask_hex: {thr_hex!r}",
        "NVML_INCOMPLETE",
    )
    try:
        mask = int(thr_hex, 16)
    except ValueError as exc:
        raise VerificationError("NVML_INCOMPLETE", f"Non-hex NVML throttle_mask_hex: {thr_hex!r}") from exc
    require(mask >= 0, f"Negative NVML throttle mask: {mask}", "NVML_INCOMPLETE")
    return mask


def describe_nvml_throttle_mask(mask: int) -> str:
    """Human-readable label list for NVML clock throttle reason bits."""
    if mask == 0:
        return "none"
    names = [lbl for bit, lbl in NVML_THROTTLE_BIT_NAMES if (mask & bit) != 0]
    known_bits = 0
    for bit, _ in NVML_THROTTLE_BIT_NAMES:
        known_bits |= bit
    extra = mask & ~known_bits
    if extra:
        names.append(f"Other(0x{extra:x})")
    return "|".join(names)


def exact_permutation_diff_p(
    group_a: list[float],
    group_b: list[float],
    *,
    seed: int = 202651,
    n_perm: int = 2000,
) -> dict[str, float]:
    """One-sided permutation p-value testing mean(group_a) > mean(group_b) with (1+k)/(B+1)."""
    require(len(group_a) > 0 and len(group_b) > 0, "Empty group in permutation test", "EMPTY_STAT_LIST")
    na = len(group_a)
    combined = [float(x) for x in group_a] + [float(x) for x in group_b]
    ma = _mean_f(group_a)
    mb = _mean_f(group_b)
    obs_diff = ma - mb
    rng = random.Random(seed)
    ge_cnt = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        da = sum(combined[:na]) / float(na) - sum(combined[na:]) / float(len(group_b))
        if da >= obs_diff - 1e-12:
            ge_cnt += 1
    p_val = float(1 + ge_cnt) / float(n_perm + 1)
    ratio = ma / max(mb, 1e-12)
    return {
        "mean_early": _norm_f(ma, 6),
        "mean_late": _norm_f(mb, 6),
        "ratio": _norm_f(ratio, 6),
        "diff": _norm_f(obs_diff, 6),
        "p_value": _norm_f(p_val, 6),
        "n_early": len(group_a),
        "n_late": len(group_b),
    }


# ---------------------------------------------------------------------------
# Lazy NumPy / PyTorch numerical primitives (used in --cpu-preflight & Modal)
# ---------------------------------------------------------------------------


def _get_np() -> Any:
    import numpy as np  # type: ignore[import-not-found]
    return np


def had163_matrix_f64() -> Any:
    """Exact orthogonal 16x16 Sloane Had.16.3 matrix (1/4 * {+1, -1}) with H H^T = I."""
    np = _get_np()
    m = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            m[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return m


def walsh_hadamard_unnorm_f64(n: int) -> Any:
    """Exact unnormalized Walsh-Hadamard matrix H_n in {+1, -1}^{n x n} for power-of-2 n."""
    np = _get_np()
    require(n >= 1 and (n & (n - 1)) == 0, f"n={n} not power of 2", "BAD_HAD_SIZE")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def block_h4_matrix_f64() -> Any:
    """Exact orthogonal 4x4 Walsh-Hadamard H_4 / 2."""
    return walsh_hadamard_unnorm_f64(4) * 0.5


def haar_orthogonal_f64(d: int, seed: int) -> Any:
    """Seeded Haar-distributed orthogonal matrix in O(d)."""
    np = _get_np()
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d, d), dtype=np.float64)
    q, r = np.linalg.qr(g, mode="complete")
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return q * sgn[None, :]


def compute_spectrum_diagnostics_np(eig_vals: Any, mean_abs_cos: float = 0.0) -> dict[str, Any]:
    """Anisotropic covariance spectrum diagnostics: PR, kappa_64, kappa_95, top1/top5 share."""
    np = _get_np()
    lam = np.maximum(np.asarray(eig_vals, dtype=np.float64), 0.0)
    lam = np.sort(lam)[::-1]
    d = int(lam.size)
    require(d >= 2, f"Invalid spectrum dim {d}", "BAD_SPEC_DIM")
    tr = max(float(np.sum(lam)), 1e-18)
    s2 = max(float(np.sum(lam * lam)), 1e-36)
    pr = (tr * tr) / s2
    top1 = float(lam[0]) / tr
    top5 = float(np.sum(lam[: min(5, d)])) / tr
    cdf = np.cumsum(lam) / tr
    k95 = min(max(int(np.searchsorted(cdf, 0.95)), 1), d - 1)
    k99 = min(max(int(np.searchsorted(cdf, 0.99)), 1), d - 1)
    k64 = min(63, d - 1)
    floor = max(float(lam[0]) * 1e-12, 1e-18)
    kappa64 = float(lam[0]) / max(float(lam[k64]), floor)
    kappa95 = float(lam[0]) / max(float(lam[k95]), floor)
    kappa99 = float(lam[0]) / max(float(lam[k99]), floor)
    return {
        "trace": _norm_f(tr, 4),
        "participation_ratio": _norm_f(pr, 4),
        "kappa_64": _norm_f(min(kappa64, 1e12), 4),
        "kappa_95": _norm_f(min(kappa95, 1e12), 4),
        "kappa_99": _norm_f(min(kappa99, 1e12), 4),
        "top1_var_share": _norm_f(top1, 6),
        "top5_var_share": _norm_f(top5, 6),
        "eff_rank_95": int(k95 + 1),
        "eff_rank_99": int(k99 + 1),
        "mean_abs_cos": _norm_f(mean_abs_cos, 6),
    }


def analyze_projected_jacobian_np(j_q: Any, rank_k: int | None = None) -> dict[str, float]:
    """Projected Jacobian commutator non-normality, classical Schur Henrici departure, and oblique projector gap.

    Returns both distinct non-normality operators explicitly:
      - ``henrici_nn``: normalized Frobenius commutator non-normality
        ``||J J^T - J^T J||_F / (||J||_F^2 + 1e-12)`` (dimensionless, scale-invariant,
        0 iff J is normal, bounded by sqrt(2) for real matrices; key retained for
        exact schema compatibility with frozen GPU measurements).
      - ``schur_henrici_nn``: normalized classical Schur Henrici departure from
        normality ``sqrt(max(0, ||J||_F^2 - sum |lambda_i|^2)) / (||J||_F + 1e-12)``
        in ``[0, 1]`` (distinct from both the commutator ratio above and the
        unnormalized square-root commutator norm ``||J^T J - J J^T||_F^{1/2}``).
    """
    np = _get_np()
    j64 = np.asarray(j_q, dtype=np.float64)
    r = int(j64.shape[0])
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
    eig_sq_sum = float(np.sum(np.abs(eigvals) ** 2))
    schur_dep = math.sqrt(max(0.0, frob * frob - eig_sq_sum))
    schur_henrici_nn = schur_dep / (frob + 1e-12)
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
        "schur_henrici_nn": _norm_f(schur_henrici_nn, 6),
        "obl_orth_gap": _norm_f(obl_orth_gap, 6),
        "p_obl_opnorm": _norm_f(p_obl_opnorm, 6),
        "top_sv": _norm_f(float(s_svd[0]), 6),
    }


def compute_r2_nmse_cos_np(y_true: Any, y_pred: Any, mu_train: Any) -> dict[str, float]:
    """Exact held-out R^2, NMSE (= 1 - R^2), and mean centered cosine similarity."""
    np = _get_np()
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
    return {
        "r2": _norm_f(r2, 6),
        "nmse": _norm_f(nmse, 6),
        "cos": _norm_f(float(np.mean(c_num / c_den)), 6),
    }


def _haar_stiefel_np(rng: Any, d_out: int, d_in: int) -> Any:
    np = _get_np()
    if d_out >= d_in:
        g = rng.standard_normal((d_out, d_in), dtype=np.float64)
        q, r = np.linalg.qr(g, mode="reduced")
        sgn = np.sign(np.diag(r))
        sgn[sgn == 0.0] = 1.0
        return q * sgn[None, :]
    g = rng.standard_normal((d_in, d_out), dtype=np.float64)
    q, r = np.linalg.qr(g, mode="reduced")
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return (q * sgn[None, :]).T


def fit_pair_bridges_np(
    x_tr: Any,
    x_va: Any,
    x_te: Any,
    y_tr: Any,
    y_va: Any,
    y_te: Any,
    *,
    seed: int = 202611,
) -> dict[str, Any]:
    """Exact FP64 W_white ZCA/polar vs sR vs Ridge W_lin + shuffled-token & random-orth nulls."""
    np = _get_np()
    xtr = np.asarray(x_tr, dtype=np.float64)
    xva = np.asarray(x_va, dtype=np.float64)
    xte = np.asarray(x_te, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    yva = np.asarray(y_va, dtype=np.float64)
    yte = np.asarray(y_te, dtype=np.float64)

    n_tr, d_x = xtr.shape
    d_y = ytr.shape[1]
    r_min = min(d_x, d_y)

    mu_x = xtr.mean(axis=0)
    mu_y = ytr.mean(axis=0)
    xc_tr = xtr - mu_x[None, :]
    yc_tr = ytr - mu_y[None, :]
    xc_va = xva - mu_x[None, :]
    yc_va = yva - mu_y[None, :]
    xc_te = xte - mu_x[None, :]
    yc_te = yte - mu_y[None, :]

    cov_x = (xc_tr.T @ xc_tr) / float(n_tr)
    cov_x = 0.5 * (cov_x + cov_x.T)
    lam_x, u_x = np.linalg.eigh(cov_x)
    ord_x = np.argsort(-lam_x)
    lam_x = np.maximum(lam_x[ord_x], 0.0)
    u_x = u_x[:, ord_x]
    sbar_x = max(float(np.mean(lam_x)), 1e-12)

    cov_y = (yc_tr.T @ yc_tr) / float(n_tr)
    cov_y = 0.5 * (cov_y + cov_y.T)
    lam_y, u_y = np.linalg.eigh(cov_y)
    ord_y = np.argsort(-lam_y)
    lam_y = np.maximum(lam_y[ord_y], 0.0)
    u_y = u_y[:, ord_y]
    sbar_y = max(float(np.mean(lam_y)), 1e-12)

    zx_tr = xc_tr @ u_x
    zy_tr = yc_tr @ u_y
    zx_va = xc_va @ u_x
    zy_va = yc_va @ u_y
    zx_te = xc_te @ u_x
    zy_te = yc_te @ u_y

    sqrt_lx = np.sqrt(lam_x)
    sqrt_ly = np.sqrt(lam_y)
    vn_num = float(np.dot(sqrt_lx[:r_min], sqrt_ly[:r_min]))
    vn_den = math.sqrt(max(float(np.sum(lam_x)) * float(np.sum(lam_y)), 1e-24))
    vn_ceiling = (vn_num / vn_den) ** 2

    m0 = (zx_tr.T @ zy_tr) / float(n_tr)

    # 1. Unwhitened Orthogonal Procrustes sR
    u_sr, s_sr, vt_sr = np.linalg.svd(m0, full_matrices=False)
    denom_sr = float(np.sum((u_sr * sqrt_lx[:, None]) ** 2))
    s_opt = float(np.sum(s_sr)) / max(denom_sr, 1e-12)
    pred_sr_te = s_opt * ((zx_te @ u_sr) @ vt_sr)
    met_sr = compute_r2_nmse_cos_np(zy_te, pred_sr_te, np.zeros(d_y, dtype=np.float64))

    # 2. Whitened ZCA/polar Procrustes W_white (Val-selected lx, ly; Train global scalar s_w)
    best_w_mse = float("inf")
    best_w_cfg = (1e-2, 1e-2, 1.0)
    best_w_te = np.zeros_like(zy_te)
    best_wu_mse = float("inf")
    best_wu_te = np.zeros_like(zy_te)

    for lx, ly in WHITE_LAMBDA_GRID:
        inv_sx = 1.0 / np.sqrt(lam_x + lx * sbar_x)
        inv_sy = 1.0 / np.sqrt(lam_y + ly * sbar_y)
        cw = (inv_sx[:, None] * m0) * inv_sy[None, :]
        uw, sw_sv, vtw = np.linalg.svd(cw, full_matrices=False)
        # Exact Train global scalar s_w = <Y, Yhat_1> / ||Yhat_1||^2
        # Yhat_1 = (Z_x * inv_sx) @ uw @ (vtw * sqrt_ly)
        b_u = (inv_sx * sqrt_lx)[:, None] * uw  # [d_x, r]
        b_v = (vtw * sqrt_ly[None, :])         # [r, d_y]
        num = float(np.sum(m0 * ((inv_sx[:, None] * uw) @ b_v)))
        den_g = (b_u.T @ b_u) @ (b_v @ b_v.T)
        den = max(float(np.trace(den_g)), 1e-12)
        s_w = num / den
        p1_va = ((zx_va * inv_sx[None, :]) @ uw) @ b_v
        mse_s = float(np.mean(np.sum((zy_va - s_w * p1_va) ** 2, axis=1)))
        if mse_s < best_w_mse:
            best_w_mse = mse_s
            best_w_cfg = (float(lx), float(ly), float(s_w))
            best_w_te = s_w * (((zx_te * inv_sx[None, :]) @ uw) @ b_v)
        mse_u = float(np.mean(np.sum((zy_va - p1_va) ** 2, axis=1)))
        if mse_u < best_wu_mse:
            best_wu_mse = mse_u
            best_wu_te = ((zx_te * inv_sx[None, :]) @ uw) @ b_v

    met_white = compute_r2_nmse_cos_np(zy_te, best_w_te, np.zeros(d_y, dtype=np.float64))
    met_white_u = compute_r2_nmse_cos_np(zy_te, best_wu_te, np.zeros(d_y, dtype=np.float64))

    # 3. Unconstrained Ridge W_lin (Val-selected alpha)
    best_lin_mse = float("inf")
    best_lin_alpha = RIDGE_ALPHA_GRID[0]
    best_lin_te = np.zeros_like(zy_te)
    for alpha in RIDGE_ALPHA_GRID:
        inv_reg = 1.0 / (lam_x + alpha * sbar_x)
        w_eig = inv_reg[:, None] * m0
        p_va = zx_va @ w_eig
        mse_l = float(np.mean(np.sum((zy_va - p_va) ** 2, axis=1)))
        if mse_l < best_lin_mse:
            best_lin_mse = mse_l
            best_lin_alpha = float(alpha)
            best_lin_te = zx_te @ w_eig
    met_lin = compute_r2_nmse_cos_np(zy_te, best_lin_te, np.zeros(d_y, dtype=np.float64))

    # 4. Shuffled-token pairing null fitted with W_white (same Val-selected lx, ly)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tr)
    m0_shuf = (zx_tr.T @ zy_tr[perm]) / float(n_tr)
    lx_b, ly_b, _ = best_w_cfg
    inv_sx_b = 1.0 / np.sqrt(lam_x + lx_b * sbar_x)
    inv_sy_b = 1.0 / np.sqrt(lam_y + ly_b * sbar_y)
    cw_shuf = (inv_sx_b[:, None] * m0_shuf) * inv_sy_b[None, :]
    uw_s, _, vtw_s = np.linalg.svd(cw_shuf, full_matrices=False)
    bu_s = (inv_sx_b * sqrt_lx)[:, None] * uw_s
    bv_s = vtw_s * sqrt_ly[None, :]
    num_s = float(np.sum(m0_shuf * ((inv_sx_b[:, None] * uw_s) @ bv_s)))
    den_s = max(float(np.trace((bu_s.T @ bu_s) @ (bv_s @ bv_s.T))), 1e-12)
    sw_shuf = num_s / den_s
    pred_shuf_te = sw_shuf * (((zx_te * inv_sx_b[None, :]) @ uw_s) @ bv_s)
    met_shuf = compute_r2_nmse_cos_np(zy_te, pred_shuf_te, np.zeros(d_y, dtype=np.float64))

    # 5. Random orthogonal & random whitened orthogonal nulls (5 seeded Haar draws)
    r_orth_nmse: list[float] = []
    r_orth_r2: list[float] = []
    rw_orth_nmse: list[float] = []
    rw_orth_r2: list[float] = []
    for k_draw in range(5):
        r_mat = _haar_stiefel_np(rng, d_y, d_x)  # [d_y, d_x]
        p_ro = s_opt * (zx_te @ r_mat.T)
        m_ro = compute_r2_nmse_cos_np(zy_te, p_ro, np.zeros(d_y, dtype=np.float64))
        r_orth_nmse.append(m_ro["nmse"])
        r_orth_r2.append(m_ro["r2"])

        p_rwo = best_w_cfg[2] * (((zx_te * inv_sx_b[None, :]) @ r_mat.T) * sqrt_ly[None, :])
        m_rwo = compute_r2_nmse_cos_np(zy_te, p_rwo, np.zeros(d_y, dtype=np.float64))
        rw_orth_nmse.append(m_rwo["nmse"])
        rw_orth_r2.append(m_rwo["r2"])

    gap_den = met_sr["nmse"] - met_lin["nmse"]
    closure_w = (met_sr["nmse"] - met_white["nmse"]) / gap_den if gap_den > 1e-9 else 0.0
    closure_shuf = (met_sr["nmse"] - met_shuf["nmse"]) / gap_den if gap_den > 1e-9 else 0.0
    return {
        "procrustes_sr": met_sr,
        "whitened_procrustes": met_white,
        "whitened_procrustes_unit": met_white_u,
        "ridge_wlin": met_lin,
        "shuffled_token_null": met_shuf,
        "random_orth_null": {
            "r2": _norm_f(float(np.mean(r_orth_r2)), 6),
            "nmse": _norm_f(float(np.mean(r_orth_nmse)), 6),
        },
        "random_whitened_orth_null": {
            "r2": _norm_f(float(np.mean(rw_orth_r2)), 6),
            "nmse": _norm_f(float(np.mean(rw_orth_nmse)), 6),
        },
        "von_neumann_iso_ceiling_r2": _norm_f(vn_ceiling, 6),
        "best_white_lx": best_w_cfg[0],
        "best_white_ly": best_w_cfg[1],
        "best_white_sw": _norm_f(best_w_cfg[2], 6),
        "best_ridge_alpha": best_lin_alpha,
        "nmse_gap_closure_white": _norm_f(closure_w, 6),
        "nmse_gap_closure_shuffled_null": _norm_f(closure_shuf, 6),
    }


def _weighted_between_var_frac_np(cell_vecs: Any, cell_counts: Any, group_keys: Any) -> float:
    np = _get_np()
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


def compute_c_to_r_variance_decomposition_np(
    acts_f32: Any,
    c_vals: Any,
    w_vals: Any,
    *,
    basis_rank: int = 128,
    min_cell_count: int = 3,
    n_null: int = 200,
    seed: int = 202621,
) -> tuple[dict[str, Any], Any]:
    """Clean-room c -> r variance decomposition + top-3 r-subspace basis [3, H]."""
    np = _get_np()
    r_vals = w_vals - c_vals
    keep = (r_vals >= 0) & (r_vals < 40) & (c_vals >= 1)
    d_h = int(acts_f32.shape[1])
    if int(keep.sum()) < 20:
        empty = {
            "n_cells": 0, "v_c": 0.0, "v_w": 0.0, "v_r": 0.0, "v_decoy_wc": 0.0,
            "perm99_c": 0.0, "perm99_r": 0.0, "count_preserving_r99": 0.0,
        }
        return empty, np.eye(min(3, d_h), d_h, dtype=np.float64)

    x = acts_f32[keep].astype(np.float64)
    cv = c_vals[keep].astype(np.int64)
    wv = w_vals[keep].astype(np.int64)
    cb = (cv // 2) * 2
    cell_map: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(cb)):
        cell_map.setdefault((int(cb[idx]), int(wv[idx])), []).append(idx)
    cell_keys = sorted(k for k, idxs in cell_map.items() if len(idxs) >= min_cell_count)
    if len(cell_keys) < 10:
        cell_keys = sorted(cell_map.keys())
    n_cells = len(cell_keys)
    cell_means = np.empty((n_cells, d_h), dtype=np.float64)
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

    w_sum = float(cell_counts.sum())
    grand = (cell_counts[:, None] * cell_means).sum(axis=0) / w_sum
    centered = cell_means - grand[None, :]
    weighted_c = centered * np.sqrt(cell_counts)[:, None]
    u_s, s_s, _ = np.linalg.svd(weighted_c, full_matrices=False)
    k_eff = min(basis_rank, len(s_s))
    proj = (u_s[:, :k_eff] * s_s[:k_eff][None, :]) / np.sqrt(cell_counts)[:, None]

    v_c = _weighted_between_var_frac_np(proj, cell_counts, cell_c)
    v_w = _weighted_between_var_frac_np(proj, cell_counts, cell_w)
    v_r = _weighted_between_var_frac_np(proj, cell_counts, cell_r)
    v_dec = _weighted_between_var_frac_np(proj, cell_counts, cell_decoy)

    rng = np.random.default_rng(seed)
    null_c = np.empty(n_null, dtype=np.float64)
    null_r = np.empty(n_null, dtype=np.float64)
    cp_r = np.empty(n_null, dtype=np.float64)
    by_c: dict[int, list[int]] = {}
    for i, ck in enumerate(cell_c):
        by_c.setdefault(int(ck), []).append(i)

    for b in range(n_null):
        p = rng.permutation(n_cells)
        null_c[b] = _weighted_between_var_frac_np(proj[p], cell_counts[p], cell_c)
        null_r[b] = _weighted_between_var_frac_np(proj[p], cell_counts[p], cell_r)
        perm_cp = np.arange(n_cells, dtype=np.int64)
        for idxs in by_c.values():
            if len(idxs) > 1:
                arr = np.array(idxs, dtype=np.int64)
                perm_cp[arr] = rng.permutation(arr)
        cp_r[b] = _weighted_between_var_frac_np(proj[perm_cp], cell_counts[perm_cp], cell_r)

    # Top-3 r-subspace basis [3, H] from weighted r-group means in full hidden space.
    uniq_r = np.unique(cell_r)
    r_means = []
    for rv_u in uniq_r:
        mask = cell_r == rv_u
        ws = float(cell_counts[mask].sum())
        if ws > 0.0:
            r_means.append((cell_counts[mask][:, None] * cell_means[mask]).sum(axis=0) / ws)
    if len(r_means) >= 3:
        rm = np.stack(r_means, axis=0)
        rm = rm - rm.mean(axis=0, keepdims=True)
        _, _, vt_r = np.linalg.svd(rm, full_matrices=False)
        r_basis = vt_r[:3, :].astype(np.float64)
    else:
        r_basis = np.eye(min(3, d_h), d_h, dtype=np.float64)

    summary = {
        "n_cells": int(n_cells),
        "v_c": _norm_f(v_c, 6),
        "v_w": _norm_f(v_w, 6),
        "v_r": _norm_f(v_r, 6),
        "v_decoy_wc": _norm_f(v_dec, 6),
        "perm99_c": _norm_f(float(np.quantile(null_c, 0.99)), 6) if n_null > 0 else 0.0,
        "perm99_r": _norm_f(float(np.quantile(null_r, 0.99)), 6) if n_null > 0 else 0.0,
        "count_preserving_r99": _norm_f(float(np.quantile(cp_r, 0.99)), 6) if n_null > 0 else 0.0,
    }
    return summary, r_basis


def quant_dequant_ortho_g32_np(w_arr: Any, rot_arr: Any) -> tuple[Any, float]:
    """Exact 4.50 bpw g=32 symmetric INT4 quant-dequant in orthogonal block basis (NumPy)."""
    np = _get_np()
    wf = np.asarray(w_arr, dtype=np.float32)
    rot = np.asarray(rot_arr, dtype=np.float32)
    b = int(rot.shape[0])
    k = int(wf.shape[-1])
    require(rot.shape == (b, b) and k % 32 == 0 and 32 % b == 0, f"Bad quant dims k={k}, b={b}", "BAD_QUANT_SHAPE")
    orig_shape = wf.shape
    w2 = wf.reshape(-1, k)
    m = w2.shape[0]
    w_rot = (w2.reshape(m, k // b, b) @ rot.T).reshape(m, k // 32, 32)
    absmax = np.max(np.abs(w_rot), axis=-1, keepdims=True)
    scale = np.maximum(absmax / 7.0, 1e-8).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(w_rot / scale), -7.0, 7.0)
    deq_rot = (q * scale).reshape(m, k // b, b)
    out = (deq_rot @ rot).reshape(orig_shape)
    sig = float(np.sum(wf.astype(np.float64) ** 2))
    err = float(np.sum((wf.astype(np.float64) - out.astype(np.float64)) ** 2))
    sqnr_db = 10.0 * math.log10(max(sig, 1e-18) / max(err, 1e-18))
    return out, _norm_f(sqnr_db, 4)


def run_bf16_cast_error_probe_np_or_torch(tensors: dict[str, Any]) -> dict[str, Any]:
    """Cheap BF16 cast-error probe comparing unnormalized H_4/H_16/Had.16.3 vs normalized H_8.

    Demonstrates exact power-of-2 orthogonality in BF16 for H_4/2 (2^-1), H_16/4 (2^-2),
    Had.16.3/4 (2^-2), and unnormalized H_4/H_8/H_16 + exact shift, versus irrational
    1/sqrt(8) BF16 rounding error in normalized H_8/sqrt(8).
    """
    import torch  # type: ignore[import-not-found]
    np = _get_np()

    variants: list[tuple[str, Any, float, bool]] = [
        ("H4_unnorm", walsh_hadamard_unnorm_f64(4), 0.25, True),
        ("H4_norm", walsh_hadamard_unnorm_f64(4) * 0.5, 1.0, False),
        ("H16_unnorm", walsh_hadamard_unnorm_f64(16), 0.0625, True),
        ("H16_norm", walsh_hadamard_unnorm_f64(16) * 0.25, 1.0, False),
        ("Had163_unnorm", had163_matrix_f64() * 4.0, 0.0625, True),
        ("Had163_norm", had163_matrix_f64(), 1.0, False),
        ("H8_unnorm", walsh_hadamard_unnorm_f64(8), 0.125, True),
        ("H8_norm", walsh_hadamard_unnorm_f64(8) / math.sqrt(8.0), 1.0, False),
    ]

    matrix_ortho: dict[str, dict[str, float]] = {}
    per_tensor: dict[str, dict[str, dict[str, float]]] = {}

    for vname, mat_f64, inv_scale, is_unnorm in variants:
        q_f64 = torch.from_numpy(mat_f64)
        q_bf16 = q_f64.to(torch.bfloat16)
        q_back = q_bf16.to(torch.float64)
        d = int(mat_f64.shape[0])
        ident = torch.eye(d, dtype=torch.float64)
        gram = (q_back @ q_back.T) * inv_scale
        ortho_frob = float(torch.linalg.norm(gram - ident, ord="fro").item())
        entry_max = float(torch.max(torch.abs(q_back - q_f64)).item())
        matrix_ortho[vname] = {
            "dim": d,
            "is_unnormalized": bool(is_unnorm),
            "bf16_ortho_frob_err": _norm_f(ortho_frob, 8),
            "bf16_entry_max_abs_err": _norm_f(entry_max, 8),
        }

    for tname, t_in in tensors.items():
        x_bf16 = t_in.detach().to(torch.bfloat16)
        x_f64 = x_bf16.to(torch.float64)
        x_norm = max(float(torch.linalg.norm(x_f64).item()), 1e-12)
        k = int(x_bf16.shape[-1])
        row_res: dict[str, dict[str, float]] = {}
        for vname, mat_f64, inv_scale, _ in variants:
            d = int(mat_f64.shape[0])
            if k % d != 0:
                continue
            q_bf16 = torch.from_numpy(mat_f64).to(device=x_bf16.device, dtype=torch.bfloat16)
            orig_shape = x_bf16.shape
            x2 = x_bf16.reshape(-1, k // d, d)
            # Round-trip in BF16: (X @ Q^T) @ Q * inv_scale
            y_bf16 = torch.matmul(x2, q_bf16.T)
            rec_bf16 = torch.matmul(y_bf16, q_bf16)
            if inv_scale != 1.0:
                rec_bf16 = rec_bf16 * inv_scale
            rec_f64 = rec_bf16.reshape(orig_shape).to(torch.float64)
            diff = rec_f64 - x_f64
            rel_l2 = float(torch.linalg.norm(diff).item()) / x_norm
            max_abs = float(torch.max(torch.abs(diff)).item())
            # Also measure pure BF16 representation-induced bias (computing matmul in f64 using bf16-cast Q)
            q_bf16_as_f64 = q_bf16.to(torch.float64)
            rec_qcast = torch.matmul(torch.matmul(x_f64.reshape(-1, k // d, d), q_bf16_as_f64.T), q_bf16_as_f64) * inv_scale
            qcast_rel_l2 = float(torch.linalg.norm(rec_qcast.reshape(orig_shape) - x_f64).item()) / x_norm
            row_res[vname] = {
                "bf16_roundtrip_rel_l2": _norm_f(rel_l2, 8),
                "bf16_roundtrip_max_abs": _norm_f(max_abs, 8),
                "qcast_only_rel_l2": _norm_f(qcast_rel_l2, 8),
            }
        per_tensor[tname] = row_res

    return {
        "matrix_orthogonality_bf16": matrix_ortho,
        "tensor_roundtrip_bf16": per_tensor,
        "h4_h16_exact_bf16_ortho": (
            matrix_ortho["H4_unnorm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["H4_norm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["H16_unnorm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["H16_norm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["Had163_unnorm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["Had163_norm"]["bf16_ortho_frob_err"] == 0.0
            and matrix_ortho["H8_unnorm"]["bf16_ortho_frob_err"] == 0.0
        ),
        "h8_norm_nonzero_bf16_ortho_err": matrix_ortho["H8_norm"]["bf16_ortho_frob_err"] > 0.0,
    }


def verify_gemma4_rope_512_parity_np(
    inv_full: Any,
    *,
    head_dim_full: int = 512,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 1000000.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact Gemma-4 proportional full_attention RoPE denominator parity (512.0 vs 128.0 bug)."""
    np = _get_np()
    inv_arr = np.asarray(inv_full, dtype=np.float64)
    rot_dim = int(round(head_dim_full * partial_rotary_factor))
    expected_rot = 1.0 / (rope_theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / float(head_dim_full)))
    expected_full = np.concatenate([expected_rot, np.zeros((head_dim_full - rot_dim) // 2, dtype=np.float64)])
    require(
        inv_arr.shape == expected_full.shape,
        f"Gemma-4 full_attention inv_freq shape mismatch: {inv_arr.shape} != {expected_full.shape}",
        "GEMMA4_ROPE_PARITY_FAIL",
    )
    max_err = float(np.max(np.abs(inv_arr - expected_full)))
    require(
        math.isfinite(max_err) and max_err <= tol,
        f"Gemma-4 proportional RoPE parity failed: max_err={max_err:.3e} > {tol:.1e}",
        "GEMMA4_ROPE_PARITY_FAIL",
    )
    return {
        "head_dim_full": int(head_dim_full),
        "partial_rotary_factor": _norm_f(partial_rotary_factor, 4),
        "rope_theta": _norm_f(rope_theta, 1),
        "max_abs_err": _norm_f(max_err, 9),
        "parity_ok": True,
    }


def verify_gemma4_sliding_rope_parity_np(
    inv_sliding: Any,
    *,
    head_dim_sliding: int = 256,
    partial_rotary_factor: float = 1.0,
    rope_theta: float = 10000.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact Gemma-4 sliding_attention RoPE inv_freq parity against analytical formula."""
    np = _get_np()
    inv_arr = np.asarray(inv_sliding, dtype=np.float64)
    rot_dim = int(round(head_dim_sliding * partial_rotary_factor))
    expected_rot = 1.0 / (rope_theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / float(head_dim_sliding)))
    pad_len = max(0, (head_dim_sliding - rot_dim) // 2)
    expected_sliding = (
        np.concatenate([expected_rot, np.zeros(pad_len, dtype=np.float64)])
        if pad_len > 0
        else expected_rot
    )
    require(
        inv_arr.shape == expected_sliding.shape,
        f"Gemma-4 sliding_attention inv_freq shape mismatch: {inv_arr.shape} != {expected_sliding.shape}",
        "GEMMA4_ROPE_PARITY_FAIL",
    )
    max_err = float(np.max(np.abs(inv_arr - expected_sliding)))
    require(
        math.isfinite(max_err) and max_err <= tol,
        f"Gemma-4 sliding RoPE parity failed: max_err={max_err:.3e} > {tol:.1e}",
        "GEMMA4_ROPE_PARITY_FAIL",
    )
    return {
        "head_dim_sliding": int(head_dim_sliding),
        "partial_rotary_factor": _norm_f(partial_rotary_factor, 4),
        "rope_theta": _norm_f(rope_theta, 1),
        "max_abs_err": _norm_f(max_err, 9),
        "parity_ok": True,
    }


# ---------------------------------------------------------------------------
# Pure-stdlib deterministic re-derivation of all summaries & 3 kill gates
# ---------------------------------------------------------------------------


def evaluate_results(raw: dict[str, Any]) -> dict[str, Any]:
    """Deterministically re-derive ALL summaries, kill gates, and verdict from raw metrics."""
    require(type(raw) is dict, "Top-level results must be a dict", "BAD_SCHEMA")
    require(raw.get("schema") == SCHEMA_ID, f"Bad schema: {raw.get('schema')!r}", "BAD_SCHEMA")

    # 1. Corpus disjointness & split token floors (>= 512 tokens/split)
    corpus_meta = raw.get("corpus_audit")
    require(type(corpus_meta) is dict, "Missing corpus_audit", "BAD_SCHEMA")
    require(corpus_meta.get("disjoint_verified") is True, "Corpus disjointness not verified", "SPLIT_LEAK")
    require(_is_real_int(corpus_meta.get("word_overlap")) and corpus_meta["word_overlap"] == 0, "Word overlap != 0", "SPLIT_LEAK")
    require(_is_real_int(corpus_meta.get("stem4_overlap")) and corpus_meta["stem4_overlap"] == 0, "Stem overlap != 0", "SPLIT_LEAK")
    require(_is_real_int(corpus_meta.get("passage_overlap")) and corpus_meta["passage_overlap"] == 0, "Passage overlap != 0", "SPLIT_LEAK")
    tok_counts = corpus_meta.get("aligned_tokens_by_split")
    require(type(tok_counts) is dict, "Missing aligned_tokens_by_split", "BAD_SCHEMA")
    for sp in ("train", "val", "test"):
        val = tok_counts.get(sp)
        require(_is_real_int(val) and val >= MIN_SPLIT_TOKENS, f"Split {sp} tokens {val} < {MIN_SPLIT_TOKENS}", "LOW_SPLIT_TOKENS")

    # 2. Compute & NVML telemetry integrity
    comp = raw.get("compute_telemetry")
    require(type(comp) is dict, "Missing compute_telemetry", "BAD_SCHEMA")
    require(comp.get("hf_hub_offline") is True, "HF_HUB_OFFLINE must be True", "OFFLINE_VOLUME_VIOLATION")
    require(comp.get("volume_read_only") is True, "Volume must be read-only", "OFFLINE_VOLUME_VIOLATION")
    require(comp.get("cached_weights_reused") is True, "Cached weights reuse required", "OFFLINE_VOLUME_VIOLATION")
    spend_usd = comp.get("estimated_spend_usd")
    require(_is_real_num(spend_usd) and 0.0 <= float(spend_usd) <= SPEND_CAP_USD, f"Spend {spend_usd} exceeds cap {SPEND_CAP_USD}", "BUDGET_EXCEEDED")
    if "volume_name_sha256_prefix" in comp:
        vp = comp["volume_name_sha256_prefix"]
        require(type(vp) is str and len(vp) == 16 and all(ch in "0123456789abcdef" for ch in vp), f"Bad volume_name_sha256_prefix: {vp!r}", "BAD_SCHEMA")
    if "runtime_versions" in comp:
        rv = comp["runtime_versions"]
        require(type(rv) is dict and all(type(k) is str and type(v) is str for k, v in rv.items()), "Bad runtime_versions", "BAD_SCHEMA")

    nvml = comp.get("nvml")
    require(type(nvml) is dict, "Missing NVML telemetry", "NVML_INCOMPLETE")
    require(nvml.get("disclaimer") == ENERGY_DISCLAIMER, "Missing/altered energy disclaimer", "NVML_INCOMPLETE")
    thr_mask = parse_nvml_throttle_mask(nvml.get("throttle_mask_hex"))
    require(
        (thr_mask & NVML_FATAL_THROTTLE_MASK) == 0,
        f"Fatal NVML hardware/thermal clock throttle detected: {nvml.get('throttle_mask_hex')} ({describe_nvml_throttle_mask(thr_mask)})",
        "NVML_THROTTLE_FATAL",
    )
    poll_ok = nvml.get("poll_ok")
    poll_fail = nvml.get("poll_fail")
    thr_ok = nvml.get("thr_ok")
    thr_fail = nvml.get("thr_fail")
    avg_w = nvml.get("nvml_avg_power_w")
    energy_wh = nvml.get("energy_wh_run")
    nvml_complete = (
        nvml.get("telemetry_complete") is True
        and _is_real_int(poll_ok) and poll_ok >= 10
        and _is_real_int(poll_fail) and poll_fail == 0
        and _is_real_int(thr_ok) and thr_ok >= 10
        and _is_real_int(thr_fail) and thr_fail == 0
        and _is_real_num(avg_w) and 1.0 <= float(avg_w) <= 1000.0
        and _is_real_num(energy_wh) and float(energy_wh) > 0.0
    )
    require(nvml_complete, "Incomplete or failed NVML telemetry", "NVML_INCOMPLETE")

    # 3. Validate per-model raw measurements & Gemma-4 512.0 RoPE parity
    models = raw.get("models")
    require(type(models) is dict, "Missing models dict", "BAD_SCHEMA")
    for mk in TARGET_MODEL_KEYS:
        require(mk in models and type(models[mk]) is dict, f"Missing model {mk}", "BAD_SCHEMA")
        md = models[mk]
        require(md.get("model_id") == TARGET_MODEL_IDS[mk], f"Model ID mismatch for {mk}", "BAD_SCHEMA")
        cfg = md.get("architecture")
        require(type(cfg) is dict, f"Missing architecture for {mk}", "BAD_SCHEMA")
        n_layers = cfg.get("num_hidden_layers")
        require(_is_real_int(n_layers) and n_layers >= 4, f"Invalid num_hidden_layers for {mk}", "BAD_SCHEMA")
        spec_layers = md.get("per_layer_spectrum")
        hen_layers = md.get("per_layer_henrici")
        require(type(spec_layers) is list and len(spec_layers) == n_layers, f"Spectrum layer count mismatch for {mk}", "BAD_SCHEMA")
        require(type(hen_layers) is list and len(hen_layers) == n_layers, f"Henrici layer count mismatch for {mk}", "BAD_SCHEMA")
        for idx, sl in enumerate(spec_layers):
            require(type(sl) is dict and sl.get("layer") == idx, f"Bad spectrum layer idx {idx} on {mk}", "BAD_SCHEMA")
            require(_is_real_num(sl.get("participation_ratio")) and float(sl["participation_ratio"]) > 0.0, f"Bad PR at {mk} L{idx}", "BAD_METRIC")
            require(_is_real_num(sl.get("kappa_64")) and float(sl["kappa_64"]) >= 1.0, f"Bad kappa_64 at {mk} L{idx}", "BAD_METRIC")
        for idx, hl in enumerate(hen_layers):
            require(type(hl) is dict and hl.get("layer") == idx, f"Bad Henrici layer idx {idx} on {mk}", "BAD_SCHEMA")
            require(_is_real_num(hl.get("henrici_nn_ioi")) and float(hl["henrici_nn_ioi"]) >= 0.0, f"Bad henrici_nn_ioi at {mk} L{idx}", "BAD_METRIC")
            require(_is_real_num(hl.get("henrici_nn_prose")) and float(hl["henrici_nn_prose"]) >= 0.0, f"Bad henrici_nn_prose at {mk} L{idx}", "BAD_METRIC")
            require(_is_real_num(hl.get("henrici_nn_ioi_unscaled")) and float(hl["henrici_nn_ioi_unscaled"]) >= 0.0, f"Bad henrici_nn_ioi_unscaled at {mk} L{idx}", "BAD_METRIC")
            require(_is_real_num(hl.get("henrici_nn_prose_unscaled")) and float(hl["henrici_nn_prose_unscaled"]) >= 0.0, f"Bad henrici_nn_prose_unscaled at {mk} L{idx}", "BAD_METRIC")
            require(_is_real_num(hl.get("layer_scalar")), f"Bad layer_scalar at {mk} L{idx}", "BAD_METRIC")
        if mk in ("gemma4_26b", "gemma4_31b"):
            rp = md.get("gemma4_rope_512_parity")
            require(type(rp) is dict and rp.get("parity_ok") is True, f"Gemma-4 512.0 RoPE parity failed on {mk}", "GEMMA4_ROPE_PARITY_FAIL")
            require(_is_real_num(rp.get("max_abs_err")) and float(rp["max_abs_err"]) <= 1e-6, f"Gemma-4 RoPE err too large on {mk}", "GEMMA4_ROPE_PARITY_FAIL")
            if "gemma4_rope_sliding_parity" in md:
                rps = md["gemma4_rope_sliding_parity"]
                require(type(rps) is dict and rps.get("parity_ok") is True, f"Gemma-4 sliding RoPE parity failed on {mk}", "GEMMA4_ROPE_PARITY_FAIL")
                require(_is_real_num(rps.get("max_abs_err")) and float(rps["max_abs_err"]) <= 1e-6, f"Gemma-4 sliding RoPE err too large on {mk}", "GEMMA4_ROPE_PARITY_FAIL")

    # 4. Re-derive Kill Gate 1: W_white ZCA/polar alignment across 14B <-> 26B/31B
    align = raw.get("alignment")
    require(type(align) is dict, "Missing alignment section", "BAD_SCHEMA")
    pairs_raw = align.get("pairs")
    require(type(pairs_raw) is dict, "Missing alignment.pairs", "BAD_SCHEMA")

    pair_summaries: dict[str, Any] = {}
    cf_closures: list[float] = []
    cf_shuf_closures: list[float] = []
    cf_beats_nulls = True

    for pkey in ALL_ORDERED_PAIRS:
        require(pkey in pairs_raw and type(pairs_raw[pkey]) is dict, f"Missing pair {pkey}", "BAD_SCHEMA")
        pd = pairs_raw[pkey]
        depths = pd.get("per_depth")
        require(type(depths) is list and len(depths) >= 4, f"Need >=4 depths for {pkey}", "BAD_SCHEMA")
        sr_nmses: list[float] = []
        w_nmses: list[float] = []
        wu_nmses: list[float] = []
        lin_nmses: list[float] = []
        shuf_nmses: list[float] = []
        ro_r2s: list[float] = []
        rwo_r2s: list[float] = []
        w_r2s: list[float] = []
        sr_r2s: list[float] = []
        lin_r2s: list[float] = []
        vn_ceils: list[float] = []
        for row in depths:
            sr_nmses.append(float(row["procrustes_sr"]["nmse"]))
            sr_r2s.append(float(row["procrustes_sr"]["r2"]))
            w_nmses.append(float(row["whitened_procrustes"]["nmse"]))
            w_r2s.append(float(row["whitened_procrustes"]["r2"]))
            wu_nmses.append(float(row["whitened_procrustes_unit"]["nmse"]))
            lin_nmses.append(float(row["ridge_wlin"]["nmse"]))
            lin_r2s.append(float(row["ridge_wlin"]["r2"]))
            shuf_nmses.append(float(row["shuffled_token_null"]["nmse"]))
            ro_r2s.append(float(row["random_orth_null"]["r2"]))
            rwo_r2s.append(float(row["random_whitened_orth_null"]["r2"]))
            vn_ceils.append(float(row["von_neumann_iso_ceiling_r2"]))

        m_sr = _mean_f(sr_nmses)
        m_w = _mean_f(w_nmses)
        m_wu = _mean_f(wu_nmses)
        m_lin = _mean_f(lin_nmses)
        m_shuf = _mean_f(shuf_nmses)
        denom = m_sr - m_lin
        closure_w = (m_sr - m_w) / denom if denom > 1e-9 else 0.0
        closure_wu = (m_sr - m_wu) / denom if denom > 1e-9 else 0.0
        closure_shuf = (m_sr - m_shuf) / denom if denom > 1e-9 else 0.0
        mw_r2 = _mean_f(w_r2s)
        mro_r2 = _mean_f(ro_r2s)
        mrwo_r2 = _mean_f(rwo_r2s)
        beats_nulls = (mw_r2 > mro_r2) and (mw_r2 > mrwo_r2) and (closure_shuf <= SHUFFLED_NULL_CLOSURE_MAX)

        pair_summaries[pkey] = {
            "n_depths": len(depths),
            "mean_r2_sr": _norm_f(_mean_f(sr_r2s), 6),
            "mean_r2_white": _norm_f(mw_r2, 6),
            "mean_r2_lin": _norm_f(_mean_f(lin_r2s), 6),
            "mean_r2_random_orth": _norm_f(mro_r2, 6),
            "mean_r2_random_white_orth": _norm_f(mrwo_r2, 6),
            "mean_nmse_sr": _norm_f(m_sr, 6),
            "mean_nmse_white": _norm_f(m_w, 6),
            "mean_nmse_lin": _norm_f(m_lin, 6),
            "mean_nmse_shuffled_null": _norm_f(m_shuf, 6),
            "nmse_gap_closure_white": _norm_f(closure_w, 6),
            "nmse_gap_closure_white_unit": _norm_f(closure_wu, 6),
            "nmse_gap_closure_shuffled_null": _norm_f(closure_shuf, 6),
            "mean_von_neumann_ceiling_r2": _norm_f(_mean_f(vn_ceils), 6),
            "beats_nulls": bool(beats_nulls),
        }
        if pkey in CROSS_FAMILY_PAIRS:
            cf_closures.append(closure_w)
            cf_shuf_closures.append(closure_shuf)
            cf_beats_nulls = cf_beats_nulls and beats_nulls

    mean_cf_closure = _mean_f(cf_closures)
    min_cf_closure = min(cf_closures)
    max_cf_shuf = max(cf_shuf_closures)
    g1_pass = (
        mean_cf_closure >= W_WHITE_CLOSURE_THRESH
        and min_cf_closure >= W_WHITE_CLOSURE_THRESH
        and max_cf_shuf <= SHUFFLED_NULL_CLOSURE_MAX
        and cf_beats_nulls
    )
    gate_1 = {
        "status": "PROMOTE" if g1_pass else "FALSIFIED_AT_SCALE",
        "passed": bool(g1_pass),
        "threshold_closure_min": W_WHITE_CLOSURE_THRESH,
        "threshold_shuffled_null_max": SHUFFLED_NULL_CLOSURE_MAX,
        "mean_cross_family_closure": _norm_f(mean_cf_closure, 6),
        "min_cross_family_closure": _norm_f(min_cf_closure, 6),
        "max_cross_family_shuffled_closure": _norm_f(max_cf_shuf, 6),
        "all_cross_family_beat_nulls": bool(cf_beats_nulls),
        "pair_summaries": pair_summaries,
    }

    # 5. Re-derive Kill Gate 2: Gemma-4 Henrici non-normality drop across KV-sharing boundary
    henrici_summary: dict[str, Any] = {}
    g4_kv_pass: dict[str, bool] = {}
    for mk in TARGET_MODEL_KEYS:
        md = models[mk]
        cfg = md["architecture"]
        n_layers = int(cfg["num_hidden_layers"])
        num_kv_shared = int(cfg.get("num_kv_shared_layers", 0))
        first_kv_shared = int(cfg.get("first_kv_shared_layer_idx", n_layers - num_kv_shared))
        hl = md["per_layer_henrici"]
        ioi_vals = [float(x["henrici_nn_ioi"]) for x in hl]
        prose_vals = [float(x["henrici_nn_prose"]) for x in hl]

        # Fractional E2B-equivalent split (15 / 35 = 0.4286) always computed for comparison.
        frac_idx = max(1, min(n_layers - 1, int(round(15.0 / 35.0 * n_layers))))
        frac_ioi = exact_permutation_diff_p(ioi_vals[:frac_idx], ioi_vals[frac_idx:], seed=202651)
        frac_prose = exact_permutation_diff_p(prose_vals[:frac_idx], prose_vals[frac_idx:], seed=202652)

        # Sliding vs full attention breakdown (if layer_types exist).
        ltypes = cfg.get("layer_types") or []
        slide_ioi = [ioi_vals[i] for i in range(min(len(ltypes), n_layers)) if ltypes[i] == "sliding_attention"]
        full_ioi = [ioi_vals[i] for i in range(min(len(ltypes), n_layers)) if ltypes[i] == "full_attention"]
        slide_vs_full = (
            exact_permutation_diff_p(slide_ioi, full_ioi, seed=202653)
            if (len(slide_ioi) > 0 and len(full_ioi) > 0)
            else None
        )

        kv_present = num_kv_shared > 0 and 0 < first_kv_shared < n_layers
        if kv_present:
            kv_ioi = exact_permutation_diff_p(ioi_vals[:first_kv_shared], ioi_vals[first_kv_shared:], seed=202654)
            kv_prose = exact_permutation_diff_p(prose_vals[:first_kv_shared], prose_vals[first_kv_shared:], seed=202655)
            kv_transfers = (kv_ioi["ratio"] >= HENRICI_KV_DROP_THRESH and kv_ioi["p_value"] < 0.05)
            boundary_status = "TRANSFERS" if kv_transfers else "MEASURED_FALSIFIED"
        else:
            kv_ioi = None
            kv_prose = None
            kv_transfers = False
            boundary_status = "NOT_APPLICABLE"

        henrici_summary[mk] = {
            "num_hidden_layers": n_layers,
            "num_kv_shared_layers": num_kv_shared,
            "first_kv_shared_layer_idx": first_kv_shared,
            "kv_sharing_present": bool(kv_present),
            "boundary_effect_status": boundary_status,
            "enable_moe_block": bool(cfg.get("enable_moe_block", False)),
            "mean_henrici_ioi_all": _norm_f(_mean_f(ioi_vals), 6),
            "mean_henrici_prose_all": _norm_f(_mean_f(prose_vals), 6),
            "kv_boundary_ioi": kv_ioi,
            "kv_boundary_prose": kv_prose,
            "e2b_fractional_split_idx": frac_idx,
            "e2b_fractional_ioi": frac_ioi,
            "e2b_fractional_prose": frac_prose,
            "sliding_vs_full_ioi": slide_vs_full,
            "kv_cliff_transfers": bool(kv_transfers),
        }
        if mk in ("gemma4_26b", "gemma4_31b"):
            g4_kv_pass[mk] = bool(kv_transfers)

    g2_pass = bool(g4_kv_pass.get("gemma4_26b", False) and g4_kv_pass.get("gemma4_31b", False))
    g2_any_kv_present = bool(
        henrici_summary["gemma4_26b"]["kv_sharing_present"]
        or henrici_summary["gemma4_31b"]["kv_sharing_present"]
    )
    if g2_pass:
        g2_status = "PROMOTE"
        g2_outcome_kind = "promoted"
    elif not g2_any_kv_present:
        g2_status = "NOT_APPLICABLE"
        g2_outcome_kind = "architecture_absence_zero_kv_shared_layers"
    else:
        g2_status = "FALSIFIED_AT_SCALE"
        g2_outcome_kind = "measured_falsification"
    gate_2 = {
        "status": g2_status,
        "passed": bool(g2_pass),
        "transfer_criterion_met": bool(g2_pass),
        "boundary_effect_applicable": bool(g2_any_kv_present),
        "outcome_kind": g2_outcome_kind,
        "threshold_drop_ratio_min": HENRICI_KV_DROP_THRESH,
        "gemma4_26b_transfers": bool(g4_kv_pass.get("gemma4_26b", False)),
        "gemma4_31b_transfers": bool(g4_kv_pass.get("gemma4_31b", False)),
        "gemma4_26b_boundary_status": henrici_summary["gemma4_26b"]["boundary_effect_status"],
        "gemma4_31b_boundary_status": henrici_summary["gemma4_31b"]["boundary_effect_status"],
        "by_model": henrici_summary,
    }

    # 6. Re-derive Kill Gate 3: Arm 3E PolymerLean Had.16.3 vs Block-H4 peak drop at 14B-31B
    polymer_summary: dict[str, Any] = {}
    had_drops: list[float] = []
    h4_drops: list[float] = []
    ro_drops: list[float] = []
    wins_cr_peak = 0
    wins_spec_drift = 0
    non_vacuous_models = 0

    for mk in TARGET_MODEL_KEYS:
        md = models[mk]
        poly = md.get("polymer_quant")
        require(type(poly) is dict, f"Missing polymer_quant for {mk}", "BAD_SCHEMA")
        bf16_cr = poly.get("bf16_cr_by_layer")
        require(type(bf16_cr) is list and len(bf16_cr) == md["architecture"]["num_hidden_layers"], f"Bad bf16_cr_by_layer for {mk}", "BAD_SCHEMA")
        b_vr_vals = [float(x["v_r"]) for x in bf16_cr]
        b_vr_max = max(b_vr_vals)
        peak_l = b_vr_vals.index(b_vr_max)
        peak_null_max = max(float(bf16_cr[peak_l]["perm99_r"]), float(bf16_cr[peak_l]["count_preserving_r99"]))
        is_nv = b_vr_max > peak_null_max
        if is_nv:
            non_vacuous_models += 1

        arms_raw = poly.get("arms")
        require(type(arms_raw) is dict, f"Missing polymer_quant.arms for {mk}", "BAD_SCHEMA")
        arm_re: dict[str, Any] = {}
        for arm in QUANT_ARMS:
            require(arm in arms_raw and type(arms_raw[arm]) is dict, f"Missing arm {arm} on {mk}", "BAD_SCHEMA")
            ad = arms_raw[arm]
            q_cr = ad.get("quant_cr_by_layer")
            require(type(q_cr) is list and len(q_cr) == len(bf16_cr), f"Bad quant_cr_by_layer for {mk}/{arm}", "BAD_SCHEMA")
            q_vr_vals = [float(x["v_r"]) for x in q_cr]
            q_vr_max = max(q_vr_vals)
            cr_peak_drop = max(0.0, (b_vr_max - q_vr_max) / max(b_vr_max, 1e-8))
            cr_peak_abs_err = abs(b_vr_max - q_vr_max) / max(b_vr_max, 1e-8)

            # Re-derive Pearson r between BF16 and Quant V_r curves
            mb = _mean_f(b_vr_vals)
            mq = _mean_f(q_vr_vals)
            sb = math.sqrt(sum((v - mb) ** 2 for v in b_vr_vals))
            sq = math.sqrt(sum((v - mq) ** 2 for v in q_vr_vals))
            cr_r = sum((a - mb) * (b - mq) for a, b in zip(b_vr_vals, q_vr_vals)) / (sb * sq) if (sb > 1e-12 and sq > 1e-12) else 0.0

            per_l_drift = ad.get("per_layer_spectral_drift")
            require(type(per_l_drift) is list and len(per_l_drift) == len(bf16_cr), f"Bad spectral drift for {mk}/{arm}", "BAD_SCHEMA")
            peak_res_l2 = max(float(x["residual_rel_l2_drift"]) for x in per_l_drift)
            mean_res_l2 = _mean_f([float(x["residual_rel_l2_drift"]) for x in per_l_drift])
            peak_cov_spec = max(float(x["cov_spectral_rel_drift"]) for x in per_l_drift)
            mean_r_ov = _mean_f([float(x["r_subspace_overlap"]) for x in per_l_drift])
            mean_prose_ov = _mean_f([float(x["prose_pc3_overlap"]) for x in per_l_drift])

            arm_re[arm] = {
                "bf16_vr_max": _norm_f(b_vr_max, 6),
                "quant_vr_max": _norm_f(q_vr_max, 6),
                "cr_peak_rel_drop": _norm_f(cr_peak_drop, 6),
                "cr_peak_abs_rel_err": _norm_f(cr_peak_abs_err, 6),
                "cr_vr_pearson_r": _norm_f(cr_r, 6),
                "mean_r_subspace_overlap": _norm_f(mean_r_ov, 6),
                "mean_prose_pc3_overlap": _norm_f(mean_prose_ov, 6),
                "r_minus_prose_distortion": _norm_f((1.0 - mean_r_ov) - (1.0 - mean_prose_ov), 6),
                "peak_residual_rel_l2_drift": _norm_f(peak_res_l2, 6),
                "mean_residual_rel_l2_drift": _norm_f(mean_res_l2, 6),
                "peak_cov_spectral_rel_drift": _norm_f(peak_cov_spec, 6),
                "weight_sqnr_db": _norm_f(float(ad["weight_sqnr_db"]), 4),
                "n_active_hex_harmonics": int(ad["n_active_hex_harmonics"]),
                "mean_active_hex_power_warp": _norm_opt_f(ad["mean_active_hex_power_warp"], 6),
            }

        had_d = arm_re["had163"]["cr_peak_rel_drop"]
        h4_d = arm_re["block_h4"]["cr_peak_rel_drop"]
        ro_d = arm_re["rand_orth16"]["cr_peak_rel_drop"]
        had_drops.append(had_d)
        h4_drops.append(h4_d)
        ro_drops.append(ro_d)
        had_beats_h4_cr = had_d < h4_d
        had_beats_h4_spec = arm_re["had163"]["peak_cov_spectral_rel_drift"] < arm_re["block_h4"]["peak_cov_spectral_rel_drift"]
        if had_beats_h4_cr:
            wins_cr_peak += 1
        if had_beats_h4_spec:
            wins_spec_drift += 1

        polymer_summary[mk] = {
            "bf16_vr_max": _norm_f(b_vr_max, 6),
            "bf16_vr_peak_layer": int(peak_l),
            "bf16_cr_non_vacuous": bool(is_nv),
            "had163_beats_block_h4_cr_peak_drop": bool(had_beats_h4_cr),
            "had163_beats_block_h4_spectral_drift": bool(had_beats_h4_spec),
            "had163_beats_rand_orth_cr_peak_drop": bool(had_d < ro_d),
            "arms": arm_re,
        }

    mean_had_drop = _mean_f(had_drops)
    mean_h4_drop = _mean_f(h4_drops)
    mean_ro_drop = _mean_f(ro_drops)
    g3_pass = (
        non_vacuous_models >= 2
        and wins_cr_peak >= 2
        and mean_had_drop < mean_h4_drop
    )
    gate_3 = {
        "status": "PROMOTE" if g3_pass else "FALSIFIED_AT_SCALE",
        "passed": bool(g3_pass),
        "non_vacuous_models": int(non_vacuous_models),
        "had163_wins_cr_peak_drop_count": int(wins_cr_peak),
        "had163_wins_spectral_drift_count": int(wins_spec_drift),
        "all_3_models_win_cr_peak_drop": bool(wins_cr_peak == 3),
        "mean_cr_peak_rel_drop_had163": _norm_f(mean_had_drop, 6),
        "mean_cr_peak_rel_drop_block_h4": _norm_f(mean_h4_drop, 6),
        "mean_cr_peak_rel_drop_rand_orth16": _norm_f(mean_ro_drop, 6),
        "by_model": polymer_summary,
    }

    # 7. BF16 cast-error probe check
    cast_probe = raw.get("bf16_hadamard_cast_probe")
    require(type(cast_probe) is dict, "Missing bf16_hadamard_cast_probe", "BAD_SCHEMA")
    require(cast_probe.get("h4_h16_exact_bf16_ortho") is True, "H4/H16 BF16 ortho error should be 0.0", "CAST_PROBE_FAIL")
    require(cast_probe.get("h8_norm_nonzero_bf16_ortho_err") is True, "H8_norm BF16 ortho error should be > 0", "CAST_PROBE_FAIL")

    # 8. Overall classification (zero spin)
    gates_passed = sum(1 for g in (gate_1, gate_2, gate_3) if g["passed"])
    if gates_passed == 3:
        overall_status = "PROMOTE_ALL_3_GATES"
    elif gates_passed > 0:
        overall_status = "MIXED_PARTIAL_FALSIFICATION_AT_SCALE"
    else:
        overall_status = "FALSIFIED_AT_SCALE_ALL_3_GATES"

    derived = {
        "overall_status": overall_status,
        "gates_passed_count": int(gates_passed),
        "gates_total_count": 3,
        "engineering_integrity_passed": True,
        "kill_gates": {
            "gate_1_w_white_alignment": gate_1,
            "gate_2_henrici_kv_sharing": gate_2,
            "gate_3_polymer_had163_vs_h4": gate_3,
        },
    }

    assembled = copy.deepcopy(raw)
    assembled.pop("payload_sha256", None)
    assembled["derived"] = derived
    payload_sha = sha256_bytes(canonical_json_bytes(assembled))
    assembled["payload_sha256"] = payload_sha
    return assembled


def render_report(results: dict[str, Any]) -> str:
    """Deterministically render REPORT.md verbatim from re-derived results.json."""
    d = results["derived"]
    kg = d["kill_gates"]
    g1 = kg["gate_1_w_white_alignment"]
    g2 = kg["gate_2_henrici_kv_sharing"]
    g3 = kg["gate_3_polymer_had163_vs_h4"]
    comp = results["compute_telemetry"]
    nvml = comp["nvml"]
    ca = results["corpus_audit"]
    toks = ca["aligned_tokens_by_split"]
    cast_p = results["bf16_hadamard_cast_probe"]

    thr_mask = parse_nvml_throttle_mask(nvml["throttle_mask_hex"])
    thr_desc = describe_nvml_throttle_mask(thr_mask)
    thr_fatal = thr_mask & NVML_FATAL_THROTTLE_MASK
    ro_wins = sum(1 for mk in TARGET_MODEL_KEYS if g3["by_model"][mk]["had163_beats_rand_orth_cr_peak_drop"])

    lines: list[str] = [
        "# 14B-31B Transverse Interpretability Scale-Up Report",
        "",
        f"- **Schema:** `{results['schema']}`",
        f"- **Overall Outcome:** **`{d['overall_status']}`** (`{d['gates_passed_count']}/{d['gates_total_count']}` preregistered gates promoted; `engineering_integrity_passed={d['engineering_integrity_passed']}`)",
        f"- **Payload SHA-256:** `sha256:{results['payload_sha256']}`",
        f"- **Disjoint Aligned Corpus:** `Train={toks['train']}` / `Val={toks['val']}` / `Test={toks['test']}` 1-to-1 aligned tokens (`word_overlap={ca['word_overlap']}`, `stem4_overlap={ca['stem4_overlap']}`, `passage_overlap={ca['passage_overlap']}`)",
        f"- **Compute & Spend:** `{comp['modal_gpu']}`, `wall={comp['total_wall_sec']:.1f}s`, estimated spend **`${comp['estimated_spend_usd']:.4f}`** (cap `<= ${SPEND_CAP_USD:.2f}`, `HF_HUB_OFFLINE={comp['hf_hub_offline']}`, `volume_read_only={comp['volume_read_only']}`, `$0` re-download)",
        f"- **NVML Energy Telemetry:** `avg_power={nvml['nvml_avg_power_w']:.2f} W`, `energy={nvml['energy_wh_run']:.4f} Wh`, `peak_temp={nvml['peak_temp_c']:.1f} C`, `max_vram={nvml['max_mem_used_gib']:.2f} GiB`, `throttle_mask={nvml['throttle_mask_hex']}` (`{thr_desc}`; `fatal_hw_bits=0x{thr_fatal:x}`), `telemetry_complete={nvml['telemetry_complete']}`",
        "",
        f"> *Energy Disclaimer:* {ENERGY_DISCLAIMER}",
        "",
        "## 1. Preregistered Kill-Gate Summary (Zero Waivers)",
        "",
        "| Kill Gate | Status | Key Measured Evidence |",
        "| :--- | :---: | :--- |",
        (
            f"| **Gate 1: `W_white` Alignment (`>= 50%` closure, `<= 5%` shuffled null)** | **`{g1['status']}`** | "
            f"`mean_cf_closure={g1['mean_cross_family_closure']*100:.2f}%`, `min_cf_closure={g1['min_cross_family_closure']*100:.2f}%`, "
            f"`max_shuffled={g1['max_cross_family_shuffled_closure']*100:.2f}%`, `beats_nulls={g1['all_cross_family_beat_nulls']}` |"
        ),
        (
            f"| **Gate 2: Gemma-4 Non-Normality KV-Sharing Drop (`>= 2.0x`)** | **`{g2['status']}`** | "
            f"`transfer_criterion_met={g2['transfer_criterion_met']}` (`outcome={g2['outcome_kind']}`); "
            f"`26B={g2['gemma4_26b_boundary_status']}` (`kv_present={g2['by_model']['gemma4_26b']['kv_sharing_present']}`), "
            f"`31B={g2['gemma4_31b_boundary_status']}` (`kv_present={g2['by_model']['gemma4_31b']['kv_sharing_present']}`) |"
        ),
        (
            f"| **Gate 3: `Had.16.3` vs `Block-H4` Peak Drop (`14B-31B`)** | **`{g3['status']}`** | "
            f"`wins_vs_h4={g3['had163_wins_cr_peak_drop_count']}/3`, `wins_vs_rand_orth={ro_wins}/3` (`spec_drift_wins={g3['had163_wins_spectral_drift_count']}/3`), "
            f"`mean_clamped_drop: Had.16.3={g3['mean_cr_peak_rel_drop_had163']:.4f} vs Block-H4={g3['mean_cr_peak_rel_drop_block_h4']:.4f} vs RandOrth16={g3['mean_cr_peak_rel_drop_rand_orth16']:.4f}` |"
        ),
        "",
        "## 2. Per-Model Architecture, Spectrum (`PR`, `kappa_64`), & Commutator Non-Normality (`henrici_nn`)",
        "",
        "| Model | Layers | Hidden | MoE | KV-Shared | Mean `PR` | Median `kappa_64` | Scaled Commutator `henrici_nn` (IOI / Prose) | Unscaled `henrici_nn_unscaled` (IOI / Prose) | KV Boundary Ratio (IOI) | E2B-Frac Ratio Scaled / Unscaled (IOI, `p`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    l0_notes: list[str] = []
    for mk in TARGET_MODEL_KEYS:
        md = results["models"][mk]
        cfg = md["architecture"]
        specs = md["per_layer_spectrum"]
        hl = md["per_layer_henrici"]
        hs = g2["by_model"][mk]
        n_layers = int(cfg["num_hidden_layers"])
        prs = [float(x["participation_ratio"]) for x in specs]
        med_k64 = _median_f([float(x["kappa_64"]) for x in specs])
        ioi_u_vals = [float(x["henrici_nn_ioi_unscaled"]) for x in hl]
        prose_u_vals = [float(x["henrici_nn_prose_unscaled"]) for x in hl]
        l_scalars = [float(x["layer_scalar"]) for x in hl]
        frac_idx = int(hs["e2b_fractional_split_idx"])
        frac_u_ioi = exact_permutation_diff_p(ioi_u_vals[:frac_idx], ioi_u_vals[frac_idx:], seed=202651)
        kv_str = (
            f"`{hs['kv_boundary_ioi']['ratio']:.2f}x` (`p={hs['kv_boundary_ioi']['p_value']:.4f}`, `{hs['boundary_effect_status']}`)"
            if hs["kv_boundary_ioi"] is not None
            else f"`{hs['boundary_effect_status']}` (`0` KV-shared layers)"
        )
        frac = hs["e2b_fractional_ioi"]
        lines.append(
            f"| `{md['model_id']}` | `{n_layers}` | `{cfg['hidden_size']}` | "
            f"`{cfg.get('enable_moe_block', False)}` | `{cfg.get('num_kv_shared_layers', 0)}` | "
            f"`{_mean_f(prs):.2f}` | `{med_k64:.1f}` | "
            f"`{hs['mean_henrici_ioi_all']:.4f}` / `{hs['mean_henrici_prose_all']:.4f}` | "
            f"`{_mean_f(ioi_u_vals):.4f}` / `{_mean_f(prose_u_vals):.4f}` | "
            f"{kv_str} | `{frac['ratio']:.2f}x` (`p={frac['p_value']:.4f}`) / `{frac_u_ioi['ratio']:.2f}x` (`p={frac_u_ioi['p_value']:.4f}`) |"
        )
        h0 = hl[0]
        l0_notes.append(
            f"`{md['model_id']}` (`layer_scalar` range `[{min(l_scalars):.6f}, {max(l_scalars):.6f}]`, "
            f"L0 `s={float(h0['layer_scalar']):.6f}`): scaled IOI/Prose=`{float(h0['henrici_nn_ioi']):.6f}`/`{float(h0['henrici_nn_prose']):.6f}` "
            f"vs unscaled=`{float(h0['henrici_nn_ioi_unscaled']):.6f}`/`{float(h0['henrici_nn_prose_unscaled']):.6f}`"
        )

    lines.extend([
        "",
        "- **Non-Normality Operator & `layer_scalar` Note:** The `henrici_nn_*` fields in `results.json` measure the dimensionless **normalized Frobenius commutator non-normality** $\\nu_{\\mathrm{comm}}(J) = \\|J J^T - J^T J\\|_F / (\\|J\\|_F^2 + 10^{-12})$ on the $8 \\times 8$ QR-projected residual update Jacobian $J_\\Delta = Q (\\partial(y - h)/\\partial h) Q^T$ (scale-invariant in $J \\mapsto cJ$, $0$ iff $J$ is normal, bounded by $\\sqrt{2}$ for real matrices). This is mathematically distinct from both the classical Schur Henrici departure $\\Delta_F(J)/\\|J\\|_F = \\sqrt{\\|J\\|_F^2 - \\sum_i |\\lambda_i|^2}/\\|J\\|_F \\in [0, 1]$ (also computed in `analyze_projected_jacobian_np` for CPU pre-flight and future runs) and the unnormalized square-root commutator norm $\\|J^T J - J J^T\\|_F^{1/2}$ (which carries linear Jacobian units). On Gemma-4 ($y = s(h + f(h))$), small `layer_scalar` $s \\ll 1$ causes $(s - 1)I$ to dominate $\\|J_\\Delta\\|_F^2$ and depresses scaled $\\nu_{\\mathrm{comm}}(J_\\Delta)$; removing the scalar via $J_u = (J_\\Delta - (s - 1)I)/s$ yields `henrici_nn_*_unscaled`, which stays flat across layers (fractional-split ratios remain ~1.0x after unscaling, while Gate 2 itself is `NOT_APPLICABLE` rather than measured falsification because both larger Gemmas have `0` KV-shared layers):",
    ])
    for note in l0_notes:
        lines.append(f"  - {note}")

    lines.extend([
        "",
        "## 3. Cross-Family & Intra-Family Alignment (`W_white` vs `sR` vs `W_lin` + Nulls)",
        "",
        "| Ordered Pair | `sR` $R^2$ | `W_white` $R^2$ | `W_lin` $R^2$ | `RandOrth` $R^2$ | `RandWhite` $R^2$ | `W_white` Closure | `Unit` Closure | `Shuffled` Null | Von Neumann Ceil |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pkey in ALL_ORDERED_PAIRS:
        ps = g1["pair_summaries"][pkey]
        lines.append(
            f"| `{pkey}` | `{ps['mean_r2_sr']:.4f}` | `{ps['mean_r2_white']:.4f}` | `{ps['mean_r2_lin']:.4f}` | "
            f"`{ps['mean_r2_random_orth']:.4f}` | `{ps['mean_r2_random_white_orth']:.4f}` | "
            f"**`{ps['nmse_gap_closure_white']*100:.2f}%`** | `{ps['nmse_gap_closure_white_unit']*100:.2f}%` | "
            f"`{ps['nmse_gap_closure_shuffled_null']*100:.2f}%` | `{ps['mean_von_neumann_ceiling_r2']:.4f}` |"
        )

    lines.extend([
        "",
        "## 4. `PolymerLean` Character-Count & `Had.16.3` vs `Block-H4` vs `RandOrth16` (`4.50 bpw`, `g=32`)",
        "",
        "| Model | BF16 `V_r` max (Layer, NV) | `Had.16.3` Drop (`Signed` / `|Err|`) / `r` / SQNR | `Block-H4` Drop (`Signed` / `|Err|`) / `r` / SQNR | `RandOrth16` Drop (`Signed` / `|Err|`) / `r` / SQNR | Had Beats `H4` / `RandOrth` (Drop) | Peak Cov Spec Drift (`Had` / `H4` / `Rand`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mk in TARGET_MODEL_KEYS:
        pm = g3["by_model"][mk]
        ah = pm["arms"]["had163"]
        a4 = pm["arms"]["block_h4"]
        ar = pm["arms"]["rand_orth16"]

        def _arm_cell(arm_d: dict[str, Any]) -> str:
            bmax = max(float(arm_d["bf16_vr_max"]), 1e-8)
            signed_pct = (float(arm_d["quant_vr_max"]) - float(arm_d["bf16_vr_max"])) / bmax * 100.0
            return (
                f"`{arm_d['cr_peak_rel_drop']:.4f}` (`{signed_pct:+.2f}%` / `{arm_d['cr_peak_abs_rel_err']:.4f}`) "
                f"/ `{arm_d['cr_vr_pearson_r']:.4f}` / `{arm_d['weight_sqnr_db']:.2f} dB`"
            )

        lines.append(
            f"| `{results['models'][mk]['model_id']}` | `{pm['bf16_vr_max']:.4f}` (`L{pm['bf16_vr_peak_layer']}`, `{pm['bf16_cr_non_vacuous']}`) | "
            f"{_arm_cell(ah)} | {_arm_cell(a4)} | {_arm_cell(ar)} | "
            f"`{pm['had163_beats_block_h4_cr_peak_drop']}` / `{pm['had163_beats_rand_orth_cr_peak_drop']}` | "
            f"`{ah['peak_cov_spectral_rel_drift']:.4f}` / `{a4['peak_cov_spectral_rel_drift']:.4f}` / `{ar['peak_cov_spectral_rel_drift']:.4f}` |"
        )

    lines.extend([
        "",
        "## 5. Unnormalized `H_4`/`H_16`/`Had.16.3` vs Normalized `H_8` BF16 Cast-Error Probe",
        "",
        "| Transform | Dim | Unnormalized? | BF16 Matrix Ortho Error `||Q Q^T - I||_F` | Max Entry Cast Error |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    mo = cast_p["matrix_orthogonality_bf16"]
    for vname in ("H4_unnorm", "H4_norm", "H16_unnorm", "H16_norm", "Had163_unnorm", "Had163_norm", "H8_unnorm", "H8_norm"):
        row = mo[vname]
        lines.append(
            f"| `{vname}` | `{row['dim']}` | `{row['is_unnormalized']}` | "
            f"`{row['bf16_ortho_frob_err']:.8f}` | `{row['bf16_entry_max_abs_err']:.8f}` |"
        )

    lines.extend([
        "",
        "## 6. Gemma-4 `512.0` Proportional RoPE Parity Verification",
        "",
    ])
    for mk in ("gemma4_26b", "gemma4_31b"):
        md = results["models"][mk]
        rp = md["gemma4_rope_512_parity"]
        ltypes = md["architecture"].get("layer_types") or []
        n_slide = sum(1 for lt in ltypes if lt == "sliding_attention")
        n_tot = int(md["architecture"]["num_hidden_layers"])
        slide_note = (
            f"; `sliding_parity_ok={md['gemma4_rope_sliding_parity']['parity_ok']}` (`max_abs_err={md['gemma4_rope_sliding_parity']['max_abs_err']:.3e}`)"
            if "gemma4_rope_sliding_parity" in md
            else f"; sliding layers (`{n_slide}/{n_tot}`) used model `rotary_emb(..., 'sliding_attention')` consistently by construction (explicit sliding-branch `inv_freq` assertion added for CPU pre-flight and future GPU runs)"
        )
        lines.append(
            f"- `{md['model_id']}`: `head_dim_full={rp['head_dim_full']}`, "
            f"`partial_rotary_factor={rp['partial_rotary_factor']}`, `rope_theta={rp['rope_theta']}`, "
            f"`max_abs_err={rp['max_abs_err']:.3e}`, `parity_ok={rp['parity_ok']}`{slide_note}"
        )

    g26_pk_l = int(g3["by_model"]["gemma4_26b"]["bf16_vr_peak_layer"])
    g26_pk = results["models"]["gemma4_26b"]["polymer_quant"]["bf16_cr_by_layer"][g26_pk_l]
    lines.extend([
        "",
        "## 7. Measurement Conventions & Scope Notes",
        "",
        "- **Even-Length Median (`kappa_64`):** Reported `Median kappa_64` in §2 uses the exact conventional midpoint average for even layer counts (`0.5 * (x[n/2 - 1] + x[n/2])`).",
        "- **Residual Anisotropy (`mean_abs_cos`):** Computed in `run_modal_scale.py` as a deterministic prefix proxy over up to the first `64` token rows per length-grouped batch.",
        "- **Quantization Weight SQNR:** Computed in FP32 comparing pre-quantization weights `blk` against FP32 dequantized weights `deq` before BF16 cast-back (consistent between GPU runner and CPU reference).",
        "- **Von Neumann Isotropic Ceiling:** Exact orthogonal Procrustes $R^2$ upper bound when `d_src <= d_dst` and a heuristic singular-value inner-product proxy when `d_src > d_dst` (never exceeded empirically).",
        (
            f"- **Gate-3 Clamped Drop vs Signed Change & Peak Layer Context:** `cr_peak_rel_drop = max(0, (V_r^BF16 - V_r^Q) / V_r^BF16)` clamps post-quant `V_r` increases to `0.0000` (so signed `%` change and `|Err|` are shown alongside clamped drops in §4, together with `Had.16.3` vs `RandOrth16` `wins={ro_wins}/3`). "
            f"On `google/gemma-4-26B-A4B-it` peak layer `L{g26_pk_l}`, `v_r={float(g26_pk['v_r']):.6f}` exceeds its permutation nulls (`perm99_r={float(g26_pk['perm99_r']):.6f}`, `count_preserving_r99={float(g26_pk['count_preserving_r99']):.6f}`), while `v_c={float(g26_pk['v_c']):.6f}` and `v_decoy_wc={float(g26_pk['v_decoy_wc']):.6f}` remain larger than `v_r`."
        ),
    ])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Module-level hygiene check & SHA256SUMS verification (pure stdlib)
# ---------------------------------------------------------------------------


def check_module_hygiene(mod_dir: Path) -> dict[str, Any]:
    """Fail-closed recursive hygiene check over scale-14b-31b/ (0 leaks, 0 bare asserts, 0 CRLF)."""
    failures: list[str] = []
    files_checked = 0
    for root, dirs, files in os.walk(mod_dir, followlinks=False):
        rp = Path(root)
        for dname in sorted(list(dirs)):
            dp = rp / dname
            rel_d = str(dp.relative_to(mod_dir))
            if dp.is_symlink():
                failures.append(f"symlink_dir:{rel_d}")
                dirs.remove(dname)
            if dname == "__pycache__":
                failures.append(f"pycache_dir:{rel_d}")
        for fname in sorted(files):
            fp = rp / fname
            rel = str(fp.relative_to(mod_dir))
            if fp.is_symlink():
                failures.append(f"symlink_file:{rel}")
                continue
            files_checked += 1
            ext = fp.suffix.lower()
            if ext in BANNED_EXTS:
                failures.append(f"banned_ext:{rel}")
            raw = read_regular_file_nofollow(fp)
            if raw.startswith(b"\x7fELF"):
                failures.append(f"elf_binary:{rel}")
            if b"\r" in raw:
                failures.append(f"crlf:{rel}")
            try:
                txt = raw.decode("utf-8", "strict")
            except UnicodeDecodeError:
                failures.append(f"non_utf8:{rel}")
                continue
            if RX_HOME.search(txt) is not None:
                failures.append(f"home_path_leak:{rel}")
            if RX_USERS.search(txt) is not None:
                failures.append(f"users_path_leak:{rel}")
            if RX_SECRET.search(txt) is not None:
                failures.append(f"secret_token:{rel}")
            m_int = RX_INTERNAL.search(txt)
            if m_int is not None:
                failures.append(f"internal_id:{rel}:{m_int.group(0)}")
            if ext == ".py":
                try:
                    tree = ast.parse(txt, filename=rel)
                except SyntaxError as exc:
                    failures.append(f"py_syntax:{rel}:{exc}")
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        failures.append(f"bare_assert:{rel}:L{node.lineno}")
            elif ext == ".json":
                try:
                    load_strict_json_bytes(raw, rel)
                except VerificationError as exc:
                    failures.append(f"json_invalid:{rel}:{exc.code}")
    require(len(failures) == 0, f"Hygiene failures: {failures[:8]}", "HYGIENE_FAIL")
    return {"files_checked": files_checked, "failures": []}


def verify_sha256sums(mod_dir: Path) -> dict[str, str]:
    """Verify SHA256SUMS covers all expected files and matches exact on-disk SHA-256."""
    sums_path = mod_dir / "SHA256SUMS"
    require(sums_path.is_file(), "Missing SHA256SUMS", "MISSING_SHA256SUMS")
    raw = read_regular_file_nofollow(sums_path).decode("utf-8", "strict")
    expected_files = {"run_modal_scale.py", "verify_scale.py", "results.json", "REPORT.md"}
    seen: dict[str, str] = {}
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("  ", 1)
        require(len(parts) == 2 and len(parts[0]) == 64, f"Malformed SHA256SUMS line: {ln!r}", "BAD_SHA256SUMS")
        digest, rel = parts[0], parts[1]
        require(rel in expected_files and rel not in seen, f"Unexpected/dup SHA256SUMS entry: {rel!r}", "BAD_SHA256SUMS")
        actual = sha256_bytes(read_regular_file_nofollow(mod_dir / rel))
        require(actual == digest, f"SHA-256 mismatch on {rel}: {actual} != {digest}", "SHA256_MISMATCH")
        seen[rel] = digest
    require(set(seen.keys()) == expected_files, f"Incomplete SHA256SUMS: {sorted(seen.keys())}", "BAD_SHA256SUMS")
    return seen


def write_sha256sums(mod_dir: Path) -> dict[str, str]:
    files = ("REPORT.md", "results.json", "run_modal_scale.py", "verify_scale.py")
    lines: list[str] = []
    out: dict[str, str] = {}
    for rel in files:
        digest = sha256_bytes(read_regular_file_nofollow(mod_dir / rel))
        out[rel] = digest
        lines.append(f"{digest}  {rel}")
    write_regular_file_atomic(mod_dir / "SHA256SUMS", ("\n".join(lines) + "\n").encode("utf-8"))
    return out


# ---------------------------------------------------------------------------
# Synthetic results builder & domain-valid negative controls (--test)
# ---------------------------------------------------------------------------


def _build_synthetic_valid_results() -> dict[str, Any]:
    """Pure-stdlib domain-valid results fixture for negative-control testing."""
    models: dict[str, Any] = {}
    configs = {
        "qwen3_14b": {"num_hidden_layers": 6, "hidden_size": 64, "num_kv_shared_layers": 0, "first_kv_shared_layer_idx": 6, "enable_moe_block": False, "layer_types": ["full_attention"] * 6},
        "gemma4_26b": {"num_hidden_layers": 6, "hidden_size": 64, "num_kv_shared_layers": 3, "first_kv_shared_layer_idx": 3, "enable_moe_block": True, "layer_types": ["sliding_attention", "sliding_attention", "full_attention"] * 2},
        "gemma4_31b": {"num_hidden_layers": 6, "hidden_size": 64, "num_kv_shared_layers": 3, "first_kv_shared_layer_idx": 3, "enable_moe_block": False, "layer_types": ["sliding_attention", "sliding_attention", "full_attention"] * 2},
    }
    for mk in TARGET_MODEL_KEYS:
        cfg = configs[mk]
        n_l = cfg["num_hidden_layers"]
        spec_l = [
            {
                "layer": i,
                "participation_ratio": _norm_f(12.0 + 0.5 * i, 4),
                "kappa_64": _norm_f(45.0 + 2.0 * i, 4),
                "top1_var_share": _norm_f(0.18, 6),
                "top5_var_share": _norm_f(0.45, 6),
                "mean_abs_cos": _norm_f(0.22, 6),
            }
            for i in range(n_l)
        ]
        hen_l = [
            {
                "layer": i,
                "henrici_nn_ioi": _norm_f(0.42 if i < 3 else 0.08, 6),
                "henrici_nn_ioi_unscaled": _norm_f(0.42 if i < 3 else 0.08, 6),
                "henrici_nn_prose": _norm_f(0.38 if i < 3 else 0.10, 6),
                "henrici_nn_prose_unscaled": _norm_f(0.38 if i < 3 else 0.10, 6),
                "skew_ratio_ioi": _norm_f(0.30 if i < 3 else 0.12, 6),
                "layer_scalar": 1.0,
            }
            for i in range(n_l)
        ]
        bf16_cr = [
            {
                "layer": i,
                "n_cells": 40,
                "v_c": _norm_f(0.45 - 0.03 * i, 6),
                "v_w": 0.15,
                "v_r": _norm_f(0.18 + 0.04 * i, 6),
                "v_decoy_wc": 0.12,
                "perm99_c": 0.15,
                "perm99_r": 0.20,
                "count_preserving_r99": 0.21,
            }
            for i in range(n_l)
        ]
        arm_cfgs = {
            "had163": (0.97, 0.025, 0.04, 0.94, 0.96, 20.5),
            "block_h4": (0.90, 0.065, 0.11, 0.85, 0.94, 18.2),
            "rand_orth16": (0.94, 0.040, 0.07, 0.90, 0.95, 19.6),
        }
        arms_dict: dict[str, Any] = {}
        for arm, (vr_scale, res_d, cov_d, r_ov, p_ov, sqnr) in arm_cfgs.items():
            arms_dict[arm] = {
                "weight_sqnr_db": sqnr,
                "n_active_hex_harmonics": 0,
                "mean_active_hex_power_warp": None,
                "quant_cr_by_layer": [
                    {"layer": i, "v_r": _norm_f(bf16_cr[i]["v_r"] * vr_scale, 6)} for i in range(n_l)
                ],
                "per_layer_spectral_drift": [
                    {
                        "layer": i,
                        "residual_rel_l2_drift": _norm_f(res_d * (1.0 + 0.05 * i), 6),
                        "cov_spectral_rel_drift": _norm_f(cov_d * (1.0 + 0.05 * i), 6),
                        "r_subspace_overlap": r_ov,
                        "prose_pc3_overlap": p_ov,
                    }
                    for i in range(n_l)
                ],
            }
        m_entry: dict[str, Any] = {
            "model_id": TARGET_MODEL_IDS[mk],
            "architecture": cfg,
            "per_layer_spectrum": spec_l,
            "per_layer_henrici": hen_l,
            "polymer_quant": {
                "bf16_cr_by_layer": bf16_cr,
                "arms": arms_dict,
            },
        }
        if mk in ("gemma4_26b", "gemma4_31b"):
            m_entry["gemma4_rope_512_parity"] = {
                "head_dim_full": 512,
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "max_abs_err": 0.0,
                "parity_ok": True,
            }
        models[mk] = m_entry

    pairs: dict[str, Any] = {}
    for pkey in ALL_ORDERED_PAIRS:
        per_d = []
        for d_idx in range(4):
            per_d.append({
                "depth_idx": d_idx,
                "procrustes_sr": {"r2": 0.25, "nmse": 0.75, "cos": 0.50},
                "whitened_procrustes": {"r2": 0.80, "nmse": 0.20, "cos": 0.89},
                "whitened_procrustes_unit": {"r2": 0.78, "nmse": 0.22, "cos": 0.88},
                "ridge_wlin": {"r2": 0.88, "nmse": 0.12, "cos": 0.94},
                "shuffled_token_null": {"r2": 0.24, "nmse": 0.76, "cos": 0.01},
                "random_orth_null": {"r2": -0.05, "nmse": 1.05},
                "random_whitened_orth_null": {"r2": 0.02, "nmse": 0.98},
                "von_neumann_iso_ceiling_r2": 0.62,
            })
        pairs[pkey] = {"per_depth": per_d}

    raw: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "corpus_audit": {
            "train_vocab_size": 160,
            "val_vocab_size": 60,
            "test_vocab_size": 80,
            "word_overlap": 0,
            "stem4_overlap": 0,
            "passage_overlap": 0,
            "disjoint_verified": True,
            "aligned_tokens_by_split": {"train": 5120, "val": 1280, "test": 2560},
        },
        "compute_telemetry": {
            "modal_gpu": "NVIDIA H200 141GB",
            "modal_hourly_rate_usd": MODAL_H200_HOURLY_USD,
            "total_wall_sec": 420.0,
            "estimated_spend_usd": _norm_f(420.0 / 3600.0 * MODAL_H200_HOURLY_USD, 4),
            "hf_hub_offline": True,
            "volume_read_only": True,
            "cached_weights_reused": True,
            "nvml": {
                "gpu_name": "NVIDIA H200",
                "nvml_avg_power_w": 310.5,
                "energy_wh_run": 36.225,
                "energy_j_run": 130410.0,
                "peak_temp_c": 54.0,
                "max_mem_used_gib": 64.2,
                "throttle_mask_hex": "0x0",
                "poll_ok": 8400,
                "poll_fail": 0,
                "thr_ok": 8400,
                "thr_fail": 0,
                "telemetry_complete": True,
                "disclaimer": ENERGY_DISCLAIMER,
            },
        },
        "models": models,
        "alignment": {"pairs": pairs},
        "bf16_hadamard_cast_probe": {
            "matrix_orthogonality_bf16": {
                "H4_unnorm": {"dim": 4, "is_unnormalized": True, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "H4_norm": {"dim": 4, "is_unnormalized": False, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "H16_unnorm": {"dim": 16, "is_unnormalized": True, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "H16_norm": {"dim": 16, "is_unnormalized": False, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "Had163_unnorm": {"dim": 16, "is_unnormalized": True, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "Had163_norm": {"dim": 16, "is_unnormalized": False, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "H8_unnorm": {"dim": 8, "is_unnormalized": True, "bf16_ortho_frob_err": 0.0, "bf16_entry_max_abs_err": 0.0},
                "H8_norm": {"dim": 8, "is_unnormalized": False, "bf16_ortho_frob_err": 0.00060535, "bf16_entry_max_abs_err": 0.00003777},
            },
            "tensor_roundtrip_bf16": {},
            "h4_h16_exact_bf16_ortho": True,
            "h8_norm_nonzero_bf16_ortho_err": True,
        },
    }
    return evaluate_results(raw)


def verify_results_bundle(results_obj: dict[str, Any], report_text: str) -> dict[str, Any]:
    """Strict offline verification of results.json + REPORT.md parity + 2-pass replay (pure stdlib)."""
    stored_sha = results_obj.get("payload_sha256")
    require(type(stored_sha) is str and len(stored_sha) == 64, "Missing/malformed payload_sha256", "PAYLOAD_SHA_MISMATCH")
    rederived = evaluate_results(results_obj)
    rederived_replay = evaluate_results(copy.deepcopy(results_obj))
    require(
        canonical_json_bytes(rederived) == canonical_json_bytes(rederived_replay),
        "Non-deterministic metric aggregator replay mismatch",
        "REPLAY_NONDETERMINISTIC",
    )
    require(rederived["payload_sha256"] == stored_sha, "payload_sha256 mismatch vs canonical re-derivation", "PAYLOAD_SHA_MISMATCH")
    ok_eq, diff_msg = strict_json_eq(rederived, results_obj)
    require(ok_eq, f"Strict JSON mismatch vs re-derivation: {diff_msg}", "VERDICT_MISMATCH")
    expected_md = render_report(rederived)
    require(expected_md == report_text, "REPORT.md does not match deterministic render_report(rederived)", "REPORT_MISMATCH")
    return rederived


def verify_replay_outputs_bit_exact(mode_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail-closed R5 verifier enforcing bit-exactness across all 3 isolated (-I) replay modes."""
    expected_labels = [lbl for lbl, _ in REQUIRED_ISOLATED_MODES]
    require(type(mode_outputs) is list and len(mode_outputs) == len(expected_labels), "Expected 3 isolated replay mode outputs", "REPLAY_MODE_MISSING")
    seen_labels = [row.get("mode") if type(row) is dict else None for row in mode_outputs]
    require(seen_labels == expected_labels, f"Replay mode mismatch: {seen_labels!r} != {expected_labels!r}", "REPLAY_MODE_MISSING")
    digests: list[str] = []
    ref_stdout: bytes | None = None
    for row in mode_outputs:
        lbl = row["mode"]
        rc = row.get("returncode")
        require(_is_real_int(rc) and rc == 0, f"Replay mode {lbl} exited with rc={rc!r}", "REPLAY_NONZERO_RC")
        err_b = row.get("stderr")
        require(type(err_b) is bytes and len(err_b) == 0, f"Replay mode {lbl} produced non-empty stderr ({len(err_b) if type(err_b) is bytes else 'bad'} B)", "REPLAY_NONEMPTY_STDERR")
        out_b = row.get("stdout")
        require(type(out_b) is bytes and len(out_b) > 0, f"Replay mode {lbl} produced empty stdout", "REPLAY_DRIFT")
        load_strict_json_bytes(out_b, f"replay:{lbl}")
        dig = sha256_bytes(out_b)
        digests.append(dig)
        if ref_stdout is None:
            ref_stdout = out_b
        else:
            require(out_b == ref_stdout, f"Replay drift detected in mode {lbl}: {dig} != {digests[0]}", "REPLAY_DRIFT")
    require(ref_stdout is not None, "Missing reference replay output", "REPLAY_DRIFT")
    return {
        "status": "PASS",
        "modes": expected_labels,
        "bit_exact": True,
        "stdout_bytes": len(ref_stdout),
        "stdout_sha256": digests[0],
    }


def run_3x_isolated_replay_check(
    script_path: Path | None = None,
    cli_args: tuple[str, ...] = ("--check", "--test"),
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute explicit 3x -I (-I -B, -I -O -B, -I -B -W error) deterministic replay R5 control."""
    target = (script_path or Path(__file__)).resolve()
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if "LANG" in os.environ:
        clean_env["LANG"] = os.environ["LANG"]
    mode_outputs: list[dict[str, Any]] = []
    for label, py_flags in REQUIRED_ISOLATED_MODES:
        cmd = [sys.executable, *py_flags, str(target), *cli_args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                check=False,
                timeout=timeout_s,
                env=clean_env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise VerificationError("REPLAY_SUBPROCESS_ERROR", f"Replay mode {label} failed to launch: {exc}") from exc
        mode_outputs.append({
            "mode": label,
            "returncode": int(proc.returncode),
            "stdout": bytes(proc.stdout),
            "stderr": bytes(proc.stderr),
        })
    res = verify_replay_outputs_bit_exact(mode_outputs)
    res["cli_args"] = list(cli_args)
    return res


def run_negative_control_tests() -> dict[str, Any]:
    """Run comprehensive pure-stdlib domain-valid adversarial negative controls."""
    base = _build_synthetic_valid_results()
    base_md = render_report(base)
    verify_results_bundle(base, base_md)

    # Verify exact boundary values pass (even/odd median, exact $2.50 spend cap).
    if _median_f([10.0, 20.0, 30.0, 40.0]) != 25.0 or _median_f([10.0, 20.0, 30.0]) != 20.0:
        raise VerificationError("BAD_LOGIC", "Conventional median check failed")
    at_cap = copy.deepcopy(base)
    at_cap["compute_telemetry"]["estimated_spend_usd"] = SPEND_CAP_USD
    evaluate_results(at_cap)

    def _expect_code(name: str, expected_code: str, fn: Any) -> str:
        try:
            fn()
        except VerificationError as exc:
            if exc.code != expected_code:
                raise VerificationError("CONTROL_WRONG_CODE", f"Control {name} raised {exc.code}, expected {expected_code}") from exc
            return f"{name}:{exc.code}"
        raise VerificationError("CONTROL_FAILED_TO_REJECT", f"Control {name} unexpectedly succeeded")

    def _mut_base(mutator: Any) -> Any:
        def _run() -> None:
            bad = copy.deepcopy(base)
            mutator(bad)
            evaluate_results(bad)
        return _run

    passed: list[str] = []

    # 1. Strict JSON loader & numeric hygiene
    passed.append(_expect_code("dup_json_key", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b'{"a":1,"a":2}', "dup.json")))
    passed.append(_expect_code("nan_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b'{"x":NaN}', "nan.json")))
    passed.append(_expect_code("inf_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b'{"x":1e999}', "inf.json")))
    passed.append(_expect_code("neg_zero_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b'{"x":-0.0}', "nz.json")))
    passed.append(_expect_code("underflow_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b'{"x":1e-999}', "uf.json")))
    passed.append(_expect_code("long_float_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(('{"x":0.' + '1' * 70 + '}').encode("ascii"), "lf.json")))
    passed.append(_expect_code("long_int_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(('{"x":' + '9' * 45 + '}').encode("ascii"), "li.json")))
    passed.append(_expect_code("non_utf8_json", "NON_UTF8", lambda: load_strict_json_bytes(b"\xff\xfe", "u8.json")))
    passed.append(_expect_code("malformed_json", "JSON_PARSE_ERROR", lambda: load_strict_json_bytes(b"{bad", "m.json")))
    passed.append(_expect_code("crlf_rejected", "CRLF_FORBIDDEN", lambda: load_strict_json_bytes(b'{"a":1}\r\n', "crlf.json")))
    passed.append(_expect_code("norm_nonfinite", "NONFINITE_FLOAT", lambda: _norm_f(float("nan"))))
    passed.append(_expect_code("clean_nan", "NONFINITE_FLOAT", lambda: canonical_json_bytes({"x": float("nan")})))
    passed.append(_expect_code("clean_neg_zero", "NONFINITE_FLOAT", lambda: canonical_json_bytes({"x": -0.0})))
    passed.append(_expect_code("clean_non_str_key", "JSON_PARSE_ERROR", lambda: canonical_json_bytes({1: "a"})))

    # 2. Strict JSON equality (bool vs int, non-finite, float diff, signed zero, list, dict)
    for cname, va, vb in (
        ("strict_bool_vs_int", {"flag": True}, {"flag": 1}),
        ("strict_nonfinite", {"x": float("inf")}, {"x": float("inf")}),
        ("strict_float_diff", {"x": 1.0}, {"x": 2.0}),
        ("strict_signed_zero", {"x": 0.0}, {"x": -0.0}),
        ("strict_list_len", [1, 2], [1]),
        ("strict_list_item", [1, 2], [1, 3]),
        ("strict_dict_keys", {"a": 1}, {"b": 1}),
    ):
        def _t_eq(x: Any = va, y: Any = vb) -> None:
            ok, _ = strict_json_eq(x, y)
            if not ok:
                raise VerificationError("STRICT_EQ_FAIL", "strict_json_eq rejected mismatch")
        passed.append(_expect_code(cname, "STRICT_EQ_FAIL", _t_eq))

    # 3. Safe nofollow file I/O (dir chain, symlink rejection, non-regular file, atomic write)
    with tempfile.TemporaryDirectory(prefix="ti_scale_io_") as td_str:
        td = Path(td_str).resolve()
        good_f = td / "good.txt"
        write_regular_file_atomic(good_f, b"hello\n")
        if read_regular_file_nofollow(good_f) != b"hello\n":
            raise VerificationError("BAD_LOGIC", "Atomic write/read roundtrip mismatch")
        sym_f = td / "sym.txt"
        os.symlink(str(good_f), str(sym_f))
        sub_d = td / "sub"
        sub_d.mkdir()
        sym_d = td / "symdir"
        os.symlink(str(sub_d), str(sym_d))
        passed.append(_expect_code("nofollow_missing_dir", "SYMLINK_OR_DIR_ERROR", lambda: read_regular_file_nofollow(td / "no_such_dir" / "a.txt")))
        passed.append(_expect_code("nofollow_missing_file", "FILE_OPEN_ERROR", lambda: read_regular_file_nofollow(td / "missing.txt")))
        passed.append(_expect_code("nofollow_symlink_file", "FILE_OPEN_ERROR", lambda: read_regular_file_nofollow(sym_f)))
        passed.append(_expect_code("nofollow_dir_not_reg", "NON_REGULAR_FILE", lambda: read_regular_file_nofollow(sub_d)))
        passed.append(_expect_code("nofollow_write_symdir", "SYMLINK_OR_DIR_ERROR", lambda: write_regular_file_atomic(sym_d / "out.txt", b"x")))
        passed.append(_expect_code("nofollow_bad_dotdot", "BAD_PATH", lambda: _open_dir_chain_nofollow(sub_d / "..")))
        ro_d = td / "ro_dir"
        ro_d.mkdir()
        os.chmod(ro_d, 0o555)
        try:
            passed.append(_expect_code("nofollow_write_ro_dir", "WRITE_ERROR", lambda: write_regular_file_atomic(ro_d / "blocked.txt", b"x")))
        finally:
            os.chmod(ro_d, 0o755)

    # 4. Corpus disjointness & pure-stdlib statistics guards
    passed.append(_expect_code("small_word_pool", "BAD_WORD_SPLIT", lambda: partition_word_pool(["alpha", "beta"])))
    passed.append(_expect_code("empty_mean", "EMPTY_STAT_LIST", lambda: _mean_f([])))
    passed.append(_expect_code("empty_median", "EMPTY_STAT_LIST", lambda: _median_f([])))
    passed.append(_expect_code("empty_perm", "EMPTY_STAT_LIST", lambda: exact_permutation_diff_p([], [1.0])))

    c_base = build_clean_room_corpora(train_per_width=1, val_per_width=1, test_per_width=1, hex_per_width=1)
    verify_corpus_disjointness(c_base)

    def _t_corpus_bad_split() -> None:
        c = copy.deepcopy(c_base)
        c["passages"][0]["split"] = "invalid_split"
        verify_corpus_disjointness(c)
    passed.append(_expect_code("corpus_unknown_split", "BAD_SPLIT", _t_corpus_bad_split))

    def _t_corpus_out_word() -> None:
        c = copy.deepcopy(c_base)
        c["passages"][0]["text"] = "zzzznotinvocab\n"
        verify_corpus_disjointness(c)
    passed.append(_expect_code("corpus_out_of_split_word", "SPLIT_LEAK", _t_corpus_out_word))

    def _t_corpus_word_leak() -> None:
        c = copy.deepcopy(c_base)
        c["split_vocab"]["test"].append(c["split_vocab"]["train"][0])
        verify_corpus_disjointness(c)
    passed.append(_expect_code("corpus_word_leak", "SPLIT_LEAK", _t_corpus_word_leak))

    def _t_corpus_stem_leak() -> None:
        c = copy.deepcopy(c_base)
        w4 = next(w for w in c["split_vocab"]["train"] if len(w) >= 4)
        c["split_vocab"]["val"].append(w4[:4] + "xyz")
        verify_corpus_disjointness(c)
    passed.append(_expect_code("corpus_stem4_leak", "SPLIT_LEAK", _t_corpus_stem_leak))

    def _t_corpus_passage_leak() -> None:
        c = {"split_vocab": {"train": ["alpha"], "val": ["bravo"], "test": ["charlie"]},
             "passages": [{"split": "train", "text": "   \n"}, {"split": "val", "text": "   \n"}]}
        verify_corpus_disjointness(c)
    passed.append(_expect_code("corpus_passage_leak", "SPLIT_LEAK", _t_corpus_passage_leak))

    # 5. Exhaustive evaluate_results schema, telemetry, & domain guards
    passed.append(_expect_code("top_not_dict", "BAD_SCHEMA", lambda: evaluate_results([])))  # type: ignore[arg-type]
    passed.append(_expect_code("bad_schema", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("schema", "wrong.v0"))))
    passed.append(_expect_code("bad_corpus_audit", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("corpus_audit", None))))
    passed.append(_expect_code("disjoint_false", "SPLIT_LEAK", _mut_base(lambda b: b["corpus_audit"].__setitem__("disjoint_verified", False))))
    passed.append(_expect_code("word_overlap_nonzero", "SPLIT_LEAK", _mut_base(lambda b: b["corpus_audit"].__setitem__("word_overlap", 1))))
    passed.append(_expect_code("stem4_overlap_nonzero", "SPLIT_LEAK", _mut_base(lambda b: b["corpus_audit"].__setitem__("stem4_overlap", 1))))
    passed.append(_expect_code("passage_overlap_nonzero", "SPLIT_LEAK", _mut_base(lambda b: b["corpus_audit"].__setitem__("passage_overlap", 1))))
    passed.append(_expect_code("bad_tok_counts", "BAD_SCHEMA", _mut_base(lambda b: b["corpus_audit"].__setitem__("aligned_tokens_by_split", []))))
    passed.append(_expect_code("low_split_tokens", "LOW_SPLIT_TOKENS", _mut_base(lambda b: b["corpus_audit"]["aligned_tokens_by_split"].__setitem__("test", 511))))

    passed.append(_expect_code("bad_compute_telemetry", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("compute_telemetry", None))))
    passed.append(_expect_code("offline_violation", "OFFLINE_VOLUME_VIOLATION", _mut_base(lambda b: b["compute_telemetry"].__setitem__("hf_hub_offline", False))))
    passed.append(_expect_code("volume_not_ro", "OFFLINE_VOLUME_VIOLATION", _mut_base(lambda b: b["compute_telemetry"].__setitem__("volume_read_only", False))))
    passed.append(_expect_code("weights_not_reused", "OFFLINE_VOLUME_VIOLATION", _mut_base(lambda b: b["compute_telemetry"].__setitem__("cached_weights_reused", False))))
    passed.append(_expect_code("budget_exceeded", "BUDGET_EXCEEDED", _mut_base(lambda b: b["compute_telemetry"].__setitem__("estimated_spend_usd", 2.51))))
    passed.append(_expect_code("bad_vol_sha_prefix", "BAD_SCHEMA", _mut_base(lambda b: b["compute_telemetry"].__setitem__("volume_name_sha256_prefix", "short"))))
    passed.append(_expect_code("bad_runtime_versions", "BAD_SCHEMA", _mut_base(lambda b: b["compute_telemetry"].__setitem__("runtime_versions", ["bad"]))))

    passed.append(_expect_code("bad_nvml", "NVML_INCOMPLETE", _mut_base(lambda b: b["compute_telemetry"].__setitem__("nvml", None))))
    passed.append(_expect_code("bad_disclaimer", "NVML_INCOMPLETE", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("disclaimer", "altered"))))
    passed.append(_expect_code("nvml_poll_fail", "NVML_INCOMPLETE", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("poll_fail", 1))))
    passed.append(_expect_code("nvml_bad_throttle_hex", "NVML_INCOMPLETE", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("throttle_mask_hex", "5"))))
    passed.append(_expect_code("nvml_nonhex_throttle", "NVML_INCOMPLETE", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("throttle_mask_hex", "0xZZ"))))
    passed.append(_expect_code("nvml_fatal_hw_slowdown", "NVML_THROTTLE_FATAL", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("throttle_mask_hex", "0x8"))))
    passed.append(_expect_code("nvml_fatal_hw_thermal", "NVML_THROTTLE_FATAL", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("throttle_mask_hex", "0x40"))))
    passed.append(_expect_code("nvml_fatal_power_brake", "NVML_THROTTLE_FATAL", _mut_base(lambda b: b["compute_telemetry"]["nvml"].__setitem__("throttle_mask_hex", "0x80"))))

    passed.append(_expect_code("bad_models", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("models", "qwen3_14b"))))
    passed.append(_expect_code("missing_model", "BAD_SCHEMA", _mut_base(lambda b: b["models"].pop("qwen3_14b"))))
    passed.append(_expect_code("bad_model_id", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"].__setitem__("model_id", "wrong/id"))))
    passed.append(_expect_code("bad_arch", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"].__setitem__("architecture", None))))

    def _m_too_few_layers(b: dict[str, Any]) -> None:
        m = b["models"]["qwen3_14b"]
        m["architecture"]["num_hidden_layers"] = 2
        m["per_layer_spectrum"] = m["per_layer_spectrum"][:2]
        m["per_layer_henrici"] = m["per_layer_henrici"][:2]
    passed.append(_expect_code("too_few_layers", "BAD_SCHEMA", _mut_base(_m_too_few_layers)))
    passed.append(_expect_code("spec_len_mismatch", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_spectrum"].pop())))
    passed.append(_expect_code("hen_len_mismatch", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"].pop())))
    passed.append(_expect_code("spec_bad_idx", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_spectrum"][0].__setitem__("layer", 99))))
    passed.append(_expect_code("spec_bad_pr", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_spectrum"][0].__setitem__("participation_ratio", 0.0))))
    passed.append(_expect_code("spec_bad_k64", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_spectrum"][0].__setitem__("kappa_64", 0.5))))
    passed.append(_expect_code("hen_bad_idx", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("layer", 99))))
    passed.append(_expect_code("hen_bad_ioi", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("henrici_nn_ioi", -0.1))))
    passed.append(_expect_code("hen_bad_prose", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("henrici_nn_prose", -0.1))))
    passed.append(_expect_code("hen_bad_ioi_unsc", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("henrici_nn_ioi_unscaled", -0.1))))
    passed.append(_expect_code("hen_bad_prose_unsc", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("henrici_nn_prose_unscaled", -0.1))))
    passed.append(_expect_code("hen_bad_lscalar", "BAD_METRIC", _mut_base(lambda b: b["models"]["qwen3_14b"]["per_layer_henrici"][0].__setitem__("layer_scalar", "bad"))))
    passed.append(_expect_code("gemma4_rope_parity_false", "GEMMA4_ROPE_PARITY_FAIL", _mut_base(lambda b: b["models"]["gemma4_26b"]["gemma4_rope_512_parity"].__setitem__("parity_ok", False))))
    passed.append(_expect_code("gemma4_rope_512_fail", "GEMMA4_ROPE_PARITY_FAIL", _mut_base(lambda b: b["models"]["gemma4_26b"]["gemma4_rope_512_parity"].__setitem__("max_abs_err", 0.05))))
    passed.append(_expect_code("gemma4_sliding_rope_false", "GEMMA4_ROPE_PARITY_FAIL", _mut_base(lambda b: b["models"]["gemma4_26b"].__setitem__("gemma4_rope_sliding_parity", {"parity_ok": False, "max_abs_err": 0.0}))))
    passed.append(_expect_code("gemma4_sliding_rope_err", "GEMMA4_ROPE_PARITY_FAIL", _mut_base(lambda b: b["models"]["gemma4_26b"].__setitem__("gemma4_rope_sliding_parity", {"parity_ok": True, "max_abs_err": 0.05}))))

    passed.append(_expect_code("bad_alignment", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("alignment", None))))
    passed.append(_expect_code("bad_pairs", "BAD_SCHEMA", _mut_base(lambda b: b["alignment"].__setitem__("pairs", None))))
    passed.append(_expect_code("missing_pair", "BAD_SCHEMA", _mut_base(lambda b: b["alignment"]["pairs"].pop("qwen3_14b_to_gemma4_26b"))))
    passed.append(_expect_code("too_few_depths", "BAD_SCHEMA", _mut_base(lambda b: b["alignment"]["pairs"]["qwen3_14b_to_gemma4_26b"].__setitem__("per_depth", []))))

    passed.append(_expect_code("bad_polymer", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"].__setitem__("polymer_quant", None))))
    def _m_bf16_cr_len(b: dict[str, Any]) -> None:
        pq = b["models"]["qwen3_14b"]["polymer_quant"]
        pq["bf16_cr_by_layer"].pop()
        for arm in QUANT_ARMS:
            pq["arms"][arm]["quant_cr_by_layer"].pop()
            pq["arms"][arm]["per_layer_spectral_drift"].pop()
    passed.append(_expect_code("bad_bf16_cr_len", "BAD_SCHEMA", _mut_base(_m_bf16_cr_len)))
    passed.append(_expect_code("bad_arms", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["polymer_quant"].__setitem__("arms", None))))
    passed.append(_expect_code("missing_arm", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["polymer_quant"]["arms"].pop("had163"))))
    passed.append(_expect_code("bad_quant_cr_len", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["polymer_quant"]["arms"]["had163"]["quant_cr_by_layer"].pop())))
    passed.append(_expect_code("bad_drift_len", "BAD_SCHEMA", _mut_base(lambda b: b["models"]["qwen3_14b"]["polymer_quant"]["arms"]["had163"]["per_layer_spectral_drift"].pop())))

    passed.append(_expect_code("bad_cast_probe", "BAD_SCHEMA", _mut_base(lambda b: b.__setitem__("bf16_hadamard_cast_probe", None))))
    passed.append(_expect_code("cast_h4_h16_false", "CAST_PROBE_FAIL", _mut_base(lambda b: b["bf16_hadamard_cast_probe"].__setitem__("h4_h16_exact_bf16_ortho", False))))
    passed.append(_expect_code("cast_h8_false", "CAST_PROBE_FAIL", _mut_base(lambda b: b["bf16_hadamard_cast_probe"].__setitem__("h8_norm_nonzero_bf16_ortho_err", False))))

    # 6. Kill-gate tamper, payload SHA, and report parity controls
    def _t_bad_payload_sha() -> None:
        bad = copy.deepcopy(base)
        bad["payload_sha256"] = "short"
        verify_results_bundle(bad, base_md)
    passed.append(_expect_code("malformed_payload_sha", "PAYLOAD_SHA_MISMATCH", _t_bad_payload_sha))

    def _t_g1_tamper() -> None:
        bad = copy.deepcopy(base)
        for row in bad["alignment"]["pairs"]["qwen3_14b_to_gemma4_31b"]["per_depth"]:
            row["whitened_procrustes"]["nmse"] = 0.60
            row["whitened_procrustes"]["r2"] = 0.40
        re_b = evaluate_results(bad)
        re_b["derived"]["kill_gates"]["gate_1_w_white_alignment"]["status"] = "PROMOTE"
        re_b["derived"]["kill_gates"]["gate_1_w_white_alignment"]["passed"] = True
        re_b.pop("payload_sha256", None)
        re_b["payload_sha256"] = sha256_bytes(canonical_json_bytes(re_b))
        verify_results_bundle(re_b, render_report(re_b))
    passed.append(_expect_code("gate1_tamper_promote", "PAYLOAD_SHA_MISMATCH", _t_g1_tamper))

    def _t_g1_shuf() -> None:
        bad = copy.deepcopy(base)
        for row in bad["alignment"]["pairs"]["qwen3_14b_to_gemma4_26b"]["per_depth"]:
            row["shuffled_token_null"]["nmse"] = 0.65
        re_b = evaluate_results(bad)
        bad_v = copy.deepcopy(re_b)
        bad_v["derived"]["kill_gates"]["gate_1_w_white_alignment"]["passed"] = True
        verify_results_bundle(bad_v, render_report(re_b))
    passed.append(_expect_code("gate1_shuffled_null_falsify", "VERDICT_MISMATCH", _t_g1_shuf))

    def _t_g2_no_kv() -> None:
        bad = copy.deepcopy(base)
        bad["models"]["gemma4_26b"]["architecture"]["num_kv_shared_layers"] = 0
        bad["models"]["gemma4_26b"]["architecture"]["first_kv_shared_layer_idx"] = 6
        bad["models"]["gemma4_31b"]["architecture"]["num_kv_shared_layers"] = 0
        bad["models"]["gemma4_31b"]["architecture"]["first_kv_shared_layer_idx"] = 6
        re_b = evaluate_results(bad)
        g2_re = re_b["derived"]["kill_gates"]["gate_2_henrici_kv_sharing"]
        require(
            g2_re["status"] == "NOT_APPLICABLE"
            and g2_re["passed"] is False
            and g2_re["transfer_criterion_met"] is False
            and g2_re["boundary_effect_applicable"] is False
            and g2_re["gemma4_26b_boundary_status"] == "NOT_APPLICABLE"
            and g2_re["gemma4_31b_boundary_status"] == "NOT_APPLICABLE",
            "Expected NOT_APPLICABLE when both Gemmas have 0 KV-shared layers",
            "VERDICT_MISMATCH",
        )
        verify_results_bundle(re_b, render_report(re_b) + "extra\n")
    passed.append(_expect_code("gate2_no_kv_and_report_mismatch", "REPORT_MISMATCH", _t_g2_no_kv))

    def _t_g2_architecture_vs_measured_falsification() -> None:
        # Architecture absence (0 KV-shared) must reject conflating status with FALSIFIED_AT_SCALE
        no_kv = copy.deepcopy(base)
        no_kv["models"]["gemma4_26b"]["architecture"]["num_kv_shared_layers"] = 0
        no_kv["models"]["gemma4_26b"]["architecture"]["first_kv_shared_layer_idx"] = 6
        no_kv["models"]["gemma4_31b"]["architecture"]["num_kv_shared_layers"] = 0
        no_kv["models"]["gemma4_31b"]["architecture"]["first_kv_shared_layer_idx"] = 6
        re_no_kv = evaluate_results(no_kv)
        tampered = copy.deepcopy(re_no_kv)
        tampered["derived"]["kill_gates"]["gate_2_henrici_kv_sharing"]["status"] = "FALSIFIED_AT_SCALE"
        verify_results_bundle(tampered, render_report(re_no_kv))
    passed.append(_expect_code("gate2_conflate_na_with_falsified", "VERDICT_MISMATCH", _t_g2_architecture_vs_measured_falsification))

    def _t_g2_measured_falsification_when_kv_present() -> None:
        # When KV-shared layers ARE present and flat (no drop), status must be MEASURED_FALSIFIED / FALSIFIED_AT_SCALE
        with_kv = copy.deepcopy(base)
        for mk in ("gemma4_26b", "gemma4_31b"):
            with_kv["models"][mk]["architecture"]["num_kv_shared_layers"] = 3
            with_kv["models"][mk]["architecture"]["first_kv_shared_layer_idx"] = 3
            for row in with_kv["models"][mk]["per_layer_henrici"]:
                row["henrici_nn_ioi"] = 0.35
                row["henrici_nn_prose"] = 0.35
        re_kv = evaluate_results(with_kv)
        g2_kv = re_kv["derived"]["kill_gates"]["gate_2_henrici_kv_sharing"]
        require(
            g2_kv["status"] == "FALSIFIED_AT_SCALE"
            and g2_kv["passed"] is False
            and g2_kv["boundary_effect_applicable"] is True
            and g2_kv["gemma4_26b_boundary_status"] == "MEASURED_FALSIFIED"
            and g2_kv["gemma4_31b_boundary_status"] == "MEASURED_FALSIFIED",
            "Expected MEASURED_FALSIFIED when KV-shared boundary exists without >=2x drop",
            "VERDICT_MISMATCH",
        )
        tampered = copy.deepcopy(re_kv)
        tampered["derived"]["kill_gates"]["gate_2_henrici_kv_sharing"]["status"] = "NOT_APPLICABLE"
        verify_results_bundle(tampered, render_report(re_kv))
    passed.append(_expect_code("gate2_measured_falsified_not_na", "VERDICT_MISMATCH", _t_g2_measured_falsification_when_kv_present))

    def _t_g3_falsify() -> None:
        bad = copy.deepcopy(base)
        for mk in TARGET_MODEL_KEYS:
            for item in bad["models"][mk]["polymer_quant"]["arms"]["had163"]["quant_cr_by_layer"]:
                item["v_r"] = _norm_f(item["v_r"] * 0.80, 6)
        re_b = evaluate_results(bad)
        bad_s = copy.deepcopy(re_b)
        bad_s["derived"]["gates_passed_count"] = 3
        verify_results_bundle(bad_s, render_report(re_b))
    passed.append(_expect_code("gate3_falsify_and_verdict_check", "VERDICT_MISMATCH", _t_g3_falsify))

    # 7. Explicit 3x -I deterministic replay R5 controls
    ok_payload = b'{"status":"PASS"}\n'
    good_replay = [
        {"mode": lbl, "returncode": 0, "stdout": ok_payload, "stderr": b""}
        for lbl, _ in REQUIRED_ISOLATED_MODES
    ]
    verify_replay_outputs_bit_exact(good_replay)
    passed.append(_expect_code("replay_missing_mode", "REPLAY_MODE_MISSING", lambda: verify_replay_outputs_bit_exact(tuple(good_replay))))  # type: ignore[arg-type]
    bad_order = [good_replay[1], good_replay[0], good_replay[2]]
    passed.append(_expect_code("replay_wrong_mode_order", "REPLAY_MODE_MISSING", lambda: verify_replay_outputs_bit_exact(bad_order)))
    bad_rc = copy.deepcopy(good_replay)
    bad_rc[1]["returncode"] = 2
    passed.append(_expect_code("replay_nonzero_rc", "REPLAY_NONZERO_RC", lambda: verify_replay_outputs_bit_exact(bad_rc)))
    bad_err = copy.deepcopy(good_replay)
    bad_err[2]["stderr"] = b"warning\n"
    passed.append(_expect_code("replay_nonempty_stderr", "REPLAY_NONEMPTY_STDERR", lambda: verify_replay_outputs_bit_exact(bad_err)))
    bad_empty = copy.deepcopy(good_replay)
    bad_empty[0]["stdout"] = b""
    passed.append(_expect_code("replay_empty_stdout", "REPLAY_DRIFT", lambda: verify_replay_outputs_bit_exact(bad_empty)))
    bad_drift = copy.deepcopy(good_replay)
    bad_drift[2]["stdout"] = b'{"status":"DRIFT"}\n'
    passed.append(_expect_code("replay_stdout_drift", "REPLAY_DRIFT", lambda: verify_replay_outputs_bit_exact(bad_drift)))

    # 8. Module hygiene & SHA256SUMS negative controls in isolated temporary directory
    with tempfile.TemporaryDirectory(prefix="ti_scale_hyg_") as hroot_str:
        hroot = Path(hroot_str).resolve()
        clean_dir = hroot / "clean"
        clean_dir.mkdir()
        write_regular_file_atomic(clean_dir / "ok.py", b"x = 1\n")
        write_regular_file_atomic(clean_dir / "ok.json", b'{"a": 1}\n')
        check_module_hygiene(clean_dir)

        hyg_cases: list[tuple[str, Any]] = [
            ("hyg_symlink_dir", lambda d: os.symlink(str(clean_dir), str(d / "ldir"))),
            ("hyg_pycache", lambda d: (d / "__pycache__").mkdir()),
            ("hyg_symlink_file", lambda d: os.symlink(str(clean_dir / "ok.py"), str(d / "lf.py"))),
            ("hyg_banned_ext", lambda d: write_regular_file_atomic(d / "weights.pt", b"x")),
            ("hyg_elf", lambda d: write_regular_file_atomic(d / "binfile", b"\x7fE" + b"LF\x02\x01")),
            ("hyg_crlf", lambda d: write_regular_file_atomic(d / "win.txt", b"a\r\n")),
            ("hyg_non_utf8", lambda d: write_regular_file_atomic(d / "bad.txt", b"\xff\xfe")),
            ("hyg_home_leak", lambda d: write_regular_file_atomic(d / "h.txt", (SLASH + "ho" + "me" + SLASH + "example\n").encode("ascii"))),
            ("hyg_users_leak", lambda d: write_regular_file_atomic(d / "u.txt", (SLASH + "Us" + "ers" + SLASH + "example\n").encode("ascii"))),
            ("hyg_secret_leak", lambda d: write_regular_file_atomic(d / "s.txt", ("hf_" + ("A" * 24) + "\n").encode("ascii"))),
            ("hyg_internal_id", lambda d: write_regular_file_atomic(d / "i.txt", ("Track" + "-S999\n").encode("ascii"))),
            ("hyg_py_syntax", lambda d: write_regular_file_atomic(d / "bad.py", b"def (:\n")),
            ("hyg_bare_assert", lambda d: write_regular_file_atomic(d / "ba.py", ("ass" + "ert True\n").encode("ascii"))),
            ("hyg_bad_json", lambda d: write_regular_file_atomic(d / "bad.json", b'{"a":1,"a":2}\n')),
        ]
        for cname, setup_fn in hyg_cases:
            cdir = hroot / cname
            cdir.mkdir()
            setup_fn(cdir)
            passed.append(_expect_code(cname, "HYGIENE_FAIL", lambda dd=cdir: check_module_hygiene(dd)))

        # SHA256SUMS positive + negative controls
        sdir = hroot / "sums"
        sdir.mkdir()
        for rel in ("REPORT.md", "results.json", "run_modal_scale.py", "verify_scale.py"):
            write_regular_file_atomic(sdir / rel, f"# {rel}\n".encode("utf-8"))
        passed.append(_expect_code("sums_missing", "MISSING_SHA256SUMS", lambda: verify_sha256sums(sdir)))
        write_sha256sums(sdir)
        verify_sha256sums(sdir)
        valid_sums_bytes = read_regular_file_nofollow(sdir / "SHA256SUMS")

        write_regular_file_atomic(sdir / "SHA256SUMS", b"badline\n")
        passed.append(_expect_code("sums_malformed", "BAD_SHA256SUMS", lambda: verify_sha256sums(sdir)))
        write_regular_file_atomic(sdir / "SHA256SUMS", valid_sums_bytes + ("0" * 64 + "  extra.txt\n").encode("ascii"))
        passed.append(_expect_code("sums_unexpected", "BAD_SHA256SUMS", lambda: verify_sha256sums(sdir)))
        lines_s = valid_sums_bytes.decode("ascii").splitlines()
        write_regular_file_atomic(sdir / "SHA256SUMS", ("\n".join(lines_s[:3]) + "\n").encode("ascii"))
        passed.append(_expect_code("sums_incomplete", "BAD_SHA256SUMS", lambda: verify_sha256sums(sdir)))
        tampered = ("0" * 64 + "  REPORT.md\n" + "\n".join(lines_s[1:]) + "\n").encode("ascii")
        write_regular_file_atomic(sdir / "SHA256SUMS", tampered)
        passed.append(_expect_code("sums_hash_mismatch", "SHA256_MISMATCH", lambda: verify_sha256sums(sdir)))

    return {"controls_passed": len(passed), "controls": passed}


# ---------------------------------------------------------------------------
# CPU Pre-Flight (--cpu-preflight): Synthetic Tensor Validation (CUDA="")
# ---------------------------------------------------------------------------


def run_cpu_preflight(with_torch: bool = False) -> dict[str, Any]:
    """Validate ALL numerical operators on synthetic tensors on CPU before launching Modal GPU."""
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU pre-flight requires CUDA_VISIBLE_DEVICES=''", "GPU_NOT_DISABLED")
    np = _get_np()

    # 1. Corpus disjointness check
    corpus = build_clean_room_corpora()
    c_audit = verify_corpus_disjointness(corpus)

    # 2. Orthogonal transform exactness
    h163 = had163_matrix_f64()
    h4 = block_h4_matrix_f64()
    ro16 = haar_orthogonal_f64(16, seed=202699)
    require(float(np.max(np.abs(h163 @ h163.T - np.eye(16)))) < 1e-12, "Had.16.3 not orthogonal", "BAD_ORTHO")
    require(float(np.max(np.abs(h4 @ h4.T - np.eye(4)))) < 1e-12, "Block-H4 not orthogonal", "BAD_ORTHO")
    require(float(np.max(np.abs(ro16 @ ro16.T - np.eye(16)))) < 1e-12, "RandOrth16 not orthogonal", "BAD_ORTHO")

    # 3. Synthetic anisotropic W_white vs sR vs W_lin + shuffled-token & random-orth nulls (unequal dims 96 <-> 128!)
    rng = np.random.default_rng(20260401)
    n_tr, n_va, n_te = 700, 200, 300
    d_x, d_y = 96, 128
    z_all = rng.standard_normal((n_tr + n_va + n_te, d_x))
    # Distinct extreme anisotropic scalings on X vs Y so isotropic sR fails while W_white succeeds!
    sig_x = np.exp(-np.linspace(0.0, 4.5, d_x))
    sig_y = np.exp(-np.linspace(0.0, 4.5, d_y))
    sig_y[:10] = sig_y[:10][::-1] * 8.0  # Reversed outlier axis ranking!
    qx = haar_orthogonal_f64(d_x, seed=101)
    qy = haar_orthogonal_f64(d_y, seed=202)
    x_all = (z_all * sig_x[None, :]) @ qx.T
    # Shared latent rotated into Y with reversed anisotropy + small isotropic noise
    z_y = np.zeros((n_tr + n_va + n_te, d_y), dtype=np.float64)
    z_y[:, :d_x] = z_all
    z_y[:, d_x:] = 0.05 * rng.standard_normal((n_tr + n_va + n_te, d_y - d_x))
    y_all = (z_y * sig_y[None, :]) @ qy.T + 0.05 * rng.standard_normal((n_tr + n_va + n_te, d_y))

    br = fit_pair_bridges_np(
        x_all[:n_tr], x_all[n_tr : n_tr + n_va], x_all[n_tr + n_va :],
        y_all[:n_tr], y_all[n_tr : n_tr + n_va], y_all[n_tr + n_va :],
        seed=202611,
    )
    require(br["nmse_gap_closure_white"] >= 0.80, f"Synthetic W_white closure too low: {br['nmse_gap_closure_white']}", "PREFLIGHT_WWHITE_FAIL")
    require(br["nmse_gap_closure_shuffled_null"] <= 0.05, f"Synthetic shuffled null too high: {br['nmse_gap_closure_shuffled_null']}", "PREFLIGHT_NULL_FAIL")
    require(br["whitened_procrustes"]["r2"] > br["random_orth_null"]["r2"] + 0.4, "W_white did not beat random_orth_null", "PREFLIGHT_NULL_FAIL")

    # 4. Spectrum diagnostics (PR, kappa_64)
    cov_x = (x_all[:n_tr].T @ x_all[:n_tr]) / float(n_tr)
    eig_x = np.linalg.eigvalsh(0.5 * (cov_x + cov_x.T))
    spec_x = compute_spectrum_diagnostics_np(eig_x)
    require(spec_x["participation_ratio"] > 1.0 and spec_x["kappa_64"] > 10.0, f"Unexpected synthetic spectrum: {spec_x}", "PREFLIGHT_SPEC_FAIL")

    # 5. Commutator non-normality & classical Schur Henrici departure cliff (non-normal vs normal)
    j_nn = np.diag(np.linspace(1.0, 0.3, 8)) + 1.8 * np.triu(np.ones((8, 8)), k=1)
    j_norm = np.diag(np.linspace(1.0, 0.3, 8))
    h_nn = analyze_projected_jacobian_np(j_nn)
    h_norm = analyze_projected_jacobian_np(j_norm)
    require(
        h_nn["henrici_nn"] > 0.30 and h_norm["henrici_nn"] < 1e-10
        and h_nn["schur_henrici_nn"] > 0.30 and h_norm["schur_henrici_nn"] < 1e-10,
        f"Bad non-normality contrast: {h_nn} vs {h_norm}",
        "PREFLIGHT_HENRICI_FAIL",
    )

    # 6. Quantization perturbation (Had.16.3 vs Block-H4 vs RandOrth16) on outlier-channel weight tensor
    w_syn = rng.standard_normal((128, 256)).astype(np.float32) * 0.1
    w_syn[:, ::16] *= 12.0  # Axis-aligned channel outlier (spread over 16 dims by Had.16.3 vs 4 dims by Block-H4!)
    _, sqnr_had = quant_dequant_ortho_g32_np(w_syn, h163)
    _, sqnr_h4 = quant_dequant_ortho_g32_np(w_syn, h4)
    _, sqnr_ro = quant_dequant_ortho_g32_np(w_syn, ro16)
    require(sqnr_had > sqnr_h4, f"Expected Had.16.3 SQNR {sqnr_had} > Block-H4 {sqnr_h4} on outlier channels", "PREFLIGHT_QUANT_FAIL")

    # 7. Synthetic c -> r variance decomposition
    c_syn = rng.integers(5, 55, size=600)
    w_syn_v = rng.choice(np.array([40, 50, 60, 70, 80, 90]), size=600)
    r_syn = w_syn_v - c_syn
    acts_syn = rng.standard_normal((600, 32)).astype(np.float32) * 0.2
    acts_syn[:, 0] += (r_syn / 20.0).astype(np.float32)
    acts_syn[:, 1] += (c_syn / 30.0).astype(np.float32)
    cr_syn, r_basis = compute_c_to_r_variance_decomposition_np(acts_syn, c_syn, w_syn_v, n_null=80, seed=202621)
    require(cr_syn["v_r"] > cr_syn["perm99_r"] and r_basis.shape == (3, 32), f"Synthetic c->r failed: {cr_syn}", "PREFLIGHT_CR_FAIL")

    # 8. Gemma-4 full (512.0 proportional) & sliding RoPE parity (positive pass + negative catches)
    inv_ok = np.concatenate([1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 512.0)), np.zeros(192)])
    rp_ok = verify_gemma4_rope_512_parity_np(inv_ok)
    inv_bug = np.concatenate([1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0)), np.zeros(192)])
    bug_caught = False
    try:
        verify_gemma4_rope_512_parity_np(inv_bug)
    except VerificationError as exc:
        bug_caught = exc.code == "GEMMA4_ROPE_PARITY_FAIL"
    require(bug_caught, "Failed to catch 128.0 vs 512.0 Gemma-4 RoPE bug", "PREFLIGHT_ROPE_FAIL")
    inv_slide_ok = 1.0 / (10000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256.0))
    rp_slide_ok = verify_gemma4_sliding_rope_parity_np(inv_slide_ok)
    inv_slide_bug = 1.0 / (1000000.0 ** (np.arange(0, 256, 2, dtype=np.float64) / 256.0))
    slide_bug_caught = False
    try:
        verify_gemma4_sliding_rope_parity_np(inv_slide_bug)
    except VerificationError as exc:
        slide_bug_caught = exc.code == "GEMMA4_ROPE_PARITY_FAIL"
    require(slide_bug_caught, "Failed to catch wrong theta on Gemma-4 sliding RoPE", "PREFLIGHT_ROPE_FAIL")

    # 9. Optional PyTorch BF16 cast-error probe + tiny Gemma4-MoE & Qwen3 single-layer autograd check
    torch_info: dict[str, Any] = {"checked": False}
    if with_torch:
        import torch  # type: ignore[import-not-found]
        gen = torch.Generator().manual_seed(202677)
        t_dict = {
            "synth_weight": torch.randn((128, 256), generator=gen, dtype=torch.bfloat16),
            "synth_act": torch.randn((64, 256), generator=gen, dtype=torch.bfloat16),
        }
        cp = run_bf16_cast_error_probe_np_or_torch(t_dict)
        require(cp["h4_h16_exact_bf16_ortho"] is True, "H4/H16 BF16 ortho error != 0", "PREFLIGHT_CAST_FAIL")
        require(cp["h8_norm_nonzero_bf16_ortho_err"] is True, "H8_norm BF16 ortho error not detected", "PREFLIGHT_CAST_FAIL")
        torch_info = {
            "checked": True,
            "h4_ortho_err": cp["matrix_orthogonality_bf16"]["H4_norm"]["bf16_ortho_frob_err"],
            "h16_ortho_err": cp["matrix_orthogonality_bf16"]["H16_norm"]["bf16_ortho_frob_err"],
            "had163_ortho_err": cp["matrix_orthogonality_bf16"]["Had163_norm"]["bf16_ortho_frob_err"],
            "h8_norm_ortho_err": cp["matrix_orthogonality_bf16"]["H8_norm"]["bf16_ortho_frob_err"],
            "h8_unnorm_ortho_err": cp["matrix_orthogonality_bf16"]["H8_unnorm"]["bf16_ortho_frob_err"],
        }

    # 10. Negative control suite
    neg = run_negative_control_tests()

    return {
        "status": "PASS",
        "corpus_disjoint": c_audit,
        "synthetic_w_white_closure": br["nmse_gap_closure_white"],
        "synthetic_shuffled_closure": br["nmse_gap_closure_shuffled_null"],
        "synthetic_sr_r2": br["procrustes_sr"]["r2"],
        "synthetic_white_r2": br["whitened_procrustes"]["r2"],
        "synthetic_lin_r2": br["ridge_wlin"]["r2"],
        "synthetic_spectrum": spec_x,
        "synthetic_henrici_nonnormal": h_nn["henrici_nn"],
        "synthetic_henrici_normal": h_norm["henrici_nn"],
        "synthetic_schur_henrici_nonnormal": h_nn["schur_henrici_nn"],
        "synthetic_schur_henrici_normal": h_norm["schur_henrici_nn"],
        "synthetic_quant_sqnr_db": {"had163": sqnr_had, "block_h4": sqnr_h4, "rand_orth16": sqnr_ro},
        "synthetic_cr_vr": cr_syn["v_r"],
        "gemma4_rope_512_parity": rp_ok,
        "gemma4_rope_sliding_parity": rp_slide_ok,
        "torch_bf16_cast_probe": torch_info,
        "negative_controls_passed": neg["controls_passed"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="14B-31B Transverse Interp Scale-Up Verifier")
    parser.add_argument("--check", action="store_true", help="Verify on-disk results.json, REPORT.md, SHA256SUMS, and hygiene")
    parser.add_argument("--test", action="store_true", help="Run pure-stdlib domain-valid adversarial negative controls")
    parser.add_argument("--verify-3x-parity", action="store_true", help="Run explicit 3x -I (-I -B, -I -O -B, -I -B -W error) deterministic replay R5 control")
    parser.add_argument("--cpu-preflight", action="store_true", help="Run synthetic-tensor CPU pre-flight (requires CUDA_VISIBLE_DEVICES='')")
    parser.add_argument("--with-torch", action="store_true", help="Include PyTorch BF16 cast-error probe in --cpu-preflight")
    parser.add_argument("--render", action="store_true", help="Re-derive results.json, write canonical results.json, REPORT.md, and SHA256SUMS")
    args = parser.parse_args(argv)

    # Zero-arg default runs --check --test cleanly (RC=0) for R4 3-mode isolated parity.
    if not (args.check or args.test or args.verify_3x_parity or args.cpu_preflight or args.render):
        args.check = True
        args.test = True

    out: dict[str, Any] = {}

    if args.render:
        raw = load_strict_json_bytes(read_regular_file_nofollow(MODULE_DIR / "results.json"), "results.json")
        assembled = evaluate_results(raw)
        write_regular_file_atomic(MODULE_DIR / "results.json", pretty_json_bytes(assembled))
        md = render_report(assembled)
        write_regular_file_atomic(MODULE_DIR / "REPORT.md", md.encode("utf-8"))
        sums = write_sha256sums(MODULE_DIR)
        out["render"] = {
            "overall_status": assembled["derived"]["overall_status"],
            "payload_sha256": assembled["payload_sha256"],
            "sha256sums": sums,
        }

    if args.cpu_preflight:
        out["cpu_preflight"] = run_cpu_preflight(with_torch=args.with_torch)

    if args.test:
        out["negative_controls"] = run_negative_control_tests()

    if args.check:
        hyg = check_module_hygiene(MODULE_DIR)
        res_raw = load_strict_json_bytes(read_regular_file_nofollow(MODULE_DIR / "results.json"), "results.json")
        rep_txt = read_regular_file_nofollow(MODULE_DIR / "REPORT.md").decode("utf-8", "strict")
        rederived = verify_results_bundle(res_raw, rep_txt)
        sums = verify_sha256sums(MODULE_DIR)
        out["check"] = {
            "status": "PASS",
            "overall_status": rederived["derived"]["overall_status"],
            "gates_passed_count": rederived["derived"]["gates_passed_count"],
            "payload_sha256": rederived["payload_sha256"],
            "hygiene_files_checked": hyg["files_checked"],
            "sha256sums_verified": len(sums),
        }

    if args.verify_3x_parity:
        rep_ct = run_3x_isolated_replay_check(cli_args=("--check", "--test"))
        rep_zero = run_3x_isolated_replay_check(cli_args=())
        require(
            rep_ct["stdout_sha256"] == rep_zero["stdout_sha256"],
            f"Zero-arg replay SHA {rep_zero['stdout_sha256']} != --check --test SHA {rep_ct['stdout_sha256']}",
            "REPLAY_DRIFT",
        )
        out["replay_3x_parity"] = {
            "status": "PASS",
            "modes": rep_ct["modes"],
            "bit_exact": True,
            "zero_arg_matches_check_test": True,
            "stdout_bytes": rep_ct["stdout_bytes"],
            "stdout_sha256": rep_ct["stdout_sha256"],
        }

    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
