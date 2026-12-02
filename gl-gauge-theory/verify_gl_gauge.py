#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
GLGaugeTheory Verifier: Pure-Init Lean 4.36.0 GL(d) Gauge Theory,
Hankel Rank Lower-Bound, and Kronecker Fourier x Walsh Spectral Verifier.

Hardened pure-Q (0-float, 0-ast.Div) + live isolated /tmp Lean 4.36.0 verifier:
  - O_NOFOLLOW + segment-by-segment O_DIRECTORY|O_NOFOLLOW ancestor walk + full fstat parity
  - O_CREAT|O_EXCL|O_NOFOLLOW atomic LF-only UTF-8 writes
  - Strict JSON parsing (object_pairs_hook, allow_nan=False, finite/underflow float guard,
    digit bounds pre-int, strict type equality, canonical JSON SHA-256)
  - Nested-comment + raw/interpolated-string + char-literal-aware Lean 4 lexer
  - Exact 1-to-1 VerifyAxioms.lean declaration audit (<= [propext, Quot.sound])
  - Independent exact Fraction / Int mathematical oracle for all three Lean modules
  - Explicit expedition vs. standalone anchor verification modes
  - Domain-valid R5 scientific boundary controls + 27 R5 negative/tamper controls
  - Nonzero exit code on --generate and --check whenever overall_pass is false
  - 3x -I deterministic bit-identical parity (-I -B, -I -O -B, -I -B -W error)
"""

from __future__ import annotations

import ast
import errno
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any


SCHEMA_ID = "gl_gauge_theory_stage1_verdict.v1"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_PREREG_SHA256 = "6bde60c6e17cd03fa931ae68c4a3d83d4daf5486a6bfb2636e43e8b9e30b0d55"
EXPECTED_LITERATURE_SHA256 = "d808ca3bb43ca40b9ecb4627f09f6b9ba730d643e8213b815bca1d0c4ee8518c"
PERMITTED_AXIOMS = frozenset({"propext", "Quot.sound"})
MAX_INT_DIGITS = 1000
MAX_READ_BYTES = 16 * 1024 * 1024

EXPECTED_CORE_THEOREMS = (
    "GLGaugeTheory.gl_dual_factorization_invariant",
    "GLGaugeTheory.gl_dual_bilinear_readout_invariant",
    "GLGaugeTheory.gl_left_dual_bilinear_invariant",
    "GLGaugeTheory.symmetric_gram_psd",
    "GLGaugeTheory.asymmetric_indefinite_not_gram",
    "GLGaugeTheory.balanced_diag_gauge_iff_orthogonal",
    "GLGaugeTheory.unscaled_orth_procrustes_diag_lower_bound",
    "GLGaugeTheory.scaled_orth_procrustes_diag_lower_bound",
    "GLGaugeTheory.scaled_orth_procrustes_svd_obstruction",
    "GLGaugeTheory.scaled_orth_procrustes_strictly_positive",
    "GLGaugeTheory.oblique_quotient_zero_error",
    "GLGaugeTheory.whitened_procrustes_zero_error",
    "GLGaugeTheory.readoutPullbackSqDist_gl_gauge_invariant",
    "GLGaugeTheory.isoSqDist_orth_right_invariant",
    "GLGaugeTheory.isotropic_nn_inversion_under_gl_gauge",
    "GLGaugeTheory.isotropic_vs_readout_separation_witness_q",
    "GLGaugeTheory.exists_nontrivial_left_kernel_of_gt",
    "GLGaugeTheory.hankel_factor_rank_lower_bound",
    "GLGaugeTheory.vandermonde_rows_linearly_independent",
    "GLGaugeTheory.poly_zero_of_distinct_roots",
    "GLGaugeTheory.expHankel_rows_linearly_independent",
    "GLGaugeTheory.expHankel_dim_lower_bound",
    "GLGaugeTheory.repeated_node_hankel_rank_le_one",
    "GLGaugeTheory.periodicHankel_rows_linearly_independent",
    "GLGaugeTheory.periodicHankel_dim_lower_bound",
    "GLGaugeTheory.blockDiag_rows_linearly_independent",
    "GLGaugeTheory.blockDiag_dim_lower_bound",
    "GLGaugeTheory.hankel_rank_witness_q",
    "GLGaugeTheory.walshChar_orthogonality",
    "GLGaugeTheory.walsh_inversion",
    "GLGaugeTheory.walsh_parseval",
    "GLGaugeTheory.binary_spin_factorization",
    "GLGaugeTheory.jAttr_walsh_eigenvalue",
    "GLGaugeTheory.kAttr_walsh_eigenvalue",
    "GLGaugeTheory.kAttr_walsh_singleton_eigenvalue",
    "GLGaugeTheory.kAttr_walsh_nonsingleton_zero",
    "GLGaugeTheory.kronecker_fourier_walsh_orthogonality",
    "GLGaugeTheory.kronecker_fourier_walsh_parseval",
    "GLGaugeTheory.combined_pmi_kronecker_eigenvector_diagonalization",
    "GLGaugeTheory.fourier4_orthogonal",
    "GLGaugeTheory.fourier4_parseval_int",
    "GLGaugeTheory.fourier4_parseval",
    "GLGaugeTheory.circ4_fourier4_eigenbasis",
    "GLGaugeTheory.fourier4_walsh_kronecker_thm5",
)

EXPECTED_LEAN_FILES = (
    "GLGaugeTheory.lean",
    "GLGaugeTheory/FieldQ.lean",
    "GLGaugeTheory/BilinearGLGaugeObstruction.lean",
    "GLGaugeTheory/HankelRankLowerBound.lean",
    "GLGaugeTheory/KroneckerWalshSpectral.lean",
    "VerifyAxioms.lean",
)

LEAN_LIBRARY_MODULE_FILES = (
    "GLGaugeTheory/FieldQ.lean",
    "GLGaugeTheory/BilinearGLGaugeObstruction.lean",
    "GLGaugeTheory/HankelRankLowerBound.lean",
    "GLGaugeTheory/KroneckerWalshSpectral.lean",
)

FORBIDDEN_LEAN_TOKENS = frozenset({
    "sorry",
    "sorryAx",
    "admit",
    "axiom",
    "native_decide",
    "run_cmd",
    "run_elab",
    "addDecl",
    "attribute",
    "instance",
    "export",
    "notation",
    "set_option",
    "leanOptions",
    "moreLeanArgs",
    "dsimp",
    "simp",
    "opaque",
    "macro",
    "macro_rules",
    "elab",
    "syntax",
    "declare_syntax_cat",
    "unsafe",
    "grind",
    "variable",
    "include",
    "omit",
    "private",
    "protected",
    "noncomputable",
    "open",
    "partial",
    "scoped",
    "local",
    "mutual",
    "lemma",
    "example",
    "class",
    "coinductive",
    "initialize",
    "builtin_initialize",
    "deriving",
    "infix",
    "infixl",
    "infixr",
    "prefix",
    "postfix",
    "universe",
    "universes",
    "sealed",
})

ALLOWED_LAKEFILE_KEYS = frozenset({
    "name",
    "version",
    "license",
    "defaultTargets",
    "lean_lib",
    "globs",
})

ALLOWED_MATH_ATTRS = frozenset({"isfinite", "copysign"})
ALLOWED_SYS_ATTRS = frozenset({"argv", "executable", "stderr", "stdout", "write"})
ALLOWED_DYNAMIC_ROOT_ATTRS = frozenset({
    "__init__",
    "__name__",
    "as_posix",
    "hexdigest",
    "items",
    "lstrip",
    "parent",
    "relative_to",
    "replace",
    "resolve",
    "split",
    "splitlines",
    "start",
    "startswith",
    "strip",
})
BANNED_DUNDER_ATTRS = frozenset({
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__class__",
    "__base__",
    "__bases__",
    "__mro__",
    "__dict__",
    "__getattribute__",
    "__reduce__",
    "__reduce_ex__",
    "__new__",
    "__truediv__",
    "__rtruediv__",
    "__itruediv__",
    "__pow__",
    "__float__",
    "__complex__",
    "__code__",
    "__closure__",
    "__import__",
    "__loader__",
    "__spec__",
    "modules",
    "_getframe",
    "_current_frames",
    "f_globals",
    "f_builtins",
    "f_locals",
    "f_back",
    "gi_frame",
    "cr_frame",
    "ag_frame",
    "func_globals",
})
PURE_Q_FUNCTION_NAMES = frozenset({
    "_q",
    "q_div",
    "q_mat_transpose",
    "q_mat_mul",
    "q_mat_sub",
    "q_mat_scale",
    "q_mat_vec",
    "q_frob_sq",
    "q_sq_norm",
    "q_mat_inv",
    "q_mat_rank",
    "verify_gl_gauge_oracle",
    "verify_hankel_rank_oracle",
    "_walsh_char_int",
    "verify_kronecker_walsh_oracle",
    "run_r5_scientific_controls",
})
MAX_LEX_DEPTH = 64

BANNED_HYGIENE_EXTS = frozenset({".pyc", ".pyo", ".npy", ".npz", ".pkl", ".so", ".o", ".olean", ".ilean"})
LEAK_NEEDLES = (
    "/" + "ho" + "me/",
    "/" + "Us" + "ers/",
    "back" + "ward(",
)


class VerificationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


def _is_strict_int(x: Any) -> bool:
    return type(x) is int


# ==========================================================================
# Section 1: O_NOFOLLOW Ancestor-Walk Safe I/O & Strict JSON
# ==========================================================================

def _open_parent_dirfd_nofollow(path: Path) -> tuple[int, str]:
    require(path.is_absolute(), "PATH_NOT_ABSOLUTE", f"Path must be absolute: {path}")
    parts = path.parts
    require(len(parts) >= 2, "PATH_TOO_SHORT", f"Invalid file path: {path}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    cur_fd = os.open("/", dir_flags)
    handed_off = False
    try:
        for seg in parts[1:-1]:
            require(seg not in ("", ".", ".."), "PATH_BAD_SEGMENT", f"Bad segment {seg!r}")
            nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            old_fd = cur_fd
            cur_fd = nxt_fd
            os.close(old_fd)
        leaf = parts[-1]
        require(leaf not in ("", ".", ".."), "PATH_BAD_LEAF", f"Bad leaf {leaf!r}")
        handed_off = True
        return cur_fd, leaf
    except OSError as exc:
        raise VerificationError("SYMLINK_OR_NON_REGULAR", f"Ancestor walk failed for {path}: {exc}") from exc
    finally:
        if not handed_off and cur_fd >= 0:
            os.close(cur_fd)


def _verify_fstat_unchanged(st_pre: Any, st_post: Any, total: int, path: Path) -> None:
    require(stat.S_ISREG(st_post.st_mode), "SYMLINK_OR_NON_REGULAR", f"Post-read not regular: {path}")
    require(
        st_pre.st_ino == st_post.st_ino
        and st_pre.st_dev == st_post.st_dev
        and st_pre.st_size == st_post.st_size == total
        and st_pre.st_mtime_ns == st_post.st_mtime_ns,
        "FILE_REPLACED",
        f"File changed mid-read: {path}",
    )


def read_regular_file_bytes(path: Path, *, max_bytes: int = MAX_READ_BYTES) -> bytes:
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    fd = -1
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(leaf, flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
                raise VerificationError("SYMLINK_OR_NON_REGULAR", f"Cannot open regular file {path}: {exc}") from exc
            raise VerificationError("IO_OPEN_ERROR", f"Open failed for {path}: {exc}") from exc
        st_pre = os.fstat(fd)
        require(stat.S_ISREG(st_pre.st_mode), "SYMLINK_OR_NON_REGULAR", f"Not regular file: {path}")
        require(st_pre.st_size <= max_bytes, "FILE_TOO_LARGE", f"File exceeds cap: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            require(total <= max_bytes, "FILE_TOO_LARGE", f"Read exceeded cap: {path}")
            chunks.append(buf)
        st_post = os.fstat(fd)
        _verify_fstat_unchanged(st_pre, st_post, total, path)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dir_fd)


def read_lf_utf8(path: Path) -> str:
    raw = read_regular_file_bytes(path)
    require(b"\r" not in raw, "CRLF_FORBIDDEN", f"CR byte found in {path.name}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError("INVALID_UTF8", f"Invalid UTF-8 in {path.name}: {exc}") from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_file_bytes(path))


def atomic_write_lf_utf8(path: Path, text: str) -> None:
    require("\r" not in text, "CRLF_FORBIDDEN", f"Refusing CR in write to {path.name}")
    payload = text.encode("utf-8")
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    tmp_leaf = f".{leaf}.tmp.{os.getpid()}"
    fd = -1
    created = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            fd = os.open(tmp_leaf, flags, 0o644, dir_fd=dir_fd)
            created = True
        except OSError as exc:
            raise VerificationError("ATOMIC_WRITE_OPEN_FAIL", f"Cannot create temp {tmp_leaf}: {exc}") from exc
        view = memoryview(payload)
        written = 0
        while written < len(payload):
            n = os.write(fd, view[written:])
            require(n > 0, "ATOMIC_WRITE_SHORT", f"Zero-byte write to {tmp_leaf}")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_leaf, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created = False
    except OSError as exc:
        raise VerificationError("ATOMIC_WRITE_ERROR", f"Atomic write failed for {path}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
        if created:
            try:
                os.unlink(tmp_leaf, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def _parse_int_strict(tok: str) -> int:
    body = tok[1:] if tok.startswith("-") else tok
    require(body.isascii() and body.isdigit(), "JSON_BAD_INT", f"Bad integer token: {tok!r}")
    require(len(body) <= MAX_INT_DIGITS, "JSON_INT_TOO_LARGE", f"Integer digit limit exceeded: len={len(body)}")
    return int(tok)


def _parse_float_finite(tok: str) -> Any:
    require(tok.isascii(), "JSON_NON_ASCII_FLOAT", f"Non-ASCII float token: {tok!r}")
    val = json.loads(tok)
    require(type(val) is not bool, "JSON_FLOAT_BOOL", "Unexpected bool")
    require(math.isfinite(val), "JSON_NON_FINITE_FLOAT", f"Non-finite float token: {tok!r}")
    if val == 0:
        require(math.copysign(1, val) > 0, "JSON_NEG_ZERO", f"Negative zero forbidden: {tok!r}")
        stripped = tok.lstrip("+-").split("e")[0].split("E")[0].replace(".", "")
        require(all(ch == "0" for ch in stripped), "JSON_FLOAT_UNDERFLOW", f"Float underflow to 0.0: {tok!r}")
    return val


def _reject_json_constant(tok: str) -> Any:
    raise VerificationError("JSON_BAD_CONSTANT", f"Non-standard JSON constant forbidden: {tok!r}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(type(k) is str, "JSON_NON_STR_KEY", "JSON object key must be str")
        require(k not in out, "JSON_DUPLICATE_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_json_strict(raw: str) -> Any:
    require("\r" not in raw, "CRLF_FORBIDDEN", "CR found in JSON text")
    try:
        return json.loads(
            raw,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_reject_json_constant,
            parse_int=_parse_int_strict,
            parse_float=_parse_float_finite,
        )
    except VerificationError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Invalid JSON: {exc}") from exc


def canonical_json_bytes(obj: Any) -> bytes:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    return text.encode("utf-8")


def formatted_json_text(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=False, allow_nan=False, ensure_ascii=True) + "\n"


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if a is None or type(a) is bool or type(a) is int or type(a) is str:
        return a == b
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if math.isfinite(a) and math.isfinite(b):
        if a == 0 and b == 0:
            return math.copysign(1, a) == math.copysign(1, b)
        return a == b
    return False


# ==========================================================================
# Section 2: Safe /tmp Copy/Delete Helpers (No shutil, O_NOFOLLOW-Safe)
# ==========================================================================

def _is_under_tmpdir(target: Path) -> bool:
    tmp_root = Path(tempfile.gettempdir()).resolve()
    try:
        target.resolve().relative_to(tmp_root)
        return True
    except ValueError:
        return False


def _copy_regular_tree_to_tmp(src_root: Path, dst_root: Path) -> None:
    require(_is_under_tmpdir(dst_root), "TMP_COPY_OUTSIDE_TMP", f"Destination not in tmpdir: {dst_root}")
    require(not src_root.is_symlink() and src_root.is_dir(), "SRC_NOT_DIR", f"Source not dir: {src_root}")
    for root, dirs, files in os.walk(src_root, followlinks=False):
        root_p = Path(root)
        rel = root_p.relative_to(src_root)
        dst_dir = dst_root.joinpath(rel)
        if not dst_dir.exists():
            os.makedirs(dst_dir, mode=0o755, exist_ok=True)
        for d in list(dirs):
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "SYMLINK_IN_TREE", f"Symlink dir forbidden: {dp}")
        for fn in sorted(files):
            sp = root_p.joinpath(fn)
            require(not sp.is_symlink(), "SYMLINK_IN_TREE", f"Symlink file forbidden: {sp}")
            data = read_regular_file_bytes(sp)
            dp = dst_dir.joinpath(fn)
            dir_fd, leaf = _open_parent_dirfd_nofollow(dp)
            fd = -1
            try:
                fd = os.open(leaf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
                view = memoryview(data)
                pos = 0
                while pos < len(data):
                    n = os.write(fd, view[pos:])
                    require(n > 0, "TMP_COPY_SHORT", f"Short write: {dp}")
                    pos += n
            finally:
                if fd >= 0:
                    os.close(fd)
                os.close(dir_fd)


def _remove_tmp_tree(dst_root: Path, *, ignore_os_errors: bool = False) -> None:
    require(not dst_root.is_symlink(), "TMP_DELETE_SYMLINK", f"Refusing to traverse symlink tmp root: {dst_root}")
    tmp_root = Path(tempfile.gettempdir()).resolve()
    require(_is_under_tmpdir(dst_root), "TMP_DELETE_OUTSIDE_TMP", f"Refusing delete outside tmpdir: {dst_root}")
    resolved_dst = dst_root.resolve()
    require(resolved_dst != tmp_root, "TMP_DELETE_ROOT_FORBIDDEN", f"Refusing to delete tmpdir root: {dst_root}")
    cur = dst_root
    while cur != tmp_root and cur != cur.parent:
        require(not cur.is_symlink(), "TMP_DELETE_SYMLINK", f"Symlink ancestor in tmp delete path: {cur}")
        cur = cur.parent
    if not dst_root.exists():
        return
    require(dst_root.is_dir(), "TMP_DELETE_NOT_DIR", f"Refusing non-directory tmp root: {dst_root}")
    try:
        for root, dirs, files in os.walk(dst_root, topdown=False, followlinks=False):
            root_p = Path(root)
            for fn in files:
                os.unlink(root_p.joinpath(fn))
            for dn in dirs:
                dp = root_p.joinpath(dn)
                if dp.is_symlink():
                    os.unlink(dp)
                else:
                    os.rmdir(dp)
        os.rmdir(dst_root)
    except OSError as exc:
        if not ignore_os_errors:
            raise VerificationError("TMP_DELETE_ERROR", f"Failed removing tmp tree {dst_root}: {exc}") from exc


# ==========================================================================
# Section 3: Character-by-Character Lean 4 Lexer & Static Audit
# ==========================================================================

def _is_lean_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def _is_lean_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "'", ".", "!", "?")


def lex_clean_lean_source(src: str, *, mask_literals: bool = True) -> str:
    """
    Character-by-character Lean 4 lexer stripping:
      - line comments `-- ...`
      - arbitrarily nested block comments `/- ... -/`
      - standard strings `"..."` with escapes
      - zero-hash & multi-hash raw strings `r"..."`, `r#"..."#`
      - interpolated strings `s!"..."`, `ident!"..."` with full recursive lexer state
        inside `{...}` expressions (comments, strings, raw strings, char literals, nested
        interpolations, and nested braces)
      - character literals `'x'`, `'\\''`, `'\\n'`
    Preserves exact newline count for diagnostic line accuracy.
    """
    n = len(src)
    out: list[str] = []

    def lex_interp_string(start_idx: int, depth: int) -> int:
        require(depth <= MAX_LEX_DEPTH, "LEAN_LEX_DEPTH_EXCEEDED", "Excessive interpolation nesting")
        out.append("  " if mask_literals else '!"')
        i = start_idx + 2
        closed = False
        while i < n:
            c = src[i]
            if c == "\\":
                if mask_literals:
                    out.append("  " if i + 1 < n else " ")
                else:
                    out.append(src[i : i + 2])
                i += 2 if i + 1 < n else 1
            elif c == '"':
                out.append(" " if mask_literals else '"')
                i += 1
                closed = True
                break
            elif c == "{":
                out.append(" " if mask_literals else "{")
                i = lex_code(i + 1, stop_on_rbrace=True, depth=depth + 1)
                out.append(" " if mask_literals else "}")
                i += 1
            elif c == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" " if mask_literals else c)
                i += 1
        require(closed, "LEAN_UNTERMINATED_INTERP_STRING", "Unterminated interpolated string literal")
        return i

    def lex_code(start_idx: int, *, stop_on_rbrace: bool, depth: int) -> int:
        require(depth <= MAX_LEX_DEPTH, "LEAN_LEX_DEPTH_EXCEEDED", "Excessive interpolation nesting")
        i = start_idx
        brace_depth = 0
        while i < n:
            ch = src[i]
            nxt = src[i + 1] if i + 1 < n else ""

            # Arbitrarily nested block comment `/- ... -/`
            if ch == "/" and nxt == "-":
                block_depth = 1
                out.append("  ")
                i += 2
                while i < n and block_depth > 0:
                    c2 = src[i]
                    n2 = src[i + 1] if i + 1 < n else ""
                    if c2 == "/" and n2 == "-":
                        block_depth += 1
                        out.append("  ")
                        i += 2
                    elif c2 == "-" and n2 == "/":
                        block_depth -= 1
                        out.append("  ")
                        i += 2
                    elif c2 == "\n":
                        out.append("\n")
                        i += 1
                    else:
                        out.append(" ")
                        i += 1
                require(block_depth == 0, "LEAN_UNTERMINATED_COMMENT", "Unterminated /- block comment")
                continue

            # Line comment `-- ...`
            if ch == "-" and nxt == "-":
                while i < n and src[i] != "\n":
                    out.append(" ")
                    i += 1
                continue

            # Raw string `r"..."` or `r#"..."#`
            if ch == "r" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
                j = i + 1
                while j < n and src[j] == "#":
                    j += 1
                if j < n and src[j] == '"':
                    hashes = j - (i + 1)
                    closing = '"' + ("#" * hashes)
                    out.append(" " * (j - i + 1) if mask_literals else src[i : j + 1])
                    i = j + 1
                    closed = False
                    while i < n:
                        if src.startswith(closing, i):
                            out.append(" " * len(closing) if mask_literals else closing)
                            i += len(closing)
                            closed = True
                            break
                        if src[i] == "\n":
                            out.append("\n")
                        else:
                            out.append(" " if mask_literals else src[i])
                        i += 1
                    require(closed, "LEAN_UNTERMINATED_RAW_STRING", "Unterminated raw string literal")
                    continue

            # Interpolated string `ident!"..."`
            if ch == "!" and nxt == '"' and i > 0 and _is_lean_ident_char(src[i - 1]):
                i = lex_interp_string(i, depth + 1)
                continue

            # Double-quoted string literal
            if ch == '"':
                out.append(" " if mask_literals else '"')
                i += 1
                closed = False
                while i < n:
                    c = src[i]
                    if c == "\\":
                        if mask_literals:
                            out.append("  " if i + 1 < n else " ")
                        else:
                            out.append(src[i : i + 2])
                        i += 2 if i + 1 < n else 1
                    elif c == '"':
                        out.append(" " if mask_literals else '"')
                        i += 1
                        closed = True
                        break
                    elif c == "\n":
                        out.append("\n")
                        i += 1
                    else:
                        out.append(" " if mask_literals else c)
                        i += 1
                require(closed, "LEAN_UNTERMINATED_STRING", "Unterminated string literal")
                continue

            # Character literal `'a'`, `'\''`, `'\n'`, `'\x7f'`, `'\u0041'`
            if ch == "'" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
                if i + 2 < n and src[i + 1] != "\\" and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                    out.append("   " if mask_literals else src[i : i + 3])
                    i += 3
                    continue
                if i + 3 < n and src[i + 1] == "\\":
                    k = i + 3
                    while k < n and src[k] != "'" and src[k] != "\n" and (k - i) <= 10:
                        k += 1
                    if k < n and src[k] == "'":
                        span_len = k - i + 1
                        out.append((" " * span_len) if mask_literals else src[i : k + 1])
                        i = k + 1
                        continue

            if stop_on_rbrace:
                if ch == "{":
                    brace_depth += 1
                    out.append(ch)
                    i += 1
                    continue
                if ch == "}":
                    if brace_depth == 0:
                        return i
                    brace_depth -= 1
                    out.append(ch)
                    i += 1
                    continue

            out.append(ch)
            i += 1

        if stop_on_rbrace:
            raise VerificationError("LEAN_UNTERMINATED_INTERP_STRING", "Unterminated {...} in interpolated string")
        return i

    lex_code(0, stop_on_rbrace=False, depth=0)
    return "".join(out)


def _strip_outer_parens(cur: str) -> str:
    while cur.startswith("(") and cur.endswith(")"):
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(cur):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(cur) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def _strip_show_from(cur: str) -> str:
    """Peel generalized `show <type> from <body>` where `from` occurs at delimiter depth 0."""
    m = re.match(r"^show\b", cur)
    if not m:
        return cur
    depth = 0
    i = m.end()
    n = len(cur)
    while i < n:
        ch = cur[i]
        if ch in "([{⦃":
            depth += 1
            i += 1
        elif ch in ")]}⦄":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0 and cur.startswith("from", i):
            prev_ok = i == 0 or not _is_lean_ident_char(cur[i - 1])
            next_ok = i + 4 >= n or not _is_lean_ident_char(cur[i + 4])
            if prev_ok and next_ok:
                return cur[i + 4 :].strip()
            i += 4
        else:
            i += 1
    return cur


def _normalize_type_expr(expr: str) -> str:
    """Normalize a universe/type annotation (e.g., `(Prop : Type 0)` -> `Prop`)."""
    cur = expr.strip()
    while True:
        prev = cur
        if cur.startswith("_root_."):
            cur = cur[len("_root_.") :].strip()
        cur = _strip_outer_parens(cur)
        depth = 0
        colon_pos = -1
        for idx, ch in enumerate(cur):
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if (idx + 1 >= len(cur) or cur[idx + 1] != "=") and (idx == 0 or cur[idx - 1] != ":"):
                    colon_pos = idx
        if colon_pos >= 0:
            rhs = _strip_outer_parens(cur[colon_pos + 1 :].strip())
            if re.match(r"^(?:Type(?:\s+\d+|\s+[A-Za-z_][A-Za-z0-9_]*)?|Sort(?:\s+\d+|\s+[A-Za-z_][A-Za-z0-9_]*)?)$", rhs):
                cur = cur[:colon_pos].strip()
        if cur == prev:
            break
    return cur


def _normalize_prop_expr(expr: str) -> str:
    """Recursively peel type ascriptions, `_root_.`, parentheses, and generalized `show ... from`."""
    cur = expr.strip()
    while True:
        prev = cur
        if cur.startswith("_root_."):
            cur = cur[len("_root_.") :].strip()
        cur = _strip_outer_parens(cur)
        cur = _strip_show_from(cur)
        # Peel trailing `: Prop` / `: (Prop : Type 0)` / `: Sort 0` at depth 0
        depth = 0
        colon_pos = -1
        for idx, ch in enumerate(cur):
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if (idx + 1 >= len(cur) or cur[idx + 1] != "=") and (idx == 0 or cur[idx - 1] != ":"):
                    colon_pos = idx
        if colon_pos >= 0:
            rhs_norm = _normalize_type_expr(cur[colon_pos + 1 :])
            if rhs_norm in ("Prop", "Sort 0"):
                cur = cur[:colon_pos].strip()
        if cur == prev:
            break
    return cur


def _split_depth0_ops(expr: str, ops: tuple[str, ...]) -> list[str]:
    """Split `expr` on depth-0 occurrences of any operator token in `ops`."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in "([{⦃":
            depth += 1
            i += 1
            continue
        if ch in ")]}⦄":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            matched_op = ""
            for op in ops:
                if expr.startswith(op, i):
                    matched_op = op
                    break
            if matched_op:
                parts.append(expr[start:i].strip())
                i += len(matched_op)
                start = i
                continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _find_depth0_comma(expr: str, start_idx: int = 0) -> int:
    depth = 0
    for idx in range(start_idx, len(expr)):
        ch = expr[idx]
        if ch in "([{⦃":
            depth += 1
        elif ch in ")]}⦄":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            return idx
    return -1


def _has_vacuous_domain_binder(text: str) -> bool:
    return bool(re.search(r":\s*(?:_root_\.)?(?:False|Empty|PEmpty|Fin\s+0)\b", text))


def _is_vacuous_prop(expr: str, depth: int = 0) -> bool:
    """Detect direct, composite (`∧`/`∨`), quantified (`∀`/`∃`), and empty-domain vacuous `Prop`s."""
    if depth > 32:
        return False
    cur = _normalize_prop_expr(expr)
    if not cur:
        return False
    if cur == "True":
        return True

    # Quantifiers `∀ ... , body` / `forall ... , body` / `∃ ... , body` / `exists ... , body`
    m_quant = re.match(r"^(∀|∃|(?:forall|exists)\b)", cur)
    if m_quant:
        comma_pos = _find_depth0_comma(cur, m_quant.end())
        if comma_pos >= 0:
            binders = cur[m_quant.end() : comma_pos]
            body = cur[comma_pos + 1 :].strip()
            if m_quant.group(1) in ("∀", "forall") and _has_vacuous_domain_binder(binders):
                return True
            if _is_vacuous_prop(body, depth + 1):
                return True

    # Implication / function arrow `A → B` / `A -> B`
    arrow_parts = _split_depth0_ops(cur, ("→", "->"))
    if len(arrow_parts) >= 2:
        for prem in arrow_parts[:-1]:
            pnorm = _normalize_prop_expr(prem)
            if pnorm in ("False", "Empty", "PEmpty", "Fin 0") or _has_vacuous_domain_binder(prem):
                return True
        if _is_vacuous_prop(arrow_parts[-1], depth + 1):
            return True

    # Disjunction `A ∨ B` / `A \/ B`: vacuous if ANY disjunct is vacuous
    or_parts = _split_depth0_ops(cur, ("∨", "\\/"))
    if len(or_parts) >= 2:
        if any(_is_vacuous_prop(part, depth + 1) for part in or_parts):
            return True

    # Conjunction `A ∧ B` / `A /\ B`: reject any vacuous `True` component
    and_parts = _split_depth0_ops(cur, ("∧", "/\\"))
    if len(and_parts) >= 2:
        if any(_is_vacuous_prop(part, depth + 1) for part in and_parts):
            return True

    # Prefix `And` / `Or` / `Exists` with explicit `True` component
    m_prefix = re.match(r"^(?:_root_\.)?(And|Or)\s+(.*)$", cur, flags=re.DOTALL)
    if m_prefix:
        rest = m_prefix.group(2).strip()
        if re.search(r"\bTrue\b", rest):
            # Tokenize depth-0 top-level arguments
            args_toks: list[str] = []
            d = 0
            tok_start = -1
            for idx, ch in enumerate(rest):
                if ch in "([{⦃":
                    if d == 0 and tok_start < 0:
                        tok_start = idx
                    d += 1
                elif ch in ")]}⦄":
                    d = max(0, d - 1)
                elif ch.isspace() and d == 0:
                    if tok_start >= 0:
                        args_toks.append(rest[tok_start:idx])
                        tok_start = -1
                else:
                    if d == 0 and tok_start < 0:
                        tok_start = idx
            if tok_start >= 0:
                args_toks.append(rest[tok_start:])
            if any(_is_vacuous_prop(arg, depth + 1) for arg in args_toks):
                return True

    return False


def _extract_theorem_signature_spans(cleaned_src: str) -> list[tuple[str, str]]:
    """Return `(theorem_name, signature_text)` for every `theorem` declaration (including indented)."""
    spans: list[tuple[str, str]] = []
    pat = re.compile(r"(?m)^[ \t]*theorem\s+([A-Za-z_][A-Za-z0-9_'.]*)")
    matches = list(pat.finditer(cleaned_src))
    all_thm_tokens = re.findall(r"\btheorem\b", cleaned_src)
    require(
        len(all_thm_tokens) == len(matches),
        "LEAN_NON_LEADING_DECL",
        f"Non-leading or malformed `theorem` keyword detected ({len(all_thm_tokens)} tokens vs {len(matches)} leading declarations)",
    )
    for idx, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_src)
        chunk = cleaned_src[start:end]
        # Scan to depth-0 `:=` or `| ` (pattern-matching theorem)
        depth = 0
        sig_end = len(chunk)
        i = 0
        while i < len(chunk):
            ch = chunk[i]
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth = max(0, depth - 1)
            elif depth == 0:
                if chunk.startswith(":=", i):
                    sig_end = i
                    break
                if ch == "\n" and i + 1 < len(chunk):
                    rest = chunk[i + 1 :].lstrip(" \t")
                    if rest.startswith("| "):
                        sig_end = i
                        break
            i += 1
        spans.append((name, chunk[:sig_end]))
    return spans


def _audit_lean_file_static(rel: str, raw_src: str) -> dict[str, Any]:
    require("\r" not in raw_src, "CRLF_FORBIDDEN", f"CR byte in {rel}")
    for ch in raw_src:
        require(ord(ch) not in (0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0xFEFF, 0x034F, 0x2800), "LEAN_HIDDEN_UNICODE", f"Hidden unicode in {rel}")
        require(ch not in ("«", "»"), "LEAN_FRENCH_QUOTES", f"Guillemet identifier forbidden in {rel}")

    cleaned = lex_clean_lean_source(raw_src, mask_literals=True)

    # Check top-level imports appear only before declarations and only import GLGaugeTheory.* or Init.*
    seen_non_import = False
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("import "):
            require(not seen_non_import, "LEAN_MIDFILE_IMPORT", f"Mid-file import in {rel}:{lineno}")
            imp_target = stripped[len("import ") :].strip()
            require(
                imp_target == "GLGaugeTheory"
                or imp_target.startswith("GLGaugeTheory.")
                or imp_target == "Init"
                or imp_target.startswith("Init."),
                "LEAN_NON_INIT_IMPORT",
                f"Forbidden import {imp_target!r} in {rel}:{lineno}",
            )
            require(not imp_target.startswith("Lean"), "LEAN_FORBIDDEN_TOKEN", f"import Lean forbidden in {rel}:{lineno}")
        else:
            seen_non_import = True

    # Ban `#eval`, `#check`, `#reduce`, `#synth`, `Grind.BVDecide`, `decide (config :=`, `@[`, `; theorem`
    require("#eval" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"#eval forbidden in {rel}")
    require("#check" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"#check forbidden in {rel}")
    require("#reduce" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"#reduce forbidden in {rel}")
    require("#synth" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"#synth forbidden in {rel}")
    require("Grind.BVDecide" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Grind.BVDecide forbidden in {rel}")
    require(not re.search(r"\bdecide\s*\(\s*config\s*:=", cleaned), "LEAN_FORBIDDEN_TOKEN", f"decide(config:=...) forbidden in {rel}")
    require("@[" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Attribute @[...] forbidden in {rel}")
    require(not re.search(r";\s*(?:theorem|def|abbrev|structure|inductive)\b", cleaned), "LEAN_SEMICOLON_DECL", f"Semicolon-chained decl in {rel}")

    # Token scan for all banned Lean keywords (including command prefixes open/partial/scoped/local/mutual)
    for tok_match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_']*\b", cleaned):
        tok = tok_match.group(0)
        require(tok not in FORBIDDEN_LEAN_TOKENS, "LEAN_FORBIDDEN_TOKEN", f"Forbidden token {tok!r} in {rel}")

    # Restrict `where` strictly to `structure ... where` and structure-literal `def ... : ... where` headers (no `:=`, no aux clauses)
    where_header_pat = re.compile(r"^(?:structure|def)\s+[A-Za-z_][A-Za-z0-9_'.]*(?:\s+.*)?\s+where$")
    decl_keywords = frozenset({"structure", "inductive", "def", "abbrev", "theorem"})
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if re.search(r"\bwhere\b", s):
            require(
                where_header_pat.match(s) is not None and ":=" not in s and len(re.findall(r"\bwhere\b", s)) == 1,
                "LEAN_FORBIDDEN_WHERE",
                f"Forbidden auxiliary or clause `where` in {rel}:{lineno}: {s!r}",
            )
        line_toks = re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", s)
        for idx, tok in enumerate(line_toks):
            if tok in decl_keywords:
                require(
                    idx == 0,
                    "LEAN_NON_LEADING_DECL",
                    f"Non-leading declaration keyword {tok!r} in {rel}:{lineno}",
                )

    # Check every theorem signature has NO `let`/`have`/`suffices`/`open` and is non-vacuous
    thm_spans = _extract_theorem_signature_spans(cleaned)
    for tname, sig in thm_spans:
        for bad_kw in ("let", "letI", "have", "haveI", "suffices", "open"):
            if re.search(rf"\b{bad_kw}\b", sig):
                raise VerificationError(
                    "FAIL_TYPE_SIG_LOCAL_BINDING",
                    f"Local binding keyword {bad_kw!r} in theorem signature {tname} ({rel})",
                )
        # Locate the FIRST depth-0 single `:` separating parameter binders from the return type
        depth = 0
        first_colon = -1
        for idx, ch in enumerate(sig):
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if (idx + 1 >= len(sig) or sig[idx + 1] != "=") and (idx == 0 or sig[idx - 1] != ":"):
                    first_colon = idx
                    break
        require(first_colon >= 0, "LEAN_THEOREM_NO_TYPE", f"Missing return type colon in theorem {tname} ({rel})")
        param_prefix = sig[:first_colon]
        ret_type_raw = sig[first_colon + 1 :]
        require(
            not _has_vacuous_domain_binder(param_prefix),
            "LEAN_VACUOUS_TRUE_THEOREM",
            f"Vacuous empty-domain binder in theorem {tname} ({rel})",
        )
        require(
            not _is_vacuous_prop(ret_type_raw),
            "LEAN_VACUOUS_TRUE_THEOREM",
            f"Vacuous True/composite theorem {tname} in {rel}",
        )

    # Extract declarations using a full nested namespace/section stack (supports indented decls)
    decls: list[str] = []
    thm_names: list[str] = []
    if rel in LEAN_LIBRARY_MODULE_FILES:
        scope_stack: list[tuple[str, list[str]]] = []
        decl_pat = re.compile(r"^(structure|inductive|def|abbrev|theorem)\s+([A-Za-z_][A-Za-z0-9_'.]*)")
        for line in cleaned.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("namespace "):
                ns_parts = [p for p in s[len("namespace ") :].strip().split(".") if p]
                scope_stack.append(("namespace", ns_parts))
                continue
            if s == "section" or s.startswith("section "):
                sec_name = s[len("section") :].strip()
                sec_parts = [p for p in sec_name.split(".") if p] if sec_name else []
                scope_stack.append(("section", sec_parts))
                continue
            if s == "end" or s.startswith("end "):
                end_name = s[len("end") :].strip()
                if not end_name:
                    if scope_stack:
                        scope_stack.pop()
                else:
                    end_parts = [p for p in end_name.split(".") if p]
                    while scope_stack and end_parts:
                        kind, top_parts = scope_stack[-1]
                        if top_parts == end_parts:
                            scope_stack.pop()
                            end_parts = []
                        elif len(top_parts) > len(end_parts) and top_parts[-len(end_parts) :] == end_parts:
                            scope_stack[-1] = (kind, top_parts[: -len(end_parts)])
                            end_parts = []
                        elif len(end_parts) > len(top_parts) and top_parts and end_parts[-len(top_parts) :] == top_parts:
                            scope_stack.pop()
                            end_parts = end_parts[: -len(top_parts)]
                        else:
                            scope_stack.pop()
                continue
            m = decl_pat.match(s)
            if m:
                kind, name = m.group(1), m.group(2)
                ns_prefix = ".".join(p for skind, parts in scope_stack if skind == "namespace" for p in parts)
                full = f"{ns_prefix}.{name}" if ns_prefix else name
                decls.append(full)
                if kind == "theorem":
                    thm_names.append(full)
            else:
                first_tok_m = re.match(r"^([A-Za-z_][A-Za-z0-9_']*)\b", s)
                if first_tok_m and first_tok_m.group(1) in decl_keywords:
                    raise VerificationError("LEAN_MALFORMED_DECL", f"Malformed declaration header in {rel}: {s!r}")
    return {
        "rel": rel,
        "decl_count": len(decls),
        "theorem_count": len(thm_names),
        "decls": decls,
        "theorems": thm_names,
    }


def _parse_lakefile_toml_strict(raw: str) -> dict[str, Any]:
    """Minimal strict parser, section-scoped key whitelist, and exact value audit for lakefile.toml."""
    require("\r" not in raw, "CRLF_FORBIDDEN", "CR found in lakefile.toml")
    top_allowed = frozenset({"name", "version", "license", "defaultTargets"})
    lib_allowed = frozenset({"name", "globs"})
    keys_seen: list[str] = []
    top_vals: dict[str, Any] = {}
    lib_vals: dict[str, Any] = {}
    lean_lib_count = 0
    in_lean_lib = False
    for lineno, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s == "[[lean_lib]]":
            lean_lib_count += 1
            require(lean_lib_count == 1, "LAKEFILE_DUP_LIB", f"Duplicate [[lean_lib]] section at line {lineno}")
            in_lean_lib = True
            keys_seen.append("lean_lib")
            continue
        require(not s.startswith("["), "LAKEFILE_FORBIDDEN_KEY", f"Unexpected TOML section {s!r} at line {lineno}")
        require("=" in s, "LAKEFILE_SYNTAX_ERROR", f"Invalid line {lineno} in lakefile.toml")
        k, v = [part.strip() for part in s.split("=", 1)]
        require(k in ALLOWED_LAKEFILE_KEYS, "LAKEFILE_FORBIDDEN_KEY", f"Forbidden lakefile.toml key {k!r}")
        if not in_lean_lib:
            require(k in top_allowed, "LAKEFILE_FORBIDDEN_KEY", f"Section-misplaced top-level key {k!r} at line {lineno}")
            require(k not in top_vals, "LAKEFILE_DUPLICATE_KEY", f"Duplicate top-level key {k!r} at line {lineno}")
        else:
            require(k in lib_allowed, "LAKEFILE_FORBIDDEN_KEY", f"Section-misplaced [[lean_lib]] key {k!r} at line {lineno}")
            require(k not in lib_vals, "LAKEFILE_DUPLICATE_KEY", f"Duplicate [[lean_lib]] key {k!r} at line {lineno}")
        parsed_v = parse_json_strict(v)
        keys_seen.append(k)
        if not in_lean_lib:
            top_vals[k] = parsed_v
        else:
            lib_vals[k] = parsed_v

    require(lean_lib_count == 1, "LAKEFILE_MISSING_LIB", "Missing [[lean_lib]] section")
    name_val = top_vals["name"] if "name" in top_vals else None
    version_val = top_vals["version"] if "version" in top_vals else None
    license_val = top_vals["license"] if "license" in top_vals else None
    default_targets = top_vals["defaultTargets"] if "defaultTargets" in top_vals else None
    lib_name = lib_vals["name"] if "name" in lib_vals else None
    lib_globs = lib_vals["globs"] if "globs" in lib_vals else None

    require(type(name_val) is str and name_val == "GLGaugeTheory", "LAKEFILE_BAD_NAME", f"Unexpected lakefile name: {name_val!r}")
    require(
        type(version_val) is str and re.match(r"^\d+\.\d+\.\d+$", version_val) is not None,
        "LAKEFILE_BAD_VERSION",
        f"Unexpected lakefile version: {version_val!r}",
    )
    require(
        type(license_val) is str and license_val == "Apache-2.0",
        "LAKEFILE_BAD_LICENSE",
        f"Missing or unexpected lakefile license: {license_val!r}",
    )
    require(
        isinstance(default_targets, list)
        and len(default_targets) == 1
        and type(default_targets[0]) is str
        and default_targets[0] == "GLGaugeTheory",
        "LAKEFILE_BAD_DEFAULT_TARGETS",
        f"Unexpected defaultTargets: {default_targets!r}",
    )
    require(
        type(lib_name) is str and lib_name == "GLGaugeTheory",
        "LAKEFILE_BAD_LIB_NAME",
        f"Unexpected [[lean_lib]] name: {lib_name!r}",
    )
    require(
        isinstance(lib_globs, list)
        and len(lib_globs) == 2
        and all(type(g) is str for g in lib_globs)
        and lib_globs == ["GLGaugeTheory", "GLGaugeTheory.*"],
        "LAKEFILE_BAD_GLOBS",
        f"Unexpected [[lean_lib]] globs: {lib_globs!r}",
    )
    return {
        "name": name_val,
        "version": version_val,
        "keys": sorted(set(keys_seen)),
        "license": license_val,
    }


def static_audit_lean_tree(lean_dir: Path) -> dict[str, Any]:
    toolchain = read_lf_utf8(lean_dir.joinpath("lean-toolchain")).strip()
    require(toolchain == EXPECTED_TOOLCHAIN, "LEAN_TOOLCHAIN_MISMATCH", f"Expected {EXPECTED_TOOLCHAIN}, got {toolchain!r}")

    lakefile_info = _parse_lakefile_toml_strict(read_lf_utf8(lean_dir.joinpath("lakefile.toml")))

    manifest = parse_json_strict(read_lf_utf8(lean_dir.joinpath("lake-manifest.json")))
    require(isinstance(manifest, dict), "LAKE_MANIFEST_NOT_DICT", "lake-manifest.json must be object")
    require("packages" in manifest and isinstance(manifest["packages"], list), "LAKE_MANIFEST_NO_PACKAGES", "Missing packages list")
    require(len(manifest["packages"]) == 0, "LAKE_MANIFEST_PACKAGES_NONEMPTY", f"Non-empty packages: {manifest['packages']!r}")

    # Verify exact set of .lean files present
    found_lean: list[str] = []
    for root, dirs, files in os.walk(lean_dir, followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "SYMLINK_IN_TREE", f"Symlink dir in lean/: {dp}")
            require(d != ".lake", "LAKE_DIR_PRESENT", f"Build artifact dir .lake present: {dp}")
        for fn in files:
            fp = root_p.joinpath(fn)
            require(not fp.is_symlink(), "SYMLINK_IN_TREE", f"Symlink file in lean/: {fp}")
            if fn.endswith(".lean"):
                found_lean.append(fp.relative_to(lean_dir).as_posix())
    require(sorted(found_lean) == sorted(EXPECTED_LEAN_FILES), "LEAN_FILE_SET_MISMATCH", f"Expected {sorted(EXPECTED_LEAN_FILES)}, got {sorted(found_lean)}")

    all_decls: list[str] = []
    all_theorems: list[str] = []
    per_module_counts: dict[str, dict[str, int]] = {}
    for rel in EXPECTED_LEAN_FILES:
        src = read_lf_utf8(lean_dir.joinpath(rel))
        info = _audit_lean_file_static(rel, src)
        if rel in LEAN_LIBRARY_MODULE_FILES:
            per_module_counts[rel] = {
                "decl_count": info["decl_count"],
                "theorem_count": info["theorem_count"],
            }
            all_decls.extend(info["decls"])
            all_theorems.extend(info["theorems"])

    # Unique declarations check
    require(len(all_decls) == len(set(all_decls)), "LEAN_DUPLICATE_DECL", "Duplicate declaration name found")

    # Verify all required core theorems exist
    thm_set = set(all_theorems)
    missing_core = [t for t in EXPECTED_CORE_THEOREMS if t not in thm_set]
    require(len(missing_core) == 0, "LEAN_MISSING_CORE_THEOREMS", f"Missing core theorems: {missing_core}")

    # Verify exact 1-to-1 decl coverage in VerifyAxioms.lean
    va_cleaned = lex_clean_lean_source(read_lf_utf8(lean_dir.joinpath("VerifyAxioms.lean")), mask_literals=True)
    va_decls: list[str] = []
    va_pat = re.compile(r"^#print\s+axioms\s+([A-Za-z_][A-Za-z0-9_'.]*)\s*$")
    for line in va_cleaned.splitlines():
        s = line.strip()
        if not s or s.startswith("import "):
            continue
        m = va_pat.match(s)
        require(m is not None, "VERIFY_AXIOMS_UNEXPECTED_LINE", f"Unexpected line in VerifyAxioms.lean: {s!r}")
        va_decls.append(m.group(1))
    require(len(va_decls) == len(set(va_decls)), "VERIFY_AXIOMS_DUPLICATE_DECL", "Duplicate #print axioms entry")
    require(set(va_decls) == set(all_decls), "VERIFY_AXIOMS_DECL_MISMATCH",
            f"VerifyAxioms count={len(va_decls)} vs source decls={len(all_decls)}")

    return {
        "toolchain": toolchain,
        "lakefile": lakefile_info,
        "manifest_packages_count": len(manifest["packages"]),
        "lean_files_count": len(found_lean),
        "total_explicit_decls": len(all_decls),
        "total_theorems": len(all_theorems),
        "core_theorems_verified_count": len(EXPECTED_CORE_THEOREMS),
        "per_module_counts": per_module_counts,
        "public_decls": all_decls,
    }


# ==========================================================================
# Section 4: Live Isolated /tmp Lean 4.36.0 Build & Axiom Audit
# ==========================================================================

_COMPILER_INTERNAL_TAIL_RE = re.compile(
    r"^(?:_f|_proof_\d+(?:_\d+)?|_sizeOf_\d+|_sizeOf_inst|_sparseCasesOn_\d+(?:\.else_eq)?|_sunfold|_unsafe_rec|match_\d+(?:_\d+)?|mk\._flat_ctor)$"
)
_PRIVATE_MATCH_TAIL_RE = re.compile(r"^match_\d+(?:_\d+)?\.(?:eq_\d+|splitter)$")
_STRUCT_AUX_TAILS = frozenset({"noConfusionType", "ctorIdx", "mk.inj", "mk.injEq", "mk.sizeOf_spec", "mk._flat_ctor"})

_FULL_ENV_AUDIT_LEAN_SRC = (
    "import Lean\n"
    "import GLGaugeTheory\n"
    "open Lean\n"
    "#eval show CoreM Unit from do\n"
    "  let env ← getEnv\n"
    "  let mods := env.header.moduleNames\n"
    "  let mdata := env.header.moduleData\n"
    "  for i in [:mods.size] do\n"
    "    let mname := mods[i]!\n"
    '    if mname.toString == "GLGaugeTheory" || mname.toString.startsWith "GLGaugeTheory." then\n'
    "      let md := mdata[i]!\n"
    "      for cname in md.constNames do\n"
    "        let axs ← Lean.collectAxioms cname\n"
    '        let axCsv := String.intercalate "," (axs.toList.map (·.toString))\n'
    "        let kind := match env.find? cname with\n"
    '          | some (.axiomInfo _) => "axiom"\n'
    '          | some (.defnInfo _) => "defn"\n'
    '          | some (.thmInfo _) => "thm"\n'
    '          | some (.opaqueInfo _) => "opaque"\n'
    '          | some (.quotInfo _) => "quot"\n'
    '          | some (.inductInfo _) => "induct"\n'
    '          | some (.ctorInfo _) => "ctor"\n'
    '          | some (.recInfo _) => "rec"\n'
    '          | none => "none"\n'
    '        IO.println s!"ENVCONST|{cname}|{kind}|{env.isConstructor cname}|{env.isProjectionFn cname}|{isAuxRecursor env cname}|{isNoConfusion env cname}|{cname.isInternalDetail}|{Meta.isMatcherCore env cname}|{axCsv}"\n'
)


def _longest_strict_owner_in(name: str, pub_set: set[str]) -> str | None:
    toks = name.split(".")
    for k in range(len(toks) - 1, 0, -1):
        cand = ".".join(toks[:k])
        if cand in pub_set:
            return cand
    return None


def _is_accounted_env_const(
    cname: str,
    kind: str,
    is_ctor: bool,
    is_proj: bool,
    is_auxrec: bool,
    is_noconf: bool,
    is_internal: bool,
    is_matcher: bool,
    pub_set: set[str],
) -> bool:
    if cname in pub_set:
        return True
    if cname.startswith("_private."):
        parts = cname.split(".0.", 1)
        if len(parts) != 2 or not parts[0].startswith("_private.GLGaugeTheory"):
            return False
        inner = parts[1]
        owner = _longest_strict_owner_in(inner, pub_set)
        if owner is None:
            return False
        tail = inner[len(owner) + 1 :]
        return _PRIVATE_MATCH_TAIL_RE.match(tail) is not None
    owner = _longest_strict_owner_in(cname, pub_set)
    if owner is None:
        return False
    tail = cname[len(owner) + 1 :]
    if is_ctor or is_proj or kind == "rec" or is_auxrec or is_noconf:
        return True
    if tail in _STRUCT_AUX_TAILS or tail == "eq_def":
        return True
    if (is_internal or is_matcher) and _COMPILER_INTERNAL_TAIL_RE.match(tail) is not None:
        return True
    return False


def run_live_lean_verification(lean_dir: Path, public_decls: list[str]) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="arm4_gl_gauge_lean_"))
    failed = True
    try:
        _copy_regular_tree_to_tmp(lean_dir, tmp_dir)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            res_build = subprocess.run(
                ["lake", "build"],
                cwd=str(tmp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=180,
                check=False,
            )
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            raise VerificationError("LIVE_LEAN_BUILD_ERROR", f"lake build failed to execute: {exc}") from exc
        require(res_build.returncode == 0, "LIVE_LEAN_BUILD_FAIL",
                f"lake build RC={res_build.returncode}: {(res_build.stderr or res_build.stdout)[-400:]}")

        try:
            res_ax = subprocess.run(
                ["lake", "env", "lean", "VerifyAxioms.lean"],
                cwd=str(tmp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=180,
                check=False,
            )
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            raise VerificationError("LIVE_LEAN_AXIOM_ERROR", f"VerifyAxioms execution failed: {exc}") from exc
        require(res_ax.returncode == 0, "LIVE_LEAN_AXIOM_FAIL",
                f"VerifyAxioms RC={res_ax.returncode}: {(res_ax.stderr or res_ax.stdout)[-400:]}")

        combined = (res_ax.stdout + "\n" + res_ax.stderr).splitlines()
        parsed_decls: dict[str, list[str]] = {}
        re_zero = re.compile(r"^'([A-Za-z_][A-Za-z0-9_'.]*)' does not depend on any axioms$")
        re_some = re.compile(r"^'([A-Za-z_][A-Za-z0-9_'.]*)' depends on axioms: \[(.*)\]$")
        for raw_line in combined:
            line = raw_line.strip()
            if not line:
                continue
            m0 = re_zero.match(line)
            if m0:
                decl = m0.group(1)
                require(decl not in parsed_decls, "LIVE_LEAN_DUP_OUTPUT", f"Duplicate axiom line for {decl}")
                parsed_decls[decl] = []
                continue
            m1 = re_some.match(line)
            if m1:
                decl = m1.group(1)
                require(decl not in parsed_decls, "LIVE_LEAN_DUP_OUTPUT", f"Duplicate axiom line for {decl}")
                axs = [a.strip() for a in m1.group(2).split(",") if a.strip()]
                parsed_decls[decl] = axs
                continue
            raise VerificationError("LIVE_LEAN_UNEXPECTED_OUTPUT", f"Unexpected VerifyAxioms line: {line!r}")

        pub_set = set(public_decls)
        require(set(parsed_decls.keys()) == pub_set, "LIVE_LEAN_DECL_MISMATCH",
                f"Audited {len(parsed_decls)} vs expected {len(public_decls)}")

        zero_ax = 0
        propext_only = 0
        quot_only = 0
        propext_quot = 0
        classical_choice_count = 0
        sorry_ax_count = 0
        reduce_bool_or_compiler_count = 0
        forbidden_hits: list[str] = []
        for decl, axs in parsed_decls.items():
            ax_set = set(axs)
            if "Classical.choice" in ax_set:
                classical_choice_count += 1
            if "sorryAx" in ax_set:
                sorry_ax_count += 1
            if any(a in ("Lean.ofReduceBool", "Lean.ofReduceNat", "Lean.trustCompiler") for a in ax_set):
                reduce_bool_or_compiler_count += 1
            if not ax_set <= PERMITTED_AXIOMS:
                forbidden_hits.append(f"{decl}:{sorted(ax_set)}")
            elif len(ax_set) == 0:
                zero_ax += 1
            elif ax_set == {"propext"}:
                propext_only += 1
            elif ax_set == {"Quot.sound"}:
                quot_only += 1
            else:
                propext_quot += 1

        require(
            len(forbidden_hits) == 0
            and classical_choice_count == 0
            and sorry_ax_count == 0
            and reduce_bool_or_compiler_count == 0,
            "LIVE_LEAN_FORBIDDEN_AXIOM",
            f"Forbidden axioms detected: {forbidden_hits[:5]}",
        )

        # Full compiled-environment audit via Lean.collectAxioms across EVERY constant in GLGaugeTheory* modules
        try:
            res_env = subprocess.run(
                ["lake", "env", "lean", "--stdin"],
                input=_FULL_ENV_AUDIT_LEAN_SRC,
                cwd=str(tmp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=180,
                check=False,
            )
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            raise VerificationError("LIVE_LEAN_FULL_ENV_ERROR", f"Full-env Lean audit failed to execute: {exc}") from exc
        require(
            res_env.returncode == 0,
            "LIVE_LEAN_FULL_ENV_FAIL",
            f"Full-env Lean audit RC={res_env.returncode}: {(res_env.stderr or res_env.stdout)[-400:]}",
        )

        env_consts: set[str] = set()
        unaudited_consts: list[str] = []
        env_forbidden_kinds: list[str] = []
        env_forbidden_axioms: list[str] = []
        for raw_line in res_env.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            require(line.startswith("ENVCONST|"), "LIVE_LEAN_FULL_ENV_PARSE", f"Unexpected env-audit line: {line!r}")
            parts = line.split("|")
            require(len(parts) == 10, "LIVE_LEAN_FULL_ENV_PARSE", f"Malformed env-audit record: {line!r}")
            _, cname, kind, s_ctor, s_proj, s_auxrec, s_noconf, s_internal, s_matcher, ax_csv = parts
            require(cname not in env_consts, "LIVE_LEAN_FULL_ENV_DUP", f"Duplicate env constant: {cname}")
            env_consts.add(cname)
            if kind in ("axiom", "opaque", "none"):
                env_forbidden_kinds.append(f"{cname}:{kind}")
            env_axs = {a for a in ax_csv.split(",") if a}
            if not env_axs <= PERMITTED_AXIOMS:
                env_forbidden_axioms.append(f"{cname}:{sorted(env_axs)}")
            if not _is_accounted_env_const(
                cname,
                kind,
                s_ctor == "true",
                s_proj == "true",
                s_auxrec == "true",
                s_noconf == "true",
                s_internal == "true",
                s_matcher == "true",
                pub_set,
            ):
                unaudited_consts.append(cname)

        require(len(env_consts) >= len(pub_set), "LIVE_LEAN_FULL_ENV_EMPTY", f"Too few env constants: {len(env_consts)}")
        missing_in_env = sorted(pub_set - env_consts)
        require(len(missing_in_env) == 0, "LIVE_LEAN_MISSING_ENV_DECL", f"Missing decls in compiled env: {missing_in_env[:5]}")
        require(len(env_forbidden_kinds) == 0, "LIVE_LEAN_FULL_ENV_FORBIDDEN_KIND", f"Forbidden constant kinds: {env_forbidden_kinds[:5]}")
        require(len(env_forbidden_axioms) == 0, "LIVE_LEAN_FULL_ENV_FORBIDDEN_AXIOM", f"Forbidden env axioms: {env_forbidden_axioms[:5]}")
        require(len(unaudited_consts) == 0, "LIVE_LEAN_UNAUDITED_ENV_CONST", f"Unaudited compiled constants: {sorted(unaudited_consts)[:5]}")

        failed = False
        return {
            "lake_build_rc": res_build.returncode,
            "verify_axioms_rc": res_ax.returncode,
            "audited_decls": len(parsed_decls),
            "zero_axiom_decls": zero_ax,
            "propext_only_decls": propext_only,
            "quot_sound_only_decls": quot_only,
            "propext_and_quot_sound_decls": propext_quot,
            "classical_choice_count": classical_choice_count,
            "sorry_ax_count": sorry_ax_count,
            "reduce_bool_or_compiler_count": reduce_bool_or_compiler_count,
            "full_env_constants_audited": len(env_consts),
            "full_env_unaudited_decls": len(unaudited_consts),
            "full_env_forbidden_axioms": len(env_forbidden_axioms),
        }
    finally:
        _remove_tmp_tree(tmp_dir, ignore_os_errors=failed)


# ==========================================================================
# Section 5: Independent Exact-Q (Fraction/Int, 0-Float) Mathematical Oracle
# ==========================================================================

def _q(num: int, den: int = 1) -> Fraction:
    require(_is_strict_int(num) and _is_strict_int(den) and den != 0, "BAD_FRACTION_ARGS", "Exact int args required")
    return Fraction(num, den)


def q_div(a: Fraction, b: Fraction) -> Fraction:
    require(type(a) is Fraction and type(b) is Fraction and b != 0, "BAD_Q_DIV", "Exact nonzero Fraction operands required")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def q_mat_transpose(A: list[list[Fraction]]) -> list[list[Fraction]]:
    rows = len(A)
    cols = len(A[0])
    return [[A[r][c] for r in range(rows)] for c in range(cols)]


def q_mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    d = len(A[0])
    n = len(B[0])
    return [
        [sum((A[i][k] * B[k][j] for k in range(d)), _q(0)) for j in range(n)]
        for i in range(m)
    ]


def q_mat_sub(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def q_mat_scale(s: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[s * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def q_mat_vec(A: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [sum((A[i][j] * x[j] for j in range(len(x))), _q(0)) for i in range(len(A))]


def q_frob_sq(M: list[list[Fraction]]) -> Fraction:
    return sum((M[i][j] * M[i][j] for i in range(len(M)) for j in range(len(M[0]))), _q(0))


def q_sq_norm(v: list[Fraction]) -> Fraction:
    return sum((x * x for x in v), _q(0))


def q_mat_inv(M: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(M)
    aug = [[M[i][j] for j in range(n)] + [_q(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        require(piv >= 0, "SINGULAR_MATRIX", "Matrix is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [q_div(val, pv) for val in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def q_mat_rank(M: list[list[Fraction]]) -> int:
    rows = len(M)
    cols = len(M[0])
    A = [[M[i][j] for j in range(cols)] for i in range(rows)]
    rank = 0
    for c in range(cols):
        piv = -1
        for r in range(rank, rows):
            if A[r][c] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != rank:
            A[rank], A[piv] = A[piv], A[rank]
        pv = A[rank][c]
        for r in range(rank + 1, rows):
            if A[r][c] != 0:
                fac = q_div(A[r][c], pv)
                for k in range(c, cols):
                    A[r][k] = A[r][k] - fac * A[rank][k]
        rank += 1
    return rank


def verify_gl_gauge_oracle() -> dict[str, Any]:
    """Exact Fraction verification of BilinearGLGaugeObstruction theorems and witnesses."""
    # 1. General non-diagonal 3x3 GL(3) dual invariance
    W = [[_q(1), _q(2), _q(-1)], [_q(0), _q(3), _q(2)], [_q(-2), _q(1), _q(4)]]
    Wp = [[_q(2), _q(-1), _q(1)], [_q(1), _q(0), _q(3)], [_q(3), _q(2), _q(-2)]]
    A3 = [[_q(2), _q(1), _q(0)], [_q(1), _q(3), _q(1)], [_q(0), _q(1), _q(2)]]
    A3_inv = q_mat_inv(A3)
    M_orig = q_mat_mul(W, q_mat_transpose(Wp))
    M_gauged = q_mat_mul(q_mat_mul(W, A3), q_mat_transpose(q_mat_mul(Wp, q_mat_transpose(A3_inv))))
    gl3_err = q_frob_sq(q_mat_sub(M_gauged, M_orig))
    require(gl3_err == 0, "ORACLE_GL3_INVARIANCE_FAIL", f"GL(3) error={gl3_err}")

    # 2. Exact 2x2 witness A = diag(4, 1) Procrustes lower bound vs whitened quotient
    W1 = [[_q(1), _q(0)], [_q(0), _q(1)]]
    A2 = [[_q(4), _q(0)], [_q(0), _q(1)]]
    A2_inv = [[_q(1, 4), _q(0)], [_q(0), _q(1)]]
    W2 = q_mat_mul(W1, A2)
    W2p = q_mat_mul(W1, q_mat_transpose(A2_inv))
    M1 = q_mat_mul(W1, q_mat_transpose(W1))
    M2 = q_mat_mul(W2, q_mat_transpose(W2p))
    require(q_frob_sq(q_mat_sub(M2, M1)) == 0, "ORACLE_GL2_INVARIANCE_FAIL", "GL(2) witness mismatch")

    oblique_err = q_frob_sq(q_mat_sub(q_mat_mul(W2, A2_inv), W1))
    require(oblique_err == 0, "ORACLE_OBLIQUE_RECOVERY_FAIL", f"Oblique error={oblique_err}")

    # Check exact Procrustes lower bound 2 * ||s R - A||_F^2 >= 9 over rational O(2) grid
    # Rational rotations via stereo parameterization t in {-3,-2,-1,-1/2,0,1/2,1,2,3} + reflections
    t_grid = [_q(-3), _q(-2), _q(-1), _q(-1, 2), _q(0), _q(1, 2), _q(1), _q(2), _q(3)]
    s_grid = [_q(-5, 2), _q(-1), _q(0), _q(1), _q(2), _q(5, 2), _q(3), _q(4)]
    min_twice_frob: Fraction | None = None
    for t in t_grid:
        den = _q(1) + t * t
        c = q_div(_q(1) - t * t, den)
        sn = q_div(_q(2) * t, den)
        for sign in (1, -1):
            R = [[c, _q(-sign) * sn], [sn, _q(sign) * c]]
            # Verify exact orthogonality R^T R == I_2
            RtR = q_mat_mul(q_mat_transpose(R), R)
            require(q_frob_sq(q_mat_sub(RtR, W1)) == 0, "ORACLE_BAD_ORTH", "Non-orthogonal sample")
            for s in s_grid:
                val = _q(2) * q_frob_sq(q_mat_sub(q_mat_scale(s, R), A2))
                require(val >= _q(9), "ORACLE_PROCRUSTES_LB_VIOLATED", f"2*||sR-A||^2={val} < 9")
                if min_twice_frob is None or val < min_twice_frob:
                    min_twice_frob = val
    require(min_twice_frob == _q(9), "ORACLE_PROCRUSTES_TIGHTNESS_FAIL", f"Expected tight min 9, got {min_twice_frob}")

    # 3. Exact isotropic 1-NN (mKNN mechanism witness) vs readout-pullback separation witness
    p0 = [_q(0), _q(0)]
    p1 = [_q(1), _q(0)]
    p2 = [_q(0), _q(2)]
    d1_01 = q_sq_norm(q_mat_vec(q_mat_transpose(W1), [p0[i] - p1[i] for i in range(2)]))
    d1_02 = q_sq_norm(q_mat_vec(q_mat_transpose(W1), [p0[i] - p2[i] for i in range(2)]))
    d2_01 = q_sq_norm(q_mat_vec(q_mat_transpose(W2), [p0[i] - p1[i] for i in range(2)]))
    d2_02 = q_sq_norm(q_mat_vec(q_mat_transpose(W2), [p0[i] - p2[i] for i in range(2)]))
    require(d1_01 == _q(1) and d1_02 == _q(4) and d1_01 < d1_02, "ORACLE_NN_ORIG_FAIL", "Original 1-NN mismatch")
    require(d2_01 == _q(16) and d2_02 == _q(4) and d2_02 < d2_01, "ORACLE_NN_FLIP_FAIL", "Gauged 1-NN flip mismatch")

    # Readout-pullback invariance
    pb1_01 = q_sq_norm(q_mat_vec(q_mat_mul(W1, q_mat_transpose(W1)), [p0[i] - p1[i] for i in range(2)]))
    pb2_01 = q_sq_norm(q_mat_vec(q_mat_mul(W2p, q_mat_transpose(W2)), [p0[i] - p1[i] for i in range(2)]))
    pb1_02 = q_sq_norm(q_mat_vec(q_mat_mul(W1, q_mat_transpose(W1)), [p0[i] - p2[i] for i in range(2)]))
    pb2_02 = q_sq_norm(q_mat_vec(q_mat_mul(W2p, q_mat_transpose(W2)), [p0[i] - p2[i] for i in range(2)]))
    readout_pullback_preserved = bool(pb1_01 == pb2_01 and pb1_02 == pb2_02)
    require(readout_pullback_preserved, "ORACLE_PULLBACK_FAIL", "Readout pullback not invariant")

    # False-positive W3 = W1 * diag(1, -1)
    R_flip = [[_q(1), _q(0)], [_q(0), _q(-1)]]
    W3 = q_mat_mul(W1, R_flip)
    d3_01 = q_sq_norm(q_mat_vec(q_mat_transpose(W3), [p0[i] - p1[i] for i in range(2)]))
    d3_02 = q_sq_norm(q_mat_vec(q_mat_transpose(W3), [p0[i] - p2[i] for i in range(2)]))
    M3 = q_mat_mul(W3, q_mat_transpose(W1))
    readout_err_w3 = q_frob_sq(q_mat_sub(M3, M1))
    e1 = [_q(0), _q(1)]
    quad_e1 = sum((e1[i] * M3[i][j] * e1[j] for i in range(2) for j in range(2)), _q(0))
    require(d3_01 == d1_01 and d3_02 == d1_02, "ORACLE_W3_ISO_FAIL", "W3 isotropic distance changed")
    require(readout_err_w3 == _q(4) and quad_e1 == _q(-1), "ORACLE_W3_READOUT_FAIL", "W3 readout mismatch")

    return {
        "gl3_dual_readout_frob_sq_err": str(gl3_err),
        "gl2_oblique_quotient_frob_sq_err": str(oblique_err),
        "scaled_o2_procrustes_tight_min_2x_frob_sq": str(min_twice_frob),
        "o2_grid_samples_checked": len(t_grid) * 2 * len(s_grid),
        "iso_sq_dist_orig_p0_p1_vs_p2": [str(d1_01), str(d1_02)],
        "iso_sq_dist_gauged_p0_p1_vs_p2": [str(d2_01), str(d2_02)],
        "readout_pullback_preserved": readout_pullback_preserved,
        "false_positive_w3_readout_frob_sq_err": str(readout_err_w3),
        "false_positive_w3_indefinite_e1_form": str(quad_e1),
    }


def verify_hankel_rank_oracle() -> dict[str, Any]:
    """Exact Fraction verification of Vandermonde, Periodic, and Direct-Sum Hankel ranks."""
    # 3-mode exponential Hankel lambda = (1, 2, 3), w = (1, 1, 1)
    nodes3 = [_q(1), _q(2), _q(3)]
    H_exp3 = [
        [sum((nodes3[r] ** (i + j) for r in range(3)), _q(0)) for j in range(3)]
        for i in range(3)
    ]
    rank_exp3 = q_mat_rank(H_exp3)
    require(rank_exp3 == 3, "ORACLE_EXP3_RANK_FAIL", f"Expected rank 3, got {rank_exp3}")

    # 5-mode exponential Hankel lambda = (1, 2, 3, 4, 5)
    nodes5 = [_q(k) for k in range(1, 6)]
    H_exp5 = [
        [sum((nodes5[r] ** (i + j) for r in range(5)), _q(0)) for j in range(5)]
        for i in range(5)
    ]
    rank_exp5 = q_mat_rank(H_exp5)
    require(rank_exp5 == 5, "ORACLE_EXP5_RANK_FAIL", f"Expected rank 5, got {rank_exp5}")

    # Periodic mod-4 and mod-8 Hankel blocks + block-diagonal direct sum (rank 12)
    def make_periodic(P: int) -> list[list[Fraction]]:
        return [[_q(1 if (i + j) % P == 0 else 0) for j in range(P)] for i in range(P)]

    H_p4 = make_periodic(4)
    H_p8 = make_periodic(8)
    rank_p4 = q_mat_rank(H_p4)
    rank_p8 = q_mat_rank(H_p8)
    require(rank_p4 == 4 and rank_p8 == 8, "ORACLE_PERIODIC_RANK_FAIL", f"Got {rank_p4}, {rank_p8}")

    H_sum = [[_q(0) for _ in range(12)] for _ in range(12)]
    for i in range(4):
        for j in range(4):
            H_sum[i][j] = H_p4[i][j]
    for i in range(8):
        for j in range(8):
            H_sum[4 + i][4 + j] = H_p8[i][j]
    rank_sum = q_mat_rank(H_sum)
    require(rank_sum == 12, "ORACLE_DIRECT_SUM_RANK_FAIL", f"Expected rank 12, got {rank_sum}")

    return {
        "exp_hankel_3_rank": rank_exp3,
        "exp_hankel_5_rank": rank_exp5,
        "periodic_p4_rank": rank_p4,
        "periodic_p8_rank": rank_p8,
        "direct_sum_p4_oplus_p8_rank": rank_sum,
    }


def _walsh_char_int(d: int, s_mask: int, a_mask: int) -> int:
    parity = (s_mask & a_mask).bit_count() & 1
    return -1 if parity else 1


def verify_kronecker_walsh_oracle() -> dict[str, Any]:
    """Exact Fraction/Int verification of Fourier_4 x Walsh_d Orthogonality, Parseval, and Thm 5."""
    phi4 = [
        [1, 1, 1, 1],
        [1, 0, -1, 0],
        [0, 1, 0, -1],
        [1, -1, 1, -1],
    ]
    norm4 = [4, 2, 2, 4]
    d = 3
    m = 1 << d  # 8
    total_dim = 4 * m  # 32

    # 1. Exact orthogonality on all 32 x 32 mode pairs
    for k in range(4):
        for s in range(m):
            for l in range(4):
                for t in range(m):
                    inner = sum(
                        phi4[k][x] * _walsh_char_int(d, s, a) * phi4[l][x] * _walsh_char_int(d, t, a)
                        for x in range(4)
                        for a in range(m)
                    )
                    expected = (norm4[k] * m) if (k == l and s == t) else 0
                    require(inner == expected, "ORACLE_KRON_ORTH_FAIL", f"Mode ({k},{s}) vs ({l},{t}): {inner} != {expected}")

    # 2. Exact Parseval identity on an asymmetric 4 x 8 integer signal
    sig = [[(3 * x + 1) * (a + 2) - (x * x) + (5 if (a & 1) else -2) for a in range(m)] for x in range(4)]
    lhs_parseval = _q(0)
    for k in range(4):
        for s in range(m):
            coeff = sum(sig[x][a] * phi4[k][x] * _walsh_char_int(d, s, a) for x in range(4) for a in range(m))
            lhs_parseval += _q(coeff * coeff, norm4[k] * m)
    rhs_parseval = _q(sum(sig[x][a] * sig[x][a] for x in range(4) for a in range(m)))
    require(lhs_parseval == rhs_parseval, "ORACLE_KRON_PARSEVAL_FAIL", f"{lhs_parseval} != {rhs_parseval}")

    # 3. Exact combined PMI operator eigenspectrum (Karkada et al., arXiv:2602.15029v3, Thm 5)
    # Use non-singular symmetric kernel circ4(5, 2, 1) with eigenvalues [10, 4, 4, 2] so all
    # 7 principal modes (4 seasonal + 3 binary-attribute) have nonzero eigenvalues and exactly
    # 25 structural cross/higher-order modes have eigenvalue 0.
    a_c, b_c, c_c = _q(5), _q(2), _q(1)
    circ4 = [
        [a_c, b_c, c_c, b_c],
        [b_c, a_c, b_c, c_c],
        [c_c, b_c, a_c, b_c],
        [b_c, c_c, b_c, a_c],
    ]
    circ_eigs = [a_c + _q(2) * b_c + c_c, a_c - c_c, a_c - c_c, a_c - _q(2) * b_c + c_c]
    require(all(ev != 0 for ev in circ_eigs), "ORACLE_CIRC4_SINGULAR", f"Expected non-singular circ4 eigs, got {circ_eigs}")
    beta = [_q(3, 2), _q(-5, 4), _q(7, 3)]
    A0 = _q(11, 5)

    def k_attr(a_mask: int, b_mask: int) -> Fraction:
        acc = _q(0)
        for r in range(d):
            sa = -1 if ((a_mask >> r) & 1) else 1
            sb = -1 if ((b_mask >> r) & 1) else 1
            acc += beta[r] * _q(sa * sb)
        return acc

    eig_checked = 0
    nonzero_principal_modes = 0
    structural_zero_modes = 0
    total_zero_modes = 0
    for k in range(4):
        for s in range(m):
            expected_lam = _q(0)
            is_principal = (s == 0) or (k == 0 and s.bit_count() == 1)
            if s == 0:
                expected_lam += _q(m) * circ_eigs[k]
            if k == 0 and s.bit_count() == 1:
                r = s.bit_length() - 1
                expected_lam += _q(4 * m) * beta[r]
            if k == 0 and s == 0:
                expected_lam += _q(4 * m) * A0
            if expected_lam == 0:
                total_zero_modes += 1
                if not is_principal:
                    structural_zero_modes += 1
            elif is_principal:
                nonzero_principal_modes += 1
            for x in range(4):
                for a_mask in range(m):
                    lhs_val = _q(0)
                    for y in range(4):
                        for b_mask in range(m):
                            op_val = circ4[x][y] + k_attr(a_mask, b_mask) + A0
                            mode_val = _q(phi4[k][y] * _walsh_char_int(d, s, b_mask))
                            lhs_val += op_val * mode_val
                    rhs_val = expected_lam * _q(phi4[k][x] * _walsh_char_int(d, s, a_mask))
                    require(lhs_val == rhs_val, "ORACLE_THM5_EIG_FAIL", f"Mode ({k},{s}) at ({x},{a_mask}): {lhs_val} != {rhs_val}")
            eig_checked += 1

    require(
        eig_checked == total_dim
        and nonzero_principal_modes == 7
        and structural_zero_modes == 25
        and total_zero_modes == 25,
        "ORACLE_THM5_MODE_COUNT_FAIL",
        f"Mode partition mismatch: checked={eig_checked} principal={nonzero_principal_modes} struct_zero={structural_zero_modes} total_zero={total_zero_modes}",
    )

    return {
        "dimension_4x2pow3": total_dim,
        "orthogonal_pairs_verified": total_dim * total_dim,
        "parseval_exact_energy": str(rhs_parseval),
        "circ4_params": [str(a_c), str(b_c), str(c_c)],
        "circ4_eigs": [str(ev) for ev in circ_eigs],
        "thm5_eigenmodes_verified": eig_checked,
        "thm5_nonzero_principal_modes": nonzero_principal_modes,
        "thm5_structural_zero_cross_and_higher_modes": structural_zero_modes,
        "thm5_total_zero_eigenvalue_modes": total_zero_modes,
    }


# ==========================================================================
# Section 6: Domain-Valid R5 Scientific Boundary Controls
# ==========================================================================

def run_r5_scientific_controls() -> dict[str, Any]:
    # R5_S1: Isotropic orthogonal gauge A in O(2) achieves 0 Procrustes error & 0 NN flip
    A_orth = [[_q(3, 5), _q(-4, 5)], [_q(4, 5), _q(3, 5)]]
    I2 = [[_q(1), _q(0)], [_q(0), _q(1)]]
    require(q_frob_sq(q_mat_sub(q_mat_mul(q_mat_transpose(A_orth), A_orth), I2)) == 0, "R5_S1_NOT_ORTH", "Not orthogonal")
    orth_proc_err = q_frob_sq(q_mat_sub(q_mat_scale(_q(1), A_orth), A_orth))
    p0, p1, p2 = [_q(0), _q(0)], [_q(1), _q(0)], [_q(0), _q(2)]
    d_o1 = q_sq_norm(q_mat_vec(q_mat_transpose(A_orth), [p0[i] - p1[i] for i in range(2)]))
    d_o2 = q_sq_norm(q_mat_vec(q_mat_transpose(A_orth), [p0[i] - p2[i] for i in range(2)]))
    s1_pass = bool(orth_proc_err == 0 and d_o1 == _q(1) and d_o2 == _q(4))
    require(s1_pass, "R5_S1_FAIL", "Isotropic gauge control failed")

    # R5_S2: Balanced covariance collapse (anisotropic diag(4,1) breaks balance, diag(1,-1) preserves)
    A_aniso = [[_q(4), _q(0)], [_q(0), _q(1)]]
    A_aniso_inv = [[_q(1, 4), _q(0)], [_q(0), _q(1)]]
    bal_aniso_err = q_frob_sq(q_mat_sub(
        q_mat_mul(q_mat_transpose(A_aniso), A_aniso),
        q_mat_mul(A_aniso_inv, q_mat_transpose(A_aniso_inv)),
    ))
    A_sign = [[_q(1), _q(0)], [_q(0), _q(-1)]]
    bal_sign_err = q_frob_sq(q_mat_sub(
        q_mat_mul(q_mat_transpose(A_sign), A_sign),
        q_mat_mul(A_sign, q_mat_transpose(A_sign)),
    ))
    s2_pass = bool(bal_aniso_err == _q(65025, 256) and bal_sign_err == 0)
    require(s2_pass, "R5_S2_FAIL", f"Balance errs: {bal_aniso_err}, {bal_sign_err}")

    # R5_S3: Degenerate repeated-node exponential Hankel collapses from rank 3 to rank 1
    H_rep = [[sum((_q(2) ** (i + j) for _ in range(3)), _q(0)) for j in range(3)] for i in range(3)]
    rank_rep = q_mat_rank(H_rep)
    s3_pass = bool(rank_rep == 1)
    require(s3_pass, "R5_S3_FAIL", f"Expected rank 1, got {rank_rep}")

    # R5_S4: Perturbed non-orthogonal Fourier mode breaks Parseval energy conservation
    phi4_bad = [[1, 1, 1, 1], [1, 1, -1, 0], [0, 1, 0, -1], [1, -1, 1, -1]]
    norm4 = [4, 2, 2, 4]
    v = [1, 2, 3, 5]
    lhs_bad = sum((_q(sum(v[x] * phi4_bad[k][x] for x in range(4)) ** 2, norm4[k]) for k in range(4)), _q(0))
    rhs_v = _q(sum(x * x for x in v))
    parseval_defect = lhs_bad - rhs_v
    s4_pass = bool(parseval_defect != 0)
    require(s4_pass, "R5_S4_FAIL", "Perturbed basis unexpectedly satisfied Parseval")

    return {
        "R5_S1_isotropic_o2_zero_err": {"pass": s1_pass, "procrustes_frob_sq": str(orth_proc_err), "iso_sq_dists": [str(d_o1), str(d_o2)]},
        "R5_S2_balance_collapse": {"pass": s2_pass, "aniso_balance_defect_frob_sq": str(bal_aniso_err), "orth_balance_defect_frob_sq": str(bal_sign_err)},
        "R5_S3_repeated_node_hankel_rank_collapse": {"pass": s3_pass, "collapsed_rank": rank_rep},
        "R5_S4_non_orthogonal_parseval_defect": {"pass": s4_pass, "parseval_energy_defect": str(parseval_defect)},
    }


# ==========================================================================
# Section 7: Workspace & Self-AST Hygiene Audit
# ==========================================================================

def _attr_root_node(node: ast.Attribute) -> ast.AST:
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur


def _attr_root_name(node: ast.Attribute) -> str | None:
    cur = _attr_root_node(node)
    return cur.id if isinstance(cur, ast.Name) else None


def _audit_python_source_ast(src: str, filename: str) -> tuple[int, int]:
    """Full AST walk enforcing 0 bare asserts, 0 floats, 0 ast.Div, and strict import/call allowlists."""
    tree = ast.parse(src, filename=filename)
    banned_calls = frozenset({
        "float", "complex", "pow", "eval", "exec", "compile", "__import__",
        "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
        "breakpoint", "round", "divmod",
    })
    banned_imports = frozenset({
        "builtins", "shutil", "runpy", "socket", "multiprocessing", "concurrent",
        "code", "pty", "webbrowser", "urllib", "http", "importlib", "operator",
        "ctypes", "pickle",
    })
    banned_path_methods = frozenset({
        "read_text", "write_text", "read_bytes", "write_bytes",
        "copy", "copy_into", "move", "move_into", "lchmod",
    })
    banned_numeric_or_exec_attrs = frozenset({"float", "complex", "eval", "exec", "compile", "truediv"})

    ast_nodes = 0
    bare_asserts = 0
    for node in ast.walk(tree):
        ast_nodes += 1
        if isinstance(node, ast.Assert):
            bare_asserts += 1
            require(False, "HYGIENE_BARE_ASSERT", "Bare assert forbidden")
        elif isinstance(node, ast.Constant):
            tname = type(node.value).__name__
            require(tname != "complex", "HYGIENE_COMPLEX_CONST", "Complex literal forbidden")
            require(tname != "float", "HYGIENE_FLOAT_CONST", "Float literal forbidden")
        elif isinstance(node, ast.BinOp):
            require(not isinstance(node.op, ast.Div), "HYGIENE_FORBIDDEN_DIV_OP", "True-division operator `/` forbidden")
        elif isinstance(node, ast.AugAssign):
            require(not isinstance(node.op, (ast.Div, ast.Pow)), "HYGIENE_FORBIDDEN_DIV_OP", "Augmented `/=` or `**=` forbidden")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                require(top not in banned_imports, "HYGIENE_BANNED_IMPORT", f"Banned import: {top}")
        elif isinstance(node, ast.ImportFrom):
            require(node.level == 0, "HYGIENE_RELATIVE_IMPORT", "Relative import forbidden")
            if node.module:
                top = node.module.split(".")[0]
                require(top not in banned_imports, "HYGIENE_BANNED_IMPORT", f"Banned from-import: {top}")
            for alias in node.names:
                require(alias.name != "*", "HYGIENE_STAR_IMPORT", "Star import forbidden")
        elif isinstance(node, ast.Name):
            require(node.id not in banned_calls, "HYGIENE_BANNED_CALL", f"Banned builtin reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            require(node.attr not in BANNED_DUNDER_ATTRS, "HYGIENE_BANNED_DUNDER_ATTR", f"Banned dunder/meta attr: {node.attr}")
            root_node = _attr_root_node(node)
            if isinstance(root_node, ast.Name):
                root_id = root_node.id
                require(root_id not in banned_imports, "HYGIENE_BANNED_ATTR_CALL", f"Banned module attribute: {root_id}.{node.attr}")
                if root_id == "math":
                    require(node.attr in ALLOWED_MATH_ATTRS, "HYGIENE_BANNED_MATH_ATTR", f"Disallowed math attribute: math.{node.attr}")
                elif root_id == "sys":
                    require(node.attr in ALLOWED_SYS_ATTRS, "HYGIENE_BANNED_SYS_ATTR", f"Disallowed sys attribute: sys.{node.attr}")
            elif isinstance(root_node, (ast.Subscript, ast.Call)):
                require(
                    node.attr in ALLOWED_DYNAMIC_ROOT_ATTRS,
                    "HYGIENE_BANNED_DYNAMIC_ATTR_ROOT",
                    f"Disallowed attribute {node.attr!r} on dynamic {type(root_node).__name__} root",
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                require(node.func.id not in banned_calls, "HYGIENE_BANNED_CALL", f"Banned builtin call: {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                require(node.func.attr not in banned_path_methods, "HYGIENE_BANNED_METHOD", f"Banned method: {node.func.attr}")
                is_re_compile = _attr_root_name(node.func) == "re" and node.func.attr == "compile"
                require(
                    is_re_compile or node.func.attr not in banned_numeric_or_exec_attrs,
                    "HYGIENE_BANNED_ATTR_CALL",
                    f"Banned attr call: .{node.func.attr}",
                )
            else:
                raise VerificationError(
                    "HYGIENE_BANNED_DYNAMIC_CALL",
                    f"Dynamic call target {type(node.func).__name__} forbidden",
                )

    # Pure-Q oracle and R5 scientific control functions must not touch `math` at all
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in PURE_Q_FUNCTION_NAMES:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "math":
                    raise VerificationError("HYGIENE_MATH_IN_PURE_Q", f"`math` reference forbidden in pure-Q function {node.name}")

    return ast_nodes, bare_asserts


def audit_workspace_and_self_hygiene(arm_dir: Path, script_path: Path) -> dict[str, Any]:
    source_files_checked = 0
    lake_dirs = 0
    pycache_dirs = 0
    elf_binaries = 0
    crlf_files = 0
    leaks = 0
    generated_names = frozenset({"STAGE1_VERDICT.json", "STAGE1_REPORT.md"})
    for root, dirs, files in os.walk(arm_dir, followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink dir: {dp}")
            if d == ".lake":
                lake_dirs += 1
            elif d == "__pycache__":
                pycache_dirs += 1
            require(d not in (".lake", "__pycache__"), "HYGIENE_FORBIDDEN_DIR", f"Forbidden dir {d} at {dp}")
        for fn in files:
            fp = root_p.joinpath(fn)
            require(not fp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink file: {fp}")
            ext = fp.suffix.lower()
            require(ext not in BANNED_HYGIENE_EXTS, "HYGIENE_FORBIDDEN_EXT", f"Forbidden artifact ext: {fp}")
            raw = read_regular_file_bytes(fp)
            if not (root_p == arm_dir and fn in generated_names):
                source_files_checked += 1
            if raw.startswith(b"\x7fELF"):
                elf_binaries += 1
            require(not raw.startswith(b"\x7fELF"), "HYGIENE_ELF_BINARY", f"ELF binary found: {fp}")
            if b"\r" in raw:
                crlf_files += 1
            require(b"\r" not in raw, "HYGIENE_CRLF", f"CR byte found: {fp}")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise VerificationError("INVALID_UTF8", f"Invalid UTF-8 in {fp.name}: {exc}") from exc
            for needle in LEAK_NEEDLES:
                if needle in text:
                    leaks += 1
                require(needle not in text, "HYGIENE_PATH_OR_NEEDLE_LEAK", f"Forbidden literal {needle!r} in {fp.name}")

    # Full AST walk on this script itself
    src = read_lf_utf8(script_path)
    ast_nodes, bare_asserts = _audit_python_source_ast(src, str(script_path))

    return {
        "source_files_checked": source_files_checked,
        "ast_nodes_scanned": ast_nodes,
        "lake_dirs": lake_dirs,
        "pycache_dirs": pycache_dirs,
        "elf_binaries": elf_binaries,
        "crlf_files": crlf_files,
        "bare_asserts": bare_asserts,
        "leaks": leaks,
    }


def verify_prereg_anchors(arm_dir: Path, *, anchor_policy: str = "auto") -> dict[str, Any]:
    """
    Verify sealed parent expedition anchors fail-closed when present or required, or
    operate in explicit `standalone` mode when parent files are absent (or `--standalone`).
    Never silently skips if only one parent anchor exists (`PROTOCOL_ANCHOR_PARTIAL`) or if
    `anchor_policy == 'require_expedition'` (`PROTOCOL_ANCHOR_MISSING`).
    """
    require(anchor_policy in ("auto", "standalone", "require_expedition"), "BAD_ANCHOR_POLICY", f"Invalid anchor policy: {anchor_policy!r}")
    if anchor_policy == "standalone":
        return {
            "mode": "standalone",
            "parent_anchors_verified": False,
            "parent_protocol_sha256": None,
            "parent_literature_sha256": None,
            "protocol_addendum_sha256": None,
        }

    track_dir = arm_dir.parent
    prereg_path = track_dir.joinpath("PARENT_PROTOCOL.md")
    prior_path = track_dir.joinpath("PARENT_LITERATURE.md")
    has_prereg = os.path.lexists(prereg_path)
    has_prior = os.path.lexists(prior_path)

    if anchor_policy == "require_expedition":
        require(has_prereg and has_prior, "PROTOCOL_ANCHOR_MISSING", f"Required parent expedition anchors missing under {track_dir}")
    else:
        if not has_prereg and not has_prior:
            return {
                "mode": "standalone",
                "parent_anchors_verified": False,
                "parent_protocol_sha256": None,
                "parent_literature_sha256": None,
                "protocol_addendum_sha256": None,
            }
        require(has_prereg and has_prior, "PROTOCOL_ANCHOR_PARTIAL", f"Partial parent anchors under {track_dir}: prereg={has_prereg}, prior={has_prior}")

    prereg_sha = sha256_file(prereg_path)
    prior_sha = sha256_file(prior_path)
    require(prereg_sha == EXPECTED_PREREG_SHA256, "PROTOCOL_ANCHOR_MISMATCH", f"PREREG SHA mismatch: {prereg_sha}")
    require(prior_sha == EXPECTED_LITERATURE_SHA256, "LITERATURE_ANCHOR_MISMATCH", f"PRIOR_ART SHA mismatch: {prior_sha}")

    addendum_path = arm_dir.joinpath("PROTOCOL_ADDENDUM.md")
    _ = read_lf_utf8(addendum_path)
    addendum_sha = sha256_file(addendum_path)
    return {
        "mode": "expedition",
        "parent_anchors_verified": True,
        "parent_protocol_sha256": prereg_sha,
        "parent_literature_sha256": prior_sha,
        "protocol_addendum_sha256": addendum_sha,
    }


# ==========================================================================
# Section 8: Verdict Construction, Report Rendering, & Parity Enforcement
# ==========================================================================

def _count_r5_scientific_passed(controls: dict[str, Any]) -> int:
    return sum(1 for c in controls.values() if isinstance(c, dict) and "pass" in c and c["pass"] is True)


def build_stage1_verdict(arm_dir: Path, *, run_live_lean: bool, anchor_policy: str = "auto") -> dict[str, Any]:
    lean_dir = arm_dir.joinpath("lean")
    script_path = arm_dir.joinpath("verify_gl_gauge.py")

    anchors = verify_prereg_anchors(arm_dir, anchor_policy=anchor_policy)
    anchor_mode = anchors["mode"]
    static_info = static_audit_lean_tree(lean_dir)
    public_decls = list(static_info["public_decls"])
    static_summary = {k: v for k, v in static_info.items() if k != "public_decls"}

    if run_live_lean:
        live_info: dict[str, Any] | None = run_live_lean_verification(lean_dir, public_decls)
        axiom_mode = "live_lean_isolated_tmp"
    else:
        live_info = None
        axiom_mode = "static_only_unverified_live"

    gl_oracle = verify_gl_gauge_oracle()
    hankel_oracle = verify_hankel_rank_oracle()
    kron_oracle = verify_kronecker_walsh_oracle()
    r5_sci = run_r5_scientific_controls()
    hygiene = audit_workspace_and_self_hygiene(arm_dir, script_path)

    # Verify standalone packaging files (`LICENSE`, `README.md`) are present regular LF-UTF8 files
    _ = read_lf_utf8(arm_dir.joinpath("LICENSE"))
    _ = read_lf_utf8(arm_dir.joinpath("README.md"))

    lean_shas = {rel: sha256_file(lean_dir.joinpath(rel)) for rel in EXPECTED_LEAN_FILES}
    meta_shas = {
        "lean-toolchain": sha256_file(lean_dir.joinpath("lean-toolchain")),
        "lakefile.toml": sha256_file(lean_dir.joinpath("lakefile.toml")),
        "lake-manifest.json": sha256_file(lean_dir.joinpath("lake-manifest.json")),
        "LICENSE": sha256_file(arm_dir.joinpath("LICENSE")),
        "README.md": sha256_file(arm_dir.joinpath("README.md")),
        "verify_gl_gauge.py": sha256_file(script_path),
    }

    kg_4_1_status = (
        "PASS"
        if (
            run_live_lean
            and live_info is not None
            and live_info["audited_decls"] == static_summary["total_explicit_decls"]
            and live_info["full_env_unaudited_decls"] == 0
            and live_info["full_env_forbidden_axioms"] == 0
        )
        else "UNVERIFIED_STATIC_ONLY"
    )
    kg_4_5_status = "PASS" if (len(r5_sci) == 4 and _count_r5_scientific_passed(r5_sci) == len(r5_sci)) else "FAIL"
    kill_gates = {
        "G1_live_pure_init_lean_axioms": {
            "status": kg_4_1_status,
            "scope": "in_script" if run_live_lean else "requires_live_lean_flag",
            "requirement": "Isolated /tmp Lean 4.36.0 build (packages=[]) + 1-to-1 VerifyAxioms.lean <= [propext, Quot.sound] + full-env Lean.collectAxioms parity, 0 Classical.choice/sorryAx/native_decide",
        },
        "G2_bilinear_gl_gauge_procrustes_mknn": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Exact GL(d) readout invariance, quantitative scaled O(d) Procrustes lower bound 2||sR-A||_F^2 >= (s_p-s_q)^2 vs whitened 0-error recovery, and isotropic 1-NN inversion (mKNN mechanism witness) vs readout-pullback separation",
        },
        "G3_vandermonde_periodic_hankel_rank": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Constructive rank-nullity factor lower bound, Vandermonde/exponential Hankel rank m<=d (with repeated-node rank<=1 sharpness boundary), periodic mod-P and direct-sum P=4+8=12 lower bounds",
        },
        "G4_kronecker_fourier_walsh_thm5": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Exact Fourier x Walsh orthogonality, Parseval identity over exact rationals/integers, and Karkada et al. (arXiv:2602.15029v3) Thm 5 combined PMI eigenvector diagonalization and Fourier_4 x Walsh_d eigenbasis",
        },
        "G5_r5_controls_and_hygiene": {
            "status": kg_4_5_status,
            "scope": "in_script_plus_external_cli_gates_required",
            "requirement": (
                "Domain-valid R5 scientific controls + O_NOFOLLOW/strict JSON/AST hygiene (0 .lake/__pycache__/ELF/CRLF/bare asserts/ast.Div); external 3x -I and audit-check --lean-audit --strict-ancestors required"
                if anchor_mode == "expedition"
                else "Domain-valid R5 scientific controls + O_NOFOLLOW/strict JSON/AST hygiene (0 .lake/__pycache__/ELF/CRLF/bare asserts/ast.Div); external 3x -I parity required"
            ),
        },
    }

    overall_pass = all(g["status"] == "PASS" for g in kill_gates.values())
    external_cli_gates = (
        [
            "3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --check and --test",
            "aletheia audit-check --lean-audit --allow-project-import GLGaugeTheory --strict-ancestors --safety-scan --include-host-hygiene",
        ]
        if anchor_mode == "expedition"
        else [
            "3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --standalone --check --test",
        ]
    )
    payload: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "track": "anchored-parent" if anchor_mode == "expedition" else None,
        "experiment": "gl-gauge-theory" if anchor_mode == "expedition" else None,
        "arm": "arm4_gl_gauge_theory" if anchor_mode == "expedition" else "GLGaugeTheory",
        "novelty_tag": "N1",
        "execution_mode": "CPU_ONLY",
        "axiom_verification_mode": axiom_mode,
        "anchor_mode": anchor_mode,
        "gate_verification_scope": {
            "in_script_gates": [k for k, v in kill_gates.items() if v["status"] == "PASS"],
            "external_cli_gates_required": external_cli_gates,
        },
        "overall_pass": overall_pass,
        "anchors": anchors,
        "kill_gates": kill_gates,
        "lean_static_audit": static_summary,
        "lean_live_audit": live_info,
        "exact_q_oracles": {
            "bilinear_gl_gauge": gl_oracle,
            "hankel_rank": hankel_oracle,
            "kronecker_walsh": kron_oracle,
        },
        "r5_scientific_controls": r5_sci,
        "hygiene": hygiene,
        "file_sha256": {
            "lean_sources": lean_shas,
            "package_and_verifier": meta_shas,
        },
    }
    payload["payload_sha256"] = sha256_bytes(canonical_json_bytes(payload))
    return payload


def render_stage1_report(verdict: dict[str, Any]) -> str:
    mode = verdict["axiom_verification_mode"]
    anchor_mode = verdict["anchor_mode"]
    anchors = verdict["anchors"]
    static = verdict["lean_static_audit"]
    live = verdict["lean_live_audit"]
    gl = verdict["exact_q_oracles"]["bilinear_gl_gauge"]
    hk = verdict["exact_q_oracles"]["hankel_rank"]
    kw = verdict["exact_q_oracles"]["kronecker_walsh"]
    r5 = verdict["r5_scientific_controls"]
    shas = verdict["file_sha256"]

    if mode == "live_lean_isolated_tmp" and live is not None:
        lean_status_line = (
            f"- Live isolated `/tmp` `lake build` (`RC={live['lake_build_rc']}`) + "
            f"`VerifyAxioms.lean` (`RC={live['verify_axioms_rc']}`): **`{live['audited_decls']}/{static['total_explicit_decls']}`** "
            f"explicit source declarations audited (`{live['zero_axiom_decls']}` zero-axiom, "
            f"`{live['propext_only_decls']}` `propext`-only, `{live['quot_sound_only_decls']}` `Quot.sound`-only, "
            f"`{live['propext_and_quot_sound_decls']}` `[propext, Quot.sound]`; "
            f"`{live['classical_choice_count']}` `Classical.choice`, `{live['sorry_ax_count']}` `sorryAx`, "
            f"`{live['reduce_bool_or_compiler_count']}` `ofReduceBool`/`trustCompiler`; "
            f"full compiled-environment `Lean.collectAxioms` audit: `{live['full_env_constants_audited']}` constants, "
            f"`{live['full_env_unaudited_decls']}` unaudited, `{live['full_env_forbidden_axioms']}` forbidden axioms; `packages=[]`)."
        )
    else:
        lean_status_line = (
            f"- **Static-only mode (`{mode}`):** live isolated `/tmp` `lake build` and `VerifyAxioms.lean` "
            f"were **NOT** executed in this run (`G1_live_pure_init_lean_axioms = UNVERIFIED_STATIC_ONLY`). "
            f"Static scan found `{static['total_explicit_decls']}` explicit declarations (`{static['total_theorems']}` theorems)."
        )

    if anchor_mode == "expedition":
        title_line = "# `GLGaugeTheory` Anchored Verification Report — Pure-`Init` Lean 4.36.0 `GL(d)` Gauge, Hankel Rank, & Kronecker Spectral Theory"
        context_lines = [
            f"- **Track / Experiment / Arm:** `{verdict['track']}` / `{verdict['experiment']}` / `{verdict['arm']}`",
            f"- **Novelty Tag (`Law 4`):** `{verdict['novelty_tag']}`",
        ]
        anchor_lines = [
            f"- **Anchor Verification Mode:** `{anchor_mode}` (`parent_anchors_verified=true`)",
            f"- **Preregistration Anchor (`PARENT_PROTOCOL.md`):** `sha256:{anchors['parent_protocol_sha256']}`",
            f"- **Prior-Art Anchor (`PARENT_LITERATURE.md`):** `sha256:{anchors['parent_literature_sha256']}`",
            f"- **Arm-4 Preregistration Addendum (`PROTOCOL_ADDENDUM.md`):** `sha256:{anchors['protocol_addendum_sha256']}`",
        ]
    else:
        title_line = "# `GLGaugeTheory` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 `GL(d)` Gauge, Hankel Rank, & Kronecker Spectral Theory"
        context_lines = [
            f"- **Package:** `{verdict['arm']}`",
        ]
        anchor_lines = [
            f"- **Anchor Verification Mode:** `{anchor_mode}` (`parent_anchors_verified=false`; standalone package verification without external parent anchors)",
        ]

    lines = [
        title_line,
        "",
        f"- **Schema:** `{verdict['schema']}`",
        *context_lines,
        f"- **Execution Mode:** `{verdict['execution_mode']}` | **Axiom Verification Mode:** `{mode}`",
        f"- **Overall Stage-1 In-Script Verdict:** **{'PASS' if verdict['overall_pass'] is True else 'INCOMPLETE_STATIC_ONLY'}**",
        *anchor_lines,
        f"- **Verifier Script (`verify_gl_gauge.py`):** `sha256:{shas['package_and_verifier']['verify_gl_gauge.py']}`",
        f"- **Canonical Verdict Payload SHA-256:** `sha256:{verdict['payload_sha256']}`",
        "",
        "---",
        "",
        "## 1. Kill-Gate Summary (`G1..G5`)",
        "",
        "| Kill Gate | Scope | Status |",
        "| :--- | :--- | :---: |",
    ]
    for gname, gobj in verdict["kill_gates"].items():
        lines.append(f"| `{gname}` | `{gobj['scope']}` | **{gobj['status']}** |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Pure-`Init` Lean 4.36.0 Theorem Package (`lean/GLGaugeTheory/`)",
        "",
        lean_status_line,
        f"- **Toolchain & Manifest:** `{static['toolchain']}`, `packages=[]` (`{static['lean_files_count']}` `.lean` files, `{static['total_explicit_decls']}` explicit declarations, `{static['total_theorems']}` theorems, `{static['core_theorems_verified_count']}` substantive core theorems verified present).",
        "- **Modules & Formal Scope:**",
        f"  1. `GLGaugeTheory/FieldQ.lean` (`{static['per_module_counts']['GLGaugeTheory/FieldQ.lean']['decl_count']}` decls, `{static['per_module_counts']['GLGaugeTheory/FieldQ.lean']['theorem_count']}` theorems) — Constructive `OrderedCharZeroField`, `QRat := Quot QFrac.eqv`, `qField`, `finSum` algebra, and `Mat F m n` Frobenius orthogonal-invariance core.",
        f"  2. `GLGaugeTheory/BilinearGLGaugeObstruction.lean` (`{static['per_module_counts']['GLGaugeTheory/BilinearGLGaugeObstruction.lean']['decl_count']}` decls, `{static['per_module_counts']['GLGaugeTheory/BilinearGLGaugeObstruction.lean']['theorem_count']}` theorems) — Exact `GL(d)` dual gauge invariance `(W A)(W' A^{{-T}})^T = W W'^T` & left-acting `(A U)^T (A^{{-T}} V) = U^T V`, symmetric Gram PSD vs indefinite obstruction, diagonal balance collapse to `O(d)`, exact arbitrary-dimension unscaled (`sum_k (1 - sigma_k)^2`) and scaled (`2 ||s R - A||_F^2 >= (sigma_p - sigma_q)^2`) `O(d)` Procrustes lower-bound obstructions lifted to SVD-factored gauges vs zero-error oblique/whitened quotient recovery, and parametric + concrete `qField` isotropic 1-NN inversion (`mKNN` mechanism witness) vs readout-pullback (`M*`) sensitivity separation.",
        f"  3. `GLGaugeTheory/HankelRankLowerBound.lean` (`{static['per_module_counts']['GLGaugeTheory/HankelRankLowerBound.lean']['decl_count']}` decls, `{static['per_module_counts']['GLGaugeTheory/HankelRankLowerBound.lean']['theorem_count']}` theorems) — Constructive pure-`Init` rank-nullity left-kernel theorem (`0` `Classical.choice`), general Krylov/GHMM factorization lower bound `m <= d`, arbitrary-size Vandermonde row/column linear independence, exponential-mode Hankel lower bound vs repeated-node `rank <= 1` sharpness boundary (exact rank `1` whenever `m >= 1` and total weight `!= 0`, including `lam = 0`, and rank `0` iff `m = 0` or total weight `= 0`), periodic mod-`P` character-count Hankel lower bound `P <= d`, and nonergodic block-diagonal direct-sum rank additivity (`P=4 oplus P=8 -> d >= 12`).",
        f"  4. `GLGaugeTheory/KroneckerWalshSpectral.lean` (`{static['per_module_counts']['GLGaugeTheory/KroneckerWalshSpectral.lean']['decl_count']}` decls, `{static['per_module_counts']['GLGaugeTheory/KroneckerWalshSpectral.lean']['theorem_count']}` theorems) — Arbitrary-dimension Boolean hypercube Walsh-Hadamard orthogonality (`2^d delta_{{S,T}}`), inversion, and Parseval identity, binary-spin factorization (Karkada et al., `arXiv:2602.15029v3`, Eq. `(E.1)-(E.2)`), `K_attr`/`J_attr` exact Walsh spectra, general Kronecker `Fourier x Walsh` orthogonality & Parseval identity, combined PMI eigenvector diagonalization (Thm 5), and concrete exact rational/integer `Fourier_4 x Walsh_d` full eigenbasis instantiation.",
        "",
        "---",
        "",
        "## 3. Independent Exact-`Q` (`Fraction` / `Int`, `0`-Float) Oracle Cross-Checks",
        "",
        f"- **Bilinear `GL(d)` Gauge & Procrustes:** `GL(3)` dual readout error = `{gl['gl3_dual_readout_frob_sq_err']}`; `GL(2)` oblique quotient recovery error = `{gl['gl2_oblique_quotient_frob_sq_err']}`; scaled `O(2)` Procrustes tight minimum `2||sR - diag(4,1)||_F^2` across `{gl['o2_grid_samples_checked']}` exact rational samples = `{gl['scaled_o2_procrustes_tight_min_2x_frob_sq']}`; isotropic 1-NN flip `{gl['iso_sq_dist_orig_p0_p1_vs_p2']}` -> `{gl['iso_sq_dist_gauged_p0_p1_vs_p2']}` with readout-pullback invariant; false-positive reflected encoder `W3` readout error = `{gl['false_positive_w3_readout_frob_sq_err']}` (`e1^T M3 e1 = {gl['false_positive_w3_indefinite_e1_form']}`).",
        f"- **Hankel Rank Lower Bounds:** `exp_hankel(3)` rank = `{hk['exp_hankel_3_rank']}`, `exp_hankel(5)` rank = `{hk['exp_hankel_5_rank']}`, `periodic(4)` rank = `{hk['periodic_p4_rank']}`, `periodic(8)` rank = `{hk['periodic_p8_rank']}`, direct sum `P=4 oplus P=8` rank = `{hk['direct_sum_p4_oplus_p8_rank']}`.",
        f"- **Kronecker `Fourier_4 x Walsh_3` (`dim={kw['dimension_4x2pow3']}`):** `{kw['orthogonal_pairs_verified']}` mode inner products exact; exact Parseval energy = `{kw['parseval_exact_energy']}`; all `{kw['thm5_eigenmodes_verified']}` combined PMI eigenmodes exact for non-singular `circ4({', '.join(kw['circ4_params'])})` (`{kw['thm5_nonzero_principal_modes']}` nonzero principal modes + `{kw['thm5_structural_zero_cross_and_higher_modes']}` exact zero-eigenvalue cross/higher-order modes; total zero modes = `{kw['thm5_total_zero_eigenvalue_modes']}`).",
        "",
        "---",
        "",
        "## 4. Domain-Valid R5 Scientific Boundary Controls",
        "",
        f"1. **`R5_S1` (Isotropic `O(2)` Gauge Zero Error):** `procrustes_frob_sq = {r5['R5_S1_isotropic_o2_zero_err']['procrustes_frob_sq']}`, `iso_sq_dists = {r5['R5_S1_isotropic_o2_zero_err']['iso_sq_dists']}` (**PASS**).",
        f"2. **`R5_S2` (Balanced Covariance Collapse):** anisotropic `diag(4,1)` balance defect = `{r5['R5_S2_balance_collapse']['aniso_balance_defect_frob_sq']}` vs orthogonal `diag(1,-1)` defect = `{r5['R5_S2_balance_collapse']['orth_balance_defect_frob_sq']}` (**PASS**).",
        f"3. **`R5_S3` (Repeated-Node Hankel Rank Collapse):** `nodes=(2,2,2)` exact rank = `{r5['R5_S3_repeated_node_hankel_rank_collapse']['collapsed_rank']}` (**PASS**).",
        f"4. **`R5_S4` (Non-Orthogonal Perturbed Mode Parseval Defect):** energy defect = `{r5['R5_S4_non_orthogonal_parseval_defect']['parseval_energy_defect']}` (**PASS**).",
        "",
        "---",
        "",
        "## 5. SHA-256 Artifact Ledger",
        "",
        "| File | SHA-256 |",
        "| :--- | :--- |",
    ])
    for rel in EXPECTED_LEAN_FILES:
        lines.append(f"| `lean/{rel}` | `{shas['lean_sources'][rel]}` |")
    for rel in ("lean-toolchain", "lakefile.toml", "lake-manifest.json", "LICENSE", "README.md", "verify_gl_gauge.py"):
        prefix = "lean/" if rel in ("lean-toolchain", "lakefile.toml", "lake-manifest.json") else ""
        lines.append(f"| `{prefix}{rel}` | `{shas['package_and_verifier'][rel]}` |")
    if anchor_mode == "expedition" and anchors["protocol_addendum_sha256"] is not None:
        lines.append(f"| `PROTOCOL_ADDENDUM.md` | `{anchors['protocol_addendum_sha256']}` |")
    return "\n".join(lines) + "\n"


def verify_verdict_and_report_parity(arm_dir: Path, rederived: dict[str, Any]) -> None:
    verdict_path = arm_dir.joinpath("STAGE1_VERDICT.json")
    report_path = arm_dir.joinpath("STAGE1_REPORT.md")

    disk_verdict = parse_json_strict(read_lf_utf8(verdict_path))
    require(isinstance(disk_verdict, dict), "VERDICT_NOT_OBJECT", "STAGE1_VERDICT.json must be object")
    require("overall_pass" in disk_verdict and type(disk_verdict["overall_pass"]) is bool, "VERDICT_BAD_BOOL_TYPE", "overall_pass must be strict JSON bool")
    require(
        "r5_scientific_controls" in disk_verdict and isinstance(disk_verdict["r5_scientific_controls"], dict),
        "VERDICT_BAD_R5_CONTROLS",
        "r5_scientific_controls must be JSON object",
    )
    for cname, cobj in disk_verdict["r5_scientific_controls"].items():
        require(
            isinstance(cobj, dict) and "pass" in cobj and type(cobj["pass"]) is bool,
            "VERDICT_BAD_BOOL_TYPE",
            f"R5 control {cname!r} pass field must be strict JSON bool",
        )
    require("payload_sha256" in disk_verdict and type(disk_verdict["payload_sha256"]) is str, "VERDICT_NO_SHA", "Missing payload_sha256")
    disk_body = {k: v for k, v in disk_verdict.items() if k != "payload_sha256"}
    require(
        sha256_bytes(canonical_json_bytes(disk_body)) == disk_verdict["payload_sha256"],
        "VERDICT_SHA_MISMATCH",
        "Disk STAGE1_VERDICT.json payload_sha256 self-check failed",
    )
    require(
        strict_json_eq(rederived, disk_verdict)
        and canonical_json_bytes(rederived) == canonical_json_bytes(disk_verdict),
        "VERDICT_PARITY_MISMATCH",
        "Re-derived verdict differs from STAGE1_VERDICT.json",
    )
    expected_report = render_stage1_report(rederived)
    disk_report = read_lf_utf8(report_path)
    require(disk_report == expected_report, "REPORT_PARITY_MISMATCH", "STAGE1_REPORT.md differs from mode-conditional render")


# ==========================================================================
# Section 9: R5 Negative & Tamper Control Suite (--test)
# ==========================================================================

def _expect_error(expected_code: str, fn: Any) -> str:
    try:
        fn()
    except VerificationError as exc:
        require(exc.code == expected_code, "R5_WRONG_ERROR_CODE", f"Expected {expected_code}, got {exc.code}: {exc.message}")
        return exc.code
    raise VerificationError("R5_DID_NOT_FAIL", f"Expected failure {expected_code}, but succeeded")


def run_r5_negative_tamper_suite(arm_dir: Path) -> dict[str, Any]:
    lean_dir = arm_dir.joinpath("lean")
    passed: list[str] = []

    def with_tmp_lean_copy(mutate_fn: Any, check_fn: Any) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="arm4_r5_neg_"))
        failed = True
        try:
            _copy_regular_tree_to_tmp(lean_dir, tmp)
            mutate_fn(tmp)
            check_fn(tmp)
            failed = False
        finally:
            _remove_tmp_tree(tmp, ignore_os_errors=failed)

    # T1: Static sorry injection
    def t1_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/FieldQ.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt.replace("rw [F.add_comm, F.zero_add]", "sorry", 1))
    with_tmp_lean_copy(t1_mut, lambda tmp: _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: static_audit_lean_tree(tmp)))
    passed.append("T1_TAMPER_SORRY_STATIC")

    # T2: Static axiom injection
    def t2_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/BilinearGLGaugeObstruction.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt.replace("end GLGaugeTheory", "axiom badAx : False\nend GLGaugeTheory", 1))
    with_tmp_lean_copy(t2_mut, lambda tmp: _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: static_audit_lean_tree(tmp)))
    passed.append("T2_TAMPER_AXIOM_STATIC")

    # T3: Static native_decide injection
    def t3_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/HankelRankLowerBound.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt.replace("end GLGaugeTheory", "theorem badNd : 1 = 1 := by native_decide\nend GLGaugeTheory", 1))
    with_tmp_lean_copy(t3_mut, lambda tmp: _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: static_audit_lean_tree(tmp)))
    passed.append("T3_TAMPER_NATIVE_DECIDE")

    # T4: Static set_option / import Lean injection
    def t4_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/KroneckerWalshSpectral.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, "import Lean\n" + txt)
    with_tmp_lean_copy(t4_mut, lambda tmp: _expect_error("LEAN_NON_INIT_IMPORT", lambda: static_audit_lean_tree(tmp)))
    passed.append("T4_TAMPER_IMPORT_LEAN")

    # T5: Local `let` inside theorem signature
    def t5_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/FieldQ.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt.replace("end GLGaugeTheory", "theorem badLet : let x := 1; x = 1 := rfl\nend GLGaugeTheory", 1))
    with_tmp_lean_copy(t5_mut, lambda tmp: _expect_error("FAIL_TYPE_SIG_LOCAL_BINDING", lambda: static_audit_lean_tree(tmp)))
    passed.append("T5_TAMPER_SIG_LET")

    # T6: Missing decl in VerifyAxioms.lean
    def t6_mut(tmp: Path) -> None:
        p = tmp.joinpath("VerifyAxioms.lean")
        lines = read_lf_utf8(p).splitlines()
        atomic_write_lf_utf8(p, "\n".join(lines[:-1]) + "\n")
    with_tmp_lean_copy(t6_mut, lambda tmp: _expect_error("VERIFY_AXIOMS_DECL_MISMATCH", lambda: static_audit_lean_tree(tmp)))
    passed.append("T6_TAMPER_VERIFY_AXIOMS_MISSING_DECL")

    # T7: Non-empty packages in lake-manifest.json
    def t7_mut(tmp: Path) -> None:
        p = tmp.joinpath("lake-manifest.json")
        obj = parse_json_strict(read_lf_utf8(p))
        obj["packages"] = [{"name": "mathlib"}]
        atomic_write_lf_utf8(p, formatted_json_text(obj))
    with_tmp_lean_copy(t7_mut, lambda tmp: _expect_error("LAKE_MANIFEST_PACKAGES_NONEMPTY", lambda: static_audit_lean_tree(tmp)))
    passed.append("T7_TAMPER_LAKE_MANIFEST_PACKAGES")

    # T8: Forbidden key in lakefile.toml
    def t8_mut(tmp: Path) -> None:
        p = tmp.joinpath("lakefile.toml")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt + 'moreLeanArgs = ["-DrelaxedAutoImplicit=true"]\n')
    with_tmp_lean_copy(t8_mut, lambda tmp: _expect_error("LAKEFILE_FORBIDDEN_KEY", lambda: static_audit_lean_tree(tmp)))
    passed.append("T8_TAMPER_LAKEFILE_KEY")

    # T9: Live Lean sorryAx rejection (verifies live axiom parser catches sorryAx directly)
    def t9_mut(tmp: Path) -> None:
        p = tmp.joinpath("GLGaugeTheory/FieldQ.lean")
        txt = read_lf_utf8(p)
        atomic_write_lf_utf8(p, txt.replace("rw [F.add_comm, F.zero_add]", "sorry", 1))
    decls_now = static_audit_lean_tree(lean_dir)["public_decls"]
    with_tmp_lean_copy(t9_mut, lambda tmp: _expect_error("LIVE_LEAN_FORBIDDEN_AXIOM", lambda: run_live_lean_verification(tmp, decls_now)))
    passed.append("T9_TAMPER_LIVE_LEAN_SORRYAX")

    # T10: Strict JSON duplicate key rejection
    _expect_error("JSON_DUPLICATE_KEY", lambda: parse_json_strict('{"a": 1, "a": 2}'))
    passed.append("T10_STRICT_JSON_DUP_KEY")

    # T11: Strict JSON NaN / Infinity / underflow / -0.0 / bool-vs-int
    _expect_error("JSON_BAD_CONSTANT", lambda: parse_json_strict('{"x": NaN}'))
    _expect_error("JSON_NON_FINITE_FLOAT", lambda: parse_json_strict('{"x": 1e999}'))
    _expect_error("JSON_FLOAT_UNDERFLOW", lambda: parse_json_strict('{"x": 1e-999}'))
    _expect_error("JSON_NEG_ZERO", lambda: parse_json_strict('{"x": -0.0}'))
    require(not strict_json_eq(True, 1) and not strict_json_eq(False, 0), "R5_BOOL_INT_EQ", "strict_json_eq equated bool and int")
    passed.append("T11_STRICT_JSON_NUMERIC_AND_TYPE_GUARDS")

    # T12-T27: Workspace, CLI, anchor-mode, fstat, vacuity, namespace, lexer, AST, UTF-8, R2-P1/P2 controls
    tmp_misc = Path(tempfile.mkdtemp(prefix="arm4_r5_misc_"))
    misc_failed = True
    try:
        crlf_p = tmp_misc.joinpath("bad_crlf.txt")
        dir_fd, leaf = _open_parent_dirfd_nofollow(crlf_p)
        fd = os.open(leaf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
        try:
            os.write(fd, b"hello\r\n")
        finally:
            os.close(fd)
            os.close(dir_fd)
        _expect_error("CRLF_FORBIDDEN", lambda: read_lf_utf8(crlf_p))
        passed.append("T12_CRLF_REJECTED")

        # T13: Symlink O_NOFOLLOW rejection
        target_p = tmp_misc.joinpath("real.txt")
        atomic_write_lf_utf8(target_p, "ok\n")
        link_p = tmp_misc.joinpath("link.txt")
        os.symlink(target_p, link_p)
        _expect_error("SYMLINK_OR_NON_REGULAR", lambda: read_regular_file_bytes(link_p))
        passed.append("T13_SYMLINK_NOFOLLOW_REJECTED")

        # T14 & T15 & T16: Static disclosure and tampered verdict/report parity checks
        rederived_static = build_stage1_verdict(arm_dir, run_live_lean=False, anchor_policy="auto")
        require(rederived_static["axiom_verification_mode"] == "static_only_unverified_live", "R5_STATIC_MODE_FAIL", "Bad static mode")
        require(rederived_static["kill_gates"]["G1_live_pure_init_lean_axioms"]["status"] == "UNVERIFIED_STATIC_ONLY", "R5_STATIC_GATE_FAIL", "Static mode falsely passed G1")
        require(rederived_static["overall_pass"] is False, "R5_STATIC_OVERALL_FAIL", "Static mode falsely set overall_pass=True")
        static_report = render_stage1_report(rederived_static)
        require("were **NOT** executed" in static_report, "R5_STATIC_REPORT_FAIL", "Static report omitted disclosure")
        passed.append("T14_STATIC_MODE_HONEST_DISCLOSURE")

        fake_arm = tmp_misc.joinpath("arm_copy")
        os.makedirs(fake_arm, mode=0o755, exist_ok=True)
        bad_v = dict(rederived_static)
        bad_v["novelty_tag"] = "N2"
        atomic_write_lf_utf8(fake_arm.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_v))
        atomic_write_lf_utf8(fake_arm.joinpath("STAGE1_REPORT.md"), static_report)
        _expect_error("VERDICT_SHA_MISMATCH", lambda: verify_verdict_and_report_parity(fake_arm, rederived_static))
        passed.append("T15_TAMPER_VERDICT_PARITY")

        atomic_write_lf_utf8(fake_arm.joinpath("STAGE1_VERDICT.json"), formatted_json_text(rederived_static))
        atomic_write_lf_utf8(fake_arm.joinpath("STAGE1_REPORT.md"), static_report + "tampered\n")
        _expect_error("REPORT_PARITY_MISMATCH", lambda: verify_verdict_and_report_parity(fake_arm, rederived_static))
        passed.append("T16_TAMPER_REPORT_PARITY")

        # T17: Hygiene ELF detection
        hyg_dir = tmp_misc.joinpath("hyg_elf")
        os.makedirs(hyg_dir, mode=0o755, exist_ok=True)
        elf_p = hyg_dir.joinpath("fake_bin")
        dfd, lf = _open_parent_dirfd_nofollow(elf_p)
        efd = os.open(lf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=dfd)
        try:
            os.write(efd, b"\x7fELF\x02\x01\x01\x00")
        finally:
            os.close(efd)
            os.close(dfd)
        _expect_error("HYGIENE_ELF_BINARY", lambda: audit_workspace_and_self_hygiene(hyg_dir, arm_dir.joinpath("verify_gl_gauge.py")))
        passed.append("T17_HYGIENE_ELF_DETECTION")

        # T18 (P1-01): CLI --check MUST exit nonzero (1) when overall_pass is False (even on matching parity)
        standalone_arm = tmp_misc.joinpath("standalone_arm")
        _copy_regular_tree_to_tmp(arm_dir, standalone_arm)
        try:
            res_gen = subprocess.run(
                [sys.executable, "-I", "-B", str(standalone_arm.joinpath("verify_gl_gauge.py")), "--static-lean", "--standalone", "--generate"],
                cwd=str(standalone_arm),
                capture_output=True,
                text=True,
                timeout=60,
            )
            res_chk = subprocess.run(
                [sys.executable, "-I", "-B", str(standalone_arm.joinpath("verify_gl_gauge.py")), "--static-lean", "--standalone", "--check"],
                cwd=str(standalone_arm),
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            raise VerificationError("R5_SUBPROCESS_ERROR", f"T18 CLI check subprocess failed: {exc}") from exc
        require(res_gen.returncode == 1, "R5_P1_01_GEN_RC", f"Expected --static-lean --generate RC=1, got {res_gen.returncode}")
        require(res_chk.returncode == 1, "R5_P1_01_CHECK_RC", f"Expected --static-lean --check RC=1, got {res_chk.returncode}")
        chk_payload = parse_json_strict(res_chk.stdout)
        require(
            isinstance(chk_payload, dict)
            and "check" in chk_payload
            and isinstance(chk_payload["check"], dict)
            and chk_payload["check"]["overall_pass"] is False
            and chk_payload["check"]["anchor_mode"] == "standalone",
            "R5_P1_01_PAYLOAD",
            f"Unexpected T18 payload: {chk_payload!r}",
        )
        passed.append("T18_P1_01_CHECK_NONZERO_EXIT_ON_FAILED_VERDICT")

        # T19 (P1-02): Both standalone and expedition anchor modes + fail-closed partial/missing/tampered guards
        sa_anchors = verify_prereg_anchors(standalone_arm, anchor_policy="auto")
        require(
            sa_anchors["mode"] == "standalone" and sa_anchors["parent_anchors_verified"] is False,
            "R5_P1_02_STANDALONE_AUTO",
            f"Unexpected standalone anchors: {sa_anchors!r}",
        )
        _expect_error("PROTOCOL_ANCHOR_MISSING", lambda: verify_prereg_anchors(standalone_arm, anchor_policy="require_expedition"))
        sa_verdict = build_stage1_verdict(standalone_arm, run_live_lean=False, anchor_policy="auto")
        sa_report = render_stage1_report(sa_verdict)
        require(
            sa_verdict["anchor_mode"] == "standalone"
            and sa_verdict["track"] is None
            and "parent_anchors_verified=false" in sa_report
            and "anchored-parent" not in sa_report
            and "internal-portal" not in sa_report,
            "R5_P1_02_STANDALONE_REPORT",
            "Standalone verdict/report leaked internal IDs or omitted disclosure",
        )
        # Partial parent anchors (only PARENT_PROTOCOL.md present) must fail closed
        partial_parent = tmp_misc.joinpath("partial_parent")
        partial_arm = partial_parent.joinpath("arm")
        os.makedirs(partial_arm, mode=0o755, exist_ok=True)
        atomic_write_lf_utf8(partial_parent.joinpath("PARENT_PROTOCOL.md"), "partial\n")
        _expect_error("PROTOCOL_ANCHOR_PARTIAL", lambda: verify_prereg_anchors(partial_arm, anchor_policy="auto"))
        # Both present but wrong hashes must fail closed in auto/require_expedition, but explicit standalone works
        atomic_write_lf_utf8(partial_parent.joinpath("PARENT_LITERATURE.md"), "tampered\n")
        _expect_error("PROTOCOL_ANCHOR_MISMATCH", lambda: verify_prereg_anchors(partial_arm, anchor_policy="auto"))
        forced_sa = verify_prereg_anchors(partial_arm, anchor_policy="standalone")
        require(forced_sa["mode"] == "standalone" and forced_sa["parent_anchors_verified"] is False, "R5_P1_02_FORCED_SA", "Forced standalone failed")
        # If running inside expedition directory, verify require_expedition succeeds fail-closed
        if os.path.lexists(arm_dir.parent.joinpath("PARENT_PROTOCOL.md")) and os.path.lexists(arm_dir.parent.joinpath("PARENT_LITERATURE.md")):
            exp_anchors = verify_prereg_anchors(arm_dir, anchor_policy="require_expedition")
            require(
                exp_anchors["mode"] == "expedition"
                and exp_anchors["parent_anchors_verified"] is True
                and exp_anchors["parent_protocol_sha256"] == EXPECTED_PREREG_SHA256
                and exp_anchors["parent_literature_sha256"] == EXPECTED_LITERATURE_SHA256
                and type(exp_anchors["protocol_addendum_sha256"]) is str,
                "R5_P1_02_EXPEDITION_MODE",
                f"Unexpected expedition anchors: {exp_anchors!r}",
            )
        passed.append("T19_P1_02_ANCHOR_MODES_STANDALONE_AND_EXPEDITION")

        # T20 (P2-01): fstat size & mtime_ns mid-read tamper detection
        class _FakeStat:
            def __init__(self, st_mode: int, st_ino: int, st_dev: int, st_size: int, st_mtime_ns: int) -> None:
                self.st_mode = st_mode
                self.st_ino = st_ino
                self.st_dev = st_dev
                self.st_size = st_size
                self.st_mtime_ns = st_mtime_ns

        st_ok = _FakeStat(stat.S_IFREG | 0o644, 42, 7, 16, 123456789)
        _verify_fstat_unchanged(st_ok, st_ok, 16, target_p)
        _expect_error("FILE_REPLACED", lambda: _verify_fstat_unchanged(st_ok, _FakeStat(stat.S_IFREG | 0o644, 42, 7, 17, 123456789), 16, target_p))
        _expect_error("FILE_REPLACED", lambda: _verify_fstat_unchanged(st_ok, _FakeStat(stat.S_IFREG | 0o644, 42, 7, 16, 123456790), 16, target_p))
        _expect_error("FILE_REPLACED", lambda: _verify_fstat_unchanged(st_ok, st_ok, 15, target_p))
        passed.append("T20_P2_01_FSTAT_SIZE_MTIME_MISMATCH")

        # T21 (P2-03): Composite True vacuity, generalized `show ... from`, inner binder colon, Fin 0 vacuity
        vac_probes = (
            "namespace GLGaugeTheory\ntheorem badV1 : True ∧ True := ⟨trivial, trivial⟩\nend GLGaugeTheory\n",
            "namespace GLGaugeTheory\ntheorem badV2 : 1 = 0 ∨ (show (Prop : Type 0) from True) := Or.inr trivial\nend GLGaugeTheory\n",
            "namespace GLGaugeTheory\ntheorem badV3 : ∃ c : Nat, True := ⟨0, trivial⟩\nend GLGaugeTheory\n",
            "namespace GLGaugeTheory\ntheorem badV4 (x : Fin 0) : 1 = 2 := Fin.elim0 x\nend GLGaugeTheory\n",
        )
        for probe in vac_probes:
            _expect_error("LEAN_VACUOUS_TRUE_THEOREM", lambda p=probe: _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", p))
        passed.append("T21_P2_03_VACUITY_AND_COLON_SCAN")

        # T22 (P2-04): Indented declarations and nested namespace stack
        nested_ns_src = (
            "namespace Outer\n"
            "  namespace Inner\n"
            "    def nestedDef : Nat := 1\n"
            "  end Inner\n"
            "  theorem outerThm : 1 = 1 := rfl\n"
            "end Outer\n"
        )
        ns_res = _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", nested_ns_src)
        require(
            ns_res["decls"] == ["Outer.Inner.nestedDef", "Outer.outerThm"]
            and ns_res["theorems"] == ["Outer.outerThm"],
            "R5_P2_04_NAMESPACE_STACK",
            f"Unexpected nested namespace scan: {ns_res!r}",
        )
        passed.append("T22_P2_04_INDENTED_DECL_AND_NESTED_NAMESPACE")

        # T23 (P2-05): Recursive lexer state inside s!"{...}" interpolation expressions
        bad_interp_src = 'namespace GLGaugeTheory\ndef badInterp : String := s!"a { /- } -/ "}" ++ sorry } b"\nend GLGaugeTheory\n'
        _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", bad_interp_src))
        ok_interp_src = 'namespace GLGaugeTheory\ndef okInterp : String := s!"a { "}" } sorry"\nend GLGaugeTheory\n'
        ok_interp_res = _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", ok_interp_src)
        require(ok_interp_res["decls"] == ["GLGaugeTheory.okInterp"], "R5_P2_05_OK_INTERP", f"Unexpected interp result: {ok_interp_res!r}")
        unterm_interp_src = 'namespace GLGaugeTheory\ndef badUnterm : String := s!"a { 1\n'
        _expect_error("LEAN_UNTERMINATED_INTERP_STRING", lambda: lex_clean_lean_source(unterm_interp_src, mask_literals=True))
        unterm_interp_src2 = 'namespace GLGaugeTheory\ndef badUnterm2 : String := s!"a { 1 } b\n'
        _expect_error("LEAN_UNTERMINATED_INTERP_STRING", lambda: lex_clean_lean_source(unterm_interp_src2, mask_literals=True))
        passed.append("T23_P2_05_INTERP_STRING_NESTED_STATE")

        # T24 (P2-06 + R2-P2-02): AST ban on ast.Div, /=, disallowed math.*/sys.*, sys.modules, frame attrs, dynamic roots/calls
        _expect_error("HYGIENE_FORBIDDEN_DIV_OP", lambda: _audit_python_source_ast("x = 1 / 2\n", "<probe>"))
        _expect_error("HYGIENE_FORBIDDEN_DIV_OP", lambda: _audit_python_source_ast("x = 1\nx /= 2\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_MATH_ATTR", lambda: _audit_python_source_ast("import math\nx = math.sqrt(2)\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_ATTR_CALL", lambda: _audit_python_source_ast("x = builtins.float(1)\n", "<probe>"))
        _expect_error("HYGIENE_MATH_IN_PURE_Q", lambda: _audit_python_source_ast("import math\ndef verify_gl_gauge_oracle():\n    return math.isfinite(1)\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_DUNDER_ATTR", lambda: _audit_python_source_ast('import sys\nx = sys.modules["math"]\n', "<probe>"))
        _expect_error("HYGIENE_BANNED_DYNAMIC_ATTR_ROOT", lambda: _audit_python_source_ast('import sys\nx = sys.modules["math"].sqrt(2)\n', "<probe>"))
        _expect_error("HYGIENE_BANNED_DUNDER_ATTR", lambda: _audit_python_source_ast("import sys\nx = sys._getframe().f_globals\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_DUNDER_ATTR", lambda: _audit_python_source_ast("import sys\nx = sys._getframe()\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_SYS_ATTR", lambda: _audit_python_source_ast("import sys\nsys.exit(0)\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_DYNAMIC_ATTR_ROOT", lambda: _audit_python_source_ast('x = d["math"].sqrt(2)\n', "<probe>"))
        _expect_error("HYGIENE_BANNED_DYNAMIC_ATTR_ROOT", lambda: _audit_python_source_ast("x = get_mod().sqrt(2)\n", "<probe>"))
        _expect_error("HYGIENE_BANNED_DYNAMIC_CALL", lambda: _audit_python_source_ast('x = d["fn"](1)\n', "<probe>"))
        _expect_error("HYGIENE_BANNED_CALL", lambda: _audit_python_source_ast("f = float\n", "<probe>"))
        passed.append("T24_P2_06_R2_P2_02_AST_DIV_SYS_MODULES_AND_DYNAMIC_ROOT_BANS")

        # T25 (P2-11): Typed INVALID_UTF8 error in workspace hygiene walk
        utf8_dir = tmp_misc.joinpath("hyg_utf8")
        os.makedirs(utf8_dir, mode=0o755, exist_ok=True)
        bad_utf8_p = utf8_dir.joinpath("bad_utf8.txt")
        udfd, ulf = _open_parent_dirfd_nofollow(bad_utf8_p)
        ufd = os.open(ulf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=udfd)
        try:
            os.write(ufd, b"\xff\xfe\x00\x80")
        finally:
            os.close(ufd)
            os.close(udfd)
        _expect_error("INVALID_UTF8", lambda: audit_workspace_and_self_hygiene(utf8_dir, arm_dir.joinpath("verify_gl_gauge.py")))
        passed.append("T25_P2_11_HYGIENE_INVALID_UTF8")

        # T26 (R2-P1-01): Command-prefix / where / non-leading decl rejection + live Lean full-env unaudited const detection
        prefix_probes = (
            ("LEAN_FORBIDDEN_TOKEN", "namespace GLGaugeTheory\nopen Nat in theorem sneakyOpen : 1 = 1 := rfl\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_TOKEN", "namespace GLGaugeTheory\npartial def sneakyPartial (n : Nat) : Nat := n\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_TOKEN", "namespace GLGaugeTheory\nscoped def sneakyScoped : Nat := 1\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_TOKEN", "namespace GLGaugeTheory\nlocal def sneakyLocal : Nat := 1\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_TOKEN", "namespace GLGaugeTheory\nmutual\n  def sneakyA : Nat := 1\nend\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_WHERE", "namespace GLGaugeTheory\ndef sneakyWhere (n : Nat) : Nat := aux n\nwhere\n  aux (k : Nat) : Nat := k\nend GLGaugeTheory\n"),
            ("LEAN_FORBIDDEN_WHERE", "namespace GLGaugeTheory\ntheorem sneakyThmWhere : 1 = 1 := by\n  exact rfl\nwhere\n  aux : Nat := 1\nend GLGaugeTheory\n"),
            ("LEAN_NON_LEADING_DECL", "namespace GLGaugeTheory\nnamespace Inner theorem sneakyInline : 1 = 1 := rfl\nend Inner\nend GLGaugeTheory\n"),
        )
        for exp_code, probe in prefix_probes:
            _expect_error(exp_code, lambda p=probe: _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", p))
        _expect_error("LEAN_NON_LEADING_DECL", lambda: _extract_theorem_signature_spans("namespace Foo theorem sneakySpan : 1 = 1 := rfl\n"))
        # Live Lean full-env tamper check: inject `open Nat in theorem sneakyOpenDecl` bypassing static audit -> full-env audit catches it
        def t26_live_mut(tmp: Path) -> None:
            p = tmp.joinpath("GLGaugeTheory/FieldQ.lean")
            txt = read_lf_utf8(p)
            atomic_write_lf_utf8(p, txt.replace("end GLGaugeTheory", "open Nat in theorem sneakyOpenDecl : 1 = 1 := rfl\nend GLGaugeTheory", 1))
        with_tmp_lean_copy(t26_live_mut, lambda tmp: _expect_error("LIVE_LEAN_UNAUDITED_ENV_CONST", lambda: run_live_lean_verification(tmp, decls_now)))
        passed.append("T26_R2_P1_01_COMMAND_PREFIX_AND_FULL_ENV_AUDIT")

        # T27 (R2-P2-01,03,05,06,07): dirfd no-leak, #check ban, _remove_tmp_tree symlink guard, strict lakefile, strict pass is True
        proc_fd = Path("/proc/self/fd")
        fd_before = len(os.listdir(proc_fd)) if proc_fd.is_dir() else -1
        _expect_error("PATH_BAD_SEGMENT", lambda: _open_parent_dirfd_nofollow(Path("/tmp/../etc/passwd")))
        if fd_before >= 0:
            fd_after = len(os.listdir(proc_fd))
            require(fd_after == fd_before, "R5_R2_P2_01_FD_LEAK", f"dirfd leaked on PATH_BAD_SEGMENT: before={fd_before}, after={fd_after}")

        _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", "namespace GLGaugeTheory\n#check Nat\nend GLGaugeTheory\n"))
        ok_comment_check = _audit_lean_file_static("GLGaugeTheory/FieldQ.lean", "namespace GLGaugeTheory\n-- #check Nat\ndef okCommentCheck : Nat := 1\nend GLGaugeTheory\n")
        require(ok_comment_check["decls"] == ["GLGaugeTheory.okCommentCheck"], "R5_R2_P2_03_COMMENT_CHECK", "Commented #check falsely rejected")

        sym_target_dir = tmp_misc.joinpath("sym_target_dir")
        os.makedirs(sym_target_dir, mode=0o755, exist_ok=True)
        sym_sentinel = sym_target_dir.joinpath("keep.txt")
        atomic_write_lf_utf8(sym_sentinel, "keep\n")
        sym_dir_link = tmp_misc.joinpath("sym_dir_link")
        os.symlink(sym_target_dir, sym_dir_link)
        _expect_error("TMP_DELETE_SYMLINK", lambda: _remove_tmp_tree(sym_dir_link))
        require(sym_sentinel.exists(), "R5_R2_P2_05_SYMLINK_FOLLOWED", "_remove_tmp_tree followed symlink root")

        _expect_error("LAKEFILE_BAD_LICENSE", lambda: _parse_lakefile_toml_strict('name = "GLGaugeTheory"\nversion = "0.1.0"\ndefaultTargets = ["GLGaugeTheory"]\n[[lean_lib]]\nname = "GLGaugeTheory"\nglobs = ["GLGaugeTheory", "GLGaugeTheory.*"]\n'))
        _expect_error("LAKEFILE_BAD_VERSION", lambda: _parse_lakefile_toml_strict('name = "GLGaugeTheory"\nversion = "bad"\nlicense = "Apache-2.0"\ndefaultTargets = ["GLGaugeTheory"]\n[[lean_lib]]\nname = "GLGaugeTheory"\nglobs = ["GLGaugeTheory", "GLGaugeTheory.*"]\n'))
        _expect_error("LAKEFILE_BAD_DEFAULT_TARGETS", lambda: _parse_lakefile_toml_strict('name = "GLGaugeTheory"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndefaultTargets = ["Other"]\n[[lean_lib]]\nname = "GLGaugeTheory"\nglobs = ["GLGaugeTheory", "GLGaugeTheory.*"]\n'))
        _expect_error("LAKEFILE_BAD_GLOBS", lambda: _parse_lakefile_toml_strict('name = "GLGaugeTheory"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndefaultTargets = ["GLGaugeTheory"]\n[[lean_lib]]\nname = "GLGaugeTheory"\nglobs = ["GLGaugeTheory"]\n'))

        strict_cnt = _count_r5_scientific_passed({"a": {"pass": True}, "b": {"pass": 1}, "c": {"pass": "true"}, "d": {"pass": False}})
        require(strict_cnt == 1, "R5_R2_P2_07_STRICT_BOOL", f"Expected strict pass count 1, got {strict_cnt}")
        bad_int_bool_arm = tmp_misc.joinpath("bad_int_bool_arm")
        os.makedirs(bad_int_bool_arm, mode=0o755, exist_ok=True)
        bad_int_v = dict(rederived_static)
        bad_int_v["overall_pass"] = 1
        atomic_write_lf_utf8(bad_int_bool_arm.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_int_v))
        atomic_write_lf_utf8(bad_int_bool_arm.joinpath("STAGE1_REPORT.md"), static_report)
        _expect_error("VERDICT_BAD_BOOL_TYPE", lambda: verify_verdict_and_report_parity(bad_int_bool_arm, rederived_static))
        passed.append("T27_R2_P2_HARDENING_CONTROLS")

        misc_failed = False
    finally:
        _remove_tmp_tree(tmp_misc, ignore_os_errors=misc_failed)

    return {"negative_tamper_controls_passed": len(passed), "controls": passed}


# ==========================================================================
# Section 10: CLI Entrypoint
# ==========================================================================

def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    arm_dir = Path(__file__).resolve().parent

    do_generate = "--generate" in args
    do_check = "--check" in args
    do_test = "--test" in args
    use_static = "--static-lean" in args
    use_live = "--live-lean" in args
    use_standalone = "--standalone" in args
    require_exp_anchors = "--require-expedition-anchors" in args
    known_flags = {
        "--generate",
        "--check",
        "--test",
        "--live-lean",
        "--static-lean",
        "--standalone",
        "--require-expedition-anchors",
    }
    unknown = [a for a in args if a not in known_flags]
    require(len(unknown) == 0, "CLI_UNKNOWN_ARGS", f"Unknown args: {unknown}")
    require(not (use_static and use_live), "CLI_CONFLICT_FLAGS", "Cannot pass both --live-lean and --static-lean")
    require(
        not (use_standalone and require_exp_anchors),
        "CLI_CONFLICT_FLAGS",
        "Cannot pass both --standalone and --require-expedition-anchors",
    )

    if not do_generate and not do_check and not do_test:
        do_check = True
    run_live_lean = not use_static
    anchor_policy = "standalone" if use_standalone else ("require_expedition" if require_exp_anchors else "auto")

    if do_generate:
        verdict = build_stage1_verdict(arm_dir, run_live_lean=run_live_lean, anchor_policy=anchor_policy)
        atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_VERDICT.json"), formatted_json_text(verdict))
        atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_REPORT.md"), render_stage1_report(verdict))
        verify_verdict_and_report_parity(arm_dir, verdict)
        summary = {
            "mode": "generate",
            "axiom_verification_mode": verdict["axiom_verification_mode"],
            "anchor_mode": verdict["anchor_mode"],
            "overall_pass": verdict["overall_pass"],
            "decls": verdict["lean_static_audit"]["total_explicit_decls"],
            "theorems": verdict["lean_static_audit"]["total_theorems"],
            "payload_sha256": verdict["payload_sha256"],
        }
        sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
        return 0 if verdict["overall_pass"] is True else 1

    out: dict[str, Any] = {}
    check_pass = True
    if do_check:
        verdict = build_stage1_verdict(arm_dir, run_live_lean=run_live_lean, anchor_policy=anchor_policy)
        verify_verdict_and_report_parity(arm_dir, verdict)
        check_pass = verdict["overall_pass"] is True
        out["check"] = {
            "axiom_verification_mode": verdict["axiom_verification_mode"],
            "anchor_mode": verdict["anchor_mode"],
            "overall_pass": verdict["overall_pass"],
            "decls": verdict["lean_static_audit"]["total_explicit_decls"],
            "theorems": verdict["lean_static_audit"]["total_theorems"],
            "live_audited_decls": verdict["lean_live_audit"]["audited_decls"] if verdict["lean_live_audit"] else 0,
            "r5_scientific_passed": _count_r5_scientific_passed(verdict["r5_scientific_controls"]),
            "payload_sha256": verdict["payload_sha256"],
        }
    if do_test:
        out["test"] = run_r5_negative_tamper_suite(arm_dir)

    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    return 0 if check_pass is True else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        sys.stderr.write(f"VERIFICATION_ERROR {exc.code}: {exc.message}\n")
        raise SystemExit(2)
