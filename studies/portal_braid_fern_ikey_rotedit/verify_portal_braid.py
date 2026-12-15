#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-stdlib independent verifier and mutation test harness for the portal-braid study.

Runs identically under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`
with zero third-party dependencies and zero bare `assert` statements.

Checks:
  1. Strict JSON integrity (no duplicate keys, no NaN/Inf, every artifact < 700 KiB),
     AST no-bare-assert hygiene, zero host-path / internal-ID leakage, and source structure.
  2. Independent exact-Fraction / integer / stdlib mathematical oracles for:
     - FERN zero-homogeneous scale invariance and dual-bank -ln 2 measure conservation
     - Exact rational Cayley SO(3)/SO(4) norm and inner-product preservation
     - Exact NVFP4 E2M1 round-to-nearest ties-to-even midpoint symmetry
     - Exact rank-1 intercept fold C_linear = C_affine + b m^T
     - Exact Woodbury-Tikhonov ceiling 4 * lam * sigma^2 <= (sigma^2 + lam)^2 & strict damping
     - Exact post-MLP RMSNorm tangent projector kernel (||u||^2 I - u u^T) u = 0 & pre-inversion
     - Exact Cayley-Menger Gram determinant >= 0, collinearity iff, & algebraic Heron equivalence
     - Pure-stdlib independent recomputation of the 2,400-sequence Reasoning-Flow zero-LLM
       cross-topic / cross-language |d2(char_len)| separation via exact inclusion-exclusion
  3. Pure-Init Lean 4.36.0 static and manifest audit (0 Mathlib, 0 sorry, 0 axiom, 0 omega,
     0 native_decide, full VerifyAxioms coverage across all public theorems).
  4. Optional `--run-mutations` non-vacuous 22-mutant source/artifact kill suite.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent
MAX_ARTIFACT_BYTES = 700 * 1024

FORBIDDEN_PATH_PATTERNS = (
    re.compile("/" + "home" + r"/[A-Za-z0-9_.-]+/"),
    re.compile("/" + "Users" + r"/[A-Za-z0-9_.-]+/"),
)
FORBIDDEN_INTERNAL_ID_PATTERNS = (
    re.compile(r"\b" + "Track" + r"[-_ ]?S\d+\b"),
    re.compile(r"\b" + "EXP" + r"-Q\d+\b"),
    re.compile(r"\b" + "EXP" + "-PORTALS-"),
    re.compile(r"\b" + "KG" + r"-[A-Z0-9]+\b"),
    re.compile(r"\b" + "SOP" + r"-\d+\b"),
    re.compile(r"\b" + "CS" + r"-\d+\b"),
    re.compile(r"\b" + "AUDIT" + r"-[A-Z0-9_-]+\b"),
    re.compile(r"\b" + "P6" + r"[23]\d\b"),
)


class VerificationError(RuntimeError):
    """Raised when any verification invariant fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError(f"Duplicate JSON key detected: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite(token: str) -> Any:
    raise VerificationError(f"Non-finite JSON constant detected: {token!r}")


def _load_strict_json(path: Path) -> Any:
    raw = path.read_bytes()
    _require(len(raw) < MAX_ARTIFACT_BYTES, f"Artifact {path.name} exceeds 700 KiB ({len(raw)} bytes)")
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite,
    )


# ==============================================================================
# 1. Pure-Fraction Exact Mathematical Oracles (Zero Shared Code)
# ==============================================================================


def _q_dot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def _q_matvec(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [_q_dot(row, x) for row in a]


def _q_solve_linear(mat: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Exact Gaussian elimination over Q (Fraction) with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        _require(piv is not None, "Singular matrix in exact Q solver")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv_val
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0:
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def run_exact_rational_oracles() -> dict[str, Any]:
    """Verify every core algebraic theorem in exact rational arithmetic (Q)."""
    # A1. Zero-homogeneous anchor scale invariance: s(alpha * h) == s(h)
    x0 = [Fraction(3, 5), Fraction(-7, 4), Fraction(2, 3), Fraction(11, 6)]
    h = [Fraction(2, 1), Fraction(-5, 3), Fraction(1, 4), Fraction(7, 2)]
    inv_rms_h = Fraction(5, 9)
    w_mat = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 5), Fraction(2, 7)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(-2, 5), Fraction(1, 3)],
        [Fraction(-1, 6), Fraction(2, 3), Fraction(1, 4), Fraction(-1, 2)],
        [Fraction(1, 3), Fraction(-1, 5), Fraction(3, 7), Fraction(1, 2)],
    ]
    rms_x0 = Fraction(13, 8)

    def _anchor(inv_s: Fraction, vec: list[Fraction]) -> list[Fraction]:
        hn = [inv_s * vi for vi in vec]
        wh = _q_matvec(w_mat, hn)
        return [xi + rms_x0 * wi for xi, wi in zip(x0, wh)]

    s_base = _anchor(inv_rms_h, h)
    for alpha in (Fraction(1, 7), Fraction(3, 5), Fraction(11, 2), Fraction(100, 1)):
        s_scaled = _anchor(inv_rms_h / alpha, [alpha * hi for hi in h])
        _require(s_scaled == s_base, f"Zero-homogeneous invariance failed for alpha={alpha}")

    # A2. Dual-bank -ln 2 measure conservation: (1/2)w + (1/2)w == w, w + w > w
    for w in (Fraction(1, 13), Fraction(7, 4), Fraction(99, 10)):
        _require(Fraction(1, 2) * w + Fraction(1, 2) * w == w, "Dual-bank half conservation failed")
        _require(w + w > w, "Dual-bank unscaled inflation failed")
    _require(abs(math.exp(-math.log(2.0)) - 0.5) < 1e-15, "exp(-ln 2) != 0.5")

    # A3. Exact Cayley SO(4) norm and dot preservation over Q
    skew4 = [
        [Fraction(0), Fraction(2, 3), Fraction(-1, 5), Fraction(3, 4)],
        [Fraction(-2, 3), Fraction(0), Fraction(4, 7), Fraction(-1, 2)],
        [Fraction(1, 5), Fraction(-4, 7), Fraction(0), Fraction(5, 6)],
        [Fraction(-3, 4), Fraction(1, 2), Fraction(-5, 6), Fraction(0)],
    ]
    n4 = 4
    i_plus_a = [[(Fraction(1) if r == c else Fraction(0)) + skew4[r][c] for c in range(n4)] for r in range(n4)]
    i_minus_a = [[(Fraction(1) if r == c else Fraction(0)) - skew4[r][c] for c in range(n4)] for r in range(n4)]
    v1 = [Fraction(3, 2), Fraction(-1, 4), Fraction(5, 3), Fraction(-7, 5)]
    v2 = [Fraction(-2, 7), Fraction(9, 4), Fraction(-1, 3), Fraction(4, 5)]
    y1 = _q_solve_linear(i_plus_a, v1)
    y2 = _q_solve_linear(i_plus_a, v2)
    z1 = _q_matvec(i_minus_a, y1)
    z2 = _q_matvec(i_minus_a, y2)
    _require(_q_dot(z1, z1) == _q_dot(v1, v1), "Cayley SO(4) normSq preservation failed")
    _require(_q_dot(z1, z2) == _q_dot(v1, v2), "Cayley SO(4) dot preservation failed")

    # A4. E2M1 RTNE midpoint exactness
    e2m1_ties = (
        (0.25, 0.0),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (5.0, 4.0),
    )
    for x_mid, expected in e2m1_ties:
        for sgn in (-1.0, 1.0):
            ax = abs(sgn * x_mid)
            q = 0.0
            if ax > 0.25:
                q = 0.5
            if ax >= 0.75:
                q = 1.0
            if ax > 1.25:
                q = 1.5
            if ax >= 1.75:
                q = 2.0
            if ax > 2.5:
                q = 3.0
            if ax >= 3.5:
                q = 4.0
            if ax > 5.0:
                q = 6.0
            _require(sgn * q == sgn * expected, f"E2M1 tie mismatch at {sgn * x_mid}")

    # B1. Rank-1 intercept fold & Woodbury-Tikhonov exact ceiling in Q
    c_aff = [
        [Fraction(1, 2), Fraction(-3, 4), Fraction(2, 5)],
        [Fraction(-1, 3), Fraction(5, 6), Fraction(1, 7)],
    ]
    b_vec = [Fraction(7, 8), Fraction(-5, 9)]
    m_vec = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    # Choose a with m^T a = 1
    a_vec = [Fraction(1), Fraction(1), Fraction(1)]
    _require(_q_dot(m_vec, a_vec) == Fraction(1), "Setup invariant m^T a = 1 failed")
    c_lin = [[c_aff[r][c] + b_vec[r] * m_vec[c] for c in range(3)] for r in range(2)]
    lhs_fold = _q_matvec(c_lin, a_vec)
    rhs_fold = [v + bi for v, bi in zip(_q_matvec(c_aff, a_vec), b_vec)]
    _require(lhs_fold == rhs_fold, "Rank-1 intercept fold failed in Q")

    for lam in (Fraction(1, 16), Fraction(1, 4), Fraction(3, 2)):
        for sig in (Fraction(1, 100), Fraction(1, 4), Fraction(1, 2), Fraction(2, 1), Fraction(7, 3)):
            wt = sig / (sig * sig + lam)
            _require(4 * lam * sig * sig <= (sig * sig + lam) ** 2, "WT square-free ceiling failed")
            _require(wt * wt <= Fraction(1, 4) / lam, "WT squared bound failed")
            _require(wt < Fraction(1) / sig, "WT strict damping vs pinv failed")
        # Exact peak at sigma^2 = lambda for perfect-square lambda = 1/16, 1/4
        if lam == Fraction(1, 4):
            sig_pk = Fraction(1, 2)
            _require(4 * lam * sig_pk * sig_pk == (sig_pk * sig_pk + lam) ** 2, "WT peak sharpness failed")

    # B2. RMSNorm tangent projector kernel, orthogonality, idempotence, and pre-inversion in Q
    u_vec = [Fraction(2), Fraction(-1), Fraction(3), Fraction(1)]
    v_vec = [Fraction(-3), Fraction(5), Fraction(2), Fraction(-4)]
    u2 = _q_dot(u_vec, u_vec)

    def _p_u(w: list[Fraction]) -> list[Fraction]:
        uw = _q_dot(u_vec, w)
        return [u2 * wi - uw * ui for ui, wi in zip(u_vec, w)]

    _require(_p_u(u_vec) == [Fraction(0)] * 4, "Tangent projector did not annihilate radial vector u")
    _require(_p_u([Fraction(7, 3) * ui for ui in u_vec]) == [Fraction(0)] * 4, "Tangent projector failed on c*u")
    pv = _p_u(v_vec)
    _require(_q_dot(u_vec, pv) == Fraction(0), "Tangent projection not orthogonal to u")
    _require(_p_u(pv) == [u2 * pi for pi in pv], "Tangent projector idempotence failed")
    # Pre-inversion recovery: (1 / ||u||^2) P_u(v_tan) == v_tan for v_tan = pv
    _require([pi / u2 for pi in _p_u(pv)] == pv, "Tangent pre-inversion recovery failed")

    # C1. Cayley-Menger Gram determinant >= 0, collinear iff, and exact Heron algebraic equivalence in Q
    triples_q = [
        ([Fraction(1), Fraction(2), Fraction(-1)], [Fraction(-2), Fraction(3), Fraction(4)]),
        ([Fraction(5, 7), Fraction(-3, 11), Fraction(2, 9)], [Fraction(15, 7), Fraction(-9, 11), Fraction(6, 9)]),
        ([Fraction(1, 10000), Fraction(1), Fraction(0)], [Fraction(1, 10000), Fraction(1) + Fraction(1, 100000000), Fraction(0)]),
    ]
    for idx, (uq, vq) in enumerate(triples_q):
        a_sq = _q_dot(uq, uq)
        b_sq = _q_dot(vq, vq)
        uv = _q_dot(uq, vq)
        wq = [x + y for x, y in zip(uq, vq)]
        c_sq = _q_dot(wq, wq)
        gram = a_sq * b_sq - uv * uv
        _require(gram >= 0, f"Gram determinant negative on triple {idx}")
        if idx == 1:
            _require(gram == 0, "Collinear triple did not yield Gram == 0")
        else:
            _require(gram > 0, f"Non-collinear triple {idx} yielded Gram == 0")
        heron_poly = 2 * (a_sq * b_sq + b_sq * c_sq + c_sq * a_sq) - (a_sq * a_sq + b_sq * b_sq + c_sq * c_sq)
        _require(heron_poly == 4 * gram, f"Heron-Gram exact algebraic equivalence failed on triple {idx}")

    return {"rational_oracles_passed": 8}


# ==============================================================================
# 2. Pure-Stdlib Independent Reasoning-Flow Surface Recomputation
# ==============================================================================


def _interp_100(vals: list[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return [0.0] * 100
    if n == 1:
        return [vals[0]] * 100
    out: list[float] = []
    scale = (n - 1) / 99.0
    for k in range(100):
        pos = k * scale
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        out.append(vals[lo] * (1.0 - frac) + vals[hi] * frac)
    return out


def _zscore_vec(vec: list[float]) -> list[float]:
    mu = sum(vec) / float(len(vec))
    xc = [x - mu for x in vec]
    nr = math.sqrt(sum(x * x for x in xc))
    if nr <= 1e-12:
        return [0.0] * len(vec)
    return [x / nr for x in xc]


def verify_reasoning_flow_stdlib(surface_path: Path, summary_c2: dict[str, Any]) -> dict[str, Any]:
    """Independently verify all counts and cross-topic/cross-language |d2(char_len)| in pure stdlib."""
    payload = _load_strict_json(surface_path)
    records = payload["records"]
    _require(len(records) == 2400, f"Expected 2400 NL records, found {len(records)}")

    total_steps = 0
    for idx, rec in enumerate(records):
        rl = rec["r"]
        sl = rec["s"]
        _require(len(rl) == len(sl) and len(rl) >= 3, f"Malformed step lengths at record {idx}")
        total_steps += len(rl)
        for a, b in zip(rl, sl):
            _require(isinstance(a, int) and isinstance(b, int) and a >= b >= 0, f"Invalid char len at record {idx}")

    _require(total_steps == 27360, f"Expected 27360 total steps, got {total_steps}")
    _require(int(payload["prefix_bracket_steps"]) == 27360, "prefix_bracket_steps mismatch")
    _require(int(payload["body_backref_sequences"]) == 1228, "body_backref_sequences mismatch")
    _require(int(payload["body_backref_steps"]) == 5732, "body_backref_steps mismatch")

    sc = summary_c2["surface_counts"]
    _require(sc["n_nl_sequences"] == 2400, "SUMMARY n_nl_sequences mismatch")
    _require(sc["n_steps"] == 27360, "SUMMARY n_steps mismatch")
    _require(sc["prefix_bracket_steps"] == 27360, "SUMMARY prefix_bracket_steps mismatch")
    _require(sc["body_backref_sequences"] == 1228, "SUMMARY body_backref_sequences mismatch")
    _require(sc["body_backref_steps"] == 5732, "SUMMARY body_backref_steps mismatch")

    # Independent pure-stdlib inclusion-exclusion check of cross-topic & cross-language separation
    # on raw |d2(char_len)|!
    logic_map = {k: i for i, k in enumerate(sorted({r["l"] for r in records}))}
    topic_map = {k: i for i, k in enumerate(sorted({r["t"] for r in records}))}
    lang_map = {k: i for i, k in enumerate(sorted({r["g"] for r in records}))}
    n_l = len(logic_map)
    n_t = len(topic_map)
    n_g = len(lang_map)

    # Accumulate cell sums for all pairs and same-logic pairs via inclusion-exclusion.
    grid = 100
    # Global sums over (t, g)
    g_all = [0.0] * grid
    g_top = [[0.0] * grid for _ in range(n_t)]
    g_lang = [[0.0] * grid for _ in range(n_g)]
    g_tl = [[[0.0] * grid for _ in range(n_g)] for _ in range(n_t)]
    c_all = 0
    c_top = [0] * n_t
    c_lang = [0] * n_g
    c_tl = [[0] * n_g for _ in range(n_t)]

    # Per-logic sums over (l, t, g)
    l_all = [[0.0] * grid for _ in range(n_l)]
    l_top = [[[0.0] * grid for _ in range(n_t)] for _ in range(n_l)]
    l_lang = [[[0.0] * grid for _ in range(n_g)] for _ in range(n_l)]
    l_tl = [[[[0.0] * grid for _ in range(n_g)] for _ in range(n_t)] for _ in range(n_l)]
    cl_all = [0] * n_l
    cl_top = [[0] * n_t for _ in range(n_l)]
    cl_lang = [[0] * n_g for _ in range(n_l)]
    cl_tl = [[[0] * n_g for _ in range(n_t)] for _ in range(n_l)]

    for rec in records:
        li = logic_map[rec["l"]]
        ti = topic_map[rec["t"]]
        gi = lang_map[rec["g"]]
        rl = rec["r"]
        d2 = [float(abs(rl[j + 1] - 2 * rl[j] + rl[j - 1])) for j in range(1, len(rl) - 1)]
        z = _zscore_vec(_interp_100(d2))

        c_all += 1
        c_top[ti] += 1
        c_lang[gi] += 1
        c_tl[ti][gi] += 1
        cl_all[li] += 1
        cl_top[li][ti] += 1
        cl_lang[li][gi] += 1
        cl_tl[li][ti][gi] += 1

        ga = g_all
        gt = g_top[ti]
        gl = g_lang[gi]
        gtl = g_tl[ti][gi]
        la = l_all[li]
        lt = l_top[li][ti]
        ll = l_lang[li][gi]
        ltl = l_tl[li][ti][gi]
        for k in range(grid):
            zk = z[k]
            ga[k] += zk
            gt[k] += zk
            gl[k] += zk
            gtl[k] += zk
            la[k] += zk
            lt[k] += zk
            ll[k] += zk
            ltl[k] += zk

    def _sq_sum(v: list[float]) -> float:
        return sum(x * x for x in v)

    tot_c = (
        _sq_sum(g_all)
        - sum(_sq_sum(v) for v in g_top)
        - sum(_sq_sum(v) for v in g_lang)
        + sum(_sq_sum(g_tl[t][g]) for t in range(n_t) for g in range(n_g))
    )
    tot_m = (
        c_all * c_all
        - sum(x * x for x in c_top)
        - sum(x * x for x in c_lang)
        + sum(c_tl[t][g] * c_tl[t][g] for t in range(n_t) for g in range(n_g))
    )

    same_c = (
        sum(_sq_sum(v) for v in l_all)
        - sum(_sq_sum(l_top[li][t]) for li in range(n_l) for t in range(n_t))
        - sum(_sq_sum(l_lang[li][g]) for li in range(n_l) for g in range(n_g))
        + sum(_sq_sum(l_tl[li][t][g]) for li in range(n_l) for t in range(n_t) for g in range(n_g))
    )
    same_m = (
        sum(x * x for x in cl_all)
        - sum(cl_top[li][t] * cl_top[li][t] for li in range(n_l) for t in range(n_t))
        - sum(cl_lang[li][g] * cl_lang[li][g] for li in range(n_l) for g in range(n_g))
        + sum(cl_tl[li][t][g] * cl_tl[li][t][g] for li in range(n_l) for t in range(n_t) for g in range(n_g))
    )
    diff_c = tot_c - same_c
    diff_m = tot_m - same_m
    same_r = same_c / float(same_m)
    diff_r = diff_c / float(diff_m)
    sep = same_r - diff_r

    reported = summary_c2["zero_llm_signals"]["raw_abs_d2_char_len"]
    _require(
        abs(same_r - reported["cross_topic_cross_lang_same_logic_r"]) < 1e-4,
        f"Stdlib recomputed same_r={same_r:.6f} disagrees with SUMMARY {reported['cross_topic_cross_lang_same_logic_r']}",
    )
    _require(
        abs(diff_r - reported["cross_topic_cross_lang_diff_logic_r"]) < 1e-4,
        f"Stdlib recomputed diff_r={diff_r:.6f} disagrees with SUMMARY {reported['cross_topic_cross_lang_diff_logic_r']}",
    )
    _require(
        abs(sep - reported["cross_topic_cross_lang_separation"]) < 1e-4,
        f"Stdlib recomputed sep={sep:.6f} disagrees with SUMMARY {reported['cross_topic_cross_lang_separation']}",
    )
    return {
        "stdlib_recomputed_raw_d2_same_r": round(same_r, 5),
        "stdlib_recomputed_raw_d2_diff_r": round(diff_r, 5),
        "stdlib_recomputed_raw_d2_sep": round(sep, 5),
    }


# ==============================================================================
# 3. Summary Quantitative Gates, Hygiene, & Pure-Init Lean Static Audit
# ==============================================================================


def _strip_lean_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments.
    out = re.sub(r"/-.*?-/", " ", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def verify_lean_static(lean_dir: Path) -> dict[str, Any]:
    """Static verification of Pure-Init Lean 4.36.0 package & VerifyAxioms coverage."""
    tc = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    _require(tc == "leanprover/lean4:v4.36.0", f"Unexpected lean-toolchain: {tc!r}")

    manifest = _load_strict_json(lean_dir / "lake-manifest.json")
    _require(manifest.get("packages") == [], f"Non-empty Lean dependencies: {manifest.get('packages')!r}")

    lakefile = (lean_dir / "lakefile.toml").read_text(encoding="utf-8")
    _require('name = "PortalBraid"' in lakefile, "lakefile.toml missing PortalBraid library")
    _require('name = "VerifyAxioms"' in lakefile, "lakefile.toml missing VerifyAxioms library")

    banned_tokens = (
        ("import Mathlib", re.compile(r"\bimport\s+Mathlib\b")),
        ("sorry", re.compile(r"\bsorry\b")),
        ("axiom", re.compile(r"(?m)^\s*axiom\b")),
        ("omega", re.compile(r"\bomega\b")),
        ("native_decide", re.compile(r"\bnative_decide\b")),
        ("Classical.choice", re.compile(r"\bClassical\.choice\b")),
        ("funext", re.compile(r"\bfunext\b")),
    )

    core_modules = (
        lean_dir / "PortalBraid" / "FernCayley.lean",
        lean_dir / "PortalBraid" / "RidgeWoodbury.lean",
        lean_dir / "PortalBraid" / "RmsNormTangent.lean",
        lean_dir / "PortalBraid" / "CayleyMengerGram.lean",
    )
    all_lean_files = sorted(lean_dir.rglob("*.lean"))
    _require(len(all_lean_files) >= 7, f"Expected >= 7 Lean files, found {len(all_lean_files)}")

    for lf in all_lean_files:
        cleaned = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        for label, pat in banned_tokens:
            _require(pat.search(cleaned) is None, f"Banned Lean token {label!r} in {lf.name}")

    # Collect all public theorem names in the 4 core theorem modules (excluding private/helper lemmas
    # starting with finSum_ or sq_add_).
    core_theorems: list[str] = []
    thm_re = re.compile(r"(?m)^\s*theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b")
    for mf in core_modules:
        cleaned = _strip_lean_comments(mf.read_text(encoding="utf-8"))
        for m in thm_re.finditer(cleaned):
            tname = m.group(1)
            if tname.startswith("finSum_") or tname == "sq_add_sub_four_mul":
                continue
            core_theorems.append(tname)

    _require(len(core_theorems) >= 20, f"Expected >= 20 core public theorems, found {len(core_theorems)}")

    verify_src = (lean_dir / "VerifyAxioms.lean").read_text(encoding="utf-8")
    printed = set(re.findall(r"(?m)^\s*#print\s+axioms\s+PortalBraid\.([A-Za-z_][A-Za-z0-9_']*)\s*$", verify_src))
    missing = [t for t in core_theorems if t not in printed]
    _require(not missing, f"Core theorems missing from VerifyAxioms.lean: {missing}")

    return {
        "lean_toolchain": tc,
        "lean_files": len(all_lean_files),
        "core_public_theorems": len(core_theorems),
        "verify_axioms_declarations": len(printed),
    }


def verify_source_and_hygiene(study_dir: Path) -> dict[str, Any]:
    """Check Python AST (0 bare asserts, required operators) and clean public hygiene."""
    py_files = sorted(study_dir.glob("*.py"))
    _require(len(py_files) >= 2, "Expected at least exp_portal_braid.py and verify_portal_braid.py")

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            _require(not isinstance(node, ast.Assert), f"Bare assert statement forbidden in {pf.name}")

    # Semantic source anchor checks on exp_portal_braid.py (detects silent operator deletions).
    exp_src = (study_dir / "exp_portal_braid.py").read_text(encoding="utf-8")
    exp_tree = ast.parse(exp_src, filename="exp_portal_braid.py")
    func_names = {node.name for node in ast.walk(exp_tree) if isinstance(node, ast.FunctionDef)}
    required_funcs = (
        "quantize_e2m1_rtne",
        "quantize_joint1b_4_6",
        "cayley_so_d",
        "_match_coactivation_graphs_qap",
        "_fit_ridge_with_rank1_fold",
        "_dekker_split",
        "_cayley_menger_dekker_gram",
        "exact_mcnemar_pvalue",
        "holm_bonferroni",
    )
    for fn in required_funcs:
        _require(fn in func_names, f"Required operator function missing from exp_portal_braid.py: {fn}")
    _require("-math.log(2.0)" in exp_src, "Dual-bank -math.log(2.0) measure term missing from exp_portal_braid.py")
    _require("134217729.0" in exp_src, "Dekker 2^27 + 1 exact binary64 split constant missing from exp_portal_braid.py")

    # Public hygiene scan across all text files in the study directory (excluding this verifier's own regex defs).
    scanned_files = 0
    for path in sorted(study_dir.rglob("*")):
        if path.is_dir():
            _require(path.name not in (".lake", "__pycache__"), f"Forbidden build/cache dir in study: {path.name}")
            continue
        _require(not path.is_symlink(), f"Symlink forbidden: {path.name}")
        if path.suffix in (".py", ".lean", ".toml", ".json", ".md", ".sh") or path.name in ("LICENSE", "lean-toolchain"):
            text = path.read_text(encoding="utf-8")
            _require("\r" not in text, f"CRLF line endings forbidden in {path.name}")
            scanned_files += 1
            if path.name == "verify_portal_braid.py":
                continue
            for pat in FORBIDDEN_PATH_PATTERNS:
                _require(pat.search(text) is None, f"Host path leak detected in {path.name}")
            for pat in FORBIDDEN_INTERNAL_ID_PATTERNS:
                _require(pat.search(text) is None, f"Internal ID leak ({pat.pattern}) detected in {path.name}")

    return {"python_files_ast_clean": len(py_files), "hygiene_files_scanned": scanned_files}


def verify_summary_gates(summary: dict[str, Any]) -> dict[str, Any]:
    """Independently re-verify every quantitative kill gate in SUMMARY.json."""
    _require(summary.get("schema") == "portal_braid_fern_ikey_rotedit.v1", "Unexpected SUMMARY schema")
    _require(summary.get("overall_verdict") == "PASS", f"overall_verdict is {summary.get('overall_verdict')!r}")

    # Experiment A
    ea = summary["experiment_a_fern_cayley_nvfp4"]
    _require(ea["verdict"] == "PASS", "Experiment A verdict != PASS")
    _require(ea["zero_homogeneous_max_abs_err"] < 1e-12, "Exp A zero-homogeneous drift too large")
    _require(ea["dual_bank_neg_ln2"]["fp64_neg_ln2_max_err"] < 1e-12, "Exp A FP64 -ln 2 err too large")
    _require(
        ea["depth_unroll"]["unanchored_orth"]["plain_nvfp4"]["1024"]["mean_log10_rms"] > 10.0,
        "Exp A unanchored loop failed to exhibit exponential growth",
    )
    c_nv = ea["depth_unroll"]["cayley_anchored"]["plain_nvfp4"]["1024"]["mean_rel_l2_err"]
    c_j1 = ea["depth_unroll"]["cayley_anchored"]["joint1b_4_6"]["1024"]["mean_rel_l2_err"]
    _require(c_j1 < c_nv < 0.15, f"Exp A Cayley Joint1b ({c_j1}) vs Plain NVFP4 ({c_nv}) gate failed")
    _require(ea["hypothesis_tests"]["unanchored_vs_cayley_log10_rms_t1024"]["holm_p"] < 0.01, "Exp A p0 gate failed")
    _require(ea["hypothesis_tests"]["cayley_plain_nvfp4_vs_joint1b_rel_l2_t1024"]["holm_p"] < 0.01, "Exp A p2 gate failed")

    # Experiment B1
    eb1 = summary["experiment_b1_ikey_woodbury_pinv_cliff"]
    _require(eb1["verdict"] == "PASS", "Experiment B1 verdict != PASS")
    drops = eb1["high_rank_drop_pp_peak_to_512"]
    _require(drops["pinv_lambda0"] > 15.0, f"Exp B1 pinv cliff drop too small: {drops['pinv_lambda0']}")
    for stable_arm in ("woodbury_tikhonov", "paired_procrustes", "unpaired_ikey", "unpaired_ikey_wt"):
        _require(drops[stable_arm] <= 1.5, f"Exp B1 arm {stable_arm} drop {drops[stable_arm]} > 1.5 pp")
    _require(
        eb1["rank_table"]["unpaired_ikey"]["512"]["mean_test_acc_pct"]
        >= 0.90 * eb1["rank_table"]["paired_procrustes"]["512"]["mean_test_acc_pct"],
        "Exp B1 unpaired iKey fell below 90% of paired Procrustes at k=512",
    )
    _require(eb1["hypothesis_tests"]["woodbury_tikhonov_vs_pinv_k512"]["holm_p"] < 0.01, "Exp B1 WT p-value failed")
    _require(eb1["hypothesis_tests"]["unpaired_ikey_vs_pinv_k512"]["holm_p"] < 0.01, "Exp B1 iKey p-value failed")

    # Experiment B2
    eb2 = summary["experiment_b2_rmsnorm_tangent_preinversion"]
    _require(eb2["verdict"] == "PASS", "Experiment B2 verdict != PASS")
    _require(eb2["rank1_intercept_fold_max_abs_err"] < 1e-12, "Exp B2 rank-1 fold err too large")
    arms = eb2["arms"]
    _require(arms["post_norm_naive_ridge"]["mean_heldout_r2"] < 0.45, "Exp B2 naive R^2 not obstructed")
    _require(arms["post_norm_tangent_pinv"]["mean_heldout_r2"] > 0.75, "Exp B2 tangent R^2 too low")
    _require(arms["post_norm_spherical_chord"]["mean_heldout_r2"] > 0.75, "Exp B2 spherical chord R^2 too low")
    _require(arms["post_norm_pure_radial_wall"]["mean_heldout_r2"] <= 0.05, "Exp B2 pure radial wall breached")
    _require(
        arms["post_norm_tangent_pinv"]["mean_flip_transfer_acc_pct"]
        > arms["post_norm_naive_ridge"]["mean_flip_transfer_acc_pct"] + 50.0,
        "Exp B2 flip transfer accuracy lift < 50 pp",
    )
    _require(eb2["hypothesis_tests"]["tangent_pinv_vs_naive_r2"]["holm_p"] < 0.001, "Exp B2 R^2 p-value failed")

    # Experiment C1
    ec1 = summary["experiment_c1_dekker_cayley_menger_cliff"]
    _require(ec1["verdict"] == "PASS", "Experiment C1 verdict != PASS")
    pc1 = ec1["pooled_near_collinear"]
    _require(pc1["n_triples"] == 2000, "Exp C1 n_triples != 2000")
    _require(pc1["dekker_gram_failures"] == 0, "Exp C1 Dekker failures != 0")
    _require(ec1["regimes"]["control_well_cond"]["dekker_gram_failures"] == 0, "Exp C1 control Dekker failures != 0")
    _require(pc1["heron_f32_failures"] > 1500, "Exp C1 Heron float32 failure count unexpectedly low")

    # Experiment C2
    ec2 = summary["experiment_c2_reasoning_flow_deconfound"]
    _require(ec2["verdict"] == "PASS", "Experiment C2 verdict != PASS")
    _require(
        ec2["zero_llm_signals"]["raw_abs_d2_char_len"]["cross_topic_cross_lang_separation"] > 0.45,
        "Exp C2 raw_abs_d2_char_len separation unexpectedly low",
    )
    _require(
        ec2["zero_llm_signals"]["raw_abs_d2_char_len"]["perm_p_1000"] <= 0.001,
        "Exp C2 1000-perm p-value > 0.001",
    )

    # Verified MIT seams
    seams = summary["verified_operator_seams"]
    _require(seams["posttrain_arithmetic"]["license"] == "MIT", "posttrain-arithmetic license check failed")
    _require("MIT" in seams["verifier_susceptibility"]["license"], "verifier-susceptibility license check failed")

    return {"summary_gates_verified": 5}


def verify_directory(study_dir: Path) -> dict[str, Any]:
    summary_path = study_dir / "SUMMARY.json"
    surface_path = study_dir / "reasoning_flow_surface_features.json"
    lean_dir = study_dir / "lean"

    hygiene_info = verify_source_and_hygiene(study_dir)
    summary = _load_strict_json(summary_path)
    gate_info = verify_summary_gates(summary)
    oracle_info = run_exact_rational_oracles()
    rf_info = verify_reasoning_flow_stdlib(surface_path, summary["experiment_c2_reasoning_flow_deconfound"])
    lean_info = verify_lean_static(lean_dir)

    return {
        "verdict": "PASS",
        "hygiene": hygiene_info,
        "summary_gates": gate_info,
        "oracles": oracle_info,
        "reasoning_flow_stdlib": rf_info,
        "lean_static": lean_info,
    }


# ==============================================================================
# 4. Non-Vacuous 22-Mutant Kill Suite (Runs in Isolated /var/tmp Workspace)
# ==============================================================================


def _mutate_json(path: Path, mutator: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    mutator(data)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_mutation_suite(study_dir: Path) -> dict[str, Any]:
    """Inject 22 semantic and structural mutations in an isolated /var/tmp copy; all 22 must fail."""
    mut_root = Path(f"/var/tmp/portal_braid_mut_{os.getpid()}")
    if mut_root.exists():
        shutil.rmtree(mut_root)

    def _replace_once(path: Path, old: str, new: str) -> None:
        txt = path.read_text(encoding="utf-8")
        _require(old in txt, f"Mutation target not found in {path.name}: {old!r}")
        path.write_text(txt.replace(old, new, 1), encoding="utf-8")

    mutations: list[tuple[str, Any]] = [
        (
            "mut01_bare_assert",
            lambda d: _replace_once(d / "exp_portal_braid.py", "def main(", "def _bad():\n    assert True\n\ndef main("),
        ),
        (
            "mut02_summary_verdict_fail",
            lambda d: _mutate_json(d / "SUMMARY.json", lambda s: s.__setitem__("overall_verdict", "FAIL")),
        ),
        (
            "mut03_exp_a_homog_drift",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_a_fern_cayley_nvfp4"].__setitem__("zero_homogeneous_max_abs_err", 1e-3),
            ),
        ),
        (
            "mut04_exp_a_dualbank_bias",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_a_fern_cayley_nvfp4"]["dual_bank_neg_ln2"].__setitem__("fp64_neg_ln2_max_err", 0.15),
            ),
        ),
        (
            "mut05_exp_a_joint1b_worse",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_a_fern_cayley_nvfp4"]["depth_unroll"]["cayley_anchored"]["joint1b_4_6"]["1024"].__setitem__(
                    "mean_rel_l2_err", 0.25
                ),
            ),
        ),
        (
            "mut06_exp_b1_pinv_no_cliff",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_b1_ikey_woodbury_pinv_cliff"]["high_rank_drop_pp_peak_to_512"].__setitem__(
                    "pinv_lambda0", 0.1
                ),
            ),
        ),
        (
            "mut07_exp_b1_ikey_collapse",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_b1_ikey_woodbury_pinv_cliff"]["high_rank_drop_pp_peak_to_512"].__setitem__(
                    "unpaired_ikey", 15.0
                ),
            ),
        ),
        (
            "mut08_exp_b2_fold_err",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_b2_rmsnorm_tangent_preinversion"].__setitem__(
                    "rank1_intercept_fold_max_abs_err", 1e-2
                ),
            ),
        ),
        (
            "mut09_exp_b2_tangent_r2_drop",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_b2_rmsnorm_tangent_preinversion"]["arms"]["post_norm_tangent_pinv"].__setitem__(
                    "mean_heldout_r2", 0.30
                ),
            ),
        ),
        (
            "mut10_exp_b2_radial_wall_breach",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_b2_rmsnorm_tangent_preinversion"]["arms"]["post_norm_pure_radial_wall"].__setitem__(
                    "mean_heldout_r2", 0.60
                ),
            ),
        ),
        (
            "mut11_exp_c1_dekker_fail",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_c1_dekker_cayley_menger_cliff"]["pooled_near_collinear"].__setitem__(
                    "dekker_gram_failures", 3
                ),
            ),
        ),
        (
            "mut12_exp_c2_sep_tamper",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_c2_reasoning_flow_deconfound"]["zero_llm_signals"]["raw_abs_d2_char_len"].__setitem__(
                    "cross_topic_cross_lang_separation", 0.77777
                ),
            ),
        ),
        (
            "mut13_exp_c2_prefix_tamper",
            lambda d: _mutate_json(
                d / "SUMMARY.json",
                lambda s: s["experiment_c2_reasoning_flow_deconfound"]["surface_counts"].__setitem__(
                    "prefix_bracket_steps", 12000
                ),
            ),
        ),
        (
            "mut14_surface_record_corrupt",
            lambda d: _mutate_json(
                d / "reasoning_flow_surface_features.json",
                lambda s: s["records"][0]["s"].__setitem__(0, s["records"][0]["r"][0] + 5),
            ),
        ),
        (
            "mut15_lean_sorry",
            lambda d: _replace_once(
                d / "lean" / "PortalBraid" / "FernCayley.lean",
                "rw [hzero, F.zero_add, kronDelta_self, F.one_mul]",
                "sorry",
            ),
        ),
        (
            "mut16_lean_mathlib",
            lambda d: _replace_once(
                d / "lean" / "PortalBraid" / "RidgeWoodbury.lean",
                "import PortalBraid.FieldQ",
                "import Mathlib\nimport PortalBraid.FieldQ",
            ),
        ),
        (
            "mut17_lean_omega",
            lambda d: _replace_once(
                d / "lean" / "PortalBraid" / "RmsNormTangent.lean",
                "exact F.sub_self",
                "omega; exact F.sub_self",
            ),
        ),
        (
            "mut18_lean_native_decide",
            lambda d: _replace_once(
                d / "lean" / "PortalBraid" / "CayleyMengerGram.lean",
                "exact hmul",
                "native_decide",
            ),
        ),
        (
            "mut19_lean_missing_axiom_check",
            lambda d: _replace_once(
                d / "lean" / "VerifyAxioms.lean",
                "#print axioms PortalBraid.cayley_normSq_preservation\n",
                "",
            ),
        ),
        (
            "mut20_host_path_leak",
            lambda d: _replace_once(
                d / "exp_portal_braid.py",
                "DEFAULT_SUMMARY_JSON =",
                "# " + "/" + "home/" + "example/leak\nDEFAULT_SUMMARY_JSON =",
            ),
        ),
        (
            "mut21_drop_neg_ln2",
            lambda d: _replace_once(
                d / "exp_portal_braid.py",
                "-math.log(2.0)",
                "0.0",
            ),
        ),
        (
            "mut22_drop_dekker_split",
            lambda d: _replace_once(
                d / "exp_portal_braid.py",
                "134217729.0",
                "1.0",
            ),
        ),
    ]

    killed = 0
    survived: list[str] = []
    try:
        for mname, fn in mutations:
            case_dir = mut_root / mname
            shutil.copytree(study_dir, case_dir, ignore=shutil.ignore_patterns(".lake", "__pycache__"))
            fn(case_dir)
            try:
                verify_directory(case_dir)
                survived.append(mname)
            except VerificationError:
                killed += 1
            finally:
                shutil.rmtree(case_dir, ignore_errors=True)
    finally:
        shutil.rmtree(mut_root, ignore_errors=True)

    _require(not survived, f"Mutations survived verification: {survived}")
    return {"mutations_total": len(mutations), "mutations_killed": killed, "mutations_survived": survived}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify portal-braid study artifacts, math oracles, and Lean proofs.")
    parser.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    parser.add_argument("--run-mutations", action="store_true", help="Run 22-mutant non-vacuity kill suite.")
    args = parser.parse_args(argv)

    report = verify_directory(args.study_dir)
    if args.run_mutations:
        report["mutation_suite"] = run_mutation_suite(args.study_dir)

    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
