"""Independent zero-shared-code verifier for the four-arm ablation study.

Verifies:
  1. Exact rational (fractions.Fraction) oracles for H-orthogonal separation,
     Woodbury identity, QRA nullspace invariance, orthogonal/FWHT isometry,
     and cubic/quintic Newton-Schulz fixed-point & overshoot algebra.
  2. Strict JSON integrity (no duplicate keys, no NaN/Infinity), independent
     Holm-Bonferroni recomputation, and all preregistered criteria in SUMMARY.json.
  3. Zero bare asserts across study Python files and static Pure-Init hygiene
     across Lean files (when present).
  4. Optional targeted mutation suite (--run-mutations) verifying 100% kill rate.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def load_strict_json(path: Path) -> Any:
    def reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise RuntimeError(f"Duplicate JSON key detected: {k}")
            obj[k] = v
        return obj

    def reject_nonfinite(tok: str) -> None:
        raise RuntimeError(f"Non-finite JSON constant rejected: {tok}")

    raw = path.read_text(encoding="utf-8")
    return json.loads(raw, object_pairs_hook=reject_dup_keys, parse_constant=reject_nonfinite)


def independent_holm(p_map: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    prev = 0.0
    for idx, (k, p_val) in enumerate(ordered):
        adj = min(1.0, float(p_val) * float(m - idx))
        if adj < prev:
            adj = prev
        prev = adj
        out[k] = adj
    return out


# ---------------------------------------------------------------------------
# Oracle 1: Exact Rational H-Orthogonal Separation & Woodbury Identity
# ---------------------------------------------------------------------------


def verify_oracle_h_orthogonal() -> dict[str, Any]:
    checked = 0
    for k_int in [1, 2, 5, 10, 50, 100, 1000, 10000]:
        k = Fraction(k_int)
        # Constraint c = (1, 1), H = diag(k, 1), new-task gradient g = (0, 1)
        # Normalized to -g^T Delta = 1 => Delta_2 = -1
        # Euclidean: c^T Delta = 0 => Delta_1 = 1 => L_euc = (k + 1)/2
        # H-REM:     c^T H Delta = k Delta_1 + Delta_2 = 0 => Delta_1 = 1/k => L_rem = (k + 1)/(2k)
        d_euc = (Fraction(1), Fraction(-1))
        d_rem = (Fraction(1, k_int), Fraction(-1))
        require(d_euc[0] + d_euc[1] == 0, "Euclidean constraint violated.")
        require(k * d_rem[0] + d_rem[1] == 0, "H-orthogonality constraint violated.")
        l_euc = Fraction(1, 2) * (k * d_euc[0] ** 2 + d_euc[1] ** 2)
        l_rem = Fraction(1, 2) * (k * d_rem[0] ** 2 + d_rem[1] ** 2)
        diff = l_euc - l_rem
        expected_diff = Fraction((k_int - 1) * (k_int + 1), 2 * k_int)
        require(diff == expected_diff, f"Separation identity mismatch at k={k_int}.")
        if k_int == 1:
            require(diff == 0 and d_euc == d_rem, "Isotropic k=1 coincidence failed.")
        else:
            require(diff > 0 and (l_euc / l_rem) == k, f"Strict separation failed at k={k_int}.")
        checked += 1

    # Exact rational 3x3 Woodbury identity for H = I + (k-1) u u^T, u = (1/3, 2/3, 2/3) (||u||^2 = 1)
    u = (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3))
    require(sum(x * x for x in u) == 1, "Woodbury test vector not unit norm.")
    for k_int in [1, 10, 100]:
        k = Fraction(k_int)
        H = [
            [(Fraction(1) if i == j else Fraction(0)) + (k - 1) * u[i] * u[j] for j in range(3)]
            for i in range(3)
        ]
        # Analytic inverse: I - ((k-1)/k) u u^T
        coeff = (k - 1) / k
        H_inv = [
            [(Fraction(1) if i == j else Fraction(0)) - coeff * u[i] * u[j] for j in range(3)]
            for i in range(3)
        ]
        for i in range(3):
            for j in range(3):
                prod = sum(H[i][m] * H_inv[m][j] for m in range(3))
                target = Fraction(1) if i == j else Fraction(0)
                require(prod == target, f"Woodbury inverse failed at k={k_int}, ({i},{j}).")
        checked += 1

    return {"oracle": "h_orthogonal_and_woodbury", "exact_cases_verified": checked}


# ---------------------------------------------------------------------------
# Oracle 2: Exact Rational QRA Nullspace, Isospectrality & FWHT Crest Contraction
# ---------------------------------------------------------------------------


def verify_oracle_qra_and_isometry() -> dict[str, Any]:
    # 1. Exact nullspace invariance + Cauchy-Schwarz Lipschitz bound
    W_rem = ((Fraction(3), Fraction(0)), (Fraction(1, 2), Fraction(0)))
    v_f = (Fraction(0), Fraction(5, 2))
    # Verify W_rem v_f == 0
    for row in W_rem:
        require(row[0] * v_f[0] + row[1] * v_f[1] == 0, "REM nullspace check failed.")
    dq_list = [
        ((Fraction(1, 7), Fraction(2, 7)), (Fraction(-1, 7), Fraction(3, 7))),
        ((Fraction(-3, 7), Fraction(1, 7)), (Fraction(2, 7), Fraction(-2, 7))),
    ]
    for dq in dq_list:
        y = tuple(
            (W_rem[i][0] + dq[i][0]) * v_f[0] + (W_rem[i][1] + dq[i][1]) * v_f[1]
            for i in range(2)
        )
        y_dq = tuple(dq[i][0] * v_f[0] + dq[i][1] * v_f[1] for i in range(2))
        require(y == y_dq, "Nullspace erasure perturbation identity failed.")
        lhs = y[0] ** 2 + y[1] ** 2
        rhs = sum(e * e for row in dq for e in row) * (v_f[0] ** 2 + v_f[1] ** 2)
        require(lhs <= rhs, "QRA Cauchy-Schwarz bound violated.")

    # 2. Exact rational orthogonal isospectral invariance (3x3 Householder Q = I - 2 u u^T / (u^T u))
    u = (Fraction(1), Fraction(2), Fraction(2))
    uu = sum(x * x for x in u)  # 9
    Q = [
        [(Fraction(1) if i == j else Fraction(0)) - Fraction(2) * u[i] * u[j] / uu for j in range(3)]
        for i in range(3)
    ]
    # Verify Q^T Q == I
    for i in range(3):
        for j in range(3):
            entry = sum(Q[m][i] * Q[m][j] for m in range(3))
            require(entry == (Fraction(1) if i == j else Fraction(0)), "Q not orthogonal.")
    # Verify ||Q x||^2 == ||x||^2 and ||W Q||_F^2 == ||W||_F^2 and Gram matrix (W Q)(W Q)^T == W W^T
    x_vec = (Fraction(3), Fraction(-5), Fraction(7))
    qx = tuple(sum(Q[i][j] * x_vec[j] for j in range(3)) for i in range(3))
    require(sum(a * a for a in qx) == sum(a * a for a in x_vec), "Orthogonal norm invariance failed.")
    W = ((Fraction(2), Fraction(-1), Fraction(3)), (Fraction(1), Fraction(4), Fraction(-2)))
    WQ = [[sum(W[i][m] * Q[m][j] for m in range(3)) for j in range(3)] for i in range(2)]
    frob_W = sum(e * e for row in W for e in row)
    frob_WQ = sum(e * e for row in WQ for e in row)
    require(frob_W == frob_WQ, "Frobenius norm invariance failed.")
    for i in range(2):
        for j in range(2):
            g1 = sum(W[i][m] * W[j][m] for m in range(3))
            g2 = sum(WQ[i][m] * WQ[j][m] for m in range(3))
            require(g1 == g2, "Exact singular spectrum Gram invariance failed.")

    # 3. Exact 4x4 Walsh-Hadamard isometry & 2x crest-factor contraction on a 1-sparse outlier
    H4 = [
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)],
        [Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2), Fraction(1, 2)],
    ]
    for i in range(4):
        for j in range(4):
            ip = sum(H4[m][i] * H4[m][j] for m in range(4))
            require(ip == (Fraction(1) if i == j else Fraction(0)), "H4 orthogonality failed.")
    spike = (Fraction(4), Fraction(0), Fraction(0), Fraction(0))
    flat = tuple(sum(H4[i][j] * spike[j] for j in range(4)) for i in range(4))
    require(flat == (Fraction(2), Fraction(2), Fraction(2), Fraction(2)), "FWHT flattening identity failed.")
    require(sum(a * a for a in flat) == sum(a * a for a in spike), "FWHT energy conservation failed.")

    return {"oracle": "qra_nullspace_isometry_fwht", "verified": True}


# ---------------------------------------------------------------------------
# Oracle 3: Exact Rational Cubic/Quintic Newton-Schulz Fixed-Point & Overshoot
# ---------------------------------------------------------------------------


def eval_odd_quintic(a: Fraction, b: Fraction, c: Fraction, x: Fraction) -> Fraction:
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def verify_oracle_newton_schulz() -> dict[str, Any]:
    # Cubic NS: p3(x) = (3/2)x - (1/2)x^3
    a3, b3, c3 = Fraction(3, 2), Fraction(-1, 2), Fraction(0)
    require(eval_odd_quintic(a3, b3, c3, Fraction(1)) == 1, "Cubic fixed point failed.")
    require(a3 + 3 * b3 == 0, "Cubic first derivative at 1 nonzero.")
    require(eval_odd_quintic(a3, b3, c3, Fraction(2)) == Fraction(-1), "Cubic overshoot witness failed.")

    # Standard quintic NS: p5(x) = (15/8)x - (10/8)x^3 + (3/8)x^5
    a5, b5, c5 = Fraction(15, 8), Fraction(-10, 8), Fraction(3, 8)
    require(eval_odd_quintic(a5, b5, c5, Fraction(1)) == 1, "Standard quintic fixed point failed.")
    require(a5 + 3 * b5 + 5 * c5 == 0, "Standard quintic p'(1) != 0.")
    require(6 * b5 + 20 * c5 == 0, "Standard quintic p''(1) != 0.")
    for x in [Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(11, 10), Fraction(5, 4)]:
        px = eval_odd_quintic(a5, b5, c5, x)
        require(abs(px - 1) < abs(x - 1), f"Standard quintic failed contraction at {x}.")
    require(eval_odd_quintic(a5, b5, c5, Fraction(2)) > Fraction(2), "Standard quintic overshoot failed.")

    # Muon constant quintic: exact rational bracket of repelling fixed point x_+ in (1.26, 1.27)
    am, bm, cm = Fraction(34445, 10000), Fraction(-47750, 10000), Fraction(20315, 10000)
    x_lo = Fraction(126, 100)
    x_hi = Fraction(127, 100)
    require(eval_odd_quintic(am, bm, cm, x_lo) < x_lo, "Muon repelling lower bracket failed.")
    require(eval_odd_quintic(am, bm, cm, x_hi) > x_hi, "Muon repelling upper bracket failed.")
    x_ov = Fraction(13, 10)
    y1 = eval_odd_quintic(am, bm, cm, x_ov)
    y2 = eval_odd_quintic(am, bm, cm, y1)
    require(y1 > x_ov and y2 > Fraction(2), "Muon 2-step rational divergence witness failed.")

    # Polar Express step-1 exact rational 3-term cancellation & overshoot witness at x = 102/100
    ap = Fraction(8287212, 1000000)
    bp = Fraction(-23595887, 1000000)
    cp = Fraction(17300387, 1000000)
    xp = Fraction(102, 100)
    t1 = ap * xp
    t2 = bp * (xp ** 3)
    t3 = cp * (xp ** 5)
    yp = t1 + t2 + t3
    cancel = (abs(t1) + abs(t2) + abs(t3)) / abs(yp)
    require(yp > Fraction(2) and cancel > Fraction(20), "Polar Express cancellation witness failed.")

    return {
        "oracle": "newton_schulz_rational",
        "muon_repelling_bracket": [str(x_lo), str(x_hi)],
        "polar_express_cancellation_gt_20": True,
    }


# ---------------------------------------------------------------------------
# Summary Verification & Independent Holm-Bonferroni Audit
# ---------------------------------------------------------------------------


def verify_summary_json(summary_path: Path) -> dict[str, Any]:
    data = load_strict_json(summary_path)
    require(data.get("study") == "sleep_neurips26_ablations", "Unexpected study name.")
    require(data.get("all_criteria_pass") is True, "all_criteria_pass must be True.")

    # --- Arm 1 ---
    a1 = data["arm1_anisotropic_consolidation"]
    require(a1["criterion_1_pass"] is True, "Arm 1 criterion_1_pass is not True.")
    prim1 = a1["spiked_outlier_primary"]
    sens1 = a1["log_spaced_sensitivity"]
    require(prim1["n_seeds"] == 24 and sens1["n_seeds"] == 24, "Arm 1 n_seeds must be 24.")

    for prof in [prim1, sens1]:
        recomputed_h = independent_holm(prof["p_wilcoxon_raw"])
        for k, v in recomputed_h.items():
            require(
                abs(v - float(prof["p_wilcoxon_holm"][k])) < 1e-14,
                f"Arm 1 Holm mismatch for {k}",
            )

    # Check isotropic kappa=1 boundary & anisotropic kappa>=100 criteria
    iso1 = prim1["by_kappa"]["1"]
    require(iso1["isotropic_coincidence_max_l2_err"] < 1e-12, "Arm 1 kappa=1 coincidence err >= 1e-12.")
    for k_str in ["100", "1000", "10000"]:
        row = prim1["by_kappa"][k_str]
        require(row["reduction_ratios"]["euc_dual_over_rem"]["mean"] >= 10.0, f"Arm 1 REM ratio < 10 at k={k_str}.")
        require(row["reduction_ratios"]["euc_dual_over_wt"]["mean"] >= 10.0, f"Arm 1 WT ratio < 10 at k={k_str}.")
        require(row["methods"]["rem_H_orthogonal"]["h_orth_defect_mean"] < 1e-11, f"Arm 1 H-orth defect too large at k={k_str}.")
        require(row["methods"]["euclidean_ogd_exact"]["euc_orth_defect_mean"] < 1e-11, f"Arm 1 Euc defect too large at k={k_str}.")
        require(
            row["woodbury_exactness_max_err"] < 1e-11,
            f"Arm 1 Woodbury err >= 1e-11 at k={k_str}.",
        )
        require(
            row["woodbury_exactness_max_err"] < 5e-15 * float(k_str),
            f"Arm 1 Woodbury condition-scaled err >= 5e-15*k at k={k_str}.",
        )
        for cmp_k in [f"{k_str}:euc_dual_vs_rem", f"{k_str}:euc_dual_vs_wt", f"{k_str}:euc_exact_vs_rem", f"{k_str}:euc_exact_vs_wt"]:
            require(prim1["p_wilcoxon_holm"][cmp_k] < 1e-3, f"Arm 1 p_holm >= 1e-3 for {cmp_k}.")

        # Verify continuous Cauchy-Schwarz log-spectrum ceiling formula independently
        kv = float(k_str)
        expected_cs = ((kv - 1.0) ** 2) / (kv * (math.log(kv) ** 2))
        recorded_cs = float(sens1["by_kappa"][k_str]["cauchy_schwarz_log_spectrum_ceiling"])
        require(abs(expected_cs - recorded_cs) < 1e-10, f"Arm 1 CS ceiling mismatch at k={k_str}.")

    # --- Arm 2 ---
    a2 = data["arm2_qra_durability"]
    require(a2["criterion_2_pass"] is True, "Arm 2 criterion_2_pass is not True.")
    require(a2["n_seeds_primary"] == 24, "Arm 2 n_seeds_primary must be 24.")
    recomputed_h2 = independent_holm(a2["p_wilcoxon_raw"])
    for k, v in recomputed_h2.items():
        require(abs(v - float(a2["p_wilcoxon_holm"][k])) < 1e-14, f"Arm 2 Holm mismatch for {k}.")
        require(v < 1e-3, f"Arm 2 p_holm >= 1e-3 for {k}.")

    p2 = a2["primary_cos_theta_0"]
    gd = p2["methods"]["graddiff_unlearn"]
    rem = p2["methods"]["rem_nullspace_erasure"]
    iso = p2["methods"]["rem_plus_isospectral_lock"]
    require(gd["rebound_int4_raw"] is not None and gd["rebound_int4_raw"] >= 5.0, "Arm 2 GradDiff INT4 raw rebound < 5x.")
    require(gd["rebound_nvfp4_raw"] is not None and gd["rebound_nvfp4_raw"] >= 5.0, "Arm 2 GradDiff NVFP4 raw rebound < 5x.")
    require(gd["rebound_int4_smoothed"] >= 5.0 and gd["rebound_nvfp4_smoothed"] >= 5.0, "Arm 2 GradDiff smoothed rebound < 5x.")
    require(gd["int8"]["fa"]["mean"] <= 0.05, "Arm 2 INT8 not benign on GradDiff.")

    require(rem["rebound_int4_cert_scale"] <= 1.2 and rem["rebound_nvfp4_cert_scale"] <= 1.2, "Arm 2 REM cert rebound > 1.2x.")
    require(rem["delta_qra_int4"] <= 0.01 and rem["delta_qra_nvfp4"] <= 0.01, "Arm 2 REM delta_qra > 0.01.")
    require(iso["rebound_int4_smoothed"] <= 1.2 and iso["rebound_nvfp4_smoothed"] <= 1.2, "Arm 2 ISO smoothed rebound > 1.2x.")
    require(iso["delta_qra_int4"] <= 0.01 and iso["delta_qra_nvfp4"] <= 0.01, "Arm 2 ISO delta_qra > 0.01.")
    require(rem["ra_drop_pp_fp32"] < 1.0 and rem["ra_drop_pp_int4"] < 1.0, "Arm 2 REM RA drop >= 1.0 pp.")
    require(iso["ra_drop_pp_fp32"] < 1.0 and iso["ra_drop_pp_int4"] < 1.0, "Arm 2 ISO RA drop >= 1.0 pp.")
    require(p2["spectral_lock_max_err"] < 1e-12, "Arm 2 Pion isospectral lock err >= 1e-12.")
    require(p2["crest_factor_fwht_mean"] < p2["crest_factor_raw_mean"], "Arm 2 FWHT did not reduce crest factor.")

    for ratio_key in ["qra_reduction_gd_over_rem_int4", "qra_reduction_gd_over_iso_int4"]:
        require(a2["criterion_2_summary"][ratio_key] >= 5.0, f"Arm 2 {ratio_key} < 5x.")

    pareto = a2["cosine_overlap_pareto_frontier"]
    for ct_key in ["0.00", "0.30", "0.60", "0.85", "0.95", "0.99"]:
        require(ct_key in pareto, f"Arm 2 missing Pareto point cos_theta={ct_key}.")

    # --- Arm 3 ---
    a3 = data["arm3_bf16_ns5_stability"]
    require(a3["criterion_3_pass"] is True, "Arm 3 criterion_3_pass is not True.")
    require(a3["n_matrices"] == 200, "Arm 3 n_matrices must be 200.")
    a3a = a3["arm3a_muon_const_ns5"]
    a3b = a3["arm3b_polar_express_ns5"]
    require(a3b["modes"]["bfloat16_raw"]["runaway_count"] > 0, "Arm 3B BF16 must show positive runaways.")
    require(a3b["modes"]["fp32_accum_ns5"]["runaway_count"] == 0, "Arm 3B fp32_accum_ns5 had runaways.")
    require(a3b["modes"]["scaled_guard_ns5"]["runaway_count"] == 0, "Arm 3B scaled_guard_ns5 had runaways.")
    require(a3a["modes"]["fp32_accum_ns5"]["runaway_count"] == 0, "Arm 3A fp32_accum_ns5 had runaways.")
    require(a3b["orth_reduction_mean_bf16_over_fp32_accum"] >= 10.0, "Arm 3B orth reduction < 10x.")
    require(a3b["drift_reduction_median_bf16_over_fp32_accum"] >= 10.0, "Arm 3B drift reduction < 10x.")
    require(a3a["drift_reduction_median_bf16_over_fp32_accum"] >= 10.0, "Arm 3A drift reduction < 10x.")

    p3_raw = {
        "muon_drift_sign": a3a["paired_tests"]["bf16_vs_fp32_accum_drift_p_sign"],
        "pe_drift_sign": a3b["paired_tests"]["bf16_vs_fp32_accum_drift_p_sign"],
        "pe_orth_sign": a3b["paired_tests"]["bf16_vs_fp32_accum_orth_p_sign"],
        "pe_guard_drift_sign": a3b["paired_tests"]["bf16_vs_scaled_guard_drift_p_sign"],
    }
    recomputed_h3 = independent_holm(p3_raw)
    for k, v in recomputed_h3.items():
        require(abs(v - float(a3["p_sign_holm"][k])) < 1e-14, f"Arm 3 Holm mismatch for {k}.")
    require(a3["p_sign_holm"]["pe_drift_sign"] < 1e-10, "Arm 3B p_holm_pe_drift >= 1e-10.")
    require(a3["p_sign_holm"]["muon_drift_sign"] < 1e-10, "Arm 3A p_holm_muon_drift >= 1e-10.")

    b_cases = {round(float(x["sigma_0"]), 2): x for x in a3["muon_repelling_fixed_point_boundary"]}
    require(1.26 in b_cases and b_cases[1.26]["bf16_diverged"] and not b_cases[1.26]["fp32_diverged"], "Arm 3 Muon boundary check failed.")
    for sz in ["8", "16", "32", "64", "128"]:
        require(a3["cpu_wallclock_ms"][sz]["fp32_accum_ns5_ms"] > 0.0, f"Arm 3 missing timing for size {sz}.")

    # --- Arm 4 exact rational witnesses inside SUMMARY.json ---
    a4 = data["arm4_exact_rational_oracles"]
    require(a4["all_exact_oracles_pass"] is True, "Arm 4 all_exact_oracles_pass is not True.")
    for k_str in ["1", "10", "100", "1000", "10000"]:
        require(a4["h_orthogonal_separation"][k_str]["exact_ratio"] == k_str, f"Arm 4 exact ratio mismatch at {k_str}.")
    require(a4["qra_nullspace_bound"]["holds"] is True, "Arm 4 QRA bound holds != True.")
    ns_r = a4["newton_schulz_rational"]
    require(ns_r["standard_quintic_p_at_1"] == "1" and ns_r["standard_quintic_dp_at_1"] == "0" and ns_r["standard_quintic_d2p_at_1"] == "0", "Arm 4 NS fixed point mismatch.")

    return {"summary_verified": True}


# ---------------------------------------------------------------------------
# Static AST Hygiene (0 Bare Asserts) & Lean Pure-Init Hygiene
# ---------------------------------------------------------------------------


def verify_static_hygiene(study_dir: Path) -> dict[str, Any]:
    py_files = sorted(study_dir.glob("*.py"))
    require(len(py_files) >= 2, "Expected at least 2 Python files in study directory.")
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                raise RuntimeError(f"Bare assert found in {pf.name}:{node.lineno}")

    lean_dir = study_dir / "lean"
    lean_files_checked = 0
    if lean_dir.exists():
        banned_patterns = [
            (re.compile(r"\bimport\s+Mathlib\b"), "Mathlib import"),
            (re.compile(r"\bsorry\b"), "sorry"),
            (re.compile(r"^\s*axiom\b", re.MULTILINE), "custom axiom"),
            (re.compile(r"\bomega\b"), "omega tactic"),
            (re.compile(r"\bnative_decide\b"), "native_decide"),
        ]
        for lf in sorted(lean_dir.rglob("*.lean")):
            if ".lake" in lf.parts:
                raise RuntimeError(f"Forbidden .lake directory inside repository: {lf}")
            text = lf.read_text(encoding="utf-8")
            # Strip line and block comments before scanning for banned tokens
            stripped = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            stripped = re.sub(r"--[^\n]*", "", stripped)
            for rx, label in banned_patterns:
                if rx.search(stripped):
                    raise RuntimeError(f"Banned Lean construct ({label}) in {lf.name}")
            lean_files_checked += 1

    return {"py_files_checked": len(py_files), "lean_files_checked": lean_files_checked}


# ---------------------------------------------------------------------------
# Targeted Mutation Suite (>= 20 mutations, 100% kill target)
# ---------------------------------------------------------------------------


def build_summary_mutations() -> list[tuple[str, Any]]:
    def m01(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["by_kappa"]["100"]["reduction_ratios"]["euc_dual_over_rem"]["mean"] = 5.0

    def m02(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["by_kappa"]["100"]["reduction_ratios"]["euc_dual_over_wt"]["mean"] = 4.0

    def m03(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["p_wilcoxon_raw"]["100:euc_dual_vs_rem"] = 0.05
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["p_wilcoxon_holm"] = independent_holm(
            d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["p_wilcoxon_raw"]
        )

    def m04(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["by_kappa"]["1"]["isotropic_coincidence_max_l2_err"] = 1e-4

    def m05(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["by_kappa"]["1000"]["methods"]["rem_H_orthogonal"]["h_orth_defect_mean"] = 1e-2

    def m06(d: dict[str, Any]) -> None:
        d["arm1_anisotropic_consolidation"]["spiked_outlier_primary"]["by_kappa"]["100"]["woodbury_exactness_max_err"] = 1e-3

    def m07(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["methods"]["graddiff_unlearn"]["rebound_int4_raw"] = 2.0

    def m08(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["methods"]["graddiff_unlearn"]["rebound_nvfp4_raw"] = 2.0

    def m09(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["methods"]["rem_nullspace_erasure"]["delta_qra_int4"] = 0.08

    def m10(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["methods"]["rem_plus_isospectral_lock"]["rebound_int4_smoothed"] = 2.5

    def m11(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["methods"]["rem_nullspace_erasure"]["ra_drop_pp_int4"] = 2.5

    def m12(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["spectral_lock_max_err"] = 1e-3

    def m13(d: dict[str, Any]) -> None:
        d["arm2_qra_durability"]["primary_cos_theta_0"]["crest_factor_fwht_mean"] = 9.9

    def m14(d: dict[str, Any]) -> None:
        del d["arm2_qra_durability"]["cosine_overlap_pareto_frontier"]["0.99"]

    def m15(d: dict[str, Any]) -> None:
        d["arm3_bf16_ns5_stability"]["arm3b_polar_express_ns5"]["modes"]["fp32_accum_ns5"]["runaway_count"] = 1

    def m16(d: dict[str, Any]) -> None:
        d["arm3_bf16_ns5_stability"]["arm3b_polar_express_ns5"]["drift_reduction_median_bf16_over_fp32_accum"] = 3.0

    def m17(d: dict[str, Any]) -> None:
        d["arm3_bf16_ns5_stability"]["arm3b_polar_express_ns5"]["paired_tests"]["bf16_vs_fp32_accum_drift_p_sign"] = 1e-5
        d["arm3_bf16_ns5_stability"]["p_sign_holm"]["pe_drift_sign"] = 1e-5

    def m18(d: dict[str, Any]) -> None:
        d["arm3_bf16_ns5_stability"]["arm3a_muon_const_ns5"]["drift_reduction_median_bf16_over_fp32_accum"] = 4.0

    def m19(d: dict[str, Any]) -> None:
        d["arm4_exact_rational_oracles"]["h_orthogonal_separation"]["100"]["exact_ratio"] = "99"

    def m20(d: dict[str, Any]) -> None:
        # Break Holm-Bonferroni integrity without breaking threshold
        d["arm2_qra_durability"]["p_wilcoxon_holm"]["int4_gd_vs_rem"] = 1e-9

    return [
        ("m01_arm1_rem_ratio_lt10", m01),
        ("m02_arm1_wt_ratio_lt10", m02),
        ("m03_arm1_p_holm_ge_1e3", m03),
        ("m04_arm1_kappa1_err", m04),
        ("m05_arm1_h_orth_defect", m05),
        ("m06_arm1_woodbury_err", m06),
        ("m07_arm2_gd_int4_lt5", m07),
        ("m08_arm2_gd_nvfp4_lt5", m08),
        ("m09_arm2_rem_delta_qra", m09),
        ("m10_arm2_iso_rebound", m10),
        ("m11_arm2_rem_ra_drop", m11),
        ("m12_arm2_spec_lock_err", m12),
        ("m13_arm2_fwht_crest", m13),
        ("m14_arm2_missing_pareto", m14),
        ("m15_arm3_fp32_acc_runaway", m15),
        ("m16_arm3_pe_drift_lt10", m16),
        ("m17_arm3_p_holm_ge_1e10", m17),
        ("m18_arm3_muon_drift_lt10", m18),
        ("m19_arm4_rational_tamper", m19),
        ("m20_holm_consistency_break", m20),
    ]


def run_mutation_suite(summary_path: Path) -> dict[str, Any]:
    base_data = load_strict_json(summary_path)
    mutations = build_summary_mutations()
    killed = 0
    total = 0

    tmp_base = Path("/var/tmp") if Path("/var/tmp").exists() else Path(tempfile.gettempdir())
    work_dir = Path(tempfile.mkdtemp(prefix="sleep_abl_mut_", dir=str(tmp_base)))
    try:
        # 20 structured SUMMARY mutations
        for name, mut_fn in mutations:
            total += 1
            mutated = copy.deepcopy(base_data)
            mut_fn(mutated)
            mut_path = work_dir / f"{name}.json"
            mut_path.write_text(json.dumps(mutated, indent=2, sort_keys=True), encoding="utf-8")
            try:
                verify_summary_json(mut_path)
                raise RuntimeError(f"Mutation SURVIVED: {name}")
            except RuntimeError as exc:
                if str(exc).startswith("Mutation SURVIVED"):
                    raise
                killed += 1

        # 2 source-code oracle mutations executed in isolated subprocesses.
        # Copy the rest of the study's Python context into the work directory so
        # static hygiene is not what fails, and establish a green unmutated
        # control in exactly the same execution context first.
        src_path = Path(__file__).resolve()
        src_text = src_path.read_text(encoding="utf-8")
        for ctx in sorted(STUDY_DIR.glob("*.py")):
            if ctx.resolve() != src_path:
                shutil.copy2(ctx, work_dir / ctx.name)
        control = work_dir / "m00_unmutated_control.py"
        control.write_text(src_text, encoding="utf-8")

        def _run_verifier(script: Path) -> subprocess.CompletedProcess[str]:
            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            return subprocess.run(
                [sys.executable, "-I", "-B", str(script), "--summary", str(summary_path)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )

        control_proc = _run_verifier(control)
        require(
            control_proc.returncode == 0,
            f"Unmutated control failed in the mutation context: {control_proc.stderr[-500:]}",
        )

        src_mutations = [
            ("m21_oracle_ns_coeff_tamper", "Fraction(15, 8), Fraction(-10, 8), Fraction(3, 8)", "Fraction(14, 8), Fraction(-10, 8), Fraction(3, 8)"),
            ("m22_oracle_hort_tamper", "d_rem = (Fraction(1, k_int), Fraction(-1))", "d_rem = (Fraction(2, k_int), Fraction(-1))"),
        ]
        for name, old_s, new_s in src_mutations:
            total += 1
            require(old_s in src_text, f"Source mutation anchor not found: {name}")
            mut_script = work_dir / f"{name}.py"
            mut_script.write_text(src_text.replace(old_s, new_s, 1), encoding="utf-8")
            proc = _run_verifier(mut_script)
            if proc.returncode == 0:
                raise RuntimeError(f"Source mutation SURVIVED: {name}")
            killed += 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    require(killed == total and total >= 20, f"Mutation suite incomplete: {killed}/{total}.")
    return {"mutations_killed": killed, "mutations_total": total, "kill_rate": 1.0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for sleep_neurips26_ablations.")
    parser.add_argument("--summary", type=str, default=str(STUDY_DIR / "SUMMARY.json"))
    parser.add_argument("--run-mutations", action="store_true")
    args = parser.parse_args()

    summary_path = Path(args.summary).resolve()
    r1 = verify_oracle_h_orthogonal()
    r2 = verify_oracle_qra_and_isometry()
    r3 = verify_oracle_newton_schulz()
    r4 = verify_summary_json(summary_path)
    r5 = verify_static_hygiene(STUDY_DIR)

    report: dict[str, Any] = {
        "oracle_1": r1,
        "oracle_2": r2,
        "oracle_3": r3,
        "summary": r4,
        "static_hygiene": r5,
    }
    if args.run_mutations:
        report["mutation_suite"] = run_mutation_suite(summary_path)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
