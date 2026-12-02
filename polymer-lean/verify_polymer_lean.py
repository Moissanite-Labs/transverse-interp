#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
PolymerLean Verifier: Pure-Init Lean 4.36.0 Formalization Verifier for
Nonergodic Belief Simplexes, Affine Bias Collapse, Prefix Attention Bypass,
and Periodic Harmonic Quantization Warp.

Hardened pure-Q (0-float, 0-ast.Div) + live isolated /tmp Lean 4.36.0 verifier:
  - O_NOFOLLOW + segment-by-segment O_DIRECTORY|O_NOFOLLOW ancestor walk + try/finally
    dirfd close + pre/post fstat parity (zero Path.resolve() reliance)
  - O_CREAT|O_EXCL|O_NOFOLLOW atomic LF-only UTF-8 writes with fsync(fd) + fsync(dirfd)
  - Strict JSON parsing (object_pairs_hook, allow_nan=False, finite/underflow/-0.0 guard,
    digit bounds pre-int, strict type equality, canonical JSON SHA-256)
  - Nested-comment + raw/interpolated-string (interp_stack) + char-literal Lean 4 lexer
  - Live isolated /tmp Lean 4.36.0 compiler version probe, lake build (0 warnings),
    1-to-1 VerifyAxioms.lean audit (<= [propext, Quot.sound]), full-env Lean.collectAxioms
    audit (0 unaudited, 0 forbidden), and live kernel-pinned milestone signature checks
  - Independent exact Fraction/Int mathematical oracle covering all four Lean modules
  - Explicit expedition vs. standalone anchor verification modes (0 internal IDs standalone)
  - Alias-aware & universal dynamic-root Python self-AST audit
  - 4 domain-valid R5 scientific boundary controls + 28 R5 negative/tamper controls
  - Fail-closed exit codes (--static-lean exits 1; --check exits nonzero on overall_pass=false)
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


SCHEMA_ID = "polymer_lean_stage1_verdict.v1"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_LEAN_VERSION_SUBSTR = "4.36.0"
EXPECTED_PROTOCOL_SHA256 = "6bde60c6e17cd03fa931ae68c4a3d83d4daf5486a6bfb2636e43e8b9e30b0d55"
EXPECTED_LITERATURE_SHA256 = "d808ca3bb43ca40b9ecb4627f09f6b9ba730d643e8213b815bca1d0c4ee8518c"
PERMITTED_AXIOMS = frozenset({"propext", "Quot.sound"})
MAX_INT_DIGITS = 1000
MAX_READ_BYTES = 16 * 1024 * 1024

EXPECTED_CORE_THEOREMS = (
    "PolymerLean.stochasticStep_preserves_simplex",
    "PolymerLean.blockDiag_zero_cross_leakage",
    "PolymerLean.blockDiag_face_invariance",
    "PolymerLean.blockDiag_belief_invariance",
    "PolymerLean.reparam_r_eq_w_sub_c_mean",
    "PolymerLean.reparam_r_eq_w_sub_c_var",
    "PolymerLean.reparam_const_width_var_eq",
    "PolymerLean.law_of_total_variance",
    "PolymerLean.regrouping_variance_redistribution",
    "PolymerLean.mixture_parallel_kappa2_nonneg",
    "PolymerLean.mixture_parallel_kappa2_pos_of_distinct",
    "PolymerLean.two_width_bayesian_convergence_witness_q",
    "PolymerLean.cross_block_leak_breaks_face_invariance_witness_q",
    "PolymerLean.dead_support_collapses_to_bdec",
    "PolymerLean.dead_stratum_tangent_collapse",
    "PolymerLean.dead_stratum_between_variance_zero",
    "PolymerLean.dead_zone_mse_exact_identity",
    "PolymerLean.constant_bias_mse_bias_variance_decomp",
    "PolymerLean.dead_zone_mse_ge_target_variance",
    "PolymerLean.relu_dead_zone_threshold_theorem",
    "PolymerLean.bimodal_chart_splitting_obstruction",
    "PolymerLean.unbiased_linear_projection_preserves_manifold",
    "PolymerLean.second_diff_affine_zero",
    "PolymerLean.piecewise_jump_threshold_invariance",
    "PolymerLean.affine_bias_dead_zone_witness_q",
    "PolymerLean.nonzero_firing_avoids_bdec_collapse_witness_q",
    "PolymerLean.single_token_patch_bypass_invariance",
    "PolymerLean.lt_patch_conflict_exact",
    "PolymerLean.lt_patch_conflict_with_kv_shift",
    "PolymerLean.single_token_patch_strict_conflict_lb",
    "PolymerLean.conflict_partition_last_older",
    "PolymerLean.redundant_anchor_partial_mask_obstruction",
    "PolymerLean.prefix_subset_patch_conflict_exact",
    "PolymerLean.prefix_subset_patch_zero_iff",
    "PolymerLean.full_mask_or_full_prefix_zero_conflict",
    "PolymerLean.causal_stitching_2x2_diagnostic_identity",
    "PolymerLean.prefix_bypass_2anchor_witness_q",
    "PolymerLean.dft2_parseval",
    "PolymerLean.dft4_parseval",
    "PolymerLean.cos8Table_sq_add_sin8Table_sq",
    "PolymerLean.dft8_parseval",
    "PolymerLean.h4Mat_orthogonal",
    "PolymerLean.h16Mat_orthogonal",
    "PolymerLean.hadamard_parseval_periodic_invariance",
    "PolymerLean.quantization_dft_perturbation_bound",
    "PolymerLean.dyadic_grid_quant_exact_zero_error",
    "PolymerLean.nonaligned_quant_cross_harmonic_leakage_witness_q",
    "PolymerLean.outlier_group_variance_amplification",
    "PolymerLean.outlier_amplification_and_protected_control_witness_q",
)

# Live kernel-pinned milestone signatures checked directly via `example : <ty> := @<decl>`
MILESTONE_TYPE_PINS: tuple[tuple[str, str], ...] = (
    (
        "PolymerLean.blockDiag_face_invariance",
        "∀ (F : PolymerLean.OrderedCharZeroField) (K m : Nat) (T : Fin K → Fin m → Fin m → F.R) "
        "(w : Fin K → F.R) (eta : Fin K → Fin m → F.R) (k : Fin K), w k = F.zero → "
        "PolymerLean.blockPosteriorWeight F K m T w eta k = F.zero ∧ "
        "∀ (j : Fin m), PolymerLean.blockJointBayesUpdate F K m T w eta k j = F.zero",
    ),
    (
        "PolymerLean.blockDiag_belief_invariance",
        "∀ (F : PolymerLean.OrderedCharZeroField) (K m : Nat) (T : Fin K → Fin m → Fin m → F.R) "
        "(w : Fin K → F.R) (eta : Fin K → Fin m → F.R), PolymerLean.IsSimplex F K w → "
        "(∀ (k : Fin K), PolymerLean.IsSimplex F m (eta k)) → "
        "(∀ (k : Fin K), PolymerLean.IsSubstochastic F m (T k)) → "
        "F.lt F.zero (PolymerLean.blockTotalProb F K m T w eta) → "
        "PolymerLean.IsSimplex F K (PolymerLean.blockPosteriorWeight F K m T w eta) ∧ "
        "(∀ (k : Fin K), F.lt F.zero (PolymerLean.blockEmissionProb F m (T k) (eta k)) → "
        "PolymerLean.IsSimplex F m (PolymerLean.blockPosteriorWithin F m (T k) (eta k))) ∧ "
        "(∀ (k : Fin K) (j : Fin m), F.lt F.zero (PolymerLean.blockEmissionProb F m (T k) (eta k)) → "
        "PolymerLean.blockJointBayesUpdate F K m T w eta k j = "
        "F.mul (PolymerLean.blockPosteriorWeight F K m T w eta k) "
        "(PolymerLean.blockPosteriorWithin F m (T k) (eta k) j)) ∧ "
        "(PolymerLean.finSum F K fun k => PolymerLean.finSum F m fun j => "
        "PolymerLean.blockJointBayesUpdate F K m T w eta k j) = F.one",
    ),
    (
        "PolymerLean.law_of_total_variance",
        "∀ (F : PolymerLean.OrderedCharZeroField) (K m : Nat) (w : Fin K → F.R) "
        "(eta f : Fin K → Fin m → F.R), (∀ (k : Fin K), PolymerLean.IsSimplex F m (eta k)) → "
        "PolymerLean.mixtureTotalVar F K m w eta f = "
        "F.add (PolymerLean.mixtureBetweenVar F K m w eta f) (PolymerLean.mixtureWithinVar F K m w eta f)",
    ),
    (
        "PolymerLean.mixture_parallel_kappa2_nonneg",
        "∀ (F : PolymerLean.OrderedCharZeroField) (K : Nat) (w p : Fin K → F.R), "
        "PolymerLean.IsSimplex F K w → F.le F.zero (PolymerLean.mixtureParallelKappa2 F K w p)",
    ),
    (
        "PolymerLean.dead_support_collapses_to_bdec",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (W : Fin m → Fin d → F.R) "
        "(b_dec : Fin d → F.R) (f : Fin m → F.R), (∀ (i : Fin m), f i = F.zero) → "
        "∀ (j : Fin d), PolymerLean.affineDecoder F m d W b_dec f j = b_dec j",
    ),
    (
        "PolymerLean.dead_zone_mse_ge_target_variance",
        "∀ (F : PolymerLean.OrderedCharZeroField) (n m d : Nat) (w : Fin n → F.R), "
        "PolymerLean.IsSimplex F n w → ∀ (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R) "
        "(f : Fin n → Fin m → F.R) (mu : Fin n → Fin d → F.R), "
        "(∀ (s : Fin n) (i : Fin m), f s i = F.zero) → "
        "F.le (PolymerLean.finSum F d fun j => PolymerLean.weightedVar F n w fun s => mu s j) "
        "(PolymerLean.stratumMSE F n d w (fun s => PolymerLean.affineDecoder F m d W b_dec (f s)) mu)",
    ),
    (
        "PolymerLean.relu_dead_zone_threshold_theorem",
        "∀ (m d : Nat) (A W : Fin m → Fin d → PolymerLean.QRat) (b_dec : Fin d → PolymerLean.QRat) "
        "(theta : Fin m → PolymerLean.QRat) (x : Fin d → PolymerLean.QRat), "
        "(∀ (i : Fin m), PolymerLean.qField.le (PolymerLean.innerProd PolymerLean.qField d (A i) "
        "fun j => PolymerLean.qField.sub (x j) (b_dec j)) (theta i)) → "
        "(∀ (i : Fin m), PolymerLean.reluSparseCode m d A b_dec theta x i = PolymerLean.qZero) ∧ "
        "∀ (j : Fin d), PolymerLean.affineDecoder PolymerLean.qField m d W b_dec "
        "(PolymerLean.reluSparseCode m d A b_dec theta x) j = b_dec j",
    ),
    (
        "PolymerLean.piecewise_jump_threshold_invariance",
        "∀ (d : Nat) (a x0 v : Fin d → PolymerLean.QRat) (theta h : PolymerLean.QRat), "
        "PolymerLean.innerProd PolymerLean.qField d a x0 = theta → "
        "PolymerLean.innerProd PolymerLean.qField d a v ≠ PolymerLean.qZero → "
        "PolymerLean.qField.lt PolymerLean.qZero h → "
        "PolymerLean.secondDiffZero PolymerLean.qField (fun t => PolymerLean.qRelu "
        "(PolymerLean.qField.sub (PolymerLean.innerProd PolymerLean.qField d a "
        "fun j => PolymerLean.qField.add (x0 j) (PolymerLean.qField.mul t (v j))) theta)) h = "
        "PolymerLean.qMul (PolymerLean.qAbs (PolymerLean.innerProd PolymerLean.qField d a v)) h ∧ "
        "PolymerLean.qField.lt PolymerLean.qZero (PolymerLean.secondDiffZero PolymerLean.qField "
        "(fun t => PolymerLean.qRelu (PolymerLean.qField.sub (PolymerLean.innerProd PolymerLean.qField d a "
        "fun j => PolymerLean.qField.add (x0 j) (PolymerLean.qField.mul t (v j))) theta)) h)",
    ),
    (
        "PolymerLean.single_token_patch_bypass_invariance",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (u h_t delta_t v_self : Fin d → F.R) "
        "(alpha_self : F.R) (alpha : Fin m → F.R) (v_pref : Fin m → Fin d → F.R), "
        "PolymerLean.causalBlockReadout F m d u (fun j => F.add (h_t j) (delta_t j)) v_self alpha_self alpha v_pref = "
        "F.add (PolymerLean.causalBlockReadout F m d u h_t v_self alpha_self alpha v_pref) "
        "(PolymerLean.innerProd F d u delta_t)",
    ),
    (
        "PolymerLean.single_token_patch_strict_conflict_lb",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (u h_t_tgt v_self_tgt : Fin d → F.R) "
        "(alpha_self : F.R) (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R), "
        "(∀ (s : Fin m), F.le F.zero (alpha s)) → "
        "(∀ (s : Fin m), F.le F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) → "
        "∀ (s0 : Fin m), F.lt F.zero (alpha s0) → "
        "F.lt F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s0) (v_pref_tgt s0)) → "
        "F.le (F.mul (alpha s0) (PolymerLean.prefixConflictScore F d u (v_pref_clean s0) (v_pref_tgt s0))) "
        "(F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt)) ∧ "
        "F.lt F.zero (F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt)) ∧ "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean ≠ "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt",
    ),
    (
        "PolymerLean.redundant_anchor_partial_mask_obstruction",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (isLast : Fin m → Bool) "
        "(u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R) (alpha : Fin m → F.R) "
        "(v_pref_clean v_pref_tgt : Fin m → Fin d → F.R), "
        "(∀ (s : Fin m), F.le F.zero (alpha s)) → "
        "(∀ (s : Fin m), F.le F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) → "
        "∀ (s_last s_older : Fin m), isLast s_last = true → isLast s_older = false → "
        "F.lt F.zero (alpha s_last) → "
        "F.lt F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s_last) (v_pref_tgt s_last)) → "
        "F.lt F.zero (alpha s_older) → "
        "F.lt F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s_older) (v_pref_tgt s_older)) → "
        "F.lt F.zero (F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self "
        "(PolymerLean.maskPrefixWeights F m (fun s => !isLast s) alpha) v_pref_clean) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self "
        "(PolymerLean.maskPrefixWeights F m (fun s => !isLast s) alpha) v_pref_tgt)) ∧ "
        "F.lt F.zero (F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self "
        "(PolymerLean.maskPrefixWeights F m isLast alpha) v_pref_clean) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self "
        "(PolymerLean.maskPrefixWeights F m isLast alpha) v_pref_tgt))",
    ),
    (
        "PolymerLean.prefix_subset_patch_conflict_exact",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (patchSet : Fin m → Bool) "
        "(u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R) (alpha : Fin m → F.R) "
        "(v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R), "
        "F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha "
        "(PolymerLean.patchPrefixValues F m d patchSet v_pref_clean v_pref_donor)) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = "
        "F.add (PolymerLean.finSum F m fun s => "
        "F.mul (PolymerLean.maskPrefixWeights F m (fun r => !patchSet r) alpha s) "
        "(PolymerLean.prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) "
        "(PolymerLean.finSum F m fun s => "
        "F.mul (PolymerLean.maskPrefixWeights F m patchSet alpha s) "
        "(PolymerLean.prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s)))",
    ),
    (
        "PolymerLean.prefix_subset_patch_zero_iff",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (patchSet : Fin m → Bool) "
        "(u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R) (alpha : Fin m → F.R) "
        "(v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R), "
        "(∀ (s : Fin m), F.le F.zero (alpha s)) → "
        "(∀ (s : Fin m), F.le F.zero (PolymerLean.prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) → "
        "(∀ (s : Fin m), F.le F.zero (PolymerLean.prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) → "
        "(F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha "
        "(PolymerLean.patchPrefixValues F m d patchSet v_pref_clean v_pref_donor)) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero ↔ "
        "(∀ (s : Fin m), patchSet s = false → "
        "alpha s = F.zero ∨ PolymerLean.prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s) = F.zero) ∧ "
        "(∀ (s : Fin m), patchSet s = true → "
        "alpha s = F.zero ∨ PolymerLean.prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s) = F.zero))",
    ),
    (
        "PolymerLean.full_mask_or_full_prefix_zero_conflict",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m d : Nat) (u h_t_tgt v_self_tgt : Fin d → F.R) "
        "(alpha_self : F.R) (alpha : Fin m → F.R) (v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R), "
        "PolymerLean.IsPrefixTransportAligned F m d u v_pref_donor v_pref_tgt → "
        "PolymerLean.prefixBypass F m d u (PolymerLean.rdAllWeights F m) v_pref_clean = F.zero ∧ "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (PolymerLean.rdAllWeights F m) v_pref_clean = "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (PolymerLean.rdAllWeights F m) v_pref_tgt ∧ "
        "F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (PolymerLean.rdAllWeights F m) v_pref_clean) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (PolymerLean.rdAllWeights F m) v_pref_tgt) = F.zero ∧ "
        "F.sub (PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha "
        "(PolymerLean.patchPrefixValues F m d (PolymerLean.fullPrefixPatchSet m) v_pref_clean v_pref_donor)) "
        "(PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero ∧ "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha "
        "(PolymerLean.patchPrefixValues F m d (PolymerLean.fullPrefixPatchSet m) v_pref_clean v_pref_donor) = "
        "PolymerLean.causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt",
    ),
    (
        "PolymerLean.dft8_parseval",
        "∀ (F : PolymerLean.OrderedCharZeroField) (x : Fin 8 → F.R), "
        "(PolymerLean.finSumE F 8 fun k => PolymerLean.dft8BinEnergy F k x) = "
        "PolymerLean.eOfF F (F.mul (F.ofNat 8) (PolymerLean.sqNorm F 8 x))",
    ),
    (
        "PolymerLean.hadamard_parseval_periodic_invariance",
        "∀ (F : PolymerLean.OrderedCharZeroField), "
        "(∀ (k : Fin 4) (mu4 : Fin 4 → Fin 4 → F.R), "
        "PolymerLean.periodicBinEnergyF F 4 4 (PolymerLean.cos4 F k) (PolymerLean.sin4 F k) "
        "(fun n => PolymerLean.matVecF F 4 (PolymerLean.h4Mat F) (mu4 n)) = "
        "PolymerLean.periodicBinEnergyF F 4 4 (PolymerLean.cos4 F k) (PolymerLean.sin4 F k) mu4) ∧ "
        "(∀ (k : Fin 8) (mu4 : Fin 8 → Fin 4 → F.R), "
        "PolymerLean.periodicBinEnergyE F 8 4 (PolymerLean.cos8 F k) (PolymerLean.sin8 F k) "
        "(fun n => PolymerLean.matVecF F 4 (PolymerLean.h4Mat F) (mu4 n)) = "
        "PolymerLean.periodicBinEnergyE F 8 4 (PolymerLean.cos8 F k) (PolymerLean.sin8 F k) mu4) ∧ "
        "(∀ (k : Fin 4) (mu16 : Fin 4 → Fin 16 → F.R), "
        "PolymerLean.periodicBinEnergyF F 4 16 (PolymerLean.cos4 F k) (PolymerLean.sin4 F k) "
        "(fun n => PolymerLean.matVecF F 16 (PolymerLean.h16Mat F) (mu16 n)) = "
        "PolymerLean.periodicBinEnergyF F 4 16 (PolymerLean.cos4 F k) (PolymerLean.sin4 F k) mu16) ∧ "
        "(∀ (k : Fin 8) (mu16 : Fin 8 → Fin 16 → F.R), "
        "PolymerLean.periodicBinEnergyE F 8 16 (PolymerLean.cos8 F k) (PolymerLean.sin8 F k) "
        "(fun n => PolymerLean.matVecF F 16 (PolymerLean.h16Mat F) (mu16 n)) = "
        "PolymerLean.periodicBinEnergyE F 8 16 (PolymerLean.cos8 F k) (PolymerLean.sin8 F k) mu16)",
    ),
    (
        "PolymerLean.quantization_dft_perturbation_bound",
        "∀ (F : PolymerLean.OrderedCharZeroField) (m : Nat) (A E : Fin m → F.R) (MA ME : F.R), "
        "F.le F.zero MA → F.le F.zero ME → F.le (PolymerLean.sqNorm F m A) (F.sq MA) → "
        "F.le (PolymerLean.sqNorm F m E) (F.sq ME) → "
        "F.sub (PolymerLean.sqNorm F m fun i => F.add (A i) (E i)) (PolymerLean.sqNorm F m A) = "
        "F.add (F.mul (F.ofNat 2) (PolymerLean.innerProd F m A E)) (PolymerLean.sqNorm F m E) ∧ "
        "F.le (F.sq (F.sub (F.sub (PolymerLean.sqNorm F m fun i => F.add (A i) (E i)) (PolymerLean.sqNorm F m A)) "
        "(PolymerLean.sqNorm F m E))) (F.mul (F.ofNat 4) (F.mul (PolymerLean.sqNorm F m A) (PolymerLean.sqNorm F m E))) ∧ "
        "F.le (F.neg (F.add (F.mul (F.ofNat 2) (F.mul MA ME)) (PolymerLean.sqNorm F m E))) "
        "(F.sub (PolymerLean.sqNorm F m fun i => F.add (A i) (E i)) (PolymerLean.sqNorm F m A)) ∧ "
        "F.le (F.sub (PolymerLean.sqNorm F m fun i => F.add (A i) (E i)) (PolymerLean.sqNorm F m A)) "
        "(F.add (F.mul (F.ofNat 2) (F.mul MA ME)) (PolymerLean.sqNorm F m E))",
    ),
    (
        "PolymerLean.outlier_group_variance_amplification",
        "∀ (F : PolymerLean.OrderedCharZeroField) (M sigma L : F.R), "
        "F.lt F.zero M → F.lt F.zero sigma → F.lt F.zero L → F.lt sigma M → "
        "F.div (F.sq (PolymerLean.groupQuantStep F M L)) (F.sq (PolymerLean.groupQuantStep F sigma L)) = "
        "F.sq (F.div M sigma) ∧ "
        "F.div (PolymerLean.groupQuantSqError F M L) (PolymerLean.groupQuantSqError F sigma L) = "
        "F.sq (F.div M sigma) ∧ "
        "F.lt F.one (F.sq (F.div M sigma)) ∧ "
        "F.lt (PolymerLean.groupQuantSqError F sigma L) (PolymerLean.groupQuantSqError F M L)",
    ),
)

EXPECTED_LEAN_FILES = (
    "PolymerLean.lean",
    "PolymerLean/FieldQ.lean",
    "PolymerLean/NonergodicBeliefSimplex.lean",
    "PolymerLean/AffineBiasCollapse.lean",
    "PolymerLean/PrefixAttentionBypass.lean",
    "PolymerLean/PeriodicHarmonicQuantizationWarp.lean",
    "VerifyAxioms.lean",
)

LEAN_LIBRARY_MODULE_FILES = (
    "PolymerLean/FieldQ.lean",
    "PolymerLean/NonergodicBeliefSimplex.lean",
    "PolymerLean/AffineBiasCollapse.lean",
    "PolymerLean/PrefixAttentionBypass.lean",
    "PolymerLean/PeriodicHarmonicQuantizationWarp.lean",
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
    "Classical",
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
    "encode",
    "exists",
    "hexdigest",
    "items",
    "join",
    "lower",
    "lstrip",
    "parent",
    "relative_to",
    "replace",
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
    "q_abs",
    "q_relu",
    "q_floor_int",
    "q_floor_quant",
    "q_dot",
    "q_sq_norm",
    "q_weighted_mean",
    "q_weighted_var",
    "q_weighted_cov",
    "es2_add",
    "es2_mul",
    "es2_sq",
    "verify_nonergodic_simplex_oracle",
    "verify_affine_bias_collapse_oracle",
    "verify_prefix_attention_bypass_oracle",
    "verify_periodic_harmonic_warp_oracle",
    "run_r5_scientific_controls",
})

# Non-self-matching leak needles
LEAK_NEEDLES = (
    "/ho" + "me/",
    "/Us" + "ers/",
    "back" + "ward(",
)
STANDALONE_INTERNAL_NEEDLES = (
    "Track " + "S2" + "61",
    "EXP-" + "Q1" + "29",
    "S2" + "63",
    "arm4b_" + "polymer_lean",
    "SOP-" + "12",
    "Portal " + "362",
    "Projects/" + "expedition",
    "aleth" + "eia",
)


# ==========================================================================
# Section 1: Fail-Closed IO (O_NOFOLLOW + Dirfd Walk + fstat + Atomic Write)
# ==========================================================================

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


def _open_dir_chain_nofollow(dir_path: Path) -> int:
    """Walk every ancestor segment of `dir_path` via O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC."""
    require(hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"), "IO_NO_O_NOFOLLOW", "OS lacks O_NOFOLLOW/O_DIRECTORY")
    abs_dir = Path(os.path.abspath(str(dir_path)))
    parts = abs_dir.parts
    require(len(parts) >= 1 and parts[0] == "/", "PATH_NOT_ABS", f"Expected absolute POSIX path: {abs_dir}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    cur_fd = os.open("/", dir_flags)
    handed_off = False
    try:
        for seg in parts[1:]:
            require(seg not in ("", ".", ".."), "PATH_BAD_SEGMENT", f"Unsafe path segment {seg!r} in {abs_dir}")
            try:
                nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise VerificationError("IO_SYMLINK_ANCESTOR", f"Symlink/non-dir ancestor {seg!r} in {abs_dir}") from exc
                raise VerificationError("IO_OPEN_DIR_ERROR", f"Cannot open dir segment {seg!r} of {abs_dir}: {exc}") from exc
            os.close(cur_fd)
            cur_fd = nxt_fd
        handed_off = True
        return cur_fd
    finally:
        if not handed_off and cur_fd >= 0:
            os.close(cur_fd)


def _open_parent_dirfd_nofollow(path: Path) -> tuple[int, str]:
    """Open the parent directory of `path` with O_DIRECTORY|O_NOFOLLOW and return `(dirfd, leaf)`."""
    abs_path = Path(os.path.abspath(str(path)))
    parts = abs_path.parts
    require(len(parts) >= 2 and parts[0] == "/", "PATH_NOT_ABS", f"Expected absolute file path: {abs_path}")
    leaf = parts[-1]
    require(leaf not in ("", ".", ".."), "PATH_BAD_SEGMENT", f"Unsafe leaf segment {leaf!r} in {abs_path}")
    parent_fd = _open_dir_chain_nofollow(abs_path.parent)
    return parent_fd, leaf


def _validated_arm_root(script_file: str) -> Path:
    """Validate script root directory without Path.resolve() by walking O_NOFOLLOW."""
    script_abs = Path(os.path.abspath(script_file))
    parent_fd, leaf = _open_parent_dirfd_nofollow(script_abs)
    try:
        st = os.lstat(leaf, dir_fd=parent_fd)
        require(stat.S_ISREG(st.st_mode), "IO_NOT_REGULAR", f"Script is not regular file: {script_abs}")
    finally:
        os.close(parent_fd)
    return script_abs.parent


def _verify_fstat_unchanged(st_pre: Any, st_post: Any, total: int, path: Path) -> None:
    require(stat.S_ISREG(st_post.st_mode), "IO_NOT_REGULAR", f"Post-read non-regular file: {path}")
    require(
        st_pre.st_ino == st_post.st_ino
        and st_pre.st_dev == st_post.st_dev
        and st_pre.st_size == st_post.st_size
        and st_pre.st_mtime_ns == st_post.st_mtime_ns
        and total == st_post.st_size,
        "IO_TOCTOU_FSTAT_MISMATCH",
        f"File metadata changed during read: {path}",
    )


def read_regular_file_bytes(path: Path, *, max_bytes: int = MAX_READ_BYTES) -> bytes:
    """Read regular file bytes via O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + pre/post fstat."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    dirfd, leaf = _open_parent_dirfd_nofollow(path)
    fd = -1
    try:
        try:
            fd = os.open(leaf, flags, dir_fd=dirfd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise VerificationError("IO_SYMLINK_REJECTED", f"Symlink rejected: {path}") from exc
            raise VerificationError("IO_OPEN_ERROR", f"Cannot open {path}: {exc}") from exc
        st_pre = os.fstat(fd)
        require(stat.S_ISREG(st_pre.st_mode), "IO_NOT_REGULAR", f"Non-regular file rejected: {path}")
        require(st_pre.st_size <= max_bytes, "IO_TOO_LARGE", f"File exceeds {max_bytes} bytes: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            require(total <= max_bytes, "IO_TOO_LARGE", f"File grew past {max_bytes} bytes: {path}")
            chunks.append(buf)
        st_post = os.fstat(fd)
        _verify_fstat_unchanged(st_pre, st_post, total, path)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dirfd)


def decode_lf_utf8(raw: bytes, label: str) -> str:
    require(b"\r" not in raw, "READ_CRLF_REJECTED", f"CRLF byte rejected in {label}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError("READ_UTF8_ERROR", f"Invalid UTF-8 in {label}: {exc}") from exc


def read_lf_utf8(path: Path) -> str:
    raw = read_regular_file_bytes(path)
    return decode_lf_utf8(raw, str(path))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_file_bytes(path))


def atomic_write_lf_utf8(path: Path, text: str) -> None:
    """Atomically write LF-only UTF-8 via O_CREAT|O_EXCL|O_NOFOLLOW + fsync(fd) + fsync(dirfd)."""
    require("\r" not in text, "WRITE_CRLF_REJECTED", f"Refusing CRLF write to {path}")
    data = text.encode("utf-8")
    dirfd, leaf = _open_parent_dirfd_nofollow(path)
    tmp_name = f".{leaf}.tmp.{os.getpid()}"
    wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = -1
    created = False
    try:
        for attempt in range(32):
            cand = tmp_name if attempt == 0 else f"{tmp_name}.{attempt}"
            try:
                fd = os.open(cand, wflags, 0o644, dir_fd=dirfd)
                tmp_name = cand
                created = True
                break
            except FileExistsError:
                continue
        require(created and fd >= 0, "WRITE_TMP_EXHAUSTED", f"Could not create temp file for {path}")
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            require(n > 0, "WRITE_SHORT", f"Zero-byte write to {path}")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, leaf, src_dir_fd=dirfd, dst_dir_fd=dirfd)
        created = False
        os.fsync(dirfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if created:
            try:
                os.unlink(tmp_name, dir_fd=dirfd)
            except OSError:
                pass
        os.close(dirfd)


# ==========================================================================
# Section 2: Strict JSON Parsing, Finite/Sign Guards, & Strict Type Equality
# ==========================================================================

def _parse_int_strict(tok: str) -> int:
    digits = tok.lstrip("-")
    require(len(digits) <= MAX_INT_DIGITS, "JSON_INT_TOO_LARGE", f"JSON int exceeds {MAX_INT_DIGITS} digits")
    return int(tok)


def _parse_float_finite(tok: str) -> Any:
    raise VerificationError("JSON_FLOAT_FORBIDDEN", f"Float literal forbidden in exact-Q JSON: {tok!r}")


def _check_finite_nonneg_zero_float(x: Any) -> None:
    if type(x) is float:
        require(math.isfinite(x), "JSON_NONFINITE_FLOAT", f"Non-finite float: {x!r}")
        require(not (x == 0.0 and math.copysign(1.0, x) < 0.0), "JSON_NEG_ZERO", "Negative zero rejected")


def _reject_json_constant(tok: str) -> Any:
    raise VerificationError("JSON_NONFINITE_CONSTANT", f"Forbidden JSON constant: {tok!r}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_json_strict(raw: str) -> Any:
    require("\r" not in raw, "JSON_CRLF", "CRLF rejected in JSON")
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
    except (ValueError, TypeError) as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Invalid JSON: {exc}") from exc


def parse_json_strict_allow_finite_float(raw: str) -> Any:
    """Variant used in R5 negative-control probes for overflow/underflow/-0.0 detection."""
    def _parse_f(tok: str) -> float:
        v = float(tok)
        require(math.isfinite(v), "JSON_FLOAT_OVERFLOW", f"Non-finite float overflow: {tok!r}")
        _check_finite_nonneg_zero_float(v)
        if v == 0.0:
            mantissa = tok.lower().split("e")[0].lstrip("+-").replace(".", "")
            require(all(ch == "0" for ch in mantissa), "JSON_FLOAT_UNDERFLOW", f"Float underflow to 0.0: {tok!r}")
        return v

    try:
        return json.loads(
            raw,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_reject_json_constant,
            parse_int=_parse_int_strict,
            parse_float=_parse_f,
        )
    except VerificationError:
        raise
    except (ValueError, TypeError) as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Invalid JSON: {exc}") from exc


def canonical_json_bytes(obj: Any) -> bytes:
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return txt.encode("utf-8")


def formatted_json_text(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if a is None or type(a) is bool or type(a) is int or type(a) is str:
        return a == b
    if type(a) is float:
        _check_finite_nonneg_zero_float(a)
        _check_finite_nonneg_zero_float(b)
        return a == b
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    return False


def _is_under_tmpdir(target: Path) -> bool:
    tmp_root = os.path.realpath(tempfile.gettempdir())
    t_abs = os.path.abspath(str(target))
    if t_abs == tmp_root:
        return False
    return t_abs.startswith(tmp_root + os.sep)


def _copy_lean_payload_to_tmp(staged_files: dict[str, bytes], dst_root: Path) -> None:
    """Write already-read TOCTOU-free file bytes into clean /tmp directory."""
    require(_is_under_tmpdir(dst_root), "TMP_STAGE_UNSAFE", f"Not under tmpdir: {dst_root}")
    for rel, data in sorted(staged_files.items()):
        rel_p = Path(rel)
        require(not rel_p.is_absolute() and ".." not in rel_p.parts, "TMP_BAD_REL", f"Unsafe rel path: {rel}")
        out_path = dst_root.joinpath(rel_p)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_lf_utf8(out_path, decode_lf_utf8(data, rel))


def _remove_tmp_tree(dst_root: Path, *, ignore_os_errors: bool = False) -> None:
    """Safely remove an isolated /tmp directory without ever following symlinks."""
    if not os.path.lexists(dst_root):
        return
    if dst_root.is_symlink():
        raise VerificationError("TMP_DELETE_SYMLINK", f"Refusing to delete symlink tmp root: {dst_root}")
    require(_is_under_tmpdir(dst_root), "TMP_DELETE_UNSAFE", f"Refusing delete outside tmpdir: {dst_root}")
    # Walk ancestors to ensure no symlinked component
    cur = Path("/")
    dst_abs = Path(os.path.abspath(str(dst_root)))
    for seg in dst_abs.parts[1:]:
        cur = cur.joinpath(seg)
        if cur.is_symlink():
            raise VerificationError("TMP_DELETE_SYMLINK", f"Symlink ancestor during tmp cleanup: {cur}")
    try:
        for root, dirs, files in os.walk(str(dst_root), topdown=False, followlinks=False):
            root_p = Path(root)
            for fname in files:
                os.unlink(root_p.joinpath(fname))
            for dname in dirs:
                dp = root_p.joinpath(dname)
                if dp.is_symlink():
                    os.unlink(dp)
                else:
                    os.rmdir(dp)
        os.rmdir(dst_root)
    except OSError:
        if not ignore_os_errors:
            raise


# ==========================================================================
# Section 3: Full Lean 4 Lexer (interp_stack) & Static Lean Source Auditor
# ==========================================================================

def _is_lean_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_" or ch == "«"


def _is_lean_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'."


def lex_clean_lean_source(src: str, *, mask_literals: bool = True) -> str:
    """
    Character-by-character Lean 4 lexer handling:
      - Nested block comments `/- ... -/`
      - Line comments `-- ...`
      - Raw strings `r"..."`, `r#"..."#`
      - Interpolated strings `s!"{...}"` and `<ident>!"{...}"` via `interp_stack`,
        preserving interpolated Lean code expressions for full static scanning!
      - Standard strings `"..."` and char literals `'a'`, `'\\''`
      - Escaped identifiers `«...»`
    """
    n = len(src)
    out: list[str] = []
    # Stack entries: ("code", brace_depth) or ("interp", brace_depth_inside_hole)
    interp_stack: list[int] = []
    i = 0

    def emit_blank(ch: str) -> None:
        out.append("\n" if ch == "\n" else " ")

    while i < n:
        ch = src[i]
        # Escaped identifier `«...»` (checked before comment starters so `«/-»` is not a comment)
        if ch == "«":
            out.append(ch)
            i += 1
            closed_id = False
            while i < n:
                c2 = src[i]
                out.append(c2)
                i += 1
                if c2 == "»":
                    closed_id = True
                    break
            require(closed_id, "LEAN_UNTERMINATED_IDENT", "Unterminated Lean guillemet identifier")
            continue
        # Raw string `r"..."` or `r#"..."#` (checked before comments so `r#"/-"#` is not a comment)
        if ch == "r" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                closing = '"' + ("#" * hashes)
                for k in range(i, j + 1):
                    out.append(" " if mask_literals else src[k])
                i = j + 1
                found_end = False
                while i < n:
                    if src.startswith(closing, i):
                        for k in range(len(closing)):
                            out.append(" " if mask_literals else src[i + k])
                        i += len(closing)
                        found_end = True
                        break
                    emit_blank(src[i]) if mask_literals else out.append(src[i])
                    i += 1
                require(found_end, "LEAN_UNTERMINATED_RAW_STR", "Unterminated raw string literal")
                continue
        # Interpolated string `<ident>!"..."` (e.g. `s!"{...}"` or `m!"{...}"`)
        if _is_lean_ident_start(ch) and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            j = i + 1
            while j < n and _is_lean_ident_char(src[j]):
                j += 1
            if j + 1 < n and src[j] == "!" and src[j + 1] == '"':
                for k in range(i, j + 2):
                    out.append(" " if mask_literals else src[k])
                i = j + 2
                # Scan string literal until unescaped `"` or `{` hole
                interp_closed_or_hole = False
                while i < n:
                    c2 = src[i]
                    if c2 == "\\" and i + 1 < n:
                        emit_blank(src[i]) if mask_literals else out.append(src[i])
                        emit_blank(src[i + 1]) if mask_literals else out.append(src[i + 1])
                        i += 2
                    elif c2 == '"':
                        out.append(" " if mask_literals else c2)
                        i += 1
                        interp_closed_or_hole = True
                        break
                    elif c2 == "{":
                        # Enter interpolated Lean expression hole: push brace depth 1 and resume code lexing!
                        out.append(" ")
                        i += 1
                        interp_stack.append(1)
                        interp_closed_or_hole = True
                        break
                    else:
                        emit_blank(c2) if mask_literals else out.append(c2)
                        i += 1
                require(interp_closed_or_hole, "LEAN_UNTERMINATED_INTERP_STR", "Unterminated Lean interpolated string literal")
                continue
        # Standard string literal `"..."` (checked before comments so `"/-"` / `"--"` is not a comment)
        if ch == '"':
            out.append(" " if mask_literals else ch)
            i += 1
            closed = False
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    emit_blank(src[i]) if mask_literals else out.append(src[i])
                    emit_blank(src[i + 1]) if mask_literals else out.append(src[i + 1])
                    i += 2
                elif c2 == '"':
                    out.append(" " if mask_literals else c2)
                    i += 1
                    closed = True
                    break
                else:
                    emit_blank(c2) if mask_literals else out.append(c2)
                    i += 1
            require(closed, "LEAN_UNTERMINATED_STR", "Unterminated Lean string literal")
            continue
        # Char literal `'a'` or `'\''` (distinct from prime identifier suffix `x'`)
        if ch == "'" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            if i + 2 < n and src[i + 1] != "\\" and src[i + 2] == "'":
                for k in range(3):
                    out.append(" " if mask_literals else src[i + k])
                i += 3
                continue
            if i + 3 < n and src[i + 1] == "\\" and src[i + 3] == "'":
                for k in range(4):
                    out.append(" " if mask_literals else src[i + k])
                i += 4
                continue
        # Line comment `--`
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Nested block comment `/- ... -/` (quotes inside comments are ignored, matching Lean 4)
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            depth = 1
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "-":
                    depth += 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                elif src[i] == "-" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                else:
                    emit_blank(src[i])
                    i += 1
            require(depth == 0, "LEAN_UNTERMINATED_COMMENT", "Unterminated Lean block comment")
            continue
        # If inside an interpolated expression hole, track `{` and `}`
        if interp_stack:
            if ch == "{":
                interp_stack[-1] += 1
                out.append(ch)
                i += 1
                continue
            if ch == "}":
                interp_stack[-1] -= 1
                if interp_stack[-1] == 0:
                    interp_stack.pop()
                    out.append(" ")
                    i += 1
                    # Resume enclosing interpolated string literal
                    resumed_closed_or_hole = False
                    while i < n:
                        c2 = src[i]
                        if c2 == "\\" and i + 1 < n:
                            emit_blank(src[i]) if mask_literals else out.append(src[i])
                            emit_blank(src[i + 1]) if mask_literals else out.append(src[i + 1])
                            i += 2
                        elif c2 == '"':
                            out.append(" " if mask_literals else c2)
                            i += 1
                            resumed_closed_or_hole = True
                            break
                        elif c2 == "{":
                            out.append(" ")
                            i += 1
                            interp_stack.append(1)
                            resumed_closed_or_hole = True
                            break
                        else:
                            emit_blank(c2) if mask_literals else out.append(c2)
                            i += 1
                    require(resumed_closed_or_hole, "LEAN_UNTERMINATED_INTERP_STR", "Unterminated Lean interpolated string literal")
                    continue
                out.append(ch)
                i += 1
                continue
        out.append(ch)
        i += 1
    require(len(interp_stack) == 0, "LEAN_UNTERMINATED_INTERP", "Unterminated Lean interpolated string hole")
    return "".join(out)


def _strip_outer_parens(cur: str) -> str:
    cur = cur.strip()
    while cur.startswith("(") and cur.endswith(")"):
        depth = 0
        matched = True
        for idx, ch in enumerate(cur):
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth -= 1
                if depth == 0 and idx != len(cur) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def _normalize_prop_expr(expr: str) -> str:
    cur = expr.strip()
    while True:
        prev = cur
        cur = _strip_outer_parens(cur)
        # Peel type annotations `(P : Prop)`
        m_ascr = re.match(r"^(.+?)\s*:\s*Prop\s*$", cur, flags=re.DOTALL)
        if m_ascr:
            cand = m_ascr.group(1).strip()
            depth = 0
            balanced = True
            for ch in cand:
                if ch in "([{⦃":
                    depth += 1
                elif ch in ")]}⦄":
                    depth -= 1
                    if depth < 0:
                        balanced = False
                        break
            if balanced and depth == 0:
                cur = cand
        # Peel `_root_.` prefix
        if cur.startswith("_root_."):
            cur = cur[len("_root_."):].strip()
        # Peel `show Prop from P`
        m_show = re.match(r"^show\s+Prop\s+from\s+(.+)$", cur, flags=re.DOTALL)
        if m_show:
            cur = m_show.group(1).strip()
        if cur == prev:
            break
    return cur


def _split_depth0_ops(expr: str, ops: tuple[str, ...]) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in "([{⦃":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch in ")]}⦄":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        if depth == 0:
            matched_op = None
            for op in ops:
                if expr.startswith(op, i):
                    matched_op = op
                    break
            if matched_op is not None:
                parts.append("".join(buf).strip())
                buf = []
                i += len(matched_op)
                continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf).strip())
    return parts


def _has_vacuous_domain_binder(text: str) -> bool:
    """
    Syntactic vacuity & contradiction screen for hypothesis/binder positions.
    Screens empty domains (excluding inhabited `Empty -> T` function spaces),
    arithmetic/boolean/ordered-field constant contradictions (`0 = 1`, `true = false`,
    `F.zero = F.one`, `F.lt F.one F.zero`, `F.le F.one F.zero`), and irreflexive
    contradictions (`x ≠ x`, `F.lt x x`, `x < x`, `¬True`).
    Note: This static screen is syntactic by design; semantic non-vacuity is anchored
    by live kernel-pinned milestone signatures (`MILESTONE_TYPE_PINS`) and concrete
    constructive rational witnesses (`*_witness_q`) across all four modules.
    """
    if re.search(r":\s*(?:_root_\.)?(?:False|Empty|PEmpty|Fin\s+0)\b(?!\s*(?:→|->))", text):
        return True
    if re.search(r"\b(?:0\s*=\s*[1-9]\d*|[1-9]\d*\s*=\s*0|0\s*=\s*[A-Za-z_]\w*\s*\+\s*1|[A-Za-z_]\w*\s*\+\s*1\s*=\s*0)\b", text):
        return True
    if re.search(r"\b([A-Za-z_][A-Za-z0-9_']*)\s*(?:≠|!=)\s*\1\b", text):
        return True
    if re.search(r"\b(?:Not\s+True|¬\s*True)\b", text):
        return True
    # Irreflexive strict order contradictions (`F.lt x x`, `qField.lt x x`, `qLt x x`, `x < x`, `x > x`)
    if re.search(r"\b(?:[A-Za-z_][A-Za-z0-9_']*\.lt|qLt)\s+([A-Za-z_][A-Za-z0-9_.']*|\d+)\s+\1\b", text):
        return True
    if re.search(r"(?:^|[\s(])([A-Za-z_][A-Za-z0-9_.']*|\d+)\s*(?:<|(?<!-)>)\s*\1(?=$|[\s),;])", text):
        return True
    # Contradictory ordered-field, rational, and boolean constants
    if re.search(
        r"\b(?:[A-Za-z_][A-Za-z0-9_']*\.(?:lt|le)\s+[A-Za-z_][A-Za-z0-9_']*\.one\s+[A-Za-z_][A-Za-z0-9_']*\.zero|"
        r"(?:qField\.(?:lt|le)|qLt)\s+qOne\s+qZero|"
        r"[A-Za-z_][A-Za-z0-9_']*\.zero\s*=\s*[A-Za-z_][A-Za-z0-9_']*\.one|"
        r"[A-Za-z_][A-Za-z0-9_']*\.one\s*=\s*[A-Za-z_][A-Za-z0-9_']*\.zero|"
        r"qZero\s*=\s*qOne|qOne\s*=\s*qZero|"
        r"(?:Bool\.)?true\s*=\s*(?:Bool\.)?false|(?:Bool\.)?false\s*=\s*(?:Bool\.)?true)\b",
        text,
    ):
        return True
    return False


def _is_vacuous_prop(expr: str, depth: int = 0) -> bool:
    """Syntactic vacuity screen on normalized propositions (semantic non-vacuity is enforced via kernel pins & witnesses)."""
    if depth > 12:
        return False
    cur = _normalize_prop_expr(expr)
    if cur in ("True", "PTrue"):
        return True
    # Check depth-0 conjunctions
    conjs = _split_depth0_ops(cur, ("∧", "/\\"))
    if len(conjs) > 1:
        if all(_is_vacuous_prop(c, depth + 1) for c in conjs):
            return True
    # Check depth-0 arrows `A -> B` / `A → B`
    arrows = _split_depth0_ops(cur, ("→", "->"))
    if len(arrows) > 1:
        for prem in arrows[:-1]:
            if _has_vacuous_domain_binder(": " + prem) or _normalize_prop_expr(prem) in ("False", "Empty", "PEmpty", "Fin 0"):
                return True
        return _is_vacuous_prop(arrows[-1], depth + 1)
    # Check leading universal quantifier `∀ ..., body`
    if cur.startswith("∀") or re.match(r"^forall\b", cur):
        d = 0
        comma = -1
        for idx, ch in enumerate(cur):
            if ch in "([{⦃":
                d += 1
            elif ch in ")]}⦄":
                d = max(0, d - 1)
            elif ch == "," and d == 0:
                comma = idx
                break
        if comma > 0:
            binders = cur[:comma]
            body = cur[comma + 1:]
            if _has_vacuous_domain_binder(binders):
                return True
            return _is_vacuous_prop(body, depth + 1)
    return False


def _extract_theorem_signature_spans(cleaned_src: str) -> list[tuple[str, str]]:
    spans: list[tuple[str, str]] = []
    lines = cleaned_src.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        s = lines[i].strip()
        m = re.match(r"^theorem\s+([A-Za-z_][A-Za-z0-9_'.]*)\b(.*)$", s)
        if not m:
            i += 1
            continue
        tname = m.group(1)
        sig_parts = [m.group(2)]
        j = i
        found_body = False
        while j < n:
            cur_line = sig_parts[-1] if j == i else lines[j]
            if j > i and cur_line.lstrip().startswith("|"):
                found_body = True
                break
            if j > i:
                sig_parts.append(cur_line)
            if ":=" in cur_line:
                found_body = True
                break
            j += 1
        require(found_body, "LEAN_THEOREM_NO_ASSIGN", f"Missing `:=` or pattern match in theorem {tname}")
        full_sig = "\n".join(sig_parts).split(":=", 1)[0]
        spans.append((tname, full_sig))
        i = j + 1 if j > i and ":=" in lines[j] else max(i + 1, j)
    return spans


def _audit_lean_file_static(rel: str, raw_src: str) -> dict[str, Any]:
    cleaned = lex_clean_lean_source(raw_src, mask_literals=True)

    # Check top-of-file single-token imports only (no mid-file, modified, or multi-token imports)
    seen_non_import = False
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^module\b", s):
            raise VerificationError("LEAN_FORBIDDEN_MODULE", f"Forbidden `module` header in {rel}:{lineno}")
        if re.search(r"\bimport\b", s):
            require(not seen_non_import, "LEAN_MIDFILE_IMPORT", f"Mid-file or inline import in {rel}:{lineno}")
            m_imp = re.match(r"^import\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", s)
            require(m_imp is not None, "LEAN_BAD_IMPORT", f"Malformed/multi-token import in {rel}:{lineno}: {s!r}")
            mod_name = m_imp.group(1)
            allowed_imp = (
                mod_name == "PolymerLean"
                or mod_name.startswith("PolymerLean.")
                or mod_name == "Init"
                or mod_name.startswith("Init.")
            )
            require(allowed_imp, "LEAN_NON_INIT_IMPORT", f"Forbidden non-Init import {mod_name!r} in {rel}:{lineno}")
        else:
            seen_non_import = True

    # Ban `#eval`, `#check`, `#reduce`, `#synth`, `Grind.BVDecide`, `decide (config := ...)`, `@[`, `; decl`, `Decidable.em`
    if rel != "VerifyAxioms.lean":
        for bad_cmd in ("#eval", "#check", "#reduce", "#synth", "#print"):
            require(bad_cmd not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden command {bad_cmd!r} in {rel}")
    else:
        for bad_cmd in ("#eval", "#check", "#reduce", "#synth"):
            require(bad_cmd not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden command {bad_cmd!r} in {rel}")
    require("Grind.BVDecide" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden Grind.BVDecide in {rel}")
    require("Decidable.em" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden Decidable.em in {rel}")
    require(re.search(r"\bdecide\s*\(\s*config\s*:=", cleaned) is None, "LEAN_FORBIDDEN_TOKEN", f"Forbidden decide(config:=) in {rel}")
    require("@[" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden attribute @[ in {rel}")
    require(
        re.search(r";\s*(?:structure|inductive|def|abbrev|theorem|axiom|opaque|instance|open)\b", cleaned) is None,
        "LEAN_SEMICOLON_DECL",
        f"Semicolon-chained declaration in {rel}",
    )

    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", cleaned):
        require(tok not in FORBIDDEN_LEAN_TOKENS, "LEAN_FORBIDDEN_TOKEN", f"Forbidden token {tok!r} in {rel}")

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
                require(idx == 0, "LEAN_NON_LEADING_DECL", f"Non-leading decl keyword {tok!r} in {rel}:{lineno}")

    # Root file PolymerLean.lean must contain ONLY imports (0 declarations)
    if rel == "PolymerLean.lean":
        for line in cleaned.splitlines():
            s = line.strip()
            if s:
                require(s.startswith("import "), "LEAN_ROOT_NON_IMPORT", f"Non-import in PolymerLean.lean: {s!r}")

    # Check every theorem signature
    thm_spans = _extract_theorem_signature_spans(cleaned)
    for tname, sig in thm_spans:
        for bad_kw in ("let", "letI", "have", "haveI", "suffices", "open"):
            if re.search(rf"\b{bad_kw}\b", sig):
                raise VerificationError(
                    "FAIL_TYPE_SIG_LOCAL_BINDING",
                    f"Local binding keyword {bad_kw!r} in theorem signature {tname} ({rel})",
                )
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
        ret_type_raw = sig[first_colon + 1:]
        require(not _has_vacuous_domain_binder(param_prefix), "LEAN_VACUOUS_TRUE_THEOREM", f"Vacuous binder in {tname} ({rel})")
        require(not _is_vacuous_prop(ret_type_raw), "LEAN_VACUOUS_TRUE_THEOREM", f"Vacuous prop in {tname} ({rel})")

    # Extract explicit declarations using full namespace/section stack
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
                ns_parts = [p for p in s[len("namespace "):].strip().split(".") if p]
                scope_stack.append(("namespace", ns_parts))
                continue
            if s == "section" or s.startswith("section "):
                sec_name = s[len("section"):].strip()
                sec_parts = [p for p in sec_name.split(".") if p] if sec_name else []
                scope_stack.append(("section", sec_parts))
                continue
            if s == "end" or s.startswith("end "):
                end_name = s[len("end"):].strip()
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
                        elif len(top_parts) > len(end_parts) and top_parts[-len(end_parts):] == end_parts:
                            scope_stack[-1] = (kind, top_parts[:-len(end_parts)])
                            end_parts = []
                        elif len(end_parts) > len(top_parts) and top_parts and end_parts[-len(top_parts):] == top_parts:
                            scope_stack.pop()
                            end_parts = end_parts[:-len(top_parts)]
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
    """Strict section-scoped dict-typed parser & validator for lakefile.toml."""
    require("\r" not in raw, "LAKEFILE_CRLF", "CRLF in lakefile.toml")
    top_keys: dict[str, Any] = {}
    libs: list[dict[str, Any]] = []
    cur_section = "top"
    cur_lib: dict[str, Any] | None = None

    top_allowed = frozenset({"name", "version", "license", "defaultTargets"})
    lib_allowed = frozenset({"name", "globs"})

    for lineno, raw_line in enumerate(raw.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[lean_lib]]":
            cur_section = "lean_lib"
            cur_lib = {}
            libs.append(cur_lib)
            continue
        require(not line.startswith("["), "LAKEFILE_BAD_SECTION", f"Unsupported section in lakefile.toml:{lineno}: {line!r}")
        require("=" in line, "LAKEFILE_SYNTAX", f"Malformed line in lakefile.toml:{lineno}: {line!r}")
        k_raw, v_raw = line.split("=", 1)
        key = k_raw.strip()
        val_str = v_raw.strip()
        require(key in ALLOWED_LAKEFILE_KEYS, "LAKEFILE_FORBIDDEN_KEY", f"Forbidden lakefile key {key!r}")
        val = parse_json_strict(val_str)
        if cur_section == "top":
            require(key in top_allowed, "LAKEFILE_FORBIDDEN_KEY", f"Disallowed top-level key {key!r}")
            require(key not in top_keys, "LAKEFILE_DUP_KEY", f"Duplicate top-level key {key!r}")
            top_keys[key] = val
        else:
            require(cur_lib is not None, "LAKEFILE_INTERNAL", "Missing lean_lib section")
            require(key in lib_allowed, "LAKEFILE_FORBIDDEN_KEY", f"Disallowed lean_lib key {key!r}")
            require(key not in cur_lib, "LAKEFILE_DUP_KEY", f"Duplicate lean_lib key {key!r}")
            cur_lib[key] = val

    require(top_keys.get("name") == "PolymerLean", "LAKEFILE_BAD_NAME", f"Expected name='PolymerLean', got {top_keys.get('name')!r}")
    ver = top_keys.get("version")
    require(isinstance(ver, str) and re.match(r"^\d+\.\d+\.\d+$", ver) is not None, "LAKEFILE_BAD_VERSION", f"Invalid version: {ver!r}")
    require(top_keys.get("license") == "Apache-2.0", "LAKEFILE_BAD_LICENSE", f"Expected Apache-2.0 license, got {top_keys.get('license')!r}")
    require(top_keys.get("defaultTargets") == ["PolymerLean"], "LAKEFILE_BAD_TARGETS", f"Bad defaultTargets: {top_keys.get('defaultTargets')!r}")
    require(len(libs) == 1, "LAKEFILE_BAD_LIBS", f"Expected exactly 1 [[lean_lib]], got {len(libs)}")
    lib0 = libs[0]
    require("name" in lib0 and lib0["name"] == "PolymerLean", "LAKEFILE_BAD_LIB_NAME", f"Bad lib name: {lib0!r}")
    require("globs" in lib0 and lib0["globs"] == ["PolymerLean", "PolymerLean.*"], "LAKEFILE_BAD_GLOBS", f"Bad globs: {lib0!r}")

    return {
        "name": top_keys["name"],
        "version": ver,
        "license": top_keys["license"],
        "defaultTargets": top_keys["defaultTargets"],
        "lean_lib": lib0,
    }


def static_audit_lean_tree(lean_dir: Path) -> dict[str, Any]:
    """Single-read TOCTOU-free ingestion + static audit of lean/ tree."""
    staged_bytes: dict[str, bytes] = {}
    found_lean: list[str] = []
    for root, dirs, files in os.walk(str(lean_dir), followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "LEAN_SYMLINK_FORBIDDEN", f"Symlink dir under lean/: {dp}")
            require(d != ".lake", "LEAN_LAKE_LEFTOVER", f"Forbidden .lake directory under lean/: {dp}")
        for f in sorted(files):
            fp = root_p.joinpath(f)
            require(not fp.is_symlink(), "LEAN_SYMLINK_FORBIDDEN", f"Symlink file under lean/: {fp}")
            rel = fp.relative_to(lean_dir).as_posix()
            raw_b = read_regular_file_bytes(fp)
            staged_bytes[rel] = raw_b
            if f.endswith(".lean"):
                found_lean.append(rel)

    require(sorted(found_lean) == sorted(EXPECTED_LEAN_FILES), "LEAN_FILE_SET_MISMATCH",
            f"Unexpected Lean file set: {sorted(found_lean)} vs {sorted(EXPECTED_LEAN_FILES)}")
    for meta_rel in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
        require(meta_rel in staged_bytes, "LEAN_META_MISSING", f"Missing {meta_rel}")

    toolchain = decode_lf_utf8(staged_bytes["lean-toolchain"], "lean-toolchain").strip()
    require(toolchain == EXPECTED_TOOLCHAIN, "LEAN_BAD_TOOLCHAIN", f"Expected {EXPECTED_TOOLCHAIN!r}, got {toolchain!r}")

    lakefile_info = _parse_lakefile_toml_strict(decode_lf_utf8(staged_bytes["lakefile.toml"], "lakefile.toml"))

    manifest = parse_json_strict(decode_lf_utf8(staged_bytes["lake-manifest.json"], "lake-manifest.json"))
    require(isinstance(manifest, dict), "MANIFEST_NOT_DICT", "lake-manifest.json must be JSON object")
    require(isinstance(manifest.get("packages"), list) and len(manifest["packages"]) == 0,
            "MANIFEST_NONEMPTY_PACKAGES", f"Expected packages=[], got {manifest.get('packages')!r}")
    require(manifest.get("name") == "PolymerLean", "MANIFEST_BAD_NAME", f"Bad manifest name: {manifest.get('name')!r}")

    all_decls: list[str] = []
    all_theorems: list[str] = []
    per_module_counts: dict[str, dict[str, int]] = {}
    for rel in EXPECTED_LEAN_FILES:
        src = decode_lf_utf8(staged_bytes[rel], rel)
        info = _audit_lean_file_static(rel, src)
        if rel in LEAN_LIBRARY_MODULE_FILES:
            per_module_counts[rel] = {
                "decl_count": info["decl_count"],
                "theorem_count": info["theorem_count"],
            }
            all_decls.extend(info["decls"])
            all_theorems.extend(info["theorems"])

    require(len(all_decls) == len(set(all_decls)), "LEAN_DUPLICATE_DECL", "Duplicate declaration name found")

    thm_set = set(all_theorems)
    missing_core = [t for t in EXPECTED_CORE_THEOREMS if t not in thm_set]
    require(len(missing_core) == 0, "LEAN_MISSING_CORE_THEOREMS", f"Missing core theorems: {missing_core}")

    va_cleaned = lex_clean_lean_source(decode_lf_utf8(staged_bytes["VerifyAxioms.lean"], "VerifyAxioms.lean"), mask_literals=True)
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
        "staged_bytes": staged_bytes,
    }


# ==========================================================================
# Section 4: Live Isolated /tmp Lean 4.36.0 Build, Axioms, Env, & Type Pins
# ==========================================================================

_COMPILER_INTERNAL_TAIL_RE = re.compile(
    r"^(?:_f|_proof_\d+(?:_\d+)?|_sizeOf_\d+|_sizeOf_inst|_sparseCasesOn_\d+(?:\.else_eq)?|_sunfold|_unsafe_rec|match_\d+(?:_\d+)?|mk\._flat_ctor)$"
)
_PRIVATE_MATCH_TAIL_RE = re.compile(r"^match_\d+(?:_\d+)?\.(?:eq_\d+|splitter)$")
_STRUCT_AUX_TAILS = frozenset({"noConfusionType", "ctorIdx", "mk.inj", "mk.injEq", "mk.sizeOf_spec", "mk._flat_ctor"})

_FULL_ENV_AUDIT_LEAN_SRC = (
    "import Lean\n"
    "import PolymerLean\n"
    "open Lean\n"
    "#eval show CoreM Unit from do\n"
    "  let env ← getEnv\n"
    "  let mods := env.header.moduleNames\n"
    "  let mdata := env.header.moduleData\n"
    "  for i in [:mods.size] do\n"
    "    let mname := mods[i]!\n"
    '    if mname.toString == "PolymerLean" || mname.toString.startsWith "PolymerLean." then\n'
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


def _has_lean_diagnostic(output_text: str) -> bool:
    """Detect warnings/errors from either `lake build` or standalone `lean`."""
    return bool(re.search(r"(?:^|\n)\s*(?:warning:|error:|[^:\n]+:\d+:\d+:\s*(?:warning|error):)", output_text))


def _build_milestone_type_check_script(pins: tuple[tuple[str, str], ...]) -> str:
    lines = ["import PolymerLean"]
    for decl_name, expected_ty in pins:
        lines.append(f"example : {expected_ty} := @{decl_name}")
    return "\n".join(lines) + "\n"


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
        if len(parts) != 2 or not parts[0].startswith("_private.PolymerLean"):
            return False
        inner = parts[1]
        owner = _longest_strict_owner_in(inner, pub_set)
        if owner is None:
            return False
        tail = inner[len(owner) + 1:]
        return _PRIVATE_MATCH_TAIL_RE.match(tail) is not None
    owner = _longest_strict_owner_in(cname, pub_set)
    if owner is None:
        return False
    tail = cname[len(owner) + 1:]
    if is_ctor or is_proj or kind == "rec" or is_auxrec or is_noconf:
        return True
    if tail in _STRUCT_AUX_TAILS or tail == "eq_def":
        return True
    if (is_internal or is_matcher) and _COMPILER_INTERNAL_TAIL_RE.match(tail) is not None:
        return True
    return False


def _probe_compiler_versions(tmp_dir: Path, env: dict[str, str]) -> tuple[str, str]:
    """Probe `lean --version` and `lake --version` for toolchain provenance."""
    try:
        r_lean = subprocess.run(
            ["lean", "--version"],
            cwd=str(tmp_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
        r_lake = subprocess.run(
            ["lake", "--version"],
            cwd=str(tmp_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
        raise VerificationError("LIVE_LEAN_VERSION_PROBE_ERROR", f"Compiler version probe failed: {exc}") from exc
    require(r_lean.returncode == 0, "LIVE_LEAN_VERSION_PROBE_FAIL", f"lean --version RC={r_lean.returncode}")
    require(r_lake.returncode == 0, "LIVE_LAKE_VERSION_PROBE_FAIL", f"lake --version RC={r_lake.returncode}")
    lean_ver = r_lean.stdout.strip().splitlines()[0] if r_lean.stdout.strip() else ""
    lake_ver = r_lake.stdout.strip().splitlines()[0] if r_lake.stdout.strip() else ""
    require(EXPECTED_LEAN_VERSION_SUBSTR in lean_ver, "LIVE_LEAN_VERSION_MISMATCH", f"Unexpected lean version: {lean_ver!r}")
    require(EXPECTED_LEAN_VERSION_SUBSTR in lake_ver, "LIVE_LAKE_VERSION_MISMATCH", f"Unexpected lake version: {lake_ver!r}")
    return lean_ver, lake_ver


def run_live_lean_verification(
    staged_bytes: dict[str, bytes],
    public_decls: list[str],
    *,
    milestone_pins: tuple[tuple[str, str], ...] = MILESTONE_TYPE_PINS,
) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="polymer_lean_"))
    failed = True
    try:
        _copy_lean_payload_to_tmp(staged_bytes, tmp_dir)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        lean_ver, lake_ver = _probe_compiler_versions(tmp_dir, env)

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
        require(not _has_lean_diagnostic(res_build.stdout + "\n" + res_build.stderr),
                "LIVE_LEAN_BUILD_WARNING", f"Lean build emitted warning/diagnostic: {(res_build.stdout + res_build.stderr)[-300:]}")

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
        require(res_ax.stderr == "", "LIVE_LEAN_AXIOM_STDERR", f"Non-empty VerifyAxioms stderr: {res_ax.stderr[:300]!r}")

        parsed_decls: dict[str, list[str]] = {}
        re_zero = re.compile(r"^'([A-Za-z_][A-Za-z0-9_'.]*)' does not depend on any axioms$")
        re_some = re.compile(r"^'([A-Za-z_][A-Za-z0-9_'.]*)' depends on axioms: \[(.*)\]$")
        for raw_line in res_ax.stdout.splitlines():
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

        # Full compiled-environment audit via Lean.collectAxioms across EVERY constant in PolymerLean*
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
        require(res_env.returncode == 0, "LIVE_LEAN_FULL_ENV_FAIL",
                f"Full-env Lean audit RC={res_env.returncode}: {(res_env.stderr or res_env.stdout)[-400:]}")
        require(res_env.stderr == "", "LIVE_LEAN_FULL_ENV_STDERR", f"Non-empty full-env stderr: {res_env.stderr[:300]!r}")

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
                cname, kind, s_ctor == "true", s_proj == "true", s_auxrec == "true",
                s_noconf == "true", s_internal == "true", s_matcher == "true", pub_set,
            ):
                unaudited_consts.append(cname)

        require(len(env_consts) >= len(pub_set), "LIVE_LEAN_FULL_ENV_EMPTY", f"Too few env constants: {len(env_consts)}")
        missing_in_env = sorted(pub_set - env_consts)
        require(len(missing_in_env) == 0, "LIVE_LEAN_MISSING_ENV_DECL", f"Missing decls in env: {missing_in_env[:5]}")
        require(len(env_forbidden_kinds) == 0, "LIVE_LEAN_FULL_ENV_FORBIDDEN_KIND", f"Forbidden kinds: {env_forbidden_kinds[:5]}")
        require(len(env_forbidden_axioms) == 0, "LIVE_LEAN_FULL_ENV_FORBIDDEN_AXIOM", f"Forbidden env axioms: {env_forbidden_axioms[:5]}")
        require(len(unaudited_consts) == 0, "LIVE_LEAN_UNAUDITED_ENV_CONST", f"Unaudited compiled constants: {sorted(unaudited_consts)[:5]}")

        # Live kernel-pinned milestone signature verification
        pin_src = _build_milestone_type_check_script(milestone_pins)
        try:
            res_pin = subprocess.run(
                ["lake", "env", "lean", "--stdin"],
                input=pin_src,
                cwd=str(tmp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=180,
                check=False,
            )
        except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            raise VerificationError("LIVE_LEAN_MILESTONE_ERROR", f"Milestone type check failed to execute: {exc}") from exc
        require(res_pin.returncode == 0, "LIVE_LEAN_MILESTONE_TYPE_FAIL",
                f"Milestone signature check RC={res_pin.returncode}: {(res_pin.stderr or res_pin.stdout)[-400:]}")
        require(not _has_lean_diagnostic(res_pin.stdout + "\n" + res_pin.stderr),
                "LIVE_LEAN_MILESTONE_DIAG", f"Milestone check diagnostic: {(res_pin.stdout + res_pin.stderr)[:300]!r}")

        failed = False
        return {
            "lean_version_observed": lean_ver,
            "lake_version_observed": lake_ver,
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
            "milestone_signatures_pinned": len(milestone_pins),
        }
    finally:
        _remove_tmp_tree(tmp_dir, ignore_os_errors=failed)


# ==========================================================================
# Section 5: Independent Exact-Q (Fraction/Int, 0-Float) Mathematical Oracle
# ==========================================================================

def _q(num: int, den: int = 1) -> Fraction:
    require(_is_strict_int(num) and _is_strict_int(den) and den != 0, "ORACLE_BAD_Q", "Invalid exact Fraction")
    return Fraction(num, den)


def q_div(a: Fraction, b: Fraction) -> Fraction:
    require(b != 0, "ORACLE_ZERO_DIV", "Exact division by zero")
    return a * Fraction(b.denominator, b.numerator)


def q_abs(x: Fraction) -> Fraction:
    return x if x >= 0 else -x


def q_relu(x: Fraction) -> Fraction:
    return x if x >= 0 else _q(0)


def q_floor_int(x: Fraction) -> int:
    # Exact Euclidean floor: x.numerator // x.denominator (since x.denominator > 0)
    return x.numerator // x.denominator


def q_floor_quant(step: Fraction, x: Fraction) -> Fraction:
    return _q(q_floor_int(q_div(x, step))) * step


def q_dot(a: list[Fraction], b: list[Fraction]) -> Fraction:
    require(len(a) == len(b), "ORACLE_DIM_MISMATCH", "Dot product dim mismatch")
    return sum((x * y for x, y in zip(a, b)), _q(0))


def q_sq_norm(a: list[Fraction]) -> Fraction:
    return sum((x * x for x in a), _q(0))


def q_weighted_mean(w: list[Fraction], f: list[Fraction]) -> Fraction:
    return sum((wi * fi for wi, fi in zip(w, f)), _q(0))


def q_weighted_var(w: list[Fraction], f: list[Fraction]) -> Fraction:
    mu = q_weighted_mean(w, f)
    return sum((wi * (fi - mu) * (fi - mu) for wi, fi in zip(w, f)), _q(0))


def q_weighted_cov(w: list[Fraction], f: list[Fraction], g: list[Fraction]) -> Fraction:
    mf = q_weighted_mean(w, f)
    mg = q_weighted_mean(w, g)
    return sum((wi * (fi - mf) * (gi - mg) for wi, fi, gi in zip(w, f, g)), _q(0))


def es2_add(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (x[0] + y[0], x[1] + y[1])


def es2_mul(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (x[0] * y[0] + _q(2) * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def es2_sq(x: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return es2_mul(x, x)


def verify_nonergodic_simplex_oracle() -> dict[str, Any]:
    # 1. 2-width Bayesian convergence witness
    w0 = [_q(1, 2), _q(1, 2)]
    p_emit = [_q(1, 4), _q(3, 4)]
    z1 = sum((w * p for w, p in zip(w0, p_emit)), _q(0))
    require(z1 == _q(1, 2), "ORACLE_M1_Z1", f"Bad z1: {z1}")
    w1 = [q_div(w * p, z1) for w, p in zip(w0, p_emit)]
    require(w1 == [_q(1, 4), _q(3, 4)] and sum(w1, _q(0)) == _q(1), "ORACLE_M1_W1", f"Bad w1: {w1}")
    z2 = sum((w * p for w, p in zip(w1, p_emit)), _q(0))
    require(z2 == _q(5, 8), "ORACLE_M1_Z2", f"Bad z2: {z2}")
    w2 = [q_div(w * p, z2) for w, p in zip(w1, p_emit)]
    require(w2 == [_q(1, 10), _q(9, 10)] and sum(w2, _q(0)) == _q(1), "ORACLE_M1_W2", f"Bad w2: {w2}")
    require(w0[1] < w1[1] < w2[1], "ORACLE_M1_CONV", "Strict Bayesian concentration failed")

    # 2. Invariant face check (w_0 = 0 stays 0)
    w_face = [_q(0), _q(1)]
    zf = sum((w * p for w, p in zip(w_face, p_emit)), _q(0))
    wf_post = [q_div(w * p, zf) for w, p in zip(w_face, p_emit)]
    require(wf_post == [_q(0), _q(1)], "ORACLE_M1_FACE", "Face invariance failed")

    # 3. r = w - c linear reparametrization & Law of Total Variance (Var_total = Var_between + Var_within)
    # 2 widths W in {2, 3}, each with 2 counts c in {0, 1} (uniform within each width)
    widths = [_q(2), _q(2), _q(3), _q(3)]
    counts = [_q(0), _q(1), _q(0), _q(1)]
    rems = [wi - ci for wi, ci in zip(widths, counts)]
    p_flat = [_q(1, 4)] * 4
    require(
        q_weighted_mean(p_flat, rems) == q_weighted_mean(p_flat, widths) - q_weighted_mean(p_flat, counts),
        "ORACLE_M1_REPARAM_MEAN",
        "r = w - c mean identity failed",
    )
    var_r = q_weighted_var(p_flat, rems)
    var_w = q_weighted_var(p_flat, widths)
    var_c = q_weighted_var(p_flat, counts)
    cov_wc = q_weighted_cov(p_flat, widths, counts)
    require(var_r == var_w + var_c - _q(2) * cov_wc, "ORACLE_M1_REPARAM_VAR", "r = w - c var identity failed")

    # Group by width (2 groups of 2) on uniform r = w - c grid:
    w_grp = [_q(1, 2), _q(1, 2)]
    eta_grp = [[_q(1, 2), _q(1, 2)], [_q(1, 2), _q(1, 2)]]
    f_by_w = [[_q(2), _q(1)], [_q(3), _q(2)]]
    mu_w = [q_weighted_mean(eta_grp[k], f_by_w[k]) for k in range(2)]
    var_between_w = q_weighted_var(w_grp, mu_w)
    var_within_w = sum((w_grp[k] * q_weighted_var(eta_grp[k], f_by_w[k]) for k in range(2)), _q(0))
    require(var_r == var_between_w + var_within_w, "ORACLE_M1_LOTV_W", "Law of Total Variance failed (w grouping)")

    # Asymmetric non-product 2x2 regrouping witness (w in {2, 5}, c in {0, 1}, P = [[1/10, 2/10], [3/10, 4/10]])
    # so Var_between and Var_within shift by strictly nonzero exact rationals across groupings:
    p_asym = [[_q(1, 10), _q(2, 10)], [_q(3, 10), _q(4, 10)]]
    f_asym = [[_q(2), _q(1)], [_q(5), _q(4)]]
    p_asym_flat = [p_asym[0][0], p_asym[0][1], p_asym[1][0], p_asym[1][1]]
    f_asym_flat = [f_asym[0][0], f_asym[0][1], f_asym[1][0], f_asym[1][1]]
    require(sum(p_asym_flat, _q(0)) == _q(1), "ORACLE_M1_ASYM_SUM1", "Asymmetric joint weights != 1")
    var_total_asym = q_weighted_var(p_asym_flat, f_asym_flat)

    # Grouping A (by width row k): marginals [3/10, 7/10]
    w_row = [p_asym[k][0] + p_asym[k][1] for k in range(2)]
    eta_row = [[q_div(p_asym[k][j], w_row[k]) for j in range(2)] for k in range(2)]
    mu_row = [q_weighted_mean(eta_row[k], f_asym[k]) for k in range(2)]
    var_between_row = q_weighted_var(w_row, mu_row)
    var_within_row = sum((w_row[k] * q_weighted_var(eta_row[k], f_asym[k]) for k in range(2)), _q(0))
    require(var_total_asym == var_between_row + var_within_row, "ORACLE_M1_LOTV_ASYM_W", "Asymmetric LOTV failed (w grouping)")

    # Grouping B (by count col j): marginals [4/10, 6/10]
    f_asym_t = [[f_asym[0][j], f_asym[1][j]] for j in range(2)]
    w_col = [p_asym[0][j] + p_asym[1][j] for j in range(2)]
    eta_col = [[q_div(p_asym[0][j], w_col[j]), q_div(p_asym[1][j], w_col[j])] for j in range(2)]
    mu_col = [q_weighted_mean(eta_col[j], f_asym_t[j]) for j in range(2)]
    var_between_col = q_weighted_var(w_col, mu_col)
    var_within_col = sum((w_col[j] * q_weighted_var(eta_col[j], f_asym_t[j]) for j in range(2)), _q(0))
    require(var_total_asym == var_between_col + var_within_col, "ORACLE_M1_LOTV_C", "Asymmetric LOTV failed (c grouping)")

    regroup_between_shift = var_between_col - var_between_row
    regroup_within_shift = var_within_row - var_within_col
    require(
        regroup_between_shift != _q(0) and regroup_within_shift != _q(0),
        "ORACLE_M1_REGROUP_NONZERO",
        f"Expected nonzero regrouping shift, got ({regroup_between_shift}, {regroup_within_shift})",
    )
    require(
        regroup_between_shift == regroup_within_shift,
        "ORACLE_M1_REGROUP",
        f"Regrouping identity failed: {regroup_between_shift} != {regroup_within_shift}",
    )

    # 4. Parallel-branch cumulant kappa_2
    mean_p = q_weighted_mean(w0, p_emit)
    kappa2 = sum((w * p * p for w, p in zip(w0, p_emit)), _q(0)) - mean_p * mean_p
    require(kappa2 == _q(1, 16) and kappa2 > 0, "ORACLE_M1_KAPPA2", f"Bad kappa2: {kappa2}")

    return {
        "post1_w1": str(w1[1]),
        "post2_w1": str(w2[1]),
        "var_r_total": str(var_r),
        "var_between_width": str(var_between_w),
        "var_within_width": str(var_within_w),
        "asym_regroup_between_shift": str(regroup_between_shift),
        "asym_regroup_within_shift": str(regroup_within_shift),
        "kappa2": str(kappa2),
        "exact_pass": True,
    }


def verify_affine_bias_collapse_oracle() -> dict[str, Any]:
    # 1. Curved 3-point arc {(1,0), (0,1), (-1,0)} with weights (1/4, 1/2, 1/4)
    mu = [[_q(1), _q(0)], [_q(0), _q(1)], [_q(-1), _q(0)]]
    w = [_q(1, 4), _q(1, 2), _q(1, 4)]
    b_dec = [_q(0), _q(0)]
    enc_a = [[_q(1), _q(0)]]
    dec_w = [[_q(1), _q(0)]]
    theta = [_q(2)]

    codes = [[q_relu(q_dot(enc_a[0], [x[j] - b_dec[j] for j in range(2)]) - theta[0])] for x in mu]
    require(all(c == [_q(0)] for c in codes), "ORACLE_M2_DEAD", "Expected all dead codes")
    h_hat = [[codes[s][0] * dec_w[0][j] + b_dec[j] for j in range(2)] for s in range(3)]
    require(all(h == b_dec for h in h_hat), "ORACLE_M2_COLLAPSE", "Expected collapse to b_dec")

    # Dead-zone MSE & bias-variance decomposition
    mse_dead = sum((w[s] * q_sq_norm([h_hat[s][j] - mu[s][j] for j in range(2)]) for s in range(3)), _q(0))
    target_var = sum((q_weighted_var(w, [mu[s][j] for s in range(3)]) for j in range(2)), _q(0))
    mean_mu = [q_weighted_mean(w, [mu[s][j] for s in range(3)]) for j in range(2)]
    bias_sq = q_sq_norm([b_dec[j] - mean_mu[j] for j in range(2)])
    require(mse_dead == target_var + bias_sq and mse_dead == _q(1), "ORACLE_M2_MSE", f"Bad MSE: {mse_dead}")
    require(mse_dead >= target_var and target_var == _q(3, 4), "ORACLE_M2_FLOOR", f"Bad target var: {target_var}")

    # Test arbitrary b_dec shift still >= target_var
    b_opt = mean_mu
    mse_opt = sum((w[s] * q_sq_norm([b_opt[j] - mu[s][j] for j in range(2)]) for s in range(3)), _q(0))
    require(mse_opt == target_var and mse_opt > 0, "ORACLE_M2_OPT_FLOOR", "Optimal b_dec must still incur target_var")

    # 2. Bimodal chart splitting on antipodal pair (+v, -v)
    a_dir = [_q(2), _q(1)]
    v_vec = [_q(1), _q(1)]
    pos_act = q_relu(q_dot(a_dir, v_vec))
    neg_act = q_relu(q_dot(a_dir, [-x for x in v_vec]))
    require(pos_act == _q(3) and neg_act == _q(0), "ORACLE_M2_BIMODAL", "Bimodal split failed")

    # 3. Threshold-independent 2nd-order finite-difference jump
    h_step = _q(1, 2)
    s_slope = q_dot(a_dir, v_vec)
    jumps = []
    for th in (_q(-7), _q(0), _q(13, 5)):
        x0 = [q_div(th, _q(2)), _q(0)]  # <a_dir, x0> = 2*(th/2) + 0 = th
        require(q_dot(a_dir, x0) == th, "ORACLE_M2_HINGE", "Hinge condition failed")
        gp = q_relu(q_dot(a_dir, [x0[j] + h_step * v_vec[j] for j in range(2)]) - th)
        g0 = q_relu(q_dot(a_dir, x0) - th)
        gm = q_relu(q_dot(a_dir, [x0[j] - h_step * v_vec[j] for j in range(2)]) - th)
        d2 = gp - _q(2) * g0 + gm
        require(d2 == q_abs(s_slope) * h_step and d2 > 0, "ORACLE_M2_JUMP", f"Bad 2nd diff: {d2}")
        jumps.append(str(d2))
    require(len(set(jumps)) == 1, "ORACLE_M2_JUMP_INV", "Jump depended on threshold")

    return {
        "dead_zone_mse": str(mse_dead),
        "irreducible_target_variance": str(target_var),
        "optimal_bias_mse": str(mse_opt),
        "second_diff_jump": jumps[0],
        "exact_pass": True,
    }


def verify_prefix_attention_bypass_oracle() -> dict[str, Any]:
    # d = 2 concrete witness matching `prefix_bypass_2anchor_witness_q` with non-identical
    # u-orthogonal donor values `v_donor != v_tgt` (eliminating any X - X = 0 tautology):
    u = [_q(1), _q(0)]
    h_tgt = [_q(5), _q(0)]
    v_self_tgt = [_q(1), _q(0)]
    alpha_self = _q(1, 6)
    alpha = [_q(1, 3), _q(1, 2)]  # [older, last]
    require(alpha_self + sum(alpha, _q(0)) == _q(1), "ORACLE_M3_SUM1", "Attention weights != 1")

    v_clean = [[_q(5, 2), _q(2)], [_q(3), _q(-1)]]
    v_tgt = [[_q(1), _q(0)], [_q(1), _q(0)]]
    v_donor = [[_q(1), _q(7)], [_q(1), _q(-5)]]
    v_donor_misaligned = [[_q(2), _q(7)], [_q(1), _q(-5)]]

    require(v_donor != v_tgt, "ORACLE_M3_DONOR_DISTINCT", "Donor prefix must differ from target prefix")
    require(
        all(q_dot(u, [v_donor[s][j] - v_tgt[s][j] for j in range(2)]) == _q(0) for s in range(2)),
        "ORACLE_M3_DONOR_ALIGNED",
        "Donor prefix must be readout-aligned along probe u",
    )

    def readout(h_t: list[Fraction], a_pref: list[Fraction], v_p: list[list[Fraction]]) -> Fraction:
        return q_dot(u, h_t) + alpha_self * q_dot(u, v_self_tgt) + sum(
            (a_pref[s] * q_dot(u, v_p[s]) for s in range(2)), _q(0)
        )

    def patch_prefix(patch_set: list[bool], v_c: list[list[Fraction]], v_d: list[list[Fraction]]) -> list[list[Fraction]]:
        return [v_d[s] if patch_set[s] else v_c[s] for s in range(2)]

    # Single-token h_t perturbation leaves prefix bypass invariant
    delta = [_q(7, 3), _q(-4)]
    y0 = readout(h_tgt, alpha, v_clean)
    y_shift = readout([h_tgt[0] + delta[0], h_tgt[1] + delta[1]], alpha, v_clean)
    require(y_shift - y0 == q_dot(u, delta), "ORACLE_M3_HT_SHIFT", "Bypass invariance failed")

    # LT unmasked conflict (`patchSet = [False, False]`)
    v_lt = patch_prefix([False, False], v_clean, v_donor)
    y_lt = readout(h_tgt, alpha, v_lt)
    y_tgt = readout(h_tgt, alpha, v_tgt)
    conf_lt = y_lt - y_tgt
    require(conf_lt == _q(3, 2) and conf_lt > 0, "ORACLE_M3_LT_CONF", f"Bad LT conflict: {conf_lt}")

    # Partial masks: mask last -> retain older; mask older -> retain last
    alpha_mask_last = [alpha[0], _q(0)]
    alpha_mask_older = [_q(0), alpha[1]]
    conf_mask_last = readout(h_tgt, alpha_mask_last, v_clean) - readout(h_tgt, alpha_mask_last, v_tgt)
    conf_mask_older = readout(h_tgt, alpha_mask_older, v_clean) - readout(h_tgt, alpha_mask_older, v_tgt)
    require(conf_mask_last == _q(1, 2) and conf_mask_last > 0, "ORACLE_M3_MASK_LAST", f"Bad rd_last: {conf_mask_last}")
    require(conf_mask_older == _q(1) and conf_mask_older > 0, "ORACLE_M3_MASK_OLDER", f"Bad rd_older: {conf_mask_older}")
    require(conf_lt == conf_mask_last + conf_mask_older, "ORACLE_M3_PARTITION", "Additive conflict partition failed")

    # Partial-prefix value patching (patching only N_last or only N_older with aligned donor) still fails
    conf_patch_last = readout(h_tgt, alpha, patch_prefix([False, True], v_clean, v_donor)) - y_tgt
    conf_patch_older = readout(h_tgt, alpha, patch_prefix([True, False], v_clean, v_donor)) - y_tgt
    require(conf_patch_last == _q(1, 2) and conf_patch_last > 0, "ORACLE_M3_PATCH_LAST", f"Bad partial patch last: {conf_patch_last}")
    require(conf_patch_older == _q(1) and conf_patch_older > 0, "ORACLE_M3_PATCH_OLDER", f"Bad partial patch older: {conf_patch_older}")

    # Complete mask rd_all cancels arbitrary prefix conflict (`v_clean != v_tgt`)
    alpha_rd_all = [_q(0), _q(0)]
    conf_rd_all = readout(h_tgt, alpha_rd_all, v_clean) - readout(h_tgt, alpha_rd_all, v_tgt)
    # Full-Prefix FP (`patchSet = [True, True]`) with non-identical u-orthogonal aligned donor cancels conflict;
    # misaligned donor on active token leaves strictly positive conflict (necessity in `prefix_subset_patch_zero_iff`)
    v_fp_aligned = patch_prefix([True, True], v_clean, v_donor)
    require(v_fp_aligned != v_tgt, "ORACLE_M3_FP_DISTINCT", "FP patched prefix must remain distinct from target")
    conf_fp = readout(h_tgt, alpha, v_fp_aligned) - y_tgt
    conf_fp_misaligned = readout(h_tgt, alpha, patch_prefix([True, True], v_clean, v_donor_misaligned)) - y_tgt
    require(conf_rd_all == _q(0) and conf_fp == _q(0), "ORACLE_M3_ZERO_CONFLICT", "rd_all / aligned FP must yield 0 conflict")
    require(
        conf_fp_misaligned == _q(1, 3) and conf_fp_misaligned > 0,
        "ORACLE_M3_FP_MISALIGNED",
        f"Misaligned FP donor must fail zero-conflict: got {conf_fp_misaligned}",
    )
    require(conf_lt - conf_rd_all == conf_lt, "ORACLE_M3_2X2", "2x2 diagnostic failed")

    return {
        "lt_unmasked_conflict": str(conf_lt),
        "rd_last_partial_conflict": str(conf_mask_last),
        "rd_older_partial_conflict": str(conf_mask_older),
        "partial_patch_last_conflict": str(conf_patch_last),
        "partial_patch_older_conflict": str(conf_patch_older),
        "rd_all_conflict": str(conf_rd_all),
        "fp_aligned_orthogonal_donor_conflict": str(conf_fp),
        "fp_misaligned_donor_conflict": str(conf_fp_misaligned),
        "donor_distinct_from_target": True,
        "exact_pass": True,
    }


def verify_periodic_harmonic_warp_oracle() -> dict[str, Any]:
    # 1. Exact P=2, P=4 (Q), and P=8 (Q[sqrt(2)]) Parseval
    x2 = [_q(3), _q(-5)]
    p2_lhs = (x2[0] + x2[1]) * (x2[0] + x2[1]) + (x2[0] - x2[1]) * (x2[0] - x2[1])
    require(p2_lhs == _q(2) * q_sq_norm(x2), "ORACLE_M4_P2", "P=2 Parseval failed")

    cos4_t = [_q(1), _q(0), _q(-1), _q(0)]
    sin4_t = [_q(0), _q(1), _q(0), _q(-1)]
    x4 = [_q(2), _q(-1), _q(3), _q(5)]
    p4_lhs = _q(0)
    for k in range(4):
        ck = sum((cos4_t[(k * n) % 4] * x4[n] for n in range(4)), _q(0))
        sk = sum((sin4_t[(k * n) % 4] * x4[n] for n in range(4)), _q(0))
        p4_lhs += ck * ck + sk * sk
    require(p4_lhs == _q(4) * q_sq_norm(x4), "ORACLE_M4_P4", "P=4 Parseval failed")

    cos8_t: list[tuple[Fraction, Fraction]] = [
        (_q(1), _q(0)), (_q(0), _q(1, 2)), (_q(0), _q(0)), (_q(0), _q(-1, 2)),
        (_q(-1), _q(0)), (_q(0), _q(-1, 2)), (_q(0), _q(0)), (_q(0), _q(1, 2)),
    ]
    sin8_t: list[tuple[Fraction, Fraction]] = [
        (_q(0), _q(0)), (_q(0), _q(1, 2)), (_q(1), _q(0)), (_q(0), _q(1, 2)),
        (_q(0), _q(0)), (_q(0), _q(-1, 2)), (_q(-1), _q(0)), (_q(0), _q(-1, 2)),
    ]
    x8 = [_q(3), _q(1), _q(1), _q(0), _q(-3), _q(-1), _q(-1), _q(0)]
    p8_lhs = (_q(0), _q(0))
    for k in range(8):
        ck = (_q(0), _q(0))
        sk = (_q(0), _q(0))
        for n in range(8):
            ck = es2_add(ck, es2_mul(cos8_t[(k * n) % 8], (x8[n], _q(0))))
            sk = es2_add(sk, es2_mul(sin8_t[(k * n) % 8], (x8[n], _q(0))))
        p8_lhs = es2_add(p8_lhs, es2_add(es2_sq(ck), es2_sq(sk)))
    require(p8_lhs == (_q(8) * q_sq_norm(x8), _q(0)), "ORACLE_M4_P8", f"P=8 Parseval failed: {p8_lhs}")

    # 2. Block-H4 and Sylvester H_16 orthogonality & P=8 bin energy invariance
    h4 = [
        [_q(1, 2) if (((i // 2) * (j // 2) + (i % 2) * (j % 2)) % 2 == 0) else _q(-1, 2) for j in range(4)]
        for i in range(4)
    ]
    for a in range(4):
        for b in range(4):
            ip = sum((h4[i][a] * h4[i][b] for i in range(4)), _q(0))
            require(ip == (_q(1) if a == b else _q(0)), "ORACLE_M4_H4_ORTH", "H4 not orthogonal")

    h16 = [
        [h4[i // 4][j // 4] * h4[i % 4][j % 4] for j in range(16)]
        for i in range(16)
    ]
    for a in range(16):
        for b in range(16):
            ip = sum((h16[i][a] * h16[i][b] for i in range(16)), _q(0))
            require(ip == (_q(1) if a == b else _q(0)), "ORACLE_M4_H16_ORTH", "H16 not orthogonal")

    # Verify P=8 bin energies invariant under H_4 on 4-channel periodic trajectory
    mu8_4 = [[_q((n * 3 + j) % 5 - 2) for j in range(4)] for n in range(8)]
    mu8_4_rot = [[sum((h4[i][j] * mu8_4[n][j] for j in range(4)), _q(0)) for i in range(4)] for n in range(8)]
    for k in range(8):
        e_orig = (_q(0), _q(0))
        e_rot = (_q(0), _q(0))
        for j in range(4):
            c_o = (_q(0), _q(0))
            s_o = (_q(0), _q(0))
            c_r = (_q(0), _q(0))
            s_r = (_q(0), _q(0))
            for n in range(8):
                c_o = es2_add(c_o, es2_mul(cos8_t[(k * n) % 8], (mu8_4[n][j], _q(0))))
                s_o = es2_add(s_o, es2_mul(sin8_t[(k * n) % 8], (mu8_4[n][j], _q(0))))
                c_r = es2_add(c_r, es2_mul(cos8_t[(k * n) % 8], (mu8_4_rot[n][j], _q(0))))
                s_r = es2_add(s_r, es2_mul(sin8_t[(k * n) % 8], (mu8_4_rot[n][j], _q(0))))
            e_orig = es2_add(e_orig, es2_add(es2_sq(c_o), es2_sq(s_o)))
            e_rot = es2_add(e_rot, es2_add(es2_sq(c_r), es2_sq(s_r)))
        require(e_orig == e_rot, "ORACLE_M4_H4_INV", f"H4 warped P=8 bin {k}")

    # 3. Cauchy-Schwarz DFT perturbation bound
    vec_a = [_q(3), _q(4)]
    vec_e = [_q(1, 2), _q(-1, 3)]
    ma = _q(5)  # ||A||^2 = 25 <= 25
    me = _q(1)  # ||E||^2 = 13/36 <= 1
    diff_p = q_sq_norm([vec_a[i] + vec_e[i] for i in range(2)]) - q_sq_norm(vec_a)
    bound_p = _q(2) * ma * me + q_sq_norm(vec_e)
    require(-bound_p <= diff_p <= bound_p, "ORACLE_M4_CS_BOUND", "Cauchy-Schwarz perturbation bound failed")
    cross = diff_p - q_sq_norm(vec_e)
    require(cross * cross <= _q(4) * q_sq_norm(vec_a) * q_sq_norm(vec_e), "ORACLE_M4_CS_SQ", "Squared CS failed")

    # 4. Aligned dyadic grid exactness vs. non-aligned P=8 -> P=4/2 cross-harmonic leakage
    def k2_energy(sig: list[Fraction]) -> Fraction:
        c2 = sig[0] - sig[2] + sig[4] - sig[6]
        s2 = sig[1] - sig[3] + sig[5] - sig[7]
        return c2 * c2 + s2 * s2

    def k4_energy(sig: list[Fraction]) -> Fraction:
        c4 = sig[0] - sig[1] + sig[2] - sig[3] + sig[4] - sig[5] + sig[6] - sig[7]
        return c4 * c4

    x8_align = [q_floor_quant(_q(1), v) for v in x8]
    x8_warp = [q_floor_quant(_q(2), v) for v in x8]
    require(x8_align == x8 and k2_energy(x8) == _q(0) and k4_energy(x8) == _q(0), "ORACLE_M4_CLEAN", "Clean P=8 check failed")
    e2_warp = k2_energy(x8_warp)
    e4_warp = k4_energy(x8_warp)
    require(e2_warp == _q(4) and e4_warp == _q(4), "ORACLE_M4_LEAK", f"Expected (4,4), got ({e2_warp},{e4_warp})")

    # 5. Outlier group variance amplification (M=10, sigma=1, L=7 -> 100x vs protected 1x)
    step_out = q_div(_q(10), _q(7))
    step_prot = q_div(_q(1), _q(7))
    err_out = q_div(step_out, _q(2)) * q_div(step_out, _q(2))
    err_prot = q_div(step_prot, _q(2)) * q_div(step_prot, _q(2))
    amp_ratio = q_div(err_out, err_prot)
    require(amp_ratio == _q(100), "ORACLE_M4_OUTLIER", f"Expected 100x amplification, got {amp_ratio}")

    return {
        "p8_parseval_energy": str(p8_lhs[0]),
        "h4_h16_orthogonal_invariant": True,
        "nonaligned_p4_leakage": str(e2_warp),
        "nonaligned_p2_leakage": str(e4_warp),
        "outlier_amplification_ratio": str(amp_ratio),
        "exact_pass": True,
    }


# ==========================================================================
# Section 6: Domain-Valid R5 Scientific Boundary Controls (R5_S1..R5_S4)
# ==========================================================================

def run_r5_scientific_controls() -> dict[str, Any]:
    # R5_S1: Broken cross-block leak breaks simplex face invariance
    leaky_t = [[_q(3, 4), _q(1, 4)], [_q(1, 4), _q(3, 4)]]
    face_p = [_q(1), _q(0)]
    leaked_p1 = face_p[0] * leaky_t[0][1] + face_p[1] * leaky_t[1][1]
    r5_s1_ok = (face_p[1] == _q(0)) and (leaked_p1 == _q(1, 4)) and (leaked_p1 > 0)

    # R5_S2: Nonzero sparse firing avoids b_dec collapse
    w_pair = [_q(1, 2), _q(1, 2)]
    dec_vals = [_q(0), _q(1)]  # f_0 = 0 vs f_0 = 1 with w_0 = 1, b_dec = 0
    tang_diff = dec_vals[1] - dec_vals[0]
    dec_var = q_weighted_var(w_pair, dec_vals)
    r5_s2_ok = (tang_diff == _q(1)) and (tang_diff != _q(0)) and (dec_var == _q(1, 4)) and (dec_var > 0)

    # R5_S3: Single-anchor partial masks fail to eliminate redundant prefix bypass
    c_older = _q(1, 3) * (_q(5, 2) - _q(1))
    c_last = _q(1, 2) * (_q(3) - _q(1))
    r5_s3_ok = (c_older == _q(1, 2)) and (c_older > 0) and (c_last == _q(1)) and (c_last > 0)

    # R5_S4: Protected outlier group (M_prot = 10/10 = sigma = 1) eliminates variance amplification (ratio = 1 vs 100)
    err_unprot = q_div(_q(10), _q(14)) * q_div(_q(10), _q(14))
    err_base = q_div(_q(1), _q(14)) * q_div(_q(1), _q(14))
    m_prot_scaled = q_div(_q(10), _q(10))
    err_prot_scaled = q_div(m_prot_scaled, _q(14)) * q_div(m_prot_scaled, _q(14))
    unguarded_ratio = q_div(err_unprot, err_base)
    protected_ratio = q_div(err_prot_scaled, err_base)
    r5_s4_ok = (unguarded_ratio == _q(100)) and (protected_ratio == _q(1))

    require(r5_s1_ok and r5_s2_ok and r5_s3_ok and r5_s4_ok, "R5_SCIENTIFIC_FAIL", "One or more R5 scientific controls failed")
    return {
        "R5_S1_cross_block_leak_breaks_face": {"pass": r5_s1_ok, "leaked_mass": str(leaked_p1)},
        "R5_S2_nonzero_firing_avoids_collapse": {"pass": r5_s2_ok, "tangent_diff": str(tang_diff), "decoded_var": str(dec_var)},
        "R5_S3_partial_anchor_mask_fails_bypass_kill": {"pass": r5_s3_ok, "rd_last_residual": str(c_older), "rd_older_residual": str(c_last)},
        "R5_S4_outlier_protection_eliminates_amplification": {
            "pass": r5_s4_ok,
            "unguarded_ratio": str(unguarded_ratio),
            "protected_ratio": str(protected_ratio),
        },
    }


# ==========================================================================
# Section 7: Alias-Aware Python Self-AST Audit, Hygiene, & Anchor Verification
# ==========================================================================

def _attr_root_node(node: ast.Attribute) -> ast.AST:
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur


def _audit_python_source_ast(src: str, filename: str) -> tuple[int, int]:
    """
    Full ast.walk(tree) self-audit with:
      - Import & alias tracking (`import math as m`, `from math import sqrt`, `from sys import exit`)
      - Universal non-Name dynamic-root attribute restriction (blocks IfExp/Subscript/Call/etc.)
      - Recursive block duplicate definition check (`AST_DUP_DEF`)
      - Zero bare asserts, zero ast.Div / ast.Pow / `/=` / `**=`
      - Zero float literals outside explicit finite-float JSON helpers, zero float() outside finite-float parser
      - Zero complex/eval/exec/compile/__import__ and zero math usage inside PURE_Q_FUNCTION_NAMES
      - Banned modules & Path read/write/resolve methods
    """
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        raise VerificationError("AST_SYNTAX_ERROR", f"SyntaxError in {filename}: {exc}") from exc

    banned_modules = frozenset({
        "builtins", "importlib", "operator", "ctypes", "runpy", "socket", "shutil",
        "multiprocessing", "concurrent", "code", "pty", "webbrowser", "urllib", "http",
    })
    banned_calls = frozenset({
        "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "complex", "round", "divmod", "pow", "breakpoint",
    })
    banned_path_attrs = frozenset({
        "read_text", "write_text", "read_bytes", "write_bytes", "copy", "copy_into",
        "move", "move_into", "lchmod", "resolve",
    })

    # Track module aliases and imported symbol origins across the whole file
    alias_to_mod: dict[str, str] = {}
    from_symbol_to_mod: dict[str, tuple[str, str]] = {}

    def _check_block_dup_defs(stmts: list[ast.stmt]) -> None:
        seen: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                require(st.name not in seen, "AST_DUP_DEF", f"Duplicate definition {st.name!r} in {filename}")
                seen.add(st.name)
            if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                _check_block_dup_defs(st.body)
                _check_block_dup_defs(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _check_block_dup_defs(st.body)
            elif isinstance(st, ast.Try):
                _check_block_dup_defs(st.body)
                _check_block_dup_defs(st.orelse)
                _check_block_dup_defs(st.finalbody)
                for h in st.handlers:
                    _check_block_dup_defs(h.body)
            elif isinstance(st, ast.Match):
                for c in st.cases:
                    _check_block_dup_defs(c.body)

    _check_block_dup_defs(tree.body)

    # First pass: collect imports and enforce import allowlists & alias checks
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                require(root_mod not in banned_modules, "AST_BANNED_IMPORT", f"Banned import {alias.name!r} in {filename}")
                bound = alias.asname if alias.asname else root_mod
                alias_to_mod[bound] = root_mod
        elif isinstance(node, ast.ImportFrom):
            mod_root = (node.module or "").split(".")[0]
            require(mod_root not in banned_modules, "AST_BANNED_IMPORT", f"Banned from-import {node.module!r} in {filename}")
            for alias in node.names:
                require(alias.name != "*", "AST_STAR_IMPORT", f"Star import banned in {filename}")
                bound = alias.asname if alias.asname else alias.name
                if mod_root == "math":
                    require(alias.name in ALLOWED_MATH_ATTRS, "AST_BANNED_MATH_ATTR", f"Banned from math import {alias.name!r}")
                elif mod_root == "sys":
                    require(alias.name in ALLOWED_SYS_ATTRS, "AST_BANNED_SYS_ATTR", f"Banned from sys import {alias.name!r}")
                from_symbol_to_mod[bound] = (mod_root, alias.name)

    # Check pure-Q functions contain zero math references (direct or aliased) and zero float()/float literals
    math_aliases = {k for k, v in alias_to_mod.items() if v == "math"} | {"math"}
    math_from_syms = {k for k, (m, _) in from_symbol_to_mod.items() if m == "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in PURE_Q_FUNCTION_NAMES:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and (sub.id in math_aliases or sub.id in math_from_syms or sub.id == "float"):
                    raise VerificationError("AST_FLOAT_OR_MATH_IN_PURE_Q", f"Forbidden {sub.id!r} in pure-Q function {node.name}")
                if isinstance(sub, ast.Constant) and type(sub.value) is float:
                    raise VerificationError("AST_FLOAT_OR_MATH_IN_PURE_Q", f"Forbidden float literal {sub.value!r} in pure-Q function {node.name}")

    # Full AST walk across all nodes
    node_count = 0
    pure_q_func_count = 0
    sys_aliases = {k for k, v in alias_to_mod.items() if v == "sys"} | {"sys"}

    # Identify functions allowed to call `float(...)` vs. use finite-float guard literals (`0.0`/`1.0`)
    allowed_float_call_ranges: list[tuple[int, int]] = []
    allowed_float_lit_ranges: list[tuple[int, int]] = []
    allowed_float_lit_funcs = frozenset({"_check_finite_nonneg_zero_float", "parse_json_strict_allow_finite_float"})
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.lineno is not None and node.end_lineno is not None:
            if node.name == "parse_json_strict_allow_finite_float":
                allowed_float_call_ranges.append((node.lineno, node.end_lineno))
            if node.name in allowed_float_lit_funcs:
                allowed_float_lit_ranges.append((node.lineno, node.end_lineno))

    def _in_ranges(nd: ast.AST, ranges: list[tuple[int, int]]) -> bool:
        if not isinstance(nd, (ast.stmt, ast.expr)):
            return False
        ln = nd.lineno
        return any(lo <= ln <= hi for lo, hi in ranges)

    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, ast.FunctionDef) and node.name in PURE_Q_FUNCTION_NAMES:
            pure_q_func_count += 1
        if isinstance(node, ast.Assert):
            raise VerificationError("AST_BARE_ASSERT", f"Bare assert banned in {filename}")
        if isinstance(node, ast.Div):
            raise VerificationError("AST_FLOAT_DIV", f"True division `/` banned in {filename}")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.Pow)):
            raise VerificationError("AST_BANNED_AUGASSIGN", f"Banned AugAssign op in {filename}")
        if isinstance(node, ast.Pow):
            raise VerificationError("AST_BANNED_POW", f"Exponentiation operator `**` banned in {filename}")
        if isinstance(node, ast.Constant):
            if type(node.value) is float:
                if not _in_ranges(node, allowed_float_lit_ranges):
                    raise VerificationError("AST_FLOAT_LITERAL", f"Float literal {node.value!r} banned outside finite-float helpers in {filename}")
            elif type(node.value) not in (type(None), bool, int, str, bytes, type(...)):
                raise VerificationError("AST_COMPLEX_LITERAL", f"Complex/non-primitive literal banned in {filename}")
        if isinstance(node, ast.Name) and node.id in banned_calls:
            raise VerificationError("AST_BANNED_NAME", f"Banned builtin reference {node.id!r} in {filename}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float" and not _in_ranges(node, allowed_float_call_ranges):
                raise VerificationError("AST_BANNED_FLOAT_CALL", f"float() banned outside finite-float parser in {filename}")
            if isinstance(node.func, (ast.Subscript, ast.Call, ast.IfExp, ast.Lambda)):
                raise VerificationError("AST_DYNAMIC_CALL_TARGET", f"Dynamic call target banned in {filename}")
        if isinstance(node, ast.Attribute):
            require(node.attr not in BANNED_DUNDER_ATTRS, "AST_BANNED_ATTR", f"Banned attribute {node.attr!r} in {filename}")
            require(node.attr not in banned_path_attrs, "AST_BANNED_PATH_ATTR", f"Banned Path attr {node.attr!r} in {filename}")
            root = _attr_root_node(node)
            if isinstance(root, ast.Name):
                if root.id in math_aliases:
                    require(node.attr in ALLOWED_MATH_ATTRS, "AST_BANNED_MATH_ATTR", f"Banned math.{node.attr} in {filename}")
                if root.id in sys_aliases:
                    require(node.attr in ALLOWED_SYS_ATTRS, "AST_BANNED_SYS_ATTR", f"Banned sys.{node.attr} in {filename}")
                require(root.id not in banned_modules, "AST_BANNED_MODULE_ATTR", f"Banned module attr {root.id}.{node.attr}")
            else:
                # Restrict attributes on ALL non-Name dynamic roots (Subscript, Call, IfExp, BinOp, etc.)
                require(
                    node.attr in ALLOWED_DYNAMIC_ROOT_ATTRS,
                    "AST_DYNAMIC_ROOT_ATTR",
                    f"Disallowed attribute {node.attr!r} on dynamic root {type(root).__name__} in {filename}",
                )

    return node_count, pure_q_func_count


def audit_workspace_and_self_hygiene(arm_dir: Path, script_path: Path) -> dict[str, Any]:
    script_src = read_lf_utf8(script_path)
    ast_nodes, pure_q_funcs = _audit_python_source_ast(script_src, script_path.name)

    source_files_scanned = 0
    generated_outputs = frozenset({"STAGE1_VERDICT.json", "STAGE1_REPORT.md"})
    banned_exts = (".pyc", ".pyo", ".npy", ".npz", ".pkl", ".pt", ".pth", ".bin", ".safetensors", ".so", ".o", ".olean")
    for root, dirs, files in os.walk(str(arm_dir), followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink dir: {dp}")
            require(d not in (".lake", "__pycache__"), "HYGIENE_FORBIDDEN_DIR", f"Forbidden dir: {dp}")
        for f in sorted(files):
            fp = root_p.joinpath(f)
            require(not fp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink file: {fp}")
            fl = f.lower()
            require(not any(fl.endswith(ext) for ext in banned_exts), "HYGIENE_BANNED_EXT", f"Forbidden artifact: {fp}")
            raw = read_regular_file_bytes(fp)
            require(not raw.startswith(b"\x7fELF"), "HYGIENE_ELF", f"ELF binary rejected: {fp}")
            require(b"\r" not in raw, "HYGIENE_CRLF", f"CRLF rejected: {fp}")
            txt = decode_lf_utf8(raw, str(fp))
            for needle in LEAK_NEEDLES:
                require(needle not in txt, "HYGIENE_LEAK", f"Leak needle {needle!r} in {fp}")
            rel_posix = fp.relative_to(arm_dir).as_posix()
            if rel_posix not in generated_outputs:
                source_files_scanned += 1

    return {
        "source_files_scanned": source_files_scanned,
        "ast_nodes_audited": ast_nodes,
        "pure_q_functions_audited": pure_q_funcs,
        "crlf_count": 0,
        "symlink_count": 0,
        "elf_count": 0,
        "pycache_or_lake_count": 0,
    }


def _parse_expedition_addendum_meta(addendum_txt: str) -> tuple[str, str, str]:
    """Extract (track, experiment, arm) identifiers dynamically from the on-disk protocol addendum."""
    m = re.search(r"Track / Experiment / Arm ID:\*\*\s*`([^`]+)`\s*/\s*`([^`]+)`\s*/\s*`([^`]+)`", addendum_txt)
    require(m is not None, "PROTOCOL_ADDENDUM_META_MISSING", "Missing Track/Experiment/Arm header in protocol addendum")
    return m.group(1), m.group(2), m.group(3)


def verify_prereg_anchors(arm_dir: Path, *, anchor_policy: str = "auto") -> dict[str, Any]:
    require(anchor_policy in ("auto", "standalone", "require_expedition"), "BAD_ANCHOR_POLICY", f"Invalid policy: {anchor_policy!r}")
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
        require(has_prereg and has_prior, "PROTOCOL_ANCHOR_MISSING", f"Required parent anchors missing under {track_dir}")
    else:
        if not has_prereg and not has_prior:
            return {
                "mode": "standalone",
                "parent_anchors_verified": False,
                "parent_protocol_sha256": None,
                "parent_literature_sha256": None,
                "protocol_addendum_sha256": None,
            }
        require(has_prereg and has_prior, "PROTOCOL_ANCHOR_PARTIAL", f"Partial parent anchors under {track_dir}: protocol={has_prereg}, literature={has_prior}")

    prereg_sha = sha256_file(prereg_path)
    prior_sha = sha256_file(prior_path)
    require(prereg_sha == EXPECTED_PROTOCOL_SHA256, "PROTOCOL_ANCHOR_MISMATCH", f"Parent protocol SHA mismatch: {prereg_sha}")
    require(prior_sha == EXPECTED_LITERATURE_SHA256, "LITERATURE_ANCHOR_MISMATCH", f"Parent literature SHA mismatch: {prior_sha}")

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
    script_path = arm_dir.joinpath("verify_polymer_lean.py")

    anchors = verify_prereg_anchors(arm_dir, anchor_policy=anchor_policy)
    anchor_mode = anchors["mode"]
    static_info = static_audit_lean_tree(lean_dir)
    public_decls = list(static_info["public_decls"])
    staged_bytes = dict(static_info["staged_bytes"])
    static_summary = {k: v for k, v in static_info.items() if k not in ("public_decls", "staged_bytes")}

    if run_live_lean:
        live_info: dict[str, Any] | None = run_live_lean_verification(staged_bytes, public_decls)
        axiom_mode = "live_lean_isolated_tmp"
    else:
        live_info = None
        axiom_mode = "static_only_unverified_live"

    m1_oracle = verify_nonergodic_simplex_oracle()
    m2_oracle = verify_affine_bias_collapse_oracle()
    m3_oracle = verify_prefix_attention_bypass_oracle()
    m4_oracle = verify_periodic_harmonic_warp_oracle()
    r5_sci = run_r5_scientific_controls()
    hygiene = audit_workspace_and_self_hygiene(arm_dir, script_path)

    # Verify standalone packaging files (`arm_dir/*`, `lean/**`, and `verify_polymer_lean.py`)
    _ = read_lf_utf8(arm_dir.joinpath("LICENSE"))
    _ = read_lf_utf8(arm_dir.joinpath("README.md"))
    _ = read_lf_utf8(script_path)
    if anchor_mode == "standalone":
        for p in sorted(arm_dir.iterdir()):
            if p.is_file() and p.name not in ("STAGE1_VERDICT.json", "STAGE1_REPORT.md"):
                require(
                    not p.name.startswith("PRER" + "EG_"),
                    "STANDALONE_INTERNAL_FILE",
                    f"Internal addendum file present in standalone export: {p.name}",
                )
                p_txt = read_lf_utf8(p)
                for needle in STANDALONE_INTERNAL_NEEDLES:
                    require(needle not in p_txt, "STANDALONE_INTERNAL_ID", f"Internal ID {needle!r} in {p.name}")
        for needle in STANDALONE_INTERNAL_NEEDLES:
            for rel, raw_b in staged_bytes.items():
                require(needle not in decode_lf_utf8(raw_b, rel), "STANDALONE_INTERNAL_ID", f"Internal ID {needle!r} in lean/{rel}")

    if anchor_mode == "expedition":
        addendum_txt = read_lf_utf8(arm_dir.joinpath("PROTOCOL_ADDENDUM.md"))
        exp_track, exp_experiment, exp_arm = _parse_expedition_addendum_meta(addendum_txt)
    else:
        exp_track, exp_experiment, exp_arm = None, None, "PolymerLean"

    lean_shas = {rel: sha256_bytes(staged_bytes[rel]) for rel in EXPECTED_LEAN_FILES}
    meta_shas = {
        "lean-toolchain": sha256_bytes(staged_bytes["lean-toolchain"]),
        "lakefile.toml": sha256_bytes(staged_bytes["lakefile.toml"]),
        "lake-manifest.json": sha256_bytes(staged_bytes["lake-manifest.json"]),
        "LICENSE": sha256_file(arm_dir.joinpath("LICENSE")),
        "README.md": sha256_file(arm_dir.joinpath("README.md")),
        "verify_polymer_lean.py": sha256_file(script_path),
    }

    kg_p1_status = (
        "PASS"
        if (
            run_live_lean
            and live_info is not None
            and live_info["audited_decls"] == static_summary["total_explicit_decls"]
            and live_info["full_env_unaudited_decls"] == 0
            and live_info["full_env_forbidden_axioms"] == 0
            and live_info["milestone_signatures_pinned"] == len(MILESTONE_TYPE_PINS)
        )
        else "UNVERIFIED_STATIC_ONLY"
    )
    kg_p6_status = "PASS" if (len(r5_sci) == 4 and _count_r5_scientific_passed(r5_sci) == len(r5_sci)) else "FAIL"

    kill_gates = {
        "G1_live_pure_init_lean_axioms": {
            "status": kg_p1_status,
            "scope": "in_script" if run_live_lean else "requires_live_lean_flag",
            "requirement": f"Isolated /tmp Lean 4.36.0 version probe + lake build (0 warnings, packages=[]) + 1-to-1 VerifyAxioms.lean <= [propext, Quot.sound] + full-env Lean.collectAxioms (0 unaudited, 0 forbidden) + {len(MILESTONE_TYPE_PINS)} kernel-pinned milestone signatures",
        },
        "G2_nonergodic_belief_simplex": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Exact rational simplex transitions, block-diagonal zero cross-leakage & face invariance, Bayesian factorization, r = w - c reparametrization, Law of Total Variance & nonzero asymmetric regrouping redistribution, parallel-branch kappa_2 >= 0",
        },
        "G3_affine_bias_collapse": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Dead-support collapse to b_dec, tangent & between-variance collapse, dead-zone MSE identity & irreducible target variance floor, ReLU dead-zone & bimodal chart splitting vs. unbiased projection, threshold-independent 2nd-order jump",
        },
        "G4_prefix_attention_bypass": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Single-token residual bypass invariance, LT conflict residual exact identity & strict lower bound, redundant multi-anchor partial mask & partial-prefix patch obstruction, selective prefix-subset patching decomposition & zero-conflict iff, rd_all arbitrary-prefix cancellation vs. readout-aligned orthogonal-donor FP cancellation, 2x2 diagnostic",
        },
        "G5_periodic_harmonic_quant_warp": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Exact P=2/4 (F) and P=8 (F[sqrt(2)]) Parseval, Block-H4 & Sylvester H_16 exact orthogonal invariance, two-sided Cauchy-Schwarz DFT distortion bounds, aligned dyadic exactness vs. non-aligned P=8 -> P=4/2 leakage, (M/sigma)^2 outlier amplification",
        },
        "G6_r5_controls_and_hygiene": {
            "status": kg_p6_status,
            "scope": "in_script_plus_external_cli_gates_required",
            "requirement": (
                "4/4 R5 scientific controls + O_NOFOLLOW/strict JSON/alias-aware AST hygiene; external 3x -I parity and audit-check --lean-audit --strict-ancestors required"
                if anchor_mode == "expedition"
                else "4/4 R5 scientific controls + O_NOFOLLOW/strict JSON/alias-aware AST hygiene; external 3x -I parity required"
            ),
        },
    }

    overall_pass = all(g["status"] == "PASS" for g in kill_gates.values())
    external_cli_gates = (
        [
            "3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --check --test",
            "audit-check --scripts verify_polymer_lean.py --lean-audit --allow-project-import PolymerLean --strict-ancestors --safety-scan --include-host-hygiene",
        ]
        if anchor_mode == "expedition"
        else [
            "3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --standalone --check --test",
        ]
    )

    payload: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "track": exp_track,
        "experiment": exp_experiment,
        "arm": exp_arm,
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
            "nonergodic_belief_simplex": m1_oracle,
            "affine_bias_collapse": m2_oracle,
            "prefix_attention_bypass": m3_oracle,
            "periodic_harmonic_quantization_warp": m4_oracle,
        },
        "r5_scientific_controls": r5_sci,
        "hygiene": hygiene,
        "file_sha256": {
            "lean_sources": lean_shas,
            "package_and_verifier": meta_shas,
        },
    }
    canon_bytes = canonical_json_bytes(payload)
    if anchor_mode == "standalone":
        canon_str = canon_bytes.decode("utf-8")
        for needle in STANDALONE_INTERNAL_NEEDLES:
            require(needle not in canon_str, "STANDALONE_VERDICT_INTERNAL_ID", f"Internal ID {needle!r} leaked into standalone verdict")
    payload["payload_sha256"] = sha256_bytes(canon_bytes)
    return payload


def render_stage1_report(verdict: dict[str, Any]) -> str:
    mode = verdict["axiom_verification_mode"]
    anchor_mode = verdict["anchor_mode"]
    anchors = verdict["anchors"]
    static = verdict["lean_static_audit"]
    live = verdict["lean_live_audit"]
    o1 = verdict["exact_q_oracles"]["nonergodic_belief_simplex"]
    o2 = verdict["exact_q_oracles"]["affine_bias_collapse"]
    o3 = verdict["exact_q_oracles"]["prefix_attention_bypass"]
    o4 = verdict["exact_q_oracles"]["periodic_harmonic_quantization_warp"]
    r5 = verdict["r5_scientific_controls"]
    shas = verdict["file_sha256"]

    if mode == "live_lean_isolated_tmp" and live is not None:
        lean_status_line = (
            f"- Live isolated `/tmp` Lean compiler probe (`{live['lean_version_observed']}`; "
            f"`{live['lake_version_observed']}`), `lake build` (`RC={live['lake_build_rc']}`, `0` warnings), "
            f"and `VerifyAxioms.lean` (`RC={live['verify_axioms_rc']}`): "
            f"**`{live['audited_decls']}/{static['total_explicit_decls']}`** explicit public declarations audited "
            f"(`{live['zero_axiom_decls']}` zero-axiom, `{live['propext_only_decls']}` `propext`-only, "
            f"`{live['quot_sound_only_decls']}` `Quot.sound`-only, `{live['propext_and_quot_sound_decls']}` `[propext, Quot.sound]`; "
            f"`{live['classical_choice_count']}` `Classical.choice`, `{live['sorry_ax_count']}` `sorryAx`, "
            f"`{live['reduce_bool_or_compiler_count']}` `ofReduceBool`/`trustCompiler`); "
            f"full compiled-environment `Lean.collectAxioms` audit: `{live['full_env_constants_audited']}` constants, "
            f"`{live['full_env_unaudited_decls']}` unaudited, `{live['full_env_forbidden_axioms']}` forbidden; "
            f"live kernel-pinned milestone signatures: `{live['milestone_signatures_pinned']}/{len(MILESTONE_TYPE_PINS)}`; `packages=[]`."
        )
    else:
        lean_status_line = (
            f"- **Static-only mode (`{mode}`):** live isolated `/tmp` `lake build`, `VerifyAxioms.lean`, "
            f"full-env `Lean.collectAxioms`, and milestone signature checks were **NOT** executed in this run "
            f"(`G1_live_pure_init_lean_axioms = UNVERIFIED_STATIC_ONLY`, `overall_pass = false`). "
            f"Static scan found `{static['total_explicit_decls']}` explicit declarations (`{static['total_theorems']}` theorems)."
        )

    if anchor_mode == "expedition":
        title_line = f"# `{verdict['track']} / {verdict['experiment']}` `{verdict['arm']}` Stage-1 Report — Pure-`Init` Lean 4.36.0 `PolymerLean` Theorem Pack"
        context_lines = [
            f"- **Track / Experiment / Arm:** `{verdict['track']}` / `{verdict['experiment']}` / `{verdict['arm']}`",
            f"- **Novelty Tag:** `{verdict['novelty_tag']}`",
        ]
        anchor_lines = [
            f"- **Anchor Verification Mode:** `{anchor_mode}` (`parent_anchors_verified=true`)",
            f"- **Protocol Anchor (`PARENT_PROTOCOL.md`):** `sha256:{anchors['parent_protocol_sha256']}`",
            f"- **Literature Anchor (`PARENT_LITERATURE.md`):** `sha256:{anchors['parent_literature_sha256']}`",
            f"- **Package Addendum (`PROTOCOL_ADDENDUM.md`):** `sha256:{anchors['protocol_addendum_sha256']}`",
        ]
    else:
        title_line = "# `PolymerLean` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 Polymer Theorem Pack"
        context_lines = [
            f"- **Package:** `{verdict['arm']}`",
        ]
        anchor_lines = [
            f"- **Anchor Verification Mode:** `{anchor_mode}` (`parent_anchors_verified=false`; standalone package verification without external parent anchors)",
        ]

    lines = [
        title_line,
        "",
        *context_lines,
        f"- **Execution Mode:** `{verdict['execution_mode']}`",
        f"- **Axiom Verification Mode:** `{mode}`",
        *anchor_lines,
        f"- **Overall Stage-1 Pass (`in_script` gates):** `{verdict['overall_pass']}`",
        f"- **Canonical Verdict Payload SHA-256:** `sha256:{verdict['payload_sha256']}`",
        "",
        "## 1. Pure-`Init` Lean 4.36.0 Formalization & Axiom Audit",
        "",
        lean_status_line,
        "",
        "| Module | Explicit Public Decls | Theorems | SHA-256 |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for mod in LEAN_LIBRARY_MODULE_FILES:
        cnt = static["per_module_counts"][mod]
        lines.append(f"| `{mod}` | `{cnt['decl_count']}` | `{cnt['theorem_count']}` | `{shas['lean_sources'][mod]}` |")

    lines.extend([
        "",
        "## 2. Independent Exact-`Q` (`Fraction` / `int`, 0-Float) Oracle Cross-Checks",
        "",
        f"- **Module 1 (`NonergodicBeliefSimplex`):** 2-width Bayesian posterior concentration `(1/2 -> {o1['post1_w1']} -> {o1['post2_w1']})`, `Var_total(r) = {o1['var_r_total']} = Var_between({o1['var_between_width']}) + Var_within({o1['var_within_width']})`, asymmetric regrouping shift `Delta_between = {o1['asym_regroup_between_shift']} = Delta_within` (nonzero), parallel-branch `kappa_2 = {o1['kappa2']} > 0` (`exact_pass={o1['exact_pass']}`).",
        f"- **Module 2 (`AffineBiasCollapse`):** curved-arc dead-zone MSE `{o2['dead_zone_mse']}` >= irreducible target variance `{o2['irreducible_target_variance']}` (optimal `b_dec` MSE `{o2['optimal_bias_mse']}`), threshold-independent 2nd-order jump `Delta^2 ReLU = {o2['second_diff_jump']} > 0` (`exact_pass={o2['exact_pass']}`).",
        f"- **Module 3 (`PrefixAttentionBypass`):** unmasked `LT` conflict `{o3['lt_unmasked_conflict']}` = `rd_last ({o3['rd_last_partial_conflict']}) + rd_older ({o3['rd_older_partial_conflict']})`; partial-prefix patching leaves `{o3['partial_patch_last_conflict']}` / `{o3['partial_patch_older_conflict']}` > 0; `rd_all = {o3['rd_all_conflict']}` cancels arbitrary prefix conflict (`v_clean != v_tgt`), while `FP` patching cancels conflict (`{o3['fp_aligned_orthogonal_donor_conflict']}`) under readout-aligned orthogonal donor transport (`v_donor != v_tgt`; misaligned donor leaves `{o3['fp_misaligned_donor_conflict']}` > 0) (`exact_pass={o3['exact_pass']}`).",
        f"- **Module 4 (`PeriodicHarmonicQuantizationWarp`):** `P=8` `Q[sqrt(2)]` Parseval energy `{o4['p8_parseval_energy']}`, `Block-H4` & `Sylvester H_16` exact orthogonal invariance `{o4['h4_h16_orthogonal_invariant']}`, non-aligned `step=2` cross-harmonic leakage `(P=4: {o4['nonaligned_p4_leakage']}, P=2: {o4['nonaligned_p2_leakage']})`, outlier squared-error amplification `{o4['outlier_amplification_ratio']}x` (`exact_pass={o4['exact_pass']}`).",
        "",
        "## 3. Kill Gates & R5 Scientific Boundary Controls",
        "",
        "| Kill Gate | Status | Verification Scope |",
        "| :--- | :---: | :--- |",
    ])
    for gk, gv in verdict["kill_gates"].items():
        lines.append(f"| `{gk}` | **`{gv['status']}`** | `{gv['scope']}` |")

    lines.extend([
        "",
        f"- **`R5_S1` (Cross-block leak breaks face invariance):** `pass={r5['R5_S1_cross_block_leak_breaks_face']['pass']}`, `leaked_mass={r5['R5_S1_cross_block_leak_breaks_face']['leaked_mass']}`.",
        f"- **`R5_S2` (Nonzero firing avoids `b_dec` collapse):** `pass={r5['R5_S2_nonzero_firing_avoids_collapse']['pass']}`, `tangent_diff={r5['R5_S2_nonzero_firing_avoids_collapse']['tangent_diff']}`, `decoded_var={r5['R5_S2_nonzero_firing_avoids_collapse']['decoded_var']}`.",
        f"- **`R5_S3` (Single-anchor partial masks fail bypass kill):** `pass={r5['R5_S3_partial_anchor_mask_fails_bypass_kill']['pass']}`, `rd_last={r5['R5_S3_partial_anchor_mask_fails_bypass_kill']['rd_last_residual']}`, `rd_older={r5['R5_S3_partial_anchor_mask_fails_bypass_kill']['rd_older_residual']}`.",
        f"- **`R5_S4` (Outlier protection eliminates amplification):** `pass={r5['R5_S4_outlier_protection_eliminates_amplification']['pass']}`, `unguarded={r5['R5_S4_outlier_protection_eliminates_amplification']['unguarded_ratio']}x`, `protected={r5['R5_S4_outlier_protection_eliminates_amplification']['protected_ratio']}x`.",
        "",
        "## 4. Required External CLI Verification Gates",
        "",
    ])
    for gate in verdict["gate_verification_scope"]["external_cli_gates_required"]:
        lines.append(f"- {gate}")
    lines.append("")
    report_txt = "\n".join(lines)
    if anchor_mode == "standalone":
        for needle in STANDALONE_INTERNAL_NEEDLES:
            require(needle not in report_txt, "STANDALONE_REPORT_INTERNAL_ID", f"Internal ID {needle!r} leaked into standalone report")
    return report_txt


def verify_verdict_and_report_parity(arm_dir: Path, rederived: dict[str, Any]) -> None:
    verdict_path = arm_dir.joinpath("STAGE1_VERDICT.json")
    report_path = arm_dir.joinpath("STAGE1_REPORT.md")
    on_disk_raw = read_lf_utf8(verdict_path)
    on_disk = parse_json_strict(on_disk_raw)
    require(isinstance(on_disk, dict), "VERDICT_NOT_OBJECT", "STAGE1_VERDICT.json must be a JSON object")
    require(type(on_disk.get("overall_pass")) is bool, "VERDICT_BAD_BOOL_TYPE", "overall_pass must be strict bool")
    r5_disk = on_disk.get("r5_scientific_controls")
    require(isinstance(r5_disk, dict), "VERDICT_BAD_R5", "r5_scientific_controls must be dict")
    for k, v in r5_disk.items():
        require(isinstance(v, dict) and type(v.get("pass")) is bool, "VERDICT_BAD_BOOL_TYPE", f"R5 {k}.pass must be strict bool")

    disk_payload_sha = on_disk.get("payload_sha256")
    require(isinstance(disk_payload_sha, str) and len(disk_payload_sha) == 64, "VERDICT_BAD_SHA", "Invalid payload_sha256")
    disk_without_sha = {k: v for k, v in on_disk.items() if k != "payload_sha256"}
    recomputed_disk_sha = sha256_bytes(canonical_json_bytes(disk_without_sha))
    require(disk_payload_sha == recomputed_disk_sha, "VERDICT_PAYLOAD_SHA_MISMATCH",
            f"Disk payload SHA {disk_payload_sha} != recomputed {recomputed_disk_sha}")
    require(strict_json_eq(rederived, on_disk), "VERDICT_PARITY_MISMATCH", "Rederived verdict != on-disk STAGE1_VERDICT.json")
    require(canonical_json_bytes(rederived) == canonical_json_bytes(on_disk), "VERDICT_CANONICAL_MISMATCH", "Canonical JSON mismatch")

    expected_report = render_stage1_report(rederived)
    disk_report = read_lf_utf8(report_path)
    require(disk_report == expected_report, "REPORT_PARITY_MISMATCH", "STAGE1_REPORT.md does not match rendered report")


# ==========================================================================
# Section 9: 28-Control R5 Adversarial Negative & Tamper Suite (--test)
# ==========================================================================

def _expect_error(expected_code: str, fn: Any) -> str:
    try:
        fn()
    except VerificationError as exc:
        require(exc.code == expected_code, "TEST_WRONG_ERROR_CODE", f"Expected {expected_code}, got {exc.code}: {exc.message}")
        return exc.code
    raise VerificationError("TEST_DID_NOT_FAIL", f"Expected VerificationError({expected_code}) but succeeded")


def run_r5_negative_tamper_suite(arm_dir: Path) -> dict[str, Any]:
    lean_dir = arm_dir.joinpath("lean")
    base_static = static_audit_lean_tree(lean_dir)
    base_staged = base_static["staged_bytes"]
    results: dict[str, str] = {}

    def with_tmp_lean_copy(mutate_fn: Any, check_fn: Any) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="polymer_r5_neg_"))
        failed = True
        try:
            _copy_lean_payload_to_tmp(base_staged, tmp)
            mutate_fn(tmp)
            check_fn(tmp)
            failed = False
        finally:
            _remove_tmp_tree(tmp, ignore_os_errors=failed)

    # T1: Injected `sorry` static ban
    results["T1_TAMPER_SORRY_STATIC"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "theorem x : 1 = 1 := by sorry\n"),
    )

    # T2: Injected `Classical.choice` / `Decidable.em`
    _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "theorem x : 1 = 1 := Classical.choice\n"))
    results["T2_CLASSICAL_AND_EM_BAN"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "theorem x : 1 = 1 := Decidable.em\n"),
    )

    # T3: Interpolated string hole `s!"{sorry}"` & custom `m!"{axiom}"` via interp_stack
    _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s : String := s!"ok {sorry} end"\n'))
    results["T3_INTERP_STACK_HOLE"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s : String := m!"{if true then sorry else 0}"\n'),
    )

    # T4: Nested block comments & string/raw/interp/guillemet precedence over `/-` / `--`
    _audit_lean_file_static("PolymerLean/FieldQ.lean", "/- outer /- inner -/ sorry -/\ndef ok : Nat := 1\n")
    _audit_lean_file_static("PolymerLean/FieldQ.lean", '/- comment with "unterminated quote -/\ndef ok2 : Nat := 1\n')
    _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s1 : String := "hello /- not a comment"\n')
    _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s2 : String := r#"raw /- not a comment"#\n')
    _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def ok3 : Nat := «ident /- ok»\n')
    _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def ok3 : Nat := «ident /- ok»\ntheorem bad : 1 = 1 := by sorry\n'),
    )
    _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s : String := "a /- b"\ntheorem bad : 1 = 1 := by sorry\n'),
    )
    _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s : String := r#"a /- b"#\ntheorem bad : 1 = 1 := by sorry\n'),
    )
    _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", 'def s : String := s!"/- {sorry}"\n'),
    )
    _expect_error(
        "LEAN_UNTERMINATED_COMMENT",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "/- unterminated comment\n"),
    )
    results["T4_NESTED_BLOCK_COMMENT"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "/- /- inner -/ -/ theorem bad : 1 = 1 := by sorry\n"),
    )

    # T5: Command prefixes, modifiers, `;`-chained decl, auxiliary `where`, non-leading decl
    for bad_snippet, exp_code in (
        ("open Nat in theorem bad : 1 = 1 := rfl\n", "LEAN_FORBIDDEN_TOKEN"),
        ("variable (x : Nat)\n", "LEAN_FORBIDDEN_TOKEN"),
        ("include x\n", "LEAN_FORBIDDEN_TOKEN"),
        ("mutual def a : Nat := 0 end\n", "LEAN_FORBIDDEN_TOKEN"),
        ("partial def f (x : Nat) : Nat := f x\n", "LEAN_FORBIDDEN_TOKEN"),
        ("private def h : Nat := 0\n", "LEAN_FORBIDDEN_TOKEN"),
        ("instance : Inhabited Nat := ⟨0⟩\n", "LEAN_FORBIDDEN_TOKEN"),
        ("theorem t : 1 = 1 := by simp\n", "LEAN_FORBIDDEN_TOKEN"),
        ("theorem t : 1 = 1 := by dsimp\n", "LEAN_FORBIDDEN_TOKEN"),
        ("def a : Nat := 1; theorem b : 1 = 1 := rfl\n", "LEAN_SEMICOLON_DECL"),
        ("def a : Nat := b where b := 1\n", "LEAN_FORBIDDEN_WHERE"),
        ("foo def bar : Nat := 1\n", "LEAN_NON_LEADING_DECL"),
    ):
        _expect_error(exp_code, lambda s=bad_snippet: _audit_lean_file_static("PolymerLean/FieldQ.lean", s))
    results["T5_FORBIDDEN_LEAN_MODIFIERS_AND_WHERE"] = "OK_12_PROBES"

    # T6: `#check` active code banned, `-- #check` comment allowed
    _audit_lean_file_static("PolymerLean/FieldQ.lean", "-- #check Nat\ndef ok : Nat := 1\n")
    results["T6_HASH_CHECK_CODE_VS_COMMENT"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "#check Nat\n"),
    )

    # T7: Mid-file, modified, multi-token, non-Init imports rejected
    _expect_error("LEAN_MIDFILE_IMPORT", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "def x : Nat := 0\nimport PolymerLean.FieldQ\n"))
    _expect_error("LEAN_BAD_IMPORT", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "import PolymerLean.FieldQ PolymerLean.FieldQ\n"))
    _expect_error("LEAN_FORBIDDEN_MODULE", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "module\n"))
    results["T7_IMPORT_AND_MODULE_GUARDS"] = _expect_error(
        "LEAN_NON_INIT_IMPORT",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "import Mathlib.Data.Rat.Basic\n"),
    )

    # T8: lakefile.toml strict key/value validation
    _expect_error("LAKEFILE_BAD_LICENSE", lambda: _parse_lakefile_toml_strict('name = "PolymerLean"\nversion = "0.1.0"\ndefaultTargets = ["PolymerLean"]\n[[lean_lib]]\nname = "PolymerLean"\nglobs = ["PolymerLean", "PolymerLean.*"]\n'))
    _expect_error("LAKEFILE_BAD_VERSION", lambda: _parse_lakefile_toml_strict('name = "PolymerLean"\nversion = "bad"\nlicense = "Apache-2.0"\ndefaultTargets = ["PolymerLean"]\n[[lean_lib]]\nname = "PolymerLean"\nglobs = ["PolymerLean", "PolymerLean.*"]\n'))
    _expect_error("LAKEFILE_BAD_GLOBS", lambda: _parse_lakefile_toml_strict('name = "PolymerLean"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndefaultTargets = ["PolymerLean"]\n[[lean_lib]]\nname = "PolymerLean"\nglobs = ["PolymerLean"]\n'))
    _expect_error("LAKEFILE_FORBIDDEN_KEY", lambda: _parse_lakefile_toml_strict('name = "PolymerLean"\nversion = "0.1.0"\nlicense = "Apache-2.0"\nmoreLeanArgs = []\ndefaultTargets = ["PolymerLean"]\n[[lean_lib]]\nname = "PolymerLean"\nglobs = ["PolymerLean", "PolymerLean.*"]\n'))
    results["T8_LAKEFILE_STRICT_VALIDATION"] = _expect_error(
        "LAKEFILE_DUP_KEY",
        lambda: _parse_lakefile_toml_strict('name = "PolymerLean"\nname = "PolymerLean"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndefaultTargets = ["PolymerLean"]\n[[lean_lib]]\nname = "PolymerLean"\nglobs = ["PolymerLean", "PolymerLean.*"]\n'),
    )

    # T9: Non-empty packages in lake-manifest.json
    def t9_mut(tmp: Path) -> None:
        atomic_write_lf_utf8(tmp.joinpath("lake-manifest.json"), '{"version":"1.3.0","packages":[{"name":"mathlib"}],"name":"PolymerLean"}\n')
    with_tmp_lean_copy(t9_mut, lambda tmp: _expect_error("MANIFEST_NONEMPTY_PACKAGES", lambda: static_audit_lean_tree(tmp)))
    results["T9_MANIFEST_NONEMPTY_PACKAGES"] = "MANIFEST_NONEMPTY_PACKAGES"

    # T10: Missing & duplicate VerifyAxioms declaration
    def t10_mut(tmp: Path) -> None:
        lines = read_lf_utf8(tmp.joinpath("VerifyAxioms.lean")).splitlines()
        atomic_write_lf_utf8(tmp.joinpath("VerifyAxioms.lean"), "\n".join(lines[:-1]) + "\n")
    with_tmp_lean_copy(t10_mut, lambda tmp: _expect_error("VERIFY_AXIOMS_DECL_MISMATCH", lambda: static_audit_lean_tree(tmp)))
    results["T10_VERIFY_AXIOMS_MISMATCH"] = "VERIFY_AXIOMS_DECL_MISMATCH"

    # T11: FAIL_TYPE_SIG_LOCAL_BINDING (`let`/`have`/`suffices` in theorem signature)
    _expect_error("FAIL_TYPE_SIG_LOCAL_BINDING", lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "theorem bad : let x := 1; x = 1 := rfl\n"))
    results["T11_TYPE_SIG_LOCAL_BINDING"] = _expect_error(
        "FAIL_TYPE_SIG_LOCAL_BINDING",
        lambda: _audit_lean_file_static("PolymerLean/FieldQ.lean", "theorem bad : have h := 1; h = 1 := rfl\n"),
    )

    # T12: Vacuous `True`, `False -> P`, `Fin 0`, and syntactic contradictions (`0 = 1`, `x != x`, `Not True`, `F.lt x x`, `F.le F.one F.zero`, `true = false`, `x < x`)
    for vac_thm in (
        "theorem v1 : True := trivial\n",
        "theorem v2 (h : False) : 1 = 2 := False.elim h\n",
        "theorem v3 (i : Fin 0) : 1 = 2 := Fin.elim0 i\n",
        "theorem v4 (h : 0 = 1) : 2 = 3 := by omega\n",
        "theorem v5 (x : Nat) (h : x ≠ x) : 1 = 2 := False.elim (h rfl)\n",
        "theorem v6 (h : Not True) : 1 = 2 := False.elim (h trivial)\n",
        "theorem v7 (F : OrderedCharZeroField) (h : F.lt F.zero F.zero) : 1 = 2 := False.elim (F.lt_irrefl F.zero h)\n",
        "theorem v8 (F : OrderedCharZeroField) (h : F.le F.one F.zero) : 1 = 2 := False.elim (F.not_lt_of_le F.one F.zero h F.zero_lt_one)\n",
        "theorem v9 (F : OrderedCharZeroField) (h : F.zero = F.one) : 1 = 2 := by rw [h] at F.zero_lt_one; exact False.elim (F.lt_irrefl F.one F.zero_lt_one)\n",
        "theorem v10 (h : true = false) : 1 = 2 := by cases h\n",
        "theorem v11 (x : Nat) (h : x < x) : 1 = 2 := by omega\n",
    ):
        _expect_error("LEAN_VACUOUS_TRUE_THEOREM", lambda s=vac_thm: _audit_lean_file_static("PolymerLean/FieldQ.lean", s))
    results["T12_VACUOUS_AND_CONTRADICTORY_BINDERS"] = "OK_11_PROBES"

    # T13: Live Lean full-env unaudited constant & forbidden axiom catch
    tampered_unacc = dict(base_staged)
    orig_pab = decode_lf_utf8(tampered_unacc["PolymerLean/PrefixAttentionBypass.lean"], "pab")
    tampered_unacc["PolymerLean/PrefixAttentionBypass.lean"] = (
        orig_pab.replace("end PolymerLean", "theorem sneakyUnauditedDecl : 1 = 1 := rfl\n\nend PolymerLean")
    ).encode("utf-8")
    # Pass original public_decls (without sneakyUnauditedDecl) and updated VerifyAxioms to trigger LIVE_LEAN_UNAUDITED_ENV_CONST
    tampered_unacc_va = decode_lf_utf8(tampered_unacc["VerifyAxioms.lean"], "va") + "#print axioms PolymerLean.sneakyUnauditedDecl\n"
    tampered_unacc["VerifyAxioms.lean"] = tampered_unacc_va.encode("utf-8")
    _expect_error(
        "LIVE_LEAN_DECL_MISMATCH",
        lambda: run_live_lean_verification(tampered_unacc, list(base_static["public_decls"])),
    )
    # Also test full-env unaudited check directly by removing VerifyAxioms entry & calling _is_accounted_env_const
    require(
        not _is_accounted_env_const("PolymerLean.sneakyUnauditedDecl", "thm", False, False, False, False, False, False, set(base_static["public_decls"])),
        "T13_ACCOUNT_FAIL",
        "Unauditable decl was falsely accounted",
    )
    # Live Lean forbidden `sorryAx` test
    tampered_sorry = dict(base_staged)
    tampered_pab_src = orig_pab.replace("F.sub_eq_zero_of_eq _ _ hrd_eq", "sorry", 1)
    require(tampered_pab_src != orig_pab, "T13_NOOP_TAMPER", "T13 sorry injection did not modify PrefixAttentionBypass.lean")
    tampered_sorry["PolymerLean/PrefixAttentionBypass.lean"] = tampered_pab_src.encode("utf-8")
    _expect_error(
        "LIVE_LEAN_BUILD_WARNING",
        lambda: run_live_lean_verification(tampered_sorry, list(base_static["public_decls"])),
    )
    results["T13_LIVE_LEAN_UNAUDITED_AND_SORRY"] = "OK_LIVE_PROBES"

    # T14: Live Lean milestone signature tamper caught
    bad_pins = (("PolymerLean.dft8_parseval", "∀ (n : Nat), n = n"),)
    results["T14_LIVE_MILESTONE_TYPE_TAMPER"] = _expect_error(
        "LIVE_LEAN_MILESTONE_TYPE_FAIL",
        lambda: run_live_lean_verification(base_staged, list(base_static["public_decls"]), milestone_pins=bad_pins),
    )

    # T15: Strict JSON dup key, NaN, overflow 1e999, underflow 1e-999, -0.0, huge int
    _expect_error("JSON_DUP_KEY", lambda: parse_json_strict('{"a": 1, "a": 2}'))
    _expect_error("JSON_NONFINITE_CONSTANT", lambda: parse_json_strict('{"a": NaN}'))
    _expect_error("JSON_FLOAT_FORBIDDEN", lambda: parse_json_strict('{"a": 1.5}'))
    _expect_error("JSON_FLOAT_OVERFLOW", lambda: parse_json_strict_allow_finite_float('{"a": 1e999}'))
    _expect_error("JSON_FLOAT_UNDERFLOW", lambda: parse_json_strict_allow_finite_float('{"a": 1e-999}'))
    _expect_error("JSON_NEG_ZERO", lambda: parse_json_strict_allow_finite_float('{"a": -0.0}'))
    results["T15_STRICT_JSON_GUARDS"] = _expect_error(
        "JSON_INT_TOO_LARGE",
        lambda: parse_json_strict('{"a": ' + ("9" * (MAX_INT_DIGITS + 5)) + "}"),
    )

    # T16: Strict JSON bool != int (`strict_json_eq(True, 1) is False`) & `overall_pass = 1`
    require(strict_json_eq(True, 1) is False and strict_json_eq(False, 0) is False, "T16_BOOL_EQ", "strict_json_eq equated bool and int")
    tmp_v = Path(tempfile.mkdtemp(prefix="polymer_t16_"))
    t16_failed = True
    try:
        bad_verdict = {"overall_pass": 1, "r5_scientific_controls": {}}
        atomic_write_lf_utf8(tmp_v.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_verdict))
        atomic_write_lf_utf8(tmp_v.joinpath("STAGE1_REPORT.md"), "dummy\n")
        results["T16_STRICT_BOOL_VS_INT"] = _expect_error(
            "VERDICT_BAD_BOOL_TYPE",
            lambda: verify_verdict_and_report_parity(tmp_v, bad_verdict),
        )
        t16_failed = False
    finally:
        _remove_tmp_tree(tmp_v, ignore_os_errors=t16_failed)

    # T17: _count_r5_scientific_passed strict `is True`
    mixed_r5 = {"a": {"pass": True}, "b": {"pass": 1}, "c": {"pass": "true"}, "d": {"pass": False}}
    require(_count_r5_scientific_passed(mixed_r5) == 1, "T17_COUNT_BOOL", "Non-bool truthy value counted as pass")
    results["T17_STRICT_R5_BOOL_COUNT"] = "OK_COUNT_1"

    # T18: Python AST self-audit bans eval/exec/Div/Pow/AugAssign/float-literal/float-call/complex/sys.modules/_getframe/bare assert
    for bad_py, exp_code in (
        ("def f():\n    return eval('1')\n", "AST_BANNED_NAME"),
        ("def f():\n    return 1 / 2\n", "AST_FLOAT_DIV"),
        ("def f(x):\n    return x ** 2\n", "AST_BANNED_POW"),
        ("def f(x):\n    x /= 2\n    return x\n", "AST_BANNED_AUGASSIGN"),
        ("def f(x):\n    x **= 2\n    return x\n", "AST_BANNED_AUGASSIGN"),
        ("def f():\n    return 1.5\n", "AST_FLOAT_LITERAL"),
        ("def f():\n    return float(1)\n", "AST_BANNED_FLOAT_CALL"),
        ("def f():\n    return 1j\n", "AST_COMPLEX_LITERAL"),
        ("import sys\ndef f():\n    return sys.modules\n", "AST_BANNED_ATTR"),
        ("import sys\ndef f():\n    return sys._getframe()\n", "AST_BANNED_ATTR"),
        ("def f(x):\n    assert x\n", "AST_BARE_ASSERT"),
        ("def f():\n    return 1\ndef f():\n    return 2\n", "AST_DUP_DEF"),
    ):
        _expect_error(exp_code, lambda s=bad_py: _audit_python_source_ast(s, "probe.py"))
    results["T18_AST_CORE_BANS"] = "OK_12_PROBES"

    # T19: Alias & universal dynamic-root AST checks
    for bad_py, exp_code in (
        ("import math as m\ndef f():\n    return m.sqrt(2)\n", "AST_BANNED_MATH_ATTR"),
        ("from math import sqrt\ndef f():\n    return sqrt(2)\n", "AST_BANNED_MATH_ATTR"),
        ("from sys import exit\ndef f():\n    return exit(0)\n", "AST_BANNED_SYS_ATTR"),
        ("import math\ndef f():\n    return (math if True else math).sqrt(2)\n", "AST_DYNAMIC_ROOT_ATTR"),
        ("import math\ndef _q(n, d=1):\n    return math.isfinite(1)\n", "AST_FLOAT_OR_MATH_IN_PURE_Q"),
        ("from pathlib import Path\ndef f(p):\n    return p.resolve()\n", "AST_BANNED_PATH_ATTR"),
    ):
        _expect_error(exp_code, lambda s=bad_py: _audit_python_source_ast(s, "probe.py"))
    results["T19_AST_ALIAS_AND_DYNAMIC_ROOT"] = "OK_6_PROBES"

    # T20: O_NOFOLLOW symlink rejection (leaf & ancestor)
    tmp_sym = Path(tempfile.mkdtemp(prefix="polymer_t20_"))
    t20_failed = True
    try:
        real_f = tmp_sym.joinpath("real.txt")
        atomic_write_lf_utf8(real_f, "ok\n")
        sym_f = tmp_sym.joinpath("link.txt")
        os.symlink(str(real_f), str(sym_f))
        _expect_error("IO_SYMLINK_REJECTED", lambda: read_regular_file_bytes(sym_f))
        sub_d = tmp_sym.joinpath("real_dir")
        sub_d.mkdir()
        atomic_write_lf_utf8(sub_d.joinpath("x.txt"), "ok\n")
        sym_d = tmp_sym.joinpath("link_dir")
        os.symlink(str(sub_d), str(sym_d))
        results["T20_NOFOLLOW_SYMLINK_GUARDS"] = _expect_error(
            "IO_SYMLINK_ANCESTOR",
            lambda: read_regular_file_bytes(sym_d.joinpath("x.txt")),
        )
        t20_failed = False
    finally:
        _remove_tmp_tree(tmp_sym, ignore_os_errors=t20_failed)

    # T21: FD leak invariance on error inside `_open_parent_dirfd_nofollow`
    fd_dir = Path("/proc/self/fd")
    before_fds = len(os.listdir(fd_dir))
    _expect_error("IO_OPEN_DIR_ERROR", lambda: _open_parent_dirfd_nofollow(Path("/tmp/definitely_nonexistent_dir_xyz_999/file.txt")))
    after_fds = len(os.listdir(fd_dir))
    require(before_fds == after_fds, "T21_FD_LEAK", f"FD leak detected: {before_fds} -> {after_fds}")
    results["T21_DIRFD_NO_LEAK"] = "OK_FD_INVARIANT"

    # T22: `_remove_tmp_tree` refuses symlink root leaving target intact
    tmp_del = Path(tempfile.mkdtemp(prefix="polymer_t22_"))
    t22_failed = True
    try:
        real_dir = tmp_del.joinpath("keep")
        real_dir.mkdir()
        atomic_write_lf_utf8(real_dir.joinpath("safe.txt"), "keep\n")
        sym_root = tmp_del.joinpath("sym_root")
        os.symlink(str(real_dir), str(sym_root))
        results["T22_REMOVE_TMP_SYMLINK_GUARD"] = _expect_error(
            "TMP_DELETE_SYMLINK",
            lambda: _remove_tmp_tree(sym_root),
        )
        require(real_dir.joinpath("safe.txt").exists(), "T22_TARGET_DELETED", "Target was deleted through symlink")
        t22_failed = False
    finally:
        _remove_tmp_tree(tmp_del, ignore_os_errors=t22_failed)

    # T23: CRLF rejection
    results["T23_CRLF_REJECTION"] = _expect_error(
        "READ_CRLF_REJECTED",
        lambda: decode_lf_utf8(b"line1\r\nline2\n", "crlf_probe"),
    )

    # T24: Standalone vs expedition anchor modes, verifier standalone-needle cleanliness, & partial parent fail-closed
    self_src = read_lf_utf8(arm_dir.joinpath("verify_polymer_lean.py"))
    for needle in STANDALONE_INTERNAL_NEEDLES:
        require(needle not in self_src, "T24_VERIFIER_INTERNAL_NEEDLE", f"Inert internal needle {needle!r} found in verify_polymer_lean.py")
    tmp_anc = Path(tempfile.mkdtemp(prefix="polymer_t24_"))
    t24_failed = True
    try:
        sub_arm = tmp_anc.joinpath("pkg")
        sub_arm.mkdir()
        st_auto = verify_prereg_anchors(sub_arm, anchor_policy="auto")
        require(st_auto["mode"] == "standalone" and st_auto["parent_anchors_verified"] is False, "T24_AUTO", "Expected standalone")
        _expect_error("PROTOCOL_ANCHOR_MISSING", lambda: verify_prereg_anchors(sub_arm, anchor_policy="require_expedition"))
        atomic_write_lf_utf8(tmp_anc.joinpath("PARENT_PROTOCOL.md"), "partial\n")
        results["T24_ANCHOR_MODES_AND_PARTIAL"] = _expect_error(
            "PROTOCOL_ANCHOR_PARTIAL",
            lambda: verify_prereg_anchors(sub_arm, anchor_policy="auto"),
        )
        t24_failed = False
    finally:
        _remove_tmp_tree(tmp_anc, ignore_os_errors=t24_failed)

    # T25: Static-only mode marks G1 UNVERIFIED_STATIC_ONLY & overall_pass = False
    static_v = build_stage1_verdict(arm_dir, run_live_lean=False, anchor_policy="standalone")
    require(
        static_v["kill_gates"]["G1_live_pure_init_lean_axioms"]["status"] == "UNVERIFIED_STATIC_ONLY"
        and static_v["overall_pass"] is False,
        "T25_STATIC_FAIL_OPEN",
        "Static-only mode failed open",
    )
    results["T25_STATIC_MODE_FAIL_CLOSED"] = "UNVERIFIED_STATIC_ONLY"

    # T26 & T27: Tampered STAGE1_VERDICT.json payload SHA and tampered STAGE1_REPORT.md caught
    tmp_par = Path(tempfile.mkdtemp(prefix="polymer_t26_"))
    t26_failed = True
    try:
        good_v = dict(static_v)
        bad_v = dict(static_v)
        bad_v["payload_sha256"] = "0" * 64
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_v))
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_REPORT.md"), render_stage1_report(good_v))
        results["T26_TAMPERED_VERDICT_SHA"] = _expect_error(
            "VERDICT_PAYLOAD_SHA_MISMATCH",
            lambda: verify_verdict_and_report_parity(tmp_par, good_v),
        )
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_VERDICT.json"), formatted_json_text(good_v))
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_REPORT.md"), render_stage1_report(good_v) + "tampered\n")
        results["T27_TAMPERED_REPORT_PARITY"] = _expect_error(
            "REPORT_PARITY_MISMATCH",
            lambda: verify_verdict_and_report_parity(tmp_par, good_v),
        )
        t26_failed = False
    finally:
        _remove_tmp_tree(tmp_par, ignore_os_errors=t26_failed)

    # T28: Scientific negative-control oracle invariants
    r5_sci = run_r5_scientific_controls()
    require(_count_r5_scientific_passed(r5_sci) == 4, "T28_SCI_R5_FAIL", "Scientific R5 controls failed")
    results["T28_SCIENTIFIC_CONTROLS_4OF4"] = "PASS_4OF4"

    return {
        "negative_tamper_controls_passed": len(results),
        "controls": results,
    }


# ==========================================================================
# Section 10: Fail-Closed CLI Entrypoint
# ==========================================================================

def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    valid_flags = {
        "--generate",
        "--check",
        "--test",
        "--standalone",
        "--expedition",
        "--require-expedition-anchors",
        "--static-lean",
    }
    for a in args:
        if a not in valid_flags:
            sys.stderr.write(f"Unknown argument: {a}\n")
            return 2

    do_generate = "--generate" in args
    do_check = "--check" in args
    do_test = "--test" in args
    if not (do_generate or do_check or do_test):
        do_check = True

    if "--standalone" in args and ("--expedition" in args or "--require-expedition-anchors" in args):
        sys.stderr.write("Conflicting flags: --standalone cannot be combined with --expedition/--require-expedition-anchors\n")
        return 2

    if "--standalone" in args:
        anchor_policy = "standalone"
    elif "--expedition" in args or "--require-expedition-anchors" in args:
        anchor_policy = "require_expedition"
    else:
        anchor_policy = "auto"

    run_live_lean = "--static-lean" not in args

    try:
        arm_dir = _validated_arm_root(__file__)
        out_summary: dict[str, Any] = {}
        exit_ok = True

        if do_generate:
            verdict = build_stage1_verdict(arm_dir, run_live_lean=run_live_lean, anchor_policy=anchor_policy)
            report = render_stage1_report(verdict)
            atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_VERDICT.json"), formatted_json_text(verdict))
            atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_REPORT.md"), report)
            out_summary["generate"] = {
                "anchor_mode": verdict["anchor_mode"],
                "axiom_verification_mode": verdict["axiom_verification_mode"],
                "decls": verdict["lean_static_audit"]["total_explicit_decls"],
                "theorems": verdict["lean_static_audit"]["total_theorems"],
                "live_audited_decls": verdict["lean_live_audit"]["audited_decls"] if verdict["lean_live_audit"] else 0,
                "full_env_constants": verdict["lean_live_audit"]["full_env_constants_audited"] if verdict["lean_live_audit"] else 0,
                "milestone_pins": verdict["lean_live_audit"]["milestone_signatures_pinned"] if verdict["lean_live_audit"] else 0,
                "r5_scientific_passed": _count_r5_scientific_passed(verdict["r5_scientific_controls"]),
                "overall_pass": verdict["overall_pass"],
                "payload_sha256": verdict["payload_sha256"],
            }
            if verdict["overall_pass"] is not True:
                exit_ok = False

        if do_check:
            verdict = build_stage1_verdict(arm_dir, run_live_lean=run_live_lean, anchor_policy=anchor_policy)
            verify_verdict_and_report_parity(arm_dir, verdict)
            out_summary["check"] = {
                "anchor_mode": verdict["anchor_mode"],
                "axiom_verification_mode": verdict["axiom_verification_mode"],
                "decls": verdict["lean_static_audit"]["total_explicit_decls"],
                "theorems": verdict["lean_static_audit"]["total_theorems"],
                "live_audited_decls": verdict["lean_live_audit"]["audited_decls"] if verdict["lean_live_audit"] else 0,
                "full_env_constants": verdict["lean_live_audit"]["full_env_constants_audited"] if verdict["lean_live_audit"] else 0,
                "milestone_pins": verdict["lean_live_audit"]["milestone_signatures_pinned"] if verdict["lean_live_audit"] else 0,
                "r5_scientific_passed": _count_r5_scientific_passed(verdict["r5_scientific_controls"]),
                "overall_pass": verdict["overall_pass"],
                "payload_sha256": verdict["payload_sha256"],
            }
            if verdict["overall_pass"] is not True:
                exit_ok = False

        if do_test:
            out_summary["test"] = run_r5_negative_tamper_suite(arm_dir)

        sys.stdout.write(formatted_json_text(out_summary))
        return 0 if exit_ok else 1
    except VerificationError as exc:
        sys.stderr.write(f"VERIFICATION_ERROR {exc.code}: {exc.message}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
