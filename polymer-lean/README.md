# PolymerLean

Self-contained, Pure-`Init` Lean `4.36.0` formalization (`0` Mathlib, `packages = []`, `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`/`Lean.trustCompiler`, axioms strictly bounded by `[propext, Quot.sound]`) with an independent exact-rational (`fractions.Fraction` / `int`, `0`-float) Python verifier and adversarial tamper test suite.

## Mathematical Scope

The Lean library (`lean/PolymerLean/`) contains `400` explicit public declarations (`266` theorems) across five modules:

1. **`PolymerLean/FieldQ.lean`** — Constructive `OrderedCharZeroField`, zero-choice rational field `QRat := Quot QFrac.eqv` (`qField`), constructive order-bool `qLeBool`, exact `qRelu`, `qAbs`, Euclidean floor `qFloorInt` and uniform grid quantizer `qUniformFloorQuant`, finite sums (`finSum`), inner products, exact Lagrange identity & Cauchy-Schwarz inequality (`cauchy_schwarz_sq`), and exact quadratic extension `ExtSqrt2 F` (`F[sqrt(2)]`).
2. **`PolymerLean/NonergodicBeliefSimplex.lean`** — Exact probability simplexes and row-stochastic / substochastic transition operators (`stochasticStep_preserves_simplex`), non-ergodic block-diagonal direct-sum belief invariance (`blockDiag_zero_cross_leakage`, `blockDiag_face_invariance`, `blockDiag_belief_invariance`), coordinate-to-forecast linear reparametrization `r = w - c` (`reparam_r_eq_w_sub_c_mean`, `reparam_r_eq_w_sub_c_var`, `reparam_const_width_var_eq`), Law of Total Variance (`law_of_total_variance`: `Var_total = Var_between + Var_within`) and exact variance redistribution under regrouping (`regrouping_variance_redistribution`), parallel-branch cumulant positivity (`mixture_parallel_kappa2_nonneg`, `mixture_parallel_kappa2_pos_of_distinct`), concrete 2-width rational Bayesian convergence witness, and coupled cross-block leak boundary witness.
3. **`PolymerLean/AffineBiasCollapse.lean`** — Exact algebraic obstruction of ReLU/TopK sparse autoencoder centering and thresholding on curved manifolds: dead-support collapse to `b_dec` (`dead_support_collapses_to_bdec`), tangent and between-point variance collapse (`dead_stratum_tangent_collapse`, `dead_stratum_between_variance_zero`), exact dead-zone MSE identity and bias-variance irreducible curvature floor (`dead_zone_mse_exact_identity`, `constant_bias_mse_bias_variance_decomp`, `dead_zone_mse_ge_target_variance`), ReLU dead-zone threshold theorem (`relu_dead_zone_threshold_theorem`), antipodal bimodal chart splitting obstruction (`bimodal_chart_splitting_obstruction`) vs. unbiased linear projection preservation (`unbiased_linear_projection_preserves_manifold`), threshold-independent 2nd-order finite-difference jump (`second_diff_affine_zero`, `piecewise_jump_threshold_invariance`), concrete curved-arc witness, and nonzero-firing boundary witness.
4. **`PolymerLean/PrefixAttentionBypass.lean`** — Exact autoregressive prefix-KV non-Markovian patching wall for multi-token causal attention blocks with cached `(K_{1:t-1}, V_{1:t-1})` vs. last-token residual `h_t`: single-token residual perturbation bypass invariance (`single_token_patch_bypass_invariance`), exact last-token (`LT`) conflict residuals (`lt_patch_conflict_exact`, `lt_patch_conflict_with_kv_shift`), quantitative strict conflict lower bound (`single_token_patch_strict_conflict_lb`), additive anchor partition (`conflict_partition_last_older`) and redundant multi-anchor partial mask obstruction (`redundant_anchor_partial_mask_obstruction`: both `rd_last` and `rd_older` fail!), selective prefix-subset KV patching operator (`patchPrefixValues`) with exact unpatched-clean plus patched-donor error decomposition (`prefix_subset_patch_conflict_exact`) and necessary-and-sufficient zero-conflict characterization (`prefix_subset_patch_zero_iff`), two distinct zero-conflict mechanisms (`full_mask_or_full_prefix_zero_conflict`: `rd_all` cancels arbitrary prefix conflict `v_pref_clean ≠ v_pref_tgt` by zeroing prefix weights, whereas Full-Prefix `FP` patching cancels conflict algebraically under readout-aligned donor transport `IsPrefixTransportAligned` even when `v_pref_donor ≠ v_pref_tgt` in `u`-orthogonal coordinates), exact `2x2` causal stitching diagnostic identity (`causal_stitching_2x2_diagnostic_identity`), and concrete `d = 2` 2-anchor witness (`prefix_bypass_2anchor_witness_q`).
5. **`PolymerLean/PeriodicHarmonicQuantizationWarp.lean`** — Exact discrete periodic `P=2`, `P=4` (over `F`), and `P=8` (over `ExtSqrt2 F = F[sqrt(2)]`) harmonic characters and Parseval identities (`dft2_parseval`, `dft4_parseval`, `cos8Table_sq_add_sin8Table_sq`, `dft8_parseval`), exact orthogonality and periodic DFT bin energy invariance of `Block-H4` (`H_4/2`) and `Sylvester H_16` (`H_16/4`) (`h4Mat_orthogonal`, `h16Mat_orthogonal`, `hadamard_parseval_periodic_invariance`), exact two-sided Cauchy-Schwarz post-quantization DFT power distortion bounds (`quantization_dft_perturbation_bound`), exact aligned dyadic grid preservation (`dyadic_grid_quant_exact_zero_error`) vs. non-aligned `P=8 -> P=4/2` cross-harmonic leakage witness (`nonaligned_quant_cross_harmonic_leakage_witness_q`), and exact `(M/sigma)^2` outlier group variance amplification (`outlier_group_variance_amplification`, `outlier_amplification_and_protected_control_witness_q`).

## Prerequisites

- **Lean 4.36.0** (`lean` and `lake` on `PATH`, pinned via `lean/lean-toolchain` to `leanprover/lean4:v4.36.0`).
- **Python 3.11+** (standard library only; zero third-party Python dependencies).

> **Important:** `verify_polymer_lean.py --generate`, `--check` (default live mode), and `--test` execute `lake build`, `lake env lean VerifyAxioms.lean`, full-environment `Lean.collectAxioms`, and kernel-pinned milestone signature checks inside an isolated `/tmp` copy of `lean/` (never leaving `.lake/` inside the package directory) and therefore require `lean` and `lake` on `PATH`. Running `--static-lean` skips live Lean execution, marks `G1_live_pure_init_lean_axioms` as `UNVERIFIED_STATIC_ONLY`, sets `overall_pass = false`, and exits nonzero (`1`).

## Standalone Verification

### 1. Build and audit Lean axioms directly

```bash
cd lean
lake build
lake env lean VerifyAxioms.lean
```

### 2. Generate and verify standalone verdict, report, and adversarial tamper suite

When executed in a standalone checkout (without external parent anchor files, or with `--standalone`), `verify_polymer_lean.py` records `"anchor_mode": "standalone"` and `"parent_anchors_verified": false` in `STAGE1_VERDICT.json` and `STAGE1_REPORT.md`:

> **Standalone Export Note:** When exporting `PolymerLean` into a standalone public repository, omit internal protocol addenda and regenerate `STAGE1_VERDICT.json` and `STAGE1_REPORT.md` via `python3 -I -B verify_polymer_lean.py --standalone --generate` before running `--standalone --check --test` (otherwise `--check` fails closed with `VERDICT_PARITY_MISMATCH` against any pre-existing artifacts generated in non-standalone anchor mode).

```bash
python3 -I -B verify_polymer_lean.py --standalone --generate
python3 -I -B verify_polymer_lean.py --standalone --check --test
```

To verify 3x isolated deterministic bit-identical parity:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_polymer_lean.py --standalone --check --test > /tmp/run1.json
PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_polymer_lean.py --standalone --check --test > /tmp/run2.json
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_polymer_lean.py --standalone --check --test > /tmp/run3.json
cmp /tmp/run1.json /tmp/run2.json && cmp /tmp/run2.json /tmp/run3.json
rm -f /tmp/run1.json /tmp/run2.json /tmp/run3.json
```

## License

All files in this package (`lean/`, `verify_polymer_lean.py`, documentation, and configuration metadata) are licensed under the **Apache License, Version 2.0** (`SPDX-License-Identifier: Apache-2.0`). See [`LICENSE`](LICENSE) for the full license text.
