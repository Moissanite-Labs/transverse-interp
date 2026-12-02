# `PolymerLean` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 Polymer Theorem Pack

- **Package:** `PolymerLean`
- **Execution Mode:** `CPU_ONLY`
- **Axiom Verification Mode:** `live_lean_isolated_tmp`
- **Anchor Verification Mode:** `standalone` (`parent_anchors_verified=false`; standalone package verification without external parent anchors)
- **Overall Stage-1 Pass (`in_script` gates):** `True`
- **Canonical Verdict Payload SHA-256:** `sha256:8505df629df7b3ccccfcef965a1f8e59962b267d017148c4eb440132daaaffdc`

## 1. Pure-`Init` Lean 4.36.0 Formalization & Axiom Audit

- Live isolated `/tmp` Lean compiler probe (`Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)`; `Lake version 5.0.0-src+611c117 (Lean version 4.36.0)`), `lake build` (`RC=0`, `0` warnings), and `VerifyAxioms.lean` (`RC=0`): **`400/400`** explicit public declarations audited (`278` zero-axiom, `36` `propext`-only, `2` `Quot.sound`-only, `84` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `ofReduceBool`/`trustCompiler`); full compiled-environment `Lean.collectAxioms` audit: `640` constants, `0` unaudited, `0` forbidden; live kernel-pinned milestone signatures: `18/18`; `packages=[]`.

| Module | Explicit Public Decls | Theorems | SHA-256 |
| :--- | :---: | :---: | :--- |
| `PolymerLean/FieldQ.lean` | `228` | `181` | `d9971f5fa09f03dd13a59a511064cda34d3cc37d0c8009c8c6cfd49a38d43064` |
| `PolymerLean/NonergodicBeliefSimplex.lean` | `45` | `20` | `4a552ec3789b935accb2b6a35ec44ab6eefd328bde20590d737d353097f2a7ea` |
| `PolymerLean/AffineBiasCollapse.lean` | `24` | `13` | `9eef0a9429cbca134b916720c1bd74e26976f09d3bacd7c84b9af1bb14d3e25a` |
| `PolymerLean/PrefixAttentionBypass.lean` | `29` | `11` | `aa0805a38b72dc8b596dc1baa53b9d183c3344d576a3da1e9dfa4d02b8763fd5` |
| `PolymerLean/PeriodicHarmonicQuantizationWarp.lean` | `74` | `41` | `e5999ab64144f065e18c96b757191c15594d36fa55feb2b2fe294ada44f8bb30` |

## 2. Independent Exact-`Q` (`Fraction` / `int`, 0-Float) Oracle Cross-Checks

- **Module 1 (`NonergodicBeliefSimplex`):** 2-width Bayesian posterior concentration `(1/2 -> 3/4 -> 9/10)`, `Var_total(r) = 1/2 = Var_between(1/4) + Var_within(1/4)`, asymmetric regrouping shift `Delta_between = -275/168 = Delta_within` (nonzero), parallel-branch `kappa_2 = 1/16 > 0` (`exact_pass=True`).
- **Module 2 (`AffineBiasCollapse`):** curved-arc dead-zone MSE `1` >= irreducible target variance `3/4` (optimal `b_dec` MSE `3/4`), threshold-independent 2nd-order jump `Delta^2 ReLU = 3/2 > 0` (`exact_pass=True`).
- **Module 3 (`PrefixAttentionBypass`):** unmasked `LT` conflict `3/2` = `rd_last (1/2) + rd_older (1)`; partial-prefix patching leaves `1/2` / `1` > 0; `rd_all = 0` cancels arbitrary prefix conflict (`v_clean != v_tgt`), while `FP` patching cancels conflict (`0`) under readout-aligned orthogonal donor transport (`v_donor != v_tgt`; misaligned donor leaves `1/3` > 0) (`exact_pass=True`).
- **Module 4 (`PeriodicHarmonicQuantizationWarp`):** `P=8` `Q[sqrt(2)]` Parseval energy `176`, `Block-H4` & `Sylvester H_16` exact orthogonal invariance `True`, non-aligned `step=2` cross-harmonic leakage `(P=4: 4, P=2: 4)`, outlier squared-error amplification `100x` (`exact_pass=True`).

## 3. Kill Gates & R5 Scientific Boundary Controls

| Kill Gate | Status | Verification Scope |
| :--- | :---: | :--- |
| `G1_live_pure_init_lean_axioms` | **`PASS`** | `in_script` |
| `G2_nonergodic_belief_simplex` | **`PASS`** | `in_script` |
| `G3_affine_bias_collapse` | **`PASS`** | `in_script` |
| `G4_prefix_attention_bypass` | **`PASS`** | `in_script` |
| `G5_periodic_harmonic_quant_warp` | **`PASS`** | `in_script` |
| `G6_r5_controls_and_hygiene` | **`PASS`** | `in_script_plus_external_cli_gates_required` |

- **`R5_S1` (Cross-block leak breaks face invariance):** `pass=True`, `leaked_mass=1/4`.
- **`R5_S2` (Nonzero firing avoids `b_dec` collapse):** `pass=True`, `tangent_diff=1`, `decoded_var=1/4`.
- **`R5_S3` (Single-anchor partial masks fail bypass kill):** `pass=True`, `rd_last=1/2`, `rd_older=1`.
- **`R5_S4` (Outlier protection eliminates amplification):** `pass=True`, `unguarded=100x`, `protected=1x`.

## 4. Required External CLI Verification Gates

- 3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --standalone --check --test
