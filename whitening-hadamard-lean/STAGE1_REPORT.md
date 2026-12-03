# `WhiteningHadamard` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 Theorem Pack

- **Package:** `WhiteningHadamard`
- **Execution Mode:** `CPU_ONLY`
- **Axiom Verification Mode:** `live_lean_isolated_tmp`
- **Anchor Verification Mode:** `standalone` (`packages=[]`; standalone package verification)
- **Overall Stage-1 Pass (`in_script` gates):** `True`
- **Canonical Verdict Payload SHA-256:** `sha256:edba62127839512b36fe9c26c4849130454173f6156f3377e44caa2765c8a706`

## 1. Pure-`Init` Lean 4.36.0 Formalization & Axiom Audit

- Live isolated `/tmp` Lean compiler probe (`Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)`; `Lake version 5.0.0-src+611c117 (Lean version 4.36.0)`), `lake build` (`RC=0`, `0` warnings), `leanchecker --fresh` (`RC=0`), and `VerifyAxioms.lean` (`RC=0`): **`272/272`** explicit public declarations audited (`181` zero-axiom, `11` `propext`-only, `3` `Quot.sound`-only, `77` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `ofReduceBool`/`trustCompiler`); full compiled-environment `Lean.collectAxioms` audit: `474` constants, `0` unaudited, `0` forbidden; live kernel-pinned milestone signatures: `24/24`; `packages=[]`.

| Module | Explicit Public Decls | Theorems | SHA-256 |
| :--- | :---: | :---: | :--- |
| `WhiteningHadamard/FieldQ.lean` | `193` | `144` | `62c9025157f7985957c78d22045f14cda3132d56e5941c4b3e1c8b130d8b9d17` |
| `WhiteningHadamard/WhiteningGauge.lean` | `17` | `13` | `0576c0d91c0e9bb98e59e39fd203212e393d32622aca551fc1adefae1cc40fb2` |
| `WhiteningHadamard/GramSchmidtQR.lean` | `32` | `22` | `a8d63531561b4228087dc3917a17d467b54798acd5bbc757a9efc7646dcdc75e` |
| `WhiteningHadamard/BlockHadamardContraction.lean` | `30` | `21` | `9d5247a61e339c6657216b6df6365201f0c07ca9563a9e8b2fb536973e60acce` |

## 2. Independent Exact-`Q` (`Fraction` / `int`, 0-Float) Oracle Cross-Checks

- **Module 1 (`WhiteningGauge`):** `GL(2)` whitened Gram trace `61/8` invariant under `rot345Mat`, `diag(1, 4)` scaled `O(2)` Procrustes lower bound `9/2` > `0` vs. covariant ZCA error `0`, Pell `d=8` incentre weight `3/7` > centroid `1/9` (`exact_pass=True`).
- **Module 2 (`GramSchmidtQR`):** 3-vector orthogonal squared norms `['2', '3/2', '4/3']`, Parseval projection squared norm `2/3`, `V = U R` discrepancy `0`, `V^T V = R^T D R` discrepancy `0` (`exact_pass=True`).
- **Module 3 (`BlockHadamardContraction`):** 1-hot spike coordinate-0 energy fractions `(raw, H_4, H_16) = ['1', '1/4', '1/16']`, group quantization squared step errors `['1/16', '1/64', '1/256']` (`16x` reduction under normalized `H_16`) (`exact_pass=True`).

## 3. Kill Gates & R5 Scientific Boundary Controls

| Kill Gate | Status | Verification Scope |
| :--- | :---: | :--- |
| `G1_live_pure_init_lean_axioms` | **`PASS`** | `in_script` |
| `G2_whitening_gauge_invariance` | **`PASS`** | `in_script` |
| `G3_gram_schmidt_qr_factorization` | **`PASS`** | `in_script` |
| `G4_block_hadamard_contraction` | **`PASS`** | `in_script` |
| `G5_r5_controls_and_hygiene` | **`PASS`** | `in_script_plus_external_cli_gates_required` |

- **`R5_S1` (Unwhitened `GL(2)` Gram drifts):** `pass=True`, `gram_frob_drift_sq=225`.
- **`R5_S2` (Non-orthogonal shear breaks norm):** `pass=True`, `sq_norm_distortion=8`.
- **`R5_S3` (Incomplete Gram-Schmidt leaves correlation):** `pass=True`, `residual_dot_u1=1/2`.
- **`R5_S4` (Unrotated spike amplifies quantization error):** `pass=True`, `unrotated_vs_h16_ratio=16x`.

## 4. Required External CLI Verification Gates

- 3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --standalone --check --test
