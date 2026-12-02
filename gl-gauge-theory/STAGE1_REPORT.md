# `GLGaugeTheory` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 `GL(d)` Gauge, Hankel Rank, & Kronecker Spectral Theory

- **Schema:** `gl_gauge_theory_stage1_verdict.v1`
- **Package:** `GLGaugeTheory`
- **Execution Mode:** `CPU_ONLY` | **Axiom Verification Mode:** `live_lean_isolated_tmp`
- **Overall Stage-1 In-Script Verdict:** **PASS**
- **Anchor Verification Mode:** `standalone` (`parent_anchors_verified=false`; standalone package verification without external parent anchors)
- **Verifier Script (`verify_gl_gauge.py`):** `sha256:1ef450781f01fcd27954bf29019c7047a0c3b771757da14d22ac23bc69ac5402`
- **Canonical Verdict Payload SHA-256:** `sha256:899d303950b95f68998e66a53563671c209b3b6cd4baf12731a54d5902ac1db7`

---

## 1. Kill-Gate Summary (`G1..G5`)

| Kill Gate | Scope | Status |
| :--- | :--- | :---: |
| `G1_live_pure_init_lean_axioms` | `in_script` | **PASS** |
| `G2_bilinear_gl_gauge_procrustes_mknn` | `in_script` | **PASS** |
| `G3_vandermonde_periodic_hankel_rank` | `in_script` | **PASS** |
| `G4_kronecker_fourier_walsh_thm5` | `in_script` | **PASS** |
| `G5_r5_controls_and_hygiene` | `in_script_plus_external_cli_gates_required` | **PASS** |

---

## 2. Pure-`Init` Lean 4.36.0 Theorem Package (`lean/GLGaugeTheory/`)

- Live isolated `/tmp` `lake build` (`RC=0`) + `VerifyAxioms.lean` (`RC=0`): **`315/315`** explicit source declarations audited (`185` zero-axiom, `23` `propext`-only, `1` `Quot.sound`-only, `106` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `ofReduceBool`/`trustCompiler`; full compiled-environment `Lean.collectAxioms` audit: `657` constants, `0` unaudited, `0` forbidden axioms; `packages=[]`).
- **Toolchain & Manifest:** `leanprover/lean4:v4.36.0`, `packages=[]` (`6` `.lean` files, `315` explicit declarations, `220` theorems, `44` substantive core theorems verified present).
- **Modules & Formal Scope:**
  1. `GLGaugeTheory/FieldQ.lean` (`169` decls, `127` theorems) — Constructive `OrderedCharZeroField`, `QRat := Quot QFrac.eqv`, `qField`, `finSum` algebra, and `Mat F m n` Frobenius orthogonal-invariance core.
  2. `GLGaugeTheory/BilinearGLGaugeObstruction.lean` (`37` decls, `22` theorems) — Exact `GL(d)` dual gauge invariance `(W A)(W' A^{-T})^T = W W'^T` & left-acting `(A U)^T (A^{-T} V) = U^T V`, symmetric Gram PSD vs indefinite obstruction, diagonal balance collapse to `O(d)`, exact arbitrary-dimension unscaled (`sum_k (1 - sigma_k)^2`) and scaled (`2 ||s R - A||_F^2 >= (sigma_p - sigma_q)^2`) `O(d)` Procrustes lower-bound obstructions lifted to SVD-factored gauges vs zero-error oblique/whitened quotient recovery, and parametric + concrete `qField` isotropic 1-NN inversion (`mKNN` mechanism witness) vs readout-pullback (`M*`) sensitivity separation.
  3. `GLGaugeTheory/HankelRankLowerBound.lean` (`40` decls, `26` theorems) — Constructive pure-`Init` rank-nullity left-kernel theorem (`0` `Classical.choice`), general Krylov/GHMM factorization lower bound `m <= d`, arbitrary-size Vandermonde row/column linear independence, exponential-mode Hankel lower bound vs repeated-node `rank <= 1` sharpness boundary (exact rank `1` whenever `m >= 1` and total weight `!= 0`, including `lam = 0`, and rank `0` iff `m = 0` or total weight `= 0`), periodic mod-`P` character-count Hankel lower bound `P <= d`, and nonergodic block-diagonal direct-sum rank additivity (`P=4 oplus P=8 -> d >= 12`).
  4. `GLGaugeTheory/KroneckerWalshSpectral.lean` (`69` decls, `45` theorems) — Arbitrary-dimension Boolean hypercube Walsh-Hadamard orthogonality (`2^d delta_{S,T}`), inversion, and Parseval identity, binary-spin factorization (Karkada et al., `arXiv:2602.15029v3`, Eq. `(E.1)-(E.2)`), `K_attr`/`J_attr` exact Walsh spectra, general Kronecker `Fourier x Walsh` orthogonality & Parseval identity, combined PMI eigenvector diagonalization (Thm 5), and concrete exact rational/integer `Fourier_4 x Walsh_d` full eigenbasis instantiation.

---

## 3. Independent Exact-`Q` (`Fraction` / `Int`, `0`-Float) Oracle Cross-Checks

- **Bilinear `GL(d)` Gauge & Procrustes:** `GL(3)` dual readout error = `0`; `GL(2)` oblique quotient recovery error = `0`; scaled `O(2)` Procrustes tight minimum `2||sR - diag(4,1)||_F^2` across `144` exact rational samples = `9`; isotropic 1-NN flip `['1', '4']` -> `['16', '4']` with readout-pullback invariant; false-positive reflected encoder `W3` readout error = `4` (`e1^T M3 e1 = -1`).
- **Hankel Rank Lower Bounds:** `exp_hankel(3)` rank = `3`, `exp_hankel(5)` rank = `5`, `periodic(4)` rank = `4`, `periodic(8)` rank = `8`, direct sum `P=4 oplus P=8` rank = `12`.
- **Kronecker `Fourier_4 x Walsh_3` (`dim=32`):** `1024` mode inner products exact; exact Parseval energy = `40840`; all `32` combined PMI eigenmodes exact for non-singular `circ4(5, 2, 1)` (`7` nonzero principal modes + `25` exact zero-eigenvalue cross/higher-order modes; total zero modes = `25`).

---

## 4. Domain-Valid R5 Scientific Boundary Controls

1. **`R5_S1` (Isotropic `O(2)` Gauge Zero Error):** `procrustes_frob_sq = 0`, `iso_sq_dists = ['1', '4']` (**PASS**).
2. **`R5_S2` (Balanced Covariance Collapse):** anisotropic `diag(4,1)` balance defect = `65025/256` vs orthogonal `diag(1,-1)` defect = `0` (**PASS**).
3. **`R5_S3` (Repeated-Node Hankel Rank Collapse):** `nodes=(2,2,2)` exact rank = `1` (**PASS**).
4. **`R5_S4` (Non-Orthogonal Perturbed Mode Parseval Defect):** energy defect = `-2` (**PASS**).

---

## 5. SHA-256 Artifact Ledger

| File | SHA-256 |
| :--- | :--- |
| `lean/GLGaugeTheory.lean` | `5b0d09ae64a5b7447d0a4b031d84aa57dd20f534b3326c7ac23f16013ebc8531` |
| `lean/GLGaugeTheory/FieldQ.lean` | `03e0b36066bb3c066752e3e8c88ae500dc25894cd789e01061b84758bdb0774c` |
| `lean/GLGaugeTheory/BilinearGLGaugeObstruction.lean` | `c04d08d96dc24cdb1a4b0593cffd97f97f20c299617786897f192d7ef1ec8961` |
| `lean/GLGaugeTheory/HankelRankLowerBound.lean` | `111b5839e5531edfa41c59d4541360e73cf52334a71eedf262cf893e35c00e45` |
| `lean/GLGaugeTheory/KroneckerWalshSpectral.lean` | `78d321c43c00fff83f6d1e7195a63383800184fd52cbf25e15b8adc3e4498ae1` |
| `lean/VerifyAxioms.lean` | `90873fb5a13927a400893f65e751d4234b0ebfaab90fb3bc7b4655410685cc37` |
| `lean/lean-toolchain` | `582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a` |
| `lean/lakefile.toml` | `e0e5a65a8aac7ef61cbaec7783b63a8eca6159bb03301bca1ad2c1c6b2a06c7b` |
| `lean/lake-manifest.json` | `5416e07520aae780e8ad0a2c0684a8a97e3c1e5d33c3f16d70cc204fcb8f6c89` |
| `LICENSE` | `c95bae1d1ce0235ecccd3560b772ec1efb97f348a79f0fbe0a634f0c2ccefe2c` |
| `README.md` | `bd8ac525d0c7f9ebf83e683336296997d7617c3d971d0ca48a3d7f5c5b3b12e0` |
| `verify_gl_gauge.py` | `1ef450781f01fcd27954bf29019c7047a0c3b771757da14d22ac23bc69ac5402` |
