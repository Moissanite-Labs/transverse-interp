# GLGaugeTheory

Self-contained, Pure-`Init` Lean `4.36.0` formalization (`0` Mathlib, `packages = []`, `0` `Classical.choice`, `0` `sorryAx`, axioms strictly bounded by `[propext, Quot.sound]`) with an independent exact-rational (`fractions.Fraction` / `int`, `0`-float) Python verifier and negative tamper test suite.

## Mathematical Scope

The Lean library (`lean/GLGaugeTheory/`) contains `315` explicit public declarations (`220` theorems, `44` core theorems) across four modules:

1. **`GLGaugeTheory/FieldQ.lean`** — Constructive `OrderedCharZeroField`, zero-choice rational field `QRat := Quot QFrac.eqv` (`qField`), finite sums (`finSum`), inner products, and finite-dimensional matrix algebra (`Mat F m n`, `IsOrthogonal`, `IsInvertiblePair`, Frobenius orthogonal invariance).
2. **`GLGaugeTheory/BilinearGLGaugeObstruction.lean`** — Exact `GL(d)` dual factorization and readout invariance `(W A)(W' A^{-T})^T = W W'^T`, symmetric Gram PSD vs. indefinite sign-flip obstruction, diagonal balance collapse to `O(d)`, arbitrary-dimension unscaled and scaled `O(d)` Procrustes lower-bound obstructions (`2 ||s R - A||_F^2 >= (sigma_p - sigma_q)^2`) lifted to SVD-factored gauges vs. zero-error oblique/whitened quotient recovery, and parametric plus concrete `qField` isotropic 1-NN inversion (mKNN mechanism witness) vs. readout-pullback (`M*`) sensitivity separation.
3. **`GLGaugeTheory/HankelRankLowerBound.lean`** — Constructive zero-choice rank-nullity left-kernel theorem (`exists_nontrivial_left_kernel_of_gt`), general factorization dimension lower bound (`m <= d`), Vandermonde row/column linear independence, exponential-mode Hankel lower bound vs. repeated-node `rank <= 1` sharpness boundary (exact rank `1` whenever `m >= 1` and total weight `!= 0`, including `lam = 0`, and rank `0` iff `m = 0` or total weight `= 0`), periodic mod-`P` character-count Hankel lower bound (`P <= d`), and nonergodic block-diagonal direct-sum rank additivity (`P = 4 oplus P = 8 -> d >= 12`).
4. **`GLGaugeTheory/KroneckerWalshSpectral.lean`** — Arbitrary-dimension Boolean hypercube Walsh-Hadamard orthogonality (`2^d delta_{S,T}`), inversion, and Parseval identity, exact binary-spin factorization, `K_attr`/`J_attr` Walsh spectra, general Kronecker `Fourier x Walsh` orthogonality and Parseval identity, combined seasonal x binary-attribute PMI eigenvector diagonalization, and concrete exact rational/integer `Fourier_4 x Walsh_d` eigenbasis instantiation.

## References

- **Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., & Bahri, Y. (2026).** *Symmetry in language statistics shapes the geometry of model representations.* `arXiv:2602.15029v3` (ICML 2026). (Bilinear `GL(d)` gauge invariance and sign-flip/balance obstructions, Appendix B.2–B.3; binary-spin factorization, Eq. (E.1)–(E.2); combined seasonal x binary-attribute PMI spectral diagonalization, Theorem 5.)
- **Michaud, E. J., Ray, K. J., Chaudhari, M., & Shai, A. (2026).** *What does it take to find a feature manifold?* `https://simplex.pub/character-counts/`. (Periodic mod-`P` character-count subspaces and linear/Hankel dimension lower bounds.)
- **Ray, K. J., Riechers, P. M., & Shai, A. (2026).** *Nonergodic predictive state geometry.* `https://belief-updates.pub/nonergodic-geometry/`. (Nonergodic direct-sum predictive-state rank additivity.)
- **Cheng, J., Liu, J., Yau, S., & Re, C. (2026).** *Plato's Key.* (Orthogonal Procrustes cross-model transport vs. isotropic nearest-neighbor sensitivity.)

## Prerequisites

- **Lean 4.36.0** (`lean` and `lake` on `PATH`, pinned via `lean/lean-toolchain` to `leanprover/lean4:v4.36.0`).
- **Python 3.11+** (standard library only; zero third-party Python dependencies).

> **Important:** `verify_gl_gauge.py --generate`, `--check` (default live mode), and `--test` invoke `lake build` and `lake env lean VerifyAxioms.lean` inside a clean isolated `/tmp` copy of `lean/` (never leaving `.lake/` inside the repository) and therefore require `lake` and `lean` on `PATH`. Running `--static-lean` skips the live Lean compiler check, marks `G1_live_pure_init_lean_axioms` as `UNVERIFIED_STATIC_ONLY`, sets `overall_pass = false`, and exits nonzero (`1`).

## Standalone Verification

### 1. Build and audit Lean axioms directly

```bash
cd lean
lake build
lake env lean VerifyAxioms.lean
```

### 2. Generate and check standalone verdict, report, and tamper suite

When executed in a standalone checkout (where parent expedition anchor files are absent, or when `--standalone` is passed explicitly), `verify_gl_gauge.py` records `"anchor_mode": "standalone"` and `"parent_anchors_verified": false` in `STAGE1_VERDICT.json` and `STAGE1_REPORT.md`:

```bash
python3 -I -B verify_gl_gauge.py --standalone --generate
python3 -I -B verify_gl_gauge.py --standalone --check --test
```

To verify 3x isolated deterministic parity:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_gl_gauge.py --standalone --check --test > /tmp/run1.json
PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_gl_gauge.py --standalone --check --test > /tmp/run2.json
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_gl_gauge.py --standalone --check --test > /tmp/run3.json
cmp /tmp/run1.json /tmp/run2.json && cmp /tmp/run2.json /tmp/run3.json
rm -f /tmp/run1.json /tmp/run2.json /tmp/run3.json
```

## License

All files in this package (`lean/`, `verify_gl_gauge.py`, documentation, and configuration metadata) are licensed under the **Apache License, Version 2.0** (`SPDX-License-Identifier: Apache-2.0`). See [`LICENSE`](LICENSE) for the full license text.
