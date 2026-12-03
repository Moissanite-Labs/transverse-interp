# `WhiteningHadamard` — Pure-`Init` Lean 4.36.0 Formalization of Whitening Gauge-Invariance, Gram-Schmidt QR, and Block-Hadamard Contraction Bounds

Standalone Pure-`Init` **Lean 4.36.0** formalization (`packages = []`, `0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`, `0` `ofReduceBool` / `trustCompiler`) of the linear-algebraic and quantization contraction mechanisms underlying whitened cross-model alignment and Hadamard-rotated low-bit compression.

## Architecture & Module Map (`272` Explicit Public Declarations, `200` Theorems)

- **`WhiteningHadamard/FieldQ.lean`** (`193` decls, `144` theorems):
  - Constructive `OrderedCharZeroField` interface and quotient rational field `qField` (`QRat := Quot QFrac.eqv`), finite sums (`finSum`), Kronecker delta (`kronDelta`), inner products (`dotProd`, `sqNorm`), matrix algebra (`Mat`, `matMul`, `matTranspose`, `matTrace`, `frobSq`), and column-orthonormality / orthogonality predicates (`HasOrthonormalCols`, `IsOrthogonal`, `IsInvertiblePair`).
- **`WhiteningHadamard/WhiteningGauge.lean`** (`17` decls, `13` theorems):
  - Orthogonal invariance of whitened inner products (`whitened_dotProd_orth_invariant`) and squared Euclidean norms (`whitened_sqNorm_orth_invariant`).
  - Mahalanobis whitened Gram equivariance (`mahalanobis_whitened_gram_equivariant`: $(X W^\top Q^\top)(Q W X^\top) = X G X^\top$) and full $GL(d)$ coordinate reparametrization equivariance (`gl_whitened_gram_equivariant`: for $X' = X A$ and $W' = A^{-1} W Q^\top$, $(X' W')(X' W')^\top = (X W)(X W)^\top$, trace, and Frobenius norm).
  - Orthogonal conjugation trace invariance (`matTrace_orth_conj`) and two-sided Frobenius norm invariance (`frobSq_orth_biinvariant`).
  - Whitened hyperplane-margin and angle-bisector / Chebyshev incentre gauge invariance (`whitened_bisector_margin_invariant`).
  - Quantitative scaled-$O(d)$ Procrustes lower bound (`scaled_procrustes_anisotropy_lb`), constructive $\mathrm{diag}(1, 4)$ separation witness (`anisotropic_diag14_separation_witness_q`: $\|s R - \mathrm{diag}(1, 4)\|_F^2 \ge 9/2 > 0$ for all $s \in \mathbb{Q}, R \in O(2)$ vs. `0` ZCA whitening error), and exact Pell $d = 8$ simplicial incentre retention witness (`pell_d8_incentre_vs_centroid_witness_q`: $\lambda_{\mathrm{inc}}^{(1)}(8) = 3/7 > 1/9 = \lambda_{\mathrm{cent}}(8)$).
- **`WhiteningHadamard/GramSchmidtQR.lean`** (`32` decls, `22` theorems):
  - Exact orthogonal projection (`orthProj`, `gsStep`, `spanProj`) and constructive `dite`-based recursive Gram-Schmidt basis (`gsBasis`) free of `Classical.choice`.
  - Pairwise mutual orthogonality (`gsBasis_mutual_orth`), residual orthogonality (`spanProj_residual_orth`, `spanProj_orth_to_residual`), and Pythagorean / Parseval energy conservation (`spanProj_pythagorean_parseval`).
  - Exact upper-triangular QR factorization $V = U R$ (`gs_qr_factorization`) and Gram factorization $V^\top V = R^\top D R$ (`gs_gram_factorization`), plus a constructive $3$-vector `QRat` witness (`gs_three_vec_witness_q` with squared norms $2, 3/2, 4/3$).
- **`WhiteningHadamard/BlockHadamardContraction.lean`** (`30` decls, `21` theorems):
  - Unnormalized $4 \times 4$ Hadamard `h4Unnorm`, Sylvester $16 \times 16$ Kronecker product `h16Unnorm` ($H_4 \otimes H_4$), and arbitrary $4k$-channel `blockH4` operators.
  - Exact Gram identities $H_4^\top H_4 = 4 I_4$ (`h4_gram`), $H_{16}^\top H_{16} = 16 I_{16}$ (`h16_gram`), and inner-product / squared-norm scaling (`dotProd_h4`, `sqNorm_h4`, `dotProd_h16`, `sqNorm_h16`, `dotProd_blockH4`, `sqNorm_blockH4`).
  - Coordinate contraction monotonicity (`sqNorm_contraction_le`), iterated contraction monotonicity (`iterated_contraction_monotone`), dynamic-range group quantization squared-error monotonicity (`groupQuantSqError_monotone`), and constructive `QRat` $1$-hot outlier spike-spreading witnesses (`hadamard_spike_spreading_witness_q`: peak coordinate energy fraction $1 \to 1/4 \to 1/16$ and squared step error $1/16 \to 1/64 \to 1/256$).
- **`VerifyAxioms.lean`**:
  - Exhaustive 1-to-1 `#print axioms` audit across all `272` explicit public declarations, bounded strictly by `[propext, Quot.sound]`.

## Verification Commands

```bash
python3 -I -B whitening-hadamard-lean/verify_whitening_hadamard.py --standalone --check --test
python3 -I -O -B whitening-hadamard-lean/verify_whitening_hadamard.py --standalone --check --test
python3 -I -B -W error whitening-hadamard-lean/verify_whitening_hadamard.py --standalone --check --test
```

## License

Apache License 2.0 (`LICENSE`).
