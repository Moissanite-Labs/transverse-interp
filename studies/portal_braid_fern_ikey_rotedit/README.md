# Anchor-Stabilised Recurrence, Unpaired Orthogonal Transfer, Post-Norm Tangent Editing, and Deconfounded Curvature Auditing

Four recurring failure modes across looped language models, cross-model representation transfer, post-normalisation weight editing, and trajectory-curvature auditing reduce to the same linear-algebraic defect: an unconstrained radial or trailing-spectrum direction either escapes an ill-conditioned denominator or vanishes inside a projection kernel. When an unanchored recurrent core is unrolled for a thousand steps under 4-bit quantisation, its radial norm explodes by thirty-three orders of magnitude; when a cross-model linear translator is fit by an unregularised pseudoinverse at high subspace rank, the trailing singular tail drives its operator norm past 77 and collapses retrieval accuracy by 27.7 percentage points; when a linear ridge write is aimed across a post-MLP RMSNorm layer, the radial Jacobian kernel destroys held-out $R^2$; and when discrete curvature on near-collinear residual trajectories is evaluated through `float32` Heron's formula, catastrophic cancellation corrupts every triple while unstripped surface cadence in a multi-lingual reasoning benchmark mimics neural invariance without a single model weight.

Each obstruction admits an exact operator repair with a provable boundary, and this study tests all four under matched controls alongside 35 machine-checked pure-`Init` Lean `4.36.0` theorems (zero Mathlib, zero `sorry`, zero custom axioms, zero `omega`, zero `native_decide`, kernel-checked with `leanchecker --fresh`, axioms `[]` — not even `propext`).

---

## 1. Experiment A — Zero-Homogeneous Anchoring and Cayley $SO(d)$ Under 4-Bit Unrolling

Looped architectures that re-inject an anchor state $x_0$ through a scale-invariant normaliser,
$$s_t(h) = x_0 + \|x_0\|_{\mathrm{rms}} \, W \, \mathrm{RMSNorm}(h),$$
are zero-homogeneous in $h$: scaling $h \mapsto \alpha h$ ($\alpha > 0$) leaves $s_t(h)$ identically unchanged (verified numerically to max error $1.332 \times 10^{-15}$ and formally in `fern_zero_homogeneous_anchor_invariant`). Parameterising $W = (I - A)(I + A)^{-1} \in SO(d)$ with skew-symmetric $A^\top = -A$ further preserves Euclidean norm and inner products in exact arithmetic (`cayley_normSq_preservation`, `cayley_dot_preservation`).

Across $n = 24$ seeds ($d = 64$, unroll depths $T \in \{1, 4, 16, 64, 256, 1024\}$), we compare four recurrent cores — an unanchored orthogonal residual loop ($h_{t+1} = h_t + \eta W h_t$, $\eta = 0.08$), a free-weight anchored loop ($\gamma = 0.25$), a Cayley $SO(d)$ anchored loop, and a Haar QR orthogonal anchored control — under two 4-bit schemes: `Plain NVFP4` (FP4 E2M1 with block-16 FP8 scales) and `Joint1b x 4/6` (per-row 1-bit FWHT rotation gating paired with dual-grid 4-vs-6 upper-tail scale selection, where the FWHT gate activates on $59.15\%$ of Cayley rows). We also test measure-balanced dual-bank attention with offset $c = -\ln 2$ against unshifted $c = 0$.

### Unroll Stability at $T = 1024$ (24 Seeds)

| Recurrent Core | 4-Bit Quantiser | $\log_{10}(\mathrm{RMS})$ | Cosine vs FP64 | Radial Drift | Rel. $L_2$ Error | $\|W_q^\top W_q - I\|_2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unanchored residual ($h + \eta W h$) | Plain NVFP4 | **33.9417** | 0.5167 | 0.2815 | 0.9500 | — |
| Unanchored residual ($h + \eta W h$) | Joint1b $\times$ 4/6 | **33.8449** | 0.5368 | 0.2351 | 0.9372 | — |
| Free-weight anchored | Plain NVFP4 | 0.1560 | 0.9950 | 0.0106 | 0.0977 | 2.8015 |
| Free-weight anchored | Joint1b $\times$ 4/6 | 0.1572 | 0.9967 | 0.0077 | 0.0753 | 2.8091 |
| Haar QR orthogonal anchored control | Plain NVFP4 | 0.1418 | 0.9951 | 0.0109 | 0.0980 | 0.2705 |
| Haar QR orthogonal anchored control | Joint1b $\times$ 4/6 | 0.1407 | 0.9967 | 0.0062 | 0.0805 | 0.2181 |
| **Cayley $SO(d)$ anchored** | Plain NVFP4 | 0.2373 | 0.9960 | 0.0055 | 0.0898 | 0.2632 |
| **Cayley $SO(d)$ anchored** | **Joint1b $\times$ 4/6** | **0.2368** | **0.9970** | **0.0060** | **0.0774** | **0.2275** |

### Dual-Bank $-\ln 2$ Measure Conservation (24 Seeds)

| Configuration | FP64 Max Err | FP64 Distant-Mass Err | Plain NVFP4 Rel. $L_2$ | Joint1b $\times$ 4/6 Rel. $L_2$ | Plain NVFP4 KL | Joint1b $\times$ 4/6 KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unshifted $c = 0$ | 0.329856 | 0.145180 | 0.210163 | 0.210236 | — | — |
| **Measure-balanced $c = -\ln 2$** | **0.0** | **0.0** | **0.034987** | **0.027508** | 0.0005434 | **0.0003338** |

### Seeded 20,000-Permutation Paired Sign-Flip Tests (Holm–Bonferroni Adjusted, 6 Hypotheses)

*(For $n \le 16$ seeds, `exact_paired_sign_flip_pvalue` enumerates all $2^n$ sign assignments exactly; for Experiment A's $n = 24$ seeds, it uses a deterministic seeded $20{,}000$-permutation Monte Carlo sign-flip test with floor $(0 + 1) / (20000 + 1) = 4.99975 \times 10^{-5}$.)*

- Unanchored vs Cayley $\log_{10}(\mathrm{RMS})$ at $T = 1024$: raw $p = 5.00 \times 10^{-5}$, Holm $p = 3.00 \times 10^{-4}$.
- Cayley Plain NVFP4 vs Joint1b $\times$ 4/6 orthogonality defect $\|W_q^\top W_q - I\|_2$: raw $p = 5.00 \times 10^{-5}$, Holm $p = 3.00 \times 10^{-4}$.
- Cayley Plain NVFP4 vs Joint1b $\times$ 4/6 trajectory relative $L_2$ at $T = 1024$: raw $p = 3.50 \times 10^{-4}$, Holm $p = 7.00 \times 10^{-4}$.
- Dual-bank $c = 0$ vs $c = -\ln 2$ relative $L_2$ (Joint1b $\times$ 4/6): raw $p = 5.00 \times 10^{-5}$, Holm $p = 3.00 \times 10^{-4}$.
- Dual-bank Plain NVFP4 vs Joint1b $\times$ 4/6 KL under $c = -\ln 2$: raw $p = 5.00 \times 10^{-5}$, Holm $p = 3.00 \times 10^{-4}$.
- Free-weight vs Cayley relative $L_2$ under Plain NVFP4 at $T = 1024$ (default gain $\gamma = 0.25$): raw $p = 0.1677$, Holm $p = 0.1677$ (not significant at unit gain).

**Honest boundary.** Finite 4-bit quantisation genuinely breaks exact Cayley orthogonality: $\|W_q^\top W_q - I\|_2 = 0.2632$ under Plain NVFP4 and $0.2275$ under Joint1b $\times$ 4/6, inflating the largest singular value to $1.1236$ and $1.1074$ respectively. At default gain $1.0$, free-weight and Cayley anchored loops have overlapping trajectory error ($0.0977$ vs $0.0898$, $p = 0.1677$), because zero-homogeneous anchoring already clamps radial drift to $O(1)$. Sweeping the spectral gain parameter from $0.5$ to $4.0$ separates the two mechanisms cleanly: free-weight NVFP4 trajectory error rises monotonically from $0.0278$ to $0.1617$ (RMS $1.00 \to 2.37$), whereas Cayley $SO(d)$ holds its relative $L_2$ error in $[0.064, 0.100]$ and RMS in $[1.26, 1.80]$ because the Cayley map saturates spectral gain regardless of skew-generator magnitude.

---

## 2. Experiment B1 — High-Rank $\lambda = 0$ Pseudoinverse Cliff vs Woodbury–Tikhonov and Unpaired Orthogonal Transfer (`iKey`)

Consider translating representations between two $d = 512$ models linked by an unknown orthogonal rotation $Q^\star \in O(d)$ over a power-law spectrum $\sigma_j = j^{-1.25}$ ($n_{\mathrm{train}} = 524$, $n_{\mathrm{test}} = 256$, observation noise $\sigma_{\mathrm{obs}} = 0.006$, $12$ seeds) across projection ranks $k \in \{8, 32, 64, 128, 256, 512\}$. Unregularised least squares ($\lambda = 0$ `pinv`) applies singular gain $\sigma_j^{-1}$, which is unbounded above any ceiling as $\sigma_j \to 0$ (`pinv_unbounded_above_any_bound`). By contrast, Woodbury–Tikhonov regularisation applies $\sigma_j / (\sigma_j^2 + \lambda)$, whose square is unconditionally bounded by $1 / (4\lambda)$ (`woodbury_tikhonov_filter_sq_bound`) with sharp peak at $\sigma^2 = \lambda$ (`woodbury_tikhonov_exact_peak`), while orthogonal Procrustes and zero-pair `iKey` ($R = Q_B Q_A^\top$ bootstrapped from an $m_{\mathrm{core}} = 16$ intrinsic principal subspace with signed-eigenframe alignment and iterative Sinkhorn/orthogonal refinement, using zero paired training examples) enforce $\|R_k\|_2 = 1$ identically. Braiding `iKey` with Woodbury–Tikhonov (`unpaired_ikey_wt`) applies the Woodbury–Tikhonov shrink factors in the zero-pair `iKey` eigenbasis, $R = V_B (M_{\mathrm{ikey}} \odot s) V_A^\top$ with shrink factors $s_j \in (0, 1]$. The braided map is therefore a contraction: its singular values are the shrink factors, and its operator norm sits below $1$ (the table rounds it to $1.000$).

### Rank Sweep Summary (12 Seeds, $d = 512$, $n_{\mathrm{train}} = 524$)

| Method | $k = 32$ Acc (%) | $k = 128$ Acc (%) | $k = 256$ Acc (%) | $k = 512$ Acc (%) | $k = 512$ $\|R_k\|_2$ | $k = 512$ Cos | $k = 512$ Rel. $L_2$ | Peak $\to$ 512 Drop (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\lambda = 0$ `pinv` | 98.665 | 99.316 | 99.512 | **71.810** | **77.132** | 0.5579 | 0.9084 | **27.702** |
| Woodbury–Tikhonov ($\lambda = n \sigma_{\mathrm{obs}}^2$) | 98.307 | 98.991 | 99.251 | **99.284** | 1.246 | **0.9603** | **0.1445** | **0.000** |
| Paired Procrustes $O(k)$ | 98.828 | 99.674 | 99.772 | **99.642** | 1.000 | 0.9387 | 0.1824 | **0.130** |
| **Unpaired `iKey` $O(k)$ (0 paired data)** | 98.828 | 99.674 | 99.772 | **99.642** | 1.000 | 0.9387 | 0.1824 | **0.130** |
| **Braided `iKey` + WT (contraction)** | 98.698 | 99.284 | 99.414 | **99.414** | $<1.000$ | **0.9597** | **0.1457** | **0.000** |
| Matched Random $O(k)$ Null | 0.358 | 0.488 | 0.195 | 0.260 | 1.000 | $-0.0104$ | 1.4243 | 0.293 |

Starting from an initial 16-dimensional unpaired core accuracy of $95.786\%$, zero-pair `iKey` matches supervised Procrustes to three decimal places across ranks $32$ through $512$, while braiding `iKey` with Woodbury–Tikhonov eliminates the remaining high-rank cosine drift ($0.9387 \to 0.9597$, relative $L_2$ $0.1824 \to 0.1457$) with operator norm below $1$, since the braided map is a contraction rather than an element of $O(k)$. The three-decimal agreement between `unpaired_ikey` and `paired_procrustes` does not reflect label leakage: Model B's training matrix is explicitly row-shuffled before any unpaired step (`unpaired_perm`), and because the 16-dimensional ICA/QAP core already recovers $95.79\%$ of true correspondences, subsequent mutual-nearest-neighbour orthogonal refinement snaps onto essentially the same ground-truth rotation as the supervised oracle. All four primary comparisons at $k = 512$ (`woodbury_tikhonov`, `paired_procrustes`, and `unpaired_ikey` vs `pinv_lambda0`, plus `unpaired_ikey` vs `random_orth_null`) pass exact $2^{12}$ paired sign-flip enumeration with raw $p = 4.88 \times 10^{-4}$ and Holm–Bonferroni $p = 1.95 \times 10^{-3}$.

---

## 3. Experiment B2 — Post-MLP RMSNorm Obstruction and Tangent-Space Pre-Inversion

In pre-norm residual blocks, a linear MLP write $W_{\mathrm{down}} \leftarrow W_{\mathrm{down}} + \Delta W$ adds directly to the residual stream. In post-MLP RMSNorm blocks (as in OLMo-2), the update passes through a radial normaliser,
$$y = \mathrm{RMSNorm}(u) + x, \qquad u = W_{\mathrm{down}} \sigma(W_{\mathrm{up}} x),$$
whose Fréchet derivative is the scaled tangent-space projector
$$J_{\mathrm{RMSNorm}}(u) = \frac{1}{\|u\|_{\mathrm{rms}}} \left(I - \hat u \hat u^\top\right), \qquad \hat u = \frac{u}{\|u\|_2}.$$
Because $( \|u\|_2^2 I - u u^\top ) u = 0$ identically (`rmsnorm_tangent_annihilates_radial`), every radial edit component along $u$ vanishes at first order, while every component orthogonal to $u$ is attenuated by $\|u\|_{\mathrm{rms}}^{-1}$ (`rmsnorm_tangent_preserves_orthogonal`). Naively writing the desired post-norm shift $\delta^\star$ directly into $W_{\mathrm{down}}$ therefore leaves $R^2$ near zero when $\|u\|_{\mathrm{rms}} \gg 1$. Pre-inverting the tangent Jacobian — projecting $\delta^\star$ onto $u^\perp$, rescaling by $\|u\|_{\mathrm{rms}}$ (`rmsnorm_tangent_preinversion_exact`), and solving a ridge write with a rank-1 intercept fold ($C_{\mathrm{linear}} = C_{\mathrm{affine}} + b m^\top$, `rank1_intercept_fold_identity`). The identity is exact for the augmented $[a; 1]$ map by construction; the pure linear map actually evaluated comes from the ridge solve, which does not enforce the premise $m^\top a = 1$ (first-seed replay: $|a_{\mathrm{train}} m_{\mathrm{lin}} - 1|$ up to $0.154$, affine-vs-pure output difference up to $0.018$ on training data), so the evaluated edit is a ridge approximation to the exact fold — recovers nearly the entire editable tangent subspace. We also evaluate an exact finite-step spherical-chord pre-inversion that accounts for curvature on the sphere when $\|\delta^\star\|$ is non-infinitesimal.

### Post-MLP RMSNorm Editing Results (16 Seeds, $d = 128$, $d_{\mathrm{mlp}} = 256$, $n_{\mathrm{train}} = 1536$, $\|u\|_{\mathrm{rms}} \approx 4.5$)

| Editing Arm | Held-Out $R^2$ | Edit Cosine | Counterfactual Logit-Flip Acc (%) | Sign Match (%) |
| :--- | :---: | :---: | :---: | :---: |
| Pre-norm ridge ceiling (no post-MLP norm) | 0.99989 | 0.99996 | 99.448 | 99.719 |
| Post-norm naive ridge write | **0.02955** | 0.99553 | **2.208** | 97.510 |
| **Post-norm tangent-space $J_{\mathrm{RMSNorm}}(u)^+$ pre-inversion** | **0.93822** | **0.98461** | **89.470** | **94.675** |
| **Post-norm finite-step spherical-chord pre-inversion** | **0.93788** | **0.98455** | **89.424** | **94.629** |
| Matched random orthogonal write null | $-2.23301$ | $-0.01007$ | 35.527 | 49.214 |
| **Purely radial target wall ($\delta^\star \parallel \hat u$)** | **$-0.60152$** | **$-0.00015$** | **0.070** | **50.140** |

Pre-inverting $J_{\mathrm{RMSNorm}}(u)^+$ lifts held-out $R^2$ from $0.02955$ to $0.93822$ ($+0.9087$) and counterfactual logit-flip transfer accuracy from $2.208\%$ to $89.470\%$ ($+87.26$ pp; all four paired sign-flip tests — tangent vs naive $R^2$, tangent vs naive flip accuracy, spherical chord vs naive $R^2$, and tangent vs random null $R^2$ — yield raw $p = 3.05 \times 10^{-5}$, Holm $p = 1.22 \times 10^{-4}$). Notice why naive ridge looks deceptive under scale-blind metrics: its sign match is $97.51\%$ and edit cosine is $0.9955$ even though its magnitude is crushed by $4.5\times$, leaving $R^2 = 0.0296$ and logit-flip accuracy at $2.21\%$.

**Honest boundary.** The pure-radial control confirms the exact geometric wall proved in `RmsNormTangent.lean`: no weight edit before a post-MLP RMSNorm can inject a purely radial target shift along $\hat u$ ($R^2 = -0.6015$, flip accuracy $0.07\%$, sign match at chance $50.14\%$). In $\mathbb{R}^{128}$, $127/128$ of generic directional energy lies in the tangent subspace $u^\perp$, which is why tangent pre-inversion succeeds for generic concept directions while remaining strictly obstructed on radial ones.

---

## 4. Experiment C — Exact Dekker / Gram Cayley–Menger Curvature and Multi-Lingual Surface Deconfounding

### C1. Eliminating the `float32` Heron Collinear Cliff

For three consecutive trajectory states $(p_0, p_1, p_2)$ with edge vectors $u = p_1 - p_0$ and $v = p_2 - p_1$, the Menger curvature satisfies the exact algebraic identity (`heron_algebraic_eq_four_gram`),
$$\kappa^2 = \frac{2(AB + BC + CA) - (A^2 + B^2 + C^2)}{A B C} = \frac{4\left(\|u\|_2^2 \|v\|_2^2 - \langle u, v \rangle^2\right)}{\|u\|_2^2 \|v\|_2^2 \|u + v\|_2^2},$$
where $A = \|u\|_2^2$, $B = \|v\|_2^2$, $C = \|u + v\|_2^2$. Computing the numerator from side lengths $(a, b, c)$ via Heron's formula $s(s-a)(s-b)(s-c)$ suffers catastrophic cancellation whenever the turning angle $\theta \lesssim 10^{-4}$ rad, producing false zeros or negative radicands (`NaN`). Evaluating the Gram determinant via Lagrange's non-negative sum of $2 \times 2$ minors (`lagrange_identity`) in Dekker double-double arithmetic eliminates cancellation completely.

Tested against an exact arbitrary-precision `fractions.Fraction` oracle over $2{,}000$ near-collinear dyadic-rational triples ($d = 16$, $500$ each at $\theta \in \{10^{-4}, 10^{-5}, 10^{-6}, 10^{-7}\}$ rad) plus $500$ well-conditioned controls ($\theta \approx 0.5$ rad):

| Regime | $N$ | `float32` Heron Failures | `float32` False Zeros | `float32` Neg-Radicand NaN | `float64` Heron Failures | Dekker / Gram Failures | Dekker Max Rel. Error | Exact Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Control ($\theta \approx 0.5$) | 500 | 0 | 0 | 0 | 0 | **0** | $4.88 \times 10^{-16}$ | — |
| Near-collinear $10^{-4}$ rad | 500 | 500 (100%) | 373 | 58 | 0 | **0** | $4.73 \times 10^{-13}$ | $2.44 \times 10^{-150}$ |
| Near-collinear $10^{-5}$ rad | 500 | 500 (100%) | 374 | 61 | 0 | **0** | $6.79 \times 10^{-12}$ | $2.44 \times 10^{-150}$ |
| Near-collinear $10^{-6}$ rad | 500 | 500 (100%) | 362 | 63 | 0 | **0** | $4.13 \times 10^{-11}$ | $2.44 \times 10^{-150}$ |
| Near-collinear $10^{-7}$ rad | 500 | 500 (100%) | 362 | 75 | **54** | **0** | $4.94 \times 10^{-10}$ | $2.44 \times 10^{-150}$ |
| **Pooled Near-Collinear** | **2,000** | **2,000 (100%)** | **1,471** | **257** | **54** | **0** | **$4.94 \times 10^{-10}$** | **$< 10^{-300}$** |

Discordant McNemar pair count on the pooled 2,000 near-collinear triples is $(2000, 0)$ (two-sided exact binomial $p = 2^{-1999} \approx 1.7 \times 10^{-602}$). Even `float64` Heron fails on $54/500$ triples at $\theta = 10^{-7}$ rad, whereas the Dekker Gram-minor evaluator maintains $0/2{,}000$ failures with maximum relative error $4.94 \times 10^{-10}$.

### C2. Zero-LLM Surface-Confounder & Partial-Correlation Audit on `MasterZhou/Reasoning-Flow` (`CC-BY-4.0`)

Across all $2{,}400$ natural-language sequences ($27{,}360$ steps, $30$ logical templates, $4$ languages $\{\text{de}, \text{en}, \text{ja}, \text{zh}\}$) in `MasterZhou/Reasoning-Flow` (`data.json` SHA-256 `fadecd6790abd2996000c09b740d918f5543d98d0ab863de73f51bb64dfe853a`):

- **$27{,}360 / 27{,}360$ steps ($100.0\%$)** carry explicit `[k]` step-index prefixes.
- **$1{,}228 / 2{,}400$ sequences ($51.17\%$, $5{,}732 / 27{,}360$ steps)** carry inline body `[j]` back-references aligned across languages.

Resampling pure character-length traces (with zero neural network involvement) onto a common 100-point grid and evaluating all $72{,}000$ cross-topic, cross-language same-logic pairs against all $2{,}088{,}000$ cross-topic, cross-language different-logic pairs via exact inclusion-exclusion over `(logic, topic, language)` cells (1,000-permutation null over logic template labels):

| Zero-LLM Surface Signal | Same-Logic $r$ (Cross-Topic/Lang) | Diff-Logic $r$ (Cross-Topic/Lang) | Separation $\Delta r$ | 1,000-Perm Null Max | Perm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw `char_len` | 0.76133 | 0.11404 | **+0.64729** | 0.00394 | $9.99 \times 10^{-4}$ |
| Stripped `char_len` (no `[k]` or back-refs) | 0.81895 | 0.12672 | **+0.69223** | 0.00379 | $9.99 \times 10^{-4}$ |
| Raw `|d2(char_len)|` | 0.60240 | 0.04302 | **+0.55938** | 0.00609 | $9.99 \times 10^{-4}$ |
| Stripped `|d2(char_len)|` | 0.63990 | 0.03906 | **+0.60084** | 0.00520 | $9.99 \times 10^{-4}$ |
| Bracket markup `delta_len` alone | 0.70218 | 0.47865 | **+0.22353** | 0.00298 | $9.99 \times 10^{-4}$ |
| Markup-only partial residual (orth. to stripped length + quadratic trend) | 0.23566 | 0.00276 | **+0.23290** | 0.00560 | $9.99 \times 10^{-4}$ |
| **Length- and trend-stripped partial `|d2|`** | **0.57240** | **0.03455** | **+0.53785** | **0.00565** | **$9.99 \times 10^{-4}$** |

Cross-language separation for raw `|d2(char_len)|` holds uniformly across every language pair: `de–en` $+0.5940$, `de–ja` $+0.5703$, `de–zh` $+0.5426$, `en–ja` $+0.5613$, `en–zh` $+0.5352$, `ja–zh` $+0.5528$ (and increases slightly to $+0.5888\text{..}+0.6237$ after stripping brackets). Simply stripping `[k]` tokens does not remove the benchmark confounder; template step-count and per-step clause-length cadence carry $+0.5379$ residual separation even after regressing out stripped character length and quadratic position trends. Any neural curvature or trajectory-invariance claim on this corpus therefore requires reporting partial correlations conditioned on token/character cadence and matched step-length permutations.

### C3. Verified Adjacent Operator Seams (`MasterZhou1` MIT Repositories)

Both repositories below were inspected directly at branch `main` (`0` open PRs on each) under their `MIT` licences with zero copied code:

1. **`MasterZhou1/posttrain-arithmetic` (`arXiv:2612.17722`, MIT; `arithmetic.py`, `strata.py`, `geometry.py`, `ties.py`, `opd_patches.py`):**
   - *Bare operators:* anchored linear checkpoint composition $\theta(a, b) = S_t + a u_t + b \Delta$ in `FP32 -> BF16`; exact four-stratum correctness decomposition $g = \sum_{s \in \{U_T, U_R, U_B, U_N\}} w_s r_s$; normalised coordinate effective support $P_{\mathrm{eff}} / N = (\sum \delta^2)^2 / (N \sum \delta^4)$; 90%-energy low-rank SVD projection and Rademacher sign-shuffle controls.
   - *Operator seam:* recipient-maturation sign reversal — where direct addition degrades mature recipients by $-6.2$ to $-15.1$ pp while scalar anchored averaging ($a = b = 0.5$) outperforms peer distillation by $3.0\text{--}7.9$ pp by sparing recipient-only items ($U_R$) — is the isotropic special case of our smooth Woodbury–Tikhonov consolidation resolvent $W_{\mathrm{WT}}(a, \gamma) = W(I - (1 - \gamma) a (H + a I)^{-1})$, which replaces uniform scalar damping with curvature-weighted protection along high-curvature directions of $H$.

2. **`MasterZhou1/verifier-susceptibility` (`arXiv:2612.10167`, MIT + upstream attribution footer; `probes.py`, `advantages.py`):**
   - *Bare operators:* group-relative advantage normalisation $a_i = (r_i - \mu) / (\sigma + \varepsilon)$ ($g = 4$, $\varepsilon = 10^{-4}$) with exact-zero advantage collapse on saturated groups; post-normalisation diagnostic interventions (`masked_exploit`, `restored_correct`); early-update dynamical rollout probe `cum_1_t` over the first 10 RL updates ($r_s = +0.75\text{..}+0.83$, AUROC $0.85\text{--}0.89$) contrasted against failing static fixed-checkpoint curvature ($\kappa$, $r_s = -0.02$) and one-step Adafactor probes ($r_s = -0.37$).
   - *Operator seam:* mirrors the surrogate-oracle dissociation boundary documented in this repository against a formal Lean verifier: behavioural SFT patches and static checkpoint metrics can mask latent weight-space instability that re-emerges immediately under live optimisation, arguing for dynamical early-update probes alongside curvature-protected consolidation.

---

## 5. Formal Verification — 35 Pure-`Init` Lean `4.36.0` Certificates

The Lean package under [`lean/`](lean/) builds strictly on Lean `4.36.0` `Init` with an explicit ordered-field interface [`PortalBraid/FieldQ.lean`](lean/PortalBraid/FieldQ.lean) (zero Mathlib, zero `sorry`, zero `axiom`, zero `omega`, zero `native_decide`). Every theorem in [`VerifyAxioms.lean`](lean/VerifyAxioms.lean) depends on zero axioms (`[]`, strictly satisfying $\subseteq \{\texttt{propext}\}$ with zero `Classical.choice`, zero `Quot.sound`, and zero `sorryAx`) and passes independent kernel checking with `leanchecker --fresh` (`RC=0` on both `PortalBraid` and `VerifyAxioms`).

| Module | Core Public Theorems | Formal Content |
| :--- | :---: | :--- |
| [`PortalBraid/FernCayley.lean`](lean/PortalBraid/FernCayley.lean) | 11 | `rmsNormalize_scale_invariant`, `fern_zero_homogeneous_anchor_invariant`, `dual_bank_half_measure_conservation`, `dual_bank_unscaled_strictly_inflates`, `orth_preserves_dot`, `orth_preserves_normSq`, `orth_iterated_normSq`, `skew_quadratic_form_zero`, `cayley_normSq_preservation`, `cayley_dot_preservation`, `cayley_one_plus_skew_injective` |
| [`PortalBraid/RidgeWoodbury.lean`](lean/PortalBraid/RidgeWoodbury.lean) | 9 | `rank1_intercept_fold_identity`, `woodbury_tikhonov_denom_pos`, `woodbury_tikhonov_eigenvalue_lower_bound`, `woodbury_tikhonov_sq_ceiling`, `woodbury_tikhonov_filter_sq_bound`, `woodbury_tikhonov_exact_peak`, `woodbury_tikhonov_strictly_damps_pinv`, `pinv_unbounded_above_any_bound`, `woodbury_scalar_resolvent_identity` |
| [`PortalBraid/RmsNormTangent.lean`](lean/PortalBraid/RmsNormTangent.lean) | 8 | `rmsnorm_tangent_annihilates_radial`, `rmsnorm_tangent_annihilates_radial_smul`, `rmsnorm_tangent_preserves_orthogonal`, `rmsnorm_tangent_output_orthogonal`, `rmsnorm_tangent_idempotent`, `rmsnorm_tangent_symmetric`, `rmsnorm_tangent_preinversion_exact`, `rmsnorm_tangent_normSq_eq_gram` |
| [`PortalBraid/CayleyMengerGram.lean`](lean/PortalBraid/CayleyMengerGram.lean) | 7 | `lagrange_identity`, `cayley_menger_gram_nonneg`, `cayley_menger_gram_zero_of_collinear`, `cayley_menger_gram_zero_imp_collinear`, `cayley_menger_collinear_iff`, `cayley_menger_pos_of_noncollinear`, `heron_algebraic_eq_four_gram` |

---

## 6. Independent Verification and Reproduction

- **One-command verification gate** (3-mode Python R4 parity `-I -B` / `-I -O -B` / `-I -B -W error`, 8 exact `fractions.Fraction` rational oracles, pure-stdlib inclusion-exclusion recomputation of Reasoning-Flow separation, Lean static & `VerifyAxioms` completeness checks, 22/22 source-mutation kill suite, `SHA256SUMS`, and optional Lean build + `leanchecker --fresh`):
  ```bash
  ./check.sh
  ```
- **Re-running the full numerical suite** (CPU-only, deterministic seeds, requires `numpy`, `scipy`, `scipy.optimize`):
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B exp_portal_braid.py
  ```
- **Independent zero-shared-code verifier & 22-mutant suite** (pure Python stdlib only; independently verifies all eight exact `Fraction` mathematical oracles, recomputes Experiment C2's full 2,400-sequence separation from raw surface features, checks all `SUMMARY.json` kill gates and Lean static/manifest invariants, and kills 22/22 source/artifact mutations; full numerical reproduction of Experiments A, B1, B2, and C1 is performed by running `exp_portal_braid.py` directly, which reproduces `SUMMARY.json` byte-for-byte across `-I -B`, `-I -O -B`, and `-I -B -W error` within a given numpy/scipy/BLAS environment; across environments the random-null values and `heron_f64_failures` count can shift (observed $54 \to 57$ on a clean rerun), so cross-environment byte identity awaits a pinned canonical environment from the authoring team):
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_portal_braid.py --run-mutations
  ```

---

## 7. Prior-Art Attribution and Licence Hygiene

All Python and Lean code in this directory is written cleanly from first principles under the MIT licence (see [`LICENSE`](LICENSE)). External references follow strict prior-art and licence boundaries:

| Resource | Upstream Licence | Handling in This Study |
| :--- | :---: | :--- |
| `MasterZhou/Reasoning-Flow` (`data.json`) | CC-BY-4.0 | Compact numerical character-length feature extract in `reasoning_flow_surface_features.json` with full CC-BY-4.0 attribution and upstream SHA-256 |
| `kongtou20070406/FERN-Looped-LM` | MIT | Cited analytically only; zero copied source |
| `kunwuz/ikey` | MIT | Cited analytically only; zero copied source |
| `KohsukeIde/next-token-diffs` | MIT | Cited analytically only; zero copied source |
| `MasterZhou1/posttrain-arithmetic` (`arXiv:2612.17722`) | MIT | Inspected (`main`, 0 open PRs) and cited analytically; zero copied source |
| `MasterZhou1/verifier-susceptibility` (`arXiv:2612.10167`) | MIT (+ upstream footer) | Inspected (`main`, 0 open PRs) and cited analytically; zero copied source |
| `rishabbala/Steering-Vector-Transfer` | None (`license=None`) | Strictly read-only analytical citation; zero copied source |
| `MasterZhou1/Reasoning-Flow` (code repo) | None (`license=None`) | Strictly read-only analytical citation; zero copied source |
| `hsjang0/soupfold` | None (`license=None`) | Strictly read-only analytical citation; zero copied source |
