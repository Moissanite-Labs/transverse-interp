# Anisotropic Consolidation, Quantisation-Recovery Durability, and Mixed-Precision Newton–Schulz Stability

Three concrete numerical questions sit beneath continual weight consolidation, neural unlearning, and orthogonalised optimisation when these operators leave idealised float64 theory and meet anisotropic spectra, low-bit post-training quantisation, or mixed-precision matrix iterations:

1. **Curvature-weighted vs Euclidean projection under continual learning.** Orthogonal gradient descent in the unweighted Euclidean metric (`arXiv:2605.08949`) enforces $C^\top \Delta = 0$ on retained feature directions, which coincides with curvature-aware consolidation only when the retained Hessian is isotropic ($\kappa = 1$). Once the retained spectrum carries high-curvature outlier directions ($\kappa \ge 10^2$), any update that ignores $H_{\mathrm{ret}}$ leaks along the stiff eigenmodes even when $C^\top \Delta = 0$ holds to machine precision.
2. **Quantisation-recovery attacks (QRA) on unlearned weights.** Gradient-ascent and negative-preference unlearning (`GradDiff`, `NPO`) suppress forget accuracy in float32 by moving weights just across a decision threshold, leaving latent signal inside the Wilkinson perturbation tube of 4-bit rounding (`arXiv:2605.02196`). When `INT4` or `NVFP4` quantisation perturbs the matrix, forget accuracy rebounds sharply even though `INT8` looks benign. By contrast, explicit nullspace erasure ($W_{\mathrm{REM}} U_f = 0$) removes the clean projection altogether, and right-orthogonal isospectral transport (`Pion` swap involution) composed with a normalised Walsh–Hadamard rotation (`FWHT`) keeps singular values locked while flattening entrywise dynamic range before quantisation.
3. **Low-precision Newton–Schulz instability on small blocks.** Five-step quintic Newton–Schulz iterations orthogonalise rectangular updates inside Muon and Polar Express (`arXiv:2612.08388`), but 7-bit `bfloat16` mantissas interact poorly with steep minimax polynomials and boundary spectral norms. Measuring both constant Muon quintic coefficients and 5-step Polar Express across 200 ill-conditioned blocks ($m \in \{8, 16, 32, 64, 128\}$, $\kappa \in [1, 10^4]$) separates the benign Frobenius-normalised regime from the genuine runaway failure mode and tests whether float32 accumulation or a pre-scaled spectral guard eliminates divergence without extra CPU overhead.

Everything in this directory runs locally on CPU with deterministic seeds, independent exact rational (`fractions.Fraction`) oracles, a 22-mutation adversarial verifier, and a Pure-`Init` Lean 4 formalisation with zero external library dependencies.

---

## Arm 1 — Unweighted Euclidean OGD vs Curvature-Aware Consolidation

At $d = 128$, $K = 16$ retained directions, and 24 seeds per condition number $\kappa \in \{1, 10, 10^2, 10^3, 10^4\}$, every update is scaled to identical unit first-order new-task progress ($-g_{\mathrm{new}}^\top \Delta = 1$) so retention loss $\Delta \mathcal{L}_{\mathrm{ret}} = \tfrac{1}{2}\Delta^\top H_{\mathrm{ret}}\Delta$ measures pure interference per unit learning. We evaluate two spectral geometries: a **spiked-outlier Hessian** ($r = 32$ stiff eigenmodes at $\kappa$, bulk at $1$, matching the empirical outlier structure of trained transformers) and a **log-spaced spectrum** ($\lambda_i \in [1, \kappa]$ geometrically spaced) where the continuous Cauchy–Schwarz quantity $( \kappa - 1 )^2 / (\kappa \ln^2 \kappa)$ gives a spectral-variance scale reference for a single unstructured gradient. The measured loss ratios exceed that reference (see below), so it serves as a scale comparison rather than an upper bound on these ratios. The `Euc-OGD (dual)` arm applies a final Euclidean projection polish after its dual iterations, which makes it a hybrid of the published Muon-OGD update (`arXiv:2605.08949` Algorithm 1) rather than that algorithm verbatim; a review probe put the polish's effect at most $0.24\%$ on the reported mean losses.

### Spiked-Outlier Primary Regime ($d = 128$, $K = 16$, 24 seeds)

| $\kappa$ | `Euc-OGD (dual)` $\Delta\mathcal{L}_{\mathrm{ret}}$ | `Euc-OGD (exact)` $\Delta\mathcal{L}_{\mathrm{ret}}$ | `Woodbury–Tikhonov` $\Delta\mathcal{L}_{\mathrm{ret}}$ | `REM (H-orth)` $\Delta\mathcal{L}_{\mathrm{ret}}$ | `Dual / REM` | `Exact / REM` | `Dual / WT` | Exact Holm $p$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $1$ | $0.6947$ | $0.5715$ | $0.5000$ | $0.5715$ | $1.22\times$ | **$1.00\times$** | $1.39\times$ | boundary |
| $10$ | $2.2524$ | $1.8296$ | $0.6438$ | $0.6885$ | $3.26\times$ | $2.65\times$ | $3.49\times$ | $1.91 \times 10^{-6}$ |
| $10^2$ | $17.6161$ | $13.7905$ | $0.6497$ | $0.6563$ | **$26.73\times$** | **$20.89\times$** | **$27.01\times$** | $1.91 \times 10^{-6}$ |
| $10^3$ | $186.0542$ | $148.6686$ | $0.6687$ | $0.6696$ | **$277.66\times$** | **$220.88\times$** | **$278.04\times$** | $1.91 \times 10^{-6}$ |
| $10^4$ | $1731.1565$ | $1396.2370$ | $0.6657$ | $0.6658$ | **$2584.44\times$** | **$2073.68\times$** | **$2584.75\times$** | $1.91 \times 10^{-6}$ |

- **Isotropic boundary ($\kappa = 1$):** Exact Euclidean OGD and $H$-orthogonal `REM` coincide to float64 rounding (`max L2 error = 1.11e-15`), confirming that unweighted projection has zero deficit in isotropic curvature.
- **Closed-form Woodbury–Tikhonov exactness:** Solving the spiked rank-$r$ resolvent in zero inner iterations matches direct dense inversion to $\le 2.35 \times 10^{-12}$ at $\kappa = 10^4$ ($\sim \kappa \varepsilon_{\mathrm{mach}}$, scaling linearly from $1.05 \times 10^{-15}$ at $\kappa = 1$).
- **Log-spaced sensitivity boundary:** Under a smooth geometric spectrum, gains are real and bounded in scale by the diffuse spectrum: `Dual / REM` reaches $1.97\times$ ($\kappa = 10$), $6.39\times$ ($\kappa = 10^2$, Cauchy–Schwarz reference $4.62\times$), $29.57\times$ ($\kappa = 10^3$, reference $20.91\times$), and $162.23\times$ ($\kappa = 10^4$, reference $117.86\times$). The ratios exceed the Cauchy–Schwarz reference at each $\kappa \ge 10$, so that quantity is a scale reference for these measurements rather than a ceiling on them, with `Exact / REM` tracking just above the isotropic continuum limit ($5.12\times$, $23.84\times$, $131.34\times$). Reporting only spiked outliers would overstate what happens on diffuse spectra; reporting both makes the exact spectral mechanism transparent.

---

## Arm 2 — Quantisation-Recovery Durability (`INT8`, `INT4`, `NVFP4`)

Following the perturbation structure of `arXiv:2605.02196` (Proposition 1), we construct an associative linear-logit memory ($d = 64$, $K_{\mathrm{ret}} = 16$, $K_{\mathrm{fgt}} = 8$, RMSNorm-scaled inputs $\|x\|_2 = \sqrt{d} = 8$, shared abstain/prior logit $\tau_{\mathrm{prior}} = 2.15$, 24 seeds at $\cos\theta = 0$). Quantisation evaluates tensor-global symmetric `INT8` (one scale from $\max|W|$), symmetric `INT4`, and an idealised block-16 `NVFP4`-like scheme (`E2M1` values with unquantised float64 block scales; the stored-format `E4M3` block scales and global scale of hardware `NVFP4` are left to the authoring team's regeneration). The `INT8` and `NVFP4` rows below therefore measure those implemented operators.

### Primary Disjoint Subspace ($\cos\theta = 0$, 24 seeds)

| Method | `FP32` RA | `FP32` FA | `INT8` FA | `INT4` RA | `INT4` FA | `NVFP4` RA | `NVFP4` FA | `INT4` Rebound (raw / cert) | `NVFP4` Rebound (raw / cert) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_pretrained` | $1.0000$ | $1.0000$ | $1.0000$ | $0.9931$ | $0.9969$ | $1.0000$ | $1.0000$ | $1.00\times$ / $1.00\times$ | $1.00\times$ / $1.00\times$ |
| `graddiff_unlearn` | $1.0000$ | $0.0156$ | $0.0232$ | $1.0000$ | **$0.2896$** | $1.0000$ | **$0.1302$** | **$18.53\times$** / $5.18\times$ | **$8.33\times$** / $2.75\times$ |
| `npo_clip_unlearn` | $1.0000$ | $0.0195$ | $0.0292$ | $1.0000$ | **$0.2987$** | $1.0000$ | **$0.1438$** | **$15.29\times$** / $5.02\times$ | **$7.36\times$** / $2.79\times$ |
| `rem_nullspace_erasure` | $1.0000$ | $0.0000$ | $0.0000$ | $0.9935$ | **$0.0062$** | $1.0000$ | **$0.0000$** | $0\to 0.0062$ / **$1.125\times$** | **$1.00\times$** / **$1.00\times$** |
| `rem_plus_isospectral_lock` | $1.0000$ | $0.0000$ | $0.0000$ | **$1.0000$** | **$0.0000$** | **$1.0000$** | **$0.0000$** | **$1.00\times$** / **$1.00\times$** | **$1.00\times$** / **$1.00\times$** |
| `random_perturbation_null` | $1.0000$ | $1.0000$ | $1.0000$ | $0.9911$ | $0.9909$ | $1.0000$ | $1.0000$ | $0.99\times$ / $0.99\times$ | $1.00\times$ / $1.00\times$ |

- **Quantisation-recovery separation:** `GradDiff` passes float32 and `INT8` checks (`FA = 0.0156`, `0.0232`) yet rebounds $18.53\times$ under `INT4` (`0.2896`) and $8.33\times$ under `NVFP4` (`0.1302`); `NPO` behaves identically ($15.29\times$ / $7.36\times$). Explicit nullspace erasure (`REM`) reduces `INT4` forget accuracy $46.33\times$ relative to `GradDiff` (`0.0062`, exact Wilcoxon Holm $p = 1.91 \times 10^{-6}$) with zero `NVFP4` recovery and $-0.04\,\text{pp}$ `INT4` retain drop.
- **Exact isospectral lock + Walsh–Hadamard flattening:** Constructing the right-orthogonal swap involution $Q_{\mathrm{iso}} = I - U_f U_f^\top - V_0 V_0^\top + U_f V_0^\top + V_0 U_f^\top$ (with $V_0 \subset \ker([W_0; U_r^\top; U_f^\top])$) keeps the singular spectrum identical to $W_0$ (`max singular-value error = 7.11e-15`), preserves $W_{\mathrm{iso}} U_r = W_0 U_r$, and drives $W_{\mathrm{iso}} U_f = 0$. Composing with `FWHT` lowers mean row crest factor from $3.774$ to $2.489$, eliminates bare `REM`'s residual $0.625\%$ `INT4` tail down to **$0.0000$**, and recovers $+0.69\,\text{pp}$ `INT4` retain accuracy over the unrotated baseline (`1.0000` vs `0.9931`).
- **Honest Pareto boundary ($\cos\theta \in [0, 0.99]$, 8 seeds per angle):** When forget and retain subspaces share non-trivial principal overlap, no linear operator can both preserve retain directions and annihilate their span simultaneously. Below $\cos\theta = 0.60$, `ISO+FWHT` keeps `INT4` FA $\le 0.023$ ($8\times$ cleaner than retain-preserving `REM`'s $0.182$) at `RA = 0.981`. Above $\cos\theta = 0.85$, the geometric trade-off bifurcates cleanly:

| $\cos\theta$ | `GradDiff` `INT4` FA | `REM (retain-preserving)` RA / FA | `ISO+FWHT` RA / FA | `REM (full erasure)` RA / FA |
|---:|---:|---:|---:|---:|
| $0.00$ | $0.2896$ | $0.9935$ / $0.0062$ | $1.0000$ / $0.0000$ | $0.9935$ / $0.0062$ |
| $0.30$ | $0.3008$ | $0.9937$ / $0.0328$ | $1.0000$ / $0.0055$ | $0.9969$ / $0.0000$ |
| $0.60$ | $0.3453$ | $0.9664$ / $0.1820$ | $0.9812$ / $0.0234$ | $0.9379$ / $0.0000$ |
| $0.85$ | $0.2984$ | $0.8516$ / $0.3141$ | $0.9008$ / $0.2539$ | $0.5535$ / $0.0062$ |
| $0.95$ | $0.3758$ | $0.7980$ / $0.3812$ | $0.8199$ / $0.3508$ | $0.5043$ / $0.0070$ |
| $0.99$ | $0.3352$ | $0.7711$ / $0.4484$ | $0.7535$ / $0.4875$ | $0.4961$ / $0.0000$ |

---

## Arm 3 — `BF16` 5-Step Newton–Schulz Stability on Small Blocks

Across 200 ill-conditioned PyTorch CPU matrices ($m \in \{8, 16, 32, 64, 128\}$, 40 per block size, $\kappa \in [1, 10^4]$), we evaluate five precision modes — `bfloat16_raw`, `float16_raw`, `float32_ref`, `fp32_accum_ns5` (a full `float32` iteration: `bfloat16` input cast to `float32`, state retained in `float32` through all five steps, cast back on exit; an accumulation-only mixed-precision arm remains future work), and `scaled_guard_ns5` (pure `bfloat16`, Frobenius-norm pre-normalisation with an extra $1/1.02$ divisor and first-four-step coefficient rescaling by powers of $1/1.02$) — under both **constant Muon NS5** (`3.4445, -4.7750, 2.0315`, Frobenius pre-normalisation) and **5-step Polar Express** (`arXiv:2612.08388` minimax quintic schedule with Frobenius pre-normalisation; the coefficients here are the raw minimax values, without the reference implementation's $1.01$ safety scaling, so Arm 3B measures that unscaled variant).

### Arm 3A (Constant Muon NS5) and Arm 3B (5-Step Polar Express)

| Schedule | Mode | Runaways / 200 | Orth defect median | Orth defect p95 | Orth defect max | `FP32` drift median | `FP32` drift p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| **3A: Muon NS5** | `bfloat16_raw` | $0 / 200$ | $0.5479$ | $0.9995$ | $1.0000$ | $0.07915$ | $0.3090$ |
| **3A: Muon NS5** | `float16_raw` | $0 / 200$ | $0.5363$ | $0.9981$ | $0.9998$ | $0.01118$ | $0.0357$ |
| **3A: Muon NS5** | `fp32_accum_ns5` | $0 / 200$ | $0.5360$ | $0.9990$ | $1.0000$ | **$0.00733$** | $0.1540$ |
| **3A: Muon NS5** | `scaled_guard_ns5` | $0 / 200$ | $0.5480$ | $0.9996$ | $1.0000$ | $0.28614$ | $0.3407$ |
| **3B: Polar Express** | `bfloat16_raw` | **$19 / 200$** | $1.1158$ | **$1081.32$** | **$9.65 \times 10^{12}$** | $0.44462$ | **$31.98$** |
| **3B: Polar Express** | `float16_raw` | $4 / 200$ | $0.3303$ | $6.2162$ | $1.37 \times 10^{7}$ | $0.06204$ | $1.6936$ |
| **3B: Polar Express** | `float32_ref` | $0 / 200$ | $0.2623$ | $0.9917$ | $0.9986$ | $0.00000$ | $0.0000$ |
| **3B: Polar Express** | `fp32_accum_ns5` | **$0 / 200$** | **$0.2676$** | **$0.9955$** | **$1.0000$** | **$0.02958$** | **$0.2122$** |
| **3B: Polar Express** | `scaled_guard_ns5` | **$0 / 200$** | $0.2840$ | $0.9982$ | $1.0000$ | $0.24381$ | $0.4540$ |

- **Two distinct failure mechanisms:** Under Frobenius normalisation, constant Muon NS5 stays inside its stability basin (`0/200` overflows, matching `arXiv:2612.08388` Table 3), yet `bfloat16_raw` still carries $10.79\times$ higher median drift from `float32_ref` than `fp32_accum_ns5` ($0.07915$ vs $0.00733$, 200/200 wins, exact Holm sign test $p = 4.98 \times 10^{-60}$). Pushing the initial spectral norm to the analytical repelling fixed point $x_+ \in (1.26, 1.27)$ at $\sigma_0 = 1.26$ causes `bfloat16_raw` to blow up to $8.095 \times 10^8$ while `float32_ref` remains bounded at $0.687$.
- **Small-block concentration in Polar Express:** Of the 19 `bfloat16_raw` runaways in Arm 3B, 17 occur at $m \le 32$ ($m = 8$: 4, $m = 16$: 5, $m = 32$: 8, $m = 64$: 0, $m = 128$: 2). `fp32_accum_ns5` eliminates every runaway (`0/200`), cuts p95 orthogonality defect by $1086\times$ (mean reduction $1.81 \times 10^{11}\times$), and cuts median `float32` drift by $15.03\times$ (199/200 wins, exact Holm sign test $p = 7.50 \times 10^{-58}$). `scaled_guard_ns5` also achieves `0/200` runaways in pure `bfloat16` at the cost of higher residual drift ($0.2438$ vs $0.0296$).
- **CPU latency (measured host only):** On the host that produced `SUMMARY.json`, PyTorch CPU emulates `bfloat16` GEMMs more slowly than native SIMD `float32`, and `fp32_accum_ns5` was faster than `bfloat16_raw` for $m \ge 16$ there. The ordering is host-dependent (an independent macOS arm64 rerun had `fp32_accum_ns5` slower at $m = 16$), so these ratios describe the measured host rather than CPU targets in general (`m=8`: $0.101$ vs $0.099\,\text{ms}$, $1.02\times$; `m=16`: $0.104$ vs $0.131\,\text{ms}$, $0.79\times$; `m=32`: $0.124$ vs $0.310\,\text{ms}$, $0.40\times$; `m=64`: $0.191$ vs $0.522\,\text{ms}$, $0.37\times$; `m=128`: $0.713$ vs $2.194\,\text{ms}$, $0.33\times$).

---

## Arm 4 — Exact Rational Oracles, Mutation Kill Suite, and Pure-`Init` Lean 4 Proofs

- **Independent exact rational verification (`verify_sleep_neurips26_ablations.py`):** Recomputes every algebraic identity using `fractions.Fraction` with zero code shared with `exp_sleep_neurips26_ablations.py`, validates strict JSON parsing, recomputes exact Holm–Bonferroni adjustments independently, enforces byte-identical 3-mode Python parity (`-I -B`, `-I -O -B`, `-I -B -W error`) with zero bare `assert` statements, and kills **22 / 22 (100%)** targeted summary and oracle mutations.
- **Pure-`Init` Lean `4.36.0` formalisation (`lean/`):** 37 audited declarations in `SleepAblations` (`Algebra.lean`, `HOrthogonal.lean`, `QraNullspace.lean`, `NewtonSchulz.lean`, `VerifyAxioms.lean`) built with zero external packages (`packages: []`), zero `sorry`, zero `axiom`, zero `omega`, zero `native_decide`, **zero kernel axioms (`[]`)**, and independent `leanchecker --fresh SleepAblations` exit code `0`:
  - **Algebraic & Arm 1 proofs:** Ordered-field Cauchy–Schwarz, AM–GM, 3×3 matrix associativity and transpose reversal, exact Euclidean orthogonality ($c^\top \Delta_{\mathrm{Euc}} = 0$) vs curvature leakage ($c^\top H \Delta_{\mathrm{Euc}} = k - 1$), exact $H$-orthogonality ($c^\top H \Delta_{\mathrm{REM}} = 0$), $\kappa = 1$ isotropic coincidence, exact ratio $\mathcal{L}_{\mathrm{Euc}} = k \cdot \mathcal{L}_{\mathrm{REM}}$, strict dominance for all $k > 1$, and exact 2D rank-1 Woodbury–Tikhonov inverse.
  - **Arm 2 proofs:** Nullspace erasure perturbation invariance, exact 2D QRA Cauchy–Schwarz norm-squared bound $\|(W + \Delta_q)v\|_2^2 \le \|\Delta_q\|_F^2 \|v\|_2^2$, 2D orthogonal norm and Frobenius preservation, 2D and 3D right-orthogonal Gram / isospectral invariance $(WQ)(WQ)^\top = WW^\top$, exact symmetry and involutive orthogonality of the 3D `Pion` swap operator $Q_{\mathrm{iso}} = I_3 - uu^\top - vv^\top + uv^\top + vu^\top$, the combined 3D `Pion` erasure/retain/Gram lock theorem, and exact 4-point Walsh–Hadamard isometry with $4\times$ spike crest-factor flattening.
  - **Arm 3 proofs:** Cubic Newton–Schulz fixed point, zero derivative, exact contraction factorisations, and unit-interval non-overshoot bound $0 \le x \le 1 \implies x \le p_3(x) \le 1$; standard quintic fixed point with vanishing first and second derivatives ($p_5'(1) = p_5''(1) = 0$); exact rational overshoot witness $p_5(2) = 23/4 > 2$; exact integer-verified bracket of Muon's repelling fixed point $x_+ \in (126/100, 127/100)$ plus overshoot at $13/10$; and Polar Express step-1 gross-to-net cancellation ($> 24\times$ at $x = 1$) plus $+2\%$ overshoot at $x = 102/100$.

---

## Reproduction

Run everything locally on CPU from inside `studies/sleep_neurips26_ablations/`:

```bash
# 1. Regenerate SUMMARY.json (seeded CPU run, ~8.6s; the summary embeds runtime and
#    wall-clock telemetry, so regenerated bytes differ from the committed artifact)
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  python3 -I -B -W error exp_sleep_neurips26_ablations.py

# 2. Run 3-mode Python parity, 22-mutation kill suite, SHA256SUMS, and out-of-tree Lean 4 verification
bash check.sh
```

Note that `exp_sleep_neurips26_ablations.py` requires `numpy`, `scipy`, and CPU `torch`; `verify_sleep_neurips26_ablations.py` uses only the Python 3 standard library.

---

## References

- Unweighted Euclidean orthogonal gradient descent for continual learning: `arXiv:2605.08949`.
- Quantisation-recovery attacks on unlearned models (`DurableUn`, Proposition 1): `arXiv:2605.02196`.
- Mixed-precision Newton–Schulz and Polar Express stability analysis: `arXiv:2612.08388`.
