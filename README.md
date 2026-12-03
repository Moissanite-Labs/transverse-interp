# Transverse Interp (`Moissanite-Labs/transverse-interp`)

**Transverse Defect Tomography & Geometric Interpretability: Pure-`Init` Lean 4.36.0 Neural DAG Proofs, Controlled Superposition & Grokking Benchmarks, Guarded Real-LLM Causal Showdowns, Cross-Family & Whitened-Procrustes Bridging, and Simplex Polymerization Experiments.**

This repository packages all **9/9 core verified interpretability research modules** from Moissanite Labs (**`906` Pure-`Init` Lean `4.36.0` declarations** across three formal libraries: `TransverseDAG` `191` + `GLGaugeTheory` `315` + `PolymerLean` `400`, alongside **6 empirical/GPU benchmark & tomography arms**). Every module ships with deterministic offline verification, adversarial tamper controls, and strict reproducibility receipts — reporting **both verified theoretical/empirical wins and honestly falsified hypotheses** side by side with zero waivers and zero spin.

---

## Executive Scorecard (Verified Wins vs. Falsified Hypotheses)

| Module | Scope | Verified Wins & Empirical Discoveries | Falsified Hypotheses & Failure Ceilings | Status |
| :--- | :--- | :--- | :--- | :---: |
| **[`theory-lean/`](theory-lean/)** *(Arm 1)* | Pure-`Init` Lean 4.36.0 DAG Core + `Decimal(96)` smooth/gated theory | **`191/191`** explicit Lean declarations live-audited (`packages=[]`, `0` Mathlib / `Classical.choice` / `sorryAx` / `bv_decide`); exact `Softplus`/`SiLU`/`GELU` 3rd-order depth separation & `SwiGLU`/`GeGLU` untied curl (`FD err <= 1e-26`); `6/6` gauge/boundary controls | Formal obstructions proved: `L=1` collapse, $\beta \to 0$ smooth washout, tied-block zero curl, clone-splitting blindness (`0th/1st/2nd` order), & `RMSNorm` Euler radial annihilation | **VERIFIED PASS** |
| **[`superposition-grokking/`](superposition-grokking/)** *(Arm 2)* | Superposition ($d \in \{8,16,32\}$, $m/d \in \{2..8\}$) vs. SAEs + Grokking ($p \in \{97,113\}$) | Breaks linear rank wall at $m/d \in \{2,4\}$ (`d=16,m=64`: `4.00x` at **`253x` fewer FLOPs** than oracle-$m,k$ `TopK SAE`; `d=32,m=64`: `1.99x` at **`238x` fewer FLOPs**); **`0.996` F1** on dense isotropic inputs where SAEs collapse to `0.000`; $L=2$ vs $L=3$ twin AUC `1.000` (ReLU) / `0.915` (SwiGLU); `0` FP on linear & noisy nulls | **Crowding ceiling:** collapses at high density (`d=32,m=256`: `0.68x` vs `TopK SAE` `7.72x`); **Smooth bounded-$R$ ceiling:** `F1=0.000` at $R=2$ on `GELU`/`SiLU`/`SwiGLU` where sparse `TopK SAE` wins (`0.883`); SwiGLU requires 3rd-order $\Delta^2 \nabla F$; grokking strict Welch+flatness is **PARTIAL (`13/24` strict, `19/24` sep-only)** | **VERIFIED PARTIAL** |
| **[`real-llm-tomography/`](real-llm-tomography/)** *(Arm 3)* | `7` guarded runs across `Inkling-2-Mini`, `Gemma-4-E2B-it`, `Qwen2.5-1.5B` Base/Instruct + quantized engines | **Observational separation PASS (`8/12`** strict AND vs BOTH `copy` & `shuffled`); **`Gemma-4-E2B` `20.4x` Henrici non-normality drop** across KV-sharing boundary (`L0..14` $\to$ `L15..34`, Holm `p=0.0020`); `Qwen2.5` Base$\to$Inst `loop_holonomy` (`cos=+0.664`, `p=0.0050`) & `d3_bending` (`cos=+0.780`, `p=0.0480`); `SiliQwen 2.0` BF16 parity (`r=0.948–0.975`); `Inkling` loop-pass IOI emergence (`+8.42` LD, `p=0.0030`) | **CAUSAL PAPER BAR FALSIFIED (`0` models cleared, `0` waivers):** **`EAP-IG` beats `TDT` on `9/9` native-model ablation AUC cells** (`0.884–0.945` vs `TDT_hyb` `0.792–0.936` & `TDT_pure` `0.623–0.919`); `EAP`/`HVP-AtP` dominate steering (`41.7–81.2%` vs `TDT_obl` `0–2.1%`); `SiliGemma V2` copy-contaminated; `Inkling` pass-4 Riccati globally non-specific *(see sealed `tr_eap` confound catch in [`cross-family-stitching/`](cross-family-stitching/) below)* | **HONEST NEGATIVE (CAUSAL)** |
| **[`platos-key-base-instruct/`](platos-key-base-instruct/)** *(Arm 3B)* | `Qwen2.5-1.5B` Base $\leftrightarrow$ Instruct geometric bridge & zero-shot grafting | **Two sharp empirical discoveries:** (1) **`mKNN(k=10)` strongly anti-correlates with functional counterfactual swap** across depth (`base->inst` $\rho_s = -0.7253$, `p_blk=0.0335`, `p_circ=0.0357`; `inst->base` $\rho_s = -0.6825$, `p_blk=0.0225`); (2) **Prefix-KV dominance:** last-token-only grafting gives `0.0%` self-swap across `L0..L19` while deep layers (`L22..L27`) recover `56.2–59.4%` | **Bridge & curl-tracking hypotheses FALSIFIED:** neither Procrustes `sR` (`R^2=0.944`) nor Oblique `P_obl` (`R^2=0.947`, which degenerated to `k_eff == m_eff` subspace Ridge on `56/56` fits) beat `Identity` (`R^2=0.962/0.966`) on shared-init weights; autocorrelation-adjusted inference (`ac1=0.964`, `n_eff=0.51`) fails; `0` curl/D3 predictors track bridge gaps; `l_val*` (`L13`/`L5`) gets `0.0%` factual swap | **HONEST NEGATIVE + 2 DISCOVERIES** |
| **[`cross-family-stitching/`](cross-family-stitching/)** *(Arm 3C)* | Nested 4-fold inner-CV curl steering (`Qwen2.5` Base/Inst, `Gemma-4-E2B`) + zero-shared-init `Gemma-4-E2B` $\leftrightarrow$ `Qwen2.5-1.5B` bridging | **`tr_eap` confound isolated + cross-family geometry & full-prefix unlock:** (1) Removing `tr_eap` drops gradient-free `tdt_skew_curl` to `0.0–8.3%` while `EAP` clears `3` cells (`Holm p=0.0045`, max `util_cap KL=0.1498`); (2) Cross-family `sR` drops (`R^2=0.1956/0.1938`) vs `W_lin` (`0.9292/0.6630`) & strict `k<m` `P_obl` (`0.8800/0.5086`, `+80.22%/+34.49%` NMSE red, `HAC p=0.0000`); (3) Full-prefix Qwen self-swap reaches **`100.0%`** (vs `3.1%` LT); `Q->G` `d13` `W_lin` reaches `KL=0.1678 / 93.0%` Top-1 (`P_obl` mid KL red `+66.07%`, `p=0.0010`) | **HONEST NEGATIVE ON CURL & CROSS-FAMILY CAUSAL/TRACKING GATES:** `0` gradient-free curl cells beat baselines; `sR` misses `0.25` mid-depth floor & `LayerPerm` (`0.1787/0.1781`); `G->Q` `d19` nulls reach `46.9–53.1%` FP swap & `Q->G` `d13` counterfactual swap is `0.0%` (`1.6%` Gemma self-swap); `0/20` `D_skew`/`D3` tracking predictors pass; `mKNN` anti-correlation ($\rho_s = -0.479 / -0.397$) is non-significant on `circ_shift` (`p=0.1071/0.2500`, CIs straddle `0`) | **HONEST NEGATIVE (SEALED)** |
| **[`whitened-platos-key/`](whitened-platos-key/)** *(Arm 3D)* | Whitened/ZCA Procrustes (`W_white`, `W_unit`, `W_sub`) & readout-weighted alignment across `Qwen2.5-1.5B`, `Gemma-4-E2B`, & `Inkling-2-Mini` (`24` depths, `6` ordered pairs, `596` 3-way aligned prompts) | **Causal FP lift `6/6` (`G2_CAUSAL_GRAFT_AND_MKNN` PASS) & `90.2%` mean (`92.7%` unit) NMSE gap closure:** `W_white` slashes live full-prefix grafting KL vs. `sR` across **all `6/6` pairs** (`+17.8%` to `+78.8%`, all Holm `p=0.0030`, best FP Top-1 `90.6%–100.0%` on Gemma-4/Inkling recipients); closes **`95.9–99.4%`** NMSE gap on `Gemma4<->Qwen` & `Inkling<->Qwen` (unit `W_unit` `99.2–99.8%`); diagnoses Qwen extreme anisotropy (`kappa_64=950,829`, Top-1 `92.02%`, PR `3.02`) & raw `mKNN` failure (`6/6`) | **STRICT GEOMETRY NULL-SEPARATION & ALIGNMENT-PREDICTOR GATES FAIL:** `W_white` fails strict `block_ci95_lo > 0` / Holm `p < 0.01` vs. `layer_perm_white_null` (`0.901/0.904` on `->Qwen`) on `4/6` pairs; `Inkling<->Gemma4` closure (`79.9%`/`69.8%`) misses `80%` floor (`unit` `83.2%`/`75.1%`); `0` candidate alignment metrics clear `G3` (`cka_readout_pullback` reaches `+0.381`/`+0.409` & flips neg `mKNN`, failing `rho>=0.45` + Holm/HAC) | **HONEST NEGATIVE (`G2` + `G4` PASS)** |
| **[`simplex-polymer/`](simplex-polymer/)** *(Arm 3E)* | Clean-room Simplex polymerization across `7` model configs (`Qwen2.5-1.5B` Base/Inst, `SiliQwen 2.0`, `Gemma-4-E2B-it`, `SiliGemma V2`, `Gemma-4 Had.16.3`, `Inkling-2-Mini`; `E1`, `E2`, `E4`) | **`c->r` `3/3` + live `2x2` sheet transfer (`1a` PASS) + `Had.16.3` `2.04x` lower `c->r` peak drop:** `W_white` closes `0.7676` mean 6-pair `GL(d)` gap (`beats_nulls=6/6`), shifts `4/4` live GPU pairs (Holm `p=0.0020`), cuts `LT+none->rd_all` conflict `3/4` (`99.9%/92.1%/94.4%`, `G->Q 43.3%`), & passes strict-AND `partial=4/4`; ReLU `E2a` confirms `4.50x` SAE dead-zone MSE spike (`b_dec` collapse) vs `TDT` `F1=0.9412` (`402.7x` fewer FLOPs); exact Gemma-4 `512.0` RoPE (`max_err=5.96e-8`) shows `Had.16.3` beats `SiliGemma V2 Block-H4` (`peak_drop=0.0430` vs `0.0878`, `r=0.9077` vs `0.8824`, `r_sub_ov=0.7935` vs `0.7714`); `SiliQwen 2.0` preserves `P8` (`warp=0.0931`, `c->r r=0.9976`); clean-room `M*` recovers `R^2=0.9998` | **HONEST PARTIAL / OBSTRUCTION (`overall_pass=False`, `G4` PASS / `G1..G3` FAIL):** Label-free `D3`/`comm` localization hits only `1/3` (`qwen_base@L19`); real-LLM `qwen_base` smooth tSVD rises `1.0992`; Gemma-4 has `n=0` active hex harmonics (`c->r` fallback `delta=+0.0893, p=0.0005 < 0.10`); Gemma-4 wrapped-prose Henrici ratio is `0.57x` (`p=0.9945`, `rho=0.0866`), `P_obl p=0.7611`, & commensurate live `P(\n)` helper ablation at `l_cross` clears `0/3` | **HONEST PARTIAL (`1_nv` + `1a` + `G4` PASS)** |
| **[`gl-gauge-theory/`](gl-gauge-theory/)** *(Arm 4)* | Pure-`Init` Lean 4.36.0 `GL(d)` Gauge, Hankel Rank, & Kronecker Spectral Theory + exact-`Fraction` verifier | **`315/315`** explicit Lean declarations (`220` theorems) live-audited (`packages=[]`, `185 []`, `23 [propext]`, `1 [Quot.sound]`, `106 [propext, Quot.sound]`; `657/657` full-env `Lean.collectAxioms`, `0` `Classical.choice`/`sorryAx`); quantitative scaled `O(d)` Procrustes lower bound vs. whitened recovery & `qField` isotropic 1-NN (`mKNN`) inversion witness; constructive Vandermonde/periodic/direct-sum Hankel lower bounds (`4+8=12`); arbitrary-dimension Walsh–Hadamard & Kronecker `Fourier x Walsh` PMI diagonalization; `4/4` exact-`Q` oracles & `27/27` tamper controls | Strict finite-dimensional algebraic scope over `OrderedCharZeroField`/`QRat`; repeated-node sharpness boundary (`rank <= 1`, exact rank `1` when `m >= 1` and total weight `!= 0`, including `lam = 0`); SVD factors are hypotheses in the Procrustes lift; zero empirical LLM benchmark claims inside the formal package | **VERIFIED PASS** |
| **[`polymer-lean/`](polymer-lean/)** *(Polymer Pack)* | Pure-`Init` Lean 4.36.0 Belief-Simplex, Affine-Bias SAE, Prefix-KV Bypass, & Periodic Quantization Warp + exact-`Fraction` verifier | **`400/400`** explicit Lean declarations (`266` theorems) live-audited (`packages=[]`, `278 []`, `36 [propext]`, `2 [Quot.sound]`, `84 [propext, Quot.sound]`; `640/640` full-env `Lean.collectAxioms`, `18/18` live kernel-pinned milestone types, `0` `Classical.choice`/`sorryAx`); non-ergodic belief-simplex regrouping (`-275/168`), ReLU/TopK dead-zone variance floor & bimodal splitting, selective prefix-KV patching `iff` & `rd_all` vs. readout-aligned `FP` cancellation, `P=2/4/8` (`F[sqrt(2)]`) Parseval, `Block-H4`/`Sylvester H_16` invariance, `P=8 -> P=4/2` leakage & `100x` outlier amplification; `4/4` R5 sci & `28/28` tamper controls | Strict finite-dimensional algebraic/rational scope over `OrderedCharZeroField`/`QRat`/`ExtSqrt2`; coupled cross-block leak breaks face invariance (`1/4`), nonzero firing avoids `b_dec` collapse, partial-anchor masks fail bypass kill (`rd_last=1/2`, `rd_older=1`), and outlier protection eliminates `100x -> 1x` amplification; zero empirical LLM claims inside the formal package | **VERIFIED PASS** |

> [!IMPORTANT]
> **Sealed Steering Confound Resolution ([`cross-family-stitching/`](cross-family-stitching/), Part C1):**
> In Arm 3 (`real-llm-tomography/`), `TDT_skew` appeared to reach `54.2%` IOI steering flips on `Qwen2.5-1.5B` Base and Instruct (still trailing `EAP` `62.5–81.2%`). Our now-sealed nested 4-fold inner-CV follow-up (**[`cross-family-stitching/`](cross-family-stitching/)**, zero test-fold selection, max applied `util_cap KL = 0.1498 <= 0.15`, `Gemma-4-E2B` true `sliding_window=512` mask enforced) confirmed that this `54.2%` figure was a **train-split `tr_eap` anchor-selection confound**: `tdt_skew_arm3` (anchored on `[tr_diff, tr_eap]`) reproduces `56.2%` / `49.0%` on `Qwen2.5-1.5B` Base/Instruct IOI, whereas removing the `tr_eap` anchor drops strictly gradient-free **`tdt_skew_curl`** to **`0.0–8.3%`** (`tdt_skew_unsup`: `0.0–5.2%`), indistinguishable from `Sym-J^TJ` (`0.0–7.3%`), `CAA` (`0.0–9.4%`), and `RandOrth` (`0.0–6.2%`), while `EAP` clears `3` non-vacuity cells (`qwen_base/ioi` `71.9%`, `qwen_inst/ioi` `56.2%`, `qwen_inst/induction` `17.7%`, all Holm `p = 0.0045`). Do not cite Arm 3's `54.2%` `TDT_skew` flip rate as a gradient-free curl win.

---

## 1. Formal Neural DAG Theory & Pure-`Init` Lean 4.36.0 Core (`theory-lean/`)

- **Zero External Dependencies:** `leanprover/lean4:v4.36.0`, `"packages": []` in [`lake-manifest.json`](theory-lean/lean/lake-manifest.json).
- **Complete Live Axiom Audit ([`VerifyAxioms.lean`](theory-lean/lean/VerifyAxioms.lean)):** `191 / 191` explicit source declarations (`structure`, `inductive`, `def`, `abbrev`, `theorem`) checked via isolated `/tmp` `lake build` + `#print axioms`: **`151` zero-axiom**, **`6` `propext`-only**, **`34` `propext + Quot.sound`**, **`0` `Classical.choice`**, **`0` `sorryAx`**, **`0` `ofReduceBool`/`trustCompiler`**.
- **Modules:**
  1. [`FieldQ.lean`](theory-lean/lean/TransverseDAG/FieldQ.lean) — Constructive `OrderedCharZeroField`, quotient rationals `QRat`, and pure-`Init` `Fin n` inner-product algebra.
  2. [`DirectedDAGCumulant.lean`](theory-lean/lean/TransverseDAG/DirectedDAGCumulant.lean) — Parametric finite-`List` and arbitrary-depth/width series-parallel DAG (`SPNeuralDAG`) cumulant $\kappa_2$ sign laws (`series <= 0`, `parallel >= 0`), clone-splitting invariance, and acyclic `FiniteDAG` `(-1, 0, +1)` witness triple.
  3. [`BilinearCurl.lean`](theory-lean/lean/TransverseDAG/BilinearCurl.lean) — Arbitrary-dimension antisymmetric Jacobian curl `jacCurl`, tied/scalar-potential zero-curl theorem, exact algebraic directional derivative and curl identity for bilinear gated blocks, collinearity collapse, hyperplane non-vanishing sufficiency, exact 2nd-difference cross-Hessian, and 3D rational witness.
  4. [`GaugeObstructions.lean`](theory-lean/lean/TransverseDAG/GaugeObstructions.lean) — Exact 0th/1st/2nd-order clone-splitting blindness, `SwiGLU` value-vs-down gauge invariance vs. nonlinear gate symmetry breaking, projective/`RMSNorm` radial invariance, and Euler radial annihilation.
- **High-Precision Analytic Verification (`Decimal(96)`):**
  - `Softplus_beta` homotopy on `L2_w8` vs. `L3_4_4` twins: `4.124e+14x` depth separation at $\delta = 10^{-6}$, transfer function $\Phi_{\mathrm{SP}}(\eta)$ half-crossover $\eta_{1/2} = 1.052921$ (FD max error `9.77e-62`).
  - Direct smooth activations (`Softplus`, `SiLU`, `GELU` at $\beta=1$): adversarial 1st+2nd-order matched `L2_adv` satisfies $\|D^3(0)\| \le 6.44 \times 10^{-76}$ while `L3_4_4` yields `6.53` / `26.11` / `66.48`.
  - Multiplicatively gated `SwiGLU` & `GeGLU`: 0th/1st/2nd-order matched parallel-vs-serial twins separate cleanly at 3rd order ($\|D^3\| = 4.0118$, untied curl $\|D_{\mathrm{skew}}^{\mathrm{tan}}\|_F = 1.7694 / 2.0229$, surviving at $\beta = 10^{-6}$).

---

## 2. Superposition Past the Rank Wall & Grokking Tomography (`superposition-grokking/`)

### 2A. Superposition Recovery ($m > d$, ReLU, 5 Held-Out Seeds)

| Config `(d, m, m/d)` | `TDT 2nd-Order` F1 / $m_{\mathrm{rec}}/d$ / FLOPs | `TopK SAE` (Oracle $m,k$) F1 / $m_{\mathrm{rec}}/d$ / FLOPs | `L1 SAE` F1 | `Fourier-Stein` F1 | `1st-Ord J^TJ` / `OLS` / `PCA` F1 | Regime Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `(8, 24, 3x)` | **`0.996`** / `3.00x` / `2.26e6` | `0.883` / `2.65x` / `6.19e8` | `0.075` | `0.422` | `0.000` / `0.000` / `0.000` | **TDT wins (`274x` fewer FLOPs)** |
| `(16, 32, 2x)` | **`1.000`** / `2.00x` / `8.45e6` | `0.925` / `1.85x` / `2.23e9` | `0.894` | `0.414` | `0.000` / `0.000` / `0.000` | **TDT wins (`264x` fewer FLOPs)** |
| `(16, 64, 4x)` | **`0.992`** / `4.00x` / `2.38e7` | `0.922` / `3.69x` / `6.02e9` | `0.025` | `0.251` | `0.000` / `0.000` / `0.000` | **TDT wins (`253x` fewer FLOPs)** |
| `(16, 128, 8x)` | `0.548` / `3.05x` / `5.72e7` | **`0.898`** / **`7.19x`** / `1.60e10` | `0.000` | `0.084` | `0.000` / `0.000` / `0.000` | **TopK SAE wins (crowding)** |
| `(32, 64, 2x)` | **`0.995`** / `1.99x` / `6.12e7` | `0.922` / `1.84x` / `1.46e10` | `0.941` | `0.256` | `0.000` / `0.000` / `0.000` | **TDT wins (`238x` fewer FLOPs)** |
| `(32, 128, 4x)` | `0.672` / `2.04x` / `1.28e8` | **`0.938`** / **`3.75x`** / `3.36e10` | `0.312` | `0.087` | `0.000` / `0.000` / `0.000` | **TopK SAE wins (crowding)** |
| `(32, 256, 8x)` | `0.155` / `0.68x` / `2.65e8` | **`0.965`** / **`7.72x`** / `7.33e10` | `0.000` | `0.015` | `0.000` / `0.000` / `0.000` | **TopK SAE wins (TDT collapses)** |
| Dense $h \sim \mathcal{N}(0,I_8)$ | **`0.996`** / `3.00x` | `0.000` | `0.000` | `0.422` | `0.000` (PCA) | **TDT wins (SAEs collapse)** |
| Smooth $R=2$ (`GELU`/`SiLU`/`SwiGLU`) | `0.000` | **`0.883`** | `0.075` | `0.000–0.127` | `0.000` | **TopK SAE wins (washout)** |

- **OLS-Gain-Matched $L=2$ vs. $L=3$ Twins (10 pairs each):** Transverse bending ROC-AUC = **`1.000`** (`LOO=0.950`, ReLU), **`0.915`** (`LOO=0.800`, SwiGLU), **`0.670`** (`LOO=0.700`, GELU) vs. linear probe at chance (`0.500–0.580`).
- **Linear & Noisy Gaussian Nulls:** **`0`** false-positive ridges across all `5` seeds.

### 2B. Grokking Phase-Transition Tomography ($p \in \{97, 113\}$, 3 Seeds, 3 Controls)

- All 4 `(arch, act)` grokking models generalize cleanly (`val acc = 0.969–1.000`) while all 12 control runs (`random_label`, `zero_wd`, `frozen_parallel`) fail to grok (`val acc <= 0.011`).
- Strict two-sample Welch + sign-consistency + control-flatness (`|Delta_ctrl| <= 0.33 |Delta_grok|`, zero OR clauses) passes **`13/24` strict clauses** (`kappa_2`: `4/12`, `skew_tok`: `9/12`; separation-only without flatness: **`19/24`**). Specifically, `tx113_gelu` passes `3/3` controls on both `kappa2_block` and `skew_tok` (and `henrici_res`), whereas `frozen_parallel` violates neuron-norm $\kappa_2$ flatness on `mlp97`.

---

## 3. Real-LLM Tomography & Head-to-Head Causal Showdown (`real-llm-tomography/`)

### 3.1 Component Ablation Faithfulness AUC (`[0, 1]`, Native Full-Whitebox Models)

`EAP-IG` wins **`9 / 9`** native-model cells over both `TDT_hyb` (EAP + transverse reweighting) and strictly gradient-free `TDT_pure`:

| Model | Task | `TDT_hyb` | `TDT_pure` | `EAP` | **`EAP-IG`** | `HVP-AtP` | `Sym-J^TJ` | `Mag` | `Random` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gemma-4-E2B-it` | `ioi` | `0.9269` | `0.9189` | `0.9254` | **`0.9311`** | `0.8955` | `0.9221` | `0.9128` | `0.8408` |
| `Gemma-4-E2B-it` | `induction` | `0.7915` | `0.6793` | `0.7837` | **`0.8839`** | `0.7690` | `0.4691` | `0.5291` | `0.6313` |
| `Gemma-4-E2B-it` | `factual` | `0.9199` | `0.8365` | `0.9201` | **`0.9293`** | `0.9008` | `0.7806` | `0.8354` | `0.7884` |
| `Qwen2.5-1.5B Base` | `ioi` | `0.8896` | `0.7630` | `0.8970` | `0.9404` | `0.8567` | **`0.9451`** | `0.8587` | `0.7686` |
| `Qwen2.5-1.5B Base` | `induction` | `0.9291` | `0.6230` | `0.8955` | `0.9440` | `0.9375` | **`0.9448`** | `0.7986` | `0.7653` |
| `Qwen2.5-1.5B Base` | `factual` | `0.9342` | `0.7559` | `0.9355` | **`0.9446`** | `0.9444` | `0.9440` | `0.8786` | `0.7842` |
| `Qwen2.5-1.5B-Inst` | `ioi` | `0.8988` | `0.7231` | `0.8963` | **`0.9452`** | `0.9014` | **`0.9452`** | `0.8697` | `0.7827` |
| `Qwen2.5-1.5B-Inst` | `induction` | `0.9171` | `0.6354` | `0.9002` | **`0.9452`** | `0.9263` | `0.9446` | `0.7977` | `0.7819` |
| `Qwen2.5-1.5B-Inst` | `factual` | `0.9355` | `0.7494` | `0.9373` | `0.9454` | **`0.9455`** | `0.9448` | `0.8763` | `0.7830` |

### 3.2 Verified Observational & Architectural Signals (Alongside Honest Localization Limits)

- **Observational Separation:** `8/12` model-task cells separate from **both** `copy` and `shuffled` nulls (`|d| >= 0.8`, Holm `p < 0.01`); `Gemma-4-E2B` clears `3/3` tasks (`gate_up_comm`, `loop_holonomy`, `attn_mlp_lie`).
- **Gemma-4 KV-Sharing Transition:** Across `L0..14` vs. `L15..34` on IOI, Henrici non-normality drops **`20.4x`** (`0.4240` $\to$ `0.0208`, layer-perm Holm `p = 0.0020`) and skew ratio drops `0.4131` $\to$ `0.0804` (`p = 0.0020`).
- **Qwen2.5 Base vs. Instruct & `SiliQwen 2.0` (`.slqw`):** Post-training shift localizes in `loop_holonomy` (`cos = +0.6640`, Holm `p = 0.0050`) and `d3_bending` (`cos = +0.7803`, Holm `p = 0.0480`); `SiliQwen 2.0` preserves Instruct logit-diff correlation (`r = 0.9474–0.9753`).
- **Inkling-2-Mini Loop-Pass Emergence:** Pass `1 -> 3` IOI logit-diff jumps **`+8.42`** (Holm `p = 0.0030` vs. `copy` `+0.01`), while pass-4 Riccati V2 damping is globally active on `copy` (`d_rho34 = -0.0561`, `p = 0.0010`).

---

## 4. Base $\leftrightarrow$ Instruct Geometric Bridge & "Plato's Key" (`platos-key-base-instruct/`)

Testing Orthogonal Procrustes (`sR`), Ridge (`W_lin`), and Oblique Biorthogonal Spectral+Skew (`P_obl`) bridges across all `28` layers of `Qwen2.5-1.5B` Base $\leftrightarrow$ Instruct (`H = 1536`) yielded **three rigorous negative results** and **two sharp discoveries**:

| Direction | `Identity` $R^2$ | `Procrustes (sR)` $R^2$ | `Ridge (W_lin)` $R^2$ | `Oblique (P_obl)` $R^2$ | `mKNN(k=10)` Peak (Swap) | Functional Swap Peak (`sR`/`P_obl`) | `mKNN` vs. Swap $\rho_s$ (`p_blk` / `p_circ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | **`0.9618`** | `0.9444` | `0.9447` | `0.9475` *(56/56 `k=m`)* | `L1`: `0.9656` (`0.0%`) | `L24`: **`53.1%` / `53.1%`** | **`-0.7253`** (`0.0335` / `0.0357`) |
| `inst_to_base` | **`0.9656`** | `0.9441` | `0.9407` | `0.9463` *(56/56 `k=m`)* | `L1`: `0.9656` (`0.0%`) | `L26`: **`56.2%` / `56.2%`** | **`-0.6825`** (`0.0225` / `0.1071`) |

1. **Why Oblique Failed Here:** On shared-initialization Base $\leftrightarrow$ Instruct weights, `Identity` already explains `96.2–96.6%` of variance, `56/56` `P_obl` fits selected `rank_k_eff == m_eff` (collapsing to full-rank PCA-subspace Ridge rather than a strict `k < m` oblique projector), and strong depth autocorrelation (`ac1 = 0.964`, `n_eff = 0.51`) invalidates naive i.i.d. layer-wise tests.
2. **Discovery 1 — `mKNN` Anti-Correlates with Causal Graftability:** Nearest-neighbor similarity (`mKNN`) peaks in early lexical layers (`L1 = 0.9656`) where counterfactual swap is `0.0%`, and declines precisely where functional task representations become graftable (`L24–L26`: `53.1–56.2%` factual swap).
3. **Discovery 2 — Prefix-KV Dominance:** Replacing only the final token (`last_pos`) leaves recipient prefix KV intact above layer $l$, causing recipient attention to overwrite counterfactual edits across `L0..L19` (`0.0%` self-swap), whereas `L22..L27` recover `56.2–59.4%` factual self-swap.

---

## 5. Pure-`Init` Lean 4.36.0 `GL(d)` Gauge, Hankel Rank, & Kronecker Spectral Theory (`gl-gauge-theory/`)

- **Zero External Dependencies:** `leanprover/lean4:v4.36.0`, `"packages": []` in [`lake-manifest.json`](gl-gauge-theory/lean/lake-manifest.json) (Apache-2.0, see [`gl-gauge-theory/LICENSE`](gl-gauge-theory/LICENSE)).
- **Complete Live Axiom Audit ([`VerifyAxioms.lean`](gl-gauge-theory/lean/VerifyAxioms.lean)):** `315 / 315` explicit source declarations (`220` theorems, `44` core theorems) live-checked via isolated `/tmp` `lake build` + `#print axioms` + full compiled-environment `Lean.collectAxioms` (`657/657` constants, `0` unaudited, `0` forbidden): **`185` zero-axiom**, **`23` `propext`-only**, **`1` `Quot.sound`-only**, **`106` `propext + Quot.sound`**, **`0` `Classical.choice`**, **`0` `sorryAx`**, **`0` `ofReduceBool`/`trustCompiler`**.
- **Modules:**
  1. [`FieldQ.lean`](gl-gauge-theory/lean/GLGaugeTheory/FieldQ.lean) (`169` decls, `127` theorems) — Constructive `OrderedCharZeroField`, zero-choice `QRat := Quot QFrac.eqv`, `finSum`, inner products, and `Mat F m n` orthogonal Frobenius invariance.
  2. [`BilinearGLGaugeObstruction.lean`](gl-gauge-theory/lean/GLGaugeTheory/BilinearGLGaugeObstruction.lean) (`37` decls, `22` theorems) — Exact `GL(d)` dual/left readout invariance `(W A)(W' A^{-T})^T = W W'^T`, Gram PSD vs. indefinite sign-flip obstruction, diagonal balance collapse to `O(d)`, arbitrary-dimension unscaled and scaled `O(d)` Procrustes lower bounds (`2 ||s R - A||_F^2 >= (sigma_p - sigma_q)^2`) lifted to SVD gauges vs. zero-error oblique/whitened quotient recovery, and parametric + concrete `qField` isotropic 1-NN inversion (`mKNN` mechanism witness) vs. readout-pullback sensitivity separation.
  3. [`HankelRankLowerBound.lean`](gl-gauge-theory/lean/GLGaugeTheory/HankelRankLowerBound.lean) (`40` decls, `26` theorems) — Constructive zero-choice rank-nullity left-kernel theorem, factor dimension lower bound (`m <= d`), Vandermonde/exponential Hankel lower bound vs. repeated-node `rank <= 1` sharpness boundary, periodic mod-`P` character-count lower bound (`P <= d`), and nonergodic direct-sum rank additivity (`P = 4 oplus P = 8 -> d >= 12`).
  4. [`KroneckerWalshSpectral.lean`](gl-gauge-theory/lean/GLGaugeTheory/KroneckerWalshSpectral.lean) (`69` decls, `45` theorems) — Arbitrary-dimension Boolean Walsh–Hadamard orthogonality/inversion/Parseval, binary-spin factorization, `K_attr`/`J_attr` Walsh spectra, Kronecker `Fourier x Walsh` orthogonality/Parseval, combined seasonal x binary-attribute PMI eigenvector diagonalization (Karkada et al., `arXiv:2602.15029v3`, Thm 5), and concrete `Fourier_4 x Walsh_d` eigenbasis instantiation.
- **Exact-`Fraction` Verifier (`verify_gl_gauge.py`):** Zero-float, zero-`/` AST-audited verifier with `4/4` exact-`Q` scientific oracles and `27/27` negative/tamper controls passing with `3x -I` byte-identical parity (`python3 -I -B verify_gl_gauge.py --standalone --check --test`).

---

## 6. Pure-`Init` Lean 4.36.0 Belief-Simplex, Affine-Bias SAE, Prefix-KV Bypass, & Periodic Quantization Warp (`polymer-lean/`)

- **Zero External Dependencies:** `leanprover/lean4:v4.36.0`, `"packages": []` in [`lake-manifest.json`](polymer-lean/lean/lake-manifest.json) (Apache-2.0, see [`polymer-lean/LICENSE`](polymer-lean/LICENSE)).
- **Complete Live Axiom Audit ([`VerifyAxioms.lean`](polymer-lean/lean/VerifyAxioms.lean)):** `400 / 400` explicit source declarations (`266` theorems, `49` core theorems) live-checked via isolated `/tmp` `lake build` + `#print axioms` + full compiled-environment `Lean.collectAxioms` (`640/640` constants, `0` unaudited, `0` forbidden) + `18/18` live kernel-pinned milestone signatures: **`278` zero-axiom**, **`36` `propext`-only**, **`2` `Quot.sound`-only**, **`84` `propext + Quot.sound`**, **`0` `Classical.choice`**, **`0` `sorryAx`**, **`0` `ofReduceBool`/`trustCompiler`**. Together with `TransverseDAG` (`191`) and `GLGaugeTheory` (`315`), the repository carries **`906` Pure-`Init` Lean `4.36.0` declarations**.
- **Modules:**
  1. [`FieldQ.lean`](polymer-lean/lean/PolymerLean/FieldQ.lean) (`228` decls, `181` theorems) — Constructive `OrderedCharZeroField`, zero-choice `QRat := Quot QFrac.eqv`, `qLeBool`, exact `qRelu`/`qAbs`/`qFloorInt`/`qUniformFloorQuant`, finite sums, Lagrange/Cauchy–Schwarz, and exact `ExtSqrt2 F` (`F[sqrt(2)]`).
  2. [`NonergodicBeliefSimplex.lean`](polymer-lean/lean/PolymerLean/NonergodicBeliefSimplex.lean) (`45` decls, `20` theorems) — Simplex preservation, non-ergodic block-diagonal zero cross-leakage and face/belief invariance, linear reparametrization `r = w - c`, Law of Total Variance & exact regrouping variance redistribution (asymmetric shift `-275/168`), parallel-branch `kappa_2 >= 0`, 2-width Bayesian convergence witness, and cross-block leak counterexample.
  3. [`AffineBiasCollapse.lean`](polymer-lean/lean/PolymerLean/AffineBiasCollapse.lean) (`24` decls, `13` theorems) — Dead-support collapse to `b_dec`, tangent/between-point variance collapse, exact dead-zone MSE identity & irreducible target variance floor, ReLU dead-zone threshold theorem, antipodal bimodal chart splitting obstruction vs. unbiased linear projection preservation, threshold-independent 2nd-order jump, curved-arc witness, and nonzero-firing boundary witness.
  4. [`PrefixAttentionBypass.lean`](polymer-lean/lean/PolymerLean/PrefixAttentionBypass.lean) (`29` decls, `11` theorems) — Autoregressive prefix-KV non-Markovian patching wall: single-token bypass invariance, exact `LT` conflict residuals & strict lower bound, redundant multi-anchor partial mask obstruction (`rd_last`, `rd_older` both nonzero), selective prefix-subset KV patching decomposition & zero-conflict `iff` characterization (`prefix_subset_patch_zero_iff`), `rd_all` arbitrary-prefix weight cancellation vs. readout-aligned orthogonal-donor Full-Prefix (`FP`) cancellation, exact `2x2` causal stitching diagnostic identity, and `d = 2` 2-anchor witness.
  5. [`PeriodicHarmonicQuantizationWarp.lean`](polymer-lean/lean/PolymerLean/PeriodicHarmonicQuantizationWarp.lean) (`74` decls, `41` theorems) — Exact `P=2, 4` (`F`) and `P=8` (`F[sqrt(2)]`) periodic DFT Parseval identities, exact orthogonality & periodic DFT bin invariance of `Block-H4` and `Sylvester H_16`, two-sided Cauchy–Schwarz quantization DFT power perturbation bounds, aligned dyadic grid exactness vs. non-aligned `P=8 -> P=4/2` cross-harmonic leakage (`E_4 = 4, E_2 = 4`), and `(M/sigma)^2` outlier group variance amplification (`100x` vs. `1x` protected control).
- **Exact-`Fraction` Verifier (`verify_polymer_lean.py`):** Zero-float, zero-`/`/`**` AST-audited verifier with `4/4` exact-`Q` domain oracles, `4/4` R5 scientific controls, `18/18` live kernel-pinned milestone signatures, and `28/28` negative/tamper controls passing with `3x -I` byte-identical parity (`python3 -I -B verify_polymer_lean.py --standalone --check --test`).

---

## 7. Nested Inner-CV Curl Steering & True Cross-Family Plato's Key (`cross-family-stitching/`)

Using exact **1-to-1 character-offset token alignment** and strict global **surface + entity + target + stem + prefix-4 disjointness** (`0/0/0/0` cross-split overlaps across `Train=480` / `Val=96` / `Test=128` prompts) plus strictly nested 4-fold CV (`0` test-fold selection, `max util_cap KL = 0.1498 <= 0.15`), Arm 3C establishes three decisive empirical facts:

1. **Part C1 — `tr_eap` Steering Confound Isolated (`0` Gradient-Free Curl Cells Pass):** Across `Qwen2.5-1.5B` Base, `Qwen2.5-1.5B-Instruct`, and `Gemma-4-E2B-it` (`ioi`, `induction`, `factual`), `tdt_skew_arm3` (using `[tr_diff, tr_eap]`) hits `56.2%` / `49.0%` on `Qwen2.5` Base/Instruct `ioi`, whereas removing `tr_eap` drops gradient-free `tdt_skew_curl` to **`0.0–8.3%`** (`tdt_skew_unsup`: `0.0–5.2%`), matching `Sym-J^TJ` (`0.0–7.3%`), `CAA` (`0.0–9.4%`), and `RandOrth` (`0.0–6.2%`), while `EAP` clears `3` cells (`71.9%` / `56.2%` / `17.7%`, Holm `p = 0.0045`).
2. **Part C2A — Zero-Shared-Init Cross-Family Geometry (`Gemma-4-E2B` $\leftrightarrow$ `Qwen2.5-1.5B`):** Without shared initialization, Orthogonal Procrustes (`sR`) collapses to `R^2 = 0.1956` (`gemma4_to_qwen`, mid `0.1921`) and `0.1938` (`qwen_to_gemma4`, mid `0.1913`), barely above `LayerPerm` (`0.1787` / `0.1781`) and below the `0.25` floor. Unconstrained Ridge (`W_lin`) achieves **`R^2 = 0.9292 / 0.6630`**, and strict `k < m` Real-Schur Oblique (`P_obl`, enforced across `28/28` layers; `256D` subspace-ridge `k=m=256` reference `0.8890 / 0.5104`) reaches **`R^2 = 0.8800 / 0.5086`** (`+0.6242 / +0.2944` over `max(sR, sR_pca)` [`0.2557 / 0.2142`], Holm `p = 0.0010`, `+80.22% / +34.49%` relative NMSE reduction, `HAC p = 0.0000`).
3. **Part C2B — Full-Prefix Grafting, `Q->G` `d13` Continuity, & Autocorrelation-Adjusted `mKNN`:**

| Direction (`i_val*` / Mid) | `sR` $R^2$ | `W_lin` $R^2$ | `P_obl` $R^2$ (`k<m`) | `i_val*` FP KL (`W_lin` / `P_obl` / `sR`) | `i_val*` FP Top-1 (`W_lin` / `P_obl`) | `i_val*` Self-Swap (FP / LT) | `mKNN` vs. FP Swap $\rho_s$ (`circ` / `blk` / `HAC p`; `CBB CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemma4_to_qwen` (`d19->L19`) | `0.1956` | **`0.9292`** | `0.8800` | `4.1485` / `7.7110` / `7.2719` | `18.0%` / `3.1%` | **`100.0%` / `3.1%`** | `-0.479` (`0.1071` / `0.0430` / `0.0503`; `[-0.75,+0.21]`) |
| `qwen_to_gemma4` (`d13->L16`) | `0.1938` | **`0.6630`** | `0.5086` | **`0.1678`** / `0.4126` / `1.5317` | **`93.0%` / `73.4%`** | `1.6%` / `1.6%` | `-0.397` (`0.2500` / `0.1279` / `0.0915`; `[-0.70,+0.01]`) |

- Full-prefix injection unlocks **`100.0%` Qwen self-swap** (vs. `3.1%` last-token at `d19->L19`, `100.0%` vs `5.1%` across `d5..d22`) and peak cross-family FP swaps at `d26` (`92.2% sR / 93.8% P_obl`) and `d27` (`89.1% sR / 90.6% P_obl`). However, at `d19` matched nulls (`random_orth_null` `46.9%`, `layer_perm_null` `53.1%`) confound cross-family swap (`sR` `46.9%`, `P_obl` `51.6%`, `W_lin` `59.4%`), at `d13->L16` `Q->G` counterfactual swap is `0.0%`, `0/20` `D_skew`/`D3` predictors track bridge gaps, and cross-family `mKNN` anti-correlation fails strict `circ_shift` / `CBB` / `MBB` CIs.

---

## 8. Whitened/ZCA Procrustes & Readout-Weighted Alignment Across 3 Architectures (`whitened-platos-key/`)

Testing our exact polar-whitening diagnosis across **three zero-shared-init architectures** (`Qwen2.5-1.5B` Base `H=1536, L=28`, `Gemma-4-E2B-it` `H=1536, L=35`, and looped-MoE `Inkling-2-Mini FormA` `H=2304, 48 logical passes`) on a **3-way 1-to-1 character-offset-aligned, globally split-disjoint corpus** (`596` prompts / `7,225` aligned tokens across `Train=420`, `Val=80`, `Test=96`; `0` leaks including `general_prose` content words/stems) and `24` depth-matched slices yields three sharp findings and two honest gate failures:

| Direction | `sR` $R^2$ | `W_white` $R^2$ | `W_unit` $R^2$ | `W_lin` $R^2$ | `LayerPermW` | Closure (`W_white` / `W_unit`) | Mean FP KL (`sR` $\to$ `W_white`, Holm `p`) | Best `W_white` FP Top-1 | `mKNN_raw` vs. `sR` `negKL` / `T1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_to_qwen` | `0.1180` | `0.9267` | `0.9279` | `0.9316` | `0.9014` | **`99.4%`** / `99.5%` | `8.98` $\to$ `6.66` (`+25.8%`, `p=0.0030`) | `32.3%` | `-0.521` / `-0.343` |
| `qwen_to_gemma4` | `0.0907` | `0.5044` | `0.5140` | `0.5148` | `0.1255` | **`97.6%`** / `99.8%` | `4.38` $\to$ **`0.93`** (`+78.8%`, `p=0.0030`) | **`90.6%`** | `+0.104` / `+0.334` |
| `inkling_to_qwen` | `0.2455` | `0.9337` | `0.9350` | `0.9408` | `0.9037` | **`99.0%`** / `99.2%` | `8.71` $\to$ `5.47` (`+37.2%`, `p=0.0030`) | `28.1%` | `-0.145` / `-0.214` |
| `qwen_to_inkling` | `0.2137` | `0.5047` | `0.5154` | `0.5172` | `0.1665` | **`95.9%`** / `99.4%` | `0.41` $\to$ **`0.20`** (`+51.2%`, `p=0.0030`) | **`95.8%`** | `-0.065` / `-0.077` |
| `inkling_to_gemma4` | `0.2259` | `0.4445` | `0.4535` | `0.4996` | `0.3831` | `79.9%` / `83.2%` | `3.82` $\to$ **`1.13`** (`+70.4%`, `p=0.0030`) | **`91.7%`** | `-0.274` / `-0.419` |
| `gemma4_to_inkling` | `0.1956` | `0.4176` | `0.4345` | `0.5136` | `0.3672` | `69.8%` / `75.1%` | `0.25` $\to$ **`0.21`** (`+17.8%`, `p=0.0030`) | **`100.0%`** | `+0.347` / `+0.436` |

1. **Anisotropy & `W_white` Theorem (`G1_WHITENED_PROCRUSTES` FAIL):** `Qwen2.5-1.5B` Base exhibits extreme spectral anisotropy (`mean kappa_64 = 950,828.8`, `median kappa_95 = 19,710.2`, `PR = 3.02`, `mean top-1 var share = 92.02%`) vs. `Gemma-4-E2B` (`PR = 25.73`, `17.60%`) and `Inkling-2-Mini` (`PR = 19.70`, `25.46%`). Whitening closes **`90.2%` mean (`92.7%` unit `W_unit`)** of the `sR` $\to$ `W_lin` NMSE gap (`95.9–99.4%` into/out of Qwen), but `W_white` fails strict null separation against `layer_perm_white_null` on `4/6` pairs (`0.9014`/`0.9037` into Qwen due to outlier-axis dominance; `Holm p = 0.0346..0.0728`) and `Inkling<->Gemma4` falls below `80%` (`79.9%`/`69.8%`).
2. **Live Full-Prefix Causal Lift & `mKNN` Failure Diagnosis (`G2_CAUSAL_GRAFT_AND_MKNN` PASS):** `W_white` beats `random_orth_null` and reduces live full-prefix KL relative to `sR` across **all `6/6` ordered pairs** (`+17.8%` to `+78.8%`, all `Holm p = 0.0030`), while raw `mknn_raw` fails `6/6` pairs.
3. **Readout/Whitened Alignment Predictors (`G3_READOUT_ALIGNMENT_PREDICTOR` FAIL):** Across all candidate whitened, unembedding ($G_U^{1/2}$), linear-pullback ($M_{\ell \to L}^{\mathrm{lin}}$), and autograd Fisher-pullback ($F_\ell^{1/2}$) metrics, `cka_readout_pullback` is strongest (`mean rho_s = +0.381` vs. `neg_fp_kl`, `+0.409` vs. `fp_top1`; flips negative `mknn_raw` sign on evaluated pairs), but `0` candidates satisfy the strict `rho_s >= +0.45` + block-perm Holm `p < 0.05` + HAC `p < 0.05` gate across pairs.

---

## 9. Simplex Polymerization Live GPU Experiment (`simplex-polymer/`)

Unifying `GL(d)` whitened bridging, prefix-KV attention bypass, SAE `b_dec` dead-zone collapse, quantized periodic-harmonic warp, and non-normal Henrici / `M*` helper-subspace robustness across **seven model configurations** (`Qwen2.5-1.5B` Base & Instruct, `SiliQwen 2.0` `.slqw` `4.73 bpw`, `Gemma-4-E2B-it`, `SiliGemma V2` `.slgb Block-H4` `4.50 bpw`, matched-BPW `Gemma-4 Had.16.3` `4.50 bpw`, and looped-MoE `Inkling-2-Mini`; `SmolLM2` skipped; clean-room implementation inspired by `simplex-safety/character-counts` with zero copied code or prompts), Arm 3E returns an honest **`PARTIAL_HONEST_MIXED_OR_OBSTRUCTION`** verdict (`overall_pass = False`, scope `N0`, `37/37` domain-valid R5 controls PASS):

1. **`E1` — `c -> r` Reorganization, `GL(d)` `W_white` `2x2` Sheet Transfer, & `D3` Localization (`G1_CR_TRANSFER_AND_D3` FAIL: `1_nv=True`, `1a=True`, `1b=False`):**
   - Native `c -> r` non-vacuity holds across **all `3/3` families** (`qwen_base` `l_cross=L20`, `gemma4` `l_cross=L23`, `inkling` `l_cross=L41`).
   - `W_white` beats both `random_whitened_orth_null` and `pair_perm_null` on **`6/6`** cross-family pairs and closes **`0.7676`** mean 6-pair `GL(d)` NMSE gap (`Gemma4<->QwenBase = 0.9848 / 0.9132`, `Inkling<->QwenBase = 0.9746 / 0.8453`, `Inkling<->Gemma4 = 0.4765 / 0.4116`; unit-scale mean `0.7645`).
   - On live GPU cross-family `2x2` sheet transfer (`W_R=60`, $w^* \in \{40, 80\}$), `W_white` clears **all `4/4`** shift tests (all Holm `p=0.0020`), cuts matched `LT+none -> LT+rd_all` conflict residual by `>= 50%` on **`3/4`** pairs (`inkling->gemma4` `99.9%`, `qwen->gemma4` `94.4%`, `inkling->qwen` `92.1%`, `gemma4->qwen` `43.3%`), and satisfies strict-AND partial-mask bypass retention (`rd_last > rd_all AND rd_older > rd_all`) on **`4/4`** pairs.
   - Label-free `D3` / `gate_up_comm` localization clears only `1/3` (`qwen_base` `comm` peaks at `L19`, distance `1` from `L20`; `gemma4` distance `5`, `inkling` MoE `n/a`).
2. **`E2` — `SAE b_dec` Dead-Zone Recovery & Quantized `P=8/4/2` Harmonic Warp (`G2_SAE_DEADZONE_AND_QUANT_WARP` FAIL: `2a=False`, `2b=False`):**
   - **`E2a`:** On the controlled ReLU helical manifold (`L0 in {6,10,16,48}`, headline `L0=10`), sparse SAE dead-zone MSE spikes **`4.50x`** (`dead_max_p=0.0000`, `b_dec_residual_dist_ratio=0.0000`) while training-free 2nd-order `TDT` reaches **`F1=0.9412`** with `0.0000` dead-zone error rise at **`402.7x`** fewer FLOPs. On real-LLM smooth residuals (`L0=10 vs 48`), `gemma4` whitened tangent-SVD rises only `0.0494`, whereas `qwen_base` rises `1.0992` (smooth GeLU 2nd-order jump washout `0.0000`).
   - **`E2b` (Exact Gemma-4 `512.0` Proportional RoPE, `max_err = 5.96e-8`):** `SiliQwen 2.0` (`.slqw`, `4.73 bpw`) preserves active native `P8` hex harmonics (`n=12`, warp `0.0931`, subspace overlap `0.9312`, `c->r r=0.9976`, `peak_drop=0.0190`). On `Gemma-4-E2B`, native BF16 exhibits `n=0` active hex harmonics, triggering the strict non-vacuous `c -> r` fallback: matched-BPW **`Had.16.3` (`4.50 bpw`) outperforms `SiliGemma V2` (`Block-H4`, `4.50 bpw`)** with **`2.04x` lower `c -> r` peak drop** (`0.0430` vs. `0.0878`), higher `c -> r` correlation (`r = 0.9077` vs. `0.8824`), and higher `r`-subspace overlap (`0.7935` vs. `0.7714`), while `Block-H4`'s `r`-minus-prose distortion (`delta = +0.0893`, `p = 0.0005`) falls strictly below `+0.10`.
3. **`E4` — `M*` Helper Subspaces × Non-Normal Henrici Amplification (`G3_MSTAR_AND_HENRICI_AMP` FAIL: `3a=False`, `3b=False`):**
   - Clean-room exact `M*` recovers **`R^2 = 0.9998`** with the direct cyclic block zeroed (`D_skew = 0.00000000`, no-helpers control `0.1803`).
   - On wrapped-prose prompts, `Gemma-4-E2B` early/late Henrici ratio is `0.57x` (`0.2210 -> 0.3890`, `p=0.9945`, `rho=0.0866`), `||P_obl||_2` `3.1965 -> 3.3852` (`p=0.7611`), and commensurate live `P(\n)` helper ablation at `l_cross` clears `0/3` families (`live_helpers = 0/3`).
4. **Transparent Accounting Notes:** `run_e2a_synthetic_relu_deadzone` draws disjoint seeded `Train N=2400 / Test N=1500` samples (vs. `2000/1000` in original draft prose; all E2a outcomes invariant), and `tokens_processed` in `qwen_base`/`qwen_inst`/`gemma4`/`gemma4_had163`/`inkling` counts full-model forward-trace passes excluding auxiliary single-layer `D3`/Jacobian probe passes (diagnostic telemetry denominator only; energy-per-token is disclaimed and unused in any gate).

---

## Energy Efficiency & Power Profile

All GPU experiments (`real-llm-tomography/`, `platos-key-base-instruct/`, `cross-family-stitching/`, `whitened-platos-key/`, and `simplex-polymer/`) executed strictly 1 model per isolated worker process on a single laptop RTX 3080 (`8 GiB` VRAM, `peak VRAM <= 6.18 GiB`, worker post-teardown `alloc = 0 B`, parent post-exit `nvidia-smi = 2.0 MiB`) with 20 Hz timestamped NVML power and clock-throttle polling. Arm 1 (`theory-lean/`), Arm 2 (`superposition-grokking/`), Arm 4 (`gl-gauge-theory/`), `polymer-lean/`, `cross-family-stitching` `c2_fit_bridges_cpu` (`2.2050 GiB` RSS, `483.6s`), `whitened-platos-key` `fit_bridges_cpu` (`2.0619 GiB` RSS, `1757.7s`), and `simplex-polymer` `fit_and_e2a_cpu` (`1.8773 GiB` RSS, `2447.8s`) are strictly CPU-only (`0` GPU invocations; NVML telemetry: `Not recorded (CPU-only)`).

> *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

| Module / Run | Peak VRAM (GiB) | Elapsed (s) | Avg Power (W) | Energy (Wh) | J/tok *(run denom)* | Peak Temp (°C) | Throttle Mask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real-llm-tomography` / `inkling_silqing` | `6.18` | `148.2` | `63.37` | `2.6086` | `1.52850` | `77.0` | `0x44d` |
| `real-llm-tomography` / `inkling` (FormA) | `0.69` | `175.6` | `57.69` | `2.8143` | `0.69246` | `74.0` | `0x404` |
| `real-llm-tomography` / `gemma4` (BF16) | `6.11` | `265.6` | `67.29` | `4.9640` | `0.04387` | `75.0` | `0x404` |
| `real-llm-tomography` / `gemma4_siligemma` | `2.64` | `120.6` | `23.19` | `0.7770` | `1.10999` | `64.0` | `0x405` |
| `real-llm-tomography` / `qwen_base` (BF16) | `4.05` | `143.6` | `73.95` | `2.9504` | `0.02775` | `77.0` | `0x404` |
| `real-llm-tomography` / `qwen_inst` (BF16) | `4.05` | `143.2` | `73.98` | `2.9430` | `0.02768` | `75.0` | `0x404` |
| `real-llm-tomography` / `qwen_siliqwen2` | `1.26` | `203.4` | `21.01` | `1.1870` | `2.54367` | `62.0` | `0x401` |
| `platos-key-base-instruct` / `extract_base` | `3.18` | `33.4` | `66.63` | `0.6189` | `0.06148` | `76.0` | `0x404` |
| `platos-key-base-instruct` / `extract_inst` | `3.18` | `35.9` | `64.86` | `0.6469` | `0.06426` | `73.0` | `0x404` |
| `platos-key-base-instruct` / `graft_base_to_inst` | `3.25` | `90.1` | `76.93` | `1.9249` | `0.01524` | `80.0` | `0x4` |
| `platos-key-base-instruct` / `graft_inst_to_base` | `3.25` | `90.8` | `76.48` | `1.9297` | `0.01528` | `78.0` | `0x4` |
| `cross-family-stitching` / `c1_c2_qwen_base` | `3.00` | `195.5` | `75.77` | `4.1144` | `0.01523` | `80.0` | `0x404` |
| `cross-family-stitching` / `c1_qwen_inst` | `3.00` | `174.1` | `76.30` | `3.6904` | `0.01376` | `77.0` | `0x404` |
| `cross-family-stitching` / `c1_c2_gemma4` | `4.48` | `329.8` | `73.90` | `6.7693` | `0.02380` | `77.0` | `0x404` |
| `cross-family-stitching` / `c2_graft_gemma4_to_qwen` | `3.10` | `171.7` | `76.93` | `3.6695` | `0.01694` | `77.0` | `0x404` |
| `cross-family-stitching` / `c2_graft_qwen_to_gemma4` | `4.64` | `270.7` | `77.71` | `5.8424` | `0.02434` | `76.0` | `0x404` |
| `whitened-platos-key` / `extract_qwen_base` | `3.08` | `14.4` | `38.33` | `0.1537` | `0.07460` | `66.0` | `0x404` |
| `whitened-platos-key` / `extract_gemma4` | `4.47` | `28.6` | `37.06` | `0.2943` | `0.13195` | `71.0` | `0x404` |
| `whitened-platos-key` / `extract_inkling` | `1.07` | `98.4` | `50.25` | `1.3734` | `0.68430` | `72.0` | `0x404` |
| `whitened-platos-key` / `graft_into_qwen` | `3.02` | `113.0` | `74.27` | `2.3305` | `0.01577` | `76.0` | `0x404` |
| `whitened-platos-key` / `graft_into_gemma4` | `4.52` | `174.7` | `76.64` | `3.7181` | `0.02309` | `76.0` | `0x404` |
| `whitened-platos-key` / `graft_into_inkling_from_qwen` | `1.56` | `559.2` | `65.07` | `10.1068` | `0.67641` | `76.0` | `0x404` |
| `whitened-platos-key` / `graft_into_inkling_from_gemma4` | `1.56` | `507.7` | `65.86` | `9.2886` | `0.67544` | `76.0` | `0x404` |
| `simplex-polymer` / `qwen_base` | `3.09` | `112.6` | `37.36` | `1.1577` | `0.04378` | `73.0` | `0x405` |
| `simplex-polymer` / `qwen_inst` | `3.09` | `129.1` | `34.65` | `1.2308` | `0.04680` | `71.0` | `0x405` |
| `simplex-polymer` / `siliqwen2` | `3.61` | `61.2` | `37.63` | `0.6275` | `0.03770` | `69.0` | `0x405` |
| `simplex-polymer` / `gemma4` | `4.47` | `148.8` | `39.49` | `1.6178` | `0.06053` | `73.0` | `0x405` |
| `simplex-polymer` / `siligemma2` | `0.86` | `115.6` | `57.24` | `1.8165` | `0.10886` | `75.0` | `0x44d` |
| `simplex-polymer` / `gemma4_had163` | `4.40` | `99.6` | `30.87` | `0.8431` | `0.04909` | `71.0` | `0x44d` |
| `simplex-polymer` / `inkling` | `1.21` | `300.0` | `56.95` | `4.7280` | `0.43927` | `73.0` | `0x405` |
| `simplex-polymer` / `transfer_into_qwen` | `2.89` | `52.8` | `70.94` | `1.0049` | `0.03878` | `76.0` | `0x404` |
| `simplex-polymer` / `transfer_into_gemma4` | `4.26` | `80.7` | `69.15` | `1.5267` | `0.05754` | `73.0` | `0x404` |

*(Per-stage denominators are logged verbatim inside each module's `REPORT.md` and `metrics_*.json`; `J/tok` is not cross-stage comparable between extraction and grafting sweeps.)*

---

## Repository Layout

```text
transverse-interp/
├── theory-lean/                 # Arm 1: Pure-Init Lean 4.36.0 DAG Core (191 decls) + Decimal(96) verifier
│   ├── lean/                    #   TransverseDAG/{FieldQ,DirectedDAGCumulant,BilinearCurl,GaugeObstructions}.lean + VerifyAxioms.lean
│   ├── PROTOCOL.md              #   Locked mathematical protocol & acceptance gates
│   ├── verify_theory.py         #   Pure-stdlib verifier (--check, --test, --generate)
│   ├── verdict.json             #   Canonical machine-verified JSON receipt
│   └── REPORT.md                #   Programmatically rendered Arm 1 report
├── superposition-grokking/      # Arm 2: d in {8,16,32} superposition vs. SAE + p in {97,113} grokking
│   ├── PROTOCOL.md              #   Locked benchmark protocol & Welch/flatness gates
│   ├── verify_superposition_grokking.py  # CPU-only verifier (--check, --test, --rederive, full run)
│   ├── verdict.json             #   Verbatim raw_2a/raw_2b arrays + derived statistical summaries
│   └── REPORT.md                #   Programmatically rendered Arm 2 report
├── real-llm-tomography/         # Arm 3: 7 guarded runs (Inkling-2-Mini, Gemma-4-E2B, Qwen2.5-1.5B + SiliQwen 2.0)
│   ├── PROTOCOL.md              #   Locked LLM tomography & causal faithfulness protocol
│   ├── verify_llm_tomography.py #   Offline CPU verifier (--check, --test, --cpu-selftest, --assemble)
│   ├── metrics_*.json           #   7 real measured guarded GPU run receipts (zero weights/binaries)
│   ├── verdict.json             #   Canonical derived verdict (honest negative causal outcome)
│   └── REPORT.md                #   Programmatically rendered Arm 3 report
├── platos-key-base-instruct/    # Arm 3B: Qwen2.5-1.5B Base <-> Instruct bridge, mKNN crossover & grafting
│   ├── PROTOCOL.md              #   Locked geometric bridge & grafting protocol
│   ├── verify_platos_key.py     #   Offline CPU verifier (--check, --test, --cpu-selftest, --assemble)
│   ├── metrics_*.json           #   5 real measured GPU/CPU stage receipts
│   ├── verdict.json             #   Canonical derived verdict + autocorrelation/rank diagnostics
│   └── REPORT.md                #   Programmatically rendered Arm 3B report
├── cross-family-stitching/      # Arm 3C: Nested inner-CV curl steering & Gemma-4-E2B <-> Qwen2.5-1.5B bridging
│   ├── PROTOCOL.md              #   Locked nested-CV & cross-family stitching protocol
│   ├── verify_cross_family.py   #   Offline CPU verifier (--check, --test, 31 R5 controls, --assemble)
│   ├── metrics_*.json           #   6 real measured GPU/CPU stage receipts
│   ├── verdict.json             #   Canonical derived verdict + autocorr/disjointness/rank diagnostics
│   └── REPORT.md                #   Programmatically rendered Arm 3C report
├── whitened-platos-key/         # Arm 3D: Whitened/ZCA Procrustes & readout alignment across 3 architectures
│   ├── PROTOCOL.md              #   Locked whitened-Procrustes & readout-weighted alignment protocol
│   ├── verify_whitened_platos_key.py  # Offline CPU verifier (--check, --test, 30 R5 controls, --assemble)
│   ├── metrics_*.json           #   8 real measured GPU/CPU stage receipts (zero weights/binaries)
│   ├── verdict.json             #   Canonical derived verdict (G2 & G4 PASS; G1 & G3 honest FAIL)
│   └── REPORT.md                #   Programmatically rendered Arm 3D report
├── simplex-polymer/             # Arm 3E: Simplex polymerization across 7 model configs (E1, E2, E4)
│   ├── README.md                #   Module summary, honest empirical outcomes, accounting notes, & clean-room attribution
│   ├── PROTOCOL.md              #   Locked Simplex polymerization protocol & verification addendum
│   ├── verify_simplex_polymer.py #  Offline CPU verifier (--check, --test, 37 R5 controls, --cpu-selftest, --assemble)
│   ├── metrics_*.json           #   10 real measured GPU/CPU stage receipts (zero weights/binaries)
│   ├── verdict.json             #   Canonical derived verdict (PARTIAL_HONEST_MIXED_OR_OBSTRUCTION; G4 PASS)
│   └── REPORT.md                #   Programmatically rendered Arm 3E report
├── gl-gauge-theory/             # Arm 4: Pure-Init Lean 4.36.0 GL(d) Gauge/Hankel/Walsh (315 decls, Apache-2.0)
│   ├── lean/                    #   GLGaugeTheory/{FieldQ,BilinearGLGaugeObstruction,HankelRankLowerBound,KroneckerWalshSpectral}.lean + VerifyAxioms.lean
│   ├── verify_gl_gauge.py       #   Zero-float exact-Fraction verifier (--standalone --check --test, 27 tamper controls)
│   ├── STAGE1_VERDICT.json      #   Canonical machine-verified standalone JSON receipt
│   ├── STAGE1_REPORT.md         #   Programmatically rendered standalone verification report
│   ├── README.md                #   Package documentation & references
│   └── LICENSE                  #   Apache License 2.0
├── polymer-lean/                # Polymer Pack: Pure-Init Lean 4.36.0 Belief-Simplex/SAE/Prefix-KV/Harmonic-Quant (400 decls, Apache-2.0)
│   ├── lean/                    #   PolymerLean/{FieldQ,NonergodicBeliefSimplex,AffineBiasCollapse,PrefixAttentionBypass,PeriodicHarmonicQuantizationWarp}.lean + VerifyAxioms.lean
│   ├── verify_polymer_lean.py   #   Zero-float exact-Fraction verifier (--standalone --check --test, 18 pins, 28 tamper controls)
│   ├── STAGE1_VERDICT.json      #   Canonical machine-verified standalone JSON receipt
│   ├── STAGE1_REPORT.md         #   Programmatically rendered standalone verification report
│   ├── README.md                #   Package documentation & references
│   └── LICENSE                  #   Apache License 2.0
├── tests/
│   └── test_repo_hygiene.py     # Zero-leak, zero-internal-ID, strict JSON, AST, & Lean pure-Init gate
├── .github/workflows/
│   ├── ci.yml                   # Lean 4.36.0 kernel replay + 3x isolated Python parity across all 9 packages
│   └── codeql.yml               # Python & Actions static security analysis
├── Makefile                     # One-command offline verification targets
└── LICENSE                      # MIT License
```

---

## Quickstart (CPU-Only Offline Verification)

All nine packages verify offline on CPU with zero downloaded model weights and zero GPU requirements:

```bash
# 1. Pure-stdlib repository hygiene & leak gate (3x isolated Python parity)
make test-hygiene

# 2. Pure-Init Lean 4.36.0 cold build, leanchecker --fresh replay, & 906-decl (191+315+400) axiom audits
make lean

# 3. Arm 1: Live Lean 4.36.0 + Decimal(96) smooth/gated verification & 29 R5/tamper controls
make verify-theory

# 4. Arm 4: Live Lean 4.36.0 GL(d) Gauge/Hankel/Kronecker verification & 27 tamper controls
make verify-gl-gauge

# 5. Polymer Pack: Live Lean 4.36.0 Belief-Simplex/SAE/Prefix-KV/Quant-Warp verification & 28 tamper controls
make verify-polymer-lean

# 6. Arms 2, 3, 3B, 3C, 3D, & 3E: Offline CPU receipt re-derivation, R5 tamper controls, & self-tests
#    (requires numpy, scipy, and CPU-only torch)
PYTHON=python3 make verify-arms
```

---

## Active Research & Roadmap

See the open **Breakthrough & Roadmap Tracker** issue on this repository for milestone history and follow-on investigations beyond the **9/9 core verified arms** (`theory-lean/`, `superposition-grokking/`, `real-llm-tomography/`, `platos-key-base-instruct/`, `cross-family-stitching/`, `whitened-platos-key/`, `simplex-polymer/`, `gl-gauge-theory/`, `polymer-lean/`).

---

## License

The repository root, verification harness, and Arms 1–3E (`theory-lean/`, `superposition-grokking/`, `real-llm-tomography/`, `platos-key-base-instruct/`, `cross-family-stitching/`, `whitened-platos-key/`, `simplex-polymer/`, `tests/`) are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

The self-contained formal packages (`gl-gauge-theory/` and `polymer-lean/`) are licensed under the **Apache License, Version 2.0** (`SPDX-License-Identifier: Apache-2.0`; see [`gl-gauge-theory/LICENSE`](gl-gauge-theory/LICENSE) and [`polymer-lean/LICENSE`](polymer-lean/LICENSE)), which is permissively compatible with the MIT-licensed repository components and preserves each package's upstream license verbatim.
