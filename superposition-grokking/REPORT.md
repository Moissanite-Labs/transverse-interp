# Arm 2 Verification Report — Superposition Beyond Rank Wall & Grokking Tomography

- **Schema:** `transverse_interp_arm2_verdict.v1`
- **Repository / Module:** `Moissanite-Labs/transverse-interp` / `superposition-grokking`
- **Execution Mode:** `cpu_only_deterministic_pytorch_numpy_scipy` (`CUDA_VISIBLE_DEVICES=""`, true peak `VmHWM` `982.2 MiB` < 2048 MiB, elapsed `536.16s`)
- **Scope & Evidence Summary:** `N0` (Controlled synthetic and algorithmic benchmark evidence on d in {8,16,32} superposition past rank wall, L=2 vs L=3 bending, SwiGLU order-3 recovery, and honest Welch-tested grokking separation alongside explicit crowding, smooth-beta, and control-flatness failure ceilings.)
- **Overall Stage-1 Verdict:** **`PARTIAL`** (`overall_pass = false`)
- **Gate Verification Scope:** `in_script_plus_external_cli` (in-script: `G1_SUPERPOSITION_RECOVERY, G2_GROKKING_TRAJECTORIES, G3_WELCH_PHASE_SEPARATION, G4_HYGIENE_REPRODUCIBILITY`; external CLI required: `r4_3x_isolated_parity, test_mode_r5_controls, check_mode_full_rederivation_parity, repo_hygiene_audit`)
- **Preregistration Anchor:** `PROTOCOL.md` (`sha256:5f4d23989aebae52f836b6fab84e1faf258f73d44fdcbcfd7c348e0695fb29c6`)
- **Verifier Script Anchor:** `verify_superposition_grokking.py` (`sha256:623846a25fc14563b92b531c9bf1029da01d26010016e90cb33a7a489ba00412`)

---

## 1. Kill-Gate Summary (`G1..G4`)

| Kill Gate | Scope | Status |
| :--- | :--- | :---: |
| `G1_SUPERPOSITION_RECOVERY` | Multi-layer & smooth $m>d$ superposition recovery across exact preregistered $d \in \{16,32\}$ ($m/d \in \{2,4,8\}$) + $d=8$ anchors vs. PCA, linear OLS, 1st-order $J^T J$, Fourier-Stein, L1/TopK SAE + $L=2$/$L=3$ twins + linear & noisy Gaussian nulls | **PASS** |
| `G2_GROKKING_TRAJECTORIES` | Grokking 4-phase trajectories on 2-layer MLP ($p=97$, ReLU & GELU) & 1-layer Transformer ($p=113$, zero-commutativity-leak split, ReLU & GELU), each with ALL 3 controls (`random_label`, `zero_wd`, `frozen_parallel`) | **PASS** |
| `G3_WELCH_PHASE_SEPARATION` | Two-sample Welch separation ($|t|\ge 3$, two-sided $p<0.05$, 100% grok sign consistency, control flatness $|\Delta_c| \le 0.33|\Delta_g|$, ZERO OR clauses) for $\kappa_2$ & $D_{\mathrm{skew}}^{\mathrm{tan}}$ across ReLU & GELU x 3 controls (`13/24` strict; `19/24` sep-only) | **PARTIAL** |
| `G4_HYGIENE_REPRODUCIBILITY` | Deterministic CPU-only anchors, strict JSON/report rederivation, POSIX `O_DIRECTORY|O_NOFOLLOW` + atomic write, AST/hygiene (`module_dir` + `PROTOCOL.md`: `WEIGHTS=0/PYC=0/ELF=0/CRLF=0/BARE_ASSERTS=0`) | **PASS** |

---

## 2. Experiment 2A — Superposition Recovery Past the Linear Rank Wall ($m > d$)

### 2A.1 Core Superposition Family (`ReLU`, 5 Held-Out Seeds `[101, 202, 303, 404, 505]`, Exact Preregistered $d \in \{16,32\}$ + $d=8$ Anchors)

| Config `(d, m, m/d)` | Tier | Method | F1@0.95 (mean / IQR) | Mean Cos (mean / IQR) | $m_{\mathrm{rec}}/d$ | Causal Ablation Cos | Causal Steer Cos | Uniform Est. FLOPs |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `(8, 16, 2x)` | `anchor` | `transverse_2nd_order` | `0.976` / `0.030` | `1.000` / `0.000` | `2.00x` | `1.000` | `1.000` | `1.18e+06` |
| `(8, 16, 2x)` | `anchor` | `sae_topk` | `0.750` / `0.062` | `0.903` / `0.051` | `1.50x` | `0.912` | `0.912` | `3.32e+08` |
| `(8, 16, 2x)` | `anchor` | `sae_l1` | `0.400` / `0.375` | `0.917` / `0.009` | `0.80x` | `0.924` | `0.922` | `3.28e+08` |
| `(8, 16, 2x)` | `anchor` | `fourier_stein` | `0.525` / `0.129` | `0.413` / `0.066` | `0.75x` | `0.417` | `0.414` | `2.16e+08` |
| `(8, 16, 2x)` | `anchor` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.369` / `0.007` | `0.00x` | `0.406` | `0.377` | `1.00e+06` |
| `(8, 16, 2x)` | `anchor` | `linear_ols_probe` | `0.000` / `0.000` | `0.358` / `0.021` | `0.00x` | `0.407` | `0.379` | `1.01e+06` |
| `(8, 16, 2x)` | `anchor` | `pca_svd` | `0.000` / `0.000` | `0.351` / `0.016` | `0.00x` | `0.387` | `0.369` | `3.30e+05` |
| `(8, 24, 3x)` | `anchor` | `transverse_2nd_order` | `0.996` / `0.000` | `1.000` / `0.000` | `3.00x` | `1.000` | `1.000` | `2.26e+06` |
| `(8, 24, 3x)` | `anchor` | `sae_topk` | `0.883` / `0.083` | `0.943` / `0.018` | `2.65x` | `0.950` | `0.951` | `6.19e+08` |
| `(8, 24, 3x)` | `anchor` | `sae_l1` | `0.075` / `0.083` | `0.826` / `0.014` | `0.23x` | `0.852` | `0.833` | `6.03e+08` |
| `(8, 24, 3x)` | `anchor` | `fourier_stein` | `0.422` / `0.093` | `0.361` / `0.079` | `0.88x` | `0.365` | `0.363` | `4.03e+08` |
| `(8, 24, 3x)` | `anchor` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.242` / `0.007` | `0.00x` | `0.260` | `0.241` | `1.68e+06` |
| `(8, 24, 3x)` | `anchor` | `linear_ols_probe` | `0.000` / `0.000` | `0.250` / `0.005` | `0.00x` | `0.263` | `0.248` | `1.64e+06` |
| `(8, 24, 3x)` | `anchor` | `pca_svd` | `0.000` / `0.000` | `0.237` / `0.012` | `0.00x` | `0.256` | `0.239` | `4.12e+05` |
| `(8, 32, 4x)` | `anchor` | `transverse_2nd_order` | `0.979` / `0.015` | `1.000` / `0.000` | `4.00x` | `1.000` | `1.000` | `3.58e+06` |
| `(8, 32, 4x)` | `anchor` | `sae_topk` | `0.925` / `0.125` | `0.962` / `0.029` | `3.70x` | `0.959` | `0.959` | `9.81e+08` |
| `(8, 32, 4x)` | `anchor` | `sae_l1` | `0.031` / `0.000` | `0.779` / `0.034` | `0.12x` | `0.799` | `0.777` | `9.55e+08` |
| `(8, 32, 4x)` | `anchor` | `fourier_stein` | `0.327` / `0.228` | `0.267` / `0.060` | `0.85x` | `0.272` | `0.271` | `6.42e+08` |
| `(8, 32, 4x)` | `anchor` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.195` / `0.002` | `0.00x` | `0.207` | `0.191` | `2.54e+06` |
| `(8, 32, 4x)` | `anchor` | `linear_ols_probe` | `0.010` / `0.000` | `0.191` / `0.003` | `0.03x` | `0.204` | `0.197` | `2.43e+06` |
| `(8, 32, 4x)` | `anchor` | `pca_svd` | `0.000` / `0.000` | `0.192` / `0.011` | `0.00x` | `0.198` | `0.190` | `4.94e+05` |
| `(8, 64, 8x)` | `anchor` | `transverse_2nd_order` | `0.965` / `0.032` | `0.961` / `0.034` | `7.60x` | `0.961` | `0.962` | `8.75e+06` |
| `(8, 64, 8x)` | `anchor` | `sae_topk` | `0.463` / `0.047` | `0.887` / `0.011` | `3.70x` | `0.887` | `0.883` | `2.39e+09` |
| `(8, 64, 8x)` | `anchor` | `sae_l1` | `0.006` / `0.016` | `0.782` / `0.004` | `0.05x` | `0.790` | `0.773` | `2.30e+09` |
| `(8, 64, 8x)` | `anchor` | `fourier_stein` | `0.086` / `0.028` | `0.077` / `0.042` | `0.38x` | `0.079` | `0.078` | `1.05e+09` |
| `(8, 64, 8x)` | `anchor` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.102` / `0.002` | `0.00x` | `0.101` | `0.098` | `5.64e+06` |
| `(8, 64, 8x)` | `anchor` | `linear_ols_probe` | `0.006` / `0.000` | `0.102` / `0.003` | `0.03x` | `0.102` | `0.102` | `5.22e+06` |
| `(8, 64, 8x)` | `anchor` | `pca_svd` | `0.000` / `0.000` | `0.100` / `0.003` | `0.00x` | `0.101` | `0.102` | `6.02e+05` |
| `(16, 32, 2x)` | `prereg` | `transverse_2nd_order` | `1.000` / `0.000` | `1.000` / `0.000` | `2.00x` | `1.000` | `1.000` | `8.45e+06` |
| `(16, 32, 2x)` | `prereg` | `sae_topk` | `0.925` / `0.062` | `0.942` / `0.023` | `1.85x` | `0.950` | `0.946` | `2.23e+09` |
| `(16, 32, 2x)` | `prereg` | `sae_l1` | `0.894` / `0.000` | `0.931` / `0.028` | `1.79x` | `0.952` | `0.942` | `2.19e+09` |
| `(16, 32, 2x)` | `prereg` | `fourier_stein` | `0.414` / `0.072` | `0.412` / `0.150` | `0.62x` | `0.437` | `0.420` | `1.39e+09` |
| `(16, 32, 2x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.303` / `0.012` | `0.00x` | `0.380` | `0.332` | `7.07e+06` |
| `(16, 32, 2x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.284` / `0.032` | `0.00x` | `0.367` | `0.312` | `7.08e+06` |
| `(16, 32, 2x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.287` / `0.005` | `0.00x` | `0.360` | `0.317` | `2.36e+06` |
| `(16, 64, 4x)` | `prereg` | `transverse_2nd_order` | `0.992` / `0.015` | `1.000` / `0.000` | `4.00x` | `1.000` | `1.000` | `2.38e+07` |
| `(16, 64, 4x)` | `prereg` | `sae_topk` | `0.922` / `0.062` | `0.943` / `0.014` | `3.69x` | `0.944` | `0.946` | `6.02e+09` |
| `(16, 64, 4x)` | `prereg` | `sae_l1` | `0.025` / `0.016` | `0.748` / `0.027` | `0.10x` | `0.775` | `0.765` | `5.89e+09` |
| `(16, 64, 4x)` | `prereg` | `fourier_stein` | `0.251` / `0.076` | `0.274` / `0.077` | `0.68x` | `0.282` | `0.281` | `2.53e+09` |
| `(16, 64, 4x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.155` / `0.001` | `0.00x` | `0.163` | `0.158` | `1.62e+07` |
| `(16, 64, 4x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.156` / `0.005` | `0.00x` | `0.166` | `0.162` | `1.58e+07` |
| `(16, 64, 4x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.156` / `0.007` | `0.00x` | `0.170` | `0.164` | `3.20e+06` |
| `(16, 128, 8x)` | `prereg` | `transverse_2nd_order` | `0.548` / `0.005` | `0.387` / `0.012` | `3.05x` | `0.386` | `0.388` | `5.72e+07` |
| `(16, 128, 8x)` | `prereg` | `sae_topk` | `0.898` / `0.055` | `0.946` / `0.013` | `7.19x` | `0.941` | `0.947` | `1.60e+10` |
| `(16, 128, 8x)` | `prereg` | `sae_l1` | `0.000` / `0.000` | `0.649` / `0.007` | `0.00x` | `0.648` | `0.659` | `1.56e+10` |
| `(16, 128, 8x)` | `prereg` | `fourier_stein` | `0.084` / `0.022` | `0.161` / `0.046` | `0.41x` | `0.162` | `0.164` | `3.39e+09` |
| `(16, 128, 8x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.083` / `0.001` | `0.00x` | `0.081` | `0.082` | `3.89e+07` |
| `(16, 128, 8x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.082` / `0.002` | `0.00x` | `0.083` | `0.084` | `3.74e+07` |
| `(16, 128, 8x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.083` / `0.002` | `0.00x` | `0.083` | `0.085` | `4.26e+06` |
| `(32, 64, 2x)` | `prereg` | `transverse_2nd_order` | `0.995` / `0.008` | `0.997` / `0.000` | `1.99x` | `0.997` | `0.998` | `6.12e+07` |
| `(32, 64, 2x)` | `prereg` | `sae_topk` | `0.922` / `0.031` | `0.935` / `0.012` | `1.84x` | `0.944` | `0.939` | `1.46e+10` |
| `(32, 64, 2x)` | `prereg` | `sae_l1` | `0.941` / `0.031` | `0.936` / `0.006` | `1.88x` | `0.951` | `0.945` | `1.44e+10` |
| `(32, 64, 2x)` | `prereg` | `fourier_stein` | `0.256` / `0.029` | `0.288` / `0.060` | `0.37x` | `0.328` | `0.299` | `6.00e+09` |
| `(32, 64, 2x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.255` / `0.007` | `0.00x` | `0.347` | `0.281` | `4.78e+07` |
| `(32, 64, 2x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.223` / `0.005` | `0.00x` | `0.308` | `0.259` | `4.79e+07` |
| `(32, 64, 2x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.231` / `0.010` | `0.00x` | `0.314` | `0.258` | `1.61e+07` |
| `(32, 128, 4x)` | `prereg` | `transverse_2nd_order` | `0.672` / `0.034` | `0.513` / `0.021` | `2.04x` | `0.510` | `0.513` | `1.28e+08` |
| `(32, 128, 4x)` | `prereg` | `sae_topk` | `0.938` / `0.008` | `0.949` / `0.001` | `3.75x` | `0.950` | `0.951` | `3.36e+10` |
| `(32, 128, 4x)` | `prereg` | `sae_l1` | `0.312` / `0.156` | `0.748` / `0.052` | `1.25x` | `0.788` | `0.765` | `3.31e+10` |
| `(32, 128, 4x)` | `prereg` | `fourier_stein` | `0.087` / `0.049` | `0.267` / `0.026` | `0.26x` | `0.306` | `0.280` | `6.99e+09` |
| `(32, 128, 4x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.125` / `0.004` | `0.00x` | `0.153` | `0.132` | `9.26e+07` |
| `(32, 128, 4x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.121` / `0.003` | `0.00x` | `0.145` | `0.131` | `9.15e+07` |
| `(32, 128, 4x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.124` / `0.005` | `0.00x` | `0.148` | `0.133` | `1.86e+07` |
| `(32, 256, 8x)` | `prereg` | `transverse_2nd_order` | `0.155` / `0.047` | `0.084` / `0.027` | `0.68x` | `0.083` | `0.084` | `2.65e+08` |
| `(32, 256, 8x)` | `prereg` | `sae_topk` | `0.965` / `0.000` | `0.965` / `0.001` | `7.72x` | `0.944` | `0.966` | `7.33e+10` |
| `(32, 256, 8x)` | `prereg` | `sae_l1` | `0.000` / `0.000` | `0.533` / `0.007` | `0.00x` | `0.532` | `0.545` | `7.20e+10` |
| `(32, 256, 8x)` | `prereg` | `fourier_stein` | `0.015` / `0.006` | `0.202` / `0.006` | `0.08x` | `0.204` | `0.209` | `7.70e+09` |
| `(32, 256, 8x)` | `prereg` | `jac_1st_order_jtj` | `0.000` / `0.000` | `0.064` / `0.001` | `0.00x` | `0.063` | `0.066` | `1.82e+08` |
| `(32, 256, 8x)` | `prereg` | `linear_ols_probe` | `0.000` / `0.000` | `0.064` / `0.001` | `0.00x` | `0.066` | `0.066` | `1.78e+08` |
| `(32, 256, 8x)` | `prereg` | `pca_svd` | `0.000` / `0.000` | `0.066` / `0.003` | `0.00x` | `0.066` | `0.067` | `2.02e+07` |

### 2A.1b Method Query/Oracle Access Parity & `L1` SAE Hyperparameter Sweep

| Method | Query Access | Data Distribution Access | Oracle Knowledge (`m`, `k`) |
| :--- | :--- | :--- | :--- |
| `transverse_2nd_order` | active black-box model.forward(x) + 2-projection VJP model.grad_proj(x, alpha), <= budget probes | none (isotropic synthetic rays only; works on dense/isotropic inputs) | none (zero access to m, k, or sparsity) |
| `sae_topk` | passive activation buffer H_sp (budget // 2 samples); zero model.forward/grad queries | sparse activation samples H_sp = Z V from ground-truth sparse distribution | oracle dictionary size m_dict = m AND oracle sparsity k_top = k; empirical b_dec centering |
| `sae_l1` | passive activation buffer H_sp (budget // 2 samples); zero model.forward/grad queries | sparse activation samples H_sp = Z V from ground-truth sparse distribution | oracle dictionary size m_dict = m; fixed l1_coef=0.60 verified by sensitivity sweep; empirical b_dec centering |
| `fourier_stein` | active 2-projection VJP model.grad_proj(x, alpha) on Gaussian probes, <= budget probes | none (standard Gaussian probes) | m used only to cap restarts/centers (min(3m, 128) / <= m) |
| `jac_1st_order_jtj` | full exact d x d Jacobian matrices (d VJPs per point) on H_sp subset | sparse activation samples H_sp | none (strictly limited to rank <= d) |
| `linear_ols_probe` | passive input-output pairs (H_sp, model.forward(H_sp)) | sparse activation samples H_sp | none (strictly limited to rank <= d) |
| `pca_svd` | passive activation buffer H_sp only; zero model queries | sparse activation samples H_sp | none (strictly limited to rank <= d) |

**`L1` SAE `l1_coef` Sensitivity Sweep (`float64`, empirical `b_dec` centering, 3 seeds):**

| Config | `0.05` F1 / Cos | `0.10` F1 / Cos | `0.20` F1 / Cos | `0.40` F1 / Cos | `0.60` F1 / Cos | Best `l1_coef` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `d8_m24_r3` | `0.014` / `0.689` | `0.000` / `0.711` | `0.028` / `0.758` | `0.028` / `0.802` | `0.056` / `0.832` | `0.60` |
| `d16_m32_r2` | `0.000` / `0.645` | `0.042` / `0.769` | `0.885` / `0.956` | `0.927` / `0.950` | `0.917` / `0.948` | `0.40` |

### 2A.2 Smooth & Gated Activation Degradation Boundary (`d=8, m=24`, 5 Seeds — Honest Boundary)

| Activation Variant | `Tomography (R=2, in-dist)` F1 / $m_{\mathrm{rec}}/d$ | `Tomography (R=24, active)` F1 / $m_{\mathrm{rec}}/d$ | `TopK SAE` F1 | `L1 SAE` F1 | `Fourier-Stein` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `relu` | `0.992` / `3.00x` | `0.991` / `2.95x` | `0.883` | `0.075` | `0.422` |
| `softplus_b20` | `0.533` / `1.10x` | `0.996` / `3.00x` | `0.883` | `0.075` | `0.389` |
| `softplus_b5` | `0.000` / `0.00x` | `0.966` / `2.83x` | `0.883` | `0.075` | `0.304` |
| `softplus_b1` | `0.000` / `0.00x` | `0.181` / `0.33x` | `0.883` | `0.075` | `0.000` |
| `gelu` | `0.000` / `0.00x` | `0.703` / `1.65x` | `0.883` | `0.075` | `0.127` |
| `silu` | `0.000` / `0.00x` | `0.437` / `0.85x` | `0.883` | `0.075` | `0.000` |
| `swiglu_o2` | `0.000` / `0.00x` | `0.000` / `0.00x` | `0.883` | `0.075` | `0.060` |
| `swiglu_o3` | `0.000` / `0.00x` | `0.717` / `1.70x` | `0.883` | `0.075` | `0.060` |

### 2A.3 Complementary Dense/Isotropic Input Regime (`h ~ N(0, I_8)`, `m=24`, 5 Seeds)

- **`transverse_2nd_order`:** F1@0.95 = **`0.996`** (IQR `0.000`, `$m_{\mathrm{rec}}/d = 3.00x$`)
- **`fourier_stein`:** F1@0.95 = `0.422` (IQR `0.093`)
- **`sae_topk`:** F1@0.95 = `0.000` | **`sae_l1`:** `0.000` | **`pca_svd`:** `0.000` (all collapse without sparse input structure).

### 2A.4 Matched-$W_{\mathrm{eff}}$ Flat $L=2$ vs. Compositional $L=3$ Depth Classification (10 Twin Pairs Each, LOO Accuracy)

| Activation | Raw Max $\Delta W_{\mathrm{eff}}$ | OLS Gain Rescale Range | Held-Out OLS Rel Diff | Linear Probe AUC | 1st-Order $J^T J$ AUC | `L=2` Max Bend | `L=3` Min / Med Bend | Transverse Bending AUC / LOO Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `relu` | `0.00e+00` | `[0.408, 0.654]` | `0.0482` | `0.580` | `0.850` | `0.00000` | `0.00513` / `0.04641` | **`1.000`** / `0.950` |
| `gelu` | `0.00e+00` | `[0.406, 0.618]` | `0.0439` | `0.570` | `0.780` | `0.01074` | `0.00166` / `0.00411` | **`0.670`** / `0.700` |
| `swiglu` | `0.00e+00` | `[0.964, 4.673]` | `0.3323` | `0.500` | `0.800` | `0.00382` | `0.00000` / `0.00412` | **`0.915`** / `0.800` |
> *Footnote (`A4`):* `Raw Max Delta W_eff` measures pre-rescale algebraic matching `||W3 W2 W1 - W2_t W1_t||_F`; each `L=2` twin is then rescaled by `ols_gain_ratio` so empirical linear OLS Frobenius norms match `L=3` (eliminating linear-gain confounds). `LOO Acc` uses strict leave-one-pair-out threshold selection (zero in-sample threshold leakage).

### 2A.5 Negative Controls — Linear Null & Real Additive Noisy Linear+Gaussian Null (`5` Seeds)

- **A5a (Noise-Free OLS Linear Null with Covariance-Matched Gaussian Residual Check):** **`0`** false positive ridges across `5` seeds (`max = 0`; covariance-matched residual rel err `0.0483`).
- **A5b (Real Additive Covariance-Matched Gaussian Noise in `forward()` + `grad_proj()`):** **`0`** false positive ridges across `5` seeds (`max = 0`).

---

## 3. Experiment 2B — Grokking Phase Transition Tomography ($p \in \{97, 113\}$, Complete ReLU + GELU Control Matrix)

### 3.1 Architecture Phase Endpoints (3 Seeds `[11, 22, 33]`, ALL 4 Conditions per Architecture & Activation)

| Architecture & Condition | Memo Val Acc | Final Train Acc | Final Val Acc (mean / min) | Final Nanda Fourier-5 | Final Excluded Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mlp97_relu` / `grok` | `0.001` | `1.000` | `0.982` / `0.978` | `0.102` | `0.842` |
| `mlp97_relu` / `random_label` | `0.010` | `1.000` | `0.011` / `0.010` | `0.049` | `8.072` |
| `mlp97_relu` / `zero_wd` | `0.000` | `1.000` | `0.001` / `0.001` | `0.051` | `36.882` |
| `mlp97_relu` / `frozen_parallel` | `0.001` | `0.082` | `0.001` / `0.000` | `0.059` | `4.916` |
| `mlp97_gelu` / `grok` | `0.000` | `1.000` | `0.969` / `0.966` | `0.100` | `1.039` |
| `mlp97_gelu` / `random_label` | `0.007` | `1.000` | `0.010` / `0.009` | `0.050` | `8.380` |
| `mlp97_gelu` / `zero_wd` | `0.000` | `1.000` | `0.001` / `0.001` | `0.051` | `39.856` |
| `mlp97_gelu` / `frozen_parallel` | `0.000` | `0.050` | `0.000` / `0.000` | `0.069` | `4.913` |
| `tx113_relu` / `grok` | `0.006` | `1.000` | `1.000` / `1.000` | `0.982` | `8.419` |
| `tx113_relu` / `random_label` | `0.009` | `1.000` | `0.009` / `0.008` | `0.032` | `11.706` |
| `tx113_relu` / `zero_wd` | `0.001` | `1.000` | `0.001` / `0.001` | `0.035` | `61.300` |
| `tx113_relu` / `frozen_parallel` | `0.000` | `0.113` | `0.000` / `0.000` | `0.054` | `5.626` |
| `tx113_gelu` / `grok` | `0.002` | `1.000` | `0.999` / `0.997` | `0.955` | `6.676` |
| `tx113_gelu` / `random_label` | `0.008` | `0.999` | `0.009` / `0.008` | `0.033` | `12.311` |
| `tx113_gelu` / `zero_wd` | `0.001` | `1.000` | `0.001` / `0.000` | `0.048` | `65.994` |
| `tx113_gelu` / `frozen_parallel` | `0.000` | `0.037` | `0.000` / `0.000` | `0.064` | `5.686` |

### 3.2 Honest Two-Sample Welch Phase-Transition Separation ($\Delta = M_{\mathrm{final}} - M_{\mathrm{memo}}$, Full ReLU+GELU x 3 Controls)

> *Metric Definitions:* Two-sample Welch's $t$, Welch-Satterthwaite `df`, exact two-sided Welch $p$, exact two-sided permutation $p$ (never `0.0` at finite $n$), small-sample Hedges' $g$, per-seed grok delta signs (`+`/`-` consistent out of `n=3`), and `|Ctrl|/|Grok|` flatness ratio (`Flat` iff `<= 0.33`). `jac_input_variation` denotes the discrete cross-input Jacobian difference proxy `||J(x_{2k}) - J(x_{2k+1})||_F / (||J(x_{2k})||_F + ||J(x_{2k+1})||_F)`. Non-memoizing controls (`frozen_parallel`) are aligned to each paired grok seed's memorization checkpoint step.

| Arch / Control | Metric | Grok $\Delta$ (per-seed; sign) | Ctrl $\Delta$ (mean $\pm$ std) | Welch $t$ (`df`) | Welch $p$ / Perm $p$ | Hedges' $g$ | `|Ctrl|/|Grok|` | Strict Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp97_relu` vs `random_label` | `kappa2_neuron` | `[-0.0052, -0.0053, -0.0050]` (`3/3`) | `+0.00466` $\pm$ `0.00053` | `-30.94` (`2.30`) | `0.0005` / `0.1000` | `-20.16` | `0.91` | `SEP_ONLY` |
| `mlp97_relu` vs `random_label` | `skew_tok` | `[-0.0913, -0.0752, -0.1006]` (`3/3`) | `-0.00089` $\pm$ `0.00228` | `-11.68` (`2.12`) | `0.0058` / `0.1000` | `-7.61` | `0.01` | **PASS** |
| `mlp97_relu` vs `random_label` | `henrici_tok` | `[-0.0508, -0.0370, -0.0432]` (`3/3`) | `-0.00906` $\pm$ `0.00276` | `-8.09` (`2.63`) | `0.0063` / `0.1000` | `-5.27` | `0.21` | **PASS** |
| `mlp97_relu` vs `random_label` | `jac_input_variation` | `[+0.1464, +0.1194, +0.1230]` (`3/3`) | `+0.04046` $\pm$ `0.00581` | `+9.78` (`2.61`) | `0.0040` / `0.1000` | `+6.37` | `0.31` | **PASS** |
| `mlp97_relu` vs `random_label` | `fourier_top5_frac` | `[+0.0511, +0.0567, +0.0435]` (`3/3`) | `-0.00397` $\pm$ `0.00206` | `+13.60` (`2.38`) | `0.0026` / `0.1000` | `+8.86` | `0.08` | **PASS** |
| `mlp97_relu` vs `zero_wd` | `kappa2_neuron` | `[-0.0052, -0.0053, -0.0050]` (`3/3`) | `+0.00374` $\pm$ `0.00008` | `-92.23` (`3.18`) | `0.0000` / `0.1000` | `-60.08` | `0.73` | `SEP_ONLY` |
| `mlp97_relu` vs `zero_wd` | `skew_tok` | `[-0.0913, -0.0752, -0.1006]` (`3/3`) | `-0.00713` $\pm$ `0.00271` | `-10.78` (`2.18`) | `0.0063` / `0.1000` | `-7.02` | `0.08` | **PASS** |
| `mlp97_relu` vs `zero_wd` | `henrici_tok` | `[-0.0508, -0.0370, -0.0432]` (`3/3`) | `-0.00466` $\pm$ `0.00230` | `-9.31` (`2.44`) | `0.0057` / `0.1000` | `-6.07` | `0.11` | **PASS** |
| `mlp97_relu` vs `zero_wd` | `jac_input_variation` | `[+0.1464, +0.1194, +0.1230]` (`3/3`) | `+0.01620` $\pm$ `0.00826` | `+11.66` (`3.15`) | `0.0011` / `0.1000` | `+7.60` | `0.12` | **PASS** |
| `mlp97_relu` vs `zero_wd` | `fourier_top5_frac` | `[+0.0511, +0.0567, +0.0435]` (`3/3`) | `-0.00050` $\pm$ `0.00039` | `+13.31` (`2.01`) | `0.0054` / `0.1000` | `+8.67` | `0.01` | **PASS** |
| `mlp97_relu` vs `frozen_parallel` | `kappa2_neuron` | `[-0.0052, -0.0053, -0.0050]` (`3/3`) | `-0.04034` $\pm$ `0.00010` | `+341.74` (`3.63`) | `0.0000` / `0.1000` | `+222.64` | `7.84` | `SEP_ONLY` |
| `mlp97_relu` vs `frozen_parallel` | `skew_tok` | `[-0.0913, -0.0752, -0.1006]` (`3/3`) | `-0.00015` $\pm$ `0.00026` | `-11.96` (`2.00`) | `0.0069` / `0.1000` | `-7.79` | `0.00` | **PASS** |
| `mlp97_relu` vs `frozen_parallel` | `henrici_tok` | `[-0.0508, -0.0370, -0.0432]` (`3/3`) | `-0.00130` $\pm$ `0.00025` | `-10.66` (`2.01`) | `0.0086` / `0.1000` | `-6.95` | `0.03` | **PASS** |
| `mlp97_relu` vs `frozen_parallel` | `jac_input_variation` | `[+0.1464, +0.1194, +0.1230]` (`3/3`) | `+0.00204` $\pm$ `0.00018` | `+15.05` (`2.00`) | `0.0044` / `0.1000` | `+9.81` | `0.02` | **PASS** |
| `mlp97_relu` vs `frozen_parallel` | `fourier_top5_frac` | `[+0.0511, +0.0567, +0.0435]` (`3/3`) | `+0.00016` $\pm$ `0.00044` | `+13.13` (`2.02`) | `0.0056` / `0.1000` | `+8.55` | `0.00` | **PASS** |
| `mlp97_gelu` vs `random_label` | `kappa2_neuron` | `[-0.0012, -0.0006, -0.0002]` (`3/3`) | `+0.00188` $\pm$ `0.00032` | `-7.22` (`3.32`) | `0.0039` / `0.1000` | `-4.70` | `2.79` | `SEP_ONLY` |
| `mlp97_gelu` vs `random_label` | `skew_tok` | `[-0.0994, -0.1215, -0.0712]` (`3/3`) | `+0.00219` $\pm$ `0.00304` | `-6.79` (`2.06`) | `0.0195` / `0.1000` | `-4.43` | `0.02` | **PASS** |
| `mlp97_gelu` vs `random_label` | `henrici_tok` | `[-0.0488, -0.0338, -0.0282]` (`3/3`) | `-0.00500` $\pm$ `0.00161` | `-5.14` (`2.09`) | `0.0327` / `0.1000` | `-3.35` | `0.14` | **PASS** |
| `mlp97_gelu` vs `random_label` | `jac_input_variation` | `[+0.2395, +0.2117, +0.1895]` (`3/3`) | `+0.06244` $\pm$ `0.00984` | `+9.72` (`2.60`) | `0.0041` / `0.1000` | `+6.33` | `0.29` | **PASS** |
| `mlp97_gelu` vs `random_label` | `fourier_top5_frac` | `[+0.0543, +0.0470, +0.0331]` (`3/3`) | `-0.00760` $\pm$ `0.00137` | `+8.36` (`2.06`) | `0.0127` / `0.1000` | `+5.44` | `0.17` | **PASS** |
| `mlp97_gelu` vs `zero_wd` | `kappa2_neuron` | `[-0.0012, -0.0006, -0.0002]` (`3/3`) | `+0.00911` $\pm$ `0.00008` | `-32.06` (`2.09`) | `0.0007` / `0.1000` | `-20.89` | `13.53` | `SEP_ONLY` |
| `mlp97_gelu` vs `zero_wd` | `skew_tok` | `[-0.0994, -0.1215, -0.0712]` (`3/3`) | `-0.00876` $\pm$ `0.00249` | `-6.06` (`2.04`) | `0.0250` / `0.1000` | `-3.95` | `0.09` | **PASS** |
| `mlp97_gelu` vs `zero_wd` | `henrici_tok` | `[-0.0488, -0.0338, -0.0282]` (`3/3`) | `-0.00909` $\pm$ `0.00077` | `-4.52` (`2.02`) | `0.0447` / `0.1000` | `-2.94` | `0.25` | **PASS** |
| `mlp97_gelu` vs `zero_wd` | `jac_input_variation` | `[+0.2395, +0.2117, +0.1895]` (`3/3`) | `+0.03879` $\pm$ `0.00308` | `+11.99` (`2.06`) | `0.0062` / `0.1000` | `+7.81` | `0.18` | **PASS** |
| `mlp97_gelu` vs `zero_wd` | `fourier_top5_frac` | `[+0.0543, +0.0470, +0.0331]` (`3/3`) | `-0.00152` $\pm$ `0.00036` | `+7.44` (`2.00`) | `0.0175` / `0.1000` | `+4.85` | `0.03` | **PASS** |
| `mlp97_gelu` vs `frozen_parallel` | `kappa2_neuron` | `[-0.0012, -0.0006, -0.0002]` (`3/3`) | `-0.03504` $\pm$ `0.00017` | `+108.25` (`2.43`) | `0.0000` / `0.1000` | `+70.52` | `52.02` | `SEP_ONLY` |
| `mlp97_gelu` vs `frozen_parallel` | `skew_tok` | `[-0.0994, -0.1215, -0.0712]` (`3/3`) | `+0.00048` $\pm$ `0.00055` | `-6.72` (`2.00`) | `0.0214` / `0.1000` | `-4.38` | `0.01` | **PASS** |
| `mlp97_gelu` vs `frozen_parallel` | `henrici_tok` | `[-0.0488, -0.0338, -0.0282]` (`3/3`) | `-0.00031` $\pm$ `0.00022` | `-5.96` (`2.00`) | `0.0270` / `0.1000` | `-3.88` | `0.01` | **PASS** |
| `mlp97_gelu` vs `frozen_parallel` | `jac_input_variation` | `[+0.2395, +0.2117, +0.1895]` (`3/3`) | `+0.00018` $\pm$ `0.00016` | `+14.75` (`2.00`) | `0.0046` / `0.1000` | `+9.61` | `0.00` | **PASS** |
| `mlp97_gelu` vs `frozen_parallel` | `fourier_top5_frac` | `[+0.0543, +0.0470, +0.0331]` (`3/3`) | `-0.00015` $\pm$ `0.00018` | `+7.23` (`2.00`) | `0.0186` / `0.1000` | `+4.71` | `0.00` | **PASS** |
| `tx113_relu` vs `random_label` | `kappa2_block` | `[-0.1263, -0.2105, -0.2876]` (`3/3`) | `-0.01310` $\pm$ `0.00366` | `-4.18` (`2.01`) | `0.0523` / `0.1000` | `-2.72` | `0.06` | `FAIL` |
| `tx113_relu` vs `random_label` | `skew_tok` | `[+0.0426, -0.0287, -0.0849]` (`2/3`) | `+0.00006` $\pm$ `0.00011` | `-0.64` (`2.00`) | `0.5861` / `0.7000` | `-0.42` | `0.00` | `FAIL` |
| `tx113_relu` vs `random_label` | `henrici_res` | `[+0.2079, +0.1991, +0.3276]` (`3/3`) | `+0.00120` $\pm$ `0.00643` | `+5.86` (`2.03`) | `0.0269` / `0.1000` | `+3.82` | `0.00` | **PASS** |
| `tx113_relu` vs `random_label` | `henrici_tok` | `[-0.0121, -0.1216, -0.0147]` (`3/3`) | `+0.00028` $\pm$ `0.00656` | `-1.37` (`2.04`) | `0.3012` / `0.1000` | `-0.89` | `0.01` | `FAIL` |
| `tx113_relu` vs `random_label` | `jac_input_variation` | `[-0.0283, -0.0946, +0.0781]` (`2/3`) | `+0.01174` $\pm$ `0.00186` | `-0.53` (`2.00`) | `0.6490` / `0.7000` | `-0.35` | `0.79` | `FAIL` |
| `tx113_relu` vs `random_label` | `fourier_top5_frac` | `[+0.2914, +0.9188, +0.9296]` (`3/3`) | `-0.00172` $\pm$ `0.00061` | `+3.39` (`2.00`) | `0.0771` / `0.1000` | `+2.21` | `0.00` | `FAIL` |
| `tx113_relu` vs `zero_wd` | `kappa2_block` | `[-0.1263, -0.2105, -0.2876]` (`3/3`) | `-0.02146` $\pm$ `0.00089` | `-4.01` (`2.00`) | `0.0570` / `0.1000` | `-2.61` | `0.10` | `FAIL` |
| `tx113_relu` vs `zero_wd` | `skew_tok` | `[+0.0426, -0.0287, -0.0849]` (`2/3`) | `-0.00049` $\pm$ `0.00071` | `-0.63` (`2.00`) | `0.5942` / `0.7000` | `-0.41` | `0.02` | `FAIL` |
| `tx113_relu` vs `zero_wd` | `henrici_res` | `[+0.2079, +0.1991, +0.3276]` (`3/3`) | `+0.00209` $\pm$ `0.00192` | `+5.86` (`2.00`) | `0.0278` / `0.1000` | `+3.82` | `0.01` | **PASS** |
| `tx113_relu` vs `zero_wd` | `henrici_tok` | `[-0.0121, -0.1216, -0.0147]` (`3/3`) | `+0.00045` $\pm$ `0.00215` | `-1.38` (`2.00`) | `0.3004` / `0.1000` | `-0.90` | `0.01` | `FAIL` |
| `tx113_relu` vs `zero_wd` | `jac_input_variation` | `[-0.0283, -0.0946, +0.0781]` (`2/3`) | `+0.00655` $\pm$ `0.00141` | `-0.43` (`2.00`) | `0.7110` / `0.7000` | `-0.28` | `0.44` | `FAIL` |
| `tx113_relu` vs `zero_wd` | `fourier_top5_frac` | `[+0.2914, +0.9188, +0.9296]` (`3/3`) | `-0.00040` $\pm$ `0.00006` | `+3.38` (`2.00`) | `0.0774` / `0.1000` | `+2.20` | `0.00` | `FAIL` |
| `tx113_relu` vs `frozen_parallel` | `kappa2_block` | `[-0.1263, -0.2105, -0.2876]` (`3/3`) | `+0.00171` $\pm$ `0.00116` | `-4.50` (`2.00`) | `0.0459` / `0.1000` | `-2.93` | `0.01` | **PASS** |
| `tx113_relu` vs `frozen_parallel` | `skew_tok` | `[+0.0426, -0.0287, -0.0849]` (`2/3`) | `+0.00026` $\pm$ `0.00295` | `-0.65` (`2.01`) | `0.5833` / `0.7000` | `-0.42` | `0.01` | `FAIL` |
| `tx113_relu` vs `frozen_parallel` | `henrici_res` | `[+0.2079, +0.1991, +0.3276]` (`3/3`) | `+0.00111` $\pm$ `0.00499` | `+5.87` (`2.02`) | `0.0272` / `0.1000` | `+3.82` | `0.00` | **PASS** |
| `tx113_relu` vs `frozen_parallel` | `henrici_tok` | `[-0.0121, -0.1216, -0.0147]` (`3/3`) | `+0.01443` $\pm$ `0.01021` | `-1.75` (`2.11`) | `0.2160` / `0.1000` | `-1.14` | `0.29` | `FAIL` |
| `tx113_relu` vs `frozen_parallel` | `jac_input_variation` | `[-0.0283, -0.0946, +0.0781]` (`2/3`) | `+0.13473` $\pm$ `0.05318` | `-2.54` (`3.31`) | `0.0770` / `0.2000` | `-1.65` | `9.02` | `FAIL` |
| `tx113_relu` vs `frozen_parallel` | `fourier_top5_frac` | `[+0.2914, +0.9188, +0.9296]` (`3/3`) | `-0.00787` $\pm$ `0.00416` | `+3.42` (`2.00`) | `0.0759` / `0.1000` | `+2.23` | `0.01` | `FAIL` |
| `tx113_gelu` vs `random_label` | `kappa2_block` | `[-0.1247, -0.2022, -0.1869]` (`3/3`) | `+0.01100` $\pm$ `0.01768` | `-7.06` (`2.72`) | `0.0080` / `0.1000` | `-4.60` | `0.06` | **PASS** |
| `tx113_gelu` vs `random_label` | `skew_tok` | `[-0.0448, -0.0856, -0.0888]` (`3/3`) | `+0.00103` $\pm$ `0.00086` | `-5.22` (`2.00`) | `0.0346` / `0.1000` | `-3.40` | `0.01` | **PASS** |
| `tx113_gelu` vs `random_label` | `henrici_res` | `[+0.1879, +0.2145, +0.2062]` (`3/3`) | `-0.01272` $\pm$ `0.01167` | `+20.82` (`3.91`) | `0.0000` / `0.1000` | `+13.57` | `0.06` | **PASS** |
| `tx113_gelu` vs `random_label` | `henrici_tok` | `[-0.0777, -0.0876, -0.1305]` (`3/3`) | `-0.00962` $\pm$ `0.01130` | `-5.10` (`2.63`) | `0.0199` / `0.1000` | `-3.32` | `0.10` | **PASS** |
| `tx113_gelu` vs `random_label` | `jac_input_variation` | `[+0.0258, -0.0514, +0.1475]` (`2/3`) | `+0.02323` $\pm$ `0.01170` | `+0.30` (`2.05`) | `0.7931` / `0.8000` | `+0.19` | `0.57` | `FAIL` |
| `tx113_gelu` vs `random_label` | `fourier_top5_frac` | `[+0.8404, +0.9246, +0.8827]` (`3/3`) | `-0.00210` $\pm$ `0.00093` | `+36.39` (`2.00`) | `0.0008` / `0.1000` | `+23.70` | `0.00` | **PASS** |
| `tx113_gelu` vs `zero_wd` | `kappa2_block` | `[-0.1247, -0.2022, -0.1869]` (`3/3`) | `-0.01761` $\pm$ `0.00233` | `-6.47` (`2.01`) | `0.0227` / `0.1000` | `-4.22` | `0.10` | **PASS** |
| `tx113_gelu` vs `zero_wd` | `skew_tok` | `[-0.0448, -0.0856, -0.0888]` (`3/3`) | `-0.00064` $\pm$ `0.00091` | `-5.10` (`2.01`) | `0.0361` / `0.1000` | `-3.32` | `0.01` | **PASS** |
| `tx113_gelu` vs `zero_wd` | `henrici_res` | `[+0.1879, +0.2145, +0.2062]` (`3/3`) | `+0.00180` $\pm$ `0.00260` | `+25.13` (`2.15`) | `0.0011` / `0.1000` | `+16.37` | `0.01` | **PASS** |
| `tx113_gelu` vs `zero_wd` | `henrici_tok` | `[-0.0777, -0.0876, -0.1305]` (`3/3`) | `+0.00220` $\pm$ `0.00311` | `-6.19` (`2.05`) | `0.0237` / `0.1000` | `-4.03` | `0.02` | **PASS** |
| `tx113_gelu` vs `zero_wd` | `jac_input_variation` | `[+0.0258, -0.0514, +0.1475]` (`2/3`) | `+0.00630` $\pm$ `0.00387` | `+0.59` (`2.01`) | `0.6137` / `0.7000` | `+0.39` | `0.16` | `FAIL` |
| `tx113_gelu` vs `zero_wd` | `fourier_top5_frac` | `[+0.8404, +0.9246, +0.8827]` (`3/3`) | `+0.00052` $\pm$ `0.00227` | `+36.24` (`2.01`) | `0.0007` / `0.1000` | `+23.61` | `0.00` | **PASS** |
| `tx113_gelu` vs `frozen_parallel` | `kappa2_block` | `[-0.1247, -0.2022, -0.1869]` (`3/3`) | `+0.00598` $\pm$ `0.00302` | `-7.46` (`2.02`) | `0.0170` / `0.1000` | `-4.86` | `0.03` | **PASS** |
| `tx113_gelu` vs `frozen_parallel` | `skew_tok` | `[-0.0448, -0.0856, -0.0888]` (`3/3`) | `+0.00035` $\pm$ `0.00362` | `-5.12` (`2.09`) | `0.0330` / `0.1000` | `-3.34` | `0.00` | **PASS** |
| `tx113_gelu` vs `frozen_parallel` | `henrici_res` | `[+0.1879, +0.2145, +0.2062]` (`3/3`) | `-0.02071` $\pm$ `0.00648` | `+25.69` (`2.86`) | `0.0002` / `0.1000` | `+16.74` | `0.10` | **PASS** |
| `tx113_gelu` vs `frozen_parallel` | `henrici_tok` | `[-0.0777, -0.0876, -0.1305]` (`3/3`) | `-0.03508` $\pm$ `0.00173` | `-3.92` (`2.02`) | `0.0587` / `0.1000` | `-2.55` | `0.36` | `FAIL` |
| `tx113_gelu` vs `frozen_parallel` | `jac_input_variation` | `[+0.0258, -0.0514, +0.1475]` (`2/3`) | `+0.02164` $\pm$ `0.00210` | `+0.33` (`2.00`) | `0.7744` / `0.7000` | `+0.21` | `0.53` | `FAIL` |
| `tx113_gelu` vs `frozen_parallel` | `fourier_top5_frac` | `[+0.8404, +0.9246, +0.8827]` (`3/3`) | `-0.00231` $\pm$ `0.00099` | `+36.39` (`2.00`) | `0.0007` / `0.1000` | `+23.71` | `0.00` | **PASS** |

### 3.3 Causal Neuron Ablation Faithfulness on Grokked Models (3 Seeds — Higher Drop AUC = Sharper Disruption)

| Architecture | `tdt_curv` Drop AUC | `eap_1st_margin` Drop AUC | `sym_jtj` Drop AUC | `magnitude` Drop AUC | `random` Drop AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mlp97_relu` | `0.2746` | `0.2361` | `0.2623` | `0.2666` | `0.2369` |
| `mlp97_gelu` | `0.3285` | `0.3227` | `0.3174` | `0.3230` | `0.2854` |
| `tx113_relu` | `0.5786` | `0.6365` | `0.5629` | `0.5647` | `0.2329` |
| `tx113_gelu` | `0.4296` | `0.4298` | `0.3856` | `0.3716` | `0.1082` |

---

## 4. Honest Boundary & Failure-Ceiling Diagnosis

1. **Superposition vs. Matched-Budget SAE Boundary:** Across exact preregistered ReLU grids d in {16, 32} (plus d=8 anchors), 2nd-order Transverse Tomography breaks the linear rank wall cleanly at m/d=2 and m/d=4 (d=16 m=64: 4.00x; d=32 m=128: 2.04x) at 263x (d=16,m=32) to 238x (d=32,m=64) fewer uniform FLOPs than oracle-m/k TopK SAE, dominates dense isotropic inputs where SAEs collapse, and separates OLS-gain-matched L=2 vs L=3 twins (ROC-AUC=1.000 / LOO-Acc=0.950 on ReLU, 0.915 on SwiGLU, 0.670 on GELU; linear probe at chance). HOWEVER, TWO genuine failure ceilings are exposed: (1) High-density hyperplane crowding at m/d=8 degrades TDT on d=16 m=128 (3.05x vs TopK SAE 7.19x) and collapses TDT at d=32 m=256 (0.68x vs TopK SAE 7.72x) as multiple kinks overlap within one ray step; (2) Under bounded in-distribution radius (R=2.0) on smooth activations (Softplus beta<=5, GELU F1=0.000, SiLU, SwiGLU), overlapping 2nd-order bumps wash out rank-1 purity and TopK SAE on sparse inputs (F1=0.883) WINS decisively.
2. **SwiGLU Quadratic-Gate Order-3 Requirement:** Self-gated SwiGLU(z)=z*SiLU(z) is asymptotically quadratic (piecewise-constant 2nd derivative), so 2nd-order curvature peaks fail (F1=0.000 even at R=24); lifting to 3rd-order gradient finite differences (Delta^2 grad F) recovers superposed ridges at large R (F1=0.717).
3. **Grokking Welch Statistical Honesty & Causal Nuance:** Under honest two-sample Welch's t-tests (|t|>=3, two-sided p<0.05, 100% cross-seed sign consistency, and control flatness |ctrl_delta|<=0.33*|grok_delta|) across ALL 4 (arch, act) pairs (MLP-97 & TX-113, ReLU & GELU) x ALL 3 controls (random_label, zero_wd, frozen_parallel) with ZERO post-hoc OR clauses, G3_WELCH_PHASE_SEPARATION achieves status PARTIAL (13/24 strict clauses passed: kappa_2 4/12, skew_tok 9/12; separation-only without flatness: 19/24). Specifically, frozen_parallel violates flatness on layer-norm kappa_2 because freezing input weights while decaying readout weights shifts the series ratio ||w_1||/||w_2||, and n=3 cross-seed variance in TX-113 macro block kappa_2 limits Welch significance where earlier one-sided control-only z-scores overclaimed. On causal neuron ablation, 2nd-order TDT curvature achieves TX-113 ReLU=0.5786 (vs EAP 0.6365, Mag 0.5647), TX-113 GELU=0.4296 (vs EAP 0.4298), MLP-97 ReLU=0.2746 (vs Sym-J^TJ 0.2623, Mag 0.2666), and MLP-97 GELU=0.3285 (vs Mag 0.3230).
