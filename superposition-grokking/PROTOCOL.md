# Arm 2 Study Protocol: Superposition Beyond the Linear Rank Wall & Grokking Phase-Transition Tomography

## 1. Scope & Research Objectives

This module evaluates **Transverse Defect Tomography** in controlled, strictly deterministic CPU-only synthetic and algorithmic regimes (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`), comparing head-to-head against matched-budget Sparse Autoencoders (SAEs) and first-order / spectral baselines while explicitly mapping empirical failure ceilings.

### Experiment 2A — Superposition Recovery Past the Linear Rank Wall ($m > d$)
- **Core Grid:** $d \in \{16, 32\}$ with ratios $m/d \in \{2, 4, 8\}$ plus $d = 8$ anchors ($m/d \in \{2, 3, 4, 8\}$), `5` held-out seeds `[101, 202, 303, 404, 505]`.
- **Baselines (with explicit query/oracle access disclosure):**
  - `transverse_2nd_order` (active black-box ray probes + 2-projection VJP, zero knowledge of $m$ or $k$)
  - `sae_topk` (passive sparse activation buffer, oracle $m$ and $k$)
  - `sae_l1` (passive sparse activation buffer, oracle $m$, validated with `l1_coef` sensitivity sweep)
  - `fourier_stein` (active Gaussian VJP probes)
  - `jac_1st_order_jtj`, `linear_ols_probe`, `pca_svd` (rank-$\le d$ linear/1st-order baselines)
- **Boundary & Negative Controls:**
  - Smooth & gated activation sweep (`relu`, `softplus` $\beta \in \{20, 5, 1\}$, `gelu`, `silu`, `swiglu_o2`, `swiglu_o3`) at bounded in-distribution radius ($R=2$) vs. active radius ($R=24$).
  - Dense isotropic input regime ($h \sim \mathcal{N}(0, I_8)$, $m=24$) where sparsity-dependent SAEs collapse.
  - Matched-$W_{\mathrm{eff}}$ + OLS-gain-matched flat $L=2$ vs. compositional $L=3$ depth twins (`10` twin pairs each across `relu`, `gelu`, `swiglu`, leave-one-pair-out accuracy).
  - Noise-free OLS linear null & additive covariance-matched Gaussian noise null (`0` false-positive ridges required).

### Experiment 2B — Grokking Phase-Transition Tomography ($p \in \{97, 113\}$)
- **Architectures:** 2-layer MLP on modular addition ($p=97$, `ReLU` and `GELU`) and 1-layer Transformer ($p=113$, zero-commutativity-leak split, `ReLU` and `GELU`), `3` seeds `[11, 22, 33]`.
- **Controls (all 3 required per architecture and activation):** `random_label`, `zero_wd`, and `frozen_parallel`.
- **Strict Two-Sample Inference (Zero Post-Hoc OR Clauses):**
  - Two-sample Welch's $t$ ($|t| \ge 3.0$, two-sided Welch $p < 0.05$), exact two-sided permutation $p$, small-sample Hedges' $g$, `100%` cross-seed grokking delta sign consistency, and control flatness $|\Delta_{\mathrm{ctrl}}| \le 0.33 |\Delta_{\mathrm{grok}}|$.
  - Causal neuron ablation drop-AUC comparison across `tdt_curv`, `eap_1st_margin`, `sym_jtj`, `magnitude`, and `random`.

## 2. Verification Gates

| Gate ID | Acceptance Criterion |
| :--- | :--- |
| `G1_SUPERPOSITION_RECOVERY` | Breaks rank wall past linear baselines across $d \in \{8,16,32\}$, separates $L=2$ vs. $L=3$ twins, passes linear/noisy nulls (`0` FP), and logs crowding & smooth-$\beta$ failure boundaries honestly. |
| `G2_GROKKING_TRAJECTORIES` | All 4 `(arch, activation)` grokking models generalize cleanly while all 12 control runs fail to grok. |
| `G3_WELCH_PHASE_SEPARATION` | Strict Welch + sign-consistency + control-flatness matrix across `24` `(arch, act, control, metric)` clauses (honestly reports `PARTIAL` whenever any clause fails flatness or variance bounds). |
| `G4_HYGIENE_REPRODUCIBILITY` | Strict JSON/report re-derivation from raw arrays, `O_NOFOLLOW` atomic I/O, zero weights/binaries/bare asserts/leaks. |
