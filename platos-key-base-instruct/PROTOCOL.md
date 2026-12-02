# Arm 3B Study Protocol: Base $\leftrightarrow$ Instruct Geometric Bridge ("Plato's Key"), Curl Tracking & Zero-Shot Grafting

## 1. Scope & Research Objectives

This module tests geometric representation bridging and zero-shot cross-model hidden-state grafting between **`Qwen2.5-1.5B` Base** and **`Qwen2.5-1.5B-Instruct`** (`L=28`, `H=1536`, `SwiGLU`, shared tokenizer, shared initialization) across both directions (`base_to_inst` and `inst_to_base`):

1. **Held-Out Geometric Bridges & Matched Nulls (`G1_GEOMETRIC_BRIDGE`):**
   - Compares `Identity`, `MeanShift`, Orthogonal Procrustes (`sR`), Unconstrained Ridge (`W_lin`), and Oblique Biorthogonal Spectral+Skew Bridge (`P_obl = R_k L_k^T` via Real Schur + Sylvester, plus `Obl-Sym` and `Obl-Skew` ablations) against `RandOrth`, `LayerPerm`, and `PairPerm` nulls across all `28` layers.
   - Enforces layer-autocorrelation-adjusted inference across adjacent transformer depths (`n = 28`): lag-1 autocorrelation `ac1`, effective sample size `n_eff`, Newey-West/Bartlett HAC (`L=3`), and Circular/Moving Block Bootstrap (`CBB`/`MBB`, `b=5`) alongside explicit `rank_k_eff == m_eff` subspace-Ridge degeneracy auditing.

2. **Layer-Wise Post-Training Curl / SwiGLU `D3` Tracking & `mKNN` Crossover (`G2_CURL_SHIFT_TRACKING`):**
   - Tests Spearman rank correlation (`|rho_s| >= 0.45`, block-permutation & circular-shift Holm `p < 0.05` with consistent sign in both directions) between layer-wise tomography shifts (`skew_ratio`, `full_d_skew_tan`, `henrici_nn`, `d3_bending`, `gate_up_comm`) and bridge error gaps (`R^2` gap and `KL` gap).
   - Measures the depth profile of mutual $k$-nearest neighbors `mKNN(k=10)` against actual zero-shot counterfactual factual-swap accuracy across all `28` layers.

3. **Zero-Shot Cross-Model Hidden-State Grafting (`G3_ZERO_SHOT_GRAFTING`):**
   - Evaluates last-token (`last_pos`) hidden-state injection from donor to recipient across all `28` layers, using validation-selected `l_val*` (`L5..L22`, zero test leakage) as well as middle-layer averages (`L5..L22`) and deep-layer (`L22..L27`) self-swap ceilings (`KL`, Top-1 agreement, clean factual/IOI accuracy, and counterfactual factual/IOI swap accuracy).

4. **Guarded Runtime, CPU RAM, NVML & Hygiene (`G4_RUNTIME_NVML_HYGIENE`):**
   - Strict 1-model-per-process guarded GPU execution (`peak VRAM <= 6.5 GiB`, `peak CPU RSS < 2.5 GiB`, `alloc == 0`, parent post-exit `nvidia-smi < 50 MiB`), private `0700` `O_NOFOLLOW` ephemeral staging strictly outside the repository, real NVML telemetry + disclaimer, and strict-type offline CPU re-derivation.
   - *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

## 2. Verification Gates

| Gate ID | Acceptance Criterion |
| :--- | :--- |
| `G1_GEOMETRIC_BRIDGE` | Bridges beat matched nulls (`|d| >= 0.8`, Holm `p < 0.01`) AND oblique `P_obl` beats `sR` by `>= +0.02 R^2` / `>= 5%` NMSE under autocorrelation-adjusted inference without degenerating to `I_m`. |
| `G2_CURL_SHIFT_TRACKING` | At least one layer-wise curl/non-normality/SwiGLU-D3 shift predictor clears `|rho_s| >= 0.45` and Holm `p < 0.05` with consistent sign in both directions. |
| `G3_ZERO_SHOT_GRAFTING` | Validation-selected layer clears functional grafting (`KL <= 0.50`, Top-1 `>= 70%`, clean acc `>= 70%`, counterfactual swap `>= 25%`, null swap `<= 10%`) AND oblique beats Procrustes (`>= 10%` KL reduction, Holm `p < 0.01`). |
| `G4_RUNTIME_NVML_HYGIENE` | Guarded GPU/CPU limits, NVML telemetry, anchored sibling/protocol SHAs, zero temp artifacts, and strict offline parity. |
