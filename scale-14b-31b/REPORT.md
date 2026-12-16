# 14B-31B Transverse Interpretability Scale-Up Report

- **Schema:** `transverse_interp_scale_14b_31b.v1`
- **Overall Outcome:** **`MIXED_PARTIAL_FALSIFICATION_AT_SCALE`** (`1/3` preregistered gates promoted; `engineering_integrity_passed=True`)
- **Payload SHA-256:** `sha256:009cc071bb5397bcd3d5b2e150578c6f588effec9a1b45d57ee6358fe2ead399`
- **Disjoint Aligned Corpus:** `Train=6952` / `Val=1721` / `Test=3381` 1-to-1 aligned tokens (`word_overlap=0`, `stem4_overlap=0`, `passage_overlap=0`)
- **Compute & Spend:** `NVIDIA H200 141GB`, `wall=839.2s`, estimated spend **`$1.0584`** (cap `<= $2.50`, `HF_HUB_OFFLINE=True`, `volume_read_only=True`, `$0` re-download)
- **NVML Energy Telemetry:** `avg_power=284.42 W`, `energy=66.3008 Wh`, `peak_temp=59.0 C`, `max_vram=106.25 GiB`, `throttle_mask=0x5` (`GpuIdle|SwPowerCap`; `fatal_hw_bits=0x0`), `telemetry_complete=True`

> *Energy Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## 1. Preregistered Kill-Gate Summary (Zero Waivers)

| Kill Gate | Status | Key Measured Evidence |
| :--- | :---: | :--- |
| **Gate 1: `W_white` Alignment (`>= 50%` closure, `<= 5%` shuffled null)** | **`PROMOTE`** | `mean_cf_closure=90.85%`, `min_cf_closure=88.34%`, `max_shuffled=-58.90%`, `beats_nulls=True` |
| **Gate 2: Gemma-4 Non-Normality KV-Sharing Drop (`>= 2.0x`)** | **`NOT_APPLICABLE`** | `transfer_criterion_met=False` (`outcome=architecture_absence_zero_kv_shared_layers`); `26B=NOT_APPLICABLE` (`kv_present=False`), `31B=NOT_APPLICABLE` (`kv_present=False`) |
| **Gate 3: `Had.16.3` vs `Block-H4` Peak Drop (`14B-31B`)** | **`FALSIFIED_AT_SCALE`** | `wins_vs_h4=1/3`, `wins_vs_rand_orth=0/3` (`spec_drift_wins=3/3`), `mean_clamped_drop: Had.16.3=0.0361 vs Block-H4=0.0403 vs RandOrth16=0.0000` |

## 2. Per-Model Architecture, Spectrum (`PR`, `kappa_64`), & Commutator Non-Normality (`henrici_nn`)

| Model | Layers | Hidden | MoE | KV-Shared | Mean `PR` | Median `kappa_64` | Scaled Commutator `henrici_nn` (IOI / Prose) | Unscaled `henrici_nn_unscaled` (IOI / Prose) | KV Boundary Ratio (IOI) | E2B-Frac Ratio Scaled / Unscaled (IOI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-14B` | `40` | `5120` | `False` | `0` | `12.59` | `77087.7` | `0.1320` / `0.1343` | `0.1320` / `0.1343` | `NOT_APPLICABLE` (`0` KV-shared layers) | `0.44x` (`p=0.9525`) / `0.44x` (`p=0.9525`) |
| `google/gemma-4-26B-A4B-it` | `30` | `2816` | `True` | `0` | `33.90` | `54.6` | `0.3481` / `0.3463` | `0.5289` / `0.5276` | `NOT_APPLICABLE` (`0` KV-shared layers) | `0.95x` (`p=0.5957`) / `1.03x` (`p=0.1864`) |
| `google/gemma-4-31B-it` | `60` | `5376` | `False` | `0` | `49.34` | `49.5` | `0.3404` / `0.3407` | `0.5102` / `0.5172` | `NOT_APPLICABLE` (`0` KV-shared layers) | `0.89x` (`p=0.7486`) / `1.02x` (`p=0.3668`) |

- **Non-Normality Operator & `layer_scalar` Note:** The `henrici_nn_*` fields in `results.json` measure the dimensionless **normalized Frobenius commutator non-normality** $\nu_{\mathrm{comm}}(J) = \|J J^T - J^T J\|_F / (\|J\|_F^2 + 10^{-12})$ on the $8 \times 8$ QR-projected residual update Jacobian $J_\Delta = Q (\partial(y - h)/\partial h) Q^T$ (scale-invariant in $J \mapsto cJ$, $0$ iff $J$ is normal, bounded by $\sqrt{2}$ for real matrices). This is mathematically distinct from both the classical Schur Henrici departure $\Delta_F(J)/\|J\|_F = \sqrt{\|J\|_F^2 - \sum_i |\lambda_i|^2}/\|J\|_F \in [0, 1]$ (also computed in `analyze_projected_jacobian_np` for CPU pre-flight and future runs) and the unnormalized square-root commutator norm $\|J^T J - J J^T\|_F^{1/2}$ (which carries linear Jacobian units). On Gemma-4 ($y = s(h + f(h))$), small `layer_scalar` $s \ll 1$ causes $(s - 1)I$ to dominate $\|J_\Delta\|_F^2$ and depresses scaled $\nu_{\mathrm{comm}}(J_\Delta)$; removing the scalar via $J_u = (J_\Delta - (s - 1)I)/s$ yields `henrici_nn_*_unscaled`, which stays flat across layers (fractional-split ratios remain ~1.0x after unscaling, while Gate 2 itself is `NOT_APPLICABLE` rather than measured falsification because both larger Gemmas have `0` KV-shared layers):
  - `Qwen/Qwen3-14B` (`layer_scalar` range `[1.000000, 1.000000]`, L0 `s=1.000000`): scaled IOI/Prose=`0.516968`/`0.515368` vs unscaled=`0.516968`/`0.515368`
  - `google/gemma-4-26B-A4B-it` (`layer_scalar` range `[0.070312, 0.816406]`, L0 `s=0.070312`): scaled IOI/Prose=`0.000052`/`0.000028` vs unscaled=`0.571210`/`0.686573`
  - `google/gemma-4-31B-it` (`layer_scalar` range `[0.036377, 0.992188]`, L0 `s=0.089355`): scaled IOI/Prose=`0.000004`/`0.000013` vs unscaled=`0.652490`/`1.043750`

## 3. Cross-Family & Intra-Family Alignment (`W_white` vs `sR` vs `W_lin` + Nulls)

| Ordered Pair | `sR` $R^2$ | `W_white` $R^2$ | `W_lin` $R^2$ | `RandOrth` $R^2$ | `RandWhite` $R^2$ | `W_white` Closure | `Unit` Closure | `Shuffled` Null | Von Neumann Ceil |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_14b_to_gemma4_26b` | `0.0139` | `0.3369` | `0.3795` | `-0.0867` | `-0.2719` | **`88.34%`** | `91.02%` | `-71.92%` | `0.3689` |
| `gemma4_26b_to_qwen3_14b` | `0.0021` | `0.6728` | `0.7192` | `-0.1380` | `-0.4515` | **`93.53%`** | `93.98%` | `-58.90%` | `0.3689` |
| `qwen3_14b_to_gemma4_31b` | `-0.0011` | `0.3407` | `0.3854` | `-0.1506` | `-0.2818` | **`88.43%`** | `93.91%` | `-82.62%` | `0.3428` |
| `gemma4_31b_to_qwen3_14b` | `0.0063` | `0.7072` | `0.7593` | `-0.1405` | `-0.7617` | **`93.08%`** | `93.38%` | `-88.55%` | `0.3428` |
| `gemma4_26b_to_gemma4_31b` | `0.1052` | `0.2809` | `0.3852` | `-0.5816` | `-0.2427` | **`62.75%`** | `65.43%` | `-159.02%` | `0.9712` |
| `gemma4_31b_to_gemma4_26b` | `0.1501` | `0.2264` | `0.3964` | `-0.3148` | `-0.5517` | **`31.01%`** | `32.12%` | `-291.19%` | `0.9712` |

## 4. `PolymerLean` Character-Count & `Had.16.3` vs `Block-H4` vs `RandOrth16` (`4.50 bpw`, `g=32`)

| Model | BF16 `V_r` max (Layer, NV) | `Had.16.3` Drop (`Signed` / `|Err|`) / `r` / SQNR | `Block-H4` Drop (`Signed` / `|Err|`) / `r` / SQNR | `RandOrth16` Drop (`Signed` / `|Err|`) / `r` / SQNR | Had Beats `H4` / `RandOrth` (Drop) | Peak Cov Spec Drift (`Had` / `H4` / `Rand`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-14B` | `0.5015` (`L39`, `True`) | `0.0000` (`+2.65%` / `0.0265`) / `0.9992` / `20.28 dB` | `0.0000` (`+5.94%` / `0.0594`) / `0.9978` / `20.22 dB` | `0.0000` (`+5.35%` / `0.0535`) / `0.9982` / `20.23 dB` | `False` / `False` | `0.5301` / `0.6179` / `0.5119` |
| `google/gemma-4-26B-A4B-it` | `0.2566` (`L9`, `True`) | `0.0000` (`+1.28%` / `0.0128`) / `0.9834` / `20.27 dB` | `0.0000` (`+3.40%` / `0.0340`) / `0.8957` / `20.22 dB` | `0.0000` (`+0.48%` / `0.0048`) / `0.9141` / `20.24 dB` | `False` / `False` | `0.5972` / `0.9148` / `0.4951` |
| `google/gemma-4-31B-it` | `0.3043` (`L59`, `True`) | `0.1083` (`-10.83%` / `0.1083`) / `0.9952` / `20.28 dB` | `0.1208` (`-12.08%` / `0.1208`) / `0.9971` / `20.21 dB` | `0.0000` (`+9.03%` / `0.0903`) / `0.9895` / `20.23 dB` | `True` / `False` | `0.3480` / `0.5048` / `0.4380` |

## 5. Unnormalized `H_4`/`H_16`/`Had.16.3` vs Normalized `H_8` BF16 Cast-Error Probe

| Transform | Dim | Unnormalized? | BF16 Matrix Ortho Error `||Q Q^T - I||_F` | Max Entry Cast Error |
| :--- | :---: | :---: | :---: | :---: |
| `H4_unnorm` | `4` | `True` | `0.00000000` | `0.00000000` |
| `H4_norm` | `4` | `False` | `0.00000000` | `0.00000000` |
| `H16_unnorm` | `16` | `True` | `0.00000000` | `0.00000000` |
| `H16_norm` | `16` | `False` | `0.00000000` | `0.00000000` |
| `Had163_unnorm` | `16` | `True` | `0.00000000` | `0.00000000` |
| `Had163_norm` | `16` | `False` | `0.00000000` | `0.00000000` |
| `H8_unnorm` | `8` | `True` | `0.00000000` | `0.00000000` |
| `H8_norm` | `8` | `False` | `0.00060422` | `0.00003777` |

## 6. Gemma-4 `512.0` Proportional RoPE Parity Verification

- `google/gemma-4-26B-A4B-it`: `head_dim_full=512`, `partial_rotary_factor=0.25`, `rope_theta=1000000.0`, `max_abs_err=4.300e-08`, `parity_ok=True`; sliding layers (`25/30`) used model `rotary_emb(..., 'sliding_attention')` consistently by construction (explicit sliding-branch `inv_freq` assertion added for CPU pre-flight and future GPU runs)
- `google/gemma-4-31B-it`: `head_dim_full=512`, `partial_rotary_factor=0.25`, `rope_theta=1000000.0`, `max_abs_err=4.300e-08`, `parity_ok=True`; sliding layers (`50/60`) used model `rotary_emb(..., 'sliding_attention')` consistently by construction (explicit sliding-branch `inv_freq` assertion added for CPU pre-flight and future GPU runs)

## 7. Measurement Conventions & Scope Notes

- **Even-Length Median (`kappa_64`):** Reported `Median kappa_64` in §2 uses the exact conventional midpoint average for even layer counts (`0.5 * (x[n/2 - 1] + x[n/2])`).
- **Residual Anisotropy (`mean_abs_cos`):** Computed in `run_modal_scale.py` as a deterministic prefix proxy over up to the first `64` token rows per length-grouped batch.
- **Quantization Weight SQNR:** Computed in FP32 comparing pre-quantization weights `blk` against FP32 dequantized weights `deq` before BF16 cast-back (consistent between GPU runner and CPU reference).
- **Von Neumann Isotropic Ceiling:** Exact orthogonal Procrustes $R^2$ upper bound when `d_src <= d_dst` and a heuristic singular-value inner-product proxy when `d_src > d_dst` (never exceeded empirically).
- **Gate-3 Clamped Drop vs Signed Change & Peak Layer Context:** `cr_peak_rel_drop = max(0, (V_r^BF16 - V_r^Q) / V_r^BF16)` clamps post-quant `V_r` increases to `0.0000` (so signed `%` change and `|Err|` are shown alongside clamped drops in §4, together with `Had.16.3` vs `RandOrth16` `wins=0/3`). On `google/gemma-4-26B-A4B-it` peak layer `L9`, `v_r=0.256628` exceeds its permutation nulls (`perm99_r=0.234577`, `count_preserving_r99=0.224084`), while `v_c=0.537824` and `v_decoy_wc=0.662427` remain larger than `v_r`.
