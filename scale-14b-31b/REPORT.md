# 14B-31B Transverse Interpretability Scale-Up Report

- **Schema:** `transverse_interp_scale_14b_31b.v1`
- **Overall Outcome:** **`MIXED_PARTIAL_FALSIFICATION_AT_SCALE`** (`1/3` preregistered gates promoted; `engineering_integrity_passed=True`)
- **Payload SHA-256:** `sha256:27cfc9fc658ecc11015724eb1fe1d4dc6c9a31d39419b3c8562c70c12aa00468`
- **Disjoint Aligned Corpus:** `Train=6952` / `Val=1721` / `Test=3381` 1-to-1 aligned tokens (`word_overlap=0`, `stem4_overlap=0`, `passage_overlap=0`)
- **Compute & Spend:** `NVIDIA H200 141GB`, `wall=839.2s`, estimated spend **`$1.0584`** (cap `<= $3.00`, `HF_HUB_OFFLINE=True`, `volume_read_only=True`, `$0` re-download)
- **NVML Energy Telemetry:** `avg_power=284.42 W`, `energy=66.3008 Wh`, `peak_temp=59.0 C`, `max_vram=106.25 GiB`, `telemetry_complete=True`

> *Energy Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## 1. Preregistered Kill-Gate Summary (Zero Waivers)

| Kill Gate | Status | Key Measured Evidence |
| :--- | :---: | :--- |
| **Gate 1: `W_white` Alignment (`>= 50%` closure, `<= 5%` shuffled null)** | **`PROMOTE`** | `mean_cf_closure=90.85%`, `min_cf_closure=88.34%`, `max_shuffled=-58.90%`, `beats_nulls=True` |
| **Gate 2: Gemma-4 Henrici KV-Sharing Drop (`>= 2.0x`)** | **`FALSIFIED_AT_SCALE`** | `26B_kv_present=False` (`transfers=False`), `31B_kv_present=False` (`transfers=False`) |
| **Gate 3: `Had.16.3` vs `Block-H4` Peak Drop (`14B-31B`)** | **`FALSIFIED_AT_SCALE`** | `wins=1/3` (`spec_drift_wins=3/3`), `mean_drop: Had.16.3=0.0361 vs Block-H4=0.0403 vs RandOrth16=0.0000` |

## 2. Per-Model Architecture, Spectrum (`PR`, `kappa_64`), & Henrici Non-Normality

| Model | Layers | Hidden | MoE | KV-Shared | Mean `PR` | Median `kappa_64` | Mean `Henrici` (IOI / Prose) | KV Boundary Ratio (IOI) | E2B-Frac Ratio (IOI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-14B` | `40` | `5120` | `False` | `0` | `12.59` | `87197.0` | `0.1320` / `0.1343` | `N/A (0 KV-shared layers)` | `0.44x` (`p=0.9525`) |
| `google/gemma-4-26B-A4B-it` | `30` | `2816` | `True` | `0` | `33.90` | `54.8` | `0.3481` / `0.3463` | `N/A (0 KV-shared layers)` | `0.95x` (`p=0.5957`) |
| `google/gemma-4-31B-it` | `60` | `5376` | `False` | `0` | `49.34` | `49.6` | `0.3404` / `0.3407` | `N/A (0 KV-shared layers)` | `0.89x` (`p=0.7486`) |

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

| Model | BF16 `V_r` max (Layer, NV) | `Had.16.3` Peak Drop / `r` / SQNR | `Block-H4` Peak Drop / `r` / SQNR | `RandOrth16` Peak Drop / `r` / SQNR | Peak Cov Spec Drift (`Had` / `H4` / `Rand`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-14B` | `0.5015` (`L39`, `True`) | `0.0000` / `0.9992` / `20.28 dB` | `0.0000` / `0.9978` / `20.22 dB` | `0.0000` / `0.9982` / `20.23 dB` | `0.5301` / `0.6179` / `0.5119` |
| `google/gemma-4-26B-A4B-it` | `0.2566` (`L9`, `True`) | `0.0000` / `0.9834` / `20.27 dB` | `0.0000` / `0.8957` / `20.22 dB` | `0.0000` / `0.9141` / `20.24 dB` | `0.5972` / `0.9148` / `0.4951` |
| `google/gemma-4-31B-it` | `0.3043` (`L59`, `True`) | `0.1083` / `0.9952` / `20.28 dB` | `0.1208` / `0.9971` / `20.21 dB` | `0.0000` / `0.9895` / `20.23 dB` | `0.3480` / `0.5048` / `0.4380` |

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

- `google/gemma-4-26B-A4B-it`: `head_dim_full=512`, `partial_rotary_factor=0.25`, `rope_theta=1000000.0`, `max_abs_err=4.300e-08`, `parity_ok=True`
- `google/gemma-4-31B-it`: `head_dim_full=512`, `partial_rotary_factor=0.25`, `rope_theta=1000000.0`, `max_abs_err=4.300e-08`, `parity_ok=True`
