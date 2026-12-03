# `Moissanite-Labs/transverse-interp / whitened-platos-key` Arm 3D Report — Whitened/ZCA Procrustes Theorem & Readout-Weighted Alignment Across 3 Architectures

- **Schema:** `transverse_interp_arm3d_verdict.v1`
- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `whitened-platos-key` / `arm3d_whitened_platos_key`
- **Scope Status:** `N0` (`smollm2_skipped=True`)
- **Overall Outcome:** **`FAIL_INTEGRITY_OR_NULL_COLLAPSE`** (`overall_pass=False`)
- **Protocol Anchor:** `PROTOCOL.md` (`sha256:80390e89048bd15e8d4a524e147c96459c9211e826ce1cbe8dea174291415f8e`)
- **Verifier Script Anchor:** `verify_whitened_platos_key.py` (`sha256:81f61da8d86d03e8e513c5ec8714e7a7e056e0d3dd8f11db58df7086096eb8f3`)
- **Verdict Payload SHA-256:** `sha256:c3f9b63dd1aee48037cae1ae1c06031e4e580a55aba5a5c128c034118e71aebd`
- **Energy Control Tag:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED`

> *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 1. Kill-Gate Summary (`G1_WHITENED_PROCRUSTES..G4_RUNTIME_NVML_HYGIENE`)

| Kill Gate | Scope | Key Clauses | Status |
| :--- | :--- | :--- | :---: |
| `G1_WHITENED_PROCRUSTES` | Whitened/ZCA Procrustes Theorem (`>=80%` NMSE closure across 3 archs) & Spectrum Audit | `1a=False`, `1b=False`, `GQ=2/2`, `Ink=2/4`, `mean=90.2%` (`unit=92.7%`) | **FAIL** |
| `G2_CAUSAL_GRAFT_AND_MKNN` | Live Full-Prefix Causal KL Lift (`W_white` vs `sR`) & Standard `mKNN` Failure Diagnosis | `2a=True`, `2b=True`, `GQ_lift=2/2`, `Ink_lift=4/4`, `mKNN_fail=6/6` | **PASS** |
| `G3_READOUT_ALIGNMENT_PREDICTOR` | Readout-Weighted / Whitened Alignment Fixes `mKNN` -> Positive Causal Predictor (`rho>=0.45`, Holm+HAC) | `3a_any=False`, `3b_any=False`, `wins=0` | **FAIL** |
| `G4_RUNTIME_NVML_HYGIENE` | 1-Per-Proc Guarded GPU, `<2.5 GiB` RSS, Private `0700` `mkdtemp`+`O_NOFOLLOW`, NVML, `alloc==0`, Hygiene | `hygiene=True`, `staging_clean=True`, `files=12` | **PASS** |

---

## 2. Live Guarded Execution, VRAM, CPU RSS, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)

| Stage | Guard | Peak VRAM (GiB) | Peak RSS (GiB) | Post Alloc | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok | Peak C | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `extract_qwen_base` | `True` | `3.0805` | `1.9177` | `0` | `2.00` | `14.4` | `38.33` | `0.1537` | `0.07460` | `66.0` | `0x404` |
| `extract_gemma4` | `True` | `4.4656` | `2.0062` | `0` | `2.00` | `28.6` | `37.06` | `0.2943` | `0.13195` | `71.0` | `0x404` |
| `extract_inkling` | `True` | `1.0664` | `2.1346` | `0` | `2.00` | `98.4` | `50.25` | `1.3734` | `0.68430` | `72.0` | `0x404` |
| `graft_into_qwen` | `True` | `3.0248` | `1.7104` | `0` | `2.00` | `113.0` | `74.27` | `2.3305` | `0.01577` | `76.0` | `0x404` |
| `graft_into_gemma4` | `True` | `4.5183` | `1.8327` | `0` | `2.00` | `174.7` | `76.64` | `3.7181` | `0.02309` | `76.0` | `0x404` |
| `graft_into_inkling_from_qwen` | `True` | `1.5577` | `2.1647` | `0` | `2.00` | `559.2` | `65.07` | `10.1068` | `0.67641` | `76.0` | `0x404` |
| `graft_into_inkling_from_gemma4` | `True` | `1.5577` | `2.1837` | `0` | `2.00` | `507.7` | `65.86` | `9.2886` | `0.67544` | `76.0` | `0x404` |

- Pure-CPU bridge & alignment fitting (`fit_bridges_cpu`): peak CPU RSS = **`2.0619 GiB`** (`< 2.5 GiB`), elapsed = `1757.7s`.

---

## 3. Anisotropic Spectrum & Condition-Number Diagnosis Across 3 Architectures

| Model (`H`, Depths) | Mean `kappa_64` | Median `kappa_95` | Max `kappa_95` | Mean PR | Mean Top-1 Share | Max Top-1 Share | Mean Top-5 Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_base` (`H=1536`, `L=28`) | `950828.8` | `19710.2` | `20171.5` | `3.02` | `92.02%` | `99.98%` | `93.99%` |
| `gemma4` (`H=1536`, `L=35`) | `83.0` | `528.6` | `1669.2` | `25.73` | `17.60%` | `49.34%` | `36.37%` |
| `inkling` (`H=2304`, `L=48`) | `137.9` | `1333.4` | `3763.5` | `19.70` | `25.46%` | `52.38%` | `41.55%` |

---

## 4. Whitened/ZCA Procrustes Theorem Test (`G1_WHITENED_PROCRUSTES`, All 6 Cross-Family Pairs x 24 Depths)

| Direction | `sR` $R^2$ | `sR_pca` $R^2$ | `W_white` $R^2$ | `W_unit` $R^2$ | `W_sub` $R^2$ | `W_lin` $R^2$ | `RandOrth` | `RandWhite` | `LayerPermW` | Closure (`W_white` / `W_unit`) | vN Ceiling | Aligned $\cos^2$ | HAC `p` (`CI95`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_to_qwen` | `0.1180` | `0.1787` | `0.9267` | `0.9279` | `0.9290` | `0.9316` | `-0.1858` | `-3.4296` | `0.9014` | **`99.4%`** / `99.5%` | `0.2759` | `0.2128` | `0.0000` (`[+0.702,+0.884]`) |
| `qwen_to_gemma4` | `0.0907` | `0.1025` | `0.5044` | `0.5140` | `0.5069` | `0.5148` | `-0.2194` | `-0.2365` | `0.1255` | **`97.6%`** / `99.8%` | `0.2759` | `0.5367` | `0.0000` (`[+0.372,+0.453]`) |
| `inkling_to_qwen` | `0.2455` | `0.3507` | `0.9337` | `0.9350` | `0.9383` | `0.9408` | `-0.2102` | `-1.8693` | `0.9037` | **`99.0%`** / `99.2%` | `0.3593` | `0.3229` | `0.0000` (`[+0.607,+0.756]`) |
| `qwen_to_inkling` | `0.2137` | `0.2242` | `0.5047` | `0.5154` | `0.5104` | `0.5172` | `-0.3200` | `-0.1378` | `0.1665` | **`95.9%`** / `99.4%` | `0.3593` | `0.5279` | `0.0000` (`[+0.253,+0.338]`) |
| `inkling_to_gemma4` | `0.2259` | `0.3173` | `0.4445` | `0.4535` | `0.4784` | `0.4996` | `-0.4496` | `-0.5890` | `0.3831` | **`79.9%`** / `83.2%` | `0.9250` | `0.8679` | `0.0000` (`[+0.198,+0.243]`) |
| `gemma4_to_inkling` | `0.1956` | `0.3033` | `0.4176` | `0.4345` | `0.4884` | `0.5136` | `-0.6221` | `-0.3789` | `0.3672` | **`69.8%`** / `75.1%` | `0.9250` | `0.9076` | `0.0000` (`[+0.193,+0.254]`) |

- **Clause 1a Breakdown (`1a=False`):** `whitened_procrustes` failed strict null separation (`block_ci95_lo > 0` and `Holm p < 0.01`) against `layer_perm_white_null` on `4/6` pairs (`gemma4_to_qwen`, `qwen_to_gemma4`, `inkling_to_qwen`, `qwen_to_inkling`; `Holm p = 0.0346..0.0728`).

---

## 5. Live Full-Prefix Causal Grafting Across All 3 Recipients (`G2_CAUSAL_GRAFT_AND_MKNN`)

| Direction | Mean FP KL (`sR` / `W_white` / `W_unit` / `W_lin` / `Rand` / `LPW`) | Best FP KL (`W_white` / `W_lin`) | Mean FP Top-1 (`sR` / `W_white` / `W_lin`) | Best FP Top-1 (`W_white`) | KL Red `W_white` vs `sR` (Holm `p`) | `mKNN_raw` vs `sR` `negKL` / `T1` (`blk p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_to_qwen` | `8.98` / `6.66` / `6.66` / `6.63` / `10.88` / `6.84` | `1.76` / `2.18` | `2.9%` / `7.2%` / `7.0%` | `32.3%` | **`+25.8%`** (`p=0.0030`) | `-0.521` / `-0.343` (`0.974`/`0.859`) |
| `qwen_to_gemma4` | `4.38` / `0.93` / `0.92` / `0.95` / `5.74` / `1.58` | `0.11` / `0.12` | `30.4%` / `79.7%` / `79.6%` | `90.6%` | **`+78.8%`** (`p=0.0030`) | `+0.104` / `+0.334` (`0.376`/`0.090`) |
| `inkling_to_qwen` | `8.71` / `5.47` / `5.47` / `5.49` / `10.84` / `6.16` | `2.05` / `2.19` | `4.0%` / `11.0%` / `10.6%` | `28.1%` | **`+37.2%`** (`p=0.0030`) | `-0.145` / `-0.214` (`0.679`/`0.762`) |
| `qwen_to_inkling` | `0.41` / `0.20` / `0.21` / `0.21` / `0.59` / `0.29` | `0.02` / `0.02` | `81.3%` / `88.6%` / `89.0%` | `95.8%` | **`+51.2%`** (`p=0.0030`) | `-0.065` / `-0.077` (`0.603`/`0.607`) |
| `inkling_to_gemma4` | `3.82` / `1.13` / `1.12` / `1.11` / `6.94` / `1.40` | `0.13` / `0.12` | `48.8%` / `77.9%` / `78.4%` | `91.7%` | **`+70.4%`** (`p=0.0030`) | `-0.274` / `-0.419` (`0.803`/`0.925`) |
| `gemma4_to_inkling` | `0.25` / `0.21` / `0.21` / `0.22` / `0.71` / `0.24` | `0.02` / `0.02` | `87.1%` / `89.3%` / `88.6%` | `100.0%` | **`+17.8%`** (`p=0.0030`) | `+0.347` / `+0.436` (`0.075`/`0.084`) |

---

## 6. Bridge-Free Alignment Metrics vs. Causal Graftability Across Depth (`G3_READOUT_ALIGNMENT_PREDICTOR`, Block-Perm + HAC + Holm)

- Passing `(target, metric)` combinations: `[]`

### 6.1 Target: `whitened_procrustes__neg_fp_kl`

| Alignment Metric | Scope | Mean $\rho_s$ | Mean Best Base $\rho_s$ | Mean Lift $\Delta\rho$ | GQ Sig | Ink Sig | Lift CI>0 | Flip Neg `mKNN` | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mknn_raw` *(baseline)* | `6pairs` | `+0.226` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `cka_raw` *(baseline)* | `6pairs` | `+0.034` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `mknn_white` | `universal_6pairs` | `+0.172` | `+0.255` | `-0.083` | `1/2` | `1/4` | `0/6` | `False` | `FAIL` |
| `cka_white` | `universal_6pairs` | `+0.029` | `+0.255` | `-0.225` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_unembed` | `universal_6pairs` | `-0.033` | `+0.255` | `-0.288` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `mknn_readout_unembed` | `universal_6pairs` | `+0.191` | `+0.255` | `-0.064` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback` | `universal_6pairs` | `+0.381` | `+0.255` | `+0.126` | `1/2` | `1/4` | `1/6` | `True` | `FAIL` |
| `mknn_readout_pullback` | `universal_6pairs` | `+0.214` | `+0.255` | `-0.040` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback_dual` | `universal_6pairs` | `-0.155` | `+0.255` | `-0.410` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_fisher` | `fisher_4pairs` | `+0.254` | `+0.311` | `-0.057` | `0/2` | `0/2` | `0/4` | `True` | `FAIL` |
| `mknn_readout_fisher` | `fisher_4pairs` | `+0.082` | `+0.311` | `-0.229` | `0/2` | `0/2` | `0/4` | `True` | `FAIL` |

### 6.2 Target: `whitened_procrustes__fp_top1`

| Alignment Metric | Scope | Mean $\rho_s$ | Mean Best Base $\rho_s$ | Mean Lift $\Delta\rho$ | GQ Sig | Ink Sig | Lift CI>0 | Flip Neg `mKNN` | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mknn_raw` *(baseline)* | `6pairs` | `+0.228` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `cka_raw` *(baseline)* | `6pairs` | `+0.010` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `mknn_white` | `universal_6pairs` | `+0.180` | `+0.270` | `-0.090` | `0/2` | `1/4` | `0/6` | `False` | `FAIL` |
| `cka_white` | `universal_6pairs` | `+0.064` | `+0.270` | `-0.206` | `0/2` | `0/4` | `1/6` | `False` | `FAIL` |
| `cka_readout_unembed` | `universal_6pairs` | `-0.054` | `+0.270` | `-0.324` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `mknn_readout_unembed` | `universal_6pairs` | `+0.260` | `+0.270` | `-0.010` | `0/2` | `0/4` | `0/6` | `True` | `FAIL` |
| `cka_readout_pullback` | `universal_6pairs` | `+0.409` | `+0.270` | `+0.139` | `0/2` | `1/4` | `2/6` | `True` | `FAIL` |
| `mknn_readout_pullback` | `universal_6pairs` | `+0.190` | `+0.270` | `-0.080` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback_dual` | `universal_6pairs` | `-0.216` | `+0.270` | `-0.487` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_fisher` | `fisher_4pairs` | `+0.271` | `+0.268` | `+0.003` | `0/2` | `0/2` | `0/4` | `True` | `FAIL` |
| `mknn_readout_fisher` | `fisher_4pairs` | `+0.097` | `+0.268` | `-0.170` | `0/2` | `0/2` | `0/4` | `False` | `FAIL` |

### 6.3 Target: `procrustes_sr__neg_fp_kl`

| Alignment Metric | Scope | Mean $\rho_s$ | Mean Best Base $\rho_s$ | Mean Lift $\Delta\rho$ | GQ Sig | Ink Sig | Lift CI>0 | Flip Neg `mKNN` | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mknn_raw` *(baseline)* | `6pairs` | `-0.092` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `cka_raw` *(baseline)* | `6pairs` | `-0.063` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `mknn_white` | `universal_6pairs` | `-0.142` | `+0.098` | `-0.240` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_white` | `universal_6pairs` | `+0.050` | `+0.098` | `-0.048` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_unembed` | `universal_6pairs` | `-0.217` | `+0.098` | `-0.315` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `mknn_readout_unembed` | `universal_6pairs` | `-0.162` | `+0.098` | `-0.260` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback` | `universal_6pairs` | `+0.169` | `+0.098` | `+0.071` | `0/2` | `2/4` | `1/6` | `False` | `FAIL` |
| `mknn_readout_pullback` | `universal_6pairs` | `-0.067` | `+0.098` | `-0.165` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback_dual` | `universal_6pairs` | `-0.001` | `+0.098` | `-0.100` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_fisher` | `fisher_4pairs` | `+0.092` | `+0.077` | `+0.015` | `0/2` | `0/2` | `0/4` | `False` | `FAIL` |
| `mknn_readout_fisher` | `fisher_4pairs` | `-0.288` | `+0.077` | `-0.365` | `0/2` | `0/2` | `0/4` | `False` | `FAIL` |

### 6.4 Target: `procrustes_sr__fp_top1`

| Alignment Metric | Scope | Mean $\rho_s$ | Mean Best Base $\rho_s$ | Mean Lift $\Delta\rho$ | GQ Sig | Ink Sig | Lift CI>0 | Flip Neg `mKNN` | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mknn_raw` *(baseline)* | `6pairs` | `-0.047` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `cka_raw` *(baseline)* | `6pairs` | `-0.161` | `---` | `---` | `---` | `---` | `---` | `---` | `BASE` |
| `mknn_white` | `universal_6pairs` | `-0.101` | `+0.076` | `-0.176` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_white` | `universal_6pairs` | `+0.088` | `+0.076` | `+0.013` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_unembed` | `universal_6pairs` | `-0.139` | `+0.076` | `-0.215` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `mknn_readout_unembed` | `universal_6pairs` | `-0.077` | `+0.076` | `-0.152` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback` | `universal_6pairs` | `+0.237` | `+0.076` | `+0.161` | `0/2` | `1/4` | `1/6` | `False` | `FAIL` |
| `mknn_readout_pullback` | `universal_6pairs` | `-0.088` | `+0.076` | `-0.164` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_pullback_dual` | `universal_6pairs` | `-0.201` | `+0.076` | `-0.277` | `0/2` | `0/4` | `0/6` | `False` | `FAIL` |
| `cka_readout_fisher` | `fisher_4pairs` | `+0.036` | `+0.023` | `+0.013` | `0/2` | `0/2` | `0/4` | `False` | `FAIL` |
| `mknn_readout_fisher` | `fisher_4pairs` | `-0.261` | `+0.023` | `-0.284` | `0/2` | `0/2` | `0/4` | `False` | `FAIL` |
