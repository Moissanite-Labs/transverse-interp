# `Moissanite-Labs/transverse-interp / simplex-polymer` Arm 3E Report — Simplex Polymerization Live GPU Experiment (`E1`, `E2`, `E4`)

- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `simplex-polymer` / `arm3e_simplex_polymer`
- **Verdict Status:** **`PARTIAL_HONEST_MIXED_OR_OBSTRUCTION`** (`overall_pass = False`, `scope = N0`)
- **Protocol Anchor:** `PROTOCOL.md` (`sha256:57f794ebc130528c0bd848fafa98c019da1aab23b9686e78e9bac83bc3293600`; original prefix `sha256:7e9ecc4c1fa892612ad1e90cdb34541490801018ab9de86e85ec019e45cd7d05`)
- **Verdict Payload SHA-256:** `sha256:3bd3eca600fbe3daffcd7f8aefe0818c77a63912ab2bd53cd1f0aaf5fdd7a489`
- **Governance & Clean-Room Invariants:** `smollm2_skipped = True`, `clean_room_only = True`, `disjoint_verified = True` (`Train=160w`, `Val=60w`, `Test=80w`, zero word/4-char-stem overlap).

## 1. Verification Gate Summary (`G1_CR_TRANSFER_AND_D3..G4_RUNTIME_NVML_HYGIENE` — Zero Waivers)

| Gate | Verdict | Key Clause Breakdown |
|---|---|---|
| **`G1_CR_TRANSFER_AND_D3`** *(E1: `c->r` + `GL(d)` `W_white`/`FP`/`rd_all` + `D3`)* | **FAIL** | `1_nv=True`, `1a=True` (`mean_6pair_closure=0.7676`, `beats_nulls=6/6`, `shift=4/4`, `drop=3/4`, `partial=4/4`), `1b=False` (`d3_loc=1/3`) |
| **`G2_SAE_DEADZONE_AND_QUANT_WARP`** *(E2: `SAE b_dec` Dead Zone + Quant `P=8/4/2` Warp)* | **FAIL** | `2a=False` (`synth=True`, `real=False`), `2b=False` (`siliqwen2=True`, `siligemma_delta=False`, `had163_wins=True`) |
| **`G3_MSTAR_AND_HENRICI_AMP`** *(E4: `M*` Helpers × Non-Normal Henrici)* | **FAIL** | `3a=False` (`G4_cliff=0.57x`, `p=0.9945`, `rho=0.0866`), `3b=False` (`M*_R2=0.9998`, `live_helpers=0/3`, `P_obl_p=0.7611`) |
| **`G4_RUNTIME_NVML_HYGIENE`** *(Engineering Integrity, Guarded GPU, NVML, & Hygiene)* | **PASS** | `guarded=True`, `max_VRAM=4.473<=6.5 GiB`, `max_RSS=2.491<2.5 GiB`, `alloc_post=0`, `post_exit=2.0<50 MiB`, `NVML=True`, `hygiene=True` |

## 2. E1 Details (`c -> r` Reorganization, `GL(d)` `W_white` Transfer, `2x2` `rd_all`/`FP`, & `D3` Localization)

### 2.1 `c -> r` Variance Decomposition Non-Vacuity
| Architecture | `l_cross` | `V_c` max | `V_r` max (layer) | `V_r` early -> mid/late | `perm99` / `cp99` at peak | Non-Vacuous |
|---|---|---|---|---|---|---|
| `qwen_base` | `L20` | `0.5865` | `0.2387` (`L18`) | `0.1792 -> 0.2079` | `0.2023` / `0.2086` | `True` |
| `gemma4` | `L23` | `0.5613` | `0.2494` (`L23`) | `0.1811 -> 0.1851` | `0.2186` / `0.2103` | `True` |
| `inkling` | `L41` | `0.5486` | `0.3532` (`L41`) | `0.1775 -> 0.2150` | `0.2402` / `0.2715` | `True` |

- **Cross-Family `GL(d)` NMSE Gap Closure (`sR -> W_white -> W_lin`):** `Gemma4<->QwenBase = 0.9848 / 0.9132`, `Inkling` pairs = `gemma4_to_inkling=0.4116, inkling_to_gemma4=0.4765, inkling_to_qwen_base=0.9746, qwen_base_to_inkling=0.8453`, 6-pair mean = **`0.7676`** (unit-scale `s_w=1` mean = `0.7645`, `QwenBase->Inst = 0.0000`).

### 2.2 Live GPU `2x2` Sheet Transfer (`W_R=60`, $w^* \in \{40, 80\}$)
| Pair | `W_white` Target (`FP`/`rd_all`) | `sR` / `W_lin` / `RandWhite` (`FP`) | Holm `p` | Conflict `LT+none` -> `rd_all` (`drop%`) / `FP+none` -> `FP+rd_all` (`drop%`) | Partial (`rd_last` / `rd_older`) |
|---|---|---|---|---|---|
| `gemma4_to_qwen_base` | `0.2703` / `7.31e-06` | `0.2273` / `0.1974` / `0.0006` | `0.0020` | `1.02e-05 -> 5.79e-06` (`43.3%`) / `0.0796 -> 0.0386` (`51.6%`) | `8.92e-06` / `7.52e-06` |
| `inkling_to_gemma4` | `0.3636` / `0.1305` | `0.1896` / `0.2503` / `0.1520` | `0.0020` | `8.00e-05 -> 1.10e-07` (`99.9%`) / `0.1450 -> 0.0049` (`96.6%`) | `2.38e-05` / `2.78e-06` |
| `inkling_to_qwen_base` | `0.3516` / `0.7542` | `0.1672` / `0.3030` / `0.0178` | `0.0020` | `7.47e-07 -> 5.89e-08` (`92.1%`) / `0.0756 -> 0.0149` (`80.2%`) | `2.97e-07` / `1.80e-07` |
| `qwen_base_to_gemma4` | `0.3281` / `0.1103` | `0.1572` / `0.3025` / `0.1641` | `0.0020` | `5.15e-09 -> 2.89e-10` (`94.4%`) / `0.0512 -> 0.0013` (`97.5%`) | `2.33e-09` / `1.62e-09` |

### 2.3 Label-Free `D3` / `gate_up_comm` Depth Localization
| Architecture | `l_cross` | `D3` Slope `rho` (`p`) | `D3` Peak (`idx dist`) | `comm` Slope `rho` (`p`) | `comm` Peak (`idx dist`) | Localized |
|---|---|---|---|---|---|---|
| `qwen_base` | `L20` | `-0.2419` (`0.9125`) | `L2` (`18`) | `0.3240` (`0.0800`) | `L19` (`1`) | `True` |
| `gemma4` | `L23` | `-0.2092` (`0.8621`) | `L1` (`22`) | `0.2168` (`0.1169`) | `L28` (`5`) | `False` |
| `inkling` | `L41` | `-0.1471` (`0.7111`) | `L0` (`13`) | n/a (MoE) | n/a (MoE) | `False` |

## 3. E2 Details (`SAE b_dec` Dead-Zone Recovery & Quantized `P=8/4/2` Harmonic Warp)

- **`E2a` Controlled ReLU Manifold (`L0 in {6,10,16,48}`, headline `L0=10`):** Sparse `L0<=10` SAE dead-zone MSE ratio = **`4.50x`** (`dead_max_p=0.0000`, `b_dec_residual_dist_ratio=0.0000` [0=total collapse onto `b_dec`]), while training-free 2nd-order `TDT` achieves `F1=0.9412`, dead-zone rel err increase = `0.0000` at **`402.7x`** fewer FLOPs.
- **`E2a` Real-LLM Smooth Residuals (Whitened Tangent-SVD + Arm 2 Smooth Washout, `L0=10 vs 48`):** `qwen_base` tSVD rel err inc = `1.0992` (smooth GeLU 2nd-order jump max = `0.0000`), `gemma4` tSVD rel err inc = `0.0494`.
- **`E2b` `SiliQwen 2.0` (`.slqw`, `4.73 bpw`, `bos=151643`):** Active native harmonics = `['P8']` (`n=12`), mean active power warp = `0.0931`, active subspace overlap = `0.9312`, prose PC1-3 overlap = `0.9865`, `r`-subspace overlap = `0.9687`, `c->r` `r=0.9976` (`peak_drop=0.0190`).
- **`E2b` `SiliGemma V2` (`.slgb` `Block-H4`, `4.50 bpw`) vs `Had.16.3` (`4.50 bpw`):** Active native harmonics = `[]` (`n=0`, periodic warp/overlap = `N/A`; strict `c->r` fallback mode = `c_to_r_subspace_fallback`), `Block-H4` `r_subspace_ov=0.7714` (`prose_ov=0.8608`, `r-minus-prose distortion=0.0893`, `p=0.0005`, `c->r r=0.8824`, `peak_drop=0.0878`), vs `Had.16.3` `r_subspace_ov=0.7935` (`prose_ov=0.8517`, `c->r r=0.9077`, `peak_drop=0.0430`).

## 4. E4 Details (`M*` Helper Subspaces × Non-Normal Henrici Amplification)

- **Henrici Depth Cliff (`L0..14` vs `L15..34` in `Gemma-4-E2B`):** `mean_early=0.2210 -> mean_late=0.3890` (**`0.57x`**, `perm p=0.9945`), vs `Qwen2.5-Base=0.76x`, `Qwen2.5-Inst=0.68x`, `Inkling=0.74x`; Spearman `rho(henrici_nn, V_r - V_c) = 0.0866` (`block-perm p=0.6752`).
- **Oblique Transient Amplification `||P_obl||_2` (`Gemma-4` `L0..14` vs `L15..34`):** `3.1965 -> 3.3852` (`perm p=0.7611`).
- **Exact Clean-Room `M*` Helper-Word Theorem:** `D_skew=0.00000000`, full `R^2=0.9998`, zero-direct via helpers **`R^2=0.9998`**, no-helpers control `R^2=0.1803`.
- **Live Helper-Subspace Ablation (`P(\n)` drop at `l_cross`, commensurate across all 3 families):** `qwen_base@L20` (`r1=0.6034`, `hk8-rk8=-0.0636`, `p=1.0000`), `gemma4@L23` (`r1=1.0548`, `hk8-rk8=0.0084`, `p=0.7661`), `inkling@L41` (`r1=0.5373`, `hk8-rk8=-0.0675`, `p=1.0000`).

## 5. Runtime, Serialized Resource Guard & 20 Hz NVML Telemetry

> *Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

| Stage | Elapsed (s) | Peak CPU RSS (GiB) | Peak VRAM (GiB) | Post-Exit `nvidia-smi` (MiB) | NVML Avg W | Peak Temp (C) |
|---|---|---|---|---|---|---|
| `qwen_base` | `112.6` | `2.174` | `3.086` | `2.0` | `37.4` | `73.0` |
| `qwen_inst` | `129.1` | `2.088` | `3.086` | `2.0` | `34.6` | `71.0` |
| `siliqwen2` | `61.2` | `1.896` | `3.614` | `2.0` | `37.6` | `69.0` |
| `gemma4` | `148.8` | `2.324` | `4.473` | `2.0` | `39.5` | `73.0` |
| `siligemma2` | `115.6` | `1.917` | `0.862` | `2.0` | `57.2` | `75.0` |
| `gemma4_had163` | `99.6` | `2.245` | `4.401` | `2.0` | `30.9` | `71.0` |
| `inkling` | `300.0` | `2.491` | `1.210` | `2.0` | `57.0` | `73.0` |
| `fit_and_e2a_cpu` | `2447.8` | `1.877` | CPU-only | n/a | n/a | n/a |
| `transfer_into_qwen` | `52.8` | `1.948` | `2.886` | `2.0` | `70.9` | `76.0` |
| `transfer_into_gemma4` | `80.7` | `2.075` | `4.265` | `2.0` | `69.1` | `73.0` |

## 6. Methodological & Accounting Notes

- **Synthetic ReLU Sample Counts (`E2a`):** `run_e2a_synthetic_relu_deadzone` draws disjoint seeded `Train N=2400 / Test N=1500` samples (vs. `2000 / 1000` in initial draft prose); splits remain strictly disjoint and all `E2a` gates and outcomes are invariant.
- **Full-Forward `tokens_processed` Denominator:** In `qwen_base`, `qwen_inst`, `gemma4`, `gemma4_had163`, and `inkling`, `tokens_processed` counts full-model forward-trace passes and omits auxiliary single-layer MLP `D3` / Jacobian perturbation probe passes (`energy_j_per_tok` is diagnostic-only under `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and unused in any verification gate).
