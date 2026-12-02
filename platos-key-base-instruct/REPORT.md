# Arm 3B Verification Report — Plato's Key Base $\leftrightarrow$ Instruct Geometric Bridge & Curl Crossover

- **Schema:** `transverse_interp_arm3b_verdict.v1`
- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `platos-key-base-instruct` / `arm3b_platos_key_bridge`
- **Scope Status:** `N0` (`smollm2_skipped=True`)
- **Overall Stage-1 Outcome:** **`FAIL_INTEGRITY_OR_NULL_COLLAPSE`** (`overall_pass=False`)
- **Diagnostic Sub-Classification (`Protocol §2` Note):** `CLEAN_ENGINEERING_AND_NULL_SEP_FAILED_3A_FUNCTIONAL_GRAFT` *(engineering `G4_RUNTIME_NVML_HYGIENE=PASS` and geometric null separation `1a=PASS`; strict `Protocol §2` label triggers on `3a` functional grafting failure at `l_val*`)*
- **Preregistration Anchor:** `PROTOCOL.md` (`sha256:eba3c2279b9995e346e297ffc8d5a8c135c54ba8ede987ddf282fd2a164b4197`)
- **Sibling Anchors Verified:** `../real-llm-tomography/metrics_qwen_base.json` (`fc2f7e1d7de39188...`), `../real-llm-tomography/metrics_qwen_inst.json` (`2fad04f3a9e7bd5d...`)
- **Verifier Script Anchor:** `verify_platos_key.py` (`sha256:ca45f6da9a006d0608c40353592973d048464a7cfda400defc9050cc3430b8c0`)
- **Verdict Payload SHA-256:** `sha256:03538966179c71a475e0ce9998612b57d13e9332bdaff94a1298bab570c2b913`
- **Energy Control Tag:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED`

> *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 1. Kill-Gate Summary (`G1..G4`)

| Kill Gate | Scope | Sub-Clauses | Status |
| :--- | :--- | :--- | :---: |
| `G1_GEOMETRIC_BRIDGE` | Held-Out Geometric Bridge (`sR` vs `W_lin` vs `P_obl`) & Matched Nulls | `null_sep=True`, `oblique_beats_procrustes=False` | **FAIL** |
| `G2_CURL_SHIFT_TRACKING` | Layer-Wise Post-Training Curl (`D_skew^tan`) & SwiGLU `D3` Shift Tracking + `mKNN` Crossover | `passing_predictors=[]` | **FAIL** |
| `G3_ZERO_SHOT_GRAFTING` | Zero-Shot Cross-Model Grafting (`Base->Inst` & `Inst->Base`: KL, Top-1, IOI/Factual & Swap) | `functional_valid=False`, `oblique_causal_adv=False` | **FAIL** |
| `G4_RUNTIME_NVML_HYGIENE` | Serialized 1-Per-Proc GPU, `<2.5 GiB` CPU RSS, NVML, `alloc==0`, `nvidia-smi < 50 MiB`, SHAs, Hygiene | `gpu_ok=True`, `cpu_rss_ok=True`, `hygiene=True`, `staging_clean=True` | **PASS** |

---

## 2. Live Execution, CPU RAM, VRAM, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)

| Stage | Peak VRAM (GiB) | Peak CPU RSS (GiB) | Post Alloc (B) | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok (Stage Denom) | Peak C | Throttle Mask (`doc`/`undoc`, Non-Idle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `extract_base` | `3.1836` | `2.2951` | `0` | `2.00` | `33.4` | `66.63` | `0.6189` | `0.06148` (`36238` tok) | `76.0` | `0x404` (`0x4`/`0x400`, `601`) |
| `extract_inst` | `3.1836` | `2.3108` | `0` | `2.00` | `35.9` | `64.86` | `0.6469` | `0.06426` (`36238` tok) | `73.0` | `0x404` (`0x4`/`0x400`, `624`) |
| `graft_base_to_inst` | `3.2468` | `2.0239` | `0` | `2.00` | `90.1` | `76.93` | `1.9249` | `0.01524` (`454616` tok) | `80.0` | `0x4` (`0x4`/`0x0`, `1720`) |
| `graft_inst_to_base` | `3.2468` | `2.0132` | `0` | `2.00` | `90.8` | `76.48` | `1.9297` | `0.01528` (`454616` tok) | `78.0` | `0x4` (`0x4`/`0x0`, `1722`) |

- Pure-CPU bridge fitting peak RSS (`fit_bridges_cpu`): **`2.3318 GiB`** (`< 2.5 GiB` cap).
- **NVML Throttle Bit Policy:** Standard public NVML mask pinned to `0x1ff` (`0x4 = SwPowerCap`); laptop-observed undocumented bit `0x400` is explicitly flagged on `extract_*`, while all other undocumented bits (`0x200`, `0x800`, `>=0x1000`) fail closed.
- **Per-Stage Token Denominator Disclosure:** extract_* counts sequence tokens plus 28x per-layer tomography passes (36,238 tok); graft_* counts per forward pass across all sweeps (454,616 tok); J/tok is NOT cross-stage comparable.

---

## 3. Held-Out Geometric Bridge Comparison (`G1_GEOMETRIC_BRIDGE`, 28-Layer Mean Test $R^2$)

| Direction | `Identity` | `Procrustes (sR)` | `Ridge (W_lin)` | `Oblique (P_obl)` | `Obl-Sym` | `Obl-Skew` | `RandOrth` | `LayerPerm` | `PairPerm` | `P_obl - sR` (i.i.d. / CBB 95% CI) | Rel NMSE Red (Ratio-of-Means / Mean-of-Ratios) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | `0.9618` | `0.9444` | `0.9447` | `0.9475` | `0.9437` | `0.9411` | `-0.9918` | `0.6231` | `-0.0222` | `+0.0031` (`[+0.0019, +0.0044]` / `[+0.0010, +0.0053]`) | `+5.50%` / `+4.46%` |
| `inst_to_base` | `0.9656` | `0.9441` | `0.9407` | `0.9463` | `0.9430` | `0.9412` | `-0.9968` | `0.6221` | `-0.0253` | `+0.0022` (`[+0.0014, +0.0030]` / `[+0.0009, +0.0037]`) | `+3.87%` / `+3.33%` |

### 3.1 Layer-Autocorrelation-Adjusted Inference & `P_obl` Subspace-Ridge Regime Audit (`n = 28`)

| Direction | Lag-1 `ac1` | `n_eff` (raw / clamp) | Raw i.i.d. Holm `p` (NMSE) | NW-HAC Holm `p` (`L=3`, `df=27` / `n_eff`) | CBB / MBB Holm `p` (`b=5`) | `k_eff == m_eff` Layers (`max asym`) | `1b` Gate (`AC-adj` / `i.i.d.-only`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | `0.9639` | `0.51` / `2.00` | `6.47e-05` | `0.0145` / `0.2327` | `0.0065` / `0.0070` | `28/28` (`0.0000`) | **`FAIL`** / `PASS` |
| `inst_to_base` | `0.9562` | `0.63` / `2.00` | `1.42e-05` | `0.0076` / `0.2125` | `0.0030` / `0.0030` | `28/28` (`0.0000`) | **`FAIL`** / `FAIL` |

- **Subspace-Ridge Regime Disclosure:** `56/56` `(direction, layer)` fits selected `rank_k_eff == m_eff` (`P_obl = I_m`, `p_obl_asym_frob = 0.0`, `p_obl_opnorm = 1.0`), reducing `oblique_pobl` on those layers to a full-rank PCA-subspace Ridge residual on top of `sR` rather than a strict `k < m` non-normal oblique Schur projector.
- **Autocorrelation & NMSE Disclosure (`base_to_inst`):** Lag-1 autocorrelation `ac1 = 0.9639` (`n_eff_raw = 0.51`); naive i.i.d. NMSE Holm `p = 6.47e-05` on ratio-of-means NMSE (`+5.50%`), whereas mean-of-per-layer-ratios NMSE is `+4.46%`, Newey-West/Bartlett HAC (`L=3`) Holm `p = 0.0145` (`n_eff`-df Holm `p = 0.2327`), and CBB/MBB (`b=5`) Holm `p = 0.0065` / `0.0070`.

---

## 4. Layer-Wise Curl / SwiGLU `D3` Shift Tracking & `mKNN` Crossover (`G2_CURL_SHIFT_TRACKING`)

| Direction | Predictor Shift | `vs R^2 Gap` $\rho_s$ (i.i.d. / Blk Holm `p`) | `vs KL Gap` $\rho_s$ (i.i.d. / Blk Holm `p`) | `Raw Mean vs R^2 Gap` [Non-Gated] $\rho_s$ (`p_iid` / `p_blk` / `n_eff`) |
| :--- | :--- | :---: | :---: | :---: |
| `base_to_inst` | `skew_ratio` | `+0.0619` (`1.0000` / `1.0000`) | `+0.1193` (`1.0000` / `1.0000`) | `+0.3979` (`0.0415` / `0.3123` / `n_eff=6.9`) |
| `base_to_inst` | `full_d_skew_tan` | `+0.2151` (`1.0000` / `1.0000`) | `+0.2403` (`0.8436` / `1.0000`) | `+0.2923` (`0.1359` / `0.4598` / `n_eff=5.3`) |
| `base_to_inst` | `henrici_nn` | `+0.2091` (`1.0000` / `1.0000`) | `+0.4023` (`0.1499` / `0.1674`) | `+0.3941` (`0.0360` / `0.2839` / `n_eff=11.8`) |
| `base_to_inst` | `d3_bending` | `+0.1232` (`1.0000` / `1.0000`) | `+0.1423` (`1.0000` / `1.0000`) | `-0.6065` (`0.0005` / `0.0385` / `n_eff=15.3`) |
| `base_to_inst` | `gate_up_comm` | `-0.0230` (`1.0000` / `1.0000`) | `-0.0126` (`1.0000` / `1.0000`) | `+0.2479` (`0.1874` / `0.3493` / `n_eff=14.6`) |
| `inst_to_base` | `skew_ratio` | `+0.0361` (`1.0000` / `1.0000`) | `+0.2999` (`0.5247` / `0.4178`) | `+0.4028` (`0.0395` / `0.2869` / `n_eff=7.0`) |
| `inst_to_base` | `full_d_skew_tan` | `+0.2184` (`1.0000` / `1.0000`) | `+0.2726` (`0.5247` / `1.0000`) | `+0.2885` (`0.1374` / `0.4423` / `n_eff=5.4`) |
| `inst_to_base` | `henrici_nn` | `+0.2332` (`1.0000` / `1.0000`) | `+0.3158` (`0.5247` / `0.3498`) | `+0.3979` (`0.0390` / `0.3063` / `n_eff=11.9`) |
| `inst_to_base` | `d3_bending` | `+0.1319` (`1.0000` / `1.0000`) | `+0.1390` (`0.9595` / `1.0000`) | `-0.5884` (`0.0005` / `0.0335` / `n_eff=15.4`) |
| `inst_to_base` | `gate_up_comm` | `-0.0504` (`1.0000` / `1.0000`) | `+0.1330` (`0.9595` / `1.0000`) | `+0.2583` (`0.1754` / `0.3383` / `n_eff=14.6`) |

### 4.1 Plato's Key `mKNN(k=10)` vs. Functional Factual-Swap Depth Crossover

| Direction | `mKNN` Peak Layer (Depth) | `mKNN` Peak | Swap at `mKNN` Peak | Functional Peak Layer (Depth) | Peak Swap (`sR` / `P_obl`) | `mKNN` vs Swap $\rho_s$ (`p_iid` / `p_blk` / `p_circ` / `n_eff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | `L1` (`3.7%`) | `0.9656` | `0.0%` | `L24` (`88.9%`) | `53.1%` / `53.1%` | `-0.7253` (`0.0005` / `0.0335` / `0.0357` / `n_eff=3.24`) |
| `inst_to_base` | `L1` (`3.7%`) | `0.9656` | `0.0%` | `L26` (`96.3%`) | `56.2%` / `56.2%` | `-0.6825` (`0.0005` / `0.0225` / `0.1071` / `n_eff=3.03`) |

---

## 5. Zero-Shot Cross-Model Hidden-State Grafting (`G3_ZERO_SHOT_GRAFTING`)

### 5.1 Val-Selected Optimal Layer (`l_val*`, Zero Test Leakage) & Deep-Layer Self-Swap Geometry

| Direction (`l_val*`) | Method | Held-Out KL | Top-1 Rec | Top-1 Don | Factual Acc | IOI Acc | Factual Swap Top-1 | IOI Swap Top-1 | Self-Swap at `l_val*` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` (`L13`) | `identity` | `0.0202` | `91.4%` | `89.1%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `mean_shift` | `0.0196` | `92.2%` | `89.1%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `procrustes_sr` | `0.0230` | `93.8%` | `85.9%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `ridge_wlin` | `0.0187` | `95.3%` | `85.2%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `oblique_pobl` | `0.0201` | `94.5%` | `86.7%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `random_orth_null` | `3.2568` | `11.7%` | `13.3%` | `92.2%` | `90.6%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `base_to_inst` (`L13`) | `layer_perm_null` | `0.1780` | `85.2%` | `79.7%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `identity` | `0.0078` | `95.3%` | `80.5%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `mean_shift` | `0.0066` | `93.8%` | `80.5%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `procrustes_sr` | `0.0074` | `96.9%` | `84.4%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `ridge_wlin` | `0.0073` | `96.9%` | `83.6%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `oblique_pobl` | `0.0074` | `95.3%` | `83.6%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `random_orth_null` | `1.4746` | `46.1%` | `44.5%` | `100.0%` | `93.8%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |
| `inst_to_base` (`L5`) | `layer_perm_null` | `0.0693` | `86.7%` | `81.2%` | `98.4%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` / `0.0%` |

#### Peak-Layer & Deep-Layer (`L22..L27`) Self-Swap vs. Bridge Swap Ceiling

| Direction | Zero Self-Swap Band | Peak Self-Swap (Fact / IOI) | `L22` Self / `sR` / `P_obl` (Fact) | `L24` Self / `sR` / `P_obl` (Fact) | `L26` Self / `sR` / `P_obl` (Fact) | `L27` Self / `sR` / `P_obl` (Fact) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | `L0..L19` | `L26: 59.4%` / `L27: 46.9%` | `46.9%` / `43.8%` / `43.8%` | `56.2%` / `53.1%` / `53.1%` | `59.4%` / `53.1%` / `53.1%` | `59.4%` / `31.2%` / `28.1%` |
| `inst_to_base` | `L0..L19` | `L25: 56.2%` / `L27: 37.5%` | `43.8%` / `43.8%` / `43.8%` | `53.1%` / `46.9%` / `46.9%` | `56.2%` / `56.2%` / `56.2%` | `56.2%` / `46.9%` / `46.9%` |

- **Self-Swap & `l_val*` Geometry Note:** Grafting replaces only the final-position (`last_pos`) layer hidden state while keeping clean recipient prefix KV intact above layer `l`; recipient attention therefore overwrites counterfactual edits in the zero self-swap band (`base_to_inst`: `L0..L19`, `inst_to_base`: `L0..L19`), whereas deeper layers recover peak factual self-swap `59.4%` (`L26`) / `56.2%` (`L25`). Selected `l_val*` (`L13` / `L5`) reflects the Val objective (`0.5*(acc_sr+acc_obl) - 0.25*0.5*(kl_sr+kl_obl) on clean Val [L5..L22] (same-prompt continuity only; code-chosen, not pinned in PREREG text)`).

### 5.2 Functional Middle-Layer Average (`L5..L22`) & Oblique vs. Procrustes Paired Tests

| Direction | `Identity` KL / Top-1 | `Procrustes` KL / Top-1 | `Ridge` KL / Top-1 | `Oblique` KL / Top-1 | `RandOrth` KL / Top-1 | `LayerPerm` KL / Top-1 | `P_obl` Mid KL Rel Red (`4`-Test / `8`-Test Holm `p`) | `l_val*` `ld_rec` (`P_obl` vs `Id`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_to_inst` | `0.0327` / `90.0%` | `0.0228` / `93.9%` | `0.0197` / `94.6%` | `0.0192` / `94.6%` | `2.6474` / `18.5%` | `0.1919` / `81.0%` | `+15.67%` (`0.0067` / `0.0135`) | `0.9761` vs `0.9702` (`no_reg=True`) |
| `inst_to_base` | `0.0291` / `91.3%` | `0.0247` / `94.1%` | `0.0282` / `93.5%` | `0.0239` / `93.9%` | `2.5518` / `21.9%` | `0.2126` / `77.3%` | `+3.06%` (`0.1175` / `0.1762`) | `0.9691` vs `0.9736` (`no_reg=False`) |

### 5.3 Provenance & Audit Caveats (Corpus v1 & Tomography JVP)

- **Corpus v1 Disjointness (`Protocol §1` vs. Secondary Overlaps):** `0` subject-entity leaks and `0` prompt-string leaks across Train/Val/Test; secondary v1 audit logs `9` unique split/relation answer-in-Test-subject pairs, `2` subword substrings, and `1` Train antonym word in Test general template. 3/64 factual v1 swap pairs (pair_ids 16, 17, 29) have 1-token length differences (7v6, 6v7, 10v9); last_pos grafting aligns final tokens cleanly; strict_v2_disjoint=True eliminates all secondary overlaps and equalizes 64/64 swap-pair lengths for future reruns.
- **Tomography JVP Note:** Saved metrics_extract_*.json receipts measured full_d_skew_tan via BF16 central FD (eps=0.02*||h||); exact autograd skew_ratio reached the identical G2_CURL_SHIFT_TRACKING null; current compute_layer_jacobian_and_d3 uses exact double-reverse Pearlmutter JVP under MATH SDPA.
