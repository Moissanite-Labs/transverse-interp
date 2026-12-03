# `Moissanite-Labs/transverse-interp / cross-family-stitching` Arm 3C Report — Nested Inner-CV Curl Steering & True Cross-Family Plato's Key

- **Schema:** `transverse_interp_arm3c_verdict.v1`
- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `cross-family-stitching` / `arm3c_innercv_curl_and_crossfamily`
- **Scope Status:** `N0` (`smollm2_skipped=True`)
- **Overall Outcome:** **`FAIL_INTEGRITY_OR_NULL_COLLAPSE`** (`overall_pass=False`)
- **Protocol Anchor:** `PROTOCOL.md` (`sha256:3936f0580276bfce7e7a20fbf4bf3cbc79c4956a2577fe42466cd65f783f47e3`)
- **Verifier Script Anchor:** `verify_cross_family.py` (`sha256:45376783331c816d7f3eb76711869f5f2b182b2ac61656a4f38faab5026e6961`)
- **Verdict Payload SHA-256:** `sha256:fa5ebfd6e825a55354c8b18748626c7ef7ca871d5cea6b9bffcbe8e56617c5b2`
- **Energy Control Tag:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED`

> *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 1. Kill-Gate Summary (`G1..G4`)

| Kill Gate | Scope | Sub-Clauses | Status |
| :--- | :--- | :--- | :---: |
| `G1_INNER_CV_CURL_STEERING` | Part C1: Strictly Nested Inner-CV Curl Steering | `1a_integrity=True`, `1b_curl=False`, `max_kl=0.1498` | **FAIL** |
| `G2_CROSSFAMILY_GEOMETRY` | Part C2A: Cross-Family Geometry (`Gemma-4-E2B` <-> `Qwen2.5-1.5B`, 0 shared init, strict disjoint split) | `2a_null_sep=False`, `2b_oblique=False` | **FAIL** |
| `G3_FULL_PREFIX_CAUSAL_TRACKING` | Part C2B: Full-Prefix Causal Alignment, `mKNN` Crossover, & `D_skew`/`D3` Tracking | `3a_causal=False`, `3b_obl_adv=False`, `3c_track=False` | **FAIL** |
| `G4_RUNTIME_NVML_HYGIENE` | 1-Per-Proc Serialized GPU Guard, `<2.5 GiB` RSS, `0700` `mkdtemp`, NVML, `alloc==0`, Hygiene | `guard=True`, `disjoint=True`, `k<m=True`, `files=10` | **PASS** |

- **Corpus & Statistical Pinning:** C2 corpus enforces strict global surface+entity+target+stem+prefix4 disjointness (`cross_split_overlaps = 0/0/0/0`, `Train=480`, `Val=96`, `Test=128`); `oblique_pobl` enforces strict non-degenerate `k < m` (`k in {8,16,32,64,128}`, `28/28` layers) with full-rank `256D subspace-ridge (k=m=256)` logged separately; `mKNN` depth curves report autocorrelation-adjusted `circ_p` / `block_p` / `NW-HAC p` + `CBB/MBB 95% CI` (0 raw i.i.d. p); pinned DOFs: `c1_depth_pooling=equal_weight_mean_over_3_canonical_depths`, `i_val*=argmin_mid_mean_val_fp_kl(sR,P_obl)`, `delta_r2_obl_proc=P_obl-max(sR,sR_pca)`.

---

## 2. Live Execution, CPU RAM, VRAM, Teardown, & Real NVML Telemetry (`G4_RUNTIME_NVML_HYGIENE`)

| Stage | Guard | Peak VRAM (GiB) | Peak CPU RSS (GiB) | Post Alloc (B) | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok | Peak C | Throttle Mask (Doc / Undoc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `c1_c2_qwen_base` | `mem>=5G` | `3.0009` | `1.8956` | `0` | `2.00` | `195.5` | `75.77` | `4.1144` | `0.01523` | `80.0` | `0x404` (`SwPowerCap` / undoc `0x400`) |
| `c1_qwen_inst` | `mem>=5G` | `3.0009` | `1.8178` | `0` | `2.00` | `174.1` | `76.30` | `3.6904` | `0.01376` | `77.0` | `0x404` (`SwPowerCap` / undoc `0x400`) |
| `c1_c2_gemma4` | `mem>=5G` | `4.4791` | `2.0051` | `0` | `2.00` | `329.8` | `73.90` | `6.7693` | `0.02380` | `77.0` | `0x404` (`SwPowerCap` / undoc `0x400`) |
| `c2_graft_gemma4_to_qwen` | `mem>=5G` | `3.0973` | `1.7968` | `0` | `2.00` | `171.7` | `76.93` | `3.6695` | `0.01694` | `77.0` | `0x404` (`SwPowerCap` / undoc `0x400`) |
| `c2_graft_qwen_to_gemma4` | `mem>=5G` | `4.6398` | `1.9210` | `0` | `2.00` | `270.7` | `77.71` | `5.8424` | `0.02434` | `76.0` | `0x404` (`SwPowerCap` / undoc `0x400`) |

- Pure-CPU bridge fitting (`c2_fit_bridges_cpu`): peak CPU RSS = **`2.2050 GiB`** (`< 2.5 GiB`), elapsed = `483.6s`.

---

## 3. Part C1 — Strictly Nested Inner-CV Curl Steering (`G1_INNER_CV_CURL_STEERING`, 0 Test-Fold Selection)

- Max exact applied-vector `util_cap` KL across ALL folds: **`0.1498`** (`<= 0.15`); `util_oos` max KL: `1.5000`.
- Non-vacuity cells (`EAP > RandOrth >= +15 pp`, Holm `p<0.01`): `['qwen_base/ioi', 'qwen_inst/ioi', 'qwen_inst/induction']`.
- Gradient-free curl passing cells (`>= +5 pp` vs `Sym-J^TJ`, `CAA`, `RandOrth`, Holm `p<0.05`): `[]`.

| Model | Task | `TDT_unsup` | `TDT_curl` (0 EAP) | `TDT_arm3` (Diag) | `Sym-J^TJ` | `CAA` | `EAP` | `RandOrth` | `EAP-Rand` (Holm `p`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_base` | `ioi` | `5.2%` | `8.3%` | `56.2%` | `7.3%` | `9.4%` | `71.9%` | `6.2%` | `+65.6 pp` (`p=0.0045`) |
| `qwen_base` | `induction` | `1.0%` | `3.1%` | `13.5%` | `0.0%` | `0.0%` | `13.5%` | `0.0%` | `+13.5 pp` (`p=0.0180`) |
| `qwen_base` | `factual` | `4.2%` | `4.2%` | `3.1%` | `2.1%` | `4.2%` | `3.1%` | `1.0%` | `+2.1 pp` (`p=1.0000`) |
| `qwen_inst` | `ioi` | `3.1%` | `2.1%` | `49.0%` | `5.2%` | `3.1%` | `56.2%` | `3.1%` | `+53.1 pp` (`p=0.0045`) |
| `qwen_inst` | `induction` | `3.1%` | `3.1%` | `7.3%` | `0.0%` | `0.0%` | `17.7%` | `0.0%` | `+17.7 pp` (`p=0.0045`) |
| `qwen_inst` | `factual` | `3.1%` | `4.2%` | `3.1%` | `1.0%` | `2.1%` | `4.2%` | `2.1%` | `+2.1 pp` (`p=1.0000`) |
| `gemma4` | `ioi` | `0.0%` | `0.0%` | `0.0%` | `1.0%` | `5.2%` | `0.0%` | `0.0%` | `+0.0 pp` (`p=1.0000`) |
| `gemma4` | `induction` | `0.0%` | `0.0%` | `0.0%` | `1.0%` | `1.0%` | `0.0%` | `0.0%` | `+0.0 pp` (`p=1.0000`) |
| `gemma4` | `factual` | `1.0%` | `2.1%` | `0.0%` | `1.0%` | `1.0%` | `0.0%` | `0.0%` | `+0.0 pp` (`p=1.0000`) |

---

## 4. Part C2A — True Cross-Family Geometric Alignment (`G2_CROSSFAMILY_GEOMETRY`, Zero Shared Init)

| Direction | `sR` (28-L / Mid) | `sR_pca` | `Ridge (W_lin)` | `Oblique (P_obl)` | `Obl-Sym` | `Obl-Skew` | `MeanShift` | `RandOrth` | `LayerPerm` | `PairPerm` | `P_obl - BestProc` (Holm `p`) | Rel NMSE Red |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_to_qwen` | `0.1956` / `0.1921` | `0.2557` | `0.9292` | `0.8800` | `0.6439` | `-0.0148` | `-78.6307` | `-0.2667` | `0.1787` | `-0.0025` | `+0.6242` (`p=0.0010`) | `+80.22%` |
| `qwen_to_gemma4` | `0.1938` / `0.1913` | `0.2142` | `0.6630` | `0.5086` | `-198.9073` | `-198.8502` | `-8649.1776` | `-0.2851` | `0.1781` | `0.0003` | `+0.2944` (`p=0.0010`) | `+34.49%` |

- `gemma4_to_qwen` strict `k<m` & depth-autocorr audit: `strict k<m` enforced on **`28/28`** layers (`mean_opnorm=1.434`, `mean_asym=2.490`; 256D subspace-ridge `k=m=256` ref `R^2=0.8890`); $\Delta R^2$ `ac1=0.363`, `n_eff=13.1`, `CBB=[+0.4552, +0.7419]`, `MBB=[+0.5900, +0.7535]`, `HAC p=0.0000`; NMSE red `ac1=0.336`, `n_eff=13.9`, `HAC p=0.0000`.
- `qwen_to_gemma4` strict `k<m` & depth-autocorr audit: `strict k<m` enforced on **`28/28`** layers (`mean_opnorm=1.785`, `mean_asym=2.884`; 256D subspace-ridge `k=m=256` ref `R^2=0.5104`); $\Delta R^2$ `ac1=0.416`, `n_eff=11.5`, `CBB=[+0.2062, +0.3802]`, `MBB=[+0.2486, +0.3886]`, `HAC p=0.0000`; NMSE red `ac1=0.279`, `n_eff=15.8`, `HAC p=0.0000`.

---

## 5. Part C2B — Full-Prefix vs Last-Token Cross-Family Causal Grafting & `mKNN` (`G3_FULL_PREFIX_CAUSAL_TRACKING`)

### 5.1 Val-Selected Full-Prefix Depth (`i_val*`, Zero Test Leakage)

| Direction (`i_val*` -> Rec L) | Method | FP KL | FP Top-1 | FP Clean Acc | FP Swap All (Fact/IOI) | LT Swap All | Self-Swap FP / LT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_to_qwen` (`d19->L19`) | `procrustes_sr` | `7.2719` | `1.6%` | `51.0%` | `46.9%` (`47%`/`47%`) | `43.8%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `procrustes_pca` | `7.4259` | `0.8%` | `51.0%` | `51.6%` (`50%`/`53%`) | `42.2%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `ridge_wlin` | `4.1485` | `18.0%` | `46.9%` | `59.4%` (`69%`/`50%`) | `9.4%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `oblique_pobl` | `7.7110` | `3.1%` | `56.2%` | `51.6%` (`44%`/`59%`) | `48.4%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `mean_shift` | `10.9544` | `0.0%` | `50.0%` | `45.3%` (`41%`/`50%`) | `45.3%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `random_orth_null` | `10.9101` | `0.0%` | `51.0%` | `46.9%` (`44%`/`50%`) | `45.3%` | `100.0%` / `3.1%` |
| `gemma4_to_qwen` (`d19->L19`) | `layer_perm_null` | `7.4278` | `0.0%` | `58.3%` | `53.1%` (`56%`/`50%`) | `42.2%` | `100.0%` / `3.1%` |
| `qwen_to_gemma4` (`d13->L16`) | `procrustes_sr` | `1.5317` | `58.6%` | `99.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `procrustes_pca` | `1.5296` | `57.8%` | `99.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `ridge_wlin` | `0.1678` | `93.0%` | `100.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `oblique_pobl` | `0.4126` | `73.4%` | `100.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `mean_shift` | `9.7207` | `4.7%` | `70.8%` | `29.7%` (`9%`/`50%`) | `29.7%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `random_orth_null` | `1.5921` | `56.2%` | `100.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |
| `qwen_to_gemma4` (`d13->L16`) | `layer_perm_null` | `0.5455` | `73.4%` | `100.0%` | `0.0%` (`0%`/`0%`) | `0.0%` | `1.6%` / `1.6%` |

### 5.2 Middle-Depth (`d5..d22`) Full-Prefix vs Last-Token & `mKNN` Dissociation

| Direction | Mid FP KL (`sR` / `P_obl` / `W_lin`) | `P_obl` Mid KL Red (Holm `p`) | Mid FP Swap (`sR` / `P_obl`) | Mid LT Swap (`sR` / `P_obl`) | Mid Self FP / LT | `mKNN` Peak d (`val`) -> Swap | Peak FP Swap d (`sR`/`P_obl`) | `mKNN` vs Swap $\rho_s$ (`circ` / `blk` / `HAC p`; `CBB/MBB CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemma4_to_qwen` | `8.5385` / `9.9682` / `4.3993` | `-16.74%` (`p=1.0000`) | `53.0%` / `54.3%` | `45.8%` / `50.2%` | `100.0%` / `5.1%` | `d18` (`0.722`) -> `57.8%` | `d26` (`92.2%`/`93.8%`) | `-0.479` (`0.1071`/`0.0430`/`0.0503`; `[-0.75,+0.21]`/`[-0.71,+0.28]`) |
| `qwen_to_gemma4` | `5.3600` / `1.8186` / `0.4175` | `+66.07%` (`p=0.0010`) | `24.8%` / `16.4%` | `5.6%` / `0.7%` | `41.2%` / `10.9%` | `d18` (`0.722`) -> `0.0%` | `d27` (`89.1%`/`90.6%`) | `-0.397` (`0.2500`/`0.1279`/`0.0915`; `[-0.70,+0.01]`/`[-0.70,+0.08]`) |

### 5.3 Cross-Family `D_skew` / `D3` Gap Tracking Across 28 Matched Depths (`G3 3c`)

- Passing consistent-sign predictors (`|rho_s| >= 0.45`, Holm `p < 0.05` both directions): `[]`.

| Mode | Predictor | Target | `gemma4_to_qwen` $\rho_s$ (Holm `p` / circ `p`) | `qwen_to_gemma4` $\rho_s$ (Holm `p` / circ `p`) |
| :--- | :--- | :--- | :---: | :---: |
| `contrast_abs` | `skew_ratio` | `delta_r2_obl_proc` | `-0.4904` (`p=0.1234` / `0.1429`) | `-0.4018` (`p=0.4198` / `0.3929`) |
| `contrast_abs` | `skew_ratio` | `delta_kl_proc_obl` | `+0.0679` (`p=1.0000` / `0.8929`) | `+0.3372` (`p=0.7446` / `0.0357`) |
| `contrast_abs` | `full_d_skew_tan` | `delta_r2_obl_proc` | `-0.2135` (`p=1.0000` / `0.5357`) | `-0.6771` (`p=0.0100` / `0.0714`) |
| `contrast_abs` | `full_d_skew_tan` | `delta_kl_proc_obl` | `-0.3049` (`p=1.0000` / `0.7143`) | `-0.0400` (`p=1.0000` / `0.8571`) |
| `contrast_abs` | `henrici_nn` | `delta_r2_obl_proc` | `-0.4554` (`p=0.2549` / `0.1786`) | `-0.3963` (`p=0.4408` / `0.3929`) |
| `contrast_abs` | `henrici_nn` | `delta_kl_proc_obl` | `+0.0268` (`p=1.0000` / `1.0000`) | `+0.3788` (`p=0.4798` / `0.0357`) |
| `contrast_abs` | `d3_bending` | `delta_r2_obl_proc` | `-0.1264` (`p=1.0000` / `0.7500`) | `+0.1571` (`p=1.0000` / `0.8214`) |
| `contrast_abs` | `d3_bending` | `delta_kl_proc_obl` | `+0.6169` (`p=0.0100` / `0.1071`) | `+0.2135` (`p=1.0000` / `0.2143`) |
| `contrast_abs` | `gate_up_comm` | `delta_r2_obl_proc` | `-0.1855` (`p=1.0000` / `0.4643`) | `-0.3946` (`p=0.4408` / `0.2143`) |
| `contrast_abs` | `gate_up_comm` | `delta_kl_proc_obl` | `-0.1845` (`p=1.0000` / `0.7857`) | `-0.1199` (`p=1.0000` / `0.4643`) |
| `raw_mean` | `skew_ratio` | `delta_r2_obl_proc` | `-0.2961` (`p=1.0000` / `0.3929`) | `-0.1954` (`p=1.0000` / `0.7143`) |
| `raw_mean` | `skew_ratio` | `delta_kl_proc_obl` | `+0.0372` (`p=1.0000` / `1.0000`) | `+0.4871` (`p=0.1444` / `0.0357`) |
| `raw_mean` | `full_d_skew_tan` | `delta_r2_obl_proc` | `-0.1379` (`p=1.0000` / `0.7500`) | `-0.5731` (`p=0.0570` / `0.1071`) |
| `raw_mean` | `full_d_skew_tan` | `delta_kl_proc_obl` | `-0.4855` (`p=0.1799` / `0.4286`) | `+0.0120` (`p=1.0000` / `0.9643`) |
| `raw_mean` | `henrici_nn` | `delta_r2_obl_proc` | `-0.3968` (`p=0.4958` / `0.2143`) | `-0.3448` (`p=0.7446` / `0.4286`) |
| `raw_mean` | `henrici_nn` | `delta_kl_proc_obl` | `-0.0120` (`p=1.0000` / `1.0000`) | `+0.4122` (`p=0.5112` / `0.0714`) |
| `raw_mean` | `d3_bending` | `delta_r2_obl_proc` | `-0.0181` (`p=1.0000` / `1.0000`) | `+0.4975` (`p=0.1444` / `0.0357`) |
| `raw_mean` | `d3_bending` | `delta_kl_proc_obl` | `-0.0580` (`p=1.0000` / `0.7500`) | `+0.3361` (`p=0.7446` / `0.5357`) |
| `raw_mean` | `gate_up_comm` | `delta_r2_obl_proc` | `-0.3268` (`p=1.0000` / `0.4643`) | `-0.4975` (`p=0.1349` / `0.2857`) |
| `raw_mean` | `gate_up_comm` | `delta_kl_proc_obl` | `-0.3777` (`p=0.7421` / `0.6429`) | `+0.0323` (`p=1.0000` / `0.9286`) |
