# `Moissanite-Labs/transverse-interp / real-llm-tomography` Arm 3 Stage-1 Report — Live Real-LLM Transverse Defect Tomography & Causal Faithfulness

- **Schema:** `transverse_interp_arm3_verdict.v1`
- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `real-llm-tomography` / `arm3_real_llm_tomography`
- **Scope & Governance Status:** `N0` (Observational separation passes, while causal paper bar (G3_CAUSAL_FAITHFULNESS_BAR) is honestly falsified across all evaluated native models (0 waivers).)
- **Execution Order (`SmolLM2` skipped=True):** `inkling_silqing -> inkling -> gemma4 -> gemma4_siligemma -> qwen_base -> qwen_inst -> qwen_siliqwen2`
- **Overall Stage-1 Outcome:** **`PARTIAL_CAUSAL_FALSIFIED_NO_GO_FOR_PAPER`** (`overall_pass=False`)
- **Go/No-Go Paper Bar Condition 2 (`G3_CAUSAL_FAITHFULNESS_BAR`):** **`NO_GO_FOR_PAPER_HONEST_NEGATIVE`** (`models_clearing_bar=[]`, `second_order_waivers_allowed=False`)
- **Preregistration Anchor:** `PROTOCOL.md` (`sha256:dc99aebd0060c51cc6839ae25e8ada52a5dc6c1eb5db241c772eb5e8fd3bdd74`)
- **Verifier Script Anchor:** `verify_llm_tomography.py` (`sha256:e3425ca7b175da4d212b384a22c1ecafec6053dd4f77ca27598fc4b690e2f31d`)
- **Energy Control Tag & Denominator:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` / `logical_sequence_tokens_per_full_model_eval`

> *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 1. Kill-Gate Summary (`G1..G4`)

| Kill Gate | Preregistered Scope | Status |
| :--- | :--- | :---: |
| `G1_OBSERVATIONAL_SEPARATION` | Observational task (`ioi`/`induction`/`factual`) vs. BOTH `copy` AND `shuffled` nulls (`|d| >= 0.8`, Holm `p < 0.01` on BOTH) | **PASS** |
| `G2_CIRCUIT_LOCALIZATION` | 3-clause localization (`Qwen` Base/Inst/`SiliQwen 2.0`, `Inkling` `K=1..4` orbit specificity, `SiliGemma` `K=1..3` copy-uncontaminated) vs. Holm-corrected perm + random-proj nulls (`PARTIAL_FAIL_COPY_CONTAMINATED_OR_NONSPECIFIC_ORBIT`) | **FAIL** |
| `G3_CAUSAL_FAITHFULNESS_BAR` | **Crucial Causal Paper Bar (0 waivers):** TDT beats every 1st-order/sym baseline by `>= +0.03` `[0,1]` AUC OR `>= +5.0 pp` fair CV steering (`KL <= 0.15`, `95% CI > 0`) AND matches `EAP-IG`/`HVP-AtP` across `>= 2` models | **FAIL** |
| `G4_RUNTIME_NVML_HYGIENE` | Teardown (`alloc == 0`, parent post-exit `nvidia-smi < 50 MiB`, peak VRAM `<= 6.5 GiB`), NVML power+throttle+disclaimer, PREREG/receipt SHAs, & workspace hygiene | **PASS** |

---

## 2. Live Execution, VRAM, Post-Exit Teardown, & NVML Energy Telemetry (1 Model Per Guarded Worker)

All `J/tok` values use the unified denominator `logical_sequence_tokens_per_full_model_eval` with timestamped trapezoidal power integration and 20 Hz NVML clock-throttle polling. `Post Exit MiB` is measured in the CUDA-free parent after worker subprocess exit.

| Model Key | Display | BOS | Peak VRAM (GiB) | Post Alloc (B) | Post Exit MiB | Elapsed (s) | Avg W | Energy (Wh) | J/tok | Peak C | Throttle Mask |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inkling_silqing` | Inkling-2-Mini (Silqing V2 .slqi K=1..4) | `None` | `6.1797` | `0` | `2.0` | `148.2` | `63.37` | `2.6086` | `1.52850` | `77.0` | `0x44d` |
| `inkling` | Inkling-2-Mini (SiliInkling-2-Mini-FormA 48-Pass Streaming) | `None` | `0.6942` | `0` | `2.0` | `175.6` | `57.69` | `2.8143` | `0.69246` | `74.0` | `0x404` |
| `gemma4` | Gemma-4-E2B-it (Native BF16 GeGLU + PLE, bos=2) | `2` | `6.1124` | `0` | `2.0` | `265.6` | `67.29` | `4.9640` | `0.04387` | `75.0` | `0x404` |
| `gemma4_siligemma` | Gemma-4-E2B-it (SiliGemma V2 .slgb K=1/2/3, bos=2) | `2` | `2.6422` | `0` | `2.0` | `120.6` | `23.19` | `0.7770` | `1.10999` | `64.0` | `0x405` |
| `qwen_base` | Qwen2.5-1.5B Base (Native BF16 SwiGLU) | `None` | `4.0458` | `0` | `2.0` | `143.6` | `73.95` | `2.9504` | `0.02775` | `77.0` | `0x404` |
| `qwen_inst` | Qwen2.5-1.5B-Instruct (Native BF16 SwiGLU) | `None` | `4.0458` | `0` | `2.0` | `143.2` | `73.98` | `2.9430` | `0.02768` | `75.0` | `0x404` |
| `qwen_siliqwen2` | Qwen2.5-1.5B-Instruct (SiliQwen 2.0 .slqw U-1+MXFP8, bos=151643) | `151643` | `1.2594` | `0` | `2.0` | `203.4` | `21.01` | `1.1870` | `2.54367` | `62.0` | `0x401` |

---

## 3. Observational Separation (`G1_OBSERVATIONAL_SEPARATION`: Mechanistic Tasks vs. Copy AND Shuffled Nulls)

| Model | Task | Best Metric vs. Copy (`d`, Holm `p`) | Best Metric vs. Shuffled (`d`, Holm `p`) | Pass (AND) |
| :--- | :--- | :---: | :---: | :---: |
| `inkling` | `ioi` | `d3_bending` (`+1.75`, `p=0.2190`) | `kappa2_blk` (`-1.13`, `p=0.0120`) | FAIL |
| `inkling` | `induction` | `kappa2_blk` (`+5.39`, `p=0.0000`) | `kappa2_blk` (`+1.25`, `p=0.0049`) | PASS |
| `inkling` | `factual` | `kappa2_blk` (`+1.69`, `p=0.0002`) | `skew_ratio` (`-2.52`, `p=0.0470`) | FAIL |
| `gemma4` | `ioi` | `gate_up_comm` (`-2.60`, `p=0.0000`) | `gate_up_comm` (`-2.15`, `p=0.0000`) | PASS |
| `gemma4` | `induction` | `loop_holonomy` (`-1.35`, `p=0.0032`) | `attn_mlp_lie` (`-1.51`, `p=0.0010`) | PASS |
| `gemma4` | `factual` | `attn_mlp_lie` (`-2.30`, `p=0.0000`) | `attn_mlp_lie` (`-4.46`, `p=0.0000`) | PASS |
| `qwen_base` | `ioi` | `gate_up_comm` (`+2.06`, `p=0.0000`) | `kappa2_blk` (`+2.08`, `p=0.0000`) | PASS |
| `qwen_base` | `induction` | `attn_mlp_lie` (`-2.26`, `p=0.0000`) | `gate_up_comm` (`+1.01`, `p=0.0359`) | FAIL |
| `qwen_base` | `factual` | `attn_mlp_lie` (`+5.22`, `p=0.0000`) | `kappa2_blk` (`+3.49`, `p=0.0000`) | PASS |
| `qwen_inst` | `ioi` | `obl_orth_gap` (`+2.42`, `p=0.0000`) | `henrici_nn` (`-1.87`, `p=0.0001`) | PASS |
| `qwen_inst` | `induction` | `kappa2_blk` (`-2.08`, `p=0.0000`) | `gate_up_comm` (`+0.95`, `p=0.0492`) | FAIL |
| `qwen_inst` | `factual` | `attn_mlp_lie` (`+5.70`, `p=0.0000`) | `kappa2_blk` (`+2.62`, `p=0.0000`) | PASS |

---

## 4. Head-to-Head Causal Component Ablation Faithfulness AUC (`G3_CAUSAL_FAITHFULNESS_BAR` Part 1, Standard `[0, 1]`)

Combined Deletion/Insertion AUC with interior recovery strictly clipped to `[0.0, 1.0]` (overshoot beyond `1.0` logged separately in JSON; `TDT_hyb` = hybrid `EAP` + transverse geometry reweighting; `TDT_pure` = strictly gradient-free geometry; `Sym-J^TJ` = untied attn/mlp $J^\top J$ energy; `J-Lens` = corpus-averaged LOO sensitivity; Inkling `EAP` = unembedding logit-lens proxy). Honest wins, ties, AND losses reported verbatim.

| Model | Task | `TDT_hyb` | `TDT_pure` | `EAP` | `EAP-IG` | `HVP-AtP` | `J-Lens` | `Sym-J^TJ` | `Mag` | `Random` | Max Ov | Clears 1st-Ord `+0.03`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inkling` | `ioi` | `0.8740` | `0.8613` | `0.8714` | `N/A` | `N/A` | `N/A` | `0.7199` | `0.8624` | `0.6721` | `0.892` | NO |
| `inkling` | `induction` | `0.8855` | `0.4413` | `0.8816` | `N/A` | `N/A` | `N/A` | `0.5484` | `0.7987` | `0.5523` | `2.040` | NO |
| `inkling` | `factual` | `0.7628` | `0.8447` | `0.7611` | `N/A` | `N/A` | `N/A` | `0.4598` | `0.5245` | `0.6394` | `0.636` | YES |
| `gemma4` | `ioi` | `0.9269` | `0.9189` | `0.9254` | `0.9311` | `0.8955` | `0.9158` | `0.9221` | `0.9128` | `0.8408` | `0.266` | NO |
| `gemma4` | `induction` | `0.7915` | `0.6793` | `0.7837` | `0.8839` | `0.7690` | `0.4317` | `0.4691` | `0.5291` | `0.6313` | `0.381` | NO |
| `gemma4` | `factual` | `0.9199` | `0.8365` | `0.9201` | `0.9293` | `0.9008` | `0.7399` | `0.7806` | `0.8354` | `0.7884` | `0.013` | NO |
| `qwen_base` | `ioi` | `0.8896` | `0.7630` | `0.8970` | `0.9404` | `0.8567` | `0.7591` | `0.9451` | `0.8587` | `0.7686` | `1.200` | NO |
| `qwen_base` | `induction` | `0.9291` | `0.6230` | `0.8955` | `0.9440` | `0.9375` | `0.8756` | `0.9448` | `0.7986` | `0.7653` | `0.180` | NO |
| `qwen_base` | `factual` | `0.9342` | `0.7559` | `0.9355` | `0.9446` | `0.9444` | `0.8656` | `0.9440` | `0.8786` | `0.7842` | `0.074` | NO |
| `qwen_inst` | `ioi` | `0.8988` | `0.7231` | `0.8963` | `0.9452` | `0.9014` | `0.7585` | `0.9452` | `0.8697` | `0.7827` | `0.094` | NO |
| `qwen_inst` | `induction` | `0.9171` | `0.6354` | `0.9002` | `0.9452` | `0.9263` | `0.8761` | `0.9446` | `0.7977` | `0.7819` | `0.206` | NO |
| `qwen_inst` | `factual` | `0.9355` | `0.7494` | `0.9373` | `0.9454` | `0.9455` | `0.8685` | `0.9448` | `0.8763` | `0.7830` | `0.059` | NO |

---

## 5. Head-to-Head Causal Activation Steering (`G3_CAUSAL_FAITHFULNESS_BAR` Part 2: Strictly Disjoint CV, `KL <= 0.15` Enforced)

Matched-norm unit steering averaged over 3 canonical depths using **strictly disjoint k-fold CV** (`4`-fold on Gemma-4/Qwen2.5, `2`-fold on Inkling FormA) across **ALL** baselines (including `EAP`, `EAP-IG`, and `HVP-AtP` — zero test-prompt leakage), with exact held-out utility KL measured on every applied fold vector (`KL <= 0.15` enforced with zero over-cap fallback; `Sym-J^TJ` uses right singular vectors $V_k V_k^\top$; `Spec = gain / (KL + 0.01)` computed strictly at `best_alpha_under_kl_cap`).

| Model | Task | `TDT_obl` Flip/Spec | `TDT_skew` Flip/Spec | `Sym-J^TJ` Flip/Spec | `EAP` Flip/Spec | `EAP-IG` Flip/Spec | `HVP-AtP` Flip/Spec | `CAA` Flip/Spec | `Rand` Flip/Spec | Max KL | Clears `+5pp` Bar? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inkling` | `ioi` | `0.0%` / `12.1` | `0.0%` / `-3.2` | `0.0%` / `3.2` | `N/A` | `N/A` | `N/A` | `0.0%` / `6.6` | `0.0%` / `-4.1` | `0.0013` | NO |
| `inkling` | `induction` | `0.0%` / `26.0` | `0.0%` / `15.4` | `0.0%` / `21.5` | `N/A` | `N/A` | `N/A` | `0.0%` / `29.8` | `0.0%` / `19.0` | `0.0016` | NO |
| `inkling` | `factual` | `0.0%` / `3.7` | `0.0%` / `-1.8` | `0.0%` / `23.1` | `N/A` | `N/A` | `N/A` | `0.0%` / `12.6` | `0.0%` / `-1.6` | `0.0010` | NO |
| `gemma4` | `ioi` | `0.0%` / `0.4` | `0.0%` / `-76.9` | `0.0%` / `-134.8` | `0.0%` / `19.2` | `0.0%` / `19.3` | `0.0%` / `18.9` | `10.4%` / `20.5` | `0.0%` / `9.2` | `0.1477` | NO |
| `gemma4` | `induction` | `0.0%` / `7.0` | `0.0%` / `-21.2` | `0.0%` / `-6.4` | `0.0%` / `14.2` | `0.0%` / `13.1` | `0.0%` / `11.8` | `6.2%` / `54.9` | `0.0%` / `4.8` | `0.1468` | NO |
| `gemma4` | `factual` | `0.0%` / `0.1` | `0.0%` / `48.6` | `0.0%` / `53.1` | `0.0%` / `44.9` | `0.0%` / `24.4` | `0.0%` / `53.1` | `0.0%` / `11.6` | `0.0%` / `1.9` | `0.1463` | NO |
| `qwen_base` | `ioi` | `2.1%` / `5.5` | `54.2%` / `65.8` | `8.3%` / `11.3` | `81.2%` / `114.5` | `72.9%` / `111.6` | `75.0%` / `114.6` | `2.1%` / `2.5` | `0.0%` / `2.5` | `0.1360` | NO |
| `qwen_base` | `induction` | `0.0%` / `7.9` | `0.0%` / `-32.5` | `0.0%` / `2.7` | `41.7%` / `79.2` | `27.1%` / `64.0` | `41.7%` / `66.6` | `0.0%` / `33.9` | `0.0%` / `4.7` | `0.1496` | NO |
| `qwen_base` | `factual` | `0.0%` / `10.1` | `0.0%` / `-19.4` | `0.0%` / `4.2` | `6.2%` / `42.9` | `6.2%` / `46.7` | `4.2%` / `43.6` | `0.0%` / `9.1` | `0.0%` / `4.8` | `0.1491` | NO |
| `qwen_inst` | `ioi` | `0.0%` / `-6.1` | `54.2%` / `77.2` | `2.1%` / `13.7` | `62.5%` / `135.6` | `60.4%` / `113.3` | `60.4%` / `141.3` | `0.0%` / `2.4` | `0.0%` / `12.4` | `0.1017` | NO |
| `qwen_inst` | `induction` | `0.0%` / `10.9` | `0.0%` / `-35.8` | `0.0%` / `-6.3` | `47.9%` / `108.2` | `22.9%` / `78.9` | `33.3%` / `84.2` | `0.0%` / `42.0` | `0.0%` / `5.9` | `0.1403` | NO |
| `qwen_inst` | `factual` | `0.0%` / `12.6` | `0.0%` / `-26.7` | `0.0%` / `-6.1` | `10.4%` / `52.9` | `10.4%` / `56.2` | `10.4%` / `55.0` | `0.0%` / `9.6` | `0.0%` / `4.5` | `0.1349` | NO |

---

## 6. Post-Training, Quantization, & Loop-Pass Circuit Localization (`G2_CIRCUIT_LOCALIZATION`)

- **Sub-Clause Verdicts:** `qwen_loc_pass=True`, `inkling_orbit_loc_pass=False` (`orbit_copy_globally_damped=True`, `emergence_pass=True`), `siligemma_k_loc_pass=False` (`copy_contaminated=True`), `gemma4_kvshare_loc_pass=True` -> **`PARTIAL_FAIL_COPY_CONTAMINATED_OR_NONSPECIFIC_ORBIT`**.

### 6.1 `Qwen2.5-1.5B` Base vs. `Instruct` Rewiring vs. Layer-Permuted & Random-Projection Nulls (`(1+k)/(B+1)` + Holm)

| Operator | IOI vs. Factual Shift Cos | Perm Null Mean | Perm Q99 | Perm `p` | Perm Holm `p` | RandProj Q99 | RandProj Holm `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skew_ratio` | `+0.1709` | `+0.0018` | `+0.4965` | `0.1748` | `0.3497` | `+0.4549` | `0.5215` |
| `henrici_nn` | `+0.1956` | `+0.0025` | `+0.5183` | `0.0879` | `0.2637` | `+0.4302` | `0.5215` |
| `loop_holonomy` | `+0.6640` | `+0.0340` | `+0.4912` | `0.0010` | `0.0050` | `+0.4337` | `0.0050` |
| `d3_bending` | `+0.7803` | `+0.0636` | `+0.7812` | `0.0120` | `0.0480` | `+0.4158` | `0.0050` |
| `gate_up_comm` | `-0.3291` | `+0.0579` | `+0.4570` | `0.9580` | `0.9580` | `+0.4147` | `0.9610` |

### 6.2 3-Way `Qwen2.5-1.5B` Base vs. `Instruct` vs. `SiliQwen 2.0` (`.slqw`, Identical `bos=151643` Prompts)

| Suite | Base LD (Acc) | Instruct LD (Acc) | `SiliQwen 2.0` LD (Acc) | `SiliQwen - Inst` (`p_perm`) | `r(SiliQwen, Inst)` | Shift Pres `r` vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ioi` | `+6.160` (`100%`) | `+6.703` (`100%`) | `+6.769` (`100%`) | `+0.0660` (`p=0.6533`) | `+0.9477` | `+0.7488` |
| `induction` | `+4.379` (`100%`) | `+4.516` (`100%`) | `+4.623` (`100%`) | `+0.1076` (`p=0.4306`) | `+0.9474` | `+0.5646` |
| `factual` | `+7.285` (`100%`) | `+7.496` (`100%`) | `+7.275` (`100%`) | `-0.2207` (`p=0.1229`) | `+0.9753` | `+0.4666` |
| `copy` | `+6.223` (`100%`) | `+6.297` (`100%`) | `+7.645` (`100%`) | `+1.3479` (`p=0.0010`) | `+0.9245` | `+0.3522` |
| `shuffled` | `-0.594` (`31%`) | `-0.113` (`44%`) | `-0.186` (`44%`) | `-0.0724` (`p=0.5684`) | `+0.9597` | `+0.7735` |

### 6.3 `Inkling-2-Mini` (`Silqing V2` `K=1..4` Riccati Pass-4 + LoopCD) & `Gemma-4-E2B` (`SiliGemma V2` `K=1..3`)

| Suite | Inkling `d_LD(K3)` | Inkling `d_rho34` (Pass-4 Riccati) | Inkling `d_hol34` | Inkling `cos(dh4, copy)` | SiliGemma `d_LD(K2-K1)` (`p`) | SiliGemma `d_LD(K3-K1)` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ioi` | `-0.8460` | `-0.2504` (`p=0.0000`) | `-0.0311` | `+0.1667` | `-12.6294` (`p=0.0000`) | `-14.8070` (`p=0.0000`) |
| `induction` | `-0.2117` | `-0.1831` (`p=0.0000`) | `-0.0944` | `+0.2280` | `+0.1002` (`p=0.9498`) | `-0.5979` (`p=0.7315`) |
| `factual` | `+0.0514` | `-0.1978` (`p=0.0000`) | `-0.0742` | `+0.2473` | `-16.0894` (`p=0.0000`) | `-17.5070` (`p=0.0000`) |
| `copy` | `+0.0976` | `-0.0561` (`p=0.0000`) | `+0.0049` | `+1.0000` | `-6.4320` (`p=0.0000`) | `-7.4069` (`p=0.0000`) |
| `shuffled` | `-0.1703` | `-0.2086` (`p=0.0000`) | `-0.0188` | `+0.2346` | `-0.7456` (`p=0.5631`) | `-0.7005` (`p=0.6174`) |

- **Inkling-2-Mini Loop-Pass Emergence (`p=1 -> p=3`) & Pass-4 Riccati Specificity:** `IOI` logit-diff jumps **`+8.42`** (`p_perm_holm=0.0030` vs. `copy` `+0.01`, `p_shuf_holm=0.0030`); `Induction` jumps **`+2.11`** (`p_perm_holm=0.0060`). At pass 4 (`K=4`), `Riccati V2` fires live on GPU (`copy_d_rho34=-0.0561`, `copy_perm_p=0.0010`); `inkling_orbit_loc_pass=False`.
- **Gemma-4-E2B KV-Sharing Non-Normality Transition (`L0..14` vs. `L15..34` on IOI):** Henrici non-normality drops **`20.4x`** (`0.4240` -> `0.0208`, layer-perm Holm `p=0.0020`) and skew ratio drops `0.4131` -> `0.0804` (`p_holm=0.0020`) while `SiliGemma V2` `K=2/3` shows `copy` contamination (`copy_p_holm=[0.001998, 0.001998]`, `siligemma_k_loc_pass=False`).

---

## 7. Honest Oracle & Boundary Disclosure

1. **Oracle Transparency:** `Gemma-4-E2B-it` (`bos=2`, CPU `embed_tokens` + `PLE`, GPU 35 layers + `lm_head`) and `Qwen2.5-1.5B` (Base & Instruct) execute 100% exact native BF16 PyTorch autograd (`VJP`, `EAP`, `EAP-IG`, 2nd-order `HVP-AtP`, corpus-averaged LOO `J-Lens`, untied attn/mlp `Sym-J^TJ`, and full-vocab utility KL). `SiliQwen 2.0` (`.slqw`, `bos=151643`) executes bare-metal CUDA sm_86 U-1+MXFP8+SECDED logits/NLL parity alongside Base & Instruct (`SiliQwen 1.0` PyTorch wrapper is superseded by `.slqw`). `Inkling-2-Mini` executes both bare-metal `Silqing V2` `.slqi` (`K=1..4` orbits with live pass-4 Riccati V2 + LoopCD) and `SiliInkling-2-Mini-FormA` shard-by-shard streaming with black-box FD Jacobian/D3 probes and unembedding logit-lens proxy `EAP`.
2. **Radical Honesty on Go/No-Go Paper Bar (`G3_CAUSAL_FAITHFULNESS_BAR`) & Localization (`G2_CIRCUIT_LOCALIZATION`):** Zero waivers are applied for missing 2nd-order baselines (`models_clearing_bar` requires full 1st+2nd order matching), `G1_OBSERVATIONAL_SEPARATION` enforces strict `AND` vs BOTH `copy` and `shuffled`, and `G2_CIRCUIT_LOCALIZATION` fails honestly whenever `copy` shifts significantly or Riccati orbit damping is globally non-specific. Under `PROTOCOL` §4.4, `NO_GO_FOR_PAPER_HONEST_NEGATIVE` blocks publication spin whenever Condition 2 is not met.
3. **Workspace Hygiene (`G4_RUNTIME_NVML_HYGIENE`):** `scanned_files=11`, `weights=0`, `pyc=0`, `elf=0`, `crlf=0`, `symlinks=0`, `leaks=0`, `bare_asserts=0`, `unseeded_rng=0`.
