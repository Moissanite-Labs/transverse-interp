# Arm 3C Study Protocol: Nested Inner-CV Curl Steering & True Cross-Family Plato's Key (`Gemma-4-E2B` $\leftrightarrow$ `Qwen2.5-1.5B`)

## 1. Scope & Research Motivations

This module evaluates two rigorous follow-up investigations built directly on `real-llm-tomography/` (Arm 3) and `platos-key-base-instruct/` (Arm 3B), with `SmolLM2` skipped (`smollm2_skipped = true`):

1. **Part C1 — Strictly Nested Inner-CV Curl Steering (`G1_INNER_CV_CURL_STEERING`):**
   - Resolves the Arm 3 steering probe-subspace anchor confound (`[tr_diff, tr_eap]`) and outer-test-fold `best_alpha` selection, enforces `Gemma-4-E2B` layer-wise `sliding_window=512` causal masks on `sliding_attention` layers alongside full causal masks on `full_attention` layers, and separates `specificity_ratio_of_means` from `specificity_mean_of_ratios`.
   - Tests strictly gradient-free / unsupervised Jacobian curl (`tdt_skew_unsup`, `tdt_skew_curl` without any `EAP` anchor) against `tdt_skew_arm3` (Arm 3 anchor diagnostic), `sym_jtj` (`V_k V_k^T` right-singular projector; plus `sym_jtj_unsup` diagnostic), `caa`, `eap`, and `rand_orth` (QR-orthogonalized against $\operatorname{span}\{\Delta h_{\mathrm{train}}, g_{\mathrm{EAP,train}}\}$) under **strictly nested 4-fold inner-CV** (`0` test-fold selection, exact applied-vector `util_cap KL <= 0.15` enforced per fold).

2. **Part C2 — True Cross-Family Geometric Bridging & Full-Prefix Grafting (`G2_CROSSFAMILY_GEOMETRY`, `G3_FULL_PREFIX_CAUSAL_TRACKING`):**
   - Moves beyond shared-initialization `Qwen2.5-1.5B` Base $\leftrightarrow$ Instruct (`Identity R^2 = 0.962–0.966`) to a **true zero-shared-initialization cross-family pair**:
     - `gemma4`: `google/gemma-4-E2B-it` (`L_G = 35`, `H = 1536`, `bos = 2` enforced, `GeGLU + PLE + KV-sharing` starting at `L15`, `sliding_window = 512`, `softcap = 30.0`, `V = 262,144`).
     - `qwen_base`: `Qwen/Qwen2.5-1.5B` Base (`L_Q = 28`, `H = 1536`, `bos = None`, `SwiGLU + GQA`, `V = 151,936`).
     - *Honest Architectural Asymmetry Disclosure:* Evaluated `Gemma-4-E2B` checkpoint is instruction-tuned (`-it`) while `Qwen2.5-1.5B` is Base; both run on identical plain-text completion prompts with zero chat templates.
   - Enforces programmatic **1-to-1 character-offset token alignment** (`offset_mapping` identical across every content position $t = 0, \dots, T-1$) and strict global **surface + entity + target + morphological-stem + prefix-4 disjointness** across `Train` (`480` prompts), `Val` (`96` prompts), and `Test` (`128` prompts forming `64` strictly equal-length counterfactual swap pairs: `32` Factual + `32` IOI, plus `32` General), alongside a `24`-prompt tomography subset across `28` canonical depth-matched layer pairs ($\ell_Q(i) = i$, $\ell_G(i) = \operatorname{round}(34i/27)$).
   - Compares `procrustes_sr` ($sR$), `procrustes_pca` ($m \in \{64,128,256,512\}$), `ridge_wlin` ($\alpha \in \{10^{-4}\dots 100\}$), and strict non-degenerate `k < m` Real-Schur + Sylvester `oblique_pobl` ($m=256, k \in \{8,16,32,64,128\}$, logging `oblique_sym_only`, `oblique_skew_only`, and full-rank `256D subspace-ridge k=m=256` separately) against `mean_shift`, `random_orth_null`, `layer_perm_null`, `pair_perm_null`, and within-model `self_swap_ceiling` under **full-prefix (`full_prefix`) vs. final-token (`last_token`)** grafting, `mKNN(k=10)`, autocorrelation-adjusted depth inference (`NW-HAC`, `CBB`, `MBB`, `block_perm`, `circ_shift`), and `28`-layer `D_skew`/`D3` gap tracking.

3. **Guarded Runtime, CPU RAM, NVML & Hygiene (`G4_RUNTIME_NVML_HYGIENE`):**
   - Strictly `1` model per fresh OS worker process via chunked `os.pread` streaming (`peak VRAM <= 6.5 GiB`, `peak CPU RSS < 2.5 GiB`, `post_teardown_allocated_bytes == 0`, CUDA-free parent post-exit `nvidia-smi < 50 MiB`), private `0700` `O_NOFOLLOW` ephemeral staging strictly outside the repository, real 20 Hz NVML power + clock-throttle telemetry + laptop disclaimer, and deterministic offline CPU re-derivation (`3x -I` parity + `31` domain-valid adversarial negative controls).
   - *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

---

## 2. Verification Gates (Zero Waivers)

Permutation p-values use exact $(1+k)/(B+1)$ ($B = 2,000$); multiple tests use Holm–Bonferroni correction; paired bootstrap CIs use $B_{\mathrm{boot}} = 2,000$ seeded resamples.

| Gate ID | Sub-Clauses & Exact Thresholds | Pass Condition |
| :--- | :--- | :--- |
| **`G1_INNER_CV_CURL_STEERING`** | **(1a) Nested Integrity & Non-Vacuity:** `0` test-fold selection, `100%` of fold vectors satisfy exact `util_cap KL <= 0.15`, and `eap` beats `rand_orth` by `>= +15.0 pp` (`95% CI > 0`, Holm `p < 0.01`) on `>= 2` `(model, task)` cells.<br>**(1b) Gradient-Free Curl Survival:** At least one of `{tdt_skew_unsup, tdt_skew_curl}` beats ALL THREE of `{sym_jtj, caa, rand_orth}` by `>= +5.0 pp` (`95% CI > 0`, Holm `p < 0.05`) on `>= 1` task in `>= 2` models (OR `>= +5.0 pp` pooled across all 3 tasks in `>= 1` model). | `1a AND 1b` |
| **`G2_CROSSFAMILY_GEOMETRY`** | **(2a) Real-vs-Null Separation:** Across middle depths `i in [5, 22]` in BOTH directions, EVERY learned bridge beats ALL nulls (`mean_shift`, `random_orth_null`, `layer_perm_null`, `pair_perm_null`) on Test $R^2$ and cosine (`d >= 0.8`, Holm `p < 0.01`) AND achieves mean middle-depth Test `R^2 >= 0.25`.<br>**(2b) Oblique-vs-Procrustes Superiority:** Across all `28` depths in BOTH directions, strict `k < m` `oblique_pobl` beats `max(procrustes_sr, procrustes_pca)` by `>= +0.02` Test $R^2$ (OR `>= 5.0%` rel NMSE red) with `95% CI > 0` & Holm `p < 0.01`, staying `<= 0.02` $R^2$ below `ridge_wlin`. | `2a AND 2b` |
| **`G3_FULL_PREFIX_CAUSAL_TRACKING`** | **(3a) Full-Prefix Causal Validity:** At Val-selected `i_val*` in BOTH directions, `procrustes_sr` and `oblique_pobl` beat ALL nulls on full-vocab KL by `>= 0.50` nats (Holm `p < 0.01`), achieve clean Factual+IOI acc `>= 65%`, achieve FP counterfactual swap `>= 20%` vs `random_orth_null` (Holm `p < 0.01`), and `gemma4_to_qwen` middle-depth FP swap exceeds LT swap (`self_swap_ceiling >= 80%`).<br>**(3b) Oblique Causal Advantage:** Across `i in [5, 22]` (or at `i_val*`) in BOTH directions, `oblique_pobl` beats `procrustes_sr` by `>= 10.0%` rel FP KL red or `>= +3.0 pp` FP swap (`95% CI > 0`, Holm `p < 0.01`).<br>**(3c) `D_skew` / `D3` Gap Tracking:** Across `28` depths, at least one predictor `{skew_ratio, full_d_skew_tan, henrici_nn, d3_bending, gate_up_comm}` achieves `|rho_s| >= 0.45`, Holm `p < 0.05`, same sign in BOTH directions against `Delta R^2` or `Delta KL`. | `3a AND 3b AND 3c` |
| **`G4_RUNTIME_NVML_HYGIENE`** | Serialized 1-model-per-proc guarded execution, `peak VRAM <= 6.5 GiB`, `peak CPU RSS < 2.5 GiB`, `post_teardown_allocated_bytes == 0`, CUDA-free parent post-exit `nvidia-smi < 50 MiB`, complete NVML telemetry + disclaimer, verified anchor SHAs, `3x -I --check --test` parity (`31` R5 controls), and clean workspace/staging hygiene. | ALL engineering, telemetry, SHA, and hygiene checks pass |

---

## 3. Honest Outcome Classification Rule

- **`PASS_ALL_ARM3C_CONFIRMED`** (`overall_pass = True`): ALL four gates `G1..G4` PASS.
- **`PARTIAL_HONEST_MIXED_OR_NULL`** (`overall_pass = False`): `G4` PASSES and baseline validity (`1a AND 2a`) PASSES, while one or more scientific superiority/causal/tracking clauses (`1b`, `2b`, `3a`, `3b`, `3c`) FAIL.
- **`FAIL_INTEGRITY_OR_NULL_COLLAPSE`** (`overall_pass = False`): `G4` FAILS or baseline validity (`1a` or `2a`) FAILS.
