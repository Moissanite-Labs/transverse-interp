# Arm 3 Study Protocol: Real-LLM Transverse Defect Tomography & Causal Faithfulness Benchmarks

## 1. Scope & Evaluated Models

This module evaluates observational separation, architectural/post-training/quantization circuit localization, and head-to-head causal faithfulness (component ablation AUC and strictly disjoint cross-validated activation steering) across `7` guarded single-model-per-process runs on `3` distinct LLM families:

1. **`Inkling-2-Mini`:**
   - Bare-metal `Silqing V2` (`.slqi`, `K=1..4` recurrent loop orbits with pass-4 Riccati + LoopCD).
   - `SiliInkling-2-Mini-FormA` 48-pass shard-streaming BF16 evaluation (black-box FD tomography + logit-lens proxy).
2. **`Gemma-4-E2B-it` (`bos=2`):**
   - Native BF16 PyTorch autograd (`GeGLU` + Per-Layer Embeddings + KV-sharing transition at `L15..L34`).
   - Bare-metal `SiliGemma V2` (`.slgb`, `K=1/2/3`, `bos=2`).
3. **`Qwen2.5-1.5B` (`SwiGLU`):**
   - `Qwen2.5-1.5B` Base (Native BF16 autograd).
   - `Qwen2.5-1.5B-Instruct` (Native BF16 autograd).
   - `SiliQwen 2.0` (`.slqw`, `U-1 + MXFP8 + SECDED`, `bos=151643`).

## 2. Evaluation Contracts & Radical Honesty Bars

- **Mechanistic Task Suites vs. Dual Nulls:** `ioi`, `induction`, and `factual` evaluated against **BOTH** `copy` AND `shuffled` null suites (strict `AND`, $|d| \ge 0.8$ and Holm-corrected $p < 0.01$ on both nulls).
- **Localization Clauses:**
  - `Qwen2.5` Base vs. Instruct rewiring cosine alignment vs. layer-permuted and random-projection nulls (`(1+k)/(B+1)` + Holm), plus 3-way parity with `SiliQwen 2.0`.
  - `Gemma-4-E2B` KV-sharing non-normality drop (`L0..14` vs. `L15..34`).
  - `Inkling-2-Mini` loop-pass emergence (`p=1 -> p=3`) and pass-4 Riccati orbit specificity (fails honestly if `copy` is globally damped).
  - `SiliGemma V2` `K=1..3` specificity (fails honestly if `copy` is contaminated).
- **Head-to-Head Causal Faithfulness Bar (Zero Waivers):**
  - **Component Ablation Faithfulness:** Combined Deletion/Insertion AUC clipped to `[0, 1]` comparing `TDT_hyb`, `TDT_pure` (gradient-free), `EAP`, `EAP-IG`, `HVP-AtP`, `J-Lens`, `Sym-J^TJ`, `Mag`, and `Random`.
  - **Activation Steering:** Matched-norm unit steering across strictly disjoint k-fold CV (`KL <= 0.15` enforced with zero over-cap fallback) comparing `TDT_obl`, `TDT_skew`, `Sym-J^TJ`, `EAP`, `EAP-IG`, `HVP-AtP`, `CAA`, and `Rand`.
  - **Paper-Go Bar:** Requires beating every 1st-order/symmetric baseline by `>= +0.03` AUC or `>= +5.0 pp` steering (`95% CI > 0`, `KL <= 0.15`) AND matching 2nd-order `EAP-IG`/`HVP-AtP` across `>= 2` native models (`0` waivers).
- **Runtime, Teardown & Energy Telemetry:**
  - Peak VRAM `<= 6.5 GiB`, worker post-teardown `alloc == 0`, CUDA-free parent post-exit `nvidia-smi < 50 MiB`, timestamped NVML power + clock-throttle polling, unified token denominator (`logical_sequence_tokens_per_full_model_eval`), and mandatory disclaimer:
  - *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

## 3. Verification Gates

| Gate ID | Acceptance Criterion |
| :--- | :--- |
| `G1_OBSERVATIONAL_SEPARATION` | Task suites separate from BOTH `copy` AND `shuffled` nulls (`|d| >= 0.8`, Holm `p < 0.01`) on majority of model-task cells. |
| `G2_CIRCUIT_LOCALIZATION` | All 4 localization sub-clauses pass without copy contamination or non-specific orbit damping. |
| `G3_CAUSAL_FAITHFULNESS_BAR` | Causal paper bar cleared across `>= 2` full-whitebox native models (`0` waivers). |
| `G4_RUNTIME_NVML_HYGIENE` | Guarded teardown, VRAM cap, complete NVML telemetry + disclaimer, deterministic receipt re-derivation, and clean workspace hygiene. |
