# Arm 3E Study Protocol — Simplex Polymerization Live GPU Experiment (`E1`, `E2`, `E4`)

- **Repository / Module / Arm:** `Moissanite-Labs/transverse-interp` / `simplex-polymer` / `arm3e_simplex_polymer`
- **Protocol Lock Timestamp (UTC):** `2026-12-03T01:50:00Z`
- **Scope Status:** **`N0`** (strictly locked pre-execution; honest negatives, partial confirmations, and empirical obstructions are reported verbatim with zero waivers).
- **Clean-Room License Boundary:** Upstream `simplex-safety/character-counts` has no declared license (`license: null`); therefore **ZERO code or prompts are copied**. Every corpus generator, statistical estimator, attention masker, SAE harness, harmonic analyzer, and spectral robustness operator in `verify_simplex_polymer.py` is 100% original clean-room code derived solely from mathematical definitions.
- **Scope, Directory & Immutability Guarantees:**
  - Exclusive module directory: `simplex-polymer/` (sibling to sealed `theory-lean/`, `superposition-grokking/`, `real-llm-tomography/`, `platos-key-base-instruct/`, `cross-family-stitching/`, `whitened-platos-key/`, `gl-gauge-theory/`, and `polymer-lean/`).
  - Locked sibling module anchors (listed in §1 below) are strictly **read-only and untouched**.
  - **`SmolLM2` is SKIPPED completely** (`smollm2_skipped = true`).
  - **Zero Binary / Weight Footprint in Repository:** `WEIGHTS=0 / ELF=0 / .pyc=0 / .npy=0 / .npz=0 / .pt=0 / .pkl=0 / CRLF=0 / symlinks=0`.
  - **Private Staging & `O_NOFOLLOW` Hygiene:** Cross-process hidden states and bridge matrices live strictly inside a fresh private `0700` directory (`tempfile.mkdtemp(prefix="simplex_polymer_")` in `/tmp`), accessed exclusively via `O_DIRECTORY|O_NOFOLLOW` ancestor walks + `O_CREAT|O_EXCL|O_NOFOLLOW` (`0o600`), and deleted cleanly before final verdict assembly and `--check`.
  - **Serialized GPU Execution Guard:** Every live GPU worker loads strictly **1 model per fresh OS process** directly onto `cuda:0` via zero-mmap `os.pread` streaming (row-sliced PLE on `Gemma-4-E2B`, layer-by-layer `.slqw`/`.slgb` dequantization, and row-sliced `embed_tokens` + 1-physical-layer streaming on `Inkling-2-Mini`), enforcing peak worker CPU RSS `VmHWM < 2.5 GiB`, peak VRAM `<= 6.5 GiB`, `post_teardown_allocated_bytes == 0`, parent-verified post-exit `nvidia-smi < 50 MiB`, and real 20 Hz NVML telemetry (`telemetry_complete == True`).
  - *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

---

## 1. Immutable Read-Only Anchors (Verified SHA-256)

### 1.1 Repository Sibling Anchors (Verified Offline on Every `--check` & `--cpu-selftest`)

| Anchor (Repository-Relative Path) | Verified SHA-256 | Role |
|---|---|---|
| `real-llm-tomography/verdict.json` | `9d8e995301c1c35ef211388114b8a0de8ac00d3c561bc3b1474d924bb6f0237f` | Sealed Arm 3 verdict |
| `platos-key-base-instruct/verdict.json` | `13e494037e3104c6f665bfb53541364bb003e4027cec24f24fd107a75db781f4` | Sealed Arm 3B verdict |
| `cross-family-stitching/verdict.json` | `1fbd03b5ea3d44bb8d903892b7582b08a0982315c765f38809da66e84e3df943` | Sealed Arm 3C verdict |
| `whitened-platos-key/PROTOCOL.md` | `80390e89048bd15e8d4a524e147c96459c9211e826ce1cbe8dea174291415f8e` | Sealed Arm 3D protocol |
| `whitened-platos-key/verdict.json` | `7481ebfd1a29e1bac7c326b69b1c252115a7eec16e294f1f9247379c23d05add` | Sealed Arm 3D verdict |
| `polymer-lean/STAGE1_VERDICT.json` | `cea46e4a24ab23136ede1fcda2c6340e490f1a79db22b21cbc5d6dd75630a685` | Companion Lean 4 polymer verdict |

### 1.2 Quantized Binary Checkpoint Anchors (Verified During Live GPU Execution Only)

| Checkpoint Artifact (Not Committed to Git) | Verified SHA-256 | Role |
|---|---|---|
| `siliqwen_2.0_u1_mxfp8.slqw` (`SILIQWEN_SLQW_PATH`) | `b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564` | Local SiliQwen 2.0 `.slqw` checkpoint (`4.73 bpw`) |
| `gemma4_formb_g32.slgb` (`SILIGEMMA_SLGB_PATH`) | `111a672f1d52ba835b67e08daf1ab12de950ee3f909d6c7906c7292d22e48929` | Local SiliGemma V2 `.slgb` checkpoint (`4.50 bpw`) |

---

## 2. Local Models & Exact 16-Depth Alignment Schedule (`HF_HUB_OFFLINE=1`, Zero Downloads)

1. **`qwen_base`** (`Qwen/Qwen2.5-1.5B`, BF16): `L=28`, `H=1536`, `bos=None`, `V=151,936`, dense SwiGLU + GQA.
2. **`qwen_inst`** (`Qwen/Qwen2.5-1.5B-Instruct`, BF16): `L=28`, `H=1536`, `bos=None` (`bos=151643` for exact `E2b` parity with `SiliQwen 2.0`).
3. **`siliqwen2`** (`siliqwen_2.0_u1_mxfp8.slqw`, `4.73 bpw` U-1 Sloane `Had.16.3` + `L0/L27` MXFP8, `bos=151643`): exact layer-by-layer `os.pread` PyTorch dequantization.
4. **`gemma4`** (`google/gemma-4-E2B-it`, BF16): `L=35`, `H=1536`, `bos=2`, `V=262,144`, GeGLU + row-sliced PLE + KV-sharing (`L15..34`) + `sliding_window=512` + `softcap=30.0`.
5. **`siligemma2`** (`gemma4_formb_g32.slgb`, `4.50 bpw` Block-H4 `g=32`, `bos=2`): exact layer-by-layer `os.pread` PyTorch dequantization + row-sliced PLE + exact Gemma-4 `512.0` proportional `full_attention` RoPE.
6. **`gemma4_had163`** (in-flight matched-BPW `4.50 bpw` `Sloane Had.16.3` `g=32` symmetric quantization-dequantization on `Gemma-4-E2B-it` transformer linear weights, `bos=2`): controlled rotation comparison against `Block-H4`.
7. **`inkling`** (`Inkling-2-Mini`, FormA): `24` physical layers executing `48` logical looped passes (`[0..5]` pre-loop, `[6..17] x 3` recurrent passes, `[18..23]` post-loop), `H=2304`, `bos=None`, `V=201,024`, MoE + `AttnRes`, 1-layer GPU streaming.

- **16 Strictly Monotone Cross-Family Depth Indices ($i \in \{0, \dots, 15\}$):**
  - $\ell_Q(i) = \operatorname{round}(27 i / 15) \in \{0, \dots, 27\}$ (`16` unique layers).
  - $\ell_G(i) = \operatorname{round}(34 i / 15) \in \{0, \dots, 34\}$ (`16` unique layers).
  - $\ell_I(i) = \operatorname{round}(47 i / 15) \in \{0, \dots, 47\}$ (`16` unique logical looped passes spanning pre-loop, passes `0/1/2`, and post-loop).
- Full per-layer curves (`L=28` Qwen, `L=35` Gemma-4, `16` Inkling passes) are computed for `c -> r`, `gate_up_comm`/`d3_bending`, `P=8/4/2` rFFT, and `henrici_nn`.

---

## 3. Clean-Room Corpora & Zero-Leak Split Disjointness

### 3.1 Corpus A — 3-Way Offset-Aligned Line-Wrapped Prose (`E1`, `E2a`, `E2b`, `E4`)
- Built strictly from **300 verified single-token, unique-4-character-stem English words** (`len 3..7`) whose standalone and leading-space forms produce **exact 1-to-1 character-offset alignment** across ALL THREE tokenizers (`tok_qwen.offset_mapping == tok_gemma4.offset_mapping == tok_inkling.offset_mapping`, shifted by `+1` for Gemma-4 `bos=2`).
- **Global Split Disjointness (Enforced Programmatically & in R5):** The 300-word vocabulary is partitioned into three strictly disjoint sets (`Train`: 160 words, `Val`: 60 words, `Test`: 80 words) with **ZERO shared words, ZERO shared 4-char stems, and ZERO shared normalized passages** across `Train / Val / Test`.
- Passages wrap lines greedily at target widths $W \in \{40, 50, 60, 70, 80, 90\}$ (4 wrapped lines + line-5 prefix, deterministic seeded RNG):
  - **`Train`:** `144` passages (`24`/width, `> 6,000` 3-way aligned tokens, strictly `> 2304` for full-rank $\Sigma_X, \Sigma_Y$ across all architectures).
  - **`Val`:** `36` passages (`6`/width, hyperparameter selection ONLY: $(\lambda_X, \lambda_Y)$ for $W_{\mathrm{white}}$, $\alpha$ for $W_{\mathrm{lin}}$, and `l_cross`).
  - **`Test`:** `72` passages (`12`/width, untouched during fitting/selection) — plus `12` matched unwrapped continuous-prose passages (same `Test` `W=60` word sequences with `\n` replaced by single space) for label-free `gate_up_comm`/`d3_bending` contrast, and `24` dedicated `Test` `W_R=60` causal transfer/ablation passages paired with `W_D in {40, 80}` donor references.
- Exact per-token labels on post-line-2 tokens (`line_idx >= 2`, after `>= 2` prior newlines): elapsed line count $c_t$, passage width $w_t$, remaining budget $r_t = w_t - c_t$ ($0 \le r_t < 40$), and sanity decoy $s_t = w_t + c_t$.

### 3.2 Corpus B — Periodic Hex Harvest (`E2b`)
- Clean-room random lowercase hex lines (`[0-9a-f]`, deterministic seed `20260301`), `4` sequences per width across all `80` widths $W \in \{20, \dots, 99\}$ (`320` sequences, `3` lines each), tracking exact character-end offset $c \in \{12, \dots, 75\}$ (`N = 64` bins, `>= 170` tokens per bin on both Qwen2.5 and Gemma-4) on lines `>= 2`.
- Exact Parseval-normalized rFFT power per layer $L$ and frequency bin $k \in \{1, \dots, 32\}$:
  $$\mathcal{P}_{\mathrm{norm}}(L, k) = w_k \sum_{j=1}^{H} \left|\mathcal{F}_k\!\left(\frac{X_c^{(L)}}{\|X_c^{(L)}\|_F}\right)_j\right|^2, \qquad w_k = \begin{cases} 2 & 1 \le k < 32 \\ 1 & k = 32 \end{cases}, \quad \sum_{k=1}^{32} \mathcal{P}_{\mathrm{norm}}(L, k) = 64,$$
  where $k=8 \leftrightarrow P=8$, $k=16 \leftrightarrow P=4$, $k=32 \leftrightarrow P=2$, and background non-harmonic bins are $k \in \{1,\dots,31\} \setminus \{8, 16, 24\}$. Harmonic SNR is $z_P(L) = (\mathcal{P}_{\mathrm{norm}}(L, k_P) - \mu_{\mathrm{bg}}(L)) / \max(\sigma_{\mathrm{bg}}(L), 10^{-8})$.
- Variable-width functional newline-step evaluation: `40` held-out hex prefixes testing next-token newline logit step $\Delta z_{\mathrm{NL}}(P) = \mathbb{E}[z_{\mathrm{NL}} \mid c \equiv 0 \pmod P] - \mathbb{E}[z_{\mathrm{NL}} \mid c \not\equiv 0 \pmod P]$ for $P \in \{8, 4\}$.

### 3.3 Corpus C — Controlled ReLU Helical Manifold (`E2a`) & Clean-Room Cyclic `M*` (`E4b`)
- **`E2a` Synthetic ReLU Manifold:** $d = 32$, $c \in \{1, \dots, 100\}$, ground-truth piecewise-linear ReLU feature network ($m = 16$ orthogonal active features encoding a helical count curve $\gamma(c)$ with explicit low-activation valley on $c \in [25, 40]$ plus isotropic nuisance background, disjoint seeded Train/Test draws — see §6 for exact sample counts `2400/1500` vs original `2000/1000` prose). Sparse affine SAEs ($L_0 \in \{6, 10, 16, 48\}$) trained strictly on Train are compared against training-free 2nd-order transverse jump operator (`TDT`, $\Delta^2 F$) with exact FLOPs tracking. Smooth real-LLM residuals (`Qwen2.5-1.5B`, `Gemma-4-E2B` mid-depth `c` manifolds) compare sparse SAE (`L0 = 10` vs `L0 = 48`) against training-free whitened tangent-SVD (logging `Arm 2` smooth 2nd-order `TDT` washout verbatim).
- **`E4b` Exact Clean-Room `M*` Corpus:** Cyclic `12`-state calendar/phase tokens + `48` seasonal/contextual helper tokens + `40` neutral filler tokens (`window = 8`, linear decay), computing exact $M^\star_{ij} = \frac{2(P_{ij} - P_i P_j)}{P_{ij} + P_i P_j}$ (`D_skew == 0`), zeroing the entire $12 \times 12$ direct cyclic block (`Mstar[C, C] = 0`), and evaluating top-2 circular manifold Procrustes $R^2$ recovery.

---

## 4. Mathematical Operators & Falsifiable Verification Gates (`G1..G4` — Zero Waivers)

All p-values use exact $(1+k)/(B+1)$ ($B = 2,000$); multiple tests use Holm–Bonferroni correction; depth-series inference uses circular block-permutation (`block_len = 3`, $B = 2,000$) and paired prompt/block bootstrap (`B = 2,000`). Notation: row-major data matrices $X \in \mathbb{R}^{N \times d_X}, Y \in \mathbb{R}^{N \times d_Y}$ map via $\hat{Y} = X W^\top$ corresponding to column-vector action $y = W x$.

| Gate ID | Exact Verification Clauses & Quantitative Thresholds | Pass Condition |
|---|---|---|
| **`G1_CR_TRANSFER_AND_D3`** *(E1: `c->r` + `GL(d)` `W_white` / `FP` / `rd_all` + `D3` Localizer)* | **(1_nv) Non-Vacuity:** Native clean `c -> r` variance decomposition (top-`128` SVD basis, `c`, `w`, `r = w - c`, decoy `w + c`, `count-preserving`, `remaining-preserving`, & `perm99` nulls) shows `max_L V_r(L) > max(perm99, count_preserving_99)` and positive early-to-late `V_r` rise on `>= 2/3` families (`Qwen2.5-1.5B`, `Gemma-4-E2B`, `Inkling-2-Mini`).<br>**(1a) `GL(d)` `W_white` Transfer & `2x2` `rd_all`/`FP` Bypass Elimination:** Across `6` ordered cross-family pairs (`Gemma4 <-> QwenBase`, `Inkling <-> QwenBase`, `Inkling <-> Gemma4`), `W_white` beats `random_whitened_orth_null` and `pair_perm_null` on depth-averaged Test $R^2$ (`95% CI > 0`, Holm `p < 0.01`) on `>= 5/6` pairs AND closes `>= 75%` of the `sR -> W_lin` cross-family sheet-NMSE gap on `2/2` `Gemma4 <-> QwenBase` and `>= 2/4` `Inkling` pairs; on live GPU cross-family sheet transfer (`W_R=60`, $w^* \in \{40, 80\}$) into `Qwen2.5-1.5B` and `Gemma-4-E2B`, `W_white` under `rd_all` or `FP` shifts recipient `P(\n)` significantly toward $w^*$ (`95% CI > 0`, Holm `p < 0.01` vs `random_whitened_orth_null`) on `>= 2/4` pairs AND `rd_all` cuts the matched `LT + none` `c*=60` conflict residual by `>= 50%` on `>= 2/4` pairs AND partial masks (`rd_last`, `rd_older`) strictly retain more conflict than `rd_all` on `>= 2/4` pairs.<br>**(1b) Unsupervised `D3`/`gate_up_comm` Localization:** Wrapped-vs-unwrapped `gate_up_comm` or `d3_bending` contrast correlates with $\Delta_L(V_r - V_c)$ (`rho_s >= +0.55`, block-perm `p < 0.05`) OR peaks within `+- 2` layers of the empirical `c -> r` crossover $\ell_{\mathrm{cross}}$ on `>= 2/3` architectures. | `1_nv AND 1a AND 1b` |
| **`G2_SAE_DEADZONE_AND_QUANT_WARP`** *(E2: `SAE b_dec` Dead-Zone Recovery + Quantized `P=8/4/2` Warp)* | **(2a) `SAE b_dec` Dead-Zone Recovery:** On the controlled ReLU helical manifold inside the sparse `L0 <= 10` SAE dead zone (`max_p < 0.05`), SAE MSE spikes to `>= 3.0x` active-zone MSE (collapsing onto `b_dec`), while training-free 2nd-order `TDT` exhibits `<= 10%` error increase (`F1 >= 0.90`) at `>= 100x` fewer FLOPs; on real-LLM mid-depth `c`-manifolds (`Qwen2.5-1.5B`, `Gemma-4-E2B`), training-free whitened tangent-SVD exhibits `<= 15%` error increase across the sparse SAE dead zone (smooth `TDT` washout logged verbatim).<br>**(2b) Quantized `P=8/4/2` Harmonic Warp (`SiliQwen 2.0` & `SiliGemma V2`):** Evaluated strictly on native BF16 active harmonics (`SNR >= 3.0 sigma` and `P_norm >= 2.0`; falling back strictly to `c -> r` survival if no hex harmonic passes native SNR — zero vacuous claims!): `SiliQwen 2.0` (`.slqw`, `4.73 bpw`) preserves active harmonics within `<= 15%` harmonic warp and `>= 0.90` subspace overlap (or `c -> r` `r >= 0.95` & `<= 10%` drop); in `Gemma-4-E2B`, `SiliGemma V2` (`Block-H4`, `4.50 bpw`) distorts active periodic planes (or `r`-subspace) significantly MORE than high-variance Prose PC1–3 (`paired delta >= +10 pp`, Holm `p < 0.05`), AND matched-BPW `Sloane Had.16.3` (`4.50 bpw`) strictly reduces periodic harmonic warp (or `c -> r` peak drop in `n=0` fallback) vs `Block-H4`. | `2a AND 2b` |
| **`G3_MSTAR_AND_HENRICI_AMP`** *(E4: `M*` Helper Subspaces × Non-Normal Henrici Amplification)* | **(3a) `Gemma-4-E2B` Henrici Cliff vs. `c -> r` Readout Alignment:** `Gemma-4-E2B` exhibits a sharp `L0..14 -> L15..34` Henrici non-normality drop (`unshared_nn / shared_nn >= 3.0x`, perm `p < 0.01`, strictly sharper than `Qwen2.5-1.5B` and `Inkling-2-Mini`), AND `henrici_nn(L)` negatively tracks `V_r(L) - V_c(L)` (`Spearman rho_s <= -0.45`, block-perm `p < 0.05`).<br>**(3b) `M*` Collective Helper-Subspace Robustness & Henrici Coupling:** Clean-room exact `M*` with zeroed direct cyclic block (`Mstar[C, C] = 0`) recovers `>= 0.85` circular manifold $R^2$ (`D_skew == 0.0`); on live transformers (`Gemma-4-E2B`, `Qwen2.5-1.5B`, `Inkling-2-Mini`), rank-1 dominant ablation retains `>= 50%` of `r`-encoding / `\n` signal while collective `k=8` helper-subspace ablation degrades commensurate `P(\n)` at `l_cross` significantly MORE than matched-norm random `k=8` ablation (`95% CI > 0`, Holm `p < 0.05`) on `>= 2/3` architectures, AND `Gemma-4-E2B` early non-normal layers (`L0..14`) show strictly larger oblique amplification `||P_obl||_2` on helper perturbations than post-cliff layers (`L15..34`, perm `p < 0.01`). | `3a AND 3b` |
| **`G4_RUNTIME_NVML_HYGIENE`** *(Engineering Integrity, Guarded GPU, NVML, Anchors, R5, `3x -I`, & Hygiene)* | All GPU stages serialized 1-model-per-proc via guarded runner (`--min-mem-gib 5 --require-gpu-idle --timeout-seconds 900`), peak VRAM `<= 6.5 GiB`, peak CPU RSS `VmHWM < 2.5 GiB` on every stage, `post_teardown_allocated_bytes == 0`, parent-verified post-exit `nvidia-smi < 50 MiB`, real 20 Hz NVML (`telemetry_complete == True`, `poll_ok >= 10`, `poll_fail == 0`, `mem_ok >= 10`, `mem_fail == 0`, `thr_ok >= 10`, `thr_fail == 0`, `0x1FF` bit decode + disclaimer), private `0700` `mkdtemp`+`O_NOFOLLOW` staging cleaned pre-assembly, all sibling anchors + `PROTOCOL.md` untouched, `smollm2_skipped == True`, `clean_room_only == True`, `3x -I` (`-I -B`, `-I -O -B`, `-I -B -W error`) `--check --test` bit-identical parity + all `37` domain-valid R5 controls PASS, `_strict_json_eq(rederived, verdict)` + `render_stage1_report(rederived) == REPORT.md`, zero binaries/weights/symlinks/CRLF/internal-IDs. | ALL engineering, telemetry, SHA, R5, and hygiene invariants hold |

---

## 5. Honest Verdict Classification Rule (Zero Spin)

- **`PASS_ALL_3E_CONFIRMED`** (`overall_pass = True`): `G1_CR_TRANSFER_AND_D3`, `G2_SAE_DEADZONE_AND_QUANT_WARP`, `G3_MSTAR_AND_HENRICI_AMP`, and `G4_RUNTIME_NVML_HYGIENE` ALL PASS.
- **`PARTIAL_HONEST_MIXED_OR_OBSTRUCTION`** (`overall_pass = False`): `G4_RUNTIME_NVML_HYGIENE` PASSES and `1_nv` (baseline `c -> r` non-vacuity) PASSES, while one or more scientific hypothesis gates (`G1_CR_TRANSFER_AND_D3`, `G2_SAE_DEADZONE_AND_QUANT_WARP`, `G3_MSTAR_AND_HENRICI_AMP`) FAIL on a verified empirical obstruction (reported verbatim without waivers).
- **`FAIL_INTEGRITY_OR_VACUOUS`** (`overall_pass = False`): `G4_RUNTIME_NVML_HYGIENE` FAILS or baseline non-vacuity `1_nv` FAILS.

---

## 6. Verification & Accounting Addendum (Strictly Append-Only, Zero Threshold Relaxation)

- **Original Protocol Prefix Invariant:** Lines above this section are pinned by `ORIGINAL_PROTOCOL_SHA256` and verified programmatically on every `--check` and `--cpu-selftest`.
- **Tightened Verification Specifications:**
  1. **Commensurate Live Helper Ablation (`G3` / `3b`):** All three model families (`qwen_base`, `gemma4`, `inkling`) execute identical live causal orthogonal projection ablation at their own `Val`-selected crossover layer `l_cross` (`qwen_base@L20`, `gemma4@L23`, `inkling@L41`) on the `24` held-out `Test` `text_c60` prompts, measuring commensurate probability drop `clean_p - ablate_p` in `[-1, 1]` on `P(\n)` (`ablation_metric = "p_nl_c60_drop_at_l_cross"`).
  2. **Non-Vacuous `c -> r` Fallback When `n_active_layer_harmonics == 0` (`G2` / `2b`):** When native BF16 exhibits zero active hex harmonics (`n_active_layer_harmonics == 0`), periodic harmonic warp/overlap/paired-delta fields are recorded as `null` (`N/A`, zero vacuous `0.0000`/`p=1.0` placeholders), and `SiliGemma V2` vs Prose PC1–3 distortion is evaluated directly via the paired per-layer top-3 `r`-subspace distortion fallback `delta_r_vs_prose(L) = (1 - ov_r(L)) - (1 - ov_prose(L))` (`paired bootstrap >= +0.10`, `p < 0.05`, `distortion_eval_mode = "c_to_r_subspace_fallback"`), while `Had.16.3` vs `Block-H4` compares `cr_peak_rel_drop` (with `cr_vr_pearson_r` and `mean_r_subspace_overlap` reported verbatim).
  3. **Exact Transfer Quorum & Matched Baselines (`G1` / `1a`):** No `self_2x2` waiver is permitted (`self_2x2` is diagnostic-only). Across the `4` ordered cross-family live GPU transfer pairs (`2` donors x `2` recipients), the explicit quorum is `>= 2/4` passing shift (`95% CI > 0`, Holm `p < 0.01`), `>= 2/4` passing matched same-prompt `LT+none -> LT+rd_all` conflict drop (`>= 50%`), and `>= 2/4` passing strict `AND` partial-mask retention (`conflict_c60_lt_rd_last > conflict_c60_lt_rd_all AND conflict_c60_lt_rd_older > conflict_c60_lt_rd_all`, evaluated with `8` significant digits retained). Matched `FP` conflict drops (`FP+none -> FP+rd_all` and `clean_c60 -> FP+none`) are logged cleanly with scientific notation for `< 1e-4`.
  4. **`SiliGemma V2` Exact Proportional RoPE Parity:** `_run_siligemma2_stage_core` uses exact Gemma-4 proportional `full_attention` RoPE denominator `512.0` (`head_dim`, `partial_rotary_factor = 0.25`, verified to `max_err = 5.96e-8 < 1e-6` against `Gemma4TextRotaryEmbedding`).
  5. **Audit & Telemetry Accounting Clarifications (Non-Blocking):**
     - **Synthetic ReLU Sample Counts (`E2a`):** `run_e2a_synthetic_relu_deadzone` draws disjoint seeded `Train N=2400 / Test N=1500` samples (vs. `2000 / 1000` in original §3.3 draft prose). Both splits are strictly disjoint seeded draws, and all E2a gates (`dead_mean_max_p=0.0 < 0.05`, `ratio=4.50x >= 3.0`, `TDT F1=0.9412`, `402.7x` FLOPs) and headline outcomes are invariant.
     - **Full-Forward `tokens_processed` Denominator:** In `qwen_base`, `qwen_inst`, `gemma4`, `gemma4_had163`, and `inkling`, `tokens_processed` counts full-model forward-trace passes and omits auxiliary single-layer MLP `D3` and Jacobian perturbation probe passes (`siligemma2` runs no Jacobian/`D3` probes and counts all sequence tokens directly). Energy-per-token is diagnostic-only (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`) and unused in any verification gate.
