# Simplex Polymerization Live GPU Experiment (`simplex-polymer/`, Arm 3E)

Clean-room live GPU and offline CPU verification of three coupled hypotheses unifying `GL(d)` whitened bridging, prefix-KV attention bypass, SAE `b_dec` dead-zone collapse, quantized periodic-harmonic warp, and non-normal Henrici / `M*` helper-subspace robustness across **seven model configurations** (`Qwen2.5-1.5B` Base & Instruct, `SiliQwen 2.0` `.slqw`, `Gemma-4-E2B-it`, `SiliGemma V2` `.slgb Block-H4`, matched-BPW `Gemma-4 Had.16.3`, and looped-MoE `Inkling-2-Mini`; `SmolLM2` skipped).

- **Honest Empirical Verdict:** **`PARTIAL_HONEST_MIXED_OR_OBSTRUCTION`** (`overall_pass = False`, scope `N0`)
  - **`G1_CR_TRANSFER_AND_D3`: FAIL** (`1_nv = True`, `1a = True`, `1b = False`) — `c -> r` non-vacuity holds on `3/3` families (`qwen_base@L20`, `gemma4@L23`, `inkling@L41`); `W_white` closes `0.7676` mean 6-pair `GL(d)` NMSE gap (`beats_nulls = 6/6`), passes live GPU cross-family `2x2` sheet transfer (`shift = 4/4` Holm `p = 0.0020`, matched `LT+none -> rd_all` conflict drop `3/4` [`43.3%`, `99.9%`, `92.1%`, `94.4%`], strict-AND partial-mask bypass `partial = 4/4`); label-free `D3`/`gate_up_comm` localization passes only `1/3` (`qwen_base` `comm` peaks at `L19`, dist `1`).
  - **`G2_SAE_DEADZONE_AND_QUANT_WARP`: FAIL** (`2a = False`, `2b = False`) — Controlled ReLU `E2a` confirms `4.50x` sparse `L0 <= 10` SAE dead-zone MSE spike (`b_dec_residual_dist_ratio = 0.0000`) vs. `TDT` `F1 = 0.9412` (`0.0000` dead-zone error rise, `402.7x` fewer FLOPs), while real-LLM smooth `qwen_base` tSVD rises `1.0992` (`gemma4 = 0.0494`). On `E2b` with exact Gemma-4 `512.0` proportional RoPE (`max_err = 5.96e-8`), `SiliQwen 2.0` (`4.73 bpw`) preserves active `P8` harmonics (`n = 12`, warp `0.0931`, overlap `0.9312`, `c->r r = 0.9976`); on Gemma-4 (`n = 0` active hex harmonics, strict `c -> r` fallback), **`Had.16.3` (`4.50 bpw`) beats `SiliGemma V2 Block-H4` (`4.50 bpw`)** with **`2.04x` lower `c -> r` peak drop** (`0.0430` vs. `0.0878`), higher `c -> r` correlation (`r = 0.9077` vs. `0.8824`), and higher `r`-subspace overlap (`0.7935` vs. `0.7714`), while `Block-H4`'s `r`-minus-prose distortion (`delta = +0.0893`, `p = 0.0005`) falls strictly short of the `+0.10` threshold.
  - **`G3_MSTAR_AND_HENRICI_AMP`: FAIL** (`3a = False`, `3b = False`) — Clean-room exact `M*` recovers `R^2 = 0.9998` with zeroed direct cyclic block (`D_skew = 0.00000000`, no-helpers control `0.1803`), whereas on wrapped-prose inputs Gemma-4 early/late Henrici ratio is `0.57x` (`p = 0.9945`, `rho = 0.0866`), `||P_obl||_2` `p = 0.7611`, and commensurate live `P(\n)` helper ablation at `l_cross` clears `0/3` families (`live_helpers = 0/3`).
  - **`G4_RUNTIME_NVML_HYGIENE`: PASS** — `9/9` GPU stages guarded (`peak VRAM <= 4.473 GiB`, `peak RSS <= 2.491 GiB < 2.5 GiB`, `alloc_post = 0`, post-exit `nvidia-smi = 2.0 MiB`, complete 20 Hz NVML telemetry + laptop disclaimer), `37/37` domain-valid R5 negative controls PASS, `3x -I` bit-identical parity.

## Methodological & Accounting Notes (Transparent Disclosure)

1. **Synthetic ReLU Sample Counts (`E2a`):** `run_e2a_synthetic_relu_deadzone` draws disjoint seeded `Train N = 2400 / Test N = 1500` samples (vs. `2000 / 1000` in original draft protocol prose); both splits remain strictly disjoint seeded draws and all E2a gates/verdicts are invariant.
2. **Diagnostic `tokens_processed` Denominator:** In `metrics_qwen_base.json`, `metrics_qwen_inst.json`, `metrics_gemma4.json`, `metrics_gemma4_had163.json`, and `metrics_inkling.json`, `tokens_processed` counts full-model forward-trace passes and omits auxiliary single-layer MLP `D3` / Jacobian perturbation probe passes (`energy_j_per_tok` is diagnostic-only under `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and unused in any verification gate).
3. **Clean-Room Attribution:** Inspired by line-wrapping character-count geometry studied in `simplex-safety/character-counts` (undeclared upstream license); **zero** upstream code or prompts are copied anywhere in this repository.

## Offline CPU Verification (Zero Weights / Zero GPU Required)

```bash
# Exact receipt re-derivation, canonical JSON/report parity, & all 37 R5 adversarial controls
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -I -B simplex-polymer/verify_simplex_polymer.py --check --test

# Zero-GPU mathematical & binary-header CRC32 self-test
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -I -B simplex-polymer/verify_simplex_polymer.py --cpu-selftest

# CPU PyTorch mock-model, Had.16.3 SQNR, & Gemma-4 512.0 proportional RoPE self-test
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 -I -B simplex-polymer/verify_simplex_polymer.py --torch-selftest
```

See [`PROTOCOL.md`](PROTOCOL.md) for exact locked definitions and [`REPORT.md`](REPORT.md) for the programmatically rendered full result tables and NVML telemetry.
