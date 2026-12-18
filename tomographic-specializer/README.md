# Tomographic Specializer

A two-way measurement of what post-training actually changes inside a language model, and whether those changes transfer across architectures. Direction 1 tomographs all 1,244 tensors of `thinkingmachines/Inkling-2-Mini-Base` against `thinkingmachines/Inkling-2-Mini` and certifies the resulting laws on held-out disjoint folds. Direction 2 takes the derived specialization blueprint to a different model family entirely — `Qwen/Qwen2.5-0.5B` on GSM8K — and tests whether the prior helps. It does not, and that null result is the point: the dominant axes of a MoE checkpoint pair are router↔expert co-adaptation and loop-controller reprogramming, none of which exist in a dense attention-only model.

## Direction 1 — 1,244-Tensor Tomography

Zero-copy mmap streaming across every tensor, one slice at a time. Group-disjoint discovery/validation splits enforced at layer, expert, and token granularity. Six hard audit gates, all passing.

### Audit gates (6/6 PASS)

| Gate | What it checks | Result |
|---|---|---|
| G1 Disjointness | Layer, expert, token splits don't overlap | PASS |
| G2 Artifact veto | No planted or synthetic structure detected | PASS |
| G3 Receipt integrity | 1,244 tensors base = 1,244 post, names match, 0 NaN/Inf | PASS |
| G4 Replication | 27/27 laws certify on held-out validation fold | PASS |
| G5 Unfloored honesty | 414 bitwise-frozen tensors verified, no floored deltas | PASS |
| G6 Blueprint synthesis | Certified laws compile into a usable prior | PASS |

Full receipt: [`results/audit_result.json`](results/audit_result.json). Full 1,244-tensor report (2.36 MB, not committed): SHA-256 `d64bad2d15d9e1d109989a5e19e573bd72e59d8f62dd9d76f3172bb373755215`.

### Certified laws (27/27 on held-out fold)

| Law | Discovery | Validation |
|---|---|---|
| Q > K > O > V | 0.5946 > 0.5299 > 0.4389 > 0.4079 | 0.5880 > 0.5232 > 0.4345 > 0.3960 |
| forget > gain > down | 0.6108 > 0.5516 > 0.4613 | 0.5943 > 0.5730 > 0.4655 |
| router early > late | 0.3172 > 0.1992 | 0.3148 > 0.2030 |
| router↔expert ρ (24 layers) | 0.62–0.93, all p = 0.001 | 0.47–0.92, all p = 0.001 |

Addressing tensors (Q, K, routers) move more than readout tensors (V, O). The forget gate moves more than gain or down. Early routers shift 1.59× more than late ones.

### Expert census (3,072 experts across 24 layers)

| Group | Layers | Gini | top10/bot10 | rel_frob | router ρ |
|---|---|---|---|---|---|
| NVFP4 | L0–19 (2,560 experts) | 0.0091 | 1.059 | — | 0.8040 |
| MXFP8 | L20–23 (512 experts) | 0.0696 | 1.565 | 0.5800 | 0.7665 |

Early experts are near-perfectly uniform in magnitude (Gini 0.0091) while their routers are tightly coupled to them (ρ ≈ 0.80). Late experts concentrate (Gini 0.0696, a 7.65× jump) inside the MXFP8 format tail.

### Metric-basis deconfounding

The apparent Gini discontinuity at L19→L20 was a measurement artifact: bounded binary `nibble_flip_rate` on NVFP4 layers was being compared against continuous `dequant_rel_frob` on MXFP8 layers. Recomputing every layer on the same continuous dequantized basis dissolves the cliff:

| Layer | Format | deq rel_frob | deq Gini | top10/bot10 |
|---|---|---|---|---|
| L0 | NVFP4 | 0.74880 | 0.02351 | 1.1485 |
| L10 | NVFP4 | 0.69511 | 0.04777 | 1.3573 |
| L18 | NVFP4 | 0.57541 | 0.06969 | 1.5244 |
| L19 | NVFP4 | 0.57533 | 0.06271 | 1.4637 |
| L20 | MXFP8 | 0.55054 | 0.07333 | 1.5944 |
| L21 | MXFP8 | 0.53371 | 0.08949 | 1.7518 |
| L22 | MXFP8 | 0.54118 | 0.07856 | 1.6469 |
| L23 | MXFP8 | 0.52182 | 0.07173 | 1.5685 |

No discontinuity. The ramp is smooth: early layers move harder and more uniformly (rel_frob 0.749, Gini 0.024), deep layers move less in norm (rel_frob 0.522) and about 3.8× more selectively (Gini 0.0895 at L21). Script: [`src/deconfound_gini.py`](src/deconfound_gini.py).

### MXFP8 E8M0 scale stability

Across the 512 MXFP8 experts (L20–23), the shared-exponent E8M0 scale **changed in 20.5%** of blocks (`w13_e8m0_scale_changed_rate` mean = 0.2050, `w2_e8m0_scale_changed_rate` mean = 0.2003). Put the other way: **79.5% of E8M0 scales are bitwise unchanged** after post-training. Where scales did change, the relative shift was only 0.0018 — the adaptation lives almost entirely in mantissa re-allocation within existing octaves, not in exponent restructuring.

### Vision encoder — bitwise frozen

All 414 vision tensors across 23 layers have ΔW ≡ 0 exactly (max rel_frob = 0.0). The projector interface moves surgically (rel_frob 0.0256, cos 0.9997) because the LLM core it feeds moved (rel_frob 0.5920). Zero gradient reached the vision backbone — a data/recipe fact, not a learning result.

### Vocabulary X-ray (201,024 tokens)

embed↔lm_head Spearman ρ = 0.8827 (p = 0.001). The largest embedding shifts concentrate on repurposed control slots (`<|unused_200051|>` at 2.0457) and the symbol systems the reasoning mix actually uses:

| Token class | Mean rel_frob |
|---|---|
| math/LaTeX/symbols | 0.4120 |
| digits | 0.4037 |
| code/syntax | 0.3972 |
| ASCII English | 0.3499 |
| non-ASCII/multilingual | 0.2449 |
| special/control | 0.0926 |

### Hadamard tail stability (FWHT B=256)

Post-training preserves near-Gaussian Hadamard coefficients. Attention BF16 excess kurtosis moves −0.00158 → −0.00535 (Δ = −0.00377); MXFP8 experts −0.00249 → −0.00488 (Δ = −0.00240). The delta is high-rank and channel-diffuse, so adding it to a near-Gaussian base keeps the marginal distribution near-Gaussian — which means FWHT-domain quantization guarantees derived at base time still hold after fine-tuning.

## Direction 2 — Cross-architecture transfer test (honest null)

The Direction 1 blueprint was applied as a LoRA prior to `Qwen/Qwen2.5-0.5B` — a 24-layer dense attention-only model with no MoE routers and no loop controllers — fine-tuned on GSM8K for 20 steps across 3 seeds. Three arms at matched parameter budget (~1.08M trainable params):

| Arm | Test NLL | Test PPL | Δ NLL vs base |
|---|---|---|---|
| Zero-shot base | 0.9678 | 2.63 | — |
| Uniform LoRA | 0.6431 | 1.90 | +0.3247 |
| Blueprint prior | 0.6437 | 1.90 | +0.3242 |
| Inverted prior (null) | 0.6448 | 1.91 | +0.3231 |

### Paired tests (per-example, seed-averaged, n=48)

| Comparison | mean ΔNLL | Wilcoxon p | Bootstrap CI95 |
|---|---|---|---|
| Blueprint vs Uniform | +0.0005 | 0.788 | [−0.0008, +0.0020] |
| Blueprint vs Inverted | −0.0011 | 0.075 | [−0.0025, +0.0004] |
| Uniform vs Inverted | −0.0016 | **0.02995** | [−0.0029, −0.0004] |

**Verdict: NULL_NO_DIFFERENCE.** The blueprint prior is statistically indistinguishable from uniform LoRA (p = 0.788). The only significant effect is that the *inverted* prior — which starves Q/K of parameters — is significantly *worse* than uniform (p = 0.02995, CI [−0.0029, −0.0004]).

This is the expected outcome and it is informative. The blueprint's dominant axes are router↔expert co-adaptation and rank-64 loop-controller reprogramming — structures that simply do not exist in a dense attention-only model. Projected onto Q/K/V/O alone, the prior carries almost no signal beyond what uniform allocation already provides. The one place the prior's logic does bind is negative: starving addressing tensors (Q/K) measurably hurts, consistent with the Direction 1 finding that addressing moves more than readout and carries lower error tolerance through the softmax exponential.

Full receipt: [`results/transfer_verdict_qwen25_05b_cpu.json`](results/transfer_verdict_qwen25_05b_cpu.json).

## Reproduce

```bash
# Direction 1: full tomography (requires both safetensors checkpoints)
python3 src/tomographic_specializer_engine.py \
    --base /path/to/Inkling-2-Mini-Base.safetensors \
    --post /path/to/Inkling-2-Mini.safetensors \
    --tokenizer /path/to/tokenizer.json \
    --out-dir ./run_dir1

# Direction 1: audit the report
python3 src/deterministic_auditor.py \
    --report ./run_dir1/TOMOGRAPHY_DISCOVERY_REPORT.json \
    --out-dir ./run_dir1/audit

# Direction 1: metric-basis deconfounding
python3 src/deconfound_gini.py \
    --base /path/to/Inkling-2-Mini-Base.safetensors \
    --post /path/to/Inkling-2-Mini.safetensors \
    --report ./run_dir1/TOMOGRAPHY_DISCOVERY_REPORT.json

# Direction 1: self-test (synthetic, no model needed)
python3 src/tomographic_specializer_engine.py --self-test --out-dir /tmp/st

# Direction 2: transfer test (requires Qwen2.5-0.5B + GSM8K)
python3 src/whitebox_specializer_transfer.py \
    --model-path Qwen/Qwen2.5-0.5B \
    --blueprint results/inkling2_specialization_blueprint.json \
    --out-dir ./run_dir2

# Direction 2: self-test (synthetic, CPU-only, <15s)
python3 src/whitebox_specializer_transfer.py --self-test --out-dir /tmp/st2
```

## Layout

```
tomographic-specializer/
├── README.md
├── src/
│   ├── tomographic_specializer_engine.py   # Direction 1 engine
│   ├── deterministic_auditor.py             # 6-gate fail-closed auditor
│   ├── deconfound_gini.py                   # metric-basis deconfounding
│   └── whitebox_specializer_transfer.py     # Direction 2 transfer harness
├── results/
│   ├── audit_result.json                    # 6/6 gates, 27/27 laws
│   ├── inkling2_specialization_blueprint.json
│   └── transfer_verdict_qwen25_05b_cpu.json # NULL_NO_DIFFERENCE
└── docs/
    └── MECHANISTIC_ANALYSIS.md              # recursive why-peel + deconfounding
```

See [`docs/MECHANISTIC_ANALYSIS.md`](docs/MECHANISTIC_ANALYSIS.md) for the full recursive mechanistic analysis — why the router moves more than the experts, why addressing dominates readout, why the vision backbone is exactly frozen, and where each peel terminates at bedrock.
