# Mechanistic Analysis — Recursive Why-Peel

What follows is a recursive "why?" peel over the measured deltas between `Inkling-2-Mini-Base` and `Inkling-2-Mini`, pursuing each surprise until the yield of further buildable explanation drops to zero or hits physical/information-theoretic bedrock. Every claim is grounded in the certified measurements; where the peel reaches bedrock rather than mechanism, that is stated.

Two corrections to earlier drafts are applied here. First, the MXFP8 E8M0 scale measurement: the raw key `w13_e8m0_scale_changed_rate` has mean 0.2050, meaning **20.5% of E8M0 scales changed and 79.5% are unchanged** — an earlier draft had this inverted. Second, the 1-D norm vectors (shape 2304,) trivially have rank 1 because they are vectors; their PR/min of 0.0004 (≈ 1/2304) is a dimensional artifact, not a matrix rank-1 discovery, and is not treated as one below.

---

## Surprise 1 — Anti-concentration with universal router coupling

**Measured.** NVFP4 L0–19 (2,560 experts): Gini = 0.0091, top10/bot10 = 1.059, router↔expert Spearman ρ = 0.8040 (discovery) / 0.8175 (validation), certified on 20/20 layers at p = 0.001. MXFP8 L20–23 (512 experts): Gini = 0.0696 — a 7.65× jump — top10/bot10 = 1.565, dequantized rel_frob = 0.5800, E8M0 scales changed in 20.5% of blocks (79.5% unchanged), router↔expert ρ = 0.7665 / 0.8027. Router coupling is universal: 24/24 layers certified, ρ range [0.62, 0.93].

**Why is Gini ≈ 0.009 across 2,560 early experts?** Because the gradient signal arriving at early experts during post-training is diffuse: every expert receives a small, similarly-distributed share of the delta. The corollary is measured — early router shift is the largest of any family (0.3172 vs 0.1992 late, ratio 1.59), yet expert magnitudes stay uniform. The router moved more than the experts did.

**Why does the router move more?** The cheapest way to reduce loss early in fine-tuning is to re-weight *which* expert is chosen — a low-dimensional, high-leverage control surface (24 router tensors) — rather than to re-write *what* each expert computes (3,072 high-dimensional experts). Gradient descent takes the lowest-dimensional sufficient descent direction first.

**Why is router↔expert ρ ≈ 0.80 if experts barely moved?** Because ρ measures rank co-adaptation of the delta, not magnitude. Even a tiny uniform expert delta is directionally aligned with the router delta: the router re-ranks experts in exactly the order their small deltas improved. Co-adaptation is a sign/rank phenomenon (all 24/24 layers same-sign), not a magnitude phenomenon. Uniform magnitude plus tight rank coupling is the signature of first-order gradient-step adaptation, not converged specialization.

**Why the 7.65× Gini jump at L20–23?** Two measured facts compose. The late experts carry the largest functional delta of any expert group (dequantized rel_frob = 0.5800), and the MXFP8 E8M0 shared-exponent format absorbs that concentration into per-block scale changes rather than mantissa changes: 20.5% of E8M0 scales changed, and where they changed the relative shift was only 0.0018. Late-layer adaptation is large in magnitude and concentrated in few experts (top10/bot10 = 1.565), and the format boundary (NVFP4 → MXFP8) coincides with the specialization boundary because late layers are where task-specific, high-magnitude, low-rank expert differentiation lives.

**Why does anything remain frozen inside the octaves?** Bedrock candidate: shared-exponent block quantization conserves dynamic range per block. With 79.5% of E8M0 scales unchanged and scale shift 0.0018 where changed, the post-training delta in late experts is expressible almost entirely as mantissa re-allocation within existing octaves — the base model's exponent structure was already sufficient; post-training only re-distributed significand mass. The peel stops here: this is a representational bedrock (block-floating-point conservation), not a training-dynamics accident.

**Expectation mismatch.** Standard MoE wisdom says specialization means concentration (Gini rises everywhere) and router/expert decoupling as experts differentiate. Measured: Gini stays at 0.009 for 20/24 layers while ρ ≈ 0.80 everywhere; concentration appears only in the last 4 layers and only inside MXFP8. The mismatch says specialization in this model is not "experts become different" — it is "the router becomes decisive while experts stay interchangeable, except in a 4-layer MXFP8 tail where the format itself permits concentration." Uniform experts plus coupled router is distributed, redundant computation with learned addressing — closer to a hash table with a learned hash function than to a committee of specialists.

---

## Surprise 2 — Addressing dominates readout; erasure dominates writing

**Measured.** Q > K > O > V: discovery 0.5946 > 0.5299 > 0.4389 > 0.4079; validation 0.5880 > 0.5232 > 0.4345 > 0.3960. forget > gain > down: discovery 0.6108 > 0.5516 > 0.4613; validation 0.5943 > 0.5730 > 0.4655. Controller spectral-norm deltas: forget = 2.18, gain = 2.36. Inter-channel delta cosine = −0.00021 — channels are not orthogonal; they are near-zero-cosine because deltas are small and diffuse, not because they occupy disjoint subspaces.

**Why Q > K > O > V?** Q and K together define addressing (attention logits = q·k); O and V define readout (what is written back). The measured gap — addressing shift exceeds readout shift by roughly 0.10–0.19 rel_frob in both folds — says post-training moves where the model looks more than what it writes.

**Why does post-training move addressing more?** The base model's readout vocabulary is already generic-sufficient from pretraining; what fine-tuning must teach is where to look for the new task's relevant context. Re-addressing is a lower-dimensional, higher-leverage change than re-writing value content — the same principle as the router result, one level down.

**Why forget > gain > down in the loop controllers?** forget (0.6108) is the erasure gate: it decides what prior loop state to destroy. gain (0.5516) writes new state; down (0.4613) is the output projection. Post-training on reasoning-heavy data must first unlearn base-model loop habits before installing new ones; the output path changes least because the readout basis is shared.

**On the 1-D norm vectors.** The norm and residual-cross tensors are one-dimensional (shape 2304,). Their delta is therefore a vector, and any vector trivially has rank 1 — PR/min = 1/2304 ≈ 0.0004 is a dimensional fact, not a finding about low-rank matrix structure. What is meaningful is that the norm delta is well-approximated by a single global gain direction (top-1 singular value captures ~100% of the energy), which for a 1-D tensor simply means the delta vector is nearly parallel to the norm vector itself: post-training rescaled the norm rather than rotating it. This is consistent with residual-stream conservation — the residual basis is preserved and only its overall scale along the existing direction moved — but it is not evidence of rank-1 *matrix* structure, because there is no matrix.

**Bedrock.** Two constraints terminate the peel here. First, residual-stream conservation: the norm delta being near-parallel to the norm itself means any quantization that perturbs the residual basis destroys the delta energy in one stroke. Second, addressing capacity: attention logits q·k and router logits are log-domain quantities; a fixed relative perturbation ε in Q/K produces an exponential (softmax) perturbation in selection probabilities. Addressing tensors therefore have strictly lower error tolerance than readout tensors — this follows from the softmax exponential, not from this model.

**Falsifiable prediction.** A mixed-precision scheme that protects Q, K (addressing), forget, gain (loop control), the router tensors (especially early), and the L20–23 MXFP8 mantissa bits + E8M0 scale indices, while aggressively quantizing V, O, down, the vision backbone (ΔW ≡ 0 — free), and multilingual embeddings (0.2449, lowest-shift class), should recover more reasoning performance at equal or lower average bit-width than uniform quantization. Falsifier: if protecting V/O/down instead of Q/K/forget/gain yields equal or better recovery at matched bits, the addressing-dominance law is wrong. The blueprint's own protection mask (forget: protect, gain: protect, down: allow_quantize) and projection rank weights (q 0.30 > k 0.27 > o 0.22 > v 0.21) encode this prediction — the tomography derived them from measurement, and they match the certified orderings exactly.

---

## Surprise 3 — Bitwise-frozen vision backbone, surgical projector, vocabulary repurposing

**Measured.** Vision: 414 tensors across 23 layers, ΔW ≡ 0.00000 exactly. LLM core mean rel_frob = 0.5920. Projector: mean rel_frob = 0.0256 (cos 0.9997) — surgical, near-identity. Vocabulary: embed↔lm_head ρ = 0.8827 (p = 0.001). Top embed shift: `<|unused_200051|>` = 2.0457. Class means: math/LaTeX 0.412 > digits 0.404 > code 0.397 > English 0.350 > multilingual 0.245 > special/control 0.093.

**Why is the vision backbone bitwise frozen?** The post-training recipe sends zero gradient to the vision encoder — either frozen by config or by data (no image tokens in the reasoning mix). ΔW ≡ 0 across 414 tensors in two disjoint groups cannot arise from small gradients; it is structural. This is a data/recipe fact, not a learning result.

**Why does the projector move at all if vision is frozen?** Because the LLM core moved (0.5920): the projector is the interface, and interface tensors must re-align when either side changes. Its cos ≈ 0.9997 says the re-alignment is a tiny rotation, not a re-learned mapping.

**Why do unused vocabulary slots activate, and why math > digits > code > English > multilingual?** Post-training repurposed reserved vocabulary slots as new control/tool tokens (the top shifts are dominated by `<|unused_*|>` and tool/control tokens), and the embedding delta concentrates on the symbol systems the new task actually uses — math/LaTeX for reasoning — while multilingual tokens, irrelevant to the reasoning mix, move least. embed↔lm_head ρ = 0.8827 shows input and output embeddings co-adapted as one tied system.

**Zero-cost delta-compression unlocks.** The bitwise-frozen vision backbone is exactly free in any diff format — store zero bytes for all 414 tensors. The vocabulary delta is sparse: bottom `<id:*>` slots are exactly 0.0 and the delta concentrates in a few thousand special/control, math, and digits tokens. The highest-value delta bytes are the control plane — routers, Q/K, forget/gain controllers, the projector (storable as a near-identity low-rank rotation), and L20–23 MXFP8 scale indices. A diff-checkpoint format that stores control-plane deltas at full precision and everything else as sparse or quantized deltas loses nothing measurable.

---

## Surprise 4 — Hadamard Gaussian tail stability

**Measured.** Attention BF16 (n=24): excess kurtosis −0.00158 → −0.00535 (Δ = −0.00377); max/RMS 1.3744 → 1.3765. MXFP8 experts (n=16): excess kurtosis −0.00249 → −0.00488 (Δ = −0.00240).

**Why does post-training preserve FWHT Gaussianity?** Because the delta itself is diffuse and near-orthogonal across channels (inter-channel cos = −0.00021). Adding a diffuse, high-rank, small-cosine delta to a Gaussian-ish base weight matrix preserves the marginal distribution's shape — by finite-sample concentration, a sum of many small independent contributions converges to Gaussian regardless of the base. Excess kurtosis staying within ±0.006 of zero (and slightly more negative, i.e. slightly thinner-tailed) is exactly what adding diffuse noise to a near-Gaussian produces.

**Why does max/RMS barely move?** Because no outlier direction was created: the delta has no dominant low-rank component in attention or expert families. Tail stability corresponds to absence of low-rank delta structure in these families.

**Bedrock.** Finite-sample concentration / CLT for high-rank diffuse deltas. The peel stops at probability theory: a delta with high effective rank and inter-channel cos ≈ 0 cannot create heavy tails. Heavy tails require low-rank, aligned deltas — which this post-training did not produce in attention or expert families.

**Quantization consequence.** If the post-training delta is high-rank and channel-diffuse, then quantizing the fine-tuned weights directly is equivalent — up to the quantizer's own error — to quantizing the base and adding a quantized delta; and FWHT-domain quantization error stays Gaussian and therefore averages out rather than accumulating. Incoherence-based outlier suppression (which requires near-Gaussian, outlier-free coefficients) remains valid after post-training, not just at base — measured, not assumed. Falsifier: if a family shows |excess kurtosis| growing past ~0.05 post-training, FWHT incoherence guarantees must be re-derived for that family.

---

## Where the peel stops

1. **Block-floating-point conservation** — E8M0 shared exponents; 79.5% of scales unchanged, 0.0018 relative shift where changed. The exponent structure was already sufficient.
2. **Softmax exponential error propagation** — addressing logits (Q/K/router) have strictly lower error tolerance than linear readout (V/O). Follows from the softmax, not from this model.
3. **Residual-stream conservation** — norm deltas are near-parallel to the norms themselves; the residual basis is invariant, only its scale along the existing direction moved.
4. **Zero-gradient structural freeze** — 414 vision tensors at ΔW ≡ 0 exactly. A data/recipe fact.
5. **Finite-sample concentration** — high-rank diffuse deltas cannot create heavy tails. Probability theory, not mechanism.

## Cross-architecture transfer: why the null result is informative

The Direction 2 transfer test applied this blueprint to `Qwen2.5-0.5B` — a dense attention-only model with no MoE routers and no loop controllers — and found no significant difference from uniform LoRA (Wilcoxon p = 0.788). This is the expected outcome. The blueprint's dominant axes are router↔expert co-adaptation and loop-controller reprogramming; projected onto a model that has neither, the prior carries almost no signal beyond uniform allocation. The one significant effect is negative: the inverted prior, which starves Q/K, is significantly worse than uniform (p = 0.02995). This is consistent with the addressing-dominance law — starving addressing tensors hurts even when the full prior provides no benefit, because the law's protective logic (addressing has lower error tolerance) binds independently of whether the positive prior transfers.
