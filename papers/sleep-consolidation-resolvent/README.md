# Sleep-Derived Consolidation Operators for Neural Networks

**Ahraz Arifuddin** · Foundation-0 & Moissanite-Labs

This directory holds the camera-ready LaTeX manuscript, bibliography, claim-by-claim evidence ledger, and deterministic verifier for our study translating sleep-consolidation mechanisms into matrix operators for neural networks. When sleep neuroscience enters machine learning, it usually arrives as metaphor rather than linear algebra. Stripping the biological labels away leaves four bare consolidation operators: protected-subspace homeostatic scaling in the nullspace of calibration curvature ($\ker H$), anti-Hebbian outer-product deflation along off-manifold attractors, nested $1 : r : r^2$ phase-amplitude gating across coupled clocks, and pulsatile clearance of accumulated drift. Alongside them sits a smooth Woodbury–Tikhonov resolvent $W_{\mathrm{WT}}(a,\gamma) = W(I - (1-\gamma)a(H+aI)^{-1})$ that places sleep homeostasis, curvature-whitened quantisation, dreaming Hopfield dynamics, and quantitative-genetic selection inside the same $2 \times 2$ Schur-complement system.

Biological sleep suggests candidate operators and structural constraints without calibrating machine-learning thresholds, and live GPU gains validate an operator computationally without making a claim about neurophysiology. Pairing machine-checked Lean 4 proofs with live GPU experiments mattered because neither would have exposed what the other caught. Hard-cutoff slow-wave projection looked sound on paper, yet on a live $4.17\text{B}$ looped transformer (`Nanbeige4.3-3B`) it rescued $3$-bit round-to-nearest (RTN) quantisation ($-53.23\%$ KL divergence) while breaking BF16 ($\text{KLD} = 1.8492$) and $4$-bit RTN through coordinate-space Gibbs ringing (`global_max_abs` climbing $1.4141 \to 2.2969$ even as Frobenius norm shrank). Replacing the sharp spectral step with smooth Woodbury–Tikhonov filtering removed the ringing ($10/10$ configurations $\le 1.4219$) and confirmed the predicted $4^{-b}$ optimal-damping shift empirically ($5.0\times$). Scaling across five architectures then exposed five harder boundaries: a universal REM overdose cliff ($11.01\times$ to $73.9\times$ collapse), sparse-MoE router amplification from tiny BF16 mantissa fold-back, the necessity of moving fast Walsh–Hadamard transform (`FWHT`) rotations online on activations rather than folding them into BF16 weights, surrogate–oracle dissociation against a formal Lean compiler, and perplexity-only softening traps at $3$-bit.

## Contents

- [`main.tex`](main.tex) & [`references.bib`](references.bib): Camera-ready LaTeX manuscript and BibTeX bibliography (`103` verified cited references).
- [`PAPER_DRAFT.md`](PAPER_DRAFT.md): Markdown source draft of the full manuscript.
- [`EVIDENCE_LEDGER.md`](EVIDENCE_LEDGER.md): Claim-by-claim map from manuscript sections to public PR receipts, SHA-256 digests, and verdicts (`PROVED`, `VERIFIED`, `PARTIAL`, `FALSIFIED`, `DEFERRED`, `BUDGET_STOPPED`).
- [`verify_paper.py`](verify_paper.py): Pure-stdlib deterministic verifier checking abstract length cap, BibTeX metadata completeness, reference and label completeness, balanced LaTeX environments, compilation log integrity (`Overfull \hbox` `< 15pt`), workflow SHA pinning, and zero-leak hygiene across 3-mode isolated Python parity.
- [`SHA256SUMS`](SHA256SUMS): Cryptographic manifest for all six tracked source files in this directory.

## Companion Formal Certificates & Live Artifacts

- **Core Sleep-Consolidation Lean 4.36.0 Corpus (`480` axiom-free theorems, `0` `Classical.choice` / `sorryAx`, `300/300` mutation kills):**
  - [`Foundation-0/bi0#4`](https://github.com/Foundation-0/bi0/pull/4): Foundational Families 1–4 (`106` theorems, `112/112` mutants, ISO C11 kernels up to `821.6M ops/s`).
  - [`Foundation-0/bi0#5`](https://github.com/Foundation-0/bi0/pull/5): Layer-2 variational optimality and seven comparative non-mammalian sleep mechanisms (`140` theorems, `100/100` mutants).
  - [`Foundation-0/continuum#59`](https://github.com/Foundation-0/continuum/pull/59): Three-way resolvent unification, zero-Cholesky $d\in\{3,4\}$ Faddeev–LeVerrier solvers, ridge Foster quadrature, and $SU(2)\cong S^3$ Schmitt–Cayley locking (`234` explicit / `594` total theorems, `88/88` mutants).
- **Companion Flat-Rotation Lean 4.36.0 Study (`264` axiom-free theorems, `168/168` mutants; `744` theorems and `468/468` mutants combined across all four PRs):**
  - [`Foundation-0/math0#102`](https://github.com/Foundation-0/math0/pull/102): Four-domain Schur unification, $4^{-b}$ scaling, and circulant Butson–Hadamard $BH(p,p)$ rotation braiding (`264` Lean theorems, `168/168` mutants).
- **Macroscopic Wilkinson-Tube Spectral-Margin Geometry & Silicon Grounding:**
  - [`Foundation-0/continuum#61`](https://github.com/Foundation-0/continuum/pull/61) & [`Moissanite-Labs/transverse-interp#16`](https://github.com/Moissanite-Labs/transverse-interp/pull/16): Codimension-1 discriminant hypersurface geometry ($T_\varepsilon(\Sigma)$ inflated $15$ orders of magnitude under low-bit quantisation across $\det H = 0$, $\Delta_{\mathrm{router}} = 0$, $\Delta_{\mathrm{logit}} = 0$, and $\Phi_{16} \in [1,4]$).
  - [`Moissanite-Labs/silikernels#32`](https://github.com/Moissanite-Labs/silikernels/pull/32), [`#33`](https://github.com/Moissanite-Labs/silikernels/pull/33), [`#34`](https://github.com/Moissanite-Labs/silikernels/pull/34), [`#35`](https://github.com/Moissanite-Labs/silikernels/pull/35), [`#36`](https://github.com/Moissanite-Labs/silikernels/pull/36), & [`#38`](https://github.com/Moissanite-Labs/silikernels/pull/38): Blackwell `sm_120a` native `NVFP4`, fused `TubeGuard` (`0.8341 us/tok`, `-45.8%` energy), `Joint1b x 4/6` (`9/9` wins, `610.98 GB/s`, `90.64%` SOL, `0/0` spills), dual-projection decode GEMV (`2.8418x` / `2.2303x` hybrid at `0.4642x` energy), batched `HMMA` + GPU-resident `Hone-X 24B` (`0/503,808` mismatches, `25` Lean certs), asymmetric `K8V4-FWHT` softmax-key decode (`1,511.93x` KL drop, `23.58x` flips, `2.04x–2.41x` braided layer, `INT8+FWHT` beating `FP8` `19.9x/52.8x` while `FWHT` degrades `FP8`, `27` Lean certs), two-tier Dekker `det2x2`, and $12{,}000$-case `SASS/FMA` audit.
  - [`Moissanite-Labs/transverse-interp#17`](https://github.com/Moissanite-Labs/transverse-interp/pull/17) & [`#18`](https://github.com/Moissanite-Labs/transverse-interp/pull/18): `35 + 37 = 72` zero-axiom `[]` Lean `4.36.0` theorems covering `FERN` Cayley $SO(d)$ 4-bit stability, `iKey` / Woodbury–Tikhonov alignment, OLMo-2 RMSNorm tangent pre-inversion (`+87.26 pp`), Dekker Menger curvature (`0/2,000`), `Reasoning-Flow` surface-rhythm bounds, `Muon-OGD` anisotropic ablation (`26.73x–2,584x`), `INT4`/`NVFP4` QRA durability (`46.33x` cut + `FA=0.0000`), and Polar Express BF16 NS5 (`0/200` `fp32_accum`).
  - [`Moissanite-Labs/hone#22`](https://github.com/Moissanite-Labs/hone/pull/22): `24 B` zero-float persistent causal budget controller (`HoneX24`, `341.33x` smaller & `24.93x` faster than `W=2048` sorted, `40` Pure-`Init` Lean `4.36.0` theorems).
- **Five-Architecture Live GPU Validation (`Moissanite-Labs/siliquant#164`–`#173`, `#180`–`#186`, `#188`):**
  - `Nanbeige4.3-3B` ($4.17\text{B}$ looped dense): [`siliquant#164`](https://github.com/Moissanite-Labs/siliquant/pull/164), [`siliquant#165`](https://github.com/Moissanite-Labs/siliquant/pull/165), [`siliquant#168`](https://github.com/Moissanite-Labs/siliquant/pull/168).
  - `Inkling-2-Mini` ($26.4\text{B}$ looped MoE, $128\text{E/top-}8$, $24$ physical layers / $48$ logical routed steps): [`siliquant#169`](https://github.com/Moissanite-Labs/siliquant/pull/169).
  - `Qwen4-35B-A3B` ($35\text{B}$ sparse MoE, $256\text{E/top-}8$): [`siliquant#170`](https://github.com/Moissanite-Labs/siliquant/pull/170), [`siliquant#173`](https://github.com/Moissanite-Labs/siliquant/pull/173), [`siliquant#182`](https://github.com/Moissanite-Labs/siliquant/pull/182) (`H2`–`H5` router cliff and `-92.0%` `nvfp4_mcfwht` PPL recovery), [`siliquant#183`](https://github.com/Moissanite-Labs/siliquant/pull/183) (`Joint1b x 4/6` braid & `1.3947x` three-pool serving), [`siliquant#185`](https://github.com/Moissanite-Labs/siliquant/pull/185) (`Joint1b x 4/6` + `TubeGuard` `39/39` layers & `4.69%->40.62%` survival, honest rank-deficient MoE `USWS-MLP` falsification).
  - `Goedel-Prover-V2-8B` & `SiliGoedel-V3.2` / `V3.3` ($8\text{B}$ & $27\text{B}$ Lean 4.36.0 formal provers): [`siliquant#171`](https://github.com/Moissanite-Labs/siliquant/pull/171), [`siliquant#180`](https://github.com/Moissanite-Labs/siliquant/pull/180), [`siliquant#181`](https://github.com/Moissanite-Labs/siliquant/pull/181) (`USWS-MLP` `41/80` vs. `K=2` replay `p=0.0078125`, honest `V3.2` flagship hold), [`siliquant#182`](https://github.com/Moissanite-Labs/siliquant/pull/182) (L0 Hessian cliff and `TubeGuard` `AUROC 0.9214`, `19.9x` survival), [`siliquant#184`](https://github.com/Moissanite-Labs/siliquant/pull/184) (live E2E `TubeGuard-10%` `3 -> 17/80` `60.87%` recovery & direct `H6` margin widening `p=0.01736`), [`siliquant#186`](https://github.com/Moissanite-Labs/siliquant/pull/186) (All-400 honest `NO-PUBLISH` `65.52%/79.31%`), [`siliquant#188`](https://github.com/Moissanite-Labs/siliquant/pull/188) (`Arm D` `MLP-Only + Hone-X 5%` `27/80` = `93.1%` BF16 retention at `1.848x`).
  - `Gemma-4-26B-A4B-it` ($25.81\text{B}$ sparse MoE, $128\text{E/top-}8$): [`siliquant#172`](https://github.com/Moissanite-Labs/siliquant/pull/172).
- **Public Hugging Face Releases:** [`ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit`](https://huggingface.co/ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit) (`6b07447a844f`, [`siliquant#173`](https://github.com/Moissanite-Labs/siliquant/pull/173)), [`ahrazzle/SiliQwen4-35B-A3B-Joint1b46-NVFP4`](https://huggingface.co/ahrazzle/SiliQwen4-35B-A3B-Joint1b46-NVFP4) (`950afd8b`, `2.8764x` routed experts, `40/40` BF16 routers, WT2 `9.3132`), [`ahrazzle/SiliGoedel-V3.2`](https://huggingface.co/ahrazzle/SiliGoedel-V3.2) (`06726556b10b`, [`siliquant#180`](https://github.com/Moissanite-Labs/siliquant/pull/180)), and [`ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4`](https://huggingface.co/ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4) (`edbd2867`, [`siliquant#188`](https://github.com/Moissanite-Labs/siliquant/pull/188): `27/80` = `93.1%` BF16 retention, `1.8481x` compression).

## Verification & PDF Compilation

Run the deterministic hygiene, abstract-length, bibliography-completeness, reference, and SHA-256 checks locally (pure Python stdlib, 3-mode isolated parity):

```bash
cd papers/sleep-consolidation-resolvent
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_paper.py --check-sha
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_paper.py --check-sha
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_paper.py --check-sha
```

Compile the camera-ready PDF locally with TeX Live (`pdflatex` + `bibtex`) or `tectonic`, enforcing zero `Overfull \hbox` warnings $\ge 15\text{pt}$:

```bash
cd papers/sleep-consolidation-resolvent
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
python3 -I -B verify_paper.py --check-sha --check-log main.log --check-blg main.blg --max-overfull-pt 15.0
```

Or with Tectonic:

```bash
tectonic -X compile main.tex --keep-logs
```

Every PR touching this directory triggers `.github/workflows/build-sleep-paper-pdf.yml`, which enforces the checks above (including `< 15pt` `Overfull \hbox` ceiling) and uploads `sleep-consolidation-resolvent.pdf` as a GitHub Actions workflow artifact.
