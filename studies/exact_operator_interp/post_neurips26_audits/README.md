# When does a local guarantee survive the next operation?

A loop can preserve the mean while its energy grows by a factor of $5/2$ per step. An eigenbasis can remove every negative pivot and still lose strict positivity more often than Haar. A greedy allocator can spend one cheap bundle and lose almost the full distortion factor associated with the gap it thereby blocks.

[Derivations and sharp examples](PROOFS.md) · [Paired test plan](PLAN.md) · [Certificate](certificate.json)

These are hand proofs and finite CPU experiments. The data are synthetic. No trained model, kernel performance, formal proof or independent review is claimed.

## Which operators carry over?

| Source at the inspected revision | What carries over and where the comparison stops |
|---|---|
| [loop-dropout adapter](https://github.com/NUS-HPC-AI-Lab/loop-dropout/blob/985dd06edb51927e50f25350cc3ff35d94165990/loop_dropout/adapter.py#L36-L78) | The shared update is gated per example and loop and divided by survival probability. The base projection still runs. We use an identity base and one tied linear update. |
| [flash-hadamard reference path](https://github.com/latrixlabs/flash-hadamard/blob/e6fbe73c9dfb97e093c7ef85457e27655dd24a12/cpp/flash_hadamard/kernels/common/portable_fallback.cu#L272-L439) | A Walsh transform feeds group peak estimation and rounding. We isolate a normalised block with exact peak scale. Exponent-coded scales and kernel arithmetic introduce additional errors. |
| [OSCAR rotation and INT2 simulation](https://github.com/FutureMLS-Lab/OSCAR/blob/11c11ab3c6a462d048fe89909c56454031407caf/rotation/compute_kv_rotation.py#L75-L147) | Covariance eigenvectors give the coordinate map. Here the matrix itself is rounded with a zero-preserving symmetric code. The source also simulates asymmetric feature quantisation. A Gram formed exactly after rounding its factors is always PSD. |
| [spectralquant allocator](https://github.com/Dynamis-Labs/spectralquant/blob/19ebecbc4d3170bdc1f8dd3fd764d28702708f3d/src/spectralquant/waterfill.py#L55-L134) | With unit costs and contiguous bits, one extra bit saves $3c_i4^{-b_i}/4$, giving the same priority for positive sensitivities above the source floor. The obstruction appears when the cost or the bit increment changes. |

Background includes [moment stability of switched systems](https://arxiv.org/pdf/1409.6032), [randomised Walsh concentration](https://arxiv.org/pdf/1011.1595), [Householder sampling of Haar measure, §8](https://arxiv.org/pdf/math-ph/0609050) and [reverse water filling, slides 14–15](https://isy.gitlab-pages.liu.se/icg/courses/TSBK08/lect9.pdf). The comparisons below concern which conclusions remain valid after changing the operator.

## What failed on the paired inputs?

### Survival

The table gives terminal mean squared error per coordinate against the clean deterministic loop, averaged equally over the 60 seed-width pairs at drop probability 1/2. Figures are truncated to four significant digits. The last three arms share one stochastic write across all applications.

| Storage | Deterministic tied | Deterministic fresh | Inverted | Unscaled | Clamped |
|---|---:|---:|---:|---:|---:|
| FP4 E2M1 | 7.328e−11 | 3.784e−12 | 5.641e5 | 2.145e−4 | 4.704e−3 |
| INT4 | 4.450e−11 | 1.654e−12 | 2.695e5 | 1.540e−4 | 2.341e−3 |
| INT3 | 1.029e−10 | 6.003e−12 | 5.641e5 | 2.768e−4 | 4.728e−3 |

Every inverted case fell outside the tied/fresh bracket at all three drop rates. At 1/4, 179 of 180 cases had worst supported second factor exactly one, the other was below. At both 1/2 and 3/4 all 180 exceeded one. The clamp kept every supported write strictly stable. Unscaled skips gave smaller average full error in every matched format and drop-rate group. Restoring part of the mean step costs variance.

We start from ones with negative diagonal steps. Neighbour probabilities give each exact magnitude in expectation. FP4 has scale 1/2, INT4 step 1/4 and INT3 step 1/2. All supported magnitudes lie in $[1/2,3/2]$, so the certified margin is 1/2 and the cap is 7/6. For a fixed pair of magnitudes $a,b$ sharing masks, the cross moment multiplies by $1-qs(a+b)+qs^2ab$. Take the sixteenth power before averaging tied writes, or after averaging fresh writes. The paired error subtracts the unrounded loop with the same masks. At drop 1/2 its clamped values average 0.002726, 0.0008876 and 0.002746 respectively. The distinction keeps a deliberate change of mean separate from storage noise.

### Rotation

Each triple counts **negative direction / singular PSD / strictly PD** out of 60. Margin loss includes ties, with the positive pre-storage winner chosen first. A larger box compares to the same input under identity. Both formats use the same matrices and transformed rows.

| Transform | INT2 | FP4 E2M1 | Lost margins INT2 / FP4 | Larger boxes |
|---|---:|---:|---:|---:|
| Identity | 27 / 26 / 7 | 20 / 0 / 40 | 10 / 2 | 0 |
| Walsh | 0 / 17 / 43 | 22 / 0 / 38 | 57 / 4 | 55 |
| Fixed signed Walsh | 0 / 15 / 45 | 25 / 0 / 35 | 25 / 8 | 46 |
| Seeded signed Walsh | 0 / 17 / 43 | 27 / 0 / 33 | 26 / 7 | 50 |
| Eigenbasis | 0 / 59 / 1 | 0 / 27 / 33 | 29 / 10 | 49 |
| Mismatch, tangent 5/12 | 0 / 59 / 1 | 0 / 21 / 39 | 17 / 8 | 49 |
| Mismatch, tangent 2/3 | 17 / 39 / 4 | 33 / 0 / 27 | 13 / 8 | 40 |
| Haar reference | 0 / 20 / 40 | 21 / 0 / 39 | 23 / 8 | 49 |

The eigenbasis loses the strict PD comparison in both formats. For negative directions it ties Haar on INT2 and improves on FP4. A lower winner peak and a larger box occur together in seven of the larger mismatch cases. Random signs reduce the flat channel peak relative to unsigned Walsh in all 60 trials, yet enlarge the box relative to identity in 50 of the positive-channel trials. The signed permutation control reproduces identity exactly.

Each pair of eigenvalues is uniform on the integer ranges 45–60 and 1–36. The planted basis uses 3–4–5 rotations followed by a signed permutation. A separate block rotation after the inverse specifies the mismatch. Each matrix uses its own peak divided by the largest positive code. The rival rows share a multiset sampled from 1–16, the second shuffled, with a unit first-coordinate increment on the first row if the initial scores tie. Input coordinates are uniform on 1–8. Each row has its own peak scale, and inputs stay exact. The fixed Walsh signs alternate by the parity of adjacent set-bit pairs.

The Haar null uses successive Gaussian Householder draws, with a fixed-point polar sampler and exact integer reflections. The log uses range reduction with 28 odd terms of the inverse hyperbolic tangent series at argument at most 1/3. The normals use 28 fractional bits and the reflection normal uses an integer square root. This is a finite approximation to Haar measure. The resulting frames are **exactly orthogonal** after normalisation. The verifier checks every Gram. The common square root cancels in conjugation and in the score comparison. Positive pivot elimination uses integer Schur complements with common factors removed, and a zero pivot with nonzero coupling certifies a negative direction.

### Weighted bits

Each exponent has 240 ranked trials. Ratios compare feasible loss to the optimal loss on the same trial, truncated to six decimal places.

| Exponent | Nearest over budget | Greedy strictly worse | Worst feasible nearest | Worst floor | Worst greedy |
|---|---:|---:|---:|---:|---:|
| 1/2 | 65 | 124 | 2.033074 | 5.687840 | 1.233964 |
| 1 | 39 | 93 | 2.129110 | 5.583357 | 1.213953 |
| 2 | 13 | 81 | 2.117779 | 17.773979 | 1.316229 |
| 4 | 81 | 92 | 1.495376 | 33.885941 | 7.064068 |

Nearest exceeded the budget 198 times, by 2,434 units in total. Floor, fill and DP had zero overflow and left 76,927, 2,520 and 1,376 units respectively. Greedy lost 390 times. The largest ratio was exactly $511191764801/72365067329$ on seed 110015, width 8, exponent 4, menu 2/3/4/8 and the smaller budget. Greedy chose `48444332` while DP chose `88323222`. The rank-shuffle control gave 213 overflows and 423 greedy losses in 960 trials. The prefix failure persists without alignment between the weights and the spectral order.

## Replay

Use Python 3.12 or later with the standard library. From this directory run

```sh
sha256sum -c SHA256SUMS
python3 -I -B verify.py > replay.json
cmp certificate.json replay.json
python3 -I -B attack.py
python3 -I -B report.py
```

The default verifier recomputes the canonical certificate and requires byte equality before writing it to stdout. `--emit` generates a candidate without checking the file. `--test` runs small independent oracles only. The attack suite checks malformed evidence and specified formula mutations, forces each named condition false in isolation, and checks a digest of the guard inventory against deletion and inversion. The latter is a structural tamper test. The formula attacks must trigger their designated mathematical observation.

Certificate keys are `seed/width`. The streams use `10000*seed + 100*width + tag` with tags 1 through 4 for loop, rotation, Haar and allocation. The report reads these rows after verification.

* `loop` stores full error, paired error, variance, worst second factor and an outside-bracket flag. The first four are exact rational strings. Suffixes 1, 2, 3 are drop probabilities in quarters.
* `rotation` stores state (−1, 0, 1), lost winner, box in millionths, larger box, lower winner peak, flat box divided by twice the half-gap coefficient in millionths, reduced flat peak relative to Walsh, reduced peak after centring and a lower-peak/larger-box reversal flag.
* `budget` keys give order, exponent, menu size and budget index. Rows give slack for nearest, floor, greedy and DP, then loss ratios in millionths for nearest, floor, greedy and uniform. Infeasible nearest gets null. The last fields are four bit strings in slack order and an exact strict-greedy-loss flag. Uniform takes the largest shared affordable width.
