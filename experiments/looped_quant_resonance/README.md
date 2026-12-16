# When does rounding the same weight twice compound the error?

A stored error can add at every step, cancel at every second step or grow cubically in the first variation. Which happens depends on the state being acted on and how the remaining steps propagate the displacement. In particular, **alternating the sign of the error can turn cancellation into resonance**. For the step $\operatorname{diag}(1,-1)$ and an upper shear $e\sigma_j e_1e_2^\top$, the exact upper defect is $e\sum_{j<T}(-1)^j\sigma_j$. Set every sign to one, then try $\sigma_j=(-1)^j$.

There is also a constructive exception to the objection that rotating one stored matrix changes the underlying model. A four-dimensional Walsh symmetry fixes the full-precision matrix and reverses its rounding residual. All second and higher error words vanish. Alternation gives exact recovery at every even depth with one stored copy. Ordinary signed permutations with a common odd quantiser cannot do this when they commute with the nominal matrix.

* [Finite products, resolvents and first changed logits](THEORY.md) derives the tied and fresh laws, a reverse-bridge stability threshold and the exact decision rule. A fixed block cannot first turn spectrally unstable at step 37. Its winner can change there.
* [Gauges, rank budgets and damping](GAUGES.md) proves the Walsh construction and spells out when a bounded error follows from cancellation or contraction. It calculates the fixed-point shift incurred by a spectral penalty.
* [Nonlinear obstructions](NONLINEAR.md) separates radial and tangent effects and gives an exact count of alternating cycles and basin changes on four grids. It uses continuous states.
* [Paired protocol](PROTOCOL.md), [full measurements](panel.json) and [exact check counts](certificate.json) make the scope of the numerical evidence explicit.

## What the paired experiment found

For each format the table pools 120 cases with equal weight over 20 seeds, three dimensions and two matrix families. Entries are mean $\|y_{64}-x_{64}\|_2/\|x_0\|_2$. Tied and fresh use the same stochastic rounding draw at step one. Only fresh resamples subsequently. Both are compared to the same unrounded loop. The damped column uses a damped reference. The next column changes only that reference back to the original. The last column counts trajectories whose highest coordinate disagreed with the nominal winner at least once under tied rounding without damping.

| format | tied | fresh | tied, damped | damped vs original | any disagreement |
|---|---:|---:|---:|---:|---:|
| FP4 E2M1 | .264678 | .039861 | 4.766e-7 | .713794 | 111/120 |
| FP8 E4M3 | .048094 | .008160 | 8.546e-8 | .713794 | 93/120 |
| INT4 | .264186 | .036515 | 5.028e-7 | .713794 | 108/120 |
| INT3 | 1.205667 | .115598 | 2.609e-6 | .713793 | 110/120 |

Fresh won all 480 linear comparisons at depth 64 in this panel. For FP4, at depths 1, 4, 16 and 64 the tied means were .011815, .044169, .131225 and .264678. The fresh means were .011815, .022221, .036310 and .039861. Neither curve establishes an asymptotic exponent. Mean FP4 peak error over prefixes fell from .26825 to .02340 with damping, yet terminal cosine loss **increased** from .10238 to .14308. Shrinkage made both states small.

The full-precision references alone moved by .33626 on normal blocks and 1.09133 on Jordan blocks with damping. The resulting .71379 mean explains the large fourth column. The unrounded linear reference has a near-neutral decay rate and the damped linear recurrence has no drive. A comparison using only a damped reference would miss the price of the intervention.

### Family and basis controls

The first two columns use stochastic reuse. The next two compare deterministic nearest-even on the Jordan family with alternating identity and Walsh bases **before** rounding. The last column counts strict wins from alternation on those 60 cases. Nearest and Walsh tie in all normal cases because conjugating these rotation generators just reverses the skew part and rounding is odd.

| format | normal | Jordan | Jordan nearest | Jordan alternating | wins |
|---|---:|---:|---:|---:|---:|
| FP4 | .20488 | .32448 | .33114 | .30209 | 30 |
| FP8 | .04833 | .04786 | .04243 | .05882 | 12 |
| INT4 | .15750 | .37087 | .32795 | .31738 | 34 |
| INT3 | .59224 | 1.81910 | 2.29960 | 2.40210 | 24 |

Nonnormality permits transients. FP8 illustrates why it does not impose a strict ordering of terminal errors. Walsh alternation can increase the mean and can also lower the mean while winning only half the pairs.

### Holding the gate and anchor fixed

These are tied errors from the gated update in [the nonlinear analysis](NONLINEAR.md), with the normaliser replaced by raw input in the control. The raw branch still has the same anchor and scalar factor. The last column gives the matched damped reference comparison for RMS with SiLU.

| format | raw ReLU | RMS ReLU | LN ReLU | raw SiLU | RMS SiLU | LN SiLU | damped RMS SiLU |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP4 | .020820 | .030119 | .028933 | .013062 | .023645 | .023392 | .013511 |
| FP8 | .004304 | .006168 | .006567 | .002824 | .005117 | .005143 | .002924 |
| INT4 | .018871 | .028286 | .024971 | .011421 | .020556 | .019790 | .011746 |
| INT3 | .058255 | .088014 | .074951 | .034104 | .061066 | .058848 | .034895 |

For RMS with SiLU the fresh means were .009675, .002254, .008333 and .027226 in row order. Across the six undamped nonlinear loops, tied won 10, 16, 22 and 15 of 720 comparisons respectively. Both normalisers increased mean tied error over the raw gated control in every pooled format and activation comparison. The gate, anchor and activation all change between the linear and nonlinear families, so their difference cannot isolate the effect of normalisation.

## Reproduction and limits

Run `bash check.sh` from this directory on Linux with CPython 3.14 and the standard library. It checks the manifest, replays the four isolated modes, tests deliberately corrupted inputs and reruns 18 source edits plus all seven Boolean connective mutations in the two scientific scripts. The verifier checks 2,344 finite identities and counterexamples using integers and fractions, including scalar path enumeration independent of the matrix multiply. It binds the panel digest. The shell runner separately regenerates and byte-compares the full panel. Binary64 results are rounded to eight significant digits after aggregation. Cross-platform mathematical library differences can affect a byte comparison.

`simulate.py` uses independent two-coordinate blocks packed in row order. For each block the diagonal is $-k/1024$ with $k$ uniform from 64 to 128 inclusive, and the upper entry is a fair sign times $j/1024$ with $j$ uniform from 320 to 512. The lower entry is minus the upper for normal blocks and zero for Jordan blocks. They share anchor and sampled coefficients, not the entire spectrum. The exact calculation also tests a scalar diagonal against its Jordan extension at the same spectrum. Stochastic draws are independent per entry, so equal entries need not remain equal. The untied control keeps the ideal weight fixed to isolate temporal reuse. It does not model a trained stack of distinct layers.

Initial and anchor coordinates are uniform integer ticks from $-256$ to $256$ divided by 256. The linear model uses $h'=(1-\eta)h+Wh/4$. The gated model takes $a=h_0$, $g=1/4$, $c=\mathrm{rms}(a)$ and normalisation floor $2^{-20}$ inside the square root. Shrinkage is zero or $3/16$. For the linear stochastic arms the diagonal of the damped step stays nonnegative and at most $13/16$. The upper or lower off-diagonal magnitude is at most $(9/16)/4$, giving an infinity-norm contraction bound of $61/64$. The gated bound requires separate Lipschitz control. No weights, states or attention caches were loaded from a trained model.

The [finite floating grids](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/) use FP4 E2M1 scaled by $1/8$ and FP8 E4M3 with finite maximum 448 scaled by $1/512$, including subnormals. Signed integer grids are symmetric with steps $5/64$ and $3/16$ and maximum magnitudes seven and three ticks. Scales are fixed design choices. These are weight-only experiments with no state rounding or block-scale estimation. Fresh draws require access to the unrounded weight or equivalent information. The Walsh arm requires two representations. It is separate from the exact single-copy construction.

In `panel.json` the keys give format, family, loop, shrinkage and rounding arm. Each mean covers 60 cases. `metrics` names the vector entries. `first_or_65` codes no disagreement as 65, so its mean is a censored statistic. `paired_counts` lists nearest wins, tied wins, Walsh wins and fresh wins, comparing nearest against Walsh and tied against fresh. Missing wins are ties. `linear_curves` contains the mean at every prefix, `reference_bias` the unrounded displacement from shrinkage. Dimensions share seed labels and formats share samples. The counts are descriptive paired observations.

## Related mechanisms

[Feedback exposure](https://arxiv.org/abs/2609.30820) and [LoopQuant](https://arxiv.org/abs/2610.16368) already consider repeated low-precision computation in looped transformers. [Stochastic rounding analysis](https://doi.org/10.1137/20M1334796) explains why centring matters, [matrix function conditioning](https://doi.org/10.1137/0610014) motivates the first variation, and [randomised compiling](https://doi.org/10.1103/PhysRevA.94.052325) considers intercycle coherence under a different admissible transformation group. [QuaRot](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html) illustrates rotations across compatible network interfaces. The contribution tested here is the separation between three implementations of a basis change, the single-copy Walsh witness, and the matched cost of suppressing the propagated defect. There is no priority claim for the underlying identities.

Within this repository the closest comparisons are [anchored recurrence](https://github.com/Moissanite-Labs/transverse-interp/pull/17), [spectral damping](https://github.com/Moissanite-Labs/transverse-interp/pull/26) and [subspace protection](https://github.com/Moissanite-Labs/transverse-interp/pull/27). The sharp readout box is used after propagation, as in the [rounding and margin study](https://github.com/Foundation-0/f0/pull/96).
