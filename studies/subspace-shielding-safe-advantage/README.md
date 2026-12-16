# Subspace shielding and safe advantage

If the intention is to leave a representation unchanged, why discard every write that produces a component along that representation? A write can use a protected direction as an output while remaining invisible to every protected input. That difference accounted for 0.20643 more target fidelity after ten writes in this experiment.

There is a second question when the writes come from policy gradients. Assigning zero weight to a wrong answer still lets another answer's gradient raise its probability. The [three results and their proofs](PROOFS.md) give the exact input restriction, a threshold rule for the coefficient, and a test on the projected gradients for the probability guarantee. A small rational solver implements the extra projection when the test fails.

## Ten sequential writes

Means over 20 paired seeds. Lower drift, leakage and later change are better. Higher fidelity is better.

| Edit | Protected drift | Leakage | Isolated fidelity | Final fidelity | Later change |
|---|---:|---:|---:|---:|---:|
| Raw | 0.153668 | 0.114624 | 1.000000 | 0.867618 | 0.073714 |
| Two-sided | 0 | 0 | 0.703125 | 0.623281 | 0.043126 |
| Triangular | 0.039044 | 0 | 0.953125 | 0.840324 | 0.061673 |
| Right-only | 0 | 0 | 0.937500 | 0.829713 | 0.057408 |
| Random subspace | 0.113748 | 0.084958 | 0.929572 | 0.819835 | 0.057733 |

Both pointwise shields had zero drift at every prefix. The right-only edit kept more of the target than two-sided masking on all 20 seeds, while two-sided masking better insulated earlier writes from subsequent ones on average. Raw writes achieved the best target fidelity and the largest protected drift. Triangular writes illustrate why a leakage-only benchmark would miss a change in the protected function.

Each key $k_i$ and target change $v_i$ is an independent 64-vector of random signs. Add the masked version of $v_i k_i^\top/64$ to an identity layer. This tests additive composition without refitting. The protected space spans the first 16 axes. The random control uses right masking with 16 uniformly sampled distinct Walsh rows after a common random sign flip per coordinate. All methods share the same proposals, with no rescaling after projection. The triangular arm can have rank two. Other writes have rank at most one. The separate small rational tests check ordered products at every depth through ten.

Write $D_t$ for the sum of the first $t$ edits. Drift is $\|D_{10}P\|_F^2/16$ and leakage is $\|(I-P)D_{10}P\|_F^2/16$. The certificate also reports the maximum prefix drift. Fidelity is one minus the mean of $\|Dk_i-v_i\|^2/64$, using the individual edit for isolated fidelity and the final sum for joint fidelity. Later change averages $\|(D_{10}-D_i)k_i\|^2/64$ over the first nine keys. A smaller write may score well on this last metric simply because it changes less.

## A formatting reward trap

The three actions earn zero, three quarters for formatting alone, and one for success. The initial probabilities are $(12,3,1)/16$. Here are mean outcomes after 160 groups of eight per seed.

| Group weight | Final wrong mass | Of which format | Mean correct mass over steps | First step to 80% | Weight variance | Format increases per run |
|---|---:|---:|---:|---:|---:|---:|
| Centred | 0.024234 | 0.021116 | 0.651396 | 71.70 | 0.025052 | 21.10 |
| Threshold one | 0.015904 | 0.012838 | 0.844692 | 32.90 | 0.024324 | 14.10 |
| Constant cap | 0.033736 | 0.024929 | 0.583938 | 84.05 | 0.014656 | 31.80 |

All 60 runs crossed 80%. The guard reduced final wrong mass relative to both controls on each paired seed. Formatting probability still increased on **282 of 3,200** guarded steps. The stricter probability projection is tested separately on exact witnesses. Where partial credit opens a route to rare successes, the guard can slow exploration. The [two-sample calculation](PROOFS.md) gives a case retaining just $337/3010$ of the centred mean update.

The policy is a three-logit categorical model. Its update is the centred, unstandardised group-relative score estimator with unit step, compared with the threshold guard and symmetric clipping at $1/4$. There are no reuse epochs, likelihood-ratio clipping, auxiliary losses or teacher. This isolates one component of group-relative policy optimisation. Given the sampled actions $a_i$, add $\sum_i z_i(e_{a_i}-p)/8$ to the logits, including the baseline term even when the coefficients no longer sum to zero.

Each arm reads the same sequence of 48-bit uniforms for a seed. The softmax uses 44-digit decimal arithmetic and rounds its first two cumulative boundaries down to a grid of $2^{48}$ bins. The updated bin masses determine both scores and sampling at the next step. The table averages per-seed population variances of all 1,280 realised coefficients. The certificate stores those statistics and the edit metrics as exact fractions. The probabilities describe this discretised simulation.

At the starting policy, enumerating the 45 multinomial count triples gives the exact trace of gradient covariance and squared signal-to-noise. These measure gradient noise across independent groups at fixed parameters.

| Weight | Gradient variance | Squared signal-to-noise |
|---|---:|---:|
| Centred | 0.010212 | 2.714244 |
| Threshold one | 0.006021 | 1.172559 |
| Constant cap | 0.002960 | 3.152372 |

Lower initial variance coexists with a smaller signal-to-noise ratio for the guard. The mean gradient changes too. The benchmark concerns a synthetic linear layer and a categorical policy. The calculations do not establish retention in a trained network or correctness of a reward model.

## Exact checks and replay

* All 20,343 multisets of sizes 2 through 16 on the quarter grid in $[0,1]$ give 271,315 entries. At threshold one, 78,533 wrong entries had a positive centred weight and zero had a positive guarded weight. All 150 binary multisets were unchanged. In 16,818 groups clipping changed the mean. The separate signed grid $(-1/2,0,1)^8$ gave zero violations across 6,561 ordered tuples.
* All 1,000 invariant pairs had zero Fisher cross term. Matched rational rotations restored a nonzero term in 992 cases. Six of 147 signed trace tests attained equality. Fifteen adverse cases have to fail the specified check.
* The [fixed plan](PLAN.md) records the held-out seed range. Its local digest predates evaluation and supplies no independent timestamp. Exact finite tests accompany the proofs. They cannot prove universal statements by enumeration alone.

A second implementation in `check_replay.py` reads only the certificate. It forms dense 64 by 64 edit matrices and updates unnormalised action weights multiplicatively with 70-digit precision. It checks all 160 runs and their means without importing the generator.

Run in this directory with standard-library Python 3.12. The script emits a complete deterministic certificate on standard output. A mismatch or surviving mutation fails verification.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -I -B verify.py | cmp - CERT.json
python3 -I -O -B verify.py | cmp - CERT.json
python3 -I -B -W error verify.py | cmp - CERT.json
python3 -I -B check_replay.py
```

[Further tests](FUTURE_BACK_UNLOCKS.md) give ways to separate the effects of a missing input direction, nonlinear mixing and correlated scores.
