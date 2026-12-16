# Spectral consolidation across coupled edits

What does knowing the cheapest continuation of an edit buy us once that continuation has to land on a grid? In the [sleep consolidation paper](../docs/paper/sleep-consolidation-resolvent.pdf) the same resolvent appears in filtering and in a quadratic optimum. Here we let the grid act in two places, on the weights themselves and on the observations used to reconstruct them.

At fixed trace the Schur-based penalty loses to isotropic damping on four of six weight cells and both two-bit replay cells. Its interference is higher on average in both experiments. The conditional $4^{-b}$ rule has lower replay loss than fixed ridge and all three original nulls in every cell, yet exchanging the pressures across widths beats it once. The distinction matters if an observed shift in optimal pressure is to count as evidence for a particular noise model.

| Mean loss over 120 paired cases | Zero ridge | Fixed | Bit rule | Block | Rotated | Permuted | Shuffled diagonal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weight compensation | .002203 | .003565 | .003373 | .003647 | .003712 | .003791 | .003546 |
| Observation replay | .135509 | .045588 | .044130 | .046087 | .047155 | .046707 | .045819 |

See the [proofs and counterexamples](THEOREMS.md), [paired protocol](PROTOCOL.md), [additional controls](ADDITIONAL_CONTROLS.md), [full results and attribution](BENCHMARK.md), [mechanism analysis](WHY_PEEL_ANALYSIS.md) and [follow-up tests](FUTURE_BACK_UNLOCKS.md). This is a synthetic CPU study. It measures quadratic loss and readout decisions on controlled matrices. No model weights, language evaluation or biological data enter the experiment.

## Reproduction

From this directory, with Python 3.12 and NumPy 2.x installed, run

```sh
bash check.sh
```

The script checks SHA-256 hashes, runs three isolated interpreter modes, compares regenerated certificates byte for byte on that host and checks twelve source mutations in each mode. To run only the rational suite, use `python3 -I -B verify_consolidation.py --exact`. It imports only the standard library. The package does not import a production quantiser, earlier mathematical verifier or project utilities.

The reference run used Python 3.12.16 and NumPy 2.5.5. For cross-platform reproduction the verifier recomputes the saved summaries, requires the exact code hashes, integer counts, rankings and failure lists, and compares continuous results to the reference with relative tolerance $2\cdot10^{-7}$ and absolute tolerance $2\cdot10^{-10}$. A different factorisation library can affect borderline codes. A mismatch fails the check. The floating experiment and the rational identities have separate roles. A successful reproduction includes the reported negative results.
