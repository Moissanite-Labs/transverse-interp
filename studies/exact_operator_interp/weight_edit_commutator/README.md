# Can I round an edit after protecting an input?

In exact arithmetic I can change the coordinates used to fit the edit and obtain precisely the same predictions on every held-out example. What happens if I save the coefficients? Making one input nearly duplicate another left the unrounded Schur fit unchanged on all 24 seeds, yet its mean score after fused INT4 storage rose from 20.174431 to 68.006216. The two large coefficients compensating for one another now set the scale for the entire edit.

Even the direction of the storage comparison depends on the edit. Give $(1,0)$ and $(0,1/32)$ separate scales and both survive. Fuse them and the small entry disappears. Give $(1,1/32)$ and $(1/32,1)$ separate scales and both small entries disappear. Fuse them and every entry survives. This works for all four grids in the [analysis](ANALYSIS.md).

**N0** covers the definitions and familiar matrix identities. **N1** covers the conditional bounds, counterexamples and paired synthetic observations. The proofs are by hand. There is no novelty, independent review or deployment claim. The experiment uses no trained weights (`WEIGHTS=0`).

## Replay

From this directory with Bash, standard shell utilities and Python 3.11 or later, run

```sh
bash replay.sh
```

[The plan](PLAN.md) fixes the paired comparisons. [The closed forms](oracle.py) and [the direct verifier](verify.py) independently reconstruct the [rational witnesses](certificate.json). The verifier multiplies out the edits, enumerates masks and loop words, and tracks rounding cells including open endpoints. Neither program imports the other.

[The experiment](ablation.py) checks the [3,240 individual results](ablation.csv) and [summary](summary.json) byte for byte. Each row retains test error, anchor drift and their weighted sum. Lower is better. Each comparison counts wins, ties and losses in that order. The same 24 seeds are reused across cases. Each seed has 12 calibration and 64 held-out inputs. The separate route uses three scales and keeps three contributions. The fused route uses one of each.

[The replay](replay.sh) checks the [file hashes](SHA256SUMS), runs every program isolated, optimised and with warnings promoted to errors, and requires ten deliberately damaged copies to fail under optimisation. The default commands leave the recorded results untouched. To inspect a new calculation, `python3 -I -B oracle.py --emit` prints the witness file and `python3 -I -B ablation.py --write` regenerates the two experiment outputs in place.
