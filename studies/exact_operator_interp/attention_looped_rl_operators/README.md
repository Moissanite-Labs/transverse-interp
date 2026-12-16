# Which distinctions survive rounding, routing and eviction?

A scalar bin can disappear because two other scores cover its entire interval. Three ternary keys can have the same Gram matrix as three others and still need a different router. A cache can evict an entry while remembering exactly which state it came from.

The [proofs](PROOFS.md) identify the information needed for each decision. The [certificate](BOUNDS_CERT.json) records the exact tests, twenty paired CPU trials and a subsequent full-cube check. All data are synthetic. There was no training, inference on checkpoints or timing comparison.

## How much can a score move?

For independent, equally bounded errors in each slope and intercept, the first loss of strict activity costs half the maximum-coordinate distance to the downward closure of the other scores' convex hull. This gives a survival certificate and a perturbation attaining equality. Mixed volume failed as a region count on 28 of 36 nondegenerate two-layer examples. The breakpoint is dual to an edge.

We sampled twelve different reproduction levels from the dyadic grid $[-96,96]/64$ per seed and rounded the slope and intercept of each squared-error score independently. In a second representation we rounded the eleven ReLU jumps and their knots. FP8 uses finite E4M3FN values, saturation and nearest-even ties. INT4 uses integers from $-8$ to $7$ times $1/4$, also nearest even. This tests two parameterisations of a common starting function. Recomputing the whole score from a rounded level would preserve every distinct level.

| Format | Score breaks lost / 220 | Hinge breaks lost / 220 | Labels losing strict activity / 240 | Radius hits | Magnitude hits |
|---|---:|---:|---:|---:|---:|
| FP8 | 62 | 6 | 70 | 43 | 13 |
| INT4 | 142 | 103 | 168 | 141 | 120 |

For each seed we gave both predictors the observed number of lost labels and counted how many they located by lowest radius or lowest original sum of absolute coefficients. The radius won strictly on 15 and 13 seeds respectively. Exact duplicates lose both labels but can retain one region. Neither predictor is told which labels disappear.

We then kept one rounded term per strict vertex or one nonzero jump per distinct rounded knot. The matched controls kept the same number of largest rounded terms by absolute coefficient sum or absolute jump. Ties use input order. The table measures mean squared **additional** error relative to the unpruned rounded function over 129 equally spaced inputs from $-2$ to $2$. Both hinge arms retain the same affine part.

| Format | Hull | Magnitude | Merged hinges | Largest jumps |
|---|---:|---:|---:|---:|
| FP8 | 0 | 31264793/5410652160 | 0 | 603881/5410652160 |
| INT4 | 0 | 850749/14090240 | 0 | 143/528384 |

The score control incurred error on 19 and 20 seeds. The jump control incurred error on only 6 and 1. An exact merge preserves the rounded function and cannot recover lost bins.

## Three distinct scores on one coordinate

A coordinate chosen for the triple can separate all 1,140 triples of the twenty-word book. Its best fixed coordinate separates just 294. On each seed we compared against a uniform sample without replacement, random columns of counts $(7,7,6)$, independently shuffled columns of the witness, and greedy farthest-first Hamming selection from the whole cube with a shuffled tie order. Column shuffles retry duplicate rows. The modal variant exchanges each most common symbol with zero, breaking ties in increasing symbol order.

| Book | Adaptive hits / 22,800 | Fixed hits / 22,800 | Mean minimum Hamming distance | Uniform SSE | Sparse SSE |
|---|---:|---:|---:|---:|---:|
| Trifferent | 22,800 | 5,880 | 3 | 9,467 | 7,096 |
| Modal zero | 22,800 | 5,880 | 3 | 9,300 | 7,322 |
| Random | 19,732 | 5,762 | 9/5 | 9,918 | 7,690 |
| Balanced | 20,723 | 5,880 | 21/10 | 9,459 | 7,448 |
| Shuffled witness | 20,580 | 5,880 | 33/20 | 9,830 | 7,832 |
| Greedy Hamming | 21,204 | 5,880 | 4 | 9,364 | 7,284 |

Each error column sums squared Euclidean distances to the nearest word for 2,560 shared queries, 128 per seed. Coordinates are independent, uniform or zero with probability $3/4$ and otherwise equally signed. The same fixed trifferent triples recur across seeds. The twenty repeats supply no extra evidence for their combinatorial property.

The original book beat Hamming on 10 seeds for uniform queries and 13 for sparse queries. To separate sampling noise from the effect of the codebook we subsequently integrated both distributions over all 6,561 inputs. Initialise distance zero on the book and 33 elsewhere, above the largest possible squared distance. Along each axis replace each entry by the minimum of the three incoming costs plus the squared symbol difference. By induction each processed axis can vary independently, giving exact nearest-word cost at the end. Weight each input by one or by $6^{\text{number of zeros}}$. Divide the sums below by $20\cdot3^8$ or $20\cdot8^8$ respectively for the mean error per vector.

| Book | Uniform numerator | Sparse numerator |
|---|---:|---:|
| Trifferent | 487900 | 935853500 |
| Modal zero | 472480 | 962128680 |
| Random | 510200 | 1006434850 |
| Balanced | 485859 | 966181964 |
| Shuffled witness | 496519 | 1017390379 |
| Greedy Hamming | 474436 | 948232701 |

The original assignment now beats Hamming on only one uniform seed and eleven sparse seeds. The direction of both pooled comparisons persists. Putting more zeros in the book worsens its sparse distortion here. The relabelling preserves every routing witness.

## Variance and forgetting

The $7/20$ in the [compound estimate](PROOFS.md) multiplies variance of a list of row and column sums in a **difference of singular norms**. A near-permutation argument raises the coefficient to $2247/6400$. The optimal coefficient remains open. A diagonal sign change preserves every block norm. For variance of the signed coordinates the optimal residual is the variance of the magnitudes, which can be zero.

We measured variance across the eight **squared** coordinates after each of the 256 sign choices. A spike replaces one uniform ternary entry with an integer from 5 through 12. Flat inputs have magnitude one everywhere. The normalised fast Walsh–Hadamard transform (FWHT) lowers the mean from $62593/80$ to $1731/80$ for spikes, winning on every seed. It raises the flat mean from zero to $7/4$, losing on every seed. Neither comparison establishes a noise floor.

For each matched state count drawn from 4 through 10, breadth-first search found a shortest common reset word for each controller. The totals over twenty seeds were 119 letters for capped age, 218 for star swaps, 295 for random trees, 564 for paths and 811 for the Černý family. Each new tree vertex chooses a uniform earlier parent and the source merges into a random other vertex. The path and star use the adjacent merge from the root. A linear horizon requires additional assumptions on the actions. These examples give no horizon for a continuous attention cache.

## Replay

Run from this directory with Python 3.11 or later and the standard library. Each invocation regenerates the same certificate. The manifest checks its bytes against the committed copy.

```sh
sha256sum -c SHA256SUMS
python3 -I -B verify_bounds.py
sha256sum -c SHA256SUMS
python3 -I -O -B verify_bounds.py
sha256sum -c SHA256SUMS
python3 -I -B -W error verify_bounds.py
sha256sum -c SHA256SUMS
python3 -I -B test_mutants.py
```

The [protocol](PLAN.md) fixes seeds 81001 through 81020. The population calculation is a follow-up. Independent checks compare primal inequalities with a hull, segment distances with dual margins, triple predicates with squared determinants, the reflected norm estimate with rational positive semidefiniteness, Walsh moments with enumeration and graph formulas with subset search. The finite capacity upper bounds beyond four are cited in the proofs. Sixteen false inputs must be rejected. [Thirteen source changes](test_mutants.py) must fail at specified checks even under optimisation.
