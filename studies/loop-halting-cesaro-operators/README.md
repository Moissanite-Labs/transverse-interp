# Loop halting and three-loop Cesàro averages

A small update can coexist with a wrong prediction. Conversely, a trajectory can keep moving while the mean of three successive states recovers the target exactly. This study separates the stopping rule, the readout boundary and the choice of state to retain for future tokens.

The standalone Lean 4.36.0 library imports only Init and local modules. It represents a signed integer by a pair of naturals $(a,b)$ with value $a-b$. The relations `same` and `equal` compare values by cross addition. This allows redundant representations and keeps the proofs independent of quotient axioms. A shared positive denominator extends the identities to rational inputs.

## Contraction and readout

In `Contraction.lean`, write $d=p+g$ with $p,g>0$ and $ρ=p/d$. The numerator of the residual $e_t=h_t-h^*$ has denominator $d^t$ and is multiplied by $p$ at each loop. Hence

$$e_t=ρ^t e_0, \qquad (1-ρ)e_t=-(h_{t+1}-h_t).$$

The identities hold coordinate by coordinate. At $ρ=99/100$ the residual is 100 times the step. Over $k$ loops the fraction of the initial distance covered is $1-ρ^k ≤ k(1-ρ)$. The displacement from $t$ to $2t$ is exactly $ρ^t$ times the displacement from 0 to $t$.

`Obstructions.lean` uses $h_t=10(1-ρ^t)$ and predicts the positive class above a boundary. For each rate the verifier finds the first positive index with $|h_{t+1}-h_t|/|h_t|<1/20$. Lean checks the threshold and the strict inequalities at the listed indices.

| Rate | Halt | Correct at |
| --- | ---: | ---: |
| 1/2 | 4 | 8 |
| 9/10 | 11 | 22 |
| 19/20 | 14 | 28 |
| 49/50 | 17 | 34 |
| 99/100 | 19 | 38 |

Each boundary is the midpoint of the two readings in its row. These are constructed counterexamples. Doubling need not fix a wrong attractor. For $h_t=1+(9/10)^t/2$ with boundary 2, every prediction is wrong. For every positive integer $n$, both the residual and relative step are below $1/n$ once $t≥9n$.

## Cycles and retained state

`CesaroPeriod3.lean` studies $R(x,y)=(-y,x-y)$ about any centre $c$, with $h_{t+1}=c+R(h_t-c)$. The matrix has determinant 1 and trace −1, preserves $x^2-xy+y^2$, and satisfies $R^3=I$ and $I+R+R^2=0$. Thus

$$h_t+h_{t+1}+h_{t+2}=3c.$$

Every step off centre is nonzero. This rules out exact stationarity. A positive relative tolerance can still fire, for instance when the centre is large compared with the orbit. The verifier also checks scaled rotations at three rational scales. Its scaled error comparisons concern the sampled cases.

`IntermediateKV.lean` splits a current logit from an orthogonal future plane. Combining the final current reading with intermediate key and value coordinates leaves that reading unchanged. If the desired phase is the intermediate one, four further rotations move any off-centre state away from it. Any natural-valued loss with its only zero at that phase strictly favours retaining the intermediate state.

At loops 4 and 8, all three current examples with rate 1/4 have positive margins. The future reading $10(9/10)^t$ crosses below 5 between those loops. The separate rotating example starts at $(2,0)$ and uses loop 4 as its target. The benefit depends on the future target.

## Reproduction

Run from this directory. The default build includes `Audit.lean`, which prints the axiom dependencies of all 42 theorems. Each list is empty.

```sh
lake build
lake env leanchecker --fresh LoopHaltingCesaro
python3 -I -B verify_loop_halting_cesaro.py
python3 -I -O -B verify_loop_halting_cesaro.py
python3 -I -B -W error verify_loop_halting_cesaro.py
sha256sum -c SHA256SUMS
```

Each run checks 2,222 conditions using integers and standard-library fractions and regenerates `LOOP_HALTING_CERT.json`. The sorted JSON records exact fractions as numerator/denominator strings. The digest printed after each run should match the certificate entry in `SHA256SUMS`.
