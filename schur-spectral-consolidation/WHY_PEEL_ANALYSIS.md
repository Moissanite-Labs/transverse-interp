# Why does a cheaper continuous edit lose after rounding?

### L0 · Observation

At 32 dimensions and two bits, fixed ridge scores 0.059131 on replay and the block rule scores 0.063819. At four bits the ordering reverses. The layer, penalty and rank-two edits stay fixed. The observation changes.

### L1 · Which term moved?

Use the undamped metric to evaluate both solutions. At two bits the difference of within-task terms is +0.459304358 and the signed cross term changes by −0.454616700. Their sum leaves +0.004687658. Reporting interference alone would hide that cancellation. At four bits the corresponding sum is −0.000712499.

### L2 · Why does the cancellation occur?

For a retained error $y$, every unrestricted best continuation obeys $Ax=-Cy$. This removes the cross term in the shifted coordinates $r=x+A^{-1}Cy$. At two bits the mean quotient changes by +0.000014480, leaving +0.004673179 in the fibre. At four bits the quotient still increases but the fibre changes by −0.000733131. The sign change is in the fibre.

### L3 · Why does the projected solution leave a residual?

The rounded first task fixes a different $y$ and the second task can only reach a finite set. Even without a grid on the solution, the replay decoder balances output distortion against the penalty, so its normal equations need not enforce the undamped lift. Penalising a pivot also changes the quotient through the inverse pivot. The only case in which that additional correction vanishes at positive scalar pressure is zero coupling.

### L4 · Why can the spectral rule fail?

The gap construction supplies a positive penalty. A trace constraint fixes its total mass and leaves the extremal eigenvalues of the sum free. In two dimensions overcompensating by more than the original spectral separation worsens conditioning. Even a strict conditioning improvement may raise bias in the weak mode. Across all six weight cells the shuffled diagonal beats the aligned block mean. This rules out an alignment advantage for this construction across these cells.

### L5 · What fixes the optimum?

Orthogonality of the least-squares residual to the data space makes the mixed term vanish. In the stochastic problem that step requires the second moments of the signal and the noise. With isotropic uncorrelated observation noise the remaining excess is a weighted square in $a-v_b/s$. A saturating grid gives neither uncorrelated errors nor the uniform cell variance by construction. The pressure assignment loses one replay cell to a cyclic exchange. The [proofs](THEOREMS.md) separate the algebra from those measurable assumptions.

## Neighbouring cases

| Change | Consequence | Witness |
|---|---|---|
| Dimension | The projection proof uses only the range of the free block. | Rational two-by-two pivots, rectangular designs and paired dimensions 32 and 64 |
| Dual coordinates | The row-space and data-space resolvents give the same decoder. | Multiply through by both shifted Gram matrices |
| Vanishing eigenvalue | A compatible null fibre leaves a family of lifts. Positive ridge removes the nullity. | Rank-one pivot with an exact zero row in the coupling |
| Another metric | Disjoint edit supports have a nonzero output cross term unless the subspace is invariant. | Two unit axes and off-diagonal $3/4$ |
| Smallest obstruction | A single mode suffices to refute the proposed pressure optimum for a profiled loss. | $(a+v)/(1+a)$ increases for $0<v<1$ |
