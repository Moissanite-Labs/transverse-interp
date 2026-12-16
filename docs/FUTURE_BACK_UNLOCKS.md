# Future-back unlocks for attention geometry and drift analysis

If consolidating a spectral subspace preserves the geometry a head uses, what should survive a change of basis? We can ask this at three successive points where information can be lost.

## 1. Test the attention geometry in exact arithmetic

For row queries and keys after positional encoding, a shared orthogonal map $g$ preserves every score because $(Qg)(Kg)^T=QK^T$. With the mask and values fixed, the attention output follows. A coordinate can therefore lose its apparent importance while the head computes precisely the same function.

For spectral consolidation, project both inputs onto a candidate subspace with orthogonal projector $P$. The discarded score matrix is $Q(I-P)K^T/\sqrt d$. Compare its within-row ranges over visible keys against equal-rank random subspaces. Repeat in a rotated basis, carrying $P$ to $g^TPg$. The residual must agree. This lets us test whether a dominant eigenspace carries the distinctions between keys that survive softmax, even when its individual eigenvectors are ambiguous.

## 2. Separate sign symmetry from mixing across scales

Let $U$ be the normalised Sylvester Walsh–Hadamard matrix and $D$ a shared diagonal of signs. For a symmetric quantiser $F$ with magnitude-based scales, $F(xUD)=F(xU)D$. Post-signs belong to the stabiliser, so they cancel in the quantised dot. Pre-signs in $xDU$ change which terms reinforce one another before rounding. Use post-signs as a null control and sweep pre-signs.

A useful deterministic control comes from the Rothaus quadratic bent family. For $d=4^m$, index entries by pairs of bits and set

$$
x_i=(-1)^{\sum_{j=0}^{m-1}i_{2j}i_{2j+1}}.
$$

The row $(1,1,1,-1)$ is fixed by the normalised four-point transform. Tensoring gives $xU=x$, so crest (peak divided by RMS) is one in both bases. Any proposed universal crest-product lower bound of $\sqrt d$ fails for $m>0$.

For each scale block $B$ with coordinate projector $\Pi_B$, require $[g,\Pi_B]=0$ in the local arm. This confines an outlier to its original block. Global mixing can raise the rounding step in previously quiet blocks.

With 16-entry scales in NVFP4, take 64-dimensional $q=(64,1,\ldots,1)$ and $k=(0,1,\ldots,1)$. The peak contributes nothing to the exact dot of 63. Relative dot error was 0.2381 unrotated, 0.0670 with independent 16-point transforms and 0.2402 with a single 64-point transform. The last gave the lowest query crest. Record the sum of squared block peaks alongside attention KL to see when scale changes explain the loss.

## 3. Follow each intervention to the final logits

At a fixed history for step $t$, replace one layer at a time in a fixed order, recomputing downstream activations. Let $\delta_{t\ell}$ be the difference between consecutive **final** logit vectors and $R_{t\ell}$ its range on the common support. These differences telescope. Since the log normaliser changes by an amount between the smallest and largest logit shifts, the path likelihood ratio satisfies

$$
\rho=\frac{\pi'(a_{1:T})}{\pi(a_{1:T})},\qquad
|\log\rho|\le\sum_t\sum_\ell R_{t\ell}.
$$

For a total step shift $\delta$ of range $R$, Popoviciu gives $\mathrm{Var}_p(\delta)\le R^2/4$ under every intermediate softmax. Integrating this curvature along the straight logit path bounds conditional forward KL by $R^2/8$. Even a centred shift incurs KL unless constant on support.

For independent reference paths, empirical ESS is $(\sum_i\rho_i)^2/\sum_i\rho_i^2$. Its fraction of the sample converges to $1/\mathbb E_\pi[\rho^2]=\exp(-D_2(\pi'\Vert\pi))$ for finite second moment and common support. This Rényi-2 divergence concerns whole trajectories.

In one synthetic spiked run, full-head mixing lowered mean crest from 6.65 to 2.14, yet mean attention KL rose from 0.0463 to 0.0510 nats and ESS fell from 86.3 to 54.2 across 256 paths. The proxy sampled key indices from eight heads’ averaged scores at fixed histories. To test transfer, restore precision first in the layers with the largest final-logit ranges, then compare vocabulary-path ESS against an equal-cost random allocation across seeds. Repeat with a different replacement order to expose layer interactions.
