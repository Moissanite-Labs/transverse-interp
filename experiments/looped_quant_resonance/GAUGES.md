# When can changing coordinates change the error?

Use the notation of [the operator derivation](THEORY.md). The following tests are on the realised action. A change of coordinates in the description of an action has to be undone before comparing states.

## One stored matrix

At a fixed external interface, replacing $Q(W)$ by $G^\top Q(W)G$ gives the error relative to $W$

$$
G^\top(WG-GW)+G^\top\Delta W G.
$$

For an orthogonal $G$ and a nonzero residual step, the nominal linear layer is unchanged on a span with projector $P$ **iff** $(WG-GW)P=0$. Multiply on the left by $G$ for necessity and by $G^\top$ for sufficiency. The isolated error is unchanged there iff $(\Delta W G-G\Delta W)P=0$. For both statements on the whole space take $P=I$. Exact cancellation of the **total** discrepancy instead requires $(Q(W)G-GW)P=0$. Confusing these three tests can attribute a change in the model to quantisation. Orthogonal conjugation never reduces the singular values of the isolated error. It can change its direction.

For arbitrary words in steps preserving the span, the quantised span stays invariant iff $(I-P)E_jP=0$ for each possible letter. Equality on all protected inputs after every word requires and suffices that $E_jP=0$. Necessity follows at length one and sufficiency by induction. A nonzero within-span scaling passes the first test alone. To use the restricted commutant test beyond the first step, control the actual reachable span too. One can also store coordinates $z_t=G_t h_t$ and use $G_{t+1}B G_t^\top$ between them. All intermediate factors cancel and the decoded trajectory is exactly the original quantised trajectory.

If instead we rotate **before** storage we realise $G^\top Q(GWG^\top)G$. This returns $Q(W)$ iff $Q(GWG^\top)=GQ(W)G^\top$ at that weight. With a common scale, odd entrywise rounding commutes with every signed permutation, including round-to-even at midpoints. In particular a commuting signed permutation then preserves even the stored error. Asymmetric saturation or unpermuted per-row scales need separate tests. A dense Walsh rotation can change the cells. A new quantised weight per step, several cached copies or a structured residual has a cost.

## A counterexample in which a single copy works

Take
$m=(-1,1,1,1)^\top$, $H=I-mm^\top/2$, $u=(1,-1,3,-1)^\top/4$, $v=(1,1,0,0)^\top$.
This symmetric Walsh matrix has entries $\pm1/2$, $H^2=I$, $Hu=u$ and $Hv=v$. Let $W=uv^\top$. Unit-tick nearest rounding gives $Q(W)=e_3 v^\top$, so $\Delta W=mv^\top/4$ and $H\Delta W H=-\Delta W$. The two maps annihilate each other in either order and both square to zero because $v^\top u=v^\top m=0$. Hence with $G_j=I,H,I,H,\dots$ the **full**, decoded discrepancy is

$$
\prod_{j=T-1}^{0}(I+\alpha G_j^\top Q(W)G_j)-(I+\alpha W)^T
=(T\bmod 2)\alpha\Delta W .
$$

Tying without rotation gives $T\alpha\Delta W$. This identity holds despite an unbounded nominal shear. It uses a non-equivariant quantiser for this particular symmetry. The verifier runs every basis vector for 64 prefixes. It does not assume that an arbitrary stored matrix admits this decomposition.

## Dither the transported error

There are three distinct criteria.

1. **Exact deterministic criterion on a neutral reversible block.** Suppose $\|A^{\pm t}\|\le K$ for every $t\ge0$. In moving coordinates let $D_j=A^{-j-1}E_j A^j$. Direct multiplication gives $A^{-T}B_{T:0}=(I+D_{T-1})\cdots(I+D_0)$, where $A^{-T}=(A^{-1})^T$. If $D_jD_i=0$ for all $j>i$, the only surviving terms are $I+\sum_j D_j$. Thus the error is $O(e f(T))$ **iff** $\|\sum_{j<T}D_j\|=O(e f(T))$ for either $f=1$ or $f=\sqrt T$, with factor $K$ each way. The same sum tests the first variation without annihilation. For a periodic transported sequence of period $p$ and $O(e)$ terms, both rates are equivalent to zero period sum for fixed $p$, by dividing $T$ into complete periods and a remainder. More generally for $D_j=e\sigma_j N$ this is exactly a discrepancy test on the prefix signs. A deterministic square-root example sets $s_t$ to the largest integer $\le\sqrt t$ with the parity of $t$, $s_0=0$, and $\sigma_j=s_{j+1}-s_j$. Consecutive values differ by one since the upper bound increases by at most one and parity changes. Thus the sum differs from $\sqrt T$ by less than two.
2. **Exact criterion without truncating products.** On the same reversible block and for small enough $e$, uniform $O(e)$ error is equivalent to $B_j=U_{j+1} A U_j^{-1}$ with $U_0=I$ and $\sup_j\|U_j-I\|=O(e)$. For necessity take $U_j=B_{j:0} A^{-j}$. The bound gives invertibility via the Neumann series. For sufficiency telescope. This characterises the entire product and makes no promise that the factors can be implemented cheaply. For any prescribed horizon the squared defect norm on a vector equals $\sum_j\|z_j\|^2+2\sum_{i<j}\langle z_i,z_j\rangle$ for $z_j=A^{T-1-j}E_j y_j$. A bound by $C e^2 f(T)^2$ on this Gram sum for every unit vector with a common constant is necessary and sufficient for that operator rate. Taking the expectation of the sum instead tests the mean square for each fixed input. Small raw error correlations need not control the cross terms after transport.
3. **Randomised criterion.** For a fixed error and independent draws from a nominal symmetry group, the conditional increment is centred on the reached states iff $\overline E y_j=0$ almost surely, where $\overline E=\mathbb E_G G^\top E G$. For a uniform finite group, averaging is the Frobenius orthogonal projection onto its commutant. Indeed multiplication permutes the group and each invariant map has unchanged inner product against every conjugate. Diagonal signs leave the diagonal and uniform signed permutations leave $\mathrm{tr}(E)I/d$. A diagonal correction or a scalar shift removes those respective means when the nominal symmetry permits the draws. The exact martingale energy test in [the operator derivation](THEORY.md) then applies. A centred step alone gives no uniform control of the state second moment.

**Low-rank and bias budget.** To cancel a known map $F$ on a monitored span by a linear correction of rank at most $r$ is possible iff $\mathrm{rank}(FP)\le r$. Restriction gives the lower bound and $-FP$ attains it. Use $F=\overline E$ for centring or $F=E_j$ for exact repair. A diagonal correction exists iff each row of $FP$ is proportional to the corresponding row of $P$ with a zero row forced to zero. A constant output bias cancels on a set $S$ iff $F(x-y)=0$ for all $x,y\in S$, by evaluating at one reference input. On a whole subspace containing zero this buys nothing. For a one-dimensional transported shear, alternating a rank-one correction $0,-2E$ is sufficient if it reverses the actual transported increments.

**Failures.** With $A=\operatorname{diag}(1,-1)$ and $E_j=e\sigma_j e_1e_2^\top$, the exact upper error is $e\sum_j(-1)^j\sigma_j$. Reuse cancels at even depth, alternation resonates. Even with $A=I$, opposite scalar errors leave $1-e^2$ per pair. Iterating erases memory and cannot give uniform $O(e)$ as $e\to0$. Opposite planar skew errors with square $-e^2I$ give $(1+e^2)I$ per pair and grow. Zero raw mean is insufficient in both examples.

## A step schedule and its memory cost

Write $A_t=(1-\eta_t)I+\alpha_t W_t$, $B_t=A_t+\alpha_t\Delta_t$, $\|\Delta_t\|\le\varepsilon$. For a specified induced Euclidean contraction target $q_t<1$ the exact robust test for all full real perturbations is

$$
\|A_t\|_2+|\alpha_t|\varepsilon\le q_t.
$$

Triangle inequality gives sufficiency. A rank-one perturbation aligned with a top left and right singular pair attains the sum, including the sign of the step. This is a worst-case ball test, stronger than stability of a particular stored matrix. For rational data one may test positive semidefiniteness of $(q_t-|\alpha_t|\varepsilon)^2I-A_t^\top A_t$ with nonnegative scalar radius. For normal $W_t$ use the disks $|1-\eta_t+\alpha_t\lambda|\le q_t-|\alpha_t|\varepsilon$ for every eigenvalue. At fixed $\alpha_t$, put $r=q_t-|\alpha_t|\varepsilon$. For each $\lambda$ intersect the intervals with centres $1+\alpha_t\Re\lambda$ and half-widths $\sqrt{r^2-\alpha_t^2(\Im\lambda)^2}$. A negative radicand makes the target impossible. A negative radius also makes the target impossible. Taking the smallest feasible nonnegative shrinkage minimises the direct subtraction from the skip. Excess shrinkage can cross $-1$.

A simple sufficient schedule with $\|W_t\|\le M$ takes $\alpha_t\ge0$, $\eta_t=\alpha_t(M+\varepsilon+\gamma)\le1$, $\gamma>0$. Then $q_t=1-\gamma\alpha_t$. The same argument applies in the infinity norm with its own $M$. For identical additive drives and $\|x_t\|\le H$,

$$
\|y_T-x_T\|\le H\varepsilon\sum_{j<T}\alpha_j\prod_{k=j+1}^{T-1} q_k
= \frac{H\varepsilon}{\gamma}\left(1-\prod_{j<T}q_j\right).
$$

This telescopes because $1-q_j=\gamma\alpha_j$. Drives of size at most $\alpha_t L$ give $H=\max(\|x_0\|,L/\gamma)$ by induction. For the undriven constant case the sharper bound is $T|\alpha|\varepsilon q^{T-1}\|x_0\|$, uniformly at most $|\alpha|\varepsilon\|x_0\|/(1-q)$ by the geometric sum. For $0<q<1$ its discrete maximum is at $\lceil q/(1-q)\rceil$ with the following index also maximising at an integral ratio. This follows from the ratio $q(T+1)/T$. For $q=0$ use depth one. With no shrinkage, dissipativity $(W+W^\top)/2\preceq-mI$, $\|W\|\le M$ instead suffices if $m>\varepsilon$ and $0<\alpha<2(m-\varepsilon)/(M+\varepsilon)^2$, by expanding the squared norm of the perturbed step. A neutral identity with positive scalar error defeats any nonnegative schedule with divergent step sum. Summable steps bound the product by $\exp((M+\varepsilon)\sum\alpha_t)$ and the defect by that factor times $\varepsilon\sum\alpha_t$, at the expense of finite accumulated step length.

**Spectral connection.** In a fixed metric $P\succ0$, a factor $q$ is equivalent to $B^\top P B\preceq q^2P$. A shared metric composes across arbitrary words. For a symmetric PSD penalty $D$ replacing $\eta I$, and symmetric $W$, the robust test becomes
$(1-r)I+\alpha W\preceq D\preceq(1+r)I+\alpha W$
by the two-sided spectral bound. For a nonnegative radius $r$, if the upper bound is PSD the least-trace PSD choice is the positive part of the lower bound. In its eigenbasis each diagonal entry must be at least the maximum of zero and the lower eigenvalue, and clipping achieves all these floors. A prescribed trace budget below their sum is impossible. A curvature-based allocation that ignores the actual step need not lie in this interval. For a nonnormal step use singular values or the metric inequality. A real-part eigenvalue shift alone does not control transient gain.

**Price.** Two trajectories driven identically retain at most the following fraction of their initial separation, $\prod_t q_t$, which tends to zero for divergent total step under the schedule. With shared constant forcing $b$, $x_*=(I-A)^{-1}b$ and $y_*-x_*=(I-B)^{-1}(B-A)x_*$. At common bound $q$ the norm is at most $|\alpha|\varepsilon\|b\|/(1-q)^2$, asymptotically sharp for scalar nearby gains. Changing a stable original $A_0$ to $A_\eta=A_0-\eta I$ itself incurs $x_{*,\eta}-x_{*,0}=-\eta(I-A_\eta)^{-1}x_{*,0}$. The scalar sensitivity factor is exactly $(1-a)/(1-a+\eta)$ for the ratio of damped to original fixed responses. Comparing a damped quantised loop to the original undamped one cannot generally be $O(\varepsilon)$ even at depth one, because at zero quantisation the discrepancy is already $-\eta x_0$.
