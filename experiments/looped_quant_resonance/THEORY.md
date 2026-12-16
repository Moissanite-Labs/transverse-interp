# Which errors add across a loop?

Let $A=I+\alpha W$, $E=\alpha\Delta W$, $B=A+E$ and use column states. Powers denote repetition and $\top$ denotes transpose. Unless specified, norms are Euclidean and induced. Entries, products, midpoint decisions and branch tests in the finite witnesses are rational. Analytic inequalities and derivatives below are mathematical arguments. The simulations use binary64.

## Finite powers and stochastic moments

For arbitrary steps $B_j=A_j+E_j$, write $A_{t:s}=A_{t-1}\cdots A_s$ with empty product $I$. Replacing one factor at a time in either order gives

$$
B_{T:0}-A_{T:0} =
\sum_{j<T} B_{T:j+1}E_j A_{j:0}
=\sum_{j<T} A_{T:j+1} E_j B_{j:0}.
$$

In particular $P_T=B^T-A^T=\sum_{j<T}B^{T-1-j}EA^j$. The sharp scalar norm envelope for $\|A\|\le a,\ \|E_j\|\le e$ is $(a+e)^T-a^T$, attained by positive scalar multiples of identity. Keeping only the words with one error gives $D_T=\sum_j A^{T-1-j} E_j A^j$. The remainder is bounded by $\sum_{k=2}^T {T\choose k}a^{T-k}e^k$ by distributing the factors. A claimed linear law needs a regime where that remainder is controlled or vanishes.

For a diagonalizable $A=V\Lambda V^{-1}$, a tied error in entry $ij$ in this basis is multiplied at first order by

$$
s_T(\lambda_i,\lambda_j)=
\begin{cases}
(\lambda_i^T-\lambda_j^T)/(\lambda_i-\lambda_j)&\lambda_i\ne\lambda_j,\\
T\lambda_i^{T-1}&\lambda_i=\lambda_j .
\end{cases}
$$

This follows by summing a geometric series. Transforming back can cost a factor $\kappa_2(V)$ and expressing $E$ in this basis can cost another. It is $1+\alpha\lambda(W)$ that must be near the unit circle. A positive real weight eigenvalue near one with positive step already gives an expanding mode. Distinct unit phases can cancel. A repeated stable mode eventually forgets. Even for $A=I$, $E=eI$ gives $(1+e)^T-1$, exponential for fixed $e>0$. For commuting $A,E$ the entire defect is $\sum_{k=1}^T {T\choose k}A^{T-k}E^k$ by the binomial theorem.

**Exact stochastic comparison.** Let $x_t=A_{t:0}x_0$ and $y_t=B_{t:0}x_0$. Require $\mathbb E(E_j\mid\mathcal F_j)=0$ for the history before step $j$, fixed nominal steps, and finite second moments of the indicated products. The second telescoping sum applied to $x_0$ is a sum of pairwise orthogonal martingale increments at each fixed terminal time. Condition the later term on its past to kill each cross term. Therefore

$$
\mathbb E y_T=x_T,\qquad
\mathbb E\|y_T-x_T\|^2
=\sum_{j<T}\mathbb E\|A_{T:j+1}E_j y_j\|^2.
$$

This gives an **iff in RMS**. For a family indexed by $T$ and error scale $e$, the RMS is $O(e\sqrt T)$ exactly when the displayed energy is $O(e^2T)$, and is uniformly $O(e)$ exactly when that energy is $O(e^2)$. Bounded propagators $K$, conditional second moment $\mathbb E(E_j^\top E_j\mid\mathcal F_j)\preceq e^2I$ and $\sup_j\mathbb E\|y_j\|^2\le H^2$ suffice for $KHe\sqrt T$. Jensen gives the same upper bound in mean norm. A lower bound on RMS alone need not lower-bound the mean by a fixed fraction.

For independent steps $S_t=\mathbb E[y_ty_t^\top]$ obeys $S_{t+1}=A_tS_tA_t^\top+\mathbb E[E_tS_tE_t^\top]$. In the identical case vectorise and power $A\otimes A+\mathbb E(E\otimes E)$. The squared error is $\mathrm{tr}\,S_T-\|x_T\|^2$. For one stored random draw the corresponding operator is $\mathbb E[(B\otimes B)^T]$, and the cross term uses $\mathbb E[B^T]$. Averaging and powering need not commute. For $A=x_0=1$ and independent fair $\pm e$, the exact MSE is $(1+e^2)^T-1$. Tying makes it $\big(((1+e)^T-1)^2+((1-e)^T-1)^2\big)/2$. Independence with biased rounding can leave a linear mean term. An independent sequence of constant errors already does so.

**An all-depth separation.** Take $A=I$ and $N=e_1e_2^\top$. Since $N^2=0$, for $E_j=e\sigma_j N$ the entire defect is $eN\sum_j\sigma_j$. Acting on $e_2$ the tied magnitude is $Te$, the independent fair RMS is $\sqrt T e$ and alternating signs give $(T\bmod 2)e$. The mean absolute independent sum is $2^{-T}\sum_k{T\choose k}|2k-T|$ in units of $e$. Its order is $\sqrt T$ by interpolation between the second and fourth moments $T$ and $3T^2-2T$.

## What a resolvent sees

Let $R_A(z)=(zI-A)^{-1}$. Factoring $zI-B$ gives
$R_B-R_A=R_B E R_A=(I-R_A E)^{-1}R_A E R_A$.
The Neumann expansion converges iff $\rho(R_A E)<1$ (its terms must tend to zero, and Jordan form proves sufficiency). The bound for $e\|R_A\|<1$ is
$e\|R_A\|^2/(1-e\|R_A\|)$. This is sharp in a positive scalar example. The exact structured gain for a given error uses the product above. For a constant forcing vector the finite gain is $\sum_{k<T}A^k$, equal to $(I-A^T)(I-A)^{-1}$ where defined. Its stable limit is $R_A(1)$. A mode near $-1$ can have low DC gain and high alternating gain.

The coefficient of $z^{-T-1}$ in $R_B-R_A$ at infinity is exactly $P_T$. Equivalently integrate $z^T R_BE R_A/(2\pi i)$ around both spectra. On a circle of radius $r$ enclosing both, this gives $\|P_T\|\le r^{T+1}e\max_{|z|=r}\|R_B(z)\|\|R_A(z)\|$. Conversely the series at $|z|>1$ for a power-bounded $A$ gives $(|z|-1)\|R_A(z)\|\le\sup_k\|A^k\|$.

Use closed complex unstructured pseudospectra $\Lambda_e(A)=\{z:\sigma_{\min}(zI-A)\le e\}$. A unit right singular vector $v$ with residual $u=(zI-A)v$ gives the witness $uv^*$ and the converse follows by applying the perturbation to an eigenvector. Thus for Schur stable $A$, the exact complex radius for loss of stability is $\min_{|z|=1}\sigma_{\min}(zI-A)$, by continuity along a perturbation ray. For $\alpha\ne0$, $\Lambda_{|\alpha|\varepsilon}(A)=1+\alpha\Lambda_\varepsilon(W)$. Restricting to real grid errors can make that radius pessimistic.

**Two different amplifiers.** For $J=(1-\delta)I+KN$ with $0<\delta<1$, $K>0$, the upper entry of $J^t$ is $tK(1-\delta)^{t-1}$ and that of $R_J(1)$ is $K/\delta^2$. A reverse bridge $cN^\top$ produces eigenvalues $1-\delta\pm\sqrt{Kc}$ for $c\ge0$, reaching $+1$ first at $c=\delta^2/K$. At $\delta=1/4,K=1$ the exact gain is 16 in that entry and a bridge of $1/16$ suffices. In the neutral limit the first variation in the upper entry for that bridge is $K^2\sum_{j<T}j(T-1-j)=K^2{T\choose3}$ per unit bridge. Jordan blocks of size $m$ follow from $J^t=\sum_{k=0}^{\min(t,m-1)}{t\choose k}\lambda^{t-k}N^k$ for the nilpotent part $N$. Spectral radius alone misses these transients.

## Stability time and decision time

For a fixed stored block $\rho(B^T)=\rho(B)^T$. If stability is required at every positive depth, first failure is **1** when $\rho(B)\ge1$ and **infinity** otherwise. A loss due to quantisation additionally requires $\rho(A)<1$. Equality gives a boundary, possibly bounded. For $2\times2$ real steps with trace $s$ and determinant $p$, the exact open condition is $p<1,\ |s|<1+p$. Indeed $1\pm s+p$ are the products of the distances with signs from $\mp1$. For real roots both must be positive and $p<1$ excludes both roots outside on the same side. For conjugates the modulus is $\sqrt p$. In any dimension one exact rational test solves $X-B^\top XB=I$ on symmetric matrices and checks positive definiteness by leading minors. Stability gives the unique solution $\sum_{j\ge0}(B^j)^\top B^j$, while any positive solution forces every eigenvalue inside, which also proves singular systems cannot be stable.

Here are nearest-even weight examples with $\alpha=1$, symmetric integer codes $-7,\ldots,7$ times a tick. Each nominal step is strictly stable.

| raw $W$ | tick | stored step spectrum |
|---|---|---|
| $((-1/8,1/4),(3/64,-1/8))$ in row order | $1/16$ | $1,3/4$ |
| $-(31/16)I$ | $1/2$ | $-1,-1$ |
| $((-1,15/16),(-15/16,-1))$ | $1/4$ | $i,-i$ |

These are multiplier tests. A fold, flip or Neimark–Sacker bifurcation needs a parameter family and nonlinear hypotheses. A grid jump may even skip the boundary. For example $f(x)=x+\alpha(\mu-x^2)$ gives $(1-f')^2=4\alpha^2\mu$ at a root by substitution, whereas the linear unit map has a continuum of fixed points. The pair $\pm i$ is resonant. No generic bifurcation follows.

For logits $C h+b$ take the unique nominal winner $i_t$, or choose the lowest index in a tie. For each rival $j$ put $m_{tj}=(C_{i_t}-C_j)x_t+b_{i_t}-b_j$ and $d_{tj}=(C_{i_t}-C_j)(y_t-x_t)$. The exact first changed winner is

$$
\tau=\inf\{t\ge1:\exists j\ne i_t,\ m_{tj}+d_{tj}<0
\ \text{or}\ (m_{tj}+d_{tj}=0,\ j<i_t)\}.
$$

Use $\inf\emptyset=\infty$. The last safe **prefix** is $T_{\max}=\min(\tau,\tau_{\rm stability})-1$ when both conditions are requested. Recompute the nominal winner each time. For a separately uncertain head with independent entry radii $b_{ik}^{\rm box}$ the tight worst signed shift at fixed $y_t$ is
$-\sum_k |y_{tk}|(b_{ik}^{\rm box}+b_{jk}^{\rm box})$. Choose opposite corner signs in the two rows to attain it. This support function cannot be reused stepwise as an exact tied box. Identical offsets in two rows cancel. At first order for one tied weight box the exact support is instead $\sum_{kl} b_{kl}|\sum_s g_{s,kl}|$, where $g_s=\alpha(A^{T-1-s})^\top(C_i-C_j)^\top x_s^\top$. Fresh boxes move the absolute value inside the time sum. Higher words still matter.

For $x_0=1,\ 0<B<A<1$ versus a constant logit $c\in(0,1)$ winning ties, let $n=\lceil\log c/\log B\rceil$. The answer is $n$ if $A^n>c$ and infinity otherwise, by monotonicity. Compare powers directly at exact ties. Rounding $-3/16$ to $-1/4$ gives $A=13/16,B=3/4$. At $c=1/2$ the first strict change is 3, the safe depth 2, and the winners agree again at 4. More generally a scalar growing defect $(1+e)^t-1$ hits a tolerance $b>0$ first at $\lceil\log(1+b)/\log(1+e)\rceil$ for $e>0$ and an inclusive threshold.

For general rational products, finite first passage is exact by iteration. Each fixed row difference for a constant block satisfies a rational linear recurrence by Cayley–Hamilton, also with affine offsets via a constant coordinate. Even deciding the sign for all times contains recurrence positivity by using a companion step, an initial recurrence window and a readout against zero. Scaling the step by a small positive rational makes it stable while preserving those signs. We give no general finite bound for declaring infinity from a quiet prefix. For time-varying schedules the fixed-block spectral test also ceases to apply. Two nilpotent steps $2N,2N^\top$ already give product radius four.
