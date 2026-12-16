# What the three relaxations preserve

## 1. An unbiased step can make the second moment grow

Let $q=1-p>0$, $X=\alpha(W+\Delta W)$ and $L_t=I+\xi_t s X$. Condition on the stored matrix, fixed over the loop. Assume a deterministic initial state and independent Bernoulli executions of probability $q$, independent of storage. Write $A=I+qsX$, $m_t=E h_t$, $S_t=E h_th_t^\top$. Splitting $L_t$ into its mean and a centred scalar times $X$ and conditioning on the past gives

$$
m_T=A^T h_0,\qquad
S_{t+1}=A S_t A^\top + q(1-q)s^2 X S_t X^\top .
$$

The superscript $T$ on $A$ is a power. At $s=1/q$ this gives the deterministic **stored** mean and the extra coefficient $p/q$. Averaging over tied writes generally does not commute with the power. For covariance $C_t=S_t-m_tm_t^\top$, subtract the new outer mean. The answer is $A C_t A^\top+q(1-q)s^2 X S_t X^\top$, with the full second moment in the injection. Any independent scalar with the same mean and variance, including a matched Gaussian, gives precisely the same recurrences. Reusing one mask over time breaks the conditioning. For $X=-1,q=1/2,s=2$, two identical masked steps give one on input one, while independent steps give zero in mean.

### Exact spectral boundary

Vectorising gives $K=A\otimes A+qp s^2 X\otimes X$. Use the complex conjugate on the first factor when working in complex coordinates. One Schur triangularisation of $X$ triangularises both factors. Every diagonal term of the lift is a cross moment of $1+\xi s z_i$ and $1+\xi s z_j$ for eigenvalues $z_i,z_j$ of $X$. Cauchy–Schwarz bounds its modulus by the larger second moment and the diagonal pairs attain the maximum. The real symmetric PSD cone attains it too, by taking the real part of an eigenvector outer product $vv^*$. Consequently

$$
\rho(K)=\max_z \{1+2qs\Re z+qs^2|z|^2\}.
$$

For inverted survival, assuming $\rho(I+X)<1$, decay for all starts holds exactly for

$$
0\le p < p_{\max}(X)=1-\max_{z\in\sigma(X)}\frac{|z|^2}{-2\Re z}.
$$

For $z=-3/2$ (take $\alpha=1$), the mean factor is $-1/2$. At $p=1/4$ the second factor is one, at $p=1/2$ it is $5/2$. Equality loses strict decay. It need not imply divergence. A Jordan block can grow even at equality. With $X=-I+e_{12},q=1/2$, the executed map is $-I+2e_{12}$. After $N$ executions the squared norm from $e_2$ is $1+4N^2$. The spectral test concerns asymptotics, with no promise of Euclidean one-step contraction for a nonnormal map.

For a real spectral-norm uncertainty ball $\|E\|_2\le\varepsilon$, take the maximum in the formula over the union of spectra of $\alpha(W+E)$. This compact-set expression is the exact robust threshold for **fixed** uncertain writes, provided all deterministic maps are stable. Otherwise no inverted probability guarantees strict decay, since even the mean can fail. For symmetric $\alpha W$ with eigenvalues $-a_i$ and $r=|\alpha|\varepsilon<\min a_i$, $\max a_i+r<2$, it reduces to

$$
p_{\max}(W,\alpha,\varepsilon)=1-(\max_i a_i+r)/2 .
$$

Indeed an eigenvector of the perturbed matrix has residual at most $r$ for the normal nominal matrix. Some disk $|z+a_i|\le r$ contains $z$. With $x=-\Re z>0$, $|z|^2/(2x)\le a_i-(a_i^2-r^2)/(2x)\le(a_i+r)/2$, attained by a negative shift in the extremal direction. A nonnormal counterexample to using the same disks is $\alpha W=-I+4e_{12}$, $\alpha E=e_{21}/4$, giving the eigenvalue zero.

### A clamp with a stated safety target

An alphabet by itself gives no contraction margin. Positive scalar $X$ defeats every positive scale. Suppose instead that every supported execution satisfies $\|I+X\|_2\le1-\eta$ with $0<\eta<1$. One sufficient test is $\|I+\alpha W\|_2+|\alpha|\varepsilon\le1-\eta$ with the actual storage error bounded by $\varepsilon$, including saturation. Choose the largest scale up to inversion guaranteed to retain at least half this margin on execution,

$$
s^*(p,\eta)=\min\left\{\frac{1}{1-p},\frac{2-\eta/2}{2-\eta}\right\}.
$$

For $s\ge1$, $\|s(I+X)-(s-1)I\|_2\le s(2-\eta)-1$. Equality at $I+X=-(1-\eta)I$ proves minimax sharpness for this target. Thus $E\|h_T\|^2\le [1-q(1-(1-\eta/2)^2)]^T\|h_0\|^2$. This also bounds the trace of the variance and allows fresh writes with the same conditional envelope. The mean is now slowed whenever $qs^*<1$.

Compare with a clean copy using the same masks and scale, bounded by $H$ (automatic with $H=\|h_0\|$ if it passes the same test). At each execution the error satisfies $e^+\le(1-\eta/2)e+s^*|\alpha|\varepsilon H$ in norm, and skips preserve it. From zero initial error the pathwise bound is $2s^*|\alpha|\varepsilon H/\eta$. Its square controls both mean squared error and trace variance of the difference. Against an independently bounded clean deterministic reference the triangle inequality gives the coarser $4H^2$ when both start within $H$. This latter comparison includes bias. Stability alone does not optimise it.

## 2. A diagonal certificate and its failure under rotation

Use symmetric nearest storage $R$ with a common positive scale, saturating endpoints and ties to even magnitude-code index. INT2 uses $0,\pm1$ (one spare code). FP4 E2M1 has positive values $1/2,1,3/2,2,3,4,6$. In either case $R(0)=0$ and $R(a)\ge0$ for $a\ge0$. Thus storing $Q^\top M Q=\Lambda$ entrywise preserves PSD exactly. Strict positivity requires every eigenvalue to exceed the first midpoint, since its tie rounds to zero. Conjugating the stored diagonal back exactly preserves this result. Storing that new dense matrix again is another operation. Storing features $Y$ and forming $\widehat Y^\top\widehat Y$ exactly always gives PSD in **any** basis, with strictness determined by rank.

In a two-dimensional plane let $L>l>0$, $\kappa=L/l$, $u=\sin^2\delta$ and $t=|\tan\delta|$. The entries up to off-diagonal sign are

$$
A=L-(L-l)u,\quad D=l+(L-l)u,\quad B=(L-l)\sqrt{u(1-u)} .
$$

Then $D/l=1+(\kappa-1)u$ and $B^2/(Ll)=(\kappa-1)^2u(1-u)/\kappa$. The small diagonal and the cancellation both involve the condition number. The **exact** reopened cliff is $R(B)^2\ge R(A)R(D)$, strict for a negative direction. For each fixed scale the first offending cell is obtained by intersecting the three rounding intervals, with ties retained on the even side. In tangent coordinates each boundary is a quadratic after multiplication by $1+t^2$. With peak scaling use the same test on entries divided by the peak. There is no angle-only or $\kappa u$-only rule.

* For INT2 at matrix peak, use $(L,l)=(1,1/16)$ and $0\le t\le3/5$. The peak is $A$. Throughout, $D/A<1/2$. The off-diagonal first rounds up when $30t>16+t^2$, hence just above $15-\sqrt{209}$. At $t=3/5$ the entries $(A,B,D)$ are proportional to $(409,225,169)$ and codes $(1,1,0)$ give determinant $-1$ in code units. The aligned storage was already singular. In fact if the aligned pair is strictly PD at peak scale then $l>L/2$. Every rotated diagonal exceeds $L/2$ and $|B|\le(L-l)/2<A_{\rm peak}/2$. No such pair can flip. This distinction matters for two bits.
* For FP4 at **fixed unit scale**, $(L,l)=(6,1/2)$ starts strictly PD. On $3/5\le t\le2/3$ the stored diagonals are 4 and 2. The off-diagonal crosses $5/2$ at $(11-\sqrt{21})/10$, tying to 2 then jumping to 3. At $2/3$ the entries are $(112,66,57)/26$ and the determinant is $-1$. There is no clipping. This is a local transition, with no assumption of monotonicity over all angles.
* Arbitrarily small angles are possible with saturation. At fixed unit scale take $(3n,3/4)$, $t=1/n$, integer $n\ge8$. Then $A>6$, $5/2<B<3$, $3/4<D<5/4$. INT2 changes from PD to singular and FP4 from PD to determinant $6-9=-3$, although $\kappa u=4n/(n^2+1)\to0$. For a fixed strictly positive stored diagonal away from decision boundaries there is an open safe neighbourhood by continuity.

### Rival boxes

For rows $u,v$ and input $x$, rotate all three by the same orthogonal $U$. Exact scores are invariant. If row coordinates have independent symmetric error radii $b_{ik}$, the greatest possible loss in the pairwise margin is

$$
B_{ij}=\sum_k |(Ux)_k|(b_{ik}+b_{jk}).
$$

Choose opposite signed errors at each coordinate to attain the bound. This extremum is over the box. Actual deterministic roundings need not realise it. With per-row peak scaling the largest half-gap is $c\|Uu\|_\infty$ for $c=1/2$ (INT2) or $1/6$ (FP4). For $u=\mathbf1,v=-u,x=e_1$, dividing this uniform-radius box by $2c$ gives $\|U\mathbf1\|_\infty\|Ue_1\|_1$. Identity gives 1, normalised Walsh gives $d$, and Cauchy–Schwarz bounds every rotation by $d$. Equality requires exact alignment with one coordinate and is Haar-null. Both identity and Walsh store these particular rows exactly.

An isolated coordinate spreads to peak $1/\sqrt d$ under any signed Walsh. For the flat channel, random signs $D$ leave the maximal peak $\sqrt d$ only on the $2d$ signed Walsh rows out of $2^d$. More generally the moment generating function of each coordinate of $HDu$ is a product of coshes, bounded by $\exp(t^2\|u\|^2/(2d))$. Optimising the exponential bound and taking a union gives probability at most $2d\exp(-d a^2/(2\|u\|^2))$ of a peak at least $a>0$ for $u\ne0$. A fixed sign pattern always has its own aligned input. Removing the channel mean kills the DC coefficient but changes scores unless that component is accounted for separately.

## 3. How the last affordable prefix can cost almost a full gap

Minimise $F(b)=\sum_i c_i4^{-b_i}$ with $c_i>0$, positive integer weights $w_i$, integer budget $T$, and finite ordered integer menus. Assume $T$ lies between the total costs of the minima and maxima. Write $g_i$ for the largest adjacent gap on row $i$ (zero for fixed rows) and $g=\max g_i>0$.

### Continuous prices and discrete bounds

Strict convexity and equality of marginal gain per unit weight on free coordinates give

$$
x_i=\operatorname{clip}_{[l_i,h_i]}\log_4(c_i/(w_i\mu)),\qquad \sum_i w_i x_i=T.
$$

Here $l_i,h_i$ are the extreme options. A supporting tangent on each coordinate proves optimality, since at either boundary the marginal inequality points into the feasible interval. Flat price intervals give the same allocation. For the test spectra $c_i=i^{-\beta}$, $a_i=(c_i/w_i)^2$ is rational even for $\beta=1/2$. At $\tau=\mu^2$, $16^{x_i}=\operatorname{clip}_{[16^{l_i},16^{h_i}]}(a_i/\tau)$. Raise to $w_i$ and multiply to compare cost with $16^T$. An endpoint $b$ or midpoint $(b+b')/2$ uses $\tau=a_i/16^b$ or $a_i/4^{b+b'}$. Sweeping the events in descending price maintains the product as a rational constant divided by $\tau$ to the total free weight. The verifier also queries demands directly on small instances.

Round each $x_i$ down to its menu predecessor $f_i$, or to nearest $r_i$ with midpoint ties down. Then

$$
0\le T-w\cdot f\le\sum_i w_i g_i-1,\qquad |w\cdot r-T|\le\tfrac12\sum_i w_i g_i .
$$

The first inequality follows from strict shortfall below the next gap and integrality. It is sharp with one row of weight $w$, gap $g$, budget one below the top. The second follows coordinatewise and equality occurs at midpoints. Even one row with gap four and three available extra bits rounds up and overflows. Scaling its weight and setting the budget just above the midpoint makes the positive error approach the half-gap bound relatively.

Starting at $f$, repeatedly take the **best fitting** next upgrade in decreasing gain per cost,

$$
\frac{c_i(4^{-b_i}-4^{-b'_i})}{w_i(b'_i-b_i)},
$$

with lowest-index ties. The final slack is strictly smaller than every remaining next cost. For menu sorting, skipping a blocked upgrade in the same row is infeasible because the later prefix includes it. With equal weights and contiguous unit gaps, greedy from the minima is optimal by merging decreasing marginal lists. Any selected marginal has all of its predecessors available earlier. A common larger bundle size also works if costs are equal and within-row marginal gains are nonincreasing. Heterogeneous bundles remove this exchange.

Let $D$ denote optimal discrete loss, $C$ continuous loss, $G$ greedy loss. From the coordinate errors and feasibility,

$$
1\le G/D\le F(f)/D\le F(f)/C<4^g,\qquad
1\le F(r)/D\le2^g\quad\text{if feasible}.
$$

A realised upper bound for any candidate $b$ is $\max_i4^{x_i-b_i}$ on its ratio to $D$. A sharper instance value comes from DP. For exact total spend $t$ define $D_0(0)=0$ with all other initial costs infinite. Set

$$
D_i(t)=\min_{b\in\mathcal M_i}\left[D_{i-1}(t-w_i b)+c_i4^{-b}\right],\qquad D=\min_{0\le t\le T}D_d(t).
$$

Deleting the last choice proves the lower inequality in each recurrence, appending it proves attainability. Impossible states have infinite loss. Hence zero overflow. A loss-only implementation uses $O(T)$ rolling storage and $O(T\sum_i|\mathcal M_i|)$ arithmetic steps. The replay retains prefixes for tie-breaking and reconstruction.

For integral exponents use a common integer multiplier. For $\beta=1/2$, after multiplying by $2^{112}4^{h}$ with $h$ the common top, replace $2^{112}/\sqrt i$ by $\lfloor\sqrt{2^{224}/i}\rfloor$. The computed integer sum underestimates the scaled loss by less than $d4^h$ on these nonnegative menus. Compare disjoint intervals. On overlap require exact cancellation grouped by square-free radical, using $1/\sqrt{a^2 k}=1/(a\sqrt k)$. This sufficient equality test needs no independence assumption. Any unresolved comparison stops the replay. Ratio floors in millionths use both endpoints and the same equality test. No threshold is decided by a rounded display.

### Sharpness for greedy against the integer optimum

Take two ranks at $\beta=4$, hence $c=(1,1/16)$. Fix $g\ge1$, $h=kg$ for $k\ge0$, $n=16\cdot4^h+1$. Weights are $(n,1)$, the common menu starts at 4 and goes in steps of $g$ to $4+h+g$. Budget $T=n(4+g)+4+h$. Write $a=\log_4(n/(n-1))$. The free continuous solution is

$$
x_1=4+g-\frac{g+a}{n+1},\qquad
x_2=4+h+g-\frac{g-na}{n+1}.
$$

Indeed $x_2-x_1=h+a$ balances the weighted marginals and $0<na<1$ since $(1+1/(n-1))^n\le e^{17/16}<4$. Both floors are exactly $(4,4+h)$. The remaining budget $ng$ fits the expensive first bundle exactly. The cheap second bundle has density larger by $n/(n-1)$ and takes $g$ away from it. Greedy ends at $(4,4+h+g)$. The integer optimum is $(4+g,4+h)$. No second expensive upgrade fits even if the cheap row is lowered to its minimum, since $h<ng$. At either affordable first-row level take the largest feasible second level. Comparing those two plans gives

$$
\frac GD=\frac{1+4^{-g}/(n-1)}{4^{-g}+1/(n-1)}
=\frac{(n-1)4^g+1}{n-1+4^g}\ \longrightarrow\ 4^g.
$$

This is a supremum over menus of bounded gap with growing extent. For $g=4,h=0$ one can add the lower options 2 and 3. They cannot finance another first-row upgrade. At weights $(17,1)$ and budget 140, nearest spends 144, greedy picks $(4,8)$ and DP picks $(8,4)$. The ratio is exactly $4097/272$. With $h=4$ the menu is $(4,8,12)$ and the ratio is $1048577/4352$. The limiting argument does not establish the same supremum on either fixed finite menu.
