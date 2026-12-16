# What survives elimination and rounding?

Take two edits on disjoint channels. Their Euclidean inner product vanishes before we do any work. The moment we measure the change in the output, the inner product involves the activation covariance. Which part of the error can the second edit still undo?

We write weights by rows, use real symmetric matrices and let $\|E\|_M^2=\operatorname{tr}(EME^\top)$. All rational identities below hold over $\mathbb Q$ whenever their inputs are rational. Extremal eigenvalues refer to the real extension. One can obtain the orthonormal eigenbasis used below by maximising the quadratic form on the unit sphere. Differentiation along every perpendicular direction gives an eigenvector, symmetry leaves its perpendicular space invariant, and induction gives the basis.

## 1. Which block is free?

**Proposition 1.** Put $M=H+D=\left(\begin{smallmatrix}A&C\\ C^\top&B\end{smallmatrix}\right)$ with $A\succ0$. The first coordinate $x$ is free and the retained error is $y$. Write $U=A^{-1}C$ and $S_D=B-C^\top U$. Then

$$
\binom{x}{y}^{\!\top}M\binom{x}{y}
= y^\top S_D y+(x+Uy)^\top A(x+Uy),
\qquad
\operatorname{In}M=\operatorname{In}A+\operatorname{In}S_D .
$$

**Proof.** Multiply out the right side using $AU=C$. The lift $(-Uy,y)$ is $M$-orthogonal to every $(z,0)$ since $-AU+C=0$. Thus $x=-Uy$ uniquely minimises loss at fixed $y$. The change $(x,y)\mapsto(x+Uy,y)$ has inverse $(r,y)\mapsto(r-Uy,y)$. It preserves maximal positive and negative subspace dimensions. In an eigenbasis these are the counts of positive and negative eigenvalues, because a larger positive subspace would intersect the nonpositive span, and likewise for negative subspaces. Nullity follows by subtraction. A direct sum concatenates these counts. This also proves the inertia statement for invertible indefinite $A$, with stationarity in place of minimisation.

For $M\succeq0$, take $z\in\ker A$. Nonnegativity on $(tz,y)$ for every real $t$ forces $z^\top C=0$. Hence $AU=C$ has a solution, for instance $A^\dagger C$ obtained by inverting on the range. The same expansion and invertible shear work, with lifts unique modulo $\ker A$. One may use rational elimination for any solution. More generally for SPD $M$ and full row rank $P$, the least-cost lift of $Pv=y$ is $v_*=M^{-1}P^\top(PM^{-1}P^\top)^{-1}y$. Indeed $Pv_*=y$ and $v_*^\top M(v-v_*)=0$. Its cost is $y^\top(PM^{-1}P^\top)^{-1}y$. Selecting the retained coordinates recovers the preceding split. Sum over rows for the weight version.

The pivot is the **damped** block. For $D=tI$ one has $A=H_{AA}+tI$. When $H_{AA}\succ0$ it has the same inertia as $A$. At $H=\operatorname{diag}(0,1)$ and $t>0$ using the old pivot loses one positive direction. Even in the definite case,

$$
S_t=S_0+tI+C^\top[H_{AA}^{-1}-(H_{AA}+tI)^{-1}]C .
$$

The bracket has eigenvalues $t/[x(x+t)]$. At positive $t$ eliminating before adding $tI$ misses a positive term unless $C=0$. Dividing the whole damped metric by $1+a$ preserves its condition number and lift, and scales absolute perturbation radii and energies by the same factor.

**Rounding obstruction.** Independent rounding to a feasible error $x_q$ pays exactly $\|x_q+Uy\|_A^2$ above the quotient (column norm here). For a finite codebook the best feasible residual is the squared $A$-distance from $-Uy$ to that error set. With unit diagonal and $C=3/4$, $y=1$, the quotient is $7/16$. On the grid $\{-1,0,1\}$, independent rounding to zero costs $1$, the conditional choice $-1$ costs $1/2$ and $+1$ costs $7/2$. This example can arise from a zero target on the free coordinate with a fixed unit error on the other. Projection need not survive discretisation. A naive choice may also coincide with the minimum.

For edits $u,v$ the excess over separate losses is $2u^\top Hv$. Its sign can go either way. It vanishes for every $u$ in a space and every $v$ perpendicular to that space exactly when $H$ preserves the space, by testing all such $v$ against $Hu$. Even at cosine zero the two coordinate vectors above give cross term $3/2$. Replacing the second by $(-\epsilon,1)$ gives $3/2-2\epsilon$ while the cosine tends to zero from below. For a positive output metric $L$, applying the row identity to $L^{1/2}E$ gives $\operatorname{tr}(L E H E^\top)$.

## 2. A gap gives a score. Does the score eject the matrix from the tube?

For $R\succ0$, $d_0,J>0$ the signed reduced curvature $K=(2I-R^{-1}/d_0)/J$ and $V=2(2d_0R-I)/J$ satisfy

$$
V-K=(d_0J)^{-1}(2d_0R-I)R^{-1}(2d_0R-I)\succeq0 .
$$

Expansion proves the identity. The kernel is exactly $\ker(2d_0R-I)$, and the eigenvalue of $V$ on mode $r$ is $2d_0r$ times that of $K$. These are the two forms in the [reduced quotient calculation](https://github.com/Foundation-0/math0/pull/149). There the free directions are negative and one takes a maximum. Here the free curvature is positive and one takes a minimum. In particular $-R^{-1}/(d_0J)$ is negative definite. Reading it as an activation covariance would reverse the sign assumption.

**Construction.** Take the undamped SPD pivot and its retained Schur complement in their respective orthonormal eigenbases. For either operator $Z$, let $L=\lambda_{\max}(H)$, $t=0.15\operatorname{tr}(H)/n>0$ and set $R=(Z+tI)/(2d_0(L+t))$. Substituting gives the preceding gap as $2g(Z)/(J(L+t))$ with

$$
g(x)=\frac{(L-x)^2}{x+t},\quad
G=\operatorname{diag}(g(H_{AA}),g(S_0)),\qquad D=\frac{nt}{\operatorname{tr}G}G .
$$

Use $tI$ if $G=0$. Both blocks have spectra in $[0,L]$ since $0\preceq S_0\preceq H_{BB}$. The numerator decreases and the denominator increases, so the score favours weak modes. The trace budget matches $tI$. This choice of $R$ is a design decision. Recompute the lift with $H+D$ because the two block frames generally do not diagonalise $H$. In the code the retained columns are stored first.

**Proposition 2.** Write $m,L$ for the extrema of $H\succeq0$, $\ell,u$ for those of $H+D\succ0$. Put $k=(L+t)/(m+t)$. Block damping has smaller condition number exactly when

$$
u(m+t)<\ell(L+t).
$$

Equality gives a tie and reversing the sign gives the isotropic win. Equivalently the strict win holds iff there is $z>0$ with $zI\prec H+D\prec kzI$, a rational witness for rational $k$ and inputs whenever feasible. A singular candidate loses to positive ridge. For commuting $H,D$, diagonalise $D$ in each invariant eigenspace of $H$ to obtain $\ell=\min_i(\lambda_i+D_i)$ and $u=\max_i(\lambda_i+D_i)$.

**Proof.** The largest norm expansion of an SPD diagonal matrix is its largest entry and that of its inverse is the inverse smallest entry. Multiply the ratios by positive denominators. The strict sandwich asks for $u/k<z<\ell$. For two modes $m<L$ allocate $t+\delta,t-\delta$ in that order with $|\delta|\le t$. The sum of the final eigenvalues stays fixed, so the ratio increases strictly with their absolute difference $|L-m-2\delta|$ while the minimum stays positive. The strict win is precisely $0<\delta<L-m$, with ties at $0,L-m$ when feasible. Misallocation and overshoot favour isotropy. For $m=L$, isotropy attains the lower bound one.

**Perturbation tube.** Every symmetric error of spectral norm at most $\rho$ preserves strict positivity iff $\ell>\rho$. Indeed the Rayleigh quotient decreases by at most $\rho$ and $-\rho vv^\top$ attains this for a bottom unit eigenvector $v$. At equality one can lose rank. Thus only the block rule ejects iff $m+t\le\rho<\ell$, only isotropy ejects iff $\ell\le\rho<m+t$, and otherwise their verdicts agree. A fixed original-scale radius $\epsilon L$ requires $t>\epsilon L-m$. A relative radius $\epsilon u$ uses the updated norm and requires $\kappa<1/\epsilon$ for $\epsilon>0$. These criteria certify worst-case robustness. Entrywise storage and argmax changes have distinct tests. For logits $z$ with unique winner $i$, a competitor $j$ overtakes it iff $\delta_j-\delta_i>z_i-z_j$ (ties depend on index). A uniform bound below half the top gap suffices to keep the winner.

**Loss ordering.** For the two actual outputs write $E_D,E_t$ for errors, $Q,F$ for quotient and fibre costs evaluated in the same undamped $H$. The block rule wins exactly when $Q_D-Q_t<F_t-F_D$. Equivalently, with $B=E_D-E_t$ the signed difference is $\|B\|_H^2+2\operatorname{tr}(BH E_t^\top)$. Both statements follow by expansion with equality and reversed sign giving the other two cases. Even a conditioning win gives no loss order. In a two-mode noiseless ridge problem $H=\operatorname{diag}(1,3)$, $t=1$, $\delta=1/2$, conditioning improves from $2$ to $7/5$. For a signal in the first mode the lost fraction rises from $1/2$ to $3/5$, while in the second it falls from $1/4$ to $1/7$.

## 3. A minimiser at fixed pressure and a minimiser over pressures

**Proposition 3.** For $a>0$, $H=X^\top X\succeq0$ and $0\le\gamma\le1$, minimise

$$
\mathcal L(Z)=\|Z-W\|_H^2+a\|Z-\gamma W\|_F^2.
$$

The unique solution satisfies $Z_*(H+aI)=W(H+\gamma aI)$ because this cancels the linear term in the expansion about $Z_*$. The excess is exactly $\operatorname{tr}(\Delta(H+aI)\Delta^\top)$ for $\Delta=Z-Z_*$, positive unless $\Delta=0$. The column convention at $\gamma=0$ gives $(H+aI)^{-1}HW^\top$. Multiplying $(H+aI)X^\top=X^\top(XX^\top+aI)$ on both sides by the respective inverses proves the Woodbury push-through. On mode $\lambda\ge0$,

$$
F=\frac{\lambda+\gamma a}{\lambda+a},\qquad
\frac{(1-\gamma)^2a}{4}-\lambda(1-F)^2
=\frac{(1-\gamma)^2a(\lambda-a)^2}{4(\lambda+a)^2}.
$$

This is the arithmetic–geometric mean inequality in squared form. For $\gamma\ne1$ equality occurs exactly at $\lambda=a$, for $\gamma=1$ everywhere. The maximum over modes locates peak bias at fixed pressure. It does not choose pressure.

**Proposition 4.** Let a wake row in column convention be $w$ with $\mathbb E ww^\top=sI$, $s>0$. Observe $y=Xw+e_b$ with $\mathbb E e_bw^\top=0$ and $\mathbb E e_be_b^\top=v_b I$. A centred uniform error on a cell of width $\Delta_b=2A2^{-b}$ has variance $\Delta_b^{-1}\int_{-\Delta_b/2}^{\Delta_b/2}x^2\,dx=A^2/(3\,4^b)$. Assume this variance, with $A>0$ fixed. For $\hat w_a=(H+aI)^{-1}X^\top y$ the expected prediction loss is uniquely minimised for nonzero $H$ at

$$
a_b^*=v_b/s=\frac{A^2}{3s}\,4^{-b}.
$$

**Proof.** On a positive eigenmode the error is $(-aw_i+(X^\top e_b)_i)/(\lambda_i+a)$. The numerator terms are uncorrelated, with variances in the second-moment sense $sa^2$ and $v_b\lambda_i$. Thus

$$
R(a)=\sum_{\lambda_i>0}\lambda_i\frac{sa^2+v_b\lambda_i}{(\lambda_i+a)^2},\qquad
R(a)-R(a_b^*)=\sum_{\lambda_i>0}
\frac{s\lambda_i^2(a-a_b^*)^2}{(\lambda_i+a)^2(\lambda_i+a_b^*)}.
$$

Substitute $v_b=sa_b^*$ and clear denominators to obtain the square. Zero modes contribute nothing to prediction. At zero ridge use the range inverse. For $H=0$ every pressure ties. With $A=3,s=1$, widths $2,3,4,8$ give $3/16,3/64,3/256,3/65536$. The next finer width divides the optimum by four.

In fact for any linear decoder $T$ let $T_*=(H+a_b^*I)^{-1}X^\top$. Since $T_*(sXX^\top+v_b I)=sX^\top$, the cross term vanishes in the risk expansion and the excess is

$$
\operatorname{tr}\!\left(H(T-T_*)(sXX^\top+v_bI)(T-T_*)^\top\right)\ge0 .
$$

Diagonalise the two PSD factors to see a sum of weighted squares. For SPD $H$, equality forces $T=T_*$. In particular a different matrix ridge cannot improve this population risk under the assumptions, because $X^\top$ then has full row rank. A change of signal or noise covariance changes that conclusion.

**Boundaries.** The profiled deterministic minimum plus a reciprocal noise term at $\lambda=w=1,\gamma=0$ gives $(a+v_b)/(1+a)$. For $0<v_b<1$ it increases strictly, with minimum at zero. Even independent *weight* noise of variance $v_b$ before scalar filtering gives per-mode risk $\lambda(sa^2+v_b\lambda^2)/(\lambda+a)^2$ and optimum $v_b\lambda/s$ for $\lambda>0$, by the same square. Clipped replay violates the ideal error model too. As a grid control, nearest rounding of a uniform input on $[-6,6]$ to signed magnitudes $0,1/2,1,3/2,2,3,4,6$ gives $\sum_{\rm gaps}h^3/72=7/48$ by integrating from each endpoint to the midpoint. A uniform three-bit midrise grid gives $3/16$, a ratio of $9/7$. A variance law needs a grid and an error model.
