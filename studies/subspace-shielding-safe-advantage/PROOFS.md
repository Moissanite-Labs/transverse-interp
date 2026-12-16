# What is protected by an edit?

Take $U=\operatorname{span}(e_1)$ and add $e_1e_1^\top$ to the identity. The result maps $U$ into itself and doubles every vector there. The same distinction recurs in a policy update. Restricting the coefficient on an answer need not restrict how all the other answers move its probability.

## 1. Three restrictions on a write

Let $P=Q_U(Q_U^\top Q_U)^{-1}Q_U^\top$ for a full column basis of $U$, $N=I-P$, $u=\dim U$, $n=d-u$. Use the zero projector for an empty basis. Work over the reals, or over the rationals for rational inputs. For $U\oplus U^\perp$ write a proposal as

$$
X=\begin{pmatrix}A&B\\ C&D\end{pmatrix}.
$$

**Theorem 1.** The following Frobenius-nearest edits satisfy three different specifications. Each deletes disjoint orthogonal blocks, hence is the unique minimiser by Pythagoras.

| Specification for edit $E$ | Projected proposal | Free blocks | Dimension | Largest rank |
|---|---|---|---:|---:|
| $EU\subseteq U$ | $X-NXP$ | $A,B,D$ | $d^2-un$ | $d$ |
| $E$ vanishes on $U$ | $XN$ | $B,D$ | $dn$ | $n$ |
| In addition, no output in $U$ | $NXN$ | $D$ | $n^2$ | $n$ |

Indeed $NXP=0$ iff $C=0$, while $XP=0$ iff both $A,C$ vanish. Left masking alone imposes $PX=0$, i.e. $A=B=0$. It is incomparable with invariance when both spaces are nonzero. The two off-diagonal matrix units in dimension two witness the two failed implications. Only the last row imposes both masks.

Suppose every base layer $W_j$ preserves $U$. The edited layer $W_j+E_j$ preserves $U$ iff $NE_jP=0$, by subtraction. Products preserve it by induction, including repeated layers and residual factors $I+W_j+E_j$. To agree with the base on every protected input after every word, including singletons, it is necessary and sufficient that $E_jP=0$ for each allowed edit. Necessity follows at depth one. For sufficiency each common intermediate vector lies in $U$ and so the next edit kills it. The same proof covers cumulative sums of allowed edits. For a fixed sequence the exact prefix test at step $j$ is $E_j W_{j-1}\cdots W_1 P=0$ provided all earlier prefixes agree. A singular prefix can weaken necessity. Without base invariance even $E_jP=0$ can fail at depth two, as a first layer sending $e_1$ to $e_2$ followed by an edit $e_2e_2^\top$ shows.

The finite shift makes the connection precise. The upper Jordan shift preserves every initial coordinate span and acts nontrivially on all but the first nonzero span. An unchanged endpoint column means the perturbation kills that input. An unchanged endpoint row protects a readout. Neither follows from the existence of an invariant span. If $ST=TS$, applying $T$ before or after $S-\lambda I$ proves invariance of its kernel and image, without proving pointwise agreement. Even an invariant line can be absent over the chosen field. The companion with rows $(0,-1),(1,0)$ squares to $-I$, ruling out a real or rational eigenline. No infinite-dimensional existence claim enters the argument.

### Sharp capacity at fixed protected action

The extra $un$ coefficients of $XN$ restore precisely the map from the free inputs into $U$. For an individual proposal,

$$
\|XN\|_F^2-\|NXN\|_F^2=\|PXN\|_F^2,\qquad
\operatorname{rank}(XN)-\operatorname{rank}(NXN)
=\dim(\operatorname{im}(XN)\cap U).
$$

The first identity follows by orthogonal output splitting and the second by restricting $N$ to the image. With a proposal rank budget $r$ the gain lies in $[0,\min(r,u,n)]$. Map that many independent free basis vectors into $U$ and kill the rest to attain the upper endpoint.

The witness extends to exactly rank $r\le d$ by filling unused rows and columns with distinct matrix units. Its original rows in $U$ stay in the image of the restricted map. Both pointwise methods have the same maximum feasible rank $\min(r,n)$ under a rank cap, witnessed by a partial identity in the free block. Under $\|X\|_F\le M$ the squared gain can be any value from $0$ to $M^2$ when $r,u,n>0$, by scaling a single restored unit. Neither method raises the allowed norm. For independent mean-zero proposal entries of variance $v$ the expected squared gain is $vun$, by taking the trace of the orthogonal projection in matrix space. Keeping $A$ would additionally retain $\|PXP\|_F^2$ but spend the pointwise guarantee. Triangular masking can even raise proposal rank, as deleting the lower left entry of the two by two all-ones matrix shows.

### Which interference measure?

Let $L,G$ be symmetric positive semidefinite output and input metrics. Factor $L=S^\top S$, $G=TT^\top$ and write $Y_i=SE_iT$. The polarisation identity gives

$$
B_{12}=\operatorname{tr}(LE_1GE_2^\top)=\langle Y_1,Y_2\rangle_F,\qquad
|B_{12}|\le\sqrt{B_{11}B_{22}}.
$$

This is sharp by collinearity. The cross contribution to the squared norm of a sum is $2B_{12}$, or $B_{12}$ for a half-quadratic loss. For multiple edits sum over unordered pairs. Additivity for every subcollection is equivalent to pairwise zero cross terms by testing pairs. For rank-one edits $a_i b_i^\top$, the product is $(a_1^\top L a_2)(b_1^\top G b_2)$. For example, outputs on opposite sides of an $L$-invariant orthogonal split decouple by symmetry. The input analogue uses $G$. Pointwise shielding by itself allows two identical nonzero edits. Even orthogonal outputs can couple through $L$ with rows $(2,1),(1,2)$ and identical keys. Euclidean cosine alone cannot certify this metric.

Here is the sharp signed **lower** bound under additional geometry. Suppose the actual whitened matrices are square, $Y_1=H\succeq0$, $Y_2=J=J^\top$, $n_+(J)\le b$ and $c\ge1$. Then

$$
2B_{12}\ge 2\operatorname{tr}H+2c\operatorname{tr}J
-\|H\|_F^2-\|J\|_F^2-\operatorname{rank}H-c^2 b .
$$

To prove it let $V$ be the positive spectral space of $J$, $Z$ the projection of $\operatorname{im}H$ onto $V^\perp$, and $M=cP_V+P_Z$. Then $\|M\|_F^2\le c^2b+\operatorname{rank}H$. Since $\operatorname{im}H\subseteq V+Z$, $\operatorname{tr}(HM)\ge\operatorname{tr}H$. The positive part of $J$ sees exactly $c$, while its negative part sees at most $c$, giving $\operatorname{tr}(JM)\ge c\operatorname{tr}J$. Expand $\|H+J-M\|_F^2\ge0$ to obtain

$$
2\operatorname{tr}H+2c\operatorname{tr}J-\|H+J\|_F^2
\le \operatorname{rank}H+c^2b .
$$

Rearranging proves the cross bound. Equality holds on disjoint supports $H=P_Z$, $J=cP_V$ with $\dim V=b$. If both matrices are orthogonal projectors, the gap is exactly $(c-1)^2\operatorname{rank}J+c^2(b-\operatorname{rank}J)+2\|HJ\|_F^2$, valid for any real $c$. Signed $J$ needs more care. For $H=2P$, $J=-2P$ with $P$ rank one, $b=0$ and $c=1/2$, the left side is 2 and the right side 1. Arbitrary rectangular edits satisfy the first polarisation bound. Replacing them by their covariance matrices would change the cross term.

### A nonlinearity changes the next input

Take $x=(1,-1)$, $U=\operatorname{span}(x)$ and $E=N$. The input $x$ is killed by $E$, yet $E\operatorname{ReLU}(x)=(1/2,1/2)$. The two coordinates of $\operatorname{SiLU}(x)$ sum to $\tanh(1/2)>0$, so the same obstruction applies. For LayerNorm use $U=\operatorname{span}(e_1)$ in two dimensions. With unit gain and zero bias, the centred vector $(1/2,-1/2)$ is divided by $\sqrt{1/4+\epsilon}$ and leaves $U$. Closure can hold for special spaces. For $W_{\rm out}\phi(W_{\rm in}x)$, killing the incoming edit on $U$ preserves preactivations exactly. The output edit must then kill the span of $\phi(W_{\rm in}U)$ for pointwise equality. In a stack use the actual reachable spans at each edited layer, including residuals and biases. This suffices by induction and is necessary at each linear output whose equality is required. An unchanged preactivation alone gives no licence to reuse the old span downstream.


## 2. Which answers get a positive coefficient?

**Theorem 2.** In a group of size $m\ge2$ let $\mu=m^{-1}\sum_i r_i$, $a_i=r_i-\mu$, and $C=\{i:r_i\ge\tau\}$ with complement $W$. Then

$$
a_i>0\quad\Longleftrightarrow\quad
\sum_{j\ne i}(r_i-r_j)>0.
$$

This follows by multiplying by $m$. Positive standard deviation preserves the sign under division, and a constant group has zero centred weights (define the normalised weights to be zero there). With $k$ binary successes, failure receives $-k/m$. With counts $(n_0,n_\alpha,k)$ at $(0,\alpha,1)$, the middle tier receives $(\alpha n_0-(1-\alpha)k)/m$. If $\tau=1$ this rewards a wrong answer exactly when $\alpha n_0>(1-\alpha)k$. With an external baseline $b_i$ the boundary is simply $r_i>b_i$. A flipped subtraction is a different estimator. A signed example at size eight has $k$ penalties of $-1/2$ and all other rewards zero, so every zero receives $+k/16$ when present.

For **any** measured weights $a$ the nearest vector satisfying $z_C\ge0$, $z_W\le0$ is

$$
z_i=\mathbf1_{i\in C}\max(0,a_i)+\mathbf1_{i\in W}\min(0,a_i).
$$

Each coordinate solves its own squared-distance problem. For centred rewards this is nondecreasing in the focal reward holding the other rewards fixed, since the slope before clipping is $(m-1)/m$ and the threshold jump is nonnegative. The map preserves each full-credit coefficient for rewards in $[0,1]$. More generally it preserves the accepted coefficients iff every accepted reward meets the mean. An accepted reward at threshold $1/2$ in $(1/2,1)$ loses its negative coefficient. A minimum alone would delete positive successes as well. A miscalibrated threshold cannot certify factual correctness.

### Bias, variance and signal

With a uniform index in a fixed group, put $d=a-z$. We have $d_i z_i=0$, $\bar a=0$, $\bar z=-\bar d$, hence

$$
\operatorname{Var}(z)=\operatorname{Var}(a)-\overline{d^2}-\bar d^2 .
$$

A guarded vector is generally uncentred. Recentering $(-1/4,0)$ from rewards $(0,1/2)$ at threshold one makes the second entry positive. For fixed scores $g_i=\nabla\log p_i$ the change in the group gradient is exactly $-m^{-1}\sum_i d_i g_i$. Full credit incurs zero direct clipping bias, even sample by sample. Other scores can still change the expected gradient. In fact for independent on-policy samples with zero mean score, centering itself gives $\mathbb E[\overline{ag}]=(1-1/m)\mathbb E[rg]$ by expanding the double sum. The factor $m/(m-1)$ repairs this for binary rewards where guarding changes nothing. With partial credit, unbiasedness after that correction additionally requires $\mathbb E[\overline{dg}]=0$. There is no general zero-bias policy improvement.

For a random group gradient $X=\overline{ag}$ and removed gradient $D=\overline{dg}$ define $V(X)=\mathbb E\|X-\mathbb EX\|^2$. Then

$$
V(X-D)=V(X)+V(D)-2\mathbb E\langle X-\mathbb EX,D-\mathbb ED\rangle,\qquad
\mathrm{SNR}^2(X-D)=\frac{\|\mathbb EX-\mathbb ED\|^2}{V(X-D)}
$$

when the denominator is positive. This expansion retains dependence within the group. The scalar variance reduction alone does not order gradient signal-to-noise ratios.

**An exact slow-exploration regime.** Suppose a Bernoulli feature with probability $p$ opens a route to success. Off that route reward is zero. On it draw reward one with conditional probability $s$, otherwise $\alpha\in(0,1)$. Only the route logit is trained, with scores $-p$ off and $1-p$ on. For independent pairs, averaging the two weighted scores gives $1/4$ on a mixed zero/success pair, and $\alpha f/4$ on a mixed zero/partial pair, where $f=1$ for centering and $f=p$ for guarding. All other pairs give zero since same-route scores coincide and partial versus full credit already has the correct signs. Thus

$$
M_f=\frac{p(1-p)}2[s+(1-s)\alpha f],\qquad
T_f=\frac{p(1-p)}8[s+(1-s)\alpha^2 f^2]
$$

are the mean and second moment. Variance is $T_f-M_f^2$ and squared signal-to-noise is $M_f^2/(T_f-M_f^2)$ where defined. For $0<p<1$, the guarded mean is less than half the centred mean iff $s<(1-2p)\alpha(1-s)$. At $(p,s,\alpha)=(1/10,1/100,3/4)$ the ratio is $337/3010$. As $s\downarrow0$ the ratio tends to $p$. The first-order change in success probability is the mean times the common factor $sp(1-p)$ and step size. This example concerns the local exploration rate when partial credit carries information. The two methods coincide on binary rare successes. At fixed success probability $q$ both see a success-free group with probability $(1-q)^m$.


## 3. When a coefficient sign becomes a probability guarantee

**Theorem 3.** For step size $\eta>0$ set $h_i=g_iN$ and $K_{ji}=\langle h_j,h_i\rangle_F$. Write $g_i$ for the score of a sampled trajectory under the current parameters. Additional monitored answers may be included with zero coefficients. The proposed step

$$
Y=\eta\left(\sum_i z_i g_i\right)N
$$

always satisfies $YP=0$. Each monitored log-probability has directional derivative $\langle g_j,Y\rangle_F=\eta(Kz)_j$ by self-adjoint idempotence of right projection. Hence simultaneous pointwise protection and nonpositive wrong log-probability slopes hold **iff** $K_{W,:}z\le0$. A uniform guarantee over the entire sign cone is equivalent to $K_{W,W}\ge0$ and $K_{W,C}\le0$ entrywise on the variable columns. Sufficiency follows by signs and necessity by testing signed coordinate rays. This stronger quantifier need not be necessary for the subset of attainable reward tuples.

If logits are affine in the edited parameters, log-probability is concave along every line. Its second derivative is minus the softmax-weighted variance of logit slopes. For a fixed trajectory the sum of such conditional log-probabilities remains concave. A nonpositive derivative therefore guarantees no increase for **every** positive step on the ray, with the converse by differentiation at zero. When all wrong answers in a fixed finite support are monitored, total correct mass cannot decrease. With shared nonlinear features only the derivative test follows. Monitoring sampled answers alone says nothing about unsampled ones.

### Two failures and an exact repair

At a uniform three-action softmax use rewards $(0,3/4,1)$. The guarded vector is $(-7/12,0,5/12)$. Scores on one free coordinate $(-2,1/2,3/2)$ are realised by affine logits since they sum to zero. The update there is $43/24$ for $\eta=1$, so the partial answer has slope $43/48$ despite a zero coefficient. At displacement $2\log(11/10)$, putting $t=11/10$, its probability becomes $t/(t^{-4}+t+t^3)>1/3$. With scores $(-1,2,-1)$ even the correct answer declines with log-probability slope $-1/6$. Total wrong mass then rises.

For a guarantee independent of score alignment replace right projection by the nearest point in

$$
\mathcal C=\{Z: ZP=0,\ \langle h_j,Z\rangle_F\le0\ \text{for every monitored wrong }j\}.
$$

The rejected input block is orthogonal to every feasible step, so one can start from $Y$. This closed convex cone contains zero. Strict convexity and coercivity give a unique nearest point $Z$. A finite certificate is

$$
Z=Y-\sum_{j\in W}\lambda_j h_j,\qquad
\lambda_j\ge0,\qquad \langle h_j,Z\rangle_F\le0,\qquad
\lambda_j\langle h_j,Z\rangle_F=0.
$$

For any feasible $X$, $\langle Y-Z,X-Z\rangle_F\le0$ proves optimality by expanding the squared distance. Conversely the residual must be a nonnegative combination of tight normals. Otherwise separation from their finitely generated closed cone gives a feasible infinitesimal direction with positive inner product against the residual, decreasing distance. Eliminate dependent generators along a linear dependence until a coefficient vanishes and repeat. Thus an independent active subset suffices, and solving its Gram system is exact for rational inputs. The small oracle enumerates such subsets. This is exponential in the number of monitored answers. Complementarity gives $\|Y\|_F^2=\|Z\|_F^2+\|Y-Z\|_F^2$. Every feasible direction is indifferent to the rejected input block, but extra sign constraints can consume the entire remaining step.

In the first scalar example the opposing normals force zero. Give the three actions another free coordinate with scores $(-1,0,1)$. The proposed free step becomes $(43/24,1)$ and the multiplier $43/12$ on the partial answer removes precisely the first component. The repaired slopes $(-1,0,1)$ give simultaneous protection, with a useful correct direction. These are gradients of one affine softmax with protected input columns set aside. The repair is an additional constraint. It was **not** used in the three policy benchmark arms.
