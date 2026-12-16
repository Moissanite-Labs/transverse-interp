# What the linear calculation leaves out

## Where a symmetry stops

For the residual $h+\alpha\phi(Wh)$ with $\alpha\ne0$, an internally conjugated implementation preserves the nominal map on $S$ iff $G^\top\phi(WGx)=\phi(Wx)$ for every $x\in S$. If $WG=GW$ on $S$, this is equivariance on $WS$. A full change of basis before quantisation must transform the input, output, masks, anchor, affine gains and biases consistently. A sign flip already fails for ReLU on a positive scalar. It fails for SiLU since $\operatorname{SiLU}(x)+\operatorname{SiLU}(-x)=x\tanh(x/2)$ is positive for $x\ne0$. Both commute with permutations. In fact an orthogonal matrix commuting globally with ReLU has nonnegative columns by testing the basis, hence is a permutation by orthogonality. For SiLU, comparing the quadratic term $x^2/4$ at zero gives $(Gx)^{\odot2}=G(x^{\odot2})$ and testing the basis gives the same conclusion.

A block preserving $\operatorname{span}(1,-1)$ can therefore leave the span as soon as ReLU or SiLU is applied. The normalised squared leakage of ReLU on $(1,-1)$ relative to its **output** is $1/2$. Centring $(2,0)$ gives $(1,-1)$, outside the horizontal axis. Replacing a linear preactivation by an equal one on protected inputs preserves that step, but a second step needs protection of the activation image.

For a ReLU itinerary, set $D_t=\operatorname{diag}(1_{Wh_t>0})$ and use $I+\alpha D_t W$ on that branch. Zero preactivation has zero output under either mask. The corresponding quantised trajectory has its own masks. Testing each row sign on the propagated rational states gives necessary and sufficient consistency with the chosen convention. The product identities apply to the realised linear pieces. Replacing a changed mask by the nominal one discards a term $\alpha(\tilde D_t-D_t)W$. A sufficient strict margin test for preserving a nonzero mask coordinate is
$|(W x_t)_i|>|(W(y_t-x_t))_i|+|(\Delta_t y_t)_i|$.
With SiLU the exact scalar secant replaces a mask between two arguments, using the derivative at equality. This need not be a contraction. The derivative at 2 exceeds one. It is bounded in absolute value by $1+1/\mathrm e$ since $\sigma'(s)\le \exp(-|s|)$.

## Normalisation and the bypass

For unscaled RMS or centred RMS take $C=I$ or $I-\mathbf1\mathbf1^\top/d$ respectively, $u=Cx$, $s^2=\|u\|^2/d+\delta$, and $R(x)=u/s$. Along a nonzero centred input,

$$
DR_x=C/s-uu^\top/(d s^3).
$$

Thus the radial multiplier is $\delta/s^3$, the centred tangent multiplier is $1/s$ and a removed mean direction has multiplier zero. At $\delta=0$ the output radius is $\sqrt d$ and a positive radial change vanishes. Tangential distances can grow arbitrarily near zero. For $(1,\pm1)/8$ with RMS the separation grows eightfold. At positive floor the radius varies and the global Lipschitz bound is $1/\sqrt\delta$ by the derivative bound. RMS commutes with all orthogonal actions. Centred RMS with positive floor commutes exactly with orthogonal actions preserving the mean line, by differentiating at zero for necessity and commuting with $C$ for sufficiency. Learned gains and biases impose additional constraints.

In $h+\alpha f(R(h))$ a zero radial derivative of the branch leaves the identity bypass. For the anchored gated surrogate

$$
F_W(h)=(1-g-\eta)h+g\,\phi(a+c W R(h)),\qquad c=\mathrm{rms}(a),
$$

a sufficient contraction factor on a domain with normaliser Lipschitz constant $L_R$ is $q=|1-g-\eta|+g L_\phi c(\|W\|+\varepsilon)L_R$ for $g,c\ge0$. If $q<1$ on a common invariant domain then $\|y_T-x_T\|\le g L_\phi c\sqrt d\,\varepsilon(1-q^T)/(1-q)$ by splitting the two discrepancies at the same input and iterating. A derivative bound along a single path need not give this two-point bound on a nonconvex region. With a state-dependent gate the product rule adds the proposal displacement times the gate derivative. The CPU experiment uses a constant gate and does not certify global contraction for the normalised loops.

## Exact changes of attractor with continuous state

Take scalar floor-free RMS $R(h)=\operatorname{sign}(h)$ away from zero, with $R(0)=0$ by convention, gate $1/2$, anchor $b>0$ and magnitude $w\ge0$. A proposal $z=b\pm wR(h)$ is realised by the two-channel readout $\phi(z)-\phi(-z)=z$ for **either** ReLU or SiLU. Only the signed weight is rounded, with odd rounding and shared magnitude. No state rounding, floating equality or tolerance enters. These are deliberately constructed signed readouts. The one-sided ReLU proposal in the panel cannot in general implement the same orbit.

* For $h'=(h+b-wR(h))/2$, solve the two alternating branch equations. The positive and negative members must be $b+w/3$ and $b-w/3$. They are admissible iff $w>3b$. Their return multiplier is $1/4$, so the cycle attracts locally. At equality the second point touches the switching surface and zero maps to $b/2$. Absence of this alternating orbit says nothing about longer itineraries.
* For $h'=(h+b+wR(h))/2$, the fixed candidates are $b+w$ and $b-w$ with their respective signs. Both attract iff $w>b$. When $w<b$ every negative input crosses after finitely many iterates because the negative affine branch tends to a positive value, and all inputs then converge to the positive fixed point. Equality permits convergence to the boundary from below. A merger means loss of two distinct attracting limits under the parameter change. It need not give equality of finite states.

For any interior positive code $q$ with neighbours $l,r$, choose $a=q-(q-l)/3$ and $3b=(a+q)/2$. Then $a<3b<Q(a)=q$. For a merger take $a=q+(r-q)/3$ and $b=(a+q)/2$, giving $Q(a)<b<a$. These constructions work on each grid. In a separate sweep we hold $b=1/10$ fixed and test $w=k/4096$ for $0\le k\le2048$. The columns count threshold crossings in the two **different** maps.

| format | alternating cycle gained | lost | second fixed basin gained | merged |
|---|---:|---:|---:|---:|
| FP4 | 0 | 52 | 26 | 0 |
| FP8 | 13 | 0 | 9 | 0 |
| INT4 | 109 | 0 | 0 | 70 |
| INT3 | 77 | 0 | 25 | 0 |

No point lands exactly at either threshold. The verifier compares integer enumeration with an independent count. If code $k$ is the first above a threshold and $m$ the midpoint with its predecessor in input lattice units, the first stored crossing is $\lceil m\rceil$ plus one exactly at an integer midpoint with odd $k$. Subtract this index from the first raw crossing and split the positive and negative parts. These counts depend on scale, tie rule, anchor and readout. They do not estimate cycle frequencies in language models.
