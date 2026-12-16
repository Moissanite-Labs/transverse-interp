# When does a weight edit survive composition?

Suppose I have removed every change an edit makes on a particular input. Can I save the edit in four bits, add it to another edit which obeys the same restriction and reuse the resulting block? Each of those verbs introduces a different question. Addition preserves a linear constraint. Rounding can undo it. Repetition can expose a direction which the original input never tested.

**N0** denotes the choices, familiar identities and controls used here. **N1** denotes a deduction or a reproducible observation conditional on those choices. These are local labels. The general arguments below are hand proofs. The rational computations check finite instances.

## Which changes interact? (N0)

Write $D_i=\Delta W_i$, $D=\sum_i\alpha_i D_i$, $G=G_b$ and $L=L_{ws}$. Both metrics are symmetric positive semidefinite. Against the same base $W_0$ the difference on input $x$ is $Dx$. For an uncentred second moment $G$ the mean squared change is

$$
\mathbb E[(Dx)^\top L(Dx)]
=\operatorname{tr}(LDGD^\top)
=\alpha^\top M\alpha,\qquad
M_{ij}=\operatorname{tr}(LD_iGD_j^\top).
$$

Expansion gives the last equality. The first equality uses linearity in $xx^\top$. Thus $M$ is positive semidefinite, also for an arbitrary PSD $G$ by decomposing it into positive multiples of outer products. Use the associated seminorm and inner product below. If $D_i=A_i B_i^\top$, cyclically moving the factors gives
$\operatorname{tr}[(A_j^\top L A_i)(B_i^\top G B_j)]$. Only small cross products of the factors enter. Neither the stored rank nor the signs of individual entries determine their trace.

For example the three pairs of columns $((1,2),(1,-1)),((2,-1),(2,1)),((1,1),(0,1))$ with
$L=\left(\begin{smallmatrix}3&1\\1&2\end{smallmatrix}\right)$ and
$G=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ give

$$
M=\begin{pmatrix}30&5&-10\\5&140&20\\-10&20&14\end{pmatrix},
\qquad q(1,-2,1/2)=1047/2.
$$

### How close to additive? (N1)

Take unit energies, discarding null directions. Otherwise normalise the Gram and absorb the lengths into the coefficients. A rational test for coherence at most $\varepsilon$ is $M_{ij}^2\le\varepsilon^2 M_{ii}M_{jj}$ before normalisation. For the unit Gram,

$$
|q(\alpha)-\|\alpha\|_2^2|
\le 2\varepsilon\sum_{i<j}|\alpha_i\alpha_j|
\le (k - 1)\varepsilon\|\alpha\|_2^2.
$$

The last inequality counts each square $k - 1$ times. Write $d=(k - 1)\varepsilon$. Rayleigh quotients lie in $[1-d,1+d]$, so $\kappa_2(M)\le(1+d)/(1-d)$ **only for $d<1$**. Constant off-diagonals $+\varepsilon$ and $-\varepsilon$ attain the respective endpoints on the ones vector. At $\varepsilon=1/(k - 1)$ the negative example is singular. Each example is realisable with row edits equal to the coordinate rows and $G=M$. Orthogonal edits add exactly and have condition number one.

For two edits the sum and difference give eigenvalues $1\pm c$ for signed cosine $c$. Hence $\kappa=(1+|c|)/(1-|c|)$ for $|c|<1$. Squaring the positive sides of the comparison with $\sqrt 2$ reduces equality to $u^2-6u+1=0$ for $u=|c|$. The root in $[0,1)$ is $3-2\sqrt2=(\sqrt2-1)/(\sqrt2+1)$. The verifier works with the two rational coefficients of $1,\sqrt2$ and checks the interval. The irrational cut need never be rounded.

## What gain has the anchor cost? (N1)

For full column rank $U$ demand $XU=0$. Minimise $\|X-D\|_{L,G}^2$. Equivalently maximise the target gain $2\langle X,D\rangle_{L,G}-\|X\|_{L,G}^2$, whose unconstrained maximum is $\|D\|_{L,G}^2$. If $G$ is positive definite the answer is

$$
X_* = D\left[I-U(U^\top G^{-1}U)^{-1}U^\top G^{-1}\right].
$$

Multiplication by $U$ gives zero. For every feasible $H$, $(D-X_*)GH^\top=0$ because $U^\top H^\top=0$. Expanding the square now gives the minimum and the excess $\|X-X_*\|_{L,G}^2$. Uniqueness holds in the metric quotient. The inverse occurs because $U$ consists of **inputs** and the fitted rows are linear functionals on inputs.

To see exactly which gain is lost, order an orthonormal input basis as free, protected. Write the metric in that basis as $\left(\begin{smallmatrix}A&B\\B^\top&C\end{smallmatrix}\right)$. For a column of residual coefficients $(x,y)$ of a transposed row, $y$ is fixed by the guard. Complete the square,

$$
q(x,y)=\|x+A^{-1}By\|_A^2+y^\top(C-B^\top A^{-1}B)y.
$$

Sum over output rows after weighting by $L$, or pair the residuals of rows $i,j$ with weights $L_{ij}$ by polarisation. The Schur term is the unavoidable loss of gain from imposing the guard. **Freezing** the remaining entries, as Euclidean projection does with $x=0$, forgoes a further $\|A^{-1}By\|_A^2$. Equivalently, in a quadratic target problem at fixed $y$ this is precisely the gain lost by ruling out the compensating step. Confusing these two losses would predict zero cost for guarding an independent but useful direction. For singular $A$, PSD forces $B^\top\ker A=0$ by varying a null component with either sign. A range solve therefore suffices. Ridge $G+a I$ changes the objective.

Euclidean projection uses $D[I-U(U^\top U)^{-1}U^\top]$. To guard output directions $V$ as well, require $V^\top L X=0$. Multiplying $X_*$ on the left by $P=I-V(V^\top L V)^{-1}V^\top L$ gives the two-sided optimum when that inverse exists. It still kills $U$. The discarded component is $L$-orthogonal to every feasible output, so the extra loss is $\|(I-P)X_*\|_{L,G}^2$. For Euclidean metrics and equal input and output guards this reduces to projecting both sides by the same orthogonal complement. A triangular edit preserving the span of $U$ can still move each input within it.

With the preceding $L$, take

$$
D=\begin{pmatrix}1&2&-1\\-2&1&3\end{pmatrix},\quad
G=\begin{pmatrix}2&1&1\\1&3&1\\1&1&2\end{pmatrix},\quad
U=e_1,\quad V=e_2.
$$

Here $A^{-1}B=(1,2)^\top/5$. The right fit has rows $(0,11/5,-3/5)$ and $(0,3/5,11/5)$. The two-sided fit replaces the second row by minus half the first. Right, Euclidean and two-sided losses are $49/5,14,109/2$. The frozen gap is $21/5$. All three preserve the anchor exactly. For $m$ outputs and $s$ independent input anchors, the right constraint leaves $m(n-s)$ parameters and rank at most $\min(m,n-s)$. Another $t$ independent output constraints per free column leave $(m-t)(n-s)$ parameters. Right multiplication cannot raise the rank of a proposal.

## A small coefficient with a large vote against it (N1)

Fix $G=\operatorname{diag}(1024,1)$, $L=1$, target $(1/16,0)$ and anchor $e_2$. Thus the loss of $(x,y)$ is $(32x-2)^2+y^2$. Use the following TIES rule. Trim each row to its largest magnitude, elect the sign of the surviving sum and average only agreeing nonzero entries. A zero ballot returns zero.

* For $(1/8,1)$ and $(-1/16,0)$ the raw mean is $(1/32,1/2)$. Trimming removes the larger positive vote in the first coordinate. The election gives $(-1/16,1)$. The loss is **17**, against **5/4** for the mean and **1** for the metric projection of the mean. Two rows and two coordinates suffice. A one-coordinate row cannot hide a larger vote behind another coordinate.
* Even without trimming, $(1/16,1)$ and $(-1/8,-1)$ elect a negative first entry against the target. The losses are $36,9,9$. With an untrimmed signed sum its sign must agree with the raw sum whenever nonzero.
* A strict headcount majority between two opposing signs is impossible. For the minimal strict majority use first entries $(5,-2,-2)/16$ with second entries zero. The mean is positive. Headcount elects $-1/8$, giving losses $36,16/9,16/9$. This distinguishes counting from voting by total mass.

For DARE let $H_i=\alpha_iD_i$ and multiply **each** entry independently by $m/(1-p)$ with $m$ Bernoulli of mean $1-p$, $0\le p<1$. The multiplier has mean one and variance $p/(1-p)$. Centre the noise and expand against any fixed target $R$. Cross terms between distinct masks vanish. A matrix unit in position $a,b$ has squared energy $L_{aa}G_{bb}$. Therefore

$$
\mathbb E\|\widehat D-R\|_{L,G}^2
=\|D-R\|_{L,G}^2+
\frac p{1-p}\sum_{i,a,b} L_{aa}G_{bb}(H_i)_{ab}^2.
$$

This is an additive penalty, strictly positive for $p>0$ and positive diagonal energy. With a scalar unit edit, zero target and $p=1/3$, risk goes from $1$ to $3/2$. With the first two factor pairs above, both coefficients one, all 256 masks give mean edit $D$, diagonal energy 184 and risk $180+92=272$. A mask shared across a whole factor or reused across edits retains additional covariances.

## Which sum gets rounded? (N0 convention, N1 bounds)

Each edit is one dense block, with its coefficient already applied. For range $s=\|X\|_{\max}$ (largest absolute entry), round each $X_{ab}/s$ to a nearest signed level, taking midpoint ties towards zero, then multiply by $s$. Map a zero block to zero. Scales stay exact. Symmetric INT uses $0,\ldots,m$ divided by $m=2^{b-1}-1$ and their negatives. The most negative two's complement code is unused. FP4 E2M1 uses magnitudes $0,1/2,1,3/2,2,3,4,6$ divided by 6, equivalently the integer list $0,1,2,3,4,6,8,12$ divided by 12.

| Format | First positive midpoint $t$ | Half the largest gap $h$ |
|---|---:|---:|
| INT2 | 1/2 | 1/2 |
| INT3 | 1/6 | 1/6 |
| INT4 | 1/14 | 1/14 |
| FP4 E2M1 | 1/24 | 1/6 |

Let $s_i=\|H_i\|_{\max}$, $S=\sum_i s_i>0$, $D=\sum_i H_i$, and $r=\|D\|_{\max}/S$. Small $r$ means strong cancellation. Write $I=\sum_i Q(H_i)$, $F=Q(D)$, $E_i=I-D$, $E_f=F-D$ and $\mathcal C=F-I$. Each cell has error at most half the largest gap times its scale. Thus

$$
\|E_i\|_{\max}\le h S,\qquad
\|E_f\|_{\max}\le h r S,\qquad
\|\mathcal C\|_{\max}\le h(1+r)S .
$$

For equal ranges $s$, $S=ks$. Relative to the surviving peak the first two envelopes are $h/r$ and $h$ for $r>0$. These are worst cases, not a bound on the ratio of realised errors, either of which can vanish.

### Sharpness and cancellation

The **two error bounds** are sharp suprema for any fixed $0<r\le1$ and $k\ge2$ when ranges may vary. For equal ranges the same construction works for every even $k$. Use four coordinates, a positive midpoint $a$ of a widest gap and $0<d<\min(h,r)$. Give signs $\sigma_i=\pm1$ total range $S/2$ on each side and set

$$
H_i=s_i(\sigma_i,\ r,\ \sigma_i a-d,\ ra).
$$

Each peak is $s_i$. The sum is $S(0,r,-d,ra)$, so the last coordinate attains fused error $hrS$. At the third coordinate all rounding errors have the same sign and magnitude $(h-d)s_i$. Let $d$ decrease to zero through rationals. Splitting a summand into positive multiples preserves the witness. At $r=1$ the common last coordinate alone attains both bounds. With one edit $r=1$ and the two routes coincide.

At $r=0$ the fused error vanishes. For a pair $H_2=-H_1$ oddness forces separate error zero too. From three summands on, separate error can still approach $hS$. Normalise $S=1$. Give two positive signs weight $(1+d/a)/4$ each and one negative sign $(1-d/a)/2$. Their entries $s_i(\sigma_i a-d)$ sum to zero exactly. To realise every scale append one column per index $j$, with $s_j$ in row $j$ and $-s_i s_j/(1-s_j)$ elsewhere. These columns sum to zero and respect the peaks since $s_j\le1/2$. These are rows of the construction indexed by adapter, so each individual edit can have rank one.

### A sharper commutator for aligned peaks

The triangle bound on $\mathcal C$ need not be sharp. For equal ranges $s$ and $r=1$ the exact maximum over blocks with at least two entries, for **all four** formats, is

$$
\max\|\mathcal C\|_{\max}=2hs(k - 1).
$$

Keep a common peak and measure the other entry in integer code units. Let $x_i$ be that entry, $z_i$ its nearest code and $c$ the code of the average input. We need the maximum of $kc-\sum_i z_i$ by oddness. For unit spacing it is an integer at most $k$. Equality would require every input to round down by $1/2$ and the average to round up by $1/2$. The first condition forces all inputs positive and excludes the second. Use $k - 1$ copies of the top midpoint and one top code for equality at $k - 1$.

For FP4 in twelfths the largest gap is 4. A positive discrepancy needs a predecessor of $c$. If that gap is at most 2 the discrepancy is at most $3k$ by adding $2k$ separate and $k$ fused units. This suffices for $k\ge4$. If $c=-8$, at least one $z_i$ exceeds $-12$ or the average would be below $-10$. That saves four units. If $c=12$, the sum of inputs exceeds $10k$. At least one code equals 12. Each such input contributes at most 2 above 10. Each other input is at most $z_i+2$ and falls short of 10 by at least $8-z_i$. With one top code all others must equal 8 since the next deficit is 2. With $m\ge2$ top codes, total deficit below code 8 is strictly less than $2m$, hence $\sum_i z_i>8k+2m$. Either way the discrepancy is at most $4(k - 1)$. Taking $k - 1$ copies of 10 and one 12 attains it.

For completeness the small cases use an exact finite recurrence. For each sum of codes $p$, retain the supremum $H_j(p)$ of twice the input sum for $j$ inputs and one bit for attainment. Start at $(p,H)=(0,0)$ closed. For each code $z$ with successor $z'$ (itself at the top), update

$$
H_{j+1}(p+z)=\max\{H_j(p)+z+z'\}
$$

over incoming transitions. The new endpoint belongs if any maximising path had a closed endpoint and $z\ge0$. This follows by adding the upper endpoints of the cells. A fused code at least $c$ with predecessor $l$ is possible iff $H_k(p)>k(l+c)$ or equality holds with a closed endpoint and $c\le0$. Maximise $kc-p$ over these choices. For $k=2,3$ the maxima in twelfths are $4,8$. [The verifier](verify.py) runs this recurrence through 16 on every grid. It uses cell endpoints, so arbitrarily small displacements around a tie are covered.

### Strict reversals and a decision rule

For any quadratic metric and fixed target $R$, subtracting the two losses gives

$$
\|F-R\|^2-\|I-R\|^2
=2\langle I-R,\mathcal C\rangle+\|\mathcal C\|^2 .
$$

A positive value favours independent storage, a negative one favours fusion. This is necessary and sufficient, including for singular metrics. In the following minimal two-entry examples use target $D$ and positive definite metrics.

* Take $(1,0),(0,u)$ for $0<u\le t$. Separate storage is exact. The fused scale drops $u$ and $\mathcal C=(0,-u)$. Use $u=1/32$ across all four formats.
* Take $(1,u),(u,1)$ in the same interval. Both small entries disappear separately. The fused result is exact because both entries are peaks. Now $\mathcal C=(u,u)$. Reversing the tie rule at $u=t$ reverses this signed commutator while preserving its norm.
* Use an even number $k$ of alternating $(1,u),(-1,u)$. Separate storage gives zero. Fusion preserves $(0,ku)$. For $u=t$ the absolute error grows as $kt$ while the surviving signal has relative error one under separate storage. Conversely, identical aligned edits can round coherently by either route because this quantiser is positively homogeneous.

A single-entry block is always exact under peak scaling. A single edit has only one route. These size claims depend on the scale convention. Storing the factors individually, clipping the range, rounding scale metadata or requiring the same total storage can change the comparison.

### What does lossless accumulation cost? (N1)

For $k$ products $A_iB_i^\top$ let $r_i$ be the inner dimensions and align product quanta $2^{-f_i}$ to $2^{-F}$ where $F=\max_i f_i$. Include any exact power-of-two coefficient in the exponent. Each scalar product term shifts left by $d_i=F-f_i$. Set $H=\sum_i r_i2^{d_i}$. For uniform full two's complement operand widths $b,f$ **including signs**, the largest positive aligned sum is

$$
P=2^{b-1}2^{f-1} H,\qquad
w=1+\operatorname{bitlength}(P)
=b+f+\lfloor\log_2 H\rfloor .
$$

Both minima multiplied attain each positive peak simultaneously in one output entry. Every partial sum has magnitude at most $P$. Strict positive headroom $2^{w-1}>P$ proves sufficiency and necessity. Thus the exact carry count $g$ in $b+f+g$ is $\lfloor\log_2 H\rfloor$ for these unrestricted signed products. The familiar $\lceil\log_2 H\rceil$ is safe and can spend one extra bit. With equal ranks and no shifts, $H=kr$. For symmetric codes replace the two peaks by $2^{b-1}-1,2^{f-1}-1$ and recompute $w$. More generally if the magnitude bounds are $a_i,b_i$ and simultaneously attainable with a positive product, use $P=\sum_i r_i a_i b_i2^{d_i}$. For zero peak use one sign bit. Non-dyadic scales need a common denominator or separate arithmetic.

Two terms at shift zero and one at shift three give $H=10$. Full 3 by 4 bit factors need ten bits for 320. Symmetric factors need nine for 210. The verifier enumerates attainable sums. This is exact composition of the **stored** factors up to the final rescale. It cannot restore the original factors.

## What does a tied block do to the same error? (N1)

Here $T$ in a superscript is a power, and $\top$ denotes transpose. For $h_{t+1}=Wh_t$ and a single reused edit $E$, distribute the ordered product. Choosing $m$ insertions leaves $T-m$ copies of $W$ in $m+1$ gaps, giving exactly

$$
(W+E)^T-W^T
=\sum_{m=1}^T\ \sum_{j_0+\cdots+j_m=T-m}
 W^{j_0}E W^{j_1}\cdots E W^{j_m}
=\sum_{j=0}^{T-1}(W+E)^j E W^{T-1-j}.
$$

The last expression telescopes. The part homogeneous of degree one is the discrete Fréchet derivative
$D_T(W)[E]=\sum_{j=0}^{T-1}W^j E W^{T-1-j}$. In any submultiplicative operator norm the remainder is bounded by $\sum_{m=2}^T\binom Tm\|W\|^{T-m}\|E\|^m$ by counting words. Shifting the index once yields the Sylvester identity

$$
W D_T-D_T W=W^T E-E W^T.
$$

This equation alone cannot determine the component commuting with $W$. If $[W,E]=0$, $D_T=T W^{T-1}E$ and the full series becomes the ordinary binomial expansion. For diagonal $W$, entry $a,b$ instead gets multiplier $(\lambda_a^T-\lambda_b^T)/(\lambda_a-\lambda_b)$ for distinct eigenvalues by geometric summation. At $W=\operatorname{diag}(1/2,-1/2)$ an off-diagonal edit disappears to first order at even depths. Noncommutation alone does not imply growth.

### The Jordan corner

Put $W=\lambda I+N$, $N=s e_{12}$ and $N^2=0$. In the derivative choose the positions of $E$ and at most one $N$ on either side. The order is fixed for each word, giving

$$
D_T=T\lambda^{T-1}E+
\binom T2\lambda^{T-2}(NE+EN)+
\binom T3\lambda^{T-3}NEN .
$$

Omit terms of order greater than $T$. For $E=c e_{21}$ the last two matrix factors are $csI$ and $cs^2 e_{12}$. Thus when $\lambda=1$ the new diagonal is quadratic and the opposite corner cubic at first order. At $|\lambda|<1$ the powers of $\lambda$ eventually suppress these polynomials. For the full change let $J=N+E$. Since $J^2=scI$, the even powers give $(sc)^j I$ and the odd powers $(sc)^j J$. Expand $(\lambda I+J)^T$ and subtract $\lambda^TI+T\lambda^{T-1}N$. The certificate uses $s=2,c=1/8,\lambda=1$, where the perturbed eigenvalues are $3/2,1/2$. This finite edit eventually grows exponentially. Extrapolating the cubic term indefinitely would miss that.

For composition at first order replace each $D_i$ in the original Gram by $D_T(W)[D_i]$. For example $e_{21}$ and $e_{12}$ have zero Frobenius cross term at one step. With $\lambda=1,s=2$ their new cross term is $4T\binom T3$. A one-step guard on $e_2$ for $e_{21}$ also fails at two steps because $We_2$ has acquired an $e_1$ component. Killing the whole span of $U,WU,\ldots,W^{T-1}U$ suffices for **exact** preservation by the telescoping formula.

The first-order difference of the two storage paths is $D_T(W)[\mathcal C]$. Their exact difference is $\sum_{j=0}^{T-1}(W+F)^j\mathcal C(W+I)^{T-1-j}$, where $I$ here denotes the independent sum. Place the two entries of the range-gap witness in positions $11,21$ and scale both proposals by a small positive factor. The lost entry is precisely a lower-corner perturbation. A small one-step rounding error can consequently enter the cubic term.

### Which radius is safe?

There are three different questions.

1. **One-step contraction.** For $\|W\|_2<1$ the largest open ball guaranteeing $\|W+E\|_2<1$ has radius $1-\|W\|_2$. The triangle inequality suffices. A rank-one perturbation along top singular vectors attains equality. Normality is unnecessary. For normal $W$ this is also the exact radius to loss of spectral stability since $\rho(W)=\|W\|_2$ and scaling $W$ to the boundary attains it (use the identity at zero).
2. **A specified lower-corner edit.** Take $0\le\lambda<1$, $\delta=1-\lambda$ and $s>0$. For $c>0$, conjugating $W+c e_{21}$ by $\operatorname{diag}(\sqrt{c/s},1)$ gives equal off-diagonals $\sqrt{sc}$. It is contractive in that scaled norm exactly when $c<\delta^2/s$. Equality puts an eigenvalue at one. This is also the largest open interval in $|c|$ guaranteed stable, since $\lambda+\sqrt{s|c|}$ bounds both eigenvalue moduli. For $c=0$, scaling the upper shear sufficiently small gives contraction.
3. **Arbitrary edits and long-run stability.** The exact unstructured spectral-norm radius to $\rho(W+E)\ge1$ for this real Jordan block is
   $$r_*=\frac{\sqrt{s^2+4\delta^2}-s}{2},\qquad r_*(s+r_*)=\delta^2.$$
   Indeed, if $z$ is an eigenvalue with $|z|\ge1$, then $\|E\|_2\ge\sigma_{\min}(zI-W)$ by applying both sides to its unit eigenvector. Multiplying out the two by two Gram gives trace $2|z-\lambda|^2+s^2$ and determinant $|z-\lambda|^4$. The smaller singular value is $(\sqrt{s^2+4|z-\lambda|^2}-s)/2$, minimised at $z=1$. Conversely take a real unit minimising vector $v$ there and $E=(I-W)vv^\top$. This creates a unit eigenvalue at precisely that norm. Below the radius, stability implies contraction in a suitable weighted norm for each fixed perturbed matrix $B$. Indeed $P=\sum_{t\ge0}(B^t)^\top B^t$ converges by geometric decay times a polynomial in Jordan form, and $B^\top P B=P-I$.

For a rational comparison with $r_*$ test $e(e+s)<\delta^2$ for $e\ge0$. At $\lambda=1/2,s=15/8$ the normal base without shear has radius $1/2$. The corner threshold with shear is $2/15$, and the arbitrary-edit threshold is $1/8$. The latter has right and left singular vectors proportional to $(4,1)$ and $(1,4)$. This sheared base already has Euclidean norm greater than one. A positive stability radius does not certify a decrease in Euclidean norm on every step.

## What survives a change of sample? (N1, synthetic)

The [plan](PLAN.md) fixes the comparison. Seeds 130001 through 130024 each draw a signed, permuted Walsh basis $u_0,\ldots,u_3$ with entries $\pm1/2$. Protect $u_0$. Choose the null guard uniformly among the other three columns, fit it exactly as for the true guard and score on the **true** anchor throughout. This matches dimension and coordinate magnitudes and deliberately avoids overlap. It samples a finite family of subspaces.

Each of the three proposals is $ab^\top/4$ with independent entries of $a$ uniform on $\{\pm1,\pm2,\pm3\}$ and of $b$ uniform on integers from $-5$ to 5. The reference for fidelity is their arithmetic mean $D$ (each stored contribution starts at $ab^\top/12$). Trim four of eight entries per proposal, retaining earlier row-major indices at equal magnitude, then apply the signed-sum rule. Each agreeing survivor contributes its original entry divided by the number agreeing. DARE uses one independent half-drop mask per proposal per seed and doubles survivors. Apply each fitted projection to each summand. Freeze all choices **before** comparing quantisation orders. This isolates storage of the contributions after the merge decisions. It leaves open how often voting on already quantised proposals changes a decision.

Draw four independent uniform integers $z,b,c,d$ from $-3$ through 3 per example. In basis coordinates the matched input is $(z+b+c/2,b,c,d)$. Fit the uncentred Gram on 12 examples and test on 64 fresh examples. The thin case substitutes $b+d/128$ for the fourth input throughout. The reversed case changes the first to $z-b-c/2$ at test time only. All cases use the same underlying draws. Thus 3,240 rows represent **24 paired seeds**. They are not independent trials. Every free block had positive pivots.

For stored edit $X$ and $L=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, use

$$
R(X)=\underbrace{\frac1{64}\sum_{\rm test}\|(X-D)x\|_L^2}_{\text{test}}
+4\underbrace{\|Xu_0\|_L^2}_{\text{drift}}.
$$

Fidelity to the proposed mean favours averaging by construction. The drift penalty allows a nonzero change on the anchor. A hard guard would reject any such row regardless of score. The quadratic objective says nothing about a downstream task whose desired edit differs from this mean.

### Matched mean score by storage route

| Operator | Exact | INT4 fused | INT4 separate | FP4 fused | FP4 separate |
|---|---:|---:|---:|---:|---:|
| Mean | 14.033565 | 13.978472 | 14.303999 | 14.968029 | 14.095359 |
| TIES | 269.429109 | 285.365119 | 271.461388 | 252.906912 | 258.286383 |
| DARE | 132.438430 | 130.360442 | 131.094947 | 137.193510 | 130.300081 |
| Euclidean | 29.485167 | 30.704325 | 30.031484 | 30.141361 | 30.881719 |
| Schur | 20.823174 | 20.174431 | 21.378760 | 21.913801 | 21.335093 |
| Ridge | 19.856371 | 19.323771 | 20.135234 | 21.161107 | 20.829866 |
| Null Euclidean | 28.566135 | 28.900730 | 29.106605 | 29.412706 | 28.463507 |
| Null Schur | 31.321849 | 31.269943 | 32.144141 | 31.468371 | 31.509861 |
| Null ridge | 30.467683 | 30.837239 | 30.856343 | 30.489962 | 31.124037 |

### Paired wins / ties / losses

Each cell counts lower / equal / higher exact score for the first operator. The first comparison uses full precision. The next two hold the operator fixed and compare fused with separate storage on matched inputs.

| Operator | Against mean | INT4 fused vs separate | FP4 fused vs separate |
|---|---:|---:|---:|
| Mean | 0/24/0 | 17/0/7 | 8/0/16 |
| TIES | 0/0/24 | 1/0/23 | 13/0/11 |
| DARE | 0/0/24 | 16/0/8 | 8/0/16 |
| Euclidean | 0/0/24 | 8/0/16 | 14/0/10 |
| Schur | 4/0/20 | 16/0/8 | 14/0/10 |
| Ridge | 4/0/20 | 16/0/8 | 13/0/11 |
| Null Euclidean | 0/0/24 | 13/0/11 | 10/0/14 |
| Null Schur | 3/0/21 | 15/0/9 | 14/0/10 |
| Null ridge | 3/0/21 | 12/0/12 | 16/0/8 |

For an actual tie between methods see seed 130015. Under matched fused INT4 the null Euclidean fit and mean both score $4789423/3612672$, giving 2/1/21 across seeds. Under matched FP4 the fused Schur fit wins 14 times yet has **higher** mean loss. Counting the direction alone discards the size of a loss.

| Storage | Matched Schur vs Euclidean | Matched Schur vs null Schur | Schur drift nonzero | Thin Schur vs ridge | Reversed Schur vs Euclidean |
|---|---:|---:|---:|---:|---:|
| Exact | 23/0/1 | 16/0/8 | 0 | 3/0/21 | 0/0/24 |
| INT4 fused | 23/0/1 | 16/0/8 | 10 | 2/0/22 | 2/0/22 |
| INT4 separate | 18/0/6 | 17/0/7 | 16 | 2/0/22 | 0/0/24 |
| FP4 fused | 21/0/3 | 19/0/5 | 20 | 1/0/23 | 0/0/24 |
| FP4 separate | 23/0/1 | 18/0/6 | 24 | 1/0/23 | 0/0/24 |

The drift column uses the 24 matched seeds. For INT4, fusion breaks the guard less often, yet average drift is **higher**, 0.016644 against 0.014511. All counts come from rational comparisons. The [summary](summary.json) rounds means to six places and preserves all pairings specified in the plan. The [rows](ablation.csv) preserve the fractions.

### Why the thin case matters

Replacing $d$ by $b+d/128$ is an invertible change among the free predictors. The unregularised fitted function on corresponding examples is therefore identical. In fact the Schur test score agrees seed by seed in exact arithmetic. Yet for equal innovation variance the population free covariance has condition number at least $2\cdot128^2$ by comparing the direction $b$ to the unit contrast of the second and fourth inputs. To reconstruct a term $\beta d$ the coefficients change by $-128\beta,+128\beta$. After rounding, those coefficients may dominate the scale for the whole edit.

The thin fused INT4 Schur score is **68.006216** against **17.488182** with ridge $1/8$. Thin separate FP4 gives **88.793635** against **18.354792**. The guard alone cannot diagnose this failure. On thin fused INT4 only six Schur fits drift, yet the test term alone averages 66.794878. The reversed case is different. Even in exact arithmetic Schur scores 82.267788 against 29.231035 for Euclidean. It learned a compensation with the wrong sign at test time.

## Why? From the observation to bedrock

BEDROCK_MARKER: YES

**Why does a zero move?** An anchor is a sum of signed contributions. The coefficients can still be large when the sum vanishes. Saving each one to a finite grid can move the sum off the constraint.

**Why does the order of addition matter?** An interval of inputs has one stored representative. Two individually subthreshold entries can cross a cell boundary together. Thus $Q(x+y)\ne Q(x)+Q(y)$ in general. The scale itself is another function of the sum.

**Why doesn't removing the bias suffice?** Squaring pairs each error with itself. Centring removes the linear term and independence removes cross terms. The diagonal variance remains. This Jensen gap is the price of the independent Bernoulli masks for a quadratic measurement.

**Why does a later use see a different edit?** The next input depends on the previous output. Ordered multiplication sends a perturbation through different directions before and after each insertion. In general $WE\ne EW$. In the Jordan example just three ordered positions suffice to carry a lower entry into the opposite corner.

**Why not protect every direction reached?** Every independent protected input removes a column of freedom. A rank budget limits what can still be expressed, and the metric decides how expensive that lost column was. If the reached inputs span the domain, exact pointwise preservation forces the edit to vanish. At the physical limit the stored bits distinguish finitely many states at a fixed scale. At the algebraic limit the nullspace, second moment and order of the products determine which distinctions matter.

## Unlock horizon

Could the guard be enforced in the stored integers? For a rational anchor, clear its denominators and solve the row constraint on integer codes, then measure the extra test error at a fixed byte budget including scale fields. A candidate that drifts even once fails the hard constraint. For tied use, enlarge the protected span one power at a time and compare its dimension with the retained gain and the cross-edit Gram of the derivatives. Stop when the rank budget leaves no feasible gain. Those tests would separate the price of exact storage from the price of preserving the whole trajectory. Neither question is settled by these dense synthetic blocks.
