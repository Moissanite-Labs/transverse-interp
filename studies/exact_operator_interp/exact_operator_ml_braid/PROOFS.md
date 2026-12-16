# Three constraints on consolidation

## When does the best replay pressure leave a singular stored block?

Suppose $H=X^\top X$ has a positive mode. Decode $Xw+e$ by ridge regression at $a>0$. Take second moments $sI,vI$ and zero cross moment, with $s>0$ and centred replay error of uniform marginal width $2A2^{-b}$, $A>0$. Integration gives $v=A^2/(3\,4^b)$. The prediction error on mode $\lambda$ has mean square $\lambda(sa^2+v\lambda)/(\lambda+a)^2$ because the corresponding coordinate of $X^\top e$ has second moment $v\lambda$. Summing and subtracting at $a_*=v/s$ gives

$$
R(a)-R(a_*)=\sum_{\lambda>0}
\frac{s\lambda^2(a-a_*)^2}{(\lambda+a)^2(\lambda+a_*)}.
$$

This is strictly increasing to the right of the optimum. The decoder here is exact. We impose a separate storage constraint on its normal matrix. Solving the rounded system instead changes the objective. Independent noise added directly to weights before filtering has modal optimum $v\lambda/s$.

Consider a symmetric block with diagonal $c+d$ and off-diagonal $c-d$, $0<d\le c$, and nearest saturating storage $Q$ with ties to even rank. The eigenvalues are $2c,2d$. With $c$ a grid point and adjacent gaps $g_-,g_+$, the stored eigenvalues include zero exactly for $d<\min(g_-,g_+)/2$ or equality at even rank. This collapse is positive semidefinite. For precision $p$, binade $e$ and minimum normal exponent $L$, gradual underflow gives half-gap $2^{L-p}$ at or below the minimum normal, $2^{e-p-1}$ at higher powers of two and $2^{e-p}$ elsewhere. Integer spacing $\Delta$ gives $\Delta/2$. A missing successor has infinite gap.

For erosion $\epsilon\ge0$ require $Q(c+d+a)>Q(c-d)+\epsilon$. These are precisely the shifts giving strict positive definiteness after subtracting $\epsilon I$ from the stored matrix. If safe already, the ray starts at zero inclusive. Otherwise take the first rank $k$ whose value $q_k$ exceeds the right hand side. Absence means infeasibility. Monotonicity gives the infimum and its inclusion flag

$$
h=(q_{k-1}+q_k)/2-c-d,\qquad C=[k\text{ even}].
$$

In particular $h=g_+/2-d$ on an unshifted collapse with a successor and no erosion. The phase test is

$$
 A^2 > 3s4^b h\quad\text{or}\quad (A^2=3s4^b h\ \land\ C).
$$

For $h>0$ the critical real bit count is $\log_4(A^2/(3sh))$. Below it the optimum is safe. The excess at $\max(a_*,h)$ is the infimal cost. At an excluded endpoint there is no least continuous repair. For tick $\tau>0$ the first safe tick is $\tau\lceil h/\tau\rceil$ if included and $\tau(1+\lfloor h/\tau\rfloor)$ otherwise. If the optimum is unsafe this tick minimises risk on the tick grid. For a safe optimum between ticks compare its feasible neighbours by the same risk formula. Several independent blocks require the largest infimum with all active inclusion flags true for equality.

The format table in the certificate includes centre, offset, endpoint, inclusion and first tick index at $\tau=h/8$. The binary triples (precision, minimum exponent, largest finite magnitude) use gradual underflow, the finite E4M3 grid and saturation. Integer grids use unit scale. INT2 has one positive rank, hence only the initially safe or irreparable cases for these centred blocks. For E2M1 at $c=2,d=1/8$ the endpoint $3/8$ is excluded. At $s=1,A=1,b=2$ the unattained excess infimum is $738973/7376460$.

### Which peak moves the boundary?

Act on replay coordinates with a normalised Walsh matrix and diagonal signs, holding the Gram matrix fixed (left rotate the design as well). Treat the resulting peak as a calibrated width parameter for the noise model. With unnormalised Walsh rows $r_i$, the new squared peak is exactly $\max_i(r_i D x)^2/d$. Compare the numerator with $d\|x\|_\infty^2$ for shrinkage, equality or inflation. The real bit boundary shifts by $\log_4(A'^2/A^2)$ at fixed positive $h,s$. Rotating the stored Hessian instead requires recomputing the floor.

For independent uniform signs only even multiplicities survive in each fourth moment. Writing $S=\sum x_j^2,L=\sum x_j^4$, that moment is $(3S^2-2L)/d^2$. Orthogonality fixes the mean square at $S/d$. Expected spatial variance of squared coordinates is therefore $2(S^2-L)/d^2$, below its original value exactly when $(d+2)L>3S^2$. Variance does not determine a maximum. A single spike shrinks in amplitude by $\sqrt d$ for every sign choice. Constant magnitudes cannot shrink by the mean square bound. For four ones eight sign patterns double the peak and eight preserve it. Even $(3,1,1,1)$ can keep its peak. In the controlled E2M1 cell the critical squared peak is two. A smaller replay range can therefore destroy storage feasibility at the new optimum.

## The cost of keeping a winner

Take finitely many affine pieces with independent coefficient boxes. Include a bias by appending one to the input. At each query demand the original strict winning piece $i$. For rival $j$ the maximum adverse movement is

$$
B_{ij}(x;b)=\sum_k |x_k|(\delta_{ik}(b)+\delta_{jk}(b)).
$$

The triangle inequality gives the bound. Move the two rows to opposite corners according to the signs of $x$. Thus a strict gap greater than this quantity for every query and rival is necessary and sufficient for robustness to every allowed error. A single offending query suffices to disprove a universal guarantee, even if its adverse corner helps another query. If several pieces share the winning class, compare its maximum of lower scores to each rival class's maximum of upper scores instead. Independent boxes attain these endpoints simultaneously for that query. For an exact tie set, every top pair must have zero possible differential error and every outside inequality must remain strict. Deterministic tie breaking is a different specification.

For an exposed label somewhere on a scalar upper envelope, let $K_j$ be its closed slope/intercept box. It survives every perturbation iff

$$
K_j\cap\left(\operatorname{conv}\bigcup_{i\ne j} K_i+\{(0,t):t\le0\}\right)=\varnothing.
$$

An intersection gives a simultaneous deletion witness because contributions from one rival can be averaged within its convex box. Conversely strict separation gives a normal with nonnegative last coordinate (the downward ray), tiltable upwards if horizontal by compactness of the boxes. Normalise to $(x,1)$. The same input now exposes the label under all perturbations. For equal square radii this yields the strict test $r<\mathrm{dist}_\infty(p_j,\operatorname{conv}(\text{rivals})+\text{downward ray})/2$ by splitting the displacement equally. For unequal squares look for a common $x$ satisfying each gap $>(r_i+r_j)(1+|x|)$. On each half-line this is an interval intersection. A common maximum radius can overcharge the budget.

Let $\mathcal F$ be the chosen fixed-query inequalities, optionally intersected with these exposure tests. Given finite menus $D_i$, positive weights and cost $w\cdot b$, the exact threshold is

$$
T_{\min}^{\rm cert}=\min\{w\cdot b:b\in\prod_iD_i,\ \mathcal F(b)\},\qquad \min\varnothing=+\infty.
$$

To compute it, start with cost zero at zero load, infinity elsewhere. Extend group $i$ by each $b_i\in D_i$, adding its vector of box contributions and $w_i b_i$ to the cost. At identical loads keep the cheapest prefix. For line squares store pairwise radius sums and update a running maximum for the envelope comparator. Each future continuation has identical tests for identical states, proving the recurrence by induction. Minimise over accepted final states. Budget feasibility is exactly $T\ge T_{\min}^{\rm cert}$. State count can grow exponentially. A scalar distortion objective cannot discard a prefix on the strength of its MSE alone.

For lines $-x,1/8,x$, queries $\pm3/8$, weights $(4,3,2)$, radii $(3/2,1,1)_i2^{-b_i}$ and menu $1,2,3,4,6$, the respective minima for queries, queries plus exposure and queries plus the common envelope are 36, 40 and 54. Exposure alone allows a switch to move. For scores $(1,0)$ independent unit intercept errors permit reversal while any shared offset cancels. For $x_+-(x-1)_+$ the slope drops at one, violating convexity and invalidating a single upper hull. A finite list of margins gives no uniform protection arbitrarily near a moving switch.

Align unsigned $b$-bit terms by nonnegative shifts $d_i$, with $f=\max d_i$. The largest sum is $M=(2^b-1)\sum 2^{d_i}$, attained simultaneously. Its bit length is $b+f+g$, with $0\le g\le\lceil\log_2 k\rceil$ for $k$ terms by bounding the sum by $k2^f$. This suffices for every partial sum and preserves all winners of the exact coded scores. With two-bit terms and no shifts, $(4,4,3)$ becomes $(0,0,3)$ modulo four. Correct carries cannot recover information lost when forming the codes.

## The price of freezing a protected input

For an orthogonal projector $P$ write $N=I-P$. The nearest edit to $X$ with $EP=0$ is $XN$ by Frobenius orthogonality. Use a basis adapted to $P$ and a positive pivot $A$ in a symmetric positive semidefinite metric with blocks $A,B,B^\top,D$. Put $U=A^{-1}B$ and $S=D-B^\top U$. For a single row, written as a column,

$$
q(x,y)=y^\top S y+\|x+Uy\|_A^2.
$$

Expansion recovers $2x^\top By$. The unit triangular change of variables gives Haynsworth inertia additivity. The best free continuation is $x=-Uy$. Freezing $x=0$ costs exactly $\|Uy\|_A^2$ more. This is a forgone reduction with zero protected drift, or the protected energy if the free lift is taken. It vanishes for one edit iff $By=0$, for all edits in a subspace iff that subspace lies in the kernel, and universally iff $B=0$. Row costs add under the trace. For $A=1,B=(1,-1),D=9I$ the edits $(1,1)$ and $(1,-1)$ cost zero and four. Both respect the right mask. Disjoint supports alone give no curvature orthogonality.

For three possible ternary edits the number of injective coordinate probes is $\sum_i[(u_i-v_i)(v_i-w_i)(w_i-u_i)]^2/4$, since distinct symbols have differences of magnitudes one, one and two. If the triple is known, a precomputed separating coordinate identifies the unknown member in one read. Given $B$ its motion class can then be looked up. For just a binary class, a probe works iff distinct classes have disjoint images. Identifying the member is sufficient and can be excessive. No class information follows from the count alone. With $B=(1,-1)$ all three edits $0,\pm(1,1)$ have zero lift despite two separating coordinates. Changing the coupling to $(1,1)$ changes the classes without changing the count. Searching for a coordinate and computing the classes must be charged separately if they are not supplied.
