# What survives a change of representation?

## 1. A bin, a line and a kink

Take a finite family $p_j=(a_j,b_j)$ and $f(x)=\max_j(a_jx+b_j)$ on the whole real line. The conjugate of the function with values $\min_{j:a_j=a}(-b_j)$ on its finite domain and $+\infty$ elsewhere is exactly $f$. Its biconjugate $f^*$ is the lower convex envelope of those costs. Indeed, at slope $a$ minimise $-\sum\lambda_j b_j$ over convex combinations with $\sum\lambda_j a_j=a$. Each such value majorises $ax-f(x)$ for every $x$, and a supporting line to the lower polygon attains equality. Outside the slope interval a ray gives $+\infty$. Flipping the vertical axis recovers the upper polygon of the scores. In valuation notation $\min_j(v_j-jx)=-\max_j(jx-v_j)$. The geometry transfers. Cancellation of tied terms in a valued field needs additional data.

A labelled term is essential precisely when deleting it changes $f$ somewhere. This means a **strict** maximum there and therefore on an open interval. Equivalently the direction $(x,1)$ exposes just that label. After keeping the greatest intercept per slope and recording its multiplicity, these are exactly the strict upper vertices with multiplicity one, including end vertices. Every such vertex has a nonempty open interval of exposing directions with positive last coordinate. A point inside an upper edge can tie at its supporting direction. An identical copy can tie throughout a cell. Both are individually deletable, so coalesce identical copies before pruning them as a set.

In increasing slope order the surviving lines switch at

$$
x_i=\frac{b_i-b_{i+1}}{a_{i+1}-a_i}.
$$

These numbers increase strictly, which gives the stack test in the verifier. Vertices encode regions. Edges encode breakpoints. For $(0,0),(2,-3)$ there is one switch at $3/2$ and two vertices.

The convex function is its left affine branch plus $\sum_i(a_{i+1}-a_i)(x-x_i)_+$. A positive jump corresponds to a hinge after grouping coincident knots. A raw hidden unit can be split or cancelled. For fixed squared-error reproduction levels $q_i$, minimising $(x-q_i)^2$ maximises $q_i x-q_i^2/2$. The step quantiser selects a slope of this potential, with a tie rule at midpoints. Its cells are exactly the assignment step of Lloyd–Max, irrespective of whether the centroids have converged. The discontinuous output itself cannot be a finite maximum of affine functions. The same convex representation applies to a continuous piecewise-linear output exactly when its slopes are nondecreasing.

### How far to the first deletion?

Give **each** slope and intercept an independent error of absolute value at most $\varepsilon$, in the displayed units. Suppose there is at least one rival. Write $C_j$ for the convex hull of the other points plus the downward vertical ray. A point belongs to $C_j$ precisely when its line is dominated everywhere. Separation from this closed set gives a positive score gap for some normal with nonnegative vertical component. A strictly separating horizontal normal can be tilted slightly upwards.

$$
\boxed{\displaystyle
\delta_j=\tfrac12\,\mathrm{dist}_\infty(p_j,C_j)
=\tfrac12\max\left(0,\sup_{x\in\mathbb R}
\frac{a_jx+b_j-\max_{i\ne j}(a_ix+b_i)}{1+|x|}\right).}
$$

For the first equality, if the perturbed point is dominated, write it as a convex combination of the moved rivals minus a vertical slack. Undo all movements and the discrepancy is at most $2\varepsilon$ per coordinate. Conversely take a closest $z\in C_j$, move $p_j$ by $(z-p_j)/2$ and all rivals by its negative. The same convex combination and slack now dominate the term. The threshold is attained for loss of strict exposure. Strict interior may require more than equality. A lone term has infinite radius.

For the second equality, a box of radius $r$ about $p_j$ meets $C_j$ iff no separating linear functional exists. The support cost of the box is $r\|u\|_1$, and only $u_2\ge0$ gives finite support on $C_j$. Normalising $u_2=1$ yields the quotient, with horizontal limits at infinity. On each side of zero between rival switches it is linear fractional and monotone or constant. Independently one can minimise $\max(|a_j-a|,b_j-b,0)$ on every rival segment, since the highest attainable point at any slope uses at most two rivals. This gives a rational witness including a common shift of all rivals. The verifier compares the two constructions and checks survival below the radius and loss at equality. An inactive label has radius zero.

With fixed slopes only, halve the vertical gap to the rival upper chain at $a_j$, or use infinity outside its slope range. For an interior nearest-level score the interpolated gap is $(q_j-q_{j-1})(q_{j+1}-q_j)/2$, so the intercept radius is the product of the two spacings divided by four. If levels themselves move and scores are recomputed, a cell disappears only at a level collision, at half the nearest spacing. For independently moved hinge thresholds the first coincident pair similarly costs half the gap. These are different perturbation models. The joint box radius certifies survival below the threshold. Specific rounding errors above it need not realise the adverse shift.

### A two-layer falsification

For $a,c>0$, $d>0$, the two-layer chain $\mathrm{ReLU}(c\,\mathrm{ReLU}(ax+b)+d)$ has two activation cells and two output branches. Its reduced tropical polynomial is $\max(d,acx+bc+d)$. The one-dimensional normalised mixed volume of its exponent interval is $ac$. Both branches are strict and the crossing transverse for every such choice. Even fixing support $\{0,4\}$ and varying the two intercepts generically gives two cells and width four. The latter counts root multiplicity in a different problem. The 36 cases in the certificate use $a,c\in\{1,2,3\}$, $b\in\{-2,1\}$, $d\in\{1,2\}$. In 28 cases the prediction fails. The duplicate constant at $d=0$ is a separate degenerate control. With $(a,b,c,d)=(2,1,2,-1)$ three activation cells already yield only two output branches.

An arbitrary ReLU expression admits a difference of convex piecewise-linear functions. Push affine combinations through pairs by exchanging positive and negative parts for negative weights, then use $(g-h)_+=\max(g,h)-h$. Integer slopes yield tropical rational functions as in [Zhang, Naitzat and Lim](https://proceedings.mlr.press/v80/zhang18i.html). For example $x_+-(x-1)_+$ has a downward jump in slope and $x_+-x_+$ erases a kink. A single upper hull cannot certify these outputs in general.

## 2. Which probe can tell three words apart?

Use digits $0,1,2$ for $-1,0,1$. For a triple $u,v,w$, let $a,b,c$ be the three inner products with the same coordinate vector $e_i$. Exactly one factor of magnitude two and two of magnitude one occur in the Vandermonde product when all three symbols differ. Otherwise a factor vanishes. Consequently

$$
R(u,v,w)=\tfrac14\sum_i [(u_i-v_i)(v_i-w_i)(w_i-u_i)]^2
$$

counts injective probes. The rule that takes the first such coordinate and routes by its three distinct inner products succeeds on **every** triple iff the book is trifferent. On that probe the minimum score spacing is one. Independent scalar score errors below $1/2$ preserve order and nearest-symbol decoding, and equality allows a tie. The router needs the triple or its precomputed witness. This does not provide a query-independent single-coordinate lookup for twenty labels.

The triples `000 012 021` and `000 012 102` have pair distances $(2,2,2)$ and the same Gram matrix with diagonal $(3,2,2)$ and upper off-diagonal $(0,0,1)$. Only the first separates. Their Gram determinant is nine, so the second has full rank despite failing the test. Exact ternary inputs may have zero rounding error. Perturb each row by a different offset smaller than a half and round back to produce different errors. Even a separating probe can have zero activation and zero gradient. No gradient or ordinary dot-product separation theorem follows.

### Capacity and sparsity

The digit shift is a bijection preserving the triple predicate in both directions. Thus the packing capacity for this router equals the classical $T(n)$. Direct checks of all triples in the eight books supply the lower bounds. For an upper bound, delete one symbol class in a column and puncture. Any triple left must separate elsewhere and if at least three survive no two can coincide. Each surviving size is at most $T(n-1)$ for $n\ge2$, hence $2T(n)\le3T(n-1)$. Starting at three this proves the first four values. The separate exhaustive search translates one word to zero, permutes the positions of a second word and relabels its nonzeros to one. It then intersects the allowable third-word sets for every chosen pair and exhausts increasing extensions.

For lengths five through eight we invoke the published finite upper bounds in [Sascha Kurz, Section 2 and Theorem 6](https://arxiv.org/pdf/2310.13563), including the earlier results credited there for five and six. Together these prove $(3,4,6,9,10,13,16,20)$. The [independent enumeration and witness data](https://github.com/Foundation-0/math0/blob/aaa2660c4de1bb671efa5d14ac55ea16801a2b9c/studies/trifference-t8-exact/THEOREMS_AND_PEEL.md) give the exclusions by lifting punctures. This verifier imports no search code and makes no claim of rerunning the large exclusions. Even a distance-one code can hold all $3^8=6561$ words. The recurrence gives $T(n)/3^n\le 2^{1-n}$. The symbol alphabet costs $\log_2 3$ bits per symbol under uniform independent coding, while twenty choices take five fixed index bits per eight coordinates plus the codebook.

For counts $(l_i,z_i,r_i)$ in column $i$ of an $M$-word book the zero fraction is $\sum z_i/(nM)$ and the column separates $l_i z_i r_i$ triples. Moving one count from a largest class to a smallest one increases their product if they differ by at least two and the third is positive. Thus near balance maximises single-column coverage for $M\ge3$. The sum counts incidences with repetition. At an optimum every class has size at least $M-T(n-1)$ by puncturing. The certificate lists all profiles through eight. Independent relabelling preserves the predicate and gives exact attainable minimum and maximum total zeros by summing column minima and maxima. At eight those extrema are 47 and 60 of 160. The supplied assignment gives 53. The best fixed probe reaches 294 of 1,140 triples and the eight probes together contribute 2,320 incidences.

The equal profile $(7,7,7)$ belongs to the **hypothetical** size 21 remaining after the unbalanced exclusions in the linked enumeration. It cannot be a column of twenty. For two such columns, deleting one class in each leaves $7+N_{ab}$ rows in six coordinates, so $N_{ab}\le6$ by $T(6)=13$. Enumerating the first four cells and completing the margins gives 606 tables in 25 orbits under row and column permutations and transposition. These necessary restrictions alone do not prove infeasibility.

## 3. What is being reflected?

### The compound inequality and a strict improvement

In the [source argument](https://github.com/Foundation-0/math0/blob/8b03e899436329a439f53b7044d08624fbbccdf6/studies/joint-1337-portfolio-unlocks/THEOREMS_AND_PEEL.md), $A$ is a nonnegative doubly stochastic matrix of order $n\ge3$, $J$ has all entries $1/n$, and $T=J-t(A-J)$ must be nonnegative with $0\le t\le1/2$. Write $P(A)$ for the matrix of two-by-two permanents indexed by unordered pairs. Let $V$ be the population variance of its combined row and column sums. With $R=\|A-J\|_F^2$, the bound we obtain is

$$
\boxed{\displaystyle
\|P(A)\|_2-\|P(T)\|_2\ \ge\
\frac{(1-t^2)R}{n(n-1)}+\frac{2247}{6400}V.}
$$

Here $\|\cdot\|_2$ denotes the largest singular value. We include the argument since the distinction between variance in this inequality and variance of a random activation changes the conclusion.

**Mean and remainder.** A row sum is $1-\langle A_i,A_j\rangle$, by excluding the repeated output index. The same calculation holds for columns. Their mean is $m=b+R/[n(n-1)]$ with $b=1-1/n$. Reflection scales deviations from $b$ by $t^2$, so $m_t=b+t^2(m-b)$ and $V_t=t^4V$. The average squared norms on the unit constant pair vector $f$ under $P(A)$ and its transpose is $m^2+V\le1$. Rationalising its square root gives $\|P(A)\|_2\ge m+V/(1+m)$.

Let $H=P(T)$, $Q=I-ff^\top$, and take any $\gamma\ge\|QHQ\|_2$ below $m_t$. The squared lengths of $QHf$ and $QH^\top f$ sum to $2t^4V$. Expand the bilinear form on two unit vectors with perpendicular component lengths $u,v$. The product of the constant components in absolute value is at most $1-(u^2+v^2)/2$. The perpendicular term is at most $\gamma(u^2+v^2)/2$. Completing squares in $u,v$ against the two mixed terms yields

$$
\|H\|_2\le m_t+\frac{t^4 V}{m_t-\gamma}.
$$

**Old coefficient.** The pair space embeds isometrically via $(e_i\otimes e_j+e_j\otimes e_i)/\sqrt2$. Compressing $T\otimes T$ gives $H$. On the symmetric tensor square perpendicular to $e\otimes e$ for the unit constant $e$, the mixed summand $e\odot e^\perp$ has norm bound $t$ and the pure perpendicular summand has bound $t^2$. This uses the contraction of doubly stochastic matrices by rowwise Jensen and column sums. Both summands are invariant. A unit vector $(e\otimes z+z\otimes e)/\sqrt2$ in the mixed summand has diagonal energy $2/n$. By duality the projection of any diagonal-free unit pair vector onto it has squared length at most $1-2/n$. The embedded $f^\perp$ is also orthogonal to $e\otimes e$. Weighted Cauchy–Schwarz thus permits $\gamma_0=((n-2)t+2t^2)/n$.

Now $m_t-\gamma_0\ge b/2\ge1/3$. For $C=1/(1+m)-t^4/(m_t-\gamma_0)$,

$$
\partial_m C=-(1+m)^{-2}+t^6/(m_t-\gamma_0)^2\le -7/64.
$$

At $m=1$ the denominator $b-((n-2)t+t^2)/n$ decreases with $t$. At $t=1/2$ this gives $C=1/2-n/[4(2n-1)]$. Its minimum is $7/20$ at three, and for $n\ge4$ it is at least $5/14$. Permutations attain the mean term with $V=0$. The relaxed minimum alone says nothing about sharpness for $V>0$.

**Near a permutation.** Only $n=3$ remains. If $m\le99/100$, integrating the derivative already gives $C\ge7/20+7/6400$. Otherwise $\sum_i(1-\|A_i\|^2)=6(1-m)<6/100$. Each row maximum is at least its sum of squares, hence exceeds one half. Those maxima lie in distinct columns. For the resulting permutation $\Pi$,

$$
\|A-\Pi\|_2\le\sum_{ij}|A_{ij}-\Pi_{ij}|\le12(1-m).
$$

Relabel columns to make $\Pi=I$, which preserves the perpendicular norm. For the reflected identity the diagonal entry is $c=(1-2t)/3$ and the other entry is $h=(1+t)/3$. Its pair matrix has diagonal $c^2+h^2$, off-diagonal $ch+h^2$ and perpendicular norm $ct\le1/24$. Telescoping the tensor product before compression changes that norm by at most $2t\|A-\Pi\|_2$, since both reflections are contractions. Consequently $\gamma=1/6$ suffices as $1/24+12/100<1/6$. This gives coefficient at least $1/2-(1/16)/(2/3-1/6)=3/8$. Combining the cases gives $2247/6400>7/20$. The optimal positive-variance coefficient remains undetermined.

For $t=1$, take $A=J+vv^\top/6$ with $v=(1,-1,0)$. The reflection swaps the first two columns, so the norm difference and mean gain vanish while $V=1/1458$. This is outside the parameter interval. The finite tests use rational Schur complements of $U^2 I-H^\top H$ to validate the norm upper bound $U$, including the improved case. No eigenvalue rounding enters.

### Diagonal signs and Walsh mixing

For an actual input vector $x$, even if already quantised, $D=\mathrm{diag}(\pm1)$ fixes every squared coordinate. Every block norm is deterministic conditional on $x$. For random $X$, even an input-dependent sign choice leaves the distribution of $\|X\|_2$ unchanged. Coordinate variance of the signed values has the exact optimum

$$
\min_D \operatorname{Var}_i((Dx)_i)=\frac{\|x\|_2^2}{d}-
\left(\frac{\|x\|_1}{d}\right)^2=\operatorname{Var}_i(|x_i|).
$$

The triangle inequality bounds the absolute mean and aligning all nonzero signs attains it. The sharp universal fraction of initial coordinate variance retained is zero by $(1,-1)\mapsto(1,1)$. The same example scaled by any positive $t$ works. A quantiser representing these inputs exactly has zero noise. There is no $t$ in the sign action corresponding to the compound reflection.

Let $S=\sum x_i^2$, $L=\sum x_i^4$ and $B(y)=\operatorname{Var}_i(y_i^2)$. For a normalised Walsh matrix $H_d$ at a power of two and independent fair signs,

$$
B(Dx)=L/d-S^2/d^2,\qquad
\mathbb E_D B(H_dDx)=2(S^2-L)/d^2.
$$

Each row fourth moment is $(3S^2-2L)/d^2$ since only even multiplicities survive, and orthogonality fixes the mean square. Mixing strictly improves expected dispersion iff $(d+2)L>3S^2$. A single spike becomes exactly flat. For flat nonzero magnitudes in dimension greater than one, expected dispersion increases. Neither transform changes the full norm. These statements concern energy across coordinates and do not prescribe a quantisation error.

## 4. A shortest word requires the whole state

A letter acts on every possible state by the same deterministic map. Breadth-first search starts with the full set and applies each letter to its image until a singleton is reached. The first such depth is minimal. Exhaustion without a singleton certifies impossibility. All results below charge one per letter.

* **Capped age.** Take states $0,\ldots,n-1$, idle and $i\mapsto\min(i+1,n-1)$. The last state stays fixed and zero needs $n-1$ advances. This is attained. The upper bound needs the advance action to be available repeatedly.
* **Swaps and one merge.** A connected undirected graph supplies one transposition per edge. The sole other letter maps $u$ to $w\ne u$ and fixes the rest. Write $d$ for graph distance. The [connected-swap formula](https://github.com/Foundation-0/math0/blob/91e66aebea6777118f3eb7cd59bfc5ba104e4258/studies/cerny-connected-swap-and-trifference-lp/DEPTH_TWO.md) gives

$$
r=n-1+\sum_x d(x,u)-d(w,u).
$$

For a direct lower bound, consider the sum of distances to $u$ over occupied states. A swap reduces it by at most one. A colliding merge leaves it unchanged and a noncolliding merge cannot reduce it. The final collision leaves just $w$, and there must be $n-1$ collisions. To attain the bound keep $w$ occupied between collisions. Merge when $u$ is occupied. Otherwise take a shortest path from $u$ to another occupied $x\ne w$. Move the first occupied site to the empty start along the path, then each later occupied site to its predecessor's vacated position. The gaps are empty and the cost telescopes to $d(x,u)$. All interior occupations are restored, even if one was $w$. Merge and repeat. Thus linear reset is equivalent to bounded average distance to the source across a family, since the subtracted distance is at most $n-1$. A centred star with adjacent merge costs $2n-3$. The path rooted at one end with adjacent merge costs $n(n+1)/2-2$. Connectivity alone allows quadratic cost.
* **Černý family.** Take cyclic increment $a$ and $b$ mapping $n-1$ to zero alone. The word $b(a^{n-1}b)^{n-2}$ synchronises. To see minimality, take preimages backwards from a singleton. Nonempty proper sets stay cyclic intervals until full coverage. Under $b^{-1}$ only membership of $n-1$ changes, becoming that of zero. Growth requires left endpoint zero and moves it to $n-1$. Shrinkage removes only the right endpoint. Each $a^{-1}$ shifts the left endpoint back one. At least $n-1$ growth letters and $n-1$ rotations between successive growths are necessary. This proves $(n-1)^2$ for this family. Its status as a universal upper bound for synchronising automata is the [Černý conjecture](https://mathworld.wolfram.com/CernyConjecture.html).

A permutation alphabet never merges. Even if age synchronises, appending a hidden invariant bit to the state prevents full reset. A controller label for an evicted entry may omit values still present elsewhere. For equal logits a two-value softmax update averaging the old scalar with zero is $x\mapsto x/2$. After every finite number of steps distinct starting values remain distinct. A finite alphabet of inputs alone supplies neither finite state nor synchronisation. No trained-loop forgetting time was measured.
