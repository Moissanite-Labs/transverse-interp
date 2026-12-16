"""Finite checks and two paired CPU experiments. Run with isolated Python 3.11+."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
from math import comb, factorial, prod
from pathlib import Path
from random import Random


class Violation(Exception):
    pass


def check(ok, law):
    if not ok:
        raise Violation(law)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def transpose(x):
    return list(zip(*x, strict=True))


def mul(a, b):
    cols = transpose(b)
    return [tuple(dot(row, col) for col in cols) for row in a]


def plus(a, b, scale=1):
    return [tuple(x + scale * y for x, y in zip(row, other, strict=True))
            for row, other in zip(a, b, strict=True)]


def diag(*v):
    return [tuple(a if i == j else 0 for j in range(len(v))) for i, a in enumerate(v)]


def norm2(x):
    return sum(dot(row, row) for row in x)


def rank(x):
    rows = [list(map(F, row)) for row in x]
    n = 0
    for j in range(len(x[0])):
        pivot = next((k for k in range(n, len(rows)) if rows[k][j]), None)
        if pivot is None:
            continue
        rows[n], rows[pivot] = rows[pivot], rows[n]
        for k in range(n + 1, len(rows)):
            scale = rows[k][j] / rows[n][j]
            rows[k] = [a - scale * b for a, b in zip(rows[k], rows[n], strict=True)]
        n += 1
    return n


def trace(x):
    return sum(row[i] for i, row in enumerate(x))


def projector(p):
    check(transpose(p) == p and mul(p, p) == p, "orthogonal projector")


def require_shield(edit, p, exact):
    projector(p)
    action = mul(edit, p)
    if exact:
        check(norm2(action) == 0, "pointwise")
    else:
        check(mul(p, action) == action, "invariance")


def rational_blocks():
    # Dense, non-coordinate subspace from an orthogonal Householder reflection.
    ident = diag(1, 1, 1, 1)
    v = (1, -2, 3, 1)
    h = plus(ident, mul(transpose([v]), [v]), F(-2, dot(v, v)))
    check(mul(h, h) == ident, "reflection")

    def rotate(a):
        return mul(h, mul(a, h))

    p = rotate(diag(1, 1, 0, 0))
    n = plus(ident, p, -1)
    projector(n)
    base = rotate([(1, 1, 2, -1), (0, 2, 1, 1), (0, 0, 1, 3), (0, 0, 0, 1)])
    check(mul(base, transpose(base)) != mul(transpose(base), base), "nonnormal base")
    require_shield(base, p, False)
    rng = Random(913)
    ranks = set()
    for residual in (0, 1):
        ref = tri = right = two = p
        layer = plus(base, ident, residual)
        for _ in range(10):
            x = [tuple(rng.randint(-4, 4) for _ in range(4)) for _ in range(4)]
            a = plus(x, mul(n, mul(x, p)), -1)
            b = mul(x, n)
            c = mul(n, b)
            require_shield(a, p, False)
            require_shield(b, p, True)
            require_shield(c, p, True)
            ranks.add((rank(a), rank(b), rank(c)))
            check(norm2(b) - norm2(c) == norm2(mul(p, b)), "retained energy")
            check(norm2(a) - norm2(b) == norm2(mul(p, mul(x, p))), "internal action")
            ref = mul(layer, ref)
            tri = mul(plus(layer, a), tri)
            right = mul(plus(layer, b), right)
            two = mul(plus(layer, c), two)
            check(tri == mul(p, tri) and right == two == ref, "prefix actions")
        check(tri != ref, "internal drift control")
    # The top right block gains rank on a fixed proposal, whereas the maximum possible rank ties.
    gain = [(0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0)]
    x = rotate(gain)
    check(rank(mul(x, n)) == 2 and rank(mul(n, mul(x, n))) == 0, "sharp rank gain")
    check(rank(n) == 2 and (4, 2, 2) in ranks, "rank ceilings")
    # Exact endpoint action of a shift, and a companion with no rational eigenline.
    j = [(0, 1, 0), (0, 0, 1), (0, 0, 0)]
    for dim in range(4):
        require_shield(j, diag(*(int(i < dim) for i in range(3))), False)
    rot = [(0, -1), (1, 0)]
    check(mul(rot, rot) == diag(-1, -1), "quadratic companion")
    # A protected preactivation can leave its span before the second layer.
    sym = [(F(1, 2), F(1, 2))] * 2
    u = plus(diag(1, 1), sym, -1)
    require_shield(sym, u, True)
    relu = [(max(a, 0),) for a in (1, -1)]
    check(norm2(mul(sym, relu)) == F(1, 2), "ReLU leakage")
    # Count the dimension of each image on the matrix-unit basis.
    images = [[], [], []]
    for i, k in product(range(4), repeat=2):
        e = [tuple(int(a == i and b == k) for b in range(4)) for a in range(4)]
        for target, image in zip(images, (plus(e, mul(n, mul(e, p)), -1),
                                          mul(e, n), mul(n, mul(e, n))), strict=True):
            target.append(sum(image, ()))
    dimensions = list(map(rank, images))
    check(dimensions == [12, 8, 4], "projector dimensions")
    return dict(depth=10, prefixes=20, dimensions=dimensions,
                rank_ceilings=[4, 2, 2], sharp_fixed_rank_gain=rank(x))


def fisher(a, b, left, right):
    return trace(mul(mul(left, a), mul(right, transpose(b))))


def trace_bound(p, q, c, b, cost=None):
    # Called for certified PSD p and q with known positive index at most b.
    upper = rank(p) + (c * c if cost is None else cost) * b
    gap = upper - 2 * trace(p) - 2 * c * trace(q) + norm2(plus(p, q))
    check(gap >= 0, "rank trace")
    return gap


def interference():
    # In a common whitened square space, compare polarisation to the trace bound.
    left_factor, right_factor = [(2, 1), (0, 1)], [(1, 0), (1, 3)]
    left = mul(transpose(left_factor), left_factor)
    right = mul(right_factor, transpose(right_factor))
    equalities = 0
    seen = 0
    for x, y, c in product(range(-3, 4), range(-3, 4), (1, F(3, 2), 3)):
        p = diag(1, 0)
        # Rational rotation of diag(c,-x^2), with one positive eigenvalue.
        r = [(F(1-y*y, 1+y*y), F(-2*y, 1+y*y)), (F(2*y, 1+y*y), F(1-y*y, 1+y*y))]
        q = mul(r, mul(diag(c, -x*x), transpose(r)))
        gap = trace_bound(p, q, c, 1)
        equalities += gap == 0
        cross = trace(mul(p, q))
        lower2 = 2*trace(p) + 2*c*trace(q) - norm2(p) - norm2(q) - 1 - c*c
        check(2*cross - lower2 == gap, "signed lower bound")
        # Pull the constrained pair back through invertible, nontrivial factors.
        li = [(F(1, 2), F(-1, 2)), (0, 1)]
        ri = [(1, 0), (F(-1, 3), F(1, 3))]
        orig = [mul(li, mul(z, ri)) for z in (p, q)]
        check(fisher(*orig, left, right) == cross, "trace bound transfer")
        a, b = [(x, y), (2, -1)], [(1, -x), (y, 0)]
        aa, bb, ab = (fisher(s, t, left, right) for s, t in ((a, a), (b, b), (a, b)))
        check(ab*ab <= aa*bb, "Fisher bound")
        check(fisher(plus(a, b), plus(a, b), left, right) == aa + bb + 2*ab,
              "polarisation")
        wa, wb = [mul(left_factor, mul(z, right_factor)) for z in (a, b)]
        check(ab == trace(mul(wa, transpose(wb))), "whitening")
        seen += 1
    check(equalities > 0, "attained trace bound")
    rng = Random(917)
    separated = 0
    for _ in range(1000):
        # Random integer symmetric positive diagonal metric, distinct eigenvalues.
        a, b = rng.sample(range(1, 301), 2)
        metric = diag(a, b)
        key = (rng.randint(1, 20), rng.randint(-20, 20))
        x, y = rng.randint(1, 30), rng.randint(1, 30)
        e = [(x*key[0], x*key[1]), (0, 0)]
        f = [(0, 0), (y*key[0], y*key[1])]
        check(fisher(e, f, metric, right) == 0, "invariant pair")
        # Include axis-preserving angles in the null support.
        t = rng.randint(-200, 200)
        rot = [(F(1-t*t, 1+t*t), F(-2*t, 1+t*t)), (F(2*t, 1+t*t), F(1-t*t, 1+t*t))]
        re, rf = mul(rot, e), mul(rot, f)
        check(norm2(re) == norm2(e) and norm2(rf) == norm2(f), "matched energy")
        nonzero = fisher(re, rf, metric, right) != 0
        check(nonzero == (t not in (-1, 0, 1)), "rotated criterion")
        separated += nonzero
    check(separated >= 950, "rotation null")
    return dict(trace_cases=seen, sharp=equalities, invariant_zero=1000,
                rotated_nonzero=separated, rotated_total=1000)


def guard(reward, threshold, advantage):
    return (max if reward >= threshold else min)(0, advantage)


def sign_check(r, threshold, a, z):
    check((z >= 0 if r >= threshold else z <= 0), "guard sign")
    check(z == (a if (r >= threshold) == (a >= 0) else 0), "nearest sign")


def reward_grid():
    tuples = wrong_positive = affected = clipped = coordinates = 0
    binary = lost_center = 0
    by_size = {}
    for size in range(2, 17):
        count = 0
        for group in combinations_with_replacement(range(5), size):
            total = sum(group)
            # Reward units 1/4. Integer advantages have denominator 4*size.
            a = [r*size - total for r in group]
            z = [guard(r, 4, v) for r, v in zip(group, a, strict=True)]
            check(sum(a) == 0, "centred")
            n_bad = 0
            for r, v, w in zip(group, a, z, strict=True):
                sign_check(r, 4, v, w)
                # Positive iff the sum of pairwise differences is positive.
                check((v > 0) == (sum(r - t for t in group) > 0), "sign wall")
                if r == 4:
                    check(v == w, "full credit")
                elif v > 0:
                    n_bad += 1
                for threshold in (1, 2, 3):
                    sign_check(r, threshold, v, guard(r, threshold, v))
            if set(group) <= {0, 4}:
                k = group.count(4)
                check(a == z and all(v == size*r - 4*k for r, v in zip(group, a, strict=True)),
                      "binary law")
                binary += 1
            # Population variances multiplied by size^2 (in integer units).
            removed = [v-w for v, w in zip(a, z, strict=True)]
            reduction = size*dot(a, a) - size*dot(z, z) + sum(z)**2
            check(reduction == size*dot(removed, removed) + sum(removed)**2, "variance")
            wrong_positive += n_bad
            clipped += sum(v != w for v, w in zip(a, z, strict=True))
            lost_center += sum(z) != 0
            affected += n_bad > 0
            coordinates += size
            count += 1
        check(count == comb(size+4, 4), "multiset coverage")
        by_size[str(size)] = count
        tuples += count
    check(tuples >= 10000 and wrong_positive == clipped > 0 and lost_center == affected,
          "coverage and clipping")
    signed = signed_bad = 0
    for group in product((-1, 0, 2), repeat=8):
        for r in group:
            a = F(8*r-sum(group), 16)
            if r == 0:
                check(a == F(group.count(-1)-2*group.count(2), 16), "signed baseline")
            signed_bad += r <= 0 and a > 0
            sign_check(r, 2, a, guard(r, 2, a))
        signed += 1
    check(signed == 6561 and signed_bad > 0, "signed coverage")
    # A one-sided minimum alone rejects positive coefficients, even at full credit.
    for i in range(1, 5001):
        for sign in (-1, 1):
            a = F(i*sign, 5001)
            check(guard(0, 1, a) == (a if sign < 0 else 0), "wrong branch")
            check(guard(1, 1, a) == (a if sign > 0 else 0), "correct branch")
    return dict(multisets=tuples, by_size=by_size, binary=binary, coordinates=coordinates,
                wrong_positive=wrong_positive, groups_affected=affected, lost_center=lost_center,
                violations=0, signed_tuples=signed, signed_wrong_positive=signed_bad,
                signed_violations=0, synthetic_signs=10000)


def rare_success():
    # Feature shared by format-only and success. Enumerate all ordered pairs.
    def moments(a, s, alpha):
        raw = [F(0), F(0)]
        law = ((1-a, 0, -a), (a*(1-s), alpha, 1-a), (a*s, 1, 1-a))
        mean = second = F(0)
        for (p, r, g), (q, t, h) in product(law, repeat=2):
            v = F(r-t, 2)
            for clipped in (False, True):
                x, y = (guard(r, 1, v), guard(t, 1, -v)) if clipped else (v, -v)
                sample = (x*g+y*h)/2
                if clipped:
                    second += p*q*sample**2
                    mean += p*q*sample
                else:
                    raw[0] += p*q*sample
                    raw[1] += p*q*sample**2
        for factor, m, m2 in ((1, *raw), (a, mean, second)):
            check(m == a*(1-a)*(s+(1-s)*alpha*factor)/2, "rare mean")
            check(m2 == a*(1-a)*(s+(1-s)*(alpha*factor)**2)/8, "rare noise")
        return mean/raw[0]

    for i, j in product(range(1, 10), range(101)):
        a, s, alpha = F(i, 10), F(j, 100), F(3, 4)
        ratio = moments(a, s, alpha)
        check((ratio < F(1, 2)) == (s < (1-2*a)*alpha*(1-s)), "rare boundary")
        if (i, j) == (1, 1):
            witness = str(ratio)
    return dict(cases=909, signal_ratio=witness)


def joint_step(scores, rewards, p):
    # Rows of each score are the output coordinates, columns the input coordinates.
    n = plus(diag(*([1]*len(p))), p, -1)
    avg = F(sum(rewards), len(rewards))
    a = [guard(r, 1, r-avg) for r in rewards]
    raw = diag(*([0]*len(p)))
    for s, w in zip(scores, a, strict=True):
        raw = plus(raw, s, w)
    step = mul(raw, n)
    require_shield(step, p, True)
    projected = [mul(s, n) for s in scores]
    gram = [[trace(mul(x, transpose(y))) for y in projected] for x in projected]
    slopes = [trace(mul(s, transpose(step))) for s in scores]
    check(slopes == [dot(row, a) for row in gram], "projected Gram")
    return step, slopes


def solve(matrix, rhs):
    aug = [list(map(F, row))+[F(b)] for row, b in zip(matrix, rhs, strict=True)]
    for j in range(len(aug)):
        i = next((i for i in range(j, len(aug)) if aug[i][j]), None)
        if i is None:
            return None
        aug[i], aug[j] = aug[j], aug[i]
        aug[j] = [x/aug[j][j] for x in aug[j]]
        for k in range(len(aug)):
            if k != j:
                aug[k] = [x-aug[k][j]*y for x, y in zip(aug[k], aug[j], strict=True)]
    return [row[-1] for row in aug]


def cone_step(step, p, wrong_scores):
    """Exact, exponential active-set oracle for small groups."""
    require_shield(step, p, True)
    n = plus(diag(*([1]*len(p))), p, -1)
    normals = [mul(s, n) for s in wrong_scores]

    def inner(a, b):
        return sum(dot(x, y) for x, y in zip(a, b, strict=True))

    for size in range(len(normals)+1):
        for active in combinations(normals, size):
            gram = [[inner(x, y) for x in active] for y in active]
            coeffs = solve(gram, [inner(x, step) for x in active])
            if coeffs is None or any(t < 0 for t in coeffs):
                continue
            z = step
            for t, x in zip(coeffs, active, strict=True):
                z = plus(z, x, -t)
            if all(inner(z, x) <= 0 for x in normals):
                require_shield(z, p, True)
                check(all(inner(z, x) == 0 for x in active), "complementarity")
                check(norm2(step) == norm2(z)+norm2(plus(step, z, -1)), "projection cost")
                return z, coeffs
    raise Violation("no cone certificate")


def braid():
    p = diag(1, 0)
    rewards = [0, F(3, 4), 1]
    # Uniform three-way softmax, score matrices sum to zero.
    scores = [[(t, t), (0, 0)] for t in (-2, F(1, 2), F(3, 2))]
    step, slopes = joint_step(scores, rewards, p)
    check(slopes[1] == F(43, 48), "wrong partial rises")
    t = F(11, 10)
    check(t/(t**-4+t+t**3) > F(1, 3), "finite softmax rise")
    collapsed, _ = cone_step(step, p, scores[:2])
    check(norm2(collapsed) == 0, "opposing scores")
    bad = [[(0, t), (0, 0)] for t in (-1, 2, -1)]
    _, reversed_slopes = joint_step(bad, rewards, p)
    check(reversed_slopes[-1] == F(-1, 6), "total wrong mass increases")
    # Project the step onto the wrong-score halfspaces. The two constraints
    # force a zero first row on the free input, leaving the second row available.
    rich = [[(t, t), (0, v)] for t, v in zip((-2, F(1, 2), F(3, 2)), (-1, 0, 1))]
    raw, _ = joint_step(rich, rewards, p)
    repaired, (lam,) = cone_step(raw, p, rich[:2])
    require_shield(repaired, p, True)
    slopes2 = [trace(mul(s, transpose(repaired))) for s in rich]
    check(lam > 0 and slopes2 == [-1, 0, 1], "cone optimum")
    good = [[(1, 1), (0, 0)], [(-1, -1), (0, 0)]]
    _, binary = joint_step(good, [0, 1], p)
    check(binary == [-1, 1], "compatible scores")
    double, dual = cone_step([(0, 1), (0, 2)], p,
                             [[(0, x), (0, y)] for x, y in ((1, 0), (2, 0), (0, 1))])
    check(len(dual) == 2 and norm2(double) == 0, "dependent constraints")
    return dict(counterexample=list(map(str, slopes)), repaired=list(map(str, slopes2)),
                correct_decline=str(reversed_slopes[-1]), collapsed_energy=norm2(collapsed),
                multiplier=str(lam), counterexample_energy=str(norm2(step)))


def mutations():
    killed = []

    def reject(name, law, fn):
        try:
            fn()
        except Violation as exc:
            check(str(exc) == law, "unintended failure")
            killed.append(name)
        else:
            raise Violation("surviving mutation " + name)

    p, n = diag(1, 0), diag(0, 1)
    bottom, top = [(0, 0), (1, 0)], [(0, 1), (0, 0)]
    reject("lower block", "invariance", lambda: require_shield(bottom, p, False))
    reject("oblique", "orthogonal projector", lambda: projector(plus(p, top)))
    reject("scaled identity", "orthogonal projector", lambda: projector(diag(2, 2)))
    reject("internal change", "pointwise", lambda: require_shield(p, p, True))
    reject("output mask only", "pointwise", lambda: require_shield(mul(n, bottom), p, True))
    reject("escaping base at depth two", "loop",
           lambda: check(mul(n, mul(bottom, p)) == diag(0, 0), "loop"))
    reject("linear cost", "rank trace", lambda: trace_bound(p, diag(0, 2), 2, 1, 2))
    reject("indefinite without scale guard", "rank trace",
           lambda: trace_bound(diag(2, 0), diag(-2, 0), F(1, 2), 0))
    reject("arbitrary Fisher orthogonality", "cross",
           lambda: check(fisher(top, n, [(2, 1), (1, 2)], plus(p, n)) == 0, "cross"))
    h = [(F(1, 2), F(1, 2))]*2
    reject("ReLU closure", "activation",
           lambda: check(norm2(mul(h, [(max(x, 0),) for x in (1, -1)])) == 0, "activation"))
    reject("sign reversal", "guard sign", lambda: sign_check(0, 1, -1, -guard(0, 1, -1)))
    reject("strict threshold", "nearest sign", lambda: sign_check(1, 1, 1, guard(1, 2, 1)))
    reject("minimum on success", "nearest sign", lambda: sign_check(1, 1, 1, min(0, 1)))
    clipped = [guard(r, 1, r-F(1, 4)) for r in (0, F(1, 2))]
    reject("recenter after guard", "guard sign",
           lambda: sign_check(F(1, 2), 1, F(1, 4), clipped[1]-sum(clipped)/2))
    reject("probability by sign alone", "slope",
           lambda: check(F(braid()["counterexample"][1]) <= 0, "slope"))
    check(len(killed) >= 10, "mutation coverage")
    return killed


# The benchmark uses integer outer products and count tables independently of
# the small-matrix and coefficient routines above.
EDIT_ARMS = ("raw", "two_sided", "triangular", "right", "random")
POLICIES = ("centred", "safe", "cap")
SEEDS = range(41001, 41021)
D = 64
U = 16


def signs(rng):
    return [2*rng.getrandbits(1)-1 for _ in range(D)]


def edit_trial(seed):
    rng = Random(seed)
    pairs = [(signs(rng), signs(rng)) for _ in range(10)]
    null_rng = Random(seed + 100000)
    phase = signs(null_rng)
    basis = [[s * (-1 if (i & j).bit_count() % 2 else 1) for i, s in enumerate(phase)]
             for j in null_rng.sample(range(D), U)]
    check(all(dot(x, y) == D * (i == j) for i, x in enumerate(basis)
              for j, y in enumerate(basis)), "Walsh basis")
    denom = D*D
    result = {}
    for arm in EDIT_ARMS:
        # Each output block has a single key per write. All factors are integers.
        factors = []
        prefix = []
        protected = [[0]*U for _ in range(D)]
        for key, value in pairs:
            full = [D*t for t in key]
            free = [0]*U + full[U:]
            if arm == "random":
                coeffs = [dot(key, w) for w in basis]
                free = [a-dot(coeffs, col) for a, col in zip(full, zip(*basis), strict=True)]
                check(all(dot(free, w) == 0 for w in basis), "null orthogonality")
            upper = full if arm in ("raw", "triangular") else free
            if arm == "two_sided":
                upper = [0]*D
            lower = full if arm == "raw" else free
            factors.append((value, upper, lower))
            for row, v in enumerate(value):
                z = upper if row < U else lower
                for j in range(U):
                    protected[row][j] += v*z[j]
            prefix.append(F(norm2(protected), U*denom**2))

        def response(k, start, stop):
            out = [0]*D
            for val, up, down in factors[start:stop]:
                a, b = dot(up, k), dot(down, k)
                for idx, t in enumerate(val):
                    out[idx] += t*(a if idx < U else b)
            return out

        isolated = final = change = 0
        for i, (key, value) in enumerate(pairs):
            single = response(key, i, i+1)
            joint = response(key, 0, len(pairs))
            when_written = response(key, 0, i+1)
            isolated += sum((x-denom*v)**2 for x, v in zip(single, value, strict=True))
            final += sum((x-denom*v)**2 for x, v in zip(joint, value, strict=True))
            change += sum((x-y)**2 for x, y in zip(joint, when_written, strict=True))
        scale = D*denom**2
        leak = F(norm2(protected[U:]), U*denom**2)
        result[arm] = dict(drift=prefix[-1], peak=max(prefix), leakage=leak,
                           isolated=1-F(isolated, 10*scale), fidelity=1-F(final, 10*scale),
                           change=F(change, 9*scale))
    check(result["two_sided"]["peak"] == result["right"]["peak"] == 0, "protected drift")
    check(result["triangular"]["drift"] > result["triangular"]["leakage"] == 0,
          "triangular separation")
    check(min(result["raw"]["leakage"], result["random"]["leakage"]) > 0, "null leakage")
    check([result[a]["isolated"] for a in EDIT_ARMS[:4]] ==
          [1, F(45, 64), F(61, 64), F(15, 16)], "single write analytic oracle")
    return result


MASS = 1 << 48
INITIAL = (12*MASS//16, 3*MASS//16, MASS//16)
STEPS = 160
G = 8


def weights(count, arm):
    # Three distinct rewards, with a common denominator of 32 for all arms.
    mean = 3*count[1] + 4*count[2]
    a = (-mean, 24-mean, 32-mean)
    if arm == "safe":
        return (a[0], min(0, a[1]), a[2])
    if arm == "cap":
        return tuple(max(-8, min(8, x)) for x in a)
    check(arm == "centred", "unknown arm")
    return a


def numerator(count, w, mass):
    total = dot(count, w)
    return [c*v*MASS - m*total for c, v, m in zip(count, w, mass, strict=True)]


def gradient_noise():
    # Enumerate the multinomial distribution at the starting policy.
    stats = {}
    for arm in POLICIES:
        mean = [F(0)]*3
        second = prob = 0
        for i in range(G+1):
            for j in range(G-i+1):
                count = (i, j, G-i-j)
                p = F(factorial(G)*12**i*3**j, 16**G*prod(map(factorial, count)))
                prob += p
                w = weights(count, arm)
                delta = [F(v, G*32*MASS) for v in numerator(count, w, INITIAL)]
                # Independent per-trajectory score accumulation.
                actions = [a for a in range(3) for _ in range(count[a])]
                rewards = [F((0, 3, 4)[a], 4) for a in actions]
                direct = [F(0)]*3
                for a, r in zip(actions, rewards, strict=True):
                    v = r - sum(rewards)/G
                    if arm == "safe":
                        v = guard(r, 1, v)
                    if arm == "cap" and abs(v) > F(1, 4):
                        v = F(1 if v > 0 else -1, 4)
                    for k in range(3):
                        direct[k] += v*((a == k)-F(INITIAL[k], MASS))/G
                check(delta == direct, "independent softmax gradient")
                mean = [x+p*y for x, y in zip(mean, delta, strict=True)]
                second += p*dot(delta, delta)
        variance = second - dot(mean, mean)
        check(prob == 1 and variance > 0 and sum(mean) == 0, "noise moments")
        stats[arm] = dict(mean=list(map(str, mean)), variance=str(variance),
                          snr_squared=str(dot(mean, mean)/variance))
    check(stats["centred"]["mean"] != stats["safe"]["mean"], "gradient bias control")
    return stats


def softmax_bins(logits):
    exp = [x.exp() for x in logits]
    total = sum(exp)
    a, b = (int(MASS*y/total) for y in (exp[0], exp[0]+exp[1]))
    check(0 < a < b < MASS, "positive bins")
    return (a, b-a, MASS-b)


def policy_trial(seed):
    rng = Random(seed + 200000)
    tape = [[rng.getrandbits(48) for _ in range(G)] for _ in range(STEPS)]
    result = {}
    with localcontext() as ctx:
        ctx.prec = 44
        for arm in POLICIES:
            logits = [Decimal(x).ln() for x in (12, 3, 1)]
            mass = INITIAL
            first = STEPS+1
            cumulative = s1 = s2 = positive = rises = 0
            for t, draws in enumerate(tape, 1):
                i = sum(x < mass[0] for x in draws)
                j = sum(x < mass[0]+mass[1] for x in draws)-i
                count = (i, j, G-i-j)
                w = weights(count, arm)
                positive += j*(w[1] > 0)
                s1 += dot(count, w)
                s2 += dot(count, [v*v for v in w])
                grad = numerator(count, w, mass)
                check(sum(grad) == 0, "score conservation")
                logits = [x+Decimal(v)/(32*G*MASS) for x, v in zip(logits, grad, strict=True)]
                old = mass
                mass = softmax_bins(logits)
                rises += mass[1] > old[1]
                cumulative += mass[2]
                if mass[2]*5 >= 4*MASS:
                    first = min(first, t)
            n = STEPS*G
            result[arm] = dict(wrong=1-F(mass[2], MASS), format=F(mass[1], MASS),
                               correct_auc=F(cumulative, MASS*STEPS), hit=int(first <= STEPS),
                               first80=first, coefficient_variance=F(n*s2-s1*s1, (32*n)**2),
                               format_rises=rises, positive_wrong=positive)
    check(result["safe"]["positive_wrong"] == 0, "sample guard")
    return result


def summarize(trial, seeds):
    rows = {str(seed): trial(seed) for seed in seeds}
    reference = next(iter(rows.values()))
    means = {arm: {k: F(sum(r[arm][k] for r in rows.values()), len(rows))
                   for k in row} for arm, row in reference.items()}
    return dict(means=means, seeds=rows)


def main():
    certificate = dict(schema=1, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       blocks=rational_blocks(), fisher=interference(), grid=reward_grid(),
                       rare=rare_success(), joint=braid(), rejected=mutations(), initial=gradient_noise(),
                       edits=summarize(edit_trial, SEEDS), policy=summarize(policy_trial, SEEDS),
                       verdict="PASS")
    print(json.dumps(certificate, sort_keys=True, indent=2, default=str))


if __name__ == "__main__":
    main()
