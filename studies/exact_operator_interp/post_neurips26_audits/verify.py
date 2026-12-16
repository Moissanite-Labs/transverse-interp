"""Recompute all evidence. Only a byte-for-byte match accepts a certificate."""
import json
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import gcd, isqrt, lcm
from pathlib import Path
from random import Random

SEEDS = range(110001, 110021)
WIDTHS = (8, 16, 32)
FP = (0, 1, 2, 3, 4, 6, 8, 12)  # doubled E2M1
INT = (0, 1)                    # symmetric narrow INT2
T = 16


def check(condition, label):
    if not condition:
        raise ValueError(label)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def stream(seed, d, tag):
    return Random(seed * 10000 + d * 100 + tag)


def micro(x):
    return x.numerator * 10**6 // x.denominator


# Shared Bernoulli execution, diagonal weights. z denotes positive step magnitude.
def cross(a, b, q, s):
    return 1 - q*s*(a+b) + q*s*s*a*b


def cap(q, eta):
    check(0 < q <= 1 and 0 < eta < 1, "clamp domain")
    return min(1/q, (2-eta/2)/(2-eta))


def choices(z, grid):
    lo = max(x for x in grid if x <= z)
    hi = min(x for x in grid if x >= z)
    if lo == hi:
        return [(lo, F(1))]
    return [(lo, (hi-z)/(hi-lo)), (hi, (z-lo)/(hi-lo))]


@lru_cache(None)
def energy(z, grid, q, s, fresh):
    law = choices(z, grid)
    check(sum(a*w for a, w in law) == z, "unbiased write")

    def power(fn):
        if fresh:
            return sum(w*fn(a) for a, w in law)**T
        return sum(w*fn(a)**T for a, w in law)

    second = power(lambda a: cross(a, a, q, s))
    mean = power(lambda a: 1-q*s*a)
    mixed = power(lambda a: cross(a, z, q, s))
    clean = (1-z)**T
    full = second - 2*clean*mean + clean*clean
    paired = second - 2*mixed + cross(z, z, q, s)**T
    var = second - mean**2
    rho = (sum(w*cross(a, a, q, s) for a, w in law) if fresh else
           max(cross(a, a, q, s) for a, w in law))
    check(min(full, paired, var) >= 0, "negative moment")
    return full, paired, var, rho


GRIDS = {"FP4_E2M1": tuple(F(k, 4) for k in FP),
         "INT4": tuple(F(k, 4) for k in range(8)),
         "INT3": tuple(F(k, 2) for k in range(4))}


def loops(seed, d):
    r = stream(seed, d, 1)
    zs = [F(r.randrange(17, 48), 32) for _ in range(d)]
    rows = {}
    for name, grid in GRIDS.items():
        arms = {"tied": (F(1), F(1)), "fresh": (F(1), F(1))}
        for k in (1, 2, 3):
            q = F(4-k, 4)
            for mode, s in (("inv", 1/q), ("skip", F(1)), ("cap", cap(q, F(1, 2)))):
                arms[mode+str(k)] = q, s
        data = {}
        for mode, (q, s) in arms.items():
            vals = [energy(z, grid, q, s, mode == "fresh") for z in zs]
            m, e, v = [sum(col)/d for col in list(zip(*vals))[:3]]
            rho = max(x[3] for x in vals)
            if mode.startswith("cap"):
                check(rho <= 1-q*(1-F(3, 4)**2), "clamp bound")
            data[mode] = [m, e, v, rho]
        lo, hi = sorted([data["tied"][0], data["fresh"][0]])
        rows[name] = {k: [*map(str, x), int(not lo <= x[0] <= hi)]
                      for k, x in data.items()}
    return rows


# Each orthogonal map is represented by integer rows divided by sqrt(row norm squared).
def trans(a):
    return list(map(list, zip(*a, strict=True)))


def times(a, b):
    cols = trans(b)
    return [[dot(row, col) for col in cols] for row in a]


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def walsh(signs):
    return [[s*(-1)**((i & j).bit_count()) for j, s in enumerate(signs)]
            for i in range(len(signs))]


def log_unit(a, b):
    # 2**80 times log(a/b), 1 <= a/b <= 2. Sampler only.
    u = ((a-b) << 80)//(a+b)
    acc, v = 0, u
    for k in range(1, 57, 2):
        acc += v//k
        v = (v*u*u) >> 160
    return 2*acc


def normals(r):
    # Polar sampler with fixed-point log and square root.
    ln2 = log_unit(2, 1)
    while True:
        x, y = (r.getrandbits(41) - 2**40 for _ in range(2))
        h = x*x + y*y
        if 0 < h < 2**80:
            k = h.bit_length()
            log_inv = (80-k)*ln2 + log_unit(1 << k, h)
            for z in (x, y):
                yield (1 if z >= 0 else -1)*isqrt((2*log_inv*z*z)//(h << 24))


def haar(n, r):
    g = normals(r)
    a, den = [], 1
    for m in range(1, n+1):
        v = [next(g) for _ in range(m)]
        sign = 1 if v[0] >= 0 else -1
        v[0] += sign*isqrt(dot(v, v))
        h = dot(v, v)
        check(h > 0, "zero reflection")
        block = [[den] + [0]*(m-1)] + [[0] + row for row in a]
        proj = [dot(v, col) for col in trans(block)]
        a = [[sign*(2*x*y-h*z) for y, z in zip(proj, row)]
             for x, row in zip(v, block)]
        den *= h
    return a


def quant(x, peak, grid):
    """Signed integer code. Decode by multiplying by peak/grid[-1]."""
    if not peak:
        return 0
    t = 2*abs(x)*grid[-1]
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        mid = (a+b)*peak
        if t < mid or (t == mid and i % 2 == 0):
            return -a if x < 0 else a
    return -grid[-1] if x < 0 else grid[-1]


def inertia(a):
    """Return -1 for a negative direction, 0 for singular PSD, 1 for PD."""
    status = 1
    while a:
        h, *v = a[0]
        if h < 0 or (h == 0 and any(v)):
            return -1
        if h == 0:
            status = 0
            a = [row[1:] for row in a[1:]]
        else:
            a = [[h*x-y*z for x, y in zip(row[1:], v)] for row, z in zip(a[1:], v)]
            factor = gcd(*(x for row in a for x in row))
            if factor > 1:
                a = [[x//factor for x in row] for row in a]
    return status


def plane(d, c, s):
    a = identity(d)
    for i in range(0, d, 2):
        a[i][i:i+2] = c, -s
        a[i+1][i:i+2] = s, c
    return a


def logits(a, n, inputs, grid):
    u, v, x = [[dot(row, y) for row in a] for y in inputs]
    pu, pv = max(map(abs, u)), max(map(abs, v))
    code = grid[-1]
    box = (pu+pv)*sum(map(abs, x))*(1 if grid == INT else 2)
    raw = dot(x, u)-dot(x, v)
    stored = sum(z*(pu*quant(i, pu, grid)-pv*quant(j, pv, grid))
                 for z, i, j in zip(x, u, v))
    check(raw == n*(dot(inputs[2], inputs[0])-dot(inputs[2], inputs[1])), "gauge")
    check(2*abs(stored-code*raw) <= box, "rival enclosure")
    return F(box, 2*code*n), int(stored <= 0), F(pu*pu, n)


def rotations(seed, d):
    r = stream(seed, d, 2)
    signs = [r.choice([-1, 1]) for _ in range(d)]
    q = plane(d, 4, 3)
    r.shuffle(q)
    q = [[x*s for x in row] for s, row in zip(signs, q)]
    lam = [r.randint(45, 60) if j % 2 == 0 else r.randint(1, 36) for j in range(d)]
    eigen = trans(q)
    maps = dict(raw=identity(d), H=walsh([1]*d),
                fixed=walsh([(-1)**((i & (i >> 1)).bit_count()) for i in range(d)]),
                HD=walsh([r.choice([-1, 1]) for _ in range(d)]),
                eigen=eigen, near=times(plane(d, 12, 5), eigen),
                far=times(plane(d, 3, 2), eigen),
                perm=times(plane(d, 4, 3), eigen), Haar=haar(d, stream(seed, d, 3)))
    u = [r.randint(1, 16) for _ in range(d)]
    v = u.copy()
    r.shuffle(v)
    x = [r.randint(1, 8) for _ in range(d)]
    if dot(x, u) < dot(x, v):
        u, v = v, u
    if dot(x, u) == dot(x, v):
        u[0] += 1
    centered = [d*z-sum(u) for z in u]
    results = {"INT2": {}, "FP4_E2M1": {}}
    for key, a in maps.items():
        n = dot(a[0], a[0])
        check(n > 0 and all(dot(row, other) == n*int(i == j)
                            for i, row in enumerate(a)
                            for j, other in enumerate(a[:i+1])), "exact frame")
        basis = times(a, q)
        weighted = [[x*y for x, y in zip(row, lam)] for row in basis]
        mat = times(weighted, trans(basis))
        peak = max(mat[i][i] for i in range(d))
        check(sum(mat[i][i] for i in range(d)) == n*25*sum(lam), "trace")
        flat = max(abs(sum(row)) for row in a)
        spike = sum(abs(row[0]) for row in a)
        flat_box = F(flat*spike, n)
        if key == "H":
            check(flat_box == d and dot(a[0], centered) == 0, "channel sum")
        if key == "Haar":
            check(flat_box < d, "Haar witness")
        for name, grid in (("INT2", INT), ("FP4_E2M1", FP)):
            stored = [[quant(x, peak, grid) for x in row] for row in mat]
            state = inertia(stored)
            if key == "eigen":
                check(state >= 0 and all(stored[i][j] == 0 for i in range(d)
                                         for j in range(i)), "eigen PSD")
            box, lost, peak2 = logits(a, n, (u, v, x), grid)
            if key == "raw":
                results[name]["base"] = box, peak2
            b0, p0 = results[name]["base"]
            results[name][key] = [state, lost, micro(box), int(box > b0),
                                  int(peak2 < p0), micro(flat_box), int(flat*flat < d*n),
                                  int(max(abs(dot(row, centered)) for row in a)**2 < d*d*peak2*n),
                                  int(peak2 < p0 and box > b0)]
    for row in results.values():
        check(row["raw"] == row["perm"], "permutation null")
        del row["base"]
    return results


# Squared marginal scores are rational even at exponent 1/2.
def water(weights, scores, menu, budget):
    lo, hi = menu[0], menu[-1]
    check(lo*sum(weights) <= budget <= hi*sum(weights), "water domain")
    events = []
    for i, (w, r) in enumerate(zip(weights, scores)):
        a = r/(w*w)
        for b in menu:
            events.append((a/16**b, i, b, False))
        for b, c in zip(menu, menu[1:]):
            events.append((a/4**(b+c), i, c, True))
    # Sweep tau from large to small. 16^cost = factor / tau^active.
    factor = F(16**(lo*sum(weights)))
    active = 0
    floor, nearest = [lo]*len(weights), [lo]*len(weights)
    for tau, i, b, mid in sorted(events, reverse=True):
        limit = tau**active * 16**budget
        if factor > limit:
            break
        if mid:
            if factor < limit:
                nearest[i] = b
        else:
            floor[i] = b
            if b == lo:
                active += weights[i]
                factor *= tau**weights[i]
            if b == hi:
                active -= weights[i]
                factor /= tau**weights[i]
    return tuple(floor), tuple(nearest)


def fill(start, weights, scores, menu, budget):
    bits = list(start)
    left = budget - dot(bits, weights)
    while True:
        options = []
        for i, (b, w, r) in enumerate(zip(bits, weights, scores)):
            if b == menu[-1]:
                continue
            c = menu[menu.index(b)+1]
            cost = (c-b)*w
            if cost <= left:
                density2 = r*F(4**(c-b)-1, 4**c*cost)**2
                options.append((density2, -i, cost, c))
        if not options:
            return tuple(bits)
        _, j, cost, c = max(options)
        bits[-j] = c
        left -= cost


def radical(rank):
    a = max(j for j in range(1, isqrt(rank)+1) if rank % (j*j) == 0)
    return a, rank//(a*a)


class Loss:
    """Each integer proxy is a lower endpoint with additive error < unit."""
    def __init__(self, ranks, twice_beta, menu):
        self.ranks = ranks
        self.top = menu[-1]
        self.unit = len(ranks)*4**self.top if twice_beta == 1 else 0
        if self.unit:
            coeff = [isqrt((1 << 224)//i) for i in ranks]
        else:
            common = lcm(*ranks)
            coeff = [(common//i)**(twice_beta//2) for i in ranks]
        self.table = [{b: c*4**(self.top-b) for b in menu} for c in coeff]

    def cost(self, bits):
        return sum(row[b] for row, b in zip(self.table, bits))

    def equal(self, a, b, x=1, y=1):
        terms = {}
        for i, u, v in zip(self.ranks, a, b):
            h, k = radical(i)
            delta = x*4**(self.top-u) - y*4**(self.top-v)
            terms[k] = terms.get(k, 0) + F(delta, h)
        return all(z == 0 for z in terms.values())

    def better(self, a, b):
        if self.unit and abs(a[0]-b[0]) < self.unit:
            check(self.equal(a[1], b[1]), "unresolved radicals")
            return a[1] < b[1]
        return a < b

    def ratio(self, a, b):
        u, v = self.cost(a), self.cost(b)
        low = 10**6*u//(v+self.unit)
        high = 10**6*(u+self.unit)//v
        if low != high:
            check(self.equal(a, b, 10**6, high), "unresolved ratio")
        return high


def optimum(weights, menu, budgets, loss):
    # Exact spend above mandatory minima. Retain the bit vector to certify ties.
    base = menu[0]*sum(weights)
    room = max(budgets)-base
    states = {0: (0, ())}
    for w, row in zip(weights, loss.table):
        nxt = {}
        for t, (v, prefix) in states.items():
            for b in menu:
                j = t+w*(b-menu[0])
                if j > room:
                    break
                cand = v+row[b], prefix+(b,)
                if j not in nxt or loss.better(cand, nxt[j]):
                    nxt[j] = cand
        states = nxt
    result = []
    for budget in budgets:
        best = None
        for t, cand in states.items():
            if t+base <= budget and (best is None or loss.better(cand, best)):
                best = cand
        check(best is not None, "infeasible DP")
        result.append(best[1])
    return result


def allocations(seed, d):
    r = stream(seed, d, 4)
    weights = [r.randrange(1, 8) for _ in range(d)]
    budgets = [sum(weights)*k//2 for k in (7, 11)]
    ranks = list(range(1, d+1))
    perm = ranks.copy()
    r.shuffle(perm)
    rows = {}
    for tag, order in (("rank", ranks), ("shuffle", perm)):
        for power in (1, 2, 4, 8):
            scores = [F(1, i**power) for i in order]
            for menu in ((2, 3, 4, 8), (2, 4, 8)):
                loss = Loss(order, power, menu)
                opts = optimum(weights, menu, budgets, loss)
                for budget, opt in zip(budgets, opts):
                    floor, near = water(weights, scores, menu, budget)
                    greedy = fill(floor, weights, scores, menu, budget)
                    const = (max(b for b in menu if b*sum(weights) <= budget),)*d
                    gap = max(b-a for a, b in zip(menu, menu[1:]))
                    slack = [budget-dot(weights, x) for x in (near, floor, greedy, opt)]
                    check(min(slack[1:]) >= 0 and slack[1] < gap*sum(weights), "slack")
                    check(all((menu[menu.index(b)+1]-b)*w > slack[2]
                              for b, w in zip(greedy, weights) if b < menu[-1]), "maximal")
                    ratios = []
                    for x in (near, floor, greedy, const):
                        if x is near and slack[0] < 0:
                            ratios.append(None)
                            continue
                        check(not loss.better((loss.cost(x), x), (loss.cost(opt), opt)),
                              "DP dominance")
                        ratios.append(loss.ratio(x, opt))
                    check(ratios[2] <= ratios[1] < 10**6*4**gap, "gap factor")
                    check(ratios[0] is None or ratios[0] <= 10**6*2**gap, "nearest factor")
                    strict = (not loss.equal(greedy, opt) if loss.unit else
                              loss.cost(greedy) > loss.cost(opt))
                    key = f"{tag}/{F(power, 2)}/{len(menu)}/{budgets.index(budget)}"
                    rows[key] = [*slack, *ratios, *("".join(map(str, x))
                                                   for x in (near, floor, greedy, opt)), int(strict)]
    return rows


def tests():
    # Independent paths versus the lifted map on a nonnormal example.
    q, s = F(2, 3), F(3, 2)
    w = [[F(-1), F(2)], [F(1, 4), F(-1, 2)]]
    initial = [F(1), F(-2)]
    paths = [(initial, F(1))]
    moment = [[u*v for u in initial] for v in initial]
    mean = initial
    for _ in range(5):
        paths = [([x[i]+bit*s*dot(row, x) for i, row in enumerate(w)], prob*mass)
                 for x, prob in paths for bit, mass in [(0, 1-q), (1, q)]]
        mean = [u+dot(row, mean) for u, row in zip(mean, w)]
        update = times(w, moment)
        quadratic = times(update, trans(w))
        moment = [[moment[i][j]+update[i][j]+update[j][i]+quadratic[i][j]/q
                   for j in range(2)] for i in range(2)]
        for i in range(2):
            check(mean[i] == sum(p*x[i] for x, p in paths), "mean enumeration")
            for j in range(2):
                check(moment[i][j] == sum(p*x[i]*x[j] for x, p in paths), "lift enumeration")
    for k in range(1, 16):
        z = F(k, 8)
        for j in range(1, 9):
            q = F(j, 8)
            l = cross(z, z, q, 1/q)
            check(l == (1-z)**2 + (1-q)*z*z/q, "variance injection")
            check((l < 1) == (z < 2*q), "strict cliff")
            clamp = cap(q, F(1, 2))
            check(clamp == min(1/q, F(7, 6)), "sharp cap")
    # Same first two moments as a Gaussian multiplier with the requested variance.
    for q in (F(1, 4), F(1, 2), F(3, 4)):
        for a, b in product((F(1, 2), F(3, 2)), repeat=2):
            check(cross(a, b, q, 1/q) == (1-a)*(1-b)+(1/q-1)*a*b, "matched noise")
    check(cross(F(3, 2), F(3, 2), F(1, 2), F(2)) == F(5, 2), "blowup")
    law = choices(F(9, 8), GRIDS["INT3"])
    check(law == [(1, F(3, 4)), (F(3, 2), F(1, 4))], "write law")
    for fresh in (False, True):
        m, _, v, _ = energy(F(9, 8), GRIDS["INT3"], F(1), F(1), fresh)
        second = F(1, 4)**(T if fresh else 1) * F(1, 2)**(2*T)
        expected = F(1, 8)**T if fresh else F(1, 4)*F(1, 2)**T
        check(v == second-expected**2 and m == v+(expected-F(1, 8)**T)**2, "write timing")

    for grid in (INT, FP):
        for x in range(-55, 56):
            idx = min(range(len(grid)), key=lambda i: (abs(4*grid[i]-abs(x)), i % 2))
            check(quant(x, 4*grid[-1], grid) == (1 if x >= 0 else -1)*grid[idx], "codebook")
    for a, b, c in product(range(-2, 4), repeat=3):
        want = -1 if min(a, c, a*c-b*b) < 0 else int(a*c > b*b)
        check(inertia([[a, b], [b, c]]) == want, "principal minors")
    # Integer entries for eigenvalues (6,1/2), tan=2/3 and (1,1/16), tan=3/5.
    for grid, triple, peak, codes in [(FP, (112, 66, 57), 156, (8, 6, 4)),
                                       (INT, (409, 225, 169), 409, (1, 1, 0))]:
        a, b, c = triple
        check(a*c > b*b and tuple(quant(z, peak, grid) for z in triple) == codes, "mismatch")
        i, j, k = codes
        check(i*k < j*j, "negative direction")
    for n in (8, 16, 128, 2048):
        a, b, c = 12*n**3+3, (12*n-3)*n, 12*n+3*n*n
        for grid, scale in [(INT, 1), (FP, 6)]:
            x, y, z = (quant(t, 4*(n*n+1)*scale, grid) for t in (a, b, c))
            check(x*z <= y*y, "saturation")
    for a in (walsh([1]*8), haar(8, Random(314)), plane(8, 5, 12)):
        gram = times(a, trans(a))
        check(gram[0][0] > 0 and gram == [[x*gram[0][0] for x in row]
                                         for row in identity(8)], "orthogonality")
    check(walsh([1]*8)[0] == [1]*8, "DC convention")
    peaks = []
    for signs in product((-1, 1), repeat=8):
        peaks.append(max(abs(sum(row)) for row in walsh(signs)))
    check(peaks.count(8) == 16, "aligned signs")
    for a, b, c, h, i, j in product((-1, 0, 1, 2), repeat=6):
        det = a*b*c+2*h*i*j-a*j*j-b*i*i-c*h*h
        minors = (a, b, c, a*b-h*h, a*c-i*i, b*c-j*j, det)
        state = -1 if min(minors) < 0 else int(det > 0)
        check(inertia([[a, h, i], [h, b, j], [i, j, c]]) == state, "three minors")
    check(logits(walsh([1]*8), 8, ([1]*8, [-1]*8, [1]+[0]*7), INT) == (8, 0, 8),
          "flat box")
    for n, menu, b in ((17, (2, 3, 4, 8), 4), (4097, (4, 8, 12), 8)):
        w, r, budget = [n, 1], [F(1), F(1, 256)], 8*n+b
        low, near = water(w, r, menu, budget)
        check(low == (4, b) and near == (8, b+4), "continuous threshold")
        check(fill(low, w, r, menu, budget) == (4, b+4), "density trap")
        best, = optimum(w, menu, [budget], Loss((1, 2), 8, menu))
        check(best == (8, b), "trap optimum")
    menu = (2, 4, 8)
    for w in ((1, 1, 1), (2, 3, 5), (3, 1, 4)):
        scores = [F(x*x) for x in w]
        budgets = range(2*sum(w), 8*sum(w)+1)
        for b in budgets:
            floor, near = water(w, scores, menu, b)
            check(floor == (max(i for i in menu if i*sum(w) <= b),)*3, "water floor")
            check(near == (min(menu, key=lambda i: abs(i*sum(w)-b)),)*3, "midpoint")
        for power in (1, 2, 4, 8):
            loss = Loss((1, 2, 3), power, menu)
            plans = optimum(w, menu, budgets, loss)
            # Independent 160-bit intervals, direct enumeration. Resolve only exact ties.
            for b, plan in zip(budgets, plans):
                for alt in product(menu, repeat=3):
                    if alt == plan or dot(w, alt) > b:
                        continue
                    margin = sum(isqrt((1 << 320)//(i**power))*(4**(8-u)-4**(8-v))
                                 for i, u, v in zip((1, 2, 3), alt, plan))
                    check(margin > 3*4**8 or
                          (power != 1 and sum(F(4**(8-u)-4**(8-v), i**(power//2))
                                               for i, u, v in zip((1, 2, 3), alt, plan)) == 0),
                          "brute force")
    # Independent KKT query at each candidate boundary, without a sweep.
    w = (2, 3, 4)
    for power in (1, 2, 4, 8):
        scores = [F(1, i**power) for i in (1, 2, 3)]
        a = [r/(x*x) for r, x in zip(scores, w)]
        for b in range(18, 73):
            low, near = water(w, scores, menu, b)
            for i, score in enumerate(a):
                for left, right in zip(menu, menu[1:]):
                    for h, observed in ((2*right, low[i]), (left+right, near[i])):
                        tau = score/4**h
                        demand = F(1)
                        for c, x in zip(a, w):
                            demand *= min(16**8, max(16**2, c/tau))**x
                        passes = demand <= 16**b if h == 2*right else demand < 16**b
                        check(passes == (observed >= right), "independent demand")
    # Unit costs and contiguous menus recover prefix optimality.
    menu = tuple(range(2, 9))
    w = (1, 1, 1, 1)
    budgets = range(8, 33)
    for power in (1, 2, 4, 8):
        loss = Loss((1, 2, 3, 4), power, menu)
        r = [F(1, i**power) for i in range(1, 5)]
        for b, plan in zip(budgets, optimum(w, menu, budgets, loss)):
            greedy = fill((2,)*4, w, r, menu, b)
            check(loss.equal(greedy, plan) if loss.unit else loss.cost(greedy) == loss.cost(plan),
                  "unit prefix")
    return "path, grid, pivot, reflection, box, sweep and allocation controls passed"


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def match(given, expected):
    check(type(given) is bytes and given == encode(expected), "certificate mismatch")


def collect():
    return {f"{seed}/{d}": {"loop": loops(seed, d), "rotation": rotations(seed, d),
                            "budget": allocations(seed, d)}
            for seed in SEEDS for d in WIDTHS}


def main():
    args = sys.argv[1:]
    check(args in ([], ["--emit"], ["--test"]), "arguments")
    result = tests()
    if args == ["--test"]:
        print(result)
        return
    data = collect()
    if args != ["--emit"]:
        match(Path(__file__).with_name("certificate.json").read_bytes(), data)
    sys.stdout.buffer.write(encode(data))


if __name__ == "__main__":
    main()
