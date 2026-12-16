"""Exact checks for storage, decisions and protected edits. Stdout is canonical JSON."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from random import Random
import json


checks = Counter()
controls = []


def require(ok, name):
    if not ok:
        raise ValueError(name)
    checks[name] += 1


def reject(claim, name):
    require(not claim, 'negative control')
    controls.append(name)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def pow2(n):
    return Q(2)**n


# (precision, min normal exponent, largest positive finite code value).
# Integer grids have unit spacing, and exclude the unmatched negative endpoint.
FORMATS = {
    'E2M1': (2, 0, 6), 'E5M2': (3, -14, 57344), 'E4M3': (4, -6, 448),
    **{n: (p, lo, (2-pow2(1-p))*pow2(1-lo))
       for n, p, lo in [('BF16', 8, -126), ('FP16', 11, -14),
                        ('FP32', 24, -126), ('FP64', 53, -1022)]},
    **{'INT'+str(b): (0, 0, 2**(b-1)-1) for b in (2, 3, 4)}
}


def quant(z, fmt):
    p, lo, cap = fmt
    if not 0 <= z < cap:
        if z < 0:
            raise ValueError('positive grid')
        return Q(cap)
    if not p:
        return Q(round(z))
    e = z.numerator.bit_length()-z.denominator.bit_length()
    e -= int(z < pow2(e))
    unit = pow2(max(lo, e)+1-p)
    return round(z/unit)*unit


def floor_ray(diag, off, eps, fmt):
    """Find the first rank strictly above stored off-diagonal plus erosion."""
    p, lo, cap = fmt
    threshold = quant(off, fmt)+eps
    if quant(diag, fmt) > threshold:
        return Q(0), True
    if threshold >= cap:
        return None
    def code(rank):
        if not p:
            return Q(rank)
        block = 2**(p-1)
        binade, frac = divmod(rank, block)
        if not binade:
            return frac*pow2(lo+1-p)
        return (block+frac)*pow2(lo+binade-p)
    left, right = 0, 1
    while code(right) <= threshold:
        right *= 2
    while right-left > 1:
        mid = (left+right)//2
        if code(mid) <= threshold:
            left = mid
        else:
            right = mid
    return (code(left)+code(right))/2-diag, right % 2 == 0


def safe(a, h, odd):
    return a > h or (odd and a == h)


def optimum(peak2, b, s):
    return peak2/(3*4**b*s)


def excess(modes, s, a, star):
    return sum(s*l*l*(a-star)**2/((l+a)**2*(l+star)) for l in modes)


def formats():
    out = {}
    for name, fmt in FORMATS.items():
        p, lo, cap = fmt
        cells = []
        if p:
            # binade interior, binade start, minimum normal and least subnormal
            for e in sorted({lo, 1}):
                g = pow2(e+1-p)
                cells += [(pow2(e), g if e == lo else g/2, g, False),
                          (pow2(e)+g, g, g, True)]
            gap = pow2(lo+1-p)
            cells.append((gap, gap, gap, True))
        else:
            cells = [(Q(i), Q(1), Q(1), bool(i % 2)) for i in range(1, cap)]
        # Saturation is a genuinely empty feasible set, including INT2 at rank one.
        gap = pow2(2-p) if name == 'E2M1' else Q(1)
        dcap = gap/16 if not p else pow2(lo-p-2)
        require(quant(Q(cap)-dcap, fmt) == quant(2*Q(cap), fmt), 'saturation')
        if not p and cap == 1:
            # Additional INT2 case starts with the off-diagonal already zero.
            require(quant(Q(1, 4), fmt) < quant(Q(7, 4), fmt), 'initially PD')
        require(floor_ray(cap+dcap, cap-dcap, 0, fmt) is None, 'no finite floor')
        require(floor_ray(Q(1), Q(0), Q(0), fmt) == (0, True), 'zero floor')
        records = []
        for c, left, right, odd in cells:
            cliff = min(left, right)/2
            for r in [Q(1, 2), Q(1), Q(3, 2)]:
                d = cliff*r
                pd = quant(c+d, fmt) > quant(c-d, fmt)
                require(pd == (r > 1 or (r == 1 and odd)), 'unshifted cliff')
            d = cliff/2
            h = right/2-d
            require(floor_ray(c+d, c-d, 0, fmt) == (h, odd), 'rank inversion')
            for eps in (right/2, right, 3*right):
                ray = floor_ray(c+d, c-d, eps, fmt)
                if ray is None:
                    require(c+eps >= cap, 'erosion empty')
                    continue
                z, closed = ray
                for test in (z-right/16, z, z+right/16):
                    require((quant(c+d+test, fmt)-c > eps) == safe(test, z, closed),
                            'erosion midpoint')
            tick = h/8
            modes = (2*c, 2*d)
            # Positive diagonal and determinant, computed after entrywise storage.
            def stored(a):
                return quant(c+d+a, fmt)**2 > quant(c-d, fmt)**2
            k = next(i for i in range(18) if stored(i*tick))
            require(k == 8 + int(not odd), 'least tick')
            trials = []
            for b in (1, 2, 3, 4, 8, 16, 32):
                for s in (Q(1), Q(1, 3*4**b)/h):
                    star = optimum(Q(1), b, s)
                    for a in (star, h, h-tick, h+tick):
                        require(stored(a) == safe(a, h, odd), 'endpoint')
                    z = 3*4**b*s*h
                    require(stored(star) == (1 > z or (z == 1 and odd)), 'crossover')
                    v = Q(1, 3*4**b)
                    def risk(a):
                        return sum(l*(s*a*a+v*l)/(l+a)**2 for l in modes)
                    for a in (h, max(star, k*tick)):
                        require(risk(a)-risk(star) == excess(modes, s, a, star),
                                'risk difference')
                    if s == 1:
                        trials.append([b, stored(star), excess(modes, s, max(star, h), star)])
            records.append(dict(centre=c, d=d, infimum=h, included=odd, first_tick=k,
                                bit_pd_infimal_excess=trials))
        out[name] = dict(cells=records, saturated='infeasible')
    return out


def walsh(x):
    a, b, c, d = x
    return [Q(z, 2) for z in (a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d)]


def peaks(seed):
    rng = Random(seed)
    mixed = [rng.randrange(1, 9) for _ in range(4)]
    results = {}
    # E2M1 at c=2, d=1/8. Choose 3*4^b*s*h=2, between 1 and 4.
    fmt = FORMATS['E2M1']
    h, b = Q(3, 8), 2
    s = Q(2, 3*4**b)/h
    for name, x in [('spike', [2, 0, 0, 0]), ('flat', [1]*4), ('mixed', mixed)]:
        peak = max(x)**2
        energy = dot(x, x)
        def pd(u):
            a = optimum(Q(u), b, s)
            ok = quant(Q(17, 8)+a, fmt) > quant(Q(15, 8), fmt)
            require(ok == (u > 2), 'shifted crossover')
            return ok
        base = pd(peak)
        total = Q(0)
        counts = Counter()
        for signs in product((-1, 1), repeat=4):
            z = [i*j for i, j in zip(x, signs)]
            y = walsh(z)
            require(dot(y, y) == energy and walsh(y) == z, 'orthogonality')
            total += sum((u*u-Q(energy, 4))**2 for u in y)/4
            top = max(u*u for u in y)
            counts['smaller' if top < peak else 'larger' if top > peak else 'same'] += 1
            if pd(top) != base:
                counts['lost_PD' if base else 'gained_PD'] += 1
        expected = Q(2*(energy**2-sum(u**4 for u in x)), 16)
        require(total/16 == expected, 'fourth moment')
        results[name] = dict(x=x, expected_variance=expected, counts=counts)
    return results


# Each line owns a bit group and an independent square of radius r_i.
PAIRS = [(0, 1), (0, 2), (1, 2)]


def radius(point, rivals):
    # Distance to a segment plus downward ray. A convex max of three affine
    # functions is minimised at an endpoint or a pairwise crossing.
    (a, b), (c, d) = rivals
    x, y = point
    lines = [(a-x, c-a), (x-a, a-c), (y-b, b-d)]
    ts = {Q(0), Q(1)}
    for (u, v), (w, z) in combinations(lines, 2):
        if v != z:
            ts.add(Q(w-u, v-z))
    return min(max(u+t*v for u, v in lines) for t in ts if 0 <= t <= 1)/2


def strict_ray(ineq):
    # Exists t >= 0 with a*t+b > 0 for every row, by interval intersection.
    lower, upper = Q(0), None
    for a, b in ineq:
        if not a and b <= 0:
            return False
        if a > 0:
            lower = max(lower, -b/a)
        if a < 0:
            upper = -b/a if upper is None else min(upper, -b/a)
    return upper is None or lower < upper


def joint(lines, pairs):
    margins = {pair: value for pair, value in zip(PAIRS, pairs, strict=True)}
    def exposed(i, sign):
        a, b = lines[i]
        rows = []
        for j, (c, d) in enumerate(lines):
            if i != j:
                r = margins[tuple(sorted((i, j)))]
                rows.append((sign*(a-c)-r, b-d-r))
        return strict_ray(rows)
    return all(exposed(i, 1) or exposed(i, -1) for i in range(3))


def geom(lines, rs):
    # Independent primal oracle. At mixture t of the two rival boxes,
    # can the target box be covered from above at some common slope?
    for i, (x, y) in enumerate(lines):
        j, k = [z for z in range(3) if z != i]
        def constraints(l):
            a, b = lines[l]
            r = rs[i]+rs[l]
            return (a-x-r, x-a-r, y-b-r)
        low, high = Q(0), Q(1)
        for u, v in zip(constraints(j), constraints(k), strict=True):
            if u > 0 and v > 0:
                low = Q(2)
                break
            if u > 0:
                low = max(low, u/(u-v))
            if v > 0:
                high = min(high, -u/(v-u))
        if low <= high:
            return False
    return True


def pair_sums(rs):
    return tuple(rs[i]+rs[j] for i, j in PAIRS)


def dp(weights, scales, menu):
    # Equal sufficient statistics have identical continuations. Retain
    # the cheapest prefix and a lexicographic witness, even on sparse menus.
    table = {((0, 0, 0), 0): (0, ())}
    for i, (w, c) in enumerate(zip(weights, scales, strict=True)):
        nxt = {}
        for (sums, peak), (cost, bits) in table.items():
            for b in menu:
                r = c*pow2(-b)
                key = (tuple(z+r*(i in p) for z, p in zip(sums, PAIRS, strict=True)),
                       max(peak, r))
                candidate = cost+w*b, bits+(b,)
                nxt[key] = min(candidate, nxt.get(key, candidate))
        table = nxt
    return table


def budget(seed):
    rng = Random(seed+1000)
    weights = [rng.randint(1, 4) for _ in range(3)]
    scales = [Q(rng.randint(1, 4), 2) for _ in range(3)]
    h = Q(rng.randint(1, 5), 8)
    lines = [(-1, 0), (0, h), (1, 0)]
    queries = [-3*h, 3*h]
    if seed % 2:
        queries.append(Q(0))
    radii = [radius(p, lines[:i]+lines[i+1:]) for i, p in enumerate(lines)]
    require(radii == [Q(1, 2), h/2, Q(1, 2)], 'distance')
    rho = min(radii)
    require(not joint(lines, (2*rho,)*3) and joint(lines, (rho,)*3), 'deletion equality')
    rows = []
    for x in queries:
        scores = [a*x+b for a, b in lines]
        i = scores.index(max(scores))
        for j in range(3):
            if j != i:
                rows.append((x, i, j, scores[i]-scores[j], PAIRS.index(tuple(sorted((i, j))))))
    menu = (1, 2, 3, 4, 6)
    table = dp(weights, scales, menu)
    best = [[], [], []]
    for (sums, peak), candidate in table.items():
        if all(gap > (1+abs(x))*sums[k] for x, _, _, gap, k in rows):
            best[0].append(candidate)
            if joint(lines, sums):
                best[1].append(candidate)
            if peak < rho:
                best[2].append(candidate)
    truth = [[], [], []]
    signs = list(product((-1, 1), repeat=4))
    for bits in product(menu, repeat=3):
        rs = [Q(c, 2**b) for c, b in zip(scales, bits, strict=True)]
        candidate = dot(weights, bits), bits
        survives = geom(lines, rs)
        require(survives == joint(lines, pair_sums(rs)), 'primal dual')
        passes = True
        for x, i, j, gap, _ in rows:
            adverse = max((a*x+b)*rs[i]-(c*x+d)*rs[j] for a, b, c, d in signs)
            require(adverse == (1+abs(x))*(rs[i]+rs[j]), 'box corners')
            passes &= adverse < gap
        if passes:
            truth[0].append(candidate)
            if survives:
                truth[1].append(candidate)
            if max(rs) < rho:
                truth[2].append(candidate)
    require([sorted(t) for t in best] == [sorted(t) for t in truth], 'all feasible menus')
    opt = [min(t) for t in best]
    for t, (cost, bits) in zip(truth, opt, strict=True):
        require(dot(weights, bits) <= cost and not any(c <= cost-1 for c, _ in t),
                'threshold and no overflow')
    return dict(weights=weights, scales=scales, h=h, queries=queries, radii=radii,
                fixed=opt[0], both=opt[1], envelope=opt[2])


def width(b, shifts):
    return ((2**b-1)*sum(2**d for d in shifts)).bit_length()


def winners(scores):
    return tuple(i for i, s in enumerate(scores) if s == max(scores))


def carry(seed):
    rng = Random(seed+2000)
    counts = Counter()
    for b in (2, 3, 4):
        for ds in [(0, 0, 0), (0, 1, 1), (0, 1, 2), (0, 2, 2, 2)]:
            bits = width(b, ds)
            base = b+max(ds)
            factors = [1 << d for d in ds]
            bound = dot(factors, [2**b-1]*len(ds))
            require(2**(bits-1) <= bound < 2**bits and
                    0 <= bits-base <= (len(ds)-1).bit_length(), 'minimal width')
            for _ in range(24):
                scores = [sum(f*rng.randrange(2**b) for f in factors) for _ in range(3)]
                for tag, n in [('naive', base), ('full', bits)]:
                    reduced = [s % 2**n for s in scores]
                    counts[tag+'_wrap'] += int(scores != reduced)
                    counts[tag+'_changed'] += int(winners(scores) != winners(reduced))
                    counts[tag+'_tie_changed'] += int(winners(scores) != winners(reduced)
                                                       and len(winners(scores)) > 1)
                counts['cases'] += 1
                counts['tie'] += int(len(winners(scores)) > 1)
    require(counts['full_wrap'] == 0, 'carry')
    return counts


# Length-eight witness from the companion trifference study, digits translated by -1.
BOOK = [tuple(int(c)-1 for c in s) for s in (
    '00000000 00001111 00110212 00220021 01021202 11112112 11122002 '
    '11202011 11210020 02011120 12102100 12121121 02200222 02211201 '
    '12222210 20022210 20112201 20120121 21002222 21011020').split()]


def rainbow(col):
    a, b, c = col
    return ((a-b)*(b-c)*(c-a))**2//4


def drift(a, row, y):
    u = Q(dot(row, y), a)
    return a*u*u


def shield(seed):
    rng = Random(seed+3000)
    a = rng.randint(1, 5)
    row = tuple(rng.choice((-1, 0, 1)) for _ in range(8))
    costs = []
    for y in BOOK:
        # A=[a], B=row, D=9I. Cauchy gives S >= I.
        x = rng.randint(-5, 5)
        by = dot(row, y)
        lift = -Q(by, a)
        def direct(z):
            return a*z*z+2*z*by+9*dot(y, y)
        cost = drift(a, row, y)
        require(direct(x) == 9*dot(y, y)-cost+a*(x-lift)**2, 'Schur')
        require(cost == direct(0)-direct(lift) and (cost == 0) == (by == 0), 'shield')
        require(cost == drift(a, row[::-1], y[::-1]) == drift(a, row, [-i for i in y]),
                'basis and sign')
        # Projection of an actual row proposal by N, conjugated by a 3-4-5 rotation.
        def rot(t, v):
            return [Q(3*t-4*v[0], 5), Q(4*t+3*v[0], 5), *v[1:]]
        p = rot(1, [0]*8)
        proposal = rot(x, y)
        edit = [e-dot(proposal, p)*k for e, k in zip(proposal, p)]
        require(dot(edit, p) == 0 and edit == rot(0, y), 'right projection')
        costs.append(cost)
    nulls = sum(z == 0 for z in costs)
    require(all(drift(a, [0]*8, y) == 0 for y in BOOK), 'zero coupling')
    count = Counter()
    for ids in combinations(range(len(BOOK)), 3):
        triple = [BOOK[i] for i in ids]
        cols = list(zip(*triple))
        rich = [j for j, col in enumerate(cols) if rainbow(col)]
        require(len(rich) == sum(len(set(c)) == 3 for c in cols) > 0, 'rainbow count')
        count['incidences'] += len(rich)
        mask = [costs[i] > 0 for i in ids]
        group = 'mixed' if len(set(mask)) > 1 else 'homogeneous'
        count[group] += 1
        count[group+'_informed'] += 1
        count[group+'_scan'] += rich[0]+1
        count[group+'_random_coordinate'] += next(k for k, j in
            enumerate(rng.sample(range(8), 8), 1) if j in rich)
        # Once identified, look up the independently computed motion class.
        lookup = dict(zip(cols[rich[0]], mask))
        require([lookup[v[rich[0]]] for v in triple] == mask, 'motion lookup')
        if group == 'mixed':
            eligible = [j for j, col in enumerate(cols)
                        if all(mask[l] == mask[m] or col[l] != col[m]
                               for l, m in combinations(range(3), 2))]
            require(set(rich) <= set(eligible), 'class separation')
            count['mixed_binary_random_coordinate'] += next(k for k, j in
                enumerate(Random(seed*10000+count[group]).sample(range(8), 8), 1)
                if j in eligible)
        binary = False
        for k in range(1, 9):
            r = [rng.randrange(-1, 2) for _ in range(8)]
            scores = [dot(r, v) for v in triple]
            if group == 'mixed' and not binary and all(mask[l] == mask[m] or
                    scores[l] != scores[m] for l, m in combinations(range(3), 2)):
                binary = True
                count['mixed_binary_random_dense'] += k
            if len(set(scores)) == 3:
                break
        else:
            count[group+'_failed'] += 1
        if group == 'mixed' and not binary:
            count['mixed_binary_failed'] += 1
            count['mixed_binary_random_dense'] += 8
        count[group+'_random_dense'] += k
    require(count['incidences'] == 2320, 'book coverage')
    return dict(A=a, B=row, zero=nulls, costs=costs, probes=count)


def controls_suite():
    e2 = FORMATS['E2M1']
    reject(quant(Q(5, 2), e2) > 2, 'even midpoint ejects')
    reject(quant(Q(7, 2), e2) == 3, 'odd midpoint collapses')
    reject(quant(Q(10), FORMATS['INT2']) > 1, 'saturation always repairable')
    reject(max(walsh([1]*4)) <= 1, 'flat peak cannot grow')
    reject(max(walsh([2, 0, 0, 0])) >= 2, 'spike cannot shrink')
    reject(max(walsh([3, 1, 1, 1])) < 3, 'strict shrink for any nonflat vector')
    reject(joint([(-1, 0), (0, 1), (1, 0)], (1, 1, 1)), 'deletion tie survives')
    # Independent intercept errors +/-1 on scores (1,0) allow a reversal.
    # A shared offset never affects their difference.
    reject(any(1+u <= v for u, v in [(z, z) for z in (-1, 0, 1)]),
           'a shared offset attains the independent reversal')
    reject(1-1 > 0+1, 'independent errors always cancel')
    # The two strict winners at x=+/-1 persist somewhere after shifting
    # a bias by 1/8, but the decision at 1/16 changes.
    reject(winners([0, Q(1, 16)]) == winners([Q(1, 8), Q(1, 16)]),
           'exposure guarantees pointwise labels')
    # A capped ramp has decreasing slope at one. Test Jensen at 0,1,2.
    ramp = lambda x: max(0, x)-max(0, x-1)
    reject(2*ramp(1) <= ramp(0)+ramp(2), 'single hull for capped ramp')
    reject(winners([4, 4, 3]) == winners([0, 0, 3]), 'two-bit sums preserve top ties')
    reject(winners([4, 0]) == winners([0, 0]), 'two-bit sums preserve singleton')
    reject(drift(1, [1, -1], [1, 1]) > 0, 'nonzero coupling moves every edit')
    reject(drift(1, [1, 1], [1, 1]) == 0, 'projecting removes the price')
    reject(drift(1, [1, 1], [1, 1]) == drift(1, [1, -1], [1, 1]),
           'same directions imply same price')
    triple = [(0, 0), (1, 1), (-1, -1)]
    reject(len({dot([1, -1], t) for t in triple}) == 3, 'rainbow forces distinct lifts')
    reject(any(rainbow(col) for col in zip((0, 0), (0, 1), (1, 0))),
           'any distinct ternary triple has a probe')
    # Span of (1,-1) escapes through a positive-part map.
    reject(dot((1, 1), (1, 0)) == 0, 'linear invariance implies nonlinear closure')


def main():
    grids = formats()
    rows = []
    totals = {k: Counter() for k in ('carry', 'probes', 'cost_gaps', 'spike', 'flat', 'mixed')}
    for seed in range(22001, 22021):
        pk, bits, sums, edits = peaks(seed), budget(seed), carry(seed), shield(seed)
        rows.append(dict(seed=seed, peaks=pk, budget=bits, carry=sums, edits=edits))
        totals['carry'].update(sums)
        totals['probes'].update(edits['probes'])
        for k, v in pk.items():
            totals[k].update(v['counts'])
        for low, high in [('fixed', 'both'), ('both', 'envelope')]:
            gap = bits[high][0]-bits[low][0]
            require(gap >= 0, 'nested feasible sets')
            totals['cost_gaps'][high+'_positive'] += int(gap > 0)
            totals['cost_gaps'][high+'_total'] += gap
    controls_suite()
    print(json.dumps(dict(grids=grids, rows=rows, totals=totals, checks=checks,
                          controls=controls), sort_keys=True, indent=2, default=str))


if __name__ == '__main__':
    main()
