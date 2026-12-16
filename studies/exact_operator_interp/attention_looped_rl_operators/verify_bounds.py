"""Exact envelope, ternary routing, variance and reset checks. Python 3.11+."""

import hashlib
import json
from bisect import bisect_left
from collections import Counter, deque
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb
from pathlib import Path
from random import Random


class Failure(ValueError):
    pass


checks = Counter()
rejected = []


def check(group, condition, reason):
    if not condition:
        raise Failure(reason)
    checks[group] += 1


def expect_rejection(name, validator, *args):
    try:
        validator(*args)
    except Failure:
        rejected.append(name)
        return
    raise Failure("accepted corrupt claim " + name)


def stream(seed, name):
    return Random(f"{seed}/{name}")


# The primal test works with all competing inequalities, including equal slopes.
def strict(lines, j):
    a, b = lines[j]
    left = right = None
    for i, (c, d) in enumerate(lines):
        if i == j:
            continue
        if a == c:
            if b <= d:
                return False
        elif a > c:
            x = F(d - b, a - c)
            left = x if left is None else max(x, left)
        else:
            x = F(d - b, a - c)
            right = x if right is None else min(x, right)
    return left is None or right is None or left < right


def cross(p, q):
    return F(p[1] - q[1], q[0] - p[0])


def envelope(lines):
    top = {}
    for a, b in lines:
        top[a] = max(b, top.get(a, b))
    chain = []
    for p in sorted(top.items()):
        while len(chain) >= 2 and cross(*chain[-2:]) >= cross(chain[-1], p):
            chain.pop()
        chain.append(p)
    return chain


def value(lines, x):
    return max(a*x + b for a, b in lines)


def validate_vertices(lines, labels):
    chain = envelope(lines)
    unique = {i for i, p in enumerate(lines) if p in chain and lines.count(p) == 1}
    direct = {i for i in range(len(lines)) if strict(lines, i)}
    check("polygon", unique == direct == labels, "strict activity")


def support_radius(p, rivals):
    # Dual maximisation on the compact upper half of the l1 unit sphere.
    h = envelope(rivals)
    a, b = p
    angles = [F(0)] + [cross(u, v) for u, v in zip(h, h[1:])]
    gains = [(a*x + b - value(h, x))/(1 + abs(x)) for x in angles]
    return max(F(0), a - h[-1][0], h[0][0] - a, *gains) / 2


def segment_radius(p, rivals):
    # Closest point in the downward closure via every segment, no hull code.
    a, b = p
    choices = [(max(0, abs(a-c), b-d), a-c) for c, d in rivals]
    for (c, d), (e, f) in combinations(rivals, 2):
        slopes = [(a-c, c-e), (c-a, e-c), (b-d, d-f), (0, 0)]
        for (v, k), (w, l) in combinations(slopes, 2):
            if k != l:
                t = F(w-v, k-l)
                if 0 < t < 1:
                    choices.append((max(u + t*z for u, z in slopes), a-c + t*(c-e)))
    dist, offset = min(choices)
    return F(dist, 2), F(offset, 2)


def validate_radius(lines, j, claimed):
    rivals = lines[:j] + lines[j+1:]
    eps, h = segment_radius(lines[j], rivals)
    check("polygon", eps == claimed == support_radius(lines[j], rivals), "joint radius")
    check("polygon", (eps > 0) == strict(lines, j) and abs(h) <= eps, "zero radius")
    for scale in (F(0), F(255, 256), F(1)):
        shifted = [(a + scale*h*sign, b + scale*eps*sign)
                   for i, (a, b) in enumerate(lines) for sign in [1 if i != j else -1]]
        check("polygon", strict(shifted, j) == (eps > 0 and scale < 1), "attainment")


def thresholds(levels):
    return [(q, -q*q/2) for q in levels]


def chain_test(a, b, c, d):
    # relu(c relu(ax+b)+d), a,c>0. Count activation patterns separately.
    roots = {F(-b, a)}
    if d < 0:
        roots.add(F(-d-b*c, a*c))
    cuts = sorted(roots)
    points = [cuts[0]-1, cuts[-1]+1] + [(l+r)/2 for l, r in zip(cuts, cuts[1:])]
    patterns = {(a*x+b > 0, c*max(0, a*x+b)+d > 0) for x in points}
    poly = [(0, 0), (0, d), (a*c, b*c+d)]
    width = max(p[0] for p in poly) - min(p[0] for p in poly)
    return len(patterns), len(envelope(poly)), width


def polygon_checks():
    rng = stream(10, "poly")
    for _ in range(50):
        lines = [(F(rng.randint(-8, 8), 4), F(rng.randint(-12, 12), 8)) for _ in range(6)]
        validate_vertices(lines, {j for j in range(6) if strict(lines, j)})
        for j, p in enumerate(lines):
            validate_radius(lines, j, support_radius(p, lines[:j]+lines[j+1:]))
        qs = sorted(F(k, 16) for k in rng.sample(range(-32, 33), 6))
        scores = thresholds(qs)
        check("polygon", envelope(scores) == scores, "nearest-level bins")
        for l, r, u, v in zip(qs, qs[1:], scores, scores[1:]):
            check("polygon", cross(u, v) == (l+r)/2, "midpoint")
        for j in range(1, 5):
            eps = (qs[j]-qs[j-1])*(qs[j+1]-qs[j])/4
            for delta in (eps*F(15, 16), eps):
                moved = [(a, b + (-delta if i == j else delta))
                         for i, (a, b) in enumerate(scores)]
                check("polygon", strict(moved, j) == (delta < eps), "bias radius")
    generic = [chain_test(*args) for args in product((1, 2, 3), (-2, 1), (1, 2, 3), (1, 2))]
    degenerate = chain_test(1, 1, 1, 0)
    check("polygon", all(u == v == 2 for u, v, _ in generic), "nested activation cells")
    check("polygon", degenerate == (2, 2, 1), "duplicate constant null")
    check("polygon", chain_test(2, 1, 2, -1) == (3, 2, 4), "hidden boundary")
    check("polygon", cross((0, 0), (2, -3)) == F(3, 2), "edge breakpoint")
    return dict(generic=len(generic), mismatches=sum(u != w for u, _, w in generic),
                duplicate_null=degenerate, breakpoint_example=[str(cross((0, 0), (2, -3)))])


# Positive finite E4M3FN magnitudes, including zero. Index parity is LSB parity.
FP = [F(i, 512) for i in range(8)] + [
    F(8+i, 8)*F(2)**e for e in range(-6, 9) for i in range(7 if e == 8 else 8)]


def fp8(x):
    i = bisect_left(FP, abs(x))
    j = min({max(0, i-1), min(i, len(FP)-1)}, key=lambda k: (abs(FP[k]-abs(x)), k % 2))
    return FP[j] if x >= 0 else -FP[j]


def int4(x):
    return F(min(7, max(-8, round(4*x))), 4)


def hinge(units, x):
    return sum(w*max(0, x-t) for w, t in units)


def polygon_trial(seed, quant):
    q = sorted(F(k, 64) for k in stream(seed, "levels").sample(range(-96, 97), 12))
    lines = thresholds(q)
    rounded = [(quant(a), quant(b)) for a, b in lines]
    lost = {i for i in range(12) if not strict(rounded, i)}
    radii = [support_radius(p, lines[:i]+lines[i+1:]) for i, p in enumerate(lines)]
    magnitudes = [abs(a)+abs(b) for a, b in lines]
    noise = max(abs(x-y) for p, r in zip(lines, rounded) for x, y in zip(p, r))
    for i in sorted(lost):
        check("paired", noise >= radii[i], "false safety")

    def hits(scores):
        return len(lost.intersection(sorted(range(12), key=scores.__getitem__)[:len(lost)]))

    kept = envelope(rounded)
    null = sorted(rounded, key=lambda p: -sum(map(abs, p)))[:len(kept)]
    units = [(quant(b-a), quant((a+b)/2)) for a, b in zip(q, q[1:])]
    merged = Counter()
    for w, t in units:
        if w:
            merged[t] += w
    compressed = [(w, t) for t, w in merged.items()]
    naive = sorted(units, key=lambda p: -abs(p[0]))[:len(merged)]
    grid = [F(k, 32) for k in range(-64, 65)]
    score_loss = jump_loss = F(0)
    for x in grid:
        base = value(rounded, x)
        full = hinge(units, x)
        check("paired", base == value(kept, x) and full == hinge(compressed, x), "lossy merge")
        score_loss += (value(null, x)-base)**2
        jump_loss += (hinge(naive, x)-full)**2
    return dict(breaks_lost=12-len(kept), labels_lost=len(lost), radius_hits=hits(radii),
                magnitude_hits=hits(magnitudes), hinge_breaks_lost=11-len(merged),
                hull_mse=0, magnitude_mse=score_loss/len(grid),
                merge_mse=0, jump_magnitude_mse=jump_loss/len(grid))


# Witness data from the cited finite enumeration, decoded as -1, 0, 1.
WITNESSES = [
    "0 1 2",
    "00 01 12 22",
    "000 011 102 121 212 220",
    "0000 0111 0222 1021 1102 1210 2012 2120 2201",
    "01000 02222 10222 11021 11102 11210 20111 22012 22120 22201",
    "000000 011111 022222 102211 110221 111022 121102 122110 201122 211220 212201 220112 222011",
    "2001100 2112010 0201110 1212110 1021101 2110201 0121201 2012121 0222121 0200221 1022012 2101212 1221212 2000022 0122022 1210222",
    "00000000 00001111 00110212 00220021 01021202 11112112 11122002 11202011 11210020 02011120 12102100 12121121 02200222 02211201 12222210 20022210 20112201 20120121 21002222 21011020",
]
T = [3, 4, 6, 9, 10, 13, 16, 20]
ABC = (-1, 0, 1)
CUBE = list(product(ABC, repeat=8))


def decode(data):
    return [tuple(int(x)-1 for x in row) for row in data.split()]


def spectrum(book):
    return [[c.count(x) for x in ABC] for c in zip(*book)]


def separates(triple):
    return any(a != b and a != c and b != c for a, b, c in zip(*triple))


def validate_code(book, n, size):
    check("ternary", len(set(book)) == len(book) == size and
          all(len(w) == n and set(w) <= set(ABC) for w in book), "book shape")
    for triple in combinations(book, 3):
        count = sum(((x-y)*(y-z)*(z-x))**2 for x, y, z in zip(*triple))
        check("ternary", separates(triple) and count >= 4 and count % 4 == 0, "collision")
        check("ternary", sum(len(set(c)) == 3 for c in zip(*triple))*4 == count,
              "projection discriminant")


def brute_small(n, target):
    # Translate one row to zero and normalise the second by its Hamming weight.
    cube = list(product(range(3), repeat=n))
    legal = [[sum(1 << k for k, c in enumerate(cube) if separates((a, b, c)))
              for b in cube] for a in cube]

    def extend(rows, allowed):
        if len(rows) == target:
            return True
        while allowed.bit_count() >= target-len(rows):
            bit = allowed & -allowed
            j = bit.bit_length()-1
            allowed ^= bit
            rest = allowed
            for i in rows:
                rest &= legal[i][j]
            if extend(rows+[j], rest):
                return True
        return False

    return any(extend([0, k], legal[0][k]) for k in
               (cube.index((1,)*w+(0,)*(n-w)) for w in range(1, n+1)))


def tables():
    # Two columns of a hypothetical balanced 21-set.
    total = 0
    orbits = set()
    orders = list(permutations(range(3)))
    for a, b, c, d in product(range(7), repeat=4):
        mat = ((a, b, 7-a-b), (c, d, 7-c-d), (7-a-c, 7-b-d, a+b+c+d-7))
        if any(x < 0 or x > 6 for row in mat for x in row):
            continue
        total += 1
        orbits.add(min(tuple(M[i][j] for i in p for j in q)
                       for M in (mat, tuple(zip(*mat))) for p in orders for q in orders))
    return total, len(orbits)


def ternary_checks():
    profiles = []
    for n, m in enumerate(T, 1):
        book = decode(WITNESSES[n-1])
        validate_code(book, n, m)
        cols = spectrum(book)
        profiles.append(cols)
        if n <= 4:
            check("ternary", brute_small(n, m) and not brute_small(n, m+1), "small maximum")
        if n > 1:
            check("ternary", all(min(row) >= m-T[n-2] for row in cols), "puncture")
        incidences = sum(a*b*c for a, b, c in cols)
        check("ternary", incidences == sum(sum(len(set(c)) == 3 for c in zip(*t))
                                           for t in combinations(book, 3)), "coverage")
    census = tables()
    check("ternary", census == (606, 25), "balanced cell restrictions")
    check("ternary", sum(map(min, cols)) == 47 and sum(map(max, cols)) == 60, "zero range")
    # Distance twins, even the full Gram matrix can agree.
    yes = decode("000 012 021")
    no = decode("000 012 102")

    def gram(b):
        return [sum(x*y for x, y in zip(u, v)) for u, v in product(b, repeat=2)]

    check("ternary", gram(yes) == gram(no) and separates(yes) and not separates(no), "Gram twins")
    twins = [yes, no]
    check("ternary", [separates(t) for t in twins] == [True, False] and
          all(sum(x != y for x, y in zip(a, b)) == 2
              for t in twins for a, b in combinations(t, 2)), "distance twins")
    check("ternary", len({tuple(row) for row in cols}) > 1, "unequal profiles")
    return dict(capacities=T, exhaustive_through=4, upper_5_to_8="literature",
                balanced_tables_orbits=census, counts=profiles, incidence8=incidences)


def hamming_book(rng):
    # Two bits per coordinate. OR folds a mismatch onto the low bit.
    def pack(word):
        return sum((x+1) << (2*i) for i, x in enumerate(word))

    order = list(CUBE)
    rng.shuffle(order)
    packed = list(map(pack, order))
    nearest = [9]*len(order)
    selected = []
    for _ in range(20):
        i = nearest.index(max(nearest))
        selected.append(order[i])
        for j, v in enumerate(packed):
            xor = v ^ packed[i]
            dist = ((xor | (xor >> 1)) & 0x5555).bit_count()
            if dist < nearest[j]:
                nearest[j] = dist
    return selected


def shuffled(cols, rng):
    while True:
        for col in cols:
            rng.shuffle(col)
        book = list(zip(*cols))
        if len(set(book)) == 20:
            return book


# Follow-up to the sampled trial. Sum exact nearest-codeword error on the full cube.
def cube_error(book):
    dist = [33]*6561
    for w in book:
        dist[sum((x+1)*3**i for i, x in enumerate(w))] = 0
    stride = 1
    for _ in range(8):
        for start in range(0, 6561, 3*stride):
            for i in range(start, start+stride):
                a, b, c = dist[i], dist[i+stride], dist[i+2*stride]
                dist[i] = min(a, b+1, c+4)
                dist[i+stride] = min(a+1, b, c+1)
                dist[i+2*stride] = min(a+4, b+1, c)
        stride *= 3
    # CUBE uses the reverse digit order. Zero multiplicity is unchanged.
    for i in (0, 13, 121, 2011, 3280, 4103, 6560):
        check("population", dist[i] == min(sum((x-y)**2 for x, y in zip(CUBE[i][::-1], w))
                                            for w in book), "distance transform")
    return dict(uniform=sum(dist), sparse=sum(d*6**v.count(0) for d, v in zip(dist, CUBE)))


def ternary_trial(seed):
    tri = decode(WITNESSES[-1])
    sparse = []
    for col in zip(*tri):
        modal = max(ABC, key=col.count)
        sparse.append([0 if c == modal else modal if c == 0 else c for c in col])
    balanced = [list((-1,)*7+(0,)*7+(1,)*6) for _ in range(8)]
    books = dict(trifferent=tri, modal=list(zip(*sparse)),
                 random=stream(seed, "random").sample(CUBE, 20),
                 balanced=shuffled(balanced, stream(seed, "balance")),
                 matched=shuffled([list(c) for c in zip(*tri)], stream(seed, "match")),
                 hamming=hamming_book(stream(seed, "hamming")))
    rng = stream(seed, "queries")
    sources = {name: [tuple(rng.choice(alphabet) for _ in range(8)) for _ in range(128)]
               for name, alphabet in (("uniform", ABC), ("sparse", (-1, 1)+(0,)*6))}
    result = {}
    for name, book in books.items():
        check("paired", len(set(book)) == 20, "duplicate row")
        hits = sum(map(separates, combinations(book, 3)))
        fixed = max(a*b*c for a, b, c in spectrum(book))
        hmin = min(sum(x != y for x, y in zip(a, b)) for a, b in combinations(book, 2))
        errors = {key: sum(min(sum((x-y)**2 for x, y in zip(query, w)) for w in book)
                           for query in queries) for key, queries in sources.items()}
        check("paired", hits >= fixed, "adaptive coverage")
        if name in ("trifferent", "modal"):
            check("paired", hits == comb(20, 3) and F(hits, 1140) >= F(20, 56)-F(1, 100),
                  "routing gate")
        result[name] = dict(hits=hits, fixed=fixed, dmin=hmin,
                            population=cube_error(book), **errors)
    return result


def compound(A):
    idx = list(combinations(range(len(A)), 2))
    return [[A[i][k]*A[j][l] + A[i][l]*A[j][k] for k, l in idx] for i, j in idx]


def moments(M):
    sums = [sum(row) for matrix in (M, zip(*M)) for row in matrix]
    mean = sum(sums)/len(sums)
    dev = [s-mean for s in sums]
    return mean, sum(x*x for x in dev)/len(dev), dev


def norm_at_most(H, bound):
    # Schur complements of bound^2 I - H^T H. A zero diagonal needs a zero row.
    cols = list(zip(*H))
    B = [[(bound**2 if i == j else 0)-sum(x*y for x, y in zip(u, v))
          for i, u in enumerate(cols)] for j, v in enumerate(cols)]
    while B:
        d = B[0][0]
        if d < 0 or (not d and any(B[0])):
            return False
        B = [[z - (row[0]*w/d if d else 0) for z, w in zip(row[1:], B[0][1:])]
             for row in B[1:]]
    return True


def coefficient(n, m, t):
    b = F(n-1, n)
    gap = b+t*t*(m-b) - t*(n-2+2*t)/n
    return 1/(1+m)-t**4/gap


def validate_minimum(c):
    check("compound", coefficient(3, F(1), F(1, 2)) == c, "relaxed minimum")


def matrix_checks():
    validate_minimum(F(7, 20))
    stronger = F(7, 20)+F(7, 6400)
    check("compound", F(1, 24)+F(12, 100) < F(1, 6) and
          min(F(3, 8), F(5, 14)) > stronger, "uniform improvement")
    eligible = positive = near = 0
    for n in (3, 4):
        orders = list(permutations(range(n)))
        families = (combinations_with_replacement(orders, 3) if n == 3 else
                    ((tuple(range(n)), p, p[::-1]) for p in orders))
        cases = list(families)
        if n == 3:
            cases.extend([perm]*127+[swap] for perm in orders for swap in orders if perm != swap)
        for group in cases:
            A = [[F(sum(p[i] == j for p in group), len(group)) for j in range(n)] for i in range(n)]
            m, var, dev = moments(compound(A))
            R = sum((x-F(1, n))**2 for row in A for x in row)
            check("compound", m == F(n-1, n)+R/(n*(n-1)), "mean")
            check("compound", (m+var/(1+m))**2 <= m*m+var <= 1, "lower norm")
            for t in (F(1, 4), F(1, 2)):
                Tt = [[(1+t)/n-t*x for x in row] for row in A]
                if min(map(min, Tt)) < 0:
                    continue
                H = compound(Tt)
                mt, vt, dt = moments(H)
                eligible += 1
                positive += var > 0
                check("compound", m-mt == (1-t*t)*R/(n*(n-1)) and vt == t**4*var and
                      dt == [t*t*x for x in dev], "reflected deviations")
                if n == 3 and m >= F(99, 100) and var > 0:
                    near += 1
                    # Project both sides away from the uniform vector.
                    B = [[H[i][j]-sum(H[i])/3-sum(row[j] for row in H)/3+mt/3
                          for j in range(3)] for i in range(3)]
                    check("compound", norm_at_most(B, F(1, 6)), "near permutation")
                c = coefficient(n, m, t)
                check("compound", c >= F(7, 20), "coefficient")
                check("compound", norm_at_most(H, mt+(1/(1+m)-max(c, stronger))*var),
                      "singular bound")
    v = (1, -1, 0)
    A = [[F(2+i*j, 6) for i in v] for j in v]
    T1 = [[F(2, 3)-x for x in row] for row in A]
    variance = moments(compound(A))[1]
    check("compound", variance > 0 and T1 == [[row[1], row[0], row[2]]
                                               for row in A], "t=1 column permutation")
    check("compound", near > 0, "nonempty local test")
    return dict(admissible=eligible, nonconstant=positive, near=near, t1_variance=variance,
                relaxed_min=F(7, 20), proved_coefficient=stronger)


def walsh(x):
    z = list(x)
    k = 1
    while k < len(z):
        for i in range(0, len(z), 2*k):
            for j in range(i, i+k):
                z[j], z[j+k] = z[j]+z[j+k], z[j]-z[j+k]
        k *= 2
    return z


def dispersion(x):
    d = len(x)
    return F(d*sum(a*a for a in x)-sum(x)**2, d*d)


def mixer(x, group):
    # Store W x directly and normalise its squared coordinates by dimension.
    d = len(x)
    S = sum(v*v for v in x)
    sd = dispersion([v*v for v in x])
    total = 0
    for signs in product((-1, 1), repeat=d):
        y = [s*v for s, v in zip(signs, x)]
        z = walsh(y)
        check(group, sum(a*a for a in z) == d*S, "energy")
        total += d*sum(a**4 for a in z)-(d*S)**2
    mixed = F(total, (1 << d)*d**4)
    check(group, mixed == F(2*(S*S-sum(a**4 for a in x)), d*d), "Walsh fourth moment")
    return dict(diagonal=sd, walsh=mixed)


def sign_checks():
    count = 0
    for d in range(1, 13):
        for t in (F(1, 4), F(1, 2), F(1)):
            # Common denominator t.denominator. Compute variances with a single scaling.
            x = [(-1)**i*(t.denominator + t.numerator*(i % 3)) for i in range(d)]
            energy = sum(v*v for v in x)
            best = None
            for signs in product((-1, 1), repeat=d):
                z = [s*v for s, v in zip(signs, x)]
                check("sign", sum(v*v for v in z) == energy, "norm invariance")
                num = d*energy-sum(z)**2
                best = num if best is None else min(num, best)
                count += 1
            check("sign", F(best, d*d) == dispersion(list(map(abs, x))), "optimal sign")
        if d & (d-1) == 0:
            for j in range(12):
                mixer([((i+3)*(j+1)) % 9-4 for i in range(d)], "sign")
    check("sign", dispersion([1, 1]) == 0 < F(7, 20)*dispersion([1, -1]), "signed floor")
    check("sign", mixer([2, 0, 0, 0], "sign") == {"diagonal": 3, "walsh": 0},
          "single spike")
    check("sign", mixer([1, 1, 1, 1], "sign") == {"diagonal": 0, "walsh": F(3, 2)},
          "flat input")
    return count


def sign_trial(seed):
    rng = stream(seed, "activations")
    spike = [rng.choice(ABC) for _ in range(8)]
    spike[rng.randrange(8)] = rng.randrange(5, 13)
    flat = [rng.choice((-1, 1)) for _ in range(8)]
    return {k: mixer(x, "paired") for k, x in (("spike", spike), ("flat", flat))}


def controller(n, kind, edges=(), sink=1):
    states = tuple(range(n))
    if kind == "age":
        return [states, tuple(min(i+1, n-1) for i in states)]
    if kind == "cycle":
        return [states[1:]+(0,), states[:-1]+(0,)]
    swaps = [tuple(v if x == u else u if x == v else x for x in states) for u, v in edges]
    return swaps + [(sink,)+states[1:]]


def shortest(actions):
    full = frozenset(range(len(actions[0])))
    queue = deque([(full, ())])
    seen = {full}
    while queue:
        cur, word = queue.popleft()
        if len(cur) == 1:
            return word
        for j, a in enumerate(actions):
            nxt = frozenset(a[i] for i in cur)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, word+(j,)))
    return None


def image_size(actions, word):
    current = list(range(len(actions[0])))
    for j in word:
        current = [actions[j][x] for x in current]
    return len(set(current))


def validate_reset(actions, length, group="reset"):
    word = shortest(actions)
    check(group, word is not None and len(word) == length and image_size(actions, word) == 1,
          "reset threshold")
    return len(word)


def swap_distance(n, edges, sink):
    graph = [[] for _ in range(n)]
    for i, j in edges:
        graph[i].append(j)
        graph[j].append(i)
    dist = {0: 0}
    todo = deque([0])
    while todo:
        v = todo.popleft()
        for w in graph[v]:
            if w not in dist:
                dist[w] = dist[v]+1
                todo.append(w)
    if len(dist) != n:
        raise Failure("disconnected")
    return n-1+sum(dist.values())-dist[sink]


def reset_trial(seed, n=None):
    group = "paired" if n is None else "reset"
    rng = stream(seed, "controller")
    n = n or rng.randrange(4, 11)
    cycle = controller(n, "cycle")
    explicit = (1,)+((0,)*(n-1)+(1,))*(n-2)
    check(group, image_size(cycle, explicit) == 1, "explicit cyclic reset")
    result = dict(n=n, cycle=validate_reset(cycle, (n-1)**2, group),
                  age=validate_reset(controller(n, "age"), n-1, group))
    for name, edges, sink in (("star", [(0, i) for i in range(1, n)], 1),
                              ("path", [(i-1, i) for i in range(1, n)], 1),
                              ("tree", [(rng.randrange(i), i) for i in range(1, n)],
                               rng.randrange(1, n))):
        target = swap_distance(n, edges, sink)
        result[name] = validate_reset(controller(n, "swap", edges, sink), target, group)
    return result


def automata_checks():
    rows = [reset_trial(n, n) for n in range(2, 11)]
    for n in range(2, 9):
        for k in range(10):
            rng = stream(100*n+k, "graph")
            graph = {(rng.randrange(i), i) for i in range(1, n)}
            graph.update(e for e in combinations(range(n), 2) if rng.randrange(4) == 0)
            for sink in range(1, n):
                validate_reset(controller(n, "swap", sorted(graph), sink),
                               swap_distance(n, graph, sink))
    check("reset", shortest([(1, 2, 0), (1, 0, 2)]) is None, "permutation group")
    return rows


def validate_signal(diag, mixed, claimed):
    check("sign", (diag, mixed) == claimed, "dispersion pair")


def validate_observable(book, proposed):
    check("ternary", spectrum(book) == proposed, "column counts")


def mutations():
    expect_rejection("interior active", validate_vertices, [(0, 0), (1, -1), (2, 0)], {0, 1, 2})
    expect_rejection("collinear active", validate_vertices, [(0, 0), (1, 0), (2, 0)], {0, 1, 2})
    expect_rejection("duplicate survives", validate_vertices, [(0, 0), (0, 0)], {0})
    peak = [(0, 0), (1, 1), (2, 0)]
    expect_rejection("undivided radius", validate_radius, peak, 1, F(1))
    expect_rejection("bias only on tilted peak", validate_radius, [(0, 0), (1, 2), (2, 2)],
                     1, F(1, 2))
    expect_rejection("Hamming surrogate", validate_code, decode("000 011 101"), 3, 3)
    expect_rejection("Gram surrogate", validate_code, decode("000 012 102"), 3, 3)
    expect_rejection("row alias", validate_code, decode("0 0 2"), 1, 3)
    expect_rejection("wrong balance", validate_observable, decode(WITNESSES[-1]), [[7]*3]*8)
    expect_rejection("drop variance coefficient", validate_minimum, F(0))
    expect_rejection("inflate relaxed coefficient", validate_minimum, F(3, 8))
    spike = mixer([2, 0, 0, 0], "sign")
    expect_rejection("mixing preserves dispersion", validate_signal, spike["diagonal"],
                     spike["walsh"], (3, 3))
    expect_rejection("permutations reset", validate_reset, [(1, 2, 0), (1, 0, 2)], 4)
    expect_rejection("short cycle", validate_reset, controller(6, "cycle"), 24)
    expect_rejection("age off by one", validate_reset, controller(6, "age"), 6)
    expect_rejection("Walsh floor", validate_signal, spike["diagonal"], spike["walsh"],
                     (3, F(21, 20)))
    if len(set(rejected)) != 16:
        raise Failure("mutation coverage")


def total(rows):
    if isinstance(rows[0], dict):
        return {k: total([r[k] for r in rows]) for k in rows[0]}
    return sum(rows)


def paired(seeds):
    rows = [dict(seed=i, fp8=polygon_trial(i, fp8), int4=polygon_trial(i, int4),
                 books=ternary_trial(i), energy=sign_trial(i), reset=reset_trial(i))
            for i in seeds]
    sums = total(rows)
    sums.pop("seed")
    wins = {}
    for fmt in ("fp8", "int4"):
        wins[fmt] = {metric: sum(r[fmt][metric] > r[fmt][base] for r in rows)
                     for metric, base in [("radius_hits", "magnitude_hits"),
                                          ("magnitude_mse", "hull_mse"),
                                          ("jump_magnitude_mse", "merge_mse")]}
    for alt in ("random", "balanced", "matched", "hamming", "modal"):
        wins[alt] = {k: sum(r["books"]["trifferent"][k] < r["books"][alt][k]
                            for r in rows) for k in ("uniform", "sparse")}
        wins[alt]["population"] = {
            k: sum(r["books"]["trifferent"]["population"][k] < r["books"][alt]["population"][k]
                   for r in rows) for k in ("uniform", "sparse")}
    wins["walsh"] = {key: sum(r["energy"][key]["walsh"] < r["energy"][key]["diagonal"]
                              for r in rows) for key in ("spike", "flat")}
    return dict(sums=sums, seed_rows=rows, strict_wins=wins)


def main():
    exact = dict(polygon=polygon_checks(), ternary=ternary_checks(), matrix=matrix_checks(),
                 signs_enumerated=sign_checks(), horizons=automata_checks())
    check("polygon", len(FP) == 127 and FP[-1] == 448 and fp8(F(1, 1024)) == 0 and
          fp8(F(17, 16)) == 1 and fp8(F(-19, 16)) == F(-5, 4) and
          int4(F(-7, 8)) == -1 and int4(F(1, 8)) == 0, "rounding")
    mutations()
    if any(checks[group] < target for group, target in
           (("polygon", 300), ("ternary", 200), ("compound", 200), ("sign", 200), ("reset", 200))):
        raise Failure("insufficient exact checks")
    trials = paired(range(81001, 81021))
    payload = dict(exact=exact, checks=dict(checks), rejected=rejected, benchmark=trials,
                   conclusions=dict(mixed_volume="reject", adaptive_router="pass",
                                    gram_router="reject", diagonal_floor="reject",
                                    finite_controllers="pass", general_attention="reject"))
    data = (json.dumps(payload, sort_keys=True, indent=2, default=str)+"\n").encode()
    Path(__file__).with_name("BOUNDS_CERT.json").write_bytes(data)
    print(json.dumps(dict(checks=dict(checks), mutations=len(rejected),
                          sha256=hashlib.sha256(data).hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()
