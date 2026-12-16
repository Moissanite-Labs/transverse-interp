"""Direct rational replay by dense products, finite masks, cells and words."""

import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def transpose(x):
    return list(map(list, zip(*x, strict=True)))


def times(x, y):
    return [[sum(a * b for a, b in zip(row, col, strict=True))
             for col in transpose(y)] for row in x]


def combine(*terms):
    return [[sum(entries) for entries in zip(*rows, strict=True)]
            for rows in zip(*terms, strict=True)]


def scale(x, s):
    return [[a * s for a in row] for row in x]


def minus(x, y):
    return combine(x, scale(y, -1))


def eye(n):
    return [[int(i == j) for i in range(n)] for j in range(n)]


def solve(a, b):
    m = [list(map(Q, row + rhs)) for row, rhs in zip(a, b, strict=True)]
    for i, row in enumerate(m):
        pivot = row[i]
        require(pivot != 0, "zero pivot")
        row[:] = [v / pivot for v in row]
        for j, other in enumerate(m):
            if i != j:
                other[:] = [v - other[i] * u for u, v in zip(row, other, strict=True)]
    return [row[len(a):] for row in m]


L = [[3, 1], [1, 2]]
G = [[2, 1], [1, 2]]
EDITS = [[[1, -1], [2, -2]], [[4, 2], [-2, -1]], [[0, 1], [0, 1]]]


def inner(x, y, g=G):
    z = times(times(times(L, x), g), transpose(y))
    return z[0][0] + z[1][1]


def geometry():
    gram = [[inner(x, y) for y in EDITS] for x in EDITS]
    edit = combine(EDITS[0], scale(EDITS[1], -2), scale(EDITS[2], Q(1, 2)))
    g = [[2, 1, 1], [1, 3, 1], [1, 1, 2]]
    d = [[1, 2, -1], [-2, 1, 3]]
    u = [[1], [0], [0]]
    dual = solve(g, u)
    right = minus(d, times(times(d, u), solve(times(transpose(u), dual), transpose(dual))))
    euclid = minus(d, times(times(d, u), transpose(u)))
    v = [[0], [1]]
    left = minus(eye(2), times(v, solve(times(transpose(v), times(L, v)), times(transpose(v), L))))
    both = times(left, right)
    require(times(transpose(v), times(L, both)) == [[0, 0, 0]], "output constraint")
    for x in (right, both, euclid):
        require(times(x, u) == [[0], [0]], "anchor")
    for z in eye(6):
        probe = [z[:3], z[3:]]
        if times(probe, u) == [[0], [0]]:
            require(inner(minus(d, right), probe, g) == 0, "right normal equation")
            require(inner(minus(d, both), times(left, probe), g) == 0, "two sided")

    def cost(x):
        return inner(minus(d, x), minus(d, x), g)

    spectrum = []
    for n in range(2, 8):
        m = [[1 if i == j else Q(-1, 8) for j in range(n)] for i in range(n)]
        # Ones together with the n-1 differences span the space.
        diffs = [minus([e], [eye(n)[-1]])[0] for e in eye(n)[:-1]]
        lo = times(m, [[1]] * n)
        hi = times(diffs, m)[0][0]
        require(lo == [lo[0]] * n and times(diffs, m) == scale(diffs, hi), "spectrum")
        spectrum.append([n, lo[0][0], hi])
    # Square the two positive sides using pairs in Q[sqrt(2)].
    def square(a, b):
        return [a * a + 2 * b * b, 2 * a * b]

    diff = minus([square(4, -2)], scale([square(-2, 2)], 2))[0]
    require(3**2 > 2 * 2**2 and 2**2 < 2 * 2**2, "root interval")
    return dict(gram=gram, energy=inner(edit, edit), right=right, both=both,
                right_cost=cost(right), euclidean=cost(euclid), both_cost=cost(both),
                frozen_gap=cost(euclid) - cost(right), equicorrelation=spectrum,
                crossover=diff)


def votes(rows, trim=False, count=False):
    sparse = []
    for row in rows:
        keep = max(range(len(row)), key=lambda j: abs(row[j]))
        sparse.append([x if not trim or j == keep else 0 for j, x in enumerate(row)])
    result = []
    for col in transpose(sparse):
        ballot = sum((x > 0) - (x < 0) for x in col) if count else sum(col)
        winners = [x for x in col if x * ballot > 0]
        result.append(sum(winners, Q()) / max(len(winners), 1))
    return result


def heuristics():
    def losses(rows, **kw):
        avg = [sum(col, Q()) / len(rows) for col in transpose(rows)]
        return [1024 * (x - Q(1, 16)) ** 2 + y * y
                for x, y in (votes(rows, **kw), avg, [avg[0], 0])]

    pair = [[Q(1, 8), 1], [Q(-1, 16), 0]]
    conflict = [[Q(1, 16), 1], [Q(-1, 8), -1]]
    triple = [[Q(5, 16), 0], [Q(-1, 8), 0], [Q(-1, 8), 0]]
    mean = [[0, 0], [0, 0]]
    expected = Q()
    for mask in product((0, 1), repeat=8):
        prob = Q(2 ** sum(mask), 3**8)
        sample = [[sum(EDITS[a][i][j] * mask[4*a + 2*i + j] * Q(3, 2)
                       for a in range(2)) for j in range(2)] for i in range(2)]
        mean = combine(mean, scale(sample, prob))
        expected += prob * inner(sample, sample)
    require(mean == combine(*EDITS[:2]), "bias")
    raw = inner(mean, mean)
    require(expected > raw, "variance")
    scalar = sum(Q(2**x, 3) * (x * Q(3, 2))**2 for x in (0, 1))
    return dict(trim_sign=votes(pair, trim=True), trim_losses=losses(pair, trim=True),
                mass_losses=losses(conflict), strict_losses=losses(triple, count=True),
                scalar_dare=[1, scalar], dare=[raw, 2 * (expected - raw), expected])


def peak(row):
    return max(map(abs, row))


def sum_rows(rows):
    return [sum(col) for col in transpose(rows)]


def errors(rows, levels, signed=False):
    def quant(x):
        grid = [Q(i, levels[-1]) * peak(x) for i in levels]
        return [min(grid, key=lambda v: (abs(v - a), abs(v))) for a in x]

    true = sum_rows(rows)
    independent = sum_rows([quant(row) for row in rows])
    fused = quant(true)
    if signed:
        return fused[0] - independent[0]
    return [peak(minus([x], [y])[0]) for x, y in
            ((independent, true), (fused, true), (fused, independent))]


def widths():
    results = []
    for symmetric in (False, True):
        a = range(-4 + symmetric, 4)
        b = range(-8 + symmetric, 8)
        products = set(x * y for x in a for y in b)
        sums = {x + y + 8*z for x, y, z in product(products, repeat=3)}
        bits = next(w for w in range(1, 16)
                    if min(sums) >= -(1 << (w-1)) and max(sums) < 1 << (w-1))
        results.extend([max(sums), bits])
    return results


def commutators(levels):
    # For each attainable sum of codes keep the largest possible sum
    # of inputs in half-units, including whether its endpoint belongs.
    states = {0: (0, True)}
    maxima = []
    cells = list(zip(levels, levels[1:] + levels[-1:], strict=True))
    for k in range(1, 17):
        new = {}
        for total, (hi, closed) in states.items():
            for z, successor in cells:
                key = total + z
                endpoint = (hi + z + successor, closed and z >= 0)
                if key not in new or endpoint > new[key]:
                    new[key] = endpoint
        states = new
        if k > 1:
            # A positive commutator must reach some code above the bottom.
            best = max(k * c - total for total, (hi, closed) in states.items()
                       for lower, c in cells[:-1]
                       if hi > k * (lower + c)
                       or (hi == k * (lower + c) and closed and c <= 0))
            maxima.append(Q(best, levels[-1]))
    return maxima


def storage():
    out = {"carry": widths()}
    for fmt, positive in (("INT2", [0, 1]), ("INT3", list(range(4))),
                          ("INT4", list(range(8))), ("FP4", [0, 1, 2, 3, 4, 6, 8, 12])):
        levels = sorted(set(positive + [-v for v in positive]))
        gap, start = max((b-a, a) for a, b in zip(positive, positive[1:]))
        h = Q(gap, 2 * positive[-1])
        a = Q(start, positive[-1]) + h
        t = Q(1, 2 * positive[-1])
        d = Q(1, 512)
        sharp = []
        for r in (Q(1, 128), Q(1, 3), Q(1)):
            pair = [[Q(s, 2), r/2, (s*a - d)/2, r*a/2] for s in (1, -1)]
            require(peak(sum_rows(pair)) == r, "cancellation")
            sharp.append([r] + errors(pair, levels)[:2])
        # Exactly zero sum, unequal scales, three summands.
        weights = [(1 + d/a)/4] * 2 + [(1 - d/a)/2]
        rows = [[w if i == j else -w * v/(1-v) for j, v in enumerate(weights)]
                + [w * ((a if i < 2 else -a) - d)] for i, w in enumerate(weights)]
        require(peak(sum_rows(rows)) == 0 and errors(rows, levels)[0] >= h - d,
                "three-way cancellation")
        for x, y in product(range(-12, 13), repeat=2):
            pair = [[Q(1), Q(x, 12)], [Q(-1), Q(y, 12)]]
            i, f, c = errors(pair, levels)
            require(i <= 2*h and f <= h*peak(sum_rows(pair)) and c <= i + f,
                    "rounding envelope")
        out[fmt] = dict(range_gap=errors([[1, 0], [0, Q(1, 32)]], levels),
                        commutator_max=commutators(levels),
                        signed_first=errors([[1, t], [t, 1]], levels, signed=True),
                        aligned=errors([[1, t], [t, 1]], levels),
                        cancelling=[errors([[1, t], [-1, t]] * (k//2), levels)
                                    for k in (2, 4, 8, 16)], half_gap=h, sharp=sharp)
    return out


def power(x, n):
    value = eye(2)
    for _ in range(n):
        value = times(x, value)
    return value


def derivative(x, e, n):
    return combine(*(times(times(power(x, j), e), power(x, n-1-j)) for j in range(n)))


def comm(x, y):
    return minus(times(x, y), times(y, x))


def loops():
    jordan, diagonal, cross_gram = [], [], []
    base = [[1, 2], [0, 1]]
    step = [[0, 0], [Q(1, 8), 0]]
    normal = [[Q(1, 2), 0], [0, Q(-1, 2)]]
    for t in range(1, 10):
        words = []
        for flags in product((0, 1), repeat=t):
            if any(flags):
                word = eye(2)
                for bit in flags:
                    word = times(word, step if bit else base)
                words.append((sum(flags), word))
        first = derivative(base, step, t)
        full = minus(power(combine(base, step), t), power(base, t))
        require(combine(*(w for n, w in words if n == 1)) == first, "one insertion")
        require(combine(*(w for _, w in words)) == full, "all insertions")
        require(comm(base, first) == comm(power(base, t), step), "Sylvester")
        jordan.append([t, first, full])
        other = derivative(base, [[0, 1], [0, 0]], t)
        xy = times(scale(first, 8), transpose(other))
        cross_gram.append(xy[0][0] + xy[1][1])
        same = derivative(normal, [[1, 0], [0, 0]], t)
        cross = derivative(normal, [[0, 1], [0, 0]], t)
        diagonal.append([same[0][0], cross[0][1]])

    j = [[Q(1, 2), Q(15, 8)], [0, Q(1, 2)]]
    residual = minus(eye(2), j)
    v = [[4], [1]]
    u = [[1], [4]]
    radius = times(residual, v)[0][0]
    require(times(residual, v) == scale(u, radius), "right singular vector")
    require(times(transpose(residual), u) == scale(v, radius), "left singular vector")
    require(times(residual, [[-1], [4]]) == scale([[-4], [1]], 2), "other singular value")
    delta = scale(times(u, transpose(v)), radius / 17)
    require(times(combine(j, delta), v) == v, "rank one boundary")
    direction = [[0, 0], [Q(2, 15), 0]]
    require(times(combine(j, direction), [[15], [4]]) == [[15], [4]], "corner boundary")
    return dict(jordan=jordan, diagonal=diagonal, cross_gram=cross_gram,
                radii=[1 - normal[0][0], direction[1][0], radius])


def check(expected, actual, path):
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and expected.keys() == actual.keys(), path)
        for name, value in actual.items():
            check(expected[name], value, path + "." + name)
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(expected) == len(actual), path)
        for j, item in enumerate(actual):
            check(expected[j], item, f"{path}[{j}]")
    else:
        require(isinstance(actual, (int, Q)) and str(actual) == expected, path)


if __name__ == "__main__":
    source = Path(__file__).with_name("certificate.json")
    check(json.loads(source.read_bytes()), dict(geometry=geometry(), heuristics=heuristics(),
                                                storage=storage(), loops=loops()), "certificate")
    print("PASS dense operators, 256 masks, 2500 grid pairs, aligned products and loop words")
