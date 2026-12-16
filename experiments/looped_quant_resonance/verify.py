"""Finite rational witnesses. Every comparison runs under optimisation."""
from fractions import Fraction as F
from itertools import product
import json
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
from math import comb

I = (1, 0, 0, 1)
N = (0, 1, 0, 0)
Z = (0, 0, 0, 0)


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(c, a):
    return tuple(c*x for x in a)


def diff(a, b):
    return plus(a, scale(-1, b))


def mul(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h


def transpose(a):
    return a[0], a[2], a[1], a[3]


def apply(a, x):
    return a[0]*x[0]+a[1]*x[1], a[2]*x[0]+a[3]*x[1]


def det(a):
    return a[0]*a[3] - a[1]*a[2]


def resolvent(a, z):
    u, v, w, x = diff(scale(z, I), a)
    return scale(F(1, u*x-v*w), (x, -v, -w, u))


def schur(a):
    d = det(a)
    return abs(a[0]+a[3]) < 1+d and d < 1


def word(seq):
    p = I
    for x in seq:
        p = mul(x, p)
    return p


def power(x, n):
    return word([x]*n)


def ordered_path(seq):
    # Independent oracle, sum scalar products over every path of indices.
    out = []
    for i, j in product(range(2), repeat=2):
        total = 0
        for mids in product(range(2), repeat=len(seq)-1):
            indices = (j,) + mids + (i,)
            term = 1
            for t, matrix in enumerate(seq):
                term *= matrix[2*indices[t+1] + indices[t]]
            total += term
        out.append(total)
    return tuple(out)


def first_loss(a, b, x, threshold, cap, tie_loses):
    y = x
    for t in range(1, cap + 1):
        x, y = apply(a, x), apply(b, y)
        if x[0] > threshold and (y[0] < threshold or (tie_loses and y[0] == threshold)):
            return t
    return "censored"


def formats():
    return {
        "FP4": tuple(F(i, 16) for i in (0, 1, 2, 3, 4, 6, 8, 12)),
        "FP8": tuple(F(i, 2**18) for i in range(8)) + tuple(
            F(8 + i, 2**(12-e)) for e in range(-6, 9) for i in range(8)
            if (e, i) != (8, 7)),
        "INT4": tuple(F(5*i, 64) for i in range(8)),
        "INT3": tuple(F(3*i, 16) for i in range(4)),
    }


def nearest(a, grid):
    k = min(range(len(grid)), key=lambda i: (abs(grid[i]-abs(a)), i % 2))
    return grid[k] if a >= 0 else -grid[k]


def operator_cases():
    a = (F(3, 4), 1, 0, F(3, 4))
    e = scale(F(1, 16), transpose(N))
    b = plus(a, e)
    yield "defective stable", schur(a), True
    yield "tiny bridge ejects", schur(b), False
    yield "unit root", det(diff(I, b)), 0
    r = resolvent(a, 1)
    yield "DC gain", r, (4, 16, 0, 4)
    yield "singular feedback", det(diff(I, mul(r, e))), 0
    ra, rb = resolvent(a, 2), resolvent(b, 2)
    yield "resolvent order", diff(rb, ra), mul(rb, mul(e, ra))
    yield "DC with shear", mul(mul(r, N), r), scale(16, N)
    for t in range(1, 10):
        exact = diff(ordered_path([b]*t), ordered_path([a]*t))
        acc = Z
        for j in range(t):
            acc = plus(acc, mul(mul(power(b, t-1-j), e), power(a, j)))
        yield "telescoping", acc, exact
        yield "Jordan", power(a, t)[1], t*F(3, 4)**(t-1)
        # Sum of all single reverse bridges in a unipotent Jordan block.
        jmat = plus(I, N)
        bridges = sum(ordered_path([jmat]*j + [transpose(N)] + [jmat]*(t-1-j))[1]
                      for j in range(t))
        yield "cubic transient", bridges, comb(t, 3)
    yield "equal spectrum unequal transient", power(a, 4)[1] > 1, True
    yield "matched normal", power(scale(F(3, 4), I), 4)[1], 0
    # Free and tied signs, noncommuting order, polynomial moment recursion.
    v = (1, -2)
    s = (1, -2, -2, 4)
    bbar = v
    for t in range(1, 8):
        s = plus(mul(mul(a, s), transpose(a)), mul(mul(e, s), transpose(e)))
        bbar = apply(a, bbar)
        sx = sy = energy = 0
        for signs in product((-1, 1), repeat=t):
            x, y = v
            for sign in signs:
                x, y = 3*x*F(1, 4)+y, sign*x*F(1, 16)+3*y*F(1, 4)
            sx += x
            sy += y
            energy += (x-bbar[0])**2 + (y-bbar[1])**2
        yield "fresh mean", (sx/2**t, sy/2**t), bbar
        yield "fresh energy", energy/2**t, s[0]+s[3]-sum(z*z for z in bbar)
        eps = F(1, 32)
        for k in (1, 2):
            errors = [((1+q*eps)**t-1)**k for q in (-1, 1)]
            expansion = sum(comb(t, j)*eps**j for j in range(2, t+1, 2))
            target = expansion if k == 1 else sum(comb(t, i)*comb(t, j)*eps**(i+j)
                       for i in range(1, t+1) for j in range(1, t+1) if (i+j) % 2 == 0)
            yield "tied scalar", sum(errors)/2, target
    # Beyond the first variation, a sign pair can lose or create energy.
    eps = F(1, 16)
    yield "balanced loss", (1-eps)**8*(1+eps)**8 < 1, True
    rot = scale(eps, (0, -1, 1, 0))
    yield "balanced gain", mul(diff(I, rot), plus(I, rot)), scale(1+eps**2, I)
    # Higher powers of N vanish, hence the two laws here are exact for every size.
    for t in range(1, 10):
        energy = sum(word(plus(I, scale(k*eps, N)) for k in signs)[1]**2
                     for signs in product((-1, 1), repeat=t))
        yield "square root RMS", energy / 2**t, t*eps**2
        yield "coherent shear", power(plus(I, scale(eps, N)), t)[1], t*eps
        yield "fresh scalar remainder", sum(comb(t, j)*eps**(2*j) for j in range(1, t+1)), (1+eps**2)**t-1
    yield "biased independent", sum([eps]*64), 4
    yield "first derivative misses", power(plus(I, scale(eps, I)), 2)[0]-1-2*eps, eps**2


def horizon_cases():
    grid = tuple(F(i, 16) for i in range(8))
    w = (-F(1, 8), F(1, 4), F(3, 64), -F(1, 8))
    for kind, raw, tick, expected in (
            ("plus", w, grid, (F(7, 4), F(3, 4))),
            ("flip", scale(-F(31, 16), I), tuple(F(i, 2) for i in range(8)), (-2, 1)),
            ("pair", (-1, F(15, 16), -F(15, 16), -1), tuple(F(i, 4) for i in range(8)), (0, 1))):
        a = plus(I, raw)
        b = plus(I, tuple(nearest(x, tick) for x in raw))
        yield kind+" before", schur(a), True
        yield kind+" after", schur(b), False
        yield kind+" characteristic", (b[0]+b[3], det(b)), expected
    x = (1, 0)
    a = scale(F(13, 16), I)
    b = scale(1 + nearest(-F(3, 16), tuple(F(i, 8) for i in range(8))), I)
    yield "first strict loss", first_loss(a, b, x, F(1, 2), 8, True), 3
    yield "winner recovers", power(a, 4)[0] < F(1, 2), True
    yield "tie lost", first_loss(a, b, x, F(9, 16), 2, True), 2
    yield "tie kept", first_loss(a, b, x, F(9, 16), 2, False), "censored"
    yield "below at cap", first_loss(a, b, x, F(3, 5), 2, False), 2
    yield "later than cap", first_loss(a, b, x, F(1, 2), 2, False), "censored"
    yield "already behind", first_loss(a, b, x, F(9, 10), 4, True), "censored"
    for x in product(range(-2, 3), repeat=2):
        bound = sum(abs(u)*(i+j) for u, i, j in zip(x, (1, 2), (3, 1)))
        corners = [x[0]*(p-3*r) + x[1]*(2*q-s)
                   for p, q, r, s in product((-1, 1), repeat=4)]
        yield "sharp margin box", min(corners), -bound
    yield "shared row offset cancels", min(u-u for u in (-1, 1)), 0
    yield "fold identity", (1-(1-2*F(1, 4)*F(3, 5)))**2, 4*F(1, 4)**2*F(9, 25)


def gauge_cases():
    sign = (1, 0, 0, -1)
    swap = (0, 1, 1, 0)
    p = (1, 0, 0, 0)
    grid = tuple(range(4))
    for w in product((F(-1, 2), 0, F(3, 4)), repeat=4):
        for g in (sign, swap, mul(swap, sign)):
            gt = transpose(g)
            base = mul(mul(gt, w), g)
            yield "commutant", base == w, mul(g, w) == mul(w, g)
            q = tuple(nearest(x, grid) for x in w)
            rotated = tuple(nearest(x, grid) for x in base)
            yield "equivariant null", mul(mul(g, rotated), gt), q
            yield "restricted", mul(diff(base, w), p) == Z, mul(diff(mul(w, g), mul(g, w)), p) == Z
    yield "commuting error survives", mul(mul(sign, p), sign), p
    yield "invariant can drift", mul(mul(diff(I, p), p), p), Z
    yield "pointwise fails", mul(p, p) != Z, True
    relu = lambda x: tuple(max(z, 0) for z in x)
    yield "activation breaks sign", relu(apply(sign, (1, 1))) != apply(sign, relu((1, 1))), True
    yield "sign changes base", mul(mul(sign, N), sign) != N, True
    yield "leakage", mul(mul(diff(I, p), transpose(N)), p) != Z, True
    d = (1, 0, 0, -1)
    eps = F(1, 16)
    for t in range(1, 33):
        seq = [plus(d, scale((-1)**j*eps, N)) for j in range(t)]
        yield "alternation resonates", word(seq)[1], t*eps
        yield "reuse cancels", power(plus(d, scale(eps, N)), t)[1], (t % 2)*eps
    # Construct a single stored quantised matrix with a useful commuting gauge.
    m = (-1, 1, 1, 1)
    h = tuple(tuple(int(i == j)-F(m[i]*m[j], 2) for j in range(4)) for i in range(4))
    u = (F(1, 4), -F(1, 4), F(3, 4), -F(1, 4))
    v = (1, 1, 0, 0)
    q = tuple(nearest(z, grid) for z in u)
    diff_u = diff(q, u)
    dot = lambda x, y: sum(a*b for a, b in zip(x, y))
    act = lambda x: tuple(dot(row, x) for row in h)
    yield "Walsh unit", tuple(map(act, h)), tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
    yield "kept left", act(u), u
    yield "kept right", act(v), v
    yield "flipped left", act(diff_u), scale(-1, diff_u)
    yield "square-zero", (dot(v, u), dot(v, q)), (0, 0)
    for k in range(4):
        x = tuple(int(i == k) for i in range(4))
        y = x
        for t in range(1, 65):
            if t % 2 == 0:
                y = act(y)
            y = plus(y, scale(dot(y, v), q))
            if t % 2 == 0:
                y = act(y)
            yield "real stored Walsh", diff(y, plus(x, scale(t*v[k], u))), scale((t % 2)*v[k], diff_u)


def basin_sweep():
    # Integer units of the finest code. No input or output hits a threshold.
    result = {}
    for name, grid in formats().items():
        ticks = [int(x*2**18) for x in grid]
        totals = [0, 0, 0, 0]
        for k in range(2049):
            raw = 64*k
            saved = nearest(raw, ticks)
            for j, threshold in enumerate((3*2**18, 2**18)):
                totals[2*j] += int(10*raw < threshold < 10*saved)
                totals[2*j+1] += int(10*saved < threshold < 10*raw)
        result[name] = totals
    return result


def basin_oracle():
    # Two monotone cuts suffice. Count lattice points before each midpoint.
    from bisect import bisect_left
    result = {}
    for name, grid in formats().items():
        counts = []
        for level in (F(3, 10), F(1, 10)):
            k = bisect_left(grid, level)
            mid = 2048*(grid[k-1]+grid[k])
            start = int(mid) + int(mid.denominator != 1 or k % 2 == 1)
            gap = (int(level*4096)+1) - start
            counts.extend([max(gap, 0), max(-gap, 0)])
        result[name] = counts
    return result


def nonlinear_cases():
    yield "threshold count oracle", basin_sweep(), basin_oracle()
    for name, grid in formats().items():
        for i, (lo, hi) in enumerate(zip(grid, grid[1:])):
            for s in (1, -1):
                yield "even "+name, nearest(s*(lo+hi)/2, grid), s*(hi if i % 2 else lo)
                yield "above "+name, nearest(s*(lo+3*hi)/4, grid), s*hi
        yield "clip "+name, nearest(100, grid), grid[-1]
        # Same format, different raw weights at adjacent corners around q.
        l, q, r = grid[1:4]
        a = q - (q-l)/3
        b = (q+a)/6
        stored = nearest(a, grid)
        yield "cycle crossing "+name, (a < 3*b < stored, stored), (True, q)
        x, y = b + stored/3, b - stored/3
        step = lambda z: (z + b - (stored if z > 0 else -stored))/2
        yield "cycle "+name, (step(x), step(y), y < 0), (y, x, True)
        # A neighbourhood stays on the two branches and contracts by 1/4.
        for delta in (y/2, -y/2):
            yield "local multiplier "+name, step(step(x+delta)) - x, delta/4
        raw = q + (r-q)/3
        anchor = (q+raw)/2
        saved = nearest(raw, grid)
        yield "merge "+name, (anchor-raw < 0 < anchor-saved, saved), (True, q)
        for z in (anchor-raw, anchor+raw):
            z1 = (z + anchor + (saved if z > 0 else -saved))/2
            yield "enters positive basin "+name, z1 >= 0, True
    # Exact RMS on a rational Pythagorean pair at small radius.
    x, y = (F(1, 8), F(1, 8)), (F(1, 8), -F(1, 8))
    rms = lambda z: tuple(u / abs(z[0]) for u in z)
    yield "angular expansion", diff(rms(x), rms(y)), scale(8, diff(x, y))
    yield "radial collapse", rms(scale(4, x)), rms(x)
    yield "ReLU escape", sum(max(v, 0) for v in (1, -1)), 1
    yield "LN escape", diff((2, 0), (1, 1)), (1, -1)
    yield "gate still propagates", F(3, 4) + F(1, 4)*8, F(11, 4)


def damping_cases():
    # Sharp scalar contraction sum and matched damping bias.
    for m in range(1, 8):
        q = F(m, 8)
        b = q - F(1, 32)
        x = y = 0
        for t in range(1, 33):
            x, y = 1+q*x, 1+b*y
            yield "forced bound", abs(x-y) <= (q-b)/(1-q)**2, True
            yield "constant forcing", x, (1-q**t)/(1-q)
        yield "fixed bias", 1/(1-q)-1/(1-b), (q-b)/((1-q)*(1-b))
        yield "memory", q**32 < 1, True
    for k in range(1, 6):
        eps = F(k, 64)
        for j in range(8):
            c = F(j, 8)
            vals = [abs(c+eps*s) for s in (-1, 1)]
            yield "robust interval", max(vals), abs(c)+eps
    yield "too much shrink", abs(1-F(7, 4)-F(1, 2)) > 1, True
    yield "one stable insufficient", (F(17, 16)**64 - F(15, 16)**64) > 40, True
    for t in range(1, 33):
        z = F(1)
        for i in range(t):
            z *= 1 - F(1, i+2)
        yield "harmonic attenuation", z, F(1, t+1)


def compare(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} gave {actual!r}, expected {expected!r}")


@cache
def witness_counts():
    counts = {}
    for suite in (operator_cases, horizon_cases, gauge_cases, nonlinear_cases, damping_cases):
        for name, actual, expected in suite():
            compare(actual, expected, name)
            counts[name] = counts.get(name, 0) + 1
    return tuple(counts.items())


def certificate():
    counts = dict(witness_counts())
    panel = read_small(Path(__file__).with_name("panel.json"))
    return {"cases": counts, "total": sum(counts.values()),
            "transitions": basin_oracle(), "panel_sha256": sha256(panel).hexdigest()}


def read_small(path):
    path = Path(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    parent = os.open(path.anchor or ".", flags | os.O_DIRECTORY)
    try:
        for part in path.parts[int(path.is_absolute()):-1]:
            next_dir = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = next_dir
        fd = os.open(path.name, flags, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("regular file required")
        chunks = []
        left = 1_048_577
        while left:
            chunk = os.read(fd, min(65536, left))
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        if left == 0:
            raise ValueError("oversized file")
        return b"".join(chunks)
    finally:
        os.close(fd)


def validate(candidate):
    expected = certificate()
    compare(type(candidate), dict, "object")
    compare(list(map(type, candidate)), [str]*len(expected), "key types")
    compare(set(candidate), set(expected), "keys")
    compare(type(candidate["cases"]), dict, "case map")
    for k, v in candidate["cases"].items():
        compare(type(k), str, "case key")
        compare(type(v), int, "count")
    compare(type(candidate["transitions"]), dict, "transitions")
    for k, row in candidate["transitions"].items():
        compare(type(k), str, "format")
        compare(type(row), list, "counts")
        compare(list(map(type, row)), [int]*4, "count types")
    compare(type(candidate["total"]), int, "total")
    compare(type(candidate["panel_sha256"]), str, "digest")
    compare(candidate, expected, "replay")


def render():
    return (json.dumps(certificate(), sort_keys=True, indent=1) + "\n").encode()


def main(args):
    if not args:
        sys.stdout.buffer.write(render())
    else:
        compare(args[:1], ["--check"], "option")
        compare(len(args), 2, "arity")
        data = read_small(args[1])
        compare(data, render(), "canonical bytes")
        validate(json.loads(data))
        print("certificate matches")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError):
        sys.exit("invalid certificate or witness")
