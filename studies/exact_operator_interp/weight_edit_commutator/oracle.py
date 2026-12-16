"""Closed forms. Run with --emit to print the canonical witness file."""

import json
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def paired(x, matrix, y):
    return dot(x, [dot(row, y) for row in matrix])


def geometry():
    # Each pair is (left factor, right factor).
    edits = [((1, 2), (1, -1)), ((2, -1), (2, 1)), ((1, 1), (0, 1))]
    left = ((3, 1), (1, 2))
    right = ((2, 1), (1, 2))
    gram = [[paired(a, left, c) * paired(b, right, d)
             for c, d in edits] for a, b in edits]
    weights = (1, -2, F(1, 2))
    # Free block [[3,1],[1,2]], cross column (1,1), protected pivot 2.
    # Applying the inverse to the column gives (1,2)/5.
    d = ((1, 2, -1), (-2, 1, 3))
    col = [r[0] for r in d]
    size = paired(col, left, col)
    fit = [[0, b + F(a, 5), c + F(2 * a, 5)] for a, b, c in d]
    both = [fit[0], [-F(1, 2) * x for x in fit[0]]]
    extra = [s + F(1, 2) * t for s, t in zip(fit[1][1:], fit[0][1:], strict=True)]
    cost = F(7, 5) * size
    return dict(gram=gram, energy=paired(weights, gram, weights),
                right=fit, both=both, right_cost=cost, euclidean=2 * size,
                frozen_gap=F(3, 5) * size,
                both_cost=cost + 2 * paired(extra, ((3, 1), (1, 2)), extra),
                # (1+c)^2 - 2(1-c)^2 with c = 3 - 2 sqrt(2).
                crossover=[-1 + 6 * 3 - (9 + 8), -12 + 12],
                equicorrelation=[[n, 1 - F(n - 1, 8), 1 + F(1, 8)]
                                 for n in range(2, 8)])


def heuristics():
    # DARE acts on entries of each summand with p = 1/3.
    base = geometry()["gram"]
    raw = base[0][0] + 2 * base[0][1] + base[1][1]
    diagonal = (3 + 2 * 4) * (2 + 2) + (3 * 4 + 2) * (2 * 4 + 2)

    def loss(x, y=0):
        return (32*x - 2)**2 + y**2

    rare = F(1, 16)
    trim_mean = (2*rare - rare) / 2
    mass_mean = (rare - 2*rare) / 2
    count_mean = (5*rare - 4*rare) / 3
    return dict(trim_sign=[-rare, 1],
                trim_losses=[loss(-rare, 1), loss(trim_mean, F(1, 2)), loss(trim_mean)],
                mass_losses=[loss(-2*rare), loss(mass_mean), loss(mass_mean)],
                strict_losses=[loss(-2*rare), loss(count_mean), loss(count_mean)],
                scalar_dare=[1, F(3, 2)], dare=[raw, diagonal, raw + F(diagonal, 2)])


def storage():
    rows = {}
    for fmt, first, widest in (("INT2", 2, 2), ("INT3", 6, 6),
                               ("INT4", 14, 14), ("FP4", 24, 6)):
        t, h = F(1, first), F(1, widest)
        # Each row gives separate error, fused error and commutator norm.
        rows[fmt] = dict(range_gap=[0, F(1, 32), F(1, 32)],
                         aligned=[t, 0, t], signed_first=t,
                         cancelling=[[k * t, 0, k * t]
                                     for k in (2, 4, 8, 16)],
                         half_gap=h,
                         commutator_max=[2 * h * (k - 1) for k in range(2, 17)],
                         sharp=[[r, h if r == 1 else h - F(1, 512), h * r]
                                for r in (F(1, 128), F(1, 3), F(1))])
    # Two products at shift 0, one at shift 3, full signed 3 by 4 bits.
    peak = (2 + 8) * 4 * 8
    rows["carry"] = [peak, 1 + peak.bit_length(), (2 + 8) * 3 * 7,
                     1 + ((2 + 8) * 3 * 7).bit_length()]
    return rows


def loops():
    rows = []
    for t in range(1, 10):
        # W = I + 2 e12. E = e21 / 8. The traceless part squares to I/4.
        a = F(3, 2) ** t
        b = F(1, 2) ** t
        diag = (a + b) / 2 - 1
        full = [[diag, 2 * (a - b - t)], [(a - b) / 8, diag]]
        first = [[F(comb(t, 2), 4), F(comb(t, 3), 2)],
                 [F(t, 8), F(comb(t, 2), 4)]]
        rows.append([t, first, full])
    # delta = 1/2 and shear = 15/8 give r(r + shear) = delta^2.
    return dict(jordan=rows, cross_gram=[4*t*comb(t, 3) for t in range(1, 10)],
                radii=[F(1, 2), F(2, 15), F(1, 8)],
                diagonal=[[t * F(1, 2) ** (t - 1),
                           F(1, 2) ** (t - 1) * (t % 2)] for t in range(1, 10)])


def strings(obj):
    if isinstance(obj, dict):
        return {key: strings(val) for key, val in obj.items()}
    if isinstance(obj, list):
        return [strings(val) for val in obj]
    return str(obj)


if __name__ == "__main__":
    results = dict(geometry=geometry(), heuristics=heuristics(), storage=storage(), loops=loops())
    wire = json.dumps(strings(results), sort_keys=True, indent=2) + "\n"
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.write(wire)
    elif sys.argv[1:] or Path(__file__).with_name("certificate.json").read_bytes() != wire.encode():
        raise RuntimeError("closed forms disagree with certificate")
    else:
        print("PASS closed forms")
