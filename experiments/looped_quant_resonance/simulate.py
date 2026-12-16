"""Synthetic binary64 CPU panel. All randomness has a local seed."""
from bisect import bisect_left
import json
from math import exp, fsum, sqrt
from random import Random

GRIDS = {
    "FP4": [i / 16 for i in (0, 1, 2, 3, 4, 6, 8, 12)],
    "FP8": [i / 262144 for i in range(8)] + [
        (8 + i) * 2.0 ** (e - 12)
        for e in range(-6, 9) for i in range(7 if e == 8 else 8)],
    "INT4": [5 * i / 64 for i in range(8)],
    "INT3": [3 * i / 16 for i in range(4)],
}
ARMS = ("nearest", "walsh", "tied", "fresh")
LOOPS = ("linear", "raw_relu", "raw_silu", "rms_relu", "rms_silu", "ln_relu", "ln_silu")


def quant(x, grid, rng=None):
    a = abs(x)
    k = bisect_left(grid, a)
    if k == len(grid):
        y = grid[-1]
    elif grid[k] == a:
        y = a
    else:
        lo, hi = grid[k - 1:k + 1]
        if rng is None:
            y = min((lo, hi), key=lambda v: (abs(a - v), grid.index(v) % 2))
        else:
            # Sample exactly on the common lattice, including odd INT step numerators.
            units = max(2**18, a.as_integer_ratio()[1])
            y = hi if rng.randrange(round((hi-lo)*units)) < round((a-lo)*units) else lo
    return -y if x < 0 else y


def walsh(values):
    # Orthogonal H M H, with both factors of sqrt(2) eliminated.
    out = []
    for a, b, c, d in zip(*[iter(values)] * 4):
        out.extend(((a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2))
    return out


def sample(seed, dim, family):
    rng = Random(100 * seed + dim)
    anchor = [rng.randint(-256, 256) / 256 for _ in range(dim)]
    weights = []
    for _ in range(dim // 2):
        a = -rng.randint(64, 128) / 1024
        b = rng.choice((-1, 1)) * rng.randint(320, 512) / 1024
        weights.extend((a, b, -b if family == "normal" else 0, a))
    return anchor, weights


def schedule(weights, grid, seed, dim):
    rng = Random(100 * seed + dim + 10**7)
    nearest = [quant(x, grid) for x in weights]
    rotated = walsh([quant(x, grid) for x in walsh(weights)])
    draws = [[quant(x, grid, rng) for x in weights] for _ in range(64)]
    return ([nearest]*64, [nearest, rotated]*32, [draws[0]]*64, draws)


def norm(x):
    return sqrt(fsum(v*v for v in x))


def trajectory(loop, anchor, matrices, eta):
    n = len(anchor)
    radius = norm(anchor)
    h = anchor
    relu = loop.endswith("relu")
    for w in matrices:
        x = h
        if loop.startswith("ln"):
            mean = fsum(h) / n
            x = [v - mean for v in h]
        if loop.startswith(("rms", "ln")):
            scale = radius / sqrt(fsum(v*v for v in x) + n * 2**-20)
            x = [v * scale for v in x]
        y = []
        for i in range(0, n, 2):
            j = 2*i
            u, v = x[i], x[i+1]
            y.extend((w[j]*u + w[j+1]*v, w[j+2]*u + w[j+3]*v))
        keep = 1 - eta
        if loop != "linear":
            keep -= 0.25
            y = [s + z for s, z in zip(anchor, y)]
            if relu:
                y = [max(z, 0) for z in y]
            else:
                y = [z / (1 + exp(-z)) for z in y]
        h = [keep*s + 0.25*z for s, z in zip(h, y)]
        yield h


def distance(a, b):
    return sqrt(fsum((x-y)**2 for x, y in zip(a, b)))


def winner(x):
    return max(range(len(x)), key=x.__getitem__)


def record(rows, key, values):
    sums = rows.setdefault(key, [0.0]*len(values))
    for i, value in enumerate(values):
        sums[i] += value


def paired(first, second):
    if first != second:
        raise ValueError("unpaired first draw")


def update_first(first, t, h, label):
    if first == 65 and winner(h) != label:
        return t + 1
    return first


def panel():
    rows, curves, bias, wins = {}, {}, {}, {}
    for family in ("normal", "jordan"):
        for dim in (8, 16, 32):
            for seed in range(91001, 91021):
                a, w = sample(seed, dim, family)
                radius = norm(a)
                refs = {}
                for loop in LOOPS:
                    for eta in (0, 3/16):
                        ref = list(trajectory(loop, a, [w]*64, eta))
                        refs[loop, eta] = ref, list(map(winner, ref))
                    record(bias, family+"/"+loop,
                           [distance(ref[-1], refs[loop, 0][0][-1])/radius])
                for fmt, grid in GRIDS.items():
                    paths = schedule(w, grid, seed, dim)
                    for loop in LOOPS:
                        for eta in (0, 3/16):
                            group = "/".join((fmt, family, loop, "damp" if eta else "base"))
                            ref, labels = refs[loop, eta]
                            finals = []
                            for arm, path in zip(ARMS, paths):
                                key = group + "/" + arm
                                distances = []
                                first = 65
                                for t, h in enumerate(trajectory(loop, a, path, eta)):
                                    distances.append(distance(h, ref[t])/radius)
                                    first = update_first(first, t, h, labels[t])
                                if arm == "tied":
                                    initial = distances[0]
                                if arm == "fresh":
                                    paired(initial, distances[0])
                                if loop == "linear":
                                    record(curves, key, distances)
                                denom = norm(h) * norm(ref[-1])
                                cosine = fsum(x*y for x, y in zip(h, ref[-1])) / denom
                                finals.append(distances[-1])
                                record(rows, key, (distances[-1], max(distances), 1-cosine,
                                                   int(first <= 64), first,
                                                   distance(h, refs[loop, 0][0][-1])/radius))
                            record(wins, group, [int(finals[i] < finals[i+1]) for i in (0, 2)]
                                   + [int(finals[i] > finals[i+1]) for i in (0, 2)])

    def means(table):
        return {k: [float(format(v/60, ".8g")) for v in vs] for k, vs in table.items()}

    return dict(n=60, metrics=["final", "peak", "one_minus_cos", "flip_rate", "first_or_65",
                               "final_vs_original"], means=means(rows), linear_curves=means(curves),
                reference_bias=means(bias), paired_counts=wins)


if __name__ == "__main__":
    print(json.dumps(panel(), sort_keys=True, indent=1, allow_nan=False))
