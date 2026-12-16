"""Seed-paired exact risks. Default mode checks both files without modifying them."""

import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path
from random import Random


SEEDS = range(130001, 130025)
SCENARIOS = ("matched", "thin", "reversed")
LEVELS = {"INT4": tuple(range(8)), "FP4": (0, 1, 2, 3, 4, 6, 8, 12)}
STORAGE = ["exact"] + [fmt + "_" + mode for fmt in LEVELS for mode in ("fused", "separate")]
AXES = range(4)
WALSH = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def gram(draws, thin, reverse=False):
    rows = []
    for z, b, c, d in draws:
        a = z + (-1 if reverse else 1) * (b + F(c, 2))
        rows.append((a, b, c, b + F(d, 128) if thin else d))
    cols = list(zip(*rows))
    return [[F(dot(x, y), len(rows)) for y in cols] for x in cols]


def coordinates(row, basis):
    return [dot(row, axis) for axis in basis]


def regression(g, anchor, ridge):
    """Eliminate the three free coefficients. Return a residual with protected entry 1."""
    free = [j for j in AXES if j != anchor]
    aug = [[g[i][j] + ridge*(i == j) for j in free] + [g[i][anchor]] for i in free]
    for k, row in enumerate(aug):
        if row[k] <= 0:
            raise RuntimeError("singular free block")
        row[:] = [x / row[k] for x in row]
        for i, other in enumerate(aug):
            if i != k:
                other[:] = [x - other[k] * y for x, y in zip(other, row, strict=True)]
    vector = [1] * 4
    for j, row in zip(free, aug, strict=True):
        vector[j] = -row[-1]
    for j in free:
        if dot(g[j], vector) + ridge * vector[j] != 0:
            raise RuntimeError("normal equation")
    return vector


def project(parts, basis, anchor, residual):
    correction = coordinates(residual, list(zip(*basis)))
    result = []
    for part in parts:
        rows = []
        for row in part:
            z = dot(row, basis[anchor])
            new = [x - z*y for x, y in zip(row, correction, strict=True)]
            if dot(new, basis[anchor]):
                raise RuntimeError("exact anchor drift")
            rows.append(new)
        result.append(rows)
    return result


def total(parts):
    return [[sum(col) for col in zip(*rows, strict=True)] for rows in zip(*parts, strict=True)]


def vote(parts):
    sparse = []
    for part in parts:
        flat = part[0] + part[1]
        top = sorted(range(8), key=lambda j: -abs(flat[j]))[:4]
        sparse.append([x if j in top else 0 for j, x in enumerate(flat)])
    ballots = list(zip(*sparse))
    winners = [[j for j, x in enumerate(col) if x * sum(col) > 0] for col in ballots]
    pieces = []
    for i, part in enumerate(sparse):
        flat = [x * F(3, len(js)) if i in js else 0
                for x, js in zip(part, winners, strict=True)]
        pieces.append([flat[:4], flat[4:]])
    return pieces


def quant(matrix, levels):
    peak = max(abs(x) for row in matrix for x in row)
    if peak == 0:
        return matrix
    grid = [peak * F(c, levels[-1]) for c in levels]

    def nearest(x):
        return (1 if x >= 0 else -1) * min(grid, key=lambda a: abs(a - abs(x)))

    return [[nearest(x) for x in row] for row in matrix]


def store(parts, kind):
    if kind == "exact":
        return total(parts)
    fmt, mode = kind.split("_")
    if mode == "fused":
        return quant(total(parts), LEVELS[fmt])
    return total([quant(p, LEVELS[fmt]) for p in parts])


def risk(matrix, target, basis, metric):
    a, b = [coordinates(row, basis) for row in matrix]
    drift = 2 * (a[0]**2 + b[0]**2 + a[0]*b[0])
    x, y = [[v - w for v, w in zip(row, ref, strict=True)]
            for row, ref in zip((a, b), target, strict=True)]
    gx = [dot(row, x) for row in metric]
    gy = [dot(row, y) for row in metric]
    fidelity = 2 * (dot(x, gx) + dot(y, gy) + dot(x, gy))
    if min(fidelity, drift) < 0:
        raise RuntimeError("negative energy")
    return fidelity, drift, fidelity + 4 * drift


def direct(matrix, proposal, basis, draws, scene):
    """Cross-check held-out energies in original coordinates on a fixed seed."""
    def energy(x):
        a, b = (dot(row, x) - dot(ref, x) for row, ref in zip(matrix, proposal, strict=True))
        return a*a + b*b + (a+b)**2

    subtotal = F()
    for z, b, c, d in draws:
        coords = [z + (1 if scene != "reversed" else -1)*(2*b+c)*F(1, 2), b, c,
                  d if scene != "thin" else b + F(d, 128)]
        subtotal += energy([dot(col, coords) for col in zip(*basis)])
    return subtotal / len(draws)


def one_seed(seed):
    rng = Random(seed)
    signs = [rng.choice((-1, 1)) for _ in AXES]
    perm = rng.sample(list(AXES), 4)
    basis = [[F(signs[j] * w[j], 2) for j in perm] for w in WALSH]
    null = rng.randrange(1, 4)
    parts = []
    for _ in range(3):
        a = [rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(2)]
        b = [rng.randint(-5, 5) for _ in AXES]
        parts.append([[F(x*y, 12) for y in b] for x in a])
    dropped = [[[x * 2 * rng.getrandbits(1) for x in row] for row in p] for p in parts]
    target = [coordinates(row, basis) for row in total(parts)]
    draws = [[rng.randint(-3, 3) for _ in AXES] for _ in range(76)]
    for scene in SCENARIOS:
        thin = scene == "thin"
        fit = gram(draws[:12], thin)
        test = gram(draws[12:], thin, scene == "reversed")
        arms = {"mean": parts, "ties": vote(parts), "dare": dropped}
        for label, j in (("", 0), ("null_", null)):
            direction = [int(i == j) for i in AXES]
            arms[label + "euclid"] = project(parts, basis, j, direction)
            for method, ridge in (("schur", F(0)), ("ridge", F(1, 8))):
                arms[label + method] = project(parts, basis, j, regression(fit, j, ridge))
            base = risk(total(arms[label + "euclid"]), target, basis, fit)[0]
            best = risk(total(arms[label + "schur"]), target, basis, fit)[0]
            if best > base:
                raise RuntimeError("calibration optimum")
        for kind in STORAGE:
            for method, contributions in arms.items():
                stored = store(contributions, kind)
                scores = risk(stored, target, basis, test)
                if seed == SEEDS.start:
                    observed = direct(stored, total(parts), basis, draws[12:], scene)
                    if observed != scores[0]:
                        raise RuntimeError("sample risk")
                if kind == "exact" and method in ("euclid", "schur", "ridge") and scores[1]:
                    raise RuntimeError("unrounded guard")
                yield scene, kind, method, scores


def wtl(x, y):
    diff = [a[2] - b[2] for a, b in zip(x, y, strict=True)]
    return [sum(d < 0 for d in diff), diff.count(0), sum(d > 0 for d in diff)]


def decimal(values):
    scaled = round(sum(values, F()) * 10**6 / len(values))
    return f"{scaled // 10**6}.{scaled % 10**6:06d}"


def run():
    raw = ["seed,case,storage,method,test,drift,score\n"]
    data = {}
    for seed in SEEDS:
        for scene, kind, method, row in one_seed(seed):
            data.setdefault((scene, kind, method), []).append(row)
            raw.append(",".join(map(str, (seed, scene, kind, method, *row))) + "\n")
    csv = "".join(raw).encode()
    methods = sorted({key[2] for key in data})
    if len(methods) != 9 or len(raw) != 3241:
        raise RuntimeError("design size")
    summary = dict(seeds=[SEEDS.start, SEEDS.stop - 1], rows=len(raw) - 1,
                   sha256=hashlib.sha256(csv).hexdigest(),
                   columns=["test", "drift", "score", "drift_nonzero", "wtl_vs_mean"])
    for scene in SCENARIOS:
        table = summary[scene] = {}
        for kind in STORAGE:
            block = table[kind] = {}
            baseline = data[scene, kind, "mean"]
            for method in methods:
                rows = data[scene, kind, method]
                if len(rows) != len(SEEDS):
                    raise RuntimeError("pairing")
                block[method] = [decimal(col) for col in zip(*rows)] + [
                    sum(row[1] != 0 for row in rows), wtl(rows, baseline)]
            block["schur_vs"] = {m: wtl(data[scene, kind, "schur"], data[scene, kind, m])
                                 for m in methods if m != "schur"}
        table["fused_vs_separate"] = {
            fmt: {m: wtl(data[scene, fmt + "_fused", m], data[scene, fmt + "_separate", m])
                  for m in methods} for fmt in LEVELS}
    wire = json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n"
    return {"ablation.csv": csv, "summary.json": wire.encode()}


if __name__ == "__main__":
    for name, content in run().items():
        path = Path(__file__).with_name(name)
        if sys.argv[1:] == ["--write"]:
            path.write_bytes(content)
        elif sys.argv[1:] or path.read_bytes() != content:
            raise RuntimeError("replay mismatch in " + name)
    print("PASS 24 seeds, 3 distributions, 5 storage paths, 9 methods")
