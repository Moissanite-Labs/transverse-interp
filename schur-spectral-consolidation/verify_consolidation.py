#!/usr/bin/env python3
"""Exact rational controls and paired CPU experiments. No project imports."""
import argparse
import hashlib
import json
import math
import os
from fractions import Fraction as Q
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent


def require(test, detail):
    if not test:
        raise ValueError(detail)


def tr(a):
    return list(map(list, zip(*a, strict=True)))


def dot(x, y):
    return sum((u*v for u, v in zip(x, y, strict=True)), Q(0))


def mm(a, b):
    return [[dot(x, y) for y in tr(b)] for x in a]


def add(a, b, factor=1):
    return [[Q(u) + factor*v for u, v in zip(x, y, strict=True)]
            for x, y in zip(a, b, strict=True)]


def scale(a, k):
    return [[Q(k)*u for u in x] for x in a]


def diag(*values):
    return [[Q(x if i == j else 0) for j in range(len(values))]
            for i, x in enumerate(values)]


def block(a, c, b):
    return [x + y for x, y in zip(a, c, strict=True)] + [
        x + y for x, y in zip(tr(c), b, strict=True)]


def inv2(a):
    (u, v), (w, z) = a
    return scale([[z, -v], [-w, u]], Q(1)/(u*z-v*w))


def energy(w, h):
    return sum(dot(x, y) for x, y in zip(mm(w, h), w, strict=True))


def signature(h):
    """Exact symmetric Gram elimination. A zero diagonal may hide a mixed pair."""
    h = scale(h, 1)
    p = n = 0
    while h:
        size = len(h)
        pivot = next((i for i, x in enumerate(h) if x[i]), None)
        if pivot is None:
            pair = next(((i, j) for i, x in enumerate(h)
                         for j, v in enumerate(x) if v), None)
            if pair is None:
                return p, n, size
            pivot, other = pair
            for j in range(size):
                h[pivot][j] += h[other][j]
            for x in h:
                x[pivot] += x[other]
        d = h[pivot][pivot]
        p += d > 0
        n += d < 0
        rest = [i for i in range(size) if i != pivot]
        h = [[h[i][j]-h[i][pivot]*h[pivot][j]/d for j in rest] for i in rest]
    return p, n, 0


def exact():
    checks = 0
    rejected = []

    def check(ok, msg):
        nonlocal checks
        require(ok, msg)
        checks += 1

    def kill(name, wrong, target):
        try:
            require(wrong == target, name)
        except ValueError as exc:
            require(str(exc) == name, "unexpected exception")
            rejected.append(name)
        else:
            raise ValueError("surviving mutation " + name)

    eye = diag(1, 1)

    rot = scale([[3, -4], [4, 3]], Q(1, 5))
    check(mm(rot, tr(rot)) == eye, "orthogonal frame")
    check(signature([[0, 2], [2, 0]]) == (1, 1, 0), "mixed pair")
    for k in range(1, 33):
        a = [[Q(k+1), Q(1)], [Q(1), Q(2)]]
        c = scale([[1, k], [k - 2, 1]], Q(1, 7))
        u = mm(inv2(a), c)
        for sign in (-1, 0, 1):
            s = mm(mm(rot, diag(sign, Q(k, 8))), tr(rot))
            b = add(s, mm(tr(c), u))
            h = block(a, c, b)
            x, y = [[Q(k, 9), -1]], [[2, Q(1, k)]]
            lift = scale(mm(y, tr(u)), -1)
            e = [x[0]+y[0]]
            residual = add(x, lift, -1)
            check(energy(e, h) == energy(y, s)+energy(residual, a), "fibre sum")
            check(mm(a, tr(lift)) == scale(mm(c, tr(y)), -1), "orthogonality")
            check(energy([lift[0]+y[0]], h) == energy(y, s), "minimum")
            check(signature(h) == (3+int(sign > 0), int(sign < 0), int(sign == 0)),
                  "congruence vs constructed spectrum")
            check(signature(h) == tuple(i+j for i, j in zip(signature(a), signature(s))),
                  "inertia addition")
            for t in (Q(1, 100), Q(3, 20)):
                pivot = add(a, eye, t)
                schur = add(add(b, eye, t), mm(tr(c), mm(inv2(pivot), c)), -1)
                damped = add(h, diag(1, 1, 1, 1), t)
                check(signature(damped) == tuple(i+j for i, j in zip(
                    signature(pivot), signature(schur))), "shift then eliminate")
                check(signature(add(add(schur, s, -1), eye, -t))[1] == 0,
                      "pivot relief")
            if k == 1 and sign == 1:
                kill("positive lift", energy([scale(lift, -1)[0]+y[0]], h), energy(y, s))
                kill("drop residual", energy(y, s), energy(e, h))
                kill("old pivot", add(s, eye, t), schur)
                kill("add coupling", add(b, mm(tr(c), u)), s)
        # Rank-one pivot with an exact nullspace and compatible coupling.
        p = diag(k, 0)
        g = diag(Q(1, k), 0)
        cross = [[k, 2], [0, 0]]
        b = add(diag(0, 1), mm(tr(cross), mm(g, cross)))
        singular = block(p, cross, b)
        check(signature(singular) == (2, 0, 2), "singular pivot")
        r = add(x, mm(y, tr(mm(g, cross))))
        check(energy(e, singular) == energy(y, diag(0, 1))+energy(r, p), "null fibre")
        check(signature(add(singular, diag(1, 1, 1, 1), Q(1, 100))) == (4, 0, 0),
              "strict shift")
        # Independent source Hessians. Their signs agree even at a mixed or zero mode.
        d, j = Q(2), Q(k+1, 5)
        shape = mm(mm(rot, diag(Q(k, 40), 1-Q(k, 40))), tr(rot))
        z = add(scale(shape, 2*d), eye, -1)
        reduced = scale(add(scale(eye, 2), inv2(shape), -1/d), 1/j)
        full = scale(z, 2/j)
        gap = scale(mm(inv2(shape), mm(z, z)), 1/(d*j))
        check(add(full, reduced, -1) == gap, "gap factorisation")
        check(signature(gap) == (2-signature(full)[2], 0, signature(full)[2]), "gap kernel")
        check(signature(full) == signature(reduced), "source inertia")
        check(reduced == add(scale(inv2(shape), -1/(d*j)), eye, 2/j), "signed shift")
        if k == 1:
            kill("missing square", scale(mm(inv2(shape), z), 1/(d*j)), gap)
            kill("reverse fibre sign", signature(scale(a, -1)), signature(a))
    kill("undamped null pivot", signature(diag(0, 1)), signature(diag(1, 2)))
    # Tube endpoints, including reordered spectral extrema after damping.
    comparisons = set()
    for m in (Q(0), Q(1, 1000), Q(1), Q(2)):
        for upper in (Q(2), Q(3), Q(5)):
            for t in (Q(1, 10), Q(1), Q(2)):
                for share in (0, Q(1, 2), 1, Q(3, 2), 2):
                    lo, hi = sorted((m+share*t, upper+(2-share)*t))
                    if not lo:
                        check(signature(diag(lo, hi))[2] == 1, "singular comparison")
                        continue
                    diff = hi*(m+t)-lo*(upper+t)
                    comparisons.add((diff > 0)-(diff < 0))
                    check((hi/lo < (upper+t)/(m+t)) == (diff < 0), "condition")
                    for rho in (lo/2, lo, 2*lo):
                        q = mm(mm(rot, diag(lo-rho, hi)), tr(rot))
                        check((signature(q)[0] == 2) == (lo > rho), "closed tube")
                        check((lo > rho*hi) == (hi/lo < 1/rho), "relative tube")
                    if upper > m and share >= 1:
                        excess = (share-1)*t
                        check((diff < 0) == (0 < excess < upper-m), "overshoot")
    check(comparisons == {-1, 0, 1}, "all rankings witnessed")
    kill("open tube at equality", Q(1) >= 1, Q(1) > 1)
    # Finite grid lift and cross-task obstruction.
    h = [[Q(1), Q(3, 4)], [Q(3, 4), Q(1)]]
    check(energy([[1, 1]], h) == Q(7, 2), "reinforcement")
    check(energy([[-1, 1]], h) == Q(1, 2), "grid optimum")
    check(energy([[Q(-3, 4), 1]], h) == Q(7, 16), "continuous optimum")
    check(energy([[0, 1]], h) == 1, "coordinate rounding")
    kill("Euclidean separation", h[0][1], Q(0))
    check(mm(diag(1, 0), h) != mm(h, diag(1, 0)), "commutator")
    check(mm(diag(1, 0), eye) == mm(eye, diag(1, 0)), "invariance")
    # Coupled Schur scores and the two-sided condition certificate.
    for k in range(1, 12):
        t, L = Q(3, 20), Q(4)
        x = Q(k, 5)
        S = (x+t)/(4*(L+t))
        check((4*S-1)**2/(2*S) == 2*(L-x)**2/((L+t)*(x+t)), "gap score")
        p = [[Q(1), Q(1, 2)], [Q(1, 2), 2]]
        penalty = mm(mm(rot, diag(x, 0)), tr(rot))
        g = add(p, penalty)
        v = [[1, Q(1, k)]]
        check(energy(v, g) == energy(v, p)+x*mm(v, rot)[0][0]**2,
              "noncommuting update")
        check(signature(add(g, eye, -Q(1, 2))) == (2, 0, 0)
              and signature(add(scale(eye, 5), g, -1)) == (2, 0, 0),
              "strict spectral sandwich")
        check(signature(add(g, eye, -5))[0] == 0, "upper exclusion")
    # Near-collinearity concealed by finite storage. Half a binary16 ulp at 1.
    eps = Q(1, 4096)
    check(signature([[1, 1], [1, 1+eps]]) == (2, 0, 0), "before storage")
    check(eps < Q(1, 2048) and signature([[1, 1], [1, 1]]) == (1, 0, 1),
          "after storage")
    # Two square designs, including a rank-deficient case.
    w = [[1, -2], [3, 1], [-1, 0]]
    for x in ([[1, 2], [0, 1]], [[1, 2], [2, 4]]):
        h = mm(tr(x), x)
        for a in (Q(1, 8), Q(1), Q(3)):
            metric = add(h, eye, a)
            check(mm(inv2(metric), tr(x)) ==
                  mm(tr(x), inv2(add(mm(x, tr(x)), eye, a))), "push through")
            for gamma in (Q(0), Q(1, 3), Q(1)):
                target = scale(w, gamma)
                v = mm(mm(w, add(h, eye, gamma*a)), inv2(metric))
                check(v == add(w, mm(w, inv2(metric)), -(1-gamma)*a), "filter")
                check(mm(v, metric) == add(mm(w, h), target, a), "stationarity")

                def objective(candidate):
                    return (energy(add(candidate, w, -1), h)
                            + a*energy(add(candidate, target, -1), eye))

                for delta in (scale(w, 0), w, [[0, 1], [2, -1], [-1, 3]]):
                    excess = objective(add(v, delta))-objective(v)
                    check(excess == energy(delta, metric), "excess")
                    check((excess == 0) == (delta == scale(w, 0)), "strict")
                for lam in (Q(0), Q(1, 99), a, 2*a, Q(10)):
                    f = (lam+gamma*a)/(lam+a)
                    slack = (1-gamma)**2*a/4-lam*(1-f)**2
                    check(slack == (1-gamma)**2*a*(lam-a)**2/(4*(lam+a)**2),
                          "AM-GM square")
                    check((slack == 0) == (gamma == 1 or lam == a), "equality locus")
    kill("missing gamma", Q(1, 2), (1+Q(1, 3))/2)
    kill("tighten ceiling", Q(1, 5), Q(1, 4))
    kill("exclude constant filter", lam == a, slack == 0)
    for bits in (2, 3, 4, 8):
        for width in (Q(1), Q(3)):
            step = 2*width/2**bits
            noise = step**2/12
            check(noise == width**2/(3*4**bits), "uniform variance")
            for s in (Q(1), Q(2, 3)):
                optimum = noise/s
                check(optimum/4 == (step/2)**2/(12*s), "one more bit")
                for lam in (Q(1, 100), Q(1), Q(9)):
                    def risk(t):
                        return lam*(s*t*t+noise*lam)/(lam+t)**2
                    for a in (Q(0), optimum, 3*optimum, Q(3, 20), Q(10)):
                        gap = lam**2*s*(a-optimum)**2/((lam+a)**2*(lam+optimum))
                        check(risk(a)-risk(optimum) == gap, "prediction excess")
                        check((gap == 0) == (a == optimum), "unique optimum")
                        # Direct finite expectation, uncorrelated two-point signs.
                        if s == 1 and lam == 1:
                            total = sum((v-a*u)**2*p for u in (-1, 1)
                                        for v, p in ((0, 1-noise), (1, noise/2), (-1, noise/2)))
                            check(total/(2*(1+a)**2) == risk(a), "finite expectation")
        check((Q(1)+noise)/2 > noise, "profile objective counterexample")
    kill("reversed bit ratio", Q(1, 4), Q(4))
    kill("inverse noise", Q(16, 3), Q(3, 16))
    # Matrix risk oracle via all signs of signal and observation noise.
    # Use a rational square noise variance so every sample lies in Q.
    design = [[1, 2], [2, -1], [1, 0]]
    h = mm(tr(design), design)
    for scale_e in (Q(1, 2), Q(1, 4), Q(1, 8)):
        from itertools import product
        noise = scale_e**2
        cov = add(mm(design, tr(design)), diag(1, 1, 1), noise)
        best = mm(inv2(add(h, eye, noise)), tr(design))
        check(mm(best, cov) == tr(design), "decoder normal equations")
        for penalty in (diag(0, 0), diag(noise, noise), diag(2, 1), [[1, 1], [1, 2]]):
            candidate = mm(inv2(add(h, penalty)), tr(design))
            diff = add(candidate, best, -1)
            matrix = mm(mm(mm(h, diff), cov), tr(diff))
            observed = Q(0)
            for signs in product((-1, 1), repeat=5):
                w = [list(signs[:2])]
                y = add(mm(w, tr(design)), [list(signs[2:])], scale_e)
                observed += (energy(add(mm(y, tr(candidate)), w, -1), h)
                             - energy(add(mm(y, tr(best)), w, -1), h))
            check(observed/32 == matrix[0][0]+matrix[1][1], "decoder risk difference")
            check((observed == 0) == (candidate == best) and observed >= 0,
                  "matrix optimum")
    for j in range(1, 17):
        u, v = [[Q(1, j), -1]], [[-2, Q(j, 13)]]
        h = [[2, 1], [1, 2]]
        change = add(u, v, -1)
        check(energy(u, h)-energy(v, h) ==
              energy(change, h)+2*dot(mm(change, h)[0], v[0]), "loss ordering")
        check(Q(3, 2)-2*Q(1, 100*j) > 0, "small cosine obstruction")
        for shift in (Q(1, j), Q(3, 2*j), Q(2, j)):
            check((shift > Q(3, j)-shift) == (2*shift > Q(3, j)), "logit crossing")
    check(Q(7, 5) < 2 and Q(3, 5) > Q(1, 2) and Q(1, 7) < Q(1, 4),
          "conditioning and bias counterexample")
    # Exact nearest-level error on Uniform[-6,6] including the two signed zeros.
    levels = [Q(0), Q(1, 2), Q(1), Q(3, 2), Q(2), Q(3), Q(4), Q(6)]
    mse = sum((b-a)**3 for a, b in zip(levels, levels[1:]))/72
    check(mse == Q(7, 48), "nonuniform rounding integral")
    kill("nonuniform fourfold law", Q(12, 64)/mse, Q(4))
    require(checks >= 500 and len(rejected) >= 8, "coverage")
    return {"checks": checks, "mutants_rejected": rejected}


def dyadic(a):
    """Represent a whole binary64 array with one exact denominator."""
    pairs = [float(z).as_integer_ratio() for z in a.flat]
    denominator = max(q for _, q in pairs)
    return np.array([x*(denominator//q) for x, q in pairs],
                    dtype=object).reshape(a.shape), denominator


def exact_loss(code, w, metric):
    # Integer multiplication avoids cancellation between the two task blocks.
    q, r = dyadic(code)
    v, s = w
    h, t = metric
    m = v.shape[1]//2
    common = max(r, s)
    e = q*(common//r)-v*(common//s)
    denom = common**2*t*e.size
    total = int(((e @ h)*e).sum())
    cross = int(2*((e[:, :m] @ h[:m, m:])*e[:, m:]).sum())
    return Q(total, denom), Q(cross, denom)


def orthogonal(rng, n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q*np.sign(np.diag(r))


def grid(w, bits):
    return np.clip(np.floor((w+3)*(2**bits/6)), 0, 2**bits-1).astype(np.uint8)


def decode(code, bits):
    return (code.astype(float)+0.5)*(6/2**bits)-3


def compensate(w, metric, bits):
    # The inverse factor propagates one committed error to every free column.
    l = np.linalg.cholesky(metric)
    linv = np.linalg.solve(l, np.eye(len(l)))
    u = np.linalg.cholesky(linv.T @ linv).T
    require(np.max(np.abs(metric @ u.T @ u-np.eye(len(l)))) < 1e-7, "inverse")
    work = w.copy()
    code = np.empty_like(w, dtype=np.uint8)
    for i in range(len(metric)):
        code[:, i] = grid(work[:, i], bits)
        delta = decode(code[:, i], bits)-work[:, i]
        work[:, i:] += np.outer(delta/u[i, i], u[i, i:])
        if i+1 == len(metric)//2:
            # Independent Schur solve at the boundary, without the inverse factor.
            j = i+1
            expected = np.linalg.solve(metric[j:, j:], metric[j:, :j] @
                                       (w[:, :j]-decode(code[:, :j], bits)).T)
            require(np.allclose(work[:, j:]-w[:, j:], expected.T,
                                atol=1e-7, rtol=1e-7), "conditional lift")
    return code


def layer(seed, n):
    streams = np.random.SeedSequence([seed, n]).spawn(4)
    rng, edit, test, null = [np.random.default_rng(s) for s in streams]
    m = n//2
    # Reflect a random frame onto a leading direction with two large channels.
    v = orthogonal(rng, n)
    top = rng.normal(size=n)/math.sqrt(n)
    top[0], top[m] = 2, -2
    u = v[:, 0]-top/np.linalg.norm(top)
    v -= 2*np.outer(u, u @ v)/(u @ u)
    lam = np.arange(1, n+1)**(-math.log(1e6)/math.log(n))
    lam /= lam.mean()
    x = (orthogonal(rng, n)*np.sqrt(lam)) @ v.T
    h = x.T @ x
    require(abs(np.linalg.cond(h)/1e6-1) < 1e-8, "spectrum")
    require(min(h[0, 0], h[m, m]) > n/5, "outliers")
    w = np.hstack([edit.normal(size=(8, 2)) @ edit.normal(size=(2, m))
                   for _ in range(2)])/math.sqrt(2)
    probes = x.T @ test.normal(size=(n, 128))
    a = h[m:, m:]
    lift = np.linalg.solve(a, h[m:, :m])
    s = h[:m, :m]-h[:m, m:] @ lift
    vals, basis = np.linalg.eigh(np.stack([(s+s.T)/2, a]))
    frame = np.zeros_like(h)
    frame[:m, :m], frame[m:, m:] = basis
    t = 0.15*np.trace(h)/n
    weights = (lam[0]-vals.ravel())**2/(vals.ravel()+t)
    weights *= n*t/weights.sum()
    random_frame = orthogonal(null, n)
    aligned = (frame*weights) @ frame.T
    penalties = {
        "zero": np.zeros_like(h), "fixed": t*np.eye(n), "block": aligned,
        "rotated": (random_frame*weights) @ random_frame.T,
        "permuted": (frame*null.permutation(weights)) @ frame.T,
        "diagonal": np.diag(null.permutation(np.diag(aligned))),
    }
    for name, p in penalties.items():
        if name != "zero":
            require(abs(np.trace(p)-n*t) < 1e-10, "trace matching")
        if name in ("rotated", "permuted"):
            require(np.allclose(np.linalg.eigvalsh(p), np.sort(weights), atol=1e-12),
                    "spectrum matching")
    return x, h, w, probes, penalties, s, lift


def diagnostics(output, w, probes, h, s, lift, exact_inputs):
    e = output-w
    loss, cross = exact_loss(output, *exact_inputs)
    m = len(s)
    r = e[:, m:]+e[:, :m] @ lift.T
    quotient = np.sum((e[:, :m] @ s)*e[:, :m])/e.size
    residual = np.sum((r @ h[m:, m:])*r)/e.size
    require(math.isclose(quotient+residual, float(loss), abs_tol=2e-10, rel_tol=1e-8),
            "independent exact distortion")
    baseline, predicted = w @ probes, output @ probes
    winner = baseline.argmax(axis=0)
    idx = winner, np.arange(len(winner))
    return dict(loss=str(loss), cross=str(cross), quotient=float(quotient),
                top=int((winner != predicted.argmax(axis=0)).sum()),
                sign=int((np.sign(baseline[idx]) != np.sign(predicted[idx])).sum()),
                mse=float(np.mean(e**2)))


def run(seed, n):
    x, h, w, probes, penalties, s, lift = layer(seed, n)
    exact_inputs = dyadic(w), dyadic(h)
    rho = np.linalg.eigvalsh(h)[-1]/2048
    for bits in (2, 3, 4):
        penalties["ideal"] = 3*4.0**(-bits)*np.eye(n)
        # Secondary controls cycle the same penalty multiset across widths.
        for offset in (1, 2):
            other = 2+(bits-2+offset) % 3
            penalties[f"cycle{offset}"] = 3*4.0**(-other)*np.eye(n)
        observed = grid(w @ x.T, bits)
        y = decode(observed, bits)
        for method in ("rtn", *penalties):
            metric = h+penalties.get(method, penalties["zero"])
            ev = np.linalg.eigvalsh(metric)
            stored = metric.astype(np.float16).astype(float)
            require(ev[0] > 0, "SPD solve")
            condition = float(ev[-1]/ev[0])
            inside = bool(ev[0] <= rho)
            lost = bool(np.linalg.eigvalsh(stored)[0] <= 0)
            require(not lost or np.linalg.norm(stored-metric, 2) >= ev[0],
                    "storage outside perturbation bound")
            for panel in ("weights", "replay"):
                if panel == "weights":
                    code = grid(w, bits) if method == "rtn" else compensate(w, metric, bits)
                    output = decode(code, bits)
                elif method == "rtn":
                    continue
                else:
                    code = observed
                    output = np.linalg.solve(metric, x.T @ y.T).T
                    require(np.max(np.abs((output @ x.T-y) @ x +
                                          output @ penalties[method])) < 1e-8, "normal equations")
                require(code.shape == (8, n) and int(code.max()) < 2**bits, "bit budget")
                yield dict(seed=seed, d=n, b=bits, panel=panel, method=method,
                           codes=hashlib.sha256(code.tobytes()).hexdigest(),
                           condition=condition, inside=inside, lost=lost,
                           **diagnostics(output, w, probes, h, s, lift, exact_inputs))


def aggregate(rows):
    losses = [Q(row["loss"]) for row in rows]
    cross = [Q(row["cross"]) for row in rows]
    require(len(rows) in (20, 120) and min(losses) >= 0, "coverage")
    stats = {}
    for key, values in {
        "loss": losses, "interference": list(map(abs, cross)),
        "condition": [r["condition"] for r in rows],
        "top": [Q(r["top"], 128) for r in rows],
        "sign": [Q(r["sign"], 128) for r in rows],
        "mse": [r["mse"] for r in rows],
    }.items():
        stats[key] = [float(sum(values)/len(rows)), float(max(values))]
    stats["exact_loss"] = [str(sum(losses)/len(rows)), str(max(losses))]
    stats["signed_cross_mean"] = str(sum(cross)/len(rows))
    stats["quotient_mean"] = math.fsum(r["quotient"] for r in rows)/len(rows)
    stats["inside"] = sum(r["inside"] for r in rows)
    stats["lost"] = sum(r["lost"] for r in rows)
    return stats


def summarise(rows):
    require(len(rows) == 19*120, "missing arm")
    tables, gates, cycles = {}, {}, {}
    for panel in ("weights", "replay"):
        subset = [r for r in rows if r["panel"] == panel]
        methods = sorted({r["method"] for r in subset})
        failures = {"block": [], "ideal": []}
        cycles[panel] = []
        for n, b in [(0, 0)]+[(n, b) for n in (32, 64) for b in (2, 3, 4)]:
            key = f"{panel}/{n}/{b}"
            groups = {m: [r for r in subset if r["method"] == m and
                          (not n or (r["d"], r["b"]) == (n, b))] for m in methods}
            table = {m: aggregate(g) for m, g in groups.items()}
            for candidate in failures:
                for base in ("fixed", "rotated", "permuted", "diagonal"):
                    delta = [Q(a["loss"])-Q(z["loss"]) for a, z in
                             zip(groups[candidate], groups[base], strict=True)]
                    table[candidate]["wtl_"+base] = [
                        sum(v < 0 for v in delta), delta.count(0), sum(v > 0 for v in delta)]
                    if n and sum(delta) >= 0:
                        failures[candidate].append(f"{n}/{b}/{base}")
            if n:
                for control in ("cycle1", "cycle2"):
                    if Q(table["ideal"]["exact_loss"][0]) >= Q(table[control]["exact_loss"][0]):
                        cycles[panel].append(f"{n}/{b}/{control}")
            tables[key] = table
        gates[panel] = failures
    return tables, gates, cycles


def compare(a, b, where=""):
    if isinstance(a, dict):
        require(a.keys() == b.keys(), where)
        for key in a:
            compare(a[key], b[key], where+"/"+key)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, where+f"/{i}")
    elif isinstance(a, float) or (isinstance(a, str) and "/" in a and
                                 a.split("/")[0].lstrip("-").isdigit() and a.count("/") == 1):
        require(math.isclose(float(Q(a)), float(Q(b)), rel_tol=2e-7, abs_tol=2e-10), where)
    else:
        require(a == b, where)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    result = exact()
    if args.exact:
        print(json.dumps(result, sort_keys=True))
        return
    global np
    import numpy as np
    rows = [row for seed in range(8100, 8120) for n in (32, 64) for row in run(seed, n)]
    tables, failures, cycles = summarise(rows)
    cert = dict(schema=1, cycle_failures=cycles, rational=result, rows=rows, summary=tables, failed_comparisons=failures,
                protocol=hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest(),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.write:
        args.write.write_text(json.dumps(cert, sort_keys=True, allow_nan=False,
                                        separators=(",", ":"))+"\n", encoding="utf-8")
    else:
        saved = json.loads((ROOT/"BENCHMARK_CERT.json").read_bytes())
        require(summarise(saved["rows"]) == (saved["summary"], saved["failed_comparisons"],
                                           saved["cycle_failures"]),
                "inconsistent saved aggregation")
        compare(cert, saved)
    print(json.dumps(dict(exact=result["checks"], kills=len(result["mutants_rejected"]),
                          rows=len(rows), failures=failures, cycle_failures=cycles), sort_keys=True))


if __name__ == "__main__":
    main()
