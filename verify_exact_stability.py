"""Replay small exact witnesses, without dependencies or a test runner."""

from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import sys

# Isolated mode omits the script's directory. Import the adjacent checkout.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_stability as es


def equal(label: str, observed: object, expected: object) -> None:
    if observed != expected:
        raise ValueError(f"{label}: got {observed!r}, expected {expected!r}")


def editing() -> None:
    # Orthogonal frame (3,4), (-4,3). An edit on the second input need
    # not have its output along the second axis.
    p = ((Q(9, 25), Q(12, 25)), (Q(12, 25), Q(16, 25)))
    x = ((0, 2), (1, 0))
    e = es.right_project_edit(x, p)
    equal("protected action", tuple(3*a + 4*b for a, b in e), (0, 0))
    equal("free action", tuple(-4*a + 3*b for a, b in e), (6, -4))
    equal("pointwise edit", es.check_invariance(e, p), (True, True))
    equal("invariant scaling", es.check_invariance(p, p), (True, False))
    # Completing the square: y is fixed, v = By = (2,-1).
    # u = (-1,1) minimises u'A u + 2u'v for this protected block.
    equal("Schur gain", es.schur_forgone_gain(((3, 1), (1, 2)),
                                              ((2,), (-1,)), (1,)), 3)


def policy() -> None:
    alpha = Q(2, 3)
    for group in combinations_with_replacement((0, alpha, 1), 6):
        mean = Q(sum(group), len(group))
        z = es.a_safe_advantages(group)
        equal("one coefficient per answer", len(z), len(group))
        for reward, coeff in zip(group, z):
            if reward == 1:
                equal("full credit unchanged", coeff, 1 - mean)
            else:
                equal("wrong sign", coeff <= 0, True)
            if reward == alpha:
                equal("partial boundary",
                      es.partial_credit_positive_check(alpha, group.count(0),
                                                       group.count(1)), reward > mean)
    z = es.a_safe_advantages((0, Q(3, 4), 1))
    wrong_row = ((-1, Q(1, 4), Q(3, 4)),)
    equal("positive wrong derivative", sum(a*b for a, b in zip(z, wrong_row[0])),
          Q(43, 48))
    equal("Gram rejection", es.projected_gram_nonpositive(wrong_row, z), False)


def loops() -> None:
    # Rank-one nominal step: ||A|| = ||(3,4)|| * ||(5,12)|| / 100.
    w = ((Q(15, 100), Q(36, 100)), (Q(20, 100), Q(48, 100)))
    q = es.looped_contraction_margin(w, 1, -1, Q(7, 20))
    equal("entire perturbation ball", q.at_most(1), True)
    equal("closed is not strict", q.contractive, False)
    equal("sub-ulp query", q.at_most(1 - Q(1, 2**100)), False)
    equal("super-ulp query", q.below(1 + Q(1, 2**100)), True)
    delta, k = Q(1, 5), 3
    c = es.jordan_destabilization_threshold(delta, k)
    equal("unit root", delta**2 - k*c, 0)
    # Differentiate a neutral Jordan trajectory from e2 at bridge weight 0.
    x, y, dx, dy = 0, 1, 0, 0
    for t in range(10):
        equal("neutral variation", es.jordan_neutral_growth(k, t), dx)
        x, dx, dy = x + k*y, dx + k*dy, dy + x
    g = ((1, 0), (0, -1))
    skew = ((0, -1), (1, 0))
    equal("raw negation", es.walsh_error_negation_check(((0, 0), (0, 0)), g,
                                                        skew, ((1, 0), (0, 1))),
          (True, True))
    # Opposite skew errors do not cancel: (I-D)(I+D)e1 = 2e1.
    after = (1 + skew[0][0], skew[1][0])
    pair = tuple(t - sum(s*u for s, u in zip(row, after))
                 for t, row in zip(after, skew))
    equal("nonzero double write", pair, (2, 0))


def storage() -> None:
    # Unit-tick nearest/even, c=2 and d=1/8. The first upper
    # cell boundary is 2.5 and belongs to the collapsed block.
    h = Q(3, 8)
    for peak in (2, 3, 4):
        s, bits = 2, 1
        shift = Q(peak**2, 3 * 4**bits * s)
        stored_pd = round(2 + Q(1, 8) + shift) > round(2 - Q(1, 8))
        equal("stored ridge block", es.risk_psd_phase_check(peak, bits, s, h),
              stored_pd)
    # For these noncommuting forms the inverse quadratic forms are
    # available by hand; test non-eigenvector directions as well.
    env = es.inverse_distortion_envelope(((2, 1), (1, 2)), ((1, 0), (0, 2)))
    equal("forward trace", env.forward_squared, Q(2, 3))
    equal("reverse trace", env.reverse_squared, 2)
    for a, b in product(range(-2, 3), repeat=2):
        if (a, b) != (0, 0):
            ratio = Q(3 * (2*a*a + b*b), 4 * (a*a - a*b + b*b))
            equal("radial ratio", env.contains(ratio), True)


Point = tuple[int, int]


def segment_distance(p: Point, left: Point, right: Point) -> Q:
    """Independent primal oracle: minimise the maximum of four affine costs."""
    dx, dy = right[0] - left[0], right[1] - left[1]
    a, b = p[0] - left[0], p[1] - left[1]
    lines = ((0, 0), (a, -dx), (-a, dx), (b, -dy))
    ts = {Q(0), Q(1)}
    for (u, v), (w, z) in combinations(lines, 2):
        if v != z:
            t = Q(w-u, v-z)
            if 0 < t < 1:
                ts.add(t)
    return min(max(c + m*t for c, m in lines) for t in ts)


def geometry() -> None:
    grid = tuple(product((-1, 0, 1), repeat=2))
    for points in combinations_with_replacement(grid, 4):
        for j, p in enumerate(points):
            rivals = points[:j] + points[j+1:]
            # At each rival slope in the hull's domain, the highest point
            # is on a segment between two rivals (including endpoints).
            dist = min(segment_distance(p, u, v) for u, v in combinations(rivals, 2))
            equal("dual hull versus primal distance", es.tropical_label_radius(points, j),
                  dist / 2)
    for x in ((2, 0, 0, 0), (1, -1, 1, 1), (3, -2, 1, 1)):
        mean = Q(sum(a*a for a in x), 4)
        total = Q(0)
        for signs in product((-1, 1), repeat=4):
            a, b, c, d = (t*s for t, s in zip(x, signs))
            raw = (a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d)
            total += sum((Q(y*y, 4) - mean)**2 for y in raw) / 4
        equal("all signed Walsh transforms", es.fwht_sign_variance(x), total / 16)


if __name__ == "__main__":
    for family in (editing, policy, loops, storage, geometry):
        family()
        print(f"{family.__name__}: PASS")
