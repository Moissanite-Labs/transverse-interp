"""Exact tropical label radius and Walsh sign variance.

A label survives as the unique maximizer of the upper line envelope
somewhere on the real line, not at one fixed input. Slopes and
intercepts move independently in the box model, so at query x a
perturbation of radius r can shift each line value by r (1 + |x|).
The margin of one line over another at x, normalized by 1 + |x|, is
monotone in x between envelope switches and 0, so the best normalized
margin is attained at a limit, at 0, or at an envelope switch; the
radius is half of that best margin because both the labelled line and
its rivals move inside the box.
"""

import math
from fractions import Fraction

from ._matrix import vector_entries

Q = Fraction


def _point_entries(points):
    if not isinstance(points, (list, tuple)):
        raise TypeError("tropical_label_radius: points must be a list or tuple")
    if len(points) == 0:
        raise ValueError("tropical_label_radius: points must be nonempty")
    out = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("tropical_label_radius: each point needs exactly 2 coordinates")
        row = vector_entries(point, "tropical_label_radius point")
        out.append(row)
    return tuple(out)


def tropical_label_radius(points, j):
    """Half the best normalized margin of line j over its rivals.

    points is a nonempty sequence of rational 2-coordinate pairs read
    as (slope, intercept) of lines on the real query line; there is no
    axis cap because points are not matrix operands. j must be a
    nonnegative strict integer index in bounds. Returns the exact
    Fraction radius, or math.inf when the label is the only line.

    The rival upper envelope is built by deduplicating slopes at their
    maximum intercept, sorting slopes ascending, and sweeping while
    each new line intersects the previous top at
    x = (prev_b - b) / (a - prev_a), popping the previous line while
    that intersection falls at or before the previous entry; the first
    envelope line has no entry. The best margin is the maximum of zero,
    the two slope limits a_j - max_a and min_a - a_j, the intercept
    margin b_j - max_b at x = 0, and the normalized margin
    ((a_j - a) x + b_j - b) / (1 + |x|) at each finite remaining
    envelope entry x. A duplicate or inactive line has radius zero.
    The radius is best/2 because rival lines inside the box move
    against the label at the same time.
    """
    points = _point_entries(points)
    if isinstance(j, bool) or not isinstance(j, int):
        raise TypeError("tropical_label_radius: j must be an integer")
    if j < 0 or j >= len(points):
        raise ValueError("tropical_label_radius: j out of bounds")
    if len(points) == 1:
        return math.inf
    aj, bj = points[j]
    rivals = points[:j] + points[j + 1:]
    by_slope = {}
    for a, b in rivals:
        if a not in by_slope or b > by_slope[a]:
            by_slope[a] = b
    lines = sorted(by_slope.items())
    envelope = []
    for a, b in lines:
        while envelope:
            pa, pb, pe = envelope[-1]
            x = (pb - b) / (a - pa)
            if pe is not None and x <= pe:
                envelope.pop()
                continue
            envelope.append((a, b, x))
            break
        else:
            envelope.append((a, b, None))
    max_a = max(a for a, _ in lines)
    min_a = min(a for a, _ in lines)
    max_b = max(b for _, b in lines)
    best = max(Fraction(0), aj - max_a, min_a - aj, bj - max_b)
    for a, b, entry in envelope:
        if entry is None:
            continue
        x = entry
        margin = ((aj - a) * x + bj - b) / (1 + abs(x))
        if margin > best:
            best = margin
    return best / 2


def fwht_sign_variance(x):
    """Expected spatial variance of squared normalized FWHT coordinates.

    x must be a nonempty rational vector whose length is a power of
    two. The exact value is
    2 (sum(t t)^2 - sum(t^4)) / len(x)^2,
    the expectation over independent uniform sign flips of the spatial
    variance of the squared normalized Walsh transform coordinates.
    Sign mixing flattens an isolated spike toward zero variance, but a
    vector of flat magnitudes can acquire variance after mixing, so
    neither direction is monotone in the input spread.
    """
    x = vector_entries(x, "fwht_sign_variance x")
    n = len(x)
    if n & (n - 1):
        raise ValueError("fwht_sign_variance: length must be a power of two")
    sum2 = sum(t * t for t in x)
    sum4 = sum(t ** 4 for t in x)
    return Q(2) * (sum2 * sum2 - sum4) / (n * n)
