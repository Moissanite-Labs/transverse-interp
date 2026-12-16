"""Exact advantage shaping checks.

Clipping centred coefficients by reward class preserves full credit on
binary rewards but can lose exact centering, and a clipped coefficient
does not by itself bound probabilities: a monitored wrong score slope
can still be positive, in which case a cone repair can be needed.
"""

from fractions import Fraction

from ._matrix import dot, matrix_entries, vector_entries

Q = Fraction


def a_safe_advantages(rewards, threshold=1):
    """Return centred coefficients clipped by reward class.

    rewards must be a nonempty sequence of rational scalars (signed
    rewards are supported) and threshold a rational scalar, defaulting
    to 1. With mean = sum(rewards)/len(rewards) each coefficient is
    max(0, t - mean) when t >= threshold and min(0, t - mean) otherwise,
    returned as a tuple. Full credit on binary rewards in [0, 1] keeps
    its exact centred coefficient; partial and failing classes can only
    keep or reverse their sign. The result can lose exact centering and
    can bias the update, and a positive coefficient is not by itself a
    probability guarantee.
    """
    rewards = vector_entries(rewards, "a_safe_advantages rewards")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, Fraction)):
        raise TypeError("a_safe_advantages: threshold must be rational")
    threshold = Fraction(threshold)
    mean = sum(rewards) / len(rewards)
    zero = Fraction(0)
    return tuple(
        max(zero, t - mean) if t >= threshold else min(zero, t - mean)
        for t in rewards
    )


def _strict_counts(n0, k):
    for value, name in ((n0, "n0"), (k, "k")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"partial_credit_positive_check: {name} must be an integer")
        if value < 0:
            raise ValueError(f"partial_credit_positive_check: {name} must be nonnegative")


def partial_credit_positive_check(alpha, n0, k):
    """Strict sign test alpha n0 > (1 - alpha) k for the partial tier.

    alpha is the rational partial reward with 0 < alpha < 1; n0 and k
    are the nonnegative integer counts of the zero and full-credit
    answers. The test is the sign of the pre-clipping interior tier:
    the interior answers share one centred coefficient regardless of
    how many of them there are, so their own count never enters.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, Fraction)):
        raise TypeError("partial_credit_positive_check: alpha must be rational")
    alpha = Fraction(alpha)
    if not 0 < alpha < 1:
        raise ValueError("partial_credit_positive_check: alpha must lie in (0, 1)")
    _strict_counts(n0, k)
    return alpha * n0 > (1 - alpha) * k


def projected_gram_nonpositive(rows, weights):
    """Return True when every monitored wrong row has nonpositive slope.

    rows are the already selected monitored wrong rows of the projected
    score Gram, a rectangular matrix whose column count matches the
    length of the nonempty rational weights. Because the rows are
    selected rather than constructed, no symmetry or semidefiniteness
    is required of them. Each row is dotted with the weights and every
    such slope must be <= 0; an empty selection is vacuously True while
    the weights are still validated.

    A nonpositive certificate is a local derivative statement for
    affine-softmax logits: the first-order step cannot raise any
    monitored wrong score. It is not a finite-step guarantee, and it
    does not extend to arbitrary nonlinear feature maps; when some
    slope is positive a cone repair can still restore a descent step.
    """
    weights = vector_entries(weights, "projected_gram_nonpositive weights")
    if rows is None or len(rows) == 0:
        return True
    rows = matrix_entries(rows, "projected_gram_nonpositive rows")
    if len(rows[0]) != len(weights):
        raise ValueError(
            f"projected_gram_nonpositive: rows have {len(rows[0])} columns "
            f"but weights have {len(weights)}"
        )
    return all(dot(row, weights) <= 0 for row in rows)
