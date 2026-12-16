"""Exact storage-phase and inverse-distortion checks.

A risk-optimal ridge shift is compared against a finite storage floor.
Falling below the floor can mean a singular, still semidefinite block
rather than an indefinite one, so saturation of the floor may forbid
repair even though no negative direction appears. For the inverse
forms, a successful factorization is not by itself a guarantee of
accuracy: a shift comparable to a small eigenvalue materially changes
its inverse.
"""

from fractions import Fraction
from math import isqrt
from typing import NamedTuple

from ._matrix import eye, is_pd, matrix_entries, require_symmetric, solve_spd, sub

Q = Fraction


def _scalar_rational(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name}: expected a rational scalar")
    return Fraction(value)


def risk_psd_phase_check(amax, b, s, h, *, include_tie=False):
    """Strict phase test amax^2 > 3 4^b s h, with optional tie.

    amax, s and h must be rational with amax > 0, s > 0 and finite
    h >= 0; b must be a nonnegative strict integer bit count and
    include_tie a bool. Returns True exactly when amax^2 exceeds
    3 4^b s h, or equals it when include_tie is set. The scope is the
    risk-optimal ridge pressure given a finite storage floor: the tie
    is admitted only when the closed boundary is part of the phase.
    """
    amax = _scalar_rational(amax, "risk_psd_phase_check amax")
    s = _scalar_rational(s, "risk_psd_phase_check s")
    h = _scalar_rational(h, "risk_psd_phase_check h")
    if isinstance(b, bool) or not isinstance(b, int):
        raise TypeError("risk_psd_phase_check: b must be an integer")
    if b < 0:
        raise ValueError("risk_psd_phase_check: b must be nonnegative")
    if not isinstance(include_tie, bool):
        raise TypeError("risk_psd_phase_check: include_tie must be a bool")
    if amax <= 0:
        raise ValueError("risk_psd_phase_check: amax must be positive")
    if s <= 0:
        raise ValueError("risk_psd_phase_check: s must be positive")
    if h < 0:
        raise ValueError("risk_psd_phase_check: h must be nonnegative")
    diff = amax ** 2 - 3 * 4 ** b * s * h
    return diff > 0 or (include_tie and diff == 0)


def _e2(C, B):
    """Squared inverse distortion sum D[i][j] D[j][i] for D = C^-1 B - I.

    Note this is the trace-of-square style sum over exchanged indices,
    not the Frobenius sum of squares; the two agree only when D is
    symmetric, which requires C and B to commute.
    """
    n = len(C)
    D = sub(solve_spd(C, B), eye(n))
    total = Fraction(0)
    for i in range(n):
        for j in range(n):
            total += D[i][j] * D[j][i]
    return total


def _sqrt_ceiling(x, bits):
    """Smallest multiple of 2^-bits greater than or equal to sqrt(x).

    Exactness is preserved when x is the square of a rational, detected
    by perfect-square numerator and denominator; then the exact root is
    returned even when it is finer than the grid. Otherwise integer
    square root on the scaled value with exact square comparisons gives
    the outward grid endpoint. No floating point is used.
    """
    if x == 0:
        return Fraction(0)
    p, q = x.numerator, x.denominator
    ip, iq = isqrt(p), isqrt(q)
    if ip * ip == p and iq * iq == q:
        return Fraction(ip, iq)
    scale = 1 << bits
    num = p * scale * scale
    m = isqrt(num // q) + 1
    while m * m * q < num:
        m += 1
    while m > 1 and (m - 1) * (m - 1) * q >= num:
        m -= 1
    return Fraction(m, scale)


class InverseDistortionEnvelope(NamedTuple):
    """Exact envelope for the inverse quadratic form ratio.

    The ratio r' B^-1 r / r' C^-1 r over nonzero directions r lies in
    [1/(1 + sqrt(forward_squared)), 1 + sqrt(reverse_squared)]. Both
    squared deviations are exact rationals; the endpoints themselves
    need not be. Successful factorization of the stored form is not by
    itself a guarantee of accuracy.
    """

    forward_squared: Fraction
    reverse_squared: Fraction

    def contains(self, ratio):
        """Exact membership test of a positive rational ratio."""
        ratio = _scalar_rational(ratio, "contains ratio")
        if ratio <= 0:
            raise ValueError("contains: ratio must be positive")
        lower_ok = ratio >= 1 or (1 / ratio - 1) ** 2 <= self.forward_squared
        upper_ok = ratio <= 1 or (ratio - 1) ** 2 <= self.reverse_squared
        return lower_ok and upper_ok

    def bounds(self, bits=32):
        """Outward rational endpoints (lower, upper) on the 2^-bits grid.

        bits must be a nonnegative strict integer. Each square root is
        ceiled outward to the grid, exactly preserving rational square
        roots, so the returned rationals enclose the exact endpoints.
        """
        if isinstance(bits, bool) or not isinstance(bits, int):
            raise TypeError("bounds: bits must be an integer")
        if bits < 0:
            raise ValueError("bounds: bits must be nonnegative")
        lower = 1 / (1 + _sqrt_ceiling(self.forward_squared, bits))
        upper = 1 + _sqrt_ceiling(self.reverse_squared, bits)
        return (lower, upper)


def inverse_distortion_envelope(C, B):
    """Return the InverseDistortionEnvelope of equal-size SPD forms C, B.

    forward_squared is the exchanged-index sum of D = C^-1 B - I and
    reverse_squared the same sum with the roles reversed. Both forms
    must be symmetric positive definite; nonsymmetric or semidefinite
    inputs raise ValueError.
    """
    C = require_symmetric(C, "inverse_distortion_envelope C")
    B = require_symmetric(B, "inverse_distortion_envelope B")
    if len(C) != len(B):
        raise ValueError(
            f"inverse_distortion_envelope: size mismatch {len(C)} vs {len(B)}"
        )
    if not is_pd(C):
        raise ValueError("inverse_distortion_envelope: C must be positive definite")
    if not is_pd(B):
        raise ValueError("inverse_distortion_envelope: B must be positive definite")
    return InverseDistortionEnvelope(
        forward_squared=_e2(C, B),
        reverse_squared=_e2(B, C),
    )
