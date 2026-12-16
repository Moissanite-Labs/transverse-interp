"""Exact contraction margin checks for damped loops.

The contraction factor q = sqrt(lambda_max(A' A)) + noise with
A = (1 - eta) I + alpha W and noise = abs(alpha) epsilon need not be
rational, but comparisons against rational targets are exact because
r r I - A' A is a symmetric rational matrix and semidefiniteness is
decided exactly.

q < 1 is the strict threshold for robust spectral-norm contraction of
the matched damped step. For matched bounded reference error with the
same initial state and drives, the uniform trajectory error is at most
H abs(alpha) epsilon / (1 - q), and at most H epsilon / gamma whenever
1 - q >= gamma abs(alpha). This compares against the matched damped
reference, not the original undamped reference.
"""

import math
from fractions import Fraction
from typing import NamedTuple

from ._matrix import (
    add,
    det,
    eye,
    is_pd,
    is_psd,
    is_zero,
    matmul,
    matrix_entries,
    require_orthogonal,
    require_projector,
    sub,
    transpose,
)

Q = Fraction


def _scalar_rational(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name}: expected a rational scalar")
    return Fraction(value)


def _scaled_identity(coeff, n):
    return tuple(
        tuple(coeff if i == j else Fraction(0) for j in range(n))
        for i in range(n)
    )


def _psd_gap(r, gram):
    n = len(gram)
    return is_psd(sub(_scaled_identity(r * r, n), gram))


def _pd_gap(r, gram):
    n = len(gram)
    return is_pd(sub(_scaled_identity(r * r, n), gram))


class ContractionMargin(NamedTuple):
    """Immutable exact representation of q = sigma_max(gram) + noise.

    gram is the symmetric positive semidefinite matrix A' A of the
    nominal damped step and noise the nonnegative rational perturbation
    budget abs(alpha) epsilon. at_most and below answer exact rational
    comparisons; contractive is the strict spectral contraction test
    below(1); bounds returns a certified enclosing rational interval.
    """

    gram: tuple
    noise: Fraction

    def at_most(self, target):
        """Exact non-strict test q <= target for a rational target."""
        target = _scalar_rational(target, "at_most target")
        r = target - self.noise
        return r >= 0 and _psd_gap(r, self.gram)

    def below(self, target):
        """Exact strict test q < target for a rational target."""
        target = _scalar_rational(target, "below target")
        r = target - self.noise
        return r > 0 and _pd_gap(r, self.gram)

    @property
    def contractive(self):
        """True exactly when q < 1, strict spectral contraction."""
        return self.below(Fraction(1))

    def bounds(self, bits=32):
        """Certified rational interval enclosing q with width <= 2^-bits.

        bits must be a nonnegative strict integer. The singular value
        is bracketed in [0, hi] where hi is a positive power-of-two
        integer with hi hi >= trace(gram), then bisected by exact
        semidefinite comparisons; the noise is added to both endpoints
        afterwards. When an endpoint equals q exactly, which is easy to
        detect through a singular semidefinite gap or a zero Gram, the
        degenerate exact interval is returned. No floating point is
        used at any stage.
        """
        if isinstance(bits, bool) or not isinstance(bits, int):
            raise TypeError("bounds: bits must be an integer")
        if bits < 0:
            raise ValueError("bounds: bits must be nonnegative")
        gram = [list(row) for row in self.gram]
        n = len(gram)
        if is_zero(self.gram):
            return (self.noise, self.noise)
        trace = sum(gram[i][i] for i in range(n))
        hi = 1
        while hi * hi < trace:
            hi *= 2
        lo = Fraction(0)
        hi = Fraction(hi)
        width = Fraction(1, 2 ** bits) if bits else Fraction(1)
        while hi - lo > width:
            mid = (lo + hi) / 2
            if _psd_gap(mid, self.gram):
                hi = mid
            else:
                lo = mid
        gap = sub(_scaled_identity(hi * hi, n), self.gram)
        if is_psd(gap) and det(gap) == 0:
            exact = hi + self.noise
            return (exact, exact)
        return (lo + self.noise, hi + self.noise)


def looped_contraction_margin(W, eta, alpha, epsilon):
    """Return the ContractionMargin of the damped step A.

    W must be a square rational matrix; eta, alpha and epsilon rational
    scalars with epsilon >= 0. The nominal step is
    A = (1 - eta) I + alpha W, the Gram matrix is A' A, and the noise
    is abs(alpha) epsilon.
    """
    W = matrix_entries(W, "looped_contraction_margin W")
    rows = len(W)
    if rows != len(W[0]):
        raise ValueError("looped_contraction_margin: W must be square")
    eta = _scalar_rational(eta, "looped_contraction_margin eta")
    alpha = _scalar_rational(alpha, "looped_contraction_margin alpha")
    epsilon = _scalar_rational(epsilon, "looped_contraction_margin epsilon")
    if epsilon < 0:
        raise ValueError("looped_contraction_margin: epsilon must be nonnegative")
    one_minus = 1 - eta
    A = tuple(
        tuple(
            (one_minus if i == j else Fraction(0)) + alpha * W[i][j]
            for j in range(rows)
        )
        for i in range(rows)
    )
    gram = matmul(transpose(A), A)
    return ContractionMargin(gram=gram, noise=abs(alpha) * epsilon)


def jordan_destabilization_threshold(delta, K):
    """Return delta^2 / K, the reverse bridge scale to a unit root.

    delta must be rational with 0 < delta < 1 and K rational positive.
    A bridge weight below this threshold keeps the destabilizing
    perturbation under the unit-root gap scale.
    """
    delta = _scalar_rational(delta, "jordan_destabilization_threshold delta")
    K = _scalar_rational(K, "jordan_destabilization_threshold K")
    if not 0 < delta < 1:
        raise ValueError("jordan_destabilization_threshold: delta must lie in (0, 1)")
    if K <= 0:
        raise ValueError("jordan_destabilization_threshold: K must be positive")
    return delta ** 2 / K


def jordan_neutral_growth(K, T):
    """Return K^2 comb(T, 3), the unit first variation upper entry.

    K must be rational positive and T a nonnegative strict integer.
    This is the magnitude of the upper-entry first variation of a
    neutral Jordan trajectory started at the second basis vector with
    unit bridge weight; it is one entry of the variation, not the full
    defect of the chain.
    """
    K = _scalar_rational(K, "jordan_neutral_growth K")
    if K <= 0:
        raise ValueError("jordan_neutral_growth: K must be positive")
    if isinstance(T, bool) or not isinstance(T, int):
        raise TypeError("jordan_neutral_growth: T must be an integer")
    if T < 0:
        raise ValueError("jordan_neutral_growth: T must be nonnegative")
    return K ** 2 * math.comb(T, 3)


class GaugeCheck(NamedTuple):
    """Outcome of walsh_error_negation_check.

    commutes is True when the nominal step and the gauge commute on the
    reached span; negates is True when the gauge conjugates the error
    to its negative on the reached span. Both are raw single-write
    tests: even when both hold, alternating opposite errors can still
    amplify through their products, so product cancellation must be
    checked separately from raw negation.
    """

    commutes: bool
    negates: bool


def walsh_error_negation_check(W, G, delta, P):
    """Test gauge commutation and error negation on the reached span.

    W, G, delta and P must be square rational matrices of one common
    size, with G orthogonal and P an orthogonal projector. Returns
    GaugeCheck(commutes, negates) with
    commutes = is_zero((W G - G W) P) and
    negates = is_zero((G' delta G + delta) P).
    The gauge is arbitrary orthogonal, including signed Walsh
    permutations and reflections; the restriction to P separates what
    is reached from what is merely written.
    """
    W = matrix_entries(W, "walsh_error_negation_check W")
    G = matrix_entries(G, "walsh_error_negation_check G")
    delta = matrix_entries(delta, "walsh_error_negation_check delta")
    P = matrix_entries(P, "walsh_error_negation_check P")
    shapes = {(len(M), len(M[0])) for M in (W, G, delta, P)}
    if len(shapes) != 1 or len(W) != len(W[0]):
        raise ValueError("walsh_error_negation_check: operands must be square of one size")
    require_orthogonal(G, "walsh_error_negation_check G")
    require_projector(P, "walsh_error_negation_check P")
    commutes = is_zero(matmul(sub(matmul(W, G), matmul(G, W)), P))
    conjugated = add(matmul(matmul(transpose(G), delta), G), delta)
    negates = is_zero(matmul(conjugated, P))
    return GaugeCheck(commutes=commutes, negates=negates)
