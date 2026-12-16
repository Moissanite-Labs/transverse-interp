# SPDX-License-Identifier: MIT
"""Exact guards for signed-permutation updates and signed affine rollouts.

Use integers or fractions for gates. Gram and response checks run before any
rounding of matrices, homogeneous masses, or scalar readouts.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Iterable, Mapping

Rational = int | Fraction
Matrix = tuple[tuple[Rational, Rational], tuple[Rational, Rational]]
Path = tuple[Matrix, ...]

IDENTITY = ((1, 0), (0, 1))
SWAP = ((0, 1), (1, 0))
REFLECTION = ((1, 0), (0, -1))
ZERO = ((0, 0), (0, 0))
MASS_FLOOR = Fraction(1, 4)


def _q(value: Rational) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("Expected an integer or Fraction")
    return Fraction(value)


def _multiply(left: Matrix, right: Matrix) -> Matrix:
    return tuple(
        tuple(row[0] * x + row[1] * y for x, y in zip(*right))
        for row in left
    )


def _mixture(entries: Iterable[tuple[Rational, Matrix]]) -> Matrix:
    cells = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    for weight, matrix in entries:
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                cells[i][j] += weight * value
    return tuple(tuple(row) for row in cells)


D4 = tuple(
    _mixture(((sign, _multiply(left, right)),))
    for sign, left, right in product((1, -1), (IDENTITY, SWAP), (IDENTITY, REFLECTION))
)
_D4_SET = frozenset(D4)


def _distribution(values: Iterable[Rational]) -> tuple[Fraction, ...]:
    probabilities = tuple(_q(value) for value in values)
    if any(value < 0 for value in probabilities) or sum(probabilities) != 1:
        raise ValueError("Probabilities must be nonnegative and sum to one")
    return probabilities


def _probability(value: Rational) -> Fraction:
    probability = _q(value)
    if not 0 <= probability <= 1:
        raise ValueError("Gate probability must lie in [0, 1]")
    return probability


def verify_d4_closure() -> bool:
    """Check the eight Pauli words, their isometry Grams and all products."""
    return (
        len(_D4_SET) == 8
        and all(mixed_gram(element) == IDENTITY for element in D4)
        and all(_multiply(left, right) in _D4_SET for left, right in product(D4, repeat=2))
    )


def d4_barycenter(probabilities: Iterable[Rational]) -> Matrix:
    """Mix the eight generators in the order given by D4."""
    weights = _distribution(probabilities)
    if len(weights) != len(D4):
        raise ValueError("Expected eight generator probabilities")
    return _mixture(zip(weights, D4))


def mixed_gram(matrix: Matrix) -> Matrix:
    """Return the exact column Gram of a two-dimensional operator."""
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Expected a 2 by 2 operator")
    exact = tuple(tuple(_q(value) for value in row) for row in matrix)
    return _multiply(tuple(zip(*exact)), exact)


def _determinant(matrix: Matrix) -> Rational:
    (a, b), (c, d) = matrix
    return a * d - b * c


@dataclass(frozen=True)
class MixedUpdateAudit:
    operator: Matrix
    gram: Matrix
    norm_bound: Fraction

    @property
    def degenerate(self) -> bool:
        return _determinant(self.gram) == 0

    @property
    def annihilates(self) -> bool:
        return self.operator == ZERO


def audit_mixed_update(
    retention: Rational,
    null_mass: Rational,
    routes: Iterable[tuple[Rational, Rational, Iterable[Rational]]],
) -> MixedUpdateAudit:
    """Check a soft step given routes of (mass, role, generator probabilities).

    Each route interpolates identity with a D4 barycenter. The null mass has
    zero operator contribution. The contraction check uses positive
    semidefiniteness of bound squared times identity minus the mixed Gram.
    """
    g = _probability(retention)
    a0 = _probability(null_mass)
    entries = [(g, IDENTITY)]
    mass = a0
    for weight, role, generators in routes:
        weight = _probability(weight)
        role = _probability(role)
        mass += weight
        active = (1 - g) * weight
        entries.append((active * (1 - role), IDENTITY))
        entries.append((active * role, d4_barycenter(generators)))
    if mass != 1:
        raise ValueError("Route masses and null mass must sum to one")
    operator = _mixture(entries)
    gram = mixed_gram(operator)
    bound = g + (1 - g) * (1 - a0)
    slack = _mixture(((bound**2, IDENTITY), (-1, gram)))
    if bound > 1 or min(slack[0][0], slack[1][1], _determinant(slack)) < 0:
        raise ValueError("Mixed operator violates its contraction bound")
    return MixedUpdateAudit(operator, gram, bound)


def _unique_maximum(weights: tuple[Fraction, ...]) -> int | None:
    peak = max(weights)
    return weights.index(peak) if weights.count(peak) == 1 else None


def select_discrete_update(
    edge_probabilities: Iterable[Rational],
    generators_by_edge: Iterable[Iterable[Rational]],
) -> Matrix | None:
    """Select a unique winning edge and generator, or abstain on a tie.

    Edge index zero is the skip edge and applies identity. The remaining
    edges each carry eight generator probabilities in D4 order.
    """
    edges = _distribution(edge_probabilities)
    generators = tuple(_distribution(row) for row in generators_by_edge)
    if len(edges) != 1 + len(generators) or any(len(row) != len(D4) for row in generators):
        raise ValueError("Expected a skip edge and eight generators for each ordinary edge")
    edge = _unique_maximum(edges)
    if edge is None:
        return None
    if edge == 0:
        return IDENTITY
    generator = _unique_maximum(generators[edge - 1])
    return None if generator is None else D4[generator]


@dataclass(frozen=True)
class PathDistributionAudit:
    endpoint_masses: tuple[tuple[Matrix, Fraction], ...]
    barycenter: Matrix
    gram: Matrix

    @property
    def degenerate(self) -> bool:
        return _determinant(self.gram) == 0


def audit_path_distribution(paths: Mapping[Path, Rational]) -> PathDistributionAudit:
    """Push a joint law on discrete paths through right-ordered multiplication.

    Keep the endpoint masses so that cancellation in the mean remains visible.
    The empty path applies identity and paths may have different lengths.
    """
    weights = _distribution(paths.values())
    endpoints = dict.fromkeys(D4, Fraction(0))
    for path, weight in zip(paths, weights):
        endpoint = IDENTITY
        for operator in path:
            if operator not in _D4_SET or any(
                type(value) not in (int, Fraction) for row in operator for value in row
            ):
                raise ValueError("Every path step must belong to D4")
            endpoint = _multiply(endpoint, operator)
        endpoints[endpoint] += weight
    support = tuple((matrix, weight) for matrix, weight in endpoints.items() if weight)
    barycenter = _mixture((weight, matrix) for matrix, weight in support)
    return PathDistributionAudit(support, barycenter, mixed_gram(barycenter))


@dataclass(frozen=True)
class SignedTranslation:
    """The affine map x -> sign*x + offset with integer offset."""

    sign: int
    offset: int

    def __post_init__(self) -> None:
        if type(self.sign) is not int or self.sign not in (-1, 1) or type(self.offset) is not int:
            raise ValueError("Expected a sign of -1 or 1 and an integer offset")

    def compose(self, inner: "SignedTranslation") -> "SignedTranslation":
        """Apply the inner map and then this map."""
        return SignedTranslation(self.sign * inner.sign, self.offset + self.sign * inner.offset)

    def apply(self, value: Rational) -> Fraction:
        return self.sign * _q(value) + self.offset

    def insertion_shift(self, translation: Rational) -> Fraction:
        """Return the change from inserting a translation after the suffix."""
        return self.sign * _q(translation)

    def compensated_insertion(self, target_shift: Rational) -> Fraction:
        """Return the inserted amount that produces the requested output shift."""
        return self.insertion_shift(target_shift)


@dataclass(frozen=True)
class SoftRolloutAudit:
    total_mass: Fraction
    denominator: Fraction
    numerator_gain: Fraction
    raw_shift: Fraction
    abstention_reason: str | None

    def compensated_insertion(self, target_shift: Rational) -> Fraction | None:
        """Invert the fixed-gate response when its support and gain permit it."""
        target = _q(target_shift)
        if self.abstention_reason is not None:
            return None
        return target * self.denominator / self.numerator_gain


def audit_soft_rollout_shift(
    translation: Rational,
    *,
    a: Rational,
    c: Rational,
    w: Rational,
    m: Rational,
    min_abs_am: Rational = Fraction(1, 10**12),
) -> SoftRolloutAudit:
    """Predict the exact raw shift with routing and halt gates held fixed.

    The prefix diagonal is (a, c). Earlier output contributes mass w, and
    the suffix including the remainder contributes mass m before the prefix.
    Inversion abstains below the mass floor or at absolute gain at or below
    min_abs_am. The raw prediction is available in either case.
    """
    t, a, c, w, m, minimum = map(_q, (translation, a, c, w, m, min_abs_am))
    if abs(a) > c or min(w, m, minimum) < 0:
        raise ValueError("Expected |a| <= c and nonnegative masses and tolerance")
    mass = w + c * m
    denominator = max(mass, MASS_FLOOR)
    gain = a * m
    reason = None
    if mass < MASS_FLOOR:
        reason = "low_mass"
    elif abs(gain) <= minimum:
        reason = "ill_conditioned"
    return SoftRolloutAudit(mass, denominator, gain, t * gain / denominator, reason)


def reachability_interval(length: int) -> tuple[int, int]:
    """Return inclusive integer endpoints at exactly length steps."""
    if type(length) is not int or length < 0:
        raise ValueError("Expected a nonnegative integer length")
    radius = 5 + 3 * length
    return -radius, radius


def reachability_witness(target: int, length: int) -> tuple[int, tuple[int, ...]]:
    """Return a seed in [-5, 5] and exactly length translations in [-3, 3]."""
    lower, upper = reachability_interval(length)
    if type(target) is not int or not lower <= target <= upper:
        raise ValueError("Target is outside the integer reachability interval")
    seed = max(-5, min(5, target))
    steps = []
    remaining = target - seed
    for _ in range(length):
        step = max(-3, min(3, remaining))
        steps.append(step)
        remaining -= step
    return seed, tuple(steps)


def _self_test() -> None:
    if not verify_d4_closure() or d4_barycenter([Fraction(1, 8)] * 8) != ZERO:
        raise ValueError("D4 closure or equal-weight barycenter failed")
    negative_identity = [int(matrix == ((-1, 0), (0, -1))) for matrix in D4]
    step = audit_mixed_update(
        Fraction(1, 3), Fraction(1, 4), [(Fraction(3, 4), Fraction(5, 6), negative_identity)]
    )
    if not step.annihilates or not step.degenerate or step.norm_bound != Fraction(5, 6):
        raise ValueError("Interior collapse witness failed")
    prefix = SignedTranslation(-1, 2)
    if prefix.insertion_shift(3) != -3 or prefix.compensated_insertion(3) != -3:
        raise ValueError("Prefix sign check failed")
    soft = audit_soft_rollout_shift(3, a=1, c=1, w=Fraction(1, 4), m=Fraction(1, 4))
    seed, translations = reachability_witness(-17, 4)
    if soft.raw_shift != Fraction(3, 2) or seed + sum(translations) != -17:
        raise ValueError("Soft rollout or reachability check failed")


if __name__ == "__main__":
    _self_test()
    print("rollout sign and D4 guards: PASS")
