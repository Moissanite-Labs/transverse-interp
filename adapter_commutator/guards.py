# SPDX-License-Identifier: MIT
"""Exact diagnostics for small dense edits. Run this file to check the witnesses.

Inputs are rectangular sequences. A vector edit denotes one row. All matrix
outputs are tuples of rows, including for a single row. Finite floats are
interpreted as their exact binary values. Use Fraction for intended ratios.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction as Q
from math import ceil, comb, isfinite, isqrt, ldexp, sqrt

Scalar = int | float | Q
Rows = typing.Sequence[typing.Sequence[Scalar]]
Edit = Rows | typing.Sequence[Scalar]
Vector = tuple[Q, ...]
Matrix = tuple[Vector, ...]


def _number(value: Scalar) -> Q:
    if isinstance(value, bool) or not isinstance(value, (int, float, Q)):
        raise TypeError("expected an integer, fraction or finite float")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("nonfinite input")
    return Q(value)


def _matrix(rows: Rows) -> Matrix:
    result = tuple(tuple(_number(x) for x in row) for row in rows)
    if not result or not result[0] or any(len(r) != len(result[0]) for r in result):
        raise ValueError("expected a nonempty rectangular matrix")
    return result


def _edit(edit: Edit) -> Matrix:
    if edit and isinstance(edit[0], (int, float, Q)):
        return _matrix([typing.cast(typing.Sequence[Scalar], edit)])
    return _matrix(typing.cast(Rows, edit))


def _shape(a: Matrix) -> tuple[int, int]:
    return len(a), len(a[0])


def _edits(edits: typing.Sequence[Edit]) -> tuple[Matrix, ...]:
    blocks = tuple(_edit(edit) for edit in edits)
    if not blocks or any(_shape(x) != _shape(blocks[0]) for x in blocks):
        raise ValueError("supply one or more edits of the same shape")
    return blocks


def _eye(n: int) -> Matrix:
    return tuple(tuple(Q(i == j) for j in range(n)) for i in range(n))


def _transpose(a: Matrix) -> Matrix:
    return tuple(zip(*a, strict=True))


def _mul(a: Matrix, b: Matrix) -> Matrix:
    columns = _transpose(b)
    return tuple(
        tuple(sum((x * y for x, y in zip(row, col, strict=True)), Q(0)) for col in columns)
        for row in a
    )


def _add(a: Matrix, b: Matrix, sign: int = 1) -> Matrix:
    return tuple(
        tuple(x + sign * y for x, y in zip(r, s, strict=True)) for r, s in zip(a, b, strict=True)
    )


def _sum(blocks: typing.Sequence[Matrix]) -> Matrix:
    total = blocks[0]
    for block in blocks[1:]:
        total = _add(total, block)
    return total


def _pair(a: Matrix, b: Matrix) -> Q:
    products = (x * y for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True))
    return sum(products, Q(0))


def _energy(left: Matrix, right: Matrix, edit: Matrix) -> Q:
    return _pair(_mul(_mul(left, edit), right), edit)


def _solve_psd(a: Matrix, rhs: Matrix, *, nonsingular: bool = False) -> Matrix:
    """Solve a symmetric PSD system by elimination, setting free variables to zero."""
    if a != _transpose(a) or len(rhs) != len(a):
        raise ValueError("expected a symmetric matrix of matching size")
    n = len(a)
    work = [list(row + b) for row, b in zip(a, rhs)]
    for i, row in enumerate(work):
        pivot = row[i]
        if pivot < 0 or (not pivot and any(row[i + 1 : n])):
            raise ValueError("metric must be positive semidefinite")
        if not pivot:
            if nonsingular or any(row[n:]):
                raise ValueError("singular basis or inconsistent system")
            continue
        work[i] = [x / pivot for x in row]
        for j, other in enumerate(work):
            if i != j and other[i]:
                work[j] = [x - other[i] * y for x, y in zip(other, work[i])]
    return tuple(tuple(row[n:]) for row in work)


def _metric(rows: Rows, n: int) -> Matrix:
    a = _matrix(rows)
    if _shape(a) != (n, n):
        raise ValueError("metric dimension does not match the edit")
    _solve_psd(a, ((Q(0),),) * n)
    return a


@dataclass(frozen=True)
class Surd:
    """The exact value offset + coefficient * sqrt(radicand)."""

    offset: Q
    coefficient: Q
    radicand: Q

    def __float__(self) -> float:
        # Scale by a power of four before converting. A representable cosine
        # can have a square far below the smallest positive float.
        q = self.radicand
        exponent = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
        scaled = q * Q(4) ** (-exponent)
        root = ldexp(sqrt(float(scaled)), exponent)
        term = float(self.coefficient) * root
        if self.offset * self.coefficient < 0:
            # Avoid cancellation in the lower endpoint when d is close to 1.
            difference = self.offset**2 - self.coefficient**2 * q
            return float(difference) / (float(self.offset) - term)
        return float(self.offset) + term


Exact = Q | Surd


def _root(square: Q, coefficient: Q = Q(1), offset: Q = Q(0)) -> Exact:
    root = Q(isqrt(square.numerator), isqrt(square.denominator))
    if root * root == square:
        return offset + coefficient * root
    return Surd(offset, coefficient, square)


@dataclass(frozen=True)
class AdapterGramResult:
    gram: Matrix
    cosines: tuple[tuple[Exact, ...], ...]
    epsilon: Exact
    d: Exact
    bracket: tuple[Exact, Exact]
    condition_bound: Exact | None
    within_sqrt2: bool


def adapter_gram_condition(L: Rows, G: Rows, edits: typing.Sequence[Edit]) -> AdapterGramResult:
    """Raw metric Gram and bounds for its unit-diagonal normalization.

    Discard metric-null edits before calling. If d >= 1 the bracket supplies
    no finite condition bound. For two edits the bound is exact. The
    within_sqrt2 flag tests the bound, using d = (k - 1) max |cos(i,j)|
    over distinct pairs. Irrational outputs retain their radicals as Surd.
    """
    blocks = _edits(edits)
    m, n = _shape(blocks[0])
    left, right = _metric(L, m), _metric(G, n)
    weighted = (_mul(_mul(left, x), right) for x in blocks)
    gram = tuple(tuple(_pair(w, x) for x in blocks) for w in weighted)
    sizes = tuple(row[i] for i, row in enumerate(gram))
    if not all(sizes):
        raise ValueError("a metric-null edit has no cosine")

    eps2 = Q(0)
    cosines = []
    for i, row in enumerate(gram):
        values = []
        for j, cross in enumerate(row):
            square = cross**2 / (sizes[i] * sizes[j])
            values.append(_root(square, Q(-1 if cross < 0 else 1)))
            if i != j:
                eps2 = max(eps2, square)
        cosines.append(tuple(values))

    d2 = (len(blocks) - 1) ** 2 * eps2
    bound = None
    if d2 < 1:
        # Rationalize (1+d)/(1-d) to keep just one radical.
        bound = _root(d2, 2 / (1 - d2), (1 + d2) / (1 - d2))
    # For d < 1, d <= 3 - 2 sqrt(2) iff 6d <= 1 + d^2.
    return AdapterGramResult(
        gram=gram,
        cosines=tuple(cosines),
        epsilon=_root(eps2),
        d=_root(d2),
        bracket=(_root(d2, Q(-1), Q(1)), _root(d2, Q(1), Q(1))),
        condition_bound=bound,
        within_sqrt2=d2 < 1 and 36 * d2 <= (1 + d2) ** 2,
    )


@dataclass(frozen=True)
class SchurProjectionResult:
    projected_edit: Matrix
    schur_loss: Q
    frozen_gap: Q
    euclidean_edit: Matrix
    euclidean_loss: Q
    two_sided_edit: Matrix | None
    two_sided_loss: Q | None


def schur_right_project_edit(
    G: Rows,
    anchor_basis_U: Rows,
    target_edit: Edit,
    *,
    L: Rows | None = None,
    output_basis_V: Rows | None = None,
) -> SchurProjectionResult:
    """Minimize tr(L (X-D) G (X-D)^T) subject to XU=0. L defaults to I.

    U stores independent input anchors as columns. The optional two-sided
    fit also satisfies V^T L X=0. Singular metrics can have multiple optima.
    """
    target = _edit(target_edit)
    m, n = _shape(target)
    right = _metric(G, n)
    left = _eye(m) if L is None else _metric(L, m)
    u = _matrix(anchor_basis_U)
    if len(u) != n:
        raise ValueError("anchor columns must have the input dimension")
    ut = _transpose(u)
    protected = _mul(u, _solve_psd(_mul(ut, u), ut, nonsingular=True))
    free = _add(_eye(n), protected, -1)
    frozen = _mul(target, protected)
    euclidean = _add(target, frozen, -1)

    # In free coordinates this is A z = B y. Projecting back lets us use
    # the ambient coordinates even when no rational orthonormal basis exists.
    pg = _mul(free, right)
    z = _solve_psd(_mul(pg, free), _mul(pg, _transpose(frozen)))
    compensation = _mul(_transpose(z), free)
    projected = _add(euclidean, compensation)

    def loss(edit: Matrix) -> Q:
        return _energy(left, right, _add(target, edit, -1))

    both = None
    if output_basis_V is not None:
        v = _matrix(output_basis_V)
        if len(v) != m:
            raise ValueError("output anchors must have the output dimension")
        vl = _mul(_transpose(v), left)
        removed = _mul(v, _solve_psd(_mul(vl, v), _mul(vl, projected)))
        both = _add(projected, removed, -1)
    return SchurProjectionResult(
        projected_edit=projected,
        schur_loss=loss(projected),
        frozen_gap=_energy(left, right, compensation),
        euclidean_edit=euclidean,
        euclidean_loss=loss(euclidean),
        two_sided_edit=both,
        two_sided_loss=None if both is None else loss(both),
    )


@dataclass(frozen=True)
class TiesAuditResult:
    mean: Matrix
    trimmed: tuple[Matrix, ...]
    merged: Matrix
    flips: tuple[tuple[int, int], ...]


def ties_sign_flip_audit(
    edits: typing.Sequence[Edit],
    top_fraction: Scalar,
    *,
    vote: typing.Literal["mass", "count"] = "mass",
) -> TiesAuditResult:
    """Keep ceil(fraction * width) entries per row, breaking ties by column.

    Elect by signed sum (mass) or headcount, then average agreeing nonzeros.
    A tied ballot gives zero. Flips are zero-based (row, column) coordinates
    with strictly opposite signs in the raw mean and merged edit.
    """
    blocks = _edits(edits)
    fraction = _number(top_fraction)
    if not 0 <= fraction <= 1 or vote not in ("mass", "count"):
        raise ValueError("expected a fraction in [0, 1] and a mass or count vote")
    m, n = _shape(blocks[0])
    keep = ceil(fraction * n)

    def trim(row: Vector) -> Vector:
        chosen = set(sorted(range(n), key=lambda j: -abs(row[j]))[:keep])
        return tuple(x if j in chosen else Q(0) for j, x in enumerate(row))

    trimmed = tuple(tuple(trim(row) for row in block) for block in blocks)

    def elect(i: int, j: int) -> Q:
        values = [block[i][j] for block in trimmed]
        ballot = sum(values) if vote == "mass" else sum((x > 0) - (x < 0) for x in values)
        agreeing = [x for x in values if x * ballot > 0]
        return sum(agreeing, Q(0)) / len(agreeing) if agreeing else Q(0)

    mean = tuple(tuple(x / len(blocks) for x in row) for row in _sum(blocks))
    merged = tuple(tuple(elect(i, j) for j in range(n)) for i in range(m))
    flips = tuple((i, j) for i in range(m) for j in range(n) if mean[i][j] * merged[i][j] < 0)
    return TiesAuditResult(mean, trimmed, merged, flips)


@dataclass(frozen=True)
class DareVarianceResult:
    base_risk: Q
    diagonal_energy: Q
    excess_variance: Q
    total_risk: Q


def dare_excess_variance(
    L: Rows,
    G: Rows,
    edit: Edit | typing.Sequence[Rows],
    drop_p: Scalar,
) -> DareVarianceResult:
    """Risk against zero under independent entry drops rescaled by 1/(1-p).

    Supply one edit or a stack of matrices with coefficients already applied.
    Independent summands contribute separately to the diagonal energy.
    """
    p = _number(drop_p)
    if not 0 <= p < 1:
        raise ValueError("drop probability must be in [0, 1)")
    first = edit[0] if edit else None
    if isinstance(first, typing.Sequence) and first and isinstance(first[0], typing.Sequence):
        blocks = _edits(typing.cast(typing.Sequence[Rows], edit))
    else:
        blocks = (_edit(typing.cast(Edit, edit)),)
    m, n = _shape(blocks[0])
    left, right = _metric(L, m), _metric(G, n)
    base = _energy(left, right, _sum(blocks))
    contributions = (
        left[i][i] * right[j][j] * x**2
        for block in blocks
        for i, row in enumerate(block)
        for j, x in enumerate(row)
    )
    diagonal = sum(contributions, Q(0))
    excess = p / (1 - p) * diagonal
    return DareVarianceResult(base, diagonal, excess, base + excess)


def _levels(fmt: str) -> Vector:
    name = fmt.upper()
    if name in ("FP4", "FP4 E2M1"):
        return tuple(Q(x, 12) for x in (0, 1, 2, 3, 4, 6, 8, 12))
    if name in ("INT2", "INT3", "INT4"):
        peak = 2 ** (int(name[-1]) - 1) - 1
        return tuple(Q(x, peak) for x in range(peak + 1))
    raise ValueError("expected INT2, INT3, INT4 or FP4 E2M1")


def _peak(block: Matrix) -> Q:
    return max(abs(x) for row in block for x in row)


def _quantize(block: Matrix, peak: Q, levels: Vector) -> Matrix:
    if not peak:
        return block
    codes = tuple(peak * x for x in levels)

    def nearest(x: Q) -> Q:
        # Ascending magnitudes make a midpoint tie round towards zero.
        magnitude = abs(x)
        code = min(codes, key=lambda q: abs(q - magnitude))
        return -code if x < 0 else code

    return tuple(tuple(nearest(x) for x in row) for row in block)


@dataclass(frozen=True)
class CommutatorAuditResult:
    half_gap: Q
    peak_sum: Q
    survival_ratio: Q
    separate: Matrix
    fused: Matrix
    commutator: Matrix
    separate_error: Q
    fused_error: Q
    commutator_norm: Q
    separate_bound: Q
    fused_bound: Q
    commutator_bound: Q
    equal_peak_ceiling: Q | None
    recommendation: typing.Literal["separate", "fused", "tie"]


def quantization_commutator_audit(edits: typing.Sequence[Edit], fmt: str) -> CommutatorAuditResult:
    """Compare sum(Q(edit)) and Q(sum(edit)) using one exact scale per block.

    Recommend the smaller realized max-entry error against the unrounded
    sum. The signed commutator is fused minus separate. Define r=0 for an
    all-zero input. The sharper ceiling needs equal peaks and r=1.
    """
    blocks = _edits(edits)
    levels = _levels(fmt)
    # The last gap is widest on both the uniform and E2M1 grids.
    h = (levels[-1] - levels[-2]) / 2
    peaks = tuple(map(_peak, blocks))
    peak_sum = sum(peaks, Q(0))
    total = _sum(blocks)
    peak = _peak(total)
    ratio = peak / peak_sum if peak_sum else Q(0)
    separate = _quantize(blocks[0], peaks[0], levels)
    for block, scale in zip(blocks[1:], peaks[1:]):
        separate = _add(separate, _quantize(block, scale, levels))
    fused = _quantize(total, peak, levels)
    commutator = _add(fused, separate, -1)
    se = _peak(_add(separate, total, -1))
    fe = _peak(_add(fused, total, -1))
    aligned = ratio == 1 and len(set(peaks)) == 1
    return CommutatorAuditResult(
        half_gap=h,
        peak_sum=peak_sum,
        survival_ratio=ratio,
        separate=separate,
        fused=fused,
        commutator=commutator,
        separate_error=se,
        fused_error=fe,
        commutator_norm=_peak(commutator),
        separate_bound=h * peak_sum,
        fused_bound=h * peak,
        commutator_bound=h * (peak_sum + peak),
        equal_peak_ceiling=2 * h * peaks[0] * (len(blocks) - 1) if aligned else None,
        recommendation="separate" if se < fe else "fused" if fe < se else "tie",
    )


def low_rank_carry_bit_width(
    b: int,
    f: int,
    ranks: typing.Sequence[int],
    shifts: typing.Sequence[int],
    *,
    symmetric: bool = False,
) -> int:
    """Minimum signed accumulator width for aligned low-rank products.

    Widths include signs. Symmetric codes omit the most negative operand.
    A zero peak needs only the sign bit.
    """
    if any(type(x) is not int or x < 1 for x in (b, f)):
        raise ValueError("operand widths must be positive integers")
    if type(symmetric) is not bool:
        raise TypeError("symmetric must be a boolean")
    if not ranks or len(ranks) != len(shifts):
        raise ValueError("supply one shift per rank")
    if any(type(x) is not int or x < 0 for x in (*ranks, *shifts)):
        raise ValueError("ranks and shifts must be nonnegative integers")
    mass = sum(rank << shift for rank, shift in zip(ranks, shifts))
    if not mass:
        return 1
    if symmetric:
        peak = mass * ((1 << (b - 1)) - 1) * ((1 << (f - 1)) - 1)
        return 1 + peak.bit_length()
    return b + f + mass.bit_length() - 1


@dataclass(frozen=True)
class FrechetResult:
    derivative: Matrix
    full_change: Matrix
    discrepancy: Matrix


def looped_frechet_derivative(W: Rows, E: Rows, steps_T: int) -> FrechetResult:
    """Differentiate W^T with the same E inserted at each of T positions.

    Propagate the product rule through binary powering. The discrepancy
    contains every term with at least two insertions, without truncation.
    """
    if type(steps_T) is not int or steps_T < 0:
        raise ValueError("steps_T must be a nonnegative integer")
    w, e = _matrix(W), _matrix(E)
    n = len(w)
    if _shape(w) != (n, n) or _shape(e) != (n, n):
        raise ValueError("expected equally sized square matrices")
    perturbed = _add(w, e)
    base = edited = _eye(n)
    derivative = ((Q(0),) * n,) * n
    for bit in bin(steps_T)[2:]:
        derivative = _add(_mul(derivative, base), _mul(base, derivative))
        base, edited = _mul(base, base), _mul(edited, edited)
        if bit == "1":
            derivative = _add(_mul(derivative, w), _mul(base, e))
            base, edited = _mul(base, w), _mul(edited, perturbed)
    change = _add(edited, base, -1)
    return FrechetResult(derivative, change, _add(change, derivative, -1))


def _self_test() -> int:
    checks = 0

    def check(label: str, actual: object, expected: object) -> None:
        nonlocal checks
        if actual != expected:
            raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
        checks += 1

    left = ((3, 1), (1, 2))
    right = ((2, 1), (1, 2))
    edits = (((1, -1), (2, -2)), ((4, 2), (-2, -1)), ((0, 1), (0, 1)))
    gram = adapter_gram_condition(left, right, edits)
    check("Gram", gram.gram, ((30, 5, -10), (5, 140, 20), (-10, 20, 14)))
    check("cosine", gram.cosines[0][2], Surd(Q(0), Q(-1), Q(5, 21)))
    for c, passes in ((Q(1, 6), True), (Q(1, 5), False)):
        pair = adapter_gram_condition([[1]], ((1, c), (c, 1)), _eye(2))
        check("bracket", pair.bracket, (1 - c, 1 + c))
        check("condition", pair.condition_bound, (1 + c) / (1 - c))
        check("sqrt(2)", pair.within_sqrt2, passes)

    projection = schur_right_project_edit(
        ((2, 1, 1), (1, 3, 1), (1, 1, 2)),
        ((1,), (0,), (0,)),
        ((1, 2, -1), (-2, 1, 3)),
        L=left,
        output_basis_V=((0,), (1,)),
    )
    check("right fit", projection.projected_edit, ((0, Q(11, 5), Q(-3, 5)), (0, Q(3, 5), Q(11, 5))))
    check("Schur", projection.schur_loss, Q(49, 5))
    check("frozen gap", projection.frozen_gap, Q(21, 5))
    check("Euclidean", projection.euclidean_loss, 14)
    check("two-sided", projection.two_sided_loss, Q(109, 2))

    ties = ties_sign_flip_audit(((Q(1, 8), 1), (Q(-1, 16), 0)), Q(1, 2))
    check("mean", ties.mean, ((Q(1, 32), Q(1, 2)),))
    check("vote", ties.merged, ((Q(-1, 16), 1),))
    check("flip", ties.flips, ((0, 0),))
    guarded = schur_right_project_edit(((1024, 0), (0, 1)), ((0,), (1,)), ties.mean)

    def loss(row: Vector) -> Q:
        x, y = row
        return (32 * x - 2) ** 2 + y**2

    check("vote loss", loss(ties.merged[0]), 17)
    check("mean loss", loss(ties.mean[0]), Q(5, 4))
    check("projected loss", loss(guarded.projected_edit[0]), 1)
    dare = dare_excess_variance(left, right, edits[:2], Q(1, 3))
    check("DARE", dare, DareVarianceResult(Q(180), Q(184), Q(92), Q(272)))

    u = Q(1, 32)
    for fmt, h in (("INT2", Q(1, 2)), ("INT3", Q(1, 6)), ("INT4", Q(1, 14)), ("FP4 E2M1", Q(1, 6))):
        gap = quantization_commutator_audit(((1, 0), (0, u)), fmt)
        check(fmt, gap.half_gap, h)
        check(fmt, (gap.separate_error, gap.fused_error, gap.recommendation), (0, u, "separate"))
        check(fmt, gap.commutator, ((0, -u),))
        same = quantization_commutator_audit(((1, u), (u, 1)), fmt)
        check(fmt, (same.separate_error, same.fused_error, same.recommendation), (u, 0, "fused"))
        check(fmt, same.commutator, ((u, u),))
        cancel = quantization_commutator_audit(((1, u), (-1, u)) * 4, fmt)
        check(fmt, (cancel.separate_error, cancel.fused_error), (8 * u, 0))
        check(fmt, (cancel.separate_bound, cancel.fused_bound), (8 * h, 8 * h * u))
        peak = quantization_commutator_audit([(1, 1 - h)] * 3 + [(1, 1)], fmt)
        check(fmt, peak.equal_peak_ceiling, 6 * h)
        check(fmt, peak.commutator_norm, 6 * h)

    check("full carry", low_rank_carry_bit_width(3, 4, [2, 1], [0, 3]), 10)
    check("symmetric carry", low_rank_carry_bit_width(3, 4, [2, 1], [0, 3], symmetric=True), 9)

    w = ((1, 2), (0, 1))
    for t in range(1, 10):
        loop = looped_frechet_derivative(w, ((0, 0), (Q(1, 8), 0)), t)
        diag = Q(comb(t, 2), 4)
        check("derivative", loop.derivative, ((diag, Q(comb(t, 3), 2)), (Q(t, 8), diag)))
        a, b = Q(3, 2) ** t, Q(1, 2) ** t
        full_diag = (a + b) / 2 - 1
        full = ((full_diag, 2 * (a - b - t)), ((a - b) / 8, full_diag))
        check("discrepancy", loop.discrepancy, _add(full, loop.derivative, -1))
        lower = looped_frechet_derivative(w, ((0, 0), (1, 0)), t)
        upper = looped_frechet_derivative(w, ((0, 1), (0, 0)), t)
        cross = adapter_gram_condition(_eye(2), _eye(2), (lower.derivative, upper.derivative))
        check("loop cross term", cross.gram[0][1], 4 * t * comb(t, 3))
    return checks


if __name__ == "__main__":
    print(f"PASS {_self_test()} exact checks")
