"""Exact span-preserving edit checks.

An edit can preserve a span without preserving any particular vector in
it. The two tests are kept separate: invariance of the acted subspace
and pointwise action on it. Composition of these guarantees requires
the base maps to keep their intermediate values inside the span;
nonlinearities such as ReLU, SiLU or LayerNorm need not do so.
"""

from typing import NamedTuple

from ._matrix import (
    dot,
    eye,
    is_zero,
    matmul,
    matvec,
    matrix_entries,
    require_projector,
    require_square,
    shape,
    solve_spd,
    sub,
    vector_entries,
)


class Invariance(NamedTuple):
    """Outcome of check_invariance.

    invariant is True when the edit acts only inside the projected
    span, meaning (I - P) E P vanishes. pointwise is True when the edit
    additionally annihilates the span itself, meaning E P vanishes.
    """

    invariant: bool
    pointwise: bool


def right_project_edit(X, P):
    """Return X (I - P), the edit with its protected block removed.

    P must be an orthogonal projector (symmetric and idempotent) and X
    any rectangular matrix whose column count matches the size of P.
    Because X multiplies on the left of (I - P), the entire free-input
    block is kept, including output energy that a left mask would drop.
    For an orthogonal projector the squared Frobenius norm of the
    removed part equals the exact gain in output energy.
    """
    P = require_projector(P, "right_project_edit P")
    X = matrix_entries(X, "right_project_edit X")
    if shape(X)[1] != len(P):
        raise ValueError(
            f"right_project_edit: X has {shape(X)[1]} columns but P is {len(P)}"
        )
    return matmul(X, sub(eye(len(P)), P))


def check_invariance(E, P):
    """Test span invariance and pointwise action of square edit E.

    Both E and P must be square of the same size and P must be an
    orthogonal projector. Returns Invariance(invariant, pointwise) with
    invariant = is_zero((I - P) E P) and pointwise = is_zero(E P).
    """
    E = require_square(E, "check_invariance E")
    P = require_projector(P, "check_invariance P")
    if len(E) != len(P):
        raise ValueError(
            f"check_invariance: size mismatch {len(E)} vs {len(P)}"
        )
    ep = matmul(E, P)
    return Invariance(is_zero(matmul(sub(eye(len(P)), P), ep)), is_zero(ep))


def schur_forgone_gain(A, B, y):
    """Return dot(B y, solve(A, B y)), the exact foregone quadratic gain.

    A must be symmetric positive definite and B rectangular with row
    count equal to the size of A; y is the fixed free block with length
    matching the columns of B. The value is the gain sacrificed by
    freezing the protected coordinate while the free block sits at y,
    and it vanishes exactly when B y = 0.
    """
    A = require_square(A, "schur_forgone_gain A")
    B = matrix_entries(B, "schur_forgone_gain B")
    if len(B) != len(A):
        raise ValueError(
            f"schur_forgone_gain: B has {len(B)} rows but A is {len(A)}"
        )
    y = vector_entries(y, "schur_forgone_gain y")
    if len(B[0]) != len(y):
        raise ValueError(
            f"schur_forgone_gain: B has {len(B[0])} columns but y has {len(y)}"
        )
    v = matvec(B, y)
    return dot(v, solve_spd(A, v))
