"""Exact rational matrix primitives over fractions.Fraction.

All matrix operands are nonempty rectangular sequences (lists or tuples)
of rows, each row a sequence of strict integers (bool excluded) or
Fractions, with at most 32 rows and 32 columns. Shape and domain
violations raise ValueError; nonrational entries raise TypeError.
Matrices are carried internally and returned as tuples of tuples of
Fractions. No floating point and no array packages are used anywhere.
"""

from fractions import Fraction
from math import isqrt

Q = Fraction

MAX_AXIS = 32


def _as_rational(value, name):
    """Return value as a Fraction, accepting strict int or Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError(f"{name}: bool is not a rational entry")
    if isinstance(value, int):
        return Fraction(value)
    raise TypeError(f"{name}: expected int or Fraction, got {type(value).__name__}")


def as_rational(value, name="value"):
    """Public strict conversion of one scalar to Fraction."""
    return _as_rational(value, name)


def vector_entries(vector, name="vector"):
    """Validate a nonempty sequence of rational scalars.

    Returns a tuple of Fractions. Vectors are not axis-capped here;
    matrix operands bound their own shapes separately.
    """
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name}: expected a list or tuple")
    if len(vector) == 0:
        raise ValueError(f"{name}: must be nonempty")
    if any(isinstance(row, (list, tuple)) for row in vector):
        raise TypeError(f"{name}: expected flat scalars, not rows")
    return tuple(_as_rational(value, name) for value in vector)


def matrix_entries(matrix, name="matrix", max_axis=MAX_AXIS):
    """Validate a nonempty rectangular matrix of rational scalars.

    Returns a tuple of tuples of Fractions. Raises ValueError when the
    matrix is empty, ragged, or exceeds the axis cap; TypeError when an
    entry is not a strict int or Fraction.
    """
    if not isinstance(matrix, (list, tuple)):
        raise TypeError(f"{name}: expected a list or tuple of rows")
    if len(matrix) == 0:
        raise ValueError(f"{name}: must have at least one row")
    if len(matrix) > max_axis:
        raise ValueError(f"{name}: at most {max_axis} rows")
    rows = []
    width = None
    for row in matrix:
        if not isinstance(row, (list, tuple)):
            raise TypeError(f"{name}: rows must be lists or tuples")
        if len(row) == 0:
            raise ValueError(f"{name}: rows must be nonempty")
        if width is None:
            width = len(row)
            if width > max_axis:
                raise ValueError(f"{name}: at most {max_axis} columns")
        elif len(row) != width:
            raise ValueError(f"{name}: rows must all have the same length")
        rows.append(tuple(_as_rational(value, name) for value in row))
    return tuple(rows)


def shape(matrix):
    """Return the (rows, columns) shape of a validated matrix."""
    return (len(matrix), len(matrix[0]))


def eye(n):
    """Return the n by n identity matrix. n must be a positive strict int."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("eye: size must be an integer")
    if n <= 0:
        raise ValueError("eye: size must be positive")
    return tuple(
        tuple(Fraction(1) if i == j else Fraction(0) for j in range(n))
        for i in range(n)
    )


def transpose(matrix):
    """Return the transpose of a validated matrix."""
    matrix = matrix_entries(matrix)
    return tuple(tuple(row[j] for row in matrix) for j in range(len(matrix[0])))


def _same_shape(left, right, name):
    if shape(left) != shape(right):
        raise ValueError(f"{name}: shape mismatch {shape(left)} vs {shape(right)}")


def add(left, right):
    """Entrywise sum of two same-shape matrices."""
    left = matrix_entries(left, "add left")
    right = matrix_entries(right, "add right")
    _same_shape(left, right, "add")
    return tuple(
        tuple(a + b for a, b in zip(rows[0], rows[1]))
        for rows in zip(left, right)
    )


def sub(left, right):
    """Entrywise difference of two same-shape matrices."""
    left = matrix_entries(left, "sub left")
    right = matrix_entries(right, "sub right")
    _same_shape(left, right, "sub")
    return tuple(
        tuple(a - b for a, b in zip(rows[0], rows[1]))
        for rows in zip(left, right)
    )


def matmul(left, right):
    """Exact matrix product; inner dimensions must agree."""
    left = matrix_entries(left, "matmul left")
    right = matrix_entries(right, "matmul right")
    if len(left[0]) != len(right):
        raise ValueError(
            f"matmul: inner dimension mismatch {shape(left)} vs {shape(right)}"
        )
    cols = transpose(right)
    return tuple(
        tuple(dot(row, col) for col in cols)
        for row in left
    )


def matvec(matrix, vector):
    """Exact matrix-vector product; the inner dimensions must agree."""
    matrix = matrix_entries(matrix, "matvec matrix")
    vector = vector_entries(vector, "matvec vector")
    if len(matrix[0]) != len(vector):
        raise ValueError(
            f"matvec: inner dimension mismatch {shape(matrix)} vs {len(vector)}"
        )
    return tuple(dot(row, vector) for row in matrix)


def dot(left, right):
    """Exact dot product of two equal-length vectors."""
    left = vector_entries(left, "dot left")
    right = vector_entries(right, "dot right")
    if len(left) != len(right):
        raise ValueError(f"dot: length mismatch {len(left)} vs {len(right)}")
    total = Fraction(0)
    for a, b in zip(left, right):
        total += a * b
    return total


def is_zero(matrix):
    """Return True when every entry of the matrix is exactly zero."""
    matrix = matrix_entries(matrix)
    return all(value == 0 for row in matrix for value in row)


def is_square(matrix):
    """Return True for a square validated matrix."""
    rows, cols = shape(matrix_entries(matrix))
    return rows == cols


def require_square(matrix, name="matrix"):
    """Validate and return a square matrix, or raise ValueError."""
    matrix = matrix_entries(matrix, name)
    rows, cols = shape(matrix)
    if rows != cols:
        raise ValueError(f"{name}: must be square, got {rows}x{cols}")
    return matrix


def is_symmetric(matrix):
    """Return True for a square symmetric validated matrix."""
    matrix = matrix_entries(matrix)
    rows, cols = shape(matrix)
    if rows != cols:
        return False
    return all(
        matrix[i][j] == matrix[j][i]
        for i in range(rows)
        for j in range(i + 1, rows)
    )


def require_symmetric(matrix, name="matrix"):
    """Validate and return a square symmetric matrix, or raise ValueError."""
    matrix = require_square(matrix, name)
    if not is_symmetric(matrix):
        raise ValueError(f"{name}: must be symmetric")
    return matrix


def is_projector(matrix):
    """Return True for a symmetric idempotent square matrix."""
    matrix = matrix_entries(matrix)
    if not is_square(matrix) or not is_symmetric(matrix):
        return False
    return matmul(matrix, matrix) == matrix


def require_projector(matrix, name="matrix"):
    """Validate and return an orthogonal projector, or raise ValueError."""
    matrix = require_symmetric(matrix, name)
    if matmul(matrix, matrix) != matrix:
        raise ValueError(f"{name}: must be idempotent")
    return matrix


def is_orthogonal(matrix):
    """Return True for a square matrix with transpose equal to inverse."""
    matrix = matrix_entries(matrix)
    if not is_square(matrix):
        return False
    return matmul(transpose(matrix), matrix) == eye(len(matrix))


def require_orthogonal(matrix, name="matrix"):
    """Validate and return an orthogonal matrix, or raise ValueError."""
    matrix = require_square(matrix, name)
    if matmul(transpose(matrix), matrix) != eye(len(matrix)):
        raise ValueError(f"{name}: must be orthogonal")
    return matrix


def _eliminate_symmetric(matrix):
    """Unpivoted symmetric elimination.

    Returns (pivots, zero_pivot_rows_free) where the second entry is
    False when some zero pivot had a nonzero off-diagonal entry in its
    remaining row. The trailing Schur complement of a symmetric matrix
    stays symmetric, so exact unpivoted elimination is well defined
    whenever the pivots are nonzero; zero pivots are simply skipped
    because a semidefinite zero diagonal forces the whole remaining
    row to vanish.
    """
    n = len(matrix)
    work = [list(row) for row in matrix]
    pivots = []
    clean = True
    for i in range(n):
        pivot = work[i][i]
        pivots.append(pivot)
        if pivot == 0:
            if any(work[i][k] != 0 for k in range(i + 1, n)):
                clean = False
            continue
        for j in range(i + 1, n):
            factor = work[j][i] / pivot
            if factor == 0:
                continue
            for k in range(i + 1, n):
                work[j][k] -= factor * work[i][k]
    return pivots, clean


def is_pd(matrix):
    """Return True for a symmetric positive definite matrix.

    Raises ValueError when the input is not square and symmetric.
    Positive definiteness is decided by exact unpivoted elimination:
    every pivot must be strictly positive.
    """
    matrix = require_symmetric(matrix, "is_pd")
    pivots, clean = _eliminate_symmetric(matrix)
    return clean and all(pivot > 0 for pivot in pivots)


def is_psd(matrix):
    """Return True for a symmetric positive semidefinite matrix.

    Raises ValueError when the input is not square and symmetric.
    A zero pivot is allowed only when the rest of its remaining row
    vanishes; a negative pivot rejects at once.
    """
    matrix = require_symmetric(matrix, "is_psd")
    pivots, clean = _eliminate_symmetric(matrix)
    if not clean:
        return False
    return all(pivot >= 0 for pivot in pivots)


def solve_spd(matrix, rhs):
    """Solve matrix x = rhs exactly for a positive definite matrix.

    The matrix must be square and symmetric; elimination rejects any
    nonpositive pivot with ValueError, so symmetric indefinite inputs
    are refused rather than silently solved. The right-hand side may
    be a vector of matching length or a matrix with matching row count;
    the result has the same shape kind as the right-hand side.
    """
    matrix = require_symmetric(matrix, "solve_spd matrix")
    n = len(matrix)
    vector_rhs = not (
        isinstance(rhs, (list, tuple))
        and len(rhs) > 0
        and isinstance(rhs[0], (list, tuple))
    )
    if vector_rhs:
        column = vector_entries(rhs, "solve_spd rhs")
        if len(column) != n:
            raise ValueError(
                f"solve_spd: rhs length {len(column)} does not match {n}"
            )
        work_rhs = [[value] for value in column]
    else:
        block = matrix_entries(rhs, "solve_spd rhs")
        if len(block) != n:
            raise ValueError(
                f"solve_spd: rhs row count {len(block)} does not match {n}"
            )
        work_rhs = [list(row) for row in block]
    work = [list(row) for row in matrix]
    for i in range(n):
        pivot = work[i][i]
        if pivot <= 0:
            raise ValueError("solve_spd: matrix is not positive definite")
        for j in range(i + 1, n):
            factor = work[j][i] / pivot
            if factor == 0:
                continue
            for k in range(i + 1, n):
                work[j][k] -= factor * work[i][k]
            for c in range(len(work_rhs[j])):
                work_rhs[j][c] -= factor * work_rhs[i][c]
    out = [[Fraction(0)] * len(work_rhs[0]) for _ in range(n)]
    for i in range(n - 1, -1, -1):
        pivot = work[i][i]
        for c in range(len(work_rhs[0])):
            residual = work_rhs[i][c]
            for k in range(i + 1, n):
                residual -= work[i][k] * out[k][c]
            out[i][c] = residual / pivot
    if vector_rhs:
        return tuple(row[0] for row in out)
    return tuple(tuple(row) for row in out)


def det(matrix):
    """Exact determinant of a square matrix by elimination with pivoting."""
    matrix = require_square(matrix, "det")
    n = len(matrix)
    work = [list(row) for row in matrix]
    result = Fraction(1)
    for i in range(n):
        pivot_row = None
        for j in range(i, n):
            if work[j][i] != 0:
                pivot_row = j
                break
        if pivot_row is None:
            return Fraction(0)
        if pivot_row != i:
            work[i], work[pivot_row] = work[pivot_row], work[i]
            result = -result
        pivot = work[i][i]
        result *= pivot
        for j in range(i + 1, n):
            factor = work[j][i] / pivot
            if factor == 0:
                continue
            for k in range(i + 1, n):
                work[j][k] -= factor * work[i][k]
    return result
