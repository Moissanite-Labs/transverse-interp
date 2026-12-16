# SPDX-License-Identifier: MIT
"""Independent checks for the exact small-block diagnostics."""

import sys
import unittest
from fractions import Fraction as Q
from itertools import product
from math import comb, isqrt, sqrt
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapter_commutator import (
    Surd,
    adapter_gram_condition,
    dare_excess_variance,
    looped_frechet_derivative,
    low_rank_carry_bit_width,
    quantization_commutator_audit,
    schur_right_project_edit,
    ties_sign_flip_audit,
)

I = ((1, 0), (0, 1))
L = ((3, 1), (1, 2))
G = ((2, 1), (1, 2))
A = ((1, -1), (2, -2))
B = ((4, 2), (-2, -1))
C = ((0, 1), (0, 1))


def energy(left, x, right):
    return sum(
        left[i][j] * x[j][a] * right[a][b] * x[i][b]
        for i, j in product(range(len(left)), repeat=2)
        for a, b in product(range(len(right)), repeat=2)
    )


class GramTests(unittest.TestCase):
    def test_nondiagonal_metrics(self):
        result = adapter_gram_condition(L, G, [A, B, C])
        self.assertEqual(result.gram, ((30, 5, -10), (5, 140, 20), (-10, 20, 14)))
        coeff = (1, -2, Q(1, 2))
        self.assertEqual(energy(result.gram, [[x] for x in coeff], [[1]]), Q(1047, 2))
        self.assertEqual(result.cosines[0][2], Surd(Q(0), Q(-1), Q(5, 21)))
        self.assertAlmostEqual(float(result.cosines[0][2]), -sqrt(5 / 21))

    def test_normalizes_before_bounding(self):
        result = adapter_gram_condition([[1]], I, [(10, 0), (-3, 4)])
        self.assertEqual(result.cosines, ((1, Q(-3, 5)), (Q(-3, 5), 1)))
        self.assertEqual(result.epsilon, Q(3, 5))
        self.assertEqual(result.bracket, (Q(2, 5), Q(8, 5)))
        self.assertEqual(result.condition_bound, 4)
        self.assertFalse(result.within_sqrt2)

    def test_irregular_lengths_with_irrational_bound(self):
        result = adapter_gram_condition([[1]], I, [(1, 1), (5, 0)])
        self.assertEqual(result.d, Surd(Q(0), Q(1), Q(1, 2)))
        self.assertEqual(result.condition_bound, Surd(Q(3), Q(4), Q(1, 2)))
        if result.condition_bound is None:
            self.fail("missing finite condition bound")
        self.assertAlmostEqual(float(result.condition_bound), 3 + 2 * sqrt(2))

    def test_exact_threshold_beyond_float_precision(self):
        scale = 10**40
        upper = 3 - Q(isqrt(8 * scale**2), scale)
        lower = upper - Q(1, scale)
        self.assertEqual(float(lower), float(upper))
        for c, expected in [(lower, True), (upper, False)]:
            result = adapter_gram_condition([[1]], ((1, c), (c, 1)), I)
            self.assertEqual(result.within_sqrt2, expected)

    def test_threshold_uses_number_of_edits(self):
        c = Q(1, 8)
        metric = ((1, c, c), (c, 1, c), (c, c, 1))
        result = adapter_gram_condition([[1]], metric, [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
        self.assertEqual(result.d, Q(1, 4))
        self.assertEqual(result.condition_bound, Q(5, 3))
        self.assertFalse(result.within_sqrt2)

    def test_no_certificate_at_or_above_one(self):
        for edits in ([(1, 0), (-1, 0)], [(1, 0), (1, 1), (0, 1)]):
            result = adapter_gram_condition([[1]], I, edits)
            self.assertIsNone(result.condition_bound)
            self.assertFalse(result.within_sqrt2)

    def test_single_edit_and_singular_metric(self):
        result = adapter_gram_condition([[1]], [[0, 0], [0, 1]], [(1, 2)])
        self.assertEqual(result.gram, ((4,),))
        self.assertEqual(result.bracket, (1, 1))
        self.assertEqual(result.condition_bound, 1)
        self.assertTrue(result.within_sqrt2)

    def test_invalid_grams(self):
        for g in (((1, 1), (0, 1)), ((0, 1), (1, 0)), ((1, 2), (2, 1)), ((0, 0), (0, 1))):
            with self.subTest(g=g), self.assertRaises(ValueError):
                adapter_gram_condition([[1]], g, [(1, 0)])
        for edits in ([], [()], [(1,), (2, 3)], [((1, 2), (3,))]):
            with self.assertRaises(ValueError):
                adapter_gram_condition([[1]], I, edits)

    def test_float_boundary(self):
        result = adapter_gram_condition([[1]], [[1]], [[0.1]])
        self.assertEqual(result.gram[0][0], Q.from_float(0.1) ** 2)
        invalid_inputs: tuple[Any, ...] = (float("inf"), float("-inf"), float("nan"), True, "1")
        for invalid in invalid_inputs:
            with self.assertRaises((ValueError, TypeError)):
                adapter_gram_condition([[1]], [[1]], [[invalid]])

    def test_nearly_parallel_edits(self):
        result = adapter_gram_condition([[1]], I, [(1, 0), (1, Q(1, 10**20))])
        self.assertGreater(float(result.bracket[0]), 0)
        self.assertEqual(float(result.bracket[0]), 5e-41)

    def test_tiny_float_cosine(self):
        result = adapter_gram_condition([[1]], I, [(1, 0), (1e-200, 1)])
        self.assertEqual(float(result.cosines[0][1]), 1e-200)


class SchurTests(unittest.TestCase):
    def test_weighted_right_and_two_sided_fits(self):
        target = ((1, 2, -1), (-2, 1, 3))
        g = ((2, 1, 1), (1, 3, 1), (1, 1, 2))
        result = schur_right_project_edit(
            g, ((1,), (0,), (0,)), target, L=L, output_basis_V=((0,), (1,))
        )
        self.assertEqual(result.schur_loss, Q(49, 5))
        self.assertEqual(result.euclidean_loss, 14)
        self.assertEqual(result.frozen_gap, Q(21, 5))
        self.assertEqual(result.two_sided_loss, Q(109, 2))
        if result.two_sided_edit is None:
            self.fail("missing two-sided fit")
        for x in (result.projected_edit, result.euclidean_edit, result.two_sided_edit):
            self.assertEqual((x[0][0], x[1][0]), (0, 0))
        for a, b in zip(*result.two_sided_edit):
            self.assertEqual(a + 2 * b, 0)

    def test_nonorthogonal_columns_and_stationarity(self):
        u = ((1, 1), (1, 0), (0, 1))
        g = ((2, 0, 0), (0, 3, 0), (0, 0, 5))
        result = schur_right_project_edit(g, u, (7, 4, 1))
        # Every feasible edit is (t, -t, -t). Minimize the scalar quadratic.
        t = Q(2 * 7 - 3 * 4 - 5, 2 + 3 + 5)
        self.assertEqual(result.projected_edit, ((t, -t, -t),))
        self.assertEqual(result.schur_loss, 2 * (t - 7) ** 2 + 3 * (t + 4) ** 2 + 5 * (t + 1) ** 2)
        self.assertEqual(result.schur_loss + result.frozen_gap, result.euclidean_loss)
        self.assertIsNone(result.two_sided_loss)

    def test_full_guard(self):
        result = schur_right_project_edit(G, I, A, L=L)
        self.assertEqual(result.projected_edit, ((0, 0), (0, 0)))
        self.assertEqual(result.schur_loss, energy(L, A, G))
        self.assertEqual(result.frozen_gap, 0)

    def test_singular_free_block(self):
        g = ((1, 1, 1),) * 3
        result = schur_right_project_edit(g, ((1,), (0,), (0,)), (2, 0, 0))
        x, y, z = result.projected_edit[0]
        self.assertEqual((x, y + z), (0, 2))
        self.assertEqual((result.schur_loss, result.frozen_gap), (0, 4))

    def test_no_compensation_for_independent_directions(self):
        result = schur_right_project_edit(I, ((1,), (0,)), (1, 2))
        self.assertEqual(result.projected_edit, ((0, 2),))
        self.assertEqual((result.schur_loss, result.frozen_gap), (1, 0))

    def test_bad_basis(self):
        for u in (((1, 2), (2, 4)), ((0,), (0,)), ((1,),)):
            with self.assertRaises(ValueError):
                schur_right_project_edit(G, u, A)
        with self.assertRaises(ValueError):
            schur_right_project_edit(G, I, A, output_basis_V=[[1]])


class VotingTests(unittest.TestCase):
    def test_trim_reverses_sign(self):
        result = ties_sign_flip_audit([(Q(1, 8), 1), (-Q(1, 16), 0)], 0.5)
        self.assertEqual(result.flips, ((0, 0),))
        self.assertEqual(result.mean, ((Q(1, 32), Q(1, 2)),))
        self.assertEqual(result.merged, ((Q(-1, 16), 1),))
        fit = schur_right_project_edit(((1024, 0), (0, 1)), ((0,), (1,)), result.mean)
        losses = [
            1024 * (x - Q(1, 16)) ** 2 + y**2
            for ((x, y),) in (result.merged, result.mean, fit.projected_edit)
        ]
        self.assertEqual(losses, [17, Q(5, 4), 1])

    def test_mass_and_strict_majority_differ(self):
        edits = [(Q(x, 16), 0) for x in (5, -2, -2)]
        self.assertEqual(ties_sign_flip_audit(edits, 1).flips, ())
        count = ties_sign_flip_audit(edits, 1, vote="count")
        self.assertEqual(count.flips, ((0, 0),))
        self.assertEqual(count.merged, ((Q(-1, 8), 0),))
        self.assertEqual(ties_sign_flip_audit(edits[:2], 1, vote="count").merged, ((0, 0),))

    def test_stable_rowwise_trimming(self):
        result = ties_sign_flip_audit([((1, -1, 1), (0, -3, 2))], Q(1, 2))
        self.assertEqual(result.merged, ((1, -1, 0), (0, -3, 2)))

    def test_zero_votes(self):
        for fraction in (0, 1):
            result = ties_sign_flip_audit([(1, 2), (-1, -2)], fraction)
            self.assertEqual(result.merged, ((0, 0),))
            self.assertEqual(result.flips, ())

    def test_invalid_trim(self):
        for fraction in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                ties_sign_flip_audit([(1, 2)], fraction)


class DareTests(unittest.TestCase):
    def test_enumerate_all_independent_masks(self):
        p = Q(1, 3)
        result = dare_excess_variance(L, G, (A, B), p)
        risk = 0
        for mask in product((0, 1), repeat=8):
            kept = sum(mask)
            prob = (1 - p) ** kept * p ** (8 - kept)
            edit = [
                [
                    sum(block[i][j] * mask[4 * k + 2 * i + j] for k, block in enumerate((A, B)))
                    / (1 - p)
                    for j in range(2)
                ]
                for i in range(2)
            ]
            risk += prob * energy(L, edit, G)
        self.assertEqual(result.total_risk, risk)
        self.assertEqual(result.base_risk, 180)
        self.assertEqual(result.diagonal_energy, 184)
        self.assertEqual(result.excess_variance, 92)
        self.assertEqual(result.total_risk, 272)

    def test_diagonal_energy_before_cancellation(self):
        result = dare_excess_variance([[1]], [[1]], [[[1]], [[-1]]], Q(1, 3))
        self.assertEqual(result.base_risk, 0)
        self.assertEqual(result.total_risk, 1)

    def test_single_block(self):
        self.assertEqual(dare_excess_variance([[1]], [[1]], [1], Q(1, 3)).total_risk, Q(3, 2))
        self.assertEqual(dare_excess_variance(L, G, A, 0).total_risk, energy(L, A, G))

    def test_invalid_probability(self):
        for p in (-1, 1, Q(101, 100), float("inf")):
            with self.assertRaises(ValueError):
                dare_excess_variance(L, G, B, p)


FORMATS = {"INT2": Q(1, 2), "INT3": Q(1, 6), "INT4": Q(1, 14), "FP4 E2M1": Q(1, 6)}


class QuantizationTests(unittest.TestCase):
    def test_separate_preserves_small_range(self):
        u = Q(1, 32)
        for fmt, h in FORMATS.items():
            result = quantization_commutator_audit([(1, 0), (0, u)], fmt)
            self.assertEqual(result.recommendation, "separate")
            self.assertEqual(result.commutator, ((0, -u),))
            self.assertEqual(result.separate_error, 0)
            self.assertEqual(result.fused_error, u)
            self.assertEqual(result.half_gap, h)
            self.assertEqual(result.separate_bound, h * (1 + u))
            self.assertEqual(result.fused_bound, h)
            self.assertIsNone(result.equal_peak_ceiling)

    def test_fusion_preserves_both_peaks(self):
        u = Q(1, 32)
        for fmt in FORMATS:
            result = quantization_commutator_audit([(1, u), (u, 1)], fmt)
            self.assertEqual(result.recommendation, "fused")
            self.assertEqual(result.commutator, ((u, u),))
            self.assertEqual(result.separate_error, u)
            self.assertEqual(result.fused_error, 0)
            self.assertIsNone(result.equal_peak_ceiling)

    def test_alternating_peaks(self):
        u = Q(1, 32)
        for fmt, h in FORMATS.items():
            for k in (2, 4, 8, 16):
                result = quantization_commutator_audit([(1, u), (-1, u)] * (k // 2), fmt)
                self.assertEqual(result.separate_error, k * u)
                self.assertEqual(result.fused_error, 0)
                self.assertEqual(result.survival_ratio, u)
                self.assertEqual(result.fused_bound, h * k * u)
                self.assertEqual(result.commutator_bound, h * k * (1 + u))

    def test_equal_peak_ceiling_attained_at_top_gap(self):
        for fmt, h in FORMATS.items():
            for k in range(2, 9):
                rows = [(3, 3 * (1 - h))] * (k - 1) + [(3, 3)]
                result = quantization_commutator_audit(rows, fmt)
                self.assertEqual(result.equal_peak_ceiling, 6 * h * (k - 1))
                self.assertEqual(result.commutator_norm, result.equal_peak_ceiling)

    def test_zero_surviving_peak_with_separate_error(self):
        result = quantization_commutator_audit([(1, Q(1, 2)), (1, Q(1, 2)), (-2, -1)], "INT2")
        self.assertEqual(result.survival_ratio, 0)
        self.assertEqual(result.fused_error, 0)
        self.assertEqual(result.separate_error, 0)
        result = quantization_commutator_audit([(1, Q(1, 4)), (1, Q(3, 4)), (-2, -1)], "INT2")
        self.assertEqual(result.separate_error, 1)
        self.assertEqual(result.fused_bound, 0)
        self.assertEqual(result.recommendation, "fused")

    def test_all_zero_and_single_block(self):
        for fmt in FORMATS:
            result = quantization_commutator_audit([(0, 0), (0, 0)], fmt)
            self.assertEqual(result.peak_sum, 0)
            self.assertEqual(result.survival_ratio, 0)
            self.assertEqual(result.recommendation, "tie")
            single = quantization_commutator_audit([((1, 0), (0, Q(1, 32)))], fmt)
            self.assertEqual(single.fused, ((1, 0), (0, 0)))
            self.assertEqual(single.commutator_norm, 0)
            self.assertEqual(single.recommendation, "tie")

    def test_fp4_levels_and_midpoints(self):
        row = (12, 10, -10, 7, -7, 5, -5, 3, Q(1, 2), Q(-1, 2))
        result = quantization_commutator_audit([row], "FP4")
        self.assertEqual(result.fused, ((12, 8, -8, 6, -6, 4, -4, 3, 0, 0),))
        self.assertEqual(result.fused_error, 2)

    def test_small_grid_bounds(self):
        for fmt in FORMATS:
            for a, b in product(range(-4, 5), repeat=2):
                r = quantization_commutator_audit([(4, a), (-3, b)], fmt)
                self.assertLessEqual(r.separate_error, r.separate_bound)
                self.assertLessEqual(r.fused_error, r.fused_bound)
                self.assertLessEqual(r.commutator_norm, r.commutator_bound)

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            quantization_commutator_audit([(1, 2)], "INT1")


class CarryTests(unittest.TestCase):
    def test_aligned_widths(self):
        self.assertEqual(low_rank_carry_bit_width(3, 4, (2, 1), (0, 3)), 10)
        self.assertEqual(low_rank_carry_bit_width(3, 4, (2, 1), (0, 3), symmetric=True), 9)

    def test_exact_integer_log_and_zero_peak(self):
        self.assertEqual(low_rank_carry_bit_width(2, 2, [2**100 - 1], [0]), 103)
        self.assertEqual(low_rank_carry_bit_width(2, 2, [2**100], [0]), 104)
        self.assertEqual(low_rank_carry_bit_width(2, 2, [0], [2]), 1)
        self.assertEqual(low_rank_carry_bit_width(1, 2, [1], [0], symmetric=True), 1)

    def test_minimality_for_small_codes(self):
        for sym in (False, True):
            terms = [x * y for x in range(-2 + sym, 2) for y in range(-4 + sym, 4)]
            sums = [x + 2 * y for x, y in product(terms, repeat=2)]
            width = low_rank_carry_bit_width(2, 3, [1, 1], [0, 1], symmetric=sym)
            self.assertGreaterEqual(min(sums), -(1 << (width - 1)))
            self.assertLess(max(sums), 1 << (width - 1))
            self.assertGreaterEqual(max(sums), 1 << (width - 2))

    def test_invalid_parameters(self):
        for args in (
            (0, 3, [1], [0]),
            (3, 2, [], []),
            (1, 3, [1], []),
            (3, 4, [1], [-1]),
            (2, 3, [-1], [1]),
            (True, 2, [1], [1]),
        ):
            with self.assertRaises(ValueError):
                low_rank_carry_bit_width(*args)


class FrechetTests(unittest.TestCase):
    def test_jordan_coefficients_and_cross_gram(self):
        for t in (1, 2, 3, 5, 12):
            w = ((1, 2), (0, 1))
            lower = looped_frechet_derivative(w, ((0, 0), (1, 0)), t).derivative
            upper = looped_frechet_derivative(w, ((0, 1), (0, 0)), t).derivative
            d = 2 * comb(t, 2)
            self.assertEqual(lower, ((d, 4 * comb(t, 3)), (t, d)))
            self.assertEqual(
                adapter_gram_condition(I, I, [lower, upper]).gram[0][1], 4 * t * comb(t, 3)
            )

    def test_ordered_words(self):
        def multiply(x, y):
            return tuple(tuple(row[0] * col[0] + row[1] * col[1] for col in zip(*y)) for row in x)

        for t in range(6):
            linear = [[0, 0], [0, 0]]
            remainder = [[0, 0], [0, 0]]
            for word in product((0, 1), repeat=t):
                if not any(word):
                    continue
                value = I
                for bit in word:
                    value = multiply(value, B if bit else A)
                dst = linear if sum(word) == 1 else remainder
                for i, j in product(range(2), repeat=2):
                    dst[i][j] += value[i][j]
            result = looped_frechet_derivative(A, B, t)
            self.assertEqual(result.derivative, tuple(map(tuple, linear)))
            self.assertEqual(result.discrepancy, tuple(map(tuple, remainder)))

    def test_off_diagonal_cancellation(self):
        result = looped_frechet_derivative(((0.5, 0), (0, -0.5)), ((0, 1), (0, 0)), 8)
        self.assertEqual(result.derivative, ((0, 0), (0, 0)))
        self.assertEqual(result.full_change, result.derivative)

    def test_scalar_discrepancy(self):
        result = looped_frechet_derivative([[2]], [[-1]], 5)
        self.assertEqual(result.derivative, ((-80,),))
        self.assertEqual(result.full_change, ((-31,),))
        self.assertEqual(result.discrepancy, ((49,),))

    def test_invalid_steps_or_shapes(self):
        invalid_steps: tuple[Any, ...] = (-1, 0.5, True)
        for steps in invalid_steps:
            with self.assertRaises(ValueError):
                looped_frechet_derivative(I, I, steps)
        for w, e in ((I, [[0]]), ([[1, 2]], [[1, 2]])):
            with self.assertRaises(ValueError):
                looped_frechet_derivative(w, e, 1)


if __name__ == "__main__":
    unittest.main()
