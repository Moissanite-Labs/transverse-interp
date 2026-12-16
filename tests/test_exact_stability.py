"""Unit tests for the exact_stability package, organised by law."""

import math
from pathlib import Path
import sys
import unittest
from fractions import Fraction as Q

# Isolated mode omits the working directory. Import the adjacent checkout.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import exact_stability as es


class MatrixHelperLaws(unittest.TestCase):
    def test_strict_rational_entries(self):
        self.assertEqual(es.eye(2), ((1, 0), (0, 1)))
        with self.assertRaises(TypeError):
            es.matmul(((True, 0), (0, 1)), ((1, 0), (0, 1)))
        with self.assertRaises(TypeError):
            es.matmul(((0.5, 0), (0, 1)), ((1, 0), (0, 1)))

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            es.matmul(((1, 2),), ((1, 2),))
        with self.assertRaises(ValueError):
            es.add(((1, 2), (3,)), ((1, 2), (3, 4)))
        with self.assertRaises(ValueError):
            es.matmul(tuple(tuple(0 for _ in range(33)) for _ in range(2)), es.eye(1))
        with self.assertRaises(ValueError):
            es.transpose(())

    def test_axis_cap_boundary(self):
        big = es.eye(32)
        self.assertEqual(es.matmul(big, big), big)
        with self.assertRaises(ValueError):
            es.transpose(tuple(tuple(0 for _ in range(1)) for _ in range(33)))

    def test_psd_zero_pivot_rules(self):
        self.assertTrue(es.is_psd(((0, 0), (0, 1))))
        self.assertFalse(es.is_psd(((0, 1), (1, 1))))
        self.assertFalse(es.is_pd(((0, 0), (0, 1))))
        self.assertTrue(es.is_pd(((2, 1), (1, 2))))
        self.assertFalse(es.is_pd(((-2, 1), (1, 2))))
        with self.assertRaises(ValueError):
            es.is_pd(((1, 2), (0, 1)))

    def test_solve_spd_rejects_indefinite(self):
        with self.assertRaises(ValueError):
            es.solve_spd(((1, 2), (2, 1)), (1, 0))
        self.assertEqual(es.solve_spd(((2, 1), (1, 2)), (1, 0)), (Q(2, 3), Q(-1, 3)))
        block = es.solve_spd(((2, 1), (1, 2)), ((1, 0), (0, 1)))
        self.assertEqual(block, ((Q(2, 3), Q(-1, 3)), (Q(-1, 3), Q(2, 3))))


class EditingLaws(unittest.TestCase):
    def test_right_project_edit_removes_protected_block(self):
        x = ((0, 3), (5, 2))
        p = ((1, 0), (0, 0))
        xn = es.right_project_edit(x, p)
        self.assertEqual(xn, ((0, 3), (0, 2)))
        frobenius = sum(v * v for row in xn for v in row)
        free_first_row_energy = xn[0][1] ** 2
        self.assertEqual(free_first_row_energy, 9)
        self.assertEqual(frobenius, 13)
        xp = es.matmul(x, p)
        gain = sum(v * v for row in xp for v in row)
        self.assertEqual(frobenius + gain, sum(v * v for row in x for v in row))
        self.assertEqual(es.check_invariance(xn, p), (True, True))

    def test_nonaxis_projector_identity_edit(self):
        p = ((Q(1, 2), Q(-1, 2)), (Q(-1, 2), Q(1, 2)))
        edit = es.right_project_edit(es.eye(2), p)
        self.assertEqual(es.check_invariance(edit, p), (True, True))
        # ReLU applied to the protected direction (1, -1) escapes the span:
        # relu(1, -1) = (1, 0) has a nonzero component along (1, 1).
        escaped = (1, 0)
        self.assertNotEqual(escaped[0] + escaped[1], 0)

    def test_invariant_only_and_shear(self):
        p = ((1, 0), (0, 0))
        self.assertEqual(es.check_invariance(p, p), (True, False))
        shear = ((1, 0), (1, 1))
        self.assertEqual(es.check_invariance(shear, p), (False, False))

    def test_nonaxis_orthogonal_frame(self):
        p = ((Q(9, 25), Q(12, 25)), (Q(12, 25), Q(16, 25)))
        x = ((0, 2), (1, 0))
        e = es.right_project_edit(x, p)
        self.assertEqual(tuple(3 * a + 4 * b for a, b in e), (0, 0))
        self.assertEqual(tuple(-4 * a + 3 * b for a, b in e), (6, -4))
        self.assertEqual(es.check_invariance(e, p), (True, True))

    def test_projector_validation(self):
        with self.assertRaises(ValueError):
            es.right_project_edit(((1, 0), (0, 1)), ((2, 0), (0, 0)))
        with self.assertRaises(ValueError):
            es.check_invariance(((1, 0), (0, 1)), ((1, 1), (0, 0)))
        with self.assertRaises(ValueError):
            es.right_project_edit(((1, 0, 0),), ((1, 0), (0, 1)))

    def test_schur_forgone_gain(self):
        a = ((2, 1), (1, 2))
        b = ((1, -1), (1, -1))
        self.assertEqual(es.schur_forgone_gain(a, b, (1, 0)), Q(2, 3))
        self.assertEqual(es.schur_forgone_gain(a, b, (1, 1)), 0)
        self.assertEqual(es.schur_forgone_gain(((3, 1), (1, 2)), ((2,), (-1,)), (1,)), 3)


class PolicyLaws(unittest.TestCase):
    def test_binary_and_partial_rewards(self):
        z = es.a_safe_advantages((0, Q(3, 4), 1))
        self.assertEqual(z, (Q(-7, 12), 0, Q(5, 12)))

    def test_threshold_branches(self):
        z = es.a_safe_advantages((Q(1, 2), Q(1, 2)), threshold=Q(1, 2))
        self.assertTrue(all(c >= 0 for c in z))
        z2 = es.a_safe_advantages((Q(1, 2), 1), threshold=1)
        self.assertEqual(z2[0], min(Q(0), Q(1, 2) - Q(3, 4)))
        self.assertEqual(z2[1], max(Q(0), 1 - Q(3, 4)))
        self.assertEqual(es.a_safe_advantages((-1, 1)), (Q(-1), Q(1)))

    def test_partial_credit_positive_check(self):
        alpha = Q(2, 3)
        self.assertEqual(es.partial_credit_positive_check(alpha, 1, 1), alpha * 1 > (1 - alpha) * 1)
        self.assertTrue(es.partial_credit_positive_check(alpha, 3, 1))
        self.assertFalse(es.partial_credit_positive_check(alpha, 0, 2))
        # exact boundary: alpha n0 == (1 - alpha) k is not strict
        self.assertFalse(es.partial_credit_positive_check(Q(1, 2), 1, 1))
        with self.assertRaises(ValueError):
            es.partial_credit_positive_check(1, 0, 0)
        with self.assertRaises(ValueError):
            es.partial_credit_positive_check(0, 0, 0)
        with self.assertRaises(ValueError):
            es.partial_credit_positive_check(alpha, -1, 0)
        with self.assertRaises(TypeError):
            es.partial_credit_positive_check(alpha, True, 0)

    def test_wrong_row_positive_derivative(self):
        z = es.a_safe_advantages((0, Q(3, 4), 1))
        wrong_row = ((-1, Q(1, 4), Q(3, 4)),)
        slope = sum(a * b for a, b in zip(z, wrong_row[0]))
        self.assertEqual(slope, Q(43, 48))
        self.assertGreater(slope, 0)
        self.assertFalse(es.projected_gram_nonpositive(wrong_row, z))

    def test_gram_nonpositive_acceptance(self):
        weights = (Q(-1, 2), Q(1, 2), 0)
        rows = ((1, -1, 0),)
        self.assertTrue(es.projected_gram_nonpositive(rows, weights))
        self.assertTrue(es.projected_gram_nonpositive((), weights))
        self.assertTrue(es.projected_gram_nonpositive([], weights))
        with self.assertRaises(ValueError):
            es.projected_gram_nonpositive(rows, ())
        with self.assertRaises(ValueError):
            es.projected_gram_nonpositive(((1, 0),), (1, 1, 1))

    def test_rewards_validation(self):
        with self.assertRaises(ValueError):
            es.a_safe_advantages(())
        with self.assertRaises(TypeError):
            es.a_safe_advantages((True, 1))
        with self.assertRaises(TypeError):
            es.a_safe_advantages((0.5, 1))


class LoopLaws(unittest.TestCase):
    def test_scalar_unit_margin(self):
        q = es.looped_contraction_margin(((Q(3, 4),),), eta=1, alpha=1, epsilon=Q(1, 4))
        self.assertTrue(q.at_most(1))
        self.assertFalse(q.contractive)
        self.assertFalse(q.at_most(1 - Q(1, 2 ** 100)))
        self.assertTrue(q.below(1 + Q(1, 2 ** 100)))

    def test_strictly_inside(self):
        q = es.looped_contraction_margin(((Q(1, 2),),), eta=1, alpha=1, epsilon=0)
        self.assertTrue(q.contractive)
        self.assertTrue(q.at_most(Q(1, 2)))
        self.assertFalse(q.below(Q(1, 2)))
        lo, hi = q.bounds(8)
        self.assertEqual((lo, hi), (Q(1, 2), Q(1, 2)))

    def test_noise_floor_blocks_negative_r(self):
        q = es.looped_contraction_margin(((Q(1, 4),),), eta=1, alpha=1, epsilon=Q(1, 2))
        self.assertFalse(q.at_most(Q(1, 4)))
        self.assertFalse(q.below(Q(1, 2)))
        self.assertTrue(q.at_most(Q(3, 4)))

    def test_shear_and_nonnormal(self):
        shear = es.looped_contraction_margin(((0, 1), (0, 0)), eta=1, alpha=1, epsilon=0)
        self.assertTrue(shear.at_most(1))
        self.assertFalse(shear.contractive)
        nonnormal = es.looped_contraction_margin(((1, 1), (0, 1)), eta=1, alpha=1, epsilon=0)
        self.assertTrue(nonnormal.at_most(2))
        self.assertFalse(nonnormal.below(1))

    def test_irrational_bounds(self):
        q = es.looped_contraction_margin(((1, 1), (0, 0)), eta=1, alpha=1, epsilon=0)
        for bits in (4, 8, 16):
            lo, hi = q.bounds(bits)
            self.assertLessEqual(hi - lo, Q(1, 2 ** bits))
            self.assertTrue(q.at_most(hi))
            if lo > 0:
                self.assertFalse(q.at_most(lo))
        self.assertNotEqual(q.bounds(8)[0], q.bounds(8)[1])
        with self.assertRaises(ValueError):
            q.bounds(-1)
        with self.assertRaises(TypeError):
            q.bounds(True)

    def test_margin_validation(self):
        q = es.looped_contraction_margin(((1, 0), (0, 1)), eta=1, alpha=1, epsilon=0)
        self.assertTrue(q.at_most(1))
        self.assertFalse(q.contractive)
        with self.assertRaises(ValueError):
            es.looped_contraction_margin(((1, 0),), eta=1, alpha=1, epsilon=0)
        with self.assertRaises(ValueError):
            es.looped_contraction_margin(((1, 0), (0, 1)), eta=1, alpha=1, epsilon=Q(-1, 2))
        with self.assertRaises(TypeError):
            es.looped_contraction_margin(((1, 0), (0, 1)), eta=0.5, alpha=1, epsilon=0)

    def test_jordan_threshold_and_growth(self):
        self.assertEqual(es.jordan_destabilization_threshold(Q(1, 4), 4), Q(1, 64))
        self.assertEqual(es.jordan_destabilization_threshold(Q(1, 5), 3), Q(1, 75))
        # at the threshold, the bridge weight c makes K c = delta^2 exactly,
        # so (1 + delta) is a unit-root-scale eigenvalue of the block
        delta, k = Q(1, 4), 4
        c = es.jordan_destabilization_threshold(delta, k)
        self.assertEqual(k * c, delta ** 2)
        block = ((1, k), (c, 1))
        # det(lambda I - A) at lambda = 1 + delta vanishes exactly at threshold
        lam = 1 + delta
        char = (lam - 1) ** 2 - k * c
        self.assertEqual(char, 0)
        lam_shifted = es.sub(tuple(
            tuple(lam if i == j else Q(0) for j in range(2)) for i in range(2)
        ), block)
        self.assertEqual(es.det(lam_shifted), 0)
        below = c - Q(1, 1000)
        self.assertGreater((lam - 1) ** 2 - k * below, 0)
        above = c + Q(1, 1000)
        self.assertLess((lam - 1) ** 2 - k * above, 0)
        for t, expected in ((0, 0), (2, 0), (3, 4), (5, 40)):
            self.assertEqual(es.jordan_neutral_growth(2, t), expected)
        with self.assertRaises(ValueError):
            es.jordan_destabilization_threshold(1, 4)
        with self.assertRaises(ValueError):
            es.jordan_destabilization_threshold(Q(1, 2), 0)
        with self.assertRaises(ValueError):
            es.jordan_neutral_growth(2, -1)
        with self.assertRaises(TypeError):
            es.jordan_neutral_growth(2, True)

    def test_walsh_reflection_witness(self):
        m = (-1, 1, 1, 1)
        mv = [[Q(x)] for x in m]
        mmt = es.matmul(mv, es.transpose(mv))
        g = es.sub(es.eye(4), tuple(tuple(v / Q(2) for v in row) for row in mmt))
        self.assertTrue(es.is_orthogonal(g))
        u = (Q(1, 4), Q(-1, 4), Q(3, 4), Q(-1, 4))
        v = (1, 1, 0, 0)
        w = es.matmul([[x] for x in u], [list(v)])
        d = tuple(tuple(x / Q(4) for x in row) for row in es.matmul(mv, [list(v)]))
        self.assertEqual(es.walsh_error_negation_check(w, g, d, es.eye(4)), (True, True))
        e11 = ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
        self.assertEqual(
            es.walsh_error_negation_check(es.add(w, e11), g, d, es.eye(4)), (False, True)
        )
        self.assertEqual(
            es.walsh_error_negation_check(w, g, es.add(d, e11), es.eye(4)), (True, False)
        )
        with self.assertRaises(ValueError):
            es.walsh_error_negation_check(w, es.eye(4), d, ((1, 0, 0, 0),) * 4)
        with self.assertRaises(ValueError):
            es.walsh_error_negation_check(w, ((2, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), d, es.eye(4))

    def test_skew_negation_small(self):
        g = ((1, 0), (0, -1))
        skew = ((0, -1), (1, 0))
        result = es.walsh_error_negation_check(((0, 0), (0, 0)), g, skew, ((1, 0), (0, 1)))
        self.assertEqual(result, (True, True))
        after = (1 + skew[0][0], skew[1][0])
        pair = tuple(t - sum(s * u for s, u in zip(row, after)) for t, row in zip(after, skew))
        self.assertEqual(pair, (2, 0))


class StorageLaws(unittest.TestCase):
    def test_phase_strict_and_closed(self):
        # amax^2 = 36 equals 3 * 4^1 * 3 * 1 exactly on the boundary
        self.assertFalse(es.risk_psd_phase_check(6, 1, 3, 1))
        self.assertTrue(es.risk_psd_phase_check(6, 1, 3, 1, include_tie=True))
        self.assertTrue(es.risk_psd_phase_check(7, 1, 3, 1))
        self.assertFalse(es.risk_psd_phase_check(5, 1, 3, 1))
        self.assertTrue(es.risk_psd_phase_check(1, 0, 1, 0))
        self.assertFalse(es.risk_psd_phase_check(Q(1, 2), 1, 3, 1, include_tie=True))

    def test_phase_witness_scale(self):
        h = Q(3, 8)
        expected = {2: False, 3: False, 4: True}
        for peak, want in expected.items():
            self.assertEqual(es.risk_psd_phase_check(peak, 1, 2, h), want)

    def test_phase_validation(self):
        with self.assertRaises(ValueError):
            es.risk_psd_phase_check(0, 1, 3, 1)
        with self.assertRaises(ValueError):
            es.risk_psd_phase_check(6, -1, 3, 1)
        with self.assertRaises(ValueError):
            es.risk_psd_phase_check(6, 1, 0, 1)
        with self.assertRaises(ValueError):
            es.risk_psd_phase_check(6, 1, 3, -1)
        with self.assertRaises(TypeError):
            es.risk_psd_phase_check(6, 1, 3, 1, include_tie=1)
        with self.assertRaises(TypeError):
            es.risk_psd_phase_check(6.0, 1, 3, 1)

    def test_inverse_envelope_noncommuting(self):
        env = es.inverse_distortion_envelope(((2, 1), (1, 2)), ((1, 0), (0, 2)))
        self.assertEqual(env.forward_squared, Q(2, 3))
        self.assertEqual(env.reverse_squared, 2)
        self.assertTrue(env.contains(1))
        for a in range(-2, 3):
            for b in range(-2, 3):
                if (a, b) != (0, 0):
                    ratio = Q(3 * (2 * a * a + b * b), 4 * (a * a - a * b + b * b))
                    self.assertTrue(env.contains(ratio))
        with self.assertRaises(ValueError):
            env.contains(0)
        with self.assertRaises(ValueError):
            env.contains(-1)

    def test_inverse_envelope_bounds(self):
        env = es.inverse_distortion_envelope(((2, 1), (1, 2)), ((1, 0), (0, 2)))
        for bits in (4, 8, 16):
            lo, hi = env.bounds(bits)
            step = Q(1, 2 ** bits)
            cu = hi - 1
            cl = 1 / lo - 1
            self.assertGreaterEqual(cu * cu, env.reverse_squared)
            self.assertLess((cu - step) ** 2 if cu - step > 0 else -1, env.reverse_squared)
            self.assertGreaterEqual(cl * cl, env.forward_squared)
            self.assertLess((cl - step) ** 2 if cl - step > 0 else -1, env.forward_squared)

    def test_inverse_envelope_exact_squares(self):
        env = es.inverse_distortion_envelope(((2,),), ((1,),))
        self.assertEqual(env.forward_squared, Q(1, 4))
        self.assertEqual(env.reverse_squared, 1)
        lo, hi = env.bounds(8)
        self.assertEqual(hi, 2)
        self.assertEqual(lo, Q(2, 3))
        self.assertTrue(env.contains(Q(2, 3)))
        self.assertTrue(env.contains(2))
        self.assertFalse(env.contains(Q(2, 3) - Q(1, 1000)))
        self.assertFalse(env.contains(2 + Q(1, 1000)))

    def test_inverse_envelope_weak_direction(self):
        env = es.inverse_distortion_envelope(
            ((1, 0), (0, Q(1, 1000000))),
            ((Q(1001, 1000), 0), (0, Q(1001, 1000000))),
        )
        self.assertTrue(env.contains(Q(1, 1001)))
        self.assertTrue(env.contains(1))

    def test_inverse_envelope_rejects_invalid(self):
        with self.assertRaises(ValueError):
            es.inverse_distortion_envelope(((1, 0), (0, 1)), ((1, 0), (0, -1)))
        with self.assertRaises(ValueError):
            es.inverse_distortion_envelope(((1, 0), (0, 1)), ((1, 0), (0, 0)))
        with self.assertRaises(ValueError):
            es.inverse_distortion_envelope(((1, 2), (0, 1)), ((1, 0), (0, 1)))
        with self.assertRaises(ValueError):
            es.inverse_distortion_envelope(((1, 0), (0, 1)), es.eye(3))


class GeometryLaws(unittest.TestCase):
    def test_singleton_infinite(self):
        self.assertEqual(es.tropical_label_radius(((1, 2),), 0), math.inf)

    def test_duplicates_and_inactive_zero(self):
        self.assertEqual(es.tropical_label_radius([(0, 0), (1, 2), (1, 2)], 1), 0)
        # inactive: the middle line is dominated everywhere
        self.assertEqual(es.tropical_label_radius([(0, 0), (1, -5), (2, 0)], 1), 0)

    def test_horizontal_parallel_margin(self):
        self.assertEqual(es.tropical_label_radius([(0, 0), (0, 1), (0, -1)], 1), Q(1, 2))

    def test_slope_limit_margin(self):
        self.assertEqual(es.tropical_label_radius([(0, 0), (3, -5), (2, -2)], 1), Q(1, 2))

    def test_interior_switch_margin(self):
        # optimum at the interior switch x = 1, away from the x = 0 margin
        self.assertEqual(es.tropical_label_radius([(0, 0), (1, 0), (2, -2)], 1), Q(1, 4))

    def test_zero_intercept_gap_example(self):
        # at x = 0 the intercept margin is 2 and dominates the switches
        self.assertEqual(es.tropical_label_radius([(0, 0), (1, 2), (2, -2)], 1), 1)

    def test_tropical_validation(self):
        with self.assertRaises(ValueError):
            es.tropical_label_radius([], 0)
        with self.assertRaises(ValueError):
            es.tropical_label_radius([(0, 0)], 1)
        with self.assertRaises(TypeError):
            es.tropical_label_radius([(0, 0)], True)
        with self.assertRaises(ValueError):
            es.tropical_label_radius([(0, 0, 0)], 0)
        with self.assertRaises(TypeError):
            es.tropical_label_radius([(0, 0.5)], 0)

    def test_fwht_spike_and_flat(self):
        self.assertEqual(es.fwht_sign_variance((2, 0, 0, 0)), 0)
        self.assertEqual(es.fwht_sign_variance((1, 1, 1, 1)), Q(3, 2))
        self.assertEqual(es.fwht_sign_variance((1, -1, 1, 1)), Q(3, 2))

    def test_fwht_bruteforce(self):
        from itertools import product as iproduct
        for x in ((2, 0, 0, 0), (1, -1, 1, 1), (3, -2, 1, 1)):
            mean = Q(sum(a * a for a in x), 4)
            total = Q(0)
            for signs in iproduct((-1, 1), repeat=4):
                a, b, c, d = (t * s for t, s in zip(x, signs))
                raw = (a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d)
                total += sum((Q(y * y, 4) - mean) ** 2 for y in raw) / 4
            self.assertEqual(es.fwht_sign_variance(x), total / 16)

    def test_fwht_validation(self):
        with self.assertRaises(ValueError):
            es.fwht_sign_variance((1, 1, 1))
        with self.assertRaises(ValueError):
            es.fwht_sign_variance(())
        with self.assertRaises(TypeError):
            es.fwht_sign_variance((1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
