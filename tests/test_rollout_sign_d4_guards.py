# SPDX-License-Identifier: MIT
"""CPU tests for signed permutations and affine insertion boundaries."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import rollout_sign_d4_guards as guards


def point_mass(matrix):
    return tuple(int(element == matrix) for element in guards.D4)


class TestD4(unittest.TestCase):
    def test_pauli_group_and_zero_barycenter(self):
        signed_permutations = {
            ((x, 0), (0, y)) for x, y in product((-1, 1), repeat=2)
        } | {
            ((0, x), (y, 0)) for x, y in product((-1, 1), repeat=2)
        }
        self.assertEqual(set(guards.D4), signed_permutations)
        self.assertTrue(guards.verify_d4_closure())
        self.assertEqual(guards.d4_barycenter([Fraction(1, 8)] * 8), guards.ZERO)

    def test_mixed_gram_and_interior_annihilation(self):
        minus_i = ((-1, 0), (0, -1))
        witness = guards.audit_mixed_update(
            Fraction(1, 3), Fraction(1, 4), [(Fraction(3, 4), Fraction(5, 6), point_mass(minus_i))]
        )
        self.assertEqual(witness.norm_bound, Fraction(5, 6))
        self.assertTrue(witness.annihilates)
        self.assertTrue(witness.degenerate)

        projection = guards.audit_mixed_update(
            Fraction(1, 2), 0, [(1, 1, point_mass(guards.REFLECTION))]
        )
        self.assertEqual(projection.gram, ((1, 0), (0, 0)))
        self.assertTrue(projection.degenerate)
        self.assertFalse(projection.annihilates)

        quarter_turn = ((0, -1), (1, 0))
        mixed = guards.audit_mixed_update(Fraction(1, 2), 0, [(1, 1, point_mass(quarter_turn))])
        self.assertEqual(mixed.gram, ((Fraction(1, 2), 0), (0, Fraction(1, 2))))
        self.assertFalse(mixed.degenerate)

    def test_contraction_boundaries_and_multiple_routes(self):
        for g, a0 in product((0, Fraction(2, 5), 1), repeat=2):
            route = (1 - a0) / Fraction(2)
            update = guards.audit_mixed_update(
                g, a0, [(route, 1, point_mass(guards.IDENTITY)), (route, 0, point_mass(guards.SWAP))]
            )
            bound = g + (1 - g) * (1 - a0)
            self.assertEqual(update.norm_bound, bound)
            self.assertEqual(update.gram, ((bound**2, 0), (0, bound**2)))

    def test_discrete_choice_and_ordered_paths(self):
        self.assertIsNone(
            guards.select_discrete_update((Fraction(1, 2), Fraction(1, 2)), [point_mass(guards.SWAP)])
        )
        self.assertIsNone(guards.select_discrete_update((0, 1), [[Fraction(1, 8)] * 8]))
        self.assertEqual(guards.select_discrete_update((1,), ()), guards.IDENTITY)
        self.assertEqual(
            guards.select_discrete_update((0, 1), [point_mass(guards.REFLECTION)]),
            guards.REFLECTION,
        )

        x, z = guards.SWAP, guards.REFLECTION
        distribution = guards.audit_path_distribution({(x, z): Fraction(1, 2), (z, x): Fraction(1, 2)})
        self.assertEqual(
            dict(distribution.endpoint_masses),
            {((0, -1), (1, 0)): Fraction(1, 2), ((0, 1), (-1, 0)): Fraction(1, 2)},
        )
        self.assertEqual(distribution.barycenter, guards.ZERO)
        self.assertTrue(distribution.degenerate)
        self.assertEqual(guards.audit_path_distribution({(): 1}).gram, guards.IDENTITY)

    def test_invalid_probabilities_and_paths(self):
        with self.assertRaises(ValueError):
            guards.audit_mixed_update(0, 0, [])
        with self.assertRaises(ValueError):
            guards.d4_barycenter([0.125] * 8)
        with self.assertRaises(ValueError):
            guards.select_discrete_update((0, 1), [[1]])
        with self.assertRaises(ValueError):
            guards.audit_path_distribution({(guards.ZERO,): 1})


class TestRollout(unittest.TestCase):
    def test_full_mid_rollout_parity_panel(self):
        Affine = guards.SignedTranslation
        choices = [Affine(1, step) for step in range(-3, 4)] + [Affine(-1, 0)]
        shifts = {3: 0, -3: 0}
        for outer, middle, inner, suffix in product(choices, repeat=4):
            prefix = outer.compose(middle).compose(inner)
            for seed in (-5, 0, 5):
                value = suffix.apply(seed)
                base = prefix.apply(value)
                shift = prefix.apply(value + 3) - base
                self.assertEqual(shift, prefix.insertion_shift(3))
                compensated = prefix.compensated_insertion(3)
                self.assertEqual(prefix.apply(value + compensated) - base, 3)
                shifts[shift] += 1
        self.assertEqual(shifts, {3: 8736, -3: 3552})

    def test_soft_shift_against_homogeneous_readout(self):
        masses = (0, Fraction(1, 8), Fraction(1, 4), Fraction(1, 2))
        for sign, c, w, m in product(range(-2, 3), (0, Fraction(1, 2), 1), masses, masses):
            a = c * Fraction(sign, 2)
            audit = guards.audit_soft_rollout_shift(3, a=a, c=c, w=w, m=m)
            # Fix the earlier first coordinate and prefix off-diagonal term.
            first = -Fraction(w, 10) + a * Fraction(m, 5) + Fraction(c, 20) * m
            denominator = max(w + c * m, Fraction(1, 4))
            initial = 20 * first / denominator
            shifted = 20 * (first + 3 * a * m / 20) / denominator
            self.assertEqual(audit.raw_shift, shifted - initial)
            self.assertLessEqual(abs(audit.raw_shift), 3)
            self.assertEqual(
                abs(audit.raw_shift) == 3, abs(a) == c and w == 0 and c * m >= Fraction(1, 4)
            )
            edit = audit.compensated_insertion(3)
            if edit is not None:
                self.assertEqual(20 * (first + edit * a * m / 20) / denominator - initial, 3)

    def test_soft_abstention_at_mass_and_gain_thresholds(self):
        eighth = guards.audit_soft_rollout_shift(3, a=1, c=1, w=0, m=Fraction(1, 8))
        self.assertEqual(eighth.raw_shift, Fraction(3, 2))
        self.assertEqual(eighth.abstention_reason, "low_mass")
        self.assertIsNone(eighth.compensated_insertion(3))
        for a in (0, Fraction(1, 10**12), -Fraction(1, 10**12)):
            small = guards.audit_soft_rollout_shift(3, a=a, c=1, w=0, m=1)
            self.assertEqual(small.abstention_reason, "ill_conditioned")
            self.assertIsNone(small.compensated_insertion(3))
        at_floor = guards.audit_soft_rollout_shift(3, a=-1, c=1, w=0, m=Fraction(1, 4))
        self.assertEqual(at_floor.compensated_insertion(3), -3)
        with self.assertRaises(ValueError):
            guards.audit_soft_rollout_shift(3, a=2, c=1, w=0, m=1)

    def test_reachability_and_witnesses(self):
        attainable = set(range(-5, 6))
        for length in range(9):
            lower, upper = guards.reachability_interval(length)
            self.assertEqual(attainable, set(range(lower, upper + 1)))
            for target in attainable:
                seed, steps = guards.reachability_witness(target, length)
                self.assertLessEqual(abs(seed), 5)
                self.assertEqual(len(steps), length)
                self.assertTrue(all(-3 <= step <= 3 for step in steps))
                self.assertEqual(seed + sum(steps), target)
            with self.assertRaises(ValueError):
                guards.reachability_witness(lower - 1, length)
            with self.assertRaises(ValueError):
                guards.reachability_witness(upper + 1, length)
            attainable = {value + step for value in attainable for step in range(-3, 4)}


if __name__ == "__main__":
    unittest.main(verbosity=2)
