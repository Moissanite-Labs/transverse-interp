-- SPDX-License-Identifier: MIT
-- Arm 3 Formal Verification: Cubic & Quintic Newton-Schulz Contraction
-- Factorizations, Unit-Interval Non-Overshoot Bounds, and Exact Rational
-- Instability / Cancellation Witnesses (Pure-Init Lean 4, 0 axioms).

import SleepAblations.Algebra

namespace SleepAblations

-- ==========================================================================
-- Part 1: Cubic Newton-Schulz p3(x) = (1/2) * (3x - x^3)
-- ==========================================================================

def nsCubic (F : OrderedField) (x : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 2)) (F.sub (F.mul (F.ofNat 3) x) (F.cube x))

def nsCubicDeriv (F : OrderedField) (x : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 2)) (F.sub (F.ofNat 3) (F.mul (F.ofNat 3) (F.sq x)))

/-- Helper: ofNat (a + b) = ofNat a + ofNat b. -/
theorem OrderedField.ofNat_add (F : OrderedField) : ∀ a b : Nat,
    F.ofNat (a + b) = F.add (F.ofNat a) (F.ofNat b)
  | a, 0 => by rw [Nat.add_zero]; exact (F.add_zero _).symm
  | a, b + 1 => by
    rw [Nat.add_succ, OrderedField.ofNat_succ, OrderedField.ofNat_succ,
        F.ofNat_add a b, F.add_assoc]

/-- Helper: ofNat (a * b) = ofNat a * ofNat b. -/
theorem OrderedField.ofNat_mul (F : OrderedField) : ∀ a b : Nat,
    F.ofNat (a * b) = F.mul (F.ofNat a) (F.ofNat b)
  | a, 0 => by rw [Nat.mul_zero]; exact (F.mul_zero _).symm
  | a, b + 1 => by
    rw [Nat.mul_succ, F.ofNat_add, F.ofNat_mul a b, OrderedField.ofNat_succ,
        F.left_distrib, F.mul_one]

/-- Theorem 26: Exact cubic Newton-Schulz fixed-point identity p3(1) = 1. -/
theorem cubic_ns_fixed_point (F : OrderedField) : nsCubic F F.one = F.one := by
  unfold nsCubic OrderedField.cube
  rw [F.mul_one, F.mul_one, F.mul_one]
  have h31 : F.sub (F.ofNat 3) F.one = F.ofNat 2 := by
    change F.sub (F.add (F.ofNat 2) F.one) F.one = F.ofNat 2
    exact F.add_sub_cancel (F.ofNat 2) F.one
  rw [h31, F.inv_mul_cancel F.two_ne_zero]

/-- Theorem 27: Exact vanishing of cubic Newton-Schulz derivative at x = 1: p3'(1) = 0. -/
theorem cubic_ns_deriv_zero (F : OrderedField) : nsCubicDeriv F F.one = F.zero := by
  unfold nsCubicDeriv OrderedField.sq
  rw [F.mul_one, F.mul_one, F.sub_self, F.mul_zero]

/-- Theorem 28: Exact cubic Newton-Schulz contraction & growth factorizations:
    1 - p3(x) = (1/2) * (1 - x)^2 * (2 + x)  and  p3(x) - x = (1/2) * x * (1 - x) * (1 + x). -/
theorem cubic_ns_factorizations (F : OrderedField) (x : F.R) :
    F.sub F.one (nsCubic F x) =
      F.mul (F.inv (F.ofNat 2)) (F.mul (F.sq (F.sub F.one x)) (F.add (F.ofNat 2) x)) ∧
    F.sub (nsCubic F x) x =
      F.mul (F.inv (F.ofNat 2)) (F.mul x (F.mul (F.sub F.one x) (F.add F.one x))) := by
  have h2inv : F.mul (F.inv (F.ofNat 2)) (F.ofNat 2) = F.one := F.inv_mul_cancel F.two_ne_zero
  have h3_eq : F.ofNat 3 = F.add (F.ofNat 2) F.one := rfl
  have h2_eq : F.ofNat 2 = F.add F.one F.one := by
    change F.add (F.add F.zero F.one) F.one = _; rw [F.zero_add]
  constructor
  · -- Prove 2 - (3x - x^3) = (1 - x)^2 * (2 + x), then multiply by inv 2
    have hpoly : F.sub (F.ofNat 2) (F.sub (F.mul (F.ofNat 3) x) (F.cube x)) =
                 F.mul (F.sq (F.sub F.one x)) (F.add (F.ofNat 2) x) := by
      unfold OrderedField.sq OrderedField.cube OrderedField.sub
      -- Expand RHS: (1 - 2x + x^2) * (2 + x) = 2 - 4x + 2x^2 + x - 2x^2 + x^3 = 2 - 3x + x^3
      have hsq1x : F.mul (F.add F.one (F.neg x)) (F.add F.one (F.neg x)) =
                   F.add (F.add F.one (F.neg (F.mul (F.ofNat 2) x))) (F.mul x x) := by
        rw [F.left_distrib, F.right_distrib, F.right_distrib, F.one_mul, F.mul_one,
            F.mul_neg, F.neg_mul, F.one_mul, F.mul_neg, F.neg_neg]
        rw [F.add_assoc, ← F.add_assoc (F.neg x) (F.neg x) (F.mul x x),
            ← F.neg_add_distrib, ← F.add_assoc]
        have h2x : F.mul (F.ofNat 2) x = F.add x x := by
          rw [h2_eq, F.right_distrib, F.one_mul]
        rw [h2x]
      rw [hsq1x, F.left_distrib, F.right_distrib, F.right_distrib, F.right_distrib, F.right_distrib]
      rw [F.one_mul, F.one_mul, F.neg_mul, F.neg_mul]
      -- LHS = 2 + (-(3x) + x^3)
      rw [F.neg_add_distrib, F.neg_neg]
      -- Simplify 2x^2 + (-2x^2) = 0 and -(4x) + x = -(3x)
      have h2x2_a : F.mul (F.mul (F.ofNat 2) x) x = F.mul (F.ofNat 2) (F.mul x x) := by
        rw [F.mul_assoc]
      have h2x2_b : F.mul (F.mul x x) (F.ofNat 2) = F.mul (F.ofNat 2) (F.mul x x) := by
        rw [F.mul_comm]
      rw [h2x2_a, h2x2_b]
      -- Combine RHS terms: (2 + -(4x) + 2x^2) + (x + -(2x^2) + x^3)
      rw [F.add_add_add_comm (F.add (F.ofNat 2) (F.neg (F.mul (F.mul (F.ofNat 2) x) (F.ofNat 2))))
                             (F.mul (F.ofNat 2) (F.mul x x))
                             (F.add x (F.neg (F.mul (F.ofNat 2) (F.mul x x))))
                             (F.mul (F.mul x x) x)]
      rw [F.add_comm (F.mul (F.ofNat 2) (F.mul x x)) (F.mul (F.mul x x) x)]
      -- Cancel 2x^2 and -(2x^2)
      rw [F.add_add_add_comm (F.ofNat 2) (F.neg (F.mul (F.mul (F.ofNat 2) x) (F.ofNat 2)))
                             x (F.neg (F.mul (F.ofNat 2) (F.mul x x)))]
      rw [F.add_assoc (F.add (F.ofNat 2) x),
          F.add_comm (F.mul (F.mul x x) x) (F.mul (F.ofNat 2) (F.mul x x)),
          F.add_assoc (F.neg (F.mul (F.mul (F.ofNat 2) x) (F.ofNat 2))),
          ← F.add_assoc (F.neg (F.mul (F.ofNat 2) (F.mul x x))),
          F.neg_add, F.zero_add]
      -- Now RHS = (2 + x) + (-(4x) + x^3), show x + -(4x) = -(3x)
      have h4x : F.mul (F.mul (F.ofNat 2) x) (F.ofNat 2) = F.add (F.mul (F.ofNat 3) x) x := by
        rw [F.mul_comm (F.ofNat 2) x, F.mul_assoc x, ← F.ofNat_mul 2 2, F.mul_comm x]
        change F.mul (F.add (F.ofNat 3) F.one) x = _
        rw [F.right_distrib, F.one_mul]
      rw [h4x, F.neg_add_distrib, F.add_assoc (F.ofNat 2) x,
          F.add_assoc (F.neg (F.mul (F.ofNat 3) x)) (F.neg x),
          ← F.add_assoc x (F.neg (F.mul (F.ofNat 3) x)),
          F.add_comm x (F.neg (F.mul (F.ofNat 3) x)),
          F.add_assoc (F.neg (F.mul (F.ofNat 3) x)) x,
          ← F.add_assoc x (F.neg x) (F.mul (F.mul x x) x),
          F.add_neg, F.zero_add]
    unfold nsCubic
    rw [← hpoly, F.mul_sub_left (F.inv (F.ofNat 2)) (F.ofNat 2), h2inv]
  · -- Prove (3x - x^3) - 2x = x * (1 - x) * (1 + x), then multiply by inv 2
    have hpoly2 : F.sub (F.sub (F.mul (F.ofNat 3) x) (F.cube x)) (F.mul (F.ofNat 2) x) =
                  F.mul x (F.mul (F.sub F.one x) (F.add F.one x)) := by
      unfold OrderedField.cube OrderedField.sub
      have hdiffsq : F.mul (F.add F.one (F.neg x)) (F.add F.one x) = F.add F.one (F.neg (F.mul x x)) := by
        rw [F.left_distrib, F.right_distrib, F.right_distrib, F.one_mul, F.mul_one,
            F.neg_mul, F.one_mul, F.add_assoc, ← F.add_assoc (F.neg x) x,
            F.neg_add, F.zero_add]
      rw [hdiffsq, F.left_distrib, F.mul_one, F.mul_neg, ← F.mul_assoc]
      rw [h3_eq, F.right_distrib, F.one_mul, F.add_assoc (F.mul (F.ofNat 2) x),
          F.add_comm (F.mul (F.ofNat 2) x), F.add_assoc, F.add_neg, F.add_zero]
    unfold nsCubic
    have hx : x = F.mul (F.inv (F.ofNat 2)) (F.mul (F.ofNat 2) x) := by
      rw [← F.mul_assoc, h2inv, F.one_mul]
    rw [← hpoly2, F.mul_sub_left (F.inv (F.ofNat 2)) _ (F.mul (F.ofNat 2) x), ← hx]

/-- Theorem 29: Exact unit-interval contraction & non-overshoot bound for cubic Newton-Schulz:
    0 <= x <= 1 -> x <= p3(x) <= 1. -/
theorem cubic_ns_unit_interval_bound (F : OrderedField) {x : F.R}
    (hx0 : F.le F.zero x) (hx1 : F.le x F.one) :
    F.le x (nsCubic F x) ∧ F.le (nsCubic F x) F.one := by
  have ⟨hf1, hf2⟩ := cubic_ns_factorizations F x
  have hinv2 : F.le F.zero (F.inv (F.ofNat 2)) := Or.inl (F.inv_pos F.two_pos)
  have h1mx : F.le F.zero (F.sub F.one x) := F.sub_nonneg_of_le hx1
  have h1px : F.le F.zero (F.add F.one x) := F.add_nonneg (Or.inl F.zero_lt_one) hx0
  have h2px : F.le F.zero (F.add (F.ofNat 2) x) := F.add_nonneg (Or.inl F.two_pos) hx0
  constructor
  · apply F.le_of_sub_nonneg
    rw [hf2]
    exact F.mul_nonneg hinv2 (F.mul_nonneg hx0 (F.mul_nonneg h1mx h1px))
  · apply F.le_of_sub_nonneg
    rw [hf1]
    exact F.mul_nonneg hinv2 (F.mul_nonneg (F.sq_nonneg _) h2px)

-- ==========================================================================
-- Part 2: Standard Quintic Newton-Schulz p5(x) = (1/8) * (15x - 10x^3 + 3x^5)
-- ==========================================================================

def nsQuintic (F : OrderedField) (x : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 8))
        (F.add (F.sub (F.mul (F.ofNat 15) x) (F.mul (F.ofNat 10) (F.cube x)))
               (F.mul (F.ofNat 3) (F.pow5 x)))

def nsQuinticDeriv (F : OrderedField) (x : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 8))
        (F.add (F.sub (F.ofNat 15) (F.mul (F.ofNat 30) (F.sq x)))
               (F.mul (F.ofNat 15) (F.pow4 x)))

def nsQuinticDeriv2 (F : OrderedField) (x : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 8))
        (F.sub (F.mul (F.ofNat 60) (F.cube x)) (F.mul (F.ofNat 60) x))

/-- Theorem 30: Standard quintic Newton-Schulz has exact fixed point p5(1) = 1
    with vanishing first and second derivatives p5'(1) = 0, p5''(1) = 0 (cubic order). -/
theorem quintic_ns_fixed_point_and_derivs (F : OrderedField) :
    nsQuintic F F.one = F.one ∧
    nsQuinticDeriv F F.one = F.zero ∧
    nsQuinticDeriv2 F F.one = F.zero := by
  have hsq1 : F.sq F.one = F.one := F.mul_one F.one
  have hcb1 : F.cube F.one = F.one := by unfold OrderedField.cube; rw [F.mul_one, F.mul_one]
  have hp41 : F.pow4 F.one = F.one := by unfold OrderedField.pow4; rw [hsq1, F.mul_one]
  have hp51 : F.pow5 F.one = F.one := by unfold OrderedField.pow5; rw [hp41, F.mul_one]
  refine ⟨?_, ?_, ?_⟩
  · unfold nsQuintic
    rw [F.mul_one, hcb1, F.mul_one, hp51, F.mul_one]
    have h15_10 : F.sub (F.ofNat 15) (F.ofNat 10) = F.ofNat 5 := by
      have hadd : F.ofNat 15 = F.add (F.ofNat 5) (F.ofNat 10) := F.ofNat_add 5 10
      rw [hadd, F.add_sub_cancel]
    rw [h15_10, ← F.ofNat_add 5 3]
    exact F.inv_mul_cancel F.eight_ne_zero
  · unfold nsQuinticDeriv
    rw [hsq1, F.mul_one, hp41, F.mul_one]
    have h30 : F.ofNat 30 = F.add (F.ofNat 15) (F.ofNat 15) := F.ofNat_add 15 15
    unfold OrderedField.sub
    rw [h30, F.neg_add_distrib, ← F.add_assoc, F.add_neg, F.zero_add, F.neg_add, F.mul_zero]
  · unfold nsQuinticDeriv2
    rw [hcb1, F.mul_one, F.sub_self, F.mul_zero]

-- ==========================================================================
-- Part 3: Exact Integer-Cleared Rational Instability & Cancellation Witnesses
-- ==========================================================================

/-- Theorem 31: Standard quintic Newton-Schulz overshoots outside its convergence basin:
    at x = 2, 8 * p5(2) = 15*2 - 10*2^3 + 3*2^5 = 46 > 16 = 8 * 2 (p5(2) = 23/4 = 5.75 > 2). -/
theorem quintic_ns_overshoot_at_two :
    (15 * (2 : Int) - 10 * (2 ^ 3) + 3 * (2 ^ 5) = 46) ∧
    (8 * (2 : Int) < 15 * 2 - 10 * (2 ^ 3) + 3 * (2 ^ 5)) := by
  decide

/-- Scaled integer evaluator for Muon constant quintic p_M(n / 100) * 10000 * 100^5. -/
def muonScaledNum (n : Int) : Int :=
  34445 * n * (100 ^ 4) - 47750 * (n ^ 3) * (100 ^ 2) + 20315 * (n ^ 5)

/-- Scaled identity benchmark n * 10000 * 100^4 for comparing p_M(n/100) against n/100. -/
def muonScaledId (n : Int) : Int :=
  10000 * n * (100 ^ 4)

/-- Theorem 32: Exact rational bracket of the Muon constant NS5 repelling fixed point
    x_+ in (126/100, 127/100) plus explicit overshoot at x = 130/100 = 1.3. -/
theorem muon_ns5_repelling_fixed_point_bracket :
    muonScaledNum 126 < muonScaledId 126 ∧
    muonScaledId 127 < muonScaledNum 127 ∧
    muonScaledId 130 < muonScaledNum 130 := by
  decide

/-- Exact integer-scaled Polar Express step-1 quintic coefficients (scaled by 10^14). -/
def peA1 : Int := 828721201814563
def peB1 : Int := -2359588651909883
def peC1 : Int := 1730038731253093

/-- Theorem 33: Polar Express step-1 exhibits > 24x gross-to-net cancellation at x = 1
    (exceeding 7-bit BF16 mantissa safety) and explosive overshoot at x = 102/100 (+2%). -/
theorem polar_express_step1_cancellation_and_overshoot :
    (peA1 + (-peB1) + peC1 > 24 * (peA1 + peB1 + peC1)) ∧
    (peA1 * 102 * (100 ^ 4) + peB1 * (102 ^ 3) * (100 ^ 2) + peC1 * (102 ^ 5)
      > 100000000000000 * 102 * (100 ^ 4)) := by
  decide

end SleepAblations
