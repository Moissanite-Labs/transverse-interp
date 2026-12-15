-- SPDX-License-Identifier: MIT
-- Exact rank-1 intercept folding C_linear = C_affine + b m^T,
-- Woodbury-Tikhonov filter ceiling sigma / (sigma^2 + lambda) <= 1 / (2 sqrt(lambda)),
-- strict denominator positivity, and lambda=0 pinv unboundedness cliff.
-- Zero Mathlib, zero Classical.choice, zero Quot.sound, zero sorry, zero omega.

import PortalBraid.FieldQ

namespace PortalBraid

/-- Rank-1 folded linear matrix `C_linear = C_affine + b m^T`. -/
def rank1FoldMat (F : OrderedField) (d m : Nat)
    (C_aff : Mat F d m) (b : Vec F d) (mVec : Vec F m) : Mat F d m :=
  fun i j => F.add (C_aff i j) (F.mul (b i) (mVec j))

/-- Theorem 12: Exact rank-1 intercept folding identity:
    whenever `m^T a = 1`, `(C_affine + b m^T) a = C_affine a + b` pointwise. -/
theorem rank1_intercept_fold_identity (F : OrderedField) (d m : Nat)
    (C_aff : Mat F d m) (b : Vec F d) (mVec a : Vec F m)
    (hconst : dot F m mVec a = F.one) :
    ∀ i : Fin d,
      matVec F d m (rank1FoldMat F d m C_aff b mVec) a i =
      F.add (matVec F d m C_aff a i) (b i) := by
  intro i
  unfold matVec rank1FoldMat
  have hdist :
      finSum F m (fun j => F.mul (F.add (C_aff i j) (F.mul (b i) (mVec j))) (a j)) =
      finSum F m (fun j => F.add (F.mul (C_aff i j) (a j)) (F.mul (b i) (F.mul (mVec j) (a j)))) := by
    apply finSum_congr F m
    intro j
    rw [F.right_distrib, F.mul_assoc]
  rw [hdist, finSum_add F m, finSum_smul_left F (b i) m (fun j => F.mul (mVec j) (a j))]
  unfold dot at hconst
  rw [hconst, F.mul_one]

/-- Woodbury-Tikhonov ridge filter `sigma / (sigma^2 + lambda)`. -/
def wtFilter (F : OrderedField) (sigma lam : F.R) : F.R :=
  F.mul sigma (F.inv (F.add (F.sq sigma) lam))

/-- Theorem 13: Strict Woodbury-Tikhonov denominator lower bound:
    for `lambda > 0`, `lambda <= sigma^2 + lambda` and `0 < sigma^2 + lambda`. -/
theorem woodbury_tikhonov_denom_pos (F : OrderedField) (sigma lam : F.R)
    (hlam : F.lt F.zero lam) :
    F.lt F.zero (F.add (F.sq sigma) lam) :=
  F.add_nonneg_pos (F.sq sigma) lam (F.sq_nonneg sigma) hlam

/-- Theorem 14: Exact eigenvalue lower bound `lambda <= sigma^2 + lambda`. -/
theorem woodbury_tikhonov_eigenvalue_lower_bound (F : OrderedField) (sigma lam : F.R) :
    F.le lam (F.add (F.sq sigma) lam) := by
  have h := F.le_add_right F.zero (F.sq sigma) lam (F.sq_nonneg sigma)
  rw [F.zero_add] at h
  exact h

/-- Helper polynomial identity: `(a + b)^2 - 4 a b = (a - b)^2`. -/
theorem sq_add_sub_four_mul (F : OrderedField) (a b : F.R) :
    F.sub (F.sq (F.add a b)) (F.mul F.four (F.mul a b)) = F.sq (F.sub a b) := by
  unfold OrderedField.sq OrderedField.sub
  -- Expand LHS: (a+b)(a+b) + -(4*a*b)
  have hl : F.mul (F.add a b) (F.add a b) =
      F.add (F.add (F.mul a a) (F.mul F.two (F.mul a b))) (F.mul b b) := by
    rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_comm b a, F.mul_two_eq_add]
    rw [F.add_assoc (F.mul a a), ← F.add_assoc (F.mul a b) (F.mul a b) (F.mul b b),
        ← F.add_assoc (F.mul a a)]
  -- Expand RHS: (a + -b)(a + -b) = a^2 + -(2ab) + b^2
  have hr : F.mul (F.add a (F.neg b)) (F.add a (F.neg b)) =
      F.add (F.add (F.mul a a) (F.neg (F.mul F.two (F.mul a b)))) (F.mul b b) := by
    rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_neg, F.neg_mul, F.neg_mul_neg,
        F.mul_comm b a, F.mul_two_eq_add, F.neg_add_distrib]
    rw [F.add_assoc (F.mul a a), ← F.add_assoc (F.neg (F.mul a b)) (F.neg (F.mul a b)) (F.mul b b),
        ← F.add_assoc (F.mul a a)]
  rw [hl, hr]
  have hfour : F.neg (F.mul F.four (F.mul a b)) =
      F.add (F.neg (F.mul F.two (F.mul a b))) (F.neg (F.mul F.two (F.mul a b))) := by
    unfold OrderedField.four
    rw [F.right_distrib, F.neg_add_distrib]
  rw [hfour]
  -- Reassociate to cancel +2ab with -2ab
  rw [F.add_assoc (F.add (F.mul a a) (F.mul F.two (F.mul a b))) (F.mul b b),
      F.add_comm (F.mul b b),
      ← F.add_assoc (F.add (F.mul a a) (F.mul F.two (F.mul a b))),
      F.add_assoc (F.mul a a) (F.mul F.two (F.mul a b)),
      ← F.add_assoc (F.mul F.two (F.mul a b)) (F.neg (F.mul F.two (F.mul a b))),
      F.add_neg, F.zero_add]

/-- Theorem 15: Square-free Woodbury-Tikhonov algebraic ceiling:
    `4 * lambda * sigma^2 <= (sigma^2 + lambda)^2` for all `sigma, lambda`. -/
theorem woodbury_tikhonov_sq_ceiling (F : OrderedField) (sigma lam : F.R) :
    F.le (F.mul F.four (F.mul (F.sq sigma) lam)) (F.sq (F.add (F.sq sigma) lam)) := by
  apply F.le_of_sub_nonneg
  rw [sq_add_sub_four_mul F (F.sq sigma) lam]
  exact F.sq_nonneg (F.sub (F.sq sigma) lam)

/-- Theorem 16: Exact squared norm ceiling on the Woodbury-Tikhonov singular-value filter:
    `(sigma / (sigma^2 + lambda))^2 <= 1 / (4 * lambda)` for every `lambda > 0` and all `sigma`. -/
theorem woodbury_tikhonov_filter_sq_bound (F : OrderedField) (sigma lam : F.R)
    (hlam : F.lt F.zero lam) :
    F.le (F.sq (wtFilter F sigma lam)) (F.inv (F.mul F.four lam)) := by
  have hden_pos : F.lt F.zero (F.add (F.sq sigma) lam) := woodbury_tikhonov_denom_pos F sigma lam hlam
  have hden_ne : F.add (F.sq sigma) lam ≠ F.zero := F.ne_zero_of_pos _ hden_pos
  have hden_sq_pos : F.lt F.zero (F.sq (F.add (F.sq sigma) lam)) := F.sq_pos_of_ne_zero _ hden_ne
  have h4lam_pos : F.lt F.zero (F.mul F.four lam) := F.lt_mul_pos F.four lam F.four_pos hlam
  have h4lam_ne : F.mul F.four lam ≠ F.zero := F.ne_zero_of_pos _ h4lam_pos
  have hscale_pos : F.lt F.zero (F.mul (F.inv (F.sq (F.add (F.sq sigma) lam))) (F.inv (F.mul F.four lam))) :=
    F.lt_mul_pos _ _ (F.inv_pos_of_pos _ hden_sq_pos) (F.inv_pos_of_pos _ h4lam_pos)
  have hraw := woodbury_tikhonov_sq_ceiling F sigma lam
  have hmul := F.mul_le_mul_pos_right _ _ _ hraw hscale_pos
  -- Simplify LHS: (4 * sigma^2 * lam) * (inv(den^2) * inv(4*lam)) = (sigma * inv(den))^2
  have hlhs :
      F.mul (F.mul F.four (F.mul (F.sq sigma) lam))
            (F.mul (F.inv (F.sq (F.add (F.sq sigma) lam))) (F.inv (F.mul F.four lam))) =
      F.sq (wtFilter F sigma lam) := by
    have h4rearr : F.mul F.four (F.mul (F.sq sigma) lam) = F.mul (F.sq sigma) (F.mul F.four lam) := by
      rw [F.mul_comm (F.sq sigma) lam, ← F.mul_assoc F.four lam (F.sq sigma), F.mul_comm]
    rw [h4rearr, F.mul_assoc (F.sq sigma),
        ← F.mul_assoc (F.mul F.four lam) (F.inv (F.sq (F.add (F.sq sigma) lam))),
        F.mul_comm (F.mul F.four lam) (F.inv (F.sq (F.add (F.sq sigma) lam))),
        F.mul_assoc (F.inv (F.sq (F.add (F.sq sigma) lam))),
        F.mul_inv_cancel (F.mul F.four lam) h4lam_ne, F.mul_one]
    -- Show inv(den^2) = inv(den)^2 via cancel
    let den := F.add (F.sq sigma) lam
    have hinv_sq : F.inv (F.sq den) = F.sq (F.inv den) := by
      apply F.mul_cancel_left (F.sq den) _ _ (F.ne_zero_of_pos _ hden_sq_pos)
      rw [F.mul_inv_cancel _ (F.ne_zero_of_pos _ hden_sq_pos)]
      change F.one = F.mul (F.mul den den) (F.mul (F.inv den) (F.inv den))
      rw [F.mul_assoc den, ← F.mul_assoc den (F.inv den),
          F.mul_inv_cancel den hden_ne, F.one_mul, F.mul_inv_cancel den hden_ne]
    change F.mul (F.sq sigma) (F.inv (F.sq den)) = F.sq (F.mul sigma (F.inv den))
    rw [hinv_sq]
    change F.mul (F.mul sigma sigma) (F.mul (F.inv den) (F.inv den)) =
           F.mul (F.mul sigma (F.inv den)) (F.mul sigma (F.inv den))
    rw [F.mul_assoc sigma sigma, ← F.mul_assoc sigma (F.inv den) (F.inv den),
        F.mul_comm (F.mul sigma (F.inv den)) (F.inv den),
        ← F.mul_assoc sigma (F.inv den)]
  -- Simplify RHS: den^2 * (inv(den^2) * inv(4*lam)) = inv(4*lam)
  have hrhs :
      F.mul (F.sq (F.add (F.sq sigma) lam))
            (F.mul (F.inv (F.sq (F.add (F.sq sigma) lam))) (F.inv (F.mul F.four lam))) =
      F.inv (F.mul F.four lam) := by
    rw [← F.mul_assoc, F.mul_inv_cancel _ (F.ne_zero_of_pos _ hden_sq_pos), F.one_mul]
  rw [hlhs, hrhs] at hmul
  exact hmul

/-- Theorem 17: Sharpness of the Woodbury-Tikhonov ceiling at `sigma^2 = lambda`:
    `4 * lambda * sigma^2 = (sigma^2 + lambda)^2` identically. -/
theorem woodbury_tikhonov_exact_peak (F : OrderedField) (sigma lam : F.R)
    (heq : F.sq sigma = lam) :
    F.mul F.four (F.mul (F.sq sigma) lam) = F.sq (F.add (F.sq sigma) lam) := by
  have h := sq_add_sub_four_mul F (F.sq sigma) lam
  rw [heq, F.sub_self] at h
  unfold OrderedField.sq at h
  rw [F.mul_zero] at h
  have h2 := (F.sub_eq_zero_iff _ _).mp h
  rw [heq]
  exact h2.symm

/-- Theorem 18: For every `sigma > 0` and `lambda > 0`, the Woodbury-Tikhonov filter is strictly
    smaller than the unregularized pseudoinverse gain: `sigma / (sigma^2 + lambda) < 1 / sigma`. -/
theorem woodbury_tikhonov_strictly_damps_pinv (F : OrderedField) (sigma lam : F.R)
    (hsigma : F.lt F.zero sigma) (hlam : F.lt F.zero lam) :
    F.lt (wtFilter F sigma lam) (F.inv sigma) := by
  have hden_pos := woodbury_tikhonov_denom_pos F sigma lam hlam
  have hden_ne := F.ne_zero_of_pos _ hden_pos
  have hsig_ne := F.ne_zero_of_pos _ hsigma
  have hlt_num : F.lt (F.sq sigma) (F.add (F.sq sigma) lam) := by
    have h1 := F.lt_add_left (F.sq sigma) F.zero lam hlam
    rw [F.add_zero] at h1
    exact h1
  have hsub_pos : F.lt F.zero (F.sub (F.add (F.sq sigma) lam) (F.sq sigma)) := by
    have h1 := F.lt_add_right (F.sq sigma) (F.add (F.sq sigma) lam) (F.neg (F.sq sigma)) hlt_num
    rw [F.add_neg] at h1
    exact h1
  have hscale_pos : F.lt F.zero (F.mul (F.inv sigma) (F.inv (F.add (F.sq sigma) lam))) :=
    F.lt_mul_pos _ _ (F.inv_pos_of_pos _ hsigma) (F.inv_pos_of_pos _ hden_pos)
  have hprod := F.lt_mul_pos _ _ hsub_pos hscale_pos
  have hsimp :
      F.mul (F.sub (F.add (F.sq sigma) lam) (F.sq sigma))
            (F.mul (F.inv sigma) (F.inv (F.add (F.sq sigma) lam))) =
      F.sub (F.inv sigma) (wtFilter F sigma lam) := by
    let den := F.add (F.sq sigma) lam
    change F.mul (F.add den (F.neg (F.sq sigma))) (F.mul (F.inv sigma) (F.inv den)) =
           F.add (F.inv sigma) (F.neg (F.mul sigma (F.inv den)))
    rw [F.right_distrib, F.neg_mul]
    have ht1 : F.mul den (F.mul (F.inv sigma) (F.inv den)) = F.inv sigma := by
      rw [F.mul_comm (F.inv sigma) (F.inv den), ← F.mul_assoc, F.mul_inv_cancel den hden_ne, F.one_mul]
    have ht2 : F.mul (F.sq sigma) (F.mul (F.inv sigma) (F.inv den)) = F.mul sigma (F.inv den) := by
      change F.mul (F.mul sigma sigma) (F.mul (F.inv sigma) (F.inv den)) = F.mul sigma (F.inv den)
      rw [F.mul_assoc sigma sigma, ← F.mul_assoc sigma (F.inv sigma), F.mul_inv_cancel sigma hsig_ne, F.one_mul]
    rw [ht1, ht2]
  rw [hsimp] at hprod
  exact F.lt_of_sub_pos _ _ hprod

/-- Theorem 19: Unregularized `lambda = 0` pseudoinverse blow-up cliff:
    for ANY target threshold `M > 0`, choosing `sigma = (M + 1)^{-1} > 0` yields `sigma^{-1} > M`. -/
theorem pinv_unbounded_above_any_bound (F : OrderedField) (M : F.R) (hM : F.lt F.zero M) :
    ∃ sigma : F.R, F.lt F.zero sigma ∧ F.lt M (F.inv sigma) := by
  have hM1_pos : F.lt F.zero (F.add M F.one) := F.add_pos_nonneg M F.one hM (Or.inl F.zero_lt_one)
  have hM1_ne : F.add M F.one ≠ F.zero := F.ne_zero_of_pos _ hM1_pos
  have hsig_pos : F.lt F.zero (F.inv (F.add M F.one)) := F.inv_pos_of_pos _ hM1_pos
  have hsig_ne : F.inv (F.add M F.one) ≠ F.zero := F.ne_zero_of_pos _ hsig_pos
  refine ⟨F.inv (F.add M F.one), hsig_pos, ?_⟩
  have hinv_inv : F.inv (F.inv (F.add M F.one)) = F.add M F.one := by
    apply F.mul_cancel_left (F.inv (F.add M F.one)) _ _ hsig_ne
    rw [F.mul_inv_cancel _ hsig_ne, F.inv_mul_cancel _ hM1_ne]
  rw [hinv_inv]
  have hlt := F.lt_add_left M F.zero F.one F.zero_lt_one
  rw [F.add_zero] at hlt
  exact hlt

/-- Theorem 20: Exact scalar Woodbury resolvent identity
    `1 - lambda / (sigma^2 + lambda) = sigma^2 / (sigma^2 + lambda)`. -/
theorem woodbury_scalar_resolvent_identity (F : OrderedField) (sigma lam : F.R)
    (hlam : F.lt F.zero lam) :
    F.sub F.one (F.mul lam (F.inv (F.add (F.sq sigma) lam))) =
    F.mul (F.sq sigma) (F.inv (F.add (F.sq sigma) lam)) := by
  have hden_ne := F.ne_zero_of_pos _ (woodbury_tikhonov_denom_pos F sigma lam hlam)
  apply F.mul_cancel_left (F.add (F.sq sigma) lam) _ _ hden_ne
  unfold OrderedField.sub
  rw [F.left_distrib, F.mul_one, F.mul_neg,
      F.mul_comm lam, ← F.mul_assoc, F.mul_inv_cancel _ hden_ne, F.one_mul]
  rw [F.mul_comm (F.sq sigma), ← F.mul_assoc, F.mul_inv_cancel _ hden_ne, F.one_mul]
  rw [F.add_assoc, F.add_neg, F.add_zero]

end PortalBraid
