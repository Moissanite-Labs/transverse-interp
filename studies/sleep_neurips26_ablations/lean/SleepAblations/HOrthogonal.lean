-- SPDX-License-Identifier: MIT
-- Arm 1 Formal Verification: Anisotropic Curvature H-Orthogonal Consolidation,
-- Isotropic kappa = 1 Coincidence, Strict Curvature Separation, and Closed-Form
-- Rank-1 Woodbury-Tikhonov Resolvent Identity (Pure-Init Lean 4, 0 axioms).

import SleepAblations.Algebra

namespace SleepAblations

/-- 2D anisotropic Hessian H = diag(k, 1). -/
def matH (F : OrderedField) (k : F.R) : Mat2 F :=
  ⟨k, F.zero, F.zero, F.one⟩

/-- Retained task constraint direction c = (1, 1). -/
def vecC (F : OrderedField) : Vec2 F :=
  ⟨F.one, F.one⟩

/-- Bulk new-task gradient g = (0, 1). -/
def vecG (F : OrderedField) : Vec2 F :=
  ⟨F.zero, F.one⟩

/-- Gain-matched unweighted Euclidean OGD update Delta_Euc = (1, -1). -/
def deltaEuc (F : OrderedField) : Vec2 F :=
  ⟨F.one, F.neg F.one⟩

/-- Gain-matched H-orthogonal REM update Delta_REM(k) = (k^{-1}, -1). -/
def deltaRem (F : OrderedField) (k : F.R) : Vec2 F :=
  ⟨F.inv k, F.neg F.one⟩

/-- Quadratic retention loss L(Delta; k) = (1/2) * Delta^T H(k) Delta. -/
def retLoss (F : OrderedField) (k : F.R) (d : Vec2 F) : F.R :=
  F.mul (F.inv (F.ofNat 2)) (dot2 d (matVec2 (matH F k) d))

/-- Rank-1 outer product u u^T in 2D. -/
def outer2 {F : OrderedField} (u : Vec2 F) : Mat2 F :=
  ⟨F.mul u.x1 u.x1, F.mul u.x1 u.x2, F.mul u.x2 u.x1, F.mul u.x2 u.x2⟩

/-- Scalar multiplication of a 2x2 matrix. -/
def matScale2 {F : OrderedField} (s : F.R) (M : Mat2 F) : Mat2 F :=
  ⟨F.mul s M.a11, F.mul s M.a12, F.mul s M.a21, F.mul s M.a22⟩

/-- 2x2 matrix subtraction A - B. -/
def matSub2 {F : OrderedField} (A B : Mat2 F) : Mat2 F :=
  ⟨F.sub A.a11 B.a11, F.sub A.a12 B.a12, F.sub A.a21 B.a21, F.sub A.a22 B.a22⟩

/-- Theorem 8: Unweighted Euclidean OGD satisfies exact Euclidean orthogonality c^T Delta_Euc = 0. -/
theorem euc_orth_vanishes (F : OrderedField) :
    dot2 (vecC F) (deltaEuc F) = F.zero := by
  unfold dot2 vecC deltaEuc
  rw [F.one_mul, F.one_mul, F.add_neg]

/-- Theorem 9: Euclidean OGD suffers exact curvature-weighted leakage c^T H Delta_Euc = k - 1. -/
theorem euc_h_orth_leakage (F : OrderedField) (k : F.R) :
    dot2 (vecC F) (matVec2 (matH F k) (deltaEuc F)) = F.sub k F.one := by
  unfold dot2 vecC matVec2 matH deltaEuc OrderedField.sub
  rw [F.mul_one, F.zero_mul, F.add_zero, F.one_mul, F.zero_mul, F.zero_add, F.one_mul, F.one_mul]

/-- Theorem 10: H-orthogonal REM update satisfies exact curvature orthogonality c^T H Delta_REM = 0. -/
theorem rem_h_orth_vanishes (F : OrderedField) {k : F.R} (hk : k ≠ F.zero) :
    dot2 (vecC F) (matVec2 (matH F k) (deltaRem F k)) = F.zero := by
  unfold dot2 vecC matVec2 matH deltaRem
  rw [F.mul_inv_cancel k hk, F.zero_mul, F.add_zero, F.one_mul,
      F.zero_mul, F.zero_add, F.one_mul, F.one_mul, F.add_neg]

/-- Theorem 11: Both updates achieve identical unit first-order new-task progress (-g^T Delta = 1). -/
theorem anisotropic_gain_matched (F : OrderedField) (k : F.R) :
    F.neg (dot2 (vecG F) (deltaEuc F)) = F.one ∧
    F.neg (dot2 (vecG F) (deltaRem F k)) = F.one := by
  constructor
  · unfold dot2 vecG deltaEuc
    rw [F.zero_mul, F.zero_add, F.one_mul, F.neg_neg]
  · unfold dot2 vecG deltaRem
    rw [F.zero_mul, F.zero_add, F.one_mul, F.neg_neg]

/-- Closed-form retention loss of Euclidean OGD: (1/2) * (k + 1). -/
theorem retLoss_euc_closed (F : OrderedField) (k : F.R) :
    retLoss F k (deltaEuc F) = F.mul (F.inv (F.ofNat 2)) (F.add k F.one) := by
  unfold retLoss dot2 matVec2 matH deltaEuc
  rw [F.mul_one, F.zero_mul, F.add_zero, F.one_mul,
      F.zero_mul, F.zero_add, F.one_mul, F.neg_mul_neg, F.one_mul]

/-- Closed-form retention loss of H-orthogonal REM: (1/2) * (k^{-1} + 1). -/
theorem retLoss_rem_closed (F : OrderedField) {k : F.R} (hk : k ≠ F.zero) :
    retLoss F k (deltaRem F k) = F.mul (F.inv (F.ofNat 2)) (F.add (F.inv k) F.one) := by
  unfold retLoss dot2 matVec2 matH deltaRem
  rw [F.mul_inv_cancel k hk, F.zero_mul, F.add_zero, F.mul_one,
      F.zero_mul, F.zero_add, F.one_mul, F.neg_mul_neg, F.one_mul]

/-- Theorem 12: Exact isotropic boundary coincidence at kappa = 1. -/
theorem isotropic_kappa_one_coincidence (F : OrderedField) :
    deltaRem F F.one = deltaEuc F ∧
    retLoss F F.one (deltaEuc F) = retLoss F F.one (deltaRem F F.one) := by
  have hvec : deltaRem F F.one = deltaEuc F := by
    unfold deltaRem deltaEuc
    rw [F.inv_one]
  exact ⟨hvec, by rw [hvec]⟩

/-- Theorem 13: Exact closed-form retention-loss separation ratio L_Euc(k) = k * L_REM(k). -/
theorem anisotropic_retention_ratio_exact (F : OrderedField) {k : F.R} (hk : k ≠ F.zero) :
    retLoss F k (deltaEuc F) = F.mul k (retLoss F k (deltaRem F k)) := by
  rw [retLoss_euc_closed, retLoss_rem_closed F hk]
  rw [← F.mul_assoc, F.mul_comm k (F.inv (F.ofNat 2)), F.mul_assoc]
  rw [F.left_distrib k (F.inv k) F.one, F.mul_inv_cancel k hk, F.mul_one, F.add_comm F.one k]

/-- Theorem 14: Strict retention-loss dominance for every anisotropic curvature k > 1. -/
theorem anisotropic_retention_strict_gap (F : OrderedField) {k : F.R} (hk : F.lt F.one k) :
    F.lt (retLoss F k (deltaRem F k)) (retLoss F k (deltaEuc F)) := by
  have hk_pos : F.lt F.zero k := F.lt_trans F.zero F.one k F.zero_lt_one hk
  have hk_ne : k ≠ F.zero := F.ne_zero_of_pos hk_pos
  rw [retLoss_euc_closed, retLoss_rem_closed F hk_ne]
  apply F.lt_of_sub_pos
  rw [← F.mul_sub_left]
  have hdiff : F.sub (F.add k F.one) (F.add (F.inv k) F.one) = F.sub k (F.inv k) := by
    unfold OrderedField.sub
    rw [F.neg_add_distrib, F.add_add_add_comm k F.one (F.neg (F.inv k)) (F.neg F.one),
        F.add_neg, F.add_zero]
  rw [hdiff]
  -- Factor k - k^{-1} = k^{-1} * ((k - 1) * (k + 1))
  have hfac : F.sub k (F.inv k) =
      F.mul (F.inv k) (F.mul (F.sub k F.one) (F.add k F.one)) := by
    unfold OrderedField.sub
    have hdiffsq : F.mul (F.add k (F.neg F.one)) (F.add k F.one) = F.add (F.mul k k) (F.neg F.one) := by
      simp only [F.left_distrib, F.right_distrib, F.mul_one, F.one_mul, F.neg_mul]
      rw [F.add_assoc, ← F.add_assoc (F.neg k) k (F.neg F.one), F.neg_add, F.zero_add]
    rw [hdiffsq, F.left_distrib, ← F.mul_assoc, F.inv_mul_cancel hk_ne,
        F.one_mul, F.mul_neg, F.mul_one]
  rw [hfac]
  have hinv2_pos : F.lt F.zero (F.inv (F.ofNat 2)) := F.inv_pos F.two_pos
  have hinvk_pos : F.lt F.zero (F.inv k) := F.inv_pos hk_pos
  have hkm1_pos : F.lt F.zero (F.sub k F.one) := F.sub_pos_of_lt hk
  have hkp1_pos : F.lt F.zero (F.add k F.one) := F.add_pos hk_pos F.zero_lt_one
  exact F.lt_mul_pos _ _ hinv2_pos (F.lt_mul_pos _ _ hinvk_pos (F.lt_mul_pos _ _ hkm1_pos hkp1_pos))

/-- Helper: outer product u u^T is idempotent whenever u^T u = 1. -/
theorem outer2_idempotent {F : OrderedField} (u : Vec2 F) (hu : dot2 u u = F.one) :
    matMul2 (outer2 u) (outer2 u) = outer2 u := by
  unfold matMul2 outer2
  unfold dot2 at hu
  have hcomp : ∀ a b : F.R,
      F.add (F.mul (F.mul a u.x1) (F.mul u.x1 b)) (F.mul (F.mul a u.x2) (F.mul u.x2 b)) =
      F.mul a b := by
    intro a b
    have t1 : F.mul (F.mul a u.x1) (F.mul u.x1 b) = F.mul (F.mul a b) (F.mul u.x1 u.x1) := by
      rw [F.mul_assoc, ← F.mul_assoc u.x1 u.x1 b, F.mul_comm (F.mul u.x1 u.x1) b, ← F.mul_assoc]
    have t2 : F.mul (F.mul a u.x2) (F.mul u.x2 b) = F.mul (F.mul a b) (F.mul u.x2 u.x2) := by
      rw [F.mul_assoc, ← F.mul_assoc u.x2 u.x2 b, F.mul_comm (F.mul u.x2 u.x2) b, ← F.mul_assoc]
    rw [t1, t2, ← F.left_distrib, hu, F.mul_one]
  rw [hcomp u.x1 u.x1, hcomp u.x1 u.x2, hcomp u.x2 u.x1, hcomp u.x2 u.x2]

/-- Helper: scalar expansion of (a I + b U)(c I - d U) when U^2 = U. -/
theorem linear_comb_outer2_mul {F : OrderedField} (u : Vec2 F) (hu : dot2 u u = F.one)
    (a b c d : F.R) (hcancel : F.sub (F.mul b c) (F.mul (F.add a b) d) = F.zero)
    (hac : F.mul a c = F.one) :
    matMul2 (matAdd2 (matScale2 a (matI2 F)) (matScale2 b (outer2 u)))
            (matSub2 (matScale2 c (matI2 F)) (matScale2 d (outer2 u))) = matI2 F := by
  have hidem := outer2_idempotent u hu
  unfold dot2 at hu
  unfold matMul2 matAdd2 matSub2 matScale2 matI2 outer2
  -- Expand each scalar entry and collapse using hu and hcancel
  have hdiag : ∀ p q : F.R, F.add (F.mul p p) (F.mul q q) = F.one →
      F.add (F.mul (F.add (F.mul a F.one) (F.mul b (F.mul p p)))
                   (F.sub (F.mul c F.one) (F.mul d (F.mul p p))))
            (F.mul (F.add (F.mul a F.zero) (F.mul b (F.mul p q)))
                   (F.sub (F.mul c F.zero) (F.mul d (F.mul q p)))) = F.one := by
    intro p q hpq
    simp only [F.mul_one, F.mul_zero, F.zero_add, F.zero_sub]
    rw [F.mul_sub_left, F.right_distrib, F.right_distrib, F.mul_neg]
    rw [F.mul_comm (F.mul b (F.mul p p)) c]
    have hpp : F.mul (F.mul b (F.mul p p)) (F.mul d (F.mul p p)) =
               F.mul (F.mul (F.mul b d) (F.mul p p)) (F.mul p p) := by
      rw [F.mul_mul_mul_comm, ← F.mul_assoc]
    have hpq2 : F.mul (F.mul b (F.mul p q)) (F.mul d (F.mul q p)) =
                F.mul (F.mul (F.mul b d) (F.mul p p)) (F.mul q q) := by
      have hqp : F.mul (F.mul p q) (F.mul q p) = F.mul (F.mul p p) (F.mul q q) := by
        rw [F.mul_comm q p, F.mul_mul_mul_comm]
      rw [F.mul_mul_mul_comm, hqp, ← F.mul_assoc]
    have had : F.mul a (F.mul d (F.mul p p)) = F.mul (F.mul a d) (F.mul p p) := by
      rw [F.mul_assoc]
    have hbc : F.mul c (F.mul b (F.mul p p)) = F.mul (F.mul b c) (F.mul p p) := by
      rw [F.mul_comm c, F.mul_assoc b, F.mul_comm (F.mul p p) c, ← F.mul_assoc b c]
    rw [hpp, hpq2, had, hbc, hac]
    unfold OrderedField.sub at *
    rw [F.neg_add_distrib]
    simp only [F.add_assoc]
    have hbd_sum : F.add (F.neg (F.mul (F.mul (F.mul b d) (F.mul p p)) (F.mul p p)))
                         (F.neg (F.mul (F.mul (F.mul b d) (F.mul p p)) (F.mul q q)))
                   = F.neg (F.mul (F.mul b d) (F.mul p p)) := by
      rw [← F.neg_add_distrib, ← F.left_distrib, hpq, F.mul_one]
    rw [hbd_sum]
    have hcomb : F.add (F.mul (F.mul b c) (F.mul p p))
                       (F.add (F.neg (F.mul (F.mul a d) (F.mul p p)))
                              (F.neg (F.mul (F.mul b d) (F.mul p p))))
                 = F.mul (F.add (F.mul b c) (F.neg (F.mul (F.add a b) d))) (F.mul p p) := by
      rw [F.right_distrib, F.neg_mul, F.right_distrib, F.right_distrib, F.neg_add_distrib]
    rw [hcomb, hcancel, F.zero_mul, F.add_zero]
  have hoff : ∀ p q : F.R, F.add (F.mul p p) (F.mul q q) = F.one →
      F.add (F.mul (F.add (F.mul a F.one) (F.mul b (F.mul p p)))
                   (F.sub (F.mul c F.zero) (F.mul d (F.mul p q))))
            (F.mul (F.add (F.mul a F.zero) (F.mul b (F.mul p q)))
                   (F.sub (F.mul c F.one) (F.mul d (F.mul q q)))) = F.zero := by
    intro p q hpq
    simp only [F.mul_one, F.mul_zero, F.zero_add, F.zero_sub]
    rw [F.right_distrib, F.mul_neg, F.mul_neg, F.mul_sub_left]
    have had : F.mul a (F.mul d (F.mul p q)) = F.mul (F.mul a d) (F.mul p q) := by
      rw [F.mul_assoc]
    have hbc : F.mul (F.mul b (F.mul p q)) c = F.mul (F.mul b c) (F.mul p q) := by
      rw [F.mul_assoc, F.mul_comm (F.mul p q) c, ← F.mul_assoc]
    have hpp : F.mul (F.mul b (F.mul p p)) (F.mul d (F.mul p q)) =
               F.mul (F.mul (F.mul b d) (F.mul p q)) (F.mul p p) := by
      rw [F.mul_mul_mul_comm, F.mul_comm (F.mul p p) (F.mul p q), ← F.mul_assoc]
    have hqq : F.mul (F.mul b (F.mul p q)) (F.mul d (F.mul q q)) =
               F.mul (F.mul (F.mul b d) (F.mul p q)) (F.mul q q) := by
      rw [F.mul_mul_mul_comm, ← F.mul_assoc]
    rw [had, hbc, hpp, hqq]
    unfold OrderedField.sub at *
    rw [F.add_add_add_comm, F.add_comm (F.neg (F.mul (F.mul a d) (F.mul p q))) (F.mul (F.mul b c) (F.mul p q))]
    have hbd_sum : F.add (F.neg (F.mul (F.mul (F.mul b d) (F.mul p q)) (F.mul p p)))
                         (F.neg (F.mul (F.mul (F.mul b d) (F.mul p q)) (F.mul q q)))
                   = F.neg (F.mul (F.mul b d) (F.mul p q)) := by
      rw [← F.neg_add_distrib, ← F.left_distrib, hpq, F.mul_one]
    rw [hbd_sum, F.add_assoc]
    have hcomb : F.add (F.mul (F.mul b c) (F.mul p q))
                       (F.add (F.neg (F.mul (F.mul a d) (F.mul p q)))
                              (F.neg (F.mul (F.mul b d) (F.mul p q))))
                 = F.mul (F.add (F.mul b c) (F.neg (F.mul (F.add a b) d))) (F.mul p q) := by
      rw [F.right_distrib, F.neg_mul, F.right_distrib, F.right_distrib, F.neg_add_distrib]
    rw [hcomb, hcancel, F.zero_mul]
  have hu' : F.add (F.mul u.x2 u.x2) (F.mul u.x1 u.x1) = F.one := by
    rw [F.add_comm]; exact hu
  have h11 := hdiag u.x1 u.x2 hu
  have h22 := hdiag u.x2 u.x1 hu'
  have h12 := hoff u.x1 u.x2 hu
  have h21 := hoff u.x2 u.x1 hu'
  -- Match (2,1) and (2,2) term order
  rw [F.add_comm (F.mul (F.add (F.mul a F.zero) (F.mul b (F.mul u.x2 u.x1))) (F.sub (F.mul c F.one) (F.mul d (F.mul u.x1 u.x1))))]
  rw [F.add_comm (F.mul (F.add (F.mul a F.zero) (F.mul b (F.mul u.x2 u.x1))) (F.sub (F.mul c F.zero) (F.mul d (F.mul u.x1 u.x2))))]
  rw [h11, h12, h21, h22]

/-- Theorem 15: Exact closed-form rank-1 Woodbury-Tikhonov resolvent inverse in 2D:
    (mu I + delta u u^T) * (mu^{-1} I - delta/(mu*(mu+delta)) u u^T) = I_2. -/
theorem woodbury_rank1_2d_exact {F : OrderedField} (u : Vec2 F) (hu : dot2 u u = F.one)
    (mu delta : F.R) (hmu : mu ≠ F.zero) (hmd : F.add mu delta ≠ F.zero) :
    matMul2 (matAdd2 (matScale2 mu (matI2 F)) (matScale2 delta (outer2 u)))
            (matSub2 (matScale2 (F.inv mu) (matI2 F))
                     (matScale2 (F.mul delta (F.mul (F.inv mu) (F.inv (F.add mu delta)))) (outer2 u)))
    = matI2 F := by
  apply linear_comb_outer2_mul u hu
  · -- (delta * mu^{-1}) - (mu + delta) * (delta * (mu^{-1} * (mu + delta)^{-1})) = 0
    have h1 : F.mul (F.add mu delta) (F.mul delta (F.mul (F.inv mu) (F.inv (F.add mu delta)))) =
              F.mul delta (F.inv mu) := by
      rw [← F.mul_assoc (F.add mu delta) delta, F.mul_comm (F.add mu delta) delta,
          F.mul_assoc delta (F.add mu delta), ← F.mul_assoc (F.add mu delta) (F.inv mu),
          F.mul_comm (F.add mu delta) (F.inv mu), F.mul_assoc (F.inv mu) (F.add mu delta),
          F.mul_inv_cancel (F.add mu delta) hmd, F.mul_one]
    rw [h1, F.sub_self]
  · exact F.mul_inv_cancel mu hmu

end SleepAblations
