-- SPDX-License-Identifier: MIT
-- Zero-homogeneous anchor scale invariance, dual-bank measure balance,
-- orthogonal O(d) preservation, and Cayley SO(d) norm & inner-product preservation.
-- Zero Mathlib, zero Classical.choice, zero Quot.sound, zero sorry, zero omega.

import PortalBraid.FieldQ

namespace PortalBraid

/-- Normalized vector given a pre-computed inverse RMS scalar `invRms`. -/
def rmsNormalize (F : OrderedField) (d : Nat) (invRms : F.R) (h : Vec F d) : Vec F d :=
  vecSmul F d invRms h

/-- Zero-homogeneous anchored recurrence step:
    `s(h) = x0 + rmsX0 * W * rmsNormalize(invRms, h)`. -/
def fernAnchorStep (F : OrderedField) (d : Nat)
    (x0 : Vec F d) (rmsX0 : F.R) (W : Mat F d d)
    (invRmsH : F.R) (h : Vec F d) : Vec F d :=
  vecAdd F d x0 (vecSmul F d rmsX0 (matVec F d d W (rmsNormalize F d invRmsH h)))

/-- Theorem 1: Scaling `h` by any nonzero `alpha` while scaling `invRms` by `alpha^{-1}`
    leaves the normalized vector identically invariant pointwise. -/
theorem rmsNormalize_scale_invariant (F : OrderedField) (d : Nat)
    (alpha invRms : F.R) (halpha : alpha ≠ F.zero) (h : Vec F d) :
    ∀ i : Fin d,
      rmsNormalize F d (F.mul (F.inv alpha) invRms) (vecSmul F d alpha h) i =
      rmsNormalize F d invRms h i := by
  intro i
  unfold rmsNormalize vecSmul
  rw [F.mul_comm (F.inv alpha) invRms, F.mul_assoc invRms (F.inv alpha),
      ← F.mul_assoc (F.inv alpha) alpha (h i), F.inv_mul_cancel alpha halpha, F.one_mul]

/-- Theorem 2: Zero-homogeneous anchor scale invariance `s(alpha * h) = s(h)` pointwise
    for every `alpha > 0` (in fact any `alpha ≠ 0`). -/
theorem fern_zero_homogeneous_anchor_invariant (F : OrderedField) (d : Nat)
    (x0 : Vec F d) (rmsX0 : F.R) (W : Mat F d d)
    (alpha invRmsH : F.R) (halpha : F.lt F.zero alpha) (h : Vec F d) :
    ∀ i : Fin d,
      fernAnchorStep F d x0 rmsX0 W (F.mul (F.inv alpha) invRmsH) (vecSmul F d alpha h) i =
      fernAnchorStep F d x0 rmsX0 W invRmsH h i := by
  have hne : alpha ≠ F.zero := F.ne_zero_of_pos alpha halpha
  intro i
  unfold fernAnchorStep
  dsimp only [vecAdd, matVec]
  change F.add (x0 i)
           (F.mul rmsX0 (finSum F d (fun j => F.mul (W i j)
             (rmsNormalize F d (F.mul (F.inv alpha) invRmsH) (vecSmul F d alpha h) j)))) =
         F.add (x0 i)
           (F.mul rmsX0 (finSum F d (fun j => F.mul (W i j) (rmsNormalize F d invRmsH h j))))
  have hnorm :
      finSum F d (fun j => F.mul (W i j) (rmsNormalize F d (F.mul (F.inv alpha) invRmsH) (vecSmul F d alpha h) j)) =
      finSum F d (fun j => F.mul (W i j) (rmsNormalize F d invRmsH h j)) := by
    apply finSum_congr F d
    intro j
    rw [rmsNormalize_scale_invariant F d alpha invRmsH hne h j]
  rw [hnorm]

/-- Theorem 3: Algebraic dual-bank `-ln 2` measure conservation (`exp(-ln 2) = 1/2`):
    splitting a local unnormalized attention weight `w` across two equal banks with factor `1/2`
    preserves exact local mass `(1/2) w + (1/2) w = w`. -/
theorem dual_bank_half_measure_conservation (F : OrderedField) (w : F.R) :
    F.add (F.mul (F.inv F.two) w) (F.mul (F.inv F.two) w) = w := by
  rw [← F.mul_two_eq_add, ← F.mul_assoc, F.mul_inv_cancel F.two F.two_ne_zero, F.one_mul]

/-- Theorem 4: Omitting the `-ln 2` offset (`factor = 1`) strictly inflates any positive local
    attention weight `w > 0`: `w < w + w`, distorting distant-vs-local softmax balance. -/
theorem dual_bank_unscaled_strictly_inflates (F : OrderedField) (w : F.R) (hw : F.lt F.zero w) :
    F.lt w (F.add w w) := by
  have h := F.lt_add_left w F.zero w hw
  rw [F.add_zero] at h
  exact h

/-- Kronecker delta on `Fin d`. -/
def kronDelta (F : OrderedField) (d : Nat) (j k : Fin d) : F.R :=
  if j = k then F.one else F.zero

private theorem kronDelta_self (F : OrderedField) (d : Nat) (j : Fin d) :
    kronDelta F d j j = F.one := by
  unfold kronDelta
  split
  · rfl
  · next h => exact False.elim (h rfl)

private theorem kronDelta_ne (F : OrderedField) (d : Nat) (j k : Fin d) (h : j ≠ k) :
    kronDelta F d j k = F.zero := by
  unfold kronDelta
  split
  · next heq => exact False.elim (h heq)
  · rfl

/-- Column-orthonormality predicate `W^T W = I` for square matrix `W`. -/
def IsOrthogonal (F : OrderedField) (d : Nat) (W : Mat F d d) : Prop :=
  ∀ j k : Fin d, finSum F d (fun i => F.mul (W i j) (W i k)) = kronDelta F d j k

theorem finSum_kronDelta_right (F : OrderedField) :
    ∀ (d : Nat) (j : Fin d) (y : Vec F d),
      finSum F d (fun k => F.mul (kronDelta F d j k) (y k)) = y j
  | 0, j, _ => Fin.elim0 j
  | n + 1, j, y => by
    change F.add (finSum F n (fun k => F.mul (kronDelta F (n + 1) j k.castSucc) (y k.castSucc)))
                 (F.mul (kronDelta F (n + 1) j (Fin.last n)) (y (Fin.last n))) = y j
    cases fin_cases_last j with
    | inl hlast_j =>
      subst hlast_j
      have hzero : finSum F n (fun k => F.mul (kronDelta F (n + 1) (Fin.last n) k.castSucc) (y k.castSucc)) = F.zero := by
        rw [← finSum_zero F n]
        apply finSum_congr F n
        intro k
        have hne : Fin.last n ≠ k.castSucc := by
          intro heq
          have hv := congrArg Fin.val heq
          exact Nat.ne_of_gt k.isLt hv
        rw [kronDelta_ne F (n + 1) _ _ hne, F.zero_mul]
      rw [hzero, F.zero_add, kronDelta_self, F.one_mul]
    | inr hcast_j =>
      rcases hcast_j with ⟨j0, rfl⟩
      have hlast : F.mul (kronDelta F (n + 1) j0.castSucc (Fin.last n)) (y (Fin.last n)) = F.zero := by
        have hne : j0.castSucc ≠ Fin.last n := by
          intro heq
          have hv := congrArg Fin.val heq
          exact Nat.ne_of_lt j0.isLt hv
        rw [kronDelta_ne F (n + 1) _ _ hne, F.zero_mul]
      rw [hlast, F.add_zero]
      have hstep :
          finSum F n (fun k => F.mul (kronDelta F (n + 1) j0.castSucc k.castSucc) (y k.castSucc)) =
          finSum F n (fun k => F.mul (kronDelta F n j0 k) (y k.castSucc)) := by
        apply finSum_congr F n
        intro k
        by_cases hjk : j0 = k
        · subst hjk
          rw [kronDelta_self, kronDelta_self]
        · have hne : j0.castSucc ≠ k.castSucc := by
            intro hc
            apply hjk
            exact Fin.ext (congrArg (fun x : Fin (n + 1) => x.val) hc)
          rw [kronDelta_ne F (n + 1) _ _ hne, kronDelta_ne F n _ _ hjk]
      rw [hstep]
      exact finSum_kronDelta_right F n j0 (fun k => y k.castSucc)

/-- Theorem 5: Every orthogonal matrix `W` (`W^T W = I`) preserves inner products identically. -/
theorem orth_preserves_dot (F : OrderedField) (d : Nat) (W : Mat F d d)
    (hW : IsOrthogonal F d W) (x y : Vec F d) :
    dot F d (matVec F d d W x) (matVec F d d W y) = dot F d x y := by
  unfold dot matVec
  have h1 :
      finSum F d (fun i => F.mul (finSum F d (fun j => F.mul (W i j) (x j)))
                                  (finSum F d (fun k => F.mul (W i k) (y k)))) =
      finSum F d (fun i => finSum F d (fun j => finSum F d (fun k =>
        F.mul (F.mul (W i j) (W i k)) (F.mul (x j) (y k))))) := by
    apply finSum_congr F d
    intro i
    rw [← finSum_smul_right F (finSum F d (fun k => F.mul (W i k) (y k))) d]
    apply finSum_congr F d
    intro j
    rw [← finSum_smul_left F (F.mul (W i j) (x j)) d]
    apply finSum_congr F d
    intro k
    rw [F.mul_assoc (W i j) (x j), ← F.mul_assoc (x j) (W i k) (y k),
        F.mul_comm (x j) (W i k), F.mul_assoc (W i k) (x j) (y k),
        ← F.mul_assoc (W i j) (W i k)]
  rw [h1]
  rw [finSum_swap F d d (fun i j => finSum F d (fun k => F.mul (F.mul (W i j) (W i k)) (F.mul (x j) (y k))))]
  apply finSum_congr F d
  intro j
  rw [finSum_swap F d d (fun i k => F.mul (F.mul (W i j) (W i k)) (F.mul (x j) (y k)))]
  have h2 :
      finSum F d (fun k => finSum F d (fun i => F.mul (F.mul (W i j) (W i k)) (F.mul (x j) (y k)))) =
      finSum F d (fun k => F.mul (kronDelta F d j k) (F.mul (x j) (y k))) := by
    apply finSum_congr F d
    intro k
    rw [finSum_smul_right F (F.mul (x j) (y k)) d (fun i => F.mul (W i j) (W i k)), hW j k]
  rw [h2]
  have h3 :
      finSum F d (fun k => F.mul (kronDelta F d j k) (F.mul (x j) (y k))) =
      F.mul (x j) (finSum F d (fun k => F.mul (kronDelta F d j k) (y k))) := by
    rw [← finSum_smul_left F (x j) d]
    apply finSum_congr F d
    intro k
    rw [← F.mul_assoc, F.mul_comm (kronDelta F d j k) (x j), F.mul_assoc]
  rw [h3, finSum_kronDelta_right F d j y]

/-- Theorem 6: Orthogonal matrices preserve squared Euclidean norm `||W x||^2 = ||x||^2`. -/
theorem orth_preserves_normSq (F : OrderedField) (d : Nat) (W : Mat F d d)
    (hW : IsOrthogonal F d W) (x : Vec F d) :
    normSq F d (matVec F d d W x) = normSq F d x :=
  orth_preserves_dot F d W hW x x

/-- Iterated matrix application `W^T x` for unroll depth `T`. -/
def iterMatVec (F : OrderedField) (d : Nat) (W : Mat F d d) : Nat → Vec F d → Vec F d
  | 0, x => x
  | t + 1, x => matVec F d d W (iterMatVec F d W t x)

/-- Theorem 7: Arbitrary-depth orthogonal unrolling preserves squared norm for every `T : Nat`. -/
theorem orth_iterated_normSq (F : OrderedField) (d : Nat) (W : Mat F d d)
    (hW : IsOrthogonal F d W) (x : Vec F d) :
    ∀ T : Nat, normSq F d (iterMatVec F d W T x) = normSq F d x
  | 0 => rfl
  | t + 1 => by
    unfold iterMatVec
    rw [orth_preserves_normSq F d W hW, orth_iterated_normSq F d W hW x t]

/-- Skew-symmetry predicate `A^T = -A`. -/
def IsSkew (F : OrderedField) (d : Nat) (A : Mat F d d) : Prop :=
  ∀ i j : Fin d, A j i = F.neg (A i j)

/-- Theorem 8: Every skew-symmetric matrix has identically zero quadratic form `x^T A x = 0`. -/
theorem skew_quadratic_form_zero (F : OrderedField) (d : Nat) (A : Mat F d d)
    (hA : IsSkew F d A) (x : Vec F d) :
    dot F d x (matVec F d d A x) = F.zero := by
  have hneg : dot F d x (matVec F d d A x) = F.neg (dot F d x (matVec F d d A x)) := by
    unfold dot matVec
    have h1 :
        finSum F d (fun i => F.mul (x i) (finSum F d (fun j => F.mul (A i j) (x j)))) =
        finSum F d (fun i => finSum F d (fun j => F.mul (x i) (F.mul (A i j) (x j)))) :=
      finSum_congr F d _ _ (fun i => (finSum_smul_left F (x i) d _).symm)
    rw [h1]
    apply Eq.trans (finSum_swap F d d (fun i j => F.mul (x i) (F.mul (A i j) (x j))))
    rw [← finSum_neg F d]
    apply finSum_congr F d
    intro j
    rw [← finSum_neg F d]
    apply finSum_congr F d
    intro i
    have hterm : F.mul (x i) (F.mul (A i j) (x j)) = F.neg (F.mul (x j) (F.mul (A j i) (x i))) := by
      rw [hA j i, F.neg_mul, F.mul_neg]
      apply congrArg F.neg
      rw [← F.mul_assoc, F.mul_comm (x i) (A j i), F.mul_assoc, F.mul_comm (x i) (x j),
          ← F.mul_assoc, F.mul_comm (A j i) (x j), F.mul_assoc]
    exact hterm
  have hadd : F.add (dot F d x (matVec F d d A x)) (dot F d x (matVec F d d A x)) = F.zero :=
    Eq.trans (congrArg (F.add (dot F d x (matVec F d d A x))) hneg) (F.add_neg _)
  rw [← F.mul_two_eq_add] at hadd
  have h0 := F.mul_eq_zero_imp F.two (dot F d x (matVec F d d A x)) hadd
  cases h0 with
  | inl htwo => exact False.elim (F.two_ne_zero htwo)
  | inr hz => exact hz

/-- Theorem 9: Cayley transform norm preservation in arbitrary dimension `d`:
    for any skew-symmetric `A` (`A^T = -A`) and any `y`, the implicit Cayley pair
    `x = (I + A) y` and `z = (I - A) y` (representing `z = (I - A)(I + A)^{-1} x`)
    satisfies `||(I - A) y||^2 = ||(I + A) y||^2 = ||y||^2 + ||A y||^2`. -/
theorem cayley_normSq_preservation (F : OrderedField) (d : Nat) (A : Mat F d d)
    (hA : IsSkew F d A) (y : Vec F d) :
    normSq F d (vecSub F d y (matVec F d d A y)) =
    normSq F d (vecAdd F d y (matVec F d d A y)) := by
  rw [normSq_sub, normSq_add, skew_quadratic_form_zero F d A hA y,
      F.mul_zero, F.sub_zero, F.add_zero]

/-- Theorem 10: Cayley inner-product preservation for arbitrary skew-symmetric `A`:
    `<(I - A) y1, (I - A) y2> = <(I + A) y1, (I + A) y2>`. -/
theorem cayley_dot_preservation (F : OrderedField) (d : Nat) (A : Mat F d d)
    (hA : IsSkew F d A) (y1 y2 : Vec F d) :
    dot F d (vecSub F d y1 (matVec F d d A y1)) (vecSub F d y2 (matVec F d d A y2)) =
    dot F d (vecAdd F d y1 (matVec F d d A y1)) (vecAdd F d y2 (matVec F d d A y2)) := by
  have hcross : F.add (dot F d y1 (matVec F d d A y2)) (dot F d (matVec F d d A y1) y2) = F.zero := by
    have hskew_bi : dot F d (matVec F d d A y1) y2 = F.neg (dot F d y1 (matVec F d d A y2)) := by
      unfold dot matVec
      have hl :
          finSum F d (fun i => F.mul (finSum F d (fun j => F.mul (A i j) (y1 j))) (y2 i)) =
          finSum F d (fun i => finSum F d (fun j => F.mul (F.mul (A i j) (y1 j)) (y2 i))) :=
        finSum_congr F d _ _ (fun i => (finSum_smul_right F (y2 i) d _).symm)
      have hr :
          finSum F d (fun j => F.mul (y1 j) (finSum F d (fun i => F.mul (A j i) (y2 i)))) =
          finSum F d (fun j => finSum F d (fun i => F.mul (y1 j) (F.mul (A j i) (y2 i)))) :=
        finSum_congr F d _ _ (fun j => (finSum_smul_left F (y1 j) d _).symm)
      rw [hl, hr, finSum_swap F d d, ← finSum_neg F d]
      apply finSum_congr F d
      intro j
      rw [← finSum_neg F d]
      apply finSum_congr F d
      intro i
      rw [hA j i, F.neg_mul, F.neg_mul]
      apply congrArg F.neg
      rw [F.mul_comm (A j i) (y1 j), F.mul_assoc]
    rw [hskew_bi, F.add_neg]
  rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_add_left, dot_add_right, dot_add_right]
  unfold OrderedField.sub
  rw [F.neg_add_distrib, F.neg_neg]
  have hmid_neg :
      F.add (F.neg (dot F d y1 (matVec F d d A y2))) (F.neg (dot F d (matVec F d d A y1) y2)) = F.zero := by
    rw [← F.neg_add_distrib, hcross, F.neg_zero]
  rw [F.add_assoc (dot F d y1 y2), ← F.add_assoc (F.neg (dot F d y1 (matVec F d d A y2))),
      hmid_neg, F.zero_add]
  rw [F.add_assoc (dot F d y1 y2), ← F.add_assoc (dot F d y1 (matVec F d d A y2)),
      hcross, F.zero_add]

/-- Theorem 11: Non-singularity (injectivity) of `I + A` for any skew-symmetric `A`:
    `(I + A) y = 0 -> y = 0` pointwise, guaranteeing the Cayley inverse `(I + A)^{-1}` exists. -/
theorem cayley_one_plus_skew_injective (F : OrderedField) (d : Nat) (A : Mat F d d)
    (hA : IsSkew F d A) (y : Vec F d)
    (hzero : ∀ i : Fin d, vecAdd F d y (matVec F d d A y) i = F.zero) :
    ∀ i : Fin d, y i = F.zero := by
  have hns : normSq F d (vecAdd F d y (matVec F d d A y)) = F.zero := by
    unfold normSq dot
    rw [← finSum_zero F d]
    apply finSum_congr F d
    intro i
    rw [hzero i, F.mul_zero]
  rw [normSq_add, skew_quadratic_form_zero F d A hA y, F.mul_zero, F.add_zero] at hns
  have hsplit := F.add_eq_zero_of_nonneg (normSq F d y) (normSq F d (matVec F d d A y))
    (normSq_nonneg F d y) (normSq_nonneg F d (matVec F d d A y)) hns
  exact normSq_eq_zero_imp F d y hsplit.1

end PortalBraid
