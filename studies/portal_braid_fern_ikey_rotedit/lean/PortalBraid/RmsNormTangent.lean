-- SPDX-License-Identifier: MIT
-- Post-MLP RMSNorm tangent-space projector P_u(v) = ||u||^2 v - <u, v> u:
-- radial annihilation, tangent invariance, orthogonality, idempotence, symmetry,
-- exact pre-inversion recovery, and Pythagorean norm-squared decomposition.
-- Zero Mathlib, zero Classical.choice, zero Quot.sound, zero sorry, zero omega.

import PortalBraid.FieldQ

namespace PortalBraid

/-- Denominator-free RMSNorm tangent projector `P_u(v)_i = ||u||^2 v_i - <u, v> u_i`. -/
def tangentProj (F : OrderedField) (d : Nat) (u v : Vec F d) : Vec F d :=
  fun i => F.sub (F.mul (normSq F d u) (v i)) (F.mul (dot F d u v) (u i))

/-- Normalized RMSNorm Fréchet Jacobian action
    `J_u(du)_i = invRms * (du_i - (<u, du> / ||u||^2) u_i)`. -/
def rmsNormJacobian (F : OrderedField) (d : Nat) (invRms : F.R) (u du : Vec F d) : Vec F d :=
  fun i =>
    F.mul invRms
      (F.sub (du i) (F.mul (F.mul (dot F d u du) (F.inv (normSq F d u))) (u i)))

/-- Theorem 21: Radial annihilation `P_u(u) = 0` pointwise (`(||u||^2 I - u u^T) u = 0`). -/
theorem rmsnorm_tangent_annihilates_radial (F : OrderedField) (d : Nat) (u : Vec F d) :
    ∀ i : Fin d, tangentProj F d u u i = F.zero := by
  intro i
  unfold tangentProj normSq
  exact F.sub_self (F.mul (dot F d u u) (u i))

/-- Theorem 22: Every radial edit `c * u` vanishes identically under `P_u`. -/
theorem rmsnorm_tangent_annihilates_radial_smul (F : OrderedField) (d : Nat)
    (c : F.R) (u : Vec F d) :
    ∀ i : Fin d, tangentProj F d u (vecSmul F d c u) i = F.zero := by
  intro i
  unfold tangentProj
  rw [dot_smul_right]
  unfold vecSmul normSq
  rw [← F.mul_assoc, F.mul_comm (dot F d u u) c, F.sub_self]

/-- Theorem 23: Tangent edits (`<u, v> = 0`) pass through `P_u` with exact uniform scale `||u||^2`. -/
theorem rmsnorm_tangent_preserves_orthogonal (F : OrderedField) (d : Nat) (u v : Vec F d)
    (horth : dot F d u v = F.zero) :
    ∀ i : Fin d, tangentProj F d u v i = F.mul (normSq F d u) (v i) := by
  intro i
  unfold tangentProj
  rw [horth, F.zero_mul, F.sub_zero]

/-- Theorem 24: Every output of `P_u` is strictly orthogonal to `u`: `<u, P_u(v)> = 0`. -/
theorem rmsnorm_tangent_output_orthogonal (F : OrderedField) (d : Nat) (u v : Vec F d) :
    dot F d u (tangentProj F d u v) = F.zero := by
  unfold tangentProj
  have heq :
      dot F d u (fun i => F.sub (F.mul (normSq F d u) (v i)) (F.mul (dot F d u v) (u i))) =
      F.sub (F.mul (normSq F d u) (dot F d u v)) (F.mul (dot F d u v) (normSq F d u)) := by
    change dot F d u (vecSub F d (vecSmul F d (normSq F d u) v) (vecSmul F d (dot F d u v) u)) = _
    rw [dot_sub_right, dot_smul_right, dot_smul_right]
    rfl
  rw [heq, F.mul_comm (dot F d u v) (normSq F d u), F.sub_self]

/-- Theorem 25: Scaled idempotence `P_u(P_u(v)) = ||u||^2 P_u(v)` pointwise. -/
theorem rmsnorm_tangent_idempotent (F : OrderedField) (d : Nat) (u v : Vec F d) :
    ∀ i : Fin d, tangentProj F d u (tangentProj F d u v) i =
      F.mul (normSq F d u) (tangentProj F d u v i) :=
  rmsnorm_tangent_preserves_orthogonal F d u (tangentProj F d u v)
    (rmsnorm_tangent_output_orthogonal F d u v)

/-- Theorem 26: Symmetry `<w, P_u(v)> = <P_u(w), v>`. -/
theorem rmsnorm_tangent_symmetric (F : OrderedField) (d : Nat) (u v w : Vec F d) :
    dot F d w (tangentProj F d u v) = dot F d (tangentProj F d u w) v := by
  have hl :
      dot F d w (tangentProj F d u v) =
      F.sub (F.mul (normSq F d u) (dot F d w v)) (F.mul (dot F d u v) (dot F d w u)) := by
    change dot F d w (vecSub F d (vecSmul F d (normSq F d u) v) (vecSmul F d (dot F d u v) u)) = _
    rw [dot_sub_right, dot_smul_right, dot_smul_right]
  have hr :
      dot F d (tangentProj F d u w) v =
      F.sub (F.mul (normSq F d u) (dot F d w v)) (F.mul (dot F d u w) (dot F d u v)) := by
    change dot F d (vecSub F d (vecSmul F d (normSq F d u) w) (vecSmul F d (dot F d u w) u)) v = _
    rw [dot_sub_left, dot_smul_left, dot_smul_left]
  rw [hl, hr, dot_comm F d w u, F.mul_comm (dot F d u v) (dot F d u w)]

/-- Theorem 27: Exact tangent-space Jacobian pre-inversion recovery:
    if `rms > 0`, `||u||^2 ≠ 0`, and `<u, delta> = 0`, setting `du = rms * delta` recovers
    `J_u(du) = delta` identically pointwise under post-MLP RMSNorm. -/
theorem rmsnorm_tangent_preinversion_exact (F : OrderedField) (d : Nat)
    (rms : F.R) (hrms : rms ≠ F.zero) (u delta : Vec F d)
    (horth : dot F d u delta = F.zero) :
    ∀ i : Fin d,
      rmsNormJacobian F d (F.inv rms) u (vecSmul F d rms delta) i = delta i := by
  intro i
  unfold rmsNormJacobian
  rw [dot_smul_right, horth, F.mul_zero, F.zero_mul, F.zero_mul, F.sub_zero]
  unfold vecSmul
  rw [← F.mul_assoc, F.inv_mul_cancel rms hrms, F.one_mul]

/-- Theorem 28: Exact squared-norm identity bridging tangent projection and the Gram determinant:
    `||P_u(v)||^2 = ||u||^2 * (||u||^2 ||v||^2 - <u, v>^2)`. -/
theorem rmsnorm_tangent_normSq_eq_gram (F : OrderedField) (d : Nat) (u v : Vec F d) :
    normSq F d (tangentProj F d u v) =
    F.mul (normSq F d u) (F.sub (F.mul (normSq F d u) (normSq F d v)) (F.sq (dot F d u v))) := by
  unfold normSq
  have h1 :
      dot F d (tangentProj F d u v) (tangentProj F d u v) =
      dot F d (tangentProj F d u (tangentProj F d u v)) v := by
    rw [rmsnorm_tangent_symmetric F d u v (tangentProj F d u v)]
  have h2 :
      dot F d (tangentProj F d u (tangentProj F d u v)) v =
      F.mul (normSq F d u) (dot F d (tangentProj F d u v) v) := by
    have hcongr :
        dot F d (tangentProj F d u (tangentProj F d u v)) v =
        dot F d (vecSmul F d (normSq F d u) (tangentProj F d u v)) v := by
      unfold dot vecSmul
      apply finSum_congr F d
      intro i
      rw [rmsnorm_tangent_idempotent F d u v i]
    rw [hcongr, dot_smul_left]
  have h3 :
      dot F d (tangentProj F d u v) v =
      F.sub (F.mul (normSq F d u) (dot F d v v)) (F.sq (dot F d u v)) := by
    change dot F d (vecSub F d (vecSmul F d (normSq F d u) v) (vecSmul F d (dot F d u v) u)) v = _
    rw [dot_sub_left, dot_smul_left, dot_smul_left]
    rfl
  rw [h1, h2, h3]
  rfl

end PortalBraid
