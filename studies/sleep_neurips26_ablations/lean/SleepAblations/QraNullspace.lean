-- SPDX-License-Identifier: MIT
-- Arm 2 Formal Verification: Nullspace Erasure Quantization-Recovery Bound,
-- Orthogonal & Isospectral Gram Invariance, Pion Swap Involution, and
-- 4-Point Walsh-Hadamard Crest-Factor Flattening (Pure-Init Lean 4, 0 axioms).

import SleepAblations.Algebra

namespace SleepAblations

/-- Zero 2D vector. -/
def vecZero2 (F : OrderedField) : Vec2 F := ⟨F.zero, F.zero⟩

/-- Zero 3D vector. -/
def vecZero3 (F : OrderedField) : Vec3 F := ⟨F.zero, F.zero, F.zero⟩

/-- Vector addition in 3D. -/
def vecAdd3 {F : OrderedField} (u v : Vec3 F) : Vec3 F :=
  ⟨F.add u.x1 v.x1, F.add u.x2 v.x2, F.add u.x3 v.x3⟩

/-- Scalar multiplication in 3D. -/
def vecScale3 {F : OrderedField} (s : F.R) (u : Vec3 F) : Vec3 F :=
  ⟨F.mul s u.x1, F.mul s u.x2, F.mul s u.x3⟩

/-- Theorem 16: Exact nullspace erasure eliminates the clean signal under any quantization error dq. -/
theorem nullspace_erasure_perturbation_exact {F : OrderedField}
    (W dq : Mat2 F) (v : Vec2 F) (hnull : matVec2 W v = vecZero2 F) :
    matVec2 (matAdd2 W dq) v = matVec2 dq v := by
  unfold matVec2 matAdd2 vecZero2 at *
  have h1 : F.add (F.mul W.a11 v.x1) (F.mul W.a12 v.x2) = F.zero := congrArg Vec2.x1 hnull
  have h2 : F.add (F.mul W.a21 v.x1) (F.mul W.a22 v.x2) = F.zero := congrArg Vec2.x2 hnull
  simp only [F.right_distrib]
  rw [F.add_add_add_comm (F.mul W.a11 v.x1) (F.mul dq.a11 v.x1) (F.mul W.a12 v.x2) (F.mul dq.a12 v.x2),
      h1, F.zero_add]
  rw [F.add_add_add_comm (F.mul W.a21 v.x1) (F.mul dq.a21 v.x1) (F.mul W.a22 v.x2) (F.mul dq.a22 v.x2),
      h2, F.zero_add]

/-- Helper: monotonicity of order under addition on both sides. -/
theorem OrderedField.add_le_add {F : OrderedField} {a b c d : F.R}
    (hab : F.le a b) (hcd : F.le c d) : F.le (F.add a c) (F.add b d) := by
  apply F.le_of_sub_nonneg
  have hsub : F.sub (F.add b d) (F.add a c) = F.add (F.sub b a) (F.sub d c) := by
    unfold OrderedField.sub
    rw [F.neg_add_distrib, F.add_add_add_comm]
  rw [hsub]
  exact F.add_nonneg (F.sub_nonneg_of_le hab) (F.sub_nonneg_of_le hcd)

/-- Theorem 17: Exact 2D QRA nullspace norm-squared bound:
    if W v = 0, then ||(W + dq) v||_2^2 <= ||dq||_F^2 * ||v||_2^2. -/
theorem qra_nullspace_norm_bound_2d {F : OrderedField}
    (W dq : Mat2 F) (v : Vec2 F) (hnull : matVec2 W v = vecZero2 F) :
    F.le (normSq2 (matVec2 (matAdd2 W dq) v)) (F.mul (frobSq2 dq) (normSq2 v)) := by
  rw [nullspace_erasure_perturbation_exact W dq v hnull]
  unfold normSq2 dot2 matVec2 frobSq2
  have hr1 : F.le (F.sq (F.add (F.mul dq.a11 v.x1) (F.mul dq.a12 v.x2)))
                  (F.mul (F.add (F.sq dq.a11) (F.sq dq.a12)) (F.add (F.sq v.x1) (F.sq v.x2))) :=
    F.cauchy_schwarz_2d dq.a11 dq.a12 v.x1 v.x2
  have hr2 : F.le (F.sq (F.add (F.mul dq.a21 v.x1) (F.mul dq.a22 v.x2)))
                  (F.mul (F.add (F.sq dq.a21) (F.sq dq.a22)) (F.add (F.sq v.x1) (F.sq v.x2))) :=
    F.cauchy_schwarz_2d dq.a21 dq.a22 v.x1 v.x2
  have hsum := OrderedField.add_le_add hr1 hr2
  rw [← F.right_distrib] at hsum
  exact hsum

/-- Theorem 18: 2D orthogonal transformations preserve squared Euclidean norm:
    Q^T Q = I_2 -> ||Q x||_2^2 = ||x||_2^2. -/
theorem orth2_preserves_norm {F : OrderedField} (Q : Mat2 F) (x : Vec2 F)
    (hQ : matMul2 (matT2 Q) Q = matI2 F) :
    normSq2 (matVec2 Q x) = normSq2 x := by
  unfold matMul2 matT2 matI2 at hQ
  have h11 : F.add (F.mul Q.a11 Q.a11) (F.mul Q.a21 Q.a21) = F.one := congrArg Mat2.a11 hQ
  have h12 : F.add (F.mul Q.a11 Q.a12) (F.mul Q.a21 Q.a22) = F.zero := congrArg Mat2.a12 hQ
  have h22 : F.add (F.mul Q.a12 Q.a12) (F.mul Q.a22 Q.a22) = F.one := congrArg Mat2.a22 hQ
  unfold normSq2 dot2 matVec2
  rw [F.left_distrib, F.right_distrib, F.right_distrib,
      F.left_distrib, F.right_distrib, F.right_distrib]
  -- Collect x1^2, x1*x2, x2*x1, x2^2 terms
  have r1 : ∀ a b : F.R, F.mul (F.mul a x.x1) (F.mul b x.x1) = F.mul (F.mul a b) (F.mul x.x1 x.x1) := by
    intro a b; rw [F.mul_assoc, ← F.mul_assoc x.x1 b x.x1, F.mul_comm x.x1 b, F.mul_assoc b x.x1 x.x1, ← F.mul_assoc]
  have r2 : ∀ a b : F.R, F.mul (F.mul a x.x2) (F.mul b x.x2) = F.mul (F.mul a b) (F.mul x.x2 x.x2) := by
    intro a b; rw [F.mul_assoc, ← F.mul_assoc x.x2 b x.x2, F.mul_comm x.x2 b, F.mul_assoc b x.x2 x.x2, ← F.mul_assoc]
  have r12 : ∀ a b : F.R, F.mul (F.mul a x.x1) (F.mul b x.x2) = F.mul (F.mul a b) (F.mul x.x1 x.x2) := by
    intro a b; rw [F.mul_assoc, ← F.mul_assoc x.x1 b x.x2, F.mul_comm x.x1 b, F.mul_assoc b x.x1 x.x2, ← F.mul_assoc]
  have r21 : ∀ a b : F.R, F.mul (F.mul a x.x2) (F.mul b x.x1) = F.mul (F.mul b a) (F.mul x.x1 x.x2) := by
    intro a b; rw [F.mul_comm (F.mul a x.x2) (F.mul b x.x1), r12 b a]
  rw [r1 Q.a11 Q.a11, r1 Q.a21 Q.a21, r2 Q.a12 Q.a12, r2 Q.a22 Q.a22,
      r12 Q.a11 Q.a12, r12 Q.a21 Q.a22, r21 Q.a12 Q.a11, r21 Q.a22 Q.a21]
  rw [F.add_add_add_comm]
  rw [F.add_add_add_comm (F.mul (F.mul Q.a11 Q.a11) (F.mul x.x1 x.x1))
                         (F.mul (F.mul Q.a11 Q.a12) (F.mul x.x1 x.x2))
                         (F.mul (F.mul Q.a21 Q.a21) (F.mul x.x1 x.x1))
                         (F.mul (F.mul Q.a21 Q.a22) (F.mul x.x1 x.x2))]
  rw [F.add_add_add_comm (F.mul (F.mul Q.a11 Q.a12) (F.mul x.x1 x.x2))
                         (F.mul (F.mul Q.a12 Q.a12) (F.mul x.x2 x.x2))
                         (F.mul (F.mul Q.a21 Q.a22) (F.mul x.x1 x.x2))
                         (F.mul (F.mul Q.a22 Q.a22) (F.mul x.x2 x.x2))]
  rw [← F.right_distrib, h11, F.one_mul,
      ← F.right_distrib, h12, F.zero_mul, F.add_zero, F.zero_add,
      ← F.right_distrib, h22, F.one_mul]

/-- Theorem 19: Left-orthogonal transformations preserve 2x2 Frobenius norm squared. -/
theorem orth2_preserves_frob {F : OrderedField} (Q W : Mat2 F)
    (hQ : matMul2 (matT2 Q) Q = matI2 F) :
    frobSq2 (matMul2 Q W) = frobSq2 W := by
  have hc1 := orth2_preserves_norm Q ⟨W.a11, W.a21⟩ hQ
  have hc2 := orth2_preserves_norm Q ⟨W.a12, W.a22⟩ hQ
  unfold normSq2 dot2 matVec2 at hc1 hc2
  unfold frobSq2 matMul2 OrderedField.sq
  rw [F.add_add_add_comm]
  rw [hc1, hc2, F.add_add_add_comm]

/-- Theorem 20: Exact 2D right-orthogonal Gram / isospectral invariance:
    Q Q^T = I_2 -> (W Q)(W Q)^T = W W^T. -/
theorem right_orth_gram_isospectral_2d {F : OrderedField} (W Q : Mat2 F)
    (hQ : matMul2 Q (matT2 Q) = matI2 F) :
    matMul2 (matMul2 W Q) (matT2 (matMul2 W Q)) = matMul2 W (matT2 W) := by
  rw [matT2_mul, matMul2_assoc, ← matMul2_assoc Q (matT2 Q) (matT2 W),
      hQ, ← matMul2_assoc, matMul2_one_right]

/-- Theorem 21: Exact 3D right-orthogonal Gram / isospectral invariance:
    Q Q^T = I_3 -> (W Q)(W Q)^T = W W^T. -/
theorem right_orth_gram_isospectral_3d {F : OrderedField} (W Q : Mat3 F)
    (hQ : matMul3 Q (matT3 Q) = matI3 F) :
    matMul3 (matMul3 W Q) (matT3 (matMul3 W Q)) = matMul3 W (matT3 W) := by
  rw [matT3_mul, matMul3_assoc, ← matMul3_assoc Q (matT3 Q) (matT3 W),
      hQ, ← matMul3_assoc, matMul3_one_right]

-- ==========================================================================
-- 3D Pion Swap Involution: Q_iso = I_3 - u u^T - v v^T + u v^T + v u^T
-- ==========================================================================

/-- Entry (i,j) helper for the Pion swap matrix: delta_ij + (u_i - v_i)(v_j - u_j). -/
def pionEntry {F : OrderedField} (delta : F.R) (ui vi uj vj : F.R) : F.R :=
  F.add delta (F.mul (F.sub ui vi) (F.sub vj uj))

/-- Exact 3x3 Pion swap operator Q_iso(u, v) = I_3 + (u - v)(v - u)^T
    = I_3 - u u^T - v v^T + u v^T + v u^T. -/
def pionSwap3 {F : OrderedField} (u v : Vec3 F) : Mat3 F :=
  ⟨pionEntry F.one u.x1 v.x1 u.x1 v.x1, pionEntry F.zero u.x1 v.x1 u.x2 v.x2, pionEntry F.zero u.x1 v.x1 u.x3 v.x3,
   pionEntry F.zero u.x2 v.x2 u.x1 v.x1, pionEntry F.one u.x2 v.x2 u.x2 v.x2, pionEntry F.zero u.x2 v.x2 u.x3 v.x3,
   pionEntry F.zero u.x3 v.x3 u.x1 v.x1, pionEntry F.zero u.x3 v.x3 u.x2 v.x2, pionEntry F.one u.x3 v.x3 u.x3 v.x3⟩

/-- Helper: (a - b)(d - c) = (c - d)(b - a) -> symmetry of pionEntry. -/
theorem pionEntry_symm {F : OrderedField} (delta ui vi uj vj : F.R) :
    pionEntry delta ui vi uj vj = pionEntry delta uj vj ui vi := by
  unfold pionEntry OrderedField.sub
  have h : F.mul (F.add ui (F.neg vi)) (F.add vj (F.neg uj)) =
           F.mul (F.add uj (F.neg vj)) (F.add vi (F.neg ui)) := by
    have h1 : F.neg (F.add ui (F.neg vi)) = F.add vi (F.neg ui) := by
      rw [F.neg_add_distrib, F.neg_neg, F.add_comm]
    have h2 : F.neg (F.add vj (F.neg uj)) = F.add uj (F.neg vj) := by
      rw [F.neg_add_distrib, F.neg_neg, F.add_comm]
    rw [← h1, ← h2, F.neg_mul_neg, F.mul_comm]
  rw [h]

/-- Exact action of pionSwap3 on any 3D vector:
    Q_iso(u, v) x = x + ((v - u)^T x) * (u - v). -/
theorem pionSwap3_vec {F : OrderedField} (u v x : Vec3 F) :
    matVec3 (pionSwap3 u v) x =
    vecAdd3 x (vecScale3 (F.sub (dot3 v x) (dot3 u x))
                         ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩) := by
  unfold matVec3 pionSwap3 pionEntry vecAdd3 vecScale3 dot3
  have hdot : F.add (F.add (F.mul (F.sub v.x1 u.x1) x.x1) (F.mul (F.sub v.x2 u.x2) x.x2))
                    (F.mul (F.sub v.x3 u.x3) x.x3) =
              F.sub (F.add (F.add (F.mul v.x1 x.x1) (F.mul v.x2 x.x2)) (F.mul v.x3 x.x3))
                    (F.add (F.add (F.mul u.x1 x.x1) (F.mul u.x2 x.x2)) (F.mul u.x3 x.x3)) := by
    unfold OrderedField.sub
    simp only [F.right_distrib, F.neg_mul, F.neg_add_distrib]
    exact (F.add3_add3 _ _ _ _ _ _).symm
  have hrow : ∀ d1 d2 d3 s : F.R,
      F.add (F.add (F.mul (F.add d1 (F.mul s (F.sub v.x1 u.x1))) x.x1)
                   (F.mul (F.add d2 (F.mul s (F.sub v.x2 u.x2))) x.x2))
            (F.mul (F.add d3 (F.mul s (F.sub v.x3 u.x3))) x.x3) =
      F.add (F.add (F.add (F.mul d1 x.x1) (F.mul d2 x.x2)) (F.mul d3 x.x3))
            (F.mul (F.sub (F.add (F.add (F.mul v.x1 x.x1) (F.mul v.x2 x.x2)) (F.mul v.x3 x.x3))
                          (F.add (F.add (F.mul u.x1 x.x1) (F.mul u.x2 x.x2)) (F.mul u.x3 x.x3))) s) := by
    intro d1 d2 d3 s
    simp only [F.right_distrib, F.mul_assoc]
    rw [← F.add3_add3, ← F.left_distrib, ← F.left_distrib, hdot, F.mul_comm s]
  rw [hrow F.one F.zero F.zero, hrow F.zero F.one F.zero, hrow F.zero F.zero F.one]
  have hz1 : ∀ a b c : F.R, F.add (F.add (F.mul F.one a) (F.mul F.zero b)) (F.mul F.zero c) = a := by
    intro a b c; rw [F.one_mul, F.zero_mul, F.zero_mul, F.add_zero, F.add_zero]
  have hz2 : ∀ a b c : F.R, F.add (F.add (F.mul F.zero a) (F.mul F.one b)) (F.mul F.zero c) = b := by
    intro a b c; rw [F.zero_mul, F.one_mul, F.zero_mul, F.zero_add, F.add_zero]
  have hz3 : ∀ a b c : F.R, F.add (F.add (F.mul F.zero a) (F.mul F.zero b)) (F.mul F.one c) = c := by
    intro a b c; rw [F.zero_mul, F.zero_mul, F.one_mul, F.zero_add, F.zero_add]
  rw [hz1, hz2, hz3]

/-- Extensionality for 3x3 matrices via standard basis vectors. -/
theorem mat3_ext_vec {F : OrderedField} (A B : Mat3 F)
    (h : ∀ x : Vec3 F, matVec3 A x = matVec3 B x) : A = B := by
  have he1 := h ⟨F.one, F.zero, F.zero⟩
  have he2 := h ⟨F.zero, F.one, F.zero⟩
  have he3 := h ⟨F.zero, F.zero, F.one⟩
  unfold matVec3 at he1 he2 he3
  have h1 : ∀ a b c : F.R, F.add (F.add (F.mul a F.one) (F.mul b F.zero)) (F.mul c F.zero) = a := by
    intro a b c; rw [F.mul_one, F.mul_zero, F.mul_zero, F.add_zero, F.add_zero]
  have h2 : ∀ a b c : F.R, F.add (F.add (F.mul a F.zero) (F.mul b F.one)) (F.mul c F.zero) = b := by
    intro a b c; rw [F.mul_zero, F.mul_one, F.mul_zero, F.zero_add, F.add_zero]
  have h3 : ∀ a b c : F.R, F.add (F.add (F.mul a F.zero) (F.mul b F.zero)) (F.mul c F.one) = c := by
    intro a b c; rw [F.mul_zero, F.mul_zero, F.mul_one, F.zero_add, F.zero_add]
  rw [h1, h1, h1, h1, h1, h1] at he1
  rw [h2, h2, h2, h2, h2, h2] at he2
  rw [h3, h3, h3, h3, h3, h3] at he3
  cases A with
  | mk a11 a12 a13 a21 a22 a23 a31 a32 a33 =>
  cases B with
  | mk b11 b12 b13 b21 b22 b23 b31 b32 b33 =>
  have c11 : a11 = b11 := congrArg Vec3.x1 he1
  have c21 : a21 = b21 := congrArg Vec3.x2 he1
  have c31 : a31 = b31 := congrArg Vec3.x3 he1
  have c12 : a12 = b12 := congrArg Vec3.x1 he2
  have c22 : a22 = b22 := congrArg Vec3.x2 he2
  have c32 : a32 = b32 := congrArg Vec3.x3 he2
  have c13 : a13 = b13 := congrArg Vec3.x1 he3
  have c23 : a23 = b23 := congrArg Vec3.x2 he3
  have c33 : a33 = b33 := congrArg Vec3.x3 he3
  rw [c11, c12, c13, c21, c22, c23, c31, c32, c33]

/-- Theorem 22: The Pion swap matrix is symmetric and an orthogonal involution:
    Q_iso^T = Q_iso and Q_iso * Q_iso = I_3 whenever u, v are orthonormal. -/
theorem pion_swap_involution_symmetric_and_orth_3d {F : OrderedField}
    (u v : Vec3 F) (hu : dot3 u u = F.one) (hv : dot3 v v = F.one) (huv : dot3 u v = F.zero) :
    matT3 (pionSwap3 u v) = pionSwap3 u v ∧
    matMul3 (pionSwap3 u v) (pionSwap3 u v) = matI3 F := by
  have hvu : dot3 v u = F.zero := by
    unfold dot3 at *
    rw [F.mul_comm v.x1 u.x1, F.mul_comm v.x2 u.x2, F.mul_comm v.x3 u.x3]
    exact huv
  constructor
  · unfold matT3 pionSwap3
    rw [pionEntry_symm F.zero u.x2 v.x2 u.x1 v.x1,
        pionEntry_symm F.zero u.x3 v.x3 u.x1 v.x1,
        pionEntry_symm F.zero u.x1 v.x1 u.x2 v.x2,
        pionEntry_symm F.zero u.x3 v.x3 u.x2 v.x2,
        pionEntry_symm F.zero u.x1 v.x1 u.x3 v.x3,
        pionEntry_symm F.zero u.x2 v.x2 u.x3 v.x3]
  · apply mat3_ext_vec
    intro x
    rw [matMul3_vec, pionSwap3_vec, pionSwap3_vec]
    -- Let s = (v - u)^T x, w = u - v. We compute (v - u)^T (x + s w) = s + s * (v - u)^T (u - v) = s - 2s = -s!
    have hw_dot : F.sub (dot3 v ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩)
                        (dot3 u ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩)
                  = F.neg (F.ofNat 2) := by
      have hvw : dot3 v ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩ = F.neg F.one := by
        unfold dot3 OrderedField.sub
        simp only [F.left_distrib, F.mul_neg]
        rw [← F.add3_add3, ← F.neg_add_distrib, ← F.neg_add_distrib]
        change F.add (dot3 v u) (F.neg (dot3 v v)) = F.neg F.one
        rw [hvu, hv, F.zero_add]
      have huw : dot3 u ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩ = F.one := by
        unfold dot3 OrderedField.sub
        simp only [F.left_distrib, F.mul_neg]
        rw [← F.add3_add3, ← F.neg_add_distrib, ← F.neg_add_distrib]
        change F.add (dot3 u u) (F.neg (dot3 u v)) = F.one
        rw [hu, huv, F.neg_zero, F.add_zero]
      rw [hvw, huw]
      unfold OrderedField.sub
      change F.add (F.neg F.one) (F.neg F.one) = F.neg (F.add (F.add F.zero F.one) F.one)
      rw [F.zero_add, F.neg_add_distrib]
    have hlin : ∀ (a b : Vec3 F) (s : F.R),
        dot3 a (vecAdd3 x (vecScale3 s b)) = F.add (dot3 a x) (F.mul s (dot3 a b)) := by
      intro a b s
      unfold dot3 vecAdd3 vecScale3
      simp only [F.left_distrib]
      have hsc : ∀ p q : F.R, F.mul p (F.mul s q) = F.mul s (F.mul p q) := by
        intro p q; rw [← F.mul_assoc, F.mul_comm p s, F.mul_assoc]
      rw [hsc, hsc, hsc, ← F.add3_add3, ← F.left_distrib, ← F.left_distrib]
    rw [hlin v, hlin u]
    let s := F.sub (dot3 v x) (dot3 u x)
    let w : Vec3 F := ⟨F.sub u.x1 v.x1, F.sub u.x2 v.x2, F.sub u.x3 v.x3⟩
    have hcoeff : F.sub (F.add (dot3 v x) (F.mul s (dot3 v w)))
                        (F.add (dot3 u x) (F.mul s (dot3 u w))) = F.neg s := by
      have hre : F.sub (F.add (dot3 v x) (F.mul s (dot3 v w)))
                       (F.add (dot3 u x) (F.mul s (dot3 u w))) =
                 F.add s (F.mul s (F.sub (dot3 v w) (dot3 u w))) := by
        unfold OrderedField.sub
        rw [F.neg_add_distrib, F.add_add_add_comm, ← F.mul_neg, ← F.left_distrib]
        rfl
      rw [hre, hw_dot]
      change F.add s (F.mul s (F.neg (F.add (F.add F.zero F.one) F.one))) = F.neg s
      rw [F.zero_add, F.mul_neg, F.left_distrib, F.mul_one, F.neg_add_distrib,
          ← F.add_assoc, F.add_neg, F.zero_add]
    change vecAdd3 (vecAdd3 x (vecScale3 s w))
                   (vecScale3 (F.sub (F.add (dot3 v x) (F.mul s (dot3 v w)))
                                     (F.add (dot3 u x) (F.mul s (dot3 u w)))) w) = matVec3 (matI3 F) x
    rw [hcoeff]
    -- Now (x + s*w) + (-s)*w = x = I_3 * x
    unfold vecAdd3 vecScale3 matVec3 matI3
    have hcancel : ∀ xi wi : F.R, F.add (F.add xi (F.mul s wi)) (F.mul (F.neg s) wi) = xi := by
      intro xi wi
      rw [F.add_assoc, F.neg_mul, F.add_neg, F.add_zero]
    have hz1 : ∀ a b c : F.R, F.add (F.add (F.mul F.one a) (F.mul F.zero b)) (F.mul F.zero c) = a := by
      intro a b c; rw [F.one_mul, F.zero_mul, F.zero_mul, F.add_zero, F.add_zero]
    have hz2 : ∀ a b c : F.R, F.add (F.add (F.mul F.zero a) (F.mul F.one b)) (F.mul F.zero c) = b := by
      intro a b c; rw [F.zero_mul, F.one_mul, F.zero_mul, F.zero_add, F.add_zero]
    have hz3 : ∀ a b c : F.R, F.add (F.add (F.mul F.zero a) (F.mul F.zero b)) (F.mul F.one c) = c := by
      intro a b c; rw [F.zero_mul, F.zero_mul, F.one_mul, F.zero_add, F.zero_add]
    rw [hz1, hz2, hz3, hcancel, hcancel, hcancel]

/-- Theorem 23: Exact action of the Pion swap involution on forget (u), null (v), and retain (r) directions. -/
theorem pion_swap_action_exact_3d {F : OrderedField}
    (u v r : Vec3 F)
    (hu : dot3 u u = F.one) (hv : dot3 v v = F.one) (huv : dot3 u v = F.zero)
    (hur : dot3 u r = F.zero) (hvr : dot3 v r = F.zero) :
    matVec3 (pionSwap3 u v) u = v ∧
    matVec3 (pionSwap3 u v) v = u ∧
    matVec3 (pionSwap3 u v) r = r := by
  have hvu : dot3 v u = F.zero := by
    unfold dot3 at *
    rw [F.mul_comm v.x1 u.x1, F.mul_comm v.x2 u.x2, F.mul_comm v.x3 u.x3]
    exact huv
  refine ⟨?_, ?_, ?_⟩
  · rw [pionSwap3_vec, hvu, hu, F.zero_sub]
    unfold vecAdd3 vecScale3 OrderedField.sub
    have h1 : ∀ a b : F.R, F.add a (F.mul (F.neg F.one) (F.add a (F.neg b))) = b := by
      intro a b
      rw [F.neg_mul, F.one_mul, F.neg_add_distrib, F.neg_neg, ← F.add_assoc, F.add_neg, F.zero_add]
    rw [h1, h1, h1]
  · rw [pionSwap3_vec, hv, huv, F.sub_zero]
    unfold vecAdd3 vecScale3 OrderedField.sub
    have h2 : ∀ a b : F.R, F.add b (F.mul F.one (F.add a (F.neg b))) = a := by
      intro a b
      rw [F.one_mul, F.add_comm a (F.neg b), ← F.add_assoc, F.add_neg, F.zero_add]
    rw [h2, h2, h2]
  · rw [pionSwap3_vec, hvr, hur, F.sub_self]
    unfold vecAdd3 vecScale3
    have h0 : ∀ a b : F.R, F.add a (F.mul F.zero b) = a := by
      intro a b; rw [F.zero_mul, F.add_zero]
    rw [h0, h0, h0]

/-- Theorem 24: Combined Pion Isospectral Erasure Theorem:
    If v in ker(W) and r perp u, v, then W_iso = W * Q_iso(u, v) simultaneously achieves:
    (1) exact forget erasure W_iso u = 0,
    (2) exact retain preservation W_iso r = W r, and
    (3) exact isospectral Gram lock W_iso W_iso^T = W W^T. -/
theorem pion_erasure_preserves_retain_and_gram_3d {F : OrderedField}
    (W : Mat3 F) (u v r : Vec3 F)
    (hu : dot3 u u = F.one) (hv : dot3 v v = F.one) (huv : dot3 u v = F.zero)
    (hur : dot3 u r = F.zero) (hvr : dot3 v r = F.zero)
    (hker : matVec3 W v = vecZero3 F) :
    matVec3 (matMul3 W (pionSwap3 u v)) u = vecZero3 F ∧
    matVec3 (matMul3 W (pionSwap3 u v)) r = matVec3 W r ∧
    matMul3 (matMul3 W (pionSwap3 u v)) (matT3 (matMul3 W (pionSwap3 u v))) = matMul3 W (matT3 W) := by
  have ⟨hsym, hsq⟩ := pion_swap_involution_symmetric_and_orth_3d u v hu hv huv
  have ⟨hqu, _, hqr⟩ := pion_swap_action_exact_3d u v r hu hv huv hur hvr
  refine ⟨?_, ?_, ?_⟩
  · rw [matMul3_vec, hqu, hker]
  · rw [matMul3_vec, hqr]
  · apply right_orth_gram_isospectral_3d
    rw [hsym]
    exact hsq

-- ==========================================================================
-- 4-Point Normalized Walsh-Hadamard Transform (FWHT): Isometry & Flattening
-- ==========================================================================

/-- Normalized 4-point Walsh-Hadamard transform H_4 x. -/
def fwht4 {F : OrderedField} (x : Vec4 F) : Vec4 F :=
  let h := F.inv (F.ofNat 2)
  ⟨F.mul h (F.add (F.add x.x1 x.x2) (F.add x.x3 x.x4)),
   F.mul h (F.add (F.sub x.x1 x.x2) (F.sub x.x3 x.x4)),
   F.mul h (F.sub (F.add x.x1 x.x2) (F.add x.x3 x.x4)),
   F.mul h (F.sub (F.sub x.x1 x.x2) (F.sub x.x3 x.x4))⟩

/-- Exact parallelogram law: (a + b)^2 + (a - b)^2 = 2 * (a^2 + b^2). -/
theorem parallelogram_sq (F : OrderedField) (a b : F.R) :
    F.add (F.sq (F.add a b)) (F.sq (F.sub a b)) =
    F.mul (F.ofNat 2) (F.add (F.sq a) (F.sq b)) := by
  unfold OrderedField.sq OrderedField.sub
  have h2 : F.ofNat 2 = F.add F.one F.one := by
    change F.add (F.add F.zero F.one) F.one = _
    rw [F.zero_add]
  rw [h2]
  simp only [F.left_distrib, F.right_distrib, F.one_mul, F.mul_neg, F.neg_mul, F.neg_neg]
  rw [F.mul_comm b a]
  rw [F.add_add_add_comm (F.add (F.mul a a) (F.mul a b)) (F.add (F.mul a b) (F.mul b b))
                         (F.add (F.mul a a) (F.neg (F.mul a b))) (F.add (F.neg (F.mul a b)) (F.mul b b))]
  rw [F.add_add_add_comm (F.mul a a) (F.mul a b) (F.mul a a) (F.neg (F.mul a b)),
      F.add_neg, F.add_zero]
  rw [F.add_add_add_comm (F.mul a b) (F.mul b b) (F.neg (F.mul a b)) (F.mul b b),
      F.add_neg, F.zero_add]

/-- Theorem 25: Exact 4-point FWHT Euclidean isometry and 4x spike crest-factor flattening. -/
theorem fwht4_isometry_and_spike_flattening {F : OrderedField} (x : Vec4 F) (a : F.R) :
    normSq4 (fwht4 x) = normSq4 x ∧
    fwht4 ⟨a, F.zero, F.zero, F.zero⟩ =
      ⟨F.mul (F.inv (F.ofNat 2)) a, F.mul (F.inv (F.ofNat 2)) a,
       F.mul (F.inv (F.ofNat 2)) a, F.mul (F.inv (F.ofNat 2)) a⟩ ∧
    F.mul (F.ofNat 4) (F.sq (F.mul (F.inv (F.ofNat 2)) a)) = F.sq a := by
  have h2_ne : F.ofNat 2 ≠ F.zero := F.two_ne_zero
  have h2_mul_2 : F.mul (F.ofNat 2) (F.ofNat 2) = F.ofNat 4 := by
    change F.mul (F.add (F.add F.zero F.one) F.one) (F.add (F.add F.zero F.one) F.one) =
           F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one
    rw [F.zero_add, F.left_distrib, F.right_distrib, F.one_mul, ← F.add_assoc]
  have h4_inv : F.mul (F.ofNat 4) (F.sq (F.inv (F.ofNat 2))) = F.one := by
    unfold OrderedField.sq
    rw [← h2_mul_2, F.mul_assoc, ← F.mul_assoc (F.ofNat 2) (F.inv (F.ofNat 2)),
        F.mul_inv_cancel (F.ofNat 2) h2_ne, F.one_mul, F.mul_inv_cancel (F.ofNat 2) h2_ne]
  refine ⟨?_, ?_, ?_⟩
  · -- Apply parallelogram law twice!
    unfold normSq4 fwht4
    have hsq_mul : ∀ s : F.R, F.sq (F.mul (F.inv (F.ofNat 2)) s) = F.mul (F.sq (F.inv (F.ofNat 2))) (F.sq s) := by
      intro s
      unfold OrderedField.sq
      rw [F.mul_mul_mul_comm]
    dsimp only
    rw [hsq_mul, hsq_mul, hsq_mul, hsq_mul]
    rw [← F.left_distrib, ← F.left_distrib, ← F.left_distrib]
    rw [F.add_add_add_comm]
    rw [parallelogram_sq F (F.add x.x1 x.x2) (F.add x.x3 x.x4)]
    rw [parallelogram_sq F (F.sub x.x1 x.x2) (F.sub x.x3 x.x4)]
    rw [← F.left_distrib, F.add_add_add_comm]
    rw [parallelogram_sq F x.x1 x.x2, parallelogram_sq F x.x3 x.x4]
    rw [← F.left_distrib, ← F.mul_assoc, ← F.mul_assoc,
        F.mul_comm (F.sq (F.inv (F.ofNat 2))) (F.ofNat 2),
        F.mul_assoc (F.ofNat 2), F.mul_comm (F.sq (F.inv (F.ofNat 2))) (F.ofNat 2),
        ← F.mul_assoc (F.ofNat 2) (F.ofNat 2), h2_mul_2, h4_inv, F.one_mul]
  · unfold fwht4
    have ha0 : F.add a F.zero = a := F.add_zero a
    have hs0 : F.sub a F.zero = a := F.sub_zero a
    have hz0 : F.add F.zero F.zero = F.zero := F.add_zero F.zero
    have hsz0 : F.sub F.zero F.zero = F.zero := F.sub_zero F.zero
    rw [ha0, hz0, ha0, hs0, hsz0, ha0, hs0]
  · have hsq_mul : F.sq (F.mul (F.inv (F.ofNat 2)) a) = F.mul (F.sq (F.inv (F.ofNat 2))) (F.sq a) := by
      unfold OrderedField.sq
      rw [F.mul_assoc, ← F.mul_assoc a (F.inv (F.ofNat 2)) a, F.mul_comm a (F.inv (F.ofNat 2)),
          F.mul_assoc (F.inv (F.ofNat 2)) a a, ← F.mul_assoc]
    rw [hsq_mul, ← F.mul_assoc, h4_inv, F.one_mul]

end SleepAblations
