-- SPDX-License-Identifier: Apache-2.0
-- Exact GL(d) Dual Bilinear Gauge Invariance, Quantitative O(d) Procrustes
-- Lower-Bound Obstruction vs. Whitened/Oblique Zero-Error Recovery, and
-- Isotropic 1-NN (mKNN Mechanism Witness) vs. Readout-Pullback (M*) Sensitivity Separation.
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import GLGaugeTheory.FieldQ

namespace GLGaugeTheory

-- ==========================================================================
-- Part 1: Exact GL(d) Dual Gauge Invariance of Bilinear Readout
-- ==========================================================================

/-- Bilinear readout `x^T (W W'^T) y = (W^T x) · (W'^T y)` for row-embedding factors
    `W : Mat F m d` and `W' : Mat F n d`. -/
def bilinearReadout (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (x : Fin m → F.R) (y : Fin n → F.R) : F.R :=
  dotProd F d (matVec F d m (matTranspose F W) x) (matVec F d n (matTranspose F W') y)

/-- Equivalent quadratic-matrix form `sum_{i,j} x_i (W W'^T)_{ij} y_j`. -/
def bilinearMatrixForm (F : OrderedCharZeroField) (m n : Nat)
    (M : Mat F m n) (x : Fin m → F.R) (y : Fin n → F.R) : F.R :=
  finSum F m (fun i => finSum F n (fun j => F.mul (x i) (F.mul (M i j) (y j))))

theorem bilinearReadout_eq_matrixForm (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (x : Fin m → F.R) (y : Fin n → F.R) :
    bilinearReadout F m n d W W' x y =
    bilinearMatrixForm F m n (matMul F m d n W (matTranspose F W')) x y := by
  unfold bilinearReadout bilinearMatrixForm dotProd matVec matMul matTranspose
  have hL :
      finSum F d (fun k =>
        F.mul (finSum F m (fun i => F.mul (W i k) (x i)))
              (finSum F n (fun j => F.mul (W' j k) (y j)))) =
      finSum F d (fun k =>
        finSum F m (fun i =>
          finSum F n (fun j => F.mul (x i) (F.mul (F.mul (W i k) (W' j k)) (y j))))) := by
    apply finSum_congr
    intro k
    rw [← finSum_smul_right]
    apply finSum_congr
    intro i
    rw [← finSum_smul]
    apply finSum_congr
    intro j
    rw [F.mul_comm (W i k) (x i), F.mul_assoc (x i) (W i k),
        ← F.mul_assoc (W i k) (W' j k) (y j)]
  have hR :
      finSum F m (fun i =>
        finSum F n (fun j =>
          F.mul (x i) (F.mul (finSum F d (fun k => F.mul (W i k) (W' j k))) (y j)))) =
      finSum F m (fun i =>
        finSum F n (fun j =>
          finSum F d (fun k => F.mul (x i) (F.mul (F.mul (W i k) (W' j k)) (y j))))) := by
    apply finSum_congr
    intro i
    apply finSum_congr
    intro j
    rw [← finSum_smul_right, ← finSum_smul]
  rw [hL, hR, finSum_swap F d m]
  apply finSum_congr
  intro i
  exact finSum_swap F d n _

/-- Exact Matrix-Level GL(d) Dual Gauge Invariance (Karkada et al., arXiv:2602.15029v3, Appendix B.2):
    `(W A) (W' A^{-T})^T = W W'^T` whenever `A A^{-1} = I_d`. -/
theorem gl_dual_factorization_invariant (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (A Ainv : Mat F d d)
    (hinv : IsInvertiblePair F d A Ainv) (i : Fin m) (j : Fin n) :
    matMul F m d n (matMul F m d d W A)
      (matTranspose F (matMul F n d d W' (matTranspose F Ainv))) i j =
    matMul F m d n W (matTranspose F W') i j := by
  have h1 :
      matMul F m d n (matMul F m d d W A)
        (matTranspose F (matMul F n d d W' (matTranspose F Ainv))) i j =
      matMul F m d n (matMul F m d d W A)
        (matMul F d d n Ainv (matTranspose F W')) i j :=
    matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
      (fun a b => matTranspose_mul F n d d W' (matTranspose F Ainv) a b) i j
  rw [h1, matMul_assoc]
  have h2 :
      matMul F m d n W (matMul F d d n A (matMul F d d n Ainv (matTranspose F W'))) i j =
      matMul F m d n W (matMul F d d n (matMul F d d d A Ainv) (matTranspose F W')) i j :=
    matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
      (fun a b => (matMul_assoc F d d d n A Ainv (matTranspose F W') a b).symm) i j
  rw [h2]
  have h3 :
      matMul F m d n W (matMul F d d n (matMul F d d d A Ainv) (matTranspose F W')) i j =
      matMul F m d n W (matMul F d d n (matId F d) (matTranspose F W')) i j :=
    matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
      (fun a b => matMul_congr F d d n _ _ _ _ hinv.1 (fun _ _ => rfl) a b) i j
  rw [h3]
  exact matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
    (fun a b => matMul_id_left F d n (matTranspose F W') a b) i j

/-- Exact Bilinear Readout GL(d) Dual Gauge Invariance:
    `x^T (W A) (W' A^{-T})^T y = x^T (W W'^T) y` for all `x, y`. -/
theorem gl_dual_bilinear_readout_invariant (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (A Ainv : Mat F d d)
    (hinv : IsInvertiblePair F d A Ainv) (x : Fin m → F.R) (y : Fin n → F.R) :
    bilinearReadout F m n d (matMul F m d d W A)
      (matMul F n d d W' (matTranspose F Ainv)) x y =
    bilinearReadout F m n d W W' x y := by
  rw [bilinearReadout_eq_matrixForm, bilinearReadout_eq_matrixForm]
  unfold bilinearMatrixForm
  apply finSum_congr
  intro i
  apply finSum_congr
  intro j
  rw [gl_dual_factorization_invariant F m n d W W' A Ainv hinv i j]

/-- Left-Acting Column-Map Convention:
    `(A U)^T (A^{-T} V) = U^T V` and `x^T (A U)^T (A^{-T} V) y = x^T U^T V y`. -/
theorem gl_left_dual_bilinear_invariant (F : OrderedCharZeroField) (m n d : Nat)
    (U : Mat F d m) (V : Mat F d n) (A Ainv : Mat F d d)
    (hinv : IsInvertiblePair F d A Ainv) (x : Fin m → F.R) (y : Fin n → F.R) :
    (∀ i j, matMul F m d n (matTranspose F (matMul F d d m A U))
              (matMul F d d n (matTranspose F Ainv) V) i j =
            matMul F m d n (matTranspose F U) V i j) ∧
    dotProd F d (matVec F d m (matMul F d d m A U) x)
      (matVec F d n (matMul F d d n (matTranspose F Ainv) V) y) =
    dotProd F d (matVec F d m U x) (matVec F d n V y) := by
  have hmat : ∀ i j,
      matMul F m d n (matTranspose F (matMul F d d m A U))
        (matMul F d d n (matTranspose F Ainv) V) i j =
      matMul F m d n (matTranspose F U) V i j := by
    intro i j
    have h1 :
        matMul F m d n (matTranspose F (matMul F d d m A U))
          (matMul F d d n (matTranspose F Ainv) V) i j =
        matMul F m d n (matMul F m d d (matTranspose F U) (matTranspose F A))
          (matMul F d d n (matTranspose F Ainv) V) i j :=
      matMul_congr F m d n _ _ _ _ (fun a b => matTranspose_mul F d d m A U a b) (fun _ _ => rfl) i j
    rw [h1, matMul_assoc]
    have h2 :
        matMul F m d n (matTranspose F U)
          (matMul F d d n (matTranspose F A) (matMul F d d n (matTranspose F Ainv) V)) i j =
        matMul F m d n (matTranspose F U)
          (matMul F d d n (matMul F d d d (matTranspose F A) (matTranspose F Ainv)) V) i j :=
      matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F d d d n (matTranspose F A) (matTranspose F Ainv) V a b).symm) i j
    rw [h2]
    have htr : ∀ a b, matMul F d d d (matTranspose F A) (matTranspose F Ainv) a b = matId F d a b := by
      intro a b
      rw [← matTranspose_mul F d d d Ainv A a b]
      unfold matTranspose matId
      rw [hinv.2 b a]
      exact kronDelta_symm F b a
    have h3 :
        matMul F m d n (matTranspose F U)
          (matMul F d d n (matMul F d d d (matTranspose F A) (matTranspose F Ainv)) V) i j =
        matMul F m d n (matTranspose F U) (matMul F d d n (matId F d) V) i j :=
      matMul_congr F m d n _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F d d n _ _ _ _ htr (fun _ _ => rfl) a b) i j
    rw [h3]
    exact matMul_congr F m d n _ _ _ _ (fun _ _ => rfl) (fun a b => matMul_id_left F d n V a b) i j
  constructor
  · exact hmat
  · have hL : dotProd F d (matVec F d m (matMul F d d m A U) x)
        (matVec F d n (matMul F d d n (matTranspose F Ainv) V) y) =
        bilinearReadout F m n d (matTranspose F (matMul F d d m A U))
          (matTranspose F (matMul F d d n (matTranspose F Ainv) V)) x y := rfl
    have hR : dotProd F d (matVec F d m U x) (matVec F d n V y) =
        bilinearReadout F m n d (matTranspose F U) (matTranspose F V) x y := rfl
    rw [hL, hR, bilinearReadout_eq_matrixForm, bilinearReadout_eq_matrixForm]
    unfold bilinearMatrixForm
    apply finSum_congr
    intro i
    apply finSum_congr
    intro j
    rw [matTranspose_transpose, matTranspose_transpose, hmat i j]

/-- Symmetric Gram factorization `M = W W^T` is necessarily symmetric and positive semidefinite. -/
theorem symmetric_gram_psd (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (x : Fin m → F.R) :
    (∀ i j, matMul F m d m W (matTranspose F W) i j =
            matMul F m d m W (matTranspose F W) j i) ∧
    F.le F.zero (bilinearMatrixForm F m m (matMul F m d m W (matTranspose F W)) x x) := by
  constructor
  · intro i j
    unfold matMul matTranspose
    exact finSum_congr F d _ _ (fun k => F.mul_comm (W i k) (W j k))
  · rw [← bilinearReadout_eq_matrixForm]
    exact sqNorm_nonneg F d (matVec F d m (matTranspose F W) x)

/-- Asymmetric Sign-Flip Obstruction (Karkada et al., arXiv:2602.15029v3, Appendix B.3):
    If `M = W W'^T` has a negative quadratic mode (`x^T M x < 0`), NO symmetric Gram
    factorization `U U^T` in ANY dimension `k` can equal `M`. -/
theorem asymmetric_indefinite_not_gram (F : OrderedCharZeroField) (m : Nat)
    (M : Mat F m m) (x : Fin m → F.R)
    (hneg : F.lt (bilinearMatrixForm F m m M x x) F.zero) :
    ∀ (k : Nat) (U : Mat F m k),
      ¬ (∀ i j, matMul F m k m U (matTranspose F U) i j = M i j) := by
  intro k U hEq
  have hpsd := (symmetric_gram_psd F m k U x).2
  have hform : bilinearMatrixForm F m m (matMul F m k m U (matTranspose F U)) x x =
      bilinearMatrixForm F m m M x x := by
    unfold bilinearMatrixForm
    apply finSum_congr
    intro i
    apply finSum_congr
    intro j
    rw [hEq i j]
  rw [hform] at hpsd
  exact F.lt_irrefl F.zero (F.lt_of_le_of_lt F.zero (bilinearMatrixForm F m m M x x) F.zero hpsd hneg)

/-- Diagonal Balance Collapse (Karkada et al., arXiv:2602.15029v3, Appendix B.2):
    A nonsingular diagonal gauge `A = diag(a)` (`a_i ≠ 0`) preserves balanced unit covariance
    `A^T A = A^{-1} A^{-T}` iff `a_i^2 = 1` for every coordinate (i.e. `A ∈ O(d)`). -/
theorem balanced_diag_gauge_iff_orthogonal (F : OrderedCharZeroField) (d : Nat)
    (a : Fin d → F.R) (hne : ∀ i, a i ≠ F.zero) :
    (∀ i, F.mul (a i) (a i) = F.mul (F.inv (a i)) (F.inv (a i))) ↔
    IsOrthogonal F d (matDiag F d a) := by
  have hsq_eq_one : ∀ x : F.R, x ≠ F.zero →
      (F.mul x x = F.mul (F.inv x) (F.inv x) ↔ F.mul x x = F.one) := by
    intro x hx
    constructor
    · intro hbal
      have h4 : F.mul (F.mul x x) (F.mul x x) = F.one := by
        have hmul := congrArg (fun u => F.mul (F.mul x x) u) hbal
        rw [hmul, F.mul_assoc, ← F.mul_assoc x (F.inv x), F.mul_inv_cancel x hx,
            F.one_mul, F.mul_inv_cancel x hx]
      have hdiff : F.mul (F.sub (F.mul x x) F.one) (F.add (F.mul x x) F.one) = F.zero := by
        rw [F.left_distrib, F.sub_mul, F.sub_mul, F.mul_one, F.one_mul, F.one_mul, h4]
        unfold OrderedCharZeroField.sub
        rw [F.add_assoc F.one (F.neg (F.mul x x)),
            ← F.add_assoc (F.neg (F.mul x x)) (F.mul x x), F.neg_add, F.zero_add, F.add_neg]
      have hpos : F.lt F.zero (F.add (F.mul x x) F.one) :=
        F.add_pos_of_nonneg_of_pos (F.mul x x) F.one (F.sq_nonneg x) F.zero_lt_one
      have hsum_ne : F.add (F.mul x x) F.one ≠ F.zero := F.ne_zero_of_pos _ hpos
      have hsub0 : F.sub (F.mul x x) F.one = F.zero :=
        F.eq_zero_of_mul_eq_zero_right _ _ hsum_ne hdiff
      exact F.eq_of_sub_eq_zero _ _ hsub0
    · intro h1
      have hinv_eq : F.inv x = x := by
        have h2 := congrArg (fun u => F.mul (F.inv x) u) h1
        rw [← F.mul_assoc, F.inv_mul_cancel x hx, F.one_mul, F.mul_one] at h2
        exact h2.symm
      rw [hinv_eq]
  have hdiag_gram : ∀ i j : Fin d,
      matMul F d d d (matTranspose F (matDiag F d a)) (matDiag F d a) i j =
      F.mul (F.mul (a i) (a i)) (kronDelta F i j) := by
    intro i j
    unfold matMul matTranspose matDiag
    have hstep :
        finSum F d (fun k => F.mul (F.mul (a k) (kronDelta F k i)) (F.mul (a k) (kronDelta F k j))) =
        finSum F d (fun k => F.mul (kronDelta F k i) (F.mul (F.mul (a k) (a k)) (kronDelta F k j))) := by
      apply finSum_congr
      intro k
      rw [F.mul_comm (a k) (kronDelta F k i), F.mul_assoc (kronDelta F k i) (a k),
          ← F.mul_assoc (a k) (a k) (kronDelta F k j)]
    rw [hstep, finSum_kronDelta_left F d i (fun k => F.mul (F.mul (a k) (a k)) (kronDelta F k j))]
  have hdiag_symm : ∀ i j : Fin d, matTranspose F (matDiag F d a) i j = matDiag F d a i j := by
    intro i j
    unfold matTranspose matDiag
    cases h : Nat.decEq j.val i.val with
    | isTrue heq =>
      have hfi : j = i := Fin.ext heq
      rw [hfi]
    | isFalse hne =>
      have hne1 : j ≠ i := fun he => hne (congrArg Fin.val he)
      have hne2 : i ≠ j := fun he => hne1 he.symm
      rw [kronDelta_ne F j i hne1, kronDelta_ne F i j hne2, F.mul_zero, F.mul_zero]
  constructor
  · intro hbal
    have hcols : HasOrthonormalCols F d d (matDiag F d a) := by
      intro i j
      rw [hdiag_gram i j, (hsq_eq_one (a i) (hne i)).mp (hbal i), F.one_mul]
      rfl
    constructor
    · exact hcols
    · intro i j
      have h1 : matMul F d d d (matDiag F d a) (matTranspose F (matDiag F d a)) i j =
          matMul F d d d (matTranspose F (matDiag F d a)) (matDiag F d a) i j :=
        matMul_congr F d d d _ _ _ _ (fun p q => (hdiag_symm p q).symm) hdiag_symm i j
      rw [h1, hcols i j]
  · intro horth i
    have hi := horth.1 i i
    rw [hdiag_gram i i] at hi
    unfold matId at hi
    rw [kronDelta_self, F.mul_one] at hi
    exact (hsq_eq_one (a i) (hne i)).mpr hi

-- ==========================================================================
-- Part 2: Quantitative O(d) Procrustes Lower-Bound Obstruction
--         vs. Exact Whitened / Oblique Quotient Zero-Error Recovery
-- ==========================================================================

/-- Exact column Frobenius expansion for `||s R - diag(sigma)||_F^2` at column `k`. -/
theorem scaled_orth_diag_col_expansion (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (s : F.R) (sigma : Fin d → F.R) (k : Fin d) :
    finSum F d (fun m =>
      F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
            (matSub F (matScale F s R) (matDiag F d sigma) m k)) =
    F.add (F.add (F.mul s s) (F.mul (sigma k) (sigma k)))
          (F.neg (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma k) (R k k))))) := by
  have expandEntry : ∀ m : Fin d,
      F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
            (matSub F (matScale F s R) (matDiag F d sigma) m k) =
      F.add
        (F.add (F.mul (F.mul s s) (F.mul (R m k) (R m k)))
               (F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m))))
        (F.neg (F.mul (kronDelta F m k) (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma m) (R m k)))))) := by
    intro m
    unfold matSub matScale matDiag OrderedCharZeroField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib,
        F.mul_neg, F.neg_mul, F.mul_neg, F.neg_mul, F.neg_neg]
    have hkd_sq : F.mul (kronDelta F m k) (kronDelta F m k) = kronDelta F m k := by
      cases h : Nat.decEq m.val k.val with
      | isTrue he =>
        have hmk : m = k := Fin.ext he
        rw [hmk, kronDelta_self, F.one_mul]
      | isFalse hne =>
        have hmk : m ≠ k := fun he => hne (congrArg Fin.val he)
        rw [kronDelta_ne F m k hmk, F.zero_mul]
    have h1 : F.mul (F.mul s (R m k)) (F.mul s (R m k)) =
        F.mul (F.mul s s) (F.mul (R m k) (R m k)) := by
      rw [F.mul_assoc s (R m k), ← F.mul_assoc (R m k) s (R m k), F.mul_comm (R m k) s,
          F.mul_assoc s (R m k) (R m k), ← F.mul_assoc]
    have h2 : F.mul (F.mul (sigma m) (kronDelta F m k)) (F.mul (sigma m) (kronDelta F m k)) =
        F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m)) := by
      rw [F.mul_assoc (sigma m) (kronDelta F m k),
          ← F.mul_assoc (kronDelta F m k) (sigma m) (kronDelta F m k),
          F.mul_comm (kronDelta F m k) (sigma m),
          F.mul_assoc (sigma m) (kronDelta F m k) (kronDelta F m k), hkd_sq,
          ← F.mul_assoc, F.mul_comm (F.mul (sigma m) (sigma m)) (kronDelta F m k)]
    have hcross : F.mul (F.mul (sigma m) (kronDelta F m k)) (F.mul s (R m k)) =
        F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k))) := by
      rw [F.mul_comm (sigma m) (kronDelta F m k), F.mul_assoc (kronDelta F m k) (sigma m),
          ← F.mul_assoc (sigma m) s (R m k), F.mul_comm (sigma m) s, F.mul_assoc s (sigma m) (R m k)]
    have hcross2 : F.mul (F.mul s (R m k)) (F.mul (sigma m) (kronDelta F m k)) =
        F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k))) := by
      rw [F.mul_comm, hcross]
    rw [h1, h2, hcross, hcross2]
    rw [F.mul_comm (kronDelta F m k) (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma m) (R m k)))),
        F.mul_assoc (F.ofNat 2), F.two_mul, F.mul_comm _ (kronDelta F m k), F.neg_add_distrib]
    rw [F.add_assoc (F.mul (F.mul s s) (F.mul (R m k) (R m k))),
        F.add_comm (F.neg (F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k)))))
          (F.add (F.neg (F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k)))))
                 (F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m)))),
        F.add_assoc (F.neg (F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k)))))
          (F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m))),
        F.add_comm (F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m))),
        ← F.add_assoc (F.neg (F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k)))))
          (F.neg (F.mul (kronDelta F m k) (F.mul s (F.mul (sigma m) (R m k))))),
        F.add_comm _ (F.mul (kronDelta F m k) (F.mul (sigma m) (sigma m))),
        ← F.add_assoc (F.mul (F.mul s s) (F.mul (R m k) (R m k)))]
  rw [finSum_congr F d _ _ expandEntry, finSum_add, finSum_add, finSum_neg,
      finSum_smul F (F.mul s s) d (fun m => F.mul (R m k) (R m k)),
      orth_col_sqNorm F d R hR k, F.mul_one,
      finSum_kronDelta_left F d k (fun m => F.mul (sigma m) (sigma m)),
      finSum_kronDelta_left F d k (fun m => F.mul (F.ofNat 2) (F.mul s (F.mul (sigma m) (R m k))))]

/-- Column lower bound for nonnegative singular value `sigma k >= 0` and nonnegative `s >= 0`:
    column `k` squared Frobenius error `>= (s - sigma k)^2`. -/
theorem scaled_orth_diag_col_ge_sub_sq_nonneg (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (s : F.R) (hs : F.le F.zero s) (sigma : Fin d → F.R) (k : Fin d) (hsg : F.le F.zero (sigma k)) :
    F.le (F.mul (F.sub s (sigma k)) (F.sub s (sigma k)))
      (finSum F d (fun m =>
        F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
              (matSub F (matScale F s R) (matDiag F d sigma) m k))) := by
  rw [scaled_orth_diag_col_expansion F d R hR s sigma k]
  have hsq : F.mul (F.sub s (sigma k)) (F.sub s (sigma k)) =
      F.add (F.add (F.mul s s) (F.mul (sigma k) (sigma k)))
            (F.neg (F.mul (F.ofNat 2) (F.mul s (sigma k)))) := by
    unfold OrderedCharZeroField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib,
        F.mul_neg, F.neg_mul, F.mul_neg, F.neg_mul, F.neg_neg, F.mul_comm (sigma k) s,
        F.two_mul (F.mul s (sigma k)), F.neg_add_distrib]
    rw [F.add_assoc (F.mul s s), F.add_comm (F.neg (F.mul s (sigma k)))
          (F.add (F.neg (F.mul s (sigma k))) (F.mul (sigma k) (sigma k))),
        F.add_assoc (F.neg (F.mul s (sigma k))) (F.mul (sigma k) (sigma k)),
        F.add_comm (F.mul (sigma k) (sigma k)),
        ← F.add_assoc (F.neg (F.mul s (sigma k))) (F.neg (F.mul s (sigma k))),
        F.add_comm _ (F.mul (sigma k) (sigma k)), ← F.add_assoc (F.mul s s)]
  rw [hsq]
  apply F.le_add_left
  apply F.neg_le_neg_of_le
  have h2ssg : F.le F.zero (F.mul (F.ofNat 2) (F.mul s (sigma k))) :=
    F.mul_nonneg _ _ (Or.inl F.two_pos) (F.mul_nonneg s (sigma k) hs hsg)
  have hRle : F.le (R k k) F.one := (orth_diag_entry_bounds F d R hR k).2
  have hmul := F.mul_le_mul_of_nonneg_left (F.mul (F.ofNat 2) (F.mul s (sigma k))) (R k k) F.one h2ssg hRle
  rw [F.mul_one, F.mul_assoc (F.ofNat 2), F.mul_assoc s] at hmul
  exact hmul

/-- Column lower bound for nonnegative singular value `sigma k >= 0` and nonpositive `s <= 0`:
    column `k` squared Frobenius error `>= ((-s) - sigma k)^2`. -/
theorem scaled_orth_diag_col_ge_sub_sq_nonpos (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (s : F.R) (hs : F.le s F.zero) (sigma : Fin d → F.R) (k : Fin d) (hsg : F.le F.zero (sigma k)) :
    F.le (F.mul (F.sub (F.neg s) (sigma k)) (F.sub (F.neg s) (sigma k)))
      (finSum F d (fun m =>
        F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
              (matSub F (matScale F s R) (matDiag F d sigma) m k))) := by
  have hneg_R : HasOrthonormalCols F d d (matScale F (F.neg F.one) R) := by
    intro a b
    unfold matMul matTranspose matScale
    have hstep :
        finSum F d (fun m => F.mul (F.mul (F.neg F.one) (R m a)) (F.mul (F.neg F.one) (R m b))) =
        finSum F d (fun m => F.mul (R m a) (R m b)) := by
      apply finSum_congr
      intro m
      rw [F.neg_mul F.one (R m a), F.one_mul, F.neg_mul F.one (R m b), F.one_mul,
          F.neg_mul, F.mul_neg, F.neg_neg]
    rw [hstep]
    exact hR a b
  have hns : F.le F.zero (F.neg s) := by
    have h := F.neg_le_neg_of_le s F.zero hs
    rw [F.neg_zero] at h
    exact h
  have hbound := scaled_orth_diag_col_ge_sub_sq_nonneg F d (matScale F (F.neg F.one) R) hneg_R
    (F.neg s) hns sigma k hsg
  have hcol_eq :
      finSum F d (fun m =>
        F.mul (matSub F (matScale F (F.neg s) (matScale F (F.neg F.one) R)) (matDiag F d sigma) m k)
              (matSub F (matScale F (F.neg s) (matScale F (F.neg F.one) R)) (matDiag F d sigma) m k)) =
      finSum F d (fun m =>
        F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
              (matSub F (matScale F s R) (matDiag F d sigma) m k)) := by
    apply finSum_congr
    intro m
    have hsc : matScale F (F.neg s) (matScale F (F.neg F.one) R) m k = matScale F s R m k := by
      unfold matScale
      rw [F.neg_mul F.one (R m k), F.one_mul, F.neg_mul, F.mul_neg, F.neg_neg]
    unfold matSub
    rw [hsc]
  rw [hcol_eq] at hbound
  exact hbound

/-- Exact Unscaled O(d) Procrustes Lower Bound:
    `||R - diag(sigma)||_F^2 >= sum_k (1 - sigma_k)^2` for all `R ∈ O(d)` and `sigma_k >= 0`. -/
theorem unscaled_orth_procrustes_diag_lower_bound (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (sigma : Fin d → F.R) (hsg : ∀ k, F.le F.zero (sigma k)) :
    F.le (finSum F d (fun k => F.mul (F.sub F.one (sigma k)) (F.sub F.one (sigma k))))
         (frobSq F d d (matSub F R (matDiag F d sigma))) := by
  have hsc : frobSq F d d (matSub F R (matDiag F d sigma)) =
      frobSq F d d (matSub F (matScale F F.one R) (matDiag F d sigma)) :=
    frobSq_congr F d d _ _ (fun i j => by unfold matSub matScale; rw [F.one_mul])
  rw [hsc]
  unfold frobSq
  rw [finSum_swap F d d]
  exact finSum_le_finSum F d _ _ (fun k =>
    scaled_orth_diag_col_ge_sub_sq_nonneg F d R hR F.one (Or.inl F.zero_lt_one) sigma k (hsg k))

/-- Exact Quantitative Scaled O(d) Procrustes Lower-Bound Obstruction (Diagonal Gauge):
    For ANY scalar `s`, ANY orthogonal `R ∈ O(d)`, ANY nonnegative `sigma`, and ANY two
    distinct modes `p ≠ q`,
      `2 * ||s R - diag(sigma)||_F^2 >= (sigma_p - sigma_q)^2`. -/
theorem scaled_orth_procrustes_diag_lower_bound (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (s : F.R) (sigma : Fin d → F.R) (hsg : ∀ k, F.le F.zero (sigma k))
    (p q : Fin d) (hpq : p ≠ q) :
    F.le (F.mul (F.sub (sigma p) (sigma q)) (F.sub (sigma p) (sigma q)))
         (F.mul (F.ofNat 2) (frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma)))) := by
  let colErr : Fin d → F.R := fun k =>
    finSum F d (fun m =>
      F.mul (matSub F (matScale F s R) (matDiag F d sigma) m k)
            (matSub F (matScale F s R) (matDiag F d sigma) m k))
  have hfrob : frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma)) = finSum F d colErr := by
    unfold frobSq
    exact finSum_swap F d d _
  have hcol_nonneg : ∀ k, F.le F.zero (colErr k) := fun k =>
    finSum_nonneg F d _ (fun m => F.sq_nonneg _)
  have htwo_cols : F.le (F.add (colErr p) (colErr q)) (finSum F d colErr) :=
    finSum_ge_two_terms F d colErr hcol_nonneg p q hpq
  rw [hfrob]
  rcases F.lt_total s F.zero with hneg | heq | hpos
  · have hp := scaled_orth_diag_col_ge_sub_sq_nonpos F d R hR s (Or.inl hneg) sigma p (hsg p)
    have hq := scaled_orth_diag_col_ge_sub_sq_nonpos F d R hR s (Or.inl hneg) sigma q (hsg q)
    have hsum := F.le_trans _ _ _ (F.add_le_add _ _ _ _ hp hq) htwo_cols
    have hmul := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl F.two_pos) hsum
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq (F.neg s) (sigma p) (sigma q)) hmul
  · have hp := scaled_orth_diag_col_ge_sub_sq_nonneg F d R hR s (Or.inr heq.symm) sigma p (hsg p)
    have hq := scaled_orth_diag_col_ge_sub_sq_nonneg F d R hR s (Or.inr heq.symm) sigma q (hsg q)
    have hsum := F.le_trans _ _ _ (F.add_le_add _ _ _ _ hp hq) htwo_cols
    have hmul := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl F.two_pos) hsum
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq s (sigma p) (sigma q)) hmul
  · have hp := scaled_orth_diag_col_ge_sub_sq_nonneg F d R hR s (Or.inl hpos) sigma p (hsg p)
    have hq := scaled_orth_diag_col_ge_sub_sq_nonneg F d R hR s (Or.inl hpos) sigma q (hsg q)
    have hsum := F.le_trans _ _ _ (F.add_le_add _ _ _ _ hp hq) htwo_cols
    have hmul := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl F.two_pos) hsum
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq s (sigma p) (sigma q)) hmul

/-- General SVD-Factored Anisotropic Gauge O(d) Procrustes Obstruction on Representations:
    For ANY column-orthonormal representation `W : Mat F m d` (`W^T W = I_d`), ANY
    SVD-factored anisotropic gauge `A = U diag(sigma) V^T` (`U, V ∈ O(d)`, `sigma >= 0`),
    ANY scalar `s`, and ANY orthogonal Procrustes map `R ∈ O(d)`:
      `2 * ||W (s R) - W A||_F^2 >= (sigma_p - sigma_q)^2`
    and in particular `||W (s R) - W A||_F^2 > 0` whenever `sigma_p ≠ sigma_q`. -/
theorem scaled_orth_procrustes_svd_obstruction (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (hW : HasOrthonormalCols F m d W)
    (U V : Mat F d d) (hU : IsOrthogonal F d U) (hV : IsOrthogonal F d V)
    (sigma : Fin d → F.R) (hsg : ∀ k, F.le F.zero (sigma k))
    (p q : Fin d) (hpq : p ≠ q)
    (s : F.R) (R : Mat F d d) (hR : IsOrthogonal F d R) :
    F.le (F.mul (F.sub (sigma p) (sigma q)) (F.sub (sigma p) (sigma q)))
      (F.mul (F.ofNat 2)
        (frobSq F m d
          (matSub F (matMul F m d d W (matScale F s R))
                    (matMul F m d d W
                      (matMul F d d d U (matMul F d d d (matDiag F d sigma) (matTranspose F V))))))) := by
  let A : Mat F d d := matMul F d d d U (matMul F d d d (matDiag F d sigma) (matTranspose F V))
  let R' : Mat F d d := matMul F d d d (matTranspose F U) (matMul F d d d R V)
  have hR' : IsOrthogonal F d R' :=
    orth_mul F d (matTranspose F U) (matMul F d d d R V) (orth_transpose F d U hU) (orth_mul F d R V hR hV)
  have hstripW :
      frobSq F m d (matSub F (matMul F m d d W (matScale F s R)) (matMul F m d d W A)) =
      frobSq F d d (matSub F (matScale F s R) A) := by
    have h1 :
        frobSq F m d (matSub F (matMul F m d d W (matScale F s R)) (matMul F m d d W A)) =
        frobSq F m d (matMul F m d d W (matSub F (matScale F s R) A)) :=
      frobSq_congr F m d _ _ (fun i j => (matMul_sub_right F m d d W (matScale F s R) A i j).symm)
    rw [h1, frobSq_orth_left F m d d W hW]
  have hconj :
      frobSq F d d (matSub F (matScale F s R) A) =
      frobSq F d d (matSub F (matScale F s R') (matDiag F d sigma)) := by
    rw [← frobSq_orth_left F d d d (matTranspose F U) (orth_transpose F d U hU).1
           (matSub F (matScale F s R) A)]
    rw [← frobSq_orth_right F d d d
           (matMul F d d d (matTranspose F U) (matSub F (matScale F s R) A))
           (matTranspose F V) (orth_transpose F d V hV).1]
    apply frobSq_congr
    intro i j
    rw [matTranspose_transpose]
    have hL :
        matMul F d d d (matMul F d d d (matTranspose F U) (matSub F (matScale F s R) A)) V i j =
        matSub F
          (matMul F d d d (matMul F d d d (matTranspose F U) (matScale F s R)) V)
          (matMul F d d d (matMul F d d d (matTranspose F U) A) V) i j := by
      have hsub :
          matMul F d d d (matMul F d d d (matTranspose F U) (matSub F (matScale F s R) A)) V i j =
          matMul F d d d (matSub F (matMul F d d d (matTranspose F U) (matScale F s R))
                                   (matMul F d d d (matTranspose F U) A)) V i j :=
        matMul_congr F d d d _ _ V V
          (fun a b => matMul_sub_right F d d d (matTranspose F U) (matScale F s R) A a b)
          (fun _ _ => rfl) i j
      rw [hsub, matMul_sub_left]
    have hterm1 :
        matMul F d d d (matMul F d d d (matTranspose F U) (matScale F s R)) V i j =
        matScale F s R' i j := by
      have hs1 :
          matMul F d d d (matMul F d d d (matTranspose F U) (matScale F s R)) V i j =
          matMul F d d d (matScale F s (matMul F d d d (matTranspose F U) R)) V i j :=
        matMul_congr F d d d _ _ V V
          (fun a b => matMul_scale_right F d d d s (matTranspose F U) R a b)
          (fun _ _ => rfl) i j
      rw [hs1, matMul_scale_left]
      unfold matScale
      apply congrArg (fun u => F.mul s u)
      exact matMul_assoc F d d d d (matTranspose F U) R V i j
    have hterm2 :
        matMul F d d d (matMul F d d d (matTranspose F U) A) V i j =
        matDiag F d sigma i j := by
      have ha1 : ∀ a b,
          matMul F d d d (matTranspose F U) A a b =
          matMul F d d d (matDiag F d sigma) (matTranspose F V) a b := by
        intro a b
        change matMul F d d d (matTranspose F U)
          (matMul F d d d U (matMul F d d d (matDiag F d sigma) (matTranspose F V))) a b = _
        rw [← matMul_assoc]
        have hu1 :
            matMul F d d d (matMul F d d d (matTranspose F U) U)
              (matMul F d d d (matDiag F d sigma) (matTranspose F V)) a b =
            matMul F d d d (matId F d)
              (matMul F d d d (matDiag F d sigma) (matTranspose F V)) a b :=
          matMul_congr F d d d _ _ _ _ hU.1 (fun _ _ => rfl) a b
        rw [hu1, matMul_id_left]
      have hmul_a :
          matMul F d d d (matMul F d d d (matTranspose F U) A) V i j =
          matMul F d d d (matMul F d d d (matDiag F d sigma) (matTranspose F V)) V i j :=
        matMul_congr F d d d _ _ V V ha1 (fun _ _ => rfl) i j
      rw [hmul_a, matMul_assoc]
      have hv1 :
          matMul F d d d (matDiag F d sigma) (matMul F d d d (matTranspose F V) V) i j =
          matMul F d d d (matDiag F d sigma) (matId F d) i j :=
        matMul_congr F d d d (matDiag F d sigma) (matDiag F d sigma) _ _ (fun _ _ => rfl) hV.1 i j
      rw [hv1, matMul_id_right]
    have hfull :
        matSub F
          (matMul F d d d (matMul F d d d (matTranspose F U) (matScale F s R)) V)
          (matMul F d d d (matMul F d d d (matTranspose F U) A) V) i j =
        matSub F (matScale F s R') (matDiag F d sigma) i j := by
      unfold matSub
      rw [hterm1, hterm2]
    rw [hL, hfull]
  rw [hstripW, hconj]
  exact scaled_orth_procrustes_diag_lower_bound F d R' hR'.1 s sigma hsg p q hpq

/-- Strict positivity corollary: whenever `sigma_p ≠ sigma_q`, EVERY scaled orthogonal
    Procrustes candidate `s R` (`R ∈ O(d)`) incurs strictly positive Frobenius error. -/
theorem scaled_orth_procrustes_strictly_positive (F : OrderedCharZeroField) (d : Nat)
    (R : Mat F d d) (hR : HasOrthonormalCols F d d R)
    (s : F.R) (sigma : Fin d → F.R) (hsg : ∀ k, F.le F.zero (sigma k))
    (p q : Fin d) (hpq : p ≠ q) (haniso : sigma p ≠ sigma q) :
    F.lt F.zero (frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma))) := by
  have hlb := scaled_orth_procrustes_diag_lower_bound F d R hR s sigma hsg p q hpq
  have hdiff_ne : F.sub (sigma p) (sigma q) ≠ F.zero := F.sub_ne_zero_of_ne (sigma p) (sigma q) haniso
  have hpos_sq : F.lt F.zero (F.mul (F.sub (sigma p) (sigma q)) (F.sub (sigma p) (sigma q))) :=
    F.sq_pos_of_ne_zero _ hdiff_ne
  have h2pos : F.lt F.zero (F.mul (F.ofNat 2) (frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma)))) :=
    F.lt_of_lt_of_le F.zero _ _ hpos_sq hlb
  have hinv2 : F.lt F.zero (F.inv (F.ofNat 2)) := F.inv_pos_of_pos (F.ofNat 2) F.two_pos
  have hmul := F.lt_mul_pos (F.inv (F.ofNat 2)) _ hinv2 h2pos
  rw [← F.mul_assoc, F.inv_mul_cancel (F.ofNat 2) (F.ne_zero_of_pos _ F.two_pos), F.one_mul] at hmul
  exact hmul

/-- Exact Whitened / Oblique Quotient Zero-Error Recovery:
    Multiplying the gauge-transformed representation `W A` by the exact oblique quotient
    `A^{-1}` achieves identically ZERO Frobenius error. -/
theorem oblique_quotient_zero_error (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (A Ainv : Mat F d d) (hinv : IsInvertiblePair F d A Ainv) :
    frobSq F m d (matSub F (matMul F m d d (matMul F m d d W A) Ainv) W) = F.zero := by
  have heq : ∀ i j, matMul F m d d (matMul F m d d W A) Ainv i j = W i j := by
    intro i j
    rw [matMul_assoc]
    have h1 : matMul F m d d W (matMul F d d d A Ainv) i j =
        matMul F m d d W (matId F d) i j :=
      matMul_congr F m d d W W (matMul F d d d A Ainv) (matId F d) (fun _ _ => rfl) hinv.1 i j
    rw [h1, matMul_id_right]
  have hz : frobSq F m d (matSub F (matMul F m d d (matMul F m d d W A) Ainv) W) =
      frobSq F m d (matSub F W W) :=
    frobSq_congr F m d _ _ (fun i j => by unfold matSub; rw [heq i j])
  rw [hz, frobSq_sub_self]

/-- Exact Whitened Procrustes Zero-Error Recovery (`W_white = Sigma_X^{-1/2} R_0 Sigma_Y^{1/2}`):
    Given source `X = W D_X` and target `Y = W R_0 D_Y` with invertible scales `(D_X, D_Xinv)`,
    the whitened oblique map `T_white = D_Xinv R_0 D_Y` achieves ZERO Frobenius error `||X T_white - Y||_F^2 = 0`. -/
theorem whitened_procrustes_zero_error (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (DX DXinv DY R0 : Mat F d d) (hDX : IsInvertiblePair F d DX DXinv) :
    frobSq F m d
      (matSub F
        (matMul F m d d (matMul F m d d W DX) (matMul F d d d DXinv (matMul F d d d R0 DY)))
        (matMul F m d d W (matMul F d d d R0 DY))) = F.zero := by
  let B : Mat F d d := matMul F d d d R0 DY
  have heq : ∀ i j,
      matMul F m d d (matMul F m d d W DX) (matMul F d d d DXinv B) i j =
      matMul F m d d W B i j := by
    intro i j
    rw [matMul_assoc]
    have h1 :
        matMul F m d d W (matMul F d d d DX (matMul F d d d DXinv B)) i j =
        matMul F m d d W (matMul F d d d (matMul F d d d DX DXinv) B) i j :=
      matMul_congr F m d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F d d d d DX DXinv B a b).symm) i j
    rw [h1]
    have h2 :
        matMul F m d d W (matMul F d d d (matMul F d d d DX DXinv) B) i j =
        matMul F m d d W (matMul F d d d (matId F d) B) i j :=
      matMul_congr F m d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F d d d _ _ _ _ hDX.1 (fun _ _ => rfl) a b) i j
    rw [h2]
    exact matMul_congr F m d d _ _ _ _ (fun _ _ => rfl) (fun a b => matMul_id_left F d d B a b) i j
  have hz :
      frobSq F m d
        (matSub F
          (matMul F m d d (matMul F m d d W DX) (matMul F d d d DXinv B))
          (matMul F m d d W B)) =
      frobSq F m d (matSub F (matMul F m d d W B) (matMul F m d d W B)) :=
    frobSq_congr F m d _ _ (fun i j => by unfold matSub; rw [heq i j])
  rw [hz, frobSq_sub_self]

-- ==========================================================================
-- Part 3: Isotropic (mKNN) vs. Readout-Pullback (M*) Sensitivity Separation
-- ==========================================================================

/-- Isotropic squared Euclidean distance `||W^T (u - v)||_2^2` in representation space `W`. -/
def isoSqDist (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (u v : Fin m → F.R) : F.R :=
  sqNorm F d (matVec F d m (matTranspose F W) (fun i => F.sub (u i) (v i)))

/-- Readout-pullback squared distance `||(W' W^T) (u - v)||_2^2` induced by `M* = W W'^T`. -/
def readoutPullbackSqDist (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (u v : Fin m → F.R) : F.R :=
  sqNorm F n (matVec F n m (matMul F n d m W' (matTranspose F W)) (fun i => F.sub (u i) (v i)))

/-- Exact GL(d) Gauge Invariance of the Readout-Pullback Metric:
    For ANY invertible gauge `(A, Ainv)`, `readoutPullbackSqDist` is IDENTICAL on `(W A, W' A^{-T})`
    and `(W, W')` for ALL pairs `(u, v)`. -/
theorem readoutPullbackSqDist_gl_gauge_invariant (F : OrderedCharZeroField) (m n d : Nat)
    (W : Mat F m d) (W' : Mat F n d) (A Ainv : Mat F d d)
    (hinv : IsInvertiblePair F d A Ainv) (u v : Fin m → F.R) :
    readoutPullbackSqDist F m n d (matMul F m d d W A)
      (matMul F n d d W' (matTranspose F Ainv)) u v =
    readoutPullbackSqDist F m n d W W' u v := by
  have hmat : ∀ i j,
      matMul F n d m (matMul F n d d W' (matTranspose F Ainv))
        (matTranspose F (matMul F m d d W A)) i j =
      matMul F n d m W' (matTranspose F W) i j := by
    intro i j
    have htr := gl_dual_factorization_invariant F m n d W W' A Ainv hinv j i
    have hL :
        matMul F n d m (matMul F n d d W' (matTranspose F Ainv))
          (matTranspose F (matMul F m d d W A)) i j =
        matTranspose F (matMul F m d n (matMul F m d d W A)
          (matTranspose F (matMul F n d d W' (matTranspose F Ainv)))) i j := by
      rw [matTranspose_mul]
      rfl
    have hR :
        matMul F n d m W' (matTranspose F W) i j =
        matTranspose F (matMul F m d n W (matTranspose F W')) i j := by
      rw [matTranspose_mul]
      rfl
    rw [hL, hR]
    exact htr
  unfold readoutPullbackSqDist sqNorm dotProd matVec
  apply finSum_congr
  intro i
  have hv :
      finSum F m (fun j =>
        F.mul (matMul F n d m (matMul F n d d W' (matTranspose F Ainv))
                (matTranspose F (matMul F m d d W A)) i j) (F.sub (u j) (v j))) =
      finSum F m (fun j =>
        F.mul (matMul F n d m W' (matTranspose F W) i j) (F.sub (u j) (v j))) :=
    finSum_congr F m _ _ (fun j => by rw [hmat i j])
  rw [hv]

/-- 2D diagonal helper vector `[a, b]`. -/
def vec2 (F : OrderedCharZeroField) (a b : F.R) : Fin 2 → F.R
  | ⟨0, _⟩ => a
  | ⟨1, _⟩ => b

theorem finSum_two (F : OrderedCharZeroField) (f : Fin 2 → F.R) :
    finSum F 2 f = F.add (f ⟨0, by omega⟩) (f ⟨1, by omega⟩) := by
  change F.add (F.add F.zero (f ⟨0, by omega⟩)) (f ⟨1, by omega⟩) =
    F.add (f ⟨0, by omega⟩) (f ⟨1, by omega⟩)
  rw [F.zero_add]

theorem diag2_inv_pair (F : OrderedCharZeroField) (alpha beta : F.R)
    (ha : alpha ≠ F.zero) (hb : beta ≠ F.zero) :
    IsInvertiblePair F 2
      (matDiag F 2 (vec2 F alpha beta))
      (matDiag F 2 (vec2 F (F.inv alpha) (F.inv beta))) := by
  have hmul : ∀ u v : Fin 2 → F.R, (∀ k, F.mul (u k) (v k) = F.one) →
      ∀ i j : Fin 2, matMul F 2 2 2 (matDiag F 2 u) (matDiag F 2 v) i j = matId F 2 i j := by
    intro u v huv i j
    unfold matMul matDiag matId
    have hstep :
        finSum F 2 (fun k => F.mul (F.mul (u i) (kronDelta F i k)) (F.mul (v k) (kronDelta F k j))) =
        finSum F 2 (fun k => F.mul (kronDelta F k i) (F.mul (F.mul (u i) (v k)) (kronDelta F k j))) := by
      apply finSum_congr
      intro k
      rw [kronDelta_symm F i k, F.mul_comm (u i) (kronDelta F k i), F.mul_assoc (kronDelta F k i),
          ← F.mul_assoc (u i) (v k) (kronDelta F k j)]
    rw [hstep, finSum_kronDelta_left F 2 i (fun k => F.mul (F.mul (u i) (v k)) (kronDelta F k j)),
        huv i, F.one_mul]
  constructor
  · apply hmul
    intro k
    match k with
    | ⟨0, _⟩ => exact F.mul_inv_cancel alpha ha
    | ⟨1, _⟩ => exact F.mul_inv_cancel beta hb
  · apply hmul
    intro k
    match k with
    | ⟨0, _⟩ => exact F.inv_mul_cancel alpha ha
    | ⟨1, _⟩ => exact F.inv_mul_cancel beta hb

/-- Orthogonal Right-Invariance of Isotropic Squared Distance:
    Replacing `W` by `W R` for ANY orthogonal `R ∈ O(d)` leaves ALL pairwise isotropic
    Euclidean distances `|| (W R)^T (u - v) ||_2^2` identically invariant (even if `W'` is
    NOT co-rotated, which breaks the readout `M* = W R W'^T ≠ W W'^T`). -/
theorem isoSqDist_orth_right_invariant (F : OrderedCharZeroField) (m d : Nat)
    (W : Mat F m d) (R : Mat F d d) (hR : IsOrthogonal F d R) (u v : Fin m → F.R) :
    isoSqDist F m d (matMul F m d d W R) u v = isoSqDist F m d W u v := by
  let diff : Fin m → F.R := fun i => F.sub (u i) (v i)
  let z : Fin d → F.R := matVec F d m (matTranspose F W) diff
  have hvec : ∀ k : Fin d,
      matVec F d m (matTranspose F (matMul F m d d W R)) diff k =
      matVec F d d (matTranspose F R) z k := by
    intro k
    unfold matVec matTranspose matMul
    have h1 :
        finSum F m (fun i => F.mul (finSum F d (fun j => F.mul (W i j) (R j k))) (diff i)) =
        finSum F m (fun i => finSum F d (fun j => F.mul (R j k) (F.mul (W i j) (diff i)))) := by
      apply finSum_congr
      intro i
      rw [← finSum_smul_right]
      apply finSum_congr
      intro j
      rw [F.mul_comm (W i j) (R j k), F.mul_assoc]
    rw [h1, finSum_swap F m d]
    apply finSum_congr
    intro j
    rw [finSum_smul]
    rfl
  have hcol : HasOrthonormalCols F d d (matTranspose F R) := (orth_transpose F d R hR).1
  unfold isoSqDist sqNorm dotProd
  have hL :
      finSum F d (fun k =>
        F.mul (matVec F d m (matTranspose F (matMul F m d d W R)) diff k)
              (matVec F d m (matTranspose F (matMul F m d d W R)) diff k)) =
      finSum F d (fun k =>
        F.mul (matVec F d d (matTranspose F R) z k) (matVec F d d (matTranspose F R) z k)) :=
    finSum_congr F d _ _ (fun k => by rw [hvec k])
  rw [hL]
  unfold matVec
  have hexp :
      finSum F d (fun k =>
        F.mul (finSum F d (fun a => F.mul (matTranspose F R k a) (z a)))
              (finSum F d (fun b => F.mul (matTranspose F R k b) (z b)))) =
      finSum F d (fun k =>
        finSum F d (fun a =>
          finSum F d (fun b =>
            F.mul (F.mul (matTranspose F R k a) (matTranspose F R k b)) (F.mul (z a) (z b))))) := by
    apply finSum_congr
    intro k
    rw [← finSum_smul_right]
    apply finSum_congr
    intro a
    rw [← finSum_smul]
    apply finSum_congr
    intro b
    rw [F.mul_assoc (matTranspose F R k a) (z a),
        ← F.mul_assoc (z a) (matTranspose F R k b) (z b),
        F.mul_comm (z a) (matTranspose F R k b),
        F.mul_assoc (matTranspose F R k b) (z a) (z b),
        ← F.mul_assoc (matTranspose F R k a) (matTranspose F R k b)]
  rw [hexp, finSum_swap F d d]
  have h2 :
      finSum F d (fun a =>
        finSum F d (fun k =>
          finSum F d (fun b =>
            F.mul (F.mul (matTranspose F R k a) (matTranspose F R k b)) (F.mul (z a) (z b))))) =
      finSum F d (fun a =>
        finSum F d (fun b =>
          F.mul (kronDelta F a b) (F.mul (z a) (z b)))) := by
    apply finSum_congr
    intro a
    rw [finSum_swap F d d]
    apply finSum_congr
    intro b
    rw [finSum_smul_right]
    have hab : finSum F d (fun k => F.mul (matTranspose F R k a) (matTranspose F R k b)) =
        kronDelta F a b := hcol a b
    rw [hab]
  rw [h2]
  apply finSum_congr
  intro a
  have h3 :
      finSum F d (fun b => F.mul (kronDelta F a b) (F.mul (z a) (z b))) =
      finSum F d (fun b => F.mul (kronDelta F b a) (F.mul (z a) (z b))) :=
    finSum_congr F d _ _ (fun b => by rw [kronDelta_symm])
  rw [h3, finSum_kronDelta_left F d a (fun b => F.mul (z a) (z b))]
  rfl

/-- Parametric Isotropic 1-NN Inversion (mKNN Mechanism Witness) Under Readout-Preserving GL(2) Gauge:
    For ANY `alpha, beta, r1, r2 > 0` with `r1 < r2` and `beta * r2 < alpha * r1`,
    passing from `(I_2, I_2)` to `(I_2 * A, I_2 * A^{-T})` (`A = diag(alpha, beta)`) preserves
    EVERY bilinear readout and EVERY readout-pullback distance identically, while strictly
    inverting the isotropic 1-nearest neighbor of the origin `(0,0)` over 2 candidates `(r1, 0)` and `(0, r2)`. -/
theorem isotropic_nn_inversion_under_gl_gauge (F : OrderedCharZeroField)
    (alpha beta r1 r2 : F.R)
    (ha : F.lt F.zero alpha) (hb : F.lt F.zero beta)
    (hr1 : F.lt F.zero r1) (hr2 : F.lt F.zero r2)
    (h12 : F.lt r1 r2) (hflip : F.lt (F.mul beta r2) (F.mul alpha r1)) :
    (∀ x y,
      bilinearReadout F 2 2 2
        (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F alpha beta)))
        (matMul F 2 2 2 (matId F 2) (matTranspose F (matDiag F 2 (vec2 F (F.inv alpha) (F.inv beta)))))
        x y =
      bilinearReadout F 2 2 2 (matId F 2) (matId F 2) x y) ∧
    (∀ u v,
      readoutPullbackSqDist F 2 2 2
        (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F alpha beta)))
        (matMul F 2 2 2 (matId F 2) (matTranspose F (matDiag F 2 (vec2 F (F.inv alpha) (F.inv beta)))))
        u v =
      readoutPullbackSqDist F 2 2 2 (matId F 2) (matId F 2) u v) ∧
    F.lt (isoSqDist F 2 2 (matId F 2) (vec2 F F.zero F.zero) (vec2 F r1 F.zero))
         (isoSqDist F 2 2 (matId F 2) (vec2 F F.zero F.zero) (vec2 F F.zero r2)) ∧
    F.lt (isoSqDist F 2 2 (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F alpha beta)))
            (vec2 F F.zero F.zero) (vec2 F F.zero r2))
         (isoSqDist F 2 2 (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F alpha beta)))
            (vec2 F F.zero F.zero) (vec2 F r1 F.zero)) := by
  have hinv := diag2_inv_pair F alpha beta (F.ne_zero_of_pos alpha ha) (F.ne_zero_of_pos beta hb)
  have hsq_lt : ∀ x y : F.R, F.lt F.zero x → F.lt F.zero y → F.lt x y →
      F.lt (F.mul x x) (F.mul y y) := by
    intro x y hx hy hxy
    have h1 := F.mul_lt_mul_of_pos_left x x y hx hxy
    have h2 := F.mul_lt_mul_of_pos_left y x y hy hxy
    rw [F.mul_comm y x] at h2
    exact F.lt_trans _ _ _ h1 h2
  have hiso_diag : ∀ (d0 d1 v0 v1 : F.R),
      isoSqDist F 2 2 (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F d0 d1)))
        (vec2 F F.zero F.zero) (vec2 F v0 v1) =
      F.add (F.mul (F.mul d0 v0) (F.mul d0 v0)) (F.mul (F.mul d1 v1) (F.mul d1 v1)) := by
    intro d0 d1 v0 v1
    unfold isoSqDist sqNorm dotProd matVec
    rw [finSum_two, finSum_two, finSum_two]
    have hmat_id : ∀ i j : Fin 2,
        matTranspose F (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F d0 d1))) i j =
        matDiag F 2 (vec2 F d0 d1) j i := by
      intro i j
      unfold matTranspose
      exact matMul_id_left F 2 2 (matDiag F 2 (vec2 F d0 d1)) j i
    rw [hmat_id ⟨0, by omega⟩ ⟨0, by omega⟩, hmat_id ⟨0, by omega⟩ ⟨1, by omega⟩,
        hmat_id ⟨1, by omega⟩ ⟨0, by omega⟩, hmat_id ⟨1, by omega⟩ ⟨1, by omega⟩]
    have h00 : matDiag F 2 (vec2 F d0 d1) ⟨0, by omega⟩ ⟨0, by omega⟩ = d0 := by
      unfold matDiag; rw [kronDelta_self, F.mul_one]; rfl
    have h10 : matDiag F 2 (vec2 F d0 d1) ⟨1, by omega⟩ ⟨0, by omega⟩ = F.zero := by
      unfold matDiag
      rw [kronDelta_ne F ⟨1, by omega⟩ ⟨0, by omega⟩ (by intro h; exact Nat.zero_ne_one (congrArg Fin.val h).symm), F.mul_zero]
    have h01 : matDiag F 2 (vec2 F d0 d1) ⟨0, by omega⟩ ⟨1, by omega⟩ = F.zero := by
      unfold matDiag
      rw [kronDelta_ne F ⟨0, by omega⟩ ⟨1, by omega⟩ (by intro h; exact Nat.zero_ne_one (congrArg Fin.val h)), F.mul_zero]
    have h11 : matDiag F 2 (vec2 F d0 d1) ⟨1, by omega⟩ ⟨1, by omega⟩ = d1 := by
      unfold matDiag; rw [kronDelta_self, F.mul_one]; rfl
    rw [h00, h10, h01, h11]
    change F.add
      (F.mul (F.add (F.mul d0 (F.sub F.zero v0)) (F.mul F.zero (F.sub F.zero v1)))
             (F.add (F.mul d0 (F.sub F.zero v0)) (F.mul F.zero (F.sub F.zero v1))))
      (F.mul (F.add (F.mul F.zero (F.sub F.zero v0)) (F.mul d1 (F.sub F.zero v1)))
             (F.add (F.mul F.zero (F.sub F.zero v0)) (F.mul d1 (F.sub F.zero v1)))) = _
    unfold OrderedCharZeroField.sub
    rw [F.zero_add, F.zero_add, F.zero_mul, F.zero_mul, F.add_zero, F.zero_add,
        F.mul_neg, F.mul_neg, F.neg_mul, F.mul_neg, F.neg_neg,
        F.neg_mul, F.mul_neg, F.neg_neg]
  have hiso_id : ∀ (v0 v1 : F.R),
      isoSqDist F 2 2 (matId F 2) (vec2 F F.zero F.zero) (vec2 F v0 v1) =
      F.add (F.mul v0 v0) (F.mul v1 v1) := by
    intro v0 v1
    have hsame : ∀ i j : Fin 2,
        matId F 2 i j = matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F F.one F.one)) i j := by
      intro i j
      rw [matMul_id_left]
      unfold matDiag matId
      match i with
      | ⟨0, _⟩ => exact (F.one_mul _).symm
      | ⟨1, _⟩ => exact (F.one_mul _).symm
    have heq : isoSqDist F 2 2 (matId F 2) (vec2 F F.zero F.zero) (vec2 F v0 v1) =
        isoSqDist F 2 2 (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F F.one F.one)))
          (vec2 F F.zero F.zero) (vec2 F v0 v1) := by
      unfold isoSqDist sqNorm dotProd matVec matTranspose
      apply finSum_congr
      intro i
      have hv :
          finSum F 2 (fun j => F.mul (matId F 2 j i) (F.sub (vec2 F F.zero F.zero j) (vec2 F v0 v1 j))) =
          finSum F 2 (fun j => F.mul (matMul F 2 2 2 (matId F 2) (matDiag F 2 (vec2 F F.one F.one)) j i)
                                     (F.sub (vec2 F F.zero F.zero j) (vec2 F v0 v1 j))) :=
        finSum_congr F 2 _ _ (fun j => by rw [hsame j i])
      rw [hv]
    rw [heq, hiso_diag F.one F.one v0 v1, F.one_mul, F.one_mul]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x y
    exact gl_dual_bilinear_readout_invariant F 2 2 2 (matId F 2) (matId F 2)
      (matDiag F 2 (vec2 F alpha beta)) (matDiag F 2 (vec2 F (F.inv alpha) (F.inv beta))) hinv x y
  · intro u v
    exact readoutPullbackSqDist_gl_gauge_invariant F 2 2 2 (matId F 2) (matId F 2)
      (matDiag F 2 (vec2 F alpha beta)) (matDiag F 2 (vec2 F (F.inv alpha) (F.inv beta))) hinv u v
  · rw [hiso_id r1 F.zero, hiso_id F.zero r2, F.zero_mul, F.add_zero, F.zero_add]
    exact hsq_lt r1 r2 hr1 hr2 h12
  · rw [hiso_diag alpha beta F.zero r2, hiso_diag alpha beta r1 F.zero,
        F.mul_zero, F.zero_mul, F.mul_zero, F.zero_mul, F.zero_add, F.add_zero]
    exact hsq_lt (F.mul beta r2) (F.mul alpha r1)
      (F.lt_mul_pos beta r2 hb hr2) (F.lt_mul_pos alpha r1 ha hr1) hflip

def witnessW1 : Mat qField 2 2 := matId qField 2

def witnessA : Mat qField 2 2 :=
  matDiag qField 2 (vec2 qField (QRat.ofInt 4) (QRat.ofInt 1))

def witnessAinv : Mat qField 2 2 :=
  matDiag qField 2 (vec2 qField (qField.inv (QRat.ofInt 4)) (qField.inv (QRat.ofInt 1)))

def witnessW2 : Mat qField 2 2 := matMul qField 2 2 2 witnessW1 witnessA

def witnessW2' : Mat qField 2 2 := matMul qField 2 2 2 witnessW1 (matTranspose qField witnessAinv)

def witnessFlip : Mat qField 2 2 :=
  matDiag qField 2 (vec2 qField (QRat.ofInt 1) (QRat.ofInt (-1)))

def witnessW3 : Mat qField 2 2 := matMul qField 2 2 2 witnessW1 witnessFlip

def witnessP0 : Fin 2 → qField.R := vec2 qField (QRat.ofInt 0) (QRat.ofInt 0)
def witnessP1 : Fin 2 → qField.R := vec2 qField (QRat.ofInt 1) (QRat.ofInt 0)
def witnessP2 : Fin 2 → qField.R := vec2 qField (QRat.ofInt 0) (QRat.ofInt 2)

/-- Concrete Rational (`qField`) Dual Separation Witness:
    Simultaneously proves:
      (1) `GL(2)` anisotropic gauge `A = diag(4, 1)` preserves readout `M*` identically
          and incurs `2 ||s R - A||_F^2 >= 9` for EVERY scaled orthogonal `s R` (`R ∈ O(2)`),
          whereas the exact oblique quotient `A^{-1}` achieves `0` Frobenius error;
      (2) False-negative isotropic 1-NN inversion (mKNN mechanism witness): isotropic 1-NN of
          `(0,0)` over 2 candidates flips from `(1,0)` to `(0,2)` at `0` readout error
          (while readout-pullback distances remain identically invariant);
      (3) False-positive isotropic-distance blindness (mKNN mechanism witness): distinct
          orthogonally reflected encoder `W3 = W1 * diag(1, -1)` (with unrotated readout `W1`)
          has 100% identical isotropic pairwise distances to `W1` for ALL `(u, v)`, yet incurs
          readout error `||M*_3 - M*_1||_F^2 = 4 > 0` and fails symmetric Gram realizability. -/
theorem isotropic_vs_readout_separation_witness_q :
    (∀ x y, bilinearReadout qField 2 2 2 witnessW2 witnessW2' x y =
            bilinearReadout qField 2 2 2 witnessW1 witnessW1 x y) ∧
    (∀ (s : qField.R) (R : Mat qField 2 2), IsOrthogonal qField 2 R →
      qField.le (QRat.ofInt 9)
        (qField.mul (qField.ofNat 2)
          (frobSq qField 2 2 (matSub qField (matScale qField s R) witnessA)))) ∧
    frobSq qField 2 2 (matSub qField (matMul qField 2 2 2 witnessW2 witnessAinv) witnessW1) =
      qField.zero ∧
    (qField.lt (isoSqDist qField 2 2 witnessW1 witnessP0 witnessP1)
               (isoSqDist qField 2 2 witnessW1 witnessP0 witnessP2) ∧
     qField.lt (isoSqDist qField 2 2 witnessW2 witnessP0 witnessP2)
               (isoSqDist qField 2 2 witnessW2 witnessP0 witnessP1)) ∧
    ((∀ u v, isoSqDist qField 2 2 witnessW3 u v = isoSqDist qField 2 2 witnessW1 u v) ∧
     frobSq qField 2 2
       (matSub qField (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1))
                      (matMul qField 2 2 2 witnessW1 (matTranspose qField witnessW1))) =
       QRat.ofInt 4 ∧
     qField.lt qField.zero (QRat.ofInt 4) ∧
     ∀ (k : Nat) (U : Mat qField 2 k),
       ¬ (∀ i j, matMul qField 2 k 2 U (matTranspose qField U) i j =
                 matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i j)) := by
  have h4pos : qField.lt qField.zero (QRat.ofInt 4) := qrat_ofInt_lt 0 4 (by omega)
  have h1pos : qField.lt qField.zero (QRat.ofInt 1) := qrat_ofInt_lt 0 1 (by omega)
  have h2pos : qField.lt qField.zero (QRat.ofInt 2) := qrat_ofInt_lt 0 2 (by omega)
  have h1lt2 : qField.lt (QRat.ofInt 1) (QRat.ofInt 2) := qrat_ofInt_lt 1 2 (by omega)
  have hflip : qField.lt (qField.mul (QRat.ofInt 1) (QRat.ofInt 2))
                         (qField.mul (QRat.ofInt 4) (QRat.ofInt 1)) := by
    rw [qrat_ofInt_mul, qrat_ofInt_mul]
    exact qrat_ofInt_lt 2 4 (by omega)
  have hinv := diag2_inv_pair qField (QRat.ofInt 4) (QRat.ofInt 1)
    (qField.ne_zero_of_pos _ h4pos) (qField.ne_zero_of_pos _ h1pos)
  have hnn := isotropic_nn_inversion_under_gl_gauge qField
    (QRat.ofInt 4) (QRat.ofInt 1) (QRat.ofInt 1) (QRat.ofInt 2)
    h4pos h1pos h1pos h2pos h1lt2 hflip
  have hflip_orth : IsOrthogonal qField 2 witnessFlip := by
    have hne : ∀ i : Fin 2, vec2 qField (QRat.ofInt 1) (QRat.ofInt (-1)) i ≠ qField.zero := by
      intro i
      match i with
      | ⟨0, _⟩ => exact qrat_ofInt_ne 1 0 (by omega)
      | ⟨1, _⟩ => exact qrat_ofInt_ne (-1) 0 (by omega)
    apply (balanced_diag_gauge_iff_orthogonal qField 2 (vec2 qField (QRat.ofInt 1) (QRat.ofInt (-1))) hne).mp
    intro i
    match i with
    | ⟨0, _⟩ =>
      change qField.mul qField.one qField.one =
        qField.mul (qField.inv qField.one) (qField.inv qField.one)
      rw [qField.inv_one]
    | ⟨1, _⟩ =>
      have hinv_m1 : qField.inv (QRat.ofInt (-1)) = QRat.ofInt (-1) := by
        have hsq : qField.mul (QRat.ofInt (-1)) (QRat.ofInt (-1)) = qField.one := by
          rw [qrat_ofInt_mul]; rfl
        have h2 := congrArg (fun u => qField.mul (qField.inv (QRat.ofInt (-1))) u) hsq
        rw [← qField.mul_assoc, qField.inv_mul_cancel (QRat.ofInt (-1)) (qrat_ofInt_ne (-1) 0 (by omega)),
            qField.one_mul (QRat.ofInt (-1)), qField.mul_one (qField.inv (QRat.ofInt (-1)))] at h2
        exact h2.symm
      change qField.mul (QRat.ofInt (-1)) (QRat.ofInt (-1)) =
        qField.mul (qField.inv (QRat.ofInt (-1))) (qField.inv (QRat.ofInt (-1)))
      rw [hinv_m1]
  have hM3_eq : ∀ i j : Fin 2,
      matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i j = witnessFlip i j := by
    intro i j
    have htr : ∀ a b : Fin 2, matTranspose qField witnessW1 a b = matId qField 2 a b := by
      intro a b
      unfold matTranspose witnessW1 matId
      exact kronDelta_symm qField b a
    have h1 : matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i j =
        matMul qField 2 2 2 witnessW3 (matId qField 2) i j :=
      matMul_congr qField 2 2 2 witnessW3 witnessW3 (matTranspose qField witnessW1) (matId qField 2)
        (fun _ _ => rfl) htr i j
    rw [h1, matMul_id_right]
    exact matMul_id_left qField 2 2 witnessFlip i j
  have hM1_eq : ∀ i j : Fin 2,
      matMul qField 2 2 2 witnessW1 (matTranspose qField witnessW1) i j = witnessW1 i j := by
    intro i j
    have htr : ∀ a b : Fin 2, matTranspose qField witnessW1 a b = matId qField 2 a b := by
      intro a b
      unfold matTranspose witnessW1 matId
      exact kronDelta_symm qField b a
    have h1 : matMul qField 2 2 2 witnessW1 (matTranspose qField witnessW1) i j =
        matMul qField 2 2 2 witnessW1 (matId qField 2) i j :=
      matMul_congr qField 2 2 2 witnessW1 witnessW1 (matTranspose qField witnessW1) (matId qField 2)
        (fun _ _ => rfl) htr i j
    rw [h1, matMul_id_right]
  refine ⟨hnn.1, ?_, ?_, ⟨hnn.2.2.1, hnn.2.2.2⟩, ⟨?_, ?_, h4pos, ?_⟩⟩
  · intro s R hR
    have hsg : ∀ k : Fin 2, qField.le qField.zero (vec2 qField (QRat.ofInt 4) (QRat.ofInt 1) k) := by
      intro k
      match k with
      | ⟨0, _⟩ => exact Or.inl h4pos
      | ⟨1, _⟩ => exact Or.inl h1pos
    have hlb := scaled_orth_procrustes_diag_lower_bound qField 2 R hR.1 s
      (vec2 qField (QRat.ofInt 4) (QRat.ofInt 1)) hsg ⟨0, by omega⟩ ⟨1, by omega⟩
      (by intro he; exact Nat.zero_ne_one (congrArg Fin.val he))
    have h9 : qField.mul (qField.sub (QRat.ofInt 4) (QRat.ofInt 1))
                         (qField.sub (QRat.ofInt 4) (QRat.ofInt 1)) = QRat.ofInt 9 := by
      rw [qrat_ofInt_sub, qrat_ofInt_mul]
      rfl
    change qField.le (qField.mul (qField.sub (QRat.ofInt 4) (QRat.ofInt 1))
                                 (qField.sub (QRat.ofInt 4) (QRat.ofInt 1))) _ at hlb
    rw [h9] at hlb
    exact hlb
  · exact oblique_quotient_zero_error qField 2 2 witnessW1 witnessA witnessAinv hinv
  · intro u v
    exact isoSqDist_orth_right_invariant qField 2 2 witnessW1 witnessFlip hflip_orth u v
  · have hfrob_eq :
        frobSq qField 2 2
          (matSub qField (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1))
                         (matMul qField 2 2 2 witnessW1 (matTranspose qField witnessW1))) =
        frobSq qField 2 2 (fun i j => qField.sub (witnessFlip i j) (witnessW1 i j)) :=
      frobSq_congr qField 2 2 _ _ (fun i j => by unfold matSub; rw [hM3_eq i j, hM1_eq i j])
    rw [hfrob_eq]
    unfold frobSq
    rw [finSum_two, finSum_two, finSum_two]
    let i0 : Fin 2 := ⟨0, Nat.zero_lt_succ 1⟩
    let i1 : Fin 2 := ⟨1, Nat.lt_succ_self 1⟩
    have hne01 : i0 ≠ i1 := by intro h; exact Nat.zero_ne_one (congrArg Fin.val h)
    have hne10 : i1 ≠ i0 := by intro h; exact Nat.zero_ne_one (congrArg Fin.val h).symm
    have e00 : qField.sub (witnessFlip i0 i0) (witnessW1 i0 i0) = QRat.ofInt 0 := by
      have h1 : witnessFlip i0 i0 = QRat.ofInt 1 := by
        change qField.mul (QRat.ofInt 1) (kronDelta qField i0 i0) = QRat.ofInt 1
        rw [kronDelta_self]
        exact qField.mul_one (QRat.ofInt 1)
      have h2 : witnessW1 i0 i0 = QRat.ofInt 1 := by
        change kronDelta qField i0 i0 = qField.one
        exact kronDelta_self qField i0
      rw [h1, h2]
      exact qrat_ofInt_sub 1 1
    have e01 : qField.sub (witnessFlip i0 i1) (witnessW1 i0 i1) = QRat.ofInt 0 := by
      have h1 : witnessFlip i0 i1 = QRat.ofInt 0 := by
        change qField.mul (QRat.ofInt 1) (kronDelta qField i0 i1) = qField.zero
        rw [kronDelta_ne qField i0 i1 hne01]
        exact qField.mul_zero (QRat.ofInt 1)
      have h2 : witnessW1 i0 i1 = QRat.ofInt 0 := by
        change kronDelta qField i0 i1 = qField.zero
        exact kronDelta_ne qField i0 i1 hne01
      rw [h1, h2]
      exact qrat_ofInt_sub 0 0
    have e10 : qField.sub (witnessFlip i1 i0) (witnessW1 i1 i0) = QRat.ofInt 0 := by
      have h1 : witnessFlip i1 i0 = QRat.ofInt 0 := by
        change qField.mul (QRat.ofInt (-1)) (kronDelta qField i1 i0) = qField.zero
        rw [kronDelta_ne qField i1 i0 hne10]
        exact qField.mul_zero (QRat.ofInt (-1))
      have h2 : witnessW1 i1 i0 = QRat.ofInt 0 := by
        change kronDelta qField i1 i0 = qField.zero
        exact kronDelta_ne qField i1 i0 hne10
      rw [h1, h2]
      exact qrat_ofInt_sub 0 0
    have e11 : qField.sub (witnessFlip i1 i1) (witnessW1 i1 i1) = QRat.ofInt (-2) := by
      have h1 : witnessFlip i1 i1 = QRat.ofInt (-1) := by
        change qField.mul (QRat.ofInt (-1)) (kronDelta qField i1 i1) = QRat.ofInt (-1)
        rw [kronDelta_self]
        exact qField.mul_one (QRat.ofInt (-1))
      have h2 : witnessW1 i1 i1 = QRat.ofInt 1 := by
        change kronDelta qField i1 i1 = qField.one
        exact kronDelta_self qField i1
      rw [h1, h2]
      exact qrat_ofInt_sub (-1) 1
    change qField.add
      (qField.add (qField.mul (qField.sub (witnessFlip i0 i0) (witnessW1 i0 i0))
                              (qField.sub (witnessFlip i0 i0) (witnessW1 i0 i0)))
                  (qField.mul (qField.sub (witnessFlip i0 i1) (witnessW1 i0 i1))
                              (qField.sub (witnessFlip i0 i1) (witnessW1 i0 i1))))
      (qField.add (qField.mul (qField.sub (witnessFlip i1 i0) (witnessW1 i1 i0))
                              (qField.sub (witnessFlip i1 i0) (witnessW1 i1 i0)))
                  (qField.mul (qField.sub (witnessFlip i1 i1) (witnessW1 i1 i1))
                              (qField.sub (witnessFlip i1 i1) (witnessW1 i1 i1)))) = QRat.ofInt 4
    rw [e00, e01, e10, e11, qrat_ofInt_mul, qrat_ofInt_mul,
        qrat_ofInt_add, qrat_ofInt_add, qrat_ofInt_add]
    rfl
  · let e1 : Fin 2 → qField.R := vec2 qField (QRat.ofInt 0) (QRat.ofInt 1)
    let i0 : Fin 2 := ⟨0, Nat.zero_lt_succ 1⟩
    let i1 : Fin 2 := ⟨1, Nat.lt_succ_self 1⟩
    have hneg : qField.lt
        (bilinearMatrixForm qField 2 2 (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1)) e1 e1)
        qField.zero := by
      unfold bilinearMatrixForm
      rw [finSum_two, finSum_two, finSum_two, hM3_eq i1 i1]
      have h11 : witnessFlip i1 i1 = QRat.ofInt (-1) := by
        change qField.mul (QRat.ofInt (-1)) (kronDelta qField i1 i1) = QRat.ofInt (-1)
        rw [kronDelta_self]
        exact qField.mul_one (QRat.ofInt (-1))
      rw [h11]
      have hz1 : qField.mul (e1 i0)
          (qField.mul (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i0 i0)
                      (e1 i0)) = qField.zero := qField.zero_mul _
      have hz2 : qField.mul (e1 i0)
          (qField.mul (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i0 i1)
                      (e1 i1)) = qField.zero := qField.zero_mul _
      have hz3 : qField.mul (e1 i1)
          (qField.mul (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i1 i0)
                      (e1 i0)) = qField.zero := by
        change qField.mul (QRat.ofInt 1)
          (qField.mul (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1) i1 i0)
                      qField.zero) = qField.zero
        rw [qField.mul_zero, qField.mul_zero]
      have hval : qField.mul (e1 i1) (qField.mul (QRat.ofInt (-1)) (e1 i1)) =
          QRat.ofInt (-1) := by
        change qField.mul (QRat.ofInt 1) (qField.mul (QRat.ofInt (-1)) (QRat.ofInt 1)) = QRat.ofInt (-1)
        rw [qrat_ofInt_mul (-1) 1, qrat_ofInt_mul 1 (-1 * 1)]
        rfl
      rw [hz1, hz2, hz3, hval, qField.zero_add, qField.zero_add, qField.zero_add]
      exact qrat_ofInt_lt (-1) 0 (by omega)
    exact asymmetric_indefinite_not_gram qField 2
      (matMul qField 2 2 2 witnessW3 (matTranspose qField witnessW1)) e1 hneg

end GLGaugeTheory
