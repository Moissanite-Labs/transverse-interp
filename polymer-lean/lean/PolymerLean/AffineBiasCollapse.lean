-- SPDX-License-Identifier: Apache-2.0
-- PolymerLean Module 2: Affine Bias Collapse Obstruction for ReLU/TopK Sparse
-- Autoencoders, Dead-Zone MSE Variance Floor, Bimodal Chart Splitting vs.
-- Unbiased Projection, and Threshold-Independent 2nd-Order Jump Theorem.
import PolymerLean.FieldQ
import PolymerLean.NonergodicBeliefSimplex

namespace PolymerLean

-- ==========================================================================
-- Part 1: Affine Sparse Decoder & Exact Dead-Zone Collapse to `b_dec`
-- ==========================================================================

/-- Affine sparse autoencoder decoder: `h_hat(f)_j = sum_i f_i W_{i,j} + b_dec_j`. -/
def affineDecoder (F : OrderedCharZeroField) (m d : Nat)
    (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R)
    (f : Fin m → F.R) (j : Fin d) : F.R :=
  F.add (finSum F m (fun i => F.mul (f i) (W i j))) (b_dec j)

/-- Weighted squared L2 reconstruction error over a stratum of `n` points in `F^d`. -/
def stratumMSE (F : OrderedCharZeroField) (n d : Nat)
    (w : Fin n → F.R) (h_hat mu : Fin n → Fin d → F.R) : F.R :=
  finSum F n (fun s => F.mul (w s) (sqNorm F d (fun j => F.sub (h_hat s j) (mu s j))))

/-- Main Theorem 2.1 (`dead_support_collapses_to_bdec`):
    Whenever all sparse codes vanish (`f_i = 0`), the affine decoder collapses
    identically to the bias vector `b_dec`. -/
theorem dead_support_collapses_to_bdec (F : OrderedCharZeroField) (m d : Nat)
    (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R) (f : Fin m → F.R)
    (hdead : ∀ i : Fin m, f i = F.zero) (j : Fin d) :
    affineDecoder F m d W b_dec f j = b_dec j := by
  unfold affineDecoder
  rw [finSum_eq_zero_of_all_zero F m _ (fun i => by rw [hdead i, F.zero_mul]), F.zero_add]

/-- Tangent collapse on dead strata: any two manifold points whose sparse codes
    both vanish have identically zero decoded tangent difference. -/
theorem dead_stratum_tangent_collapse (F : OrderedCharZeroField) (m d : Nat)
    (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R) (f1 f2 : Fin m → F.R)
    (h1 : ∀ i : Fin m, f1 i = F.zero) (h2 : ∀ i : Fin m, f2 i = F.zero) (j : Fin d) :
    F.sub (affineDecoder F m d W b_dec f2 j) (affineDecoder F m d W b_dec f1 j) = F.zero := by
  rw [dead_support_collapses_to_bdec F m d W b_dec f2 h2 j,
      dead_support_collapses_to_bdec F m d W b_dec f1 h1 j,
      F.sub_self]

/-- Between-point variance collapse on a dead stratum: every coordinate of the
    decoded representation has identically zero variance on `S_0`. -/
theorem dead_stratum_between_variance_zero (F : OrderedCharZeroField) (n m d : Nat)
    (w : Fin n → F.R) (hw : IsSimplex F n w)
    (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R) (f : Fin n → Fin m → F.R)
    (hdead : ∀ s : Fin n, ∀ i : Fin m, f s i = F.zero) (j : Fin d) :
    weightedVar F n w (fun s => affineDecoder F m d W b_dec (f s) j) = F.zero := by
  have heq : (fun s => affineDecoder F m d W b_dec (f s) j) = (fun _ => b_dec j) :=
    funext (fun s => dead_support_collapses_to_bdec F m d W b_dec (f s) (hdead s) j)
  rw [heq]
  exact weightedVar_const_zero F n w hw (b_dec j)

-- ==========================================================================
-- Part 2: Exact Dead-Zone MSE Identity & Irreducible Manifold Variance Floor
-- ==========================================================================

/-- Main Theorem 2.2 (`dead_zone_mse_exact_identity`):
    On any dead stratum `S_0`, the weighted reconstruction MSE equals the exact
    weighted squared distance from the constant vector `b_dec` to `mu(s)`. -/
theorem dead_zone_mse_exact_identity (F : OrderedCharZeroField) (n m d : Nat)
    (w : Fin n → F.R) (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R)
    (f : Fin n → Fin m → F.R) (mu : Fin n → Fin d → F.R)
    (hdead : ∀ s : Fin n, ∀ i : Fin m, f s i = F.zero) :
    stratumMSE F n d w (fun s => affineDecoder F m d W b_dec (f s)) mu =
      finSum F n (fun s => F.mul (w s) (sqNorm F d (fun j => F.sub (b_dec j) (mu s j)))) := by
  unfold stratumMSE
  apply finSum_congr
  intro s
  apply congrArg (F.mul (w s))
  unfold sqNorm
  apply finSum_congr
  intro j
  change F.sq (F.sub (affineDecoder F m d W b_dec (f s) j) (mu s j)) = F.sq (F.sub (b_dec j) (mu s j))
  rw [dead_support_collapses_to_bdec F m d W b_dec (f s) (hdead s) j]

/-- Exact bias-variance decomposition of constant-bias MSE on a dead stratum:
    `sum_s w_s ||b_dec - mu(s)||^2 = sum_j (Var_w(mu_{.,j}) + (b_dec_j - mean_w(mu_{.,j}))^2)`. -/
theorem constant_bias_mse_bias_variance_decomp (F : OrderedCharZeroField) (n d : Nat)
    (w : Fin n → F.R) (hw : IsSimplex F n w)
    (b_dec : Fin d → F.R) (mu : Fin n → Fin d → F.R) :
    finSum F n (fun s => F.mul (w s) (sqNorm F d (fun j => F.sub (b_dec j) (mu s j)))) =
      finSum F d (fun j =>
        F.add (weightedVar F n w (fun s => mu s j))
              (F.sq (F.sub (b_dec j) (weightedMean F n w (fun s => mu s j))))) := by
  unfold sqNorm
  have hpush : finSum F n (fun s => F.mul (w s) (finSum F d (fun j => F.sq (F.sub (b_dec j) (mu s j))))) =
               finSum F d (fun j => finSum F n (fun s => F.mul (w s) (F.sq (F.sub (b_dec j) (mu s j))))) := by
    rw [finSum_congr F n _ (fun s => finSum F d (fun j => F.mul (w s) (F.sq (F.sub (b_dec j) (mu s j)))))
          (fun s => (finSum_mul_left F (w s) d _).symm)]
    exact finSum_swap F n d _
  rw [hpush]
  apply finSum_congr
  intro j
  have hshift : ∀ s : Fin n,
      F.sub (b_dec j) (mu s j) =
      F.sub (F.sub (b_dec j) (weightedMean F n w (fun r => mu r j)))
            (F.sub (mu s j) (weightedMean F n w (fun r => mu r j))) := by
    intro s
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.neg_neg, F.add_assoc,
        ← F.add_assoc (F.neg (weightedMean F n w (fun r => mu r j))) (F.neg (mu s j)),
        F.add_comm (F.neg (weightedMean F n w (fun r => mu r j))) (F.neg (mu s j)),
        F.add_assoc (F.neg (mu s j)), F.neg_add, F.add_zero]
  have hcross : finSum F n (fun s => F.mul (w s) (F.sub (mu s j) (weightedMean F n w (fun r => mu r j)))) = F.zero := by
    rw [finSum_congr F n _ (fun s => F.sub (F.mul (w s) (mu s j)) (F.mul (w s) (weightedMean F n w (fun r => mu r j))))
          (fun s => F.mul_sub (w s) (mu s j) (weightedMean F n w (fun r => mu r j))),
        finSum_sub, finSum_mul_right, hw.2, F.one_mul]
    exact F.sub_self _
  have hexp : ∀ s : Fin n,
      F.mul (w s) (F.sq (F.sub (b_dec j) (mu s j))) =
      F.add (F.sub (F.mul (w s) (F.sq (F.sub (b_dec j) (weightedMean F n w (fun r => mu r j)))))
                   (F.mul (F.mul (F.ofNat 2) (F.sub (b_dec j) (weightedMean F n w (fun r => mu r j))))
                          (F.mul (w s) (F.sub (mu s j) (weightedMean F n w (fun r => mu r j))))))
            (F.mul (w s) (F.sq (F.sub (mu s j) (weightedMean F n w (fun r => mu r j))))) := by
    intro s
    rw [hshift s, F.sq_sub, F.left_distrib, F.mul_sub]
    have hm2 : F.mul (w s) (F.mul (F.ofNat 2) (F.mul (F.sub (b_dec j) (weightedMean F n w (fun r => mu r j)))
                 (F.sub (mu s j) (weightedMean F n w (fun r => mu r j))))) =
               F.mul (F.mul (F.ofNat 2) (F.sub (b_dec j) (weightedMean F n w (fun r => mu r j))))
                 (F.mul (w s) (F.sub (mu s j) (weightedMean F n w (fun r => mu r j)))) := by
      rw [← F.mul_assoc (w s) (F.ofNat 2), F.mul_comm (w s) (F.ofNat 2), F.mul_assoc (F.ofNat 2),
          ← F.mul_assoc (w s), F.mul_comm (w s) (F.sub (b_dec j) _),
          F.mul_assoc (F.sub (b_dec j) _), ← F.mul_assoc (F.ofNat 2)]
    rw [hm2]
  rw [finSum_congr F n _ _ hexp, finSum_add, finSum_sub, finSum_mul_left, hcross, F.mul_zero,
      F.sub_zero, finSum_mul_right, hw.2, F.one_mul, F.add_comm]
  rfl

/-- Irreducible curvature variance floor: no choice of affine bias `b_dec` can
    reduce dead-zone reconstruction MSE below the target manifold total variance. -/
theorem dead_zone_mse_ge_target_variance (F : OrderedCharZeroField) (n m d : Nat)
    (w : Fin n → F.R) (hw : IsSimplex F n w)
    (W : Fin m → Fin d → F.R) (b_dec : Fin d → F.R)
    (f : Fin n → Fin m → F.R) (mu : Fin n → Fin d → F.R)
    (hdead : ∀ s : Fin n, ∀ i : Fin m, f s i = F.zero) :
    F.le (finSum F d (fun j => weightedVar F n w (fun s => mu s j)))
         (stratumMSE F n d w (fun s => affineDecoder F m d W b_dec (f s)) mu) := by
  rw [dead_zone_mse_exact_identity F n m d w W b_dec f mu hdead,
      constant_bias_mse_bias_variance_decomp F n d w hw b_dec mu]
  apply finSum_le_finSum
  intro j
  have hsq := F.sq_nonneg (F.sub (b_dec j) (weightedMean F n w (fun s => mu s j)))
  have h1 := F.le_add_left (weightedVar F n w (fun s => mu s j)) F.zero _ hsq
  rw [F.add_zero] at h1
  exact h1

-- ==========================================================================
-- Part 3: ReLU Threshold Dead-Zone, Bimodal Chart Splitting, & Unbiased Contrast
-- ==========================================================================

/-- ReLU sparse encoder with pre-centering `b_dec` and threshold `theta`:
    `f_i(x) = ReLU(<A_i, x - b_dec> - theta_i)`. -/
def reluSparseCode (m d : Nat) (A : Fin m → Fin d → QRat) (b_dec : Fin d → QRat)
    (theta : Fin m → QRat) (x : Fin d → QRat) (i : Fin m) : QRat :=
  qRelu (qField.sub (innerProd qField d (A i) (fun j => qField.sub (x j) (b_dec j))) (theta i))

/-- Main Theorem 2.3 (`relu_dead_zone_threshold_theorem`):
    Any point `x` whose centered pre-activations all fall at or below threshold
    `theta_i` has zero sparse code and collapses to `b_dec`; in particular, when
    `b_dec = 0`, any such nonzero curved point is mapped identically to `0`. -/
theorem relu_dead_zone_threshold_theorem (m d : Nat)
    (A W : Fin m → Fin d → QRat) (b_dec : Fin d → QRat)
    (theta : Fin m → QRat) (x : Fin d → QRat)
    (hsub : ∀ i : Fin m,
      qField.le (innerProd qField d (A i) (fun j => qField.sub (x j) (b_dec j))) (theta i)) :
    (∀ i : Fin m, reluSparseCode m d A b_dec theta x i = qZero) ∧
    (∀ j : Fin d, affineDecoder qField m d W b_dec (reluSparseCode m d A b_dec theta x) j = b_dec j) := by
  have hcode : ∀ i : Fin m, reluSparseCode m d A b_dec theta x i = qZero := by
    intro i
    unfold reluSparseCode
    have hnp : qField.le (qField.sub (innerProd qField d (A i) (fun j => qField.sub (x j) (b_dec j))) (theta i)) qZero := by
      have h1 := qField.sub_nonneg_of_le _ _ (hsub i)
      have h2 := qField.neg_le_neg _ _ h1
      have hnz : qField.neg qField.zero = qField.zero := qField.neg_zero
      have hns : qField.neg (qField.sub (theta i) (innerProd qField d (A i) (fun j => qField.sub (x j) (b_dec j)))) =
                 qField.sub (innerProd qField d (A i) (fun j => qField.sub (x j) (b_dec j))) (theta i) :=
        qField.neg_sub (theta i) _
      rw [hnz, hns] at h2
      exact h2
    exact qRelu_of_nonpos _ hnp
  exact ⟨hcode, fun j => dead_support_collapses_to_bdec qField m d W b_dec _ hcode j⟩

/-- Bimodal chart-splitting obstruction: for any antipodal curved pair `(+v, -v)`
    and any single ReLU encoder direction `a` with `<a, v> > 0`, `ReLU(<a, v>) > 0`
    while `ReLU(<a, -v>) = 0` — forcing antipodal collapse or bimodal splitting. -/
theorem bimodal_chart_splitting_obstruction (d : Nat) (a v : Fin d → QRat)
    (hpos : qField.lt qZero (innerProd qField d a v)) :
    qRelu (innerProd qField d a v) = innerProd qField d a v ∧
    qField.lt qZero (qRelu (innerProd qField d a v)) ∧
    qRelu (innerProd qField d a (fun j => qField.neg (v j))) = qZero := by
  have hneg_ip : innerProd qField d a (fun j => qField.neg (v j)) =
                 qField.neg (innerProd qField d a v) := by
    unfold innerProd
    rw [← finSum_neg]
    exact finSum_congr qField d _ _ (fun j => qField.mul_neg (a j) (v j))
  have hlt0 : qField.lt (innerProd qField d a (fun j => qField.neg (v j))) qZero := by
    rw [hneg_ip]
    exact qField.lt_zero_of_pos_neg _ hpos
  have hpos_eq : qRelu (innerProd qField d a v) = innerProd qField d a v :=
    qRelu_of_nonneg _ (Or.inl hpos)
  refine ⟨hpos_eq, ?_, qRelu_of_nonpos _ (Or.inl hlt0)⟩
  rw [hpos_eq]
  exact hpos

/-- Contrast theorem (`unbiased_linear_projection_preserves_manifold`):
    An unbiased linear map fixing the manifold subspace preserves nonzero points,
    exact tangent differences, and achieves exact `0` reconstruction MSE. -/
theorem unbiased_linear_projection_preserves_manifold (F : OrderedCharZeroField) (n d : Nat)
    (w : Fin n → F.R) (P : (Fin d → F.R) → (Fin d → F.R))
    (mu : Fin n → Fin d → F.R)
    (hfix : ∀ s : Fin n, ∀ j : Fin d, P (mu s) j = mu s j) :
    (∀ s1 s2 : Fin n, ∀ j : Fin d,
      F.sub (P (mu s2) j) (P (mu s1) j) = F.sub (mu s2 j) (mu s1 j)) ∧
    (∀ s : Fin n, ∀ j : Fin d, mu s j ≠ F.zero → P (mu s) j ≠ F.zero) ∧
    stratumMSE F n d w (fun s => P (mu s)) mu = F.zero := by
  refine ⟨?_, ?_, ?_⟩
  · intro s1 s2 j
    rw [hfix s2 j, hfix s1 j]
  · intro s j hne
    rw [hfix s j]
    exact hne
  · unfold stratumMSE
    exact finSum_eq_zero_of_all_zero F n _ (fun s => by
      have hsq0 : sqNorm F d (fun j => F.sub (P (mu s) j) (mu s j)) = F.zero := by
        unfold sqNorm
        exact finSum_eq_zero_of_all_zero F d _ (fun j => by
          change F.sq (F.sub (P (mu s) j) (mu s j)) = F.zero
          rw [hfix s j, F.sub_self]
          unfold OrderedCharZeroField.sq
          rw [F.mul_zero])
      rw [hsq0, F.mul_zero])

-- ==========================================================================
-- Part 4: Threshold-Independent 2nd-Order Finite-Difference Jump Theorem
-- ==========================================================================

/-- Centered 2nd-order finite difference `Delta^2_h g(0) = g(h) - 2 g(0) + g(-h)`. -/
def secondDiffZero (F : OrderedCharZeroField) (g : F.R → F.R) (h : F.R) : F.R :=
  F.add (F.sub (g h) (F.mul (F.ofNat 2) (g F.zero))) (g (F.neg h))

/-- Any affine function has identically zero 2nd-order finite difference. -/
theorem second_diff_affine_zero (F : OrderedCharZeroField) (c s h : F.R) :
    secondDiffZero F (fun t => F.add c (F.mul s t)) h = F.zero := by
  change F.add (F.sub (F.add c (F.mul s h)) (F.mul (F.ofNat 2) (F.add c (F.mul s F.zero))))
               (F.add c (F.mul s (F.neg h))) = F.zero
  rw [F.mul_zero, F.add_zero, F.mul_neg, F.two_mul_eq_add c]
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib]
  have h1 : F.add (F.add (F.add c (F.mul s h)) (F.add (F.neg c) (F.neg c))) (F.add c (F.neg (F.mul s h))) =
            F.add (F.add (F.add c (F.neg c)) (F.add c (F.neg c))) (F.add (F.mul s h) (F.neg (F.mul s h))) := by
    rw [← F.add_assoc (F.add c (F.mul s h)) (F.neg c) (F.neg c),
        F.add_assoc c (F.mul s h) (F.neg c), F.add_comm (F.mul s h) (F.neg c),
        ← F.add_assoc c (F.neg c) (F.mul s h)]
    rw [F.add_assoc (F.add c (F.neg c)) (F.mul s h) (F.neg c),
        F.add_comm (F.mul s h) (F.neg c),
        ← F.add_assoc (F.add c (F.neg c)) (F.neg c) (F.mul s h)]
    rw [F.add_assoc (F.add (F.add c (F.neg c)) (F.neg c)) (F.mul s h),
        ← F.add_assoc (F.mul s h) c (F.neg (F.mul s h)),
        F.add_comm (F.mul s h) c,
        F.add_assoc c (F.mul s h) (F.neg (F.mul s h)),
        ← F.add_assoc (F.add (F.add c (F.neg c)) (F.neg c)) c,
        F.add_assoc (F.add c (F.neg c)) (F.neg c) c,
        F.add_comm (F.neg c) c]
  rw [h1, F.add_neg, F.add_neg, F.add_zero, F.add_zero]

/-- Main Theorem 2.4 (`piecewise_jump_threshold_invariance`):
    At any ReLU crossing `<a, x_0> = theta` with nonzero directional slope
    `s = <a, v> != 0` and step `h > 0`, the centered 2nd-order finite difference
    equals `|s| * h > 0`, strictly nonzero and completely independent of `theta`. -/
theorem piecewise_jump_threshold_invariance (d : Nat) (a x0 v : Fin d → QRat)
    (theta h : QRat)
    (hcross : innerProd qField d a x0 = theta)
    (hslope : innerProd qField d a v ≠ qZero)
    (hh : qField.lt qZero h) :
    secondDiffZero qField
      (fun t => qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul t (v j)))) theta)) h =
      qMul (qAbs (innerProd qField d a v)) h ∧
    qField.lt qZero
      (secondDiffZero qField
        (fun t => qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul t (v j)))) theta)) h) := by
  have heval : ∀ t : QRat,
      qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul t (v j)))) theta =
      qMul (innerProd qField d a v) t := by
    intro t
    have h1 : innerProd qField d a (fun j => qField.add (x0 j) (qField.mul t (v j))) =
              qField.add (innerProd qField d a x0) (innerProd qField d a (fun j => qField.mul t (v j))) :=
      innerProd_add_right qField d a x0 (fun j => qField.mul t (v j))
    have h2 : innerProd qField d a (fun j => qField.mul t (v j)) = qField.mul t (innerProd qField d a v) :=
      innerProd_mul_right qField d t a v
    have h3 : qField.sub (qField.add (qField.mul t (innerProd qField d a v)) theta) theta =
              qField.mul t (innerProd qField d a v) := qField.add_sub_cancel _ theta
    rw [h1, h2, hcross, qField.add_comm theta _, h3]
    exact qField.mul_comm t (innerProd qField d a v)
  have hval : secondDiffZero qField
      (fun t => qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul t (v j)))) theta)) h =
      qMul (qAbs (innerProd qField d a v)) h := by
    change qField.add (qField.sub (qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul h (v j)))) theta))
                                  (qField.mul (qField.ofNat 2) (qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul qZero (v j)))) theta))))
                      (qRelu (qField.sub (innerProd qField d a (fun j => qField.add (x0 j) (qField.mul (qNeg h) (v j)))) theta)) =
           qMul (qAbs (innerProd qField d a v)) h
    rw [heval h, heval qZero, heval (qNeg h)]
    have hz : qMul (innerProd qField d a v) qZero = qZero := qField.mul_zero _
    rw [hz, qRelu_of_nonneg qZero (qField.le_refl qZero)]
    have h2z : qField.mul (qField.ofNat 2) qZero = qZero := qField.mul_zero _
    have hsz : qField.sub (qRelu (qMul (innerProd qField d a v) h)) qZero =
               qRelu (qMul (innerProd qField d a v) h) := qField.sub_zero _
    rw [h2z, hsz]
    have hsum : qAdd (qRelu (qMul (innerProd qField d a v) h))
                     (qRelu (qMul (innerProd qField d a v) (qNeg h))) =
                qAbs (qMul (innerProd qField d a v) h) := by
      have hnegm : qMul (innerProd qField d a v) (qNeg h) =
                   qNeg (qMul (innerProd qField d a v) h) := qField.mul_neg _ _
      rw [hnegm]
      cases qField.lt_total qZero (qMul (innerProd qField d a v) h) with
      | inl hpos =>
        have hnp : qField.lt (qNeg (qMul (innerProd qField d a v) h)) qZero :=
          qField.lt_zero_of_pos_neg _ hpos
        rw [qRelu_of_nonneg _ (Or.inl hpos), qRelu_of_nonpos _ (Or.inl hnp),
            qAbs_of_nonneg _ (Or.inl hpos)]
        exact qField.add_zero _
      | inr hr =>
        cases hr with
        | inl h0 =>
          have hnz : qNeg qZero = qZero := qField.neg_zero
          rw [← h0, hnz, qRelu_of_nonneg qZero (qField.le_refl qZero),
              qAbs_of_nonneg qZero (qField.le_refl qZero)]
          exact qField.zero_add qZero
        | inr hneg =>
          have hpn : qField.lt qZero (qNeg (qMul (innerProd qField d a v) h)) :=
            qField.pos_neg_of_lt_zero _ hneg
          rw [qRelu_of_nonpos _ (Or.inl hneg), qRelu_of_nonneg _ (Or.inl hpn),
              qAbs_of_nonpos _ (Or.inl hneg)]
          exact qField.zero_add _
    change qAdd (qRelu (qMul (innerProd qField d a v) h))
                (qRelu (qMul (innerProd qField d a v) (qNeg h))) = _
    rw [hsum]
    exact qAbs_mul_pos (innerProd qField d a v) h hh
  refine ⟨hval, ?_⟩
  rw [hval]
  exact qField.lt_mul_pos _ _ (qAbs_pos_of_ne_zero _ hslope) hh

-- ==========================================================================
-- Part 5: Concrete Curved Dead-Zone Witness & R5 Nonzero-Firing Control
-- ==========================================================================

def curvedArcMu : Fin 3 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qOne
  | ⟨0, _⟩, ⟨1, _⟩ => qZero
  | ⟨1, _⟩, ⟨0, _⟩ => qZero
  | ⟨1, _⟩, ⟨1, _⟩ => qOne
  | ⟨2, _⟩, ⟨0, _⟩ => qNeg qOne
  | ⟨2, _⟩, ⟨1, _⟩ => qZero

def curvedArcW : Fin 3 → QRat
  | ⟨0, _⟩ => qMk 1 4 (by decide)
  | ⟨1, _⟩ => qMk 1 2 (by decide)
  | ⟨2, _⟩ => qMk 1 4 (by decide)

def deadZoneEncA : Fin 1 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qOne
  | ⟨0, _⟩, ⟨1, _⟩ => qZero

def deadZoneDecW : Fin 1 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qOne
  | ⟨0, _⟩, ⟨1, _⟩ => qZero

def deadZoneTheta : Fin 1 → QRat := fun _ => qOfInt 2
def zeroBias2D : Fin 2 → QRat := fun _ => qZero

theorem affine_bias_dead_zone_witness_q :
    IsSimplex qField 3 curvedArcW ∧
    (∀ s : Fin 3, ∀ j : Fin 2,
      affineDecoder qField 1 2 deadZoneDecW zeroBias2D
        (reluSparseCode 1 2 deadZoneEncA zeroBias2D deadZoneTheta (curvedArcMu s)) j = qZero) ∧
    stratumMSE qField 3 2 curvedArcW
      (fun s => affineDecoder qField 1 2 deadZoneDecW zeroBias2D
        (reluSparseCode 1 2 deadZoneEncA zeroBias2D deadZoneTheta (curvedArcMu s)))
      curvedArcMu = qOne ∧
    stratumMSE qField 3 2 curvedArcW curvedArcMu curvedArcMu = qZero := by
  have hwS : IsSimplex qField 3 curvedArcW := by
    constructor
    · intro s
      cases s with
      | mk v hv =>
        match v, hv with
        | 0, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide))
        | 1, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
        | 2, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide))
    · change qAdd (qAdd (qAdd qZero (qMk 1 4 (by decide))) (qMk 1 2 (by decide))) (qMk 1 4 (by decide)) = qOne
      apply qMk_eq_of_cross
      decide
  have hdead_all : ∀ s : Fin 3, ∀ i : Fin 1,
      reluSparseCode 1 2 deadZoneEncA zeroBias2D deadZoneTheta (curvedArcMu s) i = qZero := by
    intro s i
    have hsub : ∀ r : Fin 1,
        qField.le (innerProd qField 2 (deadZoneEncA r) (fun j => qField.sub (curvedArcMu s j) (zeroBias2D j)))
                  (deadZoneTheta r) := by
      intro r
      cases r with
      | mk vr hvr =>
        match vr, hvr with
        | 0, _ =>
          cases s with
          | mk vs hvs =>
            match vs, hvs with
            | 0, _ =>
              exact Or.inl (by
                change qField.lt (qAdd (qAdd qZero (qMul qOne (qAdd qOne (qNeg qZero)))) (qMul qZero (qAdd qZero (qNeg qZero)))) (qOfInt 2)
                exact qMk_lt_of_cross _ _ _ _ (by decide) (by decide) (by decide))
            | 1, _ =>
              exact Or.inl (by
                change qField.lt (qAdd (qAdd qZero (qMul qOne (qAdd qZero (qNeg qZero)))) (qMul qZero (qAdd qOne (qNeg qZero)))) (qOfInt 2)
                exact qMk_lt_of_cross _ _ _ _ (by decide) (by decide) (by decide))
            | 2, _ =>
              exact Or.inl (by
                change qField.lt (qAdd (qAdd qZero (qMul qOne (qAdd (qNeg qOne) (qNeg qZero)))) (qMul qZero (qAdd qZero (qNeg qZero)))) (qOfInt 2)
                exact qMk_lt_of_cross _ _ _ _ (by decide) (by decide) (by decide))
    exact (relu_dead_zone_threshold_theorem 1 2 deadZoneEncA deadZoneDecW zeroBias2D deadZoneTheta (curvedArcMu s) hsub).1 i
  have hcoll : ∀ s : Fin 3, ∀ j : Fin 2,
      affineDecoder qField 1 2 deadZoneDecW zeroBias2D
        (reluSparseCode 1 2 deadZoneEncA zeroBias2D deadZoneTheta (curvedArcMu s)) j = qZero :=
    fun s j => dead_support_collapses_to_bdec qField 1 2 deadZoneDecW zeroBias2D _ (hdead_all s) j
  refine ⟨hwS, hcoll, ?_, ?_⟩
  · rw [dead_zone_mse_exact_identity qField 3 1 2 curvedArcW deadZoneDecW zeroBias2D _ curvedArcMu hdead_all]
    change qAdd (qAdd (qAdd qZero
      (qMul (qMk 1 4 (by decide)) (qAdd (qAdd qZero (qMul (qAdd qZero (qNeg qOne)) (qAdd qZero (qNeg qOne)))) (qMul (qAdd qZero (qNeg qZero)) (qAdd qZero (qNeg qZero))))))
      (qMul (qMk 1 2 (by decide)) (qAdd (qAdd qZero (qMul (qAdd qZero (qNeg qZero)) (qAdd qZero (qNeg qZero)))) (qMul (qAdd qZero (qNeg qOne)) (qAdd qZero (qNeg qOne))))))
      (qMul (qMk 1 4 (by decide)) (qAdd (qAdd qZero (qMul (qAdd qZero (qNeg (qNeg qOne))) (qAdd qZero (qNeg (qNeg qOne))))) (qMul (qAdd qZero (qNeg qZero)) (qAdd qZero (qNeg qZero))))) = qOne
    apply qMk_eq_of_cross
    decide
  · exact (unbiased_linear_projection_preserves_manifold qField 3 2 curvedArcW (fun x => x) curvedArcMu (fun _ _ => rfl)).2.2

/-- R5 Scientific Negative Control (`R5_S2`):
    When a sparse feature fires (`f(c_1) = 0, f(c_2) = 1`) with nonzero decoder
    column `w_0 = (1, 0)`, collapse to `b_dec` is avoided: tangent difference is
    nonzero (`1 != 0`) and decoded variance is strictly positive (`1/4 > 0`). -/
def activeCodePair : Fin 2 → Fin 1 → QRat
  | ⟨0, _⟩, _ => qZero
  | ⟨1, _⟩, _ => qOne

theorem nonzero_firing_avoids_bdec_collapse_witness_q :
    qField.sub (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨1, by decide⟩) ⟨0, by decide⟩)
               (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨0, by decide⟩) ⟨0, by decide⟩) = qOne ∧
    qOne ≠ qZero ∧
    weightedVar qField 2 twoWidthPrior
      (fun s => affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair s) ⟨0, by decide⟩) =
      qMk 1 4 (by decide) ∧
    qField.lt qZero (weightedVar qField 2 twoWidthPrior
      (fun s => affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair s) ⟨0, by decide⟩)) := by
  have hd0 : affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨0, by decide⟩) ⟨0, by decide⟩ = qZero := by
    change qAdd (qAdd qZero (qMul qZero qOne)) qZero = qZero
    apply qMk_eq_of_cross; decide
  have hd1 : affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨1, by decide⟩) ⟨0, by decide⟩ = qOne := by
    change qAdd (qAdd qZero (qMul qOne qOne)) qZero = qOne
    apply qMk_eq_of_cross; decide
  have hvar : weightedVar qField 2 twoWidthPrior
      (fun s => affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair s) ⟨0, by decide⟩) =
      qMk 1 4 (by decide) := by
    have hmean : weightedMean qField 2 twoWidthPrior
        (fun s => affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair s) ⟨0, by decide⟩) =
        qMk 1 2 (by decide) := by
      change qAdd (qAdd qZero (qMul (qMk 1 2 (by decide)) (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨0, by decide⟩) ⟨0, by decide⟩)))
                  (qMul (qMk 1 2 (by decide)) (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨1, by decide⟩) ⟨0, by decide⟩)) = qMk 1 2 (by decide)
      rw [hd0, hd1]
      apply qMk_eq_of_cross; decide
    unfold weightedVar
    rw [hmean]
    change qAdd (qAdd qZero (qMul (qMk 1 2 (by decide)) (qMul (qAdd (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨0, by decide⟩) ⟨0, by decide⟩) (qNeg (qMk 1 2 (by decide))))
                                                              (qAdd (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨0, by decide⟩) ⟨0, by decide⟩) (qNeg (qMk 1 2 (by decide)))))))
                (qMul (qMk 1 2 (by decide)) (qMul (qAdd (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨1, by decide⟩) ⟨0, by decide⟩) (qNeg (qMk 1 2 (by decide))))
                                                  (qAdd (affineDecoder qField 1 2 deadZoneDecW zeroBias2D (activeCodePair ⟨1, by decide⟩) ⟨0, by decide⟩) (qNeg (qMk 1 2 (by decide)))))) = qMk 1 4 (by decide)
    rw [hd0, hd1]
    apply qMk_eq_of_cross; decide
  refine ⟨?_, qField.ne_zero_of_lt_pos qOne qField.zero_lt_one, hvar, ?_⟩
  · rw [hd1, hd0]
    exact qField.sub_zero qOne
  · rw [hvar]
    exact qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide)

end PolymerLean
