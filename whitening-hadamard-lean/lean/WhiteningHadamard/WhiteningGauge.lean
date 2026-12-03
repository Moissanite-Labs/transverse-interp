-- SPDX-License-Identifier: Apache-2.0
-- Module 1: Whitening Gauge-Invariance, Mahalanobis & GL(d) Gram Equivariance,
-- Orthogonal Conjugation Trace & Frobenius Invariance, Whitened Bisector/Incentre
-- Gauge Invariance, and Constructive QRat Anisotropic Separation Witness.
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import WhiteningHadamard.FieldQ

namespace WhiteningHadamard

-- ==========================================================================
-- Part 1: Orthogonal Invariance of Whitened Inner Products & Euclidean Norms
-- ==========================================================================

theorem orthCols_preserves_dotProd (F : OrderedCharZeroField) (k : Nat)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q) (u v : Fin k → F.R) :
    dotProd F k (matVec F k k Q u) (matVec F k k Q v) = dotProd F k u v := by
  rw [dotProd_matVec_left F k k Q u (matVec F k k Q v)]
  have hmul : (fun i => matVec F k k (matTranspose F Q) (matVec F k k Q v) i) =
      (fun i => matVec F k k (matMul F k k k (matTranspose F Q) Q) v i) := by
    funext i
    exact matVec_mul F k k k (matTranspose F Q) Q v i
  change dotProd F k u (fun i => matVec F k k (matTranspose F Q) (matVec F k k Q v) i) = dotProd F k u v
  rw [hmul]
  have hid : (fun i => matVec F k k (matMul F k k k (matTranspose F Q) Q) v i) = v := by
    funext i
    have hc : matVec F k k (matMul F k k k (matTranspose F Q) Q) v i =
        matVec F k k (matId F k) v i := by
      unfold matVec
      exact finSum_congr F k _ _ (fun j => by rw [hQ i j])
    rw [hc, matVec_id]
  rw [hid]

theorem whitened_dotProd_orth_invariant (F : OrderedCharZeroField) (k d : Nat)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q)
    (W : Mat F k d) (x y : Fin d → F.R) :
    dotProd F k (matVec F k k Q (matVec F k d W x)) (matVec F k k Q (matVec F k d W y)) =
    dotProd F k (matVec F k d W x) (matVec F k d W y) :=
  orthCols_preserves_dotProd F k Q hQ (matVec F k d W x) (matVec F k d W y)

theorem whitened_sqNorm_orth_invariant (F : OrderedCharZeroField) (k d : Nat)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q)
    (W : Mat F k d) (x : Fin d → F.R) :
    sqNorm F k (matVec F k k Q (matVec F k d W x)) =
    sqNorm F k (matVec F k d W x) :=
  orthCols_preserves_dotProd F k Q hQ (matVec F k d W x) (matVec F k d W x)

-- ==========================================================================
-- Part 2: Mahalanobis & GL(d) Whitened Gram-Matrix Equivariance
-- ==========================================================================

theorem mahalanobis_whitened_gram_equivariant (F : OrderedCharZeroField) (n k d : Nat)
    (X : Mat F n d) (W : Mat F k d) (G : Mat F d d)
    (hG : ∀ a b : Fin d, matMul F d k d (matTranspose F W) W a b = G a b)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q) (i j : Fin n) :
    matMul F n k n
      (matMul F n k k (matMul F n d k X (matTranspose F W)) (matTranspose F Q))
      (matMul F k d n (matMul F k k d Q W) (matTranspose F X)) i j =
    matMul F n d n (matMul F n d d X G) (matTranspose F X) i j := by
  rw [matMul_assoc F n k k n (matMul F n d k X (matTranspose F W)) (matTranspose F Q)
        (matMul F k d n (matMul F k k d Q W) (matTranspose F X)) i j]
  have hstep1 :
      matMul F n k n (matMul F n d k X (matTranspose F W))
        (matMul F k k n (matTranspose F Q) (matMul F k d n (matMul F k k d Q W) (matTranspose F X))) i j =
      matMul F n k n (matMul F n d k X (matTranspose F W))
        (matMul F k d n (matMul F k k d (matMul F k k k (matTranspose F Q) Q) W) (matTranspose F X)) i j := by
    apply matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
    intro a b
    rw [← matMul_assoc F k k d n (matTranspose F Q) (matMul F k k d Q W) (matTranspose F X) a b]
    apply matMul_congr F k d n _ _ _ _ _ (fun _ _ => rfl) a b
    intro u v
    exact (matMul_assoc F k k k d (matTranspose F Q) Q W u v).symm
  rw [hstep1]
  have hstep2 :
      matMul F n k n (matMul F n d k X (matTranspose F W))
        (matMul F k d n (matMul F k k d (matMul F k k k (matTranspose F Q) Q) W) (matTranspose F X)) i j =
      matMul F n k n (matMul F n d k X (matTranspose F W))
        (matMul F k d n W (matTranspose F X)) i j := by
    apply matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
    intro a b
    apply matMul_congr F k d n _ _ _ _ _ (fun _ _ => rfl) a b
    intro u v
    have hid : matMul F k k d (matMul F k k k (matTranspose F Q) Q) W u v =
        matMul F k k d (matId F k) W u v :=
      matMul_congr F k k d _ _ _ _ hQ (fun _ _ => rfl) u v
    rw [hid, matMul_id_left]
  rw [hstep2]
  rw [matMul_assoc F n d k n X (matTranspose F W) (matMul F k d n W (matTranspose F X)) i j]
  have hstep3 :
      matMul F n d n X (matMul F d k n (matTranspose F W) (matMul F k d n W (matTranspose F X))) i j =
      matMul F n d n X (matMul F d d n G (matTranspose F X)) i j := by
    apply matMul_congr F n d n _ _ _ _ (fun _ _ => rfl)
    intro a b
    rw [← matMul_assoc F d k d n (matTranspose F W) W (matTranspose F X) a b]
    exact matMul_congr F d d n _ _ _ _ hG (fun _ _ => rfl) a b
  rw [hstep3, ← matMul_assoc F n d d n X G (matTranspose F X) i j]

/-- Exact GL(d) coordinate reparametrization equivariance for right-whitened
    feature matrices: if `X' = X A` and `W' = A^{-1} W Q^T` (`A A^{-1} = I_d`,
    `Q^T Q = I_k`), then `(X' W') = (X W) Q^T`, preserving the exact `n × n`
    Gram matrix `(X' W')(X' W')^T = (X W)(X W)^T`, its trace, and Frobenius norm. -/
theorem gl_whitened_gram_equivariant (F : OrderedCharZeroField) (n d k : Nat)
    (X : Mat F n d) (W : Mat F d k)
    (A Ainv : Mat F d d) (hA : IsInvertiblePair F d A Ainv)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q) :
    (∀ i j : Fin n,
      matMul F n k n
        (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))
        (matTranspose F (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))) i j =
      matMul F n k n (matMul F n d k X W) (matTranspose F (matMul F n d k X W)) i j) ∧
    matTrace F n
      (matMul F n k n
        (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))
        (matTranspose F (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q))))) =
      matTrace F n (matMul F n k n (matMul F n d k X W) (matTranspose F (matMul F n d k X W))) ∧
    frobSq F n k (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q))) =
      frobSq F n k (matMul F n d k X W) := by
  have hXW : ∀ i : Fin n, ∀ c : Fin k,
      matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)) i c =
      matMul F n k k (matMul F n d k X W) (matTranspose F Q) i c := by
    intro i c
    rw [← matMul_assoc F n d k k (matMul F n d d X A) (matMul F d d k Ainv W) (matTranspose F Q) i c]
    apply matMul_congr F n k k _ _ _ _ _ (fun _ _ => rfl) i c
    intro u v
    rw [matMul_assoc F n d d k X A (matMul F d d k Ainv W) u v]
    have hmid : matMul F n d k X (matMul F d d k A (matMul F d d k Ainv W)) u v =
        matMul F n d k X (matMul F d d k (matMul F d d d A Ainv) W) u v :=
      matMul_congr F n d k _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F d d d k A Ainv W a b).symm) u v
    rw [hmid]
    have hid : matMul F n d k X (matMul F d d k (matMul F d d d A Ainv) W) u v =
        matMul F n d k X (matMul F d d k (matId F d) W) u v :=
      matMul_congr F n d k _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F d d k _ _ _ _ hA.1 (fun _ _ => rfl) a b) u v
    rw [hid]
    exact matMul_congr F n d k _ _ _ _ (fun _ _ => rfl) (fun a b => matMul_id_left F d k W a b) u v
  have hGram : ∀ i j : Fin n,
      matMul F n k n
        (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))
        (matTranspose F (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))) i j =
      matMul F n k n (matMul F n d k X W) (matTranspose F (matMul F n d k X W)) i j := by
    intro i j
    have h1 :
        matMul F n k n
          (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))
          (matTranspose F (matMul F n d k (matMul F n d d X A) (matMul F d k k (matMul F d d k Ainv W) (matTranspose F Q)))) i j =
        matMul F n k n
          (matMul F n k k (matMul F n d k X W) (matTranspose F Q))
          (matTranspose F (matMul F n k k (matMul F n d k X W) (matTranspose F Q))) i j :=
      matMul_congr F n k n _ _ _ _ hXW (fun a b => hXW b a) i j
    rw [h1]
    have h2 :
        matMul F n k n
          (matMul F n k k (matMul F n d k X W) (matTranspose F Q))
          (matTranspose F (matMul F n k k (matMul F n d k X W) (matTranspose F Q))) i j =
        matMul F n k n
          (matMul F n k k (matMul F n d k X W) (matTranspose F Q))
          (matMul F k k n Q (matTranspose F (matMul F n d k X W))) i j :=
      matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
        (fun a b => matTranspose_mul F n k k (matMul F n d k X W) (matTranspose F Q) a b) i j
    rw [h2, matMul_assoc F n k k n (matMul F n d k X W) (matTranspose F Q)
          (matMul F k k n Q (matTranspose F (matMul F n d k X W))) i j]
    have h3 :
        matMul F n k n (matMul F n d k X W)
          (matMul F k k n (matTranspose F Q) (matMul F k k n Q (matTranspose F (matMul F n d k X W)))) i j =
        matMul F n k n (matMul F n d k X W)
          (matMul F k k n (matMul F k k k (matTranspose F Q) Q) (matTranspose F (matMul F n d k X W))) i j :=
      matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F k k k n (matTranspose F Q) Q (matTranspose F (matMul F n d k X W)) a b).symm) i j
    rw [h3]
    have h4 :
        matMul F n k n (matMul F n d k X W)
          (matMul F k k n (matMul F k k k (matTranspose F Q) Q) (matTranspose F (matMul F n d k X W))) i j =
        matMul F n k n (matMul F n d k X W)
          (matMul F k k n (matId F k) (matTranspose F (matMul F n d k X W))) i j :=
      matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F k k n _ _ _ _ hQ (fun _ _ => rfl) a b) i j
    rw [h4]
    exact matMul_congr F n k n _ _ _ _ (fun _ _ => rfl)
      (fun a b => matMul_id_left F k n (matTranspose F (matMul F n d k X W)) a b) i j
  refine ⟨hGram, matTrace_congr F n _ _ hGram, ?_⟩
  rw [frobSq_congr F n k _ _ hXW]
  exact frobSq_orth_right F n k k (matMul F n d k X W) Q hQ

-- ==========================================================================
-- Part 3: Unitary / Orthogonal Conjugation Trace & Frobenius Invariance
-- ==========================================================================

theorem matTrace_orth_conj (F : OrderedCharZeroField) (d : Nat)
    (Q : Mat F d d) (hQ : HasOrthonormalCols F d d Q) (M : Mat F d d) :
    matTrace F d (matMul F d d d (matMul F d d d Q M) (matTranspose F Q)) =
    matTrace F d M := by
  rw [matTrace_mul_comm F d d (matMul F d d d Q M) (matTranspose F Q)]
  have h1 : matTrace F d (matMul F d d d (matTranspose F Q) (matMul F d d d Q M)) =
      matTrace F d (matMul F d d d (matMul F d d d (matTranspose F Q) Q) M) :=
    matTrace_congr F d _ _ (fun i j => (matMul_assoc F d d d d (matTranspose F Q) Q M i j).symm)
  rw [h1]
  have h2 : matTrace F d (matMul F d d d (matMul F d d d (matTranspose F Q) Q) M) =
      matTrace F d (matMul F d d d (matId F d) M) :=
    matTrace_congr F d _ _ (fun i j => matMul_congr F d d d _ _ _ _ hQ (fun _ _ => rfl) i j)
  rw [h2]
  exact matTrace_congr F d _ _ (fun i j => matMul_id_left F d d M i j)

theorem frobSq_orth_biinvariant (F : OrderedCharZeroField) (m n : Nat)
    (Q : Mat F m m) (hQ : HasOrthonormalCols F m m Q)
    (R : Mat F n n) (hR : IsOrthogonal F n R)
    (M : Mat F m n) :
    frobSq F m n (matMul F m n n (matMul F m m n Q M) R) = frobSq F m n M := by
  have hRt : HasOrthonormalCols F n n (matTranspose F R) := hR.2
  have hrewrite :
      frobSq F m n (matMul F m n n (matMul F m m n Q M) R) =
      frobSq F m n (matMul F m n n (matMul F m m n Q M) (matTranspose F (matTranspose F R))) :=
    rfl
  rw [hrewrite, frobSq_orth_right F m n n (matMul F m m n Q M) (matTranspose F R) hRt]
  exact frobSq_orth_left F m m n Q hQ M

-- ==========================================================================
-- Part 4: Whitened Hyperplane-Bisector / Incentre Gauge Invariance
-- ==========================================================================

/-- Signed margin `u · z - b` to a hyperplane `(u, b)` in whitened space. -/
def hyperplaneMargin (F : OrderedCharZeroField) (k : Nat)
    (u : Fin k → F.R) (b : F.R) (z : Fin k → F.R) : F.R :=
  F.sub (dotProd F k u z) b

/-- Orthogonal gauge rotations `Q` (`Q^T Q = I_k`) and `GL(d)` coordinate changes
    `x' = A x`, `W' = Q W A^{-1}` leave every whitened hyperplane margin and
    every angle-bisector / Chebyshev incentre equidistance condition strictly invariant. -/
theorem whitened_bisector_margin_invariant (F : OrderedCharZeroField) (k d : Nat)
    (Q : Mat F k k) (hQ : HasOrthonormalCols F k k Q)
    (W : Mat F k d) (A Ainv : Mat F d d) (hA : IsInvertiblePair F d A Ainv)
    (u1 u2 : Fin k → F.R) (b1 b2 : F.R) (x : Fin d → F.R) :
    hyperplaneMargin F k (matVec F k k Q u1) b1
      (matVec F k d (matMul F k d d (matMul F k k d Q W) Ainv) (matVec F d d A x)) =
      hyperplaneMargin F k u1 b1 (matVec F k d W x) ∧
    (hyperplaneMargin F k (matVec F k k Q u1) b1
        (matVec F k d (matMul F k d d (matMul F k k d Q W) Ainv) (matVec F d d A x)) =
      hyperplaneMargin F k (matVec F k k Q u2) b2
        (matVec F k d (matMul F k d d (matMul F k k d Q W) Ainv) (matVec F d d A x)) ↔
      hyperplaneMargin F k u1 b1 (matVec F k d W x) =
      hyperplaneMargin F k u2 b2 (matVec F k d W x)) := by
  have hvec : (matVec F k d (matMul F k d d (matMul F k k d Q W) Ainv) (matVec F d d A x)) =
      matVec F k k Q (matVec F k d W x) := by
    funext i
    rw [matVec_mul F k d d (matMul F k d d (matMul F k k d Q W) Ainv) A x i]
    have h1 : matVec F k d (matMul F k d d (matMul F k d d (matMul F k k d Q W) Ainv) A) x i =
        matVec F k d (matMul F k d d (matMul F k k d Q W) (matMul F d d d Ainv A)) x i := by
      unfold matVec
      exact finSum_congr F d _ _ (fun j => by
        rw [matMul_assoc F k d d d (matMul F k k d Q W) Ainv A i j])
    rw [h1]
    have h2 : matVec F k d (matMul F k d d (matMul F k k d Q W) (matMul F d d d Ainv A)) x i =
        matVec F k d (matMul F k k d Q W) x i := by
      unfold matVec
      apply finSum_congr
      intro j
      have hid : matMul F k d d (matMul F k k d Q W) (matMul F d d d Ainv A) i j =
          matMul F k d d (matMul F k k d Q W) (matId F d) i j :=
        matMul_congr F k d d _ _ _ _ (fun _ _ => rfl) hA.2 i j
      rw [hid, matMul_id_right]
    rw [h2, ← matVec_mul F k k d Q W x i]
  have hm1 : hyperplaneMargin F k (matVec F k k Q u1) b1 (matVec F k k Q (matVec F k d W x)) =
      hyperplaneMargin F k u1 b1 (matVec F k d W x) := by
    unfold hyperplaneMargin
    rw [orthCols_preserves_dotProd F k Q hQ u1 (matVec F k d W x)]
  have hm2 : hyperplaneMargin F k (matVec F k k Q u2) b2 (matVec F k k Q (matVec F k d W x)) =
      hyperplaneMargin F k u2 b2 (matVec F k d W x) := by
    unfold hyperplaneMargin
    rw [orthCols_preserves_dotProd F k Q hQ u2 (matVec F k d W x)]
  rw [hvec, hm1, hm2]
  exact ⟨rfl, ⟨fun h => h, fun h => h⟩⟩

-- ==========================================================================
-- Part 5: Constructive QRat Separation & Pell d=8 Incentre Witness
-- ==========================================================================

def diag14Mat : Mat qField 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => qOfInt 1
  | ⟨0, _⟩, ⟨1, _⟩ => qOfInt 0
  | ⟨1, _⟩, ⟨0, _⟩ => qOfInt 0
  | ⟨1, _⟩, ⟨1, _⟩ => qOfInt 4

def zca14Mat : Mat qField 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => qOfInt 1
  | ⟨0, _⟩, ⟨1, _⟩ => qOfInt 0
  | ⟨1, _⟩, ⟨0, _⟩ => qOfInt 0
  | ⟨1, _⟩, ⟨1, _⟩ => qMk 1 4 (by decide)

def rot345Mat : Mat qField 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => qMk 3 5 (by decide)
  | ⟨0, _⟩, ⟨1, _⟩ => qMk (-4) 5 (by decide)
  | ⟨1, _⟩, ⟨0, _⟩ => qMk 4 5 (by decide)
  | ⟨1, _⟩, ⟨1, _⟩ => qMk 3 5 (by decide)

theorem fin2_ind (P : Fin 2 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩) (x : Fin 2) : P x := by
  cases x with
  | mk v hv =>
    match v, hv with
    | 0, _ => exact h0
    | 1, _ => exact h1

theorem rot345Mat_isOrthogonal : IsOrthogonal qField 2 rot345Mat := by
  constructor
  · intro a b
    refine fin2_ind (fun a => matMul qField 2 2 2 (matTranspose qField rot345Mat) rot345Mat a b = matId qField 2 a b) ?_ ?_ a
    · refine fin2_ind (fun b => matMul qField 2 2 2 (matTranspose qField rot345Mat) rot345Mat ⟨0, by decide⟩ b = matId qField 2 ⟨0, by decide⟩ b) ?_ ?_ b
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
    · refine fin2_ind (fun b => matMul qField 2 2 2 (matTranspose qField rot345Mat) rot345Mat ⟨1, by decide⟩ b = matId qField 2 ⟨1, by decide⟩ b) ?_ ?_ b
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
  · intro a b
    refine fin2_ind (fun a => matMul qField 2 2 2 rot345Mat (matTranspose qField rot345Mat) a b = matId qField 2 a b) ?_ ?_ a
    · refine fin2_ind (fun b => matMul qField 2 2 2 rot345Mat (matTranspose qField rot345Mat) ⟨0, by decide⟩ b = matId qField 2 ⟨0, by decide⟩ b) ?_ ?_ b
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
    · refine fin2_ind (fun b => matMul qField 2 2 2 rot345Mat (matTranspose qField rot345Mat) ⟨1, by decide⟩ b = matId qField 2 ⟨1, by decide⟩ b) ?_ ?_ b
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide

/-- Quantitative Scaled O(d) Procrustes Lower Bound (general `OrderedCharZeroField`):
    For any `A = diag(sigma)` and any `s ∈ F`, `R ∈ O(d)`,
    `2 * ||s R - diag(sigma)||_F^2 >= (|s|? -> even without sign: if s >= 0, (sigma_p - sigma_q)^2)`!
    More sharply, for ANY `s : F.R` (positive, zero, or negative!) and ANY `R` with orthonormal
    columns and `0 <= sigma_p`, `0 <= sigma_q`, we prove
    `2 * ||s R - diag(sigma)||_F^2 >= (sigma_q - sigma_p)^2`! -/
theorem scaled_procrustes_anisotropy_lb (F : OrderedCharZeroField) (d : Nat)
    (sigma : Fin d → F.R) (p q : Fin d) (hpq : p ≠ q)
    (hp0 : F.le F.zero (sigma p)) (hq0 : F.le F.zero (sigma q))
    (s : F.R) (R : Mat F d d) (hR : HasOrthonormalCols F d d R) :
    F.le (F.sq (F.sub (sigma p) (sigma q)))
      (F.mul (F.ofNat 2) (frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma)))) := by
  have hcol_eq : ∀ k : Fin d,
      finSum F d (fun i => F.sq (matSub F (matScale F s R) (matDiag F d sigma) i k)) =
      F.add (F.sub (F.sq s) (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma k) (R k k))))) (F.sq (sigma k)) := by
    intro k
    have hterm : ∀ i : Fin d,
        F.sq (matSub F (matScale F s R) (matDiag F d sigma) i k) =
        F.add (F.sub (F.mul (F.sq s) (F.mul (R i k) (R i k)))
                     (F.mul (F.mul (F.ofNat 2) (F.mul s (sigma k))) (F.mul (kronDelta F i k) (R i k))))
              (F.mul (F.sq (sigma k)) (kronDelta F i k)) := by
      intro i
      unfold matSub matScale matDiag OrderedCharZeroField.sq OrderedCharZeroField.sub
      cases hdec : Nat.decEq i.val k.val with
      | isTrue heq =>
        have hik : i = k := Fin.ext heq
        rw [hik, kronDelta_self, F.mul_one, F.mul_one, F.one_mul]
        rw [F.left_distrib, F.right_distrib, F.right_distrib,
            F.mul_neg, F.neg_mul, F.neg_mul_neg,
            F.mul_assoc s (R k k) (F.mul s (R k k)),
            ← F.mul_assoc (R k k) s (R k k), F.mul_comm (R k k) s,
            F.mul_assoc s (R k k) (R k k), ← F.mul_assoc s s,
            F.mul_comm (sigma k) (F.mul s (R k k)),
            F.two_mul, F.right_distrib, F.neg_add_distrib,
            F.mul_assoc s (sigma k) (R k k),
            F.mul_comm (sigma k) (R k k), ← F.mul_assoc s (R k k) (sigma k)]
        rw [F.add_assoc (F.mul (F.mul s s) (F.mul (R k k) (R k k))),
            ← F.add_assoc (F.neg (F.mul (F.mul s (R k k)) (sigma k)))
                          (F.neg (F.mul (F.mul s (R k k)) (sigma k)))
                          (F.mul (sigma k) (sigma k)),
            ← F.add_assoc]
      | isFalse hne =>
        have hik : i ≠ k := fun h => hne (congrArg Fin.val h)
        rw [kronDelta_ne F i k hik, F.mul_zero, F.zero_mul, F.mul_zero, F.mul_zero,
            F.neg_zero, F.add_zero, F.add_zero, F.add_zero]
        rw [F.mul_assoc s (R i k) (F.mul s (R i k)),
            ← F.mul_assoc (R i k) s (R i k), F.mul_comm (R i k) s,
            F.mul_assoc s (R i k) (R i k), ← F.mul_assoc s s]
    rw [finSum_congr F d _ _ hterm, finSum_add, finSum_sub,
        finSum_smul F (F.sq s) d, orth_col_sqNorm F d R hR k, F.mul_one,
        finSum_smul F (F.mul (F.ofNat 2) (F.mul s (sigma k))) d,
        finSum_kronDelta_left F d k (fun i => R i k),
        finSum_smul F (F.sq (sigma k)) d]
    have hsum_kd : finSum F d (fun i => kronDelta F i k) = F.one := by
      have h1 : finSum F d (fun i => kronDelta F i k) =
          finSum F d (fun i => F.mul (kronDelta F i k) F.one) :=
        finSum_congr F d _ _ (fun i => (F.mul_one _).symm)
      rw [h1, finSum_kronDelta_left]
    rw [hsum_kd, F.mul_one, F.mul_assoc (F.ofNat 2) (F.mul s (sigma k)) (R k k),
        F.mul_assoc s (sigma k) (R k k)]
  -- Express `frobSq` as column sum via `finSum_swap`
  have hfrob_cols :
      frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma)) =
      finSum F d (fun k => finSum F d (fun i => F.sq (matSub F (matScale F s R) (matDiag F d sigma) i k))) :=
    finSum_swap F d d _
  -- Sum over columns `p != q` is `<= frobSq`
  let colFn : Fin d → F.R := fun k =>
    finSum F d (fun i => F.sq (matSub F (matScale F s R) (matDiag F d sigma) i k))
  have hcol_nn : ∀ k : Fin d, F.le F.zero (colFn k) :=
    fun k => finSum_nonneg F d _ (fun i => F.sq_nonneg _)
  have htwo_cols : ∀ (n : Nat) (f : Fin n → F.R), (∀ i, F.le F.zero (f i)) →
      ∀ (a b : Fin n), a ≠ b → F.le (F.add (f a) (f b)) (finSum F n f) := by
    intro n
    induction n with
    | zero => intro _ _ a; exact Fin.elim0 a
    | succ n' ih =>
      intro f hnn a b hab
      unfold finSum
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ a.isLt) with halt | haeq
      · rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ b.isLt) with hblt | hbeq
        · have ha' : a = (⟨a.val, halt⟩ : Fin n').castSucc := Fin.ext rfl
          have hb' : b = (⟨b.val, hblt⟩ : Fin n').castSucc := Fin.ext rfl
          have hne' : (⟨a.val, halt⟩ : Fin n') ≠ ⟨b.val, hblt⟩ := by
            intro he; apply hab; rw [ha', hb', he]
          rw [ha', hb']
          exact F.add_le_of_le_of_nonneg _ _ _
            (ih (fun i => f i.castSucc) (fun i => hnn i.castSucc) _ _ hne')
            (hnn ⟨n', Nat.lt_succ_self n'⟩)
        · have ha' : a = (⟨a.val, halt⟩ : Fin n').castSucc := Fin.ext rfl
          have hb' : b = ⟨n', Nat.lt_succ_self n'⟩ := Fin.ext hbeq
          rw [ha', hb']
          exact F.le_add_right _ _ _ (finSum_ge_term F n' (fun i => f i.castSucc) (fun i => hnn i.castSucc) ⟨a.val, halt⟩)
      · rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ b.isLt) with hblt | hbeq
        · have ha' : a = ⟨n', Nat.lt_succ_self n'⟩ := Fin.ext haeq
          have hb' : b = (⟨b.val, hblt⟩ : Fin n').castSucc := Fin.ext rfl
          rw [ha', hb', F.add_comm]
          exact F.le_add_right _ _ _ (finSum_ge_term F n' (fun i => f i.castSucc) (fun i => hnn i.castSucc) ⟨b.val, hblt⟩)
        · exact False.elim (hab (Fin.ext (by omega)))
  have hcol_pair_le : F.le (F.add (colFn p) (colFn q))
      (frobSq F d d (matSub F (matScale F s R) (matDiag F d sigma))) := by
    rw [hfrob_cols]
    exact htwo_cols d colFn hcol_nn p q hpq
  -- Now bound `colFn k >= (|s| - sigma k)^2` by splitting on `0 <= s` vs `s < 0`
  have hsq_sub_exp : ∀ t a : F.R,
      F.mul (F.sub t a) (F.sub t a) =
      F.add (F.sub (F.sq t) (F.mul (F.ofNat 2) (F.mul t a))) (F.sq a) := by
    intro t a
    unfold OrderedCharZeroField.sq OrderedCharZeroField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib,
        F.mul_neg, F.neg_mul, F.neg_mul_neg, F.mul_comm a t,
        F.two_mul (F.mul t a), F.neg_add_distrib,
        F.add_assoc (F.mul t t),
        ← F.add_assoc (F.neg (F.mul t a)) (F.neg (F.mul t a)) (F.mul a a),
        ← F.add_assoc]
  rcases F.lt_total F.zero s with hs_pos | hs_zero | hs_neg
  · -- Case `s > 0`: use `t = s`, `R_{kk} <= 1`
    have hbound_k : ∀ k : Fin d, F.le F.zero (sigma k) →
        F.le (F.mul (F.sub s (sigma k)) (F.sub s (sigma k))) (colFn k) := by
      intro k hsig_nn
      change F.le _ (finSum F d _)
      rw [hcol_eq k, hsq_sub_exp s (sigma k)]
      apply F.le_add_right
      -- Need `s^2 - 2 s sigma_k <= s^2 - 2 s sigma_k R_{kk}`
      unfold OrderedCharZeroField.sub
      apply F.le_add_left
      -- Need `-(2 s sigma_k) <= -(2 s sigma_k R_{kk})`, i.e., `2 s sigma_k R_{kk} <= 2 s sigma_k`
      have hc_nn : F.le F.zero (F.mul (F.ofNat 2) (F.mul s (sigma k))) :=
        F.mul_nonneg _ _ (Or.inl (F.ofNat_pos 1)) (F.mul_nonneg s (sigma k) (Or.inl hs_pos) hsig_nn)
      have hR_le1 := (orth_diag_entry_bounds F d R hR k).2
      have hm := F.mul_le_mul_of_nonneg_left (F.mul (F.ofNat 2) (F.mul s (sigma k))) (R k k) F.one hc_nn hR_le1
      rw [F.mul_one, F.mul_assoc (F.ofNat 2) (F.mul s (sigma k)) (R k k), F.mul_assoc s (sigma k) (R k k)] at hm
      rcases hm with hlt | heq
      · left
        have h1 := F.lt_add_left (F.neg (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma k) (R k k))))) _ _ hlt
        rw [F.neg_add] at h1
        have h2 := F.lt_add_right F.zero _ (F.neg (F.mul (F.ofNat 2) (F.mul s (sigma k)))) h1
        rw [F.zero_add, F.add_assoc, F.add_neg, F.add_zero] at h2
        exact h2
      · right; rw [heq]
    have hsum_ge := F.add_le_add _ _ _ _ (hbound_k p hp0) (hbound_k q hq0)
    have h2_ge := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl (F.ofNat_pos 1))
      (F.le_trans _ _ _ hsum_ge hcol_pair_le)
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq s (sigma p) (sigma q)) h2_ge
  · -- Case `0 = s`
    have hbound_k : ∀ k : Fin d,
        F.le (F.mul (F.sub F.zero (sigma k)) (F.sub F.zero (sigma k))) (colFn k) := by
      intro k
      change F.le _ (finSum F d _)
      rw [hcol_eq k, ← hs_zero, hsq_sub_exp F.zero (sigma k),
          F.zero_mul (F.mul (sigma k) (R k k)), F.zero_mul (sigma k)]
      exact F.le_refl _
    have hsum_ge := F.add_le_add _ _ _ _ (hbound_k p) (hbound_k q)
    have h2_ge := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl (F.ofNat_pos 1))
      (F.le_trans _ _ _ hsum_ge hcol_pair_le)
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq F.zero (sigma p) (sigma q)) h2_ge
  · -- Case `s < 0`: use `t = -s > 0`, `-1 <= R_{kk}` so `(-s)(-R_{kk}) <= -s`
    have hns_pos : F.lt F.zero (F.neg s) := F.neg_pos_of_lt_zero s hs_neg
    have hbound_k : ∀ k : Fin d, F.le F.zero (sigma k) →
        F.le (F.mul (F.sub (F.neg s) (sigma k)) (F.sub (F.neg s) (sigma k))) (colFn k) := by
      intro k hsig_nn
      change F.le _ (finSum F d _)
      rw [hcol_eq k, hsq_sub_exp (F.neg s) (sigma k)]
      have hsq_neg : F.sq (F.neg s) = F.sq s := F.neg_mul_neg s s
      rw [hsq_neg]
      apply F.le_add_right
      unfold OrderedCharZeroField.sub
      apply F.le_add_left
      -- Need `-(2 (-s) sigma_k) <= -(2 s sigma_k R_{kk})`
      -- Note `2 s sigma_k R_{kk} = -(2 (-s) sigma_k R_{kk})`, so `-(2 s sigma_k R_{kk}) = 2 (-s) sigma_k R_{kk}`
      -- Wait: actually `2 s sigma_k R_{kk} <= 2 (-s) sigma_k`!
      -- Because `-(R_{kk}) <= 1` (`-1 <= R_{kk}`), wait: we want `2 s sigma_k R_{kk} <= 2 (-s) sigma_k`,
      -- i.e. `2 (-s) sigma_k (-R_{kk}) <= 2 (-s) sigma_k`!
      have hc_nn : F.le F.zero (F.mul (F.ofNat 2) (F.mul (F.neg s) (sigma k))) :=
        F.mul_nonneg _ _ (Or.inl (F.ofNat_pos 1)) (F.mul_nonneg (F.neg s) (sigma k) (Or.inl hns_pos) hsig_nn)
      have hR_ge_m1 := (orth_diag_entry_bounds F d R hR k).1
      have hnR_le1 : F.le (F.neg (R k k)) F.one := by
        rcases hR_ge_m1 with hlt | heq
        · left
          have h1 := F.lt_add_left (F.neg (R k k)) (F.neg F.one) (R k k) hlt
          rw [F.neg_add] at h1
          have h2 := F.lt_add_right _ F.zero F.one h1
          rw [F.zero_add, F.add_assoc, F.neg_add, F.add_zero] at h2
          exact h2
        · right
          rw [← heq, F.neg_neg]
      have hm := F.mul_le_mul_of_nonneg_left (F.mul (F.ofNat 2) (F.mul (F.neg s) (sigma k)))
        (F.neg (R k k)) F.one hc_nn hnR_le1
      rw [F.mul_one] at hm
      have heq_lhs : F.mul (F.mul (F.ofNat 2) (F.mul (F.neg s) (sigma k))) (F.neg (R k k)) =
          F.mul (F.ofNat 2) (F.mul s (F.mul (sigma k) (R k k))) := by
        rw [F.neg_mul s (sigma k), F.mul_neg (F.ofNat 2), F.neg_mul_neg,
            F.mul_assoc (F.ofNat 2) (F.mul s (sigma k)) (R k k), F.mul_assoc s (sigma k) (R k k)]
      rw [heq_lhs] at hm
      rcases hm with hlt | heq
      · left
        have h1 := F.lt_add_left (F.neg (F.mul (F.ofNat 2) (F.mul s (F.mul (sigma k) (R k k))))) _ _ hlt
        rw [F.neg_add] at h1
        have h2 := F.lt_add_right F.zero _ (F.neg (F.mul (F.ofNat 2) (F.mul (F.neg s) (sigma k)))) h1
        rw [F.zero_add, F.add_assoc, F.add_neg, F.add_zero] at h2
        exact h2
      · right; rw [heq]
    have hsum_ge := F.add_le_add _ _ _ _ (hbound_k p hp0) (hbound_k q hq0)
    have h2_ge := F.mul_le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl (F.ofNat_pos 1))
      (F.le_trans _ _ _ hsum_ge hcol_pair_le)
    exact F.le_trans _ _ _ (F.two_sq_sum_ge_diff_sq (F.neg s) (sigma p) (sigma q)) h2_ge

/-- Constructive `QRat` separation witness for `diag(1, 4)`:
    1. Every scaled orthogonal Procrustes map `s R` (`s : QRat`, `R ∈ O(2)`) incurs
       strictly positive Frobenius error `frobSq (s R - diag(1, 4)) >= 9/2 > 0`;
    2. Covariant ZCA whitening `zca14Mat = diag(1, 1/4)` achieves exact `0` Frobenius
       error (`frobSq (diag(1, 4) * zca14Mat - I_2) = 0`) and exact `0` rotated-whitened
       Gram discrepancy under `rot345Mat ∈ O(2)`. -/
theorem anisotropic_diag14_separation_witness_q :
    (∀ (s : QRat) (R : Mat qField 2 2), IsOrthogonal qField 2 R →
      qField.le (qMk 9 2 (by decide)) (frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat)) ∧
      qField.lt qZero (frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat))) ∧
    frobSq qField 2 2 (matSub qField (matMul qField 2 2 2 diag14Mat zca14Mat) (matId qField 2)) = qZero ∧
    frobSq qField 2 2
      (matSub qField
        (matMul qField 2 2 2
          (matMul qField 2 2 2 diag14Mat (matMul qField 2 2 2 zca14Mat rot345Mat))
          (matTranspose qField (matMul qField 2 2 2 diag14Mat (matMul qField 2 2 2 zca14Mat rot345Mat))))
        (matId qField 2)) = qZero := by
  let sig14 : Fin 2 → QRat := fun i => match i.val with | 0 => qOfInt 1 | _ => qOfInt 4
  have hdiag_eq : ∀ i j : Fin 2, diag14Mat i j = matDiag qField 2 sig14 i j := by
    intro i j
    refine fin2_ind (fun i => diag14Mat i j = matDiag qField 2 sig14 i j) ?_ ?_ i
    · refine fin2_ind (fun j => diag14Mat ⟨0, by decide⟩ j = matDiag qField 2 sig14 ⟨0, by decide⟩ j) ?_ ?_ j
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
    · refine fin2_ind (fun j => diag14Mat ⟨1, by decide⟩ j = matDiag qField 2 sig14 ⟨1, by decide⟩ j) ?_ ?_ j
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
  refine ⟨?_, ?_, ?_⟩
  · intro s R hR
    let i0 : Fin 2 := ⟨0, by decide⟩
    let i1 : Fin 2 := ⟨1, by decide⟩
    have hp0 : qField.le qField.zero (sig14 i0) := Or.inl (qMk_lt_of_cross (by decide))
    have hq0 : qField.le qField.zero (sig14 i1) := Or.inl (qMk_lt_of_cross (by decide))
    have hne : i0 ≠ i1 := fun h => by
      have hv : 0 = 1 := congrArg Fin.val h; omega
    have hlb2 := scaled_procrustes_anisotropy_lb qField 2 sig14 i0 i1
      hne hp0 hq0 s R hR.1
    have h9 : qField.sq (qField.sub (sig14 i0) (sig14 i1)) = qOfInt 9 := by
      apply qMk_eq_of_cross; decide
    have hlb9 : qField.le (qOfInt 9)
        (qField.mul (qField.ofNat 2) (frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat))) := by
      have hrew : frobSq qField 2 2 (matSub qField (matScale qField s R) (matDiag qField 2 sig14)) =
          frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat) :=
        frobSq_congr qField 2 2 _ _ (fun i j => by unfold matSub; rw [hdiag_eq i j])
      exact qField.le_trans _ _ _ (Or.inr h9.symm)
        (qField.le_trans _ _ _ hlb2 (Or.inr (congrArg (qField.mul (qField.ofNat 2)) hrew)))
    have hhalf_pos : qField.lt qField.zero (qMk 1 2 (by decide)) := qMk_lt_of_cross (by decide)
    have hmul_half := qField.mul_le_mul_of_nonneg_left (qMk 1 2 (by decide)) _ _ (Or.inl hhalf_pos) hlb9
    have h92 : qField.mul (qMk 1 2 (by decide)) (qOfInt 9) = qMk 9 2 (by decide) := by
      apply qMk_eq_of_cross; decide
    have hrhs_eq :
        qField.mul (qMk 1 2 (by decide))
          (qField.mul (qField.ofNat 2) (frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat))) =
        frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat) := by
      have h2half : qField.mul (qMk 1 2 (by decide)) (qField.ofNat 2) = qField.one := by
        rw [qField_ofNat_eq 2]
        apply qMk_eq_of_cross; decide
      exact (qField.mul_assoc (qMk 1 2 (by decide)) (qField.ofNat 2) _).symm.trans
        ((congrArg (fun u => qField.mul u _) h2half).trans (qField.one_mul _))
    have hfinal : qField.le (qMk 9 2 (by decide))
        (frobSq qField 2 2 (matSub qField (matScale qField s R) diag14Mat)) :=
      qField.le_trans _ _ _ (Or.inr h92.symm) (qField.le_trans _ _ _ hmul_half (Or.inr hrhs_eq))
    have hpos92 : qField.lt qField.zero (qMk 9 2 (by decide)) := qMk_lt_of_cross (by decide)
    exact ⟨hfinal, qField.lt_of_lt_of_le qField.zero (qMk 9 2 (by decide)) _ hpos92 hfinal⟩
  · -- `frobSq (diag14Mat * zca14Mat - I_2) = 0`
    apply qMk_eq_of_cross; decide
  · -- `frobSq ((diag14Mat * zca14Mat * rot345Mat)(...)^T - I_2) = 0`
    apply qMk_eq_of_cross; decide

/-- Exact Pell square-triangular (`d = 8`, `8 * 9 / 2 = 6^2`) rational witness connecting
    `incentre-lattices` simplicial incentre-to-vertex subdivision (`lambda_inc = 3/7`)
    against barycentric collapse (`lambda_cent = 1/9`). -/
theorem pell_d8_incentre_vs_centroid_witness_q :
    qField.div (qOfInt 2) (qField.mul (qOfInt 8) (qOfInt 9)) = qField.sq (qMk 1 6 (by decide)) ∧
    qField.div qOne (qField.add qOne (qField.mul (qOfInt 8) (qMk 1 6 (by decide)))) = qMk 3 7 (by decide) ∧
    qField.lt (qMk 1 9 (by decide)) (qMk 3 7 (by decide)) := by
  refine ⟨?_, ?_, qMk_lt_of_cross (by decide)⟩
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide

end WhiteningHadamard
