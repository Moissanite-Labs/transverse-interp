-- SPDX-License-Identifier: Apache-2.0
-- Module 2: Exact Gram-Schmidt Orthogonalization, Mutual Orthogonality,
-- Pythagorean / Parseval Residual Energy Conservation, V = U R & V^T V = R^T D R
-- Factorizations, and Constructive 3-Vector QRat Witness.
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import WhiteningHadamard.FieldQ

namespace WhiteningHadamard

-- ==========================================================================
-- Part 1: 2-Vector Orthogonal Projection & Residual Energy Identity
-- ==========================================================================

def orthProj (F : OrderedCharZeroField) (d : Nat) (u v : Fin d → F.R) : Fin d → F.R :=
  vecScale F d (F.div (dotProd F d u v) (sqNorm F d u)) u

def gsStep (F : OrderedCharZeroField) (d : Nat) (u v : Fin d → F.R) : Fin d → F.R :=
  vecSub F d v (orthProj F d u v)

theorem vec_proj_add_residual (F : OrderedCharZeroField) (d : Nat) (p v : Fin d → F.R) :
    vecAdd F d p (vecSub F d v p) = v := by
  funext l
  unfold vecAdd vecSub
  rw [F.add_comm (p l), F.sub_add_cancel]

theorem orthProj_residual_orth (F : OrderedCharZeroField) (d : Nat)
    (u v : Fin d → F.R) (hu : sqNorm F d u ≠ F.zero) :
    dotProd F d (gsStep F d u v) u = F.zero ∧
    dotProd F d u (gsStep F d u v) = F.zero := by
  have h1 : dotProd F d (gsStep F d u v) u = F.zero := by
    unfold gsStep orthProj
    rw [dotProd_sub_left, dotProd_scale_left]
    change F.sub (dotProd F d v u) (F.mul (F.div (dotProd F d u v) (sqNorm F d u)) (sqNorm F d u)) = F.zero
    rw [F.div_mul_cancel _ _ hu, dotProd_comm F d v u, F.sub_self]
  exact ⟨h1, by rw [dotProd_comm F d u, h1]⟩

theorem orthProj_orth_to_gsStep (F : OrderedCharZeroField) (d : Nat)
    (u v : Fin d → F.R) (hu : sqNorm F d u ≠ F.zero) :
    dotProd F d (orthProj F d u v) (gsStep F d u v) = F.zero := by
  unfold orthProj
  rw [dotProd_scale_left, (orthProj_residual_orth F d u v hu).2, F.mul_zero]

theorem gsStep_pythagorean (F : OrderedCharZeroField) (d : Nat)
    (u v : Fin d → F.R) (hu : sqNorm F d u ≠ F.zero) :
    sqNorm F d v = F.add (sqNorm F d (orthProj F d u v)) (sqNorm F d (gsStep F d u v)) := by
  have hv : v = vecAdd F d (orthProj F d u v) (gsStep F d u v) :=
    (vec_proj_add_residual F d (orthProj F d u v) v).symm
  conv => lhs; rw [hv]
  exact sqNorm_add_orth F d (orthProj F d u v) (gsStep F d u v) (orthProj_orth_to_gsStep F d u v hu)

-- ==========================================================================
-- Part 2: Finite-Basis Span Projection & Parseval Conservation
-- ==========================================================================

def IsPairwiseOrth (F : OrderedCharZeroField) (d m : Nat) (U : Fin m → Fin d → F.R) : Prop :=
  ∀ i j : Fin m, i ≠ j → dotProd F d (U i) (U j) = F.zero

def spanProj (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (v : Fin d → F.R) : Fin d → F.R :=
  fun l => finSum F m (fun j => orthProj F d (U j) v l)

theorem dotProd_finSum_left (F : OrderedCharZeroField) (d : Nat) :
    (m : Nat) → (G : Fin m → Fin d → F.R) → (w : Fin d → F.R) →
    dotProd F d (fun l => finSum F m (fun j => G j l)) w =
    finSum F m (fun j => dotProd F d (G j) w)
  | 0, _, w => by
    change dotProd F d (fun _ => F.zero) w = F.zero
    exact dotProd_zero_left F d w
  | m + 1, G, w => by
    change dotProd F d (vecAdd F d (fun l => finSum F m (fun j => G j.castSucc l)) (G ⟨m, Nat.lt_succ_self m⟩)) w =
      F.add (finSum F m (fun j => dotProd F d (G j.castSucc) w)) (dotProd F d (G ⟨m, Nat.lt_succ_self m⟩) w)
    rw [dotProd_add_left, dotProd_finSum_left F d m (fun j => G j.castSucc) w]

theorem dotProd_spanProj_basis (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (horth : IsPairwiseOrth F d m U)
    (hnorm : ∀ j : Fin m, sqNorm F d (U j) ≠ F.zero)
    (v : Fin d → F.R) (i : Fin m) :
    dotProd F d (spanProj F d m U v) (U i) = dotProd F d (U i) v := by
  unfold spanProj
  rw [dotProd_finSum_left F d m (fun j => orthProj F d (U j) v) (U i)]
  have hterm : ∀ j : Fin m,
      dotProd F d (orthProj F d (U j) v) (U i) =
      if i = j then dotProd F d (U j) v else F.zero := by
    intro j
    unfold orthProj
    rw [dotProd_scale_left]
    by_cases hij : i = j
    · rw [ite_pos hij, ← hij]
      change F.mul (F.div (dotProd F d (U i) v) (sqNorm F d (U i))) (sqNorm F d (U i)) = dotProd F d (U i) v
      exact F.div_mul_cancel _ _ (hnorm i)
    · rw [ite_neg hij]
      have hji : j ≠ i := fun h => hij h.symm
      rw [horth j i hji, F.mul_zero]
  rw [finSum_congr F m _ _ hterm, finSum_ite_eq F m i (fun j => dotProd F d (U j) v)]

theorem spanProj_residual_orth (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (horth : IsPairwiseOrth F d m U)
    (hnorm : ∀ j : Fin m, sqNorm F d (U j) ≠ F.zero)
    (v : Fin d → F.R) (i : Fin m) :
    dotProd F d (vecSub F d v (spanProj F d m U v)) (U i) = F.zero := by
  rw [dotProd_sub_left, dotProd_spanProj_basis F d m U horth hnorm v i,
      dotProd_comm F d v (U i), F.sub_self]

theorem spanProj_orth_to_residual (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (horth : IsPairwiseOrth F d m U)
    (hnorm : ∀ j : Fin m, sqNorm F d (U j) ≠ F.zero)
    (v : Fin d → F.R) :
    dotProd F d (spanProj F d m U v) (vecSub F d v (spanProj F d m U v)) = F.zero := by
  have h1 := dotProd_finSum_left F d m (fun j => orthProj F d (U j) v) (vecSub F d v (spanProj F d m U v))
  change dotProd F d (fun l => finSum F m (fun j => orthProj F d (U j) v l))
      (vecSub F d v (spanProj F d m U v)) = F.zero
  rw [h1]
  have hz : ∀ j : Fin m,
      dotProd F d (orthProj F d (U j) v) (vecSub F d v (spanProj F d m U v)) = F.zero := by
    intro j
    unfold orthProj
    rw [dotProd_scale_left, dotProd_comm F d (U j) (vecSub F d v (spanProj F d m U v)),
        spanProj_residual_orth F d m U horth hnorm v j, F.mul_zero]
  rw [finSum_congr F m _ (fun _ => F.zero) hz, finSum_zero]

theorem spanProj_sqNorm_parseval (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (horth : IsPairwiseOrth F d m U)
    (hnorm : ∀ j : Fin m, sqNorm F d (U j) ≠ F.zero)
    (v : Fin d → F.R) :
    sqNorm F d (spanProj F d m U v) =
    finSum F m (fun j => F.div (F.sq (dotProd F d (U j) v)) (sqNorm F d (U j))) := by
  change dotProd F d (fun l => finSum F m (fun j => orthProj F d (U j) v l)) (spanProj F d m U v) =
    finSum F m (fun j => F.div (F.sq (dotProd F d (U j) v)) (sqNorm F d (U j)))
  rw [dotProd_finSum_left F d m (fun j => orthProj F d (U j) v) (spanProj F d m U v)]
  apply finSum_congr
  intro j
  unfold orthProj
  rw [dotProd_scale_left, dotProd_comm F d (U j) (spanProj F d m U v),
      dotProd_spanProj_basis F d m U horth hnorm v j,
      F.mul_comm, F.mul_div_assoc]
  rfl

theorem spanProj_pythagorean_parseval (F : OrderedCharZeroField) (d m : Nat)
    (U : Fin m → Fin d → F.R) (horth : IsPairwiseOrth F d m U)
    (hnorm : ∀ j : Fin m, sqNorm F d (U j) ≠ F.zero)
    (v : Fin d → F.R) :
    sqNorm F d v = F.add (sqNorm F d (spanProj F d m U v))
                         (sqNorm F d (vecSub F d v (spanProj F d m U v))) ∧
    sqNorm F d (spanProj F d m U v) =
      finSum F m (fun j => F.div (F.sq (dotProd F d (U j) v)) (sqNorm F d (U j))) := by
  refine ⟨?_, spanProj_sqNorm_parseval F d m U horth hnorm v⟩
  have hv : v = vecAdd F d (spanProj F d m U v) (vecSub F d v (spanProj F d m U v)) :=
    (vec_proj_add_residual F d (spanProj F d m U v) v).symm
  conv => lhs; rw [hv]
  exact sqNorm_add_orth F d _ _ (spanProj_orth_to_residual F d m U horth hnorm v)

-- ==========================================================================
-- Part 3: Recursive Gram-Schmidt Basis & Mutual Orthogonality
-- ==========================================================================

theorem dite_pos {α : Sort _} {c : Prop} [Decidable c] {t : c → α} {e : ¬ c → α} (h : c) :
    dite c t e = t h := by
  cases ‹Decidable c› with
  | isFalse hn => exact False.elim (hn h)
  | isTrue _ => rfl

theorem dite_neg {α : Sort _} {c : Prop} [Decidable c] {t : c → α} {e : ¬ c → α} (h : ¬ c) :
    dite c t e = e h := by
  cases ‹Decidable c› with
  | isFalse _ => rfl
  | isTrue hp => exact False.elim (h hp)

def gsBasis (F : OrderedCharZeroField) (d : Nat) :
    (k : Nat) → (Fin k → Fin d → F.R) → (Fin k → Fin d → F.R)
  | 0, _ => fun i => Fin.elim0 i
  | k + 1, V => fun i =>
    if hlt : i.val < k then
      gsBasis F d k (fun j => V j.castSucc) ⟨i.val, hlt⟩
    else
      vecSub F d (V (Fin.last k))
        (spanProj F d k (gsBasis F d k (fun j => V j.castSucc)) (V (Fin.last k)))

theorem gsBasis_castSucc (F : OrderedCharZeroField) (d k : Nat)
    (V : Fin (k + 1) → Fin d → F.R) (j : Fin k) :
    gsBasis F d (k + 1) V j.castSucc = gsBasis F d k (fun r => V r.castSucc) j :=
  dite_pos j.isLt

theorem gsBasis_last (F : OrderedCharZeroField) (d k : Nat)
    (V : Fin (k + 1) → Fin d → F.R) :
    gsBasis F d (k + 1) V (Fin.last k) =
    vecSub F d (V (Fin.last k))
      (spanProj F d k (gsBasis F d k (fun r => V r.castSucc)) (V (Fin.last k))) :=
  dite_neg (Nat.lt_irrefl k)

theorem gsBasis_prefix_eq (F : OrderedCharZeroField) (d : Nat) :
    (k : Nat) → (m : Nat) → (hmk : m ≤ k) → (V : Fin k → Fin d → F.R) → (i : Fin m) →
    gsBasis F d m (fun r => V ⟨r.val, Nat.lt_of_lt_of_le r.isLt hmk⟩) i =
    gsBasis F d k V ⟨i.val, Nat.lt_of_lt_of_le i.isLt hmk⟩
  | 0, m, hmk, _, i => by
    have hm0 : m = 0 := by omega
    subst hm0
    exact Fin.elim0 i
  | k + 1, m, hmk, V, i => by
    rcases Nat.lt_or_eq_of_le hmk with hlt | heq
    · have hm_le : m ≤ k := by omega
      have hcast : (⟨i.val, Nat.lt_of_lt_of_le i.isLt hmk⟩ : Fin (k + 1)) =
          (⟨i.val, Nat.lt_of_lt_of_le i.isLt hm_le⟩ : Fin k).castSucc := Fin.ext rfl
      rw [hcast, gsBasis_castSucc]
      exact gsBasis_prefix_eq F d k m hm_le (fun r => V r.castSucc) i
    · subst heq
      rfl

theorem gsBasis_mutual_orth (F : OrderedCharZeroField) (d : Nat) :
    (k : Nat) → (V : Fin k → Fin d → F.R) →
    (∀ j : Fin k, sqNorm F d (gsBasis F d k V j) ≠ F.zero) →
    IsPairwiseOrth F d k (gsBasis F d k V)
  | 0, _, _ => fun i => Fin.elim0 i
  | k + 1, V, hnorm => by
    have hnorm_prev : ∀ j : Fin k, sqNorm F d (gsBasis F d k (fun r => V r.castSucc) j) ≠ F.zero := by
      intro j
      rw [← gsBasis_castSucc F d k V j]
      exact hnorm j.castSucc
    have ih := gsBasis_mutual_orth F d k (fun r => V r.castSucc) hnorm_prev
    intro i j hij
    refine Fin.lastCases
      (motive := fun x => x ≠ j → dotProd F d (gsBasis F d (k + 1) V x) (gsBasis F d (k + 1) V j) = F.zero)
      (fun hlast_ne => by
        refine Fin.lastCases
          (motive := fun y => Fin.last k ≠ y →
            dotProd F d (gsBasis F d (k + 1) V (Fin.last k)) (gsBasis F d (k + 1) V y) = F.zero)
          (fun hne_self => False.elim (hne_self rfl))
          (fun j0 _ => by
            rw [gsBasis_last, gsBasis_castSucc]
            exact spanProj_residual_orth F d k (gsBasis F d k (fun r => V r.castSucc)) ih hnorm_prev (V (Fin.last k)) j0)
          j hlast_ne)
      (fun i0 hi0_ne => by
        refine Fin.lastCases
          (motive := fun y => i0.castSucc ≠ y →
            dotProd F d (gsBasis F d (k + 1) V i0.castSucc) (gsBasis F d (k + 1) V y) = F.zero)
          (fun _ => by
            rw [dotProd_comm F d, gsBasis_last, gsBasis_castSucc]
            exact spanProj_residual_orth F d k (gsBasis F d k (fun r => V r.castSucc)) ih hnorm_prev (V (Fin.last k)) i0)
          (fun j0 hij_cast => by
            rw [gsBasis_castSucc, gsBasis_castSucc]
            have hne0 : i0 ≠ j0 := fun heq => hij_cast (congrArg Fin.castSucc heq)
            exact ih i0 j0 hne0)
          j hi0_ne)
      i hij

-- ==========================================================================
-- Part 4: Upper-Triangular QR Factor V = U R & Gram V^T V = R^T D R
-- ==========================================================================

def gsColVecs (F : OrderedCharZeroField) (d k : Nat) (V : Mat F d k) : Fin k → Fin d → F.R :=
  gsBasis F d k (fun j l => V l j)

def gsMatU (F : OrderedCharZeroField) (d k : Nat) (V : Mat F d k) : Mat F d k :=
  fun l j => gsColVecs F d k V j l

def gsMatR (F : OrderedCharZeroField) (d k : Nat) (V : Mat F d k) : Mat F k k :=
  fun i j =>
    if i.val < j.val then
      F.div (dotProd F d (gsColVecs F d k V i) (fun l => V l j))
            (sqNorm F d (gsColVecs F d k V i))
    else if i = j then
      F.one
    else
      F.zero

def gsMatD (F : OrderedCharZeroField) (d k : Nat) (V : Mat F d k) : Mat F k k :=
  matDiag F k (fun j => sqNorm F d (gsColVecs F d k V j))

theorem gsMatR_upper_triangular (F : OrderedCharZeroField) (d k : Nat) (V : Mat F d k) :
    (∀ i j : Fin k, j.val < i.val → gsMatR F d k V i j = F.zero) ∧
    (∀ i : Fin k, gsMatR F d k V i i = F.one) := by
  constructor
  · intro i j hlt
    unfold gsMatR
    have hnot_lt : ¬ (i.val < j.val) := by omega
    have hne : i ≠ j := fun h => by have hv := congrArg Fin.val h; omega
    rw [ite_neg hnot_lt, ite_neg hne]
  · intro i
    unfold gsMatR
    have hnot_lt : ¬ (i.val < i.val) := by omega
    rw [ite_neg hnot_lt, ite_pos rfl]

theorem finSum_split_at (F : OrderedCharZeroField) :
    (k : Nat) → (j : Fin k) → (f : Fin k → F.R) →
    (∀ i : Fin k, j.val < i.val → f i = F.zero) →
    finSum F k f = F.add (finSum F j.val (fun r => f ⟨r.val, Nat.lt_trans r.isLt j.isLt⟩)) (f j)
  | 0, j, _, _ => Fin.elim0 j
  | k + 1, ⟨jv, hjv⟩, f, hzero => by
    change F.add (finSum F k (fun i => f i.castSucc)) (f ⟨k, Nat.lt_succ_self k⟩) =
      F.add (finSum F jv (fun r => f ⟨r.val, Nat.lt_trans r.isLt hjv⟩)) (f ⟨jv, hjv⟩)
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hjv) with hlt | heq
    · have hlast0 : f ⟨k, Nat.lt_succ_self k⟩ = F.zero := hzero ⟨k, Nat.lt_succ_self k⟩ hlt
      rw [hlast0, F.add_zero]
      exact finSum_split_at F k ⟨jv, hlt⟩ (fun i => f i.castSucc)
        (fun i hi => hzero i.castSucc hi)
    · subst heq
      rfl

/-- Exact `V = U R` factorization for arbitrary `d × k` matrices over `F`. -/
theorem gs_qr_factorization (F : OrderedCharZeroField) (d k : Nat)
    (V : Mat F d k) (l : Fin d) (j : Fin k) :
    matMul F d k k (gsMatU F d k V) (gsMatR F d k V) l j = V l j := by
  unfold matMul
  have hzero_above : ∀ i : Fin k, j.val < i.val →
      F.mul (gsMatU F d k V l i) (gsMatR F d k V i j) = F.zero := by
    intro i hlt
    rw [(gsMatR_upper_triangular F d k V).1 i j hlt, F.mul_zero]
  rw [finSum_split_at F k j (fun i => F.mul (gsMatU F d k V l i) (gsMatR F d k V i j)) hzero_above]
  rw [(gsMatR_upper_triangular F d k V).2 j, F.mul_one]
  -- Relate `gsColVecs` at `j` and `< j` to `gsBasis` at step `j.val + 1`
  have hj_le : j.val + 1 ≤ k := j.isLt
  let Vpre : Fin (j.val + 1) → Fin d → F.R := fun r m => V m ⟨r.val, Nat.lt_of_lt_of_le r.isLt hj_le⟩
  have h_uj : gsMatU F d k V l j = gsBasis F d (j.val + 1) Vpre (Fin.last j.val) l := by
    unfold gsMatU gsColVecs
    have h1 := gsBasis_prefix_eq F d k (j.val + 1) hj_le (fun c m => V m c) (Fin.last j.val)
    exact (congrArg (fun fn => fn l) h1).symm
  have h_sum : finSum F j.val (fun r =>
        F.mul (gsMatU F d k V l ⟨r.val, Nat.lt_trans r.isLt j.isLt⟩)
              (gsMatR F d k V ⟨r.val, Nat.lt_trans r.isLt j.isLt⟩ j)) =
      spanProj F d j.val (gsBasis F d j.val (fun r => Vpre r.castSucc)) (Vpre (Fin.last j.val)) l := by
    unfold spanProj orthProj vecScale
    apply finSum_congr
    intro r
    have hr_lt : (⟨r.val, Nat.lt_trans r.isLt j.isLt⟩ : Fin k).val < j.val := r.isLt
    unfold gsMatR
    rw [ite_pos hr_lt]
    have h_ur : gsColVecs F d k V ⟨r.val, Nat.lt_trans r.isLt j.isLt⟩ =
        gsBasis F d j.val (fun s => Vpre s.castSucc) r := by
      unfold gsColVecs
      have h1 := gsBasis_prefix_eq F d k (j.val + 1) hj_le (fun c m => V m c) r.castSucc
      have h2 := gsBasis_castSucc F d j.val Vpre r
      exact h1.symm.trans h2
    unfold gsMatU
    rw [h_ur]
    have hvj : (fun m => V m j) = Vpre (Fin.last j.val) := by
      funext m
      exact congrArg (V m) (Fin.ext rfl)
    rw [hvj, F.mul_comm]
  rw [h_sum, h_uj, gsBasis_last F d j.val Vpre]
  unfold vecSub
  rw [F.add_comm, F.sub_add_cancel]
  exact congrArg (V l) (Fin.ext rfl)

theorem gs_gram_orth_cols (F : OrderedCharZeroField) (d k : Nat)
    (V : Mat F d k) (hnorm : ∀ j : Fin k, sqNorm F d (gsColVecs F d k V j) ≠ F.zero)
    (a b : Fin k) :
    matMul F k d k (matTranspose F (gsMatU F d k V)) (gsMatU F d k V) a b =
    gsMatD F d k V a b := by
  have horth := gsBasis_mutual_orth F d k (fun j l => V l j) hnorm
  unfold matMul matTranspose gsMatU gsMatD matDiag
  change dotProd F d (gsColVecs F d k V a) (gsColVecs F d k V b) =
    F.mul (sqNorm F d (gsColVecs F d k V a)) (kronDelta F a b)
  by_cases hab : a = b
  · rw [hab, kronDelta_self, F.mul_one]
    rfl
  · rw [kronDelta_ne F a b hab, F.mul_zero]
    exact horth a b hab

/-- Exact Gram Matrix Factorization `V^T V = R^T D R` where `D = diag(||u_j||^2)`. -/
theorem gs_gram_factorization (F : OrderedCharZeroField) (d k : Nat)
    (V : Mat F d k) (hnorm : ∀ j : Fin k, sqNorm F d (gsColVecs F d k V j) ≠ F.zero)
    (a b : Fin k) :
    matMul F k d k (matTranspose F V) V a b =
    matMul F k k k (matMul F k k k (matTranspose F (gsMatR F d k V)) (gsMatD F d k V))
      (gsMatR F d k V) a b := by
  have hqr : ∀ l j, V l j = matMul F d k k (gsMatU F d k V) (gsMatR F d k V) l j :=
    fun l j => (gs_qr_factorization F d k V l j).symm
  have h1 : matMul F k d k (matTranspose F V) V a b =
      matMul F k d k
        (matTranspose F (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)))
        (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)) a b :=
    matMul_congr F k d k _ _ _ _ (fun i j => hqr j i) hqr a b
  rw [h1]
  have h2 :
      matMul F k d k
        (matTranspose F (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)))
        (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)) a b =
      matMul F k d k
        (matMul F k k d (matTranspose F (gsMatR F d k V)) (matTranspose F (gsMatU F d k V)))
        (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)) a b :=
    matMul_congr F k d k _ _ _ _
      (fun i j => matTranspose_mul F d k k (gsMatU F d k V) (gsMatR F d k V) i j)
      (fun _ _ => rfl) a b
  rw [h2, matMul_assoc F k k d k (matTranspose F (gsMatR F d k V))
        (matTranspose F (gsMatU F d k V)) (matMul F d k k (gsMatU F d k V) (gsMatR F d k V)) a b]
  have h3 :
      matMul F k k k (matTranspose F (gsMatR F d k V))
        (matMul F k d k (matTranspose F (gsMatU F d k V))
          (matMul F d k k (gsMatU F d k V) (gsMatR F d k V))) a b =
      matMul F k k k (matTranspose F (gsMatR F d k V))
        (matMul F k k k
          (matMul F k d k (matTranspose F (gsMatU F d k V)) (gsMatU F d k V))
          (gsMatR F d k V)) a b :=
    matMul_congr F k k k _ _ _ _ (fun _ _ => rfl)
      (fun i j => (matMul_assoc F k d k k (matTranspose F (gsMatU F d k V)) (gsMatU F d k V) (gsMatR F d k V) i j).symm) a b
  rw [h3]
  have h4 :
      matMul F k k k (matTranspose F (gsMatR F d k V))
        (matMul F k k k
          (matMul F k d k (matTranspose F (gsMatU F d k V)) (gsMatU F d k V))
          (gsMatR F d k V)) a b =
      matMul F k k k (matTranspose F (gsMatR F d k V))
        (matMul F k k k (gsMatD F d k V) (gsMatR F d k V)) a b :=
    matMul_congr F k k k _ _ _ _ (fun _ _ => rfl)
      (fun i j => matMul_congr F k k k _ _ _ _ (gs_gram_orth_cols F d k V hnorm) (fun _ _ => rfl) i j) a b
  rw [h4, ← matMul_assoc F k k k k (matTranspose F (gsMatR F d k V)) (gsMatD F d k V) (gsMatR F d k V) a b]

-- ==========================================================================
-- Part 5: Concrete 3-Vector QRat Witness
-- ==========================================================================

/-- Concrete 3-vector basis in `QRat^3` with columns `v_0 = (1, 1, 0)`,
    `v_1 = (1, 0, 1)`, `v_2 = (0, 1, 1)`. -/
def gsWitnessMatV : Mat qField 3 3
  | ⟨0, _⟩, ⟨0, _⟩ => qOfInt 1
  | ⟨1, _⟩, ⟨0, _⟩ => qOfInt 1
  | ⟨2, _⟩, ⟨0, _⟩ => qOfInt 0
  | ⟨0, _⟩, ⟨1, _⟩ => qOfInt 1
  | ⟨1, _⟩, ⟨1, _⟩ => qOfInt 0
  | ⟨2, _⟩, ⟨1, _⟩ => qOfInt 1
  | ⟨0, _⟩, ⟨2, _⟩ => qOfInt 0
  | ⟨1, _⟩, ⟨2, _⟩ => qOfInt 1
  | ⟨2, _⟩, ⟨2, _⟩ => qOfInt 1

/-- Exact 3-vector `QRat` witness verifying squared orthogonal norms `(2, 3/2, 4/3)`,
    exact mutual orthogonality, Pythagorean norm conservation on `v_2` (`2 = 2/3 + 4/3`),
    `V = U R`, and `V^T V = R^T D R`. -/
theorem gs_three_vec_witness_q :
    sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩) = qOfInt 2 ∧
    sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩) = qMk 3 2 (by decide) ∧
    sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qMk 4 3 (by decide) ∧
    dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩)
                     (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩) = qZero ∧
    dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩)
                     (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qZero ∧
    dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩)
                     (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qZero ∧
    frobSq qField 3 3
      (matSub qField gsWitnessMatV
        (matMul qField 3 3 3 (gsMatU qField 3 3 gsWitnessMatV) (gsMatR qField 3 3 gsWitnessMatV))) = qZero ∧
    frobSq qField 3 3
      (matSub qField
        (matMul qField 3 3 3 (matTranspose qField gsWitnessMatV) gsWitnessMatV)
        (matMul qField 3 3 3
          (matMul qField 3 3 3 (matTranspose qField (gsMatR qField 3 3 gsWitnessMatV)) (gsMatD qField 3 3 gsWitnessMatV))
          (gsMatR qField 3 3 gsWitnessMatV))) = qZero := by
  have hn0 : sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩) = qOfInt 2 := by
    apply qMk_eq_of_cross; decide
  have hn1 : sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩) = qMk 3 2 (by decide) := by
    apply qMk_eq_of_cross; decide
  have hn2 : sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qMk 4 3 (by decide) := by
    apply qMk_eq_of_cross; decide
  have hnorm_all : ∀ j : Fin 3, sqNorm qField 3 (gsColVecs qField 3 3 gsWitnessMatV j) ≠ qZero := by
    intro j
    cases j with
    | mk v hv =>
      match v, hv with
      | 0, _ => rw [hn0]; exact qMk_ne_of_cross (by decide)
      | 1, _ => rw [hn1]; exact qMk_ne_of_cross (by decide)
      | 2, _ => rw [hn2]; exact qMk_ne_of_cross (by decide)
  have horth := gsBasis_mutual_orth qField 3 3 (fun j l => gsWitnessMatV l j) hnorm_all
  have ho01 : dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩)
      (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩) = qZero :=
    horth ⟨0, by decide⟩ ⟨1, by decide⟩ (fun h => by have hv : 0 = 1 := congrArg Fin.val h; omega)
  have ho02 : dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨0, by decide⟩)
      (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qZero :=
    horth ⟨0, by decide⟩ ⟨2, by decide⟩ (fun h => by have hv : 0 = 2 := congrArg Fin.val h; omega)
  have ho12 : dotProd qField 3 (gsColVecs qField 3 3 gsWitnessMatV ⟨1, by decide⟩)
      (gsColVecs qField 3 3 gsWitnessMatV ⟨2, by decide⟩) = qZero :=
    horth ⟨1, by decide⟩ ⟨2, by decide⟩ (fun h => by have hv : 1 = 2 := congrArg Fin.val h; omega)
  have h_frob_qr : frobSq qField 3 3
      (matSub qField gsWitnessMatV
        (matMul qField 3 3 3 (gsMatU qField 3 3 gsWitnessMatV) (gsMatR qField 3 3 gsWitnessMatV))) = qZero :=
    (frobSq_congr qField 3 3
      (matSub qField gsWitnessMatV
        (matMul qField 3 3 3 (gsMatU qField 3 3 gsWitnessMatV) (gsMatR qField 3 3 gsWitnessMatV)))
      (fun _ _ => qField.zero)
      (fun l j => qField.sub_eq_zero_of_eq _ _ (gs_qr_factorization qField 3 3 gsWitnessMatV l j).symm)).trans
      (frobSq_zero qField 3 3)
  have h_frob_gram : frobSq qField 3 3
      (matSub qField
        (matMul qField 3 3 3 (matTranspose qField gsWitnessMatV) gsWitnessMatV)
        (matMul qField 3 3 3
          (matMul qField 3 3 3 (matTranspose qField (gsMatR qField 3 3 gsWitnessMatV)) (gsMatD qField 3 3 gsWitnessMatV))
          (gsMatR qField 3 3 gsWitnessMatV))) = qZero :=
    (frobSq_congr qField 3 3
      (matSub qField
        (matMul qField 3 3 3 (matTranspose qField gsWitnessMatV) gsWitnessMatV)
        (matMul qField 3 3 3
          (matMul qField 3 3 3 (matTranspose qField (gsMatR qField 3 3 gsWitnessMatV)) (gsMatD qField 3 3 gsWitnessMatV))
          (gsMatR qField 3 3 gsWitnessMatV)))
      (fun _ _ => qField.zero)
      (fun a b => qField.sub_eq_zero_of_eq _ _ (gs_gram_factorization qField 3 3 gsWitnessMatV hnorm_all a b))).trans
      (frobSq_zero qField 3 3)
  exact ⟨hn0, hn1, hn2, ho01, ho02, ho12, h_frob_qr, h_frob_gram⟩

end WhiteningHadamard
