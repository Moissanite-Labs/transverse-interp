-- SPDX-License-Identifier: Apache-2.0
-- Exact Vandermonde / Exponential-Mode & Periodic-Character Hankel Rank Lower-Bound Core,
-- Constructive Pure-Init Linear-Independence / Factor-Dimension Obstruction, and
-- Nonergodic Block-Diagonal Direct-Sum Rank Additivity (Michaud et al., 2026; Ray et al., 2026).
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import GLGaugeTheory.FieldQ

namespace GLGaugeTheory

-- ==========================================================================
-- Part 1: Constructive Pure-Init Rank-Nullity & Factor-Dimension Lower Bound
-- ==========================================================================

/-- A matrix `H : Mat F m n` has linearly independent rows if only the zero row-combination
    annihilates all columns. -/
def RowsLinearlyIndependent (F : OrderedCharZeroField) (m n : Nat) (H : Mat F m n) : Prop :=
  ∀ c : Fin m → F.R,
    (∀ j : Fin n, finSum F m (fun i => F.mul (c i) (H i j)) = F.zero) →
    ∀ i : Fin m, c i = F.zero

/-- `H : Mat F m n` admits a rank-`d` Krylov / GHMM bilinear factorization `H = L R^T`. -/
def HasFactorizationOfDim (F : OrderedCharZeroField) (m n d : Nat) (H : Mat F m n) : Prop :=
  ∃ (L : Mat F m d) (R : Mat F n d),
    ∀ (i : Fin m) (j : Fin n), H i j = matMul F m d n L (matTranspose F R) i j

/-- Constructive finite dichotomy in `Prop` (0 `Classical.choice`):
    either some coordinate of `v : Fin m → F.R` is nonzero, or all are zero. -/
theorem fin_exists_or_forall_zero (F : OrderedCharZeroField) :
    (m : Nat) → (v : Fin m → F.R) →
    (∃ i : Fin m, v i ≠ F.zero) ∨ (∀ i : Fin m, v i = F.zero)
  | 0, _ => Or.inr (fun i => Fin.elim0 i)
  | m + 1, v => by
    rcases F.eq_or_ne_zero (v ⟨m, Nat.lt_succ_self m⟩) with hlast | hne
    · rcases fin_exists_or_forall_zero F m (fun i => v i.castSucc) with ⟨i, hi⟩ | hall
      · exact Or.inl ⟨i.castSucc, hi⟩
      · right
        intro j
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ j.isLt) with hlt | heq
        · have hj : j = (⟨j.val, hlt⟩ : Fin m).castSucc := Fin.ext rfl
          rw [hj]
          exact hall ⟨j.val, hlt⟩
        · have hj : j = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext heq
          rw [hj]
          exact hlast
    · exact Or.inl ⟨⟨m, Nat.lt_succ_self m⟩, hne⟩

/-- Order-preserving embedding `Fin m → Fin (m + 1)` skipping index `p`. -/
def skipIdx {m : Nat} (p : Fin (m + 1)) (i : Fin m) : Fin (m + 1) :=
  match Nat.decLt i.val p.val with
  | isTrue _ => ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self m)⟩
  | isFalse _ => ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩

theorem skipIdx_ne (m : Nat) (p : Fin (m + 1)) (i : Fin m) :
    skipIdx p i ≠ p := by
  unfold skipIdx
  cases h : Nat.decLt i.val p.val with
  | isTrue hlt =>
    intro heq
    have hv : i.val = p.val := congrArg Fin.val heq
    omega
  | isFalse hge =>
    intro heq
    have hv : i.val + 1 = p.val := congrArg Fin.val heq
    omega

theorem skipIdx_last_eq (m : Nat) (p : Fin (m + 2)) (hp : p.val < m + 1) :
    skipIdx p ⟨m, Nat.lt_succ_self m⟩ = ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ := by
  unfold skipIdx
  cases h : Nat.decLt m p.val with
  | isTrue hlt => omega
  | isFalse _ => exact Fin.ext rfl

theorem skipIdx_castSucc_eq (m : Nat) (p : Fin (m + 2)) (hp : p.val < m + 1) (i : Fin m) :
    skipIdx p i.castSucc = (skipIdx (⟨p.val, hp⟩ : Fin (m + 1)) i).castSucc := by
  unfold skipIdx
  cases h1 : Nat.decLt i.castSucc.val p.val with
  | isTrue hlt1 =>
    cases h2 : Nat.decLt i.val (⟨p.val, hp⟩ : Fin (m + 1)).val with
    | isTrue _ => exact Fin.ext rfl
    | isFalse hge2 =>
      change i.val < p.val at hlt1
      change ¬ (i.val < p.val) at hge2
      exact False.elim (hge2 hlt1)
  | isFalse hge1 =>
    cases h2 : Nat.decLt i.val (⟨p.val, hp⟩ : Fin (m + 1)).val with
    | isTrue hlt2 =>
      change ¬ (i.val < p.val) at hge1
      change i.val < p.val at hlt2
      exact False.elim (hge1 hlt2)
    | isFalse _ => exact Fin.ext rfl

theorem skipIdx_eq_castSucc_of_last (m : Nat) (p : Fin (m + 1)) (hp : p.val = m) (i : Fin m) :
    skipIdx p i = i.castSucc := by
  unfold skipIdx
  cases h : Nat.decLt i.val p.val with
  | isTrue _ => exact Fin.ext rfl
  | isFalse hge =>
    have hi := i.isLt
    omega

/-- Splitting a `Fin (m + 1)` sum into the chosen pivot index `p` plus the `m` remaining indices. -/
theorem finSum_split_at (F : OrderedCharZeroField) :
    (m : Nat) → (p : Fin (m + 1)) → (f : Fin (m + 1) → F.R) →
    finSum F (m + 1) f = F.add (f p) (finSum F m (fun i => f (skipIdx p i)))
  | 0, p, f => by
    have hp : p = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (by omega)
    change F.add F.zero (f ⟨0, Nat.lt_succ_self 0⟩) = F.add (f p) F.zero
    rw [hp, F.zero_add, F.add_zero]
  | m + 1, p, f => by
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ p.isLt) with hlt | heq
    · let p' : Fin (m + 1) := ⟨p.val, hlt⟩
      have hp_eq : p = p'.castSucc := Fin.ext rfl
      have ih := finSum_split_at F m p' (fun i => f i.castSucc)
      change F.add (finSum F (m + 1) (fun i => f i.castSucc)) (f ⟨m + 1, Nat.lt_succ_self (m + 1)⟩) =
        F.add (f p) (F.add (finSum F m (fun i => f (skipIdx p i.castSucc)))
                           (f (skipIdx p ⟨m, Nat.lt_succ_self m⟩)))
      rw [ih, F.add_assoc, skipIdx_last_eq m p hlt, hp_eq]
      apply congrArg (fun u => F.add (f p'.castSucc) (F.add u (f ⟨m + 1, Nat.lt_succ_self (m + 1)⟩)))
      apply finSum_congr
      intro i
      rw [← hp_eq, skipIdx_castSucc_eq m p hlt i]
    · have hp_eq : p = ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ := Fin.ext heq
      change F.add (finSum F (m + 1) (fun i => f i.castSucc)) (f ⟨m + 1, Nat.lt_succ_self (m + 1)⟩) =
        F.add (f p) (finSum F (m + 1) (fun i => f (skipIdx p i)))
      rw [F.add_comm, hp_eq]
      apply congrArg (fun u => F.add (f ⟨m + 1, Nat.lt_succ_self (m + 1)⟩) u)
      apply finSum_congr
      intro i
      rw [skipIdx_eq_castSucc_of_last (m + 1) ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ rfl i]

/-- Lift a vector `c' : Fin m → F.R` and a pivot weight `cp : F.R` to `Fin (m + 1) → F.R`. -/
def liftPivotVec (F : OrderedCharZeroField) {m : Nat} (p : Fin (m + 1))
    (cp : F.R) (c' : Fin m → F.R) (j : Fin (m + 1)) : F.R :=
  match Nat.decLt j.val p.val with
  | isTrue h => c' ⟨j.val, Nat.lt_of_lt_of_le h (Nat.le_of_lt_succ p.isLt)⟩
  | isFalse hge =>
    match Nat.decEq j.val p.val with
    | isTrue _ => cp
    | isFalse hne => c' ⟨j.val - 1, by omega⟩

theorem liftPivotVec_at_pivot (F : OrderedCharZeroField) {m : Nat} (p : Fin (m + 1))
    (cp : F.R) (c' : Fin m → F.R) :
    liftPivotVec F p cp c' p = cp := by
  unfold liftPivotVec
  cases h1 : Nat.decLt p.val p.val with
  | isTrue hlt => exact False.elim (Nat.lt_irrefl p.val hlt)
  | isFalse _ =>
    cases h2 : Nat.decEq p.val p.val with
    | isTrue _ => rfl
    | isFalse hne => exact False.elim (hne rfl)

theorem liftPivotVec_at_skip (F : OrderedCharZeroField) {m : Nat} (p : Fin (m + 1))
    (cp : F.R) (c' : Fin m → F.R) (i : Fin m) :
    liftPivotVec F p cp c' (skipIdx p i) = c' i := by
  cases h1 : Nat.decLt i.val p.val with
  | isTrue hlt =>
    have hs : skipIdx p i = ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self m)⟩ := by
      unfold skipIdx
      rw [h1]
    rw [hs]
    unfold liftPivotVec
    cases h2 : Nat.decLt i.val p.val with
    | isTrue _ =>
      change c' ⟨i.val, _⟩ = c' i
      apply congrArg c'
      exact Fin.ext rfl
    | isFalse hge => exact False.elim (hge hlt)
  | isFalse hge =>
    have hs : skipIdx p i = ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ := by
      unfold skipIdx
      rw [h1]
    rw [hs]
    unfold liftPivotVec
    cases h2 : Nat.decLt (i.val + 1) p.val with
    | isTrue hlt2 => exact False.elim (hge (Nat.lt_trans (Nat.lt_succ_self i.val) hlt2))
    | isFalse _ =>
      cases h3 : Nat.decEq (i.val + 1) p.val with
      | isTrue heq => exact False.elim (hge (heq ▸ Nat.lt_succ_self i.val))
      | isFalse _ =>
        change c' ⟨i.val + 1 - 1, _⟩ = c' i
        apply congrArg c'
        exact Fin.ext (Nat.add_sub_cancel i.val 1)

/-- Constructive Pure-`Init` Pigeonhole / Rank-Nullity Lemma (0 `Classical.choice`):
    Any matrix `L : Mat F m d` with strictly more rows than columns (`d < m`) has a
    nonzero left kernel vector `c : Fin m → F.R`. -/
theorem exists_nontrivial_left_kernel_of_gt (F : OrderedCharZeroField) :
    (d : Nat) → (m : Nat) → d < m → (L : Mat F m d) →
    ∃ c : Fin m → F.R,
      (∃ i : Fin m, c i ≠ F.zero) ∧
      (∀ k : Fin d, finSum F m (fun i => F.mul (c i) (L i k)) = F.zero)
  | 0, m, hm, _ => by
    refine ⟨fun _ => F.one, ⟨⟨0, hm⟩, F.ne_zero_of_pos F.one F.zero_lt_one⟩, fun k => Fin.elim0 k⟩
  | d + 1, m, hdm, L => by
    cases m with
    | zero => exact False.elim (Nat.not_lt_zero _ hdm)
    | succ m' =>
      have hd_lt_m' : d < m' := Nat.lt_of_succ_lt_succ hdm
      let lastCol : Fin (d + 1) := ⟨d, Nat.lt_succ_self d⟩
      rcases fin_exists_or_forall_zero F (m' + 1) (fun i => L i lastCol) with ⟨p, hp⟩ | hall0
      · -- Pivot row `p` has `piv = L p lastCol ≠ 0`; eliminate `lastCol` from remaining `m'` rows
        let piv : F.R := L p lastCol
        let B : Mat F m' d := fun i k =>
          F.sub (L (skipIdx p i) k.castSucc)
                (F.mul (F.mul (L (skipIdx p i) lastCol) (F.inv piv)) (L p k.castSucc))
        rcases exists_nontrivial_left_kernel_of_gt F d m' hd_lt_m' B with ⟨c', ⟨i0, hi0⟩, hB⟩
        let cp : F.R := F.neg (F.mul (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) lastCol))) (F.inv piv))
        let c : Fin (m' + 1) → F.R := liftPivotVec F p cp c'
        refine ⟨c, ⟨skipIdx p i0, ?_⟩, ?_⟩
        · have hc : c (skipIdx p i0) = c' i0 := liftPivotVec_at_skip F p cp c' i0
          rw [hc]
          exact hi0
        · intro k
          rw [finSum_split_at F m' p (fun j => F.mul (c j) (L j k))]
          have hcp : c p = cp := liftPivotVec_at_pivot F p cp c'
          have hrest :
              finSum F m' (fun i => F.mul (c (skipIdx p i)) (L (skipIdx p i) k)) =
              finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) k)) :=
            finSum_congr F m' _ _ (fun i => by
              have hci : c (skipIdx p i) = c' i := liftPivotVec_at_skip F p cp c' i
              rw [hci])
          rw [hcp, hrest]
          rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ k.isLt) with hlt | heq
          · have hk : k = (⟨k.val, hlt⟩ : Fin d).castSucc := Fin.ext rfl
            rw [hk]
            have hcol := hB ⟨k.val, hlt⟩
            have hexp :
                finSum F m' (fun i => F.mul (c' i) (B i ⟨k.val, hlt⟩)) =
                F.add (F.mul cp (L p (⟨k.val, hlt⟩ : Fin d).castSucc))
                      (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) (⟨k.val, hlt⟩ : Fin d).castSucc))) := by
              have h1 :
                  finSum F m' (fun i => F.mul (c' i) (B i ⟨k.val, hlt⟩)) =
                  F.sub
                    (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) (⟨k.val, hlt⟩ : Fin d).castSucc)))
                    (finSum F m' (fun i =>
                      F.mul (c' i) (F.mul (F.mul (L (skipIdx p i) lastCol) (F.inv piv))
                                          (L p (⟨k.val, hlt⟩ : Fin d).castSucc)))) := by
                rw [← finSum_sub]
                apply finSum_congr
                intro i
                exact F.mul_sub (c' i) _ _
              have h2 :
                  finSum F m' (fun i =>
                    F.mul (c' i) (F.mul (F.mul (L (skipIdx p i) lastCol) (F.inv piv))
                                        (L p (⟨k.val, hlt⟩ : Fin d).castSucc))) =
                  F.mul (F.mul (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) lastCol))) (F.inv piv))
                        (L p (⟨k.val, hlt⟩ : Fin d).castSucc) := by
                have hstep :
                    finSum F m' (fun i =>
                      F.mul (c' i) (F.mul (F.mul (L (skipIdx p i) lastCol) (F.inv piv))
                                          (L p (⟨k.val, hlt⟩ : Fin d).castSucc))) =
                    finSum F m' (fun i =>
                      F.mul (F.mul (c' i) (L (skipIdx p i) lastCol))
                            (F.mul (F.inv piv) (L p (⟨k.val, hlt⟩ : Fin d).castSucc))) := by
                  apply finSum_congr
                  intro i
                  rw [F.mul_assoc (L (skipIdx p i) lastCol) (F.inv piv), ← F.mul_assoc]
                rw [hstep, finSum_smul_right, F.mul_assoc]
              rw [h1, h2]
              unfold OrderedCharZeroField.sub
              rw [F.add_comm]
              apply congrArg (fun u => F.add u _)
              exact (F.neg_mul _ _).symm
            rw [← hexp, hcol]
          · have hk : k = lastCol := Fin.ext heq
            rw [hk]
            change F.add (F.mul (F.neg (F.mul (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) lastCol))) (F.inv piv))) piv)
                         (finSum F m' (fun i => F.mul (c' i) (L (skipIdx p i) lastCol))) = F.zero
            rw [F.neg_mul, F.mul_assoc, F.inv_mul_cancel piv hp, F.mul_one, F.neg_add]
      · -- Entire last column is zero; drop last column and apply IH on `d < m' + 1`
        have hd_lt_m : d < m' + 1 := by omega
        rcases exists_nontrivial_left_kernel_of_gt F d (m' + 1) hd_lt_m (fun i k => L i k.castSucc) with
          ⟨c, hcne, hck⟩
        refine ⟨c, hcne, ?_⟩
        intro k
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ k.isLt) with hlt | heq
        · have hk : k = (⟨k.val, hlt⟩ : Fin d).castSucc := Fin.ext rfl
          rw [hk]
          exact hck ⟨k.val, hlt⟩
        · have hk : k = lastCol := Fin.ext heq
          rw [hk]
          have hz : finSum F (m' + 1) (fun i => F.mul (c i) (L i lastCol)) =
              finSum F (m' + 1) (fun _ => F.zero) :=
            finSum_congr F (m' + 1) _ _ (fun i => by rw [hall0 i, F.mul_zero])
          rw [hz, finSum_zero]

/-- Core Hankel Factorization Rank Lower-Bound Theorem:
    If `H : Mat F m n` has `m` linearly independent rows, then ANY bilinear / Krylov / GHMM
    factorization `H = L R^T` of inner dimension `d` MUST satisfy `m ≤ d`. -/
theorem hankel_factor_rank_lower_bound (F : OrderedCharZeroField) (m n d : Nat)
    (H : Mat F m n) (hind : RowsLinearlyIndependent F m n H)
    (hfac : HasFactorizationOfDim F m n d H) :
    m ≤ d := by
  cases Nat.decLe m d with
  | isTrue hle => exact hle
  | isFalse hnotle =>
    have hgt : d < m := by omega
    rcases hfac with ⟨L, R, hLR⟩
    rcases exists_nontrivial_left_kernel_of_gt F d m hgt L with ⟨c, ⟨i0, hi0⟩, hker⟩
    have hH0 : ∀ j : Fin n, finSum F m (fun i => F.mul (c i) (H i j)) = F.zero := by
      intro j
      have h1 :
          finSum F m (fun i => F.mul (c i) (H i j)) =
          finSum F m (fun i => finSum F d (fun k => F.mul (F.mul (c i) (L i k)) (R j k))) := by
        apply finSum_congr
        intro i
        rw [hLR i j]
        unfold matMul matTranspose
        rw [← finSum_smul]
        exact finSum_congr F d _ _ (fun k => (F.mul_assoc (c i) (L i k) (R j k)).symm)
      rw [h1, finSum_swap F m d]
      have h2 :
          finSum F d (fun k => finSum F m (fun i => F.mul (F.mul (c i) (L i k)) (R j k))) =
          finSum F d (fun _ => F.zero) := by
        apply finSum_congr
        intro k
        rw [finSum_smul_right, hker k, F.zero_mul]
      rw [h2, finSum_zero]
    exact False.elim (hi0 (hind c hH0 i0))

-- ==========================================================================
-- Part 2: Arbitrary-Degree Vandermonde & Exponential-Mode Hankel Rank Core
-- ==========================================================================

def PairwiseDistinct (F : OrderedCharZeroField) (m : Nat) (nodes : Fin m → F.R) : Prop :=
  ∀ i j : Fin m, i ≠ j → nodes i ≠ nodes j

/-- `m × m` Vandermonde matrix `V_{i,j} = nodes_i ^ j`. -/
def vandermondeMat (F : OrderedCharZeroField) (m : Nat) (nodes : Fin m → F.R) : Mat F m m :=
  fun i j => F.pow (nodes i) j.val

/-- Exact Vandermonde Row Linear Independence for arbitrary `m : Nat`
    (proved constructively by shift-elimination without determinants or Mathlib). -/
theorem vandermonde_rows_linearly_independent (F : OrderedCharZeroField) :
    (m : Nat) → (nodes : Fin m → F.R) → PairwiseDistinct F m nodes →
    RowsLinearlyIndependent F m m (vandermondeMat F m nodes)
  | 0, _, _, _, _, i => Fin.elim0 i
  | m + 1, nodes, hdist, c, hzero, i => by
    let lastIdx : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let xm : F.R := nodes lastIdx
    let c' : Fin m → F.R := fun r => F.mul (c r.castSucc) (F.sub (nodes r.castSucc) xm)
    have hdist' : PairwiseDistinct F m (fun r => nodes r.castSucc) := by
      intro a b hab
      apply hdist a.castSucc b.castSucc
      intro heq
      have hv : a.val = b.val := congrArg (@Fin.val (m + 1)) heq
      exact hab (Fin.ext hv)
    have hzero' : ∀ j : Fin m,
        finSum F m (fun r => F.mul (c' r) (vandermondeMat F m (fun r => nodes r.castSucc) r j)) = F.zero := by
      intro j
      have hsucc := hzero ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
      have hcur := hzero j.castSucc
      have hdiff :
          F.sub (finSum F (m + 1) (fun r => F.mul (c r) (vandermondeMat F (m + 1) nodes r ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)))
                (F.mul xm (finSum F (m + 1) (fun r => F.mul (c r) (vandermondeMat F (m + 1) nodes r j.castSucc)))) =
          F.zero := by
        rw [hsucc, hcur, F.mul_zero, F.sub_self]
      rw [← finSum_smul, ← finSum_sub] at hdiff
      change F.add
        (finSum F m (fun r =>
          F.sub (F.mul (c r.castSucc) (F.mul (F.pow (nodes r.castSucc) j.val) (nodes r.castSucc)))
                (F.mul xm (F.mul (c r.castSucc) (F.pow (nodes r.castSucc) j.val)))))
        (F.sub (F.mul (c lastIdx) (F.mul (F.pow xm j.val) xm))
               (F.mul xm (F.mul (c lastIdx) (F.pow xm j.val)))) = F.zero at hdiff
      have hlast0 :
          F.sub (F.mul (c lastIdx) (F.mul (F.pow xm j.val) xm))
                (F.mul xm (F.mul (c lastIdx) (F.pow xm j.val))) = F.zero := by
        rw [F.mul_comm (F.pow xm j.val) xm, ← F.mul_assoc (c lastIdx) xm (F.pow xm j.val),
            F.mul_comm (c lastIdx) xm, F.mul_assoc xm (c lastIdx) (F.pow xm j.val), F.sub_self]
      rw [hlast0, F.add_zero] at hdiff
      have hEq :
          finSum F m (fun r => F.mul (c' r) (vandermondeMat F m (fun r => nodes r.castSucc) r j)) =
          finSum F m (fun r =>
            F.sub (F.mul (c r.castSucc) (F.mul (F.pow (nodes r.castSucc) j.val) (nodes r.castSucc)))
                  (F.mul xm (F.mul (c r.castSucc) (F.pow (nodes r.castSucc) j.val)))) := by
        apply finSum_congr
        intro r
        change F.mul (F.mul (c r.castSucc) (F.sub (nodes r.castSucc) xm)) (F.pow (nodes r.castSucc) j.val) = _
        rw [F.mul_sub, F.sub_mul, F.mul_assoc (c r.castSucc) (nodes r.castSucc) (F.pow (nodes r.castSucc) j.val),
            F.mul_comm (nodes r.castSucc) (F.pow (nodes r.castSucc) j.val),
            F.mul_assoc (c r.castSucc) xm (F.pow (nodes r.castSucc) j.val),
            ← F.mul_assoc (c r.castSucc) xm, F.mul_comm (c r.castSucc) xm, F.mul_assoc xm (c r.castSucc)]
      rw [hEq, hdiff]
    have hpre : ∀ r : Fin m, c r.castSucc = F.zero := by
      intro r
      have hcr := vandermonde_rows_linearly_independent F m (fun r => nodes r.castSucc) hdist' c' hzero' r
      have hne_idx : r.castSucc ≠ lastIdx := by
        intro heq
        have hv : r.val = m := congrArg Fin.val heq
        omega
      have hsub_ne : F.sub (nodes r.castSucc) xm ≠ F.zero :=
        F.sub_ne_zero_of_ne (nodes r.castSucc) xm (hdist r.castSucc lastIdx hne_idx)
      exact F.eq_zero_of_mul_eq_zero_right (c r.castSucc) (F.sub (nodes r.castSucc) xm) hsub_ne hcr
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ i.isLt) with hlt | heq
    · have hi : i = (⟨i.val, hlt⟩ : Fin m).castSucc := Fin.ext rfl
      rw [hi]
      exact hpre ⟨i.val, hlt⟩
    · have hi : i = lastIdx := Fin.ext heq
      rw [hi]
      have hz0 := hzero ⟨0, Nat.zero_lt_succ m⟩
      change F.add (finSum F m (fun r => F.mul (c r.castSucc) F.one))
                   (F.mul (c lastIdx) F.one) = F.zero at hz0
      have hsum0 : finSum F m (fun r => F.mul (c r.castSucc) F.one) = F.zero := by
        have hz : finSum F m (fun r => F.mul (c r.castSucc) F.one) = finSum F m (fun _ => F.zero) :=
          finSum_congr F m _ _ (fun r => by rw [hpre r, F.zero_mul])
        rw [hz, finSum_zero]
      rw [hsum0, F.zero_add, F.mul_one] at hz0
      exact hz0

/-- Horner polynomial evaluation `sum_{i=0}^{m-1} c_i x^i`. -/
def polyEval (F : OrderedCharZeroField) : (m : Nat) → (Fin m → F.R) → F.R → F.R
  | 0, _, _ => F.zero
  | m + 1, c, x => F.add (c ⟨0, Nat.zero_lt_succ m⟩) (F.mul x (polyEval F m (fun i => c i.succ) x))

theorem polyEval_eq_finSum (F : OrderedCharZeroField) :
    (m : Nat) → (c : Fin m → F.R) → (x : F.R) →
    polyEval F m c x = finSum F m (fun i => F.mul (c i) (F.pow x i.val))
  | 0, _, _ => rfl
  | m + 1, c, x => by
    have hsplit := finSum_split_at F m ⟨0, Nat.zero_lt_succ m⟩ (fun i => F.mul (c i) (F.pow x i.val))
    have hskip : ∀ i : Fin m, skipIdx (⟨0, Nat.zero_lt_succ m⟩ : Fin (m + 1)) i = i.succ := by
      intro i
      unfold skipIdx
      cases h : Nat.decLt i.val 0 with
      | isTrue hlt => omega
      | isFalse _ => exact Fin.ext rfl
    rw [hsplit]
    unfold polyEval
    rw [polyEval_eq_finSum F m (fun i => c i.succ) x]
    have h0 : F.mul (c ⟨0, Nat.zero_lt_succ m⟩) (F.pow x 0) = c ⟨0, Nat.zero_lt_succ m⟩ := F.mul_one _
    rw [h0, ← finSum_smul]
    apply congrArg (fun u => F.add (c ⟨0, Nat.zero_lt_succ m⟩) u)
    apply finSum_congr
    intro i
    rw [hskip i]
    change F.mul x (F.mul (c i.succ) (F.pow x i.val)) = F.mul (c i.succ) (F.mul (F.pow x i.val) x)
    rw [F.mul_comm (F.pow x i.val) x, ← F.mul_assoc (c i.succ) x (F.pow x i.val),
        F.mul_comm (c i.succ) x, F.mul_assoc]

/-- Exact algebraic synthetic-division quotient `(P(x) - P(r)) / (x - r)`. -/
def polyDeflate (F : OrderedCharZeroField) :
    (m : Nat) → (Fin (m + 1) → F.R) → F.R → (Fin m → F.R)
  | 0, _, _ => fun i => Fin.elim0 i
  | m + 1, c, r =>
    fun i =>
      match i with
      | ⟨0, _⟩ => polyEval F (m + 1) (fun j => c j.succ) r
      | ⟨k + 1, hk⟩ => polyDeflate F m (fun j => c j.succ) r ⟨k, Nat.lt_of_succ_lt_succ hk⟩

theorem polyDeflate_spec (F : OrderedCharZeroField) :
    (m : Nat) → (c : Fin (m + 1) → F.R) → (x r : F.R) →
    F.sub (polyEval F (m + 1) c x) (polyEval F (m + 1) c r) =
    F.mul (F.sub x r) (polyEval F m (polyDeflate F m c r) x)
  | 0, c, x, r => by
    change F.sub (F.add (c ⟨0, Nat.zero_lt_succ 0⟩) (F.mul x F.zero))
                 (F.add (c ⟨0, Nat.zero_lt_succ 0⟩) (F.mul r F.zero)) =
           F.mul (F.sub x r) F.zero
    rw [F.mul_zero, F.mul_zero, F.add_zero, F.sub_self, F.mul_zero]
  | m + 1, c, x, r => by
    let cTail : Fin (m + 1) → F.R := fun j => c j.succ
    have ih := polyDeflate_spec F m cTail x r
    have hL :
        F.sub (polyEval F (m + 2) c x) (polyEval F (m + 2) c r) =
        F.sub (F.mul x (polyEval F (m + 1) cTail x)) (F.mul r (polyEval F (m + 1) cTail r)) := by
      change F.sub (F.add (c ⟨0, Nat.zero_lt_succ (m + 1)⟩) (F.mul x (polyEval F (m + 1) cTail x)))
                   (F.add (c ⟨0, Nat.zero_lt_succ (m + 1)⟩) (F.mul r (polyEval F (m + 1) cTail r))) =
             F.sub (F.mul x (polyEval F (m + 1) cTail x)) (F.mul r (polyEval F (m + 1) cTail r))
      unfold OrderedCharZeroField.sub
      rw [F.neg_add_distrib, F.add_assoc (c ⟨0, Nat.zero_lt_succ (m + 1)⟩),
          F.add_comm (F.mul x (polyEval F (m + 1) cTail x)),
          ← F.add_assoc (c ⟨0, Nat.zero_lt_succ (m + 1)⟩),
          ← F.add_assoc (c ⟨0, Nat.zero_lt_succ (m + 1)⟩) (F.neg (c ⟨0, Nat.zero_lt_succ (m + 1)⟩)),
          F.add_neg, F.zero_add, F.add_comm]
    have hR :
        polyEval F (m + 1) (polyDeflate F (m + 1) c r) x =
        F.add (polyEval F (m + 1) cTail r) (F.mul x (polyEval F m (polyDeflate F m cTail r) x)) :=
      rfl
    rw [hL, hR, F.left_distrib, ← F.mul_assoc (F.sub x r) x, F.mul_comm (F.sub x r) x,
        F.mul_assoc x (F.sub x r), ← ih, F.sub_mul, F.mul_sub]
    unfold OrderedCharZeroField.sub
    rw [F.add_comm (F.add (F.mul x (polyEval F (m + 1) cTail r)) (F.neg (F.mul r (polyEval F (m + 1) cTail r)))),
        F.add_assoc (F.mul x (polyEval F (m + 1) cTail x)),
        ← F.add_assoc (F.neg (F.mul x (polyEval F (m + 1) cTail r))) (F.mul x (polyEval F (m + 1) cTail r)),
        F.neg_add, F.zero_add]

theorem polyDeflate_zero_imp (F : OrderedCharZeroField) :
    (m : Nat) → (c : Fin (m + 1) → F.R) → (r : F.R) →
    (∀ i : Fin m, polyDeflate F m c r i = F.zero) →
    polyEval F (m + 1) c r = F.zero →
    ∀ i : Fin (m + 1), c i = F.zero
  | 0, c, r, _, hroot, i => by
    have hi : i = ⟨0, Nat.zero_lt_succ 0⟩ := Fin.ext (by omega)
    rw [hi]
    change F.add (c ⟨0, Nat.zero_lt_succ 0⟩) (F.mul r F.zero) = F.zero at hroot
    rw [F.mul_zero, F.add_zero] at hroot
    exact hroot
  | m + 1, c, r, hdef, hroot, i => by
    have htail_root : polyEval F (m + 1) (fun j => c j.succ) r = F.zero :=
      hdef ⟨0, Nat.zero_lt_succ m⟩
    have htail_def : ∀ j : Fin m, polyDeflate F m (fun k => c k.succ) r j = F.zero :=
      fun j => hdef j.succ
    have htail0 : ∀ j : Fin (m + 1), c j.succ = F.zero :=
      polyDeflate_zero_imp F m (fun k => c k.succ) r htail_def htail_root
    cases hi : i.val with
    | zero =>
      have hi0 : i = ⟨0, Nat.zero_lt_succ (m + 1)⟩ := Fin.ext hi
      rw [hi0]
      change F.add (c ⟨0, Nat.zero_lt_succ (m + 1)⟩) (F.mul r (polyEval F (m + 1) (fun j => c j.succ) r)) = F.zero at hroot
      rw [htail_root, F.mul_zero, F.add_zero] at hroot
      exact hroot
    | succ k =>
      have hklt : k < m + 1 := by omega
      have his : i = (⟨k, hklt⟩ : Fin (m + 1)).succ := Fin.ext hi
      rw [his]
      exact htail0 ⟨k, hklt⟩

/-- Polynomial Root Bound (Vandermonde Column Linear Independence):
    Any degree `< m` polynomial vanishing at `m` distinct nodes has all coefficients zero. -/
theorem poly_zero_of_distinct_roots (F : OrderedCharZeroField) :
    (m : Nat) → (nodes : Fin m → F.R) → PairwiseDistinct F m nodes →
    (c : Fin m → F.R) → (∀ r : Fin m, polyEval F m c (nodes r) = F.zero) →
    ∀ i : Fin m, c i = F.zero
  | 0, _, _, _, _, i => Fin.elim0 i
  | m + 1, nodes, hdist, c, hroots, i => by
    let lastIdx : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let r0 : F.R := nodes lastIdx
    have hroot0 : polyEval F (m + 1) c r0 = F.zero := hroots lastIdx
    have hdist' : PairwiseDistinct F m (fun j => nodes j.castSucc) := by
      intro a b hab
      apply hdist a.castSucc b.castSucc
      intro heq
      have hv : a.val = b.val := congrArg (@Fin.val (m + 1)) heq
      exact hab (Fin.ext hv)
    have hq_roots : ∀ j : Fin m, polyEval F m (polyDeflate F m c r0) (nodes j.castSucc) = F.zero := by
      intro j
      have hspec := polyDeflate_spec F m c (nodes j.castSucc) r0
      rw [hroots j.castSucc, hroot0, F.sub_self] at hspec
      have hne_idx : j.castSucc ≠ lastIdx := by
        intro heq
        have hv : j.val = m := congrArg Fin.val heq
        omega
      have hsub_ne : F.sub (nodes j.castSucc) r0 ≠ F.zero :=
        F.sub_ne_zero_of_ne (nodes j.castSucc) r0 (hdist j.castSucc lastIdx hne_idx)
      exact F.eq_zero_of_mul_eq_zero_left _ _ hsub_ne hspec.symm
    have hq0 : ∀ j : Fin m, polyDeflate F m c r0 j = F.zero :=
      poly_zero_of_distinct_roots F m (fun j => nodes j.castSucc) hdist' (polyDeflate F m c r0) hq_roots
    exact polyDeflate_zero_imp F m c r0 hq0 hroot0 i

/-- Exact `m`-mode exponential Hankel matrix `H_{i,j} = sum_r w_r * nodes_r^(i + j)`. -/
def expHankelMat (F : OrderedCharZeroField) (m : Nat)
    (weights nodes : Fin m → F.R) : Mat F m m :=
  fun i j => finSum F m (fun r => F.mul (weights r) (F.pow (nodes r) (i.val + j.val)))

/-- Exact Exponential-Mode Hankel Linear Independence:
    Distinct eigenvalues `nodes` and nonzero mode weights `weights` force full row rank `m`. -/
theorem expHankel_rows_linearly_independent (F : OrderedCharZeroField) (m : Nat)
    (weights nodes : Fin m → F.R) (hdist : PairwiseDistinct F m nodes)
    (hw : ∀ r : Fin m, weights r ≠ F.zero) :
    RowsLinearlyIndependent F m m (expHankelMat F m weights nodes) := by
  intro c hzero
  have hcol : ∀ j : Fin m,
      finSum F m (fun r =>
        F.mul (F.mul (weights r) (finSum F m (fun i => F.mul (c i) (F.pow (nodes r) i.val))))
              (vandermondeMat F m nodes r j)) = F.zero := by
    intro j
    have h1 := hzero j
    unfold expHankelMat at h1
    have hre :
        finSum F m (fun i => F.mul (c i) (finSum F m (fun r => F.mul (weights r) (F.pow (nodes r) (i.val + j.val))))) =
        finSum F m (fun r =>
          F.mul (F.mul (weights r) (finSum F m (fun i => F.mul (c i) (F.pow (nodes r) i.val))))
                (vandermondeMat F m nodes r j)) := by
      have ha :
          finSum F m (fun i => F.mul (c i) (finSum F m (fun r => F.mul (weights r) (F.pow (nodes r) (i.val + j.val))))) =
          finSum F m (fun i => finSum F m (fun r =>
            F.mul (F.mul (weights r) (F.mul (c i) (F.pow (nodes r) i.val))) (F.pow (nodes r) j.val))) := by
        apply finSum_congr
        intro i
        rw [← finSum_smul]
        apply finSum_congr
        intro r
        rw [F.pow_add (nodes r) i.val j.val, ← F.mul_assoc (c i) (weights r),
            F.mul_comm (c i) (weights r), F.mul_assoc (weights r) (c i),
            ← F.mul_assoc (c i) (F.pow (nodes r) i.val) (F.pow (nodes r) j.val),
            ← F.mul_assoc (weights r) (F.mul (c i) (F.pow (nodes r) i.val))]
      rw [ha, finSum_swap F m m]
      apply finSum_congr
      intro r
      rw [finSum_smul_right, finSum_smul]
      rfl
    rw [← hre, h1]
  have hvan := vandermonde_rows_linearly_independent F m nodes hdist
    (fun r => F.mul (weights r) (finSum F m (fun i => F.mul (c i) (F.pow (nodes r) i.val)))) hcol
  have hroots : ∀ r : Fin m, polyEval F m c (nodes r) = F.zero := by
    intro r
    rw [polyEval_eq_finSum]
    exact F.eq_zero_of_mul_eq_zero_left (weights r) _ (hw r) (hvan r)
  exact poly_zero_of_distinct_roots F m nodes hdist c hroots

/-- Exact Exponential-Mode Hankel Dimension Lower Bound:
    Any `d`-dimensional linear / GHMM realization of an `m`-distinct-mode exponential Hankel
    matrix MUST satisfy `m ≤ d`. -/
theorem expHankel_dim_lower_bound (F : OrderedCharZeroField) (m d : Nat)
    (weights nodes : Fin m → F.R) (hdist : PairwiseDistinct F m nodes)
    (hw : ∀ r : Fin m, weights r ≠ F.zero)
    (hfac : HasFactorizationOfDim F m m d (expHankelMat F m weights nodes)) :
    m ≤ d :=
  hankel_factor_rank_lower_bound F m m d (expHankelMat F m weights nodes)
    (expHankel_rows_linearly_independent F m weights nodes hdist hw) hfac

/-- Sharpness / R5 Degenerate Boundary Theorem:
    When all `m` nodes collapse to a single repeated eigenvalue `lam`, the Hankel matrix
    admits a dimension `d = 1` factorization (`rank <= 1`, i.e., exact rank `1` whenever
    `m >= 1` and total weight `finSum F m weights != 0` — including at `lam = 0`, where
    `F.pow 0 0 = F.one` yields `H(0, 0) = finSum F m weights != 0` — and rank `0` iff
    `m = 0` or `finSum F m weights = 0`) regardless of `m`. -/
theorem repeated_node_hankel_rank_le_one (F : OrderedCharZeroField) (m : Nat)
    (weights : Fin m → F.R) (lam : F.R) :
    HasFactorizationOfDim F m m 1 (expHankelMat F m weights (fun _ => lam)) := by
  let wSum : F.R := finSum F m weights
  refine ⟨fun i _ => F.mul wSum (F.pow lam i.val), fun j _ => F.pow lam j.val, ?_⟩
  intro i j
  unfold expHankelMat matMul matTranspose
  change finSum F m (fun r => F.mul (weights r) (F.pow lam (i.val + j.val))) =
    F.add F.zero (F.mul (F.mul wSum (F.pow lam i.val)) (F.pow lam j.val))
  rw [F.zero_add, F.pow_add lam i.val j.val, finSum_smul_right, F.mul_assoc]

-- ==========================================================================
-- Part 3: Periodic-Character Hankel Obstruction & Block Direct-Sum Additivity
--         (Periodic Mod-P Linewrap & Nonergodic Direct Sum; Michaud et al., 2026; Ray et al., 2026)
-- ==========================================================================

/-- Period-`P` character-count newline indicator Hankel matrix:
    `H^{(P)}_{i,j} = 1` iff `(i + j) % P = 0`, else `0`. -/
def periodicHankelMat (F : OrderedCharZeroField) (P : Nat) : Mat F P P :=
  fun i j =>
    match Nat.decEq ((i.val + j.val) % P) 0 with
    | isTrue _ => F.one
    | isFalse _ => F.zero

/-- Companion anti-diagonal index `(P - i) % P` in `Fin P` for `0 < P`. -/
def periodicPartner (P : Nat) (hP : 0 < P) (i : Fin P) : Fin P :=
  ⟨(P - i.val) % P, Nat.mod_lt (P - i.val) hP⟩

theorem periodic_mod_zero_iff (P : Nat) (hP : 0 < P) (i j : Fin P) :
    (i.val + j.val) % P = 0 ↔ i = periodicPartner P hP j := by
  have hi := i.isLt
  have hj := j.isLt
  constructor
  · intro hmod
    apply Fin.ext
    change i.val = (P - j.val) % P
    cases hzj : j.val with
    | zero =>
      rw [hzj, Nat.add_zero, Nat.mod_eq_of_lt hi] at hmod
      rw [Nat.sub_zero, Nat.mod_self, hmod]
    | succ k =>
      have hsub_lt : P - (k + 1) < P := by omega
      rw [Nat.mod_eq_of_lt hsub_lt]
      have hsum_pos : 0 < i.val + j.val := by omega
      have hsum_lt2P : i.val + j.val < P + P := by omega
      have hdvd : P ∣ (i.val + j.val) := Nat.dvd_of_mod_eq_zero hmod
      rcases hdvd with ⟨q, hq⟩
      have hq1 : q = 1 := by
        cases q with
        | zero => omega
        | succ q' =>
          cases q' with
          | zero => rfl
          | succ q'' =>
            rw [Nat.mul_add, Nat.mul_one, Nat.mul_add, Nat.mul_one] at hq
            omega
      rw [hq1, Nat.mul_one] at hq
      omega
  · intro heq
    have hv : i.val = (P - j.val) % P := congrArg Fin.val heq
    rw [hv]
    cases hzj : j.val with
    | zero =>
      rw [Nat.sub_zero, Nat.mod_self, Nat.zero_add, Nat.zero_mod]
    | succ k =>
      have hsub_lt : P - (k + 1) < P := by omega
      rw [Nat.mod_eq_of_lt hsub_lt]
      have hsum : P - (k + 1) + (k + 1) = P := by omega
      rw [hsum, Nat.mod_self]

/-- Exact Period-`P` Character-Count Hankel Row Linear Independence. -/
theorem periodicHankel_rows_linearly_independent (F : OrderedCharZeroField) (P : Nat) (hP : 0 < P) :
    RowsLinearlyIndependent F P P (periodicHankelMat F P) := by
  intro c hzero i
  let j : Fin P := periodicPartner P hP i
  have hpartner : periodicPartner P hP j = i := by
    apply Fin.ext
    have hi := i.isLt
    change (P - (P - i.val) % P) % P = i.val
    cases hzi : i.val with
    | zero =>
      rw [Nat.sub_zero, Nat.mod_self, Nat.sub_zero, Nat.mod_self]
    | succ k =>
      have h1 : P - (k + 1) < P := by omega
      rw [Nat.mod_eq_of_lt h1]
      have h2 : P - (P - (k + 1)) = k + 1 := by omega
      rw [h2, Nat.mod_eq_of_lt (by omega)]
  have hcol := hzero j
  have hkd : ∀ r : Fin P, periodicHankelMat F P r j = kronDelta F r i := by
    intro r
    unfold periodicHankelMat
    cases h1 : Nat.decEq ((r.val + j.val) % P) 0 with
    | isTrue hm =>
      have hri : r = i := by
        rw [(periodic_mod_zero_iff P hP r j).mp hm, hpartner]
      change F.one = kronDelta F r i
      rw [hri, kronDelta_self]
    | isFalse hnm =>
      have hne : r ≠ i := by
        intro hri
        apply hnm
        apply (periodic_mod_zero_iff P hP r j).mpr
        rw [hri, hpartner]
      change F.zero = kronDelta F r i
      rw [kronDelta_ne F r i hne]
  have hsum : finSum F P (fun r => F.mul (c r) (periodicHankelMat F P r j)) = c i := by
    have h1 : finSum F P (fun r => F.mul (c r) (periodicHankelMat F P r j)) =
        finSum F P (fun r => F.mul (kronDelta F r i) (c r)) :=
      finSum_congr F P _ _ (fun r => by rw [hkd r, F.mul_comm])
    rw [h1, finSum_kronDelta_left]
  rw [hsum] at hcol
  exact hcol

/-- Exact Periodic Character-Count Linear Dimension Lower Bound (Michaud et al., 2026):
    Any `d`-dimensional linear / GHMM realization of an exact period-`P` indicator
    MUST satisfy `P ≤ d`. -/
theorem periodicHankel_dim_lower_bound (F : OrderedCharZeroField) (P d : Nat) (hP : 0 < P)
    (hfac : HasFactorizationOfDim F P P d (periodicHankelMat F P)) :
    P ≤ d :=
  hankel_factor_rank_lower_bound F P P d (periodicHankelMat F P)
    (periodicHankel_rows_linearly_independent F P hP) hfac

/-- Block-diagonal direct sum `A ⊕ B : Mat F (m1 + m2) (n1 + n2)`. -/
def blockDiagMat (F : OrderedCharZeroField) (m1 n1 m2 n2 : Nat)
    (A : Mat F m1 n1) (B : Mat F m2 n2) : Mat F (m1 + m2) (n1 + n2) :=
  fun i j =>
    match Nat.decLt i.val m1, Nat.decLt j.val n1 with
    | isTrue hi, isTrue hj => A ⟨i.val, hi⟩ ⟨j.val, hj⟩
    | isFalse hi, isFalse hj => B ⟨i.val - m1, by omega⟩ ⟨j.val - n1, by omega⟩
    | _, _ => F.zero

theorem finSum_append (F : OrderedCharZeroField) (m1 : Nat) :
    (m2 : Nat) → (f : Fin (m1 + m2) → F.R) →
    finSum F (m1 + m2) f =
    F.add (finSum F m1 (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩))
          (finSum F m2 (fun j => f ⟨m1 + j.val, Nat.add_lt_add_left j.isLt m1⟩))
  | 0, f => by
    change finSum F m1 f = F.add (finSum F m1 (fun i => f ⟨i.val, i.isLt⟩)) F.zero
    rw [F.add_zero]
    exact finSum_congr F m1 _ _ (fun _ => rfl)
  | m2 + 1, f => by
    change F.add (finSum F (m1 + m2) (fun i => f i.castSucc)) (f ⟨m1 + m2, Nat.lt_succ_self (m1 + m2)⟩) =
      F.add (finSum F m1 (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 (m2 + 1))⟩))
            (F.add (finSum F m2 (fun j => f ⟨m1 + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) m1⟩))
                   (f ⟨m1 + m2, Nat.add_lt_add_left (Nat.lt_succ_self m2) m1⟩))
    rw [finSum_append F m1 m2 (fun i => f i.castSucc), F.add_assoc]
    rfl

/-- Nonergodic Direct-Sum Linear Independence (`T = ⊕_w T_w`; Michaud et al., 2026; Ray et al., 2026):
    Block-diagonal composition of row-independent Hankel blocks preserves full row independence. -/
theorem blockDiag_rows_linearly_independent (F : OrderedCharZeroField) (m1 n1 m2 n2 : Nat)
    (A : Mat F m1 n1) (B : Mat F m2 n2)
    (hA : RowsLinearlyIndependent F m1 n1 A) (hB : RowsLinearlyIndependent F m2 n2 B) :
    RowsLinearlyIndependent F (m1 + m2) (n1 + n2) (blockDiagMat F m1 n1 m2 n2 A B) := by
  intro c hzero
  have h1 : ∀ j : Fin n1,
      finSum F m1 (fun i => F.mul (c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩) (A i j)) = F.zero := by
    intro j
    have hj := hzero ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right n1 n2)⟩
    rw [finSum_append F m1 m2] at hj
    have hL :
        finSum F m1 (fun i =>
          F.mul (c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩)
                (blockDiagMat F m1 n1 m2 n2 A B
                  ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩
                  ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right n1 n2)⟩)) =
        finSum F m1 (fun i => F.mul (c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩) (A i j)) := by
      apply finSum_congr
      intro i
      unfold blockDiagMat
      cases ha : Nat.decLt i.val m1 with
      | isFalse hno => exact False.elim (hno i.isLt)
      | isTrue _ =>
        cases hb : Nat.decLt j.val n1 with
        | isFalse hno => exact False.elim (hno j.isLt)
        | isTrue _ => rfl
    have hR :
        finSum F m2 (fun k =>
          F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩)
                (blockDiagMat F m1 n1 m2 n2 A B
                  ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩
                  ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right n1 n2)⟩)) = F.zero := by
      have hz :
          finSum F m2 (fun k =>
            F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩)
                  (blockDiagMat F m1 n1 m2 n2 A B
                    ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩
                    ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right n1 n2)⟩)) =
          finSum F m2 (fun _ => F.zero) := by
        apply finSum_congr
        intro k
        unfold blockDiagMat
        cases ha : Nat.decLt (m1 + k.val) m1 with
        | isTrue hlt => exact False.elim (Nat.not_lt_of_ge (Nat.le_add_right m1 k.val) hlt)
        | isFalse _ =>
          cases hb : Nat.decLt j.val n1 with
          | isTrue _ => exact F.mul_zero _
          | isFalse hno => exact False.elim (hno j.isLt)
      rw [hz, finSum_zero]
    rw [hL, hR, F.add_zero] at hj
    exact hj
  have h2 : ∀ j : Fin n2,
      finSum F m2 (fun k => F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩) (B k j)) = F.zero := by
    intro j
    have hj := hzero ⟨n1 + j.val, Nat.add_lt_add_left j.isLt n1⟩
    rw [finSum_append F m1 m2] at hj
    have hL :
        finSum F m1 (fun i =>
          F.mul (c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩)
                (blockDiagMat F m1 n1 m2 n2 A B
                  ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩
                  ⟨n1 + j.val, Nat.add_lt_add_left j.isLt n1⟩)) = F.zero := by
      have hz :
          finSum F m1 (fun i =>
            F.mul (c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩)
                  (blockDiagMat F m1 n1 m2 n2 A B
                    ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩
                    ⟨n1 + j.val, Nat.add_lt_add_left j.isLt n1⟩)) =
          finSum F m1 (fun _ => F.zero) := by
        apply finSum_congr
        intro i
        unfold blockDiagMat
        cases ha : Nat.decLt i.val m1 with
        | isFalse hno => exact False.elim (hno i.isLt)
        | isTrue _ =>
          cases hb : Nat.decLt (n1 + j.val) n1 with
          | isTrue hlt => exact False.elim (Nat.not_lt_of_ge (Nat.le_add_right n1 j.val) hlt)
          | isFalse _ => exact F.mul_zero _
      rw [hz, finSum_zero]
    have hR :
        finSum F m2 (fun k =>
          F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩)
                (blockDiagMat F m1 n1 m2 n2 A B
                  ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩
                  ⟨n1 + j.val, Nat.add_lt_add_left j.isLt n1⟩)) =
        finSum F m2 (fun k => F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩) (B k j)) := by
      apply finSum_congr
      intro k
      unfold blockDiagMat
      cases ha : Nat.decLt (m1 + k.val) m1 with
      | isTrue hlt => exact False.elim (Nat.not_lt_of_ge (Nat.le_add_right m1 k.val) hlt)
      | isFalse _ =>
        cases hb : Nat.decLt (n1 + j.val) n1 with
        | isTrue hlt => exact False.elim (Nat.not_lt_of_ge (Nat.le_add_right n1 j.val) hlt)
        | isFalse _ =>
          change F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩)
                       (B ⟨m1 + k.val - m1, by omega⟩ ⟨n1 + j.val - n1, by omega⟩) =
                 F.mul (c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩) (B k j)
          have hk : (⟨m1 + k.val - m1, by omega⟩ : Fin m2) = k := Fin.ext (Nat.add_sub_cancel_left m1 k.val)
          have hjj : (⟨n1 + j.val - n1, by omega⟩ : Fin n2) = j := Fin.ext (Nat.add_sub_cancel_left n1 j.val)
          rw [hk, hjj]
    rw [hL, hR, F.zero_add] at hj
    exact hj
  have hc1 := hA (fun i => c ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m1 m2)⟩) h1
  have hc2 := hB (fun k => c ⟨m1 + k.val, Nat.add_lt_add_left k.isLt m1⟩) h2
  intro i
  cases hi : Nat.decLt i.val m1 with
  | isTrue hlt =>
    have heq : i = ⟨i.val, Nat.lt_of_lt_of_le hlt (Nat.le_add_right m1 m2)⟩ := Fin.ext rfl
    rw [heq]
    exact hc1 ⟨i.val, hlt⟩
  | isFalse hge =>
    have hklt : i.val - m1 < m2 := by omega
    have hval : i.val = m1 + (i.val - m1) := by omega
    have heq : i = ⟨m1 + (i.val - m1), Nat.add_lt_add_left hklt m1⟩ := Fin.ext hval
    rw [heq]
    exact hc2 ⟨i.val - m1, hklt⟩

/-- Nonergodic Direct-Sum Dimension Lower Bound:
    Any `d`-dimensional linear realization of `A ⊕ B` requires `m1 + m2 ≤ d`. -/
theorem blockDiag_dim_lower_bound (F : OrderedCharZeroField) (m1 n1 m2 n2 d : Nat)
    (A : Mat F m1 n1) (B : Mat F m2 n2)
    (hA : RowsLinearlyIndependent F m1 n1 A) (hB : RowsLinearlyIndependent F m2 n2 B)
    (hfac : HasFactorizationOfDim F (m1 + m2) (n1 + n2) d (blockDiagMat F m1 n1 m2 n2 A B)) :
    m1 + m2 ≤ d :=
  hankel_factor_rank_lower_bound F (m1 + m2) (n1 + n2) d (blockDiagMat F m1 n1 m2 n2 A B)
    (blockDiag_rows_linearly_independent F m1 n1 m2 n2 A B hA hB) hfac

/-- Trivial exact upper bound: every `m × n` matrix admits a factorization of dimension `m`. -/
theorem trivial_dim_m_factorization (F : OrderedCharZeroField) (m n : Nat) (H : Mat F m n) :
    HasFactorizationOfDim F m n m H := by
  refine ⟨matId F m, matTranspose F H, ?_⟩
  intro i j
  rw [matTranspose_transpose, matMul_id_left]

-- ==========================================================================
-- Part 4: Concrete Rational (`qField`) Witnesses (Vandermonde 3x3 & P=4 ⊕ P=8)
-- ==========================================================================

def witnessNodes3 : Fin 3 → qField.R
  | ⟨0, _⟩ => QRat.ofInt 1
  | ⟨1, _⟩ => QRat.ofInt 2
  | ⟨2, _⟩ => QRat.ofInt 3

def witnessWeights3 : Fin 3 → qField.R := fun _ => QRat.ofInt 1

/-- Concrete Rational (`qField`) Hankel Rank Lower-Bound Witness:
    (1) 3-mode exponential Hankel matrix `H(i,j) = 1^(i+j) + 2^(i+j) + 3^(i+j)` admits NO
        factorization of dimension `d < 3`, while admitting an exact `d = 3` factorization;
    (2) Nonergodic direct sum of period-4 and period-8 character-count Hankel blocks
        (Michaud et al., 2026; `4 + 8 = 12`) admits NO linear realization of
        dimension `d < 12`, while admitting an exact `d = 12` factorization;
    (3) Degenerate repeated-node collapse (`nodes = (2, 2, 2)`, unit weights) admits a
        `d = 1` factorization (`rank <= 1`; exact rank `1` for nonzero total weight `3` and node `2`). -/
theorem hankel_rank_witness_q :
    (∀ d : Nat, d < 3 → ¬ HasFactorizationOfDim qField 3 3 d (expHankelMat qField 3 witnessWeights3 witnessNodes3)) ∧
    HasFactorizationOfDim qField 3 3 3 (expHankelMat qField 3 witnessWeights3 witnessNodes3) ∧
    (∀ d : Nat, d < 12 →
      ¬ HasFactorizationOfDim qField 12 12 d
          (blockDiagMat qField 4 4 8 8 (periodicHankelMat qField 4) (periodicHankelMat qField 8))) ∧
    HasFactorizationOfDim qField 12 12 12
      (blockDiagMat qField 4 4 8 8 (periodicHankelMat qField 4) (periodicHankelMat qField 8)) ∧
    HasFactorizationOfDim qField 3 3 1 (expHankelMat qField 3 witnessWeights3 (fun _ => QRat.ofInt 2)) := by
  have hdist3 : PairwiseDistinct qField 3 witnessNodes3 := by
    intro i j hij
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => exact False.elim (hij rfl)
    | ⟨0, _⟩, ⟨1, _⟩ => exact qrat_ofInt_ne 1 2 (by omega)
    | ⟨0, _⟩, ⟨2, _⟩ => exact qrat_ofInt_ne 1 3 (by omega)
    | ⟨1, _⟩, ⟨0, _⟩ => exact qrat_ofInt_ne 2 1 (by omega)
    | ⟨1, _⟩, ⟨1, _⟩ => exact False.elim (hij rfl)
    | ⟨1, _⟩, ⟨2, _⟩ => exact qrat_ofInt_ne 2 3 (by omega)
    | ⟨2, _⟩, ⟨0, _⟩ => exact qrat_ofInt_ne 3 1 (by omega)
    | ⟨2, _⟩, ⟨1, _⟩ => exact qrat_ofInt_ne 3 2 (by omega)
    | ⟨2, _⟩, ⟨2, _⟩ => exact False.elim (hij rfl)
  have hw3 : ∀ r : Fin 3, witnessWeights3 r ≠ qField.zero :=
    fun _ => qrat_ofInt_ne 1 0 (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro d hd hfac
    have hge := expHankel_dim_lower_bound qField 3 d witnessWeights3 witnessNodes3 hdist3 hw3 hfac
    omega
  · exact trivial_dim_m_factorization qField 3 3 (expHankelMat qField 3 witnessWeights3 witnessNodes3)
  · intro d hd hfac
    have h4 := periodicHankel_rows_linearly_independent qField 4 (by omega)
    have h8 := periodicHankel_rows_linearly_independent qField 8 (by omega)
    have hge := blockDiag_dim_lower_bound qField 4 4 8 8 d
      (periodicHankelMat qField 4) (periodicHankelMat qField 8) h4 h8 hfac
    omega
  · exact trivial_dim_m_factorization qField 12 12
      (blockDiagMat qField 4 4 8 8 (periodicHankelMat qField 4) (periodicHankelMat qField 8))
  · exact repeated_node_hankel_rank_le_one qField 3 witnessWeights3 (QRat.ofInt 2)

end GLGaugeTheory
