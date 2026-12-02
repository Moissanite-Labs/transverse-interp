-- SPDX-License-Identifier: MIT
-- Directed Neural DAG Path-Conductance Cumulant Sign Laws (kappa_2),
-- Hierarchical Series-Parallel Law of Total Cumulants, Clone-Splitting Invariance,
-- and Constructive Rational (-1, 0, +1) Separation Witness.
-- Pure Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import TransverseDAG.FieldQ

namespace TransverseDAG

-- ==========================================================================
-- Part 1: Finite Weighted Distributions & Steiner / Variance Identities
-- ==========================================================================

/-- Total weight `sum w_i` of a weighted log-gain distribution. -/
def weightSum (F : OrderedCharZeroField) : List (F.R × F.R) → F.R
  | [] => F.zero
  | (w, _) :: xs => F.add w (weightSum F xs)

/-- Unnormalized first moment `sum w_i * x_i`. -/
def firstMom (F : OrderedCharZeroField) : List (F.R × F.R) → F.R
  | [] => F.zero
  | (w, x) :: xs => F.add (F.mul w x) (firstMom F xs)

/-- Unnormalized second moment `sum w_i * x_i^2`. -/
def secondMom (F : OrderedCharZeroField) : List (F.R × F.R) → F.R
  | [] => F.zero
  | (w, x) :: xs => F.add (F.mul w (F.mul x x)) (secondMom F xs)

/-- Centered squared-deviation sum `sum w_i * (x_i - mu)^2`. -/
def centeredSqSum (F : OrderedCharZeroField) (mu : F.R) : List (F.R × F.R) → F.R
  | [] => F.zero
  | (w, x) :: xs =>
    F.add (F.mul w (F.mul (F.sub x mu) (F.sub x mu))) (centeredSqSum F mu xs)

/-- Normalized expectation `E[X] = (sum w_i x_i) / (sum w_i)`. -/
def expectation (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.mul (firstMom F dist) (F.inv (weightSum F dist))

/-- Normalized second moment `E[X^2] = (sum w_i x_i^2) / (sum w_i)`. -/
def secondExpect (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.mul (secondMom F dist) (F.inv (weightSum F dist))

/-- Normalized centered variance `Var(X) = (sum w_i (x_i - E[X])^2) / (sum w_i)`. -/
def variance (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.mul (centeredSqSum F (expectation F dist) dist) (F.inv (weightSum F dist))

/-- Series bottleneck second cumulant: `kappa_2^ser = -Var_p(X)`. -/
def seriesKappa2 (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.neg (variance F dist)

/-- Parallel multi-head/skip second cumulant: `kappa_2^par = +Var_w(X)`. -/
def parallelKappa2 (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  variance F dist

/-- Normalized second derivative ratio `C''(2)/(C(2) (ln 2)^2)` for series composition. -/
def seriesC2 (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.add (F.mul (expectation F dist) (expectation F dist)) (seriesKappa2 F dist)

/-- Normalized second derivative ratio `C''(2)/(C(2) (ln 2)^2)` for parallel superposition. -/
def parallelC2 (F : OrderedCharZeroField) (dist : List (F.R × F.R)) : F.R :=
  F.add (F.mul (expectation F dist) (expectation F dist)) (parallelKappa2 F dist)

/-- Non-negativity predicate on all weights in a distribution. -/
def allWeightsNonneg (F : OrderedCharZeroField) : List (F.R × F.R) → Prop
  | [] => True
  | (w, _) :: xs => F.le F.zero w ∧ allWeightsNonneg F xs

/-- Constant-value predicate: every entry has `x_i = c`. -/
def isConstantVal (F : OrderedCharZeroField) (c : F.R) : List (F.R × F.R) → Prop
  | [] => True
  | (_, x) :: xs => x = c ∧ isConstantVal F c xs

/-- Non-degeneracy predicate: at least one positive-weight entry deviates from `mu`. -/
def hasNonDegenerateDev (F : OrderedCharZeroField) (mu : F.R) : List (F.R × F.R) → Prop
  | [] => False
  | (w, x) :: xs => (F.lt F.zero w ∧ x ≠ mu) ∨ hasNonDegenerateDev F mu xs

theorem sub_sq_expand (F : OrderedCharZeroField) (x mu : F.R) :
    F.mul (F.sub x mu) (F.sub x mu) =
      F.add (F.mul x x)
        (F.add (F.neg (F.mul (F.ofNat 2) (F.mul mu x))) (F.mul mu mu)) := by
  unfold OrderedCharZeroField.sub
  rw [F.left_distrib, F.right_distrib, F.right_distrib]
  rw [F.mul_neg, F.neg_mul, F.neg_mul, F.mul_neg, F.neg_neg]
  rw [F.mul_comm x mu, F.two_mul, F.neg_add_distrib]
  rw [F.add_assoc, ← F.add_assoc (F.neg (F.mul mu x)) (F.neg (F.mul mu x)) (F.mul mu mu)]

/-- Parametric Steiner / Konig-Huygens identity for any finite weighted distribution. -/
theorem centeredSqSum_expand (F : OrderedCharZeroField) (mu : F.R)
    (dist : List (F.R × F.R)) :
    centeredSqSum F mu dist =
      F.add (secondMom F dist)
        (F.add (F.neg (F.mul (F.ofNat 2) (F.mul mu (firstMom F dist))))
               (F.mul (F.mul mu mu) (weightSum F dist))) := by
  induction dist with
  | nil =>
    unfold centeredSqSum secondMom firstMom weightSum
    rw [F.mul_zero, F.mul_zero, F.mul_zero, F.neg_zero, F.zero_add, F.zero_add]
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    unfold centeredSqSum secondMom firstMom weightSum
    rw [ih, sub_sq_expand]
    rw [F.left_distrib w (F.mul x x) _, F.left_distrib w (F.neg _) _]
    rw [F.left_distrib mu (F.mul w x) (firstMom F tl), F.left_distrib (F.ofNat 2)]
    rw [F.neg_add_distrib, F.left_distrib (F.mul mu mu) w (weightSum F tl)]
    have hmid : F.mul w (F.neg (F.mul (F.ofNat 2) (F.mul mu x))) =
        F.neg (F.mul (F.ofNat 2) (F.mul mu (F.mul w x))) := by
      rw [F.mul_neg, F.mul_comm w (F.mul (F.ofNat 2) (F.mul mu x)),
          F.mul_assoc (F.ofNat 2) (F.mul mu x) w, F.mul_assoc mu x w, F.mul_comm x w]
    have hlast : F.mul w (F.mul mu mu) = F.mul (F.mul mu mu) w := F.mul_comm w (F.mul mu mu)
    rw [hmid, hlast]
    let A1 := F.mul w (F.mul x x)
    let B1 := F.neg (F.mul (F.ofNat 2) (F.mul mu (F.mul w x)))
    let C1 := F.mul (F.mul mu mu) w
    let A2 := secondMom F tl
    let B2 := F.neg (F.mul (F.ofNat 2) (F.mul mu (firstMom F tl)))
    let C2 := F.mul (F.mul mu mu) (weightSum F tl)
    change F.add (F.add A1 (F.add B1 C1)) (F.add A2 (F.add B2 C2)) =
      F.add (F.add A1 A2) (F.add (F.add B1 B2) (F.add C1 C2))
    rw [F.add_assoc A1 (F.add B1 C1) (F.add A2 (F.add B2 C2))]
    rw [F.add_assoc A1 A2 (F.add (F.add B1 B2) (F.add C1 C2))]
    apply congrArg (fun t => F.add A1 t)
    rw [← F.add_assoc (F.add B1 C1) A2 (F.add B2 C2), F.add_comm (F.add B1 C1) A2]
    rw [F.add_assoc A2 (F.add B1 C1) (F.add B2 C2)]
    apply congrArg (fun t => F.add A2 t)
    rw [F.add_assoc B1 C1 (F.add B2 C2), ← F.add_assoc C1 B2 C2, F.add_comm C1 B2,
        F.add_assoc B2 C1 C2, ← F.add_assoc B1 B2 (F.add C1 C2)]

/-- `Var(X) = E[X^2] - E[X]^2` for any finite distribution with `weightSum != 0`. -/
theorem variance_eq_second_minus_sq_mean (F : OrderedCharZeroField)
    (dist : List (F.R × F.R)) (hW : weightSum F dist ≠ F.zero) :
    variance F dist =
      F.sub (secondExpect F dist) (F.mul (expectation F dist) (expectation F dist)) := by
  unfold variance secondExpect OrderedCharZeroField.sub
  let mu := expectation F dist
  let invW := F.inv (weightSum F dist)
  rw [centeredSqSum_expand F mu dist]
  rw [F.right_distrib, F.right_distrib, F.neg_mul]
  have h1 : F.mul (F.mul (F.ofNat 2) (F.mul mu (firstMom F dist))) invW =
      F.add (F.mul mu mu) (F.mul mu mu) := by
    rw [F.two_mul, F.right_distrib]
    have hmu : F.mul (F.mul mu (firstMom F dist)) invW = F.mul mu mu := by
      rw [F.mul_assoc]
      rfl
    rw [hmu]
  have h2 : F.mul (F.mul (F.mul mu mu) (weightSum F dist)) invW = F.mul mu mu := by
    rw [F.mul_assoc, F.mul_inv_cancel (weightSum F dist) hW, F.mul_one]
  rw [h1, h2, F.neg_add_distrib, F.add_assoc, F.neg_add, F.add_zero]

theorem centeredSqSum_nonneg (F : OrderedCharZeroField) (mu : F.R)
    (dist : List (F.R × F.R)) (hnn : allWeightsNonneg F dist) :
    F.le F.zero (centeredSqSum F mu dist) := by
  induction dist with
  | nil => exact Or.inr rfl
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    rcases hnn with ⟨hw, htl⟩
    unfold centeredSqSum
    exact F.add_nonneg _ _ (F.mul_nonneg w _ hw (F.sq_nonneg (F.sub x mu))) (ih htl)

theorem centeredSqSum_pos_of_nondeg (F : OrderedCharZeroField) (mu : F.R)
    (dist : List (F.R × F.R)) (hnn : allWeightsNonneg F dist)
    (hnd : hasNonDegenerateDev F mu dist) :
    F.lt F.zero (centeredSqSum F mu dist) := by
  induction dist with
  | nil => exact False.elim hnd
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    rcases hnn with ⟨hw, htl⟩
    unfold centeredSqSum
    rcases hnd with ⟨hwpos, hne⟩ | hnd_tl
    · have hsq : F.lt F.zero (F.mul (F.sub x mu) (F.sub x mu)) :=
        F.sq_pos_of_ne_zero (F.sub x mu) (F.sub_ne_zero_of_ne x mu hne)
      exact F.add_pos_of_pos_of_nonneg _ _ (F.lt_mul_pos w _ hwpos hsq)
        (centeredSqSum_nonneg F mu tl htl)
    · exact F.add_pos_of_nonneg_of_pos _ _
        (F.mul_nonneg w _ hw (F.sq_nonneg (F.sub x mu))) (ih htl hnd_tl)

theorem firstMom_const (F : OrderedCharZeroField) (c : F.R) (dist : List (F.R × F.R))
    (hc : isConstantVal F c dist) :
    firstMom F dist = F.mul (weightSum F dist) c := by
  induction dist with
  | nil =>
    unfold firstMom weightSum
    rw [F.zero_mul]
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    rcases hc with ⟨hx, htl⟩
    unfold firstMom weightSum
    rw [hx, ih htl, F.right_distrib]

theorem centeredSqSum_const (F : OrderedCharZeroField) (c : F.R) (dist : List (F.R × F.R))
    (hc : isConstantVal F c dist) :
    centeredSqSum F c dist = F.zero := by
  induction dist with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    rcases hc with ⟨hx, htl⟩
    unfold centeredSqSum
    rw [hx, F.sub_self, F.mul_zero, F.mul_zero, ih htl, F.zero_add]

theorem variance_nonneg (F : OrderedCharZeroField) (dist : List (F.R × F.R))
    (hnn : allWeightsNonneg F dist) (hWpos : F.lt F.zero (weightSum F dist)) :
    F.le F.zero (variance F dist) := by
  unfold variance
  exact F.mul_nonneg _ _ (centeredSqSum_nonneg F (expectation F dist) dist hnn)
    (Or.inl (F.inv_pos_of_pos (weightSum F dist) hWpos))

theorem variance_pos_of_nondeg (F : OrderedCharZeroField) (dist : List (F.R × F.R))
    (hnn : allWeightsNonneg F dist) (hWpos : F.lt F.zero (weightSum F dist))
    (hnd : hasNonDegenerateDev F (expectation F dist) dist) :
    F.lt F.zero (variance F dist) := by
  unfold variance
  exact F.lt_mul_pos _ _ (centeredSqSum_pos_of_nondeg F (expectation F dist) dist hnn hnd)
    (F.inv_pos_of_pos (weightSum F dist) hWpos)

theorem variance_eq_zero_of_const (F : OrderedCharZeroField) (c : F.R)
    (dist : List (F.R × F.R)) (hW : weightSum F dist ≠ F.zero)
    (hc : isConstantVal F c dist) :
    variance F dist = F.zero := by
  have hE : expectation F dist = c := by
    unfold expectation
    rw [firstMom_const F c dist hc, F.mul_comm (weightSum F dist) c,
        F.mul_assoc, F.mul_inv_cancel (weightSum F dist) hW, F.mul_one]
  unfold variance
  rw [hE, centeredSqSum_const F c dist hc, F.zero_mul]

/-- Series Cumulant Sign Law: `kappa_2^ser <= 0`, strictly `< 0` on non-degenerate splits. -/
theorem series_kappa2_sign_law (F : OrderedCharZeroField) (dist : List (F.R × F.R))
    (hnn : allWeightsNonneg F dist) (hWpos : F.lt F.zero (weightSum F dist)) :
    F.le (seriesKappa2 F dist) F.zero ∧
      (hasNonDegenerateDev F (expectation F dist) dist → F.lt (seriesKappa2 F dist) F.zero) := by
  refine ⟨?_, ?_⟩
  · exact F.neg_le_zero_of_nonneg (variance F dist) (variance_nonneg F dist hnn hWpos)
  · intro hnd
    exact F.neg_lt_zero_of_pos (variance F dist) (variance_pos_of_nondeg F dist hnn hWpos hnd)

/-- Parallel Cumulant Sign Law: `kappa_2^par >= 0`, strictly `> 0` on non-degenerate splits. -/
theorem parallel_kappa2_sign_law (F : OrderedCharZeroField) (dist : List (F.R × F.R))
    (hnn : allWeightsNonneg F dist) (hWpos : F.lt F.zero (weightSum F dist)) :
    F.le F.zero (parallelKappa2 F dist) ∧
      (hasNonDegenerateDev F (expectation F dist) dist → F.lt F.zero (parallelKappa2 F dist)) := by
  refine ⟨variance_nonneg F dist hnn hWpos, ?_⟩
  intro hnd
  exact variance_pos_of_nondeg F dist hnn hWpos hnd

/-- Strict two-point non-degeneracy helper: two distinct values `(w1, x1), (w2, x2)` with
    `w1 > 0, w2 > 0, x1 != x2` always yield `hasNonDegenerateDev` relative to any `mu`. -/
theorem nondeg_of_two_distinct (F : OrderedCharZeroField) (w1 w2 x1 x2 mu : F.R)
    (hw1 : F.lt F.zero w1) (hw2 : F.lt F.zero w2) (hne : x1 ≠ x2)
    (tl : List (F.R × F.R)) :
    hasNonDegenerateDev F mu ((w1, x1) :: (w2, x2) :: tl) := by
  rcases F.lt_total x1 mu with hlt | heq | hgt
  · exact Or.inl ⟨hw1, fun h => F.lt_irrefl mu (by rw [h] at hlt; exact hlt)⟩
  · refine Or.inr (Or.inl ⟨hw2, ?_⟩)
    intro hx2
    rw [heq] at hne
    exact hne hx2.symm
  · exact Or.inl ⟨hw1, fun h => F.lt_irrefl mu (by rw [h] at hgt; exact hgt)⟩

-- ==========================================================================
-- Part 2: Directed Acyclic Computation Graphs & Hierarchical SPNeuralDAG
-- ==========================================================================

/-- A structurally acyclic directed edge `src -> dst` (`src < dst < numNodes`) carrying
    positive conductance share `weight` and log-gain `logGain`. -/
structure DirectedEdge (F : OrderedCharZeroField) (numNodes : Nat) where
  src : Nat
  dst : Nat
  hacyclic : src < dst
  hdst : dst < numNodes
  weight : F.R
  logGain : F.R

/-- Finite directed acyclic neural computation graph (acyclicity guaranteed by `src < dst`).
    Note on scope: parametric cumulant sign laws are proved over arbitrary finite `List`
    path-conductance distributions (`series_kappa2_sign_law`, `parallel_kappa2_sign_law`) and
    arbitrary-depth/width recursive series-parallel DAGs (`SPNeuralDAG`); `FiniteDAG` provides
    structurally acyclic edge-list representations flattened via `FiniteDAG.edgeDist` on concrete
    witnesses (`finiteDagSeriesWitnessQ`, `finiteDagSkipWitnessQ`). -/
structure FiniteDAG (F : OrderedCharZeroField) where
  numNodes : Nat
  edges : List (DirectedEdge F numNodes)

/-- Extract the weighted log-gain distribution of all directed edges in a `FiniteDAG`. -/
def FiniteDAG.edgeDist (F : OrderedCharZeroField) (G : FiniteDAG F) : List (F.R × F.R) :=
  G.edges.map (fun e => (e.weight, e.logGain))

/-- Recursive Series-Parallel Directed Neural DAG supporting BOTH arbitrary-width flat
    layer chains / multi-head blocks AND arbitrary-depth nested serial/parallel composition. -/
inductive SPNeuralDAG (F : OrderedCharZeroField) where
  | leaf (logGain : F.R) : SPNeuralDAG F
  | seriesFlat (layers : List (F.R × F.R)) : SPNeuralDAG F
  | parallelFlat (branches : List (F.R × F.R)) : SPNeuralDAG F
  | seriesComp (w1 : F.R) (d1 : SPNeuralDAG F) (w2 : F.R) (d2 : SPNeuralDAG F) : SPNeuralDAG F
  | parallelComp (w1 : F.R) (d1 : SPNeuralDAG F) (w2 : F.R) (d2 : SPNeuralDAG F) : SPNeuralDAG F

/-- Recursive first cumulant / expected log-gain `E[X]` of an `SPNeuralDAG`. -/
def SPNeuralDAG.kappa1 (F : OrderedCharZeroField) : SPNeuralDAG F → F.R
  | SPNeuralDAG.leaf x => x
  | SPNeuralDAG.seriesFlat layers => expectation F layers
  | SPNeuralDAG.parallelFlat branches => expectation F branches
  | SPNeuralDAG.seriesComp w1 d1 w2 d2 =>
    expectation F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]
  | SPNeuralDAG.parallelComp w1 d1 w2 d2 =>
    expectation F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]

/-- Weighted average of two child second cumulants `(w1*k1 + w2*k2) / (w1 + w2)`. -/
def pairMeanK2 (F : OrderedCharZeroField) (w1 k1 w2 k2 : F.R) : F.R :=
  F.mul (F.add (F.mul w1 k1) (F.mul w2 k2)) (F.inv (F.add w1 w2))

/-- Exact Recursive Law-of-Total-Cumulants `kappa_2` for arbitrary nested `SPNeuralDAG`:
    - `leaf`: `0` (single uniform directed edge)
    - `seriesFlat`: `-Var_p(layers) <= 0`
    - `parallelFlat`: `+Var_w(branches) >= 0`
    - `seriesComp`: `E_p[kappa_2(child)] - Var_p(kappa_1(child))` (bottleneck penalty `<= 0`)
    - `parallelComp`: `E_w[kappa_2(child)] + Var_w(kappa_1(child))` (skip/head boost `>= 0`). -/
def SPNeuralDAG.kappa2 (F : OrderedCharZeroField) : SPNeuralDAG F → F.R
  | SPNeuralDAG.leaf _ => F.zero
  | SPNeuralDAG.seriesFlat layers => seriesKappa2 F layers
  | SPNeuralDAG.parallelFlat branches => parallelKappa2 F branches
  | SPNeuralDAG.seriesComp w1 d1 w2 d2 =>
    F.add (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2))
          (F.neg (variance F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]))
  | SPNeuralDAG.parallelComp w1 d1 w2 d2 =>
    F.add (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2))
          (variance F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)])

/-- Structural validity predicate for pure-series `SPNeuralDAG`s. -/
def SPNeuralDAG.isPureSeriesValid (F : OrderedCharZeroField) : SPNeuralDAG F → Prop
  | SPNeuralDAG.leaf _ => True
  | SPNeuralDAG.seriesFlat layers =>
    allWeightsNonneg F layers ∧ F.lt F.zero (weightSum F layers)
  | SPNeuralDAG.parallelFlat _ => False
  | SPNeuralDAG.seriesComp w1 d1 w2 d2 =>
    F.le F.zero w1 ∧ F.le F.zero w2 ∧ F.lt F.zero (F.add w1 w2) ∧
    SPNeuralDAG.isPureSeriesValid F d1 ∧ SPNeuralDAG.isPureSeriesValid F d2
  | SPNeuralDAG.parallelComp _ _ _ _ => False

/-- Structural validity predicate for pure-parallel `SPNeuralDAG`s. -/
def SPNeuralDAG.isPureParallelValid (F : OrderedCharZeroField) : SPNeuralDAG F → Prop
  | SPNeuralDAG.leaf _ => True
  | SPNeuralDAG.seriesFlat _ => False
  | SPNeuralDAG.parallelFlat branches =>
    allWeightsNonneg F branches ∧ F.lt F.zero (weightSum F branches)
  | SPNeuralDAG.seriesComp _ _ _ _ => False
  | SPNeuralDAG.parallelComp w1 d1 w2 d2 =>
    F.le F.zero w1 ∧ F.le F.zero w2 ∧ F.lt F.zero (F.add w1 w2) ∧
    SPNeuralDAG.isPureParallelValid F d1 ∧ SPNeuralDAG.isPureParallelValid F d2

theorem pairMeanK2_nonpos (F : OrderedCharZeroField) (w1 k1 w2 k2 : F.R)
    (hw1 : F.le F.zero w1) (hw2 : F.le F.zero w2) (hsum : F.lt F.zero (F.add w1 w2))
    (hk1 : F.le k1 F.zero) (hk2 : F.le k2 F.zero) :
    F.le (pairMeanK2 F w1 k1 w2 k2) F.zero := by
  unfold pairMeanK2
  have hnk1 : F.le F.zero (F.neg k1) := by
    rcases hk1 with hlt | heq
    · exact Or.inl (F.neg_pos_of_lt_zero k1 hlt)
    · rw [heq, F.neg_zero]; exact Or.inr rfl
  have hnk2 : F.le F.zero (F.neg k2) := by
    rcases hk2 with hlt | heq
    · exact Or.inl (F.neg_pos_of_lt_zero k2 hlt)
    · rw [heq, F.neg_zero]; exact Or.inr rfl
  have hnum_neg : F.le F.zero (F.neg (F.add (F.mul w1 k1) (F.mul w2 k2))) := by
    rw [F.neg_add_distrib, ← F.mul_neg w1 k1, ← F.mul_neg w2 k2]
    exact F.add_nonneg _ _ (F.mul_nonneg w1 _ hw1 hnk1) (F.mul_nonneg w2 _ hw2 hnk2)
  have hprod := F.mul_nonneg _ _ hnum_neg (Or.inl (F.inv_pos_of_pos _ hsum))
  rw [F.neg_mul] at hprod
  have hres := F.neg_le_zero_of_nonneg _ hprod
  rw [F.neg_neg] at hres
  exact hres

theorem pairMeanK2_nonneg (F : OrderedCharZeroField) (w1 k1 w2 k2 : F.R)
    (hw1 : F.le F.zero w1) (hw2 : F.le F.zero w2) (hsum : F.lt F.zero (F.add w1 w2))
    (hk1 : F.le F.zero k1) (hk2 : F.le F.zero k2) :
    F.le F.zero (pairMeanK2 F w1 k1 w2 k2) := by
  unfold pairMeanK2
  exact F.mul_nonneg _ _
    (F.add_nonneg _ _ (F.mul_nonneg w1 k1 hw1 hk1) (F.mul_nonneg w2 k2 hw2 hk2))
    (Or.inl (F.inv_pos_of_pos _ hsum))

/-- Structural Induction Theorem (Pure-Series Neural DAG): EVERY arbitrary-depth,
    arbitrary-width pure-series directed neural DAG satisfies `kappa2(D) <= 0`. -/
theorem spDAG_pure_series_kappa2_nonpos (F : OrderedCharZeroField) (d : SPNeuralDAG F)
    (hv : SPNeuralDAG.isPureSeriesValid F d) :
    F.le (SPNeuralDAG.kappa2 F d) F.zero := by
  induction d with
  | leaf _ => exact Or.inr rfl
  | seriesFlat layers =>
    rcases hv with ⟨hnn, hWpos⟩
    exact (series_kappa2_sign_law F layers hnn hWpos).1
  | parallelFlat _ => exact False.elim hv
  | seriesComp w1 d1 w2 d2 ih1 ih2 =>
    rcases hv with ⟨hw1, hw2, hsum, hv1, hv2⟩
    unfold SPNeuralDAG.kappa2
    have hmean_np := pairMeanK2_nonpos F w1 _ w2 _ hw1 hw2 hsum (ih1 hv1) (ih2 hv2)
    have hnn : allWeightsNonneg F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)] :=
      ⟨hw1, hw2, trivial⟩
    have hWpos : F.lt F.zero (weightSum F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]) := by
      change F.lt F.zero (F.add w1 (F.add w2 F.zero))
      rw [F.add_zero]
      exact hsum
    have hvar_np : F.le (F.neg (variance F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)])) F.zero :=
      F.neg_le_zero_of_nonneg _ (variance_nonneg F _ hnn hWpos)
    exact F.le_trans _ _ _ (F.le_add_of_nonpos _ _ hvar_np) hmean_np
  | parallelComp _ _ _ _ _ _ => exact False.elim hv

/-- Structural Induction Theorem (Pure-Parallel Neural DAG): EVERY arbitrary-depth,
    arbitrary-width pure-parallel multi-head/skip directed neural DAG satisfies `kappa2(D) >= 0`. -/
theorem spDAG_pure_parallel_kappa2_nonneg (F : OrderedCharZeroField) (d : SPNeuralDAG F)
    (hv : SPNeuralDAG.isPureParallelValid F d) :
    F.le F.zero (SPNeuralDAG.kappa2 F d) := by
  induction d with
  | leaf _ => exact Or.inr rfl
  | seriesFlat _ => exact False.elim hv
  | parallelFlat branches =>
    rcases hv with ⟨hnn, hWpos⟩
    exact (parallel_kappa2_sign_law F branches hnn hWpos).1
  | seriesComp _ _ _ _ _ _ => exact False.elim hv
  | parallelComp w1 d1 w2 d2 ih1 ih2 =>
    rcases hv with ⟨hw1, hw2, hsum, hv1, hv2⟩
    unfold SPNeuralDAG.kappa2
    have hmean_nn := pairMeanK2_nonneg F w1 _ w2 _ hw1 hw2 hsum (ih1 hv1) (ih2 hv2)
    have hnn : allWeightsNonneg F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)] :=
      ⟨hw1, hw2, trivial⟩
    have hWpos : F.lt F.zero (weightSum F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]) := by
      change F.lt F.zero (F.add w1 (F.add w2 F.zero))
      rw [F.add_zero]
      exact hsum
    have hvar_nn := variance_nonneg F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)] hnn hWpos
    exact F.add_nonneg _ _ hmean_nn hvar_nn

/-- Strict Series-vs-Parallel Composition Inequality on `SPNeuralDAG`:
    For ANY two sub-DAGs `d1, d2` with `kappa1(d1) != kappa1(d2)` and positive shares `w1, w2 > 0`,
    serial composition STRICTLY decreases `kappa2` below the weighted child mean, while
    parallel skip/multi-head superposition STRICTLY increases `kappa2` above it. -/
theorem spDAG_strict_series_vs_parallel_shift (F : OrderedCharZeroField)
    (w1 w2 : F.R) (d1 d2 : SPNeuralDAG F)
    (hw1 : F.lt F.zero w1) (hw2 : F.lt F.zero w2)
    (hne : SPNeuralDAG.kappa1 F d1 ≠ SPNeuralDAG.kappa1 F d2) :
    F.lt (SPNeuralDAG.kappa2 F (SPNeuralDAG.seriesComp w1 d1 w2 d2))
         (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2)) ∧
    F.lt (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2))
         (SPNeuralDAG.kappa2 F (SPNeuralDAG.parallelComp w1 d1 w2 d2)) := by
  have hnn : allWeightsNonneg F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)] :=
    ⟨Or.inl hw1, Or.inl hw2, trivial⟩
  have hWpos : F.lt F.zero (weightSum F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]) := by
    change F.lt F.zero (F.add w1 (F.add w2 F.zero))
    rw [F.add_zero]
    exact F.add_pos_of_pos_of_nonneg w1 w2 hw1 (Or.inl hw2)
  have hnd : hasNonDegenerateDev F
      (expectation F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)])
      [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)] :=
    nondeg_of_two_distinct F w1 w2 (SPNeuralDAG.kappa1 F d1) (SPNeuralDAG.kappa1 F d2)
      (expectation F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]) hw1 hw2 hne []
  have hvar_pos : F.lt F.zero (variance F [(w1, SPNeuralDAG.kappa1 F d1), (w2, SPNeuralDAG.kappa1 F d2)]) :=
    variance_pos_of_nondeg F _ hnn hWpos hnd
  refine ⟨?_, ?_⟩
  · have hneg_v := F.neg_lt_zero_of_pos _ hvar_pos
    have hstep := F.lt_add_left (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2))
      _ F.zero hneg_v
    rw [F.add_zero] at hstep
    exact hstep
  · have hstep := F.lt_add_left (pairMeanK2 F w1 (SPNeuralDAG.kappa2 F d1) w2 (SPNeuralDAG.kappa2 F d2))
      F.zero _ hvar_pos
    rw [F.add_zero] at hstep
    exact hstep

-- ==========================================================================
-- Part 3: Parametric Clone-Splitting Invariance on Distributions & DAGs
-- ==========================================================================

/-- Splitting any weighted path/branch `(w1 + w2, x)` into two identical clones
    `(w1, x), (w2, x)` preserves `weightSum`, `firstMom`, `secondMom`, `expectation`,
    `variance`, `seriesKappa2`, and `parallelKappa2` identically. -/
theorem clone_split_cumulant_invariance (F : OrderedCharZeroField)
    (w1 w2 x : F.R) (tl : List (F.R × F.R)) :
    weightSum F ((w1, x) :: (w2, x) :: tl) = weightSum F ((F.add w1 w2, x) :: tl) ∧
    firstMom F ((w1, x) :: (w2, x) :: tl) = firstMom F ((F.add w1 w2, x) :: tl) ∧
    secondMom F ((w1, x) :: (w2, x) :: tl) = secondMom F ((F.add w1 w2, x) :: tl) ∧
    expectation F ((w1, x) :: (w2, x) :: tl) = expectation F ((F.add w1 w2, x) :: tl) ∧
    variance F ((w1, x) :: (w2, x) :: tl) = variance F ((F.add w1 w2, x) :: tl) ∧
    seriesKappa2 F ((w1, x) :: (w2, x) :: tl) = seriesKappa2 F ((F.add w1 w2, x) :: tl) ∧
    parallelKappa2 F ((w1, x) :: (w2, x) :: tl) = parallelKappa2 F ((F.add w1 w2, x) :: tl) := by
  have hW : weightSum F ((w1, x) :: (w2, x) :: tl) = weightSum F ((F.add w1 w2, x) :: tl) := by
    change F.add w1 (F.add w2 (weightSum F tl)) = F.add (F.add w1 w2) (weightSum F tl)
    rw [F.add_assoc]
  have hM1 : firstMom F ((w1, x) :: (w2, x) :: tl) = firstMom F ((F.add w1 w2, x) :: tl) := by
    change F.add (F.mul w1 x) (F.add (F.mul w2 x) (firstMom F tl)) =
      F.add (F.mul (F.add w1 w2) x) (firstMom F tl)
    rw [← F.add_assoc, ← F.right_distrib]
  have hM2 : secondMom F ((w1, x) :: (w2, x) :: tl) = secondMom F ((F.add w1 w2, x) :: tl) := by
    change F.add (F.mul w1 (F.mul x x)) (F.add (F.mul w2 (F.mul x x)) (secondMom F tl)) =
      F.add (F.mul (F.add w1 w2) (F.mul x x)) (secondMom F tl)
    rw [← F.add_assoc, ← F.right_distrib]
  have hE : expectation F ((w1, x) :: (w2, x) :: tl) = expectation F ((F.add w1 w2, x) :: tl) := by
    unfold expectation
    rw [hM1, hW]
  have hC : ∀ mu, centeredSqSum F mu ((w1, x) :: (w2, x) :: tl) =
      centeredSqSum F mu ((F.add w1 w2, x) :: tl) := by
    intro mu
    change F.add (F.mul w1 (F.mul (F.sub x mu) (F.sub x mu)))
                 (F.add (F.mul w2 (F.mul (F.sub x mu) (F.sub x mu))) (centeredSqSum F mu tl)) =
      F.add (F.mul (F.add w1 w2) (F.mul (F.sub x mu) (F.sub x mu))) (centeredSqSum F mu tl)
    rw [← F.add_assoc, ← F.right_distrib]
  have hV : variance F ((w1, x) :: (w2, x) :: tl) = variance F ((F.add w1 w2, x) :: tl) := by
    unfold variance
    rw [hE, hC, hW]
  have hS : seriesKappa2 F ((w1, x) :: (w2, x) :: tl) = seriesKappa2 F ((F.add w1 w2, x) :: tl) := by
    unfold seriesKappa2
    rw [hV]
  refine ⟨hW, hM1, hM2, hE, hV, hS, hV⟩

/-- Clone-splitting invariance lifted directly to `SPNeuralDAG` flat series and parallel blocks. -/
theorem spDAG_clone_split_invariance (F : OrderedCharZeroField)
    (w1 w2 x : F.R) (tl : List (F.R × F.R)) :
    SPNeuralDAG.kappa1 F (SPNeuralDAG.parallelFlat ((w1, x) :: (w2, x) :: tl)) =
      SPNeuralDAG.kappa1 F (SPNeuralDAG.parallelFlat ((F.add w1 w2, x) :: tl)) ∧
    SPNeuralDAG.kappa2 F (SPNeuralDAG.parallelFlat ((w1, x) :: (w2, x) :: tl)) =
      SPNeuralDAG.kappa2 F (SPNeuralDAG.parallelFlat ((F.add w1 w2, x) :: tl)) ∧
    SPNeuralDAG.kappa1 F (SPNeuralDAG.seriesFlat ((w1, x) :: (w2, x) :: tl)) =
      SPNeuralDAG.kappa1 F (SPNeuralDAG.seriesFlat ((F.add w1 w2, x) :: tl)) ∧
    SPNeuralDAG.kappa2 F (SPNeuralDAG.seriesFlat ((w1, x) :: (w2, x) :: tl)) =
      SPNeuralDAG.kappa2 F (SPNeuralDAG.seriesFlat ((F.add w1 w2, x) :: tl)) := by
  have hcs := clone_split_cumulant_invariance F w1 w2 x tl
  exact ⟨hcs.2.2.2.1, hcs.2.2.2.2.2.2, hcs.2.2.2.1, hcs.2.2.2.2.2.1⟩

-- ==========================================================================
-- Part 4: Constructive Rational (-1, 0, +1) Directed Neural DAG Witness Triple
-- ==========================================================================

/-- Rational weighted entry `(num/den, k)` for a directed neural DAG layer or branch. -/
def dagWeightedEntryQ (num : Int) (den : Nat) (hd : 0 < den) (k : Nat) : qField.R × qField.R :=
  (QRat.mk num den hd, QRat.mk (Int.ofNat k) 1 (by omega))

/-- Directed Neural DAG 1 (Serial Bottleneck Chain: 5 layers with shares `[1/2, 1/8, 1/8, 1/8, 1/8]`,
    log-depths `[1, 3, 3, 3, 3]`; matched `r=2` gain `= 1`, matched `kappa1 = 2`). -/
def dagSeriesBottleneckQ : SPNeuralDAG qField :=
  SPNeuralDAG.seriesFlat [
    dagWeightedEntryQ 1 2 (by omega) 1,
    dagWeightedEntryQ 1 8 (by omega) 3,
    dagWeightedEntryQ 1 8 (by omega) 3,
    dagWeightedEntryQ 1 8 (by omega) 3,
    dagWeightedEntryQ 1 8 (by omega) 3 ]

/-- Directed Neural DAG 2 (Balanced Uniform 4-Layer Chain: shares `[1/4, 1/4, 1/4, 1/4]`,
    log-depths `[2, 2, 2, 2]`; matched `r=2` gain `= 1`, matched `kappa1 = 2`). -/
def dagBalancedChainQ : SPNeuralDAG qField :=
  SPNeuralDAG.seriesFlat [
    dagWeightedEntryQ 1 4 (by omega) 2,
    dagWeightedEntryQ 1 4 (by omega) 2,
    dagWeightedEntryQ 1 4 (by omega) 2,
    dagWeightedEntryQ 1 4 (by omega) 2 ]

/-- Directed Neural DAG 3 (Parallel Skip/Multi-Head Superposition: 2 branches with equal
    weight `1/2` and unequal log-depths `[1, 3]`; matched `r=2` gain `= 1`, `kappa1 = 2`). -/
def dagResidualSkipQ : SPNeuralDAG qField :=
  SPNeuralDAG.parallelComp
    (QRat.mk 1 2 (by omega)) (SPNeuralDAG.leaf (QRat.mk 1 1 (by omega)))
    (QRat.mk 1 2 (by omega)) (SPNeuralDAG.leaf (QRat.mk 3 1 (by omega)))

/-- Explicit structurally-acyclic `FiniteDAG` (`src < dst`) realization of the 5-layer serial
    bottleneck graph (6 nodes `0 -> 1 -> 2 -> 3 -> 4 -> 5`). -/
def finiteDagSeriesWitnessQ : FiniteDAG qField where
  numNodes := 6
  edges := [
    ⟨0, 1, by omega, by omega, QRat.mk 1 2 (by omega), QRat.mk 1 1 (by omega)⟩,
    ⟨1, 2, by omega, by omega, QRat.mk 1 8 (by omega), QRat.mk 3 1 (by omega)⟩,
    ⟨2, 3, by omega, by omega, QRat.mk 1 8 (by omega), QRat.mk 3 1 (by omega)⟩,
    ⟨3, 4, by omega, by omega, QRat.mk 1 8 (by omega), QRat.mk 3 1 (by omega)⟩,
    ⟨4, 5, by omega, by omega, QRat.mk 1 8 (by omega), QRat.mk 3 1 (by omega)⟩ ]

/-- Explicit structurally-acyclic `FiniteDAG` realization of the parallel skip graph
    (4 nodes: `0 -> 3` short skip branch and `1 -> 3` deep branch). -/
def finiteDagSkipWitnessQ : FiniteDAG qField where
  numNodes := 4
  edges := [
    ⟨0, 3, by omega, by omega, QRat.mk 1 2 (by omega), QRat.mk 1 1 (by omega)⟩,
    ⟨1, 3, by omega, by omega, QRat.mk 1 2 (by omega), QRat.mk 3 1 (by omega)⟩ ]

/-- Exact Rational `(-1, 0, +1)` Directed Neural DAG Separation Theorem:
    All three DAGs (`dagSeriesBottleneckQ`, `dagBalancedChainQ`, `dagResidualSkipQ`) match
    identically at `r=2` (`weightSum = 1`) and 1st order (`kappa1 = 2`), yet their exact
    recursive `SPNeuralDAG.kappa2` values separate strictly as `-1 < 0 < +1`. -/
theorem directed_dag_cumulant_triple_witness :
    SPNeuralDAG.kappa1 qField dagSeriesBottleneckQ = qField.ofNat 2 ∧
    SPNeuralDAG.kappa1 qField dagBalancedChainQ = qField.ofNat 2 ∧
    SPNeuralDAG.kappa1 qField dagResidualSkipQ = qField.ofNat 2 ∧
    SPNeuralDAG.kappa2 qField dagSeriesBottleneckQ = qField.neg qField.one ∧
    SPNeuralDAG.kappa2 qField dagBalancedChainQ = qField.zero ∧
    SPNeuralDAG.kappa2 qField dagResidualSkipQ = qField.one ∧
    qField.lt (SPNeuralDAG.kappa2 qField dagSeriesBottleneckQ)
              (SPNeuralDAG.kappa2 qField dagBalancedChainQ) ∧
    qField.lt (SPNeuralDAG.kappa2 qField dagBalancedChainQ)
              (SPNeuralDAG.kappa2 qField dagResidualSkipQ) ∧
    seriesKappa2 qField (finiteDagSeriesWitnessQ.edgeDist qField) = qField.neg qField.one ∧
    parallelKappa2 qField (finiteDagSkipWitnessQ.edgeDist qField) = qField.one := by
  let dSer : List (qField.R × qField.R) :=
    [ dagWeightedEntryQ 1 2 (by omega) 1,
      dagWeightedEntryQ 1 8 (by omega) 3,
      dagWeightedEntryQ 1 8 (by omega) 3,
      dagWeightedEntryQ 1 8 (by omega) 3,
      dagWeightedEntryQ 1 8 (by omega) 3 ]
  let dBal : List (qField.R × qField.R) :=
    [ dagWeightedEntryQ 1 4 (by omega) 2,
      dagWeightedEntryQ 1 4 (by omega) 2,
      dagWeightedEntryQ 1 4 (by omega) 2,
      dagWeightedEntryQ 1 4 (by omega) 2 ]
  let dPar : List (qField.R × qField.R) :=
    [ dagWeightedEntryQ 1 2 (by omega) 1,
      dagWeightedEntryQ 1 2 (by omega) 3 ]
  have h1ne : qField.one ≠ qField.zero := qField.ne_zero_of_pos qField.one qField.zero_lt_one
  have hinv1 : qField.inv qField.one = qField.one := qField.inv_one
  have hW_ser : weightSum qField dSer = qField.one := Quot.sound rfl
  have hW_bal : weightSum qField dBal = qField.one := Quot.sound rfl
  have hW_par : weightSum qField dPar = qField.one := Quot.sound rfl
  have hM1_ser : firstMom qField dSer = qField.ofNat 2 := Quot.sound rfl
  have hM1_bal : firstMom qField dBal = qField.ofNat 2 := Quot.sound rfl
  have hM1_par : firstMom qField dPar = qField.ofNat 2 := Quot.sound rfl
  have hM2_ser : secondMom qField dSer = qField.ofNat 5 := Quot.sound rfl
  have hM2_bal : secondMom qField dBal = qField.ofNat 4 := Quot.sound rfl
  have hM2_par : secondMom qField dPar = qField.ofNat 5 := Quot.sound rfl
  have hE_ser : expectation qField dSer = qField.ofNat 2 := by
    unfold expectation; rw [hM1_ser, hW_ser, hinv1, qField.mul_one]
  have hE_bal : expectation qField dBal = qField.ofNat 2 := by
    unfold expectation; rw [hM1_bal, hW_bal, hinv1, qField.mul_one]
  have hE_par : expectation qField dPar = qField.ofNat 2 := by
    unfold expectation; rw [hM1_par, hW_par, hinv1, qField.mul_one]
  have hS2_ser : secondExpect qField dSer = qField.ofNat 5 := by
    unfold secondExpect; rw [hM2_ser, hW_ser, hinv1, qField.mul_one]
  have hS2_bal : secondExpect qField dBal = qField.ofNat 4 := by
    unfold secondExpect; rw [hM2_bal, hW_bal, hinv1, qField.mul_one]
  have hS2_par : secondExpect qField dPar = qField.ofNat 5 := by
    unfold secondExpect; rw [hM2_par, hW_par, hinv1, qField.mul_one]
  have hW_ser_ne : weightSum qField dSer ≠ qField.zero := by rw [hW_ser]; exact h1ne
  have hW_bal_ne : weightSum qField dBal ≠ qField.zero := by rw [hW_bal]; exact h1ne
  have hW_par_ne : weightSum qField dPar ≠ qField.zero := by rw [hW_par]; exact h1ne
  have hV_ser : variance qField dSer = qField.one := by
    rw [variance_eq_second_minus_sq_mean qField dSer hW_ser_ne, hS2_ser, hE_ser]
    exact Quot.sound rfl
  have hV_bal : variance qField dBal = qField.zero := by
    rw [variance_eq_second_minus_sq_mean qField dBal hW_bal_ne, hS2_bal, hE_bal]
    exact Quot.sound rfl
  have hV_par : variance qField dPar = qField.one := by
    rw [variance_eq_second_minus_sq_mean qField dPar hW_par_ne, hS2_par, hE_par]
    exact Quot.sound rfl
  have hK2_ser : SPNeuralDAG.kappa2 qField dagSeriesBottleneckQ = qField.neg qField.one := by
    change qField.neg (variance qField dSer) = qField.neg qField.one
    rw [hV_ser]
  have hK2_bal : SPNeuralDAG.kappa2 qField dagBalancedChainQ = qField.zero := by
    change qField.neg (variance qField dBal) = qField.zero
    rw [hV_bal, qField.neg_zero]
  have hK2_par : SPNeuralDAG.kappa2 qField dagResidualSkipQ = qField.one := by
    have hpm0 : pairMeanK2 qField (QRat.mk 1 2 (by omega)) qField.zero
                                  (QRat.mk 1 2 (by omega)) qField.zero = qField.zero :=
      Quot.sound rfl
    change qField.add (pairMeanK2 qField (QRat.mk 1 2 (by omega)) qField.zero
                                         (QRat.mk 1 2 (by omega)) qField.zero)
                      (variance qField dPar) = qField.one
    rw [hpm0, qField.zero_add, hV_par]
  refine ⟨hE_ser, hE_bal, hE_par, hK2_ser, hK2_bal, hK2_par, ?_, ?_, ?_, ?_⟩
  · rw [hK2_ser, hK2_bal]
    exact qField.neg_lt_zero_of_pos qField.one qField.zero_lt_one
  · rw [hK2_bal, hK2_par]
    exact qField.zero_lt_one
  · unfold seriesKappa2
    change qField.neg (variance qField dSer) = qField.neg qField.one
    rw [hV_ser]
  · unfold parallelKappa2
    change variance qField dPar = qField.one
    exact hV_par

end TransverseDAG
