-- SPDX-License-Identifier: Apache-2.0
-- PolymerLean Module 1: Nonergodic Belief Simplex, Block-Diagonal Bayesian
-- Invariance, Coordinate-to-Forecast Reparametrization (r = w - c), Law of
-- Total Variance, Parallel-Branch Cumulant Positivity, and Rational Witnesses.
import PolymerLean.FieldQ

namespace PolymerLean

-- ==========================================================================
-- Part 1: Probability Simplex & Stochastic Operators over Field F
-- ==========================================================================

/-- A vector `p : Fin n → F.R` lies on the probability simplex over `F`. -/
def IsSimplex (F : OrderedCharZeroField) (n : Nat) (p : Fin n → F.R) : Prop :=
  (∀ i : Fin n, F.le F.zero (p i)) ∧ finSum F n p = F.one

/-- A transition matrix `T : Fin n → Fin n → F.R` is row-stochastic. -/
def IsRowStochastic (F : OrderedCharZeroField) (n : Nat) (T : Fin n → Fin n → F.R) : Prop :=
  (∀ i j : Fin n, F.le F.zero (T i j)) ∧ (∀ i : Fin n, finSum F n (fun j => T i j) = F.one)

/-- A token-conditioned transition matrix `T` is nonnegatively substochastic. -/
def IsSubstochastic (F : OrderedCharZeroField) (n : Nat) (T : Fin n → Fin n → F.R) : Prop :=
  ∀ i j : Fin n, F.le F.zero (T i j)

/-- Row-vector pushforward `(p T)_j = sum_i p_i T_{i,j}`. -/
def stochasticStep (F : OrderedCharZeroField) (n : Nat) (T : Fin n → Fin n → F.R)
    (p : Fin n → F.R) (j : Fin n) : F.R :=
  finSum F n (fun i => F.mul (p i) (T i j))

theorem stochasticStep_nonneg (F : OrderedCharZeroField) (n : Nat)
    (T : Fin n → Fin n → F.R) (p : Fin n → F.R)
    (hp : ∀ i, F.le F.zero (p i)) (hT : IsSubstochastic F n T) (j : Fin n) :
    F.le F.zero (stochasticStep F n T p j) :=
  finSum_nonneg F n _ (fun i => F.mul_nonneg (p i) (T i j) (hp i) (hT i j))

theorem stochasticStep_preserves_simplex (F : OrderedCharZeroField) (n : Nat)
    (T : Fin n → Fin n → F.R) (p : Fin n → F.R)
    (hp : IsSimplex F n p) (hT : IsRowStochastic F n T) :
    IsSimplex F n (stochasticStep F n T p) := by
  constructor
  · intro j
    exact stochasticStep_nonneg F n T p hp.1 hT.1 j
  · unfold stochasticStep
    rw [finSum_swap]
    have hrow : finSum F n (fun i => finSum F n (fun j => F.mul (p i) (T i j))) = finSum F n p := by
      apply finSum_congr
      intro i
      rw [finSum_mul_left, hT.2 i, F.mul_one]
    rw [hrow, hp.2]

-- ==========================================================================
-- Part 2: Nonergodic Block-Diagonal Direct-Sum Belief Invariance
-- ==========================================================================

/-- Within-block emission probability `p_k = sum_j (eta_k T_k)_j`. -/
def blockEmissionProb (F : OrderedCharZeroField) (m : Nat)
    (Tk : Fin m → Fin m → F.R) (etak : Fin m → F.R) : F.R :=
  finSum F m (fun j => stochasticStep F m Tk etak j)

/-- Total mixture emission probability `Z = sum_k w_k p_k`. -/
def blockTotalProb (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) : F.R :=
  finSum F K (fun k => F.mul (w k) (blockEmissionProb F m (T k) (eta k)))

/-- Unnormalized block-diagonal joint transition step `(w oplus eta) -> (w_k * (eta_k T_k))`. -/
def blockJointStep (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (k : Fin K) (j : Fin m) : F.R :=
  stochasticStep F m (T k) (fun i => F.mul (w k) (eta k i)) j

/-- Normalized Bayesian posterior component weights `w'_k = w_k p_k / Z`. -/
def blockPosteriorWeight (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (k : Fin K) : F.R :=
  F.div (F.mul (w k) (blockEmissionProb F m (T k) (eta k))) (blockTotalProb F K m T w eta)

/-- Normalized within-block Bayesian posterior belief `eta'_k = (eta_k T_k) / p_k`. -/
def blockPosteriorWithin (F : OrderedCharZeroField) (m : Nat)
    (Tk : Fin m → Fin m → F.R) (etak : Fin m → F.R) (j : Fin m) : F.R :=
  F.div (stochasticStep F m Tk etak j) (blockEmissionProb F m Tk etak)

/-- Global normalized Bayesian posterior state `(blockJointStep k j) / Z`. -/
def blockJointBayesUpdate (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (k : Fin K) (j : Fin m) : F.R :=
  F.div (blockJointStep F K m T w eta k j) (blockTotalProb F K m T w eta)

/-- Zero cross-block leakage: block `k`'s unnormalized posterior state depends
    exclusively on `(w_k, eta_k, T_k)` and factors as `w_k * (eta_k T_k)`. -/
theorem blockDiag_zero_cross_leakage (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (k : Fin K) (j : Fin m) :
    blockJointStep F K m T w eta k j = F.mul (w k) (stochasticStep F m (T k) (eta k) j) := by
  unfold blockJointStep stochasticStep
  rw [← finSum_mul_left]
  exact finSum_congr F m _ _ (fun i => F.mul_assoc (w k) (eta k i) (T k i j))

/-- Nonergodic simplex face invariance: any component initialized with weight
    `w_k = 0` remains identically `0` in both component weight and joint state. -/
theorem blockDiag_face_invariance (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (k : Fin K) (hw0 : w k = F.zero) :
    blockPosteriorWeight F K m T w eta k = F.zero ∧
      (∀ j : Fin m, blockJointBayesUpdate F K m T w eta k j = F.zero) := by
  constructor
  · unfold blockPosteriorWeight
    rw [hw0, F.zero_mul, F.zero_div]
  · intro j
    unfold blockJointBayesUpdate
    rw [blockDiag_zero_cross_leakage, hw0, F.zero_mul, F.zero_div]

theorem blockEmissionProb_nonneg (F : OrderedCharZeroField) (m : Nat)
    (Tk : Fin m → Fin m → F.R) (etak : Fin m → F.R)
    (heta : ∀ i, F.le F.zero (etak i)) (hT : IsSubstochastic F m Tk) :
    F.le F.zero (blockEmissionProb F m Tk etak) :=
  finSum_nonneg F m _ (fun j => stochasticStep_nonneg F m Tk etak heta hT j)

/-- Main Theorem 1.1 (`blockDiag_belief_invariance`):
    Under any block-diagonal substochastic emission operator with positive total
    emission probability `Z > 0`:
    (1) Posterior component weights `w'_k = w_k p_k / Z` form a probability simplex;
    (2) Every component with `p_k > 0` has a valid normalized within-block simplex `eta'_k`;
    (3) Global Bayes update factors identically as `w'_k * eta'_k(j)` with zero cross-block leakage;
    (4) Total joint posterior mass equals `1`. -/
theorem blockDiag_belief_invariance (F : OrderedCharZeroField) (K m : Nat)
    (T : Fin K → Fin m → Fin m → F.R) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R)
    (hw : IsSimplex F K w)
    (heta : ∀ k, IsSimplex F m (eta k))
    (hT : ∀ k, IsSubstochastic F m (T k))
    (hZ : F.lt F.zero (blockTotalProb F K m T w eta)) :
    IsSimplex F K (blockPosteriorWeight F K m T w eta) ∧
    (∀ k, F.lt F.zero (blockEmissionProb F m (T k) (eta k)) →
      IsSimplex F m (blockPosteriorWithin F m (T k) (eta k))) ∧
    (∀ k j, F.lt F.zero (blockEmissionProb F m (T k) (eta k)) →
      blockJointBayesUpdate F K m T w eta k j =
        F.mul (blockPosteriorWeight F K m T w eta k)
              (blockPosteriorWithin F m (T k) (eta k) j)) ∧
    finSum F K (fun k => finSum F m (fun j => blockJointBayesUpdate F K m T w eta k j)) = F.one := by
  have hZne : blockTotalProb F K m T w eta ≠ F.zero :=
    F.ne_zero_of_lt_pos _ hZ
  refine ⟨?_, ?_, ?_, ?_⟩
  · constructor
    · intro k
      unfold blockPosteriorWeight
      exact F.div_nonneg _ _
        (F.mul_nonneg (w k) _ (hw.1 k) (blockEmissionProb_nonneg F m (T k) (eta k) (heta k).1 (hT k)))
        hZ
    · unfold blockPosteriorWeight OrderedCharZeroField.div
      rw [finSum_mul_right]
      exact F.mul_inv_cancel (blockTotalProb F K m T w eta) hZne
  · intro k hpk
    have hpk_ne := F.ne_zero_of_lt_pos _ hpk
    constructor
    · intro j
      unfold blockPosteriorWithin
      exact F.div_nonneg _ _ (stochasticStep_nonneg F m (T k) (eta k) (heta k).1 (hT k) j) hpk
    · unfold blockPosteriorWithin OrderedCharZeroField.div
      rw [finSum_mul_right]
      exact F.mul_inv_cancel (blockEmissionProb F m (T k) (eta k)) hpk_ne
  · intro k j hpk
    have hpk_ne := F.ne_zero_of_lt_pos _ hpk
    unfold blockJointBayesUpdate blockPosteriorWeight blockPosteriorWithin
    rw [blockDiag_zero_cross_leakage, F.div_mul_div _ _ _ _ hZne hpk_ne]
    unfold OrderedCharZeroField.div
    rw [F.inv_mul_distrib (blockTotalProb F K m T w eta) (blockEmissionProb F m (T k) (eta k)) hZne hpk_ne]
    rw [F.mul_assoc (w k) (blockEmissionProb F m (T k) (eta k)) (stochasticStep F m (T k) (eta k) j),
        F.mul_comm (blockEmissionProb F m (T k) (eta k)) (stochasticStep F m (T k) (eta k) j),
        ← F.mul_assoc (w k) (stochasticStep F m (T k) (eta k) j) (blockEmissionProb F m (T k) (eta k))]
    rw [F.mul_assoc (F.mul (w k) (stochasticStep F m (T k) (eta k) j)),
        ← F.mul_assoc (blockEmissionProb F m (T k) (eta k)) (F.inv (blockTotalProb F K m T w eta)),
        F.mul_comm (blockEmissionProb F m (T k) (eta k)) (F.inv (blockTotalProb F K m T w eta)),
        F.mul_assoc (F.inv (blockTotalProb F K m T w eta)),
        F.mul_inv_cancel _ hpk_ne, F.mul_one]
  · have hinner : ∀ k : Fin K,
        finSum F m (fun j => blockJointBayesUpdate F K m T w eta k j) =
          blockPosteriorWeight F K m T w eta k := by
      intro k
      unfold blockJointBayesUpdate blockPosteriorWeight OrderedCharZeroField.div
      rw [finSum_congr F m _ (fun j => F.mul (F.mul (w k) (stochasticStep F m (T k) (eta k) j))
            (F.inv (blockTotalProb F K m T w eta)))
            (fun j => congrArg (fun x => F.mul x (F.inv (blockTotalProb F K m T w eta)))
              (blockDiag_zero_cross_leakage F K m T w eta k j))]
      rw [finSum_mul_right, finSum_mul_left]
      rfl
    rw [finSum_congr F K _ _ hinner]
    unfold blockPosteriorWeight OrderedCharZeroField.div
    rw [finSum_mul_right]
    exact F.mul_inv_cancel (blockTotalProb F K m T w eta) hZne

-- ==========================================================================
-- Part 3: Weighted Moments, `r = w - c` Reparametrization, & Total Variance
-- ==========================================================================

def weightedMean (F : OrderedCharZeroField) (n : Nat) (p f : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (p i) (f i))

def weightedCov (F : OrderedCharZeroField) (n : Nat) (p f g : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (p i) (F.mul (F.sub (f i) (weightedMean F n p f))
                                          (F.sub (g i) (weightedMean F n p g))))

def weightedVar (F : OrderedCharZeroField) (n : Nat) (p f : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (p i) (F.sq (F.sub (f i) (weightedMean F n p f))))

theorem weightedMean_const (F : OrderedCharZeroField) (n : Nat) (p : Fin n → F.R)
    (hp : IsSimplex F n p) (c : F.R) :
    weightedMean F n p (fun _ => c) = c := by
  unfold weightedMean
  rw [finSum_mul_right, hp.2, F.one_mul]

theorem weightedMean_sub (F : OrderedCharZeroField) (n : Nat) (p f g : Fin n → F.R) :
    weightedMean F n p (fun i => F.sub (f i) (g i)) =
      F.sub (weightedMean F n p f) (weightedMean F n p g) := by
  unfold weightedMean
  rw [← finSum_sub]
  exact finSum_congr F n _ _ (fun i => F.mul_sub (p i) (f i) (g i))

theorem weightedVar_nonneg (F : OrderedCharZeroField) (n : Nat) (p f : Fin n → F.R)
    (hp : ∀ i, F.le F.zero (p i)) :
    F.le F.zero (weightedVar F n p f) :=
  finSum_nonneg F n _ (fun i => F.mul_nonneg (p i) _ (hp i) (F.sq_nonneg _))

theorem weightedVar_const_zero (F : OrderedCharZeroField) (n : Nat) (p : Fin n → F.R)
    (hp : IsSimplex F n p) (c : F.R) :
    weightedVar F n p (fun _ => c) = F.zero := by
  unfold weightedVar
  rw [weightedMean_const F n p hp c]
  exact finSum_eq_zero_of_all_zero F n _ (fun i => by
    rw [F.sub_self]
    unfold OrderedCharZeroField.sq
    rw [F.mul_zero, F.mul_zero])

theorem weightedVar_eq_second_moment_sub_sq_mean (F : OrderedCharZeroField) (n : Nat)
    (p f : Fin n → F.R) (hp : IsSimplex F n p) :
    weightedVar F n p f =
      F.sub (finSum F n (fun i => F.mul (p i) (F.sq (f i))))
            (F.sq (weightedMean F n p f)) := by
  unfold weightedVar
  have hexp : ∀ i : Fin n,
      F.mul (p i) (F.sq (F.sub (f i) (weightedMean F n p f))) =
      F.add (F.sub (F.mul (p i) (F.sq (f i)))
                   (F.mul (F.mul (F.ofNat 2) (weightedMean F n p f)) (F.mul (p i) (f i))))
            (F.mul (p i) (F.sq (weightedMean F n p f))) := by
    intro i
    rw [F.sq_sub, F.left_distrib, F.mul_sub]
    have hmid : F.mul (p i) (F.mul (F.ofNat 2) (F.mul (f i) (weightedMean F n p f))) =
                F.mul (F.mul (F.ofNat 2) (weightedMean F n p f)) (F.mul (p i) (f i)) := by
      rw [← F.mul_assoc (p i) (F.ofNat 2), F.mul_comm (p i) (F.ofNat 2), F.mul_assoc (F.ofNat 2),
          ← F.mul_assoc (p i) (f i) (weightedMean F n p f),
          F.mul_comm (F.mul (p i) (f i)) (weightedMean F n p f),
          ← F.mul_assoc (F.ofNat 2)]
    rw [hmid]
  rw [finSum_congr F n _ _ hexp, finSum_add, finSum_sub, finSum_mul_left, finSum_mul_right, hp.2, F.one_mul]
  change F.add (F.sub (finSum F n (fun i => F.mul (p i) (F.sq (f i))))
                      (F.mul (F.mul (F.ofNat 2) (weightedMean F n p f)) (weightedMean F n p f)))
               (F.sq (weightedMean F n p f)) = _
  rw [F.mul_assoc]
  change F.add (F.sub (finSum F n (fun i => F.mul (p i) (F.sq (f i))))
                      (F.mul (F.ofNat 2) (F.sq (weightedMean F n p f))))
               (F.sq (weightedMean F n p f)) = _
  rw [F.two_mul_eq_add (F.sq (weightedMean F n p f))]
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.add_assoc, F.add_assoc, F.neg_add, F.add_zero]

/-- Coordinate-to-forecast linear reparametrization `r = w - c`: exact mean shift. -/
theorem reparam_r_eq_w_sub_c_mean (F : OrderedCharZeroField) (n : Nat) (p w c : Fin n → F.R) :
    weightedMean F n p (fun i => F.sub (w i) (c i)) =
      F.sub (weightedMean F n p w) (weightedMean F n p c) :=
  weightedMean_sub F n p w c

/-- Coordinate-to-forecast linear reparametrization `r = w - c`: exact variance
    identity `Var(w - c) = Var(w) + Var(c) - 2 Cov(w, c)`. -/
theorem reparam_r_eq_w_sub_c_var (F : OrderedCharZeroField) (n : Nat) (p w c : Fin n → F.R) :
    weightedVar F n p (fun i => F.sub (w i) (c i)) =
      F.sub (F.add (weightedVar F n p w) (weightedVar F n p c))
            (F.mul (F.ofNat 2) (weightedCov F n p w c)) := by
  unfold weightedVar weightedCov
  rw [reparam_r_eq_w_sub_c_mean]
  have hdev : ∀ i : Fin n,
      F.sub (F.sub (w i) (c i)) (F.sub (weightedMean F n p w) (weightedMean F n p c)) =
      F.sub (F.sub (w i) (weightedMean F n p w)) (F.sub (c i) (weightedMean F n p c)) := by
    intro i
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.neg_neg, F.neg_add_distrib, F.neg_neg]
    rw [F.add_assoc, ← F.add_assoc (F.neg (c i)) (F.neg (weightedMean F n p w)),
        F.add_comm (F.neg (c i)) (F.neg (weightedMean F n p w)),
        F.add_assoc (F.neg (weightedMean F n p w)), ← F.add_assoc]
  rw [finSum_congr F n _ (fun i => F.mul (p i) (F.sq (F.sub (F.sub (w i) (weightedMean F n p w))
                                                            (F.sub (c i) (weightedMean F n p c)))))
        (fun i => congrArg (fun x => F.mul (p i) (F.sq x)) (hdev i))]
  have hexp : ∀ i : Fin n,
      F.mul (p i) (F.sq (F.sub (F.sub (w i) (weightedMean F n p w))
                               (F.sub (c i) (weightedMean F n p c)))) =
      F.add (F.sub (F.mul (p i) (F.sq (F.sub (w i) (weightedMean F n p w))))
                   (F.mul (F.ofNat 2) (F.mul (p i) (F.mul (F.sub (w i) (weightedMean F n p w))
                                                          (F.sub (c i) (weightedMean F n p c))))))
            (F.mul (p i) (F.sq (F.sub (c i) (weightedMean F n p c)))) := by
    intro i
    rw [F.sq_sub, F.left_distrib, F.mul_sub]
    have h2 : F.mul (p i) (F.mul (F.ofNat 2) (F.mul (F.sub (w i) (weightedMean F n p w))
                                                    (F.sub (c i) (weightedMean F n p c)))) =
              F.mul (F.ofNat 2) (F.mul (p i) (F.mul (F.sub (w i) (weightedMean F n p w))
                                                    (F.sub (c i) (weightedMean F n p c)))) := by
      rw [← F.mul_assoc, F.mul_comm (p i) (F.ofNat 2), F.mul_assoc]
    rw [h2]
  rw [finSum_congr F n _ _ hexp, finSum_add, finSum_sub, finSum_mul_left]
  unfold OrderedCharZeroField.sub
  rw [F.add_assoc, F.add_comm (F.neg _), ← F.add_assoc]

/-- Within any fixed-width stratum (`w_i = W`), `r = W - c` preserves variance identically. -/
theorem reparam_const_width_var_eq (F : OrderedCharZeroField) (n : Nat) (p c : Fin n → F.R)
    (hp : IsSimplex F n p) (W : F.R) :
    weightedVar F n p (fun i => F.sub W (c i)) = weightedVar F n p c := by
  rw [reparam_r_eq_w_sub_c_var F n p (fun _ => W) c, weightedVar_const_zero F n p hp W, F.zero_add]
  have hcov : weightedCov F n p (fun _ => W) c = F.zero := by
    unfold weightedCov
    rw [weightedMean_const F n p hp W]
    exact finSum_eq_zero_of_all_zero F n _ (fun i => by rw [F.sub_self, F.zero_mul, F.mul_zero])
  rw [hcov, F.mul_zero, F.sub_zero]

/-- Two-level mixture total mean `mu = sum_k w_k mu_k`. -/
def mixtureTotalMean (F : OrderedCharZeroField) (K m : Nat) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (f : Fin K → Fin m → F.R) : F.R :=
  finSum F K (fun k => F.mul (w k) (weightedMean F m (eta k) (f k)))

/-- Two-level mixture total variance `Var_total = sum_{k,i} w_k eta_{k,i} (f_{k,i} - mu)^2`. -/
def mixtureTotalVar (F : OrderedCharZeroField) (K m : Nat) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (f : Fin K → Fin m → F.R) : F.R :=
  finSum F K (fun k => F.mul (w k)
    (finSum F m (fun i => F.mul (eta k i) (F.sq (F.sub (f k i) (mixtureTotalMean F K m w eta f))))))

/-- Between-component variance `Var_between = sum_k w_k (mu_k - mu)^2`. -/
def mixtureBetweenVar (F : OrderedCharZeroField) (K m : Nat) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (f : Fin K → Fin m → F.R) : F.R :=
  weightedVar F K w (fun k => weightedMean F m (eta k) (f k))

/-- Expected within-component variance `Var_within = sum_k w_k Var_{eta_k}(f_k)`. -/
def mixtureWithinVar (F : OrderedCharZeroField) (K m : Nat) (w : Fin K → F.R)
    (eta : Fin K → Fin m → F.R) (f : Fin K → Fin m → F.R) : F.R :=
  finSum F K (fun k => F.mul (w k) (weightedVar F m (eta k) (f k)))

/-- Main Theorem 1.2 (`law_of_total_variance`):
    Exact Law of Total Variance over any `OrderedCharZeroField`:
    `Var_total(f) = Var_between(f) + Var_within(f)`. -/
theorem law_of_total_variance (F : OrderedCharZeroField) (K m : Nat)
    (w : Fin K → F.R) (eta : Fin K → Fin m → F.R) (f : Fin K → Fin m → F.R)
    (heta : ∀ k, IsSimplex F m (eta k)) :
    mixtureTotalVar F K m w eta f =
      F.add (mixtureBetweenVar F K m w eta f) (mixtureWithinVar F K m w eta f) := by
  unfold mixtureTotalVar mixtureBetweenVar mixtureWithinVar
  have hmean_eq : weightedMean F K w (fun k => weightedMean F m (eta k) (f k)) =
                  mixtureTotalMean F K m w eta f := rfl
  unfold weightedVar
  rw [hmean_eq, ← finSum_add]
  apply finSum_congr
  intro k
  rw [← F.left_distrib]
  apply congrArg (F.mul (w k))
  have hshift : ∀ i : Fin m,
      F.sub (f k i) (mixtureTotalMean F K m w eta f) =
      F.add (F.sub (f k i) (weightedMean F m (eta k) (f k)))
            (F.sub (weightedMean F m (eta k) (f k)) (mixtureTotalMean F K m w eta f)) := by
    intro i
    unfold OrderedCharZeroField.sub
    rw [F.add_assoc, ← F.add_assoc (F.neg (weightedMean F m (eta k) (f k))) (weightedMean F m (eta k) (f k)),
        F.neg_add, F.zero_add]
  have hcross : finSum F m (fun i => F.mul (eta k i) (F.sub (f k i) (weightedMean F m (eta k) (f k)))) = F.zero := by
    rw [finSum_congr F m _ (fun i => F.sub (F.mul (eta k i) (f k i)) (F.mul (eta k i) (weightedMean F m (eta k) (f k))))
          (fun i => F.mul_sub (eta k i) (f k i) (weightedMean F m (eta k) (f k))),
        finSum_sub, finSum_mul_right, (heta k).2, F.one_mul]
    exact F.sub_self (weightedMean F m (eta k) (f k))
  have hexp : ∀ i : Fin m,
      F.mul (eta k i) (F.sq (F.sub (f k i) (mixtureTotalMean F K m w eta f))) =
      F.add (F.add (F.mul (eta k i) (F.sq (F.sub (f k i) (weightedMean F m (eta k) (f k)))))
                   (F.mul (F.mul (F.ofNat 2) (F.sub (weightedMean F m (eta k) (f k)) (mixtureTotalMean F K m w eta f)))
                          (F.mul (eta k i) (F.sub (f k i) (weightedMean F m (eta k) (f k))))))
            (F.mul (eta k i) (F.sq (F.sub (weightedMean F m (eta k) (f k)) (mixtureTotalMean F K m w eta f)))) := by
    intro i
    rw [hshift i, F.sq_add, F.left_distrib, F.left_distrib]
    have hm2 : F.mul (eta k i) (F.mul (F.ofNat 2) (F.mul (F.sub (f k i) (weightedMean F m (eta k) (f k)))
                 (F.sub (weightedMean F m (eta k) (f k)) (mixtureTotalMean F K m w eta f)))) =
               F.mul (F.mul (F.ofNat 2) (F.sub (weightedMean F m (eta k) (f k)) (mixtureTotalMean F K m w eta f)))
                 (F.mul (eta k i) (F.sub (f k i) (weightedMean F m (eta k) (f k)))) := by
      rw [← F.mul_assoc (eta k i) (F.ofNat 2), F.mul_comm (eta k i) (F.ofNat 2), F.mul_assoc (F.ofNat 2),
          ← F.mul_assoc (eta k i), F.mul_comm (F.mul (eta k i) (F.sub (f k i) (weightedMean F m (eta k) (f k)))),
          ← F.mul_assoc (F.ofNat 2)]
    rw [hm2]
  rw [finSum_congr F m _ _ hexp, finSum_add, finSum_add, finSum_mul_left, hcross, F.mul_zero,
      F.add_zero, finSum_mul_right, (heta k).2, F.one_mul, F.add_comm]

/-- Exact variance redistribution under regrouping (e.g. grouping by count `c`
    vs. grouping by remaining `r = w - c`): any increase in between-group
    variance equals the exact reduction in within-group variance. -/
theorem regrouping_variance_redistribution (F : OrderedCharZeroField)
    (K1 m1 K2 m2 : Nat)
    (w1 : Fin K1 → F.R) (eta1 : Fin K1 → Fin m1 → F.R) (f1 : Fin K1 → Fin m1 → F.R)
    (w2 : Fin K2 → F.R) (eta2 : Fin K2 → Fin m2 → F.R) (f2 : Fin K2 → Fin m2 → F.R)
    (heta1 : ∀ k, IsSimplex F m1 (eta1 k))
    (heta2 : ∀ k, IsSimplex F m2 (eta2 k))
    (htot : mixtureTotalVar F K1 m1 w1 eta1 f1 = mixtureTotalVar F K2 m2 w2 eta2 f2) :
    F.sub (mixtureBetweenVar F K2 m2 w2 eta2 f2) (mixtureBetweenVar F K1 m1 w1 eta1 f1) =
      F.sub (mixtureWithinVar F K1 m1 w1 eta1 f1) (mixtureWithinVar F K2 m2 w2 eta2 f2) := by
  rw [law_of_total_variance F K1 m1 w1 eta1 f1 heta1,
      law_of_total_variance F K2 m2 w2 eta2 f2 heta2] at htot
  apply F.eq_of_sub_eq_zero
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.neg_neg]
  have h1 : F.add (F.add (mixtureBetweenVar F K2 m2 w2 eta2 f2) (F.neg (mixtureBetweenVar F K1 m1 w1 eta1 f1)))
                  (F.add (F.neg (mixtureWithinVar F K1 m1 w1 eta1 f1)) (mixtureWithinVar F K2 m2 w2 eta2 f2)) =
            F.add (F.add (mixtureBetweenVar F K2 m2 w2 eta2 f2) (mixtureWithinVar F K2 m2 w2 eta2 f2))
                  (F.neg (F.add (mixtureBetweenVar F K1 m1 w1 eta1 f1) (mixtureWithinVar F K1 m1 w1 eta1 f1))) := by
    rw [F.neg_add_distrib]
    rw [F.add_assoc, ← F.add_assoc (F.neg (mixtureBetweenVar F K1 m1 w1 eta1 f1)),
        F.add_comm (F.add (F.neg (mixtureBetweenVar F K1 m1 w1 eta1 f1)) (F.neg (mixtureWithinVar F K1 m1 w1 eta1 f1)))
                   (mixtureWithinVar F K2 m2 w2 eta2 f2),
        ← F.add_assoc]
  rw [h1, ← htot, F.add_neg]

-- ==========================================================================
-- Part 4: Nonergodic Parallel-Branch Cumulant Positivity (`kappa2 >= 0`)
-- ==========================================================================

/-- Second cumulant (variance) of component emission probabilities across parallel
    nonergodic direct-sum branches: `kappa_2 = sum_k w_k p_k^2 - (sum_k w_k p_k)^2`. -/
def mixtureParallelKappa2 (F : OrderedCharZeroField) (K : Nat)
    (w p : Fin K → F.R) : F.R :=
  F.sub (finSum F K (fun k => F.mul (w k) (F.sq (p k)))) (F.sq (weightedMean F K w p))

/-- Main Theorem 1.3 (`mixture_parallel_kappa2_nonneg`):
    Nonergodic direct-sum branch mixtures obey exact parallel-branch cumulant
    positivity `kappa_2 >= 0`. -/
theorem mixture_parallel_kappa2_nonneg (F : OrderedCharZeroField) (K : Nat)
    (w p : Fin K → F.R) (hw : IsSimplex F K w) :
    F.le F.zero (mixtureParallelKappa2 F K w p) := by
  unfold mixtureParallelKappa2
  rw [← weightedVar_eq_second_moment_sub_sq_mean F K w p hw]
  exact weightedVar_nonneg F K w p hw.1

/-- Strict cumulant positivity whenever two positive-weight branches disagree. -/
theorem mixture_parallel_kappa2_pos_of_distinct (F : OrderedCharZeroField) (K : Nat)
    (w p : Fin K → F.R) (hw : IsSimplex F K w) (a b : Fin K)
    (hwa : F.lt F.zero (w a)) (hwb : F.lt F.zero (w b)) (hneq : p a ≠ p b) :
    F.lt F.zero (mixtureParallelKappa2 F K w p) := by
  unfold mixtureParallelKappa2
  rw [← weightedVar_eq_second_moment_sub_sq_mean F K w p hw]
  unfold weightedVar
  have hnn : ∀ k : Fin K, F.le F.zero (F.mul (w k) (F.sq (F.sub (p k) (weightedMean F K w p)))) :=
    fun k => F.mul_nonneg (w k) _ (hw.1 k) (F.sq_nonneg _)
  cases F.lt_total (p a) (weightedMean F K w p) with
  | inl hlt =>
    have hne : F.sub (p a) (weightedMean F K w p) ≠ F.zero := by
      intro h0
      have heq := F.eq_of_sub_eq_zero _ _ h0
      rw [heq] at hlt
      exact F.lt_irrefl _ hlt
    exact finSum_pos_of_exists_pos F K _ hnn a (F.lt_mul_pos _ _ hwa (F.sq_pos_of_ne_zero _ hne))
  | inr hr =>
    cases hr with
    | inl heqa =>
      have hneb : F.sub (p b) (weightedMean F K w p) ≠ F.zero := by
        intro h0
        have heqb := F.eq_of_sub_eq_zero _ _ h0
        exact hneq (heqa.trans heqb.symm)
      exact finSum_pos_of_exists_pos F K _ hnn b (F.lt_mul_pos _ _ hwb (F.sq_pos_of_ne_zero _ hneb))
    | inr hgt =>
      have hne : F.sub (p a) (weightedMean F K w p) ≠ F.zero := by
        intro h0
        have heq := F.eq_of_sub_eq_zero _ _ h0
        rw [heq] at hgt
        exact F.lt_irrefl _ hgt
      exact finSum_pos_of_exists_pos F K _ hnn a (F.lt_mul_pos _ _ hwa (F.sq_pos_of_ne_zero _ hne))

-- ==========================================================================
-- Part 5: Concrete Rational 2-Width Witness & R5 Cross-Block Leak Control
-- ==========================================================================

def twoWidthPrior : Fin 2 → QRat
  | ⟨0, _⟩ => qMk 1 2 (by decide)
  | ⟨1, _⟩ => qMk 1 2 (by decide)

def twoWidthBlockT : Fin 2 → Fin 1 → Fin 1 → QRat
  | ⟨0, _⟩, _, _ => qMk 1 4 (by decide)
  | ⟨1, _⟩, _, _ => qMk 3 4 (by decide)

def twoWidthWithin : Fin 2 → Fin 1 → QRat :=
  fun _ _ => qOne

def twoWidthPost1 : Fin 2 → QRat :=
  blockPosteriorWeight qField 2 1 twoWidthBlockT twoWidthPrior twoWidthWithin

def twoWidthPost2 : Fin 2 → QRat :=
  blockPosteriorWeight qField 2 1 twoWidthBlockT twoWidthPost1 twoWidthWithin

theorem two_width_bayesian_convergence_witness_q :
    twoWidthPost1 ⟨0, by decide⟩ = qMk 1 4 (by decide) ∧
    twoWidthPost1 ⟨1, by decide⟩ = qMk 3 4 (by decide) ∧
    twoWidthPost2 ⟨0, by decide⟩ = qMk 1 10 (by decide) ∧
    twoWidthPost2 ⟨1, by decide⟩ = qMk 9 10 (by decide) ∧
    qField.lt (twoWidthPrior ⟨1, by decide⟩) (twoWidthPost1 ⟨1, by decide⟩) ∧
    qField.lt (twoWidthPost1 ⟨1, by decide⟩) (twoWidthPost2 ⟨1, by decide⟩) ∧
    qField.lt qZero (mixtureParallelKappa2 qField 2 twoWidthPrior
      (fun k => blockEmissionProb qField 1 (twoWidthBlockT k) (twoWidthWithin k))) := by
  have hZ1 : blockTotalProb qField 2 1 twoWidthBlockT twoWidthPrior twoWidthWithin = qMk 1 2 (by decide) := by
    change qAdd (qAdd qZero (qMul (qMk 1 2 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))))))
                (qMul (qMk 1 2 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 3 4 (by decide)))))) = qMk 1 2 (by decide)
    apply qMk_eq_of_cross
    decide
  have hp1_0 : twoWidthPost1 ⟨0, by decide⟩ = qMk 1 4 (by decide) := by
    unfold twoWidthPost1 blockPosteriorWeight
    rw [hZ1]
    have hinv : qField.inv (qMk 1 2 (by decide)) = qMk 2 1 (by decide) :=
      qInv_mk_pos 1 2 (by decide) (by decide)
    unfold OrderedCharZeroField.div
    rw [hinv]
    change qMul (qMul (qMk 1 2 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))))) (qMk 2 1 (by decide)) =
           qMk 1 4 (by decide)
    apply qMk_eq_of_cross
    decide
  have hp1_1 : twoWidthPost1 ⟨1, by decide⟩ = qMk 3 4 (by decide) := by
    unfold twoWidthPost1 blockPosteriorWeight
    rw [hZ1]
    have hinv : qField.inv (qMk 1 2 (by decide)) = qMk 2 1 (by decide) :=
      qInv_mk_pos 1 2 (by decide) (by decide)
    unfold OrderedCharZeroField.div
    rw [hinv]
    change qMul (qMul (qMk 1 2 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 3 4 (by decide)))))) (qMk 2 1 (by decide)) =
           qMk 3 4 (by decide)
    apply qMk_eq_of_cross
    decide
  have hZ2 : blockTotalProb qField 2 1 twoWidthBlockT twoWidthPost1 twoWidthWithin = qMk 5 8 (by decide) := by
    change qAdd (qAdd qZero (qMul (twoWidthPost1 ⟨0, by decide⟩) (qAdd qZero (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))))))
                (qMul (twoWidthPost1 ⟨1, by decide⟩) (qAdd qZero (qAdd qZero (qMul qOne (qMk 3 4 (by decide)))))) = qMk 5 8 (by decide)
    rw [hp1_0, hp1_1]
    apply qMk_eq_of_cross
    decide
  have hp2_0 : twoWidthPost2 ⟨0, by decide⟩ = qMk 1 10 (by decide) := by
    unfold twoWidthPost2 blockPosteriorWeight
    rw [hZ2, hp1_0]
    have hinv : qField.inv (qMk 5 8 (by decide)) = qMk 8 5 (by decide) :=
      qInv_mk_pos 5 8 (by decide) (by decide)
    unfold OrderedCharZeroField.div
    rw [hinv]
    change qMul (qMul (qMk 1 4 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))))) (qMk 8 5 (by decide)) =
           qMk 1 10 (by decide)
    apply qMk_eq_of_cross
    decide
  have hp2_1 : twoWidthPost2 ⟨1, by decide⟩ = qMk 9 10 (by decide) := by
    unfold twoWidthPost2 blockPosteriorWeight
    rw [hZ2, hp1_1]
    have hinv : qField.inv (qMk 5 8 (by decide)) = qMk 8 5 (by decide) :=
      qInv_mk_pos 5 8 (by decide) (by decide)
    unfold OrderedCharZeroField.div
    rw [hinv]
    change qMul (qMul (qMk 3 4 (by decide)) (qAdd qZero (qAdd qZero (qMul qOne (qMk 3 4 (by decide)))))) (qMk 8 5 (by decide)) =
           qMk 9 10 (by decide)
    apply qMk_eq_of_cross
    decide
  refine ⟨hp1_0, hp1_1, hp2_0, hp2_1, ?_, ?_, ?_⟩
  · rw [hp1_1]
    exact qMk_lt_of_cross 1 3 2 4 (by decide) (by decide) (by decide)
  · rw [hp1_1, hp2_1]
    exact qMk_lt_of_cross 3 9 4 10 (by decide) (by decide) (by decide)
  · have hwS : IsSimplex qField 2 twoWidthPrior := by
      constructor
      · intro i
        cases i with
        | mk v hv =>
          match v, hv with
          | 0, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
          | 1, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
      · change qAdd (qAdd qZero (qMk 1 2 (by decide))) (qMk 1 2 (by decide)) = qOne
        apply qMk_eq_of_cross
        decide
    have hne : blockEmissionProb qField 1 (twoWidthBlockT ⟨0, by decide⟩) (twoWidthWithin ⟨0, by decide⟩) ≠
               blockEmissionProb qField 1 (twoWidthBlockT ⟨1, by decide⟩) (twoWidthWithin ⟨1, by decide⟩) := by
      change qAdd qZero (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))) ≠
             qAdd qZero (qAdd qZero (qMul qOne (qMk 3 4 (by decide))))
      apply qMk_ne_of_cross
      decide
    exact mixture_parallel_kappa2_pos_of_distinct qField 2 twoWidthPrior
      (fun k => blockEmissionProb qField 1 (twoWidthBlockT k) (twoWidthWithin k))
      hwS ⟨0, by decide⟩ ⟨1, by decide⟩
      (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
      (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
      hne

/-- R5 Scientific Negative Control (`R5_S1`):
    A coupled (non-block-diagonal) row-stochastic operator with off-diagonal leak
    `1/4` applied to a face-supported state `(1, 0)` produces strictly positive
    mass `1/4 > 0` in block 2, breaking simplex face invariance. -/
def leakyCoupledOp : Fin 2 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qMk 3 4 (by decide)
  | ⟨0, _⟩, ⟨1, _⟩ => qMk 1 4 (by decide)
  | ⟨1, _⟩, ⟨0, _⟩ => qMk 1 4 (by decide)
  | ⟨1, _⟩, ⟨1, _⟩ => qMk 3 4 (by decide)

def faceBoundaryState : Fin 2 → QRat
  | ⟨0, _⟩ => qOne
  | ⟨1, _⟩ => qZero

theorem cross_block_leak_breaks_face_invariance_witness_q :
    IsRowStochastic qField 2 leakyCoupledOp ∧
    IsSimplex qField 2 faceBoundaryState ∧
    faceBoundaryState ⟨1, by decide⟩ = qZero ∧
    stochasticStep qField 2 leakyCoupledOp faceBoundaryState ⟨1, by decide⟩ = qMk 1 4 (by decide) ∧
    qField.lt qZero (stochasticStep qField 2 leakyCoupledOp faceBoundaryState ⟨1, by decide⟩) := by
  have hstep : stochasticStep qField 2 leakyCoupledOp faceBoundaryState ⟨1, by decide⟩ = qMk 1 4 (by decide) := by
    change qAdd (qAdd qZero (qMul qOne (qMk 1 4 (by decide)))) (qMul qZero (qMk 3 4 (by decide))) = qMk 1 4 (by decide)
    apply qMk_eq_of_cross
    decide
  refine ⟨?_, ?_, rfl, hstep, ?_⟩
  · constructor
    · intro i j
      cases i with
      | mk vi hvi =>
        cases j with
        | mk vj hvj =>
          match vi, hvi, vj, hvj with
          | 0, _, 0, _ => exact Or.inl (qMk_lt_of_cross 0 3 1 4 (by decide) (by decide) (by decide))
          | 0, _, 1, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide))
          | 1, _, 0, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide))
          | 1, _, 1, _ => exact Or.inl (qMk_lt_of_cross 0 3 1 4 (by decide) (by decide) (by decide))
    · intro i
      cases i with
      | mk vi hvi =>
        match vi, hvi with
        | 0, _ =>
          change qAdd (qAdd qZero (qMk 3 4 (by decide))) (qMk 1 4 (by decide)) = qOne
          apply qMk_eq_of_cross
          decide
        | 1, _ =>
          change qAdd (qAdd qZero (qMk 1 4 (by decide))) (qMk 3 4 (by decide)) = qOne
          apply qMk_eq_of_cross
          decide
  · constructor
    · intro i
      cases i with
      | mk vi hvi =>
        match vi, hvi with
        | 0, _ => exact Or.inl qField.zero_lt_one
        | 1, _ => exact Or.inr rfl
    · change qAdd (qAdd qZero qOne) qZero = qOne
      apply qMk_eq_of_cross
      decide
  · rw [hstep]
    exact qMk_lt_of_cross 0 1 1 4 (by decide) (by decide) (by decide)

end PolymerLean
