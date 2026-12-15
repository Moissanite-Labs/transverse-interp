-- SPDX-License-Identifier: MIT
-- Pure-Init Ordered Field, Finite Sums, Inner Products, and Matrix Operators.
-- Zero Mathlib, zero Classical.choice, zero Quot.sound, zero sorry, zero omega.

namespace PortalBraid

/-- Minimal ordered characteristic-0 field interface (satisfied by R and Q). -/
structure OrderedField where
  R : Type
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  inv : R → R
  lt : R → R → Prop
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel : ∀ a, a ≠ zero → mul a (inv a) = one
  zero_lt_one : lt zero one
  lt_irrefl : ∀ a, ¬ lt a a
  lt_trans : ∀ a b c, lt a b → lt b c → lt a c
  lt_add_left : ∀ a b c, lt b c → lt (add a b) (add a c)
  lt_mul_pos : ∀ a b, lt zero a → lt zero b → lt zero (mul a b)
  lt_total : ∀ a b, lt a b ∨ a = b ∨ lt b a

namespace OrderedField

def sub (F : OrderedField) (a b : F.R) : F.R := F.add a (F.neg b)
def le (F : OrderedField) (a b : F.R) : Prop := F.lt a b ∨ a = b
def sq (F : OrderedField) (a : F.R) : F.R := F.mul a a
def two (F : OrderedField) : F.R := F.add F.one F.one
def four (F : OrderedField) : F.R := F.add (F.two) (F.two)

theorem add_zero (F : OrderedField) (a : F.R) : F.add a F.zero = a := by
  rw [F.add_comm, F.zero_add]

theorem neg_add (F : OrderedField) (a : F.R) : F.add (F.neg a) a = F.zero := by
  rw [F.add_comm, F.add_neg]

theorem mul_one (F : OrderedField) (a : F.R) : F.mul a F.one = a := by
  rw [F.mul_comm, F.one_mul]

theorem right_distrib (F : OrderedField) (a b c : F.R) :
    F.mul (F.add a b) c = F.add (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm, F.left_distrib, F.mul_comm c a, F.mul_comm c b]

theorem add_right_cancel (F : OrderedField) (a b c : F.R) (h : F.add a c = F.add b c) : a = b := by
  have h1 := congrArg (fun x => F.add x (F.neg c)) h
  rw [F.add_assoc, F.add_neg, F.add_zero, F.add_assoc, F.add_neg, F.add_zero] at h1
  exact h1

theorem add_left_cancel (F : OrderedField) (a b c : F.R) (h : F.add c a = F.add c b) : a = b := by
  rw [F.add_comm c a, F.add_comm c b] at h
  exact F.add_right_cancel a b c h

theorem mul_zero (F : OrderedField) (a : F.R) : F.mul a F.zero = F.zero := by
  have h : F.add (F.mul a F.zero) (F.mul a F.zero) = F.add F.zero (F.mul a F.zero) := by
    rw [← F.left_distrib, F.zero_add, F.zero_add]
  exact F.add_right_cancel (F.mul a F.zero) F.zero (F.mul a F.zero) h

theorem zero_mul (F : OrderedField) (a : F.R) : F.mul F.zero a = F.zero := by
  rw [F.mul_comm, F.mul_zero]

theorem neg_unique (F : OrderedField) (a b : F.R) (h : F.add a b = F.zero) : b = F.neg a := by
  have h1 : F.add b a = F.add (F.neg a) a := by
    rw [F.add_comm b a, h, F.neg_add]
  exact F.add_right_cancel b (F.neg a) a h1

theorem neg_zero (F : OrderedField) : F.neg F.zero = F.zero :=
  (F.neg_unique F.zero F.zero (F.zero_add F.zero)).symm

theorem neg_neg (F : OrderedField) (a : F.R) : F.neg (F.neg a) = a :=
  (F.neg_unique (F.neg a) a (F.neg_add a)).symm

theorem neg_add_distrib (F : OrderedField) (a b : F.R) :
    F.neg (F.add a b) = F.add (F.neg a) (F.neg b) := by
  apply (F.neg_unique (F.add a b) (F.add (F.neg a) (F.neg b)) ?_).symm
  rw [F.add_assoc, ← F.add_assoc b (F.neg a) (F.neg b), F.add_comm b (F.neg a),
      F.add_assoc (F.neg a) b (F.neg b), F.add_neg, F.add_zero, F.add_neg]

theorem mul_neg (F : OrderedField) (a b : F.R) : F.mul a (F.neg b) = F.neg (F.mul a b) := by
  apply F.neg_unique
  rw [← F.left_distrib, F.add_neg, F.mul_zero]

theorem neg_mul (F : OrderedField) (a b : F.R) : F.mul (F.neg a) b = F.neg (F.mul a b) := by
  rw [F.mul_comm, F.mul_neg, F.mul_comm]

theorem neg_mul_neg (F : OrderedField) (a b : F.R) : F.mul (F.neg a) (F.neg b) = F.mul a b := by
  rw [F.mul_neg, F.neg_mul, F.neg_neg]

theorem sub_self (F : OrderedField) (a : F.R) : F.sub a a = F.zero :=
  F.add_neg a

theorem sub_zero (F : OrderedField) (a : F.R) : F.sub a F.zero = a := by
  unfold sub
  rw [F.neg_zero, F.add_zero]

theorem zero_sub (F : OrderedField) (a : F.R) : F.sub F.zero a = F.neg a := by
  unfold sub
  exact F.zero_add (F.neg a)

theorem sub_eq_zero_iff (F : OrderedField) (a b : F.R) : F.sub a b = F.zero ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (fun x => F.add x b) h
    unfold sub at h1
    rw [F.add_assoc, F.neg_add, F.add_zero, F.zero_add] at h1
    exact h1
  · intro h
    rw [h]
    exact F.sub_self b

theorem inv_mul_cancel (F : OrderedField) (a : F.R) (ha : a ≠ F.zero) :
    F.mul (F.inv a) a = F.one := by
  rw [F.mul_comm]
  exact F.mul_inv_cancel a ha

theorem ne_zero_of_pos (F : OrderedField) (a : F.R) (ha : F.lt F.zero a) : a ≠ F.zero := by
  intro h
  rw [h] at ha
  exact F.lt_irrefl F.zero ha

theorem lt_add_right (F : OrderedField) (a b c : F.R) (h : F.lt a b) :
    F.lt (F.add a c) (F.add b c) := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.lt_add_left c a b h

theorem le_refl (F : OrderedField) (a : F.R) : F.le a a := Or.inr rfl

theorem le_trans (F : OrderedField) (a b c : F.R) (h1 : F.le a b) (h2 : F.le b c) : F.le a c := by
  cases h1 with
  | inl hlt1 =>
    cases h2 with
    | inl hlt2 => exact Or.inl (F.lt_trans a b c hlt1 hlt2)
    | inr heq2 => rw [← heq2]; exact Or.inl hlt1
  | inr heq1 => rw [heq1]; exact h2

theorem le_add_left (F : OrderedField) (a b c : F.R) (h : F.le b c) :
    F.le (F.add a b) (F.add a c) := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_add_left a b c hlt)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem le_add_right (F : OrderedField) (a b c : F.R) (h : F.le a b) :
    F.le (F.add a c) (F.add b c) := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_add_right a b c hlt)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem add_nonneg (F : OrderedField) (a b : F.R) (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.add a b) := by
  have h1 : F.le (F.add F.zero b) (F.add a b) := F.le_add_right F.zero a b ha
  rw [F.zero_add] at h1
  exact F.le_trans F.zero b (F.add a b) hb h1

theorem add_pos_nonneg (F : OrderedField) (a b : F.R) (ha : F.lt F.zero a) (hb : F.le F.zero b) :
    F.lt F.zero (F.add a b) := by
  cases hb with
  | inl hbp =>
    have h1 : F.lt (F.add a F.zero) (F.add a b) := F.lt_add_left a F.zero b hbp
    rw [F.add_zero] at h1
    exact F.lt_trans F.zero a (F.add a b) ha h1
  | inr hbz =>
    rw [← hbz, F.add_zero]
    exact ha

theorem add_nonneg_pos (F : OrderedField) (a b : F.R) (ha : F.le F.zero a) (hb : F.lt F.zero b) :
    F.lt F.zero (F.add a b) := by
  rw [F.add_comm]
  exact F.add_pos_nonneg b a hb ha

theorem neg_pos_of_lt_zero (F : OrderedField) (a : F.R) (ha : F.lt a F.zero) :
    F.lt F.zero (F.neg a) := by
  have h1 := F.lt_add_left (F.neg a) a F.zero ha
  rw [F.neg_add, F.add_zero] at h1
  exact h1

theorem sq_pos_of_ne_zero (F : OrderedField) (a : F.R) (ha : a ≠ F.zero) :
    F.lt F.zero (F.sq a) := by
  unfold sq
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact F.lt_mul_pos a a hpos hpos
  · exact False.elim (ha heq.symm)
  · have hn : F.lt F.zero (F.neg a) := F.neg_pos_of_lt_zero a hneg
    have hsq := F.lt_mul_pos (F.neg a) (F.neg a) hn hn
    rw [F.neg_mul_neg] at hsq
    exact hsq

theorem sq_nonneg (F : OrderedField) (a : F.R) : F.le F.zero (F.sq a) := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact Or.inl (F.lt_mul_pos a a hpos hpos)
  · rw [← heq]; unfold sq; rw [F.mul_zero]; exact Or.inr rfl
  · have hn : F.lt F.zero (F.neg a) := F.neg_pos_of_lt_zero a hneg
    have hsq := F.lt_mul_pos (F.neg a) (F.neg a) hn hn
    rw [F.neg_mul_neg] at hsq
    exact Or.inl hsq

theorem sq_eq_zero_imp (F : OrderedField) (a : F.R) (h : F.sq a = F.zero) : a = F.zero := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · have hlt := F.lt_mul_pos a a hpos hpos
    unfold sq at h
    rw [h] at hlt
    exact False.elim (F.lt_irrefl F.zero hlt)
  · exact heq.symm
  · have hn := F.neg_pos_of_lt_zero a hneg
    have hlt := F.lt_mul_pos (F.neg a) (F.neg a) hn hn
    rw [F.neg_mul_neg] at hlt
    unfold sq at h
    rw [h] at hlt
    exact False.elim (F.lt_irrefl F.zero hlt)

theorem add_eq_zero_of_nonneg (F : OrderedField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) (hab : F.add a b = F.zero) :
    a = F.zero ∧ b = F.zero := by
  cases ha with
  | inl hap =>
    have hpos := F.add_pos_nonneg a b hap hb
    rw [hab] at hpos
    exact False.elim (F.lt_irrefl F.zero hpos)
  | inr haz =>
    rw [← haz, F.zero_add] at hab
    exact ⟨haz.symm, hab⟩

theorem lt_of_sub_pos (F : OrderedField) (a b : F.R) (h : F.lt F.zero (F.sub b a)) : F.lt a b := by
  have h1 := F.lt_add_right F.zero (F.sub b a) a h
  unfold sub at h1
  rw [F.zero_add, F.add_assoc, F.neg_add, F.add_zero] at h1
  exact h1

theorem le_of_sub_nonneg (F : OrderedField) (a b : F.R) (h : F.le F.zero (F.sub b a)) : F.le a b := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_of_sub_pos a b hlt)
  | inr heq =>
    have h2 : F.sub b a = F.zero := heq.symm
    exact Or.inr ((F.sub_eq_zero_iff b a).mp h2).symm

theorem mul_nonneg (F : OrderedField) (a b : F.R) (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.mul a b) := by
  cases ha with
  | inl hap =>
    cases hb with
    | inl hbp => exact Or.inl (F.lt_mul_pos a b hap hbp)
    | inr hbz => rw [← hbz, F.mul_zero]; exact Or.inr rfl
  | inr haz => rw [← haz, F.zero_mul]; exact Or.inr rfl

theorem mul_le_mul_pos_right (F : OrderedField) (a b c : F.R)
    (hab : F.le a b) (hc : F.lt F.zero c) : F.le (F.mul a c) (F.mul b c) := by
  cases hab with
  | inl hlt =>
    have hsub : F.lt F.zero (F.sub b a) := by
      have h1 := F.lt_add_right a b (F.neg a) hlt
      rw [F.add_neg] at h1
      exact h1
    have hm := F.lt_mul_pos (F.sub b a) c hsub hc
    have hdist : F.mul (F.sub b a) c = F.sub (F.mul b c) (F.mul a c) := by
      unfold sub
      rw [F.right_distrib, F.neg_mul]
    rw [hdist] at hm
    exact Or.inl (F.lt_of_sub_pos (F.mul a c) (F.mul b c) hm)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem inv_pos_of_pos (F : OrderedField) (a : F.R) (ha : F.lt F.zero a) :
    F.lt F.zero (F.inv a) := by
  have hne : a ≠ F.zero := F.ne_zero_of_pos a ha
  rcases F.lt_total F.zero (F.inv a) with hpos | heq | hneg
  · exact hpos
  · have hmul := F.mul_inv_cancel a hne
    rw [← heq, F.mul_zero] at hmul
    have h01 := F.zero_lt_one
    rw [← hmul] at h01
    exact False.elim (F.lt_irrefl F.zero h01)
  · have hn := F.neg_pos_of_lt_zero (F.inv a) hneg
    have hprod := F.lt_mul_pos a (F.neg (F.inv a)) ha hn
    rw [F.mul_neg, F.mul_inv_cancel a hne] at hprod
    have hsum := F.add_pos_nonneg (F.neg F.one) F.one hprod (Or.inl F.zero_lt_one)
    rw [F.neg_add] at hsum
    exact False.elim (F.lt_irrefl F.zero hsum)

theorem two_pos (F : OrderedField) : F.lt F.zero F.two := by
  unfold two
  exact F.add_pos_nonneg F.one F.one F.zero_lt_one (Or.inl F.zero_lt_one)

theorem four_pos (F : OrderedField) : F.lt F.zero F.four := by
  unfold four
  exact F.add_pos_nonneg F.two F.two F.two_pos (Or.inl F.two_pos)

theorem two_ne_zero (F : OrderedField) : F.two ≠ F.zero :=
  F.ne_zero_of_pos F.two F.two_pos

theorem four_ne_zero (F : OrderedField) : F.four ≠ F.zero :=
  F.ne_zero_of_pos F.four F.four_pos

theorem mul_two_eq_add (F : OrderedField) (a : F.R) : F.mul F.two a = F.add a a := by
  unfold two
  rw [F.right_distrib, F.one_mul]

theorem mul_four_eq_two_mul_two (F : OrderedField) (a : F.R) :
    F.mul F.four a = F.mul F.two (F.mul F.two a) := by
  unfold four
  rw [F.right_distrib, ← F.mul_two_eq_add]

theorem mul_cancel_left (F : OrderedField) (c a b : F.R) (hc : c ≠ F.zero)
    (h : F.mul c a = F.mul c b) : a = b := by
  have h1 := congrArg (fun x => F.mul (F.inv c) x) h
  rw [← F.mul_assoc, F.inv_mul_cancel c hc, F.one_mul,
      ← F.mul_assoc, F.inv_mul_cancel c hc, F.one_mul] at h1
  exact h1

theorem mul_eq_zero_imp (F : OrderedField) (a b : F.R) (h : F.mul a b = F.zero) :
    a = F.zero ∨ b = F.zero := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · right
    have hne : a ≠ F.zero := F.ne_zero_of_pos a hpos
    rw [← F.mul_zero a] at h
    exact F.mul_cancel_left a b F.zero hne h
  · left; exact heq.symm
  · right
    have hne : a ≠ F.zero := by
      intro haz; rw [haz] at hneg; exact F.lt_irrefl F.zero hneg
    rw [← F.mul_zero a] at h
    exact F.mul_cancel_left a b F.zero hne h

end OrderedField

-- ==========================================================================
-- Finite Sums, Vectors, Inner Products, and Linear Operators (No funext)
-- ==========================================================================

abbrev Vec (F : OrderedField) (d : Nat) := Fin d → F.R
abbrev Mat (F : OrderedField) (d m : Nat) := Fin d → Fin m → F.R

def finSum (F : OrderedField) : (n : Nat) → (Fin n → F.R) → F.R
  | 0, _ => F.zero
  | n + 1, f => F.add (finSum F n (fun i => f i.castSucc)) (f (Fin.last n))

theorem finSum_congr (F : OrderedField) :
    ∀ (n : Nat) (f g : Fin n → F.R), (∀ i, f i = g i) → finSum F n f = finSum F n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    unfold finSum
    rw [finSum_congr F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h (Fin.last n)]

theorem finSum_zero (F : OrderedField) :
    ∀ (n : Nat), finSum F n (fun _ => F.zero) = F.zero
  | 0 => rfl
  | n + 1 => by
    unfold finSum
    rw [finSum_zero F n, F.zero_add]

theorem finSum_add (F : OrderedField) :
    ∀ (n : Nat) (f g : Fin n → F.R),
      finSum F n (fun i => F.add (f i) (g i)) = F.add (finSum F n f) (finSum F n g)
  | 0, _, _ => (F.zero_add F.zero).symm
  | n + 1, f, g => by
    unfold finSum
    rw [finSum_add F n (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [F.add_assoc, ← F.add_assoc (finSum F n (fun i => g i.castSucc)) (f (Fin.last n)) (g (Fin.last n)),
        F.add_comm (finSum F n (fun i => g i.castSucc)) (f (Fin.last n)),
        F.add_assoc (f (Fin.last n)), ← F.add_assoc]

theorem finSum_smul_left (F : OrderedField) (c : F.R) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSum F n (fun i => F.mul c (f i)) = F.mul c (finSum F n f)
  | 0, _ => (F.mul_zero c).symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_smul_left F c n (fun i => f i.castSucc), ← F.left_distrib]

theorem finSum_smul_right (F : OrderedField) (c : F.R) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSum F n (fun i => F.mul (f i) c) = F.mul (finSum F n f) c
  | 0, _ => (F.zero_mul c).symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_smul_right F c n (fun i => f i.castSucc), ← F.right_distrib]

theorem finSum_neg (F : OrderedField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSum F n (fun i => F.neg (f i)) = F.neg (finSum F n f)
  | 0, _ => F.neg_zero.symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_neg F n (fun i => f i.castSucc), F.neg_add_distrib]

theorem finSum_swap (F : OrderedField) :
    ∀ (m n : Nat) (f : Fin m → Fin n → F.R),
      finSum F m (fun i => finSum F n (fun j => f i j)) =
      finSum F n (fun j => finSum F m (fun i => f i j))
  | 0, n, _ => (finSum_zero F n).symm
  | m + 1, n, f => by
    change F.add (finSum F m (fun i => finSum F n (fun j => f i.castSucc j)))
                 (finSum F n (fun j => f (Fin.last m) j)) =
           finSum F n (fun j => F.add (finSum F m (fun i => f i.castSucc j)) (f (Fin.last m) j))
    rw [finSum_swap F m n (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_nonneg (F : OrderedField) :
    ∀ (n : Nat) (f : Fin n → F.R), (∀ i, F.le F.zero (f i)) → F.le F.zero (finSum F n f)
  | 0, _, _ => F.le_refl F.zero
  | n + 1, f, h => by
    unfold finSum
    exact F.add_nonneg _ _ (finSum_nonneg F n (fun i => f i.castSucc) (fun i => h i.castSucc)) (h (Fin.last n))

theorem fin_cases_last {n : Nat} (i : Fin (n + 1)) :
    i = Fin.last n ∨ ∃ j : Fin n, i = j.castSucc := by
  cases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ i.isLt) with
  | inl hlt => exact Or.inr ⟨⟨i.val, hlt⟩, Fin.ext rfl⟩
  | inr heq => exact Or.inl (Fin.ext heq)

theorem finSum_eq_zero_of_nonneg (F : OrderedField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      (∀ i, F.le F.zero (f i)) → finSum F n f = F.zero → ∀ i, f i = F.zero
  | 0, _, _, _, i => Fin.elim0 i
  | n + 1, f, hnn, hsum, i => by
    unfold finSum at hsum
    have hprev := finSum_nonneg F n (fun j => f j.castSucc) (fun j => hnn j.castSucc)
    have hsplit := F.add_eq_zero_of_nonneg _ _ hprev (hnn (Fin.last n)) hsum
    cases fin_cases_last i with
    | inl hlast =>
      rw [hlast]
      exact hsplit.2
    | inr hcast =>
      rcases hcast with ⟨j, rfl⟩
      exact finSum_eq_zero_of_nonneg F n (fun k => f k.castSucc) (fun k => hnn k.castSucc) hsplit.1 j

def dot (F : OrderedField) (d : Nat) (u v : Vec F d) : F.R :=
  finSum F d (fun i => F.mul (u i) (v i))

def normSq (F : OrderedField) (d : Nat) (u : Vec F d) : F.R :=
  dot F d u u

def matVec (F : OrderedField) (d m : Nat) (A : Mat F d m) (x : Vec F m) : Vec F d :=
  fun i => finSum F m (fun j => F.mul (A i j) (x j))

def vecAdd (F : OrderedField) (d : Nat) (u v : Vec F d) : Vec F d :=
  fun i => F.add (u i) (v i)

def vecSub (F : OrderedField) (d : Nat) (u v : Vec F d) : Vec F d :=
  fun i => F.sub (u i) (v i)

def vecSmul (F : OrderedField) (d : Nat) (c : F.R) (u : Vec F d) : Vec F d :=
  fun i => F.mul c (u i)

theorem dot_comm (F : OrderedField) (d : Nat) (u v : Vec F d) :
    dot F d u v = dot F d v u :=
  finSum_congr F d _ _ (fun i => F.mul_comm (u i) (v i))

theorem dot_add_left (F : OrderedField) (d : Nat) (u v w : Vec F d) :
    dot F d (vecAdd F d u v) w = F.add (dot F d u w) (dot F d v w) := by
  unfold dot vecAdd
  rw [← finSum_add F d]
  exact finSum_congr F d _ _ (fun i => F.right_distrib (u i) (v i) (w i))

theorem dot_add_right (F : OrderedField) (d : Nat) (u v w : Vec F d) :
    dot F d u (vecAdd F d v w) = F.add (dot F d u v) (dot F d u w) := by
  rw [dot_comm, dot_add_left, dot_comm F d v u, dot_comm F d w u]

theorem dot_smul_left (F : OrderedField) (d : Nat) (c : F.R) (u v : Vec F d) :
    dot F d (vecSmul F d c u) v = F.mul c (dot F d u v) := by
  unfold dot vecSmul
  rw [← finSum_smul_left F c d]
  exact finSum_congr F d _ _ (fun i => F.mul_assoc c (u i) (v i))

theorem dot_smul_right (F : OrderedField) (d : Nat) (c : F.R) (u v : Vec F d) :
    dot F d u (vecSmul F d c v) = F.mul c (dot F d u v) := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_neg_left (F : OrderedField) (d : Nat) (u v : Vec F d) :
    dot F d (fun i => F.neg (u i)) v = F.neg (dot F d u v) := by
  unfold dot
  rw [← finSum_neg F d]
  exact finSum_congr F d _ _ (fun i => F.neg_mul (u i) (v i))

theorem dot_neg_right (F : OrderedField) (d : Nat) (u v : Vec F d) :
    dot F d u (fun i => F.neg (v i)) = F.neg (dot F d u v) := by
  rw [dot_comm, dot_neg_left, dot_comm]

theorem dot_sub_left (F : OrderedField) (d : Nat) (u v w : Vec F d) :
    dot F d (vecSub F d u v) w = F.sub (dot F d u w) (dot F d v w) := by
  change dot F d (vecAdd F d u (fun i => F.neg (v i))) w = F.add (dot F d u w) (F.neg (dot F d v w))
  rw [dot_add_left, dot_neg_left]

theorem dot_sub_right (F : OrderedField) (d : Nat) (u v w : Vec F d) :
    dot F d u (vecSub F d v w) = F.sub (dot F d u v) (dot F d u w) := by
  change dot F d u (vecAdd F d v (fun i => F.neg (w i))) = F.add (dot F d u v) (F.neg (dot F d u w))
  rw [dot_add_right, dot_neg_right]

theorem normSq_nonneg (F : OrderedField) (d : Nat) (u : Vec F d) :
    F.le F.zero (normSq F d u) :=
  finSum_nonneg F d (fun i => F.mul (u i) (u i)) (fun i => F.sq_nonneg (u i))

theorem normSq_eq_zero_imp (F : OrderedField) (d : Nat) (u : Vec F d)
    (h : normSq F d u = F.zero) : ∀ i, u i = F.zero := by
  have hsq : ∀ i, F.mul (u i) (u i) = F.zero :=
    finSum_eq_zero_of_nonneg F d (fun i => F.mul (u i) (u i)) (fun i => F.sq_nonneg (u i)) h
  intro i
  exact F.sq_eq_zero_imp (u i) (hsq i)

theorem normSq_add (F : OrderedField) (d : Nat) (u v : Vec F d) :
    normSq F d (vecAdd F d u v) =
      F.add (F.add (normSq F d u) (F.mul F.two (dot F d u v))) (normSq F d v) := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm F d v u, F.mul_two_eq_add]
  rw [F.add_assoc (dot F d u u), ← F.add_assoc (dot F d u v) (dot F d u v) (dot F d v v),
      ← F.add_assoc (dot F d u u)]

theorem normSq_sub (F : OrderedField) (d : Nat) (u v : Vec F d) :
    normSq F d (vecSub F d u v) =
      F.add (F.sub (normSq F d u) (F.mul F.two (dot F d u v))) (normSq F d v) := by
  unfold normSq
  rw [dot_sub_left, dot_sub_right, dot_sub_right]
  unfold OrderedField.sub
  rw [F.neg_add_distrib, F.neg_neg, dot_comm F d v u, F.mul_two_eq_add, F.neg_add_distrib]
  rw [F.add_assoc (dot F d u u), ← F.add_assoc (F.neg (dot F d u v)) (F.neg (dot F d u v)),
      ← F.add_assoc (dot F d u u)]

end PortalBraid
