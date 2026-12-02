-- SPDX-License-Identifier: Apache-2.0
-- Pure-Init Ordered Characteristic-0 Field, Constructive Rational Model Q,
-- Finite Sums, Inner Products, and Finite-Dimensional Matrix Algebra
-- (0 Mathlib, 0 Classical.choice, 0 sorry).

namespace GLGaugeTheory

-- ==========================================================================
-- Part 0: Ordered Characteristic-0 Field Interface & Core Algebra
-- ==========================================================================

/-- Minimal ordered characteristic-0 field interface (satisfied by `R` and by
    the constructive rational model `qField` below without `Classical.choice`). -/
structure OrderedCharZeroField where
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

def OrderedCharZeroField.sub (F : OrderedCharZeroField) (a b : F.R) : F.R :=
  F.add a (F.neg b)

def OrderedCharZeroField.le (F : OrderedCharZeroField) (a b : F.R) : Prop :=
  F.lt a b ∨ a = b

def OrderedCharZeroField.ofNat (F : OrderedCharZeroField) : Nat → F.R
  | 0 => F.zero
  | k + 1 => F.add (F.ofNat k) F.one

def OrderedCharZeroField.pow (F : OrderedCharZeroField) (x : F.R) : Nat → F.R
  | 0 => F.one
  | k + 1 => F.mul (F.pow x k) x

theorem OrderedCharZeroField.add_zero (F : OrderedCharZeroField) (a : F.R) :
    F.add a F.zero = a := by
  rw [F.add_comm, F.zero_add]

theorem OrderedCharZeroField.neg_add (F : OrderedCharZeroField) (a : F.R) :
    F.add (F.neg a) a = F.zero := by
  rw [F.add_comm, F.add_neg]

theorem OrderedCharZeroField.mul_one (F : OrderedCharZeroField) (a : F.R) :
    F.mul a F.one = a := by
  rw [F.mul_comm, F.one_mul]

theorem OrderedCharZeroField.right_distrib (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul (F.add a b) c = F.add (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm, F.left_distrib, F.mul_comm c a, F.mul_comm c b]

theorem OrderedCharZeroField.add_right_cancel (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.add a c = F.add b c) : a = b := by
  have h1 := congrArg (fun x => F.add x (F.neg c)) h
  rw [F.add_assoc, F.add_neg, F.add_zero, F.add_assoc, F.add_neg, F.add_zero] at h1
  exact h1

theorem OrderedCharZeroField.mul_zero (F : OrderedCharZeroField) (a : F.R) :
    F.mul a F.zero = F.zero := by
  have h : F.add (F.mul a F.zero) (F.mul a F.zero) = F.add F.zero (F.mul a F.zero) := by
    rw [← F.left_distrib, F.zero_add, F.zero_add]
  exact F.add_right_cancel (F.mul a F.zero) F.zero (F.mul a F.zero) h

theorem OrderedCharZeroField.zero_mul (F : OrderedCharZeroField) (a : F.R) :
    F.mul F.zero a = F.zero := by
  rw [F.mul_comm, F.mul_zero]

theorem OrderedCharZeroField.neg_unique (F : OrderedCharZeroField) (a b : F.R)
    (h : F.add a b = F.zero) : b = F.neg a := by
  have h1 : F.add b a = F.add (F.neg a) a := by
    rw [F.add_comm b a, h, F.neg_add]
  exact F.add_right_cancel b (F.neg a) a h1

theorem OrderedCharZeroField.neg_zero (F : OrderedCharZeroField) :
    F.neg F.zero = F.zero :=
  (F.neg_unique F.zero F.zero (F.zero_add F.zero)).symm

theorem OrderedCharZeroField.neg_neg (F : OrderedCharZeroField) (a : F.R) :
    F.neg (F.neg a) = a :=
  (F.neg_unique (F.neg a) a (F.neg_add a)).symm

theorem OrderedCharZeroField.neg_add_distrib (F : OrderedCharZeroField) (a b : F.R) :
    F.neg (F.add a b) = F.add (F.neg a) (F.neg b) := by
  have h : F.add (F.add a b) (F.add (F.neg a) (F.neg b)) = F.zero := by
    rw [F.add_assoc, ← F.add_assoc b (F.neg a) (F.neg b), F.add_comm b (F.neg a),
        F.add_assoc (F.neg a) b (F.neg b), F.add_neg, F.add_zero, F.add_neg]
  exact (F.neg_unique (F.add a b) (F.add (F.neg a) (F.neg b)) h).symm

theorem OrderedCharZeroField.neg_mul (F : OrderedCharZeroField) (a b : F.R) :
    F.mul (F.neg a) b = F.neg (F.mul a b) := by
  have h : F.add (F.mul a b) (F.mul (F.neg a) b) = F.zero := by
    rw [← F.right_distrib, F.add_neg, F.zero_mul]
  exact F.neg_unique (F.mul a b) (F.mul (F.neg a) b) h

theorem OrderedCharZeroField.mul_neg (F : OrderedCharZeroField) (a b : F.R) :
    F.mul a (F.neg b) = F.neg (F.mul a b) := by
  rw [F.mul_comm, F.neg_mul, F.mul_comm]

theorem OrderedCharZeroField.sub_self (F : OrderedCharZeroField) (a : F.R) :
    F.sub a a = F.zero :=
  F.add_neg a

theorem OrderedCharZeroField.sub_eq_zero_of_eq (F : OrderedCharZeroField) (a b : F.R)
    (h : a = b) : F.sub a b = F.zero := by
  rw [h, F.sub_self]

theorem OrderedCharZeroField.eq_of_sub_eq_zero (F : OrderedCharZeroField) (a b : F.R)
    (h : F.sub a b = F.zero) : a = b := by
  have h1 := congrArg (fun x => F.add x b) h
  unfold OrderedCharZeroField.sub at h1
  rw [F.add_assoc, F.neg_add, F.add_zero, F.zero_add] at h1
  exact h1

theorem OrderedCharZeroField.sub_ne_zero_of_ne (F : OrderedCharZeroField) (a b : F.R)
    (h : a ≠ b) : F.sub a b ≠ F.zero := by
  intro hz
  exact h (F.eq_of_sub_eq_zero a b hz)

theorem OrderedCharZeroField.sub_add_cancel (F : OrderedCharZeroField) (a b : F.R) :
    F.add (F.sub a b) b = a := by
  unfold OrderedCharZeroField.sub
  rw [F.add_assoc, F.neg_add, F.add_zero]

theorem OrderedCharZeroField.mul_sub (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul a (F.sub b c) = F.sub (F.mul a b) (F.mul a c) := by
  unfold OrderedCharZeroField.sub
  rw [F.left_distrib, F.mul_neg]

theorem OrderedCharZeroField.sub_mul (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul (F.sub a b) c = F.sub (F.mul a c) (F.mul b c) := by
  unfold OrderedCharZeroField.sub
  rw [F.right_distrib, F.neg_mul]

theorem OrderedCharZeroField.neg_sub (F : OrderedCharZeroField) (a b : F.R) :
    F.neg (F.sub a b) = F.sub b a := by
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.neg_neg, F.add_comm]

theorem OrderedCharZeroField.eq_or_ne_zero (F : OrderedCharZeroField) (a : F.R) :
    a = F.zero ∨ a ≠ F.zero := by
  rcases F.lt_total a F.zero with hlt | heq | hgt
  · exact Or.inr (fun hz => by rw [hz] at hlt; exact F.lt_irrefl F.zero hlt)
  · exact Or.inl heq
  · exact Or.inr (fun hz => by rw [hz] at hgt; exact F.lt_irrefl F.zero hgt)

theorem OrderedCharZeroField.lt_add_right (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.lt a b) : F.lt (F.add a c) (F.add b c) := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.lt_add_left c a b h

theorem OrderedCharZeroField.neg_pos_of_lt_zero (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt a F.zero) : F.lt F.zero (F.neg a) := by
  have h1 := F.lt_add_left (F.neg a) a F.zero h
  rw [F.neg_add, F.add_zero] at h1
  exact h1

theorem OrderedCharZeroField.neg_lt_zero_of_pos (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt F.zero a) : F.lt (F.neg a) F.zero := by
  have h1 := F.lt_add_left (F.neg a) F.zero a h
  rw [F.add_zero, F.neg_add] at h1
  exact h1

theorem OrderedCharZeroField.neg_le_neg_of_le (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le a b) : F.le (F.neg b) (F.neg a) := by
  rcases h with hlt | heq
  · left
    have h1 := F.lt_add_left (F.neg a) a b hlt
    rw [F.neg_add] at h1
    have h2 := F.lt_add_right F.zero (F.add (F.neg a) b) (F.neg b) h1
    rw [F.zero_add, F.add_assoc, F.add_neg, F.add_zero] at h2
    exact h2
  · right
    rw [heq]

theorem OrderedCharZeroField.ne_zero_of_pos (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt F.zero a) : a ≠ F.zero := by
  intro hz
  rw [hz] at h
  exact F.lt_irrefl F.zero h

theorem OrderedCharZeroField.inv_pos_of_pos (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt F.zero a) : F.lt F.zero (F.inv a) := by
  have hne : a ≠ F.zero := F.ne_zero_of_pos a ha
  rcases F.lt_total F.zero (F.inv a) with hpos | heq | hneg
  · exact hpos
  · have hmul : F.mul a (F.inv a) = F.zero := by rw [← heq, F.mul_zero]
    rw [F.mul_inv_cancel a hne] at hmul
    have hlt := F.zero_lt_one
    rw [hmul] at hlt
    exact False.elim (F.lt_irrefl F.zero hlt)
  · have hnp : F.lt F.zero (F.neg (F.inv a)) := F.neg_pos_of_lt_zero (F.inv a) hneg
    have hprod : F.lt F.zero (F.mul a (F.neg (F.inv a))) := F.lt_mul_pos a (F.neg (F.inv a)) ha hnp
    rw [F.mul_neg, F.mul_inv_cancel a hne] at hprod
    have hneg1 : F.lt (F.neg F.one) F.zero := F.neg_lt_zero_of_pos F.one F.zero_lt_one
    exact False.elim (F.lt_irrefl F.zero (F.lt_trans F.zero (F.neg F.one) F.zero hprod hneg1))

theorem OrderedCharZeroField.le_refl (F : OrderedCharZeroField) (a : F.R) :
    F.le a a :=
  Or.inr rfl

theorem OrderedCharZeroField.le_trans (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.le a b) (hbc : F.le b c) : F.le a c := by
  rcases hab with h1 | h1
  · rcases hbc with h2 | h2
    · exact Or.inl (F.lt_trans a b c h1 h2)
    · rw [← h2]; exact Or.inl h1
  · rw [h1]; exact hbc

theorem OrderedCharZeroField.lt_of_lt_of_le (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.lt a b) (hbc : F.le b c) : F.lt a c := by
  rcases hbc with h2 | h2
  · exact F.lt_trans a b c hab h2
  · rw [← h2]; exact hab

theorem OrderedCharZeroField.lt_of_le_of_lt (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.le a b) (hbc : F.lt b c) : F.lt a c := by
  rcases hab with h1 | h1
  · exact F.lt_trans a b c h1 hbc
  · rw [h1]; exact hbc

theorem OrderedCharZeroField.le_add_left (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.le b c) : F.le (F.add a b) (F.add a c) := by
  rcases h with hlt | heq
  · exact Or.inl (F.lt_add_left a b c hlt)
  · rw [heq]; exact Or.inr rfl

theorem OrderedCharZeroField.le_add_right (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.le a b) : F.le (F.add a c) (F.add b c) := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.le_add_left c a b h

theorem OrderedCharZeroField.add_le_add (F : OrderedCharZeroField) (a b c d : F.R)
    (hab : F.le a b) (hcd : F.le c d) : F.le (F.add a c) (F.add b d) :=
  F.le_trans (F.add a c) (F.add b c) (F.add b d)
    (F.le_add_right a b c hab) (F.le_add_left b c d hcd)

theorem OrderedCharZeroField.sq_nonneg (F : OrderedCharZeroField) (a : F.R) :
    F.le F.zero (F.mul a a) := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact Or.inl (F.lt_mul_pos a a hpos hpos)
  · rw [← heq, F.zero_mul]; exact Or.inr rfl
  · have hnp : F.lt F.zero (F.neg a) := F.neg_pos_of_lt_zero a hneg
    have hsq : F.lt F.zero (F.mul (F.neg a) (F.neg a)) := F.lt_mul_pos (F.neg a) (F.neg a) hnp hnp
    rw [F.neg_mul, F.mul_neg, F.neg_neg] at hsq
    exact Or.inl hsq

theorem OrderedCharZeroField.sq_pos_of_ne_zero (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.lt F.zero (F.mul a a) := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact F.lt_mul_pos a a hpos hpos
  · exact False.elim (ha heq.symm)
  · have hnp : F.lt F.zero (F.neg a) := F.neg_pos_of_lt_zero a hneg
    have hsq : F.lt F.zero (F.mul (F.neg a) (F.neg a)) := F.lt_mul_pos (F.neg a) (F.neg a) hnp hnp
    rw [F.neg_mul, F.mul_neg, F.neg_neg] at hsq
    exact hsq

theorem OrderedCharZeroField.mul_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.mul a b) := by
  rcases ha with h1 | h1
  · rcases hb with h2 | h2
    · exact Or.inl (F.lt_mul_pos a b h1 h2)
    · rw [← h2, F.mul_zero]; exact Or.inr rfl
  · rw [← h1, F.zero_mul]; exact Or.inr rfl

theorem OrderedCharZeroField.add_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.add a b) := by
  have h := F.add_le_add F.zero a F.zero b ha hb
  rw [F.zero_add] at h
  exact h

theorem OrderedCharZeroField.add_pos_of_pos_of_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.lt F.zero a) (hb : F.le F.zero b) : F.lt F.zero (F.add a b) := by
  have h1 : F.le a (F.add a b) := by
    have h0 := F.le_add_left a F.zero b hb
    rw [F.add_zero] at h0
    exact h0
  exact F.lt_of_lt_of_le F.zero a (F.add a b) ha h1

theorem OrderedCharZeroField.add_pos_of_nonneg_of_pos (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.lt F.zero b) : F.lt F.zero (F.add a b) := by
  rw [F.add_comm]
  exact F.add_pos_of_pos_of_nonneg b a hb ha

theorem OrderedCharZeroField.add_le_of_le_of_nonneg (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.le a b) (hc : F.le F.zero c) : F.le a (F.add b c) := by
  have h1 : F.le b (F.add b c) := by
    have h0 := F.le_add_left b F.zero c hc
    rw [F.add_zero] at h0
    exact h0
  exact F.le_trans a b (F.add b c) hab h1

theorem OrderedCharZeroField.sub_nonneg_of_le (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le a b) : F.le F.zero (F.sub b a) := by
  have h1 := F.le_add_right a b (F.neg a) h
  rw [F.add_neg] at h1
  exact h1

theorem OrderedCharZeroField.le_of_sub_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le F.zero (F.sub b a)) : F.le a b := by
  have h1 := F.le_add_right F.zero (F.sub b a) a h
  rw [F.zero_add, F.sub_add_cancel] at h1
  exact h1

theorem OrderedCharZeroField.mul_le_mul_of_nonneg_left (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.le F.zero c) (hab : F.le a b) : F.le (F.mul c a) (F.mul c b) := by
  have hsub : F.le F.zero (F.sub b a) := F.sub_nonneg_of_le a b hab
  have hmul : F.le F.zero (F.mul c (F.sub b a)) := F.mul_nonneg c (F.sub b a) hc hsub
  rw [F.mul_sub] at hmul
  exact F.le_of_sub_nonneg (F.mul c a) (F.mul c b) hmul

theorem OrderedCharZeroField.mul_le_mul_of_nonneg_right (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.le a b) (hc : F.le F.zero c) : F.le (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm a c, F.mul_comm b c]
  exact F.mul_le_mul_of_nonneg_left c a b hc hab

theorem OrderedCharZeroField.mul_lt_mul_of_pos_left (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.lt F.zero c) (hab : F.lt a b) : F.lt (F.mul c a) (F.mul c b) := by
  have hsub : F.lt F.zero (F.sub b a) := by
    have h1 := F.lt_add_right a b (F.neg a) hab
    rw [F.add_neg] at h1
    exact h1
  have hmul : F.lt F.zero (F.mul c (F.sub b a)) := F.lt_mul_pos c (F.sub b a) hc hsub
  rw [F.mul_sub] at hmul
  have h2 := F.lt_add_right F.zero (F.sub (F.mul c b) (F.mul c a)) (F.mul c a) hmul
  rw [F.zero_add, F.sub_add_cancel] at h2
  exact h2

theorem OrderedCharZeroField.two_mul (F : OrderedCharZeroField) (a : F.R) :
    F.mul (F.ofNat 2) a = F.add a a := by
  change F.mul (F.add (F.add F.zero F.one) F.one) a = F.add a a
  rw [F.zero_add, F.right_distrib, F.one_mul]

theorem OrderedCharZeroField.two_pos (F : OrderedCharZeroField) :
    F.lt F.zero (F.ofNat 2) := by
  change F.lt F.zero (F.add (F.add F.zero F.one) F.one)
  rw [F.zero_add]
  exact F.add_pos_of_pos_of_nonneg F.one F.one F.zero_lt_one (Or.inl F.zero_lt_one)

theorem OrderedCharZeroField.ofNat_pos (F : OrderedCharZeroField) :
    (k : Nat) → F.lt F.zero (F.ofNat (k + 1))
  | 0 => by
    change F.lt F.zero (F.add F.zero F.one)
    rw [F.zero_add]
    exact F.zero_lt_one
  | k + 1 => by
    have ih := F.ofNat_pos k
    change F.lt F.zero (F.add (F.ofNat (k + 1)) F.one)
    exact F.add_pos_of_pos_of_nonneg (F.ofNat (k + 1)) F.one ih (Or.inl F.zero_lt_one)

theorem OrderedCharZeroField.ofNat_ne_zero (F : OrderedCharZeroField) (k : Nat) :
    F.ofNat (k + 1) ≠ F.zero :=
  F.ne_zero_of_pos (F.ofNat (k + 1)) (F.ofNat_pos k)

theorem OrderedCharZeroField.inv_one (F : OrderedCharZeroField) :
    F.inv F.one = F.one := by
  have h1ne : F.one ≠ F.zero := F.ne_zero_of_pos F.one F.zero_lt_one
  have h := F.mul_inv_cancel F.one h1ne
  rw [F.one_mul] at h
  exact h

theorem OrderedCharZeroField.mul_ne_zero (F : OrderedCharZeroField) (a b : F.R)
    (ha : a ≠ F.zero) (hb : b ≠ F.zero) : F.mul a b ≠ F.zero := by
  intro h
  have h1 := congrArg (fun t => F.mul (F.inv a) t) h
  rw [F.mul_zero, ← F.mul_assoc, F.mul_comm (F.inv a) a, F.mul_inv_cancel a ha, F.one_mul] at h1
  exact hb h1

theorem OrderedCharZeroField.inv_mul_cancel (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.mul (F.inv a) a = F.one := by
  rw [F.mul_comm, F.mul_inv_cancel a ha]

theorem OrderedCharZeroField.eq_zero_of_mul_eq_zero_left (F : OrderedCharZeroField) (a b : F.R)
    (ha : a ≠ F.zero) (h : F.mul a b = F.zero) : b = F.zero := by
  have h1 := congrArg (fun t => F.mul (F.inv a) t) h
  rw [F.mul_zero, ← F.mul_assoc, F.inv_mul_cancel a ha, F.one_mul] at h1
  exact h1

theorem OrderedCharZeroField.eq_zero_of_mul_eq_zero_right (F : OrderedCharZeroField) (a b : F.R)
    (hb : b ≠ F.zero) (h : F.mul a b = F.zero) : a = F.zero := by
  rw [F.mul_comm] at h
  exact F.eq_zero_of_mul_eq_zero_left b a hb h

theorem OrderedCharZeroField.sq_le_one_bounds (F : OrderedCharZeroField) (x : F.R)
    (hsq : F.le (F.mul x x) F.one) :
    F.le (F.neg F.one) x ∧ F.le x F.one := by
  constructor
  · rcases F.lt_total (F.neg F.one) x with hlt | heq | hgt
    · exact Or.inl hlt
    · exact Or.inr heq
    · have h1 : F.lt F.one (F.neg x) := by
        have hpos := F.lt_add_left (F.neg x) x (F.neg F.one) hgt
        rw [F.neg_add] at hpos
        have h2 := F.lt_add_right F.zero (F.add (F.neg x) (F.neg F.one)) F.one hpos
        rw [F.zero_add, F.add_assoc, F.neg_add, F.add_zero] at h2
        exact h2
      have hnxpos : F.lt F.zero (F.neg x) := F.lt_trans F.zero F.one (F.neg x) F.zero_lt_one h1
      have hprod : F.lt F.one (F.mul (F.neg x) (F.neg x)) := by
        have h2 := F.mul_lt_mul_of_pos_left (F.neg x) F.one (F.neg x) hnxpos h1
        rw [F.mul_one] at h2
        exact F.lt_trans F.one (F.neg x) (F.mul (F.neg x) (F.neg x)) h1 h2
      rw [F.neg_mul, F.mul_neg, F.neg_neg] at hprod
      exact False.elim (F.lt_irrefl F.one (F.lt_of_lt_of_le F.one (F.mul x x) F.one hprod hsq))
  · rcases F.lt_total x F.one with hlt | heq | hgt
    · exact Or.inl hlt
    · exact Or.inr heq
    · have hxpos : F.lt F.zero x := F.lt_trans F.zero F.one x F.zero_lt_one hgt
      have h2 := F.mul_lt_mul_of_pos_left x F.one x hxpos hgt
      rw [F.mul_one] at h2
      have hprod : F.lt F.one (F.mul x x) := F.lt_trans F.one x (F.mul x x) hgt h2
      exact False.elim (F.lt_irrefl F.one (F.lt_of_lt_of_le F.one (F.mul x x) F.one hprod hsq))

theorem OrderedCharZeroField.pow_add (F : OrderedCharZeroField) (x : F.R) (a : Nat) :
    (b : Nat) → F.pow x (a + b) = F.mul (F.pow x a) (F.pow x b)
  | 0 => by
    change F.pow x a = F.mul (F.pow x a) F.one
    rw [F.mul_one]
  | b + 1 => by
    have ih := F.pow_add x a b
    change F.mul (F.pow x (a + b)) x = F.mul (F.pow x a) (F.mul (F.pow x b) x)
    rw [ih, F.mul_assoc]

theorem OrderedCharZeroField.pow_two_pos (F : OrderedCharZeroField) :
    (d : Nat) → F.lt F.zero (F.pow (F.ofNat 2) d)
  | 0 => F.zero_lt_one
  | d + 1 => by
    change F.lt F.zero (F.mul (F.pow (F.ofNat 2) d) (F.ofNat 2))
    exact F.lt_mul_pos (F.pow (F.ofNat 2) d) (F.ofNat 2) (F.pow_two_pos d) F.two_pos

theorem OrderedCharZeroField.pow_two_ne_zero (F : OrderedCharZeroField) (d : Nat) :
    F.pow (F.ofNat 2) d ≠ F.zero :=
  F.ne_zero_of_pos (F.pow (F.ofNat 2) d) (F.pow_two_pos d)

theorem OrderedCharZeroField.two_sq_sum_identity (F : OrderedCharZeroField) (t a b : F.R) :
    F.mul (F.ofNat 2)
      (F.add (F.mul (F.sub t a) (F.sub t a)) (F.mul (F.sub t b) (F.sub t b))) =
    F.add
      (F.mul (F.sub a b) (F.sub a b))
      (F.mul (F.sub (F.mul (F.ofNat 2) t) (F.add a b))
             (F.sub (F.mul (F.ofNat 2) t) (F.add a b))) := by
  have expandSq : ∀ u v : F.R,
      F.mul (F.sub u v) (F.sub u v) =
      F.add (F.add (F.mul u u) (F.mul v v)) (F.neg (F.mul (F.ofNat 2) (F.mul u v))) := by
    intro u v
    unfold OrderedCharZeroField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib,
        F.mul_neg, F.neg_mul, F.mul_neg, F.neg_mul, F.neg_neg, F.mul_comm v u,
        F.two_mul (F.mul u v), F.neg_add_distrib]
    rw [F.add_assoc (F.mul u u) (F.neg (F.mul u v)),
        F.add_comm (F.neg (F.mul u v)) (F.add (F.neg (F.mul u v)) (F.mul v v)),
        F.add_assoc (F.neg (F.mul u v)) (F.mul v v) (F.neg (F.mul u v)),
        F.add_comm (F.mul v v) (F.neg (F.mul u v)),
        ← F.add_assoc (F.neg (F.mul u v)) (F.neg (F.mul u v)) (F.mul v v),
        F.add_comm (F.add (F.neg (F.mul u v)) (F.neg (F.mul u v))) (F.mul v v),
        ← F.add_assoc (F.mul u u) (F.mul v v)]
  have h1 := expandSq t a
  have h2 := expandSq t b
  have h3 := expandSq a b
  have h4 := expandSq (F.add t t) (F.add a b)
  rw [F.two_mul t]
  rw [h1, h2, h3, h4]
  have hLHS :
      F.mul (F.ofNat 2)
        (F.add
          (F.add (F.add (F.mul t t) (F.mul a a)) (F.neg (F.mul (F.ofNat 2) (F.mul t a))))
          (F.add (F.add (F.mul t t) (F.mul b b)) (F.neg (F.mul (F.ofNat 2) (F.mul t b))))) =
      F.add
        (F.add (F.add (F.mul (F.add t t) (F.add t t)) (F.add (F.mul a a) (F.mul a a)))
               (F.add (F.mul b b) (F.mul b b)))
        (F.neg (F.add (F.mul (F.add t t) (F.add a a)) (F.mul (F.add t t) (F.add b b)))) := by
    have h2tt : F.mul (F.add t t) (F.add t t) =
        F.add (F.add (F.mul t t) (F.mul t t)) (F.add (F.mul t t) (F.mul t t)) := by
      rw [F.left_distrib, F.right_distrib]
    have h2ta : F.mul (F.add t t) (F.add a a) =
        F.add (F.add (F.mul t a) (F.mul t a)) (F.add (F.mul t a) (F.mul t a)) := by
      rw [F.left_distrib, F.right_distrib]
    have h2tb : F.mul (F.add t t) (F.add b b) =
        F.add (F.add (F.mul t b) (F.mul t b)) (F.add (F.mul t b) (F.mul t b)) := by
      rw [F.left_distrib, F.right_distrib]
    have rearr : ∀ x1 x2 y1 y2 z1 z2 : F.R,
        F.add (F.add (F.add x1 y1) z1) (F.add (F.add x2 y2) z2) =
        F.add (F.add (F.add x1 x2) (F.add y1 y2)) (F.add z1 z2) := by
      intro x1 x2 y1 y2 z1 z2
      have hpair : ∀ p q r s : F.R,
          F.add (F.add p q) (F.add r s) = F.add (F.add p r) (F.add q s) := by
        intro p q r s
        rw [F.add_assoc p q (F.add r s), ← F.add_assoc q r s, F.add_comm q r,
            F.add_assoc r q s, ← F.add_assoc p r (F.add q s)]
      rw [hpair (F.add x1 y1) z1 (F.add x2 y2) z2, hpair x1 y1 x2 y2]
    have hpair2 : ∀ u v : F.R, F.add (F.add u v) (F.add u v) = F.add (F.add u u) (F.add v v) := by
      intro u v
      rw [F.add_assoc u v, ← F.add_assoc v u, F.add_comm v u, F.add_assoc u v, ← F.add_assoc u u]
    rw [F.two_mul, F.two_mul (F.mul t a), F.two_mul (F.mul t b)]
    rw [rearr (F.mul t t) (F.mul t t) (F.mul a a) (F.mul b b)
              (F.neg (F.add (F.mul t a) (F.mul t a))) (F.neg (F.add (F.mul t b) (F.mul t b)))]
    rw [rearr (F.add (F.mul t t) (F.mul t t)) (F.add (F.mul t t) (F.mul t t))
              (F.add (F.mul a a) (F.mul b b)) (F.add (F.mul a a) (F.mul b b))
              (F.add (F.neg (F.add (F.mul t a) (F.mul t a))) (F.neg (F.add (F.mul t b) (F.mul t b))))
              (F.add (F.neg (F.add (F.mul t a) (F.mul t a))) (F.neg (F.add (F.mul t b) (F.mul t b))))]
    rw [h2tt, h2ta, h2tb, hpair2 (F.mul a a) (F.mul b b),
        hpair2 (F.neg (F.add (F.mul t a) (F.mul t a))) (F.neg (F.add (F.mul t b) (F.mul t b))),
        ← F.neg_add_distrib (F.add (F.mul t a) (F.mul t a)),
        ← F.neg_add_distrib (F.add (F.mul t b) (F.mul t b)),
        ← F.neg_add_distrib,
        ← F.add_assoc (F.add (F.add (F.mul t t) (F.mul t t)) (F.add (F.mul t t) (F.mul t t)))]
  have hRHS :
      F.add
        (F.add (F.add (F.mul a a) (F.mul b b)) (F.neg (F.mul (F.ofNat 2) (F.mul a b))))
        (F.add (F.add (F.mul (F.add t t) (F.add t t)) (F.mul (F.add a b) (F.add a b)))
               (F.neg (F.mul (F.ofNat 2) (F.mul (F.add t t) (F.add a b))))) =
      F.add
        (F.add (F.add (F.mul (F.add t t) (F.add t t)) (F.add (F.mul a a) (F.mul a a)))
               (F.add (F.mul b b) (F.mul b b)))
        (F.neg (F.add (F.mul (F.add t t) (F.add a a)) (F.mul (F.add t t) (F.add b b)))) := by
    have habsq : F.mul (F.add a b) (F.add a b) =
        F.add (F.add (F.mul a a) (F.mul b b)) (F.mul (F.ofNat 2) (F.mul a b)) := by
      rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_comm b a, F.two_mul (F.mul a b)]
      rw [F.add_assoc (F.mul a a) (F.mul a b), F.add_comm (F.mul a b) (F.add (F.mul a b) (F.mul b b)),
          F.add_assoc (F.mul a b) (F.mul b b) (F.mul a b), F.add_comm (F.mul b b) (F.mul a b),
          ← F.add_assoc (F.mul a b) (F.mul a b) (F.mul b b),
          F.add_comm (F.add (F.mul a b) (F.mul a b)) (F.mul b b),
          ← F.add_assoc (F.mul a a) (F.mul b b)]
    have hcross : F.mul (F.ofNat 2) (F.mul (F.add t t) (F.add a b)) =
        F.add (F.mul (F.add t t) (F.add a a)) (F.mul (F.add t t) (F.add b b)) := by
      rw [F.two_mul, F.left_distrib (F.add t t) a b, F.left_distrib (F.add t t) a a,
          F.left_distrib (F.add t t) b b]
      rw [F.add_assoc (F.mul (F.add t t) a) (F.mul (F.add t t) b),
          ← F.add_assoc (F.mul (F.add t t) b) (F.mul (F.add t t) a),
          F.add_comm (F.mul (F.add t t) b) (F.mul (F.add t t) a),
          F.add_assoc (F.mul (F.add t t) a) (F.mul (F.add t t) b),
          ← F.add_assoc (F.mul (F.add t t) a) (F.mul (F.add t t) a)]
    rw [habsq, hcross]
    have hcancel : ∀ P Q R S : F.R,
        F.add (F.add P (F.neg Q)) (F.add (F.add R (F.add P Q)) S) =
        F.add (F.add R (F.add P P)) S := by
      intro P Q R S
      rw [← F.add_assoc (F.add P (F.neg Q)) (F.add R (F.add P Q)) S]
      apply congrArg (fun u => F.add u S)
      rw [F.add_comm R (F.add P Q), ← F.add_assoc (F.add P (F.neg Q)) (F.add P Q) R,
          F.add_comm (F.add (F.add P (F.neg Q)) (F.add P Q)) R]
      apply congrArg (fun u => F.add R u)
      rw [F.add_assoc P (F.neg Q) (F.add P Q), ← F.add_assoc (F.neg Q) P Q,
          F.add_comm (F.neg Q) P, F.add_assoc P (F.neg Q) Q, F.neg_add, F.add_zero]
    rw [hcancel (F.add (F.mul a a) (F.mul b b)) (F.mul (F.ofNat 2) (F.mul a b))
                (F.mul (F.add t t) (F.add t t))
                (F.neg (F.add (F.mul (F.add t t) (F.add a a)) (F.mul (F.add t t) (F.add b b))))]
    apply congrArg (fun u => F.add u (F.neg (F.add (F.mul (F.add t t) (F.add a a)) (F.mul (F.add t t) (F.add b b)))))
    have hab2 : F.add (F.add (F.mul a a) (F.mul b b)) (F.add (F.mul a a) (F.mul b b)) =
        F.add (F.add (F.mul a a) (F.mul a a)) (F.add (F.mul b b) (F.mul b b)) := by
      rw [F.add_assoc (F.mul a a) (F.mul b b), ← F.add_assoc (F.mul b b) (F.mul a a),
          F.add_comm (F.mul b b) (F.mul a a), F.add_assoc (F.mul a a) (F.mul b b),
          ← F.add_assoc (F.mul a a) (F.mul a a)]
    rw [hab2, ← F.add_assoc]
  rw [hLHS, hRHS]

theorem OrderedCharZeroField.two_sq_sum_ge_diff_sq (F : OrderedCharZeroField) (t a b : F.R) :
    F.le (F.mul (F.sub a b) (F.sub a b))
      (F.mul (F.ofNat 2)
        (F.add (F.mul (F.sub t a) (F.sub t a)) (F.mul (F.sub t b) (F.sub t b)))) := by
  rw [F.two_sq_sum_identity t a b]
  exact F.add_le_of_le_of_nonneg
    (F.mul (F.sub a b) (F.sub a b))
    (F.mul (F.sub a b) (F.sub a b))
    (F.mul (F.sub (F.mul (F.ofNat 2) t) (F.add a b))
           (F.sub (F.mul (F.ofNat 2) t) (F.add a b)))
    (F.le_refl _)
    (F.sq_nonneg _)

-- ==========================================================================
-- Part 1: Constructive Rational Model QFrac / QRat (0 Classical.choice)
-- ==========================================================================

/-- Unreduced rational fraction `num / den` with positive denominator `0 < den`. -/
structure QFrac where
  num : Int
  den : Nat
  hden : 0 < den

def QFrac.eqv (a b : QFrac) : Prop :=
  a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

theorem QFrac.den_int_pos (a : QFrac) : (0 : Int) < Int.ofNat a.den :=
  Int.ofNat_lt.mpr a.hden

theorem QFrac.den_int_ne_zero (a : QFrac) : Int.ofNat a.den ≠ 0 := by
  have h := QFrac.den_int_pos a
  omega

theorem QFrac.ofNat_mul_eq (m n : Nat) : Int.ofNat (m * n) = Int.ofNat m * Int.ofNat n :=
  rfl

theorem QFrac.eqv_refl (a : QFrac) : QFrac.eqv a a := rfl

theorem QFrac.eqv_symm (a b : QFrac) (h : QFrac.eqv a b) : QFrac.eqv b a := h.symm

theorem QFrac.eqv_trans (a b c : QFrac) (hab : QFrac.eqv a b) (hbc : QFrac.eqv b c) :
    QFrac.eqv a c := by
  unfold QFrac.eqv at hab hbc ⊢
  have h1 : (a.num * Int.ofNat c.den) * Int.ofNat b.den =
      (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat c.den) (Int.ofNat b.den),
        ← Int.mul_assoc, hab, Int.mul_assoc,
        Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
        ← Int.mul_assoc, hbc, Int.mul_assoc,
        Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_right (QFrac.den_int_ne_zero b) h1

def QFrac.zero : QFrac := ⟨0, 1, by omega⟩
def QFrac.one : QFrac := ⟨1, 1, by omega⟩

def QFrac.add (a b : QFrac) : QFrac :=
  ⟨a.num * Int.ofNat b.den + b.num * Int.ofNat a.den, a.den * b.den,
    Nat.mul_pos a.hden b.hden⟩

def QFrac.neg (a : QFrac) : QFrac :=
  ⟨-a.num, a.den, a.hden⟩

def QFrac.mul (a b : QFrac) : QFrac :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.hden b.hden⟩

def QFrac.inv (a : QFrac) : QFrac :=
  match a.num with
  | Int.ofNat 0 => QFrac.zero
  | Int.ofNat (k + 1) => ⟨Int.ofNat a.den, k + 1, Nat.zero_lt_succ k⟩
  | Int.negSucc k => ⟨-(Int.ofNat a.den), k + 1, Nat.zero_lt_succ k⟩

def QFrac.lt (a b : QFrac) : Prop :=
  a.num * Int.ofNat b.den < b.num * Int.ofNat a.den

theorem QFrac.add_resp_left (a a' b : QFrac) (ha : QFrac.eqv a a') :
    QFrac.eqv (QFrac.add a b) (QFrac.add a' b) := by
  unfold QFrac.eqv at ha ⊢
  unfold QFrac.add
  rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul]
  have h1 : a.num * Int.ofNat b.den * (Int.ofNat a'.den * Int.ofNat b.den) =
      a'.num * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat b.den) := by
    rw [← Int.mul_assoc, Int.mul_assoc a.num (Int.ofNat b.den) (Int.ofNat a'.den),
        Int.mul_comm (Int.ofNat b.den) (Int.ofNat a'.den),
        ← Int.mul_assoc a.num (Int.ofNat a'.den) (Int.ofNat b.den), ha,
        Int.mul_assoc a'.num (Int.ofNat a.den) (Int.ofNat b.den),
        Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den),
        ← Int.mul_assoc a'.num (Int.ofNat b.den) (Int.ofNat a.den), Int.mul_assoc,
        Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den)]
  have h2 : b.num * Int.ofNat a.den * (Int.ofNat a'.den * Int.ofNat b.den) =
      b.num * Int.ofNat a'.den * (Int.ofNat a.den * Int.ofNat b.den) := by
    rw [← Int.mul_assoc (b.num * Int.ofNat a.den),
        Int.mul_assoc b.num (Int.ofNat a.den) (Int.ofNat a'.den),
        Int.mul_comm (Int.ofNat a.den) (Int.ofNat a'.den),
        ← Int.mul_assoc b.num (Int.ofNat a'.den) (Int.ofNat a.den), Int.mul_assoc]
  rw [h1, h2]

theorem QFrac.add_comm_eqv (a b : QFrac) : QFrac.eqv (QFrac.add a b) (QFrac.add b a) := by
  change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (b.den * a.den) =
    (b.num * Int.ofNat a.den + a.num * Int.ofNat b.den) * Int.ofNat (a.den * b.den)
  rw [Int.add_comm (a.num * Int.ofNat b.den), Nat.mul_comm a.den b.den]

theorem QFrac.add_resp_right (a b b' : QFrac) (hb : QFrac.eqv b b') :
    QFrac.eqv (QFrac.add a b) (QFrac.add a b') :=
  QFrac.eqv_trans _ _ _ (QFrac.add_comm_eqv a b)
    (QFrac.eqv_trans _ _ _ (QFrac.add_resp_left b b' a hb) (QFrac.add_comm_eqv b' a))

theorem QFrac.neg_resp (a b : QFrac) (hab : QFrac.eqv a b) :
    QFrac.eqv (QFrac.neg a) (QFrac.neg b) := by
  unfold QFrac.eqv at hab ⊢
  unfold QFrac.neg
  rw [Int.neg_mul, Int.neg_mul, hab]

theorem QFrac.mul_resp_left (a a' b : QFrac) (ha : QFrac.eqv a a') :
    QFrac.eqv (QFrac.mul a b) (QFrac.mul a' b) := by
  unfold QFrac.eqv at ha ⊢
  unfold QFrac.mul
  rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq]
  rw [← Int.mul_assoc (a.num * b.num), Int.mul_assoc a.num b.num (Int.ofNat a'.den),
      Int.mul_comm b.num (Int.ofNat a'.den), ← Int.mul_assoc a.num (Int.ofNat a'.den) b.num,
      ha, Int.mul_assoc a'.num (Int.ofNat a.den) b.num, Int.mul_comm (Int.ofNat a.den) b.num,
      ← Int.mul_assoc a'.num b.num (Int.ofNat a.den), Int.mul_assoc]

theorem QFrac.mul_comm_eqv (a b : QFrac) : QFrac.eqv (QFrac.mul a b) (QFrac.mul b a) := by
  change (a.num * b.num) * Int.ofNat (b.den * a.den) =
    (b.num * a.num) * Int.ofNat (a.den * b.den)
  rw [Int.mul_comm a.num b.num, Nat.mul_comm a.den b.den]

theorem QFrac.mul_resp_right (a b b' : QFrac) (hb : QFrac.eqv b b') :
    QFrac.eqv (QFrac.mul a b) (QFrac.mul a b') :=
  QFrac.eqv_trans _ _ _ (QFrac.mul_comm_eqv a b)
    (QFrac.eqv_trans _ _ _ (QFrac.mul_resp_left b b' a hb) (QFrac.mul_comm_eqv b' a))

theorem QFrac.inv_resp (a b : QFrac) (hab : QFrac.eqv a b) :
    QFrac.eqv (QFrac.inv a) (QFrac.inv b) := by
  unfold QFrac.eqv at hab
  unfold QFrac.inv
  cases ha : a.num with
  | ofNat n =>
    cases n with
    | zero =>
      cases hb : b.num with
      | ofNat m =>
        cases m with
        | zero => exact QFrac.eqv_refl QFrac.zero
        | succ m' =>
          rw [ha, hb] at hab
          have h0 : Int.ofNat 0 * Int.ofNat b.den = 0 := Int.zero_mul _
          rw [h0] at hab
          have hpos : (0 : Int) < Int.ofNat (m' + 1) * Int.ofNat a.den :=
            Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ m')) (QFrac.den_int_pos a)
          rw [← hab] at hpos
          exact False.elim (Int.lt_irrefl 0 hpos)
      | negSucc m' =>
        rw [ha, hb] at hab
        have h0 : Int.ofNat 0 * Int.ofNat b.den = 0 := Int.zero_mul _
        rw [h0] at hab
        have hneg : Int.negSucc m' * Int.ofNat a.den < 0 :=
          Int.mul_neg_of_neg_of_pos (Int.negSucc_lt_zero m') (QFrac.den_int_pos a)
        rw [← hab] at hneg
        exact False.elim (Int.lt_irrefl 0 hneg)
    | succ n' =>
      cases hb : b.num with
      | ofNat m =>
        cases m with
        | zero =>
          rw [ha, hb] at hab
          have h0 : Int.ofNat 0 * Int.ofNat a.den = 0 := Int.zero_mul _
          rw [h0] at hab
          have hpos : (0 : Int) < Int.ofNat (n' + 1) * Int.ofNat b.den :=
            Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ n')) (QFrac.den_int_pos b)
          rw [hab] at hpos
          exact False.elim (Int.lt_irrefl 0 hpos)
        | succ m' =>
          unfold QFrac.eqv
          rw [ha, hb] at hab
          rw [Int.mul_comm (Int.ofNat a.den), Int.mul_comm (Int.ofNat b.den)]
          exact hab.symm
      | negSucc m' =>
        rw [ha, hb] at hab
        have hpos : (0 : Int) < Int.ofNat (n' + 1) * Int.ofNat b.den :=
          Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ n')) (QFrac.den_int_pos b)
        have hneg : Int.negSucc m' * Int.ofNat a.den < 0 :=
          Int.mul_neg_of_neg_of_pos (Int.negSucc_lt_zero m') (QFrac.den_int_pos a)
        rw [hab] at hpos
        exact False.elim (Int.lt_irrefl 0 (Int.lt_trans hpos hneg))
  | negSucc n' =>
    cases hb : b.num with
    | ofNat m =>
      cases m with
      | zero =>
        rw [ha, hb] at hab
        have h0 : Int.ofNat 0 * Int.ofNat a.den = 0 := Int.zero_mul _
        rw [h0] at hab
        have hneg : Int.negSucc n' * Int.ofNat b.den < 0 :=
          Int.mul_neg_of_neg_of_pos (Int.negSucc_lt_zero n') (QFrac.den_int_pos b)
        rw [hab] at hneg
        exact False.elim (Int.lt_irrefl 0 hneg)
      | succ m' =>
        rw [ha, hb] at hab
        have hneg : Int.negSucc n' * Int.ofNat b.den < 0 :=
          Int.mul_neg_of_neg_of_pos (Int.negSucc_lt_zero n') (QFrac.den_int_pos b)
        have hpos : (0 : Int) < Int.ofNat (m' + 1) * Int.ofNat a.den :=
          Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ m')) (QFrac.den_int_pos a)
        rw [hab] at hneg
        exact False.elim (Int.lt_irrefl 0 (Int.lt_trans hpos hneg))
    | negSucc m' =>
      unfold QFrac.eqv
      rw [ha, hb] at hab
      have hns : ∀ k : Nat, Int.negSucc k = -(Int.ofNat (k + 1)) := fun _ => rfl
      rw [hns n', hns m', Int.neg_mul, Int.neg_mul] at hab
      have hpos_eq : Int.ofNat (n' + 1) * Int.ofNat b.den = Int.ofNat (m' + 1) * Int.ofNat a.den :=
        Int.neg_inj.mp hab
      rw [Int.neg_mul, Int.neg_mul, Int.mul_comm (Int.ofNat a.den), Int.mul_comm (Int.ofNat b.den), hpos_eq]

theorem QFrac.lt_resp_left (a a' b : QFrac) (ha : QFrac.eqv a a') (hlt : QFrac.lt a b) :
    QFrac.lt a' b := by
  unfold QFrac.eqv at ha
  unfold QFrac.lt at hlt ⊢
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat a'.den <
      (b.num * Int.ofNat a.den) * Int.ofNat a'.den :=
    Int.mul_lt_mul_of_pos_right hlt (QFrac.den_int_pos a')
  have hL : (a.num * Int.ofNat b.den) * Int.ofNat a'.den =
      (a'.num * Int.ofNat b.den) * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a'.den),
        ← Int.mul_assoc, ha, Int.mul_assoc,
        Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den), ← Int.mul_assoc]
  have hR : (b.num * Int.ofNat a.den) * Int.ofNat a'.den =
      (b.num * Int.ofNat a'.den) * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat a'.den), ← Int.mul_assoc]
  rw [hL, hR] at h1
  exact Int.lt_of_mul_lt_mul_right h1 (Int.le_of_lt (QFrac.den_int_pos a))

theorem QFrac.lt_resp_right (a b b' : QFrac) (hb : QFrac.eqv b b') (hlt : QFrac.lt a b) :
    QFrac.lt a b' := by
  unfold QFrac.eqv at hb
  unfold QFrac.lt at hlt ⊢
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat b'.den <
      (b.num * Int.ofNat a.den) * Int.ofNat b'.den :=
    Int.mul_lt_mul_of_pos_right hlt (QFrac.den_int_pos b')
  have hL : (a.num * Int.ofNat b.den) * Int.ofNat b'.den =
      (a.num * Int.ofNat b'.den) * Int.ofNat b.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat b'.den), ← Int.mul_assoc]
  have hR : (b.num * Int.ofNat a.den) * Int.ofNat b'.den =
      (b'.num * Int.ofNat a.den) * Int.ofNat b.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat b'.den),
        ← Int.mul_assoc, hb, Int.mul_assoc,
        Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
  rw [hL, hR] at h1
  exact Int.lt_of_mul_lt_mul_right h1 (Int.le_of_lt (QFrac.den_int_pos b))

/-- Pure-`Init` constructive rational numbers `Q` as `Quot QFrac.eqv` (0 `Classical.choice`). -/
abbrev QRat : Type := Quot QFrac.eqv

def QRat.mk (n : Int) (d : Nat) (hd : 0 < d) : QRat :=
  Quot.mk QFrac.eqv ⟨n, d, hd⟩

theorem qrat_exact (a b : QFrac)
    (h : Quot.mk QFrac.eqv a = Quot.mk QFrac.eqv b) : QFrac.eqv a b := by
  let f : QRat → Prop := Quot.lift (fun x => QFrac.eqv a x) (by
    intro x y hxy
    exact propext ⟨fun hax => QFrac.eqv_trans a x y hax hxy,
                   fun hay => QFrac.eqv_trans a y x hay (QFrac.eqv_symm x y hxy)⟩)
  have ha : f (Quot.mk QFrac.eqv a) := QFrac.eqv_refl a
  rw [h] at ha
  exact ha

def QRat.zero : QRat := Quot.mk QFrac.eqv QFrac.zero
def QRat.one : QRat := Quot.mk QFrac.eqv QFrac.one

def QRat.add : QRat → QRat → QRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk QFrac.eqv (QFrac.add a b))
      (fun b b' hb => Quot.sound (QFrac.add_resp_right a b b' hb)))
    (fun a a' ha => funext (fun y => by
      induction y using Quot.ind with
      | _ b => exact Quot.sound (QFrac.add_resp_left a a' b ha)))

def QRat.neg : QRat → QRat :=
  Quot.lift (fun a => Quot.mk QFrac.eqv (QFrac.neg a))
    (fun a a' ha => Quot.sound (QFrac.neg_resp a a' ha))

def QRat.mul : QRat → QRat → QRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk QFrac.eqv (QFrac.mul a b))
      (fun b b' hb => Quot.sound (QFrac.mul_resp_right a b b' hb)))
    (fun a a' ha => funext (fun y => by
      induction y using Quot.ind with
      | _ b => exact Quot.sound (QFrac.mul_resp_left a a' b ha)))

def QRat.inv : QRat → QRat :=
  Quot.lift (fun a => Quot.mk QFrac.eqv (QFrac.inv a))
    (fun a a' ha => Quot.sound (QFrac.inv_resp a a' ha))

def QRat.lt : QRat → QRat → Prop :=
  Quot.lift
    (fun a => Quot.lift (fun b => QFrac.lt a b)
      (fun b b' hb => propext ⟨QFrac.lt_resp_right a b b' hb,
                               QFrac.lt_resp_right a b' b (QFrac.eqv_symm b b' hb)⟩))
    (fun a a' ha => funext (fun y => by
      induction y using Quot.ind with
      | _ b => exact propext ⟨QFrac.lt_resp_left a a' b ha,
                              QFrac.lt_resp_left a' a b (QFrac.eqv_symm a a' ha)⟩))

/-- Constructive rational field `qField : OrderedCharZeroField`, proving satisfiability
    without `Classical.choice`. -/
def qField : OrderedCharZeroField where
  R := QRat
  zero := QRat.zero
  one := QRat.one
  add := QRat.add
  neg := QRat.neg
  mul := QRat.mul
  inv := QRat.inv
  lt := QRat.lt
  add_comm := by
    intro x y
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b => exact Quot.sound (QFrac.add_comm_eqv a b)
  add_assoc := by
    intro x y z
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          apply Quot.sound
          change ((a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat c.den +
            c.num * Int.ofNat (a.den * b.den)) * Int.ofNat (a.den * (b.den * c.den)) =
            (a.num * Int.ofNat (b.den * c.den) +
            (b.num * Int.ofNat c.den + c.num * Int.ofNat b.den) * Int.ofNat a.den) *
            Int.ofNat (a.den * b.den * c.den)
          have hden : Int.ofNat (a.den * (b.den * c.den)) = Int.ofNat (a.den * b.den * c.den) := by
            rw [Nat.mul_assoc]
          rw [hden]
          apply congrArg (fun u => u * Int.ofNat (a.den * b.den * c.den))
          rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul,
              Int.mul_assoc a.num, Int.mul_assoc b.num, Int.mul_assoc b.num,
              Int.mul_assoc c.num, Int.add_assoc,
              Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den),
              Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den)]
  zero_add := by
    intro x
    induction x using Quot.ind with
    | _ a =>
      apply Quot.sound
      change (0 * Int.ofNat a.den + a.num * 1) * Int.ofNat a.den =
        a.num * Int.ofNat (1 * a.den)
      rw [Int.zero_mul, Int.zero_add, Int.mul_one, Nat.one_mul]
  add_neg := by
    intro x
    induction x using Quot.ind with
    | _ a =>
      apply Quot.sound
      change (a.num * Int.ofNat a.den + (-a.num) * Int.ofNat a.den) * 1 =
        0 * Int.ofNat (a.den * a.den)
      rw [Int.neg_mul, Int.add_right_neg, Int.zero_mul, Int.zero_mul]
  mul_comm := by
    intro x y
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b => exact Quot.sound (QFrac.mul_comm_eqv a b)
  mul_assoc := by
    intro x y z
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          apply Quot.sound
          change (a.num * b.num * c.num) * Int.ofNat (a.den * (b.den * c.den)) =
            (a.num * (b.num * c.num)) * Int.ofNat (a.den * b.den * c.den)
          rw [Int.mul_assoc a.num b.num c.num, Nat.mul_assoc]
  one_mul := by
    intro x
    induction x using Quot.ind with
    | _ a =>
      apply Quot.sound
      change (1 * a.num) * Int.ofNat a.den = a.num * Int.ofNat (1 * a.den)
      rw [Int.one_mul, Nat.one_mul]
  left_distrib := by
    intro x y z
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          apply Quot.sound
          change (a.num * (b.num * Int.ofNat c.den + c.num * Int.ofNat b.den)) *
            Int.ofNat (a.den * b.den * (a.den * c.den)) =
            (a.num * b.num * Int.ofNat (a.den * c.den) +
            a.num * c.num * Int.ofNat (a.den * b.den)) *
            Int.ofNat (a.den * (b.den * c.den))
          rw [Int.mul_add, QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq,
              QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul]
          have h1 : a.num * (b.num * Int.ofNat c.den) *
              (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den)) =
              a.num * b.num * (Int.ofNat a.den * Int.ofNat c.den) *
              (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
            rw [← Int.mul_assoc a.num b.num (Int.ofNat c.den)]
            have ha : Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den) =
                (Int.ofNat a.den * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat b.den) :=
              Int.mul_comm _ _
            rw [ha, Int.mul_assoc (a.num * b.num) (Int.ofNat c.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den)),
                Int.mul_assoc (Int.ofNat a.den * Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat c.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den),
                ← Int.mul_assoc (a.num * b.num)]
          have h2 : a.num * (c.num * Int.ofNat b.den) *
              (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den)) =
              a.num * c.num * (Int.ofNat a.den * Int.ofNat b.den) *
              (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
            rw [← Int.mul_assoc a.num c.num (Int.ofNat b.den),
                Int.mul_assoc (a.num * c.num) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den)),
                Int.mul_assoc (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat b.den),
                ← Int.mul_assoc (a.num * c.num)]
          rw [h1, h2]
  mul_inv_cancel := by
    intro x hx
    induction x using Quot.ind with
    | _ a =>
      have hne : a.num ≠ 0 := by
        intro hz
        apply hx
        apply Quot.sound
        change a.num * Int.ofNat 1 = 0 * Int.ofNat a.den
        rw [hz, Int.zero_mul, Int.zero_mul]
      apply Quot.sound
      change QFrac.eqv (QFrac.mul a (QFrac.inv a)) QFrac.one
      cases ha : a.num with
      | ofNat n =>
        cases n with
        | zero => exact False.elim (hne ha)
        | succ n' =>
          have hinv : QFrac.inv a = ⟨Int.ofNat a.den, n' + 1, Nat.zero_lt_succ n'⟩ := by
            unfold QFrac.inv
            rw [ha]
          rw [hinv]
          change (a.num * Int.ofNat a.den) * 1 = 1 * Int.ofNat (a.den * (n' + 1))
          rw [ha, QFrac.ofNat_mul_eq, Int.mul_one, Int.one_mul, Int.mul_comm]
      | negSucc n' =>
        have hinv : QFrac.inv a = ⟨-(Int.ofNat a.den), n' + 1, Nat.zero_lt_succ n'⟩ := by
          unfold QFrac.inv
          rw [ha]
        rw [hinv]
        change (a.num * (-(Int.ofNat a.den))) * 1 = 1 * Int.ofNat (a.den * (n' + 1))
        rw [ha, QFrac.ofNat_mul_eq, Int.mul_one, Int.one_mul]
        have hns : Int.negSucc n' = -(Int.ofNat (n' + 1)) := rfl
        rw [hns, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_comm]
  zero_lt_one := by
    change (0 : Int) * 1 < 1 * 1
    omega
  lt_irrefl := by
    intro x h
    induction x using Quot.ind with
    | _ a =>
      change a.num * Int.ofNat a.den < a.num * Int.ofNat a.den at h
      omega
  lt_trans := by
    intro x y z hxy hyz
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          change a.num * Int.ofNat b.den < b.num * Int.ofNat a.den at hxy
          change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hyz
          change a.num * Int.ofNat c.den < c.num * Int.ofNat a.den
          have h1 : (a.num * Int.ofNat b.den) * Int.ofNat c.den <
              (b.num * Int.ofNat a.den) * Int.ofNat c.den :=
            Int.mul_lt_mul_of_pos_right hxy (QFrac.den_int_pos c)
          have h2 : (b.num * Int.ofNat c.den) * Int.ofNat a.den <
              (c.num * Int.ofNat b.den) * Int.ofNat a.den :=
            Int.mul_lt_mul_of_pos_right hyz (QFrac.den_int_pos a)
          have hmid : (b.num * Int.ofNat a.den) * Int.ofNat c.den =
              (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den), ← Int.mul_assoc]
          have h3 : (a.num * Int.ofNat b.den) * Int.ofNat c.den <
              (c.num * Int.ofNat b.den) * Int.ofNat a.den := by
            rw [hmid] at h1
            exact Int.lt_trans h1 h2
          have hL : (a.num * Int.ofNat b.den) * Int.ofNat c.den =
              (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat c.den), ← Int.mul_assoc]
          have hR : (c.num * Int.ofNat b.den) * Int.ofNat a.den =
              (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
          rw [hL, hR] at h3
          exact Int.lt_of_mul_lt_mul_right h3 (Int.le_of_lt (QFrac.den_int_pos b))
  lt_add_left := by
    intro x y z hyz
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hyz
          change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (a.den * c.den) <
            (a.num * Int.ofNat c.den + c.num * Int.ofNat a.den) * Int.ofNat (a.den * b.den)
          rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul]
          have heq : a.num * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den) =
              a.num * Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den) := by
            rw [Int.mul_assoc a.num, Int.mul_assoc a.num,
                ← Int.mul_assoc (Int.ofNat b.den), Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den),
                Int.mul_comm (Int.ofNat b.den) (Int.ofNat c.den),
                ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
                Int.mul_assoc (Int.ofNat c.den) (Int.ofNat a.den) (Int.ofNat b.den)]
          have hpos_a2 : (0 : Int) < Int.ofNat a.den * Int.ofNat a.den :=
            Int.mul_pos (QFrac.den_int_pos a) (QFrac.den_int_pos a)
          have hlt2 : (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat a.den) <
              (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat a.den) :=
            Int.mul_lt_mul_of_pos_right hyz hpos_a2
          have hL : b.num * Int.ofNat a.den * (Int.ofNat a.den * Int.ofNat c.den) =
              (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat a.den) := by
            rw [Int.mul_assoc b.num, ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat a.den),
                Int.mul_comm (Int.ofNat a.den * Int.ofNat a.den) (Int.ofNat c.den), ← Int.mul_assoc]
          have hR : c.num * Int.ofNat a.den * (Int.ofNat a.den * Int.ofNat b.den) =
              (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat a.den) := by
            rw [Int.mul_assoc c.num, ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat a.den),
                Int.mul_comm (Int.ofNat a.den * Int.ofNat a.den) (Int.ofNat b.den), ← Int.mul_assoc]
          rw [heq, hL, hR]
          exact Int.add_lt_add_left hlt2 _
  lt_mul_pos := by
    intro x y hx hy
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        change (0 : Int) * Int.ofNat a.den < a.num * 1 at hx
        change (0 : Int) * Int.ofNat b.den < b.num * 1 at hy
        change (0 : Int) * Int.ofNat (a.den * b.den) < (a.num * b.num) * 1
        rw [Int.zero_mul, Int.mul_one] at hx hy ⊢
        exact Int.mul_pos hx hy
  lt_total := by
    intro x y
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        change a.num * Int.ofNat b.den < b.num * Int.ofNat a.den ∨
          Quot.mk QFrac.eqv a = Quot.mk QFrac.eqv b ∨
          b.num * Int.ofNat a.den < a.num * Int.ofNat b.den
        rcases Int.lt_trichotomy (a.num * Int.ofNat b.den) (b.num * Int.ofNat a.den) with h1 | h2 | h3
        · exact Or.inl h1
        · exact Or.inr (Or.inl (Quot.sound h2))
        · exact Or.inr (Or.inr h3)

def QRat.ofInt (z : Int) : qField.R :=
  Quot.mk QFrac.eqv ⟨z, 1, Nat.zero_lt_one⟩

theorem qrat_ofInt_zero : QRat.ofInt 0 = qField.zero := rfl

theorem qrat_ofInt_one : QRat.ofInt 1 = qField.one := rfl

theorem qrat_ofInt_add (a b : Int) :
    qField.add (QRat.ofInt a) (QRat.ofInt b) = QRat.ofInt (a + b) := by
  apply Quot.sound
  change (a * 1 + b * 1) * 1 = (a + b) * 1
  rw [Int.mul_one, Int.mul_one, Int.mul_one, Int.mul_one]

theorem qrat_ofInt_neg (a : Int) :
    qField.neg (QRat.ofInt a) = QRat.ofInt (-a) :=
  rfl

theorem qrat_ofInt_mul (a b : Int) :
    qField.mul (QRat.ofInt a) (QRat.ofInt b) = QRat.ofInt (a * b) := by
  apply Quot.sound
  change (a * b) * 1 = (a * b) * 1
  rfl

theorem qrat_ofInt_sub (a b : Int) :
    qField.sub (QRat.ofInt a) (QRat.ofInt b) = QRat.ofInt (a - b) := by
  unfold OrderedCharZeroField.sub
  rw [qrat_ofInt_neg, qrat_ofInt_add]
  rfl

theorem qrat_ofInt_lt (a b : Int) (h : a < b) :
    qField.lt (QRat.ofInt a) (QRat.ofInt b) := by
  change a * 1 < b * 1
  rw [Int.mul_one, Int.mul_one]
  exact h

theorem qrat_ofInt_ne (a b : Int) (h : a ≠ b) :
    QRat.ofInt a ≠ QRat.ofInt b := by
  intro heq
  have h1 := qrat_exact ⟨a, 1, by omega⟩ ⟨b, 1, by omega⟩ heq
  change a * 1 = b * 1 at h1
  rw [Int.mul_one, Int.mul_one] at h1
  exact h h1

-- ==========================================================================
-- Part 2: Finite Sums, Kronecker Delta, Dot Products, & Matrix Algebra
-- ==========================================================================

/-- Pure-`Init` finite sum over `Fin n`. -/
def finSum (F : OrderedCharZeroField) : (n : Nat) → (Fin n → F.R) → F.R
  | 0, _ => F.zero
  | n + 1, f => F.add (finSum F n (fun i => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_congr (F : OrderedCharZeroField) :
    (n : Nat) → (f g : Fin n → F.R) → (∀ i, f i = g i) →
    finSum F n f = finSum F n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    unfold finSum
    have ih := finSum_congr F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    rw [ih, h ⟨n, Nat.lt_succ_self n⟩]

theorem finSum_zero (F : OrderedCharZeroField) :
    (n : Nat) → finSum F n (fun _ => F.zero) = F.zero
  | 0 => rfl
  | n + 1 => by
    unfold finSum
    rw [finSum_zero F n, F.zero_add]

theorem finSum_add (F : OrderedCharZeroField) :
    (n : Nat) → (f g : Fin n → F.R) →
    finSum F n (fun i => F.add (f i) (g i)) = F.add (finSum F n f) (finSum F n g)
  | 0, _, _ => (F.zero_add F.zero).symm
  | n + 1, f, g => by
    unfold finSum
    rw [finSum_add F n (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [F.add_assoc, ← F.add_assoc (finSum F n (fun i => g i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩),
        F.add_comm (finSum F n (fun i => g i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩),
        F.add_assoc (f ⟨n, Nat.lt_succ_self n⟩), ← F.add_assoc]

theorem finSum_smul (F : OrderedCharZeroField) (c : F.R) :
    (n : Nat) → (f : Fin n → F.R) →
    finSum F n (fun i => F.mul c (f i)) = F.mul c (finSum F n f)
  | 0, _ => (F.mul_zero c).symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_smul F c n (fun i => f i.castSucc), ← F.left_distrib]

theorem finSum_smul_right (F : OrderedCharZeroField) (c : F.R) (n : Nat) (f : Fin n → F.R) :
    finSum F n (fun i => F.mul (f i) c) = F.mul (finSum F n f) c := by
  have h1 : finSum F n (fun i => F.mul (f i) c) = finSum F n (fun i => F.mul c (f i)) :=
    finSum_congr F n _ _ (fun i => F.mul_comm (f i) c)
  rw [h1, finSum_smul, F.mul_comm]

theorem finSum_neg (F : OrderedCharZeroField) :
    (n : Nat) → (f : Fin n → F.R) →
    finSum F n (fun i => F.neg (f i)) = F.neg (finSum F n f)
  | 0, _ => F.neg_zero.symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_neg F n (fun i => f i.castSucc), ← F.neg_add_distrib]

theorem finSum_sub (F : OrderedCharZeroField) (n : Nat) (f g : Fin n → F.R) :
    finSum F n (fun i => F.sub (f i) (g i)) = F.sub (finSum F n f) (finSum F n g) := by
  unfold OrderedCharZeroField.sub
  rw [finSum_add, finSum_neg]

theorem finSum_const (F : OrderedCharZeroField) (c : F.R) :
    (n : Nat) → finSum F n (fun _ => c) = F.mul (F.ofNat n) c
  | 0 => (F.zero_mul c).symm
  | n + 1 => by
    unfold finSum OrderedCharZeroField.ofNat
    rw [finSum_const F c n, F.right_distrib, F.one_mul]

theorem finSum_nonneg (F : OrderedCharZeroField) :
    (n : Nat) → (f : Fin n → F.R) → (∀ i, F.le F.zero (f i)) →
    F.le F.zero (finSum F n f)
  | 0, _, _ => Or.inr rfl
  | n + 1, f, h => by
    unfold finSum
    exact F.add_nonneg _ _ (finSum_nonneg F n (fun i => f i.castSucc) (fun i => h i.castSucc))
      (h ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_le_finSum (F : OrderedCharZeroField) :
    (n : Nat) → (f g : Fin n → F.R) → (∀ i, F.le (f i) (g i)) →
    F.le (finSum F n f) (finSum F n g)
  | 0, _, _, _ => Or.inr rfl
  | n + 1, f, g, h => by
    unfold finSum
    exact F.add_le_add _ _ _ _
      (finSum_le_finSum F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc))
      (h ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_ge_term (F : OrderedCharZeroField) :
    (n : Nat) → (f : Fin n → F.R) → (∀ i, F.le F.zero (f i)) → (k : Fin n) →
    F.le (f k) (finSum F n f)
  | 0, _, _, k => Fin.elim0 k
  | n + 1, f, hnonneg, k => by
    unfold finSum
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ k.isLt) with hlt | heq
    · have hk : k = (⟨k.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
      rw [hk]
      exact F.add_le_of_le_of_nonneg _ _ _
        (finSum_ge_term F n (fun i => f i.castSucc) (fun i => hnonneg i.castSucc) ⟨k.val, hlt⟩)
        (hnonneg ⟨n, Nat.lt_succ_self n⟩)
    · have hk : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext heq
      rw [hk, F.add_comm]
      exact F.add_le_of_le_of_nonneg _ _ _
        (F.le_refl _)
        (finSum_nonneg F n (fun i => f i.castSucc) (fun i => hnonneg i.castSucc))

theorem finSum_ge_two_terms (F : OrderedCharZeroField) :
    (n : Nat) → (f : Fin n → F.R) → (∀ i, F.le F.zero (f i)) →
    (p q : Fin n) → p ≠ q →
    F.le (F.add (f p) (f q)) (finSum F n f)
  | 0, _, _, p, _, _ => Fin.elim0 p
  | n + 1, f, hnonneg, p, q, hne => by
    unfold finSum
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ p.isLt) with hplt | hpeq
    · rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ q.isLt) with hqlt | hqeq
      · have hp : p = (⟨p.val, hplt⟩ : Fin n).castSucc := Fin.ext rfl
        have hq : q = (⟨q.val, hqlt⟩ : Fin n).castSucc := Fin.ext rfl
        have hne' : (⟨p.val, hplt⟩ : Fin n) ≠ ⟨q.val, hqlt⟩ := by
          intro he
          apply hne
          rw [hp, hq, he]
        rw [hp, hq]
        exact F.add_le_of_le_of_nonneg _ _ _
          (finSum_ge_two_terms F n (fun i => f i.castSucc) (fun i => hnonneg i.castSucc)
            ⟨p.val, hplt⟩ ⟨q.val, hqlt⟩ hne')
          (hnonneg ⟨n, Nat.lt_succ_self n⟩)
      · have hp : p = (⟨p.val, hplt⟩ : Fin n).castSucc := Fin.ext rfl
        have hq : q = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hqeq
        rw [hp, hq]
        exact F.le_add_right _ _ _
          (finSum_ge_term F n (fun i => f i.castSucc) (fun i => hnonneg i.castSucc) ⟨p.val, hplt⟩)
    · rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ q.isLt) with hqlt | hqeq
      · have hp : p = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hpeq
        have hq : q = (⟨q.val, hqlt⟩ : Fin n).castSucc := Fin.ext rfl
        rw [hp, hq, F.add_comm]
        exact F.le_add_right _ _ _
          (finSum_ge_term F n (fun i => f i.castSucc) (fun i => hnonneg i.castSucc) ⟨q.val, hqlt⟩)
      · exact False.elim (hne (Fin.ext (by omega)))

theorem finSum_swap (F : OrderedCharZeroField) :
    (m n : Nat) → (g : Fin m → Fin n → F.R) →
    finSum F m (fun i => finSum F n (fun j => g i j)) =
    finSum F n (fun j => finSum F m (fun i => g i j))
  | 0, n, _ => (finSum_zero F n).symm
  | m + 1, n, g => by
    change F.add (finSum F m (fun i => finSum F n (fun j => g i.castSucc j)))
                 (finSum F n (fun j => g ⟨m, Nat.lt_succ_self m⟩ j)) =
      finSum F n (fun j => F.add (finSum F m (fun i => g i.castSucc j))
                                 (g ⟨m, Nat.lt_succ_self m⟩ j))
    rw [finSum_swap F m n (fun i j => g i.castSucc j)]
    rw [← finSum_add F n (fun j => finSum F m (fun i => g i.castSucc j))
                          (fun j => g ⟨m, Nat.lt_succ_self m⟩ j)]

/-- Kronecker delta `delta_{ij}` on `Fin n`. -/
def kronDelta (F : OrderedCharZeroField) {n : Nat} (i j : Fin n) : F.R :=
  match Nat.decEq i.val j.val with
  | isTrue _ => F.one
  | isFalse _ => F.zero

theorem kronDelta_self (F : OrderedCharZeroField) {n : Nat} (i : Fin n) :
    kronDelta F i i = F.one := by
  unfold kronDelta
  cases h : Nat.decEq i.val i.val with
  | isTrue _ => rfl
  | isFalse hne => exact False.elim (hne rfl)

theorem kronDelta_ne (F : OrderedCharZeroField) {n : Nat} (i j : Fin n) (hne : i ≠ j) :
    kronDelta F i j = F.zero := by
  unfold kronDelta
  cases h : Nat.decEq i.val j.val with
  | isTrue heq => exact False.elim (hne (Fin.ext heq))
  | isFalse _ => rfl

theorem kronDelta_symm (F : OrderedCharZeroField) {n : Nat} (i j : Fin n) :
    kronDelta F i j = kronDelta F j i := by
  unfold kronDelta
  cases h1 : Nat.decEq i.val j.val with
  | isTrue h =>
    cases h2 : Nat.decEq j.val i.val with
    | isTrue _ => rfl
    | isFalse hne => exact False.elim (hne h.symm)
  | isFalse h =>
    cases h2 : Nat.decEq j.val i.val with
    | isTrue heq => exact False.elim (h heq.symm)
    | isFalse _ => rfl

theorem finSum_kronDelta_left (F : OrderedCharZeroField) :
    (n : Nat) → (k : Fin n) → (f : Fin n → F.R) →
    finSum F n (fun i => F.mul (kronDelta F i k) (f i)) = f k
  | 0, k, _ => Fin.elim0 k
  | n + 1, k, f => by
    change F.add (finSum F n (fun i => F.mul (kronDelta F i.castSucc k) (f i.castSucc)))
                 (F.mul (kronDelta F ⟨n, Nat.lt_succ_self n⟩ k) (f ⟨n, Nat.lt_succ_self n⟩)) = f k
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ k.isLt) with hlt | heq
    · have hk : k = (⟨k.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
      have hlast : kronDelta F ⟨n, Nat.lt_succ_self n⟩ k = F.zero := by
        apply kronDelta_ne
        intro he
        have hv : n = k.val := congrArg Fin.val he
        omega
      rw [hlast, F.zero_mul, F.add_zero]
      have hpre :
          finSum F n (fun i => F.mul (kronDelta F i.castSucc k) (f i.castSucc)) =
          finSum F n (fun i => F.mul (kronDelta F i ⟨k.val, hlt⟩) (f i.castSucc)) := by
        apply finSum_congr
        intro i
        apply congrArg (fun t => F.mul t (f i.castSucc))
        unfold kronDelta
        cases h1 : Nat.decEq i.castSucc.val k.val with
        | isTrue he =>
          cases h2 : Nat.decEq i.val (⟨k.val, hlt⟩ : Fin n).val with
          | isTrue _ => rfl
          | isFalse hne => exact False.elim (hne he)
        | isFalse hne =>
          cases h2 : Nat.decEq i.val (⟨k.val, hlt⟩ : Fin n).val with
          | isTrue he => exact False.elim (hne he)
          | isFalse _ => rfl
      rw [hpre, finSum_kronDelta_left F n ⟨k.val, hlt⟩ (fun i => f i.castSucc), ← hk]
    · have hk : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext heq
      have hpre :
          finSum F n (fun i => F.mul (kronDelta F i.castSucc k) (f i.castSucc)) = F.zero := by
        have hz :
            finSum F n (fun i => F.mul (kronDelta F i.castSucc k) (f i.castSucc)) =
            finSum F n (fun _ => F.zero) := by
          apply finSum_congr
          intro i
          have hne : i.castSucc ≠ k := by
            intro he
            have hv : i.val = k.val := congrArg Fin.val he
            omega
          rw [kronDelta_ne F i.castSucc k hne, F.zero_mul]
        rw [hz, finSum_zero]
      rw [hpre, F.zero_add, ← hk, kronDelta_self, F.one_mul]

theorem finSum_kronDelta_right (F : OrderedCharZeroField) (n : Nat) (k : Fin n)
    (f : Fin n → F.R) :
    finSum F n (fun i => F.mul (f i) (kronDelta F k i)) = f k := by
  have h1 : finSum F n (fun i => F.mul (f i) (kronDelta F k i)) =
      finSum F n (fun i => F.mul (kronDelta F i k) (f i)) := by
    apply finSum_congr
    intro i
    rw [F.mul_comm, kronDelta_symm]
  rw [h1, finSum_kronDelta_left]

def dotProd (F : OrderedCharZeroField) (n : Nat) (u v : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (u i) (v i))

def sqNorm (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R) : F.R :=
  dotProd F n x x

theorem dotProd_comm (F : OrderedCharZeroField) (n : Nat) (u v : Fin n → F.R) :
    dotProd F n u v = dotProd F n v u := by
  unfold dotProd
  exact finSum_congr F n _ _ (fun i => F.mul_comm (u i) (v i))

theorem sqNorm_nonneg (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R) :
    F.le F.zero (sqNorm F n x) := by
  unfold sqNorm dotProd
  exact finSum_nonneg F n _ (fun i => F.sq_nonneg (x i))

-- ==========================================================================
-- Part 3: Finite-Dimensional Matrix Algebra & Frobenius Isometry
-- ==========================================================================

abbrev Mat (F : OrderedCharZeroField) (m n : Nat) : Type :=
  Fin m → Fin n → F.R

def matTranspose (F : OrderedCharZeroField) {m n : Nat} (A : Mat F m n) : Mat F n m :=
  fun i j => A j i

def matMul (F : OrderedCharZeroField) (m d n : Nat)
    (A : Mat F m d) (B : Mat F d n) : Mat F m n :=
  fun i k => finSum F d (fun j => F.mul (A i j) (B j k))

def matId (F : OrderedCharZeroField) (d : Nat) : Mat F d d :=
  fun i j => kronDelta F i j

def matAdd (F : OrderedCharZeroField) {m n : Nat} (A B : Mat F m n) : Mat F m n :=
  fun i j => F.add (A i j) (B i j)

def matSub (F : OrderedCharZeroField) {m n : Nat} (A B : Mat F m n) : Mat F m n :=
  fun i j => F.sub (A i j) (B i j)

def matScale (F : OrderedCharZeroField) {m n : Nat} (s : F.R) (A : Mat F m n) : Mat F m n :=
  fun i j => F.mul s (A i j)

def matDiag (F : OrderedCharZeroField) (d : Nat) (diag : Fin d → F.R) : Mat F d d :=
  fun i j => F.mul (diag i) (kronDelta F i j)

def matVec (F : OrderedCharZeroField) (m n : Nat) (A : Mat F m n) (x : Fin n → F.R) :
    Fin m → F.R :=
  fun i => finSum F n (fun j => F.mul (A i j) (x j))

def frobSq (F : OrderedCharZeroField) (m n : Nat) (M : Mat F m n) : F.R :=
  finSum F m (fun i => finSum F n (fun j => F.mul (M i j) (M i j)))

def HasOrthonormalCols (F : OrderedCharZeroField) (m d : Nat) (U : Mat F m d) : Prop :=
  ∀ a b : Fin d, matMul F d m d (matTranspose F U) U a b = matId F d a b

def IsOrthogonal (F : OrderedCharZeroField) (d : Nat) (R : Mat F d d) : Prop :=
  HasOrthonormalCols F d d R ∧
  (∀ a b : Fin d, matMul F d d d R (matTranspose F R) a b = matId F d a b)

def IsInvertiblePair (F : OrderedCharZeroField) (d : Nat) (A Ainv : Mat F d d) : Prop :=
  (∀ i j : Fin d, matMul F d d d A Ainv i j = matId F d i j) ∧
  (∀ i j : Fin d, matMul F d d d Ainv A i j = matId F d i j)

theorem matTranspose_transpose (F : OrderedCharZeroField) {m n : Nat} (A : Mat F m n) :
    matTranspose F (matTranspose F A) = A :=
  rfl

theorem matTranspose_mul (F : OrderedCharZeroField) (m d n : Nat)
    (A : Mat F m d) (B : Mat F d n) (i : Fin n) (j : Fin m) :
    matTranspose F (matMul F m d n A B) i j =
    matMul F n d m (matTranspose F B) (matTranspose F A) i j := by
  unfold matTranspose matMul
  exact finSum_congr F d _ _ (fun k => F.mul_comm (A j k) (B k i))

theorem matMul_assoc (F : OrderedCharZeroField) (m p q n : Nat)
    (A : Mat F m p) (B : Mat F p q) (C : Mat F q n) (i : Fin m) (l : Fin n) :
    matMul F m q n (matMul F m p q A B) C i l =
    matMul F m p n A (matMul F p q n B C) i l := by
  unfold matMul
  have hL :
      finSum F q (fun k => F.mul (finSum F p (fun j => F.mul (A i j) (B j k))) (C k l)) =
      finSum F q (fun k => finSum F p (fun j => F.mul (A i j) (F.mul (B j k) (C k l)))) := by
    apply finSum_congr
    intro k
    rw [← finSum_smul_right]
    exact finSum_congr F p _ _ (fun j => F.mul_assoc (A i j) (B j k) (C k l))
  have hR :
      finSum F p (fun j => F.mul (A i j) (finSum F q (fun k => F.mul (B j k) (C k l)))) =
      finSum F p (fun j => finSum F q (fun k => F.mul (A i j) (F.mul (B j k) (C k l)))) := by
    apply finSum_congr
    intro j
    rw [← finSum_smul]
  rw [hL, hR, finSum_swap]

theorem matMul_id_right (F : OrderedCharZeroField) (m d : Nat) (A : Mat F m d)
    (i : Fin m) (j : Fin d) :
    matMul F m d d A (matId F d) i j = A i j := by
  unfold matMul matId
  have h : finSum F d (fun k => F.mul (A i k) (kronDelta F k j)) =
      finSum F d (fun k => F.mul (kronDelta F k j) (A i k)) :=
    finSum_congr F d _ _ (fun k => F.mul_comm (A i k) (kronDelta F k j))
  rw [h, finSum_kronDelta_left]

theorem matMul_id_left (F : OrderedCharZeroField) (d n : Nat) (A : Mat F d n)
    (i : Fin d) (j : Fin n) :
    matMul F d d n (matId F d) A i j = A i j := by
  unfold matMul matId
  have h : finSum F d (fun k => F.mul (kronDelta F i k) (A k j)) =
      finSum F d (fun k => F.mul (kronDelta F k i) (A k j)) :=
    finSum_congr F d _ _ (fun k => by rw [kronDelta_symm])
  rw [h, finSum_kronDelta_left]

theorem matMul_congr (F : OrderedCharZeroField) (m d n : Nat)
    (A A' : Mat F m d) (B B' : Mat F d n)
    (hA : ∀ i j, A i j = A' i j) (hB : ∀ j k, B j k = B' j k) (i : Fin m) (k : Fin n) :
    matMul F m d n A B i k = matMul F m d n A' B' i k := by
  unfold matMul
  exact finSum_congr F d _ _ (fun j => by rw [hA i j, hB j k])

theorem matMul_sub_right (F : OrderedCharZeroField) (m d n : Nat)
    (A : Mat F m d) (B C : Mat F d n) (i : Fin m) (k : Fin n) :
    matMul F m d n A (matSub F B C) i k =
    matSub F (matMul F m d n A B) (matMul F m d n A C) i k := by
  unfold matMul matSub
  rw [← finSum_sub]
  exact finSum_congr F d _ _ (fun j => F.mul_sub (A i j) (B j k) (C j k))

theorem matMul_sub_left (F : OrderedCharZeroField) (m d n : Nat)
    (A B : Mat F m d) (C : Mat F d n) (i : Fin m) (k : Fin n) :
    matMul F m d n (matSub F A B) C i k =
    matSub F (matMul F m d n A C) (matMul F m d n B C) i k := by
  unfold matMul matSub
  rw [← finSum_sub]
  exact finSum_congr F d _ _ (fun j => F.sub_mul (A i j) (B i j) (C j k))

theorem matMul_scale_left (F : OrderedCharZeroField) (m d n : Nat)
    (s : F.R) (A : Mat F m d) (B : Mat F d n) (i : Fin m) (k : Fin n) :
    matMul F m d n (matScale F s A) B i k = matScale F s (matMul F m d n A B) i k := by
  unfold matMul matScale
  rw [← finSum_smul]
  exact finSum_congr F d _ _ (fun j => F.mul_assoc s (A i j) (B j k))

theorem matMul_scale_right (F : OrderedCharZeroField) (m d n : Nat)
    (s : F.R) (A : Mat F m d) (B : Mat F d n) (i : Fin m) (k : Fin n) :
    matMul F m d n A (matScale F s B) i k = matScale F s (matMul F m d n A B) i k := by
  unfold matMul matScale
  rw [← finSum_smul]
  exact finSum_congr F d _ _ (fun j => by
    rw [← F.mul_assoc, F.mul_comm (A i j) s, F.mul_assoc])

theorem frobSq_congr (F : OrderedCharZeroField) (m n : Nat) (A B : Mat F m n)
    (h : ∀ i j, A i j = B i j) : frobSq F m n A = frobSq F m n B := by
  unfold frobSq
  exact finSum_congr F m _ _ (fun i => finSum_congr F n _ _ (fun j => by rw [h i j]))

theorem frobSq_zero (F : OrderedCharZeroField) (m n : Nat) :
    frobSq F m n (fun _ _ => F.zero) = F.zero := by
  unfold frobSq
  have h1 : ∀ i : Fin m, finSum F n (fun _ => F.mul F.zero F.zero) = F.zero := fun _ => by
    have h2 : finSum F n (fun _ => F.mul F.zero F.zero) = finSum F n (fun _ => F.zero) :=
      finSum_congr F n _ _ (fun _ => F.mul_zero F.zero)
    rw [h2, finSum_zero]
  rw [finSum_congr F m _ (fun _ => F.zero) h1, finSum_zero]

theorem frobSq_sub_self (F : OrderedCharZeroField) (m n : Nat) (A : Mat F m n) :
    frobSq F m n (matSub F A A) = F.zero := by
  have h : frobSq F m n (matSub F A A) = frobSq F m n (fun _ _ => F.zero) :=
    frobSq_congr F m n _ _ (fun i j => F.sub_self (A i j))
  rw [h, frobSq_zero]

theorem frobSq_transpose (F : OrderedCharZeroField) (m n : Nat) (M : Mat F m n) :
    frobSq F n m (matTranspose F M) = frobSq F m n M := by
  unfold frobSq matTranspose
  exact finSum_swap F n m (fun i j => F.mul (M j i) (M j i))

theorem frobSq_orth_left (F : OrderedCharZeroField) (m d n : Nat)
    (U : Mat F m d) (hU : HasOrthonormalCols F m d U) (M : Mat F d n) :
    frobSq F m n (matMul F m d n U M) = frobSq F d n M := by
  unfold frobSq matMul
  rw [finSum_swap F m n]
  have hcol : ∀ j : Fin n,
      finSum F m (fun i =>
        F.mul (finSum F d (fun a => F.mul (U i a) (M a j)))
              (finSum F d (fun b => F.mul (U i b) (M b j)))) =
      finSum F d (fun a => F.mul (M a j) (M a j)) := by
    intro j
    have h1 :
        finSum F m (fun i =>
          F.mul (finSum F d (fun a => F.mul (U i a) (M a j)))
                (finSum F d (fun b => F.mul (U i b) (M b j)))) =
        finSum F m (fun i =>
          finSum F d (fun a =>
            finSum F d (fun b => F.mul (F.mul (U i a) (U i b)) (F.mul (M a j) (M b j))))) := by
      apply finSum_congr
      intro i
      rw [← finSum_smul_right]
      apply finSum_congr
      intro a
      rw [← finSum_smul]
      apply finSum_congr
      intro b
      rw [F.mul_assoc (U i a) (M a j), ← F.mul_assoc (M a j) (U i b),
          F.mul_comm (M a j) (U i b), F.mul_assoc (U i b) (M a j),
          ← F.mul_assoc (U i a) (U i b)]
    rw [h1, finSum_swap F m d]
    have h2 :
        finSum F d (fun a =>
          finSum F m (fun i =>
            finSum F d (fun b => F.mul (F.mul (U i a) (U i b)) (F.mul (M a j) (M b j))))) =
        finSum F d (fun a =>
          finSum F d (fun b =>
            F.mul (kronDelta F a b) (F.mul (M a j) (M b j)))) := by
      apply finSum_congr
      intro a
      rw [finSum_swap F m d]
      apply finSum_congr
      intro b
      rw [finSum_smul_right]
      have hab : finSum F m (fun i => F.mul (U i a) (U i b)) = kronDelta F a b := hU a b
      rw [hab]
    rw [h2]
    apply finSum_congr
    intro a
    have h3 :
        finSum F d (fun b => F.mul (kronDelta F a b) (F.mul (M a j) (M b j))) =
        finSum F d (fun b => F.mul (kronDelta F b a) (F.mul (M a j) (M b j))) :=
      finSum_congr F d _ _ (fun b => by rw [kronDelta_symm])
    rw [h3, finSum_kronDelta_left F d a (fun b => F.mul (M a j) (M b j))]
  rw [finSum_congr F n _ _ hcol, finSum_swap F n d]

theorem frobSq_orth_right (F : OrderedCharZeroField) (m d n : Nat)
    (M : Mat F m d) (V : Mat F n d) (hV : HasOrthonormalCols F n d V) :
    frobSq F m n (matMul F m d n M (matTranspose F V)) = frobSq F m d M := by
  rw [← frobSq_transpose F m n]
  have htr :
      frobSq F n m (matTranspose F (matMul F m d n M (matTranspose F V))) =
      frobSq F n m (matMul F n d m V (matTranspose F M)) := by
    apply frobSq_congr
    intro i j
    rw [matTranspose_mul]
    rfl
  rw [htr, frobSq_orth_left F n d m V hV (matTranspose F M), frobSq_transpose]

theorem orth_transpose (F : OrderedCharZeroField) (d : Nat) (R : Mat F d d)
    (hR : IsOrthogonal F d R) : IsOrthogonal F d (matTranspose F R) :=
  ⟨hR.2, hR.1⟩

theorem orth_mul (F : OrderedCharZeroField) (d : Nat) (A B : Mat F d d)
    (hA : IsOrthogonal F d A) (hB : IsOrthogonal F d B) :
    IsOrthogonal F d (matMul F d d d A B) := by
  constructor
  · intro i j
    have h1 : matMul F d d d (matTranspose F (matMul F d d d A B)) (matMul F d d d A B) i j =
        matMul F d d d (matMul F d d d (matTranspose F B) (matTranspose F A))
          (matMul F d d d A B) i j :=
      matMul_congr F d d d _ _ _ _ (fun a b => matTranspose_mul F d d d A B a b) (fun _ _ => rfl) i j
    rw [h1, matMul_assoc]
    have h2 : matMul F d d d (matTranspose F B)
        (matMul F d d d (matTranspose F A) (matMul F d d d A B)) i j =
        matMul F d d d (matTranspose F B)
          (matMul F d d d (matMul F d d d (matTranspose F A) A) B) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F d d d d (matTranspose F A) A B a b).symm) i j
    rw [h2]
    have h3 : matMul F d d d (matTranspose F B)
        (matMul F d d d (matMul F d d d (matTranspose F A) A) B) i j =
        matMul F d d d (matTranspose F B) (matMul F d d d (matId F d) B) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F d d d _ _ _ _ hA.1 (fun _ _ => rfl) a b) i j
    rw [h3]
    have h4 : matMul F d d d (matTranspose F B) (matMul F d d d (matId F d) B) i j =
        matMul F d d d (matTranspose F B) B i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl) (fun a b => matMul_id_left F d d B a b) i j
    rw [h4, hB.1]
  · intro i j
    have h1 : matMul F d d d (matMul F d d d A B) (matTranspose F (matMul F d d d A B)) i j =
        matMul F d d d (matMul F d d d A B)
          (matMul F d d d (matTranspose F B) (matTranspose F A)) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl) (fun a b => matTranspose_mul F d d d A B a b) i j
    rw [h1, matMul_assoc]
    have h2 : matMul F d d d A
        (matMul F d d d B (matMul F d d d (matTranspose F B) (matTranspose F A))) i j =
        matMul F d d d A
          (matMul F d d d (matMul F d d d B (matTranspose F B)) (matTranspose F A)) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => (matMul_assoc F d d d d B (matTranspose F B) (matTranspose F A) a b).symm) i j
    rw [h2]
    have h3 : matMul F d d d A
        (matMul F d d d (matMul F d d d B (matTranspose F B)) (matTranspose F A)) i j =
        matMul F d d d A (matMul F d d d (matId F d) (matTranspose F A)) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_congr F d d d _ _ _ _ hB.2 (fun _ _ => rfl) a b) i j
    rw [h3]
    have h4 : matMul F d d d A (matMul F d d d (matId F d) (matTranspose F A)) i j =
        matMul F d d d A (matTranspose F A) i j :=
      matMul_congr F d d d _ _ _ _ (fun _ _ => rfl)
        (fun a b => matMul_id_left F d d (matTranspose F A) a b) i j
    rw [h4, hA.2]

theorem orth_col_sqNorm (F : OrderedCharZeroField) (d : Nat) (R : Mat F d d)
    (hR : HasOrthonormalCols F d d R) (k : Fin d) :
    finSum F d (fun m => F.mul (R m k) (R m k)) = F.one := by
  have h := hR k k
  unfold matMul matTranspose matId at h
  rw [kronDelta_self] at h
  exact h

theorem orth_diag_entry_bounds (F : OrderedCharZeroField) (d : Nat) (R : Mat F d d)
    (hR : HasOrthonormalCols F d d R) (k : Fin d) :
    F.le (F.neg F.one) (R k k) ∧ F.le (R k k) F.one := by
  have hge : F.le (F.mul (R k k) (R k k)) (finSum F d (fun m => F.mul (R m k) (R m k))) :=
    finSum_ge_term F d (fun m => F.mul (R m k) (R m k)) (fun m => F.sq_nonneg (R m k)) k
  rw [orth_col_sqNorm F d R hR k] at hge
  exact F.sq_le_one_bounds (R k k) hge

end GLGaugeTheory
