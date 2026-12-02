-- SPDX-License-Identifier: Apache-2.0
-- Pure-Init Ordered Characteristic-0 Field, Constructive Rational Field Q,
-- Constructive Floor/ReLU/Abs on Q, Finite Sums, Cauchy-Schwarz, and
-- Exact Quadratic Extension F[sqrt(2)] (0 Mathlib, 0 Classical.choice).

namespace PolymerLean

-- ==========================================================================
-- Part 0: Ordered Characteristic-0 Field Interface & Core Algebra
-- ==========================================================================

/-- Minimal constructive ordered characteristic-0 field interface (satisfied by
    the real numbers and by the constructive rational field `qField` below). -/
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

def OrderedCharZeroField.div (F : OrderedCharZeroField) (a b : F.R) : F.R :=
  F.mul a (F.inv b)

def OrderedCharZeroField.sq (F : OrderedCharZeroField) (a : F.R) : F.R :=
  F.mul a a

def OrderedCharZeroField.le (F : OrderedCharZeroField) (a b : F.R) : Prop :=
  F.lt a b ∨ a = b

def OrderedCharZeroField.ofNat (F : OrderedCharZeroField) : Nat → F.R
  | 0 => F.zero
  | k + 1 => F.add (F.ofNat k) F.one

def OrderedCharZeroField.half (F : OrderedCharZeroField) : F.R :=
  F.inv (F.ofNat 2)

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

theorem OrderedCharZeroField.add_left_cancel (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.add a b = F.add a c) : b = c := by
  rw [F.add_comm a b, F.add_comm a c] at h
  exact F.add_right_cancel b c a h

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

theorem OrderedCharZeroField.neg_mul_neg (F : OrderedCharZeroField) (a b : F.R) :
    F.mul (F.neg a) (F.neg b) = F.mul a b := by
  rw [F.neg_mul, F.mul_neg, F.neg_neg]

theorem OrderedCharZeroField.sub_self (F : OrderedCharZeroField) (a : F.R) :
    F.sub a a = F.zero :=
  F.add_neg a

theorem OrderedCharZeroField.sub_zero (F : OrderedCharZeroField) (a : F.R) :
    F.sub a F.zero = a := by
  unfold OrderedCharZeroField.sub
  rw [F.neg_zero, F.add_zero]

theorem OrderedCharZeroField.zero_sub (F : OrderedCharZeroField) (a : F.R) :
    F.sub F.zero a = F.neg a :=
  F.zero_add (F.neg a)

theorem OrderedCharZeroField.sub_eq_zero_of_eq (F : OrderedCharZeroField) (a b : F.R)
    (h : a = b) : F.sub a b = F.zero := by
  rw [h, F.sub_self]

theorem OrderedCharZeroField.eq_of_sub_eq_zero (F : OrderedCharZeroField) (a b : F.R)
    (h : F.sub a b = F.zero) : a = b := by
  have h1 : F.add (F.sub a b) b = F.add F.zero b := congrArg (fun x => F.add x b) h
  unfold OrderedCharZeroField.sub at h1
  rw [F.add_assoc, F.neg_add, F.add_zero, F.zero_add] at h1
  exact h1

theorem OrderedCharZeroField.add_sub_cancel (F : OrderedCharZeroField) (a b : F.R) :
    F.sub (F.add a b) b = a := by
  unfold OrderedCharZeroField.sub
  rw [F.add_assoc, F.add_neg, F.add_zero]

theorem OrderedCharZeroField.sub_add_cancel (F : OrderedCharZeroField) (a b : F.R) :
    F.add (F.sub a b) b = a := by
  unfold OrderedCharZeroField.sub
  rw [F.add_assoc, F.neg_add, F.add_zero]

theorem OrderedCharZeroField.neg_sub (F : OrderedCharZeroField) (a b : F.R) :
    F.neg (F.sub a b) = F.sub b a := by
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.neg_neg, F.add_comm]

theorem OrderedCharZeroField.mul_sub (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul a (F.sub b c) = F.sub (F.mul a b) (F.mul a c) := by
  unfold OrderedCharZeroField.sub
  rw [F.left_distrib, F.mul_neg]

theorem OrderedCharZeroField.sub_mul (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul (F.sub a b) c = F.sub (F.mul a c) (F.mul b c) := by
  unfold OrderedCharZeroField.sub
  rw [F.right_distrib, F.neg_mul]

theorem OrderedCharZeroField.inv_mul_cancel (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.mul (F.inv a) a = F.one := by
  rw [F.mul_comm, F.mul_inv_cancel a ha]

theorem OrderedCharZeroField.div_mul_cancel (F : OrderedCharZeroField) (a b : F.R)
    (hb : b ≠ F.zero) : F.mul (F.div a b) b = a := by
  unfold OrderedCharZeroField.div
  rw [F.mul_assoc, F.inv_mul_cancel b hb, F.mul_one]

theorem OrderedCharZeroField.mul_div_cancel (F : OrderedCharZeroField) (a b : F.R)
    (hb : b ≠ F.zero) : F.div (F.mul a b) b = a := by
  unfold OrderedCharZeroField.div
  rw [F.mul_assoc, F.mul_inv_cancel b hb, F.mul_one]

theorem OrderedCharZeroField.div_self (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.div a a = F.one :=
  F.mul_inv_cancel a ha

theorem OrderedCharZeroField.zero_div (F : OrderedCharZeroField) (a : F.R) :
    F.div F.zero a = F.zero :=
  F.zero_mul (F.inv a)

theorem OrderedCharZeroField.div_add_div_same (F : OrderedCharZeroField) (a b c : F.R) :
    F.add (F.div a c) (F.div b c) = F.div (F.add a b) c := by
  unfold OrderedCharZeroField.div
  rw [← F.right_distrib]

theorem OrderedCharZeroField.mul_div_assoc (F : OrderedCharZeroField) (a b c : F.R) :
    F.mul a (F.div b c) = F.div (F.mul a b) c := by
  unfold OrderedCharZeroField.div
  rw [F.mul_assoc]

theorem OrderedCharZeroField.inv_mul_distrib (F : OrderedCharZeroField) (a b : F.R)
    (ha : a ≠ F.zero) (hb : b ≠ F.zero) :
    F.inv (F.mul a b) = F.mul (F.inv a) (F.inv b) := by
  have hab : F.mul a b ≠ F.zero := by
    intro h0
    have h1 := congrArg (fun x => F.mul (F.inv a) x) h0
    rw [← F.mul_assoc, F.inv_mul_cancel a ha, F.one_mul, F.mul_zero] at h1
    exact hb h1
  have h1 : F.mul (F.mul a b) (F.mul (F.inv a) (F.inv b)) = F.one := by
    rw [F.mul_assoc, ← F.mul_assoc b (F.inv a) (F.inv b), F.mul_comm b (F.inv a),
        F.mul_assoc (F.inv a) b (F.inv b), F.mul_inv_cancel b hb, F.mul_one,
        F.mul_inv_cancel a ha]
  have h2 := congrArg (fun x => F.mul (F.inv (F.mul a b)) x) h1
  rw [← F.mul_assoc, F.inv_mul_cancel (F.mul a b) hab, F.one_mul, F.mul_one] at h2
  exact h2.symm

theorem OrderedCharZeroField.div_mul_div (F : OrderedCharZeroField) (a b c d : F.R)
    (hb : b ≠ F.zero) (hd : d ≠ F.zero) :
    F.mul (F.div a b) (F.div c d) = F.div (F.mul a c) (F.mul b d) := by
  unfold OrderedCharZeroField.div
  rw [F.inv_mul_distrib b d hb hd]
  rw [F.mul_assoc, ← F.mul_assoc (F.inv b) c (F.inv d), F.mul_comm (F.inv b) c,
      F.mul_assoc c (F.inv b) (F.inv d), ← F.mul_assoc a c]

theorem OrderedCharZeroField.inv_inv (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.inv (F.inv a) = a := by
  have hia : F.inv a ≠ F.zero := by
    intro h0
    have h1 := F.mul_inv_cancel a ha
    rw [h0, F.mul_zero] at h1
    have hlt := F.zero_lt_one
    rw [← h1] at hlt
    exact F.lt_irrefl F.zero hlt
  have h1 := congrArg (fun x => F.mul (F.inv (F.inv a)) x) (F.inv_mul_cancel a ha)
  rw [← F.mul_assoc, F.inv_mul_cancel (F.inv a) hia, F.one_mul, F.mul_one] at h1
  exact h1.symm

theorem OrderedCharZeroField.div_div_cancel (F : OrderedCharZeroField) (a b c : F.R)
    (hb : b ≠ F.zero) (hc : c ≠ F.zero) :
    F.div (F.div a c) (F.div b c) = F.div a b := by
  have hbc : F.div b c ≠ F.zero := by
    intro h0
    have h1 := F.div_mul_cancel b c hc
    rw [h0, F.zero_mul] at h1
    exact hb h1.symm
  have hic : F.inv c ≠ F.zero := by
    intro h0
    have h1 := F.mul_inv_cancel c hc
    rw [h0, F.mul_zero] at h1
    have hlt := F.zero_lt_one
    rw [← h1] at hlt
    exact F.lt_irrefl F.zero hlt
  unfold OrderedCharZeroField.div
  rw [F.inv_mul_distrib b (F.inv c) hb hic, F.inv_inv c hc]
  rw [F.mul_assoc, ← F.mul_assoc (F.inv c) (F.inv b) c, F.mul_comm (F.inv c) (F.inv b),
      F.mul_assoc (F.inv b) (F.inv c) c, F.inv_mul_cancel c hc, F.mul_one]

theorem OrderedCharZeroField.mul_ne_zero (F : OrderedCharZeroField) (a b : F.R)
    (ha : a ≠ F.zero) (hb : b ≠ F.zero) : F.mul a b ≠ F.zero := by
  intro h0
  have h1 := congrArg (fun x => F.mul (F.inv a) x) h0
  rw [← F.mul_assoc, F.inv_mul_cancel a ha, F.one_mul, F.mul_zero] at h1
  exact hb h1

theorem OrderedCharZeroField.ne_zero_of_lt_pos (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt F.zero a) : a ≠ F.zero := by
  intro h0
  rw [h0] at h
  exact F.lt_irrefl F.zero h

theorem OrderedCharZeroField.lt_add_right (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.lt a b) : F.lt (F.add a c) (F.add b c) := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.lt_add_left c a b h

theorem OrderedCharZeroField.neg_lt_neg (F : OrderedCharZeroField) (a b : F.R)
    (h : F.lt a b) : F.lt (F.neg b) (F.neg a) := by
  have h1 := F.lt_add_left (F.neg a) a b h
  rw [F.neg_add] at h1
  have h2 := F.lt_add_right F.zero (F.add (F.neg a) b) (F.neg b) h1
  rw [F.zero_add, F.add_assoc, F.add_neg, F.add_zero] at h2
  exact h2

theorem OrderedCharZeroField.lt_zero_of_pos_neg (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt F.zero a) : F.lt (F.neg a) F.zero := by
  have h1 := F.neg_lt_neg F.zero a h
  rw [F.neg_zero] at h1
  exact h1

theorem OrderedCharZeroField.pos_neg_of_lt_zero (F : OrderedCharZeroField) (a : F.R)
    (h : F.lt a F.zero) : F.lt F.zero (F.neg a) := by
  have h1 := F.neg_lt_neg a F.zero h
  rw [F.neg_zero] at h1
  exact h1

theorem OrderedCharZeroField.sub_pos_of_lt (F : OrderedCharZeroField) (a b : F.R)
    (h : F.lt a b) : F.lt F.zero (F.sub b a) := by
  have h1 := F.lt_add_right a b (F.neg a) h
  rw [F.add_neg] at h1
  exact h1

theorem OrderedCharZeroField.lt_of_sub_pos (F : OrderedCharZeroField) (a b : F.R)
    (h : F.lt F.zero (F.sub b a)) : F.lt a b := by
  have h1 := F.lt_add_right F.zero (F.sub b a) a h
  rw [F.zero_add, F.sub_add_cancel] at h1
  exact h1

theorem OrderedCharZeroField.le_refl (F : OrderedCharZeroField) (a : F.R) : F.le a a :=
  Or.inr rfl

theorem OrderedCharZeroField.le_of_lt (F : OrderedCharZeroField) (a b : F.R)
    (h : F.lt a b) : F.le a b :=
  Or.inl h

theorem OrderedCharZeroField.le_trans (F : OrderedCharZeroField) (a b c : F.R)
    (h1 : F.le a b) (h2 : F.le b c) : F.le a c := by
  cases h1 with
  | inl hlt1 =>
    cases h2 with
    | inl hlt2 => exact Or.inl (F.lt_trans a b c hlt1 hlt2)
    | inr heq2 => rw [← heq2]; exact Or.inl hlt1
  | inr heq1 =>
    rw [heq1]; exact h2

theorem OrderedCharZeroField.lt_of_lt_of_le (F : OrderedCharZeroField) (a b c : F.R)
    (h1 : F.lt a b) (h2 : F.le b c) : F.lt a c := by
  cases h2 with
  | inl hlt2 => exact F.lt_trans a b c h1 hlt2
  | inr heq2 => rw [← heq2]; exact h1

theorem OrderedCharZeroField.lt_of_le_of_lt (F : OrderedCharZeroField) (a b c : F.R)
    (h1 : F.le a b) (h2 : F.lt b c) : F.lt a c := by
  cases h1 with
  | inl hlt1 => exact F.lt_trans a b c hlt1 h2
  | inr heq1 => rw [heq1]; exact h2

theorem OrderedCharZeroField.le_antisymm (F : OrderedCharZeroField) (a b : F.R)
    (h1 : F.le a b) (h2 : F.le b a) : a = b := by
  cases h1 with
  | inl hlt1 =>
    cases h2 with
    | inl hlt2 => exact False.elim (F.lt_irrefl a (F.lt_trans a b a hlt1 hlt2))
    | inr heq2 => exact heq2.symm
  | inr heq1 => exact heq1

theorem OrderedCharZeroField.not_lt_of_le (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le a b) : ¬ F.lt b a := by
  intro hlt
  exact F.lt_irrefl a (F.lt_of_le_of_lt a b a h hlt)

theorem OrderedCharZeroField.le_add_left (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.le b c) : F.le (F.add a b) (F.add a c) := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_add_left a b c hlt)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem OrderedCharZeroField.le_add_right (F : OrderedCharZeroField) (a b c : F.R)
    (h : F.le a b) : F.le (F.add a c) (F.add b c) := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_add_right a b c hlt)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem OrderedCharZeroField.add_le_add (F : OrderedCharZeroField) (a b c d : F.R)
    (h1 : F.le a b) (h2 : F.le c d) : F.le (F.add a c) (F.add b d) :=
  F.le_trans (F.add a c) (F.add b c) (F.add b d) (F.le_add_right a b c h1) (F.le_add_left b c d h2)

theorem OrderedCharZeroField.add_lt_add_of_lt_of_le (F : OrderedCharZeroField) (a b c d : F.R)
    (h1 : F.lt a b) (h2 : F.le c d) : F.lt (F.add a c) (F.add b d) :=
  F.lt_of_lt_of_le (F.add a c) (F.add b c) (F.add b d) (F.lt_add_right a b c h1) (F.le_add_left b c d h2)

theorem OrderedCharZeroField.add_lt_add_of_le_of_lt (F : OrderedCharZeroField) (a b c d : F.R)
    (h1 : F.le a b) (h2 : F.lt c d) : F.lt (F.add a c) (F.add b d) :=
  F.lt_of_le_of_lt (F.add a c) (F.add b c) (F.add b d) (F.le_add_right a b c h1) (F.lt_add_left b c d h2)

theorem OrderedCharZeroField.add_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.add a b) := by
  have h := F.add_le_add F.zero a F.zero b ha hb
  rw [F.zero_add] at h
  exact h

theorem OrderedCharZeroField.add_pos_of_pos_of_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.lt F.zero a) (hb : F.le F.zero b) : F.lt F.zero (F.add a b) := by
  have h := F.add_lt_add_of_lt_of_le F.zero a F.zero b ha hb
  rw [F.zero_add] at h
  exact h

theorem OrderedCharZeroField.add_pos_of_nonneg_of_pos (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.lt F.zero b) : F.lt F.zero (F.add a b) := by
  have h := F.add_lt_add_of_le_of_lt F.zero a F.zero b ha hb
  rw [F.zero_add] at h
  exact h

theorem OrderedCharZeroField.sub_nonneg_of_le (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le a b) : F.le F.zero (F.sub b a) := by
  cases h with
  | inl hlt => exact Or.inl (F.sub_pos_of_lt a b hlt)
  | inr heq => rw [heq, F.sub_self]; exact Or.inr rfl

theorem OrderedCharZeroField.le_of_sub_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le F.zero (F.sub b a)) : F.le a b := by
  cases h with
  | inl hlt => exact Or.inl (F.lt_of_sub_pos a b hlt)
  | inr heq => exact Or.inr (F.eq_of_sub_eq_zero b a heq.symm).symm

theorem OrderedCharZeroField.neg_le_neg (F : OrderedCharZeroField) (a b : F.R)
    (h : F.le a b) : F.le (F.neg b) (F.neg a) := by
  cases h with
  | inl hlt => exact Or.inl (F.neg_lt_neg a b hlt)
  | inr heq => rw [heq]; exact Or.inr rfl

theorem OrderedCharZeroField.mul_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.mul a b) := by
  cases ha with
  | inl hpa =>
    cases hb with
    | inl hpb => exact Or.inl (F.lt_mul_pos a b hpa hpb)
    | inr hzb => rw [← hzb, F.mul_zero]; exact Or.inr rfl
  | inr hza => rw [← hza, F.zero_mul]; exact Or.inr rfl

theorem OrderedCharZeroField.le_mul_of_nonneg_left (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.le F.zero c) (hab : F.le a b) : F.le (F.mul c a) (F.mul c b) := by
  have hsub := F.sub_nonneg_of_le a b hab
  have hm := F.mul_nonneg c (F.sub b a) hc hsub
  rw [F.mul_sub] at hm
  exact F.le_of_sub_nonneg (F.mul c a) (F.mul c b) hm

theorem OrderedCharZeroField.le_mul_of_nonneg_right (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.le F.zero c) (hab : F.le a b) : F.le (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm a c, F.mul_comm b c]
  exact F.le_mul_of_nonneg_left c a b hc hab

theorem OrderedCharZeroField.lt_mul_of_pos_left (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.lt F.zero c) (hab : F.lt a b) : F.lt (F.mul c a) (F.mul c b) := by
  have hsub := F.sub_pos_of_lt a b hab
  have hm := F.lt_mul_pos c (F.sub b a) hc hsub
  rw [F.mul_sub] at hm
  exact F.lt_of_sub_pos (F.mul c a) (F.mul c b) hm

theorem OrderedCharZeroField.lt_mul_of_pos_right (F : OrderedCharZeroField) (c a b : F.R)
    (hc : F.lt F.zero c) (hab : F.lt a b) : F.lt (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm a c, F.mul_comm b c]
  exact F.lt_mul_of_pos_left c a b hc hab

theorem OrderedCharZeroField.inv_pos (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt F.zero a) : F.lt F.zero (F.inv a) := by
  have hne := F.ne_zero_of_lt_pos a ha
  cases F.lt_total F.zero (F.inv a) with
  | inl hpos => exact hpos
  | inr hrest =>
    cases hrest with
    | inl hzero =>
      have h1 := F.mul_inv_cancel a hne
      rw [← hzero, F.mul_zero] at h1
      have hlt := F.zero_lt_one
      rw [← h1] at hlt
      exact False.elim (F.lt_irrefl F.zero hlt)
    | inr hneg =>
      have hpn := F.pos_neg_of_lt_zero (F.inv a) hneg
      have hm := F.lt_mul_pos a (F.neg (F.inv a)) ha hpn
      rw [F.mul_neg, F.mul_inv_cancel a hne] at hm
      have h2 := F.lt_add_left F.one F.zero (F.neg F.one) hm
      rw [F.add_zero, F.add_neg] at h2
      exact False.elim (F.lt_irrefl F.zero (F.lt_trans F.zero F.one F.zero F.zero_lt_one h2))

theorem OrderedCharZeroField.div_pos (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.lt F.zero a) (hb : F.lt F.zero b) : F.lt F.zero (F.div a b) :=
  F.lt_mul_pos a (F.inv b) ha (F.inv_pos b hb)

theorem OrderedCharZeroField.div_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.lt F.zero b) : F.le F.zero (F.div a b) :=
  F.mul_nonneg a (F.inv b) ha (Or.inl (F.inv_pos b hb))

theorem OrderedCharZeroField.sq_nonneg (F : OrderedCharZeroField) (a : F.R) :
    F.le F.zero (F.sq a) := by
  unfold OrderedCharZeroField.sq
  cases F.lt_total F.zero a with
  | inl hpos => exact Or.inl (F.lt_mul_pos a a hpos hpos)
  | inr hrest =>
    cases hrest with
    | inl hzero => rw [← hzero, F.mul_zero]; exact Or.inr rfl
    | inr hneg =>
      have hpn := F.pos_neg_of_lt_zero a hneg
      have hm := F.lt_mul_pos (F.neg a) (F.neg a) hpn hpn
      rw [F.neg_mul_neg] at hm
      exact Or.inl hm

theorem OrderedCharZeroField.sq_pos_of_ne_zero (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.lt F.zero (F.sq a) := by
  unfold OrderedCharZeroField.sq
  cases F.lt_total F.zero a with
  | inl hpos => exact F.lt_mul_pos a a hpos hpos
  | inr hrest =>
    cases hrest with
    | inl hzero => exact False.elim (ha hzero.symm)
    | inr hneg =>
      have hpn := F.pos_neg_of_lt_zero a hneg
      have hm := F.lt_mul_pos (F.neg a) (F.neg a) hpn hpn
      rw [F.neg_mul_neg] at hm
      exact hm

theorem OrderedCharZeroField.sq_eq_zero_iff (F : OrderedCharZeroField) (a : F.R) :
    F.sq a = F.zero ↔ a = F.zero := by
  constructor
  · intro h
    cases F.lt_total F.zero a with
    | inl hpos =>
      have hp := F.sq_pos_of_ne_zero a (F.ne_zero_of_lt_pos a hpos)
      rw [h] at hp
      exact False.elim (F.lt_irrefl F.zero hp)
    | inr hrest =>
      cases hrest with
      | inl hzero => exact hzero.symm
      | inr hneg =>
        have hne : a ≠ F.zero := by
          intro h0
          rw [h0] at hneg
          exact F.lt_irrefl F.zero hneg
        have hp := F.sq_pos_of_ne_zero a hne
        rw [h] at hp
        exact False.elim (F.lt_irrefl F.zero hp)
  · intro h
    unfold OrderedCharZeroField.sq
    rw [h, F.mul_zero]

theorem OrderedCharZeroField.ofNat_pos (F : OrderedCharZeroField) :
    ∀ k : Nat, F.lt F.zero (F.ofNat (k + 1))
  | 0 => by
    change F.lt F.zero (F.add F.zero F.one)
    rw [F.zero_add]
    exact F.zero_lt_one
  | k + 1 => by
    change F.lt F.zero (F.add (F.ofNat (k + 1)) F.one)
    exact F.add_pos_of_pos_of_nonneg (F.ofNat (k + 1)) F.one
      (F.ofNat_pos k) (Or.inl F.zero_lt_one)

theorem OrderedCharZeroField.ofNat_ne_zero (F : OrderedCharZeroField) (k : Nat) :
    F.ofNat (k + 1) ≠ F.zero :=
  F.ne_zero_of_lt_pos (F.ofNat (k + 1)) (F.ofNat_pos k)

theorem OrderedCharZeroField.two_mul_eq_add (F : OrderedCharZeroField) (a : F.R) :
    F.mul (F.ofNat 2) a = F.add a a := by
  change F.mul (F.add (F.add F.zero F.one) F.one) a = F.add a a
  rw [F.zero_add, F.right_distrib, F.one_mul]

theorem OrderedCharZeroField.sq_add (F : OrderedCharZeroField) (a b : F.R) :
    F.sq (F.add a b) = F.add (F.add (F.sq a) (F.mul (F.ofNat 2) (F.mul a b))) (F.sq b) := by
  unfold OrderedCharZeroField.sq
  rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_comm b a,
      F.two_mul_eq_add (F.mul a b), F.add_assoc, F.add_assoc, ← F.add_assoc (F.mul a b) (F.mul a b)]

theorem OrderedCharZeroField.sq_sub (F : OrderedCharZeroField) (a b : F.R) :
    F.sq (F.sub a b) = F.add (F.sub (F.sq a) (F.mul (F.ofNat 2) (F.mul a b))) (F.sq b) := by
  unfold OrderedCharZeroField.sub
  rw [F.sq_add a (F.neg b), F.mul_neg, F.mul_neg]
  unfold OrderedCharZeroField.sq
  rw [F.neg_mul_neg]

theorem OrderedCharZeroField.two_mul_le_sq_add_sq (F : OrderedCharZeroField) (a b : F.R) :
    F.le (F.mul (F.ofNat 2) (F.mul a b)) (F.add (F.sq a) (F.sq b)) := by
  have h := F.sq_nonneg (F.sub a b)
  rw [F.sq_sub] at h
  have h1 : F.add (F.sub (F.sq a) (F.mul (F.ofNat 2) (F.mul a b))) (F.sq b)
          = F.sub (F.add (F.sq a) (F.sq b)) (F.mul (F.ofNat 2) (F.mul a b)) := by
    unfold OrderedCharZeroField.sub
    rw [F.add_assoc, F.add_comm (F.neg (F.mul (F.ofNat 2) (F.mul a b))) (F.sq b), ← F.add_assoc]
  rw [h1] at h
  exact F.le_of_sub_nonneg (F.mul (F.ofNat 2) (F.mul a b)) (F.add (F.sq a) (F.sq b)) h

theorem OrderedCharZeroField.sq_le_sq_iff_abs_le (F : OrderedCharZeroField) (x m : F.R)
    (hm : F.le F.zero m) (hsq : F.le (F.sq x) (F.sq m)) :
    F.le (F.neg m) x ∧ F.le x m := by
  constructor
  · cases F.lt_total x (F.neg m) with
    | inl hlt =>
      have hpn : F.lt F.zero (F.neg x) := by
        have h1 := F.neg_lt_neg x (F.neg m) hlt
        rw [F.neg_neg] at h1
        exact F.lt_of_le_of_lt F.zero m (F.neg x) hm h1
      have hmnx : F.lt m (F.neg x) := by
        have h1 := F.neg_lt_neg x (F.neg m) hlt
        rw [F.neg_neg] at h1
        exact h1
      have hm1 : F.le (F.sq m) (F.mul m (F.neg x)) :=
        F.le_mul_of_nonneg_left m m (F.neg x) hm (Or.inl hmnx)
      have hm2 : F.lt (F.mul m (F.neg x)) (F.mul (F.neg x) (F.neg x)) :=
        F.lt_mul_of_pos_right (F.neg x) m (F.neg x) hpn hmnx
      have hbad : F.lt (F.sq m) (F.sq x) := by
        have h3 := F.lt_of_le_of_lt (F.sq m) (F.mul m (F.neg x)) (F.mul (F.neg x) (F.neg x)) hm1 hm2
        rw [F.neg_mul_neg] at h3
        exact h3
      exact False.elim (F.not_lt_of_le (F.sq x) (F.sq m) hsq hbad)
    | inr hrest =>
      cases hrest with
      | inl heq => rw [heq]; exact Or.inr rfl
      | inr hgt => exact Or.inl hgt
  · cases F.lt_total m x with
    | inl hlt =>
      have hpx : F.lt F.zero x := F.lt_of_le_of_lt F.zero m x hm hlt
      have hm1 : F.le (F.sq m) (F.mul m x) :=
        F.le_mul_of_nonneg_left m m x hm (Or.inl hlt)
      have hm2 : F.lt (F.mul m x) (F.sq x) :=
        F.lt_mul_of_pos_right x m x hpx hlt
      have hbad := F.lt_of_le_of_lt (F.sq m) (F.mul m x) (F.sq x) hm1 hm2
      exact False.elim (F.not_lt_of_le (F.sq x) (F.sq m) hsq hbad)
    | inr hrest =>
      cases hrest with
      | inl heq => rw [heq]; exact Or.inr rfl
      | inr hgt => exact Or.inl hgt

-- ==========================================================================
-- Part 1: Finite Sums, Inner Products, and Cauchy-Schwarz over Field F
-- ==========================================================================

def finSum (F : OrderedCharZeroField) : (n : Nat) → (Fin n → F.R) → F.R
  | 0, _ => F.zero
  | n + 1, f => F.add (finSum F n (fun i => f i.castSucc)) (f (Fin.last n))

theorem finSum_zero (F : OrderedCharZeroField) (f : Fin 0 → F.R) :
    finSum F 0 f = F.zero := rfl

theorem finSum_succ (F : OrderedCharZeroField) (n : Nat) (f : Fin (n + 1) → F.R) :
    finSum F (n + 1) f = F.add (finSum F n (fun i => f i.castSucc)) (f (Fin.last n)) := rfl

theorem finSum_congr (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f g : Fin n → F.R), (∀ i, f i = g i) → finSum F n f = finSum F n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    unfold finSum
    rw [finSum_congr F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h (Fin.last n)]

theorem finSum_const_zero (F : OrderedCharZeroField) :
    ∀ (n : Nat), finSum F n (fun _ => F.zero) = F.zero
  | 0 => rfl
  | n + 1 => by
    unfold finSum
    rw [finSum_const_zero F n, F.zero_add]

theorem finSum_eq_zero_of_all_zero (F : OrderedCharZeroField) (n : Nat) (f : Fin n → F.R)
    (h : ∀ i, f i = F.zero) : finSum F n f = F.zero := by
  rw [finSum_congr F n f (fun _ => F.zero) h, finSum_const_zero]

theorem finSum_add (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f g : Fin n → F.R),
      finSum F n (fun i => F.add (f i) (g i)) = F.add (finSum F n f) (finSum F n g)
  | 0, _, _ => by unfold finSum; rw [F.zero_add]
  | n + 1, f, g => by
    unfold finSum
    rw [finSum_add F n (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [F.add_assoc, ← F.add_assoc (finSum F n (fun i => g i.castSucc)) (f (Fin.last n)) (g (Fin.last n)),
        F.add_comm (finSum F n (fun i => g i.castSucc)) (f (Fin.last n)),
        F.add_assoc (f (Fin.last n)), ← F.add_assoc]

theorem finSum_neg (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSum F n (fun i => F.neg (f i)) = F.neg (finSum F n f)
  | 0, _ => by unfold finSum; rw [F.neg_zero]
  | n + 1, f => by
    unfold finSum
    rw [finSum_neg F n (fun i => f i.castSucc), F.neg_add_distrib]

theorem finSum_sub (F : OrderedCharZeroField) (n : Nat) (f g : Fin n → F.R) :
    finSum F n (fun i => F.sub (f i) (g i)) = F.sub (finSum F n f) (finSum F n g) := by
  unfold OrderedCharZeroField.sub
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left (F : OrderedCharZeroField) (c : F.R) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSum F n (fun i => F.mul c (f i)) = F.mul c (finSum F n f)
  | 0, _ => by unfold finSum; rw [F.mul_zero]
  | n + 1, f => by
    unfold finSum
    rw [finSum_mul_left F c n (fun i => f i.castSucc), ← F.left_distrib]

theorem finSum_mul_right (F : OrderedCharZeroField) (c : F.R) (n : Nat) (f : Fin n → F.R) :
    finSum F n (fun i => F.mul (f i) c) = F.mul (finSum F n f) c := by
  rw [finSum_congr F n (fun i => F.mul (f i) c) (fun i => F.mul c (f i)) (fun i => F.mul_comm (f i) c),
      finSum_mul_left, F.mul_comm]

theorem finSum_nonneg (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      (∀ i, F.le F.zero (f i)) → F.le F.zero (finSum F n f)
  | 0, _, _ => F.le_refl F.zero
  | n + 1, f, h => by
    unfold finSum
    exact F.add_nonneg _ _ (finSum_nonneg F n (fun i => f i.castSucc) (fun i => h i.castSucc))
      (h (Fin.last n))

theorem finSum_le_finSum (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f g : Fin n → F.R),
      (∀ i, F.le (f i) (g i)) → F.le (finSum F n f) (finSum F n g)
  | 0, _, _, _ => F.le_refl F.zero
  | n + 1, f, g, h => by
    unfold finSum
    exact F.add_le_add _ _ _ _
      (finSum_le_finSum F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc))
      (h (Fin.last n))

theorem finSum_ge_term_of_nonneg (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      (∀ i, F.le F.zero (f i)) → ∀ j : Fin n, F.le (f j) (finSum F n f)
  | 0, _, _, j => Fin.elim0 j
  | n + 1, f, h, j => by
    unfold finSum
    cases Fin.lastCases (motive := fun x => F.le (f x) (F.add (finSum F n (fun i => f i.castSucc)) (f (Fin.last n))))
      (by
        have h0 := finSum_nonneg F n (fun i => f i.castSucc) (fun i => h i.castSucc)
        have h1 := F.le_add_right F.zero (finSum F n (fun i => f i.castSucc)) (f (Fin.last n)) h0
        rw [F.zero_add] at h1
        exact h1)
      (fun i => by
        have hih := finSum_ge_term_of_nonneg F n (fun k => f k.castSucc) (fun k => h k.castSucc) i
        have hlast := h (Fin.last n)
        have h1 := F.add_le_add (f i.castSucc) (finSum F n (fun k => f k.castSucc)) F.zero (f (Fin.last n)) hih hlast
        rw [F.add_zero] at h1
        exact h1)
      j with
    | inl hlt => exact Or.inl hlt
    | inr heq => exact Or.inr heq

theorem finSum_pos_of_exists_pos (F : OrderedCharZeroField) (n : Nat) (f : Fin n → F.R)
    (hnn : ∀ i, F.le F.zero (f i)) (j : Fin n) (hpos : F.lt F.zero (f j)) :
    F.lt F.zero (finSum F n f) :=
  F.lt_of_lt_of_le F.zero (f j) (finSum F n f) hpos (finSum_ge_term_of_nonneg F n f hnn j)

theorem finSum_swap (F : OrderedCharZeroField) :
    ∀ (m n : Nat) (f : Fin m → Fin n → F.R),
      finSum F m (fun i => finSum F n (fun j => f i j))
      = finSum F n (fun j => finSum F m (fun i => f i j))
  | 0, n, _ => by
    change F.zero = finSum F n (fun _ => F.zero)
    exact (finSum_const_zero F n).symm
  | m + 1, n, f => by
    have hstep :
        finSum F (m + 1) (fun i => finSum F n (fun j => f i j))
        = F.add (finSum F m (fun i => finSum F n (fun j => f i.castSucc j)))
                (finSum F n (fun j => f (Fin.last m) j)) := rfl
    rw [hstep, finSum_swap F m n (fun i j => f i.castSucc j), ← finSum_add]
    exact finSum_congr F n _ _ (fun _ => rfl)

theorem finSum_split_bool (F : OrderedCharZeroField) (n : Nat) (p : Fin n → Bool) (f : Fin n → F.R) :
    finSum F n f =
      F.add (finSum F n (fun i => if p i then f i else F.zero))
            (finSum F n (fun i => if p i then F.zero else f i)) := by
  rw [← finSum_add]
  apply finSum_congr
  intro i
  cases p i with
  | false => exact (F.zero_add (f i)).symm
  | true => exact (F.add_zero (f i)).symm

def innerProd (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (a i) (b i))

def sqNorm (F : OrderedCharZeroField) (n : Nat) (a : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.sq (a i))

theorem sqNorm_nonneg (F : OrderedCharZeroField) (n : Nat) (a : Fin n → F.R) :
    F.le F.zero (sqNorm F n a) :=
  finSum_nonneg F n (fun i => F.sq (a i)) (fun i => F.sq_nonneg (a i))

theorem innerProd_comm (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) :
    innerProd F n a b = innerProd F n b a :=
  finSum_congr F n _ _ (fun i => F.mul_comm (a i) (b i))

theorem innerProd_add_left (F : OrderedCharZeroField) (n : Nat) (a b c : Fin n → F.R) :
    innerProd F n (fun i => F.add (a i) (b i)) c =
      F.add (innerProd F n a c) (innerProd F n b c) := by
  unfold innerProd
  rw [← finSum_add]
  exact finSum_congr F n _ _ (fun i => F.right_distrib (a i) (b i) (c i))

theorem innerProd_add_right (F : OrderedCharZeroField) (n : Nat) (a b c : Fin n → F.R) :
    innerProd F n a (fun i => F.add (b i) (c i)) =
      F.add (innerProd F n a b) (innerProd F n a c) := by
  rw [innerProd_comm, innerProd_add_left, innerProd_comm F n b a, innerProd_comm F n c a]

theorem innerProd_sub_right (F : OrderedCharZeroField) (n : Nat) (a b c : Fin n → F.R) :
    innerProd F n a (fun i => F.sub (b i) (c i)) =
      F.sub (innerProd F n a b) (innerProd F n a c) := by
  unfold innerProd
  rw [← finSum_sub]
  exact finSum_congr F n _ _ (fun i => F.mul_sub (a i) (b i) (c i))

theorem innerProd_mul_left (F : OrderedCharZeroField) (n : Nat) (c : F.R) (a b : Fin n → F.R) :
    innerProd F n (fun i => F.mul c (a i)) b = F.mul c (innerProd F n a b) := by
  unfold innerProd
  rw [← finSum_mul_left]
  exact finSum_congr F n _ _ (fun i => F.mul_assoc c (a i) (b i))

theorem innerProd_mul_right (F : OrderedCharZeroField) (n : Nat) (c : F.R) (a b : Fin n → F.R) :
    innerProd F n a (fun i => F.mul c (b i)) = F.mul c (innerProd F n a b) := by
  rw [innerProd_comm, innerProd_mul_left, innerProd_comm]

theorem innerProd_zero_right (F : OrderedCharZeroField) (n : Nat) (a : Fin n → F.R) :
    innerProd F n a (fun _ => F.zero) = F.zero := by
  unfold innerProd
  exact finSum_eq_zero_of_all_zero F n _ (fun i => F.mul_zero (a i))

theorem sqNorm_add (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) :
    sqNorm F n (fun i => F.add (a i) (b i)) =
      F.add (F.add (sqNorm F n a) (F.mul (F.ofNat 2) (innerProd F n a b))) (sqNorm F n b) := by
  unfold sqNorm innerProd
  rw [finSum_congr F n (fun i => F.sq (F.add (a i) (b i)))
        (fun i => F.add (F.add (F.sq (a i)) (F.mul (F.ofNat 2) (F.mul (a i) (b i)))) (F.sq (b i)))
        (fun i => F.sq_add (a i) (b i)),
      finSum_add, finSum_add, finSum_mul_left]

theorem sqNorm_sub (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) :
    sqNorm F n (fun i => F.sub (a i) (b i)) =
      F.add (F.sub (sqNorm F n a) (F.mul (F.ofNat 2) (innerProd F n a b))) (sqNorm F n b) := by
  unfold sqNorm innerProd
  rw [finSum_congr F n (fun i => F.sq (F.sub (a i) (b i)))
        (fun i => F.add (F.sub (F.sq (a i)) (F.mul (F.ofNat 2) (F.mul (a i) (b i)))) (F.sq (b i)))
        (fun i => F.sq_sub (a i) (b i)),
      finSum_add, finSum_sub, finSum_mul_left]

/-- Exact Lagrange identity:
    `||a||^2 ||b||^2 - <a, b>^2 = (1/2) sum_{i,j} (a_i b_j - a_j b_i)^2 >= 0`,
    proving Cauchy-Schwarz constructively over any `OrderedCharZeroField`. -/
theorem lagrange_identity_scaled (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) :
    finSum F n (fun i => finSum F n (fun j => F.sq (F.sub (F.mul (a i) (b j)) (F.mul (a j) (b i))))) =
      F.mul (F.ofNat 2) (F.sub (F.mul (sqNorm F n a) (sqNorm F n b)) (F.sq (innerProd F n a b))) := by
  have hexpand :
      finSum F n (fun i => finSum F n (fun j => F.sq (F.sub (F.mul (a i) (b j)) (F.mul (a j) (b i))))) =
      F.add (F.sub
              (finSum F n (fun i => finSum F n (fun j => F.sq (F.mul (a i) (b j)))))
              (finSum F n (fun i => finSum F n (fun j => F.mul (F.ofNat 2) (F.mul (F.mul (a i) (b j)) (F.mul (a j) (b i)))))))
            (finSum F n (fun i => finSum F n (fun j => F.sq (F.mul (a j) (b i))))) := by
    rw [← finSum_sub, ← finSum_add]
    apply finSum_congr
    intro i
    rw [← finSum_sub, ← finSum_add]
    apply finSum_congr
    intro j
    exact F.sq_sub (F.mul (a i) (b j)) (F.mul (a j) (b i))
  have hterm1 :
      finSum F n (fun i => finSum F n (fun j => F.sq (F.mul (a i) (b j)))) =
      F.mul (sqNorm F n a) (sqNorm F n b) := by
    unfold sqNorm
    rw [← finSum_mul_right]
    apply finSum_congr
    intro i
    rw [← finSum_mul_left]
    apply finSum_congr
    intro j
    unfold OrderedCharZeroField.sq
    rw [F.mul_assoc, ← F.mul_assoc (b j) (a i) (b j), F.mul_comm (b j) (a i),
        F.mul_assoc (a i) (b j) (b j), ← F.mul_assoc]
  have hterm3 :
      finSum F n (fun i => finSum F n (fun j => F.sq (F.mul (a j) (b i)))) =
      F.mul (sqNorm F n a) (sqNorm F n b) := by
    rw [finSum_swap]
    exact hterm1
  have hterm2 :
      finSum F n (fun i => finSum F n (fun j => F.mul (F.ofNat 2) (F.mul (F.mul (a i) (b j)) (F.mul (a j) (b i))))) =
      F.mul (F.ofNat 2) (F.sq (innerProd F n a b)) := by
    unfold innerProd OrderedCharZeroField.sq
    have hinner :
        finSum F n (fun i => finSum F n (fun j => F.mul (F.mul (a i) (b i)) (F.mul (a j) (b j)))) =
        F.mul (finSum F n (fun i => F.mul (a i) (b i))) (finSum F n (fun j => F.mul (a j) (b j))) := by
      rw [← finSum_mul_right]
      apply finSum_congr
      intro i
      rw [← finSum_mul_left]
    rw [← hinner, ← finSum_mul_left]
    apply finSum_congr
    intro i
    rw [← finSum_mul_left]
    apply finSum_congr
    intro j
    apply congrArg (F.mul (F.ofNat 2))
    rw [F.mul_assoc, ← F.mul_assoc (b j) (a j) (b i), F.mul_comm (b j) (a j),
        F.mul_assoc (a j) (b j) (b i), F.mul_comm (b j) (b i), ← F.mul_assoc (a j) (b i) (b j),
        F.mul_comm (a j) (b i), F.mul_assoc (b i) (a j) (b j), ← F.mul_assoc]
  rw [hexpand, hterm1, hterm2, hterm3]
  rw [F.mul_sub, F.two_mul_eq_add (F.mul (sqNorm F n a) (sqNorm F n b))]
  unfold OrderedCharZeroField.sub
  rw [F.add_assoc, F.add_comm (F.neg (F.mul (F.ofNat 2) (F.sq (innerProd F n a b)))) (F.mul (sqNorm F n a) (sqNorm F n b)),
      ← F.add_assoc]

theorem cauchy_schwarz_sq (F : OrderedCharZeroField) (n : Nat) (a b : Fin n → F.R) :
    F.le (F.sq (innerProd F n a b)) (F.mul (sqNorm F n a) (sqNorm F n b)) := by
  have hnn : F.le F.zero (finSum F n (fun i => finSum F n (fun j =>
      F.sq (F.sub (F.mul (a i) (b j)) (F.mul (a j) (b i)))))) :=
    finSum_nonneg F n _ (fun i => finSum_nonneg F n _ (fun j => F.sq_nonneg _))
  rw [lagrange_identity_scaled] at hnn
  have h2pos : F.lt F.zero (F.ofNat 2) := F.ofNat_pos 1
  have hinvpos : F.le F.zero (F.inv (F.ofNat 2)) := Or.inl (F.inv_pos (F.ofNat 2) h2pos)
  have hm := F.le_mul_of_nonneg_left (F.inv (F.ofNat 2)) F.zero _ hinvpos hnn
  rw [F.mul_zero, ← F.mul_assoc, F.inv_mul_cancel (F.ofNat 2) (F.ofNat_ne_zero 1), F.one_mul] at hm
  exact F.le_of_sub_nonneg _ _ hm

-- ==========================================================================
-- Part 2: Constructive Rational Model `QRat` & `qField` (Zero Choice)
-- ==========================================================================

structure QFrac where
  num : Int
  den : Nat
  den_pos : 0 < den

def QFrac.eqv (a b : QFrac) : Prop :=
  a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

theorem QFrac.eqv_refl (a : QFrac) : QFrac.eqv a a := rfl

theorem QFrac.eqv_symm (a b : QFrac) (h : QFrac.eqv a b) : QFrac.eqv b a := h.symm

theorem QFrac.int_ofNat_pos (n : Nat) (h : 0 < n) : (0 : Int) < Int.ofNat n :=
  Int.ofNat_lt.mpr h

theorem QFrac.ofNat_natAbs_of_pos (z : Int) (hz : 0 < z) : Int.ofNat z.natAbs = z := by
  cases z with
  | ofNat k => rfl
  | negSucc k =>
    have hlt : Int.negSucc k < 0 := Int.negSucc_lt_zero k
    exact False.elim (Int.lt_irrefl 0 (Int.lt_trans hz hlt))

theorem QFrac.ofNat_natAbs_of_neg (z : Int) (hz : z < 0) : Int.ofNat z.natAbs = -z := by
  cases z with
  | ofNat k =>
    have hge : (0 : Int) ≤ Int.ofNat k := Int.natCast_nonneg k
    exact False.elim (Int.not_le.mpr hz hge)
  | negSucc k => rfl

theorem QFrac.int_mul_right_cancel (x y k : Int) (hk : 0 < k) (h : x * k = y * k) : x = y := by
  have h0 : (x - y) * k = 0 := by
    rw [Int.sub_mul, h, Int.sub_self]
  cases Int.mul_eq_zero.mp h0 with
  | inl hxy => omega
  | inr hk0 => omega

theorem QFrac.eqv_trans (a b c : QFrac) (hab : QFrac.eqv a b) (hbc : QFrac.eqv b c) :
    QFrac.eqv a c := by
  unfold QFrac.eqv at hab hbc ⊢
  have h1 : a.num * Int.ofNat c.den * Int.ofNat b.den
          = c.num * Int.ofNat a.den * Int.ofNat b.den := by
    calc
      a.num * Int.ofNat c.den * Int.ofNat b.den
          = (a.num * Int.ofNat b.den) * Int.ofNat c.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat c.den) (Int.ofNat b.den), ← Int.mul_assoc]
      _ = (b.num * Int.ofNat a.den) * Int.ofNat c.den := by rw [hab]
      _ = (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den), ← Int.mul_assoc]
      _ = (c.num * Int.ofNat b.den) * Int.ofNat a.den := by rw [hbc]
      _ = c.num * Int.ofNat a.den * Int.ofNat b.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
  exact QFrac.int_mul_right_cancel _ _ (Int.ofNat b.den) (QFrac.int_ofNat_pos b.den b.den_pos) h1

def QRat : Type := Quot QFrac.eqv

def qMk (n : Int) (d : Nat) (hd : 0 < d) : QRat :=
  Quot.mk QFrac.eqv (QFrac.mk n d hd)

def qOfInt (n : Int) : QRat :=
  qMk n 1 (by decide)

def qZero : QRat := qOfInt 0
def qOne : QRat := qOfInt 1

def QFrac.addRaw (a b : QFrac) : QFrac :=
  QFrac.mk (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) (a.den * b.den)
    (Nat.mul_pos a.den_pos b.den_pos)

def QFrac.negRaw (a : QFrac) : QFrac :=
  QFrac.mk (-a.num) a.den a.den_pos

def QFrac.mulRaw (a b : QFrac) : QFrac :=
  QFrac.mk (a.num * b.num) (a.den * b.den) (Nat.mul_pos a.den_pos b.den_pos)

def QFrac.invRaw (a : QFrac) : QFrac :=
  if hpos : 0 < a.num then
    QFrac.mk (Int.ofNat a.den) a.num.natAbs (by omega)
  else if hneg : a.num < 0 then
    QFrac.mk (-(Int.ofNat a.den)) a.num.natAbs (by omega)
  else
    QFrac.mk 0 1 (by decide)

theorem QFrac.ofNat_mul (m n : Nat) :
    Int.ofNat (m * n) = Int.ofNat m * Int.ofNat n := rfl

theorem QFrac.addRaw_eqv (a1 a2 b1 b2 : QFrac) (ha : QFrac.eqv a1 a2) (hb : QFrac.eqv b1 b2) :
    QFrac.eqv (QFrac.addRaw a1 b1) (QFrac.addRaw a2 b2) := by
  unfold QFrac.eqv at ha hb ⊢
  unfold QFrac.addRaw
  rw [QFrac.ofNat_mul, QFrac.ofNat_mul, Int.add_mul, Int.add_mul]
  have h1 : a1.num * Int.ofNat b1.den * (Int.ofNat a2.den * Int.ofNat b2.den)
          = a2.num * Int.ofNat b2.den * (Int.ofNat a1.den * Int.ofNat b1.den) := by
    calc
      a1.num * Int.ofNat b1.den * (Int.ofNat a2.den * Int.ofNat b2.den)
          = (a1.num * Int.ofNat a2.den) * (Int.ofNat b1.den * Int.ofNat b2.den) := by
            rw [Int.mul_assoc, ← Int.mul_assoc (Int.ofNat b1.den) (Int.ofNat a2.den),
                Int.mul_comm (Int.ofNat b1.den) (Int.ofNat a2.den),
                Int.mul_assoc (Int.ofNat a2.den), ← Int.mul_assoc]
      _ = (a2.num * Int.ofNat a1.den) * (Int.ofNat b1.den * Int.ofNat b2.den) := by rw [ha]
      _ = a2.num * Int.ofNat b2.den * (Int.ofNat a1.den * Int.ofNat b1.den) := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b1.den) (Int.ofNat b2.den),
                ← Int.mul_assoc (Int.ofNat a1.den) (Int.ofNat b2.den),
                Int.mul_comm (Int.ofNat a1.den) (Int.ofNat b2.den),
                Int.mul_assoc (Int.ofNat b2.den), ← Int.mul_assoc]
  have h2 : b1.num * Int.ofNat a1.den * (Int.ofNat a2.den * Int.ofNat b2.den)
          = b2.num * Int.ofNat a2.den * (Int.ofNat a1.den * Int.ofNat b1.den) := by
    calc
      b1.num * Int.ofNat a1.den * (Int.ofNat a2.den * Int.ofNat b2.den)
          = (b1.num * Int.ofNat b2.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a2.den) (Int.ofNat b2.den),
                ← Int.mul_assoc (Int.ofNat a1.den) (Int.ofNat b2.den),
                Int.mul_comm (Int.ofNat a1.den) (Int.ofNat b2.den),
                Int.mul_assoc (Int.ofNat b2.den), ← Int.mul_assoc]
      _ = (b2.num * Int.ofNat b1.den) * (Int.ofNat a1.den * Int.ofNat a2.den) := by rw [hb]
      _ = b2.num * Int.ofNat a2.den * (Int.ofNat a1.den * Int.ofNat b1.den) := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a1.den) (Int.ofNat a2.den),
                ← Int.mul_assoc (Int.ofNat b1.den) (Int.ofNat a2.den),
                Int.mul_comm (Int.ofNat b1.den) (Int.ofNat a2.den),
                Int.mul_assoc (Int.ofNat a2.den),
                Int.mul_comm (Int.ofNat b1.den) (Int.ofNat a1.den), ← Int.mul_assoc]
  rw [h1, h2]

theorem QFrac.negRaw_eqv (a b : QFrac) (h : QFrac.eqv a b) :
    QFrac.eqv (QFrac.negRaw a) (QFrac.negRaw b) := by
  unfold QFrac.eqv at h ⊢
  unfold QFrac.negRaw
  rw [Int.neg_mul, Int.neg_mul, h]

theorem QFrac.mulRaw_eqv (a1 a2 b1 b2 : QFrac) (ha : QFrac.eqv a1 a2) (hb : QFrac.eqv b1 b2) :
    QFrac.eqv (QFrac.mulRaw a1 b1) (QFrac.mulRaw a2 b2) := by
  unfold QFrac.eqv at ha hb ⊢
  unfold QFrac.mulRaw
  rw [QFrac.ofNat_mul, QFrac.ofNat_mul]
  calc
    a1.num * b1.num * (Int.ofNat a2.den * Int.ofNat b2.den)
        = (a1.num * Int.ofNat a2.den) * (b1.num * Int.ofNat b2.den) := by
          rw [Int.mul_assoc, ← Int.mul_assoc b1.num (Int.ofNat a2.den),
              Int.mul_comm b1.num (Int.ofNat a2.den), Int.mul_assoc (Int.ofNat a2.den),
              ← Int.mul_assoc]
    _ = (a2.num * Int.ofNat a1.den) * (b2.num * Int.ofNat b1.den) := by rw [ha, hb]
    _ = a2.num * b2.num * (Int.ofNat a1.den * Int.ofNat b1.den) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (Int.ofNat a1.den) b2.num,
              Int.mul_comm (Int.ofNat a1.den) b2.num, Int.mul_assoc b2.num, ← Int.mul_assoc]

theorem QFrac.invRaw_eqv (a b : QFrac) (h : QFrac.eqv a b) :
    QFrac.eqv (QFrac.invRaw a) (QFrac.invRaw b) := by
  unfold QFrac.eqv at h
  have ha_pos : (0 : Int) < Int.ofNat a.den := QFrac.int_ofNat_pos a.den a.den_pos
  have hb_pos : (0 : Int) < Int.ofNat b.den := QFrac.int_ofNat_pos b.den b.den_pos
  unfold QFrac.invRaw
  by_cases h1 : 0 < a.num
  · have h2 : 0 < b.num := by
      have hprod : 0 < b.num * Int.ofNat a.den := by
        rw [← h]
        exact Int.mul_pos h1 hb_pos
      cases Int.lt_trichotomy 0 b.num with
      | inl hp => exact hp
      | inr hr =>
        cases hr with
        | inl hz => rw [← hz, Int.zero_mul] at hprod; omega
        | inr hn =>
          have hneg : b.num * Int.ofNat a.den < 0 := by
            have := Int.mul_pos (show 0 < -b.num by omega) ha_pos
            rw [Int.neg_mul] at this
            omega
          omega
    rw [dite_eq_left h1, dite_eq_left h2]
    unfold QFrac.eqv
    have ha_abs : Int.ofNat a.num.natAbs = a.num := QFrac.ofNat_natAbs_of_pos a.num h1
    have hb_abs : Int.ofNat b.num.natAbs = b.num := QFrac.ofNat_natAbs_of_pos b.num h2
    rw [ha_abs, hb_abs, Int.mul_comm (Int.ofNat a.den) b.num, Int.mul_comm (Int.ofNat b.den) a.num]
    exact h.symm
  · rw [dite_eq_right h1]
    by_cases h1n : a.num < 0
    · have h2n : b.num < 0 := by
        have hprod : b.num * Int.ofNat a.den < 0 := by
          rw [← h]
          have := Int.mul_pos (show 0 < -a.num by omega) hb_pos
          rw [Int.neg_mul] at this
          omega
        cases Int.lt_trichotomy b.num 0 with
        | inl hn => exact hn
        | inr hr =>
          cases hr with
          | inl hz => rw [hz, Int.zero_mul] at hprod; omega
          | inr hp =>
            have := Int.mul_pos hp ha_pos
            omega
      have h2p : ¬ (0 < b.num) := by omega
      rw [dite_eq_left h1n, dite_eq_right h2p, dite_eq_left h2n]
      unfold QFrac.eqv
      have ha_abs : Int.ofNat a.num.natAbs = -a.num := QFrac.ofNat_natAbs_of_neg a.num h1n
      have hb_abs : Int.ofNat b.num.natAbs = -b.num := QFrac.ofNat_natAbs_of_neg b.num h2n
      rw [ha_abs, hb_abs, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.neg_mul, Int.mul_neg, Int.neg_neg,
          Int.mul_comm (Int.ofNat a.den) b.num, Int.mul_comm (Int.ofNat b.den) a.num]
      exact h.symm
    · have ha0 : a.num = 0 := by omega
      have hb0 : b.num = 0 := by
        rw [ha0, Int.zero_mul] at h
        cases Int.mul_eq_zero.mp h.symm with
        | inl hb => exact hb
        | inr had => omega
      have h2p : ¬ (0 < b.num) := by omega
      have h2n : ¬ (b.num < 0) := by omega
      rw [dite_eq_right h1n, dite_eq_right h2p, dite_eq_right h2n]
      rfl

def qLift2 (β : Sort _) (f : QFrac → QFrac → β)
    (hr : ∀ a b1 b2, QFrac.eqv b1 b2 → f a b1 = f a b2)
    (hl : ∀ a1 a2 b, QFrac.eqv a1 a2 → f a1 b = f a2 b)
    (x y : QRat) : β :=
  Quot.lift
    (fun a => Quot.lift (fun b => f a b) (fun b1 b2 hb => hr a b1 b2 hb) y)
    (fun a1 a2 ha => by
      induction y using Quot.ind with
      | _ b => exact hl a1 a2 b ha)
    x

def qAdd (x y : QRat) : QRat :=
  qLift2 QRat (fun a b => Quot.mk QFrac.eqv (QFrac.addRaw a b))
    (fun a b1 b2 hb => Quot.sound (QFrac.addRaw_eqv a a b1 b2 (QFrac.eqv_refl a) hb))
    (fun a1 a2 b ha => Quot.sound (QFrac.addRaw_eqv a1 a2 b b ha (QFrac.eqv_refl b)))
    x y

def qNeg (x : QRat) : QRat :=
  Quot.lift (fun a => Quot.mk QFrac.eqv (QFrac.negRaw a))
    (fun a b h => Quot.sound (QFrac.negRaw_eqv a b h))
    x

def qMul (x y : QRat) : QRat :=
  qLift2 QRat (fun a b => Quot.mk QFrac.eqv (QFrac.mulRaw a b))
    (fun a b1 b2 hb => Quot.sound (QFrac.mulRaw_eqv a a b1 b2 (QFrac.eqv_refl a) hb))
    (fun a1 a2 b ha => Quot.sound (QFrac.mulRaw_eqv a1 a2 b b ha (QFrac.eqv_refl b)))
    x y

def qInv (x : QRat) : QRat :=
  Quot.lift (fun a => Quot.mk QFrac.eqv (QFrac.invRaw a))
    (fun a b h => Quot.sound (QFrac.invRaw_eqv a b h))
    x

def QFrac.ltRaw (a b : QFrac) : Prop :=
  a.num * Int.ofNat b.den < b.num * Int.ofNat a.den

theorem QFrac.ltRaw_iff_left (a1 a2 b : QFrac) (ha : QFrac.eqv a1 a2) :
    QFrac.ltRaw a1 b ↔ QFrac.ltRaw a2 b := by
  unfold QFrac.eqv at ha
  unfold QFrac.ltRaw
  have hd1 := QFrac.int_ofNat_pos a1.den a1.den_pos
  have hd2 := QFrac.int_ofNat_pos a2.den a2.den_pos
  constructor
  · intro h
    have hm : (a1.num * Int.ofNat b.den) * Int.ofNat a2.den < (b.num * Int.ofNat a1.den) * Int.ofNat a2.den :=
      Int.mul_lt_mul_of_pos_right h hd2
    have hL : (a1.num * Int.ofNat b.den) * Int.ofNat a2.den
            = (a2.num * Int.ofNat b.den) * Int.ofNat a1.den := by
      calc
        a1.num * Int.ofNat b.den * Int.ofNat a2.den
            = (a1.num * Int.ofNat a2.den) * Int.ofNat b.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den), ← Int.mul_assoc]
        _ = (a2.num * Int.ofNat a1.den) * Int.ofNat b.den := by rw [ha]
        _ = a2.num * Int.ofNat b.den * Int.ofNat a1.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a1.den), ← Int.mul_assoc]
    have hR : (b.num * Int.ofNat a1.den) * Int.ofNat a2.den
            = (b.num * Int.ofNat a2.den) * Int.ofNat a1.den := by
      rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a1.den), ← Int.mul_assoc]
    rw [hL, hR] at hm
    exact Int.lt_of_mul_lt_mul_right hm (Int.le_of_lt hd1)
  · intro h
    have hm : (a2.num * Int.ofNat b.den) * Int.ofNat a1.den < (b.num * Int.ofNat a2.den) * Int.ofNat a1.den :=
      Int.mul_lt_mul_of_pos_right h hd1
    have hL : (a2.num * Int.ofNat b.den) * Int.ofNat a1.den
            = (a1.num * Int.ofNat b.den) * Int.ofNat a2.den := by
      calc
        a2.num * Int.ofNat b.den * Int.ofNat a1.den
            = (a2.num * Int.ofNat a1.den) * Int.ofNat b.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den), ← Int.mul_assoc]
        _ = (a1.num * Int.ofNat a2.den) * Int.ofNat b.den := by rw [ha]
        _ = a1.num * Int.ofNat b.den * Int.ofNat a2.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a2.den), ← Int.mul_assoc]
    have hR : (b.num * Int.ofNat a2.den) * Int.ofNat a1.den
            = (b.num * Int.ofNat a1.den) * Int.ofNat a2.den := by
      rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a2.den), ← Int.mul_assoc]
    rw [hL, hR] at hm
    exact Int.lt_of_mul_lt_mul_right hm (Int.le_of_lt hd2)

theorem QFrac.ltRaw_iff_right (a b1 b2 : QFrac) (hb : QFrac.eqv b1 b2) :
    QFrac.ltRaw a b1 ↔ QFrac.ltRaw a b2 := by
  unfold QFrac.eqv at hb
  unfold QFrac.ltRaw
  have hd1 := QFrac.int_ofNat_pos b1.den b1.den_pos
  have hd2 := QFrac.int_ofNat_pos b2.den b2.den_pos
  constructor
  · intro h
    have hm := Int.mul_lt_mul_of_pos_right h hd2
    have hL : (a.num * Int.ofNat b1.den) * Int.ofNat b2.den
            = (a.num * Int.ofNat b2.den) * Int.ofNat b1.den := by
      rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b1.den), ← Int.mul_assoc]
    have hR : (b1.num * Int.ofNat a.den) * Int.ofNat b2.den
            = (b2.num * Int.ofNat a.den) * Int.ofNat b1.den := by
      calc
        b1.num * Int.ofNat a.den * Int.ofNat b2.den
            = (b1.num * Int.ofNat b2.den) * Int.ofNat a.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den), ← Int.mul_assoc]
        _ = (b2.num * Int.ofNat b1.den) * Int.ofNat a.den := by rw [hb]
        _ = b2.num * Int.ofNat a.den * Int.ofNat b1.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b1.den), ← Int.mul_assoc]
    rw [hL, hR] at hm
    exact Int.lt_of_mul_lt_mul_right hm (Int.le_of_lt hd1)
  · intro h
    have hm := Int.mul_lt_mul_of_pos_right h hd1
    have hL : (a.num * Int.ofNat b2.den) * Int.ofNat b1.den
            = (a.num * Int.ofNat b1.den) * Int.ofNat b2.den := by
      rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b2.den), ← Int.mul_assoc]
    have hR : (b2.num * Int.ofNat a.den) * Int.ofNat b1.den
            = (b1.num * Int.ofNat a.den) * Int.ofNat b2.den := by
      calc
        b2.num * Int.ofNat a.den * Int.ofNat b1.den
            = (b2.num * Int.ofNat b1.den) * Int.ofNat a.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den), ← Int.mul_assoc]
        _ = (b1.num * Int.ofNat b2.den) * Int.ofNat a.den := by rw [hb]
        _ = b1.num * Int.ofNat a.den * Int.ofNat b2.den := by
              rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b2.den), ← Int.mul_assoc]
    rw [hL, hR] at hm
    exact Int.lt_of_mul_lt_mul_right hm (Int.le_of_lt hd2)

def qLt (x y : QRat) : Prop :=
  qLift2 Prop QFrac.ltRaw
    (fun a b1 b2 hb => propext (QFrac.ltRaw_iff_right a b1 b2 hb))
    (fun a1 a2 b ha => propext (QFrac.ltRaw_iff_left a1 a2 b ha))
    x y

theorem qAdd_comm (x y : QRat) : qAdd x y = qAdd y x := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      apply Quot.sound
      change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (b.den * a.den) =
             (b.num * Int.ofNat a.den + a.num * Int.ofNat b.den) * Int.ofNat (a.den * b.den)
      rw [Int.add_comm, Nat.mul_comm b.den a.den]

theorem qAdd_assoc (x y z : QRat) : qAdd (qAdd x y) z = qAdd x (qAdd y z) := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      induction z using Quot.ind with
      | _ c =>
        apply Quot.sound
        change ((a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat c.den + c.num * Int.ofNat (a.den * b.den)) * Int.ofNat (a.den * (b.den * c.den)) =
               (a.num * Int.ofNat (b.den * c.den) + (b.num * Int.ofNat c.den + c.num * Int.ofNat b.den) * Int.ofNat a.den) * Int.ofNat ((a.den * b.den) * c.den)
        rw [QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul]
        rw [Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul]
        have hden : Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den) = Int.ofNat a.den * Int.ofNat b.den * Int.ofNat c.den :=
          (Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den)).symm
        rw [hden]
        have h1 : a.num * Int.ofNat b.den * Int.ofNat c.den = a.num * (Int.ofNat b.den * Int.ofNat c.den) :=
          Int.mul_assoc a.num (Int.ofNat b.den) (Int.ofNat c.den)
        have h2 : b.num * Int.ofNat a.den * Int.ofNat c.den = b.num * Int.ofNat c.den * Int.ofNat a.den := by
          rw [Int.mul_assoc b.num, Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den), ← Int.mul_assoc b.num]
        have h3 : c.num * (Int.ofNat a.den * Int.ofNat b.den) = c.num * Int.ofNat b.den * Int.ofNat a.den := by
          rw [Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den), ← Int.mul_assoc]
        rw [h1, h2, h3, Int.add_assoc]

theorem qZero_add (x : QRat) : qAdd qZero x = x := by
  induction x using Quot.ind with
  | _ a =>
    change Quot.mk QFrac.eqv (QFrac.addRaw (QFrac.mk 0 1 (by decide)) a) = Quot.mk QFrac.eqv a
    apply Quot.sound
    change ((0 : Int) * Int.ofNat a.den + a.num * (1 : Int)) * Int.ofNat a.den = a.num * Int.ofNat (1 * a.den)
    rw [Int.zero_mul, Int.zero_add, Int.mul_one, Nat.one_mul]

theorem qAdd_neg (x : QRat) : qAdd x (qNeg x) = qZero := by
  induction x using Quot.ind with
  | _ a =>
    change Quot.mk QFrac.eqv (QFrac.addRaw a (QFrac.negRaw a)) = Quot.mk QFrac.eqv (QFrac.mk 0 1 (by decide))
    apply Quot.sound
    change (a.num * Int.ofNat a.den + (-a.num) * Int.ofNat a.den) * (1 : Int) = (0 : Int) * Int.ofNat (a.den * a.den)
    rw [Int.neg_mul, Int.add_right_neg, Int.zero_mul, Int.zero_mul]

theorem qMul_comm (x y : QRat) : qMul x y = qMul y x := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      apply Quot.sound
      change (a.num * b.num) * Int.ofNat (b.den * a.den) = (b.num * a.num) * Int.ofNat (a.den * b.den)
      rw [Int.mul_comm a.num b.num, Nat.mul_comm b.den a.den]

theorem qMul_assoc (x y z : QRat) : qMul (qMul x y) z = qMul x (qMul y z) := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      induction z using Quot.ind with
      | _ c =>
        apply Quot.sound
        change ((a.num * b.num) * c.num) * Int.ofNat (a.den * (b.den * c.den)) =
               (a.num * (b.num * c.num)) * Int.ofNat ((a.den * b.den) * c.den)
        rw [Int.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]

theorem qOne_mul (x : QRat) : qMul qOne x = x := by
  induction x using Quot.ind with
  | _ a =>
    change Quot.mk QFrac.eqv (QFrac.mulRaw (QFrac.mk 1 1 (by decide)) a) = Quot.mk QFrac.eqv a
    apply Quot.sound
    change ((1 : Int) * a.num) * Int.ofNat a.den = a.num * Int.ofNat (1 * a.den)
    rw [Int.one_mul, Nat.one_mul]

theorem qLeft_distrib (x y z : QRat) : qMul x (qAdd y z) = qAdd (qMul x y) (qMul x z) := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      induction z using Quot.ind with
      | _ c =>
        apply Quot.sound
        change (a.num * (b.num * Int.ofNat c.den + c.num * Int.ofNat b.den)) * Int.ofNat ((a.den * b.den) * (a.den * c.den)) =
               ((a.num * b.num) * Int.ofNat (a.den * c.den) + (a.num * c.num) * Int.ofNat (a.den * b.den)) * Int.ofNat (a.den * (b.den * c.den))
        rw [QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul, QFrac.ofNat_mul]
        rw [Int.mul_add, Int.add_mul, Int.add_mul]
        have h1 : a.num * (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den))
                = a.num * b.num * (Int.ofNat a.den * Int.ofNat c.den) * (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
          calc
            a.num * (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den))
                = (a.num * b.num) * Int.ofNat c.den * ((Int.ofNat a.den * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat b.den)) := by
                  rw [← Int.mul_assoc a.num b.num (Int.ofNat c.den),
                      Int.mul_comm (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat c.den)]
            _ = (a.num * b.num) * (Int.ofNat a.den * Int.ofNat c.den) * (Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den)) := by
                  rw [Int.mul_assoc, ← Int.mul_assoc (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat c.den),
                      Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat c.den),
                      Int.mul_assoc (Int.ofNat a.den * Int.ofNat c.den), ← Int.mul_assoc]
            _ = a.num * b.num * (Int.ofNat a.den * Int.ofNat c.den) * (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
                  rw [Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat b.den),
                      Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den)]
        have h2 : a.num * (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den))
                = a.num * c.num * (Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
          calc
            a.num * (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den))
                = (a.num * c.num) * Int.ofNat b.den * ((Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den)) := by
                  rw [← Int.mul_assoc a.num c.num (Int.ofNat b.den)]
            _ = (a.num * c.num) * (Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den)) := by
                  rw [Int.mul_assoc, ← Int.mul_assoc (Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat b.den),
                      Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat b.den),
                      Int.mul_assoc (Int.ofNat a.den * Int.ofNat b.den), ← Int.mul_assoc]
            _ = a.num * c.num * (Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
                  rw [← Int.mul_assoc (Int.ofNat b.den) (Int.ofNat a.den) (Int.ofNat c.den),
                      Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den),
                      Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den)]
        rw [h1, h2]

theorem qMul_inv_cancel (x : QRat) (hx : x ≠ qZero) : qMul x (qInv x) = qOne := by
  induction x using Quot.ind with
  | _ a =>
    have hne : a.num ≠ 0 := by
      intro h0
      apply hx
      apply Quot.sound
      unfold QFrac.eqv
      rw [h0, Int.zero_mul, Int.zero_mul]
    change Quot.mk QFrac.eqv (QFrac.mulRaw a (QFrac.invRaw a)) = Quot.mk QFrac.eqv (QFrac.mk 1 1 (by decide))
    apply Quot.sound
    unfold QFrac.invRaw
    by_cases hpos : 0 < a.num
    · rw [dite_eq_left hpos]
      change (a.num * Int.ofNat a.den) * (1 : Int) = (1 : Int) * Int.ofNat (a.den * a.num.natAbs)
      rw [QFrac.ofNat_mul, QFrac.ofNat_natAbs_of_pos a.num hpos, Int.mul_one, Int.one_mul, Int.mul_comm]
    · have hneg : a.num < 0 := by omega
      rw [dite_eq_right hpos, dite_eq_left hneg]
      change (a.num * (-Int.ofNat a.den)) * (1 : Int) = (1 : Int) * Int.ofNat (a.den * a.num.natAbs)
      rw [QFrac.ofNat_mul, QFrac.ofNat_natAbs_of_neg a.num hneg, Int.mul_one, Int.one_mul, Int.mul_neg, Int.mul_neg, Int.mul_comm]

theorem qZero_lt_one : qLt qZero qOne := by
  change (0 : Int) * Int.ofNat 1 < (1 : Int) * Int.ofNat 1
  decide

theorem qLt_irrefl (x : QRat) : ¬ qLt x x := by
  induction x using Quot.ind with
  | _ a =>
    change ¬ (a.num * Int.ofNat a.den < a.num * Int.ofNat a.den)
    omega

theorem qLt_trans (x y z : QRat) (hxy : qLt x y) (hyz : qLt y z) : qLt x z := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      induction z using Quot.ind with
      | _ c =>
        change a.num * Int.ofNat b.den < b.num * Int.ofNat a.den at hxy
        change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hyz
        change a.num * Int.ofNat c.den < c.num * Int.ofNat a.den
        have ha := QFrac.int_ofNat_pos a.den a.den_pos
        have hb := QFrac.int_ofNat_pos b.den b.den_pos
        have hc := QFrac.int_ofNat_pos c.den c.den_pos
        have hm1 := Int.mul_lt_mul_of_pos_right hxy hc
        have hm2 := Int.mul_lt_mul_of_pos_right hyz ha
        have hmid : (b.num * Int.ofNat a.den) * Int.ofNat c.den = (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
          rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den), ← Int.mul_assoc]
        rw [hmid] at hm1
        have htr := Int.lt_trans hm1 hm2
        have hL : a.num * Int.ofNat b.den * Int.ofNat c.den = (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
          rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den), ← Int.mul_assoc]
        have hR : c.num * Int.ofNat b.den * Int.ofNat a.den = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
          rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den), ← Int.mul_assoc]
        rw [hL, hR] at htr
        exact Int.lt_of_mul_lt_mul_right htr (Int.le_of_lt hb)

theorem qLt_add_left (x y z : QRat) (hyz : qLt y z) : qLt (qAdd x y) (qAdd x z) := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      induction z using Quot.ind with
      | _ c =>
        change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hyz
        change QFrac.ltRaw (QFrac.addRaw a b) (QFrac.addRaw a c)
        unfold QFrac.ltRaw QFrac.addRaw
        rw [QFrac.ofNat_mul, QFrac.ofNat_mul, Int.add_mul, Int.add_mul]
        have hsame : a.num * Int.ofNat b.den * (Int.ofNat a.den * Int.ofNat c.den)
                   = a.num * Int.ofNat c.den * (Int.ofNat a.den * Int.ofNat b.den) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (Int.ofNat b.den) (Int.ofNat a.den),
              Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), Int.mul_assoc (Int.ofNat a.den),
              Int.mul_comm (Int.ofNat b.den) (Int.ofNat c.den),
              ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den),
              Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
              Int.mul_assoc (Int.ofNat c.den), ← Int.mul_assoc]
        have hpos : (0 : Int) < Int.ofNat a.den * Int.ofNat a.den :=
          Int.mul_pos (QFrac.int_ofNat_pos a.den a.den_pos) (QFrac.int_ofNat_pos a.den a.den_pos)
        have hm := Int.mul_lt_mul_of_pos_right hyz hpos
        have hL : b.num * Int.ofNat a.den * (Int.ofNat a.den * Int.ofNat c.den)
                = (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat a.den) := by
          rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
              ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den),
              Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
              Int.mul_assoc (Int.ofNat c.den), ← Int.mul_assoc]
        have hR : c.num * Int.ofNat a.den * (Int.ofNat a.den * Int.ofNat b.den)
                = (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat a.den) := by
          rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den),
              ← Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den),
              Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den),
              Int.mul_assoc (Int.ofNat b.den), ← Int.mul_assoc]
        rw [hsame, hL, hR]
        exact Int.add_lt_add_left hm _

theorem qLt_mul_pos (x y : QRat) (hx : qLt qZero x) (hy : qLt qZero y) :
    qLt qZero (qMul x y) := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      change (0 : Int) * Int.ofNat a.den < a.num * (1 : Int) at hx
      change (0 : Int) * Int.ofNat b.den < b.num * (1 : Int) at hy
      change (0 : Int) * Int.ofNat (a.den * b.den) < (a.num * b.num) * (1 : Int)
      rw [Int.zero_mul, Int.mul_one] at hx hy ⊢
      exact Int.mul_pos hx hy

theorem qLt_total (x y : QRat) : qLt x y ∨ x = y ∨ qLt y x := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      cases Int.lt_trichotomy (a.num * Int.ofNat b.den) (b.num * Int.ofNat a.den) with
      | inl hlt => exact Or.inl hlt
      | inr hrest =>
        cases hrest with
        | inl heq => exact Or.inr (Or.inl (Quot.sound heq))
        | inr hgt => exact Or.inr (Or.inr hgt)

def qField : OrderedCharZeroField where
  R := QRat
  zero := qZero
  one := qOne
  add := qAdd
  neg := qNeg
  mul := qMul
  inv := qInv
  lt := qLt
  add_comm := qAdd_comm
  add_assoc := qAdd_assoc
  zero_add := qZero_add
  add_neg := qAdd_neg
  mul_comm := qMul_comm
  mul_assoc := qMul_assoc
  one_mul := qOne_mul
  left_distrib := qLeft_distrib
  mul_inv_cancel := qMul_inv_cancel
  zero_lt_one := qZero_lt_one
  lt_irrefl := qLt_irrefl
  lt_trans := qLt_trans
  lt_add_left := qLt_add_left
  lt_mul_pos := qLt_mul_pos
  lt_total := qLt_total

-- ==========================================================================
-- Part 3: Constructive Order-Bool, ReLU, Abs, and Exact Floor on `QRat`
-- ==========================================================================

def QFrac.leBool (a b : QFrac) : Bool :=
  decide (a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den)

theorem QFrac.leBool_eq_left (a1 a2 b : QFrac) (ha : QFrac.eqv a1 a2) :
    QFrac.leBool a1 b = QFrac.leBool a2 b := by
  unfold QFrac.leBool
  have hiff : (a1.num * Int.ofNat b.den ≤ b.num * Int.ofNat a1.den) ↔
              (a2.num * Int.ofNat b.den ≤ b.num * Int.ofNat a2.den) := by
    have hlt := QFrac.ltRaw_iff_left a1 a2 b ha
    unfold QFrac.ltRaw at hlt
    have heqv_iff : (a1.num * Int.ofNat b.den = b.num * Int.ofNat a1.den) ↔
                    (a2.num * Int.ofNat b.den = b.num * Int.ofNat a2.den) := by
      constructor
      · intro h; exact QFrac.eqv_trans a2 a1 b (QFrac.eqv_symm a1 a2 ha) h
      · intro h; exact QFrac.eqv_trans a1 a2 b ha h
    constructor
    · intro hle
      cases Int.lt_or_eq_of_le hle with
      | inl h => exact Int.le_of_lt (hlt.mp h)
      | inr h => exact Int.le_of_eq (heqv_iff.mp h)
    · intro hle
      cases Int.lt_or_eq_of_le hle with
      | inl h => exact Int.le_of_lt (hlt.mpr h)
      | inr h => exact Int.le_of_eq (heqv_iff.mpr h)
  cases hdec1 : decide (a1.num * Int.ofNat b.den ≤ b.num * Int.ofNat a1.den) with
  | true =>
    have h1 := of_decide_eq_true hdec1
    exact (decide_eq_true (hiff.mp h1)).symm
  | false =>
    have h1 := of_decide_eq_false hdec1
    have h2 : ¬ (a2.num * Int.ofNat b.den ≤ b.num * Int.ofNat a2.den) := fun h => h1 (hiff.mpr h)
    exact (decide_eq_false h2).symm

theorem QFrac.leBool_eq_right (a b1 b2 : QFrac) (hb : QFrac.eqv b1 b2) :
    QFrac.leBool a b1 = QFrac.leBool a b2 := by
  unfold QFrac.leBool
  have hiff : (a.num * Int.ofNat b1.den ≤ b1.num * Int.ofNat a.den) ↔
              (a.num * Int.ofNat b2.den ≤ b2.num * Int.ofNat a.den) := by
    have hlt := QFrac.ltRaw_iff_right a b1 b2 hb
    unfold QFrac.ltRaw at hlt
    have heqv_iff : (a.num * Int.ofNat b1.den = b1.num * Int.ofNat a.den) ↔
                    (a.num * Int.ofNat b2.den = b2.num * Int.ofNat a.den) := by
      constructor
      · intro h; exact QFrac.eqv_trans a b1 b2 h hb
      · intro h; exact QFrac.eqv_trans a b2 b1 h (QFrac.eqv_symm b1 b2 hb)
    constructor
    · intro hle
      cases Int.lt_or_eq_of_le hle with
      | inl h => exact Int.le_of_lt (hlt.mp h)
      | inr h => exact Int.le_of_eq (heqv_iff.mp h)
    · intro hle
      cases Int.lt_or_eq_of_le hle with
      | inl h => exact Int.le_of_lt (hlt.mpr h)
      | inr h => exact Int.le_of_eq (heqv_iff.mpr h)
  cases hdec1 : decide (a.num * Int.ofNat b1.den ≤ b1.num * Int.ofNat a.den) with
  | true =>
    have h1 := of_decide_eq_true hdec1
    exact (decide_eq_true (hiff.mp h1)).symm
  | false =>
    have h1 := of_decide_eq_false hdec1
    have h2 : ¬ (a.num * Int.ofNat b2.den ≤ b2.num * Int.ofNat a.den) := fun h => h1 (hiff.mpr h)
    exact (decide_eq_false h2).symm

def qLeBool (x y : QRat) : Bool :=
  qLift2 Bool QFrac.leBool
    (fun a b1 b2 hb => QFrac.leBool_eq_right a b1 b2 hb)
    (fun a1 a2 b ha => QFrac.leBool_eq_left a1 a2 b ha)
    x y

theorem qLeBool_eq_true_iff (x y : QRat) :
    qLeBool x y = true ↔ qField.le x y := by
  induction x using Quot.ind with
  | _ a =>
    induction y using Quot.ind with
    | _ b =>
      change QFrac.leBool a b = true ↔ (QFrac.ltRaw a b ∨ Quot.mk QFrac.eqv a = Quot.mk QFrac.eqv b)
      unfold QFrac.leBool QFrac.ltRaw
      constructor
      · intro h
        have hle := of_decide_eq_true h
        cases Int.lt_or_eq_of_le hle with
        | inl hlt => exact Or.inl hlt
        | inr heq => exact Or.inr (Quot.sound heq)
      · intro h
        cases h with
        | inl hlt => exact decide_eq_true (Int.le_of_lt hlt)
        | inr heq =>
          have hnotgt : ¬ (b.num * Int.ofNat a.den < a.num * Int.ofNat b.den) := by
            intro hgt
            have hq : qField.lt (Quot.mk QFrac.eqv b) (Quot.mk QFrac.eqv a) := hgt
            rw [heq] at hq
            exact qField.lt_irrefl _ hq
          exact decide_eq_true (by omega)

def qRelu (x : QRat) : QRat :=
  if qLeBool qZero x then x else qZero

def qAbs (x : QRat) : QRat :=
  if qLeBool qZero x then x else qNeg x

theorem qRelu_of_nonneg (x : QRat) (hx : qField.le qZero x) : qRelu x = x := by
  unfold qRelu
  rw [(qLeBool_eq_true_iff qZero x).mpr hx]
  rfl

theorem qRelu_of_nonpos (x : QRat) (hx : qField.le x qZero) : qRelu x = qZero := by
  unfold qRelu
  cases h : qLeBool qZero x with
  | false => rfl
  | true =>
    have hge := (qLeBool_eq_true_iff qZero x).mp h
    exact qField.le_antisymm x qZero hx hge

theorem qAbs_of_nonneg (x : QRat) (hx : qField.le qZero x) : qAbs x = x := by
  unfold qAbs
  rw [(qLeBool_eq_true_iff qZero x).mpr hx]
  rfl

theorem qAbs_of_nonpos (x : QRat) (hx : qField.le x qZero) : qAbs x = qNeg x := by
  unfold qAbs
  cases h : qLeBool qZero x with
  | false => rfl
  | true =>
    have hge := (qLeBool_eq_true_iff qZero x).mp h
    have heq := qField.le_antisymm x qZero hx hge
    rw [heq]
    exact (qField.neg_zero).symm

theorem qAbs_pos_of_ne_zero (x : QRat) (hx : x ≠ qZero) : qField.lt qZero (qAbs x) := by
  cases qField.lt_total qZero x with
  | inl hpos =>
    rw [qAbs_of_nonneg x (Or.inl hpos)]
    exact hpos
  | inr hr =>
    cases hr with
    | inl h0 => exact False.elim (hx h0.symm)
    | inr hneg =>
      rw [qAbs_of_nonpos x (Or.inl hneg)]
      exact qField.pos_neg_of_lt_zero x hneg

theorem qAbs_mul_pos (s h : QRat) (hh : qField.lt qZero h) :
    qAbs (qMul s h) = qMul (qAbs s) h := by
  cases qField.lt_total qZero s with
  | inl hpos =>
    have hsh : qField.lt qZero (qMul s h) := qField.lt_mul_pos s h hpos hh
    rw [qAbs_of_nonneg (qMul s h) (Or.inl hsh), qAbs_of_nonneg s (Or.inl hpos)]
  | inr hr =>
    cases hr with
    | inl h0 =>
      rw [← h0]
      have hz : qMul qZero h = qZero := qField.zero_mul h
      rw [hz, qAbs_of_nonneg qZero (qField.le_refl qZero), hz]
    | inr hneg =>
      have hns : qField.lt qZero (qNeg s) := qField.pos_neg_of_lt_zero s hneg
      have hsh_neg : qField.lt (qMul s h) qZero := by
        have hp : qField.lt qZero (qMul (qNeg s) h) := qField.lt_mul_pos (qNeg s) h hns hh
        have hnm : qMul (qNeg s) h = qNeg (qMul s h) := qField.neg_mul s h
        rw [hnm] at hp
        have hlt : qField.lt (qNeg (qNeg (qMul s h))) qZero := qField.lt_zero_of_pos_neg (qNeg (qMul s h)) hp
        have hnn : qNeg (qNeg (qMul s h)) = qMul s h := qField.neg_neg (qMul s h)
        rw [hnn] at hlt
        exact hlt
      rw [qAbs_of_nonpos (qMul s h) (Or.inl hsh_neg), qAbs_of_nonpos s (Or.inl hneg)]
      exact (qField.neg_mul s h).symm

/-- Exact constructive floor integer on `QRat` via Euclidean `Int.ediv`. -/
def QFrac.floorRaw (a : QFrac) : Int :=
  Int.ediv a.num (Int.ofNat a.den)

theorem QFrac.ediv_unique (n d q : Int) (hd : 0 < d) (hlo : q * d ≤ n) (hhi : n < (q + 1) * d) :
    Int.ediv n d = q := by
  have hdne : d ≠ 0 := by omega
  have hmod_ge : 0 ≤ n % d := Int.emod_nonneg n hdne
  have hmod_lt : n % d < d := Int.emod_lt_of_pos n hd
  have hdiv : n / d * d + n % d = n := Int.ediv_mul_add_emod n d
  have hlo' : n / d * d ≤ n := by omega
  have hhi' : n < (n / d + 1) * d := by
    rw [Int.add_mul, Int.one_mul]
    omega
  cases Int.lt_trichotomy (n / d) q with
  | inl hlt =>
    have hle1 : n / d + 1 ≤ q := by omega
    have hm := Int.mul_le_mul_of_nonneg_right hle1 (Int.le_of_lt hd)
    omega
  | inr hr =>
    cases hr with
    | inl heq => exact heq
    | inr hgt =>
      have hle1 : q + 1 ≤ n / d := by omega
      have hm := Int.mul_le_mul_of_nonneg_right hle1 (Int.le_of_lt hd)
      omega

theorem QFrac.floorRaw_eqv (a b : QFrac) (h : QFrac.eqv a b) :
    QFrac.floorRaw a = QFrac.floorRaw b := by
  unfold QFrac.eqv at h
  unfold QFrac.floorRaw
  have ha := QFrac.int_ofNat_pos a.den a.den_pos
  have hb := QFrac.int_ofNat_pos b.den b.den_pos
  have hane : Int.ofNat a.den ≠ 0 := by omega
  have hmod_ge : 0 ≤ a.num % Int.ofNat a.den := Int.emod_nonneg a.num hane
  have hmod_lt : a.num % Int.ofNat a.den < Int.ofNat a.den := Int.emod_lt_of_pos a.num ha
  have hdiv : a.num / Int.ofNat a.den * Int.ofNat a.den + a.num % Int.ofNat a.den = a.num :=
    Int.ediv_mul_add_emod a.num (Int.ofNat a.den)
  have hloA : a.num / Int.ofNat a.den * Int.ofNat a.den ≤ a.num := by omega
  have hhiA : a.num < (a.num / Int.ofNat a.den + 1) * Int.ofNat a.den := by
    rw [Int.add_mul, Int.one_mul]; omega
  have hloM := Int.mul_le_mul_of_nonneg_right hloA (Int.le_of_lt hb)
  have hhiM := Int.mul_lt_mul_of_pos_right hhiA hb
  rw [h] at hloM hhiM
  have hloB' : (a.num / Int.ofNat a.den * Int.ofNat b.den) * Int.ofNat a.den ≤ b.num * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
    exact hloM
  have hhiB' : b.num * Int.ofNat a.den < ((a.num / Int.ofNat a.den + 1) * Int.ofNat b.den) * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
    exact hhiM
  have hloB : a.num / Int.ofNat a.den * Int.ofNat b.den ≤ b.num :=
    Int.le_of_mul_le_mul_right hloB' ha
  have hhiB : b.num < (a.num / Int.ofNat a.den + 1) * Int.ofNat b.den :=
    Int.lt_of_mul_lt_mul_right hhiB' (Int.le_of_lt ha)
  exact (QFrac.ediv_unique b.num (Int.ofNat b.den) (a.num / Int.ofNat a.den) hb hloB hhiB).symm

def qFloorInt (x : QRat) : Int :=
  Quot.lift QFrac.floorRaw QFrac.floorRaw_eqv x

theorem qFloorInt_ofInt (k : Int) : qFloorInt (qOfInt k) = k := by
  change Int.ediv k (Int.ofNat 1) = k
  exact QFrac.ediv_unique k 1 k (by decide) (by omega) (by omega)

def qUniformFloorQuant (step x : QRat) : QRat :=
  qMul (qOfInt (qFloorInt (qField.div x step))) step

theorem qUniformFloorQuant_grid_exact (step : QRat) (hstep : step ≠ qZero) (k : Int) :
    qUniformFloorQuant step (qMul (qOfInt k) step) = qMul (qOfInt k) step := by
  unfold qUniformFloorQuant
  have hcancel : qField.div (qMul (qOfInt k) step) step = qOfInt k :=
    qField.mul_div_cancel (qOfInt k) step hstep
  rw [hcancel, qFloorInt_ofInt k]

theorem qMk_eq_of_cross (n1 n2 : Int) (d1 d2 : Nat) (h1 : 0 < d1) (h2 : 0 < d2)
    (h : n1 * Int.ofNat d2 = n2 * Int.ofNat d1) :
    qMk n1 d1 h1 = qMk n2 d2 h2 :=
  Quot.sound h

theorem qMk_lt_of_cross (n1 n2 : Int) (d1 d2 : Nat) (h1 : 0 < d1) (h2 : 0 < d2)
    (h : n1 * Int.ofNat d2 < n2 * Int.ofNat d1) :
    qField.lt (qMk n1 d1 h1) (qMk n2 d2 h2) :=
  h

theorem qMk_ne_of_cross (n1 n2 : Int) (d1 d2 : Nat) (h1 : 0 < d1) (h2 : 0 < d2)
    (h : n1 * Int.ofNat d2 ≠ n2 * Int.ofNat d1) :
    qMk n1 d1 h1 ≠ qMk n2 d2 h2 := by
  intro heq
  cases Int.lt_trichotomy (n1 * Int.ofNat d2) (n2 * Int.ofNat d1) with
  | inl hlt =>
    have hq : qField.lt (qMk n1 d1 h1) (qMk n2 d2 h2) := hlt
    rw [heq] at hq
    exact qField.lt_irrefl _ hq
  | inr hr =>
    cases hr with
    | inl hEq => exact h hEq
    | inr hgt =>
      have hq : qField.lt (qMk n2 d2 h2) (qMk n1 d1 h1) := hgt
      rw [heq] at hq
      exact qField.lt_irrefl _ hq

theorem qAdd_mk (n1 n2 : Int) (d1 d2 : Nat) (h1 : 0 < d1) (h2 : 0 < d2) :
    qAdd (qMk n1 d1 h1) (qMk n2 d2 h2) =
      qMk (n1 * Int.ofNat d2 + n2 * Int.ofNat d1) (d1 * d2) (Nat.mul_pos h1 h2) := rfl

theorem qMul_mk (n1 n2 : Int) (d1 d2 : Nat) (h1 : 0 < d1) (h2 : 0 < d2) :
    qMul (qMk n1 d1 h1) (qMk n2 d2 h2) =
      qMk (n1 * n2) (d1 * d2) (Nat.mul_pos h1 h2) := rfl

theorem qNeg_mk (n : Int) (d : Nat) (h : 0 < d) :
    qNeg (qMk n d h) = qMk (-n) d h := rfl

theorem qInv_mk_pos (n : Int) (d : Nat) (hd : 0 < d) (hn : 0 < n) :
    qInv (qMk n d hd) = qMk (Int.ofNat d) n.natAbs (by omega) := by
  change Quot.mk QFrac.eqv (QFrac.invRaw (QFrac.mk n d hd)) = qMk (Int.ofNat d) n.natAbs (by omega)
  unfold QFrac.invRaw
  rw [dite_eq_left hn]
  rfl

theorem qFloorInt_mk (n : Int) (d : Nat) (hd : 0 < d) :
    qFloorInt (qMk n d hd) = Int.ediv n (Int.ofNat d) := rfl

-- ==========================================================================
-- Part 4: Exact Quadratic Ring Extension `ExtSqrt2 F` (`a + b * sqrt(2)`)
-- ==========================================================================

/-- Exact algebraic extension `F[sqrt(2)]` representing `re + im * sqrt(2)`
    for exact rational-plus-sqrt(2) `P=8` DFT characters with zero floats. -/
structure ExtSqrt2 (F : OrderedCharZeroField) where
  re : F.R
  im : F.R

def eZero (F : OrderedCharZeroField) : ExtSqrt2 F :=
  ExtSqrt2.mk F.zero F.zero

def eOne (F : OrderedCharZeroField) : ExtSqrt2 F :=
  ExtSqrt2.mk F.one F.zero

def eSqrt2 (F : OrderedCharZeroField) : ExtSqrt2 F :=
  ExtSqrt2.mk F.zero F.one

def eOfF (F : OrderedCharZeroField) (a : F.R) : ExtSqrt2 F :=
  ExtSqrt2.mk a F.zero

def eAdd (F : OrderedCharZeroField) (x y : ExtSqrt2 F) : ExtSqrt2 F :=
  ExtSqrt2.mk (F.add x.re y.re) (F.add x.im y.im)

def eNeg (F : OrderedCharZeroField) (x : ExtSqrt2 F) : ExtSqrt2 F :=
  ExtSqrt2.mk (F.neg x.re) (F.neg x.im)

def eMul (F : OrderedCharZeroField) (x y : ExtSqrt2 F) : ExtSqrt2 F :=
  ExtSqrt2.mk
    (F.add (F.mul x.re y.re) (F.mul (F.ofNat 2) (F.mul x.im y.im)))
    (F.add (F.mul x.re y.im) (F.mul x.im y.re))

def eSq (F : OrderedCharZeroField) (x : ExtSqrt2 F) : ExtSqrt2 F :=
  eMul F x x

def eScaleF (F : OrderedCharZeroField) (c : F.R) (x : ExtSqrt2 F) : ExtSqrt2 F :=
  ExtSqrt2.mk (F.mul c x.re) (F.mul c x.im)

theorem eExt (F : OrderedCharZeroField) (x y : ExtSqrt2 F)
    (hre : x.re = y.re) (him : x.im = y.im) : x = y := by
  cases x
  cases y
  cases hre
  cases him
  rfl

theorem eAdd_comm (F : OrderedCharZeroField) (x y : ExtSqrt2 F) :
    eAdd F x y = eAdd F y x :=
  eExt F _ _ (F.add_comm x.re y.re) (F.add_comm x.im y.im)

theorem eAdd_assoc (F : OrderedCharZeroField) (x y z : ExtSqrt2 F) :
    eAdd F (eAdd F x y) z = eAdd F x (eAdd F y z) :=
  eExt F _ _ (F.add_assoc x.re y.re z.re) (F.add_assoc x.im y.im z.im)

theorem eZero_add (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eAdd F (eZero F) x = x :=
  eExt F _ _ (F.zero_add x.re) (F.zero_add x.im)

theorem eAdd_zero (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eAdd F x (eZero F) = x :=
  eExt F _ _ (F.add_zero x.re) (F.add_zero x.im)

theorem eMul_comm (F : OrderedCharZeroField) (x y : ExtSqrt2 F) :
    eMul F x y = eMul F y x := by
  apply eExt
  · change F.add (F.mul x.re y.re) (F.mul (F.ofNat 2) (F.mul x.im y.im)) =
           F.add (F.mul y.re x.re) (F.mul (F.ofNat 2) (F.mul y.im x.im))
    rw [F.mul_comm x.re y.re, F.mul_comm x.im y.im]
  · change F.add (F.mul x.re y.im) (F.mul x.im y.re) =
           F.add (F.mul y.re x.im) (F.mul y.im x.re)
    rw [F.mul_comm x.re y.im, F.mul_comm x.im y.re, F.add_comm]

theorem eMul_zero (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eMul F x (eZero F) = eZero F := by
  apply eExt
  · change F.add (F.mul x.re F.zero) (F.mul (F.ofNat 2) (F.mul x.im F.zero)) = F.zero
    rw [F.mul_zero, F.mul_zero, F.mul_zero, F.add_zero]
  · change F.add (F.mul x.re F.zero) (F.mul x.im F.zero) = F.zero
    rw [F.mul_zero, F.mul_zero, F.add_zero]

theorem eZero_mul (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eMul F (eZero F) x = eZero F := by
  rw [eMul_comm, eMul_zero]

theorem eOne_mul (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eMul F (eOne F) x = x := by
  apply eExt
  · change F.add (F.mul F.one x.re) (F.mul (F.ofNat 2) (F.mul F.zero x.im)) = x.re
    rw [F.one_mul, F.zero_mul, F.mul_zero, F.add_zero]
  · change F.add (F.mul F.one x.im) (F.mul F.zero x.re) = x.im
    rw [F.one_mul, F.zero_mul, F.add_zero]

theorem eLeft_distrib (F : OrderedCharZeroField) (x y z : ExtSqrt2 F) :
    eMul F x (eAdd F y z) = eAdd F (eMul F x y) (eMul F x z) := by
  apply eExt
  · change F.add (F.mul x.re (F.add y.re z.re)) (F.mul (F.ofNat 2) (F.mul x.im (F.add y.im z.im))) =
           F.add (F.add (F.mul x.re y.re) (F.mul (F.ofNat 2) (F.mul x.im y.im)))
                 (F.add (F.mul x.re z.re) (F.mul (F.ofNat 2) (F.mul x.im z.im)))
    rw [F.left_distrib, F.left_distrib, F.left_distrib]
    rw [F.add_assoc, ← F.add_assoc (F.mul x.re z.re) (F.mul (F.ofNat 2) (F.mul x.im y.im)),
        F.add_comm (F.mul x.re z.re) (F.mul (F.ofNat 2) (F.mul x.im y.im)),
        F.add_assoc (F.mul (F.ofNat 2) (F.mul x.im y.im)), ← F.add_assoc]
  · change F.add (F.mul x.re (F.add y.im z.im)) (F.mul x.im (F.add y.re z.re)) =
           F.add (F.add (F.mul x.re y.im) (F.mul x.im y.re))
                 (F.add (F.mul x.re z.im) (F.mul x.im z.re))
    rw [F.left_distrib, F.left_distrib]
    rw [F.add_assoc, ← F.add_assoc (F.mul x.re z.im) (F.mul x.im y.re),
        F.add_comm (F.mul x.re z.im) (F.mul x.im y.re),
        F.add_assoc (F.mul x.im y.re), ← F.add_assoc]

theorem eRight_distrib (F : OrderedCharZeroField) (x y z : ExtSqrt2 F) :
    eMul F (eAdd F x y) z = eAdd F (eMul F x z) (eMul F y z) := by
  rw [eMul_comm, eLeft_distrib, eMul_comm F z x, eMul_comm F z y]

theorem eMul_assoc (F : OrderedCharZeroField) (x y z : ExtSqrt2 F) :
    eMul F (eMul F x y) z = eMul F x (eMul F y z) := by
  apply eExt
  · change F.add (F.mul (F.add (F.mul x.re y.re) (F.mul (F.ofNat 2) (F.mul x.im y.im))) z.re)
                 (F.mul (F.ofNat 2) (F.mul (F.add (F.mul x.re y.im) (F.mul x.im y.re)) z.im)) =
           F.add (F.mul x.re (F.add (F.mul y.re z.re) (F.mul (F.ofNat 2) (F.mul y.im z.im))))
                 (F.mul (F.ofNat 2) (F.mul x.im (F.add (F.mul y.re z.im) (F.mul y.im z.re))))
    rw [F.right_distrib, F.right_distrib, F.left_distrib, F.left_distrib,
        F.left_distrib, F.left_distrib]
    have t1 : F.mul (F.mul x.re y.re) z.re = F.mul x.re (F.mul y.re z.re) :=
      F.mul_assoc x.re y.re z.re
    have t2 : F.mul (F.mul (F.ofNat 2) (F.mul x.im y.im)) z.re
            = F.mul (F.ofNat 2) (F.mul x.im (F.mul y.im z.re)) := by
      rw [F.mul_assoc, F.mul_assoc]
    have t3 : F.mul (F.ofNat 2) (F.mul (F.mul x.re y.im) z.im)
            = F.mul x.re (F.mul (F.ofNat 2) (F.mul y.im z.im)) := by
      rw [F.mul_assoc x.re y.im z.im, ← F.mul_assoc (F.ofNat 2) x.re,
          F.mul_comm (F.ofNat 2) x.re, F.mul_assoc]
    have t4 : F.mul (F.ofNat 2) (F.mul (F.mul x.im y.re) z.im)
            = F.mul (F.ofNat 2) (F.mul x.im (F.mul y.re z.im)) := by
      rw [F.mul_assoc x.im y.re z.im]
    rw [t1, t2, t3, t4]
    rw [F.add_assoc, ← F.add_assoc (F.mul (F.ofNat 2) (F.mul x.im (F.mul y.im z.re))),
        F.add_comm (F.mul (F.ofNat 2) (F.mul x.im (F.mul y.im z.re))) (F.mul x.re (F.mul (F.ofNat 2) (F.mul y.im z.im))),
        F.add_assoc (F.mul x.re (F.mul (F.ofNat 2) (F.mul y.im z.im))),
        F.add_comm (F.mul (F.ofNat 2) (F.mul x.im (F.mul y.im z.re))),
        ← F.add_assoc]
  · change F.add (F.mul (F.add (F.mul x.re y.re) (F.mul (F.ofNat 2) (F.mul x.im y.im))) z.im)
                 (F.mul (F.add (F.mul x.re y.im) (F.mul x.im y.re)) z.re) =
           F.add (F.mul x.re (F.add (F.mul y.re z.im) (F.mul y.im z.re)))
                 (F.mul x.im (F.add (F.mul y.re z.re) (F.mul (F.ofNat 2) (F.mul y.im z.im))))
    rw [F.right_distrib, F.right_distrib, F.left_distrib, F.left_distrib]
    have s1 : F.mul (F.mul x.re y.re) z.im = F.mul x.re (F.mul y.re z.im) :=
      F.mul_assoc x.re y.re z.im
    have s2 : F.mul (F.mul (F.ofNat 2) (F.mul x.im y.im)) z.im
            = F.mul x.im (F.mul (F.ofNat 2) (F.mul y.im z.im)) := by
      rw [F.mul_assoc (F.ofNat 2) (F.mul x.im y.im) z.im, F.mul_assoc x.im y.im z.im,
          ← F.mul_assoc (F.ofNat 2) x.im, F.mul_comm (F.ofNat 2) x.im, F.mul_assoc]
    have s3 : F.mul (F.mul x.re y.im) z.re = F.mul x.re (F.mul y.im z.re) :=
      F.mul_assoc x.re y.im z.re
    have s4 : F.mul (F.mul x.im y.re) z.re = F.mul x.im (F.mul y.re z.re) :=
      F.mul_assoc x.im y.re z.re
    rw [s1, s2, s3, s4]
    rw [F.add_assoc, ← F.add_assoc (F.mul x.im (F.mul (F.ofNat 2) (F.mul y.im z.im))),
        F.add_comm (F.mul x.im (F.mul (F.ofNat 2) (F.mul y.im z.im))) (F.mul x.re (F.mul y.im z.re)),
        F.add_assoc (F.mul x.re (F.mul y.im z.re)),
        F.add_comm (F.mul x.im (F.mul (F.ofNat 2) (F.mul y.im z.im))),
        ← F.add_assoc]

theorem eOfF_mul_eq_scaleF (F : OrderedCharZeroField) (c : F.R) (x : ExtSqrt2 F) :
    eMul F (eOfF F c) x = eScaleF F c x := by
  apply eExt
  · change F.add (F.mul c x.re) (F.mul (F.ofNat 2) (F.mul F.zero x.im)) = F.mul c x.re
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  · change F.add (F.mul c x.im) (F.mul F.zero x.re) = F.mul c x.im
    rw [F.zero_mul, F.add_zero]

theorem eOfF_add (F : OrderedCharZeroField) (a b : F.R) :
    eAdd F (eOfF F a) (eOfF F b) = eOfF F (F.add a b) := by
  apply eExt
  · rfl
  · change F.add F.zero F.zero = F.zero; rw [F.zero_add]

theorem eOfF_mul (F : OrderedCharZeroField) (a b : F.R) :
    eMul F (eOfF F a) (eOfF F b) = eOfF F (F.mul a b) := by
  apply eExt
  · change F.add (F.mul a b) (F.mul (F.ofNat 2) (F.mul F.zero F.zero)) = F.mul a b
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  · change F.add (F.mul a F.zero) (F.mul F.zero b) = F.zero
    rw [F.mul_zero, F.zero_mul, F.add_zero]

theorem eSqrt2_sq (F : OrderedCharZeroField) :
    eSq F (eSqrt2 F) = eOfF F (F.ofNat 2) := by
  apply eExt
  · change F.add (F.mul F.zero F.zero) (F.mul (F.ofNat 2) (F.mul F.one F.one)) = F.ofNat 2
    rw [F.zero_mul, F.one_mul, F.mul_one, F.zero_add]
  · change F.add (F.mul F.zero F.one) (F.mul F.one F.zero) = F.zero
    rw [F.zero_mul, F.mul_zero, F.add_zero]

def finSumE (F : OrderedCharZeroField) : (n : Nat) → (Fin n → ExtSqrt2 F) → ExtSqrt2 F
  | 0, _ => eZero F
  | n + 1, f => eAdd F (finSumE F n (fun i => f i.castSucc)) (f (Fin.last n))

theorem finSumE_congr (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f g : Fin n → ExtSqrt2 F), (∀ i, f i = g i) → finSumE F n f = finSumE F n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    unfold finSumE
    rw [finSumE_congr F n (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h (Fin.last n)]

theorem finSumE_const_zero (F : OrderedCharZeroField) :
    ∀ (n : Nat), finSumE F n (fun _ => eZero F) = eZero F
  | 0 => rfl
  | n + 1 => by
    unfold finSumE
    rw [finSumE_const_zero F n, eZero_add]

theorem finSumE_add (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f g : Fin n → ExtSqrt2 F),
      finSumE F n (fun i => eAdd F (f i) (g i)) = eAdd F (finSumE F n f) (finSumE F n g)
  | 0, _, _ => by unfold finSumE; rw [eZero_add]
  | n + 1, f, g => by
    unfold finSumE
    rw [finSumE_add F n (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [eAdd_assoc, ← eAdd_assoc F (finSumE F n (fun i => g i.castSucc)) (f (Fin.last n)) (g (Fin.last n)),
        eAdd_comm F (finSumE F n (fun i => g i.castSucc)) (f (Fin.last n)),
        eAdd_assoc F (f (Fin.last n)), ← eAdd_assoc]

theorem finSumE_mul_left (F : OrderedCharZeroField) (c : ExtSqrt2 F) :
    ∀ (n : Nat) (f : Fin n → ExtSqrt2 F),
      finSumE F n (fun i => eMul F c (f i)) = eMul F c (finSumE F n f)
  | 0, _ => by unfold finSumE; rw [eMul_zero]
  | n + 1, f => by
    unfold finSumE
    rw [finSumE_mul_left F c n (fun i => f i.castSucc), ← eLeft_distrib]

theorem finSumE_mul_right (F : OrderedCharZeroField) (c : ExtSqrt2 F) (n : Nat) (f : Fin n → ExtSqrt2 F) :
    finSumE F n (fun i => eMul F (f i) c) = eMul F (finSumE F n f) c := by
  rw [finSumE_congr F n (fun i => eMul F (f i) c) (fun i => eMul F c (f i)) (fun i => eMul_comm F (f i) c),
      finSumE_mul_left, eMul_comm]

theorem finSumE_swap (F : OrderedCharZeroField) :
    ∀ (m n : Nat) (f : Fin m → Fin n → ExtSqrt2 F),
      finSumE F m (fun i => finSumE F n (fun j => f i j))
      = finSumE F n (fun j => finSumE F m (fun i => f i j))
  | 0, n, _ => by
    change eZero F = finSumE F n (fun _ => eZero F)
    exact (finSumE_const_zero F n).symm
  | m + 1, n, f => by
    have hstep :
        finSumE F (m + 1) (fun i => finSumE F n (fun j => f i j))
        = eAdd F (finSumE F m (fun i => finSumE F n (fun j => f i.castSucc j)))
                 (finSumE F n (fun j => f (Fin.last m) j)) := rfl
    rw [hstep, finSumE_swap F m n (fun i j => f i.castSucc j), ← finSumE_add]
    exact finSumE_congr F n _ _ (fun _ => rfl)

theorem finSumE_ofF (F : OrderedCharZeroField) :
    ∀ (n : Nat) (f : Fin n → F.R),
      finSumE F n (fun i => eOfF F (f i)) = eOfF F (finSum F n f)
  | 0, _ => rfl
  | n + 1, f => by
    unfold finSumE finSum
    rw [finSumE_ofF F n (fun i => f i.castSucc), eOfF_add]

end PolymerLean
