-- SPDX-License-Identifier: MIT
-- Pure-Init Ordered Characteristic-0 Field, Constructive Rational Model Q,
-- and Finite-Dimensional Vector Algebra (0 Mathlib, 0 Classical.choice, 0 sorry).

namespace TransverseDAG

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
    F.neg F.zero = F.zero := by
  exact (F.neg_unique F.zero F.zero (F.zero_add F.zero)).symm

theorem OrderedCharZeroField.neg_neg (F : OrderedCharZeroField) (a : F.R) :
    F.neg (F.neg a) = a := by
  exact (F.neg_unique (F.neg a) a (F.neg_add a)).symm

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
  unfold OrderedCharZeroField.sub at h
  have h1 := congrArg (fun x => F.add x b) h
  rw [F.add_assoc, F.neg_add, F.add_zero, F.zero_add] at h1
  exact h1

theorem OrderedCharZeroField.sub_ne_zero_of_ne (F : OrderedCharZeroField) (a b : F.R)
    (h : a ≠ b) : F.sub a b ≠ F.zero := by
  intro hsub
  exact h (F.eq_of_sub_eq_zero a b hsub)

theorem OrderedCharZeroField.neg_pos_of_lt_zero (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt a F.zero) : F.lt F.zero (F.neg a) := by
  have h := F.lt_add_left (F.neg a) a F.zero ha
  rw [F.neg_add, F.add_zero] at h
  exact h

theorem OrderedCharZeroField.neg_lt_zero_of_pos (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt F.zero a) : F.lt (F.neg a) F.zero := by
  have h := F.lt_add_left (F.neg a) F.zero a ha
  rw [F.add_zero, F.neg_add] at h
  exact h

theorem OrderedCharZeroField.neg_le_zero_of_nonneg (F : OrderedCharZeroField) (a : F.R)
    (ha : F.le F.zero a) : F.le (F.neg a) F.zero := by
  rcases ha with hpos | heq
  · exact Or.inl (F.neg_lt_zero_of_pos a hpos)
  · rw [← heq, F.neg_zero]; exact Or.inr rfl

theorem OrderedCharZeroField.ne_zero_of_pos (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt F.zero a) : a ≠ F.zero := by
  intro heq
  rw [heq] at ha
  exact F.lt_irrefl F.zero ha

theorem OrderedCharZeroField.inv_pos_of_pos (F : OrderedCharZeroField) (a : F.R)
    (ha : F.lt F.zero a) : F.lt F.zero (F.inv a) := by
  have hne := F.ne_zero_of_pos a ha
  rcases F.lt_total F.zero (F.inv a) with hpos | heq | hneg
  · exact hpos
  · have hmul := F.mul_inv_cancel a hne
    rw [← heq, F.mul_zero] at hmul
    have h1 := F.zero_lt_one
    rw [← hmul] at h1
    exact False.elim (F.lt_irrefl F.zero h1)
  · have hnp : F.lt F.zero (F.neg (F.inv a)) := F.neg_pos_of_lt_zero (F.inv a) hneg
    have hprod : F.lt F.zero (F.mul a (F.neg (F.inv a))) := F.lt_mul_pos a (F.neg (F.inv a)) ha hnp
    rw [F.mul_neg, F.mul_inv_cancel a hne] at hprod
    have hneg1 : F.lt (F.neg F.one) F.zero := F.neg_lt_zero_of_pos F.one F.zero_lt_one
    exact False.elim (F.lt_irrefl F.zero (F.lt_trans F.zero (F.neg F.one) F.zero hprod hneg1))

theorem OrderedCharZeroField.sq_nonneg (F : OrderedCharZeroField) (a : F.R) :
    F.le F.zero (F.mul a a) := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact Or.inl (F.lt_mul_pos a a hpos hpos)
  · rw [← heq, F.zero_mul]; exact Or.inr rfl
  · have hnp := F.neg_pos_of_lt_zero a hneg
    have hprod := F.lt_mul_pos (F.neg a) (F.neg a) hnp hnp
    rw [F.neg_mul, F.mul_neg, F.neg_neg] at hprod
    exact Or.inl hprod

theorem OrderedCharZeroField.sq_pos_of_ne_zero (F : OrderedCharZeroField) (a : F.R)
    (ha : a ≠ F.zero) : F.lt F.zero (F.mul a a) := by
  rcases F.lt_total F.zero a with hpos | heq | hneg
  · exact F.lt_mul_pos a a hpos hpos
  · exact False.elim (ha heq.symm)
  · have hnp := F.neg_pos_of_lt_zero a hneg
    have hprod := F.lt_mul_pos (F.neg a) (F.neg a) hnp hnp
    rw [F.neg_mul, F.mul_neg, F.neg_neg] at hprod
    exact hprod

theorem OrderedCharZeroField.mul_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.mul a b) := by
  rcases ha with hap | hae
  · rcases hb with hbp | hbe
    · exact Or.inl (F.lt_mul_pos a b hap hbp)
    · rw [← hbe, F.mul_zero]; exact Or.inr rfl
  · rw [← hae, F.zero_mul]; exact Or.inr rfl

theorem OrderedCharZeroField.add_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.le F.zero b) : F.le F.zero (F.add a b) := by
  rcases ha with hap | hae
  · rcases hb with hbp | hbe
    · have h1 := F.lt_add_left a F.zero b hbp
      rw [F.add_zero] at h1
      exact Or.inl (F.lt_trans F.zero a (F.add a b) hap h1)
    · rw [← hbe, F.add_zero]; exact Or.inl hap
  · rw [← hae, F.zero_add]; exact hb

theorem OrderedCharZeroField.add_pos_of_pos_of_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.lt F.zero a) (hb : F.le F.zero b) : F.lt F.zero (F.add a b) := by
  rcases hb with hbp | hbe
  · have h1 := F.lt_add_left a F.zero b hbp
    rw [F.add_zero] at h1
    exact F.lt_trans F.zero a (F.add a b) ha h1
  · rw [← hbe, F.add_zero]; exact ha

theorem OrderedCharZeroField.add_pos_of_nonneg_of_pos (F : OrderedCharZeroField) (a b : F.R)
    (ha : F.le F.zero a) (hb : F.lt F.zero b) : F.lt F.zero (F.add a b) := by
  rw [F.add_comm]
  exact F.add_pos_of_pos_of_nonneg b a hb ha

theorem OrderedCharZeroField.add_le_of_le_of_nonneg (F : OrderedCharZeroField) (a b : F.R)
    (hb : F.le F.zero b) : F.le a (F.add a b) := by
  rcases hb with hbp | hbe
  · have h1 := F.lt_add_left a F.zero b hbp
    rw [F.add_zero] at h1
    exact Or.inl h1
  · rw [← hbe, F.add_zero]; exact Or.inr rfl

theorem OrderedCharZeroField.le_add_of_nonpos (F : OrderedCharZeroField) (a b : F.R)
    (hb : F.le b F.zero) : F.le (F.add a b) a := by
  rcases hb with hbn | hbe
  · have h1 := F.lt_add_left a b F.zero hbn
    rw [F.add_zero] at h1
    exact Or.inl h1
  · rw [hbe, F.add_zero]; exact Or.inr rfl

theorem OrderedCharZeroField.le_trans (F : OrderedCharZeroField) (a b c : F.R)
    (hab : F.le a b) (hbc : F.le b c) : F.le a c := by
  rcases hab with h1 | h1
  · rcases hbc with h2 | h2
    · exact Or.inl (F.lt_trans a b c h1 h2)
    · rw [← h2]; exact Or.inl h1
  · rw [h1]; exact hbc

theorem OrderedCharZeroField.two_mul (F : OrderedCharZeroField) (a : F.R) :
    F.mul (F.ofNat 2) a = F.add a a := by
  change F.mul (F.add (F.add F.zero F.one) F.one) a = F.add a a
  rw [F.zero_add, F.right_distrib, F.one_mul]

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

theorem OrderedCharZeroField.inv_mul_eq (F : OrderedCharZeroField) (a b : F.R)
    (ha : a ≠ F.zero) (hb : b ≠ F.zero) :
    F.inv (F.mul a b) = F.mul (F.inv a) (F.inv b) := by
  have hab : F.mul a b ≠ F.zero := F.mul_ne_zero a b ha hb
  have h1 : F.mul (F.mul a b) (F.mul (F.inv a) (F.inv b)) = F.one := by
    rw [F.mul_assoc a b (F.mul (F.inv a) (F.inv b)),
        ← F.mul_assoc b (F.inv a) (F.inv b), F.mul_comm b (F.inv a),
        F.mul_assoc (F.inv a) b (F.inv b), F.mul_inv_cancel b hb, F.mul_one,
        F.mul_inv_cancel a ha]
  have h2 := congrArg (fun t => F.mul (F.inv (F.mul a b)) t) h1
  rw [F.mul_one, ← F.mul_assoc, F.inv_mul_cancel (F.mul a b) hab, F.one_mul] at h2
  exact h2.symm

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

theorem QFrac.ofNat_mul_eq (m n : Nat) : Int.ofNat (m * n) = Int.ofNat m * Int.ofNat n := by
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
  change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (a'.den * b.den) =
    (a'.num * Int.ofNat b.den + b.num * Int.ofNat a'.den) * Int.ofNat (a.den * b.den)
  rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul]
  have h1 : (a.num * Int.ofNat b.den) * (Int.ofNat a'.den * Int.ofNat b.den) =
      (a'.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat b.den) := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a'.den * Int.ofNat b.den),
        ← Int.mul_assoc, ← Int.mul_assoc, ha,
        Int.mul_assoc a'.num (Int.ofNat a.den) (Int.ofNat b.den),
        Int.mul_assoc a'.num (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat b.den),
        Int.mul_comm (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat b.den),
        ← Int.mul_assoc]
  have h2 : (b.num * Int.ofNat a.den) * (Int.ofNat a'.den * Int.ofNat b.den) =
      (b.num * Int.ofNat a'.den) * (Int.ofNat a.den * Int.ofNat b.den) := by
    rw [Int.mul_assoc, Int.mul_assoc, ← Int.mul_assoc (Int.ofNat a.den),
        Int.mul_comm (Int.ofNat a.den) (Int.ofNat a'.den), Int.mul_assoc (Int.ofNat a'.den)]
  rw [h1, h2]

theorem QFrac.add_comm_eqv (a b : QFrac) : QFrac.eqv (QFrac.add a b) (QFrac.add b a) := by
  change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (b.den * a.den) =
    (b.num * Int.ofNat a.den + a.num * Int.ofNat b.den) * Int.ofNat (a.den * b.den)
  rw [Int.add_comm (a.num * Int.ofNat b.den) (b.num * Int.ofNat a.den), Nat.mul_comm b.den a.den]

theorem QFrac.add_resp_right (a b b' : QFrac) (hb : QFrac.eqv b b') :
    QFrac.eqv (QFrac.add a b) (QFrac.add a b') :=
  QFrac.eqv_trans _ _ _ (QFrac.add_comm_eqv a b)
    (QFrac.eqv_trans _ _ _ (QFrac.add_resp_left b b' a hb) (QFrac.add_comm_eqv b' a))

theorem QFrac.neg_resp (a b : QFrac) (hab : QFrac.eqv a b) :
    QFrac.eqv (QFrac.neg a) (QFrac.neg b) := by
  unfold QFrac.eqv at hab ⊢
  change (-a.num) * Int.ofNat b.den = (-b.num) * Int.ofNat a.den
  rw [Int.neg_mul, Int.neg_mul, hab]

theorem QFrac.mul_resp_left (a a' b : QFrac) (ha : QFrac.eqv a a') :
    QFrac.eqv (QFrac.mul a b) (QFrac.mul a' b) := by
  unfold QFrac.eqv at ha ⊢
  change (a.num * b.num) * Int.ofNat (a'.den * b.den) =
    (a'.num * b.num) * Int.ofNat (a.den * b.den)
  rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq]
  rw [Int.mul_assoc a.num b.num _, ← Int.mul_assoc b.num (Int.ofNat a'.den) (Int.ofNat b.den),
      Int.mul_comm b.num (Int.ofNat a'.den), Int.mul_assoc (Int.ofNat a'.den) b.num (Int.ofNat b.den),
      ← Int.mul_assoc a.num (Int.ofNat a'.den) _, ha]
  rw [Int.mul_assoc a'.num (Int.ofNat a.den) (b.num * Int.ofNat b.den),
      ← Int.mul_assoc (Int.ofNat a.den) b.num (Int.ofNat b.den),
      Int.mul_comm (Int.ofNat a.den) b.num, Int.mul_assoc b.num (Int.ofNat a.den) (Int.ofNat b.den),
      ← Int.mul_assoc]

theorem QFrac.mul_comm_eqv (a b : QFrac) : QFrac.eqv (QFrac.mul a b) (QFrac.mul b a) := by
  change (a.num * b.num) * Int.ofNat (b.den * a.den) = (b.num * a.num) * Int.ofNat (a.den * b.den)
  rw [Int.mul_comm a.num b.num, Nat.mul_comm b.den a.den]

theorem QFrac.mul_resp_right (a b b' : QFrac) (hb : QFrac.eqv b b') :
    QFrac.eqv (QFrac.mul a b) (QFrac.mul a b') :=
  QFrac.eqv_trans _ _ _ (QFrac.mul_comm_eqv a b)
    (QFrac.eqv_trans _ _ _ (QFrac.mul_resp_left b b' a hb) (QFrac.mul_comm_eqv b' a))

theorem QFrac.inv_resp (a b : QFrac) (hab : QFrac.eqv a b) :
    QFrac.eqv (QFrac.inv a) (QFrac.inv b) := by
  unfold QFrac.eqv at hab
  have ha_pos := QFrac.den_int_pos a
  have hb_pos := QFrac.den_int_pos b
  unfold QFrac.inv
  cases hna : a.num with
  | ofNat m =>
    cases m with
    | zero =>
      rw [hna] at hab
      change 0 * Int.ofNat b.den = b.num * Int.ofNat a.den at hab
      rw [Int.zero_mul] at hab
      cases hnb : b.num with
      | ofNat n =>
        cases n with
        | zero => rfl
        | succ k =>
          rw [hnb] at hab
          have hgt : (0 : Int) < Int.ofNat (k + 1) * Int.ofNat a.den :=
            Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ k)) ha_pos
          rw [← hab] at hgt
          exact False.elim (Int.lt_irrefl 0 hgt)
      | negSucc k =>
        rw [hnb] at hab
        have hgt : (0 : Int) < Int.ofNat (k + 1) * Int.ofNat a.den :=
          Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ k)) ha_pos
        have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := rfl
        rw [hns, Int.neg_mul] at hab
        have h0 : Int.ofNat (k + 1) * Int.ofNat a.den = 0 := by
          have hneg := congrArg Neg.neg hab
          rw [Int.neg_zero, Int.neg_neg] at hneg
          exact hneg.symm
        rw [h0] at hgt
        exact False.elim (Int.lt_irrefl 0 hgt)
    | succ j =>
      rw [hna] at hab
      have hgt_l : (0 : Int) < Int.ofNat (j + 1) * Int.ofNat b.den :=
        Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ j)) hb_pos
      cases hnb : b.num with
      | ofNat n =>
        cases n with
        | zero =>
          rw [hnb] at hab
          change Int.ofNat (j + 1) * Int.ofNat b.den = 0 * Int.ofNat a.den at hab
          rw [Int.zero_mul] at hab
          rw [hab] at hgt_l
          exact False.elim (Int.lt_irrefl 0 hgt_l)
        | succ k =>
          rw [hnb] at hab
          unfold QFrac.eqv
          rw [Int.mul_comm (Int.ofNat a.den) (Int.ofNat (k + 1)),
              Int.mul_comm (Int.ofNat b.den) (Int.ofNat (j + 1))]
          exact hab.symm
      | negSucc k =>
        rw [hnb] at hab
        have hgt_r : (0 : Int) < Int.ofNat (k + 1) * Int.ofNat a.den :=
          Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ k)) ha_pos
        have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := rfl
        rw [hns, Int.neg_mul] at hab
        have hneg_r : -(Int.ofNat (k + 1) * Int.ofNat a.den) < 0 := by
          have h := Int.add_lt_add_left hgt_r (-(Int.ofNat (k + 1) * Int.ofNat a.den))
          rw [Int.add_zero, Int.add_left_neg] at h
          exact h
        rw [← hab] at hneg_r
        exact False.elim (Int.lt_irrefl 0 (Int.lt_trans hgt_l hneg_r))
  | negSucc j =>
    rw [hna] at hab
    have hgt_l : (0 : Int) < Int.ofNat (j + 1) * Int.ofNat b.den :=
      Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ j)) hb_pos
    have hnsj : Int.negSucc j = -(Int.ofNat (j + 1)) := rfl
    rw [hnsj, Int.neg_mul] at hab
    cases hnb : b.num with
    | ofNat n =>
      cases n with
      | zero =>
        rw [hnb] at hab
        change -(Int.ofNat (j + 1) * Int.ofNat b.den) = 0 * Int.ofNat a.den at hab
        rw [Int.zero_mul] at hab
        have h0 : Int.ofNat (j + 1) * Int.ofNat b.den = 0 := by
          have hneg := congrArg Neg.neg hab
          rw [Int.neg_zero, Int.neg_neg] at hneg
          exact hneg
        rw [h0] at hgt_l
        exact False.elim (Int.lt_irrefl 0 hgt_l)
      | succ k =>
        rw [hnb] at hab
        have hgt_r : (0 : Int) < Int.ofNat (k + 1) * Int.ofNat a.den :=
          Int.mul_pos (Int.ofNat_lt.mpr (Nat.zero_lt_succ k)) ha_pos
        have hneg_l : -(Int.ofNat (j + 1) * Int.ofNat b.den) < 0 := by
          have h := Int.add_lt_add_left hgt_l (-(Int.ofNat (j + 1) * Int.ofNat b.den))
          rw [Int.add_zero, Int.add_left_neg] at h
          exact h
        rw [hab] at hneg_l
        exact False.elim (Int.lt_irrefl 0 (Int.lt_trans hgt_r hneg_l))
    | negSucc k =>
      rw [hnb] at hab
      unfold QFrac.eqv
      have hnsk : Int.negSucc k = -(Int.ofNat (k + 1)) := rfl
      rw [hnsk, Int.neg_mul] at hab
      have hpos_eq : Int.ofNat (j + 1) * Int.ofNat b.den = Int.ofNat (k + 1) * Int.ofNat a.den := by
        have hneg := congrArg Neg.neg hab
        rw [Int.neg_neg, Int.neg_neg] at hneg
        exact hneg
      rw [Int.neg_mul, Int.neg_mul, Int.mul_comm (Int.ofNat a.den) (Int.ofNat (k + 1)),
          Int.mul_comm (Int.ofNat b.den) (Int.ofNat (j + 1)), hpos_eq]

theorem QFrac.lt_resp_left (a a' b : QFrac) (ha : QFrac.eqv a a') (hlt : QFrac.lt a b) :
    QFrac.lt a' b := by
  unfold QFrac.eqv at ha
  unfold QFrac.lt at hlt ⊢
  have h1 : (a.num * Int.ofNat b.den) * Int.ofNat a'.den <
      (b.num * Int.ofNat a.den) * Int.ofNat a'.den :=
    Int.mul_lt_mul_of_pos_right hlt (QFrac.den_int_pos a')
  have hL : (a.num * Int.ofNat b.den) * Int.ofNat a'.den =
      (a'.num * Int.ofNat b.den) * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a'.den), ← Int.mul_assoc, ha]
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat b.den), ← Int.mul_assoc]
  have hR : (b.num * Int.ofNat a.den) * Int.ofNat a'.den =
      (b.num * Int.ofNat a'.den) * Int.ofNat a.den := by
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat a'.den), ← Int.mul_assoc]
  rw [hL, hR] at h1
  have hnn : (0 : Int) ≤ Int.ofNat a.den := by
    have := QFrac.den_int_pos a
    omega
  exact Int.lt_of_mul_lt_mul_right h1 hnn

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
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat b'.den), ← Int.mul_assoc, hb]
    rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
  rw [hL, hR] at h1
  have hnn : (0 : Int) ≤ Int.ofNat b.den := by
    have := QFrac.den_int_pos b
    omega
  exact Int.lt_of_mul_lt_mul_right h1 hnn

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
          have h1 : Int.ofNat (a.den * (b.den * c.den)) =
              Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den) := by
            rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq]
          have h2 : Int.ofNat (a.den * b.den) = Int.ofNat a.den * Int.ofNat b.den :=
            QFrac.ofNat_mul_eq a.den b.den
          have h3 : Int.ofNat (b.den * c.den) = Int.ofNat b.den * Int.ofNat c.den :=
            QFrac.ofNat_mul_eq b.den c.den
          have h4 : Int.ofNat (a.den * b.den * c.den) =
              (Int.ofNat a.den * Int.ofNat b.den) * Int.ofNat c.den := by
            rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq]
          rw [h1, h2, h3, h4]
          have hden_eq : Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den) =
              (Int.ofNat a.den * Int.ofNat b.den) * Int.ofNat c.den := (Int.mul_assoc _ _ _).symm
          rw [hden_eq]
          apply congrArg (fun t => t * ((Int.ofNat a.den * Int.ofNat b.den) * Int.ofNat c.den))
          rw [Int.add_mul, Int.add_mul, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc, Int.add_assoc]
          rw [Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den),
              Int.mul_assoc c.num (Int.ofNat b.den) (Int.ofNat a.den),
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
          change ((a.num * b.num) * c.num) * Int.ofNat (a.den * (b.den * c.den)) =
            (a.num * (b.num * c.num)) * Int.ofNat ((a.den * b.den) * c.den)
          rw [Int.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]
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
              Int.ofNat ((a.den * b.den) * (a.den * c.den)) =
            ((a.num * b.num) * Int.ofNat (a.den * c.den) +
              (a.num * c.num) * Int.ofNat (a.den * b.den)) *
              Int.ofNat (a.den * (b.den * c.den))
          rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq,
              QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq,
              Int.mul_add, Int.add_mul, Int.add_mul]
          have h1 : (a.num * (b.num * Int.ofNat c.den)) *
              ((Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den)) =
              ((a.num * b.num) * (Int.ofNat a.den * Int.ofNat c.den)) *
              (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
            rw [← Int.mul_assoc a.num b.num (Int.ofNat c.den),
                Int.mul_assoc (a.num * b.num) (Int.ofNat c.den) _,
                Int.mul_assoc (a.num * b.num) (Int.ofNat a.den * Int.ofNat c.den) _]
            apply congrArg (fun t => (a.num * b.num) * t)
            rw [Int.mul_comm (Int.ofNat c.den) _,
                Int.mul_assoc (Int.ofNat a.den * Int.ofNat b.den),
                Int.mul_comm (Int.ofNat a.den * Int.ofNat b.den) _,
                Int.mul_assoc (Int.ofNat a.den * Int.ofNat c.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat b.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den)]
          have h2 : (a.num * (c.num * Int.ofNat b.den)) *
              ((Int.ofNat a.den * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den)) =
              ((a.num * c.num) * (Int.ofNat a.den * Int.ofNat b.den)) *
              (Int.ofNat a.den * (Int.ofNat b.den * Int.ofNat c.den)) := by
            rw [← Int.mul_assoc a.num c.num (Int.ofNat b.den),
                Int.mul_assoc (a.num * c.num) (Int.ofNat b.den) _,
                Int.mul_assoc (a.num * c.num) (Int.ofNat a.den * Int.ofNat b.den) _]
            apply congrArg (fun t => (a.num * c.num) * t)
            rw [Int.mul_comm (Int.ofNat b.den) _,
                Int.mul_assoc (Int.ofNat a.den * Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat c.den) (Int.ofNat b.den)]
            apply congrArg (fun t => (Int.ofNat a.den * Int.ofNat b.den) * t)
            rw [Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat b.den)]
          rw [h1, h2]
  mul_inv_cancel := by
    intro x hx
    induction x using Quot.ind with
    | _ a =>
      have hne0 : a.num ≠ 0 := by
        intro hz
        apply hx
        apply Quot.sound
        change a.num * 1 = 0 * Int.ofNat a.den
        rw [hz, Int.zero_mul, Int.zero_mul]
      apply Quot.sound
      unfold QFrac.mul QFrac.inv QFrac.eqv QFrac.one
      cases hna : a.num with
      | ofNat m =>
        cases m with
        | zero => exact False.elim (hne0 hna)
        | succ k =>
          change (Int.ofNat (k + 1) * Int.ofNat a.den) * 1 = 1 * Int.ofNat (a.den * (k + 1))
          rw [Int.mul_one, Int.one_mul, QFrac.ofNat_mul_eq, Int.mul_comm]
      | negSucc k =>
        change (Int.negSucc k * -(Int.ofNat a.den)) * 1 = 1 * Int.ofNat (a.den * (k + 1))
        have hns : Int.negSucc k = -(Int.ofNat (k + 1)) := rfl
        rw [hns, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_one, Int.one_mul,
            QFrac.ofNat_mul_eq, Int.mul_comm]
  zero_lt_one := by
    change (0 : Int) * 1 < 1 * 1
    omega
  lt_irrefl := by
    intro x
    induction x using Quot.ind with
    | _ a => exact Int.lt_irrefl (a.num * Int.ofNat a.den)
  lt_trans := by
    intro x y z
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          intro hab hbc
          change a.num * Int.ofNat b.den < b.num * Int.ofNat a.den at hab
          change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hbc
          change a.num * Int.ofNat c.den < c.num * Int.ofNat a.den
          have h1 := Int.mul_lt_mul_of_pos_right hab (QFrac.den_int_pos c)
          have h2 := Int.mul_lt_mul_of_pos_right hbc (QFrac.den_int_pos a)
          have hm : (b.num * Int.ofNat a.den) * Int.ofNat c.den =
              (b.num * Int.ofNat c.den) * Int.ofNat a.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat a.den) (Int.ofNat c.den), ← Int.mul_assoc]
          rw [hm] at h1
          have htr := Int.lt_trans h1 h2
          have hL : (a.num * Int.ofNat b.den) * Int.ofNat c.den =
              (a.num * Int.ofNat c.den) * Int.ofNat b.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat c.den), ← Int.mul_assoc]
          have hR : (c.num * Int.ofNat b.den) * Int.ofNat a.den =
              (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
            rw [Int.mul_assoc, Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den), ← Int.mul_assoc]
          rw [hL, hR] at htr
          have hnn : (0 : Int) ≤ Int.ofNat b.den := by
            have := QFrac.den_int_pos b
            omega
          exact Int.lt_of_mul_lt_mul_right htr hnn
  lt_add_left := by
    intro x y z
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        induction z using Quot.ind with
        | _ c =>
          intro hbc
          change b.num * Int.ofNat c.den < c.num * Int.ofNat b.den at hbc
          change (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) * Int.ofNat (a.den * c.den) <
            (a.num * Int.ofNat c.den + c.num * Int.ofNat a.den) * Int.ofNat (a.den * b.den)
          rw [QFrac.ofNat_mul_eq, QFrac.ofNat_mul_eq, Int.add_mul, Int.add_mul]
          have ha_eq : (a.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat c.den) =
              (a.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat b.den) := by
            rw [Int.mul_assoc, Int.mul_assoc]
            apply congrArg (fun t => a.num * t)
            rw [Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat c.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat b.den),
                Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat b.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat b.den) (Int.ofNat c.den)]
          have hpos : (0 : Int) < Int.ofNat a.den * Int.ofNat a.den :=
            Int.mul_pos (QFrac.den_int_pos a) (QFrac.den_int_pos a)
          have hstep := Int.mul_lt_mul_of_pos_right hbc hpos
          have hL : (b.num * Int.ofNat c.den) * (Int.ofNat a.den * Int.ofNat a.den) =
              (b.num * Int.ofNat a.den) * (Int.ofNat a.den * Int.ofNat c.den) := by
            rw [Int.mul_assoc, Int.mul_assoc]
            apply congrArg (fun t => b.num * t)
            rw [Int.mul_comm (Int.ofNat c.den) (Int.ofNat a.den * Int.ofNat a.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat a.den) (Int.ofNat c.den)]
          have hR : (c.num * Int.ofNat b.den) * (Int.ofNat a.den * Int.ofNat a.den) =
              (c.num * Int.ofNat a.den) * (Int.ofNat a.den * Int.ofNat b.den) := by
            rw [Int.mul_assoc, Int.mul_assoc]
            apply congrArg (fun t => c.num * t)
            rw [Int.mul_comm (Int.ofNat b.den) (Int.ofNat a.den * Int.ofNat a.den),
                Int.mul_assoc (Int.ofNat a.den) (Int.ofNat a.den) (Int.ofNat b.den)]
          rw [hL, hR] at hstep
          rw [ha_eq]
          exact Int.add_lt_add_left hstep _
  lt_mul_pos := by
    intro x y
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        intro ha hb
        change 0 * Int.ofNat a.den < a.num * 1 at ha
        change 0 * Int.ofNat b.den < b.num * 1 at hb
        change 0 * Int.ofNat (a.den * b.den) < (a.num * b.num) * 1
        rw [Int.zero_mul, Int.mul_one] at ha hb ⊢
        exact Int.mul_pos ha hb
  lt_total := by
    intro x y
    induction x using Quot.ind with
    | _ a =>
      induction y using Quot.ind with
      | _ b =>
        have htri : a.num * Int.ofNat b.den < b.num * Int.ofNat a.den ∨
            a.num * Int.ofNat b.den = b.num * Int.ofNat a.den ∨
            b.num * Int.ofNat a.den < a.num * Int.ofNat b.den := by omega
        rcases htri with hlt | heq | hgt
        · exact Or.inl hlt
        · exact Or.inr (Or.inl (Quot.sound heq))
        · exact Or.inr (Or.inr hgt)

-- ==========================================================================
-- Part 2: Pure-Init Finite-Dimensional Sums and Inner Products (`Fin n`)
-- ==========================================================================

/-- Finite sum over `Fin n` defined by structural recursion on `n` (pure `Init`). -/
def finSum (F : OrderedCharZeroField) : (n : Nat) → (Fin n → F.R) → F.R
  | 0, _ => F.zero
  | k + 1, f =>
    F.add (f ⟨0, Nat.zero_lt_succ k⟩)
      (finSum F k (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))

theorem finSum_congr (F : OrderedCharZeroField) (n : Nat) (f g : Fin n → F.R)
    (h : ∀ i, f i = g i) : finSum F n f = finSum F n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold finSum
    rw [h ⟨0, Nat.zero_lt_succ k⟩]
    apply congrArg (fun t => F.add (g ⟨0, Nat.zero_lt_succ k⟩) t)
    exact ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
             (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
             (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

theorem finSum_zero (F : OrderedCharZeroField) (n : Nat) :
    finSum F n (fun _ => F.zero) = F.zero := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold finSum
    rw [ih, F.zero_add]

theorem finSum_add (F : OrderedCharZeroField) (n : Nat) (f g : Fin n → F.R) :
    finSum F n (fun i => F.add (f i) (g i)) = F.add (finSum F n f) (finSum F n g) := by
  induction n with
  | zero =>
    unfold finSum
    rw [F.zero_add]
  | succ k ih =>
    unfold finSum
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    let a := f ⟨0, Nat.zero_lt_succ k⟩
    let b := g ⟨0, Nat.zero_lt_succ k⟩
    let s1 := finSum F k (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    let s2 := finSum F k (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    change F.add (F.add a b) (F.add s1 s2) = F.add (F.add a s1) (F.add b s2)
    rw [F.add_assoc a b (F.add s1 s2), ← F.add_assoc b s1 s2,
        F.add_comm b s1, F.add_assoc s1 b s2, ← F.add_assoc a s1 (F.add b s2)]

theorem finSum_smul (F : OrderedCharZeroField) (n : Nat) (c : F.R) (f : Fin n → F.R) :
    finSum F n (fun i => F.mul c (f i)) = F.mul c (finSum F n f) := by
  induction n with
  | zero =>
    unfold finSum
    rw [F.mul_zero]
  | succ k ih =>
    unfold finSum
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), F.left_distrib]

theorem finSum_neg (F : OrderedCharZeroField) (n : Nat) (f : Fin n → F.R) :
    finSum F n (fun i => F.neg (f i)) = F.neg (finSum F n f) := by
  induction n with
  | zero =>
    unfold finSum
    rw [F.neg_zero]
  | succ k ih =>
    unfold finSum
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), F.neg_add_distrib]

theorem finSum_nonneg (F : OrderedCharZeroField) (n : Nat) (f : Fin n → F.R)
    (h : ∀ i, F.le F.zero (f i)) : F.le F.zero (finSum F n f) := by
  induction n with
  | zero => exact Or.inr rfl
  | succ k ih =>
    unfold finSum
    exact F.add_nonneg _ _ (h ⟨0, Nat.zero_lt_succ k⟩)
      (ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))

theorem finSum_pos_of_nonneg_exists (F : OrderedCharZeroField) (n : Nat) (f : Fin n → F.R)
    (hnn : ∀ i, F.le F.zero (f i)) (i0 : Fin n) (hpos : F.lt F.zero (f i0)) :
    F.lt F.zero (finSum F n f) := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i0.val i0.isLt)
  | succ k ih =>
    unfold finSum
    cases hv : i0.val with
    | zero =>
      have h0eq : i0 = ⟨0, Nat.zero_lt_succ k⟩ := Fin.eq_of_val_eq hv
      rw [h0eq] at hpos
      exact F.add_pos_of_pos_of_nonneg _ _ hpos
        (finSum_nonneg F k _ (fun i => hnn ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))
    | succ m =>
      have hm : m < k := by
        have hi := i0.isLt
        omega
      have hieq : i0 = ⟨m + 1, Nat.succ_lt_succ hm⟩ := Fin.eq_of_val_eq hv
      rw [hieq] at hpos
      exact F.add_pos_of_nonneg_of_pos _ _ (hnn ⟨0, Nat.zero_lt_succ k⟩)
        (ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (fun i => hnn ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            ⟨m, hm⟩ hpos)

/-- Inner product `u · v = sum_i u_i * v_i` in `F^n`. -/
def dotProd (F : OrderedCharZeroField) (n : Nat) (u v : Fin n → F.R) : F.R :=
  finSum F n (fun i => F.mul (u i) (v i))

/-- Squared Euclidean norm `‖x‖^2 = x · x` in `F^n`. -/
def sqNorm (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R) : F.R :=
  dotProd F n x x

theorem dotProd_comm (F : OrderedCharZeroField) (n : Nat) (u v : Fin n → F.R) :
    dotProd F n u v = dotProd F n v u := by
  unfold dotProd
  exact finSum_congr F n _ _ (fun i => F.mul_comm (u i) (v i))

theorem dotProd_smul_left (F : OrderedCharZeroField) (n : Nat) (c : F.R)
    (u v : Fin n → F.R) :
    dotProd F n (fun i => F.mul c (u i)) v = F.mul c (dotProd F n u v) := by
  unfold dotProd
  have h : finSum F n (fun i => F.mul (F.mul c (u i)) (v i)) =
      finSum F n (fun i => F.mul c (F.mul (u i) (v i))) :=
    finSum_congr F n _ _ (fun i => F.mul_assoc c (u i) (v i))
  rw [h, finSum_smul]

theorem dotProd_smul_right (F : OrderedCharZeroField) (n : Nat) (c : F.R)
    (u v : Fin n → F.R) :
    dotProd F n u (fun i => F.mul c (v i)) = F.mul c (dotProd F n u v) := by
  rw [dotProd_comm, dotProd_smul_left, dotProd_comm]

theorem dotProd_add_left (F : OrderedCharZeroField) (n : Nat)
    (u1 u2 v : Fin n → F.R) :
    dotProd F n (fun i => F.add (u1 i) (u2 i)) v =
      F.add (dotProd F n u1 v) (dotProd F n u2 v) := by
  unfold dotProd
  have h : finSum F n (fun i => F.mul (F.add (u1 i) (u2 i)) (v i)) =
      finSum F n (fun i => F.add (F.mul (u1 i) (v i)) (F.mul (u2 i) (v i))) :=
    finSum_congr F n _ _ (fun i => F.right_distrib (u1 i) (u2 i) (v i))
  rw [h, finSum_add]

theorem sqNorm_smul (F : OrderedCharZeroField) (n : Nat) (c : F.R) (x : Fin n → F.R) :
    sqNorm F n (fun i => F.mul c (x i)) = F.mul (F.mul c c) (sqNorm F n x) := by
  unfold sqNorm
  rw [dotProd_smul_left, dotProd_smul_right, ← F.mul_assoc]

theorem sqNorm_nonneg (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R) :
    F.le F.zero (sqNorm F n x) := by
  unfold sqNorm dotProd
  exact finSum_nonneg F n _ (fun i => F.sq_nonneg (x i))

theorem sqNorm_pos_of_ne_zero_coord (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R)
    (i0 : Fin n) (h : x i0 ≠ F.zero) : F.lt F.zero (sqNorm F n x) := by
  unfold sqNorm dotProd
  exact finSum_pos_of_nonneg_exists F n _ (fun i => F.sq_nonneg (x i)) i0
    (F.sq_pos_of_ne_zero (x i0) h)

end TransverseDAG
