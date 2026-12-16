-- SPDX-License-Identifier: MIT
-- Pure-Init Ordered Field Interface, Core Algebraic Lemmas, and Low-Dimensional
-- Vector/Matrix Primitives (0 Mathlib, 0 sorry, 0 Classical.choice, 0 omega).

namespace SleepAblations

/-- Minimal ordered field axioms satisfied by the rationals and reals. -/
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
def div (F : OrderedField) (a b : F.R) : F.R := F.mul a (F.inv b)
def sq (F : OrderedField) (a : F.R) : F.R := F.mul a a
def cube (F : OrderedField) (a : F.R) : F.R := F.mul (F.mul a a) a
def pow4 (F : OrderedField) (a : F.R) : F.R := F.mul (F.sq a) (F.sq a)
def pow5 (F : OrderedField) (a : F.R) : F.R := F.mul (F.pow4 a) a
def le (F : OrderedField) (a b : F.R) : Prop := F.lt a b ∨ a = b

def ofNat (F : OrderedField) : Nat → F.R
  | 0 => F.zero
  | n + 1 => F.add (F.ofNat n) F.one

theorem add_zero (F : OrderedField) (a : F.R) : F.add a F.zero = a := by
  rw [F.add_comm, F.zero_add]

theorem neg_add (F : OrderedField) (a : F.R) : F.add (F.neg a) a = F.zero := by
  rw [F.add_comm, F.add_neg]

theorem mul_one (F : OrderedField) (a : F.R) : F.mul a F.one = a := by
  rw [F.mul_comm, F.one_mul]

theorem right_distrib (F : OrderedField) (a b c : F.R) :
    F.mul (F.add a b) c = F.add (F.mul a c) (F.mul b c) := by
  rw [F.mul_comm, F.left_distrib, F.mul_comm c a, F.mul_comm c b]

theorem add_left_cancel (F : OrderedField) {a b c : F.R} (h : F.add a b = F.add a c) : b = c := by
  have h1 : F.add (F.neg a) (F.add a b) = F.add (F.neg a) (F.add a c) := congrArg (F.add (F.neg a)) h
  rw [← F.add_assoc, ← F.add_assoc, F.neg_add, F.zero_add, F.zero_add] at h1
  exact h1

theorem add_right_cancel (F : OrderedField) {a b c : F.R} (h : F.add a c = F.add b c) : a = b := by
  rw [F.add_comm a c, F.add_comm b c] at h
  exact F.add_left_cancel h

theorem mul_zero (F : OrderedField) (a : F.R) : F.mul a F.zero = F.zero := by
  have h : F.add (F.mul a F.zero) (F.mul a F.zero) = F.add (F.mul a F.zero) F.zero := by
    rw [← F.left_distrib, F.zero_add, F.add_zero]
  exact F.add_left_cancel h

theorem zero_mul (F : OrderedField) (a : F.R) : F.mul F.zero a = F.zero := by
  rw [F.mul_comm, F.mul_zero]

theorem neg_unique (F : OrderedField) {a b : F.R} (h : F.add a b = F.zero) : b = F.neg a := by
  apply F.add_left_cancel (a := a)
  rw [h, F.add_neg]

theorem neg_zero (F : OrderedField) : F.neg F.zero = F.zero :=
  (F.neg_unique (F.zero_add F.zero)).symm

theorem neg_neg (F : OrderedField) (a : F.R) : F.neg (F.neg a) = a :=
  (F.neg_unique (F.neg_add a)).symm

theorem neg_add_distrib (F : OrderedField) (a b : F.R) :
    F.neg (F.add a b) = F.add (F.neg a) (F.neg b) := by
  symm
  apply F.neg_unique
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
  rw [F.zero_add]

theorem add_sub_cancel (F : OrderedField) (a b : F.R) : F.sub (F.add a b) b = a := by
  unfold sub
  rw [F.add_assoc, F.add_neg, F.add_zero]

theorem sub_add_cancel (F : OrderedField) (a b : F.R) : F.add (F.sub a b) b = a := by
  unfold sub
  rw [F.add_assoc, F.neg_add, F.add_zero]

theorem mul_sub_left (F : OrderedField) (a b c : F.R) :
    F.mul a (F.sub b c) = F.sub (F.mul a b) (F.mul a c) := by
  unfold sub
  rw [F.left_distrib, F.mul_neg]

theorem mul_sub_right (F : OrderedField) (a b c : F.R) :
    F.mul (F.sub a b) c = F.sub (F.mul a c) (F.mul b c) := by
  unfold sub
  rw [F.right_distrib, F.neg_mul]

theorem inv_mul_cancel (F : OrderedField) {a : F.R} (ha : a ≠ F.zero) :
    F.mul (F.inv a) a = F.one := by
  rw [F.mul_comm, F.mul_inv_cancel a ha]

theorem inv_one (F : OrderedField) : F.inv F.one = F.one := by
  have hne : F.one ≠ F.zero := fun h => F.lt_irrefl F.zero (h ▸ F.zero_lt_one)
  have h1 := F.mul_inv_cancel F.one hne
  rw [F.one_mul] at h1
  exact h1

theorem add_pos (F : OrderedField) {a b : F.R} (ha : F.lt F.zero a) (hb : F.lt F.zero b) :
    F.lt F.zero (F.add a b) := by
  have h1 : F.lt (F.add a F.zero) (F.add a b) := F.lt_add_left a F.zero b hb
  rw [F.add_zero] at h1
  exact F.lt_trans F.zero a (F.add a b) ha h1

theorem lt_add_right (F : OrderedField) {a b : F.R} (c : F.R) (h : F.lt a b) :
    F.lt (F.add a c) (F.add b c) := by
  rw [F.add_comm a c, F.add_comm b c]
  exact F.lt_add_left c a b h

theorem lt_of_sub_pos (F : OrderedField) {a b : F.R} (h : F.lt F.zero (F.sub b a)) : F.lt a b := by
  have h1 := F.lt_add_right a h
  rw [F.zero_add, F.sub_add_cancel] at h1
  exact h1

theorem sub_pos_of_lt (F : OrderedField) {a b : F.R} (h : F.lt a b) : F.lt F.zero (F.sub b a) := by
  have h1 := F.lt_add_right (F.neg a) h
  rw [F.add_neg] at h1
  exact h1

theorem neg_pos_of_neg (F : OrderedField) {a : F.R} (h : F.lt a F.zero) : F.lt F.zero (F.neg a) := by
  have h1 := F.sub_pos_of_lt h
  rw [F.zero_sub] at h1
  exact h1

theorem lt_neg_of_pos (F : OrderedField) {a : F.R} (h : F.lt F.zero a) : F.lt (F.neg a) F.zero := by
  have h1 := F.lt_add_right (F.neg a) h
  rw [F.zero_add, F.add_neg] at h1
  exact h1

theorem ne_zero_of_pos (F : OrderedField) {a : F.R} (ha : F.lt F.zero a) : a ≠ F.zero :=
  fun h => F.lt_irrefl F.zero (h ▸ ha)

theorem inv_pos (F : OrderedField) {a : F.R} (ha : F.lt F.zero a) : F.lt F.zero (F.inv a) := by
  cases F.lt_total F.zero (F.inv a) with
  | inl hpos => exact hpos
  | inr hrest =>
    cases hrest with
    | inl heq =>
      exfalso
      have hmul := F.mul_inv_cancel a (F.ne_zero_of_pos ha)
      rw [← heq, F.mul_zero] at hmul
      exact F.lt_irrefl F.zero (hmul ▸ F.zero_lt_one)
    | inr hneg =>
      exfalso
      have hpos_neg : F.lt F.zero (F.neg (F.inv a)) := F.neg_pos_of_neg hneg
      have hprod : F.lt F.zero (F.mul a (F.neg (F.inv a))) := F.lt_mul_pos a _ ha hpos_neg
      rw [F.mul_neg, F.mul_inv_cancel a (F.ne_zero_of_pos ha)] at hprod
      have hneg1 : F.lt (F.neg F.one) F.zero := F.lt_neg_of_pos F.zero_lt_one
      exact F.lt_irrefl F.zero (F.lt_trans F.zero (F.neg F.one) F.zero hprod hneg1)

theorem le_refl (F : OrderedField) (a : F.R) : F.le a a := Or.inr rfl

theorem le_trans (F : OrderedField) {a b c : F.R} (hab : F.le a b) (hbc : F.le b c) : F.le a c := by
  cases hab with
  | inl hlt =>
    cases hbc with
    | inl hlt2 => exact Or.inl (F.lt_trans a b c hlt hlt2)
    | inr heq => exact Or.inl (heq ▸ hlt)
  | inr heq => exact heq ▸ hbc

theorem add_nonneg (F : OrderedField) {a b : F.R} (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.add a b) := by
  cases ha with
  | inl hap =>
    cases hb with
    | inl hbp => exact Or.inl (F.add_pos hap hbp)
    | inr hbe => rw [← hbe, F.add_zero]; exact Or.inl hap
  | inr hae =>
    rw [← hae, F.zero_add]
    exact hb

theorem add_pos_of_pos_of_nonneg (F : OrderedField) {a b : F.R}
    (ha : F.lt F.zero a) (hb : F.le F.zero b) : F.lt F.zero (F.add a b) := by
  cases hb with
  | inl hbp => exact F.add_pos ha hbp
  | inr hbe => rw [← hbe, F.add_zero]; exact ha

theorem mul_nonneg (F : OrderedField) {a b : F.R} (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.mul a b) := by
  cases ha with
  | inl hap =>
    cases hb with
    | inl hbp => exact Or.inl (F.lt_mul_pos a b hap hbp)
    | inr hbe => rw [← hbe, F.mul_zero]; exact Or.inr rfl
  | inr hae =>
    rw [← hae, F.zero_mul]; exact Or.inr rfl

theorem le_of_sub_nonneg (F : OrderedField) {a b : F.R} (h : F.le F.zero (F.sub b a)) : F.le a b := by
  cases h with
  | inl hpos => exact Or.inl (F.lt_of_sub_pos hpos)
  | inr heq =>
    have h1 : F.add F.zero a = F.add (F.sub b a) a := congrArg (fun x => F.add x a) heq
    rw [F.zero_add, F.sub_add_cancel] at h1
    exact Or.inr h1

theorem sub_nonneg_of_le (F : OrderedField) {a b : F.R} (h : F.le a b) : F.le F.zero (F.sub b a) := by
  cases h with
  | inl hlt => exact Or.inl (F.sub_pos_of_lt hlt)
  | inr heq => rw [heq, F.sub_self]; exact Or.inr rfl

theorem ofNat_succ (F : OrderedField) (n : Nat) : F.ofNat (n + 1) = F.add (F.ofNat n) F.one := rfl

theorem ofNat_one (F : OrderedField) : F.ofNat 1 = F.one := F.zero_add F.one

theorem ofNat_pos (F : OrderedField) : ∀ n : Nat, F.lt F.zero (F.ofNat (n + 1))
  | 0 => by rw [F.ofNat_one]; exact F.zero_lt_one
  | n + 1 => F.add_pos (F.ofNat_pos n) F.zero_lt_one

theorem two_pos (F : OrderedField) : F.lt F.zero (F.ofNat 2) := F.ofNat_pos 1
theorem two_ne_zero (F : OrderedField) : F.ofNat 2 ≠ F.zero := F.ne_zero_of_pos F.two_pos
theorem four_pos (F : OrderedField) : F.lt F.zero (F.ofNat 4) := F.ofNat_pos 3
theorem eight_pos (F : OrderedField) : F.lt F.zero (F.ofNat 8) := F.ofNat_pos 7
theorem eight_ne_zero (F : OrderedField) : F.ofNat 8 ≠ F.zero := F.ne_zero_of_pos F.eight_pos

/-- Theorem 1: Every square in an ordered field is non-negative. -/
theorem sq_nonneg (F : OrderedField) (a : F.R) : F.le F.zero (F.sq a) := by
  unfold sq
  cases F.lt_total F.zero a with
  | inl hpos => exact Or.inl (F.lt_mul_pos a a hpos hpos)
  | inr hrest =>
    cases hrest with
    | inl heq => rw [← heq, F.mul_zero]; exact Or.inr rfl
    | inr hneg =>
      have hpos : F.lt F.zero (F.neg a) := F.neg_pos_of_neg hneg
      have hmul : F.lt F.zero (F.mul (F.neg a) (F.neg a)) := F.lt_mul_pos _ _ hpos hpos
      rw [F.neg_mul_neg] at hmul
      exact Or.inl hmul

/-- Exact algebraic helper for reordering four summands: (a+b)+(c+d) = (a+c)+(b+d). -/
theorem add_add_add_comm (F : OrderedField) (a b c d : F.R) :
    F.add (F.add a b) (F.add c d) = F.add (F.add a c) (F.add b d) := by
  rw [F.add_assoc, ← F.add_assoc b c d, F.add_comm b c, F.add_assoc c b d, ← F.add_assoc]

/-- Exact algebraic helper for reordering four factors: (a*b)*(c*d) = (a*c)*(b*d). -/
theorem mul_mul_mul_comm (F : OrderedField) (a b c d : F.R) :
    F.mul (F.mul a b) (F.mul c d) = F.mul (F.mul a c) (F.mul b d) := by
  rw [F.mul_assoc, ← F.mul_assoc b c d, F.mul_comm b c, F.mul_assoc c b d, ← F.mul_assoc]

/-- Exact 3-term zip-addition: ((a1+a2)+a3) + ((b1+b2)+b3) = ((a1+b1)+(a2+b2)) + (a3+b3). -/
theorem add3_add3 (F : OrderedField) (a1 a2 a3 b1 b2 b3 : F.R) :
    F.add (F.add (F.add a1 a2) a3) (F.add (F.add b1 b2) b3) =
    F.add (F.add (F.add a1 b1) (F.add a2 b2)) (F.add a3 b3) := by
  rw [F.add_add_add_comm (F.add a1 a2) a3 (F.add b1 b2) b3, F.add_add_add_comm a1 a2 b1 b2]

/-- Exact 3x3 double-sum transposition identity. -/
theorem sum3x3_transpose (F : OrderedField)
    (x11 x12 x13 x21 x22 x23 x31 x32 x33 : F.R) :
    F.add (F.add (F.add (F.add x11 x21) x31) (F.add (F.add x12 x22) x32))
          (F.add (F.add x13 x23) x33) =
    F.add (F.add (F.add (F.add x11 x12) x13) (F.add (F.add x21 x22) x23))
          (F.add (F.add x31 x32) x33) := by
  rw [F.add3_add3 x11 x21 x31 x12 x22 x32, F.add3_add3 (F.add x11 x12) (F.add x21 x22) (F.add x31 x32) x13 x23 x33]

/-- Exact 2x2 double-sum transposition identity. -/
theorem sum2x2_transpose (F : OrderedField) (x11 x12 x21 x22 : F.R) :
    F.add (F.add x11 x21) (F.add x12 x22) = F.add (F.add x11 x12) (F.add x21 x22) :=
  F.add_add_add_comm x11 x21 x12 x22

/-- Exact 2D Lagrange identity: (a^2 + b^2)(c^2 + d^2) - (ac + bd)^2 = (ad - bc)^2. -/
theorem lagrange_identity_2d (F : OrderedField) (a b c d : F.R) :
    F.sub (F.mul (F.add (F.sq a) (F.sq b)) (F.add (F.sq c) (F.sq d)))
          (F.sq (F.add (F.mul a c) (F.mul b d)))
    = F.sq (F.sub (F.mul a d) (F.mul b c)) := by
  unfold sq sub
  simp only [F.left_distrib, F.right_distrib, F.mul_neg, F.neg_mul, F.neg_neg, F.neg_add_distrib]
  rw [F.mul_mul_mul_comm a a c c, F.mul_mul_mul_comm b b d d,
      F.mul_mul_mul_comm a a d d, F.mul_mul_mul_comm b b c c]
  have h5 : F.mul (F.mul a c) (F.mul b d) = F.mul (F.mul a d) (F.mul b c) := by
    rw [F.mul_mul_mul_comm a c b d, F.mul_comm c d, ← F.mul_mul_mul_comm a b d c]
  have h6 : F.mul (F.mul b d) (F.mul a c) = F.mul (F.mul b c) (F.mul a d) := by
    rw [F.mul_comm (F.mul b d) (F.mul a c), h5, F.mul_comm]
  rw [h5, h6]
  have htop : ∀ p1 p2 q1 q2 r1 r2 : F.R,
      F.add (F.add (F.add p1 q2) (F.add q1 p2))
            (F.add (F.add (F.neg p1) (F.neg r2)) (F.add (F.neg r1) (F.neg p2))) =
      F.add (F.add q1 (F.neg r2)) (F.add (F.neg r1) q2) := by
    intro p1 p2 q1 q2 r1 r2
    have hl : F.add (F.add p1 q2) (F.add q1 p2) = F.add (F.add p1 p2) (F.add q1 q2) := by
      rw [F.add_comm q1 p2, F.add_add_add_comm, F.add_comm q2 q1]
    have hr : F.add (F.add (F.neg p1) (F.neg r2)) (F.add (F.neg r1) (F.neg p2)) =
              F.add (F.add (F.neg p1) (F.neg p2)) (F.add (F.neg r2) (F.neg r1)) := by
      rw [F.add_comm (F.neg r1) (F.neg p2), F.add_add_add_comm]
    have hc : F.add (F.add p1 p2) (F.add (F.neg p1) (F.neg p2)) = F.zero := by
      rw [F.add_add_add_comm, F.add_neg, F.add_neg, F.zero_add]
    rw [hl, hr, F.add_add_add_comm, hc, F.zero_add, F.add_add_add_comm, F.add_comm q2 (F.neg r1)]
  exact htop _ _ _ _ _ _

/-- Theorem 2: Exact 2D Cauchy-Schwarz inequality over any ordered field. -/
theorem cauchy_schwarz_2d (F : OrderedField) (a b c d : F.R) :
    F.le (F.sq (F.add (F.mul a c) (F.mul b d)))
         (F.mul (F.add (F.sq a) (F.sq b)) (F.add (F.sq c) (F.sq d))) := by
  apply F.le_of_sub_nonneg
  rw [F.lagrange_identity_2d]
  exact F.sq_nonneg _

/-- Exact 2D AM-GM square difference: (a + b)^2 - 4ab = (a - b)^2. -/
theorem am_gm_identity_2 (F : OrderedField) (a b : F.R) :
    F.sub (F.sq (F.add a b)) (F.mul (F.ofNat 4) (F.mul a b)) = F.sq (F.sub a b) := by
  unfold sq sub
  have h4 : F.ofNat 4 = F.add (F.add F.one F.one) (F.add F.one F.one) := by
    change F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one = _
    rw [F.zero_add, F.add_assoc]
  rw [h4]
  simp only [F.left_distrib, F.right_distrib, F.one_mul, F.mul_neg, F.neg_mul, F.neg_neg, F.neg_add_distrib]
  rw [F.mul_comm b a]
  have htop : ∀ x y z : F.R,
      F.add (F.add (F.add x y) (F.add y z))
            (F.add (F.add (F.neg y) (F.neg y)) (F.add (F.neg y) (F.neg y))) =
      F.add (F.add x (F.neg y)) (F.add (F.neg y) z) := by
    intro x y z
    have h1 : F.add (F.add x y) (F.add y z) = F.add (F.add x z) (F.add y y) := by
      rw [F.add_comm y z, F.add_add_add_comm]
    have hc : F.add (F.add y y) (F.add (F.neg y) (F.neg y)) = F.zero := by
      rw [F.add_add_add_comm, F.add_neg, F.zero_add]
    rw [h1, F.add_assoc (F.add x z), ← F.add_assoc (F.add y y), hc, F.zero_add,
        F.add_add_add_comm, F.add_comm z (F.neg y)]
  exact htop _ _ _

/-- Theorem 3: Exact two-term AM-GM inequality 4ab <= (a + b)^2 over any ordered field. -/
theorem am_gm_2 (F : OrderedField) (a b : F.R) :
    F.le (F.mul (F.ofNat 4) (F.mul a b)) (F.sq (F.add a b)) := by
  apply F.le_of_sub_nonneg
  rw [F.am_gm_identity_2]
  exact F.sq_nonneg _

end OrderedField

-- ==========================================================================
-- Low-Dimensional Vector & Matrix Primitives (2D, 3D, 4D)
-- ==========================================================================

structure Vec2 (F : OrderedField) where
  x1 : F.R
  x2 : F.R

structure Mat2 (F : OrderedField) where
  a11 : F.R
  a12 : F.R
  a21 : F.R
  a22 : F.R

def dot2 {F : OrderedField} (u v : Vec2 F) : F.R :=
  F.add (F.mul u.x1 v.x1) (F.mul u.x2 v.x2)

def normSq2 {F : OrderedField} (u : Vec2 F) : F.R :=
  dot2 u u

def matVec2 {F : OrderedField} (M : Mat2 F) (v : Vec2 F) : Vec2 F :=
  ⟨F.add (F.mul M.a11 v.x1) (F.mul M.a12 v.x2),
   F.add (F.mul M.a21 v.x1) (F.mul M.a22 v.x2)⟩

def matMul2 {F : OrderedField} (A B : Mat2 F) : Mat2 F :=
  ⟨F.add (F.mul A.a11 B.a11) (F.mul A.a12 B.a21),
   F.add (F.mul A.a11 B.a12) (F.mul A.a12 B.a22),
   F.add (F.mul A.a21 B.a11) (F.mul A.a22 B.a21),
   F.add (F.mul A.a21 B.a12) (F.mul A.a22 B.a22)⟩

def matAdd2 {F : OrderedField} (A B : Mat2 F) : Mat2 F :=
  ⟨F.add A.a11 B.a11, F.add A.a12 B.a12, F.add A.a21 B.a21, F.add A.a22 B.a22⟩

def matT2 {F : OrderedField} (A : Mat2 F) : Mat2 F :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def matI2 (F : OrderedField) : Mat2 F :=
  ⟨F.one, F.zero, F.zero, F.one⟩

def frobSq2 {F : OrderedField} (A : Mat2 F) : F.R :=
  F.add (F.add (F.sq A.a11) (F.sq A.a12)) (F.add (F.sq A.a21) (F.sq A.a22))

structure Vec3 (F : OrderedField) where
  x1 : F.R
  x2 : F.R
  x3 : F.R

structure Mat3 (F : OrderedField) where
  a11 : F.R
  a12 : F.R
  a13 : F.R
  a21 : F.R
  a22 : F.R
  a23 : F.R
  a31 : F.R
  a32 : F.R
  a33 : F.R

def dot3 {F : OrderedField} (u v : Vec3 F) : F.R :=
  F.add (F.add (F.mul u.x1 v.x1) (F.mul u.x2 v.x2)) (F.mul u.x3 v.x3)

def normSq3 {F : OrderedField} (u : Vec3 F) : F.R :=
  dot3 u u

def matVec3 {F : OrderedField} (M : Mat3 F) (v : Vec3 F) : Vec3 F :=
  ⟨F.add (F.add (F.mul M.a11 v.x1) (F.mul M.a12 v.x2)) (F.mul M.a13 v.x3),
   F.add (F.add (F.mul M.a21 v.x1) (F.mul M.a22 v.x2)) (F.mul M.a23 v.x3),
   F.add (F.add (F.mul M.a31 v.x1) (F.mul M.a32 v.x2)) (F.mul M.a33 v.x3)⟩

def matMul3 {F : OrderedField} (A B : Mat3 F) : Mat3 F :=
  ⟨F.add (F.add (F.mul A.a11 B.a11) (F.mul A.a12 B.a21)) (F.mul A.a13 B.a31),
   F.add (F.add (F.mul A.a11 B.a12) (F.mul A.a12 B.a22)) (F.mul A.a13 B.a32),
   F.add (F.add (F.mul A.a11 B.a13) (F.mul A.a12 B.a23)) (F.mul A.a13 B.a33),
   F.add (F.add (F.mul A.a21 B.a11) (F.mul A.a22 B.a21)) (F.mul A.a23 B.a31),
   F.add (F.add (F.mul A.a21 B.a12) (F.mul A.a22 B.a22)) (F.mul A.a23 B.a32),
   F.add (F.add (F.mul A.a21 B.a13) (F.mul A.a22 B.a23)) (F.mul A.a23 B.a33),
   F.add (F.add (F.mul A.a31 B.a11) (F.mul A.a32 B.a21)) (F.mul A.a33 B.a31),
   F.add (F.add (F.mul A.a31 B.a12) (F.mul A.a32 B.a22)) (F.mul A.a33 B.a32),
   F.add (F.add (F.mul A.a31 B.a13) (F.mul A.a32 B.a23)) (F.mul A.a33 B.a33)⟩

def matT3 {F : OrderedField} (A : Mat3 F) : Mat3 F :=
  ⟨A.a11, A.a21, A.a31, A.a12, A.a22, A.a32, A.a13, A.a23, A.a33⟩

def matI3 (F : OrderedField) : Mat3 F :=
  ⟨F.one, F.zero, F.zero, F.zero, F.one, F.zero, F.zero, F.zero, F.one⟩

/-- Theorem 4: Associativity of 3x3 matrix-vector action: (A * B) v = A (B v). -/
theorem matMul3_vec {F : OrderedField} (A B : Mat3 F) (v : Vec3 F) :
    matVec3 (matMul3 A B) v = matVec3 A (matVec3 B v) := by
  unfold matVec3 matMul3
  have row_eq : ∀ a1 a2 a3 : F.R,
      F.add (F.add (F.mul (F.add (F.add (F.mul a1 B.a11) (F.mul a2 B.a21)) (F.mul a3 B.a31)) v.x1)
                   (F.mul (F.add (F.add (F.mul a1 B.a12) (F.mul a2 B.a22)) (F.mul a3 B.a32)) v.x2))
            (F.mul (F.add (F.add (F.mul a1 B.a13) (F.mul a2 B.a23)) (F.mul a3 B.a33)) v.x3)
      =
      F.add (F.add (F.mul a1 (F.add (F.add (F.mul B.a11 v.x1) (F.mul B.a12 v.x2)) (F.mul B.a13 v.x3)))
                   (F.mul a2 (F.add (F.add (F.mul B.a21 v.x1) (F.mul B.a22 v.x2)) (F.mul B.a23 v.x3))))
            (F.mul a3 (F.add (F.add (F.mul B.a31 v.x1) (F.mul B.a32 v.x2)) (F.mul B.a33 v.x3))) := by
    intro a1 a2 a3
    simp only [F.right_distrib, F.left_distrib, F.mul_assoc]
    exact F.sum3x3_transpose _ _ _ _ _ _ _ _ _
  have h1 := row_eq A.a11 A.a12 A.a13
  have h2 := row_eq A.a21 A.a22 A.a23
  have h3 := row_eq A.a31 A.a32 A.a33
  rw [h1, h2, h3]

/-- Theorem 5: Associativity of 3x3 matrix multiplication: (A * B) * C = A * (B * C). -/
theorem matMul3_assoc {F : OrderedField} (A B C : Mat3 F) :
    matMul3 (matMul3 A B) C = matMul3 A (matMul3 B C) := by
  unfold matMul3
  have entry_eq : ∀ a1 a2 a3 c1 c2 c3 : F.R,
      F.add (F.add (F.mul (F.add (F.add (F.mul a1 B.a11) (F.mul a2 B.a21)) (F.mul a3 B.a31)) c1)
                   (F.mul (F.add (F.add (F.mul a1 B.a12) (F.mul a2 B.a22)) (F.mul a3 B.a32)) c2))
            (F.mul (F.add (F.add (F.mul a1 B.a13) (F.mul a2 B.a23)) (F.mul a3 B.a33)) c3)
      =
      F.add (F.add (F.mul a1 (F.add (F.add (F.mul B.a11 c1) (F.mul B.a12 c2)) (F.mul B.a13 c3)))
                   (F.mul a2 (F.add (F.add (F.mul B.a21 c1) (F.mul B.a22 c2)) (F.mul B.a23 c3))))
            (F.mul a3 (F.add (F.add (F.mul B.a31 c1) (F.mul B.a32 c2)) (F.mul B.a33 c3))) := by
    intro a1 a2 a3 c1 c2 c3
    simp only [F.right_distrib, F.left_distrib, F.mul_assoc]
    exact F.sum3x3_transpose _ _ _ _ _ _ _ _ _
  rw [entry_eq A.a11 A.a12 A.a13 C.a11 C.a21 C.a31,
      entry_eq A.a11 A.a12 A.a13 C.a12 C.a22 C.a32,
      entry_eq A.a11 A.a12 A.a13 C.a13 C.a23 C.a33,
      entry_eq A.a21 A.a22 A.a23 C.a11 C.a21 C.a31,
      entry_eq A.a21 A.a22 A.a23 C.a12 C.a22 C.a32,
      entry_eq A.a21 A.a22 A.a23 C.a13 C.a23 C.a33,
      entry_eq A.a31 A.a32 A.a33 C.a11 C.a21 C.a31,
      entry_eq A.a31 A.a32 A.a33 C.a12 C.a22 C.a32,
      entry_eq A.a31 A.a32 A.a33 C.a13 C.a23 C.a33]

/-- Theorem 6: Transpose reversal for 3x3 matrix products: (A * B)^T = B^T * A^T. -/
theorem matT3_mul {F : OrderedField} (A B : Mat3 F) :
    matT3 (matMul3 A B) = matMul3 (matT3 B) (matT3 A) := by
  unfold matT3 matMul3
  dsimp only
  have he : ∀ a1 a2 a3 b1 b2 b3 : F.R,
      F.add (F.add (F.mul a1 b1) (F.mul a2 b2)) (F.mul a3 b3) =
      F.add (F.add (F.mul b1 a1) (F.mul b2 a2)) (F.mul b3 a3) := by
    intro a1 a2 a3 b1 b2 b3
    rw [F.mul_comm a1 b1, F.mul_comm a2 b2, F.mul_comm a3 b3]
  rw [he A.a11 A.a12 A.a13 B.a11 B.a21 B.a31,
      he A.a21 A.a22 A.a23 B.a11 B.a21 B.a31,
      he A.a31 A.a32 A.a33 B.a11 B.a21 B.a31,
      he A.a11 A.a12 A.a13 B.a12 B.a22 B.a32,
      he A.a21 A.a22 A.a23 B.a12 B.a22 B.a32,
      he A.a31 A.a32 A.a33 B.a12 B.a22 B.a32,
      he A.a11 A.a12 A.a13 B.a13 B.a23 B.a33,
      he A.a21 A.a22 A.a23 B.a13 B.a23 B.a33,
      he A.a31 A.a32 A.a33 B.a13 B.a23 B.a33]

/-- Theorem 7: Right identity for 3x3 matrix multiplication: A * I3 = A. -/
theorem matMul3_one_right {F : OrderedField} (A : Mat3 F) :
    matMul3 A (matI3 F) = A := by
  cases A
  unfold matMul3 matI3
  have h1 : ∀ a b c : F.R, F.add (F.add (F.mul a F.one) (F.mul b F.zero)) (F.mul c F.zero) = a := by
    intro a b c; rw [F.mul_one, F.mul_zero, F.mul_zero, F.add_zero, F.add_zero]
  have h2 : ∀ a b c : F.R, F.add (F.add (F.mul a F.zero) (F.mul b F.one)) (F.mul c F.zero) = b := by
    intro a b c; rw [F.mul_zero, F.mul_one, F.mul_zero, F.zero_add, F.add_zero]
  have h3 : ∀ a b c : F.R, F.add (F.add (F.mul a F.zero) (F.mul b F.zero)) (F.mul c F.one) = c := by
    intro a b c; rw [F.mul_zero, F.mul_zero, F.mul_one, F.zero_add, F.zero_add]
  rw [h1, h2, h3, h1, h2, h3, h1, h2, h3]

/-- Associativity of 2x2 matrix multiplication: (A * B) * C = A * (B * C). -/
theorem matMul2_assoc {F : OrderedField} (A B C : Mat2 F) :
    matMul2 (matMul2 A B) C = matMul2 A (matMul2 B C) := by
  unfold matMul2
  have entry_eq : ∀ a1 a2 c1 c2 : F.R,
      F.add (F.mul (F.add (F.mul a1 B.a11) (F.mul a2 B.a21)) c1)
            (F.mul (F.add (F.mul a1 B.a12) (F.mul a2 B.a22)) c2)
      =
      F.add (F.mul a1 (F.add (F.mul B.a11 c1) (F.mul B.a12 c2)))
            (F.mul a2 (F.add (F.mul B.a21 c1) (F.mul B.a22 c2))) := by
    intro a1 a2 c1 c2
    simp only [F.right_distrib, F.left_distrib, F.mul_assoc]
    exact F.sum2x2_transpose _ _ _ _
  rw [entry_eq A.a11 A.a12 C.a11 C.a21,
      entry_eq A.a11 A.a12 C.a12 C.a22,
      entry_eq A.a21 A.a22 C.a11 C.a21,
      entry_eq A.a21 A.a22 C.a12 C.a22]

theorem matT2_mul {F : OrderedField} (A B : Mat2 F) :
    matT2 (matMul2 A B) = matMul2 (matT2 B) (matT2 A) := by
  unfold matT2 matMul2
  dsimp only
  have he : ∀ a1 a2 b1 b2 : F.R,
      F.add (F.mul a1 b1) (F.mul a2 b2) = F.add (F.mul b1 a1) (F.mul b2 a2) := by
    intro a1 a2 b1 b2
    rw [F.mul_comm a1 b1, F.mul_comm a2 b2]
  rw [he A.a11 A.a12 B.a11 B.a21,
      he A.a21 A.a22 B.a11 B.a21,
      he A.a11 A.a12 B.a12 B.a22,
      he A.a21 A.a22 B.a12 B.a22]

theorem matMul2_one_right {F : OrderedField} (A : Mat2 F) :
    matMul2 A (matI2 F) = A := by
  cases A
  unfold matMul2 matI2
  have h1 : ∀ a b : F.R, F.add (F.mul a F.one) (F.mul b F.zero) = a := by
    intro a b; rw [F.mul_one, F.mul_zero, F.add_zero]
  have h2 : ∀ a b : F.R, F.add (F.mul a F.zero) (F.mul b F.one) = b := by
    intro a b; rw [F.mul_zero, F.mul_one, F.zero_add]
  rw [h1, h2, h1, h2]

structure Vec4 (F : OrderedField) where
  x1 : F.R
  x2 : F.R
  x3 : F.R
  x4 : F.R

def normSq4 {F : OrderedField} (u : Vec4 F) : F.R :=
  F.add (F.add (F.sq u.x1) (F.sq u.x2)) (F.add (F.sq u.x3) (F.sq u.x4))

end SleepAblations
