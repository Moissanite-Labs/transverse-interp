-- SPDX-License-Identifier: Apache-2.0
-- Exact Boolean-Hypercube Walsh-Hadamard Character Basis, Kronecker-Product
-- Fourier x Walsh Orthogonality & Parseval Identity over Exact Rationals/Integers,
-- and Combined Seasonal x Binary-Attribute PMI Spectral Diagonalization
-- (Karkada et al., arXiv:2602.15029v3, Theorem 5).
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import GLGaugeTheory.FieldQ

namespace GLGaugeTheory

-- ==========================================================================
-- Part 1: Boolean Hypercube `{false, true}^d` & Walsh-Hadamard Characters
-- ==========================================================================

/-- `d`-dimensional Boolean hypercube vertex `Fin d → Bool`. -/
abbrev Cube (d : Nat) : Type := Fin d → Bool

/-- Prepend a leading bit `b` onto a `d`-bit cube vertex. -/
def consBit {d : Nat} (b : Bool) (a : Cube d) : Cube (d + 1)
  | ⟨0, _⟩ => b
  | ⟨k + 1, hk⟩ => a ⟨k, Nat.lt_of_succ_lt_succ hk⟩

/-- Drop the leading bit of a `(d + 1)`-bit cube vertex. -/
def tailBit {d : Nat} (a : Cube (d + 1)) : Cube d :=
  fun i => a i.succ

theorem consBit_eta {d : Nat} (a : Cube (d + 1)) :
    consBit (a ⟨0, Nat.zero_lt_succ d⟩) (tailBit a) = a := by
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨k + 1, _⟩ => rfl

theorem consBit_zero {d : Nat} (b : Bool) (a : Cube d) :
    consBit b a ⟨0, Nat.zero_lt_succ d⟩ = b :=
  rfl

theorem tailBit_consBit {d : Nat} (b : Bool) (a : Cube d) :
    tailBit (consBit b a) = a :=
  rfl

/-- Exact sum of `f : Cube d → F.R` over all `2^d` hypercube vertices. -/
def cubeSum (F : OrderedCharZeroField) : (d : Nat) → (Cube d → F.R) → F.R
  | 0, f => f (fun i => Fin.elim0 i)
  | d + 1, f =>
    F.add (cubeSum F d (fun a => f (consBit false a)))
          (cubeSum F d (fun a => f (consBit true a)))

theorem cubeSum_congr (F : OrderedCharZeroField) :
    (d : Nat) → (f g : Cube d → F.R) → (∀ a, f a = g a) →
    cubeSum F d f = cubeSum F d g
  | 0, f, g, h => h (fun i => Fin.elim0 i)
  | d + 1, f, g, h => by
    unfold cubeSum
    rw [cubeSum_congr F d _ _ (fun a => h (consBit false a)),
        cubeSum_congr F d _ _ (fun a => h (consBit true a))]

theorem cubeSum_zero (F : OrderedCharZeroField) :
    (d : Nat) → cubeSum F d (fun _ => F.zero) = F.zero
  | 0 => rfl
  | d + 1 => by
    unfold cubeSum
    rw [cubeSum_zero F d, F.zero_add]

theorem cubeSum_add (F : OrderedCharZeroField) :
    (d : Nat) → (f g : Cube d → F.R) →
    cubeSum F d (fun a => F.add (f a) (g a)) = F.add (cubeSum F d f) (cubeSum F d g)
  | 0, _, _ => rfl
  | d + 1, f, g => by
    unfold cubeSum
    rw [cubeSum_add F d (fun a => f (consBit false a)) (fun a => g (consBit false a)),
        cubeSum_add F d (fun a => f (consBit true a)) (fun a => g (consBit true a))]
    rw [F.add_assoc, ← F.add_assoc (cubeSum F d (fun a => g (consBit false a)))
                                   (cubeSum F d (fun a => f (consBit true a))),
        F.add_comm (cubeSum F d (fun a => g (consBit false a)))
                   (cubeSum F d (fun a => f (consBit true a))),
        F.add_assoc (cubeSum F d (fun a => f (consBit true a))), ← F.add_assoc]

theorem cubeSum_smul (F : OrderedCharZeroField) (c : F.R) :
    (d : Nat) → (f : Cube d → F.R) →
    cubeSum F d (fun a => F.mul c (f a)) = F.mul c (cubeSum F d f)
  | 0, _ => rfl
  | d + 1, f => by
    unfold cubeSum
    rw [cubeSum_smul F c d (fun a => f (consBit false a)),
        cubeSum_smul F c d (fun a => f (consBit true a)), ← F.left_distrib]

theorem cubeSum_smul_right (F : OrderedCharZeroField) (c : F.R) (d : Nat) (f : Cube d → F.R) :
    cubeSum F d (fun a => F.mul (f a) c) = F.mul (cubeSum F d f) c := by
  rw [cubeSum_congr F d _ _ (fun a => F.mul_comm (f a) c), cubeSum_smul, F.mul_comm]

theorem cubeSum_const (F : OrderedCharZeroField) (c : F.R) :
    (d : Nat) → cubeSum F d (fun _ => c) = F.mul (F.pow (F.ofNat 2) d) c
  | 0 => (F.one_mul c).symm
  | d + 1 => by
    unfold cubeSum
    rw [cubeSum_const F c d]
    change F.add (F.mul (F.pow (F.ofNat 2) d) c) (F.mul (F.pow (F.ofNat 2) d) c) =
      F.mul (F.mul (F.pow (F.ofNat 2) d) (F.ofNat 2)) c
    rw [← F.two_mul, F.mul_comm (F.ofNat 2), F.mul_assoc, F.mul_comm c (F.ofNat 2), ← F.mul_assoc]

theorem cubeSum_swap (F : OrderedCharZeroField) :
    (d1 d2 : Nat) → (g : Cube d1 → Cube d2 → F.R) →
    cubeSum F d1 (fun a => cubeSum F d2 (fun b => g a b)) =
    cubeSum F d2 (fun b => cubeSum F d1 (fun a => g a b))
  | 0, d2, g => by
    change cubeSum F d2 (fun b => g (fun i => Fin.elim0 i) b) =
      cubeSum F d2 (fun b => g (fun i => Fin.elim0 i) b)
    rfl
  | d1 + 1, d2, g => by
    change F.add (cubeSum F d1 (fun a => cubeSum F d2 (fun b => g (consBit false a) b)))
                 (cubeSum F d1 (fun a => cubeSum F d2 (fun b => g (consBit true a) b))) =
      cubeSum F d2 (fun b => F.add (cubeSum F d1 (fun a => g (consBit false a) b))
                                   (cubeSum F d1 (fun a => g (consBit true a) b)))
    rw [cubeSum_swap F d1 d2 (fun a b => g (consBit false a) b),
        cubeSum_swap F d1 d2 (fun a b => g (consBit true a) b), ← cubeSum_add]

theorem finSum_cubeSum_swap (F : OrderedCharZeroField) :
    (N d : Nat) → (g : Fin N → Cube d → F.R) →
    finSum F N (fun x => cubeSum F d (fun a => g x a)) =
    cubeSum F d (fun a => finSum F N (fun x => g x a))
  | 0, d, _ => (cubeSum_zero F d).symm
  | N + 1, d, g => by
    change F.add (finSum F N (fun x => cubeSum F d (fun a => g x.castSucc a)))
                 (cubeSum F d (fun a => g ⟨N, Nat.lt_succ_self N⟩ a)) =
      cubeSum F d (fun a => F.add (finSum F N (fun x => g x.castSucc a))
                                  (g ⟨N, Nat.lt_succ_self N⟩ a))
    rw [finSum_cubeSum_swap F N d (fun x a => g x.castSucc a), ← cubeSum_add]

/-- Spin map `false ↦ +1`, `true ↦ -1`. -/
def bitSign (F : OrderedCharZeroField) (b : Bool) : F.R :=
  match b with
  | false => F.one
  | true => F.neg F.one

theorem bitSign_sq (F : OrderedCharZeroField) (b : Bool) :
    F.mul (bitSign F b) (bitSign F b) = F.one := by
  cases b with
  | false => exact F.one_mul F.one
  | true =>
    unfold bitSign
    rw [F.neg_mul, F.mul_neg, F.neg_neg, F.one_mul]

/-- Computable Boolean equality test on `Cube d`. -/
def cubeEq : (d : Nat) → Cube d → Cube d → Bool
  | 0, _, _ => true
  | d + 1, S, T =>
    match S ⟨0, Nat.zero_lt_succ d⟩, T ⟨0, Nat.zero_lt_succ d⟩ with
    | false, false => cubeEq d (tailBit S) (tailBit T)
    | true, true => cubeEq d (tailBit S) (tailBit T)
    | _, _ => false

theorem cubeEq_succ (d : Nat) (S T : Cube (d + 1)) :
    cubeEq (d + 1) S T =
    match S ⟨0, Nat.zero_lt_succ d⟩, T ⟨0, Nat.zero_lt_succ d⟩ with
    | false, false => cubeEq d (tailBit S) (tailBit T)
    | true, true => cubeEq d (tailBit S) (tailBit T)
    | _, _ => false :=
  rfl

theorem cubeEq_refl : (d : Nat) → (S : Cube d) → cubeEq d S S = true
  | 0, _ => rfl
  | d + 1, S => by
    unfold cubeEq
    cases S ⟨0, Nat.zero_lt_succ d⟩ with
    | false => exact cubeEq_refl d (tailBit S)
    | true => exact cubeEq_refl d (tailBit S)

theorem cubeEq_symm : (d : Nat) → (S T : Cube d) → cubeEq d S T = cubeEq d T S
  | 0, _, _ => rfl
  | d + 1, S, T => by
    unfold cubeEq
    cases S ⟨0, Nat.zero_lt_succ d⟩ with
    | false =>
      cases T ⟨0, Nat.zero_lt_succ d⟩ with
      | false => exact cubeEq_symm d (tailBit S) (tailBit T)
      | true => rfl
    | true =>
      cases T ⟨0, Nat.zero_lt_succ d⟩ with
      | false => rfl
      | true => exact cubeEq_symm d (tailBit S) (tailBit T)

theorem cubeEq_true_imp_eq : (d : Nat) → (S T : Cube d) → cubeEq d S T = true → S = T
  | 0, _, _, _ => funext (fun i => Fin.elim0 i)
  | d + 1, S, T, h => by
    unfold cubeEq at h
    cases hS : S ⟨0, Nat.zero_lt_succ d⟩ with
    | false =>
      cases hT : T ⟨0, Nat.zero_lt_succ d⟩ with
      | true =>
        rw [hS, hT] at h
        exact Bool.noConfusion h
      | false =>
        rw [hS, hT] at h
        have htail : tailBit S = tailBit T := cubeEq_true_imp_eq d (tailBit S) (tailBit T) h
        funext i
        match i with
        | ⟨0, _⟩ => rw [hS, hT]
        | ⟨k + 1, hk⟩ => exact congrFun htail ⟨k, Nat.lt_of_succ_lt_succ hk⟩
    | true =>
      cases hT : T ⟨0, Nat.zero_lt_succ d⟩ with
      | false =>
        rw [hS, hT] at h
        exact Bool.noConfusion h
      | true =>
        rw [hS, hT] at h
        have htail : tailBit S = tailBit T := cubeEq_true_imp_eq d (tailBit S) (tailBit T) h
        funext i
        match i with
        | ⟨0, _⟩ => rw [hS, hT]
        | ⟨k + 1, hk⟩ => exact congrFun htail ⟨k, Nat.lt_of_succ_lt_succ hk⟩

/-- Kronecker delta on `Cube d`: `1` iff `S = T`, else `0`. -/
def cubeDelta (F : OrderedCharZeroField) (d : Nat) (S T : Cube d) : F.R :=
  match cubeEq d S T with
  | true => F.one
  | false => F.zero

theorem cubeDelta_self (F : OrderedCharZeroField) (d : Nat) (S : Cube d) :
    cubeDelta F d S S = F.one := by
  unfold cubeDelta
  rw [cubeEq_refl d S]

theorem cubeDelta_symm (F : OrderedCharZeroField) (d : Nat) (S T : Cube d) :
    cubeDelta F d S T = cubeDelta F d T S := by
  unfold cubeDelta
  rw [cubeEq_symm d S T]

theorem cubeDelta_ne (F : OrderedCharZeroField) (d : Nat) (S T : Cube d) (hne : S ≠ T) :
    cubeDelta F d S T = F.zero := by
  unfold cubeDelta
  cases h : cubeEq d S T with
  | false => rfl
  | true => exact False.elim (hne (cubeEq_true_imp_eq d S T h))

theorem cubeSum_cubeDelta (F : OrderedCharZeroField) :
    (d : Nat) → (S : Cube d) → (g : Cube d → F.R) →
    cubeSum F d (fun T => F.mul (cubeDelta F d S T) (g T)) = g S
  | 0, S, g => by
    have hS : S = (fun i => Fin.elim0 i) := funext (fun i => Fin.elim0 i)
    change F.mul F.one (g (fun i => Fin.elim0 i)) = g S
    rw [F.one_mul, ← hS]
  | d + 1, S, g => by
    unfold cubeSum
    cases h0 : S ⟨0, Nat.zero_lt_succ d⟩ with
    | false =>
      have hL :
          cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit false a)) (g (consBit false a))) =
          cubeSum F d (fun a => F.mul (cubeDelta F d (tailBit S) a) (g (consBit false a))) := by
        apply cubeSum_congr
        intro a
        apply congrArg (fun u => F.mul u (g (consBit false a)))
        unfold cubeDelta
        have heq : cubeEq (d + 1) S (consBit false a) = cubeEq d (tailBit S) a := by
          rw [cubeEq_succ, h0, consBit_zero, tailBit_consBit]
        rw [heq]
      have hR :
          cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit true a)) (g (consBit true a))) = F.zero := by
        have hz :
            cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit true a)) (g (consBit true a))) =
            cubeSum F d (fun _ => F.zero) := by
          apply cubeSum_congr
          intro a
          have hd0 : cubeDelta F (d + 1) S (consBit true a) = F.zero := by
            unfold cubeDelta
            have heq : cubeEq (d + 1) S (consBit true a) = false := by
              rw [cubeEq_succ, h0, consBit_zero]
            rw [heq]
          rw [hd0, F.zero_mul]
        rw [hz, cubeSum_zero]
      rw [hL, hR, F.add_zero, cubeSum_cubeDelta F d (tailBit S) (fun a => g (consBit false a))]
      have heta : consBit false (tailBit S) = S := by
        rw [← h0]
        exact consBit_eta S
      rw [heta]
    | true =>
      have hL :
          cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit false a)) (g (consBit false a))) = F.zero := by
        have hz :
            cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit false a)) (g (consBit false a))) =
            cubeSum F d (fun _ => F.zero) := by
          apply cubeSum_congr
          intro a
          have hd0 : cubeDelta F (d + 1) S (consBit false a) = F.zero := by
            unfold cubeDelta
            have heq : cubeEq (d + 1) S (consBit false a) = false := by
              rw [cubeEq_succ, h0, consBit_zero]
            rw [heq]
          rw [hd0, F.zero_mul]
        rw [hz, cubeSum_zero]
      have hR :
          cubeSum F d (fun a => F.mul (cubeDelta F (d + 1) S (consBit true a)) (g (consBit true a))) =
          cubeSum F d (fun a => F.mul (cubeDelta F d (tailBit S) a) (g (consBit true a))) := by
        apply cubeSum_congr
        intro a
        apply congrArg (fun u => F.mul u (g (consBit true a)))
        unfold cubeDelta
        have heq : cubeEq (d + 1) S (consBit true a) = cubeEq d (tailBit S) a := by
          rw [cubeEq_succ, h0, consBit_zero, tailBit_consBit]
        rw [heq]
      rw [hL, hR, F.zero_add, cubeSum_cubeDelta F d (tailBit S) (fun a => g (consBit true a))]
      have heta : consBit true (tailBit S) = S := by
        rw [← h0]
        exact consBit_eta S
      rw [heta]

/-- Walsh-Hadamard character `psi_S(a) = prod_{i in S} (-1)^{a_i}` on `{false, true}^d`. -/
def walshChar (F : OrderedCharZeroField) : (d : Nat) → Cube d → Cube d → F.R
  | 0, _, _ => F.one
  | d + 1, S, a =>
    F.mul (match S ⟨0, Nat.zero_lt_succ d⟩ with
           | false => F.one
           | true => bitSign F (a ⟨0, Nat.zero_lt_succ d⟩))
          (walshChar F d (tailBit S) (tailBit a))

theorem walshChar_succ (F : OrderedCharZeroField) (d : Nat) (S a : Cube (d + 1)) :
    walshChar F (d + 1) S a =
    F.mul (match S ⟨0, Nat.zero_lt_succ d⟩ with
           | false => F.one
           | true => bitSign F (a ⟨0, Nat.zero_lt_succ d⟩))
          (walshChar F d (tailBit S) (tailBit a)) :=
  rfl

theorem walshChar_sq_eq_one (F : OrderedCharZeroField) :
    (d : Nat) → (S a : Cube d) →
    F.mul (walshChar F d S a) (walshChar F d S a) = F.one
  | 0, _, _ => F.one_mul F.one
  | d + 1, S, a => by
    unfold walshChar
    have ih := walshChar_sq_eq_one F d (tailBit S) (tailBit a)
    have hrearr : ∀ u v : F.R, F.mul (F.mul u v) (F.mul u v) = F.mul (F.mul u u) (F.mul v v) := by
      intro u v
      rw [F.mul_assoc u v (F.mul u v), ← F.mul_assoc v u v, F.mul_comm v u,
          F.mul_assoc u v v, ← F.mul_assoc u u]
    rw [hrearr, ih, F.mul_one]
    cases S ⟨0, Nat.zero_lt_succ d⟩ with
    | false => exact F.one_mul F.one
    | true => exact bitSign_sq F (a ⟨0, Nat.zero_lt_succ d⟩)

theorem walshChar_symm (F : OrderedCharZeroField) :
    (d : Nat) → (S a : Cube d) →
    walshChar F d S a = walshChar F d a S
  | 0, _, _ => rfl
  | d + 1, S, a => by
    unfold walshChar
    rw [walshChar_symm F d (tailBit S) (tailBit a)]
    cases S ⟨0, Nat.zero_lt_succ d⟩ with
    | false =>
      cases a ⟨0, Nat.zero_lt_succ d⟩ with
      | false => rfl
      | true => rfl
    | true =>
      cases a ⟨0, Nat.zero_lt_succ d⟩ with
      | false => rfl
      | true => rfl

/-- Exact Arbitrary-Dimension Walsh-Hadamard Character Orthogonality:
    `sum_{a in {0,1}^d} psi_S(a) * psi_T(a) = 2^d * delta_{S, T}`. -/
theorem walshChar_orthogonality (F : OrderedCharZeroField) :
    (d : Nat) → (S T : Cube d) →
    cubeSum F d (fun a => F.mul (walshChar F d S a) (walshChar F d T a)) =
    F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S T)
  | 0, _, _ => by
    change F.mul F.one F.one = F.mul F.one F.one
    rfl
  | d + 1, S, T => by
    have ih := walshChar_orthogonality F d (tailBit S) (tailBit T)
    unfold cubeSum
    cases hS : S ⟨0, Nat.zero_lt_succ d⟩ with
    | false =>
      cases hT : T ⟨0, Nat.zero_lt_succ d⟩ with
      | false =>
        have hhalf : ∀ b : Bool,
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit b a))
                                        (walshChar F (d + 1) T (consBit b a))) =
            cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                        (walshChar F d (tailBit T) a)) := by
          intro b
          apply cubeSum_congr
          intro a
          have h1 : walshChar F (d + 1) S (consBit b a) = walshChar F d (tailBit S) a := by
            rw [walshChar_succ, hS, tailBit_consBit, F.one_mul]
          have h2 : walshChar F (d + 1) T (consBit b a) = walshChar F d (tailBit T) a := by
            rw [walshChar_succ, hT, tailBit_consBit, F.one_mul]
          rw [h1, h2]
        have hdel : cubeDelta F (d + 1) S T = cubeDelta F d (tailBit S) (tailBit T) := by
          unfold cubeDelta
          have heq : cubeEq (d + 1) S T = cubeEq d (tailBit S) (tailBit T) := by
            rw [cubeEq_succ, hS, hT]
          rw [heq]
        rw [hhalf false, hhalf true, ih, hdel]
        change F.add (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d (tailBit S) (tailBit T)))
                     (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d (tailBit S) (tailBit T))) =
               F.mul (F.mul (F.pow (F.ofNat 2) d) (F.ofNat 2)) (cubeDelta F d (tailBit S) (tailBit T))
        rw [← F.two_mul, F.mul_comm (F.ofNat 2), F.mul_assoc,
            F.mul_comm (cubeDelta F d (tailBit S) (tailBit T)) (F.ofNat 2), ← F.mul_assoc]
      | true =>
        have h0 :
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit false a))
                                        (walshChar F (d + 1) T (consBit false a))) =
            cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                        (walshChar F d (tailBit T) a)) := by
          apply cubeSum_congr
          intro a
          have h1 : walshChar F (d + 1) S (consBit false a) = walshChar F d (tailBit S) a := by
            rw [walshChar_succ, hS, tailBit_consBit, F.one_mul]
          have h2 : walshChar F (d + 1) T (consBit false a) = walshChar F d (tailBit T) a := by
            rw [walshChar_succ, hT, consBit_zero, tailBit_consBit]
            exact F.one_mul (walshChar F d (tailBit T) a)
          rw [h1, h2]
        have h1 :
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit true a))
                                        (walshChar F (d + 1) T (consBit true a))) =
            F.neg (cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                               (walshChar F d (tailBit T) a))) := by
          have hneg_step :
              cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit true a))
                                          (walshChar F (d + 1) T (consBit true a))) =
              cubeSum F d (fun a => F.mul (F.neg F.one)
                (F.mul (walshChar F d (tailBit S) a) (walshChar F d (tailBit T) a))) := by
            apply cubeSum_congr
            intro a
            have ha1 : walshChar F (d + 1) S (consBit true a) = walshChar F d (tailBit S) a := by
              rw [walshChar_succ, hS, tailBit_consBit, F.one_mul]
            have ha2 : walshChar F (d + 1) T (consBit true a) = F.neg (walshChar F d (tailBit T) a) := by
              rw [walshChar_succ, hT, consBit_zero, tailBit_consBit]
              change F.mul (F.neg F.one) (walshChar F d (tailBit T) a) = _
              rw [F.neg_mul, F.one_mul]
            rw [ha1, ha2, F.mul_neg, F.neg_mul, F.one_mul]
          rw [hneg_step, cubeSum_smul, F.neg_mul, F.one_mul]
        have hdel : cubeDelta F (d + 1) S T = F.zero := by
          unfold cubeDelta
          have heq : cubeEq (d + 1) S T = false := by rw [cubeEq_succ, hS, hT]
          rw [heq]
        rw [h0, h1, F.add_neg, hdel, F.mul_zero]
    | true =>
      cases hT : T ⟨0, Nat.zero_lt_succ d⟩ with
      | false =>
        have h0 :
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit false a))
                                        (walshChar F (d + 1) T (consBit false a))) =
            cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                        (walshChar F d (tailBit T) a)) := by
          apply cubeSum_congr
          intro a
          have h1 : walshChar F (d + 1) S (consBit false a) = walshChar F d (tailBit S) a := by
            rw [walshChar_succ, hS, consBit_zero, tailBit_consBit]
            exact F.one_mul (walshChar F d (tailBit S) a)
          have h2 : walshChar F (d + 1) T (consBit false a) = walshChar F d (tailBit T) a := by
            rw [walshChar_succ, hT, tailBit_consBit, F.one_mul]
          rw [h1, h2]
        have h1 :
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit true a))
                                        (walshChar F (d + 1) T (consBit true a))) =
            F.neg (cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                               (walshChar F d (tailBit T) a))) := by
          have hneg_step :
              cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit true a))
                                          (walshChar F (d + 1) T (consBit true a))) =
              cubeSum F d (fun a => F.mul (F.neg F.one)
                (F.mul (walshChar F d (tailBit S) a) (walshChar F d (tailBit T) a))) := by
            apply cubeSum_congr
            intro a
            have ha1 : walshChar F (d + 1) S (consBit true a) = F.neg (walshChar F d (tailBit S) a) := by
              rw [walshChar_succ, hS, consBit_zero, tailBit_consBit]
              change F.mul (F.neg F.one) (walshChar F d (tailBit S) a) = _
              rw [F.neg_mul, F.one_mul]
            have ha2 : walshChar F (d + 1) T (consBit true a) = walshChar F d (tailBit T) a := by
              rw [walshChar_succ, hT, tailBit_consBit, F.one_mul]
            rw [ha1, ha2, F.neg_mul, F.neg_mul, F.one_mul]
          rw [hneg_step, cubeSum_smul, F.neg_mul, F.one_mul]
        have hdel : cubeDelta F (d + 1) S T = F.zero := by
          unfold cubeDelta
          have heq : cubeEq (d + 1) S T = false := by rw [cubeEq_succ, hS, hT]
          rw [heq]
        rw [h0, h1, F.add_neg, hdel, F.mul_zero]
      | true =>
        have hhalf : ∀ b : Bool,
            cubeSum F d (fun a => F.mul (walshChar F (d + 1) S (consBit b a))
                                        (walshChar F (d + 1) T (consBit b a))) =
            cubeSum F d (fun a => F.mul (walshChar F d (tailBit S) a)
                                        (walshChar F d (tailBit T) a)) := by
          intro b
          apply cubeSum_congr
          intro a
          have h1 : walshChar F (d + 1) S (consBit b a) = F.mul (bitSign F b) (walshChar F d (tailBit S) a) := by
            rw [walshChar_succ, hS, consBit_zero, tailBit_consBit]
          have h2 : walshChar F (d + 1) T (consBit b a) = F.mul (bitSign F b) (walshChar F d (tailBit T) a) := by
            rw [walshChar_succ, hT, consBit_zero, tailBit_consBit]
          rw [h1, h2, F.mul_assoc (bitSign F b), ← F.mul_assoc (walshChar F d (tailBit S) a) (bitSign F b),
              F.mul_comm (walshChar F d (tailBit S) a) (bitSign F b),
              F.mul_assoc (bitSign F b) (walshChar F d (tailBit S) a),
              ← F.mul_assoc (bitSign F b) (bitSign F b), bitSign_sq F b, F.one_mul]
        have hdel : cubeDelta F (d + 1) S T = cubeDelta F d (tailBit S) (tailBit T) := by
          unfold cubeDelta
          have heq : cubeEq (d + 1) S T = cubeEq d (tailBit S) (tailBit T) := by
            rw [cubeEq_succ, hS, hT]
          rw [heq]
        rw [hhalf false, hhalf true, ih, hdel]
        change F.add (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d (tailBit S) (tailBit T)))
                     (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d (tailBit S) (tailBit T))) =
               F.mul (F.mul (F.pow (F.ofNat 2) d) (F.ofNat 2)) (cubeDelta F d (tailBit S) (tailBit T))
        rw [← F.two_mul, F.mul_comm (F.ofNat 2), F.mul_assoc,
            F.mul_comm (cubeDelta F d (tailBit S) (tailBit T)) (F.ofNat 2), ← F.mul_assoc]

/-- Unnormalized Walsh-Hadamard transform `gHat(S) = sum_a g(a) * psi_S(a)`. -/
def walshTransform (F : OrderedCharZeroField) (d : Nat) (g : Cube d → F.R) (S : Cube d) : F.R :=
  cubeSum F d (fun a => F.mul (g a) (walshChar F d S a))

/-- Exact Arbitrary-Dimension Walsh-Hadamard Inversion Formula:
    `sum_S gHat(S) * psi_S(x) = 2^d * g(x)`. -/
theorem walsh_inversion (F : OrderedCharZeroField) (d : Nat) (g : Cube d → F.R) (x : Cube d) :
    cubeSum F d (fun S => F.mul (walshTransform F d g S) (walshChar F d S x)) =
    F.mul (F.pow (F.ofNat 2) d) (g x) := by
  unfold walshTransform
  have h1 :
      cubeSum F d (fun S => F.mul (cubeSum F d (fun a => F.mul (g a) (walshChar F d S a))) (walshChar F d S x)) =
      cubeSum F d (fun S => cubeSum F d (fun a => F.mul (g a) (F.mul (walshChar F d a S) (walshChar F d x S)))) := by
    apply cubeSum_congr
    intro S
    rw [← cubeSum_smul_right]
    apply cubeSum_congr
    intro a
    rw [F.mul_assoc, walshChar_symm F d S a, walshChar_symm F d S x]
  rw [h1, cubeSum_swap F d d]
  have h2 :
      cubeSum F d (fun a => cubeSum F d (fun S => F.mul (g a) (F.mul (walshChar F d a S) (walshChar F d x S)))) =
      cubeSum F d (fun a => F.mul (cubeDelta F d x a) (F.mul (F.pow (F.ofNat 2) d) (g a))) := by
    apply cubeSum_congr
    intro a
    rw [cubeSum_smul, walshChar_orthogonality F d a x, cubeDelta_symm F d a x,
        F.mul_comm (g a), F.mul_assoc (F.pow (F.ofNat 2) d),
        F.mul_comm (cubeDelta F d x a) (g a), ← F.mul_assoc (F.pow (F.ofNat 2) d),
        F.mul_comm (F.mul (F.pow (F.ofNat 2) d) (g a))]
  rw [h2, cubeSum_cubeDelta]

/-- Exact Arbitrary-Dimension Walsh-Hadamard Parseval Identity:
    `sum_S gHat(S)^2 = 2^d * sum_a g(a)^2`. -/
theorem walsh_parseval (F : OrderedCharZeroField) (d : Nat) (g : Cube d → F.R) :
    cubeSum F d (fun S => F.mul (walshTransform F d g S) (walshTransform F d g S)) =
    F.mul (F.pow (F.ofNat 2) d) (cubeSum F d (fun a => F.mul (g a) (g a))) := by
  have h1 :
      cubeSum F d (fun S => F.mul (walshTransform F d g S) (walshTransform F d g S)) =
      cubeSum F d (fun S => cubeSum F d (fun a => F.mul (g a) (F.mul (walshTransform F d g S) (walshChar F d S a)))) := by
    apply cubeSum_congr
    intro S
    have hdef : walshTransform F d g S = cubeSum F d (fun a => F.mul (g a) (walshChar F d S a)) := rfl
    conv => lhs; rhs; rw [hdef]
    rw [← cubeSum_smul]
    apply cubeSum_congr
    intro a
    rw [← F.mul_assoc, F.mul_comm (walshTransform F d g S) (g a), F.mul_assoc]
  rw [h1, cubeSum_swap F d d]
  have h2 :
      cubeSum F d (fun a => cubeSum F d (fun S => F.mul (g a) (F.mul (walshTransform F d g S) (walshChar F d S a)))) =
      cubeSum F d (fun a => F.mul (F.pow (F.ofNat 2) d) (F.mul (g a) (g a))) := by
    apply cubeSum_congr
    intro a
    rw [cubeSum_smul, walsh_inversion F d g a, ← F.mul_assoc,
        F.mul_comm (g a) (F.pow (F.ofNat 2) d), F.mul_assoc]
  rw [h2, cubeSum_smul]

-- ==========================================================================
-- Part 2: Binary-Attribute Kernel & Walsh Spectrum (Karkada et al., arXiv:2602.15029v3, Eq. (E.1)-(E.2))
-- ==========================================================================

def spinAlpha (F : OrderedCharZeroField) (vPlus vMinus : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus)

def spinBeta (F : OrderedCharZeroField) (vPlus vMinus : F.R) : F.R :=
  F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)

/-- Exact Binary-Spin Factorization (Karkada et al., arXiv:2602.15029v3, Eq. (E.1)-(E.2)):
    ANY binary spin interaction `phi(a, b)` taking value `vPlus` when `a = b` and `vMinus`
    when `a ≠ b` (in particular `log(1 + s_r a_r b_r)` with `a_r, b_r in {±1}`) factors
    EXACTLY as `spinAlpha + spinBeta * bitSign(a) * bitSign(b)`. -/
theorem binary_spin_factorization (F : OrderedCharZeroField) (vPlus vMinus : F.R)
    (a b : Bool) :
    F.add (spinAlpha F vPlus vMinus)
          (F.mul (spinBeta F vPlus vMinus) (F.mul (bitSign F a) (bitSign F b))) =
    match Bool.decEq a b with
    | isTrue _ => vPlus
    | isFalse _ => vMinus := by
  have h2ne : F.ofNat 2 ≠ F.zero := F.ne_zero_of_pos (F.ofNat 2) F.two_pos
  have hplus : F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                     (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)) = vPlus := by
    rw [← F.left_distrib]
    unfold OrderedCharZeroField.sub
    rw [F.add_assoc vPlus vMinus, ← F.add_assoc vMinus vPlus, F.add_comm vMinus vPlus,
        F.add_assoc vPlus vMinus (F.neg vMinus), F.add_neg, F.add_zero, ← F.two_mul,
        ← F.mul_assoc, F.inv_mul_cancel (F.ofNat 2) h2ne, F.one_mul]
  have hminus : F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                      (F.neg (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus))) = vMinus := by
    rw [← F.mul_neg, ← F.left_distrib, F.neg_sub]
    unfold OrderedCharZeroField.sub
    rw [F.add_comm vPlus vMinus, F.add_assoc vMinus vPlus,
        ← F.add_assoc vPlus vMinus (F.neg vPlus), F.add_comm vPlus vMinus,
        F.add_assoc vMinus vPlus (F.neg vPlus), F.add_neg, F.add_zero, ← F.two_mul,
        ← F.mul_assoc, F.inv_mul_cancel (F.ofNat 2) h2ne, F.one_mul]
  cases a with
  | false =>
    cases b with
    | false =>
      change F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                   (F.mul (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)) (F.mul F.one F.one)) = vPlus
      rw [F.one_mul, F.mul_one]
      exact hplus
    | true =>
      change F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                   (F.mul (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)) (F.mul F.one (F.neg F.one))) = vMinus
      rw [F.one_mul, F.mul_neg, F.mul_one]
      exact hminus
  | true =>
    cases b with
    | false =>
      change F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                   (F.mul (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)) (F.mul (F.neg F.one) F.one)) = vMinus
      rw [F.mul_one, F.mul_neg, F.mul_one]
      exact hminus
    | true =>
      change F.add (F.mul (F.inv (F.ofNat 2)) (F.add vPlus vMinus))
                   (F.mul (F.mul (F.inv (F.ofNat 2)) (F.sub vPlus vMinus)) (F.mul (F.neg F.one) (F.neg F.one))) = vPlus
      rw [F.neg_mul F.one (F.neg F.one), F.one_mul, F.neg_neg, F.mul_one]
      exact hplus

/-- Empty character subset `S = ∅` (all `false`). -/
def cubeEmpty (d : Nat) : Cube d := fun _ => false

/-- Singleton character subset `S = {r}` (`true` only at coordinate `r`). -/
def cubeSingleton (d : Nat) (r : Fin d) : Cube d :=
  fun i =>
    match Nat.decEq i.val r.val with
    | isTrue _ => true
    | isFalse _ => false

theorem walshChar_empty (F : OrderedCharZeroField) :
    (d : Nat) → (a : Cube d) → walshChar F d (cubeEmpty d) a = F.one
  | 0, _ => rfl
  | d + 1, a => by
    unfold walshChar
    have htail : tailBit (cubeEmpty (d + 1)) = cubeEmpty d := rfl
    change F.mul F.one (walshChar F d (tailBit (cubeEmpty (d + 1))) (tailBit a)) = F.one
    rw [htail, walshChar_empty F d (tailBit a), F.one_mul]

theorem walshChar_singleton (F : OrderedCharZeroField) :
    (d : Nat) → (r : Fin d) → (a : Cube d) →
    walshChar F d (cubeSingleton d r) a = bitSign F (a r)
  | 0, r, _ => Fin.elim0 r
  | d + 1, r, a => by
    match r with
    | ⟨0, _⟩ =>
      unfold walshChar
      have h0 : cubeSingleton (d + 1) ⟨0, Nat.zero_lt_succ d⟩ ⟨0, Nat.zero_lt_succ d⟩ = true := rfl
      have htail : tailBit (cubeSingleton (d + 1) ⟨0, Nat.zero_lt_succ d⟩) = cubeEmpty d := by
        funext i
        unfold tailBit cubeSingleton cubeEmpty
        cases h : Nat.decEq i.succ.val 0 with
        | isTrue he =>
          change i.val + 1 = 0 at he
          omega
        | isFalse _ => rfl
      rw [h0, htail, walshChar_empty F d (tailBit a), F.mul_one]
    | ⟨k + 1, hk⟩ =>
      unfold walshChar
      have h0 : cubeSingleton (d + 1) ⟨k + 1, hk⟩ ⟨0, Nat.zero_lt_succ d⟩ = false := by
        unfold cubeSingleton
        cases h : Nat.decEq 0 (k + 1) with
        | isTrue he => omega
        | isFalse _ => rfl
      have htail : tailBit (cubeSingleton (d + 1) ⟨k + 1, hk⟩) =
          cubeSingleton d ⟨k, Nat.lt_of_succ_lt_succ hk⟩ := by
        funext i
        unfold tailBit cubeSingleton
        cases h1 : Nat.decEq i.succ.val (k + 1) with
        | isTrue he =>
          cases h2 : Nat.decEq i.val k with
          | isTrue _ => rfl
          | isFalse hne =>
            change i.val + 1 = k + 1 at he
            omega
        | isFalse hne =>
          cases h2 : Nat.decEq i.val k with
          | isTrue he =>
            change ¬ (i.val + 1 = k + 1) at hne
            omega
          | isFalse _ => rfl
      rw [h0, htail, F.one_mul, walshChar_singleton F d ⟨k, Nat.lt_of_succ_lt_succ hk⟩ (tailBit a)]
      rfl

/-- Binary-attribute kernel operator `K_attr(a, b) = sum_{r=0}^{d-1} beta_r * a_r * b_r`
    (Karkada et al., arXiv:2602.15029v3, Theorem 5). -/
def kAttrOp (F : OrderedCharZeroField) (d : Nat) (beta : Fin d → F.R) (a b : Cube d) : F.R :=
  finSum F d (fun r => F.mul (beta r) (F.mul (bitSign F (a r)) (bitSign F (b r))))

/-- Exact `J_attr` Walsh Eigenvalue:
    `sum_b 1 * psi_S(b) = 2^d * delta_{S, ∅} * psi_S(a)`. -/
theorem jAttr_walsh_eigenvalue (F : OrderedCharZeroField) (d : Nat) (S a : Cube d) :
    cubeSum F d (fun b => walshChar F d S b) =
    F.mul (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d))) (walshChar F d S a) := by
  have h1 : cubeSum F d (fun b => walshChar F d S b) =
      cubeSum F d (fun b => F.mul (walshChar F d S b) (walshChar F d (cubeEmpty d) b)) :=
    cubeSum_congr F d _ _ (fun b => by rw [walshChar_empty F d b, F.mul_one])
  rw [h1, walshChar_orthogonality F d S (cubeEmpty d)]
  cases h : cubeEq d S (cubeEmpty d) with
  | true =>
    have hSe : S = cubeEmpty d := cubeEq_true_imp_eq d S (cubeEmpty d) h
    rw [hSe, walshChar_empty F d a, F.mul_one]
  | false =>
    have hd0 : cubeDelta F d S (cubeEmpty d) = F.zero := by
      unfold cubeDelta
      rw [h]
    rw [hd0, F.mul_zero, F.zero_mul]

/-- Exact `K_attr` Walsh Eigenvalue Decomposition (Karkada et al., arXiv:2602.15029v3, Theorem 5):
    `K_attr psi_{singleton r} = (2^d * beta_r) * psi_{singleton r}`,
    and `K_attr psi_S = 0` for all `|S| ≠ 1`. -/
theorem kAttr_walsh_eigenvalue (F : OrderedCharZeroField) (d : Nat)
    (beta : Fin d → F.R) (S a : Cube d) :
    cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (walshChar F d S b)) =
    F.mul (F.mul (F.pow (F.ofNat 2) d)
                 (finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r)))))
          (walshChar F d S a) := by
  unfold kAttrOp
  have h1 :
      cubeSum F d (fun b => F.mul (finSum F d (fun r => F.mul (beta r) (F.mul (bitSign F (a r)) (bitSign F (b r)))))
                                  (walshChar F d S b)) =
      cubeSum F d (fun b => finSum F d (fun r =>
        F.mul (F.mul (beta r) (bitSign F (a r))) (F.mul (walshChar F d S b) (walshChar F d (cubeSingleton d r) b)))) := by
    apply cubeSum_congr
    intro b
    rw [← finSum_smul_right]
    apply finSum_congr
    intro r
    rw [walshChar_singleton F d r b, ← F.mul_assoc (beta r) (bitSign F (a r)) (bitSign F (b r)),
        F.mul_assoc (F.mul (beta r) (bitSign F (a r))) (bitSign F (b r)) (walshChar F d S b),
        F.mul_comm (bitSign F (b r)) (walshChar F d S b)]
  rw [h1, ← finSum_cubeSum_swap F d d]
  have h2 :
      finSum F d (fun r => cubeSum F d (fun b =>
        F.mul (F.mul (beta r) (bitSign F (a r))) (F.mul (walshChar F d S b) (walshChar F d (cubeSingleton d r) b)))) =
      finSum F d (fun r =>
        F.mul (F.mul (F.pow (F.ofNat 2) d) (F.mul (beta r) (cubeDelta F d S (cubeSingleton d r))))
              (walshChar F d S a)) := by
    apply finSum_congr
    intro r
    rw [cubeSum_smul, walshChar_orthogonality F d S (cubeSingleton d r)]
    cases h : cubeEq d S (cubeSingleton d r) with
    | true =>
      have hSr : S = cubeSingleton d r := cubeEq_true_imp_eq d S (cubeSingleton d r) h
      have hd1 : cubeDelta F d S (cubeSingleton d r) = F.one := by
        unfold cubeDelta; rw [h]
      rw [hd1, F.mul_one, F.mul_one, hSr, walshChar_singleton F d r a,
          F.mul_comm (F.mul (beta r) (bitSign F (a r))) (F.pow (F.ofNat 2) d),
          ← F.mul_assoc (F.pow (F.ofNat 2) d) (beta r) (bitSign F (a r))]
    | false =>
      have hd0 : cubeDelta F d S (cubeSingleton d r) = F.zero := by
        unfold cubeDelta; rw [h]
      rw [hd0, F.mul_zero, F.mul_zero, F.mul_zero, F.mul_zero, F.zero_mul]
  rw [h2, finSum_smul_right, finSum_smul]

theorem kAttr_walsh_singleton_eigenvalue (F : OrderedCharZeroField) (d : Nat)
    (beta : Fin d → F.R) (r : Fin d) (a : Cube d) :
    cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (walshChar F d (cubeSingleton d r) b)) =
    F.mul (F.mul (F.pow (F.ofNat 2) d) (beta r)) (walshChar F d (cubeSingleton d r) a) := by
  rw [kAttr_walsh_eigenvalue]
  have hsum :
      finSum F d (fun s => F.mul (beta s) (cubeDelta F d (cubeSingleton d r) (cubeSingleton d s))) =
      beta r := by
    have hkd : ∀ s : Fin d,
        cubeDelta F d (cubeSingleton d r) (cubeSingleton d s) = kronDelta F s r := by
      intro s
      cases h : Nat.decEq s.val r.val with
      | isTrue he =>
        have hsr : s = r := Fin.ext he
        rw [hsr, cubeDelta_self, kronDelta_self]
      | isFalse hne =>
        have hsr : s ≠ r := fun he => hne (congrArg Fin.val he)
        have hcs_ne : cubeSingleton d r ≠ cubeSingleton d s := by
          intro hceq
          have hval := congrFun hceq r
          unfold cubeSingleton at hval
          cases h1 : Nat.decEq r.val r.val with
          | isFalse hno => exact hno rfl
          | isTrue _ =>
            cases h2 : Nat.decEq r.val s.val with
            | isTrue he2 => exact hsr (Fin.ext he2.symm)
            | isFalse _ =>
              rw [h1, h2] at hval
              exact Bool.noConfusion hval
        rw [cubeDelta_ne F d _ _ hcs_ne, kronDelta_ne F s r hsr]
    have hrew :
        finSum F d (fun s => F.mul (beta s) (cubeDelta F d (cubeSingleton d r) (cubeSingleton d s))) =
        finSum F d (fun s => F.mul (kronDelta F s r) (beta s)) :=
      finSum_congr F d _ _ (fun s => by rw [hkd s, F.mul_comm])
    rw [hrew, finSum_kronDelta_left]
  rw [hsum]

theorem kAttr_walsh_nonsingleton_zero (F : OrderedCharZeroField) (d : Nat)
    (beta : Fin d → F.R) (S : Cube d) (hns : ∀ r : Fin d, S ≠ cubeSingleton d r) (a : Cube d) :
    cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (walshChar F d S b)) = F.zero := by
  rw [kAttr_walsh_eigenvalue]
  have hz : finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r))) = F.zero := by
    have h0 :
        finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r))) =
        finSum F d (fun _ => F.zero) :=
      finSum_congr F d _ _ (fun r => by rw [cubeDelta_ne F d S (cubeSingleton d r) (hns r), F.mul_zero])
    rw [h0, finSum_zero]
  rw [hz, F.mul_zero, F.zero_mul]

-- ==========================================================================
-- Part 3: General Kronecker `Fourier ⊗ Walsh` Orthogonality, Parseval,
--         and Combined Seasonal x Binary-Attribute PMI Diagonalization (Karkada et al., arXiv:2602.15029v3, Thm 5)
-- ==========================================================================

/-- Kronecker-product eigenmode `(Phi_k ⊗ psi_S)(x, a) = Phi_k(x) * psi_S(a)`. -/
def kronMode (F : OrderedCharZeroField) (N d : Nat)
    (Phi : Fin N → Fin N → F.R) (k : Fin N) (S : Cube d) (x : Fin N) (a : Cube d) : F.R :=
  F.mul (Phi k x) (walshChar F d S a)

/-- Exact inner product on the product space `Fin N × Cube d`. -/
def kronInner (F : OrderedCharZeroField) (N d : Nat)
    (f g : Fin N → Cube d → F.R) : F.R :=
  finSum F N (fun x => cubeSum F d (fun a => F.mul (f x a) (g x a)))

/-- Predicate: `Phi` is an orthogonal basis on `Fin N` with squared norms `normSq`. -/
def IsOrthogonalBasis (F : OrderedCharZeroField) (N : Nat)
    (Phi : Fin N → Fin N → F.R) (normSq : Fin N → F.R) : Prop :=
  ∀ k l : Fin N, dotProd F N (Phi k) (Phi l) = F.mul (normSq k) (kronDelta F k l)

/-- Predicate: `Phi` satisfies exact Parseval completeness on `Fin N`. -/
def SatisfiesParseval (F : OrderedCharZeroField) (N : Nat)
    (Phi : Fin N → Fin N → F.R) (normSq : Fin N → F.R) : Prop :=
  ∀ v : Fin N → F.R,
    finSum F N (fun k => F.mul (F.inv (normSq k))
      (F.mul (dotProd F N v (Phi k)) (dotProd F N v (Phi k)))) = sqNorm F N v

/-- Exact Kronecker Product `Fourier ⊗ Walsh` Orthogonality Theorem:
    For ANY orthogonal basis `Phi` on `Fin N` and arbitrary hypercube dimension `d`,
    `<Phi_k ⊗ psi_S, Phi_l ⊗ psi_T> = (normSq_k * 2^d) * delta_{k,l} * delta_{S,T}`. -/
theorem kronecker_fourier_walsh_orthogonality (F : OrderedCharZeroField) (N d : Nat)
    (Phi : Fin N → Fin N → F.R) (normSq : Fin N → F.R)
    (horth : IsOrthogonalBasis F N Phi normSq)
    (k l : Fin N) (S T : Cube d) :
    kronInner F N d (kronMode F N d Phi k S) (kronMode F N d Phi l T) =
    F.mul (F.mul (normSq k) (F.pow (F.ofNat 2) d)) (F.mul (kronDelta F k l) (cubeDelta F d S T)) := by
  unfold kronInner kronMode
  have h1 :
      finSum F N (fun x => cubeSum F d (fun a =>
        F.mul (F.mul (Phi k x) (walshChar F d S a)) (F.mul (Phi l x) (walshChar F d T a)))) =
      finSum F N (fun x => F.mul (F.mul (Phi k x) (Phi l x))
        (cubeSum F d (fun a => F.mul (walshChar F d S a) (walshChar F d T a)))) := by
    apply finSum_congr
    intro x
    rw [← cubeSum_smul]
    apply cubeSum_congr
    intro a
    rw [F.mul_assoc (Phi k x) (walshChar F d S a),
        ← F.mul_assoc (walshChar F d S a) (Phi l x) (walshChar F d T a),
        F.mul_comm (walshChar F d S a) (Phi l x),
        F.mul_assoc (Phi l x) (walshChar F d S a) (walshChar F d T a),
        ← F.mul_assoc (Phi k x) (Phi l x)]
  rw [h1, finSum_smul_right, walshChar_orthogonality F d S T]
  have hdot : finSum F N (fun x => F.mul (Phi k x) (Phi l x)) = F.mul (normSq k) (kronDelta F k l) :=
    horth k l
  rw [hdot, F.mul_assoc (normSq k) (kronDelta F k l),
      ← F.mul_assoc (kronDelta F k l) (F.pow (F.ofNat 2) d) (cubeDelta F d S T),
      F.mul_comm (kronDelta F k l) (F.pow (F.ofNat 2) d),
      F.mul_assoc (F.pow (F.ofNat 2) d) (kronDelta F k l) (cubeDelta F d S T),
      ← F.mul_assoc (normSq k) (F.pow (F.ofNat 2) d)]

/-- Exact Kronecker Product `Fourier ⊗ Walsh` Parseval Identity:
    For ANY family `Phi` on `Fin N` satisfying `SatisfiesParseval F N Phi normSq`
    (as established with nonzero squared norms for `Fourier_4` by `fourier4_parseval`
    and `fourier4_normSq_ne_zero`), ANY `d`, and ANY 2D signal `f : Fin N → Cube d → F.R`:
      `sum_{k, S} (1 / (normSq_k * 2^d)) * <f, Phi_k ⊗ psi_S>^2 = <f, f>`. -/
theorem kronecker_fourier_walsh_parseval (F : OrderedCharZeroField) (N d : Nat)
    (Phi : Fin N → Fin N → F.R) (normSq : Fin N → F.R)
    (hparse : SatisfiesParseval F N Phi normSq)
    (f : Fin N → Cube d → F.R) :
    finSum F N (fun k => cubeSum F d (fun S =>
      F.mul (F.mul (F.inv (normSq k)) (F.inv (F.pow (F.ofNat 2) d)))
            (F.mul (kronInner F N d f (kronMode F N d Phi k S))
                   (kronInner F N d f (kronMode F N d Phi k S))))) =
    kronInner F N d f f := by
  have h2ne : F.pow (F.ofNat 2) d ≠ F.zero := F.pow_two_ne_zero d
  -- Rewrite `<f, Phi_k ⊗ psi_S>` as the Walsh transform of `g_k(a) = sum_x f(x, a) * Phi_k(x)`
  let gProj : Fin N → Cube d → F.R := fun k a => dotProd F N (fun x => f x a) (Phi k)
  have hinner_eq : ∀ (k : Fin N) (S : Cube d),
      kronInner F N d f (kronMode F N d Phi k S) = walshTransform F d (gProj k) S := by
    intro k S
    unfold kronInner kronMode walshTransform gProj dotProd
    rw [finSum_cubeSum_swap F N d]
    apply cubeSum_congr
    intro a
    rw [← finSum_smul_right]
    apply finSum_congr
    intro x
    rw [F.mul_assoc]
  have hstep1 :
      finSum F N (fun k => cubeSum F d (fun S =>
        F.mul (F.mul (F.inv (normSq k)) (F.inv (F.pow (F.ofNat 2) d)))
              (F.mul (kronInner F N d f (kronMode F N d Phi k S))
                     (kronInner F N d f (kronMode F N d Phi k S))))) =
      finSum F N (fun k => F.mul (F.inv (normSq k))
        (cubeSum F d (fun a => F.mul (gProj k a) (gProj k a)))) := by
    apply finSum_congr
    intro k
    have hc :
        cubeSum F d (fun S =>
          F.mul (F.mul (F.inv (normSq k)) (F.inv (F.pow (F.ofNat 2) d)))
                (F.mul (kronInner F N d f (kronMode F N d Phi k S))
                       (kronInner F N d f (kronMode F N d Phi k S)))) =
        F.mul (F.mul (F.inv (normSq k)) (F.inv (F.pow (F.ofNat 2) d)))
              (cubeSum F d (fun S => F.mul (walshTransform F d (gProj k) S) (walshTransform F d (gProj k) S))) := by
      rw [← cubeSum_smul]
      apply cubeSum_congr
      intro S
      rw [hinner_eq k S]
    rw [hc, walsh_parseval F d (gProj k),
        F.mul_assoc (F.inv (normSq k)) (F.inv (F.pow (F.ofNat 2) d)),
        ← F.mul_assoc (F.inv (F.pow (F.ofNat 2) d)) (F.pow (F.ofNat 2) d),
        F.inv_mul_cancel (F.pow (F.ofNat 2) d) h2ne, F.one_mul]
  rw [hstep1]
  have hstep2 :
      finSum F N (fun k => F.mul (F.inv (normSq k)) (cubeSum F d (fun a => F.mul (gProj k a) (gProj k a)))) =
      cubeSum F d (fun a => finSum F N (fun k => F.mul (F.inv (normSq k)) (F.mul (gProj k a) (gProj k a)))) := by
    have hsm :
        finSum F N (fun k => F.mul (F.inv (normSq k)) (cubeSum F d (fun a => F.mul (gProj k a) (gProj k a)))) =
        finSum F N (fun k => cubeSum F d (fun a => F.mul (F.inv (normSq k)) (F.mul (gProj k a) (gProj k a)))) :=
      finSum_congr F N _ _ (fun k => (cubeSum_smul F (F.inv (normSq k)) d _).symm)
    rw [hsm, finSum_cubeSum_swap F N d]
  rw [hstep2]
  have hstep3 :
      cubeSum F d (fun a => finSum F N (fun k => F.mul (F.inv (normSq k)) (F.mul (gProj k a) (gProj k a)))) =
      cubeSum F d (fun a => sqNorm F N (fun x => f x a)) := by
    apply cubeSum_congr
    intro a
    exact hparse (fun x => f x a)
  rw [hstep3]
  unfold kronInner sqNorm dotProd
  exact (finSum_cubeSum_swap F N d (fun x a => F.mul (f x a) (f x a))).symm

/-- Combined Seasonal × Binary-Attribute PMI Operator (Karkada et al., arXiv:2602.15029v3, Theorem 5):
    `M_PMI((x, a), (y, b)) = K_t(x, y) + K_attr(a, b) + A_0`. -/
def combinedPMIOp (F : OrderedCharZeroField) (N d : Nat)
    (Kt : Mat F N N) (beta : Fin d → F.R) (A0 : F.R)
    (x : Fin N) (a : Cube d) (y : Fin N) (b : Cube d) : F.R :=
  F.add (F.add (Kt x y) (kAttrOp F d beta a b)) A0

/-- Action of `combinedPMIOp` on a function `u : Fin N → Cube d → F.R`. -/
def applyCombinedPMI (F : OrderedCharZeroField) (N d : Nat)
    (Kt : Mat F N N) (beta : Fin d → F.R) (A0 : F.R)
    (u : Fin N → Cube d → F.R) (x : Fin N) (a : Cube d) : F.R :=
  finSum F N (fun y => cubeSum F d (fun b => F.mul (combinedPMIOp F N d Kt beta A0 x a y b) (u y b)))

/-- Exact Combined PMI Kronecker Eigenvector Diagonalization
    (Karkada et al., arXiv:2602.15029v3, Theorem 5):
    For ANY family `Phi` of eigenvectors of `Kt` with eigenvalues `lam`, DC mode `Phi_0 = 1`,
    and zero-mean non-DC modes `sum_y Phi_k(y) = 0` (`k ≠ 0`), EVERY Kronecker mode
    `Phi_k ⊗ psi_S` is an EXACT eigenvector of `M_PMI = K_t ⊗ J_attr + J_time ⊗ K_attr + A_0 J_time ⊗ J_attr`
    with exact closed-form eigenvalue.
    (Orthogonality and Parseval completeness establishing a full eigenbasis are proved
    separately in `kronecker_fourier_walsh_orthogonality`, `kronecker_fourier_walsh_parseval`,
    and combined in the instantiated theorem `fourier4_walsh_kronecker_thm5`.) -/
theorem combined_pmi_kronecker_eigenvector_diagonalization (F : OrderedCharZeroField) (N d : Nat)
    (hN : 0 < N)
    (Kt : Mat F N N) (Phi : Fin N → Fin N → F.R) (lam : Fin N → F.R)
    (beta : Fin d → F.R) (A0 : F.R)
    (heig : ∀ (k x : Fin N), finSum F N (fun y => F.mul (Kt x y) (Phi k y)) = F.mul (lam k) (Phi k x))
    (hdc : ∀ x : Fin N, Phi ⟨0, hN⟩ x = F.one)
    (hmean0 : ∀ k : Fin N, k ≠ ⟨0, hN⟩ → finSum F N (fun y => Phi k y) = F.zero)
    (k : Fin N) (S : Cube d) (x : Fin N) (a : Cube d) :
    applyCombinedPMI F N d Kt beta A0 (kronMode F N d Phi k S) x a =
    F.mul
      (F.add
        (F.add
          (F.mul (F.pow (F.ofNat 2) d) (F.mul (lam k) (cubeDelta F d S (cubeEmpty d))))
          (F.mul (F.ofNat N)
            (F.mul (F.pow (F.ofNat 2) d)
              (F.mul (kronDelta F k ⟨0, hN⟩)
                (finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r))))))))
        (F.mul (F.ofNat N)
          (F.mul (F.pow (F.ofNat 2) d)
            (F.mul A0 (F.mul (kronDelta F k ⟨0, hN⟩) (cubeDelta F d S (cubeEmpty d)))))))
      (kronMode F N d Phi k S x a) := by
  unfold applyCombinedPMI combinedPMIOp kronMode
  have hsum_Phi : finSum F N (fun y => Phi k y) = F.mul (F.ofNat N) (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x)) := by
    cases h0 : Nat.decEq k.val 0 with
    | isTrue he =>
      have hk0 : k = ⟨0, hN⟩ := Fin.ext he
      rw [hk0, kronDelta_self, hdc x, F.one_mul, F.mul_one]
      have hconst : finSum F N (fun y => Phi ⟨0, hN⟩ y) = finSum F N (fun _ => F.one) :=
        finSum_congr F N _ _ (fun y => hdc y)
      rw [hconst, finSum_const, F.mul_one]
    | isFalse hne =>
      have hk0 : k ≠ ⟨0, hN⟩ := fun he => hne (congrArg Fin.val he)
      rw [hmean0 k hk0, kronDelta_ne F k ⟨0, hN⟩ hk0, F.zero_mul, F.mul_zero]
  -- Split into the three Kronecker summands
  have hsplit :
      finSum F N (fun y => cubeSum F d (fun b =>
        F.mul (F.add (F.add (Kt x y) (kAttrOp F d beta a b)) A0) (F.mul (Phi k y) (walshChar F d S b)))) =
      F.add
        (F.add
          (finSum F N (fun y => cubeSum F d (fun b => F.mul (Kt x y) (F.mul (Phi k y) (walshChar F d S b)))))
          (finSum F N (fun y => cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (F.mul (Phi k y) (walshChar F d S b))))))
        (finSum F N (fun y => cubeSum F d (fun b => F.mul A0 (F.mul (Phi k y) (walshChar F d S b))))) := by
    rw [← finSum_add, ← finSum_add]
    apply finSum_congr
    intro y
    rw [← cubeSum_add, ← cubeSum_add]
    apply cubeSum_congr
    intro b
    rw [F.right_distrib, F.right_distrib]
  -- Term 1: K_t ⊗ J_attr
  have hT1 :
      finSum F N (fun y => cubeSum F d (fun b => F.mul (Kt x y) (F.mul (Phi k y) (walshChar F d S b)))) =
      F.mul (F.mul (F.pow (F.ofNat 2) d) (F.mul (lam k) (cubeDelta F d S (cubeEmpty d))))
            (F.mul (Phi k x) (walshChar F d S a)) := by
    have h1 :
        finSum F N (fun y => cubeSum F d (fun b => F.mul (Kt x y) (F.mul (Phi k y) (walshChar F d S b)))) =
        finSum F N (fun y => F.mul (F.mul (Kt x y) (Phi k y)) (cubeSum F d (fun b => walshChar F d S b))) := by
      apply finSum_congr
      intro y
      rw [← cubeSum_smul]
      exact cubeSum_congr F d _ _ (fun b => (F.mul_assoc (Kt x y) (Phi k y) (walshChar F d S b)).symm)
    rw [h1, finSum_smul_right, heig k x, jAttr_walsh_eigenvalue F d S a]
    rw [F.mul_assoc (lam k) (Phi k x),
        ← F.mul_assoc (Phi k x) (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d))) (walshChar F d S a),
        F.mul_comm (Phi k x) (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d))),
        F.mul_assoc (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d))) (Phi k x) (walshChar F d S a),
        ← F.mul_assoc (lam k),
        F.mul_comm (lam k) (F.mul (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d))),
        F.mul_assoc (F.pow (F.ofNat 2) d) (cubeDelta F d S (cubeEmpty d)) (lam k),
        F.mul_comm (cubeDelta F d S (cubeEmpty d)) (lam k)]
  -- Term 2: J_time ⊗ K_attr
  have hT2 :
      finSum F N (fun y => cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (F.mul (Phi k y) (walshChar F d S b)))) =
      F.mul
        (F.mul (F.ofNat N)
          (F.mul (F.pow (F.ofNat 2) d)
            (F.mul (kronDelta F k ⟨0, hN⟩)
              (finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r)))))))
        (F.mul (Phi k x) (walshChar F d S a)) := by
    have h1 :
        finSum F N (fun y => cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (F.mul (Phi k y) (walshChar F d S b)))) =
        finSum F N (fun y => F.mul (Phi k y) (cubeSum F d (fun b => F.mul (kAttrOp F d beta a b) (walshChar F d S b)))) := by
      apply finSum_congr
      intro y
      rw [← cubeSum_smul]
      apply cubeSum_congr
      intro b
      rw [← F.mul_assoc, F.mul_comm (kAttrOp F d beta a b) (Phi k y), F.mul_assoc]
    rw [h1, finSum_smul_right, hsum_Phi, kAttr_walsh_eigenvalue F d beta S a]
    let B : F.R := finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r)))
    change F.mul (F.mul (F.ofNat N) (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x)))
                 (F.mul (F.mul (F.pow (F.ofNat 2) d) B) (walshChar F d S a)) =
           F.mul (F.mul (F.ofNat N) (F.mul (F.pow (F.ofNat 2) d) (F.mul (kronDelta F k ⟨0, hN⟩) B)))
                 (F.mul (Phi k x) (walshChar F d S a))
    rw [F.mul_assoc (F.ofNat N) (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x)),
        F.mul_assoc (F.ofNat N) (F.mul (F.pow (F.ofNat 2) d) (F.mul (kronDelta F k ⟨0, hN⟩) B))]
    apply congrArg (fun u => F.mul (F.ofNat N) u)
    rw [F.mul_assoc (kronDelta F k ⟨0, hN⟩) (Phi k x),
        ← F.mul_assoc (Phi k x) (F.mul (F.pow (F.ofNat 2) d) B) (walshChar F d S a),
        F.mul_comm (Phi k x) (F.mul (F.pow (F.ofNat 2) d) B),
        F.mul_assoc (F.mul (F.pow (F.ofNat 2) d) B) (Phi k x) (walshChar F d S a),
        ← F.mul_assoc (kronDelta F k ⟨0, hN⟩),
        F.mul_comm (kronDelta F k ⟨0, hN⟩) (F.mul (F.pow (F.ofNat 2) d) B),
        F.mul_assoc (F.pow (F.ofNat 2) d) B (kronDelta F k ⟨0, hN⟩),
        F.mul_comm B (kronDelta F k ⟨0, hN⟩)]
  -- Term 3: A_0 * (J_time ⊗ J_attr)
  have hT3 :
      finSum F N (fun y => cubeSum F d (fun b => F.mul A0 (F.mul (Phi k y) (walshChar F d S b)))) =
      F.mul
        (F.mul (F.ofNat N)
          (F.mul (F.pow (F.ofNat 2) d)
            (F.mul A0 (F.mul (kronDelta F k ⟨0, hN⟩) (cubeDelta F d S (cubeEmpty d))))))
        (F.mul (Phi k x) (walshChar F d S a)) := by
    have h1 :
        finSum F N (fun y => cubeSum F d (fun b => F.mul A0 (F.mul (Phi k y) (walshChar F d S b)))) =
        finSum F N (fun y => F.mul (F.mul A0 (Phi k y)) (cubeSum F d (fun b => walshChar F d S b))) := by
      apply finSum_congr
      intro y
      rw [← cubeSum_smul]
      exact cubeSum_congr F d _ _ (fun b => (F.mul_assoc A0 (Phi k y) (walshChar F d S b)).symm)
    rw [h1, finSum_smul_right, finSum_smul, hsum_Phi, jAttr_walsh_eigenvalue F d S a]
    let C : F.R := cubeDelta F d S (cubeEmpty d)
    change F.mul (F.mul A0 (F.mul (F.ofNat N) (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x))))
                 (F.mul (F.mul (F.pow (F.ofNat 2) d) C) (walshChar F d S a)) =
           F.mul (F.mul (F.ofNat N) (F.mul (F.pow (F.ofNat 2) d) (F.mul A0 (F.mul (kronDelta F k ⟨0, hN⟩) C))))
                 (F.mul (Phi k x) (walshChar F d S a))
    rw [← F.mul_assoc A0 (F.ofNat N), F.mul_comm A0 (F.ofNat N), F.mul_assoc (F.ofNat N) A0,
        F.mul_assoc (F.ofNat N) (F.mul A0 (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x))),
        F.mul_assoc (F.ofNat N)]
    apply congrArg (fun u => F.mul (F.ofNat N) u)
    rw [F.mul_assoc A0 (F.mul (kronDelta F k ⟨0, hN⟩) (Phi k x)),
        F.mul_assoc (kronDelta F k ⟨0, hN⟩) (Phi k x),
        ← F.mul_assoc (Phi k x) (F.mul (F.pow (F.ofNat 2) d) C) (walshChar F d S a),
        F.mul_comm (Phi k x) (F.mul (F.pow (F.ofNat 2) d) C),
        F.mul_assoc (F.mul (F.pow (F.ofNat 2) d) C) (Phi k x) (walshChar F d S a),
        ← F.mul_assoc (kronDelta F k ⟨0, hN⟩),
        F.mul_comm (kronDelta F k ⟨0, hN⟩) (F.mul (F.pow (F.ofNat 2) d) C),
        F.mul_assoc (F.pow (F.ofNat 2) d) C (kronDelta F k ⟨0, hN⟩),
        F.mul_comm C (kronDelta F k ⟨0, hN⟩),
        ← F.mul_assoc A0 (F.mul (F.pow (F.ofNat 2) d) (F.mul (kronDelta F k ⟨0, hN⟩) C)),
        ← F.mul_assoc A0 (F.pow (F.ofNat 2) d),
        F.mul_comm A0 (F.pow (F.ofNat 2) d),
        F.mul_assoc (F.pow (F.ofNat 2) d) A0]
  rw [hsplit, hT1, hT2, hT3, ← F.right_distrib, ← F.right_distrib]

-- ==========================================================================
-- Part 4: Exact Integer/Rational `N = 4` Real Discrete Fourier Basis (`fourier4`)
--         & Concrete `Fourier_4 ⊗ Walsh_d` Parseval + Theorem 5 Instantiation
-- ==========================================================================

/-- Exact 4-point real Discrete Fourier basis (DC, cos, sin, Nyquist) over any ordered field:
    `phi_0 = [1, 1, 1, 1]`, `phi_1 = [1, 0, -1, 0]`, `phi_2 = [0, 1, 0, -1]`, `phi_3 = [1, -1, 1, -1]`. -/
def fourier4 (F : OrderedCharZeroField) : Fin 4 → Fin 4 → F.R
  | ⟨0, _⟩, _ => F.one
  | ⟨1, _⟩, ⟨0, _⟩ => F.one
  | ⟨1, _⟩, ⟨1, _⟩ => F.zero
  | ⟨1, _⟩, ⟨2, _⟩ => F.neg F.one
  | ⟨1, _⟩, ⟨3, _⟩ => F.zero
  | ⟨2, _⟩, ⟨0, _⟩ => F.zero
  | ⟨2, _⟩, ⟨1, _⟩ => F.one
  | ⟨2, _⟩, ⟨2, _⟩ => F.zero
  | ⟨2, _⟩, ⟨3, _⟩ => F.neg F.one
  | ⟨3, _⟩, ⟨0, _⟩ => F.one
  | ⟨3, _⟩, ⟨1, _⟩ => F.neg F.one
  | ⟨3, _⟩, ⟨2, _⟩ => F.one
  | ⟨3, _⟩, ⟨3, _⟩ => F.neg F.one

/-- Exact squared norms `[4, 2, 2, 4]` of `fourier4`. -/
def fourier4NormSq (F : OrderedCharZeroField) : Fin 4 → F.R
  | ⟨0, _⟩ => F.ofNat 4
  | ⟨1, _⟩ => F.ofNat 2
  | ⟨2, _⟩ => F.ofNat 2
  | ⟨3, _⟩ => F.ofNat 4

theorem finSum_four (F : OrderedCharZeroField) (f : Fin 4 → F.R) :
    finSum F 4 f =
    F.add (F.add (F.add (f ⟨0, by omega⟩) (f ⟨1, by omega⟩)) (f ⟨2, by omega⟩)) (f ⟨3, by omega⟩) := by
  change F.add (F.add (F.add (F.add F.zero (f ⟨0, by omega⟩)) (f ⟨1, by omega⟩))
                      (f ⟨2, by omega⟩)) (f ⟨3, by omega⟩) = _
  rw [F.zero_add]

theorem ofNat_four_eq (F : OrderedCharZeroField) :
    F.ofNat 4 = F.add (F.add (F.add F.one F.one) F.one) F.one := by
  change F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one = _
  rw [F.zero_add]

theorem ofNat_two_eq (F : OrderedCharZeroField) :
    F.ofNat 2 = F.add F.one F.one := by
  change F.add (F.add F.zero F.one) F.one = _
  rw [F.zero_add]

theorem fourier4_normSq_ne_zero (F : OrderedCharZeroField) (k : Fin 4) :
    fourier4NormSq F k ≠ F.zero := by
  match k with
  | ⟨0, _⟩ => exact F.ofNat_ne_zero 3
  | ⟨1, _⟩ => exact F.ofNat_ne_zero 1
  | ⟨2, _⟩ => exact F.ofNat_ne_zero 1
  | ⟨3, _⟩ => exact F.ofNat_ne_zero 3

/-- Exact Pairwise Orthogonality of `fourier4` over ANY `OrderedCharZeroField`. -/
theorem fourier4_orthogonal (F : OrderedCharZeroField) :
    IsOrthogonalBasis F 4 (fourier4 F) (fourier4NormSq F) := by
  intro k l
  unfold dotProd
  rw [finSum_four]
  have hneg1sq : F.mul (F.neg F.one) (F.neg F.one) = F.one := by
    rw [F.neg_mul, F.mul_neg, F.neg_neg, F.one_mul]
  have h1m1 : F.mul F.one (F.neg F.one) = F.neg F.one := F.one_mul (F.neg F.one)
  have hm11 : F.mul (F.neg F.one) F.one = F.neg F.one := F.mul_one (F.neg F.one)
  match k, l with
  | ⟨0, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul F.one F.one) =
      F.mul (F.ofNat 4) (kronDelta F ⟨0, by omega⟩ ⟨0, by omega⟩)
    rw [F.one_mul, kronDelta_self, F.mul_one, ofNat_four_eq]
  | ⟨0, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.one F.zero)) (F.mul F.one (F.neg F.one))) (F.mul F.one F.zero) =
      F.mul (F.ofNat 4) (kronDelta F ⟨0, by omega⟩ ⟨1, by omega⟩)
    rw [F.one_mul, F.mul_zero, h1m1, F.add_zero, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; exact Nat.zero_ne_one (congrArg Fin.val h)), F.mul_zero]
  | ⟨0, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.zero) (F.mul F.one F.one)) (F.mul F.one F.zero)) (F.mul F.one (F.neg F.one)) =
      F.mul (F.ofNat 4) (kronDelta F ⟨0, by omega⟩ ⟨2, by omega⟩)
    rw [F.mul_zero, F.one_mul, h1m1, F.zero_add, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 0 = 2 at hv; omega), F.mul_zero]
  | ⟨0, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.one (F.neg F.one))) (F.mul F.one F.one)) (F.mul F.one (F.neg F.one)) =
      F.mul (F.ofNat 4) (kronDelta F ⟨0, by omega⟩ ⟨3, by omega⟩)
    rw [F.one_mul, h1m1, F.add_neg, F.zero_add, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 0 = 3 at hv; omega), F.mul_zero]
  | ⟨1, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.zero F.one)) (F.mul (F.neg F.one) F.one)) (F.mul F.zero F.one) =
      F.mul (F.ofNat 2) (kronDelta F ⟨1, by omega⟩ ⟨0, by omega⟩)
    rw [F.one_mul, F.zero_mul, hm11, F.add_zero, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 1 = 0 at hv; omega), F.mul_zero]
  | ⟨1, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.zero F.zero)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.zero F.zero) =
      F.mul (F.ofNat 2) (kronDelta F ⟨1, by omega⟩ ⟨1, by omega⟩)
    rw [F.one_mul, F.zero_mul, hneg1sq, F.add_zero, F.add_zero, kronDelta_self, F.mul_one, ofNat_two_eq]
  | ⟨1, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.zero) (F.mul F.zero F.one)) (F.mul (F.neg F.one) F.zero)) (F.mul F.zero (F.neg F.one)) =
      F.mul (F.ofNat 2) (kronDelta F ⟨1, by omega⟩ ⟨2, by omega⟩)
    rw [F.mul_zero, F.zero_mul, F.mul_zero, F.zero_mul, F.zero_add, F.zero_add, F.zero_add,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 1 = 2 at hv; omega), F.mul_zero]
  | ⟨1, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul F.zero (F.neg F.one))) (F.mul (F.neg F.one) F.one)) (F.mul F.zero (F.neg F.one)) =
      F.mul (F.ofNat 2) (kronDelta F ⟨1, by omega⟩ ⟨3, by omega⟩)
    rw [F.one_mul, F.zero_mul, hm11, F.add_zero, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 1 = 3 at hv; omega), F.mul_zero]
  | ⟨2, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul F.zero F.one) (F.mul F.one F.one)) (F.mul F.zero F.one)) (F.mul (F.neg F.one) F.one) =
      F.mul (F.ofNat 2) (kronDelta F ⟨2, by omega⟩ ⟨0, by omega⟩)
    rw [F.one_mul, F.zero_mul, hm11, F.zero_add, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 2 = 0 at hv; omega), F.mul_zero]
  | ⟨2, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul F.zero F.one) (F.mul F.one F.zero)) (F.mul F.zero (F.neg F.one))) (F.mul (F.neg F.one) F.zero) =
      F.mul (F.ofNat 2) (kronDelta F ⟨2, by omega⟩ ⟨1, by omega⟩)
    rw [F.zero_mul, F.mul_zero, F.zero_mul, F.mul_zero, F.zero_add, F.zero_add, F.zero_add,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 2 = 1 at hv; omega), F.mul_zero]
  | ⟨2, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul F.zero F.zero) (F.mul F.one F.one)) (F.mul F.zero F.zero)) (F.mul (F.neg F.one) (F.neg F.one)) =
      F.mul (F.ofNat 2) (kronDelta F ⟨2, by omega⟩ ⟨2, by omega⟩)
    rw [F.zero_mul, F.one_mul, hneg1sq, F.zero_add, F.add_zero, kronDelta_self, F.mul_one, ofNat_two_eq]
  | ⟨2, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul F.zero F.one) (F.mul F.one (F.neg F.one))) (F.mul F.zero F.one)) (F.mul (F.neg F.one) (F.neg F.one)) =
      F.mul (F.ofNat 2) (kronDelta F ⟨2, by omega⟩ ⟨3, by omega⟩)
    rw [F.zero_mul, h1m1, hneg1sq, F.zero_add, F.add_zero, F.neg_add,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 2 = 3 at hv; omega), F.mul_zero]
  | ⟨3, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul (F.neg F.one) F.one)) (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one) =
      F.mul (F.ofNat 4) (kronDelta F ⟨3, by omega⟩ ⟨0, by omega⟩)
    rw [F.one_mul, hm11, F.add_neg, F.zero_add, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 3 = 0 at hv; omega), F.mul_zero]
  | ⟨3, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul (F.neg F.one) F.zero)) (F.mul F.one (F.neg F.one))) (F.mul (F.neg F.one) F.zero) =
      F.mul (F.ofNat 4) (kronDelta F ⟨3, by omega⟩ ⟨1, by omega⟩)
    rw [F.one_mul, F.mul_zero, h1m1, F.add_zero, F.add_zero, F.add_neg,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 3 = 1 at hv; omega), F.mul_zero]
  | ⟨3, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.zero) (F.mul (F.neg F.one) F.one)) (F.mul F.one F.zero)) (F.mul (F.neg F.one) (F.neg F.one)) =
      F.mul (F.ofNat 4) (kronDelta F ⟨3, by omega⟩ ⟨2, by omega⟩)
    rw [F.mul_zero, hm11, hneg1sq, F.zero_add, F.add_zero, F.neg_add,
        kronDelta_ne F _ _ (by intro h; have hv := congrArg Fin.val h; change 3 = 2 at hv; omega), F.mul_zero]
  | ⟨3, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul F.one F.one) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one)) =
      F.mul (F.ofNat 4) (kronDelta F ⟨3, by omega⟩ ⟨3, by omega⟩)
    rw [F.one_mul, hneg1sq, kronDelta_self, F.mul_one, ofNat_four_eq]

/-- Exact Integer Parseval Identity for 4-Point Real DFT (denominator-free over `Int`):
    `(v0+v1+v2+v3)^2 + 2*(v0-v2)^2 + 2*(v1-v3)^2 + (v0-v1+v2-v3)^2 = 4*(v0^2+v1^2+v2^2+v3^2)`. -/
theorem fourier4_parseval_int (v0 v1 v2 v3 : Int) :
    (v0 + v1 + v2 + v3) * (v0 + v1 + v2 + v3) +
    2 * ((v0 - v2) * (v0 - v2)) +
    2 * ((v1 - v3) * (v1 - v3)) +
    (v0 - v1 + v2 - v3) * (v0 - v1 + v2 - v3) =
    4 * (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) := by
  have h1 : (v0 + v1 + v2 + v3) * (v0 + v1 + v2 + v3) +
      (v0 - v1 + v2 - v3) * (v0 - v1 + v2 - v3) =
      2 * ((v0 + v2) * (v0 + v2) + (v1 + v3) * (v1 + v3)) := by
    have ha : v0 + v1 + v2 + v3 = (v0 + v2) + (v1 + v3) := by omega
    have hb : v0 - v1 + v2 - v3 = (v0 + v2) - (v1 + v3) := by omega
    rw [ha, hb]
    have hpar : ∀ A B : Int, (A + B) * (A + B) + (A - B) * (A - B) = 2 * (A * A + B * B) := by
      intro A B
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub,
          Int.mul_comm B A]
      omega
    exact hpar (v0 + v2) (v1 + v3)
  have hpar2 : ∀ A B : Int, (A + B) * (A + B) + (A - B) * (A - B) = 2 * (A * A + B * B) := by
    intro A B
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub,
        Int.mul_comm B A]
    omega
  have h02 := hpar2 v0 v2
  have h13 := hpar2 v1 v3
  omega

/-- Exact Field Parseval Completeness of `fourier4` over ANY `OrderedCharZeroField`. -/
theorem fourier4_parseval (F : OrderedCharZeroField) :
    SatisfiesParseval F 4 (fourier4 F) (fourier4NormSq F) := by
  intro v
  have hpar : ∀ A B : F.R,
      F.add (F.mul (F.add A B) (F.add A B)) (F.mul (F.sub A B) (F.sub A B)) =
      F.mul (F.ofNat 2) (F.add (F.mul A A) (F.mul B B)) := by
    intro A B
    unfold OrderedCharZeroField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib,
        F.left_distrib, F.right_distrib, F.right_distrib,
        F.mul_neg, F.neg_mul, F.mul_neg, F.neg_mul, F.neg_neg, F.mul_comm B A]
    have hpair : ∀ x1 x2 y1 y2 : F.R,
        F.add (F.add x1 y1) (F.add x2 y2) = F.add (F.add x1 x2) (F.add y1 y2) := by
      intro x1 x2 y1 y2
      rw [F.add_assoc x1 y1 (F.add x2 y2), ← F.add_assoc y1 x2 y2, F.add_comm y1 x2,
          F.add_assoc x2 y1 y2, ← F.add_assoc x1 x2]
    rw [hpair, hpair (F.mul A A) (F.mul A A) (F.mul A B) (F.neg (F.mul A B)),
        hpair (F.mul A B) (F.neg (F.mul A B)) (F.mul B B) (F.mul B B),
        F.add_neg, F.add_zero, F.zero_add, ← F.two_mul, ← F.two_mul, ← F.left_distrib]
  let v0 : F.R := v ⟨0, by omega⟩
  let v1 : F.R := v ⟨1, by omega⟩
  let v2 : F.R := v ⟨2, by omega⟩
  let v3 : F.R := v ⟨3, by omega⟩
  have hdot0 : dotProd F 4 v (fourier4 F ⟨0, by omega⟩) = F.add (F.add v0 v2) (F.add v1 v3) := by
    unfold dotProd
    rw [finSum_four]
    change F.add (F.add (F.add (F.mul v0 F.one) (F.mul v1 F.one)) (F.mul v2 F.one)) (F.mul v3 F.one) = _
    rw [F.mul_one, F.mul_one, F.mul_one, F.mul_one]
    rw [F.add_assoc (F.add v0 v1) v2 v3, F.add_assoc v0 v1 (F.add v2 v3),
        ← F.add_assoc v1 v2 v3, F.add_comm v1 v2, F.add_assoc v2 v1 v3, ← F.add_assoc v0 v2]
  have hdot1 : dotProd F 4 v (fourier4 F ⟨1, by omega⟩) = F.sub v0 v2 := by
    unfold dotProd
    rw [finSum_four]
    change F.add (F.add (F.add (F.mul v0 F.one) (F.mul v1 F.zero)) (F.mul v2 (F.neg F.one))) (F.mul v3 F.zero) = _
    rw [F.mul_one, F.mul_zero, F.mul_zero, F.mul_neg, F.mul_one, F.add_zero, F.add_zero]
    rfl
  have hdot2 : dotProd F 4 v (fourier4 F ⟨2, by omega⟩) = F.sub v1 v3 := by
    unfold dotProd
    rw [finSum_four]
    change F.add (F.add (F.add (F.mul v0 F.zero) (F.mul v1 F.one)) (F.mul v2 F.zero)) (F.mul v3 (F.neg F.one)) = _
    rw [F.mul_zero, F.mul_zero, F.mul_one, F.mul_neg, F.mul_one, F.zero_add, F.add_zero]
    rfl
  have hdot3 : dotProd F 4 v (fourier4 F ⟨3, by omega⟩) = F.sub (F.add v0 v2) (F.add v1 v3) := by
    unfold dotProd
    rw [finSum_four]
    change F.add (F.add (F.add (F.mul v0 F.one) (F.mul v1 (F.neg F.one))) (F.mul v2 F.one)) (F.mul v3 (F.neg F.one)) = _
    rw [F.mul_one, F.mul_one, F.mul_neg, F.mul_neg, F.mul_one, F.mul_one]
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.add_assoc (F.add v0 (F.neg v1)) v2 (F.neg v3),
        F.add_assoc v0 (F.neg v1) (F.add v2 (F.neg v3)),
        ← F.add_assoc (F.neg v1) v2 (F.neg v3), F.add_comm (F.neg v1) v2,
        F.add_assoc v2 (F.neg v1) (F.neg v3), ← F.add_assoc v0 v2]
  have h4eq : F.ofNat 4 = F.mul (F.ofNat 2) (F.ofNat 2) := by
    rw [F.two_mul, ofNat_two_eq, ofNat_four_eq, F.add_assoc]
  have hinv4_2 : F.mul (F.inv (F.ofNat 4)) (F.ofNat 2) = F.inv (F.ofNat 2) := by
    have h4ne : F.ofNat 4 ≠ F.zero := F.ofNat_ne_zero 3
    have h2ne : F.ofNat 2 ≠ F.zero := F.ofNat_ne_zero 1
    have hmul : F.mul (F.ofNat 4) (F.mul (F.inv (F.ofNat 4)) (F.ofNat 2)) =
                F.mul (F.ofNat 4) (F.inv (F.ofNat 2)) := by
      rw [← F.mul_assoc, F.mul_inv_cancel (F.ofNat 4) h4ne, F.one_mul,
          h4eq, F.mul_assoc, F.mul_inv_cancel (F.ofNat 2) h2ne, F.mul_one]
    have hcancel := congrArg (fun u => F.mul (F.inv (F.ofNat 4)) u) hmul
    rw [← F.mul_assoc, F.inv_mul_cancel (F.ofNat 4) h4ne, F.one_mul,
        ← F.mul_assoc, F.inv_mul_cancel (F.ofNat 4) h4ne, F.one_mul] at hcancel
    exact hcancel
  have h2ne : F.ofNat 2 ≠ F.zero := F.ofNat_ne_zero 1
  rw [finSum_four]
  have hsq : sqNorm F 4 v = F.add (F.add (F.add (F.mul v0 v0) (F.mul v1 v1)) (F.mul v2 v2)) (F.mul v3 v3) := by
    unfold sqNorm dotProd
    rw [finSum_four]
  rw [hsq]
  change F.add
    (F.add
      (F.add (F.mul (F.inv (F.ofNat 4)) (F.mul (dotProd F 4 v (fourier4 F ⟨0, by omega⟩)) (dotProd F 4 v (fourier4 F ⟨0, by omega⟩))))
             (F.mul (F.inv (F.ofNat 2)) (F.mul (dotProd F 4 v (fourier4 F ⟨1, by omega⟩)) (dotProd F 4 v (fourier4 F ⟨1, by omega⟩)))))
      (F.mul (F.inv (F.ofNat 2)) (F.mul (dotProd F 4 v (fourier4 F ⟨2, by omega⟩)) (dotProd F 4 v (fourier4 F ⟨2, by omega⟩)))))
    (F.mul (F.inv (F.ofNat 4)) (F.mul (dotProd F 4 v (fourier4 F ⟨3, by omega⟩)) (dotProd F 4 v (fourier4 F ⟨3, by omega⟩)))) =
    F.add (F.add (F.add (F.mul v0 v0) (F.mul v1 v1)) (F.mul v2 v2)) (F.mul v3 v3)
  rw [hdot0, hdot1, hdot2, hdot3]
  -- Group (k=0, k=3) together and (k=1, k=2) together
  have hgrp : ∀ t0 t1 t2 t3 : F.R,
      F.add (F.add (F.add t0 t1) t2) t3 = F.add (F.add t0 t3) (F.add t1 t2) := by
    intro t0 t1 t2 t3
    rw [F.add_assoc t0 t1 t2, F.add_assoc t0 (F.add t1 t2) t3,
        F.add_comm (F.add t1 t2) t3, ← F.add_assoc t0 t3 (F.add t1 t2)]
  rw [hgrp, ← F.left_distrib (F.inv (F.ofNat 4)), hpar (F.add v0 v2) (F.add v1 v3),
      ← F.mul_assoc, hinv4_2, ← F.left_distrib (F.inv (F.ofNat 2)),
      ← F.left_distrib (F.inv (F.ofNat 2))]
  have hsum4 :
      F.add (F.add (F.mul (F.add v0 v2) (F.add v0 v2)) (F.mul (F.add v1 v3) (F.add v1 v3)))
            (F.add (F.mul (F.sub v0 v2) (F.sub v0 v2)) (F.mul (F.sub v1 v3) (F.sub v1 v3))) =
      F.mul (F.ofNat 2) (F.add (F.add (F.mul v0 v0) (F.mul v2 v2)) (F.add (F.mul v1 v1) (F.mul v3 v3))) := by
    have hpair : ∀ x1 x2 y1 y2 : F.R,
        F.add (F.add x1 y1) (F.add x2 y2) = F.add (F.add x1 x2) (F.add y1 y2) := by
      intro x1 x2 y1 y2
      rw [F.add_assoc x1 y1 (F.add x2 y2), ← F.add_assoc y1 x2 y2, F.add_comm y1 x2,
          F.add_assoc x2 y1 y2, ← F.add_assoc x1 x2]
    rw [hpair, hpar v0 v2, hpar v1 v3, ← F.left_distrib]
  rw [hsum4, ← F.mul_assoc, F.inv_mul_cancel (F.ofNat 2) h2ne, F.one_mul]
  rw [F.add_assoc (F.mul v0 v0) (F.mul v2 v2), ← F.add_assoc (F.mul v2 v2) (F.mul v1 v1),
      F.add_comm (F.mul v2 v2) (F.mul v1 v1), F.add_assoc (F.mul v1 v1) (F.mul v2 v2),
      ← F.add_assoc (F.mul v0 v0) (F.mul v1 v1), ← F.add_assoc]

/-- Symmetric 4-season circulant kernel `K_t = circ(a, b, c, b)`. -/
def circ4 (F : OrderedCharZeroField) (a b c : F.R) : Mat F 4 4
  | ⟨0, _⟩, ⟨0, _⟩ => a
  | ⟨0, _⟩, ⟨1, _⟩ => b
  | ⟨0, _⟩, ⟨2, _⟩ => c
  | ⟨0, _⟩, ⟨3, _⟩ => b
  | ⟨1, _⟩, ⟨0, _⟩ => b
  | ⟨1, _⟩, ⟨1, _⟩ => a
  | ⟨1, _⟩, ⟨2, _⟩ => b
  | ⟨1, _⟩, ⟨3, _⟩ => c
  | ⟨2, _⟩, ⟨0, _⟩ => c
  | ⟨2, _⟩, ⟨1, _⟩ => b
  | ⟨2, _⟩, ⟨2, _⟩ => a
  | ⟨2, _⟩, ⟨3, _⟩ => b
  | ⟨3, _⟩, ⟨0, _⟩ => b
  | ⟨3, _⟩, ⟨1, _⟩ => c
  | ⟨3, _⟩, ⟨2, _⟩ => b
  | ⟨3, _⟩, ⟨3, _⟩ => a

/-- Exact eigenvalues `[a + 2b + c, a - c, a - c, a - 2b + c]` of `circ4(a, b, c)`. -/
def circ4Eig (F : OrderedCharZeroField) (a b c : F.R) : Fin 4 → F.R
  | ⟨0, _⟩ => F.add (F.add a (F.add b b)) c
  | ⟨1, _⟩ => F.sub a c
  | ⟨2, _⟩ => F.sub a c
  | ⟨3, _⟩ => F.add (F.sub a (F.add b b)) c

theorem circ4_fourier4_eigenbasis (F : OrderedCharZeroField) (a b c : F.R)
    (k x : Fin 4) :
    finSum F 4 (fun y => F.mul (circ4 F a b c x y) (fourier4 F k y)) =
    F.mul (circ4Eig F a b c k) (fourier4 F k x) := by
  rw [finSum_four]
  have hm1 : ∀ u : F.R, F.mul u (F.neg F.one) = F.neg u := fun u => by rw [F.mul_neg, F.mul_one]
  match k, x with
  | ⟨0, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul a F.one) (F.mul b F.one)) (F.mul c F.one)) (F.mul b F.one) =
      F.mul (F.add (F.add a (F.add b b)) c) F.one
    rw [F.mul_one, F.mul_one, F.mul_one, F.mul_one,
        F.add_assoc (F.add a b) c b, F.add_comm c b, ← F.add_assoc (F.add a b) b c, F.add_assoc a b b]
  | ⟨0, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul a F.one)) (F.mul b F.one)) (F.mul c F.one) =
      F.mul (F.add (F.add a (F.add b b)) c) F.one
    rw [F.mul_one, F.mul_one, F.mul_one, F.mul_one,
        F.add_comm b a, F.add_assoc a b b]
  | ⟨0, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul c F.one) (F.mul b F.one)) (F.mul a F.one)) (F.mul b F.one) =
      F.mul (F.add (F.add a (F.add b b)) c) F.one
    rw [F.mul_one, F.mul_one, F.mul_one, F.mul_one,
        F.add_assoc (F.add c b) a b, F.add_comm (F.add c b) (F.add a b),
        F.add_assoc a b (F.add c b), F.add_comm c b, ← F.add_assoc b b c, ← F.add_assoc a (F.add b b) c]
  | ⟨0, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul c F.one)) (F.mul b F.one)) (F.mul a F.one) =
      F.mul (F.add (F.add a (F.add b b)) c) F.one
    rw [F.mul_one, F.mul_one, F.mul_one, F.mul_one,
        F.add_assoc b c b, F.add_comm c b, ← F.add_assoc b b c,
        F.add_comm (F.add (F.add b b) c) a, ← F.add_assoc a (F.add b b) c]
  | ⟨1, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul a F.one) (F.mul b F.zero)) (F.mul c (F.neg F.one))) (F.mul b F.zero) =
      F.mul (F.sub a c) F.one
    rw [F.mul_one, F.mul_zero, hm1 c, F.add_zero, F.add_zero, F.mul_one]; rfl
  | ⟨1, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul a F.zero)) (F.mul b (F.neg F.one))) (F.mul c F.zero) =
      F.mul (F.sub a c) F.zero
    rw [F.mul_one, F.mul_zero, F.mul_zero, hm1 b, F.add_zero, F.add_zero, F.add_neg, F.mul_zero]
  | ⟨1, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul c F.one) (F.mul b F.zero)) (F.mul a (F.neg F.one))) (F.mul b F.zero) =
      F.mul (F.sub a c) (F.neg F.one)
    rw [F.mul_one, F.mul_zero, hm1 a, F.add_zero, F.add_zero, hm1 (F.sub a c), F.neg_sub]; rfl
  | ⟨1, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul c F.zero)) (F.mul b (F.neg F.one))) (F.mul a F.zero) =
      F.mul (F.sub a c) F.zero
    rw [F.mul_one, F.mul_zero, F.mul_zero, hm1 b, F.add_zero, F.add_zero, F.add_neg, F.mul_zero]
  | ⟨2, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul a F.zero) (F.mul b F.one)) (F.mul c F.zero)) (F.mul b (F.neg F.one)) =
      F.mul (F.sub a c) F.zero
    rw [F.mul_zero, F.mul_zero, F.mul_one, hm1 b, F.zero_add, F.add_zero, F.add_neg, F.mul_zero]
  | ⟨2, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.zero) (F.mul a F.one)) (F.mul b F.zero)) (F.mul c (F.neg F.one)) =
      F.mul (F.sub a c) F.one
    rw [F.mul_zero, F.mul_one, hm1 c, F.zero_add, F.add_zero, F.mul_one]; rfl
  | ⟨2, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul c F.zero) (F.mul b F.one)) (F.mul a F.zero)) (F.mul b (F.neg F.one)) =
      F.mul (F.sub a c) F.zero
    rw [F.mul_zero, F.mul_zero, F.mul_one, hm1 b, F.zero_add, F.add_zero, F.add_neg, F.mul_zero]
  | ⟨2, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.zero) (F.mul c F.one)) (F.mul b F.zero)) (F.mul a (F.neg F.one)) =
      F.mul (F.sub a c) (F.neg F.one)
    rw [F.mul_zero, F.mul_one, hm1 a, F.zero_add, F.add_zero, hm1 (F.sub a c), F.neg_sub]; rfl
  | ⟨3, _⟩, ⟨0, _⟩ =>
    change F.add (F.add (F.add (F.mul a F.one) (F.mul b (F.neg F.one))) (F.mul c F.one)) (F.mul b (F.neg F.one)) =
      F.mul (F.add (F.sub a (F.add b b)) c) F.one
    rw [F.mul_one, hm1 b, F.mul_one, F.mul_one]
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.add_assoc (F.add a (F.neg b)) c (F.neg b), F.add_comm c (F.neg b),
        ← F.add_assoc (F.add a (F.neg b)) (F.neg b) c, F.add_assoc a (F.neg b) (F.neg b)]
  | ⟨3, _⟩, ⟨1, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul a (F.neg F.one))) (F.mul b F.one)) (F.mul c (F.neg F.one)) =
      F.mul (F.add (F.sub a (F.add b b)) c) (F.neg F.one)
    rw [F.mul_one, hm1 a, hm1 c, hm1]
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.neg_add_distrib, F.neg_neg,
        F.add_comm b (F.neg a), F.add_assoc (F.neg a) b b]
  | ⟨3, _⟩, ⟨2, _⟩ =>
    change F.add (F.add (F.add (F.mul c F.one) (F.mul b (F.neg F.one))) (F.mul a F.one)) (F.mul b (F.neg F.one)) =
      F.mul (F.add (F.sub a (F.add b b)) c) F.one
    rw [F.mul_one, hm1 b, F.mul_one, F.mul_one]
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.add_assoc (F.add c (F.neg b)) a (F.neg b),
        F.add_comm (F.add c (F.neg b)) (F.add a (F.neg b)),
        F.add_assoc a (F.neg b) (F.add c (F.neg b)), F.add_comm c (F.neg b),
        ← F.add_assoc (F.neg b) (F.neg b) c, ← F.add_assoc a (F.add (F.neg b) (F.neg b)) c]
  | ⟨3, _⟩, ⟨3, _⟩ =>
    change F.add (F.add (F.add (F.mul b F.one) (F.mul c (F.neg F.one))) (F.mul b F.one)) (F.mul a (F.neg F.one)) =
      F.mul (F.add (F.sub a (F.add b b)) c) (F.neg F.one)
    rw [F.mul_one, hm1 c, hm1 a, hm1]
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.neg_add_distrib, F.neg_neg,
        F.add_assoc b (F.neg c) b, F.add_comm (F.neg c) b, ← F.add_assoc b b (F.neg c),
        F.add_comm (F.add (F.add b b) (F.neg c)) (F.neg a), ← F.add_assoc (F.neg a) (F.add b b) (F.neg c)]

/-- Complete Instantiated Theorem (Karkada et al., arXiv:2602.15029v3, Theorem 5 over `Fourier_4 ⊗ Walsh_d`):
    Simultaneously proves for ANY `OrderedCharZeroField F`, ANY hypercube dimension `d`,
    ANY symmetric 4-season kernel `circ4(a, b, c)`, ANY binary-attribute strengths `beta`,
    ANY offset `A0`, and ANY 2D signal `f : Fin 4 → Cube d → F.R`:
      (1) Exact Kronecker `Fourier_4 ⊗ Walsh_d` pairwise orthogonality;
      (2) Exact Kronecker `Fourier_4 ⊗ Walsh_d` Parseval identity (establishing full eigenbasis completeness);
      (3) Exact closed-form diagonalization of the combined PMI operator. -/
theorem fourier4_walsh_kronecker_thm5 (F : OrderedCharZeroField) (d : Nat)
    (a b c : F.R) (beta : Fin d → F.R) (A0 : F.R) (f : Fin 4 → Cube d → F.R) :
    (∀ k l S T,
      kronInner F 4 d (kronMode F 4 d (fourier4 F) k S) (kronMode F 4 d (fourier4 F) l T) =
      F.mul (F.mul (fourier4NormSq F k) (F.pow (F.ofNat 2) d))
            (F.mul (kronDelta F k l) (cubeDelta F d S T))) ∧
    (finSum F 4 (fun k => cubeSum F d (fun S =>
      F.mul (F.mul (F.inv (fourier4NormSq F k)) (F.inv (F.pow (F.ofNat 2) d)))
            (F.mul (kronInner F 4 d f (kronMode F 4 d (fourier4 F) k S))
                   (kronInner F 4 d f (kronMode F 4 d (fourier4 F) k S))))) =
      kronInner F 4 d f f) ∧
    (∀ k S x u,
      applyCombinedPMI F 4 d (circ4 F a b c) beta A0 (kronMode F 4 d (fourier4 F) k S) x u =
      F.mul
        (F.add
          (F.add
            (F.mul (F.pow (F.ofNat 2) d) (F.mul (circ4Eig F a b c k) (cubeDelta F d S (cubeEmpty d))))
            (F.mul (F.ofNat 4)
              (F.mul (F.pow (F.ofNat 2) d)
                (F.mul (kronDelta F k ⟨0, by omega⟩)
                  (finSum F d (fun r => F.mul (beta r) (cubeDelta F d S (cubeSingleton d r))))))))
          (F.mul (F.ofNat 4)
            (F.mul (F.pow (F.ofNat 2) d)
              (F.mul A0 (F.mul (kronDelta F k ⟨0, by omega⟩) (cubeDelta F d S (cubeEmpty d)))))))
        (kronMode F 4 d (fourier4 F) k S x u)) := by
  have hmean0 : ∀ k : Fin 4, k ≠ ⟨0, by omega⟩ → finSum F 4 (fun y => fourier4 F k y) = F.zero := by
    intro k hk
    rw [finSum_four]
    match k with
    | ⟨0, _⟩ => exact False.elim (hk rfl)
    | ⟨1, _⟩ =>
      change F.add (F.add (F.add F.one F.zero) (F.neg F.one)) F.zero = F.zero
      rw [F.add_zero, F.add_zero, F.add_neg]
    | ⟨2, _⟩ =>
      change F.add (F.add (F.add F.zero F.one) F.zero) (F.neg F.one) = F.zero
      rw [F.zero_add, F.add_zero, F.add_neg]
    | ⟨3, _⟩ =>
      change F.add (F.add (F.add F.one (F.neg F.one)) F.one) (F.neg F.one) = F.zero
      rw [F.add_neg, F.zero_add, F.add_neg]
  refine ⟨?_, ?_, ?_⟩
  · intro k l S T
    exact kronecker_fourier_walsh_orthogonality F 4 d (fourier4 F) (fourier4NormSq F)
      (fourier4_orthogonal F) k l S T
  · exact kronecker_fourier_walsh_parseval F 4 d (fourier4 F) (fourier4NormSq F)
      (fourier4_parseval F) f
  · intro k S x u
    exact combined_pmi_kronecker_eigenvector_diagonalization F 4 d (by omega)
      (circ4 F a b c) (fourier4 F) (circ4Eig F a b c) beta A0
      (circ4_fourier4_eigenbasis F a b c) (fun _ => rfl) hmean0 k S x u

end GLGaugeTheory
