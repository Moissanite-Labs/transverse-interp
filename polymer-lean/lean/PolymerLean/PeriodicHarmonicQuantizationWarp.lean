-- SPDX-License-Identifier: Apache-2.0
-- PolymerLean Module 4: Exact Periodic P=2/4/8 Harmonic Bases (F and F[sqrt(2)]),
-- Parseval Identities, Block-H4 & Sylvester H_16 Orthogonal Invariance,
-- Cauchy-Schwarz Quantization DFT Perturbation Bounds, Dyadic Grid Preservation
-- vs. Non-Aligned Cross-Harmonic Leakage (P=8 -> P=4/2), and Outlier Group
-- Variance Amplification.
import PolymerLean.FieldQ

namespace PolymerLean

/-- Constructive `if-then-else` reduction helpers avoiding deprecated `if_pos`/`if_neg`. -/
theorem ite_pos {α : Sort _} {c : Prop} [Decidable c] {a b : α} (h : c) :
    (if c then a else b) = a := by
  cases ‹Decidable c› with
  | isFalse hn => exact False.elim (hn h)
  | isTrue _ => rfl

theorem ite_neg {α : Sort _} {c : Prop} [Decidable c] {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by
  cases ‹Decidable c› with
  | isFalse _ => rfl
  | isTrue hp => exact False.elim (h hp)

theorem fin4_ind (P : Fin 4 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩) (x : Fin 4) : P x := by
  cases x with
  | mk v hv =>
    match v, hv with
    | 0, _ => exact h0
    | 1, _ => exact h1
    | 2, _ => exact h2
    | 3, _ => exact h3

theorem fin8_ind (P : Fin 8 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩)
    (h6 : P ⟨6, by decide⟩) (h7 : P ⟨7, by decide⟩) (x : Fin 8) : P x := by
  cases x with
  | mk v hv =>
    match v, hv with
    | 0, _ => exact h0
    | 1, _ => exact h1
    | 2, _ => exact h2
    | 3, _ => exact h3
    | 4, _ => exact h4
    | 5, _ => exact h5
    | 6, _ => exact h6
    | 7, _ => exact h7

theorem fin_ne_of_val {n : Nat} {a b : Fin n} (h : a.val ≠ b.val) : a ≠ b :=
  fun heq => h (congrArg Fin.val heq)

-- ==========================================================================
-- Part 1: Exact Periodic P=2, P=4 (over F), and P=8 (over F[sqrt(2)]) DFT
-- ==========================================================================

/-- Exact `P=2` discrete character `chi_2(k, n) in {+1, -1}`. -/
def char2 (F : OrderedCharZeroField) (k n : Fin 2) : F.R :=
  if (k.val * n.val) % 2 == 0 then F.one else F.neg F.one

def dft2Coeff (F : OrderedCharZeroField) (k : Fin 2) (x : Fin 2 → F.R) : F.R :=
  finSum F 2 (fun n => F.mul (char2 F k n) (x n))

/-- Exact `P=2` Parseval identity: `sum_{k<2} (DFT_2(x)_k)^2 = 2 * ||x||^2`. -/
theorem dft2_parseval (F : OrderedCharZeroField) (x : Fin 2 → F.R) :
    finSum F 2 (fun k => F.sq (dft2Coeff F k x)) =
      F.mul (F.ofNat 2) (sqNorm F 2 x) := by
  have hc0 : dft2Coeff F ⟨0, by decide⟩ x = F.add (x ⟨0, by decide⟩) (x ⟨1, by decide⟩) := by
    change F.add (F.add F.zero (F.mul F.one (x ⟨0, by decide⟩))) (F.mul F.one (x ⟨1, by decide⟩)) = _
    rw [F.one_mul, F.one_mul, F.zero_add]
  have hc1 : dft2Coeff F ⟨1, by decide⟩ x = F.sub (x ⟨0, by decide⟩) (x ⟨1, by decide⟩) := by
    change F.add (F.add F.zero (F.mul F.one (x ⟨0, by decide⟩))) (F.mul (F.neg F.one) (x ⟨1, by decide⟩)) = _
    rw [F.one_mul, F.neg_mul, F.one_mul, F.zero_add]
    rfl
  change F.add (F.add F.zero (F.sq (dft2Coeff F ⟨0, by decide⟩ x))) (F.sq (dft2Coeff F ⟨1, by decide⟩ x)) =
         F.mul (F.ofNat 2) (F.add (F.add F.zero (F.sq (x ⟨0, by decide⟩))) (F.sq (x ⟨1, by decide⟩)))
  rw [F.zero_add, F.zero_add, hc0, hc1, F.sq_add, F.sq_sub, F.left_distrib,
      F.two_mul_eq_add (F.sq (x ⟨0, by decide⟩)), F.two_mul_eq_add (F.sq (x ⟨1, by decide⟩))]
  unfold OrderedCharZeroField.sub
  have hre : ∀ ha hb hc : F.R,
      F.add (F.add (F.add ha hc) hb) (F.add (F.add ha (F.neg hc)) hb) =
      F.add (F.add ha ha) (F.add hb hb) := by
    intro ha hb hc
    rw [F.add_assoc (F.add ha hc) hb,
        ← F.add_assoc hb (F.add ha (F.neg hc)) hb,
        F.add_comm hb (F.add ha (F.neg hc)),
        F.add_assoc (F.add ha (F.neg hc)) hb hb,
        ← F.add_assoc (F.add ha hc) (F.add ha (F.neg hc)) (F.add hb hb)]
    have hmid : F.add (F.add ha hc) (F.add ha (F.neg hc)) = F.add ha ha := by
      rw [F.add_assoc ha hc, ← F.add_assoc hc ha (F.neg hc), F.add_comm hc ha,
          F.add_assoc ha hc (F.neg hc), F.add_neg, F.add_zero]
    rw [hmid]
  exact hre (F.sq (x ⟨0, by decide⟩)) (F.sq (x ⟨1, by decide⟩))
            (F.mul (F.ofNat 2) (F.mul (x ⟨0, by decide⟩) (x ⟨1, by decide⟩)))

/-- Exact `P=4` discrete cosine/sine tables (`cos(pi*r/2), sin(pi*r/2) in {0, 1, -1}`). -/
def cos4Table (F : OrderedCharZeroField) : Nat → F.R
  | 0 => F.one
  | 1 => F.zero
  | 2 => F.neg F.one
  | _ => F.zero

def sin4Table (F : OrderedCharZeroField) : Nat → F.R
  | 0 => F.zero
  | 1 => F.one
  | 2 => F.zero
  | _ => F.neg F.one

def cos4 (F : OrderedCharZeroField) (k n : Fin 4) : F.R :=
  cos4Table F ((k.val * n.val) % 4)

def sin4 (F : OrderedCharZeroField) (k n : Fin 4) : F.R :=
  sin4Table F ((k.val * n.val) % 4)

def dft4Cos (F : OrderedCharZeroField) (k : Fin 4) (x : Fin 4 → F.R) : F.R :=
  finSum F 4 (fun n => F.mul (cos4 F k n) (x n))

def dft4Sin (F : OrderedCharZeroField) (k : Fin 4) (x : Fin 4 → F.R) : F.R :=
  finSum F 4 (fun n => F.mul (sin4 F k n) (x n))

def dft4BinEnergy (F : OrderedCharZeroField) (k : Fin 4) (x : Fin 4 → F.R) : F.R :=
  F.add (F.sq (dft4Cos F k x)) (F.sq (dft4Sin F k x))

theorem dft4_gram_kernel (F : OrderedCharZeroField) (n m : Fin 4) :
    finSum F 4 (fun k => F.add (F.mul (cos4 F k n) (cos4 F k m)) (F.mul (sin4 F k n) (sin4 F k m))) =
      if n = m then F.ofNat 4 else F.zero := by
  have hsum4 : ∀ a0 a1 a2 a3 : F.R,
      finSum F 4 (fun k => match k.val with | 0 => a0 | 1 => a1 | 2 => a2 | _ => a3) =
      F.add (F.add (F.add a0 a1) a2) a3 := by
    intro a0 a1 a2 a3
    change F.add (F.add (F.add (F.add F.zero a0) a1) a2) a3 = _
    rw [F.zero_add]
  have h11 : F.add (F.mul F.one F.one) (F.mul F.zero F.zero) = F.one := by
    rw [F.one_mul, F.mul_zero, F.add_zero]
  have h1m : F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero) = F.neg F.one := by
    rw [F.one_mul, F.mul_zero, F.add_zero]
  have hm1 : F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero) = F.neg F.one := by
    rw [F.mul_one, F.mul_zero, F.add_zero]
  have hmm : F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero) = F.one := by
    rw [F.neg_mul_neg, F.one_mul, F.mul_zero, F.add_zero]
  have h01 : F.add (F.mul F.zero F.zero) (F.mul F.one F.one) = F.one := by
    rw [F.mul_zero, F.one_mul, F.zero_add]
  have h0m : F.add (F.mul F.zero F.zero) (F.mul F.one (F.neg F.one)) = F.neg F.one := by
    rw [F.mul_zero, F.one_mul, F.zero_add]
  have h0m1 : F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) F.one) = F.neg F.one := by
    rw [F.mul_zero, F.mul_one, F.zero_add]
  have h0mm : F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) (F.neg F.one)) = F.one := by
    rw [F.mul_zero, F.neg_mul_neg, F.one_mul, F.zero_add]
  have hz0 : F.add (F.mul F.one F.zero) (F.mul F.zero F.one) = F.zero := by
    rw [F.mul_zero, F.zero_mul, F.add_zero]
  have hz1 : F.add (F.mul F.one F.zero) (F.mul F.zero (F.neg F.one)) = F.zero := by
    rw [F.mul_zero, F.zero_mul, F.add_zero]
  have hz2 : F.add (F.mul F.zero F.one) (F.mul F.one F.zero) = F.zero := by
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  have hz3 : F.add (F.mul F.zero F.one) (F.mul (F.neg F.one) F.zero) = F.zero := by
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  have hz4 : F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero F.one) = F.zero := by
    rw [F.mul_zero, F.zero_mul, F.add_zero]
  have hz5 : F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero (F.neg F.one)) = F.zero := by
    rw [F.mul_zero, F.zero_mul, F.add_zero]
  have hz6 : F.add (F.mul F.zero (F.neg F.one)) (F.mul F.one F.zero) = F.zero := by
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  have hz7 : F.add (F.mul F.zero (F.neg F.one)) (F.mul (F.neg F.one) F.zero) = F.zero := by
    rw [F.zero_mul, F.mul_zero, F.add_zero]
  have h4 : F.add (F.add (F.add F.one F.one) F.one) F.one = F.ofNat 4 := by
    change F.add (F.add (F.add F.one F.one) F.one) F.one =
           F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one
    rw [F.zero_add]
  have hcancel1 : F.add (F.add (F.add F.one F.zero) (F.neg F.one)) F.zero = F.zero := by
    rw [F.add_zero, F.add_zero, F.add_neg]
  have hcancel2 : F.add (F.add (F.add F.one (F.neg F.one)) F.one) (F.neg F.one) = F.zero := by
    rw [F.add_neg, F.zero_add, F.add_neg]
  refine fin4_ind (fun n => finSum F 4 (fun k => F.add (F.mul (cos4 F k n) (cos4 F k m)) (F.mul (sin4 F k n) (sin4 F k m))) = if n = m then F.ofNat 4 else F.zero) ?_ ?_ ?_ ?_ n
  · refine fin4_ind (fun m => finSum F 4 (fun k => F.add (F.mul (cos4 F k ⟨0, by decide⟩) (cos4 F k m)) (F.mul (sin4 F k ⟨0, by decide⟩) (sin4 F k m))) = if ⟨0, by decide⟩ = m then F.ofNat 4 else F.zero) ?_ ?_ ?_ ?_ m
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero)) = F.ofNat 4; rw [F.zero_add, h11, h4]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.zero) (F.mul F.zero F.one))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.zero) (F.mul F.zero (F.neg F.one))) = F.zero; rw [F.zero_add, h11, hz0, h1m, hz1, hcancel1]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero)) = F.zero; rw [F.zero_add, h11, h1m, hcancel2]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.zero) (F.mul F.zero (F.neg F.one)))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.zero) (F.mul F.zero F.one)) = F.zero; rw [F.zero_add, h11, hz1, h1m, hz0, hcancel1]
  · refine fin4_ind (fun m => finSum F 4 (fun k => F.add (F.mul (cos4 F k ⟨1, by decide⟩) (cos4 F k m)) (F.mul (sin4 F k ⟨1, by decide⟩) (sin4 F k m))) = if ⟨1, by decide⟩ = m then F.ofNat 4 else F.zero) ?_ ?_ ?_ ?_ m
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.one) (F.mul F.one F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.one) (F.mul (F.neg F.one) F.zero)) = F.zero; rw [F.zero_add, h11, hz2, hm1, hz3, hcancel1]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul F.one F.one))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) (F.neg F.one))) = F.ofNat 4; rw [F.zero_add, h11, h01, hmm, h0mm, h4]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero (F.neg F.one)) (F.mul F.one F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero (F.neg F.one)) (F.mul (F.neg F.one) F.zero)) = F.zero; rw [F.zero_add, h11, hz6, hm1, hz7, hcancel1]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul F.one (F.neg F.one)))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) F.one)) = F.zero; rw [F.zero_add, h11, h0m, hmm, h0m1, hcancel2]
  · refine fin4_ind (fun m => finSum F 4 (fun k => F.add (F.mul (cos4 F k ⟨2, by decide⟩) (cos4 F k m)) (F.mul (sin4 F k ⟨2, by decide⟩) (sin4 F k m))) = if ⟨2, by decide⟩ = m then F.ofNat 4 else F.zero) ?_ ?_ ?_ ?_ m
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero)) = F.zero; rw [F.zero_add, h11, hm1, hcancel2]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero F.one))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero (F.neg F.one))) = F.zero; rw [F.zero_add, h11, hz4, h1m, hz5, hcancel1]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero)) = F.ofNat 4; rw [F.zero_add, h11, hmm, h4]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero (F.neg F.one)))) (F.add (F.mul F.one (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul (F.neg F.one) F.zero) (F.mul F.zero F.one)) = F.zero; rw [F.zero_add, h11, hz5, h1m, hz4, hcancel1]
  · refine fin4_ind (fun m => finSum F 4 (fun k => F.add (F.mul (cos4 F k ⟨3, by decide⟩) (cos4 F k m)) (F.mul (sin4 F k ⟨3, by decide⟩) (sin4 F k m))) = if ⟨3, by decide⟩ = m then F.ofNat 4 else F.zero) ?_ ?_ ?_ ?_ m
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.one) (F.mul (F.neg F.one) F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.one) (F.mul F.one F.zero)) = F.zero; rw [F.zero_add, h11, hz3, hm1, hz2, hcancel1]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) F.one))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul F.one (F.neg F.one))) = F.zero; rw [F.zero_add, h11, h0m1, hmm, h0m, hcancel2]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero (F.neg F.one)) (F.mul (F.neg F.one) F.zero))) (F.add (F.mul (F.neg F.one) F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero (F.neg F.one)) (F.mul F.one F.zero)) = F.zero; rw [F.zero_add, h11, hz7, hm1, hz6, hcancel1]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.add (F.mul F.one F.one) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul (F.neg F.one) (F.neg F.one)))) (F.add (F.mul (F.neg F.one) (F.neg F.one)) (F.mul F.zero F.zero))) (F.add (F.mul F.zero F.zero) (F.mul F.one F.one)) = F.ofNat 4; rw [F.zero_add, h11, h0mm, hmm, h01, h4]

/-- Exact `P=4` Parseval identity over any `OrderedCharZeroField F`:
    `sum_{k<4} (C_k(x)^2 + S_k(x)^2) = 4 * ||x||^2`. -/
theorem dft4_parseval (F : OrderedCharZeroField) (x : Fin 4 → F.R) :
    finSum F 4 (fun k => dft4BinEnergy F k x) =
      F.mul (F.ofNat 4) (sqNorm F 4 x) := by
  have hexp : ∀ k : Fin 4,
      dft4BinEnergy F k x =
      finSum F 4 (fun n => finSum F 4 (fun m =>
        F.mul (F.mul (x n) (x m))
              (F.add (F.mul (cos4 F k n) (cos4 F k m)) (F.mul (sin4 F k n) (sin4 F k m))))) := by
    intro k
    unfold dft4BinEnergy dft4Cos dft4Sin OrderedCharZeroField.sq
    have hc : F.mul (finSum F 4 (fun n => F.mul (cos4 F k n) (x n)))
                    (finSum F 4 (fun m => F.mul (cos4 F k m) (x m))) =
              finSum F 4 (fun n => finSum F 4 (fun m =>
                F.mul (F.mul (x n) (x m)) (F.mul (cos4 F k n) (cos4 F k m)))) := by
      rw [← finSum_mul_right]
      apply finSum_congr
      intro n
      rw [← finSum_mul_left]
      apply finSum_congr
      intro m
      rw [F.mul_assoc, ← F.mul_assoc (x n) (cos4 F k m) (x m), F.mul_comm (x n) (cos4 F k m),
          F.mul_assoc (cos4 F k m) (x n) (x m), ← F.mul_assoc, F.mul_comm (F.mul (cos4 F k n) (cos4 F k m))]
    have hs : F.mul (finSum F 4 (fun n => F.mul (sin4 F k n) (x n)))
                    (finSum F 4 (fun m => F.mul (sin4 F k m) (x m))) =
              finSum F 4 (fun n => finSum F 4 (fun m =>
                F.mul (F.mul (x n) (x m)) (F.mul (sin4 F k n) (sin4 F k m)))) := by
      rw [← finSum_mul_right]
      apply finSum_congr
      intro n
      rw [← finSum_mul_left]
      apply finSum_congr
      intro m
      rw [F.mul_assoc, ← F.mul_assoc (x n) (sin4 F k m) (x m), F.mul_comm (x n) (sin4 F k m),
          F.mul_assoc (sin4 F k m) (x n) (x m), ← F.mul_assoc, F.mul_comm (F.mul (sin4 F k n) (sin4 F k m))]
    rw [hc, hs, ← finSum_add]
    apply finSum_congr
    intro n
    rw [← finSum_add]
    apply finSum_congr
    intro m
    exact (F.left_distrib _ _ _).symm
  rw [finSum_congr F 4 _ _ hexp, finSum_swap]
  have hinner : ∀ n : Fin 4,
      finSum F 4 (fun k => finSum F 4 (fun m =>
        F.mul (F.mul (x n) (x m)) (F.add (F.mul (cos4 F k n) (cos4 F k m)) (F.mul (sin4 F k n) (sin4 F k m))))) =
      F.mul (F.ofNat 4) (F.sq (x n)) := by
    intro n
    rw [finSum_swap]
    have hdiag : ∀ m : Fin 4,
        finSum F 4 (fun k => F.mul (F.mul (x n) (x m))
          (F.add (F.mul (cos4 F k n) (cos4 F k m)) (F.mul (sin4 F k n) (sin4 F k m)))) =
        if n = m then F.mul (F.ofNat 4) (F.sq (x n)) else F.zero := by
      intro m
      rw [finSum_mul_left, dft4_gram_kernel F n m]
      by_cases hnm : n = m
      · rw [ite_pos hnm, ite_pos hnm, hnm, F.mul_comm]
        rfl
      · rw [ite_neg hnm, ite_neg hnm, F.mul_zero]
    rw [finSum_congr F 4 _ _ hdiag]
    cases n with
    | mk vn hvn =>
      match vn, hvn with
      | 0, _ =>
        change F.add (F.add (F.add (F.add F.zero (F.mul (F.ofNat 4) (F.sq (x ⟨0, by decide⟩)))) F.zero) F.zero) F.zero = _
        rw [F.zero_add, F.add_zero, F.add_zero, F.add_zero]
      | 1, _ =>
        change F.add (F.add (F.add (F.add F.zero F.zero) (F.mul (F.ofNat 4) (F.sq (x ⟨1, by decide⟩)))) F.zero) F.zero = _
        rw [F.zero_add, F.zero_add, F.add_zero, F.add_zero]
      | 2, _ =>
        change F.add (F.add (F.add (F.add F.zero F.zero) F.zero) (F.mul (F.ofNat 4) (F.sq (x ⟨2, by decide⟩)))) F.zero = _
        rw [F.zero_add, F.zero_add, F.zero_add, F.add_zero]
      | 3, _ =>
        change F.add (F.add (F.add (F.add F.zero F.zero) F.zero) F.zero) (F.mul (F.ofNat 4) (F.sq (x ⟨3, by decide⟩))) = _
        rw [F.zero_add, F.zero_add, F.zero_add, F.zero_add]
  rw [finSum_congr F 4 _ _ hinner, finSum_mul_left]
  rfl

/-- Exact `P=8` discrete cosine/sine tables in `ExtSqrt2 F` (`F[sqrt(2)]`) using
    `cos(pi/4) = sin(pi/4) = sqrt(2)/2 = (0, 1/2)`. -/
def cos8Table (F : OrderedCharZeroField) : Nat → ExtSqrt2 F
  | 0 => ExtSqrt2.mk F.one F.zero
  | 1 => ExtSqrt2.mk F.zero F.half
  | 2 => ExtSqrt2.mk F.zero F.zero
  | 3 => ExtSqrt2.mk F.zero (F.neg F.half)
  | 4 => ExtSqrt2.mk (F.neg F.one) F.zero
  | 5 => ExtSqrt2.mk F.zero (F.neg F.half)
  | 6 => ExtSqrt2.mk F.zero F.zero
  | _ => ExtSqrt2.mk F.zero F.half

def sin8Table (F : OrderedCharZeroField) : Nat → ExtSqrt2 F
  | 0 => ExtSqrt2.mk F.zero F.zero
  | 1 => ExtSqrt2.mk F.zero F.half
  | 2 => ExtSqrt2.mk F.one F.zero
  | 3 => ExtSqrt2.mk F.zero F.half
  | 4 => ExtSqrt2.mk F.zero F.zero
  | 5 => ExtSqrt2.mk F.zero (F.neg F.half)
  | 6 => ExtSqrt2.mk (F.neg F.one) F.zero
  | _ => ExtSqrt2.mk F.zero (F.neg F.half)

def cos8 (F : OrderedCharZeroField) (k n : Fin 8) : ExtSqrt2 F :=
  cos8Table F ((k.val * n.val) % 8)

def sin8 (F : OrderedCharZeroField) (k n : Fin 8) : ExtSqrt2 F :=
  sin8Table F ((k.val * n.val) % 8)

def dft8Cos (F : OrderedCharZeroField) (k : Fin 8) (x : Fin 8 → F.R) : ExtSqrt2 F :=
  finSumE F 8 (fun n => eMul F (cos8 F k n) (eOfF F (x n)))

def dft8Sin (F : OrderedCharZeroField) (k : Fin 8) (x : Fin 8 → F.R) : ExtSqrt2 F :=
  finSumE F 8 (fun n => eMul F (sin8 F k n) (eOfF F (x n)))

def dft8BinEnergy (F : OrderedCharZeroField) (k : Fin 8) (x : Fin 8 → F.R) : ExtSqrt2 F :=
  eAdd F (eSq F (dft8Cos F k x)) (eSq F (dft8Sin F k x))

theorem field_two_mul_half_sq (F : OrderedCharZeroField) :
    F.mul (F.ofNat 2) (F.mul F.half F.half) = F.half := by
  unfold OrderedCharZeroField.half
  rw [← F.mul_assoc, F.mul_inv_cancel (F.ofNat 2) (F.ofNat_ne_zero 1), F.one_mul]

theorem field_half_add_half (F : OrderedCharZeroField) :
    F.add F.half F.half = F.one := by
  rw [← F.two_mul_eq_add F.half]
  unfold OrderedCharZeroField.half
  exact F.mul_inv_cancel (F.ofNat 2) (F.ofNat_ne_zero 1)

def eHalfSqrt2 (F : OrderedCharZeroField) : ExtSqrt2 F :=
  ExtSqrt2.mk F.zero F.half

theorem eMul_one (F : OrderedCharZeroField) (x : ExtSqrt2 F) :
    eMul F x (eOne F) = x := by
  rw [eMul_comm, eOne_mul]

theorem eNeg_mul_left (F : OrderedCharZeroField) (u v : ExtSqrt2 F) :
    eMul F (eNeg F u) v = eNeg F (eMul F u v) := by
  apply eExt
  · change F.add (F.mul (F.neg u.re) v.re) (F.mul (F.ofNat 2) (F.mul (F.neg u.im) v.im)) =
           F.neg (F.add (F.mul u.re v.re) (F.mul (F.ofNat 2) (F.mul u.im v.im)))
    rw [F.neg_mul, F.neg_mul, F.mul_neg, F.neg_add_distrib]
  · change F.add (F.mul (F.neg u.re) v.im) (F.mul (F.neg u.im) v.re) =
           F.neg (F.add (F.mul u.re v.im) (F.mul u.im v.re))
    rw [F.neg_mul, F.neg_mul, F.neg_add_distrib]

theorem eNeg_mul_right (F : OrderedCharZeroField) (u v : ExtSqrt2 F) :
    eMul F u (eNeg F v) = eNeg F (eMul F u v) := by
  rw [eMul_comm, eNeg_mul_left, eMul_comm]

theorem eNeg_add_distrib (F : OrderedCharZeroField) (u v : ExtSqrt2 F) :
    eNeg F (eAdd F u v) = eAdd F (eNeg F u) (eNeg F v) :=
  eExt F _ _ (F.neg_add_distrib u.re v.re) (F.neg_add_distrib u.im v.im)

theorem eNeg_neg_eq (F : OrderedCharZeroField) (u : ExtSqrt2 F) :
    eNeg F (eNeg F u) = u :=
  eExt F _ _ (F.neg_neg u.re) (F.neg_neg u.im)

theorem eAdd_neg_eq (F : OrderedCharZeroField) (u : ExtSqrt2 F) :
    eAdd F u (eNeg F u) = eZero F :=
  eExt F _ _ (F.add_neg u.re) (F.add_neg u.im)

theorem eNeg_add_eq (F : OrderedCharZeroField) (u : ExtSqrt2 F) :
    eAdd F (eNeg F u) u = eZero F := by
  rw [eAdd_comm, eAdd_neg_eq]

theorem eMul_halfSqrt2_self (F : OrderedCharZeroField) :
    eMul F (eHalfSqrt2 F) (eHalfSqrt2 F) = eOfF F F.half := by
  apply eExt
  · change F.add (F.mul F.zero F.zero) (F.mul (F.ofNat 2) (F.mul F.half F.half)) = F.half
    rw [F.mul_zero, F.zero_add, field_two_mul_half_sq]
  · change F.add (F.mul F.zero F.half) (F.mul F.half F.zero) = F.zero
    rw [F.zero_mul, F.mul_zero, F.add_zero]

theorem eHalf_add_eHalf (F : OrderedCharZeroField) :
    eAdd F (eOfF F F.half) (eOfF F F.half) = eOne F := by
  rw [eOfF_add, field_half_add_half]
  rfl

theorem eNeg_zero_eq (F : OrderedCharZeroField) :
    eNeg F (eZero F) = eZero F :=
  eExt F _ _ F.neg_zero F.neg_zero

theorem cos8Table_sq_add_sin8Table_sq (F : OrderedCharZeroField) (r : Fin 8) :
    eAdd F (eSq F (cos8Table F r.val)) (eSq F (sin8Table F r.val)) = eOne F := by
  have hm1 : eNeg F (eOne F) = ExtSqrt2.mk (F.neg F.one) F.zero :=
    eExt F _ _ rfl F.neg_zero
  have hmh : eNeg F (eHalfSqrt2 F) = ExtSqrt2.mk F.zero (F.neg F.half) :=
    eExt F _ _ F.neg_zero rfl
  cases r with
  | mk v hv =>
    match v, hv with
    | 0, _ =>
      change eAdd F (eMul F (eOne F) (eOne F)) (eMul F (eZero F) (eZero F)) = eOne F
      rw [eOne_mul, eMul_zero, eAdd_zero]
    | 1, _ =>
      change eAdd F (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eOne F
      rw [eMul_halfSqrt2_self, eHalf_add_eHalf]
    | 2, _ =>
      change eAdd F (eMul F (eZero F) (eZero F)) (eMul F (eOne F) (eOne F)) = eOne F
      rw [eMul_zero, eOne_mul, eZero_add]
    | 3, _ =>
      change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (ExtSqrt2.mk F.zero (F.neg F.half)))
                    (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eOne F
      rw [← hmh, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eMul_halfSqrt2_self, eHalf_add_eHalf]
    | 4, _ =>
      change eAdd F (eMul F (ExtSqrt2.mk (F.neg F.one) F.zero) (ExtSqrt2.mk (F.neg F.one) F.zero))
                    (eMul F (eZero F) (eZero F)) = eOne F
      rw [← hm1, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eOne_mul, eMul_zero, eAdd_zero]
    | 5, _ =>
      change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (ExtSqrt2.mk F.zero (F.neg F.half)))
                    (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (ExtSqrt2.mk F.zero (F.neg F.half))) = eOne F
      rw [← hmh, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eMul_halfSqrt2_self, eHalf_add_eHalf]
    | 6, _ =>
      change eAdd F (eMul F (eZero F) (eZero F))
                    (eMul F (ExtSqrt2.mk (F.neg F.one) F.zero) (ExtSqrt2.mk (F.neg F.one) F.zero)) = eOne F
      rw [← hm1, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eOne_mul, eMul_zero, eZero_add]
    | 7, _ =>
      change eAdd F (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F))
                    (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (ExtSqrt2.mk F.zero (F.neg F.half))) = eOne F
      rw [← hmh, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eMul_halfSqrt2_self, eHalf_add_eHalf]

/-- Exact angle-difference identity for `P=8` characters in `ExtSqrt2 F`:
    `cos_8(a) cos_8(b) + sin_8(a) sin_8(b) = cos_8((a + 8 - b) % 8)`. -/
theorem cos8Table_sub_identity (F : OrderedCharZeroField) (a b : Fin 8) :
    eAdd F (eMul F (cos8Table F a.val) (cos8Table F b.val))
           (eMul F (sin8Table F a.val) (sin8Table F b.val)) =
      cos8Table F ((a.val + 8 - b.val) % 8) := by
  have hmh : eNeg F (eHalfSqrt2 F) = ExtSqrt2.mk F.zero (F.neg F.half) :=
    eExt F _ _ F.neg_zero rfl
  have hshift_cos : ∀ x : Fin 4, cos8Table F (x.val + 4) = eNeg F (cos8Table F x.val) := by
    intro x
    cases x with
    | mk vx hvx =>
      match vx, hvx with
      | 0, _ => apply eExt; rfl; exact (F.neg_zero).symm
      | 1, _ => apply eExt; exact (F.neg_zero).symm; rfl
      | 2, _ => apply eExt; exact (F.neg_zero).symm; exact (F.neg_zero).symm
      | 3, _ => apply eExt; exact (F.neg_zero).symm; exact (F.neg_neg F.half).symm
  have hshift_sin : ∀ x : Fin 4, sin8Table F (x.val + 4) = eNeg F (sin8Table F x.val) := by
    intro x
    cases x with
    | mk vx hvx =>
      match vx, hvx with
      | 0, _ => apply eExt; exact (F.neg_zero).symm; exact (F.neg_zero).symm
      | 1, _ => apply eExt; exact (F.neg_zero).symm; rfl
      | 2, _ => apply eExt; rfl; exact (F.neg_zero).symm
      | 3, _ => apply eExt; exact (F.neg_zero).symm; rfl
  have hquad : ∀ (x y : Fin 4),
      eAdd F (eMul F (cos8Table F x.val) (cos8Table F y.val))
             (eMul F (sin8Table F x.val) (sin8Table F y.val)) =
      cos8Table F ((x.val + 8 - y.val) % 8) := by
    intro x y
    refine fin4_ind (fun x => eAdd F (eMul F (cos8Table F x.val) (cos8Table F y.val)) (eMul F (sin8Table F x.val) (sin8Table F y.val)) = cos8Table F ((x.val + 8 - y.val) % 8)) ?_ ?_ ?_ ?_ x
    · refine fin4_ind (fun y => eAdd F (eMul F (cos8Table F 0) (cos8Table F y.val)) (eMul F (sin8Table F 0) (sin8Table F y.val)) = cos8Table F ((0 + 8 - y.val) % 8)) ?_ ?_ ?_ ?_ y
      · change eAdd F (eMul F (eOne F) (eOne F)) (eMul F (eZero F) (eZero F)) = eOne F; rw [eOne_mul, eMul_zero, eAdd_zero]
      · change eAdd F (eMul F (eOne F) (eHalfSqrt2 F)) (eMul F (eZero F) (eHalfSqrt2 F)) = eHalfSqrt2 F; rw [eOne_mul, eZero_mul, eAdd_zero]
      · change eAdd F (eMul F (eOne F) (eZero F)) (eMul F (eZero F) (eOne F)) = eZero F; rw [eMul_zero, eZero_mul, eAdd_zero]
      · change eAdd F (eMul F (eOne F) (ExtSqrt2.mk F.zero (F.neg F.half))) (eMul F (eZero F) (eHalfSqrt2 F)) = ExtSqrt2.mk F.zero (F.neg F.half); rw [eOne_mul, eZero_mul, eAdd_zero]
    · refine fin4_ind (fun y => eAdd F (eMul F (cos8Table F 1) (cos8Table F y.val)) (eMul F (sin8Table F 1) (sin8Table F y.val)) = cos8Table F ((1 + 8 - y.val) % 8)) ?_ ?_ ?_ ?_ y
      · change eAdd F (eMul F (eHalfSqrt2 F) (eOne F)) (eMul F (eHalfSqrt2 F) (eZero F)) = eHalfSqrt2 F; rw [eMul_one, eMul_zero, eAdd_zero]
      · change eAdd F (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eOne F; rw [eMul_halfSqrt2_self, eHalf_add_eHalf]
      · change eAdd F (eMul F (eHalfSqrt2 F) (eZero F)) (eMul F (eHalfSqrt2 F) (eOne F)) = eHalfSqrt2 F; rw [eMul_zero, eMul_one, eZero_add]
      · change eAdd F (eMul F (eHalfSqrt2 F) (ExtSqrt2.mk F.zero (F.neg F.half))) (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eZero F; rw [← hmh, eNeg_mul_right, eMul_halfSqrt2_self, eNeg_add_eq]
    · refine fin4_ind (fun y => eAdd F (eMul F (cos8Table F 2) (cos8Table F y.val)) (eMul F (sin8Table F 2) (sin8Table F y.val)) = cos8Table F ((2 + 8 - y.val) % 8)) ?_ ?_ ?_ ?_ y
      · change eAdd F (eMul F (eZero F) (eOne F)) (eMul F (eOne F) (eZero F)) = eZero F; rw [eZero_mul, eMul_zero, eAdd_zero]
      · change eAdd F (eMul F (eZero F) (eHalfSqrt2 F)) (eMul F (eOne F) (eHalfSqrt2 F)) = eHalfSqrt2 F; rw [eZero_mul, eOne_mul, eZero_add]
      · change eAdd F (eMul F (eZero F) (eZero F)) (eMul F (eOne F) (eOne F)) = eOne F; rw [eMul_zero, eOne_mul, eZero_add]
      · change eAdd F (eMul F (eZero F) (ExtSqrt2.mk F.zero (F.neg F.half))) (eMul F (eOne F) (eHalfSqrt2 F)) = eHalfSqrt2 F; rw [eZero_mul, eOne_mul, eZero_add]
    · refine fin4_ind (fun y => eAdd F (eMul F (cos8Table F 3) (cos8Table F y.val)) (eMul F (sin8Table F 3) (sin8Table F y.val)) = cos8Table F ((3 + 8 - y.val) % 8)) ?_ ?_ ?_ ?_ y
      · change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (eOne F)) (eMul F (eHalfSqrt2 F) (eZero F)) = ExtSqrt2.mk F.zero (F.neg F.half); rw [eMul_one, eMul_zero, eAdd_zero]
      · change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (eHalfSqrt2 F)) (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eZero F; rw [← hmh, eNeg_mul_left, eMul_halfSqrt2_self, eNeg_add_eq]
      · change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (eZero F)) (eMul F (eHalfSqrt2 F) (eOne F)) = eHalfSqrt2 F; rw [eMul_zero, eMul_one, eZero_add]
      · change eAdd F (eMul F (ExtSqrt2.mk F.zero (F.neg F.half)) (ExtSqrt2.mk F.zero (F.neg F.half))) (eMul F (eHalfSqrt2 F) (eHalfSqrt2 F)) = eOne F; rw [← hmh, eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq, eMul_halfSqrt2_self, eHalf_add_eHalf]
  have hshift_cos_mod : ∀ z : Fin 8, cos8Table F ((z.val + 4) % 8) = eNeg F (cos8Table F z.val) := by
    intro z
    by_cases hz : z.val < 4
    · have hmod : (z.val + 4) % 8 = z.val + 4 := Nat.mod_eq_of_lt (by omega)
      rw [hmod]
      exact hshift_cos ⟨z.val, hz⟩
    · have hz2 : z.val - 4 < 4 := by omega
      have hmod : (z.val + 4) % 8 = z.val - 4 := by omega
      have heq : z.val = (z.val - 4) + 4 := by omega
      have hsc : cos8Table F z.val = eNeg F (cos8Table F (z.val - 4)) := by
        rw [heq]
        exact hshift_cos ⟨z.val - 4, hz2⟩
      rw [hmod, hsc, eNeg_neg_eq]
  by_cases ha : a.val < 4
  · by_cases hb : b.val < 4
    · exact hquad ⟨a.val, ha⟩ ⟨b.val, hb⟩
    · have hb' : b.val - 4 < 4 := by omega
      have hbeq : b.val = (b.val - 4) + 4 := by omega
      rw [hbeq, hshift_cos ⟨b.val - 4, hb'⟩, hshift_sin ⟨b.val - 4, hb'⟩,
          eNeg_mul_right, eNeg_mul_right, ← eNeg_add_distrib, hquad ⟨a.val, ha⟩ ⟨b.val - 4, hb'⟩]
      have hm : (a.val + 8 - (b.val - 4 + 4)) % 8 = (((a.val + 8 - (b.val - 4)) % 8) + 4) % 8 := by omega
      rw [hm]
      exact (hshift_cos_mod ⟨(a.val + 8 - (b.val - 4)) % 8, Nat.mod_lt _ (by decide)⟩).symm
  · have ha' : a.val - 4 < 4 := by omega
    have haeq : a.val = (a.val - 4) + 4 := by omega
    by_cases hb : b.val < 4
    · rw [haeq, hshift_cos ⟨a.val - 4, ha'⟩, hshift_sin ⟨a.val - 4, ha'⟩,
          eNeg_mul_left, eNeg_mul_left, ← eNeg_add_distrib, hquad ⟨a.val - 4, ha'⟩ ⟨b.val, hb⟩]
      have hm : (a.val - 4 + 4 + 8 - b.val) % 8 = (((a.val - 4 + 8 - b.val) % 8) + 4) % 8 := by omega
      rw [hm]
      exact (hshift_cos_mod ⟨(a.val - 4 + 8 - b.val) % 8, Nat.mod_lt _ (by decide)⟩).symm
    · have hb' : b.val - 4 < 4 := by omega
      have hbeq : b.val = (b.val - 4) + 4 := by omega
      rw [haeq, hbeq, hshift_cos ⟨a.val - 4, ha'⟩, hshift_sin ⟨a.val - 4, ha'⟩,
          hshift_cos ⟨b.val - 4, hb'⟩, hshift_sin ⟨b.val - 4, hb'⟩,
          eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq,
          eNeg_mul_left, eNeg_mul_right, eNeg_neg_eq,
          hquad ⟨a.val - 4, ha'⟩ ⟨b.val - 4, hb'⟩]
      have hm : (a.val - 4 + 4 + 8 - (b.val - 4 + 4)) % 8 = (a.val - 4 + 8 - (b.val - 4)) % 8 := by omega
      rw [hm]

theorem dft8_sum_cos8_step (F : OrderedCharZeroField) (d : Fin 8) :
    finSumE F 8 (fun k => cos8Table F ((k.val * d.val) % 8)) =
      if d.val = 0 then eOfF F (F.ofNat 8) else eZero F := by
  have hre_zero_sum : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.one) F.zero) F.zero) F.zero) (F.neg F.one)) F.zero) F.zero) F.zero = F.zero := by
    rw [F.zero_add, F.add_zero, F.add_zero, F.add_zero, F.add_zero, F.add_zero, F.add_zero, F.add_neg]
  have him_all8 : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.zero) F.half) F.zero) (F.neg F.half)) F.zero) (F.neg F.half)) F.zero) F.half = F.zero := by
    rw [F.zero_add, F.zero_add, F.add_zero, F.add_zero, F.add_zero, F.add_neg, F.zero_add, F.neg_add]
  have him_all8_rev : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.zero) (F.neg F.half)) F.zero) F.half) F.zero) F.half) F.zero) (F.neg F.half) = F.zero := by
    rw [F.zero_add, F.zero_add, F.add_zero, F.add_zero, F.add_zero, F.neg_add, F.zero_add, F.add_neg]
  have hre_alt2 : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.one) F.zero) (F.neg F.one)) F.zero) F.one) F.zero) (F.neg F.one)) F.zero = F.zero := by
    rw [F.zero_add, F.add_zero, F.add_zero, F.add_zero, F.add_zero, F.add_neg, F.zero_add, F.add_neg]
  have hre_alt4 : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.one) (F.neg F.one)) F.one) (F.neg F.one)) F.one) (F.neg F.one)) F.one) (F.neg F.one) = F.zero := by
    rw [F.zero_add, F.add_neg, F.zero_add, F.add_neg, F.zero_add, F.add_neg, F.zero_add, F.add_neg]
  have hzeros8 : F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero F.zero) F.zero) F.zero) F.zero) F.zero) F.zero) F.zero) F.zero = F.zero := by
    rw [F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add]
  refine fin8_ind (fun d => finSumE F 8 (fun k => cos8Table F ((k.val * d.val) % 8)) = if d.val = 0 then eOfF F (F.ofNat 8) else eZero F) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ d
  · rw [ite_pos rfl]; apply eExt; rfl; exact hzeros8
  · rw [ite_neg (by decide)]; apply eExt; exact hre_zero_sum; exact him_all8
  · rw [ite_neg (by decide)]; apply eExt; exact hre_alt2; exact hzeros8
  · rw [ite_neg (by decide)]; apply eExt; exact hre_zero_sum; exact him_all8_rev
  · rw [ite_neg (by decide)]; apply eExt; exact hre_alt4; exact hzeros8
  · rw [ite_neg (by decide)]; apply eExt; exact hre_zero_sum; exact him_all8_rev
  · rw [ite_neg (by decide)]; apply eExt; exact hre_alt2; exact hzeros8
  · rw [ite_neg (by decide)]; apply eExt; exact hre_zero_sum; exact him_all8

theorem dft8_mod_sub_eq : ∀ (k n m : Fin 8),
    (((k.val * n.val) % 8) + 8 - ((k.val * m.val) % 8)) % 8 =
      (k.val * ((n.val + 8 - m.val) % 8)) % 8 := by
  decide

theorem dft8_gram_kernel (F : OrderedCharZeroField) (n m : Fin 8) :
    finSumE F 8 (fun k => eAdd F (eMul F (cos8 F k n) (cos8 F k m)) (eMul F (sin8 F k n) (sin8 F k m))) =
      if n = m then eOfF F (F.ofNat 8) else eZero F := by
  have hstep : ∀ k : Fin 8,
      eAdd F (eMul F (cos8 F k n) (cos8 F k m)) (eMul F (sin8 F k n) (sin8 F k m)) =
      cos8Table F ((k.val * ((n.val + 8 - m.val) % 8)) % 8) := by
    intro k
    unfold cos8 sin8
    rw [cos8Table_sub_identity F ⟨(k.val * n.val) % 8, Nat.mod_lt _ (by decide)⟩
                                 ⟨(k.val * m.val) % 8, Nat.mod_lt _ (by decide)⟩]
    rw [dft8_mod_sub_eq k n m]
  rw [finSumE_congr F 8 _ _ hstep, dft8_sum_cos8_step F ⟨(n.val + 8 - m.val) % 8, Nat.mod_lt _ (by decide)⟩]
  by_cases hnm : n = m
  · have h0 : (n.val + 8 - m.val) % 8 = 0 := by rw [hnm]; omega
    rw [ite_pos h0, ite_pos hnm]
  · have hne : n.val ≠ m.val := fun h => hnm (Fin.ext h)
    have h0 : (n.val + 8 - m.val) % 8 ≠ 0 := by
      have hn := n.isLt
      have hm := m.isLt
      omega
    rw [ite_neg h0, ite_neg hnm]

/-- Main Theorem 4.1 (`dft8_parseval`):
    Exact `P=8` Parseval identity in `ExtSqrt2 F` (`F[sqrt(2)]`):
    `sum_{k<8} (C_k(x)^2 + S_k(x)^2) = eOfF(8 * ||x||^2)` with zero floats. -/
theorem dft8_parseval (F : OrderedCharZeroField) (x : Fin 8 → F.R) :
    finSumE F 8 (fun k => dft8BinEnergy F k x) =
      eOfF F (F.mul (F.ofNat 8) (sqNorm F 8 x)) := by
  have hexp : ∀ k : Fin 8,
      dft8BinEnergy F k x =
      finSumE F 8 (fun n => finSumE F 8 (fun m =>
        eMul F (eOfF F (F.mul (x n) (x m)))
               (eAdd F (eMul F (cos8 F k n) (cos8 F k m)) (eMul F (sin8 F k n) (sin8 F k m))))) := by
    intro k
    unfold dft8BinEnergy dft8Cos dft8Sin eSq
    have hc : eMul F (finSumE F 8 (fun n => eMul F (cos8 F k n) (eOfF F (x n))))
                     (finSumE F 8 (fun m => eMul F (cos8 F k m) (eOfF F (x m)))) =
              finSumE F 8 (fun n => finSumE F 8 (fun m =>
                eMul F (eOfF F (F.mul (x n) (x m))) (eMul F (cos8 F k n) (cos8 F k m)))) := by
      rw [← finSumE_mul_right]
      apply finSumE_congr
      intro n
      rw [← finSumE_mul_left]
      apply finSumE_congr
      intro m
      rw [eMul_assoc, ← eMul_assoc F (eOfF F (x n)) (cos8 F k m), eMul_comm F (eOfF F (x n)) (cos8 F k m),
          eMul_assoc F (cos8 F k m) (eOfF F (x n)), ← eMul_assoc,
          eMul_comm F (eMul F (cos8 F k n) (cos8 F k m)), eOfF_mul]
    have hs : eMul F (finSumE F 8 (fun n => eMul F (sin8 F k n) (eOfF F (x n))))
                     (finSumE F 8 (fun m => eMul F (sin8 F k m) (eOfF F (x m)))) =
              finSumE F 8 (fun n => finSumE F 8 (fun m =>
                eMul F (eOfF F (F.mul (x n) (x m))) (eMul F (sin8 F k n) (sin8 F k m)))) := by
      rw [← finSumE_mul_right]
      apply finSumE_congr
      intro n
      rw [← finSumE_mul_left]
      apply finSumE_congr
      intro m
      rw [eMul_assoc, ← eMul_assoc F (eOfF F (x n)) (sin8 F k m), eMul_comm F (eOfF F (x n)) (sin8 F k m),
          eMul_assoc F (sin8 F k m) (eOfF F (x n)), ← eMul_assoc,
          eMul_comm F (eMul F (sin8 F k n) (sin8 F k m)), eOfF_mul]
    rw [hc, hs, ← finSumE_add]
    apply finSumE_congr
    intro n
    rw [← finSumE_add]
    apply finSumE_congr
    intro m
    exact (eLeft_distrib F _ _ _).symm
  rw [finSumE_congr F 8 _ _ hexp, finSumE_swap]
  have hinner : ∀ n : Fin 8,
      finSumE F 8 (fun k => finSumE F 8 (fun m =>
        eMul F (eOfF F (F.mul (x n) (x m)))
               (eAdd F (eMul F (cos8 F k n) (cos8 F k m)) (eMul F (sin8 F k n) (sin8 F k m))))) =
      eOfF F (F.mul (F.ofNat 8) (F.sq (x n))) := by
    intro n
    rw [finSumE_swap]
    have hdiag : ∀ m : Fin 8,
        finSumE F 8 (fun k => eMul F (eOfF F (F.mul (x n) (x m)))
          (eAdd F (eMul F (cos8 F k n) (cos8 F k m)) (eMul F (sin8 F k n) (sin8 F k m)))) =
        if n = m then eOfF F (F.mul (F.ofNat 8) (F.sq (x n))) else eZero F := by
      intro m
      rw [finSumE_mul_left, dft8_gram_kernel F n m]
      by_cases hnm : n = m
      · rw [ite_pos hnm, ite_pos hnm, hnm, eOfF_mul, F.mul_comm]
        rfl
      · rw [ite_neg hnm, ite_neg hnm, eMul_zero]
    rw [finSumE_congr F 8 _ _ hdiag]
    cases n with
    | mk vn hvn =>
      match vn, hvn with
      | 0, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨0, by decide⟩))))) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F) = _
        rw [eZero_add, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero]
      | 1, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨1, by decide⟩))))) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F) = _
        rw [eZero_add, eZero_add, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero]
      | 2, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨2, by decide⟩))))) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F) = _
        rw [eZero_add, eZero_add, eZero_add, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero]
      | 3, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨3, by decide⟩))))) (eZero F)) (eZero F)) (eZero F)) (eZero F) = _
        rw [eZero_add, eZero_add, eZero_add, eZero_add, eAdd_zero, eAdd_zero, eAdd_zero, eAdd_zero]
      | 4, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨4, by decide⟩))))) (eZero F)) (eZero F)) (eZero F) = _
        rw [eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eAdd_zero, eAdd_zero, eAdd_zero]
      | 5, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨5, by decide⟩))))) (eZero F)) (eZero F) = _
        rw [eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eAdd_zero, eAdd_zero]
      | 6, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨6, by decide⟩))))) (eZero F) = _
        rw [eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eAdd_zero]
      | 7, _ =>
        change eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eAdd F (eZero F) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eZero F)) (eOfF F (F.mul (F.ofNat 8) (F.sq (x ⟨7, by decide⟩)))) = _
        rw [eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add, eZero_add]
  rw [finSumE_congr F 8 _ _ hinner, finSumE_ofF, finSum_mul_left]
  rfl

-- ==========================================================================
-- Part 2: Block-H4 & Sylvester H_16 Exact Orthogonal Periodic DFT Invariance
-- ==========================================================================

/-- Column-orthogonality `Q^T Q = I_d` over `OrderedCharZeroField F`. -/
def IsOrthMat (F : OrderedCharZeroField) (d : Nat) (Q : Fin d → Fin d → F.R) : Prop :=
  ∀ a b : Fin d, innerProd F d (fun i => Q i a) (fun i => Q i b) = if a = b then F.one else F.zero

def matVecF (F : OrderedCharZeroField) (d : Nat) (Q : Fin d → Fin d → F.R)
    (v : Fin d → F.R) (i : Fin d) : F.R :=
  finSum F d (fun a => F.mul (Q i a) (v a))

def matVecE (F : OrderedCharZeroField) (d : Nat) (Q : Fin d → Fin d → F.R)
    (v : Fin d → ExtSqrt2 F) (i : Fin d) : ExtSqrt2 F :=
  finSumE F d (fun a => eMul F (eOfF F (Q i a)) (v a))

def sqNormE (F : OrderedCharZeroField) (d : Nat) (v : Fin d → ExtSqrt2 F) : ExtSqrt2 F :=
  finSumE F d (fun i => eSq F (v i))

theorem finSum_ite_eq (F : OrderedCharZeroField) :
    ∀ (d : Nat) (a : Fin d) (f : Fin d → F.R),
      finSum F d (fun b => if a = b then f b else F.zero) = f a
  | 0, a, _ => Fin.elim0 a
  | d + 1, a, f => by
    unfold finSum
    exact Fin.lastCases
      (motive := fun x => F.add (finSum F d (fun i => if x = i.castSucc then f i.castSucc else F.zero))
                                (if x = Fin.last d then f (Fin.last d) else F.zero) = f x)
      (by
        have h0 : finSum F d (fun i => if Fin.last d = i.castSucc then f i.castSucc else F.zero) = F.zero := by
          apply finSum_eq_zero_of_all_zero
          intro i
          have hne : Fin.last d ≠ i.castSucc := by
            intro h
            have hv : d = i.val := congrArg Fin.val h
            have hi := i.isLt
            omega
          rw [ite_neg hne]
        rw [h0, ite_pos rfl, F.zero_add])
      (fun a0 => by
        have hne : a0.castSucc ≠ Fin.last d := by
          intro h
          have hv : a0.val = d := congrArg Fin.val h
          have ha0 := a0.isLt
          omega
        rw [ite_neg hne, F.add_zero]
        have hcongr : finSum F d (fun i => if a0.castSucc = i.castSucc then f i.castSucc else F.zero) =
                      finSum F d (fun i => if a0 = i then f i.castSucc else F.zero) := by
          apply finSum_congr
          intro i
          by_cases h : a0 = i
          · rw [h, ite_pos rfl, ite_pos rfl]
          · have hc : a0.castSucc ≠ i.castSucc := fun heq => h (Fin.ext (@congrArg (Fin (d + 1)) Nat _ _ Fin.val heq))
            rw [ite_neg hc, ite_neg h]
        rw [hcongr]
        exact finSum_ite_eq F d a0 (fun i => f i.castSucc))
      a

theorem finSumE_ite_eq (F : OrderedCharZeroField) :
    ∀ (d : Nat) (a : Fin d) (f : Fin d → ExtSqrt2 F),
      finSumE F d (fun b => if a = b then f b else eZero F) = f a
  | 0, a, _ => Fin.elim0 a
  | d + 1, a, f => by
    unfold finSumE
    exact Fin.lastCases
      (motive := fun x => eAdd F (finSumE F d (fun i => if x = i.castSucc then f i.castSucc else eZero F))
                                 (if x = Fin.last d then f (Fin.last d) else eZero F) = f x)
      (by
        have h0 : finSumE F d (fun i => if Fin.last d = i.castSucc then f i.castSucc else eZero F) = eZero F := by
          rw [finSumE_congr F d _ (fun _ => eZero F) (fun i => by
            have hne : Fin.last d ≠ i.castSucc := by
              intro h; have hv : d = i.val := congrArg Fin.val h; have hi := i.isLt; omega
            rw [ite_neg hne]), finSumE_const_zero]
        rw [h0, ite_pos rfl, eZero_add])
      (fun a0 => by
        have hne : a0.castSucc ≠ Fin.last d := by
          intro h; have hv : a0.val = d := congrArg Fin.val h; have ha0 := a0.isLt; omega
        rw [ite_neg hne, eAdd_zero]
        have hcongr : finSumE F d (fun i => if a0.castSucc = i.castSucc then f i.castSucc else eZero F) =
                      finSumE F d (fun i => if a0 = i then f i.castSucc else eZero F) := by
          apply finSumE_congr
          intro i
          by_cases h : a0 = i
          · rw [h, ite_pos rfl, ite_pos rfl]
          · have hc : a0.castSucc ≠ i.castSucc := fun heq => h (Fin.ext (@congrArg (Fin (d + 1)) Nat _ _ Fin.val heq))
            rw [ite_neg hc, ite_neg h]
        rw [hcongr]
        exact finSumE_ite_eq F d a0 (fun i => f i.castSucc))
      a

/-- Any orthogonal channel matrix `Q` preserves squared L2 norm over `F`. -/
theorem orth_preserves_sqNorm_F (F : OrderedCharZeroField) (d : Nat)
    (Q : Fin d → Fin d → F.R) (hQ : IsOrthMat F d Q) (v : Fin d → F.R) :
    sqNorm F d (matVecF F d Q v) = sqNorm F d v := by
  unfold sqNorm matVecF OrderedCharZeroField.sq
  have hexp : ∀ i : Fin d,
      F.mul (finSum F d (fun a => F.mul (Q i a) (v a))) (finSum F d (fun b => F.mul (Q i b) (v b))) =
      finSum F d (fun a => finSum F d (fun b => F.mul (F.mul (v a) (v b)) (F.mul (Q i a) (Q i b)))) := by
    intro i
    rw [← finSum_mul_right]
    apply finSum_congr
    intro a
    rw [← finSum_mul_left]
    apply finSum_congr
    intro b
    rw [F.mul_assoc, ← F.mul_assoc (v a) (Q i b) (v b), F.mul_comm (v a) (Q i b),
        F.mul_assoc (Q i b) (v a) (v b), ← F.mul_assoc, F.mul_comm (F.mul (Q i a) (Q i b))]
  rw [finSum_congr F d _ _ hexp, finSum_swap]
  apply finSum_congr
  intro a
  rw [finSum_swap]
  have hcol : ∀ b : Fin d,
      finSum F d (fun i => F.mul (F.mul (v a) (v b)) (F.mul (Q i a) (Q i b))) =
      if a = b then F.mul (v a) (v a) else F.zero := by
    intro b
    rw [finSum_mul_left]
    have hq := hQ a b
    unfold innerProd at hq
    rw [hq]
    by_cases hab : a = b
    · rw [ite_pos hab, ite_pos hab, hab, F.mul_one]
    · rw [ite_neg hab, ite_neg hab, F.mul_zero]
  rw [finSum_congr F d _ _ hcol]
  have heq := finSum_ite_eq F d a (fun b => F.mul (v b) (v b))
  have hmatch : finSum F d (fun b => if a = b then F.mul (v a) (v a) else F.zero) =
                finSum F d (fun b => if a = b then F.mul (v b) (v b) else F.zero) := by
    apply finSum_congr
    intro b
    by_cases hab : a = b
    · rw [ite_pos hab, ite_pos hab, hab]
    · rw [ite_neg hab, ite_neg hab]
  rw [hmatch, heq]

/-- Any orthogonal channel matrix `Q` over `F` preserves squared L2 norm over `ExtSqrt2 F`. -/
theorem orth_preserves_sqNorm_extSqrt2 (F : OrderedCharZeroField) (d : Nat)
    (Q : Fin d → Fin d → F.R) (hQ : IsOrthMat F d Q) (v : Fin d → ExtSqrt2 F) :
    sqNormE F d (matVecE F d Q v) = sqNormE F d v := by
  unfold sqNormE matVecE eSq
  have hexp : ∀ i : Fin d,
      eMul F (finSumE F d (fun a => eMul F (eOfF F (Q i a)) (v a)))
             (finSumE F d (fun b => eMul F (eOfF F (Q i b)) (v b))) =
      finSumE F d (fun a => finSumE F d (fun b =>
        eMul F (eMul F (v a) (v b)) (eOfF F (F.mul (Q i a) (Q i b))))) := by
    intro i
    rw [← finSumE_mul_right]
    apply finSumE_congr
    intro a
    rw [← finSumE_mul_left]
    apply finSumE_congr
    intro b
    rw [eMul_assoc, ← eMul_assoc F (v a) (eOfF F (Q i b)) (v b), eMul_comm F (v a) (eOfF F (Q i b)),
        eMul_assoc F (eOfF F (Q i b)) (v a) (v b), ← eMul_assoc,
        eOfF_mul, eMul_comm F (eOfF F (F.mul (Q i a) (Q i b)))]
  rw [finSumE_congr F d _ _ hexp, finSumE_swap]
  apply finSumE_congr
  intro a
  rw [finSumE_swap]
  have hcol : ∀ b : Fin d,
      finSumE F d (fun i => eMul F (eMul F (v a) (v b)) (eOfF F (F.mul (Q i a) (Q i b)))) =
      if a = b then eMul F (v a) (v a) else eZero F := by
    intro b
    rw [finSumE_mul_left, finSumE_ofF]
    have hq := hQ a b
    unfold innerProd at hq
    rw [hq]
    by_cases hab : a = b
    · rw [ite_pos hab, ite_pos hab, hab]
      exact eMul_one F (eMul F (v b) (v b))
    · rw [ite_neg hab, ite_neg hab]
      exact eMul_zero F (eMul F (v a) (v b))
  rw [finSumE_congr F d _ _ hcol]
  have heq := finSumE_ite_eq F d a (fun b => eMul F (v b) (v b))
  have hmatch : finSumE F d (fun b => if a = b then eMul F (v a) (v a) else eZero F) =
                finSumE F d (fun b => if a = b then eMul F (v b) (v b) else eZero F) := by
    apply finSumE_congr
    intro b
    by_cases hab : a = b
    · rw [ite_pos hab, ite_pos hab, hab]
    · rw [ite_neg hab, ite_neg hab]
  rw [hmatch, heq]

/-- Channel-summed `F`-valued harmonic bin energy for arbitrary periodic basis `(c, s)`. -/
def periodicBinEnergyF (F : OrderedCharZeroField) (P d : Nat)
    (c s : Fin P → F.R) (mu : Fin P → Fin d → F.R) : F.R :=
  F.add (sqNorm F d (fun j => finSum F P (fun n => F.mul (c n) (mu n j))))
        (sqNorm F d (fun j => finSum F P (fun n => F.mul (s n) (mu n j))))

/-- Channel-summed `ExtSqrt2 F`-valued harmonic bin energy (covers exact `P=8` DFT). -/
def periodicBinEnergyE (F : OrderedCharZeroField) (P d : Nat)
    (c s : Fin P → ExtSqrt2 F) (mu : Fin P → Fin d → F.R) : ExtSqrt2 F :=
  eAdd F (sqNormE F d (fun j => finSumE F P (fun n => eMul F (c n) (eOfF F (mu n j)))))
         (sqNormE F d (fun j => finSumE F P (fun n => eMul F (s n) (eOfF F (mu n j)))))

/-- Main Theorem 4.2a (`orth_channel_preserves_periodic_energy_F`):
    Any orthogonal channel transform `Q` preserves every `P=2, 4` rational DFT
    bin energy identically (`0` rotational warp before quantization). -/
theorem orth_channel_preserves_periodic_energy_F (F : OrderedCharZeroField) (P d : Nat)
    (Q : Fin d → Fin d → F.R) (hQ : IsOrthMat F d Q)
    (c s : Fin P → F.R) (mu : Fin P → Fin d → F.R) :
    periodicBinEnergyF F P d c s (fun n => matVecF F d Q (mu n)) =
      periodicBinEnergyF F P d c s mu := by
  unfold periodicBinEnergyF
  have hlin : ∀ (b : Fin P → F.R),
      (fun j => finSum F P (fun n => F.mul (b n) (matVecF F d Q (mu n) j))) =
      matVecF F d Q (fun a => finSum F P (fun n => F.mul (b n) (mu n a))) := by
    intro b
    funext j
    unfold matVecF
    rw [finSum_congr F P _ (fun n => finSum F d (fun a => F.mul (Q j a) (F.mul (b n) (mu n a))))
          (fun n => by
            rw [← finSum_mul_left]
            exact finSum_congr F d _ _ (fun a => by
              rw [← F.mul_assoc, F.mul_comm (b n) (Q j a), F.mul_assoc]))]
    rw [finSum_swap]
    exact finSum_congr F d _ _ (fun a => finSum_mul_left F (Q j a) P _)
  rw [hlin c, hlin s, orth_preserves_sqNorm_F F d Q hQ, orth_preserves_sqNorm_F F d Q hQ]

/-- Main Theorem 4.2b (`orth_channel_preserves_periodic_energy_extSqrt2`):
    Any orthogonal channel transform `Q` over `F` preserves every exact `P=8`
    `ExtSqrt2 F` DFT bin energy identically (`0` rotational warp). -/
theorem orth_channel_preserves_periodic_energy_extSqrt2 (F : OrderedCharZeroField) (P d : Nat)
    (Q : Fin d → Fin d → F.R) (hQ : IsOrthMat F d Q)
    (c s : Fin P → ExtSqrt2 F) (mu : Fin P → Fin d → F.R) :
    periodicBinEnergyE F P d c s (fun n => matVecF F d Q (mu n)) =
      periodicBinEnergyE F P d c s mu := by
  unfold periodicBinEnergyE
  have hlin : ∀ (b : Fin P → ExtSqrt2 F),
      (fun j => finSumE F P (fun n => eMul F (b n) (eOfF F (matVecF F d Q (mu n) j)))) =
      matVecE F d Q (fun a => finSumE F P (fun n => eMul F (b n) (eOfF F (mu n a)))) := by
    intro b
    funext j
    unfold matVecF matVecE
    rw [finSumE_congr F P _ (fun n => finSumE F d (fun a => eMul F (eOfF F (Q j a)) (eMul F (b n) (eOfF F (mu n a)))))
          (fun n => by
            rw [← finSumE_ofF, ← finSumE_mul_left]
            exact finSumE_congr F d _ _ (fun a => by
              rw [← eOfF_mul, ← eMul_assoc, eMul_comm F (b n) (eOfF F (Q j a)), eMul_assoc]))]
    rw [finSumE_swap]
    exact finSumE_congr F d _ _ (fun a => finSumE_mul_left F (eOfF F (Q j a)) P _)
  rw [hlin c, hlin s, orth_preserves_sqNorm_extSqrt2 F d Q hQ, orth_preserves_sqNorm_extSqrt2 F d Q hQ]

/-- Exact normalized `Block-H4` (`H_4 / 2`) Hadamard matrix over `F`. -/
def h4Sign (i j : Fin 4) : Bool :=
  (((i.val / 2) * (j.val / 2) + (i.val % 2) * (j.val % 2)) % 2) == 0

def h4Mat (F : OrderedCharZeroField) (i j : Fin 4) : F.R :=
  if h4Sign i j then F.half else F.neg F.half

theorem h4Mat_orthogonal (F : OrderedCharZeroField) : IsOrthMat F 4 (h4Mat F) := by
  have hq : F.add (F.add (F.add (F.mul F.half F.half) (F.mul F.half F.half))
                         (F.mul F.half F.half)) (F.mul F.half F.half) = F.one := by
    rw [← F.two_mul_eq_add (F.mul F.half F.half), field_two_mul_half_sq,
        F.add_assoc, ← F.two_mul_eq_add (F.mul F.half F.half), field_two_mul_half_sq,
        field_half_add_half]
  have h1 : F.mul F.half (F.neg F.half) = F.neg (F.mul F.half F.half) := F.mul_neg F.half F.half
  have h2 : F.mul (F.neg F.half) F.half = F.neg (F.mul F.half F.half) := F.neg_mul F.half F.half
  have h3 : F.mul (F.neg F.half) (F.neg F.half) = F.mul F.half F.half := F.neg_mul_neg F.half F.half
  have hzA : ∀ x : F.R, F.add (F.add (F.add x (F.neg x)) x) (F.neg x) = F.zero := by
    intro x; rw [F.add_neg, F.zero_add, F.add_neg]
  have hzB : ∀ x : F.R, F.add (F.add (F.add x x) (F.neg x)) (F.neg x) = F.zero := by
    intro x; rw [F.add_assoc x x (F.neg x), F.add_neg, F.add_zero, F.add_neg]
  have hzC : ∀ x : F.R, F.add (F.add (F.add x (F.neg x)) (F.neg x)) x = F.zero := by
    intro x; rw [F.add_neg, F.zero_add, F.neg_add]
  intro a b
  refine fin4_ind (fun a => innerProd F 4 (fun i => h4Mat F i a) (fun i => h4Mat F i b) = if a = b then F.one else F.zero) ?_ ?_ ?_ ?_ a
  · refine fin4_ind (fun b => innerProd F 4 (fun i => h4Mat F i ⟨0, by decide⟩) (fun i => h4Mat F i b) = if ⟨0, by decide⟩ = b then F.one else F.zero) ?_ ?_ ?_ ?_ b
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half F.half)) (F.mul F.half F.half)) (F.mul F.half F.half) = F.one; rw [F.zero_add, hq]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half (F.neg F.half))) (F.mul F.half F.half)) (F.mul F.half (F.neg F.half)) = F.zero; rw [F.zero_add, h1, hzA]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half F.half)) (F.mul F.half (F.neg F.half))) (F.mul F.half (F.neg F.half)) = F.zero; rw [F.zero_add, h1, hzB]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half (F.neg F.half))) (F.mul F.half (F.neg F.half))) (F.mul F.half F.half) = F.zero; rw [F.zero_add, h1, hzC]
  · refine fin4_ind (fun b => innerProd F 4 (fun i => h4Mat F i ⟨1, by decide⟩) (fun i => h4Mat F i b) = if ⟨1, by decide⟩ = b then F.one else F.zero) ?_ ?_ ?_ ?_ b
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half)) (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half) = F.zero; rw [F.zero_add, h2, hzA]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half)) = F.one; rw [F.zero_add, h3, hq]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half)) (F.mul F.half (F.neg F.half))) (F.mul (F.neg F.half) (F.neg F.half)) = F.zero; rw [F.zero_add, h1, h2, h3, hzC]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul F.half (F.neg F.half))) (F.mul (F.neg F.half) F.half) = F.zero; rw [F.zero_add, h1, h2, h3, hzB]
  · refine fin4_ind (fun b => innerProd F 4 (fun i => h4Mat F i ⟨2, by decide⟩) (fun i => h4Mat F i b) = if ⟨2, by decide⟩ = b then F.one else F.zero) ?_ ?_ ?_ ?_ b
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half)) (F.mul (F.neg F.half) F.half) = F.zero; rw [F.zero_add, h2, hzB]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half (F.neg F.half))) (F.mul (F.neg F.half) F.half)) (F.mul (F.neg F.half) (F.neg F.half)) = F.zero; rw [F.zero_add, h1, h2, h3, hzC]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul (F.neg F.half) (F.neg F.half)) = F.one; rw [F.zero_add, h3, hq]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul F.half (F.neg F.half))) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul (F.neg F.half) F.half) = F.zero; rw [F.zero_add, h1, h2, h3, hzA]
  · refine fin4_ind (fun b => innerProd F 4 (fun i => h4Mat F i ⟨3, by decide⟩) (fun i => h4Mat F i b) = if ⟨3, by decide⟩ = b then F.one else F.zero) ?_ ?_ ?_ ?_ b
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half)) (F.mul (F.neg F.half) F.half)) (F.mul F.half F.half) = F.zero; rw [F.zero_add, h2, hzC]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul (F.neg F.half) F.half)) (F.mul F.half (F.neg F.half)) = F.zero; rw [F.zero_add, h1, h2, h3, hzB]
    · rw [ite_neg (fin_ne_of_val (by decide))]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul F.half (F.neg F.half)) = F.zero; rw [F.zero_add, h1, h2, h3, hzA]
    · rw [ite_pos rfl]; change F.add (F.add (F.add (F.add F.zero (F.mul F.half F.half)) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul (F.neg F.half) (F.neg F.half))) (F.mul F.half F.half) = F.one; rw [F.zero_add, h3, hq]

/-- Normalized Sylvester `H_16 / 4 = (H_4 / 2) otimes (H_4 / 2)` over `F`. -/
def h16Mat (F : OrderedCharZeroField) (i j : Fin 16) : F.R :=
  F.mul (h4Mat F ⟨i.val / 4, by omega⟩ ⟨j.val / 4, by omega⟩)
        (h4Mat F ⟨i.val % 4, by omega⟩ ⟨j.val % 4, by omega⟩)

theorem finSum16_split4x4 (F : OrderedCharZeroField) (f : Fin 16 → F.R) :
    finSum F 16 f =
      finSum F 4 (fun q => finSum F 4 (fun r => f ⟨4 * q.val + r.val, by omega⟩)) := by
  have hadd4 : ∀ s a b c d : F.R,
      F.add s (F.add (F.add (F.add a b) c) d) = F.add (F.add (F.add (F.add s a) b) c) d := by
    intro s a b c d
    rw [← F.add_assoc s (F.add (F.add a b) c) d,
        ← F.add_assoc s (F.add a b) c,
        ← F.add_assoc s a b]
  change F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add (F.add F.zero
    (f ⟨0, by decide⟩)) (f ⟨1, by decide⟩)) (f ⟨2, by decide⟩)) (f ⟨3, by decide⟩))
    (f ⟨4, by decide⟩)) (f ⟨5, by decide⟩)) (f ⟨6, by decide⟩)) (f ⟨7, by decide⟩))
    (f ⟨8, by decide⟩)) (f ⟨9, by decide⟩)) (f ⟨10, by decide⟩)) (f ⟨11, by decide⟩))
    (f ⟨12, by decide⟩)) (f ⟨13, by decide⟩)) (f ⟨14, by decide⟩)) (f ⟨15, by decide⟩) =
    F.add (F.add (F.add (F.add F.zero
      (F.add (F.add (F.add (F.add F.zero (f ⟨0, by decide⟩)) (f ⟨1, by decide⟩)) (f ⟨2, by decide⟩)) (f ⟨3, by decide⟩)))
      (F.add (F.add (F.add (F.add F.zero (f ⟨4, by decide⟩)) (f ⟨5, by decide⟩)) (f ⟨6, by decide⟩)) (f ⟨7, by decide⟩)))
      (F.add (F.add (F.add (F.add F.zero (f ⟨8, by decide⟩)) (f ⟨9, by decide⟩)) (f ⟨10, by decide⟩)) (f ⟨11, by decide⟩)))
      (F.add (F.add (F.add (F.add F.zero (f ⟨12, by decide⟩)) (f ⟨13, by decide⟩)) (f ⟨14, by decide⟩)) (f ⟨15, by decide⟩))
  rw [F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add]
  rw [hadd4, hadd4, hadd4]

theorem h16Mat_orthogonal (F : OrderedCharZeroField) : IsOrthMat F 16 (h16Mat F) := by
  intro a b
  unfold innerProd
  rw [finSum16_split4x4]
  have hfactor : ∀ q : Fin 4,
      finSum F 4 (fun r => F.mul (h16Mat F ⟨4 * q.val + r.val, by omega⟩ a)
                                 (h16Mat F ⟨4 * q.val + r.val, by omega⟩ b)) =
      F.mul (F.mul (h4Mat F q ⟨a.val / 4, by omega⟩) (h4Mat F q ⟨b.val / 4, by omega⟩))
            (innerProd F 4 (fun r => h4Mat F r ⟨a.val % 4, by omega⟩)
                           (fun r => h4Mat F r ⟨b.val % 4, by omega⟩)) := by
    intro q
    unfold innerProd
    rw [← finSum_mul_left]
    apply finSum_congr
    intro r
    unfold h16Mat
    have hdiv : (4 * q.val + r.val) / 4 = q.val := by have hr := r.isLt; omega
    have hmod : (4 * q.val + r.val) % 4 = r.val := by have hr := r.isLt; omega
    have hqeq : (⟨(4 * q.val + r.val) / 4, by omega⟩ : Fin 4) = q := Fin.ext hdiv
    have hreq : (⟨(4 * q.val + r.val) % 4, by omega⟩ : Fin 4) = r := Fin.ext hmod
    rw [hqeq, hreq]
    rw [F.mul_assoc, ← F.mul_assoc (h4Mat F r ⟨a.val % 4, by omega⟩) (h4Mat F q ⟨b.val / 4, by omega⟩),
        F.mul_comm (h4Mat F r ⟨a.val % 4, by omega⟩) (h4Mat F q ⟨b.val / 4, by omega⟩),
        F.mul_assoc (h4Mat F q ⟨b.val / 4, by omega⟩), ← F.mul_assoc]
  rw [finSum_congr F 4 _ _ hfactor, finSum_mul_right]
  change F.mul (innerProd F 4 (fun q => h4Mat F q ⟨a.val / 4, by omega⟩) (fun q => h4Mat F q ⟨b.val / 4, by omega⟩))
               (innerProd F 4 (fun r => h4Mat F r ⟨a.val % 4, by omega⟩) (fun r => h4Mat F r ⟨b.val % 4, by omega⟩)) =
         if a = b then F.one else F.zero
  rw [h4Mat_orthogonal F ⟨a.val / 4, by omega⟩ ⟨b.val / 4, by omega⟩,
      h4Mat_orthogonal F ⟨a.val % 4, by omega⟩ ⟨b.val % 4, by omega⟩]
  by_cases hab : a = b
  · rw [ite_pos hab, hab, ite_pos rfl, ite_pos rfl, F.one_mul]
  · rw [ite_neg hab]
    by_cases hq : (⟨a.val / 4, by omega⟩ : Fin 4) = ⟨b.val / 4, by omega⟩
    · have hrne : (⟨a.val % 4, by omega⟩ : Fin 4) ≠ ⟨b.val % 4, by omega⟩ := by
        intro hr
        have hqv : a.val / 4 = b.val / 4 := congrArg Fin.val hq
        have hrv : a.val % 4 = b.val % 4 := congrArg Fin.val hr
        exact hab (Fin.ext (by omega))
      rw [ite_pos hq, ite_neg hrne, F.mul_zero]
    · rw [ite_neg hq, F.zero_mul]

/-- Main Theorem 4.2 (`hadamard_parseval_periodic_invariance`):
    Both `Block-H4` (`H_4/2` on `d=4`) and `Sylvester H_16` (`H_16/4` on `d=16`)
    preserve ALL `P=2, 4` rational DFT bin energies and ALL `P=8` `ExtSqrt2 F`
    DFT bin energies identically before quantization (`0` rotational warp). -/
theorem hadamard_parseval_periodic_invariance (F : OrderedCharZeroField) :
    (∀ (k : Fin 4) (mu4 : Fin 4 → Fin 4 → F.R),
      periodicBinEnergyF F 4 4 (cos4 F k) (sin4 F k) (fun n => matVecF F 4 (h4Mat F) (mu4 n)) =
      periodicBinEnergyF F 4 4 (cos4 F k) (sin4 F k) mu4) ∧
    (∀ (k : Fin 8) (mu4 : Fin 8 → Fin 4 → F.R),
      periodicBinEnergyE F 8 4 (cos8 F k) (sin8 F k) (fun n => matVecF F 4 (h4Mat F) (mu4 n)) =
      periodicBinEnergyE F 8 4 (cos8 F k) (sin8 F k) mu4) ∧
    (∀ (k : Fin 4) (mu16 : Fin 4 → Fin 16 → F.R),
      periodicBinEnergyF F 4 16 (cos4 F k) (sin4 F k) (fun n => matVecF F 16 (h16Mat F) (mu16 n)) =
      periodicBinEnergyF F 4 16 (cos4 F k) (sin4 F k) mu16) ∧
    (∀ (k : Fin 8) (mu16 : Fin 8 → Fin 16 → F.R),
      periodicBinEnergyE F 8 16 (cos8 F k) (sin8 F k) (fun n => matVecF F 16 (h16Mat F) (mu16 n)) =
      periodicBinEnergyE F 8 16 (cos8 F k) (sin8 F k) mu16) :=
  ⟨fun k mu4 => orth_channel_preserves_periodic_energy_F F 4 4 (h4Mat F) (h4Mat_orthogonal F) (cos4 F k) (sin4 F k) mu4,
   fun k mu4 => orth_channel_preserves_periodic_energy_extSqrt2 F 8 4 (h4Mat F) (h4Mat_orthogonal F) (cos8 F k) (sin8 F k) mu4,
   fun k mu16 => orth_channel_preserves_periodic_energy_F F 4 16 (h16Mat F) (h16Mat_orthogonal F) (cos4 F k) (sin4 F k) mu16,
   fun k mu16 => orth_channel_preserves_periodic_energy_extSqrt2 F 8 16 (h16Mat F) (h16Mat_orthogonal F) (cos8 F k) (sin8 F k) mu16⟩

-- ==========================================================================
-- Part 3: Cauchy-Schwarz Post-Quantization DFT Power Distortion Bounds
-- ==========================================================================

/-- Main Theorem 4.3 (`quantization_dft_perturbation_bound`):
    Exact squared-norm perturbation identity and two-sided Cauchy-Schwarz upper
    and lower bounds on post-quantization DFT power distortion:
    for any signal mode `A`, quantization error mode `E`, and nonnegative bounds
    `MA, ME` with `||A||^2 <= MA^2` and `||E||^2 <= ME^2`:
    (1) `||A + E||^2 - ||A||^2 = 2 <A, E> + ||E||^2`;
    (2) `(||A + E||^2 - ||A||^2 - ||E||^2)^2 <= 4 ||A||^2 ||E||^2`;
    (3) `-(2 MA ME + ||E||^2) <= ||A + E||^2 - ||A||^2 <= 2 MA ME + ||E||^2`. -/
theorem quantization_dft_perturbation_bound (F : OrderedCharZeroField) (m : Nat)
    (A E : Fin m → F.R) (MA ME : F.R)
    (hMA_nn : F.le F.zero MA) (hME_nn : F.le F.zero ME)
    (hA_bd : F.le (sqNorm F m A) (F.sq MA))
    (hE_bd : F.le (sqNorm F m E) (F.sq ME)) :
    F.sub (sqNorm F m (fun i => F.add (A i) (E i))) (sqNorm F m A) =
      F.add (F.mul (F.ofNat 2) (innerProd F m A E)) (sqNorm F m E) ∧
    F.le (F.sq (F.sub (F.sub (sqNorm F m (fun i => F.add (A i) (E i))) (sqNorm F m A)) (sqNorm F m E)))
         (F.mul (F.ofNat 4) (F.mul (sqNorm F m A) (sqNorm F m E))) ∧
    F.le (F.neg (F.add (F.mul (F.ofNat 2) (F.mul MA ME)) (sqNorm F m E)))
         (F.sub (sqNorm F m (fun i => F.add (A i) (E i))) (sqNorm F m A)) ∧
    F.le (F.sub (sqNorm F m (fun i => F.add (A i) (E i))) (sqNorm F m A))
         (F.add (F.mul (F.ofNat 2) (F.mul MA ME)) (sqNorm F m E)) := by
  have hid : F.sub (sqNorm F m (fun i => F.add (A i) (E i))) (sqNorm F m A) =
             F.add (F.mul (F.ofNat 2) (innerProd F m A E)) (sqNorm F m E) := by
    rw [sqNorm_add]
    unfold OrderedCharZeroField.sub
    rw [F.add_assoc (sqNorm F m A),
        F.add_comm (sqNorm F m A) (F.add (F.mul (F.ofNat 2) (innerProd F m A E)) (sqNorm F m E)),
        F.add_assoc, F.add_neg, F.add_zero]
  have hcs := cauchy_schwarz_sq F m A E
  have h4eq : F.sq (F.ofNat 2) = F.ofNat 4 := by
    unfold OrderedCharZeroField.sq
    rw [F.two_mul_eq_add (F.ofNat 2)]
    change F.add (F.add (F.add F.zero F.one) F.one) (F.add (F.add F.zero F.one) F.one) =
           F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one
    rw [F.zero_add, ← F.add_assoc]
  have h4cs : F.le (F.sq (F.mul (F.ofNat 2) (innerProd F m A E)))
                   (F.mul (F.ofNat 4) (F.mul (sqNorm F m A) (sqNorm F m E))) := by
    have hsq2 : F.sq (F.mul (F.ofNat 2) (innerProd F m A E)) =
                F.mul (F.ofNat 4) (F.sq (innerProd F m A E)) := by
      rw [← h4eq]
      unfold OrderedCharZeroField.sq
      rw [F.mul_assoc, ← F.mul_assoc (innerProd F m A E) (F.ofNat 2),
          F.mul_comm (innerProd F m A E) (F.ofNat 2), F.mul_assoc (F.ofNat 2), ← F.mul_assoc]
    rw [hsq2]
    exact F.le_mul_of_nonneg_left (F.ofNat 4) _ _ (Or.inl (F.ofNat_pos 3)) hcs
  have hprod_bd : F.le (F.mul (sqNorm F m A) (sqNorm F m E)) (F.sq (F.mul MA ME)) := by
    have h1 := F.le_mul_of_nonneg_right (sqNorm F m E) _ _ (sqNorm_nonneg F m E) hA_bd
    have h2 := F.le_mul_of_nonneg_left (F.sq MA) _ _ (F.sq_nonneg MA) hE_bd
    have h3 := F.le_trans _ _ _ h1 h2
    have hsqM : F.mul (F.sq MA) (F.sq ME) = F.sq (F.mul MA ME) := by
      unfold OrderedCharZeroField.sq
      rw [F.mul_assoc, ← F.mul_assoc MA ME ME, F.mul_comm (F.mul MA ME) ME, ← F.mul_assoc]
    rw [← hsqM]
    exact h3
  have hcross_sq : F.le (F.sq (innerProd F m A E)) (F.sq (F.mul MA ME)) :=
    F.le_trans _ _ _ hcs hprod_bd
  have hcross_abs := F.sq_le_sq_iff_abs_le (innerProd F m A E) (F.mul MA ME)
    (F.mul_nonneg MA ME hMA_nn hME_nn) hcross_sq
  have h2_hi : F.le (F.mul (F.ofNat 2) (innerProd F m A E)) (F.mul (F.ofNat 2) (F.mul MA ME)) :=
    F.le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl (F.ofNat_pos 1)) hcross_abs.2
  have h2_lo : F.le (F.neg (F.mul (F.ofNat 2) (F.mul MA ME))) (F.mul (F.ofNat 2) (innerProd F m A E)) := by
    have h := F.le_mul_of_nonneg_left (F.ofNat 2) _ _ (Or.inl (F.ofNat_pos 1)) hcross_abs.1
    rw [F.mul_neg] at h
    exact h
  refine ⟨hid, ?_, ?_, ?_⟩
  · rw [hid, F.add_sub_cancel]
    exact h4cs
  · rw [hid, F.neg_add_distrib]
    have hEnn := sqNorm_nonneg F m E
    have hnegE_le_E : F.le (F.neg (sqNorm F m E)) (sqNorm F m E) := by
      have h1 := F.neg_le_neg F.zero (sqNorm F m E) hEnn
      rw [F.neg_zero] at h1
      exact F.le_trans _ F.zero _ h1 hEnn
    exact F.add_le_add _ _ _ _ h2_lo hnegE_le_E
  · rw [hid]
    exact F.le_add_right _ _ (sqNorm F m E) h2_hi

-- ==========================================================================
-- Part 4: Dyadic Grid Exactness vs. Non-Aligned Cross-Harmonic Leakage
-- ==========================================================================

/-- Aligned dyadic/uniform grid quantization preserves every grid-aligned signal
    with exact `0` error and exact `0` cross-harmonic DFT distortion. -/
theorem dyadic_grid_quant_exact_zero_error (step : QRat) (hstep : step ≠ qZero)
    (k : Fin 8 → Int) :
    (∀ n : Fin 8, qUniformFloorQuant step (qMul (qOfInt (k n)) step) = qMul (qOfInt (k n)) step) ∧
    (∀ freq : Fin 8,
      dft8BinEnergy qField freq (fun n => qUniformFloorQuant step (qMul (qOfInt (k n)) step)) =
      dft8BinEnergy qField freq (fun n => qMul (qOfInt (k n)) step)) := by
  have hpt : ∀ n : Fin 8, qUniformFloorQuant step (qMul (qOfInt (k n)) step) = qMul (qOfInt (k n)) step :=
    fun n => qUniformFloorQuant_grid_exact step hstep (k n)
  exact ⟨hpt, fun freq => congrArg (dft8BinEnergy qField freq) (funext hpt)⟩

/-- Pure odd-harmonic (`P=8`) rational signal `(3, 1, 1, 0, -3, -1, -1, 0)` with
    zero `P=4` (`k=2`) and zero `P=2` (`k=4`) DFT energy. -/
def pureP8Signal : Fin 8 → QRat
  | ⟨0, _⟩ => qOfInt 3
  | ⟨1, _⟩ => qOfInt 1
  | ⟨2, _⟩ => qOfInt 1
  | ⟨3, _⟩ => qOfInt 0
  | ⟨4, _⟩ => qOfInt (-3)
  | ⟨5, _⟩ => qOfInt (-1)
  | ⟨6, _⟩ => qOfInt (-1)
  | ⟨7, _⟩ => qOfInt 0

def pureP8GridIdx : Fin 8 → Int
  | ⟨0, _⟩ => 3
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 1
  | ⟨3, _⟩ => 0
  | ⟨4, _⟩ => -3
  | ⟨5, _⟩ => -1
  | ⟨6, _⟩ => -1
  | ⟨7, _⟩ => 0

/-- Exact `P=4` (`k=2`) and `P=2` (`k=4`) bin energies of a length-8 signal over `qField`. -/
def p8HarmonicK2Energy (x : Fin 8 → QRat) : QRat :=
  let c2 := qAdd (qAdd (qAdd (x ⟨0, by decide⟩) (qNeg (x ⟨2, by decide⟩))) (x ⟨4, by decide⟩)) (qNeg (x ⟨6, by decide⟩))
  let s2 := qAdd (qAdd (qAdd (x ⟨1, by decide⟩) (qNeg (x ⟨3, by decide⟩))) (x ⟨5, by decide⟩)) (qNeg (x ⟨7, by decide⟩))
  qAdd (qMul c2 c2) (qMul s2 s2)

def p8HarmonicK4Energy (x : Fin 8 → QRat) : QRat :=
  let c4 := qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (x ⟨0, by decide⟩) (qNeg (x ⟨1, by decide⟩))) (x ⟨2, by decide⟩)) (qNeg (x ⟨3, by decide⟩))) (x ⟨4, by decide⟩)) (qNeg (x ⟨5, by decide⟩))) (x ⟨6, by decide⟩)) (qNeg (x ⟨7, by decide⟩))
  qMul c4 c4

/-- Main Theorem 4.4 (`nonaligned_quant_cross_harmonic_leakage_witness_q`):
    The pure odd-harmonic (`P=8`) signal `(3, 1, 1, 0, -3, -1, -1, 0)` has:
    - Exact `0` `P=4` (`k=2`) and `0` `P=2` (`k=4`) energy before quantization;
    - Exact `0` error and `0` leakage under aligned dyadic grid `step = 1`;
    - Exact nonzero simultaneous cross-harmonic leakage into BOTH `P=4` (`E_2 = 4 > 0`)
      AND `P=2` (`E_4 = 4 > 0`) under non-aligned floor grid `step = 2`! -/
theorem nonaligned_quant_cross_harmonic_leakage_witness_q :
    p8HarmonicK2Energy pureP8Signal = qZero ∧
    p8HarmonicK4Energy pureP8Signal = qZero ∧
    p8HarmonicK2Energy (fun n => qUniformFloorQuant qOne (pureP8Signal n)) = qZero ∧
    p8HarmonicK4Energy (fun n => qUniformFloorQuant qOne (pureP8Signal n)) = qZero ∧
    p8HarmonicK2Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n)) = qOfInt 4 ∧
    p8HarmonicK4Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n)) = qOfInt 4 ∧
    qField.lt qZero (p8HarmonicK2Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n))) ∧
    qField.lt qZero (p8HarmonicK4Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n))) := by
  have hk2_clean : p8HarmonicK2Energy pureP8Signal = qZero := by
    unfold p8HarmonicK2Energy pureP8Signal
    apply qMk_eq_of_cross; decide
  have hk4_clean : p8HarmonicK4Energy pureP8Signal = qZero := by
    unfold p8HarmonicK4Energy pureP8Signal
    apply qMk_eq_of_cross; decide
  have halign : (fun n => qUniformFloorQuant qOne (pureP8Signal n)) = pureP8Signal := by
    funext n
    have hpt : pureP8Signal n = qMul (qOfInt (pureP8GridIdx n)) qOne := by
      refine fin8_ind (fun n => pureP8Signal n = qMul (qOfInt (pureP8GridIdx n)) qOne) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ n
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
      · apply qMk_eq_of_cross; decide
    rw [hpt]
    exact qUniformFloorQuant_grid_exact qOne (qField.ne_zero_of_lt_pos qOne qField.zero_lt_one) (pureP8GridIdx n)
  have hinv2 : qField.inv (qOfInt 2) = qMk 1 2 (by decide) :=
    qInv_mk_pos 2 1 (by decide) (by decide)
  have hq2_eval : ∀ (k : Int),
      qUniformFloorQuant (qOfInt 2) (qOfInt k) = qOfInt (Int.ediv k 2 * 2) := by
    intro k
    unfold qUniformFloorQuant OrderedCharZeroField.div
    rw [hinv2]
    change qMul (qOfInt (qFloorInt (qMk (k * 1) (1 * 2) (by decide)))) (qOfInt 2) = qOfInt (Int.ediv k 2 * 2)
    rw [qFloorInt_mk, Int.mul_one]
    apply qMk_eq_of_cross
    change (Int.ediv k 2 * 2) * (1 : Int) = (Int.ediv k 2 * 2) * (1 : Int)
    rfl
  have hk2_warp : p8HarmonicK2Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n)) = qOfInt 4 := by
    change qAdd (qMul (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 3)) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 1))))
                                  (qUniformFloorQuant (qOfInt 2) (qOfInt (-3)))) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt (-1)))))
                      (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 3)) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 1))))
                                  (qUniformFloorQuant (qOfInt 2) (qOfInt (-3)))) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt (-1))))))
                (qMul (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 1)) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                                  (qUniformFloorQuant (qOfInt 2) (qOfInt (-1)))) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                      (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 1)) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                                  (qUniformFloorQuant (qOfInt 2) (qOfInt (-1)))) (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))) = qOfInt 4
    rw [hq2_eval 3, hq2_eval 1, hq2_eval 0, hq2_eval (-3), hq2_eval (-1)]
    apply qMk_eq_of_cross; decide
  have hk4_warp : p8HarmonicK4Energy (fun n => qUniformFloorQuant (qOfInt 2) (pureP8Signal n)) = qOfInt 4 := by
    change qMul (qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 3))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 1))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt 1)))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt (-3))))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt (-1)))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt (-1))))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                (qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (qAdd (qUniformFloorQuant (qOfInt 2) (qOfInt 3))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 1))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt 1)))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt (-3))))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt (-1)))))
                    (qUniformFloorQuant (qOfInt 2) (qOfInt (-1))))
                    (qNeg (qUniformFloorQuant (qOfInt 2) (qOfInt 0)))) = qOfInt 4
    rw [hq2_eval 3, hq2_eval 1, hq2_eval 0, hq2_eval (-3), hq2_eval (-1)]
    apply qMk_eq_of_cross; decide
  refine ⟨hk2_clean, hk4_clean, ?_, ?_, hk2_warp, hk4_warp, ?_, ?_⟩
  · rw [halign]; exact hk2_clean
  · rw [halign]; exact hk4_clean
  · rw [hk2_warp]; exact qMk_lt_of_cross 0 4 1 1 (by decide) (by decide) (by decide)
  · rw [hk4_warp]; exact qMk_lt_of_cross 0 4 1 1 (by decide) (by decide) (by decide)

-- ==========================================================================
-- Part 5: Outlier Group Variance Amplification & R5 Protected Control (`R5_S4`)
-- ==========================================================================

/-- Uniform symmetric group quantization step `Delta = maxMag / halfRange`. -/
def groupQuantStep (F : OrderedCharZeroField) (maxMag halfRange : F.R) : F.R :=
  F.div maxMag halfRange

/-- Worst-case per-coordinate squared quantization error `(Delta / 2)^2`. -/
def groupQuantSqError (F : OrderedCharZeroField) (maxMag halfRange : F.R) : F.R :=
  F.sq (F.div (groupQuantStep F maxMag halfRange) (F.ofNat 2))

/-- Main Theorem 4.5 (`outlier_group_variance_amplification`):
    Inside a uniform symmetric quantization group of half-range `L > 0`, a
    single outlier coordinate of magnitude `M > sigma > 0` inflates the group
    step size `Delta_g = M/L` and scales both squared step size and squared
    worst-case quantization error on in-group low-variance harmonics of scale
    `sigma` by exact factor `(M / sigma)^2 > 1`. -/
theorem outlier_group_variance_amplification (F : OrderedCharZeroField)
    (M sigma L : F.R)
    (hM : F.lt F.zero M) (hS : F.lt F.zero sigma) (hL : F.lt F.zero L)
    (hgt : F.lt sigma M) :
    F.div (F.sq (groupQuantStep F M L)) (F.sq (groupQuantStep F sigma L)) =
      F.sq (F.div M sigma) ∧
    F.div (groupQuantSqError F M L) (groupQuantSqError F sigma L) =
      F.sq (F.div M sigma) ∧
    F.lt F.one (F.sq (F.div M sigma)) ∧
    F.lt (groupQuantSqError F sigma L) (groupQuantSqError F M L) := by
  have hMne := F.ne_zero_of_lt_pos M hM
  have hSne := F.ne_zero_of_lt_pos sigma hS
  have hLne := F.ne_zero_of_lt_pos L hL
  have h2pos : F.lt F.zero (F.ofNat 2) := F.ofNat_pos 1
  have h2ne := F.ofNat_ne_zero 1
  have hsq_div : ∀ a b : F.R, b ≠ F.zero → F.sq (F.div a b) = F.div (F.sq a) (F.sq b) := by
    intro a b hb
    unfold OrderedCharZeroField.sq
    exact F.div_mul_div a b a b hb hb
  have hL2ne : F.sq L ≠ F.zero := F.mul_ne_zero L L hLne hLne
  have hS2ne : F.sq sigma ≠ F.zero := F.mul_ne_zero sigma sigma hSne hSne
  have hstep_ratio : F.div (F.sq (groupQuantStep F M L)) (F.sq (groupQuantStep F sigma L)) =
                     F.sq (F.div M sigma) := by
    unfold groupQuantStep
    rw [hsq_div M L hLne, hsq_div sigma L hLne, F.div_div_cancel (F.sq M) (F.sq sigma) (F.sq L) hS2ne hL2ne,
        ← hsq_div M sigma hSne]
  have h4ne : F.sq (F.ofNat 2) ≠ F.zero := F.mul_ne_zero _ _ h2ne h2ne
  have hSstep_ne : F.sq (groupQuantStep F sigma L) ≠ F.zero := by
    unfold groupQuantStep
    have hp := F.div_pos sigma L hS hL
    exact F.ne_zero_of_lt_pos _ (F.sq_pos_of_ne_zero _ (F.ne_zero_of_lt_pos _ hp))
  have herr_ratio : F.div (groupQuantSqError F M L) (groupQuantSqError F sigma L) =
                    F.sq (F.div M sigma) := by
    unfold groupQuantSqError
    rw [hsq_div _ (F.ofNat 2) h2ne, hsq_div _ (F.ofNat 2) h2ne,
        F.div_div_cancel _ _ (F.sq (F.ofNat 2)) hSstep_ne h4ne, hstep_ratio]
  have hgt1 : F.lt F.one (F.div M sigma) := by
    have hm := F.lt_mul_of_pos_right (F.inv sigma) sigma M (F.inv_pos sigma hS) hgt
    rw [F.mul_inv_cancel sigma hSne] at hm
    exact hm
  have hsq_gt1 : F.lt F.one (F.sq (F.div M sigma)) := by
    have hrpos := F.div_pos M sigma hM hS
    have hm1 := F.lt_mul_of_pos_left (F.div M sigma) F.one (F.div M sigma) hrpos hgt1
    rw [F.mul_one] at hm1
    exact F.lt_trans F.one (F.div M sigma) (F.sq (F.div M sigma)) hgt1 hm1
  have herr_pos_s : F.lt F.zero (groupQuantSqError F sigma L) := by
    unfold groupQuantSqError groupQuantStep
    have hp := F.div_pos (F.div sigma L) (F.ofNat 2) (F.div_pos sigma L hS hL) h2pos
    exact F.sq_pos_of_ne_zero _ (F.ne_zero_of_lt_pos _ hp)
  have herr_lt : F.lt (groupQuantSqError F sigma L) (groupQuantSqError F M L) := by
    have hm := F.lt_mul_of_pos_right (groupQuantSqError F sigma L) F.one (F.sq (F.div M sigma)) herr_pos_s hsq_gt1
    rw [F.one_mul, ← herr_ratio, F.div_mul_cancel _ _ (F.ne_zero_of_lt_pos _ herr_pos_s)] at hm
    exact hm
  exact ⟨hstep_ratio, herr_ratio, hsq_gt1, herr_lt⟩

/-- Protected post-normalization scale when a `10x` outlier channel is rescaled
    by its dynamic scale factor `10`, matching the baseline group scale `sigma = 1`. -/
def outlierProtectedM : QRat := qField.div (qOfInt 10) (qOfInt 10)

/-- Concrete rational outlier amplification witness (`M = 10, sigma = 1, L = 7`:
    100x squared error amplification) plus R5 protected control (`M_prot = 10 / 10 = sigma = 1`:
    exact `1x` ratio, zero amplification!). -/
theorem outlier_amplification_and_protected_control_witness_q :
    qField.div (groupQuantSqError qField (qOfInt 10) (qOfInt 7))
               (groupQuantSqError qField qOne (qOfInt 7)) = qOfInt 100 ∧
    qField.lt qOne (qField.div (groupQuantSqError qField (qOfInt 10) (qOfInt 7))
                               (groupQuantSqError qField qOne (qOfInt 7))) ∧
    outlierProtectedM = qOne ∧
    qField.div (groupQuantSqError qField outlierProtectedM (qOfInt 7))
               (groupQuantSqError qField qOne (qOfInt 7)) = qOne := by
  have h10 : qField.lt qZero (qOfInt 10) := qMk_lt_of_cross 0 10 1 1 (by decide) (by decide) (by decide)
  have h1 : qField.lt qZero qOne := qField.zero_lt_one
  have h7 : qField.lt qZero (qOfInt 7) := qMk_lt_of_cross 0 7 1 1 (by decide) (by decide) (by decide)
  have hlt : qField.lt qOne (qOfInt 10) := qMk_lt_of_cross 1 10 1 1 (by decide) (by decide) (by decide)
  have hamp := outlier_group_variance_amplification qField (qOfInt 10) qOne (qOfInt 7) h10 h1 h7 hlt
  have h100 : qField.sq (qField.div (qOfInt 10) qOne) = qOfInt 100 := by
    have hinv1 : qField.inv qOne = qOne := qInv_mk_pos 1 1 (by decide) (by decide)
    unfold OrderedCharZeroField.sq OrderedCharZeroField.div
    rw [hinv1]
    apply qMk_eq_of_cross; decide
  have hprot_eq : outlierProtectedM = qOne := by
    unfold outlierProtectedM
    exact qField.div_self (qOfInt 10) (qField.ne_zero_of_lt_pos _ h10)
  have herr_ne : groupQuantSqError qField qOne (qOfInt 7) ≠ qZero := by
    unfold groupQuantSqError groupQuantStep
    have h2pos : qField.lt qZero (qField.ofNat 2) := qField.ofNat_pos 1
    have hp := qField.div_pos (qField.div qOne (qOfInt 7)) (qField.ofNat 2) (qField.div_pos qOne (qOfInt 7) h1 h7) h2pos
    exact qField.ne_zero_of_lt_pos _ (qField.sq_pos_of_ne_zero _ (qField.ne_zero_of_lt_pos _ hp))
  refine ⟨?_, ?_, hprot_eq, ?_⟩
  · rw [hamp.2.1, h100]
  · rw [hamp.2.1, h100]
    exact qMk_lt_of_cross 1 100 1 1 (by decide) (by decide) (by decide)
  · rw [hprot_eq]
    exact qField.div_self _ herr_ne

end PolymerLean
