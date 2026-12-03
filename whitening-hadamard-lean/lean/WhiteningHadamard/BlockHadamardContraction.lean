-- SPDX-License-Identifier: Apache-2.0
-- Module 3: Exact Unnormalized H_4, Sylvester H_16 = H_4 x H_4, and Block-H4
-- Operators, Norm & Inner-Product Scaling, Coordinate & Iterated Contraction
-- Monotonicity, Dynamic-Range Quantization Error Monotonicity, and QRat
-- Spike-Spreading Witnesses.
-- Pure-Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import WhiteningHadamard.FieldQ

namespace WhiteningHadamard

-- ==========================================================================
-- Part 1: Exact Unnormalized H_4 and Sylvester H_16 = H_4 otimes H_4
-- ==========================================================================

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

theorem fin_ne_of_val {n : Nat} {a b : Fin n} (h : a.val ≠ b.val) : a ≠ b :=
  fun heq => h (congrArg Fin.val heq)

def h4Sign (i j : Fin 4) : Bool :=
  (((i.val / 2) * (j.val / 2) + (i.val % 2) * (j.val % 2)) % 2) == 0

def h4Unnorm (F : OrderedCharZeroField) : Mat F 4 4 :=
  fun i j => if h4Sign i j then F.one else F.neg F.one

def h16Unnorm (F : OrderedCharZeroField) : Mat F 16 16 :=
  fun i j =>
    F.mul (h4Unnorm F ⟨i.val / 4, by omega⟩ ⟨j.val / 4, by omega⟩)
          (h4Unnorm F ⟨i.val % 4, by omega⟩ ⟨j.val % 4, by omega⟩)

def blockH4 (F : OrderedCharZeroField) (k : Nat) (x : Fin (4 * k) → F.R) : Fin (4 * k) → F.R :=
  fun idx =>
    finSum F 4 (fun c =>
      F.mul (h4Unnorm F ⟨idx.val % 4, by omega⟩ c)
            (x ⟨4 * (idx.val / 4) + c.val, by have hi := idx.isLt; have hc := c.isLt; omega⟩))

theorem h4_gram (F : OrderedCharZeroField) (a b : Fin 4) :
    matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) a b =
    F.mul (F.ofNat 4) (matId F 4 a b) := by
  have h11 : F.mul F.one F.one = F.one := F.one_mul F.one
  have h1m : F.mul F.one (F.neg F.one) = F.neg F.one := F.one_mul (F.neg F.one)
  have hm1 : F.mul (F.neg F.one) F.one = F.neg F.one := F.mul_one (F.neg F.one)
  have hmm : F.mul (F.neg F.one) (F.neg F.one) = F.one := by rw [F.neg_mul_neg, F.one_mul]
  have h4 : F.add (F.add (F.add F.one F.one) F.one) F.one = F.mul (F.ofNat 4) F.one := by
    rw [F.mul_one]
    change F.add (F.add (F.add F.one F.one) F.one) F.one =
      F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one
    rw [F.zero_add]
  have hzA : F.add (F.add (F.add F.one (F.neg F.one)) F.one) (F.neg F.one) = F.zero := by
    rw [F.add_neg, F.zero_add, F.add_neg]
  have hzB : F.add (F.add (F.add F.one F.one) (F.neg F.one)) (F.neg F.one) = F.zero := by
    rw [F.add_assoc F.one F.one (F.neg F.one), F.add_neg, F.add_zero, F.add_neg]
  have hzC : F.add (F.add (F.add F.one (F.neg F.one)) (F.neg F.one)) F.one = F.zero := by
    rw [F.add_neg, F.zero_add, F.neg_add]
  refine fin4_ind (fun a => matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) a b = F.mul (F.ofNat 4) (matId F 4 a b)) ?_ ?_ ?_ ?_ a
  · refine fin4_ind (fun b => matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨0, by decide⟩ b = F.mul (F.ofNat 4) (matId F 4 ⟨0, by decide⟩ b)) ?_ ?_ ?_ ?_ b
    · unfold matId; rw [kronDelta_self]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul F.one F.one) = _; rw [F.zero_add, h11, h4]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one (F.neg F.one))) (F.mul F.one F.one)) (F.mul F.one (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hzA]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul F.one (F.neg F.one))) (F.mul F.one (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hzB]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one (F.neg F.one))) (F.mul F.one (F.neg F.one))) (F.mul F.one F.one) = _; rw [F.zero_add, h11, h1m, hzC]
  · refine fin4_ind (fun b => matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨1, by decide⟩ b = F.mul (F.ofNat 4) (matId F 4 ⟨1, by decide⟩ b)) ?_ ?_ ?_ ?_ b
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one)) (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one) = _; rw [F.zero_add, h11, hm1, hzA]
    · unfold matId; rw [kronDelta_self]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one)) = _; rw [F.zero_add, h11, hmm, h4]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one)) (F.mul F.one (F.neg F.one))) (F.mul (F.neg F.one) (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzC]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.one (F.neg F.one))) (F.mul (F.neg F.one) F.one) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzB]
  · refine fin4_ind (fun b => matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨2, by decide⟩ b = F.mul (F.ofNat 4) (matId F 4 ⟨2, by decide⟩ b)) ?_ ?_ ?_ ?_ b
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one)) (F.mul (F.neg F.one) F.one) = _; rw [F.zero_add, h11, hm1, hzB]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one (F.neg F.one))) (F.mul (F.neg F.one) F.one)) (F.mul (F.neg F.one) (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzC]
    · unfold matId; rw [kronDelta_self]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul (F.neg F.one) (F.neg F.one)) = _; rw [F.zero_add, h11, hmm, h4]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul F.one (F.neg F.one))) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul (F.neg F.one) F.one) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzA]
  · refine fin4_ind (fun b => matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨3, by decide⟩ b = F.mul (F.ofNat 4) (matId F 4 ⟨3, by decide⟩ b)) ?_ ?_ ?_ ?_ b
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one)) (F.mul (F.neg F.one) F.one)) (F.mul F.one F.one) = _; rw [F.zero_add, h11, hm1, hzC]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul (F.neg F.one) F.one)) (F.mul F.one (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzB]
    · unfold matId; rw [kronDelta_ne F _ _ (fin_ne_of_val (by decide)), F.mul_zero]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.one (F.neg F.one)) = _; rw [F.zero_add, h11, h1m, hm1, hmm, hzA]
    · unfold matId; rw [kronDelta_self]; change F.add (F.add (F.add (F.add F.zero (F.mul F.one F.one)) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul (F.neg F.one) (F.neg F.one))) (F.mul F.one F.one) = _; rw [F.zero_add, h11, hmm, h4]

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
  rw [F.zero_add, F.zero_add, F.zero_add, F.zero_add, F.zero_add, hadd4, hadd4, hadd4]

theorem field_four_mul_four (F : OrderedCharZeroField) :
    F.mul (F.ofNat 4) (F.ofNat 4) = F.ofNat 16 := by
  have hadd : ∀ m n : Nat, F.add (F.ofNat m) (F.ofNat n) = F.ofNat (m + n) := by
    intro m n
    induction n with
    | zero => exact F.add_zero (F.ofNat m)
    | succ k ih =>
      change F.add (F.ofNat m) (F.add (F.ofNat k) F.one) = F.add (F.ofNat (m + k)) F.one
      rw [← F.add_assoc, ih]
  change F.mul (F.add (F.add (F.add (F.add F.zero F.one) F.one) F.one) F.one) (F.ofNat 4) = F.ofNat 16
  rw [F.zero_add, F.right_distrib, F.right_distrib, F.right_distrib, F.one_mul,
      hadd 4 4, hadd 8 4, hadd 12 4]

theorem h16_gram (F : OrderedCharZeroField) (a b : Fin 16) :
    matMul F 16 16 16 (matTranspose F (h16Unnorm F)) (h16Unnorm F) a b =
    F.mul (F.ofNat 16) (matId F 16 a b) := by
  unfold matMul matTranspose
  rw [finSum16_split4x4]
  have hfactor : ∀ q : Fin 4,
      finSum F 4 (fun r => F.mul (h16Unnorm F ⟨4 * q.val + r.val, by omega⟩ a)
                                 (h16Unnorm F ⟨4 * q.val + r.val, by omega⟩ b)) =
      F.mul (F.mul (h4Unnorm F q ⟨a.val / 4, by omega⟩) (h4Unnorm F q ⟨b.val / 4, by omega⟩))
            (matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨a.val % 4, by omega⟩ ⟨b.val % 4, by omega⟩) := by
    intro q
    unfold matMul matTranspose
    rw [← finSum_smul]
    apply finSum_congr
    intro r
    unfold h16Unnorm
    have hqeq : (⟨(4 * q.val + r.val) / 4, by omega⟩ : Fin 4) = q :=
      Fin.ext (by change (4 * q.val + r.val) / 4 = q.val; have hr := r.isLt; omega)
    have hreq : (⟨(4 * q.val + r.val) % 4, by omega⟩ : Fin 4) = r :=
      Fin.ext (by change (4 * q.val + r.val) % 4 = r.val; have hr := r.isLt; omega)
    rw [hqeq, hreq]
    rw [F.mul_assoc, ← F.mul_assoc (h4Unnorm F r ⟨a.val % 4, by omega⟩) (h4Unnorm F q ⟨b.val / 4, by omega⟩),
        F.mul_comm (h4Unnorm F r ⟨a.val % 4, by omega⟩) (h4Unnorm F q ⟨b.val / 4, by omega⟩),
        F.mul_assoc (h4Unnorm F q ⟨b.val / 4, by omega⟩), ← F.mul_assoc]
  rw [finSum_congr F 4 _ _ hfactor, finSum_smul_right]
  change F.mul (matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨a.val / 4, by omega⟩ ⟨b.val / 4, by omega⟩)
               (matMul F 4 4 4 (matTranspose F (h4Unnorm F)) (h4Unnorm F) ⟨a.val % 4, by omega⟩ ⟨b.val % 4, by omega⟩) =
         F.mul (F.ofNat 16) (matId F 16 a b)
  rw [h4_gram, h4_gram]
  by_cases hab : a = b
  · rw [hab]
    unfold matId
    rw [kronDelta_self, kronDelta_self, kronDelta_self, F.mul_one, F.mul_one, field_four_mul_four]
  · unfold matId
    rw [kronDelta_ne F a b hab, F.mul_zero]
    by_cases hq : (⟨a.val / 4, by omega⟩ : Fin 4) = ⟨b.val / 4, by omega⟩
    · have hrne : (⟨a.val % 4, by omega⟩ : Fin 4) ≠ ⟨b.val % 4, by omega⟩ := by
        intro hr
        have hqv : a.val / 4 = b.val / 4 := congrArg Fin.val hq
        have hrv : a.val % 4 = b.val % 4 := congrArg Fin.val hr
        exact hab (Fin.ext (by omega))
      rw [kronDelta_ne F _ _ hrne, F.mul_zero, F.mul_zero]
    · rw [kronDelta_ne F _ _ hq, F.mul_zero, F.zero_mul]

-- ==========================================================================
-- Part 2: Exact Norm & Inner-Product Scaling (H_4, H_16, and Block-H4)
-- ==========================================================================

theorem scaled_orth_dotProd (F : OrderedCharZeroField) (d : Nat) (s : F.R)
    (H : Mat F d d)
    (hH : ∀ a b : Fin d, matMul F d d d (matTranspose F H) H a b = F.mul s (matId F d a b))
    (x y : Fin d → F.R) :
    dotProd F d (matVec F d d H x) (matVec F d d H y) = F.mul s (dotProd F d x y) := by
  rw [dotProd_matVec_left F d d H x (matVec F d d H y)]
  have hmul : (fun i => matVec F d d (matTranspose F H) (matVec F d d H y) i) =
      (fun i => matVec F d d (matMul F d d d (matTranspose F H) H) y i) := by
    funext i
    exact matVec_mul F d d d (matTranspose F H) H y i
  change dotProd F d x (fun i => matVec F d d (matTranspose F H) (matVec F d d H y) i) = F.mul s (dotProd F d x y)
  rw [hmul]
  have hscale : (fun i => matVec F d d (matMul F d d d (matTranspose F H) H) y i) =
      vecScale F d s y := by
    funext i
    unfold matVec vecScale
    have h1 : finSum F d (fun j => F.mul (matMul F d d d (matTranspose F H) H i j) (y j)) =
        finSum F d (fun j => F.mul s (F.mul (matId F d i j) (y j))) := by
      apply finSum_congr
      intro j
      rw [hH i j, F.mul_assoc]
    rw [h1, finSum_smul]
    exact congrArg (F.mul s) (matVec_id F d y i)
  rw [hscale, dotProd_scale_right]

theorem dotProd_h4 (F : OrderedCharZeroField) (x y : Fin 4 → F.R) :
    dotProd F 4 (matVec F 4 4 (h4Unnorm F) x) (matVec F 4 4 (h4Unnorm F) y) =
    F.mul (F.ofNat 4) (dotProd F 4 x y) :=
  scaled_orth_dotProd F 4 (F.ofNat 4) (h4Unnorm F) (h4_gram F) x y

theorem sqNorm_h4 (F : OrderedCharZeroField) (x : Fin 4 → F.R) :
    sqNorm F 4 (matVec F 4 4 (h4Unnorm F) x) = F.mul (F.ofNat 4) (sqNorm F 4 x) :=
  dotProd_h4 F x x

theorem dotProd_h16 (F : OrderedCharZeroField) (x y : Fin 16 → F.R) :
    dotProd F 16 (matVec F 16 16 (h16Unnorm F) x) (matVec F 16 16 (h16Unnorm F) y) =
    F.mul (F.ofNat 16) (dotProd F 16 x y) :=
  scaled_orth_dotProd F 16 (F.ofNat 16) (h16Unnorm F) (h16_gram F) x y

theorem sqNorm_h16 (F : OrderedCharZeroField) (x : Fin 16 → F.R) :
    sqNorm F 16 (matVec F 16 16 (h16Unnorm F) x) = F.mul (F.ofNat 16) (sqNorm F 16 x) :=
  dotProd_h16 F x x

theorem finSum_add4 (F : OrderedCharZeroField) (m : Nat) (f : Fin (m + 4) → F.R) :
    finSum F (m + 4) f =
      F.add (finSum F m (fun i => f ⟨i.val, by omega⟩))
            (finSum F 4 (fun r => f ⟨m + r.val, by omega⟩)) := by
  change F.add (F.add (F.add (F.add
      (finSum F m (fun i => f ⟨i.val, by omega⟩))
      (f ⟨m, by omega⟩))
      (f ⟨m + 1, by omega⟩))
      (f ⟨m + 2, by omega⟩))
      (f ⟨m + 3, by omega⟩) =
    F.add (finSum F m (fun i => f ⟨i.val, by omega⟩))
      (F.add (F.add (F.add (F.add F.zero
        (f ⟨m + 0, by omega⟩))
        (f ⟨m + 1, by omega⟩))
        (f ⟨m + 2, by omega⟩))
        (f ⟨m + 3, by omega⟩))
  have hm0 : (⟨m + 0, by omega⟩ : Fin (m + 4)) = ⟨m, by omega⟩ :=
    Fin.ext (Nat.add_zero m)
  rw [F.zero_add, hm0]
  rw [← F.add_assoc (finSum F m (fun i => f ⟨i.val, by omega⟩)) (F.add (F.add (f ⟨m, by omega⟩) (f ⟨m + 1, by omega⟩)) (f ⟨m + 2, by omega⟩)) (f ⟨m + 3, by omega⟩),
      ← F.add_assoc (finSum F m (fun i => f ⟨i.val, by omega⟩)) (F.add (f ⟨m, by omega⟩) (f ⟨m + 1, by omega⟩)) (f ⟨m + 2, by omega⟩),
      ← F.add_assoc (finSum F m (fun i => f ⟨i.val, by omega⟩)) (f ⟨m, by omega⟩) (f ⟨m + 1, by omega⟩)]

theorem block4_idx_lt {k : Nat} (b : Fin k) (r : Fin 4) : 4 * b.val + r.val < 4 * k := by
  have hb := b.isLt
  have hr := r.isLt
  omega

theorem finSum_blocks4 (F : OrderedCharZeroField) :
    (k : Nat) → (f : Fin (4 * k) → F.R) →
    finSum F (4 * k) f =
      finSum F k (fun b => finSum F 4 (fun r => f ⟨4 * b.val + r.val, block4_idx_lt b r⟩))
  | 0, _ => rfl
  | k + 1, f => by
    have hsplit : finSum F (4 * (k + 1)) f =
        F.add (finSum F (4 * k) (fun i => f ⟨i.val, by omega⟩))
              (finSum F 4 (fun r => f ⟨4 * k + r.val, by omega⟩)) :=
      finSum_add4 F (4 * k) f
    rw [hsplit, finSum_blocks4 F k (fun i => f ⟨i.val, by omega⟩)]
    rfl

theorem dotProd_blockH4 (F : OrderedCharZeroField) (k : Nat) (x y : Fin (4 * k) → F.R) :
    dotProd F (4 * k) (blockH4 F k x) (blockH4 F k y) =
    F.mul (F.ofNat 4) (dotProd F (4 * k) x y) := by
  unfold dotProd
  rw [finSum_blocks4 F k, finSum_blocks4 F k, ← finSum_smul F (F.ofNat 4) k]
  apply finSum_congr
  intro b
  let xb : Fin 4 → F.R := fun c => x ⟨4 * b.val + c.val, by have hb := b.isLt; have hc := c.isLt; omega⟩
  let yb : Fin 4 → F.R := fun c => y ⟨4 * b.val + c.val, by have hb := b.isLt; have hc := c.isLt; omega⟩
  have hblk_x : ∀ r : Fin 4, blockH4 F k x ⟨4 * b.val + r.val, by have hb := b.isLt; have hr := r.isLt; omega⟩ =
      matVec F 4 4 (h4Unnorm F) xb r := by
    intro r
    unfold blockH4 matVec
    apply finSum_congr
    intro c
    have hrem : (⟨(4 * b.val + r.val) % 4, by omega⟩ : Fin 4) = r :=
      Fin.ext (by change (4 * b.val + r.val) % 4 = r.val; have hr := r.isLt; omega)
    have hidx : (⟨4 * ((4 * b.val + r.val) / 4) + c.val, by have hb := b.isLt; have hr := r.isLt; have hc := c.isLt; omega⟩ : Fin (4 * k)) =
        ⟨4 * b.val + c.val, by have hb := b.isLt; have hc := c.isLt; omega⟩ :=
      Fin.ext (by change 4 * ((4 * b.val + r.val) / 4) + c.val = 4 * b.val + c.val; have hr := r.isLt; omega)
    rw [hrem, hidx]
  have hblk_y : ∀ r : Fin 4, blockH4 F k y ⟨4 * b.val + r.val, by have hb := b.isLt; have hr := r.isLt; omega⟩ =
      matVec F 4 4 (h4Unnorm F) yb r := by
    intro r
    unfold blockH4 matVec
    apply finSum_congr
    intro c
    have hrem : (⟨(4 * b.val + r.val) % 4, by omega⟩ : Fin 4) = r :=
      Fin.ext (by change (4 * b.val + r.val) % 4 = r.val; have hr := r.isLt; omega)
    have hidx : (⟨4 * ((4 * b.val + r.val) / 4) + c.val, by have hb := b.isLt; have hr := r.isLt; have hc := c.isLt; omega⟩ : Fin (4 * k)) =
        ⟨4 * b.val + c.val, by have hb := b.isLt; have hc := c.isLt; omega⟩ :=
      Fin.ext (by change 4 * ((4 * b.val + r.val) / 4) + c.val = 4 * b.val + c.val; have hr := r.isLt; omega)
    rw [hrem, hidx]
  have hcongr : finSum F 4 (fun r =>
        F.mul (blockH4 F k x ⟨4 * b.val + r.val, by have hb := b.isLt; have hr := r.isLt; omega⟩)
              (blockH4 F k y ⟨4 * b.val + r.val, by have hb := b.isLt; have hr := r.isLt; omega⟩)) =
      dotProd F 4 (matVec F 4 4 (h4Unnorm F) xb) (matVec F 4 4 (h4Unnorm F) yb) :=
    finSum_congr F 4 _ _ (fun r => by rw [hblk_x r, hblk_y r])
  rw [hcongr, dotProd_h4 F xb yb]
  rfl

theorem sqNorm_blockH4 (F : OrderedCharZeroField) (k : Nat) (x : Fin (4 * k) → F.R) :
    sqNorm F (4 * k) (blockH4 F k x) = F.mul (F.ofNat 4) (sqNorm F (4 * k) x) :=
  dotProd_blockH4 F k x x

-- ==========================================================================
-- Part 3: Discrete Contraction & Dynamic-Range Quantization Monotonicity
-- ==========================================================================

theorem sqNorm_scale_eq (F : OrderedCharZeroField) (n : Nat) (c : F.R) (x : Fin n → F.R) :
    sqNorm F n (vecScale F n c x) = F.mul (F.sq c) (sqNorm F n x) := by
  unfold sqNorm
  rw [dotProd_scale_left, dotProd_scale_right, ← F.mul_assoc]
  rfl

/-- Coordinate contraction monotonicity: if `0 <= c <= 1`, then `sqNorm (c • x) <= sqNorm x`. -/
theorem sqNorm_contraction_le (F : OrderedCharZeroField) (n : Nat) (c : F.R)
    (hc0 : F.le F.zero c) (hc1 : F.le c F.one) (x : Fin n → F.R) :
    F.le (sqNorm F n (vecScale F n c x)) (sqNorm F n x) := by
  rw [sqNorm_scale_eq]
  have hsq1 : F.le (F.sq c) F.one := by
    have h := F.sq_le_sq_of_nonneg c F.one hc0 hc1
    unfold OrderedCharZeroField.sq at h ⊢
    rw [F.one_mul] at h
    exact h
  have hmul := F.mul_le_mul_of_nonneg_right (F.sq c) F.one (sqNorm F n x) hsq1 (sqNorm_nonneg F n x)
  rw [F.one_mul] at hmul
  exact hmul

/-- Iterated contraction monotonicity: if `0 <= c <= 1` and `m <= k`, then
    `c^(2k) * sqNorm x <= c^(2m) * sqNorm x`. -/
theorem iterated_contraction_monotone (F : OrderedCharZeroField) (n : Nat) (c : F.R)
    (hc0 : F.le F.zero c) (hc1 : F.le c F.one)
    (m k : Nat) (hmk : m ≤ k) (x : Fin n → F.R) :
    F.le (F.mul (F.pow c (2 * k)) (sqNorm F n x))
         (F.mul (F.pow c (2 * m)) (sqNorm F n x)) := by
  have h2mk : 2 * m ≤ 2 * k := by omega
  have hpow := F.pow_antitone c hc0 hc1 (2 * m) (2 * k) h2mk
  exact F.mul_le_mul_of_nonneg_right _ _ (sqNorm F n x) hpow (sqNorm_nonneg F n x)

def groupQuantStep (F : OrderedCharZeroField) (M L : F.R) : F.R :=
  F.div M L

def groupQuantSqError (F : OrderedCharZeroField) (M L : F.R) : F.R :=
  F.sq (F.div (groupQuantStep F M L) (F.ofNat 2))

/-- Dynamic-range quantization bound monotonicity: for group quantization step `M / L`
    and worst-case half-bin squared error `((M / L) / 2)^2`, `0 <= M1 <= M2` and `0 < L`
    imply `groupQuantSqError F M1 L <= groupQuantSqError F M2 L`. -/
theorem groupQuantSqError_monotone (F : OrderedCharZeroField) (M1 M2 L : F.R)
    (hM1_nn : F.le F.zero M1) (hM12 : F.le M1 M2) (hL_pos : F.lt F.zero L) :
    F.le (groupQuantSqError F M1 L) (groupQuantSqError F M2 L) := by
  unfold groupQuantSqError groupQuantStep
  have hstep1_nn : F.le F.zero (F.div M1 L) := F.div_nonneg M1 L hM1_nn hL_pos
  have hstep_le : F.le (F.div M1 L) (F.div M2 L) := F.div_le_div_of_pos_right M1 M2 L hM12 hL_pos
  have h2_pos : F.lt F.zero (F.ofNat 2) := F.ofNat_pos 1
  have hhalf1_nn : F.le F.zero (F.div (F.div M1 L) (F.ofNat 2)) :=
    F.div_nonneg (F.div M1 L) (F.ofNat 2) hstep1_nn h2_pos
  have hhalf_le : F.le (F.div (F.div M1 L) (F.ofNat 2)) (F.div (F.div M2 L) (F.ofNat 2)) :=
    F.div_le_div_of_pos_right _ _ (F.ofNat 2) hstep_le h2_pos
  exact F.sq_le_sq_of_nonneg _ _ hhalf1_nn hhalf_le

-- ==========================================================================
-- Part 4: Constructive QRat Spike-Spreading & Step-Error Contraction Witness
-- ==========================================================================

def spike4Vec : Fin 4 → QRat
  | ⟨0, _⟩ => qOfInt 4
  | _ => qZero

def spike16Vec : Fin 16 → QRat
  | ⟨0, _⟩ => qOfInt 4
  | _ => qZero

def coordEnergyFrac (F : OrderedCharZeroField) (n : Nat) (x : Fin n → F.R) (i : Fin n) : F.R :=
  F.div (F.sq (x i)) (sqNorm F n x)

/-- Constructive `QRat` witness demonstrating exact `H_4` and `H_{16}` 1-hot outlier
    spike spreading and group quantization step-error contraction:
    1. `spike4 = [4, 0, 0, 0]` maps under `H_4` to `[4, 4, 4, 4]`, reducing peak-coordinate
       energy fraction `x_0^2 / ||x||^2` from `1` to `1/4`, and under normalized `(1/2) H_4`
       (`M_rot = 2` vs. `M_raw = 4`) contracts `groupQuantSqError` at `L = 8` from `1/16` to `1/64`;
    2. `spike16 = [4, 0, ..., 0]` maps under `H_{16}` to `[4, 4, ..., 4]`, reducing peak-coordinate
       energy fraction from `1` to `1/16`, and under normalized `(1/4) H_{16}` (`M_rot = 1` vs.
       `M_raw = 4`) contracts `groupQuantSqError` at `L = 8` from `1/16` to `1/256`. -/
theorem hadamard_spike_spreading_witness_q :
    (∀ i : Fin 4, matVec qField 4 4 (h4Unnorm qField) spike4Vec i = qOfInt 4) ∧
    coordEnergyFrac qField 4 spike4Vec ⟨0, by decide⟩ = qOne ∧
    coordEnergyFrac qField 4 (matVec qField 4 4 (h4Unnorm qField) spike4Vec) ⟨0, by decide⟩ = qMk 1 4 (by decide) ∧
    coordEnergyFrac qField 16 spike16Vec ⟨0, by decide⟩ = qOne ∧
    coordEnergyFrac qField 16 (matVec qField 16 16 (h16Unnorm qField) spike16Vec) ⟨0, by decide⟩ = qMk 1 16 (by decide) ∧
    groupQuantSqError qField (qOfInt 4) (qOfInt 8) = qMk 1 16 (by decide) ∧
    groupQuantSqError qField (qOfInt 2) (qOfInt 8) = qMk 1 64 (by decide) ∧
    groupQuantSqError qField (qOfInt 1) (qOfInt 8) = qMk 1 256 (by decide) ∧
    qField.lt (groupQuantSqError qField (qOfInt 1) (qOfInt 8))
              (groupQuantSqError qField (qOfInt 2) (qOfInt 8)) ∧
    qField.lt (groupQuantSqError qField (qOfInt 2) (qOfInt 8))
              (groupQuantSqError qField (qOfInt 4) (qOfInt 8)) := by
  have hh4_img : ∀ i : Fin 4, matVec qField 4 4 (h4Unnorm qField) spike4Vec i = qOfInt 4 := by
    intro i
    refine fin4_ind (fun i => matVec qField 4 4 (h4Unnorm qField) spike4Vec i = qOfInt 4) ?_ ?_ ?_ ?_ i
    · apply qMk_eq_of_cross; decide
    · apply qMk_eq_of_cross; decide
    · apply qMk_eq_of_cross; decide
    · apply qMk_eq_of_cross; decide
  refine ⟨hh4_img, ?_, ?_, ?_, ?_, ?_, ?_, ?_, qMk_lt_of_cross (by decide), qMk_lt_of_cross (by decide)⟩
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide
  · apply qMk_eq_of_cross; decide

end WhiteningHadamard
