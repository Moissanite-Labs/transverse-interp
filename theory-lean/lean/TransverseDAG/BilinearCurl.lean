-- SPDX-License-Identifier: MIT
-- Bilinear Gated Residual Block (SwiGLU Leading Core) Exact Antisymmetric Curl Identity
-- vs. Conservative Scalar-Potential / Tied-Gradient Zero-Curl Theorem.
-- Pure Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import TransverseDAG.FieldQ

namespace TransverseDAG

-- ==========================================================================
-- Part 1: Matrix Antisymmetric Curl & Bilinear Curl Form in F^n
-- ==========================================================================

/-- Kronecker delta `delta_{ij}` on `Fin n`. -/
def kronDelta (F : OrderedCharZeroField) {n : Nat} (i j : Fin n) : F.R :=
  match Nat.decEq i.val j.val with
  | isTrue _ => F.one
  | isFalse _ => F.zero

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

/-- Antisymmetric Jacobian curl matrix entry `(J - J^T)_{ij} = J_{ij} - J_{ji}`. -/
def jacCurl (F : OrderedCharZeroField) {n : Nat}
    (J : Fin n → Fin n → F.R) (i j : Fin n) : F.R :=
  F.sub (J i j) (J j i)

/-- Tangent reciprocity defect bilinear form `D_skew^tan(a, b) = sum_{i,j} a_i (J_{ij} - J_{ji}) b_j`. -/
def curlBilinearForm (F : OrderedCharZeroField) (n : Nat)
    (J : Fin n → Fin n → F.R) (a b : Fin n → F.R) : F.R :=
  finSum F n (fun i => finSum F n (fun j => F.mul (a i) (F.mul (jacCurl F J i j) (b j))))

theorem jacCurl_diag_zero (F : OrderedCharZeroField) {n : Nat}
    (J : Fin n → Fin n → F.R) (i : Fin n) :
    jacCurl F J i i = F.zero :=
  F.sub_self (J i i)

theorem jacCurl_antisymm (F : OrderedCharZeroField) {n : Nat}
    (J : Fin n → Fin n → F.R) (i j : Fin n) :
    jacCurl F J i j = F.neg (jacCurl F J j i) := by
  unfold jacCurl OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.neg_neg, F.add_comm]

theorem jacCurl_zero_of_symm (F : OrderedCharZeroField) {n : Nat}
    (J : Fin n → Fin n → F.R) (hsymm : ∀ i j, J i j = J j i) (i j : Fin n) :
    jacCurl F J i j = F.zero := by
  unfold jacCurl
  rw [hsymm i j, F.sub_self]

theorem curlBilinearForm_zero_of_symm (F : OrderedCharZeroField) (n : Nat)
    (J : Fin n → Fin n → F.R) (hsymm : ∀ i j, J i j = J j i) (a b : Fin n → F.R) :
    curlBilinearForm F n J a b = F.zero := by
  unfold curlBilinearForm
  have hinner : ∀ i, finSum F n (fun j => F.mul (a i) (F.mul (jacCurl F J i j) (b j))) = F.zero := by
    intro i
    have hcongr : finSum F n (fun j => F.mul (a i) (F.mul (jacCurl F J i j) (b j))) =
        finSum F n (fun _ => F.zero) := by
      apply finSum_congr
      intro j
      rw [jacCurl_zero_of_symm F J hsymm i j, F.zero_mul, F.mul_zero]
    rw [hcongr, finSum_zero]
  have houter : finSum F n (fun i => finSum F n (fun j => F.mul (a i) (F.mul (jacCurl F J i j) (b j)))) =
      finSum F n (fun _ => F.zero) := finSum_congr F n _ _ hinner
  rw [houter, finSum_zero]

-- ==========================================================================
-- Part 2: Conservative Scalar-Potential / Tied-MLP Zero-Curl Theorem
-- ==========================================================================

/-- Algebraic Jacobian model of a scalar-potential residual block `x -> x + grad Phi(x)`
    with symmetric Hessian `H` (`H i j = H j i`). -/
def potentialResidualJac (F : OrderedCharZeroField) {n : Nat}
    (H : Fin n → Fin n → F.R) (i j : Fin n) : F.R :=
  F.add (kronDelta F i j) (H i j)

/-- Theorem (Scalar-Potential / Hessian-Symmetry Zero Curl): Any residual map
    `x -> x + grad Phi(x)` with symmetric Hessian `H_{ij} = H_{ji}` (including any scalar-loss
    HVP operator or tied conservative block) has identically zero antisymmetric curl. -/
theorem scalar_potential_zero_curl (F : OrderedCharZeroField) (n : Nat)
    (H : Fin n → Fin n → F.R) (hSchwarz : ∀ i j, H i j = H j i) :
    (∀ i j, jacCurl F (potentialResidualJac F H) i j = F.zero) ∧
    (∀ a b, curlBilinearForm F n (potentialResidualJac F H) a b = F.zero) := by
  have hsymm : ∀ i j, potentialResidualJac F H i j = potentialResidualJac F H j i := by
    intro i j
    unfold potentialResidualJac
    rw [kronDelta_symm F i j, hSchwarz i j]
  exact ⟨fun i j => jacCurl_zero_of_symm F _ hsymm i j,
         fun a b => curlBilinearForm_zero_of_symm F n _ hsymm a b⟩

/-- Stipulated algebraic Hessian/Jacobian model of a tied-weight residual MLP block
    `x -> x + sum_k c_k * sigma(v_k · x) v_k`, with local slopes `s_k = c_k * sigma'(v_k · x)`
    (independently verified by `Decimal(96)` FD curl check in `arm1_verify.py` R5_3):
    `J_{ij} = delta_{ij} + sum_k s_k * v_{k,i} * v_{k,j}`. -/
def tiedMlpHessian (F : OrderedCharZeroField) {n : Nat}
    (terms : List (F.R × (Fin n → F.R))) (i j : Fin n) : F.R :=
  match terms with
  | [] => F.zero
  | (s, v) :: tl => F.add (F.mul s (F.mul (v i) (v j))) (tiedMlpHessian F tl i j)

theorem tiedMlpHessian_symm (F : OrderedCharZeroField) {n : Nat}
    (terms : List (F.R × (Fin n → F.R))) (i j : Fin n) :
    tiedMlpHessian F terms i j = tiedMlpHessian F terms j i := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, v⟩
    unfold tiedMlpHessian
    rw [F.mul_comm (v i) (v j), ih]

/-- Tied-Weight Residual MLP Zero-Curl Theorem: every finite-width tied MLP residual block
    has identically zero antisymmetric curl `J - J^T = 0` and zero tangent defect `D_skew^tan = 0`. -/
theorem tied_mlp_residual_zero_curl (F : OrderedCharZeroField) (n : Nat)
    (terms : List (F.R × (Fin n → F.R))) :
    (∀ i j, jacCurl F (potentialResidualJac F (tiedMlpHessian F terms)) i j = F.zero) ∧
    (∀ a b, curlBilinearForm F n (potentialResidualJac F (tiedMlpHessian F terms)) a b = F.zero) :=
  scalar_potential_zero_curl F n (tiedMlpHessian F terms) (tiedMlpHessian_symm F terms)

-- ==========================================================================
-- Part 3: Bilinear Gated Residual Block (SwiGLU Core) Exact Curl Identity
-- ==========================================================================

/-- Bilinear gated residual map `F_gate(x) = x + (u · x)(v · x) w`, the exact leading
    `O(beta^0)` gate-times-value core of a residual SwiGLU / GeGLU block. -/
def bilinearGateMap (F : OrderedCharZeroField) (n : Nat)
    (u v w x : Fin n → F.R) (i : Fin n) : F.R :=
  F.add (x i) (F.mul (F.mul (dotProd F n u x) (dotProd F n v x)) (w i))

/-- Helper: finite Kronecker-delta contraction `sum_j delta_{ij} * a_j = a_i`. -/
theorem finSum_kronDelta_mul (F : OrderedCharZeroField) (n : Nat) (i : Fin n) (a : Fin n → F.R) :
    finSum F n (fun j => F.mul (kronDelta F i j) (a j)) = a i := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i.val i.isLt)
  | succ k ih =>
    unfold finSum
    change F.add (F.mul (kronDelta F i ⟨0, Nat.zero_lt_succ k⟩) (a ⟨0, Nat.zero_lt_succ k⟩))
                 (finSum F k (fun j => F.mul (kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
                   (a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩))) = a i
    cases hv : i.val with
    | zero =>
      have h0eq : i = ⟨0, Nat.zero_lt_succ k⟩ := Fin.eq_of_val_eq hv
      have hhead : kronDelta F i ⟨0, Nat.zero_lt_succ k⟩ = F.one := by
        unfold kronDelta
        cases Nat.decEq i.val 0 with
        | isTrue _ => rfl
        | isFalse hne => exact False.elim (hne hv)
      have htail : finSum F k (fun j => F.mul (kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          (a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)) = F.zero := by
        have hcon : finSum F k (fun j => F.mul (kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
            (a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)) = finSum F k (fun _ => F.zero) := by
          apply finSum_congr
          intro j
          have hkd : kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩ = F.zero := by
            unfold kronDelta
            cases Nat.decEq i.val (j.val + 1) with
            | isTrue heq =>
              rw [hv] at heq
              exact Nat.noConfusion heq
            | isFalse _ => rfl
          rw [hkd, F.zero_mul]
        rw [hcon, finSum_zero]
      rw [hhead, F.one_mul, htail, F.add_zero, h0eq]
    | succ r =>
      have hr : r < k := by
        have hi := i.isLt
        rw [hv] at hi
        exact Nat.lt_of_succ_lt_succ hi
      have hhead : kronDelta F i ⟨0, Nat.zero_lt_succ k⟩ = F.zero := by
        unfold kronDelta
        cases Nat.decEq i.val 0 with
        | isTrue heq =>
          rw [hv] at heq
          exact Nat.noConfusion heq
        | isFalse _ => rfl
      have htail_eq : finSum F k (fun j => F.mul (kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          (a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)) =
          finSum F k (fun j => F.mul (kronDelta F (⟨r, hr⟩ : Fin k) j)
            (a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)) := by
        apply finSum_congr
        intro j
        have hkd : kronDelta F i ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩ =
            kronDelta F (⟨r, hr⟩ : Fin k) j := by
          unfold kronDelta
          cases Nat.decEq i.val (j.val + 1) with
          | isTrue h1 =>
            cases Nat.decEq r j.val with
            | isTrue _ => rfl
            | isFalse hne =>
              rw [hv] at h1
              exact False.elim (hne (Nat.succ.inj h1))
          | isFalse h1 =>
            cases Nat.decEq r j.val with
            | isTrue heq =>
              rw [hv, heq] at h1
              exact False.elim (h1 rfl)
            | isFalse _ => rfl
        rw [hkd]
      rw [hhead, F.zero_mul, F.zero_add, htail_eq,
          ih ⟨r, hr⟩ (fun j => a ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)]
      have hieq : (⟨r + 1, Nat.succ_lt_succ hr⟩ : Fin (k + 1)) = i := Fin.eq_of_val_eq hv.symm
      rw [hieq]

/-- Exact analytic Jacobian of `bilinearGateMap` (formally derived from `bilinearGateMap` in
    `bilinearGate_directional_deriv_exact` below via pure-algebra Taylor expansion, zero limits):
    `J_{ij}(x) = delta_{ij} + w_i * ((v · x) u_j + (u · x) v_j)`. -/
def bilinearGateJac (F : OrderedCharZeroField) (n : Nat)
    (u v w x : Fin n → F.R) (i j : Fin n) : F.R :=
  F.add (kronDelta F i j)
    (F.mul (w i)
      (F.add (F.mul (dotProd F n v x) (u j))
             (F.mul (dotProd F n u x) (v j))))

/-- Pure-Algebra Directional-Derivative (Taylor) Theorem deriving `bilinearGateJac` directly from
    `bilinearGateMap` over ANY `OrderedCharZeroField` with ZERO real-analysis limits:
    `F_gate(x + t * a)_i - F_gate(x)_i =
      t * (sum_j bilinearGateJac(x)_{ij} * a_j) + (t * t) * ((u · a)(v · a) * w_i)`
    identically for ALL `u, v, w, x, a : Fin n → F.R`, ALL `t : F.R`, and ALL `i : Fin n`. -/
theorem bilinearGate_directional_deriv_exact (F : OrderedCharZeroField) (n : Nat)
    (u v w x a : Fin n → F.R) (t : F.R) (i : Fin n) :
    F.sub (bilinearGateMap F n u v w (fun k => F.add (x k) (F.mul t (a k))) i)
          (bilinearGateMap F n u v w x i) =
      F.add
        (F.mul t (finSum F n (fun j => F.mul (bilinearGateJac F n u v w x i j) (a j))))
        (F.mul (F.mul t t) (F.mul (F.mul (dotProd F n u a) (dotProd F n v a)) (w i))) := by
  let ux := dotProd F n u x
  let vx := dotProd F n v x
  let ua := dotProd F n u a
  let va := dotProd F n v a
  have hJv : finSum F n (fun j => F.mul (bilinearGateJac F n u v w x i j) (a j)) =
      F.add (a i)
        (F.add (F.mul (F.mul (w i) vx) ua)
               (F.mul (F.mul (w i) ux) va)) := by
    have hstep : finSum F n (fun j => F.mul (bilinearGateJac F n u v w x i j) (a j)) =
        finSum F n (fun j =>
          F.add (F.mul (kronDelta F i j) (a j))
            (F.add (F.mul (F.mul (w i) vx) (F.mul (u j) (a j)))
                   (F.mul (F.mul (w i) ux) (F.mul (v j) (a j))))) := by
      apply finSum_congr
      intro j
      unfold bilinearGateJac
      rw [F.right_distrib, F.left_distrib (w i), F.right_distrib,
          ← F.mul_assoc (w i) vx (u j), F.mul_assoc (F.mul (w i) vx) (u j) (a j),
          ← F.mul_assoc (w i) ux (v j), F.mul_assoc (F.mul (w i) ux) (v j) (a j)]
    rw [hstep, finSum_add, finSum_add, finSum_kronDelta_mul, finSum_smul, finSum_smul]
    rfl
  rw [hJv]
  unfold bilinearGateMap OrderedCharZeroField.sub
  have hu_ta : dotProd F n u (fun k => F.add (x k) (F.mul t (a k))) =
      F.add ux (F.mul t ua) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_smul_left,
        dotProd_comm F n x u, dotProd_comm F n a u]
  have hv_ta : dotProd F n v (fun k => F.add (x k) (F.mul t (a k))) =
      F.add vx (F.mul t va) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_smul_left,
        dotProd_comm F n x v, dotProd_comm F n a v]
  rw [hu_ta, hv_ta]
  have hprod : F.mul (F.add ux (F.mul t ua)) (F.add vx (F.mul t va)) =
      F.add (F.mul ux vx)
        (F.add (F.mul t (F.mul ua vx))
               (F.add (F.mul t (F.mul ux va))
                      (F.mul (F.mul t t) (F.mul ua va)))) := by
    rw [F.right_distrib, F.left_distrib, F.left_distrib]
    have hp1 : F.mul ux (F.mul t va) = F.mul t (F.mul ux va) := by
      rw [← F.mul_assoc, F.mul_comm ux t, F.mul_assoc]
    have hp2 : F.mul (F.mul t ua) vx = F.mul t (F.mul ua vx) := by
      rw [F.mul_assoc]
    have hp3 : F.mul (F.mul t ua) (F.mul t va) = F.mul (F.mul t t) (F.mul ua va) := by
      rw [F.mul_assoc t ua (F.mul t va), ← F.mul_assoc ua t va, F.mul_comm ua t,
          F.mul_assoc t ua va, ← F.mul_assoc t t (F.mul ua va)]
    rw [hp1, hp2, hp3]
    let m0 := F.mul ux vx
    let m1 := F.mul t (F.mul ux va)
    let m2 := F.mul t (F.mul ua vx)
    let m3 := F.mul (F.mul t t) (F.mul ua va)
    change F.add (F.add m0 m1) (F.add m2 m3) = F.add m0 (F.add m2 (F.add m1 m3))
    rw [F.add_assoc m0 m1 (F.add m2 m3), ← F.add_assoc m1 m2 m3, F.add_comm m1 m2,
        F.add_assoc m2 m1 m3]
  rw [hprod, F.right_distrib, F.right_distrib, F.right_distrib]
  have ht2 : F.mul (F.mul t (F.mul ua vx)) (w i) = F.mul t (F.mul (F.mul (w i) vx) ua) := by
    rw [F.mul_assoc t (F.mul ua vx) (w i), F.mul_comm (F.mul ua vx) (w i),
        F.mul_comm ua vx, ← F.mul_assoc (w i) vx ua]
  have ht3 : F.mul (F.mul t (F.mul ux va)) (w i) = F.mul t (F.mul (F.mul (w i) ux) va) := by
    rw [F.mul_assoc t (F.mul ux va) (w i), F.mul_comm (F.mul ux va) (w i),
        ← F.mul_assoc (w i) ux va]
  have ht4 : F.mul (F.mul (F.mul t t) (F.mul ua va)) (w i) =
      F.mul (F.mul t t) (F.mul (F.mul ua va) (w i)) := by
    rw [F.mul_assoc]
  rw [ht2, ht3, ht4]
  let xi := x i
  let c0 := F.mul (F.mul ux vx) (w i)
  let r1 := F.mul t (a i)
  let r2 := F.mul t (F.mul (F.mul (w i) vx) ua)
  let r3 := F.mul t (F.mul (F.mul (w i) ux) va)
  let r4 := F.mul (F.mul t t) (F.mul (F.mul ua va) (w i))
  have hrhs : F.add (F.mul t (F.add (a i) (F.add (F.mul (F.mul (w i) vx) ua) (F.mul (F.mul (w i) ux) va)))) r4 =
      F.add r1 (F.add r2 (F.add r3 r4)) := by
    rw [F.left_distrib t, F.left_distrib t]
    change F.add (F.add r1 (F.add r2 r3)) r4 = F.add r1 (F.add r2 (F.add r3 r4))
    rw [F.add_assoc r1 (F.add r2 r3) r4, F.add_assoc r2 r3 r4]
  rw [hrhs]
  change F.add (F.add (F.add xi r1) (F.add c0 (F.add r2 (F.add r3 r4))))
               (F.neg (F.add xi c0)) =
         F.add r1 (F.add r2 (F.add r3 r4))
  let tail := F.add r2 (F.add r3 r4)
  change F.add (F.add (F.add xi r1) (F.add c0 tail)) (F.neg (F.add xi c0)) = F.add r1 tail
  have hgroup : F.add (F.add xi r1) (F.add c0 tail) = F.add (F.add xi c0) (F.add r1 tail) := by
    rw [F.add_assoc xi r1 (F.add c0 tail), ← F.add_assoc r1 c0 tail, F.add_comm r1 c0,
        F.add_assoc c0 r1 tail, ← F.add_assoc xi c0 (F.add r1 tail)]
  rw [hgroup, F.add_comm (F.add xi c0) (F.add r1 tail),
      F.add_assoc (F.add r1 tail) (F.add xi c0) (F.neg (F.add xi c0)),
      F.add_neg, F.add_zero]

/-- 2x2 wedge / exterior determinant `w_i * r_j - w_j * r_i` measuring non-collinearity of `(w, r)`. -/
def wedge2 (F : OrderedCharZeroField) {n : Nat} (w r : Fin n → F.R) (i j : Fin n) : F.R :=
  F.sub (F.mul (w i) (r j)) (F.mul (w j) (r i))

/-- Exact Bilinear-Gate Antisymmetric Curl Identity (Arbitrary Dimension `n`):
    `(J - J^T)_{ij}(x) = (v · x)(w_i u_j - w_j u_i) + (u · x)(w_i v_j - w_j v_i)`. -/
theorem bilinearGate_curl_exact (F : OrderedCharZeroField) (n : Nat)
    (u v w x : Fin n → F.R) (i j : Fin n) :
    jacCurl F (bilinearGateJac F n u v w x) i j =
      F.add (F.mul (dotProd F n v x) (wedge2 F w u i j))
            (F.mul (dotProd F n u x) (wedge2 F w v i j)) := by
  unfold jacCurl bilinearGateJac wedge2 OrderedCharZeroField.sub
  rw [kronDelta_symm F j i]
  let d := kronDelta F i j
  let vx := dotProd F n v x
  let ux := dotProd F n u x
  let A := F.mul (w i) (F.add (F.mul vx (u j)) (F.mul ux (v j)))
  let B := F.mul (w j) (F.add (F.mul vx (u i)) (F.mul ux (v i)))
  change F.add (F.add d A) (F.neg (F.add d B)) =
    F.add (F.mul vx (F.add (F.mul (w i) (u j)) (F.neg (F.mul (w j) (u i)))))
          (F.mul ux (F.add (F.mul (w i) (v j)) (F.neg (F.mul (w j) (v i)))))
  -- Cancel the symmetric Kronecker delta `d`
  have hcancel : F.add (F.add d A) (F.neg (F.add d B)) = F.add A (F.neg B) := by
    rw [F.neg_add_distrib, F.add_comm d A, F.add_assoc A d (F.add (F.neg d) (F.neg B)),
        ← F.add_assoc d (F.neg d) (F.neg B), F.add_neg, F.zero_add]
  rw [hcancel]
  -- Expand A and -B and regroup by `vx` and `ux`
  have hA : A = F.add (F.mul vx (F.mul (w i) (u j))) (F.mul ux (F.mul (w i) (v j))) := by
    change F.mul (w i) (F.add (F.mul vx (u j)) (F.mul ux (v j))) = _
    rw [F.left_distrib,
        ← F.mul_assoc (w i) vx (u j), F.mul_comm (w i) vx, F.mul_assoc vx (w i) (u j),
        ← F.mul_assoc (w i) ux (v j), F.mul_comm (w i) ux, F.mul_assoc ux (w i) (v j)]
  have hB : F.neg B =
      F.add (F.mul vx (F.neg (F.mul (w j) (u i)))) (F.mul ux (F.neg (F.mul (w j) (v i)))) := by
    change F.neg (F.mul (w j) (F.add (F.mul vx (u i)) (F.mul ux (v i)))) = _
    rw [F.left_distrib, F.neg_add_distrib,
        ← F.mul_assoc (w j) vx (u i), F.mul_comm (w j) vx, F.mul_assoc vx (w j) (u i),
        ← F.mul_assoc (w j) ux (v i), F.mul_comm (w j) ux, F.mul_assoc ux (w j) (v i),
        ← F.mul_neg vx (F.mul (w j) (u i)), ← F.mul_neg ux (F.mul (w j) (v i))]
  rw [hA, hB, F.left_distrib vx, F.left_distrib ux]
  let p1 := F.mul vx (F.mul (w i) (u j))
  let q1 := F.mul ux (F.mul (w i) (v j))
  let p2 := F.mul vx (F.neg (F.mul (w j) (u i)))
  let q2 := F.mul ux (F.neg (F.mul (w j) (v i)))
  change F.add (F.add p1 q1) (F.add p2 q2) = F.add (F.add p1 p2) (F.add q1 q2)
  rw [F.add_assoc p1 q1 (F.add p2 q2), ← F.add_assoc q1 p2 q2,
      F.add_comm q1 p2, F.add_assoc p2 q1 q2, ← F.add_assoc p1 p2 (F.add q1 q2)]

/-- Collinearity Collapse Theorem (Necessity Boundary): if BOTH routing vectors `u = alpha * w`
    and `v = beta * w` are collinear with output vector `w`, the gated block collapses to a
    conservative rank-1 curl-free map (`J - J^T = 0` identically for all `x`). -/
theorem bilinearGate_curl_zero_of_collinear (F : OrderedCharZeroField) (n : Nat)
    (w x : Fin n → F.R) (alpha beta : F.R) (i j : Fin n) :
    jacCurl F (bilinearGateJac F n (fun k => F.mul alpha (w k)) (fun k => F.mul beta (w k)) w x) i j =
      F.zero := by
  rw [bilinearGate_curl_exact]
  have hw1 : wedge2 F w (fun k => F.mul alpha (w k)) i j = F.zero := by
    unfold wedge2
    have heq : F.mul (w i) (F.mul alpha (w j)) = F.mul (w j) (F.mul alpha (w i)) := by
      rw [← F.mul_assoc, F.mul_comm (w i) alpha, F.mul_assoc,
          ← F.mul_assoc (w j) alpha (w i), F.mul_comm (w j) alpha, F.mul_assoc,
          F.mul_comm (w i) (w j)]
    exact F.sub_eq_zero_of_eq _ _ heq
  have hw2 : wedge2 F w (fun k => F.mul beta (w k)) i j = F.zero := by
    unfold wedge2
    have heq : F.mul (w i) (F.mul beta (w j)) = F.mul (w j) (F.mul beta (w i)) := by
      rw [← F.mul_assoc, F.mul_comm (w i) beta, F.mul_assoc,
          ← F.mul_assoc (w j) beta (w i), F.mul_comm (w j) beta, F.mul_assoc,
          F.mul_comm (w i) (w j)]
    exact F.sub_eq_zero_of_eq _ _ heq
  rw [hw1, hw2, F.mul_zero, F.mul_zero, F.zero_add]

/-- Non-Collinearity Nonzero-Curl Separation Theorem (Sufficiency):
    At any input `x` lying on the gate hyperplane `u · x = 0` with nonzero value activation
    `v · x != 0`, whenever `w` and `u` are non-collinear (`w_i u_j - w_j u_i != 0`), the
    bilinear gated block has STRICTLY nonzero antisymmetric curl `(J - J^T)_{ij}(x) != 0`. -/
theorem bilinearGate_curl_ne_zero_on_gate_hyperplane (F : OrderedCharZeroField) (n : Nat)
    (u v w x : Fin n → F.R) (i j : Fin n)
    (hux : dotProd F n u x = F.zero) (hvx : dotProd F n v x ≠ F.zero)
    (hnoncol : wedge2 F w u i j ≠ F.zero) :
    jacCurl F (bilinearGateJac F n u v w x) i j ≠ F.zero := by
  rw [bilinearGate_curl_exact, hux, F.zero_mul, F.add_zero]
  exact F.mul_ne_zero _ _ hvx hnoncol

/-- Exact Cross-Hessian Persistence (Smooth `beta = 1` / `beta -> 0` Survival):
    The directional second derivative `D^2 F_gate(x)[a, b]` equals
    `((u · a)(v · b) + (u · b)(v · a)) * w`, independent of `x` and non-vanishing whenever
    `w_i != 0` and `(u · a)(v · b) + (u · b)(v · a) != 0`. -/
def bilinearGateCrossHessian (F : OrderedCharZeroField) (n : Nat)
    (u v w a b : Fin n → F.R) (i : Fin n) : F.R :=
  F.mul (F.add (F.mul (dotProd F n u a) (dotProd F n v b))
               (F.mul (dotProd F n u b) (dotProd F n v a))) (w i)

/-- Exact finite-difference identity verifying `bilinearGateCrossHessian` equals the exact
    second cross-difference `F(x+a+b) - F(x+a) - F(x+b) + F(x)` identically for ALL `x, a, b`
    (zero truncation error!). -/
theorem bilinearGate_crossDiff_exact (F : OrderedCharZeroField) (n : Nat)
    (u v w x a b : Fin n → F.R) (i : Fin n) :
    F.add (F.sub (bilinearGateMap F n u v w (fun k => F.add (F.add (x k) (a k)) (b k)) i)
                 (bilinearGateMap F n u v w (fun k => F.add (x k) (a k)) i))
          (F.sub (bilinearGateMap F n u v w x i)
                 (bilinearGateMap F n u v w (fun k => F.add (x k) (b k)) i)) =
      bilinearGateCrossHessian F n u v w a b i := by
  unfold bilinearGateMap bilinearGateCrossHessian OrderedCharZeroField.sub
  have hu_ab : dotProd F n u (fun k => F.add (F.add (x k) (a k)) (b k)) =
      F.add (F.add (dotProd F n u x) (dotProd F n u a)) (dotProd F n u b) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_add_left,
        dotProd_comm F n x u, dotProd_comm F n a u, dotProd_comm F n b u]
  have hv_ab : dotProd F n v (fun k => F.add (F.add (x k) (a k)) (b k)) =
      F.add (F.add (dotProd F n v x) (dotProd F n v a)) (dotProd F n v b) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_add_left,
        dotProd_comm F n x v, dotProd_comm F n a v, dotProd_comm F n b v]
  have hu_a : dotProd F n u (fun k => F.add (x k) (a k)) =
      F.add (dotProd F n u x) (dotProd F n u a) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_comm F n x u, dotProd_comm F n a u]
  have hv_a : dotProd F n v (fun k => F.add (x k) (a k)) =
      F.add (dotProd F n v x) (dotProd F n v a) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_comm F n x v, dotProd_comm F n a v]
  have hu_b : dotProd F n u (fun k => F.add (x k) (b k)) =
      F.add (dotProd F n u x) (dotProd F n u b) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_comm F n x u, dotProd_comm F n b u]
  have hv_b : dotProd F n v (fun k => F.add (x k) (b k)) =
      F.add (dotProd F n v x) (dotProd F n v b) := by
    rw [dotProd_comm, dotProd_add_left, dotProd_comm F n x v, dotProd_comm F n b v]
  rw [hu_ab, hv_ab, hu_a, hv_a, hu_b, hv_b]
  let xi := x i
  let ai := a i
  let bi := b i
  let wi := w i
  let ux := dotProd F n u x
  let ua := dotProd F n u a
  let ub := dotProd F n u b
  let vx := dotProd F n v x
  let va := dotProd F n v a
  let vb := dotProd F n v b
  -- Step 1: linear residual part cancels cleanly
  have hlin : F.add (F.add (F.add (F.add xi ai) bi) (F.neg (F.add xi ai)))
                    (F.add xi (F.neg (F.add xi bi))) = F.zero := by
    rw [F.add_comm (F.add xi ai) bi, F.add_assoc bi (F.add xi ai) (F.neg (F.add xi ai)),
        F.add_neg, F.add_zero]
    rw [F.neg_add_distrib, ← F.add_assoc xi (F.neg xi) (F.neg bi), F.add_neg, F.zero_add,
        F.add_neg]
  -- Step 2: scalar bilinear part simplifies to ua*vb + ub*va
  have hquad : F.add (F.add (F.mul (F.add (F.add ux ua) ub) (F.add (F.add vx va) vb))
                            (F.neg (F.mul (F.add ux ua) (F.add vx va))))
                     (F.add (F.mul ux vx)
                            (F.neg (F.mul (F.add ux ub) (F.add vx vb)))) =
      F.add (F.mul ua vb) (F.mul ub va) := by
    have h1 : F.mul (F.add (F.add ux ua) ub) (F.add (F.add vx va) vb) =
        F.add (F.mul (F.add ux ua) (F.add vx va))
              (F.add (F.mul (F.add ux ua) vb)
                     (F.add (F.mul ub (F.add vx va)) (F.mul ub vb))) := by
      rw [F.right_distrib, F.left_distrib (F.add ux ua), F.left_distrib ub, F.add_assoc]
    have h2 : F.add (F.mul (F.add (F.add ux ua) ub) (F.add (F.add vx va) vb))
                    (F.neg (F.mul (F.add ux ua) (F.add vx va))) =
        F.add (F.mul (F.add ux ua) vb) (F.add (F.mul ub (F.add vx va)) (F.mul ub vb)) := by
      rw [h1, F.add_comm (F.mul (F.add ux ua) (F.add vx va)),
          F.add_assoc, F.add_neg, F.add_zero]
    have h3 : F.mul (F.add ux ub) (F.add vx vb) =
        F.add (F.mul ux vx) (F.add (F.mul ux vb) (F.add (F.mul ub vx) (F.mul ub vb))) := by
      rw [F.right_distrib, F.left_distrib ux, F.left_distrib ub, F.add_assoc]
    have h4 : F.add (F.mul ux vx) (F.neg (F.mul (F.add ux ub) (F.add vx vb))) =
        F.neg (F.add (F.mul ux vb) (F.add (F.mul ub vx) (F.mul ub vb))) := by
      rw [h3, F.neg_add_distrib, ← F.add_assoc, F.add_neg, F.zero_add]
    rw [h2, h4, F.right_distrib ux ua vb, F.left_distrib ub vx va]
    -- Regroup `(ux*vb + ua*vb) + ((ub*vx + ub*va) + ub*vb)` as `(ua*vb + ub*va) + (ux*vb + (ub*vx + ub*vb))`
    have hreg : F.add (F.add (F.mul ux vb) (F.mul ua vb))
                      (F.add (F.add (F.mul ub vx) (F.mul ub va)) (F.mul ub vb)) =
        F.add (F.add (F.mul ua vb) (F.mul ub va))
              (F.add (F.mul ux vb) (F.add (F.mul ub vx) (F.mul ub vb))) := by
      let c1 := F.mul ux vb
      let c2 := F.mul ua vb
      let c3 := F.mul ub vx
      let c4 := F.mul ub va
      let c5 := F.mul ub vb
      change F.add (F.add c1 c2) (F.add (F.add c3 c4) c5) =
        F.add (F.add c2 c4) (F.add c1 (F.add c3 c5))
      rw [F.add_comm c1 c2, F.add_assoc c2 c1 (F.add (F.add c3 c4) c5)]
      rw [F.add_assoc c2 c4 (F.add c1 (F.add c3 c5))]
      apply congrArg (fun t => F.add c2 t)
      rw [F.add_comm c3 c4, F.add_assoc c4 c3 c5, ← F.add_assoc c1 c4 (F.add c3 c5),
          F.add_comm c1 c4, F.add_assoc c4 c1 (F.add c3 c5)]
    rw [hreg, F.add_assoc, F.add_neg, F.add_zero]
  -- Combine Steps 1 & 2
  let L1 := F.add (F.add xi ai) bi
  let L2 := F.add xi ai
  let L3 := xi
  let L4 := F.add xi bi
  let Q1 := F.mul (F.add (F.add ux ua) ub) (F.add (F.add vx va) vb)
  let Q2 := F.mul (F.add ux ua) (F.add vx va)
  let Q3 := F.mul ux vx
  let Q4 := F.mul (F.add ux ub) (F.add vx vb)
  change F.add (F.add (F.add L1 (F.mul Q1 wi)) (F.neg (F.add L2 (F.mul Q2 wi))))
               (F.add (F.add L3 (F.mul Q3 wi)) (F.neg (F.add L4 (F.mul Q4 wi)))) =
    F.mul (F.add (F.mul ua vb) (F.mul ub va)) wi
  have hpair : ∀ a1 b1 a2 b2 : F.R,
      F.add (F.add a1 b1) (F.neg (F.add a2 b2)) =
        F.add (F.add a1 (F.neg a2)) (F.add b1 (F.neg b2)) := by
    intro a1 b1 a2 b2
    rw [F.neg_add_distrib, F.add_assoc a1 b1 (F.add (F.neg a2) (F.neg b2)),
        ← F.add_assoc b1 (F.neg a2) (F.neg b2), F.add_comm b1 (F.neg a2),
        F.add_assoc (F.neg a2) b1 (F.neg b2), ← F.add_assoc a1 (F.neg a2)]
  rw [hpair L1 (F.mul Q1 wi) L2 (F.mul Q2 wi), hpair L3 (F.mul Q3 wi) L4 (F.mul Q4 wi)]
  have hswap : ∀ p1 q1 p2 q2 : F.R,
      F.add (F.add p1 q1) (F.add p2 q2) = F.add (F.add p1 p2) (F.add q1 q2) := by
    intro p1 q1 p2 q2
    rw [F.add_assoc p1 q1 (F.add p2 q2), ← F.add_assoc q1 p2 q2,
        F.add_comm q1 p2, F.add_assoc p2 q1 q2, ← F.add_assoc p1 p2]
  rw [hswap, hlin, F.zero_add]
  rw [← F.neg_mul Q2 wi, ← F.right_distrib, ← F.neg_mul Q4 wi, ← F.right_distrib,
      ← F.right_distrib, hquad]

-- ==========================================================================
-- Part 4: Concrete Rational 3D Witness (Untied SwiGLU Curl = 1 vs Tied = 0)
-- ==========================================================================

/-- Standard basis vector `e_k` in `qField^3`. -/
def basisVec3Q (k : Nat) (i : Fin 3) : qField.R :=
  match Nat.decEq i.val k with
  | isTrue _ => qField.one
  | isFalse _ => qField.zero

/-- Concrete Constructive Witness: on `qField^3` with `u = e_0, v = e_1, w = e_2` and
    `x = e_1` (lying on gate hyperplane `u · x = 0`, `v · x = 1`), the bilinear gated block
    has exact antisymmetric curl `(J - J^T)_{2,0}(x) = +1 != 0`, while the matched tied-MLP
    gradient block has curl `= 0` identically. -/
theorem swiglu_vs_tied_curl_witness_q :
    jacCurl qField (bilinearGateJac qField 3 (basisVec3Q 0) (basisVec3Q 1) (basisVec3Q 2) (basisVec3Q 1))
      ⟨2, by omega⟩ ⟨0, by omega⟩ = qField.one ∧
    jacCurl qField (bilinearGateJac qField 3 (basisVec3Q 0) (basisVec3Q 1) (basisVec3Q 2) (basisVec3Q 1))
      ⟨2, by omega⟩ ⟨0, by omega⟩ ≠ qField.zero ∧
    jacCurl qField (potentialResidualJac qField (tiedMlpHessian qField [(qField.one, basisVec3Q 0)]))
      ⟨2, by omega⟩ ⟨0, by omega⟩ = qField.zero := by
  have hcur : jacCurl qField
      (bilinearGateJac qField 3 (basisVec3Q 0) (basisVec3Q 1) (basisVec3Q 2) (basisVec3Q 1))
      ⟨2, by omega⟩ ⟨0, by omega⟩ = qField.one := by
    rw [bilinearGate_curl_exact]
    have hvx : dotProd qField 3 (basisVec3Q 1) (basisVec3Q 1) = qField.one := Quot.sound rfl
    have hux : dotProd qField 3 (basisVec3Q 0) (basisVec3Q 1) = qField.zero := Quot.sound rfl
    have hwu : wedge2 qField (basisVec3Q 2) (basisVec3Q 0) ⟨2, by omega⟩ ⟨0, by omega⟩ = qField.one :=
      Quot.sound rfl
    rw [hvx, hux, hwu, qField.zero_mul, qField.add_zero, qField.one_mul]
  refine ⟨hcur, ?_, ?_⟩
  · rw [hcur]
    exact qField.ne_zero_of_pos qField.one qField.zero_lt_one
  · exact (tied_mlp_residual_zero_curl qField 3 [(qField.one, basisVec3Q 0)]).1
      ⟨2, by omega⟩ ⟨0, by omega⟩

end TransverseDAG
