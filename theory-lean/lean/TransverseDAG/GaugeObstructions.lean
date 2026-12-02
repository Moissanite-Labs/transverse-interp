-- SPDX-License-Identifier: MIT
-- Exact Identifiability Obstructions & Gauge Symmetries Blind to Black-Box Derivatives:
--   1. Neural Clone-Splitting Gauge (output, Jacobian, and Hessian invariant for ANY activation)
--   2. SwiGLU Value-vs-Down Positive Rescaling Gauge vs. Nonlinear Gate Symmetry Breaking
--   3. Rational Projective / RMSNorm Radial-Scaling Gauge & Euler Radial Annihilation (J(x) x = 0)
-- Pure Init Lean 4.36.0 (0 Mathlib, 0 Classical.choice, 0 sorry).

import TransverseDAG.FieldQ

namespace TransverseDAG

-- ==========================================================================
-- Part 1: Exact Neural Clone-Splitting Gauge (0th, 1st, 2nd Order Invariant)
-- ==========================================================================

/-- A single hidden neuron `(wOut, wIn)` in a 1-hidden-layer map `R^n -> R^n`. -/
structure MlpNeuron (F : OrderedCharZeroField) (n : Nat) where
  wOut : Fin n → F.R
  wIn : Fin n → F.R

/-- Forward output `sum_k wOut_k * sigma(wIn_k · x)` of an arbitrary-activation MLP layer. -/
def mlpOutput (F : OrderedCharZeroField) (n : Nat) (sigma : F.R → F.R)
    (neurons : List (MlpNeuron F n)) (x : Fin n → F.R) (i : Fin n) : F.R :=
  match neurons with
  | [] => F.zero
  | nr :: tl =>
    F.add (F.mul (nr.wOut i) (sigma (dotProd F n nr.wIn x))) (mlpOutput F n sigma tl x i)

/-- Stipulated algebraic Jacobian formula of an MLP layer (pure-`Init`, no real-analysis limits;
    independently cross-checked against `Decimal(96)` finite differences in `arm1_verify.py`):
    `J_{ij}(x) = sum_k wOut_{k,i} * sigma'(wIn_k · x) * wIn_{k,j}`. -/
def mlpJac (F : OrderedCharZeroField) (n : Nat) (sigma' : F.R → F.R)
    (neurons : List (MlpNeuron F n)) (x : Fin n → F.R) (i j : Fin n) : F.R :=
  match neurons with
  | [] => F.zero
  | nr :: tl =>
    F.add (F.mul (nr.wOut i) (F.mul (sigma' (dotProd F n nr.wIn x)) (nr.wIn j)))
          (mlpJac F n sigma' tl x i j)

/-- Stipulated algebraic 2nd-order Hessian tensor formula of an MLP layer (pure-`Init`;
    independently cross-checked against `Decimal(96)` finite differences in `arm1_verify.py`):
    `H_{i,a,b}(x) = sum_k wOut_{k,i} * sigma''(wIn_k · x) * wIn_{k,a} * wIn_{k,b}`. -/
def mlpHess (F : OrderedCharZeroField) (n : Nat) (sigma'' : F.R → F.R)
    (neurons : List (MlpNeuron F n)) (x : Fin n → F.R) (i a b : Fin n) : F.R :=
  match neurons with
  | [] => F.zero
  | nr :: tl =>
    F.add (F.mul (nr.wOut i)
            (F.mul (sigma'' (dotProd F n nr.wIn x)) (F.mul (nr.wIn a) (nr.wIn b))))
          (mlpHess F n sigma'' tl x i a b)

/-- Neural Clone-Splitting Obstruction Theorem:
    Replacing a neuron `(w1 + w2, wIn)` by two parallel clones `(w1, wIn)` and `(w2, wIn)`
    leaves output, 1st-order Jacobian, and 2nd-order Hessian IDENTICALLY equal for ALL inputs `x`
    and ANY activation `(sigma, sigma', sigma'')`. -/
theorem neural_clone_splitting_gauge_obstruction (F : OrderedCharZeroField) (n : Nat)
    (sigma sigma' sigma'' : F.R → F.R)
    (w1 w2 wIn : Fin n → F.R) (tl : List (MlpNeuron F n)) :
    (∀ x i, mlpOutput F n sigma (MlpNeuron.mk w1 wIn :: MlpNeuron.mk w2 wIn :: tl) x i =
            mlpOutput F n sigma (MlpNeuron.mk (fun k => F.add (w1 k) (w2 k)) wIn :: tl) x i) ∧
    (∀ x i j, mlpJac F n sigma' (MlpNeuron.mk w1 wIn :: MlpNeuron.mk w2 wIn :: tl) x i j =
              mlpJac F n sigma' (MlpNeuron.mk (fun k => F.add (w1 k) (w2 k)) wIn :: tl) x i j) ∧
    (∀ x i a b, mlpHess F n sigma'' (MlpNeuron.mk w1 wIn :: MlpNeuron.mk w2 wIn :: tl) x i a b =
                mlpHess F n sigma'' (MlpNeuron.mk (fun k => F.add (w1 k) (w2 k)) wIn :: tl) x i a b) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x i
    change F.add (F.mul (w1 i) (sigma (dotProd F n wIn x)))
                 (F.add (F.mul (w2 i) (sigma (dotProd F n wIn x))) (mlpOutput F n sigma tl x i)) =
      F.add (F.mul (F.add (w1 i) (w2 i)) (sigma (dotProd F n wIn x))) (mlpOutput F n sigma tl x i)
    rw [← F.add_assoc, ← F.right_distrib]
  · intro x i j
    change F.add (F.mul (w1 i) (F.mul (sigma' (dotProd F n wIn x)) (wIn j)))
                 (F.add (F.mul (w2 i) (F.mul (sigma' (dotProd F n wIn x)) (wIn j)))
                        (mlpJac F n sigma' tl x i j)) =
      F.add (F.mul (F.add (w1 i) (w2 i)) (F.mul (sigma' (dotProd F n wIn x)) (wIn j)))
            (mlpJac F n sigma' tl x i j)
    rw [← F.add_assoc, ← F.right_distrib]
  · intro x i a b
    change F.add (F.mul (w1 i) (F.mul (sigma'' (dotProd F n wIn x)) (F.mul (wIn a) (wIn b))))
                 (F.add (F.mul (w2 i) (F.mul (sigma'' (dotProd F n wIn x)) (F.mul (wIn a) (wIn b))))
                        (mlpHess F n sigma'' tl x i a b)) =
      F.add (F.mul (F.add (w1 i) (w2 i)) (F.mul (sigma'' (dotProd F n wIn x)) (F.mul (wIn a) (wIn b))))
            (mlpHess F n sigma'' tl x i a b)
    rw [← F.add_assoc, ← F.right_distrib]

-- ==========================================================================
-- Part 2: SwiGLU Value-vs-Down Positive Rescaling Gauge vs. Gate Symmetry Break
-- ==========================================================================

/-- A single gated (SwiGLU / GeGLU) neuron `wDown * (sigma(wGate · x) * (wUp · x))`. -/
structure GatedNeuron (F : OrderedCharZeroField) (n : Nat) where
  wDown : Fin n → F.R
  wGate : Fin n → F.R
  wUp : Fin n → F.R

/-- Forward output of a gated neuron block `sum_k wDown_k * sigma(wGate_k · x) * (wUp_k · x)`. -/
def gatedBlockOutput (F : OrderedCharZeroField) (n : Nat) (sigma : F.R → F.R)
    (neurons : List (GatedNeuron F n)) (x : Fin n → F.R) (i : Fin n) : F.R :=
  match neurons with
  | [] => F.zero
  | g :: tl =>
    F.add (F.mul (g.wDown i) (F.mul (sigma (dotProd F n g.wGate x)) (dotProd F n g.wUp x)))
          (gatedBlockOutput F n sigma tl x i)

/-- Stipulated algebraic Jacobian formula of a gated neuron block (pure-`Init`;
    independently cross-checked against `Decimal(96)` finite differences in `arm1_verify.py`):
    `J_{ij}(x) = sum_k wDown_{k,i} * [sigma'(g·x)(u·x) g_j + sigma(g·x) u_j]`. -/
def gatedBlockJac (F : OrderedCharZeroField) (n : Nat) (sigma sigma' : F.R → F.R)
    (neurons : List (GatedNeuron F n)) (x : Fin n → F.R) (i j : Fin n) : F.R :=
  match neurons with
  | [] => F.zero
  | g :: tl =>
    let gx := dotProd F n g.wGate x
    let ux := dotProd F n g.wUp x
    F.add (F.mul (g.wDown i)
            (F.add (F.mul (F.mul (sigma' gx) ux) (g.wGate j))
                   (F.mul (sigma gx) (g.wUp j))))
          (gatedBlockJac F n sigma sigma' tl x i j)

/-- Rescale the linear value branch `wUp -> lam * wUp` and output `wDown -> lam^{-1} * wDown`. -/
def rescaleGatedValue (F : OrderedCharZeroField) (n : Nat) (lam : F.R)
    (g : GatedNeuron F n) : GatedNeuron F n where
  wDown := fun i => F.mul (F.inv lam) (g.wDown i)
  wGate := g.wGate
  wUp := fun i => F.mul lam (g.wUp i)

/-- Rescale the nonlinear gate branch `wGate -> lam * wGate` and output `wDown -> lam^{-1} * wDown`. -/
def rescaleGatedGate (F : OrderedCharZeroField) (n : Nat) (lam : F.R)
    (g : GatedNeuron F n) : GatedNeuron F n where
  wDown := fun i => F.mul (F.inv lam) (g.wDown i)
  wGate := fun i => F.mul lam (g.wGate i)
  wUp := g.wUp

/-- SwiGLU Value-Branch Rescaling Gauge Theorem (Exact Blindness):
    For ANY activation `(sigma, sigma')` and ANY nonzero scalar `lam != 0`, simultaneously
    scaling `wUp -> lam * wUp` and `wDown -> lam^{-1} * wDown` leaves BOTH the forward output
    AND the full Jacobian identically equal for ALL inputs `x`. -/
theorem swiglu_value_rescaling_gauge_exact (F : OrderedCharZeroField) (n : Nat)
    (sigma sigma' : F.R → F.R) (lam : F.R) (hlam : lam ≠ F.zero)
    (g : GatedNeuron F n) (tl : List (GatedNeuron F n)) :
    (∀ x i, gatedBlockOutput F n sigma (rescaleGatedValue F n lam g :: tl) x i =
            gatedBlockOutput F n sigma (g :: tl) x i) ∧
    (∀ x i j, gatedBlockJac F n sigma sigma' (rescaleGatedValue F n lam g :: tl) x i j =
              gatedBlockJac F n sigma sigma' (g :: tl) x i j) := by
  have hcancel : F.mul (F.inv lam) lam = F.one := F.inv_mul_cancel lam hlam
  refine ⟨?_, ?_⟩
  · intro x i
    unfold gatedBlockOutput rescaleGatedValue
    apply congrArg (fun t => F.add t (gatedBlockOutput F n sigma tl x i))
    rw [dotProd_smul_left]
    let d := g.wDown i
    let s := sigma (dotProd F n g.wGate x)
    let u := dotProd F n g.wUp x
    change F.mul (F.mul (F.inv lam) d) (F.mul s (F.mul lam u)) = F.mul d (F.mul s u)
    rw [F.mul_comm (F.inv lam) d, F.mul_assoc d (F.inv lam) (F.mul s (F.mul lam u))]
    apply congrArg (fun t => F.mul d t)
    rw [F.mul_comm s (F.mul lam u), ← F.mul_assoc (F.inv lam) (F.mul lam u) s,
        ← F.mul_assoc (F.inv lam) lam u, hcancel, F.one_mul, F.mul_comm u s]
  · intro x i j
    unfold gatedBlockJac rescaleGatedValue
    apply congrArg (fun t => F.add t (gatedBlockJac F n sigma sigma' tl x i j))
    rw [dotProd_smul_left]
    let d := g.wDown i
    let s := sigma (dotProd F n g.wGate x)
    let s' := sigma' (dotProd F n g.wGate x)
    let u := dotProd F n g.wUp x
    let gj := g.wGate j
    let uj := g.wUp j
    change F.mul (F.mul (F.inv lam) d)
      (F.add (F.mul (F.mul s' (F.mul lam u)) gj) (F.mul s (F.mul lam uj))) =
      F.mul d (F.add (F.mul (F.mul s' u) gj) (F.mul s uj))
    have ht1 : F.mul (F.mul s' (F.mul lam u)) gj = F.mul lam (F.mul (F.mul s' u) gj) := by
      rw [← F.mul_assoc s' lam u, F.mul_comm s' lam, F.mul_assoc lam s' u,
          F.mul_assoc lam (F.mul s' u) gj]
    have ht2 : F.mul s (F.mul lam uj) = F.mul lam (F.mul s uj) := by
      rw [← F.mul_assoc s lam uj, F.mul_comm s lam, F.mul_assoc lam s uj]
    rw [ht1, ht2, ← F.left_distrib lam,
        F.mul_comm (F.inv lam) d, F.mul_assoc d (F.inv lam),
        ← F.mul_assoc (F.inv lam) lam, hcancel, F.one_mul]

/-- SwiGLU Nonlinear Gate Symmetry-Breaking Theorem:
    Unlike the linear value branch, rescaling the NONLINEAR gate branch `wGate -> lam * wGate,
    wDown -> lam^{-1} * wDown` breaks functional invariance whenever `sigma(lam * z) != lam * sigma(z)`
    and `wDown_i != 0, wUp · x != 0` (proving `SiLU`/`GELU` gate scaling is identifiable!). -/
theorem swiglu_gate_rescaling_breaks_gauge (F : OrderedCharZeroField) (n : Nat)
    (sigma : F.R → F.R) (lam : F.R) (hlam : lam ≠ F.zero)
    (g : GatedNeuron F n) (x : Fin n → F.R) (i : Fin n)
    (hd : g.wDown i ≠ F.zero) (hu : dotProd F n g.wUp x ≠ F.zero)
    (hnonhom : sigma (F.mul lam (dotProd F n g.wGate x)) ≠ F.mul lam (sigma (dotProd F n g.wGate x))) :
    gatedBlockOutput F n sigma [rescaleGatedGate F n lam g] x i ≠
      gatedBlockOutput F n sigma [g] x i := by
  intro heq
  change F.add (F.mul (F.mul (F.inv lam) (g.wDown i))
           (F.mul (sigma (dotProd F n (fun k => F.mul lam (g.wGate k)) x)) (dotProd F n g.wUp x))) F.zero =
         F.add (F.mul (g.wDown i)
           (F.mul (sigma (dotProd F n g.wGate x)) (dotProd F n g.wUp x))) F.zero at heq
  rw [F.add_zero, F.add_zero, dotProd_smul_left] at heq
  -- Multiply both sides by `lam` and cancel `wDown_i` and `wUp · x`
  have h1 := congrArg (fun t => F.mul lam t) heq
  have hL : F.mul lam (F.mul (F.mul (F.inv lam) (g.wDown i))
      (F.mul (sigma (F.mul lam (dotProd F n g.wGate x))) (dotProd F n g.wUp x))) =
      F.mul (g.wDown i) (F.mul (sigma (F.mul lam (dotProd F n g.wGate x))) (dotProd F n g.wUp x)) := by
    rw [← F.mul_assoc lam (F.mul (F.inv lam) (g.wDown i)),
        ← F.mul_assoc lam (F.inv lam) (g.wDown i), F.mul_inv_cancel lam hlam, F.one_mul]
  have hR : F.mul lam (F.mul (g.wDown i)
      (F.mul (sigma (dotProd F n g.wGate x)) (dotProd F n g.wUp x))) =
      F.mul (g.wDown i) (F.mul (F.mul lam (sigma (dotProd F n g.wGate x))) (dotProd F n g.wUp x)) := by
    rw [← F.mul_assoc lam (g.wDown i), F.mul_comm lam (g.wDown i), F.mul_assoc (g.wDown i) lam,
        ← F.mul_assoc lam (sigma (dotProd F n g.wGate x)) (dotProd F n g.wUp x)]
  rw [hL, hR] at h1
  have h2 := congrArg (fun t => F.mul (F.inv (g.wDown i)) t) h1
  rw [← F.mul_assoc, F.inv_mul_cancel (g.wDown i) hd, F.one_mul,
      ← F.mul_assoc, F.inv_mul_cancel (g.wDown i) hd, F.one_mul] at h2
  have h3 := congrArg (fun t => F.mul t (F.inv (dotProd F n g.wUp x))) h2
  rw [F.mul_assoc, F.mul_inv_cancel _ hu, F.mul_one,
      F.mul_assoc, F.mul_inv_cancel _ hu, F.mul_one] at h3
  exact hnonhom h3

/-- Smooth quadratic SiLU Taylor core `sigma(z) = z/2 + z^2/4` in `qField`, witnessing exact
    non-homogeneity at `lam = 2, z = 1` (`sigma(2) = 2 != 2 * sigma(1) = 3/2`). -/
def siluQuadCoreQ (z : QRat) : QRat :=
  qField.add (qField.mul (QRat.mk 1 2 (by omega)) z)
             (qField.mul (QRat.mk 1 4 (by omega)) (qField.mul z z))

theorem siluQuadCoreQ_nonhom_witness :
    siluQuadCoreQ (qField.mul (qField.ofNat 2) qField.one) ≠
      qField.mul (qField.ofNat 2) (siluQuadCoreQ qField.one) := by
  intro heq
  have hL : siluQuadCoreQ (qField.mul (qField.ofNat 2) qField.one) = QRat.mk 2 1 (by omega) :=
    Quot.sound rfl
  have hR : qField.mul (qField.ofNat 2) (siluQuadCoreQ qField.one) = QRat.mk 3 2 (by omega) :=
    Quot.sound rfl
  rw [hL, hR] at heq
  have hq := qrat_exact ⟨2, 1, by omega⟩ ⟨3, 2, by omega⟩ heq
  unfold QFrac.eqv at hq
  change (2 : Int) * 2 = 3 * 1 at hq
  omega

-- ==========================================================================
-- Part 3: Rational Projective / RMSNorm Radial Gauge & Euler Annihilation
-- ==========================================================================

/-- Rational projective normalization tensor `P_{ij}(x) = (x_i * x_j) / ‖x‖^2`
    (exact algebraic outer-product core of `RMSNorm(x) = x / ‖x‖` over any ordered field). -/
def projTensor (F : OrderedCharZeroField) (n : Nat)
    (x : Fin n → F.R) (i j : Fin n) : F.R :=
  F.mul (F.mul (x i) (x j)) (F.inv (sqNorm F n x))

/-- Decidable Nat Kronecker indicator in `F.R` (avoids deprecated `if_pos`/`if_neg`). -/
def kronNat (F : OrderedCharZeroField) (a b : Nat) : F.R :=
  match Nat.decEq a b with
  | isTrue _ => F.one
  | isFalse _ => F.zero

theorem kronNat_eq (F : OrderedCharZeroField) (a b : Nat) (h : a = b) :
    kronNat F a b = F.one := by
  unfold kronNat
  cases Nat.decEq a b with
  | isTrue _ => rfl
  | isFalse hne => exact False.elim (hne h)

theorem kronNat_ne (F : OrderedCharZeroField) (a b : Nat) (h : a ≠ b) :
    kronNat F a b = F.zero := by
  unfold kronNat
  cases Nat.decEq a b with
  | isTrue heq => exact False.elim (h heq)
  | isFalse _ => rfl

/-- Stipulated quotient-rule partial-derivative formula for `d P_{ij}(x) / d x_m`
    (pure-`Init`, no real-analysis limits; independently verified against true `RMSNorm`
    `Decimal(96)` finite differences in `arm1_verify.py` R5_6):
    `((delta_{im} x_j + x_i delta_{jm}) ‖x‖^2 - 2 x_i x_j x_m) / ‖x‖^4`. -/
def projTensorGrad (F : OrderedCharZeroField) (n : Nat)
    (x : Fin n → F.R) (i j m : Fin n) : F.R :=
  let s := sqNorm F n x
  let d_im := kronNat F i.val m.val
  let d_jm := kronNat F j.val m.val
  let term1 := F.mul (F.add (F.mul d_im (x j)) (F.mul (x i) d_jm)) s
  let term2 := F.mul (F.ofNat 2) (F.mul (F.mul (x i) (x j)) (x m))
  F.mul (F.sub term1 term2) (F.inv (F.mul s s))

/-- Exact Radial-Scaling Gauge Invariance of `projTensor`:
    For ALL nonzero scale factors `alpha != 0` and ALL `x` with `‖x‖^2 != 0`,
    `P_{ij}(alpha * x) = P_{ij}(x)` identically. -/
theorem projTensor_radial_invariant (F : OrderedCharZeroField) (n : Nat)
    (alpha : F.R) (halpha : alpha ≠ F.zero) (x : Fin n → F.R)
    (hx : sqNorm F n x ≠ F.zero) (i j : Fin n) :
    projTensor F n (fun k => F.mul alpha (x k)) i j = projTensor F n x i j := by
  unfold projTensor
  rw [sqNorm_smul]
  have ha2 : F.mul alpha alpha ≠ F.zero := F.mul_ne_zero alpha alpha halpha halpha
  rw [F.inv_mul_eq (F.mul alpha alpha) (sqNorm F n x) ha2 hx]
  have hnum : F.mul (F.mul alpha (x i)) (F.mul alpha (x j)) =
      F.mul (F.mul alpha alpha) (F.mul (x i) (x j)) := by
    rw [F.mul_assoc alpha (x i) (F.mul alpha (x j)),
        ← F.mul_assoc (x i) alpha (x j), F.mul_comm (x i) alpha,
        F.mul_assoc alpha (x i) (x j), ← F.mul_assoc alpha alpha]
  rw [hnum, F.mul_assoc (F.mul alpha alpha) (F.mul (x i) (x j)),
      ← F.mul_assoc (F.mul (x i) (x j)) (F.inv (F.mul alpha alpha)),
      F.mul_comm (F.mul (x i) (x j)) (F.inv (F.mul alpha alpha)),
      F.mul_assoc (F.inv (F.mul alpha alpha)) (F.mul (x i) (x j)),
      ← F.mul_assoc (F.mul alpha alpha) (F.inv (F.mul alpha alpha)),
      F.mul_inv_cancel _ ha2, F.one_mul]

/-- Helper: finite Kronecker sum `sum_m kronNat i m * f m = f i`. -/
theorem finSum_kron_mul (F : OrderedCharZeroField) (n : Nat) (i : Fin n) (f : Fin n → F.R) :
    finSum F n (fun m => F.mul (kronNat F i.val m.val) (f m)) = f i := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i.val i.isLt)
  | succ k ih =>
    unfold finSum
    cases hv : i.val with
    | zero =>
      have h0eq : i = ⟨0, Nat.zero_lt_succ k⟩ := Fin.eq_of_val_eq hv
      change F.add (F.mul (kronNat F 0 0) (f ⟨0, Nat.zero_lt_succ k⟩))
                   (finSum F k (fun m => F.mul (kronNat F 0 (m.val + 1))
                     (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩))) = f i
      have hhead : kronNat F 0 0 = F.one := kronNat_eq F 0 0 rfl
      have htail : finSum F k (fun m => F.mul (kronNat F 0 (m.val + 1))
          (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)) = F.zero := by
        have hcon : finSum F k (fun m => F.mul (kronNat F 0 (m.val + 1))
            (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)) = finSum F k (fun _ => F.zero) := by
          apply finSum_congr
          intro m
          have hne : (0 : Nat) ≠ m.val + 1 := by omega
          rw [kronNat_ne F 0 (m.val + 1) hne, F.zero_mul]
        rw [hcon, finSum_zero]
      rw [hhead, F.one_mul, htail, F.add_zero, h0eq]
    | succ r =>
      have hr : r < k := by
        have hi := i.isLt
        omega
      change F.add (F.mul (kronNat F (r + 1) 0) (f ⟨0, Nat.zero_lt_succ k⟩))
                   (finSum F k (fun m => F.mul (kronNat F (r + 1) (m.val + 1))
                     (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩))) = f i
      have hne0 : r + 1 ≠ 0 := by omega
      have hhead : F.mul (kronNat F (r + 1) 0) (f ⟨0, Nat.zero_lt_succ k⟩) = F.zero := by
        rw [kronNat_ne F (r + 1) 0 hne0, F.zero_mul]
      have htail_eq : finSum F k (fun m => F.mul (kronNat F (r + 1) (m.val + 1))
          (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)) =
          finSum F k (fun m => F.mul (kronNat F (⟨r, hr⟩ : Fin k).val m.val)
            (f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)) := by
        apply finSum_congr
        intro m
        cases Nat.decEq r m.val with
        | isTrue hm =>
          have h1 : r + 1 = m.val + 1 := by omega
          rw [kronNat_eq F (r + 1) (m.val + 1) h1, kronNat_eq F r m.val hm]
        | isFalse hm =>
          have h1 : r + 1 ≠ m.val + 1 := by omega
          rw [kronNat_ne F (r + 1) (m.val + 1) h1, kronNat_ne F r m.val hm]
      rw [hhead, F.zero_add, htail_eq, ih ⟨r, hr⟩ (fun m => f ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)]
      have hieq : (⟨r + 1, Nat.succ_lt_succ hr⟩ : Fin (k + 1)) = i := Fin.eq_of_val_eq hv.symm
      rw [hieq]

/-- Euler Radial Annihilation Theorem for RMSNorm / Projective Normalization:
    For ALL dimensions `n`, ALL `x` with `‖x‖^2 != 0`, and ALL entries `(i, j)`, the radial
    directional derivative vanishes identically: `sum_m x_m * (d P_{ij} / d x_m)(x) = 0`. -/
theorem projTensor_euler_radial_annihilation (F : OrderedCharZeroField) (n : Nat)
    (x : Fin n → F.R) (i j : Fin n) :
    finSum F n (fun m => F.mul (x m) (projTensorGrad F n x i j m)) = F.zero := by
  unfold projTensorGrad OrderedCharZeroField.sub
  let s := sqNorm F n x
  let invS2 := F.inv (F.mul s s)
  have hfac : finSum F n (fun m => F.mul (x m)
      (F.mul (F.add (F.mul (F.add (F.mul (kronNat F i.val m.val) (x j))
                                  (F.mul (x i) (kronNat F j.val m.val))) s)
                    (F.neg (F.mul (F.ofNat 2) (F.mul (F.mul (x i) (x j)) (x m))))) invS2)) =
      F.mul invS2 (finSum F n (fun m =>
        F.add (F.mul (F.mul s (x j)) (F.mul (kronNat F i.val m.val) (x m)))
              (F.add (F.mul (F.mul s (x i)) (F.mul (kronNat F j.val m.val) (x m)))
                     (F.neg (F.mul (F.mul (F.ofNat 2) (F.mul (x i) (x j))) (F.mul (x m) (x m))))))) := by
    rw [← finSum_smul]
    apply finSum_congr
    intro m
    let dim := kronNat F i.val m.val
    let djm := kronNat F j.val m.val
    change F.mul (x m) (F.mul (F.add (F.mul (F.add (F.mul dim (x j)) (F.mul (x i) djm)) s)
      (F.neg (F.mul (F.ofNat 2) (F.mul (F.mul (x i) (x j)) (x m))))) invS2) =
      F.mul invS2 (F.add (F.mul (F.mul s (x j)) (F.mul dim (x m)))
        (F.add (F.mul (F.mul s (x i)) (F.mul djm (x m)))
               (F.neg (F.mul (F.mul (F.ofNat 2) (F.mul (x i) (x j))) (F.mul (x m) (x m))))))
    rw [F.mul_comm _ invS2, ← F.mul_assoc (x m) invS2, F.mul_comm (x m) invS2, F.mul_assoc invS2 (x m)]
    apply congrArg (fun t => F.mul invS2 t)
    rw [F.left_distrib (x m), F.right_distrib (F.mul dim (x j)) (F.mul (x i) djm) s,
        F.left_distrib (x m), F.add_assoc]
    have h1 : F.mul (x m) (F.mul (F.mul dim (x j)) s) = F.mul (F.mul s (x j)) (F.mul dim (x m)) := by
      rw [F.mul_comm dim (x j), F.mul_comm (F.mul (x j) dim) s, ← F.mul_assoc s (x j) dim,
          F.mul_comm (x m), F.mul_assoc (F.mul s (x j)) dim (x m)]
    have h2 : F.mul (x m) (F.mul (F.mul (x i) djm) s) = F.mul (F.mul s (x i)) (F.mul djm (x m)) := by
      rw [F.mul_comm (F.mul (x i) djm) s, ← F.mul_assoc s (x i) djm,
          F.mul_comm (x m), F.mul_assoc (F.mul s (x i)) djm (x m)]
    have h3 : F.mul (x m) (F.neg (F.mul (F.ofNat 2) (F.mul (F.mul (x i) (x j)) (x m)))) =
        F.neg (F.mul (F.mul (F.ofNat 2) (F.mul (x i) (x j))) (F.mul (x m) (x m))) := by
      rw [F.mul_neg, F.mul_comm (x m), F.mul_assoc (F.ofNat 2) (F.mul (F.mul (x i) (x j)) (x m)) (x m),
          F.mul_assoc (F.mul (x i) (x j)) (x m) (x m), ← F.mul_assoc (F.ofNat 2)]
    rw [h1, h2, h3]
  rw [hfac, finSum_add, finSum_add, finSum_smul, finSum_smul, finSum_neg, finSum_smul]
  rw [finSum_kron_mul F n i x, finSum_kron_mul F n j x]
  have hs_def : finSum F n (fun m => F.mul (x m) (x m)) = s := rfl
  rw [hs_def]
  have ht1 : F.mul (F.mul s (x j)) (x i) = F.mul (F.mul (x i) (x j)) s := by
    rw [F.mul_assoc s (x j) (x i), F.mul_comm (x j) (x i), F.mul_comm s (F.mul (x i) (x j))]
  have ht2 : F.mul (F.mul s (x i)) (x j) = F.mul (F.mul (x i) (x j)) s := by
    rw [F.mul_assoc s (x i) (x j), F.mul_comm s (F.mul (x i) (x j))]
  have ht3 : F.mul (F.mul (F.ofNat 2) (F.mul (x i) (x j))) s =
      F.add (F.mul (F.mul (x i) (x j)) s) (F.mul (F.mul (x i) (x j)) s) := by
    rw [F.mul_assoc (F.ofNat 2) (F.mul (x i) (x j)) s, F.two_mul]
  rw [ht1, ht2, ht3, ← F.add_assoc, F.add_neg, F.mul_zero]

/-- Corollary Note (1-line congruence): any downstream map `g` preceded by a radially invariant
    normalization layer `N(alpha * x) = N(x)` is blind to positive radial rescaling `x -> alpha * x`.
    (Demoted from core theorem count; the substantive algebraic content lives in
    `projTensor_radial_invariant` and `projTensor_euler_radial_annihilation`.) -/
theorem radial_norm_composition_blindness (F : OrderedCharZeroField) (n : Nat) {Y : Type}
    (N : (Fin n → F.R) → (Fin n → F.R)) (g : (Fin n → F.R) → Y)
    (hN : ∀ alpha x, F.lt F.zero alpha → N (fun k => F.mul alpha (x k)) = N x)
    (alpha : F.R) (hpos : F.lt F.zero alpha) (x : Fin n → F.R) :
    g (N (fun k => F.mul alpha (x k))) = g (N x) := by
  rw [hN alpha x hpos]

end TransverseDAG
