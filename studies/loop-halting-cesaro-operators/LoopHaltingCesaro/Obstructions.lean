import LoopHaltingCesaro.Contraction

namespace LoopHaltingCesaro

-- h_t = 10(1 - (p/d)^t). Compare both readings at denominator d^(2t).
def reading (p d t : Nat) := 10 * (d^t - p^t)
def falseHalt (p d t : Nat) :=
  let a := reading p d t * d^t
  let b := reading p d (t+t)
  let twiceBoundary := a+b
  0 < p ∧ p < d ∧ 0 < a ∧
  20 * (reading p d (t+1) - d * reading p d t) < d * reading p d t ∧
  2*a < twiceBoundary ∧ twiceBoundary < 2*b ∧ b < 10*d^(t+t)

theorem haltHalf : falseHalt 1 2 4 := by unfold falseHalt; decide
theorem haltTenths : falseHalt 9 10 11 := by unfold falseHalt; decide
theorem haltTwentieths : falseHalt 19 20 14 := by unfold falseHalt; decide
theorem haltFiftieths : falseHalt 49 50 17 := by unfold falseHalt; decide
theorem haltHundredths : falseHalt 99 100 19 := by unfold falseHalt; decide

-- h_t = 1 + 9^t/(2·10^t), correct iff h_t > 2.
theorem wrongAttractor (t : Nat) : 2*10^t + 9^t < 2*10^t + 2*10^t := by
  apply Nat.add_lt_add_left
  have h : 9^t ≤ 10^t := Nat.pow_le_pow_left (by decide) _
  exact Nat.lt_of_le_of_lt h (by
    have u := Nat.mul_lt_mul_of_pos_right (show 1 < 2 by decide)
      (Nat.pow_pos (show 0 < 10 by decide) (n := t))
    rw [Nat.one_mul] at u
    exact u)

theorem decay (t : Nat) : (9+t)*9^t ≤ 9*10^t := by
  induction t with
  | zero => exact Nat.le_refl _
  | succ t ih =>
    have h : (9+t.succ)*9 ≤ (9+t)*10 := by
      change (9+t+1)*9 ≤ _
      rw [distribute (9+t) 1 9, Nat.one_mul, Nat.mul_succ (9+t) 9]
      exact Nat.add_le_add_left (Nat.le_add_right ..) _
    rw [Nat.pow_succ, Nat.mul_comm (9^t), ← assocMul, Nat.pow_succ, Nat.mul_comm (10^t)]
    refine Nat.le_trans (Nat.mul_le_mul_right _ h) ?_
    rw [assocMul, Nat.mul_comm 10, ← assocMul, Nat.mul_comm 10, ← assocMul]
    exact Nat.mul_le_mul_right 10 ih

-- For t ≥ 9n both distance and relative step are strictly below 1/n
-- (cross products remain meaningful even for n = 0).
theorem wrongConvergence (n t : Nat) (ht : 9*n ≤ t) :
    n*9^t < 2*10^t ∧ n*9^t < 10*(2*10^t + 9^t) := by
  have h := Nat.le_trans (Nat.mul_le_mul_right (9^t)
    (Nat.le_trans ht (Nat.le_add_left t 9))) (decay t)
  rw [assocMul] at h
  have u : n*9^t ≤ 10^t := Nat.le_of_mul_le_mul_left h (by decide)
  have v : 10^t < 2*10^t := by
    rw [Nat.mul_comm, Nat.mul_succ, Nat.mul_one]
    exact Nat.lt_add_of_pos_right (Nat.pow_pos (by decide))
  have w := Nat.lt_of_le_of_lt u v
  refine ⟨w, Nat.lt_of_lt_of_le w (Nat.le_trans (Nat.le_add_right _ (9^t)) ?_)⟩
  exact Nat.le_mul_of_pos_left _ (by decide)

end LoopHaltingCesaro
