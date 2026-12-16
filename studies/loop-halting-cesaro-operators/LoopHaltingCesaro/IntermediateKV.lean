import LoopHaltingCesaro.CesaroPeriod3

namespace LoopHaltingCesaro

-- A current logit and a future plane, in common integer units.
abbrev State := Z × V
def zeroV : V := ((0,0),(0,0))
def current (x : State) : State := (x.1, zeroV)
def future (x : State) : State := ((0,0), x.2)
def merge (x y : State) : State := (x.1,y.2)
def sumState (x y : State) : State := (plus x.1 y.1, add x.2 y.2)
def timesState (a : Z) (x : State) : State :=
  (product a x.1, product a x.2.1, product a x.2.2)
def dot (x y : State) := plus (product x.1 y.1)
  (plus (product x.2.1 y.2.1) (product x.2.2 y.2.2))

theorem splitState (x : State) : sumState (current x) (future x) = x := by
  dsimp only [sumState, current, future, plus, zeroV, add]
  repeat rw [Nat.zero_add]
  rfl

theorem linearProjections (x y : State) (a : Z) :
    current (sumState x y) = sumState (current x) (current y) ∧
    future (sumState x y) = sumState (future x) (future y) ∧
    current (timesState a x) = timesState a (current x) ∧
    future (timesState a x) = timesState a (future x) :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem orthogonal (x y : State) : dot (current x) (future y) = (0,0) := by
  dsimp only [dot, current, future, product, plus, zeroV]
  repeat rw [Nat.zero_mul]
  rfl

-- Use the late current reading and store the intermediate future coordinates.
theorem freezeDominates (mid late : State) (loss : V → Nat)
    (drift : loss mid.2 < loss late.2) :
    current (merge late mid) = current late ∧
    loss (merge late mid).2 < loss late.2 := ⟨rfl,drift⟩

theorem chain {u w z : Z} (h : same u z) (g : same w z) : same u w := by
  apply cancel (k := z.2)
  calc
    _ = (u.1+z.2)+w.2 := by
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    _ = (z.1+w.2)+u.2 := by
      rw [show u.1+z.2 = z.1+u.2 from h]
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    _ = _ := by
      rw [← show w.1+z.2 = z.1+w.2 from g]
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem rotatedDrift (t : Nat) (c v : V) (h : ¬ equal v c) (a b : Z) :
    let mid : State := (a,orbit c v t)
    let late : State := (b,orbit c v (t+4))
    current (merge late mid) = current late ∧
    equal (merge late mid).2 (orbit c v t) ∧ ¬ equal late.2 (orbit c v t) := by
  refine ⟨rfl, ⟨rfl,rfl⟩, ?_⟩
  intro bad
  have p := periodThree c v t
  apply nonzeroStep c v h (t+3)
  exact ⟨chain bad.1 p.1, chain bad.2 p.2⟩

-- Endpoints in half units. Multiply through by twice the denominator.
def aboveMidpoint (start target t : Nat) :=
  (start+target)*4^t + 2*(target-start) < 2*target*4^t

theorem currentTokens :
    (aboveMidpoint 0 8 4 ∧ aboveMidpoint 0 8 8) ∧
    (aboveMidpoint 2 10 4 ∧ aboveMidpoint 2 10 8) ∧
    (aboveMidpoint 1 7 4 ∧ aboveMidpoint 1 7 8) := by
  unfold aboveMidpoint
  decide

theorem driftCrossing : 5*10^4 < 10*9^4 ∧ 10*9^8 < 5*10^8 := by decide

-- Any loss vanishing exactly at the desired phase gives strict improvement.
theorem phaseLoss (t : Nat) (c v : V) (h : ¬ equal v c) (a b : Z)
    (loss : V → Nat) (target : ∀ u, loss u = 0 ↔ equal u (orbit c v t)) :
    let mid : State := (a,orbit c v t)
    let late : State := (b,orbit c v (t+4))
    current (merge late mid) = current late ∧ loss (merge late mid).2 < loss late.2 := by
  have p := rotatedDrift t c v h a b
  refine ⟨p.1, ?_⟩
  change loss (orbit c v t) < loss (orbit c v (t+4))
  rw [(target _).mpr ⟨rfl,rfl⟩]
  exact Nat.pos_of_ne_zero (fun hz => p.2.2 ((target _).mp hz))

end LoopHaltingCesaro
