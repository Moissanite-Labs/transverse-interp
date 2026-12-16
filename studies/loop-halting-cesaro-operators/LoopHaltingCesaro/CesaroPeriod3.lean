import LoopHaltingCesaro.Contraction

namespace LoopHaltingCesaro

abbrev Matrix := (Int × Int) × (Int × Int)
def R : Matrix := ((0,-1),(1,-1))
def eye : Matrix := ((1,0),(0,1))
def mm (a b : Matrix) : Matrix :=
  ((a.1.1*b.1.1+a.1.2*b.2.1, a.1.1*b.1.2+a.1.2*b.2.2),
   (a.2.1*b.1.1+a.2.2*b.2.1, a.2.1*b.1.2+a.2.2*b.2.2))
def ma (a b : Matrix) : Matrix :=
  ((a.1.1+b.1.1,a.1.2+b.1.2),(a.2.1+b.2.1,a.2.2+b.2.2))

theorem squareR : mm R R = ((-1,1),(-1,0)) := rfl
theorem cubeR : mm (mm R R) R = eye := rfl
theorem sumR : ma (ma eye R) (mm R R) = ((0,0),(0,0)) := rfl
theorem detTrace : R.1.1*R.2.2-R.1.2*R.2.1 = 1 ∧ R.1.1+R.2.2 = -1 := ⟨rfl,rfl⟩

abbrev V := Z × Z
def equal (u v : V) := same u.1 v.1 ∧ same u.2 v.2
def add (u v : V) : V := (plus u.1 v.1, plus u.2 v.2)
def sub (u v : V) : V := (minus u.1 v.1, minus u.2 v.2)
def rot (v : V) : V := (opp v.2, minus v.1 v.2)
def product (x y : Z) : Z := (x.1*y.1+x.2*y.2, x.1*y.2+x.2*y.1)
def q (v : V) := plus (minus (product v.1 v.1) (product v.1 v.2)) (product v.2 v.2)

-- Normalise each side separately to avoid propositional extensionality.
set_option maxHeartbeats 3000000 in
theorem invariantQ (v : V) : same (q (rot v)) (q v) := by
  obtain ⟨⟨a,b⟩,⟨c,d⟩⟩ := v
  dsimp only [same, q, product, rot, minus, plus, opp]
  conv => lhs; simp only [Nat.mul_add, distribute, Nat.mul_comm, Nat.add_assoc,
    Nat.add_comm, Nat.add_left_comm]
  conv => rhs; simp only [Nat.mul_add, distribute, Nat.mul_comm, Nat.add_assoc,
    Nat.add_comm, Nat.add_left_comm]

def orbit (c x : V) : Nat → V
  | 0 => x
  | t+1 => add c (rot (sub (orbit c x t) c))

set_option maxHeartbeats 3000000 in
theorem periodThree (c x : V) (t : Nat) : equal (orbit c x (t+3)) (orbit c x t) := by
  rw [orbit, orbit, orbit]
  generalize orbit c x t = u
  obtain ⟨⟨a,b⟩,⟨d,e⟩⟩ := u
  obtain ⟨⟨f,g⟩,⟨i,j⟩⟩ := c
  constructor <;> dsimp only [same, add, rot, sub, minus, plus, opp]
  all_goals
    conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

set_option maxHeartbeats 1500000 in
theorem cesaro (c x : V) (t : Nat) :
    equal (add (add (orbit c x t) (orbit c x (t+1))) (orbit c x (t+2)))
      (add (add c c) c) := by
  rw [orbit, orbit, orbit]
  generalize orbit c x t = u
  obtain ⟨⟨a,b⟩,⟨d,e⟩⟩ := u
  obtain ⟨⟨f,g⟩,⟨i,j⟩⟩ := c
  constructor <;> dsimp only [same, add, rot, sub, minus, plus, opp]
  all_goals
    conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem cancel {a b k : Nat} (h : k+a = k+b) : a = b := by
  cases Nat.lt_trichotomy a b with
  | inl u => exact False.elim (Nat.lt_irrefl _ (h ▸ Nat.add_lt_add_left u k))
  | inr u =>
    cases u with
    | inl v => exact v
    | inr v => exact False.elim (Nat.lt_irrefl _ (h ▸ Nat.add_lt_add_left v k))

theorem stationary {v : V} (h : equal (rot v) v) : v.1.1 = v.1.2 ∧ v.2.1 = v.2.2 := by
  obtain ⟨a,b⟩ := h
  change v.2.2 + v.1.2 = v.1.1 + v.2.1 at a
  change (v.1.1+v.2.2)+v.2.2 = v.2.1+(v.1.2+v.2.1) at b
  have y : v.2.2 = v.2.1 := by
    apply Nat.eq_of_mul_eq_mul_left (show 0 < 3 by decide)
    rw [Nat.mul_comm, Nat.mul_comm 3, Nat.mul_succ, Nat.mul_succ _ 2,
      Nat.mul_succ _ 1, Nat.mul_succ _ 1, Nat.mul_one, Nat.mul_one]
    apply cancel (k := v.1.2)
    calc
      _ = (v.2.2+v.1.2)+v.2.2+v.2.2 := by
        conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
        conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      _ = ((v.1.1+v.2.2)+v.2.2)+v.2.1 := by
        rw [a]
        conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
        conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      _ = _ := by
        rw [b]
        conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
        conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
  rw [y, Nat.add_comm v.1.1] at a
  exact ⟨(cancel a).symm, y.symm⟩

theorem centred {x c : Z} (h : (minus x c).1 = (minus x c).2) : same x c :=
  h.trans (Nat.add_comm ..)

theorem removeCentre {x c : Z} (h : same (plus c x) c) : x.1 = x.2 := by
  apply cancel (k := c.1+c.2)
  calc
    _ = (c.1+x.1)+c.2 := by
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    _ = c.1+(c.2+x.2) := h
    _ = _ := by
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem away (c x : V) (hx : ¬ equal x c) (t : Nat) : ¬ equal (orbit c x t) c := by
  induction t with
  | zero => exact hx
  | succ t ih =>
    intro h
    rw [orbit] at h
    have hy : (sub (orbit c x t) c).2.2 = (sub (orbit c x t) c).2.1 := removeCentre h.1
    have hh := removeCentre h.2
    change (sub (orbit c x t) c).1.1 + (sub (orbit c x t) c).2.2 =
      (sub (orbit c x t) c).1.2 + (sub (orbit c x t) c).2.1 at hh
    rw [hy, Nat.add_comm, Nat.add_comm _ (sub (orbit c x t) c).2.1] at hh
    exact ih ⟨centred (cancel hh), centred hy.symm⟩

theorem undoShift {x y c : Z} (h : same (plus c x) y) : same x (minus y c) := by
  dsimp only [same, minus, plus, opp]
  calc
    _ = (c.1+x.1)+y.2 := by
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    _ = y.1+(c.2+x.2) := h
    _ = _ := by
      conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem nonzeroStep (c x : V) (hx : ¬ equal x c) (t : Nat) :
    ¬ equal (orbit c x (t+1)) (orbit c x t) := by
  intro h
  rw [orbit] at h
  have s := stationary (v := sub (orbit c x t) c) ⟨undoShift h.1, undoShift h.2⟩
  exact away c x hx t ⟨centred s.1, centred s.2⟩

end LoopHaltingCesaro
