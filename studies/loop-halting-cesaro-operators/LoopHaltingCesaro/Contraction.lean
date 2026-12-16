import Init

namespace LoopHaltingCesaro

-- (a,b) denotes a - b. Equality of values uses cross addition.
abbrev Z := Nat × Nat
def same (x y : Z) := x.1 + y.2 = y.1 + x.2
def plus (x y : Z) : Z := (x.1 + y.1, x.2 + y.2)
def opp (x : Z) : Z := (x.2, x.1)
def minus (x y : Z) := plus x (opp y)
def scale (a : Nat) (x : Z) : Z := (a*x.1, a*x.2)

theorem assocMul (a b c : Nat) : a*b*c = a*(b*c) := by
  induction c with
  | zero => rfl
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ b, Nat.mul_add, ih]

theorem distribute (a b c : Nat) : (a+b)*c = a*c+b*c := by
  rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

theorem composeScale (a b : Nat) (x : Z) :
    scale a (scale b x) = scale (a*b) x :=
  Prod.ext (assocMul a b x.1).symm (assocMul a b x.2).symm

structure Rate where
  p : Nat
  gap : Nat
  positive : 0 < p
  strict : 0 < gap

def Rate.d (r : Rate) := r.p + r.gap

-- The denominator at time t is d^t. The initial residual is h₀ - h*.
def residual (r : Rate) (e : Z) : Nat → Z
  | 0 => e
  | t+1 => scale r.p (residual r e t)

theorem closedForm (r : Rate) (e : Z) (t : Nat) :
    residual r e t = scale (r.p^t) e := by
  induction t with
  | zero => exact Prod.ext (Nat.one_mul _).symm (Nat.one_mul _).symm
  | succ t ih =>
    change scale r.p (residual r e t) = _
    rw [ih, composeScale, Nat.pow_succ, Nat.mul_comm]

-- d e_t - e_{t+1} = gap e_t at the common denominator d^(t+1).
theorem amplification (r : Rate) (e : Z) (t : Nat) :
    same (scale r.gap (residual r e t))
      (opp (minus (residual r e (t+1)) (scale r.d (residual r e t)))) := by
  change r.gap * _ + (r.p * (residual r e t).1 + r.d * (residual r e t).2) =
    (r.p * (residual r e t).2 + r.d * (residual r e t).1) + r.gap * _
  unfold Rate.d
  rw [distribute, distribute]
  conv => lhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
  conv => rhs; simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem vectorTrajectory {n : Nat} (r : Rate) (e : Fin n → Z) (t : Nat) (i : Fin n) :
    residual r (e i) t = scale (r.p^t) (e i) ∧
    same (scale r.gap (residual r (e i) t))
      (opp (minus (residual r (e i) (t+1)) (scale r.d (residual r (e i) t)))) :=
  ⟨closedForm .., amplification ..⟩

theorem horizon (r : Rate) (e : Z) (t k : Nat) :
    residual r e (t+k) = scale (r.p^k) (residual r e t) := by
  induction k with
  | zero => exact closedForm r (residual r e t) 0
  | succ k ih =>
    change scale r.p (residual r e (t+k)) = _
    rw [ih, composeScale, Nat.pow_succ, Nat.mul_comm]

-- Progress as a fraction of the incoming distance is (d^k - p^k)/d^k.
theorem progressBound (r : Rate) (k : Nat) :
    r.p^k ≤ r.d^k ∧ r.d^k - r.p^k ≤ r.d^k :=
  ⟨Nat.pow_le_pow_left (Nat.le_add_right ..) _, Nat.sub_le ..⟩

theorem doublingGain (r : Rate) (e : Z) (t : Nat) :
    residual r e (t+t) = scale (r.p^t) (residual r e t) :=
  horizon r e t t

-- At most k times the initial step can be covered in k loops.
theorem finiteProgress (r : Rate) (k : Nat) :
    r.d^(k+1) ≤ r.p^(k+1) + (k+1)*r.gap*r.d^k := by
  induction k with
  | zero =>
    rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_zero, Nat.pow_zero, Nat.one_mul, Nat.one_mul, Nat.one_mul, Nat.mul_one]
    exact Nat.le_refl _
  | succ k ih =>
    let m := (k+1)*r.gap*r.d^k
    have h := Nat.mul_le_mul_right r.p ih
    rw [distribute] at h
    have u := Nat.le_trans h (Nat.add_le_add_left
      (Nat.mul_le_mul_left m (show r.p ≤ r.d from Nat.le_add_right ..)) _)
    have v := Nat.add_le_add_right u (r.d^(k+1)*r.gap)
    rw [← Nat.mul_add, Nat.add_assoc] at v
    rw [Nat.pow_succ r.d (k+1), Nat.pow_succ r.p (k+1), distribute (k+1) 1,
      Nat.one_mul, distribute, Nat.mul_comm r.gap, Nat.pow_succ r.d k, ← assocMul ((k+1)*r.gap)]
    exact v

-- The second block gains exactly (p/d)^t times the first block's gain.
theorem secondBlock (r : Rate) (e : Z) (t : Nat) :
    minus (residual r e (t+t)) (scale (r.d^t) (residual r e t)) =
    scale (r.p^t) (minus (residual r e t) (scale (r.d^t) e)) := by
  rw [doublingGain, closedForm, composeScale (r.d^t), Nat.mul_comm (r.d^t)]
  dsimp only [minus, plus, opp, scale]
  rw [Nat.mul_add, Nat.mul_add, assocMul, assocMul]

end LoopHaltingCesaro
