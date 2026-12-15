-- SPDX-License-Identifier: MIT
-- Exact Cayley-Menger Gram determinant G(u, v) = ||u||^2 ||v||^2 - <u, v>^2:
-- discrete Lagrange identity, unconditional non-negativity, collinearity equivalence,
-- strict positivity off collinearity, and exact algebraic Heron equivalence 16 Delta^2 = 4 G(u, v).
-- Zero Mathlib, zero Classical.choice, zero Quot.sound, zero sorry, zero omega.

import PortalBraid.RmsNormTangent

namespace PortalBraid

/-- Exact 2x2 Gram determinant `G(u, v) = ||u||^2 ||v||^2 - <u, v>^2`. -/
def gramDet (F : OrderedField) (d : Nat) (u v : Vec F d) : F.R :=
  F.sub (F.mul (normSq F d u) (normSq F d v)) (F.sq (dot F d u v))

/-- Theorem 29: Discrete Lagrange identity in arbitrary dimension `d`:
    `sum_{i,j} (u_i v_j - u_j v_i)^2 = 2 * G(u, v)`. -/
theorem lagrange_identity (F : OrderedField) (d : Nat) (u v : Vec F d) :
    finSum F d (fun i => finSum F d (fun j =>
      F.sq (F.sub (F.mul (u i) (v j)) (F.mul (u j) (v i))))) =
    F.mul F.two (gramDet F d u v) := by
  have hterm : ∀ i j : Fin d,
      F.sq (F.sub (F.mul (u i) (v j)) (F.mul (u j) (v i))) =
      F.add (F.sub (F.mul (F.sq (u i)) (F.sq (v j)))
                   (F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))))
            (F.mul (F.sq (u j)) (F.sq (v i))) := by
    intro i j
    unfold OrderedField.sq OrderedField.sub
    rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_neg, F.neg_mul, F.neg_mul_neg]
    have ht1 : F.mul (F.mul (u i) (v j)) (F.mul (u i) (v j)) = F.mul (F.mul (u i) (u i)) (F.mul (v j) (v j)) := by
      rw [F.mul_assoc (u i) (v j), ← F.mul_assoc (v j) (u i) (v j), F.mul_comm (v j) (u i),
          F.mul_assoc (u i) (v j) (v j), ← F.mul_assoc (u i) (u i)]
    have ht4 : F.mul (F.mul (u j) (v i)) (F.mul (u j) (v i)) = F.mul (F.mul (u j) (u j)) (F.mul (v i) (v i)) := by
      rw [F.mul_assoc (u j) (v i), ← F.mul_assoc (v i) (u j) (v i), F.mul_comm (v i) (u j),
          F.mul_assoc (u j) (v i) (v i), ← F.mul_assoc (u j) (u j)]
    have hmid1 : F.mul (F.mul (u i) (v j)) (F.mul (u j) (v i)) = F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)) := by
      rw [F.mul_assoc (u i) (v j), ← F.mul_assoc (v j) (u j) (v i), F.mul_comm (v j) (u j),
          F.mul_assoc (u j) (v j) (v i), F.mul_comm (v j) (v i), ← F.mul_assoc (u j) (v i) (v j),
          F.mul_comm (u j) (v i), F.mul_assoc (v i) (u j) (v j), ← F.mul_assoc (u i) (v i)]
    have hmid2 : F.mul (F.mul (u j) (v i)) (F.mul (u i) (v j)) = F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)) := by
      rw [F.mul_comm, hmid1]
    rw [ht1, ht4, hmid1, hmid2, F.mul_two_eq_add, F.neg_add_distrib]
    rw [F.add_assoc (F.mul (F.mul (u i) (u i)) (F.mul (v j) (v j))),
        ← F.add_assoc (F.neg (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j))))
                      (F.neg (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))),
        ← F.add_assoc (F.mul (F.mul (u i) (u i)) (F.mul (v j) (v j)))]
  have hexp :
      finSum F d (fun i => finSum F d (fun j => F.sq (F.sub (F.mul (u i) (v j)) (F.mul (u j) (v i))))) =
      finSum F d (fun i => finSum F d (fun j =>
        F.add (F.sub (F.mul (F.sq (u i)) (F.sq (v j)))
                     (F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))))
              (F.mul (F.sq (u j)) (F.sq (v i))))) :=
    finSum_congr F d _ _ (fun i => finSum_congr F d _ _ (fun j => hterm i j))
  rw [hexp]
  -- Split double sum into 3 separable double sums.
  have hsplit :
      finSum F d (fun i => finSum F d (fun j =>
        F.add (F.sub (F.mul (F.sq (u i)) (F.sq (v j)))
                     (F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))))
              (F.mul (F.sq (u j)) (F.sq (v i))))) =
      F.add (F.sub (finSum F d (fun i => finSum F d (fun j => F.mul (F.sq (u i)) (F.sq (v j)))))
                   (finSum F d (fun i => finSum F d (fun j => F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))))))
            (finSum F d (fun i => finSum F d (fun j => F.mul (F.sq (u j)) (F.sq (v i))))) := by
    have hinner : ∀ i : Fin d,
        finSum F d (fun j =>
          F.add (F.sub (F.mul (F.sq (u i)) (F.sq (v j)))
                       (F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))))
                (F.mul (F.sq (u j)) (F.sq (v i)))) =
        F.add (F.sub (finSum F d (fun j => F.mul (F.sq (u i)) (F.sq (v j))))
                     (finSum F d (fun j => F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j))))))
              (finSum F d (fun j => F.mul (F.sq (u j)) (F.sq (v i)))) := by
      intro i
      unfold OrderedField.sub
      rw [finSum_add F d, finSum_add F d, finSum_neg F d]
    rw [finSum_congr F d _ _ hinner]
    unfold OrderedField.sub
    rw [finSum_add F d, finSum_add F d, finSum_neg F d]
  rw [hsplit]
  have hs1 :
      finSum F d (fun i => finSum F d (fun j => F.mul (F.sq (u i)) (F.sq (v j)))) =
      F.mul (normSq F d u) (normSq F d v) := by
    have h1 : ∀ i : Fin d,
        finSum F d (fun j => F.mul (F.sq (u i)) (F.sq (v j))) = F.mul (F.sq (u i)) (normSq F d v) :=
      fun i => finSum_smul_left F (F.sq (u i)) d (fun j => F.sq (v j))
    rw [finSum_congr F d _ _ h1, finSum_smul_right F (normSq F d v) d (fun i => F.sq (u i))]
    rfl
  have hs3 :
      finSum F d (fun i => finSum F d (fun j => F.mul (F.sq (u j)) (F.sq (v i)))) =
      F.mul (normSq F d u) (normSq F d v) := by
    rw [finSum_swap F d d]
    exact hs1
  have hs2 :
      finSum F d (fun i => finSum F d (fun j => F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j))))) =
      F.mul F.two (F.sq (dot F d u v)) := by
    have h1 : ∀ i : Fin d,
        finSum F d (fun j => F.mul F.two (F.mul (F.mul (u i) (v i)) (F.mul (u j) (v j)))) =
        F.mul F.two (F.mul (F.mul (u i) (v i)) (dot F d u v)) := by
      intro i
      rw [finSum_smul_left F F.two d, finSum_smul_left F (F.mul (u i) (v i)) d]
      rfl
    rw [finSum_congr F d _ _ h1, finSum_smul_left F F.two d, finSum_smul_right F (dot F d u v) d]
    rfl
  rw [hs1, hs2, hs3]
  unfold gramDet OrderedField.sub
  rw [F.mul_two_eq_add, F.mul_two_eq_add, F.neg_add_distrib]
  let X := F.mul (normSq F d u) (normSq F d v)
  let NY := F.neg (F.sq (dot F d u v))
  change F.add (F.add X (F.add NY NY)) X = F.add (F.add X NY) (F.add X NY)
  rw [← F.add_assoc X NY NY, F.add_assoc (F.add X NY) NY X, F.add_comm NY X]

/-- Theorem 30: Unconditional non-negativity of the Cayley-Menger Gram determinant:
    `0 <= ||u||^2 ||v||^2 - <u, v>^2` for all `u, v` in arbitrary dimension `d`. -/
theorem cayley_menger_gram_nonneg (F : OrderedField) (d : Nat) (u v : Vec F d) :
    F.le F.zero (gramDet F d u v) := by
  have hsum_nn : F.le F.zero (F.mul F.two (gramDet F d u v)) := by
    rw [← lagrange_identity F d u v]
    exact finSum_nonneg F d _ (fun i => finSum_nonneg F d _ (fun j => F.sq_nonneg _))
  have hinv_pos : F.lt F.zero (F.inv F.two) := F.inv_pos_of_pos F.two F.two_pos
  have hmul := F.mul_le_mul_pos_right F.zero (F.mul F.two (gramDet F d u v)) (F.inv F.two) hsum_nn hinv_pos
  rw [F.zero_mul, F.mul_comm F.two (gramDet F d u v), F.mul_assoc,
      F.mul_inv_cancel F.two F.two_ne_zero, F.mul_one] at hmul
  exact hmul

/-- Theorem 31: Collinear vectors yield identically zero Gram determinant:
    `v = c * u -> G(u, v) = 0`. -/
theorem cayley_menger_gram_zero_of_collinear (F : OrderedField) (d : Nat)
    (c : F.R) (u v : Vec F d) (hcol : ∀ i : Fin d, v i = F.mul c (u i)) :
    gramDet F d u v = F.zero := by
  have hdot : dot F d u v = F.mul c (normSq F d u) := by
    have hcongr : dot F d u v = dot F d u (vecSmul F d c u) :=
      finSum_congr F d _ _ (fun i => by rw [hcol i]; rfl)
    rw [hcongr, dot_smul_right]; rfl
  have hnv : normSq F d v = F.mul (F.sq c) (normSq F d u) := by
    have hcongr : normSq F d v = dot F d (vecSmul F d c u) (vecSmul F d c u) :=
      finSum_congr F d _ _ (fun i => by rw [hcol i]; rfl)
    rw [hcongr, dot_smul_left, dot_smul_right, ← F.mul_assoc]; rfl
  unfold gramDet
  rw [hdot, hnv]
  unfold OrderedField.sq
  let S := normSq F d u
  have heq : F.mul S (F.mul (F.mul c c) S) = F.mul (F.mul c S) (F.mul c S) := by
    rw [← F.mul_assoc S (F.mul c c) S, F.mul_comm S (F.mul c c), F.mul_assoc c c S,
        F.mul_assoc c (F.mul c S) S, F.mul_comm (F.mul c S) S, ← F.mul_assoc c S (F.mul c S)]
  change F.sub (F.mul S (F.mul (F.mul c c) S)) (F.mul (F.mul c S) (F.mul c S)) = F.zero
  rw [heq, F.sub_self]

/-- Theorem 32: Converse collinearity theorem via RMSNorm tangent-projection norm identity:
    if `||u||^2 ≠ 0` and `G(u, v) = 0`, then `v` is an exact scalar multiple of `u`
    (`v_i = (<u, v> / ||u||^2) * u_i` for every `i`). -/
theorem cayley_menger_gram_zero_imp_collinear (F : OrderedField) (d : Nat)
    (u v : Vec F d) (hu : normSq F d u ≠ F.zero) (hg : gramDet F d u v = F.zero) :
    ∃ c : F.R, ∀ i : Fin d, v i = F.mul c (u i) := by
  have hp_ns : normSq F d (tangentProj F d u v) = F.zero := by
    rw [rmsnorm_tangent_normSq_eq_gram]
    change F.mul (normSq F d u) (gramDet F d u v) = F.zero
    rw [hg, F.mul_zero]
  have hp_zero : ∀ i : Fin d, tangentProj F d u v i = F.zero :=
    normSq_eq_zero_imp F d (tangentProj F d u v) hp_ns
  refine ⟨F.mul (dot F d u v) (F.inv (normSq F d u)), ?_⟩
  intro i
  have hi := (F.sub_eq_zero_iff _ _).mp (hp_zero i)
  apply F.mul_cancel_left (normSq F d u) (v i) _ hu
  rw [hi, F.mul_comm (dot F d u v) (F.inv (normSq F d u)),
      F.mul_assoc (F.inv (normSq F d u)) (dot F d u v) (u i),
      ← F.mul_assoc (normSq F d u) (F.inv (normSq F d u)) (F.mul (dot F d u v) (u i)),
      F.mul_inv_cancel (normSq F d u) hu, F.one_mul]

/-- Theorem 33: Exact collinearity equivalence for nonzero `u` (`||u||^2 ≠ 0`):
    `G(u, v) = 0 <-> exists c, forall i, v i = c * u i`. -/
theorem cayley_menger_collinear_iff (F : OrderedField) (d : Nat)
    (u v : Vec F d) (hu : normSq F d u ≠ F.zero) :
    gramDet F d u v = F.zero ↔ ∃ c : F.R, ∀ i : Fin d, v i = F.mul c (u i) := by
  constructor
  · exact cayley_menger_gram_zero_imp_collinear F d u v hu
  · intro ⟨c, hcol⟩
    exact cayley_menger_gram_zero_of_collinear F d c u v hcol

/-- Theorem 34: Strict positivity of the Gram determinant off collinearity:
    if `||u||^2 ≠ 0` and `v` is not a scalar multiple of `u`, then `0 < G(u, v)`. -/
theorem cayley_menger_pos_of_noncollinear (F : OrderedField) (d : Nat)
    (u v : Vec F d) (hu : normSq F d u ≠ F.zero)
    (hnc : ¬ ∃ c : F.R, ∀ i : Fin d, v i = F.mul c (u i)) :
    F.lt F.zero (gramDet F d u v) := by
  cases cayley_menger_gram_nonneg F d u v with
  | inl hpos => exact hpos
  | inr hzero =>
    exact False.elim (hnc ((cayley_menger_collinear_iff F d u v hu).mp hzero.symm))

/-- Algebraic Heron expanded polynomial `2(A B + B C + C A) - (A^2 + B^2 + C^2)`
    corresponding to `16 * Area^2 = (a+b+c)(-a+b+c)(a-b+c)(a+b-c)` where `A=a^2, B=b^2, C=c^2`. -/
def heronExpanded16 (F : OrderedField) (A B C : F.R) : F.R :=
  F.sub
    (F.mul F.two (F.add (F.add (F.mul A B) (F.mul B C)) (F.mul C A)))
    (F.add (F.add (F.sq A) (F.sq B)) (F.sq C))

/-- Theorem 35: Exact algebraic equivalence between Heron's polynomial and 4x the Gram determinant:
    setting `A = ||u||^2`, `B = ||v||^2`, `C = ||u + v||^2`, we have
    `2(AB + BC + CA) - (A^2 + B^2 + C^2) = 4 * (||u||^2 ||v||^2 - <u, v>^2)` identically. -/
theorem heron_algebraic_eq_four_gram (F : OrderedField) (d : Nat) (u v : Vec F d) :
    heronExpanded16 F (normSq F d u) (normSq F d v) (normSq F d (vecAdd F d u v)) =
    F.mul F.four (gramDet F d u v) := by
  -- Prove the pure polynomial identity for arbitrary A, B, p with C = A + 2p + B:
  -- 2(AB + B(A+2p+B) + (A+2p+B)A) - (A^2 + B^2 + (A+2p+B)^2) = 4(AB - p^2).
  have hpoly : ∀ (A B p : F.R),
      heronExpanded16 F A B (F.add (F.add A (F.mul F.two p)) B) =
      F.mul F.four (F.sub (F.mul A B) (F.sq p)) := by
    intro A B p
    -- Notice: 2(AB + B(S+2p) + (S+2p)A) - (A^2 + B^2 + (S+2p)^2) where S = A + B
    -- simplifies immediately by letting S = A + B and t = 2p:
    --   BC + CA = (A + B) C = S (S + t) = S^2 + S t
    --   2(AB + S^2 + S t) - (A^2 + B^2 + S^2 + 2 S t + t^2)
    --   = 2 AB + 2 S^2 + 2 S t - A^2 - B^2 - S^2 - 2 S t - t^2
    --   = 2 AB + (S^2 - A^2 - B^2) - t^2 = 2 AB + 2 AB - 4 p^2 = 4(AB - p^2)!
    have hrearr : F.add (F.add A (F.mul F.two p)) B = F.add (F.add A B) (F.mul F.two p) := by
      rw [F.add_assoc, F.add_comm (F.mul F.two p) B, ← F.add_assoc]
    rw [hrearr]
    generalize hS : F.add A B = S
    generalize ht : F.mul F.two p = t
    unfold heronExpanded16 OrderedField.sub
    -- Step 1: BC + CA = S * (S + t) = S^2 + S*t
    have hbc_ca : F.add (F.mul B (F.add S t)) (F.mul (F.add S t) A) =
        F.add (F.sq S) (F.mul S t) := by
      rw [F.mul_comm (F.add S t) A, ← F.right_distrib B A (F.add S t), F.add_comm B A, hS,
          F.left_distrib S S t]
      rfl
    -- Step 2: Expand 2*(AB + (BC + CA)) = 2*AB + (2*S^2 + 2*S*t)
    have hterm1 :
        F.mul F.two (F.add (F.add (F.mul A B) (F.mul B (F.add S t))) (F.mul (F.add S t) A)) =
        F.add (F.add (F.mul F.two (F.mul A B)) (F.add (F.sq S) (F.sq S)))
              (F.mul F.two (F.mul S t)) := by
      rw [F.add_assoc (F.mul A B), hbc_ca, F.left_distrib, F.left_distrib,
          F.mul_two_eq_add (F.sq S), ← F.add_assoc]
    -- Step 3: Expand (S + t)^2 = S^2 + 2*S*t + t^2
    have hsq_st : F.sq (F.add S t) = F.add (F.add (F.sq S) (F.mul F.two (F.mul S t))) (F.sq t) := by
      unfold OrderedField.sq
      rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_comm t S, F.mul_two_eq_add]
      rw [F.add_assoc (F.mul S S), ← F.add_assoc (F.mul S t) (F.mul S t), ← F.add_assoc (F.mul S S)]
    -- Step 4: S^2 = A^2 + 2*AB + B^2
    have hsq_s : F.sq S = F.add (F.add (F.sq A) (F.sq B)) (F.mul F.two (F.mul A B)) := by
      rw [← hS]
      unfold OrderedField.sq
      rw [F.left_distrib, F.right_distrib, F.right_distrib, F.mul_comm B A, F.mul_two_eq_add]
      rw [F.add_assoc (F.mul A A), ← F.add_assoc (F.mul A B) (F.mul A B) (F.mul B B),
          F.add_comm (F.add (F.mul A B) (F.mul A B)) (F.mul B B), ← F.add_assoc (F.mul A A)]
    -- Step 5: t^2 = 4 * p^2
    have hsq_t : F.sq t = F.mul F.four (F.sq p) := by
      rw [← ht]
      unfold OrderedField.sq
      rw [F.mul_assoc F.two p, ← F.mul_assoc p F.two p, F.mul_comm p F.two,
          F.mul_assoc F.two p p, ← F.mul_assoc F.two F.two, F.mul_four_eq_two_mul_two,
          F.mul_assoc F.two F.two]
    rw [hterm1, hsq_st, hsq_t]
    -- Now cancel (A^2 + B^2), S^2, and 2*S*t cleanly!
    have hrhs :
        F.mul F.four (F.add (F.mul A B) (F.neg (F.sq p))) =
        F.add (F.add (F.mul F.two (F.mul A B)) (F.mul F.two (F.mul A B)))
              (F.neg (F.mul F.four (F.sq p))) := by
      rw [F.left_distrib, F.mul_neg]
      unfold OrderedField.four
      rw [F.right_distrib]
    rw [hrhs]
    -- Cancel by adding the negated sum to both sides via add_right_cancel:
    -- Show LHS + ((A^2 + B^2) + ((S^2 + 2*S*t) + 4*p^2)) = RHS + ((A^2 + B^2) + ((S^2 + 2*S*t) + 4*p^2))
    apply F.add_right_cancel _ _
      (F.add (F.add (F.sq A) (F.sq B)) (F.add (F.add (F.sq S) (F.mul F.two (F.mul S t))) (F.mul F.four (F.sq p))))
    rw [F.add_assoc, F.neg_add, F.add_zero]
    -- On RHS, cancel -4*p^2 with +4*p^2 and substitute hsq_s!
    rw [F.add_assoc (F.add (F.mul F.two (F.mul A B)) (F.mul F.two (F.mul A B)))
                    (F.neg (F.mul F.four (F.sq p)))]
    -- Move 4*p^2 in front to cancel with -4*p^2
    have hmove :
        F.add (F.neg (F.mul F.four (F.sq p)))
              (F.add (F.add (F.sq A) (F.sq B))
                     (F.add (F.add (F.sq S) (F.mul F.two (F.mul S t))) (F.mul F.four (F.sq p)))) =
        F.add (F.add (F.sq A) (F.sq B)) (F.add (F.sq S) (F.mul F.two (F.mul S t))) := by
      rw [F.add_comm (F.add (F.sq S) (F.mul F.two (F.mul S t))) (F.mul F.four (F.sq p)),
          ← F.add_assoc (F.add (F.sq A) (F.sq B)) (F.mul F.four (F.sq p)),
          F.add_comm (F.add (F.sq A) (F.sq B)) (F.mul F.four (F.sq p)),
          F.add_assoc (F.mul F.four (F.sq p)),
          ← F.add_assoc (F.neg (F.mul F.four (F.sq p))) (F.mul F.four (F.sq p)),
          F.neg_add, F.zero_add]
    rw [hmove]
    -- Now both sides equal 2*AB + S^2 + S^2 + 2*S*t using hsq_s!
    rw [← F.add_assoc (F.add (F.mul F.two (F.mul A B)) (F.mul F.two (F.mul A B))),
        F.add_assoc (F.mul F.two (F.mul A B)) (F.mul F.two (F.mul A B)) (F.add (F.sq A) (F.sq B)),
        F.add_comm (F.mul F.two (F.mul A B)) (F.add (F.sq A) (F.sq B)),
        ← hsq_s,
        ← F.add_assoc (F.add (F.mul F.two (F.mul A B)) (F.sq S)) (F.sq S) (F.mul F.two (F.mul S t)),
        F.add_assoc (F.mul F.two (F.mul A B)) (F.sq S) (F.sq S)]
  rw [normSq_add]
  exact hpoly (normSq F d u) (normSq F d v) (dot F d u v)

end PortalBraid
