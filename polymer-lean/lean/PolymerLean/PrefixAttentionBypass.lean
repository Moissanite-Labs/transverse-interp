-- SPDX-License-Identifier: Apache-2.0
-- PolymerLean Module 3: Autoregressive Prefix-KV Non-Markovian Patching Wall,
-- Single-Token Bypass Invariance, Redundant Multi-Anchor Partial Mask
-- Obstruction, Selective Prefix-Subset Patching Decomposition & Zero-Conflict
-- Characterization (`rd_all` and Readout-Aligned Full-Prefix `FP`), and
-- 2x2 Causal Stitching Diagnostic Identity.
import PolymerLean.FieldQ

namespace PolymerLean

-- ==========================================================================
-- Part 1: Multi-Token Causal Attention Block with Cached Prefix KV
-- ==========================================================================

/-- Valid normalized causal attention weights at token `t`: nonnegative prefix
    weights `alpha : Fin m → F.R` (`s in 1..t-1`) and self weight `alpha_self`,
    summing to `1`. -/
def IsCausalAttentionWeights (F : OrderedCharZeroField) (m : Nat)
    (alpha_self : F.R) (alpha : Fin m → F.R) : Prop :=
  F.le F.zero alpha_self ∧
  (∀ s : Fin m, F.le F.zero (alpha s)) ∧
  F.add alpha_self (finSum F m alpha) = F.one

/-- Scalar prefix-KV bypass contribution `sum_{s < t} alpha_{t,s} <u, v_s>`. -/
def prefixBypass (F : OrderedCharZeroField) (m d : Nat)
    (u : Fin d → F.R) (alpha : Fin m → F.R) (v_pref : Fin m → Fin d → F.R) : F.R :=
  finSum F m (fun s => F.mul (alpha s) (innerProd F d u (v_pref s)))

/-- Full scalar causal attention block readout at position `t`:
    `y(t) = <u, h_t> + alpha_self <u, v_self> + sum_{s < t} alpha_{t,s} <u, v_s>`. -/
def causalBlockReadout (F : OrderedCharZeroField) (m d : Nat)
    (u h_t v_self : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref : Fin m → Fin d → F.R) : F.R :=
  F.add (innerProd F d u h_t)
        (F.add (F.mul alpha_self (innerProd F d u v_self))
               (prefixBypass F m d u alpha v_pref))

/-- Per-prefix-token readout disagreement `<u, v_s - v_s^*>` between clean cached
    prefix value `v_s` and target/donor prefix value `v_s^*`. -/
def prefixConflictScore (F : OrderedCharZeroField) (d : Nat)
    (u v_clean v_tgt : Fin d → F.R) : F.R :=
  innerProd F d u (fun j => F.sub (v_clean j) (v_tgt j))

/-- Masked prefix attention weights retaining only positions where `keep s = true`. -/
def maskPrefixWeights (F : OrderedCharZeroField) (m : Nat)
    (keep : Fin m → Bool) (alpha : Fin m → F.R) (s : Fin m) : F.R :=
  if keep s then alpha s else F.zero

/-- Complete `rd_all` prefix mask zeroing all prefix anchor weights `s < t`. -/
def rdAllWeights (F : OrderedCharZeroField) (m : Nat) : Fin m → F.R :=
  fun _ => F.zero

/-- Selective prefix-KV value patching operator over prefix subset `patchSet : Fin m → Bool`:
    replaces cached prefix value `v_pref_clean s` with transported donor value `v_pref_donor s`
    at patched positions (`patchSet s = true`) and retains `v_pref_clean s` elsewhere.
    Special cases:
    - `patchSet = fun _ => false` (`S = ∅`): Last-Token (`LT`) patching (no prefix tokens patched);
    - `∅ ⊂ S ⊂ {0..m-1}`: Partial-Prefix (`PP`) patching;
    - `fullPrefixPatchSet m` (`patchSet = fun _ => true`, `S = {0..m-1}`): Full-Prefix (`FP`) patching. -/
def patchPrefixValues (F : OrderedCharZeroField) (m d : Nat)
    (patchSet : Fin m → Bool)
    (v_pref_clean v_pref_donor : Fin m → Fin d → F.R) (s : Fin m) : Fin d → F.R :=
  if patchSet s then v_pref_donor s else v_pref_clean s

/-- Full-Prefix (`FP`) patch mask selecting every cached prefix position `s < t`. -/
def fullPrefixPatchSet (m : Nat) : Fin m → Bool :=
  fun _ => true

/-- Readout-aligned prefix transport (`IsPrefixTransportAligned`):
    the transported donor prefix values `v_pref_donor` match `v_pref_tgt` along
    the readout probe `u` at every prefix position (`<u, v_donor_s - v_tgt_s> = 0`).
    Crucially, `v_pref_donor` need NOT equal `v_pref_tgt` coordinatewise; arbitrary
    `u`-orthogonal nullspace residuals (e.g., cross-model bridge projections) cancel. -/
def IsPrefixTransportAligned (F : OrderedCharZeroField) (m d : Nat)
    (u : Fin d → F.R) (v_pref_donor v_pref_tgt : Fin m → Fin d → F.R) : Prop :=
  ∀ s : Fin m, prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s) = F.zero

-- ==========================================================================
-- Part 2: Single-Token Patching Invariance & Strict Conflict Lower Bound
-- ==========================================================================

/-- Main Theorem 3.1 (`single_token_patch_bypass_invariance`):
    Perturbing ONLY the last-token residual `h_t -> h_t + delta_t` shifts the
    block readout by `<u, delta_t>` while leaving the cached prefix-KV bypass
    term `sum_{s < t} alpha_s <u, v_s>` strictly invariant. -/
theorem single_token_patch_bypass_invariance (F : OrderedCharZeroField) (m d : Nat)
    (u h_t delta_t v_self : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref : Fin m → Fin d → F.R) :
    causalBlockReadout F m d u (fun j => F.add (h_t j) (delta_t j)) v_self alpha_self alpha v_pref =
      F.add (causalBlockReadout F m d u h_t v_self alpha_self alpha v_pref)
            (innerProd F d u delta_t) := by
  unfold causalBlockReadout
  rw [innerProd_add_right F d u h_t delta_t]
  rw [F.add_assoc, F.add_comm (innerProd F d u delta_t), ← F.add_assoc]

/-- Exact conflict residual under Last-Token (`LT`) patching with shared weights
    `(alpha_self, alpha)`: replacing `(h_t, v_self)` with `(h_t^*, v_self^*)`
    while leaving cached prefix values `v_pref` unpatched yields exact residual
    `sum_{s < t} alpha_s <u, v_s - v_s^*>`. -/
theorem lt_patch_conflict_exact (F : OrderedCharZeroField) (m d : Nat)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R) :
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) =
      finSum F m (fun s => F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
  unfold causalBlockReadout prefixBypass prefixConflictScore
  have hcancel : ∀ a b c : F.R, F.sub (F.add a b) (F.add a c) = F.sub b c := by
    intro a b c
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.add_assoc, ← F.add_assoc b (F.neg a),
        F.add_comm b (F.neg a), F.add_assoc (F.neg a) b, ← F.add_assoc a (F.neg a),
        F.add_neg, F.zero_add]
  rw [hcancel, hcancel, ← finSum_sub]
  apply finSum_congr
  intro s
  rw [innerProd_sub_right, F.mul_sub]

/-- General unequal-KV conflict residual when cached prefix keys also shift
    attention weights `(alpha_self_c, alpha_c)` vs. `(alpha_self_t, alpha_t)`. -/
theorem lt_patch_conflict_with_kv_shift (F : OrderedCharZeroField) (m d : Nat)
    (u h_t_tgt v_self_tgt : Fin d → F.R)
    (alpha_self_c alpha_self_t : F.R)
    (alpha_c alpha_t : Fin m → F.R)
    (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R) :
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self_c alpha_c v_pref_clean)
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self_t alpha_t v_pref_tgt) =
      F.add (F.mul (F.sub alpha_self_c alpha_self_t) (innerProd F d u v_self_tgt))
            (F.sub (prefixBypass F m d u alpha_c v_pref_clean)
                   (prefixBypass F m d u alpha_t v_pref_tgt)) := by
  unfold causalBlockReadout
  have hcancel : ∀ a b c : F.R, F.sub (F.add a b) (F.add a c) = F.sub b c := by
    intro a b c
    unfold OrderedCharZeroField.sub
    rw [F.neg_add_distrib, F.add_assoc, ← F.add_assoc b (F.neg a),
        F.add_comm b (F.neg a), F.add_assoc (F.neg a) b, ← F.add_assoc a (F.neg a),
        F.add_neg, F.zero_add]
  rw [hcancel, F.sub_mul]
  unfold OrderedCharZeroField.sub
  rw [F.neg_add_distrib, F.add_assoc,
      ← F.add_assoc (prefixBypass F m d u alpha_c v_pref_clean) (F.neg (F.mul alpha_self_t (innerProd F d u v_self_tgt))),
      F.add_comm (prefixBypass F m d u alpha_c v_pref_clean) (F.neg (F.mul alpha_self_t (innerProd F d u v_self_tgt))),
      F.add_assoc (F.neg (F.mul alpha_self_t (innerProd F d u v_self_tgt))), ← F.add_assoc]

/-- Main Theorem 3.2 (`single_token_patch_strict_conflict_lb`):
    Whenever prefix attention weights and conflict scores are nonnegative and at
    least one prefix token `s0` has both `alpha_{s0} > 0` and conflict
    `Delta_{s0} > 0`, single-token (`LT`) patching strictly fails to match the
    target readout with quantitative lower bound `y_LT - y_target >= alpha_{s0} Delta_{s0} > 0`. -/
theorem single_token_patch_strict_conflict_lb (F : OrderedCharZeroField) (m d : Nat)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R)
    (halpha_nn : ∀ s : Fin m, F.le F.zero (alpha s))
    (hconf_nn : ∀ s : Fin m, F.le F.zero (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)))
    (s0 : Fin m)
    (halpha_pos : F.lt F.zero (alpha s0))
    (hconf_pos : F.lt F.zero (prefixConflictScore F d u (v_pref_clean s0) (v_pref_tgt s0))) :
    F.le (F.mul (alpha s0) (prefixConflictScore F d u (v_pref_clean s0) (v_pref_tgt s0)))
         (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
                (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt)) ∧
    F.lt F.zero
         (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
                (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt)) ∧
    causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean ≠
      causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt := by
  rw [lt_patch_conflict_exact]
  have hterm_nn : ∀ s : Fin m,
      F.le F.zero (F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) :=
    fun s => F.mul_nonneg _ _ (halpha_nn s) (hconf_nn s)
  have hlb := finSum_ge_term_of_nonneg F m _ hterm_nn s0
  have hpos_term := F.lt_mul_pos _ _ halpha_pos hconf_pos
  have hpos := F.lt_of_lt_of_le F.zero _ _ hpos_term hlb
  refine ⟨hlb, hpos, ?_⟩
  intro heq
  have hsub0 : F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
                     (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero :=
    F.sub_eq_zero_of_eq _ _ heq
  rw [lt_patch_conflict_exact] at hsub0
  rw [hsub0] at hpos
  exact F.lt_irrefl F.zero hpos

-- ==========================================================================
-- Part 3: Redundant Multi-Anchor Partial Mask Obstruction (`rd_last` / `rd_older`)
-- ==========================================================================

/-- Additive partition of prefix conflict mass across two disjoint anchor sets
    `N_last` (`isLast s = true`) and `N_older` (`isLast s = false`). -/
theorem conflict_partition_last_older (F : OrderedCharZeroField) (m d : Nat)
    (isLast : Fin m → Bool)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R) :
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) =
      F.add
        (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                  (maskPrefixWeights F m isLast alpha) v_pref_clean)
               (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                  (maskPrefixWeights F m isLast alpha) v_pref_tgt))
        (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                  (maskPrefixWeights F m (fun s => !(isLast s)) alpha) v_pref_clean)
               (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                  (maskPrefixWeights F m (fun s => !(isLast s)) alpha) v_pref_tgt)) := by
  rw [lt_patch_conflict_exact, lt_patch_conflict_exact, lt_patch_conflict_exact]
  rw [finSum_split_bool F m isLast (fun s => F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)))]
  have hL : finSum F m (fun s => if isLast s then F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)) else F.zero) =
            finSum F m (fun s => F.mul (maskPrefixWeights F m isLast alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
    apply finSum_congr
    intro s
    unfold maskPrefixWeights
    cases isLast s with
    | false => exact (F.zero_mul _).symm
    | true => rfl
  have hR : finSum F m (fun s => if isLast s then F.zero else F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) =
            finSum F m (fun s => F.mul (maskPrefixWeights F m (fun r => !(isLast r)) alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
    apply finSum_congr
    intro s
    change (if isLast s = true then F.zero else F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) =
           F.mul (if (!(isLast s)) = true then alpha s else F.zero) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))
    cases isLast s with
    | false => rfl
    | true => exact (F.zero_mul _).symm
  rw [hL, hR]

/-- Main Theorem 3.3 (`redundant_anchor_partial_mask_obstruction`):
    If prefix anchors partition into `N_last` (`isLast = true`) and `N_older`
    (`isLast = false`), and BOTH subsets contain an anchor with strictly positive
    attention weight and aligned conflict sign (all terms nonnegative), then:
    (1) Masking ONLY `N_last` (retaining `N_older`) still yields strictly positive conflict;
    (2) Masking ONLY `N_older` (retaining `N_last`) still yields strictly positive conflict. -/
theorem redundant_anchor_partial_mask_obstruction (F : OrderedCharZeroField) (m d : Nat)
    (isLast : Fin m → Bool)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R)
    (halpha_nn : ∀ s : Fin m, F.le F.zero (alpha s))
    (hconf_nn : ∀ s : Fin m, F.le F.zero (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)))
    (s_last s_older : Fin m)
    (hlast_mem : isLast s_last = true)
    (holder_mem : isLast s_older = false)
    (ha_last : F.lt F.zero (alpha s_last))
    (hc_last : F.lt F.zero (prefixConflictScore F d u (v_pref_clean s_last) (v_pref_tgt s_last)))
    (ha_older : F.lt F.zero (alpha s_older))
    (hc_older : F.lt F.zero (prefixConflictScore F d u (v_pref_clean s_older) (v_pref_tgt s_older))) :
    F.lt F.zero
      (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                (maskPrefixWeights F m (fun s => !(isLast s)) alpha) v_pref_clean)
             (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                (maskPrefixWeights F m (fun s => !(isLast s)) alpha) v_pref_tgt)) ∧
    F.lt F.zero
      (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                (maskPrefixWeights F m isLast alpha) v_pref_clean)
             (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self
                (maskPrefixWeights F m isLast alpha) v_pref_tgt)) := by
  constructor
  · have hnn_keep_older : ∀ s : Fin m, F.le F.zero (maskPrefixWeights F m (fun r => !(isLast r)) alpha s) := by
      intro s
      change F.le F.zero (if (!(isLast s)) = true then alpha s else F.zero)
      cases isLast s with
      | false => exact halpha_nn s
      | true => exact F.le_refl F.zero
    have hpos_older : F.lt F.zero (maskPrefixWeights F m (fun r => !(isLast r)) alpha s_older) := by
      change F.lt F.zero (if (!(isLast s_older)) = true then alpha s_older else F.zero)
      rw [holder_mem]
      exact ha_older
    exact (single_token_patch_strict_conflict_lb F m d u h_t_tgt v_self_tgt alpha_self
      (maskPrefixWeights F m (fun r => !(isLast r)) alpha) v_pref_clean v_pref_tgt
      hnn_keep_older hconf_nn s_older hpos_older hc_older).2.1
  · have hnn_keep_last : ∀ s : Fin m, F.le F.zero (maskPrefixWeights F m isLast alpha s) := by
      intro s
      unfold maskPrefixWeights
      cases isLast s with
      | false => exact F.le_refl F.zero
      | true => exact halpha_nn s
    have hpos_last : F.lt F.zero (maskPrefixWeights F m isLast alpha s_last) := by
      unfold maskPrefixWeights
      rw [hlast_mem]
      exact ha_last
    exact (single_token_patch_strict_conflict_lb F m d u h_t_tgt v_self_tgt alpha_self
      (maskPrefixWeights F m isLast alpha) v_pref_clean v_pref_tgt
      hnn_keep_last hconf_nn s_last hpos_last hc_last).2.1

-- ==========================================================================
-- Part 4: Selective Prefix-Subset Patching Decomposition & Exact Zero-Conflict
--         Mechanisms (`rd_all` Masking vs. Readout-Aligned Full-Prefix `FP`)
-- ==========================================================================

/-- Main Theorem 3.4a (`prefix_subset_patch_conflict_exact`):
    Patching an arbitrary prefix subset `patchSet : Fin m → Bool` from clean cached
    prefix values `v_pref_clean` to transported donor values `v_pref_donor` decomposes
    the exact readout conflict against `v_pref_tgt` into the sum of:
    (1) unpatched clean prefix conflict over `patchSet s = false`, plus
    (2) patched donor bridge misalignment error over `patchSet s = true`. -/
theorem prefix_subset_patch_conflict_exact (F : OrderedCharZeroField) (m d : Nat)
    (patchSet : Fin m → Bool)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R) :
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha
             (patchPrefixValues F m d patchSet v_pref_clean v_pref_donor))
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) =
      F.add
        (finSum F m (fun s =>
          F.mul (maskPrefixWeights F m (fun r => !(patchSet r)) alpha s)
                (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))))
        (finSum F m (fun s =>
          F.mul (maskPrefixWeights F m patchSet alpha s)
                (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s)))) := by
  rw [lt_patch_conflict_exact]
  rw [finSum_split_bool F m patchSet
        (fun s => F.mul (alpha s)
          (prefixConflictScore F d u
            (patchPrefixValues F m d patchSet v_pref_clean v_pref_donor s) (v_pref_tgt s)))]
  rw [F.add_comm]
  have hUnpatched :
      finSum F m (fun s =>
        if patchSet s then F.zero
        else F.mul (alpha s)
          (prefixConflictScore F d u
            (patchPrefixValues F m d patchSet v_pref_clean v_pref_donor s) (v_pref_tgt s))) =
      finSum F m (fun s =>
        F.mul (maskPrefixWeights F m (fun r => !(patchSet r)) alpha s)
              (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
    apply finSum_congr
    intro s
    change (if patchSet s = true then F.zero
            else F.mul (alpha s) (prefixConflictScore F d u
              (if patchSet s = true then v_pref_donor s else v_pref_clean s) (v_pref_tgt s))) =
           F.mul (if (!(patchSet s)) = true then alpha s else F.zero)
                 (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))
    cases patchSet s with
    | false => rfl
    | true => exact (F.zero_mul _).symm
  have hPatched :
      finSum F m (fun s =>
        if patchSet s then
          F.mul (alpha s)
            (prefixConflictScore F d u
              (patchPrefixValues F m d patchSet v_pref_clean v_pref_donor s) (v_pref_tgt s))
        else F.zero) =
      finSum F m (fun s =>
        F.mul (maskPrefixWeights F m patchSet alpha s)
              (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) := by
    apply finSum_congr
    intro s
    change (if patchSet s = true then
              F.mul (alpha s) (prefixConflictScore F d u
                (if patchSet s = true then v_pref_donor s else v_pref_clean s) (v_pref_tgt s))
            else F.zero) =
           F.mul (if patchSet s = true then alpha s else F.zero)
                 (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))
    cases patchSet s with
    | false => exact (F.zero_mul _).symm
    | true => rfl
  rw [hUnpatched, hPatched]

/-- Main Theorem 3.4b (`prefix_subset_patch_zero_iff`):
    Under nonnegative prefix attention weights and nonnegative clean & donor conflict
    scores, selective prefix-subset patching achieves exact `0` readout conflict
    **if and only if**:
    (1) every unpatched prefix position (`patchSet s = false`) has either `alpha s = 0`
        or zero clean conflict `<u, v_clean s - v_tgt s> = 0`; AND
    (2) every patched prefix position (`patchSet s = true`) has either `alpha s = 0`
        or zero donor transport error `<u, v_donor s - v_tgt s> = 0`. -/
theorem prefix_subset_patch_zero_iff (F : OrderedCharZeroField) (m d : Nat)
    (patchSet : Fin m → Bool)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R)
    (halpha_nn : ∀ s : Fin m, F.le F.zero (alpha s))
    (hclean_nn : ∀ s : Fin m, F.le F.zero (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)))
    (hdonor_nn : ∀ s : Fin m, F.le F.zero (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) :
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha
             (patchPrefixValues F m d patchSet v_pref_clean v_pref_donor))
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero ↔
      (∀ s : Fin m, patchSet s = false →
        alpha s = F.zero ∨ prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s) = F.zero) ∧
      (∀ s : Fin m, patchSet s = true →
        alpha s = F.zero ∨ prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s) = F.zero) := by
  rw [prefix_subset_patch_conflict_exact]
  have hadd0 : ∀ a b : F.R, F.le F.zero a → F.le F.zero b → F.add a b = F.zero → a = F.zero ∧ b = F.zero := by
    intro a b ha hb hab
    cases ha with
    | inl ha_pos =>
      have hpos := F.add_lt_add_of_lt_of_le F.zero a F.zero b ha_pos hb
      rw [F.zero_add, hab] at hpos
      exact False.elim (F.lt_irrefl F.zero hpos)
    | inr ha_eq =>
      have ha0 : a = F.zero := ha_eq.symm
      rw [ha0, F.zero_add] at hab
      exact ⟨ha0, hab⟩
  have hmul0 : ∀ a b : F.R, F.le F.zero a → F.le F.zero b → F.mul a b = F.zero → a = F.zero ∨ b = F.zero := by
    intro a b ha hb hab
    cases ha with
    | inr ha_eq => exact Or.inl ha_eq.symm
    | inl ha_pos =>
      cases hb with
      | inr hb_eq => exact Or.inr hb_eq.symm
      | inl hb_pos =>
        have hpos := F.lt_mul_pos a b ha_pos hb_pos
        rw [hab] at hpos
        exact False.elim (F.lt_irrefl F.zero hpos)
  have hsum0 : ∀ g : Fin m → F.R, (∀ s : Fin m, F.le F.zero (g s)) → finSum F m g = F.zero → ∀ s : Fin m, g s = F.zero := by
    intro g hnn hzero s
    cases hnn s with
    | inr heq => exact heq.symm
    | inl hpos =>
      have hle := finSum_ge_term_of_nonneg F m g hnn s
      rw [hzero] at hle
      exact False.elim (F.lt_irrefl F.zero (F.lt_of_lt_of_le F.zero (g s) F.zero hpos hle))
  have hunp_term_nn : ∀ s : Fin m,
      F.le F.zero (F.mul (maskPrefixWeights F m (fun r => !(patchSet r)) alpha s)
                         (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
    intro s
    have hw : F.le F.zero (maskPrefixWeights F m (fun r => !(patchSet r)) alpha s) := by
      change F.le F.zero (if (!(patchSet s)) = true then alpha s else F.zero)
      cases patchSet s with
      | false => exact halpha_nn s
      | true => exact F.le_refl F.zero
    exact F.mul_nonneg _ _ hw (hclean_nn s)
  have hpat_term_nn : ∀ s : Fin m,
      F.le F.zero (F.mul (maskPrefixWeights F m patchSet alpha s)
                         (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) := by
    intro s
    have hw : F.le F.zero (maskPrefixWeights F m patchSet alpha s) := by
      unfold maskPrefixWeights
      cases patchSet s with
      | false => exact F.le_refl F.zero
      | true => exact halpha_nn s
    exact F.mul_nonneg _ _ hw (hdonor_nn s)
  constructor
  · intro hzero
    have hboth := hadd0 _ _ (finSum_nonneg F m _ hunp_term_nn) (finSum_nonneg F m _ hpat_term_nn) hzero
    constructor
    · intro s hs
      have hterm := hsum0 _ hunp_term_nn hboth.1 s
      change F.mul (if (!(patchSet s)) = true then alpha s else F.zero)
                   (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)) = F.zero at hterm
      rw [hs] at hterm
      exact hmul0 (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))
        (halpha_nn s) (hclean_nn s) hterm
    · intro s hs
      have hterm := hsum0 _ hpat_term_nn hboth.2 s
      change F.mul (if patchSet s = true then alpha s else F.zero)
                   (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s)) = F.zero at hterm
      rw [hs] at hterm
      exact hmul0 (alpha s) (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))
        (halpha_nn s) (hdonor_nn s) hterm
  · intro hcond
    have h1 : finSum F m (fun s =>
        F.mul (maskPrefixWeights F m (fun r => !(patchSet r)) alpha s)
              (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) = F.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      change F.mul (if (!(patchSet s)) = true then alpha s else F.zero)
                   (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)) = F.zero
      cases hs : patchSet s with
      | true => exact F.zero_mul _
      | false =>
        cases hcond.1 s hs with
        | inl ha0 => rw [ha0]; exact F.zero_mul _
        | inr hc0 => rw [hc0]; exact F.mul_zero _
    have h2 : finSum F m (fun s =>
        F.mul (maskPrefixWeights F m patchSet alpha s)
              (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) = F.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      change F.mul (if patchSet s = true then alpha s else F.zero)
                   (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s)) = F.zero
      cases hs : patchSet s with
      | false => exact F.zero_mul _
      | true =>
        cases hcond.2 s hs with
        | inl ha0 => rw [ha0]; exact F.zero_mul _
        | inr hc0 => rw [hc0]; exact F.mul_zero _
    rw [h1, h2, F.add_zero]

/-- Main Theorem 3.4 (`full_mask_or_full_prefix_zero_conflict`):
    Two distinct zero-conflict mechanisms eliminate prefix-KV conflict:
    (1)-(3) Complete prefix-anchor masking (`rd_all`: `alpha_s = 0` for all `s < t`)
            annihilates the prefix bypass for arbitrary clean/target prefixes
            (`v_pref_clean ≠ v_pref_tgt`), equating the masked readouts.
    (4)-(5) Full-Prefix (`FP`) patching (`patchPrefixValues F m d (fullPrefixPatchSet m) v_pref_clean v_pref_donor`)
            under readout-aligned donor transport (`IsPrefixTransportAligned F m d u v_pref_donor v_pref_tgt`)
            cancels conflict algebraically via `prefix_subset_patch_conflict_exact` even when
            `v_pref_donor ≠ v_pref_tgt` in `u`-orthogonal coordinates, yielding exact `0`
            residual and exact readout equality without attention surgery. -/
theorem full_mask_or_full_prefix_zero_conflict (F : OrderedCharZeroField) (m d : Nat)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_donor v_pref_tgt : Fin m → Fin d → F.R)
    (hfp : IsPrefixTransportAligned F m d u v_pref_donor v_pref_tgt) :
    prefixBypass F m d u (rdAllWeights F m) v_pref_clean = F.zero ∧
    causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_clean =
      causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_tgt ∧
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_clean)
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_tgt) = F.zero ∧
    F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha
             (patchPrefixValues F m d (fullPrefixPatchSet m) v_pref_clean v_pref_donor))
          (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero ∧
    causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha
        (patchPrefixValues F m d (fullPrefixPatchSet m) v_pref_clean v_pref_donor) =
      causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt := by
  have hbp0_c : prefixBypass F m d u (rdAllWeights F m) v_pref_clean = F.zero := by
    unfold prefixBypass rdAllWeights
    exact finSum_eq_zero_of_all_zero F m _ (fun s => F.zero_mul _)
  have hbp0_t : prefixBypass F m d u (rdAllWeights F m) v_pref_tgt = F.zero := by
    unfold prefixBypass rdAllWeights
    exact finSum_eq_zero_of_all_zero F m _ (fun s => F.zero_mul _)
  have hrd_eq :
      causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_clean =
      causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_tgt := by
    unfold causalBlockReadout
    rw [hbp0_c, hbp0_t]
  have hfp_sub :
      F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha
               (patchPrefixValues F m d (fullPrefixPatchSet m) v_pref_clean v_pref_donor))
            (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt) = F.zero := by
    rw [prefix_subset_patch_conflict_exact F m d (fullPrefixPatchSet m) u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean v_pref_donor v_pref_tgt]
    have hUnp0 :
        finSum F m (fun s =>
          F.mul (maskPrefixWeights F m (fun r => !(fullPrefixPatchSet m r)) alpha s)
                (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) = F.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      change F.mul F.zero (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s)) = F.zero
      exact F.zero_mul _
    have hDon0 :
        finSum F m (fun s =>
          F.mul (maskPrefixWeights F m (fullPrefixPatchSet m) alpha s)
                (prefixConflictScore F d u (v_pref_donor s) (v_pref_tgt s))) = F.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      rw [hfp s]
      exact F.mul_zero _
    rw [hUnp0, hDon0, F.add_zero]
  have hfp_eq := F.eq_of_sub_eq_zero _ _ hfp_sub
  exact ⟨hbp0_c, hrd_eq, F.sub_eq_zero_of_eq _ _ hrd_eq, hfp_sub, hfp_eq⟩

/-- Exact 2x2 Causal Stitching Diagnostic Identity (`rd_all x FP`):
    Bypass Magnitude `Delta_bypass = conflict(LT, none) - conflict(LT, rd_all)`
    recovers the exact prefix conflict sum `sum_{s < t} alpha_s <u, v_s - v_s^*>`. -/
theorem causal_stitching_2x2_diagnostic_identity (F : OrderedCharZeroField) (m d : Nat)
    (u h_t_tgt v_self_tgt : Fin d → F.R) (alpha_self : F.R)
    (alpha : Fin m → F.R) (v_pref_clean v_pref_tgt : Fin m → Fin d → F.R) :
    F.sub (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_clean)
                 (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self alpha v_pref_tgt))
          (F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_clean)
                 (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_tgt)) =
      finSum F m (fun s => F.mul (alpha s) (prefixConflictScore F d u (v_pref_clean s) (v_pref_tgt s))) := by
  have h_rd_zero :
      F.sub (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_clean)
            (causalBlockReadout F m d u h_t_tgt v_self_tgt alpha_self (rdAllWeights F m) v_pref_tgt) = F.zero := by
    rw [lt_patch_conflict_exact]
    exact finSum_eq_zero_of_all_zero F m _ (fun s => F.zero_mul _)
  rw [h_rd_zero, F.sub_zero, lt_patch_conflict_exact]

-- ==========================================================================
-- Part 5: Concrete 2-Anchor `d = 2` Witness & R5 Partial-Mask / Partial-Patch
--         Negative Control (`R5_S3`) with Non-Identical Orthogonal Donor
-- ==========================================================================

def twoAnchorU : Fin 2 → QRat
  | ⟨0, _⟩ => qOne
  | ⟨1, _⟩ => qZero

def twoAnchorHTgt : Fin 2 → QRat
  | ⟨0, _⟩ => qOfInt 5
  | ⟨1, _⟩ => qZero

def twoAnchorVSelfTgt : Fin 2 → QRat
  | ⟨0, _⟩ => qOne
  | ⟨1, _⟩ => qZero

def twoAnchorAlphaSelf : QRat := qMk 1 6 (by decide)

def twoAnchorAlpha : Fin 2 → QRat
  | ⟨0, _⟩ => qMk 1 3 (by decide)
  | ⟨1, _⟩ => qMk 1 2 (by decide)

def twoAnchorIsLast : Fin 2 → Bool
  | ⟨0, _⟩ => false
  | ⟨1, _⟩ => true

def twoAnchorVClean : Fin 2 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qMk 5 2 (by decide)
  | ⟨0, _⟩, ⟨1, _⟩ => qOfInt 2
  | ⟨1, _⟩, ⟨0, _⟩ => qOfInt 3
  | ⟨1, _⟩, ⟨1, _⟩ => qOfInt (-1)

def twoAnchorVTgt : Fin 2 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qOne
  | ⟨0, _⟩, ⟨1, _⟩ => qZero
  | ⟨1, _⟩, ⟨0, _⟩ => qOne
  | ⟨1, _⟩, ⟨1, _⟩ => qZero

/-- Transported donor prefix values `twoAnchorVDonor ≠ twoAnchorVTgt` carrying
    nonzero `u`-orthogonal components `(7, -5)` that cancel under probe `u = (1, 0)`. -/
def twoAnchorVDonor : Fin 2 → Fin 2 → QRat
  | ⟨0, _⟩, ⟨0, _⟩ => qOne
  | ⟨0, _⟩, ⟨1, _⟩ => qOfInt 7
  | ⟨1, _⟩, ⟨0, _⟩ => qOne
  | ⟨1, _⟩, ⟨1, _⟩ => qOfInt (-5)

theorem prefix_bypass_2anchor_witness_q :
    IsCausalAttentionWeights qField 2 twoAnchorAlphaSelf twoAnchorAlpha ∧
    twoAnchorVDonor ≠ twoAnchorVTgt ∧
    IsPrefixTransportAligned qField 2 2 twoAnchorU twoAnchorVDonor twoAnchorVTgt ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha twoAnchorVClean)
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha twoAnchorVTgt) =
      qMk 3 2 (by decide) ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVClean)
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVTgt) =
      qMk 1 2 (by decide) ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVClean)
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVTgt) =
      qOne ∧
    qField.lt qZero
      (qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                     (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVClean)
                  (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                     (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVTgt)) ∧
    qField.lt qZero
      (qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                     (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVClean)
                  (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                     (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVTgt)) ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha (patchPrefixValues qField 2 2 twoAnchorIsLast twoAnchorVClean twoAnchorVDonor))
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha twoAnchorVTgt) =
      qMk 1 2 (by decide) ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha
                  (patchPrefixValues qField 2 2 (fun s => !(twoAnchorIsLast s)) twoAnchorVClean twoAnchorVDonor))
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha twoAnchorVTgt) =
      qOne ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (rdAllWeights qField 2) twoAnchorVClean)
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  (rdAllWeights qField 2) twoAnchorVTgt) = qZero ∧
    qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha
                  (patchPrefixValues qField 2 2 (fullPrefixPatchSet 2) twoAnchorVClean twoAnchorVDonor))
               (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                  twoAnchorAlpha twoAnchorVTgt) = qZero := by
  have hwts : IsCausalAttentionWeights qField 2 twoAnchorAlphaSelf twoAnchorAlpha := by
    refine ⟨Or.inl (qMk_lt_of_cross 0 1 1 6 (by decide) (by decide) (by decide)), ?_, ?_⟩
    · intro s
      cases s with
      | mk v hv =>
        match v, hv with
        | 0, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 3 (by decide) (by decide) (by decide))
        | 1, _ => exact Or.inl (qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide))
    · change qAdd (qMk 1 6 (by decide)) (qAdd (qAdd qZero (qMk 1 3 (by decide))) (qMk 1 2 (by decide))) = qOne
      apply qMk_eq_of_cross; decide
  have hdonor_ne : twoAnchorVDonor ≠ twoAnchorVTgt := by
    intro heq
    have hval : twoAnchorVDonor ⟨0, by decide⟩ ⟨1, by decide⟩ = twoAnchorVTgt ⟨0, by decide⟩ ⟨1, by decide⟩ :=
      congrFun (congrFun heq ⟨0, by decide⟩) ⟨1, by decide⟩
    have hpos : qField.lt qZero (qOfInt 7) := qMk_lt_of_cross 0 7 1 1 (by decide) (by decide) (by decide)
    change qOfInt 7 = qZero at hval
    rw [hval] at hpos
    exact qField.lt_irrefl qZero hpos
  have hfp_aligned : IsPrefixTransportAligned qField 2 2 twoAnchorU twoAnchorVDonor twoAnchorVTgt := by
    intro s
    cases s with
    | mk v hv =>
      match v, hv with
      | 0, _ =>
        change qAdd (qAdd qZero (qMul qOne (qAdd qOne (qNeg qOne))))
                    (qMul qZero (qAdd (qOfInt 7) (qNeg qZero))) = qZero
        apply qMk_eq_of_cross; decide
      | 1, _ =>
        change qAdd (qAdd qZero (qMul qOne (qAdd qOne (qNeg qOne))))
                    (qMul qZero (qAdd (qOfInt (-5)) (qNeg qZero))) = qZero
        apply qMk_eq_of_cross; decide
  have hlt_full :
      qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha twoAnchorVClean)
                 (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha twoAnchorVTgt) = qMk 3 2 (by decide) := by
    have heq := lt_patch_conflict_exact qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt
      twoAnchorAlphaSelf twoAnchorAlpha twoAnchorVClean twoAnchorVTgt
    rw [heq]
    change qAdd (qAdd qZero
                  (qMul (qMk 1 3 (by decide))
                    (qAdd (qAdd qZero (qMul qOne (qAdd (qMk 5 2 (by decide)) (qNeg qOne))))
                          (qMul qZero (qAdd (qOfInt 2) (qNeg qZero))))))
                (qMul (qMk 1 2 (by decide))
                  (qAdd (qAdd qZero (qMul qOne (qAdd (qOfInt 3) (qNeg qOne))))
                        (qMul qZero (qAdd (qOfInt (-1)) (qNeg qZero))))) = qMk 3 2 (by decide)
    apply qMk_eq_of_cross; decide
  have hlt_mask_last :
      qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVClean)
                 (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVTgt) =
        qMk 1 2 (by decide) := by
    have heq := lt_patch_conflict_exact qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt
      twoAnchorAlphaSelf (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha)
      twoAnchorVClean twoAnchorVTgt
    rw [heq]
    change qAdd (qAdd qZero
                  (qMul (qMk 1 3 (by decide))
                    (qAdd (qAdd qZero (qMul qOne (qAdd (qMk 5 2 (by decide)) (qNeg qOne))))
                          (qMul qZero (qAdd (qOfInt 2) (qNeg qZero))))))
                (qMul qZero
                  (qAdd (qAdd qZero (qMul qOne (qAdd (qOfInt 3) (qNeg qOne))))
                        (qMul qZero (qAdd (qOfInt (-1)) (qNeg qZero))))) = qMk 1 2 (by decide)
    apply qMk_eq_of_cross; decide
  have hlt_mask_older :
      qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVClean)
                 (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVTgt) = qOne := by
    have heq := lt_patch_conflict_exact qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt
      twoAnchorAlphaSelf (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha)
      twoAnchorVClean twoAnchorVTgt
    rw [heq]
    change qAdd (qAdd qZero
                  (qMul qZero
                    (qAdd (qAdd qZero (qMul qOne (qAdd (qMk 5 2 (by decide)) (qNeg qOne))))
                          (qMul qZero (qAdd (qOfInt 2) (qNeg qZero))))))
                (qMul (qMk 1 2 (by decide))
                  (qAdd (qAdd qZero (qMul qOne (qAdd (qOfInt 3) (qNeg qOne))))
                        (qMul qZero (qAdd (qOfInt (-1)) (qNeg qZero))))) = qOne
    apply qMk_eq_of_cross; decide
  have hpatch_last_only :
      qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha (patchPrefixValues qField 2 2 twoAnchorIsLast twoAnchorVClean twoAnchorVDonor))
                 (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha twoAnchorVTgt) = qMk 1 2 (by decide) := by
    have heq := prefix_subset_patch_conflict_exact qField 2 2 twoAnchorIsLast twoAnchorU twoAnchorHTgt
      twoAnchorVSelfTgt twoAnchorAlphaSelf twoAnchorAlpha twoAnchorVClean twoAnchorVDonor twoAnchorVTgt
    rw [heq]
    have hdon0 :
        finSum qField 2 (fun s =>
          qField.mul (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha s)
                     (prefixConflictScore qField 2 twoAnchorU (twoAnchorVDonor s) (twoAnchorVTgt s))) = qField.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      rw [hfp_aligned s]
      exact qField.mul_zero _
    rw [hdon0, qField.add_zero]
    have hlt_eq := lt_patch_conflict_exact qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
          (maskPrefixWeights qField 2 (fun s => !(twoAnchorIsLast s)) twoAnchorAlpha) twoAnchorVClean twoAnchorVTgt
    rw [← hlt_eq]
    exact hlt_mask_last
  have hpatch_older_only :
      qField.sub (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha
                    (patchPrefixValues qField 2 2 (fun s => !(twoAnchorIsLast s)) twoAnchorVClean twoAnchorVDonor))
                 (causalBlockReadout qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
                    twoAnchorAlpha twoAnchorVTgt) = qOne := by
    have heq := prefix_subset_patch_conflict_exact qField 2 2 (fun s => !(twoAnchorIsLast s)) twoAnchorU twoAnchorHTgt
      twoAnchorVSelfTgt twoAnchorAlphaSelf twoAnchorAlpha twoAnchorVClean twoAnchorVDonor twoAnchorVTgt
    rw [heq]
    have hdon0 :
        finSum qField 2 (fun s =>
          qField.mul (maskPrefixWeights qField 2 (fun r => !(twoAnchorIsLast r)) twoAnchorAlpha s)
                     (prefixConflictScore qField 2 twoAnchorU (twoAnchorVDonor s) (twoAnchorVTgt s))) = qField.zero := by
      apply finSum_eq_zero_of_all_zero
      intro s
      rw [hfp_aligned s]
      exact qField.mul_zero _
    rw [hdon0, qField.add_zero]
    have hneg_not :
        finSum qField 2 (fun s =>
          qField.mul (maskPrefixWeights qField 2 (fun r => !(!(twoAnchorIsLast r))) twoAnchorAlpha s)
                     (prefixConflictScore qField 2 twoAnchorU (twoAnchorVClean s) (twoAnchorVTgt s))) =
        finSum qField 2 (fun s =>
          qField.mul (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha s)
                     (prefixConflictScore qField 2 twoAnchorU (twoAnchorVClean s) (twoAnchorVTgt s))) := by
      apply finSum_congr
      intro s
      change qField.mul (if (!(!(twoAnchorIsLast s))) = true then twoAnchorAlpha s else qZero) _ =
             qField.mul (if twoAnchorIsLast s = true then twoAnchorAlpha s else qZero) _
      cases twoAnchorIsLast s with
      | false => rfl
      | true => rfl
    rw [hneg_not]
    have hlt_eq := lt_patch_conflict_exact qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt twoAnchorAlphaSelf
          (maskPrefixWeights qField 2 twoAnchorIsLast twoAnchorAlpha) twoAnchorVClean twoAnchorVTgt
    rw [← hlt_eq]
    exact hlt_mask_older
  have hfull := full_mask_or_full_prefix_zero_conflict qField 2 2 twoAnchorU twoAnchorHTgt twoAnchorVSelfTgt
    twoAnchorAlphaSelf twoAnchorAlpha twoAnchorVClean twoAnchorVDonor twoAnchorVTgt hfp_aligned
  refine ⟨hwts, hdonor_ne, hfp_aligned, hlt_full, hlt_mask_last, hlt_mask_older, ?_, ?_, hpatch_last_only, hpatch_older_only, hfull.2.2.1, hfull.2.2.2.1⟩
  · rw [hlt_mask_last]
    exact qMk_lt_of_cross 0 1 1 2 (by decide) (by decide) (by decide)
  · rw [hlt_mask_older]
    exact qField.zero_lt_one

end PolymerLean
