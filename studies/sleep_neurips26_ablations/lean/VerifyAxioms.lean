-- SPDX-License-Identifier: MIT
-- Exhaustive kernel axiom footprint audit for SleepAblations.
-- Every theorem must depend on ZERO axioms ([]).

import SleepAblations

#print axioms SleepAblations.OrderedField.sq_nonneg
#print axioms SleepAblations.OrderedField.lagrange_identity_2d
#print axioms SleepAblations.OrderedField.cauchy_schwarz_2d
#print axioms SleepAblations.OrderedField.am_gm_identity_2
#print axioms SleepAblations.OrderedField.am_gm_2
#print axioms SleepAblations.matMul3_vec
#print axioms SleepAblations.matMul3_assoc
#print axioms SleepAblations.matT3_mul
#print axioms SleepAblations.matMul3_one_right
#print axioms SleepAblations.euc_orth_vanishes
#print axioms SleepAblations.euc_h_orth_leakage
#print axioms SleepAblations.rem_h_orth_vanishes
#print axioms SleepAblations.anisotropic_gain_matched
#print axioms SleepAblations.isotropic_kappa_one_coincidence
#print axioms SleepAblations.anisotropic_retention_ratio_exact
#print axioms SleepAblations.anisotropic_retention_strict_gap
#print axioms SleepAblations.outer2_idempotent
#print axioms SleepAblations.woodbury_rank1_2d_exact
#print axioms SleepAblations.nullspace_erasure_perturbation_exact
#print axioms SleepAblations.qra_nullspace_norm_bound_2d
#print axioms SleepAblations.orth2_preserves_norm
#print axioms SleepAblations.orth2_preserves_frob
#print axioms SleepAblations.right_orth_gram_isospectral_2d
#print axioms SleepAblations.right_orth_gram_isospectral_3d
#print axioms SleepAblations.pion_swap_involution_symmetric_and_orth_3d
#print axioms SleepAblations.pion_swap_action_exact_3d
#print axioms SleepAblations.pion_erasure_preserves_retain_and_gram_3d
#print axioms SleepAblations.parallelogram_sq
#print axioms SleepAblations.fwht4_isometry_and_spike_flattening
#print axioms SleepAblations.cubic_ns_fixed_point
#print axioms SleepAblations.cubic_ns_deriv_zero
#print axioms SleepAblations.cubic_ns_factorizations
#print axioms SleepAblations.cubic_ns_unit_interval_bound
#print axioms SleepAblations.quintic_ns_fixed_point_and_derivs
#print axioms SleepAblations.quintic_ns_overshoot_at_two
#print axioms SleepAblations.muon_ns5_repelling_fixed_point_bracket
#print axioms SleepAblations.polar_express_step1_cancellation_and_overshoot
