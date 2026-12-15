-- SPDX-License-Identifier: MIT
-- Exhaustive axiom audit across all 35 core public PortalBraid theorems.
-- Every declaration must satisfy axioms <= {propext} (0 Classical.choice, 0 Quot.sound, 0 sorryAx).

import PortalBraid

-- PortalBraid/FernCayley.lean (11 core theorems)
#print axioms PortalBraid.rmsNormalize_scale_invariant
#print axioms PortalBraid.fern_zero_homogeneous_anchor_invariant
#print axioms PortalBraid.dual_bank_half_measure_conservation
#print axioms PortalBraid.dual_bank_unscaled_strictly_inflates
#print axioms PortalBraid.orth_preserves_dot
#print axioms PortalBraid.orth_preserves_normSq
#print axioms PortalBraid.orth_iterated_normSq
#print axioms PortalBraid.skew_quadratic_form_zero
#print axioms PortalBraid.cayley_normSq_preservation
#print axioms PortalBraid.cayley_dot_preservation
#print axioms PortalBraid.cayley_one_plus_skew_injective

-- PortalBraid/RidgeWoodbury.lean (9 core theorems)
#print axioms PortalBraid.rank1_intercept_fold_identity
#print axioms PortalBraid.woodbury_tikhonov_denom_pos
#print axioms PortalBraid.woodbury_tikhonov_eigenvalue_lower_bound
#print axioms PortalBraid.woodbury_tikhonov_sq_ceiling
#print axioms PortalBraid.woodbury_tikhonov_filter_sq_bound
#print axioms PortalBraid.woodbury_tikhonov_exact_peak
#print axioms PortalBraid.woodbury_tikhonov_strictly_damps_pinv
#print axioms PortalBraid.pinv_unbounded_above_any_bound
#print axioms PortalBraid.woodbury_scalar_resolvent_identity

-- PortalBraid/RmsNormTangent.lean (8 core theorems)
#print axioms PortalBraid.rmsnorm_tangent_annihilates_radial
#print axioms PortalBraid.rmsnorm_tangent_annihilates_radial_smul
#print axioms PortalBraid.rmsnorm_tangent_preserves_orthogonal
#print axioms PortalBraid.rmsnorm_tangent_output_orthogonal
#print axioms PortalBraid.rmsnorm_tangent_idempotent
#print axioms PortalBraid.rmsnorm_tangent_symmetric
#print axioms PortalBraid.rmsnorm_tangent_preinversion_exact
#print axioms PortalBraid.rmsnorm_tangent_normSq_eq_gram

-- PortalBraid/CayleyMengerGram.lean (7 core theorems)
#print axioms PortalBraid.lagrange_identity
#print axioms PortalBraid.cayley_menger_gram_nonneg
#print axioms PortalBraid.cayley_menger_gram_zero_of_collinear
#print axioms PortalBraid.cayley_menger_gram_zero_imp_collinear
#print axioms PortalBraid.cayley_menger_collinear_iff
#print axioms PortalBraid.cayley_menger_pos_of_noncollinear
#print axioms PortalBraid.heron_algebraic_eq_four_gram
