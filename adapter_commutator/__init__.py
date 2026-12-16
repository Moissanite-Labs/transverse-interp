# SPDX-License-Identifier: MIT
"""Exact edit composition, quantization and tied-block diagnostics."""

from .guards import (
    AdapterGramResult,
    CommutatorAuditResult,
    DareVarianceResult,
    FrechetResult,
    SchurProjectionResult,
    Surd,
    TiesAuditResult,
    adapter_gram_condition,
    dare_excess_variance,
    looped_frechet_derivative,
    low_rank_carry_bit_width,
    quantization_commutator_audit,
    schur_right_project_edit,
    ties_sign_flip_audit,
)

__all__ = [
    "AdapterGramResult",
    "CommutatorAuditResult",
    "DareVarianceResult",
    "FrechetResult",
    "SchurProjectionResult",
    "Surd",
    "TiesAuditResult",
    "adapter_gram_condition",
    "dare_excess_variance",
    "looped_frechet_derivative",
    "low_rank_carry_bit_width",
    "quantization_commutator_audit",
    "schur_right_project_edit",
    "ties_sign_flip_audit",
]
