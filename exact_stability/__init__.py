"""Small exact rational stability tools.

Pure standard library exact arithmetic for small matrices: span edits,
advantage shaping, damped loop contraction, storage phases and
tropical labels. Matrix operands are limited to 32 rows and columns;
use strict integers or fractions.Fraction in ordinary sequences.
"""

from ._matrix import (
    Q,
    add,
    det,
    dot,
    eye,
    is_orthogonal,
    is_pd,
    is_projector,
    is_psd,
    is_square,
    is_symmetric,
    is_zero,
    matmul,
    matvec,
    solve_spd,
    sub,
    transpose,
)
from .editing import Invariance, check_invariance, right_project_edit, schur_forgone_gain
from .policy import a_safe_advantages, partial_credit_positive_check, projected_gram_nonpositive
from .loop import (
    ContractionMargin,
    GaugeCheck,
    jordan_destabilization_threshold,
    jordan_neutral_growth,
    looped_contraction_margin,
    walsh_error_negation_check,
)
from .storage import InverseDistortionEnvelope, inverse_distortion_envelope, risk_psd_phase_check
from .geometry import fwht_sign_variance, tropical_label_radius

__all__ = [
    "Q",
    "add",
    "det",
    "dot",
    "eye",
    "is_orthogonal",
    "is_pd",
    "is_projector",
    "is_psd",
    "is_square",
    "is_symmetric",
    "is_zero",
    "matmul",
    "matvec",
    "solve_spd",
    "sub",
    "transpose",
    "Invariance",
    "check_invariance",
    "right_project_edit",
    "schur_forgone_gain",
    "a_safe_advantages",
    "partial_credit_positive_check",
    "projected_gram_nonpositive",
    "ContractionMargin",
    "GaugeCheck",
    "jordan_destabilization_threshold",
    "jordan_neutral_growth",
    "looped_contraction_margin",
    "walsh_error_negation_check",
    "InverseDistortionEnvelope",
    "inverse_distortion_envelope",
    "risk_psd_phase_check",
    "fwht_sign_variance",
    "tropical_label_radius",
]
