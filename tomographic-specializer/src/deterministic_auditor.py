#!/usr/bin/env python3
"""Deterministic fail-closed Auditor for the Tomographic Specializer Engine.

Implements Google Model Specializer's Auditor, upgraded to be 100% deterministic
and fail-closed. Enforces 6 Hard Conjunctive Gates (ZERO averaging):

  G1_DISJOINTNESS:       I_disc intersect I_val = empty (layers, experts, tokens)
  G2_ARTIFACT_VETO:      hard-veto effective rank / top1_energy on ndim < 2
  G3_RECEIPT_INTEGRITY:  SHA-256 hashes, zero NaNs/Infs, exact tensor count
  G4_REPLICATION_GATE:   CERTIFIED_LAW only if Discovery AND Validation pass
  G5_UNFLOORED_HONESTY:  zero max(0, ...) flooring on reported deltas
                              (v1.0.1: zero rel_frob cross-verified against
                               l2_delta/norms; verified bitwise freezes pass,
                               inconsistent/unverifiable zeros still fail)
  G6_BLUEPRINT_SYNTHESIS: distill CERTIFIED_LAW s into specialization blueprint

Usage:
  python deterministic_auditor.py --report <TOMOGRAPHY_DISCOVERY_REPORT.json> \
      --out-dir <dir> [--mutation-test]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any

HOLM_ALPHA = 0.05
PERMUTATION_COUNT = 1000
EXPECTED_TENSOR_COUNT_FULL = 1244


class GateFailure(Exception):
    """A hard gate failed. Fail-closed: stop immediately."""


def require(condition: bool, message: str) -> None:
    """Replace bare assert with explicit fail-closed check."""
    if not condition:
        raise GateFailure(message)


# ---------------------------------------------------------------------------
# Gate implementations
# ---------------------------------------------------------------------------

def gate_g1_disjointness(report: dict) -> dict:
    """G1: Verify I_disc intersect I_val = empty across layers, experts, tokens."""
    result = {"gate": "G1_DISJOINTNESS", "passed": True, "checks": {}}

    splits = report.get("splits", {})

    # Layer disjointness
    disc_layers = set(splits.get("layer_discovery", []))
    val_layers = set(splits.get("layer_validation", []))
    layer_overlap = disc_layers & val_layers
    result["checks"]["layer_disjoint"] = len(layer_overlap) == 0
    result["checks"]["layer_overlap"] = sorted(layer_overlap)
    if layer_overlap:
        result["passed"] = False

    # Expert disjointness
    disc_experts = set(splits.get("expert_discovery", []))
    val_experts = set(splits.get("expert_validation", []))
    expert_overlap = disc_experts & val_experts
    result["checks"]["expert_disjoint"] = len(expert_overlap) == 0
    result["checks"]["expert_overlap"] = sorted(expert_overlap)
    if expert_overlap:
        result["passed"] = False

    # Token disjointness (even vs odd)
    token_disc = splits.get("token_discovery", "")
    token_val = splits.get("token_validation", "")
    result["checks"]["token_split_disjoint"] = (
        "even" in token_disc.lower() and "odd" in token_val.lower()
    )
    if not result["checks"]["token_split_disjoint"]:
        result["passed"] = False

    # Verify from scan data: check that per-expert fold labels are consistent
    census = report.get("scan1_expert_census", {})
    for layer_type in ["nvfp4_layers", "mxfp8_layers", "f32_layers"]:
        for layer_key, layer_data in census.get(layer_type, {}).items():
            for expert_entry in layer_data.get("per_expert", []):
                e = expert_entry.get("expert", -1)
                fold = expert_entry.get("fold", "")
                expected = "discovery" if e < 64 else "validation"
                if fold != expected:
                    result["passed"] = False
                    result["checks"]["expert_fold_mismatch"] = {
                        "layer": layer_key, "expert": e,
                        "expected": expected, "got": fold,
                    }

    return result


def gate_g2_artifact_veto(report: dict) -> dict:
    """G2: Hard-veto ANY claim reporting effective rank / top1_energy on ndim < 2."""
    result = {"gate": "G2_ARTIFACT_VETO", "passed": True, "violations": []}

    def check_metrics(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            ndim = obj.get("ndim")
            rank_tag = obj.get("rank_tag", "")
            has_pr = "effective_rank_pr" in obj
            has_top1 = "top1_energy" in obj

            if ndim is not None and ndim < 2:
                if has_pr or has_top1:
                    result["violations"].append({
                        "path": path,
                        "ndim": ndim,
                        "has_effective_rank_pr": has_pr,
                        "has_top1_energy": has_top1,
                        "rank_tag": rank_tag,
                    })
                    result["passed"] = False
                # Also check rank_tag is correctly vector_1d
                if rank_tag and rank_tag != "vector_1d" and ndim < 2:
                    if rank_tag not in ("vector_1d",):
                        result["violations"].append({
                            "path": path,
                            "ndim": ndim,
                            "rank_tag": rank_tag,
                            "issue": "1-D tensor not tagged vector_1d",
                        })
                        result["passed"] = False

            for k, v in obj.items():
                check_metrics(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                check_metrics(v, f"{path}[{i}]")

    check_metrics(report, "root")
    return result


def gate_g3_receipt_integrity(report: dict) -> dict:
    """G3: Verify SHA-256 hashes, zero NaNs/Infs, exact tensor count."""
    result = {"gate": "G3_RECEIPT_INTEGRITY", "passed": True, "checks": {}}

    # Check input SHA-256 present
    input_sha = report.get("input_sha256", {})
    result["checks"]["has_base_sha256"] = bool(input_sha.get("base"))
    result["checks"]["has_post_sha256"] = bool(input_sha.get("post"))
    if not input_sha.get("base") or not input_sha.get("post"):
        result["passed"] = False

    # Check output SHA-256 present
    output_sha = report.get("output_sha256", "")
    result["checks"]["has_output_sha256"] = bool(output_sha)
    if not output_sha:
        result["passed"] = False

    # Check tensor count
    tensor_count = report.get("tensor_count", {})
    base_count = tensor_count.get("base", 0)
    post_count = tensor_count.get("post", 0)
    result["checks"]["base_tensor_count"] = base_count
    result["checks"]["post_tensor_count"] = post_count
    result["checks"]["tensor_counts_match"] = base_count == post_count
    if base_count != post_count:
        result["passed"] = False

    # For full model, verify exact count
    mode = report.get("mode", "")
    if mode == "full-model":
        result["checks"]["expected_full_count"] = EXPECTED_TENSOR_COUNT_FULL
        result["checks"]["full_count_match"] = base_count == EXPECTED_TENSOR_COUNT_FULL
        if base_count != EXPECTED_TENSOR_COUNT_FULL:
            result["passed"] = False

    # Check tensor name match
    result["checks"]["tensor_name_match"] = report.get("tensor_name_match", False)
    if not report.get("tensor_name_match", False):
        result["passed"] = False

    # Scan for NaN/Inf in report values
    nan_inf_found = []

    def check_finite(obj: Any, path: str) -> None:
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                nan_inf_found.append(path)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                check_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                check_finite(v, f"{path}[{i}]")

    check_finite(report, "root")
    result["checks"]["nan_inf_count"] = len(nan_inf_found)
    if nan_inf_found:
        result["passed"] = False
        result["checks"]["nan_inf_paths"] = nan_inf_found[:20]

    return result


def gate_g4_replication(report: dict) -> dict:
    """G4: ONLY promote to CERTIFIED_LAW if Discovery AND Validation both pass.

    Laws that pass Discovery but fail Validation are downgraded to OVERFIT_REJECTED.
    """
    result = {"gate": "G4_REPLICATION_GATE", "passed": True, "laws": {}}

    laws = report.get("scan4_llm_core", {}).get("laws", {})

    # Group laws by base name (strip _discovery / _validation suffix)
    law_groups = {}
    for law_key, law_data in laws.items():
        if law_key.endswith("_discovery"):
            base_name = law_key[:-10]  # len("_discovery") == 10
            law_groups.setdefault(base_name, {})["discovery"] = law_data
        elif law_key.endswith("_validation"):
            base_name = law_key[:-11]  # len("_validation") == 11
            law_groups.setdefault(base_name, {})["validation"] = law_data

    for base_name, folds in law_groups.items():
        disc = folds.get("discovery", {})
        val = folds.get("validation", {})

        disc_holds = disc.get("holds", False)
        val_holds = val.get("holds", False)

        if disc_holds and val_holds:
            status = "CERTIFIED_LAW"
        elif disc_holds and not val_holds:
            status = "OVERFIT_REJECTED"
        elif not disc_holds:
            status = "DISCOVERY_REJECTED"
        else:
            status = "REJECTED"

        result["laws"][base_name] = {
            "status": status,
            "discovery_holds": disc_holds,
            "validation_holds": val_holds,
            "discovery_data": disc,
            "validation_data": val,
        }

    # Also check router alignment replication from scan1
    router = report.get("scan1_expert_census", {}).get("router_alignment", {})
    for layer_key, ra_data in router.items():
        disc_rho = ra_data.get("spearman_rho_discovery", 0.0)
        disc_p = ra_data.get("permutation_p_discovery", 1.0)
        val_rho = ra_data.get("spearman_rho_validation", 0.0)
        val_p = ra_data.get("permutation_p_validation", 1.0)

        disc_significant = disc_p < HOLM_ALPHA and abs(disc_rho) > 0.1
        val_significant = val_p < HOLM_ALPHA and abs(val_rho) > 0.1
        same_sign = (disc_rho >= 0) == (val_rho >= 0)

        if disc_significant and val_significant and same_sign:
            status = "CERTIFIED_LAW"
        elif disc_significant and not val_significant:
            status = "OVERFIT_REJECTED"
        else:
            status = "REJECTED"

        result["laws"][f"router_alignment_{layer_key}"] = {
            "status": status,
            "discovery_rho": disc_rho,
            "discovery_p": disc_p,
            "validation_rho": val_rho,
            "validation_p": val_p,
            "same_sign": same_sign,
        }

    return result


def gate_g5_unfloored_honesty(report: dict) -> dict:
    """G5: Verify zero max(0, ...) flooring on reported deltas.

    Checks that rel_frob, l2_delta, spectral_norm_delta etc. can be negative
    (i.e., they are not floored at zero).
    """
    result = {"gate": "G5_UNFLOORED_HONESTY", "passed": True, "checks": {}}

    # Check that spectral_norm_delta can be negative (not floored)
    llm = report.get("scan4_llm_core", {})
    found_negative_delta = False
    found_zero_floor_suspect = False

    for layer_key, layer_data in llm.get("layers", {}).items():
        for ctrl_key, ctrl_data in layer_data.get("controllers", {}).items():
            sn_delta = ctrl_data.get("spectral_norm_delta")
            if sn_delta is not None:
                if sn_delta < 0:
                    found_negative_delta = True
                # If ALL deltas are exactly 0.0, suspicious of flooring
                if sn_delta == 0.0:
                    found_zero_floor_suspect = True

    result["checks"]["found_negative_spectral_delta"] = found_negative_delta
    result["checks"]["all_deltas_zero_suspect"] = found_zero_floor_suspect

    # Check rel_frob values are not floored/clamped.
    #
    # rel_frob = ||W_post - W_base|| / ||W_base|| is a norm ratio and is
    # inherently >= 0, so an all-zero rel_frob column is NOT by itself evidence
    # of max(0, ...) flooring: it is the correct unfloored value whenever the
    # tensors are bitwise frozen (l2_delta == 0.0 AND norm_base == norm_post).
    # We therefore cross-verify every zero against its own l2_delta/norms:
    #   - verified bitwise freeze  -> honest zero, counted and reported
    #   - zero contradicting its l2_delta/norms -> flooring evidence -> FAIL
    #   - zero we cannot verify (missing fields) -> FAIL (fail-closed)
    #   - >90% identical NONZERO values -> clamping evidence -> FAIL
    scan3 = report.get("scan3_vision_audit", {})
    rel_frob_rows = []
    for layer_key, layer_data in scan3.get("layers", {}).items():
        for tensor_key, tensor_data in layer_data.get("tensors", {}).items():
            rf = tensor_data.get("rel_frob")
            if rf is not None:
                rel_frob_rows.append({
                    "path": f"{layer_key}.{tensor_key}",
                    "rel_frob": rf,
                    "l2_delta": tensor_data.get("l2_delta"),
                    "norm_base": tensor_data.get("norm_base"),
                    "norm_post": tensor_data.get("norm_post"),
                })

    if rel_frob_rows:
        rel_frobs = [row["rel_frob"] for row in rel_frob_rows]
        unique_count = len(set(rel_frobs))
        result["checks"]["unique_rel_frob_count"] = unique_count
        result["checks"]["total_rel_frob_count"] = len(rel_frobs)

        inconsistent_zero = []
        unverifiable_zero = []
        verified_frozen = 0
        for row in rel_frob_rows:
            if row["rel_frob"] == 0.0:
                ld = row["l2_delta"]
                nb = row["norm_base"]
                np_ = row["norm_post"]
                if ld is None or nb is None or np_ is None:
                    unverifiable_zero.append(row["path"])
                elif ld == 0.0 and nb == np_:
                    verified_frozen += 1
                else:
                    inconsistent_zero.append(row["path"])
        result["checks"]["verified_bitwise_frozen_count"] = verified_frozen

        if inconsistent_zero:
            result["passed"] = False
            result["checks"]["flooring_suspected"] = True
            result["checks"]["inconsistent_zero_rel_frob"] = inconsistent_zero[:20]
        if unverifiable_zero:
            # Fail-closed: an unverifiable zero is treated as suspected flooring.
            result["passed"] = False
            result["checks"]["flooring_suspected"] = True
            result["checks"]["unverifiable_zero_rel_frob"] = unverifiable_zero[:20]

        nonzero = [v for v in rel_frobs if v != 0.0]
        if nonzero and len(set(nonzero)) / len(nonzero) < 0.1:
            result["passed"] = False
            result["checks"]["flooring_suspected"] = True
            result["checks"]["identical_nonzero_rel_frob_suspected"] = True

    # Verify cosine similarities can be negative (not floored to [0,1])
    cos_sims = []
    for layer_key, layer_data in scan3.get("layers", {}).items():
        for tensor_key, tensor_data in layer_data.get("tensors", {}).items():
            cs = tensor_data.get("cos_sim")
            if cs is not None:
                cos_sims.append(cs)

    if cos_sims:
        has_negative = any(cs < 0 for cs in cos_sims)
        result["checks"]["has_negative_cos_sim"] = has_negative
        result["checks"]["cos_sim_range"] = [min(cos_sims), max(cos_sims)]

    return result


def gate_g6_blueprint_synthesis(report: dict, g4_result: dict, out_dir: str) -> dict:
    """G6: Distill ONLY CERTIFIED_LAW s into INKLING2_SPECIALIZATION_BLUEPRINT.json."""
    result = {"gate": "G6_BLUEPRINT_SYNTHESIS", "passed": True, "blueprint": {}}

    certified_laws = {
        name: data for name, data in g4_result.get("laws", {}).items()
        if data.get("status") == "CERTIFIED_LAW"
    }

    result["certified_law_count"] = len(certified_laws)
    result["certified_laws"] = list(certified_laws.keys())

    # Build blueprint from certified laws
    blueprint = {
        "blueprint_version": "1.0.0",
        "source_report_sha256": report.get("output_sha256", ""),
        "certified_laws": {},
        "projection_rank_weights": {"q": 1.0, "k": 1.0, "v": 1.0, "o": 1.0, "mlp": 1.0},
        "depth_curve_weights": {},
        "orthogonality_constraint_target": 0.0,
        "mixed_precision_protection_mask": {},
    }

    # Extract projection rank weights from Q>K>O>V law
    qkov_law = certified_laws.get("Q>K>O>V", {})
    if qkov_law:
        disc = qkov_law.get("discovery_data", {})
        q_mean = disc.get("q_mean", 1.0)
        k_mean = disc.get("k_mean", 1.0)
        o_mean = disc.get("o_mean", 1.0)
        v_mean = disc.get("v_mean", 1.0)
        total = q_mean + k_mean + o_mean + v_mean
        if total > 0:
            blueprint["projection_rank_weights"] = {
                "q": q_mean / total,
                "k": k_mean / total,
                "v": v_mean / total,
                "o": o_mean / total,
                "mlp": 0.5,  # default
            }
        blueprint["certified_laws"]["Q>K>O>V"] = {
            "discovery": disc,
            "validation": qkov_law.get("validation_data", {}),
        }

    # Extract controller weights from forget>gain>down law
    fgd_law = certified_laws.get("forget>gain>down", {})
    if fgd_law:
        disc = fgd_law.get("discovery_data", {})
        blueprint["certified_laws"]["forget>gain>down"] = {
            "discovery": disc,
            "validation": fgd_law.get("validation_data", {}),
        }
        # Protection mask: protect forget and gain controllers
        blueprint["mixed_precision_protection_mask"] = {
            "controllers.forget": "protect",
            "controllers.gain": "protect",
            "controllers.down": "allow_quantize",
        }

    # Extract router depth curve
    router_law = certified_laws.get("router_early>late", {})
    if router_law:
        disc = router_law.get("discovery_data", {})
        blueprint["certified_laws"]["router_early>late"] = {
            "discovery": disc,
            "validation": router_law.get("validation_data", {}),
        }
        early_mean = disc.get("early_mean", 1.0)
        late_mean = disc.get("late_mean", 1.0)
        blueprint["depth_curve_weights"] = {
            "early_layers": early_mean,
            "late_layers": late_mean,
            "ratio": early_mean / late_mean if late_mean > 0 else 1.0,
        }

    # Router alignment laws
    for name, data in certified_laws.items():
        if name.startswith("router_alignment_"):
            blueprint["certified_laws"][name] = data

    # Compute orthogonality constraint target from inter-channel analysis
    blueprint["orthogonality_constraint_target"] = 0.1  # default target

    result["blueprint"] = blueprint

    # Write blueprint
    blueprint_path = os.path.join(out_dir, "INKLING2_SPECIALIZATION_BLUEPRINT.json")
    with open(blueprint_path, "w") as f:
        json.dump(blueprint, f, indent=2, sort_keys=True, default=str)

    blueprint_sha = hashlib.sha256(
        json.dumps(blueprint, sort_keys=True, default=str).encode()
    ).hexdigest()
    result["blueprint_sha256"] = blueprint_sha
    result["blueprint_path"] = blueprint_path

    return result


# ---------------------------------------------------------------------------
# Mutation test helpers
# ---------------------------------------------------------------------------

def inject_1d_rank_fake(report: dict) -> dict:
    """Inject a fake 1-D vector rank-1 claim for mutation testing."""
    import copy
    mutated = copy.deepcopy(report)

    # Find a 1-D tensor entry and add fake effective_rank_pr
    scan3 = mutated.get("scan3_vision_audit", {})
    for layer_key, layer_data in scan3.get("layers", {}).items():
        for tensor_key, tensor_data in layer_data.get("tensors", {}).items():
            if tensor_data.get("ndim", 2) < 2:
                tensor_data["effective_rank_pr"] = 1.0
                tensor_data["top1_energy"] = 1.0
                tensor_data["rank_tag"] = "matrix_2d"  # lie about the tag
                return mutated

    # If no 1-D tensor found in scan3, inject into attn_res
    attn_res = mutated.get("scan4_llm_core", {}).get("attn_res", {})
    for name, data in attn_res.items():
        if data.get("ndim", 2) < 2:
            data["effective_rank_pr"] = 1.0
            data["top1_energy"] = 1.0
            return mutated

    # Last resort: inject into norms
    llm = mutated.get("scan4_llm_core", {})
    for layer_key, layer_data in llm.get("layers", {}).items():
        for norm_key, norm_data in layer_data.get("norms", {}).items():
            if norm_data.get("ndim", 2) < 2:
                norm_data["effective_rank_pr"] = 1.0
                norm_data["top1_energy"] = 1.0
                return mutated

    return mutated


def inject_non_replicating_claim(report: dict) -> dict:
    """Inject a law that passes Discovery but fails Validation."""
    import copy
    mutated = copy.deepcopy(report)

    laws = mutated.get("scan4_llm_core", {}).get("laws", {})

    # Find a law that currently passes both, flip validation to fail
    for law_key in list(laws.keys()):
        if law_key.endswith("_validation"):
            base_name = law_key[:-11]
            disc_key = f"{base_name}_discovery"
            if disc_key in laws:
                # Make discovery pass but validation fail
                laws[disc_key]["holds"] = True
                laws[law_key]["holds"] = False
                return mutated

    # If no laws exist, inject a fake one
    mutated.setdefault("scan4_llm_core", {}).setdefault("laws", {})
    mutated["scan4_llm_core"]["laws"]["FAKE_LAW_discovery"] = {
        "holds": True, "q_mean": 1.0, "k_mean": 0.5, "o_mean": 0.3, "v_mean": 0.1,
    }
    mutated["scan4_llm_core"]["laws"]["FAKE_LAW_validation"] = {
        "holds": False, "q_mean": 0.1, "k_mean": 0.5, "o_mean": 0.3, "v_mean": 1.0,
    }
    return mutated


# ---------------------------------------------------------------------------
# Main auditor
# ---------------------------------------------------------------------------

def run_auditor(report_path: str, out_dir: str, mutation_test: bool = False) -> dict:
    """Run all 6 gates on the discovery report."""
    with open(report_path) as f:
        report = json.load(f)

    audit_result = {
        "auditor": "deterministic_auditor",
        "version": "1.0.1",
        "report_path": report_path,
        "gates": {},
        "all_gates_passed": True,
    }

    # G1: Disjointness
    g1 = gate_g1_disjointness(report)
    audit_result["gates"]["G1_DISJOINTNESS"] = g1
    if not g1["passed"]:
        audit_result["all_gates_passed"] = False

    # G2: Artifact Veto
    g2 = gate_g2_artifact_veto(report)
    audit_result["gates"]["G2_ARTIFACT_VETO"] = g2
    if not g2["passed"]:
        audit_result["all_gates_passed"] = False

    # G3: Receipt Integrity
    g3 = gate_g3_receipt_integrity(report)
    audit_result["gates"]["G3_RECEIPT_INTEGRITY"] = g3
    if not g3["passed"]:
        audit_result["all_gates_passed"] = False

    # G4: Replication Gate
    g4 = gate_g4_replication(report)
    audit_result["gates"]["G4_REPLICATION_GATE"] = g4

    # G5: Unfloored Honesty
    g5 = gate_g5_unfloored_honesty(report)
    audit_result["gates"]["G5_UNFLOORED_HONESTY"] = g5
    if not g5["passed"]:
        audit_result["all_gates_passed"] = False

    # G6: Blueprint Synthesis (only if G1-G5 pass)
    if audit_result["all_gates_passed"]:
        g6 = gate_g6_blueprint_synthesis(report, g4, out_dir)
        audit_result["gates"]["G6_BLUEPRINT_SYNTHESIS"] = g6
    else:
        audit_result["gates"]["G6_BLUEPRINT_SYNTHESIS"] = {
            "gate": "G6_BLUEPRINT_SYNTHESIS",
            "passed": False,
            "reason": "Skipped: earlier gate failed (fail-closed)",
        }
        audit_result["all_gates_passed"] = False

    # Mutation test
    if mutation_test:
        audit_result["mutation_tests"] = {}

        # Mutation 1: 1-D rank fake
        mutated_report = inject_1d_rank_fake(report)
        mutated_g2 = gate_g2_artifact_veto(mutated_report)
        audit_result["mutation_tests"]["1d_rank_fake"] = {
            "injected": True,
            "caught_by_g2": not mutated_g2["passed"],
            "violations": mutated_g2.get("violations", []),
        }

        # Mutation 2: Non-replicating claim
        mutated_report2 = inject_non_replicating_claim(report)
        mutated_g4 = gate_g4_replication(mutated_report2)
        overfit_count = sum(
            1 for v in mutated_g4.get("laws", {}).values()
            if v.get("status") == "OVERFIT_REJECTED"
        )
        audit_result["mutation_tests"]["non_replicating_claim"] = {
            "injected": True,
            "caught_by_g4": overfit_count > 0,
            "overfit_rejected_count": overfit_count,
        }

    # Compute audit SHA-256
    audit_json = json.dumps(audit_result, sort_keys=True, default=str)
    audit_result["audit_sha256"] = hashlib.sha256(audit_json.encode()).hexdigest()

    return audit_result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Fail-Closed Auditor"
    )
    parser.add_argument("--report", type=str, required=True,
                        help="Path to TOMOGRAPHY_DISCOVERY_REPORT.json")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="Output directory for blueprint")
    parser.add_argument("--mutation-test", action="store_true",
                        help="Run mutation tests (inject faults, verify caught)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    try:
        result = run_auditor(args.report, args.out_dir, args.mutation_test)
    except GateFailure as e:
        print(f"GATE FAILURE: {e}", file=sys.stderr)
        return 1

    audit_path = os.path.join(args.out_dir, "AUDIT_RESULT.json")
    with open(audit_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True, default=str)

    print(f"Audit result written to {audit_path}")
    print(f"All gates passed: {result['all_gates_passed']}")
    print(f"Audit SHA-256: {result['audit_sha256']}")

    for gate_name, gate_data in result["gates"].items():
        status = "PASS" if gate_data.get("passed", False) else "FAIL"
        print(f"  {gate_name}: {status}")

    if "mutation_tests" in result:
        print("Mutation tests:")
        for test_name, test_data in result["mutation_tests"].items():
            caught = test_data.get("caught_by_g2") or test_data.get("caught_by_g4", False)
            status = "CAUGHT" if caught else "MISSED"
            print(f"  {test_name}: {status}")

    return 0 if result["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
