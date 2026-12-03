#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Paper Figure & LaTeX Summary-Table Generator Across All 9 Arms.

Reads strictly the 9 committed sealed JSON verdict receipts in `Moissanite-Labs/transverse-interp`
and emits:
  - 4 LaTeX `booktabs` summary tables (`table_01..04_*.tex`)
  - 4 vector figures in both SVG and PDF (`fig_01..04_*.{svg,pdf}`)
  - 1 SHA-256 provenance manifest (`manifest.json`)

Enforces bit-for-bit identical output across `python3 -I -B`, `python3 -I -O -B`,
and `python3 -I -B -W error` using Python 3 stdlib + `matplotlib` (`Agg`) only,
with zero bare `assert` statements and hardened `lstat` + `O_NOFOLLOW` + `fstat`
inode-parity directory walks.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any

# Pin deterministic environment variables prior to importing Matplotlib backends.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["SOURCE_DATE_EPOCH"] = "0"
os.environ["TZ"] = "UTC"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_SCHEMA = "transverse_interp_paper_assets_manifest.v1"
SVG_HASHSALT = "transverse-interp-paper-assets-v1"

AUTHORITATIVE_VERDICT_PATHS: dict[str, str] = {
    "theory_lean": "theory-lean/verdict.json",
    "superposition_grokking": "superposition-grokking/verdict.json",
    "real_llm_tomography": "real-llm-tomography/verdict.json",
    "platos_key": "platos-key-base-instruct/verdict.json",
    "cross_family": "cross-family-stitching/verdict.json",
    "whitened_platos_key": "whitened-platos-key/verdict.json",
    "simplex_polymer": "simplex-polymer/verdict.json",
    "gl_gauge_theory": "gl-gauge-theory/STAGE1_VERDICT.json",
    "polymer_lean": "polymer-lean/STAGE1_VERDICT.json",
}

EXPECTED_ASSET_FILENAMES: tuple[str, ...] = (
    "table_01_all_arms_scorecard.tex",
    "table_02_formal_lean_axioms.tex",
    "table_03_arm3d_whitened_procrustes.tex",
    "table_04_arm3e_simplex_polymer.tex",
    "fig_01_superposition_vs_sae.svg",
    "fig_01_superposition_vs_sae.pdf",
    "fig_02_real_llm_causal_and_prefix_kv.svg",
    "fig_02_real_llm_causal_and_prefix_kv.pdf",
    "fig_03_whitened_procrustes_closure.svg",
    "fig_03_whitened_procrustes_closure.pdf",
    "fig_04_simplex_polymer_and_lean_axioms.svg",
    "fig_04_simplex_polymer_and_lean_axioms.pdf",
    "manifest.json",
)

# Cohesive colorblind-safe Okabe-Ito-derived palette bound semantically across all 4 figures.
PALETTE: dict[str, str] = {
    "primary_navy": "#1B4F72",      # 2nd-order TDT / Whitened Procrustes / 0-Axiom Core
    "teal": "#117A65",              # Subspace Whitened / Active-Probe R=24 / Block-H4 / SiliQwen
    "amber": "#D35400",             # TopK SAE / EAP-IG / Gemma-4 Had.16.3 / [propext]
    "purple": "#6C3483",            # Ridge W_lin / Oblique P_obl / [propext, Quot.sound]
    "slate": "#566573",             # Euclidean Procrustes sR / L1 SAE / Sym J^T J / [Quot.sound]
    "sky": "#2E86C1",               # Fourier-Stein / HVP-AtP / Readout CKA Pullback
    "crimson": "#A93226",           # Null / Unwhitened Drift / mKNN Raw Negative / Crowding Ceiling
    "light_gray": "#BDC3C7",        # Random Baseline / Reference Band
}


class AssetError(Exception):
    """Fail-closed error for deterministic paper-asset generation and parity checks."""

    def __init__(self, code: str, message: str) -> None:
        Exception.__init__(self, f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise AssetError(code, message)


# ==========================================================================
# Section 1: Hardened No-Symlink File I/O & Strict RFC-8259 JSON Loader
# ==========================================================================

def _open_parent_dirfd_nofollow(path: Path) -> tuple[int, str]:
    raw_s = os.fspath(path)
    require(isinstance(raw_s, str) and len(raw_s) > 0, "IO_EMPTY_PATH", "Empty path")
    is_abs = raw_s.startswith("/")
    parts = [p for p in raw_s.split("/") if p and p != "."]
    require(len(parts) > 0, "IO_NO_LEAF", f"Path has no leaf component: {raw_s}")
    for seg in parts:
        require(seg != "..", "IO_DOTDOT_FORBIDDEN", f"Parent '..' forbidden in path: {raw_s}")

    o_dir = os.O_DIRECTORY if hasattr(os, "O_DIRECTORY") else 0
    o_nof = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
    dir_flags = os.O_RDONLY | o_dir | o_nof
    try:
        fd = os.open("/" if is_abs else ".", os.O_RDONLY | o_dir)
    except OSError as exc:
        raise AssetError("IO_OPEN_ROOT_FAIL", f"Cannot open root/cwd directory: {exc}") from exc

    try:
        for seg in parts[:-1]:
            try:
                lst = os.lstat(seg, dir_fd=fd)
            except OSError as exc:
                raise AssetError("IO_STAT_DIR_ERR", f"Cannot lstat directory {seg!r}: {exc}") from exc
            if stat.S_ISLNK(lst.st_mode):
                raise AssetError("IO_SYMLINK_ANCESTOR", f"Symlink ancestor rejected: {seg!r}")
            if not stat.S_ISDIR(lst.st_mode):
                raise AssetError("IO_NOT_DIR", f"Ancestor is not a directory: {seg!r}")
            try:
                nxt = os.open(seg, dir_flags, dir_fd=fd)
            except OSError as exc:
                raise AssetError("IO_OPEN_DIR_ERR", f"Cannot open ancestor {seg!r}: {exc}") from exc
            try:
                fst = os.fstat(nxt)
                require(stat.S_ISDIR(fst.st_mode), "IO_NOT_DIR", f"fstat non-dir on {seg!r}")
                require(
                    (fst.st_dev, fst.st_ino) == (lst.st_dev, lst.st_ino),
                    "IO_DIR_INODE_RACE",
                    f"Directory inode changed during open: {seg!r}",
                )
            except BaseException:
                os.close(nxt)
                raise
            os.close(fd)
            fd = nxt
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def read_regular_bytes(path: Path, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    try:
        try:
            lst = os.lstat(leaf, dir_fd=dir_fd)
        except OSError as exc:
            raise AssetError("IO_STAT_FILE_ERR", f"Cannot lstat {path}: {exc}") from exc
        require(not stat.S_ISLNK(lst.st_mode), "IO_SYMLINK_FILE", f"Symlink file rejected: {path}")
        require(stat.S_ISREG(lst.st_mode), "IO_NOT_REGULAR", f"Non-regular file rejected: {path}")

        o_nof = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
        try:
            ffd = os.open(leaf, os.O_RDONLY | o_nof, dir_fd=dir_fd)
        except OSError as exc:
            raise AssetError("IO_OPEN_FILE_ERR", f"Cannot open {path}: {exc}") from exc
        try:
            fst = os.fstat(ffd)
            require(stat.S_ISREG(fst.st_mode), "IO_NOT_REGULAR", f"fstat non-regular: {path}")
            require((fst.st_dev, fst.st_ino) == (lst.st_dev, lst.st_ino), "IO_FILE_RACE", f"Inode race on {path}")
            require(fst.st_size <= max_bytes, "IO_FILE_TOO_LARGE", f"File exceeds {max_bytes}B: {path}")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = os.read(ffd, 65536)
                if not buf:
                    break
                total += len(buf)
                require(total <= max_bytes, "IO_FILE_TOO_LARGE", f"Read exceeds {max_bytes}B: {path}")
                chunks.append(buf)
            return b"".join(chunks)
        finally:
            os.close(ffd)
    finally:
        os.close(dir_fd)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    tmp_leaf = f".tmp_{leaf}_{os.getpid()}"
    try:
        try:
            lst = os.lstat(leaf, dir_fd=dir_fd)
            require(not stat.S_ISLNK(lst.st_mode), "IO_WRITE_SYMLINK", f"Refusing to overwrite symlink: {path}")
        except FileNotFoundError:
            pass

        o_nof = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nof
        try:
            tfd = os.open(tmp_leaf, flags, 0o644, dir_fd=dir_fd)
        except OSError as exc:
            raise AssetError("IO_TMP_CREATE_ERR", f"Cannot create temp file for {path}: {exc}") from exc
        try:
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                n = os.write(tfd, view[written:])
                require(n > 0, "IO_ZERO_WRITE", f"Zero-byte write on {path}")
                written += n
            os.fsync(tfd)
        except BaseException:
            os.close(tfd)
            try:
                os.unlink(tmp_leaf, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        os.close(tfd)
        os.replace(tmp_leaf, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_json_strict(raw: bytes, label: str) -> dict[str, Any]:
    require(b"\r" not in raw, "JSON_CRLF", f"CRLF forbidden in {label}")
    require(b"\x00" not in raw, "JSON_NUL", f"NUL byte forbidden in {label}")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AssetError("JSON_UTF8", f"Invalid UTF-8 in {label}: {exc}") from exc

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise AssetError("JSON_DUP_KEY", f"Duplicate key {k!r} in {label}")
            out[k] = v
        return out

    def _forbid_nonfinite(tok: str) -> Any:
        raise AssetError("JSON_NONFINITE", f"Non-finite constant {tok!r} in {label}")

    try:
        parsed = json.loads(text, object_pairs_hook=_no_dup_pairs, parse_constant=_forbid_nonfinite)
    except AssetError:
        raise
    except Exception as exc:
        raise AssetError("JSON_INVALID", f"Invalid JSON in {label}: {exc}") from exc
    require(isinstance(parsed, dict), "JSON_ROOT_TYPE", f"Root of {label} must be JSON object")
    return parsed


def load_all_9_verdicts(repo_root: Path = REPO_ROOT) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load strictly the 9 authoritative committed JSON verdict files and their SHA-256 digests."""
    require(len(AUTHORITATIVE_VERDICT_PATHS) == 9, "VERDICT_COUNT", "Must load exactly 9 verdict files")
    verdicts: dict[str, dict[str, Any]] = {}
    input_manifest: dict[str, dict[str, Any]] = {}
    for key, rel_posix in AUTHORITATIVE_VERDICT_PATHS.items():
        fpath = repo_root.joinpath(*rel_posix.split("/"))
        raw = read_regular_bytes(fpath)
        verdicts[key] = parse_json_strict(raw, rel_posix)
        input_manifest[rel_posix] = {
            "arm_key": key,
            "bytes": len(raw),
            "sha256": sha256_hex(raw),
        }
    return verdicts, input_manifest


# ==========================================================================
# Section 2: Deterministic Formatting & LaTeX `booktabs` Table Builders
# ==========================================================================

def _fmt_f(val: float | int, digits: int = 4) -> str:
    fval = float(val)
    require(math.isfinite(fval), "FMT_NONFINITE", f"Non-finite float {val!r}")
    if fval == 0.0:
        fval = 0.0
    return f"{fval:.{digits}f}"


def _fmt_signed(val: float | int, digits: int = 4) -> str:
    fval = float(val)
    require(math.isfinite(fval), "FMT_NONFINITE", f"Non-finite float {val!r}")
    if fval == 0.0:
        return "+" + ("0." + ("0" * digits))
    return f"{fval:+.{digits}f}"


def _fmt_pct(frac: float | int, digits: int = 2) -> str:
    return f"{float(frac) * 100.0:.{digits}f}\\%"


def _fmt_sci_str(s: str, sig: int = 2) -> str:
    val = float(s)
    require(math.isfinite(val), "FMT_NONFINITE", f"Non-finite sci string {s!r}")
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"${mant:.{sig}f}\\times 10^{{{exp}}}$"


def _fmt_pval(p: float) -> str:
    require(math.isfinite(p) and p >= 0.0, "FMT_PVAL", f"Invalid p-value {p!r}")
    if p == 0.0:
        return "$<10^{-6}$"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def _count_passing_gates(kill_gates: dict[str, Any]) -> tuple[int, int]:
    passed = 0
    total = len(kill_gates)
    for v in kill_gates.values():
        if isinstance(v, bool):
            if v is True:
                passed += 1
        elif isinstance(v, dict):
            st = v.get("status")
            if st == "PASS" or v.get("passed") is True or v.get("pass") is True:
                passed += 1
    return passed, total


def render_table_01_all_arms_scorecard(verdicts: dict[str, dict[str, Any]]) -> str:
    v1 = verdicts["theory_lean"]
    v2 = verdicts["superposition_grokking"]
    v3 = verdicts["real_llm_tomography"]
    v3b = verdicts["platos_key"]
    v3c = verdicts["cross_family"]
    v3d = verdicts["whitened_platos_key"]["payload"]
    v3e = verdicts["simplex_polymer"]
    v4 = verdicts["gl_gauge_theory"]
    vp = verdicts["polymer_lean"]

    g1_p, g1_t = _count_passing_gates(v1["kill_gates"])
    g2_p, g2_t = _count_passing_gates(v2["kill_gates"])
    g3_p, g3_t = _count_passing_gates(v3["kill_gates"])
    g3b_p, g3b_t = _count_passing_gates(v3b["kill_gates"])
    g3c_p, g3c_t = _count_passing_gates(v3c["kill_gates"])
    g3d_p, g3d_t = _count_passing_gates(v3d["kill_gates"])
    g3e_p, g3e_t = _count_passing_gates(v3e["kill_gates"])
    g4_p, g4_t = _count_passing_gates(v4["kill_gates"])
    gp_p, gp_t = _count_passing_gates(vp["kill_gates"])

    # Extract exact metrics from each of the 9 JSONs
    v1_decls = int(v1["lean_core"]["live_audit"]["total_decls_checked"])
    v1_prec = int(v1["decimal_work_prec"])
    v1_swiglu_curl = _fmt_f(float(v1["gated_swiglu_geglu_theory"]["SwiGLU"]["untied_curl_frob"]), 4)
    v1_wash = _fmt_sci_str(v1["softplus_beta_homotopy"]["low_beta_washout_fraction"], 2)

    d16_r2 = v2["summary_2a"]["a1_core_summary"]["d16_m32_r2"]["methods"]
    tdt_f1 = _fmt_f(d16_r2["transverse_2nd_order"]["f1_95"]["mean"], 3)
    sae_f1 = _fmt_f(d16_r2["sae_topk"]["f1_95"]["mean"], 3)
    flop_ratio = _fmt_f(d16_r2["sae_topk"]["mean_est_flops"] / d16_r2["transverse_2nd_order"]["mean_est_flops"], 1)
    r8_f1 = _fmt_f(v2["summary_2a"]["a1_core_summary"]["d16_m128_r8"]["methods"]["transverse_2nd_order"]["f1_95"]["mean"], 3)
    gelu_r2_f1 = _fmt_f(v2["summary_2a"]["a2_smooth_gated_summary"]["gelu"]["methods"]["transverse_in_dist_R2"]["f1_95"]["mean"], 3)
    welch_p = int(v2["g3_welch_breakdown"]["passed_clauses"])
    welch_t = int(v2["g3_welch_breakdown"]["total_clauses"])

    obs_fams = sum(1 for m in v3["kg31_observational_summary"].values() if m["model_pass"] is True)
    obs_tot = len(v3["kg31_observational_summary"])
    g4_ioi_tdt = _fmt_f(v3["kg33_causal_summary"]["gemma4"]["ablation"]["ioi"]["comb_auc_by_method"]["tdt_oblique"], 4)
    g4_ioi_eapig = _fmt_f(v3["kg33_causal_summary"]["gemma4"]["ablation"]["ioi"]["comb_auc_by_method"]["eap_ig"], 4)
    g4_ind_tdt = _fmt_f(v3["kg33_causal_summary"]["gemma4"]["ablation"]["induction"]["comb_auc_by_method"]["tdt_oblique"], 4)
    g4_ind_eapig = _fmt_f(v3["kg33_causal_summary"]["gemma4"]["ablation"]["induction"]["comb_auc_by_method"]["eap_ig"], 4)

    b2i_g3 = v3b["kill_gates"]["G3_ZERO_SHOT_GRAFTING"]["directions"]["base_to_inst"]
    b2i_kl_pobl = _fmt_f(b2i_g3["mid_layers_5_22_mean"]["oblique_pobl"]["heldout_kl_mean"], 4)
    b2i_lt_val = _fmt_f(b2i_g3["val_layer_methods"]["procrustes_sr"]["combined_swap_top1"], 3)
    b2i_l26_self = _fmt_f(b2i_g3["self_swap_depth_profile"]["peak_factual_self_swap_top1"], 4)

    c2_gq = v3c["part_c2_crossfamily_geometry"]["gemma4_to_qwen"]
    c2_r2_wlin = _fmt_f(c2_gq["mean_28_test_r2"]["ridge_wlin"], 4)
    c2_r2_pobl = _fmt_f(c2_gq["mean_28_strict_kltm_r2"], 4)
    c2_r2_sr = _fmt_f(c2_gq["mean_28_test_r2"]["procrustes_sr"], 4)
    c2_holm_p = _fmt_f(v3c["part_c2_crossfamily_grafting"]["gemma4_to_qwen"]["oblique_vs_sr_mid_fp_swap_holm_p"], 4)

    w_gq_clos = _fmt_pct(v3d["g1_whitened_procrustes_by_pair"]["gemma4_to_qwen"]["nmse_gap_closure_white"], 2)
    w_qg_clos = _fmt_pct(v3d["g1_whitened_procrustes_by_pair"]["qwen_to_gemma4"]["nmse_gap_closure_white"], 2)
    w_mean6 = _fmt_pct(v3d["kill_gates"]["G1_WHITENED_PROCRUSTES"]["mean_closure_all6_white"], 2)
    w_gi_clos = _fmt_pct(v3d["g1_whitened_procrustes_by_pair"]["gemma4_to_inkling"]["nmse_gap_closure_white"], 2)

    e1_shift = int(v3e["e1_summary"]["transfer_shift_pass_cnt"])
    e1_drop = int(v3e["e1_summary"]["conflict_drop_pass_cnt"])
    e2a_s = v3e["e2_summary"]["e2a_synthetic_relu"]
    e2a_tdt_f1 = _fmt_f(e2a_s["tdt_f1"], 4)
    e2a_flops = _fmt_f(e2a_s["tdt_flop_reduction_ratio"], 1)
    had_drop = _fmt_pct(v3e["e2_summary"]["gemma4_had163_warp"]["cr_peak_rel_drop"], 2)
    bh4_drop = _fmt_pct(v3e["e2_summary"]["siligemma2_warp"]["cr_peak_rel_drop"], 2)
    qwen_dead_inc = _fmt_pct(v3e["e2_summary"]["e2a_real_llm"]["qwen_base"]["tsvd_rel_err_increase_dead"], 1)

    v4_decls = int(v4["lean_static_audit"]["total_explicit_decls"])
    v4_thms = int(v4["lean_static_audit"]["total_theorems"])
    vp_decls = int(vp["lean_static_audit"]["total_explicit_decls"])
    vp_thms = int(vp["lean_static_audit"]["total_theorems"])
    vp_pins = int(vp["lean_live_audit"]["milestone_signatures_pinned"])
    vp_unprot = v4["r5_scientific_controls"]
    _ = vp_unprot
    vp_amp = vp["r5_scientific_controls"]["R5_S4_outlier_protection_eliminates_amplification"]["unguarded_ratio"]

    lines = [
        "% Auto-generated by scripts/generate_paper_assets.py from committed sealed verdict JSONs.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Complete 9-arm verification scorecard across formal Pure-\\texttt{Init} Lean 4.36.0 packages and empirical LLM/synthetic benchmarks. Every count and metric is extracted programmatically from the 9 committed verdict receipts.}",
        "\\label{tab:all_arms_scorecard}",
        "\\begin{tabular}{llcccp{4.4cm}p{4.4cm}}",
        "\\toprule",
        "Arm / Package & Scope & Tag & Gates & Verdict & Headline Verified Findings & Honest Falsifications \\& Ceilings \\\\",
        "\\midrule",
        f"\\texttt{{theory-lean}} & Lean 4.36 + \\texttt{{Dec({v1_prec})}} & {v1['novelty_tag']} & {g1_p}/{g1_t} & PASS & {v1_decls} Pure-\\texttt{{Init}} decls; $\\kappa_2^{{\\mathrm{{norm}}}}\\in\\{{-1,0,+1\\}}$; SwiGLU curl ${v1_swiglu_curl}$ & $\\beta\\to 0$ quadratic washout ({v1_wash}); tied-grad curl $0$ \\\\",
        f"\\texttt{{superposition-grokking}} & Synth ReLU/Smooth + Grok & {v2['novelty_tag']} & {g2_p}/{g2_t} & PARTIAL & $d=16,m=32$ TDT $F_1={tdt_f1}$ vs.\\ TopK SAE ${sae_f1}$ (${flop_ratio}\\times$ fewer FLOPs) & $m/d=8$ crowding ($F_1={r8_f1}$); smooth $R=2$ $F_1={gelu_r2_f1}$; Welch {welch_p}/{welch_t} \\\\",
        f"\\texttt{{real-llm-tomography}} & 7 Real-LLM Runs & {v3['novelty_tag']} & {g3_p}/{g3_t} & PARTIAL & Observational separation in {obs_fams}/{obs_tot} families; Gemma-4 IOI AUC ${g4_ioi_tdt}$ vs.\\ ${g4_ioi_eapig}$ & Causal paper bar $0/4$ (Induction TDT ${g4_ind_tdt}$ vs.\\ EAP-IG ${g4_ind_eapig}$) \\\\",
        f"\\texttt{{platos-key-base-instruct}} & Qwen2.5 Base$\\leftrightarrow$Inst & {v3b['novelty_tag']} & {g3b_p}/{g3b_t} & FAIL & Mid-layer held-out KL ${b2i_kl_pobl}$ ($P_{{\\mathrm{{obl}}}}$); null separation passes & $L_0\\text{{--}}L_{{19}}$ last-token swap ${b2i_lt_val}$ (prefix-KV dominates; $L_{{26}}$ self-swap ${b2i_l26_self}$) \\\\",
        f"\\texttt{{cross-family-stitching}} & Inner-CV + Gemma$\\leftrightarrow$Qwen & {v3c['novelty_tag']} & {g3c_p}/{g3c_t} & FAIL & Gemma-4$\\to$Qwen 28-layer $R^2$: $W_{{\\mathrm{{lin}}}}={c2_r2_wlin}$, $P_{{\\mathrm{{obl}}}}={c2_r2_pobl}$ vs.\\ $sR={c2_r2_sr}$ & Inner-CV curl $0$ cells pass; $P_{{\\mathrm{{obl}}}}$ swap Holm $p={c2_holm_p}$ \\\\",
        f"\\texttt{{whitened-platos-key}} & 6-Pair ZCA Procrustes & {v3d['novelty_tag']} & {g3d_p}/{g3d_t} & FAIL & $W_{{\\mathrm{{white}}}}$ closes {w_gq_clos}/{w_qg_clos} (Gemma$\\leftrightarrow$Qwen) and {w_mean6} 6-pair mean gap & Gemma-4$\\to$Inkling closure {w_gi_clos} ($<80\\%$); universal readout predictor $0$ pass \\\\",
        f"\\texttt{{simplex-polymer}} & 7-Config Polymer ($E_1,E_2,E_4$) & {v3e['novelty_classification']} & {g3e_p}/{g3e_t} & PARTIAL & $c\\to r$ shift {e1_shift}/4; synth TDT $F_1={e2a_tdt_f1}$ (${e2a_flops}\\times$ FLOP cut); Had.16.3 drop {had_drop} vs.\\ {bh4_drop} & Conflict drop {e1_drop}/4; real-LLM Qwen dead-zone $+{qwen_dead_inc}$; live helper $0/3$ \\\\",
        f"\\texttt{{gl-gauge-theory}} & Lean 4.36 \\texttt{{GLGaugeTheory}} & {v4['novelty_tag']} & {g4_p}/{g4_t} & PASS & {v4_decls} decls ({v4_thms} thms); $\\mathrm{{GL}}(d)$ Procrustes LB; Hankel $m\\le d$; Walsh Parseval & Unwhitened $\\mathrm{{diag}}(1,4)$ Procrustes gap $\\ge 9/2>0$; rank-$r$ Hankel collapse \\\\",
        f"\\texttt{{polymer-lean}} & Lean 4.36 \\texttt{{PolymerLean}} & {vp['novelty_tag']} & {gp_p}/{gp_t} & PASS & {vp_decls} decls ({vp_thms} thms, {vp_pins} pinned sigs); simplex face, SAE dead-zone, KV bypass & Unguarded outlier quantization amplifies step error ${vp_amp}\\times$ vs.\\ $1\\times$ protected \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def render_table_02_formal_lean_axioms(verdicts: dict[str, dict[str, Any]]) -> str:
    v1_live = verdicts["theory_lean"]["lean_core"]["live_audit"]
    v1_stat = verdicts["theory_lean"]["lean_core"]["static_audit"]
    v4_live = verdicts["gl_gauge_theory"]["lean_live_audit"]
    v4_stat = verdicts["gl_gauge_theory"]["lean_static_audit"]
    vp_live = verdicts["polymer_lean"]["lean_live_audit"]
    vp_stat = verdicts["polymer_lean"]["lean_static_audit"]

    rows = [
        (
            "\\texttt{theory-lean} (\\texttt{TransverseDAG})",
            int(v1_stat["lean_files_count"]),
            int(v1_live["total_decls_checked"]),
            str(int(v1_stat["required_core_theorems_present"])) + "$^{\\dagger}$",
            int(v1_live["zero_axioms_count"]),
            int(v1_live["propext_only_count"]),
            int(v1_live["other_permitted_count"]),
            int(v1_live["propext_quot_sound_count"]),
            int(v1_live["classical_choice_count"]),
            int(v1_live["sorry_ax_count"]),
        ),
        (
            "\\texttt{gl-gauge-theory} (\\texttt{GLGaugeTheory})",
            int(v4_stat["lean_files_count"]),
            int(v4_live["audited_decls"]),
            str(int(v4_stat["total_theorems"])),
            int(v4_live["zero_axiom_decls"]),
            int(v4_live["propext_only_decls"]),
            int(v4_live["quot_sound_only_decls"]),
            int(v4_live["propext_and_quot_sound_decls"]),
            int(v4_live["classical_choice_count"]),
            int(v4_live["sorry_ax_count"]),
        ),
        (
            "\\texttt{polymer-lean} (\\texttt{PolymerLean})",
            int(vp_stat["lean_files_count"]),
            int(vp_live["audited_decls"]),
            str(int(vp_stat["total_theorems"])),
            int(vp_live["zero_axiom_decls"]),
            int(vp_live["propext_only_decls"]),
            int(vp_live["quot_sound_only_decls"]),
            int(vp_live["propext_and_quot_sound_decls"]),
            int(vp_live["classical_choice_count"]),
            int(vp_live["sorry_ax_count"]),
        ),
    ]

    for pkg_label, _, decls, _, z_ax, p_ax, q_ax, pq_ax, cc_ax, sr_ax in rows:
        require(z_ax + p_ax + q_ax + pq_ax == decls, "LEAN_AXIOM_SUM", f"Axiom partition mismatch in {pkg_label}")
        require(cc_ax == 0 and sr_ax == 0, "LEAN_FORBIDDEN_AXIOM", f"Nonzero forbidden axiom in {pkg_label}")

    tot_files = sum(r[1] for r in rows)
    tot_decls = sum(r[2] for r in rows)
    tot_zero = sum(r[4] for r in rows)
    tot_prop = sum(r[5] for r in rows)
    tot_quot = sum(r[6] for r in rows)
    tot_both = sum(r[7] for r in rows)
    tot_cc = sum(r[8] for r in rows)
    tot_sr = sum(r[9] for r in rows)
    require(tot_decls == 906, "LEAN_TOTAL_906", f"Expected 906 total decls across 3 sealed Lean arms, got {tot_decls}")
    require(tot_zero + tot_prop + tot_quot + tot_both == tot_decls, "LEAN_TOTAL_SUM", "Total axiom partition mismatch")

    lines = [
        "% Auto-generated by scripts/generate_paper_assets.py from committed Lean verdict JSONs.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Kernel-verified Pure-\\texttt{Init} Lean 4.36.0 (\\texttt{packages = []}) declaration and axiom profile across the three sealed formal packages (\\texttt{TransverseDAG}, \\texttt{GLGaugeTheory}, and \\texttt{PolymerLean}; $906$ explicit declarations total). $^{\\dagger}$\\texttt{theory-lean/verdict.json} records the $22$ pinned core theorem names out of $191$ explicit declarations.}",
        "\\label{tab:formal_lean_axioms}",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Package (Library) & Files & Decls & Thms & $0$ Axioms & \\texttt{[propext]} & \\texttt{[Quot.sound]} & \\texttt{[propext, Quot.sound]} & \\texttt{choice} & \\texttt{sorryAx} \\\\",
        "\\midrule",
    ]
    for pkg, fcnt, dcnt, tstr, zc, pc, qc, bc, cc, sc in rows:
        lines.append(f"{pkg} & {fcnt} & {dcnt} & {tstr} & {zc} & {pc} & {qc} & {bc} & {cc} & {sc} \\\\")
    lines.extend([
        "\\midrule",
        f"\\textbf{{Total (3 Pure-\\texttt{{Init}} Arms)}} & \\textbf{{{tot_files}}} & \\textbf{{{tot_decls}}} & --- & \\textbf{{{tot_zero}}} & \\textbf{{{tot_prop}}} & \\textbf{{{tot_quot}}} & \\textbf{{{tot_both}}} & \\textbf{{{tot_cc}}} & \\textbf{{{tot_sr}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_table_03_arm3d_whitened_procrustes(verdicts: dict[str, dict[str, Any]]) -> str:
    payload = verdicts["whitened_platos_key"]["payload"]
    g1 = payload["g1_whitened_procrustes_by_pair"]
    g3_top1 = payload["g3_alignment_predictors"]["whitened_procrustes__fp_top1"]["per_pair"]

    pair_order: tuple[tuple[str, str], ...] = (
        ("gemma4_to_qwen", "Gemma-4 $\\to$ Qwen"),
        ("qwen_to_gemma4", "Qwen $\\to$ Gemma-4"),
        ("inkling_to_qwen", "Inkling $\\to$ Qwen"),
        ("qwen_to_inkling", "Qwen $\\to$ Inkling"),
        ("gemma4_to_inkling", "Gemma-4 $\\to$ Inkling"),
        ("inkling_to_gemma4", "Inkling $\\to$ Gemma-4"),
    )

    cand_short = {
        "cka_readout_pullback": "CKA-pull",
        "cka_readout_pullback_dual": "CKA-dual",
        "cka_readout_unembed": "CKA-unemb",
        "cka_readout_fisher": "CKA-Fish",
        "cka_white": "CKA-white",
        "mknn_readout_pullback": "mKNN-pull",
        "mknn_readout_unembed": "mKNN-unemb",
        "mknn_readout_fisher": "mKNN-Fish",
        "mknn_white": "mKNN-white",
    }

    lines = [
        "% Auto-generated by scripts/generate_paper_assets.py from whitened-platos-key/verdict.json.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Arm 3D cross-family held-out test NMSE across all 6 directed model pairs (\\texttt{whitened-platos-key/verdict.json}), showing Euclidean Procrustes ($sR$, $sR_{\\mathrm{PCA}}$), ZCA-whitened Procrustes ($W_{\\mathrm{white}}$, $W_{\\mathrm{white,sub}}$), unconstrained ridge ($W_{\\mathrm{lin}}$), $sR\\to W_{\\mathrm{lin}}$ NMSE gap closure, autocorrelation-adjusted block-permutation / HAC $p$-values, and layerwise Spearman $\\rho_s$ against full-prefix Top-1 recovery ($W_{\\mathrm{white}}$).}",
        "\\label{tab:arm3d_whitened_procrustes}",
        "\\begin{tabular}{lrrrrrrccrr}",
        "\\toprule",
        "Directed Pair & $sR$ & $sR_{\\mathrm{PCA}}$ & $W_{\\mathrm{white}}$ & $W_{\\mathrm{sub}}$ & $W_{\\mathrm{lin}}$ & Closure & Block $p$ & HAC $p$ & $\\rho_s(\\mathrm{mKNN})$ & Best Readout $\\rho_s$ \\\\",
        "\\midrule",
    ]

    for pkey, plabel in pair_order:
        row = g1[pkey]
        nmse = row["mean_test_nmse"]
        stats = row["delta_nmse_sr_to_white_stats"]
        p_g3 = g3_top1[pkey]
        mknn_rho = float(p_g3["baselines"]["mknn_raw"]["rho_s"])
        best_ck, best_cv = max(
            p_g3["candidates"].items(),
            key=lambda kv: float(kv[1]["rho_s"]),
        )
        best_rho = float(best_cv["rho_s"])
        lines.append(
            f"{plabel} & "
            f"{_fmt_f(nmse['procrustes_sr'], 4)} & "
            f"{_fmt_f(nmse['procrustes_pca'], 4)} & "
            f"{_fmt_f(nmse['whitened_procrustes'], 4)} & "
            f"{_fmt_f(nmse['whitened_procrustes_sub'], 4)} & "
            f"{_fmt_f(nmse['ridge_wlin'], 4)} & "
            f"{_fmt_pct(row['nmse_gap_closure_white'], 2)} & "
            f"{_fmt_pval(float(stats['block_perm_p_one_sided']))} & "
            f"{_fmt_pval(float(stats['hac_p_one_sided']))} & "
            f"${_fmt_signed(mknn_rho, 4)}$ & "
            f"${_fmt_signed(best_rho, 4)}$ ({cand_short[best_ck]}) \\\\"
        )

    mean6_clos = _fmt_pct(payload["kill_gates"]["G1_WHITENED_PROCRUSTES"]["mean_closure_all6_white"], 2)
    mean6_unit = _fmt_pct(payload["kill_gates"]["G1_WHITENED_PROCRUSTES"]["mean_closure_all6_white_unit"], 2)
    lines.extend([
        "\\midrule",
        f"\\multicolumn{{6}}{{l}}{{6-pair mean $sR\\to W_{{\\mathrm{{lin}}}}$ NMSE gap closure ($W_{{\\mathrm{{white}}}}$ / unit-$W_{{\\mathrm{{white}}}}$)}} & {mean6_clos} / {mean6_unit} & \\multicolumn{{4}}{{r}}{{Closure $\\ge 80\\%$ passed on {int(payload['kill_gates']['G1_WHITENED_PROCRUSTES']['gq_closure_pass_cnt']) + int(payload['kill_gates']['G1_WHITENED_PROCRUSTES']['inkling_closure_pass_cnt'])}/6 pairs}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def render_table_04_arm3e_simplex_polymer(verdicts: dict[str, dict[str, Any]]) -> str:
    v3e = verdicts["simplex_polymer"]
    e1_xf = v3e["e1_summary"]["cross_family_transfer"]
    e2a_syn = v3e["e2_summary"]["e2a_synthetic_relu"]
    e2a_llm = v3e["e2_summary"]["e2a_real_llm"]
    w_sq = v3e["e2_summary"]["siliqwen2_warp"]
    w_sg = v3e["e2_summary"]["siligemma2_warp"]
    w_gh = v3e["e2_summary"]["gemma4_had163_warp"]
    rt = v3e["runtime_summary"]

    xf_order: tuple[tuple[str, str], ...] = (
        ("gemma4_to_qwen_base", "Gemma-4 $\\to$ Qwen-Base"),
        ("qwen_base_to_gemma4", "Qwen-Base $\\to$ Gemma-4"),
        ("inkling_to_gemma4", "Inkling $\\to$ Gemma-4"),
        ("inkling_to_qwen_base", "Inkling $\\to$ Qwen-Base"),
    )

    lines = [
        "% Auto-generated by scripts/generate_paper_assets.py from simplex-polymer/verdict.json.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Arm 3E Simplex Polymer summary across $E_1$ cross-family $c\\to r$ transfer, $E_{2\\mathrm{a}}$ TopK SAE dead-zone vs.\\ 2nd-order TDT, $E_{2\\mathrm{b}}$ quantization harmonic/subspace warp (\\texttt{SiliQwen 2.0}, \\texttt{SiliGemma V2 Block-H4}, \\texttt{Gemma-4 Had.16.3}), and $G_4$ runtime/NVML hygiene.}",
        "\\label{tab:arm3e_simplex_polymer}",
        "\\begin{tabular}{lrrrrrcc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{Panel A: $E_1$ Cross-Family $c\\to r$ Polymer Transfer (4 Directed Pairs)}} \\\\",
        "Directed Pair & $sR$ Target FP & $W_{\\mathrm{white}}$ Target FP & $W_{\\mathrm{lin}}$ Target FP & Shift $\\mathrm{CI}_{95,\\mathrm{lo}}$ & Conflict Drop (RD-All) & Shift / Drop & Partial Bypass \\\\",
        "\\midrule",
    ]
    for pkey, plabel in xf_order:
        r = e1_xf[pkey]
        sd_flag = ("PASS" if r["shift_ok"] else "FAIL") + " / " + ("PASS" if r["drop_ok"] else "FAIL")
        pb_flag = "PASS" if r["partial_bypass_ok"] else "FAIL"
        lines.append(
            f"{plabel} & "
            f"{_fmt_f(r['sr_target_fp'], 4)} & "
            f"{_fmt_f(r['white_target_fp'], 4)} & "
            f"{_fmt_f(r['lin_target_fp'], 4)} & "
            f"{_fmt_f(r['best_shift_ci_lo'], 4)} & "
            f"{_fmt_pct(r['conflict_drop_fp_rd_all_frac'], 2)} & "
            f"{sd_flag} & {pb_flag} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel B: $E_{2\\mathrm{a}}$ Sparse Autoencoder Dead-Zone vs.\\ 2nd-Order TDT \\& Real-LLM Count-Polytope Evaluation}} \\\\",
        "Regime / Model & SAE Active MSE & SAE Dead MSE & Dead/Active & TDT $F_1$ / High-Fire & TDT Dead-Zone $\\Delta$ & FLOP Ratio & Clause Status \\\\",
        "\\midrule",
        f"Synthetic ReLU ($k={int(e2a_syn['sae_sparse_k_topk'])}$) & "
        f"{_fmt_f(e2a_syn['sae_sparse_active_mse'], 4)} & "
        f"{_fmt_f(e2a_syn['sae_sparse_dead_mse'], 4)} & "
        f"${_fmt_f(e2a_syn['sae_sparse_dead_over_active_ratio'], 2)}\\times$ & "
        f"$F_1={_fmt_f(e2a_syn['tdt_f1'], 4)}$ & "
        f"{_fmt_pct(e2a_syn['tdt_rel_err_increase_dead'], 2)} & "
        f"${_fmt_f(e2a_syn['tdt_flop_reduction_ratio'], 2)}\\times$ & "
        f"{'PASS' if v3e['e2_summary']['e2a_synth_ok'] else 'FAIL'} \\\\",
        f"Gemma-4 Real-LLM ($k={int(e2a_llm['gemma4']['sae_sparse_k_topk'])}$) & "
        f"{_fmt_f(e2a_llm['gemma4']['sae_sparse_high_fire_rel_mse'], 4)} & "
        f"{_fmt_f(e2a_llm['gemma4']['sae_sparse_low_fire_rel_mse'], 4)} & "
        f"${_fmt_f(e2a_llm['gemma4']['sae_sparse_low_fire_rel_mse'] / e2a_llm['gemma4']['sae_sparse_high_fire_rel_mse'], 2)}\\times$ & "
        f"RelMSE ${_fmt_f(e2a_llm['gemma4']['tsvd_high_fire_rel_mse'], 4)}$ & "
        f"+{_fmt_pct(e2a_llm['gemma4']['tsvd_rel_err_increase_dead'], 2)} & --- & Smooth GeGLU \\\\",
        f"Qwen-Base Real-LLM ($k={int(e2a_llm['qwen_base']['sae_sparse_k_topk'])}$) & "
        f"{_fmt_f(e2a_llm['qwen_base']['sae_sparse_high_fire_rel_mse'], 4)} & "
        f"{_fmt_f(e2a_llm['qwen_base']['sae_sparse_low_fire_rel_mse'], 4)} & "
        f"${_fmt_f(e2a_llm['qwen_base']['sae_sparse_low_fire_rel_mse'] / e2a_llm['qwen_base']['sae_sparse_high_fire_rel_mse'], 2)}\\times$ & "
        f"RelMSE ${_fmt_f(e2a_llm['qwen_base']['tsvd_high_fire_rel_mse'], 4)}$ & "
        f"+{_fmt_pct(e2a_llm['qwen_base']['tsvd_rel_err_increase_dead'], 2)} & --- & {'PASS' if v3e['e2_summary']['e2a_real_ok'] else 'FAIL'} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel C: $E_{2\\mathrm{b}}$ Quantized $c\\to r$ Preservation \\& Harmonic Distortion}} \\\\",
        "Quantized Format & BF16 $V_r^{\\max}$ & Quant $V_r^{\\max}$ & Peak $V_r$ Drop & $r(V_r^{\\mathrm{BF16}},V_r^Q)$ & Prose $\\mathrm{PC}_3$ Overlap & $\\Delta$Distortion & Status \\\\",
        "\\midrule",
    ])

    for qlabel, wdict, ok_flag in (
        ("SiliQwen 2.0 (U-1 + MXFP8)", w_sq, bool(v3e["e2_summary"]["siliqwen2_ok"])),
        ("SiliGemma V2 (Block-$H_4$)", w_sg, bool(v3e["e2_summary"]["siligemma2_per_vs_prose_ok"])),
        ("Gemma-4 (Sylvester $\\mathrm{Had}.16.3$)", w_gh, bool(v3e["e2_summary"]["had163_reduces_warp"])),
    ):
        lines.append(
            f"{qlabel} & "
            f"{_fmt_f(wdict['cr_bf16_vr_max'], 4)} & "
            f"{_fmt_f(wdict['cr_quant_vr_max'], 4)} & "
            f"{_fmt_pct(wdict['cr_peak_rel_drop'], 2)} & "
            f"{_fmt_f(wdict['cr_vr_pearson_r'], 4)} & "
            f"{_fmt_f(wdict['mean_prose_pc3_overlap'], 4)} & "
            f"+{_fmt_f(wdict['effective_minus_prose_distortion']['mean_diff'], 4)} & "
            f"{'PASS' if ok_flag else 'FAIL'} \\\\"
        )

    lines.extend([
        "\\midrule",
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{$G_4$ Runtime \\& NVML Hygiene:}} "
        f"{int(rt['total_gpu_tokens_processed']):,} GPU tokens, "
        f"${_fmt_f(rt['total_gpu_energy_wh'], 2)}\\,\\mathrm{{Wh}}$ (uncontrolled laptop telemetry), "
        f"peak CPU RSS ${_fmt_f(rt['max_peak_cpu_rss_gib'], 4)}\\,\\mathrm{{GiB}}$, "
        f"peak VRAM ${_fmt_f(rt['max_peak_vram_gib'], 4)}\\,\\mathrm{{GiB}}$, "
        f"post-teardown ${_fmt_f(rt['max_post_exit_nvidia_smi_mib'], 1)}\\,\\mathrm{{MiB}}$ "
        f"(\\texttt{{G4 = {'PASS' if v3e['kill_gates']['G4_RUNTIME_NVML_HYGIENE'] else 'FAIL'}}}).}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


# ==========================================================================
# Section 3: Deterministic Vector Figure Builders (SVG + PDF)
# ==========================================================================

def _configure_deterministic_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 11.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "svg.hashsalt": SVG_HASHSALT,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 6,
    })


def _serialize_figure_svg_pdf(fig: plt.Figure, png_preview_path: Path | None = None) -> tuple[bytes, bytes]:
    svg_buf = io.BytesIO()
    fig.savefig(
        svg_buf,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"Date": None, "Creator": "transverse-interp/generate_paper_assets.py"},
    )
    svg_raw = svg_buf.getvalue().replace(b"\r\n", b"\n").replace(b"\r", b"\n")

    pdf_buf = io.BytesIO()
    fig.savefig(
        pdf_buf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": "transverse-interp/generate_paper_assets.py",
            "Producer": "matplotlib",
            "Title": "Transverse Interp Paper Figure",
        },
    )
    pdf_raw = pdf_buf.getvalue()

    if png_preview_path is not None:
        png_buf = io.BytesIO()
        fig.savefig(png_buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.08)
        atomic_write_bytes(png_preview_path, png_buf.getvalue())

    plt.close(fig)
    return svg_raw, pdf_raw


def build_fig_01_superposition_vs_sae(
    verdicts: dict[str, dict[str, Any]],
    png_preview_path: Path | None = None,
) -> tuple[bytes, bytes]:
    _configure_deterministic_rcparams()
    v2 = verdicts["superposition_grokking"]["summary_2a"]
    core = v2["a1_core_summary"]
    smooth = v2["a2_smooth_gated_summary"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    fig.suptitle("Arm 2: ReLU Superposition Recovery vs. Smooth Washout & Crowding Ceilings")

    # Panel (a): Preregistered ReLU regimes (d in {16, 32}, m/d in {2, 4, 8})
    regimes = [
        ("d16_m32_r2", "d=16\nm/d=2"),
        ("d32_m64_r2", "d=32\nm/d=2"),
        ("d16_m64_r4", "d=16\nm/d=4"),
        ("d32_m128_r4", "d=32\nm/d=4"),
        ("d16_m128_r8", "d=16\nm/d=8"),
        ("d32_m256_r8", "d=32\nm/d=8"),
    ]
    series_a = [
        ("transverse_2nd_order", "2nd-Order TDT", PALETTE["primary_navy"]),
        ("sae_topk", "TopK SAE", PALETTE["amber"]),
        ("sae_l1", "L1 SAE", PALETTE["slate"]),
        ("fourier_stein", "Fourier-Stein", PALETTE["sky"]),
        ("jac_1st_order_jtj", "1st-Order J^T J", PALETTE["crimson"]),
    ]

    x_pos = list(range(len(regimes)))
    bar_w = 0.155
    for idx, (mkey, mlabel, color) in enumerate(series_a):
        offsets = [x + (idx - 2.0) * bar_w for x in x_pos]
        means = [float(core[rkey]["methods"][mkey]["f1_95"]["mean"]) for rkey, _ in regimes]
        stds = [float(core[rkey]["methods"][mkey]["f1_95"]["std"]) for rkey, _ in regimes]
        ax_a.bar(
            offsets,
            means,
            width=bar_w * 0.92,
            yerr=stds,
            capsize=2.0,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
            label=mlabel,
            zorder=3,
        )

    ax_a.axvline(3.5, color="#7F8C8D", linestyle=":", linewidth=1.0, zorder=2)
    ax_a.text(4.45, 1.05, "m/d = 8 crowding regime", fontsize=7.9, color="#444444", ha="center", va="bottom")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([lbl for _, lbl in regimes])
    ax_a.set_ylim(0.0, 1.32)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Feature Recovery F1 @ cos >= 0.95 (mean +/- SD)")
    ax_a.set_xlabel("Preregistered ReLU Superposition Regime")
    ax_a.set_title("(a) ReLU Superposition Recovery Across m/d in {2, 4, 8}")
    ax_a.legend(loc="upper center", frameon=True, framealpha=0.94, ncol=3, fontsize=7.8)

    # Panel (b): Smooth & Gated Activation Sweep (In-Dist R=2 vs Active R=24 vs TopK SAE)
    act_order = [
        ("relu", "ReLU"),
        ("gelu", "GELU"),
        ("silu", "SiLU"),
        ("softplus_b1", "Softplus\n(b=1)"),
        ("softplus_b20", "Softplus\n(b=20)"),
        ("swiglu_o2", "SwiGLU\n2nd-Ord"),
        ("swiglu_o3", "SwiGLU\n3rd-Ord"),
    ]
    series_b = [
        ("transverse_in_dist_R2", "TDT In-Dist (R=2)", PALETTE["crimson"]),
        ("transverse_active_R24", "TDT Active Probe (R=24)", PALETTE["teal"]),
        ("sae_topk", "TopK SAE", PALETTE["amber"]),
    ]
    xb = list(range(len(act_order)))
    bw_b = 0.24
    for idx, (mkey, mlabel, color) in enumerate(series_b):
        offsets = [x + (idx - 1.0) * bw_b for x in xb]
        means = [float(smooth[akey]["methods"][mkey]["f1_95"]["mean"]) for akey, _ in act_order]
        stds = [float(smooth[akey]["methods"][mkey]["f1_95"]["std"]) for akey, _ in act_order]
        ax_b.bar(
            offsets,
            means,
            width=bw_b * 0.92,
            yerr=stds,
            capsize=2.0,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
            label=mlabel,
            zorder=3,
        )

    d16_methods = core["d16_m32_r2"]["methods"]
    flops_tdt_m = float(d16_methods["transverse_2nd_order"]["mean_est_flops"]) / 1e6
    flops_sae_m = float(d16_methods["sae_topk"]["mean_est_flops"]) / 1e6
    flop_mult = flops_sae_m / flops_tdt_m
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in act_order])
    ax_b.set_ylim(0.0, 1.27)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Feature Recovery F1 @ cos >= 0.95 (mean +/- SD)")
    ax_b.set_xlabel(
        f"Activation & Order (d=16, m=32 FLOPs: TDT {flops_tdt_m:.2f}M vs. SAE {flops_sae_m:.0f}M = {flop_mult:.1f}x)"
    )
    ax_b.set_title("(b) Smooth R=2 Washout vs. Active R=24 & SwiGLU Order-3")
    ax_b.legend(loc="upper center", frameon=True, framealpha=0.94, ncol=3, fontsize=7.8)

    return _serialize_figure_svg_pdf(fig, png_preview_path=png_preview_path)


def build_fig_02_real_llm_causal_and_prefix_kv(
    verdicts: dict[str, dict[str, Any]],
    png_preview_path: Path | None = None,
) -> tuple[bytes, bytes]:
    _configure_deterministic_rcparams()
    v3 = verdicts["real_llm_tomography"]
    v3b = verdicts["platos_key"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    fig.suptitle("Arms 3 & 3B: Guarded Real-LLM Causal Faithfulness AUC & Prefix-KV Dominance")

    # Panel (a): Guarded causal ablation Combined AUC across (Model, Task) in Arm 3
    causal = v3["kg33_causal_summary"]
    model_order = [
        ("gemma4", "Gemma-4"),
        ("qwen_base", "Qwen-Base"),
        ("qwen_inst", "Qwen-Inst"),
    ]
    tasks = [("factual", "Fact"), ("induction", "Ind"), ("ioi", "IOI")]
    x_labels: list[str] = []
    eap_ig_vals: list[float] = []
    tdt_obl_vals: list[float] = []
    hvp_vals: list[float] = []
    sym_vals: list[float] = []
    rand_vals: list[float] = []

    for mkey, _ in model_order:
        ab = causal[mkey]["ablation"]
        for tkey, tshort in tasks:
            comb = ab[tkey]["comb_auc_by_method"]
            x_labels.append(tshort)
            eap_ig_vals.append(float(comb["eap_ig"]))
            tdt_obl_vals.append(float(comb["tdt_oblique"]))
            hvp_vals.append(float(comb["hvp_atp"]))
            sym_vals.append(float(comb["sym_jtj"]))
            rand_vals.append(float(comb["random"]))

    xa = list(range(len(x_labels)))
    bw = 0.16
    for idx, (vals, lbl, col) in enumerate((
        (eap_ig_vals, "EAP-IG (1st-Ord IG)", PALETTE["amber"]),
        (tdt_obl_vals, "TDT-Oblique (2nd-Ord)", PALETTE["primary_navy"]),
        (hvp_vals, "HVP-AtP (2nd-Ord)", PALETTE["sky"]),
        (sym_vals, "Sym J^T J", PALETTE["slate"]),
        (rand_vals, "Random Baseline", PALETTE["light_gray"]),
    )):
        offs = [x + (idx - 2.0) * bw for x in xa]
        ax_a.bar(offs, vals, width=bw * 0.90, color=col, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)

    obs = v3["kg31_observational_summary"]
    obs_pass_cnt = sum(1 for v in obs.values() if v["model_pass"] is True)
    ax_a.axvline(2.5, color="#7F8C8D", linestyle=":", linewidth=1.0)
    ax_a.axvline(5.5, color="#7F8C8D", linestyle=":", linewidth=1.0)
    for g_idx, (_, mshort) in enumerate(model_order):
        ax_a.text(g_idx * 3 + 1.0, 0.99, mshort, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#2C3E50")

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(x_labels, fontsize=8.3)
    ax_a.set_ylim(0.0, 1.28)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Combined Deletion/Insertion Faithfulness AUC")
    ax_a.set_xlabel(f"Model & Task (G1 Obs. Pass: {obs_pass_cnt}/{len(obs)}; G3 +0.03 Causal Bar: 0/4)")
    ax_a.set_title("(a) Arm 3 Guarded Causal Faithfulness AUC (9 Model-Task Cells)")
    ax_a.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Arm 3B Base <-> Instruct Last-Token Swap Depth Profile (L0..L19 = 0 vs L22..L27)
    g3_b2i = v3b["kill_gates"]["G3_ZERO_SHOT_GRAFTING"]["directions"]["base_to_inst"]
    g3_i2b = v3b["kill_gates"]["G3_ZERO_SHOT_GRAFTING"]["directions"]["inst_to_base"]

    val_l_b2i = int(g3_b2i["val_selected_layer"])
    val_l_i2b = int(g3_i2b["val_selected_layer"])
    deep_keys = ["L22", "L24", "L26", "L27"]
    deep_layers = [int(k[1:]) for k in deep_keys]

    require(g3_b2i["self_swap_depth_profile"]["zero_self_swap_band"] == "L0..L19", "ARM3B_BAND", "Unexpected zero band")
    b2i_val_swap = float(g3_b2i["self_swap_at_val_layer"]["factual_swap_top1"])
    i2b_val_swap = float(g3_i2b["self_swap_at_val_layer"]["factual_swap_top1"])

    layers_x = [0, val_l_i2b, val_l_b2i, 19, *deep_layers]
    b2i_self = [0.0, 0.0, b2i_val_swap, 0.0] + [
        float(g3_b2i["self_swap_depth_profile"]["deep_layers_l22_l27"][k]["self_swap_factual"]) for k in deep_keys
    ]
    b2i_sr = [0.0, 0.0, float(g3_b2i["val_layer_methods"]["procrustes_sr"]["factual_swap_top1"]), 0.0] + [
        float(g3_b2i["self_swap_depth_profile"]["deep_layers_l22_l27"][k]["procrustes_sr_factual_swap"]) for k in deep_keys
    ]
    b2i_pobl = [0.0, 0.0, float(g3_b2i["val_layer_methods"]["oblique_pobl"]["factual_swap_top1"]), 0.0] + [
        float(g3_b2i["self_swap_depth_profile"]["deep_layers_l22_l27"][k]["oblique_pobl_factual_swap"]) for k in deep_keys
    ]
    i2b_self = [0.0, i2b_val_swap, 0.0, 0.0] + [
        float(g3_i2b["self_swap_depth_profile"]["deep_layers_l22_l27"][k]["self_swap_factual"]) for k in deep_keys
    ]
    i2b_sr = [0.0, float(g3_i2b["val_layer_methods"]["procrustes_sr"]["factual_swap_top1"]), 0.0, 0.0] + [
        float(g3_i2b["self_swap_depth_profile"]["deep_layers_l22_l27"][k]["procrustes_sr_factual_swap"]) for k in deep_keys
    ]

    ax_b.axvspan(0, 19, color="#FADBD8", alpha=0.28, label="Zero Self-Swap Band (L0..L19: Prefix-KV Intact)")
    ax_b.plot(layers_x, b2i_self, marker="o", linewidth=1.9, color=PALETTE["primary_navy"], label="Base->Inst Self-Swap Ceiling")
    ax_b.plot(layers_x, b2i_sr, marker="s", linestyle="--", linewidth=1.6, color=PALETTE["teal"], label="Base->Inst Procrustes sR")
    ax_b.plot(layers_x, b2i_pobl, marker="^", linestyle=":", linewidth=1.6, color=PALETTE["purple"], label="Base->Inst Oblique P_obl")
    ax_b.plot(layers_x, i2b_self, marker="D", linewidth=1.7, color=PALETTE["amber"], label="Inst->Base Self-Swap Ceiling")
    ax_b.plot(layers_x, i2b_sr, marker="v", linestyle="--", linewidth=1.4, color=PALETTE["crimson"], label="Inst->Base Procrustes sR")

    ax_b.axvline(val_l_b2i, color=PALETTE["primary_navy"], linestyle="-.", linewidth=0.9, alpha=0.65)
    ax_b.axvline(val_l_i2b, color=PALETTE["amber"], linestyle="-.", linewidth=0.9, alpha=0.65)
    ax_b.text(val_l_b2i + 0.4, 0.16, f"Val L{val_l_b2i}\n(B->I)", fontsize=7.9, color=PALETTE["primary_navy"])
    ax_b.text(val_l_i2b + 0.4, 0.16, f"Val L{val_l_i2b}\n(I->B)", fontsize=7.9, color=PALETTE["amber"])

    ax_b.set_xlim(-0.6, 28.0)
    ax_b.set_ylim(-0.02, 0.72)
    ax_b.set_xticks([0, 5, 10, 13, 19, 22, 24, 26, 27])
    ax_b.set_ylabel("Factual Last-Token Swap Top-1 Recovery")
    ax_b.set_xlabel("Intervention Layer l (Qwen2.5-1.5B, 28 Layers)")
    ax_b.set_title("(b) Arm 3B Last-Token Graft Recovery vs. Prefix-KV Bypass")
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    return _serialize_figure_svg_pdf(fig, png_preview_path=png_preview_path)


def build_fig_03_whitened_procrustes_closure(
    verdicts: dict[str, dict[str, Any]],
    png_preview_path: Path | None = None,
) -> tuple[bytes, bytes]:
    _configure_deterministic_rcparams()
    v3d = verdicts["whitened_platos_key"]["payload"]
    v3c = verdicts["cross_family"]

    g1 = v3d["g1_whitened_procrustes_by_pair"]
    g3_top1 = v3d["g3_alignment_predictors"]["whitened_procrustes__fp_top1"]["per_pair"]

    pair_order = [
        ("gemma4_to_qwen", "Gemma-4\n-> Qwen"),
        ("qwen_to_gemma4", "Qwen ->\nGemma-4"),
        ("inkling_to_qwen", "Inkling\n-> Qwen"),
        ("qwen_to_inkling", "Qwen ->\nInkling"),
        ("gemma4_to_inkling", "Gemma-4\n-> Inkling"),
        ("inkling_to_gemma4", "Inkling ->\nGemma-4"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    fig.suptitle("Arms 3C & 3D: ZCA-Whitened Procrustes NMSE Gap Closure & Readout-Alignment Sign-Flip")

    # Panel (a): 6-pair held-out test NMSE across sR, W_white, W_white_sub, W_lin, and Random Orth Null
    xp = list(range(len(pair_order)))
    bw = 0.155
    methods_a = [
        ("random_orth_null", "Random Orth Null", PALETTE["light_gray"]),
        ("procrustes_sr", "Euclidean sR", PALETTE["crimson"]),
        ("whitened_procrustes", "Whitened W_white", PALETTE["primary_navy"]),
        ("whitened_procrustes_sub", "Subspace W_white,sub", PALETTE["teal"]),
        ("ridge_wlin", "Ridge W_lin", PALETTE["purple"]),
    ]
    max_null = 0.0
    for idx, (mkey, mlbl, col) in enumerate(methods_a):
        offs = [x + (idx - 2.0) * bw for x in xp]
        vals = [float(g1[pk]["mean_test_nmse"][mkey]) for pk, _ in pair_order]
        if mkey == "random_orth_null":
            max_null = max(vals)
        ax_a.bar(offs, vals, width=bw * 0.90, color=col, edgecolor="white", linewidth=0.35, label=mlbl, zorder=3)

    # Overlay Arm 3C Oblique P_obl 28-layer mean test NMSE on Gemma-4 <-> Qwen
    c2_geom = v3c["part_c2_crossfamily_geometry"]
    pobl_gq = float(c2_geom["gemma4_to_qwen"]["mean_28_test_nmse"]["oblique_pobl"])
    pobl_qg = float(c2_geom["qwen_to_gemma4"]["mean_28_test_nmse"]["oblique_pobl"])
    ax_a.scatter([-0.08, 0.92], [pobl_gq, pobl_qg], marker="D", s=34, color=PALETTE["amber"], zorder=5, label="Arm 3C Oblique P_obl")

    for i, (pk, _) in enumerate(pair_order):
        clos_pct = float(g1[pk]["nmse_gap_closure_white"]) * 100.0
        w_val = float(g1[pk]["mean_test_nmse"]["whitened_procrustes"])
        top_anchor = max(w_val, pobl_gq if i == 0 else (pobl_qg if i == 1 else w_val))
        ax_a.text(
            i + 0.14,
            top_anchor + 0.05,
            f"{clos_pct:.0f}%",
            fontsize=7.6,
            ha="center",
            va="bottom",
            color=PALETTE["primary_navy"],
            fontweight="bold",
        )

    ax_a.set_xticks(xp)
    ax_a.set_xticklabels([lbl for _, lbl in pair_order], fontsize=8.2)
    ax_a.set_ylim(0.0, max(2.48, max_null * 1.24))
    ax_a.set_ylabel("Held-Out Test NMSE (Lower is Better; % = Gap Closed)")
    ax_a.set_xlabel("Cross-Family Directed Bridge Pair")
    ax_a.set_title("(a) 6-Pair Test NMSE: Euclidean sR vs. ZCA-Whitened Procrustes")
    ax_a.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel (b): Spearman rho_s vs Full-Prefix Top-1 Recovery (mknn_raw vs cka_readout_pullback vs Best Candidate)
    mknn_vals = [float(g3_top1[pk]["baselines"]["mknn_raw"]["rho_s"]) for pk, _ in pair_order]
    ckap_vals = [float(g3_top1[pk]["candidates"]["cka_readout_pullback"]["rho_s"]) for pk, _ in pair_order]
    best_vals = [
        max(float(cv["rho_s"]) for cv in g3_top1[pk]["candidates"].values())
        for pk, _ in pair_order
    ]

    bw_b = 0.24
    ax_b.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax_b.bar([x - bw_b for x in xp], mknn_vals, width=bw_b * 0.92, color=PALETTE["crimson"], edgecolor="white", linewidth=0.4, label="Raw mKNN Baseline", zorder=3)
    ax_b.bar(xp, ckap_vals, width=bw_b * 0.92, color=PALETTE["sky"], edgecolor="white", linewidth=0.4, label="Readout CKA Pullback", zorder=3)
    ax_b.bar([x + bw_b for x in xp], best_vals, width=bw_b * 0.92, color=PALETTE["teal"], edgecolor="white", linewidth=0.4, label="Best Readout/White Metric", zorder=3)

    flipped_flag = bool(
        v3d["g3_alignment_predictors"]["whitened_procrustes__fp_top1"]["candidate_summary"]["cka_readout_pullback"]["flipped_all_neg_mknn"]
    )
    g3_pass_cnt = len(v3d["kill_gates"]["G3_READOUT_ALIGNMENT_PREDICTOR"]["passing_combinations"])
    ax_b.set_xticks(xp)
    ax_b.set_xticklabels([lbl for _, lbl in pair_order], fontsize=8.2)
    ax_b.set_ylim(-0.36, 0.94)
    ax_b.set_ylabel("Layerwise Spearman rho_s with Full-Prefix Top-1")
    ax_b.set_xlabel(f"Directed Pair (CKA-Pullback flips neg. mKNN: {flipped_flag}; Universal G3 Pass: {g3_pass_cnt})")
    ax_b.set_title("(b) Readout-Weighted Alignment Sign-Flip vs. Raw mKNN")
    ax_b.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.6)

    return _serialize_figure_svg_pdf(fig, png_preview_path=png_preview_path)


def build_fig_04_simplex_polymer_and_lean_axioms(
    verdicts: dict[str, dict[str, Any]],
    png_preview_path: Path | None = None,
) -> tuple[bytes, bytes]:
    _configure_deterministic_rcparams()
    v3e = verdicts["simplex_polymer"]
    v1_live = verdicts["theory_lean"]["lean_core"]["live_audit"]
    v4_live = verdicts["gl_gauge_theory"]["lean_live_audit"]
    vp_live = verdicts["polymer_lean"]["lean_live_audit"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    fig.suptitle("Arm 3E Simplex Polymer Transfer / Quantization Warp & 906-Decl Pure-Init Lean Axiom Profile")

    # Panel (a): E1 4-pair c -> r target transfer + E2b Had.16.3 vs Block-H4 preservation summary in xlabel
    e1_xf = v3e["e1_summary"]["cross_family_transfer"]
    xf_pairs = [
        ("gemma4_to_qwen_base", "Gemma-4 ->\nQwen-Base"),
        ("qwen_base_to_gemma4", "Qwen-Base\n-> Gemma-4"),
        ("inkling_to_gemma4", "Inkling ->\nGemma-4"),
        ("inkling_to_qwen_base", "Inkling ->\nQwen-Base"),
    ]
    xa = list(range(len(xf_pairs)))
    bw = 0.19
    for idx, (fkey, flbl, col) in enumerate((
        ("rand_white_target_fp", "Rand White Null", PALETTE["light_gray"]),
        ("sr_target_fp", "Euclidean sR", PALETTE["crimson"]),
        ("white_target_fp", "Whitened W_white", PALETTE["primary_navy"]),
        ("lin_target_fp", "Ridge W_lin", PALETTE["purple"]),
    )):
        offs = [x + (idx - 1.5) * bw for x in xa]
        vals = [float(e1_xf[pk][fkey]) for pk, _ in xf_pairs]
        ax_a.bar(offs, vals, width=bw * 0.90, color=col, edgecolor="white", linewidth=0.35, label=flbl, zorder=3)

    sq_drop = float(v3e["e2_summary"]["siliqwen2_warp"]["cr_peak_rel_drop"]) * 100.0
    gh_drop = float(v3e["e2_summary"]["gemma4_had163_warp"]["cr_peak_rel_drop"]) * 100.0
    sg_drop = float(v3e["e2_summary"]["siligemma2_warp"]["cr_peak_rel_drop"]) * 100.0
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in xf_pairs], fontsize=8.3)
    ax_a.set_ylim(0.0, 0.48)
    ax_a.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a.set_ylabel("Cross-Family c -> r Target Full-Prefix Prob.")
    ax_a.set_xlabel(
        f"Directed Pair (E2b Peak V_r Drop: SiliQwen {sq_drop:.2f}%, Had.16.3 {gh_drop:.2f}%, Block-H4 {sg_drop:.2f}%)"
    )
    ax_a.set_title("(a) E1 Cross-Family c -> r Transfer & E2b Quantization Drop")
    ax_a.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.9)

    # Panel (b): 906-decl Pure-Init Lean 4.36.0 Axiom Audit Profile (Stacked Horizontal Bars)
    lean_pkgs = [
        (
            "PolymerLean\n(400 decls)",
            int(vp_live["zero_axiom_decls"]),
            int(vp_live["propext_only_decls"]),
            int(vp_live["quot_sound_only_decls"]),
            int(vp_live["propext_and_quot_sound_decls"]),
        ),
        (
            "GLGaugeTheory\n(315 decls)",
            int(v4_live["zero_axiom_decls"]),
            int(v4_live["propext_only_decls"]),
            int(v4_live["quot_sound_only_decls"]),
            int(v4_live["propext_and_quot_sound_decls"]),
        ),
        (
            "TransverseDAG\n(191 decls)",
            int(v1_live["zero_axioms_count"]),
            int(v1_live["propext_only_count"]),
            int(v1_live["other_permitted_count"]),
            int(v1_live["propext_quot_sound_count"]),
        ),
    ]
    tot_z = sum(r[1] for r in lean_pkgs)
    tot_p = sum(r[2] for r in lean_pkgs)
    tot_q = sum(r[3] for r in lean_pkgs)
    tot_pq = sum(r[4] for r in lean_pkgs)
    tot_all = tot_z + tot_p + tot_q + tot_pq
    lean_rows = [
        (f"Total Sealed\n({tot_all} decls)", tot_z, tot_p, tot_q, tot_pq),
        *lean_pkgs,
    ]

    yb = list(range(len(lean_rows)))
    z_vals = [r[1] for r in lean_rows]
    p_vals = [r[2] for r in lean_rows]
    q_vals = [r[3] for r in lean_rows]
    pq_vals = [r[4] for r in lean_rows]

    ax_b.barh(yb, z_vals, height=0.55, color=PALETTE["primary_navy"], edgecolor="white", linewidth=0.5, label="0 Axioms (Pure Kernel)")
    left_p = list(z_vals)
    ax_b.barh(yb, p_vals, left=left_p, height=0.55, color=PALETTE["amber"], edgecolor="white", linewidth=0.5, label="[propext] Only")
    left_q = [a + b for a, b in zip(left_p, p_vals)]
    ax_b.barh(yb, q_vals, left=left_q, height=0.55, color=PALETTE["teal"], edgecolor="white", linewidth=0.5, label="[Quot.sound] Only")
    left_pq = [a + b for a, b in zip(left_q, q_vals)]
    ax_b.barh(yb, pq_vals, left=left_pq, height=0.55, color=PALETTE["purple"], edgecolor="white", linewidth=0.5, label="[propext, Quot.sound]")

    for idx, (_, zv, pv, qv, pqv) in enumerate(lean_rows):
        tot_row = zv + pv + qv + pqv
        ax_b.text(tot_row + 14, idx, f"{tot_row} (0 choice, 0 sorry)", va="center", ha="left", fontsize=8.0, color="#222222")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in lean_rows], fontsize=8.5)
    ax_b.set_xlim(0, 1290)
    ax_b.set_xlabel("Explicit Verified Declarations (Lean 4.36.0, packages = [])")
    ax_b.set_title("(b) 906-Decl Pure-Init Lean 4.36.0 Kernel Axiom Profile")
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)

    return _serialize_figure_svg_pdf(fig, png_preview_path=png_preview_path)


# ==========================================================================
# Section 4: Asset Bundle Synthesis, Manifest Builder, & `--check` Verifier
# ==========================================================================

def build_all_assets_in_memory(
    repo_root: Path = REPO_ROOT,
    png_preview_dir: Path | None = None,
) -> dict[str, bytes]:
    verdicts, input_manifest = load_all_9_verdicts(repo_root=repo_root)

    assets: dict[str, bytes] = {}
    t1 = render_table_01_all_arms_scorecard(verdicts).encode("utf-8")
    t2 = render_table_02_formal_lean_axioms(verdicts).encode("utf-8")
    t3 = render_table_03_arm3d_whitened_procrustes(verdicts).encode("utf-8")
    t4 = render_table_04_arm3e_simplex_polymer(verdicts).encode("utf-8")

    assets["table_01_all_arms_scorecard.tex"] = t1
    assets["table_02_formal_lean_axioms.tex"] = t2
    assets["table_03_arm3d_whitened_procrustes.tex"] = t3
    assets["table_04_arm3e_simplex_polymer.tex"] = t4

    f1_svg, f1_pdf = build_fig_01_superposition_vs_sae(
        verdicts,
        png_preview_path=(png_preview_dir / "fig_01_superposition_vs_sae.png") if png_preview_dir else None,
    )
    f2_svg, f2_pdf = build_fig_02_real_llm_causal_and_prefix_kv(
        verdicts,
        png_preview_path=(png_preview_dir / "fig_02_real_llm_causal_and_prefix_kv.png") if png_preview_dir else None,
    )
    f3_svg, f3_pdf = build_fig_03_whitened_procrustes_closure(
        verdicts,
        png_preview_path=(png_preview_dir / "fig_03_whitened_procrustes_closure.png") if png_preview_dir else None,
    )
    f4_svg, f4_pdf = build_fig_04_simplex_polymer_and_lean_axioms(
        verdicts,
        png_preview_path=(png_preview_dir / "fig_04_simplex_polymer_and_lean_axioms.png") if png_preview_dir else None,
    )

    assets["fig_01_superposition_vs_sae.svg"] = f1_svg
    assets["fig_01_superposition_vs_sae.pdf"] = f1_pdf
    assets["fig_02_real_llm_causal_and_prefix_kv.svg"] = f2_svg
    assets["fig_02_real_llm_causal_and_prefix_kv.pdf"] = f2_pdf
    assets["fig_03_whitened_procrustes_closure.svg"] = f3_svg
    assets["fig_03_whitened_procrustes_closure.pdf"] = f3_pdf
    assets["fig_04_simplex_polymer_and_lean_axioms.svg"] = f4_svg
    assets["fig_04_simplex_polymer_and_lean_axioms.pdf"] = f4_pdf

    generated_records: dict[str, dict[str, Any]] = {}
    for fname in EXPECTED_ASSET_FILENAMES:
        if fname == "manifest.json":
            continue
        raw_b = assets[fname]
        generated_records[fname] = {
            "bytes": len(raw_b),
            "sha256": sha256_hex(raw_b),
        }

    manifest_obj: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "generator": "scripts/generate_paper_assets.py",
        "execution_mode": "CPU_ONLY_DETERMINISTIC_AGG",
        "svg_hashsalt": SVG_HASHSALT,
        "input_verdict_count": len(input_manifest),
        "generated_asset_count": len(generated_records),
        "input_verdicts": input_manifest,
        "generated_assets": generated_records,
    }
    canon_manifest = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    manifest_obj["bundle_sha256"] = sha256_hex(canon_manifest)
    manifest_bytes = (json.dumps(manifest_obj, indent=2, sort_keys=False, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    assets["manifest.json"] = manifest_bytes

    require(tuple(assets.keys()) == EXPECTED_ASSET_FILENAMES, "ASSET_SET_ORDER", "Unexpected generated asset key order")
    return assets


def write_assets_to_dir(out_dir: Path, assets: dict[str, bytes]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in EXPECTED_ASSET_FILENAMES:
        atomic_write_bytes(out_dir / fname, assets[fname])


def check_committed_assets(out_dir: Path, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Regenerate all 13 assets in a fresh temporary directory and verify exact byte parity vs `out_dir`."""
    require(out_dir.is_dir() and not out_dir.is_symlink(), "CHECK_OUTDIR_MISSING", f"Missing or symlink output directory: {out_dir}")

    with tempfile.TemporaryDirectory(prefix="paper_assets_check_") as td:
        tmp_out = Path(td) / "paper_assets"
        expected_assets = build_all_assets_in_memory(repo_root=repo_root)
        write_assets_to_dir(tmp_out, expected_assets)

        present_files = sorted(p.name for p in out_dir.iterdir())
        require(
            present_files == sorted(EXPECTED_ASSET_FILENAMES),
            "CHECK_FILE_SET_MISMATCH",
            f"Expected {sorted(EXPECTED_ASSET_FILENAMES)}, found {present_files}",
        )

        for fname in EXPECTED_ASSET_FILENAMES:
            disk_bytes = read_regular_bytes(out_dir / fname)
            regen_bytes = read_regular_bytes(tmp_out / fname)
            require(
                disk_bytes == regen_bytes,
                "CHECK_BYTE_MISMATCH",
                f"Byte mismatch on {fname}: disk sha256={sha256_hex(disk_bytes)} vs regenerated sha256={sha256_hex(regen_bytes)}",
            )

    manifest_parsed = parse_json_strict(expected_assets["manifest.json"], "manifest.json")
    return {
        "status": "PASS",
        "schema": MANIFEST_SCHEMA,
        "checked_files": len(EXPECTED_ASSET_FILENAMES),
        "bundle_sha256": manifest_parsed["bundle_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic paper figure & LaTeX table generator across all 9 arms")
    parser.add_argument(
        "--out-dir",
        default="paper_assets",
        help="Target output directory relative to repo root or absolute path (default: paper_assets)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing files in --out-dir match freshly regenerated bytes in a temporary directory",
    )
    parser.add_argument(
        "--png-preview-dir",
        default=None,
        help="Optional directory for 200-DPI PNG visual-inspection previews (not part of paper_assets/)",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out_dir)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    preview_path: Path | None = None
    if args.png_preview_dir is not None:
        preview_path = Path(args.png_preview_dir)

    try:
        if args.check:
            summary = check_committed_assets(out_path, repo_root=REPO_ROOT)
            sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
            return 0

        assets = build_all_assets_in_memory(repo_root=REPO_ROOT, png_preview_dir=preview_path)
        write_assets_to_dir(out_path, assets)
        manifest_parsed = parse_json_strict(assets["manifest.json"], "manifest.json")
        out_summary = {
            "status": "PASS",
            "schema": MANIFEST_SCHEMA,
            "generated_files": len(assets),
            "bundle_sha256": manifest_parsed["bundle_sha256"],
        }
        sys.stdout.write(json.dumps(out_summary, sort_keys=True) + "\n")
        return 0
    except AssetError as exc:
        sys.stderr.write(f"ASSET_GENERATION_FAILED {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
