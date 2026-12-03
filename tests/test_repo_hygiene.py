#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repository-wide hygiene, zero-leak, strict JSON, AST, and Lean Pure-Init gate.

Runs strictly on pure Python 3 stdlib under -I -B, -I -O -B, and -I -B -W error
with zero bare assert statements.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent

SLASH = chr(47)
RX_HOME = re.compile(SLASH + "ho" + "me" + SLASH + r"[A-Za-z0-9._-]+")
RX_USERS = re.compile(SLASH + "Us" + "ers" + SLASH + r"[A-Za-z0-9._-]+")
RX_SECRET = re.compile(
    r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
    r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)
# Non-self-matching split regex banning internal workspace / expedition identifiers.
RX_INTERNAL = re.compile(
    r"(?:\bTrack[-_ ]?S\d+\w*\b"
    r"|\bEXP-" + r"Q\d+\w*\b"
    r"|\bQ12" + r"9[A-Za-z0-9_-]*\b"
    r"|\bKG[-_]" + r"[A-Z0-9_-]+\b"
    r"|\bSOP-" + r"\d+\w*\b"
    r"|\bCS-" + r"\d+\w*\b"
    r"|\bK-" + r"0[0-9]\b"
    r"|\bAUDIT-" + r"[A-Z0-9_-]+\b"
    r"|\bPREREG_" + r"Q\d+\w*\b"
    r"|\bPRIOR_ART_" + r"[A-Z0-9_]+\b"
    r"|(?<![/A-Za-z0-9_])#[45]" + r"\d{3}\b"
    r"|expedi" + r"tion/track-)"
)

BANNED_EXTS = {
    ".slqi", ".slgb", ".slqw", ".slhs", ".safetensors", ".gguf", ".bin",
    ".pt", ".pth", ".ckpt", ".npy", ".npz", ".pkl", ".pickle",
    ".onnx", ".h5", ".hdf5", ".so", ".o", ".a", ".olean", ".ilean",
}
TEXT_EXTS = {".py", ".lean", ".md", ".json", ".yml", ".yaml", ".toml", ".txt", ".tex", ".svg"}


def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def _forbid_constant(val: str) -> object:
    raise ValueError(f"Forbidden JSON constant: {val}")


def run_hygiene_check() -> dict[str, object]:
    failures: list[str] = []
    files_checked = 0
    json_checked = 0
    py_checked = 0
    lean_checked = 0

    for root, dirs, files in os.walk(REPO_ROOT, followlinks=False):
        root_p = Path(root)
        if ".git" in dirs:
            dirs.remove(".git")
        for dname in sorted(list(dirs)):
            dp = root_p / dname
            rel_d = str(dp.relative_to(REPO_ROOT))
            if dp.is_symlink():
                failures.append(f"symlink_dir:{rel_d}")
                dirs.remove(dname)
            if dname in ("__pycache__", ".lake"):
                failures.append(f"forbidden_dir:{rel_d}")
        for fname in sorted(files):
            fp = root_p / fname
            rel = str(fp.relative_to(REPO_ROOT))
            if fp.is_symlink():
                failures.append(f"symlink_file:{rel}")
                continue
            files_checked += 1
            ext = fp.suffix.lower()
            if ext in BANNED_EXTS:
                failures.append(f"banned_ext:{rel}")
            if ext in (".pyc", ".pyo"):
                failures.append(f"bytecode:{rel}")
            raw = fp.read_bytes()
            if raw.startswith(b"\x7fELF"):
                failures.append(f"elf_binary:{rel}")
            if ext in TEXT_EXTS or fname in ("Makefile", "LICENSE", ".gitignore", "lean-toolchain"):
                if b"\r" in raw:
                    failures.append(f"crlf:{rel}")
                try:
                    txt = raw.decode("utf-8", "strict")
                except UnicodeDecodeError:
                    failures.append(f"non_utf8:{rel}")
                    continue
                if RX_HOME.search(txt) is not None:
                    failures.append(f"home_path_leak:{rel}")
                if RX_USERS.search(txt) is not None:
                    failures.append(f"users_path_leak:{rel}")
                if RX_SECRET.search(txt) is not None:
                    failures.append(f"secret_token:{rel}")
                m_int = RX_INTERNAL.search(txt)
                if m_int is not None:
                    failures.append(f"internal_id:{rel}:{m_int.group(0)}")
                if ext == ".json":
                    json_checked += 1
                    try:
                        json.loads(txt, object_pairs_hook=_no_dup_pairs, parse_constant=_forbid_constant)
                    except ValueError as exc:
                        failures.append(f"json_invalid:{rel}:{exc}")
                elif ext == ".py":
                    py_checked += 1
                    try:
                        tree = ast.parse(txt, filename=rel)
                    except SyntaxError as exc:
                        failures.append(f"py_syntax:{rel}:{exc}")
                        continue
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Assert):
                            failures.append(f"bare_assert:{rel}:L{node.lineno}")
                elif ext == ".lean":
                    lean_checked += 1

    # Verify Lean Pure-Init manifest & 191 #print axioms lines
    manifest_p = REPO_ROOT / "theory-lean" / "lean" / "lake-manifest.json"
    if not manifest_p.is_file():
        failures.append("missing:theory-lean/lean/lake-manifest.json")
    else:
        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        if mf.get("packages") != []:
            failures.append(f"lean_nonempty_packages:{mf.get('packages')}")

    verify_ax_p = REPO_ROOT / "theory-lean" / "lean" / "VerifyAxioms.lean"
    if not verify_ax_p.is_file():
        failures.append("missing:theory-lean/lean/VerifyAxioms.lean")
    else:
        ax_lines = [
            ln for ln in verify_ax_p.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("#print axioms ")
        ]
        if len(ax_lines) != 191:
            failures.append(f"lean_verify_axioms_count:{len(ax_lines)}!=191")

    # Verify GLGaugeTheory Pure-Init manifest & 315 #print axioms lines
    gl_manifest_p = REPO_ROOT / "gl-gauge-theory" / "lean" / "lake-manifest.json"
    if not gl_manifest_p.is_file():
        failures.append("missing:gl-gauge-theory/lean/lake-manifest.json")
    else:
        gl_mf = json.loads(gl_manifest_p.read_text(encoding="utf-8"))
        if gl_mf.get("packages") != []:
            failures.append(f"gl_lean_nonempty_packages:{gl_mf.get('packages')}")

    gl_verify_ax_p = REPO_ROOT / "gl-gauge-theory" / "lean" / "VerifyAxioms.lean"
    if not gl_verify_ax_p.is_file():
        failures.append("missing:gl-gauge-theory/lean/VerifyAxioms.lean")
    else:
        gl_ax_lines = [
            ln for ln in gl_verify_ax_p.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("#print axioms ")
        ]
        if len(gl_ax_lines) != 315:
            failures.append(f"gl_lean_verify_axioms_count:{len(gl_ax_lines)}!=315")

    # Verify PolymerLean Pure-Init manifest & 400 #print axioms lines
    poly_manifest_p = REPO_ROOT / "polymer-lean" / "lean" / "lake-manifest.json"
    if not poly_manifest_p.is_file():
        failures.append("missing:polymer-lean/lean/lake-manifest.json")
    else:
        poly_mf = json.loads(poly_manifest_p.read_text(encoding="utf-8"))
        if poly_mf.get("packages") != []:
            failures.append(f"polymer_lean_nonempty_packages:{poly_mf.get('packages')}")

    poly_verify_ax_p = REPO_ROOT / "polymer-lean" / "lean" / "VerifyAxioms.lean"
    if not poly_verify_ax_p.is_file():
        failures.append("missing:polymer-lean/lean/VerifyAxioms.lean")
    else:
        poly_ax_lines = [
            ln for ln in poly_verify_ax_p.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("#print axioms ")
        ]
        if len(poly_ax_lines) != 400:
            failures.append(f"polymer_lean_verify_axioms_count:{len(poly_ax_lines)}!=400")

    # Verify all 9 sealed package directories & core files exist
    required_files = (
        "README.md",
        "LICENSE",
        "Makefile",
        "theory-lean/PROTOCOL.md",
        "theory-lean/verify_theory.py",
        "theory-lean/verdict.json",
        "theory-lean/REPORT.md",
        "gl-gauge-theory/LICENSE",
        "gl-gauge-theory/README.md",
        "gl-gauge-theory/verify_gl_gauge.py",
        "gl-gauge-theory/STAGE1_VERDICT.json",
        "gl-gauge-theory/STAGE1_REPORT.md",
        "polymer-lean/LICENSE",
        "polymer-lean/README.md",
        "polymer-lean/verify_polymer_lean.py",
        "polymer-lean/STAGE1_VERDICT.json",
        "polymer-lean/STAGE1_REPORT.md",
        "superposition-grokking/PROTOCOL.md",
        "superposition-grokking/verify_superposition_grokking.py",
        "superposition-grokking/verdict.json",
        "superposition-grokking/REPORT.md",
        "real-llm-tomography/PROTOCOL.md",
        "real-llm-tomography/verify_llm_tomography.py",
        "real-llm-tomography/verdict.json",
        "real-llm-tomography/REPORT.md",
        "platos-key-base-instruct/PROTOCOL.md",
        "platos-key-base-instruct/verify_platos_key.py",
        "platos-key-base-instruct/verdict.json",
        "platos-key-base-instruct/REPORT.md",
        "cross-family-stitching/PROTOCOL.md",
        "cross-family-stitching/verify_cross_family.py",
        "cross-family-stitching/verdict.json",
        "cross-family-stitching/REPORT.md",
        "whitened-platos-key/PROTOCOL.md",
        "whitened-platos-key/verify_whitened_platos_key.py",
        "whitened-platos-key/verdict.json",
        "whitened-platos-key/REPORT.md",
        "simplex-polymer/README.md",
        "simplex-polymer/PROTOCOL.md",
        "simplex-polymer/verify_simplex_polymer.py",
        "simplex-polymer/verdict.json",
        "simplex-polymer/REPORT.md",
        "scripts/generate_paper_assets.py",
        "tests/test_generate_paper_assets.py",
        "paper_assets/manifest.json",
        "paper_assets/table_01_all_arms_scorecard.tex",
        "paper_assets/table_02_formal_lean_axioms.tex",
        "paper_assets/table_03_arm3d_whitened_procrustes.tex",
        "paper_assets/table_04_arm3e_simplex_polymer.tex",
        "paper_assets/fig_01_superposition_vs_sae.svg",
        "paper_assets/fig_01_superposition_vs_sae.pdf",
        "paper_assets/fig_02_real_llm_causal_and_prefix_kv.svg",
        "paper_assets/fig_02_real_llm_causal_and_prefix_kv.pdf",
        "paper_assets/fig_03_whitened_procrustes_closure.svg",
        "paper_assets/fig_03_whitened_procrustes_closure.pdf",
        "paper_assets/fig_04_simplex_polymer_and_lean_axioms.svg",
        "paper_assets/fig_04_simplex_polymer_and_lean_axioms.pdf",
    )
    for rel in required_files:
        if not (REPO_ROOT / rel).is_file():
            failures.append(f"missing_required:{rel}")

    # Pure-stdlib SHA-256 + XML/PDF framing verification of paper_assets/manifest.json
    pa_manifest_p = REPO_ROOT / "paper_assets" / "manifest.json"
    if pa_manifest_p.is_file():
        pa_mf = json.loads(pa_manifest_p.read_text(encoding="utf-8"))
        in_verdicts = pa_mf.get("input_verdicts", {})
        gen_assets = pa_mf.get("generated_assets", {})
        if not isinstance(in_verdicts, dict) or len(in_verdicts) != 9:
            failures.append(f"paper_assets_input_count:{len(in_verdicts) if isinstance(in_verdicts, dict) else 'bad'}")
        else:
            for rel_v, v_meta in in_verdicts.items():
                vp = REPO_ROOT / str(rel_v)
                if not vp.is_file():
                    failures.append(f"paper_assets_missing_input:{rel_v}")
                else:
                    vraw = vp.read_bytes()
                    if isinstance(v_meta, dict):
                        if v_meta.get("bytes") != len(vraw):
                            failures.append(f"paper_assets_input_bytes:{rel_v}")
                        if v_meta.get("sha256") != hashlib.sha256(vraw).hexdigest():
                            failures.append(f"paper_assets_input_sha256:{rel_v}")
        if not isinstance(gen_assets, dict) or len(gen_assets) != 12:
            failures.append(f"paper_assets_output_count:{len(gen_assets) if isinstance(gen_assets, dict) else 'bad'}")
        else:
            for fn, a_meta in gen_assets.items():
                ap = REPO_ROOT / "paper_assets" / str(fn)
                if not ap.is_file():
                    failures.append(f"paper_assets_missing_output:{fn}")
                else:
                    araw = ap.read_bytes()
                    if isinstance(a_meta, dict):
                        if a_meta.get("bytes") != len(araw):
                            failures.append(f"paper_assets_output_bytes:{fn}")
                        if a_meta.get("sha256") != hashlib.sha256(araw).hexdigest():
                            failures.append(f"paper_assets_output_sha256:{fn}")
                    if str(fn).endswith(".svg"):
                        if b"<dc:date>" in araw:
                            failures.append(f"paper_assets_svg_date:{fn}")
                        try:
                            root_el = ET.fromstring(araw.decode("utf-8"))
                            if not root_el.tag.endswith("svg"):
                                failures.append(f"paper_assets_svg_root:{fn}")
                        except ET.ParseError as exc:
                            failures.append(f"paper_assets_svg_xml:{fn}:{exc}")
                    elif str(fn).endswith(".pdf"):
                        if not araw.startswith(b"%PDF-") or b"%%EOF" not in araw[-64:]:
                            failures.append(f"paper_assets_pdf_frame:{fn}")
                        if b"/CreationDate" in araw:
                            failures.append(f"paper_assets_pdf_creation_date:{fn}")

    return {
        "files_checked": files_checked,
        "json_checked": json_checked,
        "py_checked": py_checked,
        "lean_checked": lean_checked,
        "failures": failures,
        "status": "PASS" if len(failures) == 0 else "FAIL",
    }


def main() -> int:
    report = run_hygiene_check()
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
