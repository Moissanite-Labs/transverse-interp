#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated Test Suite for Deterministic Paper Asset Generator (`scripts/generate_paper_assets.py`).

Enforces:
  1. Zero bare `assert` statements across `scripts/generate_paper_assets.py` and this test module.
  2. Exact numeric parity between generated LaTeX tables (`table_01..04.tex`) and the 9 committed
     authoritative JSON verdict files.
  3. Valid SVG XML roots + PDF `%PDF-` / `%%EOF` framing + zero dynamic timestamps across all 4 figures.
  4. Bit-for-bit identical output across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
  5. `--check` mode pass on committed `paper_assets/` and fail-closed tamper rejection on byte mutations,
     unexpected files, and symlinked outputs.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_SCRIPT = REPO_ROOT / "scripts" / "generate_paper_assets.py"
COMMITTED_ASSETS_DIR = REPO_ROOT / "paper_assets"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("generate_paper_assets", GEN_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec from {GEN_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PaperAssetsGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen = _load_generator_module()
        cls.verdicts, cls.input_manifest = cls.gen.load_all_9_verdicts(REPO_ROOT)

    def test_01_zero_bare_asserts_and_only_9_authoritative_inputs(self) -> None:
        for py_path in (GEN_SCRIPT, Path(__file__).resolve()):
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    self.fail(f"Forbidden bare assert in {py_path}:{node.lineno}")
        self.assertEqual(len(self.gen.AUTHORITATIVE_VERDICT_PATHS), 9)
        self.assertEqual(len(self.input_manifest), 9)

    def test_02_committed_paper_assets_check_passes(self) -> None:
        summary = self.gen.check_committed_assets(COMMITTED_ASSETS_DIR, repo_root=REPO_ROOT)
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["checked_files"], 13)

    def test_03_latex_tables_numeric_parity_with_parsed_verdicts(self) -> None:
        t1 = (COMMITTED_ASSETS_DIR / "table_01_all_arms_scorecard.tex").read_text(encoding="utf-8")
        t2 = (COMMITTED_ASSETS_DIR / "table_02_formal_lean_axioms.tex").read_text(encoding="utf-8")
        t3 = (COMMITTED_ASSETS_DIR / "table_03_arm3d_whitened_procrustes.tex").read_text(encoding="utf-8")
        t4 = (COMMITTED_ASSETS_DIR / "table_04_arm3e_simplex_polymer.tex").read_text(encoding="utf-8")

        for tbl_name, tbl_txt in (("t1", t1), ("t2", t2), ("t3", t3), ("t4", t4)):
            self.assertNotIn("\r", tbl_txt, f"CRLF found in {tbl_name}")
            self.assertIn("\\toprule", tbl_txt)
            self.assertIn("\\midrule", tbl_txt)
            self.assertIn("\\bottomrule", tbl_txt)

        # Table 2: verify exact Lean declaration & axiom sums from the 3 sealed formal JSONs
        v1_live = self.verdicts["theory_lean"]["lean_core"]["live_audit"]
        v4_live = self.verdicts["gl_gauge_theory"]["lean_live_audit"]
        vp_live = self.verdicts["polymer_lean"]["lean_live_audit"]
        tot_decls = (
            int(v1_live["total_decls_checked"])
            + int(v4_live["audited_decls"])
            + int(vp_live["audited_decls"])
        )
        tot_zero = (
            int(v1_live["zero_axioms_count"])
            + int(v4_live["zero_axiom_decls"])
            + int(vp_live["zero_axiom_decls"])
        )
        self.assertEqual(tot_decls, 906)
        self.assertIn(f"\\textbf{{{tot_decls}}}", t2)
        self.assertIn(f"\\textbf{{{tot_zero}}}", t2)

        # Table 3: verify every pair's NMSE(W_white) and gap closure from whitened-platos-key/verdict.json
        g1 = self.verdicts["whitened_platos_key"]["payload"]["g1_whitened_procrustes_by_pair"]
        for pkey, row in g1.items():
            w_nmse_str = f"{float(row['mean_test_nmse']['whitened_procrustes']):.4f}"
            clos_str = f"{float(row['nmse_gap_closure_white']) * 100.0:.2f}\\%"
            self.assertIn(w_nmse_str, t3, f"Missing W_white NMSE for {pkey}")
            self.assertIn(clos_str, t3, f"Missing closure % for {pkey}")

        # Table 4: verify E2a synthetic TDT F1, FLOP ratio, E2b Had.16.3 drop, and G4 token count
        v3e = self.verdicts["simplex_polymer"]
        tdt_f1_str = f"F_1={float(v3e['e2_summary']['e2a_synthetic_relu']['tdt_f1']):.4f}"
        had_drop_str = f"{float(v3e['e2_summary']['gemma4_had163_warp']['cr_peak_rel_drop']) * 100.0:.2f}\\%"
        tok_str = f"{int(v3e['runtime_summary']['total_gpu_tokens_processed']):,}"
        self.assertIn(tdt_f1_str, t4)
        self.assertIn(had_drop_str, t4)
        self.assertIn(tok_str, t4)

        # Table 1: verify cross-arm headline numbers
        d16_r2 = self.verdicts["superposition_grokking"]["summary_2a"]["a1_core_summary"]["d16_m32_r2"]["methods"]
        self.assertIn(f"F_1={float(d16_r2['transverse_2nd_order']['f1_95']['mean']):.3f}", t1)

    def test_04_svg_and_pdf_well_formed_and_timestamp_free(self) -> None:
        fig_stems = (
            "fig_01_superposition_vs_sae",
            "fig_02_real_llm_causal_and_prefix_kv",
            "fig_03_whitened_procrustes_closure",
            "fig_04_simplex_polymer_and_lean_axioms",
        )
        for stem in fig_stems:
            svg_bytes = (COMMITTED_ASSETS_DIR / f"{stem}.svg").read_bytes()
            self.assertNotIn(b"\r", svg_bytes)
            self.assertNotIn(b"<dc:date>", svg_bytes)
            root = ET.fromstring(svg_bytes.decode("utf-8"))
            self.assertTrue(root.tag.endswith("svg"), f"Invalid SVG root tag {root.tag} in {stem}.svg")

            pdf_bytes = (COMMITTED_ASSETS_DIR / f"{stem}.pdf").read_bytes()
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"), f"Invalid PDF header in {stem}.pdf")
            self.assertIn(b"%%EOF", pdf_bytes[-64:], f"Missing %%EOF trailer in {stem}.pdf")
            self.assertNotIn(b"/CreationDate", pdf_bytes, f"Dynamic /CreationDate leaked into {stem}.pdf")

    def test_05_manifest_integrity_and_digest_matching(self) -> None:
        manifest_raw = (COMMITTED_ASSETS_DIR / "manifest.json").read_bytes()
        manifest = self.gen.parse_json_strict(manifest_raw, "manifest.json")
        self.assertEqual(manifest["input_verdict_count"], 9)
        self.assertEqual(manifest["generated_asset_count"], 12)
        for rel_posix, info in manifest["input_verdicts"].items():
            disk_raw = (REPO_ROOT / rel_posix).read_bytes()
            self.assertEqual(info["bytes"], len(disk_raw))
            self.assertEqual(info["sha256"], self.gen.sha256_hex(disk_raw))
        for fname, info in manifest["generated_assets"].items():
            disk_raw = (COMMITTED_ASSETS_DIR / fname).read_bytes()
            self.assertEqual(info["bytes"], len(disk_raw))
            self.assertEqual(info["sha256"], self.gen.sha256_hex(disk_raw))

    def test_06_three_mode_cli_bit_for_bit_determinism(self) -> None:
        modes = (
            ["-I", "-B"],
            ["-I", "-O", "-B"],
            ["-I", "-B", "-W", "error"],
        )
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"}
        mode_snapshots: list[dict[str, bytes]] = []
        mode_stdouts: list[str] = []

        for flags in modes:
            with tempfile.TemporaryDirectory(prefix="test_3mode_") as td:
                out_dir = Path(td) / "out_assets"
                cmd = [sys.executable, *flags, str(GEN_SCRIPT), "--out-dir", str(out_dir)]
                proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    self.fail(f"Generator failed under {flags}: stderr={proc.stderr}")
                mode_stdouts.append(proc.stdout)
                snap = {fn: (out_dir / fn).read_bytes() for fn in self.gen.EXPECTED_ASSET_FILENAMES}
                mode_snapshots.append(snap)

                chk_cmd = [sys.executable, *flags, str(GEN_SCRIPT), "--out-dir", str(out_dir), "--check"]
                chk_proc = subprocess.run(chk_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
                self.assertEqual(chk_proc.returncode, 0, f"--check failed under {flags}: {chk_proc.stderr}")

        self.assertEqual(mode_stdouts[0], mode_stdouts[1])
        self.assertEqual(mode_stdouts[0], mode_stdouts[2])
        for fn in self.gen.EXPECTED_ASSET_FILENAMES:
            self.assertEqual(mode_snapshots[0][fn], mode_snapshots[1][fn], f"-O byte drift in {fn}")
            self.assertEqual(mode_snapshots[0][fn], mode_snapshots[2][fn], f"-W error byte drift in {fn}")
            self.assertEqual(mode_snapshots[0][fn], (COMMITTED_ASSETS_DIR / fn).read_bytes(), f"Committed drift in {fn}")

    def test_07_negative_tamper_controls_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_tamper_") as td:
            tamper_dir = Path(td) / "paper_assets"
            tamper_dir.mkdir(parents=True)
            for fn in self.gen.EXPECTED_ASSET_FILENAMES:
                (tamper_dir / fn).write_bytes((COMMITTED_ASSETS_DIR / fn).read_bytes())

            # Control A: 1-byte mutation in a generated table is caught by --check
            t1_path = tamper_dir / "table_01_all_arms_scorecard.tex"
            orig_t1 = t1_path.read_bytes()
            t1_path.write_bytes(orig_t1 + b"% tamper\n")
            with self.assertRaises(self.gen.AssetError) as ctx_a:
                self.gen.check_committed_assets(tamper_dir, repo_root=REPO_ROOT)
            self.assertEqual(ctx_a.exception.code, "CHECK_BYTE_MISMATCH")
            t1_path.write_bytes(orig_t1)

            # Control B: unexpected extra file in paper_assets/ is rejected
            extra = tamper_dir / "stray_untracked.txt"
            extra.write_text("stray\n", encoding="utf-8")
            with self.assertRaises(self.gen.AssetError) as ctx_b:
                self.gen.check_committed_assets(tamper_dir, repo_root=REPO_ROOT)
            self.assertEqual(ctx_b.exception.code, "CHECK_FILE_SET_MISMATCH")
            extra.unlink()

            # Control C: symlink file inside paper_assets/ is rejected
            t2_path = tamper_dir / "table_02_formal_lean_axioms.tex"
            t2_backup = Path(td) / "backup_t2.tex"
            t2_backup.write_bytes(t2_path.read_bytes())
            t2_path.unlink()
            t2_path.symlink_to(t2_backup)
            with self.assertRaises(self.gen.AssetError) as ctx_c:
                self.gen.check_committed_assets(tamper_dir, repo_root=REPO_ROOT)
            self.assertEqual(ctx_c.exception.code, "IO_SYMLINK_FILE")
            t2_path.unlink()
            t2_path.write_bytes(t2_backup.read_bytes())

            # Control D: ancestor directory symlink in path walk is rejected (even on VFS where O_NOFOLLOW is ignored on dirs)
            sym_parent = Path(td) / "symlink_parent"
            sym_parent.symlink_to(tamper_dir)
            with self.assertRaises(self.gen.AssetError) as ctx_d:
                self.gen.read_regular_bytes(sym_parent / "manifest.json")
            self.assertEqual(ctx_d.exception.code, "IO_SYMLINK_ANCESTOR")


if __name__ == "__main__":
    unittest.main()
