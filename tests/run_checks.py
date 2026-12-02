#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-stdlib offline verification harness for Transverse Interp.

Supports isolated Lean 4.36.0 kernel replay + 191-decl axiom audit and 3-mode
isolated Python parity (-I -B -W error, -I -B, -I -O -B) across all four arms.
Zero external dependencies and zero bare assert statements.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
ISOLATED_MODES = (
    ("-I", "-B", "-W", "error"),
    ("-I", "-B"),
    ("-I", "-O", "-B"),
)


def _run_3mode(script_rel: str, args: list[str], extra_env: dict[str, str] | None = None) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)

    script_path = str(REPO_ROOT / script_rel)
    outputs: list[str] = []
    for flags in ISOLATED_MODES:
        proc = subprocess.run(
            [sys.executable, *flags, script_path, *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"FAIL ({' '.join(flags)}): {script_rel} {' '.join(args)}\n")
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        outputs.append(proc.stdout)

    if not (outputs[0] == outputs[1] == outputs[2]):
        sys.stderr.write(f"FAIL: 3-mode isolated parity mismatch on {script_rel} {' '.join(args)}\n")
        raise SystemExit(1)
    return outputs[0]


def cmd_lean() -> int:
    home = os.path.expanduser("~")
    clean_path = f"{home}/.elan/bin:/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", "")
    env = {
        "PATH": clean_path,
        "HOME": home,
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory(prefix="transverse_dag_lean_") as td:
        dst = Path(td) / "lean"
        shutil.copytree(REPO_ROOT / "theory-lean" / "lean", dst)

        print("==> Building TransverseDAG in isolated Lean 4.36.0 workspace...")
        r1 = subprocess.run(["lake", "build"], cwd=str(dst), env=env, capture_output=True, text=True)
        sys.stdout.write(r1.stdout + r1.stderr)
        if r1.returncode != 0 or "warning:" in (r1.stdout + r1.stderr).lower():
            sys.stderr.write("ERROR: Lean build failed or emitted warnings.\n")
            return 1

        print("==> Replaying kernel environment via leanchecker --fresh TransverseDAG...")
        r2 = subprocess.run(
            ["lake", "env", "leanchecker", "--fresh", "TransverseDAG"],
            cwd=str(dst),
            env=env,
            capture_output=True,
            text=True,
        )
        if r2.returncode != 0:
            sys.stderr.write(r2.stdout + r2.stderr)
            return r2.returncode

        print("==> Auditing kernel axioms across all 191 explicit declarations...")
        r3 = subprocess.run(
            ["lake", "env", "lean", "VerifyAxioms.lean"],
            cwd=str(dst),
            env=env,
            capture_output=True,
            text=True,
        )
        if r3.returncode != 0:
            sys.stderr.write(r3.stdout + r3.stderr)
            return r3.returncode

        lines = [ln for ln in r3.stdout.splitlines() if ln.strip()]
        if len(lines) != 191:
            sys.stderr.write(f"ERROR: expected 191 axiom lines, got {len(lines)}\n")
            return 1
        for bad in ("Classical.choice", "sorryAx", "ofReduceBool", "ofReduceNat", "trustCompiler"):
            if any(bad in ln for ln in lines):
                sys.stderr.write(f"ERROR: forbidden axiom {bad} detected in VerifyAxioms output\n")
                return 1
        print(f"PASS: 191/191 explicit declarations verified (0 Classical.choice, 0 sorryAx, 0 bv_decide).")
    return 0


def cmd_test_hygiene() -> int:
    out = _run_3mode("tests/test_repo_hygiene.py", [])
    sys.stdout.write(out)
    return 0


def cmd_test_theory() -> int:
    out = _run_3mode("theory-lean/verify_theory.py", ["--test"])
    sys.stdout.write(out)
    return 0


def cmd_verify_theory() -> int:
    home = os.path.expanduser("~")
    path_env = {"PATH": f"{home}/.elan/bin:" + os.environ.get("PATH", "")}
    for mode in ("--check", "--test"):
        out = _run_3mode("theory-lean/verify_theory.py", [mode], extra_env=path_env)
        sys.stdout.write(out)
    return 0


def cmd_verify_arms() -> int:
    targets = (
        ("superposition-grokking/verify_superposition_grokking.py", ["--check", "--test"]),
        ("real-llm-tomography/verify_llm_tomography.py", ["--check", "--test", "--cpu-selftest"]),
        ("platos-key-base-instruct/verify_platos_key.py", ["--check", "--test", "--cpu-selftest"]),
    )
    for script_rel, args in targets:
        out = _run_3mode(script_rel, args)
        print(f"PASS 3x -I bit-identical: {script_rel} ({len(out)} B)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transverse Interp verification runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lean", action="store_true")
    group.add_argument("--test-hygiene", action="store_true")
    group.add_argument("--test-theory", action="store_true")
    group.add_argument("--verify-theory", action="store_true")
    group.add_argument("--verify-arms", action="store_true")
    args = parser.parse_args(argv)

    if args.lean:
        return cmd_lean()
    if args.test_hygiene:
        return cmd_test_hygiene()
    if args.test_theory:
        return cmd_test_theory()
    if args.verify_theory:
        return cmd_verify_theory()
    if args.verify_arms:
        return cmd_verify_arms()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
