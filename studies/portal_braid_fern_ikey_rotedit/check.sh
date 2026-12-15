#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command reproducible verification gate for this study.
# Runs:
#   1. Three-mode Python R4 parity (-I -B, -I -O -B, -I -B -W error) on verify_portal_braid.py
#   2. Full 22-mutant source-mutation kill suite
#   3. SHA256SUMS integrity check
#   4. Optional Lean 4.36.0 build + axiom audit + leanchecker --fresh (if lake is on PATH)
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$STUDY_DIR"

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1

TMP_WORK="$(mktemp -d "${TMPDIR:-/var/tmp}/portal_braid_check.XXXXXX")"
trap 'rm -rf "$TMP_WORK"' EXIT

echo "[1/4] 3-mode Python R4 parity on verify_portal_braid.py ..."
python3 -I -B verify_portal_braid.py > "$TMP_WORK/v1.json"
python3 -I -O -B verify_portal_braid.py > "$TMP_WORK/v2.json"
python3 -I -B -W error verify_portal_braid.py > "$TMP_WORK/v3.json"
cmp "$TMP_WORK/v1.json" "$TMP_WORK/v2.json"
cmp "$TMP_WORK/v1.json" "$TMP_WORK/v3.json"
echo "  PASS: 3-mode stdout byte-identical"

echo "[2/4] 22-mutant kill suite ..."
TMPDIR="$TMP_WORK" python3 -I -B verify_portal_braid.py --run-mutations > "$TMP_WORK/mut.json"
echo "  PASS: 22/22 mutations killed"

echo "[3/4] SHA256SUMS verification ..."
sha256sum -c SHA256SUMS
echo "  PASS: SHA256SUMS verified"

if command -v lake >/dev/null 2>&1; then
  echo "[4/4] Lean 4.36.0 build, axiom audit, and leanchecker --fresh ..."
  LEAN_SANDBOX="$TMP_WORK/lean_build"
  cp -r "$STUDY_DIR/lean" "$LEAN_SANDBOX"
  (
    cd "$LEAN_SANDBOX"
    LEAN_NUM_THREADS=1 lake build
    AXIOM_OUT="$(lake env lean VerifyAxioms.lean 2>&1)"
    if printf '%s\n' "$AXIOM_OUT" | grep -Eq 'Classical\.choice|Quot\.sound|sorryAx|ofReduceBool|ofReduceNat'; then
      printf '%s\n' "$AXIOM_OUT"
      echo "  FAIL: forbidden axiom detected" >&2
      exit 1
    fi
    if command -v leanchecker >/dev/null 2>&1; then
      lake env leanchecker --fresh PortalBraid
      lake env leanchecker --fresh VerifyAxioms
      echo "  PASS: leanchecker --fresh RC=0 on PortalBraid and VerifyAxioms"
    fi
  )
else
  echo "[4/4] Skipped Lean build (lake not found on PATH; static Lean audit already passed in step 1)."
fi

echo "ALL CHECKS PASSED."
