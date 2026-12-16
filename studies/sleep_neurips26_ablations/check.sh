#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Deterministic local verification gate for studies/sleep_neurips26_ablations/.
# Runs 3-mode Python parity (-I -B, -I -O -B, -I -B -W error), mutation kill
# suite, SHA256SUMS integrity check, and (when lake + leanchecker are available)
# out-of-tree Pure-Init Lean 4 build + axiom audit + leanchecker --fresh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

cd "$SCRIPT_DIR"

echo "[1/4] 3-mode Python parity check (-I -B, -I -O -B, -I -B -W error)..."
"$PY" -I -B verify_sleep_neurips26_ablations.py > "$TMP_WORK/r4_1.out"
"$PY" -I -O -B verify_sleep_neurips26_ablations.py > "$TMP_WORK/r4_2.out"
"$PY" -I -B -W error verify_sleep_neurips26_ablations.py > "$TMP_WORK/r4_3.out"
cmp -s "$TMP_WORK/r4_1.out" "$TMP_WORK/r4_2.out"
cmp -s "$TMP_WORK/r4_1.out" "$TMP_WORK/r4_3.out"
echo "  PASS (byte-identical across all 3 modes)"

echo "[2/4] Adversarial mutation kill suite..."
"$PY" -I -B -W error verify_sleep_neurips26_ablations.py --run-mutations
echo "  PASS"

echo "[3/4] SHA256SUMS verification..."
if [ -f SHA256SUMS ]; then
  sha256sum -c SHA256SUMS
  echo "  PASS"
else
  echo "  FAIL: SHA256SUMS missing"
  exit 1
fi

echo "[4/4] Pure-Init Lean 4 out-of-tree verification..."
if command -v lake >/dev/null 2>&1; then
  cp -a "$SCRIPT_DIR/lean" "$TMP_WORK/lean_build"
  (
    cd "$TMP_WORK/lean_build"
    LEAN_NUM_THREADS=1 lake build
    lake env lean VerifyAxioms.lean > "$TMP_WORK/axioms.out"
    if grep -E 'depends on axioms:|sorryAx|Classical\.choice|Lean\.ofReduceBool|Lean\.trustCompiler' "$TMP_WORK/axioms.out"; then
      echo "  FAIL: non-empty axiom dependency detected"
      exit 1
    fi
    ZERO_COUNT="$(grep -c 'does not depend on any axioms' "$TMP_WORK/axioms.out")"
    if [ "$ZERO_COUNT" -lt 37 ]; then
      echo "  FAIL: expected >= 37 zero-axiom declarations, got $ZERO_COUNT"
      exit 1
    fi
    echo "  Verified $ZERO_COUNT zero-axiom declarations ([])"
    if command -v leanchecker >/dev/null 2>&1; then
      lake env leanchecker --fresh SleepAblations
    fi
  )
  echo "  PASS"
else
  echo "  SKIP (lake not on PATH)"
fi
