#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin="${PYTHON:-python3}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
scripts=(verify*consolidation.py)
test "${#scripts[@]}" -eq 1
sha256sum -c SHA256SUMS
run_mode() {
    local mode="$1"
    shift
    "$python_bin" "$@" "${scripts[0]}" --write "$work/$mode.json" > "$work/$mode.log"
    "$python_bin" "$@" test_mutations.py >> "$work/$mode.log"
}
run_mode isolated -I -B
run_mode optimised -I -O -B
run_mode warnings -I -B -W error
for mode in optimised warnings; do
    cmp "$work/isolated.json" "$work/$mode.json"
    cmp "$work/isolated.log" "$work/$mode.log"
done
"$python_bin" -I -B "${scripts[0]}"
tail -n 1 "$work/isolated.log"
sha256sum "$work/isolated.json" | cut -d ' ' -f 1
