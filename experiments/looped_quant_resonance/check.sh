#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
sha256sum -c SHA256SUMS
python3 -I -B verify.py --check certificate.json
for mode in "-I -B" "-I -O -B" "-I -B -W error" "-I -O -B -W error"; do
    read -r -a flags <<< "$mode"
    python3 "${flags[@]}" verify.py | cmp - certificate.json
    python3 "${flags[@]}" simulate.py | cmp - panel.json
    python3 "${flags[@]}" controls.py
    python3 "${flags[@]}" mutations.py
done
