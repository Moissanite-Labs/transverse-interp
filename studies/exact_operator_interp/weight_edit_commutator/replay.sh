#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS

for script in oracle.py verify.py ablation.py; do
    python3 -I -B "$script"
    python3 -I -O -B "$script"
    python3 -I -B -W error "$script"
done

# Require each changed calculation to fail for the specified reason.
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp certificate.json ablation.csv summary.json "$scratch/"
reject() {
    local script=$1 change=$2 marker=$3 rc=0
    sed "$change" "$script" > "$scratch/$script"
    if cmp -s "$script" "$scratch/$script"; then
        echo "unused edit in $script" >&2
        exit 1
    fi
    python3 -I -O -B "$scratch/$script" > "$scratch/log" 2>&1 || rc=$?
    if [[ $rc != 1 ]] || ! grep -Fq "RuntimeError: $marker" "$scratch/log"; then
        cat "$scratch/log" >&2
        exit 1
    fi
    echo "Rejected $script at $marker"
}
reject oracle.py 's/F(7, 5) \* size/F(8, 5) * size/' 'closed forms'
reject verify.py 's/scale(EDITS\[1\], -2)/scale(EDITS[1], -1)/' 'certificate.geometry.energy'
reject verify.py 's/right = minus(d, times/right = combine(d, times/' 'anchor'
reject verify.py 's/if x \* ballot > 0/if x * ballot < 0/' 'certificate.heuristics.trim_sign'
reject verify.py 's/mask\[4\*a + 2\*i + j\]/mask[2*i + j]/' 'certificate.heuristics.dare'
reject verify.py 's/abs(v - a), abs(v)/abs(v - a), -abs(v)/' 'certificate.storage.INT2.signed_first'
reject verify.py 's/x + y + 8\*z/x + y + 4*z/' 'certificate.storage.carry'
reject verify.py 's/range(n)))$/range(n-1)))/' 'one insertion'
reject ablation.py 's/vector\[j\] = -row/vector[j] = row/' 'normal equation'
reject ablation.py 's/test = gram(draws\[12:\]/test = gram(draws[:12]/' 'sample risk'
echo 'PASS 10 negative controls'
