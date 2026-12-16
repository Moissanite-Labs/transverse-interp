"""Each independent source change must trip its intended check under optimisation."""

from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory


EDITS = (
    ("left < right", "left <= right", "strict activity"),
    ("F(dist, 2)", "F(dist, 1)", "joint radius"),
    ("scale*h*sign", "0", "attainment"),
    ("(l+r)/2, \"midpoint\"", "(l+r)/3, \"midpoint\"", "midpoint"),
    ("(x-y)*(y-z)*(z-x)", "(x-y)*(y-z)", "collision"),
    ('no = decode("000 012 102")', 'no = decode("000 012 021")', "Gram twins"),
    ("(606, 25)", "(607, 25)", "balanced cell restrictions"),
    ("1/(1+m)-t**4/gap", "1/(1+m)", "relaxed minimum"),
    ("dt == [t*t*x", "dt == [t*x", "reflected deviations"),
    ("z[j]-z[j+k]", "z[j]+z[j+k]", "energy"),
    ("F(2*(S*S-sum", "F(3*(S*S-sum", "Walsh fourth moment"),
    ("sum(dist.values())-dist[sink]", "sum(dist.values())", "reset threshold"),
    ("(n-1)**2, group", "(n-1)**2-1, group", "reset threshold"),
)


def main():
    source = Path(__file__).with_name("verify_bounds.py").read_text(encoding="utf-8")
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        target = Path(folder)/"variant.py"
        for old, new, reason in EDITS:
            if source.count(old) != 1:
                raise ValueError("ambiguous edit " + old)
            target.write_text(source.replace(old, new), encoding="utf-8")
            trial = run([sys.executable, "-I", "-O", "-B", str(target)],
                        capture_output=True, text=True, timeout=60)
            if trial.returncode != 1 or not trial.stderr.rstrip().endswith("Failure: " + reason):
                raise RuntimeError(f"unexpected result for {old!r} {trial.stderr}")
    print(f"{len(EDITS)} source mutations rejected")


if __name__ == "__main__":
    main()
