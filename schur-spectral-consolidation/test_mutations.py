"""Require a specific mathematical failure for each one-line source fault."""
from pathlib import Path
import subprocess
import sys
import tempfile

FAULTS = (
    ("lift = scale(mm(y, tr(u)), -1)", "lift = scale(mm(y, tr(u)), 1)", "fibre sum"),
    ("return p, n, size", "return p, n, size+1", "congruence vs constructed spectrum"),
    ("pivot = add(a, eye, t)", "pivot = a", "surviving mutation old pivot"),
    ("g = diag(Q(1, k), 0)", "g = diag(Q(1, k+1), 0)", "singular pivot"),
    ("mm(inv2(shape), mm(z, z))", "mm(inv2(shape), z)", "gap factorisation"),
    ("(lo > rho)", "(lo >= rho)", "closed tube"),
    ("hi*(m+t)-lo*(upper+t)", "hi*(m+t)-lo*upper", "condition"),
    ("add(h, eye, gamma*a)", "add(h, eye, a)", "filter"),
    ("(1-gamma)**2*a/4-lam", "(1-gamma)**2*a/5-lam", "AM-GM square"),
    ("noise = step**2/12", "noise = step**2/6", "uniform variance"),
    ("optimum = noise/s", "optimum = noise*s", "one more bit"),
    ("(b-a)**3 for a, b", "(b-a)**2 for a, b", "nonuniform rounding integral"),
)


def main():
    sources = list(Path(__file__).parent.glob("verify*consolidation.py"))
    if len(sources) != 1:
        raise ValueError("expected one verifier")
    source = sources[0].read_text(encoding="utf-8")
    flags = ["-I", "-B"] + ["-O"]*sys.flags.optimize
    if "error" in sys.warnoptions:
        flags += ["-W", "error"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"variant.py"
        for old, new, reason in FAULTS:
            if source.count(old) != 1:
                raise ValueError("ambiguous location for "+reason)
            path.write_text(source.replace(old, new), encoding="utf-8")
            result = subprocess.run([sys.executable, *flags, str(path), "--exact"],
                                    text=True, capture_output=True, timeout=30)
            last = result.stderr.strip().splitlines()[-1:]
            if result.returncode != 1 or last != ["ValueError: "+reason]:
                raise ValueError(f"expected {reason}, got {last}")
    print(f"{len(FAULTS)} source mutations rejected at the expected checks")


if __name__ == "__main__":
    main()
