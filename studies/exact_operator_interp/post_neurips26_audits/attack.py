"""Each edit has to fail at its specified observation, including under -O."""
import ast
import hashlib
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).with_name("verify.py")
EDITS = [
    ("+ q*s*s*a*b", "+ q*q*s*s*a*b", "variance injection"),
    ("(2-eta/2)/(2-eta)", "(2-eta)/(2-eta)", "sharp cap"),
    ("(hi-z)/(hi-lo)", "(z-lo)/(hi-lo)", "write law"),
    ("if fresh:\n", "if not fresh:\n", "write timing"),
    ("+quadratic[i][j]/q", "+quadratic[i][j]", "lift enumeration"),
    ("i % 2 == 0", "i % 2 == 1", "codebook"),
    ("and any(v)", "and False", "principal minors"),
    ("status = 0", "status = 1", "principal minors"),
    ("2*x*y-h*z", "x*y-h*z", "orthogonality"),
    ("(i & j).bit_count()", "(i | j).bit_count()", "DC convention"),
    ("(pu+pv)*sum", "(pu+pv)*max", "flat box"),
    ("if factor < limit:", "if factor <= limit:", "midpoint"),
    ("if cost <= left:", "if cost < left:", "unit prefix"),
    ("4**c*cost", "4**c", "density trap"),
    ("if j > room:", "if j >= room:", "trap optimum"),
    ("(1 << 224)//i", "(1 << 224)//(i*i)", "unresolved radicals"),
    ("if not condition:", "if False:", "missing refusal"),
    ("and given == encode(expected)", "or given == encode(expected)", "missing refusal"),
]


def reject(fn, label, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc) != label:
            raise RuntimeError(f"expected {label}, observed {exc}") from exc
        return
    raise ValueError("missing refusal")


def hostile(v):
    good = {"status": "PASS", "seed": 1, "q": "1/2", "rows": [1, 2]}
    blob = v["encode"](good)
    v["match"](blob, good)
    bad = [None, b"", b" ", b"null", b"{}", blob[:-1], blob+b"\n", bytearray(blob),
           blob.replace(b"PASS", b"UNKNOWN"), blob.replace(b"1/2", b"2/4"),
           blob.replace(b"1/2", b"01/2"), blob.replace(b"1/2", b"0/0"),
           blob.replace(b":1,", b":true,"), blob.replace(b":1,", b":1.0,"),
           blob.replace(b":1,", b":1,\"seed\":1,"), blob.replace(b"1,2", b"2,1")]
    for key in good:
        bad.append(v["encode"]({k: x for k, x in good.items() if k != key}))
    for x in bad:
        reject(v["match"], "certificate mismatch", x, good)
    for q, eta in ((0, 1), (2, 1), (1, 0), (1, 1)):
        reject(v["cap"], "clamp domain", q, eta)
    for budget in (1, 9):
        reject(v["water"], "water domain", [1], [1], (2, 8), budget)
    reject(v["optimum"], "infeasible DP", [2], (2, 4), [3], v["Loss"]([1], 2, (2, 4)))
    return len(bad)+7


def inventory(sites):
    blob = "\n".join(sorted(sites)).encode()
    if hashlib.sha256(blob).hexdigest() != "f9a098986df9e3440fe8112c650dddc333b8b68abb6e1cc404cbba0fec947b42":
        raise ValueError("guard inventory")


def guards(raw, path):
    # Separate structural tamper checks from semantic formula attacks.
    nodes = [c for c in ast.walk(ast.parse(raw)) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id == "check"]
    sites = [ast.get_source_segment(raw, c) for c in nodes]
    inventory(sites)
    for i, (node, site) in enumerate(zip(nodes, sites)):
        label = node.args[1].value
        others = sites[:i]+sites[i+1:]
        reject(inventory, "guard inventory", others)
        reject(inventory, "guard inventory", others+[site.replace("check(", "check(not ", 1)])
        # Force just this site's condition low, keeping the refusal path intact.
        path.write_text(raw.replace(site, f"check(False, {label!r})"))
        v = runpy.run_path(str(path))
        if label == "arguments":
            reject(v["main"], label)
        elif label == "certificate mismatch":
            reject(v["match"], label, v["encode"]({}), {})
        elif label in ("unresolved ratio", "unresolved radicals"):
            loss = v["Loss"]([1], 1, (2, 4))
            if label == "unresolved ratio":
                reject(loss.ratio, label, (2,), (2,))
            else:
                reject(loss.better, label, (1, (2,)), (1, (2,)))
        else:
            def sample():
                v["tests"]()
                for phase in ("loops", "rotations", "allocations"):
                    v[phase](314, 8)
            reject(sample, label)
    print(len(nodes), "isolated false conditions and guard deletion/inversion pairs rejected")


def main():
    v = runpy.run_path(str(SOURCE))
    print(hostile(v), "negative controls")
    raw = SOURCE.read_text()
    with TemporaryDirectory() as folder:
        path = Path(folder)/"probe.py"
        guards(raw, path)
        for old, new, expected in EDITS:
            if raw.count(old) != 1:
                raise RuntimeError("ambiguous edit "+old)
            path.write_text(raw.replace(old, new))
            variant = runpy.run_path(str(path))
            if expected == "missing refusal":
                reject(hostile, expected, variant)
            else:
                reject(variant["tests"], expected)
            print(repr(old), "killed at", expected)
    print(len(EDITS), "source mutants killed")


if __name__ == "__main__":
    main()
