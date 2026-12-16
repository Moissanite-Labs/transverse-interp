"""Mutate mathematical expressions and every Boolean connective in the two modules."""
import ast
from pathlib import Path
import runpy
import tempfile

HERE = Path(__file__).resolve().parent
EDITS = (
    ("a*e+b*g", "a*e-b*g"),
    ("u*x-v*w", "u*x+v*w"),
    ("abs(a[0]+a[3]) < 1+d", "abs(a[0]+a[3]) <= 1+d"),
    ("d < 1", "d <= 1"),
    ("p = mul(x, p)", "p = mul(p, x)"),
    ("power(b, t-1-j)", "power(a, t-1-j)"),
    ("comb(t, 3)", "comb(t, 2)"),
    ("mul(mul(e, s), transpose(e))", "Z"),
    ("i % 2))", "(i+1) % 2))"),
    ("return t\n", "return t+1\n"),
    ("abs(u)*(i+j)", "abs(u)*max(i,j)"),
    ("(-1)**j*eps", "eps"),
    ("m = (-1, 1, 1, 1)", "m = (1, 1, 1, 1)"),
    ("if t % 2 == 0:", "if t % 2 == 1:"),
    ("stored/3, b - stored/3", "stored/2, b - stored/3"),
    ("delta/4", "delta/2"),
    ("1/(1-q)-1/(1-b)", "1/(1-q)+1/(1-b)"),
    ("(q-b)/(1-q)**2", "(q-b)/(1-q)"),
)


def mutants(text):
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp):
            old = node.op
            node.op = ast.Or() if isinstance(old, ast.And) else ast.And()
            yield node.lineno, ast.unparse(tree)
            node.op = old


def run():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "probe.py"
        fixture = dest.with_name("panel.json")
        fixture.write_bytes(b"{}")

        def probe(source, simulation=False):
            dest.write_text(source, encoding="utf-8")
            module = runpy.run_path(str(dest))
            if simulation:
                update = module["update_first"]
                return [update(65, 0, [0, 1], 1), update(2, 3, [1, 0], 1)] == [65, 2]
            try:
                module["witness_counts"]()
            except ValueError as exc:
                if "expected" in str(exc):
                    return False
                raise
            try:
                return module["read_small"](fixture) == b"{}"
            except FileNotFoundError:
                return False

        count = 0
        for name in ("verify", "simulate"):
            text = (HERE / (name + ".py")).read_text(encoding="utf-8")
            if not probe(ast.unparse(ast.parse(text)), name == "simulate"):
                raise ValueError("unmodified control rejected")
            for line, body in mutants(text):
                if probe(body, name == "simulate"):
                    raise ValueError(f"survived {name} line {line}")
                count += 1
            if name == "verify":
                for old, new in EDITS:
                    if old not in text:
                        raise ValueError(f"missing site {old}")
                    if probe(text.replace(old, new, 1)):
                        raise ValueError(f"survived {old}")
        print("rejected", len(EDITS), "equation edits and", count, "Boolean mutations")


if __name__ == "__main__":
    run()
