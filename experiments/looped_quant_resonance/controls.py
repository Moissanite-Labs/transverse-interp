"""Independent numerical and hostile-input tests for the two entry points."""
from fractions import Fraction as F
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE / "verify.py"))
S = runpy.run_path(str(HERE / "simulate.py"))


class Controls(unittest.TestCase):
    def test_original(self):
        self.assertEqual(V["render"](), (HERE / "certificate.json").read_bytes())
        with self.assertRaises(ValueError):
            V["compare"](1, 2, "changed integer")
        with self.assertRaises(ValueError):
            S["paired"](0.1, 0.2)
        S["paired"](1, 1)

    def test_certificate(self):
        cert = json.loads((HERE / "certificate.json").read_bytes())
        V["validate"](cert)
        for field, value in (("total", True), ("total", 0), ("cases", []),
                             ("cases", {"a": True}), ("cases", {False: 0}),
                             ("panel_sha256", "0"*64), ("panel_sha256", [])):
            with self.assertRaises(ValueError):
                V["validate"]({**cert, field: value})
        with self.assertRaises(ValueError):
            V["validate"]({**cert, "extra": 1})
        with self.assertRaises(ValueError):
            V["validate"](None)

    def test_io(self):
        read = V["read_small"]
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "input"
            file.write_bytes(b"x"*1_048_576)
            self.assertEqual(len(read(file)), 1_048_576)
            file.write_bytes(b"x"*1_048_577)
            with self.assertRaises(ValueError):
                read(file)
            link = file.with_name("link")
            link.symlink_to(file)
            with self.assertRaises(OSError):
                read(link)
            ancestor = file.with_name("ancestor")
            ancestor.symlink_to(temp)
            with self.assertRaises(OSError):
                read(ancestor / "input")
            fifo = file.with_name("fifo")
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                read(fifo)
            cmd = [sys.executable, "-I", "-O", "-B", str(HERE / "verify.py"), "--check"]
            file.write_bytes(b'{"total":1,"total":2}')
            result = subprocess.run(cmd + [str(file)], capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr.strip(), b"invalid certificate or witness")

    def test_grids(self):
        for fmt, grid in V["formats"]().items():
            self.assertEqual(grid, tuple(S["GRIDS"][fmt]))
            for i, (lo, hi) in enumerate(zip(grid, grid[1:])):
                for sign in (-1, 1):
                    value = float(sign*(lo+hi)/2)
                    self.assertEqual(S["quant"](value, grid), sign*(hi if i % 2 else lo))
            self.assertEqual(S["quant"](-2, grid), -grid[-1])
        for fmt, grid in S["GRIDS"].items():
            class FixedDraw:
                def __init__(self, i):
                    self.i = i

                def randrange(self, bound):
                    return self.i*bound//4

            value = grid[1]/4
            draws = [S["quant"](value, grid, FixedDraw(i)) for i in range(4)]
            self.assertEqual(sum(draws), grid[1], fmt)

    def test_simulator(self):
        for name in ("normal", "jordan"):
            a, w = S["sample"](91001, 8, name)
            self.assertEqual(S["walsh"](S["walsh"](w)), w)
            for fmt, grid in S["GRIDS"].items():
                paths = S["schedule"](w, grid, 91001, 8)
                self.assertEqual(paths[2][0], paths[3][0])
                self.assertEqual(paths[2], [paths[3][0]]*64)
                self.assertGreater(len(set(map(tuple, paths[3]))), 1)
                for path in paths:
                    self.assertEqual(len(path), 64)
                for eta in (0, F(3, 16)):
                    z = list(map(F, a))
                    for matrix, state in zip(paths[3], S["trajectory"]("linear", a, paths[3], eta)):
                        # Reconstruct a dense rational operator with no packed matvec.
                        z = [(1-eta)*z[i]+sum(F(matrix[2*i+j%2])*z[j]/4
                             for j in range(8) if i//2 == j//2) for i in range(8)]
                        self.assertLess(max(abs(float(u)-v) for u, v in zip(z, state)), 1e-11)
        self.assertEqual(S["winner"]([1, 1, 0]), 0)
        self.assertEqual(S["winner"]([0, 1, 2]), 2)
        self.assertEqual(S["distance"]([3, 0], [0, 4]), 5)
        for loop in S["LOOPS"][1:]:
            anchor = [-1, 1]
            state = next(S["trajectory"](loop, anchor, [[0]*4], 0))
            if loop.endswith("relu"):
                self.assertEqual(state, [-0.75, 1])
            else:
                self.assertAlmostEqual(state[1]-state[0], 1.75)
                self.assertLess(state[0], -0.75)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result = unittest.TestResult()
    suite.run(result)
    for test, detail in result.errors + result.failures:
        print(test, detail, file=sys.stderr)
    print("control suites", result.testsRun)
    sys.exit(int(not result.wasSuccessful()))
