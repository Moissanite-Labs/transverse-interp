"""Run isolated corruptions and require the specified mathematical failure."""
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

EDITS = [
    ('right % 2 == 0', 'right % 2 == 1', 'rank inversion'),
    ('odd and a == h', 'not odd and a == h', 'erosion midpoint'),
    ('3*4**b*s)', '3*2**b*s)', 'crossover'),
    ('s*l*l*(a-star)', 's*l*(a-star)', 'risk difference'),
    ('Q(z, 2)', 'Q(z, 3)', 'orthogonality'),
    ('Q(2*(energy**2', 'Q(1*(energy**2', 'fourth moment'),
    ('for t in ts if 0 <= t <= 1)/2', 'for t in ts if 0 <= t <= 1)', 'distance'),
    ('gap > (1+abs(x))', 'gap >= (1+abs(x))', 'all feasible menus'),
    ('cost+w*b', 'cost+b', 'all feasible menus'),
    ('(2**b-1)*sum', '(2**b-1)*max', 'minimal width'),
    ('a*u*u', 'a*u', 'Schur'),
    ('e-dot(proposal', 'e+dot(proposal', 'right projection'),
    ('(c-a))**2//4', '(c-a))**2//8', 'rainbow count'),
    ('2*z*by', 'z*by', 'Schur'),
]


def main():
    src = Path(__file__).with_name('verify_braids.py').read_text(encoding='utf8')
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'variant.py'
        for old, new, expected in EDITS:
            if src.count(old) != 1:
                raise ValueError('ambiguous edit '+old)
            path.write_text(src.replace(old, new), encoding='utf8')
            result = run([sys.executable, '-I', '-O', '-B', str(path)],
                         capture_output=True, timeout=60, text=True)
            if result.returncode != 1 or not result.stderr.rstrip().endswith('ValueError: '+expected):
                raise ValueError(f'unexpected outcome {old!r} {result.stderr}')
            print(old, 'rejected by', expected)
    print(len(EDITS), 'source mutations rejected')


if __name__ == '__main__':
    main()
