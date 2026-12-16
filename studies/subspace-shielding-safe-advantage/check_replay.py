"""Independent benchmark reconstruction. Read the artifact as data only."""
from decimal import Decimal as Dec, localcontext
from fractions import Fraction as Q
from itertools import accumulate
from bisect import bisect_right
from pathlib import Path
from random import Random
import json


def compare(name, observed, stored):
    if observed != {k: Q(v) for k, v in stored.items()}:
        raise ValueError((name, observed, stored))


def dense(seed, expected):
    stream = Random(seed)
    draws = [tuple(1 if stream.getrandbits(1) else -1 for _ in range(64)) for _ in range(20)]
    keys, values = draws[0::2], draws[1::2]
    independent = Random(100000+seed)
    phase = [1 if independent.getrandbits(1) else -1 for _ in range(64)]
    rows = independent.sample(range(64), 16)
    # Construct the whole random projector in units of 1/64.
    projector = [[phase[i]*phase[j]*sum((-1)**((r & (i ^ j)).bit_count()) for r in rows)
                  for j in range(64)] for i in range(64)]
    for arm in ("right", "triangular", "two_sided", "raw", "random"):
        matrix = [[0]*64 for _ in range(64)]
        at_write = []
        peak = immediate = 0

        def apply(k):
            return [sum(v if x == 1 else -v for v, x in zip(row, k, strict=True)) for row in matrix]

        for k, v in zip(keys, values, strict=True):
            before = apply(k)
            rkey = [64*k[i]-sum(a*b for a,b in zip(k,line,strict=True))
                    for i,line in enumerate(projector)]
            for i in range(64):
                for j in range(64):
                    if arm == "two_sided" and min(i, j) < 16:
                        continue
                    if arm == "right" and j < 16:
                        continue
                    if arm == "triangular" and i >= 16 > j:
                        continue
                    matrix[i][j] += v[i]*(rkey[j] if arm == "random" else 64*k[j])
            at_write.append(apply(k))
            immediate += sum((x-y-4096*z)**2 for x,y,z in zip(at_write[-1], before, v, strict=True))
            drift = sum(x*x for row in matrix for x in row[:16])
            peak = max(peak,drift)
        leak = sum(x*x for row in matrix[16:] for x in row[:16])
        last = [apply(k) for k in keys]
        change = sum((x-y)**2 for i in range(9) for x,y in zip(last[i], at_write[i], strict=True))
        error = sum((x-4096*y)**2 for i in range(10) for x,y in zip(last[i], values[i], strict=True))
        compare((seed,arm), dict(change=Q(change,9*64*4096**2), drift=Q(drift,16*4096**2),
                peak=Q(peak,16*4096**2), leakage=Q(leak,16*4096**2),
                fidelity=1-Q(error,640*4096**2), isolated=1-Q(immediate,640*4096**2)),expected[arm])


def multiplicative(seed, expected):
    bins = 2**48
    for arm in ("centred", "safe", "cap"):
        stream = Random(seed+200000)
        unnormalized = list(map(Dec,(12,3,1)))
        hist = []
        solved = []
        positive = rises = 0

        def distribution():
            boundaries = [int(x*bins/sum(unnormalized)) for x in accumulate(unnormalized[:2])]
            return boundaries, [boundaries[0],boundaries[1]-boundaries[0],bins-boundaries[1]]

        edges, probs = distribution()
        for _ in range(160):
            actions = [bisect_right(edges, stream.getrandbits(48)) for _ in range(8)]
            rewards = [(0,3,4)[x] for x in actions]
            gradient = [0]*3
            for r,a in zip(rewards,actions,strict=True):
                w = r*8-sum(rewards)
                if arm == "safe" and a != 2 and w > 0:
                    w = 0
                if arm == "cap" and abs(w) > 8:
                    w = 8 if w > 0 else -8
                positive += a != 2 and w > 0
                hist.append(w)
                for j in range(3):
                    gradient[j] += w*(bins*(a == j)-probs[j])
            for j in range(3):
                unnormalized[j] *= (Dec(gradient[j])/(bins*256)).exp()
            prev = probs[1]
            edges, probs = distribution()
            rises += probs[1] > prev
            solved.append(probs[2])
        crossing = next((i for i,x in enumerate(solved,1) if 5*x >= 4*bins),161)
        compare((seed,arm),dict(wrong=Q(sum(probs[:2]),bins), format=Q(probs[1],bins),
                format_rises=rises, positive_wrong=positive, correct_auc=Q(sum(solved),160*bins),
                first80=crossing,hit=int(crossing<=160),
                coefficient_variance=Q(sum(w*w for w in hist),1280*1024)-Q(sum(hist),1280*32)**2),
                expected[arm])


def main():
    data = json.loads(Path(__file__).with_name("CERT.json").read_text())
    with localcontext() as context:
        context.prec = 70
        for section, test in (("edits", dense), ("policy", multiplicative)):
            table = data[section]["seeds"]
            if set(table) != set(map(str,range(41001,41021))):
                raise ValueError("seed coverage")
            for seed, row in table.items():
                test(int(seed),row)
            for arm, row in data[section]["means"].items():
                compare(arm,{k: sum(Q(sample[arm][k]) for sample in table.values())/20 for k in row},row)
    print("PASS 100 dense edit runs and 60 multiplicative policy runs")


if __name__ == "__main__":
    main()
