"""Summarise a replayed certificate, with the file keys serving as a row index."""
import json
from fractions import Fraction as F
from pathlib import Path


def scientific(q):
    if not q:
        return "0"
    e = 0
    while q >= 10:
        q /= 10
        e += 1
    while q < 1:
        q *= 10
        e -= 1
    return f"{int(q)}.{int(q*1000) % 1000:03d}e{e}"


def main():
    data = json.loads(Path(__file__).with_name("certificate.json").read_bytes())
    first = next(iter(data.values()))
    for grid, arms in first["loop"].items():
        print(grid, "full paired variance unstable equal outside outside8 outside16 outside32")
        for arm in arms:
            vals = [v["loop"][grid][arm] for v in data.values()]
            means = [scientific(sum(F(row[j]) for row in vals)/len(vals)) for j in range(3)]
            print(arm, *means, sum(F(v[3]) > 1 for v in vals), sum(F(v[3]) == 1 for v in vals),
                  sum(v[4] for v in vals), *(sum(v["loop"][grid][arm][4] for k, v in data.items()
                                                  if k.endswith("/"+d)) for d in ("8", "16", "32")))
    for grid, arms in first["rotation"].items():
        print(grid, "neg singular PD lost largerBox lowerPeak flatSuppressed centredLower reversal")
        for arm in arms:
            vals = [v["rotation"][grid][arm] for v in data.values()]
            print(arm, *(sum(v[0] == j for v in vals) for j in (-1, 0, 1)),
                  *(sum(v[j] for v in vals) for j in (1, 3, 4, 6, 7, 8)))
    print("budget n overflow excess floorSlack greedySlack dpSlack greedyLosses",
          "maxNear maxFloor maxGreedy maxUniform")
    for tag in ("rank", "shuffle"):
        for beta in ("1/2", "1", "2", "4", "all"):
            rows = {k+"/"+key: v for k, r in data.items() for key, v in r["budget"].items()
                    if key.startswith(tag+"/") and (beta == "all" or key[1+len(tag):-4] == beta)}
            vals = list(rows.values())
            print(tag, beta, len(vals), sum(v[0] < 0 for v in vals),
                  sum(max(-v[0], 0) for v in vals), *(sum(v[i] for v in vals) for i in (1, 2, 3)),
                  sum(v[12] for v in vals),
                  *(max(v[i] or 0 for v in vals) for i in (4, 5, 6, 7)))
            if beta == "all":
                key = max(rows, key=lambda k: rows[k][6])
                print("largest", key, rows[key])


if __name__ == "__main__":
    main()
