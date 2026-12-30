"""Summarize the paired records without running a simulator or loading a model."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTCOMES = ("strict", "moderate", "terminal_strict", "terminal16", "distance8", "legal16")


def wilson(k, n):
    p, z = k/n, 1.959963984540054
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0., center-half), min(1., center+half)


def paired_intervals(differences, j):
    rng = np.random.Generator(np.random.PCG64([731905, 2, j]))
    n = len(differences)
    samples = []
    for _ in range(100):
        selected = rng.integers(n, size=(100, n))
        samples.append(differences[selected].mean(axis=1))
    return np.quantile(np.vstack(samples), [.025, .975], axis=0).T


def analyze(data):
    counts = json.loads((data / "yield.json").read_text())
    rows = []
    with np.load(data / "demos.npz") as demos:
        for j, name in enumerate(("heading", "waypoints")):
            c = counts[name]
            r = np.genfromtxt(data / (name + ".csv"), delimiter=",", names=True,
                              dtype=None, encoding="utf8", ndmin=1)
            n = len(r)
            assert n == c["accepted"] == 1024
            assert c["proposals"] == sum(v for k, v in c.items() if k != "proposals")
            assert r["proposal"][-1] == c["proposals"]
            assert np.all(r["source"] == name) and np.all(np.diff(r["proposal"]) > 0)
            a = demos[name]
            assert a.shape == (n, 25, 2) and np.max(abs(a)) <= 1
            assert np.all((r["start_x"]-112)*(r["goal_x"]-112) < 0)
            assert np.all(np.hypot(r["goal_x"]-r["start_x"], r["goal_y"]-r["start_y"]) >= 16)
            assert np.all((r["demo_crossing"] > 0) & (r["demo_crossing"] <= 25))
            flags = {}
            for margin in (10, 0):
                cols = np.column_stack([r[f"r{margin}_{k}"] for k in OUTCOMES])
                assert np.all((cols >= 0) & (cols <= 50)) and np.max(cols[:, 2:4]) <= 1
                strict, mod, ts, tm, d8, l16 = (cols > 0).T
                assert np.all(~strict | (d8 & l16 & mod))
                assert np.all(~ts | (tm & strict)) and np.all(~tm | mod)
                assert np.all(~(d8 | l16) | mod)
                flags[margin] = (cols > 0).astype("i1")
            diff = flags[0] - flags[10]
            ci = paired_intervals(diff, j)
            for i, outcome in enumerate(OUTCOMES):
                row = dict(source=name, outcome=outcome, n=n)
                for margin in (10, 0):
                    hits = int(flags[margin][:, i].sum())
                    lo, hi = wilson(hits, n)
                    for key, val in zip(("hits", "rate", "lo", "hi"), (hits, hits/n, lo, hi)):
                        row[f"r{margin}_{key}"] = val
                row.update(gained=int((diff[:, i] > 0).sum()), lost=int((diff[:, i] < 0).sum()),
                           delta=diff[:, i].mean(), delta_lo=ci[i, 0], delta_hi=ci[i, 1])
                rows.append(row)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, help="Save CSV to a new file")
    args = p.parse_args()
    rows = analyze(args.data)
    if args.out:
        with args.out.open("x", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        with (HERE / "summary.csv").open(encoding="utf8", newline="") as f:
            expected = list(csv.DictReader(f))
        assert len(rows) == len(expected)
        for row, ref in zip(rows, expected):
            assert row.keys() == ref.keys()
            for k, v in row.items():
                if isinstance(v, str):
                    assert v == ref[k]
                else:
                    assert abs(v - float(ref[k])) < 1e-12
        print("Verified summary.csv")
    for row in rows:
        print(row["source"], row["outcome"], row["r10_hits"], row["r0_hits"],
              row["gained"], row["lost"],
              " ".join(f"{100*row[k]:.2f}" for k in ("delta", "delta_lo", "delta_hi")))


if __name__ == "__main__":
    main()
