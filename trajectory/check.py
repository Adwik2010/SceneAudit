"""Check all plotted means and the outcome archive without recomputing bootstrap intervals."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

from score import HERE, POLICIES, both


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extension", type=Path, default=HERE.parent/"extension")
    args = cli.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    import room_blind as rb
    with np.load(HERE/"inputs.npz") as f:
        data = dict(f)
    with np.load(HERE/"outcomes.npz") as f:
        np.testing.assert_array_equal(f["policies"], POLICIES)
        draw = f["draw"]
        hit = np.unpackbits(f["hits"], axis=-1, count=50)
    np.testing.assert_array_equal(data["row"][draw], rb.load(rb.OUT, "confirmation")["idx"])
    with (HERE/"curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1800
    _, groups, sizes = np.unique(data["episode"], return_inverse=True, return_counts=True)
    assert len(groups) == 134345 and (len(sizes), min(sizes), max(sizes)) == (1990,7,76)
    for metric, flags in [("at", hit), ("by", np.maximum.accumulate(hit, axis=2))]:
        for weight, aggregate in [("draw", flags[draw]), ("episode", flags), ("window", flags)]:
            totals = aggregate.sum(0).astype("i8")
            means = aggregate.mean(0)
            if weight == "episode":
                means = np.average(flags, axis=0, weights=1/sizes[groups])
            for r in rows:
                if r["weight"] != weight or r["metric"] != metric:
                    continue
                terms = r["policy"].split("-")
                i = POLICIES.index(terms[0])
                t = int(r["step"])-1
                def value(a):
                    return a[i,t] if len(terms)==1 else a[i,t]-a[POLICIES.index(terms[1]),t]
                assert int(r["unweighted_count"]) == value(totals)
                assert abs(float(r["rate"])-value(means)) < 1e-11
                assert float(r["lower95"]) <= float(r["upper95"])
    # Diagnose failures in terms of the simulator's side-of-wall test.
    fail = ~hit[:,0].any(1)
    assert fail.sum() == 312 and fail[draw].sum() == 7
    g = data["goal"][fail]
    u = both(data["rgb_start"][fail], data["rgb_goal"][fail])
    actual = rb.simulate(data["start"][fail],g,u,paths=True)
    pred = rb.simulate(data["rgb_start"][fail].astype("f"),g,u,paths=True)
    assert ((actual[:,-1,0] < 112) != (g[:,0] < 112)).all()
    subset = np.isin(np.flatnonzero(fail), draw)
    assert ((pred[subset,-1,0] < 112) == (g[subset,0] < 112)).all()
    print("Verified 1800 means, counts and failed both-image rollouts.")


if __name__ == "__main__":
    main()
