"""Verify saved control comparisons, including the pulse intervention and model ranks."""
import csv
import json
from pathlib import Path
import numpy as np
import room_blind as rb

base = Path(__file__).resolve().parent


def check_original():
    d = rb.load(rb.OUT, "confirmation")
    with (rb.OUT/"confirmation.csv").open() as f:
        ref = list(csv.DictReader(f))
    source = np.load(base.parent/"trajectory/inputs.npz")
    index = np.searchsorted(source["row"], d["idx"])
    np.testing.assert_array_equal(source["row"][index], d["idx"])
    s, g, xy = d["start"], d["goal"], source["rgb_goal"][index]
    p = json.loads((rb.OUT/"policy.json").read_text())
    goal = rb.goal_policy(xy, p)
    muted = goal.copy()
    muted[xy[:, 1] <= p["threshold"], 12:15, 1] = 0
    outside = np.linalg.norm(s-g, axis=1) >= 16
    opposite = (np.minimum(s[:,0], g[:,0]) <= 100) & (np.maximum(s[:,0], g[:,0]) >= 124)
    assert (len(s), outside.sum(), opposite.sum()) == (1990, 1856, 300)
    assert [int(r["row"]) for r in ref] == d["idx"].tolist()
    for name, command in [("stationary", np.zeros_like(goal)), ("blind", rb.act_blind(p)),
                          ("goal", goal), ("no_pulse", muted)]:
        ok = np.linalg.norm(rb.simulate(s,g,command,paths=True)-g[:,None], axis=-1) < 16
        hit = ok.any(1)
        for key, values in [("first", np.where(hit, ok.argmax(1)+1, 0)),
                            ("at25", ok[:,24]), ("at50", ok[:,49])]:
            np.testing.assert_array_equal(values, [int(r[name+"_"+key]) for r in ref])
        print(name, int(hit.sum()), int(hit[outside].sum()), int(hit[opposite].sum()))


def check_ranks():
    folder = base/"controls/doors"
    bank = np.load(folder/"rooms_doors.npz")
    for name in ["lewm", "ngc"]:
        for file, expected in [("history1", (256, 0)), ("encoded", (256, 256))]:
            costs = np.load(folder/(file+".npz"))[name][:,:2]  # history1 also stores a uniform gray start
            score = np.take_along_axis(bank["closest"], costs.argmin(-1)[...,None], -1) < 1
            totals = tuple(int(score[(bank["shift"]==0) & (bank["door"]==h)].sum()) for h in (49,101))
            assert totals == expected, (name, file, totals)
            print(name, file, totals)


if __name__ == "__main__":
    check_original()
    check_ranks()
