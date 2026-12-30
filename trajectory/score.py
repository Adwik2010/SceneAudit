"""Replay three open-loop controllers on matched TwoRoom windows and bootstrap whole episodes."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
POLICIES = ("both", "goal", "blind")
SEED = 20261231


def both(rgb_start, rgb_goal):
    """Use only the two integer RGB decodes and a known map. Precompute all commands."""
    x, y = rgb_start.astype("f").T
    gx, gy = rgb_goal.astype("f").T
    controls = np.empty((len(x), 50, 2), "f")
    for t in range(50):
        crossing = (x < 112) != (gx < 112)
        # Allow 1.75 pixels of vertical clearance for image quantization at the door.
        desired_y = np.where(crossing, np.clip(gy, 35, 63), gy)
        dx, dy = np.clip(gx-x, -5, 5), np.clip(desired_y-y, -5, 5)
        controls[:, t, 0] = dx/5
        controls[:, t, 1] = dy/5
        # Propagate an internal prediction only. There is no environment feedback.
        left = x < 112
        x, y = np.clip(x+dx, 21, 203), np.clip(y+dy, 21, 203)
        wall = np.abs(y-49) > 15.75
        x[wall & left & (x>100)] = 99.5
        x[wall & ~left & (x<124)] = 124.5
    return controls


def evaluate(rb, policy, data, idx):
    s, g = data["start"][idx], data["goal"][idx]
    a, b = data["rgb_start"][idx], data["rgb_goal"][idx]
    out = []
    for name in POLICIES:
        if name == "both":
            u = both(a, b)
        elif name == "goal":
            u = rb.goal_policy(b, policy)
        else:
            u = np.broadcast_to(rb.act_blind(policy), (len(s), 50, 2))
        assert u.shape == (len(s), 50, 2) and np.abs(u).max() <= 1
        path = rb.simulate(s, g, u, paths=True)
        # Independent scalar replay checks the original sample for the new policy.
        if len(idx) == 1990 and name == "both":
            for i in range(len(s)):
                spec = rb.rooms.Room(0, tuple(g[i]))
                assert np.array_equal(rb.rooms.trajectory(spec, s[i], u[i]), path[i])
        out.append(np.linalg.norm(path - g[:, None], axis=2) < 16)
    return np.stack(out, axis=1)


def statistics(ep, events, destination):
    ids, index, sizes = np.unique(ep, return_index=True, return_counts=True)
    assert len(ids) == 1990 and np.array_equal(ep, np.repeat(ids, sizes))
    counts = np.add.reduceat(events, index, axis=0)
    totals = counts.sum(0)
    rates = counts / sizes[:, None, None, None]
    rng = np.random.default_rng(SEED)
    design = [("draw", rates)] if len(ep) == len(ids) else [
        ("episode", rates), ("window", counts.astype(float))]
    reps = {k: [] for k, _ in design}
    for _ in range(100):
        draws = rng.integers(len(ids), size=(100, len(ids)))
        mult = np.stack([np.bincount(d, minlength=len(ids)) for d in draws]).astype(float)
        for k, arr in design:
            den = mult @ sizes[:, None] if k == "window" else len(ids)
            reps[k].append((mult @ arr.reshape(len(ids), -1))/den)
    for k, arr in design:
        values = arr.sum(0)/(len(ep) if k == "window" else len(ids))
        draws = np.concatenate(reps[k]).reshape(-1, *values.shape)
        contrasts = [(name, i, None) for i, name in enumerate(POLICIES)]
        contrasts.extend([("both-goal", 0, 1), ("goal-blind", 1, 2), ("both-blind", 0, 2)])
        for name, i, j in contrasts:
            def pick(v):
                return v[..., i, :, :] if j is None else v[..., i, :, :]-v[..., j, :, :]
            lo, hi = np.quantile(pick(draws), [.025, .975], axis=0)
            for m, metric in enumerate(["by", "at"]):
                for t, rate in enumerate(pick(values)[m]):
                    row = [k, name, metric, t+1, len(ep), len(ids), int(pick(totals)[m,t]),
                           float(rate), float(lo[m,t]), float(hi[m,t])]
                    destination.writerow(row)
                    if t in [24, 49] and j is None:
                        print(k, name, metric, t+1, row[6], *(round(v*100,3) for v in row[7:]), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    args = cli.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    import room_blind as rb
    lock = json.loads((rb.OUT / "freeze.json").read_text())
    assert rb.digest(rb.SOURCE) == lock["source"]
    assert rb.digest(rb.HERE / "rooms.py") == lock["simulator"]
    assert rb.digest(rb.OUT / "policy.json") == lock["policy"]
    policy = json.loads((rb.OUT / "policy.json").read_text())
    census = json.loads((args.extension / "weighting/results.json").read_text())
    with np.load(HERE/"inputs.npz") as f:
        d = dict(f)
    for n in ["rgb_start", "rgb_goal"]:
        d[n] = d[n].astype(int)
    sample = rb.load(rb.OUT, "confirmation")
    draw = np.searchsorted(d["row"], sample["idx"])
    assert len(draw) == 1990 and len(d["row"]) == 134345
    for k in ("episode", "start", "goal", "row"):
        np.testing.assert_array_equal(d[k][draw], sample[k if k != "row" else "idx"])
    known = np.genfromtxt(rb.OUT / "confirmation.csv", delimiter=",", names=True, dtype=int)
    np.testing.assert_array_equal(known["row"], d["row"][draw])
    with (HERE/"curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["weight", "policy", "metric", "step", "windows", "episodes",
                         "unweighted_count", "rate", "lower95", "upper95"])
        original = evaluate(rb, policy, d, draw)
        for i, name in enumerate(POLICIES[1:], 1):
            ok = original[:,i]
            for field, expected in [("first", np.where(ok.any(1), ok.argmax(1)+1, 0)),
                                    ("at25", ok[:,24]), ("at50", ok[:,49])]:
                np.testing.assert_array_equal(known[name+"_"+field], expected)
        def events(hit):
            return np.stack([np.logical_or.accumulate(hit, axis=-1), hit], axis=2)
        statistics(d["episode"][draw], events(original), writer)
        hits = np.concatenate([evaluate(rb, policy, d, z)
                               for z in np.array_split(np.arange(len(d["row"])), 20)])
        np.testing.assert_array_equal(hits[draw], original)
        scores = events(hits)
        for i, name in enumerate(POLICIES[1:], 1):
            checks = census["policies"][name]["sampler"]
            np.testing.assert_array_equal(scores[:,i].sum(0)[:,[24,49]].T.ravel(), checks["counts"])
        statistics(d["episode"], scores, writer)
    np.savez_compressed(HERE/"outcomes.npz", policies=POLICIES, draw=draw,
                        hits=np.packbits(hits, axis=-1))


if __name__ == "__main__":
    main()
