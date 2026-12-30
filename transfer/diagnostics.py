"""Descriptive checks added after the locked run. No sampling or fitting."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def as_set(start, goal):
    return set(map(tuple, np.column_stack([start, goal]).tolist()))


def profile(start, goal, xy):
    d = np.linalg.norm(goal.astype(float) - start.astype(float), axis=1)
    return dict(n=len(start), distinct_start_goal=len(as_set(start, goal)),
                distinct_starts=len(set(map(tuple, start.tolist()))),
                distinct_goals=len(set(map(tuple, goal.tolist()))),
                distinct_decodes=len(set(map(tuple, xy.tolist()))),
                start_left=int((start[:, 0] < 112).sum()),
                sweep=int((xy[:, 1] > 110).sum()),
                distance_min_median_max=np.quantile(d, [0, .5, 1]).tolist())


def describe(extension):
    with np.load(extension / "clear/census.npz") as d:
        mask = d["moderate"]
        archive = as_set(d["start"], d["goal"])
        results = {"archive_common_windows": profile(*(d[k][mask] for k in ("start", "goal", "xy")))}
    generated = set()
    for name in ("heading", "waypoints"):
        r = np.genfromtxt(HERE / "data" / (name + ".csv"), delimiter=",", names=True,
                          dtype=None, encoding="utf8")
        start, goal, xy = [np.column_stack([r[k+"_x"], r[k+"_y"]])
                           for k in ("start", "goal", "decoded")]
        p = profile(start, goal, xy)
        pairs = as_set(start, goal)
        p["exact_pair_overlap_with_archive_strict"] = len(archive & pairs)
        generated |= pairs
        sweep = xy[:, 1] > 110
        for prefix in ("r10_", "r0_"):
            strict = r[prefix+"strict"]
            early = (strict > 0) & (strict <= 25)
            p[prefix+"strict_by25"] = int(early.sum())
            p[prefix+"strict_on_sweep"] = int(((strict > 0) & sweep).sum())
            p[prefix+"crossed"] = int((r[prefix+"crossing"] > 0).sum())
            p[prefix+"invalid"] = int((r[prefix+"invalid"] > 0).sum())
        p["by25_first_step_disagreements"] = int(sum(
            np.where(r["r10_strict"] <= 25, r["r10_strict"], 0) !=
            np.where(r["r0_strict"] <= 25, r["r0_strict"], 0)))
        p["crossing_step_disagreements"] = int(sum(r["r10_crossing"] != r["r0_crossing"]))
        results[name] = p
    results["distinct_generated_pairs"] = len(generated)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    cli.add_argument("--out", type=Path, help="Save JSON to a new file")
    args = cli.parse_args()
    summary = describe(args.extension)
    print(json.dumps(summary, indent=2))
    if args.out:
        with args.out.open("x", encoding="utf8") as file:
            json.dump(summary, file, indent=2)
            file.write("\n")
