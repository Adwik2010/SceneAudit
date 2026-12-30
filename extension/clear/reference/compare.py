"""Compare exact first-hit steps and final labels from the adapter and the CLEAR hook."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("clear_csv", type=Path, help="results/clear.csv from the local transfer audit")
cli.add_argument("--out", type=Path, default=HERE, help="directory of the three replay CSVs")
args = cli.parse_args()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    expected = {}
    for r in read(args.clear_csv):
        if r["policy"] in ("goal", "delay", "center"):
            key = (r["policy"], r["manifest"], r["row"], r["episode"])
            assert key not in expected
            expected[key] = (int(r["first"]), int(r["terminal"]))
    assert len(expected) == 1800
    for policy in ("goal", "delay", "center"):
        rows = read(args.out / f"{policy}_pairs.csv")
        assert len(rows) == 600
        for r in rows:
            manifest = f"{r['mode']}-seed{r['seed']}-n100"
            key = (policy, manifest, r["start_row"], r["episode_id"])
            first, terminal = expected.pop(key)
            assert first == int(r["first_step"] or 0) and int(r["hit"]) == (first > 0), key
            assert terminal == int(r["final_success"]), key
            assert r["route_valid"] == "1"
            if policy == "delay":
                assert r["current_native_xy"] == r["goal_native_xy"] == "1", key
        for mode in ("moderate", "strict"):
            group = [r for r in rows if r["mode"] == mode]
            print(policy, mode, dict(
                n=len(group),
                distinct_pairs=len({r["start_row"] for r in group}),
                distinct_episodes=len({r["episode_id"] for r in group}),
                hits=sum(int(r["hit"]) for r in group),
                terminal=sum(int(r["final_success"]) for r in group),
                crossed_at_first_hit=sum(int(r["first_cross"]) for r in group),
                crossed_by_50=sum(int(r["crossings"]) > 0 for r in group),
                crossed_by_12=sum(0 < int(r["first_cross_step"] or 0) <= 12 for r in group),
                first_cross_on_21=sum(r["first_cross_step"] == "21" for r in group),
                within_8=sum(float(r["min_distance"]) < 8 for r in group),
                within_16=sum(float(r["min_distance"]) < 16 for r in group),
            ))
    assert not expected
    print("All 1,800 first-hit steps and terminal labels agree.")


if __name__ == "__main__":
    compare()
