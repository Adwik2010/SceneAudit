"""Verify the saved results. With --full, redraw all proposals and rescore all plans."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from run import HERE, check_lock
from diagnostics import describe
import numpy as np


def read_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def compare(data):
    stored = HERE / "data"
    assert read_json(data / "yield.json") == read_json(stored / "yield.json")
    for name in ("heading", "waypoints"):
        def rows(folder):
            with (folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
                return list(csv.DictReader(f))
        a, b = rows(stored), rows(data)
        assert a == b, f"{name} results changed"
        with np.load(stored / "demos.npz") as x, np.load(data / "demos.npz") as y:
            np.testing.assert_array_equal(x[name], y[name], strict=True)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    check_lock(args.extension, False)
    base = [sys.executable, "-B"]
    subprocess.run([*base, str(HERE / "analyze.py")], check=True)
    expected = read_json(HERE / "diagnostics.json")
    observed = describe(args.extension)
    for k in ("archive_common_windows", "heading", "waypoints"):
        metric = "distance_min_median_max"
        np.testing.assert_allclose(observed[k].pop(metric), expected[k].pop(metric),
                                   atol=1e-10, rtol=0)
    assert observed == expected
    for mode in ("strict", "moderate"):
        report = read_json(HERE / f"hook_{mode}.json")
        assert report["mode"] == mode
        for name in ("heading", "waypoints"):
            cell = report["results"][name]
            assert cell["policy_runs"] == 2048 and cell["episodes"] == 1024
            assert cell["demos_replayed"] == (1024 if mode == "strict" else 0)
            assert not any(cell["mismatches"].values())
    print("Checked saved diagnostic and reference reports.")
    if args.full:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp) / "replay"
            subprocess.run([*base, str(HERE / "run.py"), "--extension",
                            str(args.extension), "--out", str(out)], check=True)
            compare(out)
        print("All regenerated proposal counts, demonstrations and result rows agree.")


if __name__ == "__main__":
    main()
