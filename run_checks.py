"""Offline checks for SceneAudit. Use --full to regenerate both transfer samples."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
ENV.pop("SCENEAUDIT_EXTENSION", None)


def run(script, *args):
    print("Checking", script, flush=True)
    proc = subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, env=ENV,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8")
    if proc.returncode:
        print(proc.stdout)
        proc.check_returncode()


def compare(saved, generated):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as fp:
            return list(csv.reader(fp))
    a, b = read(saved), read(generated)
    assert a and len(a) == len(b), saved
    for i, (x, y) in enumerate(zip(a, b), 1):
        assert len(x) == len(y), (saved, i)
        for u, v in zip(x, y):
            if u != v:
                assert math.isclose(float(u), float(v), rel_tol=1e-10, abs_tol=1e-12), (saved, i, u, v)
    print("Matched", saved.relative_to(ROOT), len(a)-1, "rows", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="Also replay proposal generation, public lists and saved trees")
    args = p.parse_args()
    run("trajectory/check.py")
    run("extension/controls_check.py")
    run("extension/test_challenge.py")
    run("extension/bridge.py")
    run("extension/certify.py")
    run("extension/temporal_x.py")
    run("transfer/verify.py", *(["--full"] if args.full else []))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        run("fits/replay.py", out/"fit")
        for file in sorted((ROOT/"fits/results").glob("*.csv")):
            compare(file, out/"fit"/file.name)
        for script, tab in [("balance", "balanced"), ("delay_check", "delay")]:
            run("extension/"+script+".py", out)
            compare(ROOT/"extension/results"/(tab+".csv"), out/(tab+".csv"))
        run("extension/repeats_check.py", out)
        for tab in ["repeats", "repeated_effects"]:
            compare(ROOT/"extension/results"/(tab+".csv"), out/(tab+".csv"))
        if args.full:
            run("extension/continuous.py")
            run("extension/feedback.py", out)
            compare(ROOT/"extension/results/feedback.csv", out/"feedback.csv")
            for script, tab in [("clear/test_transfer", "clear"), ("clear/census", "clear_census"),
                                ("pixels/paired", "paired")]:
                run("extension/"+script+".py", out)
                compare(ROOT/"extension/results"/(tab+".csv"), out/(tab+".csv"))
            run("extension/clear/reference/compare.py", out/"clear.csv")
    print("All requested offline checks passed.")


if __name__ == "__main__":
    main()
