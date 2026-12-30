# Upstream hook comparison

The paired tables in this directory come from three policies on the six public lists. Run `python -B compare.py ../../results/clear.csv` from this directory for the offline comparison of 1,800 first-hit steps and terminal labels.

To regenerate them, provide a [pinned CLEAR checkout](https://github.com/DavidSunok/CLEAR-LeWM/tree/e8292bb0eb796f52220c061c2568ec1984a48011), the [source archive and environment file](../../ROOMS.md) and the [model and archive dependencies](../../EXPERIMENTS.md). Install the checkout's runtime dependencies. Replace DATA, ENV and CLEAR in these examples. Use a fresh output directory.

```sh
python -B native.py DATA --clear CLEAR --out scratch
python -B replay.py DATA --env ENV --clear CLEAR --native scratch/native.json --policy goal --out scratch
python -B replay.py DATA --env ENV --clear CLEAR --native scratch/native.json --policy center --out scratch
python -B replay.py DATA --env ENV --clear CLEAR --policy delay --out scratch
python -B compare.py ../../results/clear.csv --out scratch
```

The harness installs the upstream success hook on the pinned TwoRoom methods. It shares geometry with the tested adapter. Agreement supports the score implementation. The official learned planner and evaluation CLI were outside this test.
