# Corrected TwoRoom replay

The six public lists at [CLEAR-LeWM revision e8292bb](https://github.com/DavidSunok/CLEAR-LeWM/tree/e8292bb0eb796f52220c061c2568ec1984a48011) each have 100 entries. [Manifest hashes](sources.json) pin their versions. The same episode may occur on multiple lists. The return margin was reduced after inspecting the public outcomes. The [new synthetic trials](../../transfer/README.md) address transfer separately.

From this directory run the following with Python and NumPy.

```sh
python -B test_transfer.py scratch
python -B census.py scratch
python -B reference/compare.py scratch/clear.csv
```

The first command replays five policies on the 600 public rows. The next one summarizes per-window outcomes in `original.npz` and `center.npz`. These are the 10-pixel and zero-pixel margin controllers. The comparison reads results from an [upstream hook replay](reference/README.md). To regenerate every census move first run `python -B census.py original` and `python -B census.py center` in a working copy. These overwrite the two outcome files.

To recreate the numeric inputs in a working copy, use `python -B extract.py CLEAR DATA` and `python -B census_input.py CLEAR DATA`. Replace CLEAR with the pinned checkout and DATA with the [local archive directory](../ROOMS.md). Keep upstream file bytes unchanged. The local implementation checks source validity separately from the policy's first-hit and terminal conditions. The sweep, motion and route functions come from [topology.py](topology.py) under the accompanying [license](LICENSE).
