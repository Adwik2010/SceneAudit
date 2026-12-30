# TwoRoom trajectories and time to first hit

This post hoc comparison adds a controller with both images to the original goal-only and neither-image policies. It reuses the 1,990 confirmation episodes. The 134,345 overlapping windows come from those same episodes and contribute no new independent trials.

## Inputs and policy

The pinned archive yielded 183,981 distinct RGB frames at starts or 25-step targets. The frozen decoder picks the first maximum of red minus green in row-major order. The decoded coordinates for the original 1,990 starts and 1,990 goals matched all NumPy rerenders. The native goal decodes for the 134,345 windows matched the earlier census. Image bytes can still differ.

The new controller plans once using the two integer decodes and the known map. At each internal prediction it moves up to 5 pixels per axis toward the decoded goal. While predicted and goal x coordinates are on opposite sides of x = 112, it clips the desired y to [35,63], inside the door. It propagates the predicted position through the known wall and boundary rules. All 50 raw commands are fixed before replay. The planner receives no logged actions, true positions, intermediate observations or success signals. The other controllers retain the original frozen code and parameters. The three implementations differ in both inputs and strategy. Their gaps cannot identify the causal effect of adding an image.

The two-image controller missed 7 of the original 1,990 goals. In all seven the final predicted position was on the goal side of the divider and the actual position was on the other side. Across the full census, all 312 misses ended on the wrong side. This simple comparator is not a ceiling.

## Outcomes

Replay begins from the recorded start. An action is successful if the post-action Euclidean distance to the recorded target is strictly below 16. We continue through step 50 after a hit. In curves.csv, "by" counts any success in steps 1 through t and "at" counts success at t alone. The initial cumulative count is zero by definition. The table reports counts for the original single draw per episode.

| Inputs | By 25 | At 25 | By 50 | At 50 |
|---|---:|---:|---:|---:|
| Both images | 1,983 | 1,983 | 1,983 | 1,983 |
| Goal only | 382 | 11 | 1,967 | 1,717 |
| Neither | 1,060 | 211 | 1,512 | 161 |

Goal only rose from 751 hits by step 49 to 1,967 by step 50. On 1,216 trials (61.1% of all 1,990) the last command produced the first hit.

In curves.csv, draw means the original window per episode. Episode averages the 1,990 per-episode fractions, while window pools the 134,345 windows. Both follow the original sampler support, excluding the last eligible row 920783. The count field always gives an unweighted total or a signed difference of totals. Rates and differences use fractions, with the left policy minus the right for paired contrasts. Pointwise 95% percentile intervals use 10,000 whole-episode draws with replacement, seed 20261231, shared across policies. Each pooled replicate divides total resampled hits by total resampled windows. These intervals describe episode variation under exchangeability and exclude controller selection. They are not simultaneous bands.

Panel A of trajectory.pdf overlays two illustrative confirmation replays selected after scoring. Episode 8284 (A, row 761984) and 8327 (B, row 765861) start 149.6 pixels apart. Their true goals are 0.91 pixels apart, both decoded to (81,79). The gold disks show the overlapping 16-pixel target regions. Both replays execute identical commands, coincide at (21,21) on step 38 and first hit on step 50 at (71,71). Paths and commands are in pair.csv. Panel B shades pointwise intervals and marks step 25. Panel C contrasts any visit and final occupancy.

## Reproduce

With this directory beside extension/, run here with Python 3.12, NumPy 2.4.2 and ReportLab 5.2.0. Keep Python assertions enabled and set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. Pass --extension PATH to any command if the package is elsewhere.

```sh
python -B score.py
python -B check.py
python -B figure.py
```

inputs.npz supplies source row, episode, start and goal evaluation labels, and the separately decoded integer RGB inputs. outcomes.npz stores the original draw indices and 50 per-step flags packed along the last axis in big-endian bit order. score.py checks the original frozen first hits and endpoints, census totals and all 99,500 new original-draw transitions against scalar replay. check.py independently checks all 1,800 table counts and means and the missed-trial diagnosis.

To regenerate inputs.npz first, prepare the sparse meta.bin and tworoom.tar.zst described in extension/ROOMS.md. The optional extraction requires h5py 3.16.0, zstandard 0.26.0 and blosc 1.11.4.

```sh
python -B inputs.py /path/to/local-data
```
