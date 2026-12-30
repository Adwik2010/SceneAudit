# Two fresh synthetic tests of the return margin

The smaller margin increased Strict first hits in both generated populations while losing some Moderate hits. The original ten-pixel rule and the zero-pixel change had both been evaluated on public data. The zero margin was chosen after inspecting [archive outcomes](../extension/clear/README.md). We fixed the [protocol](PLAN.md) and [source hashes](lock.json) locally before generating either sample. There is no external timestamp or registration. These tests use new simulated episodes on the same known map. They do not estimate performance on unseen maps, natural episodes, or the official leaderboard.

## Main comparison

Each row represents 1,024 independent accepted episodes, with both rules tested on every episode. Brackets around individual rates give 95% Wilson intervals. The last column gives the paired difference in percentage points with a 95% percentile interval from 10,000 episode bootstrap draws.

| Source | Strict first hit, margin 10 | Strict first hit, margin 0 | Gained / lost | Difference in points |
|---|---:|---:|---:|---:|
| Heading | 421, 41.1% [38.1, 44.2] | 931, 90.9% [89.0, 92.5] | 533 / 23 | +49.8 [46.4, 53.1] |
| Waypoints | 235, 22.9% [20.5, 25.6] | 890, 86.9% [84.7, 88.8] | 680 / 25 | +64.0 [60.7, 67.1] |

The intervals describe sampling variation within each conditional design. They do not cover uncertainty about the choice of generator. [Unrounded results](summary.csv) include every count, interval, gain and loss. Treat intervals for rare switches with care. In Heading only one Moderate outcome switched.

| Source | Margin | Moderate first | Distance <8 first | Legal <16 first | Moderate at 50 | Strict at 50 |
|---|---:|---:|---:|---:|---:|---:|
| Heading | 10 | 1,019 | 427 | 1,017 | 1,012 | 160 |
| Heading | 0 | 1,018 | 933 | 1,016 | 964 | 811 |
| Waypoints | 10 | 982 | 235 | 982 | 961 | 70 |
| Waypoints | 0 | 973 | 890 | 973 | 920 | 791 |

## Sampling and scoring

Each accepted proposal supplies one demonstration. Heading adds per-command noise to a fixed heading aimed through a random point in the doorway. Of 1,166 proposals, 142 failed to end across the divider. Waypoints draws nominal opposite-room endpoints uniformly in two rectangles and connects them via two points at a shared random doorway height. Of 7,303 proposals, 6,279 exceeded this construction's 25-command budget. These rejected endpoints could admit other paths. The [yields](data/yield.json) were 87.8% and 14.0%. The [plan](PLAN.md) gives all ranges, noise scales, seeds and stopping rules.

The goal is the actual post-action state at step 25. All accepted pairs have clear endpoints, a verified clean path across the wall and initial separation ≥16. This matches the intersection of the Moderate and Strict eligibility conditions. The generator excludes Strict-only distances from 8 to less than 16. Every test uses the [pinned swept geometry](../extension/clear/topology.py) with a radius-seven disk, center bounds [21,203], wall x in [107,117] and full-clearance interval y in [42,56] at x=112. The two action components lie in [−1,1] and move at most five pixels per axis. Float32 positions feed float64 collision and route checks. Contact can produce sliding. A contact alone need not invalidate a resolved segment.

Both [controllers](../extension/room_blind.py) receive only the 224 × 224 synthetic uint8 goal RGB frame. They choose the first row-major maximum of signed red minus green. They know the map and dynamics and use the decoded goal side as a cue. The true endpoints occupy opposite rooms. The decoder assigns ties at x = 112 to the left, including two physically right-side goals among six such ties on Heading. Neither receives the start, the source commands, subsequent states or identifiers. They commit to all 50 actions. For decoded y ≤110 they use the door branch with pulse parameters [12,3]. For each axis, subtract the margin from the target distance to the upper outer corner, clip at zero, divide by five and round up to reserve return commands. Only the margin changes. The sweep above the y threshold retains [22,3,0,0].

After each action, Moderate tests Euclidean distance <16. Strict tests distance <8, a valid route through this action, a full-clearance centerline crossing by this action, and current position on the goal side. Legal <16 uses the same route and side gates. First-hit success requires one qualifying step. Terminal success tests just step 50, continuing past earlier hits.

## Checks added after scoring

[Descriptive checks](diagnostics.json) found 2,048 distinct generated start–goal pairs and zero exact pair matches among 8,325 Strict archive windows. Median separations were 85.27 and 93.82 pixels, versus 54.34 on the 8,294 common archive windows. Only 12 Heading and 56 Waypoints episodes selected the unchanged sweep, yielding 7 and 17 Strict hits under both rules.

Strict first-hit steps through action 25 agreed for every episode, with 290 and 148 hits respectively. The earliest possible changed command is action 32. On the door branch the reflected horizontal coordinate is at most 112 and y at most 110, so the zero-margin rule reserves at most 19 of 50 commands for either return. The other rule reserves no more. First-crossing steps also agreed on all episodes, with 1,017 and 991 crossings by action 50. All executed routes stayed valid.

## Reproduce

Keep the sibling `extension/` and `transfer/` directories, original file bytes and assertions. From the project root, with NumPy 2 and Python 3.11 or later, run the commands below. The first checks saved results. The second regenerates all draws, demonstrations and scores in a temporary directory and checks every result row. The original run used Python 3.15.0 and NumPy 2.6.0.

```sh
python -B transfer/verify.py
python -B transfer/verify.py --full
```

[Heading](data/heading.csv) and [Waypoints](data/waypoints.csv) list the one-based proposal index, start, goal, source crossing and decoded coordinates. The `r10_` and `r0_` columns give first qualifying steps (zero means none), terminal flags, first valid crossing, first invalid segment, and final position. The [demonstration file](data/demos.npz) stores the 25 × 2 float32 commands in CSV order under each source name. The [generator](run.py) also supports `--out` for a new directory. [Analysis](analyze.py) recomputes the tables without simulation.

### Optional upstream comparison

The [Strict](hook_strict.json) and [Moderate](hook_moderate.json) replays agreed on first qualifying step, terminal flag, first crossing, first invalid segment and final coordinates in all 8,192 protocol × rule × episode comparisons. These are repeated measurements on the same 2,048 episodes. The pinned PyTorch renderer and NumPy renderer differed in pixel bytes on every goal image, yet the decoded integer coordinates matched in all 2,048 cases. This check is specific to this decoder. Replaying all 2,048 demonstrations through the Strict hook also reproduced each goal at step 25 with every source segment valid.

The [check](check_hook.py) uses the [archived reference harness](../extension/clear/reference/README.md) to load the pinned environment methods and install the actual CLEAR success hook. It reads the protocol fields of the two seed-0 manifests. All inputs are generated locally. No manifest episode, raw dataset, learned model or official evaluation loop is used. The geometry is a shared dependency. Use the reference harness dependencies, the pinned [environment file](../extension/ROOMS.md) and a local CLEAR checkout at `e8292bb0eb796f52220c061c2568ec1984a48011`. Keep original file bytes and replace the two placeholder paths.

```sh
python -B transfer/check_hook.py strict --clear path/to/CLEAR-LeWM --env path/to/env.py
python -B transfer/check_hook.py moderate --clear path/to/CLEAR-LeWM --env path/to/env.py
```
