# TwoRoom simulator and data acquisition

This directory contains a local CPU adapter for the default vertical, single-door `swm/TwoRoom-v1` task. It also reconstructs evaluation inputs from the public archive. It does not run a solver or score a checkpoint.

## Source pins and conventions

- [LeWM evaluation configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/tworoom.yaml) specifies seed 42, 50 starts, goal offset 25, a 50-step budget, five planning blocks of five raw steps and a five-block replanning interval. [Training data configuration](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data/tworoom.yaml) specifies frameskip five.
- [LeWM evaluation code](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py) fits one scaler per action coordinate using all rows with complete actions. Apply `(a - mean) / std` before grouping consecutive controls into five ten-component vectors. Use unstandardized controls for the simulator. Images are HWC uint8 RGB. The policy transform scales to [0,1], applies ImageNet channel statistics, and sets resolution to 224.
- [Environment registration](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/__init__.py#L35-L36) identifies [TwoRoomEnv](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/two_room/env.py). This is a reproducibility pin for the adapter. LeWM does not specify this exact dependency revision. The scene uses a central wall at x=112, one door at y=49 and a red Gaussian dot. State is the center (x,y) in pixels with y increasing downward. Each raw velocity component is clipped to [−1,1] and multiplied by 5 pixels. The center is clamped to [21,203]. An attempted move into the wall outside the door pushes the center to x=99.5 or 124.5 depending on the original side. Door half-height is 14 pixels visually and 15.75 for collision. The goal is a separate image of the agent at the desired position.
- [Dataset-driven evaluation](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/world/world.py#L611-L680) uses the initial and final frames of the inclusive 26-frame window. A native success is a strict Euclidean distance below 16 after **any** executed step. The adapter returns the whole post-step sequence regardless of first hit. For a native hit test use `any(rooms.success(spec, p) for p in rooms.trajectory(spec, start, raw_actions))`. Final distance and any-step success are separate outcomes. A fixed bank of 25 action steps is a diagnostic at the planning horizon, distinct from a full 50-step closed-loop evaluation.

## Reproduce the inputs

Run from this directory in an isolated environment. A Python 3.12 environment with NumPy 2.4.2, h5py 3.16.0, zstandard 0.26.0 and blosc 1.11.4 suffices for acquisition. The metadata pass also supports Python 3.14+ with standard-library Zstandard. The optional source parity test used CPU Torch 2.16.0. Keep assertions enabled.

```sh
python rooms.py
python upstream/rooms/grab.py local-data
python upstream/rooms/metadata.py local-data
python upstream/rooms/trials.py local-data --sparse --pixels
```

The [public archive](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) is 3,425,937,909 bytes. The metadata pass verifies the full file SHA-256 `494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca`. The sparse reader is specific to this archive. It removes 19,109 Blosc payloads identified by the fixed pixel chunk header, records logical offsets for all retained bytes, and fails on a missing HDF5 read. A second local pass retrieves the native image chunks selected by the HDF5 index. If the complete `tworoom.h5` has already been extracted, omit both the metadata command and `--sparse`. Reserve approximately 4 GB for sparse acquisition, or 17 GB if retaining the full uncompressed HDF5 alongside the archive.

The file has 920,809 rows in 10,000 episodes. A start is valid if `step_idx <= episode_length - 26`. To reproduce the published code's upper bound, the sampler intentionally excludes the final eligible row from the 670,809 valid indices.

```python
rows = np.sort(valid[np.random.default_rng(42).choice(len(valid)-1, 50, replace=False)])
```

Global mean was [0.003093416, −0.052982540] and population standard deviation [0.867547357, 0.868638307] across 910,809 finite raw actions. Use full precision from the exported arrays. The release uses the same dataset for action normalization and trial selection. This sampling procedure gives no guarantee of independence from pretraining.

| File | Contents |
|---|---|
| `trials.npz` | `indices`, `episode`, `step`, `start` and `target` coordinates, `door_y`, `actions` of shape (50,25,2), `mean`, `std` |
| `pixels.npz` | Native RGB images in `start` and `goal`, each (50,224,224,3) |
| `shared.npz` | Same indices, controls and statistics, plus `offsets=[0,5,10,15]`, `start` of shape (50,4,2) and `goal` of shape (50,2) at offset 25 |
| `shared_rgb.npz` | Native RGB `start` of shape (50,4,224,224,3), `goal` of shape (50,224,224,3) |
| `trials.json`, `pixels.json` | Sampling records, replay error, native pixel digest and NumPy rendering error |

The four starts in each additional stratum come from the same demonstration. They are correlated and have unequal remaining demonstration lengths. Keep one unit per source trajectory for uncertainty. `actions[i, s:]` is the recorded path from offset s to the common goal. These paths are privileged information for constructing or testing a bank. Giving only one candidate access to a matching demonstration can encode the answer in the bank. Use the same candidate set for every start within a stratum. A separate bank drawn independently of the trial can test sensitivity to that choice. Report bank coverage and retain unsolvable or degenerate strata in the denominator. A blind policy may still succeed when different starts share a successful plan.

## Validation

The following optional check runs selected methods copied into memory from the SHA-256-verified source, with the relevant variation values supplied explicitly. It bypasses Gym registration, random reset, wrappers and planner code.

```sh
curl -L https://raw.githubusercontent.com/galilai-group/stable-worldmodel/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/two_room/env.py -o local-data/env.py
python upstream/rooms/parity.py local-data/env.py
```

- All 6,400 transitions and success labels from 128 randomized 50-step trajectories matched the pinned source. These checks included door positions 49, 101 and 163. Only 49 is used by the sampled trials.
- The 128 final images from `render_torch` matched the pinned Torch methods exactly. The dependency-light NumPy `render` differed in 6,467 of 19,267,584 uint8 channel values, each by one. Both renderers can differ slightly from archived pixels. Use the native archives for model inputs.
- Every one of 1,250 post-action coordinates in the 50 public windows matched the simulator bit for bit. The action at index t takes the state at t to the state at t+1.
- All 50 windows came from distinct episodes. Across 250 native images in trial order and offsets [0,5,10,15,25], NumPy rendering differed by one in 13,078 of 37,632,000 channel values. The SHA-256 digest of the native RGB bytes in that order is `1e901ba327103b923bcb3f9718c16b5922bf746d5ed6c7056192549b8c640b79`. The extraction script checks both this digest and the sampled row indices.
- `sample(seed)` and `starts(spec)` are separate synthetic stress-test utilities. The self-test checks clipping, doorway boundaries, collision pushback, strict success and feasible waypoint paths for four starts across 128 seeds. These designed starts provide no evidence about the original benchmark distribution.
