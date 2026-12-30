"""Read LeWM inputs, using either full HDF5 or sparse metadata from metadata.py."""

import argparse
import bisect
import json
import hashlib
from pathlib import Path
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rooms


class NumericOnly:
    """Concatenated sparse segments, failing on reads of omitted pixels."""

    def __init__(self, path):
        self.pos = 0
        self.index = []
        self.segments = []
        with path.open("rb") as f:
            while header := f.read(12):
                start, length = struct.unpack("<QI", header)
                chunk = f.read(length)
                assert len(chunk) == length
                self.index.append(start)
                self.segments.append(chunk)
        self.length = int.from_bytes(self.segments[0][28:36], "little")
        assert self.length == 12775849984

    def read(self, n):
        result = bytearray()
        while n:
            i = bisect.bisect_right(self.index, self.pos) - 1
            start = self.pos - self.index[i]
            chunk = self.segments[i][start : start + n]
            if not chunk:
                raise RuntimeError(f"missing sparse segment at {self.pos}")
            result.extend(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(result)

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.length][whence] + offset
        return self.pos

    def tell(self):
        return self.pos


def extract(h, path):
    ep, step, act, prop = (h[k][:] for k in ("ep_idx", "step_idx", "action", "proprio"))
    assert len(ep) == 920809 and np.array_equal(np.unique(ep), np.arange(10_000))
    lengths = np.zeros(10_000, dtype=np.int64)
    np.maximum.at(lengths, ep, step + 1)
    assert np.array_equal(lengths, h["ep_len"][:])
    assert np.array_equal(step, np.arange(len(step)) - h["ep_offset"][:][ep])
    valid = np.flatnonzero(step <= lengths[ep] - 25 - 1)
    rows = np.sort(
        valid[np.random.default_rng(42).choice(len(valid) - 1, size=50, replace=False)]
    )
    if hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest() != (
        "f1663cc001bdfd5fb76d06a01576e55d4081fe39d49cd7c8a9b003156148649e"
    ):
        raise ValueError("Sampler differs from the verified seed-42 cohort")
    assert np.array_equal(ep[rows], ep[rows + 25])
    actions = act[rows[:, None] + np.arange(25)]
    assert np.all(np.isfinite(actions))
    finite = act[~np.isnan(act).any(axis=1)].astype(np.float64)
    mean, std = finite.mean(axis=0), finite.std(axis=0)
    starts, targets = prop[rows], prop[rows + 25]
    obs = h["observation"][rows]
    assert np.all(obs[:, 4:] == [112, 49, 0, 0, 0, 0])
    assert np.array_equal(obs[:, :2], starts)
    path_err = []
    for i, row in enumerate(rows):
        r = rooms.Room(i, tuple(targets[i]), float(obs[i, 5]))
        actual = rooms.trajectory(r, starts[i], actions[i])
        expected = prop[row + 1 : row + 26]
        path_err.append(np.max(np.abs(actual - expected), axis=1))
    err = np.stack(path_err)
    if np.any(err):
        raise ValueError("Simulator drift in recorded transitions")
    stats = dict(
        n_rows=len(ep),
        n_episodes=len(lengths),
        valid_rows=len(valid),
        n_finite_actions=len(finite),
        mean=mean.tolist(),
        std=std.tolist(),
        indices=rows.tolist(),
        episode=ep[rows].tolist(),
        step=step[rows].tolist(),
        simulator_exact_states=int((err == 0).sum()),
        simulator_total=int(err.size),
        max_abs_simulator_error=float(err.max()),
        numpy=np.__version__,
        h5py=h5py.__version__,
    )
    print(json.dumps(stats, indent=2), flush=True)
    np.savez(
        path / "trials.npz",
        indices=rows,
        episode=ep[rows],
        step=step[rows],
        start=starts,
        target=targets,
        actions=actions,
        mean=mean,
        std=std,
        door_y=obs[:, 5],
    )
    offsets = np.array([0, 5, 10, 15])
    np.savez(
        path / "shared.npz",
        indices=rows,
        episode=ep[rows],
        step=step[rows],
        offsets=offsets,
        start=prop[rows[:, None] + offsets],
        goal=targets,
        actions=actions,
        mean=mean,
        std=std,
        door_y=obs[:, 5],
    )
    (path / "trials.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    return rows


def pixels(h, path, rows, sparse):
    """Read exact Blosc chunks for all start and goal rows, without invoking a filter plugin."""
    import blosc

    blosc.set_nthreads(1)
    source = h["pixels"]
    assert source.chunks == (100, 224, 224, 3)
    needed = {}
    requested = rows[:, None] + np.array([0, 5, 10, 15, 25])
    for i, r in enumerate(requested.ravel()):
        info = source.id.get_chunk_info_by_coord((int(r // 100 * 100), 0, 0, 0))
        key = (info.byte_offset, info.size)
        needed.setdefault(key, []).append((i, int(r % 100)))
    frames = np.empty((requested.size, 224, 224, 3), dtype="u1")

    def decode(key, chunk):
        images = np.frombuffer(blosc.decompress(chunk), dtype="u1").reshape(
            100, 224, 224, 3
        )
        for i, j in needed[key]:
            frames[i] = images[j]

    print("Extracting native pixel chunks", len(needed), flush=True)
    if sparse:
        import zstandard

        with (
            (path / "tworoom.tar.zst").open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as rd,
        ):
            for i, key in enumerate(sorted(needed)):
                offset, size = key
                rd.seek(offset + 512)
                decode(key, rd.read(size))
                if i % 10 == 0:
                    print(i, offset, flush=True)
    else:
        with (path / "tworoom.h5").open("rb") as f:
            for key in sorted(needed):
                offset, size = key
                f.seek(offset)
                decode(key, f.read(size))
    samples = frames.reshape(len(rows), 5, 224, 224, 3)
    start, goal = samples[:, :4], samples[:, 4]
    prop = np.load(path / "shared.npz")
    roomspec = rooms.Room(42, (0.0, 0.0))
    positions = np.concatenate([prop["start"], prop["goal"][:, None]], axis=1).reshape(
        -1, 2
    )
    rerender = np.stack([rooms.render(roomspec, p) for p in positions])
    diff = np.abs(frames.astype("i2") - rerender)
    stats = dict(
        sha256_frames=hashlib.sha256(frames).hexdigest(),
        max_abs_error=int(diff.max()),
        n_channel_diff=int(np.count_nonzero(diff)),
        n_channel_total=diff.size,
    )
    if stats["sha256_frames"] != (
        "1e901ba327103b923bcb3f9718c16b5922bf746d5ed6c7056192549b8c640b79"
    ):
        raise ValueError("Unexpected frame content or ordering")
    print(stats, flush=True)
    np.savez_compressed(path / "pixels.npz", start=start[:, 0], goal=goal)
    np.savez_compressed(path / "shared_rgb.npz", start=start, goal=goal)
    (path / "pixels.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    cli.add_argument("--sparse", action="store_true")
    cli.add_argument("--pixels", action="store_true")
    args = cli.parse_args()
    p = NumericOnly(args.path / "meta.bin") if args.sparse else args.path / "tworoom.h5"
    with h5py.File(p, "r") as h:
        rows = extract(h, args.path)
        if args.pixels:
            pixels(h, args.path, rows, args.sparse)
