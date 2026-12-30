"""Extract native start and goal RGB decodes. Only needed to regenerate inputs.npz."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import blosc
import h5py
import numpy as np
import zstandard

HERE = Path(__file__).resolve().parent


def main():
    t = time.perf_counter()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="pinned sparse TwoRoom directory")
    cli.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    args = cli.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    import room_blind as rb
    from upstream.rooms.trials import NumericOnly

    pins = json.loads((args.extension / "weighting/pixels.json").read_text())
    meta = args.data / "meta.bin"
    with meta.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == pins["metadata_sha256"]
    with h5py.File(NumericOnly(meta), "r") as f:
        e = f["ep_idx"][:]
        p = f["proprio"][:]
        valid = np.flatnonzero(f["step_idx"][:] + 25 < f["ep_len"][:].astype("i8")[e])
        official = rb.load(rb.OUT, "official")
        sample = rb.load(rb.OUT, "confirmation")
        assert len(valid) == 670809 and valid[-1] == pins["omitted_row"]
        np.testing.assert_array_equal(np.sort(np.random.default_rng(42).choice(valid[:-1], 50, replace=False)), official["idx"])
        rows = valid[:-1]
        rows = rows[(e[rows] >= 8000) & ~np.isin(e[rows], official["episode"])]
        assert len(rows) == 134345 and np.all(e[rows] == e[rows + 25])
        frames, index = np.unique(np.r_[rows, rows + 25], return_inverse=True)
        start, goal = np.split(index, 2)
        pixels = f["pixels"]
        assert pixels.chunks == (100, 224, 224, 3)
        blocks = []
        for chunk in np.unique(frames // 100):
            info = pixels.id.get_chunk_info_by_coord((int(chunk)*100, 0, 0, 0))
            lo, hi = np.searchsorted(frames, [chunk*100, chunk*100+100])
            blocks.append((info.byte_offset + 512, info.size, lo, hi))

    # Decode once per distinct image. No positions enter the RGB decoder.
    blosc.set_nthreads(1)
    xy = np.full((len(frames), 2), -1, dtype="i2")
    archive = args.data / "tworoom.tar.zst"
    with archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == pins["archive_sha256"]
    with archive.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for j, (offset, size, lo, hi) in enumerate(sorted(blocks)):
            stream.seek(offset)
            batch = np.frombuffer(blosc.decompress(stream.read(size)), "u1").reshape(100,224,224,3)
            for k in range(lo, hi):
                xy[k] = rb.locate(batch[frames[k] % 100])
            if j % 500 == 0:
                print(j, len(blocks), round(time.perf_counter()-t, 2), flush=True)
    assert (xy >= 0).all()
    with np.load(args.extension / "weighting/decoded.npz") as d:
        np.testing.assert_array_equal(rows, d["rows"][:-1])
        np.testing.assert_array_equal(xy[goal], d["xy"][:-1])
    draw = np.searchsorted(rows, sample["idx"])
    np.testing.assert_array_equal(rows[draw], sample["idx"])
    for label, ix in [("start", start), ("goal", goal)]:
        rendered = rb.from_rgb(sample[label])
        print(label, "decoded differences from rerender on original draws",
              np.sum(np.any(xy[ix[draw]] != rendered, axis=1)))
    np.savez_compressed(HERE/"inputs.npz", row=rows, episode=e[rows], start=p[rows],
                        goal=p[rows+25], rgb_start=xy[start], rgb_goal=xy[goal])
    print(len(frames), "distinct frames", round(time.perf_counter()-t, 2), "s")


if __name__ == "__main__":
    main()
