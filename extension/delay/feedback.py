"""Build the single-observation inputs. Run before score.py, with the same arguments."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def inputs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    import room_blind as rb
    from upstream.rooms.trials import NumericOnly

    lock = json.loads((rb.OUT / "freeze.json").read_text())
    assert rb.digest(rb.SOURCE) == lock["source"]
    assert rb.digest(rb.HERE / "rooms.py") == lock["simulator"]
    meta = args.data / "meta.bin"
    with meta.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == (
            "427f31dc46ed9407285fb84bb66970c44c350f2bfec738260314c9dce7c5f85e")
    with h5py.File(NumericOnly(meta), "r") as f:
        ep = f["ep_idx"][:]
        n = f["ep_len"][:].astype("i8")
        valid = np.flatnonzero(f["step_idx"][:] <= n[ep] - 26)[:-1]
        official = np.sort(np.random.default_rng(42).choice(valid, 50, replace=False))
        assert sha(official.astype("<i8")) == (
            "f1663cc001bdfd5fb76d06a01576e55d4081fe39d49cd7c8a9b003156148649e")
        rows = valid[(ep[valid] >= 8000) & ~np.isin(ep[valid], ep[official])]
        assert len(rows) == 134345 and len(np.unique(ep[rows])) == 1990
        assert np.array_equal(ep[rows], ep[rows+25])
        pos = f["proprio"][:]
    start, target = pos[rows], pos[rows+25]
    wait = rb.simulate(start, target, np.zeros((1,25,2), "f"), paths=True)
    assert np.all(wait == wait[:, :1])
    return rb, meta, rows, ep[rows], start, target, wait[:, -1]


def main():
    t0 = time.perf_counter()
    rb, _, rows, _, _, _, observed = inputs()
    room = rb.rooms.Room(0, (0., 0.))
    coords = np.empty((len(rows),2), dtype="<i2")
    h = hashlib.sha256()
    for i, state in enumerate(observed):
        frame = rb.rooms.render(room, state)
        h.update(frame)
        coords[i] = rb.locate(frame)
        if i % 25000 == 0:
            print(i, round(time.perf_counter()-t0, 2), flush=True)
    np.savez_compressed(OUT / "feedback.npz", rows=rows, xy=coords)
    rb.write(OUT / "pixels.json", dict(
        step25_renderer="rooms.render", frames=len(rows), numpy=np.__version__,
        rgb_sha256=h.hexdigest(), xy_sha256=sha(coords),
        rows_sha256=sha(rows.astype("<i8"))))
    print("seconds", round(time.perf_counter()-t0, 2), "CPU", time.process_time())


if __name__ == "__main__":
    main()
