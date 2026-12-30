"""Extract goal-only inputs for the window census. Requires the pinned sparse archive."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import blosc
import h5py
import numpy as np
import zstandard

OUT = Path(__file__).resolve().parent
ARCHIVE = "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
META = "427f31dc46ed9407285fb84bb66970c44c350f2bfec738260314c9dce7c5f85e"


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("data", type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(a.extension.resolve()))
    import room_blind as rb
    from upstream.rooms.trials import NumericOnly

    lock = json.loads((rb.OUT / "freeze.json").read_text())
    assert rb.digest(rb.SOURCE) == lock["source"]
    assert rb.digest(rb.HERE / "rooms.py") == lock["simulator"]
    assert rb.digest(rb.OUT / "policy.json") == lock["policy"]
    for name in ["confirmation_blind.npz", "official_blind.npz"]:
        assert rb.array_digest(rb.OUT / name) == lock["input_files"][name]
    with (a.data / "meta.bin").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == META
    with h5py.File(NumericOnly(a.data / "meta.bin"), "r") as h:
        ep = h["ep_idx"][:].astype("i8")
        step = h["step_idx"][:].astype("i8")
        n = h["ep_len"][:].astype("i8")
        off = h["ep_offset"][:].astype("i8")
        prop = h["proprio"][:]
        assert len(n) == 10000 and np.all(n >= 26)
        assert np.array_equal(ep, np.repeat(np.arange(len(n)), n))
        assert np.array_equal(step + off[ep], np.arange(len(ep)))
        valid = np.flatnonzero(step <= n[ep] - 26)
        official = np.sort(np.random.default_rng(42).choice(valid[:-1], 50, replace=False))
        np.testing.assert_array_equal(official, rb.load(rb.OUT, "official")["idx"])
        keep = (np.arange(len(n)) >= 8000) & ~np.isin(np.arange(len(n)), ep[official])
        rows = valid[keep[ep[valid]]]
        draws = (off + np.random.default_rng(20261229).integers(n - 25))[keep]
        known = rb.load(rb.OUT, "confirmation")
        for k, x in dict(idx=draws, episode=ep[draws], start=prop[draws], goal=prop[draws+25]).items():
            np.testing.assert_array_equal(x, known[k])
        assert rows[-1] == valid[-1] and np.array_equal(ep[rows], ep[rows+25])
        obs = h["observation"][:]
        assert np.all(obs[:, 4:] == [112, 49, 0, 0, 0, 0])
        assert np.array_equal(obs[:, :2], prop)
        src = h["pixels"]
        assert src.chunks == (100, 224, 224, 3)
        requests = {}
        for i, chunk in enumerate((rows+25)//100):
            requests.setdefault(int(chunk), []).append(i)
        chunks = []
        for chunk, indices in requests.items():
            info = src.id.get_chunk_info_by_coord((chunk*100, 0, 0, 0))
            chunks.append((info.byte_offset + 512, info.size, indices))
    print("Eligible, requested, draws, chunks:", len(valid), len(rows), len(draws), len(chunks), flush=True)
    blosc.set_nthreads(1)
    xy = np.full((len(rows), 2), -1, dtype="i2")
    render_xy = np.zeros((len(draws), 2), dtype="i2")
    idx = np.full(len(rows), -1)
    idx[np.searchsorted(rows, draws)] = np.arange(len(draws))
    diff = np.zeros((len(draws), 2), dtype=int)
    room = rb.rooms.Room(0, (0., 0.))
    hashes = [None]*len(draws)
    hsh = hashlib.sha256()

    class Reader:
        def read(self, size):
            data = f.read(size)
            hsh.update(data)
            return data

    with (a.data / "tworoom.tar.zst").open("rb") as f:
        reader = Reader()
        with zstandard.ZstdDecompressor().stream_reader(reader, closefd=False) as rd:
            for j, (offset, size, indices) in enumerate(sorted(chunks)):
                rd.seek(offset)
                block = np.frombuffer(blosc.decompress(rd.read(size)), "u1").reshape(100,224,224,3)
                for i in indices:
                    frame = block[(rows[i] + 25) % 100]
                    xy[i] = rb.locate(frame)
                    k = idx[i]
                    if k >= 0:
                        image = rb.rooms.render(room, prop[rows[i]+25])
                        render_xy[k] = rb.locate(image)
                        delta = np.abs(image.astype("i2") - frame)
                        diff[k] = np.count_nonzero(delta), delta.max()
                        hashes[k] = hashlib.sha256(frame).digest()
                if j % 500 == 0:
                    print(j, round(time.perf_counter()-start, 2), flush=True)
        while reader.read(1024*1024):
            pass
    assert hsh.hexdigest() == ARCHIVE and np.all(xy >= 0)
    np.savez_compressed(OUT/"decoded.npz", rows=rows, xy=xy, rendered=render_xy)
    report = dict(archive_sha256=ARCHIVE, metadata_sha256=META,
                  official_pool=len(valid)-1, omitted_row=int(valid[-1]),
                  eligible=len(rows), chunks=len(chunks), native_goals_decoded=len(xy),
                  comparisons=len(draws), channel_values=len(draws)*224*224*3,
                  channels_changed=int(diff[:,0].sum()), max_abs_delta=int(diff[:,1].max()),
                  images_changed=int(np.count_nonzero(diff[:,0])),
                  coords_changed=int((xy[idx>=0] != render_xy).any(1).sum()),
                  sha256_concatenated_draw_frame_digests=hashlib.sha256(b"".join(hashes)).hexdigest(),
                  numpy=np.__version__, h5py=h5py.__version__, zstandard=zstandard.__version__,
                  blosc=blosc.__version__)
    (OUT/"pixels.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, "seconds", round(time.perf_counter()-start, 2), "CPU", time.process_time())


if __name__ == "__main__":
    main()
