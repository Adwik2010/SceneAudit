"""Read native argmaxes from compressed HDF5 chunks for the CLEAR TwoRoom pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import h5py

HERE = Path(__file__).resolve().parent
DEFAULT_EXTENSION = HERE.parents[1] if HERE.parent.name == "clear" else HERE.parent / "extension"
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("data", type=Path, help="directory with meta.bin and tworoom.tar.zst")
cli.add_argument("--archive", type=Path, help="custom path to tworoom.tar.zst")
cli.add_argument("--clear", type=Path, required=True, help="CLEAR root containing manifests/")
cli.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION)
cli.add_argument("--out", type=Path, default=HERE)
args = cli.parse_args()
if not __debug__:
    raise RuntimeError("Keep assertions enabled")
sys.path.insert(0, str(args.extension))
from upstream.rooms.trials import NumericOnly
from room_blind import locate


def decode(data, clear):
    import blosc
    import zstandard

    blosc.set_nthreads(1)
    manifests = sorted((clear / "manifests/v0.8/tworoom").glob("*-seed*-n100.json"))
    assert len(manifests) == 6
    rows = sorted({pair[field] for manifest in manifests
                   for pair in json.loads(manifest.read_text())["pairs"]
                   for field in ("start_row", "goal_row")})
    needed = {}
    with h5py.File(NumericOnly(data / "meta.bin"), "r") as f:
        source = f["pixels"]
        assert source.chunks == (100, 224, 224, 3)
        for r in rows:
            info = source.id.get_chunk_info_by_coord((r // 100 * 100, 0, 0, 0))
            needed.setdefault((info.byte_offset, info.size), []).append(r)
    results = {}
    print(f"{len(rows)} unique rows from {len(needed)} chunks", flush=True)
    archive = args.archive or data / "tworoom.tar.zst"
    with archive.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
    with archive.open("rb") as fp, zstandard.ZstdDecompressor().stream_reader(fp) as stream:
        for idx, (offset, size) in enumerate(sorted(needed)):
            stream.seek(offset + 512)
            images = np.frombuffer(blosc.decompress(stream.read(size)), dtype="u1").reshape(100, 224, 224, 3)
            for r in needed[(offset, size)]:
                frame = images[r % 100]
                results[r] = [*locate(frame).tolist(), hashlib.sha256(frame).hexdigest()]
            if idx % 200 == 0:
                print(f"chunk {idx}", flush=True)
    assert len(results) == len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "native.json").write_text(json.dumps(results, sort_keys=True, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    decode(args.data, args.clear)
