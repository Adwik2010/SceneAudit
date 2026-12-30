"""Discard Blosc image payloads while retaining logical file offsets for HDF5.
Replays only numeric columns. Reads 3.4GB compressed tar; output is NOT a full HDF5 file.
"""

import pathlib, sys, time, hashlib, struct

d = pathlib.Path(sys.argv[1])
try:
    from compression import zstd

    z = zstd.ZstdDecompressor()
except ImportError:
    import zstandard

    z = zstandard.ZstdDecompressor().decompressobj()
start = time.time()
h = hashlib.sha256()
total = 3425937909
magic = bytes.fromhex("02 01 21 01 00 b0 e5 00 00 00 02 00")
if (d / "tworoom.tar.zst").stat().st_size != total:
    raise RuntimeError("Incomplete download")
with (
    open(d / "tworoom.tar.zst", "rb") as f,
    open(d / "meta.tmp", "wb", buffering=1024**2) as o,
):
    pos = 0
    b = b""
    n = 0
    cut = 0

    def save(chunk):
        global cut
        if chunk:
            o.write(struct.pack("<QI", pos, len(chunk)) + chunk)
        cut += len(chunk)

    while f.tell() < total:
        chunk = f.read(1024**2)
        if not chunk:
            raise EOFError
        h.update(chunk)
        b += z.decompress(chunk)
        if not pos:
            assert b[:10] == b"tworoom.h5"
            b = b[512:]
        i = 0
        while len(b) - i >= 16:
            j = b.find(magic, i)
            if j < 0:
                j = len(b) - 15
            save(b[i:j])
            pos += j - i
            i = j
            if len(b) - i < 16:
                break
            size = int.from_bytes(b[i + 12 : i + 16], "little")
            assert 16 < size < 15_100_000
            if len(b) - i < size:
                break
            i += size
            pos += size
            n += 1
        b = b[i:]
        if f.tell() % (128 * 1024**2) == 0:
            print(f.tell(), pos, cut, n, time.time() - start, flush=True)
    save(b)
    print(
        "sha256",
        h.hexdigest(),
        "eof",
        z.eof,
        "length",
        pos + len(b),
        "saved",
        cut,
        "skipped",
        n,
        flush=True,
    )
    if (
        not z.eof
        or h.hexdigest()
        != "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
    ):
        raise RuntimeError("Archive failed integrity check")
    if cut != 168347950 or n != 19109:
        raise RuntimeError("Unexpected sparse layout")
(d / "meta.tmp").replace(d / "meta.bin")
