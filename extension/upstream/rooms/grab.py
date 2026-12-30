"""Fetch the pinned public archive, resuming interrupted HTTP transfers."""

import urllib.request as u, time, sys, pathlib

p = "https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/6903a2de048b13819d812da0b4dd661290bc01e4/tworoom.tar.zst"
out = pathlib.Path(sys.argv[1]) / "tworoom.tar.zst"
out.parent.mkdir(parents=True, exist_ok=True)
total = 3425937909
for i in range(3):
    start = out.stat().st_size if out.exists() else 0
    if start == total:
        break
    print(start, total, flush=True)
    try:
        with u.urlopen(
            u.Request(p, headers={"Range": f"bytes={start}-{total - 1}"}), timeout=60
        ) as f:
            if (
                f.status != 206
                or f.headers["Content-Range"] != f"bytes {start}-{total - 1}/{total}"
            ):
                raise RuntimeError("Unexpected HTTP range")
            t = time.monotonic()
            with out.open("ab") as o:
                while d := f.read(1024**2):
                    o.write(d)
                    if o.tell() % (32 * 1024**2) == 0:
                        print(
                            o.tell(),
                            (o.tell() - start) / 1024**2 / (time.monotonic() - t),
                            flush=True,
                        )
    except Exception as e:
        print(e, flush=True)
if not out.exists() or out.stat().st_size != total:
    raise RuntimeError("Incomplete download")
