"""Reproduce the reachability witness and single-feedback test on the weighted rows."""
import json
import time

import h5py
import numpy as np

from feedback import OUT, inputs, sha
from policy import plan


def main():
    t0 = time.perf_counter()
    rb, meta, rows, ep, start, target, observed = inputs()
    from upstream.rooms.trials import NumericOnly

    for line in (OUT / "freeze.sha256").read_text().splitlines():
        digest, name = line.split()
        assert rb.digest(OUT / name) == digest
    unchanged = (observed == start).all(1)
    before = np.linalg.norm(start-target, axis=1) < 16
    waited = np.linalg.norm(observed-target, axis=1) < 16
    assert waited.sum() == 12290
    masks = dict(all=np.ones(len(rows), bool), outside=~before,
                 still_outside=~waited, moved=~unchanged)
    report = dict(numpy=np.__version__, h5py=h5py.__version__,
                  episodes=len(np.unique(ep)), windows=len(rows),
                  unchanged=int(unchanged.sum()), moved=int((~unchanged).sum()),
                  entered=int((waited & ~before).sum()), exited=int((before & ~waited).sum()))
    print(report, flush=True)

    def evaluate(name, controls):
        path = rb.simulate(observed, target, controls, paths=True)
        hits = np.linalg.norm(path-target[:,None], axis=2) < 16
        success = waited | hits.any(1)
        exact = (path[:, -1] == target).all(1)
        # Check full-horizon scores against the frozen threshold implementation.
        full = np.concatenate((np.zeros_like(controls), controls), axis=1)
        assert np.array_equal(rb.simulate(start, target, full) < 256, success)
        counts = dict(windows=np.ones(len(rows), bool), hit25=waited,
                      hit50=success, terminal50=hits[:, -1], exact50=exact)
        report[name] = {k: {m: int((v & subset).sum()) for m, v in counts.items()}
                        for k, subset in masks.items()}
        print(name, report[name], flush=True)
        return path

    with h5py.File(NumericOnly(meta), "r") as f:
        demo = f["action"][:][rows[:,None] + np.arange(25)]
        reference = f["proprio"][:][rows[:,None] + np.arange(1,26)]
    assert np.isfinite(demo).all()
    assert np.array_equal(rb.simulate(start, target, demo, paths=True), reference)
    witness = evaluate("privileged_replay", demo)
    assert np.array_equal(witness[unchanged], reference[unchanged])
    report["privileged_max_endpoint_error_px"] = float(
        np.linalg.norm(witness[:, -1]-target, axis=1).max())
    del witness, reference, demo
    with np.load(rb.HERE / "weighting" / "decoded.npz") as goals:
        assert sha(goals["xy"].astype("<i2")) == (
            "f69e392482cc78d03dc46ea102a28abf53859a8ade7905a85f49f4b1cf500cf2")
        assert np.array_equal(goals["rows"][:-1], rows) and goals["rows"][-1] == 920783
        g = goals["xy"][:-1]
    pixels = json.loads((OUT / "pixels.json").read_text())
    with np.load(OUT / "feedback.npz") as obs:
        assert np.array_equal(obs["rows"], rows)
        p = obs["xy"]
        assert sha(p) == pixels["xy_sha256"]
    path = evaluate("one_rgb_update", plan(p, g))
    d = np.linalg.norm(path-target[:,None], axis=2)
    report["misses"] = [
        dict(row=int(rows[i]), episode=int(ep[i]), feedback=p[i].tolist(),
             decoded_goal=g[i].tolist(), endpoint=path[i,-1].tolist(),
             best_last_block_px=float(d[i].min()))
        for i in np.flatnonzero(~waited & (d.min(1) >= 16))]
    rb.write(OUT / "results.json", report)
    np.savez_compressed(OUT / "labels.npz", rows=rows, episode=ep, start=start, goal=target)
    print("seconds", round(time.perf_counter()-t0, 2), "CPU", time.process_time())


if __name__ == "__main__":
    main()
