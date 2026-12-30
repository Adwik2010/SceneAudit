"""Rebuild the new draw, fits and evaluation bank on CPU. See PLAN.md."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EXT = Path(os.getenv("SCENEAUDIT_EXTENSION", HERE.parent / "extension")).resolve()
sys.path.insert(0, str(EXT))
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1")

import numpy as np
import torch
import adapt
import doors
import infer
import training_check

DATA = 748116
TEST = 200524
LOCK = "6b2140287eaa1bc9827ee03c7ac5258a064b226bdb1e557f4fe392e3468f62e8"


@torch.inference_mode()
def make_test(weights, cache, out):
    doors.generate(cache / "test", seed=TEST, shifts=(13, 39))
    with np.load(cache / "test/rooms_doors.npz") as raw:
        bank = dict(raw)
    training_check.validate(bank)
    images = bank.pop("rgb").reshape(-1, 224, 224, 3)
    net = infer.network(weights, "rooms")
    vectors = []
    for i in range(0, len(images), 24):
        x = infer.transform(images[i:i+24])[:, None]
        vectors.append(net.encode({"pixels": x})["emb"][:, 0])
    bank["features"] = torch.cat(vectors).reshape(-1, 4, 192).numpy()
    bank["frozen"] = adapt.score(net, bank)
    np.savez_compressed(out / "test.npz", **bank)
    return bank


def run(weights, cache, out, seed):
    assert hashlib.sha256((HERE / "PLAN.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == LOCK
    cache.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    adapt.begin = time.monotonic()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    train = cache / "first.npz"
    if not train.exists():
        adapt.generate(infer.network(weights, "rooms"), train, DATA)
    with np.load(train) as raw:
        data = dict(raw)
    for k, v in zip(("starts", "targets", "moves", "openings"), adapt.examples(DATA)):
        np.testing.assert_array_equal(data[k], v)
    training_check.verify_paths(data, adapt.bank)
    inputs = {key: val for key, val in data.items() if key not in ("fixed", "varied")}
    if seed == 6444:
        np.savez_compressed(out / "paths.npz", data_seed=DATA, **inputs)
        test = make_test(weights, cache, out)
    else:
        with np.load(out / "test.npz") as raw:
            test = dict(raw)
    record = dict(data_seed=DATA, order_seed=seed, layout_seed=TEST,
                  plan_hash=LOCK, torch_version=str(torch.__version__),
                  numpy_version=np.__version__)
    print("Training", seed, round(time.monotonic() - adapt.begin, 1), flush=True)
    for mode in ("fixed", "varied"):
        net = infer.network(weights, "rooms")
        record[mode + "_loss"] = adapt.fit(net, data, mode, seed)
        record[mode] = adapt.score(net, test)
        print("Scored", mode, round(time.monotonic() - adapt.begin, 1), flush=True)
        np.savez_compressed(cache / f"partial{seed}.npz", **record)
    np.savez_compressed(out / f"fit{seed}.npz", **record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=int, choices=(6444, 6445, 6446), default=6444)
    run(**vars(cli.parse_args()))
