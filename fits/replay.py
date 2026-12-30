"""Validate physical outcomes and rebuild tables from saved costs. Requires NumPy."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).resolve().parent
EXT = Path(os.getenv("SCENEAUDIT_EXTENSION", HERE.parent / "extension")).resolve()
sys.path.insert(0, str(EXT))
import doors
import rooms
from training_check import save, validate, verify_paths


def read(path):
    with np.load(path, allow_pickle=False) as source:
        return dict(source)


def check_bank(bank, paths):
    validate(bank)
    verify_paths(paths, bank)
    assert int(paths["data_seed"]) == 748116
    np.testing.assert_array_equal(np.unique(paths["openings"], return_counts=True),
                                  [[49, 101, 153], [128, 256, 128]])
    assert set(bank["door"]) == {62, 88, 114, 140}
    assert not np.intersect1d(paths["openings"], bank["door"]).size
    np.testing.assert_array_equal(bank["base"], np.repeat(np.arange(64), 4))
    np.testing.assert_array_equal(bank["shift"], np.tile([13, 13, 39, 39], 64))
    for key in ("init", "goal"):
        np.testing.assert_array_equal(bank[key][::4] + [0, 26], bank[key][2::4])
    np.testing.assert_array_equal(bank["door"][::4] + 26, bank["door"][2::4])
    np.testing.assert_array_equal(bank["menu"][::4], bank["menu"][2::4])
    for j, (s, g, menu, h) in enumerate(zip(bank["init"], bank["goal"],
                                             bank["menu"], bank["door"])):
        spec = rooms.Room(0, (0., 0.), int(h))
        trajectory = np.stack([[rooms.trajectory(spec, z, a) for a in menu] for z in s])
        dist = np.linalg.norm(trajectory[:, None] - g[None, :, None, None], axis=-1) / 16
        np.testing.assert_allclose(dist.min(-1), bank["closest"][j], atol=1e-7)
        np.testing.assert_allclose(dist[..., -1], bank["terminal"][j], atol=1e-7)
        rgb = [rooms.render(spec, z) for z in [*s, *g]]
        analytic = np.array([[doors.evaluate_one(a, b, menu) for b in rgb[2:]]
                             for a in rgb[:2]])
        np.testing.assert_array_equal(bank["analytic"][j], analytic)
        assert (np.take_along_axis(dist[..., -1], analytic[..., None], -1) < 1).all()
    winners = (bank["closest"] < 1).sum(-1)
    print("Plans per case", np.unique(winners, return_counts=True))
    print("Hit versus terminal disagreements", np.count_nonzero(
        (bank["closest"] < 1) != (bank["terminal"] < 1)), "of", bank["closest"].size)


def probes(bank):
    previous = read(EXT / "controls/doors/rooms_doors.npz")
    codes = read(EXT / "controls/doors/encoded.npz")
    for data, models in [(previous, {"lewm": codes["lewm_probe"], "ngc": codes["ngc_probe"]}),
                         (bank, {"lewm": bank["features"]})]:
        for shift in np.unique(data["shift"]):
            rows = data["shift"] == shift
            coord = np.concatenate([data["init"][rows], data["goal"][rows]], 1).reshape(-1, 2)
            heights = np.repeat(data["door"][rows], 4)
            ids = []
            for h, xy in zip(heights, coord):
                rgb = rooms.render(rooms.Room(0, (0., 0.), int(h)), xy)
                ids.append(hashlib.sha256(rgb.tobytes()).digest())
            _, first, inverse, reps = np.unique(
                ids, return_index=True, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(coord[first][inverse], coord)
            np.testing.assert_array_equal(heights[first][inverse], heights)
            label = (heights[first] == 49 + shift).astype(int)
            fold = coord[first, 0].astype(int) % 2
            assert len(label) == 2 * len(np.unique(coord, axis=0))
            assert all((label[fold == i].mean() == .5) for i in (0, 1))
            assert not set(coord[first][fold == 0, 0]) & set(coord[first][fold == 1, 0])
            for model, tensor in models.items():
                z = tensor[rows].reshape(len(ids), -1).astype(np.float64)
                assert np.isfinite(z).all()
                # One vector per unique image. Average any numerical differences
                # between encodings of the same pixels before centroid fitting.
                x = np.zeros((len(first), z.shape[1]))
                np.add.at(x, inverse, z)
                x /= reps[:, None]
                ok = np.zeros(len(x), dtype=bool)
                for f in (0, 1):
                    centers = np.stack([x[(fold != f) & (label == k)].mean(0) for k in (0, 1)])
                    pred = ((x[fold == f, None] - centers) ** 2).sum(-1).argmin(-1)
                    ok[fold == f] = pred == label[fold == f]
                yield dict(checkpoint=model, translation=shift, unique_n=len(x),
                           unique_correct=ok.sum(), unique_accuracy=ok.mean(),
                           even_n=(fold == 0).sum(), even_correct=ok[fold == 0].sum(),
                           odd_n=(fold == 1).sum(), odd_correct=ok[fold == 1].sum(),
                           displays=len(ids), display_correct=ok[inverse].sum(),
                           display_accuracy=ok[inverse].mean(),
                           max_duplicate_embedding_delta=np.abs(z - x[inverse]).max())


def outcomes(bank, costs, metric):
    assert costs.shape == (256, 2, 2, 8) and np.isfinite(costs).all()
    choice = costs.argmin(-1)
    wrong = choice[np.arange(256) ^ 1]
    def hit(index):
        return (np.take_along_axis(bank[metric], index[..., None], -1)[..., 0] < 1).astype(float)
    m, w = hit(choice), hit(wrong)
    l = (m + w) / 2
    # A second construction displays the top opening on every case, then
    # the bottom on every case, and averages their physical outcomes.
    top = bank["door"] == bank["shift"] + 49
    display_top = np.where(top[:, None, None], choice, wrong)
    display_bottom = np.where(top[:, None, None], wrong, choice)
    for display in (display_top, display_bottom):
        np.testing.assert_array_equal(display[::2], display[1::2])
    np.testing.assert_array_equal(l, (hit(display_top) + hit(display_bottom)) / 2)
    assert np.max(l.reshape(64, 2, -1).mean(-1)) <= .5
    return dict(aligned=m, random=l, swapped=w, alignment=m-l,
                changed=(choice != wrong).astype(float))


def audit(data, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    bank = read(data / "test.npz")
    paths = read(data / "paths.npz")
    check_bank(bank, paths)
    save(out, "probes.csv", list(probes(bank)))
    plan = hashlib.sha256((HERE / "PLAN.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    runs = sorted(data.glob("fit*.npz"))
    assert len(runs) in (1, 2, 3)
    estimates, counts, layouts, training = [], [], [], []
    rng = np.random.default_rng(6444)
    boot = rng.multinomial(64, np.full(64, 1/64), 40000) / 64
    scopes = [(0, 0, np.ones(256, dtype=bool))]
    for shift in (13, 39):
        scopes.append((shift, 0, bank["shift"] == shift))
        for gate in (49 + shift, 101 + shift):
            scopes.append((shift, gate, bank["door"] == gate))
    for seed, path in enumerate(runs, 6444):
        raw = read(path)
        assert raw["order_seed"] == seed and raw["data_seed"] == 748116
        assert raw["layout_seed"] == 200524 and str(raw["plan_hash"]) == plan
        for arm in ("fixed", "varied"):
            trace = raw[arm + "_loss"]
            assert trace.shape == (8, 40) and np.isfinite(trace).all()
            costs = raw[arm]
            ties = (costs == costs.min(-1, keepdims=True)).sum(-1) > 1
            print(seed, arm, "tied minima", ties.sum())
            for epoch, loss in enumerate(trace.mean(1), 1):
                training.append(dict(order=seed, arm=arm, epoch=epoch, mse=loss))
        for metric in ("closest", "terminal"):
            models = {arm: outcomes(bank, raw[arm], metric) for arm in ("fixed", "varied")}
            models["frozen"] = outcomes(bank, bank["frozen"], metric)
            for shift, gate, ix in scopes:
                tag = dict(order=seed, metric=metric, translation=shift or "all",
                           opening=gate or "both", n=int(ix.sum() * 4))
                for arm, outcome in models.items():
                    m, w = outcome["aligned"][ix], outcome["swapped"][ix]
                    counts.append(dict(**tag, arm=arm, **{k: v[ix].sum() for k, v in outcome.items()},
                                       swap_gains=(w > m).sum(), swap_losses=(w < m).sum()))
                if gate:
                    continue
                block = {}
                for name in ("aligned", "random", "swapped", "alignment", "changed"):
                    fixed, varied = (models[arm][name][ix] for arm in ("fixed", "varied"))
                    delta = varied - fixed
                    # Every row in a bootstrap column is a whole layout.
                    paired = np.stack((fixed, varied, delta), -1).reshape(64, -1, 3).mean(1)
                    block[name] = paired[:, 2]
                    ci = np.quantile(boot @ paired, [.025, .975], axis=0) * 100
                    means = paired.mean(0) * 100
                    estimates.append(dict(**tag, measure=name, fixed_pct=means[0],
                                          fixed_lo=ci[0, 0], fixed_hi=ci[1, 0],
                                          varied_pct=means[1], varied_lo=ci[0, 1], varied_hi=ci[1, 1],
                                          delta_pp=means[2], lo_pp=ci[0, 2], hi_pp=ci[1, 2],
                                          net_count=delta.sum(), positive_cells=(delta > 0).sum(),
                                          negative_cells=(delta < 0).sum()))
                    if not shift and metric == "closest":
                        print(seed, name, means.round(3), ci[:, 2].round(3))
                np.testing.assert_array_equal(block["aligned"], block["random"] + block["alignment"])
                for j in range(64):
                    layouts.append(dict(order=seed, metric=metric, translation=shift or "all",
                                        base=j, cells=tag["n"] // 64, **{k: v[j] for k, v in block.items()}))
    for filename, table in (("counts", counts), ("effects", estimates),
                            ("layouts", layouts), ("training", training)):
        save(out, filename + ".csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    audit(**vars(parser.parse_args()))
