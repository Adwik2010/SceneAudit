"""Scene-blind TwoRoom control. Run prepare, fit, evaluate in that order."""

import argparse
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import rooms

HERE = Path(__file__).resolve().parent
OUT = HERE / "controls" / "room_blind"
SOURCE = Path(__file__)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(path):
    h = hashlib.sha256()
    with np.load(path) as f:
        for k in sorted(f.files):
            a = f[k]
            h.update(repr((k, a.dtype.str, a.shape)).encode("ascii"))
            h.update(a.tobytes())
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def prepare(root):
    import h5py
    from upstream.rooms.trials import NumericOnly

    with h5py.File(NumericOnly(root / "meta.bin"), "r") as f:
        lengths = f["ep_len"][:].astype(np.int64)
        offsets = f["ep_offset"][:]
        prop = f["proprio"][:]
        assert len(lengths) == 10000 and lengths.min() >= 26
    with np.load(root / "trials.npz") as t:
        official = t["indices"]
        ids = t["episode"]
        assert len(np.unique(ids)) == 50
        assert (
            hashlib.sha256(official.astype("<i8").tobytes()).hexdigest()
            == "f1663cc001bdfd5fb76d06a01576e55d4081fe39d49cd7c8a9b003156148649e"
        )
        assert np.array_equal(t["start"], prop[official])
        assert np.array_equal(t["target"], prop[official + 25])
    rng = np.random.default_rng(20261229)
    rows = offsets + rng.integers(lengths - 25)
    pool = np.flatnonzero(~np.isin(np.arange(len(lengths)), ids))
    for key, group in [
        ("train", pool[pool < 7500]),
        ("validation", pool[(pool >= 7500) & (pool < 8000)]),
        ("confirmation", pool[pool >= 8000]),
        ("official", ids),
    ]:
        r = official if key == "official" else rows[group]
        np.savez(
            root / (key + "_blind.npz"),
            episode=group,
            idx=r,
            start=prop[r],
            goal=prop[r + 25],
        )
        print(key, len(r))


def load(root, key):
    with np.load(root / (key + "_blind.npz")) as f:
        return {k: f[k] for k in f.files}


def simulate(pos, goal, controls, paths=False):
    """Float32 batched dynamics. Leading dimensions broadcast across policies."""
    x, y = np.moveaxis(pos, -1, 0)
    gx, gy = np.moveaxis(goal, -1, 0)
    best = np.float32(np.inf)
    data = []
    delta = np.clip(np.asarray(controls, dtype="f"), -1.0, 1.0) * 5
    for t, a in enumerate(np.moveaxis(delta, -2, 0), 1):
        old = x
        x = np.clip(x + a[..., 0], 21.0, 203.0)
        y = np.clip(y + a[..., 1], 21.0, 203.0)
        blocked = np.abs(y - 49.0) > 15.75
        x = np.where(blocked & (old < 112.0) & (x > 100.0), np.float32(99.5), x)
        x = np.where(blocked & (old >= 112.0) & (x < 124.0), np.float32(124.5), x)
        if paths:
            data.append(np.stack([x, y], axis=-1))
        else:
            d2 = (gx - x) ** 2 + (gy - y) ** 2
            best = np.minimum(best, d2)
    return np.stack(data, axis=-2) if paths else best


def spirals():
    paths = []
    for rise in (2, 3, 4):
        for diagonal in (0, 1):
            for turn in (1, -1):
                for rot in range(4):
                    dirs = np.array(
                        [[1, diagonal], [-diagonal, 1], [-1, -diagonal], [diagonal, -1]]
                    )
                    a = np.concatenate(
                        [
                            np.tile(dirs[(rot + turn * i) % 4], (rise * (i + 1), 1))
                            for i in range(9)
                        ]
                    )
                    paths.append(a[:50])
    return np.array(paths, dtype="f")


def optimize(train):
    """Evolution over 50 raw controls, warm-started from square/diamond spirals."""
    rng = np.random.default_rng(20261230)
    pos, goal = train["start"], train["goal"]
    init = spirals()
    hall = [*init]
    for restart in range(12):
        pop = init.copy()
        if restart >= 3:
            rot = np.arange(48) % 4
            pick = rot == (restart % 4)
            pop = pop[pick][rng.integers(0, pick.sum(), len(pop))]
        for generation in range(100):
            sub = rng.choice(len(pos), 768, replace=False)
            d = simulate(pos[sub], goal[sub], pop[:, None])
            soft = np.minimum(1.0, 256.0 / np.maximum(d, 1.0)).mean(1)
            value = (d < 256).mean(1) + 0.15 * soft
            elite = pop[np.argsort(-value, kind="stable")[:8]]
            if generation % 10 == 0 or generation == 99:
                hall.extend(elite[:2])
            children = elite[rng.integers(0, len(elite), 40)].copy()
            for child in children:
                start = int(rng.integers(50))
                end = min(50, start + int(rng.integers(1, 10)))
                op = rng.integers(6)
                if op == 0:
                    child[start:] = elite[rng.integers(len(elite)), start:]
                elif op == 1:
                    child[start:end] = rng.choice([-1.0, 1.0], 2)
                elif op == 2:
                    child[start:end] = np.roll(child[start:end], 1, axis=0)
                elif op == 3:
                    child[start:end, rng.integers(2)] *= -1
                elif op == 4:
                    child[start:end] += rng.normal(0, 0.45, (1, 2))
                else:
                    child[start:end] = rng.uniform(-1.0, 1.0, 2)
            pop = np.concatenate([elite, np.clip(children, -1.0, 1.0)])
        print("evolution restart", restart + 1, flush=True)
    hall = np.stack(hall)
    scores = np.concatenate(
        [
            (simulate(pos, goal, block[:, None]) < 256).mean(1)
            for block in np.array_split(hall, 15)
        ]
    )
    return hall[np.argsort(-scores, kind="stable")[:15]]


def locate(frame):
    """Decode red-dot center from goal RGB only. Top-left tie breaking is fixed."""
    assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
    red = frame[:, :, 0].astype("i2") - frame[:, :, 1]
    y, x = np.unravel_index(red.argmax(), red.shape)
    return np.array([x, y])


def sweep_policy(coords, params):
    """Reflect to a canonical room. Move to an outer wall, then sweep vertically."""
    anchor, overlap, margin, orientation = params
    x, y = coords.T
    sx = np.where(x <= 112, 1, -1)
    sy = np.where(y <= 112, 1, -1)
    x = np.minimum(x, 224 - x)
    edge = np.minimum(y, 224 - y) - 21
    ret = np.minimum(x, 99) - 21
    time = np.arange(50)[None]
    vx = np.where(
        time < anchor, -1.0, np.clip(ret[:, None] / 5 - (time - anchor), 0.0, 1.0)
    )
    sweep = anchor + np.ceil(ret / 5).astype(int) - overlap
    remaining = 50 - sweep
    travel = np.where(edge <= 5 * remaining + margin, sweep, np.floor(remaining / 2))
    if orientation == 1:
        sy = -sy
        travel = np.floor(remaining / 2)
    vy = np.where(
        time < travel[:, None], -1.0, np.where(time < sweep[:, None], 0.0, 1.0)
    )
    return np.stack([vx * sx[:, None], vy * sy[:, None]], -1).astype("f")


def door_policy(coords, params):
    """Drive toward the upper outer corner. A short downward pulse opens the door."""
    t, hold, r = params
    x, y = coords.T
    sx = np.where(x <= 112, 1, -1)
    x = np.minimum(x, 224 - x)
    tx = 50 - np.ceil(np.maximum(x - 21 - r, 0) / 5).astype(int)
    ty = 50 - np.ceil(np.maximum(y - 21 - r, 0) / 5).astype(int)
    i = np.arange(50)[None]
    vx = np.where(i < tx[:, None], -1.0, 1.0)
    vy = np.where(
        i < t,
        -1.0,
        np.where(
            i < t + hold,
            1.0,
            np.where(i < t + 8, 0.0, np.where(i < ty[:, None], -1.0, 1.0)),
        ),
    )
    return np.stack([vx * sx[:, None], vy], -1).astype("f")


def goal_policy(coords, p):
    door = door_policy(coords, p["door"])
    sweep = sweep_policy(coords, p["sweep"])
    return np.where((coords[:, 1] <= p["threshold"])[:, None, None], door, sweep)


def act_blind(policy):
    return np.asarray(policy["blind"], dtype=np.float32)


def act_goal(goal_rgb, policy):
    return goal_policy(locate(goal_rgb)[None], policy)[0]


def from_rgb(goals):
    spec = rooms.Room(0, (0.0, 0.0))
    return np.stack([locate(rooms.render(spec, p)) for p in goals])


def fit(root):
    train = load(root, "train")
    val = load(root, "validation")
    vpos, vgoal = val["start"], val["goal"]
    coords = from_rgb(vgoal)
    grid = [
        [a, b, c, o]
        for a in [16, 17, 18, 20, 22, 14]
        for b in [0, 1, 2, 3]
        for c in [0, 5, 10, 15]
        for o in [0, 1]
        if not o or c == 0
    ]
    scores = [
        int(np.sum(simulate(vpos, vgoal, sweep_policy(coords, p)) < 256)) for p in grid
    ]
    j = int(np.argmax(scores))
    print("sweep validation", scores[j], len(vpos), grid[j], flush=True)
    sv = simulate(vpos, vgoal, sweep_policy(coords, grid[j])) < 256
    combos = []
    for t in range(9, 17):
        for h in (3, 4, 5, 6):
            for r in (10, 8, 4, 0):
                p = [t, h, r]
                dv = simulate(vpos, vgoal, door_policy(coords, p)) < 256
                for threshold in [110, 100, 120, 90, 130, 140, 150]:
                    combos.append(
                        (
                            int(np.where(coords[:, 1] <= threshold, dv, sv).sum()),
                            p,
                            threshold,
                        )
                    )
    hit, door, threshold = max(combos, key=lambda x: x[0])
    print("door + sweep validation", hit, door, threshold, flush=True)
    finalists = optimize(train)
    hits = (simulate(vpos, vgoal, finalists[:, None]) < 256).sum(1)
    i = int(np.argmax(hits))
    print("fixed validation", hits.tolist(), len(vpos), flush=True)
    policy = dict(
        blind=finalists[i].tolist(),
        sweep=grid[j],
        door=door,
        threshold=threshold,
        n_validation=len(vpos),
        blind_validation_hits=hits.tolist(),
        sweep_validation_hits=scores[j],
        goal_validation_hits=hit,
        n_sweep_variants=len(grid),
        n_goal_variants=len(combos),
        n_training=len(train["start"]),
    )
    write(OUT / "policy.json", policy)


def freeze(root):
    if (OUT / "summary.json").exists():
        raise RuntimeError("Results already present")
    inputs = ["trials.npz", "pixels.npz"]
    inputs.extend(
        name + "_blind.npz"
        for name in ("train", "validation", "official", "confirmation")
    )
    write(
        OUT / "freeze.json",
        dict(
            source=digest(SOURCE),
            simulator=digest(HERE / "rooms.py"),
            policy=digest(OUT / "policy.json"),
            numpy=np.__version__,
            input_files={name: array_digest(root / name) for name in inputs},
        ),
    )


def wilson(hits):
    n = len(hits)
    k = int(hits.sum())
    p = k / n
    z = 1.959963984540054
    a = (p + z * z / (2 * n)) / (1 + z * z / n)
    b = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(hits=k, n=n, rate=p, ci=[max(0.0, a - b), min(1.0, a + b)])


def bootstrap(x, y):
    values = x.astype("f8") - y.astype("f8")
    rng = np.random.default_rng(20261231)
    means = np.concatenate(
        [
            values[rng.integers(len(values), size=(100, len(values)))].mean(1)
            for _ in range(100)
        ]
    )
    return dict(
        difference=float(values.mean()), ci=np.quantile(means, [0.025, 0.975]).tolist()
    )


def evaluate_split(root, key, policy):
    data = load(root, key)
    n = len(data["episode"])
    assert len(np.unique(data["episode"])) == n
    neutral = rooms.Room(0, (0.0, 0.0))
    rendered = np.stack(
        [act_goal(rooms.render(neutral, g), policy) for g in data["goal"]]
    )
    if key == "official":
        true_images = np.load(root / "pixels.npz")["goal"]
        act = np.stack([act_goal(frame, policy) for frame in true_images])
        coords = np.stack([locate(frame) for frame in true_images])
    else:
        act = rendered
        coords = from_rgb(data["goal"])
    no_pulse = act.copy()
    t, h, _ = policy["door"]
    no_pulse[coords[:, 1] <= policy["threshold"], t : t + h, 1] = 0
    actions = dict(
        stationary=np.zeros((n, 50, 2), "f"),
        blind=np.repeat(act_blind(policy)[None], n, axis=0),
        goal=act,
        no_pulse=no_pulse,
    )
    pos, goal = data["start"], data["goal"]
    outside = np.linalg.norm(pos - goal, axis=1) >= 16
    rows = [
        dict(episode=int(e), row=int(i), outside=int(o))
        for e, i, o in zip(data["episode"], data["idx"], outside)
    ]
    states = {}
    for name, a in actions.items():
        assert a.shape == (n, 50, 2) and np.max(np.abs(a)) <= 1
        paths = simulate(pos, goal, a, paths=True)
        for i in range(n):
            exact = rooms.trajectory(rooms.Room(0, tuple(goal[i])), pos[i], a[i])
            if not np.array_equal(exact, paths[i]):
                raise RuntimeError(f"Dynamics mismatch in {key} {name} row {i}")
        hit = np.linalg.norm(paths - goal[:, None], axis=-1) < 16.0
        first = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        for i, r in enumerate(rows):
            r[name + "_first"] = int(first[i])
            for step in [25, 50]:
                r[name + "_at" + str(step)] = int(hit[i, step - 1])
        states[name] = dict(
            any25=hit[:, :25].any(1),
            any50=hit.any(1),
            terminal25=hit[:, 24],
            terminal50=hit[:, 49],
        )
    with (OUT / f"{key}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = dict(
        n=n,
        n_outside=int(outside.sum()),
        n_sources_matching=int((act == rendered).all(axis=(1, 2)).sum())
        if key == "official"
        else None,
        exact_post_states=n * 50 * len(actions),
    )
    for subgroup, s in [("all", np.ones(n, dtype=bool)), ("outside", outside)]:
        summary = {
            name: {m: wilson(z[s]) for m, z in a.items()} for name, a in states.items()
        }
        for name in ["blind", "goal", "no_pulse"]:
            summary[name]["delta_stationary"] = bootstrap(
                states[name]["any50"][s], states["stationary"]["any50"][s]
            )
        summary["goal"]["delta_no_pulse"] = bootstrap(
            states["goal"]["any50"][s], states["no_pulse"]["any50"][s]
        )
        results[subgroup] = summary
    return results


def evaluate(root):
    lock = json.loads((OUT / "freeze.json").read_text())
    if (
        lock["source"] != digest(SOURCE)
        or lock["simulator"] != digest(HERE / "rooms.py")
        or lock["policy"] != digest(OUT / "policy.json")
    ):
        raise RuntimeError("Implementation changed since freeze")
    for name, sha in lock["input_files"].items():
        if array_digest(root / name) != sha:
            raise ValueError(f"Changed {name}")
    policy = json.loads((OUT / "policy.json").read_text())
    summary = {
        key: evaluate_split(root, key, policy) for key in ("confirmation", "official")
    }
    write(OUT / "summary.json", summary)
    for k, v in summary.items():
        print(
            k,
            "N",
            v["n"],
            "identical native vs rendered controls",
            v["n_sources_matching"],
        )
        for name, r in v["all"].items():
            print(
                name,
                {
                    m: r[m]["hits"]
                    for m in ["any25", "any50", "terminal25", "terminal50"]
                },
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "fit", "freeze", "evaluate"])
    p.add_argument("root", type=Path)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    dict(prepare=prepare, fit=fit, freeze=freeze, evaluate=evaluate)[args.stage](
        args.root
    )


if __name__ == "__main__":
    main()
