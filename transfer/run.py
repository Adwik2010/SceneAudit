"""Generate and score paired synthetic episodes. Python 3.11+ and NumPy 2."""
import argparse
import copy
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 731905
N = 1024
LIMIT = 100000
SOURCES = ("heading", "waypoints")
INPUTS = ("rooms.py", "room_blind.py", "controls/room_blind/policy.json",
          "clear/topology.py")
LOCK = HERE / "lock.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_lock(root, freeze):
    files = {"transfer/" + s: digest(HERE / s) for s in ("PLAN.md", "run.py")}
    files.update({"extension/" + s: digest(root / s) for s in INPUTS})
    if freeze:
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),
                           numpy=np.__version__, python=sys.version.split()[0],
                           sha256=files), f, indent=2)
            f.write("\n")
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if lock["sha256"] != files:
        raise ValueError("Source changed since lock. Use original bytes.")
    print("Verified", digest(LOCK), flush=True)


def propose(rng, j):
    sign = int(rng.choice([-1, 1]))
    u = rng.uniform
    if j == 0:
        start = np.array([112 + sign*u(12, 72), u(21, 111)])
        direction = np.array([112, u(42, 56)]) - start
        heading = direction * (u(2, 4) / max(abs(direction)) / 5)
        commands = heading + u(-.12, .12, (25, 2))
    else:
        start = np.array([112 + sign*u(13, 91), u(21, 203)])
        end = np.array([112 - sign*u(13, 91), u(21, 203)])
        y = u(43, 55)
        steps = np.diff([start, [112 + 13*sign, y], [112 - 13*sign, y], end], axis=0)
        n1, _, n3 = np.maximum(1, np.ceil(abs(steps).max(1) / 5)).astype(int)
        if n1 + n3 > 19:
            return None
        n1 = rng.integers(n1, 20-n3)
        durations = np.array([n1, 6, 19-n1])
        commands = np.repeat(steps / (5 * durations[:, None]), durations, axis=0)
    assert commands.shape == (25, 2) and np.max(abs(commands)) <= 1
    return start.astype("f"), commands.astype("f")


def advance(p, a):
    motion = t.resolve_motion(geom, p, p + a*5)
    q = np.asarray(motion.position, dtype="f")
    # The pinned hook checks route and crossing on float64 copies of float32 states.
    x, y = p.astype("d"), q.astype("d")
    check = t.check_route_segment(geom, x, y)
    c = geom.crossing_coordinate(x, y)
    return q, check.valid, c is not None and geom.crossing_has_full_clearance(c)


def source(start, demo):
    q = start
    first = 0
    for i, a in enumerate(demo, 1):
        q, valid, crossed = advance(q, a)
        if not valid:
            return "invalid_segment", None, None
        if crossed and not first:
            first = i
    assert t.point_is_clear(geom, start) and t.point_is_clear(geom, q)
    if not geom.is_cross_room(start, q):
        return "same_side_or_center", None, None
    if not first:
        return "no_clear_crossing", None, None
    if np.linalg.norm(q-start) < 16:
        return "initially_close", None, None
    return "accepted", q, first


def sample(j):
    rng = np.random.Generator(np.random.PCG64([SEED, j]))
    counts = Counter(dict.fromkeys(("budget", "invalid_segment", "same_side_or_center",
                                    "no_clear_crossing", "initially_close", "accepted"), 0))
    examples = []
    for proposal in range(1, LIMIT+1):
        item = propose(rng, j)
        if item is None:
            counts["budget"] += 1
            continue
        start, demo = item
        status, goal, crossing = source(start, demo)
        counts[status] += 1
        if status == "accepted":
            examples.append((proposal, start, goal, crossing, demo))
            if len(examples) == N:
                break
    assert counts.total() == proposal
    print(SOURCES[j], proposal, counts, flush=True)
    return examples, dict(proposals=proposal, **counts)


def score(start, goal, actions):
    assert actions.shape == (50, 2) and np.max(abs(actions)) <= 1
    assert actions.dtype == np.float32
    q = start
    first = dict(moderate=0, distance8=0, legal16=0, strict=0)
    crossing = invalid = 0
    for i, a in enumerate(actions, 1):
        q, valid, crossed = advance(q, a)
        if not valid and not invalid:
            invalid = i
        if crossed and not crossing:
            crossing = i
        legal = not invalid and crossing > 0 and geom.room_side(q) == geom.room_side(goal)
        d = np.linalg.norm(q - goal)
        current = (d < 16, d < 8, legal and d < 16, legal and d < 8)
        for key, hit in zip(first, current):
            if hit and not first[key]:
                first[key] = i
    return dict(**first, terminal16=int(current[0]), terminal_strict=int(current[3]),
                crossing=crossing, invalid=invalid, final_x=float(q[0]), final_y=float(q[1]))


def evaluate(name, items, policy):
    neutral = rb.rooms.Room(0, (0., 0.))
    variants = {r: copy.deepcopy(policy) for r in (10, 0)}
    variants[0]["door"][-1] = 0
    rows = []
    for proposal, start, goal, crossing, _ in items:
        rgb = rb.rooms.render(neutral, goal)
        x, y = rb.locate(rgb)
        plans = {r: rb.act_goal(rgb, p) for r, p in variants.items()}
        rec = dict(source=name, proposal=proposal, start_x=float(start[0]),
                   start_y=float(start[1]), goal_x=float(goal[0]), goal_y=float(goal[1]),
                   demo_crossing=crossing, decoded_x=x, decoded_y=y)
        for r, plan in plans.items():
            rec.update({f"r{r}_{k}": v for k, v in score(start, goal, plan).items()})
        rows.append(rec)
    for r in plans:
        print(name, r, {k: sum(int(a[k] > 0) for a in rows)
                        for k in rows[0] if k.startswith(f"r{r}_") and "final" not in k},
              flush=True)
    return rows


def main():
    global rb, t, geom
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    parser.add_argument("--out", type=Path, default=HERE / "replay")
    parser.add_argument("--freeze", action="store_true", help="Create lock once and exit")
    args = parser.parse_args()
    root = args.extension.resolve()
    check_lock(root, args.freeze)
    if args.freeze:
        return
    sys.path[:0] = [str(root), str(root / "clear")]
    import room_blind as rb
    import topology as t
    geom = t.canonical_tworoom_geometry()
    policy = json.loads((rb.OUT / "policy.json").read_text())
    assert policy["door"] == [12, 3, 10] and policy["threshold"] == 110
    assert policy["sweep"] == [22, 3, 0, 0]
    args.out.mkdir(parents=True, exist_ok=False)
    batches, counts = {}, {}
    for j, name in enumerate(SOURCES):
        batches[name], counts[name] = sample(j)
    (args.out / "yield.json").write_text(json.dumps(counts, indent=2)+"\n", encoding="utf8")
    np.savez_compressed(args.out / "demos.npz",
                        **{k: np.stack([e[-1] for e in b]) for k, b in batches.items()})
    for name, batch in batches.items():
        rows = evaluate(name, batch, policy)
        with (args.out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
