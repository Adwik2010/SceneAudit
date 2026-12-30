"""Optional post-run check on a pinned local CLEAR checkout and environment file."""
import argparse
import csv
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

from run import HERE, check_lock, digest
import numpy as np


def load_reference(args):
    root = args.extension.resolve()
    check_lock(root, False)
    helper = root / "clear/reference/replay.py"
    assert digest(helper) == "090a57cd71a397ed8d3ffe69148ae8f47f3307a4bf3b793023320af80521d7d1"
    # Load the archived harness without invoking its main or any dataset reader.
    before = sys.argv
    sys.argv = [str(helper), str(HERE / "data"), "--extension", str(root),
                "--clear", str(args.clear.resolve()), "--env", str(args.env.resolve())]
    try:
        ref = NS(**runpy.run_path(str(helper)))
    finally:
        sys.argv = before
    ref.torch.set_num_threads(1)
    import room_blind as rb
    cls = ref.methods()
    env = ref.environment(cls)
    file = args.clear / "manifests/v0.8/tworoom" / (args.mode+"-seed0-n100.json")
    expected = json.loads((root / "clear/sources.json").read_text())
    assert digest(file) == expected[file.name]
    proto = ref.protocol_from_dict(json.loads(file.read_text())["protocol"])
    assert proto.eval_budget == 50 and proto.goal_offset == 25 and proto.hold_steps("tworoom") == 1
    ref.install_topology_success(NS(envs=NS(envs=[NS(unwrapped=env)])), proto)
    return env, ref.ACTIVE_AUDITS[0], rb, ref.torch.__version__


def replay(args, name, env, audit, rb, demos):
    strict = args.mode == "strict"
    term = "terminal_strict" if strict else "terminal16"
    with (HERE / "data" / (name+".csv")).open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(demos) == 1024
    params = json.loads((rb.OUT / "policy.json").read_text())
    mismatches = dict(goal_decoder=0, first_step=0, terminal=0, final_state=0,
                      crossing=0, route=0)
    image_deltas = 0
    for i, (row, demo) in enumerate(zip(rows, demos)):
        def pair(prefix):
            return np.array([row[prefix+"_x"], row[prefix+"_y"]], dtype="f")
        start, goal = pair("start"), pair("goal")
        if strict:
            env._set_state(start)
            env._set_goal_state(goal)
            for a in demo:
                _, _, success, trunc, info = env.step(a)
                assert not trunc and audit.route_valid
            assert success and np.array_equal(goal, info["state"])
        for margin in (10, 0):
            label = f"r{margin}_"
            env._set_state(start)
            env._set_goal_state(goal)
            assert audit.initial_state_clear and audit.goal_state_clear and audit.cross_room_goal
            image = env._target_img.numpy().transpose(1, 2, 0)
            if margin == 10:
                mismatches["goal_decoder"] += int(not np.array_equal(rb.locate(image), pair("decoded")))
                rendered = rb.rooms.render(rb.rooms.Room(0, (0., 0.)), goal)
                image_deltas += int(not np.array_equal(image, rendered))
            params["door"][-1] = margin
            actions = rb.act_goal(image, params)
            first = crossing = invalid = 0
            for step, action in enumerate(actions, 1):
                _, _, success, trunc, info = env.step(action)
                assert not trunc
                if success and not first:
                    first = step
                if audit.valid_room_crossings and not crossing:
                    crossing = step
                if not audit.route_valid and not invalid:
                    invalid = step
            mismatches["first_step"] += int(first != int(row[label + args.mode]))
            mismatches["terminal"] += int(int(success) != int(row[label + term]))
            mismatches["crossing"] += int(crossing != int(row[label + "crossing"]))
            mismatches["route"] += int(invalid != int(row[label + "invalid"]))
            mismatches["final_state"] += int(not np.array_equal(info["state"], pair(label+"final")))
        if (i+1) % 256 == 0:
            print(args.mode, name, i+1, mismatches, flush=True)
    return dict(episodes=len(rows), policy_runs=2*len(rows),
                demos_replayed=len(rows) if strict else 0,
                goal_images_differing_in_bytes=image_deltas, mismatches=mismatches)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["strict", "moderate"])
    p.add_argument("--extension", type=Path, default=HERE.parent / "extension")
    p.add_argument("--clear", type=Path, required=True)
    p.add_argument("--env", type=Path, required=True)
    p.add_argument("--out", type=Path, help="Save JSON to a new file")
    args = p.parse_args()
    env, audit, rb, torch_version = load_reference(args)
    with np.load(HERE / "data/demos.npz") as demos:
        results = {name: replay(args, name, env, audit, rb, demos[name])
                   for name in ("heading", "waypoints")}
    summary = dict(mode=args.mode, numpy=np.__version__, torch=torch_version,
                   python=sys.version.split()[0], results=results)
    print(json.dumps(summary, indent=2))
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    assert not any(sum(r["mismatches"].values()) for r in results.values())


if __name__ == "__main__":
    main()
