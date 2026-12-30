"""CPU sensitivity check, using CLEAR's actual installed hook on pinned TwoRoom methods."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_EXTENSION = HERE.parents[1] if HERE.parent.name == "clear" else HERE.parent / "extension"
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("data", type=Path, help="folder containing meta.bin")
cli.add_argument("--env", type=Path, required=True, help="pinned TwoRoom env.py")
cli.add_argument("--clear", type=Path, required=True, help="CLEAR root with clear_lewm/ and manifests/")
cli.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION)
cli.add_argument("--native", type=Path, default=None, help="optional native.json from native.py")
cli.add_argument("--policy", choices=["delay", "goal", "center"], default="delay")
cli.add_argument("--out", type=Path, default=HERE)
args = cli.parse_args()
if not __debug__:
    raise RuntimeError("Keep assertions enabled")
for filename, expected in {
    "__init__.py": "702687377d79422d3c79fdeaf5bfc7953bca19b802d5cdb1e54de76b0860cb59",
    "protocols.py": "b908290c692e3a5800e99aad55f56e43724f980c106df671a6ba53cf2e0d5c13",
    "topology.py": "5da80618522e0f61d43ff24513446b3a8d71739837d47fd737be0c5731910de4",
    "tworoom_runtime.py": "cc3552ddd18639839a644250a2749f0844b033cbee2600878d5ab3701d964bf7",
}.items():
    assert hashlib.sha256((args.clear / "clear_lewm" / filename).read_bytes()).hexdigest() == expected, filename
sys.path[:0] = [str(args.extension), str(args.clear)]
from clear_lewm.protocols import protocol_from_dict
from clear_lewm.topology import TwoRoomGeometry, canonical_tworoom_geometry, check_route_segment
from clear_lewm.tworoom_runtime import ACTIVE_AUDITS, install_topology_success
from upstream.rooms.trials import NumericOnly
from room_blind import locate, goal_policy
from delay.policy import plan


def sha(data):
    return hashlib.sha256(data).hexdigest()


def methods():
    source = args.env.read_bytes()
    assert sha(source) == "5e1d392de5b02472062dbe872aded67fd465fcc8f7eaa1c02a753b2fc31c61f0"
    cls = next(c for c in ast.parse(source).body if isinstance(c, ast.ClassDef) and c.name == "TwoRoomEnv")
    cls.bases = []
    names = {"_set_state", "_set_goal_state", "_cache_params", "step", "render", "_get_obs",
             "_get_info", "_gaussian_dot", "_alpha_blend", "_wall_and_door_masks", "_render_frame"}
    cls.body = [c for c in cls.body if isinstance(c, ast.Assign) or getattr(c, "name", None) in names]
    assert names == {c.name for c in cls.body if isinstance(c, ast.FunctionDef)}
    scope = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(args.env), "exec"), scope)
    return scope["TwoRoomEnv"]


class Parameter:
    def __init__(self, value):
        self.set_value(value)

    def set_value(self, value):
        self.value = np.asarray(value)


def environment(cls):
    env = cls()
    env.env_name = "TwoRoom"
    env.render_target_flag = False
    env.grid_y, env.grid_x = torch.meshgrid(*[torch.arange(224, dtype=torch.float32)] * 2, indexing="ij")
    params = {
        "wall": {"axis": 1, "thickness": 10, "color": [0] * 3},
        "background": {"color": [255] * 3},
        "door": {"number": 1, "position": [49] * 3, "size": [14] * 3, "color": [255] * 3},
        "agent": {"color": [255, 0, 0], "radius": [7.0], "speed": [5.0]},
        "target": {"position": [164, 112]},
        "rendering": {"render_target": False},
    }
    env.variation_space = {k: {key: Parameter(v) for key, v in val.items()} for k, val in params.items()}
    env._cache_params()
    assert TwoRoomGeometry.from_env(env) == canonical_tworoom_geometry()
    return env


def metadata():
    with (args.data / "meta.bin").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == "427f31dc46ed9407285fb84bb66970c44c350f2bfec738260314c9dce7c5f85e"
    sparse = NumericOnly(args.data / "meta.bin")
    with h5py.File(sparse, "r") as f:
        schema = [dict(key=k, shape=list(f[k].shape), dtype=str(f[k].dtype))
                  for k in sorted(f) if isinstance(f[k], h5py.Dataset)]
        fingerprint = sha(json.dumps({"size_bytes": sparse.length, "schema": schema},
                                     sort_keys=True, separators=(",", ":")).encode())
        return fingerprint, {key: f[key][:] for key in ["ep_idx", "step_idx", "proprio", "observation"]}


def run(pair, env, protocol, dataset, native, params):
    r, g = pair["start_row"], pair["goal_row"]
    assert g == r + protocol.goal_offset
    assert pair["episode_id"] == dataset["ep_idx"][r] == dataset["ep_idx"][g]
    assert pair["start_step"] == dataset["step_idx"][r] and pair["goal_step"] == dataset["step_idx"][g]
    assert np.all(dataset["observation"][r:g+1, 4:] == [112, 49, 0, 0, 0, 0])
    p = dataset["proprio"][r:g+1]
    assert np.array_equal(p, dataset["observation"][r:g+1, :2])
    assert np.isclose(np.linalg.norm(p[-1] - p[0]), pair["euclidean_distance"], atol=1e-5)
    assert pair["cross_room"] and pair["source_window_clean"] and not pair["initial_success"]
    geometry = canonical_tworoom_geometry()
    assert all(check_route_segment(geometry, a, b).valid for a, b in zip(p, p[1:]))
    env._set_state(p[0])
    env._set_goal_state(p[-1])
    audit = ACTIVE_AUDITS[0]
    assert audit.initial_state_clear and audit.goal_state_clear and audit.cross_room_goal
    wait = 25 if args.policy == "delay" else 0
    for _ in range(wait):
        _, _, done, trunc, info = env.step(np.zeros(2, dtype="f"))
        assert not done and not trunc and np.array_equal(info["state"], p[0])
    result = dict(pair_id=pair["pair_id"], episode_id=pair["episode_id"], start_row=r, goal_row=g)
    if args.policy == "delay":
        current = env.render()
        goal = env._target_img.numpy().transpose(1, 2, 0)
        a, b = locate(current), locate(goal)
        actions = plan(a[None], b[None])[0]
        result.update(current_x=int(a[0]), current_y=int(a[1]))
        if native is not None:
            for key, row, image, xy in (("current", r, current, a), ("goal", g, goal, b)):
                item = native[str(row)]
                result[key + "_native_xy"] = int(xy.tolist() == item[:2])
                result[key + "_native_rgb"] = int(sha(image.tobytes()) == item[2])
    else:
        b = np.asarray(native[str(g)][:2], dtype=np.int64)
        actions = goal_policy(b[None], params)[0]
    result.update(goal_x=int(b[0]), goal_y=int(b[1]))
    assert actions.shape == (50 - wait, 2) and np.max(np.abs(actions)) <= 1
    first = None
    closest = np.inf
    first_route = first_cross = first_side = 0
    first_invalid = None
    first_cross_step = None
    first_cross_y = None
    for step, action in enumerate(actions, wait + 1):
        _, _, done, trunc, info = env.step(action)
        assert not trunc
        dist = float(np.linalg.norm(info["state"] - p[-1]))
        closest = min(dist, closest)
        if not audit.route_valid and first_invalid is None:
            first_invalid = step
        if audit.valid_room_crossings and first_cross_step is None:
            first_cross_step = step
            first_cross_y = geometry.crossing_coordinate(*audit.positions[-2:])
        if done and first is None:
            first = step
            first_route = int(audit.route_valid)
            first_cross = int(audit.valid_room_crossings > 0)
            first_side = int(audit.goal_side_reached)
    assert len(audit.positions) == 51
    if args.policy in {"goal", "center"}:
        for i in range(12, 22):
            result[f"x{i}"], result[f"y{i}"] = audit.positions[i]
    return dict(**result, hit=int(first is not None), first_step=first, first_route=first_route,
                first_cross=first_cross, first_side=first_side, final_success=int(done), final_distance=dist,
                min_distance=closest, route_valid=int(audit.route_valid), crossings=audit.valid_room_crossings,
                goal_side=int(audit.goal_side_reached), blocked_steps=audit.blocked_steps,
                collision_contacts=audit.collision_contacts, first_cross_step=first_cross_step,
                first_cross_y=first_cross_y, first_invalid=first_invalid)


def main():
    assert sha((args.extension / "delay/policy.py").read_bytes()) == "f1ba5c348655e37f88d0f4b2bc9fae24173ab8e8b86e9c5e4759cf9d9226d626"
    params_path = args.extension / "controls/room_blind/policy.json"
    assert sha(params_path.read_bytes()) == "647615efcd97f981153c17bf202476cc186320bd1bb05c3c5373ec4fa52180ea"
    assert sha((args.extension / "room_blind.py").read_bytes()) == "1ca3dba15c2f56ca6b7173da9a67b819a74184981445c5b8be6cda7e2d434521"
    params = json.loads(params_path.read_text())
    if args.policy == "center":
        assert params["door"] == [12, 3, 10]
        params["door"][-1] = 0
    if args.policy in {"goal", "center"} and not args.native:
        cli.error("The goal-only check uses archived frames. Supply --native from native.py.")
    torch.set_num_threads(1)
    cls = methods()
    fingerprint, data = metadata()
    native = json.loads(args.native.read_text(encoding="utf8")) if args.native else None
    files = sorted((args.clear / "manifests/v0.8/tworoom").glob("*-seed*-n100.json"))
    assert len(files) == 6
    assert {f.name: sha(f.read_bytes()) for f in files} == json.loads((args.extension / "clear/sources.json").read_text())
    result = []
    for path in files:
        manifest = json.loads(path.read_text())
        assert manifest["dataset"]["fingerprint"] == {"kind": "metadata-sha256", "value": fingerprint}
        proto = protocol_from_dict(manifest["protocol"])
        assert proto.eval_budget == 50 and proto.goal_offset == 25 and proto.hold_steps("tworoom") == 1
        assert len(manifest["pairs"]) == len({p["episode_id"] for p in manifest["pairs"]}) == 100
        env = environment(cls)
        world = NS(envs=NS(envs=[NS(unwrapped=env)]))
        install_topology_success(world, proto)
        rows = [dict(mode=proto.name, seed=manifest["seed"], **run(pair, env, proto, data, native, params))
                for pair in manifest["pairs"]]
        result.extend(rows)
        print(path.name, {k: sum(r[k] for r in rows) for k in rows[0]
                         if k in {"hit","final_success","first_route","first_cross","first_side",
                                  "route_valid","crossings","goal_side","blocked_steps"} or "_native_" in k},
              flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{args.policy}_pairs.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print("Fingerprint", fingerprint, "Torch", torch.__version__, "NumPy", np.__version__, "h5py", h5py.__version__)


if __name__ == "__main__":
    main()
