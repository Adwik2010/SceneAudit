"""Execute only the named upstream methods, after checking the pinned source digest."""

import ast, hashlib, pathlib, sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import rooms

torch.set_num_threads(1)
source = pathlib.Path(sys.argv[1]).read_bytes()
if (
    hashlib.sha256(source).hexdigest()
    != "5e1d392de5b02472062dbe872aded67fd465fcc8f7eaa1c02a753b2fc31c61f0"
):
    raise RuntimeError("Unexpected source file")
cls = next(
    x
    for x in ast.parse(source).body
    if isinstance(x, ast.ClassDef) and x.name == "TwoRoomEnv"
)
cls.bases = []
methods = (
    "step",
    "_apply_collisions",
    "_in_any_door_1d",
    "_alpha_blend",
    "_gaussian_dot",
    "_wall_and_door_masks",
    "_render_frame",
    "render",
    "_get_info",
    "_get_obs",
)
cls.body = [
    x
    for x in cls.body
    if isinstance(x, ast.Assign) or getattr(x, "name", None) in methods
]
exec(compile(ast.Module(body=[cls], type_ignores=[]), "<pinned-source>", "exec"))
env = TwoRoomEnv()
env.env_name = "TwoRoom"
env.wall_axis = 1
env.wall_pos = 112
env.wall_thickness = 10
env.render_target_flag = False
env.num_doors = 1
env.door_sizes = torch.tensor([14.0])
env.grid_y, env.grid_x = torch.meshgrid(
    *[torch.arange(224, dtype=torch.float32)] * 2, indexing="ij"
)
env.variation_space = {
    k: {j: SimpleNamespace(value=np.array(a)) for j, a in d.items()}
    for k, d in {
        "agent": {"radius": 7.0, "color": [255, 0, 0], "speed": 5.0},
        "background": {"color": [255] * 3},
        "wall": {"color": [0] * 3},
        "door": {"color": [255] * 3},
        "rendering": {"render_target": False},
    }.items()
}
err = np.zeros(256, dtype=np.int64)
rng = np.random.default_rng(0)
for seed in range(128):
    base = rooms.sample(seed)
    room = base._replace(door_y=[49, 49, 101, 163][seed % 4])
    env.door_positions = torch.tensor([float(room.door_y)])
    env.target_position = torch.tensor(room.target)
    pos = rng.uniform([14, 14], [209, 209]).astype("f")
    env.agent_position = torch.tensor(pos)
    actions = rng.normal(0, 1.5, size=(50, 2))
    states = rooms.trajectory(room, pos, actions)
    for t, action in enumerate(actions):
        _, _, done, _, info = env.step(action)
        assert np.array_equal(states[t], info["state"])
        assert done == rooms.success(room, states[t])
    assert np.array_equal(env.render(), rooms.render_torch(room, states[-1]))
    err += np.bincount(
        np.abs(env.render().astype(int) - rooms.render(room, states[-1])).ravel(),
        minlength=256,
    )
print(
    "128 x 50 transitions and success labels exact; rendering channel MAE histogram",
    err[:3],
    err[3:].sum(),
    flush=True,
)
