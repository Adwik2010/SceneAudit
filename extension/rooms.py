"""CPU adapter for default swm/TwoRoom-v1. See ROOMS.md for scope and provenance."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np


class Room(NamedTuple):
    seed: int
    target: tuple[float, float]
    door_y: float = 49.0


def sample(seed: int) -> Room:
    """Synthetic, fixed-geometry diagnostic only. Goal is shared by the four starts."""
    rng = np.random.default_rng(seed)
    side = rng.choice([-1, 1])
    return Room(
        seed, (float(112 + side * rng.integers(35, 47)), float(rng.integers(39, 64)))
    )


def starts(spec: Room) -> np.ndarray:
    """A designed four-start stratum, not the official evaluation distribution."""
    rng = np.random.default_rng([spec.seed, 1])
    side = -1 if spec.target[0] > 112 else 1
    offsets = np.array([[31, -19], [63, -19], [31, 49], [63, 49]])
    offsets += rng.integers(-4, 5, size=(4, 2))
    return (offsets * [side, 1] + [112, spec.door_y]).astype(np.float32)


def goal(spec: Room) -> np.ndarray:
    return np.asarray(spec.target, dtype=np.float32)


def _xy(state):
    p = np.asarray(state, dtype=np.float32)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError("expected finite (x,y)")
    return p


def distance(state, target) -> float:
    return float(np.linalg.norm(_xy(state) - _xy(target)))


def success(spec: Room, state) -> bool:
    return distance(state, spec.target) < 16.0


def trajectory(spec: Room, state, actions) -> np.ndarray:
    """Post-action states, without reset or early stopping, including after a hit."""
    x, y = _xy(state)
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2 or not np.all(np.isfinite(a)):
        raise ValueError("expected finite raw action array (steps,2)")
    states = np.empty_like(a)
    for t, (dx, dy) in enumerate(np.clip(a, -1, 1) * 5):
        old_x = x
        x = np.float32(min(203.0, max(21.0, x + dx)))
        y = np.float32(min(203.0, max(21.0, y + dy)))
        if abs(float(y) - spec.door_y) > 15.75:
            if old_x < 112 and x > 100:
                x = np.float32(99.5)
            elif old_x >= 112 and x < 124:
                x = np.float32(124.5)
        states[t] = x, y
    return states


@lru_cache(maxsize=4)
def _geometry(door_y):
    y, x = np.mgrid[:224, :224].astype(np.float32)
    wall = (np.abs(x - 112) <= 5) & (np.abs(y - door_y) > 14)
    wall[:, 10:14] = wall[:, 210:214] = True
    wall[10:14, :] = wall[210:214, :] = True
    return x, y, (~wall).astype(np.float32) * 255


def render(spec: Room, state) -> np.ndarray:
    """RGB uint8 HWC. Goal images are rendered by moving the red dot to the goal."""
    px, py = _xy(state)
    x, y, bg = _geometry(spec.door_y)
    alpha = np.exp(-((x - px) ** 2 + (y - py) ** 2) / 98)
    alpha /= alpha.max()
    base = bg * (1 - alpha)
    return np.stack((base + 255 * alpha, base, base), axis=-1).astype(np.uint8)


def render_torch(spec: Room, state) -> np.ndarray:
    """Optional Torch rendering follows the original operation order."""
    import torch

    px, py = _xy(state)
    x, y, bg = map(torch.from_numpy, _geometry(spec.door_y))
    dx, dy = x - float(px), y - float(py)
    alpha = torch.exp(-(dx * dx + dy * dy) / 98.0)
    alpha = alpha / alpha.max()
    base = bg * (1.0 - alpha)
    return (
        torch.stack((base + 255.0 * alpha, base, base), dim=-1).to(torch.uint8).numpy()
    )


def rollout(spec: Room, state, actions):
    path = trajectory(spec, state, actions)
    final = path[-1].copy() if len(path) else _xy(state).copy()
    return final, render(spec, final)


def _self_test():
    # Boundary values, clipping, and the side on the *previous* step matter.
    r = Room(0, (152.0, 49.0))
    for before, action, after in [
        ((99, 80), (1, 0), (99.5, 80)),
        ((125, 80), (-1, 0), (124.5, 80)),
        ((112, 64), (-1, 1), (124.5, 69)),
        ((99, 64.75), (2, 0), (104, 64.75)),
        ((99, 33.25), (1, 0), (104, 33.25)),
        ((99, 64.8), (1, 0), (99.5, np.float32(64.8))),
        ((21, 203), (-4, 8), (21, 203)),
    ]:
        np.testing.assert_array_equal(trajectory(r, before, [action])[0], after)
    assert not success(r, (136.0, 49.0))
    assert success(r, (136.01, 49.0))
    assert render(r, goal(r)).shape == (224, 224, 3)
    # Witness paths are only a feasibility check on the synthetic sampler.
    for seed in range(128):
        r = sample(seed)
        assert r == sample(seed)
        pos = starts(r)
        assert np.unique(pos, axis=0).shape == (4, 2)
        for start in pos:
            side = np.sign(start[0] - 112.0)
            points = [start, [112 + 13 * side, 49], [112 - 13 * side, 49], goal(r)]
            controls = []
            for p, q in zip(points, points[1:]):
                delta = np.subtract(q, p)
                steps = int(np.ceil(np.abs(delta).max() / 5))
                controls.extend([delta / (5 * steps)] * steps)
            assert len(controls) <= 25
            actual = trajectory(r, start, controls)
            np.testing.assert_allclose(actual[-1], goal(r), atol=1e-4, rtol=0)
    print("Passed boundary checks and 512 synthetic feasibility tests.")


if __name__ == "__main__":
    _self_test()
