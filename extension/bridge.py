"""Replay the LeWM test banks with a hidden opening and two command budgets.

Uses NumPy, the original TwoRoom adapter and the three saved test banks.
Each balanced pair exposes the dots and the two possible opening heights.
Only the scorer sees the physical opening. The free score is an achieved
value. Enumeration gives an optimum only for the supplied eight plans.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np


def common_plan(start, goal, shift):
    """One plan per dot pair. The known alternatives are 49+shift and 101+shift."""
    x, y = map(int, start)
    gx, gy = map(int, goal)
    direction = 1 if x < 112 else -1
    dst = gx if direction == 1 else 224 - gx
    # Rightward crossing allows equality at 112. Leftward crossing is strict.
    c = (112 - x + 4) // 5 if direction == 1 else (x - 112) // 5 + 1
    assert 9 <= c <= 12 and 161 <= dst <= 170
    # Heights and displacements below are in half pixels. Visit the band
    # farther from the goal first, the nearer one second, then leave it.
    sign = 1 if gy < 75 + shift else -1
    first = 2 * (75 + shift) + sign * 21
    second = 2 * (75 + shift) - sign * 21
    y *= 2
    moves = []
    for t in range(1, 27):
        if t <= c:
            target = first
        elif t <= c + 7:
            target = second
        elif t == c + 8:
            target = second + 2 * sign
        else:
            target = 2 * gy
        dy = max(-10, min(10, target - y))
        y += dy
        dx = 0 if c < t <= c + 4 else 10
        if t > c + 8:
            # Stop the later branch nine pixels short of the target if
            # time permits. The earlier branch travels 20 pixels farther.
            previous = 249 + 10 * (t - c - 9)
            dx = min(dx, max(0, 2 * (dst - 9) - previous))
        moves.append((direction * dx, dy))
    return np.asarray(moves, dtype=np.int32), direction, c, dst


def exact_path(start, moves, door):
    """Independent integer recurrence in half pixels, with physical x."""
    x, y = (2 * int(v) for v in start)
    result = []
    for dx, dy in moves.tolist():
        previous = x
        x = min(406, max(42, x + dx))
        y = min(406, max(42, y + dy))
        if 2 * abs(y - 2 * door) > 63:
            if previous < 224 and x > 200:
                x = 199
            elif previous >= 224 and x < 248:
                x = 249
        result.append((x, y))
    return np.asarray(result, dtype=np.int32)


def menu_ceiling(data, rooms):
    """Re-simulate the menu, also testing extension by a zero command."""
    menu = data["menu"]
    assert menu.shape == (128, 8, 25, 2) and np.max(np.abs(menu)) <= 1
    labels = np.empty((128, 2, 2, 8), dtype=bool)
    for i, door in enumerate(data["door"]):
        spec = rooms.Room(0, (0., 0.), int(door))
        commands = np.pad(menu[i], ((0, 0), (0, 1), (0, 0)))
        paths = np.array([[rooms.trajectory(spec, s, a) for a in commands]
                          for s in data["init"][i]])
        error = np.linalg.norm(paths[:, None] - data["goal"][i, None, :, None, None], axis=-1)
        labels[i] = (error[..., :25] < 16).any(-1)
        assert np.array_equal(labels[i], data["closest"][i] < 1)
        assert np.array_equal(error[..., 24] < 16, data["terminal"][i] < 1)
        assert np.array_equal(labels[i], (error < 16).any(-1))
    assert labels.any(-1).all()
    best = labels.reshape(64, 2, 2, 2, 8).sum(axis=1).max(-1)
    assert (best == 1).all()
    return int(best.sum())


def evaluate(data, shift, expected, rooms):
    for key in ("init", "goal", "menu", "base"):
        assert np.array_equal(data[key][::2], data[key][1::2])
    assert np.array_equal(data["base"][::2], np.arange(64))
    for key in ("init", "goal"):
        assert np.array_equal(data[key], data[key].astype(int))
    ceiling = menu_ceiling(data, rooms)
    counts, misses = Counter(), Counter()
    for i in range(0, 128, 2):
        doors = data["door"][i:i+2]
        assert set(doors) == {49 + shift, 101 + shift}
        for start in data["init"][i]:
            for goal in data["goal"][i]:
                moves, direction, c, dst = common_plan(start, goal, shift)
                actions = moves.astype(np.float32) / 10
                assert np.abs(actions).max() <= 1
                assert np.array_equal(actions * 5, moves / 2)
                crossings = []
                for door in doors:
                    spec = rooms.Room(0, tuple(goal), int(door))
                    actual = rooms.trajectory(spec, start, actions)
                    path = exact_path(start, moves, int(door))
                    assert np.array_equal(path, 2 * actual)
                    crossed = path[:, 0] >= 224 if direction == 1 else path[:, 0] < 224
                    assert crossed.any()
                    crossing = int(crossed.argmax()) + 1
                    crossings.append(crossing)
                    late = crossing == c + 7
                    directed = 224 + direction * (path[:, 0] - 224)
                    assert directed[c + 7] == (249 if late else 289)
                    success = ((path - 2 * goal.astype(int)) ** 2).sum(-1) < 32 ** 2
                    assert np.array_equal(success, np.linalg.norm(actual - goal, axis=1) < 16)
                    for t in (25, 26):
                        assert path[t-1, 1] == 2 * goal[1]
                        assert success[:t].any() == success[t-1]
                        counts[t, direction, late] += int(success[t-1])
                    if not success[24]:
                        # All losses are late crossings at 19, followed by
                        # a wall push at 20 and only five more rightward
                        # (or reflected leftward) moves through step 25.
                        assert late and crossing == 19 and 166 <= dst <= 170
                        assert tuple(directed[24:]) == (299, 309)
                        misses[direction, dst] += 1
                assert sorted(crossings) == [c, c + 7]
    total = {t: sum(v for (h, _, _), v in counts.items() if h == t) for t in (25, 26)}
    assert (ceiling, total[25], total[26]) == (256, expected, 512)
    print(f"Shift {shift:+d} | menu 25/26: {ceiling}/512 | free 25: {total[25]}/512 | free 26: 512/512")
    for direction, name in ((1, "right"), (-1, "left")):
        early, late = [counts[25, direction, branch] for branch in (False, True)]
        assert early == 128 and counts[26, direction, True] == 128
        targets = {d: n for (v, d), n in sorted(misses.items()) if v == direction}
        print(f"  {name}: early {early}/128, late {late}/128, misses by directed target {targets}")


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--midpoint", type=Path, help="Override location of the +26 test bank")
    args = parser.parse_args()
    ext = args.extension.resolve()
    sys.path.insert(0, str(ext))
    import rooms
    assert Path(rooms.__file__).resolve() == ext / "rooms.py"
    for path, targets in (
        (ext / "controls/doors/rooms_doors.npz", {0: 484, 52: 484}),
        (args.midpoint or ext / "adapted/midpoint.npz", {26: 504}),
        (ext.parent / "fits/data/test.npz", {13: 504, 39: 504}),
    ):
        keys = ("shift", "door", "base", "init", "goal", "menu", "closest", "terminal")
        with np.load(path, allow_pickle=False) as bank:
            data = {k: bank[k] for k in keys}
        assert set(data["shift"]) == set(targets)
        for shift, expected in targets.items():
            panel = {k: value[data["shift"] == shift] for k, value in data.items()}
            evaluate(panel, shift, expected, rooms)


if __name__ == "__main__":
    main()
