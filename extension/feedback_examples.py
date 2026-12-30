"""Independent witness and boundary checks for the 50-action diagnostic."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rooms


def simulate(direction, door, start, X, Y, dx, dy):
    def reflect(x):
        return x if direction == 1 else 224 - x

    spec = rooms.Room(0, (reflect(X), Y), door)
    assert len(dx) == len(dy) == 50
    path = rooms.trajectory(spec, (reflect(21), start), np.column_stack((np.multiply(direction, dx), dy)))
    hits = [t for t, p in enumerate(path, 1) if rooms.success(spec, p)]
    assert hits
    crossed = path[:, 0] >= 112 if direction == 1 else path[:, 0] < 112
    c = np.flatnonzero(crossed)[0] + 1
    assert abs(path[c - 1, 1] - door) <= 15.75
    assert c >= 19
    if X == 203:
        assert c <= 36 and hits[0] >= 33
    return int(c), hits[0], list(map(float, path[-1]))


for direction in (1, -1):
    # The two example starts in A can take the same first action, then branch at t=1.
    for y in (21, 203):
        if y == 21:
            dx = [1] * 50
            dy = [-1] + [1] * 8 + [0] * 10 + [1] * 23 + [0] * 8
        else:
            dx = [1] * 50
            dy = [-1] * 28 + [0] * 2 + [1] * 20
        print("A", direction, y, simulate(direction, 49, y, 203, 178, dx, dy))

    # Both targets in B can share the same prefix if target disclosure occurs at 25.
    for door in (36, 188):
        sign = -1 if door == 36 else 1
        for target in (39, 185):
            far = (door < 112) != (target < 112)
            prefix = [sign] * 15 + [0] * 4 + [-sign] * 6
            suffix = [-sign] * 24 + [0] if far else [sign] * 6 + [0] * 19
            dy = prefix + suffix
            print("B", direction, door, target,
                  simulate(direction, door, 112, 203, target, [1] * 50, dy))

        # Show that crossings at step 19 and 36, and hits at 33 and 50 are attainable.
        for delay in (0, 17):
            dx = [0] * delay + [1] * (50 - delay)
            dy = [sign] * 13 + [0] * (6 + delay) + [-sign] + [sign] * 3 + [0] * (27 - delay)
            got = simulate(direction, door, 112, 203, 39 if sign == -1 else 185, dx, dy)
            assert got[:2] == (19 + delay, 33 + delay), got
            print("boundary", direction, door, got)

    # Leftward motion needs strict crossing of the midpoint. Rightward equality suffices.
    spec = rooms.Room(0, (203, 39), 36)
    path = rooms.trajectory(spec, (112 - 5 * direction, 51.75), [(direction, 0), (direction, 1)])
    assert path[0, 0] == 112 and path[1, 0] == 124.5
    assert not rooms.success(spec, (187, 39))
    assert rooms.success(spec, (np.nextafter(np.float32(187), np.float32(188)), 39))
