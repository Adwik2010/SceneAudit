"""Sharp open-loop map omission bounds for the two-door panels. See CONTINUOUS.md."""
import argparse
from pathlib import Path
import sys
import numpy as np


def directed(start, goal):
    sign = 1 if start[0] < 112 else -1
    x = 112 + sign * (int(start[0]) - 112)
    dst = 112 + sign * (int(goal[0]) - 112)
    assert 55 <= x <= 68 and 161 <= dst <= 177
    return sign, x, dst


def bounds(start, goal, horizon):
    """First possible side change and upper bound on the number of successful doors."""
    sign, x, dst = directed(start, goal)
    lead = (112 - x + 4) // 5 if sign == 1 else (112 - x) // 5 + 1
    assert horizon >= 25 and 9 <= lead <= 12
    maxx = 124.5 + 5 * (horizon - lead - 8)
    return lead, 1 + int(dst - maxx < 16)


def shared(start, goal, horizon):
    """One common list of pixel increments. No door, menu, index or feedback."""
    shift = min((0, 26, 52), key=lambda a: min(abs(start[1] - a - b) for b in (57, 93)))
    sign, _, dst = directed(start, goal)
    lead, _ = bounds(start, goal, horizon)
    edges = [64.5 + shift, 85.5 + shift]
    if goal[1] < 75 + shift:
        edges.reverse()
    first, second = edges
    toward_first = 1 if first > second else -1
    y = int(start[1])
    plan = []
    for t in range(1, horizon + 1):
        if t <= lead:
            waypoint = first
        elif t <= lead + 7:
            waypoint = second
        elif t == lead + 8:
            waypoint = second + toward_first
        else:
            waypoint = int(goal[1])
        dy = min(5, max(-5, waypoint - y))
        if lead < t <= lead + 4:
            dx = 0
        elif t > lead + 8:
            dx = min(5, max(0, dst - 9 - (124.5 + 5 * (t - lead - 9))))
        else:
            dx = 5
        plan.append((sign * dx, dy))
        y += dy
    return np.asarray(plan), shift


def quarter_path(start, motion4, door):
    """Independent integer recurrence in quarter pixels. Physical coordinates."""
    x, y = (4 * int(v) for v in start)
    gap = 4 * int(door)
    states = []
    for dx, dy in motion4:
        old_left = x < 448
        x = min(812, max(84, x + dx))
        y = min(812, max(84, y + dy))
        if abs(y - gap) > 63:
            if old_left and x > 400:
                x = 398
            elif not old_left and x < 496:
                x = 498
        states.append((x, y))
    return np.asarray(states, dtype=np.int64)


def temporal(dst):
    """Same dots and doors as temporal.py, varying only target x."""
    return dict(door=np.array([49, 101]), shift=np.array([0, 0]),
                init=np.array([[[60, 57], [60, 93]]] * 2),
                goal=np.array([[[dst, 57], [dst, 93]]] * 2))


def audit(d, horizon, rooms):
    for key in ('init', 'goal', 'shift', 'door'):
        assert np.array_equal(d[key], d[key].astype(int))
        if key != 'door':
            assert np.array_equal(d[key][::2], d[key][1::2])
    total, pairs = 0, 0
    for i in range(0, len(d['init']), 2):
        doors = d['door'][i:i+2]
        for s in d['init'][i]:
            for g in d['goal'][i]:
                lead, bound = bounds(s, g, horizon)
                motion, shift = shared(s, g, horizon)
                assert shift == d['shift'][i] and set(doors) == {49 + shift, 101 + shift}
                assert all(min(abs(z[1] - shift - b) for b in (57, 93)) <= 3 for z in (s, g))
                plan = motion.astype('f') / 5
                assert plan.shape == (horizon, 2) and np.max(np.abs(plan)) <= 1
                assert np.array_equal(plan * 5, motion)
                motion4 = (4 * motion).astype(int)
                assert np.array_equal(motion4, 4 * motion)
                steps = motion4.tolist()
                exact = np.stack([quarter_path(s, steps, door) for door in doors])
                paths = np.stack([rooms.trajectory(rooms.Room(0, (0., 0.), door), s, plan)
                                  for door in doors])
                assert np.array_equal(paths * 4, exact)
                # Compare both success criteria using integer squared distances.
                d2 = ((exact - 4 * g.astype(np.int64)) ** 2).sum(-1)
                assert (d2[:, -1] < 64**2).sum() == (d2.min(1) < 64**2).sum() == bound
                assert np.array_equal(np.linalg.norm(paths - g, axis=-1) < 16, d2 < 64**2)
                # Crossing step and exact coordinates after both snaps.
                sign, _, dst = directed(s, g)
                crossed = (exact[:, :, 0] >= 448) if sign == 1 else (exact[:, :, 0] < 448)
                assert crossed.any(1).all()
                assert sorted(crossed.argmax(1) + 1) == [lead, lead + 7]
                x4 = 448 + sign * (exact[:, :, 0] - 448)
                assert sorted(x4[:, lead + 7]) == [498, 578]
                late = min(dst - 9, 124.5 + 5 * (horizon - lead - 8))
                assert sorted(x4[:, -1]) == [4 * late, 4 * late + 80]
                assert (exact[:, -1, 1] == 4 * g[1]).all()
                total += bound
                pairs += 1
    return total, 2 * pairs


def run(src, ordered):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    sys.path.insert(0, str(src))
    import rooms
    assert Path(rooms.__file__).resolve() == (src / 'rooms.py').resolve()
    cases = []
    for p, expected in [
        (src / 'controls/doors/rooms_doors.npz', [968, 1024, 1024, 1024]),
        (src / 'adapted/midpoint.npz', [504, 512, 512, 512]),
        (ordered, [840, 984, 1016, 1024])
    ]:
        with np.load(p) as f:
            d = {k: f[k] for k in ('door', 'init', 'goal', 'shift')}
        cases.append((p.stem, d, expected))
    for dst in (170, 171, 172):
        cases.append((f'temporal {dst}', temporal(dst), [8 if dst == 170 else 4, 8, 8, 8]))
    print('Panel / size / hits by 25, 26, 27, 28 actions (also terminal)')
    for name, d, expected in cases:
        counts = [audit(d, h, rooms) for h in range(25, 29)]
        assert counts == [(k, expected[-1]) for k in expected]
        print(name, counts[0][1], *[k for k, _ in counts])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--ordered', type=Path)
    args = parser.parse_args()
    run(args.extension, args.ordered or args.extension / 'ordering/ordered.npz')
