"""Cross-check every finite-menu outcome at three target x values. Requires temporal.py."""
from pathlib import Path
import argparse
import sys
import numpy as np


def verify(extension, temporal_dir):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    sys.path[:0] = [str(temporal_dir), str(extension)]
    import temporal
    _, m = temporal.make()
    assert m.shape == (38610, 25, 2)
    # Recover exact ideal pixel increments in twentieths, including 3.95 px.
    moves = np.rint(m * 100).astype(np.int32)
    assert np.array_equal(m, moves.astype(np.float32) / 100)
    labels = []
    for door in [49, 101]:
        for sy in [57, 93]:
            x = np.full(len(m), 60 * 20, np.int32)
            y = np.full(len(m), sy * 20, np.int32)
            xf = np.full(len(m), 60, np.float32)
            yf = np.full(len(m), sy, np.float32)
            hit = np.zeros((2, 3, len(m)), bool)
            for t in range(25):
                left = x < 112 * 20
                x = np.clip(x + moves[:, t, 0], 21 * 20, 203 * 20)
                y = np.clip(y + moves[:, t, 1], 21 * 20, 203 * 20)
                blocked = abs(y - door * 20) > 315
                x[blocked & left & (x > 100 * 20)] = 1990
                x[blocked & ~left & (x < 124 * 20)] = 2490
                old = xf < 112
                xf = np.clip(xf + m[:, t, 0] * 5, 21, 203)
                yf = np.clip(yf + m[:, t, 1] * 5, 21, 203)
                wall = abs(yf - door) > 15.75
                xf[wall & old & (xf > 100)] = 99.5
                xf[wall & ~old & (xf < 124)] = 124.5
                assert (abs(xf - x/20) < .001).all() and (yf == y/20).all()
                for j, gy in enumerate([57, 93]):
                    for k, dst in enumerate([170, 171, 172]):
                        now = (x - dst*20)**2 + (y - gy*20)**2 < (16*20)**2
                        assert np.array_equal(now, (xf - dst)**2 + (yf - gy)**2 < 16**2)
                        hit[j,k] |= now
                        if t == 24:
                            assert np.array_equal(now, hit[j,k])
            # A zero extension may still trigger a wall push. Check both sides.
            stalled = x.copy()
            blocked = abs(y - door*20) > 315
            stalled[blocked & (x < 112*20) & (x > 100*20)] = 1990
            stalled[blocked & (x >= 112*20) & (x < 124*20)] = 2490
            for j, gy in enumerate([57, 93]):
                by26 = hit[j,1] | ((stalled - 171*20)**2 + (y - gy*20)**2 < (16*20)**2)
                assert np.array_equal(by26, hit[j,1])
                assert np.array_equal(hit[j,0], hit[j,1]) and np.array_equal(hit[j,0], hit[j,2])
                through = abs(sy*20 + moves[:, :10, 1].sum(1) - door*20) <= 315
                at_goal_y = sy*20 + moves[:, :, 1].sum(1) == gy*20
                assert np.array_equal(hit[j,0], through & at_goal_y)
                labels.append(hit[j,0])
    w = np.stack(labels).reshape(2,2,2,-1)
    assert w.any(-1).all() and all(w.sum(i).max() == 1 for i in (0,1,2))
    print('Identical hit and terminal labels at x=170,171,172 for all', w.size, 'cell-plan combinations')
    print('Hits per cell', w.sum(-1).ravel())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--temporal-dir', type=Path)
    args = parser.parse_args()
    verify(args.extension, args.temporal_dir or args.extension)
