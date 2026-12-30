"""Actions 1–25 are raw zeros. Plan 26–50 once using two red-minus-green argmaxes."""

import numpy as np


def plan(current_xy, goal_xy):
    """Inputs are solely integer decoder outputs, shape (batch,2)."""
    p = current_xy.astype("f", copy=True)
    g = goal_xy.astype("f")
    direct = ((p[:, 0] <= 100) & (g[:, 0] <= 100)) | (
        (p[:, 0] >= 124) & (g[:, 0] >= 124)) | (
        (np.abs(p[:, 1]-49) <= 14) & (np.abs(g[:, 1]-49) <= 14))

    def via(q):
        waypoint = q.copy()
        waypoint[:, 0] = np.clip(q[:, 0], 99, 125)
        waypoint[:, 1] = 49
        return np.where(direct[:, None], g, waypoint)

    points = np.stack((via(p), via(g), g), axis=1)
    idx = np.zeros(len(p), dtype=int)
    row = np.arange(len(p))
    actions = np.empty((len(p), 25, 2), dtype="f")
    for step in range(25):
        for _ in range(2):
            idx += (idx < 2) & np.all(points[row, idx] == p, axis=1)
        delta = np.clip(points[row, idx] - p, -5, 5)
        actions[:, step] = delta / 5
        p += delta  # Dead reckoning only. No feedback inside the block.
    return actions
