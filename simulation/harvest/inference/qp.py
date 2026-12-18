"""QP smoothing of QP-RTC: makes a chunk feasible for the arm to follow.

A chunk takes effect some ticks after it was requested, when the arm is no longer where the policy observed it. For
each arm joint the QP finds the trajectory y closest to the chunk r that passes through the last command sent to the
arm (the anchor), never exceeds the joint speed limit, stays within the joint range and is smooth:

    minimise    |y - r|^2 + accel_weight |second differences of y|^2 + jerk_weight |third differences of y|^2
    subject to  |y[k+1] - y[k]| <= max_speed / hz,    lower <= y <= upper,    y[anchor row] = anchor

Angles inside the QP are in degrees; chunks of normalized commands go through `smooth`.
"""
import functools
from dataclasses import dataclass

import numpy as np
import osqp
import scipy.sparse as sp
import torch

from harvest import joints

LIMITS_DEG = torch.rad2deg(joints.REAL_LIMITS).double().numpy()     # (6, 2)
SOLVED = (1, 2)     # OSQP status values: solved, and solved to a lower accuracy


@dataclass(frozen=True)
class QP:
    # speed limit and weights as set for QP-RTC in the paper
    max_speed: float = 80.0         # degrees per second, for every arm joint
    accel_weight: float = 80.0
    jerk_weight: float = 80.0


@functools.cache
def matrices(steps: int, anchor_row: int, qp: QP):
    """Cost and constraint matrices of one joint's QP over `steps` ticks; chunks and joints only change the vectors."""
    eye = sp.eye(steps, format="csc")
    d1 = sp.diags([-1.0, 1.0], [0, 1], shape=(steps - 1, steps), format="csc")
    d2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(steps - 2, steps), format="csc")
    d3 = sp.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(steps - 3, steps), format="csc")
    cost = 2.0 * (eye + qp.accel_weight * (d2.T @ d2) + qp.jerk_weight * (d3.T @ d3))
    anchor = sp.csc_matrix(([1.0], ([0], [anchor_row])), shape=(1, steps))
    return sp.triu(cost, format="csc"), sp.vstack([d1, eye, anchor], format="csc")      # rows: speed, range, anchor


def smooth_deg(reference: np.ndarray, anchor: np.ndarray, delay: int, qp: QP, hz: float,
               limits: np.ndarray = LIMITS_DEG) -> np.ndarray:
    """Joint trajectories (T, J) in degrees, smoothed from `anchor` (J,), for an arm commanded at `hz`.

    The first `delay` rows of the chunk are already past when it takes effect: the anchor (the last command sent to
    the arm) stands for row delay - 1, and the first executed row continues from it. With no delay it stands for row 0.
    """
    steps, step = len(reference), qp.max_speed / hz
    cost, rows = matrices(steps, max(0, min(delay - 1, steps - 1)), qp)
    smoothed = np.empty_like(reference)
    for j in range(reference.shape[1]):
        lower = np.concatenate([np.full(steps - 1, -step), np.full(steps, limits[j, 0]), [anchor[j]]])
        upper = np.concatenate([np.full(steps - 1, step), np.full(steps, limits[j, 1]), [anchor[j]]])
        # A fresh solver per call, adapting rho at fixed iteration intervals, so the result depends only on this
        # joint's data: a warm solver retains earlier chunks, and by default OSQP adapts rho based on timing.
        solver = osqp.OSQP()
        solver.setup(P=cost, q=-2.0 * reference[:, j], A=rows, l=lower, u=upper, verbose=False, eps_abs=1e-5,
                     eps_rel=1e-5, polish=True, adaptive_rho_interval=25)
        result = solver.solve()
        assert result.info.status_val in SOLVED, f"the QP of joint {j + 1} did not solve: {result.info.status}"
        smoothed[:, j] = result.x
    return smoothed


def smooth(chunk: torch.Tensor, anchor: torch.Tensor, delay: int, qp: QP, hz: float) -> torch.Tensor:
    """Smooth a chunk (T, 7) of normalized joint commands from the last command `anchor` (7,).
    The gripper column is left unchanged."""
    lo, hi = LIMITS_DEG.T
    # not `joints.leader_to_urdf`, which clamps: the QP brings back a chunk that exceeds a joint's range
    degrees = lambda normalized: lo + (normalized.double().cpu().numpy() + 100) / 200 * (hi - lo)
    arm = smooth_deg(degrees(chunk[:, :6]), degrees(anchor[:6]), delay, qp, hz)
    smoothed = chunk.clone()
    smoothed[:, :6] = torch.from_numpy(((arm - lo) / (hi - lo) * 200 - 100).clip(-100, 100)).to(chunk)
    return smoothed
