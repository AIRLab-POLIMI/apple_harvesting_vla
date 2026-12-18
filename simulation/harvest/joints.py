"""Joint conventions: the eight simulator joints, and the seven normalized values used by datasets and policies.

Simulator: j1..j6 in radians, then the two fingers in metres of travel, mirrored (j8 = -j7).
Normalized: j1..j6 in [-100, 100] across each joint's range, then one gripper value in [0, 100], where 100 is
GRIPPER_OPEN_M of travel and the opening at episode start is 70 (`limits`).
This is the format of the leader arm used for teleoperation, hence the function names.

Functions work on the last axis: a batch of environments is (N, 8) in the simulator and (N, 7) normalized.
"""
import math

import torch

FINGER_OPEN_M = 0.035                                   # travel of each finger at episode start: gripper 70
HOME = (0.0,) * 6 + (FINGER_OPEN_M, -FINGER_OPEN_M)     # (8,) start pose of every episode: arm folded, fingers open
GRIPPER_OPEN_M = 0.05       # finger travel at gripper 100, in every environment: see `limits`

# The leader arm, and therefore the datasets and the policies, turns j1, j4 and j6 opposite to the simulator, whose
# joints follow the URDF used by `kinematics`.
ARM_SIGNS = torch.tensor([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0])
# Joint limits of the real arm (6, 2), in degrees (also used by `kinematics`) and in radians.
REAL_LIMITS_DEG = ((-150.0, 150.0), (0.0, 180.0), (-170.0, 0.0), (-100.0, 100.0), (-70.0, 70.0), (-180.0, 180.0))
REAL_LIMITS = torch.deg2rad(torch.tensor(REAL_LIMITS_DEG))


def limits(sim_limits: torch.Tensor, gripper_open_m: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The range (qmin, qmax), each (8,), spanned by the normalized values.

    For the arm: the simulator limits (8, 2) clipped to those of the real arm. For the fingers: 0 to `gripper_open_m`,
    the travel at gripper 100. Every environment here uses GRIPPER_OPEN_M, the convention of the published datasets
    and checkpoints, where the start opening (FINGER_OPEN_M) reads 70. Data normalized with 0.035 m read 100 at the
    same opening, and `scripts/eval.py` refuses checkpoints trained on them: hence no default.
    """
    if not (math.isfinite(gripper_open_m) and gripper_open_m > 0):
        raise ValueError(f"gripper_open_m must be finite and positive, got {gripper_open_m}")
    qmin, qmax = sim_limits[:, 0].clone(), sim_limits[:, 1].clone()
    if gripper_open_m > qmax[6] + 1e-7 or -gripper_open_m < qmin[7] - 1e-7:
        raise ValueError(f"gripper_open_m = {gripper_open_m} is beyond the fingers' travel, {qmax[6]:.4f} m")
    real = REAL_LIMITS.to(sim_limits.device)
    qmin[:6], qmax[:6] = torch.maximum(qmin[:6], real[:, 0]), torch.minimum(qmax[:6], real[:, 1])
    qmin[6], qmax[6], qmin[7], qmax[7] = 0.0, gripper_open_m, -gripper_open_m, 0.0
    return qmin, qmax


def leader_to_sim(leader: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor) -> torch.Tensor:
    """Normalized (..., 7) to simulator joints (..., 8). Values beyond the normalized range are clamped."""
    arm = qmin[:6] + ((leader[..., :6] + 100) / 200).clamp(0, 1) * (qmax[:6] - qmin[:6])
    finger = qmin[6] + (leader[..., 6:] / 100).clamp(0, 1) * (qmax[6] - qmin[6])
    return torch.cat([ARM_SIGNS.to(leader.device) * arm, finger, (-finger).clamp(qmin[7], qmax[7])], dim=-1)


def sim_to_leader(sim: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor) -> torch.Tensor:
    """Simulator joints (..., 8) to normalized (..., 7). The gripper is read from the first finger alone."""
    q = torch.cat([ARM_SIGNS.to(sim.device) * sim[..., :6], sim[..., 6:7]], dim=-1)             # (..., 7)
    span = (qmax[:7] - qmin[:7]).clamp(min=1e-9)        # a joint with no range reads as one of its ends
    fraction = ((q - qmin[:7]) / span).clamp(0, 1)
    return torch.cat([fraction[..., :6] * 200 - 100, fraction[..., 6:] * 100], dim=-1)


def leader_to_urdf(leader: torch.Tensor) -> torch.Tensor:
    """Normalized arm joints (..., 6) to URDF radians (..., 6), across the real arm's range."""
    lo, hi = REAL_LIMITS.to(leader.device).unbind(-1)
    return lo + ((leader + 100) / 200).clamp(0, 1) * (hi - lo)


def urdf_to_leader(q: torch.Tensor) -> torch.Tensor:
    """URDF radians (..., 6) to normalized arm joints (..., 6). The inverse of `leader_to_urdf`."""
    lo, hi = REAL_LIMITS.to(q.device).unbind(-1)
    return ((q - lo) / (hi - lo)).clamp(0, 1) * 200 - 100
