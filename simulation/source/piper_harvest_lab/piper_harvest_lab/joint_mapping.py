"""
Joint mapping utilities for SO-101 leader <-> Piper sim conversion.

Converts between leader space ([-100,100] for arm, [0,100] for gripper)
and simulation space (arm joints in radians with ARM_SIGNS conventions,
finger joints in metres of travel).

Two leader profiles are supported (see ``leader_hardware.LEADER_PROFILES``);
both feed the same canonical 7-slot leader vector ``[j1..j6, gripper]`` into
:func:`map_leader_to_sim_logical`, so the sim action, the recorded dataset
action, and every downstream vector are shape/order-identical regardless of
which physical leader is attached:

* ``7dof`` (default): the custom ``so101_leader_7dof`` arm reports all 6 arm
  joints + gripper, filling every slot of the 7-slot vector directly.
* ``6dof``: a stock SO-ARM/SO-101 leader (``so101_leader``) reports only 5
  arm joints + gripper. Piper joint 4 (forearm roll) has no counterpart, so it
  is pinned to :data:`PIN_J4_SIM_RAD` (a fixed sim-space angle) and the stock
  read is expanded into the 7-slot vector by :func:`stock6_to_leader7`. The j4
  slot is filled with the leader-space value that maps back to the pin under
  the shared ARM_SIGNS / joint-limit calibration, so the expanded vector is
  self-consistent and byte-compatible with the 7dof path.

The Piper sim articulation exposes 8 DOF: the same 6 arm joints plus two
antagonistic finger joints. The single leader gripper value therefore drives
both fingers as a mirrored pair (q[7] = -q[6]). ``ARM_SIGNS`` flips individual
arm axes so the leader and the Piper USD share a handedness.

Stateless functional mapping used on the eval/inference path
(``policy_obs.py``, the eval scripts) where there is no leader hardware
object to carry the mapping state.
"""

import torch
import numpy as np

# Sign conventions applied to arm joints in sim space
ARM_SIGNS = torch.tensor([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0])

# Real joint limits from manufacturer (degrees)
REAL_JOINT_LIMITS_DEG = [
    (-150.0, 150.0),  # J1
    (0.0, 180.0),     # J2
    (-170.0, 0.0),    # J3
    (-100.0, 100.0),  # J4
    (-70.0, 70.0),    # J5
    (-180.0, 180.0),  # J6
]

# ---------------------------------------------------------------------------
# 6-DOF stock-leader support
# ---------------------------------------------------------------------------
# Logical index of Piper joint 4 (forearm roll) inside the 8-DOF sim vector and
# the 7-slot leader vector [j1..j6, gripper].
J4_LOGICAL_INDEX = 3

# In 6dof leader mode Piper joint 4 has no leader counterpart and is held at
# this fixed sim-space angle (radians); 0.0 rad = forearm roll centred. It is a
# named constant so the pin can be retuned in one place if a future stock rig
# needs a non-zero neutral.
PIN_J4_SIM_RAD = 0.0

# Stock SO-101 leader joint order -> index in the 7-slot Piper leader vector.
# The stock leader reports 5 arm joints + gripper (no forearm-roll joint):
#     shoulder_pan  -> j1      (slot 0)
#     shoulder_lift -> j2      (slot 1)
#     elbow_flex    -> j3      (slot 2)
#     wrist_flex    -> j5      (slot 4)
#     wrist_roll    -> j6      (slot 5)
#     gripper       -> gripper (slot 6)
# Slot 3 (j4) is intentionally absent here and pinned via PIN_J4_SIM_RAD.
STOCK6_TO_LEADER7_SLOT = [0, 1, 2, 4, 5, 6]


def read_sim_joint_limits_logical(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Read normalization bounds in logical order (j1..j8).

    Returns the intersection of sim limits and real manufacturer limits
    for joints 1-6. Fingers use authored limits unless the environment defines
    ``gripper_normalization_open_m`` (travel of each finger at normalized 100).
    This changes the data/control mapping, not the articulation's hard limits.
    """
    robot = env.unwrapped.scene["robot"]
    lims = robot.data.joint_pos_limits[0]  # shape (8, 2)

    sim_qmin = torch.tensor([lims[i, 0].item() for i in range(8)],
                            device=env.unwrapped.device, dtype=torch.float32)
    sim_qmax = torch.tensor([lims[i, 1].item() for i in range(8)],
                            device=env.unwrapped.device, dtype=torch.float32)

    real_limits_rad = torch.tensor(
        [[np.deg2rad(lo), np.deg2rad(hi)] for lo, hi in REAL_JOINT_LIMITS_DEG],
        dtype=torch.float32,
        device=env.unwrapped.device,
    )

    # Effective limits = intersection(sim, real) for joints 1-6; sim limits for gripper
    qmin = sim_qmin.clone()
    qmax = sim_qmax.clone()
    qmin[:6] = torch.maximum(sim_qmin[:6], real_limits_rad[:, 0])
    qmax[:6] = torch.minimum(sim_qmax[:6], real_limits_rad[:, 1])

    opening = getattr(env.unwrapped.cfg, "gripper_normalization_open_m", None)
    if opening is not None:
        opening = float(opening)
        if not np.isfinite(opening) or opening <= 0.0:
            raise ValueError("gripper_normalization_open_m must be finite and positive")
        if not (
            float(sim_qmin[6]) <= 0.0 <= opening <= float(sim_qmax[6]) + 1e-7
            and float(sim_qmin[7]) - 1e-7 <= -opening <= 0.0 <= float(sim_qmax[7])
        ):
            raise ValueError("Gripper normalization opening exceeds authored finger limits")
        qmin[6], qmax[6] = 0.0, opening
        qmin[7], qmax[7] = -opening, 0.0

    return qmin, qmax


def map_leader_to_sim_logical(
    leader_raw_7: torch.Tensor,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
) -> torch.Tensor:
    """Map SO-101 leader (7 DOF) to Piper sim (8 DOF) in logical order.

    leader_raw_7: [j1..j6, gripper] in [-100,100] / [0,100]
    Returns: [j1..j8] in logical order: j1..j6 in radians with ARM_SIGNS
    applied, j7/j8 finger travel in metres
    """
    joints6 = leader_raw_7[:6]
    grip = leader_raw_7[6]

    # Normalize to [0, 1]
    u = (joints6 + 100.0) / 200.0
    u = u.clamp(0.0, 1.0)

    # Map to joint limits
    q = torch.zeros(8, device=device, dtype=torch.float32)
    q[:6] = qmin_8[:6] + u * (qmax_8[:6] - qmin_8[:6])

    # Apply signs
    signs = ARM_SIGNS.to(device)
    q[:6] = signs * q[:6]

    # Gripper (mirrored fingers)
    ug = (grip / 100.0).clamp(0.0, 1.0)
    w7_min, w7_max = qmin_8[6], qmax_8[6]
    w8_min, w8_max = qmin_8[7], qmax_8[7]

    w = w7_min + ug * (w7_max - w7_min)
    q[6] = w.clamp(w7_min, w7_max)
    q[7] = (-w).clamp(w8_min, w8_max)

    return q


def inverse_map_sim_to_leader(
    q8_logical: torch.Tensor,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
) -> torch.Tensor:
    """Inverse mapping: sim observation (8 DOF logical) to leader format (7 DOF).

    Returns: [j1..j6, gripper] in [-100,100] / [0,100]
    """
    q = q8_logical.clone().to(device=device, dtype=torch.float32)

    # Remove signs
    signs = ARM_SIGNS.to(device)
    q[:6] = signs * q[:6]

    # Reverse mapping to [-100, 100]
    denom = (qmax_8[:6] - qmin_8[:6]).clamp(min=1e-9)
    u = (q[:6] - qmin_8[:6]) / denom
    u = u.clamp(0.0, 1.0)

    raw7 = torch.zeros(7, device=device, dtype=torch.float32)
    raw7[:6] = u * 200.0 - 100.0

    # Gripper to [0, 100]
    denom7 = (qmax_8[6] - qmin_8[6]).clamp(min=1e-9)
    ug = (q[6] - qmin_8[6]) / denom7
    raw7[6] = ug.clamp(0.0, 1.0) * 100.0

    return raw7


def leader_space_pin_j4(
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
) -> torch.Tensor:
    """Leader-space value ([-100,100]) for the j4 slot that maps to the pin.

    Runs the shared inverse mapping on a sim vector whose j4 entry is
    :data:`PIN_J4_SIM_RAD`, so the ARM_SIGNS / joint-limit calibration for j4 is
    reused verbatim (no duplicated magic numbers). Feeding the returned scalar
    back into slot 3 of a leader vector and through
    :func:`map_leader_to_sim_logical` reproduces sim ``q[3] == PIN_J4_SIM_RAD``
    exactly (the forward/inverse pair round-trips when the pin is within limits).
    """
    q8 = torch.zeros(8, device=device, dtype=torch.float32)
    q8[J4_LOGICAL_INDEX] = PIN_J4_SIM_RAD
    return inverse_map_sim_to_leader(q8, qmin_8, qmax_8, device)[J4_LOGICAL_INDEX]


def stock6_to_leader7(
    stock_raw_6: torch.Tensor,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
) -> torch.Tensor:
    """Expand a stock 6-DOF SO-101 leader reading into the 7-slot leader vector.

    ``stock_raw_6`` is ordered as the stock leader reports it (see
    :data:`STOCK6_TO_LEADER7_SLOT`):
        [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
    with arm joints in [-100,100] and gripper in [0,100].

    Returns the canonical ``[j1..j6, gripper]`` leader vector: the 5 stock arm
    joints + gripper are scattered into their Piper slots and the j4 slot is
    filled from :func:`leader_space_pin_j4`. The result is byte-compatible with
    the 7dof path: it can be fed to :func:`map_leader_to_sim_logical`, recorded
    as the dataset action, and inverse-mapped exactly like a native 7-DOF
    reading, and the produced sim pose always has j4 == PIN_J4_SIM_RAD.
    """
    stock = torch.as_tensor(stock_raw_6, dtype=torch.float32, device=device).reshape(-1)
    if stock.shape[0] != 6:
        raise ValueError(
            f"Expected 6-dim stock leader reading, got {tuple(stock.shape)}"
        )
    leader7 = torch.empty(7, device=device, dtype=torch.float32)
    for stock_idx, slot in enumerate(STOCK6_TO_LEADER7_SLOT):
        leader7[slot] = stock[stock_idx]
    leader7[J4_LOGICAL_INDEX] = leader_space_pin_j4(qmin_8, qmax_8, device)
    return leader7


def reorder_logical_to_action(logical_8: torch.Tensor, device) -> torch.Tensor:
    """Reorder from logical [j1..j8] to action order (identity for this USD)."""
    return logical_8
