"""Shared EE orientation reference frame for the *re-referenced* RPY representation.

The world-frame ZYX-RPY EE representation has a gimbal-lock singularity at
``pitch = ±90°``, which is exactly the near-vertical grasp pose the Piper parks
at. Expressing the EE orientation relative to a fixed nominal grasp frame
``R_REF`` moves that singularity ~90° away from the harvesting workspace while
keeping the representation a plain 6-D ``[x, y, z, roll, pitch, yaw]`` (position
and gripper are untouched).

Single source of truth for ``R_REF``. It must be identical in:
  (1) dataset conversion  -> ``convert_joint_to_ee.py`` (``--rot ref_rpy``)
  (2) runtime observation -> ``policy_obs.extract_policy_obs_ee``
  (3) runtime action de-reference before IK -> ``eval_policy.ee_action_to_sim``

The rpy<->matrix convention is reused verbatim from the FK/IK pair
(``fk_solver._rpy_from_rotation_sdk`` / ``ee_ik_solver._R_from_rpy``) so the
representation can never silently drift from the kinematics.
"""

from __future__ import annotations

import math

import numpy as np

from piper_harvest_lab.ee_ik_solver import _R_from_rpy
from piper_harvest_lab.fk_solver import _rpy_from_rotation_sdk

# Nominal vertical grasp orientation (gripper-down). Fixed, not fitted from data:
# readable and stable. ``world_R_to_ref_rpy`` maps this pose to ~zero rotation.
R_REF_RPY = (0.0, math.pi / 2.0, 0.0)
R_REF = _R_from_rpy(*R_REF_RPY)


def world_R_to_ref_rpy(R_world: np.ndarray) -> np.ndarray:
    """World rotation matrix -> RPY expressed relative to ``R_REF``."""
    R_rel = R_REF.T @ np.asarray(R_world, dtype=np.float64)
    return _rpy_from_rotation_sdk(R_rel)


def ref_rpy_to_world_R(rpy_rel) -> np.ndarray:
    """RPY relative to ``R_REF`` -> world rotation matrix (inverse of the above)."""
    r, p, y = np.asarray(rpy_rel, dtype=np.float64).reshape(3)
    return R_REF @ _R_from_rpy(r, p, y)


def fk_pose6(fk, q_urdf_6: np.ndarray, *, ref: bool) -> np.ndarray:
    """``[x, y, z, roll, pitch, yaw]`` from FK; orientation re-referenced when ``ref``.

    Position (x, y, z) is identical regardless of ``ref``; only the 3 orientation
    channels change. Single helper shared by the converter and the runtime obs.
    """
    pos, R_world = fk.pose(q_urdf_6)
    rpy = world_R_to_ref_rpy(R_world) if ref else _rpy_from_rotation_sdk(R_world)
    return np.concatenate([pos, rpy])


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle (deg) between two rotation matrices (representation-free)."""
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Continuous 6-D orientation (Zhou et al., CVPR 2019): the first two columns of R
# ---------------------------------------------------------------------------
# Why this exists. World-frame RPY puts the harvesting posture (pitch near 90 deg)
# inside the ZYX gimbal lock, where only roll - yaw is determined: roll and yaw can
# jump by large angles between consecutive frames while the wrist itself barely turns.
#
# Two continuous alternatives:
#   * the R_REF-relative RPY above: its own singularity (relative pitch = +-90) lies
#     far from the harvesting posture. Same 6-D layout; the runtime reads it with
#     eval_policy --tune ee_ref=true.
#   * this 6-D form: continuous everywhere by construction, at the price of an
#     11-D state / 10-D action (eval_policy selects it from the 11-D state).
ROT6D_NAMES = ["ee.r1x", "ee.r1y", "ee.r1z", "ee.r2x", "ee.r2y", "ee.r2z"]


def rot6d_from_R(R: np.ndarray) -> np.ndarray:
    """First two columns of ``R`` (the EE x and y axes), flattened to 6."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    return np.concatenate([R[:, 0], R[:, 1]])


def R_from_rot6d(v) -> np.ndarray:
    """Gram-Schmidt the two columns back into a proper rotation (det +1)."""
    v = np.asarray(v, dtype=np.float64).reshape(6)
    b1 = v[:3] / max(float(np.linalg.norm(v[:3])), 1e-12)
    a2 = v[3:6] - float(b1 @ v[3:6]) * b1
    b2 = a2 / max(float(np.linalg.norm(a2)), 1e-12)
    b3 = np.cross(b1, b2)
    return np.column_stack([b1, b2, b3])


def fk_pose9(fk, q_urdf_6: np.ndarray, *, ref: bool = False) -> np.ndarray:
    """``[x, y, z, r1x, r1y, r1z, r2x, r2y, r2z]``; orientation relative to R_REF when ``ref``."""
    pos, R_world = fk.pose(q_urdf_6)
    R = R_REF.T @ np.asarray(R_world, dtype=np.float64) if ref else np.asarray(R_world, dtype=np.float64)
    return np.concatenate([pos, rot6d_from_R(R)])


def rot6d_to_world_R(v, *, ref: bool = False) -> np.ndarray:
    """Inverse of ``fk_pose9``'s orientation part: 6-D -> world rotation matrix."""
    R = R_from_rot6d(v)
    return R_REF @ R if ref else R
