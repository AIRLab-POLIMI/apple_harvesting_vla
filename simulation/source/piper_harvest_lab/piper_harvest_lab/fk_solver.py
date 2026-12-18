"""
Forward kinematics for the 6-DOF Piper arm (no gripper).

``PiperFK`` gives the end-effector pose (the joint6 frame) as position plus
rotation matrix (``pose``) or plus ZYX RPY (``compute``). The IK counterpart
is ``ee_ik_solver``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pinocchio as pin


_URDF_PATH = str(
    Path(__file__).parent / "assets" / "urdf" / "piper_no_gripper_description.urdf"
)

EE_FRAME_NAME = "ee_frame"


def _rpy_from_rotation_sdk(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix -> RPY (intrinsic ZYX = extrinsic XYZ; R = Rz@Ry@Rx) with gimbal-lock safety."""
    gimbal_eps = 1e-4
    if rot[2, 0] < -1 + gimbal_eps:
        return np.array([math.atan2(rot[0, 1], rot[1, 1]), math.pi / 2, 0.0])
    if rot[2, 0] > 1 - gimbal_eps:
        return np.array([-math.atan2(rot[0, 1], rot[1, 1]), -math.pi / 2, 0.0])

    pitch = math.atan2(-rot[2, 0], math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    cos_pitch = math.cos(pitch)
    return np.array(
        [
            math.atan2(rot[2, 1] / cos_pitch, rot[2, 2] / cos_pitch),
            pitch,
            math.atan2(rot[1, 0] / cos_pitch, rot[0, 0] / cos_pitch),
        ]
    )


class PiperFK:
    """Forward kinematics at the Piper joint6 frame using Pinocchio."""

    def __init__(self, urdf_path: str = _URDF_PATH):
        self.model = pin.buildModelFromUrdf(urdf_path)
        _joint6 = self.model.getJointId("joint6")
        try:
            # pinocchio 3.x: Frame(name, parent_joint, placement, type)
            _ee_frame = pin.Frame(
                EE_FRAME_NAME,
                _joint6,
                pin.SE3.Identity(),
                pin.FrameType.OP_FRAME,
            )
        except Exception:
            # pinocchio 2.x: Frame(name, parent_joint, parent_frame, placement, type)
            # parent_frame is frame-tree bookkeeping only; FK uses parent_joint +
            # placement, so universe (0) is safe.
            _ee_frame = pin.Frame(
                EE_FRAME_NAME,
                _joint6,
                0,
                pin.SE3.Identity(),
                pin.FrameType.OP_FRAME,
            )
        self.model.addFrame(_ee_frame)
        self.frame_id = self.model.getFrameId(EE_FRAME_NAME)
        self.data = self.model.createData()
        self.nq = self.model.nq

        home = self.compute(np.zeros(self.nq, dtype=np.float64))
        print(
            f"[PiperFK] Initialized. Home pose: "
            f"pos={np.round(home[:3] * 1000, 2)} mm, "
            f"rpy={np.round(np.degrees(home[3:]), 2)} deg"
        )

    def pose(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (position, rotation) for the end effector."""
        q = np.asarray(q_rad[: self.nq], dtype=np.float64)
        pin.framesForwardKinematics(self.model, self.data, q)
        frame = self.data.oMf[self.frame_id]
        position = np.asarray(frame.translation, dtype=np.float64).copy()
        rotation = np.asarray(frame.rotation, dtype=np.float64).copy()
        return position, rotation

    def compute(self, q_rad: np.ndarray) -> np.ndarray:
        """Return [x, y, z, roll, pitch, yaw] in meters/radians."""
        position, rotation = self.pose(q_rad)
        return np.concatenate([position, _rpy_from_rotation_sdk(rotation)])
