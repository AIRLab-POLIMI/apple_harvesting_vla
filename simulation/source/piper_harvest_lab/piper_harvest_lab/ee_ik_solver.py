"""
SDK-agnostic IK for the Piper 6-DOF arm (Pinocchio-based).

Damped least-squares Newton solver with selectable orientation task. By
default the task is 5D (xyz + roll + pitch) so the EE yaw stays a free
DOF; this avoids per-step joint jumps when an EE policy emits noisy yaw
values. Set ``free_yaw=False`` for a full 6D pose task.

The solver works in URDF radians and uses the same URDF as
``PiperFK``, so the FK/IK pair is consistent.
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

# Mirror REAL_JOINT_LIMITS_DEG from joint_mapping.py (URDF-aligned).
QMIN_RAD = np.deg2rad(np.array([-150.0,   0.0, -170.0, -100.0, -70.0, -180.0]))
QMAX_RAD = np.deg2rad(np.array([ 150.0, 180.0,    0.0,  100.0,  70.0,  180.0]))


def _R_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """RPY (intrinsic ZYX = extrinsic XYZ; R = Rz@Ry@Rx) -> 3x3 rotation matrix.

    Matches the convention used by ``fk_solver._rpy_from_rotation_sdk``.
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


class PiperEEIK:
    """Damped least-squares pose IK for the Piper end-effector."""

    def __init__(
        self,
        urdf_path: str = _URDF_PATH,
        frame_name: str = EE_FRAME_NAME,
        max_iters: int = 50,
        pos_tol: float = 1e-3,
        rot_tol: float = 5e-3,
        damping: float = 1e-2,
        max_step: float = 0.4,
        free_yaw: bool = True,
        null_space_weight: float = 0.1,
        max_joint_step: float = 0.30,
        null_space_target: str = "seed",
    ):
        self.model = pin.buildModelFromUrdf(urdf_path)
        if not self.model.existFrame(frame_name):
            _joint6 = self.model.getJointId("joint6")
            try:
                # pinocchio 3.x: Frame(name, parent_joint, placement, type)
                _frame = pin.Frame(
                    frame_name,
                    _joint6,
                    pin.SE3.Identity(),
                    pin.FrameType.OP_FRAME,
                )
            except Exception:
                # pinocchio 2.x: Frame(name, parent_joint, parent_frame, placement, type)
                _frame = pin.Frame(
                    frame_name,
                    _joint6,
                    0,
                    pin.SE3.Identity(),
                    pin.FrameType.OP_FRAME,
                )
            self.model.addFrame(_frame)
        self.frame_id = self.model.getFrameId(frame_name)
        self.data = self.model.createData()
        self.nq = self.model.nq
        if self.nq != 6:
            raise ValueError(f"Expected 6-DOF Piper URDF, got nq={self.nq}")
        self.max_iters = int(max_iters)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.damping = float(damping)
        self.max_step = float(max_step)
        self.free_yaw = bool(free_yaw)
        # Null-space bias pulls the redundant DOF (the yaw direction when
        # ``free_yaw`` is True) toward the seed pose, so successive solves
        # don't pick wildly different yaw values across steps.
        self.null_space_weight = float(null_space_weight)
        # What the null-space bias pulls toward. "seed": the seed pose (the default).
        # "neutral": the seed with the wrist straight, j4 = j6 = 0. Near j5 = 0 the
        # j4/j6 axes align and the split between them is free: pulled toward the seed,
        # a policy's small orientation errors ratchet j4/j6 away at every j5 crossing;
        # pulled toward the straight wrist the demos use, j4/j6 stay near it.
        # With "neutral" the bias also acts in the full 6-D task, where it only has
        # room in the directions the damping leaves free (the singular ones).
        if null_space_target not in ("seed", "neutral"):
            raise ValueError(f"null_space_target must be 'seed' or 'neutral', got {null_space_target!r}")
        self.null_space_target = str(null_space_target)
        # Hard per-joint cap on |q_solution - q_seed|. Safety net against
        # jumps when the IK target is unreachable or the policy output
        # changes abruptly. Too tight and the IK can't reach reachable
        # targets in a single step (the robot oscillates between
        # consecutive policy chunks); too loose and it lets through
        # large per-step jumps. Default 0.30 rad ~= 17.2 deg.
        self.max_joint_step = float(max_joint_step)
        self.qmin = QMIN_RAD.copy()
        self.qmax = QMAX_RAD.copy()

    def solve(
        self,
        target_pos: np.ndarray,
        target_rpy: np.ndarray,
        q_seed_6: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """Solve IK for a target EE pose given as position + RPY.

        Thin wrapper around :meth:`solve_R`: builds the target rotation matrix
        from ``target_rpy`` (FK/IK RPY convention). Prefer :meth:`solve_R` at
        runtime when you already hold the target rotation matrix (e.g. after
        de-referencing a policy action), so you never re-extract Euler angles
        near the gimbal lock.

        Args:
            target_pos: (3,) world-frame target position [m].
            target_rpy: (3,) target RPY [rad]. Yaw is ignored when
                ``free_yaw`` is True.
            q_seed_6: (6,) initial guess [URDF rad].
        """
        target_rpy = np.asarray(target_rpy, dtype=np.float64).reshape(3)
        return self.solve_R(target_pos, _R_from_rpy(*target_rpy), q_seed_6)

    def solve_R(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_seed_6: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """Solve for joint angles that achieve a target EE pose.

        Args:
            target_pos: (3,) world-frame target position [m].
            target_R: (3, 3) world-frame target rotation matrix. When
                ``free_yaw`` is True the world z-axis rotation is left free.
            q_seed_6: (6,) initial guess [URDF rad].

        Returns:
            (q_solution, info) with keys 'iters', 'pos_err', 'rot_err',
            'converged', 'capped', 'max_abs_delta'.
        """
        q_seed = np.asarray(q_seed_6, dtype=np.float64).reshape(6).copy()
        q = np.clip(q_seed, self.qmin, self.qmax).copy()
        q_bias = q_seed.copy()
        if self.null_space_target == "neutral":
            q_bias[3] = 0.0
            q_bias[5] = 0.0
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_R = np.asarray(target_R, dtype=np.float64).reshape(3, 3)

        pos_err = float("inf")
        rot_err = float("inf")
        it = 0
        eye_n = np.eye(6)

        for it in range(1, self.max_iters + 1):
            pin.framesForwardKinematics(self.model, self.data, q)
            current_T = self.data.oMf[self.frame_id]
            current_pos = np.asarray(current_T.translation, dtype=np.float64)
            current_R = np.asarray(current_T.rotation, dtype=np.float64)

            e_pos = target_pos - current_pos
            R_err = target_R @ current_R.T
            e_rot = pin.log3(R_err)

            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(
                np.linalg.norm(e_rot[:2] if self.free_yaw else e_rot)
            )
            if pos_err < self.pos_tol and rot_err < self.rot_tol:
                break

            J = pin.computeFrameJacobian(
                self.model, self.data, q,
                self.frame_id, pin.LOCAL_WORLD_ALIGNED,
            )

            if self.free_yaw:
                err = np.concatenate([e_pos, e_rot[:2]])
                J_task = np.vstack([J[:3, :], J[3:5, :]])
            else:
                err = np.concatenate([e_pos, e_rot])
                J_task = J

            m = J_task.shape[0]
            damped = J_task @ J_task.T + (self.damping ** 2) * np.eye(m)
            J_pinv = J_task.T @ np.linalg.solve(damped, np.eye(m))  # (6, m)
            dq = J_pinv @ err

            # Null-space bias toward q_bias (uses the redundant DOF when
            # m < 6, e.g. yaw-free 5D task; with "neutral" also the singular ones).
            if self.null_space_weight > 0.0 and (m < 6 or self.null_space_target == "neutral"):
                null_proj = eye_n - J_pinv @ J_task
                secondary = self.null_space_weight * (q_bias - q)
                dq = dq + null_proj @ secondary

            step_norm = float(np.linalg.norm(dq))
            if step_norm > self.max_step:
                dq = dq * (self.max_step / step_norm)

            q = np.clip(q + dq, self.qmin, self.qmax)

        # Hard per-joint cap on the total delta from the seed (anti-jump
        # safety net even when the IK fails to converge).
        capped = False
        if self.max_joint_step > 0.0:
            delta = q - q_seed
            clipped = np.clip(delta, -self.max_joint_step, self.max_joint_step)
            if not np.allclose(clipped, delta):
                capped = True
            q = np.clip(q_seed + clipped, self.qmin, self.qmax)

        converged = (pos_err < self.pos_tol) and (rot_err < self.rot_tol)
        return q, {
            "iters": it,
            "pos_err": pos_err,
            "rot_err": rot_err,
            "converged": converged,
            "capped": capped,
            "max_abs_delta": float(np.max(np.abs(q - q_seed))),
        }
