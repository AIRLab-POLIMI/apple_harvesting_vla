"""Kinematics of the PiPER arm: hand pose from joints (FK), and joints that reach a hand pose (IK).

Joints are the six arm joints in URDF radians. Poses are in the robot base frame, in metres. The hand frame is
`joint6`; the fingertips are TIP_OFFSET_M further along its z axis. One arm at a time: nothing here is batched.
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pinocchio as pin

from harvest.joints import REAL_LIMITS_DEG

URDF = Path(__file__).parent / "assets" / "piper_arm.urdf"
TIP_OFFSET_M = 0.13503
Q_MIN, Q_MAX = np.deg2rad(np.transpose(REAL_LIMITS_DEG))     # joint limits of the real arm, (6,) each
GIMBAL_EPS = 1e-4       # |sin(pitch)| closer than this to 1 counts as pitch = +-90 deg


@cache
def _arm():
    """The pinocchio model, its work buffer and the index of joint6. Built once."""
    model = pin.buildModelFromUrdf(str(URDF))
    assert model.nq == 6, f"{URDF.name} must describe the 6 arm joints, it has {model.nq}"
    return model, model.createData(), model.getJointId("joint6")


def fk(q) -> tuple[np.ndarray, np.ndarray]:
    """Position (3,) and rotation (3, 3) of the hand. Uses the first six values of `q`."""
    model, data, joint6 = _arm()
    pin.forwardKinematics(model, data, np.asarray(q, dtype=float)[:6])
    return data.oMi[joint6].translation.copy(), data.oMi[joint6].rotation.copy()


def tip(pos, R) -> np.ndarray:
    """Position (3,) of the fingertips for a hand pose."""
    return np.asarray(pos) + np.asarray(R) @ [0.0, 0.0, TIP_OFFSET_M]


# --- orientations ---------------------------------------------------------------------------------------------------

def rpy_to_R(rpy) -> np.ndarray:
    """Roll, pitch, yaw to a rotation matrix, R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def R_to_rpy(R) -> np.ndarray:
    """The inverse of `rpy_to_R`. At pitch = +-90 deg roll and yaw are not separable: yaw is returned as 0."""
    R = np.asarray(R)
    if abs(R[2, 0]) > 1 - GIMBAL_EPS:
        down = -np.sign(R[2, 0])                    # +1 for pitch = +90 deg
        return np.array([down * np.arctan2(R[0, 1], R[1, 1]), down * np.pi / 2, 0.0])
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    cp = np.cos(pitch)
    return np.array([np.arctan2(R[2, 1] / cp, R[2, 2] / cp), pitch, np.arctan2(R[1, 0] / cp, R[0, 0] / cp)])


# The grasp posture (gripper pointing down) sits at pitch = 90 deg, exactly where world roll and yaw are not separable.
# Orientations given to a policy are therefore expressed relative to this nominal grasp, or as rot6d.
R_REF = rpy_to_R([0.0, np.pi / 2, 0.0])


def to_ref_rpy(R) -> np.ndarray:
    """World rotation to roll, pitch, yaw relative to the nominal grasp."""
    return R_to_rpy(R_REF.T @ R)


def from_ref_rpy(rpy) -> np.ndarray:
    """Roll, pitch, yaw relative to the nominal grasp to a world rotation."""
    return R_REF @ rpy_to_R(rpy)


def R_to_rot6d(R) -> np.ndarray:
    """The first two columns of R, flattened (6,): an orientation with no singularity (Zhou et al., 2019)."""
    R = np.asarray(R)
    return np.concatenate([R[:, 0], R[:, 1]])


def rot6d_to_R(v) -> np.ndarray:
    """Two 3-vectors, not necessarily orthonormal, to a rotation by Gram-Schmidt: the first keeps its direction and the
    second loses its component along the first, so the result is not the nearest rotation (an SVD gives that). Zero
    vectors give zero columns, not a rotation."""
    a1, a2 = np.asarray(v, dtype=float).reshape(2, 3)
    b1 = a1 / max(np.linalg.norm(a1), 1e-12)
    a2 = a2 - (b1 @ a2) * b1
    b2 = a2 / max(np.linalg.norm(a2), 1e-12)
    return np.column_stack([b1, b2, np.cross(b1, b2)])


# --- inverse kinematics ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class IK:
    """Solver settings that trade accuracy for smooth, safe motion. The defaults are the evaluation settings, in every
    mode (`policy_io`); the expert's straight moves constrain the whole pose (`collect.motion`)."""
    free_yaw: bool = True               # leave the rotation about the world z axis free: 5 constraints, 6 joints
    null_space_weight: float = 0.1      # weight of the null-space pull toward `null_space_target`
    null_space_target: str = "neutral"  # "seed": stay near the seed; "neutral": the seed with a straight wrist
    max_joint_step: float = 0.30        # max joint change from the seed in one solve (rad); 0 = no cap
    max_iters: int = 50
    pos_tol: float = 1e-3               # m
    rot_tol: float = 5e-3               # rad
    damping: float = 1e-2               # keeps the least-squares step finite near singularities
    max_step: float = 0.4               # rad, largest joint-space step of one iteration

    def __post_init__(self):
        if self.null_space_target not in ("seed", "neutral"):
            raise ValueError(f"null_space_target must be 'seed' or 'neutral', got {self.null_space_target!r}")


@dataclass(frozen=True)
class IKInfo:
    """Solver result. The errors refer to the returned joints, after the step cap."""
    iters: int
    pos_err: float      # m
    rot_err: float      # rad, over the constrained rotation axes
    converged: bool
    capped: bool        # the step cap moved the solution back toward the seed


def _pose_error(pos, R, q) -> np.ndarray:
    """Target minus current pose as (6,): position, then rotation vector, both along the base axes."""
    current_pos, current_R = fk(q)
    return np.concatenate([pos - current_pos, pin.log3(R @ current_R.T)])


def ik(pos, R, q_seed, cfg: IK = IK()) -> tuple[np.ndarray, IKInfo]:
    """Joints (6,) that bring the hand to position `pos` and rotation `R`, starting from `q_seed`.

    Damped least squares, stepping from the seed. The spare freedom (the free yaw and, near a straight wrist, the
    split between j4 and j6) is pulled toward the seed, or toward the seed with j4 = j6 = 0.
    """
    pos, R, q_seed = np.asarray(pos, dtype=float), np.asarray(R, dtype=float), np.asarray(q_seed, dtype=float)[:6]
    assert np.isfinite(pos).all() and np.isfinite(R).all(), f"IK target must be finite, got pos={pos}"
    model, data, joint6 = _arm()
    task = slice(0, 5 if cfg.free_yaw else 6)       # rows constrained: xyz, rotation about x and y (and z)
    q_bias = q_seed.copy()
    if cfg.null_space_target == "neutral":
        q_bias[[3, 5]] = 0.0
    pull = cfg.null_space_weight > 0 and (cfg.free_yaw or cfg.null_space_target == "neutral")

    def errors(q):
        err = _pose_error(pos, R, q)
        return err[task], float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:task.stop]))

    q, iters = np.clip(q_seed, Q_MIN, Q_MAX), 0
    for iters in range(1, cfg.max_iters + 1):
        err, pos_err, rot_err = errors(q)
        if pos_err < cfg.pos_tol and rot_err < cfg.rot_tol:
            break
        pin.computeJointJacobians(model, data, q)
        J = pin.getJointJacobian(model, data, joint6, pin.LOCAL_WORLD_ALIGNED)[task]        # (rows, 6)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + cfg.damping**2 * np.eye(len(J)))              # (6, rows)
        dq = J_pinv @ err
        if pull:
            dq += (np.eye(6) - J_pinv @ J) @ (cfg.null_space_weight * (q_bias - q))
        if np.linalg.norm(dq) > cfg.max_step:
            dq *= cfg.max_step / np.linalg.norm(dq)
        q = np.clip(q + dq, Q_MIN, Q_MAX)

    capped = False
    if cfg.max_joint_step > 0:
        step = np.clip(q - q_seed, -cfg.max_joint_step, cfg.max_joint_step)
        capped = not bool(np.allclose(step, q - q_seed))
        q = np.clip(q_seed + step, Q_MIN, Q_MAX)
    _, pos_err, rot_err = errors(q)
    return q, IKInfo(iters, pos_err, rot_err, pos_err < cfg.pos_tol and rot_err < cfg.rot_tol, capped)
