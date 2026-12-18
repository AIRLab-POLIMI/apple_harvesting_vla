"""Policy observations and actions, converted from and to the simulator.

A policy works in the normalized space of the datasets (see `joints`). Its state and action are either the joints
or the hand pose. Everything is batched over N environments on the first axis.

The hand pose of a policy is the FK of the normalized joints read as URDF radians. The normalized joints turn j1, j4
and j6 opposite to the simulator joints (which follow the URDF), so this pose is the simulator hand pose mirrored in
y: a convention shared with the datasets the policies were trained on. The hand pose in the simulator world is
`kinematics.fk` of the simulator joints.
"""
import numpy as np
import torch

from harvest import joints
from harvest import kinematics as kin

TAU_MAX = 1.25              # gripper.tau of a firm grasp
TAU_FULL_FORCE_N = 120.0    # contact force at which gripper.tau stops growing
# names used by some policies; wrist_mirror, the third camera of the real robot, is not simulated: camera3 is dropped
CAMERA_ALIASES = {"camera1": "ego", "camera2": "front", "camera3": "wrist_mirror"}

# Hand rotation encodings for a policy: name -> (matrix to values, values to matrix, number of values).
ROTATIONS = {
    "rpy": (kin.R_to_rpy, kin.rpy_to_R, 3),
    "ref_rpy": (kin.to_ref_rpy, kin.from_ref_rpy, 3),
    "rot6d": (kin.R_to_rot6d, kin.rot6d_to_R, 6),
    "ref_rot6d": (lambda R: kin.R_to_rot6d(kin.R_REF.T @ R), lambda v: kin.R_REF @ kin.rot6d_to_R(v), 6),
}


# --- observations ---------------------------------------------------------------------------------------------------

def finger_force(*net_forces: torch.Tensor) -> torch.Tensor:
    """Total contact force (N,) in newtons, from the net forces (N, bodies, 3) of each finger sensor."""
    return torch.stack([torch.nan_to_num(force).norm(dim=-1).sum(dim=1) for force in net_forces]).sum(dim=0)


def gripper_tau(force: torch.Tensor) -> torch.Tensor:
    """Finger force (N,) to the gripper.tau of the datasets: linear up to TAU_FULL_FORCE_N, then flat."""
    return TAU_MAX * force.clamp(max=TAU_FULL_FORCE_N) / TAU_FULL_FORCE_N


def images(frames: torch.Tensor) -> torch.Tensor:
    """Camera frames (N, H, W, 3) uint8 to policy input images (N, 3, H, W) float32 in [0, 1]."""
    assert frames.dtype == torch.uint8 and frames.ndim == 4 and frames.shape[-1] == 3, \
        f"frames must be (N, H, W, 3) uint8, got {tuple(frames.shape)} {frames.dtype}"
    return frames.permute(0, 3, 1, 2).float() / 255


def joint_state(sim: torch.Tensor, tau: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor) -> torch.Tensor:
    """State (N, 8) of a joint policy: the seven normalized joints, then gripper.tau."""
    return torch.cat([joints.sim_to_leader(sim, qmin, qmax), tau[:, None]], dim=-1)


def urdf_joints(sim: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor) -> torch.Tensor:
    """Simulator arm joints (N, 6), normalized as in the datasets and read as URDF radians."""
    return joints.leader_to_urdf(joints.sim_to_leader(sim, qmin, qmax)[:, :6])


def ee_state(sim: torch.Tensor, tau: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor,
             rotation: str = "rpy") -> torch.Tensor:
    """State (N, 8) or (N, 11) of a hand-pose policy: position, rotation, gripper 0-100, gripper.tau."""
    encode = ROTATIONS[rotation][0]
    poses = [np.concatenate([pos, encode(R)]) for pos, R in map(kin.fk, urdf_joints(sim, qmin, qmax).cpu().numpy())]
    gripper = joints.sim_to_leader(sim, qmin, qmax)[:, 6:]
    return torch.cat([torch.tensor(np.array(poses), dtype=torch.float32, device=sim.device), gripper, tau[:, None]], dim=-1)


def observation(state: torch.Tensor, frames: dict[str, torch.Tensor], task) -> dict:
    """Policy input batch: the state, the frames of each image key (see `camera_keys`) and the instruction."""
    return {"observation.state": state, "task": task, **{key: images(rgb) for key, rgb in frames.items()}}


def camera_keys(policy_keys: list[str] | None, cameras: list[str]) -> dict[str, str]:
    """Batch key -> simulator camera, for the image inputs declared by a policy.

    Policies with inputs named `image*` rename ego and front in their own preprocessor.
    Cameras that the simulator does not have are left out.
    """
    names = [key.removeprefix("observation.images.") for key in policy_keys or []]
    if not names or any(name.startswith("image") for name in names):
        names = ["ego", "front"]
    return {f"observation.images.{name}": CAMERA_ALIASES.get(name, name) for name in names
            if CAMERA_ALIASES.get(name, name) in cameras}


# --- actions --------------------------------------------------------------------------------------------------------

def _checked(action: torch.Tensor, width: int) -> torch.Tensor:
    assert action.ndim == 2 and action.shape[-1] == width, f"action must be (N, {width}), got {tuple(action.shape)}"
    assert torch.isfinite(action).all(), f"action must be finite, got {action}"
    return action


def joint_action_to_sim(action: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor) -> torch.Tensor:
    """Normalized joint actions (N, 7) to simulator joints (N, 8)."""
    return joints.leader_to_sim(_checked(action, 7), qmin, qmax)


def ee_action_to_sim(action: torch.Tensor, sim: torch.Tensor, qmin: torch.Tensor, qmax: torch.Tensor,
                     rotation: str = "rpy", ik: kin.IK = kin.IK()) -> tuple[torch.Tensor, list[kin.IKInfo]]:
    """Hand-pose actions (N, 7) or (N, 10) to simulator joints (N, 8), and the IK result for each.

    An action is position, rotation, gripper 0-100. The IK starts from the measured joints `sim` (N, 8) of each arm,
    not from its last command, so that the step cap (`kin.IK.max_joint_step`) bounds how far a command can lead the
    arm: neither a policy jump nor an arm held back by a branch gets a command farther than that. The spare freedom
    is pulled toward a straight wrist (the default `kin.IK`), as in every mode.
    """
    _, decode, size = ROTATIONS[rotation]
    targets = _checked(action, 3 + size + 1).double().cpu().numpy()
    seeds = urdf_joints(sim, qmin, qmax).cpu().numpy()
    solved = [kin.ik(target[:3], decode(target[3:-1]), seed, ik) for target, seed in zip(targets, seeds)]
    arm = torch.tensor(np.array([q for q, _ in solved]), dtype=torch.float32, device=action.device)
    leader = torch.cat([joints.urdf_to_leader(arm), action[:, -1:].clamp(0, 100)], dim=-1)
    return joints.leader_to_sim(leader, qmin, qmax), [info for _, info in solved]


def ee_chunk_to_joints(chunk: torch.Tensor, seed: torch.Tensor, rotation: str = "rpy",
                       ik: kin.IK = kin.IK()) -> tuple[torch.Tensor, list[kin.IKInfo]]:
    """A chunk (T, 7) or (T, 10) of hand-pose actions to normalized joint commands (T, 7), and the IK result for each
    row.

    The chunk is a trajectory, not T separate poses: the IK of each row starts from the previous row, the first from
    `seed`, normalized arm joints (6,). The spare freedom is pulled toward a straight wrist, as in `ee_action_to_sim`:
    pulled toward the previous row, j4 and j6 would drift apart a little with every apple, a wrist twist that leaves
    the hand pose unchanged and that a policy observing only the hand cannot undo. The gripper column is copied.
    """
    _, decode, size = ROTATIONS[rotation]
    targets = _checked(chunk, 3 + size + 1).double().cpu().numpy()
    q, arm, infos = joints.leader_to_urdf(seed.cpu()).double().numpy(), [], []
    for target in targets:
        q, info = kin.ik(target[:3], decode(target[3:-1]), q, ik)
        arm.append(q)
        infos.append(info)
    solved = joints.urdf_to_leader(torch.tensor(np.array(arm), dtype=torch.float32))
    return torch.cat([solved, chunk[:, -1:].float().cpu()], dim=-1), infos

