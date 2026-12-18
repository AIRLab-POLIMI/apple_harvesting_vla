"""
Policy observation extraction utilities.

Converts Isaac Lab environment observations to the batch format
expected by LeRobot policies (joint-space or end-effector + images).
"""

import numpy as np
import torch

from piper_harvest_lab.contact_force import get_gripper_contact_tau
from piper_harvest_lab.joint_mapping import inverse_map_sim_to_leader

# Mirror REAL_JOINT_LIMITS_DEG (URDF-aligned), used by EE extraction so the
# joints->URDF mapping matches the dataset conversion (convert_joint_to_ee.py).
_QMIN_URDF_RAD = np.deg2rad(np.array([-150.0,   0.0, -170.0, -100.0, -70.0, -180.0]))
_QMAX_URDF_RAD = np.deg2rad(np.array([ 150.0, 180.0,    0.0,  100.0,  70.0,  180.0]))


def leader_to_urdf_rad_6(leader_6: np.ndarray) -> np.ndarray:
    """Map leader-normalized arm joints to URDF-aligned radians."""
    u = np.clip((leader_6 + 100.0) / 200.0, 0.0, 1.0)
    return _QMIN_URDF_RAD + u * (_QMAX_URDF_RAD - _QMIN_URDF_RAD)


def to_policy_image_tensor(image: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Convert an Isaac image to CHW float32 in [0, 1]."""
    tensor = image.detach().cpu() if isinstance(image, torch.Tensor) else torch.from_numpy(np.asarray(image))

    if tensor.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape {tuple(tensor.shape)}")

    if tensor.shape[-1] in (3, 4):
        tensor = tensor[..., :3]
        tensor = tensor.permute(2, 0, 1).contiguous()
    elif tensor.shape[0] in (3, 4):
        tensor = tensor[:3]
    else:
        raise ValueError(f"Unsupported image shape {tuple(tensor.shape)}")

    tensor = tensor.to(torch.float32)
    if tensor.max().item() > 1.0:
        tensor = tensor / 255.0
    return tensor


def policy_image_keys(policy) -> list[str]:
    """Read the policy's image inputs; absent configuration needs no adaptation."""
    try:
        expected = list(policy.config.input_features.keys())
    except Exception:
        return []
    return [key for key in expected if key.startswith("observation.images.")]


def remap_policy_images(batch, obs, image_keys, cache, camera_names, report, *, cache_prefix=""):
    """Rename existing tensors in place, filling missing cameras from observations.

    Cache only the key mapping, never image data. Preserve input order: a cached
    map and its diagnostic are created on the first use of a camera-key set.
    """
    cache_key = cache_prefix + ",".join(sorted(image_keys))
    rename_map = cache.get(cache_key)
    if rename_map is None:
        rename_map = {}
        for full_key in image_keys:
            short = full_key.split(".")[-1]
            rename_map[full_key] = f"observation.images.{camera_names.get(short, short)}"
        cache[cache_key] = rename_map
        report(", ".join(f"{v.split('.')[-1]}->{k.split('.')[-1]}"
                         for k, v in rename_map.items()))
    for target_key, source_key in rename_map.items():
        if target_key == source_key:
            continue
        if source_key in batch:
            batch[target_key] = batch.pop(source_key)
        else:
            short = source_key.split(".")[-1]
            visual = obs.get("visual", {})
            cam_obs = visual.get(f"camera_{short}")
            if cam_obs is not None:
                batch[target_key] = to_policy_image_tensor(cam_obs[0])
    for stale in list(batch.keys()):
        if stale.startswith("observation.images.") and stale not in image_keys:
            batch.pop(stale, None)


def _leader_joint_state(obs, qmin_8, qmax_8, device):
    sim_joints_8 = obs["policy"][0]
    if isinstance(sim_joints_8, torch.Tensor):
        sim_joints_8 = sim_joints_8.detach().to(device=device, dtype=torch.float32)
    else:
        sim_joints_8 = torch.as_tensor(sim_joints_8, device=device, dtype=torch.float32)
    return inverse_map_sim_to_leader(sim_joints_8, qmin_8, qmax_8, device).detach().cpu()


def _policy_batch(obs, state, task_prompt):
    ego_rgb = to_policy_image_tensor(obs["visual"]["camera_ego"][0])
    front_rgb = to_policy_image_tensor(obs["visual"]["camera_front"][0])
    return {
        "observation.state": state,
        "observation.images.ego": ego_rgb,
        "observation.images.front": front_rgb,
        "task": task_prompt,
    }


def extract_policy_obs(
    obs: dict,
    task_prompt: str,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
    env=None,
) -> dict:
    """Build the joint-space observation batch expected by LeRobot policies.

    Args:
        obs: Raw observation dict from Isaac Lab (with "policy" and "visual" keys).
        task_prompt: Language instruction for the policy.
        qmin_8: Joint min limits (8 DOF).
        qmax_8: Joint max limits (8 DOF).
        device: Torch device.
        env: Optional environment for contact tau (if None, tau=0).

    Returns:
        Dict with observation.state, observation.images.ego,
        observation.images.front, and task.
    """
    leader_7 = _leader_joint_state(obs, qmin_8, qmax_8, device)
    contact_tau = get_gripper_contact_tau(env) if env is not None else 0.0

    state = torch.zeros(8, dtype=torch.float32)
    state[:7] = leader_7
    state[7] = contact_tau

    return _policy_batch(obs, state, task_prompt)


def extract_policy_obs_ee(
    obs: dict,
    task_prompt: str,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
    fk_solver,
    env=None,
    ee_ref: bool = False,
    ee_rot: str = "rpy",
) -> dict:
    """Build the EE-space observation batch (matches an EE dataset from convert_joint_to_ee.py).

    ``ee_rot="rot6d"`` emits the continuous 6-D orientation instead of RPY (state
    becomes 11-D: xyz, the two rotation columns, gripper.pos, gripper.tau), matching
    a dataset converted with ``convert_joint_to_ee.py --rot rot6d`` (``ee_ref`` then
    selects ``--rot6d_ref``). World-frame RPY sits inside the gimbal lock for this
    task; see ``ee_frame.py``.

    When ``ee_ref`` is True the EE orientation is expressed relative to the
    nominal vertical grasp frame ``R_REF`` (matches a dataset converted with
    ``convert_joint_to_ee.py --rot ref_rpy``); default False uses
    world-frame RPY for compatible EE checkpoints.

    State layout (8,):
        [ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw, gripper.pos, gripper.tau]
    where (xyz, rpy) come from PiperFK on the URDF-aligned joints, gripper.pos
    is leader-normalized [0, 100] (matches convert_joint_to_ee.py), and tau
    is the contact-force scalar.
    """
    leader_7 = _leader_joint_state(obs, qmin_8, qmax_8, device).numpy()
    q_urdf_6 = leader_to_urdf_rad_6(leader_7[:6])
    # fk_pose6(..., ref=False) is identical to fk_solver.compute(); ref=True
    # re-references orientation to R_REF (lazy import: keeps the joint-only
    # obs path free of the pinocchio/ee_frame dependency).
    from piper_harvest_lab.ee_frame import fk_pose6, fk_pose9
    if ee_rot == "rot6d":
        ee_pose = fk_pose9(fk_solver, q_urdf_6, ref=ee_ref).astype(np.float32)
    elif ee_rot == "rpy":
        ee_pose = fk_pose6(fk_solver, q_urdf_6, ref=ee_ref).astype(np.float32)
    else:
        raise ValueError(f"ee_rot must be 'rpy' or 'rot6d', got {ee_rot!r}")
    contact_tau = float(get_gripper_contact_tau(env)) if env is not None else 0.0

    k = ee_pose.shape[0]
    state = torch.zeros(k + 2, dtype=torch.float32)
    state[:k] = torch.from_numpy(ee_pose)
    state[k] = float(leader_7[6])
    state[k + 1] = contact_tau

    return _policy_batch(obs, state, task_prompt)


def current_q_urdf_6(
    obs: dict,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
) -> np.ndarray:
    """Return the current 6 arm joints in URDF radians (IK seed)."""
    leader_7 = _leader_joint_state(obs, qmin_8, qmax_8, device).numpy()
    return leader_to_urdf_rad_6(leader_7[:6])


def urdf_rad_to_leader_6(q_urdf_6: np.ndarray) -> np.ndarray:
    """Inverse of leader->URDF: URDF rad -> leader-normalized [-100, 100]."""
    denom = np.maximum(_QMAX_URDF_RAD - _QMIN_URDF_RAD, 1e-9)
    u = (q_urdf_6 - _QMIN_URDF_RAD) / denom
    return np.clip(u, 0.0, 1.0) * 200.0 - 100.0
