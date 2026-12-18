"""eval_policy.py glue for the QP-RTC engine.

Exposes three helpers used in eval_policy.py:
  * ``setup_engine(...)``       : instantiate RTC or QP-RTC engine,
                                  wire RTCConfig into the policy and start.
  * ``build_engine_obs(...)``   : convert sim obs to the raw scalar+image dict
                                  the engine consumes (matches its hw_features).
  * ``engine_step_action(...)`` : one step of: notify_observation →
                                  get_action → notify_last_commanded_action,
                                  with starvation fallback.

The engine consumes raw observations (not the eval_policy preprocessor batch).
It runs the preprocessor internally via ``PolicyProcessorPipeline``. The raw
keys mirror what was used at training time:
  - ``joint_1.pos``...``joint_6.pos``, ``gripper.pos`` : leader-pct scalars
  - ``ego``, ``front``                                  : HxWxC RGB uint8 arrays
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # qp_rtc itself
sys.path.insert(0, str(HERE.parent))                # so qp_rtc.* works as a pkg

from isaac_robot_shim import IsaacRobotShim         # noqa: E402

# Order matches piper joint convention used everywhere downstream.
JOINT_KEYS = [f"joint_{i+1}.pos" for i in range(6)]
GRIPPER_KEY = "gripper.pos"
COMMAND_ACTION_KEYS = JOINT_KEYS + [GRIPPER_KEY]
# EE action keys (policy output for EE-trained checkpoints). When
# input_action_space == "ee" the engine factory expects these as
# ordered_action_keys; the engine then IK-retargets them into
# COMMAND_ACTION_KEYS before QP smoothing.
EE_KEYS = ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw"]
EE_ACTION_KEYS = EE_KEYS + [GRIPPER_KEY]


# REAL_JOINT_LIMITS_DEG: the URDF-aligned limits the QP works in.
# Source: piper_harvest_lab.joint_mapping.REAL_JOINT_LIMITS_DEG
REAL_JOINT_LIMITS_DEG = np.array([
    [-150.0,  150.0],   # joint_1
    [   0.0,  180.0],   # joint_2
    [-170.0,    0.0],   # joint_3
    [-100.0,  100.0],   # joint_4
    [ -70.0,   70.0],   # joint_5
    [-180.0,  180.0],   # joint_6
], dtype=np.float64)


def _to_pct_scalar(sim_joints_8: torch.Tensor, qmin_8: torch.Tensor,
                   qmax_8: torch.Tensor, device) -> list[float]:
    """Convert 8D sim joint state (rad) → 7D leader pct list.
    Uses inverse_map_sim_to_leader from the project's joint_mapping module.
    """
    from piper_harvest_lab.joint_mapping import inverse_map_sim_to_leader
    leader_7 = inverse_map_sim_to_leader(sim_joints_8, qmin_8, qmax_8, device)
    return leader_7.detach().cpu().tolist()


def _to_image_array(t: torch.Tensor | np.ndarray) -> np.ndarray:
    """Normalize image to (H, W, 3) uint8 numpy."""
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    a = np.asarray(t)
    if a.dtype != np.uint8:
        # Many sim observations come as float [0,1]: scale.
        if a.max() <= 1.0 + 1e-3 and a.min() >= -1e-3:
            a = (np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            a = a.astype(np.uint8)
    return a


def build_engine_obs(
    sim_obs: dict,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
    contact_tau: float = 0.0,
    image_keys: tuple[str, ...] = ("ego", "front"),
    *,
    input_action_space: str = "joint",
    fk_solver=None,
) -> dict[str, Any]:
    """Produce the dict the engine's notify_observation expects.

    For joint policies: state = [joint_1.pos..joint_6.pos, gripper.pos, gripper.tau].
    For EE policies (input_action_space="ee"): state = [ee.x..ee.yaw, gripper.pos,
    gripper.tau]. EE pose is computed from current joints via ``fk_solver`` (must
    be a PiperFK-compatible object exposing ``.compute(q_urdf_6_rad) -> (6,) rpy``).
    """
    sim_joints_8 = sim_obs["policy"][0]
    if not isinstance(sim_joints_8, torch.Tensor):
        sim_joints_8 = torch.as_tensor(sim_joints_8, device=device, dtype=torch.float32)
    leader_pct = _to_pct_scalar(sim_joints_8, qmin_8, qmax_8, device)
    out: dict[str, Any] = {}
    # Always include joint_*.pos in the obs (used by QP smoother as anchor).
    # For EE policies we also add ee.x..ee.yaw so the policy sees the state it
    # was trained on.
    for i, k in enumerate(JOINT_KEYS):
        out[k] = float(leader_pct[i])
    if input_action_space == "ee":
        if fk_solver is None:
            raise RuntimeError(
                "build_engine_obs(input_action_space='ee') requires fk_solver"
            )
        from piper_harvest_lab.policy_obs import leader_to_urdf_rad_6
        leader_np = np.asarray(leader_pct, dtype=np.float32)
        q_urdf_6 = leader_to_urdf_rad_6(leader_np[:6])
        ee_pose_6 = np.asarray(fk_solver.compute(q_urdf_6), dtype=np.float32)
        for i, k in enumerate(EE_KEYS):
            out[k] = float(ee_pose_6[i])
    out[GRIPPER_KEY] = float(leader_pct[6])
    out["gripper.tau"] = float(contact_tau)
    # images (raw HWC uint8; engine's build_dataset_frame consumes image_keys
    # without "observation.images." prefix; handled in build_dataset_frame)
    vis = sim_obs.get("visual", {})
    for k in image_keys:
        cam_key = f"camera_{k}"
        if cam_key in vis:
            out[k] = _to_image_array(vis[cam_key][0])
    return out


STATE_NAMES_JOINT = JOINT_KEYS + [GRIPPER_KEY, "gripper.tau"]
STATE_NAMES_EE = EE_KEYS + [GRIPPER_KEY, "gripper.tau"]
STATE_NAMES = STATE_NAMES_JOINT  # compatibility alias


def make_hw_features(image_keys: tuple[str, ...] = ("ego", "front"),
                     img_hw: tuple[int, int] = (360, 640),
                     input_action_space: str = "joint") -> dict:
    """Dataset-schema-matching features for the engine's ``build_dataset_frame``.

    For joint policies (``input_action_space="joint"``):
        observation.state    float32 [8]   names = JOINT_KEYS + [gripper.pos, gripper.tau]
    For EE policies (``input_action_space="ee"``):
        observation.state    float32 [8]   names = EE_KEYS + [gripper.pos, gripper.tau]
    """
    names = STATE_NAMES_EE if input_action_space == "ee" else STATE_NAMES_JOINT
    hw: dict = {}
    hw["observation.state"] = {
        "dtype": "float32",
        "shape": (len(names),),
        "names": list(names),
    }
    for k in image_keys:
        hw[f"observation.images.{k}"] = {
            "dtype": "image",
            "shape": (img_hw[0], img_hw[1], 3),
            "names": ["height", "width", "channels"],
        }
    return hw


def setup_engine(
    policy,
    preprocessor,
    postprocessor,
    *,
    use_qp: bool,
    execution_horizon: int,
    queue_threshold: int,
    prefix_attention_schedule: str,
    max_guidance_weight: float,
    qp_v_max_deg_s: float,
    qp_lambda_a: float,
    qp_lambda_j: float,
    qp_action_unit: str,
    qp_rate_hz: float,
    qp_strict_anchor: bool,
    fps: float,
    task_prompt: str,
    device: str,
    dump_dir: str | None,
    image_keys: tuple[str, ...] = ("ego", "front"),
    img_hw: tuple[int, int] = (256, 256),
    input_action_space: str = "joint",
    simulated_delay_ticks: int | None = None,
    target_chunk_size: int | None = None,
    runtime_blend_steps: int = 0,
):
    """Construct + start the engine (Sync path is bypassed: returns None,
    callers fall back to ``policy.select_action`` in that case).

    Returns:
        (engine, hw_features) on success, or (None, None) on failure.
    """
    # 1. Wire RTCConfig into the policy
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    # prefix_attention_schedule is a case-sensitive enum upstream: get_prefix_weights
    # silently falls through to an UnboundLocalError if the schedule string doesn't
    # match exactly. Force uppercase to normalize "linear"/"exp"/"zeros"/"ones".
    if isinstance(prefix_attention_schedule, str):
        prefix_attention_schedule = prefix_attention_schedule.upper()
    rtc_cfg = RTCConfig(
        enabled=True,                   # must be True (ActionQueue.merge branch)
        execution_horizon=execution_horizon,
        prefix_attention_schedule=prefix_attention_schedule,
        max_guidance_weight=max_guidance_weight,
    )
    policy.config.rtc_config = rtc_cfg
    if hasattr(policy, "init_rtc_processor"):
        policy.init_rtc_processor()

    # 2. Build hw_features stub (used as dataset_features stand-in too; the Sync
    # path is bypassed for RTC/QP; the factory still requires the arg).
    hw_features = make_hw_features(image_keys=image_keys, img_hw=img_hw,
                                   input_action_space=input_action_space)
    dataset_features = hw_features

    # 3. Robot shim
    shim = IsaacRobotShim(
        joint_limits_deg=REAL_JOINT_LIMITS_DEG,
        action_features=COMMAND_ACTION_KEYS,
        robot_type="piper",
    )

    # 4. Build engine config + instantiate via factory
    from qp_rtc.inference_engine.factory import (
        QPRTCInferenceConfig, RTCInferenceConfig, create_inference_engine,
    )
    if use_qp:
        cfg = QPRTCInferenceConfig(
            rtc=rtc_cfg,
            queue_threshold=queue_threshold,
            v_max_deg_s=qp_v_max_deg_s,
            lambda_a=qp_lambda_a,
            lambda_j=qp_lambda_j,
            rate_hz=qp_rate_hz,
            joint_keys=JOINT_KEYS,
            gripper_key=GRIPPER_KEY,
            action_unit=qp_action_unit,
            strict_anchor=qp_strict_anchor,
            joint_limits_deg=[tuple(r) for r in REAL_JOINT_LIMITS_DEG.tolist()],
            input_action_space=input_action_space,
            command_action_keys=COMMAND_ACTION_KEYS,
            dump_dir=dump_dir,
            simulated_delay_ticks=simulated_delay_ticks,
            target_chunk_size=target_chunk_size,
            runtime_blend_steps=runtime_blend_steps,
        )
    else:
        cfg = RTCInferenceConfig(
            rtc=rtc_cfg,
            queue_threshold=queue_threshold,
            dump_dir=dump_dir,
            simulated_delay_ticks=simulated_delay_ticks,
            target_chunk_size=target_chunk_size,
            runtime_blend_steps=runtime_blend_steps,
        )

    # Choose the policy-output action keys based on input_action_space.
    # For EE-trained checkpoints, the engine expects ee.x..ee.yaw + gripper.pos
    # (it IK-retargets to joint commands before QP smoothing).
    policy_ordered_keys = (
        EE_ACTION_KEYS if input_action_space == "ee" else COMMAND_ACTION_KEYS
    )

    engine = create_inference_engine(
        cfg,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        robot_wrapper=shim,
        hw_features=hw_features,
        dataset_features=dataset_features,
        ordered_action_keys=policy_ordered_keys,
        task=task_prompt,
        fps=fps,
        device=device,
        use_torch_compile=False,
    )
    # engine.start() alone does not set _policy_active, so resume() is required
    # before the first work batch; callers may pause() again between episodes/scenes.
    engine.start()
    engine.resume()
    return engine, hw_features


def engine_step_action(
    engine,
    obs_for_engine: dict,
    *,
    last_action_7: torch.Tensor | None,
    hold_last: bool,
    starvation_sleep_s: float = 0.0,
):
    """Publish obs and try to get the next action. Returns:
        (action_7_tensor, did_step)
    where did_step is True iff a fresh action was produced.
    On starvation: returns (last_action_7, False) if hold_last else (None, False).
    """
    engine.notify_observation(obs_for_engine)
    action = engine.get_action(None)
    if action is None:
        if hold_last and last_action_7 is not None:
            return last_action_7, False
        if starvation_sleep_s > 0.0:
            import time
            time.sleep(starvation_sleep_s)
        return None, False
    return action, True
