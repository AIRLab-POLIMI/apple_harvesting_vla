#!/usr/bin/env python3
"""
DAgger-style dataset collection with policy + manual takeover.

Press S to start policy inference and recording. TAB cycles through policy,
leader alignment, manual teleoperation, and back to policy. Both policy and
manual frames are stored in the same 25 FPS episode.

Usage:
    python scripts/dagger_collect.py --output_dir datasets/recovery \\
        --checkpoint /path/to/ckpt --scene hedge_v2
    python scripts/dagger_collect.py --output_dir datasets/recovery \\
        --checkpoint /path/to/ckpt --resume
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# --help handling: see piper_harvest_lab.app_launcher_args (safe before AppLauncher).
from piper_harvest_lab.app_launcher_args import add_app_launcher_args

# Side-effect-free registry import: safe before AppLauncher.
from piper_harvest_lab.task_presets import TASK_PRESETS

from piper_harvest_lab.distractors import DEFAULT_INSTRUCTION
from piper_harvest_lab.recording_setup import (
    configure_recording_camera_sensors,
    connect_leader,
    get_cameras_cfg,
    validate_recording_cli,
)

# ---------------------------------------------------------------------------
# Argparse (must be before AppLauncher)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Collect DAgger recovery episodes with policy + manual takeover.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

# --- Core args ---------------------------------------------------------------
parser.add_argument(
    "--output_dir", type=str, required=True,
    help="Output dataset directory.",
)
parser.add_argument(
    "--resume", action="store_true", default=False,
    help="Resume recording into an existing dataset.",
)
parser.add_argument(
    "--checkpoint", type=str, required=True,
    help="Policy checkpoint directory (single path).",
)
parser.add_argument(
    "--scene", type=str, default="hedge_v2",
    choices=sorted(TASK_PRESETS),
    help="Environment variant (task preset).",
)
parser.add_argument(
    "--scenes_file", type=str, action="append", default=None,
    help="Replay EXACT scenes from a scene JSON instead of sampling random "
         "ones (e.g. the failed_scenes.json produced by "
         "`eval_policy.py --export_failed_scenes`). Pass more than once to "
         "concatenate multiple files. R advances to the next scene; S still "
         "starts/saves an episode and C/save reset only the robot so you can "
         "retry the SAME scene. Each scene's stored instruction overrides "
         "--instruction. Currently supports 'hedge_v2' scenes (apple_names + "
         "pose_ranges); --min/--max/--apple_colors are ignored in this mode.",
)
parser.add_argument(
    "--apple_colors", type=str, nargs="+", default=["red"],
    help="Apple colors to include.",
)
parser.add_argument(
    "--min_apples", type=int, default=None,
    help="Min apples per scene (default: scene preset value).",
)
parser.add_argument(
    "--max_apples", type=int, default=None,
    help="Max apples per scene (default: scene preset value).",
)
parser.add_argument(
    "--aux_cam", type=str, default="front", choices=("front", "right"),
    help="Auxiliary camera: 'front' or 'right' (Scout base right-side mount).",
)
parser.add_argument(
    "--instruction", type=str, default=DEFAULT_INSTRUCTION,
    help="Task instruction text (also used as policy prompt).",
)
parser.add_argument(
    "--record_fps", type=int, default=25,
    help="Target recording FPS.",
)
parser.add_argument(
    "--policy_format",
    choices=("auto", "joint", "ee"),
    default="auto",
    help="Proprio + action format the policy expects. 'auto' inspects the "
         "checkpoint training metadata. 'joint' feeds "
         "8-DOF joint state and consumes 7-DOF joint actions. 'ee' feeds the "
         "EE-pose state via PiperFK and runs PiperEEIK on the policy's "
         "EE-pose action before env.step.",
)
parser.add_argument(
    "--dataset_format",
    choices=("auto", "joint", "ee"),
    default="auto",
    help="State/action schema written to disk. 'auto' follows --policy_format. "
         "Both schemas match the local 25 FPS Piper datasets.",
)
parser.add_argument(
    "--include_dagger_metadata",
    action="store_true",
    default=False,
    help="Add intervention_flag, a_base_proposed, and scene_index features. "
         "Disabled by default so the schema matches standard local Piper datasets.",
)

# --- QP-RTC real-time chunking -------------------------------------------------
# Run the policy through the real-time-chunking engine during collection.
# Joint mode defaults to a queue threshold and execution horizon of 19; EE mode
# typically uses --rtc_queue_threshold 22. QP rate defaults to the 25 Hz DAgger
# record/control rate.
rtc_group = parser.add_argument_group(
    "QP-RTC real-time chunking",
    "Drive policy inference through the QP-RTC engine (scripts/qp_rtc) "
    "instead of raw select_action; matches eval_policy --inference_mode qp_rtc.",
)
rtc_group.add_argument(
    "--use_qp_rtc", action="store_true", default=False,
    help="Drive policy inference through the QP-RTC engine instead of raw "
         "policy.select_action. Smooths actions; matches eval_policy --inference_mode qp_rtc.",
)
rtc_group.add_argument("--rtc_execution_horizon", type=int, default=19,
                       help="Ticks (env steps) of the outgoing chunk's leftover actions used "
                            "as the RTC guidance prefix for the next inference call. JOINT "
                            "optimum 19; EE optimum 22.")
rtc_group.add_argument("--rtc_queue_threshold", type=int, default=19,
                       help="Trigger the next inference call once the action queue has this "
                            "many or fewer ticks left. JOINT optimum 19; EE optimum 22.")
rtc_group.add_argument("--rtc_chunk_size", type=int, default=40,
                       help="Truncate each predicted action chunk to this many ticks before "
                            "it enters the queue. Use this when the checkpoint's own action "
                            "horizon is longer than the RTC operating point being evaluated.")
rtc_group.add_argument("--rtc_runtime_blend_steps", type=int, default=10,
                       help="Ticks over which a newly landed chunk is command-space "
                            "crossfaded with the action it replaces, instead of switching "
                            "instantly. This is a runtime convenience, not part of the "
                            "official RTC algorithm; 0 = paper-faithful RTC (no crossfade).")
rtc_group.add_argument("--rtc_prefix_attention_schedule", type=str, default="EXP",
                       help="Shape of the RTC guidance weight over the prefix window, one of "
                            "EXP, LINEAR, ZEROS, ONES (case-insensitive). EXP concentrates "
                            "guidance on the earliest (soonest-executed) ticks.")
rtc_group.add_argument("--rtc_max_guidance_weight", type=float, default=10.0,
                       help="Upper bound on the RTC prefix guidance weight (unitless; scales "
                            "how strongly the new chunk is pulled toward the old one's "
                            "leftover actions at the start of the prefix window).")
rtc_group.add_argument("--qp_v_max_deg_s", type=float, default=55.0,
                       help="QP smoother per-joint velocity cap, in degrees/second. Default "
                            "is the measured trackable ceiling of the real Piper arm.")
rtc_group.add_argument("--qp_lambda_a", type=float, default=80.0,
                       help="QP smoother acceleration penalty weight (unitless; multiplies "
                            "the squared second-difference term in the smoothing cost -- "
                            "higher trades tracking of the raw policy output for smoothness).")
rtc_group.add_argument("--qp_lambda_j", type=float, default=80.0,
                       help="QP smoother jerk penalty weight (unitless; multiplies the "
                            "squared third-difference term in the smoothing cost -- higher "
                            "trades tracking of the raw policy output for smoothness).")
rtc_group.add_argument("--qp_action_unit", type=str, default="pct",
                       choices=("pct", "deg", "rad"),
                       help="Unit the QP smoother and robot command queue operate in: 'pct' "
                            "= [-100, 100] joint percentage (default for this project's "
                            "checkpoints), 'deg' = degrees, 'rad' = radians.")
rtc_group.add_argument("--qp_rate_hz", type=float, default=25.0,
                       help="Control rate (Hz) the QP smoother's velocity cap is expressed "
                            "against. Must match the control/record rate (dagger=25 Hz).")
rtc_group.add_argument("--qp_strict_anchor", action="store_true", default=False,
                       help="Raise instead of silently running the first chunk unanchored "
                            "when no last-commanded action or joint observation is available "
                            "yet to seed the QP.")

# --- Advanced ------------------------------------------------------------------
adv_group = parser.add_argument_group("Advanced")
adv_group.add_argument(
    "--leader_port", type=str, default="/dev/ttyACM0",
    help="SO-101 leader serial port.",
)
adv_group.add_argument(
    "--leader_type", type=str, default="7dof", choices=("7dof", "6dof"),
    help="Leader arm variant. '7dof' (default): custom so101_leader_7dof "
         "(6 arm joints + gripper), full control. '6dof': stock SO-ARM/SO-101 "
         "leader (so101_leader, 5 arm joints + gripper); Piper joint 4 (forearm "
         "roll) is NOT controlled and stays pinned. Recorded schema is "
         "byte-identical; leader alignment ignores the pinned joint.",
)
adv_group.add_argument(
    "--leader_align_tolerance",
    type=float,
    default=5.0,
    help="Maximum leader-space joint error accepted before TAB enters teleop.",
)
adv_group.add_argument(
    "--robot_reset_settle_steps",
    type=int,
    default=15,
    help="Control steps used to settle Piper at home after save/cancel.",
)
adv_group.add_argument(
    "--disable_fabric", action="store_true", default=False,
    help="Read physics state through USD instead of Isaac's fabric buffers. Fabric is the fast path and is on by default; turning it off makes the USD stage mirror the live physics, which is only useful when inspecting the scene with USD tooling.")

from piper_harvest_lab.lerobot_runtime import (  # noqa: E402
    checkpoint_pretrained_dir,
    guard_lerobot_runtime,
    preflight_checkpoint,
)
if "-h" not in sys.argv and "--help" not in sys.argv:
    _preflight_parser = argparse.ArgumentParser(add_help=False)
    _preflight_parser.add_argument("--checkpoint")
    _preflight_args, _ = _preflight_parser.parse_known_args()
    if _preflight_args.checkpoint:
        try:
            guard_lerobot_runtime()
            preflight_checkpoint(_preflight_args.checkpoint)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Cheap input validation before the (slow) Isaac launch.
for _problem in validate_recording_cli(
    min_apples=args_cli.min_apples, max_apples=args_cli.max_apples,
    apple_colors=args_cli.apple_colors,
    leader_port=args_cli.leader_port,
):
    parser.error(_problem)

try:
    guard_lerobot_runtime()
    preflight_checkpoint(args_cli.checkpoint)
except (FileNotFoundError, RuntimeError, ValueError) as exc:
    parser.error(str(exc))

args_cli.enable_cameras = True


# ---------------------------------------------------------------------------
# Launch Isaac Lab
# ---------------------------------------------------------------------------
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
import omni.appwindow

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import piper_harvest_lab.tasks  # noqa: F401
# Monkey-patch lerobot's video encoder to h264 + g=12 (vs the default
# libsvtav1 + g=2) before LeRobotRecorder imports save_episode/encode_video_frames.
# Keeps DAgger continuations of a record_dataset-produced dataset in the same
# codec so parquet/video frame counts and decode paths line up.
import piper_harvest_lab.lerobot_fast_encode  # noqa: F401
from piper_harvest_lab.camera_presets import apply_front_camera_preset
from piper_harvest_lab.lerobot_recorder import LeRobotRecorder
from piper_harvest_lab.task_presets import resolve_task
from piper_harvest_lab.joint_mapping import (
    read_sim_joint_limits_logical,
    map_leader_to_sim_logical,
    inverse_map_sim_to_leader,
    reorder_logical_to_action,
)
from piper_harvest_lab.contact_force import get_gripper_contact_tau
from piper_harvest_lab.policy_loader import (
    load_policy,
    release_policy_resources,
)
from piper_harvest_lab.policy_obs import (
    policy_image_keys,
    remap_policy_images,
    extract_policy_obs,
    extract_policy_obs_ee,
    current_q_urdf_6,
    leader_to_urdf_rad_6,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_env_cfg as apple_env_base,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v2_env_cfg as apple_env_v2,
)
from piper_harvest_lab.scene_schema import load_scenes_json

# QP-RTC inference engine integration (optional; sibling package qp_rtc/).
# Lets DAgger collection run the policy through the same RTC engine eval uses,
# so recorded policy-mode actions are smoothed instead of the raw jittery
# action-chunk output. Mirrors the import block in eval_policy.py.
_QP_RTC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qp_rtc")
if _QP_RTC_DIR not in sys.path:
    sys.path.insert(0, _QP_RTC_DIR)
if os.path.dirname(_QP_RTC_DIR) not in sys.path:
    sys.path.insert(0, os.path.dirname(_QP_RTC_DIR))
try:
    import qp_rtc as _qp_rtc_pkg
    sys.modules.setdefault("qp_rtc", _qp_rtc_pkg)
    from engine_integration import (
        setup_engine as _engine_setup,
        build_engine_obs as _engine_obs,
        engine_step_action as _engine_step,
    )
    _QP_RTC_AVAILABLE = True
except ImportError as _e:
    _QP_RTC_AVAILABLE = False
    _engine_setup = None
    _engine_obs = None
    _engine_step = None
    _qp_import_error = _e
from piper_harvest_lab.fk_solver import PiperFK
from piper_harvest_lab.ee_ik_solver import PiperEEIK
from piper_harvest_lab.leader_hardware import (
    enable_torque as _leader_enable_torque,
    disable_torque as _leader_disable_torque,
    send_position as _leader_send_position,
    read_leader_7 as _read_leader_7,
    leader_alignment_error as _leader_alignment_error,
    sanitize_leader_action_7 as _sanitize_leader_action_7,
)

# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------

class DaggerKeyboard:
    """Keyboard controls for DAgger collection."""

    def __init__(self):
        self.new_scene = False
        self.start_stop_episode = False
        self.cancel_episode = False
        self.toggle_control = False
        self.quit = False

        self._window = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._window.get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(
            self._keyboard, self._on_key,
        )

    def _on_key(self, event, *args, **kwargs):
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return False
        name = str(event.input.name)
        if name == "R":
            self.new_scene = True
            return True
        if name == "S":
            self.start_stop_episode = True
            return True
        if name == "C":
            self.cancel_episode = True
            return True
        if name == "TAB":
            self.toggle_control = True
            return True
        if name == "Q":
            self.quit = True
            return True
        return False

    def consume(self, attr: str) -> bool:
        value = getattr(self, attr)
        setattr(self, attr, False)
        return value

    def cleanup(self):
        if self._sub:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)
            self._sub = None


def _configure_env_step_rate(env_cfg, record_fps: float) -> None:
    """Make one environment control step represent one recorded frame."""
    if record_fps is None or record_fps <= 0.0:
        return
    sim_cfg = getattr(env_cfg, "sim", None)
    if sim_cfg is None:
        return

    target_fps = float(record_fps)
    current_dt = float(getattr(sim_cfg, "dt", 0.0) or 0.0)
    base_physics_hz = 1.0 / current_dt if current_dt > 0.0 else 120.0
    decimation = max(1, int(round(base_physics_hz / target_fps)))
    sim_dt = 1.0 / (target_fps * float(decimation))
    env_cfg.decimation = decimation
    sim_cfg.dt = sim_dt
    sim_cfg.render_interval = decimation
    print(
        f"[INFO] Env step synced to {target_fps:.2f}Hz "
        f"(sim.dt={sim_dt:.6f}s, decimation={decimation})"
    )


def _detect_policy_format(checkpoint: str, override: str) -> str:
    if override in ("joint", "ee"):
        return override

    train_cfg_path = checkpoint_pretrained_dir(checkpoint) / "train_config.json"
    try:
        with train_cfg_path.open("r", encoding="utf-8") as f:
            train_cfg = json.load(f)
    except Exception:
        print("[WARN] Could not infer policy format; defaulting to joint.")
        return "joint"

    repo_id = str((train_cfg.get("dataset") or {}).get("repo_id", "") or "").lower()
    job_name = str(train_cfg.get("job_name", "") or "").lower()
    ee_markers = (
        repo_id.endswith("_ee"),
        repo_id.endswith("-ee"),
        "_ee_" in repo_id,
        "-ee-" in repo_id,
        "/ee" in repo_id,
        "_ee" in job_name,
        "-ee" in job_name,
    )
    return "ee" if any(ee_markers) else "joint"


def _build_joint_record_state(obs, env, qmin_8, qmax_8, device, contact_tau=None):
    obs_logical_8 = obs["policy"][0].to(device=device, dtype=torch.float32)
    real_obs_7 = inverse_map_sim_to_leader(obs_logical_8, qmin_8, qmax_8, device)
    if contact_tau is None:
        contact_tau = get_gripper_contact_tau(env)

    state = torch.zeros(8, device=device, dtype=torch.float32)
    state[:7] = real_obs_7
    state[7] = contact_tau
    return state


def _leader_action_to_ee(action_7: torch.Tensor, fk_solver, device) -> torch.Tensor:
    leader_np = action_7.detach().cpu().numpy().reshape(-1)
    q_urdf_6 = leader_to_urdf_rad_6(leader_np[:6])
    ee_pose = fk_solver.compute(q_urdf_6).astype(np.float32)
    action_ee = torch.empty(7, device=device, dtype=torch.float32)
    action_ee[:6] = torch.from_numpy(ee_pose).to(device=device, dtype=torch.float32)
    action_ee[6] = float(leader_np[6])
    return action_ee


def _build_record_sample(
    obs,
    env,
    executed_action_7,
    qmin_8,
    qmax_8,
    device,
    dataset_format: str,
    fk_solver,
    contact_tau=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    joint_state = _build_joint_record_state(obs, env, qmin_8, qmax_8, device, contact_tau=contact_tau)
    if dataset_format == "joint":
        return joint_state, executed_action_7
    if fk_solver is None:
        raise RuntimeError("EE dataset recording requires PiperFK.")

    state_ee = torch.empty(8, device=device, dtype=torch.float32)
    state_ee[:6] = _leader_action_to_ee(joint_state[:7], fk_solver, device)[:6]
    state_ee[6:] = joint_state[6:]
    action_ee = _leader_action_to_ee(executed_action_7, fk_solver, device)
    return state_ee, action_ee


def _reset_policy_state(policy, preprocessor, postprocessor) -> None:
    for component in (policy, preprocessor, postprocessor):
        reset = getattr(component, "reset", None)
        if callable(reset):
            reset()


def _reset_robot_only(env, actions, settle_steps: int) -> dict:
    """Reset Piper to home without resetting apples, tree, basket, or lighting."""
    robot = env.unwrapped.scene["robot"]
    device = env.unwrapped.device
    num_joints = robot.data.joint_pos.shape[1]
    joint_names = list(robot.data.joint_names)
    home = torch.zeros((1, num_joints), device=device, dtype=torch.float32)
    if "joint7" in joint_names:
        home[0, joint_names.index("joint7")] = 0.035
    if "joint8" in joint_names:
        home[0, joint_names.index("joint8")] = -0.035

    env_ids = torch.tensor([0], device=device, dtype=torch.int64)
    robot.write_joint_state_to_sim(home, torch.zeros_like(home), env_ids=env_ids)
    obs = None
    for _ in range(max(1, int(settle_steps))):
        actions[0] = reorder_logical_to_action(home[0], device)
        obs, _, _, _, _ = env.step(actions)
    print("[INFO] Robot reset to home; environment state preserved.")
    return obs


_POLICY_IMAGE_KEY_MAP_CACHE: dict[str, dict[str, str]] = {}


def _adapt_policy_image_keys(batch: dict, obs: dict, policy) -> None:
    """Rename batch image entries to match the policy's expected keys.

    See eval_policy.py for the rationale. Sim env produces
    ``observation.images.ego``/``front``/``wrist_mirror``; policies trained on
    three-camera real-robot datasets expect ``camera1``/``camera2``/``camera3``. Map is
    ``camera1↔ego, camera2↔front, camera3↔wrist_mirror``.
    """
    image_keys = policy_image_keys(policy)
    if not image_keys:
        return
    remap_policy_images(
        batch, obs, image_keys, _POLICY_IMAGE_KEY_MAP_CACHE,
        {"camera1": "ego", "camera2": "front", "camera3": "wrist_mirror"},
        lambda message: print("[DAGGER] policy image-key rename map: " + message),
    )


def _compute_policy_action_7(
    policy, preprocessor, postprocessor,
    obs, env, qmin_8, qmax_8, device, task_prompt: str,
    policy_format: str = "joint",
    fk_solver=None,
    ee_ik_solver=None,
) -> torch.Tensor:
    if policy_format == "ee":
        if fk_solver is None or ee_ik_solver is None:
            raise RuntimeError(
                "policy_format='ee' requires fk_solver and ee_ik_solver."
            )
        batch = extract_policy_obs_ee(
            obs, task_prompt, qmin_8, qmax_8, device, fk_solver=fk_solver, env=env,
        )
    else:
        batch = extract_policy_obs(obs, task_prompt, qmin_8, qmax_8, device, env=env)
    _adapt_policy_image_keys(batch, obs, policy)
    processed = preprocessor(batch)
    action = policy.select_action(processed)
    result = postprocessor(action)

    action_7 = result.get("action", result.get("actions")) if isinstance(result, dict) else result
    if isinstance(action_7, torch.Tensor):
        action_7 = action_7.detach().to(device=device, dtype=torch.float32)
    else:
        action_7 = torch.as_tensor(action_7, device=device, dtype=torch.float32)

    action_7 = action_7.squeeze()

    if policy_format == "ee":
        # Policy emitted EE-pose action: solve IK using current joints as seed,
        # return joint-space leader-normalized 7-DOF action that the existing
        # leader→sim mapping expects.
        # PiperEEIK.solve takes (target_pos, target_rpy, q_seed) and returns
        # (q_urdf_6, info); see eval_policy.ee_action_to_sim.
        import numpy as np
        from piper_harvest_lab.policy_obs import urdf_rad_to_leader_6
        q_urdf_seed = current_q_urdf_6(obs, qmin_8, qmax_8, device)
        ee_action_np = action_7.detach().cpu().numpy().reshape(-1)
        target_pos = ee_action_np[:3].astype(np.float64)
        target_rpy = ee_action_np[3:6].astype(np.float64)
        gripper_norm = float(ee_action_np[6])
        q_urdf_new, _ik_info = ee_ik_solver.solve(target_pos, target_rpy, q_urdf_seed)
        leader_6 = urdf_rad_to_leader_6(q_urdf_new)
        leader_7 = torch.zeros(7, device=device, dtype=torch.float32)
        leader_7[:6] = torch.from_numpy(leader_6).to(device=device, dtype=torch.float32)
        leader_7[6] = np.clip(gripper_norm, 0.0, 100.0)
        action_7 = leader_7

    return _sanitize_leader_action_7(action_7, device)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _seed_all(seed: int) -> None:
    """Re-seed RNGs so a replayed scene reproduces the harvested appearance."""
    import random as _random
    s = int(seed) & 0xFFFFFFFF
    _random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _apply_scene(env, scene, actions, aux_cam_preset, settle_steps: int = 40):
    """Place the exact apples from a hedge scene JSON, then home + settle.

    Mirrors eval_policy.setup_episode_hedge so a DAgger replay reproduces the
    same layout (and lighting, via appearance_seed) the eval harvested as a
    failure. The robot is returned to the canonical dagger home and the apples
    are allowed to settle on their D6 stems before control resumes.
    """
    seed = scene.get("appearance_seed")
    if isinstance(seed, int):
        _seed_all(seed)
    env.reset()
    apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")

    apple_names = list(scene.get("apple_names", []))
    pose_ranges = [dict(pr) for pr in scene.get("pose_ranges", [])]
    for pr in pose_ranges:
        for axis in ("x", "y", "z"):
            if axis in pr and isinstance(pr[axis], list):
                pr[axis] = tuple(pr[axis])

    env_ids = torch.tensor([0], device=env.unwrapped.device, dtype=torch.int64)
    apple_env_base.reset_apple_stems_d6(
        env.unwrapped, env_ids,
        apple_names=apple_names, pose_ranges=pose_ranges, randomize=False,
    )
    apple_env_v2._hide_scene_apples_v2(env.unwrapped, env_ids, set(apple_names))

    object_appearance = scene.get("object_appearance", {})
    if isinstance(object_appearance, dict):
        for name in apple_names:
            spec = object_appearance.get(name)
            prim_name = name.replace("apple", "Apple")
            try:
                apple_env_base._apply_apple_visual_spec(
                    f"/World/envs/env_0/{prim_name}", spec,
                )
            except Exception as exc:
                print(f"[WARN] visual spec for {name} failed: {exc!r}")

    # Home the robot and let the apples settle on their stems.
    return _reset_robot_only(env, actions, settle_steps=settle_steps)


def _setup_rtc_engine(policy, preprocessor, postprocessor, policy_format, record_fps):
    """Create + start the QP-RTC engine for live DAgger inference.

    No simulated-delay / block-until-queue logic (that is eval-only sim-time
    emulation): the engine runs at wall-clock and starvation is handled by
    holding the last/current pose.
    """
    input_space = "ee" if policy_format == "ee" else "joint"
    engine, _ = _engine_setup(
        policy, preprocessor, postprocessor,
        use_qp=True,
        execution_horizon=int(args_cli.rtc_execution_horizon),
        queue_threshold=int(args_cli.rtc_queue_threshold),
        prefix_attention_schedule=args_cli.rtc_prefix_attention_schedule,
        max_guidance_weight=float(args_cli.rtc_max_guidance_weight),
        qp_v_max_deg_s=float(args_cli.qp_v_max_deg_s),
        qp_lambda_a=float(args_cli.qp_lambda_a),
        qp_lambda_j=float(args_cli.qp_lambda_j),
        qp_action_unit=args_cli.qp_action_unit,
        qp_rate_hz=float(args_cli.qp_rate_hz),
        qp_strict_anchor=bool(args_cli.qp_strict_anchor),
        fps=float(record_fps),
        task_prompt=args_cli.instruction,
        device=str(args_cli.device),
        dump_dir=None,
        image_keys=("ego", "front"),
        img_hw=(256, 256),
        input_action_space=input_space,
        simulated_delay_ticks=None,
        target_chunk_size=int(args_cli.rtc_chunk_size),
        runtime_blend_steps=int(args_cli.rtc_runtime_blend_steps),
    )
    return engine


def _rtc_obs(engine, obs, env, qmin_8, qmax_8, device, task_prompt, policy_format, fk_solver):
    """Build the raw obs the engine consumes + re-stamp the task per scene."""
    try:
        tau = get_gripper_contact_tau(env)
    except Exception:
        tau = 0.0
    o = _engine_obs(
        obs, qmin_8, qmax_8, device, contact_tau=float(tau),
        input_action_space=("ee" if policy_format == "ee" else "joint"),
        fk_solver=fk_solver if policy_format == "ee" else None,
    )
    if getattr(engine, "_task", None) != task_prompt:
        engine._task = task_prompt
    return o


def _reset_rtc_engine(engine, obs, env, qmin_8, qmax_8, device, task_prompt, policy_format, fk_solver):
    """Clear in-flight chunks and re-prime the engine at an episode boundary."""
    engine.pause()
    engine.reset()
    if hasattr(engine, "clear_last_commanded"):
        engine.clear_last_commanded()
    fresh = _rtc_obs(engine, obs, env, qmin_8, qmax_8, device, task_prompt, policy_format, fk_solver)
    engine.notify_observation(fresh)
    engine.resume()


def _pause_inference(rtc_engine, policy, preprocessor, postprocessor):
    """Quiesce policy inference at an episode/scene/mode boundary.

    With the RTC engine on, its background inference thread must not be left
    running while the main thread touches the shared policy/processor objects
    (race -> engine.failed / corrupt state). Pause it instead; the next
    policy-mode entry re-primes it via _reset_rtc_engine. With the engine off,
    reset the policy.
    """
    if rtc_engine is not None:
        try:
            rtc_engine.pause()
        except Exception:
            pass
    else:
        _reset_policy_state(policy, preprocessor, postprocessor)


def _rtc_action_7(engine, obs, env, qmin_8, qmax_8, device, task_prompt,
                  policy_format, fk_solver, last_7):
    """One RTC step. Returns (action_7 leader-pct tensor, new_last_7).

    On starvation/failure, holds the last commanded action or, if none yet,
    the current pose (so the robot stays put rather than jumping).
    """
    def _hold():
        if last_7 is not None:
            return last_7, last_7
        cur = inverse_map_sim_to_leader(obs["policy"][0], qmin_8, qmax_8, device)
        cur = cur.to(device=device, dtype=torch.float32)
        return cur, last_7
    if getattr(engine, "failed", False):
        print("[WARN][RTC] engine failed; holding pose", flush=True)
        return _hold()
    o = _rtc_obs(engine, obs, env, qmin_8, qmax_8, device, task_prompt, policy_format, fk_solver)
    action, _did = _engine_step(engine, o, last_action_7=last_7, hold_last=True)
    if action is None:
        return _hold()
    action = action.detach().to(device=device, dtype=torch.float32)
    return action, action


def _exit(exit_code: int) -> None:
    """End the process with `exit_code`, whatever Isaac's shutdown does.

    `simulation_app.close()` ends in Kit's `shutdown_and_release_framework()`,
    which tears the process down from C++ and never returns to Python. Flush
    first, skip Kit shutdown on the error path and set the status explicitly.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


def main():
    """Run --checkpoint under the arm, recording DAgger episodes with manual takeover.

    Connects the leader on --leader_port, loads the policy (optionally via
    QP-RTC, --use_qp_rtc), then loops on S/TAB/C/R/Q: S starts policy-driven
    recording or saves the episode, TAB cycles policy -> leader alignment ->
    manual teleop -> policy, C discards the episode and resets the robot in
    place, R samples a new scene (or advances --scenes_file's hedge_v2
    scenes), Q quits. Each frame pairs the pre-step observation with the
    executed action and, under --include_dagger_metadata, the proposed
    policy action and an intervention flag, into --output_dir.
    """
    task_info = resolve_task(args_cli.scene)
    task_id = task_info["gym_id"]
    aux_cam_preset = "scout_base_right" if args_cli.aux_cam == "right" else None
    policy_format = _detect_policy_format(args_cli.checkpoint, args_cli.policy_format)
    dataset_format = policy_format if args_cli.dataset_format == "auto" else args_cli.dataset_format

    # Wire the requested apple-count range into the env's reset randomization.
    # Bounds not passed on the CLI keep the scene preset defaults. Ignored in
    # --scenes_file replay mode (the JSON pins the exact apples).
    if args_cli.min_apples is not None:
        apple_env_base.RANDOM_CONFIG.num_apples_min = int(args_cli.min_apples)
    if args_cli.max_apples is not None:
        apple_env_base.RANDOM_CONFIG.num_apples_max = int(args_cli.max_apples)
    if (apple_env_base.RANDOM_CONFIG.num_apples_min
            > apple_env_base.RANDOM_CONFIG.num_apples_max):
        print(
            f"[ERROR] min_apples ({apple_env_base.RANDOM_CONFIG.num_apples_min}) > "
            f"max_apples ({apple_env_base.RANDOM_CONFIG.num_apples_max}) after "
            "applying scene defaults"
        )
        _exit(2)

    # Env
    env_cfg = parse_env_cfg(
        task_id,
        device=args_cli.device,
        num_envs=None,
        use_fabric=not args_cli.disable_fabric,
    )
    _configure_env_step_rate(env_cfg, args_cli.record_fps)
    configure_recording_camera_sensors(env_cfg, args_cli.record_fps)
    env = gym.make(task_id, cfg=env_cfg)
    device = env.unwrapped.device

    obs, _ = env.reset()
    apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")
    qmin_8, qmax_8 = read_sim_joint_limits_logical(env)

    # --- Optional scene-replay mode (--scenes_file) -----------------------
    # When set we replay the exact scenes from a JSON (e.g. eval_policy's
    # failed_scenes.json) instead of sampling random ones. current_instruction
    # / scene_index_label track the active scene; they default to the CLI args
    # so the non-replay path is byte-for-byte unchanged.
    current_instruction = args_cli.instruction
    scene_index_label = 0
    replay_scenes = None
    scene_cursor = 0
    if args_cli.scenes_file:
        replay_scenes = []
        for sf in args_cli.scenes_file:
            scs, _meta = load_scenes_json(sf)
            replay_scenes.extend(scs)
        if not replay_scenes:
            print(f"[ERROR] --scenes_file produced 0 scenes: {args_cli.scenes_file}")
            env.close(); _exit(2)
        kinds = sorted({str(s.get("scene", "hedge_v2")) for s in replay_scenes})
        if kinds != ["hedge_v2"]:
            print(f"[ERROR] --scenes_file replay supports only 'hedge_v2' scenes; found {kinds}.")
            env.close(); _exit(2)
        if args_cli.scene != "hedge_v2":
            print(f"[ERROR] --scenes_file replay requires --scene hedge_v2 (got {args_cli.scene!r}).")
            env.close(); _exit(2)
        print(f"[INFO] Replay mode: {len(replay_scenes)} scene(s) from {args_cli.scenes_file}")

    cameras = get_cameras_cfg(env)
    # Dataset cameras keep the native Isaac names (ego/front/wrist_mirror);
    # the mapping is dataset-key -> simulation-key.
    record_cameras = dict(cameras)
    record_camera_sources = {name: name for name in cameras.keys()}

    # FK is needed by EE policy observations and/or EE dataset serialization.
    fk_solver = None
    if policy_format == "ee" or dataset_format == "ee":
        fk_solver = PiperFK()

    # IK converts EE policy actions back to joint targets for the simulator.
    # It uses the same defaults as
    # eval_policy.py: free yaw on j6, soft joint-jump cap, null-space bias.
    ee_ik_solver = None
    if policy_format == "ee":
        ee_ik_solver = PiperEEIK(
            free_yaw=True,
            null_space_weight=0.1,
            max_joint_step=0.3,
            max_iters=50,
        )
        print(
            "[INFO] PiperEEIK ready (free_yaw=True, "
            "null_space_weight=0.1, max_joint_step=0.300 rad, max_iters=50)"
        )

    # Leader arm
    leader_robot, _leader_cfg, leader_profile = connect_leader(
        args_cli.leader_port, args_cli.leader_type,
    )
    if leader_profile.pinned_joint is not None:
        print(
            f"[INFO] Leader {leader_profile.name}: Piper "
            f"{leader_profile.pinned_joint} pinned; alignment ignores it."
        )

    # Policy
    print(f"[INFO] Loading policy from: {args_cli.checkpoint}")
    policy, preprocessor, postprocessor, policy_config = load_policy(
        args_cli.checkpoint, device=args_cli.device,
    )
    policy_label = str(policy_config.type) if policy_config is not None else "policy"

    # Optional QP-RTC engine: drives policy inference (smoothed) in policy mode.
    rtc_engine = None
    if args_cli.use_qp_rtc:
        if not _QP_RTC_AVAILABLE:
            print(f"[ERROR] --use_qp_rtc requested but qp_rtc import failed: "
                  f"{_qp_import_error!r}")
            env.close()
            _exit(1)
        print(
            f"[INFO] QP-RTC engine ON (input={policy_format}, "
            f"exec_horizon={args_cli.rtc_execution_horizon}, "
            f"queue_threshold={args_cli.rtc_queue_threshold}, "
            f"rate_hz={args_cli.qp_rate_hz}, fps={args_cli.record_fps})"
        )
        rtc_engine = _setup_rtc_engine(
            policy, preprocessor, postprocessor, policy_format, args_cli.record_fps,
        )
        print(f"[INFO] QP-RTC engine ready: ready={rtc_engine.ready} "
              f"failed={rtc_engine.failed}")

    # Recorder
    # Optional HIL compatibility metadata. Standard collection omits these columns so
    # the state/action/image schema matches the local Piper datasets.
    hil_extra_features = {
        "intervention_flag": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["flag"],
        },
        "a_base_proposed": {
            "dtype": "float32",
            "shape": (7,),
            "names": [
                "joint1", "joint2", "joint3",
                "joint4", "joint5", "joint6", "gripper",
            ],
        },
        "scene_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["scene"],
        },
    } if args_cli.include_dagger_metadata else {}
    ee_state_names = [
        "ee.x", "ee.y", "ee.z",
        "ee.roll", "ee.pitch", "ee.yaw",
        "gripper.pos", "gripper.tau",
    ]
    ee_action_names = [
        "ee.x", "ee.y", "ee.z",
        "ee.roll", "ee.pitch", "ee.yaw",
        "gripper.pos",
    ]
    recorder = LeRobotRecorder(
        dataset_root=args_cli.output_dir,
        fps=args_cli.record_fps,
        device=device,
        cameras=record_cameras,
        include_ee_pose=False,
        extra_features=hil_extra_features,
        observation_names=ee_state_names if dataset_format == "ee" else None,
        action_names=ee_action_names if dataset_format == "ee" else None,
        gripper_open_travel_mm=(2000.0 * env_cfg.gripper_normalization_open_m
                                if hasattr(env_cfg, "gripper_normalization_open_m") else None),
        # Write the natural-language instruction into the dataset `task` field
        # (matches record_dataset + the training data). Without this the
        # recorder default 'apple_picking_teleop' would mismatch the prompt the
        # policy was trained/evaluated with -> task-mismatch on fine-tune.
        task_name=args_cli.instruction,
    )
    try:
        recorder.init_dataset(resume=args_cli.resume)
    except (FileExistsError, RuntimeError) as e:
        print(f"[ERROR] {e}")
        env.close()
        _exit(1)

    # State
    keyboard = DaggerKeyboard()
    actions = torch.zeros(env.action_space.shape, device=device, dtype=torch.float32)

    episode_active = False
    current_mode = "idle"  # "idle", "policy", "align", "manual"
    policy_needs_reset = True
    alignment_target_7 = None
    alignment_hold_logical_8 = None
    alignment_steps = 0
    throughput_window_start_s = None
    throughput_window_steps = 0
    last_engine_action_7 = None  # QP-RTC hold-fallback, reset per episode
    exit_reason = None

    print("\n" + "=" * 60)
    print(" DAGGER COLLECT")
    print("   S     Start policy + recording / Save episode")
    print("   TAB   Policy -> align leader -> teleop -> policy")
    print("   C     Discard episode and reset robot only")
    print("   R     New environment/scene (only while idle)")
    print("   Q     Quit (saves an active episode)")
    print(f" Scene:       {args_cli.scene}")
    if replay_scenes is not None:
        print(f" Replay:      {len(replay_scenes)} harvested scene(s): R advances, S retries the same one")
    print(f" Policy:      {policy_label}")
    print(f" Policy fmt:  {policy_format}")
    print(f" Dataset fmt: {dataset_format}")
    print(f" Cameras:     {', '.join(record_cameras.keys())}")
    print(f" Checkpoint:  {args_cli.checkpoint}")
    print(f" Output:      {args_cli.output_dir}")
    print(f" Record FPS:  {args_cli.record_fps}Hz")
    print("=" * 60 + "\n")

    def _close_episode(save: bool, reset_robot: bool = True):
        nonlocal episode_active, current_mode, policy_needs_reset
        nonlocal alignment_target_7, alignment_hold_logical_8, obs
        nonlocal throughput_window_start_s, throughput_window_steps
        if save:
            if recorder.current_frame > 0:
                recorder.save_episode()
                print("[INFO] Episode saved.")
            else:
                recorder.cancel_episode()
                print("[INFO] Empty episode, nothing to save.")
        else:
            recorder.cancel_episode()
            print("[INFO] Episode cancelled.")
        episode_active = False
        current_mode = "idle"
        alignment_target_7 = None
        alignment_hold_logical_8 = None
        _leader_disable_torque(leader_robot)
        policy_needs_reset = True
        _pause_inference(rtc_engine, policy, preprocessor, postprocessor)
        throughput_window_start_s = None
        throughput_window_steps = 0
        if reset_robot:
            if replay_scenes is not None:
                # Re-apply the active scene so the next attempt starts from the
                # exact same layout we are harvesting DAgger data on (apples may
                # have moved/landed during the attempt). R moves to the next one.
                obs = _apply_scene(
                    env, replay_scenes[scene_cursor], actions, aux_cam_preset,
                )
            else:
                obs = _reset_robot_only(
                    env, actions, settle_steps=args_cli.robot_reset_settle_steps,
                )

    # In replay mode, place the first harvested scene before the loop starts.
    if replay_scenes is not None:
        scene = replay_scenes[0]
        current_instruction = scene.get("instruction") or args_cli.instruction
        scene_index_label = int(scene.get("source_scene_index", 0))
        obs = _apply_scene(env, scene, actions, aux_cam_preset)
        qmin_8, qmax_8 = read_sim_joint_limits_logical(env)
        print(
            f"[INFO] Replay scene 1/{len(replay_scenes)} "
            f"(source_idx={scene_index_label}, "
            f"apples={len(scene.get('apple_names', []))}, "
            f"targets={len(scene.get('target_names', []))}) :: {current_instruction!r}"
        )

    try:
        while simulation_app.is_running():
            if keyboard.quit:
                exit_reason = "quit_key"
                if episode_active:
                    _close_episode(save=True, reset_robot=False)
                break

            if keyboard.consume("new_scene"):
                if episode_active:
                    print("[INFO] New scene ignored: save with S or discard with C first.")
                elif replay_scenes is not None:
                    scene_cursor = (scene_cursor + 1) % len(replay_scenes)
                    if scene_cursor == 0:
                        print("[INFO] Replay wrapped back to the first scene.")
                    scene = replay_scenes[scene_cursor]
                    current_instruction = scene.get("instruction") or args_cli.instruction
                    scene_index_label = int(scene.get("source_scene_index", scene_cursor))
                    obs = _apply_scene(env, scene, actions, aux_cam_preset)
                    qmin_8, qmax_8 = read_sim_joint_limits_logical(env)
                    _leader_disable_torque(leader_robot)
                    _pause_inference(rtc_engine, policy, preprocessor, postprocessor)
                    policy_needs_reset = True
                    throughput_window_start_s = None
                    throughput_window_steps = 0
                    print(
                        f"[INFO] Replay scene {scene_cursor + 1}/{len(replay_scenes)} "
                        f"(source_idx={scene_index_label}, "
                        f"apples={len(scene.get('apple_names', []))}, "
                        f"targets={len(scene.get('target_names', []))}) :: {current_instruction!r}"
                    )
                    continue
                else:
                    obs, _ = env.reset()
                    apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")
                    qmin_8, qmax_8 = read_sim_joint_limits_logical(env)
                    _leader_disable_torque(leader_robot)
                    _pause_inference(rtc_engine, policy, preprocessor, postprocessor)
                    policy_needs_reset = True
                    throughput_window_start_s = None
                    throughput_window_steps = 0
                    print("[INFO] New environment sampled.")
                    continue

            if keyboard.consume("cancel_episode"):
                if episode_active:
                    _close_episode(save=False)
                else:
                    print("[INFO] No active episode to cancel.")

            if keyboard.consume("start_stop_episode"):
                if not episode_active:
                    episode_active = True
                    current_mode = "policy"
                    policy_needs_reset = True
                    throughput_window_start_s = time.perf_counter()
                    throughput_window_steps = 0
                    _leader_disable_torque(leader_robot)
                    print("[INFO] Episode started: policy inference and recording active.")
                else:
                    _close_episode(save=True)

            if keyboard.consume("toggle_control"):
                if not episode_active:
                    print("[INFO] TAB ignored: press S to start an episode.")
                elif current_mode == "policy":
                    alignment_hold_logical_8 = obs["policy"][0].detach().clone()
                    alignment_target_7 = inverse_map_sim_to_leader(
                        alignment_hold_logical_8, qmin_8, qmax_8, device,
                    )
                    # Write the goal before torque-on to avoid snapping toward
                    # a stale servo register.
                    _leader_send_position(leader_robot, alignment_target_7, leader_profile)
                    _leader_enable_torque(leader_robot)
                    _leader_send_position(leader_robot, alignment_target_7, leader_profile)
                    current_mode = "align"
                    alignment_steps = 0
                    policy_needs_reset = True
                    # Pause the RTC engine while leaving policy mode so its
                    # inference thread stops competing with the teleop loop and
                    # isn't mid-flight when the next policy entry re-primes it.
                    if rtc_engine is not None:
                        try:
                            rtc_engine.pause()
                        except Exception:
                            pass
                    print(
                        "[INFO] Policy paused. Leader aligning to the simulated pose; "
                        "press TAB again when aligned."
                    )
                elif current_mode == "align":
                    leader_now_7 = _read_leader_7(
                        leader_robot, device, leader_profile, qmin_8, qmax_8,
                    )
                    # 6dof: the pinned j4 slot is excluded from the comparison.
                    max_error = _leader_alignment_error(
                        leader_now_7, alignment_target_7, leader_profile,
                    )
                    if max_error > float(args_cli.leader_align_tolerance):
                        print(
                            f"[INFO] Leader still aligning: max error={max_error:.2f}, "
                            f"required <= {args_cli.leader_align_tolerance:.2f}."
                        )
                    else:
                        _leader_disable_torque(leader_robot)
                        current_mode = "manual"
                        throughput_window_start_s = time.perf_counter()
                        throughput_window_steps = 0
                        print(
                            f"[INFO] Manual teleop active (alignment error={max_error:.2f})."
                        )
                elif current_mode == "manual":
                    current_mode = "policy"
                    _leader_disable_torque(leader_robot)
                    policy_needs_reset = True
                    alignment_target_7 = None
                    alignment_hold_logical_8 = None
                    throughput_window_start_s = time.perf_counter()
                    throughput_window_steps = 0
                    print("[INFO] Policy inference resumed; leader motors disabled.")

            with torch.no_grad():
                if episode_active:
                    if current_mode == "policy":
                        if policy_needs_reset:
                            if rtc_engine is not None:
                                _reset_rtc_engine(
                                    rtc_engine, obs, env, qmin_8, qmax_8, device,
                                    current_instruction, policy_format, fk_solver,
                                )
                                last_engine_action_7 = None
                            else:
                                _reset_policy_state(policy, preprocessor, postprocessor)
                            policy_needs_reset = False
                        if rtc_engine is not None:
                            policy_action_7, last_engine_action_7 = _rtc_action_7(
                                rtc_engine, obs, env, qmin_8, qmax_8, device,
                                current_instruction, policy_format, fk_solver,
                                last_engine_action_7,
                            )
                        else:
                            policy_action_7 = _compute_policy_action_7(
                                policy, preprocessor, postprocessor,
                                obs, env, qmin_8, qmax_8, device,
                                current_instruction,
                                policy_format=policy_format,
                                fk_solver=fk_solver,
                                ee_ik_solver=ee_ik_solver,
                            )
                        executed_action_7 = policy_action_7
                        control_source = "policy"
                    elif current_mode == "manual":
                        policy_action_7 = torch.zeros(
                            7, device=device, dtype=torch.float32,
                        )
                        executed_action_7 = _read_leader_7(
                            leader_robot, device, leader_profile, qmin_8, qmax_8,
                        )
                        control_source = "leader"
                    else:
                        actions[0] = reorder_logical_to_action(
                            alignment_hold_logical_8, device,
                        )
                        obs, _, _, _, _ = env.step(actions)
                        _leader_send_position(leader_robot, alignment_target_7, leader_profile)
                        alignment_steps += 1
                        if alignment_steps % max(1, args_cli.record_fps) == 0:
                            try:
                                leader_now_7 = _read_leader_7(
                                    leader_robot, device, leader_profile, qmin_8, qmax_8,
                                )
                                max_error = _leader_alignment_error(
                                    leader_now_7, alignment_target_7, leader_profile,
                                )
                                print(
                                    f"[INFO] Leader alignment max error={max_error:.2f}",
                                    flush=True,
                                )
                            except Exception:
                                pass
                        continue

                    # Drive sim
                    sim_logical_8 = map_leader_to_sim_logical(
                        executed_action_7, qmin_8, qmax_8, device,
                    )
                    sim_action_8 = reorder_logical_to_action(sim_logical_8, device)
                    actions[0] = sim_action_8

                    # Canonical (o_t, a_t) pairing: snapshot the observation the
                    # action was generated from (pre-step o_t) before env.step.
                    # Clone, since Isaac reuses the obs buffers in-place. Matches
                    # the LeRobot record loop and record_dataset.py. Recording the
                    # post-step observation instead would shift the pair one
                    # control step toward the realised state.
                    rec_obs_pre = {
                        "policy": obs["policy"].clone(),
                        "visual": {k: v.clone() for k, v in obs["visual"].items()},
                    }
                    rec_tau_pre = get_gripper_contact_tau(env)

                    obs, _, _, _, _ = env.step(actions)

                    # QP-RTC parity with eval: feed the just-committed action
                    # back as the engine's last-commanded anchor (QP velocity cap
                    # / EE IK seed). No-op for leader/manual frames.
                    if (control_source == "policy" and rtc_engine is not None
                            and hasattr(rtc_engine, "notify_last_commanded_action")):
                        rtc_engine.notify_last_commanded_action(executed_action_7)

                    # The environment was configured so each control step is
                    # exactly 1 / record_fps simulation seconds. Record every
                    # active control step: wall-clock rendering/inference may
                    # be slower than real time, but the resulting trajectory
                    # and video timeline remain exactly record_fps.
                    frame_time_s = time.perf_counter()
                    obs_state, dataset_action = _build_record_sample(
                        rec_obs_pre, env, executed_action_7,
                        qmin_8, qmax_8, device,
                        dataset_format, fk_solver,
                        contact_tau=rec_tau_pre,
                    )
                    visual_buffers = {
                        dataset_cam: rec_obs_pre["visual"][f"camera_{sim_cam}"][0]
                        for dataset_cam, sim_cam in record_camera_sources.items()
                    }
                    extra_values = None
                    if args_cli.include_dagger_metadata:
                        extra_values = {
                            "intervention_flag": (
                                1 if control_source == "leader" else 0
                            ),
                            "a_base_proposed": policy_action_7,
                            "scene_index": scene_index_label,
                        }
                    recorder.push_frame(
                        dataset_action, obs_state, visual_buffers,
                        timestamp_s=(
                            float(recorder.current_frame)
                            / float(args_cli.record_fps)
                        ),
                        extra_values=extra_values,
                    )

                    throughput_window_steps += 1
                    if throughput_window_start_s is None:
                        throughput_window_start_s = frame_time_s
                    elapsed_s = frame_time_s - throughput_window_start_s
                    if elapsed_s >= 5.0:
                        wall_hz = throughput_window_steps / elapsed_s
                        if wall_hz < float(args_cli.record_fps) * 0.95:
                            print(
                                f"[INFO][DAGGER] Dataset timeline is "
                                f"{args_cli.record_fps} FPS; execution throughput is "
                                f"{wall_hz:.2f} steps/s (slower than real time).",
                                flush=True,
                            )
                        throughput_window_start_s = frame_time_s
                        throughput_window_steps = 0
                else:
                    # Idle holds the robot at its current pose. The leader stays
                    # torque-free until an explicit alignment transition.
                    actions[0] = reorder_logical_to_action(
                        obs["policy"][0].to(device=device, dtype=torch.float32),
                        device,
                    )
                    obs, _, _, _, _ = env.step(actions)

        if exit_reason is None and not simulation_app.is_running():
            exit_reason = "simulation_app_closed"

    except KeyboardInterrupt:
        exit_reason = "keyboard_interrupt"
        if episode_active:
            recorder.cancel_episode()

    finally:
        keyboard.cleanup()
        if rtc_engine is not None:
            try:
                rtc_engine.stop()
            except Exception:
                pass
        if leader_robot is not None:
            _leader_disable_torque(leader_robot)
            try:
                leader_robot.disconnect()
            except Exception:
                pass
        if policy is not None:
            release_policy_resources(policy, preprocessor, postprocessor)
        recorder.finalize()
        env.close()
        # Before the shutdown, not after: simulation_app.close() never returns.
        if exit_reason:
            msg = {
                "quit_key": "Q pressed",
                "keyboard_interrupt": "Ctrl+C",
                "simulation_app_closed": "Isaac Sim closed",
            }.get(exit_reason, exit_reason)
            print(f"[INFO] Exit reason: {msg}")
        sys.stdout.flush()
        simulation_app.close()


if __name__ == "__main__":
    main()
