#!/usr/bin/env python3
"""
Record teleoperation demonstrations with SO-101 leader arm.

Drives the Piper sim via leader-arm mapping, records state/action/images
to a LeRobot dataset on disk.

Usage:
    python scripts/record_dataset.py --output_dir datasets/my_dataset --scene hedge_v2
    python scripts/record_dataset.py --output_dir datasets/my_dataset --resume
    python scripts/record_dataset.py --output_dir datasets/my_dataset --scene hedge_v1 --aux_cam right
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

# Side-effect-free import (stdlib only): safe before AppLauncher, and needed by the
# argument validation below, which runs before the app is launched.
from piper_harvest_lab.recording_setup import (
    configure_recording_camera_sensors,
    connect_leader,
    get_cameras_cfg,
    validate_dataset_output,
    validate_recording_cli,
)
from piper_harvest_lab.distractors import (
    apply_assigned_visuals,
    assign_appearances,
    instruction_for_target_colors,
)

# --help handling: see piper_harvest_lab.app_launcher_args (safe before AppLauncher).
from piper_harvest_lab.app_launcher_args import add_app_launcher_args

# Side-effect-free registry import: safe before AppLauncher.
from piper_harvest_lab.task_presets import TASK_PRESETS


# ---------------------------------------------------------------------------
# Argparse (must be before AppLauncher)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Record teleop demonstrations to a LeRobot dataset.",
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
    "--scene", type=str, default="hedge_v2",
    choices=sorted(TASK_PRESETS),
    help="Environment variant (task preset).",
)
parser.add_argument(
    "--apple_colors", type=str, nargs="*", default=["red"],
    help="Target apple colors. Pass the flag with no values for distractor-only scenes.",
)
parser.add_argument(
    "--distractor_colors", type=str, nargs="*", default=None,
    help="Apple colors present in the scene but NOT to be picked. Recorded episodes "
         "keep them as visual distractors; at least one apple always stays a target.")
parser.add_argument(
    "--distractor_objects", type=str, nargs="*", default=None,
    help="Non-apple distractor objects (lemon, orange, kiwi, onion) mounted as a visual "
         "override on some apples. Resolved from the NVIDIA Omniverse content servers, "
         "so the first run with this flag needs internet.")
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
    "--instruction", type=str, default=None,
    help="Task instruction text. Default is derived from --apple_colors.",
)
parser.add_argument(
    "--record_fps", type=int, default=25,
    help="Target recording FPS.",
)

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
         "roll) is NOT controlled and stays pinned at a fixed angle. The "
         "recorded state/action schema is byte-identical for both.",
)
add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Cheap input validation before the (slow) Isaac launch.
for _problem in validate_recording_cli(
    min_apples=args_cli.min_apples, max_apples=args_cli.max_apples,
    apple_colors=args_cli.apple_colors,
    distractor_colors=args_cli.distractor_colors,
    distractor_objects=args_cli.distractor_objects,
    leader_port=args_cli.leader_port,
    record_fps=args_cli.record_fps,
):
    parser.error(_problem)
if args_cli.instruction is None:
    args_cli.instruction = instruction_for_target_colors(args_cli.apple_colors)
try:
    validate_dataset_output(args_cli.output_dir, resume=bool(args_cli.resume))
except RuntimeError as exc:
    parser.error(str(exc))

from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime  # noqa: E402
try:
    guard_lerobot_runtime()
except RuntimeError as exc:
    parser.error(str(exc))

args_cli.enable_cameras = True

# ---------------------------------------------------------------------------
# Launch Isaac Lab
# ---------------------------------------------------------------------------
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import piper_harvest_lab.tasks  # noqa: F401
# Monkey-patch lerobot's video encoder before LeRobotRecorder imports
# LeRobotDataset.create / save_episode. Swaps libsvtav1+g=2 (slow, archival)
# for h264+g=12 (~5–10× faster per-episode encoding).
import piper_harvest_lab.lerobot_fast_encode  # noqa: F401
from piper_harvest_lab.keyboard import KeyboardControl
from piper_harvest_lab.keyboard_stdin import StdinKeyboardControl
from piper_harvest_lab.camera_presets import apply_front_camera_preset
from piper_harvest_lab.lerobot_recorder import LeRobotRecorder
from piper_harvest_lab.task_presets import resolve_task
from piper_harvest_lab.joint_mapping import (
    ARM_SIGNS,
    read_sim_joint_limits_logical,
    map_leader_to_sim_logical,
    inverse_map_sim_to_leader,
    reorder_logical_to_action,
)
from piper_harvest_lab.contact_force import (
    CONTACT_BOTH_MIN_N,
    TAU_WARNING_THRESHOLD,
    map_contact_force_to_tau,
    get_gripper_contact_forces,
)
from piper_harvest_lab.fps_monitor import RecordingFpsMonitor
from piper_harvest_lab.leader_hardware import (
    disable_torque,
    read_leader_raw_7,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_env_cfg as apple_env_base,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v1_env_cfg as v1_cfg,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v2_env_cfg as v2_cfg,
)

RESET_HOLD_STEPS = 6

def _die(rc: int):
    """Terminate with a real exit code.

    ``SimulationApp.close()`` ends in Kit's ``shutdown_and_release_framework()``,
    which tears the framework down natively and never returns to Python, so any
    ``sys.exit`` / ``print`` placed after it is dead code and the shell sees 0 --
    exactly how a broken recording session ships unnoticed. Same helper as
    ``scripts/collect/auto_collect_curobo._die`` and the tail of
    ``scripts/scene_picker.py``: flush our own output first, then leave. Isaac's
    teardown is skipped on the failure path only; the process is ending anyway.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(rc))


# ---------------------------------------------------------------------------
# Apple count
# ---------------------------------------------------------------------------
# How many apple slots each scene kind actually owns. A request bigger than this
# cannot be honored, so it is clamped *and* reported, never dropped.
APPLE_SLOTS = {
    "hedge_v1": len(apple_env_base.RED_APPLE_NAMES),
    "hedge_v2": len(v2_cfg.V2_APPLE_NAMES),
}

# --min_apples / --max_apples default to None: passing either one is what makes
# the range explicit, and then it is enforced on whichever scene --scene picked.
APPLE_COUNT_EXPLICIT = (
    args_cli.min_apples is not None or args_cli.max_apples is not None
)


def _resolve_apple_count_request() -> tuple[int, int, str]:
    """Clamp the requested apple count to the scene's slots; describe the result.

    Returns ``(lo, hi, summary)``. A bound left off the CLI keeps the scene
    preset default (``RANDOM_CONFIG.num_apples_min/max``); a request the scene
    cannot satisfy is clamped *and reported*, never silently dropped.
    """
    rc = apple_env_base.RANDOM_CONFIG
    lo = int(args_cli.min_apples) if args_cli.min_apples is not None else int(rc.num_apples_min)
    hi = int(args_cli.max_apples) if args_cli.max_apples is not None else int(rc.num_apples_max)
    slots = APPLE_SLOTS.get(args_cli.scene)
    if not APPLE_COUNT_EXPLICIT:
        return lo, hi, (f"{args_cli.scene}'s own sampling "
                        "(pass --min_apples/--max_apples to constrain it)")
    if slots is None:
        print(f"[WARN] scene '{args_cli.scene}' is not in the apple-slot table, so its "
              "apple count cannot be constrained here; it will use its own sampling.")
        return lo, hi, f"{lo}-{hi} REQUESTED, NOT ENFORCED"
    if hi > slots:
        print(f"[WARN] {args_cli.scene} has {slots} apple slots; clamping the "
              f"requested [{lo}, {hi}] -> [{min(lo, slots)}, {slots}]")
        lo, hi = min(lo, slots), slots
    return lo, hi, f"{lo}-{hi} (enforced)"


def _announce_enforcement_side_effects() -> None:
    """Say out loud what enforcing a count changes in the scene itself."""
    if not APPLE_COUNT_EXPLICIT:
        return
    if args_cli.scene == "hedge_v2":
        print("[INFO] hedge_v2: special layouts disabled while an apple count is "
              "enforced (they bring their own apple counts)")


def _set_apple_count_for_next_reset() -> None:
    """Tell the env how many apples to spawn on the next reset.

    Every scene kind draws its apple count somewhere else: the base/hedge_v1
    reset reads ``RANDOM_CONFIG.num_apples_min/max``; hedge_v2 draws a weighted
    count in ``_sample_v2_active_apple_names`` (``V2_NUM_RED_WEIGHTS``) unless a
    "special" layout carrying its own count wins the ``V2_SPECIAL_CONFIG_PROB``
    roll. Both configuration paths must be updated so ``--min_apples`` and
    ``--max_apples`` apply consistently.

    Same wiring as ``scripts/scene_picker._set_apple_count_for_next_reset``.
    Called before every reset, because the env vars must be in place when the
    sampler reads them.
    """
    rc = apple_env_base.RANDOM_CONFIG
    rc.num_apples_min = APPLE_MIN          # base / hedge_v1 sampler
    rc.num_apples_max = APPLE_MAX
    if not APPLE_COUNT_EXPLICIT:
        return
    if args_cli.scene == "hedge_v2":
        # Same pattern as the auto-collector's --min_apples/--max_apples: weight the
        # count draw onto [lo, hi] and switch off the special layouts, which
        # bring their own apple counts. The env var is what the sampler reads
        # first, so set both it and the module default.
        v2_cfg.V2_SPECIAL_CONFIG_PROB = 0.0
        os.environ["V2_SPECIAL_CONFIG_PROB"] = "0.0"
        os.environ["V2_NUM_RED_WEIGHTS"] = ",".join(
            "1" if APPLE_MIN <= n <= APPLE_MAX else "0"
            for n in range(1, len(v2_cfg.V2_APPLE_NAMES) + 1))
    elif args_cli.scene == "hedge_v1":
        # hedge_v1 draws the special layouts too; they bring
        # their own apple counts, so an explicit count request disables them.
        v1_cfg.V1_SPECIAL_CONFIG_PROB = 0.0
        os.environ["V1_SPECIAL_CONFIG_PROB"] = "0.0"


def _report_apple_count(env) -> None:
    """Print how many apples the reset that just ran actually produced.

    This is where the operator sees that the requested count reached the sampler.
    """
    state = apple_env_base.get_scene_state(env.unwrapped)
    n = len(state["apple_names"]) if state else None
    print(f"[INFO] Apples in scene: {n if n is not None else '?'} "
          f"(requested: {APPLE_COUNT_SUMMARY})")


APPLE_MIN, APPLE_MAX, APPLE_COUNT_SUMMARY = _resolve_apple_count_request()
_announce_enforcement_side_effects()


def _infer_env_step_dt(env_cfg) -> float | None:
    sim_cfg = getattr(env_cfg, "sim", None)
    if sim_cfg is None:
        return None
    sim_dt = float(getattr(sim_cfg, "dt", 0.0) or 0.0)
    if sim_dt <= 0.0:
        return None
    decimation = max(1, int(getattr(env_cfg, "decimation", 1) or 1))
    return sim_dt * float(decimation)


def _ordered_camera_names(camera_names: list[str]) -> list[str]:
    preferred = ("ego", "front", "wrist_mirror")
    ordered = [name for name in preferred if name in camera_names]
    ordered.extend(name for name in camera_names if name not in ordered)
    return ordered


def _camera_prim_path(env, camera_name: str) -> str | None:
    scene_cfg = getattr(env.unwrapped.scene, "cfg", None)
    camera_cfg = getattr(scene_cfg, f"camera_{camera_name}", None) if scene_cfg is not None else None
    prim_path = str(getattr(camera_cfg, "prim_path", "") or "")
    if not prim_path:
        return None
    return prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")


def _setup_recording_viewports(env, camera_names: list[str]) -> None:
    """Create/set Isaac UI viewports for active recording cameras."""
    camera_names = _ordered_camera_names(camera_names)
    if not camera_names:
        return
    try:
        import omni.kit.viewport.utility as viewport_utils
    except Exception as exc:
        print(f"[WARN] Viewport API not available; camera viewports not configured ({exc})")
        return

    viewport_titles = ("Viewport", "Viewport 2", "Viewport 3")
    viewports = []

    def _get_or_create_viewport(index: int):
        title = viewport_titles[index]
        if index == 0:
            try:
                vp = viewport_utils.get_active_viewport_window()
                if vp is not None:
                    return vp
            except Exception:
                pass
        try:
            if index > 0:
                return viewport_utils.create_viewport_window(title, width=640, height=360)
        except Exception:
            pass
        try:
            return viewport_utils.get_viewport_window(title)
        except Exception:
            return None

    def _set_camera(vp_window, camera_path: str | None) -> bool:
        if vp_window is None or not camera_path:
            return False
        try:
            vp_api = getattr(vp_window, "viewport_api", None)
            if vp_api is not None and hasattr(vp_api, "set_active_camera"):
                vp_api.set_active_camera(camera_path)
                return True
        except Exception:
            pass
        try:
            vp = getattr(vp_window, "viewport", None)
            if vp is not None and hasattr(vp, "set_active_camera"):
                vp.set_active_camera(camera_path)
                return True
        except Exception:
            pass
        try:
            viewport_utils.set_active_camera(camera_path, vp_window)
            return True
        except Exception:
            return False

    configured = []
    for index, camera_name in enumerate(camera_names[: len(viewport_titles)]):
        vp = _get_or_create_viewport(index)
        viewports.append(vp)
        camera_path = _camera_prim_path(env, camera_name)
        if _set_camera(vp, camera_path):
            configured.append(f"{viewport_titles[index]}={camera_name}")
        else:
            print(f"[WARN] Could not set {viewport_titles[index]} to camera '{camera_name}'")

    if configured:
        print(f"[INFO] Isaac UI viewports: {', '.join(configured)}")


def _apply_apple_appearances(env, apple_colors, distractor_colors, distractor_objects):
    """Assign and apply the same target/distractor semantics as scene_picker."""
    apple_names = [
        name
        for name in env.unwrapped.scene.keys()
        if name.startswith("apple_") and "unripe" not in name
    ]
    if not apple_names:
        return

    targets, appearance = assign_appearances(
        apple_env_base, apple_names,
        target_colors=apple_colors,
        distractor_colors=distractor_colors,
        distractor_objects=distractor_objects,
    )
    apply_assigned_visuals(apple_env_base, appearance, log_prefix="RECORD")
    print(f"[INFO] {len(targets)}/{len(apple_names)} apples are targets, "
          f"{len(apple_names) - len(targets)} distractors")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Teleoperate the Piper via the leader arm and record episodes to a LeRobot dataset.

    Connects the leader on --leader_port, then loops on S/C/R/T/Q: S starts
    or stops (saving) an episode, C cancels it, R resets the world and
    restores the pre-reset pose, T replays the last sampled apple layout, Q
    quits. Each frame pairs the leader command with the pre-step state,
    camera images and gripper contact tau (plus EE pose when the task needs
    it) at --record_fps, written into --output_dir by LeRobotRecorder.
    --headless reads the same keys from stdin instead of the windowed
    keyboard.
    """
    task_info = resolve_task(args_cli.scene)
    task_id = task_info["gym_id"]
    save_ee_pose = task_info["include_ee_pose"]
    aux_cam_preset = "scout_base_right" if args_cli.aux_cam == "right" else None

    # The apple-count range is resolved and reported at import time
    # (_resolve_apple_count_request); it is pushed into the samplers by
    # _set_apple_count_for_next_reset() before every reset, below.

    env_cfg = parse_env_cfg(
        task_id,
        device=args_cli.device,
        num_envs=None,
        use_fabric=True,
    )
    env_step_dt = _infer_env_step_dt(env_cfg)
    configure_recording_camera_sensors(
        env_cfg, args_cli.record_fps, env_step_dt=env_step_dt,
    )
    env = gym.make(task_id, cfg=env_cfg)

    print(f"[INFO] Observation space: {env.observation_space}")
    print(f"[INFO] Action space: {env.action_space}")
    print(f"[INFO] Task: {task_info['task_name']} -> {task_id} ({task_info['description']})")

    _set_apple_count_for_next_reset()
    obs, _ = env.reset()
    _report_apple_count(env)
    _apply_apple_appearances(env, args_cli.apple_colors,
                             args_cli.distractor_colors, args_cli.distractor_objects)
    apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")
    cameras = get_cameras_cfg(env, log_prefix="INFO")
    if not bool(getattr(args_cli, "headless", False)):
        _setup_recording_viewports(env, list(cameras.keys()))

    # FK solver for EE pose recording (if task needs it)
    fk_solver = None
    if save_ee_pose:
        from piper_harvest_lab.fk_solver import PiperFK
        fk_solver = PiperFK()

    leader_robot = None
    leader_cfg = None
    leader_robot, leader_cfg, leader_profile = connect_leader(
        args_cli.leader_port, args_cli.leader_type,
    )
    if leader_profile.pinned_joint is not None:
        print(
            f"[INFO] Leader {leader_profile.name}: Piper "
            f"{leader_profile.pinned_joint} pinned (not teleoperated)."
        )

    # Joint limits
    qmin_8, qmax_8 = read_sim_joint_limits_logical(env)

    # Action buffer
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)

    # Keyboard. In --headless mode Isaac's omni.appwindow does not pump
    # keyboard events, so the Omniverse-backed KeyboardControl never fires
    # → the main loop sees no S/C/R/T/Q and the script exits as soon as
    # simulation_app.is_running() flips False. Fall back to a stdin reader
    # (termios cbreak + background thread) so the user can drive the
    # recording from the launch terminal instead.
    if bool(getattr(args_cli, "headless", False)):
        keyboard = StdinKeyboardControl()
    else:
        keyboard = KeyboardControl()

    # Recorder. Keep image writing in threads, not subprocesses. Forking image
    # writer processes after Isaac/CUDA is initialized can inherit GPU contexts,
    # leaving Python workers alive on the GPU after the Isaac window closes.
    # batch_encoding_size=10 defers video encoding to every 10th episode, so
    # individual save_episode() calls are almost free → consecutive episodes
    # can be recorded back-to-back without the per-episode ffmpeg stall.
    # recorder.finalize() in the quit-time `finally` block flushes any pending
    # encodes.
    recorder = LeRobotRecorder(
        dataset_root=args_cli.output_dir,
        fps=args_cli.record_fps,
        device=env.unwrapped.device,
        cameras=cameras,
        task_name=args_cli.instruction,
        include_ee_pose=save_ee_pose,
        image_writer_processes=0,
        image_writer_threads_per_camera=4,
        batch_encoding_size=10,
        gripper_open_travel_mm=(2000.0 * env_cfg.gripper_normalization_open_m
                                if hasattr(env_cfg, "gripper_normalization_open_m") else None),
    )
    try:
        recorder.init_dataset(resume=args_cli.resume)
    except (FileExistsError, RuntimeError) as e:
        print(f"[ERROR] {e}")
        env.close()
        _die(1)

    fps_monitor = RecordingFpsMonitor(args_cli.record_fps)
    was_recording = False
    tau_warning_latched = False
    exit_reason = None
    exit_code = 0

    print("\n" + "=" * 60)
    print(" RECORD DATASET")
    print("   S   Start/Stop recording (saves episode)")
    print("   C   Cancel recording (discard)")
    print("   R   Reset world")
    print("   T   Replay last scene layout")
    print("   Q   Quit")
    print(f" Scene: {args_cli.scene}")
    print(f" Apple colors: {args_cli.apple_colors}")
    print(f" Aux cam: {args_cli.aux_cam}")
    print(f" Cameras: {', '.join(cameras.keys())}")
    print(f" Output: {args_cli.output_dir}")
    print(f" Recording FPS: {args_cli.record_fps}Hz")
    if save_ee_pose:
        print(" Observation: 14 DOF (6 arm + gripper + tau + 6 EE)")
    else:
        print(" Observation: 8 DOF (6 arm + gripper + tau)")
    print("=" * 60 + "\n")

    # Scene replay state
    _last_initial_scene = apple_env_base.get_scene_state(env.unwrapped)

    _headless_mode = bool(getattr(args_cli, "headless", False))

    try:
        while simulation_app.is_running() or _headless_mode:
            # --- Quit ---
            if keyboard.quit:
                exit_reason = "quit_key"
                if recorder is not None and keyboard.recording:
                    recorder.save_episode()
                    keyboard.recording = False
                    was_recording = False
                break

            # --- Reset ---
            if keyboard.reset_world:
                keyboard.reset_world = False
                want_replay = keyboard.replay_scene
                keyboard.replay_scene = False

                # Cancel ongoing recording on reset
                if recorder is not None and was_recording:
                    recorder.cancel_episode()
                    fps_monitor.reset()
                    was_recording = False

                # Save pre-reset pose to restore after
                pre_reset_logical_8 = None
                try:
                    if obs is not None and "policy" in obs:
                        pre_reset_logical_8 = obs["policy"][0].clone()
                except Exception:
                    pass

                _set_apple_count_for_next_reset()
                obs, _ = env.reset()
                if not want_replay:
                    # A replay overwrites the layout the reset just sampled and
                    # prints its own count below; reporting here too would
                    # contradict it.
                    _report_apple_count(env)
                _apply_apple_appearances(env, args_cli.apple_colors,
                             args_cli.distractor_colors, args_cli.distractor_objects)
                apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")

                # Re-apply saved scene layout if replaying
                if want_replay and _last_initial_scene is not None:
                    try:
                        from piper_harvest_lab.tasks.manager_based.apple_picking.apple_picking_env_cfg import reset_apple_stems_d6
                        env_ids = torch.tensor([0], device=env.unwrapped.device)
                        reset_apple_stems_d6(
                            env.unwrapped, env_ids,
                            apple_names=_last_initial_scene["apple_names"],
                            pose_ranges=_last_initial_scene["pose_ranges"],
                            randomize=False,
                        )
                        _apply_apple_appearances(env, args_cli.apple_colors,
                             args_cli.distractor_colors, args_cli.distractor_objects)
                        apply_front_camera_preset(apple_env_base, aux_cam_preset, log_prefix="[INFO]")
                        n = len(_last_initial_scene["apple_names"])
                        print(f"[INFO] Scene replayed ({n} apples).")
                    except Exception as e:
                        print(f"[WARN] Could not replay scene: {e}")
                else:
                    _last_initial_scene = apple_env_base.get_scene_state(env.unwrapped)

                qmin_8, qmax_8 = read_sim_joint_limits_logical(env)
                tau_warning_latched = False

                # Restore pose to avoid snap
                if pre_reset_logical_8 is not None:
                    sim_action_8 = reorder_logical_to_action(pre_reset_logical_8, env.unwrapped.device)
                    for _ in range(RESET_HOLD_STEPS):
                        actions[0] = sim_action_8
                        obs, _, _, _, _ = env.step(actions)
                    print("[INFO] Restored pose after reset.")

                continue

            with torch.no_grad():
                # --- Read leader arm ---
                # Canonical 7-slot leader vector [j1..j6, gripper]. For the 6dof
                # stock leader this expands the 5 arm joints + gripper and pins
                # j4 (forearm roll); the 7dof path is the unchanged raw read.
                leader_raw_7 = read_leader_raw_7(
                    leader_robot, env.unwrapped.device,
                    leader_profile, qmin_8, qmax_8,
                )

                # Map to sim
                sim_logical_8 = map_leader_to_sim_logical(
                    leader_raw_7, qmin_8, qmax_8, env.unwrapped.device,
                )
                sim_action_8 = reorder_logical_to_action(sim_logical_8, env.unwrapped.device)

                # --- Canonical (o_t, a_t) pairing snapshot ---
                # The leader command above was produced by the operator reacting
                # to the current rendered observation (pre-step o_t). Snapshot the
                # state, images and gripper contact now, before env.step advances
                # physics, so the recorded tuple pairs each command with the
                # observation it was generated from, matching the LeRobot record
                # loop and the auto-collector. A post-step observation would shift
                # the pair one control step toward the realized state.
                # Guarded by keyboard.recording to avoid clone churn while idle;
                # the record block below falls back to the post-step obs if a
                # toggle race leaves the snapshot unset.
                rec_obs_logical_8 = None
                rec_visual_pre = None
                rec_contact_tau_pre = 0.0
                if obs is not None and keyboard.recording:
                    rec_obs_logical_8 = obs["policy"][0].clone()
                    rec_visual_pre = {
                        cam: obs["visual"][f"camera_{cam}"][0].clone()
                        for cam in cameras.keys()
                    }
                    _lm_pre, _rm_pre, _tm_pre = get_gripper_contact_forces(env)
                    if _lm_pre >= CONTACT_BOTH_MIN_N and _rm_pre >= CONTACT_BOTH_MIN_N:
                        try:
                            if "contact" in obs and "gripper_contact" in obs["contact"]:
                                _cf_pre = float(obs["contact"]["gripper_contact"][0].item())
                            else:
                                _cf_pre = float(_tm_pre)
                        except Exception:
                            _cf_pre = float(_tm_pre)
                        rec_contact_tau_pre = map_contact_force_to_tau(_cf_pre)

                # Step environment
                actions[0] = sim_action_8
                obs, _, _, _, _ = env.step(actions)

                # Compute gripper.tau from contact
                left_mag, right_mag, total_mag = get_gripper_contact_forces(env)
                contact_tau = 0.0
                if left_mag >= CONTACT_BOTH_MIN_N and right_mag >= CONTACT_BOTH_MIN_N:
                    try:
                        if "contact" in obs and "gripper_contact" in obs["contact"]:
                            contact_force = float(obs["contact"]["gripper_contact"][0].item())
                        else:
                            contact_force = float(total_mag)
                    except Exception:
                        contact_force = float(total_mag)
                    contact_tau = map_contact_force_to_tau(contact_force)

                if contact_tau >= (TAU_WARNING_THRESHOLD - 1e-6):
                    if not tau_warning_latched:
                        print(f"[WARN][TAU] tau={contact_tau:.3f} >= {TAU_WARNING_THRESHOLD:.3f}")
                        tau_warning_latched = True
                else:
                    tau_warning_latched = False

                # --- Recording state machine ---
                current_recording = keyboard.recording

                # Start of new episode.
                if current_recording and not was_recording:
                    fps_monitor.reset()

                # Detect stop -> save/cancel
                if was_recording and not current_recording:
                    if keyboard.cancelled:
                        recorder.cancel_episode()
                    else:
                        recorder.save_episode()
                    fps_monitor.reset()

                # Record frame
                if current_recording:
                    frame_time_s = time.perf_counter()
                    fps_monitor.maybe_report(frame_time_s)
                    if not fps_monitor.should_record(frame_time_s):
                        was_recording = current_recording
                        continue

                    obs_logical_8 = rec_obs_logical_8 if rec_obs_logical_8 is not None else obs["policy"][0]
                    real_obs_7 = inverse_map_sim_to_leader(
                        obs_logical_8, qmin_8, qmax_8, env.unwrapped.device,
                    )

                    if save_ee_pose:
                        real_obs_state = torch.zeros(14, device=env.unwrapped.device, dtype=torch.float32)
                        real_obs_state[:7] = real_obs_7
                        real_obs_state[7] = (rec_contact_tau_pre if rec_obs_logical_8 is not None else contact_tau)
                        # FK for EE pose
                        q_rad_6 = obs_logical_8[:6].detach().cpu().numpy().astype(np.float64)
                        q_rad_6 = q_rad_6 * ARM_SIGNS.numpy()
                        ee_pose = fk_solver.compute(q_rad_6) if fk_solver is not None else np.zeros(6)
                        real_obs_state[8:14] = torch.tensor(
                            ee_pose, device=env.unwrapped.device, dtype=torch.float32,
                        )
                    else:
                        real_obs_state = torch.zeros(8, device=env.unwrapped.device, dtype=torch.float32)
                        real_obs_state[:7] = real_obs_7
                        real_obs_state[7] = (rec_contact_tau_pre if rec_obs_logical_8 is not None else contact_tau)

                    visual_buffers = {}
                    for camera in cameras.keys():
                        visual_buffers[camera] = (
                            rec_visual_pre[camera] if rec_visual_pre is not None
                            else obs["visual"][f"camera_{camera}"][0]
                        )

                    recorder.push_frame(
                        leader_raw_7, real_obs_state, visual_buffers,
                        timestamp_s=frame_time_s,
                    )
                    fps_monitor.on_recorded_frame(frame_time_s)

                was_recording = current_recording

        if exit_reason is None and not _headless_mode and not simulation_app.is_running():
            exit_reason = "simulation_app_closed"

    except KeyboardInterrupt:
        exit_reason = "keyboard_interrupt"
        print("[INFO] KeyboardInterrupt received.")
        if recorder is not None and keyboard.recording:
            recorder.cancel_episode()
    except BaseException:
        # Report the exception before simulation_app.close(), which does not
        # return to Python. Keep completed episodes and exit non-zero below.
        exit_reason = "crash"
        exit_code = 1
        traceback.print_exc()
    finally:
        if leader_robot is not None:
            try:
                disable_torque(leader_robot)
                leader_robot.disconnect()
            except Exception as e:
                print(f"[WARN] Could not disconnect SO-101 leader cleanly: {e}")
        if recorder is not None:
            recorder.finalize()
        keyboard.cleanup()
        env.close()
        # Report before shutting Isaac down and set the exit status explicitly;
        # Kit teardown does not return to Python.
        if exit_reason:
            reason_msg = {
                "quit_key": "Q pressed",
                "keyboard_interrupt": "Ctrl+C",
                "simulation_app_closed": "Isaac Sim closed",
                "crash": "unhandled exception (traceback above)",
            }.get(exit_reason, exit_reason)
            print(f"[INFO] Exit reason: {reason_msg}")
        if exit_code == 0:
            simulation_app.close()
        _die(exit_code)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Handle startup failures before Kit teardown, report the traceback and
        # terminate with a non-zero status.
        traceback.print_exc()
        _die(1)
    _die(0)
