#!/usr/bin/env python3
"""
Evaluate policy checkpoints on curated scene JSONs.

For each (checkpoint, scene_file, repeat) combination this script sets up the
scene, runs the policy, records per-episode metrics, and saves a basket-view
screenshot at episode end. It closes by printing the run's summary -- apples
harvested, episodes cleared completely, and why the rest ended -- and writing
it next to the per-episode CSV as summary.txt.

A run is quiet by default: its configuration, two lines per episode, and that
summary. ``--trace`` adds the per-event log.

Usage:
    python scripts/eval_policy.py \\
        --checkpoint /path/to/checkpoints \\
        --scenes_file scenes.json \\
        --output_dir outputs/eval_run

    python scripts/eval_policy.py \\
        --checkpoint /path/to/ckpt_000100 --checkpoint /path/to/ckpt_000200 \\
        --scenes_file hedge_easy.json --scenes_file hedge_hard.json \\
        --output_dir outputs/eval_run --num_repeats 3
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import csv
import json
import collections
import os
import time
import random
import sys
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --help handling: see piper_harvest_lab.app_launcher_args (safe before AppLauncher).
from piper_harvest_lab.app_launcher_args import add_app_launcher_args
from piper_harvest_lab import app_exit
from piper_harvest_lab.eval_report import write_summary
from piper_harvest_lab.eval_run_setup import (
    build_eval_manifest,
    checkpoint_output_key,
    prepare_eval_output,
    scene_file_output_key,
    validate_moving_apple_name,
)
from piper_harvest_lab.scene_schema import load_scenes_json, save_scenes_json
from piper_harvest_lab.recording_setup import configure_env_control_rate
from piper_harvest_lab.task_presets import resolve_task

# ---------------------------------------------------------------------------
# Argparse (must run before AppLauncher)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Evaluate policy checkpoints on curated scene JSONs.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

# --- Core args ---------------------------------------------------------------
parser.add_argument(
    "--checkpoint", action="append", required=True,
    help="Checkpoint path (single dir or parent containing many). Repeatable.",
)
parser.add_argument(
    "--scenes_file", action="append", required=True,
    help="Scene JSON file. Repeatable.",
)
parser.add_argument(
    "--output_dir", type=str, required=True,
    help="Directory where eval results are written.",
)
parser.add_argument(
    "--num_repeats", type=int, default=1,
    help="Number of repeats per scene per checkpoint.",
)
parser.add_argument(
    "--episode_duration_s", type=float, default=400.0,
    help="Max duration of a single episode, in sim seconds.",
)
parser.add_argument(
    "--time_budget_s", type=float, default=None,
    help="Wall-clock budget for the WHOLE run, in seconds, measured from "
         "process start (Isaac startup included). Checked between episodes: "
         "once exceeded, no new episode starts: the run shuts down cleanly, "
         "episodes_simple.csv keeps every finished episode, and the exit "
         "reason is printed as run_exit_reason=time_budget. The running "
         "episode is never truncated (worst-case overshoot is one episode). "
         "Default: no budget.",
)
parser.add_argument(
    "--resume", action="store_true", default=False,
    help="Resume an interrupted run into the same --output_dir: re-read each "
         "results dir's episodes_simple.csv and skip every (scene, repeat) "
         "episode that already has a row, keeping those rows in the final "
         "CSV. Episode numbering continues as if the run had never stopped, "
         "so per-episode artifacts (detach_events/epNNN.json, screenshots, "
         "videos) never collide. Rows from a checkpoint that already "
         "failed to load (end_reason=load_error:*) are re-run, not kept. Use "
         "the same --checkpoint/--scenes_file/--num_repeats as the original "
         "run. Works after a crash, a kill, or a --time_budget_s stop.",
)
parser.add_argument(
    "--seed", type=int, default=42,
    help="Base seed for deterministic scene appearance and inference.",
)
parser.add_argument(
    "--policy_format", choices=("auto", "joint", "ee"), default="auto",
    help="Action/state format expected by the policy. 'auto' inspects each "
         "checkpoint's training config.",
)
parser.add_argument(
    "--tune", action="append", default=[], metavar="NAME=VALUE",
    help="Override one tuning constant from eval_tuning.py "
         "(repeatable), e.g. --tune stall_timeout_s=45 --tune ee_ref=true. "
         "QP-RTC engine, stall/reset, EE-IK, arm dynamics, "
         "moving-target drift, video format, control rate and checkpoint "
         "compatibility values are reachable this way. '--tune list' "
         "prints the whole table and exits.",
)

# --- Inference mode ----------------------------------------------------------
mode_group = parser.add_argument_group(
    "Inference mode",
    "Default is the raw synchronous policy path. The QP-RTC engine "
    "(scripts/qp_rtc) adds background real-time chunking, optionally with QP "
    "chunk smoothing; its tuning lives in eval_tuning.py (see --tune list).",
)
mode_group.add_argument(
    "--inference_mode", choices=("sync", "rtc", "qp_rtc"), default="sync",
    help="Policy inference path: synchronous, RTC background chunking, or RTC "
         "with QP smoothing.",
)

# --- Diagnostics & artifacts -------------------------------------------------
diag_group = parser.add_argument_group(
    "Diagnostics & artifacts",
    "Optional per-episode outputs. Defaults keep the standard artifact set: "
    "episodes_simple.csv, per-episode detach-event JSONs, basket screenshots "
    "and lost-detach screenshots.",
)
diag_group.add_argument(
    "--save_reset_screenshots", action="store_true", default=False,
    help="Save a screenshot of each scene's starting layout.",
)
diag_group.add_argument(
    "--no_capture_lost_detaches", dest="capture_lost_detaches",
    action="store_false", default=True,
    help="Disable the perspective screenshot saved on every target-apple "
         "detach where the gripper contact tau says the apple fell instead "
         "of being grasped (<results_dir>/lost_detaches/, on by default; "
         "useful for diagnosing failures that land as fallen).",
)
diag_group.add_argument(
    "--capture_detach_ego", action="store_true", default=False,
    help="On every target-apple detach, save the EGO (wrist) camera view the "
         "policy saw at that instant to <results_dir>/detach_ego/. Filename "
         "encodes episode, time, apple and gripper contact tau (tauNNN) so "
         "held vs lost grasps are distinguishable. Diagnostic for comparing "
         "eval grasp geometry against the dataset's grasp frames.",
)
diag_group.add_argument(
    "--detach_clip_frames", type=int, default=0, metavar="N",
    help="On every target-apple detach, save a CLIP of both cameras: the N "
         "frames BEFORE the detach and the N after, to "
         "<results_dir>/detach_clips/. A single frame cannot tell a grasp that "
         "slipped from a fruit that was knocked off, because the contact tau is "
         "read one step AFTER the apple has already left the stem -- tau can be "
         "at its peak an instant earlier. The clip carries the tau of every "
         "frame in its filename, so the whole contact history is visible. "
         "0 = off. 30 is one second either side; memory is 2 cameras x N frames.",
)
diag_group.add_argument(
    "--export_failed_scenes", action="store_true", default=False,
    help="Harvest the scenes the policy FAILS for later DAgger collection. "
         "An episode counts as failed when it ends without every target apple "
         "in the basket (not tracker.task_success), i.e. it exhausted the "
         "per-apple stall_timeout_s budget / soft-reset retries, or dropped "
         "an apple. For every such scene a reproducible config is written to "
         "<results_dir>/failed_scenes.json (canonical scene schema, one entry "
         "per unique failing scene, deduped across --num_repeats). Feed that "
         "JSON straight into `dagger_collect.py --scenes_file` to intervene on "
         "exactly those scenes. No behavior change when off (default).",
)
diag_group.add_argument(
    "--video_dir", type=str, default=None,
    help="If set, save a camera mp4 per episode to this directory "
         "(camera / fps / resolution: video_* keys in --tune list).",
)
diag_group.add_argument(
    "--trace", action="store_true", default=False,
    help="Print the per-event trace: every detach, every apple entering the "
         "basket, every stall, the IK diagnostics. Off by default, where a "
         "battery prints two lines per episode and the closing summary. "
         "(Isaac's own --verbose is a different thing: it turns up the "
         "simulator's log level.)",
)
diag_group.add_argument(
    "--rtc_dump_dir", type=str, default=None,
    help="If set, the QP-RTC engine dumps one .npz per inference chunk for "
         "diagnosis (read them back with scripts/qp_rtc/plot_eval_dumps.py).",
)

# Reject unsupported checkpoints before even importing Isaac Lab. The small
# parser intentionally knows only --checkpoint and leaves the full validation
# to the real parser below.
from piper_harvest_lab.lerobot_runtime import (  # noqa: E402
    checkpoint_pretrained_dir,
    guard_lerobot_runtime,
    preflight_checkpoint_args,
)
if "-h" not in sys.argv and "--help" not in sys.argv:
    _preflight_parser = argparse.ArgumentParser(add_help=False)
    _preflight_parser.add_argument("--checkpoint", action="append")
    _preflight_args, _ = _preflight_parser.parse_known_args()
    if _preflight_args.checkpoint:
        try:
            guard_lerobot_runtime()
            preflight_checkpoint_args(_preflight_args.checkpoint)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

add_app_launcher_args(parser)

# Module-level gripper clamp config (consumed by policy_action_to_sim).
# Set from CLI after parse_args(); placed here so Python sees them as module
# globals when the function is later defined.
_GRIPPER_CLAMP_BELOW: float | None = None
_GRIPPER_CLAMP_VALUE: float | None = None

args_cli = parser.parse_args()
args_cli.use_rtc = args_cli.inference_mode in ("rtc", "qp_rtc")
args_cli.use_qp_rtc = args_cli.inference_mode == "qp_rtc"


# --- what the run says out loud ---------------------------------------------
# Three levels, so a 180-episode battery stays readable: say() is the run's
# spine (configuration, one line per episode, the closing summary), warn() is
# anything that went wrong, detail() is the per-event trace only --trace
# wants. Everything is flushed: a run is watched through tee and a log file.

def say(message: str) -> None:
    """One line of run progress. Always printed."""
    print(f"[EVAL] {message}")


def warn(message: str) -> None:
    """Something went wrong but the run continues."""
    print(f"[EVAL] WARNING: {message}")


def detail(message: str) -> None:
    """Per-event trace. Printed only under --verbose."""
    if args_cli.trace:
        print(f"[EVAL] {message}")


# Fixed tuning table: populate the retained flags on args_cli (same names,
# same defaults) and resolve --tune overrides. Isaac-free and before the Isaac
# boot, so `--tune list` and a bad --tune fail in milliseconds. The eval
# counterpart of scripts/collect/collect_tuning.py.
import eval_tuning  # noqa: E402  (sibling module; scripts/ is sys.path[0])
if any(t.strip().lower() in ("list", "help") for t in args_cli.tune):
    print(eval_tuning.format_table())
    sys.exit(0)
try:
    _tuning_applied = eval_tuning.apply(args_cli, args_cli.tune)
except ValueError as exc:
    print(f"[ERROR] --tune: {exc}")
    sys.exit(2)
if _tuning_applied:
    print(f"[INFO] tuning overrides (--tune): {_tuning_applied}")
import delay_distribution  # noqa: E402  (sibling module, stdlib only)
try:
    delay_distribution.check_delay_options(args_cli)
except (OSError, ValueError, json.JSONDecodeError) as exc:
    print(f"[ERROR] --tune: {exc}")
    sys.exit(2)
for _name in ("rtc_delay_file", "sync_pause_file"):
    if getattr(args_cli, _name):
        print(f"[INFO] {_name}: "
              f"{delay_distribution.EmpiricalDelay.from_file(getattr(args_cli, _name)).describe()}")

# Strict-release checks are stdlib-only and run before AppLauncher: an
# unsupported checkpoint or mixed LeRobot tree must never pay Isaac boot cost.
try:
    guard_lerobot_runtime()
    _expanded_checkpoints = preflight_checkpoint_args(args_cli.checkpoint)
except (FileNotFoundError, RuntimeError, ValueError) as exc:
    parser.error(str(exc))

# Wall-clock reference for --time_budget_s. Taken as early as possible after
# parsing so Isaac startup and checkpoint loading count against the budget:
# "stop after N hours" means N hours of the whole process, not of episodes.
_RUN_STARTED_MONO = time.monotonic()

# Gripper clamp override: persist into module-level globals consumed by
# policy_action_to_sim. Both tuning values must be set together.
if (args_cli.gripper_clamp_close_below is None) != (args_cli.gripper_clamp_close_value is None):
    parser.error("Both tuning keys gripper_clamp_close_below and gripper_clamp_close_value (--tune) must be set together.")
if args_cli.gripper_clamp_close_below is not None:
    _GRIPPER_CLAMP_BELOW = float(args_cli.gripper_clamp_close_below)
    _GRIPPER_CLAMP_VALUE = float(args_cli.gripper_clamp_close_value)
    say(f"Gripper clamp ACTIVE: action.gripper.pos < {_GRIPPER_CLAMP_BELOW} → force {_GRIPPER_CLAMP_VALUE}")

# Full Isaac-free run preflight before AppLauncher incurs simulator boot cost.
if args_cli.num_repeats < 1:
    parser.error("--num_repeats must be >= 1")
if args_cli.episode_duration_s <= 0:
    parser.error("--episode_duration_s must be > 0")
if args_cli.time_budget_s is not None and args_cli.time_budget_s <= 0:
    parser.error("--time_budget_s must be > 0 when set")
try:
    configure_env_control_rate(
        SimpleNamespace(
            sim=SimpleNamespace(dt=1.0 / 120.0, render_interval=4),
            decimation=4,
        ),
        env_control_hz=args_cli.env_control_hz,
        env_decimation=args_cli.env_decimation,
    )
except ValueError as exc:
    parser.error(f"invalid control-rate tuning: {exc}")

_seen_checkpoints: set[str] = set()
_PREFLIGHT_CHECKPOINTS: list[str] = []
for _checkpoint in _expanded_checkpoints:
    _canonical = os.path.realpath(_checkpoint)
    if _canonical not in _seen_checkpoints:
        _seen_checkpoints.add(_canonical)
        _PREFLIGHT_CHECKPOINTS.append(_checkpoint)

# Fixed initial noise (--tune fixed_noise_path): the file and the checkpoint type are
# checked here, without torch; the tensor shape right after Isaac starts.
import fixed_noise  # noqa: E402  (sibling module, Isaac-free)
_FIXED_NOISE_PATH = str(args_cli.fixed_noise_path or "")
_FIXED_NOISE_SHAPES: dict[str, tuple[int, int, int]] = {}
if _FIXED_NOISE_PATH:
    if not os.path.isfile(os.path.expanduser(_FIXED_NOISE_PATH)):
        parser.error(f"--tune fixed_noise_path: file not found: {_FIXED_NOISE_PATH}")
    for _checkpoint in _PREFLIGHT_CHECKPOINTS:
        try:
            with open(checkpoint_pretrained_dir(_checkpoint) / "config.json",
                      encoding="utf-8") as _stream:
                _FIXED_NOISE_SHAPES[_checkpoint] = fixed_noise.expected_noise_shape(
                    json.load(_stream))
        except (OSError, ValueError) as exc:
            parser.error(f"--tune fixed_noise_path: {_checkpoint}: {exc}")

_PREFLIGHT_SCENE_FILES = [os.path.abspath(path) for path in args_cli.scenes_file]
_PREFLIGHT_SCENES: list[tuple[str, list[dict], dict]] = []
_scene_output_paths: dict[str, str] = {}
_scene_kinds: set[str] = set()
_num_scenes = 0
for _scene_file in _PREFLIGHT_SCENE_FILES:
    _output_key = scene_file_output_key(_scene_file)
    _previous_path = _scene_output_paths.get(_output_key)
    if _previous_path is not None:
        parser.error(
            f"Scene files map to the same result subtree {_output_key!r}: "
            f"{_previous_path} and {_scene_file}"
        )
    _scene_output_paths[_output_key] = _scene_file
    try:
        _scenes, _root_meta = load_scenes_json(_scene_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"invalid --scenes_file {_scene_file}: {exc}")
    _PREFLIGHT_SCENES.append((_scene_file, _scenes, _root_meta))
    _num_scenes += len(_scenes)
    _scene_kinds.update(str(scene["scene"]) for scene in _scenes)
if _num_scenes == 0:
    parser.error("No scenes were loaded from the supplied --scenes_file paths")
if len(_scene_kinds) != 1:
    parser.error(
        "A single eval run cannot mix scene task kinds because it creates one "
        f"Isaac environment; found {sorted(_scene_kinds)}"
    )
_PREFLIGHT_SCENE_KIND = next(iter(_scene_kinds))
try:
    validate_moving_apple_name(
        args_cli.moving_apple_name,
        [scene for _, scenes, _ in _PREFLIGHT_SCENES for scene in scenes],
    )
except ValueError as exc:
    parser.error(f"invalid moving-target tuning: {exc}")

_result_targets: dict[tuple[str, str], str] = {}
for _checkpoint in _PREFLIGHT_CHECKPOINTS:
    _result_key = checkpoint_output_key(_checkpoint)
    _previous_checkpoint = _result_targets.get(_result_key)
    if _previous_checkpoint is not None:
        parser.error(
            f"Checkpoints map to the same result subtree "
            f"{_result_key[0]}/{_result_key[1]}: {_previous_checkpoint} and {_checkpoint}"
        )
    _result_targets[_result_key] = _checkpoint

_manifest_fields = {
    "seed", "num_repeats", "episode_duration_s", "inference_mode", "policy_format",
    "save_reset_screenshots", "capture_lost_detaches", "capture_detach_ego",
    "export_failed_scenes",
    "video_dir", "rtc_dump_dir", "device",
} | set(eval_tuning.TUNING)
_run_manifest = build_eval_manifest(
    checkpoints=[os.path.realpath(path) for path in _PREFLIGHT_CHECKPOINTS],
    scene_files=_PREFLIGHT_SCENE_FILES,
    config={name: getattr(args_cli, name) for name in sorted(_manifest_fields)},
)
try:
    _PREFLIGHT_OUTPUT_DIR = str(prepare_eval_output(
        args_cli.output_dir,
        resume=bool(args_cli.resume),
        manifest=_run_manifest,
    ))
except RuntimeError as exc:
    parser.error(str(exc))


args_cli.enable_cameras = True

# ---------------------------------------------------------------------------
# Launch Isaac Lab
# ---------------------------------------------------------------------------
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
app_exit.install()   # from here on an exception ends the run with its code, not 0 (app_exit.py)

import gymnasium as gym
import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import piper_harvest_lab.tasks  # noqa: F401
from piper_harvest_lab.camera_presets import apply_front_camera_preset
from piper_harvest_lab.joint_mapping import (
    map_leader_to_sim_logical,
    read_sim_joint_limits_logical,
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
    urdf_rad_to_leader_6,
)
from piper_harvest_lab.fk_solver import PiperFK
from piper_harvest_lab.ee_ik_solver import PiperEEIK
from piper_harvest_lab.ee_frame import ref_rpy_to_world_R, rot6d_to_world_R
# QP-RTC inference engine integration (sibling package qp_rtc/)
_QP_RTC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qp_rtc")
if _QP_RTC_DIR not in sys.path:
    sys.path.insert(0, _QP_RTC_DIR)
if os.path.dirname(_QP_RTC_DIR) not in sys.path:
    sys.path.insert(0, os.path.dirname(_QP_RTC_DIR))
try:
    import qp_rtc as _qp_rtc_pkg
    sys.modules.setdefault("qp_rtc", _qp_rtc_pkg)
    from engine_integration import setup_engine as _engine_setup, build_engine_obs as _engine_obs
    _QP_RTC_AVAILABLE = True
except ImportError as _e:
    _QP_RTC_AVAILABLE = False
    _engine_setup = None
    _engine_obs = None
    _qp_import_error = _e
from piper_harvest_lab.apple_utils import (
    BUCKET_PRIM_PATH,
    get_apples_in_bucket,
    get_attached_names,
    get_detached_names,
    reset_bucket_cache,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_env_cfg as base_cfg,
)

# Fixed noise: with torch available, load the tensor and check its shape against
# every checkpoint before building the environment.
_FIXED_NOISE = None
if _FIXED_NOISE_PATH:
    try:
        _FIXED_NOISE, _FIXED_NOISE_SHA = fixed_noise.load_fixed_noise(_FIXED_NOISE_PATH)
        for _checkpoint, _shape in _FIXED_NOISE_SHAPES.items():
            if tuple(_FIXED_NOISE.shape) != _shape:
                raise ValueError(
                    f"the noise tensor has shape {tuple(_FIXED_NOISE.shape)}, {_checkpoint} "
                    f"expects {_shape} (1, chunk_size, max_action_dim)")
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] --tune fixed_noise_path: {exc}")
        app_exit.end(2)
    print(f"[EVAL] Fixed initial noise from {_FIXED_NOISE_PATH}: "
          f"{fixed_noise.describe(_FIXED_NOISE, _FIXED_NOISE_SHA)}")

# Scene files record where each apple hung; without the hold a reused apple drops ~51 mm
# before its stem exists (see HOLD_SPAWN_UNTIL_STEM). Collection leaves it off.
base_cfg.HOLD_SPAWN_UNTIL_STEM = bool(getattr(args_cli, "spawn_hold", True))

if str(getattr(args_cli, "apple_red_color", "") or ""):
    # Same application point as the collector: before the material bake.
    try:
        _apple_rgb = tuple(float(x) for x in str(args_cli.apple_red_color).split(","))
        if len(_apple_rgb) != 3 or not all(0.0 <= v <= 1.0 for v in _apple_rgb):
            raise ValueError(f"expected 3 floats in [0,1], got {args_cli.apple_red_color!r}")
    except Exception as _exc:
        print(f"[ERROR] --tune apple_red_color: {_exc}")
        app_exit.end(2)
    base_cfg.RANDOM_CONFIG.apple_red_color = _apple_rgb
    print(f"[INFO] apple_red_color -> {_apple_rgb} (per-run override, applied at the material bake)")
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v1_env_cfg as v1_cfg,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v2_env_cfg as v2_cfg,
)

# Eval never uses a randomly drawn layout: every episode's apples are forced
# from the curated scene JSON right after env.reset() (setup_episode_hedge,
# randomize=False). hedge_v1 draws the special layouts on reset, and letting
# that draw run here would spend APPLE_RNG draws inside the
# throwaway reset and silently shift what a given scene_seed shows (apple
# texture variants persist from the throwaway reset). Zero it so a v1 eval's
# per-seed stream does not depend on the special layouts. V2 is deliberately
# not zeroed: its per-seed streams include that draw, and zeroing it would
# shift them the same way.
v1_cfg.V1_SPECIAL_CONFIG_PROB = 0.0

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EVAL_CAM_BASKET_PATH = "/World/envs/env_0/__eval_camera_basket"
EVAL_CAM_PERSP_PATH = "/World/envs/env_0/__eval_camera_perspective"
EVAL_CAM_RESOLUTION = (640, 480)
EVAL_CAM_ENV_PATH = "/World/envs/env_0"

# The two diagnostic cameras are placed relative to what they film, not at
# absolute world coordinates: the values below are the hedge_v2 poses
# re-expressed against the scene.
EVAL_CAM_BASKET_HEIGHT_M = 0.563                   # top-down eye above the basket centre
EVAL_CAM_PERSP_OFFSET_M = (-0.598, 1.082, 0.917)   # eye offset from the robot/basket midpoint
# Basket centre relative to the robot root, used only if the BUCKET prim itself
# cannot be measured (hedge_v2 value).
EVAL_CAM_BASKET_FALLBACK_OFFSET_M = (0.255, -0.494, 0.208)

_eval_render_products: dict[str, object] = {}
_eval_annotators: dict[str, object] = {}


# ---------------------------------------------------------------------------
# Seeding / overrides
# ---------------------------------------------------------------------------

def seed_eval_randomness(seed: int) -> int:
    seed32 = int(seed) & 0xFFFFFFFF
    random.seed(seed32)
    np.random.seed(seed32)
    torch.manual_seed(seed32)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed32)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    return seed32


def compute_scene_seed(scene_config: dict, base_seed: int) -> int:
    """Stable seed per scene (uses appearance_seed if present)."""
    explicit = scene_config.get("appearance_seed")
    if isinstance(explicit, int):
        return int(explicit) & 0xFFFFFFFF
    idx = scene_config.get("source_scene_index", 0)
    return int((base_seed * 1000003 + idx) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# Eval cameras / screenshots
# ---------------------------------------------------------------------------

def _prim_world_bbox_centre(stage, prim_path: str) -> Gf.Vec3d | None:
    """Centre of a prim's world-space bounding box, or None if unmeasurable.

    The basket's own prim origin is not its centre (it is a mount point on the
    Scout base, ~0.6 m off in the mesh's local frame), so the camera has to aim
    at the measured geometry rather than at the transform.
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        return None
    return Gf.Vec3d((box.GetMin() + box.GetMax()) * 0.5)


def _look_at_transform(eye: Gf.Vec3d, target: Gf.Vec3d, up: Gf.Vec3d) -> Gf.Matrix4d:
    """Camera-to-world matrix for a camera at `eye` looking at `target`.

    A USD camera looks down its own -Z, which is the convention
    Gf.Matrix4d.SetLookAt builds a *view* (world-to-camera) matrix for; the
    camera's transform is that matrix inverted.
    """
    view = Gf.Matrix4d(1.0)
    view.SetLookAt(eye, target, up)
    return view.GetInverse()


def create_eval_cameras(env):
    """Place the two diagnostic cameras from the scene's own geometry.

    Both are aimed at the robot and its basket, wherever the scene put them.
    """
    stage = base_cfg.get_current_stage()
    if stage is None:
        warn("no USD stage; skipping eval camera setup")
        return

    robot = Gf.Vec3d(*[float(v) for v in env.unwrapped.scene["robot"].data.root_pos_w[0].tolist()])
    basket = _prim_world_bbox_centre(stage, BUCKET_PRIM_PATH)
    if basket is None:
        basket = robot + Gf.Vec3d(*EVAL_CAM_BASKET_FALLBACK_OFFSET_M)
        warn(f"could not measure the basket at {BUCKET_PRIM_PATH}; "
             "aiming the diagnostic cameras at the hedge_v2 basket offset instead")

    # Top-down over the basket. Image "up" points at the robot: a straight-down
    # look-at needs a horizontal up vector anyway, and this way the shot reads
    # the same in every scene.
    basket_eye = basket + Gf.Vec3d(0.0, 0.0, EVAL_CAM_BASKET_HEIGHT_M)
    to_robot = Gf.Vec3d(robot[0] - basket[0], robot[1] - basket[1], 0.0)
    if to_robot.GetLength() < 1e-6:
        to_robot = Gf.Vec3d(0.0, 1.0, 0.0)

    # Three-quarter view of the whole workstation (robot base + basket).
    midpoint = (robot + basket) * 0.5
    persp_eye = midpoint + Gf.Vec3d(*EVAL_CAM_PERSP_OFFSET_M)

    # The cameras are children of the env prim, so author their pose in its
    # frame; Isaac Lab offsets envs by a pure translation.
    env_origin = Gf.Vec3d(0.0, 0.0, 0.0)
    env_prim = stage.GetPrimAtPath(EVAL_CAM_ENV_PATH)
    if env_prim.IsValid():
        env_origin = Gf.Vec3d(UsdGeom.XformCache(Usd.TimeCode.Default())
                              .GetLocalToWorldTransform(env_prim).ExtractTranslation())

    specs = [
        (EVAL_CAM_BASKET_PATH, basket_eye, basket, to_robot, "basket_topdown"),
        (EVAL_CAM_PERSP_PATH, persp_eye, midpoint, Gf.Vec3d(0.0, 0.0, 1.0), "perspective"),
    ]
    for cam_path, eye, target, up, label in specs:
        prim = stage.GetPrimAtPath(cam_path)
        if not prim.IsValid():
            cam = UsdGeom.Camera.Define(stage, cam_path)
            cam.CreateFocalLengthAttr().Set(18.0)
            cam.CreateHorizontalApertureAttr().Set(25.0)
            cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
        else:
            cam = UsdGeom.Camera(prim)
        xformable = UsdGeom.Xformable(cam.GetPrim())
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(
            _look_at_transform(eye - env_origin, target - env_origin, up))
        say(f"Eval camera '{label}' at "
            f"({eye[0]:.3f}, {eye[1]:.3f}, {eye[2]:.3f}) looking at "
            f"({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})")


def init_eval_render_products():
    if _eval_render_products:
        return
    try:
        import omni.replicator.core as rep
    except ImportError:
        warn("omni.replicator.core unavailable; screenshots disabled")
        return

    # Allow CLI override of capture resolution (for high-res videos).
    w, h = EVAL_CAM_RESOLUTION
    if getattr(args_cli, "video_width", None) and getattr(args_cli, "video_height", None):
        w, h = int(args_cli.video_width), int(args_cli.video_height)
    for cam_path, label in (
        (EVAL_CAM_BASKET_PATH, "basket_topdown"),
        (EVAL_CAM_PERSP_PATH, "perspective"),
    ):
        try:
            rp = rep.create.render_product(cam_path, (w, h))
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            _eval_render_products[label] = rp
            _eval_annotators[label] = annot
        except Exception as exc:
            warn(f"Failed to create render product for '{label}': {exc}")


def capture_eval_screenshot(camera_label: str, save_path: str) -> bool:
    annot = _eval_annotators.get(camera_label)
    if annot is None:
        return False
    try:
        for _ in range(2):
            simulation_app.update()
        data = annot.get_data()
        if data is None:
            return False
        img = np.array(data)
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            from PIL import Image
            Image.fromarray(img.astype(np.uint8)).save(save_path)
        except ImportError:
            import cv2
            cv2.imwrite(save_path, img[..., ::-1])
        return True
    except Exception as exc:
        warn(f"Screenshot error '{camera_label}': {exc}")
        return False


def get_eval_camera_frame(camera_label: str) -> "np.ndarray | None":
    """Return the latest RGB frame (H, W, 3) uint8 from an eval annotator, or None."""
    annot = _eval_annotators.get(camera_label)
    if annot is None:
        return None
    try:
        data = annot.get_data()
        if data is None:
            return None
        img = np.array(data)
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]
        return img.astype(np.uint8)
    except Exception:
        return None


def apply_apple_velocity(env, apple_name: str, vx: float, vy: float, vz: float) -> bool:
    """Drift the named apple by moving its stem joint anchor each step.

    Instead of writing rigid-body velocity (which the stem constraint cancels),
    we displace the joint anchor in world frame by velocity*dt. The attached
    apple follows. The stem translation limit must be expanded to accommodate
    the drift (handled by relax_apple_stem_translation).
    """
    try:
        from piper_harvest_lab.tasks.manager_based.apple_picking.apple_picking_env_cfg import (
            _d6_constraints,
        )
        dt = float(env.unwrapped.step_dt)
        applied = False
        for c in _d6_constraints:
            if (apple_name == "all" or c.apple_name == apple_name) and c.attached:
                if c.apply_world_drift([vx, vy, vz], dt):
                    applied = True
        return applied
    except Exception as exc:
        warn(f"apply_apple_velocity error: {exc}")
        return False


def relax_apple_stem_translation(limit_m: float = 1.0) -> bool:
    """Increase the D6 stem joint translation limit so apples can drift freely.

    Call once per episode before applying velocity. Default normal limit is
    0.01 m which immediately rubber-bands an apple drifting at 5 cm/s.
    """
    try:
        from piper_harvest_lab.tasks.manager_based.apple_picking.apple_picking_env_cfg import (
            STEM_CONFIG,
        )
        STEM_CONFIG.translation_limit_m = float(limit_m)
        return True
    except Exception as exc:
        warn(f"relax_apple_stem_translation error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------

def _apply_front_camera_from_scene(scene_config: dict):
    aux_cam = scene_config.get("aux_cam", "front")
    # "right" is the scout_base_right preset; "right@0.33" moves the camera a third of the way there.
    assert aux_cam == "front" or aux_cam.startswith("right"), aux_cam
    preset = None if aux_cam == "front" else "scout_base_right" + aux_cam[len("right"):]
    apply_front_camera_preset(base_cfg, preset, log_prefix="[EVAL]")


SETTLE_STEPS = 40


def _settle(env, steps: int = SETTLE_STEPS):
    """Step the sim with a zero action until the scene stops moving.

    Fruit spawned into the hedge and an arm just teleported home both need a
    moment of physics before the first observation is worth anything. Returns
    the observation after the last step.
    """
    zero_action = torch.zeros((1, 8), device=env.unwrapped.device,
                              dtype=torch.float32)
    obs = None
    for _ in range(steps):
        obs, _, _, _, _ = env.step(zero_action)
    return obs


def setup_episode_hedge(env, scene_config: dict, scene_seed: int):
    """Replay a hedge scene: place its apples, paint them, let physics settle.

    Apple positions come from the scene JSON's ``pose_ranges`` (already
    collapsed to fixed poses by scene_picker, hence ``randomize=False``), and
    every apple the scene does not name is hidden. The scene seed drives the
    appearance randomness, so a repeat of the same scene looks the same.
    """
    seed_eval_randomness(scene_seed)
    obs, _ = env.reset()
    _apply_front_camera_from_scene(scene_config)

    apple_names = list(scene_config["apple_names"])
    pose_ranges = [dict(pr) for pr in scene_config.get("pose_ranges", [])]
    for pr in pose_ranges:
        for axis in ("x", "y", "z"):
            if axis in pr and isinstance(pr[axis], list):
                pr[axis] = tuple(pr[axis])

    env_ids = torch.tensor([0], device=env.unwrapped.device, dtype=torch.int64)
    base_cfg.reset_apple_stems_d6(
        env.unwrapped,
        env_ids,
        apple_names=apple_names,
        pose_ranges=pose_ranges,
        randomize=False,
    )
    if getattr(args_cli, "stem_physics", "eval") == "v1":
        # the reset above rebuilt the constraints with the base STEM_CONFIG; give them the
        # near-rigid stems the hedge_v1 collection uses (joints are created later, in the settle)
        _rigid = dataclasses.replace(base_cfg.STEM_CONFIG, **v1_cfg.V1_STEM_OVERRIDES)
        for _c in base_cfg._d6_constraints:
            _c.config = _rigid
    v2_cfg._hide_scene_apples_v2(env.unwrapped, env_ids, set(apple_names))

    object_appearance = scene_config.get("object_appearance", {})
    if isinstance(object_appearance, dict):
        for name in apple_names:
            spec = object_appearance.get(name)
            prim_name = name.replace("apple", "Apple")
            base_cfg._apply_apple_visual_spec(f"/World/envs/env_0/{prim_name}", spec)

    obs = _settle(env)
    reset_bucket_cache()   # basket bounds are cached; this scene may move it
    _report_stem_drives()
    return obs


def _report_stem_drives() -> None:
    """Read back, from the USD stage, the stem drives actually in force after the settle."""
    from pxr import UsdPhysics
    stage = base_cfg.get_current_stage()
    for c in base_cfg._d6_constraints:
        prim = stage.GetPrimAtPath(c.joint_prim_path) if (stage is not None and c.joint_prim_path) else None
        if prim is None or not prim.IsValid():
            continue
        vals = []
        for axis in ("transX", "transZ"):
            drive = UsdPhysics.DriveAPI.Get(prim, axis)
            limit = UsdPhysics.LimitAPI.Get(prim, axis)
            k = drive.GetStiffnessAttr().Get() if drive else None
            hi = limit.GetHighAttr().Get() if limit else None
            vals.append(f"{axis} k={k} lim={hi}")
        print(f"[STEMS] stem_physics={getattr(args_cli, 'stem_physics', 'eval')} {c.joint_prim_path}: " + ", ".join(vals), flush=True)
        break


_POLICY_IMAGE_KEY_MAP_CACHE: dict[str, dict[str, str]] = {}


def _adapt_policy_image_keys(batch: dict, obs: dict, policy) -> None:
    """Rename the image entries in *batch* to match the policy's expected keys.

    Default mapping (used by SmolVLA joint/EE checkpoints):
        camera1 ↔ ego          (wrist-mounted, looking over the gripper)
        camera2 ↔ front        (base-mounted, wide tree view)
        camera3 ↔ wrist_mirror (on the opposite side of the gripper)

    For checkpoints trained with camera1 and camera3 inverted, pass
    ``--tune swap_cam_1_3=true``:
        camera1 ↔ wrist_mirror
        camera3 ↔ ego
    """
    image_keys = policy_image_keys(policy)
    if not image_keys:
        return

    # Models using "image" / "image2" / "image3" naming (modern SmolVLA)
    # carry their own `rename_observations_processor` step in
    # policy_preprocessor.json that maps sim-side keys (ego, front) to the
    # policy-side keys with the *correct per-model assignment* of primary
    # vs secondary camera. Doing a hardcoded rename here would swap the
    # cameras for models whose training rename_map was
    # {front→image, ego→image2}. Leave the batch untouched in this case and
    # let the policy's own preprocessor handle the rename.
    short_keys = {k.split(".")[-1] for k in image_keys}
    if any(k.startswith("image") for k in short_keys):
        return

    swap = bool(getattr(args_cli, "swap_cam_1_3", False))
    camera_names = {
        "camera1": "wrist_mirror" if swap else "ego",
        "camera2": "front",
        "camera3": "ego" if swap else "wrist_mirror",
    }
    remap_policy_images(
        batch, obs, image_keys, _POLICY_IMAGE_KEY_MAP_CACHE, camera_names,
        lambda message: detail(f"policy image-key rename map (swap_cam_1_3={swap}): " + message),
        cache_prefix="swap=" if swap else "no_swap=",
    )


_FIRST_FRAME_COUNTER = [0]


def _save_first_frames(obs, scene_config: dict) -> None:
    """Write this episode's opening camera frames when --tune first_frames_dir is set."""
    directory = str(getattr(args_cli, "first_frames_dir", "") or "")
    if not directory:
        return
    from PIL import Image
    os.makedirs(directory, exist_ok=True)
    _FIRST_FRAME_COUNTER[0] += 1
    index = _FIRST_FRAME_COUNTER[0]
    texture = scene_config.get("appearance_texture_path")
    tag = os.path.splitext(os.path.basename(texture))[0] if texture else "none"
    visual = (obs or {}).get("visual") or {}
    for key, label in (("camera_front", "front"), ("camera_ego", "wrist")):
        if key not in visual:
            continue
        try:
            frame = _as_uint8_rgb(visual[key][0])
        except Exception:
            continue
        name = f"scene{index:02d}_{label}_{tag}.png"
        Image.fromarray(frame).save(os.path.join(directory, name))


def setup_episode(env, scene_config: dict, scene_seed: int, scene_kind: str):
    """Set up the episode: every scene kind of this repository is a hedge."""
    obs = setup_episode_hedge(env, scene_config, scene_seed)
    _save_first_frames(obs, scene_config)
    return obs


def zero_robot_joints(env, tracker: "EpisodeTracker | None" = None):
    """Zero the robot joints and run 10 settle env.steps.

    If ``tracker`` is provided, its sim-time counter is advanced once per
    env.step so that the soft-reset window is properly accounted for in
    the episode duration and the timer-based metrics (stall, end-grace).
    """
    robot = env.unwrapped.scene["robot"]
    num_joints = robot.data.joint_pos.shape[1]
    zero_pos = torch.zeros((1, num_joints), device=env.unwrapped.device, dtype=torch.float32)
    joint_names = list(robot.data.joint_names)
    if "joint7" in joint_names:
        zero_pos[0, joint_names.index("joint7")] = 0.035
    if "joint8" in joint_names:
        zero_pos[0, joint_names.index("joint8")] = -0.035
    env_ids = torch.tensor([0], device=env.unwrapped.device, dtype=torch.int64)
    robot.write_joint_state_to_sim(zero_pos, torch.zeros_like(zero_pos), env_ids=env_ids)
    for _ in range(10):
        env.step(zero_pos)
        if tracker is not None:
            tracker.advance_step()


# ---------------------------------------------------------------------------
# Episode tracker (simplified)
# ---------------------------------------------------------------------------

class EpisodeTracker:
    """Track per-episode metrics: detachments, bucket landings, success latch.

    All recorded timestamps are simulation seconds, derived from the env step
    counter (advance_step() is called once per env.step). This keeps metrics
    reproducible across hardware that runs Isaac Lab faster or slower than
    real time. The episode "starts" at step 0 (set in start()) and ends
    when finish() is called.
    """

    # Env control rate is 30 Hz (decimation=4 over sim.dt=1/120; see
    # apple_picking_env_cfg.py). The dataset metadata reports fps=25 for the
    # *video* encoding, but the simulation step rate that matters here is 30.
    SIM_FPS: float = 30.0
    STEP_DT: float = 1.0 / SIM_FPS  # seconds per env.step

    def __init__(self, episode_idx: int, scene_config: dict):
        self.episode_idx = episode_idx
        self.apple_names = list(scene_config["apple_names"])
        self.target_names = list(scene_config.get("target_names", self.apple_names))
        self.total_targets = len(self.target_names)
        self.total_apples = len(self.apple_names)
        self._started: bool = False
        self.current_step: int = 0
        self.end_step: int | None = None
        self.soft_resets = 0
        self.detach_events: list[dict] = []
        self.end_reason = ""
        self._last_detach_step: int = 0
        self._stall_resets_since_target_progress = 0
        self._bucket_collected: set[str] = set()
        self._bucket_times: dict[str, float] = {}  # apple_name -> elapsed_s when first seen in bucket
        self._max_targets_in_bucket = 0
        # Home-pose tracking (EE-based). set_home_pose() is called once at the
        # start of each episode; update_ee_pose() is called per env step.
        # Hysteresis only; segmentation refinement (min-dwell, etc.) is left
        # to offline analysis from realized_ee in actions.npz.
        self.home_xyz: np.ndarray | None = None
        self._at_home: bool = True
        self._at_home_since_step: int | None = 0
        self._away_intervals: list[dict] = []
        self._cur_away_max_dpos: float = 0.0
        self._cur_away_leave_t: float = 0.0
        self._home_enter_thresh: float = 0.05  # m
        self._home_exit_thresh: float = 0.15   # m
        # End-grace bookkeeping: started when the "all targets done" condition
        # (0 attached + empty gripper) becomes true; resets if a new detach
        # flips it back to false. ``_all_done_stayed_at_home`` tracks whether
        # the EE was at home for the whole grace window (informational; not
        # part of the termination predicate).
        self._all_done_since_step: int | None = None
        self._all_done_stayed_at_home: bool | None = None
        # Soft-reset timestamps (elapsed_s) for offline correlation with detach
        # events and away intervals.
        self._soft_reset_times: list[float] = []
        self._task_success_latched = False
        self._task_success_latched_step: int | None = None

    def start(self):
        self._started = True
        self.current_step = 0
        self._last_detach_step = 0

    def advance_step(self) -> None:
        """Tick the simulation step counter. Called once per env.step."""
        self.current_step += 1

    @property
    def elapsed_s(self) -> float:
        return self.current_step * self.STEP_DT

    @property
    def time_since_last_detach_s(self) -> float:
        return (self.current_step - self._last_detach_step) * self.STEP_DT

    @property
    def targets_in_bucket(self) -> int:
        return sum(1 for n in self.target_names if n in self._bucket_collected)

    @property
    def distractors_in_bucket(self) -> int:
        """Apples in the basket that are not in target_names (= wrong picks)."""
        target_set = set(self.target_names)
        return sum(
            1 for n in self._bucket_collected
            if n in self.apple_names and n not in target_set
        )

    @property
    def attached_target_names(self) -> list[str]:
        attached = set(get_attached_names(base_cfg))
        return [n for n in self.target_names if n in attached]

    @property
    def missing_from_bucket_names(self) -> list[str]:
        return [n for n in self.target_names if n not in self._bucket_collected]

    @property
    def task_success(self) -> bool:
        return self._task_success_latched

    @property
    def time_to_first_success_s(self) -> float | None:
        if self._task_success_latched_step is None:
            return None
        return self._task_success_latched_step * self.STEP_DT

    @property
    def stall_resets_since_target_progress(self) -> int:
        return self._stall_resets_since_target_progress

    def check_detach(self):
        detached = get_detached_names(base_cfg)
        known = {e["apple"] for e in self.detach_events}
        new_detached = [n for n in detached if n not in known]
        if not new_detached:
            return
        now_s = round(self.elapsed_s, 2)
        target_set = set(self.target_names)
        had_target = False
        for name in new_detached:
            is_target = name in target_set
            self.detach_events.append({
                "apple": name,
                "time_s": now_s,
                "is_target": is_target,
            })
            had_target = had_target or is_target
            label = "target" if is_target else "distractor"
            detail(f"{name!r} detached at t={now_s:.1f}s [{label}]")
        if had_target:
            self._last_detach_step = self.current_step
            self._stall_resets_since_target_progress = 0

    def update_bucket_state(self):
        inside = get_apples_in_bucket(base_cfg, detached_only=True)
        inside_names = set(inside.keys())
        target_set = set(self.target_names)
        newly = sorted(inside_names - self._bucket_collected)
        now_s = round(self.elapsed_s, 2)
        for name in newly:
            self._bucket_collected.add(name)
            self._bucket_times[name] = now_s
            label = "target" if name in target_set else "distractor"
            detail(f"{name!r} in the basket at t={now_s:.1f}s [{label}]")

        cur_targets = self.targets_in_bucket
        if cur_targets > self._max_targets_in_bucket:
            self._max_targets_in_bucket = cur_targets

        if (not self._task_success_latched
                and cur_targets >= self.total_targets
                and self.total_targets > 0):
            self._task_success_latched = True
            self._task_success_latched_step = self.current_step
            detail(f"every target in the basket at t={self.elapsed_s:.1f}s "
                   f"({self.total_targets}/{self.total_targets})")

    def finalize_bucket_count(self):
        """Final single-frame position check (no settle requirement)."""
        inside = get_apples_in_bucket(base_cfg, detached_only=True)
        now_s = round(self.elapsed_s, 2)
        for name in inside:
            if name not in self._bucket_collected:
                self._bucket_collected.add(name)
                self._bucket_times.setdefault(name, now_s)
        cur = self.targets_in_bucket
        if cur > self._max_targets_in_bucket:
            self._max_targets_in_bucket = cur
        if (not self._task_success_latched
                and cur >= self.total_targets
                and self.total_targets > 0):
            self._task_success_latched = True
            self._task_success_latched_step = self.current_step

    def record_soft_reset(self):
        self.soft_resets += 1
        self._last_detach_step = self.current_step
        self._stall_resets_since_target_progress += 1
        self._soft_reset_times.append(round(self.elapsed_s, 2))

    def set_home_pose(self, xyz) -> None:
        """Record the canonical home EE position for this episode."""
        self.home_xyz = np.asarray(xyz, dtype=np.float32).reshape(3)
        self._at_home = True
        self._at_home_since_step = self.current_step
        self._away_intervals = []

    def update_all_done_state(self, all_done: bool) -> None:
        """Maintain the end-grace timer + stayed-at-home flag.

        Called once per env step from the main loop with ``all_done`` =
        (no attached targets AND gripper empty). When all_done flips True
        we record the current step; while it stays True we monitor whether
        the EE stays at home. If it flips back False (e.g. a new detach
        happens during the wait) the timer is cleared.
        """
        if all_done:
            if self._all_done_since_step is None:
                self._all_done_since_step = self.current_step
                self._all_done_stayed_at_home = bool(self._at_home)
            elif not self._at_home:
                self._all_done_stayed_at_home = False
        else:
            self._all_done_since_step = None
            self._all_done_stayed_at_home = None

    @property
    def all_done_dwell_s(self) -> float:
        if self._all_done_since_step is None:
            return 0.0
        return (self.current_step - self._all_done_since_step) * self.STEP_DT

    def update_ee_pose(self, current_xyz) -> None:
        """Update at-home state machine. Called once per env step.

        Each closed away-interval is also tagged with the apples that landed
        in the bucket during the interval (``apples_dropped``) and a boolean
        ``successful_pick``: an away-and-back trip counts as a real pick only
        when at least one apple ended up in the basket during the trip.
        """
        if self.home_xyz is None or current_xyz is None:
            return
        arr = np.asarray(current_xyz, dtype=np.float32).reshape(3)
        dpos = float(np.linalg.norm(arr - self.home_xyz))
        now = self.elapsed_s
        if self._at_home:
            if dpos > self._home_exit_thresh:
                self._at_home = False
                self._at_home_since_step = None
                self._cur_away_leave_t = now
                self._cur_away_max_dpos = dpos
        else:
            if dpos > self._cur_away_max_dpos:
                self._cur_away_max_dpos = dpos
            if dpos < self._home_enter_thresh:
                self._at_home = True
                self._at_home_since_step = self.current_step
                apples_dropped = sorted(
                    n for n, t in self._bucket_times.items()
                    if self._cur_away_leave_t <= t <= now
                )
                self._away_intervals.append({
                    "leave_t": round(self._cur_away_leave_t, 2),
                    "enter_t": round(now, 2),
                    "duration_s": round(now - self._cur_away_leave_t, 2),
                    "max_dpos": round(self._cur_away_max_dpos, 3),
                    "apples_dropped": apples_dropped,
                    "successful_pick": bool(apples_dropped),
                })

    def finish(self, reason: str):
        self.end_step = self.current_step
        self.end_reason = reason
        # Close the currently-open away interval if the episode ended with
        # the EE still away from home. Without this, a final pick made on
        # the last away trip (e.g. apple landed in bucket but the run
        # timed out before the robot returned home) would be invisible to
        # `median_pick_to_bucket_s` / `median_pick_to_home_s`, since they
        # require the bucket time to fall within a closed interval. The
        # close is marked ``open_at_end`` so offline tools can flag it.
        if (not self._at_home
                and self.home_xyz is not None
                and self._cur_away_leave_t is not None):
            now_s = round(self.elapsed_s, 2)
            apples_dropped = sorted(
                n for n, t in self._bucket_times.items()
                if self._cur_away_leave_t <= t <= now_s
            )
            self._away_intervals.append({
                "leave_t": round(self._cur_away_leave_t, 2),
                "enter_t": now_s,
                "duration_s": round(now_s - self._cur_away_leave_t, 2),
                "max_dpos": round(self._cur_away_max_dpos, 3),
                "apples_dropped": apples_dropped,
                "successful_pick": bool(apples_dropped),
                "open_at_end": True,
            })


def _configure_env_control_rate(env_cfg, *, log_prefix: str = "[EVAL]") -> float | None:
    actual_hz = configure_env_control_rate(
        env_cfg,
        env_control_hz=args_cli.env_control_hz,
        env_decimation=args_cli.env_decimation,
    )
    sim_dt = float(env_cfg.sim.dt)
    decimation = int(env_cfg.decimation)
    EpisodeTracker.SIM_FPS = float(actual_hz)
    EpisodeTracker.STEP_DT = 1.0 / float(actual_hz)
    print(
        f"{log_prefix} env control timing: sim.dt={sim_dt:.6f}s "
        f"decimation={decimation} control_hz={actual_hz:.2f}",
        flush=True,
    )
    return actual_hz


# ---------------------------------------------------------------------------
# Policy action mapping
# ---------------------------------------------------------------------------

def policy_action_to_sim(action_7: torch.Tensor, qmin_8, qmax_8, device) -> torch.Tensor:
    """Map a 7D leader-space policy action to the 8D sim joint command.

    Applies the optional ``--tune gripper_clamp_close_below/_value`` override
    first: below the threshold, the commanded gripper position is replaced
    outright rather than left to the policy.
    """
    a7 = action_7.squeeze()
    if a7.shape[-1] != 7:
        raise ValueError(f"Unsupported policy action dim={a7.shape[-1]}")
    if _GRIPPER_CLAMP_BELOW is not None and _GRIPPER_CLAMP_VALUE is not None:
        a7 = a7.clone()
        if float(a7[6].item()) < _GRIPPER_CLAMP_BELOW:
            a7[6] = _GRIPPER_CLAMP_VALUE
    return map_leader_to_sim_logical(a7, qmin_8, qmax_8, device)


def detect_policy_format(pretrained_dir: str, override: str = "auto") -> str:
    """Return 'ee' or 'joint'. 'auto' inspects train_config.json's dataset name."""
    if override in ("ee", "joint"):
        return override
    train_cfg_path = os.path.join(pretrained_dir, "train_config.json")
    try:
        with open(train_cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return "joint"
    repo_id = (cfg.get("dataset") or {}).get("repo_id", "") or ""
    repo_id = str(repo_id).lower()
    if repo_id.endswith("_ee") or repo_id.endswith("-ee") or "_ee_" in repo_id or "-ee-" in repo_id or "/ee" in repo_id:
        return "ee"
    job_name = str(cfg.get("job_name", "")).lower()
    if "_ee" in job_name or "-ee" in job_name:
        return "ee"
    return "joint"


def ee_action_to_sim(
    action_7: torch.Tensor,
    *,
    ik_solver: PiperEEIK,
    q_seed_urdf_6: np.ndarray,
    qmin_8: torch.Tensor,
    qmax_8: torch.Tensor,
    device,
    rpy_override: np.ndarray | None = None,
    ee_ref: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Map an EE policy action (7D or 10D) to a sim 8D joint command via IK.

    Action layout, 7D: [ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw, gripper.pos];
    10D: [ee.x, ee.y, ee.z, r1x, r1y, r1z, r2x, r2y, r2z, gripper.pos] -- the two
    rotation columns of ``ee_frame.rot6d`` (``ee_ref`` de-references them from
    R_REF); the matrix goes straight to ``solve_R``, no Euler extraction anywhere.
    gripper.pos is leader-normalized [0, 100] (matches dataset).

    By default the IK target uses the policy's full RPY; when
    ``ik_solver.free_yaw`` is True (default) the yaw row is dropped from the
    task Jacobian, so the policy's xyz + roll + pitch are tracked and the
    solver picks a yaw that minimizes joint motion from the seed.

    Pass ``rpy_override`` to bypass the policy orientation entirely (e.g.
    pin roll/pitch to the reset pose); the override is used as the full
    target RPY (the yaw component still depends on ``free_yaw``).
    """
    a7 = action_7.detach().cpu().numpy().reshape(-1)
    if a7.shape[0] not in (7, 10):
        raise ValueError(f"EE policy action must be 7D (rpy) or 10D (rot6d), got {a7.shape[0]}")
    target_pos = a7[:3].astype(np.float64)
    gripper_leader = float(a7[-1])
    if a7.shape[0] == 10 and rpy_override is None:
        target_R = rot6d_to_world_R(a7[3:9].astype(np.float64), ref=ee_ref)
        q_urdf_6, info = ik_solver.solve_R(target_pos, target_R, q_seed_urdf_6)
        leader_6 = urdf_rad_to_leader_6(q_urdf_6)
        leader_7 = np.empty(7, dtype=np.float32)
        leader_7[:6] = leader_6.astype(np.float32)
        leader_7[6] = np.clip(gripper_leader, 0.0, 100.0)
        leader_7_t = torch.from_numpy(leader_7).to(device=qmin_8.device, dtype=torch.float32)
        return map_leader_to_sim_logical(leader_7_t, qmin_8, qmax_8, device), info
    if rpy_override is not None:
        target_rpy = np.asarray(rpy_override, dtype=np.float64).reshape(3)
    else:
        target_rpy = a7[3:6].astype(np.float64)

    if ee_ref and rpy_override is None:
        # Policy emitted RPY relative to R_REF: de-reference to a world rotation
        # matrix and solve directly, so the runtime never re-extracts Euler
        # angles near the gimbal lock. (rpy_override is already world-frame.)
        target_R = ref_rpy_to_world_R(target_rpy)
        q_urdf_6, info = ik_solver.solve_R(target_pos, target_R, q_seed_urdf_6)
    else:
        q_urdf_6, info = ik_solver.solve(target_pos, target_rpy, q_seed_urdf_6)

    leader_6 = urdf_rad_to_leader_6(q_urdf_6)
    leader_7 = np.empty(7, dtype=np.float32)
    leader_7[:6] = leader_6.astype(np.float32)
    leader_7[6] = np.clip(gripper_leader, 0.0, 100.0)
    leader_7_t = torch.from_numpy(leader_7).to(device=qmin_8.device, dtype=torch.float32)
    sim_action = map_leader_to_sim_logical(leader_7_t, qmin_8, qmax_8, device)
    return sim_action, info


def _get_policy_queue_size(policy) -> int | None:
    """How many actions are still queued, or None if that cannot be read.

    Different policy classes expose the action queue under different
    attribute names, so this tries them in turn instead of assuming one.
    """
    action_queue = getattr(policy, "_action_queue", None)
    try:
        return len(action_queue)
    except Exception:
        pass

    queues = getattr(policy, "_queues", None)
    if not isinstance(queues, dict):
        return None
    if "action" in queues:
        try:
            return len(queues["action"])
        except Exception:
            return None
    for value in queues.values():
        try:
            return len(value)
        except Exception:
            continue
    return None


def _find_relative_action_step(pipeline):
    """Return the *enabled* RelativeActionsProcessorStep inside a processor pipeline, else None.

    Relative-action SmolVLA checkpoints predict a chunk
    of offsets relative to the chunk-start state s0; the paired AbsoluteActionsProcessorStep
    reconstructs absolute = relative + relative_step._last_state. Under chunked inference the
    per-step preprocessor re-caches the current state, so reconstruction drifts by
    (state_k - s0). We return this step so the eval loop can freeze _last_state to s0 for the
    whole chunk (OpenPI semantics). Matches the instance paired into the postprocessor.
    """
    for step in getattr(pipeline, "steps", None) or []:
        if type(step).__name__ == "RelativeActionsProcessorStep" and getattr(step, "enabled", False):
            return step
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _run_time_budget_state() -> tuple[bool, float]:
    """Return (exceeded, elapsed_s) for the whole-run --time_budget_s.

    elapsed_s is wall-clock since process start; exceeded is always False
    when no budget was requested.
    """
    elapsed = time.monotonic() - _RUN_STARTED_MONO
    if args_cli.time_budget_s is None:
        return False, elapsed
    return elapsed >= float(args_cli.time_budget_s), elapsed


def _load_completed_episodes(csv_path: str) -> tuple[list[dict], set[tuple[int, int]]]:
    """Read a previous run's episodes_simple.csv for --resume.

    Returns (rows, completed) where completed is {(scene_index, repeat)},
    both 1-based exactly as stored in the CSV. Rows are kept verbatim so the
    final CSV contains them unchanged. load_error stub rows are dropped: they
    mean the checkpoint never loaded, so those episodes must be re-run.
    A malformed row is dropped too; its episode simply re-runs.
    """
    rows: list[dict] = []
    completed: set[tuple[int, int]] = set()
    if not os.path.exists(csv_path):
        return rows, completed
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row["scene_index"]), int(row["repeat"]))
            except (KeyError, TypeError, ValueError):
                continue
            if str(row.get("end_reason", "")).startswith("load_error:"):
                continue
            if key in completed:
                continue  # defensive: never carry duplicates forward
            rows.append(row)
            completed.add(key)
    return rows, completed


@dataclass(frozen=True)
class _EvalRig:
    """Everything an episode needs that does not change between episodes.

    Frozen on purpose: an episode reads these and must not rebind them. The
    policy bundle is stable per checkpoint, the rest for the whole run.
    """
    env: object
    device: object
    qmin_8: object
    qmax_8: object
    ee_fk: object
    ee_ik: object
    _arm_delay_buf: object
    results_dir: object
    screenshots_dir: object
    failed_scenes_path: object
    failed_by_idx: object
    simple_rows: object
    policy: object
    preprocessor: object
    postprocessor: object
    policy_format: object
    # Which orientation representation the EE policy expects: "rpy" or "rot6d".
    # It travels on the rig for the same reason policy_format does -- the episode
    # runner is a module-level function and cannot see main()'s locals.
    ee_rot: object
    policy_name: object
    ckpt_step_name: object
    # Fixed initial noise (--tune fixed_noise_path) already on the device, or None.
    fixed_noise: object = None


def _throttle_engine_consumer(rtc_engine, obs_for_engine, policy_step_idx: int):
    """Hold the simulation still while the engine refills its action queue.

    On the target hardware a chunk arrives within the tick budget. On a slower
    GPU it does not, and an evaluation that just kept stepping would measure
    the development machine rather than the policy. So the caller blocks here
    until the queue is back above the post-delay watermark or a new chunk has
    merged, which is what freezing sim time during inference looks like from
    the outside. Only active under ``--tune rtc_simulated_delay_ticks``, and
    it gives up after ``rtc_block_timeout_s`` rather than hanging the run.

    The observation is republished while waiting, so the inference that
    eventually fires sees the current state and not the one it started from.

    Under ``--tune rtc_delay_file`` the delay is drawn per inference and
    counted in env steps: the consumer steps while the chunk in flight is not
    yet due -- on the old chunk, or starved (holding) once the queue runs dry,
    as the robot does -- and is held still only when the drawn delay has
    elapsed and the inference is still running, or at a cold start.
    """
    if getattr(args_cli, "rtc_delay_file", ""):
        if (getattr(rtc_engine, "_action_queue", None) is None
                or not hasattr(rtc_engine, "merge_count")):
            return
        merges_at_start = rtc_engine.merge_count
        waiting_since = time.monotonic()
        while not rtc_engine.failed:
            try:
                queued = rtc_engine._action_queue.qsize()
            except Exception:
                queued = 0
            pending = rtc_engine.simulated_delay_pending()
            if pending is not None:
                if pending[0] < pending[1]:
                    return
            elif queued > 0:
                return
            if rtc_engine.merge_count > merges_at_start:
                return
            if time.monotonic() - waiting_since > args_cli.rtc_block_timeout_s:
                say(f"engine: block timeout at step={policy_step_idx} "
                    f"(qsize={queued}, merge_count={rtc_engine.merge_count}); proceeding")
                return
            time.sleep(0.005)
            rtc_engine.notify_observation(obs_for_engine)
        return
    if (args_cli.rtc_simulated_delay_ticks is None
            or getattr(rtc_engine, "_action_queue", None) is None
            or not hasattr(rtc_engine, "merge_count")):
        return
    watermark = max(0, args_cli.rtc_queue_threshold
                    - args_cli.rtc_simulated_delay_ticks)
    merges_at_start = rtc_engine.merge_count
    waiting_since = time.monotonic()
    while not rtc_engine.failed:
        try:
            queued = rtc_engine._action_queue.qsize()
        except Exception:
            queued = 0
        merges_now = rtc_engine.merge_count

        # An engine that models the delay itself reports how much of it has
        # been consumed; while it still owes delay and has something queued,
        # the right move is to keep stepping, not to wait.
        pending_fn = getattr(rtc_engine, "simulated_delay_pending", None)
        if callable(pending_fn):
            try:
                pending = pending_fn()
            except Exception:
                pending = None
            if pending is not None and pending[0] < pending[1] and queued > 0:
                return

        if queued > watermark or merges_now > merges_at_start:
            return
        if time.monotonic() - waiting_since > args_cli.rtc_block_timeout_s:
            say(f"engine: block timeout at step={policy_step_idx} "
                f"(qsize={queued}, merge_count={merges_now}); proceeding")
            return
        time.sleep(0.005)
        rtc_engine.notify_observation(obs_for_engine)


def _sync_hold(env, hold_action, n_steps: int, tracker, moving_apple_vel):
    """Synchronous-pause hold: send ``hold_action`` for ``n_steps`` env steps.

    The world keeps advancing (and the moving apple keeps drifting) while the
    synchronous policy is busy re-inferring. Returns the last observation.
    """
    obs = None
    for _ in range(int(n_steps)):
        obs, _, _, _, _ = env.step(hold_action)
        if (args_cli.apple_velocity_reapply
                and any(abs(v) > 1e-6 for v in moving_apple_vel)):
            apply_apple_velocity(
                env, args_cli.moving_apple_name,
                *moving_apple_vel,
            )
        tracker.advance_step()
        tracker.check_detach()
        tracker.update_bucket_state()
    return obs


def _freeze_relative_chunk_state(policy, preprocessor) -> None:
    """Reconstruct a relative action chunk against the state it was predicted from.

    A relative VLA predicts its whole 40-action chunk as offsets from the
    state at the start of the chunk, and only re-plans once the queue empties.
    The postprocessor, though, rebuilds ``absolute = relative + _last_state``,
    and the per-step preprocessor has just overwritten ``_last_state`` with the
    current state -- so every action after the first drifts by
    ``state_k - s0``. Latching s0 at the chunk boundary and restoring it for
    the rest of the chunk removes that drift, and leaves ``n_action_steps``
    alone so the model still runs once per chunk. The relative step is located
    once and cached on the policy.
    """
    step = getattr(policy, "_eval_relative_step", False)
    if step is False:
        step = _find_relative_action_step(preprocessor)
        policy._eval_relative_step = step
        if step is not None:
            say("relative actions: reconstruction state frozen at chunk "
                "boundaries (absolute = relative + chunk-start state)")
    if step is None:
        return
    queued = _get_policy_queue_size(policy)
    if queued is None or queued == 0:      # a new chunk starts this step
        state = step._last_state
        step._frozen_chunk_state = (
            state.clone() if isinstance(state, torch.Tensor) else state
        )
    elif getattr(step, "_frozen_chunk_state", None) is not None:
        step._last_state = step._frozen_chunk_state


def _write_episode_video(frames, *, global_ep: int, scene_idx: int,
                         rep_idx: int) -> None:
    """Write one episode's mp4 to --video_dir. No frames, no file."""
    if args_cli.video_dir is None or not frames:
        return
    try:
        import cv2
        os.makedirs(args_cli.video_dir, exist_ok=True)
        path = os.path.join(
            args_cli.video_dir,
            f"ep{global_ep:03d}_scene{scene_idx + 1:02d}_rep{rep_idx + 1:02d}.mp4",
        )
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.video_fps,
            (width, height),
        )
        for frame in frames:
            writer.write(frame[..., ::-1])   # RGB -> BGR
        writer.release()
        say(f"wrote video {path} ({len(frames)} frames)")
    except Exception as exc:
        warn(f"video write error: {exc}")


def _harvest_failed_scene(tracker, scene, failed_by_idx, *, scene_idx,
                          scene_seed, scene_file, scene_kind, task_prompt,
                          policy_name, ckpt_step_name, failed_scenes_path,
                          collected, end_reason) -> None:
    """Record this scene in failed_scenes.json if the policy did not clear it.

    An episode failed when it ended without every target apple in the basket.
    Distractor-only scenes (no targets at all) never latch success and are
    excluded: there is nothing there to fail.

    One entry per unique scene, merged across repeats and rewritten after
    every episode, so a killed run still leaves a usable harvest. The entry is
    a full, reproducible scene with the appearance seed pinned, which is what
    ``dagger_collect.py --scenes_file`` needs to replay the same failure.
    """
    if tracker.total_targets <= 0 or tracker.task_success:
        return
    record = failed_by_idx.get(scene_idx)
    if record is None:
        record = dict(scene)
        record["source_scene_index"] = int(scene_idx)
        record["appearance_seed"] = int(scene_seed)
        record["instruction"] = task_prompt
        record["eval_failure"] = {
            "policy": policy_name,
            "checkpoint": ckpt_step_name,
            "scene_file": os.path.basename(scene_file),
            "repeats_total": int(args_cli.num_repeats),
            "repeats_failed": 0,
            "end_reasons": [],
            "min_collected": int(collected),
            "total_targets": int(tracker.total_targets),
            "missing_from_bucket": [],
        }
        failed_by_idx[scene_idx] = record
        say(f"export: scene {scene_idx + 1} failed ({end_reason}) -> "
            f"{failed_scenes_path} ({len(failed_by_idx)} unique)")
    failure = record["eval_failure"]
    failure["repeats_failed"] = int(failure["repeats_failed"]) + 1
    failure["end_reasons"].append(end_reason)
    failure["min_collected"] = min(int(failure["min_collected"]), int(collected))
    failure["missing_from_bucket"] = list(tracker.missing_from_bucket_names)
    save_scenes_json(
        failed_scenes_path,
        list(failed_by_idx.values()),
        scene_type=scene_kind,
        source="eval_policy:export_failed_scenes",
        extra_metadata={
            "policy": policy_name,
            "checkpoint": ckpt_step_name,
            "source_scene_file": scene_file,
            "stall_timeout_s": float(args_cli.stall_timeout_s),
            "max_total_resets": int(args_cli.max_total_resets),
            "failure_criterion": "episode ended without all targets in basket",
        },
    )


@dataclass
class _SoftResetHandshake:
    """State of a soft reset that a stall asked for but cannot run yet.

    Resetting the arm while the gripper still holds an apple would teleport
    the fruit home with it, so the reset waits until the gripper has been open
    for ``soft_reset_release_hold_s``.
    """

    pending: bool = False
    released_at: float | None = None


def _check_end_grace(tracker, env) -> tuple[bool, str | None]:
    """Is every target dealt with, and has the grace window run out?

    Every target is gone -- picked or lost -- and the gripper is empty: the
    episode waits ``end_grace_s`` before ending, so a late apple rolling into
    the basket still counts. It ends as ``all_in_bucket`` when every target
    made it and ``fallen`` when one did not. Once task success has latched the
    gripper tau is ignored: the apples are already in the basket, and a tau
    spike from the gripper brushing it must not restart the window.
    ``stayed_at_home_after_done`` is recorded during the window but does not
    gate it.
    """
    all_done = (
        len(tracker.attached_target_names) == 0
        and (
            tracker.task_success
            or get_gripper_contact_tau(env)
            <= args_cli.gripper_release_tau_threshold
        )
    )
    tracker.update_all_done_state(all_done)
    if tracker.all_done_dwell_s >= args_cli.end_grace_s:
        return all_done, ("all_in_bucket" if tracker.task_success else "fallen")
    return all_done, None


def _service_stall(stall: _SoftResetHandshake, tracker, env, elapsed, soft_reset):
    """Advance the stall machinery one step.

    Returns ``(obs, end_reason)``: a fresh observation when a soft reset ran
    and the caller must adopt it, and ``"stall_limit"`` when the next reset
    would exceed a budget. Both are None on an ordinary step.

    The reset caps end on the Nth *attempt*, not after the Nth reset:
    ``max_consecutive_stall_resets=N`` performs N-1 resets since the last bit
    of progress and ends the episode on the Nth, and ``max_total_resets``
    counts the same way over the whole episode.
    """
    threshold = args_cli.gripper_release_tau_threshold

    if stall.pending:
        if stall.released_at is None:
            if get_gripper_contact_tau(env) <= threshold:
                stall.released_at = tracker.elapsed_s
        elif (tracker.elapsed_s - stall.released_at
                >= args_cli.soft_reset_release_hold_s):
            stall.pending = False
            stall.released_at = None
            return soft_reset(), None
        return None, None

    if tracker.time_since_last_detach_s < args_cli.stall_timeout_s:
        return None, None

    tau = get_gripper_contact_tau(env)
    detail(f"stall at t={elapsed:.1f}s "
           f"remaining_attached={tracker.attached_target_names} tau={tau:.3f}")
    if (args_cli.max_consecutive_stall_resets > 0
            and tracker.stall_resets_since_target_progress + 1
            >= args_cli.max_consecutive_stall_resets):
        return None, "stall_limit"
    if (args_cli.max_total_resets > 0
            and tracker.soft_resets + 1 >= args_cli.max_total_resets):
        return None, "stall_limit"
    if tau > threshold:
        stall.pending = True
        stall.released_at = None
        return None, None
    return soft_reset(), None


# Rolling window of what both cameras saw, so a detach can be looked at in
# context instead of through the single frame that follows it. Reset per episode
# by _reset_detach_clip_buffer(); only filled when --detach_clip_frames > 0.
_DETACH_CLIP_BUFFER: "collections.deque" = collections.deque()
_DETACH_CLIP_PENDING: list = []


def _reset_detach_clip_buffer():
    """Start a fresh window. Called at the top of every episode."""
    _DETACH_CLIP_BUFFER.clear()
    _DETACH_CLIP_PENDING.clear()


def _detach_clip_frames_from(obs):
    """The two camera frames this step, as uint8 RGB, or None when absent."""
    visual = (obs or {}).get("visual") or {}
    out = {}
    for key, label in (("camera_ego", "wrist"), ("camera_front", "front")):
        if key in visual:
            try:
                out[label] = _as_uint8_rgb(visual[key][0])
            except Exception:
                pass
    return out


def _write_detach_clip_frame(directory, offset, tau, frames):
    """One frame of a clip: <offset><sign>_tauNNNN_<camera>.png."""
    from PIL import Image as PILImage
    for label, array in frames.items():
        PILImage.fromarray(array).save(os.path.join(
            directory, f"{offset:+04d}_tau{int(round(tau * 100)):04d}_{label}.png"))


def _service_detach_clips(*, env, obs, results_dir):
    """Append this step to the window and finish any clip still collecting.

    Runs every step, before the detach check, so the buffer already holds the
    frames that precede an event by the time the event is seen.
    """
    span = int(getattr(args_cli, "detach_clip_frames", 0) or 0)
    if span <= 0:
        return
    if _DETACH_CLIP_BUFFER.maxlen != span:
        # deque maxlen is immutable: rebuild once, keeping what we have.
        kept = list(_DETACH_CLIP_BUFFER)[-span:]
        _DETACH_CLIP_BUFFER.clear()
        _DETACH_CLIP_BUFFER.extend(kept)
    tau = float(get_gripper_contact_tau(env))
    frames = _detach_clip_frames_from(obs)
    if len(_DETACH_CLIP_BUFFER) >= span:
        _DETACH_CLIP_BUFFER.popleft()
    _DETACH_CLIP_BUFFER.append((tau, frames))
    for pending in list(_DETACH_CLIP_PENDING):
        try:
            _write_detach_clip_frame(pending["dir"], pending["next"], tau, frames)
        except Exception as exc:
            print(f"[detach_clip] {type(exc).__name__}: {exc}")
            _DETACH_CLIP_PENDING.remove(pending)
            continue
        pending["next"] += 1
        if pending["next"] > span:
            _DETACH_CLIP_PENDING.remove(pending)


def _open_detach_clip(results_dir, global_ep, event, tau, held):
    """Flush the preceding window for one event and arm the frames after it."""
    span = int(getattr(args_cli, "detach_clip_frames", 0) or 0)
    if span <= 0:
        return
    directory = os.path.join(
        results_dir, "detach_clips",
        f"ep{global_ep:03d}_t{event['time_s']:06.1f}_{event['apple']}_"
        f"{'held' if held else 'lost'}",
    )
    os.makedirs(directory, exist_ok=True)
    window = list(_DETACH_CLIP_BUFFER)
    for index, (frame_tau, frames) in enumerate(window):
        try:
            _write_detach_clip_frame(directory, index - len(window), frame_tau, frames)
        except Exception as exc:
            print(f"[detach_clip] {type(exc).__name__}: {exc}")
            return
    _DETACH_CLIP_PENDING.append({"dir": directory, "next": 1})


def _capture_detach_evidence(new_events, *, env, obs, results_dir, global_ep):
    """Save the pictures that explain a detach, for the events just recorded.

    Three independent diagnostics, all about target apples only:

    - ``--no_capture_lost_detaches`` turns off the perspective shot taken when
      the gripper is empty at the moment the apple came off the stem, which is
      what a ``fallen`` episode looks like from outside.
    - ``--capture_detach_ego`` adds the wrist view the policy itself saw, named
      with the contact tau so held and lost grasps sort apart.
    - ``--detach_clip_frames N`` saves the N frames either side, both cameras,
      with each frame's tau in its name. The single-frame diagnostics above read
      tau one step after the apple has left the stem, which cannot separate a
      grasp that slipped from a fruit that was knocked off while being missed:
      tau may have peaked an instant earlier. The clip shows that history.
    """
    targets = [event for event in new_events if event.get("is_target")]
    if not targets:
        return
    tau = get_gripper_contact_tau(env)
    held = tau > args_cli.gripper_release_tau_threshold

    for event in targets:
        _open_detach_clip(results_dir, global_ep, event, tau, held)

    if args_cli.capture_lost_detaches and not held:
        lost_dir = os.path.join(results_dir, "lost_detaches")
        os.makedirs(lost_dir, exist_ok=True)
        for event in targets:
            capture_eval_screenshot("perspective", os.path.join(
                lost_dir,
                f"ep{global_ep:03d}_t{event['time_s']:06.1f}_{event['apple']}.png",
            ))

    if args_cli.capture_detach_ego:
        ego_dir = os.path.join(results_dir, "detach_ego")
        os.makedirs(ego_dir, exist_ok=True)
        for event in targets:
            try:
                from PIL import Image as PILImage
                frame = _as_uint8_rgb(obs["visual"]["camera_ego"][0])
                PILImage.fromarray(frame).save(os.path.join(
                    ego_dir,
                    f"ep{global_ep:03d}_t{event['time_s']:06.1f}_"
                    f"{'held' if held else 'lost'}_"
                    f"tau{int(round(tau * 100)):04d}_{event['apple']}.png",
                ))
            except Exception as exc:
                warn(f"detach_ego save failed: {exc}")


def _as_uint8_rgb(frame) -> "np.ndarray":
    """Camera tensor or array -> RGB uint8, whatever scale it arrived in."""
    array = (frame.detach().cpu().numpy() if hasattr(frame, "detach")
             else np.asarray(frame))[..., :3]
    if array.dtype == np.uint8:
        return array
    if float(array.max()) <= 1.0:
        array = array * 255.0
    return array.clip(0, 255).astype(np.uint8)


def _create_rtc_engine(policy, preprocessor, postprocessor, *, env,
                       policy_format: str, task_prompt: str):
    """Build the QP-RTC inference engine from the tuning table.

    Two places need one: the per-checkpoint setup in ``main()`` and the
    recovery path in ``_run_one_episode`` that rebuilds an engine whose thread
    died mid-battery. Both build it here, with the same arguments; ``fps``
    follows the control rate, which ``--tune env_control_hz`` can move.
    """
    engine, _hw_features = _engine_setup(
        policy, preprocessor, postprocessor,
        use_qp=args_cli.use_qp_rtc,
        execution_horizon=args_cli.rtc_execution_horizon,
        queue_threshold=args_cli.rtc_queue_threshold,
        prefix_attention_schedule=args_cli.rtc_prefix_attention_schedule,
        max_guidance_weight=args_cli.rtc_max_guidance_weight,
        qp_v_max_deg_s=args_cli.qp_v_max_deg_s,
        qp_lambda_a=args_cli.qp_lambda_a,
        qp_lambda_j=args_cli.qp_lambda_j,
        qp_action_unit=args_cli.qp_action_unit,
        qp_rate_hz=args_cli.qp_rate_hz,
        qp_strict_anchor=args_cli.qp_strict_anchor,
        fps=float(EpisodeTracker.SIM_FPS),
        task_prompt=task_prompt,
        device=str(env.unwrapped.device),
        dump_dir=args_cli.rtc_dump_dir,
        input_action_space=("ee" if policy_format == "ee" else "joint"),
        img_hw=(256, 256),
        simulated_delay_ticks=args_cli.rtc_simulated_delay_ticks,
        target_chunk_size=args_cli.rtc_chunk_size,
        runtime_blend_steps=args_cli.rtc_runtime_blend_steps,
    )
    if args_cli.rtc_delay_file:
        engine.set_delay_sampler(
            delay_distribution.EmpiricalDelay.from_file(args_cli.rtc_delay_file))
    if args_cli.rtc_guidance_delay_ticks is not None:
        engine.set_guidance_delay_override(args_cli.rtc_guidance_delay_ticks)
    if _FIXED_NOISE is not None:
        if not hasattr(engine, "set_fixed_noise"):
            raise RuntimeError("fixed_noise_path: this RTC engine does not accept a fixed noise")
        engine.set_fixed_noise(_FIXED_NOISE)
    return engine


def _run_one_episode(rig: _EvalRig, rtc_engine, global_ep, scene, scene_file, scene_idx, scene_kind, scene_seed, scenes, task_prompt, rep_idx):
    """Run one episode: set the scene up, drive the policy, write the results.

    The loop is: read the scene, act, then check three ways the episode can
    end -- the time limit, the end-grace window once every target has been
    dealt with (``all_in_bucket`` or ``fallen``), and the stall budget
    (``stall_limit``). Every step goes through either the QP-RTC engine or the
    raw synchronous policy, depending on ``--inference_mode``.

    On the way out it appends the CSV row, dumps the event timeline, saves a
    basket screenshot, and -- under ``--export_failed_scenes`` -- adds a
    failing scene to the harvest.

    ``rtc_engine`` and ``global_ep`` are returned because both are in/out: a
    failed engine is torn down here for the next episode to rebuild, and the
    episode counter is incremented here.
    """
    _reset_detach_clip_buffer()
    env = rig.env
    device = rig.device
    qmin_8 = rig.qmin_8
    qmax_8 = rig.qmax_8
    ee_fk = rig.ee_fk
    ee_ik = rig.ee_ik
    _arm_delay_buf = rig._arm_delay_buf
    results_dir = rig.results_dir
    screenshots_dir = rig.screenshots_dir
    failed_scenes_path = rig.failed_scenes_path
    failed_by_idx = rig.failed_by_idx
    simple_rows = rig.simple_rows
    policy = rig.policy
    preprocessor = rig.preprocessor
    postprocessor = rig.postprocessor
    policy_format = rig.policy_format
    policy_name = rig.policy_name
    ckpt_step_name = rig.ckpt_step_name

    global_ep += 1
    inference_seed = (scene_seed + rep_idx) & 0xFFFFFFFF

    say(f"ep {global_ep} start  ckpt={ckpt_step_name} "
        f"scene {scene_idx + 1}/{len(scenes)} "
        f"repeat {rep_idx + 1}/{args_cli.num_repeats}")

    tracker = EpisodeTracker(global_ep - 1, scene)
    end_reason = "timeout"
    policy_step_idx = 0
    last_engine_action_7 = None   # per-episode QP-RTC hold-fallback
    _last_sim_action = None       # per-episode sync_pause_ticks hold
    _sync_pause_draw = None       # per-episode sync_pause_file sequence
    if args_cli.sync_pause_file:
        _sync_pause_draw = delay_distribution.EmpiricalDelay.from_file(args_cli.sync_pause_file)
        _sync_pause_draw.reseed(delay_distribution.episode_entropy(
            args_cli.seed, scene_idx, scene_seed, rep_idx, delay_distribution.STREAM_SYNC))

    try:
        obs = setup_episode(env, scene, scene_seed, scene_kind)
        seed_eval_randomness(inference_seed)
        # Moving-apple test: inject constant velocity on target apple.
        _moving_apple_vel = (
            float(args_cli.apple_velocity_x),
            float(args_cli.apple_velocity_y),
            float(args_cli.apple_velocity_z),
        )
        if any(abs(v) > 1e-6 for v in _moving_apple_vel):
            # Relax stem translation so anchor-drift can move
            # the apple beyond the normal 1 cm joint limit.
            relax_apple_stem_translation(limit_m=1.5)
            say(f"moving-apple: {args_cli.moving_apple_name} "
                f"v=({_moving_apple_vel[0]:.3f}, "
                f"{_moving_apple_vel[1]:.3f}, "
                f"{_moving_apple_vel[2]:.3f}) m/s, "
                f"stem_limit=1.5 m, drift applied per step")
            # always reapply per step (drift via anchor needs it)
            args_cli.apple_velocity_reapply = True
        # Per-episode video frame buffer (perspective cam).
        _video_frames: list[np.ndarray] = []
        if rtc_engine is not None:
            # If the engine failed in the previous episode,
            # tear it down and recreate: its thread/queue
            # state is unrecoverable.
            if rtc_engine.failed:
                warn("engine: previous episode marked "
                     "engine as failed; recreating before this "
                     "episode")
                try:
                    rtc_engine.stop()
                except Exception as _ex:
                    warn(f"engine: stop() error: {_ex}")
                rtc_engine = _create_rtc_engine(
                    policy, preprocessor, postprocessor, env=env,
                    policy_format=policy_format, task_prompt=task_prompt,
                )
                warn(f"engine: recreated: failed={rtc_engine.failed}")
            # Pause then reset to clear any in-flight chunks,
            # then publish fresh post-setup obs before resuming.
            rtc_engine.pause()
            rtc_engine.reset()
            if hasattr(rtc_engine, "clear_last_commanded"):
                rtc_engine.clear_last_commanded()
            if args_cli.rtc_delay_file:
                # same delays for the same --seed, scene and repeat, run after run
                rtc_engine.reseed_delay_sampler(delay_distribution.episode_entropy(
                    args_cli.seed, scene_idx, scene_seed, rep_idx,
                    delay_distribution.STREAM_RTC))
            try:
                _tau0 = get_gripper_contact_tau(env)
            except Exception:
                _tau0 = 0.0
            _fresh = _engine_obs(obs, qmin_8, qmax_8, device, contact_tau=_tau0,
                                 input_action_space=("ee" if policy_format == "ee" else "joint"),
                                 fk_solver=ee_fk if policy_format == "ee" else None)
            rtc_engine.notify_observation(_fresh)
            rtc_engine.resume()
        elif hasattr(policy, "begin_episode"):
            # remote policy: hand it this episode's inference seed, as an in-process
            # policy gets it from seed_eval_randomness(inference_seed) above
            policy.begin_episode(inference_seed)
        else:
            policy.reset()

        # EE-mode: log the post-reset EE pose for context.
        # The IK uses the policy's xyz+roll+pitch each step;
        # the only smoothing is the null-space bias toward
        # the current joints + per-joint step cap.
        if policy_format == "ee":
            q_init = current_q_urdf_6(obs, qmin_8, qmax_8, device)
            ee_init_pose = ee_fk.compute(q_init)
            detail(f"EE reset pose: pos={np.round(ee_init_pose[:3]*1000, 1)} mm "
                   f"rpy={np.round(np.degrees(ee_init_pose[3:]), 1)} deg")

        # Optional reset screenshot
        if args_cli.save_reset_screenshots:
            reset_path = os.path.join(
                screenshots_dir,
                f"reset_ep{global_ep:02d}.png",
            )
            capture_eval_screenshot("perspective", reset_path)

        tracker.start()

        # Set canonical home EE pose for this episode.
        # Robot is at rest after env.reset() + 40 settle steps
        # inside setup_episode, so initial obs == home pose.
        if ee_fk is not None:
            try:
                _q_urdf_6 = current_q_urdf_6(obs, qmin_8, qmax_8, device)
                _home_ee = ee_fk.compute(_q_urdf_6).astype(np.float32)
                tracker.set_home_pose(_home_ee[:3])
            except Exception as _e:
                warn(f"could not set home pose: {_e}")

        stall = _SoftResetHandshake()

        while simulation_app.is_running():
            elapsed = tracker.elapsed_s

            if elapsed >= args_cli.episode_duration_s:
                end_reason = "timeout"
                break

            _service_detach_clips(env=env, obs=obs, results_dir=results_dir)
            _n_detach_before = len(tracker.detach_events)
            tracker.check_detach()
            _capture_detach_evidence(
                tracker.detach_events[_n_detach_before:],
                env=env, obs=obs, results_dir=results_dir, global_ep=global_ep,
            )
            tracker.update_bucket_state()

            all_done, end_grace_reason = _check_end_grace(tracker, env)
            if end_grace_reason is not None:
                end_reason = end_grace_reason
                break

            # While there is still work to do, a stall may ask for a reset.
            # Once all_done is true, end-grace owns the ending and a reset
            # would achieve nothing.
            if not all_done:
                def _soft_reset():
                    return _do_soft_reset(
                        env, policy, tracker, preprocessor, postprocessor,
                        qmin_8=qmin_8, qmax_8=qmax_8, device=device,
                        rtc_engine=rtc_engine, policy_format=policy_format,
                        ee_fk=ee_fk,
                    )

                reset_obs, stall_reason = _service_stall(
                    stall, tracker, env, elapsed, _soft_reset,
                )
                if reset_obs is not None:
                    obs = reset_obs
                    # The arm is back home: a sync pause must not hold the
                    # pre-reset command (it drove the arm back to the stuck
                    # pose). Like at the episode start, the first chunk after
                    # the reset has no pause.
                    _last_sim_action = None
                if stall_reason is not None:
                    end_reason = stall_reason
                    break

            policy_step_idx += 1
            action_7 = None

            if rtc_engine is not None:
                # --- QP-RTC engine branch ---------------
                try:
                    _tau_now = get_gripper_contact_tau(env)
                except Exception:
                    _tau_now = 0.0
                _obs_for_engine = _engine_obs(
                    obs, qmin_8, qmax_8, device, contact_tau=_tau_now,
                    input_action_space=("ee" if policy_format == "ee" else "joint"),
                    fk_solver=ee_fk if policy_format == "ee" else None,
                )
                # Engine reads self._task once at init; re-stamp per scene.
                if getattr(rtc_engine, "_task", None) != task_prompt:
                    rtc_engine._task = task_prompt
                rtc_engine.notify_observation(_obs_for_engine)
                _throttle_engine_consumer(rtc_engine, _obs_for_engine,
                                          policy_step_idx)
                if rtc_engine.failed:
                    warn(f"engine: failed after step={policy_step_idx}, "
                         "ending episode")
                    end_reason = "engine_failure"
                    break
                _action_cmd = rtc_engine.get_action(None)
                if _action_cmd is None:
                    # Starvation (cold start or queue empty). Send a safe
                    # action depending on policy preference.
                    if (args_cli.rtc_starvation_action == "hold"
                            and last_engine_action_7 is not None):
                        sim_action = policy_action_to_sim(
                            last_engine_action_7, qmin_8, qmax_8,
                            env.unwrapped.device,
                        )
                    else:
                        sim_action = torch.zeros(
                            8,
                            device=env.unwrapped.device,
                            dtype=torch.float32,
                        )
                    action_7 = None  # mark starved for downstream gating
                else:
                    action_7 = _action_cmd.detach().to(
                        device=qmin_8.device, dtype=torch.float32,
                    )
                    sim_action = policy_action_to_sim(
                        action_7, qmin_8, qmax_8, env.unwrapped.device,
                    )
                    last_engine_action_7 = action_7
            else:
                # sync_pause_ticks / sync_pause_file: a truly
                # synchronous policy stalls while it re-infers.
                # At a chunk boundary (action queue empty) hold
                # the last commanded action for N env steps;
                # the world keeps advancing (the moving apple
                # drifts). sync_pause_obs='after' re-infers on
                # the drifted obs; 'before' infers on the
                # boundary obs and runs that chunk after the
                # hold, as a synchronous arm with latency N does.
                _pause_n = 0
                if ((args_cli.sync_pause_ticks > 0 or _sync_pause_draw is not None)
                        and _last_sim_action is not None
                        and _get_policy_queue_size(policy) == 0):
                    _pause_n = (_sync_pause_draw.draw() if _sync_pause_draw is not None
                                else int(args_cli.sync_pause_ticks))
                    if global_ep <= 1:
                        say(f"sync_pause: hold "
                            f"{_pause_n} @ step "
                            f"{policy_step_idx}")
                if _pause_n > 0 and args_cli.sync_pause_obs == "after":
                    obs = _sync_hold(env, _last_sim_action.unsqueeze(0), _pause_n,
                                     tracker, _moving_apple_vel)
                if policy_format == "ee":
                    global _EE_CONVENTION_ANNOUNCED
                    if not _EE_CONVENTION_ANNOUNCED:
                        # Say out loud which orientation convention is assumed.
                        # `ref_rpy` and plain `rpy` have the same shape and the same
                        # column names, so a checkpoint trained on one and evaluated
                        # under the other is not detectable from the data -- it just
                        # scores badly. The dataset records its choice in
                        # info.json["ee_orientation"] (convert_joint_to_ee.py); this
                        # runtime cannot read the checkpoint's, so it states its own.
                        say(f"EE orientation convention: "
                            f"{'R_REF-relative' if args_cli.ee_ref else 'world'} "
                            f"(--tune ee_ref={'true' if args_cli.ee_ref else 'false'}). "
                            f"A checkpoint trained on a `ref_rpy` dataset needs "
                            f"ee_ref=true, and mismatching them fails silently.")
                        _EE_CONVENTION_ANNOUNCED = True
                    batch = extract_policy_obs_ee(
                        obs, task_prompt, qmin_8, qmax_8, device,
                        fk_solver=ee_fk, env=env,
                        ee_ref=args_cli.ee_ref,
                        ee_rot=rig.ee_rot,
                    )
                else:
                    batch = extract_policy_obs(
                        obs, task_prompt, qmin_8, qmax_8, device, env=env,
                    )
                _adapt_policy_image_keys(batch, obs, policy)
                processed = preprocessor(batch)
                _freeze_relative_chunk_state(policy, preprocessor)
                action = fixed_noise.select_action(policy, processed, rig.fixed_noise)
                if _pause_n > 0 and args_cli.sync_pause_obs == "before":
                    # the chunk was planned on the boundary obs; it runs after the hold
                    obs = _sync_hold(env, _last_sim_action.unsqueeze(0), _pause_n,
                                     tracker, _moving_apple_vel)
                result = postprocessor(action)
                if isinstance(result, dict):
                    action_7 = result.get("action", result.get("actions"))
                else:
                    action_7 = result
                if isinstance(action_7, torch.Tensor):
                    action_7 = action_7.detach().to(
                        device=qmin_8.device, dtype=torch.float32
                    )
                else:
                    action_7 = torch.as_tensor(
                        action_7, device=qmin_8.device, dtype=torch.float32
                    )
                if policy_format == "ee":
                    q_seed = current_q_urdf_6(obs, qmin_8, qmax_8, device)
                    sim_action, ik_info = ee_action_to_sim(
                        action_7,
                        ik_solver=ee_ik,
                        q_seed_urdf_6=q_seed,
                        qmin_8=qmin_8,
                        qmax_8=qmax_8,
                        device=env.unwrapped.device,
                        ee_ref=args_cli.ee_ref,
                    )
                    if (policy_step_idx == 1
                            or ik_info["capped"]
                            or (not ik_info["converged"]
                                and policy_step_idx % 50 == 0)):
                        detail(
                            f"IK step={policy_step_idx} "
                            f"iters={ik_info['iters']} "
                            f"pos_err={ik_info['pos_err']*1000:.1f}mm "
                            f"rot_err={np.degrees(ik_info['rot_err']):.2f}deg "
                            f"max_dq={np.degrees(ik_info['max_abs_delta']):.2f}deg "
                            f"conv={ik_info['converged']} "
                            f"capped={ik_info['capped']}")
                else:
                    sim_action = policy_action_to_sim(action_7, qmin_8, qmax_8,
                                                      env.unwrapped.device)
            actions = torch.zeros(
                (1, 8), device=env.unwrapped.device, dtype=torch.float32
            )
            actions[0] = sim_action
            _last_sim_action = actions[0].detach().clone()
            if args_cli.arm_transport_delay_ticks and args_cli.arm_transport_delay_ticks > 0:
                # Motor transport delay: arm executes action[t-D] (real CAN/firmware lag).
                if policy_step_idx <= 1:
                    _arm_delay_buf.clear()
                _arm_delay_buf.append(actions.clone())
                if len(_arm_delay_buf) > args_cli.arm_transport_delay_ticks:
                    _delayed_action = _arm_delay_buf.pop(0)
                else:
                    _delayed_action = _arm_delay_buf[0]
                obs, _, _, _, _ = env.step(_delayed_action)
            else:
                obs, _, _, _, _ = env.step(actions)
            # Moving-apple test: re-apply velocity each step if requested
            # (physics damping slows it down otherwise).
            if (args_cli.apple_velocity_reapply
                    and any(abs(v) > 1e-6 for v in _moving_apple_vel)):
                apply_apple_velocity(
                    env, args_cli.moving_apple_name, *_moving_apple_vel,
                )
            # Video recording: capture perspective frame.
            if args_cli.video_dir is not None:
                _vf = get_eval_camera_frame(args_cli.video_camera)
                if _vf is not None:
                    _video_frames.append(_vf)
            # QP-RTC: tell the engine which 7D command was actually
            # commanded, so the next chunk's QP anchor is exact.
            if (rtc_engine is not None
                    and action_7 is not None
                    and hasattr(rtc_engine, "notify_last_commanded_action")):
                rtc_engine.notify_last_commanded_action(action_7)
            # Advance sim clock (1 step = 1/SIM_FPS s = 1/30 s).
            tracker.advance_step()
            # Compute realized EE pose once per step; it feeds
            # the tracker's home-pose state machine.
            _real_ee = None
            if ee_fk is not None:
                try:
                    _q_urdf_6 = current_q_urdf_6(obs, qmin_8, qmax_8, device)
                    _real_ee = ee_fk.compute(_q_urdf_6).astype(np.float32)
                except Exception:
                    _real_ee = None
            if _real_ee is not None:
                tracker.update_ee_pose(_real_ee[:3])
        else:
            # simulation_app stopped; treat as user quit
            end_reason = "sim_exit"

        tracker.update_bucket_state()
        tracker.finalize_bucket_count()
        tracker.finish(end_reason)

        _write_episode_video(_video_frames, global_ep=global_ep,
                             scene_idx=scene_idx, rep_idx=rep_idx)

        basket_path = os.path.join(
            screenshots_dir, f"basket_ep{global_ep:02d}.png",
        )
        capture_eval_screenshot("basket_topdown", basket_path)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        import traceback

        end_reason = f"episode_error:{type(exc).__name__}"
        warn(f"episode {global_ep} raised at step {policy_step_idx}: {exc!r}")
        traceback.print_exc()
        tracker.finish(end_reason)
        raise

    collected = max(
        tracker._max_targets_in_bucket,
        tracker.targets_in_bucket,
    )
    simple_rows.append(_episode_csv_row(
        tracker,
        global_ep=global_ep,
        scene_idx=scene_idx,
        rep_idx=rep_idx,
        ckpt_step_name=ckpt_step_name,
        collected=collected,
        end_reason=end_reason,
    ))
    if args_cli.export_failed_scenes:
        _harvest_failed_scene(
            tracker, scene, failed_by_idx,
            scene_idx=scene_idx, scene_seed=scene_seed, scene_file=scene_file,
            scene_kind=scene_kind, task_prompt=task_prompt,
            policy_name=policy_name, ckpt_step_name=ckpt_step_name,
            failed_scenes_path=failed_scenes_path,
            collected=collected, end_reason=end_reason,
        )
    _dump_episode_events_json(
        results_dir, tracker,
        global_ep=global_ep,
        scene_idx=scene_idx,
        rep_idx=rep_idx,
        ckpt_step_name=ckpt_step_name,
        scene_kind=scene_kind,
        task_prompt=task_prompt,
        end_reason=end_reason,
    )
    say(f"ep {global_ep} done   {collected}/{tracker.total_targets} apples  "
        f"{end_reason}  {tracker.elapsed_s:.0f}s  "
        f"{tracker.soft_resets} reset(s)")
    # Incremental CSV write so partial runs are still usable
    _write_simple_csv(
        os.path.join(results_dir, "episodes_simple.csv"),
        simple_rows,
    )

    return rtc_engine, global_ep


_EE_CONVENTION_ANNOUNCED = False


def main():
    """Run the whole battery: every checkpoint x scene file x scene x repeat.

    One Isaac environment is built once and reused; each checkpoint is loaded
    into it in turn, and its results are written under
    ``<output_dir>/<policy>/<checkpoint>/<scene set>/``. ``episodes_simple.csv``
    is rewritten after every episode, so an interrupted run is still readable
    and ``--resume`` can pick it up. A checkpoint that fails to load does not
    stop the battery: it fills its slice of the grid with ``load_error`` rows.

    The run ends when the grid is exhausted, when ``--time_budget_s`` runs out
    between episodes, or when the simulator is closed. Either way the closing
    block stops the inference engine, releases the policy, and prints the
    summary of everything that finished.
    """
    checkpoints = _PREFLIGHT_CHECKPOINTS
    scene_files = _PREFLIGHT_SCENE_FILES
    scenes_per_file = _PREFLIGHT_SCENES
    scene_kind = _PREFLIGHT_SCENE_KIND
    output_dir = _PREFLIGHT_OUTPUT_DIR
    say(f"{len(checkpoints)} checkpoint(s): "
        f"{[os.path.basename(c) for c in checkpoints]}")
    for sf, scenes, _root_meta in scenes_per_file:
        say(f"Loaded {len(scenes)} scenes from {sf}")

    scene_inputs_path = os.path.join(output_dir, "scene_inputs.txt")
    with open(scene_inputs_path, "w") as f:
        for sf in scene_files:
            f.write(sf + "\n")
    say(f"scene_inputs.txt -> {scene_inputs_path}")

    # Derive the policy name inside the per-checkpoint loop so each model writes
    # to its own `<output_dir>/<policy_name>/<step>/<scene_stem>/` subtree.

    # --- Environment: all scene files were validated as the same task kind ---
    task_id = resolve_task(scene_kind)["gym_id"]

    # Single-env evaluator: setup, cameras, apple/bucket tracking, action
    # dispatch, and outputs all target env_0.
    env_cfg = parse_env_cfg(
        task_id,
        device=args_cli.device,
        num_envs=1,
        use_fabric=True,
    )
    _configure_env_control_rate(env_cfg)
    # Apple scales are drawn by a *startup* event from the module-level
    # APPLE_RNG (an unseeded np.random.default_rng()), which neither
    # seed_eval_randomness nor the scene appearance_seed can reach, so
    # apple sizes would differ between otherwise-identical runs. Rebind it
    # from --seed before env creation so scene JSONs reproduce fully.
    base_cfg.APPLE_RNG = np.random.default_rng(int(args_cli.seed) & 0xFFFFFFFF)
    # Disable the ground-color non-repeat constraint for eval: it forces
    # consecutive resets (= a scene's N repeats) to use *different* colors,
    # breaking repeat-identity (3 repeats -> 3 deterministic-but-different colors).
    # Off => a scene's repeats share the same scene_seed-derived color.
    base_cfg.RANDOM_CONFIG.ground_color_avoid_repeat = False
    env = gym.make(task_id, cfg=env_cfg)
    obs, _ = env.reset()
    device = str(env.unwrapped.device)
    qmin_8, qmax_8 = read_sim_joint_limits_logical(env)
    say(f"Environment created: {task_id}")

    # Optional runtime arm-gain override for sim-to-real dynamics matching.
    # Persists across env.reset() (gains live in the PhysX drive, not joint state).
    if args_cli.arm_damping_override is not None or args_cli.arm_stiffness_override is not None:
        _robot = env.unwrapped.scene["robot"]
        _arm_ids, _ = _robot.find_joints(["joint[1-6]"])
        _arm_ids_t = torch.tensor(_arm_ids, device=_robot.device)
        if args_cli.arm_stiffness_override is not None:
            _robot.write_joint_stiffness_to_sim(
                torch.full((1, len(_arm_ids)), float(args_cli.arm_stiffness_override), device=_robot.device),
                joint_ids=_arm_ids_t)
        if args_cli.arm_damping_override is not None:
            _robot.write_joint_damping_to_sim(
                torch.full((1, len(_arm_ids)), float(args_cli.arm_damping_override), device=_robot.device),
                joint_ids=_arm_ids_t)
        say(f"arm gains override: stiffness={args_cli.arm_stiffness_override} "
            f"damping={args_cli.arm_damping_override}")

    # FIFO for the opt-in arm transport delay (tuning key arm_transport_delay_ticks); cleared per episode.
    _arm_delay_buf: list = []
    if args_cli.arm_transport_delay_ticks and args_cli.arm_transport_delay_ticks > 0:
        say(f"arm transport delay = {args_cli.arm_transport_delay_ticks} ticks "
            f"(~{args_cli.arm_transport_delay_ticks/30*1000:.0f} ms @30Hz)")

    create_eval_cameras(env)
    init_eval_render_products()

    # --- EE-mode helpers (lazy: instantiated only if any checkpoint is EE) ---
    ee_fk: PiperFK | None = None
    ee_ik: PiperEEIK | None = None

    # Eager-init FK: always needed for home-pose tracking in the tracker.
    try:
        ee_fk = PiperFK()
        say("PiperFK initialized for home-pose tracking")
    except Exception as _e:
        warn(f"could not init PiperFK: {_e}")

    # --- Iterate: checkpoint x scene_file x scene x repeat ---
    policy = None
    preprocessor = None
    postprocessor = None
    policy_format = "joint"
    rtc_engine = None
    # Why the run ended: None while episodes may still start; "time_budget"
    # once --time_budget_s stops the run. Reported in the finalize block.
    run_exit_reason: str | None = None

    try:
        for ckpt_path in checkpoints:
            ckpt_step_name = os.path.basename(ckpt_path.rstrip("/"))
            # This is per-checkpoint: mixed-policy evals must not share result
            # subtrees when step names happen to match.
            policy_name = checkpoint_output_key(ckpt_path)[0]
            print(flush=True)
            say(f"--- checkpoint {policy_name}/{ckpt_step_name} "
                + "-" * 20)

            # Tear down the previous QP-RTC engine (if any) before releasing
            # the policy it's bound to: the engine thread holds references.
            if rtc_engine is not None:
                try:
                    rtc_engine.stop()
                except Exception as _ex:
                    warn(f"prev engine.stop() error: {_ex}")
                rtc_engine = None
            if policy is not None:
                policy, preprocessor, postprocessor = release_policy_resources(
                    policy, preprocessor, postprocessor
                )

            load_error: str | None = None
            policy_format = "joint"
            ee_rot = "rpy"
            fixed_noise_dev = None
            try:
                policy, preprocessor, postprocessor, _policy_config = load_policy(
                    ckpt_path, device,
                )
                if _FIXED_NOISE is not None:
                    fixed_noise.check_noise_for_policy(_FIXED_NOISE, policy)
                    fixed_noise_dev = _FIXED_NOISE.to(device=device, dtype=torch.float32).contiguous()
                    say(f"Fixed initial noise active on {ckpt_step_name}: every chunk starts "
                        f"from {_FIXED_NOISE_PATH}")
                policy_format = detect_policy_format(
                    str(checkpoint_pretrained_dir(ckpt_path)), args_cli.policy_format
                )
                say(f"Policy format = {policy_format}")
                # 6-D orientation checkpoints carry an 11-D state (xyz + two rotation
                # columns + gripper.pos + tau); RPY ones 8-D. Read it off the policy
                # config rather than the dataset name.
                try:
                    _sdim = int(policy.config.input_features["observation.state"].shape[0])
                except Exception:
                    _sdim = 8
                ee_rot = "rot6d" if (policy_format == "ee" and _sdim == 11) else "rpy"
                if policy_format == "ee":
                    say(f"EE orientation representation = {ee_rot} (state dim {_sdim})")
                if args_cli.n_action_steps is not None:
                    n_steps = int(args_cli.n_action_steps)
                    chunk_size = int(getattr(policy.config, "chunk_size", n_steps))
                    if n_steps < 1 or n_steps > chunk_size:
                        raise ValueError(
                            f"tuning key n_action_steps must be in [1, chunk_size={chunk_size}], "
                            f"got {n_steps}"
                        )
                    old_steps = getattr(policy.config, "n_action_steps", None)
                    if hasattr(policy.config, "n_action_steps"):
                        policy.config.n_action_steps = n_steps
                    model = getattr(policy, "model", None)
                    model_cfg = getattr(model, "config", None)
                    if model_cfg is not None and hasattr(model_cfg, "n_action_steps"):
                        model_cfg.n_action_steps = n_steps
                    say(f"n_action_steps override: {old_steps} -> {n_steps} "
                        f"(chunk_size={chunk_size})")
                if (args_cli.use_rtc or args_cli.use_qp_rtc) and args_cli.rtc_chunk_size is not None:
                    target_chunk = int(args_cli.rtc_chunk_size)
                    if target_chunk <= 0:
                        raise ValueError(f"tuning key rtc_chunk_size must be positive, got {target_chunk}")
                    old_chunk = getattr(policy.config, "chunk_size", None)
                    old_steps = getattr(policy.config, "n_action_steps", None)
                    if hasattr(policy.config, "chunk_size"):
                        policy.config.chunk_size = target_chunk
                    if hasattr(policy.config, "n_action_steps"):
                        policy.config.n_action_steps = target_chunk
                    model = getattr(policy, "model", None)
                    model_cfg = getattr(model, "config", None)
                    if model_cfg is not None:
                        if hasattr(model_cfg, "chunk_size"):
                            model_cfg.chunk_size = target_chunk
                        if hasattr(model_cfg, "n_action_steps"):
                            model_cfg.n_action_steps = target_chunk
                    say(f"RTC chunk override: chunk_size {old_chunk} -> {target_chunk}, "
                        f"n_action_steps {old_steps} -> {target_chunk}")
                if policy_format == "ee":
                    if ee_fk is None:
                        ee_fk = PiperFK()
                    if ee_ik is None:
                        ee_ik = PiperEEIK(
                            free_yaw=bool(args_cli.ee_yaw_free),
                            null_space_weight=float(args_cli.ee_null_space_weight),
                            max_joint_step=float(args_cli.ee_max_joint_step),
                            null_space_target=str(args_cli.ee_null_space_target),
                        )
                        say(f"PiperEEIK ready (free_yaw={ee_ik.free_yaw}, "
                            f"null_space_weight={ee_ik.null_space_weight}, "
                            f"null_space_target={ee_ik.null_space_target}, "
                            f"max_joint_step={ee_ik.max_joint_step:.3f} rad, "
                            f"max_iters={ee_ik.max_iters})")

                # --- QP-RTC inference engine setup -------------------
                rtc_engine = None
                if args_cli.use_rtc or args_cli.use_qp_rtc:
                    if not _QP_RTC_AVAILABLE:
                        raise RuntimeError(
                            f"--inference_mode {args_cli.inference_mode} requested but qp_rtc package "
                            f"failed to import: {_qp_import_error!r}"
                        )
                    _input_space = "ee" if policy_format == "ee" else "joint"
                    say(f"Initializing QP-RTC engine "
                        f"(use_qp={args_cli.use_qp_rtc}, input_space={_input_space}, "
                        f"chunk_size={args_cli.rtc_chunk_size}, "
                        f"runtime_blend={args_cli.rtc_runtime_blend_steps}, "
                        f"exec_horizon={args_cli.rtc_execution_horizon}, "
                        f"queue_threshold={args_cli.rtc_queue_threshold}, "
                        f"la={args_cli.qp_lambda_a}, lj={args_cli.qp_lambda_j}, "
                        f"v_max={args_cli.qp_v_max_deg_s})")
                    rtc_engine = _create_rtc_engine(
                        policy, preprocessor, postprocessor, env=env,
                        policy_format=policy_format,
                        # The per-scene instruction is republished inside the
                        # episode loop, so the engine starts without one.
                        task_prompt="",
                    )
                    say(f"QP-RTC engine ready: type={type(rtc_engine).__name__} "
                        f"ready={rtc_engine.ready} failed={rtc_engine.failed}")
            except Exception as exc:
                import traceback
                traceback.print_exc()
                load_error = str(exc)
                warn(f"ERROR loading checkpoint: {exc}")

            for scene_file, scenes, _root_meta in scenes_per_file:
                stem = scene_file_output_key(scene_file)
                results_dir = os.path.join(
                    output_dir, policy_name, ckpt_step_name, stem,
                )
                screenshots_dir = os.path.join(results_dir, "screenshots")
                os.makedirs(screenshots_dir, exist_ok=True)

                simple_rows: list[dict] = []
                # --export_failed_scenes: one reproducible config per unique
                # failing scene (deduped across repeats), written incrementally
                # so a SIGINT-killed run still leaves a usable harvest.
                failed_by_idx: dict[int, dict] = {}
                failed_scenes_path = os.path.join(results_dir, "failed_scenes.json")

                # --resume: reload finished episodes and skip their (scene,
                # repeat) pairs below. Their rows stay in simple_rows so the
                # incremental rewrite keeps them in the final CSV.
                resume_completed: set[tuple[int, int]] = set()
                if args_cli.resume:
                    _resume_csv = os.path.join(results_dir, "episodes_simple.csv")
                    _prev_rows, resume_completed = _load_completed_episodes(_resume_csv)
                    simple_rows.extend(_prev_rows)
                    if resume_completed:
                        say(f"resume: {len(resume_completed)} finished "
                            f"episode(s) found in {_resume_csv}; their (scene, "
                            f"repeat) pairs will be skipped.")
                    # Reload the failure harvest too, so a resumed
                    # --export_failed_scenes run keeps earlier failures
                    # instead of overwriting the JSON with only new ones.
                    if args_cli.export_failed_scenes and os.path.exists(failed_scenes_path):
                        try:
                            _prev_failed, _ = load_scenes_json(failed_scenes_path)
                            for _rec in _prev_failed:
                                _src_idx = _rec.get("source_scene_index")
                                if isinstance(_src_idx, int):
                                    failed_by_idx[_src_idx] = _rec
                            if failed_by_idx:
                                say(f"resume: kept {len(failed_by_idx)} "
                                    f"previously harvested failed scene(s) from "
                                    f"{failed_scenes_path}")
                        except Exception as _exc:
                            warn(f"resume: WARN: could not reload "
                                 f"{failed_scenes_path}: {_exc}")

                # Everything an episode needs that does not vary between episodes.
                _eval_rig = _EvalRig(
                    ee_rot=ee_rot,
                    env=env,
                    device=device,
                    qmin_8=qmin_8,
                    qmax_8=qmax_8,
                    ee_fk=ee_fk,
                    ee_ik=ee_ik,
                    _arm_delay_buf=_arm_delay_buf,
                    results_dir=results_dir,
                    screenshots_dir=screenshots_dir,
                    failed_scenes_path=failed_scenes_path,
                    failed_by_idx=failed_by_idx,
                    simple_rows=simple_rows,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    policy_format=policy_format,
                    policy_name=policy_name,
                    ckpt_step_name=ckpt_step_name,
                    fixed_noise=fixed_noise_dev,
                )

                if load_error is not None:
                    # Record one failed row per scene so the evaluation grid is visible
                    for scene_idx, scene in enumerate(scenes):
                        for rep_idx in range(args_cli.num_repeats):
                            if (scene_idx + 1, rep_idx + 1) in resume_completed:
                                continue
                            simple_rows.append(_episode_failure_csv_row(
                                scene,
                                scene_idx=scene_idx, rep_idx=rep_idx,
                                num_repeats=args_cli.num_repeats,
                                ckpt_step_name=ckpt_step_name,
                                load_error=load_error,
                            ))
                    _write_simple_csv(os.path.join(results_dir, "episodes_simple.csv"), simple_rows)
                    continue

                global_ep = 0
                for scene_idx, scene in enumerate(scenes):
                    scene_seed = compute_scene_seed(scene, args_cli.seed)
                    # Derive task instruction per-scene (required for policy)
                    scene_task_prompt = scene.get("instruction") or (
                        "Pick the red apples one by one and place them into the green basket"
                    )
                    task_prompt = scene_task_prompt
                    if task_prompt == "apple_picking_curobo":
                        warn(
                            "scene instruction uses the compatibility token "
                            "'apple_picking_curobo', which is not the "
                            "natural-language task the cuRobo dataset was "
                            "trained on. Put the exact training task string "
                            "in the scene JSON instead."
                        )

                    for rep_idx in range(args_cli.num_repeats):
                        if (scene_idx + 1, rep_idx + 1) in resume_completed:
                            # Consume the episode number: artifacts of the
                            # remaining episodes keep the exact ids an
                            # uninterrupted run would have given them.
                            global_ep += 1
                            continue
                        budget_hit, _elapsed_s = _run_time_budget_state()
                        if budget_hit:
                            say(f"TIME BUDGET reached: wall-clock "
                                f"{_elapsed_s:.0f}s >= --time_budget_s "
                                f"{float(args_cli.time_budget_s):.0f}s. Stopping "
                                f"cleanly before ckpt={ckpt_step_name} "
                                f"scene={scene_idx + 1}/{len(scenes)} "
                                f"repeat={rep_idx + 1}/{args_cli.num_repeats}; "
                                f"every finished episode is already in "
                                f"episodes_simple.csv.")
                            run_exit_reason = "time_budget"
                            break
                        rtc_engine, global_ep = _run_one_episode(
                            _eval_rig, rtc_engine, global_ep, scene, scene_file, scene_idx, scene_kind, scene_seed, scenes, task_prompt, rep_idx,
                        )

                        if not simulation_app.is_running():
                            break
                    if run_exit_reason is not None or not simulation_app.is_running():
                        break
                if run_exit_reason is not None or not simulation_app.is_running():
                    break
            if run_exit_reason is not None or not simulation_app.is_running():
                break
    finally:
        if run_exit_reason is None:
            run_exit_reason = (
                "completed" if simulation_app.is_running() else "sim_exit"
            )
        say(f"run_exit_reason={run_exit_reason} "
            f"wall_clock_s={time.monotonic() - _RUN_STARTED_MONO:.0f}")
        say(f"results in {output_dir}")
        try:
            print("\n" + write_summary(output_dir, title=output_dir))
        except Exception as _exc:      # a broken summary must not lose the run
            warn(f"could not write the run summary: {_exc}")
        # Stop the QP-RTC engine thread before releasing the policy, otherwise
        # the background loop may dereference a freed processor.
        try:
            if rtc_engine is not None:
                rtc_engine.stop()
                say("QP-RTC engine stopped.")
        except Exception as _ex:
            warn(f"engine.stop() error (non-fatal): {_ex}")
        if policy is not None:
            release_policy_resources(policy, preprocessor, postprocessor)
        env.close()
        # An exception on its way out: printed, and the run ends with its code (close() would end it with 0).
        app_exit.end_if_failing()
        say("Closing SimulationApp...")
        simulation_app.close()


def _do_soft_reset(
    env,
    policy,
    tracker: EpisodeTracker,
    preprocessor=None,
    postprocessor=None,
    *,
    qmin_8=None,
    qmax_8=None,
    device=None,
    rtc_engine=None,
    policy_format: str = "joint",
    ee_fk=None,
):
    """Zero the arm, reset the policy/engine, settle, and return a fresh obs.

    Called when a stall asks for a reset (see ``_service_stall``): parks the
    inference state (RTC engine or plain policy) so the next inference does
    not see the pre-reset scene, then holds the zeroed pose for 20 settle
    steps before resuming.
    """
    tracker.record_soft_reset()
    detail(f"soft reset #{tracker.soft_resets}")
    if rtc_engine is not None:
        # Pause the background thread so it doesn't generate chunks from the
        # transient settle observations.
        rtc_engine.pause()
    zero_robot_joints(env, tracker=tracker)
    if rtc_engine is not None:
        # engine.reset() internally calls policy.reset() + processors + queue.
        rtc_engine.reset()
        # Clear the QP anchor so pre-reset state cannot anchor the next chunk.
        if hasattr(rtc_engine, "clear_last_commanded"):
            rtc_engine.clear_last_commanded()
    elif policy is not None:
        policy.reset()
    if preprocessor is not None and hasattr(preprocessor, "reset") and rtc_engine is None:
        preprocessor.reset()
    if postprocessor is not None and hasattr(postprocessor, "reset") and rtc_engine is None:
        postprocessor.reset()

    # 20 settle env.steps after the joints have been zeroed. Advance the
    # tracker clock here too so the soft-reset window is accounted for in
    # duration_s and timer-based end conditions.
    obs = None
    for _ in range(20):
        obs, _, _, _, _ = env.step(
            torch.zeros((1, 8), device=env.unwrapped.device, dtype=torch.float32)
        )
        tracker.advance_step()
    if rtc_engine is not None and obs is not None and qmin_8 is not None:
        # Publish fresh settled state to the engine before resuming so the
        # first new inference operates on post-settle observations.
        try:
            tau_now = get_gripper_contact_tau(env)
        except Exception:
            tau_now = 0.0
        fresh = _engine_obs(obs, qmin_8, qmax_8, device, contact_tau=tau_now,
                            input_action_space=("ee" if policy_format == "ee" else "joint"),
                            fk_solver=ee_fk if policy_format == "ee" else None)
        rtc_engine.notify_observation(fresh)
        rtc_engine.resume()
    return obs


def _write_simple_csv(path: str, rows: list[dict]):
    if not rows:
        return

    def _grid_key(row: dict):
        # (scene, repeat) is the canonical grid order; values may be ints
        # (fresh rows) or strings (rows reloaded from CSV by --resume).
        try:
            return (int(row.get("scene_index", 0)), int(row.get("repeat", 0)))
        except (TypeError, ValueError):
            return (0, 0)

    ordered = sorted(rows, key=_grid_key)
    # Union of keys (first-seen order) so a resumed CSV with a slightly
    # different set of columns cannot crash the rewrite; missing cells stay empty.
    fieldnames: list[str] = []
    for row in ordered:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(ordered)


def _compute_pick_metrics(tracker: EpisodeTracker) -> dict:
    """Per-episode pick statistics. All times are sim seconds.

    - ``mean_pick_to_bucket_s``: avg detach_t → bucket_t over target apples
      that both detached and landed in the basket. Pure transport quality.
    - ``median_pick_to_bucket_s``: per target apple in basket, take the
      away_interval containing the drop, then duration = (bucket_t -
      window_start). ``window_start`` is the interval's leave_t, but if a
      soft reset fired in [leave_t, bucket_t] it shifts to the latest such
      reset (so the wasted pre-reset phase isn't double-counted, but the
      pick still contributes).
    - ``median_pick_to_home_s``: same target apples, full home→home cycle of
      the containing interval (leave_t → enter_t). Raw, no reset-shift.
    - ``num_picks_with_reset``: how many picks had ``window_start`` shifted.
    - ``num_failed_attempts``: pick groups (consecutive away_intervals with
      gap<2s merged) that ended with zero bucket drops.
    """
    target_set = set(tracker.target_names)
    target_detaches = sum(1 for e in tracker.detach_events if e.get("is_target"))
    distractor_detaches = sum(1 for e in tracker.detach_events if not e.get("is_target"))

    detach_time_by_name = {
        e["apple"]: float(e["time_s"])
        for e in tracker.detach_events
        if e.get("is_target") and e["apple"] in target_set
    }
    p2b_deltas = [
        float(bt) - detach_time_by_name[name]
        for name, bt in tracker._bucket_times.items()
        if name in detach_time_by_name and name in target_set
    ]
    mean_pick_to_bucket_s = (
        round(sum(p2b_deltas) / len(p2b_deltas), 2)
        if p2b_deltas else None
    )

    pick_to_bucket_durs: list[float] = []
    pick_to_home_durs: list[float] = []
    n_picks_with_reset = 0
    for apple_name, bucket_t in tracker._bucket_times.items():
        if apple_name not in target_set:
            continue
        containing = next(
            (iv for iv in tracker._away_intervals
             if iv["leave_t"] <= bucket_t <= iv["enter_t"]),
            None,
        )
        if containing is None:
            continue
        window_start = containing["leave_t"]
        relevant_resets = [
            rt for rt in tracker._soft_reset_times
            if window_start <= rt <= bucket_t
        ]
        if relevant_resets:
            window_start = max(relevant_resets)
            n_picks_with_reset += 1
        pick_to_bucket_durs.append(bucket_t - window_start)
        pick_to_home_durs.append(containing["enter_t"] - containing["leave_t"])

    GROUP_GAP_S = 2.0
    pick_groups: list[list[dict]] = []
    for iv in tracker._away_intervals:
        if pick_groups and (iv["leave_t"] - pick_groups[-1][-1]["enter_t"]) < GROUP_GAP_S:
            pick_groups[-1].append(iv)
        else:
            pick_groups.append([iv])
    n_failed_attempts = sum(
        1 for grp in pick_groups
        if not any(iv.get("successful_pick") for iv in grp)
    )

    def _med(xs: list[float]) -> float | None:
        return round(float(np.median(xs)), 2) if xs else None

    return {
        "target_detaches": int(target_detaches),
        "distractor_detaches": int(distractor_detaches),
        "mean_pick_to_bucket_s": mean_pick_to_bucket_s,
        "median_pick_to_bucket_s": _med(pick_to_bucket_durs),
        "median_pick_to_home_s": _med(pick_to_home_durs),
        "num_picks_with_reset": int(n_picks_with_reset),
        "num_failed_attempts": int(n_failed_attempts),
    }


def _episode_csv_row(
    tracker: EpisodeTracker,
    *,
    global_ep: int,
    scene_idx: int,
    rep_idx: int,
    ckpt_step_name: str,
    collected: int,
    end_reason: str,
) -> dict:
    ttfs = tracker.time_to_first_success_s
    if ttfs is not None:
        ttfs = round(ttfs, 2)
    return {
        "episode_num": global_ep,
        "scene_index": scene_idx + 1,
        "repeat": rep_idx + 1,
        "checkpoint": ckpt_step_name,
        "apples_collected": int(collected),
        "total_targets": int(tracker.total_targets),
        "all_collected": bool(tracker.task_success),
        "distractors_in_bucket": int(tracker.distractors_in_bucket),
        "num_resets": int(tracker.soft_resets),
        "duration_s": round(tracker.elapsed_s, 2),
        "time_to_first_success_s": ttfs,
        **_compute_pick_metrics(tracker),
        "stayed_at_home_after_done": tracker._all_done_stayed_at_home,
        "end_reason": end_reason,
    }


def _episode_failure_csv_row(
    scene: dict,
    *,
    scene_idx: int,
    rep_idx: int,
    num_repeats: int,
    ckpt_step_name: str,
    load_error: str,
) -> dict:
    """Stub row for checkpoints that failed to load; keeps the grid visible."""
    return {
        "episode_num": scene_idx * num_repeats + rep_idx + 1,
        "scene_index": scene_idx + 1,
        "repeat": rep_idx + 1,
        "checkpoint": ckpt_step_name,
        "apples_collected": 0,
        "total_targets": len(
            scene.get("target_names", scene.get("apple_names", []))
        ),
        "all_collected": False,
        "distractors_in_bucket": 0,
        "num_resets": 0,
        "duration_s": 0.0,
        "time_to_first_success_s": None,
        "target_detaches": 0,
        "distractor_detaches": 0,
        "mean_pick_to_bucket_s": None,
        "median_pick_to_bucket_s": None,
        "median_pick_to_home_s": None,
        "num_picks_with_reset": 0,
        "num_failed_attempts": 0,
        "stayed_at_home_after_done": None,
        "end_reason": f"load_error:{load_error[:40]}",
    }


def _dump_episode_events_json(
    results_dir: str,
    tracker: EpisodeTracker,
    *,
    global_ep: int,
    scene_idx: int,
    rep_idx: int,
    ckpt_step_name: str,
    scene_kind: str,
    task_prompt: str,
    end_reason: str,
) -> None:
    """Per-episode JSON with full detach/bucket/away-interval timeline.

    All timestamps are sim seconds; ``sim_fps`` and ``step_dt`` are written
    so offline tools are self-contained.
    """
    detach_dir = os.path.join(results_dir, "detach_events")
    os.makedirs(detach_dir, exist_ok=True)
    payload = {
        "episode_num": int(global_ep),
        "scene_index": int(scene_idx + 1),
        "repeat": int(rep_idx + 1),
        "checkpoint": ckpt_step_name,
        "scene_kind": scene_kind,
        "task_prompt": task_prompt,
        "apple_names": list(tracker.apple_names),
        "target_names": list(tracker.target_names),
        "total_targets": int(tracker.total_targets),
        "sim_fps": tracker.SIM_FPS,
        "step_dt": tracker.STEP_DT,
        "end_step": tracker.end_step,
        "duration_s": round(tracker.elapsed_s, 2),
        "end_reason": end_reason,
        "soft_resets": int(tracker.soft_resets),
        "soft_reset_times": list(tracker._soft_reset_times),
        "detach_events": list(tracker.detach_events),
        "bucket_times": dict(tracker._bucket_times),
        "home_xyz": (
            tracker.home_xyz.tolist()
            if tracker.home_xyz is not None else None
        ),
        "home_enter_thresh_m": tracker._home_enter_thresh,
        "home_exit_thresh_m": tracker._home_exit_thresh,
        "away_intervals": list(tracker._away_intervals),
        "stayed_at_home_after_done": tracker._all_done_stayed_at_home,
    }
    with open(os.path.join(detach_dir, f"ep{global_ep:03d}.json"), "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
