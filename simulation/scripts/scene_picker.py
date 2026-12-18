#!/usr/bin/env python3
"""
Scene picker for curated checkpoint-evaluation scenes.

No teleoperation, no leader arm connection required.
Resets the environment and lets the user save scene configurations
to a JSON file for use with eval_policy.py.

Usage:
    python scripts/scene_picker.py --scene hedge_v2 --output_json scenes.json --num_scenes 25
    python scripts/scene_picker.py --scene hedge_v1 --apple_colors red green --output_json mixed.json
    python scripts/scene_picker.py --scene hedge_v2 --distractor_colors green --apple_colors red --output_json ood.json
    python scripts/scene_picker.py --scene hedge_v2 \\
        --distractor_colors green --distractor_objects lemon orange \\
        --num_scenes 6 --output_json ood_objects.json

Distractor support:
    - `--distractor_colors` paints apples in the configured non-red colors
      (textures from assets/usd/extra/textures_apples/ when available, else
      flat albedo RGB).
    - `--distractor_objects` mounts an alternate USD as visual override on
      the apple's rigid body (lemon / orange / kiwi / onion). USDs are
      Omniverse payloads; the first run downloads & caches. Per-object scale
      is configurable via OOD_OBJECT_SCALES below.
    - Distractor apples are placed in scene["object_appearance"] but
      excluded from scene["target_names"], so eval_policy.py treats them
      as non-targets (no contribution to success/fallen counting).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import traceback

# Line-buffer output because Isaac shutdown does not return to Python to flush
# block-buffered redirected streams (see the exit handling below).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

# --help handling: see piper_harvest_lab.app_launcher_args (safe before AppLauncher).
from piper_harvest_lab.app_launcher_args import add_app_launcher_args

# Side-effect-free registry import: safe before AppLauncher.
from piper_harvest_lab.task_presets import TASK_PRESETS

# ---------------------------------------------------------------------------
# Distractor tables + assignment logic (shared with record_dataset.py).
from piper_harvest_lab.distractors import (
    apply_assigned_visuals,
    assign_appearances,
    instruction_for_target_colors,
    validate_selection,
)

# ---------------------------------------------------------------------------
# Argparse (must be before AppLauncher)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Pick and save curated apple-picking scenes.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

# --- Core args ---------------------------------------------------------------
parser.add_argument(
    "--scene", type=str, required=True,
    choices=sorted(TASK_PRESETS),
    help="Environment variant (task preset).",
)
parser.add_argument(
    "--apple_colors", type=str, nargs="*", default=["red"],
    help="Target apple colors to include.",
)
parser.add_argument(
    "--distractor_colors", type=str, nargs="*", default=None,
    help="Optional distractor apple colors (present but not targets).",
)
parser.add_argument(
    "--distractor_objects", type=str, nargs="*", default=None,
    help="Optional non-apple distractor object names (lemon, orange, "
         "kiwi, onion). Mounted as visual USD overrides on apple bodies.",
)
parser.add_argument(
    "--min_apples", type=int, default=1,
    help="Min apples per scene. Passing it (or --max_apples) enforces the "
         "range on whichever scene kind --scene selects; leaving both out "
         "keeps that scene's own apple-count sampling.",
)
parser.add_argument("--max_apples", type=int, default=5, help="Max apples per scene.")
parser.add_argument(
    "--seed", type=int, default=None,
    help="Seed the scene sampling (apple counts, positions, appearance) so a "
         "run is reproducible: same --seed + same flags = same scenes. "
         "Recorded in the output JSON. Default: unseeded, i.e. a different "
         "scene set on every run.",
)
parser.add_argument(
    "--aux_cam", type=str, default="front", choices=("front", "right"),
    help="Auxiliary camera: 'front' or 'right' (Scout base right-side mount).",
)
parser.add_argument(
    "--instruction", type=str, default=None,
    help="Task instruction saved with each scene. Default is derived from --apple_colors.",
)
parser.add_argument(
    "--num_scenes", type=int, default=None,
    help="Batch mode: auto-save and auto-resample until this many scenes exist, "
         "then quit. Omit for interactive S/R/Q control.",
)
parser.add_argument(
    "--output_json", type=str, required=True,
    help="Output JSON file path.",
)
parser.add_argument(
    "--overwrite", action="store_true", default=False,
    help="Overwrite output file if it exists.",
)

# --- Advanced ------------------------------------------------------------------
adv_group = parser.add_argument_group("Advanced")
add_app_launcher_args(parser)

# argparse cannot say whether a flag was actually typed, and here that matters:
# an explicit --min_apples/--max_apples is enforced on every scene kind (see
# _set_apple_count_for_next_reset), while leaving them out keeps each scene's
# own sampling. Pre-seeding the namespace with a sentinel makes argparse skip
# the default for exactly the flags the user did not pass.
_UNSET = object()
args_cli = parser.parse_args(
    namespace=argparse.Namespace(min_apples=_UNSET, max_apples=_UNSET))
APPLE_COUNT_EXPLICIT = (
    args_cli.min_apples is not _UNSET
    or args_cli.max_apples is not _UNSET
)
for _dest in ("min_apples", "max_apples"):
    if getattr(args_cli, _dest) is _UNSET:
        setattr(args_cli, _dest, parser.get_default(_dest))
args_cli.enable_cameras = True

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if args_cli.min_apples > args_cli.max_apples:
    parser.error(f"--min_apples ({args_cli.min_apples}) > --max_apples ({args_cli.max_apples})")
if args_cli.max_apples < 1:
    parser.error("--max_apples must be >= 1")
if args_cli.num_scenes is not None and args_cli.num_scenes < 1:
    parser.error("--num_scenes must be >= 1")
BATCH_MODE = args_cli.num_scenes is not None

apple_colors = set(args_cli.apple_colors)
distractor_colors = set(args_cli.distractor_colors) if args_cli.distractor_colors else set()
distractor_objects = list(args_cli.distractor_objects) if args_cli.distractor_objects else []

problems = validate_selection(apple_colors, distractor_colors, distractor_objects)
if problems:
    parser.error("; ".join(problems))
if args_cli.instruction is None:
    args_cli.instruction = instruction_for_target_colors(apple_colors)


output_json = os.path.abspath(args_cli.output_json)
if os.path.exists(output_json) and not args_cli.overwrite:
    parser.error(f"output file already exists: {output_json}; pass --overwrite to replace it")

# ---------------------------------------------------------------------------
# Launch Isaac Lab
# ---------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
import omni.appwindow

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

from piper_harvest_lab.camera_presets import apply_front_camera_preset
from piper_harvest_lab.task_presets import resolve_task
from piper_harvest_lab.scene_schema import save_scenes_json
import piper_harvest_lab.tasks  # noqa: F401
from piper_harvest_lab.tasks.manager_based.apple_picking import apple_picking_env_cfg as base_cfg
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v1_env_cfg as v1_cfg,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (
    apple_picking_v2_env_cfg as v2_cfg,
)

# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
if args_cli.seed is not None:
    _seed32 = int(args_cli.seed) & 0xFFFFFFFF
    random.seed(_seed32)
    np.random.seed(_seed32)
    torch.manual_seed(_seed32)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed32)
    # Apple scales are drawn by a *startup* event from this module-level
    # generator, so it has to be rebound before the env is created.
    base_cfg.APPLE_RNG = np.random.default_rng(_seed32)

# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------

class PickerKeyboard:
    def __init__(self):
        self.save_scene = False
        self.resample = False
        self.quit = False

        self._window = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._window.get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)

    def _on_key(self, event, *args, **kwargs):
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return False
        name = event.input.name
        if name == "S":
            self.save_scene = True
            return True
        if name == "R":
            self.resample = True
            return True
        if name in ("Q", "ESCAPE"):
            self.quit = True
            return True
        return False

    def consume(self) -> str | None:
        if self.quit:
            return "quit"
        if self.save_scene:
            self.save_scene = False
            return "save"
        if self.resample:
            self.resample = False
            return "resample"
        return None

    def cleanup(self):
        if self._sub:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)
            self._sub = None


# ---------------------------------------------------------------------------
# Scene capture
# ---------------------------------------------------------------------------

def robot_home_action(env) -> torch.Tensor:
    """Canonical picker home in the action term order: joint1..joint8."""
    robot = env.unwrapped.scene["robot"]
    action = torch.zeros_like(robot.data.joint_pos[0:1])
    if action.shape[1] >= 8:
        action[0, 6] = 0.035
        action[0, 7] = -0.035
    return action


# Module-level cache of the last reset's target/distractor split, populated
# by reset_and_settle() and consumed by capture_scene().
_last_assignment: dict = {"target_names": [], "appearance": {}}


# How many apple slots each scene kind actually owns. A request bigger than
# this cannot be honored, so it is clamped *and* reported, never dropped.
APPLE_SLOTS = {
    "hedge_v1": len(base_cfg.RED_APPLE_NAMES),
    "hedge_v2": len(v2_cfg.V2_APPLE_NAMES),
}


def _resolve_apple_count_request() -> str:
    """Clamp the requested apple count to the scene's slots; describe the result.

    A request the scene cannot satisfy is clamped *and reported*, never
    silently dropped.
    """
    slots = APPLE_SLOTS.get(args_cli.scene)
    if not APPLE_COUNT_EXPLICIT:
        return (f"{args_cli.scene}'s own sampling "
                "(pass --min_apples/--max_apples to constrain it)")
    if slots is None:
        print(f"[PICKER] WARNING: scene '{args_cli.scene}' is not in the apple-slot "
              "table, so its apple count cannot be constrained here; it will use "
              "its own sampling.")
        return f"{args_cli.min_apples}-{args_cli.max_apples} REQUESTED, NOT ENFORCED"
    lo, hi = int(args_cli.min_apples), int(args_cli.max_apples)
    if hi > slots:
        print(f"[PICKER] WARNING: {args_cli.scene} has {slots} apple slots; "
              f"clamping the requested [{lo}, {hi}] -> [{min(lo, slots)}, {slots}]")
        lo, hi = min(lo, slots), slots
        args_cli.min_apples, args_cli.max_apples = lo, hi
    return f"{lo}-{hi} (enforced)"


def _announce_enforcement_side_effects() -> None:
    """Say out loud what enforcing a count changes in the scene itself."""
    if not APPLE_COUNT_EXPLICIT:
        return
    if args_cli.scene == "hedge_v2":
        print("[PICKER] hedge_v2: special layouts disabled while an apple count "
              "is enforced (they bring their own apple counts)")


def _draw_count_bounds() -> tuple[int, int]:
    """Return the explicit [min, max] apples for the next reset."""
    return int(args_cli.min_apples), int(args_cli.max_apples)


APPLE_COUNT_SUMMARY = _resolve_apple_count_request()
_announce_enforcement_side_effects()


def _set_apple_count_for_next_reset():
    """Tell the env how many apples to spawn on the next reset.

    Every scene kind draws its apple count somewhere else: the base/hedge_v1
    reset reads ``RANDOM_CONFIG.num_apples_min/max``; hedge_v2 draws a weighted
    count in ``_sample_v2_active_apple_names`` (``V2_NUM_RED_WEIGHTS``) unless a
    "special" layout carrying its own count wins the ``V2_SPECIAL_CONFIG_PROB``
    roll. Both configuration paths must be updated so ``--min_apples`` and
    ``--max_apples`` apply consistently.

    Without an explicit request each scene keeps its own sampling; the startup
    banner says which of the two is in force.
    """
    if not APPLE_COUNT_EXPLICIT:
        return
    lo, hi = _draw_count_bounds()
    rc = base_cfg.RANDOM_CONFIG
    rc.num_apples_min = lo          # base / hedge_v1 sampler
    rc.num_apples_max = hi

    if args_cli.scene == "hedge_v2":
        # Same pattern as the auto-collector's --min_apples/--max_apples: weight the
        # count draw onto [lo, hi] and switch off the special layouts, which
        # bring their own apple counts. The env var is what the sampler reads
        # first, so set both it and the module default.
        v2_cfg.V2_SPECIAL_CONFIG_PROB = 0.0
        os.environ["V2_SPECIAL_CONFIG_PROB"] = "0.0"
        os.environ["V2_NUM_RED_WEIGHTS"] = ",".join(
            "1" if lo <= n <= hi else "0"
            for n in range(1, len(v2_cfg.V2_APPLE_NAMES) + 1))
    elif args_cli.scene == "hedge_v1":
        # hedge_v1 draws the special layouts too; they bring
        # their own apple counts, so an explicit count request disables them.
        v1_cfg.V1_SPECIAL_CONFIG_PROB = 0.0
        os.environ["V1_SPECIAL_CONFIG_PROB"] = "0.0"


def reset_and_settle(env):
    """Reset the env for a fresh scene and settle the arm at home.

    Pushes the next apple-count draw, resets, reapplies the front-camera
    preset unless --aux_cam right, then holds the robot-home action for 40
    steps so the arm is stationary before anything reads the scene. Draws a
    new target/distractor split and mounts its colors/objects, caching both
    in _last_assignment for capture_scene() to read back on Save so the
    JSON matches what is on screen.
    """
    _set_apple_count_for_next_reset()
    obs, _ = env.reset()
    if args_cli.aux_cam != "right":
        apply_front_camera_preset(base_cfg, None, log_prefix="[PICKER]")
    home_action = robot_home_action(env)
    for _ in range(40):
        obs, _, _, _, _ = env.step(home_action)

    # Assign target/distractor split based on current spawn, then mount the
    # visuals. The split is cached for capture_scene() to read on Save.
    state = base_cfg.get_scene_state(env.unwrapped)
    if state is not None:
        apple_names = list(state.get("apple_names", []))
        target_names, appearance = assign_appearances(
            base_cfg, apple_names,
            target_colors=apple_colors,
            distractor_colors=distractor_colors,
            distractor_objects=distractor_objects,
        )
        _last_assignment["target_names"] = target_names
        _last_assignment["appearance"] = appearance
        apply_assigned_visuals(base_cfg, appearance, log_prefix="PICKER")
    else:
        _last_assignment["target_names"] = []
        _last_assignment["appearance"] = {}
    return obs


def capture_scene(env) -> dict:
    """Capture current scene configuration for JSON serialization."""
    state = base_cfg.get_scene_state(env.unwrapped)
    if state is None:
        return {}

    apple_names = list(state.get("apple_names", []))

    # Use the assignment computed at the last reset_and_settle(), so the
    # JSON's target_names + object_appearance exactly match the visuals
    # currently on-screen.
    target_names = list(_last_assignment.get("target_names", apple_names))
    appearance = dict(_last_assignment.get("appearance", {}))
    distractor_names = [n for n in apple_names if n not in target_names]

    # Serialize pose ranges
    pose_ranges = []
    for pr in state.get("pose_ranges", []):
        pose_ranges.append({
            "x": list(pr["x"]),
            "y": list(pr["y"]),
            "z": list(pr["z"]),
        })

    scene = {
        "apple_names": apple_names,
        "target_names": target_names,
        "distractor_names": distractor_names,
        "pose_ranges": pose_ranges,
        "scene": args_cli.scene,
        "instruction": args_cli.instruction,
        "aux_cam": args_cli.aux_cam,
        "object_appearance": appearance,
        "target_colors": sorted(apple_colors),
        "distractor_colors": sorted(distractor_colors),
        "distractor_objects": list(distractor_objects),
    }

    # Include optional metadata
    if state.get("drift") is not None:
        scene["drift"] = state["drift"]
    if "apple_world_positions" in state:
        scene["apple_world_positions"] = state["apple_world_positions"]
    if "robot_root_pose" in state:
        scene["robot_root_pose"] = state["robot_root_pose"]
    if "environment_pose" in state:
        scene["environment_pose"] = state["environment_pose"]

    return scene


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

task_info = resolve_task(args_cli.scene)
task_id = task_info["gym_id"]

# Single-env picker: scene capture and keyboard interaction target env_0.
env_cfg = parse_env_cfg(
    task_id,
    device=args_cli.device,
    num_envs=1,
    use_fabric=True,
)
env = gym.make(task_id, cfg=env_cfg)

# Apply aux_cam preset
if args_cli.aux_cam == "right":
    apply_front_camera_preset(base_cfg, "scout_base_right", log_prefix="[PICKER]")

obs = reset_and_settle(env)

# In batch/headless runs the interactive keyboard is optional; don't
# let an unavailable app-window keyboard abort an unattended generation.
keyboard = None
try:
    keyboard = PickerKeyboard()
except Exception as exc:
    print(f"[PICKER] Interactive keyboard unavailable ({exc!r}); "
          "continuing without S/R/Q keys.")
saved_scenes: list[dict] = []

print("\n" + "=" * 60)
print(" SCENE PICKER")
if BATCH_MODE:
    print(f"   AUTO batch: saving {args_cli.num_scenes} scenes, no keypress")
print("   S   Save current scene")
print("   R   Resample (reset to new scene)")
print("   Q   Quit")
print(f" Scene: {args_cli.scene}")
print(f" Apple colors: {sorted(apple_colors)}")
if distractor_colors:
    print(f" Distractor colors: {sorted(distractor_colors)}")
if distractor_objects:
    print(f" Distractor objects: {distractor_objects}")
print(f" Apples: {APPLE_COUNT_SUMMARY}")
print(f" Seed: {args_cli.seed if args_cli.seed is not None else 'none (a new scene set every run)'}")
print(f" Aux cam: {args_cli.aux_cam}")
print(f" Output: {output_json}")
if args_cli.num_scenes:
    print(f" Target: {args_cli.num_scenes} scenes")
print("=" * 60 + "\n")

exit_code = 0
try:
    while simulation_app.is_running():
        event = keyboard.consume() if keyboard is not None else None
        # Batch mode: treat each settled scene as a Save (no keypress needed).
        if event is None and BATCH_MODE:
            event = "save"

        if event == "quit":
            break

        if event == "resample":
            obs = reset_and_settle(env)
            n_apples = len(base_cfg.get_scene_state(env.unwrapped).get("apple_names", []))
            print(f"[PICKER] Resampled scene: {n_apples} apples")
            continue

        if event == "save":
            scene = capture_scene(env)
            if not scene:
                print("[PICKER] No scene state available yet.")
            else:
                saved_scenes.append(scene)
                save_scenes_json(
                    output_json,
                    saved_scenes,
                    scene_type=args_cli.scene,
                    source="scene_picker",
                    extra_metadata={
                        "apple_colors": sorted(apple_colors),
                        "distractor_colors": sorted(distractor_colors),
                        "distractor_objects": list(distractor_objects),
                        "min_apples": args_cli.min_apples,
                        "max_apples": args_cli.max_apples,
                        "apple_count_enforced": APPLE_COUNT_EXPLICIT,
                        "seed": args_cli.seed,
                        "aux_cam": args_cli.aux_cam,
                        "instruction": args_cli.instruction,
                    },
                )
                print(f"[PICKER] Saved scene #{len(saved_scenes)}")

                if args_cli.num_scenes and len(saved_scenes) >= args_cli.num_scenes:
                    print(f"[PICKER] Target reached: {len(saved_scenes)} scenes saved.")
                    break

                # Auto-resample after save
                obs = reset_and_settle(env)
                n_apples = len(base_cfg.get_scene_state(env.unwrapped).get("apple_names", []))
                print(f"[PICKER] Resampled scene: {n_apples} apples")
                continue

        # Step env to keep sim alive at the canonical picker home.
        obs, _, _, _, _ = env.step(robot_home_action(env))

except KeyboardInterrupt:
    print("[PICKER] Interrupted; the scenes saved so far are already on disk.")
except BaseException:
    traceback.print_exc()
    exit_code = 1
finally:
    if keyboard is not None:
        keyboard.cleanup()
    env.close()
    # Report before closing Isaac, and set the exit status here:
    # simulation_app.close() ends in Kit's shutdown_and_release_framework(),
    # which tears the process down from C++ and never returns to Python, so
    # nothing placed after it would run.
    print(f"[PICKER] Done. {len(saved_scenes)} scenes saved to {output_json}")
    sys.stdout.flush()
    sys.stderr.flush()
    if exit_code == 0:
        simulation_app.close()
    os._exit(exit_code)
