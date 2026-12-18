#!/usr/bin/env python3
"""Render the policy cameras of the Piper apple-picking sim.

Three mutually exclusive modes:

  --capture_policy_views Render the real front and ego policy cameras for one
                         seeded scene to front.png / ego.png. This is what the
                         policy sees, and the quickest way to eyeball a change
                         to the environment.
  --capture_scene_fronts For every scene in --scenes_file, reset the env to that
                         exact scene and render the front camera to
                         scene_NNN_front.png -- for reviewing a curated scene
                         set before evaluating against it.
  --capture_doc_view     Render one free-perspective view (--doc_eye/--doc_target/
                         --doc_focal) of the scene to perspective.png, for
                         documentation/paper figures rather than what the policy sees.

All three are headless-capable.

Examples:
    # What does the policy see in hedge_v2, seed 42?
    python scripts/rendering/render_scene.py --capture_policy_views --headless \
        --scene hedge_v2 --seed 42 --output_dir shots

    # One front-cam image per scene in a curated JSON
    python scripts/rendering/render_scene.py --capture_scene_fronts --headless \
        --scenes_file scenes/eval25.json --output_dir fronts
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from isaaclab.app import AppLauncher

# --help handling: see piper_harvest_lab.app_launcher_args (safe before AppLauncher).
from piper_harvest_lab.app_launcher_args import add_app_launcher_args
from piper_harvest_lab.recording_setup import parse_resolution, validate_output_directory
from piper_harvest_lab.scene_schema import load_scenes_json
from piper_harvest_lab.task_presets import TASK_PRESETS, resolve_task

# Scene kinds this tool can rebuild exactly from a curated-scene JSON.
_CURATED_KINDS = {"hedge_v2", "hedge_v1"}

# ---------------------------------------------------------------------------
# Argparse (must run before AppLauncher so --help stays cheap)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Render presentation images of the apple-picking scenes.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

mode_group = parser.add_mutually_exclusive_group(required=True)
mode_group.add_argument(
    "--capture_scene_fronts", action="store_true", default=False,
    help="Headless: render the policy front camera for every scene in "
         "--scenes_file to scene_NNN_front.png.")
mode_group.add_argument(
    "--capture_policy_views", action="store_true", default=False,
    help="Headless: render front.png and ego.png from the real policy cameras "
         "for one seeded scene.")
mode_group.add_argument(
    "--capture_doc_view", action="store_true", default=False,
    help="Headless: render one free perspective view of the scene to "
         "perspective.png, for the documentation figures.")

# --- Shared options ---
parser.add_argument(
    "--scene", type=str, default="hedge_v2",
    choices=sorted(TASK_PRESETS),
    help="Task preset name (see piper_harvest_lab.task_presets): hedge_v2 or hedge_v1. "
         "With --scenes_file the preset is "
         "derived from the scenes' own kind instead.")
parser.add_argument(
    "--scenes_file", type=str, default=None,
    help="Curated scenes JSON (from scene_picker.py). Required by "
         "--capture_scene_fronts; in the other modes the first scene is used "
         "as the fixed layout (photo mode cycles them with R).")
parser.add_argument(
    "--output_dir", type=str, default=None,
    help="Output directory for PNGs (default: outputs/rendering/<timestamp>).")
parser.add_argument(
    "--resolution", type=str, default=None,
    help="Capture resolution WxH. Policy views default to 640x360; other "
         "capture modes default to 1920x1080. Set e.g. 1920x1080 to override.")
parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
parser.add_argument(
    "--aux_cam", type=str, default="front", choices=("front", "right"),
    help="Front-camera preset used on random resets (curated scenes carry "
         "their own aux_cam).")
parser.add_argument(
    "--min_apples", type=int, default=None,
    help="Force red-only random scenes with at least this many apples "
         "(hedge-family presets). Unset = keep the env's own sampling, "
         "special layouts included.")
parser.add_argument(
    "--max_apples", type=int, default=None,
    help="Upper bound for --min_apples sampling (default 5 when only "
         "--min_apples is given).")
parser.add_argument(
    "--doc_eye", type=str, default="-0.95,-1.15,1.15",
    help="--capture_doc_view camera position 'x,y,z' in world metres.")
parser.add_argument(
    "--doc_target", type=str, default="0.46,0.0,0.32",
    help="--capture_doc_view aim point 'x,y,z' in world metres. The default "
         "is the centre of the apple spawn volume.")
parser.add_argument(
    "--doc_orbit", type=int, default=1,
    help="Render this many frames sweeping the camera's azimuth around --doc_target.")
parser.add_argument(
    "--doc_orbit_deg", type=float, default=90.0,
    help="Total azimuth swept by --doc_orbit, in degrees.")
parser.add_argument(
    "--doc_focal", type=float, default=18.0,
    help="--capture_doc_view focal length in mm (35 mm-equivalent aperture).")
parser.add_argument(
    "--natural_ground", action="store_true", default=False,
    help="Keep the scene's authored ground material instead of the per-reset "
         "colour randomisation. Use it for figures: the randomiser paints the "
         "ground a different palette colour every reset, magenta included.")
# --- capture_scene_fronts extras ---
parser.add_argument(
    "--max_scenes", type=int, default=0,
    help="capture_scene_fronts: render only the first N scenes (0 = all).")
add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Full filesystem/JSON/argument preflight before AppLauncher.
if args_cli.max_scenes < 0:
    parser.error("--max_scenes must be >= 0")
if args_cli.min_apples is not None and args_cli.min_apples < 1:
    parser.error("--min_apples must be >= 1")
if args_cli.max_apples is not None and args_cli.max_apples < 1:
    parser.error("--max_apples must be >= 1")
_PRE_MIN_APPLES = args_cli.min_apples if args_cli.min_apples is not None else 1
_PRE_MAX_APPLES = args_cli.max_apples if args_cli.max_apples is not None else 5
if _PRE_MIN_APPLES > _PRE_MAX_APPLES:
    parser.error(
        f"--min_apples ({_PRE_MIN_APPLES}) > --max_apples ({_PRE_MAX_APPLES})"
    )
if _PRE_MAX_APPLES > 5:
    parser.error("--max_apples cannot exceed the 5 available apple slots")
_HAS_APPLE_BOUNDS = args_cli.min_apples is not None or args_cli.max_apples is not None
if _HAS_APPLE_BOUNDS and args_cli.scenes_file:
    parser.error("--min_apples/--max_apples cannot be combined with --scenes_file")
if _HAS_APPLE_BOUNDS and args_cli.scene not in _CURATED_KINDS:
    parser.error(
        "--min_apples/--max_apples are supported only for hedge_v1/hedge_v2 "
        f"random scenes, not --scene {args_cli.scene}"
    )
if (args_cli.capture_policy_views or args_cli.capture_doc_view) and args_cli.max_scenes != 0:
    parser.error("--max_scenes is valid only with --capture_scene_fronts")

_PREFLIGHT_CURATED_SCENES: list[dict] | None = None
_PREFLIGHT_SCENE_NAME = args_cli.scene
if args_cli.scenes_file:
    try:
        _PREFLIGHT_CURATED_SCENES, _ = load_scenes_json(args_cli.scenes_file)
    except (OSError, ValueError) as exc:
        parser.error(f"invalid --scenes_file {args_cli.scenes_file}: {exc}")
    if not _PREFLIGHT_CURATED_SCENES:
        parser.error(f"No scenes found in {args_cli.scenes_file}")
    _kinds = {str(scene["scene"]) for scene in _PREFLIGHT_CURATED_SCENES}
    if len(_kinds) != 1:
        parser.error(f"{args_cli.scenes_file} mixes scene kinds {sorted(_kinds)}")
    _kind = next(iter(_kinds))
    if _kind not in _CURATED_KINDS:
        parser.error(
            f"{args_cli.scenes_file} holds {_kind!r} scenes, but curated rendering "
            f"supports only {sorted(_CURATED_KINDS)}"
        )
    _PREFLIGHT_SCENE_NAME = _kind
elif args_cli.capture_scene_fronts:
    parser.error("--capture_scene_fronts requires --scenes_file")

_PREFLIGHT_TASK_ID = resolve_task(_PREFLIGHT_SCENE_NAME)["gym_id"]
try:
    _PREFLIGHT_RESOLUTION = parse_resolution(
        args_cli.resolution,
        default=(640, 360) if args_cli.capture_policy_views else (1920, 1080),
    )
except ValueError as exc:
    parser.error(str(exc))
_default_output = f"outputs/rendering/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
try:
    _PREFLIGHT_OUTPUT_DIR = validate_output_directory(args_cli.output_dir or _default_output)
except RuntimeError as exc:
    parser.error(str(exc))
args_cli.enable_cameras = True
# ---------------------------------------------------------------------------
# Launch Isaac Lab
# ---------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import piper_harvest_lab.tasks  # noqa: F401, E402
from piper_harvest_lab.apple_utils import reset_bucket_cache  # noqa: E402
from piper_harvest_lab.camera_presets import apply_front_camera_preset  # noqa: E402
from piper_harvest_lab.tasks.manager_based.apple_picking import (  # noqa: E402
    apple_picking_env_cfg as base_cfg,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (  # noqa: E402
    apple_picking_v1_env_cfg as v1_cfg,
)
from piper_harvest_lab.tasks.manager_based.apple_picking import (  # noqa: E402
    apple_picking_v2_env_cfg as v2_cfg,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# The real policy front camera (640x360 for the policy; we attach our own
# high-res render product to the same prim, which does not disturb the sensor).
FRONT_CAM_PATH = "/World/envs/env_0/Robot/piper_camera/front_cam"
EGO_CAM_PATH = "/World/envs/env_0/Robot/piper_camera/camera_link/ego_cam"
SETTLE_FRAMES = 8

# Lazily created replicator render products, keyed by (camera_path, w, h) so
# repeated grabs from the same camera/resolution reuse one annotator.
_render_products: dict[tuple, object] = {}
_annotators: dict[tuple, object] = {}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    """Seed python / numpy / torch RNGs."""
    seed32 = int(seed) & 0xFFFFFFFF
    random.seed(seed32)
    np.random.seed(seed32)
    torch.manual_seed(seed32)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed32)


def seed_scene(seed: int) -> None:
    """Seed everything a scene reset draws from, including the apple RNG."""
    seed_all(seed)
    base_cfg.APPLE_RNG = np.random.default_rng(int(seed) & 0xFFFFFFFF)


def _save_png(img: np.ndarray, save_path: str) -> None:
    """Write an RGB uint8 array to disk (PIL preferred, cv2 fallback)."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    try:
        from PIL import Image
        Image.fromarray(img).save(save_path)
    except ImportError:
        import cv2
        cv2.imwrite(save_path, img[..., ::-1])


def configure_apple_sampling() -> None:
    """Optionally force red-only random scenes with a fixed apple-count range.

    Unset --min_apples/--max_apples keeps the env's own sampling, special
    layouts included. Hedge-family (v1/v2) presets only.
    """
    if args_cli.min_apples is None and args_cli.max_apples is None:
        return
    base_cfg.RANDOM_CONFIG.unripe_prob_none = 1.0
    base_cfg.RANDOM_CONFIG.unripe_prob_one = 0.0
    base_cfg.RANDOM_CONFIG.unripe_prob_two = 0.0
    base_cfg.RANDOM_CONFIG.num_apples_min = lo = int(
        args_cli.min_apples if args_cli.min_apples is not None else 1
    )
    base_cfg.RANDOM_CONFIG.num_apples_max = hi = int(
        args_cli.max_apples if args_cli.max_apples is not None else len(v2_cfg.V2_APPLE_NAMES)
    )
    v2_cfg.V2_SPECIAL_CONFIG_PROB = 0.0
    # hedge_v1 draws the special layouts too; a fixed-count
    # request must switch them off there as well (they carry their own counts).
    v1_cfg.V1_SPECIAL_CONFIG_PROB = 0.0
    os.environ["V1_SPECIAL_CONFIG_PROB"] = "0.0"

    name_cap = len(v2_cfg.V2_APPLE_NAMES)
    hi = min(hi, name_cap)

    def _sample_red_only_active_names() -> list[str]:
        n = int(base_cfg.APPLE_RNG.integers(lo, hi + 1))
        return list(v2_cfg.V2_APPLE_NAMES[:n])

    v2_cfg._sample_v2_active_apple_names = _sample_red_only_active_names
    print(f"[RENDER] random scenes: red-only apples in [{lo}, {hi}]", flush=True)


# ---------------------------------------------------------------------------
# Scene resets
# ---------------------------------------------------------------------------
def reset_random_scene(env, scene_seed: int, aux_cam_preset: str | None):
    """Seeded full env reset (random scene from the task's own randomization)."""
    seed_scene(scene_seed)
    obs, _ = env.reset()
    apply_front_camera_preset(base_cfg, aux_cam_preset, log_prefix="[RENDER]")
    reset_bucket_cache()
    return obs


def reset_curated_scene(env, scene_config: dict, scene_seed: int):
    """Reset the env to a fixed curated hedge scene (apple_names + pose_ranges
    + per-apple appearance from a scene_picker JSON)."""
    seed_scene(scene_seed)
    obs, _ = env.reset()
    aux_cam = scene_config.get("aux_cam", args_cli.aux_cam)
    assert aux_cam == "front" or aux_cam.startswith("right"), aux_cam
    preset = None if aux_cam == "front" else "scout_base_right" + aux_cam[len("right"):]
    apply_front_camera_preset(base_cfg, preset, log_prefix="[RENDER]")

    apple_names = list(scene_config["apple_names"])
    pose_ranges = [dict(pr) for pr in scene_config.get("pose_ranges", [])]
    for pr in pose_ranges:
        for axis in ("x", "y", "z"):
            if axis in pr and isinstance(pr[axis], list):
                pr[axis] = tuple(pr[axis])

    env_ids = torch.tensor([0], device=env.unwrapped.device, dtype=torch.int64)
    cfg_module = type(env.unwrapped.cfg).__module__
    is_hedge_v1 = cfg_module.endswith("apple_picking_v1_env_cfg")
    base_cfg.reset_apple_stems_d6(
        env.unwrapped, env_ids,
        apple_names=apple_names, pose_ranges=pose_ranges, randomize=False,
        force_matte_material=not is_hedge_v1,
    )
    v2_cfg._hide_scene_apples_v2(env.unwrapped, env_ids, set(apple_names))

    object_appearance = scene_config.get("object_appearance", {})
    if isinstance(object_appearance, dict):
        for name in apple_names:
            spec = object_appearance.get(name)
            prim_name = name.replace("apple", "Apple")
            base_cfg._apply_apple_visual_spec(f"/World/envs/env_0/{prim_name}", spec)

    # Stems need ~35 zero-action frames to stabilize after re-anchoring.
    for _ in range(40):
        obs, _, _, _, _ = env.step(
            torch.zeros((1, 8), device=env.unwrapped.device, dtype=torch.float32)
        )
    reset_bucket_cache()
    return obs


# ---------------------------------------------------------------------------
# Capture plumbing
# ---------------------------------------------------------------------------
def capture_camera_png(save_path: str, cam_path: str, res: tuple[int, int],
                       *, min_settle: int = 2) -> bool:
    """Render ``cam_path`` at ``res`` after a fixed temporal settle."""
    try:
        import omni.replicator.core as rep
    except ImportError:
        print("[RENDER] omni.replicator.core unavailable; cannot capture", flush=True)
        return False

    w, h = int(res[0]), int(res[1])
    key = (cam_path, w, h)
    annot = _annotators.get(key)
    if annot is None:
        try:
            rp = rep.create.render_product(cam_path, (w, h))
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            _render_products[key] = rp
            _annotators[key] = annot
            print(f"[RENDER] render product {w}x{h} on {cam_path}", flush=True)
        except Exception as exc:
            print(f"[RENDER] failed to create render product {w}x{h} on "
                  f"{cam_path}: {exc}", flush=True)
            return False

    try:
        for _ in range(max(min_settle, SETTLE_FRAMES)):
            simulation_app.update()
        data = annot.get_data()
        if data is None:
            print("[RENDER] annotator returned no data", flush=True)
            return False
        img = np.asarray(data)
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]
        img = img.astype(np.uint8)
        _save_png(img, save_path)
        print(f"[RENDER] captured {img.shape[1]}x{img.shape[0]} -> {save_path}", flush=True)
        return True
    except Exception as exc:
        print(f"[RENDER] capture error: {exc}", flush=True)
        return False


# ---------------------------------------------------------------------------
# Mode: --capture_policy_views
# ---------------------------------------------------------------------------
def run_capture_policy_views(env, out_dir: Path, aux_cam_preset, curated_scenes) -> None:
    """Render the two observation cameras from the same seeded scene."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = _PREFLIGHT_RESOLUTION

    seed = int(args_cli.seed)
    if curated_scenes:
        reset_curated_scene(env, curated_scenes[0], seed)
    else:
        reset_random_scene(env, seed, aux_cam_preset)

    stage = base_cfg.get_current_stage()
    camera_paths = (("front", FRONT_CAM_PATH), ("ego", EGO_CAM_PATH))
    missing = [path for _, path in camera_paths if not stage.GetPrimAtPath(path).IsValid()]
    if missing:
        raise RuntimeError(f"[RENDER] policy camera prim(s) not found: {missing}")

    saved = 0
    for name, path in camera_paths:
        if capture_camera_png(str(out_dir / f"{name}.png"), path, (w, h), min_settle=8):
            saved += 1
    print(f"[RENDER] capture_policy_views done: {saved}/2 -> {out_dir}", flush=True)
    if saved == 0:
        raise RuntimeError(
            f"[RENDER] no image could be captured (see the capture errors above); "
            f"{out_dir} is empty")
    if saved < len(camera_paths):
        print(f"[RENDER] WARNING: only {saved}/{len(camera_paths)} images captured",
              flush=True)


# ---------------------------------------------------------------------------
# Mode: --capture_doc_view
# ---------------------------------------------------------------------------
def _parse_xyz(text: str, what: str) -> tuple[float, float, float]:
    """Parse an 'x,y,z' option into three floats."""
    parts = [chunk.strip() for chunk in str(text).split(",")]
    if len(parts) != 3:
        raise SystemExit(f"{what} must be 'x,y,z', got {text!r}")
    try:
        return tuple(float(chunk) for chunk in parts)  # type: ignore[return-value]
    except ValueError:
        raise SystemExit(f"{what} must be three numbers, got {text!r}") from None


def _place_doc_camera(stage, eye, target, focal_mm: float,
                      res: tuple[int, int], path: str = "/World/DocCam") -> str:
    """Define a free camera at ``eye`` aimed at ``target``.

    A USD camera looks down its own -Z with +Y up, while the stage is Z-up, so
    the basis is built by hand instead of with a Y-up look-at helper. The
    vertical aperture follows the capture resolution, otherwise the render is
    stretched.
    """
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    eye_v, target_v = Gf.Vec3d(*eye), Gf.Vec3d(*target)
    z_axis = (eye_v - target_v).GetNormalized()
    x_axis = Gf.Cross(Gf.Vec3d(0.0, 0.0, 1.0), z_axis)
    if x_axis.GetLength() < 1e-9:          # aimed straight up or down
        x_axis = Gf.Vec3d(1.0, 0.0, 0.0)
    x_axis = x_axis.GetNormalized()
    y_axis = Gf.Cross(z_axis, x_axis)
    cam.ClearXformOpOrder()
    cam.AddTransformOp().Set(Gf.Matrix4d(
        x_axis[0], x_axis[1], x_axis[2], 0.0,
        y_axis[0], y_axis[1], y_axis[2], 0.0,
        z_axis[0], z_axis[1], z_axis[2], 0.0,
        eye_v[0], eye_v[1], eye_v[2], 1.0,
    ))
    h_aperture = 20.955
    cam.GetFocalLengthAttr().Set(float(focal_mm))
    cam.GetHorizontalApertureAttr().Set(h_aperture)
    cam.GetVerticalApertureAttr().Set(h_aperture * float(res[1]) / float(res[0]))
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    return path


def disable_ground_randomisation(env_cfg) -> None:
    """Keep the scene's authored ground material for documentation renders.

    ``reset_ground_color`` repaints the ground from a vivid palette on every
    reset (magenta and cyan included), so the same scene photographs a
    different colour each run. That is deliberate domain randomisation for
    training and useless in a figure, so --natural_ground turns it off.
    """
    events = getattr(env_cfg, "events", None)
    if events is not None and getattr(events, "reset_ground_color", None) is not None:
        events.reset_ground_color = None
        print("[RENDER] ground colour randomisation off (authored material kept)",
              flush=True)


def run_capture_doc_view(env, out_dir: Path, aux_cam_preset, curated_scenes) -> None:
    """Render one free perspective view of the scene for the docs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = _PREFLIGHT_RESOLUTION

    seed = int(args_cli.seed)
    if curated_scenes:
        reset_curated_scene(env, curated_scenes[0], seed)
    else:
        reset_random_scene(env, seed, aux_cam_preset)

    import math
    import numpy as _np
    eye = _np.asarray(_parse_xyz(args_cli.doc_eye, "--doc_eye"), dtype=float)
    target = _np.asarray(_parse_xyz(args_cli.doc_target, "--doc_target"), dtype=float)
    steps = max(1, int(getattr(args_cli, "doc_orbit", 1) or 1))
    # An orbit keeps the elevation of --doc_eye and sweeps its azimuth around
    # --doc_target, so one Isaac session yields a whole camera move instead of
    # one still per process start.
    d = eye - target
    radius = float(_np.hypot(d[0], d[1]))
    a0 = math.atan2(d[1], d[0])
    arc = math.radians(float(getattr(args_cli, "doc_orbit_deg", 90.0) or 90.0))
    done = 0
    for i in range(steps):
        if steps == 1:
            view_eye = eye
        else:
            a = a0 + arc * (i / (steps - 1) - 0.5)
            view_eye = _np.array([target[0] + radius * math.cos(a),
                                target[1] + radius * math.sin(a),
                                eye[2]])
        name = "perspective.png" if steps == 1 else f"orbit_{i:03d}.png"
        cam_path = _place_doc_camera(
            base_cfg.get_current_stage(), view_eye, target,
            args_cli.doc_focal, (w, h),
        )
        done += int(capture_camera_png(str(out_dir / name), cam_path,
                                        (w, h), min_settle=12 if i == 0 else 2))
    ok = done > 0
    print(f"[RENDER] capture_doc_view done: {done}/{steps} -> {out_dir}", flush=True)
    if not ok:
        raise RuntimeError(
            f"[RENDER] no image could be captured (see the capture errors above); "
            f"{out_dir} is empty")


# ---------------------------------------------------------------------------
# Mode: --capture_scene_fronts
# ---------------------------------------------------------------------------
def run_capture_scene_fronts(env, out_dir: Path, curated_scenes) -> None:
    """Headless: for each scene in --scenes_file, rebuild the exact scene and
    render the real policy front camera to scene_NNN_front.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = _PREFLIGHT_RESOLUTION

    stage = base_cfg.get_current_stage()
    if not stage.GetPrimAtPath(FRONT_CAM_PATH).IsValid():
        raise RuntimeError(f"[RENDER] front_cam prim not found at {FRONT_CAM_PATH}")

    rng = np.random.default_rng(int(args_cli.seed))
    nmax = int(args_cli.max_scenes)
    scenes = curated_scenes[:nmax] if nmax > 0 else curated_scenes
    saved = 0
    for i, scene in enumerate(scenes):
        seed = int(rng.integers(0, 2**32 - 1))
        reset_curated_scene(env, scene, seed)
        path = out_dir / f"scene_{i + 1:03d}_front.png"
        if capture_camera_png(str(path), FRONT_CAM_PATH, (w, h), min_settle=8):
            saved += 1
    print(f"[RENDER] scene_fronts done: {saved}/{len(scenes)} -> {out_dir}", flush=True)
    if saved == 0:
        raise RuntimeError(
            f"[RENDER] no image could be captured (see the capture errors above); "
            f"{out_dir} is empty")
    if saved < len(scenes):
        print(f"[RENDER] WARNING: only {saved}/{len(scenes)} scenes captured", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    seed_all(args_cli.seed)
    configure_apple_sampling()

    curated_scenes = _PREFLIGHT_CURATED_SCENES
    scene_name = _PREFLIGHT_SCENE_NAME
    if curated_scenes is not None:
        if scene_name != args_cli.scene:
            print(f"[RENDER] using scene kind '{scene_name}' from scenes_file "
                  f"(overrides --scene {args_cli.scene})", flush=True)
        print(f"[RENDER] curated scenes: {len(curated_scenes)} from {args_cli.scenes_file}",
              flush=True)
    task_id = _PREFLIGHT_TASK_ID
    out_dir = _PREFLIGHT_OUTPUT_DIR

    aux_cam_preset = "scout_base_right" if args_cli.aux_cam == "right" else None

    env = None
    try:
        env_cfg = parse_env_cfg(
            task_id,
            device=args_cli.device,
            num_envs=1,
            use_fabric=True,
        )
        if args_cli.natural_ground:
            disable_ground_randomisation(env_cfg)
        # Apple scales are drawn by a *startup* event from the module-level
        # APPLE_RNG; rebind it from --seed before env creation so runs with the
        # same seed produce the same apple sizes.
        base_cfg.APPLE_RNG = np.random.default_rng(int(args_cli.seed) & 0xFFFFFFFF)
        env = gym.make(task_id, cfg=env_cfg)
        env.reset()
        apply_front_camera_preset(base_cfg, aux_cam_preset, log_prefix="[RENDER]")
        print(f"[RENDER] environment created: {task_id}  out_dir={out_dir}", flush=True)

        if args_cli.capture_policy_views:
            run_capture_policy_views(env, out_dir, aux_cam_preset, curated_scenes)
        elif args_cli.capture_doc_view:
            run_capture_doc_view(env, out_dir, aux_cam_preset, curated_scenes)
        elif args_cli.capture_scene_fronts:
            run_capture_scene_fronts(env, out_dir, curated_scenes)
    finally:
        if env is not None:
            env.close()


def _exit(exit_code: int) -> None:
    """End the process with `exit_code`, whatever Isaac's shutdown does.

    `simulation_app.close()` ends in Kit's `shutdown_and_release_framework()`,
    which tears the process down from C++ and never returns to Python. Flush
    output first, close Isaac only on the success path, and set error statuses
    explicitly so diagnostics and exit codes reach the caller.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if exit_code == 0:
        simulation_app.close()
    os._exit(exit_code)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        # `raise SystemExit("...")` above = a usage error. Print the reason to
        # stderr ourselves and exit 2, like scripts/replay_dataset.py.
        code = exc.code
        if isinstance(code, str):
            print(code, file=sys.stderr, flush=True)
            _exit(2)
        _exit(int(code or 0))
    except KeyboardInterrupt:
        print("[RENDER] interrupted by user", file=sys.stderr, flush=True)
        _exit(130)
    except BaseException:
        traceback.print_exc()
        _exit(1)
    _exit(0)
