"""Setup shared by the teleop and DAgger recording entry points.

The helpers validate CLI inputs, connect the SO-101 leader, enumerate scene
cameras and apply the recording rate. Nothing imports Isaac at module scope, so
validation remains available before simulator startup.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

__all__ = [
    "validate_recording_cli",
    "connect_leader",
    "get_cameras_cfg",
    "configure_recording_camera_sensors",
    "configure_env_control_rate",
    "load_dataset_progress",
    "validate_dataset_output",
    "validate_output_directory",
    "parse_resolution",
]


def configure_env_control_rate(
    env_cfg,
    *,
    env_control_hz: float | None = None,
    env_decimation: int | None = None,
    sim_dt: float | None = None,
    require_integer_hz: bool = False,
) -> float:
    """Configure exact physics/control timing and return the achieved rate.

    ``env_control_hz`` is convenience syntax for an exactly representable
    integer decimation. It is never rounded to a nearby rate.
    """
    if env_control_hz is not None and env_decimation is not None:
        raise ValueError("env_control_hz and env_decimation are mutually exclusive")
    sim_cfg = getattr(env_cfg, "sim", None)
    if sim_cfg is None:
        raise ValueError("environment config has no sim timing configuration")
    if sim_dt is not None:
        if not math.isfinite(float(sim_dt)) or sim_dt <= 0:
            raise ValueError(f"sim_dt must be positive, got {sim_dt}")
        sim_cfg.dt = float(sim_dt)
    physics_dt = float(getattr(sim_cfg, "dt", 0.0) or 0.0)
    if not math.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError(f"sim.dt must be positive, got {physics_dt}")
    physics_hz = 1.0 / physics_dt

    if env_decimation is not None:
        if (
            isinstance(env_decimation, bool)
            or not isinstance(env_decimation, int)
            or env_decimation <= 0
        ):
            raise ValueError(f"env_decimation must be a positive integer, got {env_decimation}")
        decimation = env_decimation
    elif env_control_hz is not None:
        if not math.isfinite(float(env_control_hz)) or env_control_hz <= 0:
            raise ValueError(f"env_control_hz must be positive, got {env_control_hz}")
        ratio = physics_hz / float(env_control_hz)
        decimation = int(round(ratio))
        if decimation < 1 or abs(ratio - decimation) > 1e-9:
            raise ValueError(
                f"env_control_hz={env_control_hz:g} is not exactly achievable with "
                f"sim.dt={physics_dt:g} ({physics_hz:g} Hz physics): required "
                f"decimation={ratio:g}, but decimation must be an integer"
            )
    else:
        decimation = int(getattr(env_cfg, "decimation", 1) or 1)
        if decimation <= 0:
            raise ValueError(f"environment decimation must be positive, got {decimation}")

    env_cfg.decimation = decimation
    if hasattr(sim_cfg, "render_interval"):
        sim_cfg.render_interval = decimation
    actual_hz = physics_hz / decimation
    if require_integer_hz and abs(actual_hz - round(actual_hz)) > 1e-9:
        raise ValueError(
            f"dataset rate derived from sim.dt={physics_dt:g} and decimation={decimation} "
            f"is non-integer ({actual_hz:g} Hz); LeRobot dataset FPS must be integral"
        )
    return actual_hz


def parse_resolution(
    spec: str | None,
    *,
    default: tuple[int, int],
) -> tuple[int, int]:
    """Parse an optional ``WIDTHxHEIGHT`` string without fallback or clamping."""
    if spec is None:
        return default
    match = re.fullmatch(r"([+-]?\d+)[xX]([+-]?\d+)", str(spec).strip())
    if match is None:
        raise ValueError(f"invalid resolution {spec!r}; expected WIDTHxHEIGHT")
    width, height = (int(match.group(1)), int(match.group(2)))
    if width <= 0 or height <= 0:
        raise ValueError(
            f"invalid resolution {spec!r}; width and height must both be positive"
        )
    return width, height


def load_dataset_progress(dataset_root: str | os.PathLike) -> tuple[int, int]:
    """Return ``(total_episodes, total_frames)`` from a valid local dataset.

    Resume callers use these values for externally named per-episode artifacts,
    so guessing a missing or malformed counter could overwrite prior output.
    Treat anything other than explicit, non-negative JSON integers as corrupt
    metadata and fail before collection continues.
    """
    info_path = Path(dataset_root) / "meta" / "info.json"
    try:
        with info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot resume dataset at {dataset_root}: could not read {info_path}: {exc}"
        ) from exc
    if not isinstance(info, dict):
        raise RuntimeError(
            f"Cannot resume dataset at {dataset_root}: {info_path} must contain a JSON object."
        )

    counters: dict[str, int] = {}
    for field in ("total_episodes", "total_frames"):
        value = info.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(
                f"Cannot resume dataset at {dataset_root}: {info_path} has unreliable "
                f"{field}={value!r}; expected a non-negative integer."
            )
        counters[field] = value
    if (counters["total_episodes"] == 0) != (counters["total_frames"] == 0):
        raise RuntimeError(
            f"Cannot resume dataset at {dataset_root}: inconsistent progress in {info_path} "
            f"(total_episodes={counters['total_episodes']}, "
            f"total_frames={counters['total_frames']})."
        )
    return counters["total_episodes"], counters["total_frames"]


def validate_dataset_output(
    dataset_root: str | os.PathLike,
    *,
    resume: bool,
) -> tuple[int, int] | None:
    """Validate a dataset destination without creating or deleting anything.

    A fresh recorder must not discover after Isaac boot that its destination
    already exists. A resumed recorder additionally needs reliable progress
    metadata now, before any simulator or hardware startup.
    """
    root = Path(dataset_root).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise RuntimeError(f"Dataset output path exists and is not a directory: {root}")
    if resume:
        if not root.is_dir():
            raise RuntimeError(f"Cannot resume: dataset directory does not exist: {root}")
        return load_dataset_progress(root)
    if root.exists():
        raise RuntimeError(
            f"Dataset output directory already exists: {root}. "
            "Choose a new --output_dir or pass --resume for a valid dataset."
        )

    parent = root.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise RuntimeError(f"Dataset output parent is not a directory: {parent}")
    if not os.access(parent, os.W_OK):
        raise RuntimeError(f"Dataset output parent is not writable: {parent}")
    return None


def validate_output_directory(path: str | os.PathLike) -> Path:
    """Resolve a reusable output directory and reject impossible paths."""
    root = Path(path).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise RuntimeError(f"Output path exists and is not a directory: {root}")
    parent = root if root.exists() else root.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise RuntimeError(f"Output parent is not a directory: {parent}")
    if not os.access(parent, os.W_OK):
        raise RuntimeError(f"Output parent is not writable: {parent}")
    return root


def validate_recording_cli(
    *,
    min_apples,
    max_apples,
    apple_colors,
    distractor_colors=None,
    distractor_objects=None,
    leader_port=None,
    record_fps=None,
    default_min_apples=1,
    default_max_apples=4,
) -> list[str]:
    """Return the CLI problems as readable strings; empty means the arguments are fine.

    Returning a list rather than calling ``parser.error`` keeps this importable and
    testable, and matches :func:`piper_harvest_lab.distractors.validate_selection`,
    whose findings it appends. Callers loop over the result and call parser.error()
    themselves, so the usage line still comes from their own parser.
    """
    from piper_harvest_lab.distractors import validate_selection

    problems: list[str] = []
    if min_apples is not None and min_apples < 1:
        problems.append("--min_apples must be >= 1")
    if max_apples is not None and max_apples < 1:
        problems.append("--max_apples must be >= 1")
    effective_min = default_min_apples if min_apples is None else min_apples
    effective_max = default_max_apples if max_apples is None else max_apples
    if effective_min > effective_max:
        problems.append(
            f"--min_apples ({effective_min}) > --max_apples ({effective_max}) "
            "after applying omitted-bound defaults"
        )
    if record_fps is not None and record_fps <= 0:
        problems.append("--record_fps must be > 0")
    problems.extend(validate_selection(apple_colors, distractor_colors, distractor_objects))
    if leader_port is not None and not os.path.exists(leader_port):
        problems.append(
            f"leader arm not found at {leader_port}: connect the SO-101 leader, or pass "
            "--leader_port with the right device"
        )
    return problems


def connect_leader(port: str, leader_type: str, *, log_prefix: str = "INFO"):
    """Open the SO-101 leader and report the port it actually bound.

    Returns ``(leader_robot, leader_cfg, leader_profile)`` unchanged from
    ``make_leader``; the caller decides which parts it needs.
    """
    from piper_harvest_lab.leader_hardware import make_leader

    leader_robot, leader_cfg, leader_profile = make_leader(port=port, leader_type=leader_type)
    print(f"[{log_prefix}] Connected to SO-101 leader ({leader_profile.name}) on {leader_cfg.port}")
    return leader_robot, leader_cfg, leader_profile


def get_cameras_cfg(env, *, log_prefix: str | None = None) -> dict:
    """Map each ``camera_*`` scene entry to its {height, width}, keyed without the prefix."""
    cameras: dict[str, dict] = {}
    for obj in env.unwrapped.scene.keys():
        if not obj.startswith("camera_"):
            continue
        camera_cfg = getattr(env.unwrapped.scene.cfg, obj)
        name = obj.replace("camera_", "")
        cameras[name] = {"height": camera_cfg.height, "width": camera_cfg.width}
        if log_prefix:
            print(f"[{log_prefix}] Found camera: {name}")
    return cameras


def configure_recording_camera_sensors(
    env_cfg,
    sensor_fps: float | None,
    *,
    env_step_dt: float | None = None,
    log_prefix: str = "INFO",
) -> list[str]:
    """Throttle every ``camera_*`` sensor to the recording rate; return the names touched.

    Walks the scene cfg rather than a fixed list, so task-specific cameras are
    included. When ``env_step_dt`` is given and the requested period is not an
    integer multiple of it, says so instead of silently rounding.
    """
    if sensor_fps is None or float(sensor_fps) <= 0.0:
        return []
    update_period_s = 1.0 / float(sensor_fps)
    if env_step_dt is not None:
        step_ratio = update_period_s / float(env_step_dt)
        if abs(step_ratio - round(step_ratio)) >= 1e-4:
            print(
                f"[{log_prefix}] Camera update period {update_period_s:.3f}s is not an "
                f"integer multiple of env step {float(env_step_dt):.3f}s; keeping the "
                "requested camera period instead of forcing every step."
            )
    scene_cfg = getattr(env_cfg, "scene", None)
    if scene_cfg is None:
        return []
    configured: list[str] = []
    for attr_name in dir(scene_cfg):
        if not attr_name.startswith("camera_"):
            continue
        camera_cfg = getattr(scene_cfg, attr_name, None)
        if camera_cfg is None:
            continue
        try:
            camera_cfg.update_period = update_period_s
            configured.append(attr_name.replace("camera_", ""))
        except Exception:
            continue
    if configured:
        print(
            f"[{log_prefix}] Camera sensors at {float(sensor_fps):.1f} Hz "
            f"(update_period={update_period_s:.3f}s): {', '.join(sorted(configured))}"
        )
    return configured
