"""
Unified scene JSON schema for scene_picker and eval_policy.

Loads scene JSONs, filling the fields a file may omit with fallbacks (see
``load_scenes_json``), and writes new JSONs in the canonical schema.
"""

import json
from pathlib import Path
from typing import Any

from piper_harvest_lab.task_presets import TASK_PRESETS


class SceneValidationError(ValueError):
    """A scene dict does not satisfy the canonical schema (docs/scenes.md)."""


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def validate_scene_config(
    scene: dict[str, Any],
    *,
    index: int | None = None,
    source: str | Path | None = None,
) -> dict[str, Any]:
    """Enforce the canonical per-scene schema; raise ``SceneValidationError``.

    Checks (see docs/scenes.md, "Scene JSON schema"):
      - ``scene`` names one of the real task presets;
      - ``apple_names`` is present and is a list of strings;
      - ``target_names`` is present and is a list of strings (``[]`` is legal:
        a distractor-only scene);
      - ``target_names`` is a subset of ``apple_names``;
      - a spatial configuration is present: ``pose_ranges`` (non-empty list)
        and/or ``apple_world_positions`` (non-empty dict), so the scene can be
        rebuilt exactly.

    Every problem found is reported, each message naming the field and the
    scene (index, plus ``scene_label`` when the scene carries one, plus the
    source file when known). Returns the scene unchanged when valid.
    """
    problems: list[str] = []

    scene_kind = scene.get("scene")
    if scene_kind not in TASK_PRESETS:
        problems.append(
            f"'scene' must be one of {sorted(TASK_PRESETS)!r}, got {scene_kind!r}"
        )

    for field in ("apple_names", "target_names"):
        if field not in scene:
            problems.append(f"required field '{field}' is missing")
        elif not _is_str_list(scene[field]):
            problems.append(
                f"'{field}' must be a list of strings, got "
                f"{type(scene[field]).__name__}: {scene[field]!r}"
            )

    if _is_str_list(scene.get("apple_names")) and _is_str_list(scene.get("target_names")):
        extras = [t for t in scene["target_names"] if t not in scene["apple_names"]]
        if extras:
            problems.append(
                f"'target_names' must be a subset of 'apple_names': "
                f"{extras} not in {scene['apple_names']}"
            )

    pose_ranges = scene.get("pose_ranges")
    world_positions = scene.get("apple_world_positions")
    if "pose_ranges" in scene and not isinstance(pose_ranges, list):
        problems.append(
            f"'pose_ranges' must be a list, got {type(pose_ranges).__name__}"
        )
    if "apple_world_positions" in scene and not isinstance(world_positions, dict):
        problems.append(
            f"'apple_world_positions' must be a dict of name -> [x, y, z], got "
            f"{type(world_positions).__name__}"
        )
    has_spatial = (isinstance(pose_ranges, list) and len(pose_ranges) > 0) or (
        isinstance(world_positions, dict) and len(world_positions) > 0
    )
    if not has_spatial and "pose_ranges" not in scene and "apple_world_positions" not in scene:
        problems.append(
            "no spatial configuration: needs 'pose_ranges' and/or "
            "'apple_world_positions' to rebuild the scene exactly"
        )
    elif not has_spatial and not problems:
        problems.append(
            "spatial configuration is empty: 'pose_ranges' / "
            "'apple_world_positions' contain no entries"
        )

    if problems:
        where = "scene" if index is None else f"scene {index}"
        label = scene.get("scene_label")
        if isinstance(label, str) and label:
            where += f" ({label!r})"
        if source is not None:
            where += f" in {source}"
        raise SceneValidationError(where + ": " + "; ".join(problems))
    return scene


def load_scenes_json(
    path: str | Path, *, validate: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load scenes from a JSON file, normalizing to the canonical schema.

    Fills the fields a scene may omit:
    - If ``target_names`` is missing, infers all apples as targets.
    - If ``scene`` is missing per-scene, falls back to ``scene_kind``, then to
      the root ``task`` (or ``picker_task``).
    - If ``instruction`` is missing, falls back to ``task_prompt``.
    - If ``aux_cam`` is missing, defaults to ``"right"`` when the root
      ``front_camera_preset`` is a right-camera preset, else to ``"front"``.

    After normalization every scene is checked with ``validate_scene_config``
    (pass ``validate=False`` to load a file that does not satisfy it, as-is).

    Returns:
        (scenes, root_metadata) where scenes is a list of normalized dicts
        and root_metadata contains file-level fields such as task and source.

    Raises:
        SceneValidationError: a scene is missing required fields, mistypes
            them, names an unknown task preset, lists a target that is not an
            apple, or has no spatial configuration; the message names the
            field and the scene.
    """
    path = Path(path)
    with open(path) as f:
        data = json.load(f)

    scenes_raw = data.get("scenes", [])
    root_task = data.get("task", data.get("picker_task", None))

    # Determine front_camera_preset from root if present
    root_front_preset = data.get("front_camera_preset", None)

    scenes = []
    for s in scenes_raw:
        scene = dict(s)  # shallow copy

        # target_names fallback: all apples are targets
        if "target_names" not in scene:
            scene["target_names"] = list(scene.get("apple_names", []))

        # scene fallback: root task
        if "scene" not in scene:
            scene["scene"] = scene.get("scene_kind", root_task)

        # instruction fallback: task_prompt
        if "instruction" not in scene:
            scene["instruction"] = scene.get("task_prompt", None)

        # Both supported right-camera preset names map to the same aux camera.
        if "aux_cam" not in scene:
            if root_front_preset in ("scout_base_right", "legacy_right"):
                scene["aux_cam"] = "right"
            else:
                scene["aux_cam"] = "front"

        if validate:
            validate_scene_config(scene, index=len(scenes), source=path)
        scenes.append(scene)

    # Collect root metadata (everything except scenes)
    root_metadata = {k: v for k, v in data.items() if k != "scenes"}

    return scenes, root_metadata


def save_scenes_json(
    path: str | Path,
    scenes: list[dict[str, Any]],
    *,
    scene_type: str | None = None,
    source: str = "scene_picker",
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Write scenes to a JSON file in the canonical schema.

    Args:
        path: Output file path.
        scenes: List of scene dicts (should include at minimum:
            apple_names, target_names, and pose_ranges or apple_world_positions).
        scene_type: Task/scene type ("hedge_v2" or "hedge_v1").
        source: Tool that generated the file.
        extra_metadata: Additional root-level metadata.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    root: dict[str, Any] = {
        "source": source,
        "scene_count": len(scenes),
    }
    if scene_type is not None:
        root["task"] = scene_type
    if extra_metadata:
        root.update(extra_metadata)
    root["scenes"] = scenes

    with open(path, "w") as f:
        json.dump(root, f, indent=2, default=str)
