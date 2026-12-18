"""Isaac-free validation for the autonomous collector."""

from __future__ import annotations

import json
import math
from pathlib import Path


def parse_weight_spec(spec: str, label: str, key_min: int, key_max: int) -> dict[int, float]:
    """Parse explicit ``k:w`` or positional weights and enforce finite mass."""
    out: dict[int, float] = {}
    parts = [part.strip() for part in str(spec).split(",") if part.strip()]
    for idx, part in enumerate(parts):
        try:
            if ":" in part:
                key_text, value_text = part.split(":", 1)
                key, value = int(key_text), float(value_text)
            else:
                key, value = key_min + idx, float(part)
        except ValueError as exc:
            raise ValueError(f"{label}: bad entry {part!r}") from exc
        if not (key_min <= key <= key_max) or not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"{label}: bad entry {part!r} "
                f"(keys {key_min}..{key_max}, finite weight >= 0)"
            )
        if key in out:
            raise ValueError(f"{label}: repeated key {key}")
        out[key] = value
    if not out or sum(out.values()) <= 0.0:
        raise ValueError(f"{label}: needs at least one positive weight")
    return out


def load_forced_scene(path: str, *, allowed_names: set[str] | None = None) -> dict:
    """Load and validate a failed-episode sidecar used by ``--scene_json``."""
    scene_path = Path(path).expanduser().resolve()
    try:
        with scene_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid --scene_json {scene_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid --scene_json {scene_path}: root must be a JSON object")
    apples = payload.get("apples0")
    if not isinstance(apples, list) or not apples:
        raise ValueError(
            f"invalid --scene_json {scene_path}: 'apples0' must be a non-empty list"
        )
    seen: set[str] = set()
    for index, apple in enumerate(apples):
        if not isinstance(apple, dict) or not isinstance(apple.get("name"), str):
            raise ValueError(
                f"invalid --scene_json {scene_path}: apples0[{index}] needs a string 'name'"
            )
        name = apple["name"]
        if allowed_names is not None and name not in allowed_names:
            raise ValueError(
                f"invalid --scene_json {scene_path}: apples0[{index}] names "
                f"unknown apple {name!r}; allowed values are {sorted(allowed_names)}"
            )
        if name in seen:
            raise ValueError(f"invalid --scene_json {scene_path}: repeated apple {name!r}")
        seen.add(name)
        position = apple.get("robot", apple.get("world"))
        if (
            not isinstance(position, list)
            or len(position) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in position
            )
        ):
            raise ValueError(
                f"invalid --scene_json {scene_path}: apples0[{index}] needs "
                "a finite 3-vector in 'robot' or 'world'"
            )
    return payload
