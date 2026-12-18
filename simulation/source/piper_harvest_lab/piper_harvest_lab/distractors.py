"""Distractor apples and non-apple distractor objects.

A *distractor* is an apple-shaped body in the scene that the robot must not pick:
either an apple painted a non-target colour, or an apple whose visual mesh is
replaced by another object entirely (a lemon, an orange, ...). They exist to test
whether a policy has learned "pick red apples" or merely "pick whatever is there".

This module provides shared tables and assignment logic to the scene picker and
recording commands. Accepting ``base_cfg_module`` as an argument keeps it importable
before the Isaac app is launched.

The object USDs resolve from the NVIDIA Omniverse content servers, so the first
run with ``--distractor_objects`` needs internet; they are cached afterwards.
"""

from __future__ import annotations

import os

__all__ = [
    "SUPPORTED_COLORS", "OOD_OBJECT_USD_PATHS", "OOD_OBJECT_SCALES",
    "OOD_OBJECT_ORIENTS", "OOD_COLOR_RGB", "DEFAULT_INSTRUCTION",
    "validate_selection", "appearance_spec", "object_visual_spec",
    "assign_appearances", "apply_assigned_visuals", "instruction_for_target_colors",
]

SUPPORTED_COLORS = {"red", "green", "blue", "yellow", "cyan", "purple"}

# Non-apple distractor object USDs (Omniverse payloads, cached on first run).
OOD_OBJECT_USD_PATHS = {
    "lemon":  "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/Decor/Tchotchkes/Lemon_02.usd",
    "orange": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/Decor/Tchotchkes/Orange_03.usd",
    "kiwi":   "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/Food/Fruit/Kiwi01.usd",
    "onion":  "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Residential/Food/Vegetables/RedOnion.usd",
}

# Per-object visual scale (uniform Xform op on the override child of the apple
# body). Tuned empirically: the Omniverse assets have varied native bbox sizes.
OOD_OBJECT_SCALES = {"lemon": 2.5, "orange": 1.05, "kiwi": 1.0, "onion": 1.0}

# Per-object visual orientation (quaternion wxyz, identity = no rotation).
# Lemon_02 has its long axis horizontal natively; rotate 90 deg on Y so it stands
# up like an apple with the stem pointing up.
OOD_OBJECT_ORIENTS = {
    "lemon":  [0.7071068, 0.0, 0.7071068, 0.0],
    "orange": [1.0, 0.0, 0.0, 0.0],
    "kiwi":   [1.0, 0.0, 0.0, 0.0],
    "onion":  [1.0, 0.0, 0.0, 0.0],
}

# Fallback flat colours, used when no texture ships for that colour.
OOD_COLOR_RGB = {
    "red":    [0.92, 0.12, 0.12],
    "green":  [0.16, 0.70, 0.20],
    "blue":   [0.12, 0.28, 0.92],
    "yellow": [0.95, 0.84, 0.15],
    "cyan":   [0.10, 0.78, 0.84],
    "purple": [0.60, 0.28, 0.82],
}

_OOD_TEXTURE_FILES = {
    "green":  "green_apple.png",
    "blue":   "blue_apple.png",
    "yellow": "yellow_apple.png",
    "purple": "purple_apple.png",
    "cyan":   "azur_apple.png",
}

DEFAULT_INSTRUCTION = "Pick the red apples one by one and place them into the green basket"


def instruction_for_target_colors(target_colors) -> str:
    """Return a truthful default instruction for a target-colour selection."""
    colors = sorted(set(target_colors or ()))
    if not colors:
        return "Do not pick any apples; leave all distractors in place"
    if len(colors) == 1:
        label = colors[0]
    else:
        label = ", ".join(colors[:-1]) + f" and {colors[-1]}"
    return f"Pick the {label} apples one by one and place them into the green basket"


def validate_selection(apple_colors, distractor_colors, distractor_objects) -> list[str]:
    """Return a list of human-readable problems; empty means the selection is valid."""
    problems = []
    unsupported = (set(apple_colors or ()) | set(distractor_colors or ())) - SUPPORTED_COLORS
    if unsupported:
        problems.append(
            f"unsupported colors: {sorted(unsupported)}. Supported: {sorted(SUPPORTED_COLORS)}"
        )
    bad = set(distractor_objects or ()) - set(OOD_OBJECT_USD_PATHS)
    if bad:
        problems.append(
            f"unsupported distractor objects: {sorted(bad)}. "
            f"Supported: {sorted(OOD_OBJECT_USD_PATHS)}"
        )
    overlap = set(apple_colors or ()) & set(distractor_colors or ())
    if overlap:
        problems.append(
            f"colors cannot be both targets and distractors: {sorted(overlap)}"
        )
    if not (apple_colors or distractor_colors or distractor_objects):
        problems.append(
            "at least one of --apple_colors, --distractor_colors, --distractor_objects "
            "must be non-empty"
        )
    return problems


def _texture_path(base_cfg_module, color: str) -> str:
    filename = _OOD_TEXTURE_FILES.get(color)
    if filename is None:
        return ""
    return os.path.join(
        base_cfg_module.assets_path, "usd", "extra", "textures_apples", filename,
    )


def appearance_spec(base_cfg_module, color_name: str) -> dict:
    """Visual spec for a coloured apple (shipped texture if present, else flat RGB)."""
    path = _texture_path(base_cfg_module, color_name)
    if path and os.path.exists(path):
        return {"texture_path": path}
    return {"albedo_rgb": list(OOD_COLOR_RGB[color_name])}


def object_visual_spec(object_name: str) -> dict:
    """Visual spec that replaces an apple's mesh with a non-apple object."""
    return {
        "visual_usd_path": OOD_OBJECT_USD_PATHS[object_name],
        "visual_object_name": object_name,
        "visual_scale": float(OOD_OBJECT_SCALES.get(object_name, 1.0)),
        "visual_orient_wxyz": list(OOD_OBJECT_ORIENTS.get(object_name, [1.0, 0.0, 0.0, 0.0])),
    }


def assign_appearances(
    base_cfg_module,
    apple_names: list[str],
    *,
    target_colors=("red",),
    distractor_colors=(),
    distractor_objects=(),
) -> tuple[list[str], dict[str, dict]]:
    """Split ``apple_names`` into (target_names, appearance-by-name).

    With no distractor pool configured every apple is a target, drawing its visual
    from ``target_colors``. With both pools, a random 1..n-1 subset becomes
    distractors so at least one target remains. With an empty target pool, every
    apple becomes a distractor: this is the explicit distractor-only case.

    Randomness comes from ``base_cfg_module.APPLE_RNG`` so a seeded run reproduces.
    """
    if not apple_names:
        return [], {}

    target_colors = sorted(set(target_colors or ()))
    distractor_colors = sorted(set(distractor_colors or ()))
    distractor_objects = list(distractor_objects or ())
    n = len(apple_names)
    appearance: dict[str, dict] = {}

    if not target_colors:
        if not distractor_colors and not distractor_objects:
            raise ValueError("assign_appearances needs a target or distractor pool")
        pool = ([('color', color) for color in distractor_colors]
                + [('object', obj) for obj in distractor_objects])
        for name in apple_names:
            kind, value = pool[int(base_cfg_module.APPLE_RNG.integers(0, len(pool)))]
            appearance[name] = (object_visual_spec(value) if kind == "object"
                                else appearance_spec(base_cfg_module, value))
        return [], appearance

    def target_spec() -> dict:
        color = target_colors[int(base_cfg_module.APPLE_RNG.integers(0, len(target_colors)))]
        return appearance_spec(base_cfg_module, color)

    if (not distractor_colors and not distractor_objects) or n == 1:
        for name in apple_names:
            appearance[name] = target_spec()
        return list(apple_names), appearance

    pool = [("color", c) for c in distractor_colors] + [("object", o) for o in distractor_objects]
    rng = base_cfg_module.APPLE_RNG
    n_distractors = int(rng.integers(1, n))                       # [1, n-1]
    distractor_idxs = {int(i) for i in rng.choice(n, size=n_distractors, replace=False)}

    target_names: list[str] = []
    for i, name in enumerate(apple_names):
        if i in distractor_idxs:
            kind, value = pool[int(rng.integers(0, len(pool)))]
            appearance[name] = (object_visual_spec(value) if kind == "object"
                                else appearance_spec(base_cfg_module, value))
        else:
            target_names.append(name)
            appearance[name] = target_spec()
    return target_names, appearance


def apply_assigned_visuals(base_cfg_module, appearance: dict[str, dict],
                           log_prefix: str = "DISTRACTOR") -> None:
    """Push each apple's visual spec into the live stage via the env's helper."""
    for name, spec in appearance.items():
        prim_name = name.replace("apple", "Apple")
        try:
            base_cfg_module._apply_apple_visual_spec(f"/World/envs/env_0/{prim_name}", spec)
            label = spec.get("visual_object_name") or (
                "texture" if spec.get("texture_path")
                else f"rgb={spec.get('albedo_rgb')}" if spec.get("albedo_rgb")
                else "default"
            )
            extra = ""
            if "visual_scale" in spec:
                extra += f" scale={spec['visual_scale']}"
            if "visual_orient_wxyz" in spec:
                extra += f" orient={spec['visual_orient_wxyz']}"
            print(f"[{log_prefix}] {name} -> {label}{extra}")
        except Exception as exc:
            print(f"[{log_prefix}] WARN: visual spec for {name} failed: {exc!r}")
