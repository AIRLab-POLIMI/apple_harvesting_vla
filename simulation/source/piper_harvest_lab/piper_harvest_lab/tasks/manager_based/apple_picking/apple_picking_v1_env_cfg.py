"""HedgeV1 environment with its own lighting ranges, authored materials and near-rigid stems.

The configuration is isolated from V2 through scoped overrides and private stem-config copies.
V1 keeps the authored apple and leaf materials, so its appearance matches the hedge_v1 datasets
and evaluation batteries.
"""

from __future__ import annotations

import dataclasses
import os

import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from . import apple_picking_env_cfg as base


# =============================================================================
# V1 LIGHTING
# =============================================================================
# One lighting profile (no B profile): sun and dome far dimmer than the shared defaults,
# wider sun-pose and colour-temperature ranges.
V1_LIGHTING_OVERRIDES: dict[str, float | bool] = {
    "lighting_two_profiles": False,
    "sun_intensity_min": 2500.0,
    "sun_intensity_max": 5000.0,
    "sun_pitch_min": -55.0,
    "sun_pitch_max": -20.0,
    "sun_yaw_min": -60.0,
    "sun_yaw_max": 60.0,
    "sun_roll_min": -20.0,
    "sun_roll_max": 20.0,
    "sun_temp_min": 4500.0,
    "dome_intensity_min": 350.0,
    "dome_intensity_max": 800.0,
    "dome_temp_min": 5000.0,
    "dome_temp_max": 8000.0,
    "stage_light_intensity_min": 2000.0,
    "stage_light_intensity_max": 4000.0,
}


def randomize_lighting_v1(env, env_ids: torch.Tensor):
    """Run shared lighting randomization under the V1 ranges.

    Temporarily overrides only the fields in :data:`V1_LIGHTING_OVERRIDES` on
    the module-level ``RANDOM_CONFIG`` singleton, then restores them, so:
    - the shared function's behaviour for V2 is untouched (it never sees the
      overrides outside this call), and
    - runtime mutations that scripts apply to the same singleton (e.g.
      ``num_apples_min/max`` from record/dagger, ``ground_color_avoid_repeat``
      from eval) keep working: they are read live inside the call.
    """
    cfg = base.RANDOM_CONFIG
    saved = {k: getattr(cfg, k) for k in V1_LIGHTING_OVERRIDES}
    for k, v in V1_LIGHTING_OVERRIDES.items():
        setattr(cfg, k, v)
    try:
        base.randomize_lighting(env, env_ids)
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)

    # Apply the cool (bluish) dome tint of the V1 profile.
    try:
        import isaacsim.core.utils.stage as stage_utils
        from pxr import Gf
        stage = stage_utils.get_current_stage()
        dome = stage.GetPrimAtPath("/World/DomeLight")
        if dome.IsValid():
            dome.GetAttribute("inputs:color").Set(Gf.Vec3f(0.85, 0.92, 1.0))
    except Exception:
        pass


# =============================================================================
# V1 STEM PHYSICS
# =============================================================================
# V1 uses near-rigid, isotropic D6 translation drives. Each constraint receives a private
# configuration because joint creation is deferred; the shared V2 singleton remains untouched.
V1_STEM_OVERRIDES: dict[str, float] = {
    "lateral_stiffness": 5000.0,
    "lateral_damping": 100.0,
    "lateral_translation_limit_m": 0.01,
    "transz_drive_stiffness": 5000.0,
    "transz_drive_damping": 100.0,
    "transz_translation_limit_m": 0.01,
}


def reset_apple_stems_d6_v1(env, env_ids, apple_names=None, pose_ranges=None, randomize=True):
    """Reset V1 apples with private near-rigid D6 stem configurations.

    Joint creation is deferred, so each fresh constraint receives its private configuration
    after the shared reset without mutating the V2 ``STEM_CONFIG`` singleton.
    """
    base.reset_apple_stems_d6(
        env,
        env_ids,
        apple_names=apple_names,
        pose_ranges=pose_ranges,
        randomize=randomize,
        force_matte_material=False,
    )
    rigid_cfg = dataclasses.replace(base.STEM_CONFIG, **V1_STEM_OVERRIDES)
    for c in base._d6_constraints:
        c.config = rigid_cfg

    # The shared reset is called with ``force_matte_material=False`` above.
    # This is intentionally preventive: trying to restore the authored values
    # after the matte write is unreliable once RTX has compiled the shader.


# =============================================================================
# V1 SPECIAL SCENE LAYOUTS
# =============================================================================
# Share of resets drawn from the special layouts (clusters, lines, stacks --
# base.sample_special_config) instead of the uniform per-apple placement.
# This is only the scene default: the collector's autocollector profile sets
# its own share through ``--tune special_config_prob``, and the
# ``V1_SPECIAL_CONFIG_PROB`` env var overrides it in reset_apples_v1. Kept
# independent from ``V2_SPECIAL_CONFIG_PROB`` so the two hedges stay separately
# tunable.
# Setting this to 0.0 skips the extra APPLE_RNG draw entirely (rather than
# drawing and discarding), which keeps seeds reproducible against code paths
# that never make this draw.
V1_SPECIAL_CONFIG_PROB = 0.40


def reset_apples_v1(env, env_ids: torch.Tensor):
    """Reset V1 apples, drawing a special layout with ``V1_SPECIAL_CONFIG_PROB``.

    Mirrors ``reset_apples_v2``: on the special draw the sampler picks the
    layout, apple count and exact per-apple pose ranges; otherwise
    (``apple_names=None``) the shared base reset draws the count from
    ``RANDOM_CONFIG.num_apples_min/max`` and places apples uniformly. The
    ``V1_SPECIAL_CONFIG_PROB`` env var overrides the module constant (same
    pattern as V2's).
    """
    apple_names = None
    pose_ranges = None
    special_label = None
    prob = float(os.environ.get("V1_SPECIAL_CONFIG_PROB", V1_SPECIAL_CONFIG_PROB))
    # prob<=0 short-circuits before the uniform draw: zero extra APPLE_RNG
    # draws, keeping seeds reproducible against code paths that never draw
    # a special layout.
    if prob > 0.0 and float(base.APPLE_RNG.uniform(0.0, 1.0)) < prob:
        bounds = {
            "x": (float(base.RANDOM_CONFIG.spawn_x_min), float(base.RANDOM_CONFIG.spawn_x_max)),
            "y": (float(base.RANDOM_CONFIG.spawn_y_min), float(base.RANDOM_CONFIG.spawn_y_max)),
            "z": (float(base.RANDOM_CONFIG.spawn_z_min), float(base.RANDOM_CONFIG.spawn_z_max)),
        }
        apple_names, pose_ranges, special_label = base.sample_special_config(
            bounds, base.RED_APPLE_NAMES)
        print(f"[SPECIAL] (layout: {special_label})")
    reset_apple_stems_d6_v1(
        env,
        env_ids,
        apple_names=apple_names,
        pose_ranges=pose_ranges,
        randomize=True,
    )


# =============================================================================
# EVENTS + ENV CFG
# =============================================================================

@configclass
class EventCfgV1:
    """Base EventCfg with the V1 lighting, stem and material swaps.

    The active events keep authored apple/leaf materials, use the V1 lighting
    ranges, and leave the backdrop plane at its authored, distant pose with a
    randomized solid colour. V2-only plane movement and patch randomization are absent.
    """

    apple_scales_prestartup = EventTerm(
        func=base.set_apple_scales_prestartup,
        mode="prestartup",
    )

    # No apple-material event: V1 keeps the authored apple and leaf materials.

    reset_robot_root = EventTerm(
        func=base.reset_robot_root_state,
        mode="reset",
    )

    reset_apples = EventTerm(
        func=reset_apples_v1,
        mode="reset",
    )

    reset_lighting = EventTerm(
        func=randomize_lighting_v1,
        mode="reset",
    )

    reset_ground_color = EventTerm(
        func=base.randomize_ground_plane_color,
        mode="reset",
    )

    camera_poses_startup = EventTerm(
        func=base.set_camera_poses,
        mode="startup",
    )

    camera_poses_reset = EventTerm(
        func=base.set_camera_poses,
        mode="reset",
    )


@configclass
class ApplePickingV1EnvCfg(base.ApplePickingEnvCfg):
    """HedgeV1 env: base ApplePickingEnvCfg + V1 events (lighting, stems, authored materials)."""

    events: EventCfgV1 = EventCfgV1()
