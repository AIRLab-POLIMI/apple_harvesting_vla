"""
Apple Picking Environment

Features:
- D6 stem constraints; detachment by vertical force or by the "rotation" rule
  (StemConfig.detach_model).
- 8 DOF sim control (6 arm + 2 gripper fingers).
- 2 RGB cameras (ego, front) at 640x360.

Dataset conversion is handled in the recorder, not in this env.
"""

import json
import os
import re
import math
import colorsys
import torch
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pxr import UsdPhysics, Gf, PhysxSchema, Usd, Sdf, UsdGeom, UsdShade
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg, ContactSensorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils import configclass
from isaaclab.sim import get_current_stage

from isaaclab.envs.mdp import (
    JointPositionActionCfg,
    joint_pos,
    image,
)

from piper_harvest_lab import assets
from piper_harvest_lab.cluster_layout import (
    APPLE_Z_RATIO,
    fit_cluster_to_bounds,
    l_shape_centers,
    tight_cluster_centers,
    touching_line_centers,
)
from piper_harvest_lab import stem_models

assets_path = os.path.dirname(os.path.abspath(assets.__file__))


# =============================================================================
# CONFIGURATION
# =============================================================================

# The Scout in Final_PiperAndScout_v2.usd is static (no physics/joints), so the scene needs
# no base locking.


# =============================================================================
# STEM CONFIGURATION
# =============================================================================

@dataclass
class StemConfig:
    """
    Stem D6 limits and drives, and the detach rule (``detach_model``): "vertical" detaches
    on a vertical force threshold only (no angle constraint); "rotation" adds bending and
    torsion limits.
    """

    swing_limit_deg: float = 90.0
    twist_limit_deg: float = 90.0
    translation_limit_m: float = 0.01       # Not read by the D6 joint: transZ uses
                                            # transz_translation_limit_m, transX/Y use
                                            # lateral_translation_limit_m (below).

    # Detachment thresholds
    break_angle_deg: float = 0.0            # No angular constraint
    break_force: float = 30.0               # Minimum vertical force (N)
    min_angle_for_force_deg: float = 0.0    # Compatibility diagnostic field

    # Detach stiffness: the detach rules turn a downward drop into a force with it (drop x
    # detach_stiffness, against break_force: 30 N at 6 mm). It is separate from the physical
    # PhysX drives, which are soft along the stem, so the detach threshold does not depend on
    # them. joint_stiffness and joint_damping are not read by this module; the transZ PhysX
    # drive uses transz_drive_stiffness below, not joint_stiffness.
    detach_stiffness: float = 5000.0
    joint_stiffness: float = 5000.0
    joint_damping: float = 100.0

    # Compliant per-axis D6 drives let clustered neighbours yield laterally and upward under
    # finger contact. Detachment still uses ``detach_stiffness`` and is independent of these
    # physical drive values; the translation limits bound the available compliance.
    lateral_stiffness: float = 250.0
    lateral_damping: float = 7.0
    lateral_translation_limit_m: float = 0.035
    transz_drive_stiffness: float = 1000.0
    transz_drive_damping: float = 20.0
    transz_translation_limit_m: float = 0.025     # along-stem travel cap (up-yield; detach at 6mm down)

    # A weak rotational drive keeps apples hanging gravity-stable at rest; the
    # collector raises rot_stiffness when apple tilt is enabled so a tilted
    # rest-orientation holds against gravity.
    rot_stiffness: float = 1.0
    rot_damping: float = 0.5

    mass: float = 0.2

    # Detach rule (stem_models.py). "vertical": the rule above, the drop of the socket below
    # its anchor times detach_stiffness against break_force. "rotation": traction from the
    # drop of the fruit centre, plus bending of the stem axis past tilt_break_deg and
    # torsion about it past torsion_break_deg.
    detach_model: str = "vertical"
    tilt_break_deg: float = stem_models.TILT_BREAK_DEG
    torsion_break_deg: float = stem_models.TORSION_BREAK_DEG


STEM_CONFIG = StemConfig()


# =============================================================================
# RANDOMIZATION CONFIGURATION
# =============================================================================

@dataclass
class RandomizationConfig:
    """Configuration for environment randomization."""

    # Number of apples (1-4)
    num_apples_min: int = 1
    num_apples_max: int = 4

    # Weights of the draw of extra unripe apples (besides the red ones). With
    # UNRIPE_APPLE_NAMES empty (see there) no unripe apple can spawn whatever these say;
    # the draw itself is load-bearing for the APPLE_RNG stream.
    unripe_prob_none: float = 1.0
    unripe_prob_one: float = 0.0
    unripe_prob_two: float = 0.0

    # Use USD variants for the apples (apple0..4 / apple_unripe0..2)
    apple_use_usd_variants: bool = True
    apple_variant_debug: bool = False
    # Deep-red matte: without this, the Omniverse Apple payload renders pale, washed-out and
    # almost light-independent under this scene's lights, and diffuse_tint has no visible
    # effect. The payload's own metallic map is uniformly zero, so what changes the render is
    # flattening the glossy roughness/specular response, not the metallic channel -- see
    # _force_apple_matte_dielectric for the full rationale. Set False to disable.
    apple_matte_dielectric: bool = True
    apple_roughness: float = 0.72     # matte -> soft/dim specular (replaces the glossy roughness map)
    apple_specular: float = 0.10      # subtle sheen, deep-red body dominates
    # Render timing: RTX bakes the MDL material at the first render, so per-reset apple material
    # edits are ignored, while prestartup edits (like set_apple_scales_prestartup's) reach the
    # render -> apply the matte apple material and its solid colour at prestartup (before the
    # first render). apple0.usda has defaultPrim=World (no material override), so the visible
    # shader sits at .../Apple_1/Apple/Looks/Apple_Mat/Shader.
    apple_material_prestartup: bool = True
    # Apple diffuse colour (solid, via the matte-dielectric path -- the OmniPBR ignores the
    # texture as a plain input, so a solid diffuse_color_constant is what actually renders). Deep
    # crimson for ripe apples, green for unripe.
    apple_red_color: tuple = (0.42, 0.055, 0.05)     # deep crimson (ripe)
    apple_unripe_color: tuple = (0.16, 0.33, 0.05)   # green (unripe)
    # Debug override: if non-empty, forces all apples to this one colour (e.g. (0,1,0)=green) to
    # confirm the material path reaches the render. Empty () = off (use the per-apple colours above).
    apple_debug_solid: tuple = ()
    # Keep the no-texture variant in the mix: this is not the solid apple_red_color
    # fallback (which hedge_v1 never applies), it is the apple payload's own authored
    # USD albedo. It must stay enabled because this appearance also occurs at
    # evaluation/deployment time; leaving it out of training would have the policy
    # evaluated on an apple appearance it never saw during training.
    apple_solid_variant: bool = True
    # One variety per scene: a single red texture is drawn at reset and every apple
    # of that episode wears it, so the variety changes between episodes and not
    # within one. With True the deck is shuffled and dealt one variety per apple,
    # which puts several appearances in the same episode.
    apple_texture_per_apple: bool = False
    stem_use_socket_offset: bool = True
    stem_socket_offset_xy_scale: float = 1.0
    stem_socket_offset_z_scale: float = 1.0
    stem_socket_extra_up_m: float = 0.005
    stem_joint_debug: bool = False
    stem_joint_warn_distance_m: float = 0.05
    gripper_joint_realtime_log: bool = False
    gripper_joint_log_hz: float = 10.0

    # Spawn volume relative to the base link (meters)
    # Axes: +x forward, +y left, +z up
    # Sized so random apples stay inside the front camera's view.
    spawn_x_min: float = 0.40
    spawn_x_max: float = 0.63
    spawn_y_min: float = -0.23
    spawn_y_max: float = 0.23
    spawn_z_min: float = 0.15
    spawn_z_max: float = 0.47
    # A small positive skin gap prevents PhysX interpenetration while preserving tight clusters.
    spawn_min_skin_gap_m: float = 0.002

    # Per-apple stem-axis tilt: left-right only (roll about world X -> stem leans
    # toward +/-Y). Only a fraction apple_tilt_prob of apples are tilted (rest stay
    # stem-up); tilted ones get a magnitude uniform in [apple_tilt_min_deg,
    # apple_tilt_max_deg] with random sign. 0.0 max = disabled. The collector sets
    # these + STEM_CONFIG.rot_stiffness via --apple_tilt_max_deg/--apple_tilt_prob.
    # The grasp reads root_quat_w -> aligns j6 to the lean + twists toward the lean side.
    apple_tilt_max_deg: float = 0.0
    apple_tilt_min_deg: float = 12.0
    apple_tilt_prob: float = 1.0

    # Apple scale randomization
    apple_scale_min: float = 0.7
    apple_scale_max: float = 0.9


    # Single daylight profile: the dome lifts foliage midtones and the sun preserves directional
    # highlights. V1 scopes its own lighting overrides around the shared randomizer.
    sun_intensity_min: float = 11500.0
    sun_intensity_max: float = 14500.0
    dome_intensity_min: float = 22000.0
    dome_intensity_max: float = 26000.0
    # Sun angle (degrees)
    # Mild angular variation keeps a consistent light direction while retaining robustness.
    sun_pitch_min: float = -45.0
    sun_pitch_max: float = -30.0
    sun_yaw_min: float = -25.0
    sun_yaw_max: float = 25.0
    sun_roll_min: float = -10.0
    sun_roll_max: float = 10.0
    # Sun/Dome color temperature (Kelvin)
    sun_temp_min: float = 5500.0
    sun_temp_max: float = 6500.0
    dome_temp_min: float = 5500.0
    dome_temp_max: float = 7000.0
    # Optional secondary lighting profile B (sunny), drawn with probability
    # lighting_profile_B_prob when lighting_two_profiles is True.
    lighting_two_profiles: bool = False
    lighting_profile_B_prob: float = 0.5
    sun_intensity_B_min: float = 15000.0
    sun_intensity_B_max: float = 19000.0
    # Sunny-profile ambient fill keeps wrist-camera shadows readable.
    dome_intensity_B_min: float = 10500.0
    dome_intensity_B_max: float = 12000.0
    sun_temp_B_min: float = 4800.0   # warmer (golden direct sun); lower Kelvin = warmer
    sun_temp_B_max: float = 5800.0
    dome_temp_B_min: float = 6000.0
    dome_temp_B_max: float = 7500.0
    stage_light_intensity_B_min: float = 1500.0
    stage_light_intensity_B_max: float = 3000.0
    # HDRI (lat-long) paths for dome light. Leave empty to disable.
    hdri_paths: tuple[str, ...] = ()
    hdri_probability: float = 0.0

    # Single stage light randomization
    stage_light_intensity_min: float = 600.0
    stage_light_intensity_max: float = 1500.0
    stage_light_radius_min: float = 0.12
    stage_light_radius_max: float = 0.30
    stage_light_pos_x_min: float = 0.10
    stage_light_pos_x_max: float = 0.60
    stage_light_pos_y_min: float = -0.80
    stage_light_pos_y_max: float = 0.80
    stage_light_pos_z_min: float = 0.90
    stage_light_pos_z_max: float = 1.60
    stage_light_pitch_min: float = -80.0
    stage_light_pitch_max: float = -20.0
    stage_light_yaw_min: float = -180.0
    stage_light_yaw_max: float = 180.0
    # Stage light colour: "warm", "colored", "mixed"
    # Keep warm to avoid frequent colored casts in teleop.
    stage_light_color_mode: str = "warm"
    stage_light_colored_prob: float = 0.0

    # Apple albedo variation (disabled when USD variants are used)
    apple_albedo_variation: bool = False
    apple_albedo_green_prob: float = 0.15
    # Ground/plane color randomization: "neutral", "vivid", "mixed"
    ground_color_mode: str = "vivid"
    ground_vivid_prob: float = 0.0
    # Avoid near-identical consecutive ground colors at reset (variety for data
    # recording). Eval turns this off so a scene's N repeats reproduce identically
    # (same scene_seed -> same color) instead of "deterministic but different".
    ground_color_avoid_repeat: bool = True


RANDOM_CONFIG = RandomizationConfig()
APPLE_RNG = np.random.default_rng()

RED_APPLE_USD_VARIANTS = (
    f"{assets_path}/usd/apple0.usda",
    f"{assets_path}/usd/apple1.usda",
    f"{assets_path}/usd/apple2.usda",
    f"{assets_path}/usd/apple3.usda",
    f"{assets_path}/usd/apple4.usda",
)

UNRIPE_APPLE_USD_VARIANTS = (
    f"{assets_path}/usd/apple_unripe0.usda",
    f"{assets_path}/usd/apple_unripe1.usda",
    f"{assets_path}/usd/apple_unripe2.usda",
)

RED_APPLE_NAMES = ["apple_1", "apple_2", "apple_3", "apple_4", "apple_5"]

# Unripe apples are not spawned. The list is empty and there are no
# Apple_unripe* rigid objects in the scene below, so ALL_APPLE_NAMES ==
# RED_APPLE_NAMES and every `name.startswith("apple_unripe")` branch in this file
# is unreachable: the pose restriction, the green solid colour, the unripe texture
# assignment and the reset counters never fire. Filling the list is therefore not
# enough to spawn them -- the scene needs the rigid objects too.
#
# The branches are kept because two of them spend draws from APPLE_RNG on every
# reset: _sample_unripe_count() (one draw, also on hedge_v2 through
# _sample_v2_active_apple_names) and the UNRIPE_APPLE_TEX_VARIANTS index below.
# APPLE_RNG is reseeded per episode from the run seed, so removing either draw
# shifts the whole stream and a given seed stops reproducing its apple layout.
# The non-target fruit that is live is a different mechanism: see
# ``piper_harvest_lab.distractors``, which recolours or re-skins red apples.
UNRIPE_APPLE_NAMES: list[str] = []
ALL_APPLE_NAMES = RED_APPLE_NAMES + UNRIPE_APPLE_NAMES

# Curated color pools to avoid near-identical HSV shades for the ground plane.
# Vivid: strong chromatic colors. Neutral: black/white/gray/earth tones.
GROUND_VIVID_COLOR_PALETTE: tuple[tuple[float, float, float], ...] = (
    # 21 crisp, distinct colors (numbered 01-25 without the greens 08-11): from black to
    # white, passing through every hue but green
    (0.00, 0.00, 0.00),  # 01 - black
    (0.15, 0.15, 0.15),  # 02 - near-black dark gray
    (0.50, 0.00, 0.00),  # 03 - dark red / maroon
    (1.00, 0.00, 0.00),  # 04 - red
    (1.00, 0.27, 0.00),  # 05 - orange-red
    (1.00, 0.55, 0.00),  # 06 - orange
    (1.00, 1.00, 0.00),  # 07 - yellow
    # 08-11 no greens (chartreuse/dark-green/lime/spring-green): the hedge foliage is already
    # green, so a green backdrop blends in and adds no colour through the gaps. Without them
    # the plane always contrasts the hedge.
    (0.00, 0.50, 0.50),  # 12 - dark teal
    (0.00, 1.00, 1.00),  # 13 - cyan
    (0.00, 0.50, 1.00),  # 14 - azure / sky blue
    (0.00, 0.00, 0.50),  # 15 - navy
    (0.00, 0.00, 1.00),  # 16 - blue
    (0.29, 0.00, 0.51),  # 17 - indigo
    (0.54, 0.17, 0.89),  # 18 - violet
    (0.75, 0.00, 0.75),  # 19 - purple
    (1.00, 0.00, 1.00),  # 20 - magenta
    (1.00, 0.00, 0.40),  # 21 - deep pink
    (0.55, 0.27, 0.07),  # 22 - brown
    (0.40, 0.40, 0.40),  # 23 - dark gray
    (0.75, 0.75, 0.75),  # 24 - light gray
    (1.00, 1.00, 1.00),  # 25 - white
)

GROUND_NEUTRAL_COLOR_PALETTE: tuple[tuple[float, float, float], ...] = (
    (1.00, 1.00, 1.00),  # white
    (0.90, 0.90, 0.88),  # warm white
    (0.85, 0.85, 0.85),  # light gray
    (0.75, 0.75, 0.72),  # warm light gray
    (0.65, 0.65, 0.65),  # silver gray
    (0.50, 0.50, 0.50),  # mid gray
    (0.35, 0.35, 0.35),  # dark gray
    (0.55, 0.27, 0.07),  # brown
    (0.65, 0.45, 0.20),  # tan
    (0.42, 0.56, 0.14),  # olive
    (0.72, 0.60, 0.45),  # sand
    (0.58, 0.44, 0.30),  # wood
)

_LAST_GROUND_COLOR_RGB: tuple[float, float, float] | None = None


# =============================================================================
# RANDOMIZATION FUNCTIONS
# =============================================================================

def _kelvin_to_rgb(temp_k: float) -> tuple[float, float, float]:
    """Approximate blackbody color for a given temperature in Kelvin."""
    t = max(1000.0, min(40000.0, float(temp_k))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        if t <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0
    r = max(0.0, min(255.0, r)) / 255.0
    g = max(0.0, min(255.0, g)) / 255.0
    b = max(0.0, min(255.0, b)) / 255.0
    return (r, g, b)


def _set_dome_texture(prim, texture_path: str) -> bool:
    if not prim or not prim.IsValid():
        return False
    attr = prim.GetAttribute("inputs:texture:file")
    if attr and attr.IsValid():
        attr.Set(Sdf.AssetPath(texture_path))
        return True
    attr = prim.GetAttribute("inputs:texture")
    if attr and attr.IsValid():
        attr.Set(Sdf.AssetPath(texture_path))
        return True
    try:
        attr = prim.CreateAttribute("inputs:texture:file", Sdf.ValueTypeNames.Asset)
        attr.Set(Sdf.AssetPath(texture_path))
        return True
    except Exception:
        return False


def _quat_from_euler_xyz_deg(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    rx, ry, rz = [math.radians(a) for a in (rx, ry, rz)]
    cx = math.cos(rx / 2.0); sx = math.sin(rx / 2.0)
    cy = math.cos(ry / 2.0); sy = math.sin(ry / 2.0)
    cz = math.cos(rz / 2.0); sz = math.sin(rz / 2.0)
    w = cx * cy * cz - sx * sy * sz
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    return (w, x, y, z)


_DIFFUSE_TEXTURE_RE = re.compile(r"inputs:diffuse_texture\\s*=\\s*@([^@]+)@")


def _extract_diffuse_texture_path(usd_path: str) -> Optional[str]:
    try:
        text = Path(usd_path).read_text()
    except Exception:
        return None
    match = _DIFFUSE_TEXTURE_RE.search(text)
    if not match:
        return None
    rel_path = match.group(1).strip()
    if rel_path.startswith("./"):
        return str(Path(usd_path).parent / rel_path[2:])
    return rel_path


def _build_texture_variants(usd_paths: tuple[str, ...]) -> tuple[Optional[str], ...]:
    textures: list[Optional[str]] = []
    for usd_path in usd_paths:
        textures.append(_extract_diffuse_texture_path(usd_path))
    return tuple(textures)

def _filter_texture_variants(variants: tuple[Optional[str], ...]) -> tuple[str, ...]:
    return tuple(v for v in variants if isinstance(v, str) and v)


def _fallback_red_textures() -> tuple[str, ...]:
    base = Path(assets_path) / "usd" / "apple_texture"
    fallback = (
        base / "apple_albedo2.png",
        base / "apple_dark.png",
        base / "apple_dark2.png",
        base / "apple_albedo3.jpeg",
    )
    return tuple(str(p) for p in fallback if p.exists())


def _fallback_unripe_textures() -> tuple[str, ...]:
    base = Path(assets_path) / "usd" / "apple_texture"
    fallback = (
        base / "apple_unripe3.jpeg",
        base / "apple_unripe1.png",
        base / "apple_unripe2.png",
    )
    return tuple(str(p) for p in fallback if p.exists())


_red_variants_raw = _build_texture_variants(RED_APPLE_USD_VARIANTS)
_unripe_variants_raw = _build_texture_variants(UNRIPE_APPLE_USD_VARIANTS)
_red_variants = _filter_texture_variants(_red_variants_raw)
_unripe_variants = _filter_texture_variants(_unripe_variants_raw)
if not _red_variants:
    _red_variants = _fallback_red_textures()
if not _unripe_variants:
    _unripe_variants = _fallback_unripe_textures()
# `None` means "no texture swap": the apple keeps the USD payload's own flat,
# pattern-less albedo. This is not the same as apple_red_color -- that solid color
# is only written when force_matte_material=True, so hedge_v1 (which resets apples
# with force_matte_material=False) never renders it; the None entry always falls
# through to the payload's authored albedo instead.
# Kept in the mix (see apple_solid_variant above) because this appearance also
# occurs at evaluation/deployment time; remove it with apple_solid_variant=False.
RED_APPLE_TEX_VARIANTS = (
    ((None,) + _red_variants) if RANDOM_CONFIG.apple_solid_variant else _red_variants
)
UNRIPE_APPLE_TEX_VARIANTS = _unripe_variants


def _sample_unripe_count() -> int:
    p0 = float(RANDOM_CONFIG.unripe_prob_none)
    p1 = float(RANDOM_CONFIG.unripe_prob_one)
    p2 = float(RANDOM_CONFIG.unripe_prob_two)
    total = p0 + p1 + p2
    if total <= 0.0:
        return 0
    r = float(APPLE_RNG.uniform(0.0, total))
    if r < p0:
        return 0
    if r < p0 + p1:
        return 1
    return 2


def _restrict_unripe_spawn_ranges(pose_range: dict) -> dict:
    """Bias unripe apples to the far half of the configured spawn volume."""
    restricted = dict(pose_range)
    x_lo, x_hi = restricted.get("x", (RANDOM_CONFIG.spawn_x_min, RANDOM_CONFIG.spawn_x_max))
    x_lo = float(x_lo)
    x_hi = float(x_hi)
    if x_hi < x_lo:
        x_lo, x_hi = x_hi, x_lo
    x_mid = 0.5 * (x_lo + x_hi)
    restricted["x"] = (x_mid, x_hi)
    return restricted

def randomize_lighting(env, env_ids: torch.Tensor):
    """Randomize sun and dome light intensity."""
    stage = get_current_stage()

    def _set_sun_orientation(prim, pitch_deg: float, roll_deg: float, yaw_deg: float) -> None:
        """Set sun orientation without using XformCommonAPI (avoids incompatible ops warning)."""
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            return

        rot_x = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), pitch_deg)
        rot_y = Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), roll_deg)
        rot_z = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), yaw_deg)
        rot = rot_z * rot_y * rot_x
        # Use double precision quat to match typical xformOp:orient type (GfQuatd)
        quat = Gf.Quatd(rot.GetQuat())

        ops = xformable.GetOrderedXformOps()
        for op in ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(quat)
                return
        for op in ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                op.Set(Gf.Vec3f(pitch_deg, 0.0, yaw_deg))
                return
        for op in ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                mat = Gf.Matrix4d(1.0)
                mat.SetRotate(rot)
                op.Set(mat)
                return

        # Fallback: add orient op if none exist
        xformable.AddOrientOp().Set(quat)

    def _set_light_attr(
        prim_path: str,
        intensity: float | None = None,
        color: tuple[float, float, float] | None = None,
        radius: float | None = None,
    ):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return
        if intensity is not None:
            prim.GetAttribute("inputs:intensity").Set(float(intensity))
        if color is not None:
            prim.GetAttribute("inputs:color").Set(Gf.Vec3f(*color))
        if radius is not None:
            prim.GetAttribute("inputs:radius").Set(float(radius))

    def _quat_from_euler_xyz_deg(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
        rx, ry, rz = [math.radians(a) for a in (rx, ry, rz)]
        cx = math.cos(rx / 2.0); sx = math.sin(rx / 2.0)
        cy = math.cos(ry / 2.0); sy = math.sin(ry / 2.0)
        cz = math.cos(rz / 2.0); sz = math.sin(rz / 2.0)
        w = cx * cy * cz - sx * sy * sz
        x = sx * cy * cz + cx * sy * sz
        y = cx * sy * cz - sx * cy * sz
        z = cx * cy * sz + sx * sy * cz
        return (w, x, y, z)

    def _random_stage_color() -> tuple[float, float, float]:
        hue = float(np.random.uniform(0.0, 1.0))
        sat = float(np.random.uniform(0.45, 1.0))
        val = float(np.random.uniform(0.7, 1.0))
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        return (float(r), float(g), float(b))

    # --- Pick lighting profile A (moody/overcast) or B (sunny/bright/warm) for this episode ---
    _prof_B = (RANDOM_CONFIG.lighting_two_profiles
               and np.random.uniform(0.0, 1.0) < RANDOM_CONFIG.lighting_profile_B_prob)
    if _prof_B:
        _sun_int = (RANDOM_CONFIG.sun_intensity_B_min, RANDOM_CONFIG.sun_intensity_B_max)
        _sun_temp = (RANDOM_CONFIG.sun_temp_B_min, RANDOM_CONFIG.sun_temp_B_max)
        _dome_int = (RANDOM_CONFIG.dome_intensity_B_min, RANDOM_CONFIG.dome_intensity_B_max)
        _dome_temp = (RANDOM_CONFIG.dome_temp_B_min, RANDOM_CONFIG.dome_temp_B_max)
        _stage_int = (RANDOM_CONFIG.stage_light_intensity_B_min, RANDOM_CONFIG.stage_light_intensity_B_max)
    else:
        _sun_int = (RANDOM_CONFIG.sun_intensity_min, RANDOM_CONFIG.sun_intensity_max)
        _sun_temp = (RANDOM_CONFIG.sun_temp_min, RANDOM_CONFIG.sun_temp_max)
        _dome_int = (RANDOM_CONFIG.dome_intensity_min, RANDOM_CONFIG.dome_intensity_max)
        _dome_temp = (RANDOM_CONFIG.dome_temp_min, RANDOM_CONFIG.dome_temp_max)
        _stage_int = (RANDOM_CONFIG.stage_light_intensity_min, RANDOM_CONFIG.stage_light_intensity_max)
    print(f"[LIGHT] profile {'B-sunny' if _prof_B else 'A-moody'}")

    # Randomize sun
    sun_intensity = np.random.uniform(*_sun_int)
    sun_prim = stage.GetPrimAtPath("/World/SunLight")
    if sun_prim.IsValid():
        sun_prim.GetAttribute("inputs:intensity").Set(sun_intensity)
        # Randomize sun orientation (angles in degrees)
        sun_pitch = np.random.uniform(RANDOM_CONFIG.sun_pitch_min, RANDOM_CONFIG.sun_pitch_max)
        sun_roll = np.random.uniform(RANDOM_CONFIG.sun_roll_min, RANDOM_CONFIG.sun_roll_max)
        sun_yaw = np.random.uniform(RANDOM_CONFIG.sun_yaw_min, RANDOM_CONFIG.sun_yaw_max)
        _set_sun_orientation(sun_prim, sun_pitch, sun_roll, sun_yaw)
        sun_temp = np.random.uniform(*_sun_temp)
        sun_color = _kelvin_to_rgb(sun_temp)
        try:
            sun_prim.GetAttribute("inputs:color").Set(Gf.Vec3f(*sun_color))
        except Exception:
            pass

    # Randomize dome
    dome_intensity = np.random.uniform(*_dome_int)
    dome_prim = stage.GetPrimAtPath("/World/DomeLight")
    if dome_prim.IsValid():
        dome_prim.GetAttribute("inputs:intensity").Set(dome_intensity)
        dome_temp = np.random.uniform(*_dome_temp)
        dome_color = _kelvin_to_rgb(dome_temp)
        try:
            dome_prim.GetAttribute("inputs:color").Set(Gf.Vec3f(*dome_color))
        except Exception:
            pass
        if RANDOM_CONFIG.hdri_paths and np.random.uniform(0.0, 1.0) < RANDOM_CONFIG.hdri_probability:
            hdri_path = str(np.random.choice(RANDOM_CONFIG.hdri_paths))
            _set_dome_texture(dome_prim, hdri_path)

    # Randomize single stage light position/orientation
    stage_intensity = np.random.uniform(*_stage_int)
    stage_radius = np.random.uniform(RANDOM_CONFIG.stage_light_radius_min, RANDOM_CONFIG.stage_light_radius_max)
    warm_color = (1.0, 0.96, 0.90)
    color_mode = str(getattr(RANDOM_CONFIG, "stage_light_color_mode", "warm")).lower()
    stage_color = warm_color
    if color_mode == "colored":
        stage_color = _random_stage_color()
    elif color_mode == "mixed":
        prob = float(getattr(RANDOM_CONFIG, "stage_light_colored_prob", 0.5))
        if np.random.uniform(0.0, 1.0) < prob:
            stage_color = _random_stage_color()
    _set_light_attr("/World/StageLight", intensity=stage_intensity, color=stage_color, radius=stage_radius)

    pos = (
        float(np.random.uniform(RANDOM_CONFIG.stage_light_pos_x_min, RANDOM_CONFIG.stage_light_pos_x_max)),
        float(np.random.uniform(RANDOM_CONFIG.stage_light_pos_y_min, RANDOM_CONFIG.stage_light_pos_y_max)),
        float(np.random.uniform(RANDOM_CONFIG.stage_light_pos_z_min, RANDOM_CONFIG.stage_light_pos_z_max)),
    )
    pitch = float(np.random.uniform(RANDOM_CONFIG.stage_light_pitch_min, RANDOM_CONFIG.stage_light_pitch_max))
    yaw = float(np.random.uniform(RANDOM_CONFIG.stage_light_yaw_min, RANDOM_CONFIG.stage_light_yaw_max))
    quat = _quat_from_euler_xyz_deg(pitch, 0.0, yaw)
    _set_prim_pose("/World/StageLight", pos, quat)


_FOLIAGE_TEXTURE_DIR = str(Path(assets_path) / "usd" / "textures")
_FOLIAGE_N_THEMES = 4
_BRANCH_BROWN_PATH = str(Path(assets_path) / "usd" / "textures" / "branch_brown_v0.jpg")
_LAST_FOLIAGE_THEME: int | None = None

# Per-episode leaf textures use the ``_cf`` family. The textures reduce bright-vein
# contrast and flatten chroma in dark texels while preserving per-channel mean albedo.
# Distinct filenames avoid stale RTX ``.ovtex`` cache entries. This path is used only by
# ``randomize_foliage_texture`` in the V2 event configuration; V1 keeps its authored materials.
_FOLIAGE_VARIANT_INFIX = "cf"

# RGB scale that randomize_foliage_texture writes on the hedge-leaf textures. In hedge_v2,
# randomize_foliage_texture_v2 then runs apply_foliage_material_v2, which writes its own
# V2_LEAF_ALBEDO_SCALE on the same leaf textures.
_FOLIAGE_ALBEDO_SCALE = (0.330, 0.323, 0.228)

# Only roughness affects these UsdPreviewSurface leaves in the current RTX path.
# ``specular`` is not a UsdPreviewSurface input (the specular workflow uses ``specularColor``);
# clearcoat inputs are not implemented by the UsdPreviewSurface-to-MDL translation. They
# remain defined for schema compatibility. hedge_v2 then sets its own leaf finish (V2_LEAF_*).
_LEAF_ROUGHNESS = 0.25
_LEAF_SPECULAR = 0.10
_LEAF_CLEARCOAT = 0.30
_LEAF_CLEARCOAT_ROUGHNESS = 0.20


def randomize_foliage_texture(env, env_ids: torch.Tensor):
    """Randomize the V2 hedge-leaf texture and write the leaf material constants above.

    Texture swaps use distinct absolute asset paths so RTX does not reuse a stale texture cache.
    hedge_v2 calls it through randomize_foliage_texture_v2, which then applies the V2 leaf
    finish (apply_foliage_material_v2). The V1 scene does not wire this event and therefore
    keeps its authored leaf materials.
    """
    global _LAST_FOLIAGE_THEME
    stage = get_current_stage()
    if stage is None:
        return
    t = int(np.random.randint(0, _FOLIAGE_N_THEMES))
    if _LAST_FOLIAGE_THEME is not None and t == _LAST_FOLIAGE_THEME:
        t = (t + int(np.random.randint(1, _FOLIAGE_N_THEMES))) % _FOLIAGE_N_THEMES
    _LAST_FOLIAGE_THEME = t

    def _asset_text(v) -> str:
        return v.path if isinstance(v, Sdf.AssetPath) else str(v or "")

    for prim in stage.Traverse():
        sh = UsdShade.Shader(prim)
        if not sh:
            continue
        sid = sh.GetIdAttr().Get()
        if sid == "UsdUVTexture":
            fa = prim.GetAttribute("inputs:file")
            if not (fa and fa.IsValid()):
                continue
            base = os.path.basename(_asset_text(fa.Get()))
            new_file = None
            if base.startswith("hedge_leaf_00") and len(base) >= 14:
                # idempotent vs an already-swapped name (hedge_leaf_00N_<infix>K.jpg):
                # base[:14] is "hedge_leaf_00N"
                cand = Path(_FOLIAGE_TEXTURE_DIR) / f"{base[:14]}_{_FOLIAGE_VARIANT_INFIX}{t}.jpg"
                if cand.is_file():
                    new_file = cand
                # Leaf albedo scale (see _FOLIAGE_ALBEDO_SCALE).
                _sc = prim.GetAttribute("inputs:scale")
                if not (_sc and _sc.IsValid()):
                    _sc = prim.CreateAttribute("inputs:scale", Sdf.ValueTypeNames.Float4)
                _sc.Set(Gf.Vec4f(*_FOLIAGE_ALBEDO_SCALE, 1.0))
            elif base.startswith("branch_tex") or base.startswith("branch_brown"):
                # brown branches: the loaded branch_tex resolves outside the repo, so swap
                # to a new in-repo filename to avoid a stale texture cache.
                if Path(_BRANCH_BROWN_PATH).is_file():
                    new_file = Path(_BRANCH_BROWN_PATH)
            if new_file is not None:
                fa.Set(Sdf.AssetPath(str(new_file)))
                cs = prim.GetAttribute("inputs:sourceColorSpace")
                if cs and cs.IsValid():
                    cs.Set("sRGB")
        elif sid == "UsdPreviewSurface" and "/hedge/" in str(prim.GetPath()):
            # Only roughness is rendered; the remaining attributes are retained for
            # compatibility with assets that may opt into those material workflows.
            for attr, val in (
                ("inputs:roughness", _LEAF_ROUGHNESS),
                ("inputs:specular", _LEAF_SPECULAR),
                ("inputs:clearcoat", _LEAF_CLEARCOAT),
                ("inputs:clearcoatRoughness", _LEAF_CLEARCOAT_ROUGHNESS),
            ):
                a = prim.GetAttribute(attr)
                if a and a.IsValid():
                    a.Set(float(val))
        else:
            # Apple MDL material (OmniPBR): reflectivity is not authored, so create+set it (like the
            # ground tuning) to soften the glossy white hotspots the bright lights put on the apples.
            dt = sh.GetInput("diffuse_texture")
            if dt is not None:
                v = dt.Get()
                vs = (v.path if isinstance(v, Sdf.AssetPath) else str(v or "")).lower()
                if "apple_texture" in vs:
                    # Keep a subtle highlight while preserving the deep-red diffuse body.
                    for inp, val in (
                        ("reflection_roughness_constant", 0.60),
                        ("specular_level", 0.15),                 # subtle-mild highlight; keeps the deep-red body dark rather than washed out
                        ("metallic_constant", 0.0),               # apples only; leaves stay matte
                    ):
                        try:
                            a = prim.GetAttribute(f"inputs:{inp}")
                            if not (a and a.IsValid()):
                                a = prim.CreateAttribute(f"inputs:{inp}", Sdf.ValueTypeNames.Float)
                            a.Set(float(val))
                        except Exception:
                            pass
                    # diffuse_tint back to neutral (1, 1, 1): the apple texture shows its own
                    # colour, with no multiplier on top.
                    try:
                        t = prim.GetAttribute("inputs:diffuse_tint")
                        if not (t and t.IsValid()):
                            t = prim.CreateAttribute("inputs:diffuse_tint", Sdf.ValueTypeNames.Color3f)
                        t.Set(Gf.Vec3f(1.0, 1.0, 1.0))
                    except Exception:
                        pass


# Backdrop offset that keeps the plane immediately behind the deep foliage without clipping it.
_PLANE_FORWARD_M = 1.0


def move_plane_forward(env, env_ids: torch.Tensor):
    """Startup: shift the colour-changing backdrop Plane ~1 m toward the robot (world -x) so the
    randomized background colour shows through the foliage gaps instead of sitting far behind it
    (it spawns at world x~1.92, well behind the hedge). Applied in the parent/world frame by
    prepending the translate op (outermost; the Environment parent has identity rotation) -- a
    plain local translate would move it along the Plane's own rotated axis (downward, not toward
    the robot). Idempotent across calls; does not occlude the apples (they spawn in front).
    """
    stage = get_current_stage()
    if stage is None:
        return
    for env_id in range(getattr(env.scene, "num_envs", 1)):
        p = stage.GetPrimAtPath(f"/World/envs/env_{env_id}/Environment/Plane")
        if not p.IsValid():
            continue
        xf = UsdGeom.Xformable(p)
        if any("plane_fwd" in op.GetOpName() for op in xf.GetOrderedXformOps()):
            continue  # already moved
        op = xf.AddTranslateOp(opSuffix="plane_fwd")
        op.Set(Gf.Vec3d(-_PLANE_FORWARD_M, 0.0, 0.0))
        ops = xf.GetOrderedXformOps()
        xf.SetXformOpOrder([ops[-1]] + list(ops[:-1]))  # prepend -> outermost -> world/parent frame


# V2 backdrop textures combine a readable trellis with muted structural variation.
# Sparse emissive companions represent cool sky gaps without lifting the entire backdrop.
# The V1 event configuration does not bind these textures.
_PLANE_PATCH_PATHS = tuple(
    str(Path(assets_path) / "usd" / "textures" / f"plane_patches_v{i}_trellis.png")
    for i in range(12)
)
_LAST_PLANE_PATCH_IDX: int | None = None

# Emission strength for sparse sky-gap masks. Black texels remain non-emissive.
_PLANE_SKY_GAP_EMISSION_SCALE = 700.0

# Mild, near-neutral cool tint for light passing through canopy gaps. Used only by the V2
# backdrop event.
_PLANE_SKY_GAP_EMISSION_RGB = (0.86, 0.96, 1.16)


def randomize_plane_patches(env, env_ids: torch.Tensor):
    """Per-episode patchy texture on the backdrop Plane instead of one solid colour.

    A solid bright red/fuchsia wall is hard to read (and can look like one big object); a grid of
    coloured squares is a clearer, structured background + better domain randomization. Binds a
    UsdUVTexture (the plane_patches_v* grids) to the Plane's NoReflectPlane_Mat diffuseColor and
    swaps the texture file each reset. Runs after randomize_ground_plane_color (which creates the
    material + sets a solid colour); the texture connection takes precedence over that solid value.
    """
    global _LAST_PLANE_PATCH_IDX
    stage = get_current_stage()
    if stage is None:
        return
    # Bank selection (V2_PLANE_PATCH_BANK): 'trellis' (default), 'posters'
    # (procedural poster-like rectangles, plane_posters_v*.png -- lab posters
    # show through the foliage gaps), 'posters_real' (plane_posters_real_v*.png) or
    # 'both' (trellis + posters). The poster glob only runs when the env var selects
    # a poster bank.
    _bank = os.environ.get("V2_PLANE_PATCH_BANK", "trellis").strip().lower() or "trellis"
    _paths = _PLANE_PATCH_PATHS
    if _bank in ("posters", "posters_real", "both"):
        _pat = "plane_posters_real_v*.png" if _bank == "posters_real" else "plane_posters_v*.png"
        _posters = tuple(sorted(
            str(q) for q in (Path(assets_path) / "usd" / "textures").glob(_pat)
        ))
        _paths = _posters if _bank in ("posters", "posters_real") else _PLANE_PATCH_PATHS + _posters
    variants = [p for p in _paths if Path(p).is_file()]
    if not variants:
        return
    idx = int(np.random.randint(0, len(variants)))
    if _LAST_PLANE_PATCH_IDX is not None and len(variants) > 1 and idx == _LAST_PLANE_PATCH_IDX:
        idx = (idx + int(np.random.randint(1, len(variants)))) % len(variants)
    _LAST_PLANE_PATCH_IDX = idx
    tex = Sdf.AssetPath(variants[idx])
    try:
        env_id_list = env_ids.cpu().tolist()
    except Exception:
        env_id_list = [0]
    for env_id in env_id_list:
        mat_path = f"/World/envs/env_{env_id}/Looks/NoReflectPlane_Mat"
        if not stage.GetPrimAtPath(mat_path).IsValid():
            continue
        shader = UsdShade.Shader.Get(stage, f"{mat_path}/Shader")
        if not shader:
            continue
        st = UsdShade.Shader.Get(stage, f"{mat_path}/stReader")
        if not st:
            st = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
            st.CreateIdAttr("UsdPrimvarReader_float2")
            st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texn = UsdShade.Shader.Get(stage, f"{mat_path}/PatchTex")
        if not texn:
            texn = UsdShade.Shader.Define(stage, f"{mat_path}/PatchTex")
            texn.CreateIdAttr("UsdUVTexture")
            texn.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            texn.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            for w in ("wrapS", "wrapT"):
                texn.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
            texn.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        texn.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
        dc = shader.GetInput("diffuseColor") or shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        dc.ConnectToSource(texn.ConnectableAPI(), "rgb")

        # Optional sparse emissive companion for localized sky-gap highlights.
        emis_path = variants[idx].replace("plane_patches_v", "plane_patches_emis_v")
        # Guard: for non-trellis banks (plane_posters_*) the substitution is a
        # no-op, so emis_path == the colour texture itself and is_file() passes
        # -- that would bind the poster as its own emissive map. Posters have no
        # sky-gap emission; only bind when the substitution actually produced
        # a companion name.
        if emis_path != variants[idx] and Path(emis_path).is_file():
            emisn = UsdShade.Shader.Get(stage, f"{mat_path}/EmisTex")
            if not emisn:
                emisn = UsdShade.Shader.Define(stage, f"{mat_path}/EmisTex")
                emisn.CreateIdAttr("UsdUVTexture")
                emisn.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
                emisn.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                for w in ("wrapS", "wrapT"):
                    emisn.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
                emisn.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            emisn.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(emis_path))
            # Sparse masks need enough headroom to approach white through Reinhard.
            _es = emisn.GetInput("scale") or emisn.CreateInput("scale", Sdf.ValueTypeNames.Float4)
            _es.Set(Gf.Vec4f(*(_PLANE_SKY_GAP_EMISSION_SCALE * c for c in _PLANE_SKY_GAP_EMISSION_RGB), 1.0))
            ec = shader.GetInput("emissiveColor") or shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
            ec.ConnectToSource(emisn.ConnectableAPI(), "rgb")


def randomize_ground_plane_color(env, env_ids: torch.Tensor, paint_backdrop: bool = True):
    """Randomize the color of the ground plane at each reset.

    ``paint_backdrop=False`` leaves the vertical backdrop ``Plane`` with the
    material its USD authored, and only the horizontal ``GroundPlane`` is
    touched. The hedges keep it True -- there the plane is the wall behind
    the foliage, seen through every gap, and the palette leaves out greens
    so that it always contrasts.
    """
    stage = get_current_stage()
    try:
        env_id_list = env_ids.cpu().tolist()
    except Exception:
        env_id_list = [0]

    def _apply_floor_material_tuning(root_prim, color_rgb):
        _mat_params = (
            ("inputs:roughness", 0.97),
            ("inputs:specular_level", 0.0),
            ("inputs:specular", 0.0),
            ("inputs:metallic", 0.0),
            ("inputs:metallic_constant", 0.0),
            ("inputs:metalness", 0.0),
            ("inputs:clearcoat", 0.0),
            ("inputs:clearcoat_roughness", 1.0),
            ("inputs:reflection_roughness_constant", 1.0),
            ("inputs:specular_constant", 0.0),
        )
        def _set_shader_attrs(shader_prim):
            for attr_name in ("inputs:diffuse_color_constant", "inputs:diffuse_color", "inputs:base_color"):
                attr = shader_prim.GetAttribute(attr_name)
                if attr and attr.IsValid():
                    try:
                        attr.Set(Gf.Vec3f(*color_rgb))
                    except Exception:
                        pass
            for attr_name, value in _mat_params:
                attr = shader_prim.GetAttribute(attr_name)
                if attr and attr.IsValid():
                    try:
                        attr.Set(float(value))
                    except Exception:
                        pass
            dc_attr = shader_prim.GetAttribute("primvars:displayColor")
            if dc_attr and dc_attr.IsValid():
                try:
                    dc_attr.Set([Gf.Vec3f(*color_rgb)])
                except Exception:
                    pass

        for p in Usd.PrimRange(root_prim):
            _set_shader_attrs(p)
            # Also tune the material bound to this prim (e.g. GroundPlane/CollisionMesh -> Parquet_Floor).
            try:
                material, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                if material:
                    mat_prim = material.GetPrim()
                    if mat_prim and mat_prim.IsValid():
                        for mp in Usd.PrimRange(mat_prim):
                            _set_shader_attrs(mp)
            except Exception:
                pass

    def _ensure_no_reflect_plane_material(material_path: str, color_rgb: tuple[float, float, float]):
        """Create/update a dedicated matte material and return it."""
        mat = UsdShade.Material.Define(stage, material_path)
        shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def _ensure_ground_collision_enabled(root_prim):
        for prim in Usd.PrimRange(root_prim):
            prim_path = str(prim.GetPath()).lower()
            is_ground_candidate = (
                prim.IsA(UsdGeom.Mesh)
                or prim_path.endswith("/groundplane")
                or prim_path.endswith("/plane")
                or prim_path.endswith("/collisionmesh")
            )
            if not is_ground_candidate:
                continue
            try:
                UsdPhysics.CollisionAPI.Apply(prim)
            except Exception:
                pass
            try:
                PhysxSchema.PhysxCollisionAPI.Apply(prim)
            except Exception:
                pass
            if prim.IsA(UsdGeom.Mesh):
                try:
                    UsdPhysics.MeshCollisionAPI.Apply(prim)
                except Exception:
                    pass
                approx_attr = prim.GetAttribute("physics:approximation")
                if not approx_attr or not approx_attr.IsValid():
                    approx_attr = prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token)
                try:
                    approx_attr.Set("none")
                except Exception:
                    pass
            enabled_attr = prim.GetAttribute("physics:collisionEnabled")
            if not enabled_attr or not enabled_attr.IsValid():
                enabled_attr = prim.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool)
            try:
                enabled_attr.Set(True)
            except Exception:
                pass

    def _sample_ground_color() -> tuple[float, float, float]:
        global _LAST_GROUND_COLOR_RGB

        mode = str(getattr(RANDOM_CONFIG, "ground_color_mode", "neutral")).lower()
        vivid_prob = float(getattr(RANDOM_CONFIG, "ground_vivid_prob", 0.5))

        if mode == "vivid":
            palette = GROUND_VIVID_COLOR_PALETTE
        elif mode == "neutral":
            palette = GROUND_NEUTRAL_COLOR_PALETTE
        else:
            use_vivid = np.random.uniform(0.0, 1.0) < vivid_prob
            palette = GROUND_VIVID_COLOR_PALETTE if use_vivid else GROUND_NEUTRAL_COLOR_PALETTE

        if not palette:
            return (0.5, 0.5, 0.5)

        idx = int(np.random.randint(0, len(palette)))
        color = palette[idx]
        if (getattr(RANDOM_CONFIG, "ground_color_avoid_repeat", True)
                and _LAST_GROUND_COLOR_RGB is not None and len(palette) > 1):
            # Avoid very similar consecutive colors at reset time.
            for _ in range(len(palette)):
                dist = math.sqrt(
                    (color[0] - _LAST_GROUND_COLOR_RGB[0]) ** 2
                    + (color[1] - _LAST_GROUND_COLOR_RGB[1]) ** 2
                    + (color[2] - _LAST_GROUND_COLOR_RGB[2]) ** 2
                )
                if dist >= 0.35:
                    break
                idx = (idx + 1) % len(palette)
                color = palette[idx]

        _LAST_GROUND_COLOR_RGB = color
        return color

    for env_id in env_id_list:
        plane_paths = (
            "/World/Plane",
            "/World/GroundPlane",
            f"/World/envs/env_{env_id}/Environment/Plane",
            f"/World/envs/env_{env_id}/Environment/GroundPlane",
            f"/World/envs/env_{env_id}/Environment/World/Plane",
            f"/World/envs/env_{env_id}/Environment/World/GroundPlane",
        )
        prims = []
        for plane_path in plane_paths:
            prim = stage.GetPrimAtPath(plane_path)
            if prim.IsValid():
                prims.append(prim)
        if not prims:
            continue

        color = _sample_ground_color()

        # Apply to all materials/shaders under all possible ground prims.
        for prim in prims:
            _ensure_ground_collision_enabled(prim)
            if not paint_backdrop and not str(prim.GetPath()).endswith("/GroundPlane"):
                continue  # backdrop keeps the material its USD authored
            # The horizontal GroundPlane floor must read as a bright (white) backdrop
            # like the real scene, not a dull grey; only the vertical backdrop Plane keeps its
            # vivid randomized/patch colour.
            _pp = str(prim.GetPath())
            _is_ground = _pp.endswith("/GroundPlane")
            # GroundPlane floor is not visible in the front camera; keep it plain white matte.
            _apply_color = (1.0, 1.0, 1.0) if _is_ground else color
            _apply_floor_material_tuning(prim, _apply_color)
            # Force a dedicated matte material on Plane meshes (the vertical backdrop seen through the hedge).
            try:
                prim_path = str(prim.GetPath())
                if prim.GetTypeName() == "Mesh" and prim_path.endswith("/Plane"):
                    if f"/envs/env_{env_id}/" in prim_path:
                        mat_path = f"/World/envs/env_{env_id}/Looks/NoReflectPlane_Mat"
                    else:
                        mat_path = "/World/Looks/NoReflectPlane_Mat"
                    matte_mat = _ensure_no_reflect_plane_material(mat_path, color)
                    UsdShade.MaterialBindingAPI(prim).Bind(matte_mat)
                    # Author explicit binding relationship as fallback for DCC/runtime differences.
                    rel = prim.GetRelationship("material:binding")
                    if not (rel and rel.IsValid()):
                        rel = prim.CreateRelationship("material:binding", False)
                    rel.SetTargets([matte_mat.GetPath()])
            except Exception:
                pass


def reset_robot_root_state(env, env_ids: torch.Tensor):
    """Reset robot root and joints to the canonical home state.

    The Scout base is static, but the Piper articulation state persists across
    resets unless we explicitly write it back. Keep arm joints at zero and the
    gripper open.
    """
    robot = env.scene["robot"]

    num_envs = len(env_ids)
    num_joints = robot.data.joint_pos.shape[1]
    joint_pos_reset = torch.zeros(
        (num_envs, num_joints), device=env.device, dtype=torch.float32
    )
    joint_names = list(robot.data.joint_names)
    if "joint7" in joint_names:
        joint_pos_reset[:, joint_names.index("joint7")] = 0.035
    if "joint8" in joint_names:
        joint_pos_reset[:, joint_names.index("joint8")] = -0.035

    zero_vel = torch.zeros((len(env_ids), 6), device=env.device)
    zero_joint_vel = torch.zeros_like(joint_pos_reset)
    robot.write_joint_state_to_sim(joint_pos_reset, zero_joint_vel, env_ids=env_ids)
    robot.write_root_velocity_to_sim(zero_vel, env_ids=env_ids)


# =============================================================================
# PHYSICS MATERIAL
# =============================================================================

APPLE_PHYSICS_MATERIAL_PATH = "/World/Physics/AppleMaterial"
GRIPPER_PHYSICS_MATERIAL_PATH = "/World/Physics/GripperMaterial"

_materials_created = False
_apple_debug_dumped = False
_apple_startup_scales: dict[str, float] = {}

def create_physics_materials():
    global _materials_created
    if _materials_created:
        return

    apple_material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=3.0,
        dynamic_friction=2.5,
        restitution=0.05,
        friction_combine_mode="max",
        restitution_combine_mode="min",
    )
    apple_material_cfg.func(APPLE_PHYSICS_MATERIAL_PATH, apple_material_cfg)

    gripper_material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=3.0,
        dynamic_friction=2.5,
        restitution=0.02,
        friction_combine_mode="max",
        restitution_combine_mode="min",
    )
    gripper_material_cfg.func(GRIPPER_PHYSICS_MATERIAL_PATH, gripper_material_cfg)

    _materials_created = True


def fix_leaves_visibility():
    """Set hedge leaf prims to render purpose so they remain visible."""
    stage = get_current_stage()
    if stage is None:
        return

    # Look for prims that might be leaves
    leaves_paths = [
        "/World/envs/env_0/Environment/Leaves",
        "/World/envs/env_0/Environment/Leaves_instancer",
        "/World/envs/env_0/Environment/hedge/Leaves",
    ]

    fixed_count = 0
    for path in leaves_paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            try:
                # Set purpose to "render" so it always renders
                imageable = UsdGeom.Imageable(prim)
                if imageable:
                    imageable.GetPurposeAttr().Set(UsdGeom.Tokens.render)
                    fixed_count += 1
            except Exception:
                pass

    # Also recursively look for all prims with "leaf" or "Leaves" in the name
    try:
        for prim in stage.Traverse():
            prim_name = prim.GetName().lower()
            if "leaf" in prim_name or "leaves" in prim_name:
                try:
                    imageable = UsdGeom.Imageable(prim)
                    if imageable:
                        current_purpose = imageable.GetPurposeAttr().Get()
                        if current_purpose != UsdGeom.Tokens.render:
                            imageable.GetPurposeAttr().Set(UsdGeom.Tokens.render)
                            fixed_count += 1
                except:
                    pass
    except:
        pass



# =============================================================================
# CAMERA CONFIGURATION
# =============================================================================

EGO_CAM_POS = (-0.00023, 0.01157, 0.00085)
EGO_CAM_QUAT = (0.46588693, -0.53168061, 0.53215271, -0.46591693)


# Front camera mounted on the Piper base, centered on the arm. Pose and lens are set so the
# arm overlaps between the sim and the real front-camera views.
FRONT_CAM_POS = (0.03, 0.0, 0.029)
FRONT_CAM_EULER_XYZ_DEG = (180.0, -58.0, 90.0)
FRONT_CAM_QUAT = _quat_from_euler_xyz_deg(*FRONT_CAM_EULER_XYZ_DEG)
FRONT_CAM_FOCAL_LENGTH = 19.0
FRONT_CAM_HORIZONTAL_APERTURE = 25.0
# Recording resolution balances policy input fidelity and real-time throughput.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 360


# =============================================================================
# ROBOT CONFIGURATION
# =============================================================================

PIPER_SCOUT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{assets_path}/usd/Final_PiperAndScout_v2.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=64,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0, "joint2": 0.0, "joint3": 0.0,
            "joint4": 0.0, "joint5": 0.0, "joint6": 0.0,
            "joint7": 0.035, "joint8": -0.035,
            # No Scout wheel joints: the Scout is static in Final_PiperAndScout_v2.usd
        },
    ),
    actuators={
        # Arm gains equal the USD defaults (stiffness=400, damping=80); the gripper gets
        # higher gains for a stronger grip.
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            effort_limit_sim=250,
            stiffness=400.0,
            # The USD-compatible default is 80. Evaluation can select the
            # real-Piper dynamics profile with `--tune arm_damping_override=140`.
            damping=80.0,
        ),

        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["joint7", "joint8"],
            effort_limit_sim=800,
            stiffness=10000.0,
            damping=500.0,
        ),
        # No wheel actuator: the Scout is static.
    },
)


# =============================================================================
# APPLE CONFIG
# =============================================================================

def make_apple_rigid_props():
    return sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=True,
        kinematic_enabled=False,
        linear_damping=0.5,
        angular_damping=0.3,
    )


APPLE_HIDDEN_INIT_POS = (100.0, 100.0, -100.0)
APPLE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)


# =============================================================================
# SCENE CONFIGURATION
# =============================================================================

@configclass
class ApplePickingSceneCfg(InteractiveSceneCfg):

    env_spacing = 4.0
    num_envs = 1
    replicate_physics = False

    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(
            # Directional key light for the calibrated daylight profile.
            intensity=12000.0,
            color=(1.0, 0.97, 0.93),
            angle=0.53,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.906, -0.298, 0.298, 0.059),
        ),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=9000.0,        # Grey studio fill for readable shadows.
            color=(1.0, 1.0, 1.0),   # Neutral grey avoids a colour cast.
        ),
    )

    # Single stage light (neutral warm)
    stage_light = AssetBaseCfg(
        prim_path="/World/StageLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=3000.0,
            radius=0.20,
            color=(1.0, 0.96, 0.90),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.30, 0.0, 1.20), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    # Ground is included in env_hedge.usd - no need to add another one

    environment = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Environment",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/env_hedge.usd",
            scale=(1.0, 1.0, 1.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.75, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    robot: ArticulationCfg = PIPER_SCOUT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                "joint1": 0.0, "joint2": 0.0, "joint3": 0.0,
                "joint4": 0.0, "joint5": 0.0, "joint6": 0.0,
                "joint7": 0.035, "joint8": -0.035,
                # No Scout wheel joints: the Scout is static.
            },
        ),
    )

    apple_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Apple_1",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=APPLE_HIDDEN_INIT_POS, rot=APPLE_INIT_ROT),
    )

    apple_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Apple_2",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=APPLE_HIDDEN_INIT_POS, rot=APPLE_INIT_ROT),
    )

    apple_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Apple_3",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=APPLE_HIDDEN_INIT_POS, rot=APPLE_INIT_ROT),
    )

    apple_4 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Apple_4",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=APPLE_HIDDEN_INIT_POS, rot=APPLE_INIT_ROT),
    )

    apple_5 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Apple_5",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=APPLE_HIDDEN_INIT_POS, rot=APPLE_INIT_ROT),
    )

    # Only apple_1..apple_5 (red) exist as rigid objects. There is no
    # Apple_unripe* prim: see UNRIPE_APPLE_NAMES above for why the unripe code
    # paths stay in the file and why nothing references a missing object.

    # clipping_range=(0.01, 100.0): the near plane must stay at 1 cm, otherwise the
    # wrist/ego view silently clips away apples during the final approach (they sit
    # right in front of the lens and vanish). Both scene cameras below set the same
    # near clip for this reason.
    camera_ego = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/camera_link/ego_cam",
        update_period=0.0, height=CAMERA_HEIGHT, width=CAMERA_WIDTH, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, focus_distance=400.0, f_stop=0.0, clipping_range=(0.01, 100.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=EGO_CAM_POS, rot=EGO_CAM_QUAT, convention="ros"),
    )

    # Front camera on the Piper base; its intrinsics/extrinsics (FRONT_CAM_*) are set for
    # real/sim overlap.
    camera_front = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/front_cam",
        update_period=0.0, height=CAMERA_HEIGHT, width=CAMERA_WIDTH, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FRONT_CAM_FOCAL_LENGTH,
            focus_distance=400.0,
            f_stop=0.0,
            horizontal_aperture=FRONT_CAM_HORIZONTAL_APERTURE,
            clipping_range=(0.01, 100.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=FRONT_CAM_POS,
            rot=FRONT_CAM_QUAT,
            convention="opengl",
        ),
    )

    # Contact sensors on gripper fingers (no filter to verify contacts)
    contact_gripper_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/link7",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
    )

    contact_gripper_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/link8",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
    )

    # Palm/wrist body contact (link6 = last arm link before the fingers).
    # No filter, like contact_gripper_left/right: it reads the aggregate net
    # force on link6. The caller of contact_force.get_wrist_palm_contact_force
    # decides what counts as a collision via a force threshold.
    contact_wrist_palm = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/link6",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
    )


# =============================================================================
# D6 STEM CONSTRAINT - anchor recalibrated after stabilization
# =============================================================================

class D6StemConstraint:
    """One breakable D6 joint modelling an apple's stem attachment to the tree.

    Mechanism: while attached, gravity stays on and the D6 PhysX drive acts as a
    stem spring that holds the apple at its socket (it carries the apple's weight;
    see ``StemConfig`` for the per-axis drive/detach split). A pull is measured
    as world-Z displacement of the socket from the calibrated anchor; when the
    downward component exceeds ``break_force`` (via ``detach_stiffness``, ~30 N at
    ~6 mm) the joint is removed and the apple falls freely. That is the default
    "vertical" rule; with ``StemConfig.detach_model == "rotation"`` the joint is
    removed by ``_update_rotation`` instead. Landing in the basket
    is a separate geometric test (see ``apple_utils.get_apples_in_bucket``,
    containment in the cavity AABB), not part of this constraint.

    Reset sequence (the anchor must be calibrated after settling, or the apple
    detaches spuriously from its own gravity sag):
    1. Reset apple (gravity off)
    2. Create the joint
    3. Enable gravity -> apple sags slightly
    4. Stabilize (~30 frames)
    5. Recalibrate the anchor to the current, settled position
    6. Enable detach
    """

    def __init__(self, env, apple_name: str, config: StemConfig):
        self.env = env
        self.apple_name = apple_name
        self.config = config
        self.device = env.device

        self.apple = env.scene[apple_name]
        self.attached = True
        self.joint_prim_path: Optional[str] = None
        self.anchor_pos: Optional[torch.Tensor] = None
        self.initial_quat: Optional[torch.Tensor] = None

        self.frame_count = 0
        self.allow_detach = False
        self.gravity_enabled = False
        self.anchor_calibrated = False  # set True once the anchor is calibrated post-settle
        self.apple_body_prim_path: Optional[str] = None
        self.socket_prim_path: Optional[str] = None
        # The "rotation" detach rule: the fruit centre in the body frame (None = the root),
        # and the centre and orientation at rest, taken when the anchor is calibrated.
        self.centre_local: Optional[torch.Tensor] = None
        self.centre_rest: Optional[torch.Tensor] = None
        self.quat_rest: Optional[torch.Tensor] = None
        self.last_tilt_deg = 0.0
        self.last_twist_deg = 0.0
        self.last_reason: Optional[str] = None

    @staticmethod
    def _normalize_quat(quat: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.norm(quat)
        if norm <= 1e-8:
            return torch.tensor([1.0, 0.0, 0.0, 0.0], device=quat.device, dtype=quat.dtype)
        return quat / norm

    @staticmethod
    def _fmt_vec3(values) -> str:
        return f"({float(values[0]):.4f}, {float(values[1]):.4f}, {float(values[2]):.4f})"

    @staticmethod
    def _quat_apply_wxyz(quat_wxyz: torch.Tensor, vec_xyz: torch.Tensor) -> torch.Tensor:
        qw = quat_wxyz[0]
        qxyz = quat_wxyz[1:4]
        t = 2.0 * torch.cross(qxyz, vec_xyz, dim=-1)
        return vec_xyz + qw * t + torch.cross(qxyz, t, dim=-1)

    def _get_prim_local_scale(self, prim, time: Usd.TimeCode) -> torch.Tensor:
        scale = torch.ones(3, device=self.device, dtype=torch.float32)
        if prim is None or not prim.IsValid():
            return scale
        try:
            xformable = UsdGeom.Xformable(prim)
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() != UsdGeom.XformOp.TypeScale:
                    continue
                value = op.Get(time)
                if value is None:
                    continue
                scale = scale * torch.tensor(
                    [float(value[0]), float(value[1]), float(value[2])],
                    device=self.device,
                    dtype=torch.float32,
                )
        except Exception:
            pass
        return scale

    def _debug_joint_setup(
        self,
        socket_world_pos: torch.Tensor,
        socket_local_source: torch.Tensor,
        socket_local_used: torch.Tensor,
        socket_local_metric: torch.Tensor,
    ):
        if not RANDOM_CONFIG.stem_joint_debug:
            return
        sim_root = self.apple.data.root_pos_w[0]
        sim_quat = self._normalize_quat(self.apple.data.root_quat_w[0])
        sim_socket_expected = sim_root + self._quat_apply_wxyz(
            sim_quat, socket_local_metric.to(dtype=sim_root.dtype)
        )
        delta = torch.linalg.norm(
            socket_world_pos.to(dtype=sim_root.dtype) - sim_socket_expected
        ).item()
        print(
            f"[STEM_DEBUG] joint_setup {self.apple_name} "
            f"body={self.apple_body_prim_path} socket={self.socket_prim_path} "
            f"use_socket_offset={RANDOM_CONFIG.stem_use_socket_offset} "
            f"sim_root={self._fmt_vec3(sim_root)} sim_expected={self._fmt_vec3(sim_socket_expected)} "
            f"runtime_socket={self._fmt_vec3(socket_world_pos)} "
            f"socket_local_source={self._fmt_vec3(socket_local_source)} "
            f"socket_local_used={self._fmt_vec3(socket_local_used)} "
            f"socket_local_metric={self._fmt_vec3(socket_local_metric)} "
            f"delta_runtime_vs_expected={delta:.4f}m"
        )

    def _resolve_apple_body_prim_path(self, stage) -> Optional[str]:
        if stage is None:
            return None
        root_path = self._get_apple_prim_path()
        candidates = [
            f"{root_path}/World/Apple",
            root_path,
            f"{root_path}/World",
            f"{root_path}/Apple",
        ]
        valid_candidates = []
        for path in candidates:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                valid_candidates.append((path, prim))
                if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                    return path
        root_prim = stage.GetPrimAtPath(root_path)
        if root_prim.IsValid():
            for prim in Usd.PrimRange(root_prim):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                    return str(prim.GetPath())
        if valid_candidates:
            return valid_candidates[0][0]
        return None

    def _get_apple_prim_path(self) -> str:
        prim_name = self.apple_name.replace("apple", "Apple")
        return f"/World/envs/env_0/{prim_name}"

    def _resolve_socket_prim_path(self, stage, apple_body_prim_path: str) -> Optional[str]:
        if stage is None:
            return None
        base_path = self._get_apple_prim_path()
        candidates = [
            f"{apple_body_prim_path}/socket",
            f"{base_path}/World/Apple/socket",
            f"{base_path}/World/socket",
            f"{base_path}/socket",
            f"{base_path}/Apple/socket",
        ]
        seen = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            if stage.GetPrimAtPath(path).IsValid():
                return path
        return None

    def _get_socket_world_and_local(self) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Resolve the apple's stem-socket attachment point for joint placement.

        Reads the socket child prim authored inside the apple USD (a fixed offset
        from the apple body in its own local frame), applies the configured
        socket-offset scaling/lift (``RANDOM_CONFIG.stem_socket_*``), and combines
        it with the apple's current simulated root pose to get where the socket
        sits in the world right now.

        Returns ``(socket_world, socket_local_used, socket_local_metric,
        socket_local_raw)``: the world-space socket position, the (possibly
        offset-scaled) local socket position in unit-scale coordinates, the same
        value converted to metres via the prim's authored scale, and the raw
        un-scaled local socket position read from the USD. Returns ``None`` if
        the apple body or socket prim cannot be resolved on the current stage.
        """
        stage = get_current_stage()
        if stage is None:
            return None

        apple_body_prim_path = self.apple_body_prim_path or self._resolve_apple_body_prim_path(stage)
        if apple_body_prim_path is None:
            return None
        self.apple_body_prim_path = apple_body_prim_path

        socket_prim_path = self.socket_prim_path or self._resolve_socket_prim_path(stage, apple_body_prim_path)
        if socket_prim_path is None:
            return None
        self.socket_prim_path = socket_prim_path

        socket_prim = stage.GetPrimAtPath(socket_prim_path)
        body_prim = stage.GetPrimAtPath(apple_body_prim_path)
        if not socket_prim.IsValid() or not body_prim.IsValid():
            return None

        time = Usd.TimeCode.Default()
        socket_world_tf = UsdGeom.Xformable(socket_prim).ComputeLocalToWorldTransform(time)
        body_world_tf = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(time)
        socket_world_static = socket_world_tf.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
        socket_local_in_body = body_world_tf.GetInverse().Transform(socket_world_static)

        # USD world transforms are static for runtime rigid body updates.
        # Build socket world from sim root pose + local socket offset in meters.
        body_scale = self._get_prim_local_scale(body_prim, time).to(dtype=self.apple.data.root_pos_w.dtype)
        root_prim = stage.GetPrimAtPath(self._get_apple_prim_path())
        root_scale = self._get_prim_local_scale(root_prim, time).to(dtype=self.apple.data.root_pos_w.dtype)

        socket_local_raw = torch.tensor(
            [float(socket_local_in_body[0]), float(socket_local_in_body[1]), float(socket_local_in_body[2])],
            device=self.device,
            dtype=self.apple.data.root_pos_w.dtype,
        )
        socket_local_used = socket_local_raw.clone()
        if not RANDOM_CONFIG.stem_use_socket_offset:
            socket_local_used = torch.zeros_like(socket_local_used)
        else:
            socket_local_used[0] = socket_local_used[0] * float(RANDOM_CONFIG.stem_socket_offset_xy_scale)
            socket_local_used[1] = socket_local_used[1] * float(RANDOM_CONFIG.stem_socket_offset_xy_scale)
            socket_local_used[2] = socket_local_used[2] * float(RANDOM_CONFIG.stem_socket_offset_z_scale)
            extra_up_m = float(RANDOM_CONFIG.stem_socket_extra_up_m)
            if abs(extra_up_m) > 1e-9:
                z_scale = float(body_scale[2] * root_scale[2])
                if abs(z_scale) > 1e-9:
                    socket_local_used[2] = socket_local_used[2] + (extra_up_m / z_scale)

        socket_local_metric = socket_local_used * body_scale * root_scale

        sim_root = self.apple.data.root_pos_w[0]
        sim_quat = self._normalize_quat(self.apple.data.root_quat_w[0])
        socket_world_runtime = sim_root + self._quat_apply_wxyz(sim_quat, socket_local_metric)

        return socket_world_runtime, socket_local_used, socket_local_metric, socket_local_raw

    def _set_gravity(self, enabled: bool):
        stage = get_current_stage()
        base_path = self._get_apple_prim_path()
        resolved_path = self.apple_body_prim_path or self._resolve_apple_body_prim_path(stage)
        candidate_paths = [resolved_path, f"{base_path}/Apple", base_path]
        seen = set()
        for path in candidate_paths:
            if path is None or path in seen:
                continue
            seen.add(path)
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                try:
                    attr = prim.GetAttribute("physxRigidBody:disableGravity")
                    if attr and attr.IsValid():
                        attr.Set(not enabled)
                        self.gravity_enabled = enabled
                        return True

                    physx_rb = PhysxSchema.PhysxRigidBodyAPI.Get(stage, prim.GetPath())
                    if not physx_rb:
                        physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    if physx_rb:
                        physx_rb.CreateDisableGravityAttr().Set(not enabled)
                        self.gravity_enabled = enabled
                        return True
                except Exception as e:
                    print(f"[STEM WARN] Failed to set gravity for {self.apple_name}: {e}")

        return False

    def _apply_physics_material(self):
        stage = get_current_stage()
        base_path = self._get_apple_prim_path()
        resolved_path = self.apple_body_prim_path or self._resolve_apple_body_prim_path(stage)
        candidate_paths = [resolved_path, f"{base_path}/Apple", base_path]
        seen = set()
        for path in candidate_paths:
            if path is None or path in seen:
                continue
            seen.add(path)
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                try:
                    sim_utils.bind_physics_material(path, APPLE_PHYSICS_MATERIAL_PATH)
                    return True
                except:
                    pass
        return False

    def create_joint(self):
        """Create the D6 joint (anchor is calibrated later). Reuses the prim if it already exists."""
        stage = get_current_stage()
        self.joint_prim_path = f"/World/envs/env_0/stem_joint_{self.apple_name}"
        apple_prim_path = self._resolve_apple_body_prim_path(stage)
        if apple_prim_path is None:
            print("[STEM ERROR] Apple not found")
            return
        self.apple_body_prim_path = apple_prim_path

        self._apply_physics_material()
        socket_data = self._get_socket_world_and_local()
        if socket_data is None:
            print(f"[STEM ERROR] Socket not found for {self.apple_name}")
            return
        socket_world_pos, socket_local_used, socket_local_metric, socket_local_raw = socket_data
        self._debug_joint_setup(socket_world_pos, socket_local_raw, socket_local_used, socket_local_metric)

        # Reuse existing joint prim if present (avoid USD layer bloat)
        existing_prim = stage.GetPrimAtPath(self.joint_prim_path)
        if existing_prim and existing_prim.IsValid():
            # Re-enable and update positions
            enabled_attr = existing_prim.GetAttribute("physics:jointEnabled")
            if enabled_attr and enabled_attr.IsValid():
                enabled_attr.Set(True)

            joint = UsdPhysics.Joint.Get(stage, self.joint_prim_path)
            joint.GetBody1Rel().SetTargets([apple_prim_path])

            existing_prim.GetAttribute("physics:localPos0").Set(
                Gf.Vec3f(float(socket_world_pos[0]), float(socket_world_pos[1]), float(socket_world_pos[2]))
            )
            existing_prim.GetAttribute("physics:localPos1").Set(
                Gf.Vec3f(float(socket_local_used[0]), float(socket_local_used[1]), float(socket_local_used[2]))
            )
            # localRot0 = spawn orientation so the rotational drive rest is the tilted
            # spawn pose (identity here would pull apples back to vertical, killing the tilt).
            _lr0 = (Gf.Quatf(float(self.initial_quat[0]), float(self.initial_quat[1]),
                             float(self.initial_quat[2]), float(self.initial_quat[3]))
                    if self.initial_quat is not None else Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            existing_prim.GetAttribute("physics:localRot0").Set(_lr0)
            existing_prim.GetAttribute("physics:localRot1").Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

            # Per-axis: transZ = along-stem (soft drive for up-yield; detach uses
            # detach_stiffness, not this drive); transX/transY = lateral bending (soft).
            _trans_z = float(self.config.transz_translation_limit_m)
            _trans_lat = float(self.config.lateral_translation_limit_m)
            for axis in ["transX", "transY", "transZ"]:
                limit_api = UsdPhysics.LimitAPI.Get(existing_prim, axis)
                if limit_api:
                    _t = _trans_z if axis == "transZ" else _trans_lat
                    limit_api.GetLowAttr().Set(-_t)
                    limit_api.GetHighAttr().Set(_t)

            # Reset drive target positions to zero
            _k_z, _d_z = float(self.config.transz_drive_stiffness), float(self.config.transz_drive_damping)
            _k_lat, _d_lat = float(self.config.lateral_stiffness), float(self.config.lateral_damping)
            for axis in ["transX", "transY", "transZ"]:
                drive_api = UsdPhysics.DriveAPI.Get(existing_prim, axis)
                if drive_api:
                    drive_api.GetStiffnessAttr().Set(_k_z if axis == "transZ" else _k_lat)
                    drive_api.GetDampingAttr().Set(_d_z if axis == "transZ" else _d_lat)
                    drive_api.GetTargetPositionAttr().Set(0.0)

            self.attached = True
            self.anchor_calibrated = False
            return

        # First time: create joint from scratch
        d6_joint = UsdPhysics.Joint.Define(stage, self.joint_prim_path)
        d6_joint.CreateBody1Rel().SetTargets([apple_prim_path])

        d6_joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(
                float(socket_world_pos[0]),
                float(socket_world_pos[1]),
                float(socket_world_pos[2]),
            )
        )
        d6_joint.CreateLocalPos1Attr().Set(
            Gf.Vec3f(
                float(socket_local_used[0]),
                float(socket_local_used[1]),
                float(socket_local_used[2]),
            )
        )
        # localRot0 = the apple's spawn orientation so the rotational drive rest is the
        # (possibly tilted) spawn pose, not world-upright. With identity here the drive
        # would pull every apple back to vertical, undoing the stem tilt.
        _lr0 = (Gf.Quatf(float(self.initial_quat[0]), float(self.initial_quat[1]),
                         float(self.initial_quat[2]), float(self.initial_quat[3]))
                if self.initial_quat is not None else Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        d6_joint.CreateLocalRot0Attr().Set(_lr0)
        d6_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        joint_prim = stage.GetPrimAtPath(self.joint_prim_path)

        # Enable the joint explicitly
        try:
            enabled_attr = joint_prim.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool)
            enabled_attr.Set(True)
        except Exception:
            pass

        swing = float(self.config.swing_limit_deg)
        twist = float(self.config.twist_limit_deg)
        trans = float(self.config.transz_translation_limit_m)

        # Per-axis: transZ = along-stem (soft drive for up-yield; detach uses
        # detach_stiffness, not this drive); transX/transY = lateral bending (soft).
        _trans_lat = float(self.config.lateral_translation_limit_m)
        for axis in ["transX", "transY", "transZ"]:
            limit_api = UsdPhysics.LimitAPI.Apply(joint_prim, axis)
            _t = trans if axis == "transZ" else _trans_lat
            limit_api.CreateLowAttr().Set(-_t)
            limit_api.CreateHighAttr().Set(_t)

        for axis, limit in [("rotX", twist), ("rotY", swing), ("rotZ", swing)]:
            limit_api = UsdPhysics.LimitAPI.Apply(joint_prim, axis)
            limit_api.CreateLowAttr().Set(-limit)
            limit_api.CreateHighAttr().Set(limit)

        _k_z, _d_z = float(self.config.transz_drive_stiffness), float(self.config.transz_drive_damping)
        _k_lat, _d_lat = float(self.config.lateral_stiffness), float(self.config.lateral_damping)
        for axis in ["transX", "transY", "transZ"]:
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, axis)
            drive_api.CreateTypeAttr().Set("force")
            drive_api.CreateStiffnessAttr().Set(_k_z if axis == "transZ" else _k_lat)
            drive_api.CreateDampingAttr().Set(_d_z if axis == "transZ" else _d_lat)
            drive_api.CreateTargetPositionAttr().Set(0.0)

        for axis in ["rotX", "rotY", "rotZ"]:
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, axis)
            drive_api.CreateTypeAttr().Set("force")
            drive_api.CreateStiffnessAttr().Set(float(self.config.rot_stiffness))
            drive_api.CreateDampingAttr().Set(float(self.config.rot_damping))
            drive_api.CreateTargetPositionAttr().Set(0.0)

        self.attached = True
        self.anchor_calibrated = False

    def calibrate_anchor(self):
        """Calibrate the anchor to the current socket position (call after settling); the
        "rotation" rule also takes the rest centre and orientation here."""
        self.anchor_pos = self._get_current_socket_pos()
        self.initial_quat = self.apple.data.root_quat_w[0].clone()
        self.anchor_calibrated = True
        if self.config.detach_model == "rotation":
            self.centre_rest = self.centre_world().clone()
            self.quat_rest = self.apple.data.root_quat_w[0].clone()

    def centre_world(self) -> torch.Tensor:
        """World position of the fruit centre: the root plus centre_local, when set."""
        root = self.apple.data.root_pos_w[0]
        if self.centre_local is None:
            return root
        return root + self._quat_apply_wxyz(self.apple.data.root_quat_w[0], self.centre_local)

    def remove_joint(self):
        if self.joint_prim_path is None:
            return
        stage = get_current_stage()
        prim = stage.GetPrimAtPath(self.joint_prim_path)
        if prim and prim.IsValid():
            # Disable instead of remove to avoid USD layer bloat
            enabled_attr = prim.GetAttribute("physics:jointEnabled")
            if enabled_attr and enabled_attr.IsValid():
                enabled_attr.Set(False)
            else:
                try:
                    enabled_attr = prim.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool)
                    enabled_attr.Set(False)
                except Exception:
                    # Fallback: remove prim if we can't disable
                    stage.RemovePrim(self.joint_prim_path)
                    self.joint_prim_path = None
        self.attached = False

        if not self.gravity_enabled:
            self._set_gravity(True)

    def reset(self, new_pos: torch.Tensor, quat: Optional[tuple[float, float, float, float]] = None):
        if self.joint_prim_path is not None:
            self.remove_joint()

        if quat is None:
            rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device)
        else:
            rot = torch.tensor([list(quat)], device=self.device, dtype=torch.float32)
        pose = torch.cat([new_pos.unsqueeze(0), rot], dim=-1)

        env_ids = torch.tensor([0], device=self.device)
        self.apple.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.apple.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device), env_ids=env_ids)
        self.spawn_pose = pose.clone()

        self._set_gravity(False)

        self.initial_quat = rot[0].clone()
        self.anchor_pos = None
        self.anchor_calibrated = False
        self.apple_body_prim_path = None
        self.socket_prim_path = None
        self.frame_count = 0
        self.allow_detach = False
        self.attached = True

    def create_joint_deferred(self):
        self.create_joint()
        self._set_gravity(True)

    def enable_detach(self):
        self.allow_detach = True

    def _zero_velocity(self):
        env_ids = torch.tensor([0], device=self.device)
        self.apple.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device), env_ids=env_ids)

    def _hold_at_spawn(self):
        """Put the apple back on its spawn pose, at rest (see HOLD_SPAWN_UNTIL_STEM)."""
        pose = getattr(self, "spawn_pose", None)
        if pose is None:
            self._zero_velocity()
            return
        env_ids = torch.tensor([0], device=self.device)
        self.apple.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.apple.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device), env_ids=env_ids)

    def apply_world_drift(self, velocity_xyz, dt: float) -> bool:
        """Move the stem joint world anchor by velocity*dt so the attached apple
        drifts in world frame.

        Call this per-step from eval_policy.py for testing moving-apple scenes.
        ``self.config.translation_limit_m`` is not read by the D6 joint: its
        translation limits come from ``transz_translation_limit_m`` and
        ``lateral_translation_limit_m`` when the joint is created.
        """
        if not self.attached or self.joint_prim_path is None or dt <= 0.0:
            return False
        drift_delta = torch.as_tensor(velocity_xyz, device=self.device, dtype=torch.float32) * float(dt)
        if torch.linalg.norm(drift_delta).item() <= 1e-12:
            return False
        if self.anchor_pos is not None:
            new_anchor = self.anchor_pos.to(dtype=torch.float32) + drift_delta
            self.anchor_pos = new_anchor.clone()
        else:
            socket_pos = self._get_current_socket_pos()
            new_anchor = socket_pos.to(dtype=torch.float32) + drift_delta
        return self._set_joint_world_anchor(new_anchor)

    def _set_joint_world_anchor(self, anchor_world: torch.Tensor) -> bool:
        if self.joint_prim_path is None:
            return False

        stage = get_current_stage()
        joint_prim = stage.GetPrimAtPath(self.joint_prim_path)
        if not joint_prim.IsValid():
            return False

        attr = joint_prim.GetAttribute("physics:localPos0")
        if not attr or not attr.IsValid():
            try:
                joint = UsdPhysics.Joint.Get(stage, self.joint_prim_path)
                attr = joint.CreateLocalPos0Attr()
            except Exception:
                return False

        anchor_world = anchor_world.to(dtype=torch.float32)
        attr.Set(
            Gf.Vec3f(
                float(anchor_world[0].item()),
                float(anchor_world[1].item()),
                float(anchor_world[2].item()),
            )
        )
        return True

    def _get_current_socket_pos(self) -> torch.Tensor:
        if not RANDOM_CONFIG.stem_use_socket_offset:
            return self.apple.data.root_pos_w[0].to(dtype=torch.float32)

        socket_data = self._get_socket_world_and_local()
        if socket_data is not None:
            socket_world, _, _, _ = socket_data
            return socket_world.to(dtype=torch.float32)

        apple_pos = self.apple.data.root_pos_w[0]
        return apple_pos.to(dtype=torch.float32)

    def _compute_stem_force(self) -> tuple[float, float, float]:
        """
        Compute total force and its vertical component.

        Returns:
            force: total force (N)
            displacement_m: total displacement (m)
            vertical_force: vertical force (N) - positive = downward (pulling off the stem)
        """
        if self.anchor_pos is None or not self.anchor_calibrated:
            return 0.0, 0.0, 0.0

        current_socket = self._get_current_socket_pos()
        displacement = current_socket - self.anchor_pos
        displacement_m = torch.norm(displacement).item()
        # detach_stiffness is deliberately independent of the soft transZ PhysX drive: the
        # detach trigger is detach_stiffness x world-Z displacement (30 N at 6 mm with the
        # defaults), whatever the stiffness of the physical along-stem drive.
        force = self.config.detach_stiffness * displacement_m

        vertical_displacement = -displacement[2].item()  # + => pulling down
        vertical_force = self.config.detach_stiffness * abs(vertical_displacement) if vertical_displacement > 0 else 0.0

        return force, displacement_m, vertical_force

    def update(self, dt: float) -> bool:
        """Check the live stem force against the detach threshold for one sim step.

        No-op (and records ``last_fv = 0``) while already detached or before
        ``enable_detach()`` has been called. Otherwise recomputes the vertical
        stem force and removes the joint (detaching the apple) once it exceeds
        ``config.break_force``; with ``config.detach_model == "rotation"`` the
        rule is ``_update_rotation``. Returns True on the step the apple actually
        detaches, False otherwise.
        """
        if self.config.detach_model == "rotation":
            return self._update_rotation()
        if not self.attached:
            self.last_fv = 0.0
            return False

        self.frame_count += 1

        if not self.allow_detach:
            self.last_fv = 0.0
            return False

        # Detach only on vertical force > threshold
        _, _, vertical_force = self._compute_stem_force()
        # Live stem preload, readable by the collector's force-feedback mate-watch
        # (a touching neighbour whose Fv approaches break_force has no margin left:
        # the pick must pause/slow instead of walking the mm-tuned knife edge).
        self.last_fv = float(vertical_force)

        if vertical_force > self.config.break_force:
            print(f"[DETACH] {self.apple_name}: Fv={vertical_force:.1f}N > {self.config.break_force}N")
            self.remove_joint()
            return True

        return False

    def _update_rotation(self) -> bool:
        """The "rotation" rule (stem_models.rotation_model): traction from the drop of the fruit
        centre below its rest position, bending and torsion of the stem axis from its rest
        orientation. The traction is the live ``last_fv``."""
        if not self.attached:
            self.last_fv = 0.0
            return False
        self.frame_count += 1
        if not self.allow_detach or self.centre_rest is None or not self.anchor_calibrated:
            self.last_fv = 0.0
            return False
        drop = float(self.centre_rest[2] - self.centre_world()[2])
        q_now = self.apple.data.root_quat_w[0].tolist()
        q_rest = self.quat_rest.tolist()
        tilt = stem_models.stem_tilt_deg(q_now, q_rest)
        twist = stem_models.stem_twist_deg(q_now, q_rest)
        traction, detached, reason = stem_models.rotation_model(
            drop, tilt, self.config.detach_stiffness, self.config.break_force, self.config.tilt_break_deg,
            twist_deg=twist, torsion_break_deg=self.config.torsion_break_deg)
        self.last_fv = float(traction)
        self.last_tilt_deg = float(tilt)
        self.last_twist_deg = float(twist)
        if detached:
            self.last_reason = reason
            print(f"[DETACH] {self.apple_name}: {reason} traction={traction:.1f}N (centre drop {drop*1000:.1f}mm) "
                  f"tilt={tilt:.1f}deg (break {self.config.tilt_break_deg:.0f}deg) twist={twist:.1f}deg "
                  f"(break {self.config.torsion_break_deg:.0f}deg) model=rotation", flush=True)
            self.remove_joint()
            return True
        return False

    def _calc_angle(self, quat: torch.Tensor) -> float:
        if self.initial_quat is None:
            return 0.0
        dot = torch.clamp(torch.sum(quat * self.initial_quat), -1.0, 1.0)
        return float(torch.rad2deg(2.0 * torch.acos(torch.abs(dot))))


# =============================================================================
# GLOBAL MANAGER
# =============================================================================

_d6_constraints: list[D6StemConstraint] = []
# Keep each apple exactly at its spawn pose until its stem joint exists. The gravity
# switch (D6StemConstraint._set_gravity) is a USD attribute that PhysX honours only the first time an apple prim
# is used in a process: from the second reset on, gravity is already on and the apple
# free-falls ~6.8 mm per env step until the joint is created at JOINT_CREATION_FRAME,
# so the stem is built a few centimetres below the requested position.
# Off by default so collection keeps the distribution its datasets were recorded with;
# eval_policy turns it on (--tune spawn_hold, true by default) to replay scene files at
# their heights.
HOLD_SPAWN_UNTIL_STEM: bool = False
_stem_initialized: bool = False
_stabilization_frames: int = 0
_joints_created: bool = False
_gripper_joint_log_accum_s: float = 0.0


def _log_gripper_joint_values(env, dt: float):
    if not RANDOM_CONFIG.gripper_joint_realtime_log:
        return

    global _gripper_joint_log_accum_s
    hz = max(0.1, float(RANDOM_CONFIG.gripper_joint_log_hz))
    period = 1.0 / hz
    _gripper_joint_log_accum_s += float(dt)
    if _gripper_joint_log_accum_s < period:
        return
    _gripper_joint_log_accum_s = 0.0

    robot = env.scene["robot"]
    names = list(getattr(robot.data, "joint_names", []))
    joint_pos_data = getattr(robot.data, "joint_pos", None)
    if joint_pos_data is None:
        try:
            joint_pos_data = joint_pos(env)
        except Exception:
            return

    if joint_pos_data is None or len(names) == 0:
        return
    if "joint7" not in names or "joint8" not in names:
        return

    idx7 = names.index("joint7")
    idx8 = names.index("joint8")
    j7 = float(joint_pos_data[0, idx7].item())
    j8 = float(joint_pos_data[0, idx8].item())
    opening = j7 - j8
    print(f"[GRIPPER_RT] joint7={j7:.4f} joint8={j8:.4f} opening={opening:.4f}")


def _debug_dump_points(points: list[tuple[str, torch.Tensor]], label: str):
    if not RANDOM_CONFIG.stem_joint_debug or len(points) < 2:
        return
    min_dist = float("inf")
    min_pair = ("", "")
    for i, (name_i, pos_i) in enumerate(points):
        for name_j, pos_j in points[i + 1 :]:
            dist = torch.norm(pos_i - pos_j).item()
            if dist < min_dist:
                min_dist = dist
                min_pair = (name_i, name_j)
    print(
        f"[STEM_DEBUG] {label}: min_dist={min_dist:.4f}m "
        f"pair={min_pair[0]}-{min_pair[1]} threshold={RANDOM_CONFIG.stem_joint_warn_distance_m:.3f}m"
    )
    if min_dist < RANDOM_CONFIG.stem_joint_warn_distance_m:
        print(
            f"[STEM_DEBUG][WARN] {label}: points too close (< {RANDOM_CONFIG.stem_joint_warn_distance_m:.3f}m)"
        )
    for name, pos in points:
        print(f"[STEM_DEBUG] {label} {name}={D6StemConstraint._fmt_vec3(pos)}")


def _debug_dump_socket_spacing(label: str):
    if not RANDOM_CONFIG.stem_joint_debug:
        return
    points: list[tuple[str, torch.Tensor]] = []
    for c in _d6_constraints:
        if not c.attached:
            continue
        points.append((c.apple_name, c._get_current_socket_pos()))
    _debug_dump_points(points, label)


def read_prim_pose(prim_path: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    stage = get_current_stage()
    if stage is None:
        return None
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None

    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        return None

    pos = (0.0, 0.0, 0.0)
    quat = (1.0, 0.0, 0.0, 0.0)
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            val = op.Get()
            if val is not None:
                pos = (float(val[0]), float(val[1]), float(val[2]))
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            q = op.Get()
            if q is not None:
                imag = q.GetImaginary()
                quat = (float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))

    return pos, quat


def _set_prim_pose(prim_path: str, pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> bool:
    """Set local translate + orient on a prim (adds ops if missing).

    Match the precision of any existing op so we don't get a USD type mismatch
    when the source USD authored ops as GfQuatf / GfVec3f.
    """
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        return False
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    # Translate
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            existing = op.Get()
            if isinstance(existing, Gf.Vec3d):
                op.Set(Gf.Vec3d(px, py, pz))
            else:
                op.Set(Gf.Vec3f(px, py, pz))
            break
    else:
        xformable.AddTranslateOp().Set(Gf.Vec3f(px, py, pz))
    # Orient (quaternion)
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            existing = op.Get()
            if isinstance(existing, Gf.Quatf):
                op.Set(Gf.Quatf(qw, qx, qy, qz))
            else:
                op.Set(Gf.Quatd(qw, qx, qy, qz))
            return True
    xformable.AddOrientOp().Set(Gf.Quatd(qw, qx, qy, qz))
    return True


def _set_prim_uniform_scale(prim_path: str, scale: float) -> bool:
    """Set uniform local scale on a prim (adds scale op if missing)."""
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        return False

    s = float(max(1e-4, scale))
    scale_vec = Gf.Vec3f(s, s, s)
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            op.Set(scale_vec)
            return True
    try:
        xformable.AddScaleOp().Set(scale_vec)
        return True
    except Exception:
        return False


def _resolve_apple_body_path(apple_root_path: str) -> Optional[str]:
    """Resolve the prim that actually carries rigid-body transforms for an apple."""
    stage = get_current_stage()
    root_prim = stage.GetPrimAtPath(apple_root_path)
    if not root_prim.IsValid():
        return None

    candidates = [
        f"{apple_root_path}/World/Apple",
        f"{apple_root_path}/Apple",
        f"{apple_root_path}/World",
        apple_root_path,
    ]
    valid_fallback: Optional[str] = None
    for path in candidates:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            continue
        if valid_fallback is None:
            valid_fallback = path
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            return path

    # Fallback: scan the referenced subtree and pick the first rigid-body prim.
    for prim in Usd.PrimRange(root_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            return str(prim.GetPath())

    return valid_fallback


def _set_apple_uniform_scale(apple_root_path: str, scale: float) -> bool:
    """Set apple scale on the non-physics container prim to keep it persistent.

    PhysX runtime updates may overwrite xform values on the rigid-body prim.
    Applying scale on the parent container avoids the apparent "snap back to 1".
    """
    # Prefer scaling the top-level apple container (stable across root pose writes).
    root_ok = _set_prim_uniform_scale(apple_root_path, scale)

    # Keep the rigid body prim at unit scale to avoid double-scaling artifacts.
    body_path = _resolve_apple_body_path(apple_root_path)
    if body_path is not None and body_path != apple_root_path:
        _set_prim_uniform_scale(body_path, 1.0)

    if root_ok:
        return True
    if body_path is not None:
        return _set_prim_uniform_scale(body_path, scale)
    return False


def set_apple_scales_prestartup(env, env_ids: torch.Tensor | None):
    """Apply apple scales before simulation starts (persistent under PhysX)."""
    global _apple_startup_scales
    _apple_startup_scales = {}

    if env_ids is None:
        env_id_list = list(range(env.scene.num_envs))
    else:
        try:
            env_id_list = env_ids.cpu().tolist()
        except Exception:
            env_id_list = [0]

    lo = float(RANDOM_CONFIG.apple_scale_min)
    hi = float(RANDOM_CONFIG.apple_scale_max)
    if hi < lo:
        lo, hi = hi, lo
    if abs(hi - lo) < 1e-6:
        scale_palette = np.array([lo], dtype=np.float32)
    else:
        scale_palette = np.array(
            [
                lo,
                lo + 0.2 * (hi - lo),
                lo + 0.4 * (hi - lo),
                lo + 0.6 * (hi - lo),
                lo + 0.8 * (hi - lo),
                hi,
            ],
            dtype=np.float32,
        )
        scale_palette = np.unique(np.clip(scale_palette, lo, hi))

    for env_id in env_id_list:
        replace = len(ALL_APPLE_NAMES) > len(scale_palette)
        picks = APPLE_RNG.choice(scale_palette, size=len(ALL_APPLE_NAMES), replace=replace)
        for name, scale in zip(ALL_APPLE_NAMES, picks):
            prim_name = name.replace("apple", "Apple")
            prim_path = f"/World/envs/env_{env_id}/{prim_name}"
            scale_f = float(scale)
            _apple_startup_scales[f"{env_id}:{name}"] = scale_f
            if not _set_apple_uniform_scale(prim_path, scale_f):
                print(f"[APPLE][WARN] Failed to apply startup scale to {prim_path}: {scale_f:.3f}")

    # Print one-line summary for env_0 to make the assigned scales visible.
    if len(env_id_list) > 0:
        env0 = env_id_list[0]
        parts = []
        for name in ALL_APPLE_NAMES:
            s = _apple_startup_scales.get(f"{env0}:{name}", None)
            if s is not None:
                parts.append(f"{name}={s:.2f}")
        if parts:
            print(f"[APPLE] startup scales env_{env0}: " + ", ".join(parts))


def apply_apple_material_prestartup(env, env_ids: torch.Tensor | None):
    """Apply the deep-red matte apple material before the first render (render-effective).

    RTX bakes the MDL material at the first render, so per-reset apple material edits are
    silently ignored. Prestartup runs before the first render (like
    set_apple_scales_prestartup, whose per-apple scales do reach the render), so the
    matte-dielectric applied here takes effect, with the solid colour (apple_red_color /
    apple_unripe_color) in place of the diffuse texture. apple0.usda also ships no
    material override (defaultPrim=World), so red apples otherwise show the Omniverse payload's
    pale, washed-out look. Set RANDOM_CONFIG.apple_material_prestartup=False to skip it.
    """
    if not RANDOM_CONFIG.apple_material_prestartup:
        return
    # Per-apple solid diffuse colour is applied via _force_apple_matte_dielectric below (the OmniPBR
    # ignores the deep-red texture as a plain input; a solid diffuse_color_constant is what renders).
    if env_ids is None:
        env_id_list = list(range(env.scene.num_envs))
    else:
        try:
            env_id_list = env_ids.cpu().tolist()
        except Exception:
            env_id_list = [0]
    n = 0
    for env_id in env_id_list:
        for name in ALL_APPLE_NAMES:
            prim_name = name.replace("apple", "Apple")
            prim_path = f"/World/envs/env_{env_id}/{prim_name}"
            is_unripe = "unripe" in name
            color = RANDOM_CONFIG.apple_unripe_color if is_unripe else RANDOM_CONFIG.apple_red_color
            if _force_apple_matte_dielectric(prim_path, solid_color=color):
                n += 1
    print(f"[APPLE] prestartup material: deep-red matte on {n} apple shader(s) "
          f"(debug_solid={tuple(RANDOM_CONFIG.apple_debug_solid) or None})")


def _apply_apple_texture(apple_root_path: str, texture_path: str) -> bool:
    # Scene JSONs store texture paths relative to the assets root
    # (e.g. "usd/apple_texture/apple_dark.png"); resolve them against
    # assets_path. Absolute paths are used as given.
    if texture_path and not os.path.isabs(texture_path):
        texture_path = os.path.join(assets_path, texture_path)
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(apple_root_path)
    if not prim.IsValid():
        return False
    updated = False
    asset_path = Sdf.AssetPath(texture_path)
    for p in Usd.PrimRange(prim):
        attr = p.GetAttribute("inputs:diffuse_texture")
        if attr and attr.IsValid():
            try:
                attr.Set(asset_path)
                updated = True
            except Exception:
                pass
        attr_file = p.GetAttribute("inputs:diffuse_texture:file")
        if attr_file and attr_file.IsValid():
            try:
                attr_file.Set(asset_path)
                updated = True
            except Exception:
                pass
    # Fallback: force-create on the common shader path
    shader_prim = stage.GetPrimAtPath(f"{apple_root_path}/Looks/Apple_Mat/Shader")
    if shader_prim and shader_prim.IsValid():
        attr = shader_prim.GetAttribute("inputs:diffuse_texture")
        if not attr or not attr.IsValid():
            try:
                attr = shader_prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
            except Exception:
                attr = None
        if attr and attr.IsValid():
            try:
                attr.Set(asset_path)
                updated = True
            except Exception:
                pass
        attr_file = shader_prim.GetAttribute("inputs:diffuse_texture:file")
        if not attr_file or not attr_file.IsValid():
            try:
                attr_file = shader_prim.CreateAttribute("inputs:diffuse_texture:file", Sdf.ValueTypeNames.Asset)
            except Exception:
                attr_file = None
        if attr_file and attr_file.IsValid():
            try:
                attr_file.Set(asset_path)
                updated = True
            except Exception:
                pass
    if not updated and RANDOM_CONFIG.apple_variant_debug:
        print(f"[APPLE][WARN] Failed to apply texture to {apple_root_path}: {texture_path}")
    return updated


def _force_apple_matte_dielectric(apple_root_path: str, solid_color: tuple | None = None) -> bool:
    """Make the apple a matte dielectric so its deep-red diffuse albedo shows + responds to light.

    Without this, the Omniverse Apple payload's OmniPBR material renders pale, washed-out and
    almost light-independent under this scene's lighting. This is not actually a metallic
    surface: the payload's own metallic map is uniformly zero everywhere, so
    ``metallic_constant``/``metallic_texture_influence`` are already effectively
    dielectric before this function runs. The parameters that make the visible difference are
    the roughness ones: pinning ``reflection_roughness_texture_influence`` to 0 and driving a
    flatter ``reflection_roughness_constant`` + lower ``specular_level`` removes the glossy,
    blown-out highlight that reads as "pale". The metallic inputs are zeroed here too, for
    robustness against a payload that might ship a non-zero metallic map, even
    though they are a no-op on the current asset. With ``solid_color`` (or
    ``RANDOM_CONFIG.apple_debug_solid``) the diffuse texture is cleared and that colour is
    written; otherwise the texture stays. Disable with
    ``RANDOM_CONFIG.apple_matte_dielectric = False``.
    """
    if not RANDOM_CONFIG.apple_matte_dielectric:
        return False
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(apple_root_path)
    if not prim.IsValid():
        return False
    params = (
        ("metallic_texture_influence", 0.0),               # stop the metal map driving it (zero here)
        ("metallic_constant", 0.0),                        # dielectric
        ("reflection_roughness_texture_influence", 0.0),   # stop the glossy roughness map
        ("reflection_roughness_constant", float(RANDOM_CONFIG.apple_roughness)),
        ("specular_level", float(RANDOM_CONFIG.apple_specular)),
    )
    # Solid diffuse colour: apple_debug_solid (if set) forces all apples to one colour (debug);
    # otherwise use the per-apple solid_color passed in (crimson for ripe, green for unripe).
    debug_solid = (tuple(RANDOM_CONFIG.apple_debug_solid) if RANDOM_CONFIG.apple_debug_solid
                   else (tuple(solid_color) if solid_color else None))
    updated = [False]

    def _tune(shader_prim) -> None:
        # Only touch OmniPBR apple shaders (they carry a diffuse_texture / metallic input).
        if not (shader_prim.GetAttribute("inputs:diffuse_texture").IsValid()
                or shader_prim.GetAttribute("inputs:metallic_texture_influence").IsValid()):
            return
        for name, val in params:
            attr = shader_prim.GetAttribute(f"inputs:{name}")
            if not (attr and attr.IsValid()):
                try:
                    attr = shader_prim.CreateAttribute(f"inputs:{name}", Sdf.ValueTypeNames.Float)
                except Exception:
                    attr = None
            if attr and attr.IsValid():
                try:
                    attr.Set(float(val))
                    updated[0] = True
                except Exception:
                    pass
        if debug_solid is not None:
            # Kill the texture connection + drive a solid diffuse constant -> unmistakable colour.
            for tex in ("inputs:diffuse_texture", "inputs:diffuse_texture:file"):
                a = shader_prim.GetAttribute(tex)
                if a and a.IsValid():
                    try:
                        a.Set(Sdf.AssetPath(""))
                    except Exception:
                        pass
            for cname in ("diffuse_color_constant", "diffuse_tint", "diffuse_color"):
                a = shader_prim.GetAttribute(f"inputs:{cname}")
                if not (a and a.IsValid()):
                    try:
                        a = shader_prim.CreateAttribute(f"inputs:{cname}", Sdf.ValueTypeNames.Color3f)
                    except Exception:
                        a = None
                if a and a.IsValid():
                    try:
                        a.Set(Gf.Vec3f(float(debug_solid[0]), float(debug_solid[1]), float(debug_solid[2])))
                        updated[0] = True
                    except Exception:
                        pass

    for p in Usd.PrimRange(prim):
        _tune(p)
    # Robust fallbacks: defaultPrim=World nests the material one level deeper (.../Apple/Looks/...).
    for sp in (f"{apple_root_path}/Looks/Apple_Mat/Shader",
               f"{apple_root_path}/Apple/Looks/Apple_Mat/Shader"):
        shader_prim = stage.GetPrimAtPath(sp)
        if shader_prim and shader_prim.IsValid():
            _tune(shader_prim)
    if not updated[0] and RANDOM_CONFIG.apple_variant_debug:
        print(f"[APPLE][WARN] matte-dielectric: no OmniPBR shader under {apple_root_path}")
    return updated[0]


def _clear_apple_texture(apple_root_path: str) -> bool:
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(apple_root_path)
    if not prim.IsValid():
        return False
    cleared = False
    for p in Usd.PrimRange(prim):
        attr = p.GetAttribute("inputs:diffuse_texture")
        if attr and attr.IsValid():
            try:
                attr.Clear()
                cleared = True
            except Exception:
                pass
        attr_file = p.GetAttribute("inputs:diffuse_texture:file")
        if attr_file and attr_file.IsValid():
            try:
                attr_file.Clear()
                cleared = True
            except Exception:
                pass
    shader_prim = stage.GetPrimAtPath(f"{apple_root_path}/Looks/Apple_Mat/Shader")
    if shader_prim and shader_prim.IsValid():
        attr = shader_prim.GetAttribute("inputs:diffuse_texture")
        if attr and attr.IsValid():
            try:
                attr.Clear()
                cleared = True
            except Exception:
                pass
        attr_file = shader_prim.GetAttribute("inputs:diffuse_texture:file")
        if attr_file and attr_file.IsValid():
            try:
                attr_file.Clear()
                cleared = True
            except Exception:
                pass
    return cleared


def _clear_apple_albedo(apple_root_path: str) -> bool:
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(apple_root_path)
    if not prim.IsValid():
        return False
    cleared = False
    for p in Usd.PrimRange(prim):
        for attr_name in ("inputs:diffuse_color_constant", "inputs:diffuse_color", "inputs:base_color", "inputs:albedo"):
            attr = p.GetAttribute(attr_name)
            if attr and attr.IsValid():
                try:
                    attr.Clear()
                    cleared = True
                except Exception:
                    pass
        attr = p.GetAttribute("primvars:displayColor")
        if attr and attr.IsValid():
            try:
                attr.Clear()
                cleared = True
            except Exception:
                pass
    return cleared


def _random_apple_albedo() -> tuple[float, float, float]:
    if np.random.uniform(0.0, 1.0) < RANDOM_CONFIG.apple_albedo_green_prob:
        hue = np.random.uniform(0.25, 0.40)
    else:
        hue = np.random.uniform(0.0, 0.05)
    sat = np.random.uniform(0.65, 1.0)
    val = np.random.uniform(0.65, 1.0)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (float(r), float(g), float(b))


def _apply_apple_albedo(apple_root_path: str, color: tuple[float, float, float]) -> bool:
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(apple_root_path)
    if not prim.IsValid():
        return False
    updated = False
    for p in Usd.PrimRange(prim):
        for attr_name in ("inputs:diffuse_color_constant", "inputs:diffuse_color", "inputs:base_color", "inputs:albedo"):
            attr = p.GetAttribute(attr_name)
            if attr and attr.IsValid():
                try:
                    attr.Set(Gf.Vec3f(*color))
                    updated = True
                except Exception:
                    pass
        attr = p.GetAttribute("primvars:displayColor")
        if attr and attr.IsValid():
            try:
                attr.Set([Gf.Vec3f(*color)])
                updated = True
            except Exception:
                pass
    return updated


def _set_apple_payload_mesh_visibility(apple_root_path: str, visible: bool) -> bool:
    stage = get_current_stage()
    if stage is None:
        return False
    body_path = _resolve_apple_body_path(apple_root_path)
    if body_path is None:
        return False
    body_prim = stage.GetPrimAtPath(body_path)
    if not body_prim.IsValid():
        return False

    changed = False
    socket_prefix = f"{body_path}/socket"
    override_prefix = f"{body_path}/OODVisual"
    for prim in Usd.PrimRange(body_prim):
        path = str(prim.GetPath())
        if path == body_path:
            continue
        if path.startswith(socket_prefix) or path.startswith(override_prefix):
            continue
        imageable = UsdGeom.Imageable(prim)
        if not imageable:
            continue
        try:
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()
            changed = True
        except Exception:
            pass
    return changed


def _clear_apple_visual_override(apple_root_path: str) -> bool:
    stage = get_current_stage()
    if stage is None:
        return False
    body_path = _resolve_apple_body_path(apple_root_path)
    if body_path is None:
        return False
    override_path = f"{body_path}/OODVisual"
    prim = stage.GetPrimAtPath(override_path)
    removed = False
    if prim.IsValid():
        try:
            stage.RemovePrim(override_path)
            removed = True
        except Exception:
            pass
    _set_apple_payload_mesh_visibility(apple_root_path, True)
    return removed


def _apply_apple_visual_usd(
    apple_root_path: str,
    usd_path: str,
    scale: float = 1.0,
    orient_wxyz: Optional[tuple] = None,
) -> bool:
    """Mount ``usd_path`` as a visual override on the given apple body.

    ``scale`` is applied as a uniform Xform op on the override child Xform,
    composed with the parent apple-body scale. Use it to bring distractor
    USDs (Omniverse Tchotchkes / fruit assets whose native bbox is not
    ~7 cm) close to apple size. ``orient_wxyz`` is a quaternion applied
    as an Orient op on the same child, useful for distractor USDs whose
    native pose is rotated (e.g. lemon lying on its side).
    """
    stage = get_current_stage()
    if stage is None:
        return False
    body_path = _resolve_apple_body_path(apple_root_path)
    if body_path is None:
        return False

    _clear_apple_texture(apple_root_path)
    _clear_apple_albedo(apple_root_path)
    _clear_apple_visual_override(apple_root_path)

    override_path = f"{body_path}/OODVisual"
    try:
        prim = UsdGeom.Xform.Define(stage, override_path).GetPrim()
        xformable = UsdGeom.Xformable(prim)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        if orient_wxyz is not None and len(orient_wxyz) == 4:
            w, x, y, z = [float(v) for v in orient_wxyz]
            xformable.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        else:
            xformable.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        s = float(scale) if scale and scale > 0 else 1.0
        xformable.AddScaleOp().Set(Gf.Vec3f(s, s, s))
        # Like texture paths, a relative USD path is relative to the assets
        # root; absolute paths and URLs are used as given.
        if usd_path and "://" not in usd_path and not os.path.isabs(usd_path):
            usd_path = os.path.join(assets_path, usd_path)
        refs = prim.GetReferences()
        refs.ClearReferences()
        refs.AddReference(usd_path)
        _set_apple_payload_mesh_visibility(apple_root_path, False)
        return True
    except Exception:
        _clear_apple_visual_override(apple_root_path)
        return False


def _apply_apple_visual_spec(apple_root_path: str, spec: Optional[dict]) -> bool:
    if not isinstance(spec, dict):
        _clear_apple_visual_override(apple_root_path)
        _clear_apple_texture(apple_root_path)
        _clear_apple_albedo(apple_root_path)
        return True

    visual_usd_path = spec.get("visual_usd_path")
    texture_path = spec.get("texture_path")
    rgb = spec.get("albedo_rgb")
    visual_scale = spec.get("visual_scale", 1.0)
    visual_orient_wxyz = spec.get("visual_orient_wxyz")

    if isinstance(visual_usd_path, str) and visual_usd_path:
        return _apply_apple_visual_usd(
            apple_root_path, visual_usd_path,
            scale=float(visual_scale),
            orient_wxyz=visual_orient_wxyz,
        )

    _clear_apple_visual_override(apple_root_path)
    if isinstance(texture_path, str) and texture_path:
        _clear_apple_albedo(apple_root_path)
        return _apply_apple_texture(apple_root_path, texture_path)
    if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
        _clear_apple_texture(apple_root_path)
        return _apply_apple_albedo(apple_root_path, tuple(float(v) for v in rgb))

    _clear_apple_texture(apple_root_path)
    _clear_apple_albedo(apple_root_path)
    return True


def _contact_force_from_sensor(sensor, device: str) -> torch.Tensor:
    """Return summed contact force magnitude per env from a ContactSensor."""
    if sensor is None:
        return torch.zeros((1,), device=device)
    data = sensor.data
    forces = data.force_matrix_w
    if forces is None:
        forces = data.net_forces_w
    if forces is None:
        return torch.zeros((sensor.num_instances,), device=device)

    forces = torch.nan_to_num(forces)
    if forces.ndim == 4:
        # (num_envs, B, M, 3)
        mags = torch.linalg.norm(forces, dim=-1).sum(dim=(1, 2))
    elif forces.ndim == 3:
        # (num_envs, B, 3)
        mags = torch.linalg.norm(forces, dim=-1).sum(dim=1)
    else:
        mags = torch.zeros((forces.shape[0],), device=forces.device)
    return mags


def get_gripper_contact_force(env) -> torch.Tensor:
    """Get total normal contact force magnitude on the two gripper fingers.

    The finger sensors have no filter, so contacts with any body count, not only apples.
    """
    sensors = env.scene.sensors
    left = sensors.get("contact_gripper_left", None)
    right = sensors.get("contact_gripper_right", None)

    force = _contact_force_from_sensor(left, env.device)
    force += _contact_force_from_sensor(right, env.device)

    return force.unsqueeze(-1)


def set_camera_poses(env, env_ids: torch.Tensor, front_pos=None, front_quat=None):
    """Force the front camera prim to its local pose: FRONT_CAM_POS / FRONT_CAM_QUAT, or the
    front_pos / front_quat (wxyz) params of the event term."""
    try:
        env_id_list = env_ids.cpu().tolist()
    except Exception:
        env_id_list = [0]

    for env_id in env_id_list:
        env_root = f"/World/envs/env_{env_id}"
        _set_prim_pose(
            f"{env_root}/Robot/piper_camera/front_cam",
            FRONT_CAM_POS if front_pos is None else front_pos,
            FRONT_CAM_QUAT if front_quat is None else front_quat,
        )
    return None


def _apple_spawn_scale(nm):
    """The live prim's startup scale, 0.9 when no stage exists (outside Isaac)."""
    try:
        import omni.usd  # type: ignore
        _st = omni.usd.get_context().get_stage()
        _idx = nm.split("_")[-1]
        _pr = _st.GetPrimAtPath(f"/World/envs/env_0/Apple_{_idx}")
        _at = _pr.GetAttribute("xformOp:scale") if _pr and _pr.IsValid() else None
        if _at and _at.HasValue():
            _s = _at.Get()
            return float(max(_s[0], _s[1]))
    except Exception:
        pass
    return 0.9


def _apple_root_offset(nm):
    """How far the fruit's centre sits above the root pose written to the sim.

    The builders in :mod:`piper_harvest_lab.cluster_layout` return centre
    positions, but ``pose_ranges`` are root poses -- the apple body's root sits
    at the fruit's lower pole. The two only cancel when both fruit share a spawn
    scale: on a vertical pair whose scales differ the mismatch is
    ``c * (scale_lower - scale_upper)``, up to 10.5 mm, enough to turn a designed
    3 mm gap into a 7.5 mm interpenetration whenever the bigger apple sits below.
    Convert before writing, and before fitting to bounds -- the bounds are root
    poses too.
    """
    from piper_harvest_lab.cluster_layout import APPLE_SEMI_AXES_M
    return APPLE_SEMI_AXES_M[2] * _apple_spawn_scale(nm)


def _apple_spawn_radius(nm):
    """Horizontal semi-axis of an apple at its spawn scale.

    The apple asset is a spheroid, not a sphere: its semi-axes at scale 1 are
    approximately 44.6 x 43.7 x 52.4 mm (taller than it is wide). Using the
    real horizontal semi-axis here (rather than a nominal round radius)
    matters for placement: ``r_i + r_j`` sums must reflect the true horizontal
    extent so "touching" layouts (see :mod:`cluster_layout`) place apples next
    to each other with the intended few-millimetre gap, neither leaving a
    visible extra gap nor letting a stacked pair interpenetrate.

    The spheroid is handled by working in the z-squashed space where the fruit
    is a sphere of this radius (see cluster_layout.APPLE_Z_RATIO); the
    spawn-separation check below squashes the same way, so the two still agree
    -- which they must, or a deliberate layout re-triggers the collision
    fallback and gets spread.
    """
    from piper_harvest_lab.cluster_layout import APPLE_SEMI_AXES_M
    return APPLE_SEMI_AXES_M[0] * _apple_spawn_scale(nm)


# ---- Special scene layouts (shared by HedgeV1 and HedgeV2) ----
def sample_special_config(bounds: dict, apple_names: list[str],
                          ) -> tuple[list[str], list[dict], str] | None:
    """Return (apple_names, pose_ranges, label) for a special configuration, or None.

    Each config randomises its anchor point within the volume so the same
    pattern (e.g. "cluster") appears in different locations across episodes.
    Anchors are edge-biased: 50% chance each axis is forced to the outer 30%.

    Shared by HedgeV1 and HedgeV2, so both hedges draw from the same layout
    pool. ``apple_names`` is the caller's red-apple pool -- the draw keeps its
    own count and takes the first n names. The optional
    ``V2_FORCE_SPECIAL_LABEL`` env var forces one layout whenever the special
    draw fires (both hedges honour it, despite the V2-specific name).
    """
    x_min, x_max = bounds["x"]
    y_min, y_max = bounds["y"]
    z_min, z_max = bounds["z"]
    y_mid = (y_min + y_max) / 2.0

    def _rand(lo, hi):
        return float(APPLE_RNG.uniform(lo, hi))

    def _pt(v, amp=0.015):
        """Return a point-range (min==max) with small jitter."""
        j = float(APPLE_RNG.uniform(-amp, amp))
        return (v + j, v + j)

    def _edge_biased(lo, hi, margin=0.02):
        """50% chance: pick from outer 30% of the range; else full range."""
        if APPLE_RNG.random() < 0.5:
            span = hi - lo
            if APPLE_RNG.random() < 0.5:
                return _rand(lo + margin, lo + span * 0.3)
            else:
                return _rand(hi - span * 0.3, hi - margin)
        return _rand(lo + margin, hi - margin)

    # Edge-biased anchors: pattern positions vary across the whole volume
    cx = _edge_biased(x_min, x_max)
    cy = _edge_biased(y_min, y_max)
    cz = _edge_biased(z_min, z_max)

    # --- Weighted config table: (weight, label, n_apples_range) ---
    # Higher weight = more likely to be picked.
    # Weights follow how often a layout actually produces close-neighbour
    # contact (apples near enough to require the multi-object grasp handling --
    # see the per-layout comments below for the proximity construction), rather
    # than how visually "hard" a pattern looks. Several of the flat/spread
    # layouts (four_corners, opposite_corners, single_extreme, diagonal,
    # five_spread) rarely produce any close contact at all, so they are
    # weighted low; they stay in the table because they exercise reach and the
    # corners of the spawn volume, which the plain random draw does not cover.
    # Layouts that reliably create close contact (tight_cluster, touching_line,
    # l_shape, center_fill) carry more weight so the special-config draw is
    # worth more, on average, than an equal-probability mix would be.
    weighted_configs = [
        # Weight 3: per-gap spacing (see the horizontal_line branch below) makes
        # this layout produce close-contact scenes reasonably often, but a row
        # is still a row -- it has less shape variety than the cluster layouts,
        # so it does not deserve their higher weight.
        (3, "horizontal_line", (3, 5)),
        (3, "vertical_stack", (3, 5)),
        (5, "tight_cluster", (3, 5)),
        # Horizontal line of touching fruit: a hard layout, since a mid-row pick
        # must approach with live fruit on both sides. It reliably produces
        # close-contact scenes, hence the higher weight (4).
        # Count runs to 5 (the whole red pool); the heading fit below keeps every
        # length inside the volume.
        (4, "touching_line", (3, 6)),
        (1, "opposite_corners", (2, 3)),
        (1, "four_corners", (4, 5)),
        (1, "single_extreme", (1, 2)),  # one apple at an extreme of two axes
        (2, "all_same_side", (3, 5)),
        (1, "five_spread", (5, 6)),
        (1, "diagonal", (3, 6)),
        (4, "l_shape", (4, 6)),
        (1, "depth_gradient", (3, 6)),
        (2, "arc", (4, 6)),
        (1, "top_bottom_split", (3, 5)),
        (1, "triangle", (3, 4)),
        (1, "zigzag", (4, 6)),
        (3, "center_fill", (2, 5)),
    ]

    # Optional override: force one special layout by label, or a comma-separated
    # set of labels (e.g. V2_FORCE_SPECIAL_LABEL=tight_cluster,touching_line for a
    # two-shape battery). A multi-label force draws the listed layouts at equal
    # weight so a battery splits evenly regardless of the production table
    # weights; a single label forces that layout whenever the special draw
    # fires. No effect unless the env var is set and at least one label
    # matches the table.
    _force_label = os.environ.get("V2_FORCE_SPECIAL_LABEL", "").strip()
    if _force_label:
        _wanted = {t.strip() for t in _force_label.split(",") if t.strip()}
        _only = [c for c in weighted_configs if c[1] in _wanted]
        if len(_only) > 1:
            _only = [(1, _lab, _cnt) for _w, _lab, _cnt in _only]
        if _only:
            weighted_configs = _only

    # Weighted random selection
    weights = np.array([w for w, _, _ in weighted_configs], dtype=np.float64)
    weights /= weights.sum()
    idx = int(APPLE_RNG.choice(len(weighted_configs), p=weights))
    _, label, (n_lo, n_hi) = weighted_configs[idx]
    n = int(APPLE_RNG.integers(n_lo, n_hi))
    names = list(apple_names[:n])

    # --- Generate pose_ranges per config ---
    if label == "horizontal_line":
        # A row at one height (one z for the whole row; the shared +-15 mm
        # jitter of `_pt` then gives it the small unevenness a real branch has,
        # without dissolving the row into a vertical fan). Spacing stays wide
        # of contact -- `touching_line` below is the layout for fruit in
        # contact, and the two must stay visually distinguishable.
        # Spacing is sampled per gap, from nearly-touching up to the full
        # available span, so the row's tightness varies episode to episode
        # instead of always being either fully spread or fully packed. This is
        # what exposes the gripper to gaps of one-to-few centimetres, where a
        # finger only just fits between two apples.
        _r_row = max(_apple_spawn_radius(nm) for nm in names)
        _step_min = 2.0 * _r_row + 0.006
        _step_max = max(_step_min, (y_max - y_min - 0.04) / max(n - 1, 1))
        # Per-gap, not one spacing for the row: a uniformly spaced row has one
        # shape however far apart you push it. Drawing each gap separately
        # gives the row an arrangement as well as a scale.
        _steps = [_rand(_step_min, _step_max) for _ in range(max(n - 1, 0))]
        _span = float(sum(_steps))
        _room = (y_max - 0.02) - (y_min + 0.02)
        if _span > _room and _span > 1e-9:
            # Shrink toward the contact step, never below it. Scaling every step
            # down by the same proportion instead would let the smallest step
            # fall under the fruit's own diameter once the total span overflows
            # the available room, causing apples to interpenetrate.
            _steps = [max(_step_min, t * _room / _span) for t in _steps]
            _span = float(sum(_steps))
        _y0 = _rand(y_min + 0.02, max(y_min + 0.02, y_max - 0.02 - _span))
        z_line = _rand(z_min + 0.02, z_max - 0.02)
        _ys = [_y0]
        for t in _steps:
            _ys.append(_ys[-1] + t)
        ranges = [
            # No jitter along the row: the per-gap draw already makes it irregular,
            # and +-15 mm on a step calibrated to near-contact turns it into overlap.
            {"x": _pt(cx), "y": _pt(_ys[i], 0.0), "z": _pt(z_line)}
            for i in range(n)
        ]
    elif label == "vertical_stack":
        # Spread along Z at edge-biased Y position
        # Same reasoning as `horizontal_line`: a stack that always spanned the
        # whole height would have one shape. The vertical step is sampled from
        # nearly-touching upward, and the fruit is taller than wide, so contact
        # here is the vertical semi-axis, not the horizontal one.
        _r_col = max(_apple_spawn_radius(nm) for nm in names)
        _vstep_min = 2.0 * _r_col * APPLE_Z_RATIO + 0.006
        _vstep_max = max(_vstep_min, (z_max - z_min - 0.04) / max(n - 1, 1))
        _vsteps = [_rand(_vstep_min, _vstep_max) for _ in range(max(n - 1, 0))]
        _vspan = float(sum(_vsteps))
        _vroom = (z_max - 0.02) - (z_min + 0.02)
        if _vspan > _vroom and _vspan > 1e-9:
            # Shrink toward the contact step, never below it. Scaling every step
            # down by the same proportion instead would let the smallest step
            # fall under the fruit's own diameter once the total span overflows
            # the available room, causing apples to interpenetrate.
            _vsteps = [max(_vstep_min, t * _vroom / _vspan) for t in _vsteps]
            _vspan = float(sum(_vsteps))
        _z0 = _rand(z_min + 0.02, max(z_min + 0.02, z_max - 0.02 - _vspan))
        _zs = [_z0]
        for t in _vsteps:
            _zs.append(_zs[-1] + t)
        ranges = [
            {"x": _pt(cx), "y": _pt(cy), "z": _pt(_zs[i], 0.0)}
            for i in range(n)
        ]
    elif label == "tight_cluster":
        # Deliberate contact packing. Sampling each apple's position
        # independently in a small box does not reliably produce contact: the
        # fruit is 7-9 cm across, so independent draws either interpenetrate or
        # (once a collision fallback spreads them apart) end up loosely spread
        # instead of packed. Instead place the centres at exactly
        # r_i + r_j + spawn gap (+1 mm cushion so the fallback never fires):
        # triangle for 3, tetrahedron for 4 -- every pair touching, none
        # interpenetrating. Geometry in piper_harvest_lab.cluster_layout.
        radii = [_apple_spawn_radius(nm) for nm in names]
        cluster_gap = float(RANDOM_CONFIG.spawn_min_skin_gap_m) + 0.001
        centers = tight_cluster_centers(radii, cluster_gap, APPLE_RNG,
                                        z_ratio=APPLE_Z_RATIO)
        # Centre -> root before fitting: bounds and written poses are both roots.
        centers = np.asarray(centers, dtype=float).copy()
        centers[:, 2] -= np.array([_apple_root_offset(_n) for _n in names])
        placed = fit_cluster_to_bounds(
            centers, np.array([cx, cy, cz]),
            (bounds["x"], bounds["y"], bounds["z"]),
        )
        ranges = [
            {"x": (float(p[0]), float(p[0])),
             "y": (float(p[1]), float(p[1])),
             "z": (float(p[2]), float(p[2]))}
            for p in placed
        ]
    elif label == "touching_line":
        # Horizontal touching line: colinear centres on a sampled horizontal
        # heading, consecutive pairs at exactly r_i + r_j + spawn gap (+1 mm
        # cushion so the collision fallback never fires); non-consecutive
        # pairs sit a full fruit apart by construction -- a row, not a blob.
        # 3-apple lines fit any heading (incl. end-on/depth-wise); 4-5 apple
        # lines reach ~0.28-0.37 m, longer than the 0.23 m x-span, so their
        # heading is resampled until the line fits, then the whole row is
        # rigidly translated into bounds (never per-point clamped).
        radii = [_apple_spawn_radius(nm) for nm in names]
        line_gap = float(RANDOM_CONFIG.spawn_min_skin_gap_m) + 0.001
        centers = touching_line_centers(
            radii, line_gap, APPLE_RNG,
            max_spans=(x_max - x_min - 0.01, y_max - y_min - 0.01),
            z_ratio=APPLE_Z_RATIO,
        )
        # Centre -> root before fitting: bounds and written poses are both roots.
        centers = np.asarray(centers, dtype=float).copy()
        centers[:, 2] -= np.array([_apple_root_offset(_n) for _n in names])
        placed = fit_cluster_to_bounds(
            centers, np.array([cx, cy, cz]),
            (bounds["x"], bounds["y"], bounds["z"]),
        )
        ranges = [
            {"x": (float(p[0]), float(p[0])),
             "y": (float(p[1]), float(p[1])),
             "z": (float(p[2]), float(p[2]))}
            for p in placed
        ]
    elif label == "opposite_corners":
        # Random pair of diagonally opposite corners
        flip_y = APPLE_RNG.random() < 0.5
        flip_z = APPLE_RNG.random() < 0.5
        c1_y, c2_y = (y_min + 0.02, y_max - 0.02) if flip_y else (y_max - 0.02, y_min + 0.02)
        c1_z, c2_z = (z_min + 0.02, z_max - 0.02) if flip_z else (z_max - 0.02, z_min + 0.02)
        ranges = [
            {"x": _pt(_rand(x_min, x_min + 0.05)), "y": _pt(c1_y), "z": _pt(c1_z)},
            {"x": _pt(_rand(x_max - 0.05, x_max)), "y": _pt(c2_y), "z": _pt(c2_z)},
        ]
    elif label == "four_corners":
        rx = _edge_biased(x_min, x_max)
        ranges = [
            {"x": _pt(rx), "y": _pt(_rand(y_min, y_min + 0.04)), "z": _pt(_rand(z_max - 0.05, z_max))},
            {"x": _pt(rx), "y": _pt(_rand(y_max - 0.04, y_max)), "z": _pt(_rand(z_max - 0.05, z_max))},
            {"x": _pt(rx), "y": _pt(_rand(y_min, y_min + 0.04)), "z": _pt(_rand(z_min, z_min + 0.05))},
            {"x": _pt(rx), "y": _pt(_rand(y_max - 0.04, y_max)), "z": _pt(_rand(z_min, z_min + 0.05))},
        ]
    elif label == "single_extreme":
        # Single apple forced to an extreme in 2 axes (not just 1)
        # Pick which axes are extreme
        extreme_axis = int(APPLE_RNG.integers(0, 3))  # 0=X, 1=Y, 2=Z primary
        second_axis = int(APPLE_RNG.integers(0, 2))    # secondary extreme
        ex = _rand(x_min + 0.02, x_max - 0.02)
        ey = _edge_biased(y_min, y_max)
        ez = _edge_biased(z_min, z_max)
        if extreme_axis == 0:
            ex = x_max - 0.01 if APPLE_RNG.random() < 0.5 else x_min + 0.01
        elif extreme_axis == 1:
            ey = y_max - 0.02 if APPLE_RNG.random() < 0.5 else y_min + 0.02
        else:
            ez = z_max - 0.02 if APPLE_RNG.random() < 0.5 else z_min + 0.02
        # Second axis also extreme
        if second_axis == 0 and extreme_axis != 1:
            ey = y_max - 0.02 if APPLE_RNG.random() < 0.5 else y_min + 0.02
        elif second_axis == 1 and extreme_axis != 2:
            ez = z_max - 0.02 if APPLE_RNG.random() < 0.5 else z_min + 0.02
        ranges = [{"x": _pt(ex), "y": _pt(ey), "z": _pt(ez)}]
    elif label == "all_same_side":
        if APPLE_RNG.random() < 0.5:
            side_lo, side_hi = y_mid + 0.02, y_max
        else:
            side_lo, side_hi = y_min, y_mid - 0.02
        ranges = [
            {"x": _pt(_rand(x_min + 0.02, x_max - 0.02)), "y": _pt(_rand(side_lo, side_hi)), "z": _pt(_rand(z_min + 0.02, z_max - 0.02))}
            for _ in range(n)
        ]
    elif label == "five_spread":
        # Assign each apple to a different octant-like region
        regions = [
            (x_min, x_min + 0.05, y_min, y_min + 0.06, z_min, z_min + 0.08),
            (x_max - 0.05, x_max, y_max - 0.06, y_max, z_max - 0.08, z_max),
            (x_min + 0.02, x_max - 0.02, y_min, y_min + 0.06, z_max - 0.08, z_max),
            (x_min + 0.02, x_max - 0.02, y_max - 0.06, y_max, z_min, z_min + 0.08),
            (x_min + 0.05, x_max - 0.05, y_min + 0.06, y_max - 0.06, z_min + 0.08, z_max - 0.08),
        ]
        ranges = [
            {"x": _pt(_rand(r[0], r[1])), "y": _pt(_rand(r[2], r[3])), "z": _pt(_rand(r[4], r[5]))}
            for r in regions
        ]
    elif label == "diagonal":
        ts = np.linspace(0.0, 1.0, n)
        x0, x1 = (x_min + 0.02, x_max - 0.02) if APPLE_RNG.random() < 0.5 else (x_max - 0.02, x_min + 0.02)
        y0, y1 = (y_min + 0.02, y_max - 0.02) if APPLE_RNG.random() < 0.5 else (y_max - 0.02, y_min + 0.02)
        z0, z1 = (z_min + 0.02, z_max - 0.02) if APPLE_RNG.random() < 0.5 else (z_max - 0.02, z_min + 0.02)
        ranges = [
            {"x": _pt(x0 + (x1 - x0) * float(t)), "y": _pt(y0 + (y1 - y0) * float(t)), "z": _pt(z0 + (z1 - z0) * float(t))}
            for t in ts
        ]
    elif label == "l_shape":
        # Deliberate L, same construction as the cluster and the row. A fixed
        # step size does not work here either: apples are 7-9 cm across, so a
        # step smaller than r_i + r_j makes the two arms interpenetrate by
        # construction. Place the centres at exactly r_i + r_j + spawn gap
        # along each arm instead, so contact is built in and the fallback
        # never fires. Geometry in piper_harvest_lab.cluster_layout.
        radii = [_apple_spawn_radius(nm) for nm in names]
        l_gap = float(RANDOM_CONFIG.spawn_min_skin_gap_m) + 0.001
        centers = l_shape_centers(
            radii, l_gap, APPLE_RNG,
            max_spans=(x_max - x_min - 0.01, y_max - y_min - 0.01),
            z_ratio=APPLE_Z_RATIO,
        )
        # Centre -> root before fitting: bounds and written poses are both roots.
        centers = np.asarray(centers, dtype=float).copy()
        centers[:, 2] -= np.array([_apple_root_offset(_n) for _n in names])
        placed = fit_cluster_to_bounds(
            centers, np.array([cx, cy, cz]),
            (bounds["x"], bounds["y"], bounds["z"]),
        )
        ranges = [
            {"x": (float(p[0]), float(p[0])),
             "y": (float(p[1]), float(p[1])),
             "z": (float(p[2]), float(p[2]))}
            for p in placed
        ]
    elif label == "depth_gradient":
        xs_line = np.linspace(x_min + 0.02, x_max - 0.02, n)
        ranges = [
            {"x": _pt(float(xs_line[i])), "y": _pt(_edge_biased(y_min + 0.02, y_max - 0.02)), "z": _pt(_edge_biased(z_min + 0.02, z_max - 0.02))}
            for i in range(n)
        ]
    elif label == "arc":
        # Arc in YZ plane: allow arc to span near-full volume, clamped later
        angles = np.linspace(0.0, np.pi, n)
        r_y = (y_max - y_min) * _rand(0.30, 0.48)
        r_z = (z_max - z_min) * _rand(0.30, 0.48)
        # Center can be anywhere; clamping will keep apples in bounds
        arc_cy = _edge_biased(y_min + 0.02, y_max - 0.02)
        arc_cz = _edge_biased(z_min + 0.02, z_max - 0.02)
        # Random rotation offset so arcs don't always start from the same angle
        rot_offset = float(APPLE_RNG.uniform(0.0, 2 * np.pi))
        ranges = [
            {"x": _pt(_edge_biased(x_min + 0.02, x_max - 0.02)),
             "y": _pt(arc_cy + r_y * float(np.cos(a + rot_offset))),
             "z": _pt(arc_cz + r_z * float(np.sin(a + rot_offset)))}
            for a in angles
        ]
    elif label == "top_bottom_split":
        n_top = n // 2
        n_bot = n - n_top
        ranges = []
        for _ in range(n_top):
            ranges.append({"x": _pt(_rand(x_min, x_max)), "y": _pt(_edge_biased(y_min, y_max)), "z": _pt(_rand(z_max - 0.08, z_max))})
        for _ in range(n_bot):
            ranges.append({"x": _pt(_rand(x_min, x_max)), "y": _pt(_edge_biased(y_min, y_max)), "z": _pt(_rand(z_min, z_min + 0.08))})
    elif label == "triangle":
        rx = _edge_biased(x_min + 0.02, x_max - 0.02)
        tri_r = min((y_max - y_min), (z_max - z_min)) * _rand(0.25, 0.42)
        tri_cy = _edge_biased(y_min + 0.02, y_max - 0.02)
        tri_cz = _edge_biased(z_min + 0.02, z_max - 0.02)
        rot = float(APPLE_RNG.uniform(0.0, 2 * np.pi))
        ranges = [
            {"x": _pt(rx), "y": _pt(tri_cy + tri_r * float(np.cos(rot + i * 2 * np.pi / 3))), "z": _pt(tri_cz + tri_r * float(np.sin(rot + i * 2 * np.pi / 3)))}
            for i in range(n)
        ]
    elif label == "zigzag":
        zs_line = np.linspace(z_min + 0.03, z_max - 0.03, n)
        ranges = [
            {"x": _pt(_edge_biased(x_min + 0.02, x_max - 0.02)),
             "y": _pt(_rand(y_min + 0.02, y_mid - 0.02) if i % 2 == 0 else _rand(y_mid + 0.02, y_max - 0.02)),
             "z": _pt(float(zs_line[i]))}
            for i in range(n)
        ]
    elif label == "center_fill":
        y_center_lo = y_min + (y_max - y_min) * 0.25
        y_center_hi = y_min + (y_max - y_min) * 0.75
        z_mid_lo = z_min + (z_max - z_min) * 0.25
        z_mid_hi = z_min + (z_max - z_min) * 0.75
        ranges = [
            {"x": _pt(_rand(x_min + 0.02, x_max - 0.02)),
             "y": _pt(_rand(y_center_lo, y_center_hi)),
             "z": _pt(_rand(z_mid_lo, z_mid_hi))}
            for _ in range(n)
        ]
    else:
        # Fallback: random positions
        ranges = [
            {"x": _pt(_rand(x_min + 0.02, x_max - 0.02)), "y": _pt(_rand(y_min + 0.02, y_max - 0.02)), "z": _pt(_rand(z_min + 0.02, z_max - 0.02))}
            for _ in range(n)
        ]

    # Clamp all ranges to stay within bounds
    for r in ranges:
        for axis, (lo, hi) in [("x", bounds["x"]), ("y", bounds["y"]), ("z", bounds["z"])]:
            r[axis] = (
                max(lo + 0.005, min(hi - 0.005, r[axis][0])),
                max(lo + 0.005, min(hi - 0.005, r[axis][1])),
            )

    return names, ranges, label


def reset_apple_stems_d6(
    env,
    env_ids: torch.Tensor,
    apple_names: list[str] = None,
    pose_ranges: list[dict] = None,
    randomize: bool = True,
    force_matte_material: bool = True,
):
    """Reset the apple layout and stem constraints.

    ``force_matte_material`` belongs to the V2 visual profile. Keep it disabled
    for HedgeV1, which uses the authored Apple.usd material. The switch is
    applied before RTX compiles the shader.
    """
    global _d6_constraints, _stem_initialized, _stabilization_frames, _joints_created, _gripper_joint_log_accum_s
    from isaaclab.utils import math as math_utils

    create_physics_materials()
    fix_leaves_visibility()

    # Apple-count randomization
    if randomize and apple_names is None:
        max_apples = RANDOM_CONFIG.num_apples_max
        num_apples = np.random.randint(RANDOM_CONFIG.num_apples_min, max_apples + 1)
        apple_names = [f"apple_{i+1}" for i in range(num_apples)]

        unripe_count = _sample_unripe_count()
        if unripe_count > 0:
            unripe_count = min(unripe_count, len(UNRIPE_APPLE_NAMES))
            apple_names += UNRIPE_APPLE_NAMES[:unripe_count]
    elif apple_names is None:
        apple_names = list(RED_APPLE_NAMES)

    # Generate pose ranges with randomization
    if randomize and pose_ranges is None:
        pose_ranges = []
        for name in apple_names:
            pose_range = {
                "x": (RANDOM_CONFIG.spawn_x_min, RANDOM_CONFIG.spawn_x_max),
                "y": (RANDOM_CONFIG.spawn_y_min, RANDOM_CONFIG.spawn_y_max),
                "z": (RANDOM_CONFIG.spawn_z_min, RANDOM_CONFIG.spawn_z_max),
            }
            if name.startswith("apple_unripe"):
                pose_range = _restrict_unripe_spawn_ranges(pose_range)
            pose_ranges.append(pose_range)
    elif pose_ranges is None:
        default_ranges = [
            {"x": (0.40, 0.46), "y": (-0.05, 0.05), "z": (0.55, 0.63)},
            {"x": (0.43, 0.48), "y": (0.06, 0.14), "z": (0.58, 0.66)},
            {"x": (0.38, 0.44), "y": (-0.14, -0.06), "z": (0.52, 0.60)},
            {"x": (0.42, 0.50), "y": (-0.12, 0.12), "z": (0.54, 0.64)},
        ]
        pose_ranges = default_ranges[: len(apple_names)]


    for c in _d6_constraints:
        if c.joint_prim_path:
            c.remove_joint()
    _d6_constraints.clear()

    # Spawn only the requested apples
    base_pos = env.scene["robot"].data.root_pos_w[0]
    try:
        body_names = list(env.scene["robot"].data.body_names)
        if "base_link" in body_names:
            base_idx = body_names.index("base_link")
            base_pos = env.scene["robot"].data.body_pos_w[0, base_idx]
    except Exception:
        pass
    global _apple_debug_dumped
    red_tex_choice = None
    unripe_tex_choice = None
    red_idx = None
    unripe_idx = None
    red_deck: list = []      # varieties to deal, one per apple
    red_dealt = 0
    if randomize and RANDOM_CONFIG.apple_use_usd_variants:
        if RED_APPLE_TEX_VARIANTS:
            red_idx = int(APPLE_RNG.integers(0, len(RED_APPLE_TEX_VARIANTS)))
            red_tex_choice = RED_APPLE_TEX_VARIANTS[red_idx]
            if RANDOM_CONFIG.apple_texture_per_apple and len(RED_APPLE_TEX_VARIANTS) > 1:
                # Shuffled deck, dealt one variety per apple in the loop below. Off by
                # default: the single draw above then applies to every apple, so an
                # episode shows one variety and the variety changes between episodes.
                red_deck = [RED_APPLE_TEX_VARIANTS[int(i)]
                            for i in APPLE_RNG.permutation(len(RED_APPLE_TEX_VARIANTS))]
        if UNRIPE_APPLE_TEX_VARIANTS:
            unripe_idx = int(APPLE_RNG.integers(0, len(UNRIPE_APPLE_TEX_VARIANTS)))
            unripe_tex_choice = UNRIPE_APPLE_TEX_VARIANTS[unripe_idx]

    if RANDOM_CONFIG.apple_variant_debug and randomize:
        red_count = len([n for n in apple_names if n.startswith("apple_") and "unripe" not in n])
        unripe_count = len([n for n in apple_names if n.startswith("apple_unripe")])
        red_name = os.path.basename(red_tex_choice) if isinstance(red_tex_choice, str) else "default"
        unripe_name = os.path.basename(unripe_tex_choice) if isinstance(unripe_tex_choice, str) else "default"
        print(
            f"[APPLE] reset: red={red_count} unripe={unripe_count} "
            f"red_tex={red_name} (idx={red_idx}) "
            f"unripe_tex={unripe_name} (idx={unripe_idx})"
        )
        print(
            f"[APPLE][DEBUG] red_variants={len(RED_APPLE_TEX_VARIANTS)} unripe_variants={len(UNRIPE_APPLE_TEX_VARIANTS)}"
        )
        if not _apple_debug_dumped:
            _apple_debug_dumped = True
            print(f"[APPLE][DEBUG] assets_path={assets_path}")
            for usd_path in RED_APPLE_USD_VARIANTS:
                print(
                    f"[APPLE][DEBUG] red_usd={usd_path} exists={os.path.exists(usd_path)} "
                    f"tex={_extract_diffuse_texture_path(usd_path)}"
                )
            for usd_path in UNRIPE_APPLE_USD_VARIANTS:
                print(
                    f"[APPLE][DEBUG] unripe_usd={usd_path} exists={os.path.exists(usd_path)} "
                    f"tex={_extract_diffuse_texture_path(usd_path)}"
                )

    spawn_points: list[tuple[str, torch.Tensor]] = []
    for name, pose_range in zip(apple_names, pose_ranges):
        if randomize and name.startswith("apple_unripe"):
            pose_range = _restrict_unripe_spawn_ranges(pose_range)
        ranges = torch.tensor([
            pose_range.get("x", (0.0, 0.0)),
            pose_range.get("y", (0.0, 0.0)),
            pose_range.get("z", (0.0, 0.0)),
        ], device=env.device)
        rand_pos = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (1, 3), device=env.device)
        pos = base_pos + rand_pos[0]

        # Keep close pairs from spawning so near each other that they interpenetrate
        # and preload their stem joints close to the detach threshold. This cannot be
        # patched reliably downstream (in the grasp or detach logic): a physically
        # impossible contact leaves no policy any margin, so enforce a minimum skin
        # gap at the source, at spawn time. Keep only a small positive gap so intended
        # clusters remain visibly tight.
        if randomize and spawn_points:
            # Resample until valid, retaining the closest collision-free draw so clusters stay
            # tight. Every sampled position remains inside the global reachable volume.
            SPAWN_MIN_GAP = float(RANDOM_CONFIG.spawn_min_skin_gap_m)
            def _min_gap_of(_p):
                # Skin gap between spheroids, not spheres. Measure it in the
                # z-squashed space the deliberate layouts are built in, so the
                # two agree: a plain 3-D norm against a scalar radius reads a
                # side-by-side pair as 12 mm apart when it is touching, and a
                # stacked pair as clear when it overlaps.
                _g = 1e9
                _ra = _apple_spawn_radius(name)
                _oa = _apple_root_offset(name)
                for _pn, _pp in spawn_points:
                    # Root -> centre first: these points are root poses and the
                    # root sits a vertical semi-axis below the centre, so on a
                    # pair of different scales a root-to-root distance is off by
                    # the difference of the two offsets.
                    _d = (_p - _pp.to(_p.device)).clone()
                    _d[2] = _d[2] + _oa - _apple_root_offset(_pn)
                    _d[2] = _d[2] / APPLE_Z_RATIO
                    _g = min(_g, float(torch.linalg.norm(_d))
                             - _ra - _apple_spawn_radius(_pn))
                return _g
            _best_pos, _best_gap = pos, _min_gap_of(pos)
            _valid_pos, _valid_gap = None, float("inf")
            _tries = 0
            # Phase 2 (special layouts, whose per-apple boxes are tiny): after 10 draws
            # in the authored box, expand by +-6 cm per axis, inside the global spawn
            # volume.  This is more than one apple radius and gives a touching pair
            # enough room to separate while preserving its local cluster anchor.
            _glo = torch.tensor([RANDOM_CONFIG.spawn_x_min, RANDOM_CONFIG.spawn_y_min,
                                 RANDOM_CONFIG.spawn_z_min], device=env.device)
            _ghi = torch.tensor([RANDOM_CONFIG.spawn_x_max, RANDOM_CONFIG.spawn_y_max,
                                 RANDOM_CONFIG.spawn_z_max], device=env.device)
            _rlo2 = torch.max(ranges[:, 0] - 0.06, _glo)
            _rhi2 = torch.min(ranges[:, 1] + 0.06, _ghi)
            # Do not touch an already-valid authored/random draw.  The search is
            # only a collision fallback, never a mechanism that manufactures a
            # cluster in an otherwise spread scene.
            while _best_gap < SPAWN_MIN_GAP and _tries < 80:
                if _tries < 10:
                    _rp = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (1, 3),
                                                    device=env.device)
                else:
                    _rp = math_utils.sample_uniform(_rlo2, _rhi2, (1, 3),
                                                    device=env.device)
                _cand = base_pos + _rp[0]
                _g = _min_gap_of(_cand)
                if SPAWN_MIN_GAP <= _g < _valid_gap:
                    _valid_pos, _valid_gap = _cand, _g
                    # A 0-3 mm cushion above the requested floor is already the
                    # presentation-friendly "almost touching" result we want.
                    if _g <= SPAWN_MIN_GAP + 0.003:
                        _tries += 1
                        break
                elif _g < SPAWN_MIN_GAP and _g > _best_gap:
                    _best_pos, _best_gap = _cand, _g
                _tries += 1
            if _valid_pos is not None:
                pos, _best_gap = _valid_pos, _valid_gap
            else:
                pos = _best_pos
            if _tries:
                _note = "accepted (touch)" if _best_gap < SPAWN_MIN_GAP else "ok"
                print(f"[SPAWN-SEP] {name}: resample x{_tries} -> gap "
                      f"{_best_gap * 1000:.0f}mm {_note}")

        prim_name = name.replace("apple", "Apple")
        prim_path = f"/World/envs/env_0/{prim_name}"

        if randomize and RANDOM_CONFIG.apple_use_usd_variants:
            if name.startswith("apple_unripe"):
                texture_path = unripe_tex_choice
            elif red_deck:
                texture_path = red_deck[red_dealt % len(red_deck)]
                red_dealt += 1
            else:
                texture_path = red_tex_choice
            if isinstance(texture_path, str) and texture_path:
                _apply_apple_texture(prim_path, texture_path)
            else:
                _clear_apple_texture(prim_path)
            if force_matte_material:
                # Matte-dielectric override, texture kept: flatten the payload's glossy
                # roughness/specular response (metallic is already zero) so the red
                # diffuse shows and responds to the scene lighting. hedge_v2 then
                # re-applies its own glossy profile (_restore_v2_authored_apple_texture).
                _force_apple_matte_dielectric(prim_path)

        if randomize and RANDOM_CONFIG.apple_albedo_variation and not RANDOM_CONFIG.apple_use_usd_variants:
            color = _random_apple_albedo()
            _apply_apple_albedo(prim_path, color)

        constraint = D6StemConstraint(env, name, STEM_CONFIG)
        rand_quat = None
        yaw_deg = None
        if randomize:
            yaw_deg = float(np.random.uniform(-180.0, 180.0))
            # Left-right tilt only: roll about world X tips the stem toward +/-Y
            # (visible sideways lean from the front cam). No forward-back (pitch about Y).
            # The euler helper is q = qx(roll) x qy x qz(yaw) -> yaw (about Z) is applied
            # first so it spins the apple about the stem without moving the tilt direction;
            # the roll (about world X) then tips it cleanly left-right. Grasp reads
            # root_quat_w and aligns perpendicular to the tilted stem axis.
            _tilt_max = float(getattr(RANDOM_CONFIG, "apple_tilt_max_deg", 0.0))
            _tilt_prob = float(getattr(RANDOM_CONFIG, "apple_tilt_prob", 1.0))
            _tilt_min = float(getattr(RANDOM_CONFIG, "apple_tilt_min_deg", 12.0))
            if _tilt_max > 0.0 and np.random.random() < _tilt_prob:
                _sgn = 1.0 if np.random.random() < 0.5 else -1.0
                _roll_deg = _sgn * float(np.random.uniform(min(_tilt_min, _tilt_max), _tilt_max))
            else:
                _roll_deg = 0.0
            rand_quat = _quat_from_euler_xyz_deg(_roll_deg, 0.0, yaw_deg)
        constraint.reset(pos, rand_quat)
        if RANDOM_CONFIG.stem_joint_debug:
            yaw_msg = f"{yaw_deg:.1f}" if yaw_deg is not None else "fixed"
            scale_dbg = _apple_startup_scales.get(f"0:{name}", 1.0)
            print(
                f"[STEM_DEBUG] spawn {name} root={D6StemConstraint._fmt_vec3(pos)} "
                f"scale={scale_dbg:.3f} yaw_deg={yaw_msg}"
            )
        _d6_constraints.append(constraint)
        spawn_points.append((name, pos.detach().clone()))

    # Hide unused apples and disable their leftover joints
    all_apple_names = list(ALL_APPLE_NAMES)
    stage = get_current_stage()
    for name in all_apple_names:
        if name not in apple_names:
            # Move the apple out of the scene
            apple = env.scene[name]
            far_pos = torch.tensor([[100.0, 100.0, -100.0]], device=env.device)
            apple.write_root_pose_to_sim(
                torch.cat([far_pos, torch.tensor([[1, 0, 0, 0]], device=env.device)], dim=-1),
                env_ids=env_ids
            )
            # Disable leftover joint for this apple
            joint_path = f"/World/envs/env_0/stem_joint_{name}"
            joint_prim = stage.GetPrimAtPath(joint_path)
            if joint_prim and joint_prim.IsValid():
                ea = joint_prim.GetAttribute("physics:jointEnabled")
                if ea and ea.IsValid():
                    ea.Set(False)

    _stem_initialized = False
    _stabilization_frames = 0
    _joints_created = False
    _gripper_joint_log_accum_s = 0.0

    _debug_dump_points(spawn_points, "spawn_root")


def update_apple_stems_d6(env) -> torch.Tensor:
    """Drive the per-step stem-constraint state machine; used as an observation term.

    Runs once per env step, in phases, for the apples spawned by the most recent
    reset (see ``reset_apple_stems_d6``, which builds their constraints):

    1. First call after a reset: build a ``D6StemConstraint`` per apple (gravity
       off) if the reset built none, and return.
    2. For ``STABILIZATION_PERIOD`` steps: hold apples still (zero velocity, or at
       their spawn pose until ``JOINT_CREATION_FRAME`` with HOLD_SPAWN_UNTIL_STEM); at
       ``JOINT_CREATION_FRAME`` create the D6 joints and enable gravity, so
       apples sag onto their stems; at the last stabilization step, calibrate
       each joint's detach anchor to the now-settled pose and enable detach
       (see the ``D6StemConstraint`` class docstring for why calibration must
       happen after settling, not before).
    3. Afterwards, every step: update each constraint (checks stem force
       against the detach threshold).

    Returns a ``(1, 1)`` tensor: zero during setup/stabilization, otherwise the
    number of apples that have detached since the last reset.
    """
    global _d6_constraints, _stem_initialized, _stabilization_frames, _joints_created

    STABILIZATION_PERIOD = 30
    JOINT_CREATION_FRAME = 5
    dt = env.step_dt
    _log_gripper_joint_values(env, dt)

    if not _stem_initialized:
        if len(_d6_constraints) == 0:
            for name in ALL_APPLE_NAMES:
                try:
                    constraint = D6StemConstraint(env, name, STEM_CONFIG)
                    pos = env.scene[name].data.root_pos_w[0]
                    constraint.reset(pos)
                    _d6_constraints.append(constraint)
                except Exception as e:
                    print(f"[STEM WARN] {e}")

        if HOLD_SPAWN_UNTIL_STEM:
            for c in _d6_constraints:
                c._hold_at_spawn()
        _stem_initialized = True
        _stabilization_frames = 0
        return torch.zeros((1, 1), device=env.device)

    if _stabilization_frames < STABILIZATION_PERIOD:
        _stabilization_frames += 1
        hold = HOLD_SPAWN_UNTIL_STEM and _stabilization_frames <= JOINT_CREATION_FRAME
        for c in _d6_constraints:
            if hold:
                c._hold_at_spawn()
            else:
                c._zero_velocity()

        if _stabilization_frames == JOINT_CREATION_FRAME and not _joints_created:
            for c in _d6_constraints:
                c.create_joint_deferred()
            _joints_created = True
            _debug_dump_socket_spacing("post_joint_creation_socket")

        if _stabilization_frames == STABILIZATION_PERIOD:
            for c in _d6_constraints:
                c.calibrate_anchor()
                c.enable_detach()
            _debug_dump_socket_spacing("post_anchor_calibration_socket")

        return torch.zeros((1, 1), device=env.device)

    for c in _d6_constraints:
        c.update(dt)

    return torch.tensor([[sum(1 for c in _d6_constraints if not c.attached)]],
                       device=env.device, dtype=torch.float32)


def get_apple_status_d6(env) -> torch.Tensor:
    global _d6_constraints
    if _d6_constraints:
        status_map = {c.apple_name: float(c.attached) for c in _d6_constraints}
        status = [status_map.get(name, 0.0) for name in ALL_APPLE_NAMES]
    else:
        status = [1.0] * len(ALL_APPLE_NAMES)
    return torch.tensor([status], device=env.device, dtype=torch.float32)


def get_apple_stem_forces() -> dict:
    """{apple_name: live vertical stem force (N)} for still-attached apples.
    Consumed by the collector's force-feedback mate-watch (pause the pick when a
    touching neighbour's stem approaches break_force -- draw-independent safety)."""
    global _d6_constraints
    return {c.apple_name: float(getattr(c, "last_fv", 0.0))
            for c in _d6_constraints if getattr(c, "attached", False)}


def get_scene_state(env) -> dict | None:
    """Return the current apple layout as a dict (apple_names + pose_ranges).

    This is the in-memory equivalent of snapshot_scene, used by the replay key
    to re-apply the same layout after an env.reset().
    """
    global _d6_constraints

    if not _d6_constraints:
        return None

    base_pos = env.scene["robot"].data.root_pos_w[0]
    try:
        body_names = list(env.scene["robot"].data.body_names)
        if "base_link" in body_names:
            base_idx = body_names.index("base_link")
            base_pos = env.scene["robot"].data.body_pos_w[0, base_idx]
    except Exception:
        pass

    apple_names = []
    pose_ranges = []
    apple_world_positions = {}
    for c in _d6_constraints:
        pos_w = c.apple.data.root_pos_w[0]
        rel = pos_w - base_pos
        apple_names.append(c.apple_name)
        pose_ranges.append({
            "x": (float(rel[0]), float(rel[0])),
            "y": (float(rel[1]), float(rel[1])),
            "z": (float(rel[2]), float(rel[2])),
        })
        apple_world_positions[c.apple_name] = [
            round(float(pos_w[0]), 5),
            round(float(pos_w[1]), 5),
            round(float(pos_w[2]), 5),
        ]

    return {
        "apple_names": apple_names,
        "pose_ranges": pose_ranges,
        "apple_world_positions": apple_world_positions,
    }


def snapshot_scene(env, save_dir: str) -> str | None:
    """Save the current apple layout (positions) to a JSON file for later replay.

    Returns the path of the saved file, or None on failure.
    """
    global _d6_constraints

    if not _d6_constraints:
        print("[SNAPSHOT] No apple constraints, nothing to save.")
        return None

    # Collect per-apple state
    base_pos = env.scene["robot"].data.root_pos_w[0]
    try:
        body_names = list(env.scene["robot"].data.body_names)
        if "base_link" in body_names:
            base_idx = body_names.index("base_link")
            base_pos = env.scene["robot"].data.body_pos_w[0, base_idx]
    except Exception:
        pass

    apples = []
    for c in _d6_constraints:
        pos_w = c.apple.data.root_pos_w[0]  # world position
        rel = pos_w - base_pos               # relative to robot base
        apples.append({
            "name": c.apple_name,
            "pos_rel": [round(float(rel[0]), 5), round(float(rel[1]), 5), round(float(rel[2]), 5)],
            "attached": c.attached,
        })

    snapshot = {
        "apple_names": [a["name"] for a in apples],
        "pose_ranges": [
            {"x": (a["pos_rel"][0], a["pos_rel"][0]),
             "y": (a["pos_rel"][1], a["pos_rel"][1]),
             "z": (a["pos_rel"][2], a["pos_rel"][2])}
            for a in apples
        ],
        "apples": apples,
    }

    os.makedirs(save_dir, exist_ok=True)
    # Auto-increment filename
    idx = 0
    while True:
        path = os.path.join(save_dir, f"scene_{idx:04d}.json")
        if not os.path.exists(path):
            break
        idx += 1

    try:
        with open(path, "w") as f:
            json.dump(snapshot, f, indent=2)
        print(f"[SNAPSHOT] Scene saved: {path}")
        return path
    except Exception as e:
        print(f"[SNAPSHOT] Error saving scene: {e}")
        return None


# =============================================================================
# MDP CONFIGURATION
# =============================================================================

@configclass
class ActionsCfg:
    joint_positions = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8"],
        scale=1.0,
        preserve_order=True,
        use_default_offset=False,
    )


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        """Joint positions (8 DOF): six arm angles in radians and two finger travels in metres.
        Conversion to 7DOF happens in recorder."""
        joint_pos_obs = ObsTerm(func=joint_pos)
        def __post_init__(self) -> None:
            self.enable_corruption = False

    @configclass
    class VisualCfg(ObsGroup):
        camera_ego = ObsTerm(func=image, params={"sensor_cfg": SceneEntityCfg("camera_ego"), "data_type": "rgb", "normalize": False})
        camera_front = ObsTerm(func=image, params={"sensor_cfg": SceneEntityCfg("camera_front"), "data_type": "rgb", "normalize": False})
        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class StemCfg(ObsGroup):
        detached_count = ObsTerm(func=update_apple_stems_d6)
        apple_status = ObsTerm(func=get_apple_status_d6)
        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class ContactCfg(ObsGroup):
        gripper_contact = ObsTerm(func=get_gripper_contact_force)
        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    visual: VisualCfg = VisualCfg()
    stem: StemCfg = StemCfg()
    contact: ContactCfg = ContactCfg()


@configclass
class EventCfg:
    apple_scales_prestartup = EventTerm(
        func=set_apple_scales_prestartup,
        mode="prestartup",
    )

    # Deep-red apple material applied before the first render (RTX bakes the material at first
    # render, so reset-time edits are ignored). See apply_apple_material_prestartup.
    apple_material_prestartup = EventTerm(
        func=apply_apple_material_prestartup,
        mode="prestartup",
    )

    # The Scout is static (Final_PiperAndScout_v2.usd): no base lock/reset. Only the robot
    # root velocity and the joint state are reset.
    reset_robot_root = EventTerm(
        func=reset_robot_root_state,
        mode="reset",
    )

    reset_apples = EventTerm(
        func=reset_apple_stems_d6,
        mode="reset",
        params={
            "randomize": True,
        },
    )

    reset_lighting = EventTerm(
        func=randomize_lighting,
        mode="reset",
    )

    reset_ground_color = EventTerm(
        func=randomize_ground_plane_color,
        mode="reset",
    )

    camera_poses_startup = EventTerm(
        func=set_camera_poses,
        mode="startup",
    )

    camera_poses_reset = EventTerm(
        func=set_camera_poses,
        mode="reset",
    )


# =============================================================================
# ENVIRONMENT CONFIGURATION
# =============================================================================

@configclass
class ApplePickingEnvCfg(ManagerBasedRLEnvCfg):
    """
    Apple Picking Environment.

    Observations:
    - policy: 8DOF joint positions, USD order (arm in radians, fingers in metres)
    - visual: camera_ego, camera_front RGB images
    - stem: detach status for apples

    Actions: 8DOF sim control (6 arm + 2 gripper fingers)
    """

    scene: ApplePickingSceneCfg = ApplePickingSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    rewards = None
    terminations = None

    def __post_init__(self) -> None:
        # decimation=4 with sim.dt=1/120 → env control rate = 30 Hz.
        # Matches the SmolVLA training data rate (30 fps cameras) so a VLA
        # chunk of H actions covers H/30 s in sim, the same wall-clock duration
        # the policy saw during BC training. Also matches the deploy target:
        # the real Piper rig cannot reliably run a 60 Hz control loop.
        self.decimation = 4
        self.episode_length_s = 60
        self.scene.num_envs = 1

        self.viewer.eye = (0.5, -0.4, 0.55)
        self.viewer.lookat = (0.32, 0.0, 0.45)

        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation

        self.sim.physx.solver_type = 1
        self.sim.physx.num_position_iterations = 16
        self.sim.physx.num_velocity_iterations = 4


# =============================================================================
# NO-RANDOM VARIANT (for debugging)
# =============================================================================

@configclass
class EventCfgNoRandom:
    """Event configuration without randomization - for debugging."""

    apple_scales_prestartup = EventTerm(
        func=set_apple_scales_prestartup,
        mode="prestartup",
    )

    apple_material_prestartup = EventTerm(
        func=apply_apple_material_prestartup,
        mode="prestartup",
    )

    # The Scout is static: no base lock/reset.
    reset_robot_root = EventTerm(
        func=reset_robot_root_state,
        mode="reset",
    )

    reset_apples = EventTerm(
        func=reset_apple_stems_d6,
        mode="reset",
        params={
            "randomize": False,  # No randomization
            "apple_names": ["apple_1", "apple_2", "apple_3"],  # Always 3 apples
            "pose_ranges": [
                # Fixed replay layout, in metres from the robot base link.
                {"x": (0.37, 0.37), "y": (-0.02, -0.02), "z": (0.16, 0.16)},
                {"x": (0.43, 0.43), "y": (0.10, 0.10), "z": (0.24, 0.24)},
                {"x": (0.35, 0.35), "y": (-0.10, -0.10), "z": (0.14, 0.14)},
            ],
        },
    )

    camera_poses_startup = EventTerm(
        func=set_camera_poses,
        mode="startup",
    )

    camera_poses_reset = EventTerm(
        func=set_camera_poses,
        mode="reset",
    )


@configclass
class ApplePickingNoRandomEnvCfg(ApplePickingEnvCfg):
    """Apple Picking without randomization - for debugging."""

    events: EventCfgNoRandom = EventCfgNoRandom()
