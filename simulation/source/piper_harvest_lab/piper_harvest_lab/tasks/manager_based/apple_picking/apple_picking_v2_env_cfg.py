"""
Apple Picking V2 Environment
============================

Variant of Apple Picking with:
- fixed hedge pose at the authored reach limit (no per-reset environment motion);
- up to 5 active red apples with random count;
- V2-only leaf/fruit materials, aimed soft key light and white/saturated-colour backdrops;
- apple spawn volume with fixed bounds relative to the robot base: with the hedge at its
  authored pose (no backward depth) they equal the base config's spawn ranges.
"""

from __future__ import annotations

import math
import os
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from piper_harvest_lab import branch_layout
from piper_harvest_lab.cluster_layout import APPLE_SEMI_AXES_M

from . import apple_picking_env_cfg as base


V2_APPLE_NAMES = [f"apple_{i}" for i in range(1, 6)]
V2_SCENE_APPLE_NAMES = V2_APPLE_NAMES + ["apple_6"] + list(base.UNRIPE_APPLE_NAMES)

V2_ENV_BACKWARD_MAX_M = 0.20
V2_ENV_FIXED_BACKWARD_M = 0.0
V2_APPLE_DEPTH_SHIFT_M = 0.0  # follow the tuned base spawn range directly

V2_SPAWN_X_BASE_MIN = float(base.RANDOM_CONFIG.spawn_x_min)
V2_SPAWN_X_MAX = float(base.RANDOM_CONFIG.spawn_x_max)
V2_SPAWN_Y_BASE_MIN = float(base.RANDOM_CONFIG.spawn_y_min)
V2_SPAWN_Y_BASE_MAX = float(base.RANDOM_CONFIG.spawn_y_max)
V2_SPAWN_Z_MIN = float(base.RANDOM_CONFIG.spawn_z_min)
V2_SPAWN_Z_MAX = float(base.RANDOM_CONFIG.spawn_z_max)

# Generic far pose used to hide apples that are not active in the current episode.
V2_HIDDEN_POS = (100.0, 100.0, -100.0)
V2_HIDDEN_ROT = (1.0, 0.0, 0.0, 0.0)

# V2 apple material. The selected texture remains connected; a calibrated diffuse tint
# produces a natural deep-red body, while low roughness and moderate specular create a compact
# highlight. Metallic remains disabled so the fruit stays dielectric.
V2_APPLE_ROUGHNESS = 0.18
V2_APPLE_SPECULAR = 0.40
V2_APPLE_DIFFUSE_TINT = (1.0, 0.65, 0.40)
V2_APPLE_ALBEDO_BRIGHTNESS = 0.50

# Dedicated V2 albedo: deep-red body with irregular yellow streaks on the crown.
# It is a separate file; the shared apple atlas is not modified. Set to None for the
# payload texture. V1 does not wire the V2 material events or reference this asset.
V2_APPLE_TEXTURE = "usd/hedge_v2/apple_albedo_yellow_crown.png"

# V2 lab/daylight profile: diffuse canopy fill plus a camera-side soft key.
# Overrides are scoped to ``randomize_lighting_v2``; the shared/V1 values stay intact.
_V2_DOME_TEMP_MIN = 6000.0
_V2_DOME_TEMP_MAX = 7500.0
V2_LIGHTING_OVERRIDES: dict[str, float] = {
    "dome_temp_min": _V2_DOME_TEMP_MIN,
    "dome_temp_max": _V2_DOME_TEMP_MAX,
    "dome_intensity_min": 16800.0,
    "dome_intensity_max": 21600.0,
    "sun_intensity_min": 8000.0,
    "sun_intensity_max": 11000.0,
    "stage_light_intensity_min": 50000.0,
    "stage_light_intensity_max": 65000.0,
    "stage_light_radius_min": 0.20,
    "stage_light_radius_max": 0.25,
    "stage_light_pos_x_min": -0.40,
    "stage_light_pos_x_max": -0.10,
    "stage_light_pos_y_min": -0.45,
    "stage_light_pos_y_max": -0.15,
    "stage_light_pos_z_min": 1.10,
    "stage_light_pos_z_max": 1.40,
}
# One light-power multiplier per reset. Most episodes use the daylight range;
# a smaller broad-range share retains dark and very bright conditions.
# Keep it constant throughout the episode, with the same multiplier on all
# three lights so their sampled directions/colour and key-to-fill ratio survive.
V2_LIGHT_EXPOSURE_MIN = -1.0
V2_LIGHT_EXPOSURE_MAX = 2.0
V2_DAYLIGHT_PROB = 0.80
V2_DAYLIGHT_EXPOSURE_MIN = 0.5
V2_DAYLIGHT_EXPOSURE_MAX = 1.5

# Read-only texture assets are shared with V1; these material opinions are
# authored only on the live V2 stage, before RTX compiles the leaf shaders.
V2_LEAF_ALBEDO_SCALE = (0.22, 0.27, 0.18)
V2_LEAF_ROUGHNESS = 0.28
V2_LEAF_SPECULAR_COLOR = (0.028, 0.028, 0.028)
V2_LEAF_CLEARCOAT = 0.04
# A gentle tangent-space bend spreads highlights across the nearly planar
# leaves. This changes shading only, retaining the authored mesh and texture.
V2_LEAF_NORMAL_TEXTURE = "usd/hedge_v2/leaf_smooth_normal.png"

# Satin plastic under V2's brighter scene lighting. These are linear reflectances.
V2_BASKET_DIFFUSE = (0.002, 0.025, 0.014)
V2_BASKET_ROUGHNESS = 0.28
V2_DOME_SPECULAR = 0.10

_env_base_pose: dict[int, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {}
_env_backward_depth_m: dict[int, float] = {}
_env_away_dir_xy: dict[int, tuple[float, float]] = {}
_plane_base_pose: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {}
_last_special_label_v2: dict[int, str | None] = {}


# V2 renderer profile. Reinhard preserves a broad highlight shoulder, GI provides
# geometry-aware fill, and a low flat ambient term prevents crushed shadows. The front camera
# uses a true pinhole; focus distance is retained only as inert configuration for optional DoF.
_V2_TONEMAP_OP = 2
_V2_FILM_ISO = 100.0
_V2_GI_ENABLED = True
_V2_GI_SCALE = 1.5
_V2_AMBIENT_INTENSITY = 0.6
_V2_AMBIENT_COLOR = (0.1086, 0.0995, 0.0795)
_V2_DOF_ENABLED = True
_V2_DOF_FSTOP = 0.0
_V2_DOF_FOCUS_M = 0.70
_V2_FRONT_CAM_SUFFIX = "/piper_camera/front_cam"


def apply_foliage_material_v2(env, env_ids=None):
    """Waxed green leaves, with explicit USD specular-workflow inputs.

    The authored ``specular`` scalar is not a UsdPreviewSurface input. Use
    ``useSpecularWorkflow`` + ``specularColor`` instead, retaining the leaf
    texture connection and avoiding any edits to the shared USD files. A
    V2-only normal map adds smooth highlight variation without displacement.
    """
    stage = base.get_current_stage()
    if stage is None:
        return
    for prim in stage.Traverse():
        if "/Environment/hedge/" not in str(prim.GetPath()):
            continue
        shader = base.UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        diffuse = shader.GetInput("diffuseColor")
        if not diffuse:
            continue
        sources, _ = diffuse.GetConnectedSources()
        for source in sources:
            texture = base.UsdShade.Shader(source.source.GetPrim())
            file_input = texture.GetInput("file")
            if not file_input:
                continue
            value = file_input.Get()
            filename = value.path if isinstance(value, base.Sdf.AssetPath) else str(value or "")
            if not os.path.basename(filename).startswith("hedge_leaf_"):
                continue
            texture.CreateInput("scale", base.Sdf.ValueTypeNames.Float4).Set(
                base.Gf.Vec4f(*V2_LEAF_ALBEDO_SCALE, 1.0)
            )
            shader.CreateInput("useSpecularWorkflow", base.Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", base.Sdf.ValueTypeNames.Color3f).Set(
                base.Gf.Vec3f(*V2_LEAF_SPECULAR_COLOR)
            )
            shader.CreateInput("roughness", base.Sdf.ValueTypeNames.Float).Set(V2_LEAF_ROUGHNESS)
            shader.CreateInput("clearcoat", base.Sdf.ValueTypeNames.Float).Set(V2_LEAF_CLEARCOAT)
            shader.CreateInput("clearcoatRoughness", base.Sdf.ValueTypeNames.Float).Set(0.16)
            uv = texture.GetInput("st")
            uv_sources = uv.GetConnectedSources()[0] if uv else []
            if uv_sources:
                normal = base.UsdShade.Shader.Define(
                    stage, shader.GetPath().GetParentPath().AppendChild("V2LeafNormal")
                )
                normal.CreateIdAttr("UsdUVTexture")
                normal.CreateInput("file", base.Sdf.ValueTypeNames.Asset).Set(
                    base.Sdf.AssetPath(os.path.join(base.assets_path, V2_LEAF_NORMAL_TEXTURE))
                )
                # Normal maps contain linear vectors, not sRGB colours.
                normal.CreateInput("sourceColorSpace", base.Sdf.ValueTypeNames.Token).Set("raw")
                normal.CreateInput("scale", base.Sdf.ValueTypeNames.Float4).Set(
                    base.Gf.Vec4f(2, 2, 2, 1)
                )
                normal.CreateInput("bias", base.Sdf.ValueTypeNames.Float4).Set(
                    base.Gf.Vec4f(-1, -1, -1, 0)
                )
                source_uv = uv_sources[0]
                normal.CreateInput("st", base.Sdf.ValueTypeNames.Float2).ConnectToSource(
                    source_uv.source, source_uv.sourceName, source_uv.sourceType
                )
                normal.CreateOutput("rgb", base.Sdf.ValueTypeNames.Float3)
                shader.CreateInput("normal", base.Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    normal.ConnectableAPI(), "rgb"
                )


def apply_basket_material_v2(env, env_ids=None):
    """Bind private V2 plastic materials, retaining the basket's alpha cutout.

    The authored rim and mesh materials are shared with other robot parts.
    Reference them into V2-only materials and override only those copies;
    the wooden handle, metal support, meshes and collision data stay intact.
    """
    stage = base.get_current_stage()
    if stage is None:
        return
    ids = range(getattr(env.scene, "num_envs", 1)) if env_ids is None else _env_ids_to_list(env_ids)
    for env_id in ids:
        root = f"/World/envs/env_{env_id}"
        scout = f"{root}/Robot/piper_camera/scouAIRLab"
        bucket = f"{scout}/scout_v2/base_link/my_adds/BUCKET"
        count = 0
        for name, source, meshes in (
            ("Rim", "_0129_WhiteSmoke", ("group_0/group_0", "group_0_001/group_0_001")),
            ("Mesh", "__", ("group_1_004/group_1_004",)),
        ):
            source_path = f"{scout}/_materials/{source}"
            if not stage.GetPrimAtPath(source_path).IsValid():
                continue
            path = f"{root}/Looks/V2Basket/{name}"
            material = base.UsdShade.Material.Define(stage, path)
            material.GetPrim().GetReferences().AddInternalReference(source_path)
            shader = base.UsdShade.Shader.Get(stage, f"{path}/Principled_BSDF")
            for key, kind, value in (
                ("diffuseColor", base.Sdf.ValueTypeNames.Color3f, base.Gf.Vec3f(*V2_BASKET_DIFFUSE)),
                ("metallic", base.Sdf.ValueTypeNames.Float, 0.0),
                ("roughness", base.Sdf.ValueTypeNames.Float, V2_BASKET_ROUGHNESS),
                ("useSpecularWorkflow", base.Sdf.ValueTypeNames.Int, 1),
                ("specularColor", base.Sdf.ValueTypeNames.Color3f, base.Gf.Vec3f(0.04)),
                ("clearcoat", base.Sdf.ValueTypeNames.Float, 0.12),
                ("clearcoatRoughness", base.Sdf.ValueTypeNames.Float, 0.20),
            ):
                inp = shader.CreateInput(key, kind)
                inp.DisconnectSource()
                inp.Set(value)
            for relative_path in meshes:
                prim = stage.GetPrimAtPath(f"{bucket}/{relative_path}")
                if prim.IsValid():
                    base.UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
                    count += 1
        print(f"[V2][BASKET] satin plastic on {count} meshes; authored opacity retained")


def randomize_foliage_texture_v2(env, env_ids):
    """Keep the texture bank's variation, then restore the V2 leaf finish."""
    base.randomize_foliage_texture(env, env_ids)
    apply_foliage_material_v2(env, env_ids)


def randomize_backdrop_v2(env, env_ids):
    """White plus saturated patches behind the hedge (v2_backdrop.set_backdrop).

    An explicit V2_PLANE_PATCH_BANK hides those panels and shows the backdrop Plane
    again, textured from that bank by base.randomize_plane_patches. The previous
    emission connection is cleared first: poster textures have no emissive companion,
    and must not inherit trellis sky gaps.
    """
    from piper_harvest_lab.v2_backdrop import set_backdrop

    stage = base.get_current_stage()
    if stage is not None:
        for env_id in _env_ids_to_list(env_ids):
            shader = base.UsdShade.Shader.Get(
                stage, f"/World/envs/env_{env_id}/Looks/NoReflectPlane_Mat/Shader")
            if shader:
                emission = shader.CreateInput("emissiveColor", base.Sdf.ValueTypeNames.Color3f)
                emission.DisconnectSource()
                emission.Set(base.Gf.Vec3f(0.0))
    key = "V2_PLANE_PATCH_BANK"
    explicit = os.environ.get(key, "").strip()
    if explicit:
        if stage is not None:
            for env_id in _env_ids_to_list(env_ids):
                set_backdrop(stage, env_id, seed=None)
        base.randomize_plane_patches(env, env_ids)
        return
    if stage is not None:
        for env_id in _env_ids_to_list(env_ids):
            seed = int(base.np.random.randint(0, 2**31 - 1))
            set_backdrop(stage, env_id, seed=seed)
            print(f"[V2][BACKDROP] white + saturated patches; seed={seed}")


def _apply_front_cam_dof_v2() -> int:
    """Ensure every front-cam prim has explicit ``fStop``/``focusDistance`` attributes,
    driven by ``_V2_DOF_FSTOP``/``_V2_DOF_FOCUS_M``, so the front camera's depth of field
    can be tuned independently of the ego camera (left at its scene-config ``f_stop=0``).

    Per the USD camera schema, ``fStop=0.0`` disables focusing entirely (pinhole camera).
    With ``_V2_DOF_FSTOP`` at 0.0 this leaves the front camera a pinhole too,
    identical to the ego camera in this respect -- it does not itself produce a defocused
    backdrop. Raising ``_V2_DOF_FSTOP`` above 0 is what would actually enable a visible
    depth-of-field blur. Called from _configure_renderer_profile_v2: through
    _configure_renderer_v2, wired only into EventCfgV2, and on hedge_v1 only through the
    collector's opt-in ``--tune v1_renderer_config``.
    """
    stage = base.get_current_stage()
    if stage is None:
        return 0
    n = 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).endswith(_V2_FRONT_CAM_SUFFIX):
            continue
        fs = prim.GetAttribute("fStop")
        if not (fs and fs.IsValid()):
            fs = prim.CreateAttribute("fStop", base.Sdf.ValueTypeNames.Float)
        fs.Set(float(_V2_DOF_FSTOP))
        fd = prim.GetAttribute("focusDistance")
        if not (fd and fd.IsValid()):
            fd = prim.CreateAttribute("focusDistance", base.Sdf.ValueTypeNames.Float)
        fd.Set(float(_V2_DOF_FOCUS_M))
        n += 1
    return n


def _configure_renderer_profile_v2(env, env_ids=None, *, v1_diagnostic=False):
    """Apply the V2 renderer profile (tonemap, film ISO, GI, ambient fill, front-cam DoF).

    The collector also calls it on hedge_v1 for ``--tune v1_renderer_config``, with
    ``v1_diagnostic=True``: that profile sets GI scale and ambient intensity to
    6.0/2.8 instead of the V2 values.
    """
    try:
        import carb
        s = carb.settings.get_settings()
    except Exception:
        print("[V2][RENDER] carb settings unavailable; skipping renderer config")
        return

    def _cur(p):
        try:
            return s.get(p)
        except Exception:
            return "?"

    def _snap():
        return (f"op={_cur('/rtx/post/tonemap/op')} filmIso={_cur('/rtx/post/tonemap/filmIso')} "
                f"GI={_cur('/rtx/indirectDiffuse/enabled')} GIscale={_cur('/rtx/indirectDiffuse/scalingFactor')} "
                f"ambInt={_cur('/rtx/sceneDb/ambientLightIntensity')} "
                f"ambCol={_cur('/rtx/sceneDb/ambientLightColor')} "
                f"dof={_cur('/rtx/post/dof/enabled')} dofOv={_cur('/rtx/post/dof/overrideEnabled')}")

    before = _snap()
    s.set("/rtx/post/tonemap/op", int(_V2_TONEMAP_OP))
    s.set("/rtx/post/tonemap/filmIso", float(_V2_FILM_ISO))
    s.set("/rtx/indirectDiffuse/enabled", bool(_V2_GI_ENABLED))
    s.set("/rtx/indirectDiffuse/scalingFactor", 6.0 if v1_diagnostic else float(_V2_GI_SCALE))
    s.set("/rtx/sceneDb/ambientLightIntensity", 2.8 if v1_diagnostic else float(_V2_AMBIENT_INTENSITY))
    s.set("/rtx/sceneDb/ambientLightColor", [float(c) for c in _V2_AMBIENT_COLOR])
    # Use per-camera physical DoF. Both policy cameras remain sharp at ``f_stop=0``;
    # the V1 configuration does not run this renderer event.
    s.set("/rtx/post/dof/enabled", bool(_V2_DOF_ENABLED))
    s.set("/rtx/post/dof/overrideEnabled", False)
    n_dof = _apply_front_cam_dof_v2()
    print(f"[V2][RENDER] tonal-contrast + DoF RTX config applied "
          f"(front-cam DoF on {n_dof} prim(s): fStop={_V2_DOF_FSTOP}, focus={_V2_DOF_FOCUS_M} m).\n"
          f"  before: {before}\n  after:  {_snap()}")


def _configure_renderer_v2(env, env_ids=None):
    # Isaac EventManager expects the standard two-argument event signature.
    _configure_renderer_profile_v2(env, env_ids)


def _make_red_apple_cfg(index: int, init_pos: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Apple_{index}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{base.assets_path}/usd/apple0.usda",
            scale=(1.0, 1.0, 1.0),
            rigid_props=base.make_apple_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=base.STEM_CONFIG.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
    )


_read_prim_pose = base.read_prim_pose


def _env_ids_to_list(env_ids: torch.Tensor | None) -> list[int]:
    if env_ids is None:
        return [0]
    try:
        return [int(v) for v in env_ids.detach().cpu().tolist()]
    except Exception:
        return [0]


def _get_robot_reference_xy(env, env_id: int) -> tuple[float, float]:
    """Get robot XY reference (prefer base_link position if available)."""
    robot = env.scene["robot"]
    try:
        body_names = list(robot.data.body_names)
        if "base_link" in body_names:
            base_idx = body_names.index("base_link")
            pos = robot.data.body_pos_w[env_id, base_idx]
            return float(pos[0].item()), float(pos[1].item())
    except Exception:
        pass
    pos = robot.data.root_pos_w[env_id]
    return float(pos[0].item()), float(pos[1].item())


def _set_bool_attr(prim, attr_name: str, value: bool):
    attr = prim.GetAttribute(attr_name)
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(attr_name, base.Sdf.ValueTypeNames.Bool)
    attr.Set(bool(value))


def _set_token_attr(prim, attr_name: str, value: str):
    attr = prim.GetAttribute(attr_name)
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(attr_name, base.Sdf.ValueTypeNames.Token)
    attr.Set(value)


def reset_environment_pose_v2(env, env_ids: torch.Tensor):
    """Reset the hedge to a fixed pose aligned with the robot reach."""
    try:
        env_id_list = [int(v) for v in env_ids.detach().cpu().tolist()]
    except Exception:
        env_id_list = [0]

    for env_id in env_id_list:
        prim_path = f"/World/envs/env_{env_id}/Environment"

        if env_id not in _env_base_pose:
            pose = _read_prim_pose(prim_path)
            if pose is None:
                _env_base_pose[env_id] = ((0.55, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
            else:
                _env_base_pose[env_id] = pose
            base_pos, _ = _env_base_pose[env_id]
            rx, ry = _get_robot_reference_xy(env, env_id)
            vx = float(base_pos[0] - rx)
            vy = float(base_pos[1] - ry)
            n = float((vx * vx + vy * vy) ** 0.5)
            if n < 1e-6:
                _env_away_dir_xy[env_id] = (1.0, 0.0)
            else:
                _env_away_dir_xy[env_id] = (vx / n, vy / n)

        base_pos, base_quat = _env_base_pose[env_id]
        dir_x, dir_y = _env_away_dir_xy.get(env_id, (1.0, 0.0))
        backward_depth = float(V2_ENV_FIXED_BACKWARD_M)
        dx = dir_x * backward_depth
        dy = dir_y * backward_depth
        new_pos = (base_pos[0] + dx, base_pos[1] + dy, base_pos[2])
        base._set_prim_pose(prim_path, new_pos, base_quat)
        _env_backward_depth_m[env_id] = backward_depth

        # Move global planes by the same offset so floor alignment stays coherent.
        plane_candidates = [
            "/World/Plane",
            "/World/GroundPlane",
            f"/World/envs/env_{env_id}/Plane",
            f"/World/envs/env_{env_id}/GroundPlane",
        ]
        for plane_path in plane_candidates:
            if "/Environment/" in plane_path:
                continue
            plane_pose = _read_prim_pose(plane_path)
            if plane_pose is None:
                continue
            if plane_path not in _plane_base_pose:
                _plane_base_pose[plane_path] = plane_pose
            plane_base_pos, plane_base_quat = _plane_base_pose[plane_path]
            plane_new_pos = (plane_base_pos[0] + dx, plane_base_pos[1] + dy, plane_base_pos[2])
            base._set_prim_pose(plane_path, plane_new_pos, plane_base_quat)


def _lateral_scale_from_depth(depth_m: float) -> float:
    """Scale laterals from 1.0 to 2.0 proportionally to current backward depth."""
    t = max(0.0, min(1.0, float(depth_m) / float(V2_ENV_BACKWARD_MAX_M)))
    return 1.0 + t


def _get_v2_spawn_bounds(env_id: int) -> dict[str, tuple[float, float]]:
    depth_m = float(_env_backward_depth_m.get(env_id, 0.0))
    y_scale = _lateral_scale_from_depth(depth_m)
    return {
        "x": (
            float(V2_SPAWN_X_BASE_MIN + depth_m + V2_APPLE_DEPTH_SHIFT_M),
            float(V2_SPAWN_X_MAX + depth_m + V2_APPLE_DEPTH_SHIFT_M),
        ),
        "y": (
            float(V2_SPAWN_Y_BASE_MIN * y_scale),
            float(V2_SPAWN_Y_BASE_MAX * y_scale),
        ),
        "z": (V2_SPAWN_Z_MIN, V2_SPAWN_Z_MAX),
    }


def _hide_scene_apples_v2(env, env_ids: torch.Tensor, active_names: set[str]):
    num_envs = len(_env_ids_to_list(env_ids))
    far_pos = torch.tensor([V2_HIDDEN_POS], device=env.device, dtype=torch.float32).repeat(num_envs, 1)
    far_quat = torch.tensor([V2_HIDDEN_ROT], device=env.device, dtype=torch.float32).repeat(num_envs, 1)
    far_pose = torch.cat([far_pos, far_quat], dim=-1)

    for name in V2_SCENE_APPLE_NAMES:
        if name in active_names:
            continue
        try:
            apple = env.scene[name]
        except KeyError:
            # Scene variants with fewer apple slots (e.g. hedge_v1 has 5,
            # not the V2 set of 6) simply don't have this entity to hide.
            continue
        apple.write_root_pose_to_sim(far_pose, env_ids=env_ids)


# ---- Special configurations for coverage diversity ----
# Probability that any given reset uses a special config instead of pure random.
V2_SPECIAL_CONFIG_PROB = 0.40

def _sample_special_config(bounds: dict) -> tuple[list[str], list[dict], str] | None:
    """Delegate to the shared sampler in the base config so V2 can draw the same
    special layouts (clusters, lines, stacks) as the other hedge variants.
    The V2-specific input is only the apple-name pool; probability gating stays
    here in :func:`reset_apples_v2` under ``V2_SPECIAL_CONFIG_PROB``.
    """
    return base.sample_special_config(bounds, V2_APPLE_NAMES)


def _sample_v2_active_apple_names() -> list[str]:
    import os
    _w = os.environ.get("V2_NUM_RED_WEIGHTS")   # bias num_red over [1..5], e.g. "0,0,0.1,0.3,0.6"
    if _w:
        _wts = [float(x) for x in _w.split(",")]
        _wts = [x / sum(_wts) for x in _wts]
        num_red_apples = int(base.APPLE_RNG.choice(list(range(1, len(V2_APPLE_NAMES) + 1)), p=_wts))
    else:
        num_red_apples = int(base.APPLE_RNG.integers(1, len(V2_APPLE_NAMES) + 1))
    active_names = list(V2_APPLE_NAMES[:num_red_apples])

    unripe_count = int(base._sample_unripe_count())
    if unripe_count > 0:
        active_names.extend(list(base.UNRIPE_APPLE_NAMES[: min(unripe_count, len(base.UNRIPE_APPLE_NAMES))]))

    return active_names


def _apply_v2_apple_albedo_params(prim_path: str, tint: tuple[float, float, float],
                                  brightness: float) -> bool:
    """Set OmniPBR albedo-group colour params on the apple (V2), not a texture-pixel edit.

    The authored Apple.usd texture image is untouched; these shader inputs just re-map how it is lit:
      - ``inputs:diffuse_tint`` (Color3f): a colour multiplier over the textured albedo (OmniPBR's
        "Color Tint", which multiplies the bound texture). Deepens the pale payload
        apple toward the real vivid red.
      - ``inputs:albedo_brightness`` (Float): scales the diffuse albedo only, so the bright top of
        the fruit deepens toward red without darkening the leaves/background.
    Walks the OmniPBR apple shader(s) under ``prim_path`` (and the two known fallback shader paths),
    creating each attribute as needed. Returns True if any shader was updated.
    """
    stage = base.get_current_stage()
    if stage is None:
        return False
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    col = base.Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2]))
    updated = [False]

    def _set(shader_prim) -> None:
        # Only touch OmniPBR apple shaders (they carry a diffuse_texture / metallic input).
        if not (shader_prim.GetAttribute("inputs:diffuse_texture").IsValid()
                or shader_prim.GetAttribute("inputs:metallic_texture_influence").IsValid()):
            return
        a = shader_prim.GetAttribute("inputs:diffuse_tint")
        if not (a and a.IsValid()):
            try:
                a = shader_prim.CreateAttribute("inputs:diffuse_tint", base.Sdf.ValueTypeNames.Color3f)
            except Exception:
                a = None
        if a and a.IsValid():
            try:
                a.Set(col)
                updated[0] = True
            except Exception:
                pass
        b = shader_prim.GetAttribute("inputs:albedo_brightness")
        if not (b and b.IsValid()):
            try:
                b = shader_prim.CreateAttribute("inputs:albedo_brightness", base.Sdf.ValueTypeNames.Float)
            except Exception:
                b = None
        if b and b.IsValid():
            try:
                b.Set(float(brightness))
                updated[0] = True
            except Exception:
                pass

    for p in base.Usd.PrimRange(prim):
        _set(p)
    for sp in (f"{prim_path}/Looks/Apple_Mat/Shader",
               f"{prim_path}/Apple/Looks/Apple_Mat/Shader"):
        shader_prim = stage.GetPrimAtPath(sp)
        if shader_prim and shader_prim.IsValid():
            _set(shader_prim)
    return updated[0]


def _restore_v2_authored_apple_texture(env, env_ids: torch.Tensor):
    """Restore V2's selected texture after shared reset-time texture sampling.

    The shared reset draws from RED_APPLE_TEX_VARIANTS. Reapply V2_APPLE_TEXTURE
    before the first RTX bake, then restore its dielectric finish without
    replacing the texture with a solid colour. None instead clears the override
    and exposes the payload's authored texture. The shared roughness/specular
    settings are restored in finally, leaving base/V1 defaults untouched.
    """
    if not base.RANDOM_CONFIG.apple_matte_dielectric:
        return
    try:
        env_id_list = [int(v) for v in env_ids.detach().cpu().tolist()]
    except Exception:
        env_id_list = [0]

    cfg = base.RANDOM_CONFIG
    saved = {"apple_roughness": cfg.apple_roughness, "apple_specular": cfg.apple_specular}
    cfg.apple_roughness = V2_APPLE_ROUGHNESS
    cfg.apple_specular = V2_APPLE_SPECULAR
    try:
        for env_id in env_id_list:
            for name in base.ALL_APPLE_NAMES:
                prim_name = name.replace("apple", "Apple")
                prim_path = f"/World/envs/env_{env_id}/{prim_name}"
                if V2_APPLE_TEXTURE:
                    base._apply_apple_texture(prim_path, V2_APPLE_TEXTURE)
                else:
                    base._clear_apple_texture(prim_path)
                base._force_apple_matte_dielectric(prim_path, solid_color=None)
                _apply_v2_apple_albedo_params(prim_path, V2_APPLE_DIFFUSE_TINT,
                                              V2_APPLE_ALBEDO_BRIGHTNESS)
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)


def _apply_light_exposure_v2(stage, exposure: float):
    """Set absolute USD light exposure; repeated resets never compound it."""
    for path in ("/World/SunLight", "/World/DomeLight", "/World/StageLight"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            prim.CreateAttribute("inputs:exposure", base.Sdf.ValueTypeNames.Float).Set(float(exposure))


def _sample_light_exposure_v2(rng):
    """80% daylight, 20% broad DR, using one draw to preserve downstream RNG."""
    draw = float(rng.uniform(0.0, 1.0))
    if draw < V2_DAYLIGHT_PROB:
        fraction = draw / V2_DAYLIGHT_PROB
        return V2_DAYLIGHT_EXPOSURE_MIN + fraction * (
            V2_DAYLIGHT_EXPOSURE_MAX - V2_DAYLIGHT_EXPOSURE_MIN)
    fraction = (draw - V2_DAYLIGHT_PROB) / (1.0 - V2_DAYLIGHT_PROB)
    return V2_LIGHT_EXPOSURE_MIN + fraction * (V2_LIGHT_EXPOSURE_MAX - V2_LIGHT_EXPOSURE_MIN)


def randomize_lighting_v2(env, env_ids: torch.Tensor):
    """Shared ``randomize_lighting`` under the V2 (sim2real) light ranges.

    Mirrors ``randomize_lighting_v1``: temporarily overrides only the fields in
    :data:`V2_LIGHTING_OVERRIDES` on the module-level ``RANDOM_CONFIG`` singleton, runs the shared
    randomiser, then restores them in ``finally``, so the shared function's behaviour for any other
    env (base / hedge_v1) is untouched, and runtime mutations other scripts apply to the same
    singleton keep working (read live inside the call). The stage light is aimed
    at the fruit volume after sampling, while the dome supplies mostly diffuse fill.
    An absolute light exposure is drawn once per reset, from dark to strong light.
    """
    cfg = base.RANDOM_CONFIG
    saved = {k: getattr(cfg, k) for k in V2_LIGHTING_OVERRIDES}
    for k, v in V2_LIGHTING_OVERRIDES.items():
        setattr(cfg, k, v)
    try:
        base.randomize_lighting(env, env_ids)
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)
    # The textureless dome is diffuse canopy fill, not a giant white softbox
    # reflected across half of every apple. Sun/stage retain local highlights.
    stage = base.get_current_stage()
    if stage is not None:
        exposure = _sample_light_exposure_v2(base.np.random)
        _apply_light_exposure_v2(stage, exposure)
        print(f"[V2][LIGHT] exposure={exposure:+.3f} stops; power={2.0 ** exposure:.3f}x")
        dome = stage.GetPrimAtPath("/World/DomeLight")
        if dome.IsValid():
            dome.CreateAttribute("inputs:specular", base.Sdf.ValueTypeNames.Float).Set(V2_DOME_SPECULAR)
        # Aim the soft key at the fruit volume; arbitrary disk orientations can
        # point away from the hedge and leave the fruit with only dome fill.
        key_pose = base.read_prim_pose("/World/StageLight")
        if key_pose is not None:
            pos, _ = key_pose
            direction = base.Gf.Vec3d(0.52, 0.0, 0.70) - base.Gf.Vec3d(*pos)
            rotation = base.Gf.Rotation(base.Gf.Vec3d(0.0, 0.0, -1.0), direction)
            quat = rotation.GetQuat()
            base._set_prim_pose("/World/StageLight", pos,
                               (quat.GetReal(), *quat.GetImaginary()))


def reset_apples_v2(env, env_ids: torch.Tensor):
    """Spawn a random subset of red apples inside the V2 volume (or a special layout).

    Unripe apples would be added from base.UNRIPE_APPLE_NAMES, which is empty.
    """
    env_id_list = _env_ids_to_list(env_ids)
    env_id = env_id_list[0] if len(env_id_list) > 0 else 0

    bounds = _get_v2_spawn_bounds(env_id)

    special_label = None
    if float(base.APPLE_RNG.uniform(0.0, 1.0)) < float(os.environ.get("V2_SPECIAL_CONFIG_PROB", V2_SPECIAL_CONFIG_PROB)):
        active_names, pose_ranges, special_label = _sample_special_config(bounds)
        print(f"[SPECIAL] (layout: {special_label})")
    else:
        active_names = _sample_v2_active_apple_names()
        pose_ranges = [
            {
                "x": bounds["x"],
                "y": bounds["y"],
                "z": bounds["z"],
            }
            for _ in active_names
        ]

    park_branches_v2(env, env_ids)

    base.reset_apple_stems_d6(
        env,
        env_ids,
        apple_names=active_names,
        pose_ranges=pose_ranges,
        randomize=True,
    )
    _last_special_label_v2[env_id] = special_label
    active_after_reset = {constraint.apple_name for constraint in base._d6_constraints}
    _hide_scene_apples_v2(env, env_ids, active_after_reset)

    # The shared reset samples its own texture bank (RED_APPLE_TEX_VARIANTS). Reapply V2's
    # selected atlas after that draw, before the first RTX render compiles the material.
    _restore_v2_authored_apple_texture(env, env_ids)

    # Branch heights: the last draw of the reset, so the apple layout of a given
    # (seed, episode) stays bit for bit the one of a run without branches
    # -- the collector reseeds APPLE_RNG at every episode.
    if v2_branches_enabled():
        draw_branch_heights_v2(sorted(active_after_reset))


def get_apple_status_d6_v2(env, names=None) -> torch.Tensor:
    """1 per attached fruit of ``names`` (term param; default V2_APPLE_NAMES), 0 once detached."""
    names = V2_APPLE_NAMES if names is None else names
    if base._d6_constraints:
        status_map = {c.apple_name: float(c.attached) for c in base._d6_constraints}
        status = [status_map.get(name, 0.0) for name in names]
    else:
        status = [1.0] * len(names)
    return torch.tensor([status], device=env.device, dtype=torch.float32)


def apply_apple_material_glossy_prestartup_v2(env, env_ids: torch.Tensor | None):
    """Apply the V2 glossy dielectric profile and its selected apple texture.

    ``solid_color=None`` preserves the selected albedo while roughness, specular
    and metallic inputs are configured. Shared settings are restored in
    ``finally``. RTX compiles the material at first render, so this runs at
    prestartup.
    """
    if not base.RANDOM_CONFIG.apple_material_prestartup:
        return
    if env_ids is None:
        env_id_list = list(range(env.scene.num_envs))
    else:
        try:
            env_id_list = env_ids.cpu().tolist()
        except Exception:
            env_id_list = [0]

    cfg = base.RANDOM_CONFIG
    saved = {"apple_roughness": cfg.apple_roughness, "apple_specular": cfg.apple_specular}
    cfg.apple_roughness = V2_APPLE_ROUGHNESS
    cfg.apple_specular = V2_APPLE_SPECULAR
    n = 0
    try:
        for env_id in env_id_list:
            for name in base.ALL_APPLE_NAMES:
                prim_name = name.replace("apple", "Apple")
                prim_path = f"/World/envs/env_{env_id}/{prim_name}"
                # Bind the V2 atlas, or expose the payload texture when disabled.
                # solid_color=None preserves the resulting texture connection.
                if V2_APPLE_TEXTURE:
                    base._apply_apple_texture(prim_path, V2_APPLE_TEXTURE)
                else:
                    base._clear_apple_texture(prim_path)
                if base._force_apple_matte_dielectric(prim_path, solid_color=None):
                    n += 1
                # Apply the V2 tint/brightness on the live shader, not on source pixels.
                _apply_v2_apple_albedo_params(prim_path, V2_APPLE_DIFFUSE_TINT,
                                              V2_APPLE_ALBEDO_BRIGHTNESS)
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)
    print(f"[APPLE][V2] prestartup material: glossy textured dielectric on {n} apple prim(s) "
          f"(roughness={V2_APPLE_ROUGHNESS}, specular={V2_APPLE_SPECULAR}, metallic=0; "
          f"texture={V2_APPLE_TEXTURE or 'payload-authored'})")


# ---------------------------------------------------------------------------
# Branch above each apple (hedge_v2 only)
# ---------------------------------------------------------------------------
# Each eligible apple receives a nearly horizontal cylinder extending into
# the hedge. Collision geometry must agree in both processes: a kinematic
# PhysX collider here and a cuRobo cuboid from _build_branch_obstacles in
# scripts/collect/collector_episode.py. The branch disappears only when its
# own apple detaches, using the shared D6StemConstraint.attached signal.
# Geometry and clearance rules live in piper_harvest_lab.branch_layout.
# The collector sets V2_HEDGE_BRANCH from --tune hedge_branch.

#: One branch slot for each possible red apple.
V2_BRANCH_NAMES = [f"branch_{i}" for i in range(1, len(V2_APPLE_NAMES) + 1)]

#: Set to 0 to omit both branch prims and planner obstacles.
V2_BRANCH_ENV_VAR = "V2_HEDGE_BRANCH"

# Derive asset dimensions from immutable dataclass defaults, not the singleton
# modified by runtime tuning. The radius is fixed at spawn;
# _check_branch_assumptions_v2 reports incompatible runtime values.
_V2_BRANCH_REF_CFG = base.RandomizationConfig()

V2_BRANCH_RADIUS_M = branch_layout.branch_radius_m(
    socket_extra_up_m=_V2_BRANCH_REF_CFG.stem_socket_extra_up_m,
    apple_scale_max=_V2_BRANCH_REF_CFG.apple_scale_max,
    skin_gap_m=_V2_BRANCH_REF_CFG.spawn_min_skin_gap_m,
)
V2_BRANCH_RADIUS_MAX_M = branch_layout.branch_radius_max_m(
    socket_extra_up_m=_V2_BRANCH_REF_CFG.stem_socket_extra_up_m,
    apple_scale_max=_V2_BRANCH_REF_CFG.apple_scale_max,
    skin_gap_m=_V2_BRANCH_REF_CFG.spawn_min_skin_gap_m,
)
# The visible end extends toward the robot, 3 cm beyond the apple socket; the length grows
# by the same amount, so the far end stays at branch_layout's depth in the hedge. A 5 cm
# overhang can overlap the palm's conservative collision geometry during a grasp.
V2_BRANCH_FRONT_OVERHANG_M = 0.03
V2_BRANCH_LENGTH_M = V2_BRANCH_FRONT_OVERHANG_M + branch_layout.branch_length_m(
    spawn_x_min=_V2_BRANCH_REF_CFG.spawn_x_min,
    spawn_x_max=_V2_BRANCH_REF_CFG.spawn_x_max,
)
# Branch height above the settled stem, 3-5 cm: branch_layout's default 1-3 cm range
# raised by 2 cm. The radius derivation above keeps branch_layout's default height_min_m,
# so the radius does not depend on this range.
V2_BRANCH_HEIGHT_MIN_M = 0.03
V2_BRANCH_HEIGHT_MAX_M = 0.05

# Linear-space mean of assets/usd/textures/branch_brown_v0.jpg (800x1200,
# converted from sRGB), matching the existing foliage branches.
V2_BRANCH_COLOR = (0.0931, 0.0575, 0.0425)

# Parking spot for the switched-off branches: out of the scene like the inactive
# apples, but offset from one another by more than their own length, so two
# parked colliders never overlap.
_V2_BRANCH_PARK_STEP_M = 2.0 * V2_BRANCH_LENGTH_M

# State for env_0 (the only one the scene uses: the whole pipeline writes
# /World/envs/env_0/...).
_branch_plans_v2: dict[str, branch_layout.BranchPlan] = {}   # apple name -> plan
_branch_rejected_v2: list[tuple[str, str]] = []              # (apple name, reason)
_branch_heights_v2: dict[str, float] = {}                    # apple name -> drawn height
_branch_shown_v2: set[str] = set()                           # apple names with a visible branch
_branch_placed_v2 = [False]
# Identity of the D6 constraints the branches were placed for: if reset_apple_stems_d6
# creates new ones (an env reset, but also a curated scene re-applied by hand by
# eval or by a replay), the branches must be placed again even if nobody called
# park_branches_v2. Compare the objects, not the names: two episodes in a row
# can have the same apples.
_branch_epoch_v2: list = [()]
_branch_hedge_aabb_v2: list = [None]
_branch_warned_v2: set[str] = set()


def v2_branches_enabled() -> bool:
    """The knob: on by default, off with V2_HEDGE_BRANCH=0."""
    return str(os.environ.get(V2_BRANCH_ENV_VAR, "1")).strip().lower() not in (
        "0", "false", "no", "off", "")


def _make_branch_cfg(index: int) -> RigidObjectCfg:
    """One branch slot: USD cylinder, kinematic body with collision enabled.

    Kinematic and not static because the branch has to be relocated every
    episode: a kinematic actor is made to be teleported
    (``write_root_pose_to_sim``), a static collider is not.  Mass and gravity
    are irrelevant on a kinematic body and stay at their defaults.

    The cylinder's axis is its local +X, so the orientation to write is just
    the yaw that brings +X onto the direction toward the hedge.
    """
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Branch_{index}",
        spawn=sim_utils.CylinderCfg(
            radius=V2_BRANCH_RADIUS_M,
            height=V2_BRANCH_LENGTH_M,
            axis="X",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=V2_BRANCH_COLOR,
                metallic=0.0,
                roughness=0.85,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(V2_HIDDEN_POS[0] + index * _V2_BRANCH_PARK_STEP_M, V2_HIDDEN_POS[1], V2_HIDDEN_POS[2]),
            rot=V2_HIDDEN_ROT,
        ),
    )


def _branch_index_of(apple_name: str) -> int:
    """apple_3 -> 3.  One branch per apple, index for index."""
    return int(str(apple_name).rsplit("_", 1)[-1])


def _branch_prim_path(index: int) -> str:
    return f"/World/envs/env_0/Branch_{index}"


def _branch_park_pos(index: int) -> tuple[float, float, float]:
    return (V2_HIDDEN_POS[0] + index * _V2_BRANCH_PARK_STEP_M, V2_HIDDEN_POS[1], V2_HIDDEN_POS[2])


def _check_branch_assumptions_v2() -> None:
    """Warn if the live configuration is no longer the one the radius comes from.

    The branch radius is frozen inside the asset at spawn.  If a --tune changes
    the maximum apple scale, the socket lift or the skin gap, the geometric cap
    moves and that radius might no longer sit under it: better to say so than
    to find out from an apple that detaches on its own.
    """
    live = base.RANDOM_CONFIG
    for field, ref in (("apple_scale_max", _V2_BRANCH_REF_CFG.apple_scale_max),
                       ("stem_socket_extra_up_m", _V2_BRANCH_REF_CFG.stem_socket_extra_up_m),
                       ("spawn_min_skin_gap_m", _V2_BRANCH_REF_CFG.spawn_min_skin_gap_m),
                       ("spawn_x_min", _V2_BRANCH_REF_CFG.spawn_x_min),
                       ("spawn_x_max", _V2_BRANCH_REF_CFG.spawn_x_max)):
        now = float(getattr(live, field))
        if abs(now - float(ref)) > 1e-9 and field not in _branch_warned_v2:
            _branch_warned_v2.add(field)
            print(f"[BRANCH][WARN] {field}={now} != {ref}, the value the radius "
                  f"({V2_BRANCH_RADIUS_M * 1000:.1f} mm, cap "
                  f"{V2_BRANCH_RADIUS_MAX_M * 1000:.1f} mm) and length "
                  f"({V2_BRANCH_LENGTH_M * 1000:.0f} mm) derive from: the derivation does not hold.")


def _hedge_aabb_v2():
    """Hedge volume in world coordinates, from the bbox of the ``Environment/hedge`` prim.

    The v2 hedge sits at a fixed pose (reset_environment_pose_v2 with
    backward_depth 0), so the volume is computed once only: the bbox of that
    mesh is expensive, and recomputing it every episode would serve no purpose.
    """
    if _branch_hedge_aabb_v2[0] is not None:
        return _branch_hedge_aabb_v2[0]
    stage = base.get_current_stage()
    if stage is None:
        return None
    prim = stage.GetPrimAtPath("/World/envs/env_0/Environment/hedge")
    if not prim.IsValid():
        return None
    cache = base.UsdGeom.BBoxCache(base.Usd.TimeCode.Default(),
                                   [base.UsdGeom.Tokens.default_, base.UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    mn, mx = rng.GetMin(), rng.GetMax()
    aabb = ((float(mn[0]), float(mn[1]), float(mn[2])), (float(mx[0]), float(mx[1]), float(mx[2])))
    _branch_hedge_aabb_v2[0] = aabb
    print(f"[BRANCH] hedge volume: x[{aabb[0][0]:.3f},{aabb[1][0]:.3f}] "
          f"y[{aabb[0][1]:.3f},{aabb[1][1]:.3f}] z[{aabb[0][2]:.3f},{aabb[1][2]:.3f}]")
    return aabb


def _quat_apply_wxyz(quat, vec):
    """Rotate ``vec`` by the quaternion (w,x,y,z).  Torch tensors, 3 components."""
    qw, qxyz = quat[0], quat[1:4]
    t = 2.0 * torch.cross(qxyz, vec, dim=-1)
    return vec + qw * t + torch.cross(qxyz, t, dim=-1)


def _apple_solids_and_sockets_v2(env):
    """Ellipsoids and stems of the active apples, right now, in world coordinates.

    The centre of the fruit sits one vertical semi-axis above the rigid body's
    root (``_apple_pivot_to_centre``) along the stem axis, not along +z: with
    apple_tilt on, the apple is tilted and the two do not coincide.  The stem
    comes from the same function the D6 joint uses, so the branch and the apple
    talk about the same point.
    """
    solids, sockets = [], {}
    for c in base._d6_constraints:
        nm = c.apple_name
        scale = float(base._apple_spawn_scale(nm))
        semi = tuple(float(a) * scale for a in APPLE_SEMI_AXES_M)
        data = env.scene[nm].data
        root = data.root_pos_w[0]
        quat = data.root_quat_w[0]
        up = _quat_apply_wxyz(quat, torch.tensor([0.0, 0.0, semi[2]], device=root.device,
                                                 dtype=root.dtype))
        centre = tuple(float(root[i] + up[i]) for i in range(3))
        solids.append(branch_layout.AppleSolid(nm, centre, semi))
        got = c._get_socket_world_and_local()
        if got is not None:
            sockets[nm] = tuple(float(v) for v in got[0].detach().cpu().numpy())
    return solids, sockets


def _write_branch_pose_v2(env, index: int, pos, yaw_quat) -> None:
    obj = env.scene[f"branch_{index}"]
    pose = torch.tensor([[float(pos[0]), float(pos[1]), float(pos[2]),
                          float(yaw_quat[0]), float(yaw_quat[1]),
                          float(yaw_quat[2]), float(yaw_quat[3])]],
                        device=env.device, dtype=torch.float32)
    obj.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device, dtype=torch.int64))


def _set_branch_visible_v2(index: int, visible: bool) -> None:
    stage = base.get_current_stage()
    if stage is None:
        return
    prim = stage.GetPrimAtPath(_branch_prim_path(index))
    if not prim.IsValid():
        return
    img = base.UsdGeom.Imageable(prim)
    if not img:
        return
    if visible:
        img.MakeVisible()
    else:
        img.MakeInvisible()


def _hide_branch_v2(env, apple_name: str) -> None:
    """Switch a branch off: invisible and parked out of the scene.

    Both are needed: invisibility takes it out of the cameras, the parking
    takes it out of PhysX (visibility does not disable the collider).
    """
    index = _branch_index_of(apple_name)
    _set_branch_visible_v2(index, False)
    try:
        _write_branch_pose_v2(env, index, _branch_park_pos(index), V2_HIDDEN_ROT)
    except Exception as exc:
        print(f"[BRANCH][WARN] park {apple_name}: {type(exc).__name__}: {exc}")
    _branch_shown_v2.discard(apple_name)


def park_branches_v2(env, env_ids=None) -> None:
    """All branches out of the scene: called at every reset, before the settle."""
    if not v2_branches_enabled():
        return
    _branch_plans_v2.clear()
    _branch_rejected_v2.clear()
    _branch_shown_v2.clear()
    _branch_placed_v2[0] = False
    _branch_epoch_v2[0] = ()
    for name in V2_APPLE_NAMES:
        try:
            _hide_branch_v2(env, name)
        except Exception as exc:
            print(f"[BRANCH][WARN] reset {name}: {type(exc).__name__}: {exc}")


def draw_branch_heights_v2(active_names) -> dict[str, float]:
    """Draw each branch height 3-5 cm above the settled stem.

    It draws from the scene's generator (``base.APPLE_RNG``), not from one of
    its own, so at equal seed the heights reproduce.  The draw sits at the end
    of the reset, after every other draw: the collector reseeds APPLE_RNG at
    every episode (``default_rng(seed + ep)``), so the apple layout of a given
    (seed, episode) stays identical to the one of a run without branches.
    """
    _branch_heights_v2.clear()
    _fill_branch_heights_v2(active_names)
    return dict(_branch_heights_v2)


def _fill_branch_heights_v2(names) -> None:
    """Draw the height for the apples that do not have one yet.

    Needed by the curated scenes (eval, replay from JSON, scene_picker): there
    the env reset draws its own apples, but then the caller replaces the layout
    with ``reset_apple_stems_d6(..., randomize=False)`` and the names may not
    match.  Without this, a curated apple would stay without a branch for the
    sole reason that the random reset had not drawn it.
    """
    for name in names:
        if name not in _branch_heights_v2:
            _branch_heights_v2[name] = float(base.APPLE_RNG.uniform(
                V2_BRANCH_HEIGHT_MIN_M, V2_BRANCH_HEIGHT_MAX_M))


def _branch_start_sockets_v2(sockets, away):
    """Extend toward the robot while leaving socket height and far tips fixed."""
    norm = math.hypot(*away)
    if norm <= 1e-9:
        raise ValueError("V2 branch direction is degenerate")
    return {name: (point[0] - V2_BRANCH_FRONT_OVERHANG_M * away[0] / norm,
                   point[1] - V2_BRANCH_FRONT_OVERHANG_M * away[1] / norm,
                   point[2]) for name, point in sockets.items()}


def _place_branches_v2(env) -> None:
    """Place the branches once the apples have settled.

    Place branches when the D6 joint recalibrates its anchor. Apples first
    drop by a few centimetres before they settle, so a branch placed at reset
    would sit too high above the settled stem.
    """
    _check_branch_assumptions_v2()
    solids, sockets = _apple_solids_and_sockets_v2(env)
    _fill_branch_heights_v2(sorted(s.name for s in solids))
    away = _env_away_dir_xy.get(0, (1.0, 0.0))
    # Shift only the starting XY point; adding the same amount to the cylinder
    # length keeps its far end fixed. The clearance test sees the full extended
    # segment, as do PhysX and the exported planner obstacle.
    sockets = _branch_start_sockets_v2(sockets, away)
    plans, rejected = branch_layout.plan_branches(
        sockets, solids, _branch_heights_v2, away,
        radius_m=V2_BRANCH_RADIUS_M,
        length_m=V2_BRANCH_LENGTH_M,
        skin_gap_m=float(base.RANDOM_CONFIG.spawn_min_skin_gap_m),
        hedge_aabb=_hedge_aabb_v2(),
    )
    yaw = math.atan2(float(away[1]), float(away[0]))
    quat = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
    _branch_plans_v2.clear()
    _branch_rejected_v2.clear()
    _branch_rejected_v2.extend(rejected)
    for plan in plans:
        index = _branch_index_of(plan.apple_name)
        try:
            _write_branch_pose_v2(env, index, plan.centre, quat)
            _set_branch_visible_v2(index, True)
        except Exception as exc:
            print(f"[BRANCH][WARN] pose {plan.apple_name}: {type(exc).__name__}: {exc}")
            continue
        _branch_plans_v2[plan.apple_name] = plan
        _branch_shown_v2.add(plan.apple_name)
    _branch_placed_v2[0] = True
    quote = ", ".join(f"{n}={_branch_plans_v2[n].height_above_socket_m * 1000:.0f}mm"
                      for n in sorted(_branch_plans_v2))
    print(f"[BRANCH] {len(_branch_plans_v2)}/{len(solids)} branches "
          f"(radius {V2_BRANCH_RADIUS_M * 1000:.1f} mm, length {V2_BRANCH_LENGTH_M * 1000:.0f} mm)"
          + (f" heights: {quote}" if quote else ""))
    for name, why in _branch_rejected_v2:
        print(f"[BRANCH] no branch for {name}: {why}")


def _tick_branches_v2(env) -> None:
    """Once per step: place at the right moment, then switch off whoever detaches."""
    constraints = base._d6_constraints
    if not constraints:
        return
    epoch = tuple(id(c) for c in constraints)
    if _branch_placed_v2[0] and epoch != _branch_epoch_v2[0]:
        # Layout replaced without going through the env reset (curated scenes).
        park_branches_v2(env)
        return
    if not _branch_placed_v2[0]:
        if all(getattr(c, "anchor_calibrated", False) for c in constraints):
            _place_branches_v2(env)
            _branch_epoch_v2[0] = epoch
        return
    for name in list(_branch_shown_v2):
        still = any(c.apple_name == name and c.attached for c in constraints)
        if not still:
            _hide_branch_v2(env, name)
            print(f"[BRANCH] {name} detached: its branch disappears")


def update_apple_stems_d6_v2(env) -> torch.Tensor:
    """Like the shared ``update_apple_stems_d6``, plus the branch life cycle.

    The branch leans on the same detach signal the collector reads
    (``D6StemConstraint.attached``), so it disappears when its own apple
    detaches and not when any apple whatsoever detaches.  The return value is
    the shared function's one, untouched.
    """
    out = base.update_apple_stems_d6(env)
    if v2_branches_enabled():
        try:
            _tick_branches_v2(env)
        except Exception as exc:
            print(f"[BRANCH][WARN] update: {type(exc).__name__}: {exc}")
    return out


def branch_obstacle_dims() -> list[float]:
    """Sides of the box circumscribing a branch, the same for every slot.

    cuRobo fixes the dimensions at the first load and afterwards can only move
    or disable a slot, so the dimensions must be the same for the whole run --
    including for a slot that at load time is switched off.  Radius and length
    are constant and the direction toward the hedge does not change within a
    run, so the box is a single one.
    """
    away = _env_away_dir_xy.get(0, (1.0, 0.0))
    probe = branch_layout.plan_branch("probe", (0.0, 0.0, 0.0), away, 0.0,
                                      radius_m=V2_BRANCH_RADIUS_M,
                                      length_m=V2_BRANCH_LENGTH_M)
    return [float(2.0 * h) for h in probe.half_extents()]


def get_branch_obstacles_world() -> list[dict]:
    """The branches as axis-aligned boxes, for the planner.

    One entry per slot and always the same five, with fixed names and
    dimensions: ``enabled`` says whether that branch exists right now (it is
    not there yet, there was no room, or its apple has detached).  ``pos`` is
    the centre in world coordinates -- the conversion to the robot frame is
    done by the caller, the only one that knows where the robot is.
    """
    dims = branch_obstacle_dims()
    out = []
    for name in V2_APPLE_NAMES:
        index = _branch_index_of(name)
        plan = _branch_plans_v2.get(name) if name in _branch_shown_v2 else None
        out.append({
            "name": f"obs_branch_{index}",
            "apple": name,
            "enabled": plan is not None,
            "pos": [float(v) for v in (plan.centre if plan is not None
                                       else _branch_park_pos(index))],
            "dims": dims,
        })
    return out


@configclass
class ApplePickingV2SceneCfg(base.ApplePickingSceneCfg):
    apple_5 = _make_red_apple_cfg(5, base.APPLE_HIDDEN_INIT_POS)
    apple_6 = _make_red_apple_cfg(6, base.APPLE_HIDDEN_INIT_POS)

    # One branch slot per red apple. They spawn parked out of the scene; every reset
    # parks and hides them, and once the apples have settled (_place_branches_v2) they
    # move onto the apples that have room above. With V2_HEDGE_BRANCH=0 __post_init__
    # drops the slots.
    branch_1 = _make_branch_cfg(1)
    branch_2 = _make_branch_cfg(2)
    branch_3 = _make_branch_cfg(3)
    branch_4 = _make_branch_cfg(4)
    branch_5 = _make_branch_cfg(5)

    def __post_init__(self) -> None:
        # Knob off -> the slots disappear from the scene, they do not stay
        # parked: InteractiveScene skips the None entries, so with
        # V2_HEDGE_BRANCH=0 the scene has no branch prims, not even five
        # extra kinematic actors in the PhysX world.
        if not v2_branches_enabled():
            for name in V2_BRANCH_NAMES:
                setattr(self, name, None)


@configclass
class StemV2Cfg(ObsGroup):
    detached_count = ObsTerm(func=update_apple_stems_d6_v2)
    apple_status = ObsTerm(func=get_apple_status_d6_v2)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class ObservationsV2Cfg(base.ObservationsCfg):
    stem: StemV2Cfg = StemV2Cfg()


@configclass
class EventCfgV2:
    basket_material_prestartup = EventTerm(
        func=apply_basket_material_v2,
        mode="prestartup",
    )

    foliage_material_prestartup = EventTerm(
        func=apply_foliage_material_v2,
        mode="prestartup",
    )

    apple_scales_prestartup = EventTerm(
        func=base.set_apple_scales_prestartup,
        mode="prestartup",
    )

    # Glossy textured apple material before the first render (RTX bakes MDL at first render, so
    # reset-time edits are ignored). Sim2real: the real apples are glossy + keep their albedo, so
    # V2 uses its own prestartup fn instead of the base solid-crimson matte one.
    apple_material_prestartup = EventTerm(
        func=apply_apple_material_glossy_prestartup_v2,
        mode="prestartup",
    )

    reset_robot_root = EventTerm(
        func=base.reset_robot_root_state,
        mode="reset",
    )

    reset_environment = EventTerm(
        func=reset_environment_pose_v2,
        mode="reset",
    )

    reset_apples = EventTerm(
        func=reset_apples_v2,
        mode="reset",
    )

    reset_lighting = EventTerm(
        func=randomize_lighting_v2,
        mode="reset",
    )

    reset_ground_color = EventTerm(
        func=base.randomize_ground_plane_color,
        mode="reset",
    )

    reset_plane_patches = EventTerm(
        func=randomize_backdrop_v2,
        mode="reset",
    )

    reset_foliage_texture = EventTerm(
        func=randomize_foliage_texture_v2,
        mode="reset",
    )

    # Event terms run in declaration order. Re-assert the V2 fruit material last so the
    # shared foliage event cannot replace its texture, tint or gloss parameters.
    reset_apple_material = EventTerm(
        func=_restore_v2_authored_apple_texture,
        mode="reset",
    )

    camera_poses_startup = EventTerm(
        func=base.set_camera_poses,
        mode="startup",
    )

    plane_forward_startup = EventTerm(
        func=base.move_plane_forward,
        mode="startup",
    )

    # Apply the V2-only Reinhard, GI, ambient-fill and exposure profile.
    configure_renderer = EventTerm(
        func=_configure_renderer_v2,
        mode="startup",
    )

    camera_poses_reset = EventTerm(
        func=base.set_camera_poses,
        mode="reset",
    )


@configclass
class ApplePickingV2EnvCfg(base.ApplePickingEnvCfg):
    # Normalized gripper 100 means 35 mm travel per finger (70 mm combined),
    # matching the piper_full 70 mm profile. V1 keeps the authored 50 mm bounds.
    gripper_normalization_open_m: float = 0.035
    scene: ApplePickingV2SceneCfg = ApplePickingV2SceneCfg()
    observations: ObservationsV2Cfg = ObservationsV2Cfg()
    events: EventCfgV2 = EventCfgV2()
