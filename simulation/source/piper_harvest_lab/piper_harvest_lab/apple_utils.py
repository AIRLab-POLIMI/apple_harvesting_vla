"""
Apple tracking and bucket detection utilities for evaluation.

Tracks apple detachment state and checks whether detached apples
have landed inside the bucket volume.

These functions depend on the Isaac Lab runtime (USD stage, base_cfg
module with _d6_constraints). Import them only when Isaac Lab is available.
"""

import numpy as np

# Bucket prim path in the USD stage
BUCKET_PRIM_PATH = "/World/envs/env_0/Robot/piper_camera/scouAIRLab/scout_v2/base_link/my_adds/BUCKET"

BUCKET_INNER_BOUNDS_FALLBACK = {
    "x": (0.482, 0.728),
    "y": (0.132, 0.388),
    "z": (0.008, 0.17),
}

BUCKET_INNER_MARGIN_M = {
    "x": 0.008,
    "y": 0.008,
    "z_bottom": 0.0,   # Bound at the mesh floor so resting apples remain inside.
    "z_top": 0.020,
}

DEBUG_BUCKET_VOLUME_PATH = (
    "/World/envs/env_0/Robot/piper_camera/scouAIRLab/scout_v2/"
    "base_link/my_adds/BUCKET/__debug_inner_volume"
)
DEBUG_BUCKET_VOLUME_MARKERS_PATH = (
    "/World/envs/env_0/Robot/piper_camera/scouAIRLab/scout_v2/"
    "base_link/my_adds/BUCKET/__debug_inner_volume_markers"
)
DEBUG_BUCKET_MARKER_TOP_OFFSET_M = 0.035
DEBUG_BUCKET_MARKER_THICKNESS_M = 0.010

_bucket_inner_bounds_local_cache: dict[str, tuple[float, float]] | None = None

# Outward extension (metres per side) of the bucket containment AABB. 0.0 = the exact
# derived interior. A positive value grows the box outward on x/y (both directions) and
# raises the z top, so the containment volume spills past the bucket walls to catch
# apples that land on / just outside the rim.
# Both the debug cube and get_apples_in_bucket read the derived (overflowed) bounds via
# _derive_bucket_inner_bounds_local, so they always grow together.
_bucket_overflow_m: float = 0.0


def reset_bucket_cache():
    """Reset the cached bucket bounds (call on env reset if geometry changes)."""
    global _bucket_inner_bounds_local_cache
    _bucket_inner_bounds_local_cache = None


def set_bucket_overflow(overflow_m: float):
    """Set the outward extension (metres/side) of the bucket containment AABB and
    invalidate the cached bounds so the change is picked up on the next derive. Clamped
    to >= 0 (outward only). Affects the debug cube and the containment test identically."""
    global _bucket_overflow_m
    ov = max(0.0, float(overflow_m))
    if ov != _bucket_overflow_m:
        _bucket_overflow_m = ov
        reset_bucket_cache()


def get_attached_names(base_cfg) -> list[str]:
    """Get names of apples that are still attached."""
    return [c.apple_name for c in base_cfg._d6_constraints if c.attached]


def get_detached_names(base_cfg) -> list[str]:
    """Get names of apples that have been detached."""
    return [c.apple_name for c in base_cfg._d6_constraints if not c.attached]


def _finalize_bucket_bounds(bounds: dict) -> dict:
    """Apply the outward overflow (if any) to the base bounds, cache the result, and
    return it. Every return path of _derive_bucket_inner_bounds_local goes through here,
    so the cache always holds the overflowed bounds -> the debug cube and the containment
    test (both read the cache) share exactly the same (overflowed) volume."""
    global _bucket_inner_bounds_local_cache
    ov = float(_bucket_overflow_m)
    if ov != 0.0:
        x_lo, x_hi = bounds["x"]
        y_lo, y_hi = bounds["y"]
        z_lo, z_hi = bounds["z"]
        bounds = {
            "x": (x_lo - ov, x_hi + ov),   # grow x outward on both sides
            "y": (y_lo - ov, y_hi + ov),   # grow y outward on both sides
            "z": (z_lo, z_hi + ov),        # raise the top only (keep the mesh floor)
        }
        print(
            f"[APPLE] bucket_overflow={ov * 1000:.0f}mm -> containment bounds "
            f"x={bounds['x']} y={bounds['y']} z={bounds['z']}"
        )
    _bucket_inner_bounds_local_cache = bounds
    return bounds


def _derive_bucket_inner_bounds_local(base_cfg) -> dict[str, tuple[float, float]]:
    """Approximate the bucket cavity in the bucket's local frame. All return paths route
    through _finalize_bucket_bounds, which applies the overflow and writes the cache."""
    from pxr import UsdGeom, Usd

    if _bucket_inner_bounds_local_cache is not None:
        return _bucket_inner_bounds_local_cache

    stage = base_cfg.get_current_stage()
    if stage is None:
        return _finalize_bucket_bounds(dict(BUCKET_INNER_BOUNDS_FALLBACK))

    bucket_prim = stage.GetPrimAtPath(BUCKET_PRIM_PATH)
    if not bucket_prim.IsValid():
        return _finalize_bucket_bounds(dict(BUCKET_INNER_BOUNDS_FALLBACK))

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_to_bucket = xform_cache.GetLocalToWorldTransform(bucket_prim).GetInverse()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])

    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    mesh_count = 0
    for prim in Usd.PrimRange(bucket_prim):
        if prim.GetTypeName() != "Mesh":
            continue
        mesh_count += 1
        aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        for i in range(8):
            corner_local = world_to_bucket.Transform(aligned.GetCorner(i))
            mins[0] = min(mins[0], float(corner_local[0]))
            mins[1] = min(mins[1], float(corner_local[1]))
            mins[2] = min(mins[2], float(corner_local[2]))
            maxs[0] = max(maxs[0], float(corner_local[0]))
            maxs[1] = max(maxs[1], float(corner_local[1]))
            maxs[2] = max(maxs[2], float(corner_local[2]))

    if mesh_count == 0 or not np.isfinite(mins + maxs).all():
        return _finalize_bucket_bounds(dict(BUCKET_INNER_BOUNDS_FALLBACK))

    derived = {
        "x": (
            mins[0] + BUCKET_INNER_MARGIN_M["x"],
            maxs[0] - BUCKET_INNER_MARGIN_M["x"],
        ),
        "y": (
            mins[1] + BUCKET_INNER_MARGIN_M["y"],
            maxs[1] - BUCKET_INNER_MARGIN_M["y"],
        ),
        "z": (
            mins[2] + BUCKET_INNER_MARGIN_M["z_bottom"],
            maxs[2] - BUCKET_INNER_MARGIN_M["z_top"],
        ),
    }

    if (
        derived["x"][0] >= derived["x"][1]
        or derived["y"][0] >= derived["y"][1]
        or derived["z"][0] >= derived["z"][1]
    ):
        return _finalize_bucket_bounds(dict(BUCKET_INNER_BOUNDS_FALLBACK))

    print(
        f"[APPLE] Derived bucket inner bounds "
        f"x={derived['x']} y={derived['y']} z={derived['z']}"
    )
    return _finalize_bucket_bounds(derived)


def get_apples_in_bucket(base_cfg, detached_only: bool = True) -> dict[str, dict]:
    """Return apples whose centers are currently inside the bucket cavity."""
    from pxr import UsdGeom, Gf, Usd

    stage = base_cfg.get_current_stage()
    if stage is None:
        return {}

    bucket_prim = stage.GetPrimAtPath(BUCKET_PRIM_PATH)
    if not bucket_prim.IsValid():
        return {}

    bounds = _derive_bucket_inner_bounds_local(base_cfg)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_to_bucket = xform_cache.GetLocalToWorldTransform(bucket_prim).GetInverse()

    inside: dict[str, dict] = {}
    for constraint in base_cfg._d6_constraints:
        if detached_only and constraint.attached:
            continue
        pos_w = constraint.apple.data.root_pos_w[0]
        local_pos = world_to_bucket.Transform(
            Gf.Vec3d(float(pos_w[0].item()), float(pos_w[1].item()), float(pos_w[2].item()))
        )
        local_xyz = (
            float(local_pos[0]),
            float(local_pos[1]),
            float(local_pos[2]),
        )
        if (
            bounds["x"][0] <= local_xyz[0] <= bounds["x"][1]
            and bounds["y"][0] <= local_xyz[1] <= bounds["y"][1]
            and bounds["z"][0] <= local_xyz[2] <= bounds["z"][1]
        ):
            inside[constraint.apple_name] = {
                "attached": bool(constraint.attached),
                "local_pos": local_xyz,
            }
    return inside


def point_in_bucket_cavity_xy(base_cfg, pos_world, margin: float = 0.02) -> bool:
    """True if a world point falls inside the bucket cavity footprint (x/y only,
    shrunk by `margin` per side so the rim ring reads as outside). Used by the
    collector to tell a benign pile touch (TCP over the cavity) from a real rim
    hook when the basket-descend wrist guard trips."""
    from pxr import UsdGeom, Gf, Usd

    stage = base_cfg.get_current_stage()
    if stage is None:
        return False
    bucket_prim = stage.GetPrimAtPath(BUCKET_PRIM_PATH)
    if not bucket_prim.IsValid():
        return False
    bounds = _derive_bucket_inner_bounds_local(base_cfg)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_to_bucket = xform_cache.GetLocalToWorldTransform(bucket_prim).GetInverse()
    lp = world_to_bucket.Transform(
        Gf.Vec3d(float(pos_world[0]), float(pos_world[1]), float(pos_world[2])))
    return (bounds["x"][0] + margin <= float(lp[0]) <= bounds["x"][1] - margin
            and bounds["y"][0] + margin <= float(lp[1]) <= bounds["y"][1] - margin)


def ensure_debug_bucket_volume_cube(base_cfg):
    """Spawn / refresh a translucent debug cube that visualizes the inner bounds."""
    from pxr import UsdGeom, Gf

    stage = base_cfg.get_current_stage()
    if stage is None:
        return
    bucket_prim = stage.GetPrimAtPath(BUCKET_PRIM_PATH)
    if not bucket_prim.IsValid():
        print("[APPLE] WARNING: BUCKET prim not found, cannot visualize inner volume")
        return

    bounds = _derive_bucket_inner_bounds_local(base_cfg)
    cx = 0.5 * (bounds["x"][0] + bounds["x"][1])
    cy = 0.5 * (bounds["y"][0] + bounds["y"][1])
    cz = 0.5 * (bounds["z"][0] + bounds["z"][1])
    sx = 0.5 * (bounds["x"][1] - bounds["x"][0])
    sy = 0.5 * (bounds["y"][1] - bounds["y"][0])
    sz = 0.5 * (bounds["z"][1] - bounds["z"][0])

    def _upsert_debug_box(
        prim_path: str,
        *,
        translate: tuple[float, float, float],
        scale: tuple[float, float, float],
        color: tuple[float, float, float],
        opacity: float,
    ):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            geom = UsdGeom.Cube.Define(stage, prim_path)
            geom.CreateSizeAttr(2.0)
            # Display only. purpose=default so it renders in the scene cameras (the front
            # cam sees it vs the basket walls); not 'guide'/'proxy' (those hide from RTX).
            # No UsdPhysics.CollisionAPI / RigidBodyAPI is ever applied -> PhysX never
            # registers it as a collider, so the cube cannot touch the arm or the apples.
            geom.CreatePurposeAttr(UsdGeom.Tokens.default_)
        else:
            geom = UsdGeom.Cube(prim)

        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        geom.CreateDisplayOpacityAttr([float(opacity)])

        xform = UsdGeom.Xformable(geom)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
        xform.AddScaleOp().Set(Gf.Vec3f(*scale))
        return geom

    _upsert_debug_box(
        DEBUG_BUCKET_VOLUME_PATH,
        translate=(cx, cy, cz),
        scale=(sx, sy, sz),
        color=(1.0, 0.1, 0.9),
        opacity=0.20,
    )

    UsdGeom.Xform.Define(stage, DEBUG_BUCKET_VOLUME_MARKERS_PATH)
    x_lo, x_hi = bounds["x"]
    y_lo, y_hi = bounds["y"]
    z_lo, z_hi = bounds["z"]
    top_z = z_hi + DEBUG_BUCKET_MARKER_TOP_OFFSET_M
    half_t = 0.5 * DEBUG_BUCKET_MARKER_THICKNESS_M
    post_cz = 0.5 * (z_lo + top_z)
    post_half_z = 0.5 * (top_z - z_lo)

    marker_specs = [
        ("top_x_min", ((cx, y_lo, top_z), (sx, half_t, half_t))),
        ("top_x_max", ((cx, y_hi, top_z), (sx, half_t, half_t))),
        ("top_y_min", ((x_lo, cy, top_z), (half_t, sy, half_t))),
        ("top_y_max", ((x_hi, cy, top_z), (half_t, sy, half_t))),
        ("post_ll", ((x_lo, y_lo, post_cz), (half_t, half_t, post_half_z))),
        ("post_lh", ((x_lo, y_hi, post_cz), (half_t, half_t, post_half_z))),
        ("post_hl", ((x_hi, y_lo, post_cz), (half_t, half_t, post_half_z))),
        ("post_hh", ((x_hi, y_hi, post_cz), (half_t, half_t, post_half_z))),
    ]
    for name, (translate, scale) in marker_specs:
        _upsert_debug_box(
            f"{DEBUG_BUCKET_VOLUME_MARKERS_PATH}/{name}",
            translate=translate,
            scale=scale,
            color=(1.0, 0.45, 0.0),
            opacity=1.0,
        )

    print(
        f"[APPLE] Bucket inner-volume debug cube: "
        f"center=({cx:.3f},{cy:.3f},{cz:.3f}) "
        f"half_extents=({sx:.3f},{sy:.3f},{sz:.3f})"
    )
