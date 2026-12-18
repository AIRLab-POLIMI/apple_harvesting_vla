"""Shared front-camera presets used by recording/eval scripts.

``resolve_front_camera_spec`` / ``apply_front_camera_preset`` let
``record_dataset`` and ``eval_policy`` retarget the on-robot ``front_cam`` to a
named viewpoint at runtime. ``None`` keeps the task-default front camera; a named
preset overrides its pose + lens on the USD stage.
"""

from __future__ import annotations


# Preset table: name -> camera spec (local pose relative to the front-cam parent,
# lens intrinsics, and a human description). "scout_base_right" applies the
# right-side base_cam viewpoint to front_cam; its pose is recomputed from the live
# stage transforms in _scout_base_right_spec, with these values as the fallback.
AUX_CAMERA_PRESETS = {
    "scout_base_right": {
        "description": "Right-side base_cam pose reused on front_cam.",
        "source_parent_path": "/World/envs/env_0/Robot/piper_camera/scouAIRLab/scout_v2/base_link",
        "source_camera_path": "/World/envs/env_0/Robot/piper_camera/scouAIRLab/scout_v2/base_link/base_cam",
        "source_local_pos": (-1.1, -12.4, 36.4),
        "source_local_quat_wxyz": (0.69636, 0.69636, 0.12279, 0.12279),
        "pos_parent": (-0.13136995146671054, -0.30882582287505433, 0.22312858244583184),
        "quat_wxyz": (0.579227, 0.579233, -0.405579, -0.405574),
        "focal_length": 18.0,
        "horizontal_aperture": 25.0,
    }
}


def _default_front_camera_spec(base_cfg_module) -> dict[str, object]:
    return {
        "pos_parent": tuple(float(v) for v in base_cfg_module.FRONT_CAM_POS),
        "quat_wxyz": tuple(float(v) for v in base_cfg_module.FRONT_CAM_QUAT),
        "focal_length": float(base_cfg_module.FRONT_CAM_FOCAL_LENGTH),
        "horizontal_aperture": float(base_cfg_module.FRONT_CAM_HORIZONTAL_APERTURE),
        "description": "task-default front camera",
    }


def _quatf_from_wxyz(base_cfg_module, values: tuple[float, float, float, float]) -> object:
    w, x, y, z = [float(v) for v in values]
    return base_cfg_module.Gf.Quatf(w, base_cfg_module.Gf.Vec3f(x, y, z))


def _ensure_scout_base_camera(base_cfg_module, preset: dict[str, object]) -> bool:
    stage = base_cfg_module.get_current_stage()
    if stage is None:
        return False

    parent_path = str(preset["source_parent_path"])
    camera_path = str(preset["source_camera_path"])
    parent_prim = stage.GetPrimAtPath(parent_path)
    if not parent_prim.IsValid():
        return False

    prim = stage.GetPrimAtPath(camera_path)
    if not prim.IsValid():
        cam = base_cfg_module.UsdGeom.Camera.Define(stage, camera_path)
        cam.CreateClippingRangeAttr().Set(base_cfg_module.Gf.Vec2f(0.01, 100.0))
    else:
        cam = base_cfg_module.UsdGeom.Camera(prim)
        if not cam:
            return False

    cam.GetFocalLengthAttr().Set(float(preset["focal_length"]))
    cam.GetHorizontalApertureAttr().Set(float(preset["horizontal_aperture"]))

    xformable = base_cfg_module.UsdGeom.Xformable(cam.GetPrim())
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(base_cfg_module.Gf.Vec3d(*[float(v) for v in preset["source_local_pos"]]))
    xformable.AddOrientOp().Set(
        _quatf_from_wxyz(base_cfg_module, tuple(float(v) for v in preset["source_local_quat_wxyz"]))
    )
    return True


def _scout_base_right_spec(base_cfg_module) -> dict[str, object]:
    preset = dict(AUX_CAMERA_PRESETS["scout_base_right"])
    if not _ensure_scout_base_camera(base_cfg_module, preset):
        return preset

    stage = base_cfg_module.get_current_stage()
    if stage is None or not hasattr(base_cfg_module.UsdGeom, "XformCache"):
        return preset

    front_cam_parent_path = "/World/envs/env_0/Robot/piper_camera"
    source_prim_path = str(preset["source_camera_path"])
    parent_prim = stage.GetPrimAtPath(front_cam_parent_path)
    src_prim = stage.GetPrimAtPath(source_prim_path)
    if not src_prim.IsValid() or not parent_prim.IsValid():
        return preset

    try:
        cache = base_cfg_module.UsdGeom.XformCache()
        src_world = cache.GetLocalToWorldTransform(src_prim)
        parent_world = cache.GetLocalToWorldTransform(parent_prim)
        # Gf matrices use row-vector composition, so source-relative-parent is src * inv(parent).
        rel = src_world * parent_world.GetInverse()
        trans = rel.ExtractTranslation()
        rot_only = base_cfg_module.Gf.Matrix4d(rel)
        rot_only.Orthonormalize()
        quat = rot_only.ExtractRotationQuat()
        imag = quat.GetImaginary()
        quat_wxyz = (float(quat.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
        if quat_wxyz[0] < 0.0:
            quat_wxyz = tuple(-v for v in quat_wxyz)
        preset["pos_parent"] = tuple(float(v) for v in trans)
        preset["quat_wxyz"] = quat_wxyz
    except Exception:
        pass
    return preset


def _slerp(q0: tuple[float, ...], q1: tuple[float, ...], f: float) -> tuple[float, ...]:
    """Unit quaternions (w, x, y, z) interpolated along the shorter arc."""
    import math
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1, dot = tuple(-v for v in q1), -dot
    if dot > 0.9995:
        q = tuple(a + f * (b - a) for a, b in zip(q0, q1))
    else:
        theta = math.acos(dot)
        q = tuple((math.sin((1 - f) * theta) * a + math.sin(f * theta) * b) / math.sin(theta) for a, b in zip(q0, q1))
    norm = math.sqrt(sum(v * v for v in q))
    return tuple(v / norm for v in q)


def _right_fraction_spec(base_cfg_module, fraction: float) -> dict[str, object]:
    """Front camera moved a fraction of the way from its default pose to scout_base_right: position and lens
    interpolated linearly, orientation along the shorter arc; 0 is the default camera and 1 the right preset."""
    assert 0.0 < fraction < 1.0, fraction
    a, b = _default_front_camera_spec(base_cfg_module), _scout_base_right_spec(base_cfg_module)
    lerp = lambda u, v: (1.0 - fraction) * float(u) + fraction * float(v)
    return {
        "pos_parent": tuple(lerp(u, v) for u, v in zip(a["pos_parent"], b["pos_parent"])),
        "quat_wxyz": _slerp(tuple(map(float, a["quat_wxyz"])), tuple(map(float, b["quat_wxyz"])), fraction),
        "focal_length": lerp(a["focal_length"], b["focal_length"]),
        "horizontal_aperture": lerp(a["horizontal_aperture"], b["horizontal_aperture"]),
        "description": f"front camera {fraction:.2f} of the way to scout_base_right",
    }


def resolve_front_camera_spec(base_cfg_module, preset_name: str | None) -> tuple[dict[str, object], str | None]:
    if preset_name is None:
        return _default_front_camera_spec(base_cfg_module), None

    if str(preset_name) == "scout_base_right":
        return _scout_base_right_spec(base_cfg_module), "scout_base_right"

    if str(preset_name).startswith("scout_base_right@"):
        return _right_fraction_spec(base_cfg_module, float(str(preset_name).split("@", 1)[1])), str(preset_name)

    preset = AUX_CAMERA_PRESETS.get(str(preset_name))
    if preset is None:
        raise ValueError(
            f"Unknown front camera preset '{preset_name}'. "
            f"Available presets: {', '.join(sorted(AUX_CAMERA_PRESETS))}"
        )
    return dict(preset), str(preset_name)


def _set_local_pose(base_cfg_module, prim_path: str, pos: tuple[float, float, float], quat_wxyz: tuple[float, float, float, float]) -> bool:
    stage = base_cfg_module.get_current_stage()
    if stage is None:
        return False
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False

    xformable = base_cfg_module.UsdGeom.Xformable(prim)
    if not xformable:
        return False

    translate_value = base_cfg_module.Gf.Vec3d(*[float(v) for v in pos])
    quat_value = base_cfg_module.Gf.Quatd(*[float(v) for v in quat_wxyz])

    translate_set = False
    orient_set = False
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == base_cfg_module.UsdGeom.XformOp.TypeTranslate:
            op.Set(translate_value)
            translate_set = True
        elif op.GetOpType() == base_cfg_module.UsdGeom.XformOp.TypeOrient:
            op.Set(quat_value)
            orient_set = True

    if not translate_set:
        xformable.AddTranslateOp().Set(translate_value)
    if not orient_set:
        xformable.AddOrientOp().Set(quat_value)
    return True


def _set_camera_lens_params(base_cfg_module, prim_path: str, focal_length: float, horizontal_aperture: float) -> bool:
    stage = base_cfg_module.get_current_stage()
    if stage is None:
        return False
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    camera = base_cfg_module.UsdGeom.Camera(prim)
    if not camera:
        return False
    camera.GetFocalLengthAttr().Set(float(focal_length))
    camera.GetHorizontalApertureAttr().Set(float(horizontal_aperture))
    return True


def apply_front_camera_preset(base_cfg_module, preset_name: str | None, *, log_prefix: str) -> str | None:
    front_cam_path = "/World/envs/env_0/Robot/piper_camera/front_cam"
    spec, resolved_preset_name = resolve_front_camera_spec(base_cfg_module, preset_name)
    pose_ok = _set_local_pose(
        base_cfg_module,
        front_cam_path,
        tuple(float(v) for v in spec["pos_parent"]),
        tuple(float(v) for v in spec["quat_wxyz"]),
    )
    lens_ok = _set_camera_lens_params(
        base_cfg_module,
        front_cam_path,
        float(spec["focal_length"]),
        float(spec["horizontal_aperture"]),
    )
    if not pose_ok:
        print(f"{log_prefix} Warning: could not apply front camera pose override to {front_cam_path}")
    if not lens_ok:
        print(f"{log_prefix} Warning: could not apply front camera lens override to {front_cam_path}")
    if resolved_preset_name is not None:
        print(
            f"{log_prefix} Front camera preset '{resolved_preset_name}' applied "
            f"({spec.get('description', '')})"
        )
    return resolved_preset_name
