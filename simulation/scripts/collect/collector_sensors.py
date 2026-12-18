"""Isaac-free sensor readback adapters for the autonomous collector.

The functions accept an environment explicitly and read only the buffers needed
for the requested result.  They do not step the environment, cache a camera
snapshot, or import Isaac.  Fruit geometry and state remain collector-owned and
are supplied as lazy callbacks through :class:`FruitReadback`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np

from collector_geometry import qmul, qri, quat_rotate, quat_to_R
from collector_vision import (
    bbox_prominence_row,
    bboxes_from_segmentation,
    segmentation_ids_for_substrings,
)


# Area floor of the dataset's own ego bbox column, in pixels.
EGO_BBOX_MIN_AREA_PX = 30


@dataclass(frozen=True)
class FruitReadback:
    """Collector-owned fruit names, thresholds, and lazy state providers."""

    names: Sequence[str]
    hidden_threshold: float
    radius: Callable[[str], float]
    detached_names: Callable[[], Iterable[str]]
    bucket_names: Callable[[], Iterable[str]]


class GripperBBoxOptions(Protocol):
    """The two collector options consumed by gripper segmentation readback."""

    gripper_bbox_links: str
    gripper_bbox_min_area_px: int


def cameras(env):
    out = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            c = getattr(env.unwrapped.scene.cfg, obj)
            out[obj.replace("camera_", "")] = {"height": c.height, "width": c.width}
    return out


def root(env):
    rb = env.unwrapped.scene["robot"]; bn = list(rb.data.body_names)
    if "base_link" in bn:
        i = bn.index("base_link")
        return (rb.data.body_pos_w[0, i].cpu().numpy().astype(np.float64),
                rb.data.body_quat_w[0, i].cpu().numpy().astype(np.float64))
    return (rb.data.root_pos_w[0].cpu().numpy().astype(np.float64),
            rb.data.root_quat_w[0].cpu().numpy().astype(np.float64))


def joints_sim(env):
    return env.unwrapped.scene["robot"].data.joint_pos[0].cpu().numpy().astype(np.float64)


def w2r(env, pw):
    rp, rq = root(env)
    return qri(rq, np.asarray(pw, dtype=np.float64) - rp)


def r2w(env, pr):
    """Robot-frame -> world (inverse of _w2r): pw = rp + R(rq) @ pr. Used to place a saved
    robot-relative apple layout into the current world (robust to the base moving per run)."""
    rp, rq = root(env)
    return rp + quat_rotate(rq, pr)


def ee_r(env):
    ee = env.unwrapped.scene["ee_frame"].data
    pw = ee.target_pos_w[0, 0].cpu().numpy().astype(np.float64)
    qw = ee.target_quat_w[0, 0].cpu().numpy().astype(np.float64)
    rp, rq = root(env)
    return qri(rq, pw - rp), qmul([rq[0], -rq[1], -rq[2], -rq[3]], qw)


def apple_world(env, name):
    return env.unwrapped.scene[name].data.root_pos_w[0].cpu().numpy().astype(np.float64)


def camera_key(name):
    key = str(name)
    return key if key.startswith("camera_") else f"camera_{key}"


def read_audit_camera_pose(env, camera):
    cam_key = camera_key(camera)
    d = env.unwrapped.scene[cam_key].data
    return {
        "pos_w": [round(float(x), 5) for x in d.pos_w[0].detach().cpu().numpy()],
        "quat_w_ros": [round(float(x), 5) for x in d.quat_w_ros[0].detach().cpu().numpy()],
    }


def csv_names(value):
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _camera_projection_readback(env, cam_key, *, cfg_fallback, intrinsics_first):
    d = env.unwrapped.scene[cam_key].data
    pos = d.pos_w[0].detach().cpu().numpy()
    quat = (d.quat_w_ros if hasattr(d, "quat_w_ros") else d.quat_w_world)[0].detach().cpu().numpy()
    K = d.intrinsic_matrices[0].detach().cpu().numpy()
    optics = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if intrinsics_first else K
    dep = d.output.get("distance_to_image_plane")
    dep = dep[0].squeeze(-1).detach().cpu().numpy() if dep is not None else None
    rgb = d.output.get("rgb")
    if rgb is not None:
        H, W = int(rgb.shape[1]), int(rgb.shape[2])
    elif dep is not None:
        H, W = int(dep.shape[0]), int(dep.shape[1])
    elif cfg_fallback:
        cfg = getattr(env.unwrapped.scene.cfg, cam_key, None)
        H, W = int(getattr(cfg, "height", 0) or 0), int(getattr(cfg, "width", 0) or 0)
        if H <= 0 or W <= 0:
            return None
    else:
        return None
    return pos, quat, optics, dep, H, W


def _project_apple(env, name, readback, occ_margin, fruit, R=None):
    pos, quat, (fx, fy, cx, cy), dep, H, W = readback
    pw = apple_world(env, name)
    if np.any(np.abs(pw) > fruit.hidden_threshold):
        return None
    r = float(fruit.radius(name))
    R = quat_to_R(quat) if R is None else R
    pc = R.T @ ((pw + np.array([0.0, 0.0, r])) - pos)
    z = float(pc[2])
    if z <= 0.05:
        return None
    u = fx * pc[0] / z + cx; v = fy * pc[1] / z + cy
    if not (0 <= u < W and 0 <= v < H):
        return None
    ui = int(np.clip(round(u), 0, W - 1))
    vi = int(np.clip(round(v), 0, H - 1))
    if dep is not None and 0.0 < float(dep[vi, ui]) < z - r - occ_margin:
        return None
    rpx = fx * r / z
    row = np.array([1.0, max(0.0, (u - rpx) / W), max(0.0, (v - rpx) / H),
                    min(1.0, (u + rpx) / W), min(1.0, (v + rpx) / H)], dtype=np.float32)
    return row, pc, R


def _instance_segmentation(env, cam_key):
    d = env.unwrapped.scene[cam_key].data
    seg_key = "instance_id_segmentation_fast"
    seg = d.output.get(seg_key)
    if seg is None:
        return None
    arr = seg[0].detach().cpu().numpy() if hasattr(seg, "detach") else np.asarray(seg[0])
    if arr.ndim == 3:
        arr = arr[..., 0]
    try:
        info = d.info.get(seg_key)
    except Exception:
        info = None
    return arr, info


def camera_bboxes(env, camera="front", occ_margin=0.02, *, fruit: FruitReadback):
    """Per-apple 2D bbox from analytic sphere projection (fallback path).

    Used only by --tune ego_visibility_source=projection (unreliable for the
    articulated wrist cam: static pose_w -> drifting boxes). Front-camera
    boxes come from instance-id segmentation in ``_front_bboxes``. This
    projection models the fruit as a nominal sphere of radius _apple_radius --
    which is the mesh half-height, 12% wider than the true half-width -- and
    tests occlusion only at the centre pixel against `occ_margin`.
    Rows are [visible, x_min, y_min, x_max, y_max], normalized to [0,1].
    """
    out = np.zeros((len(fruit.names), 5), dtype=np.float32)
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys():
        return out
    try:
        readback = _camera_projection_readback(
            env, cam_key, cfg_fallback=True, intrinsics_first=True)
        if readback is None:
            return out
        quat = readback[1]
        R = quat_to_R(quat)
        for i, n in enumerate(fruit.names):
            if n not in env.unwrapped.scene.keys():
                continue
            projected = _project_apple(env, n, readback, occ_margin, fruit, R)
            if projected is not None:
                out[i] = projected[0]
    except Exception as e:
        print(f"[bbox {cam_key}] {type(e).__name__}: {e}")
    return out


def camera_rgb_apple_blob_row(env, camera="ego", min_area_px=220):
    """Dominant red/yellow fruit-like blob from the actual camera RGB.

    This deliberately does not use camera pose. It is for wrist retarget/audit,
    where the policy sees the RGB and the projection path can be stale for
    articulated cameras.
    """
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys():
        return None
    try:
        rgb = env.unwrapped.scene[cam_key].data.output.get("rgb")
        if rgb is None:
            return None
        arr = rgb[0].detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb[0])
        if arr.ndim != 3 or arr.shape[-1] < 3:
            return None
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        H, W = int(arr.shape[0]), int(arr.shape[1])
        if H <= 0 or W <= 0:
            return None
        r = arr[..., 0].astype(np.float32)
        g = arr[..., 1].astype(np.float32)
        b = arr[..., 2].astype(np.float32)
        chroma = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
        mask = ((r > 115.0) & (r > 0.92 * g) & (r > 1.20 * b) &
                ((r - b) > 38.0) & (chroma > 35.0)).astype(np.uint8)
        try:
            import cv2  # type: ignore
            n, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
            best = None
            best_score = 0.0
            for i in range(1, int(n)):
                x, y, w, h, area = (int(v) for v in stats[i])
                if area < int(min_area_px):
                    continue
                cy = float(cent[i][1])
                # Ignore the reddish table/basket strip that can appear at the
                # very bottom before the wrist reaches the fruit.
                if (cy / H) > 0.93 and h < 0.35 * H:
                    continue
                row = np.array([1.0, x / W, y / H, (x + w - 1) / W, (y + h - 1) / H], dtype=np.float32)
                score = bbox_prominence_row(row)
                if score > best_score:
                    best_score = score
                    best = row
            return best
        except Exception:
            ys, xs = np.where(mask > 0)
            if int(xs.size) < int(min_area_px):
                return None
            return np.array([1.0, float(xs.min()) / W, float(ys.min()) / H,
                             float(xs.max()) / W, float(ys.max()) / H], dtype=np.float32)
    except Exception as e:
        print(f"[ego_rgb_blob {cam_key}] {type(e).__name__}: {e}")
        return None


def camera_instance_apple_bboxes(
        env, camera="ego", min_area_px=EGO_BBOX_MIN_AREA_PX,
        include_blocked=False, *, fruit: FruitReadback, seg_ids=None):
    """Per-red-apple bboxes from the camera's rendered instance-id segmentation.

    This is aligned to the actual RGB frame and preserves the apple identity
    from USD paths, avoiding both stale camera-pose projection and the
    rgb_nearest name-assignment ambiguity. ``seg_ids`` replaces
    segmentation_ids_for_substrings; one with ``readonly_query_scope()`` answers the
    per-fruit queries of this call from one index of the metadata.
    """
    if seg_ids is not None and hasattr(seg_ids, "readonly_query_scope"):
        with seg_ids.readonly_query_scope():
            return _camera_instance_apple_bboxes(env, camera, min_area_px, include_blocked, fruit, seg_ids)
    return _camera_instance_apple_bboxes(env, camera, min_area_px, include_blocked, fruit,
                                         seg_ids or segmentation_ids_for_substrings)


def _camera_instance_apple_bboxes(env, camera, min_area_px, include_blocked, fruit, seg_ids):
    meta = np.zeros((len(fruit.names), 5), dtype=np.float32)
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys():
        return meta
    try:
        segmentation = _instance_segmentation(env, cam_key)
        if segmentation is None:
            return meta
        arr, info = segmentation
        if info is None:
            return meta
        blocked = set() if include_blocked else (set(fruit.detached_names()) | set(fruit.bucket_names()))
        ids_by_index = {}
        for i, name in enumerate(fruit.names):
            if name in blocked or name not in env.unwrapped.scene.keys():
                continue
            try:
                if np.any(np.abs(apple_world(env, name)) > fruit.hidden_threshold):
                    continue
            except Exception:
                continue
            ids = seg_ids(info, [f"/{name}/".lower()])
            if ids:
                ids_by_index[i] = ids
        meta = bboxes_from_segmentation(arr, ids_by_index, min_area_px,
                                        n_rows=len(fruit.names))
    except Exception as e:
        print(f"[ego_instance_apple {cam_key}] {type(e).__name__}: {e}")
    return meta


def camera_apple_measure(
        env, name, camera="ego", occ_margin=0.02, *, fruit: FruitReadback):
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys() or name not in env.unwrapped.scene.keys():
        return None
    try:
        readback = _camera_projection_readback(
            env, cam_key, cfg_fallback=True, intrinsics_first=True)
        if readback is None:
            return None
        projected = _project_apple(env, name, readback, occ_margin, fruit)
        if projected is None:
            return None
        row, pc, R = projected
        cxn, cyn = 0.5 * (float(row[1]) + float(row[3])), 0.5 * (float(row[2]) + float(row[4]))
        return {"row": row, "score": bbox_prominence_row(row), "center_err": float(np.hypot(cxn - 0.5, cyn - 0.5)),
                "pc": pc, "R": R}
    except Exception as e:
        print(f"[ego_measure {cam_key}] {type(e).__name__}: {e}")
        return None


def camera_world_points_visible(env, points_w, camera="ego", occ_margin=0.025):
    """Return projected visibility diagnostics for fixed world points.

    Used for the basket rim: unlike the opening centre, rim samples lie on visible
    geometry and can be checked against the depth image.
    """
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys():
        return {"visible": 0, "samples": []}
    samples = []
    try:
        readback = _camera_projection_readback(
            env, cam_key, cfg_fallback=False, intrinsics_first=False)
        if readback is None:
            return {"visible": 0, "samples": []}
        pos, quat, K, dep, H, W = readback
        R = quat_to_R(quat)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        for point_w in points_w:
            pc = R.T @ (np.asarray(point_w, dtype=np.float64) - pos)
            z = float(pc[2])
            row = {"visible": False, "in_frame": False, "uv": None, "depth_m": z}
            if z > 0.05:
                u = float(fx * pc[0] / z + cx)
                v = float(fy * pc[1] / z + cy)
                row["uv"] = [u / W, v / H]
                if 2 <= u < W - 2 and 2 <= v < H - 2:
                    row["in_frame"] = True
                    ui, vi = int(round(u)), int(round(v))
                    patch = dep[max(0, vi - 2):min(H, vi + 3), max(0, ui - 2):min(W, ui + 3)] if dep is not None else None
                    valid = patch[np.isfinite(patch) & (patch > 0.0)] if patch is not None else np.asarray([])
                    observed = float(np.median(valid)) if valid.size else float("inf")
                    row["observed_depth_m"] = observed
                    row["depth_gap_m"] = observed - z
                    row["visible"] = observed + float(occ_margin) >= z
            samples.append(row)
    except Exception as e:
        print(f"[basket_rim {cam_key}] {type(e).__name__}: {e}")
    return {"visible": sum(bool(row["visible"]) for row in samples), "samples": samples}


def gripper_bbox_from_segmentation(
        env, camera="ego", *, options: GripperBBoxOptions):
    cam_key = camera_key(camera)
    if cam_key not in env.unwrapped.scene.keys():
        return np.zeros(5, dtype=np.float32)
    try:
        segmentation = _instance_segmentation(env, cam_key)
        if segmentation is None:
            return np.zeros(5, dtype=np.float32)
        arr, info = segmentation
        link_terms = csv_names(options.gripper_bbox_links)
        substrings = []
        for term in link_terms:
            substrings.extend([
                f"/robot/piper_camera/{term}".lower(),
                f"piper_camera/{term}".lower(),
                f"/{term}".lower(),
            ])
        ids = segmentation_ids_for_substrings(info, substrings) if info is not None else set()
        if not ids:
            return np.zeros(5, dtype=np.float32)
        mask = np.isin(arr.astype(np.int64, copy=False), np.fromiter(ids, dtype=np.int64))
        H, W = int(arr.shape[0]), int(arr.shape[1])
        min_area = int(options.gripper_bbox_min_area_px)
        if int(mask.sum()) < min_area:
            return np.zeros(5, dtype=np.float32)
        # Robust bbox: use the *largest connected component* instead of the raw min/max
        # over all matched pixels. A few stray/misclassified segmentation pixels far from
        # the gripper would otherwise balloon the box across empty space ("box in the void").
        import cv2
        n_cc, _lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n_cc <= 1:
            return np.zeros(5, dtype=np.float32)
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # largest non-background component
        if int(stats[k, cv2.CC_STAT_AREA]) < min_area:
            return np.zeros(5, dtype=np.float32)
        x0 = int(stats[k, cv2.CC_STAT_LEFT]); y0 = int(stats[k, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[k, cv2.CC_STAT_WIDTH]); y1 = y0 + int(stats[k, cv2.CC_STAT_HEIGHT])
        return np.array([1.0, x0 / W, y0 / H, x1 / W, y1 / H], dtype=np.float32)
    except Exception as e:
        print(f"[gripper_bbox {cam_key}] {type(e).__name__}: {e}")
        return np.zeros(5, dtype=np.float32)
