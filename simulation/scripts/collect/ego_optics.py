#!/usr/bin/env python3
"""Where the apple ends up in the ego image, from the optics alone.

No lead angle is estimated here: the fruit centre is projected onto the image plane
with the pinhole model of the `camera_ego`, and the predicted pixel is compared with
the centre of the recorded box.

Constants, all taken from the asset or from the configuration, none calibrated:

* lens pose in the wrist frame (joint6): `EGO_LENS_MM` / `EGO_AXIS` of
  collector_geometry, composed from `camera_link_joint` with EGO_CAM_POS/EGO_CAM_QUAT;
* intrinsics: `focal_length=18.0` mm over a 20.955 mm horizontal aperture (Isaac's
  default, not set for the ego) and 640x360 pixels -> f = 549.75 px, half vertical
  field 18.13 degrees, half horizontal field 30.20 degrees.

`camera_pose` in `ego_audit` is not usable: the read does not follow the wrist and
returns the same pose in every frame of every episode. It sits at the root of the
audit. The lens pose has to be rebuilt from the FK on the recorded states.

Mirroring: `PiperFK` applied to `observation.state` returns a frame with the lateral
axis flipped with respect to the collector's robot frame. The criterion below is invariant to that flip -- the vertical
coordinate does not change and the horizontal one mirrors around the image centre,
which the frame rectangle leaves unchanged -- so the same code holds in both frames.
"""
from __future__ import annotations

import dataclasses

import numpy as np

# --- optics, from the asset and from the scene configuration ------------------
LENS_M = np.array([-0.074096, 0.00148, 0.03632])   # lens in the joint6 frame
LENS_AXIS = np.array([0.464326, -0.000101, 0.885664])  # optical axis in the joint6 frame
TCP_M = np.array([0.0, 0.0, 0.13503])              # tip in the joint6 frame

WIDTH, HEIGHT = 640, 360
FOCAL_MM = 18.0
H_APERTURE_MM = 20.955                              # Isaac default: the ego does not set it
FX = FOCAL_MM / H_APERTURE_MM * WIDTH               # 549.75 px
FY = FX                                             # vertical aperture = horizontal * H/W
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
HALF_VFOV_DEG = float(np.degrees(np.arctan(CY / FY)))   # 18.13
HALF_HFOV_DEG = float(np.degrees(np.arctan(CX / FX)))   # 30.20


def lens_rotation(image_right_sign=-1.0, axis=None):
    """Lens<-wrist rotation: columns [right, down, forward] in the joint6 frame.

    The optical axis is ``axis``, `LENS_AXIS` when None. The image "down" is the component
    of the wrist's +x orthogonal to the optical axis: it is the same convention as `_tool_lead_deg` in
    the collector ("the tool's +x, down in the picture, the side the ego lens looks toward").
    The residual roll around the optical axis is therefore fixed; only the sign of the
    horizontal axis is left, which is +-1 and not a continuous parameter.
    """
    axis = LENS_AXIS if axis is None else np.asarray(axis, dtype=np.float64)
    z = axis / np.linalg.norm(axis)
    down = np.array([1.0, 0.0, 0.0]) - float(np.array([1.0, 0.0, 0.0]) @ z) * z
    down /= np.linalg.norm(down)
    right = float(image_right_sign) * np.cross(down, z)
    return np.column_stack([right, down, z])


R_LENS = lens_rotation()


@dataclasses.dataclass(frozen=True, eq=False)
class EgoCamera:
    """A wrist camera as the optics see it, in the joint6 frame of the collector.

    lens_m: lens position (m); lens_axis: optical axis (unit vector); r_lens: lens<-wrist
    rotation, columns [right, down, forward]; fx: focal length in pixels over WIDTH x HEIGHT
    (square pixels, so fy = fx). The functions below take one as ``camera``; None is
    ASSET_CAMERA, the camera_ego of the robot asset. A scene with another wrist camera gives
    its own through SceneServices.ego_camera.
    """

    lens_m: np.ndarray
    lens_axis: np.ndarray
    r_lens: np.ndarray
    fx: float

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def half_vfov_deg(self) -> float:
        return float(np.degrees(np.arctan(CY / self.fy)))

    @property
    def half_hfov_deg(self) -> float:
        return float(np.degrees(np.arctan(CX / self.fx)))


ASSET_CAMERA = EgoCamera(LENS_M, LENS_AXIS, R_LENS, FX)


def project(wrist_pos, wrist_rot, point, r_lens=None, camera=None):
    """Pixel (u, v) of the point in the FK frame, and its depth in front of the lens.

    Returns (u, v, depth). depth <= 0 = behind the lens: no valid projection.
    """
    camera = ASSET_CAMERA if camera is None else camera
    r_lens = camera.r_lens if r_lens is None else r_lens
    wrist_pos = np.asarray(wrist_pos, dtype=np.float64)
    wrist_rot = np.asarray(wrist_rot, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    lens_world = wrist_pos + wrist_rot @ camera.lens_m
    local = (wrist_rot @ r_lens).T @ (point - lens_world)
    depth = float(local[..., 2])
    if depth <= 1e-6:
        return float("nan"), float("nan"), depth
    return float(camera.fx * local[0] / depth + CX), float(camera.fy * local[1] / depth + CY), depth


def project_many(wrist_pos, wrist_rot, points, r_lens=None, camera=None):
    """Vectorised version over N poses: wrist_pos (N,3), wrist_rot (N,3,3), points (N,3)."""
    camera = ASSET_CAMERA if camera is None else camera
    r_lens = camera.r_lens if r_lens is None else r_lens
    wrist_pos = np.asarray(wrist_pos, dtype=np.float64)
    wrist_rot = np.asarray(wrist_rot, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    lens_world = wrist_pos + np.einsum("nij,j->ni", wrist_rot, camera.lens_m)
    cam = np.einsum("nij,jk->nik", wrist_rot, r_lens)
    local = np.einsum("nji,nj->ni", cam, points - lens_world)
    depth = local[:, 2]
    safe = np.where(depth > 1e-6, depth, np.nan)
    return camera.fx * local[:, 0] / safe + CX, camera.fy * local[:, 1] / safe + CY, depth


def sphere_extent_px(depth, radius, camera=None):
    """Half-extent in pixels of the disc of a spherical fruit at that depth.

    Image-plane approximation (f*r/d): below 20 degrees off axis the error against
    the exact projection of the sphere is under 5%, and it only serves to say how much
    of the fruit is inside the edge, not to measure the recorded area.
    """
    camera = ASSET_CAMERA if camera is None else camera
    return camera.fx * np.asarray(radius, dtype=np.float64) / np.maximum(
        np.asarray(depth, dtype=np.float64), 1e-6)


def clipped_disc_area_px2(u, v, r, width=WIDTH, height=HEIGHT, rows=48):
    """Area of the fruit disc that falls inside the frame, in px^2.

    Row-wise integration: exact up to the quadrature, and monotonic in r like the
    true area, which is what the growth constraint looks at.
    """
    u = np.atleast_1d(np.asarray(u, dtype=np.float64))
    v = np.atleast_1d(np.asarray(v, dtype=np.float64))
    r = np.atleast_1d(np.asarray(r, dtype=np.float64))
    out = np.zeros(len(u), dtype=np.float64)
    t = (np.arange(rows) + 0.5) / rows
    for i in range(len(u)):
        if not (np.isfinite(u[i]) and np.isfinite(v[i])) or r[i] <= 0:
            continue
        y0 = max(0.0, v[i] - r[i])
        y1 = min(float(height), v[i] + r[i])
        if y1 <= y0:
            continue
        ys = y0 + (y1 - y0) * t
        half = np.sqrt(np.maximum(r[i] ** 2 - (ys - v[i]) ** 2, 0.0))
        x0 = np.maximum(0.0, u[i] - half)
        x1 = np.minimum(float(width), u[i] + half)
        out[i] = float(np.sum(np.maximum(x1 - x0, 0.0)) * (y1 - y0) / rows)
    return out


# Vertical error of the model against the recorded boxes, p90 in absolute value, in pixels.
# It is used as the frame erosion where a margin is needed: it is not a calibrated
# threshold, it is the error bar of this same projection, applied in the direction that
# makes the judgement stricter. The criterion's verdict (`framing_report`'s never_left,
# grow_frac and ok) does not use it: the criterion stays as defined. Only what has to
# defend the criterion against the model's error uses it: `seen_whole_frac` in
# `framing_report` and the inset the collector passes to `pose_sees_fruit`.
DV_P90_PX = 6.41


def disc_touches_frame(u, v, extent, width=WIDTH, height=HEIGHT):
    """Does the fruit disc still touch the frame? (exact, without quadrature)

    Same condition as ``clipped_disc_area_px2(...) > 0``: distance between the disc
    centre and the rectangle smaller than the radius. Needed where the judgement must be
    given at every waypoint of the curve, where row-wise integration would cost too much.
    """
    if not (np.isfinite(u) and np.isfinite(v)) or not np.isfinite(extent) or extent <= 0.0:
        return False
    dx = max(0.0 - float(u), 0.0, float(u) - float(width))
    dy = max(0.0 - float(v), 0.0, float(v) - float(height))
    return bool(dx * dx + dy * dy < float(extent) * float(extent))


def pose_sees_fruit(wrist_pos, wrist_rot, fruit, radius, min_area_px2=0.0, inset_px=0.0, camera=None):
    """(the fruit is in frame, half-extent in pixels) for one wrist pose.

    With the default values it answers the same question as the criterion: the disc
    touches the frame. With ``min_area_px2`` and ``inset_px`` it answers a stricter
    question -- "enough of it is left, and far enough inside, for the segmenter to really
    see it" -- which is the one needed by whoever has to keep the fruit in view with a
    model that has an error bar. Neither number is calibrated here: the collector passes
    the minimum area it asks of the segmenter (`ego_instance_min_area_px`) and the
    erosion ``DV_P90_PX``.
    """
    u, v, depth = project(wrist_pos, wrist_rot, fruit, camera=camera)
    if not np.isfinite(depth) or depth <= 0.0:
        return False, 0.0
    extent = float(sphere_extent_px(depth, radius, camera))
    inset = float(inset_px)
    if float(min_area_px2) <= 0.0 and inset <= 0.0:
        return disc_touches_frame(u, v, extent), extent
    width = WIDTH - 2.0 * inset
    height = HEIGHT - 2.0 * inset
    if width <= 0.0 or height <= 0.0:
        return False, extent
    area = float(clipped_disc_area_px2([u - inset], [v - inset], [extent],
                                       width=width, height=height)[0])
    return bool(area > max(float(min_area_px2), 0.0)), extent


def framing_profile(wrist_pos, wrist_rot, fruit, radius, camera=None):
    """(visible area px^2, u, v, depth, the framing still rules).

    The last field -- ``framing_rules`` -- is true as long as the fruit disc still fits
    entirely within the image height. When it turns false the apple is practically
    in grasp and from there on the grasp rules over the framing (see
    ``framing_report``): it is not a defect of the judge, it is where the constraint ends.
    """
    wrist_pos = np.asarray(wrist_pos, dtype=np.float64)
    fruit = np.asarray(fruit, dtype=np.float64)
    u, v, depth = project_many(wrist_pos, wrist_rot,
                               np.repeat(fruit[None, :], len(wrist_pos), axis=0), camera=camera)
    extent = sphere_extent_px(depth, radius, camera)
    area = clipped_disc_area_px2(u, v, extent)
    area[~np.isfinite(depth) | (depth <= 0)] = 0.0
    framing_rules = np.isfinite(depth) & (depth > 0) & (2.0 * extent <= HEIGHT)
    return area, u, v, depth, framing_rules


def json_safe(report):
    """The same dictionary, without NaN: ``json`` would write it as ``NaN``, which is not
    valid JSON and makes every third-party reader of the audit fail. The undefined fields
    -- ``grow_frac`` on a window of a single sample, ``worst_drop_frac`` when there is
    no backward step -- come out as ``null``."""
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in report.items()}


def vertical_backtrack_px(v):
    """Largest upward return from an earlier image-centre low point (y is down).

    Pass samples from first visibility through the grasp, including the endpoint.
    A staircase of small reversals counts as one accumulated return, not noise
    forgiven independently at each step. Undefined projection is not monotonic.
    """
    v = np.asarray(v, dtype=np.float64)
    if not len(v) or not np.all(np.isfinite(v)):
        return float("nan")
    return float(np.max(np.maximum.accumulate(v) - v))


def vertical_framing_report(wrist_pos, wrist_rot, fruit, radius, camera=None):
    """Centre monotonicity over the whole approach, even after the disc outgrows it.

    This is an optical diagnostic, independent of the area-growth acceptance
    window and of timestamps. It does not modify ``never_left`` or ``ok``.
    """
    u, v, depth = project_many(wrist_pos, wrist_rot, np.asarray(fruit), camera=camera)
    extent = sphere_extent_px(depth, radius, camera)
    seen = [i for i in range(len(v)) if depth[i] > 0.0
            and disc_touches_frame(u[i], v[i], extent[i])]
    return {"vertical_backtrack_px": vertical_backtrack_px(v[seen[0]:])
            if seen else float("nan")}


def select_seen_monotonic(reports, max_seen_loss_pct):
    """Select among already admissible curves with a bounded visibility tradeoff.

    The best plain ``seen`` score (``old_score``: seen_whole_frac, then grow_frac,
    then margin_mean_px) defines the reference. Positive slack admits curves losing
    at most this many percentage points of seen_whole_frac; among them minimize
    upward return, then use the plain score. Zero is exactly the plain ``seen``
    ordering, including ties. No new feasibility constraint: the reference is
    always eligible. Returns an index, or None when no curve has never_left.
    """
    if not np.isfinite(max_seen_loss_pct) or not 0.0 <= max_seen_loss_pct <= 100.0:
        raise ValueError("max_seen_loss_pct must be finite and in [0, 100]")
    ids = [i for i, r in enumerate(reports) if r["never_left"]]
    if not ids:
        return None

    def old_score(i):
        r = reports[i]
        return (float(r["seen_whole_frac"]),
                float(np.nan_to_num(r["grow_frac"], nan=0.0)), float(r["margin_mean_px"]))

    baseline = max(ids, key=old_score)
    if max_seen_loss_pct == 0.0:
        return baseline
    floor = float(reports[baseline]["seen_whole_frac"]) - max_seen_loss_pct / 100.0
    eligible = [i for i in ids if reports[i]["seen_whole_frac"] >= floor - 1e-12
                and np.isfinite(reports[i].get("vertical_backtrack_px", float("nan")))]
    if not eligible:
        return baseline
    return max(eligible, key=lambda i: (-reports[i]["vertical_backtrack_px"], *old_score(i)))


def framing_report(wrist_pos, wrist_rot, fruit, radius, growth_tol_px=0.0, camera=None):
    """The framing criterion, measured on a candidate curve.

    "the apple enters the frame progressively and stays there":

    * ``never_left``: from the first sample in which the fruit touches the frame, it
      never stops touching it;
    * ``grow_frac``: fraction of steps in which the visible area does not fall back,
      within ``growth_tol_px`` (one box side in pixels), the tolerance a check on
      recorded collections needs. The planner must ask for what such a check can
      verify: exact growth would optimise a criterion no recorded box can confirm.
      At 0 there is no tolerance.
    * ``vertical_backtrack_px``: largest upward return of the centre after it
      appears, with respect to the largest v already reached. It continues to the last
      sample even beyond the area window; it is a measurement, it does not modify ``ok``.

    Beyond this threshold the grasp rules over the framing -- a design choice, not a
    known limit. The criterion's window ends where the fruit disc no longer fits in the
    frame (depth FX*2r/H, 128 mm for an apple of 42 mm radius): there the apple is
    practically in grasp, the framing has already happened and there is nothing left to
    correct, while keeping on chasing it with the wrist risks breaking the picking pose
    -- which is the only purpose of the whole leg. The boundary belongs to the lens, not
    to a calibrated threshold; what is a decision is to stop constraining from there on.
    Declared consequence: a loss happening after that point is not seen by the
    criterion, and ``never_left`` does not count it.

    Returns a dictionary; ``ok`` = criterion satisfied without exceptions.
    """
    area, u, v, depth, framing_rules = framing_profile(wrist_pos, wrist_rot, fruit, radius, camera)
    # "enters progressively": area growth is demanded as long as the disc is still
    # cut by the edge, that is as long as it is entering. Once it is all inside the
    # fruit has entered and only "stays there" is left, which is never_left. A disc
    # already entirely inside can shrink with no fruit sliding towards an edge: when the
    # wrist turns, it is the lens that backs off -- it sits 98.7 mm behind the tip and
    # 74.1 above.
    # "cut by the edge" has to be decided in exact geometry, not by comparing the area
    # with that of the whole disc: clipped_disc_area_px2 integrates row-wise and spills
    # over by 0.1%, so a disc entirely inside can read as cut and vice versa.
    _extent = sphere_extent_px(depth, radius, camera)
    entering = ((u - _extent < 0.0) | (u + _extent > WIDTH)
                | (v - _extent < 0.0) | (v + _extent > HEIGHT))
    seen = np.flatnonzero(area > 0.0)
    report = {"seen": bool(len(seen)), "never_left": False, "grow_frac": float("nan"),
              "window": 0, "first_seen_frac": float("nan"), "min_area_px2": 0.0,
              "edge_margin_px": 0.0, "worst_drop_frac": float("nan"), "ok": False,
              "seen_whole_frac": 0.0, "margin_mean_px": 0.0,
              "vertical_backtrack_px": float("nan")}
    if not len(seen):
        return report
    first = int(seen[0])
    # Unlike area growth, centre monotonicity continues all the way to the grasp.
    report["vertical_backtrack_px"] = vertical_backtrack_px(v[first:])
    window = np.flatnonzero(framing_rules[first:]) + first
    if not len(window):
        window = np.array([first])
    last = int(window[-1])
    report["window"] = int(last - first + 1)
    report["first_seen_frac"] = float(first / max(len(area) - 1, 1))
    tail = area[first:last + 1]
    report["never_left"] = bool(np.all(tail > 0.0))
    report["min_area_px2"] = float(tail.min())
    # How far from the edges the fruit stays, once it has entered whole: it is the
    # quantity that decides the lift with `single_arc_lift_score=margin`, and the only one
    # with an interior optimum. A low arc leaves the tip on the lower rim of the corridor
    # and the fruit escapes from the top edge; too high an arc pushes it towards the
    # bottom edge. Taken as the minimum over the window, in pixels, on the samples where
    # the disc is already all inside (while entering the margin is negative by
    # construction).
    _clear = np.minimum.reduce([v - _extent, HEIGHT - (v + _extent),
                                u - _extent, WIDTH - (u + _extent)])
    _inside = ~entering[first:last + 1] & (tail > 0.0)
    report["edge_margin_px"] = (float(np.min(_clear[first:last + 1][_inside]))
                                if _inside.any() else 0.0)
    # For how much of the leg the whole apple stays in the frame, with the margin of the
    # model's error (DV_P90_PX): it is the quantity with which `single_arc_lift_score=
    # seen` chooses the lift. The denominator is all the samples up to the closing of the
    # window (including those before it appears: entering late costs), so the fraction
    # grows with the lift until the bottom edge starts cutting the disc.
    # It is robust by construction: one sample moves the fraction by 1/N, not the verdict.
    # `edge_margin_px` instead is a minimum, realised where the disc is already large (end
    # of the window), where it can fall below the model's own error (DV_P90_PX).
    _whole = np.zeros(last + 1, dtype=bool)
    _cl = _clear[:last + 1]
    _ok_depth = np.isfinite(depth[:last + 1]) & (depth[:last + 1] > 0.0)
    _whole[_ok_depth] = np.isfinite(_cl[_ok_depth]) & (_cl[_ok_depth] >= DV_P90_PX)
    report["seen_whole_frac"] = float(np.mean(_whole))
    report["margin_mean_px"] = float(np.mean(_cl[_whole])) if _whole.any() else 0.0
    if len(tail) > 1:
        step = np.diff(tail)
        # slack in box-side pixels (one box side in pixels is worth 2*sqrt(area) of area).
        # On recorded boxes it removes their quantisation; here the area is continuous
        # and only the quadrature noise, a fraction of a pixel, is left.
        slack = float(growth_tol_px) * 2.0 * np.sqrt(np.maximum(tail[:-1], 1.0))
        growing = entering[first:last + 1][:-1]
        if growing.any():
            report["grow_frac"] = float(np.mean(step[growing] >= -slack[growing]))
            drop = np.flatnonzero((step < -slack) & growing)
        else:
            # the fruit was already all inside from the first sample: it did not have to enter.
            report["grow_frac"] = 1.0
            drop = np.array([], dtype=int)
        report["worst_drop_frac"] = (float(drop[0] / max(len(step) - 1, 1))
                                     if len(drop) else float("nan"))
    else:
        report["grow_frac"] = 1.0
    report["ok"] = bool(report["never_left"] and report["grow_frac"] >= 1.0)
    return report
