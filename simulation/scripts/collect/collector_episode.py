"""One collector attempt: scene reset, pick state machine, and save/discard verdict.

Imported only after AppLauncher has started Isaac. The collector runs one
environment, and ``configure`` binds its validated launch inputs once.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import sys
import weakref
from pathlib import Path

try:
    import pick_order as _pick_order
    from pick_order import Apple as _OrderApple, plan_pick_order as _dag_plan
    _PICK_ORDER_MODULE = _pick_order
except ImportError:
    # The optional dag_pick_order dependency was checked before boot when requested.
    _pick_order = None
    _PICK_ORDER_MODULE = None
import collision_geom
import collect_scenes
from scene_services import SceneServices
import arrival_gate
import ego_optics

_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
_VENDORED_URDF = os.path.join(
    _SELF_DIR, "curobo_assets", "urdf", "piper_no_gripper_description.urdf"
)

_CONFIG = None
args_cli = None  # CLI namespace read by the helpers; bound exactly once by configure().
_FORCED_SCENE_JSON = None
_RESUME_PROGRESS = (0, 0)


def configure(config) -> None:
    """Bind the validated inputs for this one-environment collector process."""
    global _CONFIG, args_cli, _FORCED_SCENE_JSON, _RESUME_PROGRESS, _LEAD_TABLE
    if _CONFIG is not None:
        raise RuntimeError("collector episode configuration was already installed")
    lead_table = list(config.lead_table)
    args_cli = config.args
    _FORCED_SCENE_JSON = config.forced_scene
    _RESUME_PROGRESS = config.resume_progress
    _LEAD_TABLE = lead_table
    _CONFIG = config
    if lead_table:
        top = max(lead for _, lead in lead_table)
        cap = float(args_cli.approach_camera_pitch_max_deg)
        print(f"[INFO] camera lead from table {lead_table} (mm:deg), "
              f"{float(args_cli.approach_lead_grasp_deg):.1f} deg at the grasp, cap {cap:.1f}")
        if cap < top - 1e-9:
            print(f"[WARN] approach_camera_pitch_max_deg={cap:.1f} clips the table's top "
                  f"({top:.1f} deg): raise it or the far waypoints lose their lead")


import numpy as np  # noqa: E402
import torch  # noqa: E402
from collector_vision import (  # noqa: E402
    bbox_prominence_row as _bbox_prominence_row,
    dominant_apple_from_bboxes,
)
from collector_sensors import (  # noqa: E402
    EGO_BBOX_MIN_AREA_PX as _EGO_BBOX_MIN_AREA_PX,
    FruitReadback as _FruitReadback,
    apple_world as _apple_world,
    camera_apple_measure as _sensor_camera_apple_measure,
    camera_bboxes as _sensor_camera_bboxes,
    camera_instance_apple_bboxes as _sensor_camera_instance_apple_bboxes,
    camera_key as _camera_key,
    camera_rgb_apple_blob_row as _camera_rgb_apple_blob_row,
    camera_world_points_visible as _camera_world_points_visible,
    ee_r as _ee_r,
    gripper_bbox_from_segmentation as _sensor_gripper_bbox_from_segmentation,
    joints_sim as _joints_sim,
    r2w as _r2w,
    read_audit_camera_pose as _read_audit_camera_pose,
    root as _root,
    w2r as _w2r,
)
from collector_audit import (  # noqa: E402
    EpisodeEgoAudit,
    new_pick_ego as _new_pick_ego,
)
from collector_motion import (  # noqa: E402
    jlin as _jlin,
    retime_joint_path_minjerk as _retime_joint_path_minjerk,
    densify_linf as _densify_linf,
    wrist_arm_profile as _wrist_arm_profile,
    brake_scale_by_distance as _brake_scale_by_distance,
    blend_polyline_corners as _blend_polyline_corners,
    retime_section_jlimited as _retime_section_jlimited,
    sample_near_joint_pose as _sample_near_joint_pose,
    limit_gripper_command as _limit_gripper_command,
)

from collector_geometry import (  # noqa: E402
    qri as _qri,
    qmul as _qmul,
    quat_slerp as _quat_slerp,
    axis_angle_quat as _axis_angle_quat,
    quat_from_z_to as _quat_from_z_to,
    aligned_quat as _aligned_quat,
    pitch_candidates as _pitch_candidates,
    absolute_pitch_candidates as _absolute_pitch_candidates,
    basket_carry_quats as _basket_carry_quats,
    level_wrist as _level_wrist,
    rpy as _rpy,
    camera_lead_pitch_deg as _camera_lead_pitch_deg,
    camera_lead_table_deg as _camera_lead_table_deg,
    tool_lead_deg as _tool_lead_deg,
    lean_ramp_fraction as _lean_ramp_fraction,
    radial_level_quat as _radial_level_quat,
    regular_basket_quats as _regular_basket_quats,
    arm_plane_aim_quat as _arm_plane_aim_quat,
    quat_angle_deg as _quat_angle_deg,
    quat_to_R as _quat_to_R,
    quat_mul as _quat_mul,
    R_to_quat_wxyz as _R_to_quat_wxyz,
)

from piper_harvest_lab.joint_mapping import (  # noqa: E402
    inverse_map_sim_to_leader,
)
from piper_harvest_lab.contact_force import (  # noqa: E402
    get_gripper_contact_forces,
    get_gripper_contact_tau,
    get_wrist_palm_contact_force,
)

RED_APPLE_NAMES = ["apple_1", "apple_2", "apple_3", "apple_4", "apple_5"]
HIDDEN_THRESHOLD = 50.0
ARM = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIP_OPEN = 1.0    # BinaryJointPositionAction: action >= 0 -> open
GRIP_CLOSE = -1.0  # action < 0 -> close
# Closing an empty hand: fully closed, never the last fruit-contact aperture.
# Binary control also treats this negative command as closed.
GRIP_EMPTY_CLOSED = -2.0


def set_fruit_names(names):
    """The scene's fruit slots, apple_1..apple_N in order: row i of every box table is
    apple_(i+1). The list is updated in place, the sensor readback shares it."""
    names = list(names)
    if names != [f"apple_{i}" for i in range(1, len(names) + 1)]:
        raise ValueError(f"fruit slots must be apple_1..apple_N in order: {names}")
    RED_APPLE_NAMES[:] = names
    assert _SENSOR_FRUIT_READBACK.names is RED_APPLE_NAMES
    return list(RED_APPLE_NAMES)


def _transit_grip():
    """Empty-hand transit: fully closed with grip_open_late, open otherwise."""
    return GRIP_EMPTY_CLOSED if getattr(args_cli, "grip_open_late", False) else GRIP_OPEN
# Position-gripper (joint7/joint8) targets for the default --no-gripper_binary mode: mirror the
# env_override open/close_command_expr. The CLOSE phase ramps open -> closed and stops at the
# contact tau (like the human in teleop), instead of the binary full-close.
GRIP_J_OPEN = np.array([0.035, -0.035], dtype=np.float32)
GRIP_J_CLOSED = np.array([0.0, 0.0], dtype=np.float32)
# Saturation of the gripper contact signal (gripper.tau): contact_force clips it at
# CONTACT_TAU_MAX, so it never reports more. Commanding a higher target is
# mechanically harmless (fingers just press) but the CLOSE ramp waits for the
# target -- an unreachable one times out the grasp (grip_not_verified). Any
# jittered target must stay below this.
TAU_SAT = 1.25
# Via-HOME tuck: j2..j6 (j4=0 keeps the radial invariant); j1 stays free. The arm
# retracts to this tucked posture (small TCP radius) so j1 can rotate toward the
# basket without raking the extended arm across the hedge.
HOME_J2345 = np.array([0.60, -0.90, 0.0, 0.3872, 0.0])  # retracted, wrist level: j2+j3+j5=LEVEL_J235_SUM (TCP r~0.24, z~0.43)
# Pick-order and tug-safety thresholds.
BELOW_R = 0.07              # m horizontal: an apple within this & lower blocks the downward tug
FAR_LOW_SHOULDER_REACH_R = 0.47
FAR_LOW_SHOULDER_SIDE_Y = 0.16
FAR_LOW_SHOULDER_Z = 0.28
# Clear-side lateral approach offset, perpendicular to the radial. This keeps
# the wrist near-neutral and the target in the ego view. The cap limits the
# final reach from the offset pregrasp to the grasp centre.
CLEAR_SIDE_SHIFT_STEP_M = 0.005     # m: search step for the smallest clearing lateral offset
# Big-apple over-insertion guard. Keep full depth up to BIG_APPLE_RADIUS,
# then taper grasp_forward to BIG_APPLE_MIN_FORWARD by BIG_APPLE_RADIUS_MAX.
# This composes with the far/low guard.
BIG_APPLE_RADIUS = 0.042        # m: at/below -> full grasp_forward (normal apples stay deep)
BIG_APPLE_RADIUS_MAX = 0.045    # m: at/above -> grasp_forward fully reduced to the floor
BIG_APPLE_MIN_FORWARD = 0.022   # m: mid-depth floor for the biggest apples
# Small-apple over-insertion taper (mirror of the big-apple guard). Spawn scales are
# uniform over {0.70,0.74,0.78,0.82,0.86,0.90} -> radii {35,37,39,41,43,45}mm
# (_apple_radius = 0.05 * scale). At the full grasp_forward the TCP target of a small apple
# overshoots toward/past its far surface, so the gripper body pushes it into the cluster
# and the lower-behind neighbour falls. Keep full depth down to SMALL_APPLE_RADIUS, then
# taper grasp_forward linearly to SMALL_APPLE_MIN_FORWARD by SMALL_APPLE_RADIUS_MIN so the
# gripper stops within the apple: the 35 & 37mm cohorts are tapered, 39mm+ stay full-depth.
# With the big-apple taper grasp_forward is a "tent" over apple size (shallow small, full
# normal, shallow big). Composes with the far/low guard.
SMALL_APPLE_RADIUS = 0.038      # m: at/above -> full grasp_forward (normal apples stay deep)
SMALL_APPLE_RADIUS_MIN = 0.035  # m: at/below -> grasp_forward fully reduced to the floor
SMALL_APPLE_MIN_FORWARD = 0.016 # m: shallow floor for the smallest apples (== far/low floor)
# Tilted-apple gap-thread loosening (cluster gap-center). The finger-thread gc-shift (aim the
# near finger into the inter-apple gap, up to ~23mm toward the far side) is designed for
# upright apples in a tight cluster. On a strongly tilted target the shift + the grip tilt +
# a far reach can over-constrain the grasp. Scale the shift down as the
# target tilt grows: full below GAP_THREAD_TILT_LO, linearly to 0 by GAP_THREAD_TILT_HI
# (threading skipped -> grasp the tilted apple directly on its radial; the compliant stems
# yield for the neighbour). Upright apples (tilt < LO) are unchanged (factor 1).
GAP_THREAD_TILT_LO = 9.0        # deg: at/below -> full gap-thread shift (upright cluster apples)
GAP_THREAD_TILT_HI = 21.0       # deg: at/above -> gap-thread shift fully removed (direct grasp)

# --- single-joint j5 basket descent -----
# The basket sits at an extended radius where a Cartesian vertical descent forces
# cuRobo to reconfigure j4/j6 (wrist yaw/roll) as it lowers. Pitching the
# gripper down on joint5 alone (it leaves the level posture) is one clean joint
# move at the joint speed cap. PiperFK gives the 1-D map j5 -> TCP z; a bisection
# finds the j5 that lowers the TCP by the descent depth. The other joints stay
# fixed, so the TCP follows a short pitch arc rather than a vertical line; a depth
# beyond the j5 limit is unreachable and the caller falls back to cuRobo.
_J5_FK = {"fk": None}
_J5_FK_URDF = _VENDORED_URDF
_J5_TCP_OFFSET = np.array([0.0, 0.0, 0.13503])     # == curobo_server TCP_OFFSET
_J5_LIMIT = 1.2217                                 # URDF joint5 |limit| (symmetric)


def _j5_fk_tcp_z(q):
    """TCP z in the robot base frame via PiperFK (lazy pinocchio import)."""
    fk = _J5_FK["fk"]
    if fk is None:
        from piper_harvest_lab.fk_solver import PiperFK
        fk = _J5_FK["fk"] = PiperFK(_J5_FK_URDF)
    p6, R6 = fk.pose(np.asarray(q, dtype=np.float64))
    return float((p6 + R6 @ _J5_TCP_OFFSET)[2])


def _j5_only_descent_waypoints(q_approach, depth_m, step_rad, pos_tol_m=0.006):
    """Waypoints lowering the TCP by depth_m using only joint5.

    j1..j4 and j6 stay exactly at their q_approach values; only j5 pitches the
    gripper down. Solves tcp_z(j5) = z0 - depth by bisection on the side that
    lowers the TCP (the local FK slope decides the sign), then returns a
    cap-spaced straight j5 sweep q_approach -> q_drop via _jlin. Returns
    (waypoints (N,6), info) or (None, info) so the caller falls back to the
    cuRobo Cartesian descend (PiperFK/pinocchio missing, or j5 limit reached)."""
    try:
        q0 = np.asarray(q_approach, dtype=np.float64).copy()
        z0 = _j5_fk_tcp_z(q0)
    except Exception as e:                          # pinocchio/PiperFK unavailable
        return None, {"error": f"fk_unavailable: {type(e).__name__}: {e}"}
    z_target = z0 - float(depth_m)

    def zf(j5):
        q = q0.copy(); q[4] = float(j5); return _j5_fk_tcp_z(q)

    eps = 1e-3
    slope = (zf(q0[4] + eps) - zf(q0[4] - eps)) / (2.0 * eps)
    limit = -_J5_LIMIT if slope > 0.0 else _J5_LIMIT   # toward the lower-TCP side
    if (zf(limit) - z_target) > float(pos_tol_m):      # depth unreachable in j5 range
        return None, {"error": "j5_range_short", "z0": round(z0, 4),
                      "z_target": round(z_target, 4), "max_drop_m": round(z0 - zf(limit), 4)}
    a, b = float(q0[4]), float(limit)
    fa = zf(a) - z_target
    for _ in range(60):                                # bisection to ~1e-18 rad
        m = 0.5 * (a + b)
        fm = zf(m) - z_target
        if fa * fm <= 0.0:
            b = m
        else:
            a, fa = m, fm
    j5_drop = 0.5 * (a + b)
    q_drop = q0.copy(); q_drop[4] = j5_drop
    if abs(_j5_fk_tcp_z(q_drop) - z_target) > float(pos_tol_m):
        return None, {"error": "solve_failed", "z_err": round(abs(_j5_fk_tcp_z(q_drop) - z_target), 4)}
    wps = _jlin(q0, q_drop, step_rad)
    return wps, {"dj5": round(float(j5_drop - q0[4]), 4), "j5_drop": round(float(j5_drop), 4),
                 "n_wp": int(len(wps)), "z0": round(z0, 4), "z_end": round(_j5_fk_tcp_z(q_drop), 4),
                 "j5_hi_margin": round(_J5_LIMIT - abs(j5_drop), 4)}


def _phase_code(tag, check_detach=None):
    """Per-frame phase code for the optional `phase` feature (--record_phase).
    6 = TUG/DETACH window (any segment with check_detach set) = the 'about to detach +
    detaches + post-pull' frames flagged for wrist-occlusion augmentation.
    12 = RECOVER (START_RECOVERY / MISS_RECOVER_* corrective legs).

    Return choreography tags are composed by ``queue_return``/``return_home``;
    match their specific suffixes before the generic RELEASE phase so
    ``HOME_RETURN`` and related tags retain the correct phase code."""
    if check_detach is not None:
        return 6
    t = str(tag).upper()
    if "RECOVER" in t:
        return 12
    # Return-home family first (before the RELEASE substring check, see the docstring).
    if (t.startswith(("HOME", "RETURN", "ENSURE", "RET_", "FINAL_IDLE", "BUCKET_SETTLE"))
            or any(k in t for k in ("_RET_SETTLE", "_RET_ROTATE", "_HOME_RETURN",
                                    "_HOME_HOLD", "_HOME_RETRY"))):
        return 11
    if t.startswith("ACQUIRE"):
        return 2
    if "REGRIP" in t or "RECLAMP" in t:
        return 4
    if "CLOSE" in t:
        return 4
    if "BASKET" in t:
        return 9
    if "RELEASE" in t:
        return 10
    if t.startswith(("SETTLE", "ROTATE", "RETREAT")):
        return 8
    if "GRASP" in t and "PRE" not in t:
        return 3
    return 1


def _without_retarget_hooks(leg):
    """Clone a buffered leg while retaining every hook except retargeting.

    Synthetic recovery motion still needs audit and collision/bucket guards, but
    must not be interruptible by a new target decision before it rejoins the
    nominal approach.
    """
    clean = dict(leg)
    clean["hooks"] = dict(leg.get("hooks", {}))
    for hook in ("retarget_current", "retarget_forbidden", "retarget_any_visible"):
        clean["hooks"].pop(hook, None)
    return clean


def _hardware_step_rad():
    """Per-control-tick Piper command step implied by the velocity ceiling (hardware_vmax_deg_s)."""
    fps = max(1e-6, float(getattr(args_cli, "record_fps", 30)))
    vmax = max(0.0, float(getattr(args_cli, "hardware_vmax_deg_s", 55.0)))
    return float(np.radians(vmax) / fps)


def _effective_motion_step_rad(requested_step_rad):
    """Planner-side waypoint cap after applying the optional hardware velocity ceiling."""
    req = float(requested_step_rad)
    if not bool(getattr(args_cli, "arm_matched_motion", True)):
        return req
    cap = _hardware_step_rad()
    if req <= 0.0:
        return cap
    return min(req, cap)

_CANOPY_LEG_KEYS = ("PRE_APPROACH", "APPROACH", "ENTRY", "ACQUIRE",
                    "GRASP", "CLOSE", "TUG", "DETACH", "FLUSH", "SERVO", "PERTURB")


def _leg_in_canopy(tag):
    """True where the wrist is among the apples, so its geometry must not be rounded.

    Name-matching alone is wrong: BASKET_APPROACH contains "APPROACH" and is nowhere near
    a fruit, and the same goes for the post-release return. Those prefixes are excluded
    first. Every leg that is not in-canopy is fair game for rounding (see
    _blend_polyline_corners).
    """
    t = str(tag or "").upper()
    if t.startswith("BASKET") or t.startswith("POST_RELEASE") or t.startswith("HOME"):
        return False
    return any(k in t for k in _CANOPY_LEG_KEYS)










def _arm_matched_waypoints(base, start_q, cap_to_hardware=False):
    """Apply hardware-compatible timing to the command waypoints for one leg."""
    if not bool(getattr(args_cli, "arm_matched_motion", True)):
        return list(base), {"enabled": False}
    P = np.asarray(base, dtype=np.float64)
    if P.ndim != 2 or len(P) < 1:
        return list(base), {"enabled": True, "changed": False}

    start = np.asarray(start_q, dtype=np.float64).reshape(1, -1)
    prepended = bool(float(np.max(np.abs(P[0] - start[0]))) > 1e-10)
    path = np.vstack([start, P]) if prepended else P
    if len(path) < 2 or float(np.max(np.abs(np.diff(path, axis=0)))) <= 1e-10:
        return list(P), {"enabled": True, "changed": False}

    observed_step = float(np.max(np.abs(np.diff(path, axis=0))))
    # Default: never retime a leg faster than the planner spaced it. But cuRobo
    # time-dilates short basket legs to a crawl of a few deg/s, and min()
    # inherits that crawl. cap_to_hardware enforces the positions-only contract
    # (piper_link6.yml): keep the geometry, retime at the Piper ceiling.
    cap = _hardware_step_rad() if cap_to_hardware else min(_hardware_step_rad(), observed_step)
    retimed = _retime_joint_path_minjerk(path, cap, allow_downsample=cap_to_hardware)
    measured = retimed
    if prepended and len(retimed) > 1:
        retimed = retimed[1:]
        measured = np.vstack([start, retimed])
    return list(retimed), {
        "enabled": True,
        "changed": len(retimed) != len(P) or observed_step > cap * 1.0001,
        "raw_len": int(len(P)),
        "new_len": int(len(retimed)),
        "cap_rad": float(cap),
        "raw_max_step_rad": float(observed_step),
        "new_max_step_rad": float(np.max(np.abs(np.diff(measured, axis=0)))) if len(measured) > 1 else 0.0,
    }

# --tune approach_lead_table: camera lead (deg) against the tip-to-centre distance (mm),
# the lead the recorded ego boxes ask for (_camera_lead_table_deg interpolates it). The
# analytic lead model (_camera_lead_pitch_deg) gets the sign right but not the size.
# Bound once by configure() into _LEAD_TABLE; empty = the analytic model.
_LEAD_TABLE: list = []








def _pose_frames_fruit(tip_pos, R, fruit, radius, camera=None):
    """Is the fruit still visible from this pose? (projection, ego_optics)

    Same optics as the curve constraint (lens 74.1 mm above the tool axis, 27.67 degrees
    off axis, 640x360), evaluated on a single pose because the wrist planning needs it
    waypoint by waypoint. With no fruit or no radius it returns True: the constraint
    switches off instead of blocking the pick.

    The test is "enough of the disc is left for the segmenter", not "the disc touches the
    frame": a 1-2 px sliver at the edge passes the geometric test but not the segmenter.
    Two thresholds, neither calibrated here, close that gap:

    * minimum area: `--tune ego_instance_min_area_px`, the threshold the collector uses to
      call an ego box visible (and that yields the `target_bbox` the criterion is judged on);
    * frame erosion: `ego_optics.DV_P90_PX`, the p90 vertical error of this projection
      against the recorded boxes.

    `framing_report` only asks for a positive cropped area; this applies the same criterion
    with the model's error bar.
    """
    if fruit is None or not radius or float(radius) <= 0.0 or tip_pos is None or R is None:
        return True
    R = np.asarray(R, dtype=np.float64)
    wrist = np.asarray(tip_pos, dtype=np.float64) - R @ _PIN_TCP
    return bool(ego_optics.pose_sees_fruit(
        wrist, R, fruit, float(radius),
        min_area_px2=float(getattr(args_cli, "ego_instance_min_area_px", 0) or 0),
        inset_px=ego_optics.DV_P90_PX, **({} if camera is None else {"camera": camera}))[0])






















def _apple_base_cfg():
    from piper_harvest_lab.tasks.manager_based.apple_picking import apple_picking_env_cfg as bc
    return bc


def _reset_bucket_cache():
    try:
        from piper_harvest_lab.apple_utils import reset_bucket_cache
        reset_bucket_cache()
    except Exception:
        pass


def _apply_bucket_overflow():
    """Push --bucket_overflow_m into apple_utils so the derived bounds (cube + containment
    test) grow outward together. Idempotent; invalidates the cache when the value changes."""
    try:
        from piper_harvest_lab.apple_utils import set_bucket_overflow
        set_bucket_overflow(float(getattr(args_cli, "bucket_overflow_m", 0.0)))
    except Exception:
        pass


def _show_bucket_cube():
    """Spawn/refresh the translucent debug containment cube (display-only) at the current
    (overflowed) bounds. Safe to call every reset -- the visualizer upserts its prims."""
    try:
        from piper_harvest_lab.apple_utils import ensure_debug_bucket_volume_cube
        ensure_debug_bucket_volume_cube(_apple_base_cfg())
    except Exception as e:
        print(f"[APPLE] show_bucket_cube failed: {e}")


def _detached_names():
    try:
        from piper_harvest_lab.apple_utils import get_detached_names
        return set(get_detached_names(_apple_base_cfg()))
    except Exception:
        return set()


def _bucket_names():
    try:
        from piper_harvest_lab.apple_utils import get_apples_in_bucket
        return set(get_apples_in_bucket(_apple_base_cfg(), detached_only=True).keys())
    except Exception:
        return set()


def _scene_spec():
    """The SceneSpec of --scene."""
    return collect_scenes.spec(args_cli.scene)


def _basket_forward_offset_m(scene):
    """Release shift along world +X, away from the basket's rear support: the scene
    services' value when they give one, else the scene's declared one (collect_scenes)."""
    if scene.basket_forward_offset_m is not None:
        return float(scene.basket_forward_offset_m)
    return _scene_spec().basket_forward_offset_m


def _bucket_drop_target_r(env, drop_height, xy_jitter_m=0.0, jit_rng=None, *, forward_offset_m=0.0):
    try:
        from pxr import Gf, Usd, UsdGeom
        from piper_harvest_lab.apple_utils import BUCKET_PRIM_PATH, _derive_bucket_inner_bounds_local
        bc = _apple_base_cfg(); stage = bc.get_current_stage()
        if stage is None:
            return None, {"error": "stage_not_ready"}
        prim = stage.GetPrimAtPath(BUCKET_PRIM_PATH)
        if not prim.IsValid():
            return None, {"error": "bucket_prim_not_found"}
        b = _derive_bucket_inner_bounds_local(bc)
        cx = 0.5 * (b["x"][0] + b["x"][1]); cy = 0.5 * (b["y"][0] + b["y"][1])
        if xy_jitter_m > 0.0 and jit_rng is not None:
            # Keep the lateral jitter inside the basket interior (minus a 2cm wall margin) so the
            # drop stays over the opening and the top-down approach clears the external basket
            # support/mount on the Scout base, which cuRobo does not model as a collision obstacle.
            hx = max(0.0, 0.5 * abs(b["x"][1] - b["x"][0]) - 0.02)
            hy = max(0.0, 0.5 * abs(b["y"][1] - b["y"][0]) - 0.02)
            cx += float(jit_rng.uniform(-min(xy_jitter_m, hx), min(xy_jitter_m, hx)))
            cy += float(jit_rng.uniform(-min(xy_jitter_m, hy), min(xy_jitter_m, hy)))
        local = np.array([cx, cy, b["z"][1] + float(drop_height)], dtype=np.float64)
        ltw = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        p = ltw.Transform(Gf.Vec3d(*local.tolist()))
        pw = np.array([float(p[0]), float(p[1]), float(p[2])], dtype=np.float64)
        if forward_offset_m:
            # World +X points toward the hedge, irrespective of the basket's
            # authored local axes. Shift the target only, never the rim geometry
            # or the collision obstacle (whose caller uses the zero default).
            pw[0] += float(forward_offset_m)
            from piper_harvest_lab.apple_utils import point_in_bucket_cavity_xy
            if not point_in_bucket_cavity_xy(bc, pw, margin=0.04):
                return None, {"error": "forward_drop_outside_bucket_margin"}
        z_rim = float(b["z"][1])
        rim_local = [
            (b["x"][0], cy, z_rim), (b["x"][1], cy, z_rim),
            (cx, b["y"][0], z_rim), (cx, b["y"][1], z_rim),
            (b["x"][0], b["y"][0], z_rim), (b["x"][0], b["y"][1], z_rim),
            (b["x"][1], b["y"][0], z_rim), (b["x"][1], b["y"][1], z_rim),
        ]
        rim_world = []
        for point in rim_local:
            rp = ltw.Transform(Gf.Vec3d(*point))
            rim_world.append([float(rp[0]), float(rp[1]), float(rp[2])])
        return _w2r(env, pw), {
            "bucket_drop_world": pw.tolist(),
            "bucket_rim_world": rim_world,
        }
    except Exception as e:
        return None, {"error": str(e)}


# Fruit geometry, resolved from the live prim once per episode. The collector's
# grasp geometry is calibrated on the NVIDIA apple asset: radius = 0.05 x spawn
# scale, and the prim pivot one radius below the fruit centre (gc = root +
# radius + grasp_height_offset along the stem axis). Other fruit assets use
# their measured half-extents and a centered body root through
# collision_geom.fruit_model.
_FRUIT_GEOM = {}          # apple name -> (radius_m, pivot_to_centre_m, source)
_FRUIT_GEOM_LOGGED = set()


def _fruit_prim_path(name):
    return f"/World/envs/env_0/Apple_{name.split('_')[-1]}"   # apple_N -> Apple_N; the scene has no other fruit prims


def _fruit_spawn_scale(name):
    """The prim's uniform spawn scale (xformOp:scale); 1.0 when it cannot be read."""
    try:
        import omni.usd  # type: ignore
        st = omni.usd.get_context().get_stage()
        prim = st.GetPrimAtPath(_fruit_prim_path(name))
        a = prim.GetAttribute("xformOp:scale") if prim and prim.IsValid() else None
        if a and a.HasValue():
            sc = a.Get()
            return float(max(sc[0], sc[1]))
    except Exception:
        pass
    return 1.0


def _measure_fruit_prim(name):
    """The fruit's own-frame AABB half-extents (metres, at its spawn scale).

    Read from USD: physics never writes the stage back (the prims stay at
    APPLE_HIDDEN_INIT_POS with the identity APPLE_INIT_ROT while the bodies are on
    the tree), so the prim poses are meaningless, but the bound relative to the
    prim's own origin is exact: the asset's semi-axes times the spawn scale.

    It does not locate the body root inside that geometry: the prim origin is not
    the body frame (for the apple they are ~81mm apart -- prim origin at the stem
    socket on top, body root at the bottom) and physics never publishes the offset.
    collision_geom.fruit_model resolves the root from the size instead.

    Returns None when the prim cannot be measured; the caller then keeps the
    apple model.
    """
    try:
        import omni.usd  # type: ignore
        from pxr import Usd, UsdGeom  # type: ignore
        st = omni.usd.get_context().get_stage()
        prim = st.GetPrimAtPath(_fruit_prim_path(name))
        if not (prim and prim.IsValid()):
            return None
        rng = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        ).ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            return None
        mn, mx = rng.GetMin(), rng.GetMax()
        return [0.5 * float(mx[i] - mn[i]) for i in range(3)]
    except Exception as exc:
        if getattr(args_cli, "diag", False):
            print(f"[FRUIT probe] {name}: {type(exc).__name__}: {exc}")
        return None


def _fruit_scale(name, scene):
    """Spawn scale of a fruit: the scene's when it gives one, else the prim's."""
    if scene.fruit_scale is not None:
        scale = scene.fruit_scale(name)
        if scale is not None:
            return float(scale)
    return _fruit_spawn_scale(name)


def _prime_fruit_geometry(scene):
    """Measure the fruit whose spawn scale the scene gives at that scale; the cache keeps it."""
    if scene.fruit_scale is None:
        return
    for name in RED_APPLE_NAMES:
        if name not in _FRUIT_GEOM and scene.fruit_scale(name) is not None:
            _fruit_geometry(name, _fruit_scale(name, scene))


def _fruit_geometry(name, scale=None):
    """(radius, root->centre) for one fruit prim; measured once, then cached.

    `scale` is the spawn scale to measure at; None reads it from the prim."""
    hit = _FRUIT_GEOM.get(name)
    if hit is not None:
        return hit
    if scale is None:
        scale = _fruit_spawn_scale(name)
    half = _measure_fruit_prim(name)
    if half is None:
        r_apple = collision_geom.APPLE_NOMINAL_RADIUS * scale
        _FRUIT_GEOM[name] = (r_apple, r_apple, "apple(unmeasured)")
    else:
        _FRUIT_GEOM[name] = collision_geom.fruit_model(half, scale)
        if args_cli.diag:
            print(f"[FRUIT probe] {name}: half={[round(v * 1000, 1) for v in half]}mm "
                  f"scale={scale:.2f} -> {_FRUIT_GEOM[name][2]}")
        if _FRUIT_GEOM[name][2] != "apple" and name not in _FRUIT_GEOM_LOGGED:
            _FRUIT_GEOM_LOGGED.add(name)
            radius, dz, _ = _FRUIT_GEOM[name]
            print(f"[FRUIT] {name}: not the apple asset the grasp model assumes "
                  f"(measured half-extents {[round(v * 1000, 1) for v in half]}mm vs the apple's "
                  f"{[round(v * scale * 1000, 1) for v in collision_geom.APPLE_MEASURED_SEMI]}mm) "
                  f"-> grasping it as r={radius * 1000:.1f}mm with its body root taken to be "
                  f"its centre ({dz * 1000:+.1f}mm), not one radius below it")
    return _FRUIT_GEOM[name]


def _apple_support(name, u):
    """The fruit's own radius along a direction, in metres, at its spawn scale.

    The asset is a spheroid (a, a, c) with a ~= 44 mm and c = 52.35 mm at scale
    1, so "the radius" depends on which way you look. Two apples touch when the
    distance between their centres equals the sum of their supports along the
    line joining them: a side-by-side pair meets at about a_i + a_j, a stacked
    pair at c_i + c_j -- 14 mm further apart. Any contact test that compares a
    3-D distance against horizontal semi-axes therefore reads a touching
    vertical pair as clear.
    """
    try:
        half = _measure_fruit_prim(name)
        if half is None:
            r = float(_apple_radius(name))
            return r
        v = np.asarray(u, dtype=np.float64)
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            return float(min(half[0], half[1]))
        v = v / n
        return float(np.sqrt((half[0] * v[0]) ** 2 + (half[1] * v[1]) ** 2
                             + (half[2] * v[2]) ** 2))
    except Exception:
        return float(_apple_radius(name))


def _apple_semi_h(name):
    """The fruit's narrowest horizontal semi-axis, in metres, at its spawn scale.

    The narrowest (43.7 mm at scale 1), while the layout builders take the widest
    (44.6 mm): an aim that must end up inside the fruit wants the smaller number, a
    placement that must never interpenetrate wants the larger (0.9 mm apart). Where a
    direction is available, prefer `_apple_support`.

    `_apple_radius` reports the nominal 50 mm x scale, a conservative envelope for the
    clearance tests. The gap-thread aim needs the opposite: it puts the near finger a
    margin inside the target's surface so an error grazes the target, not the
    neighbour, and with the nominal radius that bias inverts. At spawn scale 0.90 the
    nominal is 45 mm against a measured 39.3 mm horizontal half-extent, so the finger
    would aim 1.7 mm outside the fruit, toward the neighbour; with the "touching"
    layouts' 3 mm skin gap that is the difference between grazing the target and
    entering the neighbour. Falls back to the conservative radius when the prim cannot
    be measured.
    """
    try:
        half = _measure_fruit_prim(name)
        if half is not None:
            return float(min(half[0], half[1]))
    except Exception:
        pass
    return float(_apple_radius(name))


def _apple_radius(name):
    return _fruit_geometry(name)[0]


_SENSOR_FRUIT_READBACK = _FruitReadback(
    names=RED_APPLE_NAMES,
    hidden_threshold=HIDDEN_THRESHOLD,
    radius=_apple_radius,
    detached_names=_detached_names,
    bucket_names=_bucket_names,
)


def _apple_pivot_to_centre(name):
    """Height of the fruit centre above its root (`_apple_world`), along world +Z.

    Equals the radius for the apple asset (its body root sits one radius below
    the fruit centre); 0 for any other fruit, whose body root is taken to be its
    centre (see collision_geom.fruit_model).
    """
    return _fruit_geometry(name)[1]




def _track(env, nm, phase):
    """Diag: where is the grasped apple relative to the gripper? A jump in apple-ee
    distance (or a z drop) localises where the apple slips out of the gripper."""
    aw = _apple_world(env, nm); ar = _w2r(env, aw); ee, _ = _ee_r(env)
    reach = float(np.hypot(ar[0], ar[1]))
    print(f"[track {nm}] {phase:12s} apple_z={aw[2]:.3f} ee_z={ee[2]:.3f} "
          f"apple-ee={np.linalg.norm(ar - ee) * 1000:5.0f}mm "
          f"vz={(ee[2] - ar[2]) * 1000:+5.0f}mm reach={reach * 1000:4.0f}mm")


def _track_phase(env, nm, phase):
    if args_cli.diag:
        _track(env, nm, phase)


def _apply_figure_light():
    """Figure runs only (--figure_light): override the per-reset DR lighting with a
    bright ambient dome plus a key light from behind the robot (the side an external
    figure/video camera looks from), so the subject is front-lit instead of silhouetted
    by the default front-lit DR (sun yaw ~0 = from the +x apple side)."""
    try:
        import omni.usd  # type: ignore
        from pxr import Gf, UsdGeom  # type: ignore
        stage = omni.usd.get_context().get_stage()
    except Exception as e:
        print(f"[FIGLIGHT] unavailable: {type(e).__name__}: {e}")
        return
    if stage is None:
        return

    def _set_attr(path, attr, value):
        p = stage.GetPrimAtPath(path)
        if p and p.IsValid():
            a = p.GetAttribute(attr)
            if a:
                a.Set(value)

    _set_attr("/World/DomeLight", "inputs:intensity", 1500.0)
    _set_attr("/World/DomeLight", "inputs:color", Gf.Vec3f(1.0, 1.0, 1.0))
    _set_attr("/World/SunLight", "inputs:intensity", 5500.0)
    _set_attr("/World/SunLight", "inputs:color", Gf.Vec3f(1.0, 1.0, 1.0))
    sun = stage.GetPrimAtPath("/World/SunLight")
    if sun and sun.IsValid():
        xf = UsdGeom.Xformable(sun)
        if xf:
            rot = (Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 180.0)    # yaw -> from behind (-x)
                   * Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), 0.0)
                   * Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), -55.0))  # pitch -> tilted down
            quat = Gf.Quatd(rot.GetQuat())
            done = False
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    op.Set(quat); done = True; break
            if not done:
                xf.AddOrientOp().Set(quat)
    print("[FIGLIGHT] bright back-light override applied (dome 1500, sun 5500 @ yaw180/pitch-55)")




# --- Local straight-line IK (pinocchio) for the visual-servo approach ------------------
# jmode="identity" at runtime (CuroboClient() with no jmap; server default) => the sim joint
# vector the collector executes (env.step a[:6]) equals the URDF joint vector. So pinocchio IK
# on the same URDF cuRobo uses (piper_no_gripper_description.urdf), TCP = link6 + [0,0,0.13503],
# returns sim joints directly (do not apply ARM_SIGNS). Used only to synthesise a straight
# Cartesian approach line; cuRobo remains the fallback.
_PIN_URDF = _VENDORED_URDF
_PIN_TCP = np.array([0.0, 0.0, 0.13503], dtype=np.float64)
# One curve sample every _VIS_STRIDE for the framing constraint. The curve samples are
# 2 mm apart (single_arc.SAMPLE_M) and the curve is smooth: at 10 mm the area profile
# is already resolved, and every sample costs one FK.
_VIS_STRIDE = 5
_PIN = {"ok": None}


def _pin_ik_ready():
    if _PIN["ok"] is None:
        try:
            import pinocchio as pin
            m = pin.buildModelFromUrdf(_PIN_URDF)
            _PIN.update({"ok": True, "pin": pin, "model": m, "data": m.createData(),
                         "fid": m.getFrameId("link6")})
        except Exception as e:
            print(f"[IK] pinocchio unavailable ({type(e).__name__}: {e}) -> cuRobo approach only")
            _PIN["ok"] = False
    return bool(_PIN["ok"])


def _ik_pose(goal_pos, goal_quat_wxyz, seed_q6, qmin6, qmax6, iters=120, wrist_neutral=False,
             anchor_twist_q=None, twist_weight=50.0, constrained_anchor=False):
    """Damped-least-squares IK: TCP=link6+0.13503 -> (goal_pos, goal_quat_wxyz) in the robot
    base frame. seed_q6 and the return are sim joints (== URDF, jmode=identity). Returns
    (q6, "ok") on success, or (None, reason) where reason is 'no_pinocchio',
    'joint_limit j=N' (a joint pinned at its limit), or 'residual=Xmm/Ydeg' (unreachable).
    When wrist_neutral, a light null-space joint-centering bias on the wrist twist DOF
    (j4=idx3, j6=idx5) keeps the redundant wrist near 0 without moving the TCP, so the solve
    cannot gradually drift onto the counter-rotated branch (j5, the aim/pitch, stays free).

    ``constrained_anchor=True`` selects the experimental arc solver: position
    and orientation tolerances are hard constraints and J4/J6 anchor distance
    is secondary. The default is the damped-least-squares solver described below.

    When ``anchor_twist_q`` is given, regularized least squares penalizes the absolute
    j4/j6 deviation from that reference. Near j5=0 these joints turn about nearly the
    same axis, so an unregularized solve can exchange their rotations without changing
    the task residual and jump to a counter-rotated branch. Penalizing deviation keeps
    all six task degrees of freedom available. Freezing either joint leaves only five
    degrees of freedom for a six-DOF pose and can leave a Cartesian residual; a
    null-space preference alone does not constrain the otherwise equivalent task-space
    solutions across successive waypoints."""
    if not _pin_ik_ready():
        return None, "no_pinocchio"
    if constrained_anchor and anchor_twist_q is not None:
        from constrained_wrist_ik import solve
        return solve(_PIN, _PIN_TCP, np.asarray(goal_pos), _quat_to_R(goal_quat_wxyz),
                     seed_q6, qmin6, qmax6, anchor_twist_q, maxiter=iters)
    pin = _PIN["pin"]; model = _PIN["model"]; data = _PIN["data"]; fid = _PIN["fid"]
    R_goal = _quat_to_R(goal_quat_wxyz)
    goal_pos = np.asarray(goal_pos, dtype=np.float64)
    q = np.asarray(seed_q6, dtype=np.float64).copy()
    for _ in range(int(iters)):
        pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
        M = data.oMf[fid]; p = M.translation + M.rotation @ _PIN_TCP; Rc = M.rotation
        e = np.concatenate([goal_pos - p, pin.log3(R_goal @ Rc.T)])
        if float(np.linalg.norm(e)) < 1e-5:
            break
        pin.computeJointJacobians(model, data, q)
        J6 = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, :6]
        J = np.vstack([J6[:3] - pin.skew(Rc @ _PIN_TCP) @ J6[3:], J6[3:]])
        if anchor_twist_q is not None:
            # Penalize the distance from the seed, not the step. At |j5| ~ 0 the wrist is
            # gimbal-degenerate: j4 and j6 turn about very nearly the same axis, so
            # (j4+d, j6-d) reaches the same TCP pose for any d. The solver is not
            # preferring a rotation, it is indifferent to one, and an iterative solve can
            # therefore drift between equivalent branches. A null-space preference does
            # not constrain the absolute solution across waypoints, while freezing a
            # joint leaves five DOF for a six-DOF task and can leave a Cartesian residual.
            #
            # Regularised least squares biased to the seed:
            #     min ||J dq - e||^2 + lambda ||W (q + dq - q_seed)||^2
            # solved as (J^T J + lambda W^2) dq = J^T e - lambda W^2 (q - q_seed).
            # The twist DOF may still move when the task needs them -- nothing is
            # forbidden -- but they cannot drift for free: leaving the seed costs
            # something the objective can see.
            _ref = np.asarray(anchor_twist_q, dtype=np.float64)
            _w2 = np.zeros(6)
            _w2[3] = _w2[5] = float(twist_weight) ** 2
            _W2 = np.diag(_w2)
            _A = J.T @ J + _W2 + 1e-9 * np.eye(6)
            _b = J.T @ e - _W2 @ (q - _ref)
            dq = np.linalg.solve(_A, _b)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), qmin6, qmax6)
            continue
        if wrist_neutral:
            # On-radial wrist-neutral mode: primary damped-LS task step, plus a light
            # joint-centering secondary objective on the wrist twist DOF (j4=idx3, j6=idx5)
            # projected through the (damped) null space N of J. It nudges the redundant
            # wrist back toward 0 without moving the TCP, so the solve cannot gradually
            # drift onto the counter-rotated j4/j6 branch. Near the wrist singularity (where
            # that branch lives) N opens up and the centering bites; on a well-conditioned
            # pose N ~ 0 so it is a no-op. j5 (aim/pitch) is left free.
            JJT_inv = np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
            dq = J.T @ (JJT_inv @ e)
            q0dot = np.zeros(6)
            q0dot[3] = -0.5 * q[3]
            q0dot[5] = -0.5 * q[5]
            N = np.eye(6) - J.T @ (JJT_inv @ J)
            dq = dq + N @ q0dot
        else:
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.3, 0.3), qmin6, qmax6)
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    M = data.oMf[fid]; p = M.translation + M.rotation @ _PIN_TCP; Rc = M.rotation
    perr = float(np.linalg.norm(goal_pos - p))
    rerr = float(np.linalg.norm(pin.log3(R_goal @ Rc.T)))
    if perr < 2e-3 and rerr < 0.05:
        return q, "ok"
    _pin = np.minimum(q - np.asarray(qmin6), np.asarray(qmax6) - q)   # a pinned joint => singular
    if float(np.min(_pin)) < 1e-3:
        return None, f"joint_limit j={int(np.argmin(_pin)) + 1} residual={perr * 1000:.0f}mm"
    return None, f"residual={perr * 1000:.0f}mm/{np.degrees(rerr):.0f}deg"


def _pin_fk(q6):
    """FK TCP (pos, R) for a sim/URDF joint 6-vector; (None, None) if pinocchio unavailable."""
    if not _pin_ik_ready():
        return None, None
    pin = _PIN["pin"]; model = _PIN["model"]; data = _PIN["data"]; fid = _PIN["fid"]
    q = np.asarray(q6, dtype=np.float64)
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    M = data.oMf[fid]
    # R is a copy: pinocchio hands out a view of data.oMf that the next FK call
    # overwrites, so anything that caches R -- the per-waypoint re-aim does -- would
    # silently see it change under itself.
    R = np.array(M.rotation, dtype=np.float64, copy=True)
    return np.asarray(M.translation, dtype=np.float64) + R @ _PIN_TCP, R


def _ik_arm_only(goal_pos, seed_q6, qmin6, qmax6, iters=60, tol=2e-3):
    """Position-only DLS on j1..j3 with the wrist (j4, j5, j6) frozen at the seed's values.

    The zero-wrist-motion pose for a TCP position: what the tool orientation becomes when
    only the arm moves there. --tune approach_reaim_wrist_budget uses it as the anchor of
    the per-waypoint turn toward the aim, so the wrist's share of a step is bounded from a
    point where it is exactly zero (holding the previous orientation is not that point:
    keeping the tool fixed in the world while j2 and j3 unfold costs j5 their sum).
    Returns the joint vector, or None when the arm alone cannot put the tip there with
    this wrist (near full extension). ``tol`` is the accepted tip residual (2 mm; the
    single-arc curve asks 0.2 mm, its samples are 2 mm apart).
    """
    if not _pin_ik_ready():
        return None
    pin = _PIN["pin"]; model = _PIN["model"]; data = _PIN["data"]; fid = _PIN["fid"]
    goal_pos = np.asarray(goal_pos, dtype=np.float64)
    q = np.asarray(seed_q6, dtype=np.float64).copy()
    lo3 = np.asarray(qmin6, dtype=np.float64)[:3]
    hi3 = np.asarray(qmax6, dtype=np.float64)[:3]
    for _ in range(int(iters)):
        pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
        M = data.oMf[fid]; Rc = M.rotation; p = M.translation + Rc @ _PIN_TCP
        e = goal_pos - p
        if float(np.linalg.norm(e)) < 1e-5:
            break
        pin.computeJointJacobians(model, data, q)
        J6 = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, :6]
        Jp = (J6[:3] - pin.skew(Rc @ _PIN_TCP) @ J6[3:])[:, :3]
        dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-6 * np.eye(3), e)
        q[:3] = np.clip(q[:3] + np.clip(dq, -0.3, 0.3), lo3, hi3)
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    M = data.oMf[fid]; p = M.translation + M.rotation @ _PIN_TCP
    if float(np.linalg.norm(goal_pos - p)) < float(tol):
        return q
    return None


def _straight_ik_line(goal_pos, goal_quat_wxyz, n, servo_mc, seed_q6, qmin6, qmax6, tag="?",
                      wrist_neutral=False, twist_max=0.6, start_quat_wxyz=None,
                      gimbal_anchor_twist_rad=0.0, quat_fn=None, blend_frac=0.35, validator=None):
    """Dense straight Cartesian line (seed TCP)->goal at constant orientation goal_quat (the wrist
    is aimed at the apple from the first frame), plus a decaying perpendicular servo offset
    servo_mc*(1-f) so the apple starts a little off-centre and converges to centre. servo_mc
    is either a synthetic random offset (--approach_servo_offset_m) or, with
    --acquire_center, the ego-camera-measured centering correction. IK per
    waypoint, seeded by the previous. The line starts exactly at the seed's TCP (no mismatch).
    Returns an (T,6) sim-joint array, or None on any waypoint IK failure or a joint-branch jump;
    on failure it prints a one-line reason ([IK] straight fail: ...) so the singularity/branch
    diagnosis is visible in the log (-> caller falls back to cuRobo).
    When wrist_neutral (on-radial pick), each waypoint IK adds the null-space centering bias
    toward j4=0,j6=0 so the damped-LS solve cannot gradually drift onto the twisted wrist branch,
    and any waypoint whose combined twist |j4|+|j6| still exceeds 0.6 rad is hard-rejected
    (return None) so the neutral-gated cuRobo plan() fallback takes the leg instead. The clean
    branch is acquired at waypoint 1 (seeded from the neutral pre-approach) and carried by the
    ordinary previous-waypoint warm-start -- no per-waypoint re-seeding.
    ``start_quat_wxyz`` (--radial_entry only): when given, the per-waypoint goal orientation is
    SLERPed from this quat to goal_quat_wxyz over the same fraction f used for the position lerp,
    instead of holding goal_quat_wxyz constant from waypoint 1 -- the grasp roll/tilt then engages
    gradually across the whole ENTRY->PREGRASP line (late rotation) instead of snapping to it at
    the first of (typically 16) waypoints. None keeps a constant orientation."""
    if not _pin_ik_ready():
        print(f"[IK] straight fail: reason=no_pinocchio apple={tag}", flush=True)
        return None
    start_pos, start_R = _pin_fk(seed_q6)
    if start_pos is None:
        print(f"[IK] straight fail: reason=no_pinocchio apple={tag}", flush=True)
        return None
    start_pos = np.asarray(start_pos, dtype=np.float64)
    goal_pos = np.asarray(goal_pos, dtype=np.float64)
    servo_mc = np.asarray(servo_mc, dtype=np.float64)
    n = max(1, int(n))
    # --approach_camera_pitch: quat_fn(pos) gives the goal orientation per waypoint, so the
    # camera lead decays along the line instead of snapping off at waypoint 1. If the seed's
    # actual orientation is off quat_fn(start) by more than a degree (previous leg not
    # re-aimed, or a reach-fallback tilt) it is blended in over the first blend_frac of the
    # line rather than stepped, which is what a wrist flick looks like to the retimer.
    _blend_n = 0
    _q_start = None
    if quat_fn is not None and start_R is not None:
        _q_start = _R_to_quat_wxyz(start_R)
        if _quat_angle_deg(_q_start, quat_fn(start_pos)) > 1.0:
            _blend_n = max(1, int(round(n * float(blend_frac))))
    traj = []
    q = np.asarray(seed_q6, dtype=np.float64).copy()
    # Gimbal guard. With |j5| near zero the wrist twist DOF are degenerate, so the
    # regularized solve penalizes the absolute j4/j6 deviation from the line seed while
    # retaining all six task DOF. Freezing a joint would leave five DOF for a six-DOF
    # pose and can leave a Cartesian residual. A zero threshold disables the guard.
    #
    # --tune gimbal_guard_wide (default on) widens the guard in two ways:
    #   (a) a caller that passes no threshold inherits args_cli.gimbal_anchor_twist_rad,
    #       so approach, flush and shortfall lines are guarded too, not only the retreat
    #       call sites that pass the knob explicitly;
    #   (b) the window test runs on the seed of every waypoint, not only at the line
    #       start: a leg that starts with |j5| above the window can cross it mid-line,
    #       where the j4/j6 trade happens. The anchor engages at the first waypoint inside
    #       the window and stays to the end of the line.
    # Off, the window is tested once, on the line seed, with the caller's threshold.
    _wide = bool(getattr(args_cli, "gimbal_guard_wide", False))
    if _wide and float(gimbal_anchor_twist_rad) <= 0.0:
        gimbal_anchor_twist_rad = float(getattr(args_cli, "gimbal_anchor_twist_rad", 0.0))
    _thr = float(gimbal_anchor_twist_rad)
    _freeze = _thr > 0.0 and abs(float(q[4])) < _thr
    _anchor = q.copy() if _freeze else None
    if _freeze:
        print(f"[IK] gimbal: |j5|={abs(float(q[4])):.3f}rad -> j4/j6 anchored for {tag}",
              flush=True)
    _j4_0 = float(q[3])
    _j6_0 = float(q[5])
    _drift_said = False
    for i, f in enumerate(np.linspace(1.0 / n, 1.0, n)):
        if _wide and _thr > 0.0 and _anchor is None and abs(float(q[4])) < _thr:
            _anchor = q.copy()
            print(f"[IK] gimbal: |j5|={abs(float(q[4])):.3f}rad at waypoint {i + 1}/{n} "
                  f"-> j4/j6 anchored for {tag}", flush=True)
        pos = start_pos + f * (goal_pos - start_pos) + (1.0 - f) * servo_mc
        if quat_fn is not None:
            goal_q_i = quat_fn(pos)
            if i < _blend_n and _q_start is not None:
                goal_q_i = _quat_slerp(_q_start, goal_q_i, (i + 1) / float(_blend_n))
        else:
            goal_q_i = (goal_quat_wxyz if start_quat_wxyz is None
                        else _quat_slerp(start_quat_wxyz, goal_quat_wxyz, float(f)))
        q_new, reason = _ik_pose(pos, goal_q_i, q, qmin6, qmax6,
                                 wrist_neutral=wrist_neutral, anchor_twist_q=_anchor)
        if q_new is None:
            print(f"[IK] straight fail: reason={reason} apple={tag} waypoint={i + 1}/{n}",
                  flush=True)
            return None
        if wrist_neutral:
            # Hard-reject: an on-radial straight leg must keep the wrist centred. If the twist
            # DOF still sum past twist_max rad the null-space bias could not hold the neutral
            # branch -> bail so the neutral-gated cuRobo plan() fallback takes this leg. (The
            # per-step branch_jump guard below still blocks a real mid-line wrist swing even when
            # twist_max is relaxed for the offset-free on-radial transition line.)
            _tw = abs(float(q_new[3])) + abs(float(q_new[5]))
            if _tw > float(twist_max):
                print(f"[IK] straight fail: reason=wrist_twist tw={_tw:.2f} apple={tag} "
                      f"waypoint={i + 1}/{n}", flush=True)
                return None
        if traj and float(np.max(np.abs(q_new - traj[-1]))) > 0.5:   # IK branch jump -> reject
            _dq = float(np.max(np.abs(q_new - traj[-1])))
            print(f"[IK] straight fail: reason=branch_jump dq={_dq:.2f} apple={tag} "
                  f"waypoint={i + 1}/{n}", flush=True)
            return None
        _cap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
        _d4 = float(q_new[3]) - _j4_0
        _d6 = float(q_new[5]) - _j6_0
        if _cap > 0.0 and max(abs(_d4), abs(_d6)) > _cap:
            # Hard cap (--tune wrist_excursion_max_rad) on both twist joints: the
            # per-waypoint branch_jump test above (0.5 rad) does not see a large turn spread
            # over tens of waypoints, and a cap on j4 alone would only push the trade onto j6.
            # A line that turns either past the cap is rejected here; the cuRobo fallback
            # then plans under the same cap or fails the rung.
            print(f"[IK] straight fail: reason=twist_drift j4={np.degrees(_d4):+.0f}deg "
                  f"j6={np.degrees(_d6):+.0f}deg apple={tag} waypoint={i + 1}/{n}", flush=True)
            return None
        if not _drift_said and abs(float(q_new[3]) - _j4_0) > 0.5:
            # Diagnostic (cap off): counted, not rejected.
            print(f"[IK] twist_drift: j4 moved {np.degrees(float(q_new[3]) - _j4_0):+.0f}deg "
                  f"from the line start by waypoint {i + 1}/{n} for {tag}", flush=True)
            _drift_said = True
        traj.append(q_new); q = q_new
    result = np.asarray(traj, dtype=np.float64)
    if validator is not None:
        reason = validator(np.vstack([seed_q6, result]), tag)
        if reason is not None:
            print(f"[IK] straight fail: reason=world_collision {reason}", flush=True)
            return None
    return result


def _tip_backtrack_mm(traj):
    """How far the tip moves backward along its own start->end direction, in mm, summed.

    A single clean arc never goes backward. Backtracking is the one shape defect the
    camera-led goal can introduce: pitching the goal up changes the pose cuRobo solves
    for, and on a folded reach its solution can loop -- in an open-loop imitation dataset
    that is a demonstration that teaches the arm to undo its own motion.
    """
    if not _pin_ik_ready():
        return 0.0
    P = np.asarray(traj, dtype=np.float64)
    if P.ndim != 2 or len(P) < 3:
        return 0.0
    step = max(1, len(P) // 60)
    pts = []
    for i in range(0, len(P), step):
        pos, _ = _pin_fk(P[i])
        if pos is None:
            return 0.0
        pts.append(pos)
    pts = np.asarray(pts, dtype=np.float64)
    d = pts[-1] - pts[0]
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return 0.0
    s = (pts - pts[0]) @ (d / n)
    ds = np.diff(s)
    return float(-np.sum(ds[ds < 0]) * 1000.0)


def _reaim_leg(traj, quat_fn, qmin6, qmax6, tag="?", blend_frac=0.35, wrist_neutral=False,
               twist_max=0.9, step_rad=0.03, rate=1.0, wrist_budget=False,
               tcp_positions=None, aim_from=None, fruit=None,
               vis_fruit=None, vis_radius=0.0, vis_camera=None):
    """Re-orient a cuRobo joint path per waypoint, keeping its TCP position path.

    cuRobo interpolates in joint space between start and goal, so the wrist orientation
    along a gross leg is whatever the optimiser produced, and the target may enter the ego
    frame only late in PRE_APPROACH. Correcting the goal pose alone does not fix that and
    makes the next leg start with a step. This keeps every TCP position of the plan and
    re-solves the orientation at each sub-sampled waypoint with local IK: SLERP from the
    plan's own orientation onto quat_fn(pos), starting at the first waypoint, over a span
    long enough that the wrist never turns faster than the arm's leading joint (so the
    section retimer never slows the arm for it), then hold the aim to the end. Where the
    full aim is not yet reachable (arm still folded near home) the waypoint takes the
    largest fraction of the turn IK can solve, monotonically. The goal was planned with
    quat_fn(goal), so the next leg attaches without a step. Sub-sampled to step_rad; the
    section retimer re-densifies at its own cap.

    ``wrist_budget`` (--tune approach_reaim_wrist_budget): the schedule above bounds the
    wrist only on its opening ramp; once f reaches 1 the exact aim is held whatever wrist
    speed it takes, and since the section retimer is L-infinity the whole arm is slowed
    wherever j4/j5/j6 out-move the leading joint. With the budget on, a waypoint accepts
    the exact aim only if max|dj4,dj5,dj6| <= rate * max|dj1,dj2,dj3|; otherwise it takes
    the largest fraction of the SLERP from the zero-wrist-motion orientation (the arm
    re-solved for the same TCP position with the wrist frozen, _ik_arm_only) toward the
    aim that respects the bound. Anchored on where the wrist actually is, so a waypoint
    that could not turn is not caught up in one step at the next.

    Returns (traj, "ok ...") or (None, reason). The caller keeps the original plan on any
    failure: an unaimed leg is the plain cuRobo leg.

    ``tcp_positions`` replaces the reference positions for the single arc
    (--tune approach_single_arc) only. Keep every curve sample, use the same monotone
    orientation acquisition, and require full aim from ``aim_from`` (E) through the
    grasp. Other callers omit both arguments and keep the plan's own positions. With
    ``wrist_budget`` as well, the budgeted schedule runs on the curve samples and the
    aim is forced exact from ``aim_from`` on (a miss there rejects the curve, as in the
    unbudgeted schedule).

    ``fruit`` (the centre, robot frame) enables --tune approach_aim_floor_deg on either
    schedule: while the kept orientation still points below the centre by more than the
    floor (the ego blind zone: the start of every pick, the level tool 10-20 deg under a
    fruit above it) the turn advances at approach_aim_floor_rate times the arm's step
    instead of the schedule's pace, so the fruit enters the picture within the first
    centimetres. Off (the default -90) = the schedule's own pace.

    ``vis_fruit`` / ``vis_radius`` (--tune single_arc_visibility, passed only by
    ``_single_arc_approach``) apply the criterion "once it has appeared it must not leave"
    to the wrist as well as to the curve. Episodes that start high inside the hedge come
    down almost vertically; there the tip advances a couple of millimetres per waypoint, so
    any turn costs more than ``rate`` times the arm's step and the budget freezes the wrist
    while j2+j3 unfold and tip the tool nose down. A nose-down tilt of about 40 deg swings
    the ego axis (already 27.67 deg down) to ~67 and puts the top of the picture ~49 deg
    below the horizon, well under a fruit 15-20 deg down. So from the first waypoint where
    the fruit touches the picture, a pose that would drop it out of frame overrides the
    budget: the wrist takes the whole turn toward the aim, or the largest part the guards
    allow (the levelled tool keeps the fruit in frame; see _reaim_leg_budgeted). When the
    tool is already level the fruit never leaves and the floor never fires.
    """
    if not _pin_ik_ready():
        return None, "no_pinocchio"
    P = np.asarray(traj, dtype=np.float64)
    if P.ndim != 2 or len(P) < 3:
        return None, "short"
    seg = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    stride = max(1, int(np.ceil(float(step_rad) / max(float(np.max(seg)), 1e-9))))
    idx = list(range(0, len(P), stride if tcp_positions is None else 1))
    if idx[-1] != len(P) - 1:
        idx.append(len(P) - 1)
    P = P[idx]
    n = len(P)
    if n < 3:
        return None, "short_after_subsample"
    seg = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    s_arc = np.concatenate([[0.0], np.cumsum(seg)])
    S = max(float(s_arc[-1]), 1e-9)
    poses = [_pin_fk(P[i]) for i in range(n)]
    if any(pos is None for pos, _ in poses):
        return None, "fk_failed"
    own = [_R_to_quat_wxyz(R) for (_, R) in poses]
    if tcp_positions is not None:
        positions = np.asarray(tcp_positions, dtype=np.float64)
        if positions.shape != (n, 3):
            return None, "curve_shape_mismatch"
        # The single-arc curve changes the arm plane at a given reference fraction.
        # Transport the reference orientation with that plane before blending
        # toward the unchanged camera aim. Otherwise a lateral target demands
        # off-plane wrist twist right at the folded home joint limits.
        for i in range(n):
            yaw_delta = (np.arctan2(positions[i, 1], positions[i, 0])
                         - np.arctan2(poses[i][0][1], poses[i][0][0]))
            own[i] = _qmul(_axis_angle_quat(np.array([0., 0., 1.]), yaw_delta), own[i])
        poses = [(positions[i], poses[i][1]) for i in range(n)]
    aims = [quat_fn(pos) for (pos, _) in poses]
    if wrist_budget:
        # On the single arc (tcp_positions) the budget runs on the curve samples with the
        # curve's own acceptance (0.2 mm tip residual, 0.15 rad step) and the arc's
        # contract that the aim is exact from E (aim_from) through the grasp.
        # With no visibility constraint no vis_* keyword is passed, so the call keeps
        # exactly the arguments of the unconstrained schedule.
        _vis_kw = ({} if vis_fruit is None
                   else {"vis_fruit": vis_fruit, "vis_radius": vis_radius,
                         **({} if vis_camera is None else {"vis_camera": vis_camera})})
        return _reaim_leg_budgeted(P, poses, aims, seg, qmin6, qmax6,
                                   wrist_neutral=wrist_neutral, twist_max=twist_max, rate=rate,
                                   aim_from=aim_from, curve=(tcp_positions is not None),
                                   fruit=fruit, **_vis_kw)
    # The turn starts at the first waypoint, not where the full aim first becomes reachable:
    # out of the folded home pose the aimed wrist is unreachable for the first part of the
    # leg, and waiting would finish the rotation near the end, where the fruit is in frame
    # anyway. The schedule spreads the turn over an arclength long enough that the wrist never
    # turns faster than the arm's leading joint, and each waypoint takes the largest fraction
    # IK can solve, never less than the previous one's, so the wrist turns one way only.
    # rate = how much faster than the arm's leading joint the wrist may turn. 1.0 keeps the
    # turn inside the arm's motion (the section retimer never slows the leg for it), but on a
    # long reach the fruit then enters the frame only late. Above 1 the turn finishes sooner;
    # the retimer may stretch the leg, which by the criterion costs nothing (more frames with
    # the fruit in view, arm still moving).
    rot0 = float(np.radians(_quat_angle_deg(own[1], aims[1])))
    span = float(np.clip(max(float(blend_frac), rot0 / (S * max(float(rate), 1e-3))),
                         1e-3, 1.0))
    out = [P[0].copy()]
    q = P[0].copy()
    j4_0, j6_0 = float(q[3]), float(q[5])
    cap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
    _arc_cal = getattr(args_cli, 'single_arc_calibration_data', None) if tcp_positions is not None else None
    _arc_half_range = (np.asarray(_arc_cal['wrist_range_rad']) / 2 if _arc_cal else None)
    floor_deg = float(getattr(args_cli, "approach_aim_floor_deg", -90.0))
    floor_rate = max(float(getattr(args_cli, "approach_aim_floor_rate", 3.0)), 1e-3)
    floor_on = fruit is not None and floor_deg > -89.0
    vis_on = vis_fruit is not None and float(vis_radius or 0.0) > 0.0
    vis_seen = False
    n_vis = 0
    n_floor = 0
    f_prev = 0.0
    k_full = None
    # Same persistent anchor as straight IK, scoped to this candidate curve.
    # Failed trial orientations must never become the reference for later trials.
    _arc_anchor = None
    _arc_anchor_i = None
    _arc_thr = (float(getattr(args_cli, "gimbal_anchor_twist_rad", 0.0))
                if tcp_positions is not None
                and bool(getattr(args_cli, "single_arc_gimbal_guard", False))
                and bool(getattr(args_cli, "gimbal_guard_wide", False)) else 0.0)
    for i in range(1, n):
        if _arc_anchor is None and _arc_thr > 0.0 and abs(float(q[4])) < _arc_thr:
            _arc_anchor = q.copy()
            _arc_anchor_i = i
        f_want = max(f_prev, float(np.clip(float(s_arc[i]) / max(span * S, 1e-9), 0.0, 1.0)))
        if vis_on and vis_seen:
            # The fruit has already appeared, and by clause A of the criterion it must not leave
            # again: if the pose the schedule would keep renders it invisible, ask for the whole
            # turn toward the aim (same rule as the budgeted planning, see the docstring). Here it
            # stays a strong preference: the fallback fractions below can lower f_want if the IK
            # does not solve. The autocollector profile turns approach_reaim_wrist_budget on, so it
            # runs the budgeted version.
            held = aims[i] if f_prev >= 1.0 else _quat_slerp(own[i], aims[i], f_prev)
            if not _pose_frames_fruit(poses[i][0], _quat_to_R(held), vis_fruit, vis_radius, vis_camera):
                f_want = 1.0
                n_vis += 1
        if floor_on:
            # --tune approach_aim_floor_deg: the orientation the schedule would keep here
            # still points below the centre by more than the floor -> advance the turn at
            # floor_rate times the arm's step (the schedule's own pace is rate times it).
            held = aims[i] if f_prev >= 1.0 else _quat_slerp(own[i], aims[i], f_prev)
            if _tool_lead_deg(poses[i][0], _quat_to_R(held), fruit) < floor_deg:
                f_want = max(f_want, min(1.0, f_prev + floor_rate * float(seg[i - 1])
                                         / max(rot0, 1e-6)))
                n_floor += 1
        q_new = None
        reason = "no_ik"
        for f in (f_want, 0.75 * f_want + 0.25 * f_prev, 0.5 * (f_want + f_prev),
                  0.25 * f_want + 0.75 * f_prev, f_prev):
            if aim_from is not None and i >= aim_from and f < 1.0 - 1e-9:
                reason = "curve_aim_not_acquired_at_entry"
                continue
            goal_q = aims[i] if f >= 1.0 else _quat_slerp(own[i], aims[i], f)
            cand, why = _ik_pose(poses[i][0], goal_q, q, qmin6, qmax6,
                                 wrist_neutral=wrist_neutral,
                                 **({"anchor_twist_q": _arc_anchor, "constrained_anchor": True}
                                    if _arc_anchor is not None else {}))
            if cand is None:
                if why.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
                    return None, f"{why} at waypoint {i}/{n - 1}"
                reason = why
                continue
            if float(np.max(np.abs(cand - q))) > 0.5:
                reason = f"branch_jump dq={float(np.max(np.abs(cand - q))):.2f}"
                continue
            if tcp_positions is not None:
                # The ordinary 2-mm IK acceptance could introduce a visible kink
                # at E. The single-arc curve has a stricter 0.2-mm tip residual and a
                # smaller joint jump budget at its <=2-mm Cartesian samples.
                residual = float(np.linalg.norm(_pin_fk(cand)[0] - positions[i]))
                if residual > 0.0002 or float(np.max(np.abs(cand - q))) > 0.15:
                    reason = f"curve_residual_or_jump tip_mm={residual * 1000:.3f}"
                    continue
                if (_arc_cal is not None and
                        _quat_angle_deg(_R_to_quat_wxyz(_pin_fk(cand)[1]), goal_q) > .1):
                    reason = 'curve_orientation_residual'
                    continue
            if wrist_neutral and abs(float(cand[3])) + abs(float(cand[5])) > float(twist_max):
                reason = "wrist_twist"
                continue
            if (_arc_half_range is not None
                    and np.any(np.abs(cand[[3, 5]] - [j4_0, j6_0]) > _arc_half_range)):
                reason = 'calibrated_wrist_envelope'
                continue
            if cap > 0.0 and max(abs(float(cand[3]) - j4_0), abs(float(cand[5]) - j6_0)) > cap:
                reason = "twist_drift"
                continue
            q_new, f_prev = cand, float(f)
            if f_prev >= 1.0 and k_full is None:
                k_full = i
            break
        if q_new is None:
            return None, f"{reason} at waypoint {i}/{n - 1}"
        out.append(q_new)
        q = q_new
        if vis_on and not vis_seen:
            _p_kept, _R_kept = _pin_fk(q_new)
            if _p_kept is not None and _pose_frames_fruit(_p_kept, _R_kept, vis_fruit, vis_radius, vis_camera):
                vis_seen = True
    aimed = "never" if k_full is None else f"{k_full}/{n - 1}"
    return (np.asarray(out, dtype=np.float64),
            f"ok aimed_from={aimed} f_end={f_prev:.2f} span={span:.2f} n={n}"
            + (f" floor={n_floor}" if floor_on else "")
            + (f" gimbal_anchor_at={_arc_anchor_i}" if _arc_thr > 0.0 else "")
            + (f" vis_floor={n_vis}" if vis_on else ""))


def _reaim_leg_budgeted(P, poses, aims, seg, qmin6, qmax6, wrist_neutral=False,
                        twist_max=0.9, rate=1.0, aim_from=None, curve=False, fruit=None,
                        vis_fruit=None, vis_radius=0.0, vis_camera=None):
    """The wrist-budgeted re-aim (--tune approach_reaim_wrist_budget); see _reaim_leg.

    P are the sub-sampled cuRobo waypoints, poses their FK (pos, R), aims the target
    orientation at each, seg cuRobo's own L-infinity joint step between them (what the
    section retimer times the un-aimed leg on). Per waypoint the kept pose may step
    (L-infinity over the six joints) at most ``rate * max(seg, arm step with the wrist
    still)``: on the arm-led plans cuRobo mostly produces this is
    max|dj4,dj5,dj6| <= rate * max|dj1,dj2,dj3|. cuRobo's own step is the floor, so the
    re-aimed segment never costs the retimer more than ``rate`` times the un-aimed one,
    also where cuRobo's plan is wrist-led (a low fruit near the base folds j2 and j3 the
    same way and j5 must undo both; a budget floored on the arm would let the tool drift
    off the aim there). A pose costs its whole step, arm included: a wrist turn moves the
    tip and the arm has to undo that.
    The exact aim is solved first and taken whole if it fits. Otherwise the wrist moves
    toward the aim's joint values by the largest fraction whose kept pose fits (the arm
    re-solved for the same TCP position with that wrist, _ik_arm_only; bisection, five
    rounds); the wrist held still always fits. The anchor is the wrist's own joint values
    (the zero-wrist-motion orientation), not the previous world orientation: holding the
    tool fixed in the world while j2 and j3 unfold already costs j5 their sum, so a step
    anchored there could never respect the bound. Where the exact aim is out of reach
    (folded near home, joint limits) the wrist heads for the largest reachable fraction.
    The shared acceptance rules (branch jump, wrist twist, j4/j6 excursion cap) apply to
    every kept pose; a waypoint the arm cannot reach with any part of the turn keeps the
    wrist still (``frozen``), and only if even that fails is the previous orientation held
    over budget (``over``).

    ``aim_from`` / ``curve`` (--tune approach_single_arc): on the arc every sample is the
    commanded tip curve, so the kept pose must sit on it to 0.2 mm and step at most
    0.15 rad (the arc's own acceptance, see _reaim_leg), and from sample ``aim_from``
    (E, the start of the radial line) the exact aim is mandatory: the budget does not
    clip it, and a waypoint where it cannot be solved rejects the curve
    (``curve_aim_not_acquired_at_entry``) instead of carrying a lag into the grasp.
    Before E the rate is floored by arrival: at every sample the turn still owed to the
    aim is set against the reference budget left to E, and the wrist may take that pace
    if ``rate`` is slower (``rate_to_entry`` in the diagnostic is the maximum taken). So
    ``rate`` is the pace with slack, never a reason to reach E off-aim. Before E the
    elevation floor (approach_aim_floor_deg) raises the pace only with --tune
    single_arc_aim_floor; by default it is inert there (``floor`` in the diagnostic still
    counts the samples below it).
    """
    n = len(P)
    rate = max(float(rate), 1e-3)
    cap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
    tip_tol = 2e-4 if curve else 2e-3
    jump_max = 0.15 if curve else 0.5
    aim_from = None if aim_from is None else int(aim_from)
    floor_deg = float(getattr(args_cli, "approach_aim_floor_deg", -90.0))
    floor_rate = max(float(getattr(args_cli, "approach_aim_floor_rate", 3.0)), 1e-3)
    floor_on = fruit is not None and floor_deg > -89.0
    arc_floor = bool(getattr(args_cli, "single_arc_aim_floor", False))
    hold_free = bool(getattr(args_cli, "approach_reaim_hold_free", False))
    # --tune single_arc_visibility: the criterion "once it has appeared it does not leave
    # again" holds on the wrist too, not just on the shape of the curve. See _reaim_leg: on
    # the initial descent the budget freezes the wrist and the arm unfolding tips the tool
    # nose down, far enough to throw the fruit past the top edge.
    vis_on = vis_fruit is not None and float(vis_radius or 0.0) > 0.0
    vis_seen = False
    n_vis = 0
    n_floor = 0
    n_hold = 0
    own = np.asarray(seg, dtype=np.float64)
    own_typical = max(float(np.median(own)), 1e-9)
    out = [P[0].copy()]
    q = P[0].copy()
    j4_0, j6_0 = float(q[3]), float(q[5])
    _arc_cal = getattr(args_cli, 'single_arc_calibration_data', None) if curve else None
    _arc_half_range = (np.asarray(_arc_cal['wrist_range_rad']) / 2 if _arc_cal else None)
    n_led = 0
    ratio_max = 0.0
    slow_max = 0.0
    k_full = None
    alpha = 0.0
    n_over = 0
    n_frozen = 0
    n_partial = 0
    rate_eff_max = rate
    _arc_anchor = None
    _arc_anchor_i = None
    _arc_thr = (float(getattr(args_cli, "gimbal_anchor_twist_rad", 0.0))
                if curve and bool(getattr(args_cli, "single_arc_gimbal_guard", False))
                and bool(getattr(args_cli, "gimbal_guard_wide", False)) else 0.0)

    def _twist_guard(cand):
        if (_arc_half_range is not None
                and np.any(np.abs(cand[[3, 5]] - [j4_0, j6_0]) > _arc_half_range)):
            return 'calibrated_wrist_envelope'
        if wrist_neutral and abs(float(cand[3])) + abs(float(cand[5])) > float(twist_max):
            return "wrist_twist"
        if cap > 0.0 and max(abs(float(cand[3]) - j4_0), abs(float(cand[5]) - j6_0)) > cap:
            return "twist_drift"
        return None

    def _guard(cand):
        if float(np.max(np.abs(cand - q))) > jump_max:
            return f"branch_jump dq={float(np.max(np.abs(cand - q))):.2f}"
        return _twist_guard(cand)

    def _solve_target(pos, quat):
        # The target may be far (the wrist lags the aim by design); it is clipped below,
        # so only the branch guards apply here, not the per-step jump test.
        cand, why = _ik_pose(pos, quat, q, qmin6, qmax6, wrist_neutral=wrist_neutral,
                             **({"anchor_twist_q": _arc_anchor, "constrained_anchor": True}
                                if _arc_anchor is not None else {}))
        if cand is None:
            return None, why
        if curve:
            residual = float(np.linalg.norm(_pin_fk(cand)[0] - pos))
            if residual > tip_tol:
                return None, f"curve_residual tip_mm={residual * 1000:.3f}"
            if (_arc_cal is not None and
                    _quat_angle_deg(_R_to_quat_wxyz(_pin_fk(cand)[1]), quat) > .1):
                return None, 'curve_orientation_residual'
        g = _twist_guard(cand)
        return (None, g) if g is not None else (cand, "ok")

    for i in range(1, n):
        pos_i = poses[i][0]
        if _arc_anchor is None and _arc_thr > 0.0 and abs(float(q[4])) < _arc_thr:
            _arc_anchor = q.copy()
            _arc_anchor_i = i
        q_fw = _ik_arm_only(pos_i, q, qmin6, qmax6, tol=tip_tol)
        # 1. Where the wrist wants to go: the exact aim, or the largest reachable fraction
        #    of the turn toward it from the zero-wrist-motion orientation.
        target, reason = _solve_target(pos_i, aims[i])
        if reason.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
            return None, f"{reason} at waypoint {i}/{n - 1}"
        exact = target is not None
        frac = 1.0
        forced = aim_from is not None and i >= aim_from
        if forced and not exact:
            return None, f"curve_aim_not_acquired_at_entry {reason} at waypoint {i}/{n - 1}"
        if target is None:
            n_partial += 1
            anchor = _R_to_quat_wxyz(_pin_fk(q_fw if q_fw is not None else q)[1])
            lo, hi = 0.0, 1.0
            for _ in range(4):
                mid = 0.5 * (lo + hi)
                c, _w = _solve_target(pos_i, _quat_slerp(anchor, aims[i], mid))
                if _w.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
                    return None, f"{_w} at waypoint {i}/{n - 1}"
                if c is not None:
                    target, lo = c, mid
                else:
                    hi = mid
            frac = lo
            if target is None:
                if q_fw is not None and _guard(q_fw) is None:
                    target = q_fw
                else:
                    return None, f"{reason} at waypoint {i}/{n - 1}"
        # 2. The budget: this segment may cost the retimer at most ``rate`` times what the
        #    un-aimed one costs (cuRobo's own L-infinity step, or the arm's own need with
        #    the wrist still, whichever is larger). A pose's cost is its whole L-infinity
        #    step -- wrist and the arm's compensation for the tip motion the turn makes --
        #    so the budget buys the largest fraction of the wrist's turn whose kept pose
        #    still fits (bisection, 5 rounds); the wrist held still (q_fw) always fits.
        arm_fw = (float(np.max(np.abs(q_fw[:3] - q[:3]))) if q_fw is not None
                  else float(own[i - 1]))
        rate_i = rate
        if floor_on:
            # --tune approach_aim_floor_deg: with the wrist held still the tool would point
            # below the centre by more than the floor -> this step may spend floor_rate
            # times the arm's step on the turn (see _reaim_leg).
            _R_still = _pin_fk(q_fw if q_fw is not None else q)[1]
            if _tool_lead_deg(pos_i, _R_still, fruit) < floor_deg:
                rate_i = max(rate_i, floor_rate)
                n_floor += 1
        if aim_from is not None and i < aim_from:
            # The arc's contract is the exact aim at E. "Never faster than the arm" alone does not
            # get there: with rate=1 an arc can arrive well short of the aim, and the forced aim at E
            # is then a jump. So before E the rate is floored by what arriving needs (the turn still
            # owed against the reference budget left to E), re-evaluated at every sample; with slack
            # the wrist stays at the arm's pace.
            owed = float(np.max(np.abs(target - q)))
            left = float(np.sum(own[i - 1:aim_from]))
            if left > 1e-9:
                # The floor's pace does not survive here unless --tune single_arc_aim_floor
                # is on: keeping it lets the wrist chase the local aim while the arm is
                # still folded, with several times the net turn of j5 travel before E --
                # the arm's own unfolding brings the tool up for free -- and the turn it
                # has to undo lands at E as a forced ramp that stalls the tip.
                rate_i = max(rate_i if arc_floor else rate, owed / left)
                rate_eff_max = max(rate_eff_max, rate_i)
        budget = rate_i * max(float(own[i - 1]), arm_fw) * (1.0 + 1e-3) + 1e-6
        if hold_free:
            # --tune approach_reaim_hold_free: keeping the tool pointing where it already points
            # in the world is not aiming, so it must not compete with the aim for the budget.
            # Unfolding j2 and j3 out of home turns the tool by their sum (up to twice the leading
            # joint), so a ceiling of rate x leading joint cannot even pay for holding: the tool
            # tips over with the arm and then has to turn back. Floor the budget on what holding
            # costs, so ``rate`` bounds only the extra turn the aim asks for.
            q_hold, _hold_why = _solve_target(pos_i, _R_to_quat_wxyz(_pin_fk(q)[1]))
            if _hold_why.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
                return None, f"{_hold_why} at waypoint {i}/{n - 1}"
            if q_hold is not None:
                hold_cost = float(np.max(np.abs(q_hold - q))) * (1.0 + 1e-3) + 1e-6
                if hold_cost > budget:
                    budget = hold_cost
                    n_hold += 1
        if vis_on and vis_seen and not forced:
            # Visibility floor. The fruit has already appeared; if the pose the budget concedes
            # would render it invisible (less area than the segmenter asks for, in a frame eroded
            # by the model's error bar: see _pose_frames_fruit), the time budget stops commanding.
            # Turning toward the aim brings the tool level, and the level tool keeps the fruit in frame.
            _q_hold_vis = q_fw if (q_fw is not None and _guard(q_fw) is None) else q
            if not _pose_frames_fruit(*_pin_fk(_q_hold_vis), vis_fruit, vis_radius, vis_camera):
                def _wrist_at(frac):
                    if frac >= 1.0 - 1e-9:
                        return target
                    seed = q.copy()
                    seed[3:] = q[3:] + frac * (target[3:] - q[3:])
                    return _ik_arm_only(pos_i, seed, qmin6, qmax6, tol=tip_tol)

                # When it fires, the wrist takes the largest turn toward the aim that the guards
                # (0.15 rad branch jump, neutral twist, j4/j6 excursion) allow. The smallest fraction
                # that puts the fruit back in frame is not enough: the executed state lags the command
                # by enough pixels that a plan keeping the minimum area in frame by the optical model
                # can still lose the fruit from the recorded boxes. The levelled tool (the aim) is the
                # pose the fruit does not leave.
                _best_vis = target if _guard(target) is None else None
                if _best_vis is None:
                    _lo, _hi = 0.0, 1.0
                    for _ in range(5):
                        _mid = 0.5 * (_lo + _hi)
                        _c = _wrist_at(_mid)
                        if _c is not None and _guard(_c) is None:
                            _best_vis, _lo = _c, _mid
                        else:
                            _hi = _mid
                if _best_vis is not None:
                    _need = float(np.max(np.abs(_best_vis - q))) * (1.0 + 1e-3) + 1e-6
                    if _need > budget:
                        budget = _need
                        n_vis += 1
        dw = target[3:] - q[3:]
        q_new = None
        if forced:
            # From E on the arc's contract holds: the exact aim, whatever it costs the
            # retimer -- the budget has had the whole curve to get the wrist there.
            why = _guard(target)
            if why is not None:
                return None, f"curve_aim_not_acquired_at_entry {why} at waypoint {i}/{n - 1}"
            q_new = target
            alpha = 1.0
        elif float(np.max(np.abs(target - q))) <= budget and _guard(target) is None:
            q_new = target
            alpha = frac
        else:
            best, lo, hi = None, 0.0, 1.0
            for _ in range(5):
                mid = 0.5 * (lo + hi)
                seed = q.copy()
                seed[3:] = q[3:] + mid * dw
                c = _ik_arm_only(pos_i, seed, qmin6, qmax6, tol=tip_tol)
                if (c is not None and _guard(c) is None
                        and float(np.max(np.abs(c - q))) <= budget):
                    best, lo = c, mid
                else:
                    hi = mid
            if best is not None:
                q_new = best
                alpha = frac * lo
            elif q_fw is not None and _guard(q_fw) is None:
                n_frozen += 1
                q_new = q_fw
                alpha = 0.0
            else:
                n_over += 1
                hold = _R_to_quat_wxyz(_pin_fk(q)[1])
                c, why = _solve_target(pos_i, hold)
                if c is None:
                    return None, f"{why} at waypoint {i}/{n - 1}"
                why = _guard(c)
                if why is not None:
                    return None, f"{why} at waypoint {i}/{n - 1}"
                q_new = c
                alpha = 0.0
        d = np.abs(q_new - q)
        r = float(np.max(d[3:])) / max(float(np.max(d[:3])), 1e-9)
        ratio_max = max(ratio_max, min(r, 99.0))
        # The re-aimed segment against the un-aimed one, as the retimer will see them (the
        # sub-sampling's short tail segment is not a slowdown, so it is floored).
        slow_max = max(slow_max, float(np.max(d)) / max(float(own[i - 1]), 0.5 * own_typical))
        if r > 1.0 + 1e-6:
            n_led += 1
        if exact and alpha >= 1.0 - 1e-9 and k_full is None:
            k_full = i
        out.append(q_new)
        q = q_new
        if vis_on and not vis_seen:
            _p_kept, _R_kept = _pin_fk(q_new)
            if _p_kept is not None and _pose_frames_fruit(_p_kept, _R_kept, vis_fruit, vis_radius, vis_camera):
                vis_seen = True
    aimed = "never" if k_full is None else f"{k_full}/{n - 1}"
    return (np.asarray(out, dtype=np.float64),
            f"ok aimed_from={aimed} alpha_end={alpha:.2f} wrist_led={n_led}/{n - 1} "
            f"ratio_max={ratio_max:.2f} slow_max={slow_max:.2f} partial={n_partial} "
            f"frozen={n_frozen} over={n_over} n={n}"
            + (f" rate_to_entry={rate_eff_max:.2f}" if aim_from is not None else "")
            + (f" floor={n_floor}" if floor_on else "")
            + (f" hold_floor={n_hold}" if hold_free else "")
            + (f" gimbal_anchor_at={_arc_anchor_i}" if _arc_thr > 0.0 else "")
            + (f" vis_floor={n_vis}" if vis_on else ""))


def _pin_tip_jacobian(q6):
    """Robot-frame translational Jacobian of the finger tip, not joint6."""
    pin, model, data, fid = (_PIN[k] for k in ("pin", "model", "data", "fid"))
    q = np.asarray(q6, dtype=np.float64)
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    R = data.oMf[fid].rotation
    J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, :6]
    return np.array(J[:3] - pin.skew(R @ _PIN_TCP) @ J[3:], copy=True)


def _single_arc_approach(reference, grasp, radial, aim, qmin6, qmax6, tag="?",
                         wrist_neutral=False, fruit=None, fruit_radius=None,
                         framing=None, fruit_centre=None, camera=None):
    """Replace cuRobo's spatial path with one quintic plus its radial line.

    cuRobo supplies only a reachable orientation/branch reference. All commanded
    positions are solved on the quintic tip curve by the re-aim algorithm (_reaim_leg).
    No failed candidate is queued. The caller owns any fallback to cuRobo's own path.

    ``framing`` (a dict, when --tune single_arc_visibility is on) receives the framing
    report of the returned curve and whether the constraint could be met at all; the
    caller writes it into the audit, so a geometrically unsatisfiable pick is counted.

    ``fruit`` is the GRASP point (fruit centre plus grasp_height_offset along the stem and,
    with cluster gap-centering, a lateral shift): the aim and the lead schedule are anchored
    on it. ``fruit_centre`` is the fruit's own centre and the only point the optical judge
    projects: the two differ by the grasp offset (millimetres, several pixels of projection
    at a 200 mm radial), and the projection was validated against the recorded boxes on the
    centre. Falls back to ``fruit`` when not given.

    ``camera`` is the wrist camera the optical judge projects with (SceneServices.ego_camera,
    an ego_optics.EgoCamera); None is the robot asset's camera_ego.
    """
    from single_arc import ENTRY_M, MAX_LIFT_M, sample_approach, least_lift
    _camera_kw = {} if camera is None else {"camera": camera}

    # --tune single_arc_entry_m: where the curve hands over to the straight radial line.
    _entry_m = float(getattr(args_cli, "single_arc_entry_m", 0.0) or 0.0) or ENTRY_M

    if not _pin_ik_ready():
        return None, "no_pinocchio"
    ref = np.asarray(reference, dtype=np.float64)
    keep = np.r_[True, np.max(np.abs(np.diff(ref, axis=0)), axis=1) > 1e-10]
    ref = ref[keep]
    if len(ref) < 3:
        return None, "short_reference"
    ref_s = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(ref, axis=0)), axis=1))]
    ref_s /= ref_s[-1]
    home = _pin_fk(ref[0])[0]
    _calibration = getattr(args_cli, 'single_arc_calibration_data', None)

    if bool(getattr(args_cli, "single_arc_entry_precheck", False)):
        from single_arc import controls, EntryReachability

        try:
            entry = controls(home, grasp, radial, entry_m=_entry_m)[-1]
        except ValueError as exc:
            return None, f"no feasible curve through 200-mm control lift: {exc}"
        if "arc_entry_check" not in _PIN:
            # The precheck is an optimization: if it fails to build it disables itself and
            # collection continues with the full fallback ladder. Building it can raise TypeError
            # inside Isaac's pinocchio build, which differs from a plain pip install.
            try:
                _PIN["arc_entry_check"] = EntryReachability(_PIN["model"], _PIN_TCP)
            except Exception as _exc:
                _PIN["arc_entry_check"] = None
                print(f"[SINGLE-ARC] precheck unavailable "
                      f"({type(_exc).__name__}: {_exc}) -> full fallback ladder", flush=True)
        if (_PIN["arc_entry_check"] is not None
                and _PIN["arc_entry_check"].excludes(
                    entry, _quat_to_R(aim(entry)), qmin6, qmax6)):
            return None, "entry_unreachable: wrist position/joint5 bounds exclude every lift"

    # --tune single_arc_frame_within_mm: the curve must frame the fruit, and the lift is
    # whatever that takes -- not a written height. Threshold fixed at the one the recorded
    # ego boxes give (see _frames_fruit): it is a property of the lens, not a knob.
    _frame_mm = float(getattr(args_cli, "single_arc_frame_within_mm", 0.0) or 0.0)

    def _frames_fruit(path):
        """Does the tool see the fruit from ``_frame_mm`` in, at the orientation kept?

        The -5 deg threshold comes from the recorded ego boxes: with the tool leading the
        fruit centre by at least -5 deg the fruit is in the picture, below -10 it mostly
        is not. So this is the geometric condition for "the fruit is in the wrist camera",
        not a preference. Sub-sampled every 5th curve sample: the curve is smooth and the
        samples are 2 mm apart.
        """
        for q in path[::5]:
            pos, rotation = _pin_fk(q)
            if pos is None:
                continue
            if (float(np.linalg.norm(fruit - pos)) * 1000.0 <= _frame_mm
                    and _tool_lead_deg(pos, rotation, fruit) < -5.0):
                return False
        return True

    # --tune single_arc_visibility: the framing criterion as a constraint on the
    # curve. "the apple enters the frame progressively and stays there": the fruit centre
    # is projected into the ego image with the camera's pinhole model (ego_optics) and
    # every lift whose curve loses the fruit or makes its visible area go backwards is
    # discarded. No constant chosen: the lens is the asset's (74.1 mm above the tool
    # axis, 27.67 deg off axis) and the intrinsics are the scene's.
    _vis_centre = np.asarray(fruit_centre if fruit_centre is not None else fruit,
                             dtype=np.float64) if (fruit_centre is not None
                                                   or fruit is not None) else None
    _vis_growth_tol = float(getattr(args_cli, "single_arc_growth_tol_px", 0.0) or 0.0)
    # --tune single_arc_lift_score: `margin` = clause B as a constraint and choice by the
    # minimum margin from the edge; `seen` = constraint A only and
    # choice by the fraction of the stretch where the whole apple is in the frame.
    _vis_mode = str(getattr(args_cli, "single_arc_lift_score", "margin") or "margin")
    _vis_on = bool(getattr(args_cli, "single_arc_visibility", False)) and _vis_centre is not None
    _vis_radius = float(fruit_radius) if fruit_radius else 0.0
    if _vis_on and _vis_radius <= 0.0:
        _vis_on = False
    _mono_slack = (float(getattr(args_cli, "single_arc_monotonic_seen_slack_pct", 0.0))
                   if _vis_on and _vis_mode == "seen" else 0.0)
    _mono_candidates = []
    _vis_best = {"report": None, "result": None, "reason": None, "lift": None, "rank": None}
    # the best among the admissible ones (_vis_best keeps the least violating when none is)
    _vis_ok = {"report": None, "result": None, "reason": None, "lift": None, "score": None}

    def _framing_of(path):
        """The criterion measured on the solved curve, with the orientation it will hold."""
        poses = [_pin_fk(q) for q in path[::_VIS_STRIDE]]
        poses = [(p, R) for p, R in poses if p is not None]
        if len(poses) < 3:
            return None
        tips = np.array([p for p, _ in poses])
        rots = np.array([R for _, R in poses])
        # _pin_fk returns the tip; ego_optics wants the joint6 origin.
        wrists = tips - np.einsum("nij,j->ni", rots, _PIN_TCP)
        report = ego_optics.framing_report(wrists, rots, _vis_centre, _vis_radius,
                                           growth_tol_px=_vis_growth_tol, **_camera_kw)
        if _mono_slack > 0.0:
            # The visibility score keeps its _VIS_STRIDE sampling. The vertical
            # return is measured on all solved waypoints, including the grasp, so a
            # short reversal cannot hide between the 10-mm framing samples.
            full = [_pin_fk(q) for q in path]
            full_rots = np.array([R for _, R in full])
            full_wrists = np.array([p for p, _ in full]) - np.einsum(
                "nij,j->ni", full_rots, _PIN_TCP)
            report.update(ego_optics.vertical_framing_report(
                full_wrists, full_rots, _vis_centre, _vis_radius, **_camera_kw))
        return report

    _ik_failure = None

    def solve(lift):
        nonlocal _ik_failure
        if _ik_failure is not None:
            return None, _ik_failure
        try:
            positions, entry_i = sample_approach(home, grasp, radial, lift, _entry_m)
        except ValueError as exc:
            return None, str(exc)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
        sampled_ref = np.column_stack([np.interp(arc / arc[-1], ref_s, ref[:, j])
                                       for j in range(6)])
        path, reason = _reaim_leg(
            sampled_ref, aim, qmin6, qmax6, tag=tag,
            blend_frac=float(args_cli.approach_reaim_blend), wrist_neutral=wrist_neutral,
            twist_max=max(0.6, float(args_cli.straight_ik_twist_max)),
            rate=float(args_cli.approach_reaim_rate), tcp_positions=positions,
            aim_from=entry_i,
            wrist_budget=bool(getattr(args_cli, "approach_reaim_wrist_budget", False)),
            fruit=fruit,
            vis_fruit=(_vis_centre if _vis_on else None),
            vis_radius=(_vis_radius if _vis_on else 0.0),
            **({"vis_camera": camera} if _vis_on and camera is not None else {}))
        if path is None:
            if reason.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
                # Budget failures invalidate the entire arc, including already
                # feasible lifts. Never hide one in partial aim or best-so-far.
                _ik_failure = reason
                if framing is not None:
                    from constrained_wrist_ik import last_failure
                    framing.clear()
                    framing.update(ik_failure=last_failure(), satisfied=False,
                                   ik_budget_exhausted=reason.startswith("constrained_ik_limit"))
            return None, reason
        if _calibration is not None:
            # The calibrated corridor search below (optical_corridor.search) owns
            # admissibility; the least-violating visibility fallback must never see this mode.
            return (path, entry_i), reason
        if _frame_mm > 0.0 and fruit is not None and not _frames_fruit(path):
            return None, (f"tool points below the centre inside {_frame_mm:.0f} mm "
                          f"(lift {lift * 1000:.0f} mm)")
        if _vis_on:
            report = _framing_of(path)
            if report is None:
                return (path, entry_i), reason
            # The least violating candidate is kept aside: if no lift satisfies the
            # constraint the case has to be declared, not hidden. "Least violating" =
            # first not losing the fruit, then making its area go backwards as little as
            # possible (grow_frac is NaN when the window has a single sample: counts as 0).
            _grow = float(np.nan_to_num(report["grow_frac"], nan=0.0))
            if _vis_mode == "seen":
                # `seen`: the constraint is A only (never_left). The growth while it
                # enters is a soft criterion: it weighs in the choice, it does not declare
                # unsatisfiable. As a constraint, B would declare a pick unsatisfiable for a
                # single backward sample of the entry, with the fruit never having left.
                rank = (bool(report["never_left"]), float(report["seen_whole_frac"]),
                        _grow, float(report["margin_mean_px"]))
                admissible = bool(report["never_left"])
            else:
                rank = (bool(report["never_left"]), _grow)
                admissible = bool(report["ok"])
            if _vis_best["rank"] is None or rank > _vis_best["rank"]:
                _vis_best.update(rank=rank, report=report, result=(path, entry_i),
                                 reason=reason, lift=float(lift))
            if not admissible:
                return None, (f"framing: never_left={report['never_left']} "
                              f"grow={report['grow_frac']:.3f} "
                              f"seen_whole={report['seen_whole_frac']:.2f} "
                              f"(lift {lift * 1000:.0f} mm)")
            if _mono_slack > 0.0:
                _mono_candidates.append(dict(report=report, result=(path, entry_i),
                                             lift=float(lift), reason=reason))
            # Among the admissible ones the choice uses a measure, not the scan order.
            if _vis_mode == "seen":
                # the fraction of the stretch with the whole apple in frame; on a tie the
                # cleaner entry, then the apple furthest from the edges.
                _score = rank[1:]
            else:
                # larger margin from the edges, and at equal margin the earlier appearance.
                _fs = float(report["first_seen_frac"])
                _score = (float(report["edge_margin_px"]), -(_fs if _fs == _fs else 1.0))
            if _vis_ok["score"] is None or _score > _vis_ok["score"]:
                _vis_ok.update(score=_score, result=(path, entry_i), lift=float(lift),
                               reason=reason, report=report)
        return (path, entry_i), reason

    if _calibration is not None:
        from optical_corridor import search
        model = _PIN['model']
        reach_bound = sum(float(np.linalg.norm(model.jointPlacements[j].translation))
                          for j in range(1, model.njoints)) + float(np.linalg.norm(_PIN_TCP))
        result, reason, report = search(home, grasp, radial, _entry_m, ref, _pin_fk,
                                        solve, _calibration, _vis_centre, _vis_radius,
                                        reach_bound, **({} if camera is None else {"optics": camera}))
        if _ik_failure is not None:
            return None, _ik_failure
        if framing is not None:
            framing.update(report)
        return result, reason

    _lift_min = float(getattr(args_cli, 'single_arc_lift_min_m', 0.0))
    if _vis_on:
        # `least_lift` returns the flattest curve that satisfies the constraint, which is the
        # wrong choice here for two reasons:
        #  - the flat curve leaves the tip on the lower rim of the optical corridor. With the
        #    tool level the lens sits 74.1 mm above the tool axis and looks 27.67 deg down with
        #    a half-field of 18.13: to keep the whole fruit in frame the tip must be above it by
        #    at least 34/21/11/2 mm at 280/200/140/80 mm, or the fruit leaves through the top edge;
        #  - a low curve dodges the constraint by acquiring the fruit late (what has not
        #    appeared cannot leave).
        # So among the admissible curves take the one that keeps the fruit in frame for the
        # longest part of the approach. The scan scores every lift from the top down: the lift
        # raises the tip, and the top rim of the field is a straight line out of the lens, so a
        # higher tip sees the fruit earlier. The choice stays inside the admissible set.
        result = lift = None
        reason = "no candidate"
        # No `break`: the score is measured on all the candidates. Stopping at the first
        # from the top would often return the maximum lift -- a written constant,
        # MAX_LIFT_M -- and let that ceiling decide the shape instead of the camera.
        for _lift in np.linspace(MAX_LIFT_M, _lift_min, 21):
            _r, _reason = solve(float(_lift))
            if _ik_failure is not None:
                return None, _ik_failure
            if _vis_ok["score"] is None:
                reason = _reason
        if _mono_candidates:
            _old = _vis_ok.copy()
            _chosen = ego_optics.select_seen_monotonic(
                [c["report"] for c in _mono_candidates], _mono_slack)
            _vis_ok.update(_mono_candidates[_chosen])
            _new_rep = _vis_ok["report"]
            _new_rep.update(
                monotonic_seen_slack_pct=_mono_slack,
                monotonic_candidates=len(_mono_candidates),
                monotonic_baseline_lift_mm=1000.0 * _old["lift"],
                monotonic_selected_lift_mm=1000.0 * _vis_ok["lift"],
                monotonic_baseline_backtrack_px=_old["report"]["vertical_backtrack_px"],
                monotonic_baseline_margin_mean_px=_old["report"]["margin_mean_px"],
                monotonic_baseline_first_seen_frac=_old["report"]["first_seen_frac"],
                monotonic_zero_return=bool(np.isfinite(_new_rep["vertical_backtrack_px"])
                                          and _new_rep["vertical_backtrack_px"] <= 1e-9),
                monotonic_seen_loss_pct=100.0 * (
                    _old["report"]["seen_whole_frac"] - _new_rep["seen_whole_frac"]))
            _vis_ok["reason"] = (
                f"monotonic return={_new_rep['vertical_backtrack_px']:.2f}px "
                f"seen_loss={_new_rep['monotonic_seen_loss_pct']:.2f}pp; "
                + _vis_ok["reason"])
        if _vis_ok["result"] is not None:
            result, lift, reason = _vis_ok["result"], _vis_ok["lift"], _vis_ok["reason"]
            if framing is not None:
                framing.update(ego_optics.json_safe(_vis_ok["report"]))
            _rep = _vis_ok["report"]
            _how = (f"seen_whole={_rep['seen_whole_frac']:.2f} grow={_rep['grow_frac']:.3f} "
                    f"margin_mean={_rep['margin_mean_px']:.1f}px "
                    if _vis_mode == "seen" else f"edge_margin={_rep['edge_margin_px']:.1f}px ")
            reason = (f"FRAMING chosen lift={lift * 1000:.0f}mm {_how}"
                      f"first_seen={_rep['first_seen_frac']:.2f}; {reason}")
    else:
        result, lift, reason = least_lift(solve, lift_min=_lift_min)
    if _ik_failure is not None:
        return None, _ik_failure
    if result is not None and _vis_on and framing is not None:
        framing["satisfied"] = True
    if result is None and _vis_on and _vis_best["result"] is not None:
        # No lift in the family satisfies the criterion (fruit too high to get over, or
        # occluded by the grasp geometry): keep the least violating curve and mark the pick
        # unsatisfiable rather than abandoning it.
        result, lift, reason = _vis_best["result"], _vis_best["lift"], _vis_best["reason"]
        rep = _vis_best["report"]
        if framing is not None:
            # NaN is not valid JSON and third-party tools read the audit back.
            framing.update(ego_optics.json_safe(rep))
            framing["satisfied"] = False
        reason = (f"FRAMING UNSATISFIABLE never_left={rep['never_left']} "
                  f"grow={rep['grow_frac']:.3f} seen_whole={rep['seen_whole_frac']:.2f} "
                  f"window={rep['window']}; {reason}")
    if result is None and _frame_mm > 0.0:
        # No height in the family frames the fruit -- it hangs too high to get over.
        # A high fruit is then seen late, and the wrist does not pitch to make up for it.
        # So drop the framing requirement, not the curve.
        _frame_mm = 0.0
        result, lift, reason = least_lift(solve, lift_min=_lift_min)
        if _ik_failure is not None:
            return None, _ik_failure
        if result is not None:
            reason = f"fruit not framable from any height, seen late; {reason}"
    if result is None and _lift_min > 0.0:
        # The floor is a preference, not a requirement: the arm cannot get above a high fruit,
        # which is then seen late (the wrist does not pitch to compensate). A high fruit falls
        # back to the flattest feasible curve, not to the staged multi-leg approach, which would
        # put two path shapes in one dataset.
        result, lift, reason = least_lift(solve, lift_min=0.0)
        if _ik_failure is not None:
            return None, _ik_failure
        if result is not None:
            reason = f"lift floor {_lift_min:.3f} unreachable, flattest curve kept; {reason}"
    if result is None:
        return None, f"no feasible curve through 200-mm control lift: {reason}"
    path, entry_i = result
    tips = np.array([_pin_fk(q)[0] for q in path])
    rise = float(np.max(tips[:, 2]) - max(tips[0, 2], tips[-1, 2]))
    _cap_txt = (f"radial_cap_mm_s={float(getattr(args_cli, 'single_arc_slow_mm_s', 80.0)):.0f}"
                if bool(getattr(args_cli, "single_arc_tip_cap", True)) else "radial_cap=off")
    return (path, entry_i), (f"control_lift_mm={lift * 1000:.1f} tip_rise_mm={rise * 1000:.1f} "
                             f"entry_m={_entry_m:.3f} {_cap_txt} {reason}")


def _camera_bboxes(env, camera="front", occ_margin=0.02):
    return _sensor_camera_bboxes(
        env, camera, occ_margin, fruit=_SENSOR_FRUIT_READBACK)



def _front_bboxes(env, seg_ids=None):
    """Front-camera per-apple bboxes from the rendered instance-id segmentation.

    Segmentation boxes follow rendered fruit pixels and are occlusion-aware per
    pixel, unlike the analytic sphere projection. They use the same source as
    the ego labels (``apple_bbox_ego``). ``include_blocked`` keeps boxes on
    detached or carried fruit, so a visible
    apple stays labelled for the YOLO/augment flow even while it is carried.
    Requires instance seg on camera_front (collector_runtime enables it whenever
    bbox/bbox_meta/camera_driven_selection is on)."""
    return _camera_instance_apple_bboxes(env, "front", include_blocked=True, seg_ids=seg_ids)


def _active_apple_names(env):
    blocked = set(_detached_names()) | set(_bucket_names())
    out = []
    for n in RED_APPLE_NAMES:
        if n in blocked or n not in env.unwrapped.scene.keys():
            continue
        try:
            if np.any(np.abs(_apple_world(env, n)) > HIDDEN_THRESHOLD):
                continue
        except Exception:
            continue
        out.append(n)
    return out


def _nearest_active_apple_to_tcp(env):
    names = _active_apple_names(env)
    if not names:
        return None
    try:
        tcp_w = _r2w(env, _ee_r(env)[0])
    except Exception:
        return names[0]
    return min(names, key=lambda n: float(np.linalg.norm(_apple_world(env, n) - tcp_w)))




# Area floor of the dataset's own ego bbox column, in pixels.


def _camera_instance_apple_bboxes(env, camera="ego", min_area_px=_EGO_BBOX_MIN_AREA_PX,
                                  include_blocked=False, seg_ids=None):
    return _sensor_camera_instance_apple_bboxes(
        env, camera, min_area_px, include_blocked,
        fruit=_SENSOR_FRUIT_READBACK, seg_ids=seg_ids)



def _ego_meta_matches_audit() -> bool:
    """True when ``--bbox_meta``'s ego boxes are the audit's measurement as well.

    The dataset's ``apple_bbox_ego`` column and the audit's visibility read the
    same instance-id segmentation. They are the same computation -- and so the
    same array -- only when the audit looks at the ego camera through the
    instance-id source and wants the same area floor the column uses. When any of
    those differs the audit measures again, because the answer differs.
    """
    return (bool(args_cli.bbox_meta)
            and _camera_key(args_cli.wrist_retarget_camera) == "camera_ego"
            and str(args_cli.ego_visibility_source) == "instance_id"
            and int(args_cli.ego_instance_min_area_px) == _EGO_BBOX_MIN_AREA_PX)


def _wrist_visibility_bboxes(env, camera="ego", seg_ids=None):
    if args_cli.ego_visibility_source == "instance_id":
        return _camera_instance_apple_bboxes(env, camera, min_area_px=args_cli.ego_instance_min_area_px,
                                             seg_ids=seg_ids)
    if args_cli.ego_visibility_source == "projection":
        return _camera_bboxes(env, camera)
    meta = np.zeros((len(RED_APPLE_NAMES), 5), dtype=np.float32)
    row = _camera_rgb_apple_blob_row(env, camera, min_area_px=args_cli.ego_rgb_min_area_px)
    name = _nearest_active_apple_to_tcp(env)
    if row is None or name is None:
        return meta
    try:
        k = int(name.split("_")[-1]) - 1
        if 0 <= k < len(meta):
            meta[k] = row
    except Exception:
        pass
    return meta


def _camera_apple_measure(env, name, camera="ego", occ_margin=0.02):
    return _sensor_camera_apple_measure(
        env, name, camera, occ_margin, fruit=_SENSOR_FRUIT_READBACK)





def _ego_center_delta_r(env, name, camera="ego", gain=0.65, max_shift=0.035, score_min=0.003):
    """Robot-frame TCP correction that centres `name` in `camera`, or None (apple not
    measurable, below score_min, or already centred). Shared by the fused straight-line
    servo (--acquire_center + --straight_line_approach) and the ACQUIRE-segment goal."""
    m = _camera_apple_measure(env, name, camera=camera)
    if m is None or float(m["score"]) < float(score_min):
        return None
    delta_cam = np.array([float(m["pc"][0]), float(m["pc"][1]), 0.0], dtype=np.float64) * float(gain)
    n = float(np.linalg.norm(delta_cam))
    if n < 1e-4:
        return None
    if n > float(max_shift):
        delta_cam *= float(max_shift) / n
    delta_w = m["R"] @ delta_cam
    _, rq = _root(env)
    return _qri(rq, delta_w)


def _ego_center_goal_r(env, name, camera="ego", gain=0.65, max_shift=0.035, score_min=0.003):
    delta_r = _ego_center_delta_r(env, name, camera=camera, gain=gain,
                                  max_shift=max_shift, score_min=score_min)
    if delta_r is None:
        return None
    ee_r, _ = _ee_r(env)
    return ee_r + delta_r


def _save_ego_audit_image(path, img, meta, target, dominant):
    try:
        from PIL import Image, ImageDraw
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
        dr = ImageDraw.Draw(im)
        W, H = im.size
        for i, row in enumerate(meta):
            if float(row[0]) < 0.5:
                continue
            name = RED_APPLE_NAMES[i]
            color = (0, 255, 0) if name == target else ((255, 255, 0) if name == dominant else (255, 80, 80))
            xy = [float(row[1]) * W, float(row[2]) * H, float(row[3]) * W, float(row[4]) * H]
            dr.rectangle(xy, outline=color, width=2)
            dr.text((xy[0], max(0, xy[1] - 12)), name, fill=color)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
    except Exception as e:
        print(f"[ego_audit_img] {type(e).__name__}: {e}")


def _dominant_apple_from_bboxes(meta, score_min=0.0):
    return dominant_apple_from_bboxes(meta, RED_APPLE_NAMES, score_min=score_min)


_GRIP_EFFORT_APPLIED = [None]      # (weakref to the robot articulation, grip_effort_n) last written to PhysX


def _apply_grip_effort(env, effort_n):
    """--tune grip_effort_n: the gripper drive's effort cap, the real operator's 1 N.m stop. With
    --tune grip_command_closed the fingers are commanded shut and this cap, not the command, sets
    the squeeze (PhysX clips the PD effort). Written once per robot articulation, at its first
    episode: every environment, in a collector session too, has its own. True when written."""
    if effort_n <= 0.0:
        return False
    robot = env.unwrapped.scene["robot"]
    applied = _GRIP_EFFORT_APPLIED[0]
    if applied is not None and applied[0]() is robot and applied[1] == effort_n:
        return False
    ids = [robot.joint_names.index("joint7"), robot.joint_names.index("joint8")]
    robot.write_joint_effort_limit_to_sim(torch.full((1, 2), effort_n, device=robot.device), joint_ids=ids)
    # a motor at its torque cap pushes with the same force at any position; the USD drive
    # (10000 N/m) reaches 60 N only 6 mm short of its command, so a small fruit held 4 mm from
    # the shut stop would get only ~40 N: the drive is made
    # stiff enough to reach the cap within 1 mm of error, the cap then sets the force
    stiffness = effort_n / 0.001
    robot.write_joint_stiffness_to_sim(torch.full((1, 2), stiffness, device=robot.device), joint_ids=ids)
    _GRIP_EFFORT_APPLIED[0] = (weakref.ref(robot), effort_n)
    print(f"[GRIP] effort cap {effort_n:.0f} N per finger and stiffness {stiffness:.0f} N/m written to joint7/joint8 "
          f"(command_closed={bool(getattr(args_cli, 'grip_command_closed', False))})", flush=True)
    return True
TUG_PULL_DROP_M = 0.006            # the stem lets go after 6 mm of downward socket travel
TUG_PULL_HORIZONTAL_MAX_M = 0.015  # sideways TCP travel allowed before that drop
TUG_WP_PER_M = 1450.0              # waypoints per metre of TCP travel: ~180 for a 12 cm rung,
                                   # as dense as a cuRobo TUG_BACK(0.120) plan


def _tug_pull_horizontal(path):
    """Sideways TCP travel (m) along a joint path before the TCP has dropped TUG_PULL_DROP_M
    below its start; inf when it never does (the same rule as the pose screen)."""
    p0 = np.asarray(_pin_fk(path[0])[0], dtype=np.float64)
    worst = 0.0
    for q in path[1:]:
        p = np.asarray(_pin_fk(q)[0], dtype=np.float64)
        worst = max(worst, float(np.hypot(p[0] - p0[0], p[1] - p0[1])))
        if p0[2] - p[2] >= TUG_PULL_DROP_M:
            return worst
    return float("inf")


def _tug_line(q_start, goal_pos, goal_quat_wxyz, qmin6, qmax6, tag, cap=0.0, validator=None):
    """The checked tug (GraspCandidates.tug_rung): joint-linear from q_start to the IK of the goal seeded at
    q_start, eased in and out (smoothstep), as dense as a cuRobo TUG plan so that the stride and
    the arm-match retiming treat it alike. Returns (trajectory, info) or (None, reason): refused
    when the IK fails, when j4 or j6 moves more than `cap`, when the TCP travels more than
    TUG_PULL_HORIZONTAL_MAX_M sideways before it has dropped TUG_PULL_DROP_M (the fruit is
    dragged, not pulled: the stem never reaches its detach travel and the fruit slips out of
    the fingers), or when `validator` finds the path in the planner world."""
    q0 = np.asarray(q_start, dtype=np.float64)[:6]
    qg, why = _ik_pose(goal_pos, goal_quat_wxyz, q0, qmin6, qmax6)
    if qg is None and _pin_ik_ready():
        # The pose screen solves this pose by bounded least squares seeded at the grasp;
        # the damped solve above can stall on a joint limit where that one converges
        # inside the limits. Same fallback here.
        from scipy.optimize import least_squares
        pin = _PIN["pin"]
        R_goal = _quat_to_R(goal_quat_wxyz)
        lo, hi = np.asarray(qmin6, dtype=np.float64) + 1e-5, np.asarray(qmax6, dtype=np.float64) - 1e-5

        def _res(q):
            p, R = _pin_fk(q)
            return np.r_[np.asarray(p) - np.asarray(goal_pos, dtype=np.float64), 0.15 * pin.log3(R_goal @ R.T)]
        fit = least_squares(_res, np.clip(q0, lo, hi), bounds=(lo, hi), max_nfev=180, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        p_fit, R_fit = _pin_fk(fit.x)
        if (np.linalg.norm(np.asarray(p_fit) - np.asarray(goal_pos)) < 2e-3
                and np.linalg.norm(pin.log3(R_goal @ R_fit.T)) < 0.05):
            qg, why = fit.x, "ok(lsq)"
    if qg is None:
        return None, f"ik:{why}"
    qg = np.asarray(qg, dtype=np.float64)
    sweep = float(max(abs(qg[3] - q0[3]), abs(qg[5] - q0[5])))
    if cap > 0.0 and sweep > cap:
        return None, f"wrist_excursion:{sweep:.3f}"
    p0 = np.asarray(_pin_fk(q0)[0], dtype=np.float64)
    pg = np.asarray(_pin_fk(qg)[0], dtype=np.float64)
    pull = _tug_pull_horizontal([q0 + (qg - q0) * k / 40.0 for k in range(41)])
    if pull > TUG_PULL_HORIZONTAL_MAX_M:
        return None, f"not_a_pull:{pull * 1000:.0f}mm"
    n = int(max(41, round(TUG_WP_PER_M * float(np.linalg.norm(pg - p0)))))
    f = np.linspace(0.0, 1.0, n + 1)[1:]
    f = f * f * (3.0 - 2.0 * f)
    traj = q0[None, :] + f[:, None] * (qg - q0)[None, :]
    if validator is not None and hasattr(validator, 'minimum'):
        # The grasp may sit closer than the margin to a planner box (a curved final leg is
        # admitted at >= 0): the pull may leave it, never come closer than it started or
        # than the margin. Sampled like the validator (<= step_rad per sample).
        floor = min(float(getattr(validator, 'margin', 0.001)), validator.minimum(q0)[0]) - 1e-4
        n_s = max(1, int(np.ceil(np.max(np.abs(qg - q0)) / float(getattr(validator, 'step_rad', 0.01)))))
        for k in range(1, n_s + 1):
            gap, obstacle = validator.minimum(q0 + (qg - q0) * k / n_s)
            if gap < floor:
                return None, f"world_collision:{tag}: gap={gap * 1000:.2f}mm < {floor * 1000:.2f}mm obstacle={obstacle}"
    elif validator is not None:
        reason = validator(np.vstack([q0, traj]), tag)
        if reason is not None:
            return None, f"world_collision:{reason}"
    return traj, {"n_wp": n, "wrist_sweep_rad": sweep, "pull_horizontal_m": pull,
                  "j4": (float(min(q0[3], qg[3])), float(max(q0[3], qg[3]))),
                  "j6": (float(min(q0[5], qg[5])), float(max(q0[5], qg[5]))), "fk_end": pg}
# Targets whose pick adopted a native-centre family: their control reference is the
# native body for the rest of that pick. Emptied when the next pick is planned.
_FAMILY_NATIVE_REF = set()


def _candidate_allowed(name, scene):
    return scene.pickable is None or name in scene.pickable


def _fruit_reference_world(env, name, scene):
    """Reference used by the root+radius geometry, not the physical body origin.

    With the scene's centre reader, subtracting the pivot-to-centre distance along
    world Z gives a root under the actual body centre even for a strongly rotated fruit.
    Physics, reset, raw scene snapshots and trajectory logging keep _apple_world.
    """
    reader = scene.fruit_centre
    if reader is None and scene.grasp is not None and name in _FAMILY_NATIVE_REF:
        reader = scene.grasp.centre
    if reader is None:
        return _apple_world(env, name)
    return np.asarray(reader(env, name),dtype=np.float64) - np.array([0.,0.,_apple_pivot_to_centre(name)])


def _wrist_retarget_candidate(env, current, camera, score_min, margin, forbidden=(), *, scene):
    meta = _wrist_visibility_bboxes(env, camera, scene.segmentation_index)
    if scene.pickable is None:
        best, best_score, scores = _dominant_apple_from_bboxes(meta, score_min=score_min)
    else:
        from collector_candidates import selection_names
        best, best_score, scores = dominant_apple_from_bboxes(
            meta, selection_names(RED_APPLE_NAMES, scene.pickable), score_min=score_min)
    if best is None or best == current:
        return None
    # The wrist camera is the policy's target signal: a truly dominant apple in
    # the rendered ego image must be allowed to win even if it was the previous
    # target. Oscillation is handled by a short consecutive-frame debounce in
    # exec_seg, not by forbidding a visually obvious apple.
    _ = forbidden
    if best in _detached_names() or best in _bucket_names():
        return None
    target_score = float(scores.get(current, 0.0))
    if target_score >= float(score_min) and best_score < float(margin) * target_score:
        return None
    return best


# Joint waypoints actually commanded on the leg being executed. A retarget has to undo
# the approach it is abandoning, and the only path known to be clear of fruit is the one
# the arm just travelled: cuRobo carries no fruit obstacles, so any new route back is
# unchecked and can sweep the gripper sideways through the very apple being abandoned.
# Retracing is collision-free by construction.
_LEG_TRAIL = []


# Which rule refused the last retarget: every refusing return of the two veto functions
# stores its own name here, and the call site prints it.
_RETARGET_VETO_REASON = [None]


def _retarget_breaks_pick_order(env, current, candidate, scene):
    """Would switching to `candidate` violate the ordering rules?

    Retargeting lets the wrist camera change the target mid-motion (otherwise the arm
    drives past a fruit that only becomes visible later), but a switch decided on one
    view must meet the same constraints as the original order: no reaching past a
    nearer apple, no upper apple of a stack before the lower, no entry between two
    touching fruit. So re-run the DAG on what is still on the tree and accept the
    candidate only if it is a legal next pick there: pure geometry over a handful of
    apples, no planner call.
    """
    if scene.retarget_veto is not None and candidate is not None and candidate != current:
        _RETARGET_VETO_REASON[0] = scene.retarget_veto
        return True
    if candidate is None or candidate == current:
        return False
    try:
        # Positions read directly, not through _apples_sorted: that helper renders both
        # cameras, prints a full order and rebuilds _DAG_ORDER_FLAGS, which is read later
        # to decide tug behaviour. A check that runs per candidate per waypoint must not
        # be able to change how a later pick is executed, nor pay for two renders.
        _det, _buc = _detached_names(), _bucket_names()
        live = []
        for _n in RED_APPLE_NAMES:
            if _n in _det or _n in _buc or _n not in env.unwrapped.scene.keys():
                continue
            _pw = _fruit_reference_world(env, _n, scene)
            if np.any(np.abs(_pw) > HIDDEN_THRESHOLD):
                continue
            live.append((_n, _w2r(env, _pw), _apple_radius(_n)))
        if candidate not in {n for n, _, _ in live}:
            _RETARGET_VETO_REASON[0] = "candidate-not-live"
            return True
        if len(live) < 2:
            return False
        apples = [_pick_order.Apple(n, np.asarray(pr, dtype=np.float64), float(rr))
                  for n, pr, rr in live]
        edges = _pick_order.blocking_edges(apples)
        live_names = {a.name for a in apples}
        # APPROACH edges and the reversed upper-first tug edges are hard: the planner
        # never bypasses them. The plain lower-first tug edges are bypassable -- the
        # planner drops them for a deferred or camera-covered bottom (top_down_fallback)
        # -- so refusing on those would make this stricter than the order it reproduces.
        _hard = set(edges["approach"]) | set(edges.get("tug_upper_first", ()))
        for _j, _i in _hard:
            if _i == candidate and _j in live_names:
                if args_cli.diag:
                    print(f"[retarget] {candidate} refused: {_j} must be picked first")
                _RETARGET_VETO_REASON[0] = "DAG hard-edge"
                return True
        # The plain lower-first tug edges are bypassable, but only the planner gets to
        # bypass them, and it records that decision as `top_down_fallback`. Without the
        # flag the edge stands: otherwise a wrist retarget could abandon a lower apple
        # for the one resting on top of it, which tends to knock the lower fruit off the
        # tree. Only touching pairs are refused, so a lateral change of mind between
        # well-separated fruit stays free.
        _plain = set(edges["tug"]) - set(edges.get("tug_upper_first", ()))
        if _plain and "top_down_fallback" not in _DAG_ORDER_FLAGS.get(candidate, ()):
            _geom = {n: (np.asarray(pr, dtype=np.float64), float(rr)) for n, pr, rr in live}
            for _j, _i in _plain:
                if _i != candidate or _j not in live_names:
                    continue
                _pj, _rj = _geom[_j]
                _pi, _ri = _geom[_i]
                # Centres, not roots: the apple body root sits one radius below the
                # fruit centre. Spheres are a few mm off the real spheroid, which does
                # not matter against a 25 mm gate.
                _cj = _pj + np.array([0.0, 0.0, _apple_pivot_to_centre(_j)])
                _ci = _pi + np.array([0.0, 0.0, _apple_pivot_to_centre(_i)])
                if (float(np.linalg.norm(_ci - _cj)) - _ri - _rj
                        <= float(getattr(args_cli, "retarget_min_mate_gap_m", 0.025))):
                    if args_cli.diag:
                        print(f"[retarget] {candidate} refused: {_j} sits below it, touching")
                    _RETARGET_VETO_REASON[0] = "DAG tug lower-first (touching pair)"
                    return True
    except Exception as _exc:
        # This is the final ordering guard before a camera-driven change of target.
        # If live geometry cannot be validated, allowing the switch is the unsafe
        # direction: cuRobo carries no fruit obstacles and cannot repair a bad order.
        _RETARGET_VETO_REASON[0] = "order-validation-error"
        if getattr(args_cli, "diag", False):
            print(f"[retarget] order validation failed: "
                  f"{type(_exc).__name__}: {_exc}")
        return True
    return False


def _retarget_contact_veto(env, current, candidate, committed=False, approach=False, *, scene):
    """Only actual gripping forbids abandoning a touching fruit -- unless ``approach``.

    GRASP names the last open approach leg, not the CLOSE operation. Geometry
    outside a committed grip is validated once by _retarget_breaks_pick_order,
    lower-first tug edges included, so this veto only has to cover the window
    where the fingers are already closed on the fruit.

    ``approach`` (--retarget_mate_veto): the same skin test for the whole approach. Without
    it, in a row of touching fruit the planner opens on an end apple (the one whose
    fingers fit) and the wrist camera, seeing a middle apple first, switches to it at the
    first step -- which that ordering was avoiding. Changes of mind between separated fruit
    stay free.
    """
    if (not committed and not approach) or current is None or candidate is None or candidate == current:
        return False
    try:
        current_pos = _w2r(env, _fruit_reference_world(env, current, scene))
        candidate_pos = _w2r(env, _fruit_reference_world(env, candidate, scene))
        skin = (float(np.linalg.norm(candidate_pos - current_pos))
                - _apple_radius(current) - _apple_radius(candidate))
        if skin < float(args_cli.retarget_min_mate_gap_m):
            _RETARGET_VETO_REASON[0] = ("contact-while-gripping" if committed
                                        else "touching-mate-during-approach")
            return True
    except Exception as exc:
        _RETARGET_VETO_REASON[0] = "contact-validation-error"
        if args_cli.diag:
            print(f"[retarget] contact validation failed: {exc}")
        return True
    return False


def _draw_bboxes(img, meta, color=(0, 255, 255), thick=2):
    """Draw boxes from a (4,5) [visible,x0,y0,x1,y1]-normalised meta onto an (H,W,3) tensor,
    in place. color = RGB. Used inline (--bbox)."""
    H, W = int(img.shape[0]), int(img.shape[1])
    c = torch.tensor(list(color), dtype=img.dtype, device=img.device)
    for row in meta:
        if float(row[0]) < 0.5:
            continue
        x0 = max(0, min(W-1, int(row[1]*W))); x1 = max(0, min(W-1, int(row[3]*W)))
        y0 = max(0, min(H-1, int(row[2]*H))); y1 = max(0, min(H-1, int(row[4]*H)))
        img[y0:y0+thick, x0:x1+1] = c; img[max(0, y1-thick):y1+1, x0:x1+1] = c
        img[y0:y1+1, x0:x0+thick] = c; img[y0:y1+1, max(0, x1-thick):x1+1] = c
    return img






def _gripper_bbox_from_segmentation(env, camera="ego"):
    return _sensor_gripper_bbox_from_segmentation(
        env, camera, options=args_cli)



def _gripper_bboxes(env, cameras):
    rows = [_gripper_bbox_from_segmentation(env, c) for c in cameras]
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.stack(rows).astype(np.float32, copy=False)






def _update_ghost_goal(env, goal_pos_robot, goal_quat_wxyz_robot):
    """Display-only translucent gripper marker at cuRobo's goal TCP pose (--ghost_goal).
    It carries no UsdPhysics APIs, so PhysX never registers it: it cannot touch the arm or
    the apples. Any failure is swallowed so it can never break a collection run."""
    try:
        from pxr import UsdGeom, Gf
        rb = env.unwrapped.scene["robot"]
        bn = list(rb.data.body_names)
        bi = bn.index("base_link") if "base_link" in bn else 0
        bp = rb.data.body_pos_w[0, bi].detach().cpu().numpy().astype(np.float64)
        bq = rb.data.body_quat_w[0, bi].detach().cpu().numpy().astype(np.float64)  # wxyz
        gp = np.asarray(goal_pos_robot, dtype=np.float64)
        world_pos = bp + _quat_to_R(bq) @ gp
        wq = _quat_mul(bq, np.asarray(goal_quat_wxyz_robot, dtype=np.float64))  # wxyz
        stage = _apple_base_cfg().get_current_stage()
        if stage is None:
            return
        root = "/World/GhostGoal"
        if not stage.GetPrimAtPath(root).IsValid():
            UsdGeom.Xform.Define(stage, root)

            def _box(name, translate, scale):
                g = UsdGeom.Cube.Define(stage, f"{root}/{name}")
                g.CreateSizeAttr(2.0)
                g.CreatePurposeAttr(UsdGeom.Tokens.default_)   # renders in the RTX cameras
                g.CreateDisplayColorAttr([Gf.Vec3f(0.0, 0.9, 1.0)])
                g.CreateDisplayOpacityAttr([0.35])
                xg = UsdGeom.Xformable(g); xg.ClearXformOpOrder()
                xg.AddTranslateOp().Set(Gf.Vec3d(*translate))
                xg.AddScaleOp().Set(Gf.Vec3f(*scale))

            # gripper marker in the TCP frame: +Z = approach, fingers open along Y
            _box("palm",     (0.0,  0.000, -0.040), (0.008, 0.032, 0.006))
            _box("finger_l", (0.0,  0.030, -0.014), (0.006, 0.006, 0.030))
            _box("finger_r", (0.0, -0.030, -0.014), (0.006, 0.006, 0.030))

        xf = UsdGeom.Xformable(stage.GetPrimAtPath(root))
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*world_pos.tolist()))
        xf.AddOrientOp().Set(Gf.Quatf(float(wq[0]), float(wq[1]), float(wq[2]), float(wq[3])))
    except Exception as e:
        print(f"[ghost_goal] {type(e).__name__}: {e}")


def _branch_obstacles_enabled() -> bool:
    """Are the hedge_v2 branches in this run, published to the planner?

    Only on a scene with branches and without obstacles of its own (collect_scenes), and only
    with --tune hedge_branch on; elsewhere the branches do not exist at all.
    """
    spec = _scene_spec()
    return spec.branches and not spec.own_obstacles and bool(getattr(args_cli, "hedge_branch", True))


def _v2_cfg():
    from piper_harvest_lab.tasks.manager_based.apple_picking import apple_picking_v2_env_cfg as v2
    return v2


def _branch_grip_clearance(env, nm, gc, psi):
    """Clearance between the gripper and the branch of its own apple, at the grasp point.

    Tells whether the branch only forces a side approach or prevents the grasp: the grasp
    closes ~8 mm above the fruit centre, not from below, and the branch sits 10-30 mm
    above the stem, so only a few millimetres may be left between them.

    The gripper is the swept boxes of ``collision_geom.GRIPPER_SWEEP_BOXES`` (measured on
    the link7/link8 + gripper_base STLs, also used by ``_corridor_margin``), written in the
    grasp frame (lat = tangential, vert = world z, zeta = along the approach, 0 at the
    grasp centre). Not the prim bboxes: the visual bbox of link8 in the asset is 284 mm
    long against link7's 70, which would put the top of the gripper 19 cm too high. Being
    swept, the boxes also contain where the gripper has passed, so the measure errs on the
    side of caution.

    Returns ``(dz, d3, info)``: ``dz`` vertical clearance between the highest point of the
    gripper and the bottom of the branch; ``d3`` minimum distance between the two solids
    (negative = interpenetration). ``info['per_box']`` separates the fingers, at the fruit,
    from the palm, at least 57 mm further back on the side away from the branch.
    """
    if not _branch_obstacles_enabled():
        return None
    try:
        v2 = _v2_cfg()
        plan = v2._branch_plans_v2.get(nm)
        if plan is None or nm not in v2._branch_shown_v2:
            return None
        gc = np.asarray(gc, dtype=np.float64)
        psi = float(psi)
        d_hat = np.array([np.cos(psi), np.sin(psi), 0.0])
        t_hat = np.array([-np.sin(psi), np.cos(psi), 0.0])
        near = _w2r(env, np.asarray(plan.near, dtype=np.float64))
        far = _w2r(env, np.asarray(plan.far, dtype=np.float64))
        pts = near + np.linspace(0.0, 1.0, 256)[:, None] * (far - near)
        v = pts - gc
        c = np.column_stack([v @ t_hat, v[:, 2], v @ d_hat])       # (lat, vert, zeta)
        rad = float(plan.radius_m)
        gc_w_z = float(_r2w(env, gc)[2])
        bottom = float(plan.near[2]) - rad
        per_box, top_all, d3_all = {}, -np.inf, np.inf
        for label, (llo, lhi, vlo, vhi, zlo, zhi) in zip(
                ("fingers", "palm"), collision_geom.GRIPPER_SWEEP_BOXES):
            lo = np.array([llo, vlo, zlo])
            hi = np.array([lhi, vhi, zhi])
            outside = np.maximum(lo - c, 0.0) + np.maximum(c - hi, 0.0)
            d3 = float(np.min(np.linalg.norm(outside, axis=1))) - rad
            top = gc_w_z + float(vhi)
            per_box[label] = (bottom - top, d3)
            top_all = max(top_all, top)
            d3_all = min(d3_all, d3)
        return float(bottom - top_all), float(d3_all), {
            "top": float(top_all), "bottom": bottom, "gc_z": gc_w_z, "per_box": per_box}
    except Exception as exc:
        print(f"[BRANCH][WARN] gripper-branch measure: {type(exc).__name__}: {exc}")
        return None


def _build_branch_obstacles(env, scene=None):
    """Descriptors of the scene's boxes for the planner, in the base_link frame: the scene's own
    (SceneServices.planner_obstacles) whenever it declares them, whatever --tune hedge_branch
    says; else the hedge_v2 branch slots while the branches are on.

    Unlike the fruit, the branch is a legitimate obstacle: it is rigid and the arm cannot
    move it, so publishing it does not turn a reachable pick into a planning failure, while
    leaving it out would plan straight through it. The slots are always five with fixed
    names and dimensions (cuRobo freezes them at load time); ``enabled`` marks the branches
    that exist now: those that had room above the apple and whose apple has not detached.
    """
    own = scene is not None and scene.planner_obstacles is not None
    if not own and not _branch_obstacles_enabled():
        return []
    try:
        rows = scene.planner_obstacles if own else _v2_cfg().get_branch_obstacles_world()
    except Exception as exc:
        print(f"[BRANCH][WARN] obstacles unavailable: {type(exc).__name__}: {exc}")
        return []
    out = []
    for row in rows:
        pos_r = _w2r(env, np.asarray(row["pos"], dtype=np.float64))
        out.append({"name": str(row["name"]),
                    "pos": [float(pos_r[0]), float(pos_r[1]), float(pos_r[2])],
                    "dims": [float(v) for v in row["dims"]],
                    "enabled": bool(row["enabled"])})
    return out


def _planner_obstacle_slots(scene) -> int:
    """How many boxes of the scene the planner world holds, fixed when the planner starts
    (CUROBO_OBS_N, next to the basket cube): the scene's own obstacles when it declares them,
    else the hedge_v2 branch slots while the branches are on, else none."""
    if scene.planner_obstacles is not None:
        return len(scene.planner_obstacles)
    return len(_v2_cfg().V2_BRANCH_NAMES) if _branch_obstacles_enabled() else 0


def _build_basket_obstacles(env, scene=None):
    """Obstacle descriptors (base_link frame) for the planner's world.

    Two things at most: the static basket cube (only under --basket_obstacle),
    and the scene's boxes (see :func:`_build_branch_obstacles`): its own
    obstacles, or on hedge_v2 one elongated box per live branch above an apple.
    Non-target fruit is not published: cuRobo
    cannot physically push an apple aside, so a neighbour cuboid only turns a
    reachable pick into a planning failure. Depth safety comes from
    collector-side pick-order constraints and the swept-corridor margin
    (_corridor_margin).
    """
    out = []
    if getattr(args_cli, "basket_obstacle", False):
        # Static basket cube centred slightly below the drop target so it wraps
        # the basket body and rim. It is suspended during basket choreography.
        try:
            _drop_r, _bmeta = _bucket_drop_target_r(env, 0.0)
            if _drop_r is not None:
                out.append({"name": "obs_basket",
                            "pos": [float(_drop_r[0]), float(_drop_r[1]),
                                    max(0.12, float(_drop_r[2]) - 0.10)],
                            "dim": 0.30,
                            "enabled": not _BASKET_OBS_SUSPENDED[0]})
        except Exception:
            pass
    out.extend(_build_branch_obstacles(env, scene))
    return out


# Why each discarded episode was discarded, in order. A run that saves nothing
# must not exit 0 with an empty dataset (that failure is invisible to any script
# that only checks the return code), so collector_runtime reports these and exits non-zero.
_DISCARD_REASONS = []


def _die(rc):
    """Flush output and terminate with the requested process exit code.

    Call this after finalizing the dataset and closing the planner server. It is
    also safe during argument validation, before simulator resources are built.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(rc))
# Apples whose touching-pair lower-first reachability probe failed this scene state: the pick
# loop populates this (cleared on every detach), and _apples_sorted treats their touching-above
# occluder as hard (defers them) so the reachable upper is picked first. Reset per episode.
_PROBE_DEFERRED = set()
# --tune single_arc_visibility: how many picks asked for the framing constraint and on how
# many of them the family of curves could not satisfy it. Run tally, printed at the end,
# so that the unsatisfiable case is counted and declared.
_FRAMING_TALLY = {"picks": 0, "unsatisfiable": 0}
# --dag_pick_order sweep continuity: robot-frame position of the current/previous pick's
# target; the next sort prefers the nearest visible apple (continuing from
# wherever the wrist already is). Reset per episode next to _PROBE_DEFERRED.clear().
_DAG_ORDER_LAST_PICK = [None]
# name -> set(flags) from the last plan (top_down_fallback / cycle_broken): consumed
# by the TUG section (short+angled pull when the stack-bottom below is covered or
# probe-deferred).
_DAG_ORDER_FLAGS = {}
# HOME ego-visibility snapshot: {name: 1.0/0.0}, captured once per episode at
# the settled home pose with a three-frame majority vote. None selects the
# geometry-only opening.
_HOME_EGO_VIS = [None]
# In-leg mate-guard trip flag: set by exec_seg when the touching mate's
# live stem force crosses the guard limit mid-leg; the TUG ladder reads it to retry
# a shallower rung instead of treating the early stop as a completed pull.
_MATE_TRIP = [False]
# Mid-episode fresh home vote (sort-at-home): True only between the
# post-return 3-frame vote and the sort that consumes it -- _dag_order_ego then
# serves the vote instead of the instantaneous read.
_HOME_VOTE_MID = [False]
# --basket_obstacle: True while the basket choreography runs (approach/descend/release/
# retreat/return legs start at the basket -> the cube must be disabled or every plan
# fails); False for all other legs so gross/approach motion can never graze the basket.
_BASKET_OBS_SUSPENDED = [False]


def _dag_order_reorder(items, pts, ego_sig, prom_fn, deferred, diag, last_pick_pos=None):
    """Pure --dag_pick_order branch of `_apples_sorted`: build
    `pick_order.Apple` objects from the `(name, pos_robot, radius)` `items` /
    `pts` the caller already gathered, run the constraint-DAG planner, and
    reorder `items` to match its plan. No env/Isaac access -- everything needed
    is passed in -- so this is unit-testable standalone.

    `ego_sig`, `prom_fn`: name -> value callables, pre-resolved by the caller so
    this stays a pure reorder -- the "all ego-vis or none" / "all front-cam
    prominence or none" rules live at the call site in `_apples_sorted`, next
    to the args_cli-gated signals (`ego`, `bb`) they read.
    `deferred`: forwarded as-is to `plan_pick_order` (Apple instances or plain
    name strings both work -- see `pick_order.plan_pick_order` docstring).

    Returns `items` reordered to match the plan. Any name absent from the plan
    (should not happen -- `plan_pick_order` is complete over its input) keeps
    its original relative order, appended at the end.
    """
    if not items:
        return items
    apples = [
        _OrderApple(items[i][0], pts[i], items[i][2],
                  ego_vis=ego_sig(items[i][0]), prominence=prom_fn(items[i][0]))
        for i in range(len(items))
    ]
    plan = _dag_plan(apples, deferred=deferred, last_pick_pos=last_pick_pos)
    _DAG_ORDER_FLAGS.clear()
    _DAG_ORDER_FLAGS.update({d.name: set(d.flags) for d in plan})
    order = [d.name for d in plan]
    print("[ORDER-DAG] order: " + " > ".join(order))
    for i, d in enumerate(plan):
        if diag:
            print(f"[ORDER-DAG] {i}. {d.name} reasons={d.reasons} flags={sorted(d.flags)}")
        if "top_down_fallback" in d.flags:
            print(f"[ORDER-DAG][FLAG] {d.name}: top_down_fallback "
                  f"(deferred stack-bottom bypassed, uppers freed early)")
        if "cycle_broken" in d.flags:
            print(f"[ORDER-DAG][FLAG] {d.name}: cycle_broken "
                  f"(unsatisfiable constraint DAG on the remaining set; broke by min in-degree)")
    by_name = {it[0]: it for it in items}
    ordered_names = [nm for nm in order if nm in by_name]
    seen = set(ordered_names)
    leftover = [it for it in items if it[0] not in seen]
    return [by_name[nm] for nm in ordered_names] + leftover


def _apples_sorted(env, scene):
    """The pick order of _collector_pick_order, re-ranked by the scene when it gives an order."""
    items = _collector_pick_order(env, scene)
    return items if scene.order is None else scene.order(env, items)


def _collector_pick_order(env, scene):
    """Policy-friendly pick order.

    Keep hard safety first: do not tug an upper apple while another sits below it,
    and do not reach behind a nearer radial occluder. Among safe front-layer
    candidates, prefer apples near the hedge/robot centre before periphery.
    Returns ``[(name, pr_robot, radius), ...]``.
    """
    items = []
    _gone = set(_detached_names()) | set(_bucket_names())
    for n in RED_APPLE_NAMES:
        if n not in env.unwrapped.scene.keys() or n in _gone:
            # Detached or bucketed apples contribute no approach/tug edges to
            # the live-fruit ordering graph.
            continue
        pw = _fruit_reference_world(env, n, scene)
        if np.any(np.abs(pw) > HIDDEN_THRESHOLD):
            continue
        items.append((n, _w2r(env, pw), _apple_radius(n)))
    pts = [it[1] for it in items]
    bb = _front_bboxes(env, scene.segmentation_index) if args_cli.camera_driven_selection else None
    ego = (_wrist_visibility_bboxes(env, args_cli.wrist_retarget_camera, scene.segmentation_index)
           if (args_cli.camera_driven_selection and args_cli.visible_first_selection) else None)

    def _vis_rank(name):
        try:
            k = int(name.split("_")[-1]) - 1
        except Exception:
            return 2
        if ego is not None and 0 <= k < len(ego) and float(ego[k][0]) >= 0.5 \
                and _bbox_prominence_row(ego[k]) >= float(args_cli.wrist_retarget_score_min):
            return 0
        if bb is not None and 0 <= k < len(bb) and float(bb[k][0]) >= 0.5:
            return 1
        return 2

    # Per-apple: hard occlusion (hardocc = primary defer key), tug-safety below (lower-first),
    # radial occlusion (occ), centrality (|y|), distance. Precomputed once so the cluster
    # anchors below can share the min occ / min centre across a cluster's members.
    _touch_m = float(args_cli.touch_pair_m)
    base = []
    for _i, _pi in enumerate(pts):
        _ri = float(np.hypot(_pi[0], _pi[1])); _ai = float(np.arctan2(_pi[1], _pi[0]))
        _occ = _below = _hardocc = 0
        for _j, _pj in enumerate(pts):
            if _j == _i:
                continue
            _rj = float(np.hypot(_pj[0], _pj[1])); _aj = float(np.arctan2(_pj[1], _pj[0]))
            _dang = abs((_aj - _ai + np.pi) % (2 * np.pi) - np.pi)
            # j occludes i only if nearer and within the two radii (+2cm) of the robot->i line:
            # a fruit that is nearer in depth but far off-axis does not block the approach.
            if _rj < _ri - 1e-3 and _rj * float(np.sin(_dang)) < (items[_i][2] + items[_j][2] + 0.02):
                _occ += 1
                # Hard occlusion = j genuinely blocks i's radial approach, so i must wait for the
                # front layer to clear (hardocc is the primary sort key -> defer). Exception
                # (touching-pair lower-first): if j touches i (< touch_pair_m) and sits
                # clearly above it, i is the lower knock-victim of the pair and can be grasped
                # from below/front first (so it is already off the stem & safe when j is later
                # tugged) -> j is a soft occluder and does not defer i. A non-touching front
                # apple, or a touching apple below/level, stays hard.
                # Size-relative test: the two supports along the pair axis + touch_pair_m
                # (the same test run_episode uses for the touching-pair centre grasp).
                _uv2 = np.asarray(_pj, dtype=np.float64) - np.asarray(_pi, dtype=np.float64)
                _touching = (float(np.linalg.norm(_uv2))
                             < _apple_support(items[_j][0], _uv2)
                             + _apple_support(items[_i][0], _uv2) + _touch_m)
                # "above" requires vertical dominance (dz > dxy). A mostly
                # side-by-side pair is not a stack and remains front-first.
                _dz_ji = float(_pj[2] - _pi[2])
                _dxy_ji = float(np.hypot(_pj[0] - _pi[0], _pj[1] - _pi[1]))
                _j_above_i = _dz_ji > 0.015 and _dz_ji > _dxy_ji
                # A touching-above occluder is soft (does not defer i) only if i's lower-first
                # grasp is actually reachable. If the reachability probe failed (i in
                # _PROBE_DEFERRED), treat it as hard so i is deferred and the reachable upper is
                # picked first (front-first fallback).
                if not (_touching and _j_above_i and items[_i][0] not in _PROBE_DEFERRED):
                    _hardocc += 1
            # j blocks i's downward tug if within BELOW_R horizontally and lower -> pick the
            # lower one first (tug-safety; also makes the touching knock-victim precede its
            # knocker among equally-reachable apples). Same vertical-dominance gate as
            # _j_above_i: a lateral neighbor (dxy > dz) is not in the tug path.
            _dz_ij = float(_pi[2] - _pj[2])
            _dxy_ij = float(np.hypot(_pj[0] - _pi[0], _pj[1] - _pi[1]))
            if _dz_ij > 1e-3 and _dxy_ij < BELOW_R and _dz_ij > _dxy_ij:
                _below += 1
        # hardocc appended last so grp_occ/grp_center/_mo/_mc (base[k][1], base[k][2]) below
        # keep referencing occ/centre.
        base.append((_below, _occ, abs(float(_pi[1])), float(np.linalg.norm(_pi)), _hardocc))

    # --- cluster pick-order: peel clusters from the outside (3+),
    # take the lower of a close pair (2). rank orders within a cluster; the cluster
    # shares its members' min occ + min centre (grp_occ/grp_center) so that
    #   (a) it stays contiguous at its most-central / most-reachable slot, and
    #   (b) the lower stacked member is not sunk by `occ`: the lower apple is exactly
    #       the one the upper radially occludes, i.e. the one that should be picked first.
    # Isolated apples keep rank 0 and grp==base, so the base (below, occ, centre,
    # distance) order is unchanged for them.
    rank_in_cluster = [0] * len(items)
    grp_occ = [b[1] for b in base]
    grp_center = [b[2] for b in base]
    if args_cli.cluster_pick_order and len(items) > 1:
        parent = list(range(len(items)))

        def _find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        _depth_tol = float(args_cli.cluster_depth_tol)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                thr = float(items[i][2] + items[j][2] + args_cli.cluster_gap_m)
                # Depth-split: a cluster requires the same height; a front/back pair picks the
                # front one first. Group two apples only if they sit at a similar depth (radial R from
                # base). A front/back pair (same height, different depth) is not a peel-cluster:
                # skipping it here leaves the normal (below, occ, centre, distance) order in
                # charge, which already prefers the nearer (front) apple (occ + dist).
                _Ri = float(np.hypot(pts[i][0], pts[i][1]))
                _Rj = float(np.hypot(pts[j][0], pts[j][1]))
                if abs(_Ri - _Rj) > _depth_tol:
                    continue
                if float(np.linalg.norm(pts[j] - pts[i])) < thr:
                    parent[_find(i)] = _find(j)
        roots = [_find(k) for k in range(len(items))]
        for r in set(roots):
            members = [k for k in range(len(items)) if roots[k] == r]
            if len(members) == 2:
                members.sort(key=lambda k: float(pts[k][2]))          # lower first
            elif len(members) >= 3:
                c = np.mean([pts[k] for k in members], axis=0)
                # For a 4-cluster, start from the nearest external-upper member ->
                # external (far from cluster centre) first, then upper (high z), then nearer
                # (small R). Tug-safety still dominates: the `below` term (first in key()) keeps
                # any apple that has one directly beneath it after that lower one regardless.
                members.sort(key=lambda k: (-float(np.linalg.norm(pts[k] - c)),   # external
                                            -float(pts[k][2]),                    # upper
                                            float(np.hypot(pts[k][0], pts[k][1]))))  # nearer (front)
            for rk, k in enumerate(members):
                rank_in_cluster[k] = rk
            _mo = min(base[k][1] for k in members)
            _mc = min(base[k][2] for k in members)
            for k in members:
                grp_occ[k] = _mo
                grp_center[k] = _mc

    def prominence(name):
        # Front-camera prominence = sqrt(bbox area) weighted by centrality.  A
        # linear area term would starve the smallest authored apple
        # even when it is fully visible and near the image centre:
        # 0.74 scale means ~0.55x box area.  The square root keeps visibility/
        # apparent size meaningful without letting asset scale dominate sight.
        if bb is None:
            return 0.0
        try:
            k = int(name.split("_")[-1]) - 1
        except Exception:
            return 0.0
        if k < 0 or k >= len(bb) or float(bb[k][0]) < 0.5:
            return 0.0
        _, x0, y0, x1, y1 = (float(v) for v in bb[k])
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        central = 1.0 - min(1.0, float(np.hypot(cx - 0.5, cy - 0.5)) / 0.707)
        return float(np.sqrt(area)) * central

    if getattr(args_cli, "dag_pick_order", False):
        # --dag_pick_order delegates to the constraint-DAG planner and reuses the per-apple
        # inputs gathered above (items/pts/ego/bb/prominence/_PROBE_DEFERRED) --
        # nothing about how positions/radii/visibility are read changes, only
        # the ranking does.
        def _dag_order_ego(name):
            # For the episode opening, use the three-frame-majority HOME snapshot captured at the
            # settled home pose instead of a live single frame; without it fall back to None = pure
            # deterministic geometry. Live ego takes over from the second pick / retargets onward.
            if _DAG_ORDER_LAST_PICK[0] is None or _HOME_VOTE_MID[0]:
                # opening snapshot, or the fresh post-return vote (sort-at-home)
                _hv = _HOME_EGO_VIS[0]
                if _hv is None:
                    return None
                # Blind-camera guard, same as the live branch below. From the home pose the wrist camera
                # often sees no apple at all (it points at the standoff, not at the canopy). Read as
                # coverage, that all-zero snapshot marks every apple "occluded", bypasses every lower-first
                # tug edge and hands the opening to the top of a stack (top_down_fallback), while the
                # re-sort a moment later, with the camera seeing, puts the bottom apple first. A camera
                # that sees nothing is not reporting coverage.
                if not any(v > 0.5 for v in _hv.values()):
                    return None
                return _hv.get(name)
            # Same ego-visible gate _vis_rank uses above (column 0 >= 0.5 and the
            # ego bbox-prominence score clears wrist_retarget_score_min),
            # collapsed to 0.0/1.0; None (unknown -> treated visible by the
            # module) only when the signal itself is unavailable
            # (camera_driven_selection / visible_first_selection off).
            if ego is None:
                return None
            # Blind-camera guard: a re-sort can run while the wrist is returning from the basket and
            # sees nothing -- every apple reads vis=0, the stack bottom gets
            # classified "covered" and its lower-first edge is falsely bypassed
            # (top_down_fallback -> an upper-first pull that can knock the bottom apple off).
            # A camera that sees no apple at all is not reporting coverage, it
            # is just pointed elsewhere -> treat the signal as unknown.
            if not any(float(row[0]) >= 0.5
                       and _bbox_prominence_row(row) >= float(args_cli.wrist_retarget_score_min)
                       for row in ego):
                return None   # sliver-hole: a tiny bbox must not count as "seeing"
            try:
                k = int(name.split("_")[-1]) - 1
            except Exception:
                return 0.0
            if 0 <= k < len(ego) and float(ego[k][0]) >= 0.5 \
                    and _bbox_prominence_row(ego[k]) >= float(args_cli.wrist_retarget_score_min):
                return 1.0
            return 0.0

        # Prominence is all-or-none across the scene (front-cam prominence and
        # the module's geometric proxy have different units and must never be
        # mixed in the same scene): pass the real front-cam value for every apple when `bb`
        # exists, else None for every apple so the module falls back to its own
        # geometric proxy uniformly.
        _dag_order_prom = prominence if bb is not None else (lambda _name: None)
        return _dag_order_reorder(items, pts, _dag_order_ego, _dag_order_prom,
                                  frozenset(_PROBE_DEFERRED), bool(args_cli.diag),
                                  last_pick_pos=_DAG_ORDER_LAST_PICK[0])

    _depth_band = float(args_cli.front_first_band_m)
    def key(i):
        # Front-first: nearness (radial depth R=hypot(x,y)) dominates centrality: the nearest
        # depth band is peeled first and the back cluster waits until the front layer is clear.
        # Ahead of the band stays `below` (hard tug-safety: never pick an apple with one directly
        # beneath it). Within a band (~one apple depth), order by occlusion -> cluster rank
        # (lower/external) -> centrality -> exact distance, so a same-depth cluster stays
        # contiguous; the band provides that contiguity, so grp_occ/grp_center are not needed.
        below, occ, center, dist, hardocc = base[i]
        band = round(float(np.hypot(pts[i][0], pts[i][1])) / max(1e-6, _depth_band))
        # hardocc first (pick the accessible apple / touching-pair lower-first): an apple
        # genuinely blocked by a nearer non-touching-above apple is deferred until the front layer
        # clears (the per-pick re-sort drops its hardocc to 0 once its blocker is picked, so a
        # chain like apple_1->apple_2->apple_3 resolves dynamically). A touching lower knock-
        # victim (apple_1 under apple_4) is not hard-blocked, so `below` then orders it
        # before its upper knocker -> it is picked & safe before the knocker is tugged.
        if args_cli.camera_driven_selection:
            # Visibility-first: among reachable (hardocc) + tug-safe (below) apples, pick
            # the most prominent in the front cam, then nearest depth band as tiebreak. A front
            # apple is naturally big+central=prominent, so this keeps front-first in the cases
            # above (via occ + prominence), but lets a clearly-visible lower apple beat a
            # near-but-high/occluded one. Prominence=0 when the front bbox is missing -> falls
            # back to (hardocc, below, occ, band, ...) = pure reach/depth order.
            return (hardocc, below, occ, _vis_rank(items[i][0]), -prominence(items[i][0]), band,
                    rank_in_cluster[i], center, dist)
        return (hardocc, below, band, occ, rank_in_cluster[i], center, dist)

    return [items[i] for i in sorted(range(len(items)), key=key)]


def _corridor_margin(others, gc, psi, finger_solid=False, roll_deg=0.0):
    """Min clearance (m) of the approach corridor at azimuth psi against neighbor spheres.

    Swept boxes (measured from link7/link8 STL + gripper_base in the planner-frame
    grasp orientation; local +Z=approach, +Y=finger-opening/tangential, +X=down):
      fingers+carriage: |lat| in [0, 0.061] is blocked for non-target apples
                        (the between-fingers space is reserved for the target),
                        |vert| <= 0.029, zeta in [-0.25, +0.015]
      palm:             lat in [-0.040, +0.031], |vert| <= 0.0725, zeta in [-0.30, -0.057]
    others = [(pr_robot, radius), ...] neighbor apples; gc = grasp center (robot frame).

    finger_solid=True: model the real two-finger solid (open gap, tapered tip) rolled
    about the approach axis by roll_deg, instead of the reserved-gap box. Used only by
    the cluster gap-thread roll search so it can see a neighbor nesting between the
    fingers (a blade-edge graze) rather than a head-on ram. The default (False) keeps
    the conservative reserved-gap box for the clear-side azimuth path unchanged.
    """
    d = np.array([np.cos(psi), np.sin(psi), 0.0])
    ty = np.array([-np.sin(psi), np.cos(psi), 0.0])
    m = np.inf

    def box_margin(c, rr, y0, y1, x0, x1, z0, z1):
        dy = max(y0 - c[0], 0.0, c[0] - y1)
        dx = max(x0 - c[1], 0.0, c[1] - x1)
        dz = max(z0 - c[2], 0.0, c[2] - z1)
        return float(np.sqrt(dx * dx + dy * dy + dz * dz)) - rr

    if finger_solid:
        # Single source of truth: collision_geom owns the finger solid, because the
        # pick-order DAG asks the same question (can these fingers thread past that
        # mate?) and must not answer it from a second copy of the geometry.
        return collision_geom.finger_thread_margin(others, gc, psi, roll_deg)

    for pr, rr in others:
        v = np.asarray(pr, dtype=np.float64) - gc
        c = (float(v @ ty), float(v[2]), float(v @ d))     # (lat, vert, zeta)
        # Swept-corridor boxes shared with collision_geom (single source of
        # truth: the feasibility oracle's B->C sweep uses the same volumes).
        for (llo, lhi, vlo, vhi, zlo, zhi) in collision_geom.GRIPPER_SWEEP_BOXES:
            m = min(m, box_margin(c, rr, llo, lhi, vlo, vhi, zlo, zhi))
    return m


def _clear_side_grasp(others, gc, yaw, fruit_half_width, required_margin):
    """Smallest useful translation of the whole approach, including its grasp.

    The open aperture supplies the lateral budget: a shifted grasp must still
    contain the target. No free-standing maximum excursion, and no diagonal
    return to the obstructed radial in the last centimetres.
    """
    gc = np.asarray(gc, dtype=np.float64)
    tangent = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    budget = max(0.0, collision_geom.FINGER_OPEN_HALF_APERTURE_M - fruit_half_width)
    before = _corridor_margin(others, gc, yaw)
    if before >= required_margin or budget <= 0.0:
        return gc.copy(), np.zeros(3), before, before
    tried = [(0.0, before)]
    for length in np.unique(np.r_[np.arange(CLEAR_SIDE_SHIFT_STEP_M, budget,
                                           CLEAR_SIDE_SHIFT_STEP_M), budget]):
        for sign in (1.0, -1.0):
            offset = float(length * sign)
            margin = _corridor_margin(others, gc + offset * tangent, yaw)
            tried.append((offset, margin))
        if max(m for _, m in tried) >= required_margin:
            break
    best = max(m for _, m in tried)
    # Take the best reachable margin even when it falls short of `required_margin`.
    # Gating the shift on "clears the target or recovers 10 mm" would not work: in a
    # tight cluster neither is reachable inside the aperture budget, so the partial
    # improvement would be discarded and the arm would go in on the obstructed radial.
    # The 2 mm equivalence tolerance already defines "the same corridor" for the
    # swept-box test, so a gain beyond it is real and worth the lateral motion --
    # and the smallest-offset rule below still keeps the excursion minimal.
    if best <= before + 0.002:
        return gc.copy(), np.zeros(3), before, before
    eligible = [(s, m) for s, m in tried if m >= best - 0.002]
    offset, after = min(eligible, key=lambda x: (abs(x[0]), -x[1]))
    shift = offset * tangent
    return gc + shift, shift, before, after


def _scene_apple_snapshot(env):
    """Visible red apples at episode start: name + world/robot pos + radius. Used to
    count targets (the strict 'all bucketed' criterion) and to record the scene in the
    failed-episode JSON for later visual replay."""
    out = []
    for n in RED_APPLE_NAMES:
        if n not in env.unwrapped.scene.keys():
            continue
        pw = _apple_world(env, n)
        if np.any(np.abs(pw) > HIDDEN_THRESHOLD):
            continue
        out.append({"name": n, "world": pw.tolist(),
                    "robot": _w2r(env, pw).tolist(), "radius": float(_apple_radius(n))})
    return out


def _force_scene(env, device, apples_world):
    """Deterministically override the apple layout: re-anchor each red apple's D6 stem at
    the given world position -- D6StemConstraint.reset(pos) teleports the apple and resets
    the stem (it re-stabilizes over the next ~30 frames) -- and park the rest far away. Lets
    us reproduce a saved (e.g. clustered) scene every run, since the RNG spawn isn't seedable."""
    bc = _apple_base_cfg()
    far = torch.tensor([100.0, 100.0, -100.0], device=device, dtype=torch.float32)
    cons = {getattr(c, "apple_name", None): c for c in getattr(bc, "_d6_constraints", [])}
    targets = {n: apples_world.get(n) for n in RED_APPLE_NAMES}   # the only fruit the scene spawns
    for name, wp in targets.items():
        c = cons.get(name)
        if c is None:
            continue
        pos = torch.tensor(wp, device=device, dtype=torch.float32) if wp is not None else far
        try:
            c.reset(pos)
        except Exception as e:
            print(f"[force_scene] {name} reset failed: {type(e).__name__}: {e}")
    # Re-arm the stem state machine after constraint.reset(); otherwise its
    # stabilization window has already elapsed and the D6 joint is not recreated.
    # Match the per-episode spawn sequence: joints are created at
    # frame 5, anchors calibrate + detach re-enables at frame 30 -- both inside
    # the caller's >=40-step re-stabilize loop.
    bc._stem_initialized = False
    bc._stabilization_frames = 0
    bc._joints_created = False


def _dump_failed_episode(out_dir, ep, seed, reason, apples0, n_apples0, bucketed,
                         per_apple_steps, home_err, home_ok, steps_ok, q_step0, q_final,
                         robot_root, apple_records, ep_actions):
    """Write a self-contained JSON for a discarded episode (scene + per-apple goals +
    results + the full 7D action sequence) so it can be replayed/inspected later."""
    d = Path(out_dir) / "failed_episodes"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "episode": int(ep), "seed": int(seed), "reason": reason,
        "n_apples0": int(n_apples0), "bucketed": int(bucketed),
        "all_bucketed": bool(n_apples0 > 0 and bucketed == n_apples0),
        "home_ok": bool(home_ok), "home_err": float(home_err), "steps_ok": bool(steps_ok),
        "per_apple_steps": [int(x) for x in per_apple_steps],
        "q_step0": [float(x) for x in q_step0], "q_final": [float(x) for x in q_final],
        "robot_root": {"pos": robot_root[0].tolist(), "quat": robot_root[1].tolist()},
        "apples0": apples0, "apple_records": apple_records, "actions": ep_actions,
    }
    fp = d / f"ep{int(ep):04d}.json"
    with open(fp, "w") as f:
        json.dump(payload, f)
    return str(fp)


def _obs_state(env, sim8, device, qmin8, qmax8, ee_pos, ee_rpy, *, include_ee_pose: bool):
    leader7 = inverse_map_sim_to_leader(sim8, qmin8, qmax8, device)
    s = torch.zeros(14 if include_ee_pose else 8, device=device, dtype=torch.float32)
    s[:7] = leader7
    s[7] = float(get_gripper_contact_tau(env))   # gripper.tau = real contact-force sensor [0,1.25] (matches teleop/eval/dagger)
    if include_ee_pose:
        s[8:11] = torch.tensor(ee_pos, device=device, dtype=torch.float32)
        s[11:14] = torch.tensor(ee_rpy, device=device, dtype=torch.float32)
    return s


def _action_leader7(sim8, device, qmin8, qmax8):
    return inverse_map_sim_to_leader(sim8, qmin8, qmax8, device)


def _episode_camera_aug(rng, args_cli):
    """Per-episode camera-realism decision (raw base + occasional tuned = domain randomization).

    Returns None for a raw episode (frames passed through untouched), or a per-camera config
    {cam_substr: {"expo": gain, "blur": sigma}} for a tuned episode. The look is calibrated on
    the real robot's recordings: the sim ego cam is too bright and the sim front cam is too dark
    and too sharp; a per-camera exposure bias + front blur match the real cameras. Exposure gets
    a per-episode +/- jitter so tuned episodes span normal to bright
    lighting. Decision is per-episode -> no per-frame flicker; a whole episode is raw or tuned.
    """
    if not bool(getattr(args_cli, "camera_realism", False)):
        return None
    if float(getattr(args_cli, "camera_realism_prob", 0.0)) <= 0.0:
        return None
    if float(rng.random()) >= float(args_cli.camera_realism_prob):
        return None  # raw episode
    j = float(args_cli.camera_expo_jit)
    # Correlate exposure across cameras with one shared
    # per-episode gain plus only a small per-camera decorrelation, instead of
    # two independent draws that could push ego dark while front goes bright
    # in the same scene (a pairing the real cameras do not show: their
    # brightness is stable across sessions).
    shared = 1.0 + float(rng.uniform(-j, j))
    dj = 0.25 * j
    ego_expo = float(args_cli.ego_expo_bias) * shared * (1.0 + float(rng.uniform(-dj, dj)))
    front_expo = float(args_cli.front_expo_bias) * shared * (1.0 + float(rng.uniform(-dj, dj)))
    return {
        "ego":   {"expo": ego_expo,   "blur": float(args_cli.ego_blur_sigma)},
        "front": {"expo": front_expo, "blur": float(args_cli.front_blur_sigma)},
    }


def _augment_visual(visual, cam_aug):
    """Apply a tuned per-camera look (exposure bias + blur) to a frame dict.

    ``cam_aug`` is the per-episode config from :func:`_episode_camera_aug` (never None here -- the
    caller only invokes this on tuned episodes). Each camera is matched by name substring ("ego" /
    "front"); unmatched cameras pass through. Returns uint8 RGB numpy per camera.
    """
    import cv2
    out = {}
    for name, img in visual.items():
        a = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if a.dtype != np.uint8:
            mx = float(np.nanmax(a)) if a.size else 1.0
            a = np.clip(a * (255.0 if mx <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        if a.ndim == 3 and a.shape[-1] == 4:
            a = a[..., :3]
        a = np.ascontiguousarray(a)
        cfg = None
        low = name.lower()
        for key, c in cam_aug.items():
            if key in low:
                cfg = c
                break
        if cfg is not None:
            if abs(cfg["expo"] - 1.0) > 1e-3:
                a = np.clip(a.astype(np.float32) * float(cfg["expo"]), 0, 255).astype(np.uint8)
            if float(cfg["blur"]) > 0.0:
                a = cv2.GaussianBlur(a, (0, 0), float(cfg["blur"]))
        out[name] = a
    return out


def _ego_auto_expose(img, target, min_gain, max_gain):
    """Deterministic per-frame software auto-exposure for one camera frame (--ego_auto_expose).

    Isaac's camera renderer has no auto-exposure (the real RealSense does), so a raw ego/
    wrist frame can render noticeably darker than the front camera under the same scene
    lighting. A per-frame scalar gain pushes the frame's mean brightness toward ``target``,
    clipped to [min_gain, max_gain]. The mean is taken on a 4x-downsampled view (mean over
    R,G,B and both spatial axes, a "gray" brightness proxy; HSV-V, the per-pixel max(R,G,B),
    would track the same brightness at the cost of an extra max-reduction), so the per-frame
    cost is negligible. Unlike _episode_camera_aug's per-episode exposure jitter, this is
    deterministic (no RNG) and reacts every frame like a real auto-exposure loop. Returns
    (uint8 RGB array, gain_applied).
    """
    a = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
    if a.dtype != np.uint8:
        mx = float(np.nanmax(a)) if a.size else 1.0
        a = np.clip(a * (255.0 if mx <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    a = np.ascontiguousarray(a)
    small = a[::4, ::4, ...]
    mean_v = float(small.mean()) if small.size else 0.0
    gain = float(np.clip(float(target) / max(1.0, mean_v), float(min_gain), float(max_gain)))
    # Highlight guard: do not push the
    # bright tail into clipping: cap the gain so the frame's p95 stays under ~235.
    if small.size:
        _p95 = float(np.percentile(small, 95))
        if _p95 > 1.0:
            gain = float(min(gain, max(float(min_gain), 235.0 / _p95)))
    out = np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out, gain


@dataclasses.dataclass(frozen=True)
class CollectorRig:
    """Read-only setup handed by collector_runtime.run() to every run_episode() call.

    Contains the shared resources used by one episode. The cross-episode
    counters (saved, _total_frames) flow
    through run_episode's signature and return value.
    """
    env: object                 # Isaac gym env
    device: object              # torch device
    recorder: object            # LeRobotRecorder
    cli: object                 # CuroboClient (separate planner process)
    cameras: object             # recorded camera keys
    gripper_bbox_cameras: object
    arm_idx: object             # sim joint indices of the 6 arm joints
    qmin6_np: object            # arm joint limits (numpy, 6)
    qmax6_np: object
    qmin8: object               # normalization bounds (torch, 8); arm limits in radians
    qmax8: object
    sim_fps: object
    push_obs: object            # callable(reset=...) -> publish the planner world
    read_arm: object            # callable() -> measured arm joints, np.float64 (6,)
    scene: object = SceneServices()   # what the scene gives the episode (scene_services.py)


def _sample_episode_home_target(q_step0, jit_rng, qmin6_np, qmax6_np, label="HOME"):
    """Sample one return target around this episode's measured home pose."""
    radius = min(
        max(0.0, float(args_cli.home_target_jitter_rad)),
        0.5 * max(0.0, float(args_cli.home_tol)),
    )
    target = _sample_near_joint_pose(
        q_step0,
        jit_rng,
        radius,
        qmin6_np,
        qmax6_np,
        min_linf=min(radius, max(0.0, 0.25 * radius)),
    )
    if args_cli.home_level_wrist:
        # Per-return variety only in j1..j3; wrist stays level. Halve the j2/j3
        # draw so the solved j5 offset (= -(dj2+dj3)) stays within the
        # home_guard_tol / home_tol budget around the (also level) q_step0.
        target[1] = q_step0[1] + 0.5 * (target[1] - q_step0[1])
        target[2] = q_step0[2] + 0.5 * (target[2] - q_step0[2])
        target = np.clip(_level_wrist(target, np.radians(float(args_cli.home_wrist_pitch_deg))),
                         qmin6_np, qmax6_np)
    if args_cli.diag and radius > 0.0:
        print(
            f"[home-target {label}] offset="
            f"{float(np.max(np.abs(target - q_step0))):.3f} rad"
        )
    return target





def _plan_episode(cli, env, q_queue, qmin6_np, qmax6_np, read_arm,
                  goal_pos, goal_quats, tag, step=None, wrist_neutral=False, aim=None,
                  aim_fallback=None, fruit=None, natural_audit=None, gaze_next=None):
    q_start = q_queue()
    requested_step = step or args_cli.max_step_rad
    effective_step = _effective_motion_step_rad(requested_step)
    if args_cli.ghost_goal and goal_quats:
        _update_ghost_goal(env, goal_pos, goal_quats[0])
    _soft = (wrist_neutral == "soft")
    # Same-branch request (--tune plan_same_branch, default on) for the two legs whose
    # cuRobo fallback can end on a twisted wrist branch, RETREAT and APPROACH_LINE*: the
    # plan turns j4 monotonically onto the other branch. The server's overshoot
    # test cannot see a monotonic branch change; the next leg (SETTLE, GRASP) then
    # unwinds it, and the collector's j6 pin turns the trade into a real roll.
    _same_branch = (bool(getattr(args_cli, "plan_same_branch", False))
                    and (tag == "RETREAT" or tag.startswith("APPROACH_LINE")))
    # Hard cap on the j4/j6 excursion of every cuRobo leg (--tune wrist_excursion_max_rad):
    # the server replans once on the start's branch and fails the rung otherwise.
    _cap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
    _extra = {}
    if _same_branch:
        _extra["wrist_same_branch"] = True
    if _cap > 0.0:
        _extra["wrist_excursion_max"] = _cap
    if _soft:
        # Clear-side + BASKET legs: soft wrist-neutral -- rank IK by |j4|+|j6| and
        # take the least-twisted branch without the hard CUROBO_WRIST_NEUTRAL_MAX gate
        # (a clear-side approach, or the extended side-basket reach, legitimately needs
        # a modest wrist offset; the base yaw carries the off-radial azimuth). Without
        # it the plain-IK fall-through lets cuRobo pick an arbitrary wrist branch
        # for the fixed basket (see the BASKET_APPROACH j4=0 pin below). curobo_client
        # .plan() can only send a boolean wrist_neutral, so route soft via the raw req.
        _req = {
            "cmd": "plan", "ori_mode": "tight", "ori_samples": 32,
            "q_sim": [float(x) for x in q_start],
            "goal_tcp_pos_robot": [float(x) for x in goal_pos],
            "goal_tcp_quat_wxyz_robot": [float(x) for x in goal_quats[0]],
            "goal_quats": [[float(x) for x in q] for q in goal_quats],
            "max_step_rad": float(effective_step), "timeout_s": 5.0,
            "wrist_neutral_soft": True,
            **_extra,
        }
        r = cli._request(_req, read_timeout_s=35.0)
    else:
        r = cli.plan(q_sim=q_start, goal_tcp_pos=goal_pos, goal_tcp_quat_wxyz=goal_quats[0],
                     goal_quats=goal_quats, max_step_rad=effective_step, timeout_s=5.0,
                     wrist_neutral=bool(wrist_neutral), extra=(_extra or None))
    tj = np.asarray(r["trajectory"], dtype=np.float64) if r.get("ok") else None
    if (tj is not None and aim is not None and aim_fallback is not None
            and bool(args_cli.approach_camera_pitch)
            and float(args_cli.approach_aim_backtrack_max_mm) > 0.0):
        # Never let the aiming make the path worse. Pitching the goal up changes the
        # pose cuRobo solves for, and on a folded reach its solution can loop back on
        # itself. Re-plan once at the un-led goal orientation and keep whichever path
        # goes backward less; the per-waypoint re-aim below then applies to the winner,
        # and it keeps positions, so the aiming still happens either way.
        _bt = _tip_backtrack_mm(tj)
        if _bt > float(args_cli.approach_aim_backtrack_max_mm):
            _r2 = (cli._request({**_req, "goal_tcp_quat_wxyz_robot":
                                 [float(x) for x in aim_fallback],
                                 "goal_quats": [[float(x) for x in aim_fallback]]},
                                read_timeout_s=35.0) if _soft else
                   cli.plan(q_sim=q_start, goal_tcp_pos=goal_pos,
                            goal_tcp_quat_wxyz=aim_fallback, goal_quats=[aim_fallback],
                            max_step_rad=effective_step, timeout_s=5.0,
                            wrist_neutral=bool(wrist_neutral),
                            extra=(_extra or None)))
            _tj2 = np.asarray(_r2["trajectory"], dtype=np.float64) if _r2.get("ok") else None
            _bt2 = _tip_backtrack_mm(_tj2) if _tj2 is not None else None
            if _tj2 is not None and _bt2 < _bt:
                print(f"[aim-backtrack {tag}] tip backtracked {_bt:.0f}mm "
                      f"-> falling back to the un-led orientation ({_bt2:.0f}mm)", flush=True)
                tj = _tj2
            else:
                print(f"[aim-backtrack {tag}] tip backtracks {_bt:.0f}mm "
                      f"and the fallback is no better: keeping the plan", flush=True)
    if tj is not None and aim is not None and bool(args_cli.approach_camera_pitch):
        # Per-waypoint camera-led aim on the cuRobo path: the positions stay cuRobo's,
        # the orientation is re-solved so the target is in the ego frame from the first
        # reachable waypoint instead of only near the end. On any failure the plan is
        # executed exactly as cuRobo made it.
        _tj_aim, _why = _reaim_leg(tj, aim, qmin6_np, qmax6_np, tag=tag,
                                   blend_frac=float(args_cli.approach_reaim_blend),
                                   rate=float(args_cli.approach_reaim_rate),
                                   wrist_neutral=(wrist_neutral is True),
                                   wrist_budget=bool(getattr(
                                       args_cli, "approach_reaim_wrist_budget", False)),
                                   fruit=fruit)
        if _tj_aim is not None:
            tj = _tj_aim
            if args_cli.diag:
                print(f"[reaim {tag}] {_why}", flush=True)
        else:
            print(f"[reaim {tag}] kept the cuRobo orientation: {_why}", flush=True)
    if (tj is not None and getattr(args_cli, 'natural_approach', False)
            and tag.startswith('APPROACH_LINE')):
        from natural_approach import plan as natural_plan
        if _pin_ik_ready():
            def _natural_pose(position, rotation, seed, anchor):
                return _ik_pose(position, _R_to_quat_wxyz(rotation), seed, qmin6_np, qmax6_np,
                                wrist_neutral=(wrist_neutral is True),
                                **({'anchor_twist_q': anchor, 'constrained_anchor': True}
                                   if anchor is not None else {}))
            _axis = _quat_to_R(goal_quats[0])[:, 2]
            _candidate, _natural_report = natural_plan(
                np.vstack([q_start, tj]), goal_pos, _axis, _pin_fk, _natural_pose)
        else:
            _candidate, _natural_report = None, dict(mode='fallback', reason='no_pinocchio')
        if _candidate is not None:
            tj = _candidate
        # Even a failed pose/cap is declared. The planned transport remains a
        # counted fallback; there is no partly replaced path and no retiming here.
        if natural_audit is not None:
            natural_audit(dict(tag=tag, **_natural_report))
        print(f"[NATURAL {tag}] {_natural_report['mode']}: {_natural_report['reason']}", flush=True)
    if (tj is not None and getattr(args_cli, 'gaze_transport', False)
            and tag.startswith('APPROACH_LINE') and gaze_next is not None):
        # --gaze_transport: the tip goes along the chord and the hand turns once, paced
        # by the arm; endpoints, final joint state, GRASP line and retimer are the
        # profile's. See gaze_transport.py. A failed plan keeps the planned leg, declared
        # in the audit.
        from gaze_transport import plan_guarded as gaze_plan
        _starts_at_q = bool(len(tj)) and np.allclose(tj[0], q_start, atol=1e-6)
        _gaze_ref = tj if _starts_at_q else np.vstack([q_start, tj])
        if _pin_ik_ready():
            # The GRASP line runs from the tip this leg actually reaches (the reference's last
            # sample, which can differ from goal_pos by millimetres) to the grasp point; the
            # tool axis is not that direction when the reachability ladder tilts it.
            _gaze_axis = (np.asarray(gaze_next, dtype=np.float64)
                          - np.asarray(_pin_fk(_gaze_ref[-1])[0], dtype=np.float64))
            # Planned in a separate interpreter, killed at a hard deadline (gaze_transport).
            _gaze_path, _gaze_report = gaze_plan(_gaze_ref, _gaze_axis, _PIN_URDF, _PIN_TCP,
                                                 qmin6_np, qmax6_np)
        else:
            _gaze_path, _gaze_report = None, dict(mode='fallback', reason='no_pinocchio')
        if _gaze_path is not None:
            tj = _gaze_path if _starts_at_q else _gaze_path[1:]
        if natural_audit is not None:
            natural_audit(dict(tag=tag, planner='gaze', **_gaze_report))
        print(f"[GAZE {tag}] {_gaze_report['mode']}: {_gaze_report['reason']}", flush=True)
    if args_cli.diag:
        j4 = (f"j4=[{tj[:,3].min():+.2f},{tj[:,3].max():+.2f}] "
              f"j6=[{tj[:,5].min():+.2f},{tj[:,5].max():+.2f}]") if tj is not None else "j4=- j6=-"
        lag = float(np.max(np.abs(read_arm() - q_start)))
        if _soft:
            wn = " wn=soft" if r.get("wrist_neutral") else " wn=soft-fail"
        elif r.get("wrist_neutral"):
            wn = " wn=1"
        elif wrist_neutral:
            wn = " wn=0"
        else:
            wn = ""
        _why = f" reason={r.get('reason')}" if r.get("status") != "ok" else ""
        print(f"[plan {tag}] status={r.get('status')}{_why} n_wp={r.get('n_waypoints')} "
              f"plan_s={r.get('plan_s')} max|dq|={r.get('max_step_rad')} "
              f"step_req={requested_step:.4f} step_eff={effective_step:.4f} {j4} "
              f"anchor_lag={lag:.3f}{wn} "
              f"fk_end={np.round(r.get('fk_end_tcp_pos',[]),4)} goal={np.round(goal_pos,4)}")
    return tj


@dataclasses.dataclass(frozen=True)
class SectionExecutionContext:
    """Explicit episode dependencies used while retiming and executing a section."""
    section_speed: dict
    jit_rng: object
    anchor_arm: object
    exec_seg: object
    motion_guard: dict


def _flush_legs(legs, out, context=None):
    """Retime + execute a list of buffered legs as continuous section(s);
    accumulates into ``out`` (shared with flush_section)."""
    if context is None:
        # Called without a context (the function lifted on its own): read the module globals.
        scope = globals()
        _section_speed = scope["_section_speed"]
        jit_rng = scope["jit_rng"]
        anchor_arm = scope["anchor_arm"]
        exec_seg = scope["exec_seg"]
        motion_guard = scope["motion_guard"]
    else:
        _section_speed = context.section_speed
        jit_rng = context.jit_rng
        anchor_arm = context.anchor_arm
        exec_seg = context.exec_seg
        motion_guard = context.motion_guard
    if not legs:
        return out

    def _run(leg, traj, pre_timed):
        r = exec_seg(traj, leg["grip"], leg["tag"], pre_timed=pre_timed,
                     end_settle_override=0, **dict(leg["hooks"]))
        rt = r[2] if len(r) > 2 else None
        out["steps"] += int(r[1])
        if leg["carryover"]:
            out["carryover_steps"] += int(r[1])
        if rt is not None:
            out["retarget_to"] = rt
            return True
        if motion_guard["tag"] is not None:
            out["guard_tag"] = motion_guard["tag"]
            return True
        return False

    if not bool(args_cli.section_motion):          # unretimed per-leg fallback
        for leg in legs:
            if _run(leg, leg["traj"], pre_timed=False):
                break
        return out

    base_scale = float(_section_speed["scale"])
    if float(args_cli.pacing_jitter) > 0.0:
        # Per-section tempo variety (--tune pacing_jitter): human pacing is
        # not metronomic; one draw per flushed section.
        base_scale *= float(jit_rng.uniform(1.0 - float(args_cli.pacing_jitter),
                                            1.0 + float(args_cli.pacing_jitter)))
    cap = _hardware_step_rad() * base_scale
    fps = float(args_cli.record_fps)
    q0 = anchor_arm()
    parts, leg_end_s, leg_scale, s_acc, prev = [q0[None, :]], [], [], 0.0, q0
    leg_end_i, n_acc = [], 1
    for leg in legs:
        tr = np.asarray(leg["traj"], dtype=np.float64)
        parts.append(tr)
        block = np.vstack([prev[None, :], tr])
        s_acc += float(np.sum(np.max(np.abs(np.diff(block, axis=0)), axis=1)))
        leg_end_s.append(s_acc)
        leg_scale.append(min(base_scale, float(leg.get("speed_scale", 1.0))))
        n_acc += len(tr)
        leg_end_i.append(n_acc - 1)      # this leg's last vertex in the raw stack
        prev = tr[-1]
    P_raw = np.vstack(parts)
    # --- optional corner rounding (--tune section_corner_blend_rad) ----------
    # The retimer passes exactly through every vertex, so a leg junction costs the
    # arm a near-stop. Rounding the junction within a bounded deviation lets it carry speed through
    # the join instead. 0.0 = untouched geometry, and the leg timing is unchanged.
    _blend = float(getattr(args_cli, "section_corner_blend_rad", 0.0))
    _blend_caps = []
    if _blend > 0.0:
        # Round only where there is nothing to hit: a junction is protected when
        # either adjoining leg is in the canopy, so the exact planned geometry is
        # kept for the whole of every approach, grasp and tug.
        _protect = np.zeros(len(P_raw), dtype=bool)
        for _k, _end_i in enumerate(leg_end_i[:-1]):
            if _leg_in_canopy(legs[_k]["tag"]) or _leg_in_canopy(legs[_k + 1]["tag"]):
                _protect[int(_end_i)] = True
        for _k, _end_i in enumerate(leg_end_i):
            if legs[_k].get("single_arc", False):
                # Every sample defines the single-arc tip curve, including bends
                # internal to a leg. Protect the entire span from optional
                # joint-space rounding, not only its labelled junctions.
                _start_i = leg_end_i[_k - 1] if _k else 0
                _protect[_start_i:int(_end_i) + 1] = True
        P_raw, _vmap, _blend_caps = _blend_polyline_corners(
            P_raw, _blend, float(args_cli.section_amax_rad_s2), protect=_protect)
        # Rounding shortens the path slightly; re-measure each leg's end arclength
        # on the blended polyline so the per-leg slicing below stays exact.
        _cum_b = np.concatenate(
            [[0.0], np.cumsum(np.max(np.abs(np.diff(P_raw, axis=0)), axis=1))])
        leg_end_s = [float(_cum_b[int(_vmap[i])]) for i in leg_end_i]
    # The Cartesian tip-speed law belongs to the APPROACH, not to whoever drew the
    # path: an arc-built approach and a planner-built one both end at a grasp, and
    # both want their ceiling in mm/s. The dimensionless joint-space scale is the
    # same idea in units that depend on the arm's pose, which is why matching a
    # reference speed through it needs a calibration table. When no leg carries the
    # arc marker, the legs that declare their grasp (`brake_to`) are the approach.
    _tip_legs = [i for i, leg in enumerate(legs) if leg.get("single_arc", False)]
    if not _tip_legs:
        _tip_legs = [i for i, leg in enumerate(legs) if leg.get("brake_to") is not None]
    # The law needs the tip FK/Jacobian. Pinocchio can be absent at runtime (the
    # brake profile guards on the same call), and a caller can lift these functions
    # into a bare namespace that has neither. Both mean the
    # Cartesian ceiling is unavailable and the joint ceiling stands, unchanged.
    _fk_ready = globals().get("_pin_ik_ready")
    _tip_cap_on = (bool(args_cli.single_arc_tip_cap) and bool(_tip_legs)
                   and callable(_fk_ready) and _fk_ready())
    # tip_speed_caps reads a derivative per segment: it needs the fine polyline.
    P = _densify_linf(P_raw, min(cap, 0.01) if _tip_cap_on else cap)
    # Per-point velocity cap: a leg with speed_scale<1 (e.g. the gentle final
    # approach) is slowed while the rest of the continuous spline keeps the
    # section ceiling; the retimer's accel passes bridge the cap change smoothly.
    _brake_to = None
    if bool(getattr(args_cli, "approach_brake_profile", False)) and _pin_ik_ready():
        for _lg in reversed(legs):
            if _lg.get("brake_to") is not None:
                _brake_to = np.asarray(_lg["brake_to"], dtype=np.float64)
                break
    _brake_txt = ""
    if _brake_to is not None and len(P) >= 2:
        # --tune approach_brake_profile: the ceiling of every point of this section
        # follows the tip's Cartesian distance to the grasp -- 1.0 beyond
        # approach_brake_far_mm, linear to final_approach_speed_scale at
        # approach_brake_near_mm, held to the grasp -- whatever leg the point belongs
        # to. Legs that carried the flat final-approach cap take the profile instead
        # (same floor); a leg with its own lower scale keeps the min.
        _cumP = np.concatenate(
            [[0.0], np.cumsum(np.max(np.abs(np.diff(P, axis=0)), axis=1))])
        _li = np.clip(np.searchsorted(np.asarray(leg_end_s), _cumP, side="right"),
                      0, len(legs) - 1)
        _leg_pt = np.asarray(
            [base_scale if legs[i].get("brake_to") is not None else leg_scale[i]
             for i in _li], dtype=np.float64)
        _d_mm = np.asarray([float(np.linalg.norm(_pin_fk(_p)[0] - _brake_to))
                            for _p in P], dtype=np.float64) * 1000.0
        _prof = _brake_scale_by_distance(
            _d_mm, float(args_cli.approach_brake_far_mm),
            float(args_cli.approach_brake_near_mm),
            float(args_cli.final_approach_speed_scale))
        _scale_pt = np.minimum(_leg_pt, _prof)
        _vmax = _hardware_step_rad() * fps * _scale_pt
        _brake_txt = (f" brake=d[{_d_mm.min():.0f}..{_d_mm.max():.0f}]mm "
                      f"scale[{np.min(_scale_pt):.2f}..{np.max(_scale_pt):.2f}]")
    elif len(P) >= 2 and any(sc < base_scale - 1e-9 for sc in leg_scale):
        _cumP = np.concatenate(
            [[0.0], np.cumsum(np.max(np.abs(np.diff(P, axis=0)), axis=1))])
        _li = np.clip(np.searchsorted(np.asarray(leg_end_s), _cumP, side="right"),
                      0, len(legs) - 1)
        _vmax = _hardware_step_rad() * fps * np.asarray(
            [leg_scale[i] for i in _li], dtype=np.float64)
    else:
        _vmax = cap * fps
    if _blend_caps and len(P) >= 2:
        # A rounded corner is short enough that its sub-segments fall well inside one
        # tick, so the retimer's per-vertex corner law cannot see them. Apply the
        # curvature bound the blend computed (v^2*theta/L <= amax) over the arclength
        # span each blend occupies, so rounding trades hesitation for speed and not
        # for lateral acceleration.
        _cumB = np.concatenate(
            [[0.0], np.cumsum(np.max(np.abs(np.diff(P, axis=0)), axis=1))])
        _vmax = np.broadcast_to(np.asarray(_vmax, dtype=np.float64),
                                (len(P),)).astype(np.float64).copy()
        for _s0, _s1, _vc in _blend_caps:
            _m = (_cumB >= _s0 - 1e-12) & (_cumB <= _s1 + 1e-12)
            if np.any(_m):
                _vmax[_m] = np.minimum(_vmax[_m], _vc)
    if _tip_cap_on and len(P) >= 2:
        from single_arc import tip_speed_caps
        # The span runs from the first approach leg to the last, so `remaining` is
        # the tip path still to travel to the grasp; deferred returns retain their
        # existing ceilings. single_arc_slow_mm_s / cruise / decel_mm are the law's
        # numbers, in mm/s and mm; single_arc_tip_cap=false leaves the approach on
        # the joint ceiling and, if on, the brake profile above.
        _cumP = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(P, axis=0)), axis=1))]
        _s0 = leg_end_s[_tip_legs[0] - 1] if _tip_legs[0] else 0.0
        _s1 = leg_end_s[_tip_legs[-1]]
        _ids = np.flatnonzero((_cumP >= _s0 - 1e-9) & (_cumP <= _s1 + 1e-9))
        _vmax = np.broadcast_to(np.asarray(_vmax, dtype=np.float64), (len(P),)).copy()
        # --tune single_arc_arrival_joint_scale: the geometric law. The arrival cap is
        # a fraction of the arm's velocity ceiling, built exactly the way the mm-based
        # approach builds its own final-approach cap above (_hardware_step_rad()*fps*scale,
        # floored by the section pace), and the tip speed it permits is read off the
        # Jacobian per sample instead of typed in mm/s. The transition spans the arc's
        # entry line, so slow_mm_s / slow_from_mm / decel_mm are all unused here.
        _arr_scale = float(getattr(args_cli, "single_arc_arrival_joint_scale", 0.0) or 0.0)
        _arr_rad_s = (_hardware_step_rad() * fps * min(base_scale, _arr_scale)
                      if _arr_scale > 0.0 else None)
        _tcp_caps = tip_speed_caps(
            P[_ids], _pin_fk, _pin_tip_jacobian,
            slow=float(args_cli.single_arc_slow_mm_s) / 1000.0,
            cruise=float(args_cli.single_arc_cruise_mm_s) / 1000.0,
            decel=float(args_cli.single_arc_decel_mm) / 1000.0,
            slow_from=(float(args_cli.single_arc_slow_from_mm) / 1000.0
                       if float(args_cli.single_arc_slow_from_mm) > 0.0 else 0.14),
            speed_profile=getattr(args_cli, "single_arc_speed_profile", ""),
            arrival_rad_s=_arr_rad_s,
            entry_m=(float(getattr(args_cli, "single_arc_entry_m", 0.0) or 0.0) or 0.14))
        _vmax[_ids] = np.minimum(_vmax[_ids], _tcp_caps)
    Q, s = _retime_section_jlimited(
        P, 1.0 / fps, _vmax,
        float(args_cli.section_amax_rad_s2),
        float(args_cli.section_corner_ticks),
    )
    if len(Q) <= 1:
        return out
    Q, s = Q[1:], s[1:]        # sample 0 == q_cmd (already the live command)
    if args_cli.diag:
        mx = float(np.max(np.abs(np.diff(np.vstack([q0[None, :], Q]), axis=0))))
        # blend=N@V%: N corners rounded, slowest of them as a fraction of the
        # section ceiling -- what to watch when tuning section_corner_blend_rad.
        _bl_txt = ""
        if _blend_caps:
            _bl_worst = min(c[2] for c in _blend_caps) / max(cap * fps, 1e-9)
            _bl_txt = f" blend={len(_blend_caps)}@{100 * _bl_worst:.0f}%"
        print(f"[section] legs={[leg['tag'] for leg in legs]} samples={len(Q)} "
              f"T={len(Q) / fps:.2f}s max|dq|={mx:.4f} cap={cap:.4f}{_bl_txt}{_brake_txt}")
    start = 0
    for k, (leg, s_end) in enumerate(zip(legs, leg_end_s)):
        # Each sample belongs to the leg whose arclength interval
        # [leg_start_s, leg_end_s) contains it: stop = first sample at/after
        # this leg's end (searchsorted left, no +1) -> that sample is the next
        # leg's. The last leg absorbs any float-rounding tail (stop = len(Q)).
        if k == len(legs) - 1:
            stop = len(Q)
        else:
            stop = int(np.searchsorted(s, s_end, side="left"))
        stop = int(min(max(stop, start), len(Q)))
        if stop <= start:
            # Sub-tick leg (< one sample of arclength): it has no dedicated
            # sample; its geometry is traversed inside the next leg's slice.
            continue
        if _run(leg, Q[start:stop], pre_timed=True):
            break
        start = stop
    return out


def _wn_pass_list(strict_ok, clear_off, roll_deg):
    """Wrist-neutral gross-motion ladder passes for a pick leg:
    - on-radial  (strict_ok True)       : [True, "soft"] hard-neutral, then soft-neutral
    - clear-side (clear_off!=0, roll==0): ["soft"]       minimize |j4|+|j6| without the
                                                          hard 0.6-rad gate; base yaw j1
                                                          carries the off-radial azimuth
    - rolled/gap-thread (roll!=0)       : [False]        needs the twist by geometry
    - --no-wrist_neutral_gross          : [False]
    ``strict_ok`` is the existing on-radial gate (gross on, clear_off==0, roll==0)."""
    if strict_ok:
        # Pass 2 uses a soft-neutral bias so cuRobo does not choose an arbitrary
        # wrist branch when hard-neutral fails. The bias preserves reachability
        # while selecting the least-twisted branch.
        return [True, "soft"]
    if (bool(args_cli.wrist_neutral_gross)
            and clear_off != 0.0 and abs(roll_deg) < 1e-9):
        return ["soft"]
    return [False]


def _basket_wrist_collision_reason(motion_guard):
    return (
        f"basket_wrist_collision tag={motion_guard['tag']} "
        f"force={motion_guard['wrist_force_n']:.1f}N "
        f"baseline={motion_guard['wrist_force_baseline_n']:.1f}N "
        f"excess={motion_guard['wrist_force_excess_n']:.1f}N"
    )


# ---------------------------------------------------------------------------
# run_episode() is long because one attempt is one long state machine. The body
# is marked with `# --- PHASE n/14 ---` banners; grep for "PHASE " to jump, or
# fold on them. In order:
#
#   1 SETUP              7 VISUAL APPROACH     11 TRANSIT
#   2 EPISODE MACHINE    8 SECTION A EXEC      12 DROP
#   3 PROLOGUE           9 GRIP                13 PICK BOOKKEEPING
#   4 PICK LOOP HEAD    10 DETACH              14 EPISODE EPILOGUE
#   5 TARGET GEOMETRY
#   6 ENTRY PLANNING
#
# Phases 4-13 are the pick loop and run once per apple; it is a branching state
# machine, not a straight line (retarget, recovery, fallbacks, deferred legs
# carried between picks). SECTION A/C/D in the comments are buffer boundaries
# for the retiming, not episode phases -- do not read them as the same thing.
# ---------------------------------------------------------------------------
def run_episode(rig: CollectorRig, ep: int, saved: int, _total_frames: int):
    """Run one collection attempt `ep`: reseed + settle the scene, pick every
    reachable apple through the PREGRASP..BASKET state machine, then keep or
    discard the recording.

    Episode-scope helpers such as exec_seg, flush_section and return_home are
    closures over this function's state.

    Returns ``(saved, _total_frames, stop)``: the updated cross-episode
    counters, and stop=True when a --target_saved / --target_frames budget
    says collection is complete.
    """
    # The budgets count the whole dataset; a met budget returns before the scene is reset,
    # so no RNG stream is consumed.
    if args_cli.target_saved and saved >= args_cli.target_saved:
        return saved, _total_frames, True
    if args_cli.target_frames and _total_frames >= args_cli.target_frames:
        return saved, _total_frames, True
    # --- PHASE 1/14 - SETUP - reseed, reset, settle, forced scene, initial ego vote, recorder + planner ---
    env = rig.env
    scene = rig.scene
    _prime_fruit_geometry(scene)
    device = rig.device
    recorder = rig.recorder
    cli = rig.cli
    cameras = rig.cameras
    gripper_bbox_cameras = rig.gripper_bbox_cameras
    qmin6_np = rig.qmin6_np
    qmax6_np = rig.qmax6_np
    qmin8 = rig.qmin8
    qmax8 = rig.qmax8
    sim_fps = rig.sim_fps
    push_obs = rig.push_obs
    read_arm = rig.read_arm

    recorder.raise_if_failed()
    # per-episode reseed: make each episode's apple spawn a deterministic function of
    # (seed, ep), independent of the prior episodes' step count -> episode N is the
    # same scene for every run with the same seed and episode index.
    torch.manual_seed(args_cli.seed + ep); np.random.seed(args_cli.seed + ep)
    try:    # the env has a dedicated numpy Generator (APPLE_RNG) seeded once at import
        _apple_base_cfg().APPLE_RNG = np.random.default_rng(args_cli.seed + ep)
    except Exception:
        pass
    # Dedicated per-episode RNG for pose jitter (start + basket), decoupled from the
    # np.random stream so it is reproducible per (seed, ep) regardless of other draws.
    jit_rng = np.random.default_rng(int(args_cli.seed) + ep + 1_000_003)
    _apply_grip_effort(env, float(getattr(args_cli, "grip_effort_n", 0.0) or 0.0))
    # Per-episode camera-realism decision on a dedicated rng (does not perturb jit_rng's
    # scene-jitter stream). None -> raw episode; dict -> tuned (per-camera expo+blur).
    _cam_rng = np.random.default_rng(int(args_cli.seed) + ep + 7_000_019)
    _cam_aug = _episode_camera_aug(_cam_rng, args_cli)
    if _cam_aug is not None:
        print(f"[EP {ep}] camera-realism TUNED "
              f"(ego expo={_cam_aug['ego']['expo']:.2f}, front expo={_cam_aug['front']['expo']:.2f} "
              f"blur={_cam_aug['front']['blur']:.2f})")
    obs, _ = env.reset(); _reset_bucket_cache()
    # Re-assert the containment overflow (cache was just cleared) so get_apples_in_bucket
    # grows outward whether or not the debug cube is shown; then optionally spawn the cube.
    _apply_bucket_overflow()
    if args_cli.show_bucket_cube:
        _show_bucket_cube()
    if args_cli.figure_light:
        _apply_figure_light()
    # The apple D6 stems stabilize over ~30 frames after reset (joint created @frame 5,
    # anchor calibrated @frame 30; STABILIZATION_PERIOD=30 in apple_picking_env_cfg) and
    # the apples settle ~3cm down. Step unrecorded, holding the arm at its reset pose with
    # the gripper open, so the apples are settled before we read their positions -- else the
    # grasp goal is computed on a pre-settle pose and the grasp lands too high.
    q_reset_nominal = read_arm()
    _qh = q_reset_nominal.copy()
    if args_cli.start_jitter_rad > 0.0:
        # Jitter the home/start pose, clipped to joint limits so a near-limit home can't make an
        # out-of-range start command that Isaac silently clamps (which would distort the jitter).
        # Held during the unrecorded settle below, so q_step0 (read after) is the jittered pose.
        _qh = _sample_near_joint_pose(
            q_reset_nominal,
            jit_rng,
            args_cli.start_jitter_rad,
            qmin6_np,
            qmax6_np,
            min_linf=args_cli.start_jitter_min_rad,
        )
    if args_cli.home_level_wrist:
        # Gripper on the level-wrist manifold at home (pitched up by --tune
        # home_wrist_pitch_deg): keep the sampled j1..j3 position variety, zero j4/j6 and
        # solve j5, so neither the reset tilt nor an all-joint jitter crooks the wrist.
        # q_step0 is read after holding this pose, so the end-in-home keep gate stays
        # self-consistent.
        _qh = np.clip(_level_wrist(_qh, np.radians(float(args_cli.home_wrist_pitch_deg))),
                      qmin6_np, qmax6_np)
    if args_cli.gripper_binary:
        _ah = np.empty(7, dtype=np.float32); _ah[:6] = _qh; _ah[6] = GRIP_OPEN
    else:                                   # position gripper: 8-dim action [arm, joint7, joint8]
        _ah = np.empty(8, dtype=np.float32); _ah[:6] = _qh; _ah[6:8] = GRIP_J_OPEN
    _ath = torch.from_numpy(_ah).to(device, torch.float32).unsqueeze(0)
    for _ in range(args_cli.settle_steps):
        obs, _, _, _, _ = env.step(_ath)
    if _FORCED_SCENE_JSON is not None:  # Force a validated saved layout
        _sc = _FORCED_SCENE_JSON
        # Failed-episode JSON stores both world and robot-relative positions. Replay the
        # robot-relative layout in the current reset world, otherwise base/root variation
        # can place apples below/away from the robot and create false planner failures.
        _forced = {}
        _sag = np.array([0.0, 0.0, float(args_cli.scene_json_sag_m)])
        for a in _sc.get("apples0", []):
            if "robot" in a:
                _forced[a["name"]] = (_r2w(env, a["robot"]) + _sag).tolist()
            elif "world" in a:
                _forced[a["name"]] = (np.asarray(a["world"], dtype=np.float64) + _sag).tolist()
        _force_scene(env, device, _forced)
        for _ in range(max(40, args_cli.settle_steps)):     # re-stabilize stems at forced pos
            obs, _, _, _, _ = env.step(_ath)
        if args_cli.diag:
            print(f"[scene] forced {len(_forced)} apples from {args_cli.scene_json} (robot-relative replay)")
    # Close the gripper before recording so frame 0 starts from the intended
    # closed home state. This preparation remains unrecorded;
    # the home ego vote below then sees the same fingers frame 0 will show.
    if not args_cli.gripper_binary:
        _ah_closed = _ah.copy(); _ah_closed[6:8] = GRIP_J_CLOSED
        _ath_closed = torch.from_numpy(_ah_closed).to(device, torch.float32).unsqueeze(0)
        for _ in range(12):
            obs, _, _, _, _ = env.step(_ath_closed)
        _ath = _ath_closed   # the vote's settle steps hold the closed hand too
    else:
        _ah_closed = _ah.copy(); _ah_closed[6] = GRIP_CLOSE
        _ath = torch.from_numpy(_ah_closed).to(device, torch.float32).unsqueeze(0)
        for _ in range(12):
            obs, _, _, _, _ = env.step(_ath)
    # HOME ego-visibility snapshot: 3 reads of the wrist-cam
    # instance seg at the settled home pose, 2 unrecorded settle steps apart,
    # majority vote per apple. Feeds only the opening _apples_sorted call
    # (see _dag_order_ego); live single-frame flags stay in charge afterwards.
    # Area floor well above sliver noise so a half-leaf glint can't flip the
    # opening between runs; a scene where nothing clears it degrades cleanly
    # to the geometric opening (all-0.0 ties are resolved by the sweep).
    _HOME_EGO_VIS[0] = None
    if (getattr(args_cli, "dag_pick_order", False) and args_cli.camera_driven_selection
            and args_cli.visible_first_selection):
        _hv_votes = {}
        for _vread in range(3):
            _eb = _wrist_visibility_bboxes(env, args_cli.wrist_retarget_camera, scene.segmentation_index)
            for _k, _hv_nm in enumerate(RED_APPLE_NAMES):
                if _k < len(_eb) and float(_eb[_k][0]) >= 0.5:
                    _bx0, _by0, _bx1, _by1 = (float(v) for v in _eb[_k][1:5])
                    if max(0.0, _bx1 - _bx0) * max(0.0, _by1 - _by0) >= 0.0012:
                        _hv_votes[_hv_nm] = _hv_votes.get(_hv_nm, 0) + 1
            if _vread < 2:
                for _ in range(2):
                    obs, _, _, _, _ = env.step(_ath)
        _HOME_EGO_VIS[0] = {n: (1.0 if _hv_votes.get(n, 0) >= 2 else 0.0)
                            for n in RED_APPLE_NAMES}
        _hv_seen = sorted(n for n, v in _HOME_EGO_VIS[0].items() if v > 0.5)
        print(f"[EP {ep}] home-ego-vis (3-frame vote): {_hv_seen if _hv_seen else 'NONE'}")
    recorder.allocate_buffers()
    push_obs(reset=True)              # (re)load the planner world for this (settled) scene
    ee_pos0, ee_quat_reset = _ee_r(env)   # reset EE orientation (gripper ~forward, +X)
    ee_q_base = ee_quat_reset
    # Roll correction about link6 +Z. Per target we then yaw this
    # base orientation to the target azimuth (radial strategy), so j1 aligns the
    # working plane and j4 stays ~0.
    ee_q_base = _qmul(ee_q_base, _axis_angle_quat([0.0, 0.0, 1.0], np.radians(args_cli.grasp_roll_deg)))
    q_step0 = read_arm()   # step-0 arm pose; kept episodes end near this pose, not exactly on it
    q_cmd = q_step0.copy()  # last commanded arm target; keeps action labels continuous across segments
    if args_cli.diag:
        print(
            f"[EP {ep}] start jitter max|dq|="
            f"{float(np.max(np.abs(q_step0 - q_reset_nominal))):.3f} rad"
        )

    # --- PHASE 2/14 - EPISODE MACHINE - local state and the closures the phases below call --------
    ep_steps = 0
    prev_ep_steps = 0
    bucketed = 0          # apples actually dropped in the bucket (the real success)
    abort_reason = None   # why the episode was cut short: pregrasp/grasp_unreachable, detach_failed, ...
    _PROBE_DEFERRED.clear()   # touching-pair lower-first probe defers, reset per episode
    _FRUIT_GEOM.clear()       # fruit geometry is re-measured per episode (spawn scale is redrawn)
    _prime_fruit_geometry(scene)   # the fruit whose scale the scene gives, measured at that scale
    _home_flush_carry = [0]   # carryover from the pre-sort return flush (sort-at-home)
    _DAG_ORDER_LAST_PICK[0] = None   # sweep continuity restarts (edge-first) each episode
    _probe_last_det = [0]     # detach count at last _PROBE_DEFERRED clear (scene-change expiry)
    ep_actions = []       # full 7D commanded sequence (failed-episode JSON, for replay)
    apple_records = []    # per-apple goals + outcome
    per_apple_steps = []  # steps spent per apple (sanity: should be ~equal)
    apples0 = _scene_apple_snapshot(env)
    n_apples0 = len(apples0)
    pick_limit = n_apples0 if args_cli.max_apples_per_scene <= 0 else min(
        n_apples0, int(args_cli.max_apples_per_scene)
    )
    if scene.pickable is not None:
        from collector_candidates import admitted_snapshot_count
        pick_limit = min(pick_limit, admitted_snapshot_count(apples0, scene.pickable))
    # High-count truncation (--tune truncate_high_prob). Every episode walks its own apple
    # count down to zero, so the easy tail repeats in all of them: most frames have one or
    # two apples left in scene, even with the episodes spread evenly over their starting
    # counts. The last pick is also the longest (it carries the return home), which is why
    # raising the starting count alone cannot fix it.
    # Stopping a share of the crowded episodes early cuts that tail where it is widest.
    _tr_p = float(getattr(args_cli, "truncate_high_prob", 0.0))
    if _tr_p > 0.0 and n_apples0 >= 4 and float(np.random.random()) < _tr_p:
        _keep = 2 if n_apples0 == 4 else int(np.random.choice([2, 3]))
        pick_limit = max(1, min(pick_limit, _keep))
        print(f"[EP {ep}] truncated: {pick_limit} picks of {n_apples0} apples "
              f"({n_apples0 - pick_limit} left on the tree)")
    _rsw = getattr(args_cli, "_remaining_stop_w", None)
    if _rsw and n_apples0 > 0:
        # Early-stop draw (deterministic: np.random reseeded per (seed, ep) above):
        # leave R apples unpicked -> the easy 2->1->0 tail is skipped, boosting the
        # many-apples-remaining exposure. Keep gates already
        # count pick_limit, so all_bucketed/step_ratio/home_ok work unchanged.
        _tot_w = sum(w for _, w in _rsw)
        _rv = float(np.random.random()) * _tot_w
        _R, _acc = _rsw[-1][0], 0.0
        for _r, _w in _rsw:
            _acc += _w
            if _rv <= _acc:
                _R = _r
                break
        if _R > 0:
            pick_limit = max(1, min(pick_limit, n_apples0 - _R))
            print(f"[EP {ep}] remaining_stop draw R={_R} -> pick_limit={pick_limit}/{n_apples0}")
    robot_root0 = _root(env)          # base pose -> failed-ep JSON (replay frame reconstruction)
    state = {"obs": obs}
    ego_audit = EpisodeEgoAudit(
        options=args_cli,
        apple_names=RED_APPLE_NAMES,
        read_visibility=functools.partial(_wrist_visibility_bboxes, seg_ids=scene.segmentation_index),
        read_camera_pose=_read_audit_camera_pose,
        save_image=_save_ego_audit_image,
    )
    arc_attempts = []     # includes failed plans and retargeted approaches, not just closes
    natural_attempts = []
    _pick_framing = {}    # --tune single_arc_visibility: per-apple verdict, rewritten on every retarget
    pick_ego = None
    print(f"[EP {ep}] apples in scene: {n_apples0} ({[a['name'] for a in apples0]})")
    # Full geometry of every apple, not just the ones the arm ends up targeting.
    # Without this a discarded or abandoned apple leaves no position in the log,
    # so "the collector went for the wrong one" cannot be checked after the fact:
    # you can see what it picked but not what it passed over.
    try:
        for _a in apples0:
            _pw = _apple_world(env, _a["name"])
            _pr = _w2r(env, _pw)
            _R = float(np.hypot(_pr[0], _pr[1]))
            _az = float(np.degrees(np.arctan2(_pr[1], _pr[0])))
            _el = float(np.degrees(np.arctan2(_pr[2], _R)))
            print(f"[EP {ep}] SCENE {_a['name']} depth={_R*1000:.0f}mm z={_pr[2]*1000:.0f}mm "
                  f"az={_az:+.1f}deg el={_el:+.1f}deg r={_apple_radius(_a['name'])*1000:.0f}mm")
    except Exception as _exc:
        print(f"[EP {ep}] SCENE geometry unavailable: {type(_exc).__name__}")
    if args_cli.require_scene_apples > 0 and n_apples0 != int(args_cli.require_scene_apples):
        print(f"[EP {ep}] SKIP scene_apples={n_apples0} != required {args_cli.require_scene_apples}")
        recorder.cancel_episode()
        _DISCARD_REASONS.append(
            f"scene_apples={n_apples0} != --require_scene_apples {args_cli.require_scene_apples}")
        return saved, _total_frames, False

    # Position-gripper command latched across exec_seg calls within an apple: open before the
    # grasp, then the CLOSE ramp writes the contact pose here so TUG/transport hold it (not a
    # binary full-close). Reset per episode.
    # Init open so a lag-cap hold before the grasp ramp does not snap shut.
    # Empty-hand commands (GRIP_EMPTY_CLOSED) bypass this latch.
    grip_hold = GRIP_J_OPEN.copy()
    # Per-pick grip de-stereotyping values (--tune grip_tau_jitter /
    # close_steps_jitter / grip_open_jitter). Redrawn per pick next to _so_jit;
    # the plain tuning values when the knobs are off.
    _pick_grip_jit = {"tau_target": float(args_cli.grip_tau_target),
                      "close": int(args_cli.close_steps), "open": 1.0}
    # Bound each finger's command change from the previous command, including
    # unrecorded steps. At 0.00175 m/frame, the configured 35 mm opening takes
    # 20 frames (~0.67 s at 30 Hz). This is 5 dataset units/frame with the v2 env's
    # 35 mm normalization, or 3.5 with the authored 50 mm limits. CLOSE steps
    # are smaller than the cap, so contact-driven closing is unaffected.
    GRIP_RATE_MAX = 0.00175
    _grip_cmd_last = GRIP_J_CLOSED.copy().astype(np.float32)  # closed start (START_HOLD)
    grip_ramp_status = {
        "reached": False,
        "peak_tau": 0.0,
        "left_n": 0.0,
        "right_n": 0.0,
    }
    motion_guard = {
        "wrist_force_n": 0.0,
        "wrist_force_baseline_n": 0.0,
        "wrist_force_excess_n": 0.0,
        "tag": None,
    }
    bucket_seen_ever = set()

    def anchor_arm():
        return q_cmd.copy() if args_cli.continuous_action_anchor else read_arm()

    # Dense target_idx source: the current pick's target apple name (nm), tracked
    # across the whole approach->grasp->detach section so the target_idx label is
    # not sparse. Reset each episode (this def runs once per episode); read at frame
    # write time in emit_wp, guarded so a detached/bucketed apple is never re-emitted
    # as the target during the carry.
    cur_pick_target = [None]
    # --ego_auto_expose: accumulate the per-frame gain so a single mean-gain diagnostic
    # line can be printed at episode end (--diag). Reset each episode (see above).
    _ego_ae_stats = {"sum": 0.0, "n": 0}

    def exec_seg(traj_sim, grip, tag, check_detach=None, fast=False, stride=1, skip_lead=False,
                 grip_ramp=False, end_settle_override=None, stop_tracking_tol=None,
                 lag_cap=True, retarget_current=None, retarget_forbidden=(), audit_target=None,
                 post_detach_m=0.0, wrist_force_limit=None,
                 wrist_force_baseline_n=0.0, wrist_force_ignore_steps=0,
                 wrist_force_consecutive_steps=1, bucket_watch=None,
                 retarget_any_visible=False, pre_timed=False, retime_at_cap=False,
                 mate_guard=None):
        """Drive each cuRobo waypoint and gripper target through env.step(); record each frame.
        fast=True -> light end-settle (transit phases). stride>1 -> execute every Nth
        waypoint (coarser/faster, e.g. the tug yank). skip_lead -> drop leading
        waypoints ~equal to the current pose (the planner's rest-ramp). grip_ramp (position
        gripper) -> ramp joint7/joint8 open->closed, stop at contact tau, latch into grip_hold.
        Returns (detached, n_steps), or (detached, n_steps, retarget_to) when
        retarget_current/retarget_any_visible is set."""
        # Refresh the ghost on every joint-space return leg, not just the
        # final HOME_RETURN: RET_SETTLE / RET_ROTATE otherwise keep showing
        # the previous EE goal (the basket pose, with whatever arbitrary
        # IK wrist branch it had), which reads as the ghost randomly
        # rotating j4/j6 during the return. FK of the leg's own tail is
        # branch-exact because these legs are joint-space interpolations.
        if args_cli.ghost_goal and any(
                k in str(tag) for k in ("_RET_SETTLE", "_RET_ROTATE", "HOME_RETURN")):
            try:
                _last = np.asarray(traj_sim, dtype=np.float64)[-1][:6]
                _hp, _hR = _pin_fk(_last)
                print(f"[ghost_home] tag={tag} fk_ok={_hp is not None}")
                if _hp is not None:
                    _update_ghost_goal(env, _hp, _R_to_quat_wxyz(_hR))
            except Exception as _e:
                print(f"[ghost_home] err {type(_e).__name__}: {_e}")
        if not pre_timed and pending_legs:
            # Ordering invariant: an immediate leg must never overtake queued
            # free-space section legs. Flush them first (safety net; the normal
            # flow flushes explicitly at genuine stops and captures the return).
            _auto = flush_section()
            if _auto["guard_tag"] is not None:
                # A deferred leg hit the basket: do not run this immediate leg on
                # the collided arm. motion_guard["tag"] stays set (shared) so the
                # keep-gate discards the episode; return the matching arity.
                if retarget_current is not None or retarget_any_visible:
                    return False, 0, None
                return False, 0
        _LEG_TRAIL.clear()          # the trail belongs to this leg
        detached = False
        detach_complete = False
        detach_z = None
        post_detach_actual = 0.0
        ramp_done = False
        es = (4 if fast else args_cli.end_settle) if end_settle_override is None else int(end_settle_override)
        traj_sim = np.asarray(traj_sim, dtype=np.float64)
        base = list(traj_sim[::max(1, int(stride))])
        if len(base) == 0 or not np.array_equal(base[-1], traj_sim[-1]):
            base.append(traj_sim[-1])              # always land exactly on the goal
        # Drop the scene-independent opening ramp: leading waypoints within skip_lead_eps
        # of the current pose are ~identical across scenes (the "pre-lift") and teach a
        # camera-blind start. Dropping them makes frame-0's action depend on the apple.
        if skip_lead and not args_cli.record_next_state_action and args_cli.skip_lead_eps > 0:
            q_cur = anchor_arm()
            while len(base) > 1 and float(np.max(np.abs(np.asarray(base[0], dtype=np.float64) - q_cur))) < args_cli.skip_lead_eps:
                base.pop(0)
        if pre_timed:
            # A slice of an already-retimed section (flush_section): 1 waypoint == 1
            # tick, velocity-continuous across slice boundaries -> do not re-time
            # rest-to-rest (that would reintroduce the per-leg accelerate-and-brake).
            arm_match_info = {"enabled": False}
        else:
            base, arm_match_info = _arm_matched_waypoints(base, q_cmd, cap_to_hardware=retime_at_cap)
        if args_cli.diag and arm_match_info.get("enabled") and arm_match_info.get("changed"):
            print(
                f"[arm-match {tag}] steps={arm_match_info['raw_len']}->{arm_match_info['new_len']} "
                f"max|dq|={arm_match_info['raw_max_step_rad']:.4f}->"
                f"{arm_match_info['new_max_step_rad']:.4f} rad "
                f"cap={arm_match_info['cap_rad']:.4f}"
            )
        wps = base + [traj_sim[-1]] * max(0, es)
        steps_done = 0
        cap_hold_total = 0
        retarget_to = None
        wrist_force_hits = 0

        def emit_wp(wp, _gi, *, ramp_ok=True):
            nonlocal detached, detach_complete, detach_z, post_detach_actual
            nonlocal ep_steps, q_cmd, ramp_done, steps_done, retarget_to
            nonlocal wrist_force_hits
            rt = None
            if retarget_any_visible:
                meta = _wrist_visibility_bboxes(env, args_cli.wrist_retarget_camera, scene.segmentation_index)
                rt, _, _ = _dominant_apple_from_bboxes(
                    meta,
                    score_min=args_cli.wrist_retarget_score_min,
                )
                if rt in _detached_names() or rt in _bucket_names():
                    rt = None
            elif retarget_current is not None and args_cli.wrist_retarget:
                rt = _wrist_retarget_candidate(
                    env, retarget_current, args_cli.wrist_retarget_camera,
                    args_cli.wrist_retarget_score_min, args_cli.wrist_retarget_margin,
                    forbidden=retarget_forbidden, scene=scene)
            if retarget_any_visible or (retarget_current is not None and args_cli.wrist_retarget):
                _RETARGET_VETO_REASON[0] = None
                _committed = (float(grip) < 0.0
                              and float(get_gripper_contact_tau(env)) >= float(args_cli.grip_hold_tau_min))
                if rt is not None and (
                        _retarget_contact_veto(
                            env, retarget_current, rt, committed=_committed,
                            approach=bool(getattr(args_cli, "retarget_mate_veto", False)), scene=scene)
                        or _retarget_breaks_pick_order(env, retarget_current, rt, scene)):
                    if args_cli.diag:
                        current_label = retarget_current if retarget_current is not None else "none"
                        print(f"[retarget {tag}] veto {current_label} -> {rt}: "
                              f"{_RETARGET_VETO_REASON[0] or 'unlabelled'}")
                    rt = None
                if rt is not None:
                    if retarget_streak.get("name") == rt:
                        retarget_streak["frames"] = int(retarget_streak.get("frames", 0)) + 1
                    else:
                        retarget_streak["name"] = rt
                        retarget_streak["frames"] = 1
                    if int(retarget_streak["frames"]) >= max(1, int(args_cli.wrist_retarget_stable_frames)):
                        retarget_to = rt
                        retarget_streak["name"] = None
                        retarget_streak["frames"] = 0
                        if args_cli.diag:
                            current_label = retarget_current if retarget_current is not None else "none"
                            print(f"[retarget {tag}] wrist sees {rt} while target={current_label} -> replan")
                        return True
                else:
                    retarget_streak["name"] = None
                    retarget_streak["frames"] = 0
            ee_pos_r, ee_quat_r = _ee_r(env)
            sim8_pre = torch.from_numpy(_joints_sim(env)).to(device, torch.float32)
            obs_state = _obs_state(
                env, sim8_pre, device, qmin8, qmax8, ee_pos_r, _rpy(ee_quat_r),
                include_ee_pose=args_cli.include_ee_pose,
            )
            visual = {c: state["obs"]["visual"][f"camera_{c}"][0] for c in cameras
                      if "visual" in state["obs"] and f"camera_{c}" in state["obs"]["visual"]}
            bbox_meta = (_front_bboxes(env, scene.segmentation_index)
                         if (args_cli.bbox or args_cli.bbox_meta) else None)
            bbox_meta_ego = (_camera_instance_apple_bboxes(env, "ego", seg_ids=scene.segmentation_index)
                             if args_cli.bbox_meta else None)
            gripper_bbox_meta = _gripper_bboxes(env, gripper_bbox_cameras) if args_cli.gripper_bbox_meta else None
            if args_cli.bbox and bbox_meta is not None and "front" in visual:   # inline 'augmented' view
                visual = dict(visual)
                visual["front"] = _draw_bboxes(visual["front"].clone(), bbox_meta, args_cli.bbox_color)
            _audit_cam = str(args_cli.wrist_retarget_camera).replace("camera_", "")
            _audit_row = ego_audit.observe(
                env, recorder, ep, ep_steps, pick_ego,
                audit_target or retarget_current, tag, visual.get(_audit_cam),
                meta=(bbox_meta_ego if _ego_meta_matches_audit() else None))
            if args_cli.gripper_binary:
                a = np.empty(7, dtype=np.float32); a[6] = grip           # binary open/close bit
            else:
                # position gripper: joint7/joint8 targets. grip_ramp -> gradually close until
                # contact tau >= target; else open -> open pose, CLOSE -> the held contact pose.
                a = np.empty(8, dtype=np.float32)
                if grip_ramp and ramp_ok and not ramp_done:
                    frac = min(1.0, (_gi + 1) / max(1, len(base)))
                    _gj_open = GRIP_J_OPEN * float(_pick_grip_jit["open"])
                    if bool(getattr(args_cli, "grip_command_closed", False)):
                        # the real operator's close: the command goes to the shut stop (the rate
                        # limiter paces it, 1.75 mm per tick) and stays there; the effort cap
                        # (grip_effort_n) stops the fingers on the fruit
                        grip_hold[:] = GRIP_J_CLOSED
                    else:
                        grip_hold[:] = _gj_open + frac * (GRIP_J_CLOSED - _gj_open)
                    a[6:8] = _limit_gripper_command(
                        grip_hold, _grip_cmd_last, GRIP_RATE_MAX)
                elif 0.0 < grip < 1.0:                                   # Partial open (miss pose:
                    a[6:8] = _limit_gripper_command(
                        GRIP_J_OPEN * float(grip) * float(_pick_grip_jit["open"]),
                        _grip_cmd_last, GRIP_RATE_MAX)  # "partly closed"
                elif grip >= 0.0:                                        # GRIP_OPEN
                    a[6:8] = _limit_gripper_command(
                        GRIP_J_OPEN * float(_pick_grip_jit["open"]),
                        _grip_cmd_last, GRIP_RATE_MAX)
                elif grip == GRIP_EMPTY_CLOSED:                           # empty hand: fully closed
                    a[6:8] = _limit_gripper_command(
                        GRIP_J_CLOSED, _grip_cmd_last, GRIP_RATE_MAX)
                else:                                                    # GRIP_CLOSE -> hold contact
                    a[6:8] = _limit_gripper_command(
                        grip_hold, _grip_cmd_last, GRIP_RATE_MAX)
            a[:6] = np.asarray(wp, dtype=np.float32)                     # joint1..6 (sim==URDF, identity)
            ep_actions.append([round(float(x), 5) for x in a])          # for failed-ep replay JSON
            at = torch.from_numpy(a).to(device, torch.float32).unsqueeze(0)
            state["obs"], _, _, _, _ = env.step(at)
            q_cmd = np.asarray(wp, dtype=np.float64).copy()
            _LEG_TRAIL.append(q_cmd.copy())
            if bucket_watch is not None and str(bucket_watch) in _bucket_names():
                bucket_seen_ever.add(str(bucket_watch))
            mate_guard_tripped = False
            if mate_guard is not None:
                # In-leg mate guard: stop the pull when the mate's live stem force
                # crosses the limit; the caller retries a shallower rung.
                try:
                    _mfv = float(_apple_base_cfg().get_apple_stem_forces().get(
                        str(mate_guard[0]), 0.0))
                    if _mfv > float(mate_guard[1]):
                        print(f"[EP {ep}] MATE-GUARD {mate_guard[0]} "
                              f"Fv={_mfv:.1f}N > {float(mate_guard[1]):.1f}N "
                              f"-> stop {tag} early")
                        _MATE_TRIP[0] = True
                        if not bool(getattr(args_cli, "mate_guard_records_trip", False)):
                            return True
                        mate_guard_tripped = True
                except Exception:
                    pass
            if grip_ramp and not args_cli.gripper_binary and not ramp_done:
                left_n, right_n, _ = get_gripper_contact_forces(env)
                tau_now = float(get_gripper_contact_tau(env))
                grip_ramp_status["peak_tau"] = max(
                    float(grip_ramp_status["peak_tau"]), tau_now
                )
                if (
                    tau_now >= _pick_grip_jit["tau_target"]
                    and left_n >= args_cli.grip_both_min_n
                    and right_n >= args_cli.grip_both_min_n
                ):
                    ramp_done = True
                    grip_ramp_status.update({
                        "reached": True,
                        "left_n": float(left_n),
                        "right_n": float(right_n),
                    })
            ep_steps += 1
            steps_done += 1
            sim8_post = torch.from_numpy(_joints_sim(env)).to(device, torch.float32)
            # Record the command sent to the position controller. Using sim8_post here would
            # label the gripper action as its realized next state and discard the target-state
            # error that produces contact force.
            if args_cli.record_next_state_action:
                act8 = sim8_post
            else:
                act8 = sim8_post.clone()
                act8[:6] = torch.from_numpy(np.asarray(wp, dtype=np.float32)).to(device, torch.float32)
                if not args_cli.gripper_binary:
                    act8[6:8] = torch.from_numpy(a[6:8]).to(device, torch.float32)
            extra_values = {}
            _ph_now = _phase_code(tag, check_detach)   # 1-6 = active pick, 8/9/10 = carry
            if args_cli.bbox_meta:
                extra_values["apple_bbox"] = bbox_meta
                extra_values["apple_bbox_ego"] = bbox_meta_ego
                # Dense target_idx: the current pick target (cur_pick_target) is the primary source, so
                # the label is populated across approach->acquire->grasp->close->detach (phases 1-6).
                # It is gated to those phases and guarded with the same _detached_names()/_bucket_names()
                # check used elsewhere: the deferred carry/return legs (SETTLE/ROTATE/BASKET/POST_RELEASE)
                # run after cur_pick_target has moved to the next (not yet detached) pick, so the detach
                # guard alone would let them leak; the phase gate keeps phases 8/9/10 at -1. The sparse
                # audit/detach/retarget sources remain as fallbacks (check_detach keeps the label through
                # the phase-6 detach instant after the guard clears the pick target).
                _tgt = None
                if _ph_now in (1, 2, 3, 4, 5, 6, 12):
                    # Phase 12 (RECOVER) retains the target that will be re-approached.
                    _pt = cur_pick_target[0]
                    if _pt is not None and _pt not in _detached_names() and _pt not in _bucket_names():
                        _tgt = _pt
                if _tgt is None:
                    _tgt = audit_target or check_detach or retarget_current
                extra_values["target_idx"] = [
                    float(int(_tgt.split("_")[-1]) - 1) if _tgt in RED_APPLE_NAMES else -1.0]
            if args_cli.gripper_bbox_meta:
                extra_values["gripper_bbox"] = gripper_bbox_meta
            if args_cli.record_phase:
                extra_values["phase"] = [float(_ph_now)]
            if _cam_aug is not None:
                visual = _augment_visual(visual, _cam_aug)
            if bool(args_cli.ego_auto_expose):
                # Software auto-exposure, ego camera only (name substring match), after the
                # --camera_realism tuning above (the real RealSense auto-exposes; Isaac's
                # camera renderer does not, so a raw ego frame reads dark vs. the front cam).
                # Exposure matching tracks 95% of the front frame's mean brightness (EMA-smoothed
                # to kill per-frame flicker, floored at the flag target's half so a black
                # front can never drag the ego to darkness). The front's look stays
                # untouched; the ego just stops disagreeing with it.
                _front_v = None
                if bool(args_cli.ego_ae_match_front):
                    for _cam_name in list(visual.keys()):
                        if "front" in _cam_name.lower():
                            _fb = visual[_cam_name]
                            _fb = _fb[0] if hasattr(_fb, "ndim") and _fb.ndim == 4 else _fb
                            try:
                                _front_v = float(np.asarray(_fb, dtype=np.float32).mean())
                            except Exception:
                                _front_v = None
                            break
                _ae_target = float(args_cli.ego_ae_target)
                _ae_min_gain = float(args_cli.ego_ae_min_gain)
                if _front_v is not None:
                    # Target 0.95*front: the real ego camera reads slightly darker than
                    # the real front one. Bidirectional gain: a floor of 1.0 could only
                    # brighten, so the floor drops to 0.5 here.
                    _tgt_now = min(max(_front_v * 0.95, 0.5 * _ae_target), 255.0 * 0.9)
                    _ema = _ego_ae_stats.get("tgt_ema")
                    _tgt_now = _tgt_now if _ema is None else (0.95 * _ema + 0.05 * _tgt_now)
                    _ego_ae_stats["tgt_ema"] = _tgt_now
                    _ae_target = _tgt_now
                    _ae_min_gain = min(_ae_min_gain, 0.5)
                for _cam_name in list(visual.keys()):
                    if "ego" in _cam_name.lower():
                        visual[_cam_name], _ae_gain = _ego_auto_expose(
                            visual[_cam_name], _ae_target,
                            _ae_min_gain, args_cli.ego_ae_max_gain)
                        _ego_ae_stats["sum"] += _ae_gain
                        _ego_ae_stats["n"] += 1
            recorder.push_frame(action_7dof=_action_leader7(act8, device, qmin8, qmax8),
                                observation_state=obs_state, visual_buffers=visual,
                                extra_values=(extra_values or None))
            if _audit_row is not None:
                _audit_row["recorded"] = recorder.current_frame > _audit_row["dataset_frame"]
            if mate_guard_tripped:
                # --tune mate_guard_records_trip: the step the guard observed was executed, so it
                # is recorded and counted (with a detach in the same step) before the leg ends.
                if check_detach is not None and check_detach in _detached_names():
                    detached = True
                return True
            if wrist_force_limit is not None:
                wrist_force_n = float(get_wrist_palm_contact_force(env))
                wrist_force_excess_n = max(
                    0.0,
                    wrist_force_n - float(wrist_force_baseline_n),
                )
                if steps_done > max(0, int(wrist_force_ignore_steps)):
                    if wrist_force_excess_n >= float(wrist_force_limit):
                        wrist_force_hits += 1
                    else:
                        wrist_force_hits = 0
                    if wrist_force_hits >= max(1, int(wrist_force_consecutive_steps)):
                        motion_guard["wrist_force_n"] = wrist_force_n
                        motion_guard["wrist_force_baseline_n"] = float(
                            wrist_force_baseline_n
                        )
                        motion_guard["wrist_force_excess_n"] = wrist_force_excess_n
                        motion_guard["tag"] = str(tag)
                        print(
                            f"[motion guard] {tag} wrist_force={wrist_force_n:.1f}N "
                            f"baseline={float(wrist_force_baseline_n):.1f}N "
                            f"excess={wrist_force_excess_n:.1f}N "
                            f">={float(wrist_force_limit):.1f}N "
                            f"for {wrist_force_hits} frames"
                        )
                        return True
            if check_detach is not None:
                is_detached = check_detach in _detached_names()
                ee_after_z = float(_ee_r(env)[0][2])
                if is_detached and not detached:
                    detached = True
                    detach_z = ee_after_z
                if detached and detach_z is not None:
                    post_detach_actual = max(post_detach_actual, detach_z - ee_after_z)
                    if post_detach_actual + 1e-6 >= max(0.0, float(post_detach_m)):
                        detach_complete = True
                        return True
            if stop_tracking_tol is not None and float(np.max(np.abs(read_arm() - q_cmd))) <= float(stop_tracking_tol):
                return True
            return False

        for _gi, wp in enumerate(wps):
            # pre_timed slices are already 30Hz velocity-continuous: inserting
            # anchor-lag hold frames mid-section would reintroduce the plateaus the
            # section retimer removes, so the lag-cap only runs for immediate legs.
            if (not pre_timed) and lag_cap and args_cli.anchor_lag_cap > 0.0 and args_cli.anchor_lag_hold_steps > 0:
                lag0 = float(np.max(np.abs(read_arm() - q_cmd)))
                holds = 0
                while lag0 > args_cli.anchor_lag_cap and holds < args_cli.anchor_lag_hold_steps:
                    if emit_wp(q_cmd, _gi, ramp_ok=False):
                        break
                    holds += 1
                    lag0 = float(np.max(np.abs(read_arm() - q_cmd)))
                cap_hold_total += holds
                if (bool(getattr(args_cli, "mate_guard_records_trip", False)) and mate_guard is not None
                        and _MATE_TRIP[0]):
                    break
                if retarget_to is not None or detach_complete or motion_guard["tag"] is not None or (
                    stop_tracking_tol is not None
                    and float(np.max(np.abs(read_arm() - q_cmd))) <= float(stop_tracking_tol)
                ):
                    break
                if args_cli.diag and holds >= args_cli.anchor_lag_hold_steps:
                    lag1 = float(np.max(np.abs(read_arm() - q_cmd)))
                    print(f"[lagcap {tag}] saturated holds={holds} lag={lag1:.3f} cap={args_cli.anchor_lag_cap:.3f}")
            if emit_wp(wp, _gi):
                break
        if args_cli.diag:
            ee_now, _ = _ee_r(env)
            lag = float(np.max(np.abs(read_arm() - q_cmd)))
            print(f"[seg {tag}] steps={steps_done}/{len(wps)} lagcap_holds={cap_hold_total} "
                  f"cmd_lag={lag:.3f} ee={np.round(ee_now,4)} detached={detached} "
                  f"post_detach={post_detach_actual:.3f} retarget={retarget_to}")
        if retarget_current is not None or retarget_any_visible:
            return detached, steps_done, retarget_to
        return detached, steps_done

    def sync_to_cmd(grip, tag):
        """Hold the current command until the real arm is close enough for contact work."""
        err0 = float(np.max(np.abs(read_arm() - q_cmd)))
        if args_cli.contact_sync_steps <= 0 or args_cli.contact_sync_tol <= 0.0:
            return 0, err0
        if err0 <= args_cli.contact_sync_tol:
            return 0, err0
        _, n = exec_seg(np.repeat(anchor_arm()[None, :], args_cli.contact_sync_steps, axis=0),
                        grip, tag, fast=True, end_settle_override=0,
                        stop_tracking_tol=args_cli.contact_sync_tol, lag_cap=False)
        err1 = float(np.max(np.abs(read_arm() - q_cmd)))
        if err1 > args_cli.contact_sync_tol and err1 < err0:
            # If a near-limit reach is still converging, wait one additional
            # budget before declaring grasp_not_arrived.
            _, n2 = exec_seg(np.repeat(anchor_arm()[None, :],
                                       max(12, int(args_cli.contact_sync_steps)), axis=0),
                             grip, tag, fast=True, end_settle_override=0,
                             stop_tracking_tol=args_cli.contact_sync_tol, lag_cap=False)
            n += n2
            err1 = float(np.max(np.abs(read_arm() - q_cmd)))
        if args_cli.diag:
            print(f"[sync {tag}] steps={n} err={err0:.3f}->{err1:.3f} tol={args_cli.contact_sync_tol:.3f}")
        return n, err1

    def reinforce_grip(audit_target):
        """Close farther, if needed, until the settled grasp is firmly above the hold target."""
        left_n, right_n, _ = get_gripper_contact_forces(env)
        tau = float(get_gripper_contact_tau(env))
        if args_cli.gripper_binary or (
            tau >= args_cli.grip_hold_tau_min
            and left_n >= args_cli.grip_both_min_n
            and right_n >= args_cli.grip_both_min_n
        ):
            return (
                tau,
                float(left_n),
                float(right_n),
                0,
                max(1, int(args_cli.grip_reclamp_stable_steps)),
            )

        start = grip_hold.copy()
        stable = 0
        used = 0
        for i in range(max(0, int(args_cli.grip_reclamp_steps))):
            frac = float(i + 1) / max(1, int(args_cli.grip_reclamp_steps))
            grip_hold[:] = start + frac * (GRIP_J_CLOSED - start)
            exec_seg(
                np.repeat(anchor_arm()[None, :], 1, axis=0),
                GRIP_CLOSE,
                "RECLAMP",
                fast=True,
                end_settle_override=0,
                lag_cap=False,
                audit_target=audit_target,
            )
            used += 1
            left_n, right_n, _ = get_gripper_contact_forces(env)
            tau = float(get_gripper_contact_tau(env))
            if (
                tau >= args_cli.grip_hold_tau_min
                and left_n >= args_cli.grip_both_min_n
                and right_n >= args_cli.grip_both_min_n
            ):
                stable += 1
                if stable >= max(1, int(args_cli.grip_reclamp_stable_steps)):
                    break
            else:
                stable = 0
        return tau, float(left_n), float(right_n), used, stable

    # ---- free-space SECTION buffer -------------------------------------------
    # Legs queued here are not executed immediately; at the next genuine task
    # stop (grasp CLOSE, TUG/detach, basket RELEASE, final HOME) flush_section
    # retimes the concatenated polyline once (velocity-continuous, non-zero via
    # velocities at leg junctions) and executes it slice-per-leg so every
    # per-frame hook keeps working. Sections are:
    #   A: [prev return -->] APPROACH_LINE* -> PREGRASP -> GRASP   (stop: CLOSE)
    #   C: SETTLE -> ROTATE -> BASKET_APPROACH                     (stop: descend/RELEASE)
    #   D: BASKET_RETREAT -> RET_SETTLE -> RET_ROTATE -> HOME_RETURN
    #      [--> next pick's section A]                             (stop: final HOME only)
    pending_legs = []
    # Per-section velocity scale (1.0 = normal): _flush_legs multiplies the section
    # ceiling by it. Reset to 1.0 at every pick.
    _section_speed = {"scale": 1.0}

    def q_queue():
        """Joint pose the next queued/planned leg must start from."""
        if pending_legs:
            return np.asarray(pending_legs[-1]["traj"][-1], dtype=np.float64).copy()
        return anchor_arm()

    def queue_leg(traj, grip, tag, skip_lead=False, carryover=False, speed_scale=1.0,
                  brake_to=None, single_arc=False, **hooks):
        """Buffer one free-space leg (polyline) for section retiming. carryover
        marks legs whose frames belong to a prior pick (deferred return), so
        flush_section can report them for correct per-apple step accounting.
        speed_scale<1 caps this leg's velocity below the section ceiling (e.g. the
        gentle final approach) without slowing the rest of the continuous spline.
        brake_to (--tune approach_brake_profile): the grasp TCP position this leg
        approaches; the section then takes its per-point ceiling from the tip's
        distance to it, and on the legs that carry it the flat speed_scale is
        replaced by that profile."""
        tr = np.asarray(traj, dtype=np.float64)
        if tr.ndim != 2 or len(tr) == 0:
            return
        if (skip_lead and not pending_legs and not args_cli.record_next_state_action
                and args_cli.skip_lead_eps > 0):
            q_cur = anchor_arm()
            while len(tr) > 1 and float(np.max(np.abs(tr[0] - q_cur))) < args_cli.skip_lead_eps:
                tr = tr[1:]
        if args_cli.diag:
            # Wrist/arm: per segment, does the wrist out-move the arm's leading joint? The
            # section retimer is L-infinity, so every such segment slows the whole arm for
            # the wrist (extra_ticks = what that costs over an arm-only timing). junction=
            # is the wrist step between the end of the previous leg and the start of this
            # one -- a leg planned to a different goal orientation than the one the arm
            # actually reached shows up there, and in the ego view as the fruit jumping
            # across the frame; the next leg's blend absorbs it, at the wrist's expense.
            _wa = _wrist_arm_profile(tr, _hardware_step_rad())
            _junc = ""
            if pending_legs and _pin_ik_ready():
                _R_prev = _pin_fk(pending_legs[-1]["traj"][-1])[1]
                _R_next = _pin_fk(tr[0])[1]
                if _R_prev is not None and _R_next is not None:
                    _junc = (f" junction={_quat_angle_deg(_R_to_quat_wxyz(_R_prev), _R_to_quat_wxyz(_R_next)):.1f}deg"
                             f"<-{pending_legs[-1]['tag']}")
            if _wa["segs"] > 0:
                print(f"[wrist/arm {tag}] segs={_wa['segs']} wrist_led={_wa['led']} "
                      f"({100.0 * _wa['led'] / _wa['segs']:.0f}%) ratio_max={_wa['ratio_max']:.2f} "
                      f"extra_ticks={_wa['extra_ticks']:.1f}{_junc} {_wa['profile']}", flush=True)
        pending_legs.append({"traj": tr, "grip": grip, "tag": tag,
                             "carryover": bool(carryover),
                             "single_arc": bool(single_arc),
                             "speed_scale": float(speed_scale), "hooks": dict(hooks),
                             "brake_to": (None if brake_to is None
                                          else np.asarray(brake_to, dtype=np.float64).copy())})

    def clear_pending():
        pending_legs.clear()

    def flush_section():
        """Retime + execute all pending legs as one velocity-continuous section.

        Executed slice-by-slice through exec_seg(pre_timed=True) so each leg
        keeps its own hooks (retarget, wrist-force guard, bucket watch). A hook
        event truncates the section (remaining slices dropped); the caller
        replans from q_cmd using the normal per-leg flow.
        Returns {"steps", "carryover_steps", "retarget_to", "guard_tag"}.
        """
        out = {"steps": 0, "carryover_steps": 0, "retarget_to": None, "guard_tag": None}
        if not pending_legs:
            return out
        legs = list(pending_legs)
        pending_legs.clear()

        # --- mid-transit perturb-and-recover (--tune perturb_recover_prob) ---
        # DART-style corrective labels: cut the section inside an eligible
        # transit leg, record a nearby offset pose (j1-j3 + half j5; j4/j6
        # untouched), retrace to the cut waypoint, then record the original
        # approach tail. Every draw is gated on the knob, so a run with the knob off
        # is bit-identical to one built without this code.
        _pt_cut = None
        if (bool(args_cli.section_motion)
                and float(args_cli.perturb_recover_prob) > 0.0
                and float(jit_rng.random()) < float(args_cli.perturb_recover_prob)):
            # Only legs that APPROACH fruit. A perturbation is worth recording because
            # of what follows it -- the arm noticing it is off and working its way back
            # onto the target. On a settle, a rotation toward the basket or a return home
            # there is nothing to recover to: the leg simply continues from wherever it
            # was pushed, so the demo shows a jerk and teaches a jerk.
            _pt_ok = ("APPROACH_LINE", "PRE_APPROACH", "ENTRY")
            _pt_bad = ("GRASP", "ACQUIRE", "CLUSTER", "DESCEND",
                       "BASKET", "RET_", "HOME", "SETTLE", "ROTATE", "RELEASE")
            _pt_cands = [
                _i for _i, _lg in enumerate(legs)
                if len(np.asarray(_lg["traj"])) >= 8
                and any(_t in str(_lg["tag"]) for _t in _pt_ok)
                and not any(_t in str(_lg["tag"]) for _t in _pt_bad)
            ]
            if _pt_cands:
                _pc = int(_pt_cands[int(jit_rng.integers(0, len(_pt_cands)))])
                _pn = len(np.asarray(legs[_pc]["traj"]))
                _pm = int(jit_rng.integers(max(1, int(0.3 * _pn)),
                                           max(2, int(0.7 * _pn))))
                _pt_cut = (_pc, _pm)
        if _pt_cut is not None:
            _pc, _pm = _pt_cut
            _leg_c = legs[_pc]
            _tr_c = np.asarray(_leg_c["traj"], dtype=np.float64)
            _head = dict(_leg_c); _head["traj"] = _tr_c[: _pm + 1]
            _tail = dict(_leg_c); _tail["traj"] = _tr_c[_pm:]
            _tail["tag"] = str(_leg_c["tag"])
            out = flush_legs(legs[:_pc] + [_head], out)
            if out["retarget_to"] is not None or out["guard_tag"] is not None:
                return out
            _mag = float(jit_rng.uniform(
                min(float(args_cli.perturb_mag_min_rad), float(args_cli.perturb_mag_max_rad)),
                max(float(args_cli.perturb_mag_min_rad), float(args_cli.perturb_mag_max_rad))))
            _dq = np.zeros(6, dtype=np.float64)
            _dir = jit_rng.uniform(-1.0, 1.0, size=3)
            _dq[:3] = _mag * (_dir / max(float(np.max(np.abs(_dir))), 1e-9))
            _dq[4] = 0.5 * _mag * float(jit_rng.uniform(-1.0, 1.0))
            _q0p = anchor_arm()
            _q_pert = np.clip(_q0p + _dq, qmin6_np, qmax6_np)
            _n_ramp = max(1, int(args_cli.perturb_ramp_steps))
            _step_r = max(1e-6, float(np.max(np.abs(_q_pert - _q0p))) / _n_ramp)

            # Recorded, both ways: an unrecorded displacement would leave a hole in the dataset (the
            # arm teleports sideways between two frames) where the demo should show the recovery.
            # Out, back, then the rest of the approach: resuming the planned line straight from the
            # displaced pose would reach for the apple from beside it, which often fails.
            _out_leg = _without_retarget_hooks(_leg_c)
            _out_leg["traj"] = np.asarray(_jlin(_q0p, _q_pert, _step_r), dtype=np.float64)
            _out_leg["tag"] = f"{_leg_c['tag']}_PERTURB_OUT_RECOVER"
            # A recovery must finish before another target switch can interrupt it.
            # Inheriting retarget_current here would let the retarget debounce fire on
            # the outward ramp, drop the queued retrace, and replan from precisely
            # the displaced pose this choreography is meant to recover from. Keep
            # audit/guard hooks, but suppress retargeting on the synthetic out/back.
            _mid = [_out_leg]
            if bool(args_cli.perturb_retrace):
                _back_leg = _without_retarget_hooks(_leg_c)
                _back_leg["traj"] = np.asarray(_jlin(_q_pert, _q0p, _step_r), dtype=np.float64)
                _back_leg["tag"] = f"{_leg_c['tag']}_PERTURB_RETRACE_RECOVER"
                _mid.append(_back_leg)
            # The next retarget streak must consist of fresh consecutive frames
            # after rejoining the nominal approach, not frames separated by the
            # intervention where retarget checks are deliberately suppressed.
            retarget_streak["name"] = None
            retarget_streak["frames"] = 0
            if args_cli.diag:
                print(f"[perturb] leg={_leg_c['tag']} cut={_pm}/{len(_tr_c)} "
                      f"mag={_mag:.3f}rad frame={ep_steps} -> "
                      f"{'out + back' if len(_mid) > 1 else 'out'}, recorded")
            return flush_legs(_mid + [_tail] + legs[_pc + 1:], out)
        return flush_legs(legs, out)

    section_context = SectionExecutionContext(
        _section_speed, jit_rng, anchor_arm, exec_seg, motion_guard)
    flush_legs = functools.partial(_flush_legs, context=section_context)

    def _transport_leg_ok(traj, carried, samples=24):
        """(ok, why) of a joint-linear transport leg: the planner world along it (never closer
        than at its start or than the validator's margin, as _tug_line) and, with a carried fruit,
        that fruit (a sphere riding rigidly with the tool) clear of every live fruit still on the
        tree. transport_real only."""
        tr = np.asarray(traj, dtype=np.float64)
        if len(tr) < 2:
            return True, None
        idx = np.unique(np.linspace(0, len(tr) - 1, min(samples, len(tr))).astype(int))
        validator = scene.line_validator
        if validator is not None and hasattr(validator, 'minimum'):
            floor = min(float(getattr(validator, 'margin', 0.001)), validator.minimum(tr[0])[0]) - 1e-4
            for k in idx[1:]:
                gap, obstacle = validator.minimum(tr[k])
                if gap < floor:
                    return False, f"world_collision:{obstacle}:{gap * 1000:.1f}mm"
        if carried is not None and _pin_ik_ready():
            p0, R0 = _pin_fk(tr[0])
            if p0 is not None:
                fc = _w2r(env, _fruit_reference_world(env, carried, scene))
                offset = np.asarray(R0, dtype=np.float64).T @ (np.asarray(fc, dtype=np.float64) - np.asarray(p0))
                others = []
                for _o in RED_APPLE_NAMES:
                    if (_o == carried or _o not in env.unwrapped.scene.keys()
                            or _o in _detached_names() or _o in _bucket_names()):
                        continue
                    _ow = _fruit_reference_world(env, _o, scene)
                    if np.any(np.abs(_ow) > HIDDEN_THRESHOLD):
                        continue
                    others.append((_o, np.asarray(_w2r(env, _ow), dtype=np.float64), _apple_radius(_o)))
                r_c = _apple_radius(carried)
                for k in idx:
                    p, R = _pin_fk(tr[k])
                    if p is None:
                        continue
                    c = np.asarray(p) + np.asarray(R) @ offset
                    for _o, oc, r_o in others:
                        if float(np.linalg.norm(c - oc)) < r_c + r_o:
                            return False, f"carried_fruit:{_o}"
        return True, None

    def queue_return(yaw_hint, tag, bucket_watch=None, carryover=False):
        """Queue the open-gripper return legs (tuck @ yaw_hint -> tuck @ 0 ->
        home neighborhood) without holds, so retreat->return->next approach can
        be retimed as one section. Returns the sampled home target.
        transport_real: one concurrent leg straight to the home target (the operator's
        single sweep) when the planner world admits it."""
        ms = args_cli.return_step_rad
        home_target = _sample_episode_home_target(
            q_step0, jit_rng, qmin6_np, qmax6_np, tag)
        hooks = {} if bucket_watch is None else {"bucket_watch": bucket_watch}
        if yaw_hint is not None and bool(getattr(args_cli, "transport_real", False)):
            _tj_ret = np.asarray(_jlin(q_queue(), home_target, ms), dtype=np.float64)
            _ok, _why = _transport_leg_ok(_tj_ret, None)
            if _ok:
                queue_leg(_tj_ret, _transit_grip(), f"{tag}_HOME_RETURN", carryover=carryover,
                          speed_scale=float(args_cli.transport_speed_scale), **hooks)
                return home_target
            print(f"[{tag}] TRANSPORT_REAL return refused: {_why} -> RET_SETTLE/RET_ROTATE legs", flush=True)
        if yaw_hint is not None:
            queue_leg(_jlin(q_queue(), np.concatenate([[float(yaw_hint)], HOME_J2345]), ms),
                      _transit_grip(), f"{tag}_RET_SETTLE", carryover=carryover, **hooks)
            queue_leg(_jlin(q_queue(), np.concatenate([[0.0], HOME_J2345]), ms),
                      _transit_grip(), f"{tag}_RET_ROTATE", carryover=carryover, **hooks)
        queue_leg(_jlin(q_queue(), home_target, ms), _transit_grip(),
                  f"{tag}_HOME_RETURN", carryover=carryover, **hooks)
        return home_target

    def finish_home_hold(home_target, tag="POST_RELEASE"):
        """Final HOME is a genuine stop: settle hold + one retry (mirrors
        return_home's tail; used only on the last pick's return)."""
        if args_cli.home_return_settle > 0:
            exec_seg(np.repeat(home_target[None, :], args_cli.home_return_settle, axis=0),
                     _transit_grip(), f"{tag}_HOME_HOLD", fast=True, end_settle_override=0,
                     lag_cap=False)
        err = float(np.max(np.abs(read_arm() - q_step0)))
        if err > args_cli.home_guard_tol and args_cli.home_return_settle > 0:
            retry_target = _sample_episode_home_target(
                q_step0, jit_rng, qmin6_np, qmax6_np, f"{tag}_HOME_RETRY")
            exec_seg(np.repeat(retry_target[None, :], args_cli.home_return_settle, axis=0),
                     _transit_grip(), f"{tag}_HOME_RETRY", fast=False)
            err = float(np.max(np.abs(read_arm() - q_step0)))
        if args_cli.diag or err > args_cli.home_guard_tol:
            print(f"[home {tag}] err={err:.3f} tol={args_cli.home_guard_tol:.3f}")
        return err

    def _section_start_pose():
        """Geometric start pose for the next approach while legs are still
        pending (arm not yet moved). TCP pos from cuRobo FK at the queue end;
        quat approximated by the reset/home EE quat (the queue always ends in
        the q_step0 neighborhood; with the default --approach_line_waypoints=1
        the slerp fraction is 1.0 so the start quat is unused)."""
        if pending_legs:
            f = cli.fk(q_queue())
            jm = str(cli.ready.get("jmode", "identity"))
            if f.get("ok") and jm in f:
                return np.asarray(f[jm]["pos"], dtype=np.float64), ee_quat_reset.copy()
            # FK unavailable (server error) -> execute pending, then measure. If a
            # deferred leg hits the basket here, motion_guard["tag"] stays set
            # (shared) and the episode keep-gate discards it.
            flush_section()
        return _ee_r(env)

    def _retarget_backoff(from_nm):
        """Retrace the leg being abandoned, instead of inventing a way out of it.

        A retarget executed in place drags the gripper sideways through the canopy at the
        depth already reached, and nothing checks that transit: the planner carries no fruit
        obstacles and the swept-corridor margin runs on the GRASP leg only. A fresh -radial
        line out is no safer: it is still an unchecked path through fruit and can sweep
        across the apple being abandoned. The path the arm just travelled is known to be
        clear, so walk this leg's commanded waypoints backwards toward where the approach
        (and any perturbation cut into it) began, and re-approach from there.

        `retarget_backoff_m` caps how far back to go, measured along the retraced joint
        path in Cartesian terms; 0 disables the back-off and retargets in place.
        """
        d = float(getattr(args_cli, "retarget_backoff_m", 0.0))
        if d <= 0.0 or len(_LEG_TRAIL) < 3:
            return
        try:
            trail = [np.asarray(q, dtype=np.float64) for q in _LEG_TRAIL]
            # Walk back until the TCP has retreated `d`, or the leg's start is reached.
            f = cli.fk(trail[-1])
            jm = str(cli.ready.get("jmode", "identity"))
            if not (f.get("ok") and jm in f):
                return
            here = np.asarray(f[jm]["pos"], dtype=np.float64)
            cut = 0
            for k in range(len(trail) - 2, -1, -1):
                fk = cli.fk(trail[k])
                if not (fk.get("ok") and jm in fk):
                    continue
                if float(np.linalg.norm(np.asarray(fk[jm]["pos"]) - here)) >= d:
                    cut = k
                    break
            back = trail[cut:][::-1]
            if len(back) < 2:
                return
            # Thin it out: the outbound path was retimed for a careful approach; coming
            # back over the same points needs far fewer of them.
            step = max(1, len(back) // 12)
            back = back[::step]
            if not np.allclose(back[-1], trail[cut]):
                back.append(trail[cut])
            queue_leg(np.asarray(back, dtype=np.float64), _transit_grip(),
                      "RETARGET_BACKOFF")
            if args_cli.diag:
                print(f"[EP {ep}] retarget BACKOFF: retraced {len(back)} waypoints "
                      f"back along the leg (was on {from_nm})")
        except Exception as _e:
            if args_cli.diag:
                print(f"[EP {ep}] retarget BACKOFF skipped: {type(_e).__name__}: {_e}")

    plan = functools.partial(
        _plan_episode, cli, env, q_queue, qmin6_np, qmax6_np, read_arm,
        natural_audit=(lambda event: natural_attempts.append(dict(
            target=nm, frame=int(ep_steps), dataset_frame=int(recorder.current_frame), **event)))
        if (getattr(args_cli, 'natural_approach', False)
            or getattr(args_cli, 'gaze_transport', False)) else None)


    def exec_unrecorded(traj_sim, grip=GRIP_OPEN, settle_steps=8):
        """Move to an episode start pose without adding frames to the dataset."""
        nonlocal q_cmd
        traj = list(np.asarray(traj_sim, dtype=np.float64))
        if traj and settle_steps > 0:
            traj.extend([traj[-1]] * int(settle_steps))
        for wp in traj:
            if args_cli.gripper_binary:
                action = np.empty(7, dtype=np.float32)
                action[6] = grip
            else:
                action = np.empty(8, dtype=np.float32)
                action[6:8] = _limit_gripper_command(
                    GRIP_J_CLOSED if grip == GRIP_EMPTY_CLOSED
                    else GRIP_J_OPEN * float(grip) if 0.0 < grip < 1.0
                    else (GRIP_J_OPEN if grip >= 0.0 else grip_hold),
                    _grip_cmd_last, GRIP_RATE_MAX)
            action[:6] = np.asarray(wp, dtype=np.float32)
            state["obs"], _, _, _, _ = env.step(
                torch.from_numpy(action).to(device, torch.float32).unsqueeze(0)
            )
            q_cmd = np.asarray(wp, dtype=np.float64).copy()

    def _wait_mate_relax(mate_name, limit_n=27.0, max_frames=42):
        """Force-feedback pause: contact detection needs a signal independent of the scene's
        exact millimetre differences. Read the touching mate's live stem force (env accessor
        get_apple_stem_forces) and hold the current command in 6-frame chunks while it
        exceeds limit_n, so transients decay and the pause is recorded as a human-like
        hesitation. Returns the final Fv (None if the signal is unavailable). A Fv still
        above limit after the wait means a static preload (pressed pair): the caller must
        choose the least-disturbance path."""
        try:
            _get_fv = _apple_base_cfg().get_apple_stem_forces
        except Exception:
            return None
        try:
            fv = float(_get_fv().get(mate_name, 0.0))
        except Exception:
            return None
        waited = 0
        fv0 = fv
        while fv > float(limit_n) and waited < int(max_frames):
            exec_seg(np.repeat(anchor_arm()[None, :], 6, axis=0), GRIP_CLOSE,
                     "MATE_RELAX", fast=True, end_settle_override=0)
            waited += 6
            try:
                fv = float(_get_fv().get(mate_name, 0.0))
            except Exception:
                break
        if waited > 0:
            print(f"[EP {ep}] MATE-RELAX {mate_name}: Fv {fv0:.1f}->{fv:.1f}N "
                  f"({waited} hold frames)")
        return fv

    def return_home(yaw_hint=None, tag="RETURN_HOME", interrupt_on_visible=False):
        """Recorded open-gripper return to the q_step0 neighborhood.

        ``yaw_hint`` routes through the tucked pose. During start recovery,
        ``interrupt_on_visible`` stops at a stable wrist-visible apple and
        returns ``(current_home_error, apple_name)``.
        """
        ms = args_cli.return_step_rad
        home_target = _sample_episode_home_target(
            q_step0, jit_rng, qmin6_np, qmax6_np, tag)

        def run_leg(traj, leg_tag, fast):
            result = exec_seg(
                traj,
                _transit_grip(),
                leg_tag,
                fast=fast,
                retarget_any_visible=interrupt_on_visible,
            )
            return result[2] if interrupt_on_visible else None

        def return_legs():
            if yaw_hint is not None:
                yield (_jlin(anchor_arm(), np.concatenate([[float(yaw_hint)], HOME_J2345]), ms),
                       "RET_SETTLE", True)
                # j1 points already at the home target, not at the written zero. With zero
                # the base rotation would do yaw_hint -> 0 -> q_step0+jitter: it leaves,
                # comes back to zero and sets off again the other way, reversing j1 where
                # a single sweep would not. The jitter stays -- it is there so the same pose is not
                # always commanded, where the tool's Euler angles are ill-conditioned --
                # but the intermediate leg brings it forward instead of crossing zero.
                yield (_jlin(anchor_arm(), np.concatenate(
                    [[float(home_target[0])], HOME_J2345]), ms), "RET_ROTATE", True)
            yield _jlin(anchor_arm(), home_target, ms), "HOME_RETURN", False
            if args_cli.home_return_settle > 0:
                yield (np.repeat(home_target[None, :], args_cli.home_return_settle, axis=0),
                       "HOME_HOLD", True)

        for trajectory, suffix, fast in return_legs():
            visible_target = run_leg(trajectory, f"{tag}_{suffix}", fast)
            if visible_target is not None:
                return float(np.max(np.abs(read_arm() - q_step0))), visible_target
        err = float(np.max(np.abs(read_arm() - q_step0)))
        if err > args_cli.home_guard_tol and args_cli.home_return_settle > 0:
            retry_target = _sample_episode_home_target(
                q_step0, jit_rng, qmin6_np, qmax6_np, f"{tag}_HOME_RETRY")
            visible_target = run_leg(
                np.repeat(retry_target[None, :], args_cli.home_return_settle, axis=0),
                f"{tag}_HOME_RETRY",
                False,
            )
            if visible_target is not None:
                return float(np.max(np.abs(read_arm() - q_step0))), visible_target
            err = float(np.max(np.abs(read_arm() - q_step0)))
        if args_cli.diag or err > args_cli.home_guard_tol:
            print(f"[home {tag}] err={err:.3f} tol={args_cli.home_guard_tol:.3f}")
        return (err, None) if interrupt_on_visible else err

    # --- PHASE 3/14 - RECORDED PROLOGUE - skip_basket / MISS_RECOVERY / START_RECOVERY / START_HOLD ---
    retarget_streak = {"name": None, "frames": 0}
    # --skip_basket_last_prob: per-episode draw (jit_rng -> deterministic, scene RNG
    # untouched); consumed at the last pick's post-detach branch below.
    skip_basket_done = None
    _skip_basket_this_ep = (
        float(args_cli.skip_basket_last_prob) > 0.0
        and float(jit_rng.random()) < float(args_cli.skip_basket_last_prob)
    )

    # ---- MISS_RECOVERY entry (RaC/IntervenGen-style) ----
    # With prob --miss_recovery_prob the episode starts with the wrist already at a
    # "missed grasp" pose beside/above/below the first target (transit unrecorded,
    # same mechanism as the START_RECOVERY setup); the recorded episode then begins
    # with the scripted correction: straight back-out along the approach radial
    # (tag MISS_RECOVER_* -> phase 12) and the normal approach re-centers + grasps
    # (via forced_target). The mistake itself is never recorded, only the recovery.
    miss_recovery_used = False
    miss_forced_target = None
    if (
        n_apples0 > 0
        and float(args_cli.miss_recovery_prob) > 0.0
        and float(jit_rng.random()) < float(args_cli.miss_recovery_prob)
    ):
        _mr_sorted = _apples_sorted(env, scene)
        if _mr_sorted:
            mr_name, mr_root, mr_rad = _mr_sorted[0]
            mr_root = np.asarray(mr_root, dtype=np.float64)
            _mr_yaw = float(np.arctan2(mr_root[1], mr_root[0]))
            _mr_u = np.array([np.cos(_mr_yaw), np.sin(_mr_yaw), 0.0])   # approach radial
            _mr_t = np.array([-np.sin(_mr_yaw), np.cos(_mr_yaw), 0.0])  # tangential
            # Orientation family of the chosen miss pose (see phantom-apple pose below);
            # the slide and the back-out reuse it.
            _mr_quats = None
            _mr_others = np.asarray(
                [_w2r(env, _apple_world(env, a["name"])) for a in apples0
                 if a["name"] != mr_name], dtype=np.float64,
            ).reshape(-1, 3)
            push_obs()       # refresh the planner world for the unrecorded transit
            # Place the miss pose beside the apple at the same radial depth (no
            # depth shortening), with the gripper closed on nothing (the true
            # post-missed-grasp state); and the transit must never sweep across
            # the apple: unrecorded transit to a standoff on the miss pose's
            # radial, then a short radial slide beside the fruit.
            miss_traj = None
            miss_pos = None
            miss_stand = None
            for _ in range(24):
                _phi = float(jit_rng.uniform(0.0, 2.0 * np.pi))
                _fd = str(getattr(args_cli, "miss_dir", "any"))
                if _fd != "any":
                    _phi = {"up": np.pi / 2, "down": -np.pi / 2,
                            "left": np.pi, "right": 0.0}[_fd]
                _mag = float(mr_rad) + float(jit_rng.uniform(
                    float(args_cli.miss_recovery_offset_min),
                    float(args_cli.miss_recovery_offset_max)))
                if np.sin(_phi) < -0.5:
                    _mag *= 0.8   # shorter below the apple: the full offset sits a touch too low
                cand = (mr_root
                        + _mag * (np.cos(_phi) * _mr_t + np.sin(_phi) * np.array([0.0, 0.0, 1.0]))
                        - float(args_cli.miss_recovery_back_m) * _mr_u)   # a touch further back
                if cand[2] < 0.06:
                    continue    # keep clear of the base/table plane
                if _mr_others.size and float(
                        np.min(np.linalg.norm(_mr_others - cand[None, :], axis=1))) < 0.06:
                    continue    # never start wedged against a non-target apple
                # Phantom-apple pose (the pose must look as if grasping an
                # apple beside the target, with no look-at and no twist):
                # the same radial-grasp family as any other apple, computed at
                # the shifted point: yaw = that point's own radial, standard
                # pitch, wrist parallel to the ground, joints consistent with
                # every other motion.
                _ph_yaw = float(np.arctan2(cand[1], cand[0]))
                _cand_quats, _ = _absolute_pitch_candidates(
                    _aligned_quat(ee_q_base, _ph_yaw), _ph_yaw,
                    args_cli.grasp_ee_pitch_rad,
                    offsets_deg=(0.0, -4.0, 4.0),
                )
                _stand = cand - 0.10 * _mr_u
                tj = plan(_stand, _cand_quats, "MISS_RECOVERY_SETUP")
                if tj is None:
                    # fallback: the plain radial family of the target apple
                    _cand_quats, _ = _absolute_pitch_candidates(
                        _aligned_quat(ee_q_base, _mr_yaw), _mr_yaw,
                        args_cli.grasp_ee_pitch_rad, offsets_deg=(0.0, -4.0, 4.0))
                    tj = plan(_stand, _cand_quats, "MISS_RECOVERY_SETUP")
                if tj is not None:
                    miss_traj, miss_pos, miss_stand = tj, cand, _stand
                    _mr_quats = _cand_quats   # slide/backout keep the miss pose's orientation
                    break
            if miss_traj is not None:
                # Label the recovery frames with their true target: with
                # target_idx=-1 the target and visibility heads would be
                # unsupervised exactly during the recovery they should learn.
                cur_pick_target[0] = mr_name
                print(f"[EP {ep}] MISS_RECOVERY setup UNRECORDED: home -> standoff "
                      f"{np.round(miss_stand, 3)} -> beside-apple miss pose "
                      f"{np.round(miss_pos, 3)} (target {mr_name}, r={mr_rad:.3f}, "
                      f"gripper closed-empty)")
                exec_unrecorded(miss_traj, float(args_cli.miss_grip_frac))
                _tj_slide = plan(miss_pos, _mr_quats, "MISS_RECOVERY_SETUP2")
                if _tj_slide is not None:
                    exec_unrecorded(_tj_slide, float(args_cli.miss_grip_frac))
                else:
                    # degraded: the slide next to the apple would not plan (cuboid
                    # margin) -> the standoff itself becomes the miss pose.
                    miss_pos = miss_stand
                    print(f"[EP {ep}] MISS_RECOVERY slide unplannable -> miss=standoff")
                back_goal = np.asarray(miss_pos, dtype=np.float64) - float(
                    args_cli.miss_recovery_backout_m) * _mr_u
                tj_back = plan(back_goal, _mr_quats, "MISS_RECOVER_BACKOUT")
                miss_recovery_used = True
                miss_forced_target = mr_name
                if tj_back is not None:
                    # backout with the gripper still closed-empty (the miss state);
                    # it opens naturally on the recorded re-approach legs.
                    exec_seg(tj_back, float(args_cli.miss_grip_frac), "MISS_RECOVER_BACKOUT")
                    print(f"[EP {ep}] MISS_RECOVERY recorded: back-out "
                          f"{float(args_cli.miss_recovery_backout_m):.2f}m -> normal "
                          f"approach re-centers on {mr_name}")
                else:
                    print(f"[EP {ep}] MISS_RECOVERY back-out unplannable -> direct "
                          f"re-approach from miss pose on {mr_name}")
            else:
                print(f"[EP {ep}] MISS_RECOVERY skipped: no reachable miss pose for {mr_name}")

    recovery_forced_target = None
    start_recovery_used = False
    if (
        n_apples0 > 0
        and not miss_recovery_used
        and n_apples0 <= max(0, int(args_cli.start_recovery_max_apples))
        and float(args_cli.start_recovery_prob) > 0.0
        and float(jit_rng.random()) < float(args_cli.start_recovery_prob)
    ):
        spawn = _apple_base_cfg().RANDOM_CONFIG
        apple_points = np.asarray(
            [_w2r(env, _apple_world(env, apple["name"])) for apple in apples0],
            dtype=np.float64,
        )
        recovery_candidates = []
        for _ in range(max(1, int(args_cli.start_recovery_samples))):
            point = np.array([
                jit_rng.uniform(spawn.spawn_x_min, spawn.spawn_x_max),
                jit_rng.uniform(spawn.spawn_y_min, spawn.spawn_y_max),
                jit_rng.uniform(spawn.spawn_z_min, spawn.spawn_z_max),
            ], dtype=np.float64)
            min_apple_d = float(np.min(np.linalg.norm(apple_points - point[None, :], axis=1)))
            if min_apple_d >= float(args_cli.start_recovery_min_apple_distance):
                recovery_candidates.append((min_apple_d, point))
        recovery_candidates.sort(key=lambda item: item[0], reverse=True)
        push_obs()
        recovery_traj = None
        recovery_pos = None
        recovery_yaw = None
        recovery_clearance = None
        for recovery_clearance, candidate in recovery_candidates:
            candidate_yaw = float(np.arctan2(candidate[1], candidate[0]))
            recovery_quats, _ = _absolute_pitch_candidates(
                _aligned_quat(ee_q_base, candidate_yaw),
                candidate_yaw,
                args_cli.grasp_ee_pitch_rad,
                offsets_deg=(0.0, -4.0, 4.0),
            )
            candidate_traj = plan(candidate, recovery_quats, "START_RECOVERY_SETUP")
            if candidate_traj is not None:
                recovery_traj = candidate_traj
                recovery_pos = candidate
                recovery_yaw = candidate_yaw
                break
        if recovery_traj is not None:
            print(
                f"[EP {ep}] START_RECOVERY setup is UNRECORDED: home -> "
                f"{np.round(recovery_pos, 3)}"
            )
            exec_unrecorded(recovery_traj, _transit_grip())
            start_recovery_used = True
            print(
                f"[EP {ep}] START_RECOVERY recording begins: free_pose="
                f"{np.round(recovery_pos, 3)} nearest_apple={recovery_clearance:.3f}m -> home"
            )
            _, recovery_forced_target = return_home(
                recovery_yaw,
                "START_RECOVERY",
                interrupt_on_visible=bool(args_cli.start_recovery_interrupt_on_apple),
            )
            if recovery_forced_target is not None:
                print(
                    f"[EP {ep}] START_RECOVERY interrupted: wrist sees "
                    f"{recovery_forced_target} -> pick directly"
                )
            prev_ep_steps = ep_steps
        else:
            print(
                f"[EP {ep}] START_RECOVERY no reachable free pose with "
                f"apple_clearance>={args_cli.start_recovery_min_apple_distance:.3f}m"
            )
            q_cmd = q_step0.copy()

    if (bool(args_cli.grip_open_late) and not miss_recovery_used
            and not start_recovery_used):
        # Start with the gripper closed at home, then open near the fruit under
        # --grip_open_late. Recovery episodes start away from home, so they skip
        # this hold to avoid recording a discontinuous initial pose.
        exec_seg(np.repeat(q_step0[None, :], 4, axis=0), GRIP_EMPTY_CLOSED,
                 "START_HOLD", fast=True, end_settle_override=0)
    # --- PHASE 4/14 - PICK LOOP HEAD - target choice, retarget, return leg, pre-pick guard, labels ---
    picks = 0
    forced_target = miss_forced_target if miss_forced_target is not None else recovery_forced_target
    retarget_chain = 0
    retarget_forbidden = set()
    retarget_streak = {"name": None, "frames": 0}

    def apply_retarget(target, label):
        nonlocal retarget_chain, abort_reason, retarget_streak, forced_target
        retarget_chain += 1
        if retarget_chain > args_cli.wrist_retarget_max_per_pick:
            abort_reason = "wrist_retarget_loop"
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
            return False
        print(f"[EP {ep}] wrist retarget {label} {nm} -> {target}")
        _retarget_backoff(nm)
        retarget_streak = {"name": None, "frames": 0}
        forced_target = target
        return True

    while picks < pick_limit:
        retarget_resume = forced_target is not None
        if retarget_resume:
            nm = forced_target
            forced_target = None
            if (not _candidate_allowed(nm, scene) or nm not in env.unwrapped.scene.keys()
                    or nm in _detached_names() or nm in _bucket_names()):
                continue
            _pw_forced = _fruit_reference_world(env, nm, scene)
            if np.any(np.abs(_pw_forced) > HIDDEN_THRESHOLD):
                continue
            root_r = _w2r(env, _pw_forced)
            rad = _apple_radius(nm)
        else:
            retarget_chain = 0
            retarget_forbidden = set()
            retarget_streak = {"name": None, "frames": 0}
            # Expire touching-pair lower-first probe-defers whenever an apple detached since
            # the last defer: a lower deferred because its touching upper blocked it becomes
            # re-evaluatable once that upper is picked (its occluder is gone).
            _det_now = len(_detached_names())
            if _det_now != _probe_last_det[0]:
                _PROBE_DEFERRED.clear()
                _probe_last_det[0] = _det_now
            # Select the next target at home, so the ego camera is not read while return legs are
            # still queued: (1) flush the pending return (arm physically at home), (2) take a fresh
            # 3-frame ego vote (same majority scheme as the opening snapshot), (3) only then choose.
            # The vote replaces the snapshot in _HOME_EGO_VIS, and _dag_order_ego consumes it here.
            if picks > 0:
                if pending_legs:
                    _sec_home = flush_section()
                    _home_flush_carry[0] += int(_sec_home["carryover_steps"])
                if (getattr(args_cli, "dag_pick_order", False)
                        and args_cli.camera_driven_selection
                        and args_cli.visible_first_selection):
                    # Optional dwell (--tune home_intermediate_settle_steps) at the return
                    # target already reached; the two 2-frame vote holds and the RNG draws
                    # do not depend on it. pre_timed makes one repeated command exactly one
                    # recorded control tick.
                    _home_extra_settle = int(args_cli.home_intermediate_settle_steps)
                    if _home_extra_settle > 0:
                        exec_seg(
                            np.repeat(anchor_arm()[None, :], _home_extra_settle, axis=0),
                            _transit_grip(), "HOME_INTERMEDIATE_SETTLE", fast=True,
                            end_settle_override=0, lag_cap=False, pre_timed=True,
                        )
                    _hv_votes2 = {}
                    for _vread2 in range(3):
                        _eb2 = _wrist_visibility_bboxes(env, args_cli.wrist_retarget_camera, scene.segmentation_index)
                        for _k2, _nm2 in enumerate(RED_APPLE_NAMES):
                            if (_k2 < len(_eb2) and float(_eb2[_k2][0]) >= 0.5
                                    and _bbox_prominence_row(_eb2[_k2])
                                    >= float(args_cli.wrist_retarget_score_min)):
                                _hv_votes2[_nm2] = _hv_votes2.get(_nm2, 0) + 1
                        if _vread2 < 2:
                            exec_seg(np.repeat(anchor_arm()[None, :], 2, axis=0),
                                     _transit_grip(), "HOME_VOTE", fast=True,
                                     end_settle_override=0)
                    _HOME_EGO_VIS[0] = {n: (1.0 if _hv_votes2.get(n, 0) >= 2 else 0.0)
                                        for n in RED_APPLE_NAMES}
                    _HOME_VOTE_MID[0] = True
            remaining = [(n, pr, rr) for n, pr, rr in _apples_sorted(env, scene)
                         if _candidate_allowed(n, scene) and n not in _detached_names() and n not in _bucket_names()]
            _HOME_VOTE_MID[0] = False
            if not remaining:
                break
            nm, root_r, rad = remaining[0]
        _DAG_ORDER_LAST_PICK[0] = np.asarray(root_r, dtype=np.float64)
        if picks > 0 and not retarget_resume and not pending_legs:
            # A pending deferred return is the home path; only guard when nothing
            # is queued (e.g. start-recovery or a mis-predicted flush left home).
            _herr = float(np.max(np.abs(read_arm() - q_step0)))
            if _herr > args_cli.home_guard_tol:
                print(f"[EP {ep}] pre-pick home guard err={_herr:.3f} -> q_step0")
                return_home(None, "PRE_PICK_GUARD")
        # Frames of the previous pick's deferred return carried into this pick's
        # section (captured at the GRASP flush) -> re-attributed for step_ratio.
        section_carryover = _home_flush_carry[0]
        _home_flush_carry[0] = 0
        _section_speed["scale"] = 1.0   # normal section speed, reset per pick
        # Dense target_idx: the label follows the current pick target (nm ==
        # forced_target == retarget_to). Set after the PRE_PICK_GUARD home leg so
        # home frames stay -1, and before the first approach leg.
        cur_pick_target[0] = nm
        pick_ego = _new_pick_ego(nm)
        push_obs()
        # --- PHASE 5/14 - TARGET GEOMETRY - neighbours, cluster, tilt, gap-centering, grasp pose, reach probe ---
        _FAMILY_NATIVE_REF.clear()   # every pick is first planned on the collector's own reference
        root_r = _w2r(env, _fruit_reference_world(env, nm, scene))  # fresh control reference
        if args_cli.grasp_height_offset_m is None:
            grasp_height_offset_effective_m = (
                float(args_cli.grasp_height_r) - 1.0
            ) * float(rad)
        else:
            grasp_height_offset_effective_m = float(args_cli.grasp_height_offset_m)
        grasp_height_r_effective = (
            1.0 + grasp_height_offset_effective_m / max(float(rad), 1e-9)
        )
        upper_neighbor_guard = None
        _cluster_thread_neighbor = None    # (pr_robot, radius, name) of a clustered upper
        #   neighbor kept at shoulder -> the gap-thread roll search below threads it.
        if grasp_height_offset_effective_m > 0.0:
            for other_name, other_pr, other_rad in _apples_sorted(env, scene):
                if other_name == nm or other_name in _detached_names() or other_name in _bucket_names():
                    continue
                horizontal_gap = float(np.hypot(
                    other_pr[0] - root_r[0],
                    other_pr[1] - root_r[1],
                ))
                vertical_gap = float(other_pr[2] - root_r[2])
                # Depth-split: the upper-neighbour guard below is for a genuine
                # same-depth vertical stack only. If the "upper" neighbour is actually a back
                # apple (radial R differs by more than the tolerance), it is a
                # separate front-first pick.
                _depth_gap = abs(float(np.hypot(other_pr[0], other_pr[1]))
                                 - float(np.hypot(root_r[0], root_r[1])))
                if (
                    _depth_gap < float(args_cli.cluster_depth_tol)
                    and horizontal_gap < float(rad + other_rad + 0.025)
                    and 0.0 < vertical_gap < float(rad + other_rad + 0.03)
                ):
                    # If the upper neighbor is a cluster member (harvested next via the lower-first
                    # pick-order), keep the shoulder grasp: a centre grasp on the widest part makes the apple
                    # roll out of the pinch during the tug (detach_failed, apple Δ=0). Brushing the upper
                    # apple is fine, it is the very next pick. Only a non-cluster upper apple forces centre.
                    center_dist = float(np.linalg.norm(other_pr - root_r))
                    # Touching-pair center grasp: if the upper neighbour touches the target and
                    # sits at-or-in-front-of its depth (R_other <= R_target), a shoulder grasp of
                    # the lower apple runs its radial approach straight into that upper apple ->
                    # grasp_not_arrived. Use a centre grasp so the gripper seats
                    # below the upper apple. A deeper upper apple does not block
                    # the shoulder approach.
                    _R_other = float(np.hypot(other_pr[0], other_pr[1]))
                    _R_tgt = float(np.hypot(root_r[0], root_r[1]))
                    _u_pair = np.asarray(other_pr, dtype=np.float64) - np.asarray(root_r, dtype=np.float64)
                    _touch_center = (center_dist < (_apple_support(nm, _u_pair)
                                                    + _apple_support(other_name, _u_pair)
                                                    + float(args_cli.touch_pair_m))
                                     and _R_other <= _R_tgt + 0.01)
                    if (args_cli.cluster_lower_shoulder_grasp
                            and not _touch_center
                            and center_dist < float(rad + other_rad + args_cli.cluster_gap_m)):
                        upper_neighbor_guard = f"{other_name}:cluster-shoulder"
                        _cluster_thread_neighbor = (
                            np.asarray(other_pr, dtype=np.float64).copy(),
                            float(other_rad),
                            str(other_name),
                        )
                        break
                    grasp_height_offset_effective_m = 0.0
                    grasp_height_r_effective = 1.0
                    upper_neighbor_guard = (f"{other_name}:touch-center" if _touch_center
                                            else other_name)
                    break
                # A same-height touching neighbour engages the same gap-centering
                # machinery used for stacked pairs; grasp height is unchanged.
                if (_depth_gap < float(args_cli.cluster_depth_tol)
                        and horizontal_gap < float(rad + other_rad + 0.02)
                        and abs(vertical_gap) <= 0.02):
                    upper_neighbor_guard = f"{other_name}:touch-side"
                    _cluster_thread_neighbor = (
                        np.asarray(other_pr, dtype=np.float64).copy(),
                        float(other_rad), str(other_name))
                    break
                # A below-diagonal touching mate also uses lateral gap-centering;
                # grasp height stays.
                if (_depth_gap < float(args_cli.cluster_depth_tol)
                        and horizontal_gap < float(rad + other_rad + 0.02)
                        and -float(rad + other_rad + 0.03) < vertical_gap < -0.02):
                    upper_neighbor_guard = f"{other_name}:touch-below"
                    _cluster_thread_neighbor = (
                        np.asarray(other_pr, dtype=np.float64).copy(),
                        float(other_rad), str(other_name))
                    break
            if upper_neighbor_guard is None and args_cli.diag:
                # If the guard did not engage, print the nearest live neighbour's
                # gaps so the decision is diagnosable from the log.
                _dbg = []
                for _on, _opr3, _ord3 in _apples_sorted(env, scene):
                    if _on == nm or _on in _detached_names() or _on in _bucket_names():
                        continue
                    _dbg.append((float(np.linalg.norm(_opr3 - root_r)), _on,
                                 float(np.hypot(_opr3[0] - root_r[0], _opr3[1] - root_r[1])),
                                 float(_opr3[2] - root_r[2]),
                                 abs(float(np.hypot(_opr3[0], _opr3[1]))
                                     - float(np.hypot(root_r[0], root_r[1])))))
                if _dbg:
                    _dbg.sort()
                    _d0 = _dbg[0]
                    print(f"[EP {ep}] guard=None for {nm}: nearest {_d0[1]} 3D={_d0[0]:.3f} "
                          f"hgap={_d0[2]:.3f} vgap={_d0[3]:+.3f} depthgap={_d0[4]:.3f} "
                          f"(gate: depth<{args_cli.cluster_depth_tol}, "
                          f"h<r1+r2+0.025, 0<v<r1+r2+0.03)")
        # Apple tilt awareness: read the apple's stem axis (robot frame). For a top-down
        # grasp a j6 roll about the (vertical) approach axis only yaws the claw, so it does
        # not follow a left-right lean; instead tilt the whole grasp frame from vertical onto
        # the stem axis (_tilt_q) so the gripper pitches into the lean and the fingers
        # straddle the tilted equator. Offset the grasp height along the stem and tilt the
        # approach axis.
        _apple_tilt_on = float(args_cli.apple_tilt_max_deg) > 0.0
        _grip_tilt_on = _apple_tilt_on and bool(args_cli.apple_tilt_align_grip)
        _tilt_q = np.array([1.0, 0.0, 0.0, 0.0])
        _stem_axis_r = np.array([0.0, 0.0, 1.0])
        if _apple_tilt_on:
            try:
                _aqw = env.unwrapped.scene[nm].data.root_quat_w[0].cpu().numpy().astype(np.float64)
                _stem_axis_r = _qri(_root(env)[1], _quat_to_R(_aqw) @ np.array([0.0, 0.0, 1.0]))
                _stem_axis_r = _stem_axis_r / max(float(np.linalg.norm(_stem_axis_r)), 1e-9)
                if _grip_tilt_on:
                    _tilt_q = _quat_from_z_to(_stem_axis_r)
            except Exception:
                _apple_tilt_on = False
                _grip_tilt_on = False
                _tilt_q = np.array([1.0, 0.0, 0.0, 0.0])
                _stem_axis_r = np.array([0.0, 0.0, 1.0])
        # gc = fruit centre + grasp_height_offset along the stem axis. The centre is
        # one radius above the pivot for the apple asset and on the pivot for others,
        # so the offset comes from the measured prim, never from the radius.
        gc = root_r + float(_apple_pivot_to_centre(nm)
                            + grasp_height_offset_effective_m) * _stem_axis_r
        # fc = the fruit centre, without the grasp offset and without the shift toward
        # the gap. gc is the GRASP target; the optical judge has to project fc, which
        # is the point the projection was validated on against the recorded boxes.
        # The two differ by grasp_height_offset_effective_m plus the gap-shift
        # when gap-centering is on.
        fc = root_r + float(_apple_pivot_to_centre(nm)) * _stem_axis_r
        if scene.fruit_centre is not None:
            fc = root_r + np.array([0.,0.,float(_apple_pivot_to_centre(nm))])
            gc = fc + grasp_height_offset_effective_m * _stem_axis_r
        # Gap-centering. Aim the near finger at
        # the inter-apple gap, not the neighbour's body. Gap point on the target surface toward
        # the neighbour: P_gap = C_t + (r_t - m)*d_hat (m biases a hair wider toward the
        # target so any error grazes the target edge, never rams the neighbour). The near
        # finger sits U along +opening from the TCP -> put gc so it lands at P_gap:
        #   gc = C_t - (U - r_t + m)*d_hat.
        # d_hat is the visible inter-apple bearing (wrist cam) -> the aim is image-grounded;
        # the compliant stems then let the apples tilt aside as the finger enters the gap.
        _gap_center_active = False
        if args_cli.cluster_gap_center and _cluster_thread_neighbor is not None:
            _nb_pr, _nb_rad, _nb_name = _cluster_thread_neighbor
            # d_hat = inter-apple bearing, taken in the finger-opening plane (horizontal
            # tangential) since the near-finger offset U is along that axis. The near finger
            # then lands at the gap laterally; the grasp height sets the vertical.
            _yaw0 = float(np.arctan2(gc[1], gc[0]))
            _ty0 = np.array([-np.sin(_yaw0), np.cos(_yaw0), 0.0])
            _nb_lat = float((np.asarray(_nb_pr, dtype=np.float64) - gc) @ _ty0)
            if abs(_nb_lat) > 1e-6:
                _d_hat = (1.0 if _nb_lat >= 0.0 else -1.0) * _ty0   # opening axis toward neighbour
                _U = float(args_cli.cluster_gap_center_U)
                _m = float(args_cli.gap_center_margin_m)
                # r_t here is the true horizontal semi-axis, not the conservative
                # nominal radius: this is an aim, not a clearance test, and the
                # margin `m` only biases toward the target if it is measured from
                # the real surface. See _apple_semi_h.
                _r_surf = float(_apple_semi_h(nm))
                _gap_shift = -(_U - _r_surf + _m) * _d_hat        # gc = C_t-(U-r_t+m)*d_hat
                # Tilted-apple loosening: the finger-thread shift over-constrains a strongly
                # tilted grasp (shift + grip tilt + far reach -> reached=False). Scale the shift
                # down with the target tilt magnitude (stem axis vs vertical): factor 1 below
                # GAP_THREAD_TILT_LO, linearly to 0 at GAP_THREAD_TILT_HI. Upright apples
                # unchanged; strongly tilted grasp directly + the compliant stems yield.
                _tgt_tilt_deg = float(np.degrees(np.arccos(
                    max(-1.0, min(1.0, float(_stem_axis_r[2]))))))
                _tilt_factor = max(0.0, min(1.0, 1.0 - (_tgt_tilt_deg - GAP_THREAD_TILT_LO)
                                            / max(1e-6, GAP_THREAD_TILT_HI - GAP_THREAD_TILT_LO)))
                _raw_shift_mm = float(np.max(np.abs(_gap_shift))) * 1000.0
                _gap_shift = _gap_shift * _tilt_factor
                gc = gc + _gap_shift
                _gap_center_active = True
                _scaled_shift_mm = float(np.max(np.abs(_gap_shift))) * 1000.0
                _tilt_note = ("" if _tilt_factor >= 0.999 else
                              f" [tilt={_tgt_tilt_deg:.1f}deg -> gap-shift scaled "
                              f"{_raw_shift_mm:.0f}->{_scaled_shift_mm:.0f}mm]")
                print(f"[EP {ep}] CLUSTER-GAP-CENTER {nm}: near finger -> gap with {_nb_name} "
                      f"(U={_U * 1000:.0f} r_t={_r_surf * 1000:.1f}mm[measured] "
                      f"r_nom={rad * 1000:.0f} m={_m * 1000:.0f}mm) "
                      f"gc_shift={np.round(_gap_shift * 1000, 0)}mm off-target (toward far side)"
                      f"{_tilt_note}")
        # Radial strategy: yaw (j1) toward the base->apple line; approach along that radius.
        yaw_a = float(np.arctan2(gc[1], gc[0]))
        # Shift the grasp and every preceding waypoint together. The fruit centre
        # fc remains the optical target; yaw remains the original approach axis.
        _nbr_obs = [(pr, rr) for n, pr, rr in _apples_sorted(env, scene)
                    if n != nm and n not in _detached_names()
                    and n not in _bucket_names()]
        _m0 = _corridor_margin(_nbr_obs, gc, yaw_a)
        print(f"[EP {ep}] CLEARANCE {nm} margin={_m0 * 1000:.1f}mm "
              f"live_neighbors={len(_nbr_obs)}")
        _clear_side_shift = np.zeros(3)
        _clear_side_off = 0.0
        rad_a = np.array([np.cos(yaw_a), np.sin(yaw_a), 0.0])
        if _grip_tilt_on:
            rad_a = _quat_to_R(_tilt_q) @ rad_a
            rad_a = rad_a / max(float(np.linalg.norm(rad_a)), 1e-9)
        grasp_forward_effective_m = float(args_cli.grasp_forward)
        # Big-apple over-insertion taper (see constants): protect the largest apples from the
        # deep-grasp transport drop while keeping full depth on normal apples.
        if rad > BIG_APPLE_RADIUS and grasp_forward_effective_m > BIG_APPLE_MIN_FORWARD:
            _big_frac = min(1.0, (float(rad) - BIG_APPLE_RADIUS)
                            / max(1e-6, BIG_APPLE_RADIUS_MAX - BIG_APPLE_RADIUS))
            _big_forward = grasp_forward_effective_m - _big_frac * (
                grasp_forward_effective_m - BIG_APPLE_MIN_FORWARD)
            if _big_forward < grasp_forward_effective_m:
                if args_cli.diag:
                    print(f"[EP {ep}] BIG-APPLE {nm}: r={float(rad) * 1000:.0f}mm grasp_forward "
                          f"{grasp_forward_effective_m * 1000:.0f}->{_big_forward * 1000:.0f}mm")
                grasp_forward_effective_m = _big_forward
        # Small-apple over-insertion taper (see constants): mirror of the big-apple guard.
        # A small apple at the full grasp_forward overshoots -> the gripper body plows the
        # cluster and knocks neighbours; taper the forward depth so the grip stops within
        # the small apple. Mutually exclusive with the big-apple branch (a radius cannot be
        # both < SMALL_APPLE_RADIUS and > BIG_APPLE_RADIUS).
        elif rad < SMALL_APPLE_RADIUS and grasp_forward_effective_m > SMALL_APPLE_MIN_FORWARD:
            _small_frac = min(1.0, (SMALL_APPLE_RADIUS - float(rad))
                              / max(1e-6, SMALL_APPLE_RADIUS - SMALL_APPLE_RADIUS_MIN))
            _small_forward = grasp_forward_effective_m - _small_frac * (
                grasp_forward_effective_m - SMALL_APPLE_MIN_FORWARD)
            if _small_forward < grasp_forward_effective_m:
                if args_cli.diag:
                    print(f"[EP {ep}] SMALL-APPLE {nm}: r={float(rad) * 1000:.0f}mm grasp_forward "
                          f"{grasp_forward_effective_m * 1000:.0f}->{_small_forward * 1000:.0f}mm")
                grasp_forward_effective_m = _small_forward
        far_low_shoulder_guard = False
        if (
            bool(args_cli.far_low_shoulder_guard)
            and grasp_height_offset_effective_m > 0.0
            and float(np.hypot(root_r[0], root_r[1])) >= FAR_LOW_SHOULDER_REACH_R
            and abs(float(root_r[1])) >= FAR_LOW_SHOULDER_SIDE_Y
            and float(root_r[2]) <= FAR_LOW_SHOULDER_Z
        ):
            guarded_forward = max(0.0, float(args_cli.far_low_shoulder_forward))
            if guarded_forward < grasp_forward_effective_m:
                far_low_shoulder_guard = True
                if args_cli.diag:
                    print(
                        f"[EP {ep}] SHOULDER-REACH {nm}: far/side/low "
                        f"R={float(np.hypot(root_r[0], root_r[1])):.3f} "
                        f"y={root_r[1]:+.3f} z={root_r[2]:.3f}; "
                        f"grasp_forward {grasp_forward_effective_m * 1000.0:.0f}"
                        f"->{guarded_forward * 1000.0:.0f}mm"
                    )
                grasp_forward_effective_m = guarded_forward
        if _apple_tilt_on:
            _lean_disp = float(np.degrees(np.arctan2(float(_stem_axis_r[1]), max(float(_stem_axis_r[2]), 1e-6))))
            _tiltmag = float(np.degrees(np.arccos(max(-1.0, min(1.0, float(_stem_axis_r[2]))))))
            print(f"[EP {ep}] TILT {nm}: stem_axis_r={np.round(_stem_axis_r,3)} "
                  f"tilt_mag={_tiltmag:.1f}deg lean={_lean_disp:+.1f}deg "
                  f"grip_tilt={_grip_tilt_on}")
        # Geometric grasp constraint: link6 +Z is the radial approach axis.
        # Keep it horizontal instead of relying on ambiguous Euler pitch values.
        _gp_jit_deg = (
            float(jit_rng.uniform(
                -args_cli.approach_pitch_jitter,
                args_cli.approach_pitch_jitter,
            ))
            if args_cli.approach_pitch_jitter > 0.0 else 0.0
        )
        _so_jit = (float(jit_rng.uniform(-args_cli.approach_standoff_jitter, args_cli.approach_standoff_jitter))
                   if args_cli.approach_standoff_jitter > 0.0 else 0.0)
        # Per-pick grip de-stereotyping (--tune grip_tau_jitter / close_steps_jitter /
        # grip_open_jitter). Draws fire only when a knob is on, so a run with them all
        # off stays bit-identical. The tau target is drawn around grip_tau_target and
        # clamped to [grip_hold_tau_min + 0.02, 0.98 * TAU_SAT]: the ceiling wins
        # on conflict, so the target is always physically reachable and the
        # hold-min verification gate stays satisfiable.
        if float(args_cli.grip_tau_jitter) > 0.0:
            _tt = float(args_cli.grip_tau_target) * float(jit_rng.uniform(
                1.0 - float(args_cli.grip_tau_jitter),
                1.0 + float(args_cli.grip_tau_jitter)))
            _tt = max(_tt, float(args_cli.grip_hold_tau_min) + 0.02)
            _pick_grip_jit["tau_target"] = min(_tt, 0.98 * TAU_SAT)
        else:
            _pick_grip_jit["tau_target"] = float(args_cli.grip_tau_target)
        _pick_grip_jit["close"] = (
            max(8, int(round(float(args_cli.close_steps) * float(jit_rng.uniform(
                1.0 - float(args_cli.close_steps_jitter),
                1.0 + float(args_cli.close_steps_jitter))))))
            if float(args_cli.close_steps_jitter) > 0.0 else int(args_cli.close_steps))
        _pick_grip_jit["open"] = (1.0 - float(jit_rng.uniform(0.0, float(args_cli.grip_open_jitter)))
                                  if float(args_cli.grip_open_jitter) > 0.0 else 1.0)
        preferred_grasp_axis_tilt_deg = float(args_cli.grasp_axis_tilt_deg) + _gp_jit_deg
        grasp_axis_tilt_target_deg = preferred_grasp_axis_tilt_deg

        reach_tilt_candidates = [preferred_grasp_axis_tilt_deg]
        reach_tilt_max = max(0.0, float(args_cli.grasp_reach_tilt_max_deg))
        reach_tilt_step = max(0.1, float(args_cli.grasp_reach_tilt_step_deg))
        if reach_tilt_max > 0.0:
            tilt_magnitudes = list(np.arange(
                reach_tilt_step,
                reach_tilt_max + 1e-9,
                reach_tilt_step,
            ))
            if not tilt_magnitudes or tilt_magnitudes[-1] < reach_tilt_max - 1e-6:
                tilt_magnitudes.append(reach_tilt_max)
            for tilt_magnitude in tilt_magnitudes:
                # Positive tilt points the approach axis slightly downward.
                reach_tilt_candidates.extend([
                    preferred_grasp_axis_tilt_deg + float(tilt_magnitude),
                    preferred_grasp_axis_tilt_deg - float(tilt_magnitude),
                ])

        # Cluster gap-thread roll about the APPROACH axis (set by the search below;
        # 0.0 = classic radial grasp). Distinct from --grasp_roll_deg (a world-Z roll
        # on ee_q_base for tug alignment). orientation_for_tilt reads it live so every
        # queued leg (approach->pregrasp->GRASP) uses the same rolled orientation.
        cluster_roll_deg = 0.0
        # Grasp candidates: the chosen (azimuth, elevation, roll) family and its
        # base->fruit yaw. None until a family other than the radial one is adopted
        # below; while None every orientation is the radial level family.
        _family = None
        _family_yaw = 0.0

        def orientation_for_tilt(tilt_deg, with_tilt=True):
            if _family is not None:
                # The family's entry azimuth, its tilt and a roll about the tilted
                # approach axis (cluster_roll_deg carries the family roll), so the
                # approach direction does not depend on the roll.
                from grasp_families import family_quat
                quat = family_quat(_family_yaw, (_family[0], tilt_deg, cluster_roll_deg))
            else:
                quat = _radial_level_quat(yaw_a, tilt_deg, roll_deg=cluster_roll_deg)
            if _grip_tilt_on and with_tilt:
                # tilt the whole grasp frame from vertical onto the stem axis so the
                # gripper pitches into the lean (a j6 roll would only yaw the claw).
                quat = _qmul(_tilt_q, quat)
                quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
            return quat, [quat], float(_rpy(quat)[1])

        def camera_lead(pos):
            """The camera lead at a TCP position; 0 when neither lead knob is on.
            --tune approach_lead_table replaces the analytic model with the calibrated
            table (anchored at approach_lead_grasp_deg at the grasp goal).

            --tune approach_static_lead keeps the lead with --approach_camera_pitch off:
            the tool then holds an up-pitch that depends only on the distance to the
            fruit and decays to approach_lead_grasp_deg at the grasp, instead of tracking
            the fruit's elevation from the moving tip. Same schedule, no servo."""
            if not (bool(args_cli.approach_camera_pitch)
                    or bool(args_cli.approach_static_lead)):
                return 0.0
            if _LEAD_TABLE:
                return _camera_lead_table_deg(pos, gc, grasp, _LEAD_TABLE,
                                              float(args_cli.approach_lead_grasp_deg),
                                              float(args_cli.approach_camera_pitch_max_deg))
            return _camera_lead_pitch_deg(pos, gc, grasp,
                                          float(args_cli.approach_camera_pitch_max_deg))

        def transit_aim_fn(goal_pos, tilt_deg, with_tilt=True):
            """quat_fn(pos) for a TRANSIT leg ending at goal_pos: arm-plane aim + lead.

            Every call site plans its goal with this function evaluated at the goal, so a
            leg re-aimed with it lands on exactly the orientation its goal was planned with
            and the next leg attaches without a wrist step (junction= in the [wrist/arm]
            line under --diag). On the horizontal radial at fruit height that value is
            orientation_for_tilt(tilt_deg - lead(goal_pos), with_tilt); above it (the
            ENTRY_HIGH staging point) it pitches further down to keep the fruit framed.
            Knob off -> one constant orientation for the leg.
            """
            goal_pos = np.asarray(goal_pos, dtype=np.float64)
            if _grip_tilt_on and with_tilt:
                # the tilted grasp frame already carries the stem elevation
                return lambda pos: orientation_for_tilt(tilt_deg - camera_lead(pos),
                                                        with_tilt=with_tilt)[0]
            if not bool(args_cli.approach_camera_pitch):
                if not bool(args_cli.approach_static_lead):
                    return lambda pos: orientation_for_tilt(tilt_deg - camera_lead(pos),
                                                            with_tilt=with_tilt)[0]
                # --tune approach_static_lead: arm-plane yaw, distance-scheduled lead, and
                # no elevation term. Same value at the goal as the constant family, so the
                # junction contract above holds either way.
                return lambda pos: _arm_plane_aim_quat(pos, gc, goal_pos, yaw_a, tilt_deg,
                                                       lead_deg=camera_lead(pos),
                                                       roll_deg=cluster_roll_deg,
                                                       track_elevation=False)
            return lambda pos: _arm_plane_aim_quat(pos, gc, goal_pos, yaw_a, tilt_deg,
                                                   lead_deg=camera_lead(pos),
                                                   roll_deg=cluster_roll_deg)

        def near_aim_fn(tilt_deg, with_tilt=True, lean_ramp=None):
            """quat_fn(pos) for the CLOSE-in radial lines (servo, GRASP): the grasp family
            with the lead decaying to exactly zero at the grasp goal.
            ``lean_ramp`` (--tune approach_lean_whole_line): (start_pos, goal_pos) of a
            straight line whose start was planned level. The grasp-frame lean (_tilt_q)
            is then engaged by the position's fraction along that line -- none at the
            start, all of it at the goal -- instead of being asked for from waypoint 1
            and blended in over the line's first approach_reaim_blend."""
            if lean_ramp is None or not (_grip_tilt_on and with_tilt):
                return lambda pos: orientation_for_tilt(tilt_deg - camera_lead(pos),
                                                        with_tilt=with_tilt)[0]
            _ramp_a = np.asarray(lean_ramp[0], dtype=np.float64)
            _ramp_b = np.asarray(lean_ramp[1], dtype=np.float64)

            def _leaning_aim(pos):
                g = _lean_ramp_fraction(pos, _ramp_a, _ramp_b)
                quat = orientation_for_tilt(tilt_deg - camera_lead(pos), with_tilt=False)[0]
                quat = _qmul(_quat_slerp(np.array([1.0, 0.0, 0.0, 0.0]), _tilt_q, g), quat)
                return quat / max(float(np.linalg.norm(quat)), 1e-12)
            return _leaning_aim

        # Deferred tilt alignment: transit legs (APPROACH_LINE/PREGRASP/ACQUIRE) plan
        # with the level orientation; only GRASP_ALIGN + GRASP use the tilted frame.
        # --neutral_transit makes this a hard guarantee ("rotate at the end") independent of
        # --defer_tilt_align: the gross legs are always level for a tilted apple.
        _transit_with_tilt = not (
            _grip_tilt_on and (bool(args_cli.defer_tilt_align) or bool(args_cli.neutral_transit)))

        def plan_reach_ladder(candidates, try_plan=None, variants=(None,), *, goal=None,
                              tag=None, with_tilt=True, aim_factory=None):
            _wn_ok = (bool(args_cli.wrist_neutral_gross) and _clear_side_off == 0.0
                      and abs(cluster_roll_deg) < 1e-9)
            # A rolled GRASP family: soft wrist-neutral first, so cuRobo seeds its
            # trajectory on the least-twisted branch of the rolled goal (at a straight wrist
            # j4 and j6 are collinear and a plain plan may split the roll as it likes, which
            # the same-branch test then refuses), then the plain pass.
            _wn_passes = (["soft", False] if (_family is not None and abs(cluster_roll_deg) > 1e-9)
                          else _wn_pass_list(_wn_ok, _clear_side_off, cluster_roll_deg))
            for _wn_pass in _wn_passes:
                for variant in variants:
                    for candidate_tilt in candidates:
                        if try_plan is None:
                            quat = orientation_for_tilt(candidate_tilt, with_tilt=with_tilt)[0]
                            kwargs = {"step": args_cli.linear_approach_step_rad, "wrist_neutral": _wn_pass}
                            if aim_factory is not None:
                                kwargs["aim"] = aim_factory(candidate_tilt)
                            trajectory, payload = plan(goal, [quat], tag, **kwargs), None
                        else:
                            trajectory, payload = try_plan(variant, candidate_tilt, _wn_pass)
                        if trajectory is not None:
                            return trajectory, float(candidate_tilt), _wn_pass, variant, payload
            return None, None, None, None, None

        def adopt_reach_tilt(selected_tilt, label=None):
            nonlocal grasp_axis_tilt_target_deg, grasp_quat, cand_a, gp_target
            if (selected_tilt is not None
                    and abs(selected_tilt - grasp_axis_tilt_target_deg) > 1e-6):
                grasp_axis_tilt_target_deg = selected_tilt
                grasp_quat, cand_a, gp_target = orientation_for_tilt(grasp_axis_tilt_target_deg)
                if label is not None:
                    print(f"[EP {ep}] {nm} reach fallback at {label}: "
                          f"axis_tilt={grasp_axis_tilt_target_deg:+.1f}deg")

        grasp_quat, cand_a, gp_target = orientation_for_tilt(
            grasp_axis_tilt_target_deg
        )
        grasp = gc + grasp_forward_effective_m * rad_a
        if args_cli.clear_side_approach and not _gap_center_active:
            # Test at the actual insertion depth: a margin measured at gc alone
            # can turn negative when grasp_forward moves the palm into a neighbour.
            grasp, _clear_side_shift, _m0, _ms = _clear_side_grasp(
                _nbr_obs, grasp, yaw_a, _apple_semi_h(nm),
                float(args_cli.clear_side_margin_m))
            gc = gc + _clear_side_shift
            _clear_side_off = float(np.sign(_clear_side_shift @ np.array(
                [-np.sin(yaw_a), np.cos(yaw_a), 0.0])))
            if _clear_side_off:
                print(f"[EP {ep}] CLEAR-SIDE {nm}: final corridor margin "
                      f"{_m0 * 1000:.1f}mm -> {_ms * 1000:.1f}mm via "
                      f"{_clear_side_off * np.linalg.norm(_clear_side_shift) * 1000:+.1f}mm "
                      "through grasp")

        # Visual cluster gap-thread roll (learnable). A clustered upper neighbor (found by
        # the cluster-shoulder guard) sits in the finger's tangential sweep; the radial
        # grasp rams it and the arm ducks ~30mm low. Roll the open gripper about the
        # approach axis by a fixed magnitude so a finger threads the gap on the neighbor
        # side (the intended "one finger between the apples" placement). Learnable = the roll is a
        # function of a visible signal only: trigger = the neighbor is visible in the wrist
        # cam; magnitude = fixed --cluster_gap_thread_roll_deg; sign = the neighbor's bearing
        # in the wrist image (image-u = -tangential, FK-verified -> roll = -sign(dx)). No
        # hidden mm-margin / _corridor_margin. Applied only on the GRASP leg; the GRASP plan
        # loop's roll=0 (GRASP_UNROLL) fallback handles an infeasible rolled grasp.
        if args_cli.cluster_gap_thread_roll and _cluster_thread_neighbor is not None:
            _nb_pr, _nb_rad, _nb_name = _cluster_thread_neighbor
            _ty = np.array([-np.sin(yaw_a), np.cos(yaw_a), 0.0])
            _side3d = 1.0 if float((_nb_pr - gc) @ _ty) >= 0.0 else -1.0   # +tangential side
            _meta = _wrist_visibility_bboxes(env, args_cli.wrist_retarget_camera, scene.segmentation_index)
            _dx = _dy = None
            _sign = _side3d
            _src = "geom_side"
            try:
                _kt = int(nm.split("_")[-1]) - 1
                _kn = int(_nb_name.split("_")[-1]) - 1
                if (0 <= _kt < len(_meta) and 0 <= _kn < len(_meta)
                        and float(_meta[_kt][0]) >= 0.5 and float(_meta[_kn][0]) >= 0.5):
                    _dx = (0.5 * (float(_meta[_kn][1]) + float(_meta[_kn][3]))
                           - 0.5 * (float(_meta[_kt][1]) + float(_meta[_kt][3])))
                    _dy = (0.5 * (float(_meta[_kn][2]) + float(_meta[_kn][4]))
                           - 0.5 * (float(_meta[_kt][2]) + float(_meta[_kt][4])))
                    if abs(_dx) > 1e-4:
                        _sign = -1.0 if _dx > 0.0 else 1.0   # image-u = -tangential
                        _src = "wrist_bbox"
            except Exception:
                pass
            # Collector correctness net: the visible sign must match the true neighbor
            # side (image-u=-tangential is FK-verified, so they agree); on any mismatch
            # trust the geometry so a demo is never rolled the wrong way.
            if _src == "wrist_bbox" and (_sign > 0.0) != (_side3d > 0.0):
                print(f"[EP {ep}] CLUSTER-THREAD {nm}: wrist sign {_sign:+.0f} != geom "
                      f"{_side3d:+.0f} (dx={_dx:+.3f}) -> using geom side")
                _sign = _side3d
                _src = "geom_side(wrist_mismatch)"
            cluster_roll_deg = float(_sign) * float(args_cli.cluster_gap_thread_roll_deg)
            grasp_quat, cand_a, gp_target = orientation_for_tilt(
                grasp_axis_tilt_target_deg
            )
            _bear = "n/a" if _dx is None else f"dx={_dx:+.3f} dy={_dy:+.3f}"
            print(f"[EP {ep}] CLUSTER-THREAD {nm}: roll={cluster_roll_deg:+.0f}deg "
                  f"sign_src={_src} wrist_bearing[{_bear}] "
                  f"threading {upper_neighbor_guard}")
        # gc already carries the clear-side shift. Applying it again here would
        # create a second lateral leg; dropping it at grasp would hit the neighbour.
        pregrasp = gc - (float(args_cli.standoff) + _so_jit) * rad_a
        if float(args_cli.linear_approach_distance) > 0.0:
            align_distance = max(
                float(args_cli.linear_approach_distance),
                float(args_cli.standoff) + _so_jit,
            )
            approach_align = gc - align_distance * rad_a
        else:
            approach_align = pregrasp.copy()
        _final_margin = _corridor_margin(_nbr_obs, grasp, yaw_a)
        _radial_final_margin = _corridor_margin(_nbr_obs, grasp - _clear_side_shift, yaw_a)
        print(f"[EP {ep}] CLEARANCE-FINAL {nm} radial={_radial_final_margin * 1000:.1f}mm "
              f"planned={_final_margin * 1000:.1f}mm "
              f"shift={np.linalg.norm(_clear_side_shift) * 1000:.1f}mm")
        # Recovery demos (--pregrasp_miscenter_m): offset pregrasp/align laterally (perp to the
        # approach axis) so the apple is off-centre in the wrist cam and the final grasp leg must
        # re-center. grasp/gc stay true -> grasp success preserved, only the path is imperfect.
        if float(args_cli.pregrasp_miscenter_m) > 0.0 and jit_rng.random() < float(args_cli.pregrasp_miscenter_frac):
            _up = np.array([0.0, 0.0, 1.0])
            _perp1 = np.cross(rad_a, _up)
            if float(np.linalg.norm(_perp1)) < 1e-6:
                _perp1 = np.array([1.0, 0.0, 0.0])
            _perp1 = _perp1 / (float(np.linalg.norm(_perp1)) + 1e-9)
            _perp2 = np.cross(rad_a, _perp1)
            _perp2 = _perp2 / (float(np.linalg.norm(_perp2)) + 1e-9)
            _ang = float(jit_rng.uniform(0.0, 2.0 * np.pi))
            _mag = float(jit_rng.uniform(0.5, 1.0)) * float(args_cli.pregrasp_miscenter_m)
            _mc = _mag * (np.cos(_ang) * _perp1 + np.sin(_ang) * _perp2)
            pregrasp = pregrasp + _mc
            approach_align = approach_align + _mc
            print(f"[EP {ep}] MIS-CENTER pregrasp +{np.round(_mc, 3)} (|{_mag * 1000:.0f}mm|) "
                  f"-> grasp leg must re-center")
        apple_z0 = float(_apple_world(env, nm)[2])
        # FLUSH-SERVO anchor (lands the grasp flush): the apple position
        # + approach radial the GRASP goal was built on, so the post-sync flush
        # correction can measure fruit drift since planning + radial-depth deficit.
        _flush_plan_root = np.asarray(root_r, dtype=np.float64).copy()
        _flush_rad_dir = np.array([np.cos(yaw_a), np.sin(yaw_a), 0.0])
        if scene.grasp is not None:
            # GRASP family (opt-in). The grasp aims at the fruit's native body centre;
            # the root + radius estimate above is not used to aim. The candidates
            # (azimuth, elevation, roll[, depth]) come from the preparation, level first;
            # the first one that plans is taken while planning, before the arm moves toward
            # this fruit. A candidate must plan its gross leg to the pregrasp (as
            # APPROACH_LINE1 does), its final line (straight first, as --tune
            # grasp_straight_line, then cuRobo) and a rung of the down+back tug. The probe
            # legs are popped again, so a rejected candidate leaves nothing queued and
            # nothing in the dataset. No candidate -> grasp_family_unreachable, the episode
            # ends before any motion toward this fruit. This is a safety net: the targets were
            # admitted in preparation, so it firing means a preparation error.
            from grasp_families import (collector_grasp_forward, choose_family, family_direction,
                                        family_quat, orientation)
            _fam_validator = scene.line_validator

            def _probe_tug_side(f_root):
                """TUG-side-avoid below, for a candidate's reference (the default tug path)."""
                if not bool(args_cli.tug_side_avoid_always):
                    return np.zeros(2)
                _nd, _nv, _pressed = None, None, False
                for _o in RED_APPLE_NAMES:
                    if (_o == nm or _o not in env.unwrapped.scene.keys()
                            or _o in _detached_names() or _o in _bucket_names()):
                        continue
                    _opw = _fruit_reference_world(env, _o, scene)
                    if np.any(np.abs(_opw) > HIDDEN_THRESHOLD):
                        continue
                    _opr = _w2r(env, _opw)
                    _v2 = np.array([float(_opr[0] - f_root[0]), float(_opr[1] - f_root[1])])
                    _d2 = float(np.hypot(_v2[0], _v2[1]))
                    if _d2 < 0.09 and (_nd is None or _d2 < _nd):
                        _nd, _nv = _d2, _v2
                        _pressed = (float(np.linalg.norm(np.asarray(f_root) - _opr))
                                    < _apple_semi_h(nm) + _apple_semi_h(_o))
                if _nv is None or _nd <= 1e-6:
                    return np.zeros(2)
                return float(args_cli.tug_side_avoid_m) * (1.6 if _pressed else 1.0) * _nv / _nd

            _probe_cand = [None]   # the candidate being probed (the scene's tug rung is keyed by it)

            def _probe_tug(f_grasp, f_dir, f_quat, q_grasp, f_root):
                """Can the TUG below plan from this grasp? End states of its rungs, deepest
                first, over its pitch candidates: IK, planner gap >= 0 (cuRobo refuses a goal
                in collision) and the wrist excursion cap. Only the down+back pull: pulling
                straight back out along the entry slides the fruit out of the finger tips
                (detach_failed)."""
                _h = np.array([f_dir[0], f_dir[1], 0.0], dtype=np.float64)
                _h = _h / max(float(np.linalg.norm(_h)), 1e-9)
                _side0 = _probe_tug_side(f_root)
                _yaw_f = float(np.arctan2(_h[1], _h[0]))
                _quats = _pitch_candidates(f_quat, _yaw_f, pitches_deg=(0, -5, 5, -10, 10, -15, 15, -20, 20))
                _cap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
                _screened = (scene.grasp.tug_rung(env, nm, _probe_cand[0])
                             if scene.grasp.tug_rung is not None and _probe_cand[0] is not None else None)
                for _depth in ((float(_screened[0]),) if _screened is not None
                               else (float(args_cli.max_tug), 0.09, 0.06, 0.04)):
                    _back = _depth * float(np.tan(np.radians(min(float(args_cli.tug_back_deg), 45.0))))
                    _side = _side0
                    _comb = float(np.linalg.norm(_back * _h[:2] + _side))
                    if float(np.degrees(np.arctan2(_comb, _depth))) > 45.0:
                        _scale = _depth / max(_comb, 1e-9)
                        _back, _side = _back * _scale, _side * _scale
                    _goal = np.asarray(f_grasp, dtype=np.float64) - np.array([0.0, 0.0, _depth])
                    _goal[:2] -= _side
                    _goal = _goal - _back * _h
                    if _screened is not None:
                        # The checked rung only (never a deeper one), first as the
                        # path the TUG will execute; should that not hold from this grasp, the
                        # stock end-state test of the same rung below (the TUG then plans it
                        # with cuRobo and refuses a plan that drags instead of pulling).
                        _qs = _pitch_candidates(f_quat, _yaw_f, pitches_deg=(float(_screened[1]),))[0]
                        _tl, _why = _tug_line(q_grasp, _goal, _qs, qmin6_np, qmax6_np,
                                              f"{nm}:tug_probe", cap=_cap, validator=scene.line_validator)
                        if _tl is not None:
                            return float(_depth)
                        print(f"[TUG-SCREEN probe] {nm} {tuple(_probe_cand[0])} rung "
                              f"{_depth:.3f} pitch {float(_screened[1]):+.0f}: {_why} -> stock test "
                              f"of the same rung", flush=True)
                    for _q in _quats:
                        _qt, _ = _ik_pose(_goal, _q, q_grasp, qmin6_np, qmax6_np)
                        if _qt is None:
                            continue
                        if _fam_validator is not None and _fam_validator.minimum(_qt)[0] < 0.0:
                            continue
                        if _cap > 0.0 and max(abs(float(_qt[3]) - float(q_grasp[3])),
                                              abs(float(_qt[5]) - float(q_grasp[5]))) > _cap:
                            continue
                        return float(_depth)
                return None

            def _probe_family(f_pre, f_grasp, f_dir, quat_for, tilts, side, roll, f_root):
                """(pregrasp tilt, grasp tilt, deepest tug rung) or (None, the leg that failed)."""
                _mark = len(pending_legs)
                try:
                    _passes = (["soft", False] if abs(roll) > 1e-9 else
                               _wn_pass_list(bool(args_cli.wrist_neutral_gross) and side == 0.0, side, roll))
                    _tj, _t_pre = None, None
                    for _wn in _passes:
                        for _t in tilts:
                            _tj = plan(f_pre, [quat_for(_t)], "APPROACH_LINE_PROBE",
                                       step=args_cli.linear_approach_step_rad, wrist_neutral=_wn)
                            if _tj is not None:
                                _t_pre = float(_t)
                                break
                        if _tj is not None:
                            break
                    if _tj is None:
                        return None, "pregrasp"
                    pending_legs.append({"traj": np.asarray(_tj, dtype=np.float64),
                                         "tag": "FAMILY_PROBE"})
                    _line, _t_g = None, _t_pre
                    if bool(args_cli.grasp_straight_line):
                        _start = _pin_fk(q_queue())[0]
                        _len = (float(np.linalg.norm(np.asarray(f_grasp) - np.asarray(_start)))
                                if _start is not None else 0.08)
                        _line = _straight_ik_line(
                            f_grasp, quat_for(_t_pre), int(np.clip(round(_len / 0.008), 4, 24)),
                            np.zeros(3), q_queue(), qmin6_np, qmax6_np, tag=f"{nm}:grasp_probe",
                            wrist_neutral=(bool(args_cli.wrist_neutral_gross) and abs(roll) < 1e-9),
                            twist_max=max(0.6, float(args_cli.straight_ik_twist_max)), validator=scene.line_validator)
                    if _line is None:
                        for _wn in _passes:
                            for _t in [_t_pre] + [x for x in tilts if abs(x - _t_pre) > 1e-6]:
                                _line = plan(f_grasp, [quat_for(_t)], "GRASP_PROBE",
                                             step=args_cli.linear_approach_step_rad, wrist_neutral=_wn)
                                if _line is not None:
                                    _t_g = float(_t)
                                    break
                            if _line is not None:
                                break
                    if _line is None:
                        return None, "grasp"
                    _rung = _probe_tug(f_grasp, f_dir, quat_for(_t_g), np.asarray(_line[-1]), f_root)
                    if _rung is None:
                        return None, "tug"
                    return (_t_pre, _t_g, _rung), None
                finally:
                    del pending_legs[_mark:]

            if scene.grasp.centre is None:
                raise RuntimeError("grasp candidates aim at the fruit centre: the scene gives none")
            if (bool(args_cli.approach_single_arc) or bool(args_cli.straight_line_approach)
                    or bool(args_cli.approach_camera_pitch) or _grip_tilt_on
                    or getattr(args_cli, 'single_arc_calibration_data', None) is not None):
                raise RuntimeError("grasp candidates support only the profile approach (no single "
                                   "arc, straight approach, camera pitch, corridor or "
                                   "apple-tilt grip)")
            _nat_fc = _w2r(env, np.asarray(scene.grasp.centre(env, nm), dtype=np.float64))
            _nat_ref = _nat_fc - np.array([0.0, 0.0, float(_apple_pivot_to_centre(nm))])
            _nat_gc = _nat_fc + grasp_height_offset_effective_m * _stem_axis_r
            _nat_yaw = float(np.arctan2(_nat_gc[1], _nat_gc[0]))
            # A candidate without a depth takes the collector's own forward rule
            # (collector_grasp_forward) on the native reference: the value above was taken on
            # the collector's reference, and for a strongly rotated fruit the two can fall
            # on either side of the far/side/low guard.
            _nat_forward = collector_grasp_forward(
                rad, _nat_ref, grasp_height_offset_effective_m,
                forward=float(args_cli.grasp_forward),
                far_low_guard=bool(args_cli.far_low_shoulder_guard),
                far_low_forward=float(args_cli.far_low_shoulder_forward),
                big=(BIG_APPLE_RADIUS, BIG_APPLE_RADIUS_MAX, BIG_APPLE_MIN_FORWARD),
                small=(SMALL_APPLE_RADIUS, SMALL_APPLE_RADIUS_MIN, SMALL_APPLE_MIN_FORWARD),
                far_low=(FAR_LOW_SHOULDER_REACH_R, FAR_LOW_SHOULDER_SIDE_Y, FAR_LOW_SHOULDER_Z))

            def _candidate_depth(cand):
                return float(cand[3]) if len(tuple(cand)) > 3 else _nat_forward

            def _probe_candidate(cand):
                _probe_cand[0] = tuple(cand)
                fam = orientation(cand)
                f_dir = family_direction(_nat_yaw, fam)
                return _probe_family(
                    _nat_gc - (float(args_cli.standoff) + _so_jit) * f_dir,
                    _nat_gc + _candidate_depth(cand) * f_dir, f_dir,
                    lambda t: family_quat(_nat_yaw, (fam[0], t, fam[2])), [fam[1]],
                    float(np.sign(fam[0])), fam[2], _nat_ref)

            _fam, _fam_res, _fam_tried = choose_family(scene.grasp.families(env, nm), _probe_candidate)
            _fam_choice = None if _fam is None else (_fam, _fam_res)
            if _fam_choice is None:
                abort_reason = "grasp_family_unreachable"
                clear_pending()
                print(f"[EP {ep}] {nm} {abort_reason} tried={_fam_tried} -> end episode")
                prev_ep_steps = ep_steps
                break
            _cand, (_t_pre, _t_g, _fam_rung) = _fam_choice
            # Adopt the family: every later leg, gate and the tug read these, and
            # _fruit_reference_world(nm) now answers with the native body for this pick.
            _FAMILY_NATIVE_REF.add(nm)
            _family = orientation(_cand)
            _family_yaw = _nat_yaw
            root_r = _nat_ref.copy()
            fc = _nat_fc.copy()
            gc = _nat_gc.copy()
            yaw_a = _nat_yaw + float(np.radians(_family[0]))
            rad_a = family_direction(_nat_yaw, _family)
            grasp_forward_effective_m = _candidate_depth(_cand)
            grasp = gc + grasp_forward_effective_m * rad_a
            pregrasp = gc - (float(args_cli.standoff) + _so_jit) * rad_a
            approach_align = (gc - max(float(args_cli.linear_approach_distance),
                                       float(args_cli.standoff) + _so_jit) * rad_a
                              if float(args_cli.linear_approach_distance) > 0.0
                              else pregrasp.copy())
            cluster_roll_deg = float(_family[2])
            _clear_side_off = float(np.sign(_family[0]))
            _clear_side_shift = np.zeros(3)
            _gap_center_active = False
            preferred_grasp_axis_tilt_deg = float(_family[1])
            grasp_axis_tilt_target_deg = float(_family[1])
            reach_tilt_candidates = [float(_family[1])]
            grasp_quat, cand_a, gp_target = orientation_for_tilt(grasp_axis_tilt_target_deg)
            _flush_plan_root = np.asarray(root_r, dtype=np.float64).copy()
            _flush_rad_dir = np.asarray(rad_a, dtype=np.float64).copy()
            print(f"[EP {ep}] GRASP-FAMILY {nm}: az=%+.0f el=%+.0f roll=%+.0f" % _family
                  + f" depth={grasp_forward_effective_m * 1000:.0f}mm "
                  f"tilt pregrasp/grasp={_t_pre:+.0f}/{_t_g:+.0f} tug_rung={_fam_rung} tried={_fam_tried}")
        print(f"[EP {ep}] apple={nm} root={np.round(root_r,3)} r={rad:.4f} "
              f"yaw={np.degrees(yaw_a):+.0f}deg align={np.round(approach_align,3)} "
              f"pregrasp={np.round(pregrasp,3)} axis_tilt="
              f"{grasp_axis_tilt_target_deg:+.1f}deg "
              f"grasp_h=center+{grasp_height_offset_effective_m * 1000.0:.1f}mm "
              f"grasp_forward={grasp_forward_effective_m * 1000.0:.0f}mm "
              f"upper_guard={upper_neighbor_guard} ee_pitch={gp_target:.3f}rad")

        # Touching-pair lower-first reachability probe. The sort put this lower knock-
        # victim ahead of its touching upper neighbour (:touch-center) on the assumption it can
        # be grasped from below first. Verify non-mutatingly: plan (cuRobo, collision-aware) a
        # grasp to its centre-grasp pose over a spread of pitches. If none reach it (the upper
        # apple blocks even the centre grasp), the lower is not reachable-first -> defer it (the
        # re-sort treats the upper as hard -> picks the reachable upper first; the lower then
        # falls on the upper's tug -> keep_partial). The probe is skipped once already
        # deferred (only-apple fallback commits); defers expire on the next detach.
        if (args_cli.reachability_gate_lower
                and isinstance(upper_neighbor_guard, str)
                and upper_neighbor_guard.endswith(":touch-center")
                and nm not in _PROBE_DEFERRED):
            _probe_quats = _pitch_candidates(grasp_quat, yaw_a,
                                             pitches_deg=(0, -15, 15, -30, 30, -45, 45))
            if plan(grasp, _probe_quats, "REACH_PROBE") is None:
                _PROBE_DEFERRED.add(nm)
                print(f"[EP {ep}] {nm} touch-lower REACH_PROBE failed -> defer lower-first, "
                      f"front-first fallback (pick upper; lower -> keep_partial)")
                continue

        _arc_used = False
        _arc_attempt = None
        _arc_result = None
        _corridor_mode = getattr(args_cli, 'single_arc_calibration_data', None) is not None
        if _corridor_mode:
            # Build the complete staged approach below before replacing it.
            # A preceding pick's deferred return is outside the reference.
            _corridor_first_leg = len(pending_legs)
            _corridor_prefix = [id(leg) for leg in pending_legs]
            _corridor_seed = q_queue().copy()
            _corridor_frame = ep_steps
        if bool(args_cli.approach_single_arc) and not _corridor_mode:
            # Plan a reference branch only. Its TCP positions will never be
            # executed: _single_arc_approach solves the quintic + radial
            # geometry in one pass, including the camera re-aim.
            _arc_result = None
            _arc_reason = "no reachable reference"
            _arc_seed = q_queue()
            _arc_tilt = grasp_axis_tilt_target_deg
            # The framing constraint is re-evaluated here, on the gc/rad of the current
            # grasp: after a retarget this block is re-run with the new fruit, so the
            # verdict is never the one of the abandoned fruit.
            _arc_framing = {}
            for _tilt in [grasp_axis_tilt_target_deg] + [
                    t for t in reach_tilt_candidates
                    if abs(t - grasp_axis_tilt_target_deg) > 1e-6]:
                _ref = plan(grasp, [orientation_for_tilt(_tilt)[0]],
                            "APPROACH_ARC_REFERENCE", wrist_neutral="soft")
                if _ref is not None:
                    _arc_tilt = float(_tilt)
                    _arc_framing = {}
                    _arc_result, _arc_reason = _single_arc_approach(
                        np.vstack([_arc_seed, _ref]), grasp, rad_a,
                        transit_aim_fn(grasp, _arc_tilt), qmin6_np, qmax6_np,
                        tag=nm, wrist_neutral=(bool(args_cli.wrist_neutral_gross)
                                              and abs(cluster_roll_deg) < 1e-9),
                        fruit=gc, fruit_radius=rad, framing=_arc_framing,
                        fruit_centre=fc, camera=scene.ego_camera)
                    if _arc_result is not None:
                        break
                    if _arc_reason.startswith(("constrained_ik_limit", "constrained_ik_worker_error")):
                        break
                    # Keep the ordinary reach-tilt ladder: a reachable GRASP
                    # does not imply a reachable, camera-aimed E further back.
                    # The optional entry precheck can exclude the whole family;
                    # unresolved entries still run the full lift ladder.
                    # Keep every reference request in order: skipping/reusing a
                    # stateful cuRobo solve can change later reference branches.
                    print(f"[EP {ep}] [SINGLE-ARC tilt retry] {nm}: "
                          f"tilt={_arc_tilt:+.1f} {_arc_reason}")
            _arc_attempt = {
                "target": nm, "frame": int(ep_steps),
                "dataset_frame": int(recorder.current_frame),
                "grasp": grasp.tolist(), "reason": _arc_reason,
                "ik_budget_exhausted": _arc_reason.startswith("constrained_ik_limit"),
                "mode": ("single_arc" if _arc_result is not None else
                         "fallback" if args_cli.single_arc_fallback else "rejected"),
                "arrival_corrections": [],
                "framing": dict(_arc_framing) if _arc_framing else None,
                # the height the optical judge projects: the centre, not the grasp point
                "fruit_z": float(fc[2]),
                "grasp_point_z": float(gc[2]),
            }
            if _arc_framing:
                _pick_framing[nm] = dict(_arc_framing)
                _FRAMING_TALLY["picks"] += 1
                if not _arc_framing.get("satisfied", False):
                    _FRAMING_TALLY["unsatisfiable"] += 1
                    print(f"[EP {ep}] [FRAMING unsatisfiable] {nm} z={fc[2]:.3f} "
                          f"never_left={_arc_framing.get('never_left')} "
                          f"grow={_arc_framing.get('grow_frac')}", flush=True)
            arc_attempts.append(_arc_attempt)
            if _arc_result is None and bool(args_cli.single_arc_fallback):
                # Planning has queued nothing and changed no grasp state. Preserve the
                # prior pick's deferred return: q_queue() anchored the probe at its end.
                # Clearing it would replan directly from the basket, skipping home and
                # the return's bucket-watch hooks and carryover frame accounting.
                print(f"[EP {ep}] [SINGLE-ARC fallback] {nm}: {_arc_reason} "
                      f"-> staged approach for this pick")
            elif _arc_result is None:
                abort_reason = "single_arc_unreachable"
                clear_pending()
                print(f"[EP {ep}] [SINGLE-ARC reject] {nm}: {_arc_reason}")
                prev_ep_steps = ep_steps
                break
        if bool(args_cli.approach_single_arc) and _arc_result is not None:
            grasp_axis_tilt_target_deg = _arc_tilt
            grasp_quat, cand_a, gp_target = orientation_for_tilt(_arc_tilt)
            _grasp_aim = transit_aim_fn(grasp, _arc_tilt)
            _arc_path, _entry_i = _arc_result
            # No skip_lead here: dropping near-home samples cuts the very curve
            # being tested. The two labels share E and a single timing law.
            # brake_to: --tune approach_brake_profile takes its per-point ceiling from
            # the tip's distance to the grasp on these legs too (min with the arc's own
            # tip-speed law when single_arc_tip_cap is on); inert when the knob is off.
            # Same joint-space ceiling the planned approach legs carry: without it
            # the arc is retimed at the section's full speed and only the Cartesian
            # cruise limits it, so the tip runs faster than the planned path over the
            # stretch where both are far from the fruit.
            queue_leg(_arc_path[:_entry_i + 1], _transit_grip(), "APPROACH_SINGLE_ARC",
                      single_arc=True, brake_to=grasp,
                      speed_scale=float(args_cli.final_approach_speed_scale),
                      retarget_current=(nm if args_cli.retarget_gross else None),
                      retarget_forbidden=retarget_forbidden, audit_target=nm)
            queue_leg(_arc_path[_entry_i:], GRIP_OPEN, "GRASP", single_arc=True,
                      brake_to=grasp,
                      speed_scale=float(args_cli.final_approach_speed_scale),
                      retarget_current=nm, retarget_forbidden=retarget_forbidden,
                      audit_target=nm)
            print(f"[EP {ep}] [SINGLE-ARC] {nm}: {_arc_reason}")
            _arc_used = True
        if not _arc_used:
            # --- PHASE 6/14 - ENTRY PLANNING - radial entry, pre-approach, fallbacks ---
            # Visual-servo offset for the straight approach: a perpendicular (off-radial) offset,
            # random direction per pick, decaying to 0 at the standoff -> the apple starts a little
            # off-centre and converges over the approach. Reuses the pregrasp_miscenter perp basis.
            _servo_mc = np.zeros(3, dtype=np.float64)
            if args_cli.straight_line_approach and float(args_cli.approach_servo_offset_m) > 0.0:
                _sp1 = np.cross(rad_a, np.array([0.0, 0.0, 1.0]))
                if float(np.linalg.norm(_sp1)) < 1e-6:
                    _sp1 = np.array([1.0, 0.0, 0.0])
                _sp1 = _sp1 / (float(np.linalg.norm(_sp1)) + 1e-9)
                _sp2 = np.cross(rad_a, _sp1); _sp2 = _sp2 / (float(np.linalg.norm(_sp2)) + 1e-9)
                _sang = float(jit_rng.uniform(0.0, 2.0 * np.pi))
                _servo_mc = float(args_cli.approach_servo_offset_m) * (
                    np.cos(_sang) * _sp1 + np.sin(_sang) * _sp2)
            _entry_used = False
            _entry_aim_quat = None

            def _radial_entry_two_stage(target_gc, target_rad_a, standoff_m, tag="ENTRY"):
                """'Descend behind, then slide' gross-entry planner for --radial_entry
                (--entry_descend_behind gates the two-stage split). Plans a closer,
                height-matched ENTRY waypoint (standoff_m back along the horizontal radial
                from target_gc, z clamped to target_gc's own height, never the neighbour's),
                reached via an ENTRY_HIGH staging point behind the fruit wall at a comfortable
                height (--entry_high_z) and then a straight vertical descend (constant aim
                orientation) onto ENTRY, so the final stretch is always a level slide, never a
                dive. Goal orientation = the aim quat: tool +Z stays on the radial (apple
                centred in the wrist view) via orientation_for_tilt(with_tilt=False), the
                level variant; the apple-lean grasp tilt is SLERPed in by the caller across the
                straight ENTRY->PREGRASP line (start_quat_wxyz) instead of baked in from frame 0.
                Returns (used: bool, aim_quat or None). On success the reached tilt is locked
                into grasp_axis_tilt_target_deg/grasp_quat (closure), like the
                PRE_APPROACH/ENTRY ladders, and the leg(s) are already queued (skip_lead=True,
                same retarget/audit hooks as every other gross leg). On total failure nothing
                is left queued (any speculative ENTRY_HIGH leg is popped back off)."""
                nonlocal grasp_axis_tilt_target_deg, grasp_quat, cand_a, gp_target
                _en_pos = target_gc - float(standoff_m) * target_rad_a
                _en_pos[2] = float(target_gc[2])   # clamp: same height as the grasp -> no dive

                def _ladder(target_pos):
                    # Same wrist-neutral gate + ladder as PRE_APPROACH (reuse plan() as-is). The aim uses
                    # the level grasp-family quaternion. The -90 grasp roll maps the grasp frame to j6~=0
                    # (wrist neutral); without it j6~=+90 at the entry, and the ENTRY->PREGRASP slerp then
                    # fights the wrist-neutral null-space bias + the |j4|+|j6|<0.6 hard-reject in
                    # _straight_ik_line, so every line falls back to cuRobo. Only the apple-lean tilt is
                    # rotated late (with_tilt=False here, slerped in by the caller); the roll is already
                    # neutral. --approach_camera_pitch: the goal itself carries the camera lead (_q is the
                    # aim evaluated at the goal, so the re-aimed path lands on the orientation the goal was
                    # planned with and the next leg attaches without a step); knob off -> one constant quat.
                    def _entry_attempt(_variant, _ct, _wn_pass):
                        _aim_fn = transit_aim_fn(target_pos, _ct, with_tilt=False)
                        _q = _aim_fn(target_pos)
                        return (plan(target_pos, [_q], tag,
                                     step=args_cli.linear_approach_step_rad,
                                     wrist_neutral=_wn_pass, aim=_aim_fn, fruit=gc,
                                     aim_fallback=orientation_for_tilt(
                                         _ct, with_tilt=False)[0]), _q)

                    _tj, _tilt, _wn, _, _q = plan_reach_ladder(
                        reach_tilt_candidates, _entry_attempt)
                    return _tj, _q, _tilt, _wn

                _target = _en_pos
                if bool(args_cli.entry_descend_behind):
                    _high = _en_pos.copy()
                    _high[2] = max(float(_en_pos[2]), float(args_cli.entry_high_z))
                    _target = _high
                _tj, _q, _tilt, _wn = _ladder(_target)
                if _tj is None:
                    return False, None
                adopt_reach_tilt(_tilt)
                queue_leg(_tj, _transit_grip(), tag, skip_lead=True,
                          retarget_current=(nm if args_cli.retarget_gross else None), retarget_forbidden=retarget_forbidden, audit_target=nm,
                          brake_to=grasp)
                _gap = float(_target[2] - _en_pos[2])
                if _gap > 0.03:
                    # Stage B: straight vertical descend at constant orientation (the same aim
                    # quat Stage A reached); falls back to a cuRobo plan, and if that also fails
                    # the whole leg collapses to the single-stage plan straight to ENTRY.
                    _wn_line = bool(args_cli.wrist_neutral_gross) and abs(cluster_roll_deg) < 1e-9
                    _n = max(1, int(round(_gap / 0.012)))
                    # The descend ends at ENTRY, not at the staging point, so its goal
                    # orientation is the aim at ENTRY -- with --approach_camera_pitch that is a
                    # different (smaller) lead than the staging point's, and the wrist rotates
                    # into it along the descend instead of stepping at the junction.
                    _aim_en = transit_aim_fn(_en_pos, _tilt, with_tilt=False)
                    _q_en = _aim_en(_en_pos) if bool(args_cli.approach_camera_pitch) else _q
                    _de_tj = _straight_ik_line(
                        _en_pos, _q_en, _n, np.zeros(3, dtype=np.float64),
                        q_queue(), qmin6_np, qmax6_np, tag=nm, wrist_neutral=_wn_line,
                        quat_fn=(_aim_en if bool(args_cli.approach_camera_pitch) else None),
                        blend_frac=float(args_cli.approach_reaim_blend), validator=scene.line_validator)
                    _de_src = "straight"
                    if _de_tj is None:
                        _de_src = "curobo"
                        _de_tj = plan(_en_pos, [_q_en], "ENTRY_DESCEND",
                                      step=args_cli.linear_approach_step_rad, wrist_neutral=_wn,
                                      aim=_aim_en, fruit=gc)
                    if _de_tj is not None:
                        _q = _q_en   # what the arm actually reaches at ENTRY -> the slerp start
                        queue_leg(_de_tj, _transit_grip(), "ENTRY_DESCEND", skip_lead=True,
                                  retarget_current=(nm if args_cli.retarget_gross else None), retarget_forbidden=retarget_forbidden,
                                  audit_target=nm, brake_to=grasp)
                        print(f"[EP {ep}] RADIAL-ENTRY {nm}: descend BEHIND {_gap * 100:.0f}cm "
                              f"({_n} wps, {_de_src}) z={_target[2]:.2f}->{_en_pos[2]:.2f}")
                    else:
                        print(f"[EP {ep}] [RADIAL-ENTRY] fallback: descend unplannable ({nm}) "
                              f"-> single-stage ENTRY")
                        pending_legs.pop()   # undo the queued ENTRY_HIGH leg; nothing executed yet
                        _tj, _q, _tilt, _wn = _ladder(_en_pos)
                        if _tj is None:
                            return False, None
                        adopt_reach_tilt(_tilt)
                        queue_leg(_tj, _transit_grip(), tag, skip_lead=True,
                                  retarget_current=(nm if args_cli.retarget_gross else None), retarget_forbidden=retarget_forbidden,
                                  audit_target=nm, brake_to=grasp)
                print(f"[EP {ep}] RADIAL-ENTRY {nm}: cuRobo gross motion to "
                      f"{float(standoff_m) * 100:.0f}cm radial entry "
                      f"(z-matched to grasp, AIM orientation -- grasp roll deferred) -> "
                      f"straight servo to grasp")
                return True, _q
            # --- radial ENTRY waypoint (--radial_entry) --------------------------------
            # Radial entry keeps the target in the wrist view and defers grasp rotation
            # until the close approach. It is mutually exclusive with PRE_APPROACH:
            # _entry_used disables that block on success, while an entry-plan failure
            # falls back to PRE_APPROACH.
            if (args_cli.straight_line_approach
                    and not _entry_used and bool(args_cli.radial_entry)):
                _entry_used, _entry_aim_quat = _radial_entry_two_stage(
                    gc, rad_a, float(args_cli.radial_entry_standoff))
                if not _entry_used:
                    print(f"[EP {ep}] [RADIAL-ENTRY] fallback: entry unplannable ({nm}) -> PRE_APPROACH")
            # PRE-APPROACH (gross motion, then servo). For a single apple the straight IK line from the
            # folded home to the standoff crosses the near-full-extension singularity -> per-waypoint
            # IK branch-jumps -> cuRobo fallback (the wrist stays aimed at leaves until late). So cuRobo
            # does the gross motion to a PRE-APPROACH pose --pre_approach_distance back along the grasp
            # axis (further than --standoff), oriented at the apple (constant grasp_quat); the long
            # straight servo then runs pre-approach -> standoff, a short same-branch move IK handles,
            # with the wrist aimed at the apple from the pre-approach onward (apple in FOV early, then
            # converging). Skipped when --radial_entry's ENTRY leg above already ran (_entry_used);
            # otherwise this is the PRE_APPROACH path, and the fallback when ENTRY failed.
            if (args_cli.straight_line_approach
                    and float(args_cli.pre_approach_distance) > 0.0
                    and not _entry_used):
                _pa_full = float(args_cli.pre_approach_distance)
                # Reach fallback: a low apple can have an infeasible full-standoff pre-approach while the
                # fruit itself remains reachable. Retry with progressively shorter standoffs so cuRobo
                # still does an aimed gross motion (apple in FOV early, no oscillation) before falling back
                # to the from-current straight line. The first fraction (1.0) uses the full standoff.
                # Two ladder passes when --wrist_neutral_gross: pass 1 requires a wrist-neutral plan at
                # every rung (the server fails rungs whose level pose only admits a twisted wrist, e.g. j5
                # railing at high+close standoffs -> the ladder advances to a shorter/tilted rung that is
                # neutral-reachable); pass 2 uses the soft-neutral bias without the hard twist gate so
                # wrist-constrained picks remain reachable. The ladder is skipped for deliberately
                # off-radial (clear-side) or rolled (gap-thread) approaches: aiming the tool off the arm
                # plane needs a twisted wrist, and that twist is consistent through the grasp.
                # The far PRE_APPROACH standoff is not laterally shifted: it sits ~25cm back (nowhere near
                # the neighbor), and shifting it off the radial at that folded/close reach amplifies into a
                # large wrist twist. Only the near-apple pregrasp/approach carry _clear_side_shift.
                # --approach_camera_pitch: the goal carries the lead that puts the fruit on the optical
                # axis, and the same function re-aims the whole cuRobo path waypoint by waypoint
                # (otherwise the fruit enters the frame only late in this leg).
                def _pre_approach_attempt(_pa_frac, _ct, _wn_pass):
                    _pre_app = gc - (_pa_full * _pa_frac) * rad_a
                    _pa_aim = transit_aim_fn(
                        _pre_app, _ct, with_tilt=_transit_with_tilt)
                    _pa_q = _pa_aim(_pre_app)
                    return (plan(_pre_app, [_pa_q], "PRE_APPROACH",
                                 step=args_cli.linear_approach_step_rad,
                                 wrist_neutral=_wn_pass, aim=_pa_aim, fruit=gc,
                                 aim_fallback=orientation_for_tilt(
                                     _ct, with_tilt=_transit_with_tilt)[0]), None)

                _pa_tj, _pa_tilt, _pa_neutral_used, _pa_frac, _ = plan_reach_ladder(
                    reach_tilt_candidates, _pre_approach_attempt,
                    variants=(1.0, 0.75, 0.55, 0.4))
                if _pa_tj is not None:
                    _pa_dist_used = _pa_full * _pa_frac
                    # Lock the reached tilt so the straight servo uses the same orientation the
                    # gross motion ended at (continuous wrist orientation pre-approach->servo->grasp).
                    adopt_reach_tilt(_pa_tilt)
                    queue_leg(_pa_tj, _transit_grip(), "PRE_APPROACH", skip_lead=True,
                              retarget_current=(nm if args_cli.retarget_gross else None), retarget_forbidden=retarget_forbidden,
                              audit_target=nm, brake_to=grasp)
                    print(f"[EP {ep}] PRE-APPROACH {nm}: cuRobo gross motion to "
                          f"{_pa_dist_used * 100:.0f}cm standoff (wrist "
                          f"aimed at apple){' [SHORTENED reach-fallback]' if _pa_dist_used < _pa_full - 1e-6 else ''}"
                          f"{' [wrist-neutral hard]' if _pa_neutral_used is True else ' [wrist-neutral soft]' if _pa_neutral_used == 'soft' else ''}"
                          f" -> long straight servo to grasp")
                else:
                    print(f"[EP {ep}] PRE-APPROACH {nm}: unreachable (tried down to "
                          f"{_pa_full * 0.4 * 100:.0f}cm) -> straight from current pose")
            # --- PHASE 7/14 - VISUAL APPROACH - centering, straight-line IK, pregrasp, GRASP_ALIGN, GRASP ---
            # --acquire_center, closed-loop variant: fuse the ego-camera centering into the straight
            # final approach below instead of separate stop-and-square ACQUIRE segments between
            # PREGRASP and GRASP. Flush the buffered gross legs so the arm is at the pre-approach
            # standoff (where a human picker also pauses to look), measure the apple's lateral offset
            # in the wrist camera there, and hand the correction to the straight line's decaying
            # perpendicular servo term (_straight_ik_line's servo_mc): the reach starts on the
            # visually-centred ray and converges onto the planned grasp in one velocity-continuous
            # spline. Gated on --acquire_center (off in autocollector): with the flag off nothing in
            # this block runs and _acq_delta/_acq_consumed keep their inert defaults.
            _acq_delta = None      # measured ego correction (robot frame); None = no usable fix
            _acq_vec = None        # the correction after the neutral cap; None = dropped
            _acq_consumed = False  # True once the correction actually rode the straight line
            if args_cli.acquire_center and args_cli.straight_line_approach:
                sec = flush_section()
                section_carryover += int(sec["carryover_steps"])
                if sec["guard_tag"] is not None:
                    abort_reason = _basket_wrist_collision_reason(motion_guard)
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    break
                if sec["retarget_to"] is not None:
                    if not apply_retarget(sec["retarget_to"], "PRE_SERVO"):
                        break
                    continue
                _acq_delta = _ego_center_delta_r(
                    env, nm, camera=args_cli.wrist_retarget_camera,
                    gain=args_cli.acquire_center_gain,
                    max_shift=args_cli.acquire_center_max_shift,
                    score_min=args_cli.wrist_retarget_score_min)
                if _acq_delta is not None:
                    # Keep _straight_ik_line's perpendicular-offset contract (and the
                    # twist-gate reasoning built on it): drop the along-approach component
                    # -- it would only shift depth, which the line's lerp already owns.
                    _acq_delta = _acq_delta - float(_acq_delta @ rad_a) * rad_a
                    if float(np.linalg.norm(_acq_delta)) < 1e-4:
                        _acq_delta = None
            approach_start, approach_start_quat = _section_start_pose()
            _n_wps = int(args_cli.approach_line_waypoints)
            approach_fractions = np.linspace(
                1.0 / max(1, _n_wps),
                1.0,
                max(1, _n_wps),
            )
            approach_points = [
                approach_start + frac * (approach_align - approach_start)
                for frac in approach_fractions
            ]
            # Straight-line visual-servo approach (IK per waypoint): the wrist is aimed at the
            # apple (constant grasp orientation) from frame 0 -> the apple is small + centred early
            # and grows straight in; the decaying servo offset makes it start slightly off-centre
            # and converge. This replaces cuRobo's free-space arc (collision-safe: no obstacles).
            # On any IK failure -> fall through to the cuRobo APPROACH_LINE loop (the fallback).
            if int(args_cli.pregrasp_dwell_frames) > 0:
                # A brief pause in front of the apple: hold at the standoff,
                # gripper opening through the hold (rate-limited ramp) -> the open->close
                # gap lands on the real median and the pause gives the policy still,
                # centred frames at the decision point.
                _dw = max(4, int(args_cli.pregrasp_dwell_frames)
                          + int(jit_rng.integers(-4, 5)))
                queue_leg(np.repeat(q_queue()[None, :], _dw, axis=0), GRIP_OPEN,
                          "PREGRASP_DWELL", skip_lead=True, audit_target=nm)
                if args_cli.diag:
                    print(f"[EP {ep}] {nm} PREGRASP_DWELL {_dw}f (opens during the hold)")
            _approach_done = False
            if args_cli.straight_line_approach:
                # Keep the wrist centred so the per-waypoint IK can't gradually drift onto the
                # twisted j4/j6 branch as the arm extends along the straight servo. Applies to
                # on-radial and lateral clear-side picks: both keep the tool on the true radial
                # (clear-side is a small lateral position offset, not an azimuth swing, so it
                # needs no wrist twist). Only a rolled (gap-thread) approach genuinely needs the
                # twist and stays plain.
                _wn_line = (bool(args_cli.wrist_neutral_gross) and abs(cluster_roll_deg) < 1e-9)
                _n_line = max(int(args_cli.approach_servo_corrections), int(_n_wps))
                # Straight + neutral inter-pick transition: on a strict on-radial neutral pick the
                # decaying perpendicular servo offset forces a wrist twist near full extension (no
                # null space for a 6-DOF full-pose IK) -> the neutral line hard-rejects on |j4|+|j6|
                # and falls back to the curved cuRobo arc. Drop the offset there so the line is
                # dead-straight and neutral (tw~0), and relax the twist gate for headroom. Clear-side
                # and gap-thread keep the offset + the tight 0.6 gate (they need a wrist offset).
                _on_radial_neutral = (bool(args_cli.wrist_neutral_gross)
                                      and _clear_side_off == 0.0 and abs(cluster_roll_deg) < 1e-9)
                _servo_line = (np.zeros(3, dtype=np.float64) if _on_radial_neutral else _servo_mc)
                _twist_max_line = (max(0.6, float(args_cli.straight_ik_twist_max))
                                   if _on_radial_neutral else 0.6)
                if args_cli.acquire_center and _acq_delta is not None:
                    # Closed loop: the ego-measured correction replaces the synthetic random offset (which
                    # only fakes convergence when there is nothing to measure). Sign: _ego_center_delta_r is
                    # the TCP shift that centres the apple, and servo_mc displaces the early path by
                    # (1-f)*servo_mc, so +delta puts the start of the reach on the visually-centred ray; the
                    # term decays while the lerp lands on the planned grasp.
                    # Torsion gate: on a strict on-radial neutral pick any perpendicular offset twists the
                    # wrist near full extension (why _servo_line is zeroed above), so the correction is capped
                    # to --acquire_center_neutral_cap_m there and the relaxed _twist_max_line gate stays in
                    # charge. If even the capped offset twists past it, the hard-reject -> cuRobo-arc fallback
                    # is accepted (a curved approach that succeeds beats an unplannable line), and the ACQUIRE
                    # backstop at pregrasp still does the centering. cap=0 means "no in-line correction on
                    # strict neutral picks" (the straight line is kept and the ACQUIRE backstop centers at
                    # pregrasp), not "uncapped".
                    _acq_vec = _acq_delta
                    _acq_nrm = float(np.linalg.norm(_acq_delta))
                    if _on_radial_neutral:
                        _acq_cap = max(0.0, float(args_cli.acquire_center_neutral_cap_m))
                        if _acq_nrm > _acq_cap:
                            _acq_vec = (_acq_vec * (_acq_cap / _acq_nrm)
                                        if _acq_cap > 0.0 else None)
                    print(f"[EP {ep}] [ACQ] {nm} ego-delta={_acq_nrm * 1000:.1f}mm "
                          f"neutral={_on_radial_neutral} "
                          f"applied={0.0 if _acq_vec is None else float(np.linalg.norm(_acq_vec)) * 1000:.1f}mm")
                    if _acq_vec is not None:
                        _servo_line = _acq_vec
                # --tune approach_lean_whole_line: the line starts level (ENTRY / PRE_APPROACH
                # planned with_tilt=False) and its aim is the tilted grasp family, so without
                # this the lean is a start mismatch blended in over the line's first
                # approach_reaim_blend fraction.
                # With it the lean is engaged by position, none at the start, all at the goal.
                _lean_ramp = None
                if (bool(getattr(args_cli, "approach_lean_whole_line", False)) and _grip_tilt_on
                        and bool(args_cli.approach_camera_pitch)
                        and (_entry_used or not _transit_with_tilt)):
                    _lr_start = _pin_fk(q_queue())[0]
                    if _lr_start is not None:
                        _lean_ramp = (np.asarray(_lr_start, dtype=np.float64),
                                      np.asarray(approach_align, dtype=np.float64))
                _appr_tj = _straight_ik_line(
                    approach_align, grasp_quat, _n_line, _servo_line,
                    q_queue(), qmin6_np, qmax6_np, tag=nm, wrist_neutral=_wn_line,
                    twist_max=_twist_max_line,
                    # --radial_entry: rotate gradually across this leg (ENTRY's aim quat ->
                    # grasp_quat) instead of snapping to the grasp roll at waypoint 1/16.
                    start_quat_wxyz=(_entry_aim_quat if _entry_used else None),
                    # --approach_camera_pitch: the lead decays along the line (small at the
                    # standoff this leg ends on, 0 at the grasp goal beyond it), so the
                    # fruit stays centred instead of sliding up out of frame as the arm closes.
                    # Supersedes the start_quat slerp above: it blends from the orientation the
                    # arm actually has, which is what that slerp was approximating.
                    quat_fn=(near_aim_fn(grasp_axis_tilt_target_deg, lean_ramp=_lean_ramp)
                             if bool(args_cli.approach_camera_pitch) else None),
                    blend_frac=float(args_cli.approach_reaim_blend), validator=scene.line_validator)
                if _appr_tj is not None:
                    queue_leg(_appr_tj, GRIP_OPEN, "APPROACH_STRAIGHT", skip_lead=True,
                              retarget_current=nm, retarget_forbidden=retarget_forbidden,
                              audit_target=nm,
                              speed_scale=float(args_cli.final_approach_speed_scale),
                              brake_to=grasp)
                    _approach_done = True
                    _acq_consumed = (args_cli.acquire_center and _acq_delta is not None
                                     and _acq_vec is not None)
                    print(f"[EP {ep}] [APPROACH straight] {nm} "
                          f"servo={np.round(_servo_line * 1000, 0)}mm n={_n_line}"
                          f"{' [ego-servo]' if _acq_consumed else ''}"
                          f"{' [on-radial: dead-straight neutral]' if _on_radial_neutral and not _acq_consumed else ''}")
                else:
                    print(f"[EP {ep}] [APPROACH curobo-fallback] {nm}")
            for line_i, (line_fraction, line_goal) in enumerate(
                zip(approach_fractions, approach_points),
                start=1,
            ):
                if _approach_done:
                    break            # straight-line approach already queued -> skip the cuRobo arc
                line_tag = f"APPROACH_LINE{line_i}"
                # Follow a Cartesian line while rotating gradually toward the level,
                # radial grasp orientation. Applying the final orientation at LINE1
                # can make low apples IK-infeasible when starting close to home.
                # Wrist-neutral two-pass ladder (same gate as PRE_APPROACH):
                # pass 1 forces the minimal-|j4|+|j6| goal branch so the approach does not
                # inherit or carry a counter-rotated wrist; pass 2 uses the soft-neutral bias
                # without the hard twist gate. Neutral gating is skipped for
                # clear-side / gap-thread picks, which need the twist by geometry.
                # --approach_camera_pitch: aim the last line waypoint (the only one at
                # the default --linear_approach_distance=0) at the fruit and re-aim the
                # cuRobo path with it. Intermediate waypoints keep the deliberate partial
                # slerp.
                def _approach_line_attempt(_variant, candidate_tilt, _wn_pass):
                    candidate_quat = orientation_for_tilt(
                        candidate_tilt, with_tilt=_transit_with_tilt)[0]
                    line_quats = [
                        _quat_slerp(approach_start_quat, candidate_quat, line_fraction)
                    ]
                    _ln_aim = None
                    if (line_fraction >= 0.999
                            and bool(args_cli.approach_camera_pitch)):
                        _ln_aim = transit_aim_fn(
                            line_goal, candidate_tilt, with_tilt=_transit_with_tilt)
                        line_quats = [_ln_aim(line_goal)]
                    return (plan(
                        line_goal, line_quats, line_tag,
                        step=args_cli.linear_approach_step_rad,
                        wrist_neutral=_wn_pass, aim=_ln_aim,
                        aim_fallback=(candidate_quat if _ln_aim is not None else None),
                        # --gaze_transport replaces only the last line, the one the GRASP
                        # line follows; intermediate lines keep the cuRobo plan.
                        gaze_next=(np.asarray(grasp[:3], dtype=np.float64)
                                   if line_fraction >= 0.999 else None),
                    ), None)

                tj, selected_tilt, _, _, _ = plan_reach_ladder(
                    reach_tilt_candidates, _approach_line_attempt)
                if tj is None:
                    abort_reason = f"{line_tag.lower()}_unreachable"
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    prev_ep_steps = ep_steps
                    break
                adopt_reach_tilt(selected_tilt, line_tag)
                # SECTION A: buffer the approach leg; it is retimed + executed as part
                # of the continuous home->...->GRASP spline at the CLOSE stop below.
                queue_leg(
                    tj,
                    GRIP_OPEN,
                    line_tag,
                    skip_lead=(line_i == 1),
                    retarget_current=nm,
                    retarget_forbidden=retarget_forbidden,
                    audit_target=nm,
                    speed_scale=float(args_cli.final_approach_speed_scale),
                    brake_to=grasp,
                )
            if abort_reason:
                clear_pending()
                break
            # With the default --linear_approach_distance=0, APPROACH_LINE1
            # already ends at PREGRASP. Avoid planning/executing the same pose
            # twice: it creates a visible stop/re-acceleration without adding
            # useful supervision.
            if float(np.linalg.norm(pregrasp - approach_align)) > 1e-4:
                tj, selected_tilt, _, _, _ = plan_reach_ladder(
                    reach_tilt_candidates, goal=pregrasp, tag="PREGRASP",
                    with_tilt=_transit_with_tilt)
                if tj is None:
                    abort_reason = "pregrasp_unreachable"
                    clear_pending()
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode"); prev_ep_steps = ep_steps; break
                adopt_reach_tilt(selected_tilt, "PREGRASP")
                queue_leg(
                    tj,
                    GRIP_OPEN,
                    "PREGRASP",
                    retarget_current=nm,
                    retarget_forbidden=retarget_forbidden,
                    audit_target=nm,
                    speed_scale=float(args_cli.final_approach_speed_scale),
                    brake_to=grasp,
                )
            if (args_cli.acquire_center and not _acq_consumed) or args_cli.acquire_hold_steps > 0:
                # Visual acquire / hold needs the arm physically at pregrasp: flush the
                # buffered approach section now and handle any retarget/guard it raised.
                # Skipped when the ego correction already rode the straight approach
                # (_acq_consumed) and no hold is requested, so approach -> GRASP stays
                # one velocity-continuous spline.
                sec = flush_section()
                section_carryover += int(sec["carryover_steps"])
                if sec["guard_tag"] is not None:
                    abort_reason = _basket_wrist_collision_reason(motion_guard)
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    break
                if sec["retarget_to"] is not None:
                    if not apply_retarget(sec["retarget_to"], "PRE_ACQUIRE"):
                        break
                    continue
            if args_cli.acquire_center and not _acq_consumed:
                # Backstop centering with a fresh measurement at pregrasp:
                # runs only when the fused straight-line servo could not carry the correction
                # -- nothing measurable at the standoff, straight IK fell back to the cuRobo
                # arc, or --no-straight_line_approach.
                for _acq_i in range(max(0, int(args_cli.acquire_center_iters))):
                    _acq_goal = _ego_center_goal_r(
                        env, nm, camera=args_cli.wrist_retarget_camera,
                        gain=args_cli.acquire_center_gain,
                        max_shift=args_cli.acquire_center_max_shift,
                        score_min=args_cli.wrist_retarget_score_min)
                    if _acq_goal is None:
                        break
                    tj_acq = plan(
                        _acq_goal,
                        orientation_for_tilt(
                            grasp_axis_tilt_target_deg, with_tilt=_transit_with_tilt)[1],
                        f"ACQUIRE{_acq_i}")
                    if tj_acq is None:
                        break
                    _, _, retarget_to = exec_seg(tj_acq, GRIP_OPEN, f"ACQUIRE{_acq_i}", fast=True,
                                                  end_settle_override=0, retarget_current=nm,
                                                  retarget_forbidden=retarget_forbidden, audit_target=nm)
                    if retarget_to is not None:
                        apply_retarget(retarget_to, "ACQUIRE")
                        break
                if forced_target is not None:
                    continue
                if abort_reason:
                    break
            if args_cli.acquire_hold_steps > 0:
                _, _, retarget_to = exec_seg(np.repeat(anchor_arm()[None, :], args_cli.acquire_hold_steps, axis=0),
                                              GRIP_OPEN, "ACQUIRE_HOLD", fast=True, end_settle_override=0,
                                              retarget_current=nm, retarget_forbidden=retarget_forbidden,
                                              audit_target=nm)
                if retarget_to is not None:
                    if not apply_retarget(retarget_to, "ACQUIRE_HOLD"):
                        break
                    continue

            # --- GRASP_ALIGN (deferred tilt alignment) ---------------------------------
            # The transit above ran with the level wrist; only now, parked at the pregrasp
            # standoff (the apple fills the wrist cam), rotate in place onto the tilted
            # grasp frame. The GRASP leg below then plans with the same grasp_quat from an
            # aligned start = pure translation, so contact geometry is unchanged. Skipped
            # for upright apples (_tilt_q angle < grasp_align_min_deg): zero added frames.
            _tilt_align_deg = float(np.degrees(
                2.0 * np.arccos(np.clip(abs(float(_tilt_q[0])), -1.0, 1.0))))
            if (_grip_tilt_on and (bool(args_cli.defer_tilt_align) or bool(args_cli.neutral_transit))
                    and _tilt_align_deg >= float(args_cli.grasp_align_min_deg)):
                # GRASP_ALIGN is a genuine wrist-rotation pause (tilted apples only) ->
                # it ends SECTION A's approach spline. Flush the buffered approach now,
                # capturing any retarget/guard, then rotate in place. Upright apples
                # skip this whole block so their approach flows into GRASP as one spline.
                sec = flush_section()
                section_carryover += int(sec["carryover_steps"])
                if sec["guard_tag"] is not None:
                    abort_reason = _basket_wrist_collision_reason(motion_guard)
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    break
                if sec["retarget_to"] is not None:
                    if not apply_retarget(sec["retarget_to"], "PRE_GRASP_ALIGN"):
                        break
                    continue
                # Rotate about the planner-frame TCP of the command anchor -> a pure-
                # rotation goal for cuRobo (no translation by construction). Falls back
                # to the Isaac ee_frame TCP (same 0.13503 link6 +Z offset both sides).
                _align_pos = None
                try:
                    _fk_a = cli.fk(anchor_arm())
                    _fk_m = str(cli.ready.get("jmode", "identity"))
                    if _fk_a.get("ok") and _fk_m in _fk_a:
                        _align_pos = np.asarray(_fk_a[_fk_m]["pos"], dtype=np.float64)
                except Exception:
                    _align_pos = None
                if _align_pos is None:
                    _align_pos = _ee_r(env)[0]
                tj_align = plan(
                    _align_pos,
                    [grasp_quat],
                    "GRASP_ALIGN",
                    step=args_cli.linear_approach_step_rad,
                )
                if tj_align is None:
                    # Fall back to applying the level-to-tilted rotation during the
                    # final GRASP leg.
                    print(f"[EP {ep}] {nm} GRASP_ALIGN plan failed "
                          f"(rot {_tilt_align_deg:.1f}deg) -> fold rotation into GRASP leg")
                else:
                    print(f"[EP {ep}] {nm} GRASP_ALIGN rotate-in-place "
                          f"{_tilt_align_deg:.1f}deg at standoff")
                    exec_seg(
                        tj_align,
                        GRIP_OPEN,
                        "GRASP_ALIGN",   # contains 'GRASP', no 'PRE' -> phase code 3
                        fast=False,
                        skip_lead=True,
                        end_settle_override=0,
                        retime_at_cap=True,   # immediate leg -> cuRobo time-dilates it; retime at the cap
                        audit_target=nm,
                    )

            # Keep the last approach inside the same fixed-pitch radial corridor.
            grasp_tilt_candidates = [grasp_axis_tilt_target_deg] + [
                candidate_tilt
                for candidate_tilt in reach_tilt_candidates
                if abs(candidate_tilt - grasp_axis_tilt_target_deg) > 1e-6
            ]
            # Wrist-neutral two-pass ladder (same gate as the approach legs): keep the final
            # grasp on the minimal-|j4|+|j6| branch instead of a counter-rotated wrist, unless
            # the pick is deliberately off-radial (clear-side) or rolled (gap-thread).
            tj = None
            selected_tilt = None
            # --approach_camera_pitch: the lead decays to exactly zero at the grasp goal (which
            # sits grasp_forward past the centre), so this leg ends on the ordinary grasp
            # orientation and nothing downstream sees a different frame.
            _grasp_aim = (near_aim_fn(grasp_axis_tilt_target_deg)
                          if bool(args_cli.approach_camera_pitch) else None)
            if bool(args_cli.grasp_straight_line):
                # --tune grasp_straight_line: continue APPROACH_STRAIGHT instead of handing the
                # last ~8cm back to cuRobo. The cuRobo leg is planned from rest at the standoff
                # and bulges out of the radial corridor, producing a second acceleration parabola
                # on top of the first. A straight radial line at the same orientation family cannot.
                # Any IK failure (far apples near full reach) falls through to the ladder below.
                _gs_goal = np.asarray(grasp[:3], dtype=np.float64)
                _gs_start = _pin_fk(q_queue())[0]
                _gs_len = (float(np.linalg.norm(_gs_goal - np.asarray(_gs_start)))
                           if _gs_start is not None else 0.08)
                _gs_n = int(np.clip(round(_gs_len / 0.008), 4, 24))
                _gs_wn = (bool(args_cli.wrist_neutral_gross) and abs(cluster_roll_deg) < 1e-9)
                tj = _straight_ik_line(
                    _gs_goal, orientation_for_tilt(grasp_axis_tilt_target_deg)[0], _gs_n,
                    np.zeros(3, dtype=np.float64), q_queue(), qmin6_np, qmax6_np,
                    tag=f"{nm}:grasp", wrist_neutral=_gs_wn,
                    twist_max=max(0.6, float(args_cli.straight_ik_twist_max)),
                    quat_fn=_grasp_aim, blend_frac=float(args_cli.approach_reaim_blend), validator=scene.line_validator)
                if tj is not None:
                    selected_tilt = float(grasp_axis_tilt_target_deg)
                    print(f"[EP {ep}] [GRASP straight] {nm} {_gs_len * 100:.1f}cm "
                          f"n={_gs_n} (radial line, no cuRobo restart)")
                else:
                    print(f"[EP {ep}] [GRASP curobo-fallback] {nm}")
            if tj is None:
                tj, selected_tilt, _, _, _ = plan_reach_ladder(
                    grasp_tilt_candidates, goal=grasp, tag="GRASP",
                    aim_factory=lambda tilt: (
                        near_aim_fn(tilt) if bool(args_cli.approach_camera_pitch) else None))
            if tj is None and abs(cluster_roll_deg) > 1e-6 and _family is None:
                # cuRobo could not plan the gap-thread rolled grasp (even relaxed): fall
                # back to the unrolled grasp. Contact and detach gates still reject
                # an unsafe result.
                print(f"[EP {ep}] {nm} gap-thread roll={cluster_roll_deg:+.0f}deg unplannable "
                      f"-> roll=0 fallback")
                cluster_roll_deg = 0.0
                grasp_quat, cand_a, gp_target = orientation_for_tilt(
                    grasp_axis_tilt_target_deg
                )
                # roll is now 0 -> the un-rolled grasp is a classic radial grasp again, so
                # re-evaluate the gate: it is wrist-neutral-eligible unless clear-side is active.
                tj, selected_tilt, _, _, _ = plan_reach_ladder(
                    grasp_tilt_candidates, goal=grasp, tag="GRASP_UNROLL")
            if tj is None:
                abort_reason = "grasp_unreachable"
                clear_pending()
                print(f"[EP {ep}] {nm} {abort_reason} -> end episode"); prev_ep_steps = ep_steps; break
            adopt_reach_tilt(selected_tilt, "GRASP")
            queue_leg(
                tj,
                GRIP_OPEN,
                "GRASP",
                skip_lead=True,
                retarget_current=nm,
                retarget_forbidden=retarget_forbidden,
                audit_target=nm,
                speed_scale=float(args_cli.final_approach_speed_scale),
                brake_to=grasp,
            )
        if _corridor_mode:
            # These are the legs the staged planner actually queued, including its GRASP
            # straight line, for this seed, grasp point and reached tilt. No extra cuRobo
            # probe and no interpolation from nominal home stands in for them.
            if (ep_steps != _corridor_frame
                    or [id(leg) for leg in pending_legs[:_corridor_first_leg]] != _corridor_prefix
                    or len(pending_legs) <= _corridor_first_leg):
                abort_reason = 'corridor_reference_executed_or_missing'
                clear_pending()
                break
            _optical_ref = np.vstack([_corridor_seed] + [
                leg['traj'] for leg in pending_legs[_corridor_first_leg:]])
            _arc_framing = {}
            _arc_result, _arc_reason = _single_arc_approach(
                _optical_ref, grasp, rad_a, transit_aim_fn(grasp, grasp_axis_tilt_target_deg),
                qmin6_np, qmax6_np, tag=nm,
                wrist_neutral=(bool(args_cli.wrist_neutral_gross) and abs(cluster_roll_deg) < 1e-9),
                fruit=gc, fruit_centre=fc, fruit_radius=rad, framing=_arc_framing,
                camera=scene.ego_camera)
            _arc_attempt = dict(target=nm, frame=int(ep_steps), dataset_frame=int(recorder.current_frame),
                                grasp=grasp.tolist(), reason=_arc_reason,
                                mode='single_arc' if _arc_result is not None else 'rejected',
                                arrival_corrections=[], framing=_arc_framing,
                                reference_joint_path=_optical_ref.tolist(),
                                fruit_z=float(fc[2]), grasp_point_z=float(gc[2]))
            arc_attempts.append(_arc_attempt)
            _pick_framing[nm] = _arc_framing
            _FRAMING_TALLY['picks'] += 1
            if _arc_result is None:
                _FRAMING_TALLY['unsatisfiable'] += 1
                abort_reason = 'single_arc_corridor_infeasible'
                clear_pending()
                print(f'[EP {ep}] [CORRIDOR reject] {nm}: {_arc_reason}')
                prev_ep_steps = ep_steps
                break
            del pending_legs[_corridor_first_leg:]
            _arc_path, _entry_i = _arc_result
            queue_leg(_arc_path[:_entry_i + 1], _transit_grip(), 'APPROACH_SINGLE_ARC',
                      single_arc=True, brake_to=grasp,
                      speed_scale=float(args_cli.final_approach_speed_scale),
                      retarget_current=(nm if args_cli.retarget_gross else None),
                      retarget_forbidden=retarget_forbidden, audit_target=nm)
            queue_leg(_arc_path[_entry_i:], GRIP_OPEN, 'GRASP', single_arc=True,
                      brake_to=grasp, speed_scale=float(args_cli.final_approach_speed_scale),
                      retarget_current=nm, retarget_forbidden=retarget_forbidden, audit_target=nm)
            _arc_used = True
            print(f'[EP {ep}] [CORRIDOR] {nm}: {_arc_reason}')

        # --- PHASE 8/14 - SECTION A EXECUTION - retimed replay, FK / orientation / arrival checks, flush-servo ---
        # SECTION A stop: the gripper CLOSE at the apple is a genuine zero-velocity
        # event -> flush the whole [prev-return ->] approach -> pregrasp -> GRASP
        # buffer as one velocity-continuous spline. A carried-over return belongs to
        # the previous pick's step budget (re-attributed at result).
        sec = flush_section()
        _section_speed["scale"] = 1.0     # CLOSE/TUG/transport at normal section speed
        section_carryover += int(sec["carryover_steps"])
        if sec["guard_tag"] is not None:
            abort_reason = _basket_wrist_collision_reason(motion_guard)
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
            break
        if sec["retarget_to"] is not None:
            if not apply_retarget(sec["retarget_to"], "SECTION"):
                break
            continue
        sync_steps, sync_error = sync_to_cmd(GRIP_OPEN, "GRASP_SYNC")
        # Use the URDF/link6 convention shared by cuRobo and PiperFK, which is
        # also the convention used to convert the teleoperated dataset to EE
        # pose. Isaac's USD link6 body frame has a different orientation: its
        # FrameTransformer pitch can be near zero for the same joint pose.
        grasp_fk = cli.fk(read_arm())
        grasp_fk_mode = str(cli.ready.get("jmode", "identity"))
        if not grasp_fk.get("ok") or grasp_fk_mode not in grasp_fk:
            abort_reason = f"grasp_fk_failed status={grasp_fk.get('status')}"
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
            prev_ep_steps = ep_steps
            break
        realized_grasp_pitch = float(_rpy(grasp_fk[grasp_fk_mode]["quat"])[1])
        # Sign: commanded positive tilt points the approach
        # axis downward (orientation_for_tilt), so its world-Z component is
        # negative -- the arcsin must be negated to measure in the commanded
        # convention. Un-negated, the sign inverts and the exact gate rejects
        # every non-zero commanded tilt.
        realized_grasp_axis_tilt_deg = float(-np.degrees(np.arcsin(np.clip(
            _quat_to_R(grasp_fk[grasp_fk_mode]["quat"])[2, 2],
            -1.0,
            1.0,
        ))))
        isaac_grasp_pitch = float(_rpy(_ee_r(env)[1])[1])
        if _apple_tilt_on:
            # Diagnostic: does the achieved gripper vertical follow the apple lean?
            # link6 convention: local +X = "down" axis, so claw-up = -(+X). Compare it to
            # the apple stem axis (re-read now, the compliant D6 stem may have shifted).
            _gq = grasp_fk[grasp_fk_mode]["quat"]
            _down_w = _quat_to_R(_gq) @ np.array([1.0, 0.0, 0.0])
            _down_w = _down_w / max(float(np.linalg.norm(_down_w)), 1e-9)
            _grip_tiltmag = float(np.degrees(np.arccos(max(-1.0, min(1.0, -float(_down_w[2]))))))
            _grip_lean = float(np.degrees(np.arctan2(float(_down_w[1]), max(-float(_down_w[2]), 1e-6))))
            try:
                _aqw2 = env.unwrapped.scene[nm].data.root_quat_w[0].cpu().numpy().astype(np.float64)
                _sa2 = _qri(_root(env)[1], _quat_to_R(_aqw2) @ np.array([0.0, 0.0, 1.0]))
                _sa2 = _sa2 / max(float(np.linalg.norm(_sa2)), 1e-9)
            except Exception:
                _sa2 = _stem_axis_r
            _apple_tiltmag_now = float(np.degrees(np.arccos(max(-1.0, min(1.0, float(_sa2[2]))))))
            _apple_lean_now = float(np.degrees(np.arctan2(float(_sa2[1]), max(float(_sa2[2]), 1e-6))))
            _align_err = float(np.degrees(np.arccos(max(-1.0, min(1.0, float(np.dot(-_down_w, _sa2)))))))
            print(f"[EP {ep}] GRIPALIGN {nm}: apple_tilt={_apple_tiltmag_now:.1f}deg apple_lean={_apple_lean_now:+.1f}deg "
                  f"| grip_tilt={_grip_tiltmag:.1f}deg grip_lean={_grip_lean:+.1f}deg "
                  f"| align_err(claw_up vs stem)={_align_err:.1f}deg")
        # When the whole grasp frame is tilted onto a leaning stem, the approach axis
        # picks up a lean/azimuth-dependent vertical component, so the realized axis does
        # not equal the level pitch target. Gate against the planned tilted goal
        # (grasp_quat carries _tilt_q) instead, or side-apple picks falsely abort as
        # grasp_axis_tilt_mismatch.
        _axis_target = grasp_axis_tilt_target_deg
        _axis_preferred = preferred_grasp_axis_tilt_deg
        # --tune approach_lead_grasp_deg: the GRASP leg was told to end this many degrees
        # above the grasp axis (orientation_for_tilt(tilt - lead)); judge it against what
        # it was told. Zero -- every mode but the table with a residual -- compares
        # against the grasp axis itself.
        _lead_g = float(camera_lead(grasp)) if bool(args_cli.approach_camera_pitch) else 0.0
        if _grip_tilt_on:
            _gq_planned = (_grasp_aim(grasp) if (abs(_lead_g) > 1e-9 and _grasp_aim is not None)
                           else grasp_quat)
            _planned_axis_tilt = float(np.degrees(np.arcsin(np.clip(
                _quat_to_R(_gq_planned)[2, 2], -1.0, 1.0))))
            if _arc_used or abs(_lead_g) > 1e-9:
                # Same sign as realized_grasp_axis_tilt_deg (positive points down).
                # With all knobs off the planned value keeps the plain arcsin sign.
                _planned_axis_tilt = -_planned_axis_tilt
            _axis_target = _planned_axis_tilt
            _axis_preferred = _planned_axis_tilt
        elif abs(_lead_g) > 1e-9:
            _axis_target -= _lead_g
            _axis_preferred -= _lead_g
        axis_tilt_error_deg = abs(realized_grasp_axis_tilt_deg - _axis_target)
        grasp_axis_tilt_fallback = bool(
            abs(_axis_target - _axis_preferred) > 1e-6
        )
        if grasp_axis_tilt_fallback:
            axis_tilt_gate_error_deg = abs(
                realized_grasp_axis_tilt_deg - preferred_grasp_axis_tilt_deg
            )
            axis_tilt_gate_limit_deg = (
                float(args_cli.grasp_reach_tilt_max_deg)
                + float(args_cli.grasp_axis_tilt_tol_deg)
            )
            axis_tilt_gate_mode = "fallback_range"
        else:
            axis_tilt_gate_error_deg = axis_tilt_error_deg
            axis_tilt_gate_limit_deg = float(args_cli.grasp_axis_tilt_tol_deg)
            if _grip_tilt_on:
                # The leaned grasp frame adds a few degrees of legitimate IK residual on
                # the approach-axis vertical component; widen the tol so good, well-aligned
                # tilted picks (align_err ~1-2deg) are not discarded over a sub-degree overage.
                axis_tilt_gate_limit_deg += float(args_cli.apple_tilt_axis_margin_deg)
            axis_tilt_gate_mode = "exact"
        print(
            f"[grasp level] axis_target={grasp_axis_tilt_target_deg:+.2f}deg "
            f"axis_actual={realized_grasp_axis_tilt_deg:+.2f}deg "
            f"error={axis_tilt_error_deg:.2f}deg "
            f"gate={axis_tilt_gate_mode}:"
            f"{axis_tilt_gate_error_deg:.2f}<={axis_tilt_gate_limit_deg:.2f}deg "
            f"ee_pitch={realized_grasp_pitch:.3f} "
            f"isaac_frame={isaac_grasp_pitch:.3f} "
            f"sync_steps={sync_steps} joint_err={sync_error:.3f}"
        )
        if axis_tilt_gate_error_deg > axis_tilt_gate_limit_deg:
            abort_reason = (
                f"grasp_axis_tilt_mismatch actual={realized_grasp_axis_tilt_deg:.2f}deg "
                f"target={grasp_axis_tilt_target_deg:.2f}deg "
                f"preferred={preferred_grasp_axis_tilt_deg:.2f}deg "
                f"gate={axis_tilt_gate_mode} "
                f"err={axis_tilt_gate_error_deg:.2f}>"
                f"{axis_tilt_gate_limit_deg:.2f}deg"
            )
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
            prev_ep_steps = ep_steps
            break
        _track_phase(env, nm, "after_GRASP")
        # PRE-CLOSE arrival gate: only close+tug if the arm actually reached the planned
        # grasp. In the ram case GRASP_SYNC times out and the realized TCP sits ~30mm below
        # the planned shoulder z (arm ducked under the neighbor onto the target's lower
        # taper); closing and tugging there would produce an invalid low grasp.
        # Abort the pick clean instead (fail_dump kept for mining).
        # FLUSH-SERVO (lands the grasp flush): before judging arrival,
        # correct once onto the live fruit: drift = where the apple actually is
        # vs where the plan thought it was (stems sway during the approach), plus
        # any missing radial depth (planned grasp_forward vs realized, 4mm
        # deadband). One micro straight leg + re-sync; the arrival gate below
        # then judges the corrected state. This complements the shortfall retry (which
        # compensates PD sag past the plan on gate failure) -- this one moves the plan
        # itself onto the fruit.
        # The single arc ends its only approach at GRASP. A fresh
        # correction after this stop would add another bend and restart before
        # CLOSE. Keep the arrival verdict below, but reject a missed arrival
        # instead of adding flush/shortfall motion, unless arrival recovery was
        # explicitly enabled. A planning fallback uses the full staged behaviour.
        if (float(args_cli.grasp_flush_servo_m) > 0.0
                and (not _arc_used or bool(args_cli.single_arc_arrival_recovery))):
            try:
                _fl_live = _w2r(env, _fruit_reference_world(env, nm, scene))
                _fl_drift = np.asarray(_fl_live, dtype=np.float64) - _flush_plan_root
                _fl_ee = np.asarray(_ee_r(env)[0], dtype=np.float64)
                _fl_plan_depth = float((np.asarray(grasp[:3], dtype=np.float64)
                                        - _flush_plan_root) @ _flush_rad_dir)
                _fl_real_depth = float((_fl_ee - np.asarray(_fl_live, dtype=np.float64))
                                       @ _flush_rad_dir)
                _fl_deficit = max(0.0, _fl_plan_depth - _fl_real_depth - 0.004)
                _fl_corr = _fl_drift + _fl_deficit * _flush_rad_dir
                _fl_n = float(np.linalg.norm(_fl_corr))
                if _fl_n > 0.006:
                    _fl_corr = _fl_corr / _fl_n * min(_fl_n, float(args_cli.grasp_flush_servo_m))
                    _tj_fl = _straight_ik_line(
                        np.asarray(grasp[:3], dtype=np.float64) + _fl_corr, grasp_quat, 6,
                        np.zeros(3), anchor_arm(), qmin6_np, qmax6_np, tag=f"{nm}:flush", validator=scene.line_validator)
                    if _tj_fl is not None:
                        if _arc_used:
                            _arc_attempt["arrival_corrections"].append("flush")
                            print(f"[EP {ep}] [SINGLE-ARC arrival recovery] {nm}: flush")
                        print(f"[EP {ep}] {nm} FLUSH-SERVO: drift="
                              f"{np.round(_fl_drift * 1000, 0)}mm depth_deficit="
                              f"{_fl_deficit * 1000:.0f}mm -> corr "
                              f"{float(np.linalg.norm(_fl_corr)) * 1000:.0f}mm onto live fruit")
                        queue_leg(_tj_fl, GRIP_OPEN, "GRASP", skip_lead=True, audit_target=nm,
                                  speed_scale=float(args_cli.final_approach_speed_scale),
                                  brake_to=grasp)
                        _sec_fl = flush_section()
                        section_carryover += int(_sec_fl["carryover_steps"])
                        sync_steps, sync_error = sync_to_cmd(GRIP_OPEN, "GRASP_SYNC")
            except Exception as _fl_e:
                print(f"[EP {ep}] {nm} FLUSH-SERVO skipped: {type(_fl_e).__name__}: {_fl_e}")
        if args_cli.grasp_arrival_gate:
            def _lat_tol(r_ap, pad):
                """Lateral tolerance for judging an arrival, in metres.

                A negative ``grasp_arrival_overlap_m`` selects radius plus ``pad``. A
                non-negative value derives a radius-aware budget from the remaining open
                finger clearance: ``half_aperture - radius + configured_margin``. The
                outward gate applies that budget to the realized TCP's lateral tracking
                error relative to the planned grasp, not to fruit-finger overlap. The
                fruit-envelope rescue uses the same centralized tolerance.

                The lateral gate is disabled for gap-threaded picks because their planned
                grasp deliberately consumes the finger clearance. A clear-side grasp
                stays inside the open aperture by construction; this gate checks the
                tracking error relative to that shifted plan.
                """
                over = float(args_cli.grasp_arrival_overlap_m)
                if over < 0.0:
                    return float(r_ap) + float(pad)
                return max(0.0, collision_geom.FINGER_OPEN_HALF_APERTURE_M
                           - float(r_ap) + over)

            def _on_fruit():
                # Ground-truth arrival: require the realized TCP inside the live
                # apple's grasp envelope. This accepts a lower-than-planned but
                # physically valid grasp.
                # The ram/duck-under case the gate exists for ends below centre
                # (vz <= 2mm) or laterally off -> still aborts. Close/recenter
                # force checks keep judging grip quality downstream.
                try:
                    _ap_r = _w2r(env, _fruit_reference_world(env, nm, scene))
                    _ee3 = np.asarray(_ee_r(env)[0], dtype=np.float64)
                    # True horizontal semi-axis, not the conservative nominal: this
                    # gate asks how much fruit sticks out past the finger aperture,
                    # which is a fact about the real fruit, not a clearance envelope.
                    # The nominal overstates the width by 4.6 mm at spawn scale 0.86
                    # (43 mm against a measured 38.4), which would make the gate that
                    # much stricter -- strictest in the corner where touching fruit
                    # meets a near-stretched arm.
                    _r_ap = float(_apple_semi_h(nm))
                    # Heights are centre-relative: _ap_r is the prim pivot, which is one
                    # radius below the fruit centre on the apple asset and on it elsewhere.
                    _vz = float(_ee3[2] - _ap_r[2]) - float(_apple_pivot_to_centre(nm))
                    _lat = float(np.hypot(_ee3[0] - _ap_r[0], _ee3[1] - _ap_r[1]))
                    # Lateral tolerance (_lat_tol). A gate at radius + 5 mm off the apple's
                    # axis (negative grasp_arrival_overlap_m) accepts the TCP at 42 mm on a
                    # 37 mm apple, which is the fruit sitting at the very edge of the
                    # fingers rather than between them; the aperture-derived budget is
                    # tighter. An arrival it rejects is what the shortfall retry is for
                    # (grasp_shortfall_retry_max_m): back off and come again rather
                    # than correct sideways onto the fruit and close on its edge.
                    _lat_max = _lat_tol(_r_ap, 0.005)
                    if -_r_ap + 0.002 < _vz < 0.012 and _lat < _lat_max:
                        print(f"[EP {ep}] {nm} arrival ON-FRUIT: vz={_vz * 1000:+.0f}mm "
                              f"lat={_lat * 1000:.0f}mm r={_r_ap * 1000:.0f}mm -> gate PASS")
                        return True
                except Exception:
                    pass
                return False
            # Shared by the outward test and by the re-test after a shortfall retry, so
            # the two cannot drift apart: a retry that re-checked only the vertical drop
            # and the sync error would accept an arrival rejected purely for sitting off
            # to the side while it is still off to the side.
            _lat_state = {"on": False, "tol": 0.0, "track": float("nan")}

            def _lat_off_target():
                """Realized TCP too far from the planned grasp, laterally."""
                if not _lat_state["on"]:
                    return False
                try:
                    _e = np.asarray(_ee_r(env)[0], dtype=np.float64)
                    _g = np.asarray(grasp[:3], dtype=np.float64)
                    _lat_state["track"] = float(np.hypot(_e[0] - _g[0], _e[1] - _g[1]))
                    return _lat_state["track"] > _lat_state["tol"]
                except Exception:
                    return False

            _ee_now_z = float(_ee_r(env)[0][2])
            _z_short = float(grasp[2]) - _ee_now_z          # + => realized below planned
            # Vertical half (arrival_gate.drop_verdict). Two caps: the plain one, and the
            # tighter one that takes over when GRASP_SYNC ended out of tolerance.
            # `_gate_why` names the comparison that rejected, so the abort line below
            # can say it instead of guessing.
            _gate_fail, _gate_why = arrival_gate.drop_verdict(
                _z_short, float(sync_error), float(args_cli.grasp_arrival_max_drop_m),
                float(args_cli.grasp_arrival_max_drop_sync_m), float(args_cli.contact_sync_tol))
            if not _gate_fail:
                # Two-sided gate: reject arrivals outside the live fruit
                # envelope; the shortfall retry then corrects onto the fruit
                # or aborts cleanly with the apple still on the tree.
                try:
                    _ap_r2 = _w2r(env, _fruit_reference_world(env, nm, scene))
                    _ee32 = np.asarray(_ee_r(env)[0], dtype=np.float64)
                    _r_ap2 = float(_apple_semi_h(nm))    # see _r_ap above
                    _vz2 = float(_ee32[2] - _ap_r2[2]) - float(_apple_pivot_to_centre(nm))
                    _lat2 = float(np.hypot(_ee32[0] - _ap_r2[0], _ee32[1] - _ap_r2[1]))
                    # The lateral test does not apply to a gap-threaded pick: the thread parks the fruit
                    # against the near finger on purpose, keeping only its own designed margin (4 mm by
                    # default), so charging that spent slack against the execution budget leaves about 1 mm,
                    # less than the arm's tracking error, and the retry cannot improve that error. The thread
                    # already checked feasibility against the real finger solid. The vertical half of the gate
                    # still applies, and so does the whole gate on every pick the thread did not touch.
                    _tol2 = _lat_tol(_r_ap2, 0.015)
                    _lat_gate_on = not _gap_center_active
                    # Lateral tracking error: realized TCP against the planned grasp point, not against the
                    # fruit centre. The plan is off-centre whenever the gap-thread fires (cluster-gap-center
                    # moves gc itself by up to ~20 mm so the near finger clears a touching neighbour); against
                    # the fruit centre the gate would reject that manoeuvre at essentially zero execution
                    # error. Against the plan it measures whether the arm ended up where it aimed.
                    _plan_xy = np.asarray(grasp[:3], dtype=np.float64)
                    _lat_track = float(np.hypot(_ee32[0] - _plan_xy[0],
                                                _ee32[1] - _plan_xy[1]))
                    # Log every arrival, including fruit-finger overlap as a diagnostic;
                    # the enabled lateral gate itself judges tracking error from the plan.
                    _over2 = (_lat2 + _r_ap2) - collision_geom.FINGER_OPEN_HALF_APERTURE_M
                    print(f"[EP {ep}] {nm} ARRIVAL lat={_lat2 * 1000:.1f}mm "
                          f"track={_lat_track * 1000:.1f}mm "
                          f"vz={_vz2 * 1000:+.1f}mm r={_r_ap2 * 1000:.1f}mm "
                          f"overlap={_over2 * 1000:+.1f}mm tol={_tol2 * 1000:.1f}mm "
                          f"clear_side={_clear_side_off:+.0f} gap_center={int(_gap_center_active)}")
                    # A negative setting uses the fruit-centre test; a non-negative
                    # setting judges tracking error from the planned grasp.
                    _lat_judged = (_lat2 if float(args_cli.grasp_arrival_overlap_m) < 0.0
                                   else _lat_track)
                    _lat_state["on"] = bool(_lat_gate_on)
                    _lat_state["tol"] = float(_tol2)
                    if _vz2 > 0.012 or (_lat_gate_on and _lat_judged > _tol2):
                        print(f"[EP {ep}] {nm} arrival OFF-FRUIT: vz={_vz2 * 1000:+.0f}mm "
                              f"lat={_lat2 * 1000:.0f}mm track={_lat_track * 1000:.0f}mm "
                              f"r={_r_ap2 * 1000:.0f}mm -> gate FAIL")
                        _gate_fail = True
                        _gate_why = arrival_gate.off_fruit_why(
                            _vz2, bool(_lat_gate_on), _lat_judged, _tol2)
                except Exception:
                    pass
            if _gate_fail and _on_fruit():
                _gate_fail = False
            if (_gate_fail and float(args_cli.grasp_shortfall_retry_max_m) > 0.0
                    and (not _arc_used or bool(args_cli.single_arc_arrival_recovery))):
                # Shortfall retry: the sync plateau at full extension is a
                # repeatable tracking sag (the PD tracks a goal it cannot quite reach),
                # so one re-servo aimed past the plan by the measured shortfall lands on
                # the apple -- same bias-compensation philosophy as grip-recenter. The
                # re-gate below still judges against the original planned grasp.
                _ee_now3 = np.asarray(_ee_r(env)[0], dtype=np.float64)
                _sf_vec = np.asarray(grasp[:3], dtype=np.float64) - _ee_now3
                _sf_n = float(np.linalg.norm(_sf_vec))
                _tj_af = None
                if _sf_n > 1e-4:
                    _sf_ext = _sf_vec / _sf_n * min(_sf_n, float(args_cli.grasp_shortfall_retry_max_m))
                    _tj_af = _straight_ik_line(
                        np.asarray(grasp[:3], dtype=np.float64) + _sf_ext, grasp_quat, 6,
                        np.zeros(3), anchor_arm(), qmin6_np, qmax6_np, tag=f"{nm}:shortfall", validator=scene.line_validator)
                if _tj_af is not None:
                    if _arc_used:
                        _arc_attempt["arrival_corrections"].append("shortfall")
                        print(f"[EP {ep}] [SINGLE-ARC arrival recovery] {nm}: shortfall")
                    print(f"[EP {ep}] {nm} SHORTFALL retry: short={_sf_n * 1000:.0f}mm "
                          f"ext={float(np.linalg.norm(_sf_ext)) * 1000:.0f}mm past plan "
                          f"(z_short was {_z_short * 1000:.0f}mm, sync_err {sync_error:.3f})")
                    queue_leg(_tj_af, GRIP_OPEN, "GRASP", skip_lead=True, audit_target=nm,
                              speed_scale=float(args_cli.final_approach_speed_scale),
                              brake_to=grasp)
                    _sec_af = flush_section()
                    section_carryover += int(_sec_af["carryover_steps"])
                    sync_steps, sync_error = sync_to_cmd(GRIP_OPEN, "GRASP_SYNC")
                    _ee_now_z = float(_ee_r(env)[0][2])
                    _z_short = float(grasp[2]) - _ee_now_z
                    _gate_fail, _gate_why = arrival_gate.drop_verdict(
                        _z_short, float(sync_error), float(args_cli.grasp_arrival_max_drop_m),
                        float(args_cli.grasp_arrival_max_drop_sync_m),
                        float(args_cli.contact_sync_tol))
                    if not _gate_fail and _lat_off_target():
                        _gate_fail = True
                        _gate_why = arrival_gate.lateral_why(
                            _lat_state["track"], _lat_state["tol"], after_retry=True)
                    if _gate_fail and _on_fruit():
                        _gate_fail = False
                    print(f"[EP {ep}] {nm} SHORTFALL result: z_short={_z_short * 1000:.0f}mm "
                          f"sync_err={sync_error:.3f} -> "
                          f"{'arrived' if not _gate_fail else 'still short'}")
            if _gate_fail:
                # Say which branch rejected and with what comparison. Printing a fixed
                # `z_short>{max_drop}` / `sync_err>{tol}` pair regardless of the branch
                # that fired would state an inequality that is often false -- e.g.
                # `-8mm>20mm` for an off-fruit rejection with the TCP above the plane.
                # The raw numbers follow, without an inequality.
                abort_reason = arrival_gate.abort_reason(
                    _gate_why, _z_short, float(sync_error), _ee_now_z, float(grasp[2]),
                    float(cluster_roll_deg))
                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                prev_ep_steps = ep_steps
                break
        if args_cli.ego_keep_gate:
            _min_err = float(pick_ego.get("min_center_err", float("inf"))) if pick_ego is not None else float("inf")
            _vis = int(pick_ego.get("visible", 0)) if pick_ego is not None else 0
            _good = int(pick_ego.get("good", 0)) if pick_ego is not None else 0
            if (_vis < args_cli.ego_keep_min_visible_frames or
                    _good < args_cli.ego_keep_min_good_frames or
                    _min_err > args_cli.ego_keep_max_center_err):
                abort_reason = (f"ego_gate vis={_vis}/{args_cli.ego_keep_min_visible_frames} "
                                f"good={_good}/{args_cli.ego_keep_min_good_frames} "
                                f"center={_min_err:.3f}>{args_cli.ego_keep_max_center_err}")
                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                prev_ep_steps = ep_steps
                break
        # --- PHASE 9/14 - GRIP - close, contact detection, reinforce, optional reopen/recenter/reclose ---
        # CLOSE: hold grasp config, gripper closing (contact -> enable_detach via ObsTerm).
        # GRASP_SYNC above already ensured that this is the realized pose, not only q_cmd.
        qg = anchor_arm()
        grip_ramp_status.update({
            "reached": False,
            "peak_tau": 0.0,
            "left_n": 0.0,
            "right_n": 0.0,
        })
        # CLOSE: position gripper ramps shut until contact tau (grip_ramp); binary slams shut.
        exec_seg(np.repeat(qg[None, :], int(_pick_grip_jit["close"]), axis=0), GRIP_CLOSE, "CLOSE", grip_ramp=True,
                 audit_target=nm)
        close_tau, close_left_n, close_right_n, reclamp_steps, reclamp_stable = reinforce_grip(nm)
        grip_ramp_status["peak_tau"] = max(float(grip_ramp_status["peak_tau"]), close_tau)
        if (
            close_tau >= _pick_grip_jit["tau_target"]
            and close_left_n >= args_cli.grip_both_min_n
            and close_right_n >= args_cli.grip_both_min_n
        ):
            grip_ramp_status["reached"] = True
        # Contact-driven recentering: when the finger forces are grossly
        # asymmetric, reopen, move by the measured execution bias
        # (goal - realized ee, direction certain), close again.
        _rec_left, _rec_right = close_left_n, close_right_n
        for _rec_try in range(max(0, int(args_cli.grip_recenters))):
            # The first attempt uses the configured gross-asymmetry threshold;
            # later attempts also correct a remaining lopsided grip.
            _thr = float(args_cli.grip_asym_ratio) if _rec_try == 0 else 0.55
            if not (min(_rec_left, _rec_right) < _thr * max(_rec_left, _rec_right)
                    and max(_rec_left, _rec_right) > 2.0):
                break
            _ee_now, _ = _ee_r(env)
            _bias = np.asarray(grasp, dtype=np.float64) - np.asarray(_ee_now, dtype=np.float64)
            _bias[2] = 0.0
            _bn = float(np.linalg.norm(_bias[:2]))
            if _bn < 0.004:
                break   # arrival was centred; asymmetry is something else
            _bias[:2] = _bias[:2] / _bn * min(_bn, 0.015)
            _g2 = np.asarray(grasp, dtype=np.float64) + _bias
            # Neighbour-aware partial reopen: with a live neighbour within a 3.5 cm skin gap, reopen
            # only to the current joint position + 4 mm, enough to release the taper and slide (the
            # fruit is stem-anchored, fingers hover off the skin during the shift), near-zero outward
            # sweep on the mate's side.
            _reopen_grip = GRIP_OPEN
            _reopen_mate = None
            try:
                _tgt_r = _w2r(env, _fruit_reference_world(env, nm, scene))
                _blk_rc = set(_detached_names()) | set(_bucket_names())
                for _on in RED_APPLE_NAMES:
                    if _on == nm or _on in _blk_rc or _on not in env.unwrapped.scene.keys():
                        continue
                    _opw = _fruit_reference_world(env, _on, scene)
                    if np.any(np.abs(_opw) > HIDDEN_THRESHOLD):
                        continue
                    _mate_d3 = float(np.linalg.norm(_w2r(env, _opw) - _tgt_r))
                    if _mate_d3 < _apple_radius(nm) + _apple_radius(_on) + 0.035:
                        # Halve the clearance when the fruit skins are already pressed.
                        _clr = (0.002 if _mate_d3 < _apple_radius(nm) + _apple_radius(_on)
                                else 0.004)
                        _cur_j7 = abs(float(_joints_sim(env)[6]))
                        _reopen_grip = float(np.clip(
                            (_cur_j7 + _clr) / float(GRIP_J_OPEN[0]), 0.35, 0.97))
                        _reopen_mate = str(_on)
                        print(f"[EP {ep}] {nm} RECENTER-PARTIAL reopen "
                              f"{_reopen_grip:.2f} (+{_clr * 1000:.0f}mm, touching {_on}"
                              f"{' PRESSED' if _clr < 0.004 else ''}: full reopen "
                              f"sweeps its crown)")
                        break
            except Exception:
                pass
            # Pinned-arm gate: when the realized arm already lags the command, the lateral shift
            # cannot help; reopen + re-close in place (the close ramp re-seats the fruit via the
            # compliant stem) and skip the futile arm move.
            _pin_lag = float(np.max(np.abs(read_arm() - anchor_arm())))
            _shift_ok = _pin_lag <= 0.05
            print(f"[EP {ep}] {nm} GRIP-RECENTER try{_rec_try + 1}: forces "
                  f"L={_rec_left:.1f}N R={_rec_right:.1f}N, exec bias "
                  f"{_bn * 1000:.0f}mm -> reopen + "
                  f"{'compensated re-close' if _shift_ok else 'IN-PLACE re-close (arm pinned, lag %.3f)' % _pin_lag}")
            if _reopen_mate is not None:
                # Closed-loop mate check (mm-independent): let transients decay;
                # a Fv still above limit is a static press -> no margin for any
                # reopen sweep, accept the current grip (least disturbance).
                _fv_mate = _wait_mate_relax(_reopen_mate)
                if _fv_mate is not None and _fv_mate > 27.0:
                    print(f"[EP {ep}] {nm} GRIP-RECENTER SKIPPED: mate "
                          f"{_reopen_mate} statically preloaded {_fv_mate:.1f}N "
                          f"(no margin) -> keep current grip")
                    break
            exec_seg(np.repeat(anchor_arm()[None, :], 6, axis=0), _reopen_grip,
                     "GRASP_RECENTER_OPEN", fast=True, end_settle_override=0)
            if _shift_ok:
                _tj_rc = plan(_g2, [grasp_quat], "GRASP_RECENTER")
                if _tj_rc is None:
                    break
                exec_seg(_tj_rc, _reopen_grip, "GRASP_RECENTER", fast=True)
            # A pinned re-close holds the standing command rather than read_arm(),
            # avoiding a command discontinuity while the gripper closes.
            qg = read_arm() if _shift_ok else anchor_arm()
            exec_seg(np.repeat(qg[None, :], int(_pick_grip_jit["close"]), axis=0), GRIP_CLOSE,
                     "CLOSE", grip_ramp=True, audit_target=nm)
            close_tau, _rec_left, _rec_right, reclamp_steps, reclamp_stable = reinforce_grip(nm)
            close_left_n, close_right_n = _rec_left, _rec_right
            if (close_tau >= _pick_grip_jit["tau_target"]
                    and close_left_n >= args_cli.grip_both_min_n
                    and close_right_n >= args_cli.grip_both_min_n):
                grip_ramp_status["reached"] = True
        close_verified = (
            bool(grip_ramp_status["reached"])
            and close_tau >= args_cli.grip_hold_tau_min
            and close_left_n >= args_cli.grip_both_min_n
            and close_right_n >= args_cli.grip_both_min_n
            and reclamp_stable >= max(1, int(args_cli.grip_reclamp_stable_steps))
        )
        if args_cli.diag:
            grip_pct = (
                (float(grip_hold[0]) - float(qmin8[6]))
                / max(float(qmax8[6] - qmin8[6]), 1e-9)
                * 100.0
            )
            print(
                f"[grip CLOSE] reached={grip_ramp_status['reached']} "
                f"peak_tau={grip_ramp_status['peak_tau']:.3f} "
                f"settled_tau={close_tau:.3f} left={close_left_n:.1f}N "
                f"right={close_right_n:.1f}N target_pos={grip_pct:.1f} "
                f"reclamp_steps={reclamp_steps} stable={reclamp_stable}"
            )
        if args_cli.require_verified_grip and not args_cli.gripper_binary and not close_verified:
            abort_reason = (
                f"grip_not_verified reached={grip_ramp_status['reached']} "
                f"tau={close_tau:.3f} left={close_left_n:.2f} right={close_right_n:.2f} "
                f"stable={reclamp_stable}"
            )
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
            prev_ep_steps = ep_steps
            break
        _track_phase(env, nm, "after_CLOSE")
        # --- PHASE 10/14 - DETACH - optional rotation, tug with neighbour caution, fallbacks, detach verification ---
        # How much room is left between the closed gripper and this apple's branch. Here
        # the grasp has just been closed and the arm is still sitting on the grasp
        # point: it is the instant when the clearance is the tightest of the whole pick.
        _bgc = _branch_grip_clearance(env, nm, gc, yaw_a)
        if _bgc is not None:
            _dz_b, _d3_b, _bi = _bgc
            _pl = " ".join(f"{k}[dz{v[0] * 1000:+.0f} 3D{v[1] * 1000:+.0f}]"
                           for k, v in sorted(_bi["per_box"].items()))
            print(f"[BRANCH] {nm} gripper-branch: vertical {_dz_b * 1000:+.1f}mm "
                  f"3D {_d3_b * 1000:+.1f}mm (grasp z={_bi['gc_z']:.4f}, gripper top "
                  f"z={_bi['top']:.4f}, branch bottom z={_bi['bottom']:.4f}) {_pl}")
        tug_pitch_offsets_deg = (0, -5, 5, -10, 10, -15, 15, -20, 20)
        cand_tug_all = _pitch_candidates(
            grasp_quat,
            yaw_a,
            pitches_deg=tug_pitch_offsets_deg,
        )
        cand_tug_primary = cand_tug_all[:1]
        cand_tug_fallback = cand_tug_all[1:]
        # TUG until detach; deepest reachable depth (low apples can't tug the full
        # max_tug, so step the depth down until one plans). With --tug_back_deg>0 the
        # pull is angled backward (toward base, -radial) by a fixed angle off vertical
        # instead of straight down -- a down+back pull off the stem carries the apple
        # toward the base as it releases (away from a neighbor below/behind) rather than
        # raking straight down through it. Angled goal is tried first; if it will not
        # plan, use the pure-vertical goal at the same depth so tugging remains available.
        tug_planned = False
        _tug_back_deg = float(args_cli.tug_back_deg)
        _rad_h_tug = np.array([np.cos(yaw_a), np.sin(yaw_a), 0.0])
        _tug_back_used = False
        _tug_depths = (args_cli.max_tug, 0.09, 0.06, 0.04)
        # --- DETACH by rotation (--tune detach_mode=rotation) -------------------------------
        # The twist of the real teleoperation (grasp_families.py, from the real teleoperated
        # picks): from the grasp, the arm still, j6 turns the fruit about the tool axis by the
        # drawn size (real deciles) in the drawn direction, eased, at the real mean speed; the
        # stem lets go by bending (stem_models 'rotation' model). The leg stops
        # rot_post_detach_deg of turn after the stem lets go (a negative value runs the whole
        # drawn turn, as the operator's does), and the transport starts from the turned wrist
        # (the SETTLE leg turns it back, as the operator does on the way to the basket).
        # Direction and size are drawn while planning, inside the offer the scene gives for this
        # candidate (GraspCandidates.rotation_offer, never beyond), and the leg is checked from
        # the actual grasp pose by the screen's own rule (rotation_limits_ok) and against the
        # planner world (SceneServices.line_validator), shortened down the ladder when the actual
        # pose does not admit the draw. A candidate without an offer, or a leg that does not hold,
        # keeps the tug (real picks also pull without twisting). A rotation that does not detach:
        # --tune rot_fallback discard (default, abort rotation_detach_failed) or tug (pull from
        # the turned wrist, hybrid).
        _rot_record = None
        _rot_skip_tug = False
        _rot_failed_discard = False
        _tug_base_quat = grasp_quat
        if str(getattr(args_cli, "detach_mode", "tug")) == "rotation":
            from grasp_families import (ROT_LADDER_DEG, draw_rotation, rotation_gap_tolerance_m,
                                        rotation_limits_ok, rotation_path)
            _rot_offer = (scene.grasp.rotation_offer(env, nm, tuple(_cand))
                          if scene.grasp is not None and scene.grasp.rotation_offer is not None
                          and _family is not None else None)
            _rot_min = float(_rot_offer[2]) if _rot_offer is not None and len(_rot_offer) > 2 else 0.0
            _rot_sizes = scene.grasp.rotation_sizes if scene.grasp is not None else None
            _rot_dec = {} if _rot_sizes is None else {"deciles": _rot_sizes[0], "span": _rot_sizes[1]}
            _rot_draw = None if _rot_offer is None else draw_rotation(jit_rng, _rot_offer[0], _rot_offer[1], _rot_min, **_rot_dec)
            _rot_record = {"offer_deg": None if _rot_offer is None else [None if v is None else float(v) for v in _rot_offer],
                           "sign": None, "twist_deg": None, "executed": False, "detached": False,
                           "n_wp": 0, "why": None}
            if _rot_draw is None:
                _rot_record["why"] = "no_offer"
                print(f"[EP {ep}] {nm} ROTATE: no screened offer for this candidate "
                      f"(offer={_rot_offer}) -> tug", flush=True)
            else:
                _rs, _rt = _rot_draw
                _rq0 = q_queue()
                _rpitch = float(getattr(args_cli, "rot_pitch_deg", 0.0))
                _rok, _rwhy = rotation_limits_ok(_rq0, _rs, _rt, qmin6_np, qmax6_np, pitch_deg=_rpitch)
                if not _rok:
                    # the actual grasp pose differs from the screened one: shorter rungs, never longer
                    _rt_fit = None
                    for _t in ROT_LADDER_DEG:
                        if _t < _rt and rotation_limits_ok(_rq0, _rs, _t, qmin6_np, qmax6_np, pitch_deg=_rpitch)[0]:
                            _rt_fit = float(_t)
                            break
                    print(f"[EP {ep}] {nm} ROTATE: drawn {_rt:.0f}deg does not fit the actual grasp "
                          f"({_rwhy}) -> {'%.0fdeg' % _rt_fit if _rt_fit else 'tug'}", flush=True)
                    _rt = _rt_fit
                _rpath = None
                if _rt is not None:
                    _rpath = rotation_path(_rq0, _rs, _rt, pitch_deg=_rpitch,
                                           deg_per_s=float(getattr(args_cli, "rot_speed_deg_s", 43.0)))
                    _rval = scene.line_validator
                    if _rval is not None and hasattr(_rval, 'minimum'):
                        _rfloor = min(float(getattr(_rval, 'margin', 0.001)), _rval.minimum(_rq0)[0]) - 1e-4
                        # the screen judged the turn on the native wood and recorded how deep its
                        # path went into the planner boxes on this side (they box a 6 mm twig at
                        # 25 mm): the actual turn may go that deep, plus ROT_GAP_TOL_M, not deeper
                        _rgap_screen = (_rot_offer[3 if _rs > 0 else 4]
                                        if len(_rot_offer) > 4 else None)
                        # ... by ROT_GAP_TOL_M, or half the native wood margin the screen measured on
                        # this side (offer[5]/[6]), at most ROT_GAP_TOL_MAX_M: the boxes stand outside
                        # the wood and the actual grasp can arrive off the screened pose
                        _rnat_screen = (_rot_offer[5 if _rs > 0 else 6]
                                        if len(_rot_offer) > 6 else None)
                        _rtol = rotation_gap_tolerance_m(_rnat_screen)
                        if _rgap_screen is not None:
                            _rfloor = min(_rfloor, float(_rgap_screen) - _rtol)
                        for _rq in _rpath[::max(1, len(_rpath) // 12)]:
                            _rgap, _robs = _rval.minimum(_rq)
                            if _rgap < _rfloor:
                                print(f"[EP {ep}] {nm} ROTATE refused: world_collision {_robs} "
                                      f"gap={_rgap * 1000:.2f}mm < {_rfloor * 1000:.2f}mm "
                                      f"(screened {_rgap_screen}, native {_rnat_screen}, tol {_rtol * 1000:.1f}mm) -> tug", flush=True)
                                _rot_record["why"] = f"world_collision:{_robs}"
                                _rpath = None
                                break
                if _rpath is not None:
                    _rot_record.update({"sign": float(_rs), "twist_deg": float(_rt), "n_wp": int(len(_rpath)),
                                        "j6_grasp_deg": float(np.degrees(_rq0[5])),
                                        "j6_end_deg": float(np.degrees(_rpath[-1][5]))})
                    print(f"[EP {ep}] ROTATE {nm}: sign={_rs:+.0f} twist={_rt:.0f}deg n_wp={len(_rpath)} "
                          f"j6 {np.degrees(_rq0[5]):+.0f}->{np.degrees(_rpath[-1][5]):+.0f}deg "
                          f"pitch={_rpitch:+.0f}deg offer={_rot_offer}", flush=True)
                    _track_phase(env, nm, "before_ROTATE")
                    _rpost = float(getattr(args_cli, "rot_post_detach_deg", 10.0))
                    if _rpost < 0.0:
                        # the leg runs to its end whatever the stem does (the operator's twist does)
                        exec_seg(_rpath, GRIP_CLOSE, "ROTATE_DETACH", check_detach=nm, post_detach_m=1e9)
                    else:
                        # the leg stops once the stem has let go, plus rot_post_detach_deg of turn: a
                        # freed fruit held off its equator (a rolled grasp) can slip out of the fingers
                        # while the turn goes on
                        _rdet, _rn = exec_seg(_rpath, GRIP_CLOSE, "ROTATE_DETACH", check_detach=nm, post_detach_m=0.0)
                        if _rdet and _rn < len(_rpath):
                            _per = abs(float(_rpath[-1][5] - _rq0[5])) / max(1, len(_rpath))
                            _more = int(min(len(_rpath) - _rn, round(np.radians(_rpost) / max(_per, 1e-9))))
                            if _more > 0:
                                exec_seg(_rpath[_rn:_rn + _more], GRIP_CLOSE, "ROTATE_DETACH_END", fast=True,
                                         end_settle_override=0)
                    _rot_record["executed"] = True
                    _rot_record["detached"] = nm in _detached_names()
                    _track_phase(env, nm, "after_ROTATE")
                    print(f"[EP {ep}] ROTATE {nm}: detached={_rot_record['detached']}", flush=True)
                    if _rot_record["detached"]:
                        _rot_skip_tug = True
                    elif str(getattr(args_cli, "rot_fallback", "discard")) == "tug":
                        # the pull from the turned wrist: the tug goal keeps this orientation
                        _rfk = _pin_fk(q_queue())
                        if _rfk is not None and _rfk[1] is not None:
                            _tug_base_quat = _R_to_quat_wxyz(_rfk[1])
                        print(f"[EP {ep}] {nm} ROTATE did not detach -> tug from the turned wrist "
                              f"(hybrid)", flush=True)
                    else:
                        _rot_failed_discard = True
                elif _rot_record["why"] is None:
                    _rot_record["why"] = "no_fit"
        if _rot_skip_tug or _rot_failed_discard:
            _tug_depths = ()
            tug_planned = True
        # Tug caution is independent of pick order: whenever a live apple hangs
        # below the target within BELOW_R and tug reach, pull shorter and farther backward so
        # the fruit clears away from it, regardless of why the order put us here
        # (top_down_fallback flag or plain geometry).
        _below_live = False
        _below_dxy = float("inf")
        if bool(args_cli.tug_below_caution):
            try:
                for _o in RED_APPLE_NAMES:
                    if (_o == nm or _o not in env.unwrapped.scene.keys()
                            or _o in _detached_names() or _o in _bucket_names()):
                        continue
                    _opw2 = _fruit_reference_world(env, _o, scene)
                    if np.any(np.abs(_opw2) > HIDDEN_THRESHOLD):
                        continue
                    _opr2 = _w2r(env, _opw2)
                    _dz2 = float(root_r[2] - _opr2[2])
                    _dxy2 = float(np.hypot(root_r[0] - _opr2[0], root_r[1] - _opr2[1]))
                    if 0.015 < _dz2 < 0.16 and _dxy2 < BELOW_R:
                        _below_live = True
                        _below_dxy = min(_below_dxy, _dxy2)
                        # keep scanning: track the closest below-neighbour
                    # A touching lateral neighbour that is not clearly above
                    # receives the same caution ladder and side avoidance.
                    _d3_2 = float(np.linalg.norm(np.asarray(root_r) - _opr2))
                    if (_d3_2 < _apple_radius(nm) + _apple_radius(_o) + 0.015
                            and _dz2 > -0.02):
                        _below_live = True
                        _below_dxy = min(_below_dxy, _dxy2)
            except Exception:
                _below_live = False
        # TUG lateral-avoid (knock reduction for tight pairs): whenever the caution branch fires
        # (or --tune tug_side_avoid_always is on) and a live neighbor sits within 9cm horizontally
        # of the target (any direction, not just "below"), shift the tug goal away from that
        # neighbor so the descending gripper body doesn't graze/knock it. t_hat is the horizontal
        # unit vector toward the nearest such neighbor; tug_goal[:2] -= s*t_hat moves it away.
        _tug_side_dir = np.zeros(2, dtype=np.float64)
        _near_name = None      # nearest caution neighbour (set in the branch below)
        _tug_caution_active = bool(
            _below_live or "top_down_fallback" in _DAG_ORDER_FLAGS.get(nm, ()))
        if _tug_caution_active:
            _tug_depths = (0.06, 0.04)
            _tug_back_deg = max(_tug_back_deg, 32.0)
            if _below_dxy < 0.035:
                # Ultra-caution uses the shallowest pull and a more backward angle.
                _tug_depths = (0.04,)
                _tug_back_deg = max(_tug_back_deg, 38.0)
            print(f"[EP {ep}] {nm} tug caution (below_live={_below_live}, "
                  f"flag={'top_down_fallback' in _DAG_ORDER_FLAGS.get(nm, ())}): "
                  f"short+angled tug (depth<=60mm, back>={_tug_back_deg:.0f}deg)")
        # The lateral sidestep is independent of the caution tug and must not be gated by it.
        # The caution branch bundles a shallower pull, a steeper back angle and this sidestep,
        # and the autocollector profile turns the whole branch off (tug_below_caution) because
        # the shallower pull cannot break a near-rigid stem (detach_failed, the apple not
        # moving). The sidestep moves the descending gripper away from a live neighbour instead
        # of grazing it on the way down; --tune tug_side_avoid_always applies it on its own.
        if _tug_caution_active or bool(args_cli.tug_side_avoid_always):
            _near_dxy = None
            _near_vec = None
            _near_pressed = False
            try:
                for _o in RED_APPLE_NAMES:
                    if (_o == nm or _o not in env.unwrapped.scene.keys()
                            or _o in _detached_names() or _o in _bucket_names()):
                        continue
                    _opw3 = _fruit_reference_world(env, _o, scene)
                    if np.any(np.abs(_opw3) > HIDDEN_THRESHOLD):
                        continue
                    _opr3 = _w2r(env, _opw3)
                    _vec2 = np.array([float(_opr3[0] - root_r[0]), float(_opr3[1] - root_r[1])])
                    _d2 = float(np.hypot(_vec2[0], _vec2[1]))
                    if _d2 < 0.09 and (_near_dxy is None or _d2 < _near_dxy):
                        _near_dxy, _near_vec = _d2, _vec2
                        _near_name = str(_o)
                        # Pressed fruit skins transmit the pull through contact;
                        # increase the sidestep in that case.
                        # Against the measured surfaces, not the nominal envelope:
                        # the nominal sums to 90 mm at spawn scale 0.90 where the
                        # fruit actually touch at 80, so with it a pair with up to 10 mm
                        # of real air would read as "pressed" and get the 1.6x sidestep --
                        # lateral motion in the tug with nothing pressing, which the
                        # policy would learn to imitate.
                        _near_pressed = (float(np.linalg.norm(
                            np.asarray(root_r) - _opr3))
                            < _apple_semi_h(nm) + _apple_semi_h(_o))
            except Exception:
                _near_vec = None
            if _near_vec is not None and float(_near_dxy) > 1e-6:
                _t_hat = _near_vec / float(_near_dxy)
                _side_m = float(args_cli.tug_side_avoid_m) * (1.6 if _near_pressed else 1.0)
                _tug_side_dir = _side_m * _t_hat
                print(f"[EP {ep}] {nm} TUG-SIDE-AVOID neighbor@{_near_dxy * 1000:.0f}mm "
                      f"{'PRESSED ' if _near_pressed else ''}dir={np.round(_t_hat, 2)} "
                      f"-> shift tug {np.round(_tug_side_dir * 1000, 1)}mm away")
        if _tug_caution_active and _near_name is not None:
            # closed-loop pre-tug: let the mate's stem transient decay before pulling
            _wait_mate_relax(_near_name)
        # Checked tug rung (opt-in): the rung the scene gives for the adopted family is
        # executed first, as the screen's joint-linear path (_tug_line); the deeper rungs,
        # which the screen refused, are never tried. Should that path not hold from the
        # actual start, the stock ladder continues from the same rung down (logged).
        _screened_rung = None
        if (scene.grasp is not None and scene.grasp.tug_rung is not None and not _tug_caution_active
                and _tug_back_deg > 0.0):
            _screened_rung = scene.grasp.tug_rung(env, nm, tuple(_cand))
        if _screened_rung is not None and _tug_depths:
            _tug_depths = (tuple(d for d in _tug_depths if d <= float(_screened_rung[0]) + 1e-9)
                           or (float(_screened_rung[0]),))
            if abs(_tug_depths[0] - float(_screened_rung[0])) > 1e-9:
                _tug_depths = (float(_screened_rung[0]),) + _tug_depths
        if _tug_base_quat is not grasp_quat:
            cand_tug_all = _pitch_candidates(_tug_base_quat, yaw_a, pitches_deg=tug_pitch_offsets_deg)
            cand_tug_primary = cand_tug_all[:1]
            cand_tug_fallback = cand_tug_all[1:]

        def _tplan(goal, cands, label):
            """plan() for the TUG; with a checked rung a plan that drags the fruit sideways before
            pulling it down (the fruit slips out instead of detaching) is refused like a failed plan."""
            _tj = plan(goal, cands, label)
            if _tj is not None and _screened_rung is not None:
                _pull = _tug_pull_horizontal([q_queue()] + list(np.asarray(_tj)[::max(1, len(_tj) // 40)])
                                             + [np.asarray(_tj)[-1]])
                if _pull > TUG_PULL_HORIZONTAL_MAX_M:
                    print(f"[plan {label}] refused: not_a_pull {_pull * 1000:.0f}mm sideways before "
                          f"{TUG_PULL_DROP_M * 1000:.0f}mm down", flush=True)
                    return None
            return _tj
        for depth in _tug_depths:
            tug_goal = grasp.copy(); tug_goal[2] -= depth
            tug_goal[:2] -= _tug_side_dir
            tj = None
            if _tug_back_deg > 0.0:
                _back_m = float(depth) * float(np.tan(np.radians(min(_tug_back_deg, 45.0))))
                # Combined-angle cap: the tug's total
                # horizontal/vertical angle is capped at 45deg by scaling back+side
                # proportionally; the effective angle is logged.
                _h_comb = _back_m * _rad_h_tug[:2] + _tug_side_dir
                _h_norm = float(np.linalg.norm(_h_comb))
                _eff_deg = float(np.degrees(np.arctan2(_h_norm, float(depth))))
                if _eff_deg > 45.0:
                    _scale = float(depth) * np.tan(np.radians(45.0)) / max(_h_norm, 1e-9)
                    _back_m *= _scale
                    tug_goal[:2] = (grasp[:2] - _tug_side_dir * _scale)
                    _eff_deg = 45.0
                if args_cli.diag and (_tug_caution_active or _eff_deg > 40.0):
                    print(f"[EP {ep}] {nm} TUG-ANGLE eff={_eff_deg:.1f}deg "
                          f"(back={_back_m * 1000:.0f}mm side="
                          f"{float(np.linalg.norm(_tug_side_dir)) * 1000:.0f}mm "
                          f"depth={depth * 1000:.0f}mm)")
                tug_goal_back = tug_goal.copy()
                tug_goal_back[:3] = tug_goal_back[:3] - _back_m * _rad_h_tug
                if _screened_rung is not None and abs(depth - float(_screened_rung[0])) < 1e-9:
                    _sp = float(_screened_rung[1])
                    _tcap = float(getattr(args_cli, "wrist_excursion_max_rad", 0.0) or 0.0)
                    _q_s = _pitch_candidates(_tug_base_quat, yaw_a, pitches_deg=(_sp,))[0]
                    tj, _tinfo = _tug_line(q_queue(), tug_goal_back, _q_s, qmin6_np, qmax6_np,
                                           f"{nm}:tug", cap=_tcap, validator=scene.line_validator)
                    _lab = (f"TUG_SCREEN({depth:.3f},{_tug_back_deg:.0f}deg,-{_back_m*1000:.0f}mm,"
                            f"pitch{_sp:+.0f})")
                    if tj is not None:
                        print(f"[plan {_lab}] status=ok n_wp={_tinfo['n_wp']} "
                              f"j4=[{_tinfo['j4'][0]:+.2f},{_tinfo['j4'][1]:+.2f}] "
                              f"j6=[{_tinfo['j6'][0]:+.2f},{_tinfo['j6'][1]:+.2f}] "
                              f"pull_side={_tinfo['pull_horizontal_m'] * 1000:.1f}mm "
                              f"fk_end={np.round(_tinfo['fk_end'], 4)} goal={np.round(tug_goal_back, 4)}",
                              flush=True)
                    else:
                        print(f"[plan {_lab}] status=plan_failed reason={_tinfo} -> stock rungs "
                              f"from {depth:.3f} down", flush=True)
                if tj is None:
                    tj = _tplan(tug_goal_back, cand_tug_primary,
                                f"TUG_BACK({depth:.3f},{_tug_back_deg:.0f}deg,-{_back_m*1000:.0f}mm)")
                if tj is None and cand_tug_fallback:
                    tj = _tplan(tug_goal_back, cand_tug_fallback, f"TUG_BACK_WIDE({depth:.3f})")
                if tj is not None:
                    tug_goal = tug_goal_back
                    if not _tug_back_used:
                        _tug_back_used = True
                        if args_cli.diag:
                            print(f"[EP {ep}] {nm} TUG angled BACK {_tug_back_deg:.0f}deg "
                                  f"(-{_back_m*1000:.0f}mm -radial @ depth {depth*1000:.0f}mm)")
            if tj is None and not _tug_caution_active:
                # Vertical fallback forbidden under caution: with a below/touching mate, a straight-down
                # pull at this depth drags through the mate's zone, so if the angled plan fails try the
                # next shallower rung instead, never the vertical.
                tj = _tplan(tug_goal, cand_tug_primary, f"TUG({depth:.3f})")
                if tj is None and cand_tug_fallback:
                    tj = _tplan(
                        tug_goal,
                        cand_tug_fallback,
                        f"TUG_WIDE({depth:.3f})",
                    )
            if tj is not None:
                tug_planned = True
                _MATE_TRIP[0] = False
                _tug_det, _ = exec_seg(
                    tj,
                    GRIP_CLOSE,
                    "TUG",
                    check_detach=nm,
                    stride=args_cli.tug_stride,
                    # With a below-mate, stop the pull at detach and leave canopy
                    # clearance to the radial retreat. The lower mate-force limit
                    # provides margin for force slew during the snap.
                    post_detach_m=(0.0 if (_tug_caution_active and _near_name)
                                   else args_cli.post_detach_pull_m),
                    mate_guard=((_near_name, 26.5)
                                if (_tug_caution_active and _near_name) else None),
                )
                if _tug_det or not _MATE_TRIP[0]:
                    break
                # Mate-guard tripped with the target still attached: the pull was
                # loading the neighbour toward its 30N spring, not the target ->
                # retry the next shallower rung (closed-loop, no mm gate involved).
                print(f"[EP {ep}] {nm} TUG retry at shallower rung "
                      f"(mate-guard stopped depth {depth * 1000:.0f}mm)")
                if _near_name is not None:
                    _wait_mate_relax(_near_name, limit_n=25.0, max_frames=24)
                continue
        _track_phase(env, nm, "after_TUG")
        skip_transport = False
        if not tug_planned:
            abort_reason = "tug_unreachable"
            skip_transport = True
            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
        elif nm not in _detached_names() and _rot_failed_discard:
            abort_reason = "rotation_detach_failed"
            skip_transport = True
            clear_pending()
            print(f"[EP {ep}] {nm} {abort_reason} (rot_fallback=discard) -> end episode")
        elif nm not in _detached_names():
            if abort_reason is None:
                abort_reason = "detach_failed"
                skip_transport = True
                print(f"[EP {ep}] {nm} {abort_reason} after TUG (+fallback) -> end episode")
        # --- PHASE 11/14 - TRANSIT - retreat, SETTLE, ROTATE, BASKET_APPROACH (or the skip_basket branch) ---
        # No lift-up (return to HOME from the detach position). The SETTLE
        # retract below pulls the arm straight back to the tucked HOME.
        # Via-HOME transport (don't rake the hedge): SETTLE the extended arm into
        # the tucked HOME at the apple azimuth (in-plane fold), ROTATE j1 to the
        # basket azimuth while tucked (small safe arc), then extend radially to a
        # safe pose above the basket. Pitch changes happen there until the rim is
        # visible; descent and retreat then stay vertical at fixed orientation.
        in_bucket = False
        if (_skip_basket_this_ep and abort_reason is None and not skip_transport
                and nm in _detached_names() and picks == pick_limit - 1):
            # --skip_basket_last_prob: the carry/basket/release/home tail is a large, methodical
            # share of the frames; on a fraction of episodes the last pick ends right after detach
            # (+short recorded hold) so the phase mix tilts toward the decision-rich approach/grasp.
            # Keep gates below treat this pick as successful-if-detached and waive home_ok/step-ratio
            # for it.
            skip_basket_done = nm
            skip_transport = True
            flush_section()   # run any pending legs, stop cleanly
            _hold = max(1, int(args_cli.skip_basket_hold))
            # tag starts with SETTLE -> phase 8 (carry family), no "BASKET" substring
            exec_seg(np.repeat(anchor_arm()[None, :], _hold, axis=0), GRIP_CLOSE,
                     "SETTLE_SKIP_END", fast=True, end_settle_override=0)
            print(f"[EP {ep}] SKIP-BASKET last pick {nm}: episode ends after detach "
                  f"(+{_hold}f hold); success criterion for this pick = detached")
        if not skip_transport:
            _bdh = args_cli.basket_drop_height + (
                float(jit_rng.uniform(0.0, args_cli.basket_jitter_m)) if args_cli.basket_jitter_m > 0.0 else 0.0)
            # Only height is jittered. The scene's forward offset (0 on hedge_v1, 2 cm
            # on hedge_v2) moves the basket approach/release toward the hedge to add
            # clearance from the rear support. The shifted target must stay inside the rim.
            _basket_offset = _basket_forward_offset_m(scene)
            drop_r, meta = _bucket_drop_target_r(env, _bdh, forward_offset_m=_basket_offset)
            if drop_r is not None and _basket_offset:
                print(f"[EP {ep}] {nm} V2 basket target +{_basket_offset * 100:.1f}cm "
                      f"toward hedge: world={meta['bucket_drop_world']}")
            if drop_r is None:
                abort_reason = "no_basket_target"
                clear_pending()
                print(f"[EP {ep}] {nm} {abort_reason} ({meta}) -> end episode")
            else:
                if args_cli.basket_obstacle and not _BASKET_OBS_SUSPENDED[0]:
                    _BASKET_OBS_SUSPENDED[0] = True   # basket legs start at the basket
                    push_obs()
                yaw_b = float(np.arctan2(drop_r[1], drop_r[0]))
                # tuck @ apple azimuth; a grasp candidate's entry azimuth is not the fruit's
                home_a = np.concatenate([[yaw_a if _family is None else _family_yaw], HOME_J2345])
                home_b = np.concatenate([[yaw_b], HOME_J2345])   # tuck @ basket azimuth
                # Before folding to the tuck, pull the
                # detached apple straight back (-radial, constant height) out of the canopy so
                # the joint-fold below does not rise through a vertical stack and rake the apples
                # above. Retreating to a lower R puts the fold path inside (nearer base than) the
                # upper apples. If the retreat pose is unreachable, use the direct fold.
                if float(args_cli.post_detach_retreat_m) > 0.0:
                    _ret_pos, _ret_quat = _section_start_pose()
                    # The goal orientation of the retreat. _section_start_pose() returns the reset
                    # quaternion (an approximation that holds for its other caller, which only slerps from
                    # it). Used as a goal it asks the wrist to leave the grasp orientation while backing
                    # out of the canopy, and at j5~0 that is a j4/j6 branch change (a roll the j6 pin
                    # below would then have to undo). --tune retreat_hold_orientation (default on) makes
                    # the retreat a pure translation: the goal quaternion is the planner's own FK of the
                    # queued pose, i.e. exactly where the wrist is.
                    if bool(getattr(args_cli, "retreat_hold_orientation", False)):
                        try:
                            _fk = cli.fk(q_queue())
                            _jm = str(cli.ready.get("jmode", "identity"))
                            if _fk.get("ok") and _jm in _fk and _fk[_jm].get("quat") is not None:
                                _ret_quat = np.asarray(_fk[_jm]["quat"], dtype=np.float64)
                        except Exception as _e:
                            if args_cli.diag:
                                print(f"[EP {ep}] {nm} retreat: FK quat unavailable "
                                      f"({type(_e).__name__}) -> reset quat", flush=True)
                    _rad_h = np.array([np.cos(yaw_a), np.sin(yaw_a), 0.0])
                    _retreat_r = np.asarray(_ret_pos, dtype=np.float64) - float(
                        args_cli.post_detach_retreat_m) * _rad_h   # -radial, same z
                    # Use a straight retreat to keep the wrist branch fixed along the path. A 12 cm
                    # constant-orientation -radial translation is exactly what the warm-started
                    # per-waypoint straight IK does with zero branch wander; cuRobo has no obstacle
                    # advantage here (apple cuboids off by design).
                    _rtj = _straight_ik_line(
                        _retreat_r, _ret_quat, 12, np.zeros(3), anchor_arm(),
                        qmin6_np, qmax6_np, tag=f"{nm}:retreat",
                        gimbal_anchor_twist_rad=float(args_cli.gimbal_anchor_twist_rad), validator=scene.line_validator)
                    # Shorten before handing it to cuRobo. The straight line keeps the wrist branch
                    # fixed; cuRobo does not, and on this leg it can pick a different branch and swing
                    # j4 by tens of degrees, which SETTLE immediately undoes (it goes back to the
                    # neutral branch). The retreat only has to clear the canopy before the fold, so a
                    # shorter one that holds the branch beats a full-length one that swings the wrist.
                    # cuRobo still catches the case where no length works, so the canopy clearance is
                    # never dropped.
                    _ret_full_m = float(args_cli.post_detach_retreat_m)
                    if _rtj is None:
                        for _frac in (0.75, 0.5, 0.3):
                            _short_r = np.asarray(_ret_pos, dtype=np.float64) - (
                                _ret_full_m * _frac) * _rad_h
                            _rtj = _straight_ik_line(
                                _short_r, _ret_quat, 12, np.zeros(3), anchor_arm(),
                                qmin6_np, qmax6_np, tag=f"{nm}:retreat{int(_frac*100)}",
                                gimbal_anchor_twist_rad=float(args_cli.gimbal_anchor_twist_rad), validator=scene.line_validator)
                            if _rtj is not None:
                                _retreat_r = _short_r
                                if args_cli.diag:
                                    print(f"[EP {ep}] {nm} RETREAT shortened to "
                                          f"{_ret_full_m * _frac * 1000:.0f}mm to hold the "
                                          f"wrist branch (full length needed cuRobo)")
                                break
                    _ret_curobo = _rtj is None
                    # Wrist-neutral two-pass ladder (on-radial -radial pull): pass 1 forces the
                    # minimal-|j4|+|j6| IK branch so the carry starts j4~0 (feeds a neutral SETTLE),
                    # pass 2 re-runs soft if no neutral plan exists. Gates like the pick legs.
                    _wn_ret = bool(args_cli.wrist_neutral_gross)
                    if _rtj is None:
                        for _wn_pass in _wn_pass_list(_wn_ret, 0.0, 0.0):
                            _rtj = plan(_retreat_r, [_ret_quat], "RETREAT",
                                        step=args_cli.transit_step_rad, wrist_neutral=_wn_pass)
                            if _rtj is not None:
                                break
                    # Preserve an anchored straight-IK result because its regularized
                    # six-DOF solve may use compensating j4/j6 motion to hold the pose.
                    # Without that anchor, keep j6 at the detach value so the near-gimbal
                    # retreat does not acquire an arbitrary tool-roll branch.
                    _anchored = (float(args_cli.gimbal_anchor_twist_rad) > 0.0
                                 and abs(float(anchor_arm()[4]))
                                 < float(args_cli.gimbal_anchor_twist_rad))
                    if (_rtj is not None and not _ret_curobo
                            and bool(args_cli.wrist_neutral_gross) and not _anchored):
                        _rtj = np.asarray(_rtj, dtype=np.float64).copy()
                        _rtj[:, 5] = float(anchor_arm()[5])
                    if _rtj is not None and _ret_curobo and bool(args_cli.wrist_neutral_gross):
                        # Backstop: RETREAT holds the grasp EE orientation, which at the pulled-back radial
                        # pose can still admit a twisted-j6 IK branch (wrist gimbal-degenerate at j5~0) if the
                        # neutral ladder fell through to plain. j6 is a roll about the tool approach axis, so
                        # pinning it to the detach value keeps the -radial TCP path identical while holding
                        # the wrist level through the carry (gripper closed on the apple; the wrist ego-cam
                        # stays coherent).
                        _rtj = np.asarray(_rtj, dtype=np.float64).copy()
                        _rtj[:, 5] = float(anchor_arm()[5])
                    if _rtj is not None:
                        queue_leg(_rtj, GRIP_CLOSE, "RETREAT")
                        if args_cli.diag:
                            print(f"[EP {ep}] {nm} post-detach RETREAT "
                                  f"{float(args_cli.post_detach_retreat_m) * 1000:.0f}mm -radial "
                                  f"(clear canopy before fold)")
                    elif args_cli.diag:
                        print(f"[EP {ep}] {nm} post-detach retreat unreachable -> direct fold")
                # SECTION C: buffer the carrying transit so
                # SETTLE->ROTATE->BASKET_APPROACH is one continuous spline.
                _tr_real = bool(getattr(args_cli, "transport_real", False))
                q_nom_b = _aligned_quat(ee_q_base, yaw_b)
                approach_r = drop_r.copy()
                approach_r[2] += max(0.0, float(args_cli.transport_approach_height_m if _tr_real
                                                else args_cli.basket_approach_height))
                _basket_regular = bool(args_cli.basket_regular_deposit)
                if _basket_regular:
                    # Regular centred deposit: the orientation is part of the
                    # Cartesian goal, not a joint pin applied after IK, with its
                    # nominal pitch and small reach fallback candidates.
                    # transport_real: the tool transport_release_pitch_deg down at the deposit;
                    # grasp_ee_pitch_rad (1.3) is the regular deposit's 20 deg down, the
                    # absolute pitch falls as the tool tips further down.
                    _dep_pitch = (float(args_cli.grasp_ee_pitch_rad)
                                  - (np.radians(float(args_cli.transport_release_pitch_deg) - 20.0) if _tr_real else 0.0))
                    carry_quats, _carry_rel = _regular_basket_quats(yaw_b, _dep_pitch)
                else:
                    carry_quats, _carry_rel = _basket_carry_quats(
                        q_nom_b,
                        yaw_b,
                        approach_r,
                        drop_r,
                        args_cli.grasp_ee_pitch_rad,
                    )
                if args_cli.diag:
                    print(f"[basket carry] rel={_carry_rel:.0f}deg "
                          f"(regular={_basket_regular}; drop_r={np.round(drop_r, 3)})")
                # --- transport like the real operator (--tune transport_real) ----------------
                # One FOLD_TURN leg: joint-linear from the retreat pose to the real fold (j2 -88 u,
                # j3 +97 u), j1 turning to the basket on the way, j4/j6 to neutral, j5 straight to
                # the value the deposit needs (the IK of the approach pose), so j5 moves once. The
                # leg is checked against the planner world (never closer than its start or the
                # margin) and the carried fruit against the live fruit (sphere on sphere along the
                # path); should either refuse, the SETTLE + ROTATE legs run instead (logged).
                _tr_done = False
                if _tr_real:
                    from grasp_families import transport_fold_pose
                    _q_now = q_queue()
                    _q_guess = transport_fold_pose(yaw_b, float(_q_now[4]))
                    _q_app, _app_why = _ik_pose(approach_r, carry_quats[0], _q_guess, qmin6_np, qmax6_np)
                    _j5_dep = float(_q_app[4]) if _q_app is not None else float(_q_now[4])
                    _q_fold = np.clip(transport_fold_pose(yaw_b, _j5_dep), qmin6_np, qmax6_np)
                    _tj_fold = np.asarray(_jlin(_q_now, _q_fold, args_cli.transit_step_rad), dtype=np.float64)
                    _tr_ok, _tr_why = _transport_leg_ok(_tj_fold, nm)
                    if _tr_ok:
                        queue_leg(_tj_fold, GRIP_CLOSE, "FOLD_TURN",
                                  speed_scale=float(args_cli.transport_speed_scale))
                        _tr_done = True
                    print(f"[EP {ep}] {nm} TRANSPORT_REAL fold+turn {'ok' if _tr_ok else 'refused: ' + str(_tr_why) + ' -> SETTLE/ROTATE legs'} "
                          f"j5_dep={np.degrees(_j5_dep):+.0f}deg (ik {'ok' if _q_app is not None else _app_why}) "
                          f"n_wp={len(_tj_fold)}", flush=True)
                if not _tr_done:
                    queue_leg(_jlin(q_queue(), home_a, args_cli.transit_step_rad), GRIP_CLOSE, "SETTLE")
                    queue_leg(_jlin(q_queue(), home_b, args_cli.transit_step_rad), GRIP_CLOSE, "ROTATE")
                # BASKET_APPROACH defines the drop wrist used by the j5-only
                # descent. Use a soft wrist-minimum plan and pin j4/j6 below so
                # the fixed basket target receives a repeatable neutral pose.
                _basket_passes = (["soft", False] if bool(args_cli.wrist_neutral_gross) and not _basket_regular
                                  else [False])
                tj_approach = None
                selected_basket_quat = carry_quats[0]
                # A goal set does not identify which orientation cuRobo reached.
                # In regular mode choose one candidate per request and retain it
                # for both descent and exit, so those legs do not change pitch.
                _basket_goal_sets = ([[q] for q in carry_quats] if _basket_regular
                                     else [carry_quats])
                for _basket_goals in _basket_goal_sets:
                    for _wn_pass in _basket_passes:
                        tj_approach = plan(
                            approach_r,
                            _basket_goals,
                            "BASKET_APPROACH",
                            step=args_cli.basket_step_rad,
                            wrist_neutral=_wn_pass,
                        )
                        if tj_approach is not None:
                            selected_basket_quat = _basket_goals[0]
                            break
                    if tj_approach is not None:
                        break
                if _basket_regular and tj_approach is not None and args_cli.diag:
                    print(f"[basket regular] yaw_deg={np.degrees(yaw_b):.3f} "
                          f"quat={np.round(selected_basket_quat, 7).tolist()} "
                          "same orientation for approach/descent/exit")
                if (tj_approach is not None and bool(args_cli.wrist_neutral_gross)
                        and not _basket_regular):
                    # Pin the drop wrist to j4=j6=0. j6 rotates about the tool
                    # axis and j4's TCP shift remains inside the basket footprint;
                    # j5 retains the descent pitch.
                    tj_approach = np.asarray(tj_approach, dtype=np.float64).copy()
                    tj_approach[:, 3] = 0.0                    # j4 (wrist yaw)  -> neutral
                    tj_approach[:, 5] = 0.0                    # j6 (tool roll)  -> neutral
                if tj_approach is not None:
                    queue_leg(tj_approach, GRIP_CLOSE, "BASKET_APPROACH")
                    # SECTION C stop: the guarded vertical descend + RELEASE begins
                    # here. Flush the transit spline, then read the carry baseline.
                    flush_section()
                    # --- PHASE 12/14 - DROP - basket visual gate, descend, hold/release, retreat, return home ---
                    _track_phase(env, nm, "after_TRANSIT")
                    basket_wrist_force_baseline_n = float(
                        get_wrist_palm_contact_force(env)
                    )
                    basket_guard_kwargs = {
                        "wrist_force_limit": args_cli.basket_wrist_force_max_n,
                        "wrist_force_baseline_n": basket_wrist_force_baseline_n,
                        "wrist_force_ignore_steps": args_cli.basket_wrist_force_ignore_steps,
                        "wrist_force_consecutive_steps":
                            args_cli.basket_wrist_force_consecutive_steps,
                    }
                    motion_guard.update({
                        "wrist_force_n": 0.0,
                        "wrist_force_baseline_n": basket_wrist_force_baseline_n,
                        "wrist_force_excess_n": 0.0,
                        "tag": None,
                    })
                    if args_cli.diag:
                        print(
                            f"[basket guard] carry baseline="
                            f"{basket_wrist_force_baseline_n:.1f}N "
                            f"excess_limit={args_cli.basket_wrist_force_max_n:.1f}N "
                            f"consecutive={args_cli.basket_wrist_force_consecutive_steps}"
                        )
                    rim_diag = {"visible": 0, "samples": []}
                    if args_cli.basket_visual_pitch:
                        rim_diag = _camera_world_points_visible(
                            env,
                            meta.get("bucket_rim_world", []),
                            camera=args_cli.wrist_retarget_camera,
                            occ_margin=args_cli.basket_rim_occlusion_margin,
                        )
                        print(
                            f"[basket rim] initial visible={rim_diag['visible']}/"
                            f"{len(rim_diag['samples'])}"
                        )
                        if args_cli.diag:
                            print(f"[basket rim diag] {rim_diag['samples']}")
                        pitch_values = np.arange(
                            float(args_cli.basket_pitch_start_deg),
                            float(args_cli.basket_pitch_end_deg) + 0.5 * float(args_cli.basket_pitch_step_deg),
                            max(0.1, float(args_cli.basket_pitch_step_deg)),
                        )
                        for pitch_deg in pitch_values:
                            if int(rim_diag["visible"]) >= int(args_cli.basket_rim_min_visible):
                                break
                            pitch_quat = _pitch_candidates(
                                q_nom_b,
                                yaw_b,
                                pitches_deg=(float(pitch_deg),),
                            )[0]
                            tj_pitch = plan(
                                approach_r,
                                [pitch_quat],
                                f"BASKET_PITCH({pitch_deg:.0f})",
                                step=args_cli.basket_step_rad,
                            )
                            if tj_pitch is None:
                                continue
                            exec_seg(
                                tj_pitch,
                                GRIP_CLOSE,
                                f"BASKET_PITCH_{pitch_deg:.0f}",
                                fast=False,
                                **basket_guard_kwargs,
                            )
                            if motion_guard["tag"] is not None:
                                break
                            selected_basket_quat = pitch_quat
                            rim_diag = _camera_world_points_visible(
                                env,
                                meta.get("bucket_rim_world", []),
                                camera=args_cli.wrist_retarget_camera,
                                occ_margin=args_cli.basket_rim_occlusion_margin,
                            )
                            print(
                                f"[basket rim] pitch={pitch_deg:.0f}deg "
                                f"visible={rim_diag['visible']}/{len(rim_diag['samples'])}"
                            )
                            if args_cli.diag:
                                print(f"[basket rim diag] {rim_diag['samples']}")
                    rim_ready = (
                        not args_cli.basket_visual_pitch
                        or int(rim_diag["visible"]) >= int(args_cli.basket_rim_min_visible)
                    )
                    if motion_guard["tag"] is not None:
                        abort_reason = _basket_wrist_collision_reason(motion_guard)
                        print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    elif not rim_ready:
                        abort_reason = (
                            f"basket_rim_not_visible visible={rim_diag['visible']}/"
                            f"{args_cli.basket_rim_min_visible}"
                        )
                        print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                    else:
                        # Primary: single-joint j5 descent: pitch only j5 to lower the apple into the
                        # basket; j1..j4, j6 stay at the carry pose (the gripper leaves the level posture).
                        # Runs as one cap-speed joint sweep; falls back to the cuRobo Cartesian vertical if
                        # the j5 solve can't reach the depth. The wrist orientation is otherwise fixed for
                        # the complete in/out motion, restored above the rim.
                        tj_drop = None
                        descend_j5_only = False
                        _desc_frac = 0.5
                        if args_cli.basket_j5_descent and not _basket_regular:
                            _q_app = anchor_arm()
                            # Pile-adaptive depth releases lower as the pile grows (depth fraction 0.5 ->
                            # up to 0.68 of the approach height, a shorter fall); empty/1-apple unchanged.
                            # The wrist force guard on this leg still protects the rim.
                            _pile_n = len(_bucket_names())
                            _desc_frac = min(0.5 + 0.06 * max(0, _pile_n - 1), 0.68)
                            if _desc_frac > 0.5:
                                print(f"[EP {ep}] BASKET_DESCEND pile-adaptive: {_pile_n} in "
                                      f"bucket -> depth frac {_desc_frac:.2f}")
                            tj_drop, _j5_info = _j5_only_descent_waypoints(
                                _q_app,
                                # j5 rotates half: staying higher in the basket is fine ->
                                # half the descent depth = ~half the j5 pitch = smaller TCP arc,
                                # so the wrist stays clear of the basket rim.
                                float(approach_r[2] - drop_r[2]) * _desc_frac,
                                _effective_motion_step_rad(args_cli.basket_step_rad),
                            )
                            descend_j5_only = tj_drop is not None
                            if args_cli.diag or not descend_j5_only:
                                print(f"[BASKET_DESCEND j5-only] "
                                      f"{'ok' if descend_j5_only else 'FALLBACK->curobo'} {_j5_info}")
                        if tj_drop is None:
                            tj_drop = plan(
                                drop_r,
                                [selected_basket_quat],
                                "BASKET_DESCEND",
                                step=args_cli.basket_step_rad,
                            )
                        if tj_drop is not None:
                            exec_seg(
                                tj_drop,
                                GRIP_CLOSE,
                                "BASKET_DESCEND",
                                fast=False,
                                retime_at_cap=True,
                                **basket_guard_kwargs,
                            )
                            _tcp_in_cavity = False
                            if motion_guard["tag"] is not None:
                                # Distinguish pile contact from a rim collision:
                                # TCP inside the cavity footprint means release;
                                # on the rim ring = a real hook -> abort.
                                try:
                                    from piper_harvest_lab.apple_utils import (
                                        point_in_bucket_cavity_xy)
                                    _tcp_w = env.unwrapped.scene["ee_frame"].data \
                                        .target_pos_w[0, 0].detach().cpu().numpy()
                                    _tcp_in_cavity = bool(point_in_bucket_cavity_xy(
                                        _apple_base_cfg(), _tcp_w))
                                except Exception:
                                    _tcp_in_cavity = False
                            if motion_guard["tag"] is not None and not _basket_regular and (
                                    _desc_frac > 0.5 or _tcp_in_cavity):
                                # Pile contact during an intentionally deeper descent
                                # is the release point, not a rim collision.
                                print(f"[EP {ep}] {nm} BASKET_DESCEND pile touch "
                                      f"({motion_guard['wrist_force_excess_n']:.1f}N) "
                                      f"-> release here")
                                motion_guard.update({"tag": None})
                            elif motion_guard["tag"] is not None:
                                abort_reason = _basket_wrist_collision_reason(motion_guard)
                                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                            elif args_cli.basket_pre_release_hold > 0:
                                exec_seg(
                                    np.repeat(
                                        anchor_arm()[None, :],
                                        int(args_cli.basket_pre_release_hold),
                                        axis=0,
                                    ),
                                    GRIP_CLOSE,
                                    "BASKET_HOLD",
                                    fast=True,
                                    end_settle_override=0,
                                    **basket_guard_kwargs,
                                )
                            if motion_guard["tag"] is not None and abort_reason is None and not _basket_regular \
                                    and (_desc_frac > 0.5 or _tcp_in_cavity):
                                # pile touch during the pre-release hold: same as above.
                                print(f"[EP {ep}] {nm} BASKET_HOLD pile touch "
                                      f"({motion_guard['wrist_force_excess_n']:.1f}N) "
                                      f"-> release here")
                                motion_guard.update({"tag": None})
                            if motion_guard["tag"] is not None and abort_reason is None:
                                abort_reason = _basket_wrist_collision_reason(motion_guard)
                                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                            if abort_reason is None:
                                _track_phase(env, nm, "after_BASKET")
                                exec_seg(
                                    np.repeat(
                                        anchor_arm()[None, :],
                                        args_cli.release_steps,
                                        axis=0,
                                    ),
                                    GRIP_OPEN,
                                    "RELEASE",
                                    fast=True,
                                    bucket_watch=nm,
                                )
                                _track_phase(env, nm, "after_RELEASE")
                                in_bucket = (
                                    nm in bucket_seen_ever
                                    or nm in _bucket_names()
                                )
                                if descend_j5_only:
                                    # Reverse the single-joint j5 sweep: RELEASE held the arm at tj_drop[-1]
                                    # (== anchor_arm()), so ascending back up the same j5 arc restores the
                                    # exact approach pose (j1..j4,j6 unchanged).
                                    tj_retreat = np.asarray(
                                        tj_drop, dtype=np.float64)[::-1].copy()
                                else:
                                    tj_retreat = plan(
                                        approach_r,
                                        [selected_basket_quat],
                                        "BASKET_RETREAT",
                                        step=args_cli.basket_step_rad,
                                    )
                                if tj_retreat is None:
                                    abort_reason = "basket_retreat_unreachable"
                                    clear_pending()
                                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                                else:
                                    # SECTION D: buffer the retreat (carryover=True so its frames count for
                                    # this pick). With the default (no basket_visual_pitch) it stays pending
                                    # and flows retreat->return->next-approach as one spline. After a
                                    # pile-adaptive deep release the empty open gripper may brush the mound or
                                    # rim while climbing back, which is benign: don't arm the wrist guard on
                                    # this exit leg.
                                    _ret_guard = {} if _desc_frac > 0.5 else basket_guard_kwargs
                                    # Keep the hand open while lifting out of the basket; the empty-hand
                                    # transit close starts on the next (settle/rotate) legs, clear of the basket.
                                    queue_leg(tj_retreat, GRIP_OPEN, "BASKET_RETREAT",
                                              carryover=True, bucket_watch=nm,
                                              **_ret_guard)
                                    if args_cli.basket_visual_pitch:
                                        # pitch-raise needs the realized retreat pose:
                                        # flush the retreat now, then rotate the wrist up.
                                        sec = flush_section()
                                        in_bucket = (in_bucket or nm in bucket_seen_ever
                                                     or nm in _bucket_names())
                                        if sec["guard_tag"] is not None:
                                            abort_reason = _basket_wrist_collision_reason(motion_guard)
                                            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                                        else:
                                            tj_raise = plan(
                                                approach_r,
                                                carry_quats,
                                                "BASKET_PITCH_RAISE",
                                                step=args_cli.basket_step_rad,
                                            )
                                            if tj_raise is None:
                                                abort_reason = "basket_pitch_raise_unreachable"
                                                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                                            else:
                                                exec_seg(
                                                    tj_raise,
                                                    _transit_grip(),
                                                    "BASKET_PITCH_RAISE",
                                                    fast=False,
                                                )
                                    if abort_reason is None:
                                        # Queue the empty-hand return without holds so retreat->return->next
                                        # approach retimes as one spline. Intermediate picks leave it pending
                                        # (flushed at the next pick's GRASP); the last pick flushes now + does
                                        # the genuine final-HOME hold.
                                        home_target_post = queue_return(
                                            yaw_b, "POST_RELEASE", bucket_watch=nm,
                                            carryover=True)
                                        more_picks = (picks + 1 < pick_limit) and any(
                                            n not in _detached_names() and n not in _bucket_names()
                                            for n, _, _ in _apples_sorted(env, scene)
                                        )
                                        if not more_picks:
                                            sec = flush_section()
                                            in_bucket = (in_bucket or nm in bucket_seen_ever
                                                         or nm in _bucket_names())
                                            if sec["guard_tag"] is not None:
                                                abort_reason = _basket_wrist_collision_reason(motion_guard)
                                                print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                                            else:
                                                _home_err_after_pick = finish_home_hold(
                                                    home_target_post, "POST_RELEASE")
                                                if _home_err_after_pick > args_cli.home_tol:
                                                    abort_reason = "home_return_failed"
                                                    print(f"[EP {ep}] {nm} {abort_reason} "
                                                          f"err={_home_err_after_pick:.3f} -> end episode")
                        else:
                            abort_reason = "basket_descend_unreachable"
                            print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
                else:
                    abort_reason = "basket_approach_unreachable"
                    clear_pending()
                    print(f"[EP {ep}] {nm} {abort_reason} -> end episode")
        # --- PHASE 13/14 - PICK BOOKKEEPING - outcome, frame accounting, apple record, abort or retarget ---
        if args_cli.basket_obstacle and _BASKET_OBS_SUSPENDED[0]:
            _BASKET_OBS_SUSPENDED[0] = False   # re-arm the basket cube for the next pick
            push_obs()
        detached = nm in _detached_names()
        apple_z1 = float(_apple_world(env, nm)[2])
        print(f"[EP {ep}] {nm} RESULT detached={detached} in_bucket={in_bucket} "
              f"apple_z {apple_z0:.3f}->{apple_z1:.3f} (Δ={apple_z1-apple_z0:+.3f}) steps={ep_steps}")
        picks += 1
        if in_bucket:
            bucketed += 1
        dsteps = ep_steps - prev_ep_steps; prev_ep_steps = ep_steps
        # The section flushed at this pick's GRASP also executed the previous
        # pick's deferred return (retreat->return). Re-attribute those frames to
        # the previous pick so per-apple durations stay comparable (step_ratio).
        dsteps -= section_carryover
        if per_apple_steps:
            per_apple_steps[-1] += section_carryover
        per_apple_steps.append(dsteps)
        apple_records.append({
            "name": nm, "root_robot": root_r.tolist(), "radius": float(rad),
            # --tune single_arc_visibility: outcome of the framing constraint on the curve
            # that was chosen. None = constraint off, or a pick without a single arc.
            "framing": _pick_framing.get(nm),
            # Fruit-geometry source: "apple" uses the calibrated apple model;
            # "measured" uses dimensions read from a non-apple prim.
            "fruit_model": _fruit_geometry(nm)[2],
            "fruit_pivot_to_centre_m": float(_apple_pivot_to_centre(nm)),
            "clear_side_shift_m": _clear_side_shift.tolist(),
            "corridor_final_m": float(_final_margin) if np.isfinite(_final_margin) else None,
            "corridor_radial_final_m": (float(_radial_final_margin)
                                        if np.isfinite(_radial_final_margin) else None),
            "yaw_deg": float(np.degrees(yaw_a)), "pregrasp": pregrasp.tolist(),
            "grasp": grasp.tolist(), "detached": bool(detached), "in_bucket": bool(in_bucket),
            "grasp_pitch_target_rad": float(gp_target),
            "grasp_pitch_actual_rad": float(realized_grasp_pitch),
            "grasp_axis_tilt_preferred_deg": float(preferred_grasp_axis_tilt_deg),
            "grasp_axis_tilt_target_deg": float(grasp_axis_tilt_target_deg),
            "grasp_axis_tilt_actual_deg": float(realized_grasp_axis_tilt_deg),
            "grasp_axis_tilt_fallback": bool(grasp_axis_tilt_fallback),
            "grasp_height_offset_m_effective": float(
                grasp_height_offset_effective_m
            ),
            "grasp_height_r_effective": float(grasp_height_r_effective),
            "grasp_height_upper_guard": upper_neighbor_guard,
            "grasp_forward_effective_m": float(grasp_forward_effective_m),
            "far_low_shoulder_guard": bool(far_low_shoulder_guard),
            "retargets": int(retarget_chain),
            "ego_visible_frames": int(pick_ego.get("visible", 0)) if pick_ego is not None else 0,
            "ego_good_frames": int(pick_ego.get("good", 0)) if pick_ego is not None else 0,
            "ego_min_center_err": float(pick_ego.get("min_center_err", float("inf"))) if pick_ego is not None else float("inf"),
            "apple_z0": float(apple_z0), "apple_z1": float(apple_z1), "steps": int(dsteps)})
        if scene.grasp is not None:
            # Which grasp this pick used; root_robot is then the native reference.
            apple_records[-1]["grasp_family"] = (None if _family is None else
                                                 [*_family, float(grasp_forward_effective_m)])
        if _rot_record is not None:
            # detach by rotation: what was drawn and whether the stem let go during the turn
            apple_records[-1]["detach_rot"] = _rot_record
        if abort_reason:
            print(f"[EP {ep}] {nm} abort={abort_reason} -> end episode")
            break
        if not detached:
            # Tug failed to break the stem -> this pick is lost; abandon the episode.
            abort_reason = "detach_failed"
            print(f"[EP {ep}] {nm} detach_failed -> end episode"); break
        retarget_chain = 0
        retarget_forbidden = set()

    # --- PHASE 14/14 - EPISODE EPILOGUE - deferred legs, basket recount, quality gate, audit, save/discard ---
    # Deferred return legs may still be pending when the pick loop exits (e.g.
    # remaining==[] break before the next approach consumed them). Execute them on
    # success paths so the episode really ends at home + attribute the frames to the
    # last pick; drop them on aborts (episode discarded, env.reset() re-homes).
    if abort_reason:
        clear_pending()
    elif pending_legs:
        _sec_tail = flush_section()
        if per_apple_steps and _sec_tail["steps"]:
            per_apple_steps[-1] += int(_sec_tail["steps"])
        if _sec_tail["guard_tag"] is not None:
            # A wrist collision on a deferred (last-pick) return leg must not be
            # silently kept -> abort so the keep-gate discards the episode.
            abort_reason = _basket_wrist_collision_reason(motion_guard)
            print(f"[EP {ep}] {abort_reason} (deferred leg) -> discard episode")

    # The bucket detector is an instantaneous center-in-derived-volume check,
    # not a latched "entered the basket" event. For dataset keep, the default
    # latches success once an apple is seen in-bucket after RELEASE; the final
    # recount is kept as a strict diagnostic mode.
    # skip_basket omits the bucket-settle leg because the episode ends while
    # holding the apple at the hedge.
    if args_cli.bucket_settle > 0 and skip_basket_done is None:
        bucket_settle_target = _sample_episode_home_target(
            q_step0, jit_rng, qmin6_np, qmax6_np, "BUCKET_SETTLE")
        exec_seg(
            np.repeat(bucket_settle_target[None, :], args_cli.bucket_settle, axis=0),
            _transit_grip(),
            "BUCKET_SETTLE",
            fast=True,
        )
    _final_bucket = _bucket_names()
    _ever_bucket = (
        {r["name"] for r in apple_records if bool(r.get("in_bucket", False))}
        | set(bucket_seen_ever)
    )
    _success_bucket = (_ever_bucket | set(_final_bucket)) if args_cli.bucket_success_mode == "ever" else set(_final_bucket)
    if args_cli.bucket_success_mode == "ever":
        _final_missing = sorted(_ever_bucket - set(_final_bucket))
        if _final_missing:
            print(f"[EP {ep}] bucket_success=ever final_missing={_final_missing}")
    bucketed = sum(1 for r in apple_records if r["name"] in _success_bucket)
    for r in apple_records:
        r["in_bucket_ever"] = bool(r["name"] in _ever_bucket)
        r["in_bucket_final"] = bool(r["name"] in _final_bucket)
        r["in_bucket"] = bool(r["name"] in _success_bucket)

    # Keep only a clean demo: all apples selected for this episode bucketed +
    # similar per-apple durations + robot ended in the home pose. When
    # --max_apples_per_scene caps the episode, unselected scene apples are not
    # part of the success criterion. Good episodes get a guaranteed end-in-home
    # leg; failed ones keep their real final pose for the JSON.
    # skip_basket: the skipped last pick counts as successful if it detached
    # (it never reaches the bucket by design).
    _skip_ok = 1 if (skip_basket_done is not None) else 0
    all_bucketed = (pick_limit > 0 and len(apple_records) == pick_limit
                    and (bucketed + _skip_ok) == pick_limit)
    # Clean-partial keep (--keep_partial_fallen): the front-first veto + backward tug maximize
    # picks, but a behind apple can still fall on its own when the apple in front of it is
    # tugged off (it was resting against it). Those frames are a realistic partial harvest,
    # not a demo defect. Keep the episode when the entire shortfall is apples that detached
    # without being picked (fell/knocked, never in apple_records, never bucketed): every apple
    # the gripper closed on was bucketed and all scene apples are picked or fallen. A genuine
    # grasp/tug failure still sets abort_reason -> not a clean partial -> still discarded.
    fallen_unpicked = []
    clean_partial = False
    if (args_cli.keep_partial_fallen and not all_bucketed and abort_reason is None
            and motion_guard["tag"] is None):
        _picked_names = {r["name"] for r in apple_records}
        fallen_unpicked = [
            n for n in RED_APPLE_NAMES
            if n in _detached_names() and n not in _picked_names and n not in _success_bucket
        ]
        _every_pick_bucketed = (len(apple_records) >= 1 and bucketed == len(apple_records))
        clean_partial = (
            _every_pick_bucketed
            and bucketed >= max(1, int(args_cli.keep_partial_min_apples))
            and (bucketed + len(fallen_unpicked)) == pick_limit
        )
        if clean_partial:
            print(f"[EP {ep}] CLEAN-PARTIAL keep bucketed={bucketed}/{pick_limit} "
                  f"fallen_unpicked={fallen_unpicked} (behind apple fell on its own)")
    # skip_basket: the truncated last pick is legitimately short -> exclude it
    # from the step-ratio uniformity check.
    _ratio_steps = per_apple_steps[:-1] if (skip_basket_done is not None and per_apple_steps) \
        else per_apple_steps
    steps_ok = (len(_ratio_steps) < 2 or
                max(_ratio_steps) <= args_cli.step_ratio * max(1, min(_ratio_steps)))
    if (abort_reason is None and (all_bucketed or clean_partial) and steps_ok
            and skip_basket_done is None
            and float(np.max(np.abs(read_arm() - q_step0))) > args_cli.home_tol):
        return_home(None, "ENSURE_HOME")
    home_err = float(np.max(np.abs(read_arm() - q_step0)))
    # skip_basket: the episode deliberately ends away from home (holding the apple).
    home_ok = (home_err <= args_cli.home_tol) or (skip_basket_done is not None)
    final_idle_used = False
    # The dwell teaches "the tree is empty, hold still", so it requires a complete,
    # non-truncated harvest with the arm back at home. A clean partial can leave fruit
    # hanging and must not teach the arm to stop in front of a pickable apple.
    if (
        all_bucketed
        and pick_limit == n_apples0     # a truncated episode leaves fruit hanging
        and steps_ok
        and home_ok
        and skip_basket_done is None
        and float(args_cli.final_idle_seconds) > 0.0
        and float(jit_rng.random()) < float(args_cli.final_idle_prob)
    ):
        idle_steps = max(1, int(round(float(args_cli.final_idle_seconds) * sim_fps)))
        final_idle_target = _sample_episode_home_target(
            q_step0, jit_rng, qmin6_np, qmax6_np, "FINAL_IDLE")
        # Use separate move and dwell legs: the move to the sampled pose is retimed,
        # while the repeated hold waypoints are pre-timed so each one remains one tick.
        # Passing identical dwell waypoints through the motion retimer would compress
        # them to the minimum-duration stationary segment.
        exec_seg(
            final_idle_target[None, :],
            _transit_grip(), "FINAL_IDLE_REACH",
            fast=True, end_settle_override=0, lag_cap=False,
        )
        exec_seg(
            np.repeat(anchor_arm()[None, :], idle_steps, axis=0),
            _transit_grip(), "FINAL_IDLE",
            fast=True, end_settle_override=0, lag_cap=False, pre_timed=True,
        )
        final_idle_used = True
        home_err = float(np.max(np.abs(read_arm() - q_step0)))
        home_ok = home_err <= args_cli.home_tol
        print(f"[EP {ep}] FINAL_IDLE frames={idle_steps} home_err={home_err:.3f}")
    if args_cli.basket_regular_deposit:
        # Diagnostic after the last executed frame. The in_bucket_final field
        # is sampled earlier, before ENSURE_HOME and optional FINAL_IDLE.
        # Do not alter the keep predicate or step the simulator for this read.
        _last_frame_bucket = set(_bucket_names())
        for r in apple_records:
            r['in_bucket_last_frame'] = r['name'] in _last_frame_bucket
            r['apple_world_last_frame'] = _apple_world(env, r['name']).tolist()
        print(f"[EP {ep}] RETENTION last_frame={recorder.current_frame - 1} "
              f"bucket_names={sorted(_last_frame_bucket)} "
              f"ever_missing={sorted(_ever_bucket - _last_frame_bucket)}")
    if args_cli.retention_geometry_audit:
        try:
            from collector_retention import write_snapshot
            _retention_names = [a['name'] for a in apples0]
            write_snapshot(args_cli.output_dir, ep, recorder.current_frame - 1, _apple_base_cfg(),
                           _retention_names,
                           {n: {'radius_m': float(_apple_radius(n)),
                                'pivot_to_centre_m': float(_apple_pivot_to_centre(n)),
                                'spawn_scale': float(_fruit_scale(n, scene))}
                            for n in _retention_names}, set(_bucket_names()))
        except Exception as exc:
            print(f'[EP {ep}] RETENTION_GEOMETRY unavailable: {type(exc).__name__}: {exc}')
    frames_truncated = recorder.current_frame >= recorder.capacity   # silent push_frame drop
    # abort_reason / motion_guard catch-all: a wrist collision on a deferred leg
    # that a safety-net flush swallowed (auto-flush, _section_start_pose) leaves
    # motion_guard["tag"] set even if abort_reason was not -> never keep it.
    # An apple that detached and was never collected is a fruit the arm knocked down.
    # It has to be computed before the verdict, not after: `all_bucketed` compares a count
    # of picks against `pick_limit`, so a spare apple would replace the fallen one and
    # the numbers would add up. Computed after, the fall would discard the episode
    # only when there is no spare -- that is, at random.
    _picked_names_all = {r["name"] for r in apple_records}
    _fallen_all = [n for n in RED_APPLE_NAMES
                   if n in _detached_names() and n not in _picked_names_all
                   and n not in _success_bucket]
    quality_ok = ((all_bucketed or clean_partial) and steps_ok and home_ok
                  and not frames_truncated and abort_reason is None
                  and motion_guard["tag"] is None
                  and (not _fallen_all or clean_partial))
    keep = quality_ok or args_cli.save_incomplete
    reason = []
    if abort_reason: reason.append(f"abort={abort_reason}")
    if motion_guard["tag"] is not None and not abort_reason:
        reason.append(f"wrist_collision_deferred tag={motion_guard['tag']}")
    if not all_bucketed and not clean_partial: reason.append(f"bucketed={bucketed}/{pick_limit}")
    if not steps_ok: reason.append(
        f"step_ratio={max(per_apple_steps)/max(1,min(per_apple_steps)):.2f}>{args_cli.step_ratio}")
    if not home_ok: reason.append(f"home_err={home_err:.3f}>{args_cli.home_tol}")
    if frames_truncated: reason.append(f"truncated@{recorder.capacity}")
    if _fallen_all and not clean_partial: reason.append(f"fallen_apple={_fallen_all}")
    if args_cli.diag and bool(args_cli.ego_auto_expose) and _ego_ae_stats["n"] > 0:
        print(f"[EP {ep}] ego-auto-expose: mean_gain="
              f"{_ego_ae_stats['sum'] / _ego_ae_stats['n']:.3f} over {_ego_ae_stats['n']} frames")
    if args_cli.ego_audit and (ego_audit.rows or arc_attempts or natural_attempts):
        _audit_dir = Path(args_cli.output_dir) / "ego_audit"
        _audit_dir.mkdir(parents=True, exist_ok=True)
        with open(_audit_dir / f"ep{ep:04d}.json", "w") as _f:
            json.dump({"episode": int(ep), "rows": ego_audit.rows, "apples0": apples0, "apple_records": apple_records,
                       "visibility_source": args_cli.ego_visibility_source,
                       "camera_pose": ego_audit.camera_pose,
                       "dataset_episode_index": (int(saved + (_RESUME_PROGRESS[0] if args_cli.resume else 0))
                                                 if keep else None),
                       **({"arc_attempts": arc_attempts} if args_cli.approach_single_arc else {}),
                       **({"natural_attempts": natural_attempts}
                          if (getattr(args_cli, 'natural_approach', False)
                              or getattr(args_cli, 'gaze_transport', False)) else {})}, _f)
    if args_cli.approach_single_arc:
        _arc_counts = {mode: sum(a["mode"] == mode for a in arc_attempts)
                       for mode in ("single_arc", "fallback", "rejected")}
        print(f"[EP {ep}] SINGLE-ARC OUTCOME attempts={len(arc_attempts)} {_arc_counts} "
              f"arrival_recoveries={sum(bool(a['arrival_corrections']) for a in arc_attempts)} "
              f"keep={bool(keep)}")
        if bool(getattr(args_cli, "single_arc_visibility", False)):
            print(f"[EP {ep}] FRAMING OUTCOME picks={_FRAMING_TALLY['picks']} "
                  f"unsatisfiable={_FRAMING_TALLY['unsatisfiable']} (cumulative over the run)")
    # Always print knocked/fallen-apple accounting, for every episode, kept or discarded:
    # ordering problems can show there even when the pick rate stays identical.
    # fallen_unpicked = detached but never picked and not in the bucket (same definition as
    # the clean-partial keep, computed unconditionally); lost_picks = picks the gripper closed
    # on that never reached the bucket (dropped in transport).
    _lost_picks = max(0, len(apple_records) - bucketed
                      - (1 if skip_basket_done is not None else 0))
    # left_on_tree is what a deliberate truncation cost, and it is invisible without
    # this: bucketed reads against pick_limit, so a scene stopped at 2 of 4 prints
    # "2/2" and a summary built from the OUTCOME line sees no shortfall at all.
    print(f"[EP {ep}] OUTCOME bucketed={bucketed}/{pick_limit} "
          f"left_on_tree={max(0, n_apples0 - pick_limit)} picks={len(apple_records)} "
          f"fallen_unpicked={_fallen_all} lost_picks={_lost_picks} "
          f"abort={abort_reason} steps_ok={bool(steps_ok)} home_ok={bool(home_ok)} "
          f"frames_truncated={bool(frames_truncated)} "
          f"motion_guard={motion_guard['tag'] or 'None'} "
          f"quality_ok={bool(quality_ok)} keep={bool(keep)}")
    if not keep:
        _DISCARD_REASONS.append("; ".join(reason) or "unknown")
    if keep:
        recorder.save_episode(); saved += 1
        print(f"[EP {ep}] SAVED ({saved}) bucketed={bucketed}/{pick_limit} "
              f"per_apple_steps={per_apple_steps} home_err={home_err:.3f} "
              f"start_recovery={start_recovery_used} final_idle={final_idle_used} steps={ep_steps}")
        _total_frames += ep_steps
        if args_cli.target_saved and saved >= args_cli.target_saved:
            print(f"[STOP] reached target_saved={args_cli.target_saved} at attempt ep={ep}"); return saved, _total_frames, True
        if args_cli.target_frames and _total_frames >= args_cli.target_frames:
            print(f"[STOP] reached target_frames={args_cli.target_frames} ({_total_frames} frames) at ep={ep}"); return saved, _total_frames, True
    else:
        fp = (_dump_failed_episode(args_cli.output_dir, ep, args_cli.seed, reason, apples0,
                                   n_apples0, bucketed, per_apple_steps, home_err, home_ok,
                                   steps_ok, q_step0, read_arm(), robot_root0, apple_records, ep_actions)
              if args_cli.fail_dump else None)
        if args_cli.keep_all_videos:
            # Dataset-format (raw, undecorated) camera streams for the discarded
            # episode. cancel_episode() below clears the recorder's buffers, so
            # export first.
            recorder.export_pending_video(
                Path(args_cli.output_dir) / "failed_episodes", f"ep{ep:04d}")
        recorder.cancel_episode()
        print(f"[EP {ep}] DISCARDED ({'; '.join(reason)}) per_apple_steps={per_apple_steps}"
              + (f" -> {fp} ({len(ep_actions)} steps)" if fp else ""))
    return saved, _total_frames, False
