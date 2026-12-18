"""Grasp pose families around the radial grasp: entry azimuth, elevation and roll.

Pure numpy, used by the collector's opt-in family hook. "The screen" below is the offline
pose check that chose the grasp poses stored with a prepared scene unit; it applies the same
rules. Isaac-free, so it runs without Isaac.

A family is (azimuth_offset_deg, elevation_deg, roll_deg[, depth_m]):

* azimuth_offset_deg turns the approach about world Z away from the base->fruit
  radial (positive = counter-clockwise seen from above);
* elevation_deg pitches the approach axis about the tangential axis, positive =
  the tool comes from above and points down, the same sign as the collector's
  grasp_axis_tilt_deg (radial_level_quat);
* roll_deg rolls the finger-opening plane about the tilted approach axis, so the
  approach direction does not depend on the roll. radial_level_quat rolls about
  the horizontal radial instead; the two agree whenever the elevation is zero;
* depth_m, optional, is how far the TCP (at the finger tips) goes past the aim point
  along the approach: the collector's own grasp_forward (collector_grasp_forward) when absent.

(0, 0, 0) (RADIAL_LEVEL_FAMILY) is the collector's radial level grasp, grasp_frame(psi) of
collision_geom. Families are aimed at the fruit's native body centre; the collector's
root + radius estimate is not used to aim.
"""

from __future__ import annotations

import numpy as np

RADIAL_LEVEL_FAMILY = (0.0, 0.0, 0.0)
# Finger length along the approach, back from the TCP at the tips (collision_geom
# FINGER_THREAD_SEGS spans zeta -0.077..0).
FINGER_LENGTH_M = 0.077
# Grasp depths tried after the collector's own: its floor (SMALL_APPLE_MIN_FORWARD and
# far_low_shoulder_forward) and 8 mm, which leaves the native centre just behind the
# finger tips.
SHALLOWER_DEPTHS_M = (0.016, 0.008)


def orientation(family):
    """(azimuth, elevation, roll) of a family, with or without its depth."""
    return tuple(float(v) for v in tuple(family)[:3])


def _axis_angle(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    k = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * k + (1.0 - np.cos(angle_rad)) * (k @ k)


def family_frame(radial_yaw, family):
    """Rotation whose columns are (down, opening, approach) of the link6 grasp frame.

    radial_yaw is the base->fruit azimuth in radians (the collector's yaw_a). Returns the
    planner-convention link6 rotation: +Z the approach, +Y the finger-opening axis,
    +X the "down" axis the ego lens sits against.
    """
    az, elev, roll = orientation(family)
    psi = float(radial_yaw) + np.radians(az)
    approach = np.array([np.cos(psi), np.sin(psi), 0.0])
    opening = np.array([-np.sin(psi), np.cos(psi), 0.0])
    down = np.cross(opening, approach)
    frame = np.stack([down, opening, approach], axis=1)
    if abs(elev) > 1e-12:
        frame = _axis_angle(opening, np.radians(elev)) @ frame
    if abs(roll) > 1e-12:
        frame = _axis_angle(frame[:, 2], np.radians(roll)) @ frame
    return frame


def family_quat(radial_yaw, family):
    """wxyz quaternion of family_frame, composed like radial_level_quat.

    Same steps and therefore the same quaternion sign as radial_level_quat: with zero
    azimuth offset it is radial_level_quat(radial_yaw, elevation, roll), bit for bit,
    whenever elevation or roll is zero.
    """
    from collector_geometry import axis_angle_quat, qmul, quat_from_rotmat
    az, elev, roll = orientation(family)
    psi = float(radial_yaw) + np.radians(az)
    approach = np.array([np.cos(psi), np.sin(psi), 0.0], dtype=np.float64)
    opening = np.array([-np.sin(psi), np.cos(psi), 0.0], dtype=np.float64)
    down = np.cross(opening, approach)
    quat = quat_from_rotmat(np.stack([down, opening, approach], axis=1))
    if abs(elev) > 1e-9:
        quat = qmul(axis_angle_quat(opening, np.radians(elev)), quat)
    if abs(roll) > 1e-9:
        tilted = _axis_angle(opening, np.radians(elev)) @ approach
        quat = qmul(axis_angle_quat(tilted, np.radians(roll)), quat)
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


def family_direction(radial_yaw, family):
    """Unit approach direction (pregrasp -> grasp) of a family."""
    return family_frame(radial_yaw, family)[:, 2].copy()


def family_points(centre, radial_yaw, family, forward_m, standoff_m, height_offset_m=0.0):
    """(gc, grasp, pregrasp) for a family, the collector's construction along its own axis.

    gc = centre + height_offset_m along world Z (the collector's grasp_height_r shoulder offset);
    the TCP goes forward_m past gc along the approach and starts standoff_m before it.
    """
    gc = np.asarray(centre, dtype=np.float64) + np.array([0.0, 0.0, float(height_offset_m)])
    d = family_direction(radial_yaw, family)
    return gc, gc + float(forward_m) * d, gc - float(standoff_m) * d


def inclination_deg(family):
    """How far the gripper is from level: the rotation from the same-azimuth level grasp.

    Elevation and roll both tilt the gripper off parallel to the ground; azimuth does
    not (it is the yaw of a level gripper).
    """
    az, elev, roll = orientation(family)
    rel = family_frame(0.0, (az, 0.0, 0.0)).T @ family_frame(0.0, (az, elev, roll))
    return float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))


def preference_key(family, depth_rank=0, curved=False):
    """Sort key: on the radial first, then level, then the least inclination, from above.

    An azimuth off the radial is a last resort: on the Piper it turns j4 and j6 together
    in opposite senses, while an elevation leaves both at zero and a roll moves j6 alone,
    so a family on the radial (azimuth 0) always comes before any other, whatever its
    inclination. Then the gripper stays parallel to the ground and visibility comes from
    position, so an inclination is an exception and the smallest one wins: (off the
    radial, inclination, any roll, azimuth, depth rank, cuRobo-curved final leg). At equal
    inclination an elevation from above beats a roll. A deeper grasp beats a shallower
    one, a straight final line beats the collector's cuRobo fallback.
    """
    az, elev, roll = orientation(family)
    return (1 if abs(az) > 1e-9 else 0, round(inclination_deg(family), 6), 1 if abs(roll) > 1e-9 else 0,
            abs(az), int(depth_rank), 1 if curved else 0, -elev)


# --- the roll follows the fruit's tilt ---------------------------------------------------
# Sign convention: a positive roll raises the robot's-left end of the finger-opening line
# (left = +y of the base, the image left of both cameras); j6 takes the whole roll on a
# level approach. A fruit whose body axis (+z, the stem side) leans to the robot's left has
# a positive tilt (atan2(axis.left, axis.up)); the fingers close across the fruit when the
# opening line is perpendicular to that axis, so the ideal roll is minus the tilt. The axis
# is a line: tilts beyond +-90 are folded back.
ROLL_GRID_DEG = (0.0, 10.0, 20.0, 30.0)   # roll magnitudes of the family grid
ROLL_DEADBAND_DEG = 5.0                   # |ideal roll| under this: the level gripper
ROLL_INPLANE_MIN = float(np.sin(np.radians(15.0)))   # axis within 15 deg of the approach: no visible tilt


def apple_tilt_deg(axis_world, centre_robot, inplane_min=ROLL_INPLANE_MIN):
    """(tilt_deg, in_plane) of a fruit axis seen along the radial approach.

    axis_world: the body +z (stem side) in the robot/world frame (same orientation);
    centre_robot: the fruit centre in the robot frame (only x, y matter: the azimuth).
    The axis is projected on the plane perpendicular to the horizontal radial; tilt is its
    angle from vertical, positive toward the robot's left, folded into (-90, 90]. in_plane
    is the length of that projection (1 = the axis lies in the plane); under inplane_min
    the tilt is reported as 0.0 (the fruit shows no tilt to the cameras).
    """
    axis = np.asarray(axis_world, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    c = np.asarray(centre_robot, dtype=np.float64)
    az = float(np.arctan2(c[1], c[0]))
    left = np.array([-np.sin(az), np.cos(az), 0.0])
    p_left, p_up = float(axis @ left), float(axis[2])
    in_plane = float(np.hypot(p_left, p_up))
    if in_plane < float(inplane_min):
        return 0.0, in_plane
    tilt = float(np.degrees(np.arctan2(p_left, p_up)))
    if tilt > 90.0:
        tilt -= 180.0
    elif tilt <= -90.0:
        tilt += 180.0
    return tilt, in_plane


def target_roll_deg(tilt_deg, grid=ROLL_GRID_DEG, deadband=ROLL_DEADBAND_DEG):
    """The roll the gripper should take for a fruit tilt: -tilt on the grid, clamped."""
    ideal = -float(tilt_deg)
    if abs(ideal) < float(deadband):
        return 0.0
    magnitude = min(abs(ideal), max(grid))
    nearest = min(grid, key=lambda g: (abs(float(g) - magnitude), float(g)))
    return float(np.sign(ideal)) * float(nearest) if nearest else 0.0


ROLL_OVER_DEG = 10.0                      # a roll may exceed the target by this much, same side


def roll_allowed(roll_deg, target_deg, over_deg=ROLL_OVER_DEG):
    """May a family with this roll serve a fruit whose target roll is target_deg?

    Yes when the roll is zero, or has the target's sign and is at most over_deg beyond it;
    never the opposite sign. For an upright fruit (target 0) either sign up to over_deg is
    allowed as a last resort.
    """
    r, t = float(roll_deg), float(target_deg)
    if abs(r) < 1e-9:
        return True
    if abs(t) < 1e-9:
        return abs(r) <= float(over_deg) + 1e-9
    return r * t > 0.0 and abs(r) <= abs(t) + float(over_deg) + 1e-9


def preference_key_rolls(family, target_roll_deg, depth_rank=0, curved=False, over_deg=ROLL_OVER_DEG, tilt_deg=None):
    """Sort key toward the fruit's target roll, or None when the family's roll is not allowed for it.

    (off the radial, |roll - target|, beyond the target, elevation, |azimuth|, depth rank,
    curved final leg, roll against the fruit's side): the radial first (as in preference_key), then
    the roll nearest the fruit's target, a reduction toward 0 before an over-rotation of the
    same distance, then the least elevation. For an upright fruit the roll on the side of
    its (sub-deadband) tilt comes first.
    """
    az, elev, roll = orientation(family)
    if not roll_allowed(roll, target_roll_deg, over_deg):
        return None
    t = float(target_roll_deg)
    side = float(np.sign(t)) if abs(t) > 1e-9 else (-float(np.sign(tilt_deg)) if tilt_deg else 1.0) or 1.0
    return (1 if abs(az) > 1e-9 else 0, round(abs(roll - t), 6), 1 if abs(roll) > abs(t) + 1e-9 else 0,
            round(elev, 6), abs(az), int(depth_rank), 1 if curved else 0, -roll * side)


def family_ladder(azimuths=(0, 10, -10, 20, -20, 30, -30, 40, -40),
                  elevations=(0, 10, 20, 30, -5, -10),
                  rolls=(0, 30, -30, 60, -60, 90, -90),
                  allow_below=False):
    """All orientations in preference order (preference_key), the level radial one first;
    below-horizontal ones only on request. Ties keep the listing order, so the result is deterministic.
    """
    rows = []
    for elev in elevations:
        if float(elev) < 0.0 and not allow_below:
            continue
        for az in azimuths:
            for roll in rolls:
                rows.append((float(az), float(elev), float(roll)))
    order = sorted(range(len(rows)), key=lambda i: (preference_key(rows[i]), i))
    return [rows[i] for i in order]


def depth_options(grasp_forward):
    """The collector's own grasp depth first, then the shallower ones, deepest first, no repeats."""
    out = [float(grasp_forward)]
    for d in SHALLOWER_DEPTHS_M:
        if d < out[-1] - 1e-9:
            out.append(float(d))
    return tuple(out)


def tug_goal(grasp, radial_yaw, family, depth_m, back_deg):
    """The collector's tug goal for a family: depth_m down and back toward the base.

    The collector pulls back along the horizontal radial; a family pulls back along its own
    horizontal approach, so an off-radial entry leaves the way it came in.
    """
    d = family_direction(radial_yaw, family)
    h = np.array([d[0], d[1], 0.0])
    h = h / max(float(np.linalg.norm(h)), 1e-9)
    back = float(depth_m) * float(np.tan(np.radians(min(float(back_deg), 45.0))))
    return np.asarray(grasp, dtype=np.float64) - np.array([0.0, 0.0, float(depth_m)]) - back * h


def centre_in_grip(centre, tcp, frame, semi_axis_min, finger_length=FINGER_LENGTH_M):
    """Do the fingers close on the body? (ok, (down, open, zeta)) of the centre.

    The body centre in the grasp frame, relative to the TCP at the finger tips: it must
    sit behind the tips (-finger_length <= zeta <= 0), or the fingers close in front of
    the fruit, and the finger plane must cut the body (|down| < its smallest semi-axis),
    or they close above or below it. Geometry, not tuned margins.
    """
    e = np.asarray(frame, dtype=np.float64).T @ (np.asarray(centre, dtype=np.float64)
                                                  - np.asarray(tcp, dtype=np.float64))
    ok = bool(-float(finger_length) <= e[2] <= 0.0 and abs(e[0]) < float(semi_axis_min))
    return ok, tuple(float(v) for v in e)


def choose_family(candidates, probe):
    """The first candidate whose planning probe passes, in the order given.

    probe(candidate) -> (result, None) on success or (None, the leg that failed).
    Returns (candidate, result, tried) or (None, None, tried); tried lists every
    (candidate, failure) probed, so a rejection names what blocked each one.
    """
    tried = []
    for cand in candidates:
        result, why = probe(cand)
        tried.append((cand, why))
        if result is not None:
            return cand, result, tried
    return None, None, tried


def collector_grasp_forward(radius, root_robot, height_offset, forward=0.024, far_low_guard=True,
                      far_low_forward=0.016, big=(0.042, 0.045, 0.022), small=(0.038, 0.035, 0.016),
                      far_low=(0.47, 0.16, 0.28)):
    """The collector's effective grasp_forward for a fruit, the rules of run_episode in one place.

    radius is the nominal radius the collector uses (_apple_radius), root_robot the
    control reference in the robot frame. Big apples taper to big[2] between big[0] and
    big[1]; small ones to small[2] between small[0] and small[1]; a far, lateral and low
    fruit grasped at the shoulder (height_offset > 0) is capped at far_low_forward.
    Defaults are the collector's constants and tune defaults (BIG_/SMALL_APPLE_*,
    FAR_LOW_SHOULDER_*, grasp_forward, far_low_shoulder_forward).
    """
    fwd = float(forward)
    r = float(radius)
    if r > big[0] and fwd > big[2]:
        fwd -= min(1.0, (r - big[0]) / max(1e-6, big[1] - big[0])) * (fwd - big[2])
    elif r < small[0] and fwd > small[2]:
        fwd -= min(1.0, (small[0] - r) / max(1e-6, small[0] - small[1])) * (fwd - small[2])
    root = np.asarray(root_robot, dtype=np.float64)
    if (far_low_guard and float(height_offset) > 0.0
            and float(np.hypot(root[0], root[1])) >= far_low[0]
            and abs(float(root[1])) >= far_low[1] and float(root[2]) <= far_low[2]):
        fwd = min(fwd, max(0.0, float(far_low_forward)))
    return fwd


# --- detach by rotation: the twist of the real teleoperation -------------------------------
# The real operator usually twists the grasped fruit about the tool axis (j6) before any pull,
# with the tool level at the grasp and the arm still; the transport starts at the end of it. The
# real robot's j6 stop is at +-120 deg, and the dataset units flip j6 (ARM_SIGNS). The REAL_TWIST
# constants are the size distribution of the real twists (deciles and range, deg) and the share
# of them that turn toward URDF +j6.
REAL_TWIST_DECILES_DEG = (52.0, 59.6, 71.9, 77.5, 84.4, 88.4, 105.3, 115.9, 124.9)
REAL_TWIST_RANGE_DEG = (38.5, 172.4)
REAL_TWIST_PLUS_SHARE = 23.0 / 54.0     # share toward URDF +j6 (negative in dataset units)
ROT_LADDER_DEG = (135.0, 112.0, 84.0, 63.0, 45.0)   # rungs the screen tries, largest first
# The oblique style of the real teleoperation (the REAL_TWIST_*_LATE sizes): the grasp is rolled
# (either side), the tool a little from above, on the radial, and every pick twists, mostly
# against the grasp roll (the pre-roll winds j6 the other way to gain room under the +-120 stop).
REAL_TWIST_DECILES_LATE_DEG = (74.4, 88.2, 100.7, 103.8, 108.8, 112.5, 122.4, 124.0, 147.7)
REAL_TWIST_RANGE_LATE_DEG = (57.0, 172.4)
OBLIQUE_ROLL_DEG = 35.0          # the grasp roll of the style (the admission ranks |roll| nearest to it)
OBLIQUE_ELEV_DEG = 8.0           # its elevation, from above
OBLIQUE_ROLL_OVER_DEG = 45.0     # the roll allowance of the screen and the admission in the style
OBLIQUE_AGAINST_MIN_DEG = 112.0  # a turn against the grasp roll is offered only with this much room: in Isaac the
                                 # fruit slips in the fingers while the roll unwinds, so the turn needs a margin
                                 # over the least twist; with less room the turn goes with the roll when that
                                 # side has it, else the pick keeps the tug
ROT_J6_CAP_RAD = float(np.radians(120.0))           # the real robot's j6 stop
ROT_MEAN_DEG_PER_S = 43.0
ROT_TICK_HZ = 30.0
ROT_FOLLOW = 0.8                 # share of the gripper's turn the fruit follows, the low end of what Isaac shows
                                 # for level or slightly rolled grasps: the fruit slips in the fingers by an
                                 # amount the model cannot know per fruit
ROT_JOINT_MARGIN_RAD = 0.02      # inside the URDF limits (the screen's joint margin)
ROT_GAP_TOL_M = 0.003            # the actual turn may enter the planner boxes this much deeper than the
                                 # screened one (which the screen judged on the native wood)
ROT_GAP_TOL_MAX_M = 0.010        # ... and up to this much when the screen's native wood gap on that side is
                                 # known: half of the native margin. The planner boxes stand outside the native
                                 # wood and the grasp arrives off the screened pose, so the actual turn can sit
                                 # deeper in the boxes than the screened one while the wood stays clear
ROT_NATIVE_CLEAR_M = 0.001       # the native clearance the screen demands along the turn


def rotation_gap_tolerance_m(native_gap_m=None):
    """How much deeper than the screened planner-box gap the actual turn may go: ROT_GAP_TOL_M, or
    half the native margin the screen measured on that side (native gap less ROT_NATIVE_CLEAR_M),
    between ROT_GAP_TOL_M and ROT_GAP_TOL_MAX_M."""
    if native_gap_m is None:
        return ROT_GAP_TOL_M
    return float(min(ROT_GAP_TOL_MAX_M, max(ROT_GAP_TOL_M, 0.5 * (float(native_gap_m) - ROT_NATIVE_CLEAR_M))))


def rotation_target(q_grasp, sign, twist_deg, pitch_deg=0.0):
    """Joint goal of the rotation detach: j6 turned by sign*twist, j5 by pitch, from q_grasp."""
    q = np.asarray(q_grasp, dtype=np.float64)[:6].copy()
    q[5] += float(np.sign(sign)) * np.radians(float(twist_deg))
    q[4] += np.radians(float(pitch_deg))
    return q


def rotation_limits_ok(q_grasp, sign, twist_deg, qmin6, qmax6, pitch_deg=0.0,
                       margin=ROT_JOINT_MARGIN_RAD, j6_cap=ROT_J6_CAP_RAD):
    """(ok, why) of the joint-space goal: j5 and j6 inside their limits by `margin`, and
    |j6| at the end under j6_cap (the real robot's stop). The same rule in the screen and in the
    collector."""
    q = rotation_target(q_grasp, sign, twist_deg, pitch_deg)
    lo = np.asarray(qmin6, dtype=np.float64)[:6] + float(margin)
    hi = np.asarray(qmax6, dtype=np.float64)[:6] - float(margin)
    for j in (4, 5):
        if not (lo[j] <= q[j] <= hi[j]):
            return False, f'joint_limit j={j + 1}'
    if abs(q[5]) > float(j6_cap) + 1e-9:
        return False, 'j6_cap'
    return True, None


def rotation_path(q_grasp, sign, twist_deg, pitch_deg=0.0, deg_per_s=ROT_MEAN_DEG_PER_S,
                  tick_hz=ROT_TICK_HZ, n=None):
    """The joint-linear leg of the rotation detach, eased in and out (smoothstep), one
    waypoint per control tick at the real twist's mean speed (the peak is 1.5x the mean, 64
    deg/s for 43). Excludes q_grasp itself, ends on the target."""
    q0 = np.asarray(q_grasp, dtype=np.float64)[:6]
    qg = rotation_target(q0, sign, twist_deg, pitch_deg)
    if n is None:
        n = int(max(12, round(abs(float(twist_deg)) / (float(deg_per_s) / float(tick_hz)))))
    f = np.linspace(0.0, 1.0, int(n) + 1)[1:]
    f = f * f * (3.0 - 2.0 * f)
    return q0[None, :] + f[:, None] * (qg - q0)[None, :]


def axis_angle_deg(stem_axis, tool_axis):
    """Angle (deg, 0..90) between the fruit's stem axis and the tool axis, as lines."""
    a = np.asarray(stem_axis, dtype=np.float64)
    t = np.asarray(tool_axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    t = t / max(float(np.linalg.norm(t)), 1e-12)
    return float(np.degrees(np.arcsin(np.clip(float(np.linalg.norm(np.cross(a, t))), 0.0, 1.0))))


def tilt_from_axis_angle(alpha_deg, twist_deg, follow=ROT_FOLLOW):
    """Tilt of the stem axis after a turn of twist_deg about an axis at alpha_deg from it, the
    fruit following `follow` of the turn: 2 asin(sin(alpha) sin(follow theta / 2))."""
    theta = np.radians(abs(float(twist_deg)) * float(follow))
    return float(np.degrees(2.0 * np.arcsin(np.clip(np.sin(np.radians(float(alpha_deg))) * np.sin(theta / 2.0), -1.0, 1.0))))


def twist_from_axis_angle(alpha_deg, twist_deg, follow=ROT_FOLLOW):
    """Twist of the fruit about its own stem axis after a turn of twist_deg about an axis at
    alpha_deg from it, the fruit following `follow` of the turn (swing-twist split):
    2 atan(cos(alpha) tan(follow theta / 2))."""
    theta = np.radians(abs(float(twist_deg)) * float(follow))
    return float(np.degrees(2.0 * np.arctan(abs(np.cos(np.radians(float(alpha_deg)))) * np.tan(theta / 2.0))))


def predicted_stem_twist_deg(stem_axis, tool_axis, twist_deg, follow=ROT_FOLLOW):
    """Twist of the fruit about its stem axis after the gripper turns twist_deg about tool_axis."""
    return twist_from_axis_angle(axis_angle_deg(stem_axis, tool_axis), twist_deg, follow)


def predicted_stem_tilt_deg(stem_axis, tool_axis, twist_deg, follow=ROT_FOLLOW):
    """Tilt of the fruit's stem axis after the gripper turns twist_deg about tool_axis, if the
    fruit follows `follow` of the turn: 2 asin(sin(alpha) sin(theta/2)), alpha the angle between
    the two axes. A stem along the tool axis only spins (torsion): no tilt."""
    return tilt_from_axis_angle(axis_angle_deg(stem_axis, tool_axis), twist_deg, follow)


ROT_MIN_MARGIN = 1.1             # the least twist is taken this much beyond the break (slip, lag)
ROT_ROOM_DEG = 8.0               # a side is offered only with this much room between its rung and the least twist:
                                 # a rung barely above the least twist can end before the stem gives way
ROT_ROLL_AGAINST_DEG = 15.0      # a turn against a grasp roll of this much or more is not offered: such a turn
                                 # slips in the fingers, while turns with the roll or from a level grasp carry
                                 # the fruit and bend the stem
ROT_AXIS_MIN_DEG = 60.0          # the opt-in axis floor of min_twist_deg (axis_min_deg), for a stem without
                                 # torsion: closer to the tool axis, the turn is mostly a spin about the stem
                                 # and the fruit slips in the fingers instead of bending it


ROT_TILT_BREAK_DEG = 50.0        # the bending break of the rotation stem model (piper_harvest_lab.stem_models.TILT_BREAK_DEG, kept equal)
ROT_TORSION_BREAK_DEG = 50.0     # the torsion break (stem_models.TORSION_BREAK_DEG, kept equal): a stem near the tool
                                 # axis is wrung, not bent, by the turn


def min_twist_deg(alpha_deg, tilt_break_deg=ROT_TILT_BREAK_DEG, follow=ROT_FOLLOW, margin=ROT_MIN_MARGIN,
                  axis_min_deg=None, torsion_break_deg=ROT_TORSION_BREAK_DEG):
    """The least turn of the gripper that breaks the stem, the fruit following `follow` of it, times
    `margin`: the smaller of the turn that bends the stem axis to tilt_break_deg,
    2 asin(sin(break/2) / sin(alpha)) / follow, and the turn that wrings it to torsion_break_deg,
    2 atan(tan(break/2) / cos(alpha)) / follow (None: no torsion). inf when neither can be reached;
    with axis_min_deg (ROT_AXIS_MIN_DEG), also when the stem lies closer than that to the tool axis."""
    if axis_min_deg is not None and float(alpha_deg) < float(axis_min_deg):
        return float('inf')
    sa = float(np.sin(np.radians(float(alpha_deg))))
    ca = abs(float(np.cos(np.radians(float(alpha_deg)))))
    best = float('inf')
    x = float(np.sin(np.radians(float(tilt_break_deg) / 2.0))) / max(sa, 1e-9)
    if x < 1.0:
        best = float(np.degrees(2.0 * np.arcsin(x)))
    if torsion_break_deg is not None and ca > 1e-6:
        best = min(best, float(np.degrees(2.0 * np.arctan(np.tan(np.radians(float(torsion_break_deg) / 2.0)) / ca))))
    if not np.isfinite(best):
        return float('inf')
    return float(best / max(float(follow), 1e-6) * float(margin))


def draw_rotation(rng, max_plus_deg, max_minus_deg, min_deg=0.0, deciles=REAL_TWIST_DECILES_DEG,
                  span=REAL_TWIST_RANGE_DEG, plus_share=REAL_TWIST_PLUS_SHARE):
    """(sign, twist_deg) of a pick, drawn like the real twists: the direction with the real
    share, the size from the real deciles (linear between them) conditioned on being at least
    min_deg (the turn that bends this fruit's stem to the break: the operator turns until the
    fruit comes off, so a real twist shorter than that belongs to a fruit that came off earlier),
    then held under the largest rung the screen admitted on that side; a side whose rung is under
    min_deg is not drawn. None when neither side has one. A planning-time choice: rng is the
    episode's jitter generator."""
    lo = float(min_deg or 0.0)
    caps = {1.0: float(max_plus_deg or 0.0), -1.0: float(max_minus_deg or 0.0)}
    sides = [s for s, c in caps.items() if c > 0.0 and c >= lo]
    if not sides:
        return None
    u_dir = float(rng.uniform())
    sign = 1.0 if u_dir < float(plus_share) else -1.0
    if sign not in sides:
        sign = sides[0]
    knots = np.concatenate([[span[0]], np.asarray(deciles, dtype=np.float64), [span[1]]])
    grid = np.linspace(0.0, 1.0, len(knots))
    u_lo = float(np.interp(lo, knots, grid)) if lo > knots[0] else 0.0     # F(min_deg) on the real curve
    u = u_lo + (1.0 - u_lo) * float(rng.uniform())
    twist = float(np.interp(u, grid, knots))
    return sign, float(min(max(twist, lo), caps[sign]))


# --- transport like the real operator -------------------------------------------------------------
# After the detach the operator folds back almost to the rest pose (j2 -88 u, j3 +97 u at the most
# folded point), turns j1 to the basket while folding, moves j5 once, monotonically, to the release
# value (tool 28 deg down), drops onto the release point from a little above it, and returns home in
# one sweep. The collector's default transport instead stops at a raised pose at the fruit's azimuth
# (SETTLE), turns j1 alone (ROTATE), lifts over the basket and returns in several legs.
TR_FOLD_J2_RAD = float(np.radians(10.8))    # j2 -88 u
TR_FOLD_J3_RAD = float(np.radians(-2.5))    # j3 +97 u
TR_RELEASE_PITCH_DEG = 28.0                 # tool down at the release, as the real operator holds it
TR_APPROACH_HEIGHT_M = 0.085                # above the release point: the real operator's drop
TR_SPEED_SCALE = 0.7                        # turning legs slowed toward the real operator's j1 peak (30 u/s)


def transport_fold_pose(yaw_b, j5_rad, j2=TR_FOLD_J2_RAD, j3=TR_FOLD_J3_RAD):
    """The folded-and-turned pose of the real transport: j1 at the basket, j2/j3 at the real fold,
    wrist neutral in j4/j6 (the untwist happens on the way), j5 already at the deposit value."""
    return np.array([float(yaw_b), float(j2), float(j3), 0.0, float(j5_rad), 0.0], dtype=np.float64)
