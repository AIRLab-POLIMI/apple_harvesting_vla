"""Isaac-free quaternion, orientation, and camera-lead geometry for the collector."""
from __future__ import annotations

import numpy as np


# Basket-carry reach model (PiperFK on piper_no_gripper_description.urdf):
#   shoulder = joint2 origin (0,0,0.123), on the j1 axis (azimuth-invariant);
#   wrist center = joint5 origin; max |shoulder->wrist-center| = 0.5367 m;
#   TCP sits 0.13503+0.091 = 0.22603 m past the wrist center along tool +Z.
# Pitching the gripper down by rel deg puts the wrist center 0.226*sin(rel)
# above and 0.226*cos(rel) behind the TCP: at the basket radius (~0.556 m) the
# teleop-like rel~+20 carry needs the wrist center 6 mm outside the reach
# sphere at the +0.12 m approach -> cuRobo parks the arm at the reach boundary
# and the 12 cm descent degenerates (near-singular / limit-pinned start).
BASKET_SHOULDER_R = np.array([0.0, 0.0, 0.123])
BASKET_WRIST_REACH_MAX = 0.5367
BASKET_WRIST_TO_TCP = 0.22603

# FK(zeros) leaves link6 +Z pitched +4.9964 deg above horizontal (URDF joint6 zero
# pose), so the exact level-wrist manifold for the radial strategy is:
#   j4 = 0, j6 = 0, j2 + j3 + j5 = LEVEL_J235_SUM
LEVEL_J235_SUM = np.radians(4.9964)

# The ego lens does not look where the gripper points. Composing camera_link_joint
# (Final_PiperAndScout_v2.usd) with EGO_CAM_POS/EGO_CAM_QUAT and the 90-degree Z
# rotation between USD link6 and URDF joint6 puts it 74.1 mm behind the tool axis,
# tilted 27.67 degrees toward it, crossing it at 177.7 mm. Numbers derived from the
# asset, not fitted.
#
# Consequence: aiming the tool at a fruit puts that fruit above the middle of the
# picture, and the further away it is the higher it sits. At 400 mm a fruit on the
# tool axis is 16.15 degrees above the optical axis while the half vertical FOV is
# 18.15, leaving 2 degrees for a fruit that subtends 5-7.
#
# So the transit legs are pitched up by the angle that puts the fruit back on the
# optical axis, and that extra pitch decays to zero at the grasp, where the grasp
# geometry already places the fruit near the axis. It uses the same rotation axis as
# --grasp_axis_tilt_deg (in-plane tangential): the transit goal is simply given a
# tilt corrected for its own distance.
EGO_LENS_MM = np.array([-74.096, 1.48, 36.32])
EGO_AXIS = np.array([0.464326, -0.000101, 0.885664])
# Range offset of the analytic lead model, mm. Not a measurement: joint6 to the fruit
# centre at closure is 111 mm by the planner's own geometry (135 mm tip minus 24 mm
# grasp_forward); 220 is the value the analytic model is calibrated with. The model
# places the fruit ~20 deg below the picture centre at the grasp, where the recorded
# boxes show it near the centre; --tune approach_lead_table replaces the model with a
# table calibrated directly on those boxes (camera_lead_table_deg).
WRIST_TO_FRUIT_AT_GRASP_MM = 220.0


def qri(q, v):
    w, x, y, z = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return R.T @ v


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def quat_slerp(a, b, fraction):
    """Shortest-path interpolation between normalized wxyz quaternions."""
    qa = np.asarray(a, dtype=np.float64).copy()
    qb = np.asarray(b, dtype=np.float64).copy()
    qa /= max(float(np.linalg.norm(qa)), 1e-12)
    qb /= max(float(np.linalg.norm(qb)), 1e-12)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    t = float(np.clip(fraction, 0.0, 1.0))
    if dot > 0.9995:
        out = qa + t * (qb - qa)
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin_theta = float(np.sin(theta))
    out = (
        np.sin((1.0 - t) * theta) / sin_theta * qa
        + np.sin(t * theta) / sin_theta * qb
    )
    return out / max(float(np.linalg.norm(out)), 1e-12)


def axis_angle_quat(axis, ang):
    axis = np.asarray(axis, dtype=np.float64); n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n; h = 0.5 * ang
    return np.array([np.cos(h), axis[0]*np.sin(h), axis[1]*np.sin(h), axis[2]*np.sin(h)])


def quat_from_z_to(axis):
    """Minimal quaternion rotating world +Z ([0,0,1]) onto the given (unit-ish) axis.
    Used to tilt the whole grasp frame from vertical onto a leaning apple's stem axis."""
    axis = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    z = np.array([0.0, 0.0, 1.0])
    d = float(np.dot(z, axis))
    if d > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if d < -1.0 + 1e-9:
        return axis_angle_quat(np.array([1.0, 0.0, 0.0]), np.pi)
    return axis_angle_quat(np.cross(z, axis), float(np.arccos(max(-1.0, min(1.0, d)))))


def aligned_quat(base_q, yaw):
    """Yaw the base gripper orientation by `yaw` about base +Z so the approach axis
    points at the target azimuth -> j1 aligns the radial plane, arm stays in-plane,
    j4 ~ 0 (the radial strategy)."""
    return qmul(axis_angle_quat([0.0, 0.0, 1.0], yaw), np.asarray(base_q, dtype=np.float64))


def pitch_candidates(q_nom, yaw, pitches_deg=(0, -15, 15, -30, 30, 45, -45, 60)):
    """Orientation candidates: yaw fixed (radial) + roll fixed, only pitch varies
    about the in-plane tangential axis (perp to the radial dir). The pitch is the
    free wrist DOF (j5) and is coupled to the reach height/distance; sweeping it
    lets cuRobo reach every height with j4 ~ 0 instead of being over-constrained."""
    tang = [-np.sin(yaw), np.cos(yaw), 0.0]
    return [qmul(axis_angle_quat(tang, np.radians(p)), np.asarray(q_nom, dtype=np.float64))
            for p in pitches_deg]


def absolute_pitch_candidates(
    q_nom,
    yaw,
    target_pitch_rad,
    offsets_deg=(0.0,),
    preferred_relative_deg=20.0,
):
    """Build radial orientations around the relative angle whose EE pitch is closest
    to ``target_pitch_rad``. This converts the user-facing absolute EE convention
    used by the teleop dataset into the tangential rotation used by cuRobo goals.

    Euler pitch is not one-to-one near this posture: tiny target changes can otherwise
    jump between visually different IK branches. Among solutions within 0.5 degree of
    the best pitch match, keep the branch nearest the teleop-like +20 degree rotation.
    """
    grid = np.linspace(-120.0, 120.0, 961)
    quats = pitch_candidates(q_nom, yaw, pitches_deg=grid)
    errors = np.asarray([abs(float(rpy(q)[1]) - float(target_pitch_rad)) for q in quats])
    near_best = np.flatnonzero(errors <= float(np.min(errors)) + np.radians(0.5))
    rel_idx = int(near_best[np.argmin(np.abs(grid[near_best] - float(preferred_relative_deg)))])
    rel_deg = float(grid[rel_idx])
    return pitch_candidates(
        q_nom,
        yaw,
        pitches_deg=tuple(rel_deg + float(offset) for offset in offsets_deg),
    ), rel_deg


def quat_rotate(q, v):
    """R(q) @ v for a wxyz quaternion (world-frame rotation of a vector)."""
    w, x, y, z = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return R @ np.asarray(v, dtype=np.float64)


def basket_carry_quats(q_nom_b, yaw_b, approach_r, drop_r, target_pitch_rad,
                       min_margin_m=0.025):
    """Reach-filtered carry orientations for the basket approach/descent.

    Starts from the teleop-matched pitch (rel whose absolute EE pitch is
    closest to target_pitch_rad, ~+20 deg) and walks the pitch back toward
    level until the wrist center stays min_margin_m inside the reach sphere at
    both the approach and the drop pose. Returns (quats, rel_deg_selected)."""
    _, rel_pref = absolute_pitch_candidates(q_nom_b, yaw_b, target_pitch_rad)
    pts = (np.asarray(approach_r, dtype=np.float64),
           np.asarray(drop_r, dtype=np.float64))

    def margin(rel_deg):
        quat = pitch_candidates(q_nom_b, yaw_b, pitches_deg=(float(rel_deg),))[0]
        z_tool = quat_rotate(quat, np.array([0.0, 0.0, 1.0]))
        m = np.inf
        for tgt in pts:
            wc = tgt - BASKET_WRIST_TO_TCP * z_tool
            m = min(m, BASKET_WRIST_REACH_MAX
                    - float(np.linalg.norm(wc - BASKET_SHOULDER_R)))
        return m

    rel_sel = min(float(rel_pref), 0.0)
    for cand in np.arange(max(float(rel_pref), 0.0), -0.5, -1.0):
        if margin(cand) >= float(min_margin_m):
            rel_sel = float(cand)
            break
    offsets = (0.0, -4.0,
               4.0 if margin(rel_sel + 4.0) >= float(min_margin_m) else -8.0)
    return pitch_candidates(
        q_nom_b, yaw_b, pitches_deg=tuple(rel_sel + o for o in offsets)), rel_sel


def level_wrist(q, pitch_up_rad=0.0):
    """Project a 6-joint pose onto the level-wrist manifold (gripper parallel to
    the ground): zero the out-of-plane wrist joints and solve j5 for the in-plane
    pitch. j1..j3 (base yaw + arm position variety) are preserved.

    ``pitch_up_rad`` (--tune home_wrist_pitch_deg) shifts the manifold: the tool axis
    ends that much above horizontal. A level tool points below a fruit hanging above
    it, where the ego camera does not see it (see tool_lead_deg); lifting the home
    pitch lets the fruit be visible from the very first frame. 0 = level."""
    out = np.asarray(q, dtype=np.float64).copy()
    out[3] = 0.0
    out[4] = LEVEL_J235_SUM - out[1] - out[2] - float(pitch_up_rad)
    out[5] = 0.0
    return out


def rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = np.arcsin(np.clip(2*(w*y-z*x), -1.0, 1.0))
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def quat_from_rotmat(R):
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    q = np.asarray([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-9)


def fruit_angle_off_tool_axis_deg(range_mm):
    """Angle from the tool axis at which a fruit at this range sits on the optical axis."""
    b = float(np.dot(EGO_LENS_MM, EGO_AXIS))
    c = float(np.dot(EGO_LENS_MM, EGO_LENS_MM)) - float(range_mm) ** 2
    disc = b * b - c
    if disc <= 0.0:
        return 0.0
    along = -b + float(np.sqrt(disc))
    point = EGO_LENS_MM + along * EGO_AXIS
    return float(np.degrees(np.arctan2(float(np.hypot(point[0], point[1])), float(point[2]))))


def camera_lead_pitch_deg(goal_tcp_pos, fruit_centre, grasp_tcp_pos, cap_deg):
    """Extra up-pitch (deg) that puts the fruit on the ego optical axis at this TCP position.

    Referenced to the GRASP goal, not to the fruit centre: the grasp TCP sits
    grasp_forward (24 mm) past the centre, so a lead measured from the centre is still
    2.3 deg at the grasp and would fail --grasp_axis_tilt_tol_deg=2. Zero at the grasp
    by construction, monotone in the TCP-to-fruit distance, capped by cap_deg. Pure (no
    args_cli), so it runs without Isaac. 9.6 deg at the 25 cm pre-approach, 6.5 at the
    14 cm entry, 2.3 at the 55 mm standoff, 0 at the grasp.
    """
    fruit = np.asarray(fruit_centre, dtype=np.float64)
    d_here = float(np.linalg.norm(np.asarray(goal_tcp_pos, dtype=np.float64) - fruit)) * 1000.0
    d_grasp = float(np.linalg.norm(np.asarray(grasp_tcp_pos, dtype=np.float64) - fruit)) * 1000.0
    lead = (fruit_angle_off_tool_axis_deg(d_here + WRIST_TO_FRUIT_AT_GRASP_MM)
            - fruit_angle_off_tool_axis_deg(d_grasp + WRIST_TO_FRUIT_AT_GRASP_MM))
    return float(np.clip(lead, 0.0, float(cap_deg)))


# --tune approach_lead_table: the lead the recorded ego boxes ask for, as a table. The
# analytic model above gets the sign right but not the size: the boxes ask for a larger
# lead at every tip-to-centre distance. The wrist turns as commanded, so the table
# corrects the number, not the actuation. The mutable parsed table is collector-owned;
# this module only owns the pure parser and interpolation.
def parse_lead_table(text):
    """'80:12,139:15,167:17,234:22' -> [(80.0, 12.0), ...] sorted by distance.

    Distances in mm (tip to fruit centre), leads in degrees (extra up-pitch). Raises
    ValueError on anything that is not a positive distance with a non-negative, finite
    lead, or on a repeated distance. '' -> [] (table off).
    """
    text = str(text or "").strip()
    if not text:
        return []
    out = []
    for tok in text.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"{tok!r} is not mm:deg")
        a, _, b = tok.partition(":")
        try:
            d, lead = float(a), float(b)
        except ValueError:
            raise ValueError(f"{tok!r} is not mm:deg") from None
        if not (np.isfinite(d) and d > 0.0):
            raise ValueError(f"{tok!r}: distance must be a positive number of mm")
        if not (np.isfinite(lead) and lead >= 0.0):
            raise ValueError(f"{tok!r}: lead must be a non-negative number of degrees")
        out.append((d, lead))
    out.sort()
    if len({d for d, _ in out}) != len(out):
        raise ValueError("a distance is listed twice")
    return out


def camera_lead_table_deg(goal_tcp_pos, fruit_centre, grasp_tcp_pos, table, grasp_lead_deg,
                          cap_deg):
    """Extra up-pitch (deg) at a TCP position from a calibrated distance->lead table.

    Piecewise linear through the table's (mm, deg) points, anchored at
    (distance of the grasp goal from the centre, grasp_lead_deg) -- so the GRASP leg ends
    exactly on the residual lead it is told to hold (0 = the ordinary grasp orientation)
    -- held flat beyond the table's last point and clipped to [0, cap_deg]. Table points
    at or inside the grasp distance are ignored: the anchor wins there. Pure (no
    args_cli), so it runs without Isaac.
    """
    fruit = np.asarray(fruit_centre, dtype=np.float64)
    d_here = float(np.linalg.norm(np.asarray(goal_tcp_pos, dtype=np.float64) - fruit)) * 1000.0
    d_grasp = float(np.linalg.norm(np.asarray(grasp_tcp_pos, dtype=np.float64) - fruit)) * 1000.0
    xs = [d_grasp]
    ys = [float(grasp_lead_deg)]
    for d, lead in table:
        if float(d) > xs[-1] + 1e-9:
            xs.append(float(d))
            ys.append(float(lead))
    lead = float(np.interp(d_here, xs, ys))
    return float(np.clip(lead, 0.0, float(cap_deg)))


def tool_lead_deg(tip_pos, R, fruit):
    """Signed elevation of the tool axis above the fruit centre as seen from the tip, deg.

    The lead the camera actually has at a pose: atan2 of the fruit direction's components
    along the tool's +x (down in the picture, the side the ego lens looks toward) and +z.
    Positive = the tool points above the centre. On the recorded ego boxes the fruit is in
    the picture whenever this is >= -5 deg beyond 250 mm, and always closer in; a level
    tool pointing well below a fruit hanging above it leaves the fruit out of the picture.
    Pure, so it runs without Isaac.
    """
    v = np.asarray(fruit, dtype=np.float64) - np.asarray(tip_pos, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    return float(np.degrees(np.arctan2(float(v @ R[:, 0]), float(v @ R[:, 2]))))


def lean_ramp_fraction(pos, start_pos, goal_pos):
    """Fraction of the straight line start->goal at which ``pos`` projects, in [0, 1].

    --tune approach_lean_whole_line engages the grasp-frame lean by this fraction, so the
    lean is a function of where the tool is on the line and not of which waypoint the
    line's IK is at (the servo offset is perpendicular to the line, so it does not move
    the projection). Pure, so it runs without Isaac.
    """
    a = np.asarray(start_pos, dtype=np.float64)
    ab = np.asarray(goal_pos, dtype=np.float64) - a
    l2 = float(ab @ ab)
    if l2 < 1e-12:
        return 1.0
    return float(np.clip(float((np.asarray(pos, dtype=np.float64) - a) @ ab) / l2, 0.0, 1.0))


def radial_level_quat(yaw, tilt_deg=0.0, roll_deg=0.0):
    """Orientation with link6 +Z radial and parallel to the ground.

    Local +Y stays tangential and local +X points down: the gripper roll of the
    radial grasp.

    ``roll_deg`` rolls the finger-opening plane about the approach (radial) axis.
    Default 0.0 = the plain radial grasp (fingers open tangentially). A non-zero
    roll threads the claw's wide (109mm) open gap around a clustered upper neighbor
    (see ``_corridor_margin(finger_solid=...)`` + the cluster gap-thread search).
    """
    radial = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
    tangential = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float64)
    down = np.cross(tangential, radial)
    quat = quat_from_rotmat(np.stack([down, tangential, radial], axis=1))
    if abs(float(tilt_deg)) > 1e-9:
        quat = qmul(
            axis_angle_quat(tangential, np.radians(float(tilt_deg))),
            quat,
        )
    if abs(float(roll_deg)) > 1e-9:
        quat = qmul(
            axis_angle_quat(radial, np.radians(float(roll_deg))),
            quat,
        )
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


def regular_basket_quats(yaw, target_pitch_rad):
    """Nominal radial deposit orientations, independent of start jitter.

    FK(zeros) points the tool 4.9964 degrees above horizontal. Build that
    nominal frame analytically in planner coordinates before applying the
    absolute pitch selection (offsets 0, -4, +4 deg). Using the measured reset
    frame would also add its random base yaw to the basket yaw and force j4/j6
    to compensate during descent.
    radial_level_quat already includes the planner's roll convention: applying
    the Isaac-to-planner -90-degree correction again would rotate the fingers.
    """
    nominal = radial_level_quat(yaw, tilt_deg=-float(np.degrees(LEVEL_J235_SUM)))
    return absolute_pitch_candidates(nominal, yaw, target_pitch_rad,
                                     offsets_deg=(0.0, -4.0, 4.0))


def arm_plane_aim_quat(tcp_pos, fruit, goal_pos, yaw_goal, tilt_goal_deg, lead_deg=0.0,
                       roll_deg=0.0, track_elevation=True):
    """Transit orientation at a TCP position off the radial, wrist-neutral by construction.

    Yaw follows the arm plane (the TCP's own azimuth), offset so that it is exactly
    yaw_goal at goal_pos; pitch follows the fruit's elevation from the TCP, plus the
    camera lead. A 6-DOF arm cannot point the tool at an off-radial fruit without a wrist
    twist (the reason the clear-side approach carries its azimuth on j1), so the
    horizontal aim is left to the base: on a gross leg from home the fruit sits at most
    ~15 deg off the arm plane, inside the 30 deg horizontal half-FOV. On the radial at
    grasp height this is radial_level_quat(yaw_goal, tilt_goal - lead, roll) to 1e-16,
    so a leg built with it lands on exactly the orientation its goal was planned with.
    Positive tilt = tool down, as everywhere else.

    ``track_elevation`` False (--tune approach_static_lead) drops the elevation term and
    keeps the arm-plane yaw: the pitch is then ``tilt_goal - lead`` and nothing else, so
    it depends on where the fruit is only through the lead's distance schedule, never on
    the tip's height relative to it. The yaw has to stay, which is why this function
    is needed with the camera lead off: the constant family
    orientation_for_tilt pins the tool's yaw to the fruit's azimuth at every waypoint of
    the leg, which off the radial needs a wrist twist the neutral guard refuses: the exact
    aim is then unsolvable at many waypoints, and each of those keeps a partial turn off
    an anchor that drifts with the arm.
    """
    p = np.asarray(tcp_pos, dtype=np.float64)
    gpos = np.asarray(goal_pos, dtype=np.float64)
    f = np.asarray(fruit, dtype=np.float64)

    def _az(x):
        return (float(np.arctan2(x[1], x[0])) if float(np.hypot(x[0], x[1])) > 0.02
                else float(yaw_goal))

    def _elev(x):
        d = f - x
        h = float(np.hypot(d[0], d[1]))
        return float(np.degrees(np.arctan2(float(d[2]), h))) if h > 0.03 else 0.0

    daz = float((_az(p) - _az(gpos) + np.pi) % (2.0 * np.pi) - np.pi)
    tilt = float(tilt_goal_deg) - float(lead_deg)
    if track_elevation:
        tilt -= _elev(p)
    return radial_level_quat(float(yaw_goal) + daz, tilt, roll_deg)


def quat_angle_deg(qa, qb):
    """Rotation angle between two wxyz quaternions, degrees."""
    d = abs(float(np.dot(np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64))))
    return float(np.degrees(2.0 * np.arccos(np.clip(d, -1.0, 1.0))))


def quat_to_R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def quat_mul(a, b):
    """Hamilton product of two wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def R_to_quat_wxyz(R):
    """Rotation matrix -> wxyz quaternion (Shepperd's method)."""
    R = np.asarray(R, dtype=np.float64)
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z], dtype=np.float64)
