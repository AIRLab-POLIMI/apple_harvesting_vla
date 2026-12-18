"""Isaac-free gripper geometry used by the collector.

Single source of truth for the gripper approach corridor as swept boxes in the
grasp frame (lat = finger-opening tangential, vert = world Z, zeta =
along-approach, arriving at the grasp centre at zeta=0). These are the volumes
``collector_episode._corridor_margin`` sweeps against the neighbour spheres to
decide whether a radial approach is clear -- i.e. they feed the pick order and
the clear-side azimuth shift, both of which run entirely collector-side.

They are measured from the link7/link8 STL + gripper_base:
  fingers+carriage: the reserved-gap sweep (the between-fingers space is
                    reserved for the target fruit)
  palm:             the wrist/palm body behind the fingers
The B->C final approach is a straight Cartesian line, so a box spanning zeta in
[B..C] is the swept volume of the moving gripper. Fruit collisions are evaluated
only by these collector-side corridor checks; planner-side fruit obstacles are
intentionally absent because cuRobo cannot model contact-rich displacement.
"""

from __future__ import annotations

# (lat_lo, lat_hi, vert_lo, vert_hi, zeta_lo, zeta_hi); zeta 0 = grasp centre.
GRIPPER_SWEEP_BOXES = (
    (-0.061, 0.061, -0.029, 0.029, -0.25, 0.015),
    (-0.040, 0.031, -0.0725, 0.0725, -0.30, -0.057),
)


# ---- fruit model used by the grasp geometry ---------------------------------
# The collector grasps at gc = root + pivot_to_centre + grasp_height_offset, where
# "root" is the fruit's PhysX body pose (``root_pos_w``). For the NVIDIA apple the
# body root sits one nominal radius below the fruit centre. Runtime AABB size
# identifies apple geometry because the USD prim origin does not track the
# simulated body frame. Non-apple fruit uses its geometric centre as the body
# centre; ``grasp_height_offset_m`` provides an explicit override.
APPLE_NOMINAL_RADIUS = 0.05
# pxr measurement of the NVIDIA Apple asset at spawn scale 1.0.
APPLE_MEASURED_SEMI = (0.04462, 0.04370, 0.05235)

# Maximum deviation from the apple half-extents before selecting measured fruit
# geometry instead.
FRUIT_MODEL_TOL_M = 0.02


def fruit_model(half_extents, spawn_scale):
    """Resolve the (radius, root->centre) one fruit prim should be grasped with.

    half_extents: the fruit's own-frame AABB half-extents in metres, at the
    prim's current spawn scale. spawn_scale: that scale.

    Returns ``(radius_m, pivot_to_centre_m, source)``. ``source`` is ``"apple"``
    when the fruit is apple-sized, selecting the calibrated apple parameters,
    and ``"measured"``
    otherwise, with the root taken to be the fruit's centre.
    """
    scale = float(spawn_scale)
    half = [float(v) for v in half_extents]
    if all(abs(half[i] - APPLE_MEASURED_SEMI[i] * scale) <= FRUIT_MODEL_TOL_M
           for i in range(3)):
        # The radius is a deliberate envelope: every clearance test in the
        # collector wants a sphere at least as wide as the fruit, and 50 mm is
        # 5.4 mm wider than the true horizontal semi-axis. Note it is not an
        # envelope vertically -- c = 52.35 mm exceeds it -- so the 3-D box/sphere
        # checks in the corridor and the finger thread are optimistic by 2.35 mm
        # x scale in z, a known limitation.
        #
        # The root->centre offset is nominal too. Setting it to the true vertical
        # semi-axis would rest on the root sitting exactly at the fruit's lower
        # pole, and nothing validates that: `_measure_fruit_prim` keeps only the
        # AABB half-extents and discards the box's centre, so the root convention
        # is never checked. The analytic camera projections estimate the centre
        # the same way, so both use this nominal offset.
        r_apple = APPLE_NOMINAL_RADIUS * scale
        return r_apple, r_apple, "apple"
    return max(half[0], half[1]), 0.0, "measured"

# --------------------------------------------------------------------------- #
# The real two-finger solid, for asking whether a neighbour can be threaded.
# --------------------------------------------------------------------------- #
#
# GRIPPER_SWEEP_BOXES above reserves the whole between-fingers span for the target,
# which is the right conservatism for "is this approach clear" but the wrong model
# for "is this apple reachable at all with that one still on the tree": a clustered
# neighbour always reads negative against the reserved box and the roll solution
# is hidden. These segments model the actual fingers with the gap open, so a
# neighbour can nest between them and only graze a blade edge.
#
# Measured from the link8 collision STL in the planner grasp frame at the open pose.
# (zeta_lo, zeta_hi, blade_halfwidth, open_inner, open_outer) in metres; zeta runs
# along the approach, measured back from the TCP at 0 toward the palm. The finger
# tapers to a thin +-13.7 mm tip near the fruit. The open axis inner face sits at
# +-(open_inner + FINGER_OPEN_SLIDE_M): the 35 mm stroke is on top of the 19.7 mm
# mount offset, so the true half-aperture is 54.7 mm (109 mm gap), not the 35 mm the
# joint value implies.
FINGER_OPEN_SLIDE_M = 0.035
FINGER_THREAD_SEGS = (
    (-0.010, 0.000, 0.0137, 0.0197, 0.0274),
    (-0.020, -0.010, 0.0154, 0.0200, 0.0291),
    (-0.030, -0.020, 0.0165, 0.0209, 0.0317),
    (-0.040, -0.030, 0.0178, 0.0216, 0.0351),
    (-0.050, -0.040, 0.0211, 0.0218, 0.0382),
    (-0.060, -0.050, 0.0239, 0.0218, 0.0423),
    (-0.077, -0.060, 0.0290, 0.0218, 0.0463),
)


# Narrowest half-gap between the open fingers, at the tip segment nearest the fruit.
# This is the wall an arriving apple runs into, so it is what an arrival tolerance has
# to be measured against: the gap is fixed while the fruit is scaled per scene, so a
# bigger apple has less room to be off-centre, not more: a 35 mm radius leaves
# 19.7 mm of play, a 45 mm one 9.7 mm.
FINGER_OPEN_HALF_APERTURE_M = min(s[3] for s in FINGER_THREAD_SEGS) + FINGER_OPEN_SLIDE_M


def tug_sweep_gap(target_pos, target_r, others, depth_m=0.120, back_deg=15.0,
                  samples=300):
    """Closest approach between a tugged fruit and the fruit left on the tree, in metres.

    The collector pulls a picked apple down by ``depth_m`` while retracting it toward the
    base by ``depth_m * tan(back_deg)`` -- the angled descent, 32 mm at the production
    120 mm depth. Negative means the tugged fruit passes through a neighbour on the way
    down, which is the knock this ordering exists to avoid.

    Fruit spheres only: the gripper body is not modelled, and neither is stem compliance,
    so a small negative is a warning rather than a certainty. It is the same pessimism on
    both members of a pair, which is what an ordering decision needs.
    """
    import numpy as np
    c = np.asarray(target_pos, dtype=np.float64)
    yaw = float(np.arctan2(c[1], c[0]))
    back = float(depth_m) * float(np.tan(np.radians(back_deg)))
    vec = np.array([0.0, 0.0, -float(depth_m)]) - back * np.array(
        [np.cos(yaw), np.sin(yaw), 0.0])
    worst = float("inf")
    for t in np.linspace(0.0, 1.0, int(samples)):
        p = c + t * vec
        for op, orr in others:
            worst = min(worst, float(np.linalg.norm(p - np.asarray(op, dtype=np.float64)))
                        - (float(target_r) + float(orr)))
    return worst


def grasp_frame(psi, roll_deg=0.0):
    """Rotation whose columns are (down, tangential, approach) at azimuth `psi`,
    rolled about the approach axis. Same frame the collector's grasp quaternion
    produces, built directly so this module stays quaternion-free."""
    import numpy as np
    approach = np.array([np.cos(psi), np.sin(psi), 0.0])
    tangential = np.array([-np.sin(psi), np.cos(psi), 0.0])
    down = np.cross(tangential, approach)
    frame = np.stack([down, tangential, approach], axis=1)
    t = np.radians(float(roll_deg))
    if abs(t) < 1e-12:
        return frame
    k = np.array([[0.0, -approach[2], approach[1]],
                  [approach[2], 0.0, -approach[0]],
                  [-approach[1], approach[0], 0.0]])
    return (np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)) @ frame


def finger_thread_margin(others, gc, psi, roll_deg=0.0):
    """Clearance (m) of the open two-finger solid approaching `gc` at azimuth
    `psi`, rolled by `roll_deg`, against `others` = [(centre, radius), ...].
    Positive means the fingers can thread past every neighbour."""
    import numpy as np
    frame = grasp_frame(psi, roll_deg)
    blade_ax, open_ax, app_ax = frame[:, 0], frame[:, 1], frame[:, 2]
    slide = FINGER_OPEN_SLIDE_M
    best = float("inf")
    for centre, radius in others:
        v = np.asarray(centre, dtype=np.float64) - np.asarray(gc, dtype=np.float64)
        c = (float(v @ open_ax), float(v @ blade_ax), float(v @ app_ax))
        for zlo, zhi, half, inner, outer in FINGER_THREAD_SEGS:
            for lo, hi in ((inner + slide, outer + slide),
                           (-(outer + slide), -(inner + slide))):
                dy = max(lo - c[0], 0.0, c[0] - hi)
                dx = max(-half - c[1], 0.0, c[1] - half)
                dz = max(zlo - c[2], 0.0, c[2] - zhi)
                best = min(best, (dx * dx + dy * dy + dz * dz) ** 0.5 - radius)
    return best


def best_thread_margin(others, gc, psi, rolls=(0.0, 20.0, -20.0, 35.0, -35.0),
                       shifts=(-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)):
    """Best clearance over the rescues the collector really applies: a lateral
    clear-side shift of the approach, and the gap-thread roll."""
    import numpy as np
    tangential = np.array([-np.sin(psi), np.cos(psi), 0.0])
    gc = np.asarray(gc, dtype=np.float64)
    return max(finger_thread_margin(others, gc + s * tangential, psi, r)
               for s in shifts for r in rolls)
