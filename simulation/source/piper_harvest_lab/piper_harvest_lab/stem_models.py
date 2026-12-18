"""Stem detach criteria of the environment's D6 stems (StemConfig.detach_model), Isaac-free;
D6StemConstraint.update applies them.

'vertical' is the default rule: the drop of the stem socket
below its calibrated anchor, times detach_stiffness (5000 N/m), is the traction, and the stem lets
go above break_force (30 N): 6 mm of downward socket travel. Whatever lowers the socket counts: a
fruit held 35 mm below its stem end and turned by 35 deg about the gripper's axis lowers the socket
by 6 mm without pulling on anything, so under this rule a twist reads as a pull.

'rotation' (the collector's --tune detach_mode=rotation) keeps the load paths of the abscission zone apart:

  traction  the drop of the fruit centre below its rest position, times detach_stiffness. A
            translation of the fruit (the tug) moves centre and socket alike, so the plain tug is
            unchanged: 30 N at 6 mm. A turn of the fruit about its centre moves the socket on a
            circle and leaves the centre where it is: no traction.
  bending   the tilt of the fruit's stem axis (body +z, the pedicel's direction at the fruit)
            from its rest direction. The pedicel is a short stiff lever on the spur: turning the
            fruit bends it at the abscission zone, which is what the picker's lift-and-twist does,
            and the layer gives way at tilt_break_deg. A fruit that merely swings on a compliant
            stem keeps its axis near the rest direction, so a brush of the gripper on a neighbour
            is not a bending.
  torsion   the twist of the fruit about its own stem axis from the rest orientation (the twist
            part of the swing-twist split of the relative rotation). A stem lying near the tool
            axis is not bent by the gripper's turn, it is wrung: the fruit follows most of the
            gripper's turn and the D6 stem lets it twist
            freely to its 90 deg stop (rot_stiffness 1.0), so the pedicel takes the whole twist
            in torsion, which is how hand-twisting detaches apples. It gives way at
            torsion_break_deg.

The stem lets go when any of the three reaches its break value. The traction stays readable as the live
"vertical stem force" of the collector's mate guard (last_fv).
"""
from __future__ import annotations

import numpy as np

TILT_BREAK_DEG = 50.0          # the pedicel levered this far off its rest direction gives way. The real j6
                               # stops at +-120 deg, so after an oblique grasp (roll 30-35) the turn with the
                               # roll reaches 84 deg at most: the break is low enough that the least twist
                               # breaking the stem (grasp_families.min_twist_deg) fits under that turn, so the
                               # 84 deg rung of grasp_families.ROT_LADDER_DEG can be offered
TORSION_BREAK_DEG = 50.0       # the pedicel wrung this far about its own axis gives way: the same angle as the
                               # bend (one failure angle of the abscission layer for either load path); with
                               # the fruit following 0.8 of the turn the least turn is 69 deg for a stem along
                               # the tool axis, up to 84-96 deg at 40-50 deg off it, inside the turn the real
                               # j6 allows (stop at +-120 deg)


def quat_rotate_z(quat_wxyz):
    """World direction of the body +z axis for a wxyz quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def stem_tilt_deg(quat_now_wxyz, quat_rest_wxyz):
    """Angle (deg) between the fruit's stem axis now and at rest: the bending of the pedicel."""
    a = quat_rotate_z(quat_now_wxyz)
    b = quat_rotate_z(quat_rest_wxyz)
    c = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def stem_twist_deg(quat_now_wxyz, quat_rest_wxyz):
    """Twist (deg, >= 0) of the fruit about its stem axis (body +z) from the rest orientation: the
    twist part of the swing-twist split of the relative rotation, taken in the rest body frame."""
    w1, x1, y1, z1 = (float(v) for v in quat_rest_wxyz)
    w2, x2, y2, z2 = (float(v) for v in quat_now_wxyz)
    # rel = conj(rest) * now
    w = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
    z = w1 * z2 - x1 * y2 + y1 * x2 - z1 * w2
    n = float(np.hypot(w, z))
    if n < 1e-9:
        return 0.0
    return float(np.degrees(2.0 * np.arctan2(abs(z), abs(w))))


def rotation_model(centre_drop_m, tilt_deg, detach_stiffness=5000.0, break_force=30.0,
                   tilt_break_deg=TILT_BREAK_DEG, twist_deg=0.0, torsion_break_deg=TORSION_BREAK_DEG):
    """(traction_n, detached, reason) of the 'rotation' criterion.

    centre_drop_m: rest centre z minus current centre z (positive = the fruit went down);
    tilt_deg: stem_tilt_deg; twist_deg: stem_twist_deg. reason is 'traction', 'bending',
    'torsion' or None.
    """
    traction = float(detach_stiffness) * max(0.0, float(centre_drop_m))
    if traction > float(break_force):
        return traction, True, 'traction'
    if float(tilt_deg) >= float(tilt_break_deg):
        return traction, True, 'bending'
    if float(twist_deg) >= float(torsion_break_deg):
        return traction, True, 'torsion'
    return traction, False, None
