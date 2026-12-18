"""Hand waypoints of the scripted expert for picking one apple and carrying it to the basket.

Plain geometry, one apple at a time, in the arm base frame (metres, radians). Positions are fingertip positions and
orientations are wxyz hand quaternions. An apple is described by its root (the origin the simulator stores for it) and
its nominal radius (`scenes.APPLE_RADIUS_M` times its scale); its centre is taken one radius above the root.

The hand approaches level along the line from the base to the apple, pulls the apple down and back, away from the
nearest apple, backs straight out, folds the arm (`tuck`), turns to the basket and lowers the apple vertically.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from harvest.scenes import APPLE_RADIUS_M, APPLE_SEMI_AXES_M

UP = np.array([0.0, 0.0, 1.0])
# j2..j6 of the folded arm: wrist level (j2 + j3 + j5 sum to the 5 degrees that make the hand level), fingertips
# 0.24 m from the base axis, so j1 can turn between apple and basket without sweeping the hedge
TUCK = (0.60, -0.90, 0.0, 0.3872, 0.0)
SEMI_AXIS = APPLE_SEMI_AXES_M[1] / APPLE_RADIUS_M      # the apple's narrowest horizontal semi-axis per nominal radius


@dataclass(frozen=True)
class Pick:
    lift: float = 0.22              # radii above the centre: the fingers close above the widest part, so the
                                    # apple cannot roll out when pulled
    forward_m: float = 0.024        # the fingertips stop this far past the grasp centre so the apple seats in the palm
    standoff_m: float = 0.055       # the pregrasp is this far short of the grasp centre, on the same line
    tug_down_m: float = 0.12        # hedge pull depth (no plan checks it), as deep as the arm can follow
    # Row plan pull: a straight line to this depth, with the full side step at its end (`pulled`); the plan certifies
    # it and the expert commands it. The arm yields under the 30 N stem force, so the stem breaks with the command a
    # few centimetres below the hand.
    planned_tug_m: float = 0.10
    tug_back_deg: float = 15.0      # the pull leans back toward the base, so the apple comes off away from the hedge
    # The hand is level wherever the arm can reach that way; otherwise it is tilted by the first of these angles the
    # arm can reach (positive is down): up for a high, distant apple, down to follow a low apple during the pull.
    tilts_deg: tuple[float, ...] = (0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0, -20.0, 20.0)
    side_m: float = 0.025           # the pull steps this far away from the nearest apple within side_reach_m,
    side_reach_m: float = 0.09      # so the descending hand does not graze it,
    pressed_side: float = 1.6       # times this when the two apples touch, since the pull drags the other one along
    retreat_m: float = 0.12         # straight back-out distance, so the folding arm does not rake the apples above,
    retreat_shares: tuple[float, ...] = (1.0, 0.75, 0.5, 0.3)       # or the longest of these fractions within reach
    drop_m: float = 0.06            # the gripper opens this far above the top of the basket cavity,
    above_m: float = 0.12           # after descending from this height above the release point
    basket_down_deg: float = 15.0   # hand tilt below level over the basket


DEFAULT = Pick()


class Approach(NamedTuple):
    pregrasp: np.ndarray    # (3,) fingertips in front of the apple
    grasp: np.ndarray       # (3,) fingertips where the gripper closes
    yaw: float              # azimuth of the approach
    quaternion: np.ndarray  # (4,) level hand along the approach, for both poses


class Basket(NamedTuple):
    above: np.ndarray       # (3,) end of the carry, and of the rise after the release
    release: np.ndarray     # (3,) where the gripper opens
    yaw: float
    quaternion: np.ndarray  # (4,) single orientation for the end of the carry, the descent and the rise


def radial(yaw: float) -> np.ndarray:
    """Horizontal unit vector (3,) at azimuth `yaw`."""
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def level(yaw: float, down: float = 0.0) -> np.ndarray:
    """Hand orientation (4,) wxyz with the z axis along azimuth `yaw`, tilted `down` below level, and the x axis
    toward the ground so the fingers open sideways: Rz(yaw) @ Ry(90 degrees + down)."""
    a, b = yaw / 2, (np.pi / 2 + down) / 2
    return np.array([np.cos(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)])


def hands(yaw: float, cfg: Pick = DEFAULT) -> list[np.ndarray]:
    """Candidate hand orientations (4,) for reaching along azimuth `yaw`, level first (`Pick.tilts_deg`)."""
    return [level(yaw, np.radians(tilt)) for tilt in cfg.tilts_deg]


def approach(root, radius: float, cfg: Pick = DEFAULT) -> Approach:
    """Pregrasp and grasp of the apple with root `root` (3,): both on the horizontal line from the base through the
    grasp centre, which is `cfg.lift` radii above the apple centre."""
    middle = np.asarray(root, dtype=float) + (1 + cfg.lift) * radius * UP      # grasp centre
    yaw = float(np.arctan2(middle[1], middle[0]))
    u = radial(yaw)
    return Approach(middle - cfg.standoff_m * u, middle + cfg.forward_m * u, yaw, level(yaw))


def side_step(root, radius: float, others, others_radius, cfg: Pick = DEFAULT) -> np.ndarray:
    """Horizontal side step (3,) of the pull, away from the nearest apple within `cfg.side_reach_m` of `root`.
    `others` (N, 3) and `others_radius` (N,) are the roots and radii of the other apples still on the tree. Zero when
    no apple is that close, or when the nearest one hangs straight above or below (there is no side to step to)."""
    root, others = np.asarray(root, dtype=float), np.asarray(others, dtype=float).reshape(-1, 3)
    away = root[:2] - others[:, :2]
    distance = np.linalg.norm(away, axis=1)
    if not len(others) or distance.min() >= cfg.side_reach_m or distance.min() <= 1e-6:
        return np.zeros(3)
    k = int(distance.argmin())
    pressed = np.linalg.norm(root - others[k]) < SEMI_AXIS * (radius + others_radius[k])
    step = cfg.side_m * (cfg.pressed_side if pressed else 1.0)
    return np.append(step * away[k] / distance[k], 0.0)


def tug(grasp, yaw: float, step, cfg: Pick = DEFAULT) -> np.ndarray:
    """Pull target of the fingertips (3,): `cfg.tug_down_m` below the grasp, leaning back toward the base by
    `cfg.tug_back_deg`, plus the side step. The caller chooses the hand orientation: on the hedge the smallest tilt
    that reaches, which may be level after a tilted approach (`expert.tugged`); with a plan, the grasp orientation
    (`expert.planned_tug`)."""
    back = cfg.tug_down_m * np.tan(np.radians(cfg.tug_back_deg))
    return np.asarray(grasp, dtype=float) - cfg.tug_down_m * UP - back * radial(yaw) + np.asarray(step)


def pulled(grasp, yaw: float, step, depth: float, cfg: Pick = DEFAULT) -> np.ndarray:
    """Fingertip position (3,) at `depth` along a row plan's pull: on the straight line to `tug` at
    `cfg.planned_tug_m`, which ends with the full side `step`. The plan certifies that line along the actual hand path
    and as deep as the command (`harvest.row.picks`), and the expert commands it: the side step grows with the depth,
    so a shorter command follows part of the same line."""
    return tug(grasp, yaw, np.asarray(step, dtype=float) * depth / cfg.planned_tug_m, replace(cfg, tug_down_m=depth))


def retreats(tip, yaw: float, cfg: Pick = DEFAULT) -> list[np.ndarray]:
    """Candidate back-out positions (3,) of the fingertips from `tip` (their position after the pull), farthest
    first: toward the base along the approach azimuth `yaw`, at the same height, keeping the hand orientation."""
    return [np.asarray(tip, dtype=float) - share * cfg.retreat_m * radial(yaw) for share in cfg.retreat_shares]


def tuck(yaw: float) -> np.ndarray:
    """Joints (6,) of the folded arm, turned to azimuth `yaw`."""
    return np.array([yaw, *TUCK])


def basket(cavity_top, cfg: Pick = DEFAULT) -> Basket:
    """Deposit waypoints over `cavity_top` (3,), the centre of the top of the basket cavity in the arm base frame
    (`env.mdp.basket`: centre of `low` and `high` in x and y, `high` in z, 20 mm below the rim)."""
    release = np.asarray(cavity_top, dtype=float) + cfg.drop_m * UP
    yaw = float(np.arctan2(release[1], release[0]))
    return Basket(release + cfg.above_m * UP, release, yaw, level(yaw, np.radians(cfg.basket_down_deg)))
