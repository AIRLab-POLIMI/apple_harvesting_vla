"""Pick order: the next apple is chosen by the constraints between apples, then by wrist camera visibility, then by
distance to the camera's gaze point. BASIC has the "in front" and "below" constraints; CAREFUL adds two more that
keep a pull from knocking down the neighbouring apple.

An apple is a name with its root (3,) in the arm base frame and its nominal radius, as in `grasp`. A constraint
(first, then) means that `first` must leave the tree before `then`:
- in front: the arm reaches each apple along the line from its base, so an apple nearer the base on that line goes
  first. Exception: two touching apples side by side at about the same depth, when the open fingers (rolled or
  shifted) can pass the nearer one; entering the cluster from the side is better than opening it from the middle;
- below: pulling an apple down rakes any apple hanging under it, so when two apples are stacked within the pull's
  reach the lower one goes first; unless the upper one is clearly nearer the base, so that reaching the lower one
  would pass through it (CAREFUL: not if the upper one hangs high enough for the hand to pass under it);
- beside (CAREFUL): when two apples touch, the lower one goes first, because the finger between them moves down with
  the upper one and drags the lower one along. Not when the upper one is in front of the lower one.
BASIC constraints depend only on apple positions, not on what has been picked, so they hold on any subset. The two
CAREFUL constraints are added on top one at a time, each only if it does not create a cycle; after an apple leaves
the tree, a constraint rejected because of that apple may become valid.
"""
from dataclasses import dataclass

import numpy as np

# Open-finger geometry from the finger mesh at the open pose. For slices along the approach, from the fingertips back:
# blade half-thickness, and inner and outer finger faces across the opening, before adding TRAVEL_M.
SLICES = np.array([     # from (m), to (m), half-thickness, inner, outer
    [-0.010, 0.000, 0.0137, 0.0197, 0.0274], [-0.020, -0.010, 0.0154, 0.0200, 0.0291],
    [-0.030, -0.020, 0.0165, 0.0209, 0.0317], [-0.040, -0.030, 0.0178, 0.0216, 0.0351],
    [-0.050, -0.040, 0.0211, 0.0218, 0.0382], [-0.060, -0.050, 0.0239, 0.0218, 0.0423],
    [-0.077, -0.060, 0.0290, 0.0218, 0.0463]])
TRAVEL_M = 0.035        # each finger slides out by this when open
ROLLS = np.radians([0.0, 20.0, -20.0, 35.0, -35.0])[:, None]       # the open fingers may pass an apple with a roll of
SHIFTS_M = np.array([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])   # the hand and a sideways shift


@dataclass(frozen=True)
class Rules:
    depth_m: float = 0.02           # depth differences below this count as equal (position noise)
    corridor_m: float = 0.02        # margin added to the two radii around the reach line
    mate_gap_m: float = 0.025       # touching: skins closer than this
    mate_depth_m: float = 0.045     # and deeper by less than this: beside, not behind
    stack_dz_m: float = 0.015       # stacked: higher by more than this and by more than the horizontal offset,
    stack_dxy_m: float = 0.07       # horizontal offset below this,
    stack_reach_m: float = 0.12     # and higher by less than the pull depth
    front_m: float = 0.02           # the upper apple goes first when nearer the base by more than this,
    under_dz_m: float = np.inf      # unless it is higher by more than this: the hand then passes under it
    beside_dz_m: float = np.inf     # when two apples touch, the one lower by more than this goes first
    gaze: tuple[float, float, float] = (0.55, 0.0, 0.25)    # point the wrist camera looks at from home


BASIC = Rules()
CAREFUL = Rules(under_dz_m=0.075, beside_dz_m=0.015)


def finger_clearance(other, other_radius: float, root, yaw: float) -> float:
    """Clearance between the open fingers reaching `root` (3,) along azimuth `yaw` and the apple at `other` (3,), for
    the best of ROLLS and SHIFTS_M; negative if every combination touches it."""
    u, t = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    v = np.asarray(other, dtype=float) - np.asarray(root, dtype=float) - SHIFTS_M[:, None] * t      # (shifts, 3)
    aside, down = v @ t, -v[:, 2]
    opening = np.abs(np.cos(ROLLS) * aside - np.sin(ROLLS) * down)[..., None]       # (rolls, shifts, 1): the two
    blade = np.abs(np.cos(ROLLS) * down + np.sin(ROLLS) * aside)[..., None]         # fingers are mirror images
    along = (v @ u)[None, :, None]
    start, end, half, inner, outer = SLICES.T
    gaps = (outside(opening, inner + TRAVEL_M, outer + TRAVEL_M), outside(blade, 0, half), outside(along, start, end))
    clearance = np.sqrt(sum(g**2 for g in gaps)).min(axis=-1) - other_radius        # (rolls, shifts)
    return float(clearance.max())


def outside(x, low, high):
    """How far x is outside the interval [low, high]; 0 inside."""
    return np.maximum(np.maximum(low - x, x - high), 0)


def touching(a, b, cfg: Rules = BASIC) -> bool:
    """Whether the skins of apples `a` and `b` = (root (3,), radius) are closer than `cfg.mate_gap_m`."""
    (pa, ra), (pb, rb) = a, b
    return bool(np.linalg.norm(np.subtract(pb, pa)) < ra + rb + cfg.mate_gap_m)


def in_front(a, b, cfg: Rules = BASIC) -> bool:
    """Whether apple `a` = (root, radius) blocks the reach to apple `b`."""
    (pa, ra), (pb, rb) = a, b
    reach_a, reach_b = np.hypot(*pa[:2]), np.hypot(*pb[:2])
    yaw_a, yaw_b = np.arctan2(pa[1], pa[0]), np.arctan2(pb[1], pb[0])
    aside = reach_a * abs(np.sin(yaw_a - yaw_b))
    if reach_a >= reach_b - cfg.depth_m or aside >= ra + rb + cfg.corridor_m:
        return False
    if abs(pb[2] - pa[2]) > np.hypot(*(pb[:2] - pa[:2])):   # stacked: the `below` rule applies
        return False
    mates = touching(a, b, cfg) and reach_b - reach_a < cfg.mate_depth_m and aside > ra
    return not (mates and finger_clearance(pa, ra, pb, yaw_b) > 0)


def constraints(apples: dict, cfg: Rules = BASIC) -> set:
    """Constraint pairs (first, then) among `apples`, a dict name -> (root (3,), radius): in front and below, then
    those from `under_dz_m` and `beside_dz_m` in the order found, each only if it does not create a cycle."""
    apples = {name: (np.asarray(root, dtype=float), radius) for name, (root, radius) in apples.items()}
    pairs, wishes = set(), []       # in front and below; optional pairs: (pair to add, pair it replaces or None)
    for a, (pa, ra) in apples.items():
        for b, (pb, rb) in apples.items():
            if a == b:
                continue
            if in_front((pa, ra), (pb, rb), cfg):
                pairs.add((a, b))
            dz, dxy = pb[2] - pa[2], np.hypot(*(pb[:2] - pa[:2]))         # b above a?
            if cfg.stack_dz_m < dz < cfg.stack_reach_m and dxy < cfg.stack_dxy_m and dz > dxy:      # below
                upper_first = np.hypot(*pb[:2]) < np.hypot(*pa[:2]) - cfg.front_m
                pairs.add((b, a) if upper_first else (a, b))
                if upper_first and dz > cfg.under_dz_m:     # the hand passes under the upper apple
                    wishes.append(((a, b), (b, a)))
            elif dz > cfg.beside_dz_m and touching((pa, ra), (pb, rb), cfg):        # beside
                wishes.append(((a, b), None))
    for wanted, replaced in wishes:
        granted = (pairs - {replaced}) | {wanted}
        if not circular(granted):
            pairs = granted
    return pairs


def circular(pairs: set) -> bool:
    """Whether these pairs (first, then) contain a cycle."""
    while pairs:
        free = {first for first, _ in pairs} - {then for _, then in pairs}
        if not free:
            return True
        pairs = {(first, then) for first, then in pairs if first not in free}
    return False


def next_apple(apples: dict, visible=frozenset(), cfg: Rules = BASIC) -> str:
    """Next apple to pick among `apples` (those still on the tree): one that waits for no other; among those, one the
    wrist camera sees (its name is in `visible`) first, then the nearest to the camera's gaze point from home."""
    waiting = {then for _, then in constraints(apples, cfg)}
    free = [name for name in apples if name not in waiting]
    assert free, f"the constraints among {sorted(apples)} form a cycle"
    return min(free, key=lambda name: (name not in visible,
                                       np.linalg.norm(np.subtract(apples[name][0], cfg.gaze)), name))
