"""Pick planning on CPU: whether the arm can pick an apple of a unit and carry it to the basket, with the plan the
expert follows, or the stage that fails.

The motions are those of the hedge expert (`harvest.collect`). The hand approaches the apple along a straight line
through the grasp centre: level along the radial direction where possible (`grasp.approach`), otherwise turned,
tilted or rolled by the smallest angle that passes, within the limits of its `Hand`: QUIET in the SNAP row, with the
wrist nearly still, FREE in the hard row. Each stage must then pass in turn:
  approach  a joint-space line from home to the pregrasp, direct or through one of `vias`, then a straight line in
            (`motion.hand_line`);
  close     the sweep of each finger from open onto the apple;
  pull      the straight line the expert commands, leaning back toward the base (`grasp.pulled`), with a side step
            away from the nearest apple (`grasp.side_step`) only if needed: collision-checked down to the actual hand
            descent, each of DESCENTS_M in turn, and kinematics-checked along the whole commanded line
            (`grasp.Pick.planned_tug_m`), since the hand stops where the stem breaks, centimetres above the command;
  exit      straight back and level from each certified depth (`grasp.retreats`), the longest fraction that passes;
  carry     the joint-space lines of `expert.deposit` (folded, turned to the basket, above it), then straight down,
            from the deepest exit only (the expert starts where the stem broke, possibly the shallower depth).
The return from the basket to home is not checked.
On every straight hand line the wrist stays within the `Hand` limit; a joint-space line between two waypoints within
the limit stays within it.
The arm keeps ARM_MARGIN_M from static obstacles (wood, posts, ground, platform, static apples) and does not touch the
target until the fingers close on it; it may press PRESS_M into the other movable apples, and the held apple touches
nothing.
Every other apple stays on the tree during the checks, so the plans hold in any pick order.
"""
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from harvest.collect import expert, grasp, motion
from harvest.row import bank
from harvest.row.clearance import (CARRY_M, CUTOFF_M, OPEN_M, Obstacles, arm, basket_top, convex, placed, sweep,
                                   within_reach)
from harvest.row.bank import Apple

ARM_MARGIN_M = 0.005        # minimum distance of the arm from static obstacles: the arm lags its commands
PRESS_M = 0.010             # how far the arm may press into a movable apple
DESCENTS_M = (0.015, 0.025)    # actual hand descent in the pull: the stem breaks within it; the deeper if it passes
CLOSE_STEP_M = 0.001        # finger travel step when closing onto the apple
STAGES = ("unreachable", "approach", "close", "pull", "exit", "carry")
HOME = expert.HOME


def angle_from_level(direction) -> float:
    """Degrees between the hand of `direction` (azimuth from radial, tilt down, roll) and the level radial hand."""
    return float(np.degrees((hand(0.0, direction).inv() * hand(0.0, (0, 0, 0))).magnitude()))


def hand(yaw: float, direction) -> Rotation:
    """Hand orientation along azimuth yaw + direction[0], tilted down by direction[1] and rolled about its own axis by
    direction[2] (degrees)."""
    turn, tip, roll = np.radians(direction)
    return Rotation.from_quat(grasp.level(yaw + turn, tip), scalar_first=True) * Rotation.from_rotvec([0, 0, roll])


def directions(turns, tips, rolls) -> tuple:
    """All (turn, tip, roll) combinations, in degrees: the level radial hand first, then the others by angle from it."""
    return tuple(sorted(product(turns, tips, rolls),
                        key=lambda d: (round(angle_from_level(d), 3), abs(d[0]), abs(d[2]))))


@dataclass(frozen=True)
class Hand:
    """Limits on how far the hand may turn from the level radial hand: the directions tried, the maximum rotation of
    the wrist roll joints j4 and j6 from zero (`motion.reach`) and, with `view_m`, where the hand turns (`viewed`)."""
    directions: tuple
    wrist_rad: float
    view_m: float | None = None     # the hand moves level to this distance short of the level pregrasp, then turns


DIRECTIONS = directions((0, 10, -10, 20, -20, 30, -30), (0, 5, -5, 10, -10, 15, -15, 20, 30), (0, 15, -15, 30, -30))
QUIET = Hand(DIRECTIONS, motion.WRIST_RAD)
# On the hard row's spindles the straight entry of the QUIET hand hits wood and apples; FREE allows the wrist up to
# 45 deg and more directions. The hand turns only where the wrist camera sees the apple, so that a policy can infer
# the motion from the image
FREE = Hand(directions((0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60),
                       (0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 45), (0, 15, -15, 30, -30, 45, -45)),
            np.radians(45.0), view_m=0.10)


@dataclass(frozen=True)
class Plan:
    direction: tuple        # degrees: azimuth from radial, tilt down, roll
    hand: np.ndarray        # (4,) wxyz
    pregrasp: np.ndarray    # (3,) fingertips, relative to the arm root
    grasp: np.ndarray       # (3,)
    yaw: float              # azimuth of the radial line through the grasp centre
    stops: np.ndarray       # (S, 6) joint waypoints from home to the pregrasp
    side: np.ndarray        # (3,) side step of the pull
    descent_m: float        # actual hand descent certified in the pull
    retreat_share: float    # fraction of grasp.DEFAULT.retreat_m, straight back
    pressed: tuple          # movable apples the arm comes within ARM_MARGIN_M of


@dataclass
class World:
    """Obstacles a plan is checked against: `still` and the movable apples, by name, with roots and radii in the form
    `grasp` expects, and the path over the basket (`expert.basket_way`)."""
    still: Obstacles
    moving: Obstacles
    names: list[str]
    hulls: dict             # name -> (V, 3) body corners, world
    roots: dict             # name -> (root (3,) relative to the arm root, radius)
    basket: tuple


def as_grasp(apple: Apple) -> tuple[np.ndarray, float]:
    """The apple in the form `grasp` expects, for any model: the body's horizontal radius, and the root (relative to
    the arm root) one radius below the body centre, so that the grasp centre is grasp.DEFAULT.lift radii above the
    body centre. The simulator computes the same from the live pose (`harvest.row.scenes.roots`)."""
    return apple.position + apple.rotation @ apple.centre - bank.ARM_ROOT - apple.radius * grasp.UP, apple.radius


def way(root, radius: float, direction) -> grasp.Approach:
    """Pregrasp and grasp on the line through the grasp centre along the hand of `direction`."""
    level = grasp.approach(root, radius)
    turned = hand(level.yaw, direction)
    along, middle = turned.apply([0.0, 0.0, 1.0]), level.grasp - grasp.DEFAULT.forward_m * grasp.radial(level.yaw)
    return grasp.Approach(middle - grasp.DEFAULT.standoff_m * along, middle + grasp.DEFAULT.forward_m * along,
                          level.yaw, turned.as_quat(scalar_first=True))


def vias(pregrasp: torch.Tensor, yaw: float) -> list[list[torch.Tensor]]:
    """Joint waypoints tried from home to the pregrasp: direct, then through the folded arm turned toward the apple."""
    return [[HOME, pregrasp], [HOME, torch.tensor(grasp.tuck(yaw), dtype=HOME.dtype), pregrasp]]


def viewed(pregrasp: torch.Tensor, root, radius: float, back_m: float) -> list[list[torch.Tensor]]:
    """`vias` through a view pose: the hand level along the radial direction with the wrist still, `back_m` short of
    the level pregrasp, in front of the apple with the apple in view; from there the hand turns to the pregrasp
    orientation. An empty list if the arm cannot reach the view pose."""
    level = grasp.approach(root, radius)
    tuck = torch.tensor(grasp.tuck(level.yaw), dtype=HOME.dtype)
    view = motion.reach(level.pregrasp - back_m * grasp.radial(level.yaw), level.quaternion, HOME, tuck)
    if view is None:
        return []
    view = view.to(pregrasp.dtype)
    return [[HOME, view, pregrasp], [HOME, tuck, view, pregrasp]]


class Slack:
    """Distances minus margins at a waypoint: the arm (or the bodies in `only`) against static obstacles and against
    the movable apples, with the target margin given by `target` (None leaves the target out); with an apple in the
    hand, also that apple against both. Movable apples that the arm comes within ARM_MARGIN_M of are added to
    `pressed`, and from then on the arm may press PRESS_M into them."""

    def __init__(self, world: World, name: str, pressed: set, target: float | None, only=(), carried=None):
        self.world, self.only, self.carried, self.pressed = world, only, carried, pressed
        self.target = world.names.index(name)
        self.margin_target = target

    def __call__(self, waypoint) -> np.ndarray:
        parts = arm().parts(waypoint, self.only)
        moving = self.world.moving.distances(parts)
        self.pressed.update(self.world.names[i] for i in np.nonzero(moving < ARM_MARGIN_M)[0] if i != self.target)
        margins = np.array([-PRESS_M if n in self.pressed else ARM_MARGIN_M for n in self.world.names])
        margins[self.target] = -np.inf if self.margin_target is None else self.margin_target
        out = [self.world.still.distances(parts).min(initial=CUTOFF_M) - ARM_MARGIN_M, (moving - margins).min()]
        if self.carried is not None:            # the held apple must touch nothing
            apple = placed("apple", *self.carried, arm().frames(waypoint)[arm().hand])
            moving = self.world.moving.distances([apple])
            moving[self.target] = np.inf
            out += [self.world.still.distances([apple]).min(initial=CUTOFF_M), moving.min()]
        return np.array(out)


def waypoints(path: torch.Tensor, opening: float) -> np.ndarray:
    """(K, 7): a joint path (K, 6) with the finger travel appended."""
    path = path.double().numpy()
    return np.concatenate([path, np.full((len(path), 1), opening)], axis=1)


def closed_on(world: World, name: str, q: np.ndarray) -> float:
    """Finger travel at which the fingers, closing from open at joints q (6,), touch the apple `name`."""
    target = Obstacles(hulls=[world.hulls[name]])
    for travel in np.arange(OPEN_M, 0.0, -CLOSE_STEP_M):
        if target.distances(arm().parts(np.append(q, travel), ("link7", "link8"))).min() <= 0.0:
            return float(travel)
    return 0.0


def plan(world: World, name: str, hand: Hand = QUIET) -> Plan | str:
    """Plan for the apple `name` of `world.names`, or the furthest stage reached by any direction, where it failed."""
    root, radius = world.roots[name]
    others = [n for n in world.names if n != name]
    reached = 0
    for direction in hand.directions:
        result = attempt(world, name, root, radius, others, direction, hand)
        if isinstance(result, Plan):
            return result
        reached = max(reached, STAGES.index(result))
    return STAGES[reached]


def attempt(world: World, name: str, root, radius: float, others: list[str], direction,
            hand: Hand = QUIET) -> Plan | str:
    """Check one direction through every stage within the `hand` limits: return its plan, or the stage that fails."""
    w = way(root, radius, direction)
    turn = Rotation.from_quat(w.quaternion, scalar_first=True).as_matrix()
    if not all(within_reach(tip, turn) for tip in (w.pregrasp, w.grasp)):
        return "unreachable"
    tuck = torch.tensor(grasp.tuck(w.yaw), dtype=HOME.dtype)
    pre = motion.reach(w.pregrasp, w.quaternion, HOME, tuck, wrist=hand.wrist_rad)
    if pre is None or turned_away(pre, w.quaternion):
        return "unreachable"
    entry = motion.hand_line(pre, torch.tensor(w.grasp), hand.wrist_rad)
    if entry is None:
        return "unreachable"
    pressed = set()

    def passes(paths: list[np.ndarray], target: float | None = None, only=(), carried=None) -> bool:
        """Whether every path (K, 7) is clear; the apples they press are added to the plan's only if all are clear."""
        trial = set(pressed)
        if not all(sweep(path, Slack(world, name, trial, target, only, carried)) for path in paths):
            return False
        pressed.update(trial)
        return True
    ways = viewed(pre, root, radius, hand.view_m) if hand.view_m else vias(pre, w.yaw)
    stops = next((s for s in ways if passes([waypoints(motion.joint_line(*s), OPEN_M)], target=0.0)), None)
    if stops is None or not passes([waypoints(entry, OPEN_M)], target=0.0):      # the open hand must clear the target
        return "approach"
    q = entry[-1].double().numpy()
    shut = closed_on(world, name, q)
    if not passes([np.array([np.append(q, OPEN_M), np.append(q, shut)])], only=("link7", "link8")):
        return "close"
    hold = np.linalg.inv(arm().frames(np.append(q, shut))[arm().hand])
    corners = world.hulls[name] @ hold[:3, :3].T + hold[:3, 3]
    assert np.linalg.norm(corners - arm().tip, axis=1).max() <= CARRY_M, f"{name} is beyond clearance.levers' bound"
    carried = (convex(corners), corners)       # the apple held at its hanging pose, in the hand frame
    check = lambda *paths: passes([waypoints(p, shut) for p in paths], carried=carried)     # noqa: E731
    depths, side = pull(world, root, radius, others, w, entry[-1], check, hand.wrist_rad)
    deep = grasp.pulled(w.grasp, w.yaw, side, grasp.DEFAULT.planned_tug_m)
    if not depths or motion.hand_line(entry[-1], torch.tensor(deep), hand.wrist_rad) is None:
        return "pull"
    share = exit_share(depths, w.yaw, check, hand.wrist_rad)
    if share is None:
        return "exit"
    back = motion.hand_line(depths[-1][1], torch.tensor(grasp.retreats(motion.pose(depths[-1][1])[0], w.yaw)[share]))
    folded, above, down = world.basket
    carry = motion.joint_line(back[-1], torch.tensor(grasp.tuck(w.yaw), dtype=back.dtype), folded.to(back.dtype),
                              above.to(back.dtype))
    if not check(carry, down):
        return "carry"
    return Plan(tuple(direction), w.quaternion, w.pregrasp, w.grasp, w.yaw, torch.stack(stops).double().numpy(), side,
                depths[-1][0], grasp.DEFAULT.retreat_shares[share], tuple(sorted(pressed)))


def pull(world: World, root, radius: float, others: list[str], w: grasp.Approach, q: torch.Tensor, check,
         wrist: float):
    """Certified pull depths, each with the joints at its end, and the side step: none, or a step away from the
    nearest apple if the shallowest depth fails without one. The wrist stays within `wrist` (rad)."""
    aside = grasp.side_step(root, radius, [world.roots[n][0] for n in others], [world.roots[n][1] for n in others])
    for side in (np.zeros(3), aside) if aside.any() else (np.zeros(3),):
        depths = []
        for depth in DESCENTS_M:
            goal = grasp.pulled(w.grasp, w.yaw, side, depth)
            path = motion.hand_line(q, torch.tensor(goal), wrist)
            if path is None or not check(path):
                break
            depths.append((depth, path[-1]))
        if depths:
            return depths, side
    return [], np.zeros(3)


def exit_share(depths: list, yaw: float, check, wrist: float) -> int | None:
    """Index of the longest of grasp.DEFAULT.retreat_shares by which the hand can back out level from every depth,
    with the wrist within `wrist` (rad)."""
    for share in range(len(grasp.DEFAULT.retreat_shares)):
        lines = [motion.hand_line(q, torch.tensor(grasp.retreats(motion.pose(q)[0], yaw)[share]), wrist)
                 for _, q in depths]
        if all(line is not None for line in lines) and check(*lines):
            return share
    return None


def turned_away(q: torch.Tensor, quaternion) -> bool:
    """Whether `motion.reach` dropped the hand azimuth for q, so that the hand points along another direction."""
    got = Rotation.from_quat(motion.pose(q)[1], scalar_first=True)
    return bool(np.degrees((got.inv() * Rotation.from_quat(quaternion, scalar_first=True)).magnitude()) > 1.0)


def basket_way() -> tuple:
    """`expert.basket_way` for the Scout's basket: the folded arm turned toward it, above it, and the path down."""
    way = expert.basket_way(SimpleNamespace(basket_top=basket_top()), expert.DEFAULT)
    assert way is not None, "the arm cannot get over the Scout's basket (expert.basket_way): no apple can be carried"
    return way
