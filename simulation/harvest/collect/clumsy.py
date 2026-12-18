"""Clumsy expert: drives the arm in DAgger without a policy (`scripts/dagger.py --clumsy`), so that the scripted
expert has failures to recover from before a trained policy exists.

It is the scripted expert, with the same pick order, but at every pick it draws a typical error of a policy on the
real arm (`Miss`):
- small: the hand stops a few centimetres short of the grasp, or above, below or beside it, by just enough to miss:
  the fingers close on nothing, or brush the apple and set it swinging;
- wide: the hand aims 6-9 cm off the grasp, in a direction drawn on the hemisphere facing the arm;
- drop: the hand aims at the apple, but the stem breaks during the approach; the apple falls, and the hand continues
  and closes where the apple was.
The arm then stays there with the gripper closed until the takeover gate hands it to the expert (`harvest.takeover`):
a missed grasp if the fingers closed on nothing, otherwise, since the arm is still, a stall or a rest at home. The
expert recovers from the current arm position (`expert.recover`): after a missed grasp or a stall it retries the
apple nearest to the fingertips (the missed one), or another apple if that one fell or must wait for another; after a
rest at home it picks the next apple in pick order; with no apple left it returns home and stays. If the fingers grip
the apple anyway, the pick continues as the expert's: pull, basket, home and the next apple; in the row, a grip short
of the plan's grasp stays there.

In the orchard row a plan checks only the path from home to its apple: there the hand only stops short on the plan's
line, or the apple drops (`ROW`), and the expert returns home along the path the arm took (`way_back`) before picking
again.

The clumsy steps are never recorded: the dataset holds only the expert's corrections.
"""
from dataclasses import dataclass

import numpy as np

import torch

from harvest.collect import expert, grasp, motion, order

SITUATIONS = ("small", "wide", "drop")
DIRECTIONS = {"short": (-1.0, 0.0, 0.0), "up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0), "side": (0.0, 1.0, 0.0)}


@dataclass(frozen=True)
class Miss:
    small: float = 0.5              # fractions of the picks that miss small and whose apple drops; the rest miss wide
    drop: float = 0.25
    # small miss: one of these directions from the grasp, at a distance (m) between these
    small_m: tuple[tuple[str, float, float], ...] = (("short", 0.045, 0.055), ("up", 0.04, 0.05),
                                                     ("down", 0.05, 0.06), ("side", 0.055, 0.065))
    # wide miss: from 6 cm off, the fingers (112 mm apart when open, 42 mm closed, `order.SLICES`) close beside any
    # hedge apple, and from about 10 cm off they pass it untouched
    wide_m: tuple[float, float] = (0.06, 0.09)
    drop_m: tuple[float, float] = (0.05, 0.15)      # the stem breaks with the fingertips this far from the apple


MISS = Miss()
# row: only short misses on the plan's line (checked by the plan with the hand open), or the apple drops
ROW = Miss(small=0.75, drop=0.25, small_m=(("short", 0.045, 0.055),))


def drive(world, apples: set[str], last: expert.Step, rng: np.random.Generator, picks: list, trail: list,
          miss: Miss = MISS, cfg: expert.Expert = expert.DEFAULT):
    """Starting from the arm's last command `last`, attempt the next of `apples` in pick order with a drawn miss until
    a pick fails, then stay there with the gripper closed: an endless generator of unrecorded steps. Random draws come
    from `rng`; each pick is appended to `picks` (apple, situation, aim offset from the grasp, outcome); `trail` holds
    the arm commands since the last pick started (at home in the row), including the trip to the basket."""
    arm, basket = expert.Arm(), expert.basket_way(world, cfg)
    arm.q, arm.grip = last.arm.clone(), last.gripper
    while basket is not None and (left := {name: apple for name, apple in world.tree().items() if name in apples}):
        seen = yield from expert.look(world, arm, cfg)
        name = order.next_apple(left, seen, cfg.rules)
        situation, aside, near = aim(rng, miss)
        went = {"apple": name}
        trail[:] = [arm.q]
        yaw, plan, problem = yield from watched(world, expert.pick(world, arm, name, cfg, aside), near, went, trail)
        aimed = {f"{axis}_cm": round(float(cm), 1) + 0.0 for axis, cm in zip(("along", "across", "up"), aside * 100)}
        picks.append(went | {"situation": situation, "outcome": problem or "held", **aimed})
        if problem == "target_gone":    # a policy does not notice the fall: it closes where the apple was
            yield from expert.close(world, arm, cfg)
        if problem:     # closed on nothing (no_grip), unreachable, held but on its stem (no_detach, gripped_short)
            break
        yield from recorded(expert.deposit(world, arm, yaw, plan, basket, cfg), trail)
        yield from arm.hold(cfg.home_hold)
    while True:
        yield arm.step()


def aim(rng: np.random.Generator, miss: Miss = MISS) -> tuple[str, np.ndarray, float | None]:
    """Situation of a pick; aim offset (3,) from the grasp, in metres along the approach (never past the grasp), to
    its left and up; and for a drop, the fingertip distance at which the stem breaks (else None). Always draws seven
    numbers, so the draws of later picks do not depend on the situation."""
    which, way, share, sign = rng.random(4)
    wide = rng.normal(size=3)
    if which < miss.small:
        direction, lo, hi = miss.small_m[int(way * len(miss.small_m))]
        sign = 1.0 if direction != "side" or sign < 0.5 else -1.0
        return "small", sign * (lo + share * (hi - lo)) * np.array(DIRECTIONS[direction]), None
    if which < miss.small + miss.drop:
        return "drop", np.zeros(3), miss.drop_m[0] + share * (miss.drop_m[1] - miss.drop_m[0])
    wide[0] = -abs(wide[0])
    return "wide", (miss.wide_m[0] + share * (miss.wide_m[1] - miss.wide_m[0])) * wide / np.linalg.norm(wide), None


def way_back(trail: list) -> torch.Tensor:
    """Path (T, 6) from the arm's last command back to the start of its `trail` of commands: the path the arm has
    just followed, the only way back that the row plans check."""
    return torch.stack(trail[::-1])


def recorded(steps, trail: list):
    """Yield these steps, appending their commands to `trail`."""
    for step in steps:
        trail.append(step.arm)
        yield step


def watched(world, steps, near: float | None, went: dict, trail: list):
    """Yield the steps of a pick, keeping their target in went["apple"] (the wrist camera may switch it during the
    approach) and appending their commands to `trail`; with `near`, break the target's stem once the fingertips are
    within `near` metres of it."""
    while True:
        try:
            step = next(steps)
        except StopIteration as done:
            return done.value
        went["apple"] = step.target or went["apple"]
        trail.append(step.arm)
        tree = world.tree()
        if near and step.target in tree:
            root, radius = tree[step.target]
            if np.linalg.norm(motion.pose(world.joints())[0] - (root + radius * grasp.UP)) < near:
                world.drop(step.target)
        yield step
