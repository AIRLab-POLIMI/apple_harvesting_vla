"""Scripted expert: one episode of automatic demonstration collection, as a sequence of control-step commands.

For each apple the arm moves to a pregrasp in front of it, approaches in a straight line, waits for the joints to
reach the command, closes the gripper until contact, pulls the apple off its stem, backs out, folds, moves over the
basket, lowers, releases and returns home. Four rules make the demonstrations easier for a policy to learn from:
- the wrist camera decides the target: the arm first goes for an apple visible in the wrist image, and switches target
  during the approach when another apple becomes dominant in the image (`vision`), so the target can be inferred from
  the image;
- when two apples hang one above the other or touch side by side, the lower one is picked first, and the pull steps
  away from the nearest apple (`order`, `grasp`), so one pick does not knock the others off;
- the path to the basket is the same every time;
- the wrist roll joints j4 and j6 stay close to zero and the hand stays level (`motion`); the hand tilts only where a
  level hand cannot reach: up for a high, distant apple, down for a low one, and down over the basket.

On the hedge there are no obstacles, so the arm moves between poses along straight lines in joint space. In the
orchard row the trees are obstacles, and each apple to pick has a plan checked against them on CPU
(`harvest.row.picks`): the arm follows the plan's waypoints from home, approaches along a straight line of the hand,
pulls with the plan's side step until the stem breaks and no further (so the hand stays where the check placed it),
and backs out in a straight line by the longest fraction the check accepted. The expert reads the plan once per
apple; in the row the target never switches during the approach, because plans start from home.

An episode is a generator, as in the evaluation: it yields a `Step` per control step and returns KEPT, or the reason
the demonstration is discarded. It starts with the arm at home, the gripper closed and the apples settled. It reads
the simulator through a `world` object (`harvest.collect.view`), with all positions in the arm base frame:
    joints()        measured arm joints (6,), radians
    tree()          apples still on their stems, {name: (root (3,), radius)} as `grasp` expects them
    detached()      names of the apples off their stems; in_basket(): names of those that entered the basket
    tau()           gripper force, as the policies read it
    wrist()         prominence of each apple of the scene in the wrist image, {name: score}, see
                    `vision.prominence`
    plan(name)      pick plan of the apple, a `harvest.row.scenes.Plan`; None where the expert plans its own path
    held(tip, within_m)  whether an apple off its stem and not in the basket is within `within_m` of the fingertips
                    at `tip` (3,), i.e. held in the hand; `recover` takes it to the basket
    basket_top      centre of the top of the basket cavity (3,)
"""
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from harvest import joints, outcome
from harvest.collect import grasp, motion, order, vision

HOME = torch.tensor(joints.HOME[:6])        # arm joints at home
KEPT = "kept"


@dataclass(frozen=True)
class Expert:
    """Parameters of the scripted expert, with pick order `order.CAREFUL`. Gripper commands range from 0 (closed) to
    100 (open)."""
    look_frames: int = 3            # frames at rest that vote on which apples the wrist camera sees
    open: float = 70.0              # gripper opening during the approach,
    open_rate: float = 3.5          # reached and left at this rate per step
    approach_speed: float = 0.45    # approach speed, fraction of the arm's top speed,
    cruise_m_s: float = 0.195       # with the fingertips at most this fast while far from the apple,
    brake_m: float = 0.170          # decelerating over this distance
    slow_m_s: float = 0.085         # down to this speed
    slow_m: float = 0.080           # kept over this last stretch
    arrive_rad: float = 0.015       # the arm has arrived when every joint is within this of its command,
    arrive_steps: int = 26          # or after this many steps
    close_steps: int = 30           # steps of the open-to-closed ramp, which stops at contact,
    close_settle: int = 8           # then steps the grip is held before pulling
    contact_tau: float = 1.2        # gripper force that means the apple is held; if the force is below it after
    squeeze_steps: int = 16         # settling, the gripper closes fully over this many steps,
    firm_steps: int = 3             # until the force holds for this many consecutive steps
    past_detach_m: float = 0.035    # without a plan, the pull continues until the hand is this far below the break
    free_pace: float = 1.0          # to the basket and back home: fraction of the arm's top speed and acceleration
    basket_hold: int = 8            # steps over the basket before releasing
    home_hold: int = 10             # steps at home between two apples and after the last one
    rest_home: int = 90             # steps a correction waits at home when no apple is left: the task is done
    home_rad: float = 0.15          # the demonstration is kept if it ends with every joint within this of home
    held_tau: float = 0.5           # gripper force above which the gripper holds something,
    held_m: float = 0.08            # and a detached apple's body within this distance of the fingertips
    most: int = outcome.Rules.deliveries    # maximum apples picked per episode: the evaluation's goal
    wrist: vision.Wrist = vision.Wrist()
    rules: order.Rules = order.CAREFUL
    pick: grasp.Pick = grasp.DEFAULT


DEFAULT = Expert()
# faster free motion (toward the apple until it is near, to the basket and back home); experimental, selected by
# --fast in collect.py and eval.py
FAST = Expert(approach_speed=0.7, cruise_m_s=0.30, free_pace=1.5)


class Step(NamedTuple):
    arm: torch.Tensor       # (6,) joint command, radians
    gripper: float          # 0 (closed) to 100 (open)
    record: bool            # whether this step is recorded in the dataset
    target: str | None      # apple being approached, gripped or pulled


class Arm:
    """Last command sent to the arm; yields steps from it."""

    def __init__(self):
        self.q, self.grip, self.record, self.target = HOME.clone(), 0.0, False, None

    def step(self, q: torch.Tensor | None = None, grip: float | None = None) -> Step:
        self.q, self.grip = self.q if q is None else q, self.grip if grip is None else grip
        return Step(self.q, self.grip, self.record, self.target)

    def hold(self, steps: int):
        for _ in range(steps):
            yield self.step()

    def follow(self, *paths: torch.Tensor, pace: float = 1.0):
        """Follow these paths, joined into one motion that starts and ends at rest, at `pace` times the arm's top
        speed and acceleration."""
        for q in motion.retime(torch.cat(paths), pace * motion.MAX_SPEED, accel=pace * motion.MAX_ACCEL):
            yield self.step(q)


def episode(world, apples: set[str], cfg: Expert = DEFAULT, idle_steps: int = 0):
    """Pick the apples in `apples` (all of them on the hedge, those with a plan in the row), at most `cfg.most`, then
    stay at home for `idle_steps` so that a policy learns when the task is done. Returns KEPT if the picked apples are
    in the basket and the arm is back home, otherwise the failure: no_basket_path, unreachable, target_gone, no_grip,
    no_detach, apple_knocked, apple_dropped or not_home."""
    arm, basket, picked = Arm(), basket_way(world, cfg), 0
    if basket is None:
        return "no_basket_path"
    before = world.detached()       # already off their stems: the evaluation restarts episodes after a reset
    seen = yield from look(world, arm, cfg)
    arm.record = True       # the demonstration starts with the first approach
    while picked < cfg.most and (left := {name: apple for name, apple in world.tree().items() if name in apples}):
        yaw, plan, problem = yield from pick(world, arm, order.next_apple(left, seen, cfg.rules), cfg)
        if problem:
            return problem
        picked += 1
        yield from deposit(world, arm, yaw, plan, basket, cfg)
        yield from arm.hold(cfg.home_hold)
        seen = yield from look(world, arm, cfg)
    if len(world.detached() - before) > picked:
        return "apple_knocked"      # an apple fell while another was picked
    if len(world.in_basket() - before) != picked:
        return "apple_dropped"      # dropped on the way to the basket
    yield from arm.hold(idle_steps)
    return KEPT if (world.joints() - HOME).abs().max() < cfg.home_rad else "not_home"


def recover(world, apples: set[str], last: Step, retreat: bool, back: torch.Tensor | None = None,
            cfg: Expert = DEFAULT):
    """Take over the arm from a policy whose last command was `last`: put one of `apples` in the basket and return
    home, recording every step. An apple already off its stem and in the gripper goes straight to the basket.
    Otherwise, with `retreat` (the arm is among the apples), the gripper opens and the hand backs straight out from
    where it is; then the arm retries the apple nearest to the fingertips, if the pick order allows it. Without
    `retreat`, it picks the next apple as `episode` would. If `apples` is empty there is nothing to pick: the hand
    backs out, the arm returns home and waits there `cfg.rest_home` steps. In the orchard row plans are checked only
    from home: the open hand returns home along `back` (T, 6), the path the arm took from home (`clumsy.way_back`),
    and picks from there. Returns KEPT, or the failure as in `episode`."""
    assert back is None or retreat, "`back` needs `retreat`: it brings the arm home from among the apples"
    if back is not None and (back[0] - last.arm).abs().max() > 1e-4:
        return "off_trail"          # `back` does not start at the arm: it is not the path the arm came along
    arm, basket = Arm(), basket_way(world, cfg)
    arm.q, arm.grip, arm.record = last.arm.clone(), last.gripper, True
    if basket is None:
        return "no_basket_path"
    detached, delivered = world.detached(), world.in_basket()
    tip = motion.pose(world.joints())[0]
    yaw = float(np.arctan2(tip[1], tip[0]))
    holding = carried = holds(world, tip, cfg)
    if holding and back is not None:
        return "held_off_plan"      # a detached apple is in the hand: in the row no checked path leads from here
        # to the basket
    if holding:
        yield from deposit(world, arm, yaw, None, basket, cfg)
    else:
        if retreat:
            for value in motion.ramp(arm.grip, cfg.open, cfg.open_rate):
                yield arm.step(grip=value)
            yield from arm.follow(back_out(world, arm, yaw, None, cfg)[0] if back is None else back)
        left = {name: apple for name, apple in world.tree().items() if name in apples}
        if apples and not left:     # the last apple fell while the hand backed out
            return "apple_knocked"
        if left:
            seen = yield from look(world, arm, cfg)
            name = retried(world, left, tip, seen, cfg) if retreat else order.next_apple(left, seen, cfg.rules)
            yaw, plan, problem = yield from pick(world, arm, name, cfg)
            if problem:
                return problem
            yield from deposit(world, arm, yaw, plan, basket, cfg)
            carried = True
        else:
            if back is None:        # after following `back` the arm is already home
                folded, ahead = (torch.tensor(grasp.tuck(turn), dtype=HOME.dtype) for turn in (yaw, 0.0))
                yield from arm.follow(motion.joint_line(arm.q, folded, ahead, HOME))
            yield from arm.hold(cfg.rest_home)
    yield from arm.hold(cfg.home_hold)
    if len(world.detached() - detached) > (carried and not holding):
        return "apple_knocked"
    if carried and not world.in_basket() - delivered:
        return "apple_dropped"
    return KEPT if (world.joints() - HOME).abs().max() < cfg.home_rad else "not_home"


def holds(world, tip: np.ndarray, cfg: Expert = DEFAULT) -> bool:
    """Whether the fingertips at `tip` (3,) hold a detached apple: one within `cfg.held_m` of them, with the gripper
    force above `cfg.held_tau`."""
    return world.held(tip, cfg.held_m) and world.tau() > cfg.held_tau


def retried(world, left: dict, tip: np.ndarray, seen: set[str], cfg: Expert) -> str:
    """The apple whose grasp point (the plan's, if it has one) is nearest to the fingertips at `tip` (3,); if that apple
    must wait for another one, the next apple in pick order."""
    def grasp_of(name: str) -> np.ndarray:
        plan = world.plan(name)
        return grasp.approach(*left[name], cfg.pick).grasp if plan is None else np.asarray(plan.grasp)
    name = min(left, key=lambda apple: np.linalg.norm(grasp_of(apple) - tip))
    waiting = {then for _, then in order.constraints(left, cfg.rules)}
    return order.next_apple(left, seen, cfg.rules) if name in waiting else name


def look(world, arm: Arm, cfg: Expert):
    """Hold still for a few frames; return the apples the wrist camera sees in most of them."""
    votes = Counter()
    for _ in range(cfg.look_frames):
        yield arm.step()
        votes.update(name for name, score in world.wrist().items() if score >= cfg.wrist.min_score)
    return {name for name, count in votes.items() if 2 * count > cfg.look_frames}


def pick(world, arm: Arm, name: str, cfg: Expert, aside: np.ndarray | None = None):
    """Approach, grip and pull one apple. With `aside` (3,) the hand aims that far off the grasp point, as applied by
    `found` on the hedge and `planned` in the row. Returns the approach azimuth, the plan (None on the hedge) and
    None, or None, None and the failure."""
    plan = world.plan(name)
    name, way = yield from approach(world, arm, name, plan, cfg, aside)
    if way is None:
        return None, None, "unreachable"
    for _ in range(cfg.arrive_steps):       # the arm lags its commands: closing now would close short of the apple
        if (world.joints() - arm.q).abs().max() < cfg.arrive_rad:
            break
        yield arm.step()
    if name in world.detached():            # the apple fell during the approach: do not close on nothing
        return None, None, "target_gone"
    if not (yield from close(world, arm, cfg)):
        return None, None, "no_grip"
    if plan and aside is not None and aside.any():
        return None, None, "gripped_short"      # short of the plan's grasp: the plan's pull is not checked from here
    if not (yield from pull(world, arm, name, way, plan, cfg)):
        return None, None, "no_detach"
    arm.target = None
    return way.yaw, plan, None


def approach(world, arm: Arm, name: str, plan, cfg: Expert, aside: np.ndarray | None = None):
    """Move to the pregrasp and approach in a straight line, opening the gripper. Without a plan the wrist camera may
    switch the target during the approach: the arm then restarts toward the new apple from where it is. Returns the
    apple reached and its approach, or None for the approach."""
    switches = 0 if plan else cfg.wrist.max_switches
    for switch in range(switches + 1):
        way, path = planned(arm, plan, aside) if plan else found(world, arm, name, cfg, aside)
        if path is None:
            return name, None
        arm.target, opening, wanted = name, motion.ramp(arm.grip, cfg.open, cfg.open_rate), []
        slowly = motion.retime(path, cfg.approach_speed * motion.MAX_SPEED, tip_speed=lambda left: arrival(left, cfg))
        for k, q in enumerate(slowly):
            yield arm.step(q, opening[min(k, len(opening) - 1)])
            if switch < switches:
                wanted = [*wanted, challenger(world, name, cfg)][-cfg.wrist.stable_frames:]
                if len(wanted) == cfg.wrist.stable_frames and wanted[0] is not None and len(set(wanted)) == 1:
                    break       # the same rival apple for `stable_frames` consecutive frames
        else:
            return name, way
        name = wanted[0]


def found(world, arm: Arm, name: str, cfg: Expert, aside: np.ndarray | None = None
          ) -> tuple[grasp.Approach, torch.Tensor | None]:
    """Hedge approach to an apple: hand level along the radial direction, otherwise tilted by the smallest angle that
    reaches; and the path (T, 6) from the arm's last command, or None. With `aside` (metres along the approach, to its
    left and up), the approach is offset by that much from the grasp point: the clumsy expert's aim (`clumsy`)."""
    way = grasp.approach(*world.tree()[name], cfg.pick)
    if aside is not None:
        shift = aside @ np.array([grasp.radial(way.yaw), grasp.radial(way.yaw + np.pi / 2), grasp.UP])
        way = way._replace(pregrasp=way.pregrasp + shift, grasp=way.grasp + shift)
    entries = (entry(arm.q, way, hand) for hand in grasp.hands(way.yaw, cfg.pick))
    return way, next((path for path in entries if path is not None), None)


def planned(arm: Arm, plan, aside: np.ndarray | None = None) -> tuple[grasp.Approach, torch.Tensor | None]:
    """Row approach from a plan: from the arm's last command (home) through the plan's waypoints to the pregrasp, then
    straight in with the plan's hand orientation; and the path (T, 6), or None. With `aside` (3,) the hand stops
    -aside[0] metres short of the grasp on the same line: the clumsy expert's miss (`clumsy.ROW`), the only one the
    plan's check covers."""
    stops = torch.tensor(plan.stops, dtype=HOME.dtype)
    way = grasp.Approach(np.array(plan.pregrasp), np.array(plan.grasp), plan.yaw, np.array(plan.hand))
    goal, length = way.grasp, np.linalg.norm(way.grasp - way.pregrasp)
    if aside is not None:
        assert -length < aside[0] <= 0 and not aside[1:].any(), \
            f"in the row the hand can only stop short of the grasp, past the pregrasp: got {aside}"
        goal = way.grasp + aside[0] * (way.grasp - way.pregrasp) / length
    line = motion.hand_line(stops[-1], torch.tensor(goal))
    return way, None if line is None else torch.cat([motion.joint_line(arm.q, *stops[1:]), line[1:]])


def arrival(left: torch.Tensor, cfg: Expert) -> torch.Tensor:
    """Fingertip speed limit (m/s) with `left` metres of approach remaining: `cfg.slow_m_s` over the last
    `cfg.slow_m`; before that it rises smoothly to `cfg.cruise_m_s` over `cfg.brake_m`."""
    u = ((left - cfg.slow_m) / cfg.brake_m).clamp(0, 1)
    return cfg.slow_m_s + (cfg.cruise_m_s - cfg.slow_m_s) * u**3 * (10 - 15 * u + 6 * u**2)


def entry(joints: torch.Tensor, way: grasp.Approach, hand: np.ndarray) -> torch.Tensor | None:
    """Path (T, 6) from `joints` to the pregrasp and straight in to the grasp, with hand orientation `hand` (4,);
    None if the arm cannot follow it."""
    front = motion.reach(way.pregrasp, hand, joints, grasp.tuck(way.yaw))
    line = None if front is None else motion.hand_line(front, torch.tensor(way.grasp))
    return None if line is None else torch.cat([motion.joint_line(joints, front), line[1:]])


def challenger(world, name: str, cfg: Expert) -> str | None:
    """The apple the wrist camera prefers over `name`, unless the pick order forbids the switch: the other apple must
    not be waiting for an apple still on the tree, nor touch `name` (the hand would push it)."""
    tree, seen = world.tree(), world.wrist()
    if name not in tree:        # the target fell during the approach: the pick ends without a switch
        return None
    names = list(seen)
    pickable = torch.tensor([apple in tree and apple in world.targets for apple in names])
    rival = vision.rival(torch.tensor(list(seen.values())), names.index(name), pickable, cfg.wrist)
    other = None if rival is None else names[rival]
    if other is None or order.touching(tree[name], tree[other], cfg.rules):
        return None
    return None if other in {then for _, then in order.constraints(tree, cfg.rules)} else other


def close(world, arm: Arm, cfg: Expert):
    """Close the gripper until contact and hold that command while the grip settles; if the force has dropped by
    then, `squeeze`. Returns whether the apple is held."""
    held = False
    for value in motion.ramp(arm.grip, 0.0, cfg.open / cfg.close_steps) + [0.0] * cfg.close_settle:
        held = held or world.tau() >= cfg.contact_tau
        yield arm.step(grip=arm.grip if held else value)
    if world.tau() >= cfg.contact_tau:
        return True
    return (yield from squeeze(world, arm, cfg))


def squeeze(world, arm: Arm, cfg: Expert):
    """Close from the settled position to fully closed over `cfg.squeeze_steps` steps, stopping once the force has
    held for `cfg.firm_steps` consecutive steps. Returns whether it did."""
    start, firm = arm.grip, 0       # firm: consecutive steps with the force above contact_tau
    for k in range(1, cfg.squeeze_steps + 1):
        yield arm.step(grip=start * (1 - k / cfg.squeeze_steps))
        firm = firm + 1 if world.tau() >= cfg.contact_tau else 0
        if firm == cfg.firm_steps:
            return True
    return False


def pull(world, arm: Arm, name: str, way: grasp.Approach, plan, cfg: Expert):
    """Pull down and back, stepping away from the nearest apple, until the stem breaks. Without a plan, continue
    `cfg.past_detach_m` past the break. With a plan, follow a straight line of the hand with the plan's side step, no
    further than its check covered: stop when the stem breaks and bring the command back to the hand's position, or
    stop when the hand has descended `plan.descent_m` with the stem intact. Returns whether the stem broke."""
    if name in world.detached():        # closing the gripper already broke the stem
        return True
    path = planned_tug(arm, way, plan, cfg) if plan else tugged(world, arm, name, way, cfg)
    if path is None:
        return False
    past = 0.0 if plan else cfg.past_detach_m
    start, broke_at = motion.pose(world.joints())[0][2], None       # hand height at the start and at the break
    for q in motion.retime(path):
        yield arm.step(q)
        height = motion.pose(world.joints())[0][2]
        if name in world.detached():
            broke_at = height if broke_at is None else broke_at
            if broke_at - height >= past:
                break
        elif plan and start - height > plan.descent_m:
            break           # beyond what the check covered, and the stem holds
    if plan and name in world.detached():       # once the stem breaks, the hand would drop to the command below it
        yield from arm.follow(motion.joint_line(arm.q, world.joints()))
    return name in world.detached()


def planned_tug(arm: Arm, way: grasp.Approach, plan, cfg: Expert) -> torch.Tensor | None:
    """Planned pull: the straight hand line (T, 6) certified by the plan's check (`grasp.pulled`, to
    `cfg.pick.planned_tug_m`), or a shorter stretch of the same line where the arm cannot follow it, down to the
    descent the check covered; None if none is reachable. The command goes deeper than the hand because the arm
    yields under the stem's pull."""
    for depth in np.linspace(cfg.pick.planned_tug_m, plan.descent_m, 5):
        goal = grasp.pulled(way.grasp, way.yaw, plan.side, float(depth), cfg.pick)
        line = motion.hand_line(arm.q, torch.tensor(goal))
        if line is not None:
            return line
    return None


def tugged(world, arm: Arm, name: str, way: grasp.Approach, cfg: Expert) -> torch.Tensor | None:
    """Hedge pull: a joint-space line (T, 6) from the arm's last command to the hand pulled down and back, stepping
    away from the nearest apple (`grasp.tug`), with the smallest tilt that reaches; None if unreachable."""
    tree = world.tree()
    others = [apple for other, apple in tree.items() if other != name]
    aside = grasp.side_step(*tree[name], [root for root, _ in others], [radius for _, radius in others], cfg.pick)
    goal = grasp.tug(way.grasp, way.yaw, aside, cfg.pick)
    ends = (motion.reach(goal, hand, arm.q) for hand in grasp.hands(way.yaw, cfg.pick))
    end = next((joints for joints in ends if joints is not None), None)
    return None if end is None else motion.joint_line(arm.q, end)


def basket_way(world, cfg: Expert):
    """Path to the basket, the same for every apple: the folded arm turned toward the basket, the arm above the
    basket, and the straight path down to the release point. None if unreachable."""
    basket = grasp.basket(world.basket_top, cfg.pick)
    folded = torch.tensor(grasp.tuck(basket.yaw), dtype=HOME.dtype)
    above = motion.reach(basket.above, basket.quaternion, folded)
    down = None if above is None else motion.hand_line(above, torch.tensor(basket.release))
    return None if down is None else (folded, above, down)


def deposit(world, arm: Arm, yaw: float, plan, basket: tuple, cfg: Expert):
    """From the end of the pull at azimuth `yaw`: back out of the canopy (`back_out`), fold, turn to the basket, move
    over it and down, release, and return home the same way."""
    over_basket, above, down = basket
    folded, ahead = (torch.tensor(grasp.tuck(turn), dtype=HOME.dtype) for turn in (yaw, 0.0))
    out, end = back_out(world, arm, yaw, plan, cfg)
    yield from arm.follow(out, motion.joint_line(end, folded, over_basket, above)[1:], pace=cfg.free_pace)
    yield from arm.follow(down, pace=cfg.free_pace)
    yield from arm.hold(cfg.basket_hold)
    for value in motion.ramp(arm.grip, cfg.open, cfg.open_rate):
        yield arm.step(grip=value)
    yield from arm.follow(down.flip(0), motion.joint_line(above, over_basket, ahead, HOME), pace=cfg.free_pace)


def back_out(world, arm: Arm, yaw: float, plan, cfg: Expert) -> tuple[torch.Tensor, torch.Tensor]:
    """Path (T, 6) from the arm's last command straight back out of the canopy, level, starting from the actual hand
    position (`grasp.retreats`), and the joints (6,) where it ends. Without a plan: as far as the arm reaches, keeping
    the hand orientation, along a joint-space line. With a plan: along a straight hand line, the plan's retreat
    fraction first, then shorter ones. If none is reachable, the arm folds where it is."""
    if plan is None:
        fingertips, turned = motion.pose(world.joints())        # actual hand pose: it lags the pull's commands
        backs = (motion.reach(back, turned, arm.q) for back in grasp.retreats(fingertips, yaw, cfg.pick))
        out = next((joints for joints in backs if joints is not None), arm.q)
        return motion.joint_line(arm.q, out), out
    first = cfg.pick.retreat_shares.index(plan.retreat_share)
    backs = grasp.retreats(motion.pose(arm.q)[0], yaw, cfg.pick)[first:]
    lines = (motion.hand_line(arm.q, torch.tensor(back)) for back in backs)
    out = next((line for line in lines if line is not None), arm.q[None])
    return out, out[-1]
