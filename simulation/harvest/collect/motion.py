"""Arm motion: joints that reach a pose, straight-line paths, and command timing along a path.

A path is a sequence of joint waypoints (T, 6) without timing. `retime` turns it into one command per control step,
with the arm starting and ending at rest. The speed and acceleration limits make the motion resemble that of a human
operator in the data the policy learns from.

The wrist roll joints j4 and j6 stay near zero: `reach` keeps them as close to zero as a pose allows, and `joint_line`
keeps them there between two such poses. A level hand then stays level along the whole path, because with j4 = 0 the
hand tilt is the sum of j2, j3 and j5, which a joint line changes linearly. The wrist camera image stays upright.
"""
import math

import numpy as np
import pinocchio as pin
import torch

from harvest import kinematics as kin

MAX_SPEED = math.radians(78.0)      # rad/s of the fastest-moving joint: 2.6 degrees per control step at 30 Hz
MAX_ACCEL = 4.0                     # rad/s^2
HZ = 30.0                           # control steps per second
CORNER_STEPS = 2                    # control steps over which the arm turns a path corner
GRID_RAD = 0.002                    # grid spacing for computing the speed profile along a path
LINE_STEP_M, JOINT_STEP_RAD = 0.008, 0.07       # waypoint spacing of a hand line and of a joint line
STRAIGHT = kin.IK(free_yaw=False, null_space_target="seed")     # full pose, joints kept near the previous waypoint
QUIET = kin.IK(free_yaw=False, null_space_target="neutral", max_joint_step=0, max_iters=300)   # for a distant seed
WRIST_RAD = math.radians(20.0)      # maximum rotation of j4 and j6 from zero


def pose(joints: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Fingertip position (3,) and hand orientation (4,) wxyz for joints (6,)."""
    position, R = kin.fk(joints.double().numpy())
    turned = pin.Quaternion(R)
    return kin.tip(position, R), np.array([turned.w, turned.x, turned.y, turned.z])


def reach(position, quaternion, *seeds, wrist: float = WRIST_RAD) -> torch.Tensor | None:
    """Joints (6,) that put the fingertips at `position` (3,) with hand orientation `quaternion` (4,) wxyz, in the arm
    base frame, with j4 and j6 within `wrist` (rad) of zero. If keeping the requested hand azimuth would twist the
    wrist beyond that, the azimuth is dropped: the hand then points along the arm, with the requested tilt and roll.
    Each of `seeds` (6,) is tried in turn, turned toward the target with a straight wrist. None if the IK (which keeps
    every joint within the real arm's limits, `kinematics.ik`) finds no solution."""
    position, (w, x, y, z) = np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)
    asked = pin.Quaternion(w, x, y, z).matrix()
    azimuth = math.atan2(position[1], position[0])
    for turn in (0.0, azimuth - math.atan2(asked[1, 2], asked[0, 2])):      # as requested, then along the arm
        R = pin.rpy.rpyToMatrix(0.0, 0.0, turn) @ asked
        hand = position - R @ [0.0, 0.0, kin.TIP_OFFSET_M]
        for seed in seeds:
            seed = np.asarray(seed, dtype=float) * [0, 1, 1, 0, 1, 0] + [azimuth, 0, 0, 0, 0, 0]
            q, reached = kin.ik(hand, R, seed, QUIET)
            if reached.converged and np.abs(q[[3, 5]]).max() <= wrist:
                return torch.tensor(q, dtype=torch.float32)
    return None


def retime(path: torch.Tensor, max_speed: float = MAX_SPEED, tip_speed=None, accel: float = MAX_ACCEL) -> torch.Tensor:
    """Commands (N, 6) that move the arm along `path` (T, 6), one per control step, ending at the last waypoint.

    The arm starts at rest, accelerates at `accel`, cruises at `max_speed`, decelerates and stops. It also slows down
    at each path corner, to the speed at which turning the corner over CORNER_STEPS control steps needs no more than
    `accel`; `smooth` rounds the rest of the corner. Speed is measured on the joint that moves most between two
    waypoints, so no joint exceeds it. With `tip_speed` the fingertips also have a speed limit: `tip_speed(left)` m/s,
    where `left` (T-1,) is the fingertip path length in metres remaining after each segment.
    """
    repeated = torch.cat([torch.tensor([False]), (path[1:] == path[:-1]).all(dim=-1)])     # (T,)
    path = path[~repeated].double()                                 # a repeated waypoint is not a corner
    if len(path) < 2:
        return path[:0].float()
    step = path[1:] - path[:-1]
    stride = step.abs().amax(dim=-1)                                # (T-1,) rad moved by the fastest joint
    travel = torch.cat([torch.zeros(1), stride.cumsum(0)])          # (T,) cumulative rad
    top = torch.full_like(travel, max_speed)                        # (T,) rad/s: speed limit at and between waypoints
    if tip_speed is not None:
        top = torch.minimum(top, tip_pace(path, stride, tip_speed))
    heading = step / stride[:, None]                                # (T-1, 6) segment direction
    turn = (heading[1:] - heading[:-1]).abs().amax(dim=-1)          # (T-2,) direction change at each corner
    # (T,) speed limit at each waypoint: zero at both ends, and lower at sharper corners
    slow = torch.cat([torch.zeros(1), CORNER_STEPS / HZ * accel / turn.clamp(min=1e-6), torch.zeros(1)])
    done = progress(travel, torch.minimum(slow, top), top, accel)   # (N,) rad along the path at each step
    after = torch.searchsorted(travel, done).clamp(1, len(path) - 1)
    share = ((done - travel[after - 1]) / stride[after - 1]).clamp(0, 1)[:, None]
    return smooth(torch.cat([path[:1], path[after - 1] + share * step[after - 1]]))[1:].float()


def tip_pace(path: torch.Tensor, stride: torch.Tensor, tip_speed) -> torch.Tensor:
    """Joint pace (T,) rad/s at each waypoint of `path` (T, 6), whose segments are `stride` (T-1,) rad long, that
    moves the fingertips at `tip_speed` m/s (as in `retime`)."""
    tips = torch.tensor(np.array([pose(q)[0] for q in path]))                       # (T, 3)
    hop = (tips[1:] - tips[:-1]).norm(dim=-1)                                       # (T-1,) m
    left = hop.flip(0).cumsum(0).flip(0) - hop                                      # (T-1,) m left after each segment
    pace = tip_speed(left) * stride / hop.clamp(min=1e-9)                           # (T-1,) rad/s along each segment
    return torch.cat([pace[:1], torch.minimum(pace[:-1], pace[1:]), pace[-1:]])     # waypoint: the slower segment


def progress(travel: torch.Tensor, slow: torch.Tensor, top: torch.Tensor, accel: float = MAX_ACCEL) -> torch.Tensor:
    """Arm position along a path (N,) at the end of each control step, moving as fast as `accel` allows. The
    waypoints are `travel` (T,) rad from the start, each passed at no more than `slow` (T,) rad/s; between two
    waypoints the speed stays below the linear interpolation of their `top` (T,) rad/s.

    The speed is computed on a grid with spacing at most GRID_RAD, with constant acceleration between grid points.
    """
    cells = max(2, math.ceil(travel[-1].item() / GRID_RAD))         # at least two: the arm is at rest at both ends
    grid = torch.linspace(0, travel[-1], cells + 1, dtype=torch.float64)     # (G,)
    # speed at each grid point: the highest from which the arm can still slow down for every waypoint
    speed = (slow**2 + 2 * accel * (grid[:, None] - travel).abs()).sqrt().amin(dim=-1)
    speed = speed.clamp(max=torch.from_numpy(np.interp(grid.numpy(), travel.numpy(), top.numpy())))
    cell = grid[1] - grid[0]
    accel = (speed[1:]**2 - speed[:-1]**2) / (2 * cell)             # (G-1,) constant between two grid points
    at = torch.cat([torch.zeros(1), (2 * cell / (speed[1:] + speed[:-1])).cumsum(0)])      # (G,) s: arrival times
    steps = math.ceil(at[-1].item() * HZ - 1e-9)
    t = torch.arange(1, steps + 1) * (at[-1] / steps)               # (N,) s: profile stretched to end on a step
    k = (torch.searchsorted(at, t) - 1).clamp(0, len(grid) - 2)     # (N,) grid cell in which each step ends
    return (grid[k] + speed[k] * (t - at[k]) + accel[k] * (t - at[k])**2 / 2).clamp(max=travel[-1])


def smooth(commands: torch.Tensor) -> torch.Tensor:
    """Smooth commands (N, 6) by replacing each one, twice, with the (1, 2, 1) weighted average of itself and its two
    neighbours, keeping the first and the last; this removes the notches at corners."""
    if len(commands) < 3:
        return commands
    for _ in range(2):
        commands = torch.cat([commands[:1], (commands[:-2] + 2 * commands[1:-1] + commands[2:]) / 4, commands[-1:]])
    return commands


def joint_line(*stops: torch.Tensor) -> torch.Tensor:
    """Waypoints (T, 6) through these joint configurations in order; between two of them all joints move
    proportionally."""
    rows = [stops[0][None]]
    for start, end in zip(stops, stops[1:]):
        count = max(1, math.ceil((end - start).abs().max().item() / JOINT_STEP_RAD))
        rows.append(start + (end - start) * torch.linspace(0, 1, count + 1)[1:, None])
    return torch.cat(rows)


def hand_line(joints: torch.Tensor, to: torch.Tensor, wrist: float = math.inf) -> torch.Tensor | None:
    """Waypoints (T, 6) that move the fingertips in a straight line from their position at `joints` (6,) to the point
    `to` (3,) in the arm base frame, without rotating the hand. None if the arm cannot follow the line, or if j4 or j6
    would move more than `wrist` (rad) from zero along it."""
    q = joints.double().numpy()
    hand, R = kin.fk(q)
    offset = to.double().numpy() - kin.tip(hand, R)              # the hand frame translates with the fingertips
    count = max(1, math.ceil(np.linalg.norm(offset) / LINE_STEP_M))
    rows = [q]
    for share in np.linspace(0, 1, count + 1)[1:]:
        q, reached = kin.ik(hand + share * offset, R, rows[-1], STRAIGHT)
        if not reached.converged or np.abs(q[[3, 5]]).max() > wrist:
            return None
        rows.append(q)
    return torch.tensor(np.array(rows), dtype=joints.dtype)


def ramp(start: float, end: float, rate: float) -> list[float]:
    """Values for consecutive control steps from `start` to `end` at `rate` per step, `end` included."""
    count = max(1, math.ceil(abs(end - start) / rate))
    return [start + (end - start) * step / count for step in range(1, count + 1)]
