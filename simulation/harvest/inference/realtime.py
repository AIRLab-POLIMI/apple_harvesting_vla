"""Execution of late chunks: real-time chunking (RTC) and QP-RTC, one control tick at a time.

On the robot a chunk takes several ticks to compute, and the arm keeps executing the previous chunk meanwhile. Here
that time is a number of ticks drawn for each chunk (`delays`). An arm requests a new chunk when few commands are
left. The policy receives the rows of its previous chunk that the arm will execute in the meantime, as the policy
wrote them (the prefix), and produces a chunk that continues them; `delay` ticks later the new chunk replaces the
previous one, from row `delay` on. With a `qp`, the chunk is first smoothed from the last command sent to the arm:
this is QP-RTC, where the arm executes the smoothed rows and the prefix keeps the policy's unsmoothed rows.

All timing is in ticks, never wall-clock time. A chunk is computed when requested and held until its tick comes, so
a run does not depend on the machine speed, and one arm does not depend on its neighbours.
"""
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch

from harvest.inference import qp as smoothing


@dataclass(frozen=True)
class Settings:
    horizon: int                    # remaining commands at which an arm requests a new chunk; also the prefix length
    hz: float                       # control ticks per second, to turn the QP speed limit into a per-tick limit
    guidance: int | None = None     # delay given to the policy, if different from the true one
    qp: smoothing.QP | None = None  # smooth each chunk when it takes effect (QP-RTC); the commands are then joints


@dataclass
class Arm:
    """Pending work of the arm of one environment."""
    delays: Iterator[int] | None = None             # delays of the episode: next() draws one
    tick: int = 0                                   # control ticks since the episode began
    queue: deque = field(default_factory=deque)     # commands not yet executed
    rest: deque = field(default_factory=deque)      # the same rows as written by the policy: the next prefix
    flying: tuple | None = None                     # pending chunk: (request tick, delay, commands, rows as written)
    last: torch.Tensor | None = None                # last command sent
    chunks: list = field(default_factory=list)      # one record per requested chunk: tick, delay, queue, starved


class Realtime:
    def __init__(self, policy, num_envs: int, settings: Settings, joints=None, to_joints=None):
        """`joints(env_ids)` returns the normalized arm joints (E, 7), from which a QP starts the first chunk of an
        episode. `to_joints(env, chunk, seed)` converts a chunk of hand poses of environment `env` into joint commands
        (see `policy_io.ee_chunk_to_joints`); a QP needs it for a policy that commands the hand pose."""
        self.policy, self.settings, self.joints, self.to_joints = policy, settings, joints, to_joints
        self.arms = [Arm() for _ in range(num_envs)]

    def begin(self, env_ids: list[int], seeds: list[int], delays: list):
        for env, drawn in zip(env_ids, delays):
            self.arms[env] = Arm(delays=drawn)
        self.policy.begin(env_ids, seeds)

    def reset(self, env_ids: list[int]):
        """Restart the arms of these environments, which were sent home, from an empty queue.
        Their delay streams, noise and records continue."""
        for env in env_ids:
            old = self.arms[env]
            self.arms[env] = Arm(delays=old.delays, tick=old.tick, chunks=old.chunks)

    def act(self, env_ids: list[int], observe) -> torch.Tensor:
        """One command (E, action) for each of these environments; `observe(ids)` gives the policy batch for `ids`."""
        arms = [self.arms[env] for env in env_ids]
        self._start([env for env, arm in zip(env_ids, arms) if not arm.queue and arm.flying is None], observe)
        for env, arm in zip(env_ids, arms):
            if arm.queue:
                arm.rest.popleft()
                arm.last = arm.queue.popleft()
            else:               # the new chunk is late and the previous one is over: the arm holds its last command
                arm.chunks[-1]["starved"] += 1
            if arm.flying and arm.tick - arm.flying[0] == arm.flying[1]:
                _, delay, commands, written = arm.flying
                self._enter(env, commands, written, delay, arm.last)
        self._ask([env for env, arm in zip(env_ids, arms)
                   if arm.flying is None and len(arm.queue) <= self.settings.horizon], observe)
        for arm in arms:
            arm.tick += 1
        return torch.stack([arm.last for arm in arms])

    def _start(self, cold: list[int], observe):
        """At episode start, or after the arm was sent home: compute a chunk immediately, with no prefix."""
        if not cold:
            return
        commands, written = self.policy.chunks(cold, observe(cold))
        anchors = self.joints(cold) if self.settings.qp else [None] * len(cold)
        for env, chunk, rows, anchor in zip(cold, commands, written, anchors):
            arm = self.arms[env]
            next(arm.delays)        # every chunk draws a delay, these too: a chunk's delay depends only on its index
            arm.chunks.append({"tick": arm.tick, "delay": 0, "queue": 0, "starved": 0})
            self._enter(env, chunk, rows, 0, anchor)

    def _ask(self, low: list[int], observe):
        """Arms with few commands left request a chunk that continues them; it takes effect `delay` ticks from now."""
        told = {}       # delay given to the policy -> environments: a batch takes a single delay
        for env in low:
            arm, delay = self.arms[env], next(self.arms[env].delays)
            assert delay >= 1, "a chunk cannot arrive in the tick it is asked for"
            arm.chunks.append({"tick": arm.tick, "delay": delay, "queue": len(arm.queue), "starved": 0})
            arm.flying = (arm.tick, delay)
            told.setdefault(delay if self.settings.guidance is None else self.settings.guidance, []).append(env)
        for delay, envs in told.items():
            prefix = torch.stack([self._prefix(self.arms[env]) for env in envs])        # (E, horizon, action)
            commands, written = self.policy.chunks(envs, observe(envs), prefix=prefix, delay=delay)
            for env, chunk, rows in zip(envs, commands, written):
                self.arms[env].flying += (chunk, rows)

    def _prefix(self, arm: Arm) -> torch.Tensor:
        """The policy's own rows for the next `horizon` commands the arm will execute (with a QP, before smoothing),
        padded by repeating the last row."""
        rows = list(arm.rest)[:self.settings.horizon]
        return torch.stack(rows + [rows[-1]] * (self.settings.horizon - len(rows)))

    def _enter(self, env: int, commands: torch.Tensor, written: torch.Tensor, delay: int, anchor):
        """Replace the remaining commands of the arm of `env` with a chunk (T, action) from row `delay` on; the earlier
        rows are already past."""
        arm = self.arms[env]
        if self.settings.qp:
            if self.to_joints:
                commands = self.to_joints(env, commands, anchor[:6])
            commands = smoothing.smooth(commands, anchor, delay, self.settings.qp, self.settings.hz)
        arm.queue, arm.rest, arm.flying = deque(commands[delay:]), deque(written[delay:]), None
