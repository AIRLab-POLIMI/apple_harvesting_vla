"""Policy for the simulator: a LeRobot checkpoint running in a separate process, and the execution of its chunks.

The policy always runs in another process (`policy_worker.py`), under the Python of an environment with LeRobot 0.7
or later. The simulator process never imports LeRobot, so the LeRobot version does not constrain the simulator Python.
"""
import json
from collections import deque
from pathlib import Path

import torch

from harvest.worker import Worker

WORKER = Path(__file__).with_name("policy_worker.py")


class Policy:
    def __init__(self, checkpoint, python: str, device: str, **options):
        """Load `checkpoint` (a `pretrained_model` folder) under `python`, the interpreter of the LeRobot environment,
        on `device`: the simulation device, since the worker process sees the same GPUs. `options` are passed to
        `policy_worker.serve`: chunk_size, rtc_horizon, noise_file."""
        self._worker = Worker(python, WORKER, str(checkpoint), device, json.dumps(options))
        self.info = self._worker.ask()[0]       # type, chunk_size, n_action_steps, history, lerobot, inputs: once loaded

    def begin(self, env_ids: list[int], seeds: list[int]):
        """Start episodes in these environments: each gets a fresh noise stream from its seed."""
        self._worker.ask({"cmd": "begin", "envs": env_ids, "seeds": seeds})

    def chunks(self, env_ids: list[int], batch: dict, prefix: torch.Tensor | None = None, delay: int = 0):
        """Action chunks for the observations `batch` of these environments (see `policy_io`): as commands
        (E, chunk, action), and as raw normalized policy output.

        `prefix` (E, horizon, action) holds the normalized rows of the previous chunks, as output by the policy, that
        each arm executes while its next chunk is computed (QP-RTC executes them smoothed); with it, the chunks are
        guided to continue them. `delay` is the number of those rows already executed when the chunks arrive.
        """
        arrays = {name: value.cpu().numpy() for name, value in batch.items() if name != "task"}
        if prefix is not None:
            arrays["prefix"] = prefix.cpu().numpy()
        _, answer = self._worker.ask({"cmd": "chunk", "envs": env_ids, "task": batch["task"], "delay": delay}, arrays)
        return torch.from_numpy(answer["actions"].copy()), torch.from_numpy(answer["raw"].copy())

    def close(self):
        self._worker.close()


class Sync:
    """Synchronous chunk execution: run the first `steps` actions of a chunk, then observe and request the next.

    With `delays` (see `inference.delays`) it also models the inference time: the policy observes the arm, the arm
    holds its last command for the drawn number of ticks, then the chunk starts. Every chunk draws a pause, as
    `Realtime` draws a delay per chunk, so a chunk's pause depends only on its position in the episode, not on resets.
    The first chunk of an episode and the first after a reset have no last command to hold: their pause is dropped.
    """

    def __init__(self, policy, num_envs: int, steps: int):
        self.policy, self.steps = policy, steps
        self.queues = [deque() for _ in range(num_envs)]
        self.last = [None] * num_envs       # last command of each arm
        self.delays = [None] * num_envs     # delays of each episode, or None

    def begin(self, env_ids: list[int], seeds: list[int], delays: list | None = None):
        self.reset(env_ids)
        for env, drawn in zip(env_ids, delays or [None] * len(env_ids)):
            self.delays[env] = drawn
        self.policy.begin(env_ids, seeds)

    def reset(self, env_ids: list[int]):
        """The arms of these environments were sent home: drop the rest of their chunks, computed before the reset.
        Their noise and delay streams continue."""
        for env in env_ids:
            self.queues[env].clear()
            self.last[env] = None

    def act(self, env_ids: list[int], observe) -> torch.Tensor:
        """One action (E, action) for each of these environments. `observe(ids)` returns the batch of those whose
        chunk has run out; it is not called if no chunk has run out."""
        empty = [env for env in env_ids if not self.queues[env]]
        if empty:
            for env, chunk in zip(empty, self.policy.chunks(empty, observe(empty))[0]):
                drawn = next(self.delays[env]) if self.delays[env] is not None else 0    # drawn even when dropped
                wait = drawn if self.last[env] is not None else 0
                self.queues[env].extend([self.last[env]] * wait + list(chunk[:self.steps]))
        for env in env_ids:
            self.last[env] = self.queues[env].popleft()
        return torch.stack([self.last[env] for env in env_ids])
