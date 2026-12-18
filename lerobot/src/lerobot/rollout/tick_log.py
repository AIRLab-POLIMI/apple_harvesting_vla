"""Per-tick timing log for real-robot rollouts, written next to the chunk dump.

Recorded datasets stamp frames as ``index / fps`` and skip ticks without a
command, so afterwards a starved queue, a stale feedback read and a commanded
jump all look alike. This log keeps every control tick with real clocks and an
``nvidia-smi`` trace, so those cases can be told apart offline.

Files in the dump directory:
  * ``ticks.npz`` — one row per call of ``send_next_action``:
      ``t_mono`` / ``t_wall`` (tick start), ``hold`` (no command available),
      ``queue_left`` (actions left before the pop), ``queue_index`` (index in
      the current chunk before the pop), ``merges`` (chunks spliced so far),
      ``action`` (command sent, NaN on hold), ``send_s`` (``send_action``
      duration), ``obs`` (measured values used this tick, same keys as the
      action), ``feedback_age_s`` (age of the joint feedback frame when the
      observation was read; NaN if the robot does not report it).
  * ``gpu.csv`` — ``nvidia-smi`` every 100 ms (wall-clock timestamps).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_FLUSH_EVERY_S = 30.0
_GPU_FIELDS = (
    "timestamp,utilization.gpu,clocks.sm,pstate,temperature.gpu,power.draw,clocks_throttle_reasons.active"
)


class TickLogger:
    """Collects one row per control tick and saves it periodically."""

    def __init__(self, out_dir: str | Path, *, fps: float, action_keys: list[str], robot: Any, engine: Any):
        self._dir = Path(out_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._fps = float(fps)
        self._keys = list(action_keys)
        self._robot = robot
        self._engine = engine
        self._rows: dict[str, list] = {
            k: []
            for k in (
                "t_mono",
                "t_wall",
                "hold",
                "queue_left",
                "queue_index",
                "merges",
                "action",
                "send_s",
                "obs",
                "feedback_age_s",
            )
        }
        self._last_flush = time.monotonic()
        self._gpu_proc: subprocess.Popen | None = None
        self._gpu_file = None
        if shutil.which("nvidia-smi"):
            self._gpu_file = open(self._dir / "gpu.csv", "w")  # noqa: SIM115 — closed in close()
            self._gpu_file.write(_GPU_FIELDS + "\n")
            self._gpu_file.flush()
            self._gpu_proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={_GPU_FIELDS}", "--format=csv,noheader,nounits", "-lms", "100"],
                stdout=self._gpu_file,
                stderr=subprocess.DEVNULL,
            )
        logger.info("Tick log enabled → %s (GPU trace: %s)", self._dir, self._gpu_proc is not None)

    def queue_state(self) -> tuple[int, int, int]:
        state = getattr(self._engine, "queue_state", None)
        return state() if state is not None else (-1, -1, -1)

    def record(
        self,
        *,
        t_mono: float,
        t_wall: float,
        queue: tuple[int, int, int],
        action: dict | None,
        send_s: float,
        obs_raw: dict,
    ) -> None:
        rows = self._rows
        rows["t_mono"].append(t_mono)
        rows["t_wall"].append(t_wall)
        rows["hold"].append(action is None)
        rows["queue_left"].append(queue[0])
        rows["queue_index"].append(queue[1])
        rows["merges"].append(queue[2])
        rows["action"].append(
            [float(action[k]) for k in self._keys] if action is not None else [np.nan] * len(self._keys)
        )
        rows["send_s"].append(send_s)
        rows["obs"].append([float(obs_raw.get(k, np.nan)) for k in self._keys])
        age = getattr(self._robot, "last_feedback_age_s", None)
        rows["feedback_age_s"].append(np.nan if age is None else float(age))
        if t_mono - self._last_flush > _FLUSH_EVERY_S:
            self.flush()

    def flush(self) -> None:
        self._last_flush = time.monotonic()
        tmp = self._dir / "ticks.tmp.npz"
        np.savez(
            tmp,
            fps=self._fps,
            action_keys=np.array(self._keys),
            **{k: np.asarray(v) for k, v in self._rows.items()},
        )
        tmp.replace(self._dir / "ticks.npz")

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._gpu_proc is not None:
                self._gpu_proc.terminate()
                try:
                    self._gpu_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._gpu_proc.kill()
            if self._gpu_file is not None:
                self._gpu_file.close()
        logger.info("Tick log saved: %d ticks → %s", len(self._rows["t_mono"]), self._dir / "ticks.npz")
