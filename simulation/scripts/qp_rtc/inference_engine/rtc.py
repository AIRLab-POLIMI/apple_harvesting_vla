# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real-Time Chunking inference engine.

A background thread produces action chunks asynchronously via
:meth:`policy.predict_action_chunk`.  The main control loop polls
``get_action`` for the next ready action; observations flow the other
way via ``notify_observation``.
"""

from __future__ import annotations

import logging
import math
import time
import traceback
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import numpy as np
import torch

from lerobot.policies.pretrained import PreTrainedPolicy
# Use direct submodule imports to avoid namespace-package conflicts when
# multiple lerobot trees are on sys.path.
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.latency_tracker import LatencyTracker
try:
    from lerobot.policies.rtc.relative import reanchor_relative_rtc_prefix
except ImportError:
    # Older lerobot forks lack the relative-action prefix re-anchor helper.
    def reanchor_relative_rtc_prefix(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError(
            "reanchor_relative_rtc_prefix unavailable in this lerobot fork; "
            "relative-action RTC paths not supported."
        )
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor import (
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
)

try:
    from lerobot.processor import RelativeActionsProcessorStep
except ImportError:
    # The 0.4.x line (0.4.0 and 0.4.4 alike) has no relative-actions step. An empty
    # tuple keeps `isinstance(step, RelativeActionsProcessorStep)` well-formed and
    # always False, so the pipeline search below simply finds nothing, which is the
    # correct answer when the policy does not use relative actions.
    RelativeActionsProcessorStep = ()
try:
    from lerobot.utils.feature_utils import build_dataset_frame
except ImportError:
    # Same function, different home: the 0.4.x line keeps it in lerobot.datasets.utils
    # (0.4.0 and 0.4.4); later releases move it to lerobot.utils.feature_utils.
    from lerobot.datasets.utils import build_dataset_frame

from ..robot_wrapper import ThreadSafeRobot
from .base import InferenceEngine

logger = logging.getLogger(__name__)

# How long the RTC loop sleeps when paused, idle, or backpressured by a full queue.
_RTC_IDLE_SLEEP_S: float = 0.01
# Backoff between transient inference errors (per consecutive failure).
_RTC_ERROR_RETRY_DELAY_S: float = 0.5
# Consecutive transient errors tolerated before giving up and propagating shutdown.
_RTC_MAX_CONSECUTIVE_ERRORS: int = 10
# Hard timeout for joining the RTC thread on stop; covers long SmolVLA inference.
_RTC_JOIN_TIMEOUT_S: float = 15.0
# Latencies the wall-clock guidance delay is taken from (max over this window).
# LatencyTracker.max() is the all-time max: with it, one cold-start inference (CUDA
# lazy init, seconds) would pin the guidance delay above the execution horizon for
# the rest of the run, i.e. a fully frozen prefix with no ramp.
_RTC_LATENCY_WINDOW: int = 100


# ---------------------------------------------------------------------------
# RTC helpers
# ---------------------------------------------------------------------------


def _normalize_prev_actions_length(prev_actions: torch.Tensor, target_steps: int) -> torch.Tensor:
    """Clamp or truncate RTC prefix actions to a fixed length for stable compiled inference.

    Short leftovers are extended by repeating the last valid action, not by padding
    with zeros. The prefix is a guidance target: in normalised action space zero is the
    dataset mean, so zero-padding aims the guidance at a fabricated pose that has nothing
    to do with the trajectory. Repeating the last action keeps the target on the
    trajectory (the arm holds where the previous chunk ended).

    This matters because the padded region is never empty in practice: with a leftover
    shorter than ``execution_horizon`` the padded ticks sit under the prefix weights, and
    whenever the leftover is shorter than the guidance delay they carry weight 1.0, i.e.
    the chunk is pinned to a fabricated action. With real-robot latencies the leftover is
    shorter than the horizon on almost every chunk and often shorter than the delay.

    Same approach as ``shift_prev_action`` in DavidHe137/openpi @ train-time-rtc, which clamps
    the shifted index at ``h - 1`` instead of zero-filling.
    """
    if prev_actions.ndim != 2:
        raise ValueError(f"Expected 2D [T, A] tensor, got shape={tuple(prev_actions.shape)}")
    steps, action_dim = prev_actions.shape
    if steps == target_steps:
        return prev_actions
    if steps > target_steps:
        return prev_actions[:target_steps]
    if steps == 0:
        raise ValueError("Cannot clamp-extend an empty RTC prefix; expected at least one action")
    clamped = prev_actions.new_empty((target_steps, action_dim))
    clamped[:steps] = prev_actions
    clamped[steps:] = prev_actions[-1]
    return clamped


def _linweights(start: int, end: int, total: int) -> np.ndarray:
    skip_steps_at_end = max(total - end, 0)
    linspace_steps = total - skip_steps_at_end - start
    if end <= start or linspace_steps <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.linspace(1.0, 0.0, linspace_steps + 2, dtype=np.float32)[1:-1]


def _queue_clear(queue) -> None:
    """Empty the action queue.

    ``ActionQueue.clear`` exists from LeRobot 0.5 on; on the 0.4.x line the same
    reset is done by hand under the queue's own lock. The state names are the
    same in both, so this stays a one-to-one substitution rather than a
    reimplementation.
    """
    native = getattr(queue, "clear", None)
    if native is not None:
        native()
        return
    with queue.lock:
        queue.queue = None
        queue.original_queue = None
        queue.last_index = 0


def _queue_processed_left_over(queue):
    """Unconsumed actions of the *processed* (command-space) chunk.

    ``get_left_over`` returns the same slice of ``original_queue``; 0.4.x simply
    has no accessor for the processed one. Cloned like the 0.5 implementation, so
    the caller cannot alias queue state.
    """
    native = getattr(queue, "get_processed_left_over", None)
    if native is not None:
        return native()
    with queue.lock:
        if queue.queue is None:
            return None
        return queue.queue[queue.last_index :].clone()


def _rtc_prefix_weights(schedule: object, start: int, end: int, total: int) -> np.ndarray:
    """Mirror RTCProcessor.get_prefix_weights for debug dumps."""
    start = min(int(start), int(end))
    end = int(end)
    total = int(total)
    name = getattr(schedule, "name", str(schedule)).upper().split(".")[-1]
    weights = np.zeros(total, dtype=np.float32)
    if name == "ZEROS":
        weights[:start] = 1.0
    elif name == "ONES":
        weights[:] = 1.0
        weights[end:] = 0.0
    elif name == "LINEAR":
        weights[:start] = 1.0
        lin = _linweights(start, end, total)
        weights[start : start + len(lin)] = lin
    elif name == "EXP":
        weights[:start] = 1.0
        lin = _linweights(start, end, total)
        exp = lin * np.expm1(lin) / (math.e - 1.0)
        weights[start : start + len(exp)] = exp.astype(np.float32)
    else:
        raise ValueError(f"Unknown RTC prefix_attention_schedule={schedule!r}")
    return weights


# ---------------------------------------------------------------------------
# RTCInferenceEngine
# ---------------------------------------------------------------------------


class RTCInferenceEngine(InferenceEngine):
    """Async RTC inference: a background thread produces action chunks.

    ``get_action`` pops the next action from the shared queue (or
    returns ``None`` if the queue is empty).  The main loop should call
    ``notify_observation`` every tick and ``pause``/``resume`` around
    human-intervention phases.
    """

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        robot_wrapper: ThreadSafeRobot,
        rtc_config: RTCConfig,
        hw_features: dict,
        task: str,
        fps: float,
        device: str | None,
        use_torch_compile: bool = False,
        compile_warmup_inferences: int = 2,
        rtc_queue_threshold: int = 30,
        shutdown_event: Event | None = None,
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._robot = robot_wrapper
        self._rtc_config = rtc_config
        self._hw_features = hw_features
        self._task = task
        self._fps = fps
        self._device = device or "cpu"
        self._use_torch_compile = use_torch_compile
        self._compile_warmup_inferences = compile_warmup_inferences
        self._rtc_queue_threshold = rtc_queue_threshold

        self._action_queue: ActionQueue | None = None
        self._obs_holder: dict[str, Any] = {}
        self._obs_lock = Lock()
        self._policy_active = Event()
        self._compile_warmup_done = Event()
        self._shutdown_event = Event()
        self._rtc_error = Event()
        self._global_shutdown_event = shutdown_event
        self._rtc_thread: Thread | None = None
        # Episode generation. ``reset()`` bumps it under ``_merge_lock``; a chunk
        # whose inference started in an older generation is dropped instead of
        # merged. Without this, a chunk computed from the pre-reset observation
        # (still in flight, or parked in _wait_for_simulated_delay_consumption,
        # which returns as soon as reset() empties the queue) lands in the fresh
        # queue and the next episode starts by executing the previous one's plan.
        self._epoch: int = 0
        self._merge_lock = Lock()

        # Optional per-chunk debug dump (one .npz per chunk in self._dump_dir).
        # Subclasses may stash extra fields by writing to ``_pending_dump`` from
        # within ``_prepare_queue_chunks`` / ``_post_process_chunk``. The dict is
        # flushed alongside the original/processed/delay/latency record at the
        # end of each iteration.
        self._dump_dir: Path | None = None
        self._dump_index: int = 0
        self._pending_dump: dict[str, Any] = {}

        # Simulated-delay mode for in-sim eval: if set, the engine ignores
        # wall-clock latency and uses this fixed tick count as ``new_delay``
        # both for queue.merge and for QP anchor. Consumer-side throttling
        # (see eval_policy.py engine branch) must enforce that exactly this
        # many actions are popped between trigger and merge.
        self._simulated_delay_ticks: int | None = None
        self._simulated_delay_pending_start: int | None = None
        self._simulated_delay_pending_target: int | None = None
        self._simulated_delay_pending_tick: int | None = None
        self._simulated_delay_pending_lock = Lock()
        # Drawn-delay mode (eval --tune rtc_delay_file): every inference draws
        # its own arrival delay from an empirical distribution. The delay is
        # counted in consumer ticks (get_action calls, one per env.step), not
        # in popped actions, so a delay longer than the queue starves the arm
        # for the missing ticks -- as on the robot -- instead of freezing the
        # world. None = off; then the fixed / wall-clock paths are unchanged.
        self._delay_sampler: Any | None = None
        self._consumer_ticks: int = 0
        # Delay declared to the RTC guidance when it must differ from the
        # arrival delay (eval --tune rtc_guidance_delay_ticks). None = same.
        self._guidance_delay_override: int | None = None
        # Optional target chunk length. When set, policy chunks are truncated
        # before QP smoothing and before entering ActionQueue.
        self._target_chunk_size: int | None = None
        self._runtime_blend_steps: int = 0
        self._fixed_noise: torch.Tensor | None = None
        # Monotonic counter incremented on every successful queue.merge;
        # the eval loop watches this to detect "merge happened, reset
        # consumer pop counter".
        self._merge_count: int = 0

        if not self._use_torch_compile:
            self._compile_warmup_done.set()
            logger.info("RTCInferenceEngine initialized (torch.compile disabled, no warmup needed)")
        else:
            logger.info(
                "RTCInferenceEngine initialized (torch.compile enabled, %d warmup inferences)",
                compile_warmup_inferences,
            )

        # Processor introspection for relative-action re-anchoring.
        self._relative_step = next(
            (s for s in preprocessor.steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled),
            None,
        )
        self._normalizer_step = next(
            (s for s in preprocessor.steps if isinstance(s, NormalizerProcessorStep)),
            None,
        )
        if self._relative_step is not None:
            if self._relative_step.action_names is None:
                cfg_names = getattr(policy.config, "action_feature_names", None)
                if cfg_names:
                    self._relative_step.action_names = list(cfg_names)
                else:
                    self._relative_step.action_names = [
                        k for k in robot_wrapper.action_features if k.endswith(".pos")
                    ]
            logger.info("Relative actions enabled: RTC prefix will be re-anchored")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        """True once torch.compile warmup is complete (or immediately if compile is disabled)."""
        return self._compile_warmup_done.is_set()

    @property
    def failed(self) -> bool:
        """True if the RTC background thread exited due to an unrecoverable error."""
        return self._rtc_error.is_set()

    @property
    def action_queue(self) -> ActionQueue | None:
        """The shared action queue between the RTC thread and the main loop."""
        return self._action_queue

    def start(self) -> None:
        """Launch the RTC background thread."""
        self._action_queue = ActionQueue(self._rtc_config)
        self._obs_holder = {
            "obs": None,
            "robot_type": self._robot.robot_type,
        }
        self._shutdown_event.clear()
        self._rtc_thread = Thread(
            target=self._rtc_loop,
            daemon=True,
            name="RTCInference",
        )
        self._rtc_thread.start()
        logger.info("RTC inference thread started")

    def stop(self) -> None:
        """Signal the RTC thread to stop and wait for it."""
        logger.info("Stopping RTC inference thread...")
        self._shutdown_event.set()
        self._policy_active.clear()
        if self._rtc_thread is not None and self._rtc_thread.is_alive():
            self._rtc_thread.join(timeout=_RTC_JOIN_TIMEOUT_S)
            if self._rtc_thread.is_alive():
                logger.warning("RTC thread did not join within %.1fs", _RTC_JOIN_TIMEOUT_S)
            else:
                logger.info("RTC inference thread stopped")
            self._rtc_thread = None

    def pause(self) -> None:
        """Pause the RTC background thread."""
        logger.info("Pausing RTC inference thread")
        self._policy_active.clear()

    def resume(self) -> None:
        """Resume the RTC background thread."""
        logger.info("Resuming RTC inference thread")
        self._policy_active.set()

    def reset(self) -> None:
        """Reset the policy, processors, and action queue."""
        logger.info("Resetting RTC inference state (policy + processors + queue)")
        with self._merge_lock:
            self._epoch += 1
            self._policy.reset()
            self._preprocessor.reset()
            self._postprocessor.reset()
            if self._action_queue is not None:
                _queue_clear(self._action_queue)
            # A delay still owed by a chunk of the old episode must not let the
            # consumer of the new one step (starved) instead of waiting for its
            # first chunk. The drawn-delay throttle trusts the pending window
            # even with an empty queue, so it is closed here, under the same
            # lock the drawn-delay trigger opens it under.
            self._clear_simulated_delay_pending()

    # ------------------------------------------------------------------
    # Action production (called from main thread)
    # ------------------------------------------------------------------

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """Pop the next action from the RTC queue (ignores ``obs_frame``)."""
        if self._action_queue is None:
            return None
        # One call per env step: the drawn-delay mode measures its delay in these.
        self._consumer_ticks += 1
        return self._action_queue.get()

    def notify_observation(self, obs: dict) -> None:
        """Publish the latest observation for the RTC thread to consume."""
        with self._obs_lock:
            self._obs_holder["obs"] = obs

    def simulated_delay_pending(self) -> tuple[int, int] | None:
        """Return ``(consumed_ticks, target_ticks)`` for an active sim-delay chunk."""
        with self._simulated_delay_pending_lock:
            start = self._simulated_delay_pending_start
            target = self._simulated_delay_pending_target
            tick = self._simulated_delay_pending_tick
        if start is None or target is None:
            return None
        if tick is not None:
            # drawn-delay mode: ticks elapsed, starved ones included
            return max(0, self._consumer_ticks - int(tick)), int(target)
        queue = self._action_queue
        if queue is None:
            return None
        consumed = max(0, queue.get_action_index() - int(start))
        return consumed, int(target)

    def _set_simulated_delay_pending(self, start: int, target: int, tick: int | None = None) -> None:
        with self._simulated_delay_pending_lock:
            self._simulated_delay_pending_start = int(start)
            self._simulated_delay_pending_target = int(target)
            self._simulated_delay_pending_tick = None if tick is None else int(tick)

    def _clear_simulated_delay_pending(self) -> None:
        with self._simulated_delay_pending_lock:
            self._simulated_delay_pending_start = None
            self._simulated_delay_pending_target = None
            self._simulated_delay_pending_tick = None

    def _wait_for_simulated_delay_consumption(
        self,
        queue: ActionQueue,
        start_index: int,
        delay_ticks: int,
        *,
        start_tick: int | None = None,
        epoch: int | None = None,
    ) -> None:
        """Block the RTC merge until the consumer has popped ``delay_ticks`` actions.

        In the drawn-delay mode it waits for ``delay_ticks`` consumer ticks
        instead, starved ones included, and gives up when ``reset()`` starts a
        new episode (the chunk is then stale and dropped).
        """
        if self._delay_sampler is not None and start_tick is not None:
            while delay_ticks > 0 and not self._shutdown_event.is_set():
                if epoch is not None and epoch != self._epoch:
                    return
                if self._consumer_ticks - int(start_tick) >= int(delay_ticks):
                    return
                time.sleep(min(_RTC_IDLE_SLEEP_S, 0.25 / max(self._fps, 1.0)))
            return
        if self._simulated_delay_ticks is None or delay_ticks <= 0:
            return
        while not self._shutdown_event.is_set():
            consumed = max(0, queue.get_action_index() - int(start_index))
            if consumed >= int(delay_ticks):
                return
            if queue.qsize() <= 0:
                return
            time.sleep(min(_RTC_IDLE_SLEEP_S, 0.25 / max(self._fps, 1.0)))

    # ------------------------------------------------------------------
    # Subclass extension point
    # ------------------------------------------------------------------

    def _prepare_queue_chunks(
        self,
        original: torch.Tensor,
        processed: torch.Tensor,
        delay: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare ``(original, processed)`` before ``ActionQueue.merge``.

        ``original`` is the policy-space chunk used later as
        ``prev_chunk_left_over``. ``processed`` is the command-space chunk
        consumed by the robot. Keeping this as a pair lets adapters retarget
        EE policy chunks to joint commands without contaminating the RTC prefix.
        """
        return original, self._post_process_chunk(original, processed, delay)

    def _post_process_chunk(
        self,
        original: torch.Tensor,
        processed: torch.Tensor,
        delay: int,
    ) -> torch.Tensor:
        """Hook for subclasses to transform only the processed action chunk.

        Called inside the RTC background thread, after ``postprocessor`` and
        before ``ActionQueue.merge``. The ``delay`` argument is the number of
        leading ticks the queue will drop on merge, useful for delay-aware
        smoothing.

        Default: identity. Subclasses can keep overriding this for same-space
        transforms. Use ``_prepare_queue_chunks`` when original/processed action
        spaces differ.
        """
        return processed

    # ------------------------------------------------------------------
    # Debug dump (optional)
    # ------------------------------------------------------------------

    def enable_chunk_dump(self, dump_dir: str | Path) -> None:
        """Save one .npz per inference chunk to ``dump_dir`` (created if missing).

        Each file ``chunk_NNNNNN.npz`` contains:
          * ``original``      : (T, A) chunk straight out of the policy
          * ``processed``     : (T, A_cmd) command chunk after optional
                                _prepare_queue_chunks / _post_process_chunk
          * ``delay_ticks``   : int, RTC delay in queue ticks
          * ``inference_s``   : float, wall-clock policy latency
          * ``idx_before``    : int, ActionQueue index at start of inference
          * ``timestamp``     : float, time.time() at dump
          * ``obs_state``     : flattened obs joint state (best-effort)

        Subclasses can add extra arrays by writing to ``self._pending_dump``
        from within ``_prepare_queue_chunks`` / ``_post_process_chunk``; those
        keys are merged into the file before the npz is written.
        """
        p = Path(dump_dir)
        p.mkdir(parents=True, exist_ok=True)
        self._dump_dir = p
        self._dump_index = 0
        logger.info("RTC chunk dump enabled → %s", p)

    def set_simulated_delay_ticks(self, n: int) -> None:
        """Override wall-clock latency with a fixed tick count.

        Use this when running RTC inside a sim env where you want to evaluate
        the policy at a production-realistic delay (e.g. 7 ticks ≈ 230 ms at
        30 Hz) regardless of how slow the development GPU actually is.

        Consumer code must throttle env.step() so exactly ``n`` actions are
        popped between trigger and the next merge; otherwise the queue
        empties and the simulated-delay anchor is meaningless.
        """
        self._simulated_delay_ticks = int(n)
        logger.info("RTC simulated_delay_ticks = %d (wall-clock latency ignored)", n)

    def set_delay_sampler(self, sampler: Any | None) -> None:
        """Draw every inference's arrival delay from ``sampler`` (drawn-delay mode).

        ``sampler`` needs ``draw() -> int`` and ``reseed(entropy)``, like
        ``scripts/delay_distribution.EmpiricalDelay``; call
        :meth:`reseed_delay_sampler` (engine paused) at every episode start.
        The chunk computed at tick t enters at tick t+d: for d ticks the
        consumer keeps executing the old chunk, or is starved once the queue
        runs dry; it is held still only after those d ticks if the real
        inference is slower. Takes precedence over ``set_simulated_delay_ticks``.
        """
        self._delay_sampler = sampler
        logger.info("RTC arrival delay drawn per inference from %s", sampler)

    def reseed_delay_sampler(self, entropy) -> None:
        """Restart the drawn-delay sequence; under the merge lock, so no draw straddles it."""
        if self._delay_sampler is None:
            return
        with self._merge_lock:
            self._delay_sampler.reseed(entropy)

    def set_guidance_delay_override(self, n: int | None) -> None:
        """Declare ``n`` ticks to the RTC guidance whatever the arrival delay (None = same)."""
        self._guidance_delay_override = None if n is None else int(n)
        if n is not None:
            logger.info("RTC guidance delay pinned at %d ticks", int(n))

    def set_target_chunk_size(self, n: int | None) -> None:
        """Force generated chunks to a target length before they enter the queue."""
        self._target_chunk_size = None if n is None else int(n)
        if self._target_chunk_size is not None and self._target_chunk_size <= 0:
            raise ValueError(f"target_chunk_size must be positive, got {self._target_chunk_size}")
        logger.info("RTC target_chunk_size = %s", self._target_chunk_size)

    def _truncate_to_target_chunk_size(
        self,
        original: torch.Tensor,
        processed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._target_chunk_size is None:
            return original, processed

        target = self._target_chunk_size
        original_len = int(original.shape[0])
        processed_len = int(processed.shape[0])
        if original_len < target or processed_len < target:
            raise ValueError(
                "target_chunk_size is longer than generated chunk: "
                f"target={target}, original_len={original_len}, processed_len={processed_len}"
            )

        if self._dump_dir is not None:
            self._pending_dump["target_chunk_size"] = int(target)
            self._pending_dump["chunk_size_before_truncate"] = np.array(
                [original_len, processed_len], dtype=np.int64
            )
        return original[:target].clone(), processed[:target].clone()

    def set_runtime_blend_steps(self, n: int) -> None:
        """Blend processed old/new queue actions for ``n`` ticks after merge."""
        self._runtime_blend_steps = int(n)
        if self._runtime_blend_steps < 0:
            raise ValueError(f"runtime_blend_steps must be >= 0, got {self._runtime_blend_steps}")
        logger.info("RTC runtime_blend_steps = %d", self._runtime_blend_steps)

    def set_fixed_noise(self, noise: torch.Tensor | None) -> None:
        """Use a fixed SmolVLA initial-noise ticket for RTC chunk generation."""
        self._fixed_noise = None if noise is None else noise.detach().clone().contiguous()

    def _apply_runtime_blend(
        self,
        processed: torch.Tensor,
        delay: int,
        old_processed_leftover: torch.Tensor | None,
    ) -> torch.Tensor:
        """Crossfade command-space actions after the new chunk becomes executable.

        ``ActionQueue.merge`` will discard ``processed[:delay]``. Therefore the
        blend is written into ``processed[delay:delay+K]`` while ``original`` is
        left untouched for RTC policy-space prefix guidance.
        """
        steps = self._runtime_blend_steps
        if steps <= 0 or old_processed_leftover is None or old_processed_leftover.numel() == 0:
            return processed
        if old_processed_leftover.shape[-1] != processed.shape[-1]:
            logger.debug(
                "Skipping runtime blend because dimensions differ: old_dim=%d, new_dim=%d",
                old_processed_leftover.shape[-1],
                processed.shape[-1],
            )
            return processed

        delay = max(0, int(delay))
        available_new = max(0, int(processed.shape[0]) - delay)
        available_old = int(old_processed_leftover.shape[0])
        blend_n = min(steps, available_new, available_old)
        if blend_n <= 0:
            return processed

        out = processed.clone()
        device = out.device
        dtype = out.dtype
        u = torch.arange(1, blend_n + 1, device=device, dtype=dtype) / float(blend_n + 1)
        alpha = u * u * (3.0 - 2.0 * u)  # smoothstep, 0->1 with low endpoint slope.
        alpha = alpha.unsqueeze(-1)
        old = old_processed_leftover[:blend_n].to(device=device, dtype=dtype)
        new = out[delay : delay + blend_n]
        out[delay : delay + blend_n] = (1.0 - alpha) * old + alpha * new

        if self._dump_dir is not None:
            self._pending_dump["runtime_blend_steps"] = int(steps)
            self._pending_dump["runtime_blend_applied"] = int(blend_n)
            self._pending_dump["runtime_blend_delay"] = int(delay)
        return out

    @property
    def merge_count(self) -> int:
        """Monotonic count of successful queue.merge() calls. Eval loops watch
        this to detect "new chunk landed → reset consumer pop counter"."""
        return self._merge_count

    def _write_chunk_dump(
        self,
        *,
        original: torch.Tensor,
        processed: torch.Tensor,
        delay_ticks: int,
        inference_s: float,
        idx_before: int,
        obs: dict | None,
    ) -> None:
        if self._dump_dir is None:
            return
        path = self._dump_dir / f"chunk_{self._dump_index:06d}.npz"
        self._dump_index += 1
        try:
            data = {
                "original": original.detach().cpu().numpy(),
                "processed": processed.detach().cpu().numpy(),
                "delay_ticks": int(delay_ticks),
                "inference_s": float(inference_s),
                "idx_before": int(idx_before),
                "timestamp": float(time.time()),
            }
            if obs is not None:
                # Snapshot scalar state values keyed by name (joint_X.pos, ...).
                scalars = {
                    k: float(v)
                    for k, v in obs.items()
                    if isinstance(v, (int, float)) and (k.endswith(".pos") or k.endswith(".tau"))
                }
                if scalars:
                    data["obs_state_keys"] = np.array(list(scalars.keys()))
                    data["obs_state_values"] = np.array(list(scalars.values()), dtype=np.float64)
            # Merge in subclass-supplied fields.
            for k, v in self._pending_dump.items():
                data[k] = np.asarray(v) if not isinstance(v, np.ndarray) else v
            self._pending_dump.clear()
            np.savez(path, **data)
        except Exception:
            logger.debug("chunk dump failed", exc_info=True)
            self._pending_dump.clear()

    # ------------------------------------------------------------------
    # RTC: background inference thread
    # ------------------------------------------------------------------

    def _rtc_loop(self) -> None:
        """Background thread that generates action chunks via RTC."""
        try:
            latency_tracker = LatencyTracker()
            # Wall-clock guidance delay: max over the last _RTC_LATENCY_WINDOW
            # latencies, never counting the first inference of the thread (cold
            # start). LatencyTracker is still fed for its own bookkeeping.
            latency_window: deque[float] = deque(maxlen=_RTC_LATENCY_WINDOW)
            time_per_chunk = 1.0 / self._fps
            policy_device = torch.device(self._device)

            warmup_required = max(1, self._compile_warmup_inferences) if self._use_torch_compile else 0
            inference_count = 0
            consecutive_errors = 0

            while not self._shutdown_event.is_set():
                if not self._policy_active.is_set():
                    time.sleep(_RTC_IDLE_SLEEP_S)
                    continue

                queue = self._action_queue
                with self._obs_lock:
                    obs = self._obs_holder.get("obs")
                if queue is None or obs is None:
                    time.sleep(_RTC_IDLE_SLEEP_S)
                    continue

                if queue.qsize() <= self._rtc_queue_threshold:
                    delay_pending_set = False
                    try:
                        drawn = self._delay_sampler is not None
                        drawn_delay = None
                        if drawn:
                            # Draw under the merge lock and only while active:
                            # reseed_delay_sampler() runs (paused) right after
                            # reset(), so a draw never straddles two episodes.
                            # The pending window opens in the same critical
                            # section, so reset() (which closes it) cannot fall
                            # between the epoch read and the window.
                            with self._merge_lock:
                                if not self._policy_active.is_set():
                                    continue
                                epoch = self._epoch
                                drawn_delay = int(self._delay_sampler.draw())
                                draw_index = int(getattr(self._delay_sampler, "draw_index", -1))
                                draw_entropy = tuple(getattr(self._delay_sampler, "entropy", None) or ())
                                current_time = time.perf_counter()
                                idx_before = queue.get_action_index()
                                tick_before = self._consumer_ticks
                                queued_before = queue.qsize()
                                if queued_before > 0:
                                    self._set_simulated_delay_pending(idx_before, drawn_delay, tick=tick_before)
                                    delay_pending_set = True
                        else:
                            # Read the generation before anything else of this
                            # iteration: if reset() runs while this chunk is being
                            # produced, the chunk belongs to the old episode.
                            epoch = self._epoch
                            current_time = time.perf_counter()
                            idx_before = queue.get_action_index()
                            tick_before = self._consumer_ticks
                            queued_before = queue.qsize()
                        had_actions_before = queued_before > 0
                        prev_actions = queue.get_left_over()

                        latency = max(latency_window) if latency_window else 0.0
                        delay = math.ceil(latency / time_per_chunk) if latency else 0
                        # Arrival delay: ticks between the trigger and the first
                        # executed tick of the new chunk (None = wall clock).
                        if drawn:
                            arrival_delay = drawn_delay
                        elif self._simulated_delay_ticks is not None:
                            arrival_delay = int(self._simulated_delay_ticks)
                        else:
                            arrival_delay = None
                        guidance_delay = int(arrival_delay) if arrival_delay is not None else int(delay)
                        if self._guidance_delay_override is not None:
                            guidance_delay = int(self._guidance_delay_override)
                        if (
                            not drawn
                            and self._simulated_delay_ticks is not None
                            and arrival_delay > 0
                            and had_actions_before
                        ):
                            self._set_simulated_delay_pending(idx_before, arrival_delay)
                            delay_pending_set = True

                        obs_batch = build_dataset_frame(self._hw_features, obs, prefix="observation")
                        obs_batch = prepare_observation_for_inference(
                            obs_batch, policy_device, self._task, self._robot.robot_type
                        )
                        obs_batch["task"] = [self._task]

                        preprocessed = self._preprocessor(obs_batch)

                        if prev_actions is not None and self._relative_step is not None:
                            # Rebase against the raw cached state so the leftover tail stays in
                            # the training-time coordinate frame.
                            raw_state = self._relative_step.get_cached_state()
                            if raw_state is not None:
                                prev_abs = _queue_processed_left_over(queue)
                                same_space = (
                                    prev_abs is not None
                                    and prev_abs.numel() > 0
                                    and prev_abs.shape[-1] == prev_actions.shape[-1]
                                )
                                if same_space:
                                    prev_actions = reanchor_relative_rtc_prefix(
                                        prev_actions_absolute=prev_abs,
                                        current_state=raw_state,
                                        relative_step=self._relative_step,
                                        normalizer_step=self._normalizer_step,
                                        policy_device=policy_device,
                                    )
                                elif prev_abs is not None and prev_abs.numel() > 0:
                                    logger.debug(
                                        "Skipping RTC relative-prefix reanchor because original "
                                        "and processed action spaces differ: original_dim=%d, processed_dim=%d",
                                        prev_actions.shape[-1],
                                        prev_abs.shape[-1],
                                    )

                        prev_actions_len = 0
                        if prev_actions is not None:
                            prev_actions_len = int(prev_actions.shape[0])
                            if prev_actions_len == 0:
                                # Drained queue: there is nothing to clamp-extend and no
                                # trajectory to guide toward. Fall through unguided rather
                                # than raising -- an empty queue stays empty, so raising here
                                # would burn the consecutive-error budget and shut the engine
                                # down instead of recovering on the next chunk.
                                logger.warning(
                                    "RTC prefix is empty (queue drained); merging this chunk unguided."
                                )
                                prev_actions = None
                            else:
                                prev_actions = _normalize_prev_actions_length(
                                    prev_actions, target_steps=self._rtc_config.execution_horizon
                                )
                        if self._dump_dir is not None:
                            self._pending_dump["rtc_prev_leftover_len"] = int(prev_actions_len)
                            self._pending_dump["rtc_execution_horizon"] = int(
                                self._rtc_config.execution_horizon
                            )
                            self._pending_dump["rtc_guidance_delay"] = int(guidance_delay)
                            self._pending_dump["rtc_prefix_weights"] = _rtc_prefix_weights(
                                self._rtc_config.prefix_attention_schedule,
                                start=guidance_delay,
                                end=self._rtc_config.execution_horizon,
                                total=int(getattr(self._policy.config, "chunk_size", 0)) or 1,
                            )

                        fixed_noise = self._fixed_noise
                        if fixed_noise is not None:
                            fixed_noise = fixed_noise.to(device=policy_device, dtype=torch.float32)
                        actions = self._policy.predict_action_chunk(
                            preprocessed,
                            noise=fixed_noise,
                            inference_delay=guidance_delay,
                            prev_chunk_left_over=prev_actions,
                            execution_horizon=self._rtc_config.execution_horizon,
                        )
                        if self._shutdown_event.is_set():
                            break

                        original = actions.squeeze(0).clone()
                        processed = self._postprocessor(actions).squeeze(0)
                        original, processed = self._truncate_to_target_chunk_size(original, processed)
                        new_latency = time.perf_counter() - current_time
                        # Sim mode: override wall-clock-derived delay with a
                        # fixed tick count so the QP anchor + merge match
                        # production HW timing regardless of dev GPU speed.
                        if arrival_delay is not None:
                            new_delay = int(arrival_delay)
                        else:
                            new_delay = math.ceil(new_latency / time_per_chunk)
                        if delay_pending_set:
                            self._wait_for_simulated_delay_consumption(
                                queue, idx_before, new_delay,
                                start_tick=tick_before if drawn else None,
                                epoch=epoch,
                            )
                        if self._shutdown_event.is_set():
                            break
                        # Never drop more ticks than the consumer actually popped
                        # since the trigger (same rule as ActionQueue in later
                        # LeRobot releases, which 0.4.4 lacks). With a simulated
                        # delay and an empty queue (episode start, after a soft
                        # reset) the consumer is blocked, nothing is popped, and
                        # dropping the fixed delay would throw away the first ticks of
                        # the plan; on the wall clock a queue that ran dry would make
                        # the merge splice ahead of the commanded pose.
                        consumed = max(0, queue.get_action_index() - idx_before)
                        if drawn:
                            # Drawn delay: the clock is the consumer's ticks, so
                            # ticks starved after the queue ran dry count too and
                            # the chunk still enters at its own tick d.
                            elapsed = max(0, self._consumer_ticks - tick_before)
                            if elapsed < new_delay:
                                new_delay = elapsed
                            if self._dump_dir is not None:
                                self._pending_dump["sim_delay_drawn"] = int(drawn_delay)
                                self._pending_dump["sim_delay_draw_index"] = int(draw_index)
                                self._pending_dump["sim_delay_entropy"] = np.asarray(draw_entropy, dtype=np.int64)
                                self._pending_dump["sim_delay_elapsed_ticks"] = int(elapsed)
                                self._pending_dump["sim_delay_popped"] = int(consumed)
                                self._pending_dump["sim_delay_starved_ticks"] = int(max(0, elapsed - consumed))
                                self._pending_dump["sim_delay_queue_at_trigger"] = int(queued_before)
                        elif consumed < new_delay:
                            new_delay = consumed

                        # Keep an unsmoothed copy for the debug dump.
                        processed_raw_for_dump = (
                            processed.clone() if self._dump_dir is not None else None
                        )

                        inference_count += 1
                        consecutive_errors = 0
                        is_warmup = self._use_torch_compile and inference_count <= warmup_required
                        if is_warmup:
                            latency_tracker.reset()
                            latency_window.clear()
                        else:
                            latency_tracker.add(new_latency)
                            if inference_count > 1:
                                latency_window.append(new_latency)

                        original, processed = self._prepare_queue_chunks(original, processed, new_delay)
                        old_processed_leftover = _queue_processed_left_over(queue)
                        if (
                            self._dump_dir is not None
                            and self._runtime_blend_steps > 0
                            and old_processed_leftover is not None
                        ):
                            self._pending_dump["processed_pre_runtime_blend"] = (
                                processed.detach().cpu().numpy()
                            )
                            self._pending_dump["old_processed_leftover_at_merge"] = (
                                old_processed_leftover.detach().cpu().numpy()
                            )
                        processed = self._apply_runtime_blend(
                            processed,
                            new_delay,
                            old_processed_leftover,
                        )

                        # Optional debug dump (one .npz per chunk).
                        if self._dump_dir is not None:
                            if processed_raw_for_dump is not None:
                                # ``processed`` may have been smoothed by the
                                # subclass; record the pre-smoother snapshot
                                # under a separate key so we can diff offline.
                                self._pending_dump.setdefault(
                                    "processed_pre_smooth",
                                    processed_raw_for_dump.detach().cpu().numpy(),
                                )
                            self._write_chunk_dump(
                                original=original,
                                processed=processed,
                                delay_ticks=new_delay,
                                inference_s=new_latency,
                                idx_before=idx_before,
                                obs=obs,
                            )

                        idx_for_delay_check = idx_before if had_actions_before else None
                        if drawn and consumed != new_delay:
                            idx_for_delay_check = None  # starved ticks: the gap is the point
                        with self._merge_lock:
                            stale = epoch != self._epoch
                            if not stale:
                                queue.merge(original, processed, new_delay, idx_for_delay_check)
                                self._merge_count += 1
                        if delay_pending_set:
                            self._clear_simulated_delay_pending()
                            delay_pending_set = False

                        if (
                            is_warmup
                            and inference_count >= warmup_required
                            and not self._compile_warmup_done.is_set()
                        ):
                            self._compile_warmup_done.set()
                            logger.info("Compile warmup complete (%d inferences)", inference_count)

                        if stale:
                            logger.info("Dropped a chunk produced before reset() (stale episode state)")
                        else:
                            logger.debug("RTC inference latency=%.2fs, queue=%d", new_latency, queue.qsize())

                    except Exception as e:
                        consecutive_errors += 1
                        logger.error(
                            "RTC inference error (%d/%d): %s",
                            consecutive_errors,
                            _RTC_MAX_CONSECUTIVE_ERRORS,
                            e,
                        )
                        logger.debug(traceback.format_exc())
                        if consecutive_errors >= _RTC_MAX_CONSECUTIVE_ERRORS:
                            # Persistent failure: stop retrying and propagate shutdown.
                            raise
                        time.sleep(_RTC_ERROR_RETRY_DELAY_S)
                        if delay_pending_set:
                            self._clear_simulated_delay_pending()
                else:
                    time.sleep(_RTC_IDLE_SLEEP_S)

        except Exception as e:
            logger.error("Fatal error in RTC thread: %s", e)
            logger.error(traceback.format_exc())
            self._rtc_error.set()
            # Unblock any warmup waiters so the main loop doesn't spin forever
            self._compile_warmup_done.set()
            # Signal the top-level shutdown so strategies exit their control loops
            if self._global_shutdown_event is not None:
                self._global_shutdown_event.set()
