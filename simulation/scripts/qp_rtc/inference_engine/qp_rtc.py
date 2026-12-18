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

"""RTC inference engine with optional EE retargeting and QP joint smoothing.

The queue keeps two action spaces separate:

* ``original`` remains the policy-space chunk used as RTC
  ``prev_chunk_left_over``. For an EE SmolVLA policy this is still EE 7D.
* ``processed`` is the command-space chunk consumed by the robot. In joint
  mode it is the postprocessor output. In EE mode it is produced by
  batch warm-started IK before being passed through :class:`QPSmoother`.

Anchor strategy (most-to-least preferred). The QP pins the anchor on the
tick just before the first executed one (``y[delay-1]``, or ``y[0]`` when
``delay == 0``):

1. The last command-space action commanded to the robot
   (``notify_last_commanded_action``; with a drawn delay, the last popped one).
2. The latest observation, looking up the canonical joint keys directly.
3. None: the first pure joint-space chunk is allowed to start unanchored
   (loose). EE retargeting requires a joint seed and raises if neither source
   is available.
"""

from __future__ import annotations

import logging
from threading import Event, Lock
from typing import TYPE_CHECKING

import numpy as np
import torch

try:
    from lerobot.policies.chunk_smoother import QPSmoother
except ImportError:
    # Local fallback when the installed lerobot does not ship chunk_smoother.
    # Resolves to scripts/qp_rtc/chunk_smoother/.
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from chunk_smoother import QPSmoother
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import PolicyProcessorPipeline

from ..robot_wrapper import ThreadSafeRobot
from .rtc import RTCInferenceEngine

if TYPE_CHECKING:
    from .factory import QPRTCInferenceConfig

logger = logging.getLogger(__name__)


class QPSmoothedRTCInferenceEngine(RTCInferenceEngine):
    """RTC + optional EE->joint retargeting + QP chunk smoother."""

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
        *,
        qp_config: "QPRTCInferenceConfig",
        ordered_action_keys: list[str],
        use_torch_compile: bool = False,
        compile_warmup_inferences: int = 2,
        rtc_queue_threshold: int = 30,
        shutdown_event: Event | None = None,
    ) -> None:
        super().__init__(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            robot_wrapper=robot_wrapper,
            rtc_config=rtc_config,
            hw_features=hw_features,
            task=task,
            fps=fps,
            device=device,
            use_torch_compile=use_torch_compile,
            compile_warmup_inferences=compile_warmup_inferences,
            rtc_queue_threshold=rtc_queue_threshold,
            shutdown_event=shutdown_event,
        )

        self._qp_config = qp_config
        self._policy_action_keys = list(ordered_action_keys)
        self._input_action_space = str(getattr(qp_config, "input_action_space", "joint")).lower()
        if self._input_action_space not in ("joint", "ee"):
            raise ValueError("QPRTC input_action_space must be 'joint' or 'ee'")

        self._command_action_keys = self._resolve_command_action_keys()
        self._ordered_action_keys = self._command_action_keys
        self._smoother = QPSmoother(qp_config, self._command_action_keys)

        self._joint_indices = [self._command_action_keys.index(k) for k in qp_config.joint_keys]
        self._gripper_index = (
            self._command_action_keys.index(qp_config.gripper_key)
            if qp_config.gripper_key is not None and qp_config.gripper_key in self._command_action_keys
            else None
        )

        self._ee_indices: list[int] | None = None
        self._ee_gripper_index: int | None = None
        self._ik = None
        if self._input_action_space == "ee":
            missing = [k for k in qp_config.ee_keys if k not in self._policy_action_keys]
            if missing:
                raise ValueError(
                    f"QPRTC EE input requested but ee_keys are missing from policy action keys: "
                    f"missing={missing!r}, available={self._policy_action_keys!r}"
                )
            self._ee_indices = [self._policy_action_keys.index(k) for k in qp_config.ee_keys]
            if qp_config.gripper_key is not None and qp_config.gripper_key in self._policy_action_keys:
                self._ee_gripper_index = self._policy_action_keys.index(qp_config.gripper_key)

        self._last_commanded: torch.Tensor | None = None
        self._last_commanded_lock = Lock()
        self._joint_limits_warned = False

        logger.info(
            "QPSmoothedRTCInferenceEngine initialized "
            "(input=%s, policy_dim=%d, command_dim=%d, v_max=%.1f deg/s, "
            "lambda_a=%.1f, lambda_j=%.1f, rate=%.1f Hz, unit=%s)",
            self._input_action_space,
            len(self._policy_action_keys),
            len(self._command_action_keys),
            qp_config.v_max_deg_s,
            qp_config.lambda_a,
            qp_config.lambda_j,
            qp_config.rate_hz,
            qp_config.action_unit,
        )

    @property
    def command_action_keys(self) -> list[str]:
        """Action-key order returned by ``get_action`` after queue processing."""
        return list(self._command_action_keys)

    # ------------------------------------------------------------------
    # InferenceEngine ABC override
    # ------------------------------------------------------------------

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """Pop the next action; with a drawn delay it is the QP anchor from now on.

        The drawn delay is counted in get_action calls, and the next chunk is
        solved as soon as its d-th call is counted, while the eval loop notifies
        the command only after env.step: with the notified command as anchor, the
        anchor would be the command of the tick before and the arm would stand
        still for one tick at every seam. Here the popped command becomes the
        anchor before the tick is counted. The other modes keep the base behaviour.
        """
        if self._delay_sampler is None:
            return super().get_action(obs_frame)
        if self._action_queue is None:
            return None
        action = self._action_queue.get()
        if action is not None:
            self.notify_last_commanded_action(action)
        self._consumer_ticks += 1
        return action

    def notify_last_commanded_action(self, action: torch.Tensor) -> None:
        flat = action.detach().cpu().flatten().clone()
        if flat.numel() != len(self._command_action_keys):
            logger.debug(
                "Ignoring last commanded action with dim=%d; command space dim is %d",
                flat.numel(),
                len(self._command_action_keys),
            )
            return
        with self._last_commanded_lock:
            self._last_commanded = flat

    def clear_last_commanded(self) -> None:
        """Drop the cached last-commanded action.

        Call this between episodes (after ``reset()``) so the QP anchor for
        the next episode's first chunk falls back to the fresh observation,
        not the stale command from the previous episode.
        """
        with self._last_commanded_lock:
            self._last_commanded = None

    # ------------------------------------------------------------------
    # RTC subclass override
    # ------------------------------------------------------------------

    def _prepare_queue_chunks(
        self,
        original: torch.Tensor,
        processed: torch.Tensor,
        delay: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._input_action_space == "ee":
            command = self._ee_chunk_to_joint_chunk(processed)
            if self._dump_dir is not None:
                self._pending_dump["processed_pre_ik"] = processed.detach().cpu().numpy()
        else:
            command = processed

        smoothed = self._smooth_command_chunk(command, delay)
        return original, smoothed

    def _post_process_chunk(
        self,
        original: torch.Tensor,
        processed: torch.Tensor,
        delay: int,
    ) -> torch.Tensor:
        del original
        return self._smooth_command_chunk(processed, delay)

    def _smooth_command_chunk(self, command: torch.Tensor, delay: int) -> torch.Tensor:
        q_anchor_deg = self._compute_anchor_deg()
        joint_limits_deg = self._resolve_joint_limits_deg()
        smoothed = self._smoother.solve(
            command,
            joint_limits_deg=joint_limits_deg,
            q_anchor_deg=q_anchor_deg,
            delay=int(delay),
        )
        if self._dump_dir is not None:
            if q_anchor_deg is not None:
                self._pending_dump["q_anchor_deg"] = np.asarray(q_anchor_deg)
            if joint_limits_deg is not None:
                self._pending_dump["joint_limits_deg"] = np.asarray(joint_limits_deg)
            self._pending_dump["smoother_delay"] = int(delay)
        return smoothed

    # ------------------------------------------------------------------
    # EE retargeting
    # ------------------------------------------------------------------

    def _resolve_command_action_keys(self) -> list[str]:
        configured = getattr(self._qp_config, "command_action_keys", None)
        if configured:
            return list(configured)
        if self._input_action_space == "joint":
            return list(self._policy_action_keys)
        keys = list(self._qp_config.joint_keys)
        if self._qp_config.gripper_key is not None:
            keys.append(self._qp_config.gripper_key)
        return keys

    def _ee_chunk_to_joint_chunk(self, ee_chunk: torch.Tensor) -> torch.Tensor:
        adapter = getattr(self._robot.inner, "ee_chunk_to_joint_chunk", None)
        if callable(adapter):
            converted = adapter(
                ee_chunk,
                ee_action_keys=self._policy_action_keys,
                command_action_keys=self._command_action_keys,
            )
            return torch.as_tensor(converted, dtype=ee_chunk.dtype, device=ee_chunk.device)

        return self._ee_chunk_to_joint_chunk_with_builtin_ik(ee_chunk)

    def _ee_chunk_to_joint_chunk_with_builtin_ik(self, ee_chunk: torch.Tensor) -> torch.Tensor:
        if self._ee_indices is None:
            raise RuntimeError("Internal error: EE indices were not initialized")

        q_seed_deg = self._compute_anchor_deg()
        if q_seed_deg is None:
            raise RuntimeError(
                "QPRTC EE retargeting needs a joint-space seed. Provide "
                "last_commanded_action in command space or observations containing joint_keys."
            )
        q_seed_rad = np.deg2rad(q_seed_deg.astype(np.float64))

        ik = self._get_ik()
        ee_np = ee_chunk.detach().cpu().numpy().astype(np.float64)
        command_np = np.zeros((ee_np.shape[0], len(self._command_action_keys)), dtype=np.float64)

        pos_err = []
        rot_err = []
        capped = []
        converged = []
        for t, row in enumerate(ee_np):
            ee_vals = row[self._ee_indices]
            target_pos = ee_vals[:3]
            target_rpy = ee_vals[3:6]
            q_seed_rad, info = ik.solve(target_pos, target_rpy, q_seed_rad)
            joint_unit = self._deg_to_unit(np.rad2deg(q_seed_rad))
            command_np[t, self._joint_indices] = joint_unit
            if self._gripper_index is not None and self._ee_gripper_index is not None:
                command_np[t, self._gripper_index] = row[self._ee_gripper_index]
            pos_err.append(float(info.get("pos_err", np.nan)))
            rot_err.append(float(info.get("rot_err", np.nan)))
            capped.append(bool(info.get("capped", False)))
            converged.append(bool(info.get("converged", False)))

        if self._dump_dir is not None:
            self._pending_dump["ik_pos_err"] = np.asarray(pos_err, dtype=np.float64)
            self._pending_dump["ik_rot_err"] = np.asarray(rot_err, dtype=np.float64)
            self._pending_dump["ik_capped"] = np.asarray(capped, dtype=np.bool_)
            self._pending_dump["ik_converged"] = np.asarray(converged, dtype=np.bool_)

        return torch.from_numpy(command_np).to(dtype=ee_chunk.dtype, device=ee_chunk.device)

    def _get_ik(self):
        if self._ik is None:
            try:
                from piper_harvest_lab.ee_ik_solver import PiperEEIK
            except ImportError as e:
                raise ImportError(
                    "QPRTC input_action_space='ee' needs either robot.inner.ee_chunk_to_joint_chunk "
                    "or piper_harvest_lab.ee_ik_solver.PiperEEIK on PYTHONPATH."
                ) from e
            self._ik = PiperEEIK(
                max_iters=self._qp_config.ee_ik_max_iters,
                pos_tol=self._qp_config.ee_ik_pos_tol_m,
                rot_tol=self._qp_config.ee_ik_rot_tol_rad,
                damping=self._qp_config.ee_ik_damping,
                max_step=self._qp_config.ee_ik_max_step_rad,
                free_yaw=self._qp_config.ee_ik_free_yaw,
                null_space_weight=self._qp_config.ee_ik_null_space_weight,
                max_joint_step=self._qp_config.ee_ik_max_joint_step_rad,
            )
        return self._ik

    # ------------------------------------------------------------------
    # Anchor + limit resolution
    # ------------------------------------------------------------------

    def _compute_anchor_deg(self) -> np.ndarray | None:
        """Resolve the joint-space anchor for the QP, in degrees."""
        with self._last_commanded_lock:
            last = self._last_commanded.clone() if self._last_commanded is not None else None
        if last is not None and last.numel() == len(self._command_action_keys):
            joint_unit = last[self._joint_indices].cpu().numpy().astype(np.float64)
            return self._unit_to_deg(joint_unit)

        with self._obs_lock:
            obs = self._obs_holder.get("obs") if self._obs_holder else None
        if obs is not None:
            joint_keys = self._qp_config.joint_keys
            if all(k in obs and isinstance(obs[k], (int, float)) for k in joint_keys):
                joint_unit = np.array([float(obs[k]) for k in joint_keys], dtype=np.float64)
                return self._unit_to_deg(joint_unit)

        if self._qp_config.strict_anchor:
            raise RuntimeError(
                "QPSmoothedRTCInferenceEngine: strict_anchor=True but no anchor source "
                "available (no command-space last action, and observation does "
                f"not contain all of {self._qp_config.joint_keys})."
            )
        return None

    def _resolve_joint_limits_deg(self) -> np.ndarray | None:
        """Pull joint limits, in degrees, from config or robot, as a (N, 2) array."""
        cfg_limits = self._qp_config.joint_limits_deg
        if cfg_limits is not None:
            return np.asarray(cfg_limits, dtype=np.float64)

        robot_limits = self._robot.joint_limits_deg
        if robot_limits is not None:
            lo, hi = robot_limits
            return np.column_stack([np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)])

        if not self._joint_limits_warned:
            logger.warning(
                "QPSmoothedRTCInferenceEngine: no joint_limits_deg available "
                "(config and robot both returned None). Range bounds will not be enforced."
            )
            self._joint_limits_warned = True
        return None

    # ------------------------------------------------------------------
    # Unit conversion helpers (mirror QPSmoother)
    # ------------------------------------------------------------------

    def _unit_to_deg(self, joint_values: np.ndarray) -> np.ndarray:
        """Convert a 1D array of joint values in cfg.action_unit to degrees."""
        unit = self._qp_config.action_unit
        if unit == "deg":
            return joint_values
        if unit == "rad":
            return np.degrees(joint_values)
        limits = self._resolve_joint_limits_deg()
        if limits is None:
            raise RuntimeError(
                "QPSmoothedRTCInferenceEngine: cannot convert pct anchor without joint_limits_deg."
            )
        lo = limits[:, 0]
        hi = limits[:, 1]
        return lo + (joint_values + 100.0) / 200.0 * (hi - lo)

    def _deg_to_unit(self, joint_deg: np.ndarray) -> np.ndarray:
        """Convert a 1D degree vector to cfg.action_unit."""
        unit = self._qp_config.action_unit
        if unit == "deg":
            return joint_deg
        if unit == "rad":
            return np.radians(joint_deg)
        limits = self._resolve_joint_limits_deg()
        if limits is None:
            raise RuntimeError(
                "QPSmoothedRTCInferenceEngine: cannot convert IK output to pct without joint_limits_deg."
            )
        lo = limits[:, 0]
        hi = limits[:, 1]
        denom = np.maximum(hi - lo, 1e-9)
        return np.clip((joint_deg - lo) / denom, 0.0, 1.0) * 200.0 - 100.0
