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

"""Inference engine configs and factory.

Selection is explicit via ``--inference.type=sync|rtc``.  Adding a new
backend requires registering its config subclass and dispatching it in
:func:`create_inference_engine`.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from threading import Event

import draccus

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import PolicyProcessorPipeline

from ..robot_wrapper import ThreadSafeRobot
from .base import InferenceEngine
from .rtc import RTCInferenceEngine
from .sync import SyncInferenceEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class InferenceEngineConfig(draccus.ChoiceRegistry, abc.ABC):
    """Abstract base for inference backend configuration.

    Use ``--inference.type=<name>`` on the CLI to select a backend.
    """

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)


@InferenceEngineConfig.register_subclass("sync")
@dataclass
class SyncInferenceConfig(InferenceEngineConfig):
    """Inline synchronous inference (one policy call per control tick)."""


@InferenceEngineConfig.register_subclass("rtc")
@dataclass
class RTCInferenceConfig(InferenceEngineConfig):
    """Real-Time Chunking: async policy inference in a background thread."""

    # Eagerly constructed so draccus exposes nested fields directly on the CLI
    # (e.g. ``--inference.rtc.execution_horizon=...``).
    rtc: RTCConfig = field(default_factory=RTCConfig)
    queue_threshold: int = 30
    # If set, save one .npz per inference chunk to this directory for offline
    # analysis: original / processed / delay / latency / obs_state, plus any
    # subclass-specific fields (e.g. smoother anchor + pre-smoother chunk).
    dump_dir: str | None = None
    # If set, the engine ignores wall-clock latency and uses this many ticks
    # as the simulated production-HW delay. Eval-side logic must throttle the
    # consumer so it pops exactly this many actions per inference cycle.
    simulated_delay_ticks: int | None = None
    # If set, truncate policy chunks before post-queue merge. This is useful
    # when a checkpoint was trained/exported with a longer action horizon than
    # the RTC operating point we want to evaluate.
    target_chunk_size: int | None = None
    # Optional command-space crossfade after a new chunk lands. This is not
    # official RTC prefix guidance; keep 0 for paper-faithful RTC behavior.
    runtime_blend_steps: int = 0


@InferenceEngineConfig.register_subclass("qp_rtc")
@dataclass
class QPRTCInferenceConfig(RTCInferenceConfig):
    """RTC with QP chunk smoothing.

    Requires the ``chunk-smoother`` extra: ``pip install 'lerobot[chunk-smoother]'``.

    The smoother applies a quadratic-programming pass to each predicted action
    chunk before it enters the ``ActionQueue``, penalising acceleration/jerk
    and enforcing a velocity cap and (optional) joint range bounds.

    Defaults use the measured Piper trackable ceiling (``v_max_deg_s=55``)
    with the offline-validated high smoothness penalties.
    """

    # Defaults for the target operating point: chunk=40, delay~=9, 10 guided prefix ticks.
    rtc: RTCConfig = field(
        default_factory=lambda: RTCConfig(
            execution_horizon=19,
            prefix_attention_schedule="EXP",
        )
    )
    queue_threshold: int = 22
    runtime_blend_steps: int = 10

    v_max_deg_s: float = 55.0
    lambda_a: float = 40.0
    lambda_j: float = 20.0
    rate_hz: float = 25.0
    joint_keys: list[str] = field(
        default_factory=lambda: [f"joint_{i + 1}.pos" for i in range(6)]
    )
    gripper_key: str | None = "gripper.pos"
    # Policy action space entering this engine after the policy postprocessor.
    # "joint": processed chunks already use ``joint_keys``.
    # "ee": processed chunks use ``ee_keys`` and are batch-IK retargeted before QP.
    input_action_space: str = "joint"
    ee_keys: list[str] = field(
        default_factory=lambda: ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw"]
    )
    # Command-space action order after optional EE->joint retargeting. If None,
    # defaults to joint_keys plus gripper_key. Rollout dispatch must consume this
    # order when it differs from the policy dataset action keys.
    command_action_keys: list[str] | None = None
    # If None, the smoother falls back to ``robot_wrapper.joint_limits_deg``.
    joint_limits_deg: list[tuple[float, float]] | None = None
    # Unit of the joint actions consumed by the smoother and robot command queue.
    #   - "pct": [-100, 100] joint percentages (default for piper_full use_degrees=False)
    #   - "deg": degrees
    #   - "rad": radians
    action_unit: str = "pct"
    # EE IK parameters used when input_action_space == "ee".
    ee_ik_max_iters: int = 50
    ee_ik_pos_tol_m: float = 1e-3
    ee_ik_rot_tol_rad: float = 5e-3
    ee_ik_damping: float = 1e-2
    ee_ik_max_step_rad: float = 0.4
    ee_ik_free_yaw: bool = True
    ee_ik_null_space_weight: float = 0.1
    ee_ik_max_joint_step_rad: float = 0.30
    # If True, raise instead of letting the first chunk pass without an anchor.
    strict_anchor: bool = False


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_inference_engine(
    config: InferenceEngineConfig,
    *,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    robot_wrapper: ThreadSafeRobot,
    hw_features: dict,
    dataset_features: dict,
    ordered_action_keys: list[str],
    task: str,
    fps: float,
    device: str | None,
    use_torch_compile: bool = False,
    compile_warmup_inferences: int = 2,
    shutdown_event: Event | None = None,
) -> InferenceEngine:
    """Instantiate the appropriate inference engine from a config object."""
    logger.info("Creating inference engine: %s", config.type)
    if isinstance(config, SyncInferenceConfig):
        return SyncInferenceEngine(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            dataset_features=dataset_features,
            ordered_action_keys=ordered_action_keys,
            task=task,
            device=device,
            robot_type=robot_wrapper.robot_type,
        )
    # QP variant must come before the generic RTC check (QPRTCInferenceConfig
    # subclasses RTCInferenceConfig, so isinstance matches both).
    if isinstance(config, QPRTCInferenceConfig):
        try:
            from .qp_rtc import QPSmoothedRTCInferenceEngine
        except ImportError as e:
            raise ImportError(
                "The 'qp_rtc' inference engine requires the 'chunk-smoother' extra. "
                "Install via: pip install 'lerobot[chunk-smoother]'"
            ) from e
        engine_qp = QPSmoothedRTCInferenceEngine(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            robot_wrapper=robot_wrapper,
            rtc_config=config.rtc,
            hw_features=hw_features,
            task=task,
            fps=fps,
            device=device,
            use_torch_compile=use_torch_compile,
            compile_warmup_inferences=compile_warmup_inferences,
            rtc_queue_threshold=config.queue_threshold,
            shutdown_event=shutdown_event,
            qp_config=config,
            ordered_action_keys=ordered_action_keys,
        )
        if config.dump_dir:
            engine_qp.enable_chunk_dump(config.dump_dir)
        if getattr(config, "simulated_delay_ticks", None) is not None:
            engine_qp.set_simulated_delay_ticks(int(config.simulated_delay_ticks))
        if getattr(config, "target_chunk_size", None) is not None:
            engine_qp.set_target_chunk_size(int(config.target_chunk_size))
        if getattr(config, "runtime_blend_steps", 0):
            engine_qp.set_runtime_blend_steps(int(config.runtime_blend_steps))
        return engine_qp
    if isinstance(config, RTCInferenceConfig):
        engine_rtc = RTCInferenceEngine(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            robot_wrapper=robot_wrapper,
            rtc_config=config.rtc,
            hw_features=hw_features,
            task=task,
            fps=fps,
            device=device,
            use_torch_compile=use_torch_compile,
            compile_warmup_inferences=compile_warmup_inferences,
            rtc_queue_threshold=config.queue_threshold,
            shutdown_event=shutdown_event,
        )
        if config.dump_dir:
            engine_rtc.enable_chunk_dump(config.dump_dir)
        if getattr(config, "simulated_delay_ticks", None) is not None:
            engine_rtc.set_simulated_delay_ticks(int(config.simulated_delay_ticks))
        if getattr(config, "target_chunk_size", None) is not None:
            engine_rtc.set_target_chunk_size(int(config.target_chunk_size))
        if getattr(config, "runtime_blend_steps", 0):
            engine_rtc.set_runtime_blend_steps(int(config.runtime_blend_steps))
        return engine_rtc
    raise ValueError(f"Unknown inference engine type: {type(config).__name__}")
