"""Isaac-Lab read-only adapter exposing the contract required by
``RTCInferenceEngine`` / ``QPSmoothedRTCInferenceEngine``.

The engine never calls ``send_action`` or ``get_observation`` (those are
production-side, real-hardware paths). In sim we drive the env directly with
``env.step()`` and publish observations via ``engine.notify_observation``.

What the engine actually reads from the robot wrapper:
  - ``robot_type``      str: label, not behavioural
  - ``action_features`` list[str]: canonical action key order (used inside
                                    RelativeActionsProcessorStep setup only)
  - ``joint_limits_deg`` (lo, hi) tuple of arrays in degrees; used by QP and
                                    by built-in IK as URDF-frame range.
                                    config.joint_limits_deg takes precedence over
                                    this when set; this is the fallback.
  - ``inner``           any: optional callable container exposing
                              ``ee_chunk_to_joint_chunk`` if a custom batch-IK
                              is wired. We leave it None so the engine uses
                              its built-in PiperEEIK.
"""
from __future__ import annotations

import numpy as np


class IsaacRobotShim:
    """Minimal read-only shim. send_action / get_observation are stubs that
    raise; they should never fire in sim (the engine doesn't call them)."""

    def __init__(
        self,
        joint_limits_deg: np.ndarray,
        action_features: list[str] | None = None,
        robot_type: str = "piper",
    ):
        # joint_limits_deg expected as (N, 2) array in degrees (URDF-frame),
        # converted to the (lo, hi) tuple shape the engine reads.
        lim = np.asarray(joint_limits_deg, dtype=np.float64)
        assert lim.ndim == 2 and lim.shape[1] == 2, \
            f"joint_limits_deg shape must be (N, 2), got {lim.shape}"
        self._joint_limits_tuple = (lim[:, 0].copy(), lim[:, 1].copy())
        self._action_features = action_features or [
            "joint_1.pos", "joint_2.pos", "joint_3.pos",
            "joint_4.pos", "joint_5.pos", "joint_6.pos",
            "gripper.pos",
        ]
        self._robot_type = robot_type

    # --- engine-required read-only props ---
    @property
    def robot_type(self) -> str:
        return self._robot_type

    @property
    def action_features(self) -> list[str]:
        return list(self._action_features)

    @property
    def joint_limits_deg(self):
        # Engine reads it as `(lo, hi)`. See QPSmoothedRTCInferenceEngine._resolve_joint_limits_deg
        # in qp_rtc.py, which falls back to this when config.joint_limits_deg is unset.
        return self._joint_limits_tuple

    @property
    def inner(self):
        # Returning None means the engine's built-in EE→joint IK is used.
        # If a callable with attribute `ee_chunk_to_joint_chunk` is set here,
        # the engine uses it instead of its built-in IK -- see
        # QPSmoothedRTCInferenceEngine._ee_chunk_to_joint_chunk in qp_rtc.py.
        return None

    # --- stubs (engine never calls these in sim mode) ---
    def get_observation(self):
        raise RuntimeError("IsaacRobotShim.get_observation: not used in sim; "
                           "engine receives obs via notify_observation.")

    def send_action(self, action):
        raise RuntimeError("IsaacRobotShim.send_action: not used in sim; "
                           "actions are dispatched via env.step in the eval loop.")
