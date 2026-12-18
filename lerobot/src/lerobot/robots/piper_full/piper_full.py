"""AgileX Piper 6-DOF arm with parallel gripper, position control through ``piper_sdk``.

  * Observation: ``{joint_{1..6}.pos, gripper.pos, gripper.tau, + cameras}``
  * Action:      ``{joint_{1..6}.pos, gripper.pos}``

Joints are normalised to ``[-100, 100]`` by default (flip with ``use_degrees=True``).
The gripper is always in ``[0, 100]`` (0 = closed, 100 = fully open at ``gripper_max_mm``).
"""

from __future__ import annotations

import logging
import math
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position
from lerobot.utils.errors import DeviceNotConnectedError

from .cam3_autoexposure import correct_frame
from .config_piper_full import PiperFullConfig
from .piper_full_sdk import PiperFullSDK, require_finite

logger = logging.getLogger(__name__)


class PiperFull(Robot):
    """Piper 6-DOF arm with gripper and optional cameras."""

    config_class = PiperFullConfig
    name = "piper_full"

    def __init__(self, config: PiperFullConfig):
        super().__init__(config)
        self.config = config
        self._sdk: PiperFullSDK | None = None
        self.cameras = make_cameras_from_configs(config.cameras)
        self._tau_filtered: float = 0.0
        self._last_frames: dict[str, np.ndarray] = {}
        self._last_joint_deg: list[float] | None = None
        self._last_gripper_mm: float | None = None
        self._homing_stopped = False  # a homing move was interrupted: do not retry it until connect()
        # Set by lerobot-rollout to its shutdown event: a homing stops when it is set.
        self.stop_event = None
        # Age of the joint feedback frame at the last get_observation (read by the tick log).
        self.last_feedback_age_s: float | None = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return (
            self._sdk is not None
            and self._sdk.is_connected
            and all(cam.is_connected for cam in self.cameras.values())
        )

    @property
    def joint_limits_deg(self) -> tuple[list[float], list[float]] | None:
        if self._sdk is None or not self._sdk.is_connected:
            return None
        oriented_min, oriented_max = self._oriented_joint_limits_deg()
        return list(oriented_min), list(oriented_max)

    def connect(self, calibrate: bool = True) -> None:  # noqa: ARG002 — SDK self-calibrates
        if self._sdk is None:
            self._sdk = PiperFullSDK(
                can_channel=self.config.can_channel,
                can_interface=self.config.can_interface,
                can_bitrate=self.config.can_bitrate,
                firmware=self.config.firmware,
                speed_percent=self.config.speed_percent,
                enable_timeout_s=self.config.enable_timeout_s,
            )
        self._homing_stopped = False
        self._sdk.connect()
        if self.config.home_on_connect:
            self.go_home()
        for cam in self.cameras.values():
            cam.connect()
        self.configure()
        self._log_joint_limits()
        logger.info("[PiperFull] Connected (%s, fw=%s)", self.config.can_channel, self.config.firmware)

    def disconnect(self) -> None:
        try:
            if (
                self._sdk is not None
                and self._sdk.is_connected
                and self.config.home_on_disconnect
                and not self._homing_stopped
            ):
                try:
                    self.go_home()
                except Exception as e:  # the arm already holds its measured pose
                    logger.warning("[PiperFull] Homing before disconnect stopped: %s", e)
        finally:
            if self._sdk is not None:
                self._sdk.disconnect()
                self._sdk = None
            for cam in self.cameras.values():
                cam.disconnect()
            logger.info("[PiperFull] Disconnected")

    # ------------------------------------------------------------------
    # Calibration (SDK enforces preset limits; calibration file is optional)
    # ------------------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        """Piper joint limits are firmware-defined; gripper stroke is configured via `gripper_max_mm`."""
        return None

    def configure(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Feature schema
    # ------------------------------------------------------------------

    @property
    def _motors_obs_ft(self) -> dict[str, type]:
        ft: dict[str, type] = {f"{name}.pos": float for name in self.config.joint_names}
        ft["gripper.pos"] = float
        ft["gripper.tau"] = float
        return ft

    @property
    def _motors_act_ft(self) -> dict[str, type]:
        ft: dict[str, type] = {f"{name}.pos": float for name in self.config.joint_names}
        ft["gripper.pos"] = float
        return ft

    @cached_property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {name: (cam.height, cam.width, 3) for name, cam in self.cameras.items()}

    @property
    def observation_features(self) -> dict:
        return {**self._motors_obs_ft, **self._cameras_ft}

    @property
    def action_features(self) -> dict:
        return self._motors_act_ft

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def get_observation(self) -> dict[str, Any]:
        sdk = self._require_sdk()

        sdk.check_responsive(self.config.feedback_timeout_s)
        joint_deg = sdk.get_joint_angles_deg()
        self.last_feedback_age_s = sdk.joint_feedback_age_s()
        if joint_deg is None:
            if self._last_joint_deg is None:
                raise RuntimeError("Piper has not reported joint angles yet — CAN bus up?")
            joint_deg = self._last_joint_deg
        else:
            self._last_joint_deg = joint_deg

        gripper_mm = sdk.get_gripper_width_mm()
        if gripper_mm is None:
            gripper_mm = self._last_gripper_mm if self._last_gripper_mm is not None else 0.0
        else:
            self._last_gripper_mm = gripper_mm

        self._filter_gripper_tau(sdk.get_gripper_force_n())

        obs: dict[str, Any] = {}
        if self.config.use_degrees:
            for i, name in enumerate(self.config.joint_names):
                obs[f"{name}.pos"] = joint_deg[i] * self.config.joint_signs[i]
            obs["gripper.pos"] = gripper_mm
        else:
            oriented_min, oriented_max = self._oriented_joint_limits_deg()
            for i, name in enumerate(self.config.joint_names):
                signed_deg = joint_deg[i] * self.config.joint_signs[i]
                obs[f"{name}.pos"] = self._deg_to_pct(signed_deg, oriented_min[i], oriented_max[i])
            obs["gripper.pos"] = self._mm_to_pct(gripper_mm)

        obs["gripper.tau"] = self._tau_filtered

        for cam_key, cam in self.cameras.items():
            try:
                frame = cam.async_read()
                if cam_key == "camera3" and self.config.camera3_autoexposure:
                    frame = correct_frame(frame, None)
                self._last_frames[cam_key] = frame
            except Exception as exc:
                logger.warning("[PiperFull] Camera '%s' read failed: %s — using last frame", cam_key, exc)
                frame = self._last_frames.get(cam_key)
                if frame is None:
                    frame = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
            obs[cam_key] = frame

        return obs

    def _filter_gripper_tau(self, force_n: float | None) -> None:
        # The SDK reports gripper force with the opposite sign of the physical
        # squeeze direction. Keep the observation positive-only and suppress
        # small no-contact noise before the EMA.
        tau = max(0.0, -(force_n or 0.0))
        deadband = max(0.0, float(self.config.gripper_tau_deadband_n))
        if tau < deadband:
            tau = 0.0
        alpha = max(0.0, min(1.0, float(self.config.tau_lowpass_alpha)))
        self._tau_filtered = max(0.0, alpha * tau + (1.0 - alpha) * self._tau_filtered)

    # ------------------------------------------------------------------
    # Action
    # ------------------------------------------------------------------

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        sdk = self._require_sdk()
        require_finite("piper_full", action, [*self.action_features])

        # Convert normalized action to hardware degrees / mm.
        if self.config.use_degrees:
            hw_joints_deg = [
                float(action[f"{name}.pos"]) * self.config.joint_signs[i]
                for i, name in enumerate(self.config.joint_names)
            ]
            gripper_mm: float | None = float(action["gripper.pos"]) if "gripper.pos" in action else None
        else:
            oriented_min, oriented_max = self._oriented_joint_limits_deg()
            hw_joints_deg = []
            for i, name in enumerate(self.config.joint_names):
                pct = max(-100.0, min(100.0, float(action[f"{name}.pos"])))
                signed_deg = self._pct_to_deg(pct, oriented_min[i], oriented_max[i])
                hw_joints_deg.append(signed_deg * self.config.joint_signs[i])
            gripper_mm = self._pct_to_mm(float(action["gripper.pos"])) if "gripper.pos" in action else None

        # Optional safety cap on relative delta.
        if self.config.max_relative_target is not None and self._last_joint_deg is not None:
            hw_joints_deg = self._apply_relative_cap(hw_joints_deg)

        sdk.set_joint_positions_deg(
            hw_joints_deg,
            gripper_mm=gripper_mm,
            gripper_force=self.config.gripper_force_n,
        )
        return action

    # ------------------------------------------------------------------
    # EE-policy execution support (engine-side EE→joint conversion)
    # ------------------------------------------------------------------

    def make_ee_chunk_smoother(
        self,
        *,
        policy_action_keys: list[str],
        output_action_keys: list[str],
        joint_keys: list[str] | None = None,  # noqa: ARG002 — joint names come from this config
        gripper_key: str | None = "gripper.pos",
        v_max_deg_s: float,
        lambda_a: float,
        lambda_j: float,
        rate_hz: float,
        strict_anchor: bool = False,
    ):
        """Build an EE→joint chunk smoother emitting SDK-ready joint actions.

        Called (duck-typed) by the ``qp_sync``/``qp_rtc`` engines when the
        policy emits ``ee.*`` poses: the chunk is projected, batch-IK'd and
        joint-QP-smoothed, and the output columns are this robot's joint
        actions (signed degrees or pct, matching ``use_degrees``) — the arm
        then receives plain joint commands, no Cartesian round-trip.
        """
        from ..piper_ee.ee_action_projector import EEActionProjector
        from ..piper_ee.ee_chunk_smoother import EEChunkSmoother

        cfg = self.config
        kin = self._get_ee_kinematics()
        null_space_target = np.full(kin.nq, np.nan, dtype=np.float64)
        has_null_space_target = False
        for idx, value in (
            (3, cfg.ee_null_space_neutral_j4_deg),
            (5, cfg.ee_null_space_neutral_j6_deg),
        ):
            if value is not None:
                null_space_target[idx] = math.radians(float(value))
                has_null_space_target = True
        projector = EEActionProjector(
            kin,
            max_dpos_per_step=cfg.ee_projector_max_lin_vel_m_s / rate_hz,
            max_drot_per_step=cfg.ee_projector_max_ang_vel_rad_s / rate_hz,
            solve_kwargs={
                "yaw_mode": cfg.ee_yaw_mode,
                "yaw_weight": cfg.ee_yaw_weight,
                "fallback_joint_jump_rad": cfg.ee_fallback_joint_jump_rad,
                "max_joint_step": math.radians(v_max_deg_s) / rate_hz,
                "null_space_target": null_space_target if has_null_space_target else None,
                "null_space_target_weight": cfg.ee_null_space_neutral_weight,
                "null_space_target_tolerance": math.radians(cfg.ee_null_space_neutral_tolerance_deg),
            },
        )
        return EEChunkSmoother(
            kin,
            projector,
            policy_action_keys=policy_action_keys,
            output_action_keys=output_action_keys,
            output_space="joint",
            joint_output_keys=[f"{name}.pos" for name in cfg.joint_names],
            gripper_key=gripper_key,
            q_rad_to_action=self._q_signed_rad_to_action,
            v_max_deg_s=v_max_deg_s,
            lambda_a=lambda_a,
            lambda_j=lambda_j,
            rate_hz=rate_hz,
            strict_anchor=strict_anchor,
        )

    def _get_ee_kinematics(self):
        """Cached pinocchio FK/IK backend on the bundled Piper URDF."""
        if getattr(self, "_ee_kinematics", None) is None:
            from ..piper_ee.piper_ee_ik import PiperEEKinematics

            self._ee_kinematics = PiperEEKinematics(urdf_path=self.config.ee_urdf_path)
        return self._ee_kinematics

    def _q_signed_rad_to_action(self, q_rad: np.ndarray) -> np.ndarray:
        """EE-frame (signed) radians → this robot's joint action unit.

        Counterpart of ``ee_anchor_q_from_observation``: no sign flip — the
        signed degrees ARE the action convention, optionally mapped to pct
        through the oriented limits.  ``send_action`` then undoes the signs
        toward the SDK, which lands the physical arm on the mirror of the
        EE-frame pose — i.e. exactly the pose the ``*_ee``-trained policy
        intended.
        """
        signed_deg = np.degrees(np.asarray(q_rad, dtype=np.float64))
        if self.config.use_degrees:
            return signed_deg
        omin, omax = self._oriented_joint_limits_deg()
        omin = np.asarray(omin, dtype=np.float64)
        omax = np.asarray(omax, dtype=np.float64)
        span = np.where((omax - omin) <= 0, 1.0, omax - omin)
        pct = (signed_deg - omin) / span * 200.0 - 100.0
        return np.clip(pct, -100.0, 100.0)

    def ee_anchor_q_from_observation(self, obs: dict[str, Any]) -> np.ndarray | None:
        """Observation joint values → radians in the EE-convention (signed) frame.

        The ``*_ee`` datasets were generated by running FK directly on the
        signed observation degrees — ``joint_signs`` NOT undone (verified to
        zero error against the ``_real``/``_real_ee`` pair).  Negating joints
        1/4/6 mirrors the pose across the xz-plane, so this frame is a
        mirrored twin of the physical arm; those joints have symmetric limits,
        hence the same URDF model and limits apply.  The entire engine-side EE
        path (state FK, IK anchor, chunk smoothing) works in this frame and
        ``_q_signed_rad_to_action`` maps its joints back to robot actions.
        """
        vals = []
        for name in self.config.joint_names:
            v = obs.get(f"{name}.pos")
            if not isinstance(v, (int, float)):
                return None
            vals.append(float(v))
        signed_deg = np.asarray(vals, dtype=np.float64)
        if not self.config.use_degrees:
            omin, omax = self._oriented_joint_limits_deg()
            omin = np.asarray(omin, dtype=np.float64)
            omax = np.asarray(omax, dtype=np.float64)
            signed_deg = omin + (signed_deg + 100.0) / 200.0 * (omax - omin)
        return np.deg2rad(signed_deg)

    def urdf_q_from_observation(self, obs: dict[str, Any]) -> np.ndarray | None:
        """Map an observation dict to URDF joint radians, or None if incomplete.

        Inverse of the observation convention: pct → signed degrees (through
        the oriented limits) when ``use_degrees=False``, then the sign is
        undone and degrees become radians.
        """
        q_signed = self.ee_anchor_q_from_observation(obs)
        if q_signed is None:
            return None
        signs = np.asarray(self.config.joint_signs, dtype=np.float64)
        return q_signed * signs

    def ee_pose_from_observation(self, obs: dict[str, Any]) -> dict[str, float] | None:
        """FK: observation joint values → the six ``ee.*`` pose scalars.

        Computed in the EE-convention (signed) frame the ``*_ee`` datasets
        were generated in (see ``ee_anchor_q_from_observation``), so policies
        trained on them see a consistent state.  Used (duck-typed) by the qp
        engines to feed EE-state policies running on this joint-space robot.
        Returns None when the observation lacks joint values.
        """
        q_rad = self.ee_anchor_q_from_observation(obs)
        if q_rad is None:
            return None
        pos, _rot, rpy = self._get_ee_kinematics().fk(q_rad)
        return {
            "ee.x": float(pos[0]),
            "ee.y": float(pos[1]),
            "ee.z": float(pos[2]),
            "ee.roll": float(rpy[0]),
            "ee.pitch": float(rpy[1]),
            "ee.yaw": float(rpy[2]),
        }

    # ------------------------------------------------------------------
    # Helpers for scripts and rollout strategies
    # ------------------------------------------------------------------

    def go_home(self) -> None:
        """Move slowly to all joints at 0 degrees.

        If the move is interrupted (contact, lost feedback, Ctrl+C) the arm holds its
        pose, and no later call moves it again until the next ``connect()``.
        """
        # The cameras connect after the first homing, so is_connected is still False here.
        if self._sdk is None or not self._sdk.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._homing_stopped:
            raise RuntimeError("Piper homing was stopped earlier in this session: the arm holds its pose")
        try:
            self._sdk.go_home_smooth(speed_deg_s=self.config.home_speed_deg_s, stop_event=self.stop_event)
        except BaseException:
            self._homing_stopped = True
            raise

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_sdk(self) -> PiperFullSDK:
        if not self.is_connected or self._sdk is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._sdk

    def _pct_scale_limits_deg(self) -> tuple[list[float], list[float]]:
        """SDK-frame limits that define the pct scale (dataset convention)."""
        reference = self.config.pct_reference_limits_deg
        if reference is None:
            return self._require_sdk().joint_limits_deg
        if len(reference) != len(self.config.joint_names) or any(lo >= hi for lo, hi in reference):
            raise ValueError(
                "piper_full: pct_reference_limits_deg needs one (min, max) pair per joint, min < max"
            )
        return [float(lo) for lo, _ in reference], [float(hi) for _, hi in reference]

    def _log_joint_limits(self) -> None:
        """Report the firmware clamp next to the pct scale once per connection."""
        sdk_min, sdk_max = self._require_sdk().joint_limits_deg
        ref_min, ref_max = self._pct_scale_limits_deg()
        logger.info(
            "[PiperFull] joint limits deg: firmware clamp %s | pct scale %s",
            [(round(lo, 1), round(hi, 1)) for lo, hi in zip(sdk_min, sdk_max, strict=True)],
            [(round(lo, 1), round(hi, 1)) for lo, hi in zip(ref_min, ref_max, strict=True)],
        )

    def _oriented_joint_limits_deg(self) -> tuple[list[float], list[float]]:
        min_deg, max_deg = self._pct_scale_limits_deg()
        oriented_min: list[float] = []
        oriented_max: list[float] = []
        for i, sign in enumerate(self.config.joint_signs):
            if sign >= 0:
                oriented_min.append(min_deg[i])
                oriented_max.append(max_deg[i])
            else:
                oriented_min.append(-max_deg[i])
                oriented_max.append(-min_deg[i])
        return oriented_min, oriented_max

    @staticmethod
    def _deg_to_pct(deg: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        pct = (deg - lo) / (hi - lo) * 200.0 - 100.0
        return max(-100.0, min(100.0, pct))

    @staticmethod
    def _pct_to_deg(pct: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return lo
        return lo + (pct + 100.0) / 200.0 * (hi - lo)

    def _mm_to_pct(self, mm: float) -> float:
        lo, hi = self.config.gripper_min_mm, self.config.gripper_max_mm
        if hi <= lo:
            return 0.0
        pct = (mm - lo) / (hi - lo) * 100.0
        return max(0.0, min(100.0, pct))

    def _pct_to_mm(self, pct: float) -> float:
        lo, hi = self.config.gripper_min_mm, self.config.gripper_max_mm
        pct = max(0.0, min(100.0, pct))
        mm = lo + (hi - lo) * pct / 100.0
        gain = float(getattr(self.config, "gripper_action_gain", 1.0))
        if gain != 1.0:
            mm = min(mm * gain, float(self.config.gripper_action_max_mm))
        return mm

    def _apply_relative_cap(self, goal_deg: list[float]) -> list[float]:
        assert self._last_joint_deg is not None
        # Both goal_deg and _last_joint_deg are in the raw HW frame: the
        # magnitude cap is frame-invariant, so no sign flip is needed.
        goal_present = {
            name: (goal_deg[i], self._last_joint_deg[i]) for i, name in enumerate(self.config.joint_names)
        }
        safe = ensure_safe_goal_position(goal_present, self.config.max_relative_target)
        return [safe[name] for name in self.config.joint_names]
