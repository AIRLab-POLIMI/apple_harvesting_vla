"""Thin wrapper around ``piper_sdk`` for the ``piper_full`` robot.

Joints are in degrees and the gripper in millimetres; this class converts them to
the SDK units (0.001 degree and 0.001 mm per tick).

  * Position control: ``MotionCtrl_2(0x01, 0x01, speed, 0x00)``, sent once at
    connect and again only after the motor drivers have been re-enabled. Repeating
    it on every command overflows the CAN queue at 60 Hz.
  * Joint limits come from the firmware, with the URDF limits as a fallback.
  * The arm must be a follower. As a leader (teaching input arm) it ignores every
    command, so ``connect()`` refuses to start and the readers raise.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from typing import Any

logger = logging.getLogger(__name__)

try:
    from piper_sdk import C_PiperInterface_V2
except ImportError as exc:  # pragma: no cover
    C_PiperInterface_V2 = None  # type: ignore[assignment]
    _IMPORT_ERROR: ImportError | None = exc
else:
    _IMPORT_ERROR = None


# MotionCtrl_2 framing: ``is_mit_mode=0x00`` = position control.
_POSITION_MODE = 0x00

# ``ctrl_mode`` values reported in the 0x2A1 status frame.
_CTRL_STANDBY = 0x00
_CTRL_CAN = 0x01
_CTRL_MODES_IGNORING_CAN = {
    0x02: "teach mode",
    0x03: "Ethernet control",
    0x04: "Wi-Fi control",
    0x05: "remote control",
    0x06: "leader mode (teaching input arm)",
    0x07: "offline trajectory mode",
}
_ARM_EMERGENCY_STOP = 0x01

_FOLLOWER_HELP = (
    "In leader mode the arm ignores every command until it is set back to follower: "
    "support the arm, then run tools/piper_follower.py"
)


def describe_can_traffic(ids: set[int]) -> str:
    """Explain why the status and joint frames (0x2A1-0x2A8) are missing from the bus."""
    if not ids:
        return "no CAN traffic: is the arm on, and is the CAN interface up?"
    seen = ", ".join(hex(i) for i in sorted(ids))
    if ids & set(range(0x2A1, 0x2A9)):
        return f"feedback frames are present but incomplete or late (CAN IDs seen: {seen})"
    return (
        "the arm is on the bus but does not send its normal feedback, so it may be in leader mode. "
        f"{_FOLLOWER_HELP} (CAN IDs seen: {seen})"
    )


def require_finite(robot: str, action: dict[str, Any], keys: list[str]) -> None:
    """Raise before any command when an action value is NaN or infinite.

    Clamping would turn NaN into a joint limit, so the run stops instead; the caller's
    shutdown then homes slowly from the measured pose.
    """
    bad = {k: action[k] for k in keys if k in action and not math.isfinite(float(action[k]))}
    if bad:
        raise ValueError(f"{robot}: action values are not finite {bad}; no command was sent")


def can_ids_on_bus(channel: str, duration_s: float = 0.3) -> set[int]:
    """Listen on the CAN interface without sending anything; return the IDs received."""
    import can

    ids: set[int] = set()
    with can.Bus(channel=channel, interface="socketcan") as bus:
        deadline = time.monotonic() + duration_s
        while (left := deadline - time.monotonic()) > 0:
            msg = bus.recv(timeout=left)
            if msg is not None:
                ids.add(msg.arbitration_id)
    return ids


# CAN channels that already had a connect() in this process — in-process
# reconnect is unsupported (see PiperFullSDK.connect / disconnect).
_CONNECTED_CHANNELS: set[str] = set()

# Fallback joint limits in degrees if ``GetAllMotorAngleLimitMaxSpd`` fails.
# These match the Piper URDF lower/upper position limits.
_DEFAULT_JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-150.0, 150.0),  # joint_1
    (0.0, 180.0),  # joint_2
    (-170.0, 0.0),  # joint_3
    (-100.0, 100.0),  # joint_4
    (-70.0, 70.0),  # joint_5
    (-180.0, 180.0),  # joint_6
)


class PiperFullSDK:
    """Wraps :class:`piper_sdk.C_PiperInterface_V2`.

    Public methods:
      * ``connect()`` / ``disconnect(disable_motors=False)``
      * ``is_connected`` (property)
      * ``get_joint_angles_deg() -> list[float] | None``    (6 joints, deg)
      * ``get_gripper_width_mm() -> float | None``
      * ``get_gripper_force_n() -> float | None``           (low-level read; sign-flipped in robot)
      * ``get_motion_status() -> int | None``               (0 = idle)
      * ``get_end_pose() -> dict[str, float] | None``       (m + rad)
      * ``is_ok() -> bool``
      * ``set_joint_positions_deg(joints_deg, gripper_mm=..., gripper_force=...)``
      * ``go_home_smooth(speed_deg_s=15.0)``
      * ``joint_limits_deg`` (property: ``(min_list, max_list)``)
    """

    NUM_JOINTS = 6

    def __init__(
        self,
        *,
        can_channel: str = "can0",
        can_interface: str = "socketcan",
        can_bitrate: int = 1_000_000,
        firmware: str = "v188",
        speed_percent: int = 100,
        enable_timeout_s: float = 5.0,
    ) -> None:
        # piper_sdk takes only the channel: bitrate and interface are set on the CAN device.
        del can_interface, can_bitrate, firmware

        if C_PiperInterface_V2 is None:
            raise ImportError(
                "piper_sdk is not installed. Install via:\n    pip install piper_sdk"
            ) from _IMPORT_ERROR

        self._can_channel = can_channel
        self._speed_percent = int(max(1, min(100, speed_percent)))
        self._enable_timeout_s = float(enable_timeout_s)
        self._piper: C_PiperInterface_V2 | None = None
        self._connected = False
        self._last_enable_check_s = 0.0
        self._last_enable_status: list[bool] | None = None

        self._joint_limits_deg_min = [lo for lo, _ in _DEFAULT_JOINT_LIMITS_DEG]
        self._joint_limits_deg_max = [hi for _, hi in _DEFAULT_JOINT_LIMITS_DEG]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected:
            return

        # Reconnecting within the same process is NOT supported: disconnect()
        # deliberately does not call DisconnectPort() (gs_usb fights repeated
        # open/close cycles), so the previous interface's CAN reader threads
        # and socket stay alive.  A second C_PiperInterface_V2 on the same
        # channel would race them — fail loudly instead.
        if self._can_channel in _CONNECTED_CHANNELS:
            raise RuntimeError(
                f"PiperFullSDK: '{self._can_channel}' was already connected in this process; "
                "in-process reconnect is not supported (the previous CAN reader threads stay "
                "alive by design). Restart the process to reconnect."
            )
        _CONNECTED_CHANNELS.add(self._can_channel)

        self._piper = C_PiperInterface_V2(self._can_channel)
        self._piper.ConnectPort()
        time.sleep(0.1)

        self._check_ready()
        self._wait_for_enable()

        # Joint mode, position control. Sent once, not on every command.
        self._piper.MotionCtrl_2(0x01, 0x01, self._speed_percent, _POSITION_MODE)

        # Read joint limits from the SDK; fall back to defaults on failure.
        self._read_joint_limits_from_sdk()

        self._connected = True

    def disconnect(self, *, disable_motors: bool = False) -> None:
        """Disconnect from the arm.

        No motion command is sent: in position mode a ``JointCtrl(0,...,0)``
        is a *home target*, not a latch cleanup — the arm would physically
        move on shutdown.  The last commanded target simply stays latched.
        Motors stay energised — the teleop / next session can take over
        immediately without a re-enable. Pass ``disable_motors=True`` to
        actually drop power on the joints.
        """
        if not self._connected:
            return
        if disable_motors and self._piper is not None:
            try:
                time.sleep(0.1)
                self._piper.DisableArm(7, 1)
            except Exception:
                logger.debug("DisableArm raised during disconnect", exc_info=True)
        # DisconnectPort is not called: the gs_usb driver does not handle repeated
        # open/close cycles, so the CAN socket closes when the process exits.
        self._connected = False

    # ------------------------------------------------------------------
    # State readers (degrees / mm / N)
    # ------------------------------------------------------------------

    def get_joint_angles_deg(self) -> list[float] | None:
        if self._piper is None:
            return None
        try:
            msg = self._piper.GetArmJointMsgs()
        except Exception:
            return None
        if msg is None:
            return None
        js = msg.joint_state
        # joint_N is in milli-degrees in the SDK protocol.
        return [
            float(js.joint_1) / 1000.0,
            float(js.joint_2) / 1000.0,
            float(js.joint_3) / 1000.0,
            float(js.joint_4) / 1000.0,
            float(js.joint_5) / 1000.0,
            float(js.joint_6) / 1000.0,
        ]

    def joint_feedback_age_s(self) -> float | None:
        """Seconds since the latest joint feedback frame was received (CAN receive time)."""
        if self._piper is None:
            return None
        try:
            return time.time() - float(self._piper.GetArmJointMsgs().time_stamp)
        except Exception:
            return None

    def get_end_pose(self) -> dict[str, float] | None:
        """End pose in metres + radians, read directly from the SDK."""
        if self._piper is None:
            return None
        try:
            msg = self._piper.GetArmEndPoseMsgs()
        except Exception:
            return None
        if msg is None:
            return None
        ep = msg.end_pose
        import math

        return {
            "x": float(ep.X_axis) / 1_000_000.0,
            "y": float(ep.Y_axis) / 1_000_000.0,
            "z": float(ep.Z_axis) / 1_000_000.0,
            "rx": math.radians(float(ep.RX_axis) / 1000.0),
            "ry": math.radians(float(ep.RY_axis) / 1000.0),
            "rz": math.radians(float(ep.RZ_axis) / 1000.0),
        }

    def get_gripper_width_mm(self) -> float | None:
        if self._piper is None:
            return None
        try:
            msg = self._piper.GetArmGripperMsgs()
        except Exception:
            return None
        if msg is None:
            return None
        # ``grippers_angle`` SDK unit: 0.001 mm per tick (1 mm = 1000 ticks).
        return float(msg.gripper_state.grippers_angle) / 1000.0

    def get_gripper_force_n(self) -> float | None:
        """Raw gripper effort in N (milli-Newtons in SDK). Sign may be inverted
        depending on direction of motion; callers may want to negate it."""
        if self._piper is None:
            return None
        try:
            msg = self._piper.GetArmGripperMsgs()
        except Exception:
            return None
        if msg is None:
            return None
        try:
            return float(msg.gripper_state.grippers_effort) / 1000.0
        except AttributeError:
            return 0.0

    def get_motion_status(self) -> int | None:
        if self._piper is None:
            return None
        try:
            msg = self._piper.GetArmStatus()
        except Exception:
            return None
        if msg is None:
            return None
        return int(getattr(msg.arm_status, "motion_status", -1))

    def is_ok(self) -> bool:
        if self._piper is None or not self._connected:
            return False
        try:
            return self.get_joint_angles_deg() is not None
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Send commands
    # ------------------------------------------------------------------

    def set_joint_positions_deg(
        self,
        joints_deg: list[float],
        *,
        gripper_mm: float | None = None,
        gripper_force: float = 1.0,
    ) -> None:
        if self._piper is None:
            raise RuntimeError("PiperFullSDK.set_joint_positions_deg called before connect()")
        if len(joints_deg) != self.NUM_JOINTS:
            raise ValueError(f"Expected {self.NUM_JOINTS} joint commands, got {len(joints_deg)}")
        clamped = [
            max(self._joint_limits_deg_min[i], min(self._joint_limits_deg_max[i], float(joints_deg[i])))
            for i in range(self.NUM_JOINTS)
        ]
        j_mdeg = [int(round(d * 1000.0)) for d in clamped]

        self._ensure_enabled_for_command()

        # No MotionCtrl_2 here: one more frame per tick fills the CAN queue at 60 Hz
        # (ENOBUFS with txqueuelen=10).
        self._piper.JointCtrl(j_mdeg[0], j_mdeg[1], j_mdeg[2], j_mdeg[3], j_mdeg[4], j_mdeg[5])

        if gripper_mm is not None:
            # SDK gripper unit: 0.001 mm per tick (1 mm = 1000 ticks); force in mN.
            pos_sdk = int(round(float(gripper_mm) * 1000.0))
            force_sdk = int(round(float(gripper_force) * 1000.0))
            self._piper.GripperCtrl(pos_sdk, force_sdk, 0x01, 0)

    def go_home_smooth(
        self,
        *,
        speed_deg_s: float = 15.0,
        rate_hz: float = 50.0,
        lag_abort_deg: float = 15.0,
        settle_s: float = 3.0,
        tol_deg: float = 1.5,
        stop_event: Any = None,
    ) -> None:
        """Stream a minimum-jerk joint trajectory from the measured pose to all-zeros.

        Every tick commands a target close to the measured pose, so the move can stop anywhere:
        on Ctrl-C, on ``stop_event`` being set after the move started, on a tracking lag above
        ``lag_abort_deg`` (contact, blocked joint) or on stale feedback the measured pose
        becomes the target and the motors stay enabled. The arm has no brakes, so this never
        sends an emergency stop or disables the drivers. Raises after holding, so callers can
        report it.
        """
        if self._piper is None:
            raise RuntimeError("PiperFullSDK.go_home_smooth called before connect()")
        q0 = self._fresh_joint_angles_deg()
        span = max(abs(v) for v in q0)
        if span < tol_deg:
            return
        # 1.875 = peak of the minimum-jerk velocity profile relative to the mean.
        duration = max(2.0, 1.875 * span / max(float(speed_deg_s), 1.0))
        logger.info("[PiperFull] Homing from %s deg in %.1f s", [round(v, 1) for v in q0], duration)
        # A request made before the move started ends a run whose final homing must go on.
        watch_stop = stop_event is not None and not stop_event.is_set()
        start = next_tick = time.monotonic()
        try:
            while True:
                if watch_stop and stop_event.is_set():
                    raise RuntimeError("Piper homing: stop requested")
                tau = min((time.monotonic() - start) / duration, 1.0)
                s = tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)
                cmd = [v * (1.0 - s) for v in q0]
                self.set_joint_positions_deg(cmd)
                meas = self._fresh_joint_angles_deg()
                lag = max(abs(m - c) for m, c in zip(meas, cmd, strict=True))
                if lag > lag_abort_deg:
                    raise RuntimeError(f"Piper homing: a joint lags {lag:.1f} deg behind the command")
                if tau >= 1.0:
                    err = max(abs(m) for m in meas)
                    if err < tol_deg:
                        logger.info("[PiperFull] Home reached (max %.1f deg)", err)
                        return
                    if time.monotonic() - start > duration + settle_s:
                        raise RuntimeError(f"Piper homing: still {err:.1f} deg from home after settling")
                next_tick += 1.0 / rate_hz
                time.sleep(max(0.0, next_tick - time.monotonic()))
        except BaseException:
            self._hold_measured_pose()
            raise

    def _fresh_joint_angles_deg(self, max_age_s: float = 0.5) -> list[float]:
        self._raise_if_ignoring_commands()
        msg = self._piper.GetArmJointMsgs()
        # time_stamp is the CAN receive time (epoch seconds, python-can).
        if msg is None or time.time() - float(msg.time_stamp) > max_age_s:
            raise RuntimeError("Piper homing: joint feedback is stale")
        return self.get_joint_angles_deg()

    def _hold_measured_pose(self) -> None:
        """Make the measured pose the target: the arm stops where it is, motors stay on."""
        with contextlib.suppress(Exception):
            q = self.get_joint_angles_deg()
            if q is not None:
                self._piper.JointCtrl(*[int(round(d * 1000.0)) for d in q])
                logger.warning("[PiperFull] Holding the measured pose %s deg", [round(v, 1) for v in q])

    # ------------------------------------------------------------------
    # Limits / introspection
    # ------------------------------------------------------------------

    @property
    def joint_limits_deg(self) -> tuple[list[float], list[float]]:
        return list(self._joint_limits_deg_min), list(self._joint_limits_deg_max)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_ready(self, timeout_s: float = 1.0) -> None:
        """Refuse to start unless the arm reports fresh state and accepts CAN commands.

        Runs before any enable or motion command. It never tries to recover the arm:
        leaving an emergency stop or changing the leader/follower role can cut power
        to the joints, and the arm has no brakes.
        """
        started = time.time()
        deadline = time.monotonic() + timeout_s
        while True:
            status = self._piper.GetArmStatus()
            # time_stamp stays 0 until the first frame arrives.
            stamps = (status.time_stamp, self._piper.GetArmJointMsgs().time_stamp)
            if min(float(t) for t in stamps) > started - 0.5:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Piper on {self._can_channel}: {self._missing_feedback_reason()}. No motion command was sent."
                )
            time.sleep(0.01)

        arm_st = status.arm_status
        if int(arm_st.arm_status) == _ARM_EMERGENCY_STOP:
            raise RuntimeError(
                "Piper is in emergency stop. Resetting it cuts power and the arm falls: support it first. "
                "No motion command was sent."
            )
        self._raise_if_ignoring_commands()
        if int(arm_st.motion_status) != 0:
            raise RuntimeError(
                "Piper has not reached its last target: stop the program that is driving the arm, then retry. "
                "No motion command was sent."
            )

    def _missing_feedback_reason(self) -> str:
        try:
            return describe_can_traffic(can_ids_on_bus(self._can_channel))
        except Exception as e:
            return f"no joint feedback, and the CAN interface cannot be read ({e})"

    def _raise_if_ignoring_commands(self) -> None:
        """Raise when the controller reports a mode in which it ignores CAN commands."""
        mode = int(self._piper.GetArmStatus().arm_status.ctrl_mode)
        if mode in (_CTRL_STANDBY, _CTRL_CAN):
            return
        name = _CTRL_MODES_IGNORING_CAN.get(mode, f"unknown control mode {mode:#x}")
        hint = _FOLLOWER_HELP if mode == 0x06 else "Leave this mode, then retry"
        raise RuntimeError(f"Piper is in {name} and ignores commands. {hint}.")

    def check_responsive(self, max_age_s: float) -> None:
        """Raise when joint feedback is older than ``max_age_s`` or commands are being ignored.

        The SDK keeps returning the last joint values after the frames stop, so without
        this check a policy would keep running on a frozen pose.
        """
        self._raise_if_ignoring_commands()
        age = self.joint_feedback_age_s()
        if age is None or age > max_age_s:
            shown = "unknown" if age is None else f"{age:.1f} s old"
            raise RuntimeError(f"Piper joint feedback is {shown}: {self._missing_feedback_reason()}")

    def _wait_for_enable(self) -> None:
        """Enable the arm and wait until all joint drivers report enabled."""
        start = time.monotonic()
        while True:
            try:
                self._piper.EnableArm(7)
            except Exception:
                logger.debug("EnableArm failed", exc_info=True)

            enabled = self._read_enable_status()
            if enabled is not None and all(enabled):
                return

            if time.monotonic() - start > self._enable_timeout_s:
                raise TimeoutError(
                    f"Piper EnableArm timed out after {self._enable_timeout_s:.1f}s "
                    f"(last enable status: {enabled})"
                )
            time.sleep(0.05)

    def _read_enable_status(self) -> list[bool] | None:
        if self._piper is None:
            return None
        try:
            status = [bool(value) for value in self._piper.GetArmEnableStatus()]
        except Exception:
            return None
        if len(status) != self.NUM_JOINTS:
            return None
        self._last_enable_status = status
        self._last_enable_check_s = time.monotonic()
        return status

    def _ensure_enabled_for_command(self) -> None:
        # The SDK keeps streaming joint states while the drivers are disabled. The arm has
        # no brakes, so drivers that switched off during a run (protection, fault, power)
        # may have let it drop: enabling them again here would jump to the new target.
        # The drivers are enabled only in connect().
        now = time.monotonic()
        if (
            self._last_enable_status is not None
            and all(self._last_enable_status)
            and now - self._last_enable_check_s < 0.5
        ):
            return

        enabled = self._read_enable_status()
        if enabled is not None and all(enabled):
            return

        raise RuntimeError(
            f"Piper drivers are disabled (status {enabled}); no command was sent. "
            "Support the arm, find the cause, then start again."
        )

    def _read_joint_limits_from_sdk(self) -> None:
        """Pull per-joint limits from ``GetAllMotorAngleLimitMaxSpd``.

        SDK returns deci-degrees (×10°). Falls back to defaults on failure.
        """
        try:
            msg = self._piper.GetAllMotorAngleLimitMaxSpd()
            if msg is None:
                return
            motors = msg.all_motor_angle_limit_max_spd.motor
            # motor[0] is unused (index 1..6 are the joints).
            mins: list[float] = []
            maxs: list[float] = []
            for i in range(1, self.NUM_JOINTS + 1):
                lo = float(motors[i].min_angle_limit) / 10.0
                hi = float(motors[i].max_angle_limit) / 10.0
                # The SDK/firmware read is occasionally garbage (a stale or
                # misframed CAN response yields e.g. min=-179.2, max=-409.6 with
                # min>max). Keep the URDF default for any joint whose read is
                # implausible, else one bad frame inverts a QP range bound
                # (lo>hi) and every chunk-smoother solve fails.
                if not (lo < hi and -360.0 <= lo <= 360.0 and -360.0 <= hi <= 360.0):
                    logger.warning(
                        "piper_full: implausible SDK joint-limit read for joint %d "
                        "(min=%.1f, max=%.1f deg); using default %s.",
                        i,
                        lo,
                        hi,
                        _DEFAULT_JOINT_LIMITS_DEG[i - 1],
                    )
                    lo, hi = _DEFAULT_JOINT_LIMITS_DEG[i - 1]
                mins.append(lo)
                maxs.append(hi)
            self._joint_limits_deg_min = mins
            self._joint_limits_deg_max = maxs
        except Exception:
            logger.debug("Could not read joint limits from SDK; using URDF defaults", exc_info=True)

    # Used by external scripts that want a raw handle to the underlying SDK.
    @property
    def inner(self) -> Any:
        return self._piper
