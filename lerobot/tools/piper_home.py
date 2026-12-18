#!/usr/bin/env python
"""Move the Piper slowly to home (all joints at 0°), after a confirmation.

It uses only piper_sdk, so it runs in any environment that has it. The CAN interface must
already be up (see "CAN interface" in README.md).

    python tools/piper_home.py --check        # read only: status, pose, rates. Does not enable or move
    python tools/piper_home.py                # shows the plan, asks for ENTER, brings all joints to 0
    python tools/piper_home.py --joints 2,3   # only these joints; the others stay where they are
    python tools/piper_home.py --speed 10     # slower (peak speed in °/s, default 15)

Sequence: read the measured pose → send it as the target, so enabling the motors makes no
jump → enable → smooth 50 Hz trajectory to 0 → stay enabled at home.
The move stops (the arm holds its current position) on Ctrl+C, if a joint lags more than 15°
behind the command (contact, blocked joint), if a driver gets disabled, or if the controller
reports an error.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from piper_sdk import C_PiperInterface_V2

NUM_JOINTS = 6
RATE_HZ = 50.0
HOME_TOL_DEG = 1.5
LAG_ABORT_DEG = 15.0
SETTLE_S = 3.0
ENABLE_TIMEOUT_S = 5.0
FRESH_TIMEOUT_S = 3.0
# Firmware speed cap (% of the maximum, ~180 °/s): above the planned trajectory, it limits the
# damage if a far target were sent by mistake.
FIRMWARE_SPEED_PCT = 30
# Joint limits of the training data (= SDK defaults). Used only for warnings.
JOINT_LIMITS_DEG = [
    (-150.0, 150.0),
    (0.0, 180.0),
    (-170.0, 0.0),
    (-100.0, 100.0),
    (-70.0, 70.0),
    (-180.0, 180.0),
]

CTRL_MODES = {0x00: "standby", 0x01: "CAN commands", 0x02: "TEACH", 0x06: "LEADER"}
ARM_STATUS = {
    0x00: "normal",
    0x01: "EMERGENCY STOP",
    0x02: "no solution",
    0x03: "singularity",
    0x04: "target beyond the limits",
    0x05: "joint communication error",
    0x06: "joint brake not released",
    0x07: "COLLISION",
    0x08: "too fast in teach mode",
    0x09: "abnormal joint state",
    0x0A: "other error",
    0x0B: "teach recording",
    0x0C: "teach execution",
    0x0D: "teach paused",
    0x0E: "controller over-temperature",
    0x0F: "braking resistor over-temperature",
}
# The arm never moves in these states, not even with --force.
BLOCKING_STATUS = {0x01, 0x05, 0x06, 0x07, 0x09, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F}
OTHER_CONTROLLERS = r"lerobot[-_](teleoperate|rollout|record)|piper_dry_run"


class AbortError(Exception):
    """The move must stop: the arm holds where it is."""


class Arm:
    def __init__(self, can: str):
        # No SDK clamp: the targets always lie between the measured pose and 0.
        self.p = C_PiperInterface_V2(can, start_sdk_joint_limit=False, start_sdk_gripper_limit=False)
        self.p.ConnectPort()

    def wait_fresh(self) -> None:
        """Wait for a new frame from the joints, gripper, status and drivers."""
        t0 = time.time()
        while time.time() - t0 < FRESH_TIMEOUT_S:
            msgs = (
                self.p.GetArmJointMsgs(),
                self.p.GetArmGripperMsgs(),
                self.p.GetArmStatus(),
                self.p.GetArmLowSpdInfoMsgs(),
            )
            if all(m.time_stamp > t0 for m in msgs):
                return
            time.sleep(0.01)
        raise SystemExit(
            f"No fresh data from the arm in {FRESH_TIMEOUT_S:.0f} s: is it on? Is the CAN interface up "
            "(bash can_activate.sh can0 1000000)? If so, it may be in leader mode: "
            "python tools/piper_follower.py --check"
        )

    def joints(self) -> list[float]:
        js = self.p.GetArmJointMsgs().joint_state
        return [getattr(js, f"joint_{i + 1}") / 1000.0 for i in range(NUM_JOINTS)]

    def gripper_mm(self) -> float:
        return self.p.GetArmGripperMsgs().gripper_state.grippers_angle / 1000.0

    def status(self) -> tuple[int, int, int]:
        s = self.p.GetArmStatus().arm_status
        return int(s.ctrl_mode), int(s.arm_status), int(s.motion_status)

    def enabled(self) -> list[bool]:
        return [bool(v) for v in self.p.GetArmEnableStatus()]

    def rates_hz(self) -> dict[str, float]:
        return {
            "joints": float(self.p.GetArmJointMsgs().Hz),
            "status": float(self.p.GetArmStatus().Hz),
            "driver (low_spd)": float(self.p.GetArmLowSpdInfoMsgs().Hz),
        }

    def send(self, joints_deg: list[float], gripper_mm: float | None = None) -> None:
        self.p.JointCtrl(*[int(round(v * 1000.0)) for v in joints_deg])
        if gripper_mm is not None:
            self.p.GripperCtrl(int(round(gripper_mm * 1000.0)), 1000, 0x01, 0)

    def hold_here(self) -> list[float]:
        """Target = measured pose: the arm stops where it is and stays enabled."""
        q = self.joints()
        for _ in range(3):
            self.send(q)
            time.sleep(0.02)
        return q


def min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


def fmt(values: list[float]) -> str:
    return "[" + ", ".join(f"{v:7.1f}" for v in values) + "]"


def other_controllers() -> list[str]:
    out = subprocess.run(["pgrep", "-af", OTHER_CONTROLLERS], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if "piper_home" not in line]


def report(arm: Arm, can: str) -> tuple[list[float], float, tuple[int, int, int], list[bool]]:
    time.sleep(1.0)  # the SDK rates settle after ~1 s
    q, g, st, en, hz = arm.joints(), arm.gripper_mm(), arm.status(), arm.enabled(), arm.rates_hz()
    ctrl, arm_st, motion = st
    print(f"\nPiper on {can}")
    print(
        f"  control: {CTRL_MODES.get(ctrl, hex(ctrl))} | status: {ARM_STATUS.get(arm_st, hex(arm_st))} | "
        f"motion: {'still' if motion == 0 else 'target not reached'}"
    )
    print(f"  drivers enabled: {en}")
    rates = " · ".join(f"{k} {v:.0f} Hz" for k, v in hz.items())
    print(f"  rates: {rates}")
    if hz["driver (low_spd)"] < 4.0:
        print("  ⚠️  drivers below 4 Hz: piper_full may time out while enabling them")
    print(f"  {'joint':<9}{'now (°)':>9}   limits")
    for i, v in enumerate(q):
        lo, hi = JOINT_LIMITS_DEG[i]
        flag = "  ← OUTSIDE the limits" if not lo - 0.5 <= v <= hi + 0.5 else ""
        print(f"  joint_{i + 1:<3}{v:>9.1f}   [{lo:.0f}, {hi:.0f}]{flag}")
    print(f"  gripper  {g:>9.1f} mm")
    return q, g, st, en


def check_can_start(st: tuple[int, int, int], en: list[bool], force: bool) -> None:
    ctrl, arm_st, motion = st
    if arm_st == 0x01:
        raise SystemExit(
            "\nThe arm is in EMERGENCY STOP. Clearing it needs a reset which, according to the SDK,\n"
            "CUTS POWER AND THE ARM FALLS: support it with your hand (or rest it on something) first, then\n"
            "  python $(python -c 'import piper_sdk,os;print(os.path.dirname(piper_sdk.__file__))')"
            "/demo/V2/piper_ctrl_reset.py\n"
            "and run this script again."
        )
    if ctrl == 0x02:
        raise SystemExit("\nThe arm is in TEACH mode (teach button): leave the mode and try again.")
    if ctrl not in (0x00, 0x01):
        raise SystemExit(
            f"\nControl mode: {CTRL_MODES.get(ctrl, hex(ctrl))}. The arm ignores commands.\n"
            "If it is in LEADER mode: support it and use tools/piper_follower.py"
        )
    if arm_st in BLOCKING_STATUS:
        raise SystemExit(f"\nController status: {ARM_STATUS.get(arm_st, hex(arm_st))}. Not moving the arm.")
    if arm_st != 0x00 and not force:
        raise SystemExit(
            f"\nController status: {ARM_STATUS.get(arm_st, hex(arm_st))}. "
            "If you know why and want to go on anyway: --force."
        )
    if all(en) and motion != 0:
        raise SystemExit(
            "\nThe motors are enabled and the arm is tracking a target: is another program "
            "driving it? Close it and try again."
        )


def enable_holding(arm: Arm) -> list[float]:
    """Target = measured pose, then enable: no jump toward an old target."""
    arm.p.MotionCtrl_2(0x01, 0x01, FIRMWARE_SPEED_PCT, 0x00)
    hold, g = arm.joints(), arm.gripper_mm()
    deadline = time.monotonic() + ENABLE_TIMEOUT_S
    while not all(arm.enabled()):
        if time.monotonic() > deadline:
            raise AbortError(
                f"the drivers do not enable within {ENABLE_TIMEOUT_S:.0f} s (status: {arm.enabled()})"
            )
        arm.send(hold, g)
        arm.p.EnableArm(7)
        time.sleep(0.05)
    # Send the mode again after enabling, as piper_full does.
    arm.p.MotionCtrl_2(0x01, 0x01, FIRMWARE_SPEED_PCT, 0x00)
    return arm.hold_here()


def go_home(arm: Arm, selected: set[int], speed: float, gripper_target: float | None) -> list[float]:
    q0, g0 = arm.joints(), arm.gripper_mm()
    goal = [0.0 if i in selected else q0[i] for i in range(NUM_JOINTS)]
    span = max(abs(goal[i] - q0[i]) for i in range(NUM_JOINTS))
    duration = max(2.0, 1.875 * span / speed)  # 1.875 = peak of the minimum-jerk speed
    g_goal = g0 if gripper_target is None else gripper_target

    t_start = next_tick = time.monotonic()
    last_print = -1.0
    while True:
        t = time.monotonic() - t_start
        s = min_jerk(t / duration)
        cmd = [q0[i] + (goal[i] - q0[i]) * s for i in range(NUM_JOINTS)]
        arm.send(cmd, None if gripper_target is None else g0 + (g_goal - g0) * s)

        meas = arm.joints()
        _, arm_st, _ = arm.status()
        if arm_st in BLOCKING_STATUS or arm_st == 0x04:
            raise AbortError(f"the controller reports: {ARM_STATUS.get(arm_st, hex(arm_st))}")
        if not all(arm.enabled()):
            raise AbortError(f"a driver got disabled: {arm.enabled()}")
        lag = [abs(meas[i] - cmd[i]) for i in range(NUM_JOINTS)]
        if max(lag) > LAG_ABORT_DEG:
            worst = max(range(NUM_JOINTS), key=lambda i: lag[i])
            raise AbortError(
                f"joint_{worst + 1} is {lag[worst]:.1f}° behind the command (contact or blocked joint?)"
            )

        err = max(abs(meas[i] - goal[i]) for i in range(NUM_JOINTS))
        if t - last_print >= 0.5:
            print(
                f"  {min(t, duration):5.1f}/{duration:.1f} s  measured {fmt(meas)}  max error {err:5.1f}°",
                flush=True,
            )
            last_print = t
        if t >= duration and err < HOME_TOL_DEG:
            return meas
        if t >= duration + SETTLE_S:
            print(f"  ⚠️  after {SETTLE_S:.0f} s of settling the error is still {err:.1f}°")
            return meas

        next_tick += 1.0 / RATE_HZ
        time.sleep(max(0.0, next_tick - time.monotonic()))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--can", default="can0")
    parser.add_argument("--check", action="store_true", help="read only: does not enable or move")
    parser.add_argument("--joints", default="1,2,3,4,5,6", help="joints to bring to 0, e.g. 2,3")
    parser.add_argument("--speed", type=float, default=15.0, help="peak speed in °/s (2-40)")
    parser.add_argument(
        "--gripper_mm", type=float, default=None, help="gripper opening 0-70 mm (default: leave it)"
    )
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    parser.add_argument("--force", action="store_true", help="go on with non-blocking controller states")
    args = parser.parse_args()

    selected = {int(j) - 1 for j in args.joints.split(",") if j.strip()}
    if not selected or not selected <= set(range(NUM_JOINTS)):
        parser.error("--joints: numbers from 1 to 6 separated by commas")
    if not 2.0 <= args.speed <= 40.0:
        parser.error("--speed between 2 and 40 °/s")
    if args.gripper_mm is not None and not 0.0 <= args.gripper_mm <= 70.0:
        parser.error("--gripper_mm between 0 and 70")

    if not args.check and (others := other_controllers()):
        print("Another program is driving the arm, close it first:\n  " + "\n  ".join(others))
        return 2

    arm = Arm(args.can)
    arm.wait_fresh()
    q, g, st, en = report(arm, args.can)
    if args.check:
        print("\n--check: no command sent.")
        return 0
    check_can_start(st, en, args.force)

    goal = [0.0 if i in selected else q[i] for i in range(NUM_JOINTS)]
    deltas = [goal[i] - q[i] for i in range(NUM_JOINTS)]
    gripper_moves = args.gripper_mm is not None and abs(args.gripper_mm - g) > 1.0
    if max(abs(d) for d in deltas) < HOME_TOL_DEG and not gripper_moves:
        print("\nAlready at home: nothing to do.")
        return 0

    duration = max(2.0, 1.875 * max(abs(d) for d in deltas) / args.speed)
    print(
        f"\nPlan: joints {sorted(j + 1 for j in selected)} → 0°, peak {args.speed:.0f} °/s, ~{duration:.1f} s"
    )
    print(f"  from   {fmt(q)}\n  to     {fmt(goal)}\n  delta  {fmt(deltas)}")
    if args.gripper_mm is not None:
        print(f"  gripper {g:.1f} → {args.gripper_mm:.1f} mm")
    if not args.yes:
        try:
            input(
                "\nFree space around the arm? Hand on the physical stop. ENTER to start, Ctrl+C to cancel: "
            )
        except KeyboardInterrupt:
            print("\nCancelled: no command sent.")
            return 1

    try:
        enable_holding(arm)
        print("Motors enabled, arm still. Starting.")
        final = go_home(arm, selected, args.speed, args.gripper_mm)
    except (KeyboardInterrupt, AbortError) as e:
        q = arm.hold_here()
        why = "Ctrl+C" if isinstance(e, KeyboardInterrupt) else f"STOPPED: {e}"
        en = arm.enabled()
        if all(en):
            print(f"\n{why}.\nThe arm holds the position {fmt(q)} with the motors enabled.")
        else:
            print(f"\n{why}.\nTarget = current pose {fmt(q)}, but not all drivers are enabled ({en}).")
        return 1

    print(f"\nAt home: {fmt(final)}. Motors enabled: the arm stays here.")
    print("You can now start teleoperation or a rollout (they hold this pose at start-up).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
