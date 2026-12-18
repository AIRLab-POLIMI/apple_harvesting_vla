#!/usr/bin/env python
"""Recalibrate ONE motor of the 7-DOF SO-101 leader (for example the gripper after a replacement).

Usage (whole arm connected, IDs 1-7 present):
    python tools/leader7_calibrate_motor.py --motor gripper

The other motors are not touched: only the entry of the chosen motor changes in the calibration
file (a .bak_<date_time> copy is saved first). Same procedure as `lerobot-teleoperate` → 'c',
limited to one motor.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode
from lerobot.teleoperators.so101_leader_7dof import SO101Leader7Dof, SO101Leader7DofConfig


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--teleop-id", default="leader_7dof")
    p.add_argument("--motor", default="gripper")
    args = p.parse_args()

    leader = SO101Leader7Dof(SO101Leader7DofConfig(port=args.port, id=args.teleop_id))
    fpath = Path(leader.calibration_fpath)
    if not fpath.is_file():
        print(f"STOP: missing file {fpath}")
        return 1
    if args.motor not in leader.bus.motors:
        print(f"STOP: unknown motor '{args.motor}'; valid: {list(leader.bus.motors)}")
        return 1

    bus = leader.bus
    leader._connect_bus()  # checks that IDs 1-7 are all present (a firmware mismatch is only a warning)
    try:
        m = args.motor
        bus.disable_torque(m)
        bus.write("Operating_Mode", m, OperatingMode.POSITION.value)

        input(f"Move '{m}' to the middle of its range and press ENTER...")
        offset = bus.set_half_turn_homings(m)[m]

        print(f"Move '{m}' from one end to the other (full range). ENTER to finish...")
        mins, maxes = bus.record_ranges_of_motion(m)

        cal = MotorCalibration(
            id=bus.motors[m].id,
            drive_mode=0,
            homing_offset=int(offset),
            range_min=int(mins[m]),
            range_max=int(maxes[m]),
        )
        bus.write_calibration({m: cal}, cache=False)

        data = json.loads(fpath.read_text())
        print(f"Old: {data.get(m)}")
        print(f"New: {asdict(cal)}")
        backup = fpath.with_name(f"{fpath.name}.bak_{datetime.now():%Y%m%d_%H%M%S}")
        shutil.copy2(fpath, backup)
        data[m] = asdict(cal)
        fpath.write_text(json.dumps(data, indent=4) + "\n")
        print(f"Saved {fpath} (previous copy: {backup})")
        return 0
    finally:
        bus.disconnect()


if __name__ == "__main__":
    sys.exit(main())
