#!/usr/bin/env python
"""Make one joint of the 7-DOF leader move 1:1 in degrees with the Piper, keeping its current zero.

Teleoperation does not work in degrees: the leader maps its calibrated range to -100..100 % and
the Piper spreads the % over its own limits (`pct_reference_limits_deg` of `piper_full`). If the
two ranges differ, 1° on the leader is not 1° on the Piper (j4: leader 332°, Piper 200° → 0.6).

The script shrinks or widens the calibrated range of the leader to the Piper's, centred on the
point that reads 0 % now. Past the limits the leader value is clipped: the Piper stays at the
limit. Datasets and policies do not change (the % always refer to the Piper limits).

    python tools/leader7_scale_joint.py --joint joint_4            # compute only
    python tools/leader7_scale_joint.py --joint joint_4 --write    # JSON + motor
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from lerobot.robots.piper_full.config_piper_full import PiperFullConfig
from lerobot.teleoperators.so101_leader_7dof import SO101Leader7Dof, SO101Leader7DofConfig

TICKS_PER_DEG = 4096 / 360


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--joint", required=True, help="joint_1 .. joint_6")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--teleop-id", default="leader_7dof")
    p.add_argument("--write", action="store_true", help="update the JSON (with a .bak copy) and the motor")
    args = p.parse_args()

    limits = PiperFullConfig.__dataclass_fields__["pct_reference_limits_deg"].default_factory()
    names = [f"joint_{i + 1}" for i in range(len(limits))]
    if args.joint not in names:
        print(f"STOP: invalid joint '{args.joint}'; valid: {names}")
        return 1
    lo, hi = limits[names.index(args.joint)]

    leader = SO101Leader7Dof(SO101Leader7DofConfig(port=args.port, id=args.teleop_id))
    fpath = Path(leader.calibration_fpath)
    data = json.loads(fpath.read_text())
    c = data[args.joint]
    center = (c["range_min"] + c["range_max"]) / 2
    half = (hi - lo) / 2 * TICKS_PER_DEG
    new_min, new_max = round(center - half), round(center + half)
    if new_min < 0 or new_max > 4095:
        print(f"STOP: the new range {new_min}..{new_max} leaves 0..4095 (zero too far off centre).")
        return 1

    old_deg = (c["range_max"] - c["range_min"]) / TICKS_PER_DEG
    print(f"{args.joint}: Piper {lo:+.0f}..{hi:+.0f}° ({hi - lo:.0f}°)")
    print(
        f"  now: {c['range_min']}..{c['range_max']} ({old_deg:.0f}° leader → {(hi - lo) / old_deg:.2f}° Piper per degree)"
    )
    print(
        f"  new: {new_min}..{new_max} ({(new_max - new_min) / TICKS_PER_DEG:.0f}° leader → 1:1), zero unchanged at {center:.1f}"
    )
    if not args.write:
        print("Compute only. Add --write to apply.")
        return 0

    leader._connect_bus()
    try:
        bus = leader.bus
        before = bus.read("Present_Position", args.joint)  # % with the calibration in the file
        c["range_min"], c["range_max"] = new_min, new_max
        backup = fpath.with_name(f"{fpath.name}.bak_{datetime.now():%Y%m%d_%H%M%S}")
        shutil.copy2(fpath, backup)
        fpath.write_text(json.dumps(data, indent=4) + "\n")
        bus.disable_torque(args.joint)
        bus.write("Min_Position_Limit", args.joint, new_min)
        bus.write("Max_Position_Limit", args.joint, new_max)
        bus.calibration[args.joint].range_min = new_min
        bus.calibration[args.joint].range_max = new_max
        after = bus.read("Present_Position", args.joint)
        read_back = (
            bus.read("Min_Position_Limit", args.joint, normalize=False),
            bus.read("Max_Position_Limit", args.joint, normalize=False),
        )
        print(f"Saved {fpath} (copy: {backup}); in the motor: {read_back[0]}..{read_back[1]}")
        print(f"Same leader pose: {before:+.1f} % before → {after:+.1f} % after")
        return 0
    finally:
        leader.bus.disconnect()


if __name__ == "__main__":
    sys.exit(main())
