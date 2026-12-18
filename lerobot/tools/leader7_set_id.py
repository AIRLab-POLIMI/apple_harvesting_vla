#!/usr/bin/env python
"""Give the right ID to ONE new Feetech motor of the 7-DOF SO-101 leader.

Usage (new motor connected ALONE to the board, arm unplugged):
    python tools/leader7_set_id.py --id 7

Safety: it scans every baud rate and goes on only if a single motor answers, model STS3215
(777). If it finds more than one it stops without writing anything: with the arm plugged in
it would also rename joint_1.
At the end the motor is left at 1 000 000 baud, like the rest of the leader.
"""

import argparse
import sys

import scservo_sdk as scs

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

STS3215 = 777


def scan(bus: FeetechMotorsBus) -> dict[int, dict[int, int]]:
    found = {}
    for baud in bus.available_baudrates:
        bus.set_baudrate(baud)
        ids_models = bus.broadcast_ping()
        if ids_models:
            found[baud] = ids_models
    return found


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--id", type=int, required=True, help="ID to assign (gripper = 7)")
    args = p.parse_args()

    bus = FeetechMotorsBus(args.port, {"new": Motor(args.id, "sts3215", MotorNormMode.RANGE_0_100)})
    bus._connect(handshake=False)
    try:
        found = scan(bus)
        print(f"Motors found (baud: {{id: model}}): {found}")
        motors = [(b, i, m) for b, d in found.items() for i, m in d.items()]
        if len(motors) != 1:
            print(
                f"STOP: expected 1 motor, found {len(motors)}. Connect ONLY the new motor to the board "
                "(unplug the cable to the arm) and try again. Nothing was written."
            )
            return 1
        baud, old_id, model = motors[0]
        if model != STS3215:
            print(f"STOP: model {model}, expected {STS3215} (STS3215). Nothing was written.")
            return 1

        # Second check: single ping on the low IDs. Two motors with the same ID give a corrupted
        # packet instead of a timeout (the case of a new motor at ID 1 next to joint_1).
        bus.set_baudrate(baud)
        others = {}
        for i in range(21):
            _, comm, _ = bus.packet_handler.ping(bus.port_handler, i)
            if comm != scs.COMM_RX_TIMEOUT and not (i == old_id and comm == scs.COMM_SUCCESS):
                others[i] = bus.packet_handler.getTxRxResult(comm)
        if others:
            print(f"STOP: unexpected answers on other IDs or a collision: {others}. Nothing was written.")
            return 1

        print(f"Single motor: ID {old_id} at {baud} baud -> ID {args.id} at {bus.default_baudrate} baud")
        bus.setup_motor("new", initial_baudrate=baud, initial_id=old_id)

        bus.set_baudrate(bus.default_baudrate)
        check = bus.broadcast_ping()
        print(f"Check at {bus.default_baudrate} baud: {check}")
        if check != {args.id: STS3215}:
            print("WARNING: the check does not match, inspect the motor before plugging the arm back in.")
            return 1
        print("OK. Now plug the motor back into the arm and the board as before.")
        return 0
    finally:
        bus.port_handler.closePort()


if __name__ == "__main__":
    sys.exit(main())
