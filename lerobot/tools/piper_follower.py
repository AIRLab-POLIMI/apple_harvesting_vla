#!/usr/bin/env python
"""Check whether the Piper is in leader mode and, on request, set it back to follower.

In leader mode (teaching input arm) the Piper ignores every command.

    python tools/piper_follower.py --check    # listen only: sends nothing
    python tools/piper_follower.py            # asks for confirmation, then sets follower mode

The Piper has no brakes. Support it before changing mode: it may need a power cycle, and
without power it falls. The command also resets the CAN ID offsets to zero.
"""

import argparse
import sys
import time

import can

CTRL_MODES = {
    0x00: "standby", 0x01: "CAN commands", 0x02: "teach", 0x03: "Ethernet",
    0x04: "Wi-Fi", 0x05: "remote control", 0x06: "LEADER", 0x07: "offline trajectory",
}  # fmt: skip
STATUS_ID = 0x2A1
JOINT_IDS = {0x2A5, 0x2A6, 0x2A7}


def listen(channel: str, duration_s: float = 1.0) -> tuple[set[int], int | None]:
    """Listen without sending: return the IDs seen and the last control mode."""
    ids, mode = set(), None
    with can.Bus(channel=channel, interface="socketcan") as bus:
        end = time.monotonic() + duration_s
        while (left := end - time.monotonic()) > 0:
            msg = bus.recv(timeout=left)
            if msg is None:
                continue
            ids.add(msg.arbitration_id)
            if msg.arbitration_id == STATUS_ID and len(msg.data):
                mode = msg.data[0]
    return ids, mode


def diagnose(ids: set[int], mode: int | None) -> tuple[str, str]:
    """(result, explanation); result is "ok", "leader", "other" or "silent"."""
    if not ids:
        return "silent", "No CAN traffic: is the arm on? Is the CAN interface up?"
    if mode == 0x06:
        return "leader", "The arm is in LEADER mode: it ignores commands."
    if mode is None or not ids >= JOINT_IDS:
        return "leader", "Normal feedback (0x2A1-0x2A8) is missing: likely LEADER mode or shifted IDs."
    if mode in (0x00, 0x01):
        return "ok", f"The arm sends normal feedback (control: {CTRL_MODES[mode]})."
    return "other", f"Mode {CTRL_MODES.get(mode, hex(mode))}: not leader, leave this mode first."


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--can", default="can0")
    parser.add_argument("--check", action="store_true", help="listen only, send nothing")
    args = parser.parse_args()

    def show() -> str:
        ids, mode = listen(args.can)
        result, text = diagnose(ids, mode)
        print(f"{text}\nIDs seen: {', '.join(hex(i) for i in sorted(ids)) or 'none'}")
        return result

    result = show()
    if args.check or result == "ok":
        return 0 if result == "ok" else 1
    if result != "leader":
        return 1

    print("\nClose every other program that uses the arm. SUPPORT THE ARM: it has no brakes.")
    if input("Type FOLLOWER to send the command (anything else cancels): ").strip() != "FOLLOWER":
        print("Cancelled: no command sent.")
        return 1
    # 0x470: 0xFC = follower (the arm that executes), then the three CAN ID offsets set to zero.
    # Same frame as piper_sdk MasterSlaveConfig(0xFC, 0, 0, 0).
    with can.Bus(channel=args.can, interface="socketcan") as bus:
        bus.send(can.Message(arbitration_id=0x470, data=[0xFC, 0, 0, 0, 0, 0, 0, 0], is_extended_id=False))
    time.sleep(1.0)
    print()
    if show() == "ok":
        print("Done. Before running a policy, try: python tools/piper_home.py --check")
        return 0
    print("Still not in follower mode. Keep it supported, power it off and on, and run --check again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
