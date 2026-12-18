"""Leader arm process: reads the seven-motor SO-101 leader, or replays the actions of a dataset episode as leader
reads (a fake leader for testing the teleoperation).

It runs under the Python of the LeRobot environment (see `harvest.worker`). Reading the real leader also needs
LeRobot's motor extra there (`pip install "lerobot[feetech]==0.7.0"`, which installs rustypot), and the calibration
file written for it by `lerobot-calibrate` of the robot's LeRobot fork.
"""
import json
from pathlib import Path

import numpy as np

from harvest.worker import receive, run, send

MOTORS = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]      # ids 1-7 of so101_leader_7dof, in dataset order


def so101(port: str, calibration: str):
    """Read function of the real leader (7,): the arm in [-100, 100] across each calibrated joint range and the gripper
    in [0, 100], normalized by LeRobot as in so101_leader_7dof of the fork. The only code that touches the hardware."""
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

    saved = json.loads(Path(calibration).read_text())
    motors = {name: Motor(k + 1, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.RANGE_M100_100)
              for k, name in enumerate(MOTORS)}
    bus = SerialMotorsBus(port=port, motors=motors,
                          calibration={name: MotorCalibration(**saved[name]) for name in MOTORS})
    bus.connect()
    assert bus.is_calibrated, f"the motors on {port} do not hold the calibration of {calibration}: run lerobot-calibrate"
    bus.disable_torque()        # the operator moves it

    def read():
        position = bus.sync_read("Present_Position")
        return np.array([position[name] for name in MOTORS], dtype=np.float32)
    return read


def replay(dataset: str, episode: str):
    """Read function returning the `action` rows of episode `episode` of the LeRobot dataset in folder `dataset`, one
    per read, then None."""
    import pyarrow.parquet as pq

    rows = pq.read_table(Path(dataset) / "data", columns=["episode_index", "frame_index", "action"]).to_pandas()
    rows = rows[rows.episode_index == int(episode)].sort_values("frame_index")
    assert len(rows), f"{dataset} has no episode {episode}"
    actions = iter(np.stack(rows.action.to_list()).astype(np.float32))
    return lambda: next(actions, None)


def serve(sock, source: str, *arguments: str):
    read = {"so101": so101, "replay": replay}[source](*arguments)
    send(sock, {"ok": True})
    while True:
        header, _ = receive(sock)
        if header["cmd"] == "close":
            return send(sock, {"ok": True})
        assert header["cmd"] == "read", f"unknown request {header['cmd']!r}"
        value = read()
        send(sock, {"ok": True, "done": value is None}, {} if value is None else {"leader": value})


if __name__ == "__main__":
    run(serve)
