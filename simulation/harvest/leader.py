"""Leader arm for teleoperation, read by a separate process (`leader_worker.py`) under the Python of the LeRobot
environment. Each read returns the seven joints, normalized as in datasets and policies (`harvest.joints`)."""
from pathlib import Path

import torch

from harvest.worker import Worker

WORKER = Path(__file__).with_name("leader_worker.py")


class Leader:
    def __init__(self, python: str, source: str, *arguments: str):
        """`source` is `so101`, with the serial port and the calibration file of the real leader, or `replay`, with a
        dataset folder and an episode index, whose actions are returned as leader reads."""
        self._worker = Worker(python, WORKER, source, *arguments)
        self._worker.ask()

    def read(self) -> torch.Tensor | None:
        """Current leader joints (7,); None after a replay has returned its last row."""
        answer, got = self._worker.ask({"cmd": "read"})
        return None if answer["done"] else torch.from_numpy(got["leader"].copy())

    def close(self):
        self._worker.close()
