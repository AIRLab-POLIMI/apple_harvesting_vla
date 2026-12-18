"""Demonstration recording: the episodes of N environments written as one LeRobot dataset.

The dataset is written by a separate process (`record_worker.py`) under the Python of the LeRobot environment, in the
format used to train the policies.
"""
import json
from pathlib import Path

import torch

from harvest.record_worker import shards_of
from harvest.worker import Worker

WORKER = Path(__file__).with_name("record_worker.py")
JOINT_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]
ROBOT = "piper_full"        # robot type in the datasets


def features(cameras: dict[str, tuple[int, int]], extras: dict[str, tuple] | None = None,
             flags: tuple[str, ...] = ()) -> dict:
    """Dataset columns: the commanded normalized joints (`action`), the observed ones with the gripper force
    (`observation.state`, see `policy_io.joint_state`), one video per camera {name: (height, width)}, `extras`
    {name: (length,)} as float32, and one bool per name in `flags` (`intervention` is LeRobot's correction flag)."""
    # LeRobot 0.7.0 cannot merge the per-environment datasets when a column has two dimensions
    assert all(len(shape) == 1 for shape in (extras or {}).values()), f"extras must be vectors, got {extras}"
    numbers = lambda shape, names=None: {"dtype": "float32", "shape": list(shape), "names": names}
    return {"observation.state": numbers((8,), JOINT_NAMES + ["gripper.tau"]), "action": numbers((7,), JOINT_NAMES),
            **{f"observation.images.{name}": {"dtype": "video", "shape": [*hw, 3], "names": ["height", "width", "channels"]}
               for name, hw in cameras.items()},
            **{name: numbers(shape) for name, shape in (extras or {}).items()},
            **{name: {"dtype": "bool", "shape": [1], "names": None} for name in flags}}


class Recorder:
    def __init__(self, out, python: str, columns: dict, num_envs: int, fps: int = 30):
        """Create a dataset in folder `out`, written under `python`, the interpreter of the LeRobot environment;
        neither `out` nor its shards may exist. `columns` as returned by `features`."""
        assert not Path(out).exists(), f"{out} already exists: a recording starts a new dataset"
        shards = shards_of(Path(out))
        assert not shards.exists(), f"{shards} already exists: the shards of a dataset that was not joined"
        self.columns = columns
        self._worker = Worker(python, WORKER, str(out), json.dumps(columns), str(fps), str(num_envs), ROBOT)
        self._worker.ask()

    def add(self, env_ids: list[int], tasks: list[str], **frame: torch.Tensor):
        """Add one frame for each of these environments: every column (E, ...), videos as (E, H, W, 3) uint8."""
        assert frame.keys() == self.columns.keys(), f"a frame has the columns {sorted(self.columns)}, got {sorted(frame)}"
        arrays = {name: value.cpu().numpy() for name, value in frame.items()}
        self._worker.tell({"cmd": "frames", "envs": env_ids, "tasks": tasks}, arrays)

    def save(self, env_ids: list[int]):
        """Save the current episodes of these environments to the dataset."""
        self._worker.ask({"cmd": "save", "envs": env_ids})

    def discard(self, env_ids: list[int]):
        """Discard the current episodes of these environments."""
        self._worker.ask({"cmd": "discard", "envs": env_ids})

    def close(self) -> dict:
        """Finalize the dataset; returns its episode and frame counts. No time limit: the shards are merged, checked
        and deleted before the answer, however long that takes."""
        return self._worker.close(answer_s=None)
