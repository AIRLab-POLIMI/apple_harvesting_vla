"""Helpers for the training notebook in this folder, around `lerobot-train` (LeRobot 0.7.0): following a run, the
wrist floor of a dataset's normalization statistics, and converting real-robot data for co-training with simulator
data.

Run the dataset steps on a local copy before pushing it to the Hub, with the floor last, because LeRobot's merge
recomputes the statistics:

    python -B train_tools.py floor <dataset>                            # j4/j6 std = max(measured, PAPER_FLOOR)
    python -B train_tools.py floor <dataset> --state 0 0 --action 0 0   # no floor: the measured std
    python -B train_tools.py robot-to-sim <robot dataset> <new folder>  # the simulator's camera names and gripper units

Co-training with real-robot data: run robot-to-sim; then `lerobot-edit-dataset` removes the columns that only one side
has (`remove_feature`: the robot's camera3, the simulator's target_idx and apple_bbox_ego) and re-encodes the robot's
h264 videos to the simulator's AV1 (`reencode_videos`, whose defaults match the simulator; the merge refuses mixed
codecs); `merge` joins the datasets, listing the robot's folder K times to weight it K times; apply the floor last.

The notebook loads this file from a Drive folder and stops unless it is the copy from the notebook's own commit (the
notebook holds its sha256): copy it again from `notebooks/` of that commit.
"""
import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

STATE, ACTION = "observation.state", "action"
WRIST = (3, 5)      # indices of j4 and j6 in state and action
# Default floor: the std of j4 and j6 in the normalizer of the paper's main policy.
PAPER_FLOOR = {STATE: (3.550900936126709, 1.9212987422943115), ACTION: (3.5169875621795654, 1.9333068132400513)}

GRIPPER = 6                                     # index of gripper.pos in state and action
GRIPPER_OPEN = {"sim": 70.0, "robot": 100.0}    # gripper.pos at full opening, 35 mm per finger in both
ROBOT_TO_SIM_CAMERAS = {"observation.images.camera1": "observation.images.ego",       # the wrist
                        "observation.images.camera2": "observation.images.front"}

TRAINER = b"lerobot-train"                              # command the notebook launches
TRAINING_BAR = re.compile(r"Training:.*?(\d+)/(\d+) \[")    # lerobot-train's tqdm progress bar
METRICS = re.compile(r"\bloss:(\S+) .*\bstep_s:(\S+)")       # lerobot-train's log line every log_freq steps
ERROR = re.compile(r"Traceback|Error|Killed|out of memory")
ROME = ZoneInfo("Europe/Rome")


def write_json(path: Path, value):
    """Write via a temporary file and a rename, so that hard links to the old file keep the old content."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=4))
    os.replace(tmp, path)


# --- Wrist floor ----------------------------------------------------------------------------------------------------

def floored(measured: dict, floor: dict) -> dict:
    """Copy of the statistics with the std of j4 and j6 raised to each feature's floor: std = max(measured, floor)."""
    stats = copy.deepcopy(measured)
    for feature, lows in floor.items():
        for i, low in zip(WRIST, lows):
            stats[feature]["std"][i] = max(measured[feature]["std"][i], low)
    return stats


def wrist_table(measured: dict, floor: dict, used: dict) -> str:
    rows = [f"{'':18} {'':3} {'measured':>9} {'floor':>7} {'used':>7}"]
    for feature, lows in floor.items():
        for i, low in zip(WRIST, lows):
            rows.append(f"{feature:18} j{i + 1}  {measured[feature]['std'][i]:9.4f} {low:7.4f} {used[feature]['std'][i]:7.4f}")
    return "\n".join(rows)


def without_wrist_std(stats: dict) -> dict:
    stats = copy.deepcopy(stats)
    for feature in (STATE, ACTION):
        for i in WRIST:
            stats[feature]["std"][i] = None
    return stats


def apply_floor(root, floor: dict) -> str:
    """Write the floored statistics to <root>/meta/stats.json, keeping the measured ones in stats_original.json.

    Each call starts from stats_original.json, so calling it again with another floor replaces the previous one.
    Returns the wrist table."""
    meta = Path(root, "meta")
    features = json.loads((meta / "info.json").read_text())["features"]
    for feature in (STATE, ACTION):
        names = [features[feature]["names"][i] for i in WRIST]
        assert names == [f"joint_{i + 1}.pos" for i in WRIST], f"{feature}: j4 and j6 are not at {WRIST}: {names}"
    stats_path, original_path = meta / "stats.json", meta / "stats_original.json"
    if not original_path.exists():
        shutil.copyfile(stats_path, original_path)
    measured, current = (json.loads(p.read_text()) for p in (original_path, stats_path))
    assert without_wrist_std(current) == without_wrist_std(measured), (
        f"{stats_path} differs from {original_path.name} beyond the wrist std: the dataset was rebuilt after a floor")
    used = floored(measured, floor)
    write_json(stats_path, used)
    return wrist_table(measured, floor, used)


def check_floor(stats: dict, original: dict | None, floor: dict):
    """Assert that the j4 and j6 std in a dataset's statistics equal max(measured, floor), with the measured values
    from stats_original.json, or from stats.json itself if there is none; print the wrist table. `apply_floor` checks
    that the other statistics are the measured ones when it writes them."""
    measured = stats if original is None else original
    print(wrist_table(measured, floor, stats))
    wanted = floored(measured, floor)
    for feature in floor:
        for i in WRIST:
            assert math.isclose(stats[feature]["std"][i], wanted[feature]["std"][i], rel_tol=1e-6), (
                f"{feature} j{i + 1}: the dataset's std is not max(measured, floor); floor it with "
                f"`train_tools.py floor` and this floor before pushing it")


# --- Real-robot data for co-training ----------------------------------------------------------------------------------

def gripper_scale(src: str, dst: str) -> float:
    """Factor converting gripper.pos from the units of `src` to those of `dst` ("sim" or "robot")."""
    return GRIPPER_OPEN[dst] / GRIPPER_OPEN[src]


def scaled_element(column: pa.ChunkedArray, index: int, factor: float) -> pa.Array:
    """Copy of a column of vectors with element `index` multiplied by `factor`, in the column's arrow type."""
    array = column.combine_chunks()
    assert array.null_count == 0, "a vector column with missing rows"
    rows = np.array(array.flatten(), dtype=np.float64).reshape(len(array), -1)         # (rows, length), a copy
    rows[:, index] *= factor
    values = pa.array(rows.ravel().astype(array.type.value_type.to_pandas_dtype()))
    if pa.types.is_fixed_size_list(array.type):
        return pa.FixedSizeListArray.from_arrays(values, type=array.type)
    offsets = pa.array(np.arange(0, rows.size + 1, rows.shape[1], dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, values, type=array.type)


def rewrite_parquet(path: Path, change):
    """Replace a parquet file with `change(table)` via a temporary file, keeping the schema metadata."""
    table = pq.read_table(path)
    new = change(table).replace_schema_metadata(table.schema.metadata)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(new, tmp)
    os.replace(tmp, path)


def scale_gripper(root: Path, factor: float):
    """Multiply gripper.pos in state and action by `factor`, in the frames, episode statistics and stats.json."""
    meta = root / "meta"
    features = json.loads((meta / "info.json").read_text())["features"]
    assert all(features[f]["names"][GRIPPER] == "gripper.pos" for f in (STATE, ACTION)), "gripper.pos is not at 6"
    for path in sorted((root / "data").rglob("*.parquet")):
        rewrite_parquet(path, lambda t: t.set_column(t.schema.get_field_index(STATE), STATE,
                                                     scaled_element(t[STATE], GRIPPER, factor))
                        .set_column(t.schema.get_field_index(ACTION), ACTION, scaled_element(t[ACTION], GRIPPER, factor)))

    def episode_stats(table):
        for name in table.column_names:
            feature, _, key = name.removeprefix("stats/").rpartition("/")
            if name.startswith("stats/") and feature in (STATE, ACTION) and key != "count":
                table = table.set_column(table.schema.get_field_index(name), name,
                                         scaled_element(table[name], GRIPPER, factor))
        return table
    for path in sorted((meta / "episodes").rglob("*.parquet")):
        rewrite_parquet(path, episode_stats)
    stats = json.loads((meta / "stats.json").read_text())
    for feature in (STATE, ACTION):
        for key, values in stats[feature].items():
            if key != "count":
                values[GRIPPER] *= factor
    write_json(meta / "stats.json", stats)


def rename_videos(root: Path, names: dict[str, str]):
    """Rename video features {old: new} in info.json, stats.json, the episode columns and the video folders."""
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    assert all(info["features"][old]["dtype"] == "video" for old in names), f"not all of {list(names)} are videos"
    info["features"] = {names.get(k, k): v for k, v in info["features"].items()}
    write_json(meta / "info.json", info)
    stats = json.loads((meta / "stats.json").read_text())
    write_json(meta / "stats.json", {names.get(k, k): v for k, v in stats.items()})

    def renamed(column: str) -> str:       # videos/<key>/file_index, stats/<key>/mean, ...
        kind, sep, rest = column.partition("/")
        key, _, field = rest.rpartition("/")
        return f"{kind}/{names[key]}/{field}" if sep and key in names else column
    for path in sorted((meta / "episodes").rglob("*.parquet")):
        rewrite_parquet(path, lambda t: t.rename_columns([renamed(c) for c in t.column_names]))
    for old, new in names.items():
        (root / "videos" / old).rename(root / "videos" / new)


def robot_to_sim(src, dst):
    """Copy a real-robot dataset to `dst` with the simulator's camera names and gripper units (the module docstring
    lists the other co-training steps). gripper.tau keeps the robot's units."""
    src, dst = Path(src), Path(dst)
    assert not dst.exists(), f"{dst} already exists"
    shutil.copytree(src, dst)
    rename_videos(dst, ROBOT_TO_SIM_CAMERAS)
    scale_gripper(dst, gripper_scale("robot", "sim"))


# --- Following a run --------------------------------------------------------------------------------------------------

def running(pid_file) -> bool:
    """Whether the training whose PID the notebook wrote to `pid_file` is alive: a process with that PID running
    TRAINER (a PID can be reused by another process)."""
    path = Path(pid_file)
    cmdline = Path("/proc", path.read_text().strip(), "cmdline") if path.exists() else None
    return bool(cmdline and cmdline.exists() and TRAINER in cmdline.read_bytes())


def progress(log: str, steps: int) -> dict:
    """Parse the last session of the log: step, loss, seconds per step, errors, and whether training ended."""
    session = log.rsplit("=== session", 1)[-1]
    lines = [line for line in re.split(r"[\r\n]+", session) if line.strip()]
    bars = [m for m in map(TRAINING_BAR.search, lines) if m]
    metrics = [m for m in map(METRICS.search, lines) if m]
    # after a resume the bar counts from 0 to the steps left
    step = steps - int(bars[-1][2]) + int(bars[-1][1]) if bars else None
    return {"step": step, "loss": float(metrics[-1][1]) if metrics else None,
            "step_s": float(metrics[-1][2]) if metrics else None, "ended": "End of training" in session,
            "errors": [line.strip()[:160] for line in lines if ERROR.search(line)][-3:], "tail": lines[-15:]}


def checkpoints(out) -> list[str]:
    folder = Path(out, "checkpoints")
    return sorted(p.name for p in folder.glob("[0-9]*") if (p / "pretrained_model/model.safetensors").exists())


def machine() -> str:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    use, used, total = (float(x) for x in gpu.split(","))
    memory = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    ram_total, ram_free = (int(memory[k].split()[0]) / 2**20 for k in ("MemTotal", "MemAvailable"))
    return f"GPU {use:.0f} % {used / 1024:.0f}/{total / 1024:.0f} GB | RAM {ram_total - ram_free:.0f}/{ram_total:.0f} GB"


def report(p: dict, saved: list[str], alive: bool, steps: int, now: datetime) -> str:
    done = p["ended"] or f"{steps:06d}" in saved
    lines = [f"{now:%d/%m %H:%M}  {'running' if alive else 'finished' if done else 'STOPPED before the end'}"]
    if p["step"] is not None and p["step_s"]:
        end = now + timedelta(seconds=(steps - p["step"]) * p["step_s"])
        lines[0] += (f"  step {p['step']}/{steps} ({p['step'] / steps:.0%})  loss {p['loss']:.3f}  "
                     f"{1 / p['step_s']:.2f} steps/s  end ~{end:%d/%m %H:%M}")
    lines.append("checkpoints: " + (" ".join(saved) or "none"))
    lines.append("errors in the log: " + ("; ".join(p["errors"]) or "none"))
    if not alive:
        lines += ["", "last lines of the log:", *p["tail"]]
    return "\n".join(lines)


def follow(log, pid_file, out, steps: int, every_min: int = 5):
    """Print a status screen every `every_min` minutes; return when lerobot-train has stopped. Stopping this cell
    does not stop the run."""
    from IPython.display import clear_output        # only in a notebook
    while True:
        alive = running(pid_file)
        screen = report(progress(Path(log).read_text(errors="replace"), steps), checkpoints(out), alive, steps,
                        datetime.now(ROME))
        clear_output(wait=True)
        print(screen, machine(), sep="\n")
        if not alive:
            return
        time.sleep(60 * every_min)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    floor = commands.add_parser("floor", help="write the wrist floor into <dataset>/meta/stats.json")
    floor.add_argument("dataset")
    floor.add_argument("--state", nargs=2, type=float, default=PAPER_FLOOR[STATE], metavar=("J4", "J6"))
    floor.add_argument("--action", nargs=2, type=float, default=PAPER_FLOOR[ACTION], metavar=("J4", "J6"))
    convert = commands.add_parser("robot-to-sim", help="copy a robot dataset so it merges with simulator datasets")
    convert.add_argument("robot")
    convert.add_argument("out")
    args = parser.parse_args()
    if args.command == "floor":
        print(apply_floor(args.dataset, {STATE: tuple(args.state), ACTION: tuple(args.action)}))
    else:
        robot_to_sim(args.robot, args.out)
        print(f"{args.out}: cameras {ROBOT_TO_SIM_CAMERAS}, gripper.pos x {gripper_scale('robot', 'sim'):.4f}")


if __name__ == "__main__":
    main()
