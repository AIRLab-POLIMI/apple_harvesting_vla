#!/usr/bin/env python3
"""Summarize visual action signal in a cuRobo auto-collected dataset.

Reports action variation, relative-action variation, contact tau and bounding-box
coverage with the same metrics for every dataset size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd


DEFAULT_FRAMES = (0, 1, 2, 3, 4, 5, 8, 10, 12, 15, 20, 30)
EXPECTED_TASK = "Pick the red apples one by one and place them into the green basket"


def _as_matrix(values: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for v in values], axis=0)


def _bbox_rows(values: np.ndarray) -> np.ndarray | None:
    rows = []
    for value in values:
        arr = np.asarray(value)
        if arr.dtype == object:
            arr = np.stack([np.asarray(row, dtype=np.float32) for row in arr], axis=0)
        else:
            arr = arr.astype(np.float32, copy=False)
        try:
            rows.append(arr.reshape(-1, 5))
        except ValueError:
            return None
    return np.stack(rows, axis=0) if rows else None


def _load_data(root: Path, need_bbox: bool) -> pd.DataFrame:
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root / 'data'}")

    columns = ["episode_index", "frame_index", "observation.state", "action"]
    if need_bbox:
        columns.append("apple_bbox")

    frames = []
    for file_path in files:
        try:
            frames.append(pd.read_parquet(file_path, columns=columns))
        except Exception:
            if not need_bbox:
                raise
            # A file without apple_bbox: the dataset has none, so every following file is
            # read without that column too ("bbox: not present" in the report).
            columns = columns[:-1]
            frames.append(pd.read_parquet(file_path, columns=columns))
            need_bbox = False
    return pd.concat(frames, ignore_index=True)


def _print_frame_table(df: pd.DataFrame, frames: tuple[int, ...]) -> None:
    print("frame,n,action_std_mean,rel_std_mean,state_std_mean,uniq_action_r3,uniq_rel_r3")
    for frame_idx in frames:
        rows = df[df["frame_index"] == frame_idx]
        if rows.empty:
            continue
        action = _as_matrix(rows["action"].to_numpy())[:, :6]
        state = _as_matrix(rows["observation.state"].to_numpy())[:, :6]
        rel = action - state
        # state_std_mean is the across-episode state spread at this frame.
        print(
            f"{frame_idx},{len(rows)},"
            f"{float(action.std(axis=0).mean()):.6f},"
            f"{float(rel.std(axis=0).mean()):.6f},"
            f"{float(state.std(axis=0).mean()):.6f},"
            f"{len(np.unique(np.round(action, 3), axis=0))},"
            f"{len(np.unique(np.round(rel, 3), axis=0))}"
        )


def _print_thresholds(df: pd.DataFrame) -> None:
    summary = []
    for frame_idx, rows in df.groupby("frame_index", sort=True):
        if len(rows) < 10:
            continue
        action = _as_matrix(rows["action"].to_numpy())[:, :6]
        state = _as_matrix(rows["observation.state"].to_numpy())[:, :6]
        rel = action - state
        summary.append((int(frame_idx), float(action.std(axis=0).mean()), float(rel.std(axis=0).mean())))

    print("\nfirst frame crossing rel_std thresholds")
    for threshold in (0.001, 0.01, 0.03, 0.05, 0.10, 0.25, 0.50):
        hit = next((row for row in summary if row[2] > threshold), None)
        print(f"rel_std>{threshold:g}: {hit}")


def _print_tau(df: pd.DataFrame) -> None:
    state = _as_matrix(df["observation.state"].to_numpy())
    if state.shape[1] < 8:
        return
    tau = state[:, 7]
    per_episode = (
        pd.DataFrame({"episode_index": df["episode_index"].to_numpy(), "tau": tau})
        .groupby("episode_index")["tau"]
        .max()
        .to_numpy()
    )
    print(
        "\ntau "
        f"global=[{float(tau.min()):.4f},{float(tau.max()):.4f}] "
        f"per_ep_max min/mean/max="
        f"{float(per_episode.min()):.4f}/{float(per_episode.mean()):.4f}/{float(per_episode.max()):.4f} "
        f"episodes>=1.20={int((per_episode >= 1.20).sum())}/{len(per_episode)}"
    )


def _validate_gripper_action_semantics(df: pd.DataFrame) -> list[str]:
    state = _as_matrix(df["observation.state"].to_numpy())
    action = _as_matrix(df["action"].to_numpy())
    ep = df["episode_index"].to_numpy()
    frame = df["frame_index"].to_numpy()
    # Adjacency is judged on row order, not on a sort: this assumes _load_data's
    # concatenation already leaves rows in (episode_index, frame_index) order, which
    # holds for the standard LeRobot chunk layout but is not verified here. A dataset
    # whose files interleave episodes out of order would silently under- or
    # over-count "consecutive" pairs instead of raising.
    valid = (ep[:-1] == ep[1:]) & (frame[1:] == frame[:-1] + 1)
    if not np.any(valid):
        return ["no contiguous within-episode transitions"]

    action_t = action[:-1, 6][valid]
    next_state = state[1:, 6][valid]
    delta = np.abs(action_t - next_state)
    exact_ratio = float(np.mean(delta <= 1e-7))
    print(
        "\ngripper action semantics "
        f"|action[t]-state[t+1]| mean/p99/max="
        f"{float(delta.mean()):.6f}/{float(np.quantile(delta, 0.99)):.6f}/"
        f"{float(delta.max()):.6f} exact_ratio={exact_ratio:.6f}"
    )

    problems = []
    if exact_ratio > 0.999:
        problems.append(
            "gripper action is the realized next state, not the commanded target"
        )
    if not np.isfinite(action[:, 6]).all():
        problems.append("gripper action contains non-finite values")
    if float(action[:, 6].min()) < -1e-4 or float(action[:, 6].max()) > 100.0001:
        problems.append(
            f"gripper action outside [0,100]: "
            f"[{float(action[:, 6].min())}, {float(action[:, 6].max())}]"
        )
    return problems


def _validate_dataset_integrity(root: Path, df: pd.DataFrame) -> list[str]:
    problems = []
    state = _as_matrix(df["observation.state"].to_numpy())
    action = _as_matrix(df["action"].to_numpy())
    if state.shape[1] not in (8, 14):
        problems.append(f"unexpected observation.state width {state.shape[1]}; expected 8 or 14")
    if action.shape[1] != 7:
        problems.append(f"unexpected action width {action.shape[1]}; expected 7")
    if not np.isfinite(state).all():
        problems.append("observation.state contains non-finite values")
    if not np.isfinite(action).all():
        problems.append("action contains non-finite values")

    for episode_index, rows in df.groupby("episode_index", sort=True):
        frames = np.sort(rows["frame_index"].to_numpy(dtype=np.int64))
        if not np.array_equal(frames, np.arange(len(frames), dtype=np.int64)):
            problems.append(f"episode {episode_index} has non-contiguous frame_index values")

    if state.shape[1] >= 8:
        tau = state[:, 7]
        if float(tau.min()) < -1e-4 or float(tau.max()) > 1.2501:
            problems.append(f"tau outside [0,1.25]: [{float(tau.min())}, {float(tau.max())}]")
        tau_max = (
            pd.DataFrame({"episode_index": df["episode_index"].to_numpy(), "tau": tau})
            .groupby("episode_index")["tau"]
            .max()
        )
        weak = tau_max[tau_max < 0.9].index.astype(int).tolist()
        if weak:
            problems.append(f"episodes never reaching verified contact tau>=0.9: {weak[:20]}")

    info_path = root / "meta" / "info.json"
    info = {}
    if not info_path.exists():
        problems.append("missing meta/info.json")
    else:
        info = json.loads(info_path.read_text())
        if int(info.get("total_frames", -1)) != len(df):
            problems.append(
                f"meta total_frames={info.get('total_frames')} does not match parquet rows={len(df)}"
            )
        episode_count = int(df["episode_index"].nunique())
        if int(info.get("total_episodes", -1)) != episode_count:
            problems.append(
                f"meta total_episodes={info.get('total_episodes')} does not match parquet={episode_count}"
            )
        if int(info.get("fps", -1)) != 30:
            problems.append(f"dataset fps={info.get('fps')}; expected 30")

    ffprobe = shutil.which("ffprobe")
    video_features = [
        key for key, spec in info.get("features", {}).items()
        if isinstance(spec, dict) and spec.get("dtype") == "video"
    ]
    if ffprobe is None:
        print("\nvideo frame check: skipped (ffprobe not found)")
    else:
        video_counts = {}
        for feature in video_features:
            files = sorted((root / "videos" / feature).glob("chunk-*/*.mp4"))
            if not files:
                problems.append(f"missing videos for {feature}")
                continue
            total = 0
            for file_path in files:
                try:
                    result = subprocess.run(
                        [
                            ffprobe, "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_frames",
                            "-of", "default=noprint_wrappers=1:nokey=1", str(file_path),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.CalledProcessError as exc:
                    problems.append(f"ffprobe failed for {file_path}: {exc.stderr.strip()}")
                    continue
                try:
                    total += int(result.stdout.strip())
                except ValueError:
                    problems.append(f"could not read video frame count from {file_path}")
            video_counts[feature] = total
            if total != len(df):
                problems.append(f"{feature} has {total} video frames; expected {len(df)}")
        print(f"\nvideo frames={video_counts}")
    return problems


def _validate_task(root: Path) -> list[str]:
    task_path = root / "meta" / "tasks.parquet"
    if not task_path.exists():
        return ["missing meta/tasks.parquet"]
    tasks = pd.read_parquet(task_path)
    if "task" in tasks.columns:
        task_values = tasks["task"].astype(str).tolist()
    elif not isinstance(tasks.index, pd.RangeIndex):
        # LeRobot v3 stores the task string as the parquet dataframe index.
        task_values = tasks.index.astype(str).tolist()
    else:
        task_values = []
    print(f"\ntasks={task_values}")
    if task_values != [EXPECTED_TASK]:
        return [f"unexpected task strings: {task_values}; expected {EXPECTED_TASK!r}"]
    return []


def _print_smoothness(df: pd.DataFrame) -> None:
    rows = []
    joint_names = [f"j{i}" for i in range(1, 7)]
    for ep, ep_df in df.groupby("episode_index", sort=True):
        ep_df = ep_df.sort_values("frame_index")
        action = _as_matrix(ep_df["action"].to_numpy())[:, :6]
        state = _as_matrix(ep_df["observation.state"].to_numpy())[:, :6]
        if len(action) < 2:
            continue
        da = np.abs(np.diff(action, axis=0))
        ds = np.abs(np.diff(state, axis=0))
        worst_flat = int(np.argmax(da))
        worst_t, worst_j = np.unravel_index(worst_flat, da.shape)
        rows.append(
            {
                "episode": int(ep),
                "n": int(len(action)),
                "action_max": float(da.max()),
                "action_p99": float(np.quantile(da, 0.99)),
                "state_max": float(ds.max()),
                "worst_frame": int(ep_df["frame_index"].iloc[worst_t + 1]),
                "worst_joint": joint_names[worst_j],
            }
        )

    print("\nsmoothness action Δ per frame (leader units, arm joints only)")
    if not rows:
        print("no episodes with >=2 frames")
        return
    action_max = np.asarray([r["action_max"] for r in rows], dtype=np.float64)
    action_p99 = np.asarray([r["action_p99"] for r in rows], dtype=np.float64)
    state_max = np.asarray([r["state_max"] for r in rows], dtype=np.float64)
    worst = max(rows, key=lambda r: r["action_max"])
    print(
        f"episodes={len(rows)} "
        f"action_max min/mean/max={action_max.min():.4f}/{action_max.mean():.4f}/{action_max.max():.4f} "
        f"action_p99 mean/max={action_p99.mean():.4f}/{action_p99.max():.4f} "
        f"state_max mean/max={state_max.mean():.4f}/{state_max.max():.4f}"
    )
    print(
        "worst "
        f"ep={worst['episode']} frame={worst['worst_frame']} joint={worst['worst_joint']} "
        f"action_max={worst['action_max']:.4f} state_max={worst['state_max']:.4f}"
    )


def _print_bbox(df: pd.DataFrame) -> None:
    if "apple_bbox" not in df.columns:
        print("\nbbox: not present")
        return
    rows = df[df["frame_index"] == 0]
    if rows.empty:
        print("\nbbox: no frame 0 rows")
        return
    bbox = _bbox_rows(rows["apple_bbox"].to_numpy())
    if bbox is None:
        print("\nbbox: present but could not coerce to (*,5)")
        return
    flat = bbox.reshape(len(bbox), -1)
    print(
        "\nbbox frame0 "
        f"shape={bbox.shape} "
        f"visible_mean={np.round(bbox[:, :, 0].mean(axis=0), 3).tolist()} "
        f"xy_std_mean={float(bbox[:, :, 1:5].reshape(len(bbox), -1).std(axis=0).mean()):.4f} "
        f"unique_r3={len(np.unique(np.round(flat, 3), axis=0))}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--frames", type=int, nargs="*", default=list(DEFAULT_FRAMES))
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    df = _load_data(args.dataset_root, need_bbox=True)
    print(
        f"dataset={args.dataset_root} rows={len(df)} "
        f"episodes={df['episode_index'].nunique()} files="
        f"{len(sorted((args.dataset_root / 'data').glob('chunk-*/*.parquet')))}"
    )
    _print_frame_table(df, tuple(args.frames))
    _print_thresholds(df)
    _print_smoothness(df)
    _print_tau(df)
    _print_bbox(df)
    problems = []
    problems.extend(_validate_dataset_integrity(args.dataset_root, df))
    problems.extend(_validate_gripper_action_semantics(df))
    problems.extend(_validate_task(args.dataset_root))
    if problems:
        print("\nVALIDATION FAILED")
        for problem in problems:
            print(f"- {problem}")
        if args.strict:
            return 1
    else:
        print("\nVALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
