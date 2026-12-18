#!/usr/bin/env python3
"""Render presentation MP4s from a local LeRobot v3.0 dataset's episode videos.

Decodes the dataset's per-camera MP4s with ffmpeg, optionally overlays a
per-frame reward + cumulative return bar, optionally inserts title cards
between episodes and an outcome banner (SUCCESS / TIMEOUT / DROP FAILURE) on
each episode's terminal frame when the dataset carries those flag columns.
Selected episodes are concatenated into a single MP4, or written as one MP4
per episode with --per_episode.

No sim / Isaac required: this is a pure ffmpeg + OpenCV post-processing tool.

Usage:
    # All episodes, front camera, one MP4
    python scripts/rendering/render_episode_video.py \
        --dataset_dir datasets/my_dataset \
        --camera front --output my_dataset_front.mp4

    # Episodes 0, 3 and 7..9 with reward overlay, one file per episode
    python scripts/rendering/render_episode_video.py \
        --dataset_dir datasets/my_dataset \
        --episodes 0,3,7-9 --overlay reward --per_episode --output out_dir
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# ffmpeg plumbing
# ---------------------------------------------------------------------------
def require_ffmpeg() -> None:
    """Stop with instructions when the ffmpeg CLI is missing.

    ffmpeg and ffprobe are system binaries, not Python packages: the env setup
    scripts build conda/pip environments and deliberately do not install system
    packages, and this tool needs no Isaac at all -- so the dependency is
    checked here, where the failure can name what is missing, instead of
    surfacing as a FileNotFoundError from the first subprocess call.
    """
    missing = [exe for exe in ("ffmpeg", "ffprobe") if shutil.which(exe) is None]
    if not missing:
        return
    print(f"[ERROR] not found on PATH: {', '.join(missing)}. This tool decodes and "
          "probes the dataset's MP4s with the ffmpeg command-line binaries.")
    print("        Install them, e.g.:")
    print("          sudo apt-get install ffmpeg          # Debian / Ubuntu")
    print("          conda install -c conda-forge ffmpeg  # inside the conda env")
    print("        (both binaries ship in the same package).")
    sys.exit(2)


def open_ffmpeg_reader(video_path: Path, w: int, h: int) -> subprocess.Popen:
    """Spawn ffmpeg to decode a video (AV1 included) and pipe BGR24 frames to stdout."""
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        "-i", str(video_path),
        "-an",
        "-vsync", "0",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 * w * h * 3)


def read_frame(proc: subprocess.Popen, w: int, h: int) -> np.ndarray | None:
    """Read one BGR frame from the ffmpeg pipe; None at end of stream."""
    n = w * h * 3
    buf = proc.stdout.read(n)
    if len(buf) < n:
        return None
    return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()


def close_ffmpeg_reader(proc: subprocess.Popen | None) -> None:
    """Close the pipe and reap the ffmpeg process."""
    if proc is None:
        return
    if proc.stdout:
        proc.stdout.close()
    proc.wait(timeout=10)


def probe_video(video_path: Path) -> tuple[int, int, float, int]:
    """Return (width, height, fps, n_frames) using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-of", "csv=p=0",
        str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    parts = out.split(",")
    w = int(parts[0])
    h = int(parts[1])
    num, den = parts[2].split("/")
    fps = float(num) / float(den) if float(den) > 0 else 60.0
    nb = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else -1
    return w, h, fps, nb


# ---------------------------------------------------------------------------
# Dataset access
# ---------------------------------------------------------------------------
def _scalar(cell) -> float:
    """Extract a float from a parquet cell that may be a length-1 array."""
    if hasattr(cell, "__len__") and not isinstance(cell, str):
        return float(cell[0])
    return float(cell)


def load_episodes_index(dataset_root: Path) -> pd.DataFrame:
    """Load and concatenate the meta/episodes parquet shards."""
    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No meta/episodes parquet under {dataset_root}")
    df = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    return df.sort_values("episode_index").reset_index(drop=True)


def load_data_frames(dataset_root: Path) -> pd.DataFrame:
    """Load and concatenate every data parquet shard in global frame order.

    `dataset_from_index` in the episodes index addresses rows of this
    concatenation, so the shards must be in global order; when the global
    `index` column is present we sort by it to be safe.
    """
    data_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet under {dataset_root}")
    df = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True)
    if "index" in df.columns:
        df["_index_scalar"] = df["index"].map(_scalar)
        df = df.sort_values("_index_scalar").drop(columns=["_index_scalar"])
        df = df.reset_index(drop=True)
    return df


def detect_camera(dataset_root: Path, requested: str | None) -> str:
    """Resolve the camera video key.

    Accepts a short name ('front'), a full key ('observation.images.front'),
    or None to auto-detect when the dataset has exactly one camera.
    """
    video_root = dataset_root / "videos"
    available = sorted(
        p.name for p in video_root.iterdir()
        if p.is_dir() and p.name.startswith("observation.images.")
    ) if video_root.is_dir() else []
    if not available:
        raise FileNotFoundError(f"No videos/observation.images.* dirs under {dataset_root}")
    if requested:
        full = requested if requested.startswith("observation.images.") \
            else f"observation.images.{requested}"
        if full not in available:
            names = ", ".join(a.removeprefix("observation.images.") for a in available)
            raise SystemExit(f"Camera {requested!r} not found. Available: {names}")
        return full
    if len(available) == 1:
        return available[0]
    names = ", ".join(a.removeprefix("observation.images.") for a in available)
    raise SystemExit(f"Dataset has multiple cameras ({names}); pass --camera.")


def parse_episode_spec(spec: str, available: list[int]) -> list[int]:
    """Parse '--episodes' ('all', '0,3,7' or '5-10', mixable) into a sorted
    list of valid episode indices."""
    spec = spec.strip().lower()
    if spec == "all":
        return list(available)
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
            if b < a:
                raise SystemExit(f"Bad episode range {part!r} (end < start)")
            wanted.update(range(a, b + 1))
        else:
            wanted.add(int(part))
    avail = set(available)
    missing = sorted(wanted - avail)
    if missing:
        raise SystemExit(f"Episodes not in dataset: {missing}")
    return sorted(wanted)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
_STATUS_COLUMNS = ("success", "timeout_failure", "drop_failure")
_STATUS_BGR = {
    "success": (50, 175, 50),
    "timeout": (40, 130, 215),
    "drop_failure": (40, 40, 215),
}


def status_from_flags(row_flags: dict[str, float]) -> str | None:
    """Map terminal-frame flag values to a status string, or None if unflagged."""
    if row_flags.get("success", 0.0) > 0.5:
        return "success"
    if row_flags.get("timeout_failure", 0.0) > 0.5:
        return "timeout"
    if row_flags.get("drop_failure", 0.0) > 0.5:
        return "drop_failure"
    return None


def make_title_card(w: int, h: int, lines: list[str]) -> np.ndarray:
    """Render a dark title card with centered text lines."""
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    line_h = 36
    total_h = line_h * (len(lines) - 1)
    y0 = (h - total_h) // 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, line in enumerate(lines):
        scale = 0.85 if i > 0 else 1.05
        thick = 2
        (tw, _th), _ = cv2.getTextSize(line, font, scale, thick)
        x = (w - tw) // 2
        y = y0 + i * line_h
        cv2.putText(canvas, line, (x, y), font, scale, (240, 240, 240), thick, cv2.LINE_AA)
    return canvas


def add_overlay(
    frame: np.ndarray,
    *,
    episode: int,
    frame_idx: int,
    n_frames: int,
    reward: float | None,
    cum_return: float | None,
    status: str | None,
    is_terminal: bool,
) -> np.ndarray:
    """Draw the reward bar (when reward is not None) and, on the terminal
    frame, the colored outcome banner (when status is not None)."""
    h, w = frame.shape[:2]

    if reward is not None:
        bar_h = 64
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        line1 = f"episode {episode}   step {frame_idx + 1}/{n_frames}"
        line2 = f"r = {reward:+.1f}     sum = {cum_return:+.1f}"
        cv2.putText(frame, line1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    if is_terminal and status is not None:
        color = _STATUS_BGR.get(status, (200, 200, 200))
        banner_h = 70
        cv2.rectangle(frame, (0, h - banner_h), (w, h), color, -1)
        text = status.upper().replace("_", " ")
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(
            frame, text,
            ((w - tw) // 2, h - banner_h // 2 + th // 2),
            font, scale, (255, 255, 255), thick, cv2.LINE_AA,
        )
    return frame


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset_dir", required=True,
                   help="Local LeRobot v3.0 dataset root.")
    p.add_argument("--episodes", default="all",
                   help="Episode selection: 'all', a comma list, ranges, or a "
                        "mix (e.g. '0,3,7-9').")
    p.add_argument("--camera", default=None,
                   help="Camera name ('front', 'ego', ...) or full key "
                        "('observation.images.front'). Auto-detected when the "
                        "dataset has exactly one camera.")
    p.add_argument("--output", required=True,
                   help="Output MP4 path, or a directory with --per_episode.")
    p.add_argument("--per_episode", action="store_true", default=False,
                   help="Write one episode_NNNN.mp4 per episode into --output "
                        "(a directory) instead of one concatenated MP4.")
    p.add_argument("--overlay", choices=("none", "reward"), default="none",
                   help="'reward' draws per-frame reward + cumulative return "
                        "(requires a 'reward' column in the dataset).")
    p.add_argument("--banners", action=argparse.BooleanOptionalAction, default=True,
                   help="Colored SUCCESS/TIMEOUT/DROP banner on each episode's "
                        "terminal frame. Auto-skipped when the dataset has no "
                        "success/timeout_failure/drop_failure columns.")
    p.add_argument("--title_seconds", type=float, default=1.2,
                   help="Duration of the title card before each episode; "
                        "0 disables title cards.")
    p.add_argument("--max_episodes", type=int, default=None,
                   help="Optional cap on episodes to render (in dataset order).")
    args = p.parse_args()
    require_ffmpeg()

    dataset_root = Path(args.dataset_dir).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()

    episodes_idx = load_episodes_index(dataset_root)
    data_df = load_data_frames(dataset_root)

    camera_key = detect_camera(dataset_root, args.camera)
    video_root = dataset_root / "videos" / camera_key
    cam_chunk_col = f"videos/{camera_key}/chunk_index"
    cam_file_col = f"videos/{camera_key}/file_index"
    if cam_chunk_col not in episodes_idx.columns or cam_file_col not in episodes_idx.columns:
        raise RuntimeError(f"episodes index missing columns {cam_chunk_col} / {cam_file_col}")

    def video_path(chunk_idx: int, file_idx: int) -> Path:
        return video_root / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"

    # --- Feature availability ---
    want_reward = args.overlay == "reward"
    if want_reward and "reward" not in data_df.columns:
        raise SystemExit("--overlay reward requested but the dataset has no 'reward' column")
    status_cols = [c for c in _STATUS_COLUMNS if c in data_df.columns]
    want_banners = bool(args.banners) and bool(status_cols)
    if args.banners and not status_cols:
        print("[VIDEO] no status flag columns in dataset; banners disabled")

    # --- Episode selection ---
    all_eps = [int(e) for e in episodes_idx["episode_index"].tolist()]
    target_eps = parse_episode_spec(args.episodes, all_eps)
    if args.max_episodes is not None:
        target_eps = target_eps[: args.max_episodes]
    target_set = set(target_eps)
    if not target_eps:
        raise SystemExit("No episodes selected")
    print(f"[VIDEO] camera={camera_key}  episodes to render: {len(target_eps)}")

    # Video files (chunk, file) containing at least one target episode; the
    # others are never opened (decode is the expensive part).
    ep_by_index = episodes_idx.set_index("episode_index")
    target_files = {
        (int(ep_by_index.loc[e, cam_chunk_col]), int(ep_by_index.loc[e, cam_file_col]))
        for e in target_eps
    }

    first_ep = ep_by_index.loc[target_eps[0]]
    first_path = video_path(int(first_ep[cam_chunk_col]), int(first_ep[cam_file_col]))
    w, h, fps, _ = probe_video(first_path)
    print(f"[VIDEO] first video: {first_path}  {w}x{h} @ {fps:.1f}fps")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    single_writer: cv2.VideoWriter | None = None
    if args.per_episode:
        out_path.mkdir(parents=True, exist_ok=True)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        single_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        if not single_writer.isOpened():
            raise RuntimeError(f"Failed to open output writer: {out_path}")

    title_n_frames = max(0, int(args.title_seconds * fps))
    outputs: list[Path] = []

    proc: subprocess.Popen | None = None
    cur_file: tuple[int, int] | None = None
    rendered = 0
    skipped_frames = 0
    # Episodes are laid out sequentially inside each video file, so we decode
    # each needed file front-to-back and skip the frames of unselected episodes
    # (no per-episode seek offsets are stored in the v3.0 metadata).
    for _, ep_row in episodes_idx.iterrows():
        ep_idx = int(ep_row["episode_index"])
        ep_len = int(ep_row["length"])
        start_g = int(ep_row["dataset_from_index"])
        ep_chunk = int(ep_row[cam_chunk_col])
        ep_file = int(ep_row[cam_file_col])

        if cur_file != (ep_chunk, ep_file):
            close_ffmpeg_reader(proc)
            proc = None
            cur_file = (ep_chunk, ep_file)
            if cur_file in target_files:
                cur_path = video_path(ep_chunk, ep_file)
                proc = open_ffmpeg_reader(cur_path, w, h)
                print(f"  [open] {cur_path.name}", flush=True)

        if proc is None:  # file contains no target episode
            skipped_frames += ep_len
            continue

        if ep_idx not in target_set:  # skip this episode's frames in the stream
            for _ in range(ep_len):
                if read_frame(proc, w, h) is None:
                    break
                skipped_frames += 1
            continue

        ep_rows = data_df.iloc[start_g: start_g + ep_len]
        rewards = [_scalar(v) for v in ep_rows["reward"]] if want_reward else None
        status: str | None = None
        if want_banners:
            last = ep_rows.iloc[-1]
            status = status_from_flags({c: _scalar(last[c]) for c in status_cols})
        total_return = float(sum(rewards)) if rewards is not None else None

        writer = single_writer
        if args.per_episode:
            ep_out = out_path / f"episode_{ep_idx:04d}.mp4"
            writer = cv2.VideoWriter(str(ep_out), fourcc, fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open output writer: {ep_out}")
            outputs.append(ep_out)

        if title_n_frames > 0:
            title_lines = [f"EPISODE {ep_idx}", f"steps: {ep_len}"]
            if status is not None:
                title_lines[-1] += f"    status: {status}"
            if total_return is not None:
                title_lines[-1] += f"    return: {total_return:.1f}"
            title_card = make_title_card(w, h, title_lines)
            for _ in range(title_n_frames):
                writer.write(title_card)

        cum = 0.0
        for i in range(ep_len):
            frame = read_frame(proc, w, h)
            if frame is None:
                print(f"WARNING: read failed at ep {ep_idx} frame {i}")
                break
            reward_i = None
            if rewards is not None:
                cum += rewards[i]
                reward_i = rewards[i]
            frame = add_overlay(
                frame,
                episode=ep_idx,
                frame_idx=i, n_frames=ep_len,
                reward=reward_i, cum_return=cum if rewards is not None else None,
                status=status,
                is_terminal=(i == ep_len - 1),
            )
            writer.write(frame)

        if args.per_episode:
            writer.release()
        rendered += 1
        ret_s = f"  return={total_return:.1f}" if total_return is not None else ""
        print(f"  ep {ep_idx:04d}  {status or '-':<13} steps={ep_len:<4}{ret_s}")

    close_ffmpeg_reader(proc)
    if single_writer is not None:
        single_writer.release()
        outputs.append(out_path)

    print(f"\nRendered {rendered} episode(s), skipped {skipped_frames} non-target frame(s)")
    for o in outputs:
        if o.is_file():
            print(f"Output: {o} ({o.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
