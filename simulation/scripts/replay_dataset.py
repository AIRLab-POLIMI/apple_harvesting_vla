#!/usr/bin/env python3
"""
Replay a recorded LeRobot dataset episode.

Pure dataset viewer: no Isaac Lab simulation required.
Shows camera images and plots joint state from a local dataset.

Usage:
    python scripts/replay_dataset.py --dataset_dir datasets/my_dataset --episode 0
    python scripts/replay_dataset.py --dataset_dir datasets/my_dataset --episode 3 --save_video
    python scripts/replay_dataset.py --dataset_dir datasets/my_dataset --loop
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Replay a LeRobot dataset episode (no simulation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Path to the local LeRobot dataset directory.",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=0,
        help="Episode index to replay.",
    )
    parser.add_argument(
        "--save_video",
        action="store_true",
        help="Export the episode as an MP4 video.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop the episode replay indefinitely.",
    )
    return parser.parse_args()


def _image_tensor_to_bgr(tensor: torch.Tensor) -> np.ndarray:
    """Convert a CHW or HWC image tensor to BGR uint8 for OpenCV."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D image tensor, got shape {tensor.shape}")

    # CHW -> HWC
    if tensor.shape[0] in (1, 3, 4) and tensor.shape[-1] not in (1, 3, 4):
        tensor = tensor.permute(1, 2, 0)

    arr = tensor.numpy()
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255)
            arr = arr.clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)

    # Strip alpha
    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    import cv2
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _get_episode_frame_range(dataset, ep_index: int) -> tuple[int, int]:
    """Return [from_idx, to_idx) for an episode across LeRobot API variants."""
    episode_data_index = getattr(dataset, "episode_data_index", None)
    if episode_data_index is not None:
        return (
            episode_data_index["from"][ep_index].item(),
            episode_data_index["to"][ep_index].item(),
        )

    episodes = getattr(dataset.meta, "episodes", None)
    if episodes is not None:
        episode_row = episodes[ep_index]
        return (
            int(episode_row["dataset_from_index"]),
            int(episode_row["dataset_to_index"]),
        )

    raise AttributeError(
        "Could not determine episode frame range: dataset exposes neither "
        "'episode_data_index' nor 'meta.episodes'."
    )


def _open_video_writer(cv2, path: Path, fps: float, size: tuple[int, int]):
    """Create an MP4 writer or fail before any frame is silently discarded."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(
            f"OpenCV could not open the video writer for {path} "
            f"(codec=mp4v, fps={fps}, size={size[0]}x{size[1]})"
        )
    return writer


def main():
    """Play back one episode of a recorded LeRobot dataset, frame by frame.

    Loads --dataset_dir with LeRobotDataset, tiles its camera views side by
    side with a frame/state overlay, and steps through them at dataset fps
    under Q/ESC, SPACE, and arrow-key control -- no Isaac Lab, no leader
    hardware. Needs a GUI-capable OpenCV to show a live window; --save_video
    works headless and writes replay_ep<NNNN>.mp4 into --dataset_dir instead.
    Exits non-zero on a missing/invalid dataset or a headless run without
    --save_video.
    """
    args = parse_args()

    from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime
    try:
        guard_lerobot_runtime()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_path}")
        sys.exit(1)

    meta_file = dataset_path / "meta" / "info.json"
    if not meta_file.exists():
        print(f"[ERROR] Not a valid LeRobot dataset (missing meta/info.json): {dataset_path}")
        sys.exit(1)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    guard_lerobot_runtime()

    # Derive repo_id from directory name
    repo_id = f"local/{dataset_path.name}"
    dataset = LeRobotDataset(repo_id, root=str(dataset_path))

    total_episodes = dataset.meta.total_episodes
    print(f"[INFO] Dataset: {dataset_path}")
    print(f"[INFO] Total episodes: {total_episodes}")
    print(f"[INFO] Total frames: {dataset.meta.total_frames}")
    print(f"[INFO] FPS: {dataset.fps}")

    if args.episode < 0 or args.episode >= total_episodes:
        print(f"[ERROR] Episode {args.episode} out of range [0, {total_episodes - 1}]")
        sys.exit(1)

    # Get episode frames
    ep_index = args.episode
    from_idx, to_idx = _get_episode_frame_range(dataset, ep_index)
    num_frames = to_idx - from_idx

    print(f"[INFO] Episode {ep_index}: {num_frames} frames (indices {from_idx}..{to_idx - 1})")

    # Detect camera keys
    camera_keys = [k for k in dataset[from_idx].keys() if k.startswith("observation.images.")]
    state_key = "observation.state"

    print(f"[INFO] Camera keys: {camera_keys}")

    import cv2

    # The isaac env deliberately pins opencv-python-headless (the GUI build's Qt
    # conflicts with Isaac Sim's; see envs/requirements_isaac_extra.txt), so on
    # the reference install cv2.imshow cannot open a window. Probe once, up
    # front, and say what will happen; never play an invisible "viewer".
    try:
        cv2.namedWindow("Replay Dataset")
        display_available = True
    except cv2.error as exc:
        display_available = False
        if not args.save_video:
            print("[ERROR] No OpenCV GUI in this environment: the isaac env pins "
                  "opencv-python-headless (the GUI build's Qt conflicts with "
                  "Isaac Sim's), so there is no window to show the replay in.")
            print("        Either re-run with --save_video to export the episode "
                  "as an MP4, or run this script with a Python env whose OpenCV "
                  "has GUI support (it needs no Isaac).")
            print(f"        (cv2 said: {str(exc).strip().splitlines()[-1]})")
            sys.exit(2)
        print("[INFO] No OpenCV GUI in this environment; writing the MP4 only.")

    if display_available:
        print("[INFO] Controls: Q/ESC=quit, SPACE=pause/resume, LEFT/RIGHT=step, R=restart")

    # Video writer setup
    video_writer = None
    video_path = None
    if args.save_video:
        video_path = dataset_path / f"replay_ep{ep_index:04d}.mp4"
        print(f"[INFO] Will save video to: {video_path}")

    target_dt = 1.0 / dataset.fps
    paused = False
    frame_idx = from_idx

    while True:
        sample = dataset[frame_idx]

        # Build display: tile all camera views horizontally
        camera_frames = []
        for cam_key in camera_keys:
            if cam_key in sample:
                bgr = _image_tensor_to_bgr(sample[cam_key])
                # Add camera label
                cam_name = cam_key.replace("observation.images.", "")
                cv2.putText(bgr, cam_name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                camera_frames.append(bgr)

        if not camera_frames:
            print("[WARN] No camera images found in this frame")
            frame_idx += 1
            if frame_idx >= to_idx:
                break
            continue

        # Resize all to same height for tiling
        target_h = camera_frames[0].shape[0]
        resized = []
        for f in camera_frames:
            if f.shape[0] != target_h:
                scale = target_h / f.shape[0]
                new_w = int(f.shape[1] * scale)
                f = cv2.resize(f, (new_w, target_h))
            resized.append(f)

        display = np.concatenate(resized, axis=1)

        # Add frame info overlay
        rel_frame = frame_idx - from_idx
        info_text = f"Ep {ep_index} | Frame {rel_frame}/{num_frames - 1}"
        cv2.putText(display, info_text, (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Add state info if available
        if state_key in sample:
            state = sample[state_key]
            state_str = "State: " + " ".join(f"{v:.2f}" for v in state[:7].tolist())
            cv2.putText(display, state_str, (10, display.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        if paused:
            cv2.putText(display, "PAUSED", (display.shape[1] // 2 - 50, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Video writer (initialized on first frame to get correct size)
        if args.save_video:
            if video_writer is None:
                h, w = display.shape[:2]
                try:
                    video_writer = _open_video_writer(
                        cv2, video_path, dataset.fps, (w, h)
                    )
                except RuntimeError as exc:
                    print(f"[ERROR] {exc}")
                    if display_available:
                        cv2.destroyAllWindows()
                    return 1
            video_writer.write(display)

        if display_available:
            try:
                cv2.imshow("Replay Dataset", display)
            except cv2.error as exc:
                display_available = False
                print(f"[WARN] OpenCV display unavailable, continuing without window: {exc}")

        # Wait for key
        wait_ms = 1 if paused else max(1, int(target_dt * 1000))
        if display_available:
            key = cv2.waitKey(wait_ms) & 0xFF
        else:
            time.sleep(wait_ms / 1000.0)
            key = 255

        if key in (ord("q"), 27):  # Q or ESC
            break
        elif key == ord(" "):  # SPACE
            paused = not paused
        elif key == ord("r"):  # R = restart
            frame_idx = from_idx
            continue
        elif key == 81 or key == ord("a"):  # LEFT arrow or A
            frame_idx = max(from_idx, frame_idx - 1)
            continue
        elif key == 83 or key == ord("d"):  # RIGHT arrow or D
            frame_idx = min(to_idx - 1, frame_idx + 1)
            continue

        if not paused:
            frame_idx += 1

        if frame_idx >= to_idx:
            if args.loop:
                frame_idx = from_idx
                print(f"[INFO] Looping episode {ep_index}...")
            else:
                print(f"[INFO] Episode {ep_index} complete.")
                break

    export_ok = not args.save_video
    if video_writer is not None:
        video_writer.release()
        if video_path is not None and video_path.exists() and video_path.stat().st_size > 0:
            print(f"[INFO] Video saved: {video_path}")
            export_ok = True
        else:
            print(f"[ERROR] Video writer finished but no non-empty file was created: {video_path}")
    elif args.save_video:
        print("[ERROR] No video was written because the episode contained no camera frames")

    if display_available:
        cv2.destroyAllWindows()
    return 0 if export_ok else 1


if __name__ == "__main__":
    sys.exit(main())
