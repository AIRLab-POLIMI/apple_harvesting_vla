#!/usr/bin/env python3
"""Build a local LeRobot v3 mix from an explicit calibration manifest.

Sources are read-only. Episode order is shuffled reproducibly; sample order
inside each episode is preserved. Upsampling repeats the same source sample
in numeric data and video. An explicit per-source playback_fps can instead
retime the original frames, for example 25 Hz recordings played at 30 Hz.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CAMERAS = ("observation.images.camera1", "observation.images.camera2")


def sample_indices(
    length: int, source_fps: int, target_fps: int, playback_fps: int | None = None
) -> np.ndarray:
    """Nearest source sample; retain every source frame when upsampling."""
    effective_fps = source_fps if playback_fps is None else playback_fps
    if length <= 0 or source_fps <= 0 or effective_fps <= 0 or target_fps < effective_fps:
        raise ValueError("Positive length/fps required; downsampling would discard source frames")
    count = (length * target_fps + effective_fps // 2) // effective_fps
    index = (2 * np.arange(count, dtype=np.int64) * effective_fps + target_fps) // (2 * target_fps)
    return np.minimum(index, length - 1)


def convert_gripper(values: np.ndarray, source_mm: float, target_mm: float):
    """Convert position units only, with the same saturation as the live mapping."""
    if not np.isfinite([source_mm, target_mm]).all() or min(source_mm, target_mm) <= 0:
        raise ValueError("Gripper calibration must be finite and positive")
    converted = values.copy()
    raw = converted[:, 6].astype(np.float64) * (source_mm / target_mm)
    clipped = int(np.count_nonzero((raw < 0) | (raw > 100)))
    converted[:, 6] = np.clip(raw, 0, 100)
    return converted, clipped


def _json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()) + "\n")


def _hash(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _vector(column):
    return np.asarray(column.to_pylist(), dtype=np.float32)


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    result = {
        name: fn(values, axis=0)
        for name, fn in [("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)]
    }
    result["count"] = np.array([len(values)], dtype=np.int64)
    for q in [0.01, 0.1, 0.5, 0.9, 0.99]:
        result[f"q{int(q * 100):02d}"] = np.quantile(values, q, axis=0)
    return result


def _video_job(job):
    """One source container -> one destination container; never reorders frames."""
    source, destination_path, source_indices, fps = job
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if source_indices is None:
        try:
            os.link(source, destination_path)
        except OSError:
            shutil.copy2(source, destination_path)
        return str(destination_path), "unchanged"
    import av

    temporary = destination_path.with_suffix(".partial.mp4")
    written = 0
    try:
        # Pure playback-rate changes preserve the compressed frames and GOP.
        # Resampling or removing quarantined intervals still needs an encode.
        with av.open(str(source)) as probe:
            original_stream = probe.streams.video[0]
            full_identity = len(source_indices) == original_stream.frames and np.array_equal(
                source_indices, np.arange(len(source_indices))
            )
            source_rate = float(original_stream.average_rate)
        if full_identity:
            clock_filter = (
                f"setts=pts=round(PTS*TB*{source_rate:g}):"
                f"dts=round(DTS*TB*{source_rate:g}):duration=1:time_base=1/{fps}"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-c:v",
                    "copy",
                    "-bsf:v",
                    clock_filter,
                    "-r",
                    str(fps),
                    "-video_track_timescale",
                    str(fps * 1000),
                    str(temporary),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with av.open(str(temporary)) as check:
                stream = check.streams.video[0]
                if stream.frames != len(source_indices) or stream.average_rate != fps:
                    raise ValueError(f"Retimed video count/rate mismatch: {source}")
            temporary.rename(destination_path)
            return str(destination_path), len(source_indices)
        with av.open(str(source)) as reader, av.open(str(temporary), "w") as writer:
            source_stream = reader.streams.video[0]
            source_stream.codec_context.thread_count = 1
            stream = writer.add_stream("libsvtav1", rate=fps)
            stream.width, stream.height = source_stream.width, source_stream.height
            stream.pix_fmt = "yuv420p"
            stream.codec_context.gop_size = 2
            stream.options = {"preset": "12", "crf": "25", "svtav1-params": "lp=1"}
            stream.codec_context.thread_count = 1
            for frame_number, frame in enumerate(reader.decode(source_stream)):
                while written < len(source_indices) and source_indices[written] == frame_number:
                    frame.pts = written
                    frame.time_base = Fraction(1, fps)
                    frame.pict_type = av.video.frame.PictureType.NONE
                    for packet in stream.encode(frame):
                        writer.mux(packet)
                    written += 1
                if written == len(source_indices):
                    break
            if written != len(source_indices):
                raise ValueError(f"Video ended early: {source}: {written}/{len(source_indices)}")
            for packet in stream.encode():
                writer.mux(packet)
        temporary.rename(destination_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return str(destination_path), written


def _read_sources(sources, fps):
    """Validate source rows and video windows before creating the destination.

    The returned episode pairs omit only explicitly quarantined episodes.
    Tables and metadata remain in source order for later provenance checks.
    """
    all_episodes, tables, metadata, info_list = [], [], [], []
    source_hashes = {}
    for source_index, source in enumerate(sources):
        root = Path(source["root"])
        info = json.loads((root / "meta/info.json").read_text())
        mapping_file = root / "meta/gripper_mapping.json"
        if mapping_file.exists():
            recorded = json.loads(mapping_file.read_text())["open_travel_mm"]
            if not np.isclose(recorded, source["gripper_max_mm"], rtol=0, atol=1e-5):
                raise ValueError(f"Manifest contradicts recorded gripper calibration: {root}")
        if info["codebase_version"] != "v3.0":
            raise ValueError("Only finalized LeRobot v3 sources are supported")
        if info["features"]["action"]["shape"] != [7] or info["features"]["observation.state"][
            "shape"
        ] != [8]:
            raise ValueError(f"Unexpected state/action shape: {root}")
        info_list.append(info)
        data_files = sorted((root / "data").glob("*/*.parquet"))
        columns = [
            "action",
            "observation.state",
            "episode_index",
            "frame_index",
            "index",
            "timestamp",
            "task_index",
        ]
        if "intervention" in info["features"]:
            columns.append("intervention")
        data = pa.concat_tables([pq.read_table(p, columns=columns) for p in data_files])
        np.testing.assert_array_equal(data["index"].to_numpy(), np.arange(len(data)))
        episodes = pa.concat_tables(
            [pq.read_table(p) for p in sorted((root / "meta/episodes").glob("*/*.parquet"))]
        ).to_pylist()
        if [episode["episode_index"] for episode in episodes] != list(range(len(episodes))):
            raise ValueError(f"Episode metadata must be contiguous and ordered: {root}")
        quarantined = source.get("quarantined_episodes", {})
        if any(
            not reason or int(key) not in range(len(episodes))
            for key, reason in quarantined.items()
        ):
            raise ValueError(f"Quarantine requires valid episode ids and explicit reasons: {root}")
        if len(data) != info["total_frames"] or len(episodes) != info["total_episodes"]:
            raise ValueError(f"Unfinalized or inconsistent source: {root}")
        tables.append(data)
        metadata.append(episodes)
        source_hashes[source["label"]] = {
            str(p.relative_to(root)): _hash(p) for p in [root / "meta/info.json", *data_files]
        }
        failed = root / "meta/episodes_failed.json"
        if failed.exists() and json.loads(failed.read_text()):
            raise ValueError(f"Explicit failed episodes require review before merging: {failed}")
        for episode in episodes:
            if str(episode["episode_index"]) in quarantined:
                continue
            a, b = episode["dataset_from_index"], episode["dataset_to_index"]
            if b - a != episode["length"] or not np.all(
                data["episode_index"].slice(a, b - a).to_numpy() == episode["episode_index"]
            ):
                raise ValueError(f'Invalid episode slice: {root}, {episode["episode_index"]}')
            np.testing.assert_array_equal(
                data["frame_index"].slice(a, b - a).to_numpy(), np.arange(episode["length"])
            )
            np.testing.assert_allclose(
                data["timestamp"].slice(a, b - a).to_numpy(),
                np.arange(episode["length"]) / info["fps"],
                atol=1e-5,
                rtol=1e-7,
            )
            for camera in source["cameras"].values():
                prefix = f"videos/{camera}"
                video_frames = (
                    episode[prefix + "/to_timestamp"] - episode[prefix + "/from_timestamp"]
                ) * info["fps"]
                if abs(video_frames - episode["length"]) > 1e-3:
                    raise ValueError(
                        f'Video/data length mismatch: {source["label"]} episode {episode["episode_index"]} '
                        f'{camera}: video={video_frames:g}, data={episode["length"]}. '
                        "Resolve the source alignment before merging."
                    )
            sample_indices(episode["length"], info["fps"], fps, source.get("playback_fps"))
            all_episodes.append((source_index, episode["episode_index"]))
    return all_episodes, tables, metadata, info_list, source_hashes


def _plan_videos(sources, metadata, info_list, output, fps):
    """Map episode windows to containers without coupling storage to shuffle order."""
    # Storage order of videos is independent of shuffled episode order.
    # A container already at the target rate, with no playback change and no episode
    # removed, is reused untouched; any other is retimed or re-encoded once.
    video_refs, jobs, video_provenance = {}, [], []
    video_counts = dict.fromkeys(CAMERAS, 0)
    for source_index, source in enumerate(sources):
        root, source_fps = Path(source["root"]), info_list[source_index]["fps"]
        for dest_camera in CAMERAS:
            camera = source["cameras"][dest_camera]
            groups = {}
            for episode in metadata[source_index]:
                if str(episode["episode_index"]) in source.get("quarantined_episodes", {}):
                    continue
                prefix = f"videos/{camera}"
                pair = (episode[prefix + "/chunk_index"], episode[prefix + "/file_index"])
                groups.setdefault(pair, []).append(episode)
            for (chunk, file), episodes in sorted(groups.items()):
                number = video_counts[dest_camera]
                video_counts[dest_camera] += 1
                dest_chunk, dest_file = divmod(number, 1000)
                destination_path = (
                    output / f"videos/{dest_camera}/chunk-{dest_chunk:03d}/file-{dest_file:03d}.mp4"
                )
                source_path = root / info_list[source_index]["video_path"].format(
                    video_key=camera, chunk_index=chunk, file_index=file
                )
                prefix = f"videos/{camera}"
                episodes.sort(key=lambda episode: episode[prefix + "/from_timestamp"])
                original_count = sum(
                    episode[prefix + "/chunk_index"] == chunk
                    and episode[prefix + "/file_index"] == file
                    for episode in metadata[source_index]
                )
                encode = (
                    source_fps != fps
                    or source.get("playback_fps", source_fps) != source_fps
                    or len(episodes) != original_count
                )
                cursor, indices = 0, []
                for episode in episodes:
                    original_start = episode[prefix + "/from_timestamp"]
                    start_frame = round(original_start * source_fps)
                    if abs(start_frame - original_start * source_fps) > 1e-3:
                        raise ValueError(f"Non-grid video start: {source_path}")
                    selected = sample_indices(
                        episode["length"], source_fps, fps, source.get("playback_fps")
                    )
                    start = cursor / fps if encode else original_start
                    video_refs[source_index, episode["episode_index"], dest_camera] = (
                        dest_chunk,
                        dest_file,
                        start,
                        start + len(selected) / fps,
                    )
                    indices.append(selected + start_frame)
                    cursor += len(selected)
                jobs.append(
                    (
                        source_path,
                        destination_path,
                        np.concatenate(indices) if encode else None,
                        fps,
                    )
                )
                video_provenance.append(
                    dict(
                        path=str(destination_path.relative_to(output)),
                        source=str(source_path),
                        operation="retime_resample_or_trim" if encode else "unchanged",
                        frames=cursor,
                    )
                )

    return video_refs, jobs, video_provenance


def build(manifest_path: Path, output: Path, workers: int = 3):
    """Write a new dataset; publish info.json only after all video jobs finish."""
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import get_hf_features_from_features

    manifest = json.loads(manifest_path.read_text())
    fps, target_mm = int(manifest["fps"]), float(manifest["gripper_max_mm"])
    sources = deepcopy(manifest["sources"])
    if not sources or len({s["label"] for s in sources}) != len(sources):
        raise ValueError("Provide uniquely named sources")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    for source in sources:
        root = Path(source["root"]).resolve()
        if root == output or root in output.parents or output in root.parents:
            raise ValueError(f"Output overlaps source: {root}")
        if source.get("gripper_max_mm") is None:
            raise ValueError(f"Missing gripper calibration (gripper_max_mm): {source['label']}")
        convert_gripper(np.zeros((1, 7)), float(source["gripper_max_mm"]), target_mm)
        source["root"] = str(root)

    all_episodes, tables, metadata, info_list, source_hashes = _read_sources(sources, fps)
    if not all_episodes:
        raise ValueError("No episodes remain after quarantine")
    np.random.default_rng(manifest["seed"]).shuffle(all_episodes)
    output.mkdir(parents=True)
    # The verifier can run from another working directory. Record the resolved
    # source roots used by this build, not paths relative to the caller's shell.
    _json(output / "meta/merge_manifest.json", {**manifest, "sources": sources})
    _json(output / "meta/source_hashes.json", source_hashes)

    video_refs, jobs, video_provenance = _plan_videos(sources, metadata, info_list, output, fps)

    features = deepcopy(
        {
            k: v
            for k, v in info_list[0]["features"].items()
            if k
            in [
                "action",
                "observation.state",
                "index",
                "frame_index",
                "episode_index",
                "timestamp",
                "task_index",
            ]
        }
    )
    for value in features.values():
        if "fps" in value:
            value["fps"] = fps
    for camera in CAMERAS:
        features[camera] = deepcopy(info_list[0]["features"][sources[0]["cameras"][camera]])
        features[camera]["info"]["video.fps"] = fps
    for key in ["source_index", "source_episode_index", "source_frame_index"]:
        features[key] = dict(dtype="int64", shape=[1], names=None)
    for key in ["intervention", "intervention_available"]:
        features[key] = dict(dtype="bool", shape=[1], names=None)
    schema = get_hf_features_from_features(
        {key: {**value, "shape": tuple(value["shape"])} for key, value in features.items()}
    ).arrow_schema
    tasks, records, stats_list, provenance = {}, [], [], []
    global_index, writer, file_index, file_frames = 0, None, -1, 0
    try:
        for episode_index, (source_index, source_episode) in enumerate(all_episodes):
            source = sources[source_index]
            episode = metadata[source_index][source_episode]
            selected = sample_indices(
                episode["length"], info_list[source_index]["fps"], fps, source.get("playback_fps")
            )
            frame_count = len(selected)
            source_rows = (
                tables[source_index]
                .slice(episode["dataset_from_index"], episode["length"])
                .take(pa.array(selected))
            )
            state, clipped_state = convert_gripper(
                _vector(source_rows["observation.state"]), source["gripper_max_mm"], target_mm
            )
            action, clipped_action = convert_gripper(
                _vector(source_rows["action"]), source["gripper_max_mm"], target_mm
            )
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError("Nonfinite state/action")
            if len(episode["tasks"]) != 1:
                raise ValueError("This merger requires one task per episode")
            task = episode["tasks"][0]
            task_id = tasks.setdefault(task, len(tasks))
            available = "intervention" in source_rows.column_names
            numeric = {
                "observation.state": state,
                "action": action,
                "timestamp": (np.arange(frame_count) / fps).astype(np.float32),
                "episode_index": np.full(frame_count, episode_index, dtype=np.int64),
                "frame_index": np.arange(frame_count, dtype=np.int64),
                "index": np.arange(global_index, global_index + frame_count, dtype=np.int64),
                "task_index": np.full(frame_count, task_id, dtype=np.int64),
                "source_index": np.full(frame_count, source_index, dtype=np.int64),
                "source_episode_index": np.full(frame_count, source_episode, dtype=np.int64),
                "source_frame_index": selected,
                "intervention": (
                    np.asarray(source_rows["intervention"].to_pylist(), dtype=bool).reshape(
                        frame_count
                    )
                    if available
                    else np.zeros(frame_count, dtype=bool)
                ),
                "intervention_available": np.full(frame_count, available, dtype=bool),
            }
            if writer is None or file_frames + frame_count > 250000:
                if writer is not None:
                    writer.close()
                file_index += 1
                path = (
                    output
                    / f"data/chunk-{file_index // 1000:03d}/file-{file_index % 1000:03d}.parquet"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                # The LeRobot web viewer cannot decode ZSTD Parquet columns.
                writer, file_frames = pq.ParquetWriter(path, schema, compression="snappy"), 0
            table = pa.Table.from_pydict({k: v.tolist() for k, v in numeric.items()}, schema=schema)
            writer.write_table(table)
            ep_stats = {key: _stats(value) for key, value in numeric.items()}
            row = dict(
                episode_index=episode_index,
                tasks=[task],
                length=frame_count,
                dataset_from_index=global_index,
                dataset_to_index=global_index + frame_count,
            )
            row.update(
                {
                    "data/chunk_index": file_index // 1000,
                    "data/file_index": file_index % 1000,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                }
            )
            for camera in CAMERAS:
                values = video_refs[source_index, source_episode, camera]
                for suffix, value in zip(
                    ["chunk_index", "file_index", "from_timestamp", "to_timestamp"],
                    values,
                    strict=True,
                ):
                    row[f"videos/{camera}/{suffix}"] = value
                original_camera = source["cameras"][camera]
                stats_prefix = f"stats/{original_camera}/"
                ep_stats[camera] = {
                    key.removeprefix(stats_prefix): np.asarray(value)
                    for key, value in episode.items()
                    if key.startswith(stats_prefix)
                }
                if not ep_stats[camera]:
                    raise ValueError(
                        f'Missing source image statistics: {source["label"]}, {source_episode}'
                    )
            for key, values in ep_stats.items():
                for stat, value in values.items():
                    row[f"stats/{key}/{stat}"] = value.tolist()
            stats_list.append(ep_stats)
            records.append(row)
            provenance.append(
                dict(
                    episode_index=episode_index,
                    source_index=source_index,
                    source_episode_index=source_episode,
                    source_frames=episode["length"],
                    frames=frame_count,
                    gripper_factor=source["gripper_max_mm"] / target_mm,
                    playback_speed=source.get("playback_fps", info_list[source_index]["fps"])
                    / info_list[source_index]["fps"],
                    clipped_state_frames=clipped_state,
                    clipped_action_frames=clipped_action,
                )
            )
            global_index += frame_count
            file_frames += frame_count
    finally:
        if writer is not None:
            writer.close()
    ep_path = output / "meta/episodes/chunk-000/file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), ep_path)
    pd.DataFrame({"task_index": list(tasks.values())}, index=list(tasks)).to_parquet(
        output / "meta/tasks.parquet"
    )
    _json(output / "meta/stats.json", aggregate_stats(stats_list))
    _json(output / "meta/episode_provenance.json", provenance)
    _json(output / "meta/video_provenance.json", video_provenance)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, (path, count) in enumerate(pool.map(_video_job, jobs), 1):
            if number % 10 == 0 or isinstance(count, int):
                print(
                    f"video {number}/{len(jobs)}: {Path(path).parent.parent.name} {count}",
                    flush=True,
                )
    # info.json is the completion marker: absent while conversion is unfinished.
    info = deepcopy(info_list[0])
    info.update(
        fps=fps,
        features=features,
        total_episodes=len(records),
        total_frames=global_index,
        total_tasks=len(tasks),
        splits={"train": f"0:{len(records)}"},
    )
    _json(
        output / "meta/gripper_mapping.json",
        dict(open_travel_mm=target_mm, convention="0=closed,100=open; applies to state and action"),
    )
    _json(
        output / "meta/merge_summary.json",
        dict(
            episodes=len(records),
            frames=global_index,
            fps=fps,
            gripper_max_mm=target_mm,
            source_frames=[i["total_frames"] for i in info_list],
            clipping_state=sum(p["clipped_state_frames"] for p in provenance),
            clipping_action=sum(p["clipped_action_frames"] for p in provenance),
            image_stats="Aggregated source episode estimates; images use nearest-frame resampling.",
            tau="Preserved as recorded; real effort and sim contact proxy are not physically calibrated.",
            playback_speeds={
                s["label"]: s.get("playback_fps", i["fps"]) / i["fps"]
                for s, i in zip(sources, info_list, strict=True)
            },
            timing="Explicit playback_fps retimes source frames; otherwise nominal duration is preserved. Excluded inference pauses cannot be reconstructed.",
        ),
    )
    _json(output / "meta/info.json", info)
    print(f"Built {output}: {len(records)} episodes, {global_index} frames", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    build(args.manifest, args.out, args.workers)


if __name__ == "__main__":
    main()
