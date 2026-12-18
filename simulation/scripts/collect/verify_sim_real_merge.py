#!/usr/bin/env python3
"""Verify transformed values, provenance, video references and LeRobot loading."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from merge_sim_real import CAMERAS, convert_gripper, sample_indices, _hash, _json


def _load_verified_sources(manifest, original_hashes):
    """Check source hashes before loading the rows used as the reference."""
    sources, source_meta, source_info = [], [], []
    for source in manifest["sources"]:
        path = Path(source["root"])
        for name, digest in original_hashes[source["label"]].items():
            assert _hash(path / name) == digest, f"Source changed: {path/name}"
        sources.append(
            pa.concat_tables(
                [pq.read_table(p) for p in sorted((path / "data").glob("*/*.parquet"))]
            )
        )
        source_meta.append(
            pa.concat_tables(
                [pq.read_table(p) for p in sorted((path / "meta/episodes").glob("*/*.parquet"))]
            ).to_pylist()
        )
        source_info.append(json.loads((path / "meta/info.json").read_text()))
    return sources, source_meta, source_info


def _verify_episode_order(manifest, source_meta, provenance):
    """Require every eligible episode exactly once, in the seeded shuffle order."""
    expected_pairs = {
        (source_index, episode["episode_index"])
        for source_index, source_episodes in enumerate(source_meta)
        for episode in source_episodes
        if str(episode["episode_index"])
        not in manifest["sources"][source_index].get("quarantined_episodes", {})
    }
    actual_pairs = [(entry["source_index"], entry["source_episode_index"]) for entry in provenance]
    assert len(set(actual_pairs)) == len(actual_pairs) and set(actual_pairs) == expected_pairs
    shuffled = [
        (source_index, episode["episode_index"])
        for source_index, source_episodes in enumerate(source_meta)
        for episode in source_episodes
        if (source_index, episode["episode_index"]) in expected_pairs
    ]
    np.random.default_rng(manifest["seed"]).shuffle(shuffled)
    assert actual_pairs == shuffled


def _verify_video_containers(root, info, video_windows):
    """Check complete, adjacent episode windows and each video's frame count."""
    import av

    for path, windows in video_windows.items():
        windows.sort()
        assert windows[0][0] == 0.0
        for a, b in zip(windows, windows[1:]):
            assert abs(a[1] - b[0]) < 1e-6
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.frames == sum(w[2] for w in windows)
            assert abs(float(stream.average_rate) - info["fps"]) < 1e-5
    assert set((root / "videos").glob("*/*/*.mp4")) == set(video_windows)


def _verify_statistics(root, info, data):
    """Recompute action and state statistics from all merged numeric rows."""
    stats = json.loads((root / "meta/stats.json").read_text())
    assert set(stats) == set(info["features"])
    for key in ["action", "observation.state"]:
        values = np.asarray(data[key].to_pylist(), np.float64)
        for stat, fn in [("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)]:
            np.testing.assert_allclose(stats[key][stat], fn(values, axis=0), atol=1e-6, rtol=1e-6)
        assert stats[key]["count"] == [len(data)]


def _verify_sampled_images(
    root, samples, manifest, provenance, info, data, episodes, source_meta, source_info
):
    """Load action chunks and compare sampled camera frames through LeRobot."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import av

    dataset = LeRobotDataset(
        "local/sim_real_verified",
        root=root,
        video_backend="pyav",
        delta_timestamps={"action": [i / info["fps"] for i in range(40)]},
    )
    assert len(dataset) == len(data) and dataset.num_episodes == len(episodes)
    chosen = set(
        np.random.default_rng(813)
        .choice(len(episodes), min(samples, len(episodes)), replace=False)
        .tolist()
    )
    for source_index in range(len(manifest["sources"])):
        candidates = [
            provenance_row["episode_index"]
            for provenance_row in provenance
            if provenance_row["source_index"] == source_index
        ]
        if candidates:
            chosen.update([candidates[0], candidates[-1]])
    max_error, comparisons = 0.0, 0

    def rgb_at(path, timestamp):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            container.seek(max(0, int(timestamp / stream.time_base)), stream=stream, backward=True)
            for frame in container.decode(stream):
                if float(frame.pts * frame.time_base) >= timestamp - 1e-5:
                    return frame.to_ndarray(format="rgb24").astype(np.float32)
        raise ValueError(f"Could not decode {path} at {timestamp}")

    for episode_index in sorted(chosen):
        episode, provenance_row = episodes[episode_index], provenance[episode_index]
        source_index, source_episode_index = (
            provenance_row["source_index"],
            provenance_row["source_episode_index"],
        )
        original = source_meta[source_index][source_episode_index]
        for local_frame in [0, episode["length"] // 2, episode["length"] - 1]:
            row = data.slice(episode["dataset_from_index"] + local_frame, 1).to_pylist()[0]
            item = dataset[episode["dataset_from_index"] + local_frame]
            if local_frame == episode["length"] - 1:
                assert item["action_is_pad"].tolist() == [False] + [True] * 39
            np.testing.assert_allclose(
                item["observation.state"].numpy(), row["observation.state"], atol=1e-6
            )
            for camera in CAMERAS:
                source_camera = manifest["sources"][source_index]["cameras"][camera]
                prefix = f"videos/{source_camera}"
                path = Path(manifest["sources"][source_index]["root"]) / source_info[source_index][
                    "video_path"
                ].format(
                    video_key=source_camera,
                    chunk_index=original[prefix + "/chunk_index"],
                    file_index=original[prefix + "/file_index"],
                )
                timestamp = (
                    original[prefix + "/from_timestamp"]
                    + row["source_frame_index"] / source_info[source_index]["fps"]
                )
                expected = rgb_at(path, timestamp)
                actual = item[camera].numpy().transpose(1, 2, 0) * 255
                error = float(np.abs(expected - actual).mean())
                assert error < 6.0, (episode_index, camera, local_frame, error)
                max_error = max(max_error, error)
                comparisons += 1
    return len(chosen), comparisons, max_error


def verify(root: Path, samples=18):
    """Verify all numeric rows and video metadata, then sample image content."""
    root = root.resolve()
    manifest = json.loads((root / "meta/merge_manifest.json").read_text())
    provenance = json.loads((root / "meta/episode_provenance.json").read_text())
    info = json.loads((root / "meta/info.json").read_text())
    data = pa.concat_tables([pq.read_table(p) for p in sorted((root / "data").glob("*/*.parquet"))])
    episodes = pa.concat_tables(
        [pq.read_table(p) for p in sorted((root / "meta/episodes").glob("*/*.parquet"))]
    ).to_pylist()
    assert len(data) == info["total_frames"] and len(episodes) == info["total_episodes"] == len(
        provenance
    )
    np.testing.assert_array_equal(data["index"].to_numpy(), np.arange(len(data)))
    original_hashes = json.loads((root / "meta/source_hashes.json").read_text())
    video_plan_path = root / "meta/video_provenance.json"
    video_plan = (
        {v["path"]: v for v in json.loads(video_plan_path.read_text())}
        if video_plan_path.exists()
        else {}
    )
    sources, source_meta, source_info = _load_verified_sources(manifest, original_hashes)
    _verify_episode_order(manifest, source_meta, provenance)
    video_windows = {}
    same_video_checks = set()
    for episode, provenance_row in zip(episodes, provenance, strict=True):
        source_index, source_episode_index = (
            provenance_row["source_index"],
            provenance_row["source_episode_index"],
        )
        original = source_meta[source_index][source_episode_index]
        selected = sample_indices(
            original["length"],
            source_info[source_index]["fps"],
            info["fps"],
            manifest["sources"][source_index].get("playback_fps"),
        )
        rows = data.slice(episode["dataset_from_index"], episode["length"])
        source_rows = (
            sources[source_index]
            .slice(original["dataset_from_index"], original["length"])
            .take(pa.array(selected))
        )
        assert provenance_row["episode_index"] == episode["episode_index"] and len(selected) == len(
            rows
        )
        np.testing.assert_array_equal(rows["frame_index"].to_numpy(), np.arange(len(rows)))
        np.testing.assert_array_equal(rows["episode_index"].to_numpy(), episode["episode_index"])
        np.testing.assert_array_equal(rows["source_index"].to_numpy(), source_index)
        np.testing.assert_array_equal(rows["source_episode_index"].to_numpy(), source_episode_index)
        np.testing.assert_array_equal(rows["source_frame_index"].to_numpy(), selected)
        np.testing.assert_allclose(
            rows["timestamp"].to_numpy(), np.arange(len(rows)) / info["fps"], atol=1e-5
        )
        for key in ["action", "observation.state"]:
            expected, clipped = convert_gripper(
                np.asarray(source_rows[key].to_pylist(), np.float32),
                manifest["sources"][source_index]["gripper_max_mm"],
                manifest["gripper_max_mm"],
            )
            np.testing.assert_array_equal(np.asarray(rows[key].to_pylist(), np.float32), expected)
            assert (
                clipped
                == provenance_row[
                    "clipped_action_frames" if key == "action" else "clipped_state_frames"
                ]
            )
        available = "intervention" in source_rows.column_names
        np.testing.assert_array_equal(rows["intervention_available"].to_numpy(), available)
        expected = (
            np.asarray(source_rows["intervention"].to_pylist()).reshape(-1)
            if available
            else np.zeros(len(rows), bool)
        )
        np.testing.assert_array_equal(rows["intervention"].to_numpy(), expected)
        assert episode["tasks"] == original["tasks"]
        for camera in CAMERAS:
            prefix = f"videos/{camera}"
            video = root / info["video_path"].format(
                video_key=camera,
                chunk_index=episode[prefix + "/chunk_index"],
                file_index=episode[prefix + "/file_index"],
            )
            assert video.exists()
            start, end = episode[prefix + "/from_timestamp"], episode[prefix + "/to_timestamp"]
            assert abs((end - start) * info["fps"] - len(rows)) < 1e-4
            video_windows.setdefault(video, []).append((start, end, len(rows)))
            operation = video_plan.get(str(video.relative_to(root)), {}).get("operation")
            if operation == "unchanged" or (
                not video_plan and source_info[source_index]["fps"] == info["fps"]
            ):
                source_camera = manifest["sources"][source_index]["cameras"][camera]
                source_video_prefix = f"videos/{source_camera}"
                original_video = Path(manifest["sources"][source_index]["root"]) / source_info[
                    source_index
                ]["video_path"].format(
                    video_key=source_camera,
                    chunk_index=original[source_video_prefix + "/chunk_index"],
                    file_index=original[source_video_prefix + "/file_index"],
                )
                assert (
                    start == original[source_video_prefix + "/from_timestamp"]
                    and end == original[source_video_prefix + "/to_timestamp"]
                )
                if (video, original_video) not in same_video_checks:
                    assert video.samefile(original_video) or _hash(video) == _hash(original_video)
                    same_video_checks.add((video, original_video))
    _verify_video_containers(root, info, video_windows)
    _verify_statistics(root, info, data)
    sampled_episodes, comparisons, max_error = _verify_sampled_images(
        root, samples, manifest, provenance, info, data, episodes, source_meta, source_info
    )
    report = dict(
        episodes=len(episodes),
        frames=len(data),
        fps=info["fps"],
        all_numeric_rows_match_source_transform=True,
        episode_shuffle_reproduced=True,
        all_non_quarantined_episodes_included_once=True,
        source_metadata_and_data_unchanged=True,
        quarantined_episodes=sum(
            len(s.get("quarantined_episodes", {})) for s in manifest["sources"]
        ),
        video_containers_checked=len(video_windows),
        unchanged_video_containers=len(same_video_checks),
        lerobot_episodes_sampled=sampled_episodes,
        image_comparisons=comparisons,
        max_image_mae=max_error,
        action_chunks_checked=40,
        stats_recomputed=True,
        limitations=[
            "Resampled video content checked at sampled frames, not every pixel.",
            "Passing these checks does not certify the physical calibration of the recordings or policy performance.",
        ],
    )
    _json(root / "meta/verification.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--samples", type=int, default=18)
    args = parser.parse_args()
    verify(args.dataset, args.samples)
