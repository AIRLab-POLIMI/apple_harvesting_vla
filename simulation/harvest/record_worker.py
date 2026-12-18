"""Recorder process: writes the frames it receives as a LeRobot dataset.

It runs under the Python of the LeRobot environment (see `harvest.worker`). Episodes of different environments overlap
in time, and a LeRobot dataset records one episode at a time, so each environment has its own dataset (a shard), with
videos encoded as the frames arrive; on close, LeRobot's own tool merges the shards into one dataset. The shards are
deleted once the merged dataset is verified to hold their episodes, frame for frame; a merge that fails or does not
match leaves them in place, with every episode saved.
"""
import json
import shutil
from pathlib import Path

from harvest.worker import receive, run, send


def shards_of(out: Path) -> Path:
    """Shards folder of the dataset `out`."""
    return out.with_name(out.name + "_shards")


def episodes(root: Path) -> tuple[int, int, list[int]]:
    """Episode count, frame count and per-episode frame counts of the dataset at `root`, from its metadata."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(root.name, root=root)
    return meta.total_episodes, meta.total_frames, list(meta.episodes["length"])


def whole_videos(shard):
    """Check that every video of the episode just saved has one frame per row: the LeRobot encoder drops a frame,
    with a warning and no error, when its queue stays full, and the images after the gap would shift to later rows."""
    episode = shard.meta.latest_episode
    rows = episode["length"][0]
    for key in shard.meta.video_keys:
        frames = (episode[f"videos/{key}/to_timestamp"][0] - episode[f"videos/{key}/from_timestamp"][0]) * shard.fps
        assert round(frames) == rows, f"{key}: {frames:.1f} frames for the {rows} rows of an episode"


def serve(sock, out: str, features: str, fps: str, num_envs: str, robot: str):
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out, features = Path(out), json.loads(features)
    for feature in features.values():
        feature["shape"] = tuple(feature["shape"])
    names = [f"env_{env:02d}" for env in range(int(num_envs))]
    roots = [shards_of(out) / name for name in names]
    shards = [LeRobotDataset.create(name, int(fps), features, root=root, robot_type=robot, streaming_encoding=True)
              for name, root in zip(names, roots)]
    send(sock, {"ok": True})
    while True:
        header, arrays = receive(sock)
        if header["cmd"] == "frames":       # no answer: the simulator does not wait for a frame to be written
            for row, (env, task) in enumerate(zip(header["envs"], header["tasks"])):
                shards[env].add_frame({"task": task, **{name: array[row].copy() for name, array in arrays.items()}})
        elif header["cmd"] == "save":
            for env in header["envs"]:
                shards[env].save_episode()
                whole_videos(shards[env])
            send(sock, {"ok": True})
        elif header["cmd"] == "discard":
            for env in header["envs"]:
                shards[env].clear_episode_buffer()
            send(sock, {"ok": True})
        else:
            assert header["cmd"] == "close", f"unknown request {header['cmd']!r}"
            for shard in shards:
                shard.finalize()
            used = [env for env, shard in enumerate(shards) if shard.meta.total_episodes]
            if used:
                aggregate_datasets([names[env] for env in used], out.name, roots=[roots[env] for env in used], aggr_root=out)
                parts = [episodes(roots[env]) for env in used]
                joined = (sum(p[0] for p in parts), sum(p[1] for p in parts), [n for p in parts for n in p[2]])
                assert episodes(out) == joined, f"{out} does not hold the episodes of {shards_of(out)}, which stay"
                shutil.rmtree(shards_of(out))
            return send(sock, {"ok": True, "episodes": sum(shards[env].meta.total_episodes for env in used),
                               "frames": sum(shards[env].meta.total_frames for env in used)})


if __name__ == "__main__":
    run(serve)
