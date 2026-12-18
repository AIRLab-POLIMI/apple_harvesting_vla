#!/usr/bin/env python3
"""Removes episodes from a LeRobot v3.0 dataset without re-encoding the videos.

Data and metadata go through the helpers of `lerobot.datasets.dataset_tools` (the same as
`delete_episodes`): `episode_index`, `index` and `task_index` renumbered contiguous,
`meta/episodes` rewritten with new `dataset_from_index`/`dataset_to_index`, `info.json`
and `stats.json` recomputed from the per-episode statistics. The video files instead stay
the original ones (hardlink, zero space): the removed episodes stay inside as segments
never referenced, and the kept ones' `from_timestamp`/`to_timestamp` pointers do not change.

Why not `delete_episodes` directly: it re-encodes every video file that contains a
removed episode with the SVT-AV1 defaults (CRF 35 instead of 30), which loses image quality.
Here the kept frames are the original bytes, so the PSNR is infinite by construction.

    python scripts/collect/exclude_episodes.py outputs/collect/merged \
        --out outputs/collect/merged_clean --episodes 261 443 675

To be used after `merge_collections.py` (the 5x5 `apple_bbox*` columns make the
helpers' `pd.read_parquet` fail): the indices are those of the merged dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


def exclude_episodes(src_root: Path, out_root: Path, episodes: list[int], repo_id: str = "local/without") -> None:
    from lerobot.datasets import dataset_tools as dt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    if out_root.exists():
        raise SystemExit(f"{out_root} already exists")
    src = LeRobotDataset("local/source", root=src_root)
    n = src.meta.total_episodes
    removed = sorted(set(int(e) for e in episodes))
    if any(e < 0 or e >= n for e in removed):
        raise SystemExit(f"indices outside [0, {n}): {removed}")
    kept = [i for i in range(n) if i not in removed]
    old_to_new = {old: new for new, old in enumerate(kept)}
    print(f"  source: {n} episodes, {len(src):,} frames; removing {len(removed)} -> {len(kept)}")

    dst_meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id, fps=src.meta.fps, features=src.meta.features,
        robot_type=src.meta.robot_type, root=out_root, use_videos=True)

    # Video: pointers copied as they are, files hardlinked (copy if the filesystem does not allow it).
    video_meta = {new: {} for new in old_to_new.values()}
    used_files = set()
    for old, new in old_to_new.items():
        ep = src.meta.episodes[old]
        for key in src.meta.video_keys:
            for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                video_meta[new][f"videos/{key}/{field}"] = ep[f"videos/{key}/{field}"]
            used_files.add((key, int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])))
    linked = copied = 0
    for key, chunk, file in sorted(used_files):
        rel = src.meta.video_path.format(video_key=key, chunk_index=chunk, file_index=file)
        s, d = src_root / rel, out_root / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(s, d); linked += 1
        except OSError:
            shutil.copy2(s, d); copied += 1
    print(f"  video: {len(used_files)} files referenced ({linked} hardlinks, {copied} copies), no re-encoding")

    data_meta = dt._copy_and_reindex_data(src, dst_meta, old_to_new)
    dt._copy_and_reindex_episodes_metadata(src, dst_meta, old_to_new, data_meta, video_meta)
    (out_root / "meta" / "excluded_episodes.json").write_text(json.dumps(
        {"source": str(src_root), "excluded": removed, "old_to_new": {str(k): v for k, v in old_to_new.items()}}, indent=1))


def verify(src_root: Path, out_root: Path, episodes: list[int]) -> None:
    """The new dataset opens, the counts add up, and the edge frames are identical to the source."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = LeRobotDataset("local/source", root=src_root)
    new = LeRobotDataset("local/without", root=out_root)
    removed = set(episodes)
    kept = [i for i in range(src.meta.total_episodes) if i not in removed]
    expected = sum(int(src.meta.episodes[i]["length"]) for i in kept)
    if new.num_episodes != len(kept) or len(new) != expected:
        raise SystemExit(f"wrong counts: {new.num_episodes} ep / {len(new)} frames, expected {len(kept)} / {expected}")
    orphans = [k for k in new.meta.stats if k not in new.features]
    if orphans:
        raise SystemExit(f"orphan statistics: {orphans}")
    differing = 0; n = 0
    for new_i, old_i in enumerate(kept):
        e = new.meta.episodes[new_i]; L = int(e["length"])
        if e["dataset_from_index"] != (new.meta.episodes[new_i - 1]["dataset_to_index"] if new_i else 0):
            raise SystemExit(f"dataset_from_index not contiguous at episode {new_i}")
        for rel in (0, L // 2, L - 1):
            a = new[e["dataset_from_index"] + rel]; b = src[src.meta.episodes[old_i]["dataset_from_index"] + rel]
            n += 1
            ok = (int(a["episode_index"]) == new_i and int(a["frame_index"]) == rel
                  and torch.equal(a["observation.state"], b["observation.state"]) and torch.equal(a["action"], b["action"])
                  and all(torch.equal(a[k], b[k]) for k in new.meta.video_keys))
            differing += (not ok)
    if differing:
        raise SystemExit(f"{differing}/{n} samples differ from the source")
    print(f"  verified: {new.num_episodes} episodes, {len(new):,} frames, {n} samples "
          "(start/middle/end of each episode) identical to the source, state+actions+2 cameras")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="LeRobot v3.0 dataset folder (already merged and cleaned)")
    ap.add_argument("--out", required=True, help="new dataset folder (same filesystem: the videos are hardlinked)")
    ap.add_argument("--episodes", type=int, nargs="+", required=True, help="indices (episode_index) to remove")
    args = ap.parse_args(argv)
    src, out = Path(args.dataset), Path(args.out)
    exclude_episodes(src, out, args.episodes)
    verify(src, out, args.episodes)
    print(f"  done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
