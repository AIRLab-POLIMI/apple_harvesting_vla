#!/usr/bin/env python3
"""Merges several collections into a single dataset, to train one instead of two.

It serves to split a long collection into parallel halves: two collectors on the same
GPU produce more episodes per hour than one. The seeds must be different, or the two
halves make the same scenes and half the dataset is a duplicate.

Why `lerobot.datasets.aggregate.aggregate_datasets` alone is not enough: the
extra columns (`apple_bbox` and `apple_bbox_ego` are nested 5x5 matrices) make
the `pd.read_parquet` that function uses fail --
`AttributeError: 'PandasArrayExtensionDtype' object has no attribute 'v'`. Training
does not need them, so cleaned-up copies are merged and the originals stay
intact with `ego_audit` and the rest for the analyses.

    python scripts/collect/merge_collections.py outputs/collect/prod_A \
        outputs/collect/prod_B --out outputs/collect/merged
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq

# The columns training does not read and that break the merge. `target_idx` on its
# own breaks nothing, but without the two boxes it no longer has a referent.
UNUSED_COLUMNS = ("apple_bbox", "apple_bbox_ego", "target_idx")
# Copying the audits and the loose frames would double the space for nothing:
# they stay in the original collection, which is not touched.
DO_NOT_COPY = ("ego_audit", "failed_episodes", "images")


def strip_columns(src: Path, dst: Path, columns=UNUSED_COLUMNS) -> None:
    """Copies the collection without the columns the merge cannot digest."""
    # The videos are never rewritten (only the parquets in `data/` are touched),
    # so linking them instead of copying them saves the whole size of the
    # collection. The parquets stay real copies: `pq.write_table` below writes
    # in place, and on a link it would write inside the original collection.
    def _copy(a, b, *, follow_symlinks=True):
        if a.endswith(".mp4"):
            os.link(a, b)
            return b
        return shutil.copy2(a, b, follow_symlinks=follow_symlinks)

    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*DO_NOT_COPY),
                    copy_function=_copy)
    for path in glob.glob(str(dst / "data" / "*" / "*.parquet")):
        table = pq.read_table(path)
        kept = [c for c in table.schema.names if c not in columns]
        if len(kept) != len(table.schema.names):
            pq.write_table(table.select(kept), path)
    info = json.loads((dst / "meta" / "info.json").read_text())
    for c in columns:
        info.get("features", {}).pop(c, None)
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    drop_orphan_stats(dst, columns)


def drop_orphan_stats(root: Path, columns=UNUSED_COLUMNS) -> int:
    """Remove the statistics of the dropped columns.

    They do not prevent the dataset from opening, but the normaliser reads them: a
    statistic without its column is exactly the kind of inconsistency that then
    shows up far away, in training, as an error that says nothing about its own
    defect. Returns how many were removed.
    """
    removed = 0
    for name in ("stats.json", "stats_v2.json"):
        path = root / "meta" / name
        if not path.exists():
            continue
        stats = json.loads(path.read_text())
        for c in columns:
            if stats.pop(c, None) is not None:
                removed += 1
        path.write_text(json.dumps(stats, indent=2))
    return removed


def verify(root: Path, expected_episodes: int, expected_frames: int) -> None:
    """Check that the merged dataset opens, its counts add up and its samples read.

    Counts alone miss a wrong remapping of the videos, which only shows when a
    sample is read.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/merged", root=root)
    if len(ds) != expected_frames or ds.num_episodes != expected_episodes:
        raise SystemExit(
            f"wrong counts: {ds.num_episodes} episodes and {len(ds)} frames, "
            f"expected {expected_episodes} and {expected_frames}")
    for i in (0, len(ds) // 2, len(ds) - 1):
        ds[i]
    orphans = [k for k in ds.meta.stats if k not in ds.features]
    if orphans:
        raise SystemExit(f"orphan statistics left: {orphans}")
    print(f"  verified: {ds.num_episodes} episodes, {len(ds):,} frames, "
          f"read samples 0, {len(ds) // 2} and {len(ds) - 1}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("collections", nargs="+", help="folders to merge, in order")
    ap.add_argument("--out", required=True, help="merged dataset folder")
    ap.add_argument("--keep-copies", action="store_true",
                    help="keep the cleaned copies (to inspect them)")
    args = ap.parse_args(argv)

    if len(args.collections) < 2:
        ap.error("at least two collections are needed")
    out = Path(args.out)
    if out.exists():
        ap.error(f"{out} already exists")

    sources = [Path(r) for r in args.collections]
    expected_ep = expected_fr = 0
    for s in sources:
        info = json.loads((s / "meta" / "info.json").read_text())
        expected_ep += int(info["total_episodes"])
        expected_fr += int(info["total_frames"])
        print(f"  {s.name}: {info['total_episodes']} episodes, {info['total_frames']:,} frames")

    work = out.parent / f".{out.name}_copies"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    copies = []
    for s in sources:
        d = work / s.name
        print(f"  cleaning {s.name} ...")
        strip_columns(s, d)
        copies.append(d)

    from lerobot.datasets.aggregate import aggregate_datasets
    print("  merging ...")
    aggregate_datasets(
        repo_ids=[f"local/{c.name}" for c in copies],
        aggr_repo_id="local/merged",
        roots=copies,
        aggr_root=out,
    )
    verify(out, expected_ep, expected_fr)
    if not args.keep_copies:
        shutil.rmtree(work)
    print(f"  done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
