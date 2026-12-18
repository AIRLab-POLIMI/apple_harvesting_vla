#!/usr/bin/env python3
"""Lists the kept episodes in which an apple fell without being picked, with the dataset index.

Reads the OUTCOME rows of the collector log (`fallen_unpicked` non-empty and `keep=True`)
and takes the dataset index from `ego_audit/epNNNN.json` (`dataset_episode_index`),
or, when that is missing, from the counter of the SAVED row (1-based -> index = counter - 1).
With several collections in merge order it also prints the index in the merged dataset
(offset = sum of the `total_episodes` of the preceding collections, from meta/info.json).

    python scripts/collect/fallen_in_kept.py outputs/collect/prod_A outputs/collect/prod_B
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def fallen_in_kept(collection: Path) -> list[dict]:
    log = collection.with_suffix(".log")
    lines = open(log, errors="replace").read().splitlines()
    saved = {}
    for l in lines:
        m = re.match(r"\[EP (\d+)\] SAVED \((\d+)\).*?steps=(\d+)", l)
        if m:
            saved[int(m.group(1))] = (int(m.group(2)) - 1, int(m.group(3)))
    found = []
    for l in lines:
        m = re.match(r"\[EP (\d+)\] OUTCOME bucketed=(\S+) left_on_tree=(\d+) .*?fallen_unpicked=\[([^\]]*)\].*keep=(True|False)", l)
        if not m or m.group(5) != "True" or not m.group(4).strip():
            continue
        ep = int(m.group(1))
        audit = collection / "ego_audit" / f"ep{ep:04d}.json"
        idx = json.load(open(audit)).get("dataset_episode_index") if audit.exists() else None
        idx_saved, steps = saved.get(ep, (None, None))
        if idx is None:
            idx = idx_saved
        elif idx_saved is not None and idx != idx_saved:
            raise SystemExit(f"{collection.name} ep{ep}: ego_audit says {idx}, SAVED says {idx_saved}")
        found.append({"collection": collection.name, "ep": ep, "index": idx, "frame": steps,
                      "bucketed": m.group(2), "left_on_tree": int(m.group(3)),
                      "fallen": m.group(4).replace("'", "").replace(" ", "")})
    return found


def main(argv=None) -> int:
    collections = [Path(p) for p in (argv or sys.argv[1:])]
    if not collections:
        print(__doc__); return 2
    offset = 0
    rows = []
    for r in collections:
        info = json.loads((r / "meta" / "info.json").read_text())
        for f in fallen_in_kept(r):
            f["merged_index"] = offset + f["index"]
            rows.append(f)
            print(f"{f['collection']} ep{f['ep']:04d}  index {f['index']:4d}  merged {f['merged_index']:4d}  "
                  f"frame {f['frame']}  bucketed {f['bucketed']} left_on_tree={f['left_on_tree']} fallen={f['fallen']}")
        print(f"  ({r.name}: {info['total_episodes']} episodes in the dataset, merge offset {offset})")
        offset += int(info["total_episodes"])
    print("merged indices:", " ".join(str(f["merged_index"]) for f in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
