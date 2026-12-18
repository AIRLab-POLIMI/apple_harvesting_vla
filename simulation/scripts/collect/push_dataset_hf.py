#!/usr/bin/env python3
"""Uploads a collection to Hugging Face the way lerobot would register it.

`upload_large_folder` on its own just puts the files up: the version tag and the
card are missing. Without the tag `lerobot-train` refuses to open the dataset with
"Your dataset must be tagged with a codebase version", after downloading all of it.

This replicates what `LeRobotDataset.push_to_hub` does: repo, upload with the same
`ignore_patterns`, card, and tag taken from the dataset's `info.json` (not from the
installed lerobot's constant: if the two diverge the warning says so, instead of tagging
with the wrong version).

    python scripts/collect/push_dataset_hf.py outputs/collect/my_run \
        --repo_id <hf_user>/<dataset_name>
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RevisionNotFoundError


def upload(folder: Path, repo_id: str, private: bool = False, license_name: str = "apache-2.0",
           tag_extra: list[str] | None = None, include_failed: bool = False) -> str:
    info = json.loads((folder / "meta" / "info.json").read_text())
    version = info["codebase_version"]
    try:
        from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
        if CODEBASE_VERSION != version:
            print(f"[HF] WARNING: the dataset says {version}, the installed lerobot "
                  f"{CODEBASE_VERSION}. Using the dataset's.")
    except Exception:
        pass

    # lerobot excludes only images/; failed_episodes/ holds the collector's diagnostics and by
    # default stays out, but the dataset does not need it in any case.
    ignore = ["images/"] + ([] if include_failed else ["failed_episodes/"])

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    print(f"[HF] repo ready: {repo_id}", flush=True)
    api.upload_large_folder(repo_id=repo_id, repo_type="dataset",
                            folder_path=str(folder), ignore_patterns=ignore)
    print("[HF] files uploaded", flush=True)

    if (folder / "README.md").exists():
        print("[HF] card already in the folder, uploaded with the files")
    else:
      try:
        from lerobot.datasets.utils import create_lerobot_dataset_card
        card = create_lerobot_dataset_card(tags=tag_extra, dataset_info=info,
                                           license=license_name, repo_id=repo_id)
        card.push_to_hub(repo_id=repo_id, repo_type="dataset")
        print("[HF] card written", flush=True)
      except Exception as exc:                     # the card is useful, not indispensable
        print(f"[HF] card not written ({exc}); the dataset stays usable")

    # the tag must be redone: if it exists and points to an old commit, lerobot downloads it
    with contextlib.suppress(RevisionNotFoundError):
        api.delete_tag(repo_id, tag=version, repo_type="dataset")
    api.create_tag(repo_id, tag=version, repo_type="dataset")
    print(f"[HF] tag {version} created", flush=True)
    return f"https://huggingface.co/datasets/{repo_id}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--repo_id", required=True)
    p.add_argument("--private", action="store_true")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--tag", action="append", default=None, dest="tag_extra")
    p.add_argument("--with_failed", action="store_true",
                   help="also upload failed_episodes/ (diagnostics, excluded by default)")
    a = p.parse_args()
    print(upload(a.folder, a.repo_id, a.private, a.license, a.tag_extra, a.with_failed))


if __name__ == "__main__":
    main()
