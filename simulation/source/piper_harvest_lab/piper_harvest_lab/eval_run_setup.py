"""Isaac-free safety checks for evaluator output and resume inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


MANIFEST_NAME = "run_manifest.json"
MANIFEST_VERSION = 1


def validate_moving_apple_name(name: str, scenes: list[dict[str, Any]]) -> None:
    """Reject a moving-target selector that cannot match any loaded apple."""
    if name == "all":
        return
    apple_names = sorted({
        str(apple_name)
        for scene in scenes
        for apple_name in scene.get("apple_names", [])
    })
    if name not in apple_names:
        allowed = ["all", *apple_names]
        raise ValueError(
            f"moving_apple_name received {name!r}; allowed values for the "
            f"loaded scenes are {allowed}"
        )


def scene_file_output_key(scene_file: str | os.PathLike) -> str:
    path = Path(scene_file)
    parent = path.parent.name.strip() or "scenes"
    return f"{parent}__{path.stem}"


def checkpoint_output_key(checkpoint: str | os.PathLike) -> tuple[str, str]:
    path = Path(checkpoint)
    parent = path.parent
    policy_name = parent.parent.name if parent.name == "checkpoints" else parent.name
    return policy_name, path.name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_fingerprint(path: str | os.PathLike) -> dict[str, Any]:
    root = Path(path).expanduser().resolve()
    files = []
    for candidate in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = candidate.stat()
        files.append({
            "path": candidate.relative_to(root).as_posix(),
            "size": stat.st_size,
            "sha256": _sha256_file(candidate),
        })
    return {"path": str(root), "files": files}


def build_eval_manifest(
    *,
    checkpoints: list[str],
    scene_files: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build a deterministic identity for every input that affects a run."""
    scenes = []
    for raw_path in scene_files:
        path = Path(raw_path).expanduser().resolve()
        scenes.append({"path": str(path), "sha256": _sha256_file(path)})
    return {
        "manifest_version": MANIFEST_VERSION,
        "checkpoints": [_checkpoint_fingerprint(path) for path in checkpoints],
        "scene_files": scenes,
        "config": config,
    }


def prepare_eval_output(
    output_dir: str | os.PathLike,
    *,
    resume: bool,
    manifest: dict[str, Any],
) -> Path:
    """Create a fresh output root, or validate an exact resume manifest.

    ``resume`` on a directory that does not exist yet starts a fresh run
    instead of failing: a long battery is meant to be driven by re-issuing one
    command with ``--time_budget_s --resume`` until the grid is full, and the
    first of those invocations has nothing to resume from.
    """
    root = Path(output_dir).expanduser().resolve()
    manifest_path = root / MANIFEST_NAME

    if root.exists() and not root.is_dir():
        raise RuntimeError(f"Eval output path exists and is not a directory: {root}")

    starting_fresh = not resume or not root.exists() or not any(root.iterdir())
    if starting_fresh:
        try:
            if not resume and root.exists() and any(root.iterdir()):
                raise RuntimeError(
                    f"Eval output directory is already populated: {root}. "
                    "Choose an empty directory or pass --resume for the exact same run."
                )
            root.mkdir(parents=True, exist_ok=True)
            with manifest_path.open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, sort_keys=True)
                stream.write("\n")
        except OSError as exc:
            raise RuntimeError(f"Cannot prepare eval output directory {root}: {exc}") from exc
        return root

    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            previous = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot resume eval safely: {manifest_path} is missing or invalid: {exc}"
        ) from exc
    if previous != manifest:
        changed = [
            key for key in ("checkpoints", "scene_files", "config")
            if previous.get(key) != manifest.get(key)
        ]
        if previous.get("manifest_version") != manifest.get("manifest_version"):
            changed.insert(0, "manifest_version")
        raise RuntimeError(
            "Cannot resume eval because the run inputs differ from the saved manifest: "
            + ", ".join(changed or ["manifest"])
        )
    return root
