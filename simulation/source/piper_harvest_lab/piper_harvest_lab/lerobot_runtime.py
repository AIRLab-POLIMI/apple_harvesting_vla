"""Supported LeRobot runtime and policy-checkpoint contract.

This module uses only the Python standard library so entry points can reject
unsupported checkpoints before launching Isaac Sim.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path


LEROBOT_VERSION = "0.4.4"
SUPPORTED_POLICY_TYPE = "smolvla"
# X-VLA loads through the same installed LeRobot tree, except checkpoints trained
# with a LeRobot whose X-VLA uses the transformers-5 Florence2: those run in a
# worker process (remote_policy.py; see docs/installation.md).
# ACT and Diffusion Policy are the vision-only baselines (no language, no VLM),
# trained with the same installed LeRobot on the same dataset as the SmolVLA
# reference; they need no tokenizer and no prompt.
BASELINE_POLICY_TYPES = frozenset({"act", "diffusion"})
SUPPORTED_POLICY_TYPES = frozenset({SUPPORTED_POLICY_TYPE, "xvla"}) | BASELINE_POLICY_TYPES
_SUPPORTED_DESCRIPTION = "standard SmolVLA and X-VLA checkpoints (plus the ACT and Diffusion baselines)"

REASONING_UNSUPPORTED_MESSAGE = (
    "Unsupported checkpoint: this runtime supports standard, non-reasoning "
    f"SmolVLA checkpoints with LeRobot {LEROBOT_VERSION}."
)

_UNSUPPORTED_POLICY_TYPES = frozenset({"rlt", "pi05"})


def checkpoint_pretrained_dir(checkpoint_path: str | os.PathLike[str]) -> Path:
    """Resolve either a checkpoint wrapper or a direct pretrained directory."""
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    nested = checkpoint / "pretrained_model"
    if (nested / "config.json").is_file():
        return nested
    if (checkpoint / "config.json").is_file():
        return checkpoint
    raise FileNotFoundError(
        f"Checkpoint has no config.json at {nested / 'config.json'} or "
        f"{checkpoint / 'config.json'}."
    )


def validate_release_checkpoint_config(
    checkpoint_config: dict[str, object],
    *,
    checkpoint: str | os.PathLike[str] | None = None,
) -> None:
    """Reject every checkpoint outside the supported SmolVLA / X-VLA / ACT / Diffusion runtime."""
    checkpoint_type = checkpoint_config.get("type")
    location = f" {str(checkpoint)!r}" if checkpoint is not None else ""

    if checkpoint_type == SUPPORTED_POLICY_TYPE and bool(checkpoint_config.get("enable_reasoning")):
        raise RuntimeError(REASONING_UNSUPPORTED_MESSAGE)

    if checkpoint_type in _UNSUPPORTED_POLICY_TYPES:
        raise RuntimeError(
            f"Unsupported checkpoint type {checkpoint_type!r}{location}. "
            f"This runtime supports only {_SUPPORTED_DESCRIPTION} "
            f"with LeRobot {LEROBOT_VERSION}."
        )

    if checkpoint_type not in SUPPORTED_POLICY_TYPES:
        raise RuntimeError(
            f"Unsupported checkpoint type {checkpoint_type!r}{location}: this runtime "
            f"supports only {_SUPPORTED_DESCRIPTION} with LeRobot {LEROBOT_VERSION}."
        )

    if bool(checkpoint_config.get("use_peft")):
        raise RuntimeError(
            f"Unsupported PEFT checkpoint{location}: this runtime "
            f"supports only full, non-PEFT checkpoints with LeRobot {LEROBOT_VERSION}."
        )


def preflight_checkpoint(checkpoint_path: str | os.PathLike[str]) -> dict[str, object]:
    """Read and validate a checkpoint without importing torch or starting Isaac."""
    pretrained_dir = checkpoint_pretrained_dir(checkpoint_path)
    with (pretrained_dir / "config.json").open("r", encoding="utf-8") as stream:
        checkpoint_config = json.load(stream)
    validate_release_checkpoint_config(checkpoint_config, checkpoint=pretrained_dir)
    if (pretrained_dir / "adapter_config.json").exists():
        raise RuntimeError(
            f"Unsupported PEFT checkpoint {str(pretrained_dir)!r}: this runtime "
            f"supports only full, non-PEFT checkpoints with LeRobot {LEROBOT_VERSION}."
        )
    return checkpoint_config


def sort_checkpoint_dirs(checkpoint_dirs: list[str]) -> list[str]:
    """Sort checkpoint directories by the first numeric step in their name."""
    def _extract_step(path: str) -> int:
        match = re.search(r"(\d+)", os.path.basename(path.rstrip("/")))
        return int(match.group(1)) if match else 0

    return sorted(checkpoint_dirs, key=_extract_step)


def expand_checkpoint_arg(path: str) -> list[str]:
    """Expand a checkpoint path or a directory containing checkpoints."""
    candidate = Path(path).expanduser().resolve()
    try:
        checkpoint_pretrained_dir(candidate)
    except FileNotFoundError:
        pass
    else:
        return [str(candidate)]

    if candidate.is_dir():
        subdirs: list[str] = []
        for entry in candidate.iterdir():
            if not entry.is_dir():
                continue
            try:
                checkpoint_pretrained_dir(entry)
            except FileNotFoundError:
                continue
            subdirs.append(str(entry))
        if subdirs:
            return sort_checkpoint_dirs(subdirs)

    raise FileNotFoundError(f"No valid checkpoint(s) found at: {candidate}")


def preflight_checkpoint_args(checkpoint_args: list[str]) -> list[str]:
    """Expand and validate all CLI checkpoint arguments before Isaac boots."""
    checkpoints: list[str] = []
    for checkpoint_arg in checkpoint_args:
        checkpoints.extend(expand_checkpoint_arg(checkpoint_arg))
    for checkpoint in checkpoints:
        preflight_checkpoint(checkpoint)
    return checkpoints


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def guard_lerobot_runtime() -> Path:
    """Require the installed LeRobot tree named by LEROBOT_VERSION, and reject mixed imports.

    The distribution metadata defines the only allowed package root. Every
    currently loaded ``lerobot`` module must have ``__file__`` under that root;
    this catches source checkouts, namespace recomposition, and mixed trees.
    """
    try:
        distribution = importlib.metadata.distribution("lerobot")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"LeRobot {LEROBOT_VERSION} is required but no installed 'lerobot' "
            "distribution was found."
        ) from exc

    allowed = {LEROBOT_VERSION}
    extra = os.environ.get("PHL_LEROBOT_VERSION_ALLOW", "")
    allowed.update(v.strip() for v in extra.replace(",", " ").split() if v.strip())
    if distribution.version not in allowed:
        raise RuntimeError(
            f"Unsupported LeRobot version {distribution.version!r}: this release requires "
            f"exactly lerobot=={LEROBOT_VERSION}. Set PHL_LEROBOT_VERSION_ALLOW to opt a "
            f"different version in for one run (the single-tree checks below still apply)."
        )
    if distribution.version != LEROBOT_VERSION:
        # Loud on purpose: this line stamps every log, so a result is never silently
        # attributed to the release version when it was produced by another one.
        print(
            f"[LEROBOT] NON-RELEASE VERSION IN USE: {distribution.version} "
            f"(release is {LEROBOT_VERSION}) via PHL_LEROBOT_VERSION_ALLOW",
            flush=True,
        )

    installed_root = Path(distribution.locate_file("lerobot")).resolve()
    if not installed_root.is_dir():
        raise RuntimeError(
            f"Installed LeRobot package root does not exist: {installed_root}."
        )

    lerobot = importlib.import_module("lerobot")
    package_file = getattr(lerobot, "__file__", None)
    if not package_file:
        raise RuntimeError(
            "Loaded 'lerobot' has no __file__; namespace/dynamic packages are not supported."
        )

    package_paths = [Path(path).resolve() for path in getattr(lerobot, "__path__", ())]
    if package_paths != [installed_root]:
        raise RuntimeError(
            "LeRobot runtime source mismatch: expected the installed distribution root "
            f"{installed_root}, loaded package paths are {package_paths}."
        )

    mismatches: list[str] = []
    for module_name, module in sorted(sys.modules.items()):
        if module_name != "lerobot" and not module_name.startswith("lerobot."):
            continue
        module_file = getattr(module, "__file__", None)
        if not module_file:
            # LeRobot contains a few PEP 420 namespace packages (for
            # example lerobot.utils). They legitimately have no __file__, so
            # validate every namespace search path against the same root.
            namespace_paths = [
                Path(path).resolve() for path in getattr(module, "__path__", ())
            ]
            if namespace_paths and all(
                _is_within(path, installed_root) for path in namespace_paths
            ):
                continue
            mismatches.append(
                f"{module_name}=<no __file__; paths={namespace_paths}>"
            )
            continue
        resolved_file = Path(module_file).resolve()
        if not _is_within(resolved_file, installed_root):
            mismatches.append(f"{module_name}={resolved_file}")

    if mismatches:
        details = ", ".join(mismatches)
        raise RuntimeError(
            "LeRobot runtime source mismatch: every loaded lerobot module must come from "
            f"the installed {LEROBOT_VERSION} tree {installed_root}; found {details}."
        )

    return installed_root
