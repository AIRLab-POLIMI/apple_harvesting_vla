"""Fixed initial flow-matching noise for the eval.

SmolVLA starts every chunk from a Gaussian noise tensor that is normally redrawn for
each chunk. With ``--tune fixed_noise_path=<noise.pt>`` the eval always uses the same
tensor, passed to ``policy.select_action(batch, noise=...)`` (LeRobot uses it as the
starting ``x_t`` in ``sample_actions``). The policy weights do not change.

The tensor is one saved with ``torch.save``, with the checkpoint's shape
``(1, chunk_size, max_action_dim)``, for example (1, 40, 32) for a checkpoint with
chunk_size 40 and max_action_dim 32. SmolVLA only: other policies do not expose the noise and
are rejected before Isaac starts.

No Isaac (and no torch at module level), so the checks also run in the preflight,
before Isaac starts.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fixed_noise(path: str | Path):
    """Load the noise tensor on CPU and check its format. Returns (float32 tensor, sha256)."""
    import torch

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"fixed_noise_path: file not found: {path}")
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, torch.Tensor):
        raise TypeError(
            f"fixed_noise_path: {path} does not hold a torch.Tensor but {type(loaded).__name__}"
        )
    if loaded.ndim != 3 or loaded.shape[0] != 1:
        raise ValueError(
            f"fixed_noise_path: shape {tuple(loaded.shape)}, expected (1, chunk_size, max_action_dim)"
        )
    if not loaded.is_floating_point():
        raise TypeError(f"fixed_noise_path: dtype {loaded.dtype}, expected a float tensor")
    noise = loaded.detach().to(dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(noise).all()):
        raise ValueError(f"fixed_noise_path: {path} contains NaN or inf")
    return noise, sha256_file(path)


def expected_noise_shape(policy_config: dict) -> tuple[int, int, int]:
    """Noise shape that SmolVLA's ``sample_actions`` expects for this checkpoint."""
    policy_type = str(policy_config.get("type"))
    if policy_type != "smolvla":
        raise ValueError(
            f"fixed_noise_path applies to SmolVLA only; the checkpoint is of type {policy_type!r}"
        )
    try:
        return (1, int(policy_config["chunk_size"]), int(policy_config["max_action_dim"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "fixed_noise_path: the checkpoint config does not declare chunk_size and max_action_dim"
        ) from exc


def check_noise_for_checkpoint(noise_shape, pretrained_dir: str | Path) -> tuple[int, int, int]:
    """Torch-free preflight: the noise tensor must have the checkpoint's shape (config.json)."""
    with open(Path(pretrained_dir) / "config.json", encoding="utf-8") as stream:
        config = json.load(stream)
    expected = expected_noise_shape(config)
    if tuple(int(v) for v in noise_shape) != expected:
        raise ValueError(
            f"fixed_noise_path: the noise tensor has shape {tuple(noise_shape)}, the checkpoint "
            f"{pretrained_dir} expects {expected} (1, chunk_size, max_action_dim)"
        )
    return expected


def check_noise_for_policy(noise, policy) -> None:
    """The same check on the loaded policy, plus the select_action signature."""
    config = policy.config
    as_dict = {
        "type": getattr(config, "type", None),
        "chunk_size": getattr(config, "chunk_size", None),
        "max_action_dim": getattr(config, "max_action_dim", None),
    }
    expected = expected_noise_shape(as_dict)
    if tuple(noise.shape) != expected:
        raise ValueError(
            f"fixed_noise_path: the noise tensor has shape {tuple(noise.shape)}, the policy expects {expected}"
        )
    if "noise" not in inspect.signature(policy.select_action).parameters:
        raise RuntimeError(
            "fixed_noise_path: this policy does not expose select_action(..., noise=...)"
        )


def describe(noise, sha256: str) -> str:
    norm = math.sqrt(float((noise.double() ** 2).sum()))
    return (f"shape={tuple(noise.shape)} norm={norm:.3f} "
            f"mean={float(noise.mean()):+.4f} std={float(noise.std()):.4f} sha256={sha256}")


def select_action(policy, processed, noise=None):
    """``policy.select_action`` with the fixed noise when one is set.

    The tensor is cloned on every call: LeRobot uses it only when the action queue is
    empty (that is, at each new chunk), and no call can then modify the tensor seen by
    the next ones.
    """
    if noise is None:
        return policy.select_action(processed)
    return policy.select_action(processed, noise=noise.clone())
