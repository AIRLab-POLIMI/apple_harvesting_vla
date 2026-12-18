"""Load a standard SmolVLA or X-VLA checkpoint on the installed LeRobot 0.4.4.

X-VLA checkpoints saved with the transformers-5 Florence2 layout, which this
process cannot import, run in a worker process instead (``remote_policy``).

The ACT and Diffusion Policy baselines load through the same path: no
tokenizer, no prompt, the camera names of the dataset (ego, front) and the
processors saved with the checkpoint.

Research runtimes (reasoning SmolVLA, RLT, PI05), PEFT chains, source tree
fallbacks, and dynamic package registration are deliberately unsupported.
The CLI preflight in :mod:`piper_harvest_lab.lerobot_runtime` rejects those
checkpoints before Isaac starts; this loader repeats the check for direct API
callers.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import tempfile
from dataclasses import fields

import torch

from piper_harvest_lab.lerobot_runtime import (
    checkpoint_pretrained_dir,
    expand_checkpoint_arg,
    guard_lerobot_runtime,
    preflight_checkpoint,
    sort_checkpoint_dirs,
)


# ---------------------------------------------------------------------------
# CUDA memory management
# ---------------------------------------------------------------------------

def cleanup_cuda_memory():
    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    torch.cuda.empty_cache()
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass


def release_policy_resources(policy, preprocessor, postprocessor):
    if policy is not None:
        try:
            policy.to("cpu")
        except Exception:
            pass
    policy = None
    preprocessor = None
    postprocessor = None
    cleanup_cuda_memory()
    return policy, preprocessor, postprocessor


# ---------------------------------------------------------------------------
# SmolVLA config loading
# ---------------------------------------------------------------------------

def _repair_nonportable_smolvla_vlm_path(
    checkpoint_config: dict[str, object], pretrained_dir: str
) -> None:
    """Replace a stale trainer-local VLM path with the saved Hub identity."""
    model_name = checkpoint_config.get("vlm_model_name")
    if not isinstance(model_name, str) or not os.path.isabs(model_name) or os.path.exists(model_name):
        return

    processor_path = os.path.join(pretrained_dir, "policy_preprocessor.json")
    try:
        with open(processor_path, "r", encoding="utf-8") as stream:
            processor_config = json.load(stream)
        tokenizer_config = next(
            step.get("config", {})
            for step in processor_config.get("steps", [])
            if step.get("registry_name") == "tokenizer_processor"
        )
    except Exception as exc:
        raise RuntimeError(
            f"SmolVLA config points to missing VLM path {model_name!r}, and the canonical "
            f"model identity could not be recovered from {processor_path}: {exc}"
        ) from exc

    canonical_name = tokenizer_config.get("tokenizer_name")
    policy_revision = checkpoint_config.get("vlm_revision")
    processor_revision = tokenizer_config.get("revision")
    if not isinstance(canonical_name, str) or os.path.isabs(canonical_name):
        raise RuntimeError(
            f"SmolVLA config points to missing VLM path {model_name!r}, but tokenizer_name "
            f"is not a canonical Hub id: {canonical_name!r}."
        )
    if policy_revision and processor_revision != policy_revision:
        raise RuntimeError(
            "Cannot repair non-portable SmolVLA VLM path because policy/processor revisions "
            f"differ: {policy_revision!r} != {processor_revision!r}."
        )

    checkpoint_config["vlm_model_name"] = canonical_name
    print(
        f"[POLICY] Replaced missing training-local VLM path {model_name!r} with "
        f"{canonical_name!r} at revision {policy_revision or processor_revision!r}."
    )


def _bundled_tokenizer_override(pretrained_dir: str) -> dict | None:
    """Point ``tokenizer_processor`` at the tokenizer the checkpoint carries.

    LeRobot 0.6 saves the tokenizer inside the checkpoint and writes a *relative*
    ``tokenizer_name`` (literally ``"tokenizer"``). An older runtime reads that as a
    Hub repo id and dies on a 404. When a directory of that name really sits next to
    the weights, resolve it to an absolute path instead; otherwise leave it alone, so
    a genuine Hub id still loads from the Hub.
    """
    processor_path = os.path.join(pretrained_dir, "policy_preprocessor.json")
    try:
        with open(processor_path, "r", encoding="utf-8") as stream:
            processor_config = json.load(stream)
        tokenizer_config = next(
            step.get("config", {})
            for step in processor_config.get("steps", [])
            if step.get("registry_name") == "tokenizer_processor"
        )
    except Exception:
        return None

    name = tokenizer_config.get("tokenizer_name")
    if not isinstance(name, str) or os.path.isabs(name):
        return None
    local_dir = os.path.join(pretrained_dir, name)
    if not os.path.isdir(local_dir):
        return None

    print(f"[POLICY] tokenizer_name {name!r} resolved to the bundled {local_dir}")
    return {"tokenizer_processor": {"tokenizer_name": local_dir}}


def _device_processor_override(pretrained_dir: str, device: str) -> dict | None:
    """Send the preprocessor's tensors to the device the policy is loaded on.

    The checkpoint saves the training device in its ``device_processor`` step
    (``"cuda"``). Loading the policy on another device (``device="cpu"``, for
    example) would leave the inputs on cuda and the weights on cpu.
    Only a step that exists and disagrees is overridden, so a cuda eval of a
    cuda checkpoint is unchanged.
    """
    processor_path = os.path.join(pretrained_dir, "policy_preprocessor.json")
    try:
        with open(processor_path, "r", encoding="utf-8") as stream:
            processor_config = json.load(stream)
    except Exception:
        return None
    for step in processor_config.get("steps", []):
        if step.get("registry_name") != "device_processor":
            continue
        if str(step.get("config", {}).get("device")) == str(device):
            return None
        return {"device_processor": {"device": str(device)}}
    return None


def _literal_field_names(config_cls) -> set[str]:
    """Return dataclass fields typed as ``typing.Literal``."""
    import typing

    try:
        hints = typing.get_type_hints(config_cls)
    except Exception:
        hints = {field.name: field.type for field in fields(config_cls)}

    names: set[str] = set()
    for field in fields(config_cls):
        field_type = hints.get(field.name, field.type)
        if typing.get_origin(field_type) is typing.Literal:
            names.add(field.name)
    return names


def _load_policy_config(
    policy_cls,
    checkpoint_config: dict[str, object],
    pretrained_dir: str,
    device: str,
):
    """Parse a saved policy config against the installed release's dataclass."""
    import draccus
    from lerobot.policies.pretrained import PreTrainedConfig

    config_cls = getattr(policy_cls, "config_class", None)
    if config_cls is None:
        config = PreTrainedConfig.from_pretrained(pretrained_dir)
        config.device = device
        return config

    try:
        allowed = {field.name for field in fields(config_cls)}
    except TypeError:
        config = PreTrainedConfig.from_pretrained(pretrained_dir)
        config.device = device
        return config

    raw = dict(checkpoint_config)
    raw.pop("type", None)
    filtered = {key: value for key, value in raw.items() if key in allowed}
    dropped = sorted(key for key in raw if key not in allowed)

    literal_names = _literal_field_names(config_cls)
    literal_values = {name: filtered.pop(name) for name in literal_names if name in filtered}

    with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as tmp:
        json.dump(filtered, tmp)
        tmp_path = tmp.name

    try:
        with draccus.config_type("json"):
            config = draccus.parse(config_cls, tmp_path, args=[])
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    for name, value in literal_values.items():
        setattr(config, name, value)

    config.device = device
    if dropped:
        print(
            f"[POLICY] Ignoring unsupported config keys for {config_cls.__name__}: "
            f"{', '.join(dropped)}"
        )
    return config


# ---------------------------------------------------------------------------
# Policy state mode inference
# ---------------------------------------------------------------------------

def _infer_policy_state_mode(
    pretrained_dir: str, checkpoint_config: dict[str, object]
) -> tuple[str, str]:
    """Infer the policy proprio mode from saved processor metadata."""
    def _mode_from_state_dim(dim: int | None) -> tuple[str, str] | None:
        if dim == 11:
            return "ee_rot6d", "observation.state dim=11"
        if dim == 8:
            return "joint", "observation.state dim=8"
        return None

    action_shape = (
        checkpoint_config.get("output_features", {})
        .get("action", {})
        .get("shape", [])
    )
    action_dim = int(action_shape[0]) if action_shape else 0
    fallback = (
        ("ee_rot6d", f"fallback action_dim={action_dim}")
        if action_dim == 10
        else ("joint", f"fallback action_dim={action_dim}")
    )

    preprocessor_path = os.path.join(pretrained_dir, "policy_preprocessor.json")
    if not os.path.exists(preprocessor_path):
        return fallback

    try:
        with open(preprocessor_path, "r", encoding="utf-8") as stream:
            preprocessor_config = json.load(stream)
    except Exception as exc:
        print(f"[POLICY] WARNING: failed to read policy_preprocessor.json: {exc}")
        return fallback

    feature_dim = None
    state_file_path = None
    for step in preprocessor_config.get("steps", []):
        if step.get("registry_name") != "normalizer_processor":
            continue
        features_config = step.get("config", {}).get("features", {})
        shape = features_config.get("observation.state", {}).get("shape", [])
        if shape:
            try:
                feature_dim = int(shape[0])
            except Exception:
                feature_dim = None
        state_file = step.get("state_file")
        if isinstance(state_file, str) and state_file:
            state_file_path = os.path.join(pretrained_dir, state_file)
        break

    if state_file_path and os.path.exists(state_file_path):
        try:
            from safetensors import safe_open

            with safe_open(state_file_path, framework="pt") as checkpoint:
                stats_dim = None
                for key in (
                    "observation.state.mean",
                    "observation.state.max",
                    "observation.state.q50",
                ):
                    if key in checkpoint.keys():
                        tensor = checkpoint.get_tensor(key)
                        if tensor.ndim >= 1:
                            stats_dim = int(tensor.shape[0])
                            break
            if feature_dim is not None and stats_dim is not None and feature_dim != stats_dim:
                print(
                    "[POLICY] WARNING: checkpoint preprocessor metadata mismatch: "
                    f"feature shape says observation.state dim={feature_dim}, "
                    f"but saved stats say dim={stats_dim}"
                )
            inferred = _mode_from_state_dim(stats_dim)
            if inferred is not None:
                return inferred[0], f"preprocessor stats {inferred[1]}"
        except Exception as exc:
            print(f"[POLICY] WARNING: failed to inspect preprocessor stats: {exc}")

    inferred = _mode_from_state_dim(feature_dim)
    if inferred is not None:
        return inferred[0], f"preprocessor features {inferred[1]}"
    return fallback


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_policy(checkpoint_path: str, device: str = "cuda"):
    """Load a full SmolVLA (non-reasoning), X-VLA, ACT or Diffusion checkpoint and its processors."""
    checkpoint_config = preflight_checkpoint(checkpoint_path)
    pretrained_dir = str(checkpoint_pretrained_dir(checkpoint_path))
    print(f"[POLICY] Loading policy from {pretrained_dir}")

    _repair_nonportable_smolvla_vlm_path(checkpoint_config, pretrained_dir)
    policy_state_mode, state_mode_reason = _infer_policy_state_mode(
        pretrained_dir, checkpoint_config
    )
    print(f"[POLICY] Policy proprio mode = {policy_state_mode} ({state_mode_reason})")
    if policy_state_mode == "ee_rot6d":
        # 11-D state / 10-D action: xyz + the two rotation columns (ee_frame.rot6d)
        # + gripper. eval_policy reads the dimension back from the policy config and
        # switches its EE obs/action path to the 6-D form. QP-RTC's EE path does not.
        print("[POLICY] ee_rot6d checkpoint: 6-D orientation, handled by the EE runtime path")
    elif policy_state_mode != "joint":
        raise ValueError(
            f"This runtime supports joint-state and ee_rot6d checkpoints; got {policy_state_mode}"
        )

    from piper_harvest_lab.remote_policy import load_remote_policy, needs_remote, remote_requested

    if needs_remote(pretrained_dir, checkpoint_config):
        # Trained with a LeRobot whose X-VLA this process cannot import: run the
        # whole pipeline in a worker under that LeRobot (see remote_policy.py).
        print("[POLICY] checkpoint needs a newer LeRobot: running it in a remote worker")
        return load_remote_policy(pretrained_dir, device)
    if remote_requested():
        # PHL_REMOTE_POLICY=always: the checkpoint's own LeRobot in the worker, whatever its type
        print("[POLICY] PHL_REMOTE_POLICY=always: running the checkpoint in a remote worker")
        return load_remote_policy(pretrained_dir, device)

    guard_lerobot_runtime()
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    policy_type = str(checkpoint_config.get("type"))
    policy_cls = get_policy_class(policy_type)
    config = _load_policy_config(
        policy_cls, checkpoint_config, pretrained_dir, device
    )
    load_config = copy.deepcopy(config)
    load_config.device = "cpu"
    if getattr(load_config, "pretrained_backbone_weights", None) is not None:
        # ACT builds its ResNet with the torchvision ImageNet weights, which
        # model.safetensors then overwrites: building it without them avoids a
        # download (or a cache dependency) at eval time, same weights in the end.
        load_config.pretrained_backbone_weights = None

    policy = None
    try:
        policy = policy_cls.from_pretrained(
            pretrained_name_or_path=pretrained_dir,
            config=load_config,
            strict=False,
        )
        policy.eval()
        policy = policy.to(device)
        _pre_overrides = {
            **(_bundled_tokenizer_override(pretrained_dir) or {}),
            **(_device_processor_override(pretrained_dir, device) or {}),
        }
        preprocessor, postprocessor = make_pre_post_processors(
            config,
            pretrained_path=pretrained_dir,
            **({"preprocessor_overrides": _pre_overrides} if _pre_overrides else {}),
        )

        # Imports performed during construction must still belong to the one
        # installed LeRobot tree.
        guard_lerobot_runtime()

        chunk = getattr(policy.config, "chunk_size", None)
        action_steps = getattr(policy.config, "n_action_steps", None)
        print(
            f"[POLICY] Policy loaded: type={config.type}, "
            f"chunk={chunk}, action_steps={action_steps}"
        )
        return policy, preprocessor, postprocessor, config
    except Exception:
        policy, _, _ = release_policy_resources(policy, None, None)
        raise


__all__ = [
    "cleanup_cuda_memory",
    "expand_checkpoint_arg",
    "load_policy",
    "release_policy_resources",
    "sort_checkpoint_dirs",
]
