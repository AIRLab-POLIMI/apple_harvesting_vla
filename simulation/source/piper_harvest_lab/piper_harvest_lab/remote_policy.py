"""Run a policy in another interpreter when the Isaac process cannot import it.

X-VLA checkpoints trained with LeRobot 0.6.1 or later use the transformers-5
Florence2 (different weight names, Python 3.12, numpy 2): they cannot share a
process with Isaac Sim. ``load_remote_policy`` starts ``remote_policy_worker.py``
under ``PHL_REMOTE_POLICY_PYTHON`` and returns objects with the interface the
eval loop uses: ``policy.select_action``, ``policy.reset``, ``policy.config`` and
pass-through pre/post-processors (the worker runs the checkpoint's own ones).

``PHL_REMOTE_POLICY=always`` sends every checkpoint to the worker, not only those
X-VLA: a SmolVLA saved by LeRobot main then runs with the code it was trained with
instead of the installed release.
"""
from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from piper_harvest_lab.remote_policy_worker import recv_message, send_message

_WORKER = Path(__file__).with_name("remote_policy_worker.py")
REMOTE_PYTHON_ENV = "PHL_REMOTE_POLICY_PYTHON"
REMOTE_MODE_ENV = "PHL_REMOTE_POLICY"


def remote_requested() -> bool:
    """True when the run asks for every checkpoint in the worker (PHL_REMOTE_POLICY=always)."""
    mode = os.environ.get(REMOTE_MODE_ENV, "").strip().lower()
    if mode not in ("", "auto", "always"):
        raise RuntimeError(f"{REMOTE_MODE_ENV}={mode!r}: use 'always' (every checkpoint in the worker) or 'auto'")
    return mode == "always"


def needs_remote(pretrained_dir: str | os.PathLike[str], checkpoint_config: dict) -> bool:
    """True for X-VLA weights saved with the transformers-5 Florence2 layout."""
    if checkpoint_config.get("type") != "xvla":
        return False
    from safetensors import safe_open

    with safe_open(str(Path(pretrained_dir) / "model.safetensors"), framework="pt") as f:
        return any(k.startswith("model.vlm.multi_modal_projector.") for k in f.keys())


def _identity(x):
    return x


class RemotePolicy:
    """Client side of the worker: forwards every step, keeps nothing but the socket."""

    def __init__(self, pretrained_dir: str, device: str, python: str):
        parent, child = socket.socketpair()
        self._sock = parent
        self._proc = subprocess.Popen(
            [python, "-u", str(_WORKER), str(pretrained_dir), device, str(child.fileno())],
            pass_fds=(child.fileno(),),
        )
        child.close()
        header, _ = recv_message(self._sock)
        if not header.get("ok"):
            self.close()
            raise RuntimeError(f"remote policy worker failed to load {pretrained_dir}: {header.get('error')}\n"
                               f"{header.get('traceback', '')}")
        info = header["info"]
        self.info = info
        self.config = SimpleNamespace(
            type=info["type"], chunk_size=info["chunk_size"], n_action_steps=info["n_action_steps"], device=device,
            input_features={k: SimpleNamespace(shape=tuple(v)) for k, v in info["input_features"].items()},
            output_features={k: SimpleNamespace(shape=tuple(v)) for k, v in info["output_features"].items()},
        )
        print(f"[POLICY] remote worker pid {self._proc.pid}: {info['type']} with LeRobot {info['lerobot']} "
              f"({info['lerobot_file']}), chunk={info['chunk_size']}, action_steps={info['n_action_steps']}")

    def _call(self, header: dict, arrays: dict | None = None):
        send_message(self._sock, header, arrays)
        reply, out = recv_message(self._sock)
        if not reply.get("ok"):
            raise RuntimeError(f"remote policy worker: {reply.get('error')}\n{reply.get('traceback', '')}")
        return out

    def select_action(self, batch: dict) -> torch.Tensor:
        arrays = {}
        for k, v in batch.items():
            if k == "task":
                continue
            arrays[k] = (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
        task = batch.get("task", "")
        out = self._call({"cmd": "act", "task": task if isinstance(task, str) else task[0]}, arrays)
        return torch.from_numpy(out["action"])

    def queue_size(self) -> int | None:
        """Actions still queued in the worker's policy (0: the next select_action infers), None if unknown."""
        send_message(self._sock, {"cmd": "queue"})
        reply, _ = recv_message(self._sock)
        if not reply.get("ok"):
            raise RuntimeError(f"remote policy worker: {reply.get('error')}\n{reply.get('traceback', '')}")
        n = int(reply.get("n", -1))
        return None if n < 0 else n

    def begin_episode(self, seed: int) -> None:
        """Start of an episode: clear the worker's queue and processors and seed its sampling.

        The eval reseeds this process with the episode's inference seed before calling
        this, exactly as it does for an in-process policy; the worker gets the same seed,
        so every episode's noise depends only on its own seed, never on earlier episodes.
        """
        self._call({"cmd": "reset", "seed": int(seed),
                    "n_action_steps": self.config.n_action_steps, "chunk_size": self.config.chunk_size})

    def reset(self) -> None:
        """Soft reset inside an episode: clear queue and processors, keep the noise stream going.

        An in-process policy is not reseeded at a soft reset either.
        """
        self._call({"cmd": "reset", "seed": None,
                    "n_action_steps": self.config.n_action_steps, "chunk_size": self.config.chunk_size})

    def eval(self):
        return self

    def to(self, device):
        # release_policy_resources moves the policy to the CPU to free the GPU:
        # here that means shutting the worker down.
        if str(device) == "cpu":
            self.close()
        return self

    def close(self) -> None:
        proc, self._proc = getattr(self, "_proc", None), None
        if proc is None:
            return
        try:
            send_message(self._sock, {"cmd": "close"})
            recv_message(self._sock)
        except Exception:
            pass
        try:
            self._sock.close()
        finally:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def load_remote_policy(pretrained_dir: str, device: str):
    python = os.environ.get(REMOTE_PYTHON_ENV)
    if not python:
        why = (f"{REMOTE_MODE_ENV}=always asks for the worker" if remote_requested() else
               "it needs a newer LeRobot than the Isaac process can import (X-VLA with the transformers-5 Florence2)")
        raise RuntimeError(
            f"{pretrained_dir}: {why}. Set {REMOTE_PYTHON_ENV} to the python of an environment with the LeRobot "
            "the checkpoint was trained with, for example /path/to/lerobot-env/bin/python."
        )
    policy = RemotePolicy(pretrained_dir, device, python)
    return policy, _identity, _identity, policy.config
