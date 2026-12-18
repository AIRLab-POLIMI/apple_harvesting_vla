"""Policy worker for checkpoints the Isaac process cannot import.

Runs under another interpreter (for example a Python 3.12 venv with the LeRobot
the checkpoint was trained with) and serves the whole inference pipeline --
preprocessor, ``select_action``, postprocessor -- over a socket, so the model
runs with exactly the training code. Standard library, numpy and torch only on
the protocol side: the Isaac process and this one may have different numpy
majors, so arrays travel as raw bytes with a JSON header, never pickled.

    <python> remote_policy_worker.py <pretrained_dir> <device> <socket fd>
"""
from __future__ import annotations

import json
import socket
import struct
import sys

import numpy as np

_LEN = struct.Struct("!Q")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise EOFError("peer closed the policy socket")
        got += k
    return bytes(buf)


def send_message(sock: socket.socket, header: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    """Length-prefixed JSON header, then the raw C-order bytes of each array in header order."""
    arrays = arrays or {}
    header = dict(header)
    header["arrays"] = [{"name": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in arrays.items()]
    raw = json.dumps(header).encode()
    parts = [_LEN.pack(len(raw)), raw]
    for v in arrays.values():
        data = np.ascontiguousarray(v).tobytes()
        parts += [_LEN.pack(len(data)), data]
    sock.sendall(b"".join(parts))


def recv_message(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    header = json.loads(_recv_exact(sock, _LEN.unpack(_recv_exact(sock, _LEN.size))[0]))
    arrays = {}
    for spec in header.pop("arrays", []):
        data = _recv_exact(sock, _LEN.unpack(_recv_exact(sock, _LEN.size))[0])
        arrays[spec["name"]] = np.frombuffer(data, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
    return header, arrays


def _describe(policy, config) -> dict:
    import lerobot

    return {
        "type": str(config.type),
        "chunk_size": int(getattr(config, "chunk_size", 0) or 0),
        "n_action_steps": int(getattr(config, "n_action_steps", 0) or 0),
        "input_features": {k: list(v.shape) for k, v in config.input_features.items()},
        "output_features": {k: list(v.shape) for k, v in config.output_features.items()},
        "lerobot": getattr(lerobot, "__version__", "?"),
        "lerobot_file": lerobot.__file__,
    }


def _set_steps(policy, n_action_steps: int | None, chunk_size: int | None) -> None:
    for cfg in (policy.config, getattr(getattr(policy, "model", None), "config", None)):
        if cfg is None:
            continue
        if n_action_steps and hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = int(n_action_steps)
        if chunk_size and hasattr(cfg, "chunk_size"):
            cfg.chunk_size = int(chunk_size)


def serve(pretrained_dir: str, device: str, sock: socket.socket) -> None:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(pretrained_dir)
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(pretrained_dir, config=config)
    policy.eval()
    policy.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=pretrained_dir,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    send_message(sock, {"ok": True, "info": _describe(policy, config)})
    while True:
        try:
            header, arrays = recv_message(sock)
        except EOFError:
            return
        cmd = header.get("cmd")
        try:
            if cmd == "act":
                batch = {k: torch.from_numpy(v) for k, v in arrays.items()}
                batch["task"] = header["task"]
                with torch.inference_mode():
                    action = postprocessor(policy.select_action(preprocessor(batch)))
                if isinstance(action, dict):
                    action = action.get("action", action.get("actions"))
                send_message(sock, {"ok": True}, {"action": action.detach().to("cpu", torch.float32).numpy()})
            elif cmd == "reset":
                if header.get("seed") is not None:
                    # the Isaac process seeds per scene; this is that seed, so the
                    # flow-matching noise follows the scene as it would in-process
                    torch.manual_seed(int(header["seed"]))
                _set_steps(policy, header.get("n_action_steps"), header.get("chunk_size"))
                policy.reset()
                preprocessor.reset()
                postprocessor.reset()
                send_message(sock, {"ok": True})
            elif cmd == "queue":
                # actions left in the policy's queue: 0 means the next "act" runs the model
                queue = (getattr(policy, "_queues", None) or {}).get("action")
                send_message(sock, {"ok": True, "n": -1 if queue is None else len(queue)})
            elif cmd == "close":
                send_message(sock, {"ok": True})
                return
            else:
                send_message(sock, {"ok": False, "error": f"unknown command {cmd!r}"})
        except Exception as exc:  # the client re-raises it with the worker's message
            import traceback

            send_message(sock, {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()})


def main(argv: list[str]) -> int:
    pretrained_dir, device, fd = argv[1], argv[2], int(argv[3])
    sock = socket.socket(fileno=fd)
    try:
        serve(pretrained_dir, device, sock)
    except Exception as exc:
        import traceback

        try:
            send_message(sock, {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()})
        except Exception:
            pass
        raise
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
