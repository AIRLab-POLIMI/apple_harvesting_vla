"""Run a script of this repository under another Python, and exchange messages with it.

The simulator Python cannot import LeRobot, so the code that needs it (the policy, the recorder, the leader arm) runs
as a script under the Python of the LeRobot environment. The two processes exchange messages over a socket: a JSON
header followed by the raw bytes of its arrays, never a pickle, because the two Pythons have different numpy versions.
"""
import json
import os
import socket
import struct
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

LENGTH = struct.Struct("!Q")
REPOSITORY = Path(__file__).parents[1]
END_S = 600         # seconds within which a process that answered `close` must exit


def send(sock, header: dict, arrays: dict | None = None):
    """Send a header and named numpy arrays."""
    arrays = {name: np.ascontiguousarray(array) for name, array in (arrays or {}).items()}
    described = {**header, "arrays": [[name, str(a.dtype), list(a.shape)] for name, a in arrays.items()]}
    parts = [json.dumps(described).encode(), *(a.tobytes() for a in arrays.values())]
    sock.sendall(b"".join(LENGTH.pack(len(part)) + part for part in parts))


def receive(sock) -> tuple[dict, dict]:
    """Receive the next header and its arrays. Raises EOFError when the other side has closed."""
    def part() -> bytes:
        data = bytearray()
        for size in (LENGTH.size, None):
            size = size or LENGTH.unpack(bytes(data))[0]
            data = bytearray()
            while len(data) < size:
                chunk = sock.recv(size - len(data))
                if not chunk:
                    raise EOFError("the other side of the socket closed")
                data += chunk
        return bytes(data)

    header = json.loads(part())
    arrays = {name: np.frombuffer(part(), dtype=dtype).reshape(shape) for name, dtype, shape in header.pop("arrays")}
    return header, arrays


class Worker:
    """Simulator side: starts `script` under `python` and exchanges messages with it."""

    def __init__(self, python: str, script: Path, *arguments: str):
        ours, theirs = socket.socketpair()
        # put the repository on the script's path, so that it finds this module from any working directory; an empty
        # entry would also add the current directory
        path = os.pathsep.join(filter(None, [str(REPOSITORY), *os.environ.get("PYTHONPATH", "").split(os.pathsep)]))
        self.script, self._socket = Path(script), ours
        # separate session: Ctrl+C at the terminal stops only the simulator process, which then closes the worker (a
        # recorder finalizes its dataset); if the simulator dies, the worker exits when its socket closes (`run`)
        self._process = subprocess.Popen([python, "-B", "-u", str(script), str(theirs.fileno()), *arguments],
                                         pass_fds=(theirs.fileno(),), env={**os.environ, "PYTHONPATH": path},
                                         start_new_session=True)
        theirs.close()

    def tell(self, header: dict, arrays: dict | None = None):
        """Send a request that expects no answer."""
        try:
            send(self._socket, header, arrays)
        except BrokenPipeError:     # the process has exited: its last message gives the reason
            self.ask()

    def ask(self, header: dict | None = None, arrays: dict | None = None) -> tuple[dict, dict]:
        """Send a request, if any, and wait for the answer. A script failure raises an error here with its traceback."""
        if header is not None:
            self.tell(header, arrays)
        answer, got = receive(self._socket)
        if not answer["ok"]:
            raise RuntimeError(f"{self.script.name} failed:\n{answer['error']}")
        return answer, got

    def close(self, answer_s: float | None = 600) -> dict:
        """Ask the process to finish; return its answer once it has exited with code 0. Raise an error if it exits with
        another code, or if it does not answer within `answer_s` (None: no limit) or does not exit within END_S after
        that; then it is killed, so that it holds no GPU or file after the simulator process has gone."""
        self._socket.settimeout(answer_s)
        try:
            answer, _ = self.ask({"cmd": "close"})
            code = self._process.wait(timeout=END_S)
        except (TimeoutError, subprocess.TimeoutExpired) as late:
            self._process.kill()
            self._process.wait()
            raise TimeoutError(f"{self.script.name} did not close in time, and was killed: {late}") from None
        if code:
            raise RuntimeError(f"{self.script.name} answered close, then ended with code {code}")
        return answer


def run(serve):
    """Script side: run `serve(sock, *arguments)` on the socket passed at start. On failure, send the reason to the
    other side before exiting."""
    link = socket.socket(fileno=int(sys.argv[1]))
    try:
        serve(link, *sys.argv[2:])
    except EOFError:
        pass                # the simulator process exited first
    except Exception:
        send(link, {"ok": False, "error": traceback.format_exc()})
        raise
