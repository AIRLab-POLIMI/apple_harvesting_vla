#!/usr/bin/env python
"""Client for the cuRobo planning server -- importable from the Isaac collector.
The collector runs inside the live Isaac process, while this client spawns
``curobo_server.py`` as a separate process and communicates with it using
line-delimited JSON over pipes.

A separate *process* is mandatory; a separate *environment* is not. Once
``SimulationApp`` has started, Isaac's own bundled Warp (1.8.2, from
``isaacsim/extscache/omni.warp.core-*/``) shadows the pip-installed warp-lang
1.15.0 inside that process only -- Isaac never exports it on ``PYTHONPATH``.
Warp 1.8.2's ``wp.func()`` has no ``module=`` keyword, which cuRobo needs, so an
in-process import dies with ``TypeError: func() got an unexpected keyword
argument 'module'``. A freshly spawned child of the very same interpreter
resolves warp 1.15.0 from ``site-packages`` normally, which is why the planner
can live in the Isaac env and still run correctly as a subprocess.

Safety:
  - request_id: every request carries a monotonic id the server echoes; a response
    whose id != the request id is a stale late reply -> discarded.
  - bounded waits: one deadline covers the whole reply line, a partial line included;
    complete replies read ahead stay buffered, also after the child has exited.
  - on client_timeout the server may still be mid-plan, so the client restarts it (the
    session is considered dirty) rather than risk reading its late reply next time.
  - the child is always reaped: after a failed start, a restart and close().

    from curobo_client import CuroboClient
    cli = CuroboClient(jmap="identity")
    r = cli.plan(q_sim=[6], goal_tcp_pos=[3], goal_tcp_quat_wxyz=[4])
    f = cli.fk(q_sim=[6])           # TCP under both joint maps (precision test)
    cli.close()
"""
from __future__ import annotations

import importlib.util
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

# curobo_server.py lives next to this file (file-relative, never CWD-relative).
SERVER = str(Path(__file__).resolve().parent / "curobo_server.py")

CUROBO_PY_HELP = (
    "cuRobo planner interpreter not found. The Isaac env built by "
    "envs/setup_isaac_env.sh already contains cuRobo, so no extra environment "
    "is needed -- re-run that script to add it. To use a different interpreter "
    "instead, set PHL_CUROBO_PYTHON=<env>/bin/python (or pass "
    "--curobo_python <env>/bin/python)."
)


def _has_curobo(python_exe: str) -> bool:
    """Is cuRobo importable from ``python_exe``, without importing it here?

    ``find_spec`` only asks the finders where the package lives; it does not
    execute ``curobo/__init__.py``, so this stays safe to call from inside a
    live Isaac process (importing cuRobo there is exactly what breaks)."""
    if python_exe != sys.executable:
        return False
    try:
        return importlib.util.find_spec("curobo") is not None
    except Exception:
        return False


def resolve_curobo_python(explicit: str | None = None) -> str | None:
    """Resolve the Python interpreter that runs ``curobo_server.py`` as a
    subprocess (cuRobo must not be imported in the Isaac process -- see the
    module docstring for why the process, not the environment, is what matters).

    Order: explicit arg (CLI ``--curobo_python``) -> ``$PHL_CUROBO_PYTHON`` ->
    ``$CUROBO_PY`` -> the current interpreter when cuRobo is installed in
    it (the single-environment layout: one conda env, still two processes).
    Returns an executable interpreter path, or ``None`` when nothing resolves --
    the caller should print :data:`CUROBO_PY_HELP` and exit. The first configured
    path decides: one that is not an executable file (a directory, a text file) gives
    None, so the setup error is reported before Isaac boots instead of at Popen."""
    for cand in (explicit,
                 os.environ.get("PHL_CUROBO_PYTHON"),
                 os.environ.get("CUROBO_PY")):
        if not cand:
            continue
        path = Path(cand).expanduser()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    if _has_curobo(sys.executable):
        return sys.executable
    return None


class CuroboClient:
    def __init__(self, startup_timeout_s: float = 240.0,
                 stderr_log: str = "/tmp/curobo_server.err",
                 robot_cfg: str | None = None, jmap: str | None = None,
                 curobo_python: str | None = None, environment: dict | None = None):
        # Route explicit paths through the resolver too, so a wrong path gets
        # the friendly setup hint instead of a raw FileNotFoundError.
        self._py = resolve_curobo_python(curobo_python)
        if not self._py:
            raise RuntimeError(CUROBO_PY_HELP)
        # The server's environment: this process's, plus `environment` (variables for the
        # server alone, kept across restarts), then robot_cfg and jmap.
        self._env = dict(os.environ)
        self._env.update({str(key): str(value) for key, value in (environment or {}).items()})
        if robot_cfg:
            self._env["CUROBO_PIPER_CFG"] = robot_cfg
        if jmap:
            self._env["CUROBO_JMAP"] = jmap
        self.stderr_log = stderr_log
        self._startup = startup_timeout_s
        self._rid = 0
        self.proc = None
        self._errf = None
        self.ready = self._start()

    def _stop_process(self, *, graceful: bool = False) -> None:
        """Stop the server (asking it to shut down first when graceful) and reap it."""
        proc = self.proc
        if proc is None:
            return
        try:
            running = proc.poll() is None
        except Exception:
            running = True
        if running and graceful:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                pass
            try:
                running = proc.poll() is None
            except Exception:
                running = True
        if running:
            try:
                proc.kill()
            except Exception:
                pass
        # kill() does not reap: wait in every case, so restarts leave no zombie behind.
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        self.proc = None

    def _start(self):
        self._read_buffer = bytearray()
        if self._errf is None or self._errf.closed:
            self._errf = open(self.stderr_log, "w")
        try:
            self.proc = subprocess.Popen(
                [self._py, "-u", SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._errf, text=True, bufsize=1, env=self._env)
            ready = self._readline(self._startup)
            if not (isinstance(ready, dict) and ready.get("ready")):
                raise RuntimeError(f"cuRobo server not ready (see {self.stderr_log}); got {ready!r}")
            return ready
        except BaseException:
            self._stop_process()
            try:
                self._errf.close()
            except Exception:
                pass
            raise

    def restart(self):
        self._stop_process()
        if self._errf is None or self._errf.closed:
            self._errf = open(self.stderr_log, "w")
        self.ready = self._start()

    def _readline(self, timeout_s):
        """The next reply, or None at the deadline or at the end of the stream.

        Bytes are read from the pipe directly: select() only promises one readable byte,
        and a text readline() would then wait for the newline with no deadline. Replies
        read ahead stay in the buffer for the next call. A line that is not a JSON object
        is a bad_response."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            r, _, _ = select.select([self.proc.stdout], [], [], remaining)
            if not r:
                return None
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                return None
            self._read_buffer.extend(chunk)
        line, _, rest = self._read_buffer.partition(b"\n")
        self._read_buffer = bytearray(rest)
        try:
            response = json.loads(line)
            if isinstance(response, dict):
                return response
        except (ValueError, UnicodeDecodeError):
            pass
        return {"ok": False, "status": "bad_response", "raw": line[:200].decode("utf-8", errors="replace")}

    def _request(self, payload, read_timeout_s):
        if self.proc.poll() is not None:
            return {"ok": False, "status": "server_dead"}
        self._rid += 1
        rid = self._rid
        payload["id"] = rid
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            return {"ok": False, "status": "write_failed", "msg": str(e)}
        resp = self._readline(read_timeout_s)
        if resp is None:
            self.restart()                      # dirty session -> fresh server
            return {"ok": False, "status": "client_timeout"}
        if resp.get("id") != rid:               # stale/late reply -> resync
            self.restart()
            return {"ok": False, "status": "stale_response", "got_id": resp.get("id")}
        return resp

    def plan(self, q_sim, goal_tcp_pos, goal_tcp_quat_wxyz,
             max_step_rad: float = 0.04, timeout_s: float = 5.0,
             ori_mode: str = "tight", ori_samples: int = 32, goal_quats=None,
             wrist_neutral: bool = False, extra: dict | None = None):
        req = {
            "cmd": "plan", "ori_mode": ori_mode, "ori_samples": int(ori_samples),
            "q_sim": [float(x) for x in q_sim],
            "goal_tcp_pos_robot": [float(x) for x in goal_tcp_pos],
            "goal_tcp_quat_wxyz_robot": [float(x) for x in goal_tcp_quat_wxyz],
            "max_step_rad": float(max_step_rad), "timeout_s": float(timeout_s),
        }
        if goal_quats is not None:
            req["goal_quats"] = [[float(x) for x in q] for q in goal_quats]
        if wrist_neutral:
            # gross-motion legs: bias goal IK + trajopt seeds to the most
            # wrist-neutral branch (see curobo_server._plan_neutral_wrist)
            req["wrist_neutral"] = True
        if extra:
            req.update(extra)          # e.g. {"wrist_same_branch": True}
        return self._request(req, read_timeout_s=timeout_s + 30.0)

    def set_obstacles(self, obstacles, reset: bool = False, timeout_s: float = 20.0):
        """Publish the planner's obstacle cubes (base_link frame).

        reset=True after env.reset() reloads the slots; otherwise pose/enable are
        updated in place. obstacles: [{name, pos:[3], enabled:bool}] plus either
        dim:float (a cube) or dims:[3] (a box) -- axis-aligned either way.
        Fruit is never an obstacle (cuRobo cannot push an apple aside, so a
        neighbour cuboid can only turn a reachable pick into a planning
        failure). What is published: the static basket cube, and -- on hedge_v2
        with the branch above the apple on -- one elongated box per live
        branch, which unlike fruit really is immovable."""
        ser = []
        for o in obstacles:
            item = {"name": str(o["name"]),
                    "pos": [float(x) for x in o["pos"]],
                    "enabled": bool(o.get("enabled", True))}
            if o.get("dims") is not None:
                item["dims"] = [float(v) for v in o["dims"]]
            else:
                item["dim"] = float(o["dim"])
            ser.append(item)
        req = {"cmd": "set_obstacles", "reset": bool(reset), "obstacles": ser}
        return self._request(req, read_timeout_s=timeout_s)

    def fk(self, q_sim, timeout_s: float = 15.0):
        return self._request({"cmd": "fk", "q_sim": [float(x) for x in q_sim]},
                             read_timeout_s=timeout_s)

    def close(self):
        self._stop_process(graceful=True)
        try:
            if self._errf is not None:
                self._errf.close()
        except Exception:
            pass
