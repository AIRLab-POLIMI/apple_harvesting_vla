"""Opt-in gaze transport (--gaze_transport): the tip goes along the chord.

Replaces only the Cartesian geometry of the cuRobo transport leg (APPROACH_LINE*), keeping
its endpoints, its final joint configuration, the GRASP line after it and the section
retimer. Why: cuRobo plans this leg in joint space, and a straight line in joint space is
an arc in Cartesian space -- a parabola above the chord. A human reach is planned in hand
space: nearly straight, with the hand orientation turning smoothly during transport.

* Tip path: a quintic from the start to the entry of the GRASP line, whose last three
  controls lie on that line (C2 join, tangent = the GRASP line direction); its two early
  controls sit between the chord and the fruit's height (HEIGHT_FIRST): no hump over the
  fruit. With a level GRASP line nothing goes above the higher endpoint; when the ladder tilts
  that line, its last controls can rise a few mm.
* Orientation (WRIST_LAW="level", default): the tool stays parallel to the ground -- its
  elevation, azimuth and roll go linearly from the start's to the entry's, paced by the arm;
  j5 turns only to keep it level while the arm bends, never to chase the fruit. Alternative
  ("v7_orientation"): the rotation sequence of the reference plan, re-paced: the orientation
  the reference had at a given fraction of the leg is used at the same fraction of this leg,
  where the fraction is the ARM's joint travel (``ref_progress='arm'``) or the reference tip
  arclength (``'arc'``). Not a single start->entry turn: that loses the fruit from the ego
  frame early, while the reference sequence keeps it framed. Paced by the arm, not by
  millimetres: a turn paced by millimetres makes j5 the leading joint where the arm moves
  little and the section retimer slows the tip.
* j4/j6 are held near the reference's values at the same fraction of the leg (the
  reference barely moves them), so the wrist cannot drift along its singular j4/j6
  direction.
* A wall-clock budget bounds the whole plan (WALL_S); solves that end on their evaluation
  budget are counted in the audit (their geometry is still checked like any other).
* The last 12% of the leg is attracted to the reference's final configuration: the GRASP
  line starts from exactly the joint state it was planned from.

A failed plan returns (None, audit) and the caller keeps the cuRobo leg: nothing is partly
replaced.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

SAMPLE_M = 0.002
SIG_P = 2e-5
SIG_R = np.deg2rad(3.0)
SIG_W = np.deg2rad(3.0)
JOIN_FRAC = 0.12
MAX_STEP = 0.15
TIP_TOL = 2e-4
WRIST_SLACK = np.deg2rad(2.0)
WALL_S = 5.0
# Path shape between the chord (0) and "rise to the fruit height first, then level" (1).
# The ego camera looks 27.7 deg below the tool axis: a tip coming up along the chord sees
# the fruit later; rising first keeps the framing of the cuRobo leg and still never goes
# above the fruit.
HEIGHT_FIRST = 1.0
# "level": the tool stays parallel to the ground -- elevation, azimuth and roll go linearly
# from start to entry, paced by the arm; j5 moves only to keep it level.
# "v7_orientation": follow the reference plan's rotation sequence.
# "monotone": wrist joints straight from start to entry, but the tool tilts and the fruit
# is framed later.
WRIST_LAW = "level"


def chord_curve(start, end, axis, spacing=SAMPLE_M, height_first=0.0):
    """Tip samples (<= spacing apart) and their normalized arclength.

    ``height_first`` in [0, 1] moves the two early controls from the chord (0) up to the
    higher endpoint's height (1, the single-arc family without lift): the tip then rises to
    the fruit's height early and moves in level. The two early controls never exceed the
    higher endpoint; the last three follow ``axis``, so a tilted GRASP line can lift them."""
    start, end, axis = (np.asarray(v, dtype=float) for v in (start, end, axis))
    axis = axis / np.linalg.norm(axis)
    d = end - start
    along = float(d @ axis)
    if along < 0.01:
        raise ValueError("gaze_start_not_behind_entry")
    tangent = min(float(np.linalg.norm(d)), along)
    c = np.array([start, start + d / 5, start + 2 * d / 5,
                  end - 2 * tangent / 5 * axis, end - tangent / 5 * axis, end])
    if height_first:
        peak = max(float(start[2]), float(end[2]))
        h = float(np.clip(height_first, 0.0, 1.0))
        c[1, 2] += h * ((start[2] + peak) / 2 - c[1, 2])
        c[2, 2] += h * (peak - c[2, 2])
    t = np.linspace(0, 1, 2001)
    bz = sum(math.comb(5, j) * ((1 - t) ** (5 - j) * t ** j)[:, None] * c[j] for j in range(6))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(bz, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(3, int(np.ceil(s[-1] / spacing)) + 1))
    p = np.column_stack([np.interp(u, s, bz[:, k]) for k in range(3)])
    p[0], p[-1] = start, end
    return p, u / u[-1]


def _pass(ref, P, sig, s_ref, R_targets, fk, qmin, qmax, deadline, counts):
    q = ref[0].copy()
    out = [q.copy()]
    for i in range(1, len(P)):
        s = sig[i]
        w4, w6 = np.interp(s, s_ref, ref[:, 3]), np.interp(s, s_ref, ref[:, 5])
        join = max(0.0, (s - (1 - JOIN_FRAC)) / JOIN_FRAC)
        sig_join = None if join <= 0 else 0.5 * (1 - join) + 1e-3 * join
        Rt = R_targets[i]

        def res(x):
            tip, R = fk(x)
            r = [(np.asarray(tip) - P[i]) / SIG_P,
                 Rotation.from_matrix(Rt @ np.asarray(R).T).as_rotvec() / SIG_R,
                 [(x[3] - w4) / SIG_W, (x[5] - w6) / SIG_W]]
            if sig_join is not None:
                r.append((x - ref[-1]) / sig_join)
            return np.concatenate([np.atleast_1d(np.asarray(a, float)) for a in r])

        sol = least_squares(res, np.clip(q, qmin, qmax), bounds=(qmin, qmax), method="trf",
                            x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=60)
        x = sol.x
        counts["budget_limited"] += int(sol.status == 0)
        if time.monotonic() > deadline:
            return None, f"gaze_wall_time {WALL_S:g}s at {i}/{len(P) - 1}"
        err = float(np.linalg.norm(np.asarray(fk(x)[0]) - P[i]))
        if err > TIP_TOL:
            return None, f"gaze_tip_residual {err * 1000:.3f}mm at {i}/{len(P) - 1}"
        if float(np.max(np.abs(x - q))) > MAX_STEP:
            return None, f"gaze_branch_jump {float(np.max(np.abs(x - q))):.3f} at {i}/{len(P) - 1}"
        q = x
        out.append(q.copy())
    return np.asarray(out), "ok"


def _pass_wrist(ref, P, prog, fk, qmin, qmax, deadline, counts):
    """Wrist joints (j4-j6) move monotonically from the reference start to its end, paced by
    ``prog``; the arm (j1-j3) alone puts the tip on P. The wrist never turns back to hold
    the view: the orientation, and so the framing, is whatever the arm and this wrist give."""
    q = ref[0].copy()
    out = [q.copy()]
    w0, w1 = ref[0, 3:], ref[-1, 3:]
    for i in range(1, len(P)):
        w = w0 + float(np.clip(prog[i], 0.0, 1.0)) * (w1 - w0)

        def res(a):
            x = np.r_[a, w]
            return (np.asarray(fk(x)[0]) - P[i]) / SIG_P

        sol = least_squares(res, np.clip(q[:3], qmin[:3], qmax[:3]), bounds=(qmin[:3], qmax[:3]), method="trf",
                            x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=60)
        x = np.r_[sol.x, w]
        counts["budget_limited"] += int(sol.status == 0)
        if time.monotonic() > deadline:
            return None, f"gaze_wall_time {WALL_S:g}s at {i}/{len(P) - 1}"
        err = float(np.linalg.norm(np.asarray(fk(x)[0]) - P[i]))
        if err > TIP_TOL:
            return None, f"gaze_tip_residual {err * 1000:.3f}mm at {i}/{len(P) - 1}"
        if float(np.max(np.abs(x - q))) > MAX_STEP:
            return None, f"gaze_branch_jump {float(np.max(np.abs(x - q))):.3f} at {i}/{len(P) - 1}"
        q = x
        out.append(q.copy())
    return np.asarray(out), "ok"


def _level_frame(yaw, pitch):
    """Tool frame whose axis (z) has azimuth ``yaw`` and elevation ``pitch``, and whose x lies
    in the vertical plane of that axis (pointing down when level); roll is added about z."""
    z = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    x = np.array([np.sin(pitch) * np.cos(yaw), np.sin(pitch) * np.sin(yaw), -np.cos(pitch)])
    return np.column_stack([x, np.cross(z, x), z])


def _yaw_pitch_roll(R):
    z = R[:, 2]
    yaw, pitch = float(np.arctan2(z[1], z[0])), float(np.arcsin(np.clip(z[2], -1, 1)))
    L = _level_frame(yaw, pitch)
    roll = float(np.arctan2((L.T @ R)[1, 0], (L.T @ R)[0, 0]))
    return yaw, pitch, roll


def level_targets(R_start, R_end, prog):
    """The tool stays parallel to the ground: its elevation, azimuth and roll go linearly from
    the start's to the entry's (autocollector profile: home pitched 5 deg up, entry level),
    paced by ``prog``."""
    a, b = np.array(_yaw_pitch_roll(R_start)), np.array(_yaw_pitch_roll(R_end))
    d = (b - a + np.pi) % (2 * np.pi) - np.pi          # shortest way for the angles
    out = []
    for t in np.clip(np.asarray(prog, float), 0.0, 1.0):
        y, p, r = a + t * d
        c, s_ = np.cos(r), np.sin(r)
        out.append(_level_frame(y, p) @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]))
    return np.array(out)


def _arm_progress(q):
    a = np.r_[0, np.cumsum(np.abs(np.diff(np.asarray(q)[:, :3], axis=0)).max(1))]
    return np.maximum.accumulate(a / max(a[-1], 1e-12) + 1e-12 * np.arange(len(a)))


def plan(reference, axis, fk, qmin, qmax, ref_progress="arm", height_first=HEIGHT_FIRST,
         wrist_law=WRIST_LAW):
    """reference: (N,6) the cuRobo plan of the leg, start included. axis: direction of the GRASP
    line that follows (entry -> grasp point), not the tool axis: a tilted grasp orientation
    does not tilt that line. fk(q) -> (tip position, rotation).
    Returns (path with the start, audit) or (None, audit)."""
    t0 = time.monotonic()
    deadline = t0 + WALL_S
    counts = {"budget_limited": 0}
    audit = dict(mode="fallback", reason="gaze_invalid_reference", ref_progress=ref_progress,
                 wrist_law=wrist_law, height_first=float(height_first))
    ref = np.asarray(reference, dtype=float)
    if ref.ndim != 2 or ref.shape[1] != 6 or len(ref) < 2:
        return None, audit
    qmin, qmax = np.asarray(qmin, float), np.asarray(qmax, float)
    poses = [fk(q) for q in ref]
    tip_ref = np.array([np.asarray(p) for p, _ in poses])
    R_ref = np.array([np.asarray(r) for _, r in poses])
    s_ref = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tip_ref, axis=0), axis=1))]
    if s_ref[-1] < 1e-6:
        audit["reason"] = "gaze_zero_length_reference"
        return None, audit
    s_ref = np.maximum.accumulate(s_ref / s_ref[-1] + 1e-12 * np.arange(len(s_ref)))
    key = _arm_progress(ref) if ref_progress == "arm" else s_ref
    try:
        P, sig = chord_curve(tip_ref[0], tip_ref[-1], axis, height_first=height_first)
    except ValueError as exc:
        audit["reason"] = str(exc)
        return None, audit
    _seq = Slerp(key, Rotation.from_matrix(R_ref))

    def seq(t):
        return _seq(np.clip(np.asarray(t, dtype=float), key[0], key[-1]))
    if wrist_law == "level":
        q1, why = _pass(ref, P, sig, s_ref, level_targets(R_ref[0], R_ref[-1], sig), fk, qmin, qmax, deadline, counts)
        if q1 is None:
            audit.update(reason=why, planning_seconds=time.monotonic() - t0, **counts)
            return None, audit
        q2, why = _pass(ref, P, sig, s_ref, level_targets(R_ref[0], R_ref[-1], _arm_progress(q1)), fk, qmin, qmax,
                        deadline, counts)
    elif wrist_law == "monotone":
        # pass 1 paced by arclength, pass 2 by the arm travel that pass 1 measured
        q1, why = _pass_wrist(ref, P, sig, fk, qmin, qmax, deadline, counts)
        if q1 is None:
            audit.update(reason=why, planning_seconds=time.monotonic() - t0, **counts)
            return None, audit
        q2, why = _pass_wrist(ref, P, _arm_progress(q1), fk, qmin, qmax, deadline, counts)
    else:
        # pass 1: the reference sequence by this leg's arclength, only to measure its arm travel
        q1, why = _pass(ref, P, sig, s_ref, seq(sig).as_matrix(), fk, qmin, qmax, deadline, counts)
        if q1 is None:
            audit.update(reason=why, planning_seconds=time.monotonic() - t0, **counts)
            return None, audit
        # pass 2: the same sequence, paced by this leg's arm travel
        q2, why = _pass(ref, P, sig, s_ref, seq(_arm_progress(q1)).as_matrix(), fk, qmin, qmax, deadline, counts)
    if q2 is None:
        audit.update(reason=f"gaze_arm_pacing_failed ({why})", planning_seconds=time.monotonic() - t0, **counts)
        return None, audit
    path = q2
    join_jump = float(np.max(np.abs(path[-1] - ref[-1])))
    if join_jump > MAX_STEP:
        audit.update(reason=f"gaze_join_jump {join_jump:.3f}", planning_seconds=time.monotonic() - t0, **counts)
        return None, audit
    wrist = np.ptp(path[:, [3, 5]], axis=0)
    limit = np.ptp(ref[:, [3, 5]], axis=0) + WRIST_SLACK
    if np.any(wrist > limit):
        audit.update(reason=f"gaze_wrist_range deg={np.round(np.rad2deg(wrist), 2).tolist()}",
                     planning_seconds=time.monotonic() - t0, **counts)
        return None, audit
    chord = float(np.linalg.norm(P[-1] - P[0]))
    length = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    audit.update(mode="gaze", reason="ok", waypoints=len(path), straightness=length / max(chord, 1e-9),
                 join_jump_deg=float(np.rad2deg(join_jump)),
                 wrist_range_deg=np.rad2deg(wrist).tolist(), planning_seconds=time.monotonic() - t0, **counts)
    return path, audit


# ---------------------------------------------------------------------------------------
# Hard wall-clock limit. WALL_S above is cooperative: it is read between solves, so a solve
# that never returned would never reach it. The collector therefore plans in a separate
# interpreter (this file with --worker, never a fork of Isaac) and kills it at the deadline;
# a killed or failed worker is a declared fallback to the cuRobo leg, and the next plan starts
# a fresh worker. Same transport as constrained_wrist_ik (framed pickles on a socketpair).
import os as _os
import socket as _socket
import subprocess as _subprocess
import sys as _sys
import pickle as _pickle
import struct as _struct
import threading as _threading

HARD_WALL_S = 10.0          # includes the worker's first start (imports ~1-2 s)
_GAZE_WORKER = None
_GAZE_LOCK = _threading.Lock()


def _link():
    from constrained_wrist_ik import _transfer, _receive, _Limit
    return _transfer, _receive, _Limit


class _GazeWorker:
    def __init__(self):
        parent, child = _socket.socketpair()
        try:
            env = dict(_os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            self.process = _subprocess.Popen(
                [_sys.executable, "-u", _os.path.abspath(__file__), "--worker", str(child.fileno())],
                pass_fds=(child.fileno(),), stdin=_subprocess.DEVNULL, stdout=_subprocess.DEVNULL, env=env)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.sock = parent
        self.sock.setblocking(False)

    def close(self):
        self.sock.close()
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=.1)
        except _subprocess.TimeoutExpired:
            pass


def close_worker():
    global _GAZE_WORKER
    if _GAZE_WORKER is not None:
        _GAZE_WORKER.close()
        _GAZE_WORKER = None


import atexit as _atexit
_atexit.register(close_worker)


def plan_guarded(reference, axis, urdf, tcp, qmin, qmax, hard_wall_s=HARD_WALL_S, **kwargs):
    """plan() in the worker, killed at ``hard_wall_s``. Same return contract as plan()."""
    global _GAZE_WORKER
    _transfer, _receive, _Limit = _link()
    started = time.monotonic()
    deadline = started + float(hard_wall_s)
    request = dict(reference=np.asarray(reference, float), axis=np.asarray(axis, float), urdf=str(urdf),
                   tcp=np.asarray(tcp, float), qmin=np.asarray(qmin, float), qmax=np.asarray(qmax, float),
                   kwargs=kwargs)
    if not _GAZE_LOCK.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return None, dict(mode="fallback", reason=f"gaze_lock_timeout hard_wall_s={hard_wall_s:g}",
                          planning_seconds=time.monotonic() - started)
    try:
        try:
            if _GAZE_WORKER is None:
                _GAZE_WORKER = _GazeWorker()
            _transfer(_GAZE_WORKER.sock, _pickle.dumps(request), deadline)
            path, audit = _receive(_GAZE_WORKER.sock, deadline)
            if str(audit.get("reason", "")).startswith("gaze_worker_error"):
                close_worker()          # a Python error inside the worker: start clean next time
            return path, audit
        except _Limit:
            close_worker()
            return None, dict(mode="fallback",
                              reason=f"gaze_worker_killed hard_wall_s={hard_wall_s:g}",
                              planning_seconds=time.monotonic() - started)
        except (OSError, EOFError, ValueError, _pickle.UnpicklingError) as exc:
            close_worker()
            return None, dict(mode="fallback",
                              reason=f"gaze_worker_error {type(exc).__name__}: {exc}",
                              planning_seconds=time.monotonic() - started)
    finally:
        _GAZE_LOCK.release()


def _worker_main(fd):
    import pinocchio as pin
    _transfer, _receive, _Limit = _link()
    sock = _socket.socket(fileno=fd)
    cache = {}
    try:
        while True:
            req = _receive(sock)
            try:
                if req.get("kwargs", {}).pop("_test_sleep_s", None):
                    time.sleep(3600)
                key = req["urdf"]
                if key not in cache:
                    model = pin.buildModelFromUrdf(key)
                    cache[key] = (model, model.createData(), model.getFrameId("link6"))
                model, data, fid = cache[key]
                tcp = req["tcp"]

                def fk(q):
                    pin.forwardKinematics(model, data, np.asarray(q, float))
                    pin.updateFramePlacements(model, data)
                    M = data.oMf[fid]
                    R = np.array(M.rotation, copy=True)
                    return np.asarray(M.translation) + R @ tcp, R

                result = plan(req["reference"], req["axis"], fk, req["qmin"], req["qmax"], **req["kwargs"])
            except Exception as exc:
                result = None, dict(mode="fallback", reason=f"gaze_worker_error {type(exc).__name__}: {exc}")
            payload = _pickle.dumps(result)
            sock.sendall(_struct.pack("!I", len(payload)) + payload)
    except EOFError:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    if len(_sys.argv) != 3 or _sys.argv[1] != "--worker":
        raise SystemExit("This module is an internal gaze-transport worker")
    _worker_main(int(_sys.argv[2]))
