"""Scaled pose/anchor least squares for opt-in curved approaches, with hard caps.

Used by the single-arc and natural approaches. Tip tolerance is 0.2 mm; orientation
is soft with a 0.05-rad acceptance. The default approach path never uses this solver.
"""
import atexit
import os
import pickle
import select
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
from scipy.optimize import least_squares


POSITION_TOL_M = 2e-4
ROTATION_TOL_RAD = 0.05  # Soft orientation acceptance, radians.
ROTATION_SCALE_RAD = 0.05
ANCHOR_CROSSOVER = 0.1  # sin(5.74 degrees), below the 0.12-rad gimbal trigger.


MAX_ITERATIONS = 120
MAX_EVALUATIONS = 2000
WALL_SECONDS = 2.0
LIMIT_PREFIX = "constrained_ik_limit"


class _Limit(Exception):
    pass


def _solve_local(pin_state, tcp, goal_pos, goal_rotation, seed, lower, upper, anchor,
                 maxiter=MAX_ITERATIONS, maxeval=MAX_EVALUATIONS, wall_seconds=WALL_SECONDS):
    """Bounded TRF on scaled pose and absolute wrist residuals.

    Orientation is deliberately soft: the arc accepts 0.05 rad and only enforces
    0.2 mm on the tip. Near j5=0 a tight orientation constraint (e.g. 0.1 degree)
    would require large j4/j6 counter-rotations for tiny aim corrections. With
    w=c/sr the weak orientation direction and anchor exchange priority at roughly
    |j5|=asin(c), independent of sr.
    Every target is absolute, never composed with the previous orientation error.

    Count every residual/Jacobian request (including cache hits), and every TRF
    Jacobian evaluation as an iteration, including the initial linearization.
    The external worker deadline also covers time spent in native code.
    """
    started = time.monotonic()
    evaluations = iterations = 0
    pin_state['solve_diagnostics'] = {}
    pin, model, data, fid = (pin_state[k] for k in ('pin', 'model', 'data', 'fid'))
    seed, anchor = np.asarray(seed), np.asarray(anchor)
    lower, upper = np.asarray(lower), np.asarray(upper)
    # A conservative chain-length bound catches grossly impossible targets
    # without asking a local optimizer to settle on a flat workspace boundary.
    reach = sum(float(np.linalg.norm(model.jointPlacements[j].translation))
                for j in range(1, model.njoints)) + float(np.linalg.norm(tcp))
    distance = float(np.linalg.norm(goal_pos))
    if distance > reach + POSITION_TOL_M:
        pin_state['solve_diagnostics'] = dict(
            iterations=0, evaluations=0, elapsed_s=time.monotonic()-started,
            classification='outside_reach_bound', reach_bound_m=reach, distance_m=distance)
        return None, f'constrained_pose residual=outside_reach_bound distance_m={distance:.6f} reach_m={reach:.6f}'
    scales = np.array([POSITION_TOL_M] * 3 + [ROTATION_SCALE_RAD] * 3)
    weight = ANCHOR_CROSSOVER / ROTATION_SCALE_RAD
    anchor_jac = np.zeros((2, 6))
    anchor_jac[0, 3] = anchor_jac[1, 5] = weight
    cached_q = cached = None

    def check(*, evaluation=False, iteration=False):
        nonlocal evaluations, iterations
        if time.monotonic() - started >= wall_seconds:
            raise _Limit('wall_time')
        if evaluation:
            if evaluations >= maxeval:
                raise _Limit('evaluations')
            evaluations += 1
        if iteration:
            iterations += 1
            if iterations >= maxiter:
                raise _Limit('iterations')

    def evaluate(q, *, iteration=False):
        nonlocal cached_q, cached
        check(evaluation=True, iteration=iteration)
        if cached_q is not None and np.array_equal(q, cached_q):
            return cached
        pin.forwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        frame = data.oMf[fid]
        rotation = np.array(frame.rotation, copy=True)
        error_p = frame.translation + rotation @ tcp - goal_pos
        relative = goal_rotation @ rotation.T
        error_r = pin.log3(relative)
        jac = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, :6]
        jac_p = jac[:3] - pin.skew(rotation @ tcp) @ jac[3:]
        jac_r = -pin.Jlog3(relative) @ jac[3:]
        residual = np.r_[error_p, error_r] / scales
        gradient = np.vstack([jac_p, jac_r]) / scales[:, None]
        cached_q = q.copy()
        cached = (np.r_[residual, weight * (q[[3, 5]] - anchor[[3, 5]])],
                  np.vstack([gradient, anchor_jac]),
                  np.array([np.linalg.norm(error_p), np.linalg.norm(error_r)]))
        return cached

    def diagnostics(q=None, errors=None, status=None):
        detail = dict(iterations=iterations, evaluations=evaluations,
                      elapsed_s=time.monotonic() - started, status=status)
        if q is not None and errors is not None:
            detail.update(position_error_m=float(errors[0]), rotation_error_rad=float(errors[1]),
                          anchor_distance_rad=np.abs(q[[3, 5]] - anchor[[3, 5]]).tolist(),
                          active_joint_limits=(np.flatnonzero(np.minimum(q-lower, upper-q) < 1e-6) + 1).tolist(),
                          solution=q.tolist())
        pin_state['solve_diagnostics'] = detail

    try:
        result = least_squares(lambda q: evaluate(q)[0], np.clip(seed, lower, upper),
                               jac=lambda q: evaluate(q, iteration=True)[1],
                               bounds=(lower, upper), method='trf', x_scale='jac',
                               max_nfev=int(maxeval), ftol=1e-12, xtol=1e-12, gtol=1e-12)
        check()
        if result.status == 0:
            raise _Limit('evaluations')
        q = result.x
        _, _, errors = evaluate(q)
        check()
    except _Limit as exc:
        diagnostics()
        return None, (f'{LIMIT_PREFIX} kind={exc} iterations={iterations}/{maxiter} '
                      f'evaluations={evaluations}/{maxeval} '
                      f'elapsed_s={time.monotonic() - started:.6f} wall_s={wall_seconds:g}')
    diagnostics(q, errors, int(result.status))
    if (np.all(np.isfinite(q)) and np.all(q >= lower) and np.all(q <= upper)
            and errors[0] <= POSITION_TOL_M and errors[1] <= ROTATION_TOL_RAD):
        return q, 'ok'
    # A normally terminated, out-of-tolerance pose is not a budget exhaustion:
    # callers may bisect the desired aim, hold the wrist, or try another lift.
    active = pin_state['solve_diagnostics']['active_joint_limits']
    return None, (f'constrained_pose residual={errors[0] * 1000:.6f}mm/'
                  f'{np.rad2deg(errors[1]):.6f}deg joint_limits={active} status={result.status}')

# A dedicated interpreter avoids forking Isaac/CUDA or importing the collector's
# __main__ (multiprocessing spawn would start the simulator again). Only this
# fixed worker module runs; one private socket carries locally generated data.
_WORKER = None
_LOCK = threading.Lock()
_LAST_FAILURE = None
_LAST_RESULT = None


def last_result():
    """Numerical diagnostics from the most recent solve (also for accepted poses)."""
    return _LAST_RESULT


def last_failure():
    """Replayable inputs for the most recent failed solve, for the arc audit."""
    return _LAST_FAILURE


def _transfer(sock, payload, deadline):
    packet = memoryview(struct.pack("!I", len(payload)) + payload)
    while packet:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [sock], [], remaining)[1]:
            raise _Limit("wall_time")
        sent = sock.send(packet)
        if not sent:
            raise EOFError("worker socket closed")
        packet = packet[sent:]


def _receive(sock, deadline=None):
    def read(n):
        chunks = bytearray()
        while len(chunks) < n:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([sock], [], [], remaining)[0]:
                    raise _Limit("wall_time")
            chunk = sock.recv(n - len(chunks))
            if not chunk:
                raise EOFError("worker socket closed")
            chunks.extend(chunk)
        return bytes(chunks)
    size, = struct.unpack("!I", read(4))
    if size > 8 * 1024 * 1024:
        raise ValueError("oversized IK worker message")
    return pickle.loads(read(size))


class _Worker:
    def __init__(self):
        parent, child = socket.socketpair()
        try:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1")
            self.process = subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__), "--worker", str(child.fileno())],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, env=env)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.sock = parent
        self.sock.setblocking(False)
        self.model = None

    def close(self):
        self.sock.close()
        if self.process.poll() is None:
            self.process.kill()
        # Never let reaping a failed worker create another unbounded wait.
        try:
            self.process.wait(timeout=.1)
        except subprocess.TimeoutExpired:
            pass


def close_worker():
    global _WORKER
    if _WORKER is not None:
        _WORKER.close()
        _WORKER = None


atexit.register(close_worker)


def solve(pin_state, tcp, goal_pos, goal_rotation, seed, lower, upper, anchor,
          maxiter=MAX_ITERATIONS, maxeval=MAX_EVALUATIONS, wall_seconds=WALL_SECONDS):
    """Return (q, 'ok') or (None, reason); never accept a budget-limited iterate.

    The wall deadline includes worker startup, IPC, and numerical validation.
    On expiry kill the worker; a later solve starts a fresh one. Cleanup is
    bounded to 100 ms in addition to the deadline (not a realtime OS guarantee).
    Callers may tighten the defaults, but cannot remove or enlarge these caps.
    """
    global _WORKER, _LAST_FAILURE, _LAST_RESULT
    started = time.monotonic()
    if (not np.isfinite(wall_seconds) or wall_seconds <= 0
            or not np.isfinite(maxiter) or maxiter < 1
            or not np.isfinite(maxeval) or maxeval < 1):
        raise ValueError("IK limits must be positive and finite")
    limits = dict(maxiter=min(int(maxiter), MAX_ITERATIONS),
                  maxeval=min(int(maxeval), MAX_EVALUATIONS),
                  wall_seconds=min(float(wall_seconds), WALL_SECONDS))
    deadline = started + limits["wall_seconds"]
    inputs = dict(tcp=np.asarray(tcp), goal_pos=np.asarray(goal_pos),
                  goal_rotation=np.asarray(goal_rotation), seed=np.asarray(seed),
                  lower=np.asarray(lower), upper=np.asarray(upper), anchor=np.asarray(anchor))
    _LAST_RESULT = None
    acquired = _LOCK.acquire(timeout=max(0., deadline - time.monotonic()))
    try:
        if not acquired:
            raise _Limit("wall_time")
        _LAST_FAILURE = None
        _LAST_RESULT = None
        if _WORKER is None:
            _WORKER = _Worker()
        request = dict(inputs=inputs, limits=limits, fid=pin_state["fid"])
        if _WORKER.model is not pin_state["model"]:
            request["model"] = pin_state["model"]
        _transfer(_WORKER.sock, pickle.dumps(request), deadline)
        q, reason, _LAST_RESULT = _receive(_WORKER.sock, deadline)
        if time.monotonic() >= deadline:
            raise _Limit("wall_time")
        _WORKER.model = pin_state["model"]
    except _Limit as exc:
        if acquired:
            close_worker()
        q, reason = None, (f"{LIMIT_PREFIX} kind={exc} "
                           f"elapsed_s={time.monotonic() - started:.6f} "
                           f"wall_s={limits['wall_seconds']:g} "
                           f"maxiter={limits['maxiter']} maxeval={limits['maxeval']}")
    except (OSError, EOFError, ValueError, pickle.UnpicklingError) as exc:
        if acquired:
            close_worker()
        q, reason = None, f"constrained_ik_worker_error {type(exc).__name__}: {exc}"
    finally:
        if acquired:
            _LOCK.release()
    if q is None:
        _LAST_FAILURE = dict(reason=reason, limits=limits, diagnostics=_LAST_RESULT,
                             inputs={key: value.tolist() for key, value in inputs.items()})
    return q, reason


def _worker_main(fd):
    import pinocchio as pin
    sock = socket.socket(fileno=fd)
    state = {}
    try:
        while True:
            request = _receive(sock)
            if "model" in request:
                model = request["model"]
                state = dict(pin=pin, model=model, data=model.createData())
            state["fid"] = request["fid"]
            try:
                result = _solve_local(state, **request["inputs"], **request["limits"])
            except Exception as exc:
                result = None, f"constrained_ik_worker_error {type(exc).__name__}: {exc}"
            response = pickle.dumps((*result, state.get("solve_diagnostics")))
            sock.sendall(struct.pack("!I", len(response)) + response)
    except EOFError:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module is an internal IK worker")
    _worker_main(int(sys.argv[2]))
