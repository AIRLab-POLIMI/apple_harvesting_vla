"""NumPy-only motion primitives shared by the autonomous collector.

Joint positions and step limits are in radians, ``dt`` is in seconds, velocity
and acceleration limits are in radians per second and radians per second
squared. Brake distances retain the caller's unit (the collector supplies
millimetres). This module has no Isaac, robot-adapter, CLI, or runtime state.
"""
from __future__ import annotations

import numpy as np


def jlin(a, b, max_step):
    """Hand-rolled joint-space trajectory a->b with ceil(max|b-a| / max_step) samples.
    Both ends are samples, so a step can exceed max_step (up to 2x on short moves).
    Used for the SETTLE-to-tuck and pure-j1 ROTATE legs (no planner discretion)."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    n = max(2, int(np.ceil(float(np.max(np.abs(b - a))) / max(max_step, 1e-6))))
    return np.linspace(a, b, n)


def retime_joint_path_minjerk(path, max_step_rad, allow_downsample=False):
    """Resample a joint-space polyline with a bounded-step minimum-jerk time law.

    The polyline geometry is preserved; only timing changes.  Distances use the
    same L-infinity joint metric as the waypoint cap (max absolute joint delta).
    """
    P = np.asarray(path, dtype=np.float64)
    if P.ndim != 2 or len(P) < 2:
        return P

    seg = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    keep = np.concatenate([[True], seg > 1e-10])
    P = P[keep]
    if len(P) < 2:
        return P
    seg = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    total = float(np.sum(seg))
    if total <= 1e-10:
        return P

    cap = max(1e-8, float(max_step_rad))
    # min-jerk s'(u) peaks at 1.875, so this many samples keeps max |dq|
    # under cap for a straight segment; a validation loop below handles bends.
    _n_cap = int(np.ceil(1.875 * total / cap)) + 1
    # allow_downsample (cap_to_hardware retime, e.g. BASKET_DESCEND): cuRobo v2
    # time-dilates the leg with many more waypoints than the cap needs; keeping
    # len(P) would inherit that crawl. Drop to the cap-based count (geometry stays
    # on the polyline, just fewer samples). Otherwise never reduce input resolution.
    n = _n_cap if allow_downsample else max(len(P), _n_cap)
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    def sample(n_samples):
        u = np.linspace(0.0, 1.0, int(n_samples), dtype=np.float64)
        s = (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5) * total
        idx = np.searchsorted(cum, s, side="right") - 1
        idx = np.clip(idx, 0, len(seg) - 1)
        local = np.divide(
            s - cum[idx],
            np.maximum(seg[idx], 1e-12),
            out=np.zeros_like(s),
            where=seg[idx] > 1e-12,
        )
        out = P[idx] + (P[idx + 1] - P[idx]) * local[:, None]
        out[0] = P[0]
        out[-1] = P[-1]
        return out

    out = sample(n)
    for _ in range(4):
        max_seen = float(np.max(np.abs(np.diff(out, axis=0)))) if len(out) > 1 else 0.0
        if max_seen <= cap * 1.0001:
            break
        n = max(n + 1, int(np.ceil(n * max_seen / cap * 1.05)))
        out = sample(n)
    return out


def densify_linf(path, h):
    """Linearly subdivide any polyline step whose L-infinity length exceeds h.
    Geometry and total arclength are unchanged; gives the section retimer a fine,
    uniform grid (cuRobo legs are already <=cap-spaced; this covers _jlin legs
    planned at coarser transit/return steps and the q_cmd->first-waypoint jump)."""
    P = np.asarray(path, dtype=np.float64)
    if P.ndim != 2 or len(P) < 2:
        return P
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.max(np.abs(b - a)))
        n = max(1, int(np.ceil(d / max(h, 1e-9))))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float64)


# Interior Bezier samples per rounded corner. Fixed, not a knob: what the timing law
# actually reads is the blend's length (set by the deviation budget below) and the
# curvature cap returned alongside it; more samples only refine an already-short arc.
CORNER_BLEND_SAMPLES = 6
# Corners sharper than this cosine are left alone. Rounding a near-reversal would cut a
# straight line through the turn instead of following it -- and on a perturb retrace the
# excursion is the recorded content, so it has to stay a reversal.
CORNER_BLEND_MIN_COS = -0.7
# Above this cosine a vertex is treated as straight-through: nothing to round, and the
# blend may absorb it when it looks for room either side of a real corner. cos(8 deg):
# the corner law only bites below vmax once the turn passes
# 2*asin(amax*corner_ticks*dt / (2*vmax)) ~ 11 deg at the production settings, so a
# gentler bend has nothing to give back.
CORNER_BLEND_STRAIGHT_COS = 0.99


def wrist_arm_profile(traj, step_rad):
    """How much of a leg's timing the wrist dictates, per segment.

    The section retimer is L-infinity over the six joints: a segment takes as long as its
    largest joint step needs. Wherever max|dj4,dj5,dj6| exceeds max|dj1,dj2,dj3| the wrist
    is the leading joint and the arm, and with it the tip, is slowed for it. Returns a
    dict: ``segs``, ``led`` (segments led by the wrist), ``ratio_max`` (wrist/arm, capped
    at 99), ``extra_ticks`` (ticks of ``step_rad`` the wrist adds over an arm-only timing,
    the sum of max(0, wrist - arm) / step_rad) and ``profile``, one character per segment:
    '.' arm-led, '+' wrist up to twice the arm, '#' beyond. Pure, so it runs without Isaac.
    """
    P = np.asarray(traj, dtype=np.float64)
    if P.ndim != 2 or len(P) < 2:
        return {"segs": 0, "led": 0, "ratio_max": 0.0, "extra_ticks": 0.0, "profile": ""}
    d = np.abs(np.diff(P, axis=0))
    arm = np.max(d[:, :3], axis=1)
    wrist = np.max(d[:, 3:], axis=1)
    ratio = wrist / np.maximum(arm, 1e-9)
    led = wrist > arm + 1e-9
    prof = np.where(ratio > 2.0, "#", np.where(led, "+", ".")).tolist()
    return {
        "segs": int(len(d)),
        "led": int(np.sum(led)),
        "ratio_max": float(min(float(np.max(ratio)), 99.0)),
        "extra_ticks": float(np.sum(np.maximum(0.0, wrist - arm)) / max(float(step_rad), 1e-9)),
        "profile": "".join(prof),
    }


def brake_scale_by_distance(d_mm, far_mm, near_mm, s_min):
    """Velocity-ceiling multiplier from the tool tip's distance to the grasp, per point.

    --tune approach_brake_profile: 1.0 at and beyond ``far_mm``, linear down to ``s_min``
    at ``near_mm``, held at ``s_min`` from there to the grasp. A human-piloted approach
    has this shape (fast far out, slowing down over the final 250 mm); a flat per-leg cap
    does not reproduce it. Pure (vectorised over ``d_mm``), so it runs without Isaac.
    """
    d = np.asarray(d_mm, dtype=np.float64)
    s_min = float(np.clip(float(s_min), 0.0, 1.0))
    far = float(far_mm)
    near = float(near_mm)
    if far <= near:
        return np.where(d >= far, 1.0, s_min).astype(np.float64)
    t = np.clip((d - near) / (far - near), 0.0, 1.0)
    return s_min + (1.0 - s_min) * t


def blend_polyline_corners(path, max_dev_rad, amax, min_cos=CORNER_BLEND_MIN_COS,
                           samples=CORNER_BLEND_SAMPLES,
                           straight_cos=CORNER_BLEND_STRAIGHT_COS,
                           protect=None):
    """Round sharp interior corners of a joint-space polyline within a bounded deviation.

    _retime_section_jlimited passes exactly through every polyline vertex, so at a corner
    the whole direction change has to happen in one tick and its corner law caps the
    speed at ``amax*corner_ticks*dt / (2 sin(theta/2))``. At a leg junction -- where two
    independently planned legs meet at a real angle -- that is a crawl. The section is
    velocity-continuous but not velocity-smooth: it stutters at every join.

    Rounding the vertex into a short quadratic Bezier lets the arm carry speed through
    the join. Two rules keep the rounding from hiding the corner:

      * Look-ahead. The blend may extend over the near-collinear run either side of the
        corner (mid-leg waypoints bend by a fraction of a degree), not merely over half
        of one waypoint spacing -- a planner-dense leg would otherwise leave no room to
        turn in. It stops at half the distance to the next real corner, so two blends
        can never overlap.
      * A curvature cap. Sub-segments of a short blend are far below one tick, and the
        per-vertex corner law simply does not see them -- left alone it hands back speeds
        whose lateral acceleration is many times amax. So the blend returns the arclength
        span it occupies together with the speed that arc can actually be turned at,
        ``sqrt(amax*L/|dw|_inf)`` for the per-joint direction change ``dw``, and the
        caller feeds it to the retimer's per-point ceiling.

    ``protect`` is an optional per-vertex boolean mask of junctions that must be crossed
    exactly. Rounding moves the tool tip: over the arm's whole workspace the translation
    Jacobian tops out at 0.72 m/rad, so a 0.0058 rad deviation is up to 4.2 mm of tip
    travel. That is small, but it is not checked against the swept-corridor margin, and
    the CLEARANCE probe cannot referee it -- its reserved-gap box reads negative on most
    healthy picks by construction, so it measures risk, not distance. So the caller
    protects every junction inside the canopy and rounds only where there is nothing to
    hit -- the basket run, the return home, the settles and rotates.

    ``max_dev_rad`` caps the Euclidean joint-space deviation from the original vertex;
    |x|_inf <= |x|_2, so it also caps the L-infinity deviation the rest of the retimer
    measures in. 0 = off.

    Returns ``(blended, vmap, caps)``:
      ``vmap[i]``  index in ``blended`` representing input vertex ``i`` (the caller needs
                   it to keep per-leg arclength bookkeeping exact across the rounding);
      ``caps``     list of ``(s_start, s_end, v_max)`` arclength spans on ``blended``.
    """
    P = np.asarray(path, dtype=np.float64)
    if P.ndim != 2 or len(P) < 3 or float(max_dev_rad) <= 0.0:
        return P, np.arange(len(P)), []
    dev = float(max_dev_rad)
    M = len(P)
    d = np.diff(P, axis=0)
    ln = np.linalg.norm(d, axis=1)
    good = ln > 1e-12
    u = np.zeros_like(d)
    u[good] = d[good] / ln[good][:, None]
    # cosang[i] is the turn at vertex i+1 (between segment i and segment i+1)
    cosang = np.full(M - 2, 1.0)
    for j in range(M - 2):
        if good[j] and good[j + 1]:
            cosang[j] = float(np.clip(u[j] @ u[j + 1], -1.0, 1.0))
    is_corner = (cosang < straight_cos) & (cosang > float(min_cos))
    if protect is None:
        keep_exact = np.zeros(M, dtype=bool)
    else:
        keep_exact = np.asarray(protect, dtype=bool)
        assert keep_exact.shape == (M,), "protect mask must have one value per vertex"

    orig_cum = np.concatenate([[0.0], np.cumsum(np.max(np.abs(d), axis=1))])
    seg_cum = np.concatenate([[0.0], np.cumsum(ln)])       # Euclidean, for span walking

    def _at(s):
        """Point at Euclidean arclength ``s`` along the polyline."""
        s = float(np.clip(s, 0.0, seg_cum[-1]))
        j = int(np.clip(np.searchsorted(seg_cum, s, side="right") - 1, 0, M - 2))
        f = (s - seg_cum[j]) / max(float(ln[j]), 1e-12)
        return P[j] + d[j] * f

    def _span_limit(i, side):
        """How far the blend may reach before it runs into the neighbouring corner."""
        lim = seg_cum[-1] - seg_cum[i] if side > 0 else seg_cum[i]
        rng = range(i + 1, M - 1) if side > 0 else range(i - 1, 0, -1)
        for j in rng:
            if is_corner[j - 1] or keep_exact[j]:
                lim = min(lim, 0.5 * abs(seg_cum[j] - seg_cum[i]))
                break
        return max(0.0, float(lim))

    def _choose_span(i):
        """Pick the half-span that buys the most speed within the deviation budget.

        The one-tick corner law is replaced by the physical one -- swapping the joint
        velocities across the blend needs ``v^2*|dw|_inf / L <= amax`` -- so a longer
        blend is worth more, right up to the point where absorbing the neighbouring
        curvature adds turn faster than it adds length. Walking outward with a fixed
        "keep it straight" tolerance cannot find that point on a cuRobo leg, which
        curves everywhere; evaluating a ladder of candidate spans and keeping the best
        cap does, and costs a handful of dot products per corner.
        """
        room = min(_span_limit(i, +1), _span_limit(i, -1))
        if room <= 1e-9:
            return 0.0, None, None, 0.0
        best = (0.0, None, None, 0.0)
        t = room
        for _ in range(7):
            if t <= 1e-9:
                break
            A = _at(seg_cum[i] - t)
            B = _at(seg_cum[i] + t)
            e0 = P[i] - A
            e1 = B - P[i]
            n0 = float(np.linalg.norm(e0))
            n1 = float(np.linalg.norm(e1))
            if min(n0, n1) > 1e-12:
                # Per-joint direction change, in the metric the retimer times in: it
                # moves at L-infinity arclength speed v, so joint velocities are
                # v * e/|e|_inf and the jump across the corner is v*|w1 - w0|_inf.
                # Holding it inside amax over the blend's own L-inf length is the
                # continuous form of the one-tick corner law.
                w0 = e0 / max(float(np.max(np.abs(e0))), 1e-12)
                w1 = e1 / max(float(np.max(np.abs(e1))), 1e-12)
                th = float(np.max(np.abs(w1 - w0)))
                # Deviation of Bezier(A, P[i], B) from the vertex, at its midpoint.
                mid = 0.25 * A + 0.5 * P[i] + 0.25 * B
                if float(np.linalg.norm(mid - P[i])) <= dev and th > 1e-9:
                    l_inf = (float(np.max(np.abs(e0))) + float(np.max(np.abs(e1))))
                    v_ok = float(np.sqrt(max(float(amax), 0.0) * l_inf / th))
                    if v_ok > best[0]:
                        best = (v_ok, A, B, th)
            t *= 0.5
        return best

    out = [P[0]]
    vmap = np.zeros(M, dtype=np.int64)
    caps = []
    cum = [0.0]                        # L-inf arclength of ``out``

    def _push(pt):
        cum.append(cum[-1] + float(np.max(np.abs(pt - out[-1]))))
        out.append(pt)

    skip_until = 0.0                   # L-inf arclength on the original path consumed
    for i in range(1, M - 1):
        if orig_cum[i] < skip_until - 1e-12:
            vmap[i] = len(out) - 1     # absorbed inside the previous blend
            continue
        if not is_corner[i - 1] or keep_exact[i]:
            vmap[i] = len(out)
            _push(P[i])
            continue
        v_ok, A, B, theta = _choose_span(i)
        if A is None or theta <= 1e-9:
            vmap[i] = len(out)
            _push(P[i])
            continue
        s0 = cum[-1] + float(np.max(np.abs(A - out[-1])))
        _push(A)
        mid = None
        for k in range(1, samples + 1):
            f = k / (samples + 1.0)
            q = (1.0 - f) ** 2 * A + 2.0 * (1.0 - f) * f * P[i] + f * f * B
            if mid is None and f >= 0.5:
                mid = len(out)
            _push(q)
        vmap[i] = len(out) - 1 if mid is None else mid
        _push(B)
        # Per-joint acceleration through the arc: v^2 * |dw|_inf / L <= amax, with L the
        # L-infinity arclength the retimer will actually measure over the blend.
        _L = max(cum[-1] - s0, 1e-12)
        caps.append((s0, cum[-1],
                     float(np.sqrt(max(float(amax), 0.0) * _L / theta))))
        # Vertices the blend swallowed must not be re-emitted after it.
        skip_until = orig_cum[i] + float(np.max(np.abs(B - P[i])))
    vmap[M - 1] = len(out)
    _push(P[-1])
    return np.asarray(out, dtype=np.float64), vmap, caps


def retime_section_jlimited(path, dt, vmax, amax, corner_ticks=2.0):
    """One 30 Hz timing law for a whole free-space section (concatenated legs).

    Trapezoid-on-arclength with via velocities, L-infinity joint metric:
      - geometry preserved (every sample lies on the polyline),
      - per-tick per-joint |dq| <= vmax*dt (hardware cap; holds across corners by
        the per-joint triangle inequality on the L-inf arclength),
      - acceleration bounded by amax via forward/backward passes,
      - corner speeds limited so the one-tick velocity jump 2*v*sin(theta/2) at a
        polyline corner fits within corner_ticks accel ticks -> bounded discrete
        jerk at leg junctions; a genuine reversal decays to a crawl, never a hold,
      - v=0 only at the section endpoints; every interior waypoint keeps a
        non-zero via velocity (no rest-to-rest junctions).

    ``vmax`` is either a scalar velocity cap or a per-point array (len == len(path))
    so a single section can slow specific legs (e.g. the gentle final approach) while
    the rest runs at the hardware ceiling; the accel passes below bridge the cap change
    smoothly so the section stays velocity-continuous.

    Returns (samples (S,6), cum_arclength_of_samples (S,)).
    """
    P = np.asarray(path, dtype=np.float64)
    vmax_arr = np.asarray(vmax, dtype=np.float64)
    if vmax_arr.ndim == 0:
        vmax_arr = np.full(len(P), float(vmax_arr), dtype=np.float64)
    else:
        vmax_arr = np.broadcast_to(vmax_arr.ravel(), (len(P),)).astype(np.float64).copy()
    vmax_floor = float(np.min(vmax_arr[vmax_arr > 1e-12])) if np.any(vmax_arr > 1e-12) else 1e-12
    if P.ndim != 2 or len(P) < 2:
        return P.copy(), np.zeros(max(len(P), 1), dtype=np.float64)
    seg = np.max(np.abs(np.diff(P, axis=0)), axis=1)
    keep = np.concatenate([[True], seg > 1e-10])           # drop zero-length steps
    P = P[keep]
    vmax_arr = vmax_arr[keep]
    if len(P) < 2:
        return P.copy(), np.zeros(len(P), dtype=np.float64)
    d = np.diff(P, axis=0)
    seg = np.max(np.abs(d), axis=1)
    dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    M = len(P)
    if M < 3:
        # A lone rest-to-rest leg (2 points): both endpoint velocities are 0 and there
        # is no interior via velocity, so the trapezoid law below would divide by ~0
        # (v[:-1]+v[1:] ~ 0 -> dt_seg ~ 1e9 -> np.arange(n) OOM/hang). A single short
        # move is genuinely rest-to-rest -> retime it with the bounded-step min-jerk law.
        Q = retime_joint_path_minjerk(P, max(vmax_floor * float(dt), 1e-9))
        if len(Q) > 1:
            s = np.concatenate([[0.0], np.cumsum(np.max(np.abs(np.diff(Q, axis=0)), axis=1))])
        else:
            s = np.zeros(len(Q), dtype=np.float64)
        return Q, s
    v = vmax_arr.astype(np.float64).copy()
    v[0] = 0.0
    v[-1] = 0.0
    if M > 2:                                              # corner speed law
        cosang = np.clip(np.einsum("ij,ij->i", dn[:-1], dn[1:]), -1.0, 1.0)
        half_sin = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - cosang)))
        lim = np.where(half_sin > 1e-6,
                       (amax * corner_ticks * dt) / (2.0 * half_sin), vmax_arr[1:-1])
        v[1:-1] = np.minimum(v[1:-1], lim)
    for i in range(1, M):                                  # forward accel pass
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2.0 * amax * seg[i - 1]))
    for i in range(M - 2, -1, -1):                         # backward decel pass
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * amax * seg[i]))
    # For M>=3 every interior velocity is provably > 0 (forward pass seeds v[1] from
    # v[0]=0 over seg>0), so v[:-1]+v[1:] > 0; the floor + n cap below are pure
    # defense-in-depth against any numerical edge (never let n explode to an OOM).
    dt_seg = 2.0 * seg / np.maximum(v[:-1] + v[1:], 1e-6)  # constant-accel per segment
    t = np.concatenate([[0.0], np.cumsum(dt_seg)])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    T = float(t[-1])
    n = int(np.ceil(T / dt + 1e-9)) + 1
    n_cap = int(np.ceil(float(cum[-1]) / max(vmax_floor * float(dt), 1e-12))) * 16 + M + 16
    n = min(n, n_cap)
    ts = np.minimum(np.arange(n, dtype=np.float64) * dt, T)
    idx = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, M - 2)
    tau = ts - t[idx]
    a_seg = (v[idx + 1] - v[idx]) / np.maximum(dt_seg[idx], 1e-12)
    s = cum[idx] + v[idx] * tau + 0.5 * a_seg * tau * tau  # v linear in t -> s quadratic
    s = np.clip(s, 0.0, cum[-1])
    s[-1] = cum[-1]
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, M - 2)
    local = (s - cum[j]) / np.maximum(seg[j], 1e-12)
    Q = P[j] + d[j] * local[:, None]
    Q[0] = P[0]
    Q[-1] = P[-1]
    return Q, s


def sample_near_joint_pose(center, rng, radius, qmin, qmax, min_linf=0.0):
    """Sample a clipped joint pose near ``center`` with optional minimum offset."""
    center = np.asarray(center, dtype=np.float64)
    radius = max(0.0, float(radius))
    qmin = np.asarray(qmin, dtype=np.float64)
    qmax = np.asarray(qmax, dtype=np.float64)
    if radius <= 0.0:
        return np.clip(center, qmin, qmax)
    min_linf = min(max(0.0, float(min_linf)), radius)
    best = None
    for _ in range(16):
        cand = np.clip(
            center + rng.uniform(-radius, radius, size=center.shape[0]),
            qmin,
            qmax,
        )
        best = cand
        if float(np.max(np.abs(cand - center))) >= min_linf:
            return cand
    if min_linf > 0.0 and best is not None and float(np.max(np.abs(best - center))) < min_linf:
        idx = int(rng.integers(0, center.shape[0]))
        direction = 1.0 if float(rng.random()) >= 0.5 else -1.0
        best[idx] = np.clip(center[idx] + direction * min_linf, qmin[idx], qmax[idx])
    return np.clip(best if best is not None else center, qmin, qmax)


def limit_gripper_command(target2, previous, max_step):
    """Apply the per-frame gripper limit and update the latched command in place."""
    target = np.asarray(target2, dtype=np.float32)
    limited = np.clip(target, previous - max_step, previous + max_step)
    previous[:] = limited
    return limited
