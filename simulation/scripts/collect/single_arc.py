"""Isaac-free geometry and timing for the opt-in single-arc approach.

All Cartesian quantities refer to the finger tip (link6 + 135.03 mm along +Z).
The quintic Bezier ends with nonzero horizontal radial tangent and zero second
derivative. Its last three controls are equally spaced on the entry line: the
join is geometrically C2, and is not a rest-to-rest minimum-jerk time law.
"""
from __future__ import annotations

import math

import numpy as np


ENTRY_M = 0.14
SLOW_M_S = 0.080
CRUISE_M_S = 0.30
DECEL_M = 0.12
SAMPLE_M = 0.002
MAX_LIFT_M = 0.20


class EntryReachability:
    """Conservative, seed-free rejection of an impossible Piper entry pose.

    The last two joint origins form a spherical wrist apart from joint6's
    small eccentricity. For a commanded tip (p, z), the wrist centre must lie
    in a ball around p - length*z. The ball includes that eccentricity and
    the arc IK's accepted errors (0.2 mm position, 0.05 rad orientation).
    Joint5 also bounds the angle between joint4's axis and the tool axis.

    Branch-and-bound over all of j1..j3 proves that these two necessary
    conditions cannot hold together. Bounds enclose whole joint boxes;
    neither a failed numerical IK nor a repeated diagnostic is a proof.
    Unresolved boxes, resource limits and unsupported models fail open.
    No pinocchio data (or planner state) is mutated by this check.
    """

    def __init__(self, model, tcp):
        self.supported = False
        tcp = np.asarray(tcp, dtype=np.float64)
        # Pinocchio containers are not always iterable with list(): depending on the
        # build, `model.parents` is a std::vector<unsigned long> with no registered
        # Python class, and list() raises TypeError. Indexing works on every build. The
        # check has to run here, at runtime: the pinocchio build inside Isaac differs from
        # the one a plain Python environment installs.
        def _seq(name, n):
            # The attribute access itself must be inside the try, not just the indexing:
            # with pybind11 it is `model.parents` itself that raises TypeError when the
            # C++ type has no registered Python class, before any indexing happens.
            try:
                container = getattr(model, name)
                return [container[i] for i in range(n)]
            except Exception:
                return None
        try:
            n_joints = int(model.njoints)
        except Exception:
            n_joints = 7
        parents = _seq("parents", n_joints)
        joints = _seq("joints", n_joints)
        placements = _seq("jointPlacements", n_joints)
        if parents is None:
            # On some builds `model.parents` is not readable from Python at all. The
            # property actually needed is "a serial chain of six revolute joints about
            # Z": if the joints and their placements can be read, they verify that
            # themselves, and the chain structure is implicit in a model built from a
            # URDF, so the parents check is skipped instead of disabling the precheck.
            if joints is not None and n_joints == 7:
                parents = [0] + list(range(6))
            else:
                return
        if joints is None or placements is None:
            return
        try:
            if (model.nq != 6 or model.nv != 6
                    or [int(p) for p in parents[1:]] != list(range(6))
                    or any(j.shortname() != "JointModelRZ" for j in joints[1:])
                    or tcp.shape != (3,) or not np.all(np.isfinite(tcp))
                    or np.any(tcp[:2] != 0) or tcp[2] < 0):
                return
        except Exception:
            return          # unexpected model -> the precheck disables itself rather than breaking the pick
        self.rot = np.array([m.rotation for m in placements[1:]])
        self.trans = np.array([m.translation for m in placements[1:]])
        if (np.any(self.trans[4] != 0) or not np.all(np.isfinite(self.rot))
                or not np.all(np.isfinite(self.trans))):
            return
        axis6 = self.rot[5, :, 2]
        length6 = float(self.trans[5] @ axis6)
        self.length = length6 + float(tcp[2])
        if self.length <= 0:
            return
        self.eccentricity = float(np.linalg.norm(self.trans[5] - length6 * axis6))
        self.wrist_angle = float(np.arccos(np.clip((self.rot[4] @ axis6)[2], -1., 1.)))
        # Maximum lever arm from each of j1..j3 to the joint4 origin.
        self.levers = np.array([np.sum(np.linalg.norm(self.trans[i + 1:4], axis=1))
                                for i in range(3)])
        self.supported = True

    def _centres(self, q):
        """Vectorised exact FK of the joint4 origin and axis at box centres."""
        rotation = np.broadcast_to(np.eye(3), (len(q), 3, 3)).copy()
        position = np.zeros((len(q), 3))
        for i in range(4):
            position += rotation @ self.trans[i]
            rotation = rotation @ self.rot[i]
            if i < 3:
                c, s = np.cos(q[:, i]), np.sin(q[:, i])
                rz = np.zeros((len(q), 3, 3))
                rz[:, 0, 0] = rz[:, 1, 1] = c
                rz[:, 1, 0], rz[:, 0, 1], rz[:, 2, 2] = s, -s, 1.
                rotation = rotation @ rz
        return position, rotation[:, :, 2]

    def excludes(self, position, rotation, qmin, qmax, *, max_depth=24, max_boxes=8192):
        """True is an impossibility certificate; False means only 'not excluded'."""
        if not self.supported:
            return False
        position, rotation, qmin, qmax = (np.asarray(v, dtype=np.float64)
                                         for v in (position, rotation, qmin, qmax))
        if (position.shape != (3,) or rotation.shape != (3, 3)
                or qmin.shape != (6,) or qmax.shape != (6,)
                or not all(np.all(np.isfinite(v)) for v in (position, rotation, qmin, qmax))
                or np.any(qmin > qmax)
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)):
            return False
        z = rotation[:, 2]
        target = position - self.length * z
        # Use the looser orientation tolerance accepted by _ik_pose, not its
        # usual convergence tolerance. Rounding slack makes boundary cases open.
        radius = 0.0002 + 2 * abs(self.length) * np.sin(0.05 / 2) + self.eccentricity + 1e-9
        angle = max(abs(qmin[4]), abs(qmax[4])) + self.wrist_angle + 0.05 + 1e-9
        centres = ((qmin[:3] + qmax[:3]) / 2)[None, :]
        half = ((qmax[:3] - qmin[:3]) / 2)[None, :]
        for depth in range(max_depth + 1):
            p, axis = self._centres(centres)
            # Telescoping rotations: a joint varying by h moves any downstream
            # point by <= 2*lever*sin(h/2), and its axis by <= h radians.
            distance_bound = 2 * np.sin(np.minimum(half, np.pi) / 2) @ self.levers
            angle_bound = np.minimum(np.pi, angle + np.sum(half, axis=1))
            keep = ((np.linalg.norm(p - target, axis=1) <= radius + distance_bound)
                    & (axis @ z >= np.cos(angle_bound) - 1e-12))
            # Couple position and orientation: the vector from wrist to tip
            # must itself be the tool axis (up to eccentricity + tip residual).
            # This avoids paying the full orientation allowance independently
            # in both tests, which leaves many impossible near-limit poses open.
            v = position - p
            length = np.linalg.norm(v, axis=1)
            error = distance_bound + self.eccentricity + 0.0002 + 1e-9
            direction = v / np.maximum(length[:, None], 1e-12)
            uncertainty = np.where(error < length,
                                   np.arcsin(np.minimum(1., error / np.maximum(length, 1e-12))),
                                   np.pi)
            wrist_bound = np.minimum(np.pi, angle - 0.05 + np.sum(half, axis=1) + uncertainty)
            keep &= ((np.abs(length - self.length) <= error)
                     & (direction @ z >= np.cos(np.minimum(np.pi, 0.05 + uncertainty)) - 1e-12)
                     & (np.sum(direction * axis, axis=1) >= np.cos(wrist_bound) - 1e-12))
            centres, half = centres[keep], half[keep]
            if not len(centres):
                return True
            if depth == max_depth or 2 * len(centres) > max_boxes:
                return False
            split = np.argmax(half * self.levers, axis=1)
            rows = np.arange(len(half))
            half[rows, split] /= 2
            offset = np.zeros_like(half)
            offset[rows, split] = half[rows, split]
            centres = np.vstack([centres - offset, centres + offset])
            half = np.vstack([half, half])
        return False


def controls(home, grasp, radial, lift=0.0, entry_m=None):
    """One monotone-height curve, or one maximum when lift > 0.

    The derivative's vertical Bezier controls have at most one sign change
    (+ to -). Variation diminution therefore forbids an internal minimum.
    ``lift`` raises the control polygon above the higher endpoint; it is not
    the actual tip rise, which is measured from FK when a candidate succeeds.
    """
    home, grasp, radial = (np.asarray(p, dtype=np.float64) for p in (home, grasp, radial))
    if any(p.shape != (3,) or not np.all(np.isfinite(p)) for p in (home, grasp, radial)):
        raise ValueError("home, grasp and radial must be finite 3-vectors")
    if not np.isfinite(lift) or lift < 0:
        raise ValueError("lift must be finite and nonnegative")
    radial = radial.copy()
    radial[2] = 0.0
    norm = float(np.linalg.norm(radial))
    if norm < 1e-9:
        raise ValueError("horizontal radial is zero")
    radial /= norm
    entry_m = ENTRY_M if entry_m is None else float(entry_m)
    if not np.isfinite(entry_m) or entry_m <= 0:
        raise ValueError("entry_m must be finite and positive")
    entry = grasp - entry_m * radial
    delta = entry - home
    forward = float(delta @ radial)
    if forward < 0.01:
        # A retarget already beyond E cannot traverse home->E->grasp without
        # reversing. Reject it explicitly instead of inventing another loop.
        raise ValueError("start is not at least 10 mm behind radial entry")
    tangent = min(float(np.linalg.norm(delta)), forward)
    p = np.array([home, home + delta / 5, home + 2 * delta / 5,
                  entry - 2 * tangent / 5 * radial,
                  entry - tangent / 5 * radial, entry])
    peak_control = max(float(home[2]), float(entry[2])) + float(lift)
    p[1, 2] = (home[2] + peak_control) / 2
    p[2, 2] = peak_control
    return p


def bezier(p, u):
    """Evaluate a Bezier of any degree, also useful for exact derivatives."""
    u = np.asarray(u, dtype=np.float64).reshape(-1, 1)
    degree = len(p) - 1
    return sum(math.comb(degree, i) * u**i * (1 - u)**(degree - i) * point
               for i, point in enumerate(p))


def sample_approach(home, grasp, radial, lift=0.0, entry_m=None):
    """Return (tip positions including both endpoints, index of E).

    The derivative control polygon bounds |dp/du|, so every sample interval
    is <= SAMPLE_M. E occurs once, and no zero-speed waypoint is inserted.

    ``entry_m`` is where the curve hands over to the straight radial line, i.e. how
    long that final line is. It is a written constant, not something the planner
    chooses, and it does not have to be 14 cm. Measure before changing it -- a longer
    line is more frames on a straight in-and-grasp, a shorter one leaves more of the
    reach to the curve.
    """
    entry_m = ENTRY_M if entry_m is None else float(entry_m)
    p = controls(home, grasp, radial, lift, entry_m)
    n = max(8, int(np.ceil(5 * np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) / SAMPLE_M)))
    curve = bezier(p, np.linspace(0, 1, n + 1))
    line = p[-1] + np.linspace(0, 1, int(np.ceil(entry_m / SAMPLE_M)) + 1)[1:, None] * (
        np.asarray(grasp) - p[-1])
    return np.vstack([curve, line]), n


def least_lift(solve, lift_min=0.0):
    """First feasible 10-mm lift rung at or above ``lift_min``, refined to <=1 mm.

    Feasibility can have disconnected IK branches: this is a bounded search
    within this curve family, not a claim of a global kinematic minimum.
    solve(lift) returns (candidate or None, diagnostic).

    ``lift_min`` raises the floor of the search. At the default 0 the result is
    the flattest feasible curve, whose height is monotone for most picks. A
    positive floor forces the control polygon above both endpoints, which by
    ``controls`` gives the curve exactly one maximum: the tip passes over the
    grasp and descends onto it instead of arriving level.
    """
    lift_min = float(lift_min)
    if not np.isfinite(lift_min) or lift_min < 0:
        raise ValueError("lift_min must be finite and nonnegative")
    lift_min = min(lift_min, MAX_LIFT_M)
    lower = lift_min
    for lift in np.linspace(lift_min, MAX_LIFT_M, 21):
        result, reason = solve(float(lift))
        if result is not None:
            upper = float(lift)
            while upper - lower > 0.001:
                mid = (lower + upper) / 2
                trial, trial_reason = solve(mid)
                if trial is None:
                    lower = mid
                else:
                    upper, result, reason = mid, trial, trial_reason
            return result, upper, reason
        lower = float(lift)
    return None, None, reason


def parse_speed_profile(text):
    """Read remaining-path mm:tip mm/s knots; empty means no extra ceiling.

    Distances start at zero and strictly increase; positive speeds must not
    decrease with distance. Endpoint speeds are held outside the table.
    """
    if not text.strip():
        return np.empty((0, 2), dtype=np.float64)
    error = ("single_arc_speed_profile: expected at least two mm:mm/s knots, "
             "starting at 0, with finite strictly increasing distances and "
             "positive nondecreasing speeds")
    try:
        knots = np.asarray([[float(x) for x in pair.split(":")]
                            for pair in text.split(",")], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(error) from exc
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.all(np.isfinite(knots)) or knots[0, 0] != 0.0
            or np.any(np.diff(knots[:, 0]) <= 0.0)
            or np.any(knots[:, 1] <= 0.0) or np.any(np.diff(knots[:, 1]) < 0.0)):
        raise ValueError(error)
    return knots


def speed_ceiling(remaining_m, slow=SLOW_M_S, cruise=CRUISE_M_S, decel=DECEL_M,
                  slow_from=ENTRY_M, speed_profile="", arrival=None, entry_m=ENTRY_M,
                  total_m=None):
    """``slow`` (80 mm/s) on the final 14 cm, reached progressively from ``cruise``
    (300 mm/s) over the prior ``decel`` (12 cm). The defaults are the module constants;
    the collector passes its single_arc_* tuning knobs. ``slow_from`` decouples
    timing from the geometric entry: cruise above slow_from + decel, slow below
    slow_from. It does not shorten the 14-cm radial line.

    Optional ``speed_profile`` adds a piecewise-linear ceiling in remaining
    tip path length, not Euclidean distance to the grasp. It is combined by min
    with the existing law; it cannot raise any existing ceiling. Empty preserves
    the distance-threshold calculation exactly. The retimer still stops at the endpoint,
    independently of the table's positive speed there.

    ``arrival`` (m/s, scalar or per-sample) switches to the geometric law, which
    drops ``slow``, ``slow_from`` and ``decel`` -- three written numbers. The same
    smoothstep runs from ``cruise`` at the start of the approach to ``arrival`` over
    the whole of it, with only the arc's own two ends as anchors: ``total_m``, the
    tip path the curve actually has, and ``entry_m``, where it hands over to the
    straight radial line and the arrival cap takes over entirely.

    No band length is written. An absolute ``decel`` (in mm) consumes a different share
    of a near pick than of a far one, so the same written numbers put the brake onset
    at different fractions of the journey. Normalising by
    ``total_m`` anchors the braking to the path, not to the millimetre: the onset is the
    same fraction of the path and the profile has the same shape at every reach instead
    of being a side-effect of it.

    Neither regime is a written tip speed. ``cruise`` is the section's speed limit,
    and ``arrival`` is built by ``tip_speed_caps`` per sample from the arm's own
    joint ceiling through the tip Jacobian, so one fraction of the arm's limit
    gives a different Cartesian speed wherever the arm is more or less extended.
    The distance-threshold law loses that: below ``slow_from`` its ceiling is
    constant by construction, the same tip speed on every pick of every reach.

    The ceiling stays positive at the grasp: the retimer owns the stop.
    A ceiling that vanished there would make the last millimetres crawl, since the
    time to close the final gap under a ceiling proportional to it diverges.
    """
    if (not all(np.isfinite(x) for x in (slow, cruise, decel, slow_from))
            or not 0 < slow <= cruise or decel < 0 or slow_from < 0):
        raise ValueError("require finite 0 < slow <= cruise, decel >= 0, slow_from >= 0")
    if arrival is None:
        u = np.clip((np.asarray(remaining_m) - slow_from) / max(float(decel), 1e-9), 0.0, 1.0)
        base = float(slow)
        smooth = u**3 * (10 + u * (-15 + 6 * u))
        ceiling = base + (float(cruise) - base) * smooth
    else:
        if not np.isfinite(entry_m) or entry_m <= 0:
            raise ValueError("entry_m must be finite and positive")
        arrival = np.asarray(arrival, dtype=np.float64)
        if not np.all(np.isfinite(arrival)) or np.any(arrival <= 0):
            raise ValueError("arrival must be finite and positive")
        if total_m is None:
            total_m = float(np.max(remaining_m)) if np.size(remaining_m) else entry_m
        if not np.isfinite(total_m) or total_m <= 0:
            raise ValueError("total_m must be finite and positive")
        span = max(float(total_m) - float(entry_m), 1e-9)
        u = np.clip((np.asarray(remaining_m) - float(entry_m)) / span, 0.0, 1.0)
        # An arrival cap above cruise would accelerate into the grasp.
        base = np.minimum(arrival, float(cruise))
        smooth = u**3 * (10 + u * (-15 + 6 * u))
        ceiling = base + (float(cruise) - base) * smooth
    knots = parse_speed_profile(speed_profile)
    if len(knots):
        profile = np.interp(np.asarray(remaining_m) * 1000.0,
                            knots[:, 0], knots[:, 1]) / 1000.0
        ceiling = np.minimum(ceiling, profile)
    return ceiling


def tip_speed_caps(path, fk, jacobian, slow=SLOW_M_S, cruise=CRUISE_M_S, decel=DECEL_M,
                   slow_from=ENTRY_M, speed_profile="", arrival_rad_s=None,
                   entry_m=ENTRY_M):
    """Convert m/s to the retimer's L-infinity joint-arclength rad/s.

    Use the tip Jacobian, including the rotating 135-mm offset. Bound both
    ends of each segment by its worst endpoint/midpoint derivative, with a
    2% interpolation margin. The caller densifies joint segments to <=.01 rad.
    Adjacent caps share the stricter value; forward/backward timing passes
    perform acceleration/deceleration without stopping at E.

    ``arrival_rad_s`` selects the geometric law of ``speed_ceiling``. It is a
    joint speed (L-infinity rad/s, normally a fraction of the arm's own
    ceiling), and the tip speed it allows at the grasp is
    ``arrival_rad_s * ratio`` -- the same ratio this function already computes to
    convert the ceiling back into the retimer's units. So the arrival is written
    once, where the robot's limit actually lives, and the Cartesian speed that
    comes out of it is whatever the arm's extension gives at that sample: it is
    read off the geometry, not typed. Per segment, so a pick that reaches further
    arrives faster than one that reaches close. None keeps the distance-threshold law.
    """
    p = np.asarray(path, dtype=np.float64)
    tips = np.array([fk(q)[0] for q in p])
    remaining = np.r_[np.cumsum(np.linalg.norm(np.diff(tips, axis=0), axis=1)[::-1])[::-1], 0.0]
    caps = np.full(len(p), np.inf)
    jac = [jacobian(q) for q in p]
    # The ratios come first: under the geometric law the ceiling itself depends on
    # them, so they cannot be computed inside the same pass that consumes it.
    ratios = np.zeros(len(p) - 1)
    for i, delta in enumerate(np.diff(p, axis=0)):
        ds = float(np.max(np.abs(delta)))
        if ds < 1e-10:
            continue
        direction = delta / ds
        ratios[i] = max(float(np.linalg.norm(j @ direction)) for j in
                        (jac[i], jacobian((p[i] + p[i + 1]) / 2), jac[i + 1]))
    if arrival_rad_s is None:
        ceilings = speed_ceiling(remaining, slow, cruise, decel, slow_from, speed_profile)
    else:
        if not np.isfinite(arrival_rad_s) or arrival_rad_s <= 0:
            raise ValueError("arrival_rad_s must be finite and positive")
        # Sample i+1 is capped over segment i, so it takes segment i's ratio. A
        # degenerate segment keeps the nearest usable ratio rather than a zero
        # arrival, which speed_ceiling rejects.
        usable = ratios[ratios > 1e-10]
        if not len(usable):
            return caps
        per_sample = np.where(ratios > 1e-10, ratios, float(np.median(usable)))
        # Sample i+1 is what segment i is capped by, in both branches; index 0 is
        # never read. Filling it keeps the two branches the same shape.
        ceilings = np.empty(len(p), dtype=np.float64)
        ceilings[0] = 0.0
        ceilings[1:] = speed_ceiling(
            remaining[1:], slow, cruise, decel, slow_from, speed_profile,
            arrival=float(arrival_rad_s) * per_sample, entry_m=entry_m,
            total_m=float(remaining[0]))
    for i, ratio in enumerate(ratios):
        if ratio > 1e-10:
            cap = float(ceilings[i + 1]) / (1.02 * ratio)
            caps[i:i + 2] = np.minimum(caps[i:i + 2], cap)
    return caps
