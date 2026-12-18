"""Geometry of the branch hanging above the apple (hedge_v2 only).

The branch is a nearly horizontal cylinder: one end sits above the stem
(the *socket* of the D6 joint), the other points toward the hedge.  This
module holds only the geometry -- no USD, no Isaac -- so the "room above"
criterion is checkable from the suite without starting the simulator.
The part that touches the scene lives in ``apple_picking_v2_env_cfg``.

Three quantities are derived, not chosen:

``branch_radius_m``
    Half the median diameter of the hedge's own branches, capped by the
    largest radius that still lets the branch spawn on the biggest apple at
    the lowest height.  Under the branch there must remain the
    skin gap the project already enforces between two apples at spawn
    (``RandomizationConfig.spawn_min_skin_gap_m``): a branch that
    interpenetrates the fruit preloads the stem joint and drives it toward
    the detach threshold, exactly the trouble ``spawn_min_skin_gap_m``
    exists to avoid.  See :func:`branch_radius_max_m` for the arithmetic.

``branch_length_m``
    The depth of the band the apples spawn in
    (``spawn_x_max - spawn_x_min``).  A branch that long, starting from
    where the apple sits and running toward the hedge, always ends up at
    least on the deepest plane an apple can spawn on -- that is, inside
    the foliage -- whatever point of the band it starts from.

``clearance``
    The required margin is ``branch radius + spawn_min_skin_gap_m``, always
    the same skin gap.

The "room above" criterion is therefore a single one, applied to all the
active apples (its own included): the cylinder, fattened by that margin,
must not touch any apple-ellipsoid; and the tip of the branch must lie inside
the hedge volume (see :func:`branch_is_clear`).  If it does not pass, that
apple stays without a branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .cluster_layout import APPLE_SEMI_AXES_M

# --- measured constants -----------------------------------------------------

#: Height of the socket (the stem) above the origin of the apple body, in metres
#: at scale 1.  Read from ``assets/usd/apple0.usda``: the ``socket`` prim
#: translated by z=10.2337 in the frame of the ``/World/Apple`` body, which
#: carries ``xformOp:scale:unitsResolve = 0.01`` (centimetres -> metres).
APPLE_SOCKET_Z_M = 0.1023365084443624

#: Default range of the branch height above the stem: 1-3 cm.  The lower bound is
#: the default ``height_min_m`` of :func:`branch_radius_m` / :func:`branch_radius_max_m`.
#: hedge_v2 draws its heights from its own range, ``V2_BRANCH_HEIGHT_MIN_M`` /
#: ``V2_BRANCH_HEIGHT_MAX_M`` in ``apple_picking_v2_env_cfg``.
BRANCH_HEIGHT_MIN_M = 0.010
BRANCH_HEIGHT_MAX_M = 0.030

#: Median diameter of the branches the hedge already has, on its woody mesh
#: (``env_hedge.usd``, prim ``/World/hedge/may/may_ncl1_2``, the mesh the
#: material with ``branch_tex.jpg`` is bound to; the leaves sit on another
#: mesh), over the branch sections cut by horizontal slices in the height band
#: the apples spawn in.  The branch above the apple takes the median, so it is as
#: thick as the ones around it instead of being a pole.
HEDGE_BRANCH_DIAMETER_M = 0.0096

#: Rounding step of the radius.  A tenth of a
#: millimetre: below the threshold of any visual or physical effect, it only
#: removes the edge case where the theoretical maximum radius and the required
#: margin coincide bit for bit.
_RADIUS_QUANTUM_M = 1e-4

#: Tolerance of the geometric comparisons (1 micrometre).
_EPS = 1e-6


def socket_above_centre_m(scale: float, *, socket_extra_up_m: float,
                          semi_axes=APPLE_SEMI_AXES_M) -> float:
    """How far the stem sits above the centre of the fruit, at this scale.

    The rigid body's root sits one vertical semi-axis below the centre
    (``_apple_pivot_to_centre``), the socket sits ``APPLE_SOCKET_Z_M * scale +
    socket_extra_up_m`` above the root: the difference is what is left.
    """
    return (APPLE_SOCKET_Z_M - float(semi_axes[2])) * float(scale) + float(socket_extra_up_m)


def branch_radius_m(*, socket_extra_up_m: float, apple_scale_max: float,
                    skin_gap_m: float, height_min_m: float = BRANCH_HEIGHT_MIN_M,
                    semi_axes=APPLE_SEMI_AXES_M,
                    hedge_diameter_m: float = HEDGE_BRANCH_DIAMETER_M) -> float:
    """The branch radius: that of the hedge's branches, never past the maximum.

    The size comes from the scene: half of
    :data:`HEDGE_BRANCH_DIAMETER_M`, the median diameter of the branches the
    hedge already has.  That value is capped, though, by :func:`branch_radius_max_m`,
    the largest radius that still lets the branch spawn on the biggest apple at
    the lowest height; the smaller of the two wins.
    """
    return min(
        round(0.5 * float(hedge_diameter_m) / _RADIUS_QUANTUM_M) * _RADIUS_QUANTUM_M,
        branch_radius_max_m(socket_extra_up_m=socket_extra_up_m,
                            apple_scale_max=apple_scale_max, skin_gap_m=skin_gap_m,
                            height_min_m=height_min_m, semi_axes=semi_axes),
    )


def branch_radius_max_m(*, socket_extra_up_m: float, apple_scale_max: float,
                        skin_gap_m: float, height_min_m: float = BRANCH_HEIGHT_MIN_M,
                        semi_axes=APPLE_SEMI_AXES_M) -> float:
    """The radius cap, from the tightest case it has to hold up.

    Tightest case: apple at the largest spawn scale, branch at the lowest
    height above the stem, and nothing else around.  That branch must spawn
    all the same, otherwise the knob is good for nothing; so the cap is the
    largest radius that still satisfies :func:`segment_clearance` there.

    With the apple below and the branch exactly above, the nearest point of
    the cylinder is its end, at ``H = socket_above_centre + height_min`` above
    the centre.  In the space where the ellipsoid becomes a unit sphere that
    point sits at ``d = H / (a_v * s)``; the guaranteed margin is
    ``(d - 1) * min(semi-axes) * s`` -- the same lower bound
    :func:`segment_clearance` uses, so the arithmetic agrees with the test --
    and it is required to be ``>= radius + gap``:

        r <= (H / (a_v * s) - 1) * a_min * s - gap

    The result is rounded down to :data:`_RADIUS_QUANTUM_M`.
    """
    a_min = float(min(semi_axes))
    a_v = float(semi_axes[2])
    s = float(apple_scale_max)
    height = float(height_min_m) + socket_above_centre_m(
        s, socket_extra_up_m=socket_extra_up_m, semi_axes=semi_axes)
    raw = (height / (a_v * s) - 1.0) * (a_min * s) - float(skin_gap_m)
    if raw <= 0.0:
        raise ValueError(
            "inconsistent geometry: no positive radius satisfies the skin gap "
            f"(height_min={height_min_m}, scale_max={apple_scale_max}, gap={skin_gap_m})")
    return math.floor(raw / _RADIUS_QUANTUM_M) * _RADIUS_QUANTUM_M


def branch_length_m(*, spawn_x_min: float, spawn_x_max: float) -> float:
    """Branch length: the depth of the band the apples spawn in.

    Starting from the apple and running toward the hedge, a branch this long
    always reaches at least the deepest plane an apple can spawn on, that is
    inside the foliage, whatever point of the band it starts from.
    """
    length = abs(float(spawn_x_max) - float(spawn_x_min))
    if length <= 0.0:
        raise ValueError("spawn band of zero depth: branch length undefined")
    return length


# --- types ------------------------------------------------------------------

@dataclass(frozen=True)
class AppleSolid:
    """An apple as an already-scaled ellipsoid, in world coordinates."""

    name: str
    centre: tuple[float, float, float]
    semi: tuple[float, float, float]


@dataclass(frozen=True)
class BranchPlan:
    """A placed branch: cylinder from ``near`` to ``far``, radius ``radius``."""

    apple_name: str
    near: tuple[float, float, float]
    far: tuple[float, float, float]
    centre: tuple[float, float, float]
    height_above_socket_m: float
    radius_m: float

    @property
    def axis(self) -> tuple[float, float, float]:
        return tuple(f - n for f, n in zip(self.far, self.near))  # type: ignore[return-value]

    def half_extents(self) -> tuple[float, float, float]:
        """Exact half-extents of the axis-aligned box that contains the cylinder.

        For a cylinder of unit axis ``d``, length ``L`` and radius ``r``, the
        half-extent along axis ``i`` is ``L/2*|d_i| + r*sqrt(1 - d_i^2)``: the
        first term is the projection of the axis, the second the radius of the
        projected base disc.  With ``d = (1,0,0)`` (a branch along world x) it gives
        ``(L/2, r, r)``, that is the box that circumscribes the cylinder
        exactly -- no margin invented at the two caps.
        """
        ax = self.axis
        length = math.sqrt(sum(c * c for c in ax))
        if length <= 0.0:
            return (self.radius_m, self.radius_m, self.radius_m)
        d = [c / length for c in ax]
        return tuple(0.5 * length * abs(d[i]) + self.radius_m * math.sqrt(max(0.0, 1.0 - d[i] * d[i]))
                     for i in range(3))  # type: ignore[return-value]

    def aabb(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Axis-aligned box circumscribing the cylinder, in world coordinates."""
        half = self.half_extents()
        lo = tuple(c - h for c, h in zip(self.centre, half))
        hi = tuple(c + h for c, h in zip(self.centre, half))
        return lo, hi  # type: ignore[return-value]

    def tip_aabb(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Box around the tip (the end toward the hedge), as thick as the branch."""
        lo = tuple(c - self.radius_m for c in self.far)
        hi = tuple(c + self.radius_m for c in self.far)
        return lo, hi  # type: ignore[return-value]


# --- geometry ----------------------------------------------------------------

def _segment_param_of_closest(p0, p1, q) -> float:
    """Parameter t in [0,1] of the point of segment p0->p1 nearest to q."""
    dx = [b - a for a, b in zip(p0, p1)]
    den = sum(c * c for c in dx)
    if den <= 0.0:
        return 0.0
    t = sum((qc - ac) * dc for qc, ac, dc in zip(q, p0, dx)) / den
    return min(1.0, max(0.0, t))


def segment_clearance(p0, p1, apple: AppleSolid) -> float:
    """Lower bound on the gap between the segment axis and the apple surface.

    The work happens in the space where the ellipsoid becomes a unit sphere
    (division by the semi-axes).  If in that space the segment passes at
    distance ``d >= 1`` from the centre, in the real space the distance from
    the surface is at least ``(d - 1) * min(semi-axes)``: it is a lower bound,
    so the criterion always errs on the "no branch" side, never on the
    interpenetration side.  Below the surface the value comes back negative.
    """
    semi = [max(float(s), 1e-9) for s in apple.semi]
    u0 = tuple((a - c) / s for a, c, s in zip(p0, apple.centre, semi))
    u1 = tuple((a - c) / s for a, c, s in zip(p1, apple.centre, semi))
    t = _segment_param_of_closest(u0, u1, (0.0, 0.0, 0.0))
    u = tuple(a + t * (b - a) for a, b in zip(u0, u1))
    d = math.sqrt(sum(c * c for c in u))
    return (d - 1.0) * min(semi)


def aabb_contains(aabb, lo, hi) -> bool:
    """Is the box [lo, hi] entirely inside ``aabb = (min, max)``?"""
    amin, amax = aabb
    return all(amin[i] - _EPS <= lo[i] and hi[i] <= amax[i] + _EPS for i in range(3))


def plan_branch(apple_name: str, socket, away_dir_xy, height_m: float,
                *, radius_m: float, length_m: float) -> BranchPlan:
    """Place the branch: near end above the stem, axis toward the hedge."""
    dx, dy = float(away_dir_xy[0]), float(away_dir_xy[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        raise ValueError("degenerate direction toward the hedge")
    dx, dy = dx / norm, dy / norm
    near = (float(socket[0]), float(socket[1]), float(socket[2]) + float(height_m))
    far = (near[0] + dx * length_m, near[1] + dy * length_m, near[2])
    centre = tuple(0.5 * (a + b) for a, b in zip(near, far))
    return BranchPlan(apple_name=apple_name, near=near, far=far, centre=centre,  # type: ignore[arg-type]
                      height_above_socket_m=float(height_m), radius_m=float(radius_m))


def branch_is_clear(plan: BranchPlan, apples, *, skin_gap_m: float,
                    hedge_aabb=None) -> tuple[bool, str]:
    """The "room above" criterion, in two pieces.

    1. The cylinder, fattened by ``radius + skin gap``, does not touch any of
       the active apples -- its own included.  It is this piece that denies the
       branch to an apple that has another one above it (the vertical stacks).
    2. The tip of the branch, with its thickness, is inside the hedge volume.
       Not the whole branch: the near end sits above the stem, and the apple it
       hangs from often sticks out in front of the foliage (the spawn band
       starts in front of the hedge's front face), so requiring the whole
       cylinder inside would deny the branch precisely to the apples farthest
       forward.  With the tip inside, the branch is anchored to the hedge and
       cannot poke out from behind, from above or from the side: the axis is
       horizontal, y and z are constant along the branch, so if the tip fits
       then all of it fits except the piece in front, which is intended.

    Returns ``(ok, reason)``; ``reason`` is empty when it passes.
    """
    need = float(plan.radius_m) + float(skin_gap_m)
    worst_name, worst = "", math.inf
    for apple in apples:
        gap = segment_clearance(plan.near, plan.far, apple)
        if gap < worst:
            worst_name, worst = apple.name, gap
    if worst < need - _EPS:
        return False, f"apple {worst_name} at {worst * 1000:.1f} mm ({need * 1000:.1f} needed)"
    if hedge_aabb is not None:
        lo, hi = plan.tip_aabb()
        if not aabb_contains(hedge_aabb, lo, hi):
            return False, "the tip does not reach inside the hedge"
    return True, ""


def plan_branches(sockets, apples, heights, away_dir_xy, *, radius_m: float,
                  length_m: float, skin_gap_m: float, hedge_aabb=None):
    """Plan the branches of a whole scene.

    ``sockets``  {apple name: world position of the stem}
    ``apples``   the ellipsoids of all the active apples (any order)
    ``heights``  {apple name: drawn height above the stem}

    Returns ``(plans, rejected)`` with ``rejected`` a list of ``(name, reason)``.
    """
    plans, rejected = [], []
    for apple in apples:
        socket = sockets.get(apple.name)
        height = heights.get(apple.name)
        if socket is None or height is None:
            rejected.append((apple.name, "stem socket or height missing"))
            continue
        plan = plan_branch(apple.name, socket, away_dir_xy, height,
                           radius_m=radius_m, length_m=length_m)
        ok, why = branch_is_clear(plan, apples, skin_gap_m=skin_gap_m, hedge_aabb=hedge_aabb)
        if ok:
            plans.append(plan)
        else:
            rejected.append((apple.name, why))
    return plans, rejected
