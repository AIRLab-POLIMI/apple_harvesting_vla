"""Deliberate contact packing for the ``tight_cluster`` special layout.

Drawing every apple independently in a small box around a shared centre cannot
satisfy "touching but not interpenetrating": apples are 7-9 cm across, so the
draws collide, the spawn collision fallback widens the search box by +-6 cm per
axis, and the group comes out spread instead of packed. Placing the centres
deliberately can.

``tight_cluster_centers`` builds the centre positions directly from the fruit
radii: every pair that can be mutually tangent is placed at exactly

    distance(i, j) = r_i + r_j + gap

which for 2 apples is a pair, for 3 an equilateral-ish triangle and for 4 a
tetrahedron -- all pairs touching, not just the pairs through an anchor. Five
or more equal spheres cannot all touch pairwise (four is the geometric
maximum), so extra apples are attached tangent to two existing ones, choosing
the candidate that keeps the group most compact.

``touching_line_centers`` builds the other touching layout: a horizontal
line where consecutive fruit touch at the same gap law while the rest of the
pairs sit a full fruit apart -- a row, not a blob.

This module is deliberately Isaac-free (numpy only) so the geometry can be
checked at scale in a plain Python environment.
"""

from __future__ import annotations

import numpy as np


# The fruit is a spheroid, not a sphere: the NVIDIA Apple asset measures
# 44.6 x 43.7 x 52.4 mm of semi-axis at spawn scale 1.0, i.e. taller than it is
# wide. `collision_geom.APPLE_NOMINAL_RADIUS` (50 mm) sits between the two, so a
# single scalar radius is wrong in both directions at once: two apples placed at
# nominal contact leave a real gap side by side, and overlap when stacked.
#
# Every builder here therefore works in a z-squashed space where the fruit is a
# true sphere of radius `a` (the horizontal semi-axis): the caller passes that
# radius plus `z_ratio = c / a`, the tangency maths runs unchanged, and the z
# coordinates are stretched back on the way out. Exact at contact; the only
# approximation is the small skin gap, which the stretch scales too (a vertical
# pair ends up `gap * z_ratio` apart).
#
# Keep in sync with scripts/collect/collision_geom.py:APPLE_MEASURED_SEMI.
APPLE_SEMI_AXES_M = (0.04462, 0.04370, 0.05235)
APPLE_Z_RATIO = APPLE_SEMI_AXES_M[2] / APPLE_SEMI_AXES_M[0]


def _stretch_z(pts: np.ndarray, z_ratio: float) -> np.ndarray:
    """Undo the z squash, about the group centroid so the centring survives."""
    if abs(z_ratio - 1.0) < 1e-12 or len(pts) == 0:
        return pts
    out = np.array(pts, dtype=float, copy=True)
    mid = out[:, 2].mean()
    out[:, 2] = mid + (out[:, 2] - mid) * float(z_ratio)
    return out


def _pair_distance(radii: list[float], i: int, j: int, gap: float) -> float:
    return float(radii[i] + radii[j] + gap)


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    """Uniform direction on the sphere (rejection-free via normals)."""
    while True:
        v = rng.normal(size=3)
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            return v / n


def _orthonormal_basis(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to ``e`` (deterministic given ``e``)."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(e[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    p = np.cross(e, helper)
    p /= np.linalg.norm(p)
    q = np.cross(e, p)
    return p, q


def _tangent_to_two(c_a: np.ndarray, c_b: np.ndarray, d_a: float, d_b: float,
                    phi: float) -> np.ndarray | None:
    """A point at distance ``d_a`` from ``c_a`` and ``d_b`` from ``c_b``.

    The solutions form a circle; ``phi`` selects the point on it. Returns None
    when the two spheres around ``c_a``/``c_b`` do not intersect.
    """
    ab = c_b - c_a
    L = float(np.linalg.norm(ab))
    if L < 1e-9 or L > d_a + d_b or L < abs(d_a - d_b):
        return None
    e = ab / L
    a = (L * L + d_a * d_a - d_b * d_b) / (2.0 * L)
    h_sq = d_a * d_a - a * a
    if h_sq < 0.0:
        return None
    h = float(np.sqrt(h_sq))
    p, q = _orthonormal_basis(e)
    return c_a + a * e + h * (np.cos(phi) * p + np.sin(phi) * q)


def _tangent_to_three(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray,
                      d0: float, d1: float, d2: float,
                      sign: float) -> np.ndarray | None:
    """Trilateration: the point at the three given distances from c0/c1/c2.

    Two mirror solutions exist through the c0-c1-c2 plane; ``sign`` picks one.
    Returns None when no real solution exists (spheres too far apart).
    """
    ex = c1 - c0
    L = float(np.linalg.norm(ex))
    if L < 1e-9:
        return None
    ex = ex / L
    v2 = c2 - c0
    i = float(np.dot(ex, v2))
    ey = v2 - i * ex
    ny = float(np.linalg.norm(ey))
    if ny < 1e-9:
        return None
    ey = ey / ny
    j = float(np.dot(ey, v2))
    ez = np.cross(ex, ey)

    x = (d0 * d0 - d1 * d1 + L * L) / (2.0 * L)
    y = (d0 * d0 - d2 * d2 + i * i + j * j - 2.0 * i * x) / (2.0 * j)
    z_sq = d0 * d0 - x * x - y * y
    if z_sq < 0.0:
        return None
    z = float(np.sqrt(z_sq))
    return c0 + x * ex + y * ey + sign * z * ez


def _min_gap(point: np.ndarray, r_point: float, centers: list[np.ndarray],
             radii: list[float], gap_indices: list[int]) -> float:
    """Smallest skin gap between ``point`` and the listed existing spheres."""
    best = float("inf")
    for k in gap_indices:
        d = float(np.linalg.norm(point - centers[k]))
        best = min(best, d - r_point - radii[k])
    return best


def tight_cluster_centers(radii: list[float], gap: float,
                          rng: np.random.Generator,
                          z_ratio: float = 1.0) -> np.ndarray:
    """Centre positions for a genuinely touching cluster, centred on its centroid.

    Every mutually-tangent pair sits at exactly ``r_i + r_j + gap``:

    - n=2: a touching pair along a random direction;
    - n=3: a triangle (all 3 pairs touching), in a random plane;
    - n=4: a tetrahedron (all 6 pairs touching), random handedness;
    - n>=5: each extra apple tangent to two existing ones (all-pairs tangency
      is geometrically impossible past four spheres), placed at the candidate
      angle that keeps the group most compact while never dipping below
      ``gap`` against any existing apple -- so the spawn-collision fallback in
      the reset never fires and never spreads the group.

    The random draws (direction, circle angles, mirror sign) make the cluster
    orientation isotropic, so no extra rigid rotation is needed.
    """
    n = len(radii)
    if n == 0:
        return np.zeros((0, 3))
    centers: list[np.ndarray] = [np.zeros(3)]
    if n >= 2:
        u = _random_unit(rng)
        centers.append(u * _pair_distance(radii, 0, 1, gap))
    if n >= 3:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        p = _tangent_to_two(centers[0], centers[1],
                            _pair_distance(radii, 0, 2, gap),
                            _pair_distance(radii, 1, 2, gap), phi)
        if p is None:  # unreachable for fruit-like radii; keep the group tight anyway
            p = centers[1] + _random_unit(rng) * _pair_distance(radii, 1, 2, gap)
        centers.append(p)
    if n >= 4:
        sign = 1.0 if rng.random() < 0.5 else -1.0
        p = _tangent_to_three(centers[0], centers[1], centers[2],
                              _pair_distance(radii, 0, 3, gap),
                              _pair_distance(radii, 1, 3, gap),
                              _pair_distance(radii, 2, 3, gap), sign)
        if p is None:
            # Degenerate fallback: tangent to apples 0 and 1 at a random angle
            # around their axis (still 5 of 6 pairs touching).
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            p = _tangent_to_two(centers[0], centers[1],
                                _pair_distance(radii, 0, 3, gap),
                                _pair_distance(radii, 1, 3, gap), phi)
        if p is None:
            p = centers[0] + _random_unit(rng) * _pair_distance(radii, 0, 3, gap)
        centers.append(p)

    # Defensive path for n>=5 (the tight_cluster count range of the reset never
    # reaches it): tangent to the two apples of a random existing pair, best-of-K
    # angles by compactness, valid only if >= gap from every existing apple.
    for idx in range(4, n):
        existing = list(range(idx))
        best_p, best_score = None, float("inf")
        for _ in range(48):
            a_i, b_i = rng.choice(existing, size=2, replace=False)
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            p = _tangent_to_two(centers[a_i], centers[b_i],
                                _pair_distance(radii, a_i, idx, gap),
                                _pair_distance(radii, b_i, idx, gap), phi)
            if p is None:
                continue
            if _min_gap(p, radii[idx], centers, radii, existing) < gap - 1e-9:
                continue
            score = float(sum(np.linalg.norm(p - centers[k]) for k in existing))
            if score < best_score:
                best_p, best_score = p, score
        if best_p is None:
            # Last resort: sit just outside the whole group, still at gap.
            direction = _random_unit(rng)
            best_p = centers[0] + direction * _pair_distance(radii, 0, idx, gap)
            step = 0.5 * max(radii)
            while _min_gap(best_p, radii[idx], centers, radii, existing) < gap - 1e-9:
                best_p = best_p + direction * step
        centers.append(best_p)

    pts = np.stack(centers, axis=0)
    return _stretch_z(pts - pts.mean(axis=0), z_ratio)



def touching_line_centers(radii: list[float], gap: float,
                          rng: np.random.Generator,
                          max_spans: tuple[float, float] | None = None,
                          z_ratio: float = 1.0) -> np.ndarray:
    """Centre positions for a horizontal line of touching apples.

    Colinear centres on a sampled horizontal heading; consecutive pairs sit at
    exactly ``r_i + r_{i+1} + gap`` -- the same gap law as the compact
    clusters. Only consecutive pairs touch: by colinearity the (i, i+2) skin
    gap is ``2*r_{i+1} + 2*gap`` (a full fruit apart). That is the point of a
    line -- do not "fix" the non-consecutive distances toward touching, that
    would turn the row back into a blob (``tight_cluster_centers`` is the
    layout for that).

    The heading angle is uniform in the horizontal plane, resampled until the
    line's x/y projections fit ``max_spans`` (usable x/y span, margins already
    subtracted): long lines physically cannot run depth-wise in a shallow
    volume, so near-end-on headings only occur for the short lines that fit
    them. Falls back to the wider axis if no sampled heading fits. Returns
    centres centred on their centroid (same convention as the cluster builder;
    pair with :func:`fit_cluster_to_bounds`).
    """
    n = len(radii)
    if n == 0:
        return np.zeros((0, 3))
    steps = [_pair_distance(radii, i, i + 1, gap) for i in range(n - 1)]
    length = float(sum(steps))

    u = None
    if max_spans is not None and n >= 2:
        x_avail, y_avail = float(max_spans[0]), float(max_spans[1])
        for _ in range(64):
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = np.array([np.cos(theta), np.sin(theta), 0.0])
            if length * abs(cand[0]) <= x_avail and length * abs(cand[1]) <= y_avail:
                u = cand
                break
        if u is None:
            u = np.array([0.0, 1.0, 0.0]) if y_avail >= x_avail else np.array([1.0, 0.0, 0.0])
    else:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        u = np.array([np.cos(theta), np.sin(theta), 0.0])

    pts = np.zeros((n, 3))
    for i, d in enumerate(steps):
        pts[i + 1] = pts[i] + d * u
    return _stretch_z(pts - pts.mean(axis=0), z_ratio)


def l_shape_centers(radii: list[float], gap: float,
                    rng: np.random.Generator,
                    max_spans: tuple[float, float] | None = None,
                    z_ratio: float = 1.0) -> np.ndarray:
    """Centre positions for an L: a horizontal arm and a vertical arm meeting
    at a shared corner fruit, consecutive pairs touching along both arms.

    The step follows the fruit radii, not a fixed spacing: with fruit 70-90 mm
    across, a shorter fixed step makes the arms interpenetrate by construction,
    the spawn-separation fallback then resamples the offenders inside a +-6 cm
    box, and what reaches the scene is neither an L nor touching. Of the
    deliberate layouts this is the one where a fixed step bites hardest, because
    the corner fruit has neighbours on two sides.

    Same gap law as the other two deliberate layouts:
    ``distance(i, i+1) = r_i + r_{i+1} + gap`` along each arm. Index 0 is the
    corner, and it is the point of the layout: it is the only fruit with a live
    neighbour on two perpendicular sides, which is the case the gap-thread has
    to solve twice over. The arms grow away from it, so a pick order that eats
    the arms first leaves the corner progressively freer -- the same property
    the row has, in two directions.

    Across the arms the nearest pair (first of each arm) sits at ``sqrt(2)``
    times the arm step, about half a fruit apart, so only the arms touch. The
    vertical arm runs along +-Z; the horizontal arm takes a heading in the
    horizontal plane, resampled until its span fits ``max_spans`` (usable x/y
    span, margins already subtracted) exactly as
    :func:`touching_line_centers` does. Returns centres on their centroid, to
    pair with :func:`fit_cluster_to_bounds`.
    """
    n = len(radii)
    if n == 0:
        return np.zeros((0, 3))
    if n == 1:
        return np.zeros((1, 3))
    # The horizontal arm takes the spare fruit: it is the arm the gripper must
    # thread along, and the vertical one is the arm it threads past.
    v_count = (n - 1) // 2
    h_count = (n - 1) - v_count
    h_start = 1 + v_count

    uz = np.array([0.0, 0.0, 1.0 if rng.random() < 0.5 else -1.0])

    h_steps = [_pair_distance(radii, 0 if k == 0 else h_start + k - 1,
                              h_start + k, gap) for k in range(h_count)]
    h_len = float(sum(h_steps))
    u = None
    if max_spans is not None and h_count:
        x_avail, y_avail = float(max_spans[0]), float(max_spans[1])
        for _ in range(64):
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = np.array([np.cos(theta), np.sin(theta), 0.0])
            if h_len * abs(cand[0]) <= x_avail and h_len * abs(cand[1]) <= y_avail:
                u = cand
                break
        if u is None:
            u = np.array([0.0, 1.0, 0.0]) if y_avail >= x_avail else np.array([1.0, 0.0, 0.0])
    else:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        u = np.array([np.cos(theta), np.sin(theta), 0.0])

    pts = np.zeros((n, 3))
    for i in range(1, v_count + 1):
        pts[i] = pts[i - 1] + _pair_distance(radii, i - 1, i, gap) * uz
    for k in range(h_count):
        i = h_start + k
        prev = 0 if k == 0 else i - 1
        pts[i] = pts[prev] + h_steps[k] * u
    return _stretch_z(pts - pts.mean(axis=0), z_ratio)


def fit_cluster_to_bounds(centers: np.ndarray, anchor: np.ndarray,
                          bounds: tuple[tuple[float, float], ...],
                          margin: float = 0.005) -> np.ndarray:
    """Place the cluster at ``anchor`` and shift it whole to fit the volume.

    The shift is rigid (per-axis translation of the entire group), so the
    exact pairwise distances from :func:`tight_cluster_centers` survive --
    unlike per-apple clamping, which would crush an edge-anchored cluster back
    into collision. ``margin`` matches the sampler's own 5 mm clamp so the
    shared final clamp becomes a no-op for these points.

    If an axis span ever exceeded the available range (impossible for <=5
    fruit in the production volume) the cluster is centred on that axis, and
    the caller's clamp may then still move individual points.
    """
    pts = centers - centers.mean(axis=0) + np.asarray(anchor, dtype=float)
    for k, (lo, hi) in enumerate(bounds):
        lo_m, hi_m = lo + margin, hi - margin
        span_lo, span_hi = float(pts[:, k].min()), float(pts[:, k].max())
        if hi_m - lo_m < span_hi - span_lo:
            shift = (lo_m + hi_m) / 2.0 - (span_lo + span_hi) / 2.0
        elif span_lo < lo_m:
            shift = lo_m - span_lo
        elif span_hi > hi_m:
            shift = hi_m - span_hi
        else:
            shift = 0.0
        pts[:, k] += shift
    return pts
