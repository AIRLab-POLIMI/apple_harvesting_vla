"""Special layouts for the collection: apple arrangements that random scenes rarely produce, such as rows, stacks,
apples at the edges of the volume and clusters of touching apples. Plain numpy, no Isaac.

`special` draws one layout by weight. A builder returns the roots (lower poles) of the apples in slots 0 ... n-1
inside the volume [lo, hi] (3,), in metres from the arm root: `builder(rng, n, anchor, scales, lo, hi)`, where
`anchor` is a point of the volume drawn with a bias toward its edges and `scales` (n,) are the apple scales.
"""
import numpy as np

from harvest.scenes import APPLE_SEMI_AXES_M

Z_RATIO = APPLE_SEMI_AXES_M[2] / APPLE_SEMI_AXES_M[0]     # z squash factor: in squashed space the apple is a sphere
TOUCH_GAP_M = 0.003     # skin gap of touching apples: 1 mm over the gap `sample` enforces, so none is redrawn
LAYOUTS = (     # weight, name, apple count drawn in [lo, hi)
    (3, "horizontal_line", (3, 5)), (3, "vertical_stack", (3, 5)), (5, "tight_cluster", (3, 5)),
    (4, "touching_line", (3, 6)), (1, "opposite_corners", (2, 3)), (1, "four_corners", (4, 5)),
    (1, "single_extreme", (1, 2)), (2, "all_same_side", (3, 5)), (1, "five_spread", (5, 6)), (1, "diagonal", (3, 6)),
    (4, "l_shape", (4, 6)), (1, "depth_gradient", (3, 6)), (2, "arc", (4, 6)), (1, "top_bottom_split", (3, 5)),
    (1, "triangle", (3, 4)), (1, "zigzag", (4, 6)), (3, "center_fill", (2, 5)),
)


def special(rng: np.random.Generator, scales: tuple[float, ...], lo: np.ndarray, hi: np.ndarray) -> tuple[str, np.ndarray]:
    """Draw a layout by weight; return its name and the roots (n, 3), 5 mm inside the volume [lo, hi]."""
    anchor = np.array([edge_biased(rng, lo[k], hi[k]) for k in range(3)])
    weights = np.array([w for w, _, _ in LAYOUTS], dtype=float)
    _, label, (n_lo, n_hi) = LAYOUTS[int(rng.choice(len(LAYOUTS), p=weights / weights.sum()))]
    n = int(rng.integers(n_lo, n_hi))
    points = np.array(BUILDERS[label](rng, n, anchor, np.array(scales[:n]), lo, hi), dtype=float)
    return label, np.clip(points, lo + 0.005, hi - 0.005)


def edge_biased(rng, lo: float, hi: float, margin: float = 0.02) -> float:
    """A value in [lo, hi]: half of the time in the outer 30 % on either side, otherwise anywhere `margin` inside."""
    if rng.random() >= 0.5:
        return rng.uniform(lo + margin, hi - margin)
    outer = 0.3 * (hi - lo)
    return rng.uniform(lo + margin, lo + outer) if rng.random() < 0.5 else rng.uniform(hi - outer, hi - margin)


def jitter(rng, value: float, amp: float = 0.015) -> float:
    return value + rng.uniform(-amp, amp)


def spaced(rng, n: int, step_min: float, span: float) -> np.ndarray:
    """n offsets from 0 along an axis with this span: each step is drawn between step_min and an equal division of
    the span minus 2 cm at each end. If step_min exceeds that division, every step is step_min and the offsets overrun
    the span; `special` clips the roots to the volume."""
    room = span - 0.04
    steps = rng.uniform(step_min, max(step_min, room / max(n - 1, 1)), size=n - 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def horizontal_line(rng, n, anchor, scales, lo, hi):
    """A row along y at one height, with gaps from nearly touching up to the whole width."""
    ys = spaced(rng, n, 2 * APPLE_SEMI_AXES_M[0] * scales.max() + 0.006, hi[1] - lo[1])
    y0 = rng.uniform(lo[1] + 0.02, max(lo[1] + 0.02, hi[1] - 0.02 - ys[-1]))
    z = rng.uniform(lo[2] + 0.02, hi[2] - 0.02)
    return [(jitter(rng, anchor[0]), y0 + y, jitter(rng, z)) for y in ys]


def vertical_stack(rng, n, anchor, scales, lo, hi):
    """A column, with gaps from nearly touching (the fruit is taller than wide) up to the whole height."""
    zs = spaced(rng, n, 2 * APPLE_SEMI_AXES_M[0] * scales.max() * Z_RATIO + 0.006, hi[2] - lo[2])
    z0 = rng.uniform(lo[2] + 0.02, max(lo[2] + 0.02, hi[2] - 0.02 - zs[-1]))
    return [(jitter(rng, anchor[0]), jitter(rng, anchor[1]), z0 + z) for z in zs]


def opposite_corners(rng, n, anchor, scales, lo, hi):
    ys = (lo[1] + 0.02, hi[1] - 0.02)[::1 if rng.random() < 0.5 else -1]
    zs = (lo[2] + 0.02, hi[2] - 0.02)[::1 if rng.random() < 0.5 else -1]
    xs = (rng.uniform(lo[0], lo[0] + 0.05), rng.uniform(hi[0] - 0.05, hi[0]))
    return [(jitter(rng, x), jitter(rng, y), jitter(rng, z)) for x, y, z in zip(xs, ys, zs)]


def four_corners(rng, n, anchor, scales, lo, hi):
    x = edge_biased(rng, lo[0], hi[0])
    corners = [(rng.uniform(*ys), rng.uniform(*zs)) for zs in ((hi[2] - 0.05, hi[2]), (lo[2], lo[2] + 0.05))
               for ys in ((lo[1], lo[1] + 0.04), (hi[1] - 0.04, hi[1]))]
    return [(jitter(rng, x), jitter(rng, y), jitter(rng, z)) for y, z in corners]


def single_extreme(rng, n, anchor, scales, lo, hi):
    """One apple at the edge of axis `first` and, except for (first, second) = (1, 0) and (2, 1), of a second axis;
    its y and z are drawn with a bias toward their edges in any case."""
    first, second = int(rng.integers(0, 3)), int(rng.integers(0, 2))
    p = [rng.uniform(lo[0] + 0.02, hi[0] - 0.02), edge_biased(rng, lo[1], hi[1]), edge_biased(rng, lo[2], hi[2])]
    inset = (0.01, 0.02, 0.02)
    edge = lambda k: hi[k] - inset[k] if rng.random() < 0.5 else lo[k] + inset[k]
    p[first] = edge(first)
    if second == 0 and first != 1:
        p[1] = edge(1)
    elif second == 1 and first != 2:
        p[2] = edge(2)
    return [tuple(jitter(rng, v) for v in p)]


def all_same_side(rng, n, anchor, scales, lo, hi):
    mid = (lo[1] + hi[1]) / 2
    side = (mid + 0.02, hi[1]) if rng.random() < 0.5 else (lo[1], mid - 0.02)
    return [(jitter(rng, rng.uniform(lo[0] + 0.02, hi[0] - 0.02)), jitter(rng, rng.uniform(*side)),
             jitter(rng, rng.uniform(lo[2] + 0.02, hi[2] - 0.02))) for _ in range(n)]


def five_spread(rng, n, anchor, scales, lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    regions = (((x0, x0 + 0.05), (y0, y0 + 0.06), (z0, z0 + 0.08)),
               ((x1 - 0.05, x1), (y1 - 0.06, y1), (z1 - 0.08, z1)),
               ((x0 + 0.02, x1 - 0.02), (y0, y0 + 0.06), (z1 - 0.08, z1)),
               ((x0 + 0.02, x1 - 0.02), (y1 - 0.06, y1), (z0, z0 + 0.08)),
               ((x0 + 0.05, x1 - 0.05), (y0 + 0.06, y1 - 0.06), (z0 + 0.08, z1 - 0.08)))
    return [tuple(jitter(rng, rng.uniform(*axis)) for axis in region) for region in regions]


def diagonal(rng, n, anchor, scales, lo, hi):
    ends = [(lo[k] + 0.02, hi[k] - 0.02)[::1 if rng.random() < 0.5 else -1] for k in range(3)]
    return [tuple(jitter(rng, a + (b - a) * t) for a, b in ends) for t in np.linspace(0.0, 1.0, n)]


def depth_gradient(rng, n, anchor, scales, lo, hi):
    xs = np.linspace(lo[0] + 0.02, hi[0] - 0.02, n)
    return [(jitter(rng, x), jitter(rng, edge_biased(rng, lo[1] + 0.02, hi[1] - 0.02)),
             jitter(rng, edge_biased(rng, lo[2] + 0.02, hi[2] - 0.02))) for x in xs]


def arc(rng, n, anchor, scales, lo, hi):
    """Half an ellipse in the y-z plane, at a random rotation."""
    r_y, r_z = (hi[1] - lo[1]) * rng.uniform(0.30, 0.48), (hi[2] - lo[2]) * rng.uniform(0.30, 0.48)
    cy, cz = edge_biased(rng, lo[1] + 0.02, hi[1] - 0.02), edge_biased(rng, lo[2] + 0.02, hi[2] - 0.02)
    turn = rng.uniform(0.0, 2 * np.pi)
    return [(jitter(rng, edge_biased(rng, lo[0] + 0.02, hi[0] - 0.02)), jitter(rng, cy + r_y * np.cos(a + turn)),
             jitter(rng, cz + r_z * np.sin(a + turn))) for a in np.linspace(0.0, np.pi, n)]


def top_bottom_split(rng, n, anchor, scales, lo, hi):
    bands = [(hi[2] - 0.08, hi[2])] * (n // 2) + [(lo[2], lo[2] + 0.08)] * (n - n // 2)
    return [(jitter(rng, rng.uniform(lo[0], hi[0])), jitter(rng, edge_biased(rng, lo[1], hi[1])),
             jitter(rng, rng.uniform(*band))) for band in bands]


def triangle(rng, n, anchor, scales, lo, hi):
    x = edge_biased(rng, lo[0] + 0.02, hi[0] - 0.02)
    r = min(hi[1] - lo[1], hi[2] - lo[2]) * rng.uniform(0.25, 0.42)
    cy, cz = edge_biased(rng, lo[1] + 0.02, hi[1] - 0.02), edge_biased(rng, lo[2] + 0.02, hi[2] - 0.02)
    turn = rng.uniform(0.0, 2 * np.pi)
    return [(jitter(rng, x), jitter(rng, cy + r * np.cos(turn + i * 2 * np.pi / 3)),
             jitter(rng, cz + r * np.sin(turn + i * 2 * np.pi / 3))) for i in range(n)]


def zigzag(rng, n, anchor, scales, lo, hi):
    mid = (lo[1] + hi[1]) / 2
    sides = ((lo[1] + 0.02, mid - 0.02), (mid + 0.02, hi[1] - 0.02))
    return [(jitter(rng, edge_biased(rng, lo[0] + 0.02, hi[0] - 0.02)), jitter(rng, rng.uniform(*sides[i % 2])),
             jitter(rng, z)) for i, z in enumerate(np.linspace(lo[2] + 0.03, hi[2] - 0.03, n))]


def center_fill(rng, n, anchor, scales, lo, hi):
    mid_lo, mid_hi = lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)
    return [(jitter(rng, rng.uniform(lo[0] + 0.02, hi[0] - 0.02)), jitter(rng, rng.uniform(mid_lo[1], mid_hi[1])),
             jitter(rng, rng.uniform(mid_lo[2], mid_hi[2]))) for _ in range(n)]


# --- touching layouts: centres placed so the skins touch, in the squashed space where apples are spheres ---

def tight_cluster(rng, n, anchor, scales, lo, hi):
    """Three apples all touching (a triangle in a random plane) or four (a tetrahedron)."""
    assert n in (3, 4), f"a tight cluster has 3 or 4 apples, not {n}"
    d = touching_distances(scales)
    centres = [np.zeros(3), unit(rng) * d[0, 1]]
    centres.append(tangent_to_two(centres[0], centres[1], d[0, 2], d[1, 2], rng.uniform(0.0, 2 * np.pi)))
    if n == 4:
        centres.append(tangent_to_three(centres, d[:3, 3], 1.0 if rng.random() < 0.5 else -1.0))
    return roots_in_volume(np.array(centres), anchor, scales, lo, hi)


def touching_line(rng, n, anchor, scales, lo, hi):
    """A straight horizontal row, each apple touching the next, at a heading that fits the volume."""
    d = touching_distances(scales)
    steps = [d[i, i + 1] for i in range(n - 1)]
    heading = fitting_heading(rng, sum(steps), lo, hi)
    centres = np.concatenate([[0.0], np.cumsum(steps)])[:, None] * heading
    return roots_in_volume(centres, anchor, scales, lo, hi)


def l_shape(rng, n, anchor, scales, lo, hi):
    """Two arms of touching apples from a corner apple (index 0): one vertical (up or down) and one horizontal; the
    horizontal arm is one apple longer with 4 apples, and equally long with 5."""
    d = touching_distances(scales)
    v_count = (n - 1) // 2
    up = np.array([0.0, 0.0, 1.0 if rng.random() < 0.5 else -1.0])
    arm = [0] + list(range(1 + v_count, n))      # the horizontal arm, from the corner
    heading = fitting_heading(rng, sum(d[a, b] for a, b in zip(arm, arm[1:])), lo, hi)
    centres = np.zeros((n, 3))
    for i in range(1, v_count + 1):
        centres[i] = centres[i - 1] + d[i - 1, i] * up
    for a, b in zip(arm, arm[1:]):
        centres[b] = centres[a] + d[a, b] * heading
    return roots_in_volume(centres, anchor, scales, lo, hi)


def touching_distances(scales: np.ndarray) -> np.ndarray:
    """(n, n) centre distances at which two apples touch with a TOUCH_GAP_M gap (squashed space)."""
    radius = APPLE_SEMI_AXES_M[0] * scales
    return radius[:, None] + radius[None, :] + TOUCH_GAP_M


def unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def tangent_to_two(a, b, d_a, d_b, phi) -> np.ndarray:
    """A point at distance d_a from a and d_b from b: on the circle of solutions, at angle phi."""
    ab = b - a
    length = np.linalg.norm(ab)
    e = ab / length
    along = (length ** 2 + d_a ** 2 - d_b ** 2) / (2 * length)
    p = np.cross(e, [1.0, 0.0, 0.0] if abs(e[0]) < 0.9 else [0.0, 1.0, 0.0])
    p /= np.linalg.norm(p)
    return a + along * e + np.sqrt(d_a ** 2 - along ** 2) * (np.cos(phi) * p + np.sin(phi) * np.cross(e, p))


def tangent_to_three(c, d, sign) -> np.ndarray:
    """A point at distances d (3,) from c[0], c[1], c[2], on the `sign` side of their plane (trilateration)."""
    length = np.linalg.norm(c[1] - c[0])
    ex = (c[1] - c[0]) / length
    i = ex @ (c[2] - c[0])
    ey = c[2] - c[0] - i * ex
    ey /= np.linalg.norm(ey)
    j = ey @ (c[2] - c[0])
    x = (d[0] ** 2 - d[1] ** 2 + length ** 2) / (2 * length)
    y = (d[0] ** 2 - d[2] ** 2 + i ** 2 + j ** 2 - 2 * i * x) / (2 * j)
    return c[0] + x * ex + y * ey + sign * np.sqrt(d[0] ** 2 - x ** 2 - y ** 2) * np.cross(ex, ey)


def fitting_heading(rng, length: float, lo, hi) -> np.ndarray:
    """A horizontal direction along which `length` fits the volume (1 cm spare), from up to 64 draws; else along y."""
    for _ in range(64):
        theta = rng.uniform(0.0, 2 * np.pi)
        heading = np.array([np.cos(theta), np.sin(theta), 0.0])
        if all(length * abs(heading[k]) <= hi[k] - lo[k] - 0.01 for k in (0, 1)):
            return heading
    return np.array([0.0, 1.0, 0.0])


def roots_in_volume(centres, anchor, scales, lo, hi) -> np.ndarray:
    """Convert centres (n, 3) in squashed space to roots: unsquash z, place each root one vertical semi-axis below its
    centre, put the group mean on the anchor, then shift the whole group (without squeezing it) 5 mm inside the
    volume."""
    pts = centres - centres.mean(axis=0)
    pts[:, 2] = pts[:, 2] * Z_RATIO - APPLE_SEMI_AXES_M[2] * scales
    pts += anchor - pts.mean(axis=0)
    low, high = lo + 0.005, hi - 0.005
    span_lo, span_hi = pts.min(axis=0), pts.max(axis=0)
    shift = np.where(high - low < span_hi - span_lo, (low + high - span_lo - span_hi) / 2,
                     np.maximum(low - span_lo, 0.0) + np.minimum(high - span_hi, 0.0))
    return pts + shift


BUILDERS = {name: globals()[name] for _, name, _ in LAYOUTS}
