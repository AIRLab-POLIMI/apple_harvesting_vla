"""Scenes for the automatic collection on the hedge, hedge_v1 (`HEDGE_V1`) and hedge_v2 (`HEDGE_V2`), each a
`harvest.scenes.Scene` with its `Setup`, staged by the Stager like an eval scene. No Isaac. Drawn values:
- the scale of each apple slot, fixed per environment (`slot_scales`) and drawn from a seed;
- the sun, sky dome and backdrop, shared by all environments (`world`) and drawn for each round of episodes that the
  environments run in parallel;
- per episode (`scene`): the apples (a random scene or, with probability `special_prob`, one of the special layouts
  in `layouts`), one texture for all of them, the lamp, and whether the arm rests at home after finishing; the arm
  starts at its reset pose.

hedge_v2 places the apples as hedge_v1 does, with brighter lights and one exposure for sun, dome and lamp, a lamp aimed
at the apples, and in every scene a patchwork behind the hedge (`patchwork`), a leaf theme, and a short peg above each
apple that has room for one (`branch`), as the apples of the lab hedge hang from wooden pegs.

Apple poses are roots (lower poles) relative to the arm root, as in `scenes.Apple`.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch

from harvest import joints, stems
from harvest.collect import layouts
from harvest.collect.layouts import Z_RATIO
from harvest.scenes import (APPLE_SEMI_AXES_M, APPLES, SLOT_NAMES, TRAINING_PROMPT, Apple, Lamp, Light, Scene, Setup,
                            Sun, World)

ARM_ROOT_Z = 0.3760557                        # m: height of the arm root above the environment ground


@dataclass(frozen=True)
class Draws:
    """Draw ranges of a collection scene. Lengths in m from the arm root, angles in degrees."""
    kind: str = "hedge_v1"
    apples: tuple[int, int] = (1, 5)                            # apple count of a random scene, both ends included
    # Volume of the roots: a stem holds each apple where it is staged.
    spawn_lo: tuple[float, float, float] = (0.40, -0.23, 0.117)
    spawn_hi: tuple[float, float, float] = (0.63, 0.23, 0.437)
    min_gap_m: float = 0.002            # minimum skin gap between two apples (`separated`)
    special_prob: float = 0.2
    scale_palette: tuple[float, ...] = (0.70, 0.74, 0.78, 0.82, 0.86, 0.90)
    textures: tuple[str | None, ...] = (None, "usd/apple_texture/apple_albedo2.png",       # None: the apple's own
                                        "usd/apple_texture/apple_dark.png", "usd/apple_texture/apple_dark2.png",
                                        "usd/apple_texture/apple_albedo3.jpeg")
    sun_intensity: tuple[float, float] = (2500.0, 5000.0)
    sun_pitch: tuple[float, float] = (-55.0, -20.0)
    sun_roll: tuple[float, float] = (-20.0, 20.0)
    sun_yaw: tuple[float, float] = (-60.0, 60.0)
    sun_kelvin: tuple[float, float] = (4500.0, 6500.0)
    dome_intensity: tuple[float, float] = (350.0, 800.0)
    dome_color: tuple[float, float, float] = (0.85, 0.92, 1.0)
    backdrops: tuple[tuple[float, float, float], ...] = (       # vivid palette: every hue except green
        (0.00, 0.00, 0.00), (0.15, 0.15, 0.15), (0.50, 0.00, 0.00), (1.00, 0.00, 0.00), (1.00, 0.27, 0.00),
        (1.00, 0.55, 0.00), (1.00, 1.00, 0.00), (0.00, 0.50, 0.50), (0.00, 1.00, 1.00), (0.00, 0.50, 1.00),
        (0.00, 0.00, 0.50), (0.00, 0.00, 1.00), (0.29, 0.00, 0.51), (0.54, 0.17, 0.89), (0.75, 0.00, 0.75),
        (1.00, 0.00, 1.00), (1.00, 0.00, 0.40), (0.55, 0.27, 0.07), (0.40, 0.40, 0.40), (0.75, 0.75, 0.75),
        (1.00, 1.00, 1.00))
    lamp_intensity: tuple[float, float] = (2000.0, 4000.0)
    lamp_radius: tuple[float, float] = (0.12, 0.30)
    lamp_lo: tuple[float, float, float] = (0.10, -0.80, 0.90 - ARM_ROOT_Z)     # box heights measured from the ground
    lamp_hi: tuple[float, float, float] = (0.60, 0.80, 1.60 - ARM_ROOT_Z)
    lamp_pitch: tuple[float, float] = (-80.0, -20.0)
    lamp_yaw: tuple[float, float] = (-180.0, 180.0)
    lamp_color: tuple[float, float, float] = (1.0, 0.96, 0.90)
    idle_prob: float = 0.75             # fraction of episodes that end with the arm resting at home,
    idle_s: float = 2.5                 # for this long
    empty_s: tuple[float, float] = (5.0, 10.0)  # a hedge with no apple (`emptied`): the arm rests at home this long
    # hedge_v2 additions; the defaults draw nothing
    dome_kelvin: tuple[float, float] | None = None          # dome colour from a colour temperature, else dome_color
    exposure: tuple | None = None       # stops: (probability of the first range, first range, other range)
    lamp_aim: tuple[float, float, float] | None = None     # aim point of the lamp, else lamp_pitch and lamp_yaw
    leaf_themes: int = 0                # number of leaf textures a scene chooses from
    branch_m: tuple[float, float] | None = None             # branch height above the stem


HEDGE_V1 = Draws()
# hedge_v2: the lamp stands behind the arm on its right and points at the apples; the textures are one hedge_v2
# texture and the four hedge_v1 files, recoloured to the colour of the lab's apples (scripts/build_apple_textures.py).
HEDGE_V2 = replace(HEDGE_V1, kind="hedge_v2", textures=tuple(f"apples_v2/apple_{name}.jpg" for name in (
                       "albedo_yellow_crown", "albedo2", "dark", "dark2", "albedo3")),
                   sun_intensity=(8000.0, 11000.0), sun_pitch=(-45.0, -30.0), sun_roll=(-10.0, 10.0),
                   sun_yaw=(-25.0, 25.0), sun_kelvin=(5500.0, 6500.0), dome_intensity=(16800.0, 21600.0),
                   dome_kelvin=(6000.0, 7500.0), backdrops=(), exposure=(0.8, (0.5, 1.5), (-1.0, 2.0)),
                   lamp_intensity=(50000.0, 65000.0), lamp_radius=(0.20, 0.25),
                   lamp_lo=(-0.40, -0.45, 1.10 - ARM_ROOT_Z), lamp_hi=(-0.10, -0.15, 1.40 - ARM_ROOT_Z),
                   lamp_aim=(0.52, 0.0, 0.70 - ARM_ROOT_Z), leaf_themes=4, branch_m=(0.03, 0.05))
DRAWS = {"hedge_v1": HEDGE_V1, "hedge_v2": HEDGE_V2}

BRANCH_RADIUS_M = 0.0048    # as thick as the hedge branches (median diameter 9.6 mm), close to the lab's pegs
BRANCH_FRONT_M = 0.02       # the peg starts this far from its stem, on the arm side
BRANCH_LENGTH_M = 0.07      # from there toward the hedge: short, like the lab's pegs that protrude above the apples
STEM_UP_M = stems.STEMS["collection"].socket_up_m
PATCH_COLORS = (            # linear RGB: white, then the vivid colours
    (0.82, 0.84, 0.85), (0.64, 0.012, 0.025), (0.90, 0.16, 0.012), (0.88, 0.70, 0.018), (0.015, 0.09, 0.64),
    (0.018, 0.55, 0.74), (0.025, 0.46, 0.07), (0.29, 0.025, 0.62), (0.70, 0.02, 0.28), (0.24, 0.085, 0.025))
WHITE_SHARE = 0.6


def counted(draws: Draws, apples: str | None) -> Draws:
    """`draws` with `apples` apples ("fewest-most") in a random scene, unchanged if None; the special layouts keep
    their own apple counts."""
    if apples is None:
        return draws
    fewest, most = map(int, apples.split("-"))
    assert 1 <= fewest <= most <= APPLES, f"a scene has 1 to {APPLES} apples, not {apples}"
    return replace(draws, apples=(fewest, most))


def slot_scales(seed: int, draws: Draws = HEDGE_V1) -> tuple[float, ...]:
    """Scale of each of the 5 slots of an environment: five values from the palette of `draws`, without repeats."""
    palette = np.array(draws.scale_palette, dtype=np.float32)
    return tuple(float(str(s)) for s in np.random.default_rng(seed).choice(palette, size=APPLES, replace=False))


def euler_xyz(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """wxyz of the rotation about z by rz, then y by ry, then x by rx (degrees), as used for the sun and the lamp."""
    (cx, sx), (cy, sy), (cz, sz) = [(np.cos(np.radians(a) / 2), np.sin(np.radians(a) / 2)) for a in (rx, ry, rz)]
    return (float(cx * cy * cz - sx * sy * sz), float(sx * cy * cz + cx * sy * sz),
            float(cx * sy * cz - sx * cy * sz), float(cx * cy * sz + sx * sy * cz))


def kelvin_rgb(kelvin: float) -> tuple[float, float, float]:
    """Black-body colour at this temperature, linear RGB 0-1, from a fitted approximation."""
    assert 1900.0 < kelvin <= 40000.0, f"{kelvin} K is outside the approximation"
    t = kelvin / 100.0
    if t <= 66.0:
        rgb = 255.0, 99.4708025861 * np.log(t) - 161.1195681661, 138.5177312231 * np.log(t - 10.0) - 305.0447927307
    else:
        rgb = 329.698727446 * (t - 60.0) ** -0.1332047592, 288.1221695283 * (t - 60.0) ** -0.0755148492, 255.0
    return tuple(float(np.clip(c, 0.0, 255.0) / 255.0) for c in rgb)


def world(seed: int, draws: Draws = HEDGE_V1) -> World:
    """Sun, sky dome, backdrop and exposure shared by all environments for one round of episodes."""
    rng = np.random.default_rng(seed)
    ranges = (draws.sun_intensity, draws.sun_pitch, draws.sun_roll, draws.sun_yaw, draws.sun_kelvin,
              draws.dome_intensity)
    intensity, pitch, roll, yaw, kelvin, dome = (float(rng.uniform(lo, hi)) for lo, hi in ranges)
    dome_color = draws.dome_color if draws.dome_kelvin is None else kelvin_rgb(float(rng.uniform(*draws.dome_kelvin)))
    backdrop = draws.backdrops[int(rng.integers(len(draws.backdrops)))] if draws.backdrops else None
    stops = 0.0 if draws.exposure is None else exposure(rng, *draws.exposure)
    return World(Sun(intensity, kelvin_rgb(kelvin), euler_xyz(pitch, roll, yaw)), Light(dome, dome_color), backdrop,
                 stops)


def exposure(rng: np.random.Generator, share: float, first: tuple, other: tuple) -> float:
    return float(rng.uniform(*(first if rng.random() < share else other)))


def scene(seed: int, scales: tuple[float, ...], world_now: World, draws: Draws = HEDGE_V1) -> Scene:
    """Scene of an episode under the World of its round, for an environment whose slots have these scales. Its
    `spec` records the drawn layout and `idle_s`, the time the arm rests at home at the end."""
    rng = np.random.default_rng(seed)
    label, roots = placement(rng, scales, draws)
    texture = draws.textures[int(rng.integers(len(draws.textures)))]
    yaws = rng.uniform(-180.0, 180.0, size=len(roots))     # yaw about the stem; no apple is tilted
    poses = [(*map(float, root), *euler_xyz(0.0, 0.0, yaw)) for root, yaw in zip(roots, yaws)]
    light = lamp(rng, draws)
    idle_s = draws.idle_s if rng.random() < draws.idle_prob else 0.0
    patches, leaves, branches = dress(rng, poses, scales, draws)
    apples = tuple(Apple(slot, pose, scales[slot], texture, height)
                   for slot, (pose, height) in enumerate(zip(poses, branches)))
    names = SLOT_NAMES[:len(apples)]
    setup = Setup(apples, joints.HOME, light, world_now, patches=patches, leaves=leaves)
    return Scene(draws.kind, names, names, TRAINING_PROMPT, seed, "front", {"layout": label, "idle_s": idle_s}, setup)


def emptied(scene: Scene, rng: np.random.Generator, draws: Draws = HEDGE_V1) -> Scene:
    """The scene without apples, with the same hedge, lights and cameras: the arm rests at home for a time drawn
    from `draws.empty_s`, so a policy learns not to move toward apples that are not there."""
    spec = scene.spec | {"layout": "empty", "idle_s": float(rng.uniform(*draws.empty_s))}
    return replace(scene, apples=(), targets=(), spec=spec, setup=replace(scene.setup, apples=()))


def lamp(rng: np.random.Generator, draws: Draws) -> Lamp:
    pos = rng.uniform(draws.lamp_lo, draws.lamp_hi)
    if draws.lamp_aim is None:
        turn = euler_xyz(rng.uniform(*draws.lamp_pitch), 0.0, rng.uniform(*draws.lamp_yaw))
    else:
        turn = aim(np.array(draws.lamp_aim) - pos)
    return Lamp(float(rng.uniform(*draws.lamp_intensity)), draws.lamp_color, float(rng.uniform(*draws.lamp_radius)),
                (*map(float, pos), *turn))


def aim(direction: np.ndarray) -> tuple[float, float, float, float]:
    """wxyz of the shortest rotation of a light's axis (its local -z) onto `direction` (3,)."""
    axis, to = np.array([0.0, 0.0, -1.0]), direction / np.linalg.norm(direction)
    q = np.array([1.0 + axis @ to, *np.cross(axis, to)])
    return tuple(float(c) for c in q / np.linalg.norm(q))


def placement(rng: np.random.Generator, scales: tuple[float, ...], draws: Draws) -> tuple[str, np.ndarray]:
    """Layout name ("random" or a special layout) and the roots (n, 3) of the apples in slots 0 ... n-1."""
    lo, hi = np.array(draws.spawn_lo), np.array(draws.spawn_hi)
    if rng.random() < draws.special_prob:
        label, points = layouts.special(rng, scales, lo, hi)
        boxes = [(p, p) for p in points]
    else:
        label, boxes = "random", [(lo, hi)] * int(rng.integers(draws.apples[0], draws.apples[1] + 1))
    roots = {}
    for slot, (box_lo, box_hi) in enumerate(boxes):
        roots[slot] = separated(rng, box_lo, box_hi, slot, roots, scales, draws)
    return label, np.array(list(roots.values()))


def skin_gap(root: np.ndarray, slot: int, others: dict, scales: tuple[float, ...]) -> float:
    """Smallest gap between the apple of `slot` at `root` (3,) and the others {slot: root}, measured between
    spheroids whose centres are one vertical semi-axis above the roots, with z squashed to make them spheres."""
    gaps = []
    for other_slot, other in others.items():
        d = np.array(root - other, dtype=float)
        d[2] = (d[2] + APPLE_SEMI_AXES_M[2] * (scales[slot] - scales[other_slot])) / Z_RATIO
        gaps.append(np.linalg.norm(d) - APPLE_SEMI_AXES_M[0] * (scales[slot] + scales[other_slot]))
    return min(gaps, default=np.inf)


def separated(rng, lo, hi, slot, placed: dict, scales, draws: Draws) -> np.ndarray:
    """Root drawn in the box [lo, hi] (3,), away from the placed apples {slot: root}. If the first draw is too close,
    up to 80 more are drawn: the first 10 in the box, then in the box widened by 6 cm within the volume. The first
    one that clears min_gap_m by less than 3 mm is taken, else the closest one that clears it, else the least
    overlapping. For a special layout the box is a single point: the first 10 draws repeat it and only consume
    random numbers."""
    best = rng.uniform(lo, hi)
    best_gap = skin_gap(best, slot, placed, scales)
    wide_lo, wide_hi = np.maximum(lo - 0.06, draws.spawn_lo), np.minimum(hi + 0.06, draws.spawn_hi)
    valid, valid_gap = None, np.inf
    for tries in range(80 if best_gap < draws.min_gap_m else 0):
        candidate = rng.uniform(lo, hi) if tries < 10 else rng.uniform(wide_lo, wide_hi)
        gap = skin_gap(candidate, slot, placed, scales)
        if draws.min_gap_m <= gap < valid_gap:
            valid, valid_gap = candidate, gap
            if gap <= draws.min_gap_m + 0.003:
                break
        elif best_gap < gap < draws.min_gap_m:
            best, best_gap = candidate, gap
    return best if valid is None else valid


def dress(rng: np.random.Generator, poses: list, scales: tuple[float, ...], draws: Draws) -> tuple:
    """Last hedge_v2 draws of a scene: the patchwork seed, the leaf theme and, for each apple at poses (n, 7), the
    branch height above its stem; None where the branch would pass closer to an apple than the branch radius plus the
    minimum skin gap. hedge_v1 draws none of them."""
    if draws.branch_m is None:
        return None, None, [None] * len(poses)
    patches, leaves = int(rng.integers(2**31)), int(rng.integers(draws.leaf_themes))
    sizes = np.array(scales[:len(poses)])[:, None] * APPLE_SEMI_AXES_M                     # (n, 3) semi-axes
    centres = np.array([pose[:3] for pose in poses]) + sizes * (0.0, 0.0, 1.0)              # upright apples
    heights = rng.uniform(*draws.branch_m, size=len(poses))
    room = [gap(*branch(pose, scales[slot], h), centres, sizes) >= BRANCH_RADIUS_M + draws.min_gap_m
            for slot, (pose, h) in enumerate(zip(poses, heights))]
    return patches, leaves, [float(h) if free else None for h, free in zip(heights, room)]


def branch(pose: tuple, scale: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """End points (3,) of the axis of the peg `height` above the stem of an apple with pose (7,) and this scale:
    level, along +x toward the hedge, starting BRANCH_FRONT_M from the stem on the arm side."""
    p = torch.tensor(pose, dtype=torch.float64)
    stem = stems.socket_world(p[:3], p[3:], torch.tensor(scale, dtype=torch.float64), STEM_UP_M).numpy()
    near = stem + (-BRANCH_FRONT_M, 0.0, height)
    return near, near + (BRANCH_LENGTH_M, 0.0, 0.0)


def gap(near: np.ndarray, far: np.ndarray, centres: np.ndarray, sizes: np.ndarray) -> float:
    """Lower bound of the distance from the segment near-far (3,) to the ellipsoids with these centres and semi-axes
    (n, 3): the distance in the space where each ellipsoid is a unit sphere, times its smallest semi-axis."""
    a, b = (near - centres) / sizes, (far - centres) / sizes
    t = np.clip(-np.sum(a * (b - a), axis=1) / np.sum((b - a) ** 2, axis=1), 0.0, 1.0)
    return float(((np.linalg.norm(a + t[:, None] * (b - a), axis=1) - 1.0) * sizes.min(axis=1)).min())


def patchwork(seed: int, rows: int = 3, columns: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Patchwork encoded by a scene's `patches` seed: a unit square centred on the origin, x up and y horizontal as
    on the plane behind the hedge, cut into `columns` strips of random widths and each strip into `rows` patches of
    random heights. Returns the patch corners (rows * columns * 4, 3) and a colour per patch (rows * columns, 3):
    white 60 % of the time, otherwise one of the vivid PATCH_COLORS."""
    rng = np.random.default_rng(seed)
    corners, colors, ys = [], [], cuts(rng, columns)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        xs = cuts(rng, rows)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            corners += [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]
            colors.append(PATCH_COLORS[0 if rng.random() < WHITE_SHARE else int(rng.integers(1, len(PATCH_COLORS)))])
    return np.array(corners), np.array(colors)


def cuts(rng: np.random.Generator, n: int) -> np.ndarray:
    """n + 1 cut positions from -0.5 to 0.5; the pieces between them have random lengths within 30 % of their mean."""
    lengths = rng.uniform(0.7, 1.3, n)
    return np.concatenate(([0.0], np.cumsum(lengths) / lengths.sum())) - 0.5
