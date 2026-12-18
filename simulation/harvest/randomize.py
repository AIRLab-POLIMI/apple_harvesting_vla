"""Domain randomization: the parameters that may differ between the simulator and the real arm, drawn per episode
for each environment, and the light of a round, drawn once for all environments. Off unless a script requests it
(`scripts/collect.py --randomize`, `scripts/eval.py --randomize`); `harvest.env.randomizer` applies an episode's draw.
No Isaac here.

All intervals are in `Ranges`, based on measurements of the real arm and its recordings:
- arm: a simulated joint follows its command as a first-order lag d/k = 80/400 = 0.20 s; a real joint follows faster,
  after a short pure delay, and does not sag at rest. The stiffness is raised from the simulator's value and the
  damping is kept; the real gripper lags more than the simulated one;
- wrist camera: the simulated one has a narrower field of view than the real D435 (60.4 against 69 degrees, from the
  datasheet) and points lower than the pose fitted to images from the real wrist camera (`REAL_WRIST`). One fraction
  rotates it and moves its focal length toward the fitted values, since the two were fitted together. The fit also
  places the lens further back, inside the simulated housing, so the position is kept. The front camera is only
  perturbed around its pose, since its fit is less reliable. Both cameras sit against their housings and mounts and
  see inside them if moved back: they move forward, and slightly sideways and up or down (scripts/check_randomize.py);
- stems: about 30 N breaks the collection stems and 6 N the evaluation stems; 28 N detaches 95 % of real apples with
  a straight pull (Lu et al. 2022, J. ASABE 65(5), 963-974);
- mass and friction: not measured; apples float, so their density is below the simulator's 1000 kg/m3;
- light: the real cameras auto-expose and produce brighter images than the simulated ones; the sun, the sky dome and
  the lamps get extra exposure (the lights inside the assets do not: the robot's distant light, the orchard dome),
  and the sun and dome get other intensities, colour and direction;
- collection drift (`harvest.collect.drift`): a teleoperator deviates from a straight path to the apple like a slow
  drift of 0.75 degrees with a 1.2 s time constant on each arm joint; the two wrist roll joints drift more.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from harvest.collect.sample import kelvin_rgb
from harvest.scenes import World

PHYSICS_HZ = 120            # the simulator's physics steps per second (harvest.env.cfg)
# Wrist camera pose fitted to images from the real wrist camera ((0.017, 0, 0.072) m and 19.5 degrees down in the
# gripper frame, 464.2 px focal length at 640 px width), under camera_link in the ros convention that harvest.env.cfg
# uses for the simulated camera: position (3,) m, wxyz (4,), focal length in px.
REAL_WRIST = ((-0.01769, 0.01151, -0.00767), (0.50235, -0.497502, 0.497258, -0.502862), 464.2)


@dataclass(frozen=True)
class Ranges:
    stem_force_n: tuple[float, float] = (15.0, 30.0)    # log-uniform; collection range (evaluation range in EVAL)
    stem_give_m: tuple[float, float] = (0.004, 0.008)    # how far the socket drops before the stem breaks
    apple_mass: tuple[float, float] = (0.7, 1.0)         # factor on the hull mass at 1000 kg/m3, per apple
    apple_friction: tuple[float, float] = (0.3, 0.9)     # per apple; a contact uses the mean of its two bodies
    finger_friction: tuple[float, float] = (0.3, 1.0)    # same for both fingers
    arm_stiffness: tuple[float, float] = (1.0, 3.3)      # factor on the arm's, log-uniform: d/k from 0.20 to 0.06 s,
    arm_joint_spread: float = 0.15                        # each joint within this fraction of the arm-wide factor
    gripper_damping: tuple[float, float] = (1.0, 3.0)    # factor on the gripper's, same for both fingers
    delay_steps: tuple[int, int] = (0, 4)                 # command delay in physics steps, both ends included
    wrist_share: tuple[float, float] = (0.0, 1.1)        # fraction of the rotation and focal length change from the
    # simulated to the fitted camera, then perturbed. Shifts: (lo, hi) m on camera x (right), y (down), z (forward)
    wrist_shift_m: tuple = ((-0.005, 0.005), (-0.005, 0.005), (0.0, 0.005))
    wrist_turn_deg: float = 2.0
    wrist_focal: float = 0.02
    # front camera perturbed around its pose, at least 5 mm forward: the camera body (the robot's camera_001 and mount)
    # does not move with the sensor, and a sensor at the nominal depth moved up and rotated sees the body's edge
    front_shift_m: tuple = ((-0.01, 0.01), (-0.005, 0.005), (0.005, 0.02))
    front_turn_deg: float = 4.0
    front_focal: tuple[float, float] = (0.93, 1.03)
    lamp: tuple[float, float] = (0.5, 2.0)                # factor on the scene's lamp, log-uniform
    sun: tuple[float, float] = (0.5, 2.0)                 # factor on the World's sun, log-uniform
    dome: tuple[float, float] = (0.5, 2.0)
    sun_turn_deg: float = 15.0                            # maximum sun rotation, about a random axis
    kelvin: tuple[float, float] = (4000.0, 7000.0)        # sun colour temperature
    exposure: tuple[float, float] = (0.0, 1.5)            # stops added to the World's exposure
    # j1 ... j6: small on the arm joints, larger on the two wrist rolls, yet small enough that the wrist camera does
    # not roll visibly
    drift_sigma_deg: tuple[float, ...] = (0.75, 0.75, 0.75, 3.0, 0.75, 3.0)
    drift_tau_s: float = 1.2
    drift_fade_m: float = 0.03                            # the drift fades out over this last stretch,
    drift_rise_s: float = 1.0                             # and ramps back in over at least this time


RANGES = Ranges()
EVAL = replace(RANGES, stem_force_n=(6.0, 30.0))     # from the 6 N evaluation stems (harvest.stems) to the collection's


def ranges(kind: str, evaluation: bool = False) -> Ranges:
    """Ranges for scenes of `kind`: EVAL for an evaluation, on the hedge, the orchard and the row alike. hedge_v2
    already renders as bright as the lab cameras see (`harvest.env.looks`), so its exposure varies in both directions
    around that brightness."""
    base = EVAL if evaluation else RANGES
    return replace(base, exposure=(-1.5, 1.5)) if kind == "hedge_v2" else base


class CameraDraw(NamedTuple):
    """Perturbation of a camera from its pose, in the camera frame (ros: x right, y down, z forward)."""
    share: float                # fraction of the way to a target pose and focal length, applied first
    shift: tuple                # (3,) m
    turn: tuple                 # (3,) rotation vector, rad
    focal: float                # factor on the focal length


class Episode(NamedTuple):
    """Draw of one episode in one environment."""
    stem_force_n: float
    stem_give_m: float
    apple_mass: tuple           # (K,) factor on each apple's mass
    apple_friction: tuple       # (K,)
    finger_friction: float
    arm_stiffness: tuple        # (6,) factor on each arm joint's stiffness
    gripper_damping: float
    delay_steps: int
    wrist: CameraDraw
    front: CameraDraw
    lamp: float


def log_uniform(rng: np.random.Generator, bounds: tuple[float, float]):
    return np.exp(rng.uniform(*np.log(bounds)))


def turn(rng: np.random.Generator, deg: float) -> np.ndarray:
    """A rotation vector (3,) of at most `deg` on each axis."""
    return np.radians(rng.uniform(-deg, deg, 3))


def shift(rng: np.random.Generator, bounds: tuple) -> tuple:
    """A shift (3,) m within (lo, hi) on each axis."""
    return tuple(float(rng.uniform(lo, hi)) for lo, hi in bounds)


def draw(key: tuple, slots: int, ranges: Ranges = RANGES) -> Episode:
    """Draw for the episode `key` (integers identifying the episode within a run) in an environment with `slots`
    apples."""
    rng = np.random.default_rng(np.random.SeedSequence(key))
    spread = ranges.arm_joint_spread
    return Episode(
        stem_force_n=float(log_uniform(rng, ranges.stem_force_n)),
        stem_give_m=float(rng.uniform(*ranges.stem_give_m)),
        apple_mass=tuple(rng.uniform(*ranges.apple_mass, slots).tolist()),
        apple_friction=tuple(rng.uniform(*ranges.apple_friction, slots).tolist()),
        finger_friction=float(rng.uniform(*ranges.finger_friction)),
        arm_stiffness=tuple((log_uniform(rng, ranges.arm_stiffness) * rng.uniform(1 - spread, 1 + spread, 6)).tolist()),
        gripper_damping=float(rng.uniform(*ranges.gripper_damping)),
        delay_steps=int(rng.integers(ranges.delay_steps[0], ranges.delay_steps[1] + 1)),
        wrist=CameraDraw(float(rng.uniform(*ranges.wrist_share)), shift(rng, ranges.wrist_shift_m),
                         tuple(turn(rng, ranges.wrist_turn_deg).tolist()),
                         float(1 + rng.uniform(-ranges.wrist_focal, ranges.wrist_focal))),
        front=CameraDraw(0.0, shift(rng, ranges.front_shift_m), tuple(turn(rng, ranges.front_turn_deg).tolist()),
                         float(rng.uniform(*ranges.front_focal))),
        lamp=float(log_uniform(rng, ranges.lamp)))


def rotation(wxyz) -> Rotation:
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w])


def wxyz(r: Rotation) -> tuple[float, float, float, float]:
    x, y, z, w = r.as_quat()
    return float(w), float(x), float(y), float(z)


def placed(pose: tuple, focal_px: float, d: CameraDraw, target: tuple | None = None) -> tuple:
    """Pose and focal length of a camera at `pose` (position (3,), wxyz (4,) of its ros frame in the parent) with this
    focal length after draw `d`: (position, wxyz, focal length). `d.share` rotates it and changes its focal length
    together toward `target` (position, wxyz, focal length), whose position is ignored; the shift and the rotation are
    then applied in the camera frame."""
    position, turned = np.asarray(pose[0], dtype=float), rotation(pose[1])
    if target is not None:
        to = turned.inv() * rotation(target[1])
        turned = turned * Rotation.from_rotvec(d.share * to.as_rotvec())
        focal_px = focal_px * (target[2] / focal_px) ** d.share
    position = position + turned.apply(d.shift)
    return tuple(position.tolist()), wxyz(turned * Rotation.from_rotvec(d.turn)), focal_px * d.focal


def light(world: World, key: tuple, ranges: Ranges = RANGES) -> World:
    """World of round `key` with its lights drawn: sun and dome intensities around the given ones, the sun direction
    rotated from the given one, a sun colour drawn from `ranges.kelvin` (replacing the given one), and extra exposure
    (`scenes.World.exposure`)."""
    rng = np.random.default_rng(np.random.SeedSequence(key))
    axis = rng.normal(size=3)
    sun_turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, ranges.sun_turn_deg)))
    sun = replace(world.sun, intensity=float(world.sun.intensity * log_uniform(rng, ranges.sun)),
                  color=kelvin_rgb(float(rng.uniform(*ranges.kelvin))),
                  rotation=wxyz(sun_turn * rotation(world.sun.rotation)))
    dome = replace(world.dome, intensity=float(world.dome.intensity * log_uniform(rng, ranges.dome)))
    return replace(world, sun=sun, dome=dome, exposure=float(world.exposure + rng.uniform(*ranges.exposure)))


def columns(e: Episode, world: World) -> dict:
    """Columns of a results row describing an episode's draw and its round's light."""
    return {"stem_n": round(e.stem_force_n, 2), "stem_give_mm": round(1000 * e.stem_give_m, 2),
            "apple_mass": round(float(np.mean(e.apple_mass)), 3),
            "apple_friction": round(float(np.mean(e.apple_friction)), 3), "finger_friction": round(e.finger_friction, 3),
            "arm_stiffness": round(float(np.mean(e.arm_stiffness)), 3), "gripper_damping": round(e.gripper_damping, 3),
            "delay_ms": round(1000 * e.delay_steps / PHYSICS_HZ, 1), "wrist_share": round(e.wrist.share, 3),
            "front_focal": round(e.front.focal, 3), "lamp": round(e.lamp, 3),
            "sun": round(world.sun.intensity, 1), "dome": round(world.dome.intensity, 1),
            "exposure": round(world.exposure, 3)}
