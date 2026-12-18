"""Check the domain randomization in the simulator: every quantity it draws must have the intended effect.

    python scripts/check_randomize.py --out <folder> --headless --enable_cameras

Eight environments of the hedge collection, whose wrist camera also renders which apple is at each pixel. Each part
sets known values in every environment and keeps the other quantities at the simulator defaults:
- stems: a break force and a give per environment; apple 1 is pulled down by a force growing 0.1 N per step until its
  stem breaks;
- apples and fingers: masses and frictions, read back from PhysX;
- arm and gripper: a stiffness, a damping and a motor delay per environment; from home, j1 is commanded 0.1 rad
  further and the gripper is closed, and a first-order lag after a pure delay is fitted to the responses;
- cameras: a move of the wrist or front camera per environment; the apple boxes in the wrist image, and the camera
  focal lengths and poses as Isaac Lab reads them back;
- light: the World exposure raised by 0, 0.5, 1 and 1.5 stops, and the mean luma of the images;
- a mosaic of both cameras for eight scenes, drawn as in the collection, with and without --randomize.
The script prints a table per part; the numbers go to <folder>/check.json, the mosaic to <folder>/mosaic.png, the
frames at the corners of the camera ranges to <folder>/corners_<camera>.png.

After printing every number, the script fails if apple 1 did not break off in some environment, if a mass or friction
read back differs from the drawn value (beyond float32 rounding), or if a frame at the camera range corners or from
the random draws is more than BLOCKED blocked. The break force and drop, the fitted responses, the camera moves and
the luma are for a person to read.
"""
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", help="output folder for the numbers and the mosaic")
parser.add_argument("--seed", type=int, default=1, help="seed of the scenes, the World and the mosaic draws")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.out is None:        # not `required`: AppLauncher parses the arguments with --help removed
    parser.error("--out is needed")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "check.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "check.log")

import dataclasses
import math

import numpy as np
import torch
from isaaclab.envs import ManagerBasedEnv
from PIL import Image

from harvest import joints, randomize
from harvest.collect import sample, vision
from harvest.env import mdp, randomizer, staging, variants
from harvest.seeds import LIGHT, RANDOM

ENVS = 8
STILL = randomize.CameraDraw(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
NOMINAL = randomize.Episode(30.0, 0.006, (1.0,) * 5, (0.5,) * 5, 0.5, (1.0,) * 6, 1.0, 0, STILL, STILL, 1.0)
PULL_N = 0.1                # N added per step
ARM_STEP_RAD = 0.1
RESPONSE_STEPS = 45
TAUS, DELAYS = np.arange(0.01, 0.40, 0.002), np.arange(0.0, 0.0501, 0.001)
LUMA = np.array([0.299, 0.587, 0.114])
REAL_LUMA = {"ego": 0.418, "front": 0.397}      # mean luma of the real cameras, per teleoperation episode
FLAT, BLOCKED = 0.5, 0.3     # flat: grey change between neighbours below this; blocked: flat fraction above this
FLOAT32 = 1e-6              # relative tolerance between a drawn value and its float32 read-back from PhysX


class Bench:
    """Environment, stager and randomizer, the scene staged in every environment, and the hold command of the arms."""

    def __init__(self):
        self.scales = sample.slot_scales(args.seed)
        self.world = sample.world(args.seed, sample.HEDGE_V1)
        self.scenes = [sample.scene(args.seed * 1000 + i, self.scales, self.world) for i in range(400)]
        self.full = next(scene for scene in self.scenes if len(scene.apples) == 5 and scene.spec["layout"] == "random")
        cfg = variants.COLLECT["hedge_v1"]()
        cfg.scene.num_envs, cfg.sim.device = ENVS, args.device
        cfg.events.apples.params["scales"] = [self.scales] * ENVS
        randomizer.enable(cfg)
        self.env = ManagerBasedEnv(cfg)
        self.obs, _ = self.env.reset()
        self.stager, self.randomizer = staging.Stager(self.env), randomizer.Randomizer(self.env)
        self.ids = torch.arange(ENVS, device=self.env.device)
        self.settle = torch.tensor(staging.SETTLE_COMMAND, device=self.env.device).expand(ENVS, -1)

    def stage(self, episodes: list, chosen: list | None = None, world=None):
        """Stage the scenes (the full scene everywhere if none) under `world` with these draws, then settle."""
        world = world or self.world
        chosen = [relit(scene, world) for scene in (chosen or [self.full] * ENVS)]
        self.stager.set_world(world)
        self.stager.stage(self.ids, chosen)
        for env_id, episode in enumerate(episodes):
            self.randomizer.apply(env_id, episode)
        for _ in range(staging.SETTLE_STEPS):
            self.step(self.settle)

    def step(self, actions):
        self.obs, _ = screen.step(self.env, actions)
        return self.obs


def relit(scene, world):
    return dataclasses.replace(scene, setup=dataclasses.replace(scene.setup, world=world))


def stems(bench: Bench) -> dict:
    forces, gives = (6.0, 10.0, 15.0, 20.0, 25.0, 30.0, 8.0, 12.0), (4, 5, 6, 7, 8, 4, 6, 8)
    masses = (0.7, 0.8, 0.9, 1.0, 0.7, 0.8, 0.9, 1.0)
    bench.stage([NOMINAL._replace(stem_force_n=f, stem_give_m=g / 1000, apple_mass=(m,) * 5)
                 for f, g, m in zip(forces, gives, masses)])
    apples, term = bench.env.scene["apples"], mdp.stems_of(bench.env)
    view = apples.root_physx_view
    mass = view.get_masses().view(5, ENVS)[0].tolist()
    default = apples.data.default_mass[:, 0, 0].tolist()
    broke = [None] * ENVS
    drop = torch.zeros(ENVS)
    for step in range(1, 500):
        pull = torch.zeros(ENVS, 5, 3, device=bench.env.device)
        pull[:, 0, 2] = -PULL_N * step * torch.tensor([b is None for b in broke], device=bench.env.device)
        apples.set_external_force_and_torque(pull, torch.zeros_like(pull), is_global=True)
        obs = bench.step(bench.settle)
        sinking = (term.anchor[:, 0, 2] - term.sockets()[:, 0, 2]).cpu()
        for e in range(ENVS):
            if broke[e] is None and obs["apples"]["detached"][e, 0]:
                broke[e], drop[e] = PULL_N * step, 1000 * sinking[e]
        if all(b is not None for b in broke):
            break
    zero = torch.zeros(ENVS, 5, 3, device=bench.env.device)
    apples.set_external_force_and_torque(zero, zero, is_global=True)
    say("stems: drawn force and give, pull at which apple 1 broke off and socket drop at the break; mass of apple 1")
    for e in range(ENVS):
        broken = "did not break" if broke[e] is None else f"broke at {broke[e]:5.1f} N, dropped {drop[e]:.2f} mm"
        say(f"  env {e}  {forces[e]:5.1f} N {gives[e]} mm   {broken}   "
            f"mass {mass[e]:.4f} kg = {mass[e] / default[e]:.3f} x {default[e]:.4f} (drawn x{masses[e]})")
    return {"force_n": forces, "give_mm": gives, "broke_n": broke, "drop_mm": drop.tolist(),
            "mass_ratio": [m / d for m, d in zip(mass, default)], "mass_drawn": masses}


def frictions(bench: Bench) -> dict:
    apple, finger = np.linspace(0.3, 0.9, ENVS), np.linspace(1.0, 0.3, ENVS)
    bench.stage([NOMINAL._replace(apple_friction=(a,) * 5, finger_friction=f) for a, f in zip(apple, finger)])
    skin = bench.env.scene["apples"].root_physx_view.get_material_properties().view(5, ENVS, -1, 3)[0, :, 0, :2]
    robot = bench.env.scene["robot"].root_physx_view.get_material_properties()[:, bench.randomizer.fingers, :2]
    others = [s for s in range(robot.shape[1]) if s not in bench.randomizer.fingers]
    rest = bench.env.scene["robot"].root_physx_view.get_material_properties()[:, others, :2]
    say(f"frictions read back: apples {skin[:, 0].tolist()} (drawn {apple.round(3).tolist()}); "
        f"{len(bench.randomizer.fingers)} finger shapes {robot[:, :, 0].min(dim=1).values.tolist()} to "
        f"{robot[:, :, 0].max(dim=1).values.tolist()} (drawn {finger.round(3).tolist()}); other robot shapes "
        f"{float(rest.min()):.2f} to {float(rest.max()):.2f}")
    return {"apple": skin[:, 0].tolist(), "apple_drawn": apple.tolist(), "finger_min": robot[:, :, 0].min(dim=1).values.tolist(),
            "finger_max": robot[:, :, 0].max(dim=1).values.tolist(), "finger_drawn": finger.tolist()}


def fit(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """First-order lag tau and pure delay (s) that best fit the unit step response y at times t."""
    best = min(((((1 - np.exp(-np.clip(t - d, 0, None) / tau)) - y) ** 2).sum(), tau, d) for tau in TAUS for d in DELAYS)
    return best[1], best[2]


def response(bench: Bench) -> dict:
    stiffness = (1.0, 3.3, 1.8, 1.0, 3.3, 1.8, 1.0, 2.5)
    delays = (0, 0, 0, 4, 4, 2, 2, 1)
    damping = (1.0, 1.0, 3.0, 1.0, 2.0, 3.0, 1.5, 2.5)
    bench.stage([NOMINAL._replace(arm_stiffness=(s,) * 6, delay_steps=d, gripper_damping=g)
                 for s, d, g in zip(stiffness, delays, damping)])
    home = torch.tensor(joints.HOME, device=bench.env.device).expand(ENVS, -1).clone()
    for _ in range(30):
        bench.step(home)
    start = bench.obs["joints"].clone()
    goal = home.clone()
    goal[:, 0] += ARM_STEP_RAD
    goal[:, 6:] = 0.0
    arm, finger = [], []
    for _ in range(RESPONSE_STEPS):
        q = bench.step(goal)["joints"]
        arm.append(((q[:, 0] - start[:, 0]) / ARM_STEP_RAD).cpu().numpy())
        finger.append(((start[:, 6] - q[:, 6]) / (start[:, 6] - goal[:, 6])).cpu().numpy())
    t = np.arange(1, RESPONSE_STEPS + 1) * bench.env.step_dt
    arm, finger = np.array(arm).T, np.array(finger).T          # (N, T)
    rows = []
    say("arm and gripper: drawn stiffness, delay and gripper damping; fitted j1 and finger step responses")
    for e in range(ENVS):
        tau, delay = fit(t, arm[e])
        tau_g, delay_g = fit(t, finger[e])
        rows.append({"stiffness": stiffness[e], "delay_ms": 1000 * delays[e] / randomize.PHYSICS_HZ,
                     "tau_expected_s": 0.2 / stiffness[e], "tau_s": tau, "delay_fit_ms": 1000 * delay,
                     "gripper_damping": damping[e], "gripper_tau_expected_s": 0.05 * damping[e],
                     "gripper_tau_s": tau_g, "gripper_delay_fit_ms": 1000 * delay_g})
        r = rows[-1]
        say(f"  env {e}  k x{stiffness[e]:.1f} delay {r['delay_ms']:4.1f} ms: j1 tau {tau:.3f} s (d/k "
            f"{r['tau_expected_s']:.3f}), delay {1000 * delay:4.1f} ms   gripper d x{damping[e]:.1f}: tau {tau_g:.3f} s "
            f"(d/k {r['gripper_tau_expected_s']:.3f}), delay {1000 * delay_g:4.1f} ms")
    return {"envs": rows, "t_s": t.tolist(), "arm": arm.tolist(), "finger": finger.tolist()}


def blocked(frame: np.ndarray) -> float:
    """Fraction of a frame (H, W, 3) that is flat: a camera inside a housing or a mount sees uniform grey or black."""
    grey = frame.astype(float).mean(axis=2)
    change = np.abs(np.diff(grey, axis=0))[:, :-1] + np.abs(np.diff(grey, axis=1))[:-1, :]
    return float((change < FLAT).mean())


def moved(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Shift of frame b from frame a in pixels (down, right), by phase correlation of the grey images."""
    fa, fb = (np.fft.fft2(f.astype(float).mean(axis=2) - f.mean()) for f in (a, b))
    peak = np.fft.ifft2(fa * fb.conj() / (np.abs(fa * fb.conj()) + 1e-9)).real
    dy, dx = np.unravel_index(int(np.argmax(peak)), peak.shape)
    h, w = peak.shape
    return -int(dy - h if dy > h // 2 else dy), -int(dx - w if dx > w // 2 else dx)


def cameras(bench: Bench) -> dict:
    """Apply known camera moves and measure their effect on the images; then stage the corners of the ranges and
    random draws, whose frames must not be blocked."""
    moves = [("nominal", STILL, STILL), ("wrist share 1: turn and focal of the real", STILL._replace(share=1.0), STILL),
             ("wrist focal x0.84", STILL._replace(focal=0.84), STILL), ("wrist 5 mm right", STILL._replace(shift=(0.005, 0, 0)), STILL),
             ("front focal x0.93", STILL, STILL._replace(focal=0.93)),
             ("front 2 cm forward", STILL, STILL._replace(shift=(0.0, 0.0, 0.02))),
             ("front turned 4 deg about x", STILL, STILL._replace(turn=(np.radians(4.0), 0.0, 0.0))),
             ("wrist turned 2 deg about y", STILL._replace(turn=(0.0, np.radians(2.0), 0.0)), STILL)]
    bench.stage([NOMINAL._replace(wrist=w, front=f) for _, w, f in moves])
    obs = bench.step(bench.settle)
    box = vision.boxes(obs["cameras"]["ego_apples"], 5).cpu()                   # (N, 5, 5)
    height, width = obs["cameras"]["ego_apples"].shape[-2:]    # a box's last pixel is at (side - 1) / side
    inside = ((box[..., 0] > 0) & (box[..., 1] > 0) & (box[..., 2] > 0) & (box[..., 3] < (width - 1) / width)
              & (box[..., 4] < (height - 1) / height))
    width = box[..., 3] - box[..., 1]
    shots = {camera: obs["cameras"][camera].cpu().numpy() for camera in ("ego", "front")}
    ego, front = bench.env.scene["camera_ego"].data, bench.env.scene["camera_front"].data
    say("cameras: one known move per env; focal length read back (px); width of the wrist apples fully visible here "
        "and in env 0, relative to env 0; image shift from env 0 (px down, right) and blocked fraction")
    rows = []
    for e, (name, _, _) in enumerate(moves):
        both = inside[e] & inside[0]
        rows.append({"move": name, "wrist_fx": float(ego.intrinsic_matrices[e, 0, 0]),
                     "front_fx": float(front.intrinsic_matrices[e, 0, 0]),
                     "width_ratio": float((width[e][both] / width[0][both]).mean()) if both.any() else None,
                     **{f"{camera}_moved_px": moved(shots[camera][0], shots[camera][e]) for camera in shots},
                     **{f"{camera}_blocked": blocked(shots[camera][e]) for camera in shots}})
        r = rows[-1]
        say(f"  env {e}  {name:<42} wrist {r['wrist_fx']:6.1f}  front {r['front_fx']:6.1f}   width x"
            f"{r['width_ratio'] or float('nan'):.3f}   moved wrist {r['ego_moved_px']} front {r['front_moved_px']}   "
            f"blocked {r['ego_blocked']:.2f} {r['front_blocked']:.2f}")
    for camera, frames in shots.items():
        Image.fromarray(np.concatenate(list(frames), axis=1)).save(OUT / f"cameras_{camera}.png")
    ranges = randomize.RANGES
    corners = [NOMINAL._replace(
        wrist=randomize.CameraDraw(ranges.wrist_share[e % 2], tuple(b[(e >> k) % 2] for k, b in enumerate(ranges.wrist_shift_m)),
                                   tuple(np.radians(ranges.wrist_turn_deg) * np.array([1, -1, 1]) * (-1) ** e), 1.0),
        front=randomize.CameraDraw(0.0, tuple(b[(e >> k) % 2] for k, b in enumerate(ranges.front_shift_m)),
                                   tuple(np.radians(ranges.front_turn_deg) * np.array([1, 1, -1]) * (-1) ** e), 1.0))
        for e in range(ENVS)]
    shares = {"corners": [blocked_shares(bench, corners)]}
    for camera in ("ego", "front"):     # save the corner frames, to inspect what the blocked fraction counts
        Image.fromarray(np.concatenate(list(bench.obs["cameras"][camera].cpu().numpy()), axis=1)).save(
            OUT / f"corners_{camera}.png")
    shares["random"] = [blocked_shares(bench, [randomize.draw((args.seed, RANDOM, 100 * stage + e), 5) for e in range(ENVS)])
                        for stage in range(3)]
    for name, stages in shares.items():
        values = np.array(stages)                                                   # (stages, cameras, N)
        say(f"  {name}: {values.size} frames, blocked fraction median {np.median(values):.2f}, max {values.max():.2f}; "
            f"frames more than {BLOCKED:.0%} blocked: {int((values > BLOCKED).sum())}")
    return {"moves": rows, "blocked": {k: np.array(v).tolist() for k, v in shares.items()}}


def blocked_shares(bench: Bench, episodes: list) -> list[list[float]]:
    bench.stage(episodes)
    return [[blocked(frame) for frame in bench.obs["cameras"][camera].cpu().numpy()] for camera in ("ego", "front")]


def luma(frames: torch.Tensor) -> float:
    return float((frames.float().mean(dim=(0, 1, 2)).cpu().numpy() / 255) @ LUMA)


def exposure(bench: Bench) -> dict:
    rows = []
    say(f"light: World exposure raised; mean luma of the eight frames (real cameras: wrist {REAL_LUMA['ego']}, front "
        f"{REAL_LUMA['front']})")
    for stops in (0.0, 0.5, 1.0, 1.5):
        world = dataclasses.replace(bench.world, exposure=bench.world.exposure + stops)
        bench.stage([NOMINAL] * ENVS, world=world)
        obs = bench.step(bench.settle)
        rows.append({"stops": stops, "ego": luma(obs["cameras"]["ego"]), "front": luma(obs["cameras"]["front"])})
        say(f"  +{stops:.1f} stops   wrist {rows[-1]['ego']:.3f}   front {rows[-1]['front']:.3f}")
    return {"rows": rows}


def mosaic(bench: Bench) -> dict:
    chosen = bench.scenes[:ENVS]
    bench.stage([NOMINAL] * ENVS, chosen)
    off = {camera: bench.obs["cameras"][camera].cpu().numpy() for camera in ("ego", "front")}
    lit = randomize.light(bench.world, (args.seed, LIGHT, 0))
    drawn = [randomize.draw((args.seed, RANDOM, scene.seed), 5) for scene in chosen]
    bench.stage(drawn, chosen, world=lit)
    on = {camera: bench.obs["cameras"][camera].cpu().numpy() for camera in ("ego", "front")}
    half = lambda frame: np.asarray(Image.fromarray(frame).resize((320, 180)))
    rows = [np.concatenate([half(off["ego"][e]), half(off["front"][e]), np.full((180, 8, 3), 255, np.uint8),
                            half(on["ego"][e]), half(on["front"][e])], axis=1) for e in range(ENVS)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / "mosaic.png")
    lumas = {f"{state}_{camera}": luma(torch.from_numpy(frames[camera])) for state, frames in (("off", off), ("on", on))
             for camera in ("ego", "front")}
    say(f"mosaic: wrist and front of {ENVS} scenes without and with --randomize (exposure +{lit.exposure:.2f}, sun "
        f"x{lit.sun.intensity / bench.world.sun.intensity:.2f}); mean luma {json.dumps({k: round(v, 3) for k, v in lumas.items()})}")
    return {"luma": lumas, "draws": [randomize.columns(d, lit) for d in drawn]}


def main():
    bench = Bench()
    say(f"check randomize   {ENVS} envs   seed {args.seed}   scene of {len(bench.full.apples)} apples everywhere")
    results = {"stems": stems(bench), "frictions": frictions(bench), "response": response(bench),
               "cameras": cameras(bench), "exposure": exposure(bench), "mosaic": mosaic(bench)}
    (OUT / "check.json").write_text(json.dumps(results, indent=1))
    say(f"numbers in {OUT / 'check.json'}, frames and mosaic in {OUT}")
    bench.env.close()
    s, f = results["stems"], results["frictions"]
    drawn = lambda read, wanted: all(math.isclose(a, b, rel_tol=FLOAT32) for a, b in zip(read, wanted))    # noqa: E731
    over = sum(int((np.array(stages) > BLOCKED).sum()) for stages in results["cameras"]["blocked"].values())
    failed = [what for what, holds in (
        ("apple 1 did not break off in every env", None not in s["broke_n"]),
        ("a mass read back is not the one drawn", drawn(s["mass_ratio"], s["mass_drawn"])),
        ("an apple's friction read back is not the one drawn", drawn(f["apple"], f["apple_drawn"])),
        ("a finger's friction read back is not the one drawn",
         drawn(f["finger_min"], f["finger_drawn"]) and drawn(f["finger_max"], f["finger_drawn"])),
        (f"{over} frames of the corners and random draws more than {BLOCKED:.0%} blocked", over == 0))
        if not holds]
    assert not failed, "the randomization failed the check: " + "; ".join(failed)


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "check.log")
