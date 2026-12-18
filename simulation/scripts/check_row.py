"""Check the orchard row in the simulator: units side by side, apples restaged every round, camera images, speed.

    python scripts/check_row.py --units <folder> --out <folder> --headless --enable_cameras
    ... --count 16 --rounds 3
    ... --stem eval                 # evaluation stems, as in eval.py; collection stems if not given

The script loads the first --count units of the folder that have an apple to pick, one per environment, under the sky
of the bank scene of the first unit. Each round has its own light and, on the SNAP and hard rows, the next sky of
harvest.row.scenes.SKIES in turn. Every apple is staged and settles, then hangs for 2 s, and its motion is printed;
then in every environment the apple in slot 1 and the last apple of the unit are pulled down until their stems break,
and the last one is dropped into the basket to check that it counts. The next round stages all apples again and prints
their distance from the round-1 positions. At the end the script prints the speed with the arms at rest and the memory
in use on the whole GPU. It then fails if in some round a stem was not armed after settling, a pulled stem did not
break, or a dropped apple did not count in the basket; the other numbers are for a person to read.

The script prints a line per unit and a few per round. <out>/check.json holds every number, <out>/first_frames_r<n>.png
both cameras of every unit after the settle of round n (wrist on the left), <out>/first_frames/ the round-1 frames at
full size, and <out>/check.log the remaining output.
"""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--units", help="folder of the units")
parser.add_argument("--out", help="folder of the results")
parser.add_argument("--count", type=int, default=16, help="units, one per environment")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--seed", type=int, default=1, help="seed of the light of each round")
parser.add_argument("--stem", choices=("collection", "eval"), default="collection",
                    help="collection stems (as in collect.py and dagger.py) or evaluation stems")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for needed in ("units", "out"):     # not `required`: AppLauncher parses the arguments with --help removed
    if getattr(args, needed) is None:
        parser.error(f"--{needed} is needed")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "check.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "check.log")

import json
import time

import numpy as np
import psutil
import torch
from isaaclab.envs import ManagerBasedEnv
from PIL import Image

from harvest import seeds, stems
from harvest.collect import vision
from harvest.env import mdp, row, staging
from harvest.row import scenes

HOLD_STEPS = 60         # 2 s at 30 Hz: the motion of the hanging apples over this time is printed
PULL_STEPS = 400        # each step the pull grows by the stem spring force at 0.1 mm, until the stem breaks
FALL_STEPS = 60         # steps for an apple dropped into the basket to come to rest on its floor
SPEED_STEPS = 300
SKY = 190               # front-camera pixels brighter than this in every channel are sky
BURNT = 250             # pixels brighter than this in every channel are burnt out (white)
BLUE = 25               # blue-sky pixel (not grey sky or leaf): blue above green and this much above red


class Check:
    """Environments, stager, hold command and the measurements of every round."""

    def __init__(self, env, stager):
        self.env, self.stager, self.n = env, stager, env.num_envs
        self.apples, self.stems, self.robot = env.scene["apples"], mdp.stems_of(env), env.scene["robot"]
        self.hold = torch.tensor(staging.SETTLE_COMMAND, device=env.device).repeat(self.n, 1)     # (N, 8)
        self.ids = torch.arange(self.n, device=env.device)
        self.last = stager.present.sum(dim=1) - 1                   # (N,) slot of the last apple of each unit
        self.first = None                                           # (N, K, 3) apple positions after round 1 settled

    def steps(self, count: int, every=None):
        for _ in range(count):
            obs, _ = screen.step(self.env, self.hold)
            if every:
                every(obs)
        return obs

    def stage(self, world) -> tuple[dict, dict]:
        """Stage every unit under `world` and let it settle. Returns the observation and the apple distances from the
        staged poses and from the positions after the round-1 settle."""
        self.stager.set_world(world)
        start = time.perf_counter()
        everything = [scenes.scene_on(unit, scenes.planned(unit), world, 0) for unit in self.stager.units]
        self.stager.stage(self.ids, everything)
        obs = self.steps(staging.SETTLE_STEPS)
        torch.cuda.synchronize()
        settled, present = self.apples.data.object_link_pos_w.clone(), self.stager.present
        staged = self.stager.pose[..., :3] + self.robot.data.root_link_pos_w[:, None]
        self.first = settled if self.first is None else self.first
        armed = (self.stems.attached | ~present).all(dim=1) & (self.stems.age > stems.SAG_STEPS)
        return obs, {"restage_s": time.perf_counter() - start,
                     "off_first_mm": 1000 * (settled - self.first).norm(dim=-1)[present].max().item(),
                     "off_unit_mm": 1000 * (settled - staged).norm(dim=-1)[present].max().item(),
                     "armed": int(armed.sum())}

    def still(self) -> float:
        """Largest displacement (mm) of an untouched apple over HOLD_STEPS."""
        before, moved = self.apples.data.object_link_pos_w.clone(), torch.zeros((), device=self.env.device)

        def watch(_):
            nonlocal moved
            now = (self.apples.data.object_link_pos_w - before).norm(dim=-1)[self.stager.present]
            moved = torch.maximum(moved, now.max())
        self.steps(HOLD_STEPS, watch)
        return 1000 * moved.item()

    def pull(self, stem: stems.Stem) -> list[float]:
        """Pull the apple in slot 1 and the last apple of each unit down with a force that grows every step, until
        their stems break. Returns the break force of each stem, NaN where it did not break."""
        pulled = torch.zeros_like(self.stager.present)
        pulled[self.ids, 0] = pulled[self.ids, self.last] = True
        rate, broke = stem.along_stiffness * 1e-4, torch.full(pulled.shape, float("nan"), device=self.env.device)
        for step in range(1, PULL_STEPS + 1):
            held = pulled & self.stems.attached
            if not held.any():
                break
            force = torch.zeros(*pulled.shape, 3, device=self.env.device)
            force[..., 2] = -rate * step * held
            self.apples.set_external_force_and_torque(force, torch.zeros_like(force), is_global=True)
            self.steps(1)
            broke[held & ~self.stems.attached] = rate * step
        nothing = torch.zeros(*pulled.shape, 3, device=self.env.device)
        self.apples.set_external_force_and_torque(nothing, nothing, is_global=True)
        return broke[pulled].tolist()

    def drop(self) -> tuple[int, int]:
        """Release the last apple of each unit, already off its stem, over the middle of the basket. Returns the
        number of environments where it counts as in the basket, and where its origin is inside the cavity."""
        cavities = [mdp.basket(f"{path}/{mdp.BASKET}") for path in self.env.scene.env_prim_paths]
        for e, (to_basket, low, high) in enumerate(cavities):
            to_world = torch.linalg.inv(to_basket)
            middle = ((low + high) / 2 @ to_world[:3, :3] + to_world[3, :3]).to(self.env.device)
            centre = self.stems.slots.counted[e, self.last[e]]
            pose = torch.cat([middle - centre, torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.env.device)])
            where = {"env_ids": self.ids[e:e + 1], "object_ids": self.last[e:e + 1]}
            self.apples.write_object_link_pose_to_sim(pose[None, None], **where)
            self.apples.write_object_com_velocity_to_sim(torch.zeros(1, 1, 6, device=self.env.device), **where)
        obs = self.steps(FALL_STEPS)
        origins = self.apples.data.object_link_pos_w[self.ids, self.last].cpu()
        by_origin = sum(bool(((o @ b[:3, :3] + b[3, :3] >= low) & (o @ b[:3, :3] + b[3, :3] <= high)).all())
                        for o, (b, low, high) in zip(origins, cavities))
        return int(obs["apples"]["in_basket"][self.ids, self.last].sum()), by_origin


def cameras(obs, present: torch.Tensor) -> dict:
    """Camera statistics after a settle: front-image mean and fractions of light-sky, blue-sky and burnt pixels, and
    apples seen by the wrist camera (vision.boxes), per environment; environments where it sees a hidden slot."""
    front = obs["cameras"]["front"].float()                                          # (N, H, W, 3)
    red, green, blue = front.unbind(dim=-1)
    seen = vision.boxes(obs["cameras"]["ego_apples"], scenes.SLOTS)[..., 0] > 0      # (N, K)
    share = lambda mask: mask.float().mean(dim=(1, 2)).tolist()     # noqa: E731
    return {"front_mean": front.mean(dim=(1, 2, 3)).tolist(), "sky_share": share(front.amin(dim=-1) > SKY),
            "blue_share": share((blue > green) & (blue - red > BLUE)), "burnt_share": share(front.amin(dim=-1) > BURNT),
            "wrist_sees": seen.sum(dim=1).tolist(), "hidden_seen": int((seen & ~present).any(dim=1).sum())}


def save_frames(obs, units: list, number: int, full: bool):
    """Save both cameras of every unit at half size, one row per unit; for round 1 also full-size files per camera."""
    ego, front = (obs["cameras"][name].cpu().numpy() for name in ("ego", "front"))
    sheet = np.concatenate([np.concatenate([e, f], axis=1)[::2, ::2] for e, f in zip(ego, front)], axis=0)
    Image.fromarray(sheet).save(OUT / f"first_frames_r{number}.png")
    if full:
        (OUT / "first_frames").mkdir(exist_ok=True)
        for unit, e, f in zip(units, ego, front):
            Image.fromarray(e).save(OUT / "first_frames" / f"{unit.name}_ego.png")
            Image.fromarray(f).save(OUT / "first_frames" / f"{unit.name}_front.png")


def round_line(number: int, world, r: dict) -> str:
    median = lambda values: float(np.nanmedian(values))     # noqa: E731
    return (f"round {number}  {world.sky:<12}  dome {world.dome.intensity:5.0f}  sun {world.sun.intensity:5.0f}"
            f"   restage {r['restage_s']:.1f} s   off round 1 {r['off_first_mm']:.3f} mm"
            f"   off unit.json {r['off_unit_mm']:.2f} mm   stems armed {r['armed']}/{r['envs']}\n"
            f"         still for 2 s {r['still_mm']:.3f} mm   front mean {median(r['front_mean']):.0f}, light sky "
            f"{100 * median(r['sky_share']):.0f} %, blue sky {100 * median(r['blue_share']):.0f} %, burnt "
            f"{100 * median(r['burnt_share']):.1f} %"
            f"   wrist sees {median(r['wrist_sees']):.0f} apples, hidden slots in {r['hidden_seen']}\n"
            f"         pulled stems broken {sum(not np.isnan(f) for f in r['broke_n'])}/{len(r['broke_n'])} at "
            f"{median(r['broke_n']):.1f} N   dropped apple in the basket {r['in_basket']}/{r['envs']} "
            f"(by its origin {r['by_origin']})")


def main():
    folders = [folder for folder in sorted(str(path) for path in Path(args.units).glob("unit_*"))
               if scenes.planned(scenes.load_unit(folder))][:args.count]      # a unit without a plan has nothing to check
    assert len(folders) == args.count, f"{args.units} has {len(folders)} units with an apple to pick, not {args.count}"
    start = time.perf_counter()
    cfg = row.RowCollectEnvCfg()
    cfg.events.stems.params["stem"] = args.stem
    cfg.place(folders, sky=scenes.load_unit(folders[0]).scene)
    cfg.sim.device = args.device
    env = ManagerBasedEnv(cfg)
    env.reset()
    stager = row.RowStager(env)
    check, units = Check(env, stager), stager.units
    skies = scenes.skies(units)
    report = {"args": vars(args), "bank_sky": cfg.scene.dome.spawn.texture_file, "skies": list(skies),
              "ready_s": time.perf_counter() - start, "units": [], "rounds": []}
    say(f"check row   {len(units)} units   {scenes.SLOTS} slots   bank sky {Path(units[0].scene).stem}, skies "
        f"{', '.join(skies)} in turn   ready in {report['ready_s']:.0f} s")
    for unit in units:
        report["units"].append({"name": unit.name, "scene": Path(unit.scene).stem, "lift_m": unit.lift_m,
                                "apples": len(unit.apples), "with_plan": len(scenes.planned(unit)),
                                "colliders": unit.colliders})
        say(f"{unit.name}  {Path(unit.scene).stem}  lift {unit.lift_m:.2f}  apples {len(unit.apples):2d} "
            f"({len(scenes.planned(unit))} with a plan)  colliders {unit.colliders} (from unit.json)")
    with torch.inference_mode():
        for number in range(1, args.rounds + 1):
            world = scenes.world(seeds.seed_of(args.seed, number),
                                 cfg.sun_rotation, skies=(skies[(number - 1) % len(skies)],))     # each in turn
            obs, r = check.stage(world)
            r |= cameras(obs, stager.present) | {"envs": env.num_envs, "sky": world.sky,
                                                 "dome": world.dome.intensity, "sun": world.sun.intensity}
            save_frames(obs, units, number, full=number == 1)
            r["still_mm"] = check.still()
            r["broke_n"] = check.pull(stems.STEMS[cfg.events.stems.params["stem"]])
            r["in_basket"], r["by_origin"] = check.drop()
            report["rounds"].append(r)
            say(round_line(number, world, r))
            (OUT / "check.json").write_text(json.dumps(report, indent=1) + "\n")
        check.stage(world)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        check.steps(SPEED_STEPS)
        torch.cuda.synchronize()
    seconds, (free, total) = time.perf_counter() - begin, torch.cuda.mem_get_info()
    process = psutil.Process()
    ram = sum(p.memory_info().rss for p in [process, *process.children(recursive=True)])
    report["speed"] = {"steps_per_s": SPEED_STEPS / seconds, "frames_per_s": SPEED_STEPS * env.num_envs / seconds,
                       "gpu_used_gb": (total - free) / 2**30, "gpu_total_gb": total / 2**30, "ram_gb": ram / 2**30}
    (OUT / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    s = report["speed"]
    say(f"speed   {env.num_envs} envs   {s['steps_per_s']:.1f} steps/s = {s['frames_per_s']:.0f} frames/s   "
        f"GPU {s['gpu_used_gb']:.1f} of {s['gpu_total_gb']:.0f} GB (whole card, all processes)   "
        f"RAM {s['ram_gb']:.1f} GB")
    say(f"first frames in {OUT}/first_frames_r1.png and {OUT}/first_frames/, every number in {OUT}/check.json")
    env.close()
    failed = [f"round {number}: {what}" for number, r in enumerate(report["rounds"], 1) for what, holds in (
        (f"stems armed in {r['armed']} of {r['envs']} envs", r["armed"] == r["envs"]),
        (f"{sum(np.isnan(r['broke_n']))} pulled stems did not break", not any(np.isnan(r["broke_n"]))),
        (f"the dropped apple counted in the basket in {r['in_basket']} of {r['envs']} envs",
         r["in_basket"] == r["envs"])) if not holds]
    assert not failed, "the row failed the check: " + "; ".join(failed)


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "check.log")
