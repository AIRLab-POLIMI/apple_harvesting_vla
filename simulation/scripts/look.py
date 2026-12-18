"""Look at scenes of a kind as the policy sees them: scenes from the collection generator staged together, one per
environment, with the frames after settling saved one by one and laid out in a mosaic per camera.

    python scripts/look.py --kind hedge_v2 --scenes 8 --seed 1 --out <folder> --headless --enable_cameras
    ... --seed 2 3 4        one round of scenes per seed, one after the other, in <folder>/seed<s>/

The scenes of a seed share the sun, sky dome and exposure of one World, as in a round of the collection. The script
prints one line per World and one per scene with its draws; Isaac's own output goes to <folder>/look.log.
"""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--kind", default="hedge_v2", choices=("hedge_v1", "hedge_v2"))
parser.add_argument("--scenes", type=int, default=8, help="scenes, one environment each")
parser.add_argument("--seed", type=int, nargs="+", default=[1], help="seed of World, scenes and apple scales")
parser.add_argument("--out", help="folder of the frames and the mosaics")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.out is None:        # not `required`: AppLauncher parses the arguments with --help removed
    parser.error("--out is needed")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "look.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "look.log")

import numpy as np
import torch
from isaaclab.envs import ManagerBasedEnv
from PIL import Image

from harvest.collect import sample
from harvest.env import staging, variants

COLUMNS = 4         # frames per mosaic row


def mosaic(shots: np.ndarray, columns: int) -> np.ndarray:
    """Frames (n, H, W, 3) in rows of `columns`, the last row filled with black: (rows H, columns W, 3)."""
    n, h, w, _ = shots.shape
    rows = -(-n // columns)
    grid = np.zeros((rows * columns, h, w, 3), dtype=np.uint8)
    grid[:n] = shots
    return grid.reshape(rows, columns, h, w, 3).transpose(0, 2, 1, 3, 4).reshape(rows * h, columns * w, 3)


def drawn(number: int, scene) -> str:
    setup = scene.setup
    line = f"scene {number}  {scene.spec['layout']:<16} {len(scene.apples)} apples   lamp {setup.lamp.intensity:6.0f}"
    if setup.patches is None:
        return line
    branches = sum(apple.branch_m is not None for apple in setup.apples)
    return f"{line}   branches {branches}/{len(scene.apples)}   leaves {setup.leaves}   patches {setup.patches}"


def main():
    draws = sample.DRAWS[args.kind]
    scales = [sample.slot_scales(args.seed[0] * 1000 + i, draws) for i in range(args.scenes)]  # fixed per env
    cfg = variants.ENVS[args.kind]()
    cfg.scene.num_envs, cfg.sim.device = args.scenes, args.device
    cfg.events.apples.params["scales"] = scales
    env = ManagerBasedEnv(cfg)
    env.reset()
    stager = staging.Stager(env)
    hold = torch.tensor(staging.SETTLE_COMMAND, device=env.device).expand(env.num_envs, -1)
    for seed in args.seed:
        world = sample.world(seed, draws)
        chosen = [sample.scene(seed * 1000 + i, scales[i], world, draws) for i in range(args.scenes)]
        stager.set_world(world)
        stager.stage(torch.arange(args.scenes, device=env.device), chosen)
        for _ in range(staging.SETTLE_STEPS):
            obs, _ = screen.step(env, hold)
        say(f"{args.kind}  seed {seed}   sun {world.sun.intensity:.0f}   dome {world.dome.intensity:.0f}   "
            f"exposure {world.exposure:+.2f} stops")
        for number, scene in enumerate(chosen, start=1):
            say(drawn(number, scene))
        folder = OUT / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        for camera in ("ego", "front"):
            shots = obs["cameras"][camera].cpu().numpy()
            for number, shot in enumerate(shots, start=1):
                Image.fromarray(shot).save(folder / f"scene{number}_{camera}.png")
            Image.fromarray(mosaic(shots, COLUMNS)).save(folder / f"{camera}.png")
    say(f"frames and mosaics (ego.png, front.png) in {OUT}/seed<s>")
    env.close()


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "look.log")
