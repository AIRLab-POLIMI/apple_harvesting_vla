"""Measure the speed of the collection environment: frames per second with the arms holding still in front of the
first round of scenes that a collection with this hedge and seed stages.

    python scripts/benchmark.py --scene hedge_v2 --num_envs 8 --headless --enable_cameras
    ... --record <folder>       also record every frame as a LeRobot dataset, to measure the cost of recording

The same seed stages the same apples on both hedges; hedge_v2 gives them its own appearance. The environment is the
collection one, whose wrist camera also renders which apple is at each pixel.
"""
import argparse
import os

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--scene", default="hedge_v1", choices=("hedge_v1", "hedge_v2"), help="which hedge")
parser.add_argument("--seed", type=int, default=1, help="seed of the apple scales, the scenes and the lights")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--record", help="record every frame in this new folder (needs HARVEST_POLICY_PYTHON)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
screen.guard()

import time

import torch
from isaaclab.envs import ManagerBasedEnv

from harvest import record
from harvest.collect import collection
from harvest.env import staging
from harvest.env.cfg import IMAGE_HW

STEPS = 300         # timed control steps, after the stems settle


def main():
    cfg, _, draw = collection.hedge(args.scene, args.seed, args.num_envs)
    cfg.sim.device = args.device
    env = ManagerBasedEnv(cfg)
    env.reset()
    stager = staging.Stager(env)
    world, chosen = draw(0, 0)
    stager.set_world(world)
    stager.stage(torch.arange(args.num_envs, device=env.device), chosen)
    hold = torch.tensor(staging.SETTLE_COMMAND, device=env.device).expand(env.num_envs, -1)
    recorder, everyone = None, list(range(args.num_envs))
    if args.record:
        columns = record.features({"ego": IMAGE_HW, "front": IMAGE_HW})
        recorder = record.Recorder(args.record, os.environ["HARVEST_POLICY_PYTHON"], columns, args.num_envs)
    with torch.inference_mode():
        for step in range(staging.SETTLE_STEPS + STEPS):
            if step == staging.SETTLE_STEPS:
                start = time.perf_counter()
            obs, _ = screen.step(env, hold)
            if recorder and step >= staging.SETTLE_STEPS:   # raw joints: recorded for timing, not for training
                recorder.add(everyone, ["benchmark"] * args.num_envs, **{
                    "observation.state": obs["joints"], "action": hold[:, :7],
                    "observation.images.ego": obs["cameras"]["ego"], "observation.images.front": obs["cameras"]["front"]})
    seconds = time.perf_counter() - start
    if recorder:
        recorder.save(everyone)
        written = recorder.close()
        print(f"BENCHMARK recorded {written['episodes']} episodes, {written['frames']} frames in {args.record}; "
              f"encoding the videos took {time.perf_counter() - start - seconds:.1f} s more")
    frames = STEPS * args.num_envs
    free, total = torch.cuda.mem_get_info()
    print(f"BENCHMARK {args.scene} seed {args.seed}  envs {args.num_envs}  frames/s {frames / seconds:.1f}  "
          f"({STEPS / seconds:.1f} steps/s)  real time x{frames / seconds / 30:.2f}  "
          f"GPU memory in use {(total - free) / 2**30:.1f} of {total / 2**30:.0f} GB")
    env.close()


if __name__ == "__main__":
    screen.run(main, app)
