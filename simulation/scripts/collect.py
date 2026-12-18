"""Collect demonstrations of the scripted expert on the hedge or on the orchard row, several environments at a time.

    python scripts/collect.py --out data/<name> --episodes 600 --num_envs 8 --seed 1 --headless --enable_cameras
    python scripts/collect.py --out data/<name> --scene hedge_v2 --episodes 600 --num_envs 8 --headless --enable_cameras
    ... --empty 0.05                        fraction of scenes with no apple: the arm rests at home
    ... --mixed                             red apples, green apples and lemons; the instruction names one variety
    python scripts/collect.py --out data/<name> --row <units> --rounds 30 --seed 1 --headless --enable_cameras
    ... --only 1-16                         row only: these units with a plan, counted from 1

The dataset is written to <out>/dataset in LeRobot format. The script prints a line per attempt and one for the run;
the attempts go to <out>/attempts.csv, the run settings to <out>/run.json, every other message to <out>/collect.log.
The dataset episodes are the kept attempts, ordered by environment and then by attempt.

The environments work in rounds: in a round each environment runs one episode under the same sun, sky dome and
backdrop, which are drawn again for the next round. The seed fixes the scenes, the lights and, for the whole run, the
scale of each apple slot in each environment: an apple cannot change size once the simulation has started.

In the row (--row, a folder of units) each environment holds one unit for the whole run: one environment per unit with
a plan for at least one apple (`harvest.row.scenes`), or per unit in --only, under the sky of the bank scene of the
first unit. Each round draws its light and, in each unit, which apples with a plan hang: those are the episode
targets. A process holds a part of 16 units, small enough to keep the simulation fast: a folder with more units is
collected in parts, one process per part with its own --only, --seed and --out, and LeRobot's lerobot-edit-dataset
merges the datasets of the parts.
"""
import argparse
import dataclasses
import functools
import json
import os
import re
import subprocess
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

HEDGE = {"episodes": 100, "num_envs": 1, "scene": "hedge_v1", "apples": None, "empty": 0.0}   # options of each mode
ROW = {"rounds": 1, "only": None}                                                             # and their defaults

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", help="run folder; it must not contain a dataset yet")
parser.add_argument("--episodes", type=int, help="hedge: minimum demonstrations to keep, 100 if not given; the round "
                                                 "that reaches it runs to the end and keeps all its episodes")
parser.add_argument("--num_envs", type=int, help="hedge: episodes running in parallel, 1 if not given")
parser.add_argument("--scene", choices=("hedge_v1", "hedge_v2"), help="hedge: which hedge, hedge_v1 if not given")
parser.add_argument("--apples", help="hedge: min-max apples of a random scene, e.g. 3-5; 1-5 if not given. Special "
                                     "layouts keep their own count")
parser.add_argument("--empty", type=float,
                    help="hedge: fraction of scenes with no apple, where the arm rests at home for 5-10 s "
                         "(harvest.collect.sample.emptied); 0 if not given")
parser.add_argument("--mixed", action="store_true",
                    help="hedge_v1: red apples, green apples and lemons; the instruction names the variety to pick "
                         "(harvest.collect.mixed)")
parser.add_argument("--row", help="orchard row: folder of its units, one environment per unit")
parser.add_argument("--rounds", type=int, help="row: episodes per unit, 1 if not given")
parser.add_argument("--only", help="row: first-last, use only these units with a plan, counted from 1")
parser.add_argument("--seed", type=int, default=1, help="seed of the apple scales, the scenes and the lights")
parser.add_argument("--randomize", action="store_true",
                    help="redraw the physics and cameras for every episode and the light for every round "
                         "(harvest.randomize)")
parser.add_argument("--drift", action="store_true",
                    help="add a slow drift to the commands the arm executes; the dataset records the expert commands "
                         "(harvest.collect.drift)")
parser.add_argument("--fast", action="store_true",
                    help="faster free motion of the expert (harvest.collect.expert.FAST); experimental")
parser.add_argument("--recorder_python", default=os.environ.get("HARVEST_POLICY_PYTHON"),
                    help="python of the LeRobot environment; HARVEST_POLICY_PYTHON if not given")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for needed in ("out", "recorder_python"):     # not `required`: AppLauncher parses the arguments with --help removed
    if getattr(args, needed) is None:
        parser.error(f"--{needed} is needed")
if wrong := [f"--{name}" for name in (HEDGE if args.row else ROW) if getattr(args, name) is not None]:
    parser.error(f"{', '.join(wrong)}: for {'the hedge, not --row' if args.row else 'the row, with --row'}")
if args.mixed and (args.row or args.scene not in (None, "hedge_v1")):
    parser.error("--mixed: on hedge_v1 only")
for name, default in (ROW if args.row else HEDGE).items():
    setattr(args, name, default if getattr(args, name) is None else getattr(args, name))
if args.only and not re.fullmatch(r"(\d+)-(\d+)", args.only):
    parser.error("--only is first-last, both counted from 1")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "collect.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "collect.log")

import torch
from isaaclab.envs import ManagerBasedEnv

from harvest import randomize, report, rollout
from harvest.collect import collection, drift, expert
from harvest.collect.collection import Collection
from harvest.collect.view import RowView, View
from harvest.env import randomizer, row, staging
from harvest.row import scenes as rows

RANGES = randomize.ranges("row" if args.row else args.scene)
MIN_KEPT, MIN_KEPT_AFTER = 0.5, 40      # after this many attempts, a run that keeps a smaller fraction is broken


def hedge() -> tuple:
    """Hedge setup: environment config, run settings, the draw of the light and scenes of a round, and the test for
    another round (rounds continue until --episodes are kept)."""
    cfg, scales, draw = collection.hedge(args.scene, args.seed, args.num_envs, RANGES if args.randomize else None,
                                         args.apples, args.empty, args.mixed)
    settings = {"scene": args.scene, "seed": args.seed, "num_envs": args.num_envs, "episodes": args.episodes,
                "apples": args.apples, "apple_scales": scales} | ({"empty": args.empty} if args.empty else {}) \
        | ({"mixed": True} if args.mixed else {})
    return cfg, settings, draw, lambda round_, kept: kept < args.episodes, args.episodes


def orchard_row() -> tuple:
    """Row setup, as `hedge` returns it for the hedge: one unit per environment, --rounds rounds."""
    part = tuple(int(n) for n in re.fullmatch(r"(\d+)-(\d+)", args.only).groups()) if args.only else None
    cfg, units, without, draw = collection.orchard_row(args.row, args.seed, RANGES if args.randomize else None, part)
    if without:
        say(f"left out, no apple with a plan: {', '.join(without)}")
    settings = {"seed": args.seed, "row": args.row, "part": args.only, "units": [unit.name for unit in units],
                "rounds": args.rounds, "bank_sky": cfg.scene.dome.spawn.texture_file, "skies": list(rows.skies(units))}
    return cfg, settings, draw, lambda round_, kept: round_ < args.rounds, args.rounds * len(units)


def main():
    cfg, settings, draw, more, goal = orchard_row() if args.row else hedge()
    cfg.sim.device = args.device
    if args.randomize:
        randomizer.enable(cfg)
        settings["randomize"] = dataclasses.asdict(RANGES)
    if args.drift:
        settings["drift"] = {key: value for key, value in dataclasses.asdict(RANGES).items()
                             if key.startswith("drift")}
    if args.fast:
        settings["expert"] = dataclasses.asdict(expert.FAST)
    env = ManagerBasedEnv(cfg)
    stager, view = (row.RowStager(env), RowView) if args.row else (staging.Stager(env), View)
    session = Collection(env, OUT / "dataset", args.recorder_python, stager, view, args.seed,
                         randomizer.Randomizer(env) if args.randomize else None,
                         drift.Drift(env.num_envs, env.step_dt, RANGES) if args.drift else None,
                         expert_cfg=expert.FAST if args.fast else expert.DEFAULT, ranges=RANGES)

    say(f"collect  {f'{args.rounds} rounds on the row' if args.row else f'{args.episodes} episodes'}   "
        f"{env.num_envs} envs   seed {args.seed}")
    code = subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                          capture_output=True, text=True).stdout.strip()
    (OUT / "run.json").write_text(json.dumps(settings | {"code": code or "unknown"}, indent=2) + "\n")
    attempts = kept = round_ = 0
    try:
        with torch.inference_mode():
            while more(round_, kept):
                world, drawn = draw(round_, attempts)
                session.stager.set_world(world)
                starts = [functools.partial(session.episode, scene=scene) for scene in drawn]     # one per environment
                for env_id, view, verdict, frames, physics in rollout.pinned([[start] for start in starts],
                                                                            session.step, app.is_running):
                    attempts, kept = attempts + 1, kept + (verdict == expert.KEPT)
                    report.append_row(OUT / "attempts.csv", {
                        "attempt": attempts, "round": round_ + 1, "env": env_id, "scene_seed": view.scene.seed,
                        **view.columns, "verdict": verdict, "frames": frames, **physics})
                    say(f"attempt {attempts:4d}  {view.label:<16} {len(view.targets)} apples   "
                        f"{verdict:<14} {frames * env.step_dt:3.0f} s   kept {kept}/{goal}")
                round_ += 1
                assert attempts < MIN_KEPT_AFTER or kept >= MIN_KEPT * attempts, \
                    f"only {kept} of {attempts} attempts were kept: the expert or the scenes are broken"
    finally:        # also after a stop or an error: the episodes kept so far become the dataset
        totals = session.recorder.close()
        say(f"kept {kept} of {attempts} attempts   {totals['episodes']} episodes, {totals['frames']} frames in "
            f"{OUT / 'dataset'}")
    env.close()


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "collect.log")
