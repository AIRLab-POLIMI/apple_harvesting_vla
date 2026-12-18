"""DAgger in simulation: a checkpoint drives, and where it fails the scripted expert takes over and corrects it; or,
before any checkpoint exists, the clumsy expert drives and fails on purpose. The checkpoint must command joints, as
the expert corrections do, and take one frame as input.

    python scripts/dagger.py --checkpoint <run>/pretrained_model --out data/<name> --scenes 24 --num_envs 8 \\
        --seed 1001 --headless --enable_cameras
    ... --randomize                         physics, cameras and light drawn as with --randomize in the collection
    ... --apples 3-5                        apples of a random scene, as in the collection
    ... --row <units> --only 1-16 --rounds 3    replaces --scenes and --num_envs, for the row: a part of the folder's
                                                units, one environment each; the expert takes over only at home
    python scripts/dagger.py --clumsy --scene hedge_v2 --apples 3-5 --out data/<name> --scenes 8 --num_envs 8 \\
        --headless --enable_cameras         no policy: the clumsy expert misses every apple (`harvest.collect.clumsy`)
    python scripts/dagger.py --clumsy --row <units> --only 1-16 --out data/<name> --headless --enable_cameras
                                            the same in the row: it stops short of the grasp on the plan lines,
                                            and the expert takes over wherever the arm stops

Scenes are drawn as in the collection, from --seed: use a seed different from those of the collections the checkpoint
was trained on. The expert takes over after a missed grasp, a stall, or a rest at home with apples left
(`harvest.takeover`): from the current arm pose it opens the gripper, backs out and picks the apple again, or carries
the apple in the gripper to the basket, and hands the arm back at home. Every segment (policy or correction) is an
episode of <out>/dataset with LeRobot's `intervention` column; <out>/segments.csv records the kind of each segment,
the takeover cause and the outcome; <out>/corrections.json and <out>/policy.json list the episodes of each kind. The
segments of the clumsy expert are never recorded: the dataset holds only the corrections, and <out>/picks.csv records
the outcome of every pick (`harvest.collect.clumsy`). To train on the corrections only, or to extract them as a
dataset to merge with others:

    lerobot-train --dataset.repo_id=dagger --dataset.root=<out>/dataset \\
        --dataset.episodes="$(cat <out>/corrections.json)" ...
    lerobot-edit-dataset --repo_id dagger --root <out>/dataset --new_repo_id corrections --new_root <out>/corrections \\
        --operation.type delete_episodes --operation.episode_indices "$(cat <out>/policy.json)"

The attempts (one per scene) go to <out>/episodes.csv, every other message to <out>/dagger.log.
"""
import argparse
import dataclasses
import functools
import json
import math
import os
import re
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

HEDGE = {"scenes": 24, "num_envs": 1, "scene": "hedge_v1", "apples": None}     # options of each mode and their
ROW = {"rounds": 1, "only": None}                                               # defaults

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", help="a pretrained_model folder")
parser.add_argument("--clumsy", action="store_true",
                    help="no policy: the clumsy expert drives and misses every apple on purpose "
                         "(harvest.collect.clumsy); its steps are not recorded, the dataset holds only the corrections")
parser.add_argument("--out", help="run folder; it must not contain a dataset yet")
parser.add_argument("--scenes", type=int, help="hedge: episodes to run, 24 if not given")
parser.add_argument("--num_envs", type=int, help="hedge: episodes running in parallel, 1 if not given")
parser.add_argument("--scene", choices=("hedge_v1", "hedge_v2"), help="hedge: which hedge, hedge_v1 if not given")
parser.add_argument("--apples", help="hedge: min-max apples of a random scene, as in scripts/collect.py")
parser.add_argument("--mixed", action="store_true", help="hedge_v1: mixed fruits, as in scripts/collect.py --mixed")
parser.add_argument("--row", help="orchard row: folder of its units, one environment per unit")
parser.add_argument("--rounds", type=int, help="row: episodes per unit, 1 if not given")
parser.add_argument("--only", help="row: first-last, use only these units with a plan, counted from 1")
parser.add_argument("--seed", type=int, default=1001, help="seed of apple scales, scenes, lights and noise")
parser.add_argument("--episode_s", type=float, default=300.0, help="maximum episode length in simulated seconds")
parser.add_argument("--randomize", action="store_true", help="as in scripts/collect.py --randomize")
parser.add_argument("--sheets", action="store_true",
                    help="a sheet of every correction in <out>/sheets: both cameras every 2 s, from 4 s before it")
parser.add_argument("--policy_python", default=os.environ.get("HARVEST_POLICY_PYTHON"),
                    help="python of the LeRobot environment, for the policy and the recorder; HARVEST_POLICY_PYTHON "
                         "if not given")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for needed in ("out", "policy_python", *([] if args.clumsy else ["checkpoint"])):
    if getattr(args, needed) is None:       # not `required`: AppLauncher parses the arguments with --help removed
        parser.error(f"--{needed} is needed")
if args.clumsy and args.checkpoint:
    parser.error("--clumsy drives instead of a checkpoint: give only one of them")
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
say = screen.quiet(OUT / "dagger.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "dagger.log")

import subprocess
from collections import Counter

import torch
from isaaclab.envs import ManagerBasedEnv
from PIL import Image, ImageDraw

from harvest import outcome, randomize, report, rollout, takeover
from harvest.collect import clumsy, collection, expert
from harvest.collect.dagger import Dagger
from harvest.collect.view import RowView, View
from harvest.env import randomizer, row, staging
from harvest.policy import Policy

RANGES = randomize.ranges("row" if args.row else args.scene)
# columns of segments.csv, fixed for every segment: segments of attempts cut short by a stop still hold their shots
SEGMENT_COLUMNS = ("attempt", "round", "env", "scene_seed", "segment", "kind", "cause", "end", "frames", "kept",
                   "shard_episode", "episode")


def scenes_to_run() -> tuple:
    """Environment config, stager, view and takeover gate, run settings, the draw of a round and the round count."""
    if args.row:
        part = tuple(int(n) for n in re.fullmatch(r"(\d+)-(\d+)", args.only).groups()) if args.only else None
        cfg, units, without, draw = collection.orchard_row(args.row, args.seed, RANGES if args.randomize else None,
                                                           part)
        if without:
            say(f"left out, no apple with a plan: {', '.join(without)}")
        settings = {"row": args.row, "part": args.only, "units": [unit.name for unit in units], "rounds": args.rounds}
        gate = takeover.Rules() if args.clumsy else takeover.ROW   # a policy leaves the plan lines; clumsy does not
        return cfg, (row.RowStager, RowView, gate), settings, draw, args.rounds
    cfg, scales, draw = collection.hedge(args.scene, args.seed, args.num_envs, RANGES if args.randomize else None,
                                         args.apples, fruits=args.mixed)
    settings = {"scene": args.scene, "num_envs": args.num_envs, "scenes": args.scenes, "apples": args.apples,
                "apple_scales": scales} | ({"mixed": True} if args.mixed else {})
    return cfg, (staging.Stager, View, takeover.Rules()), settings, draw, -(-args.scenes // args.num_envs)


def sheet(path: Path, before: dict, correction: dict, step_dt: float):
    """Shots of a correction below those of the preceding driver segment: one row per shot, wrist then front."""
    rows = [(before["kind"], t - before["frames"] * step_dt, *shot) for t, *shot in before.get("shots", [])]
    rows += [("correction", t, *shot) for t, *shot in correction["shots"]]
    height, width = rows[0][2].shape[:2]
    canvas = Image.new("RGB", (2 * width + 150, height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (kind, t, ego, front) in enumerate(rows):
        canvas.paste(Image.fromarray(ego), (150, k * height))
        canvas.paste(Image.fromarray(front), (150 + width, k * height))
        draw.text((8, k * height + 8), f"{kind}\n{t:+.1f} s", fill="red" if kind == "correction" else "black")
    draw.text((8, height * len(rows) - 40), f"{correction['cause']}\n-> {correction['end']}", fill="black")
    canvas.save(path)


def situations(segments: list[dict], picks: list[dict]) -> list[str]:
    """Summary of a clumsy-expert run by situation: the picks and their outcomes, and the corrections after them (each
    follows the last pick of the previous segment); then the corrections that found no apple left and went home."""
    last = {(pick["attempt"], pick["segment"]): pick for pick in picks}
    after = [(s, last.get((s["attempt"], s["segment"] - 1), {})) for s in segments if s["kind"] == "correction"]
    count = lambda rows: (f"corrections kept {sum(s['kept'] for s in rows)}/{len(rows)}, "
                          f"{sum(s['frames'] for s in rows if s['kept'])} frames")
    lines = []
    for situation in clumsy.SITUATIONS:
        ends = Counter(pick["outcome"] for pick in picks if pick["situation"] == situation)
        lines.append(f"{situation:<5}  picks {ends.total()} ({', '.join(f'{end} {n}' for end, n in ends.most_common())}) "
                     f"   {count([s for s, pick in after if pick.get('situation') == situation])}")
    home = [s for s, pick in after if pick.get("left") == 0]
    rested = sum(s["kept"] for s in home) * expert.DEFAULT.rest_home
    return lines + [f"home   no apple left: {count(home)}, {rested} of them at rest at home"]


def number_episodes(segments: list[dict], saved: list[int]):
    """Set the dataset episode of each kept segment: the shards are joined in environment order."""
    first = [sum(saved[:env]) for env in range(len(saved))]
    for segment in segments:
        segment["episode"] = first[segment["env"]] + segment["shard_episode"] if segment["kept"] else ""


def main():
    cfg, (stager, view, gate), settings, draw, rounds = scenes_to_run()
    cfg.sim.device = args.device
    if args.randomize:
        randomizer.enable(cfg)
        settings["randomize"] = dataclasses.asdict(RANGES)
    env = ManagerBasedEnv(cfg)
    policy = None if args.clumsy else Policy(Path(args.checkpoint).resolve(), args.policy_python, args.device)
    rules = outcome.Rules(episode_s=args.episode_s, stall_s=float("inf"))
    session = Dagger(env, OUT / "dataset", args.policy_python, stager(env), view, args.seed, policy, gate, rules,
                     randomizer.Randomizer(env) if args.randomize else None, snap_s=2.0 if args.sheets else None,
                     ranges=RANGES)
    if args.sheets:
        (OUT / "sheets").mkdir(exist_ok=True)
    code = subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                          capture_output=True, text=True).stdout.strip()
    driver = {"clumsy": dataclasses.asdict(clumsy.ROW if args.row else clumsy.MISS)} if args.clumsy else {
        "checkpoint": str(Path(args.checkpoint).resolve()), "lerobot": policy.info["lerobot"]}
    turned_off = {key: None if value == math.inf else value for key, value in dataclasses.asdict(rules).items()}
    (OUT / "run.json").write_text(json.dumps(settings | driver | {     # JSON has no infinity: a rule turned off is null
        "seed": args.seed, "gate": dataclasses.asdict(gate), "rules": turned_off,
        "code": code or "unknown"}, indent=2, allow_nan=False) + "\n")
    say(f"dagger  {'clumsy expert' if args.clumsy else '/'.join(Path(args.checkpoint).resolve().parts[-3:-1])}   "
        f"{f'{args.rounds} rounds on the row' if args.row else f'{args.scenes} scenes'}   {env.num_envs} envs   "
        f"seed {args.seed}")
    count, segments, picks = 0, [], []
    try:
        with torch.inference_mode():
            for round_ in range(rounds):
                world, drawn = draw(round_, count)
                drawn = drawn[:args.scenes - count] if not args.row else drawn
                session.stager.set_world(world)
                starts = [[functools.partial(session.episode, scene=scene)] for scene in drawn]
                for env_id, seen, _, _, physics in rollout.pinned(starts, session.step, app.is_running):
                    tracker, ended, parts, tried = session.results[env_id]
                    for before, part in zip(parts, parts[1:]):
                        if args.sheets and part["kind"] == "correction":
                            sheet(OUT / "sheets" / f"attempt{count + 1:03d}_{part['segment']}_{part['cause']}_"
                                  f"{part['end']}.png", before, part, env.step_dt)
                    for part in parts:
                        part.pop("shots", None)
                    scene = {"attempt": count + 1, "round": round_ + 1, "env": env_id, "scene_seed": seen.scene.seed}
                    segments += [scene | part for part in parts]
                    picks += [scene | pick for pick in tried]
                    for pick in tried:
                        report.append_row(OUT / "picks.csv", scene | pick)
                    taken = [part for part in parts if part["kind"] == "correction"]
                    row_ = tracker.row() | {"goal": tracker.goal, "end": ended, "takeovers": len(taken),
                                            "causes": " ".join(part["cause"] for part in taken),
                                            "corrections_kept": sum(part["kept"] for part in taken)}
                    report.append_row(OUT / "episodes.csv", scene | seen.columns | row_ | physics)
                    count += 1
                    say(f"attempt {count:3d}  {seen.label:<16} {min(tracker.collected, tracker.goal)}/{tracker.goal} "
                        f"delivered   "
                        f"{ended:<17} takeovers {len(taken)}"
                        + (f" ({row_['causes']}), kept {row_['corrections_kept']}" if taken else ""))
    finally:        # also after a stop or an error: the segments recorded so far become the dataset, checked
        totals = session.recorder.close()
        segments += [{"attempt": "", "round": "", "env": env_id, "scene_seed": ""} | part      # cut short
                     for env_id, parts in enumerate(session.ongoing) for part in parts]
        number_episodes(segments, session.saved)
        for segment in segments:
            report.append_row(OUT / "segments.csv", {key: segment[key] for key in SEGMENT_COLUMNS})
        kept = [s for s in segments if s["kind"] == "correction" and s["kept"]]
        (OUT / "corrections.json").write_text(json.dumps([s["episode"] for s in kept]) + "\n")
        (OUT / "policy.json").write_text(json.dumps([s["episode"] for s in segments
                                                      if s["kind"] == "policy" and s["kept"]]) + "\n")
        taken = [s for s in segments if s["kind"] == "correction"]
        simulated, recorded = Counter(), Counter()
        for s in segments:
            simulated[s["kind"]] += s["frames"]
            recorded[s["kind"]] += s["frames"] if s["kept"] else 0
        say(f"takeovers {len(taken)} in {count} episodes: "
            + ", ".join(f"{cause} {n}" for cause, n in Counter(s["cause"] for s in taken).most_common()))
        say(f"corrections kept {report.rate(len(kept), len(taken)) if taken else '0/0'}   frames kept/simulated: "
            + ", ".join(f"{kind} {recorded[kind]}/{simulated[kind]}" for kind in simulated))
        for line in situations(segments, picks) if args.clumsy else []:
            say(line)
        say(f"{totals['episodes']} episodes, {totals['frames']} frames in {OUT / 'dataset'}")
        assert totals["frames"] == sum(recorded.values()), \
            f"the dataset has {totals['frames']} frames, the recorded segments {sum(recorded.values())}"
    if policy is not None:
        policy.close()
    env.close()


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "dagger.log")
