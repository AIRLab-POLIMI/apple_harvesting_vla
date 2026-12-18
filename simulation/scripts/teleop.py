"""Teleoperation: the seven-motor SO-101 leader drives the simulated arm, recorded as the collection records the
expert, on hedge_v1 or hedge_v2. One arm, in Isaac's window, in real time.

    python scripts/teleop.py --out data/<name> --port /dev/ttyACM0 --calibration <leader_7dof.json> --enable_cameras
    python scripts/teleop.py --out data/<name> --replay <collection run> --attempt 3 --headless --enable_cameras

Keys in Isaac's window: S starts recording once the leader is near the arm (the gap is printed), and saves when
pressed again; C discards the episode and stages the same scene again; N discards it and stages the next scene; Q
discards it and quits. With --replay a fake leader replays the actions of one attempt of a collection run
(scripts/collect.py) on the same scene, at simulation speed, and the episode is saved when the actions run out.

The dataset is written to <out>/dataset: one frame per control step at 30 Hz of simulated time, with the state and
images before the step and the leader reading as the action. The episodes are listed in <out>/episodes.csv.
"""
import argparse
import csv
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", help="run folder; it must not contain a dataset yet")
parser.add_argument("--port", help="serial port of the leader")
parser.add_argument("--calibration", help="leader calibration file, written by the LeRobot fork's lerobot-calibrate")
parser.add_argument("--replay", help="collection run (scripts/collect.py) whose attempt a fake leader replays")
parser.add_argument("--attempt", type=int, help="--replay: attempt number, counted from 1 as in attempts.csv")
parser.add_argument("--scene", choices=("hedge_v1", "hedge_v2"), help="which hedge, hedge_v1 if not given; --replay "
                    "uses the run's")
parser.add_argument("--seed", type=int, help="seed of the apple scales, the scenes and the lights, 2001 if not given; "
                    "--replay uses the run's")
parser.add_argument("--lerobot_python", default=os.environ.get("HARVEST_POLICY_PYTHON"),
                    help="python of the LeRobot environment, for the leader and the recorder; HARVEST_POLICY_PYTHON "
                         "if not given")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for needed in ("out", "lerobot_python") + (("attempt",) if args.replay else ("port", "calibration")):
    if getattr(args, needed) is None:      # not `required`: AppLauncher parses the arguments with --help removed
        parser.error(f"--{needed} is needed")
if not args.replay and args.headless:
    parser.error("the operator needs Isaac's window and its keys: no --headless with a leader")
if args.replay:         # the collection run to replay: its settings and attempts
    if not (Path(args.replay) / "run.json").is_file():
        parser.error(f"{args.replay} has no run.json: --replay takes the --out of scripts/collect.py")
    RUN = json.loads((Path(args.replay) / "run.json").read_text())
    with open(Path(args.replay) / "attempts.csv", newline="") as file:
        ATTEMPTS = list(csv.DictReader(file))
    if "row" in RUN:
        parser.error(f"--replay supports only hedge collections: {args.replay} was collected in the row")
    if {"randomize", "drift"} & RUN.keys():
        parser.error("a run with --randomize or --drift cannot be replayed exactly")
    if not 1 <= args.attempt <= len(ATTEMPTS):
        parser.error(f"--attempt {args.attempt}: {args.replay} has attempts 1-{len(ATTEMPTS)}")
    if args.scene or args.seed is not None:
        parser.error("--replay uses the scene and seed of its run: no --scene or --seed")
args.scene, args.seed = ((RUN.get("scene", "hedge_v1"), RUN["seed"]) if args.replay else
                         (args.scene or "hedge_v1", 2001 if args.seed is None else args.seed))
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "teleop.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "teleop.log")

import time

import torch
from isaaclab.envs import ManagerBasedEnv

from harvest import joints, report, rollout
from harvest.collect import collection, expert
from harvest.collect.collection import Collection, Lead
from harvest.collect.view import View
from harvest.env import staging
from harvest.leader import Leader

NEAR = 5.0          # an episode can start once every leader joint is within this of the arm joint (normalized)


class Keyboard:
    """Operator keys from Isaac's window."""

    def __init__(self):
        from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg

        self.device, self.keys = Se3Keyboard(Se3KeyboardCfg()), set()       # its SE(3) commands are unused
        for key in "SCNQ":
            self.device.add_callback(key, lambda key=key: self.keys.add(key))

    def pressed(self) -> set[str]:
        """The keys pressed since the last call."""
        keys, self.keys = self.keys, set()
        return keys


class Teleop(Collection):
    """Collection harness with the arm driven by the leader."""

    def __init__(self, env, leader: Leader, keys: Keyboard | None):
        super().__init__(env, OUT / "dataset", args.lerobot_python, staging.Stager(env), View, seed=args.seed)
        self.leader, self.keys, self.next_step = leader, keys, None

    def drive(self, view):
        """Hold the arm still until the leader is near it and the operator starts, then follow the leader and record
        every step. Returns KEPT to save, or the operator's choice: redo, next or quit. A start pressed while the
        leader is far is ignored; a replay starts at once and saves when its rows run out."""
        recording, lead, waited = False, self.leader.read(), 0
        while lead is not None:
            pressed = self.keys.pressed() if self.keys is not None else {"S"}
            for key, verdict in (("C", "redo"), ("N", "next"), ("Q", "quit")):
                if key in pressed:
                    return verdict
            if recording and "S" in pressed and self.keys is not None:
                return expert.KEPT
            gap = self.gap(lead, view.env_id)
            recording = recording or (gap < NEAR and "S" in pressed)
            if not recording:
                assert self.keys is not None, f"the replay starts {gap:.1f} away from the arm"
                waited += 1
                if waited % 30 == 0:
                    say(f"leader {gap:5.1f} from the arm" + ("   S to start" if gap < NEAR else ""))
            yield self.paced(Lead(lead, record=True) if recording else self.settle)
            lead = self.leader.read()
        return expert.KEPT

    def gap(self, lead: torch.Tensor, env_id: int) -> float:
        return (lead - joints.sim_to_leader(self.obs["joints"][env_id], *self.limits).cpu()).abs().max().item()

    def paced(self, want):
        """Return `want` once a control period of wall-clock time has passed since the last step: real-time pacing."""
        if self.keys is not None:
            now = time.monotonic()
            self.next_step = max(self.next_step or now, now - self.env.step_dt) + self.env.step_dt
            time.sleep(max(0.0, self.next_step - now))
        return want


def replayed() -> tuple:
    """Single-arm environment with the scene of --attempt of the --replay run, and the episode of that attempt in the
    run dataset: the episodes are the kept attempts ordered by environment, then by attempt."""
    this = ATTEMPTS[args.attempt - 1]
    env_id, round_ = int(this["env"]), int(this["round"])
    assert this["verdict"] == expert.KEPT, f"attempt {args.attempt} was not kept: it has no episode"
    cfg, scales, draw = collection.hedge(RUN.get("scene", "hedge_v1"), RUN["seed"], RUN["num_envs"],
                                         apples=RUN.get("apples"), empty=RUN.get("empty", 0.0),
                                         fruits=RUN.get("mixed", False))
    first = min(int(row["attempt"]) for row in ATTEMPTS if int(row["round"]) == round_)
    world, drawn = draw(round_ - 1, first - 1)
    scene = drawn[env_id]
    # redrawn as it ran: check the seed, the apple sizes, and the layout and apple count in attempts.csv
    again = (scene.seed, scene.spec["layout"], len(scene.apples))
    assert again == (int(this["scene_seed"]), this["layout"], int(this["apples"])), \
        f"attempt {args.attempt} draws again as {again}, attempts.csv has {this}"
    assert list(scales[env_id]) == RUN["apple_scales"][env_id], f"attempt {args.attempt}: different apple sizes"
    cfg.scene.num_envs, cfg.events.apples.params["scales"] = 1, [scales[env_id]]
    kept = sorted((int(row["env"]), int(row["attempt"])) for row in ATTEMPTS if row["verdict"] == expert.KEPT)
    return cfg, world, scene, kept.index((env_id, args.attempt))


def main():
    if args.replay:
        cfg, world, scene, episode = replayed()
        leader, keys = Leader(args.lerobot_python, "replay", str(Path(args.replay) / "dataset"), str(episode)), None
    else:
        cfg, _, draw = collection.hedge(args.scene, args.seed, 1)
        leader, keys = Leader(args.lerobot_python, "so101", args.port, args.calibration), Keyboard()
    cfg.sim.device = args.device
    env = ManagerBasedEnv(cfg)
    session = Teleop(env, leader, keys)
    say(f"teleop  {f'replay of attempt {args.attempt} of {args.replay}' if args.replay else args.scene}")
    count = round_ = 0
    try:
        with torch.inference_mode():
            while True:
                if not args.replay:
                    world, (scene,) = draw(round_, round_)
                session.stager.set_world(world)
                ((_, view, verdict, frames, _),) = rollout.pinned([[lambda e: session.episode(e, scene)]],
                                                                  session.step, app.is_running)
                count += verdict == expert.KEPT
                report.append_row(OUT / "episodes.csv", {"scene_seed": scene.seed, **view.columns, "verdict": verdict,
                                                         "frames": frames,
                                                         "delivered": len(view.in_basket() & view.targets)})
                say(f"scene {scene.seed}  {view.label:<16} {len(view.in_basket() & view.targets)}/{len(view.targets)} "
                    f"delivered   {verdict:<5} {frames * env.step_dt:3.0f} s   saved {count}")
                if args.replay or verdict == "quit":
                    break
                round_ += verdict != "redo"
    finally:
        totals = session.recorder.close()
        leader.close()
    env.close()
    say(f"{totals['episodes']} episodes, {totals['frames']} frames in {OUT / 'dataset'}")


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "teleop.log")
