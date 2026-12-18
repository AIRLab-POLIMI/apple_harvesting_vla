"""Evaluate a checkpoint on a battery of scenes, several environments at a time.

    python scripts/eval.py --checkpoint <run>/pretrained_model --actions joint --out results/<name> \\
        --num_envs 16 --headless --enable_cameras
    ... --mode qp_rtc --delays real        chunks arrive late, as on the real arm, and are smoothed as they enter
    ... --scenes <row battery> --group 2   replaces --num_envs, for the orchard row: the units of one group of the
                                           battery, one per environment
    ... --driver expert                    replaces --checkpoint and --actions, in the row: the scripted expert of
                                           the collection, to check the rules

The script prints a line per episode and one for the run, and writes the same lines to <out>/summary.txt. The
episodes go to <out>/episodes.csv, each target to <out>/targets.csv, the settings to <out>/run.json, every other
message to <out>/eval.log. Running the same command again resumes a stopped run; all groups of a row battery write to
the same <out>, one process per group (`scripts/row_battery.py`).
"""
import argparse
import json
import os
import re
import struct
from pathlib import Path

from isaaclab.app import AppLauncher

from harvest import screen
from harvest.inference import delays        # standard library only, like screen: both are imported before Isaac

RTC_HORIZON = 22            # rtc and qp_rtc: commands left when an arm requests a new chunk, if --horizon is not
                            # given; the QP-RTC setting of the paper
RTC_CHUNK = 40              # chunk rows in the real-time modes, whatever chunk size the checkpoint was trained with
ACTIONS = ("joint", "rpy", "ref_rpy", "rot6d", "ref_rot6d")     # action spaces of a checkpoint: harvest.policy_io
NORMALIZER = "policy_preprocessor_step_*_normalizer_processor.safetensors"     # dataset statistics of a checkpoint
# The gripper reads 70 with the fingers open at the start of an episode (harvest.joints), and most dataset frames are
# at that value; data normalized with 100 = 0.035 m of travel read 100 there
GRIPPER_MEDIAN_MAX = 95.0


def misfit(battery: Path) -> str | None:
    """Error for the first of --only, --group, --num_envs and --driver that does not fit the battery file, or None."""
    written = json.loads(battery.read_text())
    groups, count = len(written.get("groups", ())), len(written["scenes"])      # no groups: a hedge battery
    first, last = map(int, args.only.split("-")) if args.only else (1, 1)
    # a group lists its units as folders, relative to the file or absolute; a scene names its unit by folder name
    group = groups and (args.group or 1) <= groups and written["groups"][(args.group or 1) - 1]
    units = group and {Path(folder).name for folder in group["units"]}
    ours = [number for number, spec in enumerate(written["scenes"], 1) if units and spec["unit"] in units]
    return (f"--only {args.only}: {battery} has {count} scenes" if last > count else
            "--group and --driver expert are for the row's batteries"
            if not groups and (args.group or args.driver == "expert") else
            "--num_envs: the row has one environment per unit of a group" if groups and args.num_envs else
            f"{battery} has {groups} groups: say which with --group" if groups > 1 and not args.group else
            f"--group {args.group}: {battery} has {groups} groups" if (args.group or 1) > max(groups, 1) else
            f"--only {args.only} has none of the scenes of group {args.group or 1}: {', '.join(map(str, ours))}"
            if args.only and units and not any(first <= number <= last for number in ours) else None)


def gripper_median(checkpoint: Path) -> float:
    """Median gripper value over the training frames of a checkpoint, from its normalizer statistics: the
    second-to-last state value in every layout of `harvest.policy_io`."""
    [stats] = checkpoint.glob(NORMALIZER)
    with open(stats, "rb") as file:     # safetensors: header length, JSON header, then the tensors
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        entry = header["observation.state.q50"]
        assert entry["dtype"] == "F32", f"{stats}: the median of the state is {entry['dtype']}, not F32"
        start, end = entry["data_offsets"]
        file.seek(file.tell() + start)
        return struct.unpack(f"<{(end - start) // 4}f", file.read(end - start))[-2]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", help="a pretrained_model folder")
parser.add_argument("--actions", choices=ACTIONS, help="action space of the checkpoint: joint, or the hand pose with "
                                                       "the rotation as rpy, ref_rpy, rot6d or ref_rot6d")
parser.add_argument("--out", help="folder of the results")
parser.add_argument("--scenes", help="battery file; harvest/assets/scenes/curated_60.json if not given")
parser.add_argument("--only", help="first-last: only these scenes of the battery, counted from 1")
parser.add_argument("--group", type=int, help="row: battery group, counted from 1")
parser.add_argument("--slots", type=int, help="row: maximum number of movable apples per unit; "
                    "16 if not given (the paper's dense-row setting: 100)")
parser.add_argument("--num_envs", type=int, help="hedge: episodes running in parallel, 1 if not given; the row "
                                                 "has one environment per unit")
parser.add_argument("--repeats", type=int, default=1, help="episodes per scene: they differ in policy noise, delays "
                                                         "and --randomize draws; expert episodes differ only with "
                                                         "--randomize")
parser.add_argument("--driver", default="policy", choices=["policy", "expert"],
                    help="what moves the arm: the checkpoint, or (row only) the scripted expert of the collection")
parser.add_argument("--mode", default="sync", choices=["sync", "rtc", "qp_rtc"],
                    help="sync: the simulation waits for the policy. rtc: chunks arrive late and continue the "
                         "previous one. qp_rtc: as rtc, and chunks are smoothed from the last arm command")
parser.add_argument("--delays", help="chunk delay: real (measured on the real arm), a number of ticks, or a file "
                                     "with ticks, counts and hz, as harvest/assets/delays/real_30hz.json. Needed by rtc "
                                     "and qp_rtc; in sync the arm holds its last command while waiting")
parser.add_argument("--horizon", type=int, help="rtc and qp_rtc: commands left when an arm requests a new chunk; "
                                                f"{RTC_HORIZON} if not given")
parser.add_argument("--guidance", type=int, help="rtc and qp_rtc: delay given to the policy, in place of the true one")
parser.add_argument("--chunk_steps", type=int, help="sync: actions played from each chunk; the checkpoint's own if not given")
parser.add_argument("--noise_file", help="tensor that every chunk starts from, in place of fresh noise")
parser.add_argument("--seed", type=int, default=42, help="seed of policy noise, delays, --randomize draws, "
                                                       "and the scenes without a seed of their own")
parser.add_argument("--episode_s", type=float, default=400.0, help="maximum episode length in simulated seconds")
parser.add_argument("--randomize", action="store_true",
                    help="redraw the physics and cameras for every episode and the light for every group of "
                         "scenes under one World (harvest.randomize)")
parser.add_argument("--fast", action="store_true",
                    help="expert driver: faster free motion (harvest.collect.expert.FAST); experimental")
parser.add_argument("--policy_python", default=os.environ.get("HARVEST_POLICY_PYTHON"),
                    help="python of the LeRobot environment; HARVEST_POLICY_PYTHON if not given")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
given = lambda *names: [f"--{name}" for name in names if getattr(args, name) is not None]     # noqa: E731
for needed in ("out",) + (("checkpoint", "actions", "policy_python") if args.driver == "policy" else ()):
    if getattr(args, needed) is None:      # not `required`: AppLauncher parses the arguments with --help removed
        parser.error(f"--{needed} is needed")
if args.driver == "expert" and (wrong := given("checkpoint", "actions", "delays", "horizon", "guidance",
                                               "chunk_steps", "noise_file") + ["--mode"] * (args.mode != "sync")):
    parser.error(f"{', '.join(wrong)}: for a policy, not for --driver expert")
if args.driver == "policy" and len(list(Path(args.checkpoint).glob(NORMALIZER))) != 1:
    parser.error(f"--checkpoint {args.checkpoint}: not a pretrained_model folder with one {NORMALIZER}")
if args.driver == "policy" and (median := gripper_median(Path(args.checkpoint))) > GRIPPER_MEDIAN_MAX:
    parser.error(f"--checkpoint {args.checkpoint} was trained with a gripper where 100 is 0.035 m of travel (median "
                 f"gripper state {median:.1f}): here 100 is 0.05 m (harvest.joints), so it would misread the gripper")
if args.fast and args.driver != "expert":
    parser.error("--fast: only with --driver expert, whose free motion it speeds up")
if args.mode == "sync" and (wrong := given("horizon", "guidance")):
    parser.error(f"{', '.join(wrong)}: for --mode rtc and qp_rtc")
if args.mode != "sync" and given("chunk_steps"):
    parser.error("--chunk_steps: for --mode sync, where an arm plays that many actions of each chunk")
if args.mode != "sync" and args.delays is None:
    parser.error(f"--mode {args.mode} needs --delays")
if args.delays and not (args.delays == "real" or args.delays.isdigit() or Path(args.delays).is_file()):
    parser.error(f"--delays is real, a number of ticks or a file: no file {args.delays}")
if args.mode == "sync" and args.delays and args.actions != "joint":
    parser.error("in sync the arm holds its joint command during a delay: --delays needs --actions joint")
if args.only and not ((part := re.fullmatch(r"(\d+)-(\d+)", args.only)) and 1 <= int(part[1]) <= int(part[2])):
    parser.error(f"--only is first-last, counted from 1, first <= last: not {args.only}")
for name in ("group", "num_envs", "repeats", "horizon", "chunk_steps"):
    if (value := getattr(args, name)) is not None and value < 1:
        parser.error(f"--{name} counts from 1: not {value}")
if args.guidance is not None and args.guidance < 0:
    parser.error(f"--guidance is a delay in ticks, 0 or more: not {args.guidance}")
if args.chunk_steps:
    config = json.loads((Path(args.checkpoint) / "config.json").read_text())
    rows = config.get("chunk_size", config["n_action_steps"])      # chunk length, as policy_worker reads it
    if args.chunk_steps > rows:
        parser.error(f"--chunk_steps {args.chunk_steps}: a chunk of this checkpoint has {rows} actions")
DELAYS = args.delays and (delays.Delays.constant(int(args.delays)) if args.delays.isdigit() else
                          delays.Delays.load(delays.REAL if args.delays == "real" else args.delays))
if args.mode != "sync" and not (DELAYS.ticks[0] >= 1 and DELAYS.ticks[-1] < RTC_CHUNK):
    parser.error(f"--mode {args.mode}: a chunk of {RTC_CHUNK} rows arrives 1 to {RTC_CHUNK - 1} ticks after it is "
                 f"requested, --delays {args.delays} gives {DELAYS.ticks[0]} to {DELAYS.ticks[-1]}")
BATTERY = Path(args.scenes or Path(__file__).parents[1] / "harvest" / "assets" / "scenes" / "curated_60.json")
if not BATTERY.is_file():
    parser.error(f"no battery {BATTERY}")
if trouble := misfit(BATTERY):
    parser.error(trouble)
if args.mode != "sync" and args.horizon is None:
    args.horizon = RTC_HORIZON
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
say = screen.quiet(OUT / "eval.log")
app = AppLauncher(args).app
screen.guard(say, OUT / "eval.log")

import dataclasses
import functools
import hashlib
import subprocess
from typing import NamedTuple

import torch
from isaaclab.envs import ManagerBasedEnv

from harvest import joints, outcome, policy_io, randomize, report, rollout, scenes
from harvest.collect import expert, vision
from harvest.collect.view import RowView, command
from harvest.env import randomizer, row, staging, variants
from harvest.inference.qp import QP
from harvest.inference.realtime import Realtime, Settings
from harvest.policy import Policy, Sync
from harvest.robot import JOINTS
from harvest.row import scenes as rows
from harvest.seeds import LIGHT, NOISE, RANDOM, seed_of      # random streams of --randomize and of the policy noise

if args.slots is not None:
    assert args.slots > 0, f"--slots {args.slots}: a unit needs at least one slot"
    rows.SLOTS = args.slots      # set before the row environment is configured, which has one apple per slot

HOME_HOLD_STEPS = 10        # steps an arm sent home holds the home pose before settling (paper evaluation protocol)
POLICY = "policy"           # yielded by an episode when the policy should move its arm
# per episode of a hand-pose policy: hand poses solved by the IK (in sync and rtc one per command, in qp_rtc one per
# row of every chunk that enters, executed or not), poses outside the tolerance, poses limited by the joint step cap
IK_COLUMNS = ("ik_solves", "ik_unconverged", "ik_capped")


class Evaluation:
    """Simulation and policy (or expert), and the run of one episode in one environment."""

    def __init__(self, env, stager, policy, battery: list, rules: outcome.Rules, randomizer=None):
        self.env, self.stager, self.battery, self.rules, self.randomizer = env, stager, battery, rules, randomizer
        self.robot, self.apples = env.scene["robot"], env.scene["apples"]
        self.joint_ids, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        self.hand = self.robot.find_bodies("link6")[0][0]
        self.limits = joints.limits(self.robot.data.soft_joint_pos_limits[0, self.joint_ids], joints.GRIPPER_OPEN_M)
        self.prompts = [""] * env.num_envs
        self.ik = [{} for _ in range(env.num_envs)]     # IK counts of the episode in each environment
        self.home = torch.tensor(joints.HOME, device=env.device)                             # (8,)
        self.settle = torch.tensor(staging.SETTLE_COMMAND, device=env.device)               # (8,)
        self.obs, _ = env.reset()
        self.before = self.obs      # observation of the previous tick,
        self.fresh = set()          # and the environments whose arm has just started and has no previous tick
        self.play = None if policy is None else self.player(policy)
        if self.play is None:       # expert driver: what it reads (basket, wrist segmentation) and what it did
            self.delivered = torch.zeros(env.num_envs, self.apples.num_objects, dtype=torch.bool, device=env.device)
            self.last, self.given_up, self.verdicts = {}, {}, {}        # per environment
            self.look()

    def player(self, policy):
        """Set up how the policy chunks reach the arms and what the policy is fed."""
        hz = 1 / self.env.step_dt       # control ticks per second, the unit of the QP speed limit and of the delays
        if args.mode == "sync":
            play = Sync(policy, self.env.num_envs, args.chunk_steps or policy.info["n_action_steps"])
        else:
            settings = Settings(args.horizon, hz, args.guidance, QP() if args.mode == "qp_rtc" else None)
            to_joints = self.chunk_to_joints if args.mode == "qp_rtc" and args.actions != "joint" else None
            play = Realtime(policy, self.env.num_envs, settings, self.arm_joints, to_joints)
        self.commands = "joint" if args.mode == "qp_rtc" else args.actions      # QP-RTC turns hand poses into joints itself
        self.delays = DELAYS        # checked before Isaac started, except for the rate
        assert self.delays is None or self.delays.hz in (None, hz), \
            f"--delays {args.delays} counts ticks of {self.delays.hz} Hz, the arm is commanded at {hz} Hz"
        self.state_width, self.history = policy.info["inputs"]["observation.state"][0], policy.info["history"]
        assert self.history in (1, 2), f"the checkpoint takes {self.history} frames: one or two are supported"
        self.cameras = policy_io.camera_keys([key for key in policy.info["inputs"] if "images" in key], ["ego", "front"])
        return play

    def observe(self, ids: list[int]) -> dict:
        """Policy input for these environments. A policy with two frames also gets the previous tick, on a second
        axis; an arm that has just started gets the current frame twice."""
        now = self.batch(self.obs, ids)
        if self.history == 1:
            return now
        past = self.batch(self.before, ids)
        started = [row for row, env_id in enumerate(ids) if env_id in self.fresh]
        self.fresh -= set(ids)
        for key in now.keys() - {"task"}:
            past[key][started] = now[key][started]
            now[key] = torch.stack([past[key], now[key]], dim=1)
        return now

    def batch(self, obs: dict, ids: list[int]) -> dict:
        """Policy batch for these environments, from one simulator observation."""
        sim = obs["joints"][ids]                                                            # (E, 8)
        tau = policy_io.gripper_tau(obs["apples"]["finger_force"][ids])
        state = (policy_io.joint_state(sim, tau, *self.limits) if args.actions == "joint" else
                 policy_io.ee_state(sim, tau, *self.limits, rotation=args.actions))
        assert state.shape[-1] == self.state_width, \
            f"--actions {args.actions} gives a state of {state.shape[-1]} numbers, the checkpoint takes {self.state_width}"
        frames = {key: obs["cameras"][camera][ids] for key, camera in self.cameras.items()}
        return policy_io.observation(state, frames, [self.prompts[env_id] for env_id in ids])

    def step(self, wanted: dict):
        """One control step: the policy moves the arms whose episode requested it, the other busy arms follow their
        episode (a joint command or an expert step), and the arms without an episode get the settle command
        (staging.SETTLE_COMMAND: arm folded, gripper closed), which moves a free arm to that pose."""
        actions = self.settle.repeat(self.env.num_envs, 1)                                  # (N, 8)
        ask = [env_id for env_id, want in wanted.items() if want is POLICY]
        for env_id, want in wanted.items():
            if isinstance(want, expert.Step):
                self.last[env_id], actions[env_id] = want, command(want, self.env.device)
            elif want is not POLICY:
                actions[env_id] = want
        if ask:
            chosen = self.play.act(ask, self.observe).to(self.env.device)                   # (E, 7) or (E, 10)
            if self.commands == "joint":
                actions[ask] = policy_io.joint_action_to_sim(chosen, *self.limits)
            else:
                actions[ask], infos = policy_io.ee_action_to_sim(chosen, self.obs["joints"][ask], *self.limits,
                                                                 rotation=self.commands)
                for env_id, info in zip(ask, infos):
                    self.solved(env_id, [info])
        self.before = self.obs
        self.obs, _ = self.env.step(actions)
        if self.play is None:
            self.delivered |= self.obs["apples"]["in_basket"]
            self.look()

    def look(self):
        """Prominence of each apple in every wrist image (N, K), for the expert."""
        wrist = (expert.FAST if args.fast else expert.DEFAULT).wrist      # the same expert config as `drive`
        boxes = vision.boxes(self.obs["cameras"]["ego_apples"], self.apples.num_objects, wrist)
        self.scores = vision.prominence(boxes).cpu()

    def arm_joints(self, ids: list[int]) -> torch.Tensor:
        """Normalized arm joints (E, 7)."""
        return joints.sim_to_leader(self.obs["joints"][ids], *self.limits).cpu()

    def chunk_to_joints(self, env_id: int, chunk: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        """qp_rtc: convert a chunk of hand poses of environment `env_id` to joint commands, counting the IK results."""
        commands, infos = policy_io.ee_chunk_to_joints(chunk, seed, rotation=args.actions)
        self.solved(env_id, infos)
        return commands

    def solved(self, env_id: int, infos: list):
        """Add the IK results of some hand poses to the counts of the episode in `env_id` (IK_COLUMNS)."""
        tally = self.ik[env_id]
        tally["ik_solves"] += len(infos)
        tally["ik_unconverged"] += sum(not info.converged for info in infos)
        tally["ik_capped"] += sum(info.capped for info in infos)

    def hand_position(self, env_id: int) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[env_id, self.hand]

    def names(self, env_id: int, mask: torch.Tensor) -> set[str]:
        """Names of the apples of environment `env_id` whose slots in `mask` (K,) are true."""
        slots = self.stager.names[env_id]
        return {slots[k] for k in mask.nonzero().flatten().tolist() if k < len(slots)}

    def episode(self, env_id: int, number: int, repeat: int):
        """Run scene `number` in environment `env_id`: yield the arm action of each control step (a joint command
        (8,), an expert step or POLICY) and, at the end, return (number, repeat, env_id, tracker, chunk records,
        randomization columns, IK counts)."""
        scene, ids = self.battery[number - 1], torch.tensor([env_id], device=self.env.device)
        self.stager.stage(ids, [scene])
        physics = {}
        if self.randomizer is not None:     # same draw for a scene and repeat across checkpoints: paired comparison
            episode = randomize.draw((args.seed, RANDOM, number, scene.seed, repeat), self.apples.num_objects,
                                     randomize.ranges(self.env.cfg.kind, evaluation=True))
            self.randomizer.apply(env_id, episode)
            physics = randomize.columns(episode, scene.world)
        self.prompts[env_id] = scene.prompt
        if self.play is not None:
            stream = delays.PAUSES if args.mode == "sync" else delays.CHUNKS
            drawn = self.delays and [self.delays.episode(args.seed, number - 1, scene.seed, repeat - 1, stream)]
            # noise fixed by scene and repeat across checkpoints: paired, and no two episodes start from the same noise
            self.play.begin([env_id], [seed_of(args.seed, NOISE, number, scene.seed, repeat)], drawn)
            self.fresh.add(env_id)
            self.ik[env_id] = {} if args.actions == "joint" else dict.fromkeys(IK_COLUMNS, 0)
        else:
            self.delivered[env_id] = False
            self.last[env_id], self.given_up[env_id], self.verdicts[env_id] = expert.Arm().step(), set(), []
        for _ in range(staging.SETTLE_STEPS):
            yield self.settle
        start = self.hand_position(env_id).clone()
        tracker = outcome.Tracker(list(scene.apples), list(scene.targets), self.rules, hz=1 / self.env.step_dt)
        drive, going_home = self.drive(env_id, scene), []       # going_home: remaining commands of the trip home
        while True:
            seen = self.obs["apples"]
            verdict = tracker.step(self.names(env_id, seen["detached"][env_id]) & set(scene.apples),
                                   self.names(env_id, seen["in_basket"][env_id]) & set(scene.apples),
                                   tau=policy_io.gripper_tau(seen["finger_force"][env_id]).item(),
                                   home_dist=(self.hand_position(env_id) - start).norm().item())
            if verdict == "reset":      # the arm is reset to home and restarts from what it sees there
                self.robot.write_joint_state_to_sim(self.home[None], torch.zeros_like(self.home[None]),
                                                    joint_ids=self.joint_ids, env_ids=ids)
                if self.play is not None:
                    self.play.reset([env_id])
                    self.fresh.add(env_id)
                drive = self.drive(env_id, scene)
                going_home = [self.home] * HOME_HOLD_STEPS + [self.settle] * (self.rules.reset_steps - HOME_HOLD_STEPS)
            elif verdict:
                # rtc and qp_rtc: control ticks the arm held its last command, waiting for a late chunk
                held = (None if args.mode == "sync" or self.play is None else
                        sum(chunk["starved"] for chunk in self.play.arms[env_id].chunks))
                return number, repeat, env_id, tracker, held, physics, self.ik[env_id]
            yield going_home.pop(0) if going_home else next(drive)

    def drive(self, env_id: int, scene):
        """Arm action of each step: POLICY; or the expert steps for the targets still on their stems except those it
        gave up on, then its last pose with the gripper open, until the tracker sends the arm home or ends the
        episode."""
        if self.play is not None:
            while True:
                yield POLICY
        view = RowView(self, env_id, scene)
        goal = min(self.rules.deliveries, len(view.targets))     # after a reset: only the missing deliveries
        cfg = dataclasses.replace(expert.FAST if args.fast else expert.DEFAULT,
                                  most=goal - len(view.in_basket() & view.targets))
        verdict = yield from expert.episode(view, view.targets - view.detached() - self.given_up[env_id], cfg)
        self.verdicts[env_id].append(verdict)
        if verdict != expert.KEPT and self.last[env_id].target:
            self.given_up[env_id].add(self.last[env_id].target)
        while True:
            yield self.last[env_id]._replace(gripper=expert.DEFAULT.open)


class Battery(NamedTuple):
    """A battery as loaded for this run."""
    scenes: list                # all scenes of the battery, numbered from 1 in `numbers`
    numbers: list[int]          # scenes evaluated by this run
    cfg: object                 # environment config
    stager: type
    env_of: dict | None         # environment holding the unit of each scene; None: any environment runs any scene
    labels: object              # (scene, target) -> columns describing the kind of target
    title: str                  # description in the first output line
    units: list[Path]           # row: folders of all units of the battery, hashed into the run settings


def chosen(numbers: list[int]) -> list[int]:
    """The entries of `numbers` within --only."""
    first, last = map(int, args.only.split("-")) if args.only else (1, max(numbers))
    return [number for number in numbers if first <= number <= last]


def hedge(battery_file: Path) -> Battery:
    """Load a battery of the hedge, hedge_v2 or the orchard: --num_envs environments, each takes the next scene."""
    battery = scenes.load(battery_file, args.seed)
    assert all(scene.setup for scene in battery), f"{battery_file} has scenes without a setup block: they cannot be staged"
    kinds = {scene.kind for scene in battery}
    assert len(kinds) == 1, f"{battery_file} mixes scenes of {sorted(kinds)}: one environment stages one kind"
    cfg = variants.ENVS[kinds.pop()]()
    cfg.scene.num_envs = args.num_envs or 1
    cfg.events.apples.params["scales"] = scenes.slot_scales(battery)
    if any(apple.fruit != "apple" for scene in battery for apple in scene.setup.apples):
        variants.with_lemons(cfg)
    numbers = chosen(list(range(1, len(battery) + 1)))
    # a scene of a mixed battery records the variety its instruction asks for (scripts/hedge_battery.py --mixed)
    labels = lambda scene, target: {"asked": scene.spec["asked"]} if "asked" in scene.spec else {}  # noqa: E731
    return Battery(battery, numbers, cfg, staging.Stager, None, labels, f"{len(numbers)} scenes", [])


def orchard_row(battery_file: Path) -> Battery:
    """Load one group of a row battery: the units used by the chosen scenes, one environment each."""
    groups, battery = rows.load(battery_file)
    group = groups[(args.group or 1) - 1]
    numbers = chosen([index + 1 for index in group.scenes])
    assert numbers, (f"--only {args.only} has none of the scenes of group {args.group or 1}: "
                     f"{', '.join(str(index + 1) for index in group.scenes)}")
    names = [unit.name for unit in group.units if unit.name in {battery[number - 1].unit for number in numbers}]
    units = [unit for unit in group.units if unit.name in names]
    cfg = row.RowEnvCfg()                   # evaluation stems, also for the expert
    if args.driver == "expert":             # the expert chooses its target from the wrist image
        variants.segment_wrist(cfg)
    cfg.place([str(Path(unit.usd).parent) for unit in units], sky=group.sky)
    plans = {(unit.name, apple.name): apple.plan for unit in units for apple in unit.apples}

    def labels(scene, target: str) -> dict:
        return {"unit": scene.unit, "tree": "new" if target in scene.unseen else "seen",
                "hand": "level" if plans[scene.unit, target].level else "tilted"}
    return Battery(battery, numbers, cfg, row.RowStager, {n: names.index(battery[n - 1].unit) for n in numbers},
                   labels, f"group {args.group or 1}/{len(groups)}: {len(numbers)} scenes",
                   [Path(unit.usd).parent for g in groups for unit in g.units])


def relit(scene, world: scenes.World):
    """The scene under another World: row scenes hold the World directly, other scenes in their setup."""
    if isinstance(scene, rows.Scene):
        return dataclasses.replace(scene, world=world)
    return dataclasses.replace(scene, setup=dataclasses.replace(scene.setup, world=world))


def sha256(path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def files_sha256(files: dict) -> str:
    """Single hash of the files {name: path}, over the content of each file under its name."""
    lines = "".join(f"{name} {sha256(path)}\n" for name, path in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def delays_file() -> Path | None:
    """Histogram file --delays draws from (the real arm's or a given one); None for no or constant delays."""
    return (None if args.delays is None or args.delays.isdigit() else
            delays.REAL if args.delays == "real" else Path(args.delays))


def same_run(settings: dict):
    """Write the settings of a new run; a resumed run must have the settings it started with. The battery and the
    checkpoint are compared by content (`scenes_sha256`, `weights_sha256`, `processors_sha256`), wherever they are
    read from: their paths are only recorded."""
    file = OUT / "run.json"
    settings = json.loads(json.dumps(settings))     # as read back from the file: tuples become lists
    if file.exists():
        began = json.loads(file.read_text())
        differ = sorted(key for key in settings.keys() | began.keys()
                        if key not in ("scenes", "checkpoint") and settings.get(key) != began.get(key))
        assert not differ, f"{OUT} holds a run with other settings ({', '.join(differ)}): give a new --out"
    file.write_text(json.dumps(settings, indent=2) + "\n")


def settings_of(run: Battery, policy, rules: outcome.Rules, num_envs: int | None) -> dict:
    """Settings a resumed run must keep: the code, the battery and the files it points to, the rules, and the
    checkpoint with everything it loads and how its chunks are played."""
    root = Path(__file__).parents[1]
    git = lambda *words: subprocess.run(["git", "-C", str(root), *words], capture_output=True).stdout
    code = git("describe", "--always", "--dirty").decode().strip()
    new = git("ls-files", "--others", "--exclude-standard", "--", "harvest/*.py", "scripts/*.py").decode().split()
    # uncommitted changes, including untracked modules: two dirty trees are the same code only if these match
    if code.endswith("-dirty") or new:
        changes = git("diff", "HEAD") + b"".join(name.encode() + (root / name).read_bytes() for name in new)
        code = code.removesuffix("-dirty") + "-dirty-" + hashlib.sha256(changes).hexdigest()[:8]
    common = {"scenes": str(BATTERY), "scenes_sha256": sha256(BATTERY), "seed": args.seed,
              "num_envs": num_envs, "rules": dataclasses.asdict(rules), "code": code or "unknown"}
    if run.units:       # the battery names unit folders: a unit rebuilt there makes another battery
        common["slots"] = rows.SLOTS
        common["units_sha256"] = files_sha256({f"{folder.name}/{file.relative_to(folder)}": file
                                               for folder in run.units for file in folder.rglob("*") if file.is_file()})
    if args.randomize:
        common["randomize"] = dataclasses.asdict(randomize.ranges(run.cfg.kind, evaluation=True))
    if policy is None:
        return {"driver": "expert", **common} | ({"expert": dataclasses.asdict(expert.FAST)} if args.fast else {})
    checkpoint, histogram = Path(args.checkpoint).resolve(), delays_file()
    played = ({"chunk_steps": args.chunk_steps or policy.info["n_action_steps"]} if args.mode == "sync" else
              {"horizon": args.horizon, "guidance": args.guidance})
    return {"checkpoint": str(checkpoint), "weights_sha256": sha256(checkpoint / "model.safetensors"),
            # everything the worker loads besides the weights: config, processors with their statistics, tokenizer
            "processors_sha256": files_sha256({str(file.relative_to(checkpoint)): file for file in checkpoint.rglob("*")
                                               if file.is_file() and file.name != "model.safetensors"}),
            **common, "actions": args.actions, "mode": args.mode, "delays": args.delays,
            "delays_sha256": histogram and sha256(histogram), **played,
            "noise_sha256": args.noise_file and sha256(args.noise_file), "lerobot": policy.info["lerobot"]}


def checkpoint_name(checkpoint: str) -> str:
    """<run>/<step> of a pretrained_model folder, also for the lerobot-train layout."""
    return "/".join([part for part in Path(checkpoint).resolve().parts[:-1] if part != "checkpoints"][-2:])


def totals(results: Path, targets: Path):
    """Print the totals of every episode in --out, across all groups, parts of the battery and repeats, and write
    them to <out>/summary.txt below the run's settings and a line per episode."""
    episodes, offered = report.read_rows(results), report.read_rows(targets) if targets.exists() else []
    lines = [f"totals of the {len(episodes)} episodes in {OUT}", report.closing_line(report.summary(episodes))]
    # after the rate it qualifies; only for a battery built by row_battery --from on collection units
    if line := report.seen_line(sum(row.get("tree") == "seen" for row in offered), len(offered)):
        lines.append(line)
    lines += report.strata(offered, ("tree", "hand", "asked"))
    if episodes and IK_COLUMNS[0] in episodes[0]:      # hand-pose policy: how often the IK fell short
        solves, unconverged, capped = (sum(int(row[key]) for row in episodes) for key in IK_COLUMNS)
        lines.append(f"IK: {unconverged} of {solves} hand poses not reached within tolerance, "
                     f"{capped} limited by the joint step cap")
    for line in lines:
        say(line)
    began = json.loads((OUT / "run.json").read_text())
    who = checkpoint_name(began["checkpoint"]) if "checkpoint" in began else "expert"
    head = [f"{who}   {began.get('mode', 'expert')}   {Path(began['scenes']).name}", ""]
    rows = [report.episode_line(count, row) for count, row in enumerate(episodes, 1)]
    (OUT / "summary.txt").write_text("\n".join(head + rows + [""] + lines) + "\n")
    say(f"details in {OUT}")


def main():
    assert ACTIONS == ("joint", *policy_io.ROTATIONS), f"ACTIONS must be joint and {', '.join(policy_io.ROTATIONS)}"
    run = (orchard_row if "groups" in json.loads(BATTERY.read_text()) else hedge)(BATTERY)
    rules, results, targets = outcome.Rules(episode_s=args.episode_s), OUT / "episodes.csv", OUT / "targets.csv"
    assert args.slots is None or run.units, "--slots: only for orchard row batteries"
    done = report.read_rows(results) if results.exists() else []
    finished = {(row["scene_index"], row["repeat"]) for row in done}
    left = [(number, repeat) for repeat in range(1, args.repeats + 1) for number in run.numbers
            if (number, repeat) not in finished]

    run.cfg.sim.device = args.device
    if args.randomize:
        randomizer.enable(run.cfg)
    env = ManagerBasedEnv(run.cfg)
    policy = None if args.driver == "expert" else Policy(
        Path(args.checkpoint).resolve(), args.policy_python, args.device, noise_file=args.noise_file,
        **({} if args.mode == "sync" else {"rtc_horizon": args.horizon, "chunk_size": RTC_CHUNK}))
    evaluation = Evaluation(env, run.stager(env), policy, run.scenes, rules,
                            randomizer.Randomizer(env) if args.randomize else None)
    # num_envs is a hedge setting (batching can change a policy's outputs slightly); a row group has its own units.
    # Checked before writing to --out, also for a complete run: its totals belong to these settings or to none
    same_run(settings_of(run, policy, rules, env.num_envs if run.env_of is None else None))
    if targets.exists():        # an episode interrupted after writing its targets runs again: no duplicate rows
        report.keep_rows(targets, lambda row: (row["scene_index"], row["repeat"]) in finished)
    if not left:        # complete run: no episode runs; the policy and Isaac close, then the totals are printed
        say(f"nothing left to run: the {len(run.numbers) * args.repeats} selected episodes are already in {results}")
    name = "expert" if policy is None else checkpoint_name(args.checkpoint)

    say(f"eval  {name}   {args.mode}{f' with delays {args.delays}' if args.delays else ''}   "
        f"{run.title} x {args.repeats}   {env.num_envs} envs" + (f"   continuing after {len(done)} episodes" if done else ""))
    worlds = {}         # scenes with the same sun, dome and backdrop run together: all environments share them
    for number, repeat in left:
        worlds.setdefault(run.scenes[number - 1].world, []).append((number, repeat))
    # the light draw is keyed by the index of the World in the whole battery, so --only and --group do not change it
    order = list(dict.fromkeys(scene.world for scene in run.scenes))
    count = len(done)
    with torch.inference_mode():
        for world, group in worlds.items():
            if args.randomize:
                world = randomize.light(world, (args.seed, LIGHT, order.index(world)),
                                        randomize.ranges(run.cfg.kind, evaluation=True))
                for number, _ in group:
                    run.scenes[number - 1] = relit(run.scenes[number - 1], world)
            evaluation.stager.set_world(world)
            starts = [functools.partial(evaluation.episode, number=number, repeat=repeat) for number, repeat in group]
            ended = (rollout.run(starts, env.num_envs, evaluation.step, app.is_running) if run.env_of is None
                     else rollout.pinned([[start for start, (number, _) in zip(starts, group)
                                           if run.env_of[number] == env_id] for env_id in range(env.num_envs)],
                                         evaluation.step, app.is_running))
            for number, repeat, env_id, tracker, held, physics, ik in ended:
                count += 1
                scene = run.scenes[number - 1]
                verdict = {} if policy is not None else {"expert": " ".join(evaluation.verdicts[env_id])}
                row = {"episode_num": count, "scene_index": number, "repeat": repeat, "checkpoint": name,
                       **tracker.row(), "goal": tracker.goal, **verdict, **physics, **ik,
                       **({} if held is None else {"held_ticks": held})}
                detached = {event["apple"] for event in tracker.detaches}
                for target in scene.targets:
                    report.append_row(targets, {"scene_index": number, "repeat": repeat, "apple": target,
                                                **run.labels(scene, target), "detached": target in detached,
                                                "delivered": target in tracker.basket})
                report.append_row(results, row)         # last: this row marks the episode as done, also for a resume
                say(report.episode_line(count, row))
    if policy is not None:
        policy.close()
    env.close()
    totals(results, targets)


if __name__ == "__main__":
    screen.run(main, app, say, OUT / "eval.log")
