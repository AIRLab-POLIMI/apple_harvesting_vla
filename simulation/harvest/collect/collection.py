"""Drive arms in N environments and record them as one LeRobot dataset. Collection, teleoperation
(`scripts/teleop.py`) and DAgger (`scripts/dagger.py`) all use it.

At every control step the driver of each busy arm yields one of: a joint command (8,), not recorded; an expert `Step`
(`harvest.collect.expert`); or a `Lead`, a normalized command (7,) in the dataset and policy format, from a policy or
a leader arm. `Collection.step` converts them to joint targets and records the requested frames as they are before
the step, with the command as the action. A driver reads its environment through a `View`.

Scenes are drawn in rounds: one World per round, one scene per attempt, with the apple slot scales of each
environment fixed for the whole collection. `hedge` and `orchard_row` build the environment and the round drawing.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from harvest import joints, policy_io, randomize, record
from harvest.collect import drift, expert, mixed, sample, vision
from harvest.collect.view import command
from harvest.env import row, staging, variants
from harvest.env.cfg import IMAGE_HW
from harvest.robot import JOINTS
from harvest.row import scenes as rows
from harvest.seeds import DRIFT, EMPTY, LIGHT, RANDOM, SCALES, SCENES, WORLDS, seed_of


class Lead(NamedTuple):
    action: torch.Tensor        # (7,) normalized joint command
    record: bool                # whether this step is recorded in the dataset
    intervention: bool = False  # the dataset's `intervention` column, if present


class Collection:
    """Simulation and recorder, and how one episode runs in one of the environments."""

    def __init__(self, env, dataset, python: str, stager, view, seed: int, randomizer=None, drift=None, flags=(),
                 expert_cfg: expert.Expert = expert.DEFAULT, ranges: randomize.Ranges = randomize.RANGES):
        """Create a dataset in the folder `dataset`, written by `python` (the interpreter of the LeRobot environment),
        with the columns that `write` fills, `flags` included. `stager` stages a scene in an environment, and
        `view(collection, env_id, scene)` builds the view a driver reads (hedge or row). `seed` is the collection seed
        for the episode draws. With a `randomizer`, each episode draws its physics and cameras from `ranges`; with a
        `drift`, the arms moved by the expert execute drifting commands. `expert_cfg` holds the scripted expert
        parameters."""
        # target slot, and the `vision.boxes` row of each apple
        extras = {"target_idx": (1,), "apple_bbox_ego": (env.scene["apples"].num_objects * 5,)}
        columns = record.features({"ego": IMAGE_HW, "front": IMAGE_HW}, extras, flags)
        self.recorder = record.Recorder(dataset, python, columns, env.num_envs, fps=round(1 / env.step_dt))
        self.env, self.stager, self.view, self.seed = env, stager, view, seed
        self.randomizer, self.drift, self.expert_cfg, self.ranges = randomizer, drift, expert_cfg, ranges
        self.robot, self.apples = env.scene["robot"], env.scene["apples"]
        self.joint_ids, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        self.limits = joints.limits(self.robot.data.soft_joint_pos_limits[0, self.joint_ids], joints.GRIPPER_OPEN_M)
        self.settle = torch.tensor(staging.SETTLE_COMMAND, device=env.device)       # (8,)
        self.frames = [0] * env.num_envs        # frames recorded in the current episode of each environment
        self.views = [None] * env.num_envs      # driver view of the current episode of each environment
        self.last = self.settle.repeat(env.num_envs, 1)     # (N, 8) joint targets of the last step
        self.delivered = torch.zeros(env.num_envs, self.apples.num_objects, dtype=torch.bool, device=env.device)
        self.obs, _ = env.reset()
        self.look()

    def look(self):
        """Apples seen by the wrist camera in every environment: their boxes (N, K, 5) and their prominence."""
        self.boxes = vision.boxes(self.obs["cameras"]["ego_apples"], self.apples.num_objects, self.expert_cfg.wrist)
        self.scores = vision.prominence(self.boxes).cpu()

    def step(self, wanted: dict):
        """One control step: each busy arm executes its driver's command, and the requested frames are recorded as
        they are before the step, with the command as the action."""
        actions = self.settle.repeat(self.env.num_envs, 1)                                  # (N, 8)
        asked = {env_id: want for env_id, want in wanted.items() if isinstance(want, expert.Step)}
        led = {env_id: want for env_id, want in wanted.items() if isinstance(want, Lead)}
        for env_id, want in wanted.items():
            actions[env_id] = (command(want, self.env.device) if env_id in asked else
                               policy_io.joint_action_to_sim(want.action[None].to(self.env.device), *self.limits)[0]
                               if env_id in led else want)
        ids = [env_id for env_id, want in asked.items() if want.record]
        if ids:
            target = [[self.views[env_id].slot(asked[env_id].target) if asked[env_id].target else -1] for env_id in ids]
            self.write(ids, joints.sim_to_leader(actions[ids], *self.limits), target, [True] * len(ids))
        ids = [env_id for env_id, want in led.items() if want.record]
        if ids:
            self.write(ids, torch.stack([led[env_id].action.cpu() for env_id in ids]), [[-1]] * len(ids),
                       [led[env_id].intervention for env_id in ids])
        self.last = actions
        self.obs, _ = self.env.step(actions if self.drift is None else actions + self.drifted(asked))
        self.delivered |= self.obs["apples"]["in_basket"]       # an apple counts when it enters the basket
        self.look()

    def write(self, ids: list[int], action: torch.Tensor, target: list, intervention: list[bool]):
        """Record the current frames of these environments, with their actions (E, 7), the slot of each target apple
        (-1: unknown) and, if the dataset has the column, whether each frame is a correction."""
        sim = self.obs["joints"][ids]
        tau = policy_io.gripper_tau(self.obs["apples"]["finger_force"][ids])
        flags = {"intervention": torch.tensor(intervention)[:, None]} if "intervention" in self.recorder.columns else {}
        self.recorder.add(ids, [self.views[env_id].scene.prompt for env_id in ids], **{
            "observation.state": policy_io.joint_state(sim, tau, *self.limits), "action": action,
            "observation.images.ego": self.obs["cameras"]["ego"][ids],
            "observation.images.front": self.obs["cameras"]["front"][ids],
            "target_idx": torch.tensor(target, dtype=torch.float32), "apple_bbox_ego": self.boxes[ids].flatten(1),
            **flags})
        for env_id in ids:
            self.frames[env_id] += 1

    def drifted(self, asked: dict) -> torch.Tensor:
        """Drift (N, 8) of the arms moved by an expert, based on where each command takes the fingertips."""
        offsets = torch.zeros(self.env.num_envs, 8)
        for env_id, step in asked.items():
            away = drift.distance(self.views[env_id], step, self.expert_cfg.pick)
            offsets[env_id, :6] = torch.from_numpy(self.drift.step(env_id, away))
        return offsets.to(self.env.device)

    def episode(self, env_id: int, scene):
        """Run `scene` in environment `env_id`: yield the arm command for each control step, and return the
        environment id, the driver view, the verdict, the number of recorded frames and the drawn values. The episode
        is saved to the dataset if the verdict is KEPT."""
        self.stager.stage(torch.tensor([env_id], device=self.env.device), [scene])
        physics = {}
        if self.randomizer is not None:
            episode = randomize.draw((self.seed, RANDOM, scene.seed), self.apples.num_objects, self.ranges)
            self.randomizer.apply(env_id, episode)
            physics = randomize.columns(episode, scene.world)
        if self.drift is not None:
            self.drift.begin(env_id, (self.seed, DRIFT, scene.seed))
        self.frames[env_id], self.delivered[env_id] = 0, False
        for _ in range(staging.SETTLE_STEPS):
            yield self.settle
        view = self.views[env_id] = self.view(self, env_id, scene)
        verdict = yield from self.drive(view)
        (self.recorder.save if verdict == expert.KEPT else self.recorder.discard)([env_id])
        if self.drift is not None:
            rms = self.drift.rms_deg(env_id)
            physics |= {"drift_arm_deg": round(float(np.sqrt(np.mean(rms[[0, 1, 2, 4]] ** 2))), 3),
                        "drift_wrist_deg": round(float(np.sqrt(np.mean(rms[[3, 5]] ** 2))), 3)}
        return env_id, view, verdict, self.frames[env_id], physics

    def drive(self, view):
        """Move the arm once the scene has settled and return the verdict; here the scripted expert drives."""
        return (yield from expert.episode(view, view.targets, self.expert_cfg,
                                          idle_steps=round(view.idle_s / self.env.step_dt)))


def hedge(kind: str, seed: int, num_envs: int, ranges: randomize.Ranges | None = None,
          apples: str | None = None, empty: float = 0.0, fruits: bool = False) -> tuple:
    """Hedge environment config for the collection, the apple slot scales of each environment, and
    `draw(round_, attempts)`, which returns the World of a round (with its lights drawn around it from `ranges` if
    given, --randomize) and its scenes, one per environment. `apples` is the apple count range of a random scene, as
    "fewest-most"; if not given, the one of `sample.Draws`. A fraction `empty` of the scenes has no apple
    (`sample.emptied`). With `fruits` (hedge_v1 only) the scenes hold red apples, green apples and lemons, and the
    instruction names the variety to pick (`mixed`)."""
    cfg, draws = variants.COLLECT[kind](), sample.counted(sample.DRAWS[kind], apples)
    scales = [sample.slot_scales(seed_of(seed, SCALES, env_id), draws) for env_id in range(num_envs)]
    cfg.scene.num_envs, cfg.events.apples.params["scales"] = num_envs, scales
    if fruits:
        assert kind == "hedge_v1", f"mixed fruits are drawn on hedge_v1's apples, not on {kind}'s"
        variants.with_lemons(cfg)

    def draw(round_: int, attempts: int):
        world = sample.world(seed_of(seed, WORLDS, round_), draws)
        world = world if ranges is None else randomize.light(world, (seed, LIGHT, round_), ranges)
        drawn = [mixed.scene(seed, attempts + env_id, scales[env_id], world, draws) if fruits else
                 sample.scene(seed_of(seed, SCENES, attempts + env_id), scales[env_id], world, draws)
                 for env_id in range(num_envs)]
        return world, [vacant(scene) for scene in drawn] if empty else drawn

    def vacant(scene):
        """The scene, or, with probability `empty`, the same scene with no apple."""
        rng = np.random.default_rng(seed_of(seed, EMPTY, scene.seed))
        return sample.emptied(scene, rng, draws) if rng.random() < empty else scene
    return cfg, scales, draw


def orchard_row(folder: str, seed: int, ranges: randomize.Ranges | None = None, part: tuple[int, int] | None = None
                ) -> tuple:
    """Row environment config for the collection, with one environment per unit of `folder` that has a plan for some
    apple, or per unit in `part` of them (first, last, counted from 1); the units; the names of the units without a
    plan; and `draw` as in `hedge`."""
    units = [rows.load_unit(path) for path in sorted(str(path) for path in Path(folder).glob("unit_*"))]
    tested = [unit.name for unit in units if unit.split == "evaluation"]
    assert not tested, f"{folder}: {', '.join(tested)} use the evaluation trees, which must not appear in any dataset"
    without = [unit.name for unit in units if not rows.planned(unit)]
    units = [unit for unit in units if rows.planned(unit)]
    if part is not None:
        assert 1 <= part[0] <= part[1] <= len(units), \
            f"units {part[0]}-{part[1]}: {folder} has {len(units)} units with a plan, counted from 1"
        units = units[part[0] - 1:part[1]]
    assert units, f"{folder} has no unit with an apple to pick"
    cfg = row.RowCollectEnvCfg()
    cfg.place([str(Path(folder) / unit.name) for unit in units], sky=units[0].scene)

    def draw(round_: int, attempts: int):
        world = rows.world(seed_of(seed, WORLDS, round_), cfg.sun_rotation, skies=rows.skies(units))
        world = world if ranges is None else randomize.light(world, (seed, LIGHT, round_), ranges)
        return world, [rows.picking(unit, world, seed_of(seed, SCENES, attempts + env_id))
                       for env_id, unit in enumerate(units)]
    return cfg, units, without, draw
