"""DAgger in simulation: a policy drives every arm, and when it fails the scripted expert takes over from the current
arm position (`expert.recover`), puts an apple in the basket and hands the arm back at home. Without a policy the
clumsy expert drives (`clumsy`): it fails on purpose so that the expert takes over, and the expert takes over even
with no apple left on the tree, to bring the arm home. In the orchard row the clumsy expert only misses along the
plan lines (`clumsy.ROW`), and the expert returns home along the path the arm took before picking again.

Each segment of an episode (a policy segment or a correction) is saved as a separate dataset episode, with LeRobot's
`intervention` column False or True throughout: the policy's errors before a correction are never in the same
episode as the correction, so training on the corrections alone only selects their episodes. Clumsy expert segments
are never recorded: that dataset holds only the corrections. A failed correction is discarded and ends its episode.
`takeover.Gate` decides when the expert takes over.
"""
import itertools

import numpy as np

from harvest import joints, outcome, policy_io, randomize, scenes, takeover
from harvest.collect import clumsy, expert, motion
from harvest.collect.collection import Collection, Lead
from harvest.collect.view import RowView
from harvest.policy import Sync
from harvest.seeds import AIM, seed_of

POLICY = "policy"           # yielded when the policy should move the arm; also the kind of policy segments
CLUMSY = "clumsy"           # kind of the clumsy expert segments


def holding(view) -> bool:
    """Whether the arm grips a detached apple at its fingertips, which `expert.recover` then takes to the basket."""
    return expert.holds(view, motion.pose(view.joints())[0])


def moved(tracker) -> int:
    """Number of times a target apple of the tracker's scene has left its stem or entered the basket."""
    detached = sum(event["is_target"] for event in tracker.detaches)
    return detached + sum(apple in tracker.targets for apple in tracker.basket)


class Dagger(Collection):
    def __init__(self, env, dataset, python: str, stager, view, seed: int, policy, gate: takeover.Rules,
                 rules: outcome.Rules, randomizer=None, snap_s: float | None = None,
                 ranges: randomize.Ranges = randomize.RANGES):
        """As a Collection, with the driving `policy` (None: the clumsy expert), the takeover rules `gate`, and the
        episode end `rules` (their stalls never send the arm home: the gate's stall takeover comes first). With
        `snap_s`, each segment stores a frame of both cameras every `snap_s` seconds under "shots": all of them for a
        correction, the last two for a driver segment."""
        super().__init__(env, dataset, python, stager, view, seed, randomizer, flags=("intervention",), ranges=ranges)
        self.snap_s, self.play, self.kind = snap_s, None, CLUMSY
        if policy is not None:
            info = policy.info
            assert info["history"] == 1 and info["inputs"]["observation.state"][0] == 8, \
                "DAgger plays joint policies that look at one frame"
            self.play, self.kind = Sync(policy, env.num_envs, info["n_action_steps"]), POLICY
            self.cameras = policy_io.camera_keys([key for key in info["inputs"] if "images" in key], ["ego", "front"])
        self.gate, self.rules = gate, rules
        self.row = issubclass(view, RowView)
        self.hand = self.robot.find_bodies("link6")[0][0]
        self.steps = [0] * env.num_envs     # control steps each environment has taken
        self.saved = [0] * env.num_envs     # episodes in the dataset shard of each environment
        self.results = {}                   # env_id -> (tracker, end reason, segments, picks) of the last episode
        self.ongoing = [[] for _ in range(env.num_envs)]   # closed segments of the current episode

    def step(self, wanted: dict):
        """One control step; the arms driven by the policy execute its actions, recorded as policy frames."""
        ask = [env_id for env_id, want in wanted.items() if want is POLICY]
        if ask:
            chosen = self.play.act(ask, self.observe)                                       # (E, 7)
            wanted = wanted | {env_id: Lead(action, record=True) for env_id, action in zip(ask, chosen)}
        for env_id in wanted:
            self.steps[env_id] += 1
        super().step(wanted)

    def observe(self, ids: list[int]) -> dict:
        """Policy input batch for these environments."""
        tau = policy_io.gripper_tau(self.obs["apples"]["finger_force"][ids])
        state = policy_io.joint_state(self.obs["joints"][ids], tau, *self.limits)
        frames = {key: self.obs["cameras"][camera][ids] for key, camera in self.cameras.items()}
        return policy_io.observation(state, frames, [self.views[env_id].scene.prompt for env_id in ids])

    def last_step(self, env_id: int) -> expert.Step:
        """Last command of an arm as an expert `Step`: the starting point of a correction."""
        last = self.last[env_id].cpu()
        return expert.Step(last[:6], float(last[6] / joints.GRIPPER_OPEN_M * 100), True, None)

    def lead(self, view, aim: np.random.Generator, first: bool, picks: list, trail: list):
        """Driver of the arm from its current position until the expert takes over: the policy, queried at every
        step, or the clumsy expert, with its draws from `aim`, its picks appended to `picks` and its commands to
        `trail`."""
        if self.play is None:
            return clumsy.drive(view, view.targets, self.last_step(view.env_id), aim, picks, trail,
                                clumsy.ROW if self.row else clumsy.MISS)
        if first:
            self.play.begin([view.env_id], [scenes.inference_seed(view.scene.seed, 0)])
        else:
            self.play.reset([view.env_id])
        return itertools.repeat(POLICY)

    def snap(self, env_id: int, segment: dict, hz: float):
        """Every `snap_s` seconds, store a half-size frame of both cameras and its time since the segment start."""
        since = self.steps[env_id] - segment["from"]
        if self.snap_s and since % round(self.snap_s * hz) == 0:
            shot = [self.obs["cameras"][camera][env_id, ::2, ::2].cpu().numpy() for camera in ("ego", "front")]
            shots = segment.setdefault("shots", []) + [(since / hz, *shot)]
            segment["shots"] = shots if segment["kind"] == "correction" else shots[-2:]

    def close_segment(self, env_id: int, segment: dict, keep: bool) -> dict:
        """End the current segment: it is saved to the dataset if `keep` and it has frames (one per control step)."""
        segment["frames"] = self.steps[env_id] - segment.pop("from")
        segment["kept"] = keep and segment["frames"] > 0
        segment["shard_episode"] = self.saved[env_id] if segment["kept"] else ""
        self.saved[env_id] += segment["kept"]
        return segment

    def drive(self, view):
        """Run the driver under the gate; a correction takes over and hands the arm back to the driver when it
        succeeds. Returns KEPT if the segment still open is saved to the dataset (policy segments are, clumsy expert
        segments never are)."""
        env_id, scene, hz = view.env_id, view.scene, 1 / self.env.step_dt
        aim, picks, recent, trail = np.random.default_rng(seed_of(self.seed, AIM, scene.seed)), [], [], []
        # recent: clumsy expert picks in the current segment; trail: its commands since the current pick started
        lead = self.lead(view, aim, first=True, picks=recent, trail=trail)
        tracker = outcome.Tracker(list(scene.apples), list(scene.targets), self.rules, hz=hz)
        start = self.robot.data.body_link_pos_w[env_id, self.hand].clone()
        gate, correction, ended, segments = takeover.Gate(self.gate, hz), None, None, []
        self.ongoing[env_id] = segments
        segment = {"segment": 0, "kind": self.kind, "cause": "", "from": self.steps[env_id]}
        while True:
            home_dist = (self.robot.data.body_link_pos_w[env_id, self.hand] - start).norm().item()
            if ended is None:
                before = moved(tracker)
                ended = tracker.step(view.detached(), view.in_basket(), view.tau(), home_dist)
                progress = moved(tracker) > before
            if ended and correction is None:
                break
            # once the goal is in the basket no target is left: a takeover picks no further apple
            left = set(scene.targets) & set(view.tree()) if tracker.collected < tracker.goal else set()
            fingers = joints.sim_to_leader(self.obs["joints"][env_id], *self.limits)[6].item()
            cause = None if correction else gate.step(fingers, view.tau(), home_dist, progress, bool(left))
            if cause and (left or segment["kind"] == CLUMSY or holding(view)):
                segment["end"] = cause
                picks += [pick | {"segment": segment["segment"], "left": len(left)} for pick in recent]
                segments.append(self.close_segment(env_id, segment, keep=segment["kind"] == POLICY))
                if segments[-1]["kept"]:
                    self.recorder.save([env_id])
                retreat = cause != "idle_home"
                back = clumsy.way_back(trail) if self.row and retreat and self.play is None else None
                correction = expert.recover(view, left, self.last_step(env_id), retreat, back)
                segment = {"segment": len(segments), "kind": "correction", "cause": cause, "from": self.steps[env_id]}
            self.snap(env_id, segment, hz)
            if correction is None:
                yield next(lead)
                continue
            try:
                yield next(correction)
                continue
            except StopIteration as done:
                verdict = done.value
            segment["end"] = verdict
            segments.append(self.close_segment(env_id, segment, keep=verdict == expert.KEPT))
            (self.recorder.save if segments[-1]["kept"] else self.recorder.discard)([env_id])
            if verdict != expert.KEPT or ended:
                ended = ended or "correction_failed"
                segment = None
                break
            correction, gate = None, takeover.Gate(self.gate, hz)
            recent, trail = [], []
            lead = self.lead(view, aim, first=False, picks=recent, trail=trail)
            segment = {"segment": len(segments), "kind": self.kind, "cause": "", "from": self.steps[env_id]}
            yield next(lead)
        if segment is not None:
            segment["end"] = ended
            picks += [pick | {"segment": segment["segment"], "left": ""} for pick in recent]
            segments.append(self.close_segment(env_id, segment, keep=segment["kind"] == POLICY))
        self.results[env_id], self.ongoing[env_id] = (tracker, ended, segments, picks), []
        return expert.KEPT if segment is not None and segments[-1]["kept"] else "nothing_open"
