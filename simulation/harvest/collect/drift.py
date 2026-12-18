"""Slow drift added to the commands the arm executes during collection, while the dataset records the expert's clean
commands (DART: Laskey et al. 2017). The states then wander around the expert's path as a teleoperator's do, each
labelled with the command that brings it back. Enabled by `scripts/collect.py --drift`.

The drift of each arm joint is an Ornstein-Uhlenbeck process with std `drift_sigma_deg` and time constant
`drift_tau_s` (`harvest.randomize.Ranges`), multiplied by a weight. The weight fades to zero over the last
`drift_fade_m` of fingertip travel before the skin of the approached apple, the release point over the basket, and
home, so the expert closes, releases and ends where intended; it ramps back up over no less than `drift_rise_s`.
"""
import numpy as np

from harvest.collect import expert, grasp, motion
from harvest.randomize import Ranges

HOME_TIP = motion.pose(expert.HOME)[0]


class Drift:
    """Drift of the arm in every environment, advanced one control step at a time."""

    def __init__(self, num_envs: int, dt: float, ranges: Ranges):
        self.keep = np.exp(-dt / ranges.drift_tau_s)                        # fraction of the drift kept after one step
        self.kick = np.radians(ranges.drift_sigma_deg) * np.sqrt(1 - self.keep**2)
        self.fade_m, self.rise = ranges.drift_fade_m, dt / ranges.drift_rise_s
        self.x, self.w = np.zeros((num_envs, 6)), np.zeros(num_envs)       # process state (rad) and its weight
        self.square, self.steps = np.zeros((num_envs, 6)), np.zeros(num_envs)  # sums of squared offsets, steps
        self.rngs = [None] * num_envs

    def begin(self, env_id: int, key: tuple):
        """Start episode `key` in this environment, with zero drift."""
        self.rngs[env_id] = np.random.default_rng(np.random.SeedSequence(key))
        self.x[env_id], self.w[env_id], self.square[env_id], self.steps[env_id] = 0.0, 0.0, 0.0, 0

    def step(self, env_id: int, distance_m: float) -> np.ndarray:
        """Offset (6,) rad of this step's command, with the fingertips `distance_m` from the nearest fade point."""
        self.x[env_id] = self.keep * self.x[env_id] + self.kick * self.rngs[env_id].standard_normal(6)
        self.w[env_id] = min(distance_m / self.fade_m, 1.0, self.w[env_id] + self.rise)
        offset = self.w[env_id] * self.x[env_id]
        self.square[env_id] += offset**2
        self.steps[env_id] += 1
        return offset

    def rms_deg(self, env_id: int) -> np.ndarray:
        """RMS (6,) of the offsets applied in the episode, degrees."""
        return np.degrees(np.sqrt(self.square[env_id] / max(self.steps[env_id], 1)))


def distance(view, step: expert.Step, pick: grasp.Pick) -> float:
    """Distance from the fingertips commanded by `step` to the nearest point where the drift must have faded: the
    skin of the approached apple (zero once that apple has left its stem, since it is in the hand), the release point
    over the basket, and home."""
    tip = motion.pose(step.arm)[0]
    release = grasp.basket(view.basket_top, pick).release
    near = [np.linalg.norm(tip - HOME_TIP), np.linalg.norm(tip - release)]
    tree = view.tree()
    if step.target in tree:
        root, radius = tree[step.target]
        near.append(max(0.0, np.linalg.norm(tip - (root + radius * grasp.UP)) - radius))
    elif step.target:
        near.append(0.0)
    return float(min(near))
