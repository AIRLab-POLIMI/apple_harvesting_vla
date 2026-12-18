"""Takeover rules for DAgger (`scripts/dagger.py`): when the scripted expert takes the arm from a policy. No Isaac.

One `Gate` monitors one arm while the policy drives it. Call `step` once per control step, before acting; it returns
None (the policy continues) or the reason for the takeover:
    missed_grasp   away from home, the fingers closed on nothing for `miss_s`;
    stall          away from home, no target left its stem or entered the basket for `stall_s`;
    idle_home      the hand at home for `idle_s` with targets still on their stems.
The thresholds are set beyond the normal behaviour of a policy on the hedge and of the collection expert: see `Rules`.
"""
from dataclasses import dataclass

from harvest.outcome import Rules as Outcome

CAUSES = ("missed_grasp", "stall", "idle_home")


@dataclass(frozen=True)
class Rules:
    # a held apple keeps the fingers wider apart than this (gripper.pos); closed on nothing they read 0.0
    empty_fingers: float = 6.0
    empty_tau: float = Outcome.release_tau      # tau at or below this: the gripper holds nothing
    miss_s: float = 1.0
    # longer than the gap between two successive target events (detachment, entry into the basket) of the scripted
    # expert in collection episodes that deliver every target without a reset
    stall_s: float = 22.0
    # longer than the hand rests at home between two trips, or before the first
    idle_s: float = 4.0
    home_enter_m: float = Outcome.home_enter_m  # the hand is back home within this distance of its start,
    home_exit_m: float = Outcome.home_exit_m    # and has left home beyond this
    causes: tuple[str, ...] = CAUSES            # active rules; only idle_home in the orchard row


ROW = Rules(causes=("idle_home",))      # row plans start from home: elsewhere the expert has no checked path


class Gate:
    def __init__(self, rules: Rules, hz: float):
        self.rules, self.hz = rules, hz
        self.away = False
        self.empty = self.still = self.home = 0     # consecutive steps: closed on nothing, no progress, at home

    def step(self, fingers: float, tau: float, home_dist: float, progress: bool, targets_left: bool) -> str | None:
        """`fingers` is gripper.pos (0 closed, 100 open), `home_dist` the hand distance (m) from its start position,
        `progress` whether a target left its stem or entered the basket since the last step."""
        r = self.rules
        self.away = home_dist > r.home_exit_m if not self.away else home_dist >= r.home_enter_m
        self.empty = self.empty + 1 if self.away and fingers < r.empty_fingers and tau <= r.empty_tau else 0
        self.still = 0 if progress or not self.away else self.still + 1
        self.home = self.home + 1 if not self.away and targets_left else 0
        for cause, steps, limit in (("missed_grasp", self.empty, r.miss_s), ("stall", self.still, r.stall_s),
                                    ("idle_home", self.home, r.idle_s)):
            if cause in r.causes and steps / self.hz >= limit:
                return cause
        return None
