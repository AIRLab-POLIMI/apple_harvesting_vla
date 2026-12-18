"""Episode end and outcome: every number of an evaluation is computed here.

One `Tracker` follows one environment through one episode. Call `step` once per control step, before acting, with
the current simulator state. It returns None (continue), "reset" (send the arm home) or the reason the episode ended.
All times are in simulation seconds (steps / hz), so they do not depend on the speed of the machine.

The goal of an episode is `Rules.deliveries` targets in the basket, or all its targets if there are fewer. On a scene
with more targets, `all_collected`, `time_to_all_collected_s` and the end reason `all_in_bucket` mean that the goal
was reached: the names are kept for compatibility with recorded result files.
"""
from dataclasses import dataclass

TRIPS_APART_S = 2.0     # trips away from home closer than this are one pick attempt, as in the paper's evaluation


@dataclass(frozen=True)
class Rules:
    episode_s: float = 400.0        # maximum episode duration
    deliveries: int = 5             # episode goal: this many targets in the basket, or all targets if there are fewer
    end_grace_s: float = 10.0       # once nothing is left to do, wait this long: a late apple may still roll in
    stall_s: float = 30.0           # no target detached for this long: the arm is stuck
    stall_limit: int = 2            # consecutive stalls that end the episode
    attempt_limit: int = 4          # total stalls that end the episode
    release_tau: float = 0.5        # gripper.tau at or below this: the gripper holds nothing
    release_hold_s: float = 5.0     # a stuck arm holding something goes home once the gripper has been empty this long
    reset_steps: int = 30           # control steps not judged after the arm is sent home: the evaluation moves it there
                                    # immediately, holds it and lets it settle
    home_enter_m: float = 0.05      # the hand is back home within this distance of its start,
    home_exit_m: float = 0.15       # and has left home beyond this one


class Tracker:
    def __init__(self, apples: list[str], targets: list[str], rules: Rules, hz: float):
        assert targets and set(targets) <= set(apples), f"targets {targets} must be some of the apples {apples}"
        # a name given twice would count one apple twice: two deliveries, or two detaches
        assert len(set(apples)) == len(apples) and len(set(targets)) == len(targets), \
            f"apples {apples} and targets {targets} must name each apple once"
        self.apples, self.targets, self.rules, self.hz = list(apples), list(targets), rules, hz
        self.goal = min(rules.deliveries, len(self.targets))
        self.steps = 0
        self.end_reason = None
        self.detaches = []              # {"apple", "time_s", "is_target"}, in order
        self.basket = {}                # apple -> time it entered the basket; an apple that entered stays counted
        self.resets = []                # times the arm was sent home
        self.reset_causes = []          # and the causes, see `_stuck`: "empty" or "holding"
        self.trips = []                 # hand excursions away from home
        self.success_s = None           # time the last target of the goal entered the basket
        self._progress = 0              # step of the last progress: a target detaching, a stall, a reset
        self._stalls_in_a_row = self._stalls = 0
        self._reset_wanted = False      # the arm is stuck but holds something: it goes home after the gripper releases
        self._empty_since = None        # step from which the gripper has been empty while a reset is pending
        self._homing = 0                # steps left before the arm is back home
        self._done_since = None         # step from which nothing has been left to do
        self._away = None               # current trip: [time the hand left home, farthest distance reached]

    @property
    def t(self) -> float:
        return self.steps / self.hz

    @property
    def collected(self) -> int:
        return sum(apple in self.basket for apple in self.targets)

    def step(self, detached: set[str], in_basket: set[str], tau: float, home_dist: float = 0.0) -> str | None:
        """Advance one control step. `detached` and `in_basket` name apples, `home_dist` is metres from the start pose."""
        assert self.end_reason is None, f"the episode already ended: {self.end_reason}"
        if self._homing:                # nothing is judged while the arm goes home
            self._homing -= 1
            self.steps += 1
            return None
        self._see_hand(home_dist)
        self._see_apples(detached, in_basket)
        success = self.success_s is not None
        if self.t >= self.rules.episode_s:
            return self._end("all_in_bucket" if success else "timeout")
        # Nothing left to do: the goal is in the basket, or every target is off its stem and the gripper is empty.
        # After a success tau is ignored, so the gripper brushing the basket cannot restart the wait.
        done = success or (set(self.targets) <= set(detached) and tau <= self.rules.release_tau)
        if self._waited_enough(done):
            return self._end("all_in_bucket" if success else "fallen")
        stuck = None if done else self._stuck(tau)
        if stuck == "stall_limit":
            return self._end(stuck)
        if stuck:
            self.resets.append(round(self.t, 2))
            self.reset_causes.append(stuck)
            self._progress, self._reset_wanted, self._homing = self.steps, False, self.rules.reset_steps - 1
        self.steps += 1
        return "reset" if stuck else None

    def _see_apples(self, detached, in_basket):
        now, known = round(self.t, 2), {event["apple"] for event in self.detaches}
        new = [apple for apple in self.apples if apple in detached and apple not in known]
        self.detaches += [{"apple": apple, "time_s": now, "is_target": apple in self.targets} for apple in new]
        if set(new) & set(self.targets):            # progress: the arm is not stuck
            self._progress, self._stalls_in_a_row, self._reset_wanted = self.steps, 0, False
        for apple in sorted(set(in_basket) & set(detached) - set(self.basket)):     # an attached apple does not count
            self.basket[apple] = now
        if self.success_s is None and self.collected >= self.goal:
            self.success_s = now

    def _waited_enough(self, done: bool) -> bool:
        """Whether nothing has been left to do for `end_grace_s`."""
        if not done:
            self._done_since = None
            return False
        if self._done_since is None:
            self._done_since = self.steps
        return (self.steps - self._done_since) / self.hz >= self.rules.end_grace_s

    def _stuck(self, tau: float) -> str | None:
        """Why a stuck arm is sent home at this step, "empty" or "holding"; "stall_limit" if stalls end the episode.

        A stall is `stall_s` without a target detaching. The arm goes home immediately if the gripper is empty
        ("empty"); if it holds something it must release it first, or going home would carry the apple along
        ("holding"). The clock keeps running meanwhile: another `stall_s` with the gripper closed is the next stall.
        """
        rules, empty = self.rules, tau <= self.rules.release_tau
        if (self.steps - self._progress) / self.hz >= rules.stall_s:
            self._progress = self.steps
            self._stalls_in_a_row += 1
            self._stalls += 1
            if self._stalls_in_a_row >= rules.stall_limit or self._stalls >= rules.attempt_limit:
                return "stall_limit"
            self._reset_wanted, self._empty_since = True, None
            if empty:
                return "empty"
        if self._reset_wanted:
            self._empty_since = (self.steps if self._empty_since is None else self._empty_since) if empty else None
            if empty and (self.steps - self._empty_since) / self.hz >= rules.release_hold_s:
                return "holding"
        return None

    def _see_hand(self, home_dist: float):
        if self._away is None:
            if home_dist > self.rules.home_exit_m:
                self._away = [self.t, home_dist]
        else:
            self._away[1] = max(self._away[1], home_dist)
            if home_dist < self.rules.home_enter_m:
                self._close_trip()

    def _close_trip(self, **extra):
        left, farthest = self._away
        dropped = sorted(apple for apple, t in self.basket.items() if left <= t <= self.t)     # into the basket
        self.trips.append({"leave_t": round(left, 2), "enter_t": round(self.t, 2), "duration_s": round(self.t - left, 2),
                           "max_dpos": round(farthest, 3), "apples_dropped": dropped, "successful_pick": bool(dropped), **extra})
        self._away = None

    def _end(self, reason: str) -> str:
        self.end_reason = reason
        if self._away is not None:      # the episode ended with the hand away from home
            self._close_trip(open_at_end=True)
        return reason

    def timeline(self) -> dict:
        """All episode events with their times, as `pick_metrics` reads them."""
        return {"apple_names": self.apples, "target_names": self.targets, "total_targets": len(self.targets),
                "goal": self.goal,
                "sim_fps": self.hz, "end_step": self.steps, "duration_s": round(self.t, 2), "end_reason": self.end_reason,
                "soft_resets": len(self.resets), "soft_reset_times": self.resets,
                "soft_reset_causes": self.reset_causes, "detach_events": self.detaches,
                "bucket_times": self.basket, "away_intervals": self.trips}

    def row(self) -> dict:
        """Episode metrics: one row of the results table."""
        return {"apples_collected": self.collected, "total_targets": len(self.targets),
                "all_collected": self.success_s is not None,
                "distractors_in_bucket": sum(apple not in self.targets for apple in self.basket),
                "num_resets": len(self.resets), "reset_causes": " ".join(self.reset_causes),
                "duration_s": round(self.t, 2), "time_to_all_collected_s": self.success_s,
                **pick_metrics(self.timeline()), "end_reason": self.end_reason}


def pick_metrics(timeline: dict) -> dict:
    """Detaches and failed attempts of one episode, from its timeline. An attempt is a group of trips away from home
    closer than TRIPS_APART_S; it failed if none of its trips was in progress when an apple entered the basket."""
    trips = timeline["away_intervals"]

    def trip_of(t):
        started = [trip for trip in trips if trip["leave_t"] <= t]
        return started[-1] if started else None

    attempts = []       # trips close together are one attempt
    for trip in trips:
        if attempts and trip["leave_t"] - attempts[-1][-1]["enter_t"] < TRIPS_APART_S:
            attempts[-1].append(trip)
        else:
            attempts.append([trip])
    paid_off = [trip_of(t) for t in timeline["bucket_times"].values()]
    return {"target_detaches": len({event["apple"] for event in timeline["detach_events"] if event["is_target"]}),
            "distractor_detaches": sum(not event["is_target"] for event in timeline["detach_events"]),
            "num_failed_attempts": sum(not any(trip in paid_off for trip in attempt) for attempt in attempts)}
