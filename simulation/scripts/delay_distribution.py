"""Inference delay drawn from an empirical distribution, for the eval.

A JSON file (``"tick"`` and ``"counts"``, two equal-length lists: delay in
control ticks and how many times it was measured) describes how late chunks
arrived on the real robot. ``EmpiricalDelay`` draws one delay per inference
from it, with a generator reseeded at every episode from ``--seed``, the scene
and the repeat: two runs with the same seed and scenes draw the same sequence,
episode by episode, whatever happened in the episodes before.

Stdlib only: eval_policy.py imports it in the preflight, before the Isaac boot.
The real-robot file is a histogram of the chunk arrival delays, in control
ticks, measured on the real robot.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import random

# One stream per user, so the RTC engine and the synchronous pause never share
# a sequence even with the same seed and scene.
STREAM_RTC = 1
STREAM_SYNC = 2


class EmpiricalDelay:
    """Draws integer delays with the empirical frequencies of a histogram."""

    def __init__(self, ticks, counts, *, source: str = "", sha256: str = ""):
        ticks = [int(t) for t in ticks]
        counts = [int(c) for c in counts]
        if not ticks or len(ticks) != len(counts):
            raise ValueError("'tick' and 'counts' must be non-empty lists of the same length")
        if len(set(ticks)) != len(ticks):
            raise ValueError("'tick' has repeated values")
        if min(ticks) < 0:
            raise ValueError(f"negative delay in 'tick': {min(ticks)}")
        if min(counts) < 0 or sum(counts) <= 0:
            raise ValueError("'counts' must be >= 0 with a positive total")
        pairs = sorted((t, c) for t, c in zip(ticks, counts) if c > 0)
        self.ticks = [t for t, _ in pairs]
        self.counts = [c for _, c in pairs]
        self._cum = []
        total = 0
        for c in self.counts:
            total += c
            self._cum.append(total)
        self.total = total
        self.source = source
        self.sha256 = sha256
        self._rng: random.Random | None = None
        self.entropy: tuple[int, ...] | None = None
        self.draw_index = 0

    @classmethod
    def from_file(cls, path: str) -> "EmpiricalDelay":
        with open(path, "rb") as fh:
            raw = fh.read()
        data = json.loads(raw.decode("utf-8"))
        if "tick" not in data or "counts" not in data:
            raise ValueError(f"{path}: needs the keys 'tick' and 'counts'")
        return cls(data["tick"], data["counts"], source=str(path),
                   sha256=hashlib.sha256(raw).hexdigest())

    @property
    def max_tick(self) -> int:
        return self.ticks[-1]

    def quantile(self, q: float) -> int:
        """Smallest delay whose cumulative frequency reaches ``q``."""
        k = bisect.bisect_left(self._cum, q * self.total)
        return self.ticks[min(k, len(self.ticks) - 1)]

    def reseed(self, entropy) -> None:
        """Start a new, reproducible sequence (call at every episode)."""
        self.entropy = tuple(int(x) for x in entropy)
        digest = hashlib.sha256(repr(self.entropy).encode("ascii")).digest()
        self._rng = random.Random(int.from_bytes(digest[:8], "big"))
        self.draw_index = 0

    def draw(self) -> int:
        if self._rng is None:
            raise RuntimeError("EmpiricalDelay.draw() before reseed()")
        u = self._rng.randrange(self.total)
        self.draw_index += 1
        return self.ticks[bisect.bisect_right(self._cum, u)]

    def describe(self) -> str:
        return (f"{self.source} (sha256 {self.sha256[:12]}): {self.total} samples, "
                f"median {self.quantile(0.5)}, p10 {self.quantile(0.1)}, "
                f"p90 {self.quantile(0.9)}, max {self.max_tick} ticks")


def episode_entropy(seed: int, scene_idx: int, scene_seed: int, rep_idx: int, stream: int) -> tuple[int, ...]:
    """Seed material of one episode: --seed, the scene (index and seed), the repeat, the user."""
    return (int(seed) & 0xFFFFFFFF, int(scene_idx), int(scene_seed) & 0xFFFFFFFF,
            int(rep_idx), int(stream))


def check_delay_options(args) -> None:
    """Raise ValueError on an inconsistent combination of the delay options.

    ``args`` carries the eval tuning values (``inference_mode`` plus the
    ``rtc_*`` / ``sync_*`` entries of eval_tuning.TUNING).
    """
    mode = args.inference_mode
    rtc = mode in ("rtc", "qp_rtc")
    if args.rtc_delay_file:
        if not rtc:
            raise ValueError("rtc_delay_file needs --inference_mode rtc or qp_rtc")
        if args.rtc_simulated_delay_ticks is not None:
            raise ValueError("rtc_delay_file and rtc_simulated_delay_ticks are alternatives: set one")
        if args.rtc_starvation_action != "hold":
            raise ValueError("rtc_delay_file needs rtc_starvation_action=hold: a delay longer than "
                             "the queue starves the arm, and the robot holds the last command")
        dist = EmpiricalDelay.from_file(args.rtc_delay_file)
        chunk = args.rtc_chunk_size
        if chunk is not None and dist.max_tick > int(chunk) - 1:
            raise ValueError(f"rtc_delay_file: delay {dist.max_tick} would drop the whole chunk "
                             f"(rtc_chunk_size={chunk}); the largest allowed is {int(chunk) - 1}")
    if args.rtc_guidance_delay_ticks is not None and not rtc:
        raise ValueError("rtc_guidance_delay_ticks needs --inference_mode rtc or qp_rtc")
    if args.sync_pause_file:
        if mode != "sync":
            raise ValueError("sync_pause_file is for --inference_mode sync")
        if args.sync_pause_ticks:
            raise ValueError("sync_pause_file and sync_pause_ticks are alternatives: set one")
        EmpiricalDelay.from_file(args.sync_pause_file)
    if args.sync_pause_obs != "after" and not (args.sync_pause_ticks or args.sync_pause_file):
        raise ValueError("sync_pause_obs=before needs a pause (sync_pause_ticks or sync_pause_file)")
