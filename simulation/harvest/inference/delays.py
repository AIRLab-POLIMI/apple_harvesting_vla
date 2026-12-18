"""Chunk arrival delays, drawn from a histogram measured on the real arm.

Policy inference takes time, and the arm keeps moving meanwhile. The simulator draws that time: a file gives the
delays in control ticks observed on the robot (`ticks`) and their frequencies (`counts`), and each requested chunk
draws its delay from them. The delays of an episode depend only on the run seed, the scene and the repeat: two runs
draw the same delays episode by episode, regardless of what happened in earlier episodes.
"""
import bisect
import hashlib
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

REAL = Path(__file__).parents[1] / "assets" / "delays" / "real_30hz.json"   # measured on the real arm
UINT32 = 0xFFFFFFFF
CHUNKS, PAUSES = 1, 2       # separate streams, so the two uses of delays never share a sequence


@dataclass(frozen=True)
class Delays:
    ticks: tuple[int, ...]      # possible delays, ascending
    counts: tuple[int, ...]     # measured frequency of each delay
    hz: float | None = None     # control rate of the measurement (ticks per second); None for a delay given in ticks

    def __post_init__(self):
        assert self.ticks and len(self.ticks) == len(self.counts), "ticks and counts need the same non-zero length"
        assert list(self.ticks) == sorted(set(self.ticks)) and self.ticks[0] >= 0, f"ticks must ascend from 0: {self.ticks}"
        assert min(self.counts) >= 0 and sum(self.counts) > 0, f"counts must be positive somewhere: {self.counts}"

    @classmethod
    def load(cls, path) -> "Delays":
        file = json.loads(Path(path).read_text())
        return cls(tuple(file["ticks"]), tuple(file["counts"]), file["hz"])

    @classmethod
    def constant(cls, ticks: int) -> "Delays":
        return cls((ticks,), (1,))

    def episode(self, run_seed: int, scene_index: int, scene_seed: int, repeat: int, stream: int = CHUNKS):
        """Endless delay generator for one episode: `next()` gives the delay of the next requested chunk.
        Scenes and repeats count from 0."""
        identity = (run_seed & UINT32, scene_index, scene_seed & UINT32, repeat, stream)
        rng = random.Random(int.from_bytes(hashlib.sha256(repr(identity).encode()).digest()[:8], "big"))
        upto = list(itertools.accumulate(self.counts))      # cumulative counts up to each delay
        while True:
            yield self.ticks[bisect.bisect_right(upto, rng.randrange(upto[-1]))]
