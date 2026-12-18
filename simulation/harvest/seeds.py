"""Seeds of a run: every random draw of a collection, a DAgger run or a battery comes from a key of integers that
starts with the run seed (`seed_of`) and, on the hedge, continues with the number of its stream.

The stream number is part of every seed drawn from that stream, so stream numbers must not change: with them a seed
draws the same scenes in a collection, a DAgger run and a hedge battery (`scripts/hedge_battery.py`). A new stream
gets a number of its own. A trailing 0 in a key of up to four numbers changes nothing, since SeedSequence pads to
four words with zeros: (seed, SCALES), the sizes of a battery, equals (seed, SCALES, 0), those of environment 0 of a
collection, and (seed) equals (seed, WORLDS, 0). The row battery keys the light of group g as (seed, g) and its
scenes as (seed, g, k), with the group in place of a stream, so these keys can coincide with stream keys.
"""
import numpy as np

WORLDS, SCENES, SCALES, RANDOM, DRIFT, LIGHT, AIM, EMPTY, NOISE, MIXED = range(10)     # stream numbers of a run


def seed_of(*key: int) -> int:
    """Seed (uint32) of the draw identified by `key`."""
    return int(np.random.SeedSequence(key).generate_state(1)[0])
