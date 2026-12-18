"""Build orchard-row units for the datasets, on CPU: unit i of a seed is the same on every machine and every run.

    PYTHONPATH=. python3 -B scripts/build_row.py --orchard snap --seed 1 --units 100 --out <folder> --workers 8
    PYTHONPATH=. python3 -B scripts/build_row.py --orchard hard --seed 1 --units 100 --out <folder> --workers 8

Needs pxr, coal, pinocchio and torch outside Isaac (the README's $BUILD). Unit i is written to <folder>/unit_<i:05d>,
which must not exist yet. The script prints one line per unit with its plans (harvest.row.picks), then a summary.
The units stand on the bank trees reserved for the datasets (harvest.row.snap_unit); `scripts/row_battery.py` builds
the evaluation units.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from harvest.row import bank, snap, snap_unit


def build(seed: int, index: int, out: Path, orchard: str) -> tuple[dict, float]:
    start, folder = time.perf_counter(), out / f"unit_{index:05d}"
    written = snap_unit.build(snap.ORCHARDS[orchard], seed, index, folder, "collection")
    return written, time.perf_counter() - start


def plans(written: dict) -> tuple[int, int]:
    """Count the apples of a unit with a plan: hand level along the radial direction, and hand tilted."""
    directions = [a["pick"]["direction"] for a in written["apples"] if "pick" in a]
    return sum(d == [0, 0, 0] for d in directions), sum(d != [0, 0, 0] for d in directions)


def refused(written: dict) -> str:
    """Count the reasons why candidates have no plan: a stage of picks.STAGES, or the reason recorded in the unit."""
    why = list(written["unpicked"].values())
    return ", ".join(f"{why.count(k)} {k}" for k in dict.fromkeys(why))


def line(index: int, written: dict, seconds: float) -> str:
    p, colliders = written["placement"], written["colliders"]
    level, tilted = plans(written)
    counts = refused(written)
    hidden = sum(tree["hidden"] for tree in written["leaves_hidden"].values())
    return (f"unit {index:5d}  trees {' '.join(name[-2:] for name in p['trees'])}  side {p['side']:+d}  "
            f"along {p['along_m']:+.2f}  axis {p['trunk_m']:.2f}  yaw {p['yaw_deg']:+.1f}  "
            f"lift {p['lift_m']:.2f}   "
            f"targets {level + tilted} of {written['targets_drawn']} ({level} level, {tilted} tilted)"
            f"{f' (refused: {counts})' if counts else ''}   still {len(written['others'])} apples "
            f"({sum(o['reach_m'] <= bank.REACH_M for o in written['others'])} within reach)   "
            f"leaves hidden {hidden}   colliders {colliders['wood']} "
            f"wood, {colliders['still_apple']} apples, {colliders['infrastructure']} stakes, wires and posts   "
            f"{seconds:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--units", type=int, required=True, help="number of units")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--orchard", required=True, choices=tuple(snap.ORCHARDS),
                        help="the SNAP row or the hard row")
    args = parser.parse_args()
    start, units, seconds = time.perf_counter(), [], []
    # one torch thread per worker: the workers already use all cores, and more threads would only compete for them
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        indices = list(range(args.units))
        built = pool.map(build, repeat(args.seed), indices, repeat(args.out), repeat(args.orchard))
        for index, (written, took) in zip(indices, built):
            print(line(index, written, took), flush=True)
            units.append(written)
            seconds.append(took)
    moving = [len(u["apples"]) for u in units]
    level, tilted = np.array([plans(u) for u in units]).sum(axis=0)
    why = [reason for u in units for reason in u["unpicked"].values()]     # one per point tried without a plan
    room, blocks = sum(reason in ("apple", "wood") for reason in why), why.count("blocks")
    print(f"{len(units)} units in {time.perf_counter() - start:.0f} s with {args.workers} workers, "
          f"{np.median(seconds):.1f} s each (median)   plans {level + tilted} of {len(why) + level + tilted} points tried "
          f"({level} level, {tilted} tilted; refused: {room} without room, {blocks} in a target's way, "
          f"{len(why) - room - blocks} by the planner), none in {sum(sum(plans(u)) == 0 for u in units)} units   "
          f"apples that move: median {np.median(moving):.0f}, max {max(moving)}")
    print(f"units in {args.out}")


if __name__ == "__main__":
    main()
