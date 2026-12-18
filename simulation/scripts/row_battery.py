"""Write an orchard-row battery for scripts/eval.py, on CPU: units built on trees that the datasets leave out, or
taken as they are from --from, in groups of one process each, each group under its own light.

    PYTHONPATH=. python3 -B scripts/row_battery.py --orchard snap --seed 2 --units 48 --per_group 4 --out <folder> \
        --workers 6
    PYTHONPATH=. python3 -B scripts/row_battery.py --orchard hard --seed 2 --units 48 --per_group 4 --out <folder> \
        --workers 6
    PYTHONPATH=. python3 -B scripts/row_battery.py --orchard snap --seed 2 --units 16 --per_group 4 \
        --from <folder of units> --out <folder>

Needs pxr, coal, pinocchio and torch outside Isaac, like build_row.py. The units are built into <folder>/unit_<i:05d>
(units without a plan are skipped), or taken as they are from --from; <folder>/battery.json gets the groups and the
scenes. A group has --per_group units, one environment each, and one light: the sun of the scene of its first unit,
and the dome at the next quantile of QUANTILES within its range. Every apple with a plan is a target. Then, for each
group: scripts/eval.py --scenes <folder>/battery.json --group <g>. The units built here stand on the bank trees
reserved for the evaluation, so every target is `unseen`; a unit on collection trees taken with --from has targets
that the datasets have seen (the `tree seen` stratum of eval.py), and this script and the totals of eval.py report
this in a separate line (`report.seen_line`). The dome of a group shows the next sky of rows.SKIES; skies and
QUANTILES cycle together: 3 skies and 4 lights give every pair in 12 groups.
"""
import argparse
import dataclasses
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from harvest import report
from harvest.row import bank, snap, snap_unit
from harvest.row import scenes as rows
from harvest.seeds import seed_of

QUANTILES = (1 / 8, 3 / 8, 5 / 8, 7 / 8)    # of the dome's log-uniform range (100 to 6400), one per group in turn
FIRST_PLAN_UNITS = 100      # no plan in this many units: the bank yields none, so stop instead of building forever


def build(seed: int, index: int, out: Path, orchard: str) -> tuple[Path, bool]:
    """Build unit `index` of `seed` in out/unit_<index>; return its folder and whether it has an apple with a plan."""
    folder = out / f"unit_{index:05d}"
    written = snap_unit.build(snap.ORCHARDS[orchard], seed, index, folder, "evaluation")
    return folder, any("pick" in apple for apple in written["apples"])


def held_out_units(seed: int, count: int, out: Path, workers: int, orchard: str) -> list[Path]:
    """Build `count` units with a plan on the bank's evaluation trees."""
    folders, indices = [], itertools.count()
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        while len(folders) < count:
            batch = list(itertools.islice(indices, count - len(folders)))
            folders += [folder for folder, planned in pool.map(build, itertools.repeat(seed), batch,
                                                                itertools.repeat(out), itertools.repeat(orchard))
                        if planned]
            assert folders or batch[-1] + 1 < FIRST_PLAN_UNITS, \
                f"none of the first {batch[-1] + 1} units of seed {seed} has an apple with a plan"
    return folders


def unseen(targets: tuple[str, ...], written: dict) -> list[str]:
    """Targets on trees that no dataset unit uses: all of them if the unit stands on the bank's evaluation trees, none
    otherwise."""
    return list(targets) if written["placement"]["split"] == "evaluation" else []


def battery(seed: int, folders: list[Path], per_group: int, out: Path, orchard: str) -> dict:
    """Groups and scenes of the units in `folders`, one scene per unit."""
    groups, scenes, skies = [], [], tuple(rows.SKIES)
    for g, members in enumerate(itertools.batched(folders, per_group)):
        units = [rows.load_unit(str(folder)) for folder in members]
        world = rows.world(seed_of(seed, g), bank.sky(units[0].scene)[2], quantile=QUANTILES[g % len(QUANTILES)],
                           skies=(skies[g % len(skies)],))
        groups.append({"sky": units[0].scene, "units": [str(folder.relative_to(out)) if folder.is_relative_to(out)
                                                        else str(folder.resolve()) for folder in members]})
        for k, (folder, held) in enumerate(zip(members, units)):
            targets = rows.planned(held)
            scenes.append({"unit": held.name, "targets": list(targets),
                           "unseen": unseen(targets, json.loads((folder / "unit.json").read_text())),
                           "world": {"sun": dataclasses.asdict(world.sun), "dome": dataclasses.asdict(world.dome),
                                     "sky": world.sky},
                           "seed": seed_of(seed, g, k)})
    held_out = snap.splits(snap.ORCHARDS[orchard])["evaluation"]
    return {"seed": seed, "held_out": list(held_out), "groups": groups, "scenes": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="seed of the units, the lights and the scenes")
    parser.add_argument("--units", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from", dest="source", type=Path, help="a folder of units to take instead of building")
    parser.add_argument("--per_group", type=int, default=15, help="units per group, i.e. environments per process")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--orchard", required=True, choices=tuple(snap.ORCHARDS), help="the SNAP row or the hard row")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "battery.json").exists(), f"{args.out} already holds a battery"
    if args.source:
        folders = [f for f in sorted(args.source.glob("unit_*")) if rows.planned(rows.load_unit(str(f)))][:args.units]
        assert len(folders) == args.units, f"{args.source} has {len(folders)} units with a plan, not {args.units}"
        kinds = {rows.load_unit(str(f)).kind for f in folders}
        assert kinds == {args.orchard}, f"{args.source} has units of {sorted(kinds)}, not of {args.orchard}"
    else:
        folders = held_out_units(args.seed, args.units, args.out, args.workers, args.orchard)
    written = battery(args.seed, folders, args.per_group, args.out, args.orchard)
    (args.out / "battery.json").write_text(json.dumps(written, indent=1) + "\n")
    for g, group in enumerate(written["groups"]):
        mine = [scene for scene in written["scenes"] if scene["unit"] in {Path(u).name for u in group["units"]}]
        print(f"group {g + 1}  {len(group['units']):2d} units   {mine[0]['world']['sky']:<12}  "
              f"dome {mine[0]['world']['dome']['intensity']:5.0f}   "
              f"sun {mine[0]['world']['sun']['intensity']:6.0f}   targets {sum(len(s['targets']) for s in mine):3d} "
              f"({sum(len(s['unseen']) for s in mine)} on trees the datasets never see)")
    print(f"battery of {len(written['scenes'])} scenes in {args.out / 'battery.json'}")
    targets = sum(len(scene["targets"]) for scene in written["scenes"])
    if line := report.seen_line(targets - sum(len(scene["unseen"]) for scene in written["scenes"]), targets):
        print(line)


if __name__ == "__main__":
    main()
