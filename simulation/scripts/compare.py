"""Compare two runs of scripts/eval.py on the same battery, on CPU: the difference of their target delivery rates,
with a 95 % interval from a bootstrap over the scenes.

    PYTHONPATH=. python -B scripts/compare.py <out a> <out b>

The bootstrap resamples whole scenes: each draw takes scenes with replacement, the same ones for both runs, each with
all its repeats and targets. The interval thus accounts for what the two runs share on a scene (an easy scene is easy
for both) and does not treat the targets as independent, as the Wilson intervals of `harvest.report` do. Only scenes
present in both runs count; a target counts as in the run totals, up to the goal of its episode (`report.summary`).
The runs are read from their episodes.csv and run.json, which must name the same battery: the same file and, in the
row, the same units, compared by content.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from harvest import report

DRAWS = 10_000      # bootstrap resamplings of the scenes
SEED = 0            # seed of the draws: the same two runs always give the same interval
BATTERY = ("scenes_sha256", "units_sha256")     # settings that identify the battery a run evaluated
NAMED = ("scenes", "checkpoint")                # paths, recorded for reference only: their files are hashed


def scenes_of(run: Path) -> dict[int, list[dict]]:
    """Episode rows of a run, grouped by scene."""
    rows = report.read_rows(run / "episodes.csv")
    return {index: [row for row in rows if row["scene_index"] == index]
            for index in sorted({row["scene_index"] for row in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    settings = [json.loads((run / "run.json").read_text()) for run in (args.a, args.b)]
    assert all(settings[0].get(key) == settings[1].get(key) for key in BATTERY), \
        f"{args.a} and {args.b} evaluated different batteries ({', '.join(BATTERY)})"
    runs = [scenes_of(run) for run in (args.a, args.b)]
    common = sorted(runs[0].keys() & runs[1].keys())
    assert common, f"{args.a} and {args.b} have no scene in common"
    for name, run, scenes in zip("ab", (args.a, args.b), runs):
        total = report.summary([row for rows in scenes.values() for row in rows])
        print(f"{name}  {run}   targets {report.rate(total['apples_collected'], total['apples_total'])}   "
              f"{total['episodes']} episodes on {len(scenes)} scenes")
    differ = sorted(key for key in settings[0].keys() | settings[1].keys()
                    if key not in NAMED and settings[0].get(key) != settings[1].get(key))
    print(f"settings that differ: {', '.join(differ) or 'none'}")
    # (S, 2): targets delivered (k) and offered (n) on each scene common to both runs, run a then run b
    totals = [[report.summary(scenes[index]) for scenes in runs] for index in common]
    k = np.array([[t["apples_collected"] for t in pair] for pair in totals])
    n = np.array([[t["apples_total"] for t in pair] for pair in totals])
    print(f"on the {len(common)} common scenes: " + "   ".join(
        f"{name} {report.rate(int(k[:, i].sum()), int(n[:, i].sum()))}" for i, name in enumerate("ab")))
    drawn = np.random.default_rng(SEED).integers(len(common), size=(DRAWS, len(common)))
    rates = 100 * k[drawn].sum(axis=1) / n[drawn].sum(axis=1)     # (DRAWS, 2)
    low, high = np.percentile(rates[:, 1] - rates[:, 0], [2.5, 97.5])
    gap = 100 * (k[:, 1].sum() / n[:, 1].sum() - k[:, 0].sum() / n[:, 0].sum())
    print(f"b - a  {gap:+.1f} points, 95 % interval [{low:+.1f}, {high:+.1f}]   "
          f"(bootstrap over the {len(common)} scenes, {DRAWS} draws)")


if __name__ == "__main__":
    main()
