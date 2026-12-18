"""Evaluation results: episode rows written to CSV, read back, reduced to rates and formatted as text.

A rate is reported as k/n with its 95 % Wilson interval. The interval treats the targets as independent: two runs are
compared scene by scene with a bootstrap over the scenes (`scripts/compare.py`), not by whether their intervals
overlap. The n of an episode is its goal, the targets it must deliver (at most `outcome.Rules.deliveries`); a row
without a goal counts all its targets. The strata count every target offered.
"""
import csv
import math
import statistics
from collections import Counter
from pathlib import Path

COLUMNS = {     # columns read by `summary`, and how to parse them from a CSV
    "scene_index": int, "repeat": int, "total_targets": int, "goal": int, "apples_collected": int,
    "target_detaches": int, "distractors_in_bucket": int, "num_resets": int, "duration_s": float,
    "time_to_all_collected_s": float, "distractor_detaches": int, "num_failed_attempts": int,
    "all_collected": lambda text: text == "True",
    "detached": lambda text: text == "True", "delivered": lambda text: text == "True",        # targets.csv
}


def append_row(path, row: dict):
    """Append an episode row to a results CSV; the first row writes the header, and later rows must have the same
    columns."""
    with open(path, "a+", newline="") as file:
        file.seek(0)
        header = next(csv.reader(file), None)
        assert header is None or set(header) == set(row), f"{path} has the columns {header}, the row {list(row)}"
        writer = csv.DictWriter(file, fieldnames=header or list(row))
        if header is None:
            writer.writeheader()
        writer.writerow({key: "" if value is None else value for key, value in row.items()})


def keep_rows(path, keep):
    """Drop the rows of a results CSV for which `keep(row)` is false."""
    rows, fresh = read_rows(path), Path(path).with_suffix(".tmp")
    kept = [row for row in rows if keep(row)]
    if len(kept) == len(rows):
        return
    fresh.unlink(missing_ok=True)       # left by an interrupted cleanup: its rows would be counted twice
    for row in kept:
        append_row(fresh, row)
    fresh.replace(path) if kept else Path(path).unlink()


def read_rows(path) -> list[dict]:
    """Episode rows of a results CSV: the COLUMNS parsed with their types, empty cells as None, the rest as text."""
    with open(path, newline="") as file:
        return [{key: None if text == "" else COLUMNS.get(key, str)(text) for key, text in row.items()}
                for row in csv.DictReader(file)]


def summary(rows: list[dict]) -> dict:
    """Aggregate results of a set of episodes. Rates are percentages, with the counts k of n alongside."""
    total = lambda key: sum(row[key] for row in rows)
    percent = lambda part, whole: round(100 * part / whole, 1) if whole else None
    median = lambda values: round(statistics.median(values), 1) if values else None
    goal = lambda row: row["total_targets"] if row.get("goal") is None else row["goal"]     # noqa: E731
    got = lambda row: min(row["apples_collected"], goal(row))      # noqa: E731  # a delivery past the goal adds nothing
    targets, collected = sum(goal(row) for row in rows), sum(got(row) for row in rows)
    lost = sum(min(goal(row), row["target_detaches"]) - got(row) for row in rows)
    failed = sum(row.get("num_failed_attempts") or 0 for row in rows)      # groups of trips that delivered no apple
    complete = sum(row["all_collected"] for row in rows)
    return {
        "episodes": len(rows),
        "scenes_count": len({row["scene_index"] for row in rows}),
        "repeats": len({row["repeat"] for row in rows}),
        "apples_collected": collected, "apples_total": targets, "apple_rate_pct": percent(collected, targets),
        "apples_never_detached": targets - collected - lost,    # where the missing apples went: still on the tree,
        "apples_lost": lost,                                    # or detached and not delivered
        "full_success": complete, "full_success_rate_pct": percent(complete, len(rows)),
        # attempts: the deliveries up to the goals, and the groups of trips that delivered nothing
        "attempts": collected + failed, "attempt_rate_pct": percent(collected, collected + failed),
        "seconds_per_apple": round(total("duration_s") / collected, 1) if collected else None,
        "resets": total("num_resets"),
        "reset_causes": dict(Counter(cause for row in rows for cause in (row.get("reset_causes") or "").split())),
        "distractors_in_basket": total("distractors_in_bucket"),
        "other_apples_detached": sum(row.get("distractor_detaches") or 0 for row in rows),
        "median_duration_s": median([row["duration_s"] for row in rows]),
        "median_full_success_s": median([row["time_to_all_collected_s"] for row in rows if row["all_collected"]]),
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
    }


def counted(count: int, what: str, causes: dict) -> str:
    """`2 resets (empty 1, holding 1)`; with a count of 1 the cause has no number: `1 reset (holding)`."""
    told = ", ".join(cause if count == 1 else f"{cause} {n}" for cause, n in sorted(causes.items()))
    return f"{count} {what}{'s' * (count != 1)}" + (f" ({told})" if told else "")


def episode_line(count: int, row: dict) -> str:
    """One-line screen summary of an episode."""
    causes = Counter((row["reset_causes"] or "").split())
    again = f" repeat {row['repeat']}" if row["repeat"] > 1 else ""
    goal = row["total_targets"] if row.get("goal") is None else row["goal"]
    got = min(row["apples_collected"], goal)        # a delivery past the goal adds nothing
    return (f"ep {count:3d}  scene {row['scene_index']:02d}{again}   {got}/{goal} apples   "
            f"end: {row['end_reason']:<13}  {row['duration_s']:3.0f} s   {counted(row['num_resets'], 'reset', causes)}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95 % Wilson interval of the rate k/n, in percent."""
    p, z2 = k / n, z * z / n
    centre, half = (p + z2 / 2) / (1 + z2), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n)) / (1 + z2)
    return max(0.0, 100 * (centre - half)), min(100.0, 100 * (centre + half))


def rate(k: int, n: int) -> str:
    """`4/6 (66.7 % [30.0, 90.3])`"""
    low, high = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f} % [{low:.1f}, {high:.1f}])"


def closing_line(run: dict) -> str:
    """One-line screen summary of the `summary` of a run."""
    others, attempts, got = run["other_apples_detached"], run.get("attempts") or 0, run["apples_collected"]
    return (f"targets {rate(got, run['apples_total'])}   complete episodes {run['full_success']}/{run['episodes']}   "
            + (f"attempts {rate(got, attempts)}   " if attempts else "")
            + (f"{run['seconds_per_apple']:.0f} s per apple   " if got else "")
            + f"{counted(run['resets'], 'reset', run['reset_causes'])}   "
            + f"median duration {run['median_duration_s']:.0f} s"
            + (f"   {others} other apple{'s' * (others != 1)} off {'their stems' if others != 1 else 'its stem'}"
               if others else "")
            + (f", {run['distractors_in_basket']} in the basket" if run["distractors_in_basket"] else ""))


def seen_line(seen: int, total: int) -> str | None:
    """Warning line of a row battery, printed by row_battery and at the end of its evaluation, when `seen` of its
    `total` targets hang on the trees used for collection (`scripts/row_battery.py --from`); None when held out."""
    return (f"NOT HELD OUT: {seen} of {total} targets hang on the collection's trees, which the datasets use "
            "(the stratum tree seen)") if seen else None


def strata(targets: list[dict], keys: tuple[str, ...]) -> list[str]:
    """Delivered targets out of those offered (rows of targets.csv), for each value of each key in `keys` that the
    rows have, one line per key. Every target offered counts, also beyond an episode's goal, so the rate does not
    depend on which targets a goal would count."""
    lines = []
    for key in (key for key in keys if targets and key in targets[0]):
        values = sorted({row[key] for row in targets})
        told = [f"{value} {rate(sum(r['delivered'] for r in targets if r[key] == value), sum(r[key] == value for r in targets))}"
                for value in values]
        lines.append(f"{key:<8}" + "   ".join(told))
    return lines
