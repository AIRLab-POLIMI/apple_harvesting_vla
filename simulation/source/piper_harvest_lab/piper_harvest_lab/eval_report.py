"""Roll an evaluation run up into the few numbers a reader actually needs.

``eval_policy.py`` writes one CSV row and one JSON timeline per episode. That
is the right raw material for a plot and the wrong thing to read: a 60-scene
battery with three repeats is 180 rows of twenty columns, and the two numbers
a paper quotes -- how many apples ended up in the basket, and how many
episodes ended with *every* apple in the basket -- are not among them.

This module reduces those rows to those two rates plus the reason episodes
ended, for one (checkpoint, scene set) cell or for a whole output tree. It is
Isaac-free and reads only ``episodes_simple.csv``, so it can summarise any
existing output directory:

    python -m piper_harvest_lab.eval_report results/battery
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


EPISODE_CSV_NAME = "episodes_simple.csv"
SUMMARY_NAME = "summary.txt"

# Every ``end_reason`` the evaluator writes, mapped to the bucket it is counted
# in and the sentence a reader gets. Buckets are printed in this order, so keep
# the successful one first. Reasons that carry detail after a colon
# (``episode_error:RuntimeError``) match on the prefix.
_END_REASONS: dict[str, tuple[str, str]] = {
    "all_in_bucket": ("collected", "every apple in the basket"),
    "fallen": ("dropped", "an apple was lost on the way"),
    "stall_limit": ("stalled", "no progress, resets spent"),
    "timeout": ("timeout", "hit the episode time limit"),
    "engine_failure": ("error", "the inference engine died"),
    "sim_exit": ("aborted", "the simulator was closed"),
}
_END_REASON_PREFIXES: dict[str, tuple[str, str]] = {
    "episode_error": ("error", "the episode raised"),
    "load_error": ("error", "checkpoint would not load"),
}
BUCKET_ORDER = ("collected", "dropped", "stalled", "timeout", "error",
                "aborted", "unknown")


def classify_end_reason(reason: str) -> tuple[str, str]:
    """Map one raw ``end_reason`` to its ``(bucket, human sentence)``."""
    token = (reason or "").strip()
    if token in _END_REASONS:
        return _END_REASONS[token]
    head = token.split(":", 1)[0]
    if head in _END_REASON_PREFIXES:
        return _END_REASON_PREFIXES[head]
    return ("unknown", token or "no reason recorded")


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any) -> float | None:
    """Float or None. CSV round-trips turn empty cells into ``''``."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool:
    """Bool from a CSV cell: fresh rows hold real bools, reloaded ones strings."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _pct(part: float, whole: float) -> float | None:
    return round(100.0 * part / whole, 1) if whole else None


def _fmt_pct(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.1f}%"


def _fmt_ratio(part: int, whole: int) -> str:
    """``148/180 = 82.2%`` -- the form the collector summary already uses."""
    pct = _pct(part, whole)
    return f"{part}/{whole}" + ("" if pct is None else f" = {pct:.1f}%")


def _fmt_s(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} s"


def _median(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


@dataclass
class CellSummary:
    """One (checkpoint, scene set) cell of the evaluation grid."""

    checkpoint: str = ""
    scenes: str = ""
    episodes: int = 0
    scenes_count: int = 0
    repeats: int = 0
    apples_collected: int = 0
    apples_total: int = 0
    full_success: int = 0
    scored_episodes: int = 0          # episodes that had a target to collect
    resets: int = 0
    distractors: int = 0
    distractor_episodes: int = 0
    median_duration_s: float | None = None
    median_full_success_s: float | None = None
    endings: dict[str, int] = field(default_factory=dict)   # bucket -> episodes
    reasons: dict[str, int] = field(default_factory=dict)   # raw reason -> episodes
    incomplete: list[tuple] = field(default_factory=list)  # (scene, repeat, collected, targets, end, resets, s)

    @property
    def apple_rate(self) -> float | None:
        """Share of target apples that reached the basket."""
        return _pct(self.apples_collected, self.apples_total)

    @property
    def full_success_rate(self) -> float | None:
        """Share of episodes that ended with every target in the basket."""
        return _pct(self.full_success, self.scored_episodes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "scenes": self.scenes,
            "episodes": self.episodes,
            "scenes_count": self.scenes_count,
            "repeats": self.repeats,
            "apples_collected": self.apples_collected,
            "apples_total": self.apples_total,
            "apple_rate_pct": self.apple_rate,
            "full_success": self.full_success,
            "scored_episodes": self.scored_episodes,
            "full_success_rate_pct": self.full_success_rate,
            "resets": self.resets,
            "distractors_in_basket": self.distractors,
            "median_duration_s": self.median_duration_s,
            "median_full_success_s": self.median_full_success_s,
            "endings": dict(self.endings),
            "end_reasons": dict(self.reasons),
        }


def summarise_rows(rows: Iterable[dict], *, checkpoint: str = "",
                   scenes: str = "") -> CellSummary:
    """Reduce episode rows (fresh or reloaded from CSV) to one cell summary."""
    rows = list(rows)
    cell = CellSummary(checkpoint=checkpoint, scenes=scenes,
                       episodes=len(rows))
    durations: list[float] = []
    full_success_times: list[float] = []
    scene_ids: set[int] = set()
    repeat_ids: set[int] = set()

    for row in rows:
        targets = _as_int(row.get("total_targets"))
        cell.apples_total += targets
        cell.apples_collected += _as_int(row.get("apples_collected"))
        cell.resets += _as_int(row.get("num_resets"))
        dropped_in = _as_int(row.get("distractors_in_bucket"))
        cell.distractors += dropped_in
        cell.distractor_episodes += 1 if dropped_in else 0
        scene_ids.add(_as_int(row.get("scene_index")))
        repeat_ids.add(_as_int(row.get("repeat")))

        # Distractor-only scenes have nothing to collect, so they can neither
        # succeed nor fail: they are excluded from the full-success rate.
        if targets > 0:
            cell.scored_episodes += 1
            if _as_bool(row.get("all_collected")):
                cell.full_success += 1
            else:
                cell.incomplete.append((
                    _as_int(row.get("scene_index")), _as_int(row.get("repeat")),
                    _as_int(row.get("apples_collected")), targets, str(row.get("end_reason") or ""),
                    _as_int(row.get("num_resets")), _as_float(row.get("duration_s"))))

        duration = _as_float(row.get("duration_s"))
        if duration:
            durations.append(duration)
        # The CSV column is named time_to_first_success_s, but the tracker
        # latches it when the last target lands in the basket: it is the time
        # the whole episode was solved.
        solved_at = _as_float(row.get("time_to_first_success_s"))
        if solved_at is not None:
            full_success_times.append(solved_at)

        reason = str(row.get("end_reason") or "")
        bucket, _label = classify_end_reason(reason)
        cell.endings[bucket] = cell.endings.get(bucket, 0) + 1
        cell.reasons[reason] = cell.reasons.get(reason, 0) + 1

    cell.scenes_count = len(scene_ids)
    cell.repeats = len(repeat_ids)
    cell.median_duration_s = _median(durations)
    cell.median_full_success_s = _median(full_success_times)
    return cell


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of k successes out of n, in percent."""
    if n == 0:
        return 0.0, 0.0
    p, z2 = k / n, z * z
    centre, half = (p + z2 / (2 * n)) / (1 + z2 / n), z * ((p * (1 - p) + z2 / (4 * n)) / n) ** 0.5 / (1 + z2 / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def format_cell(cell: CellSummary) -> str:
    """The lines a person reads at the end of a run: the delivery rate, how episodes ended, and the episodes that
    did not deliver every target."""
    grid = ""
    if cell.scenes_count and cell.repeats:
        grid = f" ({cell.scenes_count} scenes x {cell.repeats} repeat{'s' if cell.repeats > 1 else ''}"
        # a --time_budget_s stop leaves the grid half filled: say so rather than leave the reader to multiply
        missing = cell.scenes_count * cell.repeats - cell.episodes
        grid += f", {missing} not run)" if missing > 0 else ")"
    low, high = _wilson(cell.apples_collected, cell.apples_total)
    rate = _pct(cell.apples_collected, cell.apples_total)
    lines = [
        f"{cell.checkpoint or 'checkpoint'} · {_scene_label(cell.scenes) or 'scenes'} · {cell.episodes} episodes{grid}",
        f"targets {cell.apples_collected}/{cell.apples_total} ({rate or 0.0:.1f} % [{low:.1f}, {high:.1f}])   "
        f"complete episodes {cell.full_success}/{cell.scored_episodes}   {cell.resets} resets   "
        f"median episode {_fmt_s(cell.median_duration_s)}",
        "ended: " + ", ".join(f"{label} {count}" for label, count in _endings_by_label(cell)),
    ]
    if cell.distractors:
        lines.append(f"wrong fruit: {cell.distractors} distractors in the basket, in {cell.distractor_episodes} episodes")
    if cell.incomplete:
        lines += ["", "episodes not complete", "scene  repeat  apples  end                 resets  seconds"]
        for scene, repeat, got, targets, end, resets, seconds in sorted(cell.incomplete):
            lines.append(f"{scene:5d}  {repeat:6d}  {f'{got}/{targets}':>6}  {end:<18}  {resets:6d}  "
                         f"{'' if seconds is None else f'{seconds:7.0f}'}")
    return "\n".join(lines)


def _endings_by_label(cell: CellSummary) -> list[tuple[str, int]]:
    """Episode counts per human-readable ending, successes first."""
    counts: dict[str, int] = {}
    order: dict[str, int] = {}
    for reason, count in cell.reasons.items():
        bucket, label = classify_end_reason(reason)
        counts[label] = counts.get(label, 0) + count
        order.setdefault(label, BUCKET_ORDER.index(bucket)
                         if bucket in BUCKET_ORDER else len(BUCKET_ORDER))
    return sorted(counts.items(), key=lambda item: (order[item[0]], -item[1]))


def format_comparison(cells: Sequence[CellSummary]) -> str:
    """One line per cell: the table for a run with several checkpoints or sets."""
    header = (f"{'checkpoint':<46} {'scenes':<22} {'ep':>4} {'apples':>8} "
              f"{'success':>8}  main failure")
    lines = [header, "-" * len(header)]
    for cell in cells:
        worst = max(
            ((b, n) for b, n in cell.endings.items() if b != "collected"),
            key=lambda item: item[1], default=None,
        )
        failure = f"{worst[0]} {worst[1]}" if worst else "-"
        lines.append(
            f"{_tail(cell.checkpoint, 46):<46} {_tail(_scene_label(cell.scenes), 22):<22} "
            f"{cell.episodes:>4} {_fmt_pct(cell.apple_rate):>8} "
            f"{_fmt_pct(cell.full_success_rate):>8}  {failure}"
        )
    return "\n".join(lines)


def _scene_label(stem: str) -> str:
    """Scene-set name without the directory prefix the evaluator prepends."""
    return stem.split("__", 1)[-1]


def _tail(text: str, width: int) -> str:
    """Right-hand ``width`` characters, marked with a leading ellipsis."""
    return text if len(text) <= width else "\u2026" + text[-(width - 1):]


def load_episode_rows(csv_path: str | os.PathLike) -> list[dict]:
    """Read one ``episodes_simple.csv``. Missing file reads as no episodes."""
    path = Path(csv_path)
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def find_episode_csvs(root: str | os.PathLike) -> list[Path]:
    """Every ``episodes_simple.csv`` under ``root``, in a stable order."""
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(root.rglob(EPISODE_CSV_NAME))


def summarise_run(root: str | os.PathLike) -> list[CellSummary]:
    """Summarise every (checkpoint, scene set) cell under an output directory.

    The evaluator lays results out as ``<root>/<policy>/<checkpoint>/<scene
    stem>/episodes_simple.csv``, so the scene set is the leaf directory and
    everything above it names the checkpoint.
    """
    root = Path(root)
    found = [(path, load_episode_rows(path)) for path in find_episode_csvs(root)]
    found = [(path, rows) for path, rows in found if rows]
    labels = _checkpoint_labels([path for path, _ in found], root)
    return [
        summarise_rows(rows, checkpoint=label, scenes=path.parent.name)
        for (path, rows), label in zip(found, labels)
    ]


def _checkpoint_labels(csv_paths: Sequence[Path], root: Path) -> list[str]:
    """Name each cell by the shortest path tail that tells it apart.

    One run over four checkpoints wants to read ``011000 ... 044000``; a
    directory holding several runs needs the policy, and sometimes the run
    directory too, before the labels stop colliding. Take the shortest tail
    that is unique for all of them at once.
    """
    trails = []
    for path in csv_paths:
        try:
            parts = path.parent.relative_to(root).parts[:-1]   # drop scene stem
        except ValueError:
            parts = path.parent.parts[:-1]
        parts = tuple(part for part in parts if part not in ("pretrained_model", "checkpoints"))   # say nothing
        trails.append(parts or (path.parent.name,))
    depth = max((len(t) for t in trails), default=1)
    for keep in range(1, depth + 1):
        labels = ["/".join(t[-keep:]) for t in trails]
        if len(set(labels)) == len(labels):
            return labels
    return ["/".join(t) for t in trails]


def format_run(cells: Sequence[CellSummary], *, title: str = "") -> str:
    """The whole report: one block per cell, and a table when there are several."""
    if not cells:
        return f"no episodes found{f' in {title}' if title else ''}"
    parts = [format_cell(cell) for cell in cells]
    if len(cells) > 1:
        parts.append(format_comparison(cells))
    return "\n\n".join(parts)


def write_summary(root: str | os.PathLike, *, title: str = "") -> str:
    """Write ``summary.txt`` under ``root`` and return its text."""
    text = format_run(summarise_run(root), title=title or str(root))
    root = Path(root)
    if root.is_dir():
        (root / SUMMARY_NAME).write_text(text + "\n")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m piper_harvest_lab.eval_report",
        description="Summarise one or more eval_policy.py output directories.",
    )
    parser.add_argument("results", nargs="+",
                        help="eval output directory, or an episodes_simple.csv")
    parser.add_argument("--write", action="store_true",
                        help=f"also write {SUMMARY_NAME} into each directory")
    args = parser.parse_args(argv)
    for target in args.results:
        if args.write:
            print(write_summary(target))
        else:
            print(format_run(summarise_run(target), title=str(target)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
