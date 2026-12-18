#!/usr/bin/env python3
"""Override the normalisation statistics of a local LeRobot v3 dataset, dimension by dimension.

SmolVLA normalises ``observation.state`` and ``action`` with MEAN_STD, one mean and one std
per dimension, read from ``meta/stats.json`` when training starts. A dimension whose std is
small inflates every motion of that joint in normalised units. In the paper's dataset
(AIRLab-POLIMI/piper-apples-sim-planner @ 998fab82) the wrist joints j4/j6 (index 3
and 5) have std 1.74/0.82 in state and 1.66/0.78 in action; the paper's training raises those
four std to the reference values 3.55/1.92 and 3.52/1.93. This script applies that override.

Operations (combinable, applied in this order on a copy of the ORIGINAL statistics):

  --recompute-float64      recompute every statistic of the chosen vector features from the
                           parquet files in float64 (mean, std, min, max, count and the
                           quantiles present), for statistics reduced in float32 (on ~1 M rows
                           the means can be off by up to 0.14 sigma).
  --set F I OLD NEW        std of dimension I of feature F: refuse unless it is OLD now
                           (within --tol), then write NEW. ``--set-mean`` does the same on
                           the mean.
  --copy-from REF --dims F:I,J
                           take the std (and the mean with --with-mean) of those dimensions
                           from REF's stats.json; the feature names at those indices must
                           match when both datasets have meta/info.json.
  --floor F I VALUE        std = max(std, VALUE).
  --wrist-floor            the four floors of the wrist (j4/j6, state and action) at the
                           reference std (WRIST_FLOOR); refuses unless meta/info.json names
                           index 3 and 5 joint_4.pos and joint_6.pos. On the paper's dataset it
                           gives the paper's normaliser.
  --expect F I OLD         with --copy-from / --floor: refuse unless the std is OLD now.

Safety and provenance:
  * The first run copies meta/stats.json to meta/stats_original.json; every run starts again
    from that copy, so the same command gives the same file (idempotent) and a different
    command replaces, never stacks on, the previous override. ``--restore`` puts it back.
  * meta/stats_override.json records what changed, from where, when, and the sha256 of the
    original and of the new stats.json.
  * The result is read back with LeRobotDatasetMetadata when LeRobot is importable and the
    metadata is complete (offline, nothing is downloaded); otherwise the JSON is re-read.
    Either way every value is compared with what was meant to be written.
  * Run it LAST, right before training: tools that rebuild stats.json from the per-episode
    statistics (merge, exclude_episodes.py, LeRobot's delete/split) discard the override.

Reproduces the paper's training statistics (the four values):

  python scripts/dataset/override_norm_stats.py /path/to/dataset \\
      --set observation.state 3 1.7383822202682495 3.550900936126709 \\
      --set observation.state 5 0.8193584084510803 1.9212987422943115 \\
      --set action 3 1.6601295471191406 3.5169875621795654 \\
      --set action 5 0.7752407193183899 1.9333068132400513

Equivalent, copying from the reference dataset (float32-identical normaliser):

  python scripts/dataset/override_norm_stats.py /path/to/dataset --copy-from /path/to/reference \\
      --dims observation.state:3,5 --dims action:3,5 \\
      --expect observation.state 3 1.7383822 --expect observation.state 5 0.8193584 \\
      --expect action 3 1.6601296 --expect action 5 0.7752407
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

STATS_NAME = "stats.json"
ORIGINAL_NAME = "stats_original.json"
OVERRIDE_NAME = "stats_override.json"
DEFAULT_TOL = 1e-5            # absolute tolerance on the expected old values
DEFAULT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
_QUANTILE_RE = re.compile(r"^q(\d\d)$")


class OverrideError(RuntimeError):
    """A requested change is unsafe (wrong expected value, unknown feature, ...)."""


# ---------------------------------------------------------------------------
# small helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _dump(stats: dict) -> str:
    # indent=4 and no trailing newline: byte-identical to what LeRobot writes, so a diff
    # against stats_original.json shows only the values that changed.
    return json.dumps(stats, indent=4)


def _load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _feature_names(root: Path) -> dict[str, list[str]] | None:
    info = root / "meta" / "info.json"
    if not info.exists():
        return None
    feats = _load_json(info).get("features", {})
    return {k: list(v.get("names") or []) for k, v in feats.items()
            if isinstance(v.get("names"), list)}


def _check_index(stats: dict, feature: str, index: int, key: str, where: str) -> None:
    if feature not in stats:
        raise OverrideError(f"{where}: feature {feature!r} not in stats.json "
                            f"(have: {sorted(stats)})")
    if key not in stats[feature]:
        raise OverrideError(f"{where}: {feature!r} has no {key!r} statistic")
    values = stats[feature][key]
    if not isinstance(values, list) or not values or isinstance(values[0], list):
        raise OverrideError(f"{where}: {feature}.{key} is not a flat vector")
    if not 0 <= index < len(values):
        raise OverrideError(f"{where}: index {index} out of range for {feature}.{key} "
                            f"(length {len(values)})")


def _parse_dims(spec: str) -> tuple[str, list[int]]:
    """``observation.state:3,5`` -> ("observation.state", [3, 5])."""
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"--dims wants FEATURE:I[,J...], got {spec!r}")
    feature, idx = spec.rsplit(":", 1)
    try:
        return feature, [int(x) for x in idx.split(",") if x.strip() != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--dims wants integer indices, got {spec!r}") from None


# ---------------------------------------------------------------------------
# float64 recomputation from the parquet files

def numeric_vector_features(root: Path) -> list[str]:
    """Features stored as a numeric vector of length >= 2 (state, action, ...)."""
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise OverrideError(f"{info_path} missing: pass --features explicitly")
    out = []
    for name, ft in _load_json(info_path).get("features", {}).items():
        shape = ft.get("shape") or []
        if ft.get("dtype") in ("float32", "float64") and len(shape) == 1 and shape[0] >= 2:
            out.append(name)
    return out


def read_feature_float64(files: list[Path], feature: str) -> np.ndarray:
    """Concatenate one list-valued parquet column of every file as an (n, d) float64 array."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    blocks = []
    for f in files:
        col = pq.read_table(f, columns=[feature]).column(feature).combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            width = col.type.list_size
        elif pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            lengths = np.unique(col.value_lengths().to_numpy(zero_copy_only=False))
            if len(lengths) != 1:
                raise OverrideError(f"{f}: {feature} rows have different lengths {lengths}")
            width = int(lengths[0])
        else:
            raise OverrideError(f"{f}: {feature} is {col.type}, not a vector column")
        flat = col.flatten().to_numpy(zero_copy_only=False)
        blocks.append(np.asarray(flat, dtype=np.float64).reshape(-1, width))
    return np.concatenate(blocks, axis=0)


def vector_stats(x: np.ndarray, keys=DEFAULT_KEYS) -> dict[str, list]:
    """Statistics of an (n, d) array, in float64, for the requested LeRobot keys.

    Quantiles are exact (``np.percentile``, linear); LeRobot's own are a histogram
    approximation averaged over episodes. MEAN_STD normalisation never reads them.
    """
    x = np.asarray(x, dtype=np.float64)
    out: dict[str, list] = {}
    for key in keys:
        if key == "min":
            out[key] = x.min(0).tolist()
        elif key == "max":
            out[key] = x.max(0).tolist()
        elif key == "mean":
            out[key] = x.mean(0).tolist()
        elif key == "std":
            out[key] = x.std(0).tolist()
        elif key == "count":
            out[key] = [int(x.shape[0])]
        elif _QUANTILE_RE.match(key):
            out[key] = np.percentile(x, int(key[1:]), axis=0).tolist()
        else:
            raise OverrideError(f"do not know how to recompute statistic {key!r}")
    return out


def recompute_float64(root: Path, stats: dict, features: list[str] | None) -> dict:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise OverrideError(f"no parquet under {root / 'data'}")
    feats = features or numeric_vector_features(root)
    if not feats:
        raise OverrideError("no numeric vector feature to recompute")
    report = {"features": feats, "parquet_files": len(files), "rows": None, "max_change": {}}
    for feat in feats:
        x = read_feature_float64(files, feat)
        keys = list(stats.get(feat, {}).keys()) or list(DEFAULT_KEYS)
        new = vector_stats(x, keys)
        if feat in stats and "std" in stats[feat] and "mean" in stats[feat]:
            old_m, old_s = np.asarray(stats[feat]["mean"]), np.asarray(stats[feat]["std"])
            s = np.asarray(new["std"])
            safe = np.where(s > 0, s, 1.0)
            report["max_change"][feat] = {
                "mean_in_sigma": float(np.abs((old_m - np.asarray(new["mean"])) / safe).max()),
                "std_relative": float(np.abs(old_s / safe - 1.0).max()),
            }
        stats[feat] = new
        report["rows"] = int(x.shape[0])
    return report


# ---------------------------------------------------------------------------
# the override itself

def _record(changes, seen, stats, feature, index, key, new, source, expected=None, tol=DEFAULT_TOL):
    where = f"{key} {feature}[{index}]"
    _check_index(stats, feature, index, key, where)
    if (feature, index, key) in seen:
        raise OverrideError(f"{where} is changed by two operations ({seen[(feature, index, key)]} "
                            f"and {source})")
    old = float(stats[feature][key][index])
    if expected is not None and not abs(old - float(expected)) <= tol:
        raise OverrideError(f"{where} is {old!r}, expected {float(expected)!r} (tol {tol}): "
                            "wrong dataset, wrong revision, or stats already changed")
    new = float(new)
    if not math.isfinite(new) or (key == "std" and new <= 0):
        raise OverrideError(f"{where}: refusing to write {new!r}")
    seen[(feature, index, key)] = source
    stats[feature][key][index] = new
    changes.append({"feature": feature, "index": index, "key": key, "old": old, "new": new,
                    "expected_old": None if expected is None else float(expected),
                    "source": source})


def _name(names: dict | None, feature: str, index: int) -> str | None:
    seq = (names or {}).get(feature) or []
    return seq[index] if index < len(seq) else None


def plan_overrides(stats: dict, *, sets=(), set_means=(), copy_from=None, dims=(), with_mean=False,
                   floors=(), expects=(), tol=DEFAULT_TOL, names=None, allow_name_mismatch=False):
    """Apply the overrides to ``stats`` in place; return (changes, copy provenance).

    ``sets``/``set_means``: (feature, index, old, new); ``floors``: (feature, index, value);
    ``expects``: (feature, index, old std), all checked before anything changes;
    ``copy_from``: a dataset root or a stats.json path; ``dims``: (feature, [indices]).
    Expected values refer to ``stats`` as passed in (after --recompute-float64, if any).
    """
    changes: list[dict] = []
    seen: dict = {}
    expected_std = {(f, int(i)): float(o) for f, i, o in expects}
    for feature, index, old in expects:
        where = f"--expect {feature} {index}"
        _check_index(stats, feature, int(index), "std", where)
        cur = float(stats[feature]["std"][int(index)])
        if not abs(cur - float(old)) <= tol:
            raise OverrideError(f"std {feature}[{index}] is {cur!r}, expected {float(old)!r} (tol {tol}): "
                                "wrong dataset, wrong revision, or stats already changed")

    for feature, index, old, new in sets:
        _record(changes, seen, stats, feature, int(index), "std", new, "explicit (--set)", old, tol)
    for feature, index, old, new in set_means:
        _record(changes, seen, stats, feature, int(index), "mean", new, "explicit (--set-mean)", old, tol)

    provenance = None
    if copy_from is not None:
        if not dims:
            raise OverrideError("--copy-from needs at least one --dims FEATURE:I[,J]")
        ref = Path(copy_from)
        ref_stats_path = ref if ref.is_file() else ref / "meta" / STATS_NAME
        if not ref_stats_path.exists():
            raise OverrideError(f"--copy-from: {ref_stats_path} not found")
        ref_stats = _load_json(ref_stats_path)
        ref_root = None if ref.is_file() else ref
        ref_names = _feature_names(ref_root) if ref_root else None
        provenance = {"path": str(ref_stats_path.resolve()), "sha256": sha256_file(ref_stats_path),
                      "has_own_override": bool(ref_root and (ref_root / "meta" / OVERRIDE_NAME).exists()),
                      "names_checked": []}
        if provenance["has_own_override"]:
            print(f"warning: {ref_root} carries its own {OVERRIDE_NAME}: copying its CURRENT stats.json",
                  file=sys.stderr)
        keys = ("std", "mean") if with_mean else ("std",)
        for feature, indices in dims:
            for index in indices:
                here, there = _name(names, feature, index), _name(ref_names, feature, index)
                if here is not None and there is not None:
                    if here != there and not allow_name_mismatch:
                        raise OverrideError(f"{feature}[{index}] is {here!r} here and {there!r} in {ref}: "
                                            "not the same quantity (--allow-name-mismatch to force)")
                    provenance["names_checked"].append(f"{feature}[{index}]={here}")
                else:
                    print(f"warning: names of {feature}[{index}] not checked (meta/info.json missing)",
                          file=sys.stderr)
                for key in keys:
                    _check_index(ref_stats, feature, index, key, f"--copy-from {feature}[{index}]")
                    exp = expected_std.get((feature, index)) if key == "std" else None
                    _record(changes, seen, stats, feature, index, key, ref_stats[feature][key][index],
                            f"copy:{ref_stats_path}", exp, tol)

    for feature, index, value in floors:
        index = int(index)
        _check_index(stats, feature, index, "std", f"--floor {feature} {index}")
        cur = float(stats[feature]["std"][index])
        if cur < float(value):
            _record(changes, seen, stats, feature, index, "std", float(value), f"floor:{float(value)!r}",
                    expected_std.get((feature, index)), tol)
        else:
            print(f"  floor {feature}[{index}]: std {cur:.6g} already >= {float(value):.6g}, unchanged")
    return changes, provenance


# The wrist floor: std of j4/j6 (index 3 and 5, state and action) of the reference dataset, the
# fixed-depth collector's; it is not on the Hub, but the normaliser of the policy trained on it,
# Faless/piper_apples_giugno_bis_smolvla_base_bs96, holds these values. In float32 they are the
# values of the paper's training normaliser (AIRLab-POLIMI/smolvla-piper-apples-sim-planner): on
# the paper's dataset the floor gives that normaliser exactly, on the reference dataset it changes
# nothing.
WRIST_FLOOR = (
    ("observation.state", 3, 3.550900857159726),
    ("observation.state", 5, 1.9212987603344858),
    ("action", 3, 3.5169874843197926),
    ("action", 5, 1.9333067650112874),
)
WRIST_JOINT_NAMES = {3: "joint_4.pos", 5: "joint_6.pos"}


def wrist_floors(root: Path) -> list[tuple[str, int, float]]:
    """The wrist floor, after checking in meta/info.json that index 3/5 are j4/j6.

    In an end-effector dataset those indices are rotations, where these values mean nothing.
    """
    names = _feature_names(Path(root))
    if names is None:
        raise OverrideError("--wrist-floor: meta/info.json missing, cannot check that index 3 and 5 "
                            "are joint_4.pos and joint_6.pos")
    for feature, index, _value in WRIST_FLOOR:
        got = _name(names, feature, index)
        if got != WRIST_JOINT_NAMES[index]:
            raise OverrideError(f"--wrist-floor: {feature}[{index}] is {got!r}, not "
                                f"{WRIST_JOINT_NAMES[index]!r}: the wrist floor is for joint-space datasets only")
    return list(WRIST_FLOOR)


def verify(root: Path, expected_stats: dict, mode: str = "auto") -> str:
    """Re-read meta/stats.json and compare every value with ``expected_stats``.

    With LeRobot importable and a complete meta/ (``mode`` auto or lerobot) the file is read
    by ``LeRobotDatasetMetadata``, the loader lerobot-train uses, with the Hub forced offline.
    Returns the method used; raises OverrideError on any difference.
    """
    def compare(got: dict, how: str) -> None:
        for feat, entry in expected_stats.items():
            if feat not in got:
                raise OverrideError(f"verification ({how}): {feat} missing")
            for key, val in entry.items():
                want = np.asarray(val, dtype=np.float64)
                have = np.asarray(got[feat][key], dtype=np.float64)
                if want.shape != have.shape or not np.array_equal(want, have):
                    raise OverrideError(f"verification ({how}) failed on {feat}.{key}")

    meta = root / "meta"
    complete = ((meta / "info.json").exists() and (meta / "tasks.parquet").exists()
                and any((meta / "episodes").rglob("*.parquet")))
    if mode in ("auto", "lerobot"):
        reason = None
        if not complete:
            reason = "meta/ is incomplete (info.json, tasks.parquet or episodes/*.parquet missing)"
        else:
            saved = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"             # a local read must never become a download
            try:
                try:
                    from lerobot.datasets import LeRobotDatasetMetadata
                except ImportError:
                    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
                md = LeRobotDatasetMetadata(f"local/{root.name}", root=root)
            except Exception as exc:                        # noqa: BLE001 - import or load failure
                reason = f"LeRobot could not read it ({type(exc).__name__}: {exc})"
            finally:
                if saved is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = saved
        if reason is None:
            compare(md.stats, "LeRobotDatasetMetadata")
            return "LeRobotDatasetMetadata"
        if mode == "lerobot":
            raise OverrideError(f"--verify lerobot: {reason}")
        print(f"  LeRobot verification skipped: {reason}; re-reading the JSON instead")
    compare(_load_json(meta / STATS_NAME), "json")
    return "json"


def _guard_against_foreign_edits(meta: Path) -> None:
    """Refuse when stats.json was rewritten by something else after the last override.

    Starting again from stats_original.json is only right while stats.json is either that
    original or this tool's own last output; a stats.json rebuilt in place by another tool
    would otherwise be silently reverted to stale statistics.
    """
    original, current = meta / ORIGINAL_NAME, meta / STATS_NAME
    if not original.exists():
        return
    allowed = {sha256_file(original)}
    record = meta / OVERRIDE_NAME
    if record.exists():
        allowed.add(_load_json(record).get("new_sha256"))
    if sha256_file(current) not in allowed:
        raise OverrideError(f"{current} was changed by something else after the last override "
                            f"(its sha256 matches neither {ORIGINAL_NAME} nor {OVERRIDE_NAME}). "
                            f"Check it, then either --restore or delete {ORIGINAL_NAME} to adopt it.")


def run(root: Path, *, sets=(), set_means=(), copy_from=None, dims=(), with_mean=False, floors=(),
        expects=(), recompute=False, features=None, tol=DEFAULT_TOL, dry_run=False,
        verify_mode="auto", allow_name_mismatch=False, wrist_floor=False, argv=None) -> dict:
    root = Path(root)
    meta = root / "meta"
    stats_path, original_path = meta / STATS_NAME, meta / ORIGINAL_NAME
    if not stats_path.exists():
        raise OverrideError(f"{stats_path} not found: is {root} a LeRobot v3 dataset root?")
    if wrist_floor:
        floors = [*floors, *wrist_floors(root)]
    if not (recompute or sets or set_means or copy_from or floors):
        raise OverrideError("nothing to do: pass --set/--set-mean/--copy-from/--floor/--wrist-floor/"
                            "--recompute-float64")
    _guard_against_foreign_edits(meta)

    base = _load_json(original_path if original_path.exists() else stats_path)
    stats = copy.deepcopy(base)
    recompute_report = recompute_float64(root, stats, features) if recompute else None
    names = _feature_names(root)
    changes, provenance = plan_overrides(
        stats, sets=sets, set_means=set_means, copy_from=copy_from, dims=dims, with_mean=with_mean,
        floors=floors, expects=expects, tol=tol, names=names, allow_name_mismatch=allow_name_mismatch)

    for c in changes:
        c["name"] = _name(names, c["feature"], c["index"])
        print(f"  {c['key']:4s} {c['feature']}[{c['index']}] ({c['name']}): "
              f"{c['old']:.10g} -> {c['new']:.10g}   [{c['source']}]")
    if recompute_report:
        for feat, d in recompute_report["max_change"].items():
            print(f"  recomputed {feat} in float64 from {recompute_report['rows']} rows: the stored mean "
                  f"was off by up to {d['mean_in_sigma']:.4f} sigma, the std by {d['std_relative']:.4%}")
    if dry_run:
        print("dry run: nothing written")
        return {"changes": changes, "recompute_float64": recompute_report, "written": False}

    if not original_path.exists():
        shutil.copy2(stats_path, original_path)
        print(f"  saved the original as {original_path}")
    previous = stats_path.read_bytes()
    tmp = stats_path.with_suffix(".json.tmp")
    tmp.write_text(_dump(stats))
    os.replace(tmp, stats_path)
    try:
        method = verify(root, stats, verify_mode)
    except Exception:
        stats_path.write_bytes(previous)           # leave the dataset as it was
        raise

    record = {
        "tool": "scripts/dataset/override_norm_stats.py",
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_root": str(root.resolve()),
        "command": list(argv) if argv is not None else None,
        "original_file": f"meta/{ORIGINAL_NAME}",
        "original_sha256": sha256_file(original_path),
        "new_sha256": sha256_file(stats_path),
        "tolerance": tol,
        "recompute_float64": recompute_report,
        "copy_from": provenance,
        "changes": changes,
        "verified_with": method,
    }
    (meta / OVERRIDE_NAME).write_text(json.dumps(record, indent=2) + "\n")
    print(f"written {stats_path} ({len(changes)} value(s) changed"
          f"{', float64 recompute' if recompute_report else ''}); verified with {method}; "
          f"provenance in meta/{OVERRIDE_NAME}")
    return record


def restore(root: Path) -> None:
    meta = Path(root) / "meta"
    original = meta / ORIGINAL_NAME
    if not original.exists():
        raise OverrideError(f"{original} not found: nothing to restore")
    shutil.copy2(original, meta / STATS_NAME)
    original.unlink()
    (meta / OVERRIDE_NAME).unlink(missing_ok=True)
    print(f"restored {meta / STATS_NAME} from {ORIGINAL_NAME}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="local LeRobot v3 dataset root (the folder that contains meta/)")
    p.add_argument("--set", dest="sets", nargs=4, action="append", default=[],
                   metavar=("FEATURE", "INDEX", "OLD_STD", "NEW_STD"),
                   help="replace one std, refusing unless the current value is OLD_STD")
    p.add_argument("--set-mean", dest="set_means", nargs=4, action="append", default=[],
                   metavar=("FEATURE", "INDEX", "OLD_MEAN", "NEW_MEAN"), help="same, on the mean")
    p.add_argument("--copy-from", metavar="REF",
                   help="reference dataset root (or a stats.json file) to copy the std from")
    p.add_argument("--dims", type=_parse_dims, action="append", default=[], metavar="FEATURE:I[,J]",
                   help="with --copy-from: which dimensions to copy")
    p.add_argument("--with-mean", action="store_true", help="with --copy-from: copy the mean as well")
    p.add_argument("--floor", dest="floors", nargs=3, action="append", default=[],
                   metavar=("FEATURE", "INDEX", "MIN_STD"), help="std = max(std, MIN_STD)")
    p.add_argument("--wrist-floor", dest="wrist_floor", action="store_true",
                   help="floor the j4/j6 std (state and action, index 3 and 5) at the reference values; "
                        "refuses unless meta/info.json names them joint_4.pos and joint_6.pos")
    p.add_argument("--expect", dest="expects", nargs=3, action="append", default=[],
                   metavar=("FEATURE", "INDEX", "OLD_STD"),
                   help="with --copy-from/--floor: refuse unless the current std is OLD_STD")
    p.add_argument("--recompute-float64", action="store_true",
                   help="recompute the statistics of --features from data/**/*.parquet in float64")
    p.add_argument("--features", nargs="+",
                   help="features for --recompute-float64 (default: every numeric vector feature)")
    p.add_argument("--tol", type=float, default=DEFAULT_TOL,
                   help=f"absolute tolerance on the expected old values (default {DEFAULT_TOL})")
    p.add_argument("--verify", choices=("auto", "lerobot", "json"), default="auto",
                   help="how to read the result back (auto: LeRobot when possible, else JSON)")
    p.add_argument("--allow-name-mismatch", action="store_true",
                   help="with --copy-from: copy even if the feature names at that index differ")
    p.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    p.add_argument("--restore", action="store_true",
                   help="put meta/stats_original.json back as meta/stats.json and stop")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.restore:
            restore(Path(args.root))
            return 0
        run(Path(args.root),
            sets=[(f, int(i), float(o), float(n)) for f, i, o, n in args.sets],
            set_means=[(f, int(i), float(o), float(n)) for f, i, o, n in args.set_means],
            copy_from=args.copy_from, dims=args.dims, with_mean=args.with_mean,
            floors=[(f, int(i), float(v)) for f, i, v in args.floors],
            expects=[(f, int(i), float(o)) for f, i, o in args.expects],
            recompute=args.recompute_float64, features=args.features, tol=args.tol,
            dry_run=args.dry_run, verify_mode=args.verify,
            allow_name_mismatch=args.allow_name_mismatch, wrist_floor=args.wrist_floor,
            argv=sys.argv if argv is None else ["override_norm_stats.py", *argv])
    except OverrideError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
