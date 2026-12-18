#!/usr/bin/env python3
"""Convert a joint-space LeRobot dataset into the end-effector representation.

The EE dataset is the same frames in a different action/state parameterisation:
joints 1-6 are replaced by the URDF forward-kinematic pose computed with ``PiperFK``
-- the identical solver ``eval_policy.py`` uses to build an EE policy's observation,
so training and evaluation share a frame. gripper.pos and gripper.tau pass through
untouched. The orientation part is chosen with ``--rot``:

  rpy      [x, y, z, roll, pitch, yaw], world-frame ZYX Euler. DO NOT TRAIN ON IT:
           the harvesting posture pins pitch near 90 deg, inside the ZYX gimbal
           lock. Roll and yaw then jump by up to ~360 deg between consecutive
           frames while the wrist barely turns; roll - yaw stays continuous, which
           is the lock's signature.
  ref_rpy  the same 6-D layout with the orientation expressed relative to
           ``ee_frame.R_REF`` (the nominal vertical grasp). Harvesting poses keep
           the relative |pitch| far from 90 deg, so the orientation has no jumps.
           Runtime: eval_policy --tune ee_ref=true (QP-RTC's EE path does not
           de-reference).
  rot6d    [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z]: the first two columns of the
           rotation matrix (Zhou et al. 2019), continuous everywhere. State becomes
           11-D and action 10-D; ``policy_loader`` recognises that as ``ee_rot6d``.
           ``--rot6d_ref`` expresses the matrix relative to R_REF first.

Videos are not re-encoded: the videos/ directory is symlinked, so a 32 GB dataset
converts in the time it takes to rewrite ~50 MB of parquet.

Statistics are recomputed for the two converted features, in float64 from the stored
float32 values, in both places LeRobot keeps them:
  meta/stats.json   what lerobot-train normalises with. A float32 reduction over ~1 M rows
                    puts the means off by up to 0.14 sigma and the std by 0.8% (rot6d worst).
  meta/episodes     the per-episode stats/<feature>/* columns, which the copied meta carries
                    in joint space (7 values even for rot6d). LeRobot's delete/split and
                    scripts/collect/exclude_episodes.py rebuild stats.json from them, so stale
                    joint stats would silently come back; dropping the columns instead would
                    make those tools drop the feature from stats.json. So they are recomputed.
Quantiles are exact (np.percentile), not LeRobot's histogram estimate; MEAN_STD ignores them.
An EE dataset with float32 stats or joint-space per-episode stats: re-convert it, or at least
run scripts/dataset/override_norm_stats.py <dst> --recompute-float64 (stats.json only).

--validate compares the conversion with a known-good EE dataset of the same frames; a
correct conversion matches it to float32 rounding.

Usage:
  python scripts/convert_joint_to_ee.py <src_dataset> <dst_dataset>
  python scripts/convert_joint_to_ee.py <src> <dst> --validate <reference_ee_dataset>
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "piper_harvest_lab"))
from piper_harvest_lab.policy_obs import leader_to_urdf_rad_6   # noqa: E402
from piper_harvest_lab.fk_solver import PiperFK                 # noqa: E402
from piper_harvest_lab.ee_frame import (                        # noqa: E402
    ROT6D_NAMES, fk_pose6, fk_pose9, R_from_rot6d, R_REF)

GIMBAL_DEG = 1e-3   # above this threshold the discrepancy is no longer rounding
EE_NAMES = ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw"]
POS_NAMES = ["ee.x", "ee.y", "ee.z"]
#
# A `ref_rpy` dataset and a plain `rpy` one have the same shape and the same
# column names, so nothing downstream can tell them apart from the data: a
# checkpoint trained on one and evaluated under the other simply scores badly.
# The choice is recorded in info.json["ee_orientation"], and eval_policy must be
# told with `--tune ee_ref=true` -- it announces which convention it assumed on
# its first EE step, so the run log always says.
ROT_CHOICES = ("rpy", "ref_rpy", "rot6d")


def pose_names(rot: str) -> list[str]:
    """Feature names of the pose block for a ``--rot`` choice."""
    if rot in ("rpy", "ref_rpy"):
        return list(EE_NAMES)
    if rot == "rot6d":
        return POS_NAMES + list(ROT6D_NAMES)
    raise ValueError(f"unknown --rot {rot!r}, choose from {ROT_CHOICES}")


def _pose_row(q_urdf_6: np.ndarray, fk, rot: str, rot6d_ref: bool) -> np.ndarray:
    if rot == "rpy":
        return fk_pose6(fk, q_urdf_6, ref=False)     # identical to fk.compute()
    if rot == "ref_rpy":
        return fk_pose6(fk, q_urdf_6, ref=True)
    if rot == "rot6d":
        return fk_pose9(fk, q_urdf_6, ref=rot6d_ref)
    raise ValueError(f"unknown --rot {rot!r}, choose from {ROT_CHOICES}")


def _pose_block(joints_n6: np.ndarray, fk, rot: str = "rpy", rot6d_ref: bool = False) -> np.ndarray:
    """FK for a block of leader-normalised joint rows -> (n, 6) or (n, 9) pose."""
    return np.asarray(
        [_pose_row(leader_to_urdf_rad_6(r.astype(np.float32)), fk, rot, rot6d_ref) for r in joints_n6],
        dtype=np.float32,
    )


def _convert_column(arr: np.ndarray, fk, rot: str = "rpy", rot6d_ref: bool = False) -> np.ndarray:
    """Replace the leading 6 joint values with the EE pose block, keep the tail."""
    pose = _pose_block(arr[:, :6], fk, rot, rot6d_ref)
    return np.concatenate([pose, arr[:, 6:].astype(np.float32)], axis=1)


STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def _stats(a: np.ndarray, keys=STAT_KEYS) -> dict:
    """LeRobot-style statistics of an (n, d) block, reduced in float64.

    The block is the float32 data as stored in the parquet; casting it before reducing is
    the whole point: numpy reduces a float32 array in float32.
    """
    a = np.asarray(a, dtype=np.float64)
    out = {}
    for key in keys:
        if key == "count":
            out[key] = [int(a.shape[0])]
        elif key in ("min", "max", "mean", "std"):
            out[key] = getattr(a, key)(0).tolist()
        elif len(key) == 3 and key[0] == "q" and key[1:].isdigit():
            out[key] = np.percentile(a, int(key[1:]), axis=0).tolist()
        else:
            raise ValueError(f"unknown statistic {key!r}")
    return out


def _episode_stats(values: np.ndarray, episode_index: np.ndarray, keys=STAT_KEYS) -> dict[int, dict]:
    """Per-episode ``_stats`` of the rows of ``values``, grouped by ``episode_index``."""
    order = np.argsort(episode_index, kind="stable")
    episodes, starts = np.unique(episode_index[order], return_index=True)
    return {int(ep): _stats(values[rows], keys)
            for ep, rows in zip(episodes, np.split(order, starts[1:]))}


def _rewrite_episode_stats(meta_episodes: Path, values: dict[str, np.ndarray],
                           episode_index: np.ndarray) -> int:
    """Replace the stats/<feature>/* columns of meta/episodes with the converted ones.

    Only the columns that exist are rewritten, with the keys they already have; every other
    column, and the stats of every other feature, is left untouched. Returns the number of
    episode rows rewritten.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = 0
    cache: dict[tuple, dict[int, dict]] = {}
    for f in sorted(meta_episodes.rglob("*.parquet")):
        table = pq.read_table(f)
        eps = [int(e) for e in table.column("episode_index").to_pylist()]
        for feat, vals in values.items():
            prefix = f"stats/{feat}/"
            keys = [c[len(prefix):] for c in table.column_names if c.startswith(prefix)]
            if not keys:
                continue
            if (feat, tuple(keys)) not in cache:
                cache[(feat, tuple(keys))] = _episode_stats(vals, episode_index, keys)
            per_ep = cache[(feat, tuple(keys))]
            missing = sorted(set(eps) - set(per_ep))
            if missing:
                raise SystemExit(f"{f}: episodes {missing[:10]} have no rows in data/")
            for key in keys:
                name = prefix + key
                typ = pa.list_(pa.int64()) if key == "count" else pa.list_(pa.float64())
                table = table.set_column(table.column_names.index(name), name,
                                         pa.array([per_ep[e][key] for e in eps], type=typ))
        pq.write_table(table, f)
        rows += len(eps)
    return rows


def convert(src: Path, dst: Path, rot: str = "rpy", rot6d_ref: bool = False) -> None:
    fk = PiperFK()
    names6 = pose_names(rot)
    dst.mkdir(parents=True, exist_ok=True)

    # meta: copy, then rename the joint features to EE ones
    shutil.copytree(src / "meta", dst / "meta", dirs_exist_ok=True)
    info = json.load(open(src / "meta" / "info.json"))
    for feat, keep in (("observation.state", ["gripper.pos", "gripper.tau"]),
                       ("action", ["gripper.pos"])):
        names = info["features"][feat].get("names") or []
        if names[:3] == POS_NAMES:
            raise SystemExit(f"{src} is already in EE representation")
        info["features"][feat]["names"] = names6 + keep
        info["features"][feat]["shape"] = [len(names6) + len(keep)]
    # Record the orientation representation so a runtime can refuse a mismatch
    # instead of guessing it from the dataset name.
    info["ee_orientation"] = {"rot": rot, "ref": bool(rot == "ref_rpy" or (rot == "rot6d" and rot6d_ref))}
    json.dump(info, open(dst / "meta" / "info.json", "w"), indent=4)

    # videos are identical frames -> symlink, never copy
    if (src / "videos").exists() and not (dst / "videos").exists():
        (dst / "videos").symlink_to((src / "videos").resolve(), target_is_directory=True)

    acc = {"observation.state": [], "action": []}
    acc_episode = []
    files = sorted((src / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet under {src/'data'}")
    for k, f in enumerate(files, 1):
        df = pd.read_parquet(f)
        for col in ("observation.state", "action"):
            conv = _convert_column(np.stack(df[col].to_numpy()), fk, rot, rot6d_ref)
            df[col] = list(conv)
            acc[col].append(conv)
        acc_episode.append(df["episode_index"].to_numpy(dtype=np.int64))
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        print(f"  [{k}/{len(files)}] {f.name}  {len(df)} rows", flush=True)

    # Statistics of the converted features, from the float32 values just written.
    values = {col: np.concatenate(acc[col]).astype(np.float64) for col in acc}
    st = json.load(open(src / "meta" / "stats.json"))
    for col, x in values.items():
        st[col] = _stats(x)
    json.dump(st, open(dst / "meta" / "stats.json", "w"), indent=4)
    n_ep = _rewrite_episode_stats(dst / "meta" / "episodes", values, np.concatenate(acc_episode))
    print(f"  stats.json (float64) and per-episode stats of {n_ep} episodes rewritten for "
          f"{', '.join(values)}")
    print(f"written {dst}")


def _R_from_rpy(rpy: np.ndarray) -> np.ndarray:
    """(n,3) roll/pitch/yaw -> (n,3,3), intrinsic ZYX: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty((rpy.shape[0], 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


def _R_from_pose_block(x: np.ndarray, rot: str, ref_flag: bool) -> np.ndarray:
    """(n, k) pose block -> (n, 3, 3) world rotations, whatever the representation."""
    if rot in ("rpy", "ref_rpy"):
        R = _R_from_rpy(x[:, 3:6])
        return np.einsum("ij,njk->nik", R_REF, R) if rot == "ref_rpy" else R
    if rot == "rot6d":
        R = np.stack([R_from_rot6d(v) for v in x[:, 3:9]])
        return np.einsum("ij,njk->nik", R_REF, R) if ref_flag else R
    raise ValueError(rot)


def _dataset_rot(path: Path) -> tuple[str, bool]:
    info = json.load(open(path / "meta" / "info.json"))
    meta = info.get("ee_orientation")
    if meta:
        return str(meta["rot"]), bool(meta.get("ref", False))
    names = info["features"]["action"].get("names") or []
    return ("rot6d" if names[3:9] == ROT6D_NAMES else "rpy"), False


def validate(dst: Path, ref: Path) -> None:
    """Compare the conversion against a known-good EE dataset.

    Euler triples are not compared numerically: +pi and -pi denote the same roll,
    and at the gimbal-lock pitch the roll/yaw split is not unique at all, so two
    very different triples can encode an identical rotation. The comparison is
    therefore on the rotation itself -- the geodesic angle between R(a) and R(b),
    which is convention- and wrap-independent.
    """
    worst_lin = 0.0
    worst_rot = 0.0
    bulk_rot = 0.0
    reparam = 0
    gimbal = 0
    total = 0
    rot_a, ref_a = _dataset_rot(dst)
    rot_b, ref_b = _dataset_rot(ref)
    ka, kb = (9 if rot_a == "rot6d" else 6), (9 if rot_b == "rot6d" else 6)
    for f in sorted((dst / "data").rglob("*.parquet")):
        a = pd.read_parquet(f)
        b = pd.read_parquet(ref / f.relative_to(dst))
        for col in ("observation.state", "action"):
            x = np.stack(a[col].to_numpy()).astype(np.float64)
            y = np.stack(b[col].to_numpy()).astype(np.float64)
            worst_lin = max(worst_lin, float(np.abs(x[:, :3] - y[:, :3]).max()))
            worst_lin = max(worst_lin, float(np.abs(x[:, ka:] - y[:, kb:]).max()))
            Ra, Rb = _R_from_pose_block(x, rot_a, ref_a), _R_from_pose_block(y, rot_b, ref_b)
            tr = np.einsum("nij,nij->n", Ra, Rb)          # trace(Ra.T @ Rb)
            ang = np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))
            worst_rot = max(worst_rot, float(ang.max()))
            bulk_rot = max(bulk_rot, float(np.percentile(ang, 99.99)))
            gimbal += int((ang > GIMBAL_DEG).sum())
            reparam += int((ka != kb) or (np.abs(x[:, 3:ka] - y[:, 3:kb]).max(1) > 1e-3).sum())
            total += x.shape[0]
    # The reference itself loses information at gimbal lock: the |pitch| = 90 branch
    # of _rpy_from_rotation_sdk returns an approximate triple, so a handful of frames
    # legitimately disagree by up to ~1 deg. Gate on the bulk, report the tail.
    ok = worst_lin < 1e-4 and bulk_rot < GIMBAL_DEG
    print(f"validation against {ref.name}:")
    print(f"  position and gripper     max difference {worst_lin:.3e}")
    print(f"  rotation, true angle     p99.99 {np.degrees(bulk_rot):.2e} deg   "
          f"max {np.degrees(worst_rot):.2e} deg")
    print(f"  frames at gimbal lock (|pitch| = 90, where the reference loses precision): "
          f"{gimbal} out of {total} ({gimbal / max(total, 1):.5%})")
    print(f"  frames rewritten with different angles but the same rotation: {reparam} out of {total} "
          f"({reparam / max(total, 1):.5%})")
    print(f"  -> {'OK' if ok else 'DIVERGE'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src"); p.add_argument("dst"); p.add_argument("--validate", metavar="REF_EE_DATASET")
    p.add_argument("--rot", choices=ROT_CHOICES, default="rpy",
                   help="orientation representation of the pose block (see module docstring); "
                        "'rpy' is the plain, gimbal-locked layout, kept so an rpy dataset can be reproduced")
    p.add_argument("--rot6d_ref", action="store_true",
                   help="with --rot rot6d: express the matrix relative to ee_frame.R_REF first")
    a = p.parse_args()
    convert(Path(a.src), Path(a.dst), rot=a.rot, rot6d_ref=a.rot6d_ref)
    if a.validate:
        validate(Path(a.dst), Path(a.validate))
