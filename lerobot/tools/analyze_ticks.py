#!/usr/bin/env python
"""Analyze the per-tick log of a run (ticks.npz + gpu.csv + chunk_*.npz in the dump directory).

    python tools/analyze_ticks.py outputs/<dump_dir>

It uses real clocks (monotonic per tick, wall clock for the GPU), not index/fps:
  1. loop: real rate and late ticks;
  2. pauses: ticks without a command (empty queue), their length, and the GPU state at that time;
  3. inference: time per chunk;
  4. CAN feedback: age of the joint reading;
  5. commands: zero steps while moving, and whether they fall on a chunk change.
Read only: it does not import LeRobot and does not touch the hardware.
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import sys
from pathlib import Path

import numpy as np

# Piper pct scale (dataset limits, signed dataset frame), to convert to degrees.
LIM = np.array([(-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-180, 180)], float)
SIGN = np.array([-1, 1, 1, -1, 1, -1])
LO = np.where(SIGN > 0, LIM[:, 0], -LIM[:, 1])
HI = np.where(SIGN > 0, LIM[:, 1], -LIM[:, 0])


def pct_to_deg(p: np.ndarray) -> np.ndarray:
    return LO + (p[:, :6] + 100.0) / 200.0 * (HI - LO)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) intervals of consecutive True values."""
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def load_gpu(path: Path):
    if not path.exists():
        return None
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("timestamp"):
                continue
            try:
                t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                rows.append(
                    (t, float(r[1]), float(r[2]), r[3].strip(), float(r[4]), float(r[5]), r[6].strip())
                )
            except (ValueError, IndexError):
                continue
    if not rows:
        return None
    cols = list(zip(*rows, strict=False))
    return {
        "t": np.array(cols[0]),
        "util": np.array(cols[1]),
        "clock": np.array(cols[2]),
        "pstate": np.array(cols[3]),
        "temp": np.array(cols[4]),
        "power": np.array(cols[5]),
        "throttle": np.array(cols[6]),
    }


def gpu_window(g, t0: float, t1: float) -> str:
    if g is None:
        return "GPU: -"
    w = (g["t"] >= t0) & (g["t"] <= t1)
    if not w.any():
        return "GPU: no samples"
    return (
        f"GPU clock {g['clock'][w].min():.0f}-{g['clock'][w].max():.0f} MHz, "
        f"{'/'.join(sorted(set(g['pstate'][w])))}, {g['temp'][w].max():.0f} °C, "
        f"throttle {'/'.join(sorted(set(g['throttle'][w])))}"
    )


def main(d: Path) -> None:
    z = np.load(d / "ticks.npz")
    fps = float(z["fps"])
    t, tw, hold = z["t_mono"], z["t_wall"], z["hold"].astype(bool)
    merges, act, obs, age = z["merges"], z["action"], z["obs"], z["feedback_age_s"]
    n = len(t)
    print(f"== {d.name}: {n} ticks in {t[-1] - t[0]:.1f} s, set fps {fps:.0f}")

    # 1) loop
    dts = np.diff(t)
    late = dts > 1.5 / fps
    print(
        f"loop: real rate {1 / np.median(dts):.1f} Hz | dt p99 {np.percentile(dts, 99) * 1000:.0f} ms, "
        f"max {dts.max() * 1000:.0f} ms | late ticks (>1.5 periods) {late.sum()}"
    )

    # 2) pauses (start-up excluded, before the first command)
    first_cmd = int(np.argmax(~hold)) if (~hold).any() else n
    g = load_gpu(d / "gpu.csv")
    pauses = [(a, b) for a, b in runs(hold) if a >= first_cmd]
    print(
        f"start-up: {first_cmd} ticks without a command ({(t[first_cmd] - t[0]) if first_cmd < n else 0:.2f} s, first inference)"
    )
    print(f"empty-queue pauses after start-up: {len(pauses)} | total ticks {sum(b - a for a, b in pauses)}")
    for a, b in pauses[:20]:
        end = t[b] if b < n else t[-1]
        print(
            f"   t={t[a] - t[0]:6.1f} s: {b - a:2d} ticks = {(end - t[a]) * 1000:4.0f} ms "
            f"(chunk {merges[a]}) | {gpu_window(g, tw[a] - 1.0, tw[min(b, n - 1)])}"
        )

    # 3) inference
    chunks = sorted(glob.glob(str(d / "chunk_*.npz")))
    inf = np.array([float(c["inference_s"]) for c in map(np.load, chunks) if "inference_s" in c.files])
    if len(inf) > 1:
        print(
            f"inference: {len(inf)} | first {inf[0]:.2f} s | then median {np.median(inf[1:]):.2f} "
            f"p90 {np.percentile(inf[1:], 90):.2f} max {inf[1:].max():.2f} s"
        )
    elif chunks:  # qp_sync saves no times: it infers inside the loop, so every inference is a late tick
        slow = dts[late]
        print(
            f"inference: {len(chunks)} chunks, times not saved (qp_sync) | loop stalls {late.sum()}, "
            f"median {np.median(slow) * 1000 if len(slow) else 0:.0f} ms, max {dts.max() * 1000:.0f} ms"
        )

    # 4) CAN feedback
    a_ok = age[np.isfinite(age)]
    if len(a_ok):
        print(
            f"CAN feedback: median age {np.median(a_ok) * 1000:.1f} ms, p99 {np.percentile(a_ok, 99) * 1000:.1f}, "
            f"max {a_ok.max() * 1000:.1f} ms | readings older than one period: {(a_ok > 1 / fps).sum()}"
        )
    else:
        print("CAN feedback: not recorded by this robot")

    # 5) commands on real clocks: zero steps while moving, and chunk changes
    cmd_idx = np.where(~hold)[0]
    q = pct_to_deg(act[cmd_idx])
    tc = t[cmd_idx]
    v = np.abs(np.diff(q, axis=0)) / np.diff(tc)[:, None]  # °/s per joint, real dt
    null = [
        i
        for i in range(1, len(v) - 1)
        for j in range(6)
        if v[i, j] < 1 and v[i - 1, j] > 30 and v[i + 1, j] > 30
    ]
    m = merges[cmd_idx]
    seam_ticks = set(np.where(np.diff(m) > 0)[0] + 1)
    on_seam = sum(1 for i in null if any(abs(i + 1 - s) <= 1 for s in seam_ticks))
    print(
        f"commands: {len(cmd_idx)} | joint still for 1 tick while moving (>30 °/s before and after): {len(null)} "
        f"(on a chunk change ±1: {on_seam}) | chunk changes {len(seam_ticks)}"
    )

    # measured motion on real clocks (fresh readings only)
    qo = pct_to_deg(obs)
    fresh = ~np.isfinite(age) | (age < 1 / fps)
    k = np.where(fresh)[0]
    vo = np.linalg.norm(np.diff(qo[k], axis=0), axis=1) / np.diff(t[k])
    print(
        f"measured (real dt, {len(k)} fresh readings): speed p50 {np.percentile(vo, 50):.0f} "
        f"p95 {np.percentile(vo, 95):.0f} max {vo.max():.0f} °/s (norm over joints)"
    )
    if g is not None:
        w = (g["t"] >= tw[0]) & (g["t"] <= tw[-1])
        if w.any():
            print(
                f"GPU during the run: median clock {np.median(g['clock'][w]):.0f} MHz min {g['clock'][w].min():.0f}, "
                f"max temp {g['temp'][w].max():.0f} °C, states {sorted(set(g['pstate'][w]))}, "
                f"throttle {sorted(set(g['throttle'][w]))}"
            )


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["."]:
        main(Path(arg).expanduser())
