"""Plot QP-RTC chunk dumps + executed action trajectory from a sim run.

Inputs:
  --rtc_dump_dir DIR : dir with chunk_000.npz, chunk_001.npz, ... (from
                       --rtc_dump_dir on eval_policy.py)
  --exec_log    PATH : actions.npz from --log_actions (per-step command_q +
                       realized_q records)
  --out_dir     DIR  : output directory for plots

For each dump, plots per-joint by default:
  - post-smooth processed (= queued, bold red)
  - executed command overlay, when --exec_log is supplied
  - delay marker/span

Also writes overlap.png by default: a global-time plot with multiple QP chunks
shifted by idx_before/delay_ticks so old/new overlap is visible.

Use --show_raw and/or --show_pre for denser smoother-debug plots.

If exec_log is supplied, overlays the actually-executed command_q (sim space,
converted back to leader-pct) on the timeline so you can see which slice of
the chunk made it to env.step before the next inference replaced the queue.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


JOINT_NAMES = [f"j{i+1}" for i in range(6)]


def load_chunk(path: Path) -> dict:
    """Load one chunk .npz and return a normalized dict.

    Engine writes: original, processed, delay, latency, [processed_pre_smooth,
    q_anchor_deg, ...].
    """
    blob = np.load(path, allow_pickle=True)
    out = {}
    for k in blob.files:
        v = blob[k]
        # squeeze batch dim if present
        if v.ndim == 3 and v.shape[0] == 1:
            v = v[0]
        out[k] = v
    return out


def _scalar_int(value, default: int = 0) -> int:
    if value is None:
        return default
    return int(np.asarray(value).reshape(()))


def _chunk_delay(chunk_data: dict) -> int:
    return _scalar_int(chunk_data.get("delay_ticks", chunk_data.get("delay", 0)))


def _chunk_idx_before(chunk_data: dict) -> int:
    return _scalar_int(chunk_data.get("idx_before", 0))


def compute_chunk_starts(chunks: list[dict]) -> np.ndarray:
    """Return global trigger-time offset for each chunk.

    ``idx_before`` is measured from the previous merge. Chunk 0 is placed at
    ``-delay`` so its first executable point, ``chunk[delay]``, lands at
    global tick 0.
    """
    if not chunks:
        return np.zeros(0, dtype=np.int64)

    starts = np.zeros(len(chunks), dtype=np.int64)
    starts[0] = -_chunk_delay(chunks[0])
    for i in range(1, len(chunks)):
        starts[i] = starts[i - 1] + _chunk_delay(chunks[i - 1]) + _chunk_idx_before(chunks[i])
    return starts


def plot_chunk(
    chunk_data: dict,
    out_path: Path,
    exec_traj: np.ndarray | None,
    chunk_idx: int,
    label: str,
    *,
    show_raw: bool = False,
    show_pre: bool = False,
    show_exec: bool = True,
):
    """One compact figure per chunk, 6 subplots (joint 1..6)."""
    del chunk_idx
    raw = chunk_data.get("original")
    pre = chunk_data.get("processed_pre_smooth")
    post = chunk_data.get("processed")
    delay_val = _chunk_delay(chunk_data)
    if post is None:
        return

    n_joints = 6
    fig, axes = plt.subplots(n_joints, 1, figsize=(12, 1.45 * n_joints), sharex=True)
    if n_joints == 1:
        axes = [axes]
    T = post.shape[0]
    x = np.arange(T)
    exec_x = np.arange(exec_traj.shape[0]) if exec_traj is not None else None
    for j, ax in enumerate(axes):
        if show_raw and raw is not None:
            ax.plot(
                x,
                raw[:, j],
                color="0.45",
                linestyle="--",
                alpha=0.35,
                linewidth=0.8,
                label="raw" if j == 0 else None,
            )
        if show_pre and pre is not None:
            ax.plot(
                x,
                pre[:, j],
                color="tab:blue",
                alpha=0.35,
                linewidth=0.9,
                label="pre-QP" if j == 0 else None,
            )
        ax.plot(x, post[:, j], color="tab:red", linewidth=1.9, label="QP queued" if j == 0 else None)
        if show_exec and exec_traj is not None and exec_traj.shape[0] > 0:
            ax.plot(
                exec_x,
                exec_traj[:, j],
                color="tab:green",
                linestyle="--",
                linewidth=2.25,
                alpha=0.9,
                label="executed" if j == 0 else None,
            )
        if 0 <= delay_val < T:
            ax.plot(
                delay_val,
                post[delay_val, j],
                marker="o",
                color="orange",
                markersize=3.5,
                label=f"delay={delay_val}" if j == 0 else None,
            )
        ax.axvline(delay_val, color="orange", linestyle=":", alpha=0.45, linewidth=0.9)
        ax.axvspan(-0.5, delay_val - 0.5, color="orange", alpha=0.06)
        ax.set_ylabel(JOINT_NAMES[j])
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.set_title(label)
            ax.legend(loc="upper right", fontsize=7, ncol=4)
    axes[-1].set_xlabel("chunk-local step")
    plt.tight_layout()
    plt.savefig(out_path, dpi=90)
    plt.close(fig)


def plot_overlap(
    chunks: list[dict],
    starts: np.ndarray,
    out_path: Path,
    exec_traj: np.ndarray | None,
    *,
    show_raw: bool = False,
    show_pre: bool = False,
    show_exec: bool = True,
) -> None:
    """Global-time plot with several chunks overlaid."""
    if len(chunks) < 2:
        return

    n_joints = 6
    fig, axes = plt.subplots(n_joints, 1, figsize=(13, 1.55 * n_joints), sharex=True)
    if n_joints == 1:
        axes = [axes]

    cmap = plt.get_cmap("tab20")
    min_x = 0
    max_x = 0
    for i, (chunk, start) in enumerate(zip(chunks, starts)):
        post = chunk.get("processed")
        if post is None:
            continue
        T = post.shape[0]
        delay = _chunk_delay(chunk)
        x = start + np.arange(T)
        min_x = min(min_x, int(x[0]))
        max_x = max(max_x, int(x[-1]))
        color = cmap(i % 20)
        raw = chunk.get("original")
        pre = chunk.get("processed_pre_smooth")
        first_exec_x = start + delay
        marker_idx = min(max(delay, 0), T - 1)

        for j, ax in enumerate(axes):
            if show_raw and raw is not None:
                ax.plot(x, raw[:, j], color=color, linestyle="--", alpha=0.14, linewidth=0.65, zorder=2)
            if show_pre and pre is not None:
                ax.plot(x, pre[:, j], color=color, linestyle=":", alpha=0.20, linewidth=0.75, zorder=2)
            ax.plot(x, post[:, j], color=color, alpha=0.82, linewidth=1.18, zorder=3)
            if 0 <= delay < T:
                ax.plot(first_exec_x, post[delay, j], marker="o", color=color, markersize=2.8, alpha=0.9, zorder=4)
            ax.axvline(first_exec_x, color=color, linestyle=":", alpha=0.14, linewidth=0.8, zorder=1.5)
            if j == 0:
                ax.text(
                    first_exec_x,
                    post[marker_idx, j],
                    f"c{i:02d}",
                    fontsize=6,
                    color=color,
                    ha="left",
                    va="bottom",
                    alpha=0.85,
                    zorder=5,
                )

    if show_exec and exec_traj is not None and exec_traj.shape[0] > 0:
        exec_start = max(0, min_x)
        exec_end = min(max_x + 1, exec_traj.shape[0])
        if exec_start < exec_end:
            exec_x = np.arange(exec_start, exec_end)
            exec_window = exec_traj[exec_start:exec_end]
            for j, ax in enumerate(axes):
                ax.plot(
                    exec_x,
                    exec_window[:, j],
                    color="0.10",
                    linestyle="--",
                    linewidth=2.15,
                    alpha=0.78,
                    zorder=6,
                    label="executed" if j == 0 else None,
                )

    for j, ax in enumerate(axes):
        ax.set_ylabel(JOINT_NAMES[j])
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.set_title("global chunk overlap | colored=QP chunks | dashed black=executed")
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("global env tick")
    axes[-1].set_xlim(min_x - 1, max_x + 1)
    plt.tight_layout()
    plt.savefig(out_path, dpi=95)
    plt.close(fig)


def _span(ax, x0: float, x1: float, color: str, alpha: float) -> None:
    if x1 > x0:
        ax.axvspan(x0 - 0.5, x1 - 0.5, color=color, alpha=alpha, linewidth=0, zorder=0)


def plot_transition_zoom(
    chunks: list[dict],
    starts: np.ndarray,
    out_path: Path,
    transition_idx: int,
    exec_traj: np.ndarray | None,
    *,
    exec_horizon: int,
    show_exec: bool = True,
) -> dict | None:
    """Zoom one old->new chunk transition on global env ticks."""
    old_i = transition_idx
    new_i = transition_idx + 1
    if new_i >= len(chunks):
        return None

    old = chunks[old_i]
    new = chunks[new_i]
    old_post = old.get("processed")
    new_post = new.get("processed")
    if old_post is None or new_post is None:
        return None

    old_start = int(starts[old_i])
    new_start = int(starts[new_i])
    old_delay = _chunk_delay(old)
    new_delay = _chunk_delay(new)
    idx_before = _chunk_idx_before(new)
    runtime_blend_applied = _scalar_int(new.get("runtime_blend_applied", 0))

    old_first_exec = old_start + old_delay
    trigger = new_start
    switch = new_start + new_delay
    prefix_steps = max(int(exec_horizon) - new_delay, 0)
    prefix_end = switch + prefix_steps
    next_trigger = int(starts[new_i + 1]) if new_i + 1 < len(starts) else None
    pure_new_end = next_trigger if next_trigger is not None else prefix_end

    active_before_trigger = max(trigger - old_first_exec, 0)
    freeze_steps = max(switch - trigger, 0)
    pure_new_steps = max(pure_new_end - prefix_end, 0)

    x_min = min(old_first_exec, trigger) - 3
    x_max = max(prefix_end, pure_new_end, switch + 1) + 3

    old_x = old_start + np.arange(old_post.shape[0])
    new_x = new_start + np.arange(new_post.shape[0])
    old_mask = (old_x >= x_min) & (old_x <= x_max)
    new_mask = (new_x >= x_min) & (new_x <= x_max)

    fig, axes = plt.subplots(6, 1, figsize=(13, 10.2), sharex=True)
    for j, ax in enumerate(axes):
        _span(ax, old_first_exec, trigger, "tab:green", 0.07)
        _span(ax, trigger, switch, "tab:orange", 0.13)
        _span(ax, switch, prefix_end, "tab:blue", 0.08)
        _span(ax, prefix_end, pure_new_end, "0.5", 0.07)

        if show_exec and exec_traj is not None:
            exec_start = max(0, x_min)
            exec_end = min(x_max + 1, exec_traj.shape[0])
            if exec_start < exec_end:
                exec_x = np.arange(exec_start, exec_end)
                ax.plot(
                    exec_x,
                    exec_traj[exec_start:exec_end, j],
                    color="0.05",
                    linestyle="--",
                    linewidth=2.2,
                    alpha=0.82,
                    zorder=6,
                    label="executed" if j == 0 else None,
                )

        ax.plot(
            old_x[old_mask],
            old_post[old_mask, j],
            color="tab:blue",
            linewidth=1.55,
            alpha=0.82,
            zorder=3,
            label=f"old c{old_i:02d}" if j == 0 else None,
        )
        ax.plot(
            new_x[new_mask],
            new_post[new_mask, j],
            color="tab:red",
            linewidth=1.55,
            alpha=0.82,
            zorder=4,
            label=f"new c{new_i:02d}" if j == 0 else None,
        )

        old_last_frozen_idx = switch - 1 - old_start
        if 0 <= old_last_frozen_idx < old_post.shape[0]:
            ax.plot(
                switch - 1,
                old_post[old_last_frozen_idx, j],
                marker="o",
                color="tab:blue",
                markersize=3.0,
                zorder=5,
            )
        if 0 <= new_delay < new_post.shape[0]:
            ax.plot(
                switch,
                new_post[new_delay, j],
                marker="o",
                color="tab:red",
                markersize=3.0,
                zorder=6,
            )

        ax.axvline(trigger, color="tab:orange", linestyle="--", linewidth=1.0, alpha=0.85, zorder=2)
        ax.axvline(switch, color="0.05", linestyle="-", linewidth=1.0, alpha=0.85, zorder=2)
        if next_trigger is not None:
            ax.axvline(next_trigger, color="tab:orange", linestyle=":", linewidth=1.0, alpha=0.6, zorder=2)
        ax.set_ylabel(JOINT_NAMES[j])
        ax.grid(True, alpha=0.22)

    join_label = f"blend={runtime_blend_applied}" if runtime_blend_applied > 0 else "QP anchor"
    title = (
        f"c{old_i:02d}->c{new_i:02d} | active={active_before_trigger} | freeze={freeze_steps} | "
        f"{join_label} | RTC prefix={prefix_steps} | pure-new before next trigger={pure_new_steps}"
    )
    axes[0].set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, loc="upper right", fontsize=7, ncol=3)

    y_bottom, y_top = axes[0].get_ylim()
    y_label = y_top - 0.08 * (y_top - y_bottom)
    axes[0].text(trigger, y_top, "trigger policy", color="tab:orange", fontsize=7, ha="center", va="top")
    axes[0].text(switch, y_top, "switch/new[D]", color="0.05", fontsize=7, ha="center", va="top")
    if next_trigger is not None:
        axes[0].text(next_trigger, y_top, "next trigger", color="tab:orange", fontsize=7, ha="center", va="top")
    axes[0].text((old_first_exec + trigger) / 2, y_label, f"active {active_before_trigger}",
                 color="tab:green", fontsize=7, ha="center", va="top")
    axes[0].text((trigger + switch) / 2, y_label, f"freeze old {freeze_steps}",
                 color="tab:orange", fontsize=7, ha="center", va="top")
    axes[0].text((switch + prefix_end) / 2, y_label, f"RTC prefix {prefix_steps}",
                 color="tab:blue", fontsize=7, ha="center", va="top")
    if pure_new_steps > 0:
        axes[0].text((prefix_end + pure_new_end) / 2, y_label, f"pure new {pure_new_steps}",
                     color="0.25", fontsize=7, ha="center", va="top")

    axes[-1].set_xlabel("global env tick")
    axes[-1].set_xlim(x_min, x_max)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)

    return {
        "old": old_i,
        "new": new_i,
        "active_before_trigger": active_before_trigger,
        "freeze_steps": freeze_steps,
        "prefix_steps": prefix_steps,
        "pure_new_steps": pure_new_steps,
        "trigger": trigger,
        "switch": switch,
        "next_trigger": next_trigger,
        "idx_before": idx_before,
    }


def plot_generated_transition_zoom(
    chunks: list[dict],
    starts: np.ndarray,
    out_path: Path,
    transition_idx: int,
    joint_indices: list[int],
    exec_traj: np.ndarray | None,
    *,
    exec_horizon: int,
    show_exec: bool = True,
) -> dict | None:
    """Zoom one transition showing generated pre-QP chunks vs QP chunks."""
    old_i = transition_idx
    new_i = transition_idx + 1
    if new_i >= len(chunks):
        return None

    old = chunks[old_i]
    new = chunks[new_i]
    old_post = old.get("processed")
    new_post = new.get("processed")
    old_gen = old.get("processed_pre_smooth", old.get("processed"))
    new_gen = new.get("processed_pre_smooth", new.get("processed"))
    old_pre_blend = old.get("processed_pre_runtime_blend")
    new_pre_blend = new.get("processed_pre_runtime_blend")
    runtime_blend_applied = _scalar_int(new.get("runtime_blend_applied", 0))
    if old_post is None or new_post is None or old_gen is None or new_gen is None:
        return None

    old_start = int(starts[old_i])
    new_start = int(starts[new_i])
    old_delay = _chunk_delay(old)
    new_delay = _chunk_delay(new)
    trigger = new_start
    switch = new_start + new_delay
    old_first_exec = old_start + old_delay
    prefix_steps = max(int(exec_horizon) - new_delay, 0)
    prefix_end = switch + prefix_steps
    next_trigger = int(starts[new_i + 1]) if new_i + 1 < len(starts) else None
    pure_new_end = next_trigger if next_trigger is not None else prefix_end

    x_min = min(old_first_exec, trigger) - 3
    x_max = max(prefix_end, pure_new_end, switch + 1) + 3
    old_x = old_start + np.arange(old_post.shape[0])
    new_x = new_start + np.arange(new_post.shape[0])
    old_mask = (old_x >= x_min) & (old_x <= x_max)
    new_mask = (new_x >= x_min) & (new_x <= x_max)

    fig, axes = plt.subplots(len(joint_indices), 1, figsize=(13, max(3.2, 2.7 * len(joint_indices))), sharex=True)
    if len(joint_indices) == 1:
        axes = [axes]

    pre_anchor_errors = []
    post_anchor_errors = []
    old_last_idx = switch - 1 - old_start
    for j in joint_indices:
        if 0 <= old_last_idx < old_post.shape[0] and 0 <= new_delay < new_gen.shape[0]:
            pre_anchor_errors.append(abs(float(new_gen[new_delay, j] - old_post[old_last_idx, j])))
            post_anchor_errors.append(abs(float(new_post[new_delay, j] - old_post[old_last_idx, j])))

    for ax, j in zip(axes, joint_indices):
        _span(ax, old_first_exec, trigger, "tab:green", 0.06)
        _span(ax, trigger, switch, "tab:orange", 0.12)
        _span(ax, switch, prefix_end, "tab:blue", 0.07)
        _span(ax, prefix_end, pure_new_end, "0.5", 0.06)

        if show_exec and exec_traj is not None:
            exec_start = max(0, x_min)
            exec_end = min(x_max + 1, exec_traj.shape[0])
            if exec_start < exec_end:
                exec_x = np.arange(exec_start, exec_end)
                ax.plot(
                    exec_x,
                    exec_traj[exec_start:exec_end, j],
                    color="0.05",
                    linestyle="--",
                    linewidth=2.2,
                    alpha=0.78,
                    zorder=6,
                    label="executed" if ax is axes[0] else None,
                )

        ax.plot(
            old_x[old_mask], old_gen[old_mask, j],
            color="tab:blue", linestyle="--", linewidth=1.45, alpha=0.55, zorder=2,
            label=f"old generated/pre-QP c{old_i:02d}" if ax is axes[0] else None,
        )
        ax.plot(
            new_x[new_mask], new_gen[new_mask, j],
            color="tab:red", linestyle="--", linewidth=1.45, alpha=0.55, zorder=2,
            label=f"new generated/pre-QP c{new_i:02d}" if ax is axes[0] else None,
        )
        if old_pre_blend is not None:
            ax.plot(
                old_x[old_mask], old_pre_blend[old_mask, j],
                color="tab:blue", linestyle=":", linewidth=1.25, alpha=0.65, zorder=2.5,
                label=f"old QP pre-runtime-blend c{old_i:02d}" if ax is axes[0] else None,
            )
        if new_pre_blend is not None:
            ax.plot(
                new_x[new_mask], new_pre_blend[new_mask, j],
                color="tab:red", linestyle=":", linewidth=1.25, alpha=0.65, zorder=2.5,
                label=f"new QP pre-runtime-blend c{new_i:02d}" if ax is axes[0] else None,
            )
        ax.plot(
            old_x[old_mask], old_post[old_mask, j],
            color="tab:blue", linewidth=1.7, alpha=0.90, zorder=3,
            label=f"old queued/final c{old_i:02d}" if ax is axes[0] else None,
        )
        ax.plot(
            new_x[new_mask], new_post[new_mask, j],
            color="tab:red", linewidth=1.7, alpha=0.90, zorder=4,
            label=f"new queued/final c{new_i:02d}" if ax is axes[0] else None,
        )

        if 0 <= old_last_idx < old_post.shape[0]:
            ax.plot(switch - 1, old_post[old_last_idx, j], marker="o", color="tab:blue", markersize=3.2, zorder=5)
        if 0 <= new_delay < new_gen.shape[0]:
            ax.plot(switch, new_gen[new_delay, j], marker="x", color="tab:red", markersize=4.4, zorder=6)
        if 0 <= new_delay < new_post.shape[0]:
            ax.plot(switch, new_post[new_delay, j], marker="o", color="tab:red", markersize=3.2, zorder=7)

        ax.axvline(trigger, color="tab:orange", linestyle="--", linewidth=1.0, alpha=0.85, zorder=1.5)
        ax.axvline(switch, color="0.05", linestyle="-", linewidth=1.0, alpha=0.85, zorder=1.5)
        if next_trigger is not None:
            ax.axvline(next_trigger, color="tab:orange", linestyle=":", linewidth=1.0, alpha=0.55, zorder=1.5)
        ax.set_ylabel(JOINT_NAMES[j])
        ax.grid(True, alpha=0.22)

    max_pre = max(pre_anchor_errors) if pre_anchor_errors else float("nan")
    max_post = max(post_anchor_errors) if post_anchor_errors else float("nan")
    post_err_label = "final anchor err" if runtime_blend_applied > 0 else "QP err"
    blend_label = f" | runtime blend={runtime_blend_applied}" if runtime_blend_applied > 0 else ""
    title = (
        f"gen/QP c{old_i:02d}->c{new_i:02d} | "
        f"{','.join(JOINT_NAMES[j] for j in joint_indices)} | "
        f"pre err={max_pre:.3g} pct | {post_err_label}={max_post:.3g} pct"
        f"{blend_label}"
    )
    axes[0].set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, loc="upper right", fontsize=6.5, ncol=2)

    y_bottom, y_top = axes[0].get_ylim()
    y_label = y_top - 0.08 * (y_top - y_bottom)
    axes[0].text(trigger, y_top, "trigger", color="tab:orange", fontsize=7, ha="center", va="top")
    axes[0].text(switch, y_top, "switch", color="0.05", fontsize=7, ha="center", va="top")
    axes[0].text((trigger + switch) / 2, y_label, f"old executes {switch-trigger} ticks", color="tab:orange", fontsize=7, ha="center", va="top")
    axes[0].text((switch + prefix_end) / 2, y_label, f"RTC prefix {prefix_steps}", color="tab:blue", fontsize=7, ha="center", va="top")
    if pure_new_end > prefix_end:
        axes[0].text((prefix_end + pure_new_end) / 2, y_label, f"pure new {pure_new_end-prefix_end}", color="0.25", fontsize=7, ha="center", va="top")

    axes[-1].set_xlabel("global env tick")
    axes[-1].set_xlim(x_min, x_max)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)

    return {"max_pre_anchor_err": max_pre, "max_post_anchor_err": max_post}


def sim_to_leader_pct(q_sim_8: np.ndarray, qmin_8: np.ndarray, qmax_8: np.ndarray) -> np.ndarray:
    """Invert map_leader_to_sim_logical for the 6 arm joints. Returns (N, 6)
    leader pct. Drops the 2 gripper finger joints; they use a different map.
    """
    arm_signs = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    q_arm = q_sim_8[..., :6] * arm_signs
    denom = (qmax_8[:6] - qmin_8[:6]).clip(min=1e-9)
    u = (q_arm - qmin_8[:6]) / denom
    u = np.clip(u, 0.0, 1.0)
    return u * 200.0 - 100.0


def _exec_limits_from_chunks(chunks: list[dict], qmin_default: float, qmax_default: float) -> tuple[np.ndarray, np.ndarray, str]:
    qmin_8 = np.full(8, qmin_default, dtype=np.float64)
    qmax_8 = np.full(8, qmax_default, dtype=np.float64)
    for chunk in chunks:
        limits = chunk.get("joint_limits_deg")
        if limits is None:
            continue
        limits = np.asarray(limits, dtype=np.float64)
        if limits.shape[0] >= 6 and limits.shape[1] == 2:
            qmin_8[:6] = np.deg2rad(limits[:6, 0])
            qmax_8[:6] = np.deg2rad(limits[:6, 1])
            return qmin_8, qmax_8, "chunk joint_limits_deg"
    return qmin_8, qmax_8, "--qmin/--qmax defaults"


def _load_exec_traj(args, chunks: list[dict]) -> np.ndarray | None:
    if not args.exec_log:
        return None
    try:
        log_blob = np.load(args.exec_log, allow_pickle=True)
        print(f"[PLOT] exec_log keys: {list(log_blob.files)}")
        if "command_q" in log_blob.files:
            cmd_q = log_blob["command_q"]
            qmin_8, qmax_8, source = _exec_limits_from_chunks(chunks, args.qmin, args.qmax)
            print(f"[PLOT] exec conversion limits: {source}; arm qmin={qmin_8[:6].tolist()}, qmax={qmax_8[:6].tolist()}")
            exec_per_step_leader = sim_to_leader_pct(cmd_q, qmin_8, qmax_8)
            print(f"[PLOT] reconstructed executed leader-pct: shape={exec_per_step_leader.shape}")
            return exec_per_step_leader
    except Exception as e:
        print(f"[PLOT] WARN: could not load exec_log: {e}")
    return None


def _slice_exec_for_chunk(exec_traj: np.ndarray | None, start: int, T: int) -> np.ndarray | None:
    if exec_traj is None:
        return None
    offset = int(start)
    end = min(offset + T, exec_traj.shape[0])
    if end <= 0 or offset >= exec_traj.shape[0]:
        return None

    src_start = max(0, offset)
    src_end = end
    chunk_exec = np.full((T, exec_traj.shape[1]), np.nan, dtype=exec_traj.dtype)
    dst_start = src_start - offset
    dst_end = dst_start + (src_end - src_start)
    chunk_exec[dst_start:dst_end] = exec_traj[src_start:src_end]
    return chunk_exec


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--rtc_dump_dir", required=True,
                    help="Directory of chunk_NNNNNN.npz files written by eval_policy.py's "
                         "--rtc_dump_dir (one file per QP-RTC inference chunk).")
    ap.add_argument("--exec_log", default=None, help="actions.npz from --log_actions (optional overlay)")
    ap.add_argument("--out_dir", required=True,
                    help="Directory the PNG plots are written to (created if missing).")
    ap.add_argument("--max_chunks", type=int, default=12, help="cap on number of chunks plotted")
    ap.add_argument("--show_raw", action="store_true", help="overlay original raw policy chunk")
    ap.add_argument("--show_pre", action="store_true", help="overlay postprocessor output before QP")
    ap.add_argument("--hide_exec", action="store_true", help="hide executed-command overlay even when --exec_log is supplied")
    ap.add_argument("--no_overlap", action="store_true", help="do not write overlap.png")
    ap.add_argument("--zoom_transitions", type=int, default=0, help="write N zoomed old->new transition plots")
    ap.add_argument("--zoom_generated_transitions", type=int, default=0, help="write N generated/pre-QP transition zooms")
    ap.add_argument("--joints_per_generated_zoom", type=int, default=2, help="joints per generated transition PNG")
    ap.add_argument(
        "--exec_horizon",
        type=int,
        default=17,
        help="RTC prefix horizon; also used for transition prefix annotation",
    )
    ap.add_argument("--qmin", type=float, default=-1.5, help="default qmin (rad) per arm joint; override if needed")
    ap.add_argument("--qmax", type=float, default=1.5, help="default qmax (rad) per arm joint; override if needed")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dump_dir = Path(args.rtc_dump_dir)
    chunk_files = sorted(dump_dir.glob("chunk_*.npz"))[: args.max_chunks]
    if not chunk_files:
        sys.exit(f"No chunks found in {args.rtc_dump_dir}")
    print(f"[PLOT] {len(chunk_files)} chunks from {args.rtc_dump_dir}")

    loaded: list[tuple[Path, dict]] = []
    for cf in chunk_files:
        try:
            loaded.append((cf, load_chunk(cf)))
        except Exception as e:
            print(f"[PLOT] FAIL {cf.name}: {e}")

    chunks = [data for _, data in loaded]
    starts = compute_chunk_starts(chunks)
    exec_per_step_leader = _load_exec_traj(args, chunks)

    if not args.no_overlap and len(chunks) >= 2:
        overlap_path = Path(args.out_dir) / "overlap.png"
        plot_overlap(
            chunks,
            starts,
            overlap_path,
            exec_per_step_leader,
            show_raw=args.show_raw,
            show_pre=args.show_pre,
            show_exec=not args.hide_exec,
        )
        print(f"[PLOT] wrote overlap plot to {overlap_path}")
        if exec_per_step_leader is not None and not args.hide_exec:
            chunks_only_path = Path(args.out_dir) / "overlap_chunks_only.png"
            plot_overlap(
                chunks,
                starts,
                chunks_only_path,
                None,
                show_raw=args.show_raw,
                show_pre=args.show_pre,
                show_exec=False,
            )
            print(f"[PLOT] wrote chunks-only overlap plot to {chunks_only_path}")

    if args.zoom_transitions > 0 and len(chunks) >= 2:
        n_zoom = min(args.zoom_transitions, len(chunks) - 1)
        for z in range(n_zoom):
            zoom_path = Path(args.out_dir) / f"zoom_transition_{z:02d}_c{z:02d}_to_c{z+1:02d}.png"
            info = plot_transition_zoom(
                chunks,
                starts,
                zoom_path,
                z,
                exec_per_step_leader,
                exec_horizon=args.exec_horizon,
                show_exec=not args.hide_exec,
            )
            if info is not None:
                print(
                    "[PLOT] wrote transition zoom to "
                    f"{zoom_path} | trigger={info['trigger']} switch={info['switch']} "
                    f"active={info['active_before_trigger']} freeze={info['freeze_steps']} "
                    f"prefix={info['prefix_steps']} pure_new={info['pure_new_steps']}"
                )

    if args.zoom_generated_transitions > 0 and len(chunks) >= 2:
        n_zoom = min(args.zoom_generated_transitions, len(chunks) - 1)
        joints_per = max(1, int(args.joints_per_generated_zoom))
        joint_groups = [list(range(i, min(i + joints_per, 6))) for i in range(0, 6, joints_per)]
        for z in range(n_zoom):
            for group in joint_groups:
                group_name = "_".join(JOINT_NAMES[j] for j in group)
                zoom_path = Path(args.out_dir) / f"zoom_generated_{z:02d}_c{z:02d}_to_c{z+1:02d}_{group_name}.png"
                info = plot_generated_transition_zoom(
                    chunks,
                    starts,
                    zoom_path,
                    z,
                    group,
                    exec_per_step_leader,
                    exec_horizon=args.exec_horizon,
                    show_exec=not args.hide_exec,
                )
                if info is not None:
                    print(
                        "[PLOT] wrote generated transition zoom to "
                        f"{zoom_path} | pre_err={info['max_pre_anchor_err']:.4g} "
                        f"qp_err={info['max_post_anchor_err']:.4g}"
                    )

    for i, (cf, data) in enumerate(loaded):
        try:
            post = data.get("processed")
            chunk_exec = None
            if post is not None:
                start = int(starts[i]) if i < len(starts) else i * args.exec_horizon
                chunk_exec = _slice_exec_for_chunk(exec_per_step_leader, start, post.shape[0])

            delay = data.get("delay_ticks", data.get("delay", "?"))
            latency = data.get("inference_s", data.get("latency", "?"))
            if isinstance(latency, np.ndarray):
                latency = float(np.asarray(latency).reshape(()))
            if isinstance(delay, np.ndarray):
                delay = int(np.asarray(delay).reshape(()))
            label = f"{cf.stem} | start={int(starts[i]) if i < len(starts) else '?'} | delay={delay} | latency={latency}"
            out_path = Path(args.out_dir) / f"chunk_{i:03d}.png"
            plot_chunk(
                data,
                out_path,
                chunk_exec,
                i,
                label,
                show_raw=args.show_raw,
                show_pre=args.show_pre,
                show_exec=not args.hide_exec,
            )
        except Exception as e:
            print(f"[PLOT] FAIL {cf.name}: {e}")
            continue
    print(f"[PLOT] wrote {len(loaded)} chunk plots to {args.out_dir}")


if __name__ == "__main__":
    main()
