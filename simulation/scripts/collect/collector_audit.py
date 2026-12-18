"""Isaac-free per-episode ego-camera audit state for the collector."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from collector_vision import bbox_score, dominant_apple_from_bboxes


class EgoAuditOptions(Protocol):
    """Read-only collector options used while observing one ego frame."""

    @property
    def ego_keep_gate(self) -> bool: ...

    @property
    def ego_audit(self) -> bool: ...

    @property
    def wrist_retarget_camera(self) -> str: ...

    @property
    def wrist_retarget_score_min(self) -> float: ...

    @property
    def ego_keep_near_dominant(self) -> float: ...

    @property
    def ego_audit_images(self) -> bool: ...

    @property
    def ego_audit_stride(self) -> int: ...

    @property
    def output_dir(self) -> str: ...


def new_pick_ego(target):
    """Create the audit counters for one newly selected target."""
    return {"target": target, "visible": 0, "good": 0,
            "min_center_err": float("inf"), "max_score": 0.0}


@dataclasses.dataclass(kw_only=True)
class EpisodeEgoAudit:
    """Observation rows and the diagnostic camera pose for one episode.

    The wrist camera's reported world pose is read once per episode. The
    readback does not follow the wrist: over a whole run it returns the same
    pose for every frame of every episode, so it is not the per-frame lens pose
    and no framing measurement may be derived from it. It is written once at
    the audit root, not on every row.
    """

    options: EgoAuditOptions
    apple_names: Sequence[str]
    read_visibility: Callable[[Any, str], Any]
    read_camera_pose: Callable[[Any, str], dict[str, Any] | None]
    save_image: Callable[[Path, Any, Any, str, str | None], None]
    rows: list[dict[str, Any]] = dataclasses.field(default_factory=list, init=False)
    camera_pose: dict[str, Any] | None = dataclasses.field(default=None, init=False)

    def observe(self, env, recorder, ep, ep_steps, pick_ego, target, tag,
                visual_img=None, meta=None):
        """Observe and audit the wrist view at one executor frame.

        ``meta`` accepts a measurement the caller has already made on the same
        camera with the same parameters, so the segmentation image is scanned
        once per frame instead of twice.
        """
        options = self.options
        if target is None or not (options.ego_keep_gate or options.ego_audit):
            return
        if meta is None:
            meta = self.read_visibility(env, options.wrist_retarget_camera)
        best, best_score, scores = dominant_apple_from_bboxes(
            meta, self.apple_names, score_min=options.wrist_retarget_score_min)
        target_score = float(scores.get(target, 0.0))
        center_err = None
        target_bbox = None
        try:
            k = int(target.split("_")[-1]) - 1
            if 0 <= k < len(meta) and float(meta[k][0]) >= 0.5:
                _, x0, y0, x1, y1 = (float(v) for v in meta[k])
                target_bbox = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
                center_err = float(np.hypot(
                    0.5 * (x0 + x1) - 0.5, 0.5 * (y0 + y1) - 0.5))
        except Exception:
            pass
        visible = target_score >= float(options.wrist_retarget_score_min)
        good = visible and (
            best == target
            or target_score >= float(options.ego_keep_near_dominant)
            * max(float(best_score), 1e-9)
        )
        if pick_ego is not None and pick_ego.get("target") == target:
            if visible:
                pick_ego["visible"] += 1
                pick_ego["max_score"] = max(float(pick_ego["max_score"]), target_score)
            if good:
                pick_ego["good"] += 1
            if center_err is not None:
                pick_ego["min_center_err"] = min(
                    float(pick_ego["min_center_err"]), center_err)
        if options.ego_audit:
            if self.camera_pose is None:
                try:
                    self.camera_pose = self.read_camera_pose(
                        env, options.wrist_retarget_camera)
                except Exception:
                    pass
            row = {
                "frame": int(ep_steps), "phase": tag, "target": target, "dominant": best,
                "dataset_frame": int(recorder.current_frame), "recorded": False,
                "target_score": round(target_score, 6),
                "dominant_score": round(float(best_score), 6),
                "center_err": None if center_err is None else round(float(center_err), 6),
                "target_bbox": target_bbox,
                "good": bool(good),
            }
            # Keep every apple that has a box, not just the target and the winner:
            # otherwise a plainly larger fruit that never becomes dominant cannot be
            # diagnosed later. An apple with no box is omitted rather than written as
            # zeros -- it carries no measurement, and which apples the scene holds is
            # stored separately at the audit root. The scene always offers five slots,
            # so episodes with fewer apples are the common case: writing the empty ones
            # would inflate every file.
            try:
                row["all"] = {
                    name: {"s": round(float(bbox_score(meta, name)), 6),
                           "b": [round(float(v), 4) for v in meta[index]]}
                    for index, name in enumerate(self.apple_names)
                    if index < len(meta) and float(meta[index][0]) >= 0.5
                }
            except Exception:
                pass
            self.rows.append(row)
            if (options.ego_audit_images and visual_img is not None
                    and len(self.rows) % max(1, int(options.ego_audit_stride)) == 0):
                self.save_image(
                    Path(options.output_dir) / "ego_audit" / f"ep{ep:04d}"
                    / f"f{ep_steps:05d}_{tag}.png",
                    visual_img, meta, target, best)
            return row
