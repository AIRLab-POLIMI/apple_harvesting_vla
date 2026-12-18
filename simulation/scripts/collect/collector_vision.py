"""Isaac-free vision helpers used by the autonomous collector."""
from __future__ import annotations

import numpy as np


def bboxes_from_segmentation(arr, ids_by_index, min_area_px, n_rows):
    """Normalised [visible, x0, y0, x1, y1] per row, from an instance-id image.

    ``ids_by_index`` maps a row of the output to the set of instance ids that
    belong to it; a row with no ids, or with fewer than ``min_area_px`` pixels,
    stays all zeros.

    The pixels are counted for every id in one histogram pass before any mask is
    built. Most frames show one or two of the five apples, and a row under the
    area floor never needs a mask, so the per-row scan of the whole image is paid
    only for the rows that actually produce a box. Instance ids come out of
    Replicator as small integers; a segmentation whose values do not fit a
    histogram falls back to a per-row scan, which gives the same result at the
    cost of one whole-image scan per row.
    """
    meta = np.zeros((int(n_rows), 5), dtype=np.float32)
    if not ids_by_index:
        return meta
    H, W = int(arr.shape[0]), int(arr.shape[1])
    id_counts, id_max = None, -1
    try:
        flat = arr.reshape(-1)
        id_max = int(flat.max()) if flat.size else -1
        if 0 <= id_max <= (1 << 20):
            id_counts = np.bincount(flat, minlength=id_max + 1)
    except Exception:
        id_counts, id_max = None, -1
    for i, ids in ids_by_index.items():
        if id_counts is not None:
            if sum(int(id_counts[k]) for k in ids if 0 <= k <= id_max) < int(min_area_px):
                continue
            mask = ((arr == next(iter(ids))) if len(ids) == 1
                    else np.isin(arr, np.fromiter(ids, dtype=np.int64)))
            rows = mask.any(axis=1)
            cols = mask.any(axis=0)
            y0 = int(np.argmax(rows))
            y1 = int(rows.size - 1 - np.argmax(rows[::-1]))
            x0 = int(np.argmax(cols))
            x1 = int(cols.size - 1 - np.argmax(cols[::-1]))
        else:
            mask = np.isin(arr.astype(np.int64, copy=False),
                           np.fromiter(ids, dtype=np.int64))
            ys, xs = np.where(mask)
            if int(xs.size) < int(min_area_px):
                continue
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
        meta[i] = [1.0, float(x0) / W, float(y0) / H, float(x1) / W, float(y1) / H]
    return meta


def bbox_prominence_row(row):
    if float(row[0]) < 0.5:
        return 0.0
    _, x0, y0, x1, y1 = (float(v) for v in row)
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    central = 1.0 - min(1.0, float(np.hypot(cx - 0.5, cy - 0.5)) / 0.707)
    return area * (0.5 + 0.5 * central)


def bbox_score(meta, name):
    try:
        k = int(name.split("_")[-1]) - 1
    except Exception:
        return 0.0
    if k < 0 or k >= len(meta):
        return 0.0
    return bbox_prominence_row(meta[k])


def dominant_apple_from_bboxes(meta, apple_names, score_min=0.0):
    scores = {n: float(bbox_score(meta, n)) for n in apple_names}
    best = max(scores, key=scores.get) if scores else None
    best_score = scores.get(best, 0.0) if best is not None else 0.0
    if best is None or best_score < float(score_min):
        return None, 0.0, scores
    return best, best_score, scores


def _int_like(value):
    try:
        if isinstance(value, str):
            s = value.strip()
            if not s or any(ch not in "+-0123456789" for ch in s):
                return None
            return int(s)
        if isinstance(value, (int, np.integer)):
            return int(value)
    except Exception:
        return None
    return None


def segmentation_ids_for_substrings(info, substrings):
    """Find Replicator instance ids whose metadata mentions any target path/name."""
    targets = tuple(str(s).lower() for s in substrings if str(s).strip())
    hits = set()

    def text_has_target(obj):
        try:
            if isinstance(obj, dict):
                return any(text_has_target(k) or text_has_target(v) for k, v in obj.items())
            if isinstance(obj, (list, tuple, set)):
                return any(text_has_target(v) for v in obj)
            txt = str(obj).lower()
            return any(t in txt for t in targets)
        except Exception:
            return False

    def walk(obj, parent_key=None):
        if isinstance(obj, dict):
            explicit_id = None
            for id_key in ("id", "instanceId", "instance_id", "instance"):
                if id_key in obj:
                    explicit_id = _int_like(obj.get(id_key))
                    if explicit_id is not None:
                        break
            key_id = _int_like(parent_key)
            if text_has_target(obj):
                if explicit_id is not None:
                    hits.add(explicit_id)
                if key_id is not None:
                    hits.add(key_id)
            for k, v in obj.items():
                child_key_id = _int_like(k)
                if child_key_id is not None and text_has_target(v):
                    hits.add(child_key_id)
                walk(v, k)
        elif isinstance(obj, (list, tuple)):
            if text_has_target(obj):
                key_id = _int_like(parent_key)
                if key_id is not None:
                    hits.add(key_id)
            for i, v in enumerate(obj):
                walk(v, i)

    walk(info)
    hits.discard(0)
    return hits
