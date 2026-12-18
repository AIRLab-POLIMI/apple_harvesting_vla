"""Deterministic software auto-exposure for ``camera3``, an optional third camera (Innomaker UVC with
fixed exposure) that sees the gripper fingers.

One public function: ``correct_frame(rgb_uint8, state) -> rgb_uint8``. ``piper_full`` applies it to
every ``camera3`` frame when ``camera3_autoexposure`` is on. Use it only with policies trained on
images corrected the same way.

Per frame (8-bit RGB, three 256-entry LUTs, no spatial filtering):
  1. subtract a calibrated per-channel black level (the sensor floor is Y=17 with a constant chroma
     offset that decodes to RGB ~ (+5, 0, +0.5); left alone, any gain turns it into a red/magenta
     cast);
  2. meter a 36x64 grid of block means: centre-weighted, the two always-dark gripper fingers
     (upper left and upper right) masked out, statistic = weighted winsorized mean, so a blown-out
     sky or a dark hole in the foliage cannot dominate;
  3. one gain for all three channels (hue is kept, no white balance), target / meter, clamped to
     [gain_min, gain_max]. By default the gain depends on the current frame only; an optional causal
     EMA on the log2 gain (``ema_tau_frames`` > 0) is off, since it ties the output to the frame
     rate. With the EMA on, a fresh state still corrects the first frame at once;
  4. a quadratic toe ``toe`` raw levels above black, the same on R, G, B (it crushes the amplified
     noise floor without moving the hue of midtones);
  5. a soft highlight shoulder above ``knee`` instead of hard clipping: a fixed rational roll-off,
     C1 at the knee and asymptotic to white, the same curve at every gain (nothing jumps when the
     gain crosses 1). At gain 1 raw white maps to 230, not 255.

The output is deterministic and causal (only past and current frames; with the default parameters
only the current one). Frames far under exposure stay darker than the target at the gain cap and
look posterized. ``state`` also exposes diagnostics after each call: ``meter``, ``gain_target``,
``gain``, ``n``.

Usage
-----
Dataset conversion (offline, same code path as the robot):

    from lerobot.robots.piper_full.cam3_autoexposure import correct_frame
    for episode in episodes:
        state = {}                          # fresh state at the start of every episode
        for rgb in episode_camera3_frames:  # every frame, in recording order
            rgb = correct_frame(rgb, state)

On the robot, call ``correct_frame`` once per captured camera3 frame, before the policy
preprocessing (resize/normalize), with the same PARAMS. With the default (stateless) parameters
``state`` only receives diagnostics and ``None`` is accepted.
"""

from __future__ import annotations

import math

import numpy as np

try:  # optional: cv2.LUT is ~10x faster than numpy indexing, output is bit-identical
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

__version__ = "1.2.0"

PARAMS = {
    # per-channel black level of decoded camera3 RGB (Y floor 17, V offset +2, U offset ~-0.5)
    "black_rgb": (5.0, 0.0, 0.5),
    # metering: grid of block means, centre-weighted Gaussian, gripper fingers masked out
    "meter_grid": (36, 64),
    "meter_center": (0.50, 0.55),
    "meter_sigma": (0.28, 0.30),
    "finger_mask": (0.52, 0.40, 0.74),  # (y below which, x left of / x right of) = finger area
    "meter_winsor": (0.10, 0.75),  # weighted winsorized mean between these weighted quantiles
    # noise toe: quadratic soft threshold of this many raw levels above black, same for R, G, B
    "toe": 3.0,
    # gain law
    "target": 130.0,  # metering target; puts the full-frame mean at camera1's level (~107)
    "gain_min": 0.7,
    "gain_max": 12.0,
    # highlight shoulder (fraction of full scale where the roll-off starts)
    "knee": 0.80,
    # temporal smoothing of log2 gain: alpha = 1 - exp(-1 / ema_tau_frames). 0 = stateless (default:
    # independent of frame rate and dropped frames)
    "ema_tau_frames": 0.0,
}

_LUMA = np.array([0.299, 0.587, 0.114])
_WCACHE: dict = {}


def _weights(gh: int, gw: int, p: dict) -> np.ndarray:
    key = (gh, gw, p["meter_center"], p["meter_sigma"], p["finger_mask"])
    w = _WCACHE.get(key)
    if w is None:
        yy, xx = np.mgrid[0:gh, 0:gw]
        xn = (xx + 0.5) / gw
        yn = (yy + 0.5) / gh
        (cx, cy), (sx, sy) = p["meter_center"], p["meter_sigma"]
        w = np.exp(-0.5 * ((xn - cx) / sx) ** 2 - 0.5 * ((yn - cy) / sy) ** 2)
        fy, fxl, fxr = p["finger_mask"]
        w[(yn < fy) & ((xn < fxl) | (xn > fxr))] = 0.0
        w = (w / w.sum()).ravel()
        _WCACHE[key] = w
    return w


def _block_means(img: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """Exact area means of a (gh, gw) grid of blocks, any image size (numpy only, deterministic)."""
    height, width = img.shape[:2]
    gh, gw = min(gh, height), min(gw, width)
    ys = (np.arange(gh) * height) // gh
    xs = (np.arange(gw) * width) // gw
    s = np.add.reduceat(img, ys, axis=0, dtype=np.uint32)
    s = np.add.reduceat(s, xs, axis=1, dtype=np.uint32)
    cy = np.diff(np.r_[ys, height])
    cx = np.diff(np.r_[xs, width])
    return s / (cy[:, None, None] * cx[None, :, None]).astype(np.float64)


def meter(rgb: np.ndarray, params: dict = PARAMS) -> float:
    """Metering statistic of one frame (black-subtracted luma, 0-255)."""
    p = params
    gh, gw = p["meter_grid"]
    bm = _block_means(rgb, gh, gw)
    y = (np.maximum(bm - np.asarray(p["black_rgb"]), 0.0) @ _LUMA).ravel()
    w = _weights(bm.shape[0], bm.shape[1], p)
    o = np.argsort(y, kind="stable")
    ys, ws = y[o], w[o]
    cw = np.cumsum(ws) - 0.5 * ws
    lo, hi = np.interp(p["meter_winsor"], cw, ys)
    return float(np.clip(y, lo, hi) @ w)


def tone_curve(x: np.ndarray, knee: float) -> np.ndarray:
    """x = gain * normalized input; returns output in [0, 1). Linear up to ``knee``, then a fixed
    rational roll-off k + (1-k) e / ((1-k) + e), e = x - k: C1 at the knee, asymptotic to white,
    independent of the gain (continuous when the gain crosses 1, never a hard clip)."""
    k = knee
    e = np.maximum(x - k, 0.0)
    return np.where(x <= k, x, k + (1.0 - k) * e / ((1.0 - k) + e))


def build_lut(gain: float, params: dict = PARAMS) -> np.ndarray:
    """(256, 3) uint8 LUT: black subtraction, gain, shoulder, per channel."""
    v = np.arange(256, dtype=np.float64)
    lut = np.empty((256, 3), np.uint8)
    t = float(params["toe"])
    for c, b in enumerate(params["black_rgb"]):
        d = np.maximum(v - b, 0.0)
        if t > 0:  # C1 quadratic toe: slope 0 at black, slope 1 from t raw levels up
            d = np.where(d < t, d * d / (2.0 * t), d - 0.5 * t)
        u = np.clip(d / (255.0 - b - 0.5 * t), 0.0, 1.0)
        y = tone_curve(gain * u, params["knee"])
        lut[:, c] = np.clip(np.floor(255.0 * y + 0.5), 0, 255).astype(np.uint8)
    return lut


def apply_lut(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.LUT(rgb, lut.reshape(256, 1, 3))
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = lut[rgb[..., c], c]
    return out


def correct_frame(rgb_uint8: np.ndarray, state: dict | None, params: dict = PARAMS) -> np.ndarray:
    """Correct one camera3 frame. ``state``: {} at episode/rollout start, then pass the same dict
    for every following frame, in order. ``None`` = stateless. Returns a new HxWx3 uint8 array."""
    rgb = np.ascontiguousarray(rgb_uint8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {rgb.dtype} {rgb.shape}")
    p = params
    m = meter(rgb, p)
    g_t = min(max(p["target"] / max(m, 1e-3), p["gain_min"]), p["gain_max"])
    lg_t = math.log2(g_t)
    if state is None:
        lg = lg_t
    else:
        tau = p["ema_tau_frames"]
        if "log2_gain" not in state or tau <= 0:
            lg = lg_t
        else:
            alpha = -math.expm1(-1.0 / tau)
            lg = state["log2_gain"] + alpha * (lg_t - state["log2_gain"])
        state["log2_gain"] = lg
        state["meter"] = m
        state["gain_target"] = g_t
        state["gain"] = 2.0**lg
        state["n"] = state.get("n", 0) + 1
    return apply_lut(rgb, build_lut(2.0**lg, p))
