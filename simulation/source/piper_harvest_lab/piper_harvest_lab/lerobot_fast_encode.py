"""Monkey-patch lerobot's video encoding for fast dataset recording.

Goal
----
``LeRobotDataset.save_episode`` ends every episode by calling
``lerobot.datasets.video_utils.encode_video_frames`` on a directory full of
PNGs. The function's defaults are:

- ``vcodec="libsvtav1"``: AV1 reference encoder, ~5–10× slower than
  ``libx264`` for the same input length.
- ``g=2``                : keyframe every 2 frames, defeats inter-frame
  compression and blows up CPU work.
- ``crf=30``             : fine, just ensures the file isn't huge.

The dataset passes its own ``vcodec`` (the one given to ``LeRobotDataset.create``,
which ``LeRobotRecorder`` sets from its ``vcodec`` argument) and leaves the other
settings at these defaults. Swapping ``encode_video_frames`` itself before any
``LeRobotDataset`` instance is built changes those defaults without forking lerobot.

What this module does
---------------------
On import, replaces ``encode_video_frames`` in both
``lerobot.datasets.video_utils`` and
``lerobot.datasets.lerobot_dataset`` (the latter has already imported the
symbol into its own namespace by the time we run, so patching only
``video_utils`` is not enough) with a wrapper that, for the arguments the
caller leaves out:

- sets ``vcodec="h264"`` (libx264 via pyav): same lerobot whitelist,
  much faster encode; a ``vcodec`` the caller passes, as the dataset does,
  is kept;
- sets ``g=12``: keyframe roughly every 0.5 s at 25 fps, still cheap
  to seek, big drop in CPU work and file size;
- leaves ``crf`` at lerobot's default (30) so file size stays low;
- prints a one-line probe summary (effective vcodec, g, crf) the first time
  it runs.

Import this module once, after ``AppLauncher.app`` is initialised but
before ``LeRobotRecorder`` is constructed (i.e. before any
``LeRobotDataset.create`` call). The patch is process-global.
"""
from __future__ import annotations

from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime

guard_lerobot_runtime()
import lerobot.datasets.lerobot_dataset as _ld
import lerobot.datasets.video_utils as _lv
guard_lerobot_runtime()

_orig_encode_video_frames = _lv.encode_video_frames

_FAST_VCODEC = "h264"
_FAST_KEYFRAME_INTERVAL = 12

_probe_printed = False


def encode_video_frames_fast(imgs_dir, video_path, fps, **kwargs):
    """Drop-in replacement for ``encode_video_frames`` with fast defaults."""
    global _probe_printed
    kwargs.setdefault("vcodec", _FAST_VCODEC)
    kwargs.setdefault("g", _FAST_KEYFRAME_INTERVAL)
    if not _probe_printed:
        _probe_printed = True
        print(
            f"[FAST_ENCODE] vcodec={kwargs['vcodec']} g={kwargs['g']} "
            f"crf={kwargs.get('crf', 'lerobot-default')}"
        )
    return _orig_encode_video_frames(imgs_dir, video_path, fps, **kwargs)


_lv.encode_video_frames = encode_video_frames_fast
_ld.encode_video_frames = encode_video_frames_fast
