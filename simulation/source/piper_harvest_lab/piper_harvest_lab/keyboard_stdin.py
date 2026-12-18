"""Fallback keyboard input for headless teleop.

``KeyboardControl`` (in :mod:`piper_harvest_lab.keyboard`) wires its key
events through Isaac's ``omni.appwindow``. In ``--headless`` mode there is no
Omniverse UI to pump those events, so the script can't read ``S``/``C``/``R``/
``T``/``Q`` presses. This module provides a drop-in replacement that puts the
terminal stdin into character-by-character (cbreak) mode and dispatches the
same flags as ``KeyboardControl`` from a background thread.

Limitations vs the Omniverse version:
- Requires a real TTY (``sys.stdin.isatty()``); will refuse to run otherwise.
- Listens on the terminal where the script was launched: that window must stay
  focus on that terminal, not on the cv2 preview windows.
- Cannot detect simultaneous key combos: one key at a time.
"""
from __future__ import annotations

import os
import select
import sys
import termios
import threading
import tty


class StdinKeyboardControl:
    """Replacement for ``KeyboardControl`` that reads from stdin."""

    def __init__(self):
        self.reset_world = False
        self.recording = False
        self.cancelled = False
        self.quit = False
        self.save_scene = False
        self.replay_scene = False

        if not sys.stdin.isatty():
            raise RuntimeError(
                "StdinKeyboardControl requires a TTY on stdin (the terminal "
                "you launched record_dataset.py from)."
            )

        self._fd = sys.stdin.fileno()
        self._old_term_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="StdinKeyboardControl", daemon=True
        )
        self._thread.start()

        print(
            "[STDIN-KEYS] Reading S/C/R/T/P/Q from terminal stdin "
            "(keep focus on this terminal, not the cv2 windows)."
        )

    def _run(self):
        while not self._stop.is_set():
            rlist, _, _ = select.select([self._fd], [], [], 0.1)
            if not rlist:
                continue
            try:
                ch = os.read(self._fd, 1).decode("utf-8", errors="ignore")
            except OSError:
                break
            if not ch:
                continue
            self._dispatch(ch)

    def _dispatch(self, ch: str) -> None:
        key = ch.lower()
        if key == "r":
            self.reset_world = True
            if self.recording:
                self.cancel_recording()
            print("[INFO]: Reset world...")
        elif key == "s":
            if self.recording:
                self.stop_recording()
            else:
                self.recording = True
                self.cancelled = False
                print("[INFO]: Started recording!")
        elif key == "c":
            if self.recording:
                self.cancel_recording()
        elif key == "t":
            if not self.recording:
                self.replay_scene = True
                self.reset_world = True
                print("[INFO]: Replay scene requested (same apple layout).")
            else:
                print("[INFO]: Stop recording first before replaying scene.")
        elif key == "p":
            if not self.recording:
                self.save_scene = True
                print("[INFO]: Scene snapshot requested.")
            else:
                print("[INFO]: Stop recording first before saving scene.")
        elif key == "q":
            self.quit = True
            print("[INFO]: Quit requested.")

    def cleanup(self) -> None:
        self._stop.set()
        try:
            self._thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term_attrs)
        except Exception:
            pass

    def stop_recording(self) -> None:
        if self.recording:
            print("[INFO]: Stopped recording.")
            self.recording = False
            self.cancelled = False

    def cancel_recording(self) -> None:
        if self.recording:
            print("[INFO]: Cancelled recording.")
            self.recording = False
            self.cancelled = True
