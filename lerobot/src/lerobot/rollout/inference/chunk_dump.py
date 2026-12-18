"""Bounded diagnostic writer: slow storage must never stall robot inference."""

from __future__ import annotations

import logging
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class AsyncChunkWriter:
    def __init__(self, capacity: int = 8):
        self._queue: Queue[tuple[Path, dict[str, Any]]] = Queue(maxsize=capacity)
        self._closing = Event()
        self.dropped = 0
        self.failed = 0
        self._thread = Thread(target=self._run, name="RTCChunkDump", daemon=True)
        self._thread.start()

    def submit(self, path: Path, data: dict[str, Any]) -> bool:
        """Take ownership of an independent CPU snapshot without waiting for disk."""
        if self._closing.is_set():
            return False
        try:
            self._queue.put_nowait((path, data))
            return True
        except Full:
            self.dropped += 1
            logger.warning("Chunk dump queue full: dropped diagnostic %s (total %d)", path.name, self.dropped)
            return False

    def _run(self) -> None:
        while not self._closing.is_set() or not self._queue.empty():
            try:
                path, data = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **data)
                tmp.replace(path)
            except Exception:
                self.failed += 1
                logger.warning("Could not write chunk dump %s", path, exc_info=True)
            finally:
                self._queue.task_done()

    def close(self, timeout: float = 5.0) -> None:
        self._closing.set()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.warning("Chunk dump writer still draining after %.1f s", timeout)
