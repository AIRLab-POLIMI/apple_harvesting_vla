from threading import Event

import numpy as np

from lerobot.rollout.inference.chunk_dump import AsyncChunkWriter


def test_slow_disk_never_blocks_submission_and_close_drains(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    real_save = np.savez

    def slow_save(path, **data):
        entered.set()
        assert release.wait(3)
        real_save(path, **data)

    monkeypatch.setattr(np, "savez", slow_save)
    writer = AsyncChunkWriter(capacity=1)
    try:
        assert writer.submit(tmp_path / "a.npz", {"x": np.array([1])})
        assert entered.wait(1)
        assert writer.submit(tmp_path / "b.npz", {"x": np.array([2])})
        assert not writer.submit(tmp_path / "c.npz", {"x": np.array([3])})
        assert writer.dropped == 1
    finally:
        release.set()
        writer.close()
    assert np.load(tmp_path / "a.npz")["x"].item() == 1
    assert np.load(tmp_path / "b.npz")["x"].item() == 2
    assert not (tmp_path / "c.npz").exists()
