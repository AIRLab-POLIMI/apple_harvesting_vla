"""
FPS monitoring for recording loops.

Tracks real-time recording frame rate and warns when the loop
falls behind the target FPS.
"""

# Thresholds for FPS warnings
FPS_WARNING_RATIO = 0.95
FPS_WARNING_WINDOW_S = 2.0
FPS_WARNING_REPORT_PERIOD_S = 1.0


class RecordingFpsMonitor:
    """Sample frames at a target rate and warn when runtime falls behind."""

    def __init__(self, target_fps: int):
        self.target_fps = max(1, int(target_fps))
        self.target_dt = 1.0 / float(self.target_fps)
        self.warn_fps = float(self.target_fps) * FPS_WARNING_RATIO
        self.frame_times_s: list[float] = []
        self.next_frame_time_s: float | None = None
        self.last_report_time_s: float | None = None
        self.warn_latched = False

    def reset(self):
        self.frame_times_s.clear()
        self.next_frame_time_s = None
        self.last_report_time_s = None
        self.warn_latched = False

    def should_record(self, now_s: float) -> bool:
        if self.next_frame_time_s is None:
            self.next_frame_time_s = float(now_s) + self.target_dt
            return True
        if now_s + 1e-9 < self.next_frame_time_s:
            return False
        overdue_intervals = max(1, int((now_s - self.next_frame_time_s) / self.target_dt) + 1)
        self.next_frame_time_s += overdue_intervals * self.target_dt
        return True

    def on_recorded_frame(self, now_s: float):
        self.frame_times_s.append(float(now_s))
        cutoff_s = float(now_s) - FPS_WARNING_WINDOW_S
        while self.frame_times_s and self.frame_times_s[0] < cutoff_s:
            self.frame_times_s.pop(0)

    def recent_fps(self) -> float | None:
        if len(self.frame_times_s) < 2:
            return None
        elapsed_s = float(self.frame_times_s[-1] - self.frame_times_s[0])
        if elapsed_s < max(0.25, 2.0 * self.target_dt):
            return None
        return float((len(self.frame_times_s) - 1) / elapsed_s)

    def maybe_report(self, now_s: float):
        if self.last_report_time_s is None:
            self.last_report_time_s = float(now_s)
            return
        if (now_s - self.last_report_time_s) < FPS_WARNING_REPORT_PERIOD_S:
            return
        self.last_report_time_s = float(now_s)
        recent_fps = self.recent_fps()
        if recent_fps is None:
            return
        if recent_fps < self.warn_fps:
            print(
                f"[WARN][RECORDER] Recording loop below warning threshold: "
                f"{recent_fps:.2f}Hz < {self.warn_fps:.2f}Hz "
                f"(target={self.target_fps:.2f}Hz, window={FPS_WARNING_WINDOW_S:.1f}s)"
            )
            self.warn_latched = True
        elif self.warn_latched:
            print(
                f"[INFO][RECORDER] Recording FPS recovered: "
                f"{recent_fps:.2f}Hz >= {self.warn_fps:.2f}Hz "
                f"(target={self.target_fps:.2f}Hz)"
            )
            self.warn_latched = False
