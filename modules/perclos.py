"""
modules/perclos.py
Timestamp-based 60-second rolling window PERCLOS (Percentage of Eye Closure) calculator.
Implements an EAR-based PERCLOS approximation over valid observations only,
strictly excluding tracking loss and sunglasses/occlusion states from closed count.
"""

import os
import sys
import time
from collections import deque
from typing import NamedTuple, Deque, Tuple, Optional

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PERCLOSResult(NamedTuple):
    """Encapsulates cumulative fatigue metrics over a rolling time window."""
    perclos_percent: float         # 0.0 to 100.0%
    fatigue_alert: bool            # True if PERCLOS >= threshold and window primed
    valid_observation_sec: float   # Seconds of valid (OPEN/CLOSED) tracking in window
    closed_observation_sec: float  # Cumulative seconds eyes were closed
    is_window_primed: bool         # True once min_observation_time is satisfied
    total_samples: int             # Total samples currently stored in window


class PERCLOSCalculator:
    """
    Calculates percentage of eye closure over a rolling monotonic time window.
    Immune to camera frame rate fluctuations.
    """

    def __init__(
        self,
        window_seconds: float = 60.0,
        fatigue_threshold_percent: float = 15.0,
        min_primed_seconds: float = 15.0,
        max_frame_gap_sec: Optional[float] = None
    ):
        self.window_seconds = window_seconds
        self.fatigue_threshold_percent = fatigue_threshold_percent
        self.min_primed_seconds = min_primed_seconds
        self.max_frame_gap_sec = max_frame_gap_sec

        # Deque storing (timestamp: float, eye_state: str, delta_t: float)
        self.history: Deque[Tuple[float, str, float]] = deque()
        self.last_timestamp: Optional[float] = None

    def update(self, eye_state: str, timestamp: float) -> PERCLOSResult:
        """
        Records an eye observation and returns current rolling PERCLOS metrics.

        Args:
            eye_state: "OPEN", "CLOSED", or "NOT_VISIBLE"
            timestamp: Current monotonic timestamp in seconds

        Returns:
            PERCLOSResult with current percentage and cumulative fatigue flags.
        """
        # Calculate time delta since last sample; exclude large camera stalls / backwards jumps
        if self.last_timestamp is None:
            delta_t = 0.033  # Default ~30 FPS initial delta
        else:
            raw_gap = timestamp - self.last_timestamp
            if raw_gap < 0.0 or (self.max_frame_gap_sec is not None and raw_gap > self.max_frame_gap_sec):
                delta_t = 0.0
            else:
                delta_t = min(0.5, max(0.0, raw_gap))
        self.last_timestamp = timestamp

        # Evict samples older than window_seconds
        cutoff_time = timestamp - self.window_seconds
        while self.history and self.history[0][0] < cutoff_time:
            self.history.popleft()

        # Append newest observation
        self.history.append((timestamp, eye_state, delta_t))

        # Tally valid observation durations
        valid_duration = 0.0
        closed_duration = 0.0

        for _, state, dt in self.history:
            if state in ("OPEN", "CLOSED"):
                valid_duration += dt
                if state == "CLOSED":
                    closed_duration += dt

        # Calculate percentage
        if valid_duration < 1e-4:
            perclos_percent = 0.0
        else:
            perclos_percent = (closed_duration / valid_duration) * 100.0

        is_primed = valid_duration >= self.min_primed_seconds
        fatigue_alert = is_primed and (perclos_percent >= self.fatigue_threshold_percent)

        return PERCLOSResult(
            perclos_percent=round(perclos_percent, 2),
            fatigue_alert=fatigue_alert,
            valid_observation_sec=round(valid_duration, 1),
            closed_observation_sec=round(closed_duration, 1),
            is_window_primed=is_primed,
            total_samples=len(self.history)
        )

    def reset(self) -> None:
        """Clears rolling window history."""
        self.history.clear()
        self.last_timestamp = None


if __name__ == "__main__":
    print("[TEST] Running PERCLOSCalculator standalone verification...")
    calc = PERCLOSCalculator(window_seconds=60.0, fatigue_threshold_percent=15.0, min_primed_seconds=10.0)

    # 1. Simulate 20 seconds of awake driver (all OPEN)
    t = 100.0
    for _ in range(200):
        t += 0.1
        res = calc.update("OPEN", t)
    print(f"[TEST] 20s awake: PERCLOS = {res.perclos_percent}% (Alert: {res.fatigue_alert}) - OK")
    assert res.perclos_percent == 0.0 and not res.fatigue_alert

    # 2. Simulate intermittent prolonged eye closures (~50% closure over next 15 seconds)
    for _ in range(150):
        t += 0.1
        state = "CLOSED" if (_ % 2 == 0) else "OPEN"
        res = calc.update(state, t)
    print(f"[TEST] Drowsy period: PERCLOS = {res.perclos_percent}% (Alert: {res.fatigue_alert}) - OK")
    assert res.fatigue_alert

    # 3. Simulate tracking lost (NOT_VISIBLE) for 10 seconds (ensure NOT counted as closed)
    perclos_before = res.perclos_percent
    for _ in range(100):
        t += 0.1
        res = calc.update("NOT_VISIBLE", t)
    print(f"[TEST] Tracking lost for 10s: PERCLOS = {res.perclos_percent}% (NOT falsely increased) - OK")
    assert res.perclos_percent <= perclos_before

    print("[TEST] PERCLOSCalculator tests passed successfully!")
