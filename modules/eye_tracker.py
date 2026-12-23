"""
modules/eye_tracker.py
Dynamic Eye Aspect Ratio (EAR) calculation, individual blink duration tracking,
and micro-sleep detection with sunglasses/occlusion handling.
"""

import os
import sys
import time
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Tuple, Optional, NamedTuple
from modules.face_mesh import (
    FaceLandmarksResult,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
    are_landmarks_valid
)
from core.calibrator import calculate_ear


class EyeTrackingResult(NamedTuple):
    """Encapsulates eye state telemetry for downstream risk fusion."""
    ear_left: float
    ear_right: float
    ear_combined: float
    state: str                    # "OPEN", "CLOSED", "NOT_VISIBLE"
    closure_duration: float       # Elapsed seconds of continuous closure
    microsleep_alert: bool        # True if closure >= microsleep_duration_sec
    prolonged_blink_alert: bool   # True if a blink lasted between 0.40s and 1.50s
    last_blink_duration: float    # Duration in seconds of most recently completed blink
    blink_count: int              # Total blinks registered this session
    blinks_per_minute: float      # Rolling frequency estimation


class EyeTracker:
    """
    Tracks eye closure dynamics, micro-sleep events, and blink duration patterns.
    """

    def __init__(
        self,
        microsleep_duration_sec: float = 1.80,
        blink_normal_max_sec: float = 0.40,
        blink_prolonged_max_sec: float = 1.50,
        recovery_grace_sec: float = 0.0,
        max_frame_gap_sec: Optional[float] = None
    ):
        self.microsleep_duration_sec = microsleep_duration_sec
        self.blink_normal_max_sec = blink_normal_max_sec
        self.blink_prolonged_max_sec = blink_prolonged_max_sec
        self.recovery_grace_sec = max(0.0, recovery_grace_sec)
        self.max_frame_gap_sec = max_frame_gap_sec

        # State tracking
        self.is_closed: bool = False
        self.closure_start_time: Optional[float] = None
        self.recovery_start_time: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.last_blink_duration: float = 0.0
        self.blink_count: int = 0
        self.blink_timestamps: List[float] = []

    def _clear_active_closure(self) -> None:
        self.is_closed = False
        self.closure_start_time = None
        self.recovery_start_time = None

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        ear_threshold: float,
        timestamp: float
    ) -> EyeTrackingResult:
        """
        Processes current frame's facial landmarks and updates eye closure metrics.

        Args:
            mesh_result: Detection result from FaceMeshDetector
            ear_threshold: Driver's calibrated EAR threshold
            timestamp: Current monotonic timestamp in seconds

        Returns:
            EyeTrackingResult containing closure durations and alert flags.
        """
        # Guard against camera stalls / large timestamp gaps or backwards jumps
        if self.last_timestamp is not None:
            gap = timestamp - self.last_timestamp
            if gap < 0.0 or (self.max_frame_gap_sec is not None and gap > self.max_frame_gap_sec):
                self._clear_active_closure()
        self.last_timestamp = timestamp

        # If face is missing or eye landmarks are malformed/non-finite
        if not mesh_result.detected or not are_landmarks_valid(
            mesh_result.landmarks_px, LEFT_EYE_EAR_INDICES + RIGHT_EYE_EAR_INDICES
        ):
            # If eyes were closed when face was lost, do not leave closure timer running
            if self.is_closed or self.recovery_start_time is not None:
                self._clear_active_closure()

            return EyeTrackingResult(
                ear_left=0.0,
                ear_right=0.0,
                ear_combined=0.0,
                state="NOT_VISIBLE",
                closure_duration=0.0,
                microsleep_alert=False,
                prolonged_blink_alert=False,
                last_blink_duration=self.last_blink_duration,
                blink_count=self.blink_count,
                blinks_per_minute=self._calculate_blink_rate(timestamp)
            )

        px = mesh_result.landmarks_px
        left_span = float(np.linalg.norm(px[LEFT_EYE_EAR_INDICES[0]] - px[LEFT_EYE_EAR_INDICES[3]]))
        right_span = float(np.linalg.norm(px[RIGHT_EYE_EAR_INDICES[0]] - px[RIGHT_EYE_EAR_INDICES[3]]))
        ear_left = calculate_ear(px, LEFT_EYE_EAR_INDICES)
        ear_right = calculate_ear(px, RIGHT_EYE_EAR_INDICES)
        ear_combined = (ear_left + ear_right) / 2.0

        # Degenerate, non-finite, or flat-landmark sanity check (not a sunglasses classifier)
        if (
            left_span < 1e-3
            or right_span < 1e-3
            or not np.isfinite(ear_combined)
            or ear_combined <= 0.01
        ):
            state = "NOT_VISIBLE"
            ear_left = 0.0 if not np.isfinite(ear_left) else ear_left
            ear_right = 0.0 if not np.isfinite(ear_right) else ear_right
            ear_combined = 0.0 if not np.isfinite(ear_combined) else ear_combined
        elif ear_combined < ear_threshold:
            state = "CLOSED"
        else:
            state = "OPEN"

        closure_duration = 0.0
        microsleep_alert = False
        prolonged_blink_alert = False

        if state == "NOT_VISIBLE":
            self._clear_active_closure()
        elif state == "CLOSED":
            # Confirmed closed frame cancels any pending noisy-recovery grace timer
            self.recovery_start_time = None
            if not self.is_closed:
                # Transition: OPEN -> CLOSED
                self.is_closed = True
                self.closure_start_time = timestamp

            closure_duration = timestamp - self.closure_start_time

            # Check for micro-sleep (continuous closure >= threshold)
            if closure_duration >= self.microsleep_duration_sec:
                microsleep_alert = True

        elif state == "OPEN":
            if self.is_closed:
                if self.recovery_grace_sec > 0.0:
                    if self.recovery_start_time is None:
                        self.recovery_start_time = timestamp
                    if (timestamp - self.recovery_start_time) < self.recovery_grace_sec:
                        # Hold active closure state during brief unconfirmed recovery
                        state = "CLOSED"
                        closure_duration = max(0.0, self.recovery_start_time - self.closure_start_time)
                        if closure_duration >= self.microsleep_duration_sec:
                            microsleep_alert = True
                        return EyeTrackingResult(
                            ear_left=round(ear_left, 3),
                            ear_right=round(ear_right, 3),
                            ear_combined=round(ear_combined, 3),
                            state=state,
                            closure_duration=round(closure_duration, 2),
                            microsleep_alert=microsleep_alert,
                            prolonged_blink_alert=False,
                            last_blink_duration=round(self.last_blink_duration, 3),
                            blink_count=self.blink_count,
                            blinks_per_minute=self._calculate_blink_rate(timestamp)
                        )
                    end_time = self.recovery_start_time
                else:
                    end_time = timestamp

                # Transition: CLOSED -> OPEN (Blink completed)
                blink_duration = end_time - (self.closure_start_time if self.closure_start_time is not None else end_time)
                self.last_blink_duration = blink_duration
                self.blink_count += 1
                self.blink_timestamps.append(end_time)

                # Check if this completed blink was unusually prolonged (early fatigue indicator)
                if self.blink_normal_max_sec < blink_duration <= self.blink_prolonged_max_sec:
                    prolonged_blink_alert = True

                self._clear_active_closure()

        return EyeTrackingResult(
            ear_left=round(ear_left, 3),
            ear_right=round(ear_right, 3),
            ear_combined=round(ear_combined, 3),
            state=state,
            closure_duration=round(closure_duration, 2),
            microsleep_alert=microsleep_alert,
            prolonged_blink_alert=prolonged_blink_alert,
            last_blink_duration=round(self.last_blink_duration, 3),
            blink_count=self.blink_count,
            blinks_per_minute=self._calculate_blink_rate(timestamp)
        )

    def _calculate_blink_rate(self, current_time: float) -> float:
        """Calculates blinks per minute over rolling 60-second window."""
        cutoff = current_time - 60.0
        # Evict blinks older than 60s
        self.blink_timestamps = [t for t in self.blink_timestamps if t >= cutoff]
        return float(len(self.blink_timestamps))

    def reset(self) -> None:
        """Reset internal timers and counters."""
        self._clear_active_closure()
        self.last_timestamp = None
        self.last_blink_duration = 0.0
        self.blink_count = 0
        self.blink_timestamps.clear()


if __name__ == "__main__":
    print("[TEST] Running EyeTracker standalone verification...")
    tracker = EyeTracker(microsleep_duration_sec=1.8, blink_normal_max_sec=0.4)

    # 1. Test normal blink (0.20s closure)
    t0 = 100.0
    thresh = 0.22

    # Dummy landmarks for closed eye (ear ~ 0.10)
    closed_px = np.zeros((478, 2), dtype=np.int32)
    closed_px[33] = [100, 200]; closed_px[133] = [140, 200]
    closed_px[160] = [115, 198]; closed_px[158] = [125, 198]
    closed_px[144] = [115, 202]; closed_px[153] = [125, 202]
    closed_px[362] = [200, 200]; closed_px[263] = [240, 200]
    closed_px[385] = [215, 198]; closed_px[387] = [225, 198]
    closed_px[380] = [215, 202]; closed_px[373] = [225, 202]

    # Dummy landmarks for open eye (ear ~ 0.35)
    open_px = closed_px.copy()
    open_px[160] = [115, 193]; open_px[158] = [125, 193]
    open_px[144] = [115, 207]; open_px[153] = [125, 207]
    open_px[385] = [215, 193]; open_px[387] = [225, 193]
    open_px[380] = [215, 207]; open_px[373] = [225, 207]

    res_open = FaceLandmarksResult(True, None, open_px, None, {})
    res_closed = FaceLandmarksResult(True, None, closed_px, None, {})

    # Start open
    r1 = tracker.update(res_open, thresh, t0)
    assert r1.state == "OPEN" and not r1.microsleep_alert

    # Close for 0.2s (Normal blink)
    tracker.update(res_closed, thresh, t0 + 0.1)
    r_blink = tracker.update(res_open, thresh, t0 + 0.2)
    assert r_blink.blink_count == 1 and not r_blink.prolonged_blink_alert
    print(f"[TEST] Normal blink registered: {r_blink.last_blink_duration:.2f}s (OK)")

    # Prolonged blink (0.8s)
    tracker.update(res_closed, thresh, t0 + 1.0)
    tracker.update(res_closed, thresh, t0 + 1.5)
    r_prol = tracker.update(res_open, thresh, t0 + 1.8)
    assert r_prol.prolonged_blink_alert
    print(f"[TEST] Prolonged blink detected: {r_prol.last_blink_duration:.2f}s (OK)")

    # Micro-sleep test (2.0s continuous closure)
    tracker.update(res_closed, thresh, t0 + 3.0)
    r_micro = tracker.update(res_closed, thresh, t0 + 5.0)
    assert r_micro.microsleep_alert and r_micro.closure_duration >= 2.0
    print(f"[TEST] Micro-sleep alert triggered at {r_micro.closure_duration:.2f}s (OK)")

    print("[TEST] EyeTracker tests passed successfully!")
