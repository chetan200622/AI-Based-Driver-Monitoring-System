"""
modules/iris_tracker.py
Experimental Iris Gaze Tracking module detecting downward gaze distraction
(head straight, eyes looking down at phone/lap) using MediaPipe iris refinement landmarks.
"""

import os
import sys
import numpy as np
from typing import Optional, NamedTuple, Tuple

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import (
    FaceLandmarksResult,
    LEFT_IRIS_CENTER,
    RIGHT_IRIS_CENTER
)


class IrisTrackingResult(NamedTuple):
    """Encapsulates gaze telemetry and downward distraction states."""
    vertical_ratio: float          # Current vertical position ratio (0.0 = bottom, 1.0 = top)
    delta_v: float                 # Drop relative to calibrated neutral baseline
    direction: str                 # "CENTER", "DOWN", "UNAVAILABLE"
    state: str                     # "CENTER", "DOWNWARD_GAZE", "UNAVAILABLE"
    gaze_duration: float           # Seconds looking downward continuously
    gaze_alert: bool               # True if sustained downward gaze >= 1.5s with head forward
    is_available: bool             # False if occluded, sunglasses, or eyes closed


class IrisGazeTracker:
    """
    Tracks relative iris position within the eyelid contour to detect downward gaze distraction.
    """

    def __init__(
        self,
        downward_drop_thresh: float = 0.20,
        gaze_duration_sec: float = 1.50,
        head_yaw_limit_deg: float = 12.0,
        head_pitch_limit_deg: float = 10.0
    ):
        self.downward_drop_thresh = downward_drop_thresh
        self.gaze_duration_sec = gaze_duration_sec
        self.head_yaw_limit_deg = head_yaw_limit_deg
        self.head_pitch_limit_deg = head_pitch_limit_deg

        # State tracking
        self.is_looking_down: bool = False
        self.down_start_time: Optional[float] = None

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        iris_baseline: float,
        head_delta_yaw: float,
        head_delta_pitch: float,
        timestamp: float
    ) -> IrisTrackingResult:
        """
        Updates iris gaze metrics and detects downward distraction.

        Args:
            mesh_result: Detection result from FaceMeshDetector
            iris_baseline: Calibrated neutral vertical iris ratio (from calibrator)
            head_delta_yaw: Angular deviation of head yaw from neutral
            head_delta_pitch: Angular deviation of head pitch from neutral
            timestamp: Monotonic timestamp in seconds

        Returns:
            IrisTrackingResult containing gaze direction, delta, and alert flag.
        """
        # If face is lost or landmarks unavailable
        if not mesh_result.detected or mesh_result.landmarks_px is None:
            self._reset_timer()
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        px = mesh_result.landmarks_px

        # Need at least 474 landmarks to access iris centers
        if len(px) <= RIGHT_IRIS_CENTER:
            self._reset_timer()
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        # Left eye: iris center (468), top lid (159), bottom lid (145)
        top_lid_l = px[159]
        bot_lid_l = px[145]
        iris_l = px[LEFT_IRIS_CENTER]

        opening_l = np.linalg.norm(top_lid_l - bot_lid_l)

        # Right eye: iris center (473), top lid (386), bottom lid (374)
        top_lid_r = px[386]
        bot_lid_r = px[374]
        iris_r = px[RIGHT_IRIS_CENTER]

        opening_r = np.linalg.norm(top_lid_r - bot_lid_r)

        # If eyes are closed or occluded (opening < 4 pixels), gaze is unavailable
        if opening_l < 4.0 or opening_r < 4.0:
            self._reset_timer()
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        # Vertical ratio: distance from lower eyelid divided by total eye opening
        ratio_l = np.linalg.norm(iris_l - bot_lid_l) / opening_l
        ratio_r = np.linalg.norm(iris_r - bot_lid_r) / opening_r
        v_ratio = float((ratio_l + ratio_r) / 2.0)

        # Drop from baseline (positive value indicates looking downwards)
        delta_v = iris_baseline - v_ratio

        # Condition for downward gaze distraction:
        # 1. Iris dropped significantly below baseline
        # 2. Head is facing forward (not turned or already pitched down)
        head_is_forward = (
            abs(head_delta_yaw) <= self.head_yaw_limit_deg and
            abs(head_delta_pitch) <= self.head_pitch_limit_deg
        )

        is_down = (delta_v >= self.downward_drop_thresh) and head_is_forward

        direction = "DOWN" if delta_v >= self.downward_drop_thresh else "CENTER"
        gaze_duration = 0.0
        gaze_alert = False
        state = "CENTER"

        if is_down:
            if not self.is_looking_down:
                self.is_looking_down = True
                self.down_start_time = timestamp

            gaze_duration = timestamp - self.down_start_time
            state = "DOWNWARD_GAZE"

            if gaze_duration >= self.gaze_duration_sec:
                gaze_alert = True
        else:
            self._reset_timer()
            state = "CENTER"

        return IrisTrackingResult(
            vertical_ratio=round(v_ratio, 3),
            delta_v=round(delta_v, 3),
            direction=direction,
            state=state,
            gaze_duration=round(gaze_duration, 2),
            gaze_alert=gaze_alert,
            is_available=True
        )

    def _reset_timer(self) -> None:
        self.is_looking_down = False
        self.down_start_time = None

    def reset(self) -> None:
        """Reset internal trackers."""
        self._reset_timer()


if __name__ == "__main__":
    print("[TEST] Running IrisGazeTracker standalone verification...")
    tracker = IrisGazeTracker(downward_drop_thresh=0.18, gaze_duration_sec=1.5)
    baseline_v = 0.50

    # Helper to generate synthetic iris landmarks
    def make_iris_landmarks(v_ratio: float = 0.50) -> np.ndarray:
        px = np.zeros((478, 2), dtype=np.int32)
        # Left eye: lid height = 20px (y: 190 to 210)
        px[159] = [120, 190]   # Top lid
        px[145] = [120, 210]   # Bottom lid
        # v_ratio = dist_from_bottom / 20 -> y = 210 - (v_ratio * 20)
        y_l = int(210 - (v_ratio * 20.0))
        px[LEFT_IRIS_CENTER] = [120, y_l]

        # Right eye
        px[386] = [220, 190]
        px[374] = [220, 210]
        y_r = int(210 - (v_ratio * 20.0))
        px[RIGHT_IRIS_CENTER] = [220, y_r]
        return px

    res_center = FaceLandmarksResult(True, None, make_iris_landmarks(0.50), None, {})
    res_down = FaceLandmarksResult(True, None, make_iris_landmarks(0.25), None, {})  # Drop = 0.25 >= 0.18

    t0 = 100.0
    # 1. Forward eye center test
    r_center = tracker.update(res_center, baseline_v, 0.0, 0.0, t0)
    print(f"[TEST] Center gaze: V-Ratio={r_center.vertical_ratio}, State={r_center.state} - OK")
    assert r_center.state == "CENTER" and not r_center.gaze_alert

    # 2. Downward glance test (0.8s) - no alert yet
    tracker.update(res_down, baseline_v, 0.0, 0.0, t0 + 0.5)
    r_mid = tracker.update(res_down, baseline_v, 0.0, 0.0, t0 + 0.8)
    print(f"[TEST] Downward glance (0.8s): State={r_mid.state}, Alert={r_mid.gaze_alert} - OK")
    assert r_mid.state == "DOWNWARD_GAZE" and not r_mid.gaze_alert

    # 3. Sustained downward glance (2.0s >= 1.5s) -> Alert!
    r_alert = tracker.update(res_down, baseline_v, 0.0, 0.0, t0 + 2.0)
    print(f"[TEST] Sustained downward glance (2.0s): State={r_alert.state}, Alert={r_alert.gaze_alert} - OK")
    assert r_alert.gaze_alert and r_alert.state == "DOWNWARD_GAZE"

    # 4. Return to center
    r_back = tracker.update(res_center, baseline_v, 0.0, 0.0, t0 + 2.5)
    assert r_back.state == "CENTER" and not r_back.gaze_alert
    print("[TEST] IrisGazeTracker tests passed successfully!")
