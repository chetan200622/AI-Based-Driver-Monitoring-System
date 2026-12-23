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
    RIGHT_IRIS_CENTER,
    LEFT_UPPER_LID_INDEX,
    LEFT_LOWER_LID_INDEX,
    RIGHT_UPPER_LID_INDEX,
    RIGHT_LOWER_LID_INDEX,
    are_landmarks_valid,
    calculate_bilateral_iris_ratio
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
        downward_drop_thresh: float = 0.22,
        gaze_duration_sec: float = 1.50,
        head_yaw_limit_deg: float = 12.0,
        head_pitch_limit_deg: float = 10.0,
        blendshape_down_thresh: float = 0.45,
        max_frame_gap_sec: Optional[float] = None
    ):
        self.downward_drop_thresh = downward_drop_thresh
        self.blendshape_down_thresh = blendshape_down_thresh
        self.gaze_duration_sec = gaze_duration_sec
        self.head_yaw_limit_deg = head_yaw_limit_deg
        self.head_pitch_limit_deg = head_pitch_limit_deg
        self.max_frame_gap_sec = max_frame_gap_sec

        # State tracking
        self.is_looking_down: bool = False
        self.down_start_time: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        # Optional diagnostic snapshot populated on every update() call
        self.last_diagnostics: dict = {}

    def _extract_bilateral_blendshape(
        self,
        blendshapes: Optional[dict]
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Safely extracts finite eyeLookDownLeft/Right coefficients and their mean.
        Returns (left, right, avg) or (None, None, None) if missing/malformed/non-finite.
        """
        if not isinstance(blendshapes, dict):
            return None, None, None
        raw_l = blendshapes.get("eyeLookDownLeft")
        raw_r = blendshapes.get("eyeLookDownRight")
        if raw_l is None or raw_r is None:
            return None, None, None
        if isinstance(raw_l, bool) or isinstance(raw_r, bool):
            return None, None, None
        try:
            bs_l = float(raw_l)
            bs_r = float(raw_r)
        except (TypeError, ValueError):
            return None, None, None
        if not (np.isfinite(bs_l) and np.isfinite(bs_r)):
            return None, None, None
        return bs_l, bs_r, (bs_l + bs_r) / 2.0

    def _set_diagnostics(
        self,
        left_ratio: Optional[float],
        right_ratio: Optional[float],
        combined_ratio: Optional[float],
        baseline: Optional[float],
        delta_v: float,
        head_delta_pitch: float,
        head_delta_yaw: float,
        gaze_duration: float,
        is_available: bool,
        gaze_reason: str,
        blendshapes: Optional[dict] = None,
        detection_method: str = "NONE",
        bs_left: Optional[float] = None,
        bs_right: Optional[float] = None,
        bs_avg: Optional[float] = None
    ) -> None:
        if bs_left is None or bs_right is None or bs_avg is None:
            bs_left, bs_right, bs_avg = self._extract_bilateral_blendshape(blendshapes)
        self.last_diagnostics = {
            "detection_method": detection_method,
            "blendshape_avg": None if bs_avg is None else round(bs_avg, 3),
            "blendshape_threshold": self.blendshape_down_thresh,
            "eye_look_down_left": None if bs_left is None else round(bs_left, 3),
            "eye_look_down_right": None if bs_right is None else round(bs_right, 3),
            "left_ratio": None if left_ratio is None else round(left_ratio, 3),
            "right_ratio": None if right_ratio is None else round(right_ratio, 3),
            "combined_ratio": None if combined_ratio is None else round(combined_ratio, 3),
            "baseline": None if baseline is None else round(float(baseline), 3),
            "delta_v": round(delta_v, 3),
            "threshold": self.downward_drop_thresh,
            "head_delta_pitch": round(head_delta_pitch, 1),
            "head_delta_yaw": round(head_delta_yaw, 1),
            "gaze_duration": round(gaze_duration, 2),
            "is_available": is_available,
            "gaze_reason": gaze_reason,
        }

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        iris_baseline: float,
        head_delta_yaw: float,
        head_delta_pitch: float,
        timestamp: float,
        baseline_valid: bool = True
    ) -> IrisTrackingResult:
        """
        Updates iris gaze metrics and detects downward distraction.

        Args:
            mesh_result: Detection result from FaceMeshDetector
            iris_baseline: Calibrated neutral vertical iris ratio (from calibrator)
            head_delta_yaw: Angular deviation of head yaw from neutral
            head_delta_pitch: Angular deviation of head pitch from neutral
            timestamp: Monotonic timestamp in seconds
            baseline_valid: False when startup calibration collected no valid iris samples

        Returns:
            IrisTrackingResult containing gaze direction, delta, and alert flag.
        """
        # Guard against backwards timestamps or large camera stalls
        if self.last_timestamp is not None:
            gap = timestamp - self.last_timestamp
            if gap < 0.0 or (self.max_frame_gap_sec is not None and gap > self.max_frame_gap_sec):
                self._reset_timer()
        self.last_timestamp = timestamp

        # Do not run gaze detection against an invalid/uncalibrated fallback baseline
        if not baseline_valid or iris_baseline is None or not np.isfinite(iris_baseline):
            self._reset_timer()
            self._set_diagnostics(
                None, None, None, iris_baseline, 0.0,
                head_delta_pitch, head_delta_yaw, 0.0, False,
                "BASELINE_INVALID", mesh_result.blendshapes
            )
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        # If face is lost or landmarks unavailable
        if not mesh_result.detected or mesh_result.landmarks_px is None:
            self._reset_timer()
            self._set_diagnostics(
                None, None, None, iris_baseline, 0.0,
                head_delta_pitch, head_delta_yaw, 0.0, False,
                "MISSING_OR_INVALID_LANDMARKS", mesh_result.blendshapes
            )
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        px = mesh_result.landmarks_px

        v_ratio, is_available = calculate_bilateral_iris_ratio(px, min_opening_px=4.0)
        if not is_available or v_ratio is None:
            self._reset_timer()
            self._set_diagnostics(
                None, None, None, iris_baseline, 0.0,
                head_delta_pitch, head_delta_yaw, 0.0, False,
                "EYE_OPENING_TOO_SMALL_OR_INVALID", mesh_result.blendshapes
            )
            return IrisTrackingResult(
                vertical_ratio=0.5, delta_v=0.0,
                direction="UNAVAILABLE", state="UNAVAILABLE",
                gaze_duration=0.0, gaze_alert=False, is_available=False
            )

        left_ratio = float(np.linalg.norm(px[LEFT_IRIS_CENTER] - px[LEFT_LOWER_LID_INDEX])) / float(
            np.linalg.norm(px[LEFT_UPPER_LID_INDEX] - px[LEFT_LOWER_LID_INDEX])
        )
        right_ratio = float(np.linalg.norm(px[RIGHT_IRIS_CENTER] - px[RIGHT_LOWER_LID_INDEX])) / float(
            np.linalg.norm(px[RIGHT_UPPER_LID_INDEX] - px[RIGHT_LOWER_LID_INDEX])
        )

        # Drop from baseline (positive value indicates looking downwards)
        delta_v = iris_baseline - v_ratio

        # Hybrid detection: blendshape-primary (eyeLookDownLeft/Right avg) when valid,
        # falling back to geometric iris ratio delta when blendshapes are absent/malformed.
        bs_left, bs_right, bs_avg = self._extract_bilateral_blendshape(mesh_result.blendshapes)
        if bs_avg is not None:
            detection_method = "BLENDSHAPE"
            raw_downward = bs_avg >= self.blendshape_down_thresh
        else:
            detection_method = "GEOMETRIC_FALLBACK"
            raw_downward = delta_v >= self.downward_drop_thresh

        # Condition for downward gaze distraction:
        # 1. Downward cue exceeds threshold (blendshape-primary or geometric fallback)
        # 2. Head is facing forward (not turned or already pitched down)
        head_is_forward = (
            abs(head_delta_yaw) <= self.head_yaw_limit_deg and
            abs(head_delta_pitch) <= self.head_pitch_limit_deg
        )

        is_down = raw_downward and head_is_forward

        direction = "DOWN" if raw_downward else "CENTER"
        gaze_duration = 0.0
        gaze_alert = False
        state = "CENTER"

        if is_down:
            if not self.is_looking_down:
                self.is_looking_down = True
                self.down_start_time = timestamp

            gaze_duration = timestamp - self.down_start_time
            state = "DOWNWARD_GAZE"
            gaze_reason = "EYES_DOWN_DETECTED"

            if gaze_duration >= self.gaze_duration_sec:
                gaze_alert = True
        else:
            self._reset_timer()
            state = "CENTER"
            gaze_reason = "HEAD_TURNED_SUPPRESSED" if not head_is_forward else "CENTERED"

        self._set_diagnostics(
            left_ratio, right_ratio, v_ratio, iris_baseline, delta_v,
            head_delta_pitch, head_delta_yaw, gaze_duration, True,
            gaze_reason, mesh_result.blendshapes,
            detection_method=detection_method,
            bs_left=bs_left, bs_right=bs_right, bs_avg=bs_avg
        )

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
        self.last_timestamp = None
        self.last_diagnostics = {}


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

