"""
modules/mouth_tracker.py
Mouth Aspect Ratio (MAR) calculation with Attack-Sustain-Decay temporal envelope filter.
Distinguishes true physiological yawns (sustained opening >= 2.5s) from speech, laughing, and singing.
"""

import os
import sys
import numpy as np
from typing import Optional, NamedTuple

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult, MOUTH_MAR_INDICES, are_landmarks_valid
from core.calibrator import calculate_mar


class MouthTrackingResult(NamedTuple):
    """Encapsulates mouth telemetry and yawn event classification."""
    mar: float
    state: str                     # "NORMAL", "OPENING", "YAWNING", "NOT_VISIBLE"
    current_open_duration: float   # Elapsed seconds mouth has been open above threshold
    yawn_alert: bool               # True if mouth open >= sustain threshold (>= 2.5s)
    yawn_count: int                # Total verified yawns this drive session
    last_yawn_duration: float      # Duration in seconds of most recent yawn
    is_speech_movement: bool       # True if brief mouth opening (< 1.5s) was rejected


class MouthTracker:
    """
    Monitors Mouth Aspect Ratio (MAR) and applies an envelope filter to detect yawns.
    """

    def __init__(
        self,
        yawn_sustain_sec: float = 2.50,
        yawn_attack_max_sec: float = 1.00,
        speech_max_sec: float = 1.50,
        recovery_grace_sec: float = 0.0,
        max_frame_gap_sec: Optional[float] = None
    ):
        self.yawn_sustain_sec = yawn_sustain_sec
        self.yawn_attack_max_sec = yawn_attack_max_sec  # Reserved for future attack-phase check (currently unused)
        self.speech_max_sec = speech_max_sec
        self.recovery_grace_sec = max(0.0, recovery_grace_sec)
        self.max_frame_gap_sec = max_frame_gap_sec

        # State variables
        self.is_open: bool = False
        self.open_start_time: Optional[float] = None
        self.recovery_start_time: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.yawn_alert_triggered: bool = False
        self.yawn_count: int = 0
        self.last_yawn_duration: float = 0.0

    def _clear_active_opening(self) -> None:
        self.is_open = False
        self.open_start_time = None
        self.recovery_start_time = None
        self.yawn_alert_triggered = False

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        mar_threshold: float,
        timestamp: float
    ) -> MouthTrackingResult:
        """
        Updates mouth tracking state and temporal envelope filter.

        Args:
            mesh_result: Detection result from FaceMeshDetector
            mar_threshold: Driver's calibrated MAR threshold (typically baseline * 1.95)
            timestamp: Monotonic timestamp in seconds

        Returns:
            MouthTrackingResult with current duration, state, and yawn flags.
        """
        if self.last_timestamp is not None:
            gap = timestamp - self.last_timestamp
            if gap < 0.0 or (self.max_frame_gap_sec is not None and gap > self.max_frame_gap_sec):
                self._clear_active_opening()
        self.last_timestamp = timestamp

        # If face is lost or mouth landmarks are malformed/non-finite
        if not mesh_result.detected or not are_landmarks_valid(mesh_result.landmarks_px, MOUTH_MAR_INDICES):
            if self.is_open or self.recovery_start_time is not None:
                self._clear_active_opening()

            return MouthTrackingResult(
                mar=0.0,
                state="NOT_VISIBLE",
                current_open_duration=0.0,
                yawn_alert=False,
                yawn_count=self.yawn_count,
                last_yawn_duration=self.last_yawn_duration,
                is_speech_movement=False
            )

        px = mesh_result.landmarks_px
        mouth_span = float(np.linalg.norm(px[MOUTH_MAR_INDICES[0]] - px[MOUTH_MAR_INDICES[4]]))
        mar = calculate_mar(px, MOUTH_MAR_INDICES)
        if mouth_span < 1e-3 or not np.isfinite(mar):
            self._clear_active_opening()
            return MouthTrackingResult(
                mar=0.0,
                state="NOT_VISIBLE",
                current_open_duration=0.0,
                yawn_alert=False,
                yawn_count=self.yawn_count,
                last_yawn_duration=self.last_yawn_duration,
                is_speech_movement=False
            )

        open_duration = 0.0
        yawn_alert = False
        is_speech = False
        state = "NORMAL"

        if mar >= mar_threshold:
            # Mouth is above threshold (opening or yawning)
            self.recovery_start_time = None
            if not self.is_open:
                self.is_open = True
                self.open_start_time = timestamp
                self.yawn_alert_triggered = False

            open_duration = timestamp - self.open_start_time

            if open_duration < self.yawn_sustain_sec:
                state = "OPENING"
            else:
                state = "YAWNING"
                yawn_alert = True
                # Register the yawn once as soon as it meets the 2.5s sustain requirement
                if not self.yawn_alert_triggered:
                    self.yawn_alert_triggered = True
                    self.yawn_count += 1

        else:
            # Mouth is below threshold (closed / normal)
            if self.is_open:
                if self.recovery_grace_sec > 0.0:
                    if self.recovery_start_time is None:
                        self.recovery_start_time = timestamp
                    if (timestamp - self.recovery_start_time) < self.recovery_grace_sec:
                        open_duration = max(0.0, self.recovery_start_time - self.open_start_time)
                        if open_duration < self.yawn_sustain_sec:
                            state = "OPENING"
                        else:
                            state = "YAWNING"
                            yawn_alert = True
                        return MouthTrackingResult(
                            mar=round(mar, 3),
                            state=state,
                            current_open_duration=round(open_duration, 2),
                            yawn_alert=yawn_alert,
                            yawn_count=self.yawn_count,
                            last_yawn_duration=round(self.last_yawn_duration, 2),
                            is_speech_movement=False
                        )
                    end_time = self.recovery_start_time
                else:
                    end_time = timestamp

                # Mouth was open and has now closed
                total_duration = end_time - (self.open_start_time if self.open_start_time is not None else end_time)

                if self.yawn_alert_triggered:
                    # Verified full yawn completed
                    self.last_yawn_duration = total_duration
                elif total_duration < self.speech_max_sec:
                    # Brief opening (< 1.5s): typical of speech, singing, or laughing
                    is_speech = True

                self._clear_active_opening()

            state = "NORMAL"

        return MouthTrackingResult(
            mar=round(mar, 3),
            state=state,
            current_open_duration=round(open_duration, 2),
            yawn_alert=yawn_alert,
            yawn_count=self.yawn_count,
            last_yawn_duration=round(self.last_yawn_duration, 2),
            is_speech_movement=is_speech
        )

    def reset(self) -> None:
        """Reset internal trackers."""
        self._clear_active_opening()
        self.last_timestamp = None
        self.yawn_count = 0
        self.last_yawn_duration = 0.0


if __name__ == "__main__":
    print("[TEST] Running MouthTracker standalone verification...")
    tracker = MouthTracker(yawn_sustain_sec=2.5, speech_max_sec=1.5)
    thresh = 0.70

    # Helper to create dummy mouth landmarks
    def make_mouth_px(mar_val: float) -> np.ndarray:
        px = np.zeros((478, 2), dtype=np.int32)
        # Width = 60px (corners 61 and 291)
        px[61] = [100, 300]; px[291] = [160, 300]
        # Vertical gap determined by target MAR: MAR = (v1+v2+v3)/(2*60) -> 3*v / 120 = v / 40 -> v = MAR * 40
        gap = int(mar_val * 40.0)
        px[13] = [130, 300 - gap // 2]; px[14] = [130, 300 + gap // 2]
        px[81] = [115, 300 - gap // 2]; px[178] = [115, 300 + gap // 2]
        px[311] = [145, 300 - gap // 2]; px[402] = [145, 300 + gap // 2]
        return px

    res_normal = FaceLandmarksResult(True, None, make_mouth_px(0.30), None, {})
    res_wide = FaceLandmarksResult(True, None, make_mouth_px(0.85), None, {})

    t0 = 100.0
    # 1. Normal speech test: mouth opens for 0.8s and closes
    tracker.update(res_normal, thresh, t0)
    tracker.update(res_wide, thresh, t0 + 0.3)
    r_speech = tracker.update(res_normal, thresh, t0 + 0.8)
    assert r_speech.is_speech_movement and not r_speech.yawn_alert and r_speech.yawn_count == 0
    print(f"[TEST] Brief speech/laughter (0.8s) rejected correctly (No false yawn) - OK")

    # 2. Genuine yawn test: mouth opens continuously for 3.0s
    tracker.update(res_wide, thresh, t0 + 1.0)
    tracker.update(res_wide, thresh, t0 + 2.5)  # 1.5s open -> OPENING
    r_mid = tracker.update(res_wide, thresh, t0 + 3.0)  # 2.0s open -> OPENING
    assert not r_mid.yawn_alert and r_mid.state == "OPENING"

    r_yawn = tracker.update(res_wide, thresh, t0 + 3.6)  # 2.6s open >= 2.5s -> YAWNING
    assert r_yawn.yawn_alert and r_yawn.state == "YAWNING" and r_yawn.yawn_count == 1
    print(f"[TEST] Genuine sustained yawn (2.6s) detected correctly (Count: {r_yawn.yawn_count}) - OK")

    # Close mouth after yawn
    r_closed = tracker.update(res_normal, thresh, t0 + 4.5)
    assert r_closed.state == "NORMAL" and r_closed.last_yawn_duration >= 3.0
    print(f"[TEST] Yawn decay and reset verified (Last duration: {r_closed.last_yawn_duration}s) - OK")

    print("[TEST] MouthTracker tests passed successfully!")

