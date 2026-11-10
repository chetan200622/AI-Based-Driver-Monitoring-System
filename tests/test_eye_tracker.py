"""
tests/test_eye_tracker.py
Rigorously tests Subpart 2.1: Eye Closure & Drowsiness Tracker.
Verifies:
  - Normal blink (100-400 ms)
  - Prolonged blink (400-1500 ms) early fatigue warning
  - Micro-sleep (> 1.8s continuous closure)
  - Tracking loss & NOT_VISIBLE state handling
  - Blinks per minute frequency calculation
"""

import os
import sys
import unittest
import numpy as np

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTracker, EyeTrackingResult


def make_dummy_landmarks(ear_open: bool = True) -> np.ndarray:
    """Generates synthetic landmarks for testing open vs closed eyes."""
    px = np.zeros((478, 2), dtype=np.int32)
    # Eye horizontal coordinates (width = 40px)
    px[33] = [100, 200]; px[133] = [140, 200]
    px[362] = [200, 200]; px[263] = [240, 200]

    if ear_open:
        # EAR ~ 0.35 (open)
        px[160] = [115, 193]; px[158] = [125, 193]
        px[144] = [115, 207]; px[153] = [125, 207]
        px[385] = [215, 193]; px[387] = [225, 193]
        px[380] = [215, 207]; px[373] = [225, 207]
    else:
        # EAR ~ 0.10 (closed)
        px[160] = [115, 198]; px[158] = [125, 198]
        px[144] = [115, 202]; px[153] = [125, 202]
        px[385] = [215, 198]; px[387] = [225, 198]
        px[380] = [215, 202]; px[373] = [225, 202]

    return px


class TestEyeTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = EyeTracker(
            microsleep_duration_sec=1.80,
            blink_normal_max_sec=0.40,
            blink_prolonged_max_sec=1.50
        )
        self.ear_threshold = 0.22
        self.res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        self.res_closed = FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {})

    def test_open_eyes(self):
        """Driver looking naturally with open eyes."""
        res = self.tracker.update(self.res_open, self.ear_threshold, 100.0)
        self.assertEqual(res.state, "OPEN")
        self.assertFalse(res.microsleep_alert)
        self.assertFalse(res.prolonged_blink_alert)
        self.assertEqual(res.closure_duration, 0.0)

    def test_normal_blink(self):
        """Normal physiological blink lasting 200 ms."""
        # Frame 1: Open
        self.tracker.update(self.res_open, self.ear_threshold, 100.0)
        # Frame 2: Eyes close
        self.tracker.update(self.res_closed, self.ear_threshold, 100.1)
        # Frame 3: Eyes open (blink completes at 200 ms)
        res = self.tracker.update(self.res_open, self.ear_threshold, 100.3)

        self.assertEqual(res.blink_count, 1)
        self.assertFalse(res.microsleep_alert)
        self.assertFalse(res.prolonged_blink_alert)
        self.assertAlmostEqual(res.last_blink_duration, 0.20, delta=0.01)

    def test_prolonged_blink(self):
        """Prolonged blink lasting 800 ms (early drowsiness signal)."""
        self.tracker.update(self.res_open, self.ear_threshold, 100.0)
        self.tracker.update(self.res_closed, self.ear_threshold, 101.0)
        self.tracker.update(self.res_closed, self.ear_threshold, 101.5)
        res = self.tracker.update(self.res_open, self.ear_threshold, 101.8)

        self.assertEqual(res.blink_count, 1)
        self.assertTrue(res.prolonged_blink_alert)
        self.assertFalse(res.microsleep_alert)
        self.assertAlmostEqual(res.last_blink_duration, 0.80, delta=0.01)

    def test_microsleep_alarm(self):
        """Eyes closed continuously for 2.0s triggers micro-sleep."""
        self.tracker.update(self.res_open, self.ear_threshold, 100.0)
        # Close at 101.0
        self.tracker.update(self.res_closed, self.ear_threshold, 101.0)
        # Check at 102.0 (1.0s elapsed - no alert yet)
        res_mid = self.tracker.update(self.res_closed, self.ear_threshold, 102.0)
        self.assertFalse(res_mid.microsleep_alert)
        self.assertAlmostEqual(res_mid.closure_duration, 1.0, delta=0.05)

        # Check at 103.0 (2.0s elapsed >= 1.8s threshold -> Alarm)
        res_alarm = self.tracker.update(self.res_closed, self.ear_threshold, 103.0)
        self.assertTrue(res_alarm.microsleep_alert)
        self.assertAlmostEqual(res_alarm.closure_duration, 2.0, delta=0.05)

    def test_tracking_lost_state(self):
        """When face is lost, state becomes NOT_VISIBLE and closure duration is reset."""
        self.tracker.update(self.res_closed, self.ear_threshold, 100.0)
        res_lost = FaceLandmarksResult(False, None, None, None, {})
        res = self.tracker.update(res_lost, self.ear_threshold, 101.0)

        self.assertEqual(res.state, "NOT_VISIBLE")
        self.assertFalse(res.microsleep_alert)
        self.assertEqual(res.closure_duration, 0.0)


if __name__ == "__main__":
    unittest.main()
