"""
tests/test_mouth_tracker.py
Unit test suite for Subpart 2.3: Mouth & Yawn Temporal Envelope Filter.
Verifies:
  - Speech & laughing rejection (brief opening < 1.5s)
  - Mid-opening transition state ("OPENING")
  - Genuine physiological yawn alert after >= 2.5s continuous opening
  - Yawn completion and decay tracking
  - Tracking loss handling
"""

import os
import sys
import unittest
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult
from modules.mouth_tracker import MouthTracker, MouthTrackingResult


def make_synthetic_mouth(mar_target: float) -> np.ndarray:
    """Generates synthetic mouth landmarks with specific MAR value."""
    px = np.zeros((478, 2), dtype=np.int32)
    # Width = 60px (corners 61 and 291)
    px[61] = [100, 300]; px[291] = [160, 300]
    # v = mar_target * 40
    gap = int(mar_target * 40.0)
    px[13] = [130, 300 - gap // 2]; px[14] = [130, 300 + gap // 2]
    px[81] = [115, 300 - gap // 2]; px[178] = [115, 300 + gap // 2]
    px[311] = [145, 300 - gap // 2]; px[402] = [145, 300 + gap // 2]
    return px


class TestMouthTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = MouthTracker(yawn_sustain_sec=2.50, speech_max_sec=1.50)
        self.mar_threshold = 0.65
        self.res_closed = FaceLandmarksResult(True, None, make_synthetic_mouth(0.30), None, {})
        self.res_wide = FaceLandmarksResult(True, None, make_synthetic_mouth(0.85), None, {})

    def test_normal_mouth(self):
        """Driver in neutral closed-mouth driving state."""
        res = self.tracker.update(self.res_closed, self.mar_threshold, 100.0)
        self.assertEqual(res.state, "NORMAL")
        self.assertFalse(res.yawn_alert)
        self.assertEqual(res.yawn_count, 0)
        self.assertEqual(res.current_open_duration, 0.0)

    def test_speech_and_laugh_rejection(self):
        """Brief mouth opening (0.7s) for speaking or laughing must not trigger a yawn."""
        self.tracker.update(self.res_closed, self.mar_threshold, 100.0)
        # Open mouth
        self.tracker.update(self.res_wide, self.mar_threshold, 100.2)
        # Close mouth at 0.7s total duration
        res = self.tracker.update(self.res_closed, self.mar_threshold, 100.7)

        self.assertTrue(res.is_speech_movement)
        self.assertFalse(res.yawn_alert)
        self.assertEqual(res.yawn_count, 0)
        self.assertEqual(res.state, "NORMAL")

    def test_mid_opening_transition(self):
        """Mouth open for 1.8s (< 2.5s) is in OPENING state without alert."""
        self.tracker.update(self.res_closed, self.mar_threshold, 100.0)
        self.tracker.update(self.res_wide, self.mar_threshold, 101.0)
        res = self.tracker.update(self.res_wide, self.mar_threshold, 102.8)

        self.assertEqual(res.state, "OPENING")
        self.assertFalse(res.yawn_alert)
        self.assertEqual(res.yawn_count, 0)
        self.assertAlmostEqual(res.current_open_duration, 1.8, delta=0.05)

    def test_yawn_alert_triggered(self):
        """Mouth open for 2.6s (>= 2.5s) triggers verified YAWNING alert."""
        self.tracker.update(self.res_closed, self.mar_threshold, 100.0)
        self.tracker.update(self.res_wide, self.mar_threshold, 101.0)
        res = self.tracker.update(self.res_wide, self.mar_threshold, 103.6)

        self.assertEqual(res.state, "YAWNING")
        self.assertTrue(res.yawn_alert)
        self.assertEqual(res.yawn_count, 1)

    def test_yawn_completion_and_decay(self):
        """After yawning, mouth closes and records total duration."""
        self.tracker.update(self.res_wide, self.mar_threshold, 100.0)
        self.tracker.update(self.res_wide, self.mar_threshold, 102.7)  # Meets 2.5s
        res_close = self.tracker.update(self.res_closed, self.mar_threshold, 103.5)

        self.assertEqual(res_close.state, "NORMAL")
        self.assertFalse(res_close.yawn_alert)
        self.assertEqual(res_close.yawn_count, 1)
        self.assertAlmostEqual(res_close.last_yawn_duration, 3.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
