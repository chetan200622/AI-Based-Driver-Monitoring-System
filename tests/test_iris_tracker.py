"""
tests/test_iris_tracker.py
Unit test suite for Subpart 2.5: Iris Gaze Tracking [Experimental].
Verifies:
  - Center gaze normal state
  - Brief downward glance rejection (< 1.5s)
  - Sustained downward distraction alert (>= 1.5s) with head forward
  - Gaze suppressed when head is already turned away
  - Eye occlusion / closed eye unavailability handling
"""

import os
import sys
import unittest
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult, LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER
from modules.iris_tracker import IrisGazeTracker, IrisTrackingResult


def make_iris_px(v_ratio: float = 0.50, opening: int = 20) -> np.ndarray:
    """Generates synthetic eye/iris landmarks for given vertical ratio."""
    px = np.zeros((478, 2), dtype=np.int32)
    # Left eye
    px[159] = [120, 200 - opening // 2]
    px[145] = [120, 200 + opening // 2]
    y_l = int((200 + opening // 2) - (v_ratio * opening))
    px[LEFT_IRIS_CENTER] = [120, y_l]

    # Right eye
    px[386] = [220, 200 - opening // 2]
    px[374] = [220, 200 + opening // 2]
    y_r = int((200 + opening // 2) - (v_ratio * opening))
    px[RIGHT_IRIS_CENTER] = [220, y_r]
    return px


class TestIrisGazeTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = IrisGazeTracker(downward_drop_thresh=0.20, gaze_duration_sec=1.50)
        self.baseline_v = 0.50
        self.res_center = FaceLandmarksResult(True, None, make_iris_px(0.50), None, {})
        self.res_down = FaceLandmarksResult(True, None, make_iris_px(0.20), None, {})  # Drop = 0.30 >= 0.20

    def test_center_gaze(self):
        """Looking straight ahead maintains CENTER state."""
        res = self.tracker.update(self.res_center, self.baseline_v, 0.0, 0.0, 100.0)
        self.assertEqual(res.state, "CENTER")
        self.assertFalse(res.gaze_alert)
        self.assertTrue(res.is_available)

    def test_brief_downward_glance(self):
        """Glancing down briefly (0.8s) must NOT trigger a distraction alert."""
        self.tracker.update(self.res_down, self.baseline_v, 0.0, 0.0, 100.0)
        res = self.tracker.update(self.res_down, self.baseline_v, 0.0, 0.0, 100.8)

        self.assertEqual(res.state, "DOWNWARD_GAZE")
        self.assertFalse(res.gaze_alert)
        self.assertAlmostEqual(res.gaze_duration, 0.8, delta=0.05)

    def test_sustained_downward_distraction(self):
        """Sustained downward gaze for 2.0s (>= 1.5s) triggers alert."""
        self.tracker.update(self.res_down, self.baseline_v, 0.0, 0.0, 100.0)
        res = self.tracker.update(self.res_down, self.baseline_v, 0.0, 0.0, 102.0)

        self.assertEqual(res.state, "DOWNWARD_GAZE")
        self.assertTrue(res.gaze_alert)
        self.assertAlmostEqual(res.gaze_duration, 2.0, delta=0.05)

    def test_gaze_suppressed_when_head_turned(self):
        """If head is already turned (yaw > 12°), gaze alert is suppressed."""
        self.tracker.update(self.res_down, self.baseline_v, 25.0, 0.0, 100.0)
        res = self.tracker.update(self.res_down, self.baseline_v, 25.0, 0.0, 102.0)

        # Head pose handles turned head, so iris gaze does not duplicate alert
        self.assertEqual(res.state, "CENTER")
        self.assertFalse(res.gaze_alert)

    def test_closed_eyes_unavailability(self):
        """When eyes are closed (opening < 4px), gaze is UNAVAILABLE."""
        res_closed = FaceLandmarksResult(True, None, make_iris_px(0.50, opening=2), None, {})
        res = self.tracker.update(res_closed, self.baseline_v, 0.0, 0.0, 100.0)

        self.assertEqual(res.state, "UNAVAILABLE")
        self.assertFalse(res.is_available)
        self.assertFalse(res.gaze_alert)


if __name__ == "__main__":
    unittest.main()
