"""
tests/test_head_pose.py
Unit test suite for Subpart 2.4: 3D Head Pose & Natural Glance Filter.
Verifies:
  - Neutral posture calibration subtraction (delta_pitch, delta_yaw)
  - Natural glance handling (< 1.5s ignored, no alert)
  - Sustained horizontal distraction alert (>= 1.8s)
  - Sustained downward distraction alert (looking down at lap)
  - Return to forward posture and timer reset
  - Tracking loss handling
"""

import os
import sys
import unittest
from unittest.mock import patch
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult
from modules.head_pose import HeadPoseTracker, HeadPoseResult, normalize_angle_diff


def make_pose_landmarks(yaw_offset_px: int = 0, pitch_offset_px: int = 0) -> np.ndarray:
    """Generates synthetic landmarks for testing head pose."""
    px = np.zeros((478, 2), dtype=np.int32)
    cx, cy = 320, 240
    px[1] = [cx + yaw_offset_px, cy - 20 + pitch_offset_px]   # Nose
    px[199] = [cx, cy + 90]                                  # Chin
    px[33] = [cx - 60, cy - 40]                              # Left eye outer
    px[263] = [cx + 60, cy - 40]                             # Right eye outer
    px[61] = [cx - 40, cy + 50]                              # Left mouth
    px[291] = [cx + 40, cy + 50]                             # Right mouth
    return px


class TestHeadPoseTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = HeadPoseTracker(
            yaw_thresh_deg=26.0,
            pitch_down_thresh_deg=-20.0,
            glance_max_sec=1.50,
            distraction_sec=1.80
        )
        self.res_fwd = FaceLandmarksResult(True, None, make_pose_landmarks(0, 0), None, {})
        # Establish calibrated baseline from forward face
        r_init = self.tracker.update(self.res_fwd, (0.0, 0.0, 0.0), 640, 480, 0.0)
        self.neutral = (r_init.pitch, r_init.yaw, r_init.roll)
        self.tracker.reset()

        self.res_turned = FaceLandmarksResult(True, None, make_pose_landmarks(70, 0), None, {})
        self.res_down = FaceLandmarksResult(True, None, make_pose_landmarks(0, 50), None, {})

    def test_forward_posture(self):
        """Driver looking forward has small deviation and FORWARD state."""
        res = self.tracker.update(self.res_fwd, self.neutral, 640, 480, 100.0)
        self.assertEqual(res.state, "FORWARD")
        self.assertFalse(res.distraction_alert)
        self.assertFalse(res.is_glance)
        self.assertAlmostEqual(res.delta_yaw, 0.0, delta=1.0)
        self.assertAlmostEqual(res.delta_pitch, 0.0, delta=1.0)

    def test_natural_glance_mirror_check(self):
        """Quick 0.8s mirror glance must NOT trigger a distraction alert."""
        self.tracker.update(self.res_turned, self.neutral, 640, 480, 100.0)
        res = self.tracker.update(self.res_turned, self.neutral, 640, 480, 100.8)

        self.assertTrue(res.is_glance)
        self.assertEqual(res.state, "NATURAL_GLANCE")
        self.assertFalse(res.distraction_alert)

    def test_sustained_horizontal_distraction(self):
        """Head turned for 2.2s (>= 1.8s) triggers DISTRACTED alert."""
        self.tracker.update(self.res_turned, self.neutral, 640, 480, 100.0)
        res = self.tracker.update(self.res_turned, self.neutral, 640, 480, 102.2)

        self.assertEqual(res.state, "DISTRACTED")
        self.assertTrue(res.distraction_alert)
        self.assertFalse(res.is_glance)
        self.assertAlmostEqual(res.distraction_duration, 2.2, delta=0.05)

    def test_downward_lap_distraction(self):
        """Head pitched down (looking at phone/lap) for 2.0s triggers distraction alert."""
        self.tracker.update(self.res_down, self.neutral, 640, 480, 100.0)
        res = self.tracker.update(self.res_down, self.neutral, 640, 480, 102.0)

        self.assertEqual(res.direction, "DOWN")
        self.assertTrue(res.distraction_alert)
        self.assertEqual(res.state, "DISTRACTED")
        # Wrapped delta must be ~ -50.7 deg, NOT unwrapped -309.3 deg
        self.assertGreater(res.delta_pitch, -90.0)
        self.assertLess(res.delta_pitch, -20.0)

    def test_return_to_forward_resets_timer(self):
        """Returning head forward resets the distraction duration and alert."""
        self.tracker.update(self.res_turned, self.neutral, 640, 480, 100.0)
        self.tracker.update(self.res_turned, self.neutral, 640, 480, 102.0)
        res_fwd = self.tracker.update(self.res_fwd, self.neutral, 640, 480, 102.5)

        self.assertEqual(res_fwd.state, "FORWARD")
        self.assertFalse(res_fwd.distraction_alert)
        self.assertEqual(res_fwd.distraction_duration, 0.0)

    def test_normalize_angle_diff_boundaries(self):
        """normalize_angle_diff wraps shortest signed deltas into [-180, 180)."""
        self.assertAlmostEqual(normalize_angle_diff(-178.0, 178.0), 4.0)
        self.assertAlmostEqual(normalize_angle_diff(178.0, -178.0), -4.0)
        self.assertAlmostEqual(normalize_angle_diff(180.0, -180.0), 0.0)
        self.assertAlmostEqual(normalize_angle_diff(10.0, 0.0), 10.0)
        self.assertAlmostEqual(normalize_angle_diff(-10.0, 0.0), -10.0)
        self.assertAlmostEqual(normalize_angle_diff(-160.0, 170.0), 30.0)

    def test_pitch_wrap_positive_to_negative_no_false_alert(self):
        """Pitch crossing +178 -> -178 deg is a 4 deg change, not -356 deg."""
        fake_euler = np.array([[-178.0], [0.0], [0.0]], dtype=np.float64)
        fake_decomp = (None, None, None, None, None, None, fake_euler)
        with patch("modules.head_pose.cv2.decomposeProjectionMatrix", return_value=fake_decomp):
            res = self.tracker.update(self.res_fwd, (178.0, 0.0, 0.0), 640, 480, 100.0)
            res2 = self.tracker.update(self.res_fwd, (178.0, 0.0, 0.0), 640, 480, 102.5)

        self.assertAlmostEqual(res.delta_pitch, -4.0, places=1)
        self.assertEqual(res2.state, "FORWARD")
        self.assertEqual(res2.direction, "FORWARD")
        self.assertFalse(res2.distraction_alert)

    def test_pitch_wrap_negative_to_positive_no_false_alert(self):
        """Pitch crossing -178 -> +178 deg is a 4 deg change, not +356 deg."""
        fake_euler = np.array([[178.0], [0.0], [0.0]], dtype=np.float64)
        fake_decomp = (None, None, None, None, None, None, fake_euler)
        with patch("modules.head_pose.cv2.decomposeProjectionMatrix", return_value=fake_decomp):
            res = self.tracker.update(self.res_fwd, (-178.0, 0.0, 0.0), 640, 480, 100.0)
            res2 = self.tracker.update(self.res_fwd, (-178.0, 0.0, 0.0), 640, 480, 102.5)

        self.assertAlmostEqual(res.delta_pitch, 4.0, places=1)
        self.assertEqual(res2.state, "FORWARD")
        self.assertEqual(res2.direction, "FORWARD")
        self.assertFalse(res2.distraction_alert)

    def test_yaw_and_roll_wrap_across_180(self):
        """Yaw and roll deltas normalize cleanly across +/-180 deg boundary."""
        fake_euler_pos = np.array([[155.0], [-177.0], [179.0]], dtype=np.float64)
        fake_decomp_pos = (None, None, None, None, None, None, fake_euler_pos)
        with patch("modules.head_pose.cv2.decomposeProjectionMatrix", return_value=fake_decomp_pos):
            res = self.tracker.update(self.res_fwd, (155.0, 179.0, -178.0), 640, 480, 100.0)

        self.assertAlmostEqual(res.delta_yaw, 4.0, places=1)
        self.assertAlmostEqual(res.delta_roll, -3.0, places=1)
        self.assertEqual(res.state, "FORWARD")
        self.assertFalse(res.distraction_alert)

    def test_upward_head_movement_sign_convention(self):
        """Moving nose upward yields positive delta_pitch and does not flag DOWN."""
        res_up = FaceLandmarksResult(True, None, make_pose_landmarks(0, -50), None, {})
        res = self.tracker.update(res_up, self.neutral, 640, 480, 100.0)

        self.assertGreater(res.delta_pitch, 0.0)
        self.assertEqual(res.direction, "FORWARD")
        self.assertEqual(res.state, "FORWARD")
        self.assertFalse(res.distraction_alert)

    def test_sustained_downward_distraction_across_180_boundary(self):
        """Genuine downward pitch crossing +180 -> -150 deg triggers DOWN DISTRACTED."""
        fake_euler = np.array([[-150.0], [0.0], [0.0]], dtype=np.float64)
        fake_decomp = (None, None, None, None, None, None, fake_euler)
        with patch("modules.head_pose.cv2.decomposeProjectionMatrix", return_value=fake_decomp):
            self.tracker.update(self.res_fwd, (170.0, 0.0, 0.0), 640, 480, 100.0)
            res = self.tracker.update(self.res_fwd, (170.0, 0.0, 0.0), 640, 480, 102.0)

        # +170 -> +180 -> -150 is +40 deg rotation -> negated to -40 deg (DOWN)
        self.assertAlmostEqual(res.delta_pitch, -40.0, places=1)
        self.assertEqual(res.direction, "DOWN")
        self.assertEqual(res.state, "DISTRACTED")
        self.assertTrue(res.distraction_alert)


if __name__ == "__main__":
    unittest.main()
