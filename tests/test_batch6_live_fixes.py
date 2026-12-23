"""
tests/test_batch6_live_fixes.py
Regression tests for Phase 2.7 Batch 6 (from live webcam validation):
  - Task 1: Tracking loss & partial loss HUD status (never claims green attentive)
  - Task 2: Brief upward mirror check vs sustained upward/downward distraction
  - Task 3: Provisional minimum MAR threshold prevents closed-lip threshold collapse
  - Task 4: Iris gaze diagnostics & blendshape reporting (gaze_reason distinction)
  - Task 5: Relaxed-face calibration instruction message
"""

import os
import sys
import unittest
from unittest.mock import patch
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.calibrator import StartupCalibrator
from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTrackingResult
from modules.perclos import PERCLOSResult
from modules.mouth_tracker import MouthTracker, MouthTrackingResult
from modules.head_pose import HeadPoseTracker, HeadPoseResult
from modules.iris_tracker import IrisGazeTracker
from verify_phase2 import draw_phase2_hud
from tests.test_mouth_tracker import make_synthetic_mouth
from tests.test_head_pose import make_pose_landmarks
from tests.test_batch2_stabilization import make_full_face_landmarks


class TestTrackingLossHudStatus(unittest.TestCase):
    """Task 1: Never show green ATTENTIVE when tracking is lost or partial."""

    def _blank_results(self, eye_state="NOT_VISIBLE", mouth_state="NOT_VISIBLE", pose_state="NOT_VISIBLE", fatigue=False):
        eye_res = EyeTrackingResult(0.0, 0.0, 0.0, eye_state, 0.0, False, False, 0.0, 0, 0.0)
        perclos_res = PERCLOSResult(25.0 if fatigue else 0.0, fatigue, 20.0, 5.0 if fatigue else 0.0, True, 100)
        mouth_res = MouthTrackingResult(0.0, mouth_state, 0.0, False, 0, 0.0, False)
        pose_res = HeadPoseResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "UNKNOWN", pose_state, 0.0, False, False, None, None)
        iris_res = IrisGazeTracker().update(FaceLandmarksResult(False, None, None, None, {}), 0.5, 0.0, 0.0, 10.0)
        return eye_res, perclos_res, mouth_res, pose_res, iris_res

    def test_full_tracking_loss_shows_warning_not_green_attentive(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        eye_r, per_r, m_r, p_r, i_r = self._blank_results("NOT_VISIBLE", "NOT_VISIBLE", "NOT_VISIBLE")
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, eye_r, per_r, m_r, p_r, i_r, 20.0)
        # Banner BGR is (0, 90, 200) blended over black -> dominant R channel, NOT dominant G
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(g) + 40)

    def test_partial_tracking_loss_does_not_show_green_attentive(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        eye_r, per_r, m_r, p_r, i_r = self._blank_results("OPEN", "NORMAL", "NOT_VISIBLE")
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, eye_r, per_r, m_r, p_r, i_r, 20.0)
        # Partial loss uses dark grey banner (45, 45, 45), never green alert text banner
        b, g, r = out[10, 320]
        self.assertEqual(int(r), int(g))

    def test_historical_fatigue_alert_preserved_during_tracking_loss(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        eye_r, per_r, m_r, p_r, i_r = self._blank_results("NOT_VISIBLE", "NOT_VISIBLE", "NOT_VISIBLE", fatigue=True)
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, eye_r, per_r, m_r, p_r, i_r, 20.0)
        # Amber fatigue banner BGR (0, 140, 255)
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(g))
        self.assertGreater(int(g), int(b) + 50)


class TestUpwardAndDownwardDistraction(unittest.TestCase):
    """Task 2: Brief upward mirror check vs sustained upward distraction vs tracking loss."""

    def test_brief_upward_glance_and_sustained_upward_distraction(self):
        tracker = HeadPoseTracker(
            yaw_thresh_deg=26.0, pitch_down_thresh_deg=-20.0,
            pitch_up_thresh_deg=25.0, glance_max_sec=1.50, distraction_sec=1.80
        )
        res_fwd = FaceLandmarksResult(True, None, make_pose_landmarks(0, 0), None, {})
        # Pitch 155 -> 125 => raw diff -30 => negated delta_pitch +30 (> 25 deg UP)
        fake_euler = np.array([[125.0], [0.0], [0.0]], dtype=np.float64)
        fake_decomp = (None, None, None, None, None, None, fake_euler)

        with patch("modules.head_pose.cv2.decomposeProjectionMatrix", return_value=fake_decomp):
            r1 = tracker.update(res_fwd, (155.0, 0.0, 0.0), 640, 480, 100.0)
            r_glance = tracker.update(res_fwd, (155.0, 0.0, 0.0), 640, 480, 101.0)
            self.assertEqual(r_glance.direction, "UP")
            self.assertTrue(r_glance.is_glance)
            self.assertFalse(r_glance.distraction_alert)

            r_dist = tracker.update(res_fwd, (155.0, 0.0, 0.0), 640, 480, 102.0)
            self.assertEqual(r_dist.direction, "UP")
            self.assertEqual(r_dist.state, "DISTRACTED")
            self.assertTrue(r_dist.distraction_alert)

        # Extreme head tilt causing face loss clears distraction to NOT_VISIBLE
        r_lost = tracker.update(FaceLandmarksResult(False, None, None, None, {}), (155.0, 0.0, 0.0), 640, 480, 102.2)
        self.assertEqual(r_lost.state, "NOT_VISIBLE")
        self.assertFalse(r_lost.distraction_alert)

    def test_yaml_exposes_head_pitch_up_deg(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertAlmostEqual(cfg["thresholds"]["head_pitch_up_deg"], 25.0)


class TestMarFloorAndCalibrationRobustness(unittest.TestCase):
    """Tasks 3 & 5: Closed-lip MAR floor prevents false yawning without lips-apart hack."""

    def test_tightly_closed_lips_calibration_uses_min_mar_floor(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        min_floor = cfg["calibration"]["min_mar_threshold"]
        self.assertGreaterEqual(min_floor, 0.30)

        cal = StartupCalibrator(
            duration_seconds=1.0,
            mar_factor=cfg["calibration"]["mar_factor"],
            min_mar_threshold=min_floor,
            min_clean_samples=30,
        )
        # Reproduces user's screenshot: resting closed lips MAR = 0.013
        for _ in range(40):
            cal.raw_ear.append(0.35)
            cal.raw_mar.append(0.013)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)

        ok, _ = cal._finalize_calibration()
        self.assertTrue(ok)
        # Without floor this collapsed to 0.025; with floor it stays >= 0.35
        self.assertAlmostEqual(cal.baselines.mar_threshold, min_floor, places=3)

        # Minor talking/smiling MAR (0.153 observed in screenshot) must stay NORMAL
        mouth = MouthTracker(yawn_sustain_sec=2.50, speech_max_sec=1.50)
        res_minor = FaceLandmarksResult(True, None, make_synthetic_mouth(0.153), None, {})
        for t in (10.0, 12.0, 15.0, 25.0):
            mr = mouth.update(res_minor, cal.baselines.mar_threshold, t)
            self.assertEqual(mr.state, "NORMAL")
            self.assertFalse(mr.yawn_alert)
        self.assertEqual(mouth.yawn_count, 0)

        # Genuine wide yawn (>= 2.5s) still triggers once and closes cleanly
        res_yawn = FaceLandmarksResult(True, None, make_synthetic_mouth(0.75), None, {})
        mouth.update(res_yawn, cal.baselines.mar_threshold, 30.0)
        mr_yawn = mouth.update(res_yawn, cal.baselines.mar_threshold, 32.6)
        self.assertTrue(mr_yawn.yawn_alert)
        self.assertEqual(mr_yawn.yawn_count, 1)
        mr_closed = mouth.update(res_minor, cal.baselines.mar_threshold, 33.0)
        self.assertEqual(mr_closed.state, "NORMAL")
        self.assertFalse(mr_closed.yawn_alert)

    def test_calibration_prompt_requests_relaxed_face(self):
        cal = StartupCalibrator(duration_seconds=8.0)
        cal.start()
        res_ok = FaceLandmarksResult(True, None, make_full_face_landmarks(), None, {})
        done, msg = cal.update(res_ok, 640, 480)
        self.assertFalse(done)
        self.assertIn("relaxed", msg.lower())


class TestIrisDiagnostics(unittest.TestCase):
    """Task 4: Optional diagnostics distinguish centered, suppressed, and unavailable gaze."""

    def test_diagnostics_capture_ratios_reasons_and_blendshapes(self):
        tracker = IrisGazeTracker(downward_drop_thresh=0.22, gaze_duration_sec=1.50)
        px_down = make_full_face_landmarks(left_iris_v=0.20, right_iris_v=0.24)
        bs = {"eyeLookDownLeft": 0.68, "eyeLookDownRight": 0.71}
        res_down = FaceLandmarksResult(True, None, px_down, None, bs)

        # Suppressed by head yaw > 12 deg
        r_sup = tracker.update(res_down, 0.50, 20.0, 0.0, 100.0)
        self.assertEqual(r_sup.state, "CENTER")
        self.assertEqual(tracker.last_diagnostics["gaze_reason"], "HEAD_TURNED_SUPPRESSED")
        self.assertAlmostEqual(tracker.last_diagnostics["left_ratio"], 0.20, places=2)
        self.assertAlmostEqual(tracker.last_diagnostics["right_ratio"], 0.24, places=2)
        self.assertAlmostEqual(tracker.last_diagnostics["eye_look_down_left"], 0.68, places=3)
        self.assertAlmostEqual(tracker.last_diagnostics["eye_look_down_right"], 0.71, places=3)

        # Forward head -> downward gaze detected
        r_dn = tracker.update(res_down, 0.50, 0.0, 0.0, 101.0)
        self.assertEqual(r_dn.state, "DOWNWARD_GAZE")
        self.assertEqual(tracker.last_diagnostics["gaze_reason"], "EYES_DOWN_DETECTED")
        self.assertTrue(tracker.last_diagnostics["is_available"])

        # Invalid baseline -> explicitly tagged
        tracker.update(res_down, 0.50, 0.0, 0.0, 102.0, baseline_valid=False)
        self.assertEqual(tracker.last_diagnostics["gaze_reason"], "BASELINE_INVALID")
        self.assertFalse(tracker.last_diagnostics["is_available"])


if __name__ == "__main__":
    unittest.main()
