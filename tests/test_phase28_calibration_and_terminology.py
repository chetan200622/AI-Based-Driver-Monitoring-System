"""
tests/test_phase28_calibration_and_terminology.py
Unit tests for Phase 2.8 Tasks 2 & 3:
  - Baseline validation (closed eyes, unrealistic MAR, NaN rejection, valid ranges)
  - Manual runtime recalibration preserving incident counts & historical PERCLOS
  - Scientifically accurate alert terminology across HUD states
"""

import os
import sys
import unittest
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.calibrator import StartupCalibrator, CalibrationBaselines
from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTracker, EyeTrackingResult
from modules.perclos import PERCLOSCalculator, PERCLOSResult
from modules.mouth_tracker import MouthTracker, MouthTrackingResult
from modules.head_pose import HeadPoseTracker, HeadPoseResult
from modules.iris_tracker import IrisGazeTracker, IrisTrackingResult
from verify_phase2 import (
    AlertHoldTimer,
    begin_manual_recalibration,
    step_phase2_pipeline,
    build_hud_status_lines,
)
from tests.test_batch2_stabilization import make_full_face_landmarks


class TestCalibrationBaselineValidation(unittest.TestCase):
    """Task 2A: Reject closed-eye, wide-open-mouth, and non-finite baselines."""

    def test_rejects_closed_eye_baseline(self):
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30, min_valid_ear_baseline=0.12)
        for _ in range(40):
            cal.raw_ear.append(0.08)
            cal.raw_mar.append(0.20)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)
        ok, msg = cal._finalize_calibration()
        self.assertFalse(ok)
        self.assertFalse(cal.is_calibrated)
        self.assertIsNotNone(cal.last_failure_reason)
        self.assertIn("EAR", msg)

    def test_rejects_unrealistic_mar_baseline(self):
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30, max_valid_mar_baseline=0.60)
        for _ in range(40):
            cal.raw_ear.append(0.32)
            cal.raw_mar.append(0.82)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)
        ok, msg = cal._finalize_calibration()
        self.assertFalse(ok)
        self.assertFalse(cal.is_calibrated)
        self.assertIn("MAR", msg)

    def test_nan_landmarks_skipped_during_calibration_update(self):
        cal = StartupCalibrator(duration_seconds=8.0)
        cal.start()
        bad_px = make_full_face_landmarks()
        bad_px[1, 0] = np.nan
        done, msg = cal.update(FaceLandmarksResult(True, None, bad_px, None, {}), 640, 480)
        self.assertFalse(done)
        self.assertEqual(len(cal.raw_ear), 0)


class TestManualRuntimeRecalibration(unittest.TestCase):
    """Task 2B: Manual recalibration preserves counters/PERCLOS and resets transient timers."""

    def test_recalibration_preserves_counts_and_perclos_while_resetting_timers(self):
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30, min_mar_threshold=0.35)
        eye = EyeTracker()
        perclos = PERCLOSCalculator()
        mouth = MouthTracker()
        pose = HeadPoseTracker()
        iris = IrisGazeTracker()
        hold = AlertHoldTimer(hold_sec=1.50)

        # Simulate prior armed state with history and active transient timers
        cal.is_calibrated = True
        old_base = CalibrationBaselines(0.32, 0.23, 0.05, 0.35, 155.0, 0.0, 0.0, 0.50, 120, True)
        cal.baselines = old_base
        eye.blink_count = 12
        eye.is_closed = True
        eye.closure_start_time = 50.0
        mouth.yawn_count = 2
        mouth.is_open = True
        pose.is_looking_away = True
        iris.is_looking_down = True
        hold.update(True, 50.0)
        perclos.update("CLOSED", 50.0)

        saved = begin_manual_recalibration(cal, eye, mouth, pose, iris, hold)
        self.assertEqual(saved, old_base)
        self.assertFalse(cal.is_calibrated)
        # Transient timers cleared
        self.assertFalse(eye.is_closed)
        self.assertFalse(mouth.is_open)
        self.assertFalse(pose.is_looking_away)
        self.assertFalse(iris.is_looking_down)
        self.assertIsNone(hold.active_until)
        # Incident counts and PERCLOS history preserved
        self.assertEqual(eye.blink_count, 12)
        self.assertEqual(mouth.yawn_count, 2)
        self.assertEqual(len(perclos.history), 1)

        # Populate new valid calibration samples and complete with preserve_history=True
        for _ in range(40):
            cal.raw_ear.append(0.34)
            cal.raw_mar.append(0.02)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.55)
        cal.start_time = 0.0

        res_ok = FaceLandmarksResult(True, None, make_full_face_landmarks(), None, {})
        out = step_phase2_pipeline(
            cal, res_ok, 640, 480, 100.0, eye, perclos, mouth, pose, iris, preserve_history=True
        )
        self.assertTrue(out[0])
        self.assertAlmostEqual(cal.baselines.ear_baseline, 0.34, places=2)
        self.assertEqual(eye.blink_count, 12)
        self.assertEqual(mouth.yawn_count, 2)
        self.assertEqual(len(perclos.history), 1)


class TestScientificAlertTerminology(unittest.TestCase):
    """Task 3: HUD alert wording accurately reflects RGB-camera measurements."""

    def _res(self, **kw):
        eye_r = EyeTrackingResult(
            0.3, 0.3, 0.3, kw.get("eye_state", "OPEN"),
            kw.get("closure_dur", 0.0), kw.get("microsleep", False),
            kw.get("prolonged", False), 0.8, 1, 10.0
        )
        per_r = PERCLOSResult(kw.get("perclos_pct", 0.0), kw.get("perclos_alert", False), 30.0, 0.0, True, 300)
        m_r = MouthTrackingResult(0.2, kw.get("mouth_state", "NORMAL"), 0.0, False, 0, 0.0, False)
        p_r = HeadPoseResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "LEFT", kw.get("pose_state", "FORWARD"), 2.0, kw.get("head_dev", False), False, None, None)
        i_r = IrisTrackingResult(0.5, 0.0, "DOWN" if kw.get("gaze", False) else "CENTER", "DOWNWARD_GAZE" if kw.get("gaze", False) else "CENTER", 1.8 if kw.get("gaze", False) else 0.0, kw.get("gaze", False), True)
        return eye_r, per_r, m_r, p_r, i_r

    def test_terminology_mapping(self):
        _, p_ms, _, _, _ = build_hud_status_lines(True, "ACTIVE", *self._res(microsleep=True, closure_dur=2.1))
        self.assertIn("POSSIBLE MICRO-SLEEP", p_ms)

        _, p_hd, _, _, _ = build_hud_status_lines(True, "ACTIVE", *self._res(head_dev=True))
        self.assertIn("SUSTAINED HEAD DEVIATION", p_hd)

        _, p_gz, _, _, _ = build_hud_status_lines(True, "ACTIVE", *self._res(gaze=True))
        self.assertIn("POSSIBLE VISUAL DISTRACTION", p_gz)

        _, p_pb, _, _, _ = build_hud_status_lines(True, "ACTIVE", *self._res(prolonged=True))
        self.assertIn("PROLONGED EYE CLOSURE", p_pb)

        _, p_ok, _, _, _ = build_hud_status_lines(True, "ACTIVE", *self._res())
        self.assertIn("NO DETECTED BEHAVIOURAL WARNING", p_ok)


if __name__ == "__main__":
    unittest.main()
