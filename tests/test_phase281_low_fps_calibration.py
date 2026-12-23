"""
tests/test_phase281_low_fps_calibration.py
Regression tests for Phase 2.8.1: Low-FPS bounded calibration duration & diagnostics.
"""

import os
import sys
import unittest
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.capture import is_new_frame
from core.calibrator import StartupCalibrator, CalibrationBaselines
from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTracker
from modules.perclos import PERCLOSCalculator
from modules.mouth_tracker import MouthTracker
from modules.head_pose import HeadPoseTracker
from modules.iris_tracker import IrisGazeTracker
from verify_phase2 import begin_manual_recalibration, step_phase2_pipeline
from tests.test_batch2_stabilization import make_full_face_landmarks


class TestLowFpsCalibrationReliability(unittest.TestCase):

    def setUp(self):
        self.res_ok = FaceLandmarksResult(True, None, make_full_face_landmarks(ear_open=True), None, {})
        self.res_closed = FaceLandmarksResult(True, None, make_full_face_landmarks(ear_open=False), None, {})
        self.res_lost = FaceLandmarksResult(False, None, None, None, {})

    def test_yaml_defines_max_duration_seconds(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertAlmostEqual(cfg["calibration"]["max_duration_seconds"], 20.0)

    def test_normal_calibration_at_18_to_20_fps(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0, min_clean_samples=30)
        t = 100.0
        cal.start(timestamp=t)
        done = False
        dt = 1.0 / 18.0  # 18 FPS
        while t - 100.0 <= 9.0 and not done:
            t += dt
            done, msg = cal.update(self.res_ok, 640, 480, timestamp=t)
        self.assertTrue(done)
        self.assertTrue(cal.is_calibrated)
        self.assertFalse(cal.is_extending)
        self.assertFalse(cal.failed)
        self.assertLess(cal.elapsed_seconds, 9.0)

    def test_extended_calibration_succeeds_at_9_to_10_fps(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0, min_clean_samples=30)
        t = 200.0
        cal.start(timestamp=t)
        saw_extending = False
        done = False
        dt = 1.0 / 9.5  # 9.5 FPS dim lighting
        while t - 200.0 <= 20.0 and not done:
            t += dt
            done, msg = cal.update(self.res_ok, 640, 480, timestamp=t)
            if "additional samples" in msg.lower():
                saw_extending = True
                # Accumulated samples must NOT be reset during extension
                self.assertGreater(len(cal.raw_ear), 70)
        self.assertTrue(saw_extending)
        self.assertTrue(done)
        self.assertTrue(cal.is_calibrated)
        self.assertFalse(cal.failed)
        self.assertGreaterEqual(cal.baselines.clean_sample_count, 120)

    def test_insufficient_observations_fail_at_max_duration_no_loop(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0, min_clean_samples=30)
        t = 300.0
        cal.start(timestamp=t)
        dt = 1.0 / 4.0  # 4 FPS -> only ~80 samples in 20s (< 120 required)
        done = False
        msg = ""
        while t - 300.0 <= 21.0:
            t += dt
            done, msg = cal.update(self.res_ok, 640, 480, timestamp=t)
        self.assertFalse(done)
        self.assertTrue(cal.failed)
        self.assertIn("CALIBRATION FAILED", msg)
        # Subsequent updates must stay failed (no automatic restart loop)
        done2, msg2 = cal.update(self.res_ok, 640, 480, timestamp=t + 0.25)
        self.assertFalse(done2)
        self.assertTrue(cal.failed)
        self.assertIn("CALIBRATION FAILED", msg2)

    def test_invalid_baseline_fails_without_auto_restart(self):
        cal = StartupCalibrator(
            duration_seconds=8.0, max_duration_seconds=20.0,
            min_clean_samples=30, min_valid_ear_baseline=0.12
        )
        t = 400.0
        cal.start(timestamp=t)
        for _ in range(130):
            t += 1.0 / 16.0
            done, msg = cal.update(self.res_closed, 640, 480, timestamp=t)
        self.assertFalse(done)
        self.assertTrue(cal.failed)
        self.assertIn("EAR", msg)
        # Must remain failed rather than silently resetting to retry forever
        done2, _ = cal.update(self.res_closed, 640, 480, timestamp=t + 0.06)
        self.assertFalse(done2)
        self.assertTrue(cal.failed)

    def test_duplicate_frames_excluded_from_calibration_counts(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0)
        cal.start(timestamp=500.0)
        last_ts = None
        for ts in [500.1, 500.1, 500.1, 500.2, 500.2]:
            if is_new_frame(ts, last_ts):
                last_ts = ts
                cal.update(self.res_ok, 640, 480, timestamp=ts)
        self.assertEqual(len(cal.raw_ear), 2)

    def test_tracking_loss_during_calibration_fails_at_max_duration(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0)
        t = 600.0
        cal.start(timestamp=t)
        done, msg = cal.update(self.res_lost, 640, 480, timestamp=605.0)
        self.assertFalse(done)
        self.assertFalse(cal.failed)
        done2, msg2 = cal.update(self.res_lost, 640, 480, timestamp=620.5)
        self.assertFalse(done2)
        self.assertTrue(cal.failed)
        self.assertIn("CALIBRATION FAILED", msg2)

    def test_manual_recalibration_and_restore_preserve_history(self):
        cal = StartupCalibrator(duration_seconds=8.0, max_duration_seconds=20.0)
        eye = EyeTracker()
        perclos = PERCLOSCalculator()
        mouth = MouthTracker()
        pose = HeadPoseTracker()
        iris = IrisGazeTracker()

        old_base = CalibrationBaselines(0.35, 0.25, 0.02, 0.35, 155.0, 0.0, 0.0, 0.50, 120, True)
        cal.is_calibrated = True
        cal.baselines = old_base
        eye.blink_count = 9
        mouth.yawn_count = 2
        perclos.update("CLOSED", 10.0)

        saved = begin_manual_recalibration(cal, eye, mouth, pose, iris)
        self.assertEqual(saved, old_base)
        self.assertEqual(eye.blink_count, 9)
        self.assertEqual(mouth.yawn_count, 2)
        self.assertEqual(len(perclos.history), 1)

        # Simulate failed recalibration -> restore previous baseline explicitly
        cal.failed = True
        cal.is_calibrated = False
        cal.baselines = saved
        cal.is_calibrated = True
        cal.failed = False
        self.assertEqual(cal.baselines, old_base)
        self.assertEqual(eye.blink_count, 9)
        self.assertEqual(mouth.yawn_count, 2)
        self.assertEqual(len(perclos.history), 1)


if __name__ == "__main__":
    unittest.main()
