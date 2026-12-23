"""
tests/test_batch4_reliability.py
Regression tests for Phase 2.7 Batch 4:
  - Task 1: Observation validity & occlusion safeguards (malformed/NaN/degenerate)
  - Task 2: Invalid iris calibration baseline representation
  - Task 3: PERCLOS stall gaps & near-threshold recovery grace boundaries
  - Task 4: Calibration pose wrap-around & insufficient-data rejection
"""

import os
import sys
import unittest
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.calibrator import StartupCalibrator, CalibrationBaselines
from modules.face_mesh import (
    FaceLandmarksResult,
    are_landmarks_valid,
    calculate_bilateral_iris_ratio,
    LEFT_EYE_EAR_INDICES,
    MOUTH_MAR_INDICES,
    HEAD_POSE_LANDMARK_INDICES,
)
from modules.eye_tracker import EyeTracker
from modules.perclos import PERCLOSCalculator
from modules.mouth_tracker import MouthTracker
from modules.head_pose import HeadPoseTracker
from modules.iris_tracker import IrisGazeTracker
from tests.test_eye_tracker import make_dummy_landmarks
from tests.test_mouth_tracker import make_synthetic_mouth
from tests.test_head_pose import make_pose_landmarks
from tests.test_batch2_stabilization import make_full_face_landmarks


class TestObservationValiditySafeguards(unittest.TestCase):
    """Task 1: Missing, malformed, non-finite, and degenerate landmarks."""

    def test_are_landmarks_valid_rejects_bad_inputs(self):
        self.assertFalse(are_landmarks_valid(None, [0]))
        self.assertFalse(are_landmarks_valid(np.zeros((10, 3), dtype=np.float32), [0]))
        self.assertFalse(are_landmarks_valid(np.zeros((5, 2), dtype=np.float32), [10]))
        nan_arr = np.zeros((10, 2), dtype=np.float32)
        nan_arr[3, 0] = np.nan
        self.assertFalse(are_landmarks_valid(nan_arr, [3]))
        inf_arr = np.zeros((10, 2), dtype=np.float32)
        inf_arr[2, 1] = np.inf
        self.assertFalse(are_landmarks_valid(inf_arr, [2]))
        self.assertTrue(are_landmarks_valid(np.zeros((10, 2), dtype=np.float32), [0, 9]))

    def test_nan_landmarks_do_not_contaminate_trackers_or_perclos(self):
        eye = EyeTracker(recovery_grace_sec=0.10, max_frame_gap_sec=0.50)
        mouth = MouthTracker(recovery_grace_sec=0.15, max_frame_gap_sec=0.50)
        pose = HeadPoseTracker(recovery_grace_sec=0.15, max_frame_gap_sec=0.50)
        perclos = PERCLOSCalculator(max_frame_gap_sec=0.50)

        # Start with active eye closure
        eye.update(FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {}), 0.22, 10.0)
        bad_px = make_full_face_landmarks()
        bad_px[LEFT_EYE_EAR_INDICES[1], 1] = np.nan
        bad_px[MOUTH_MAR_INDICES[2], 0] = np.inf
        bad_px[HEAD_POSE_LANDMARK_INDICES[0], 1] = np.nan
        res_bad = FaceLandmarksResult(True, None, bad_px, None, {})

        er = eye.update(res_bad, 0.22, 10.05)
        mr = mouth.update(res_bad, 0.65, 10.05)
        pr = pose.update(res_bad, (155.0, 0.0, 0.0), 640, 480, 10.05)
        pc = perclos.update(er.state, 10.05)

        self.assertEqual(er.state, "NOT_VISIBLE")
        self.assertFalse(eye.is_closed)
        self.assertEqual(mr.state, "NOT_VISIBLE")
        self.assertEqual(pr.state, "NOT_VISIBLE")
        self.assertEqual(pc.closed_observation_sec, 0.0)
        self.assertEqual(pc.valid_observation_sec, 0.0)

    def test_iris_unavailable_does_not_block_other_modules(self):
        # Right eye opening too small for iris, but eye/mouth/pose landmarks valid
        px = make_full_face_landmarks(ear_open=True, right_lid_opening=2.0)
        res = FaceLandmarksResult(True, None, px, None, {})

        iris_ratio, iris_ok = calculate_bilateral_iris_ratio(px)
        self.assertFalse(iris_ok)
        self.assertIsNone(iris_ratio)

        eye_res = EyeTracker().update(res, 0.22, 10.0)
        mouth_res = MouthTracker().update(res, 0.65, 10.0)
        self.assertEqual(eye_res.state, "OPEN")
        self.assertEqual(mouth_res.state, "NORMAL")


class TestInvalidIrisCalibrationBaseline(unittest.TestCase):
    """Task 2: Explicit iris_baseline_valid flag prevents fake 0.5 gaze tracking."""

    def test_zero_valid_iris_samples_marks_baseline_invalid_and_disables_gaze(self):
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30)
        for _ in range(40):
            cal.raw_ear.append(0.32)
            cal.raw_mar.append(0.28)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(None)

        ok, _ = cal._finalize_calibration()
        self.assertTrue(ok)
        self.assertFalse(cal.baselines.iris_baseline_valid)

        # Gaze tracker must stay UNAVAILABLE even with valid downward eye landmarks
        tracker = IrisGazeTracker()
        px_down = make_full_face_landmarks(left_iris_v=0.10, right_iris_v=0.10)
        res = tracker.update(
            FaceLandmarksResult(True, None, px_down, None, {}),
            cal.baselines.iris_v_baseline,
            0.0,
            0.0,
            100.0,
            baseline_valid=cal.baselines.iris_baseline_valid,
        )
        self.assertEqual(res.state, "UNAVAILABLE")
        self.assertFalse(res.is_available)
        self.assertFalse(res.gaze_alert)

    def test_valid_iris_samples_mark_baseline_valid(self):
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30)
        for _ in range(40):
            cal.raw_ear.append(0.32)
            cal.raw_mar.append(0.28)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.54)
        ok, _ = cal._finalize_calibration()
        self.assertTrue(ok)
        self.assertTrue(cal.baselines.iris_baseline_valid)
        self.assertAlmostEqual(cal.baselines.iris_v_baseline, 0.54, places=3)


class TestPerclosAndNearThresholdBoundaries(unittest.TestCase):
    """Task 3: Stall-gap exclusion in PERCLOS and near-threshold recovery grace."""

    def test_perclos_excludes_large_timestamp_stall_gaps(self):
        calc = PERCLOSCalculator(
            window_seconds=60.0, fatigue_threshold_percent=15.0,
            min_primed_seconds=15.0, max_frame_gap_sec=0.50
        )
        r1 = calc.update("OPEN", 10.0)
        valid_before = r1.valid_observation_sec
        # 5-second camera stall while state says CLOSED must add 0.0s
        r2 = calc.update("CLOSED", 15.0)
        self.assertAlmostEqual(r2.valid_observation_sec, valid_before, places=3)
        self.assertEqual(r2.closed_observation_sec, 0.0)
        self.assertFalse(r2.is_window_primed)

    def test_eye_reopening_at_1_75s_does_not_trigger_1_80s_microsleep(self):
        tracker = EyeTracker(microsleep_duration_sec=1.80, recovery_grace_sec=0.10, max_frame_gap_sec=0.50)
        res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        res_closed = FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {})

        t = 100.0
        while t < 101.75:
            r = tracker.update(res_closed, 0.22, t)
            self.assertFalse(r.microsleep_alert)
            t = round(t + 0.05, 3)

        # Genuine reopening begins at 101.75 (0.05s before 1.80s microsleep)
        r_g1 = tracker.update(res_open, 0.22, 101.75)
        self.assertFalse(r_g1.microsleep_alert)
        r_g2 = tracker.update(res_open, 0.22, 101.82)  # inside grace, clock past 1.80s
        self.assertFalse(r_g2.microsleep_alert)
        r_done = tracker.update(res_open, 0.22, 101.86)  # grace expires -> closes cleanly at 1.75s
        self.assertFalse(r_done.microsleep_alert)
        self.assertEqual(r_done.state, "OPEN")
        self.assertAlmostEqual(r_done.last_blink_duration, 1.75, delta=0.01)

    def test_mouth_closing_at_2_45s_does_not_trigger_2_50s_yawn(self):
        tracker = MouthTracker(yawn_sustain_sec=2.50, recovery_grace_sec=0.15, max_frame_gap_sec=0.50)
        res_closed = FaceLandmarksResult(True, None, make_synthetic_mouth(0.30), None, {})
        res_wide = FaceLandmarksResult(True, None, make_synthetic_mouth(0.85), None, {})

        t = 10.0
        while t < 12.45:
            r = tracker.update(res_wide, 0.65, t)
            self.assertFalse(r.yawn_alert)
            t = round(t + 0.15, 3)

        r_g1 = tracker.update(res_closed, 0.65, 12.45)
        self.assertFalse(r_g1.yawn_alert)
        r_g2 = tracker.update(res_closed, 0.65, 12.55)  # past 2.50s wall-clock, still inside grace
        self.assertFalse(r_g2.yawn_alert)
        r_done = tracker.update(res_closed, 0.65, 12.61)
        self.assertFalse(r_done.yawn_alert)
        self.assertEqual(r_done.yawn_count, 0)
        self.assertEqual(r_done.state, "NORMAL")

    def test_head_return_at_1_75s_does_not_trigger_1_80s_distraction(self):
        tracker = HeadPoseTracker(
            yaw_thresh_deg=26.0, glance_max_sec=1.50, distraction_sec=1.80,
            recovery_grace_sec=0.15, max_frame_gap_sec=0.50
        )
        res_fwd = FaceLandmarksResult(True, None, make_pose_landmarks(0, 0), None, {})
        r0 = tracker.update(res_fwd, (0.0, 0.0, 0.0), 640, 480, 0.0)
        neutral = (r0.pitch, r0.yaw, r0.roll)
        tracker.reset()
        res_turn = FaceLandmarksResult(True, None, make_pose_landmarks(70, 0), None, {})

        t = 50.0
        while t < 51.75:
            r = tracker.update(res_turn, neutral, 640, 480, t)
            self.assertFalse(r.distraction_alert)
            t = round(t + 0.15, 3)

        r_g1 = tracker.update(res_fwd, neutral, 640, 480, 51.75)
        self.assertFalse(r_g1.distraction_alert)
        r_g2 = tracker.update(res_fwd, neutral, 640, 480, 51.85)  # past 1.80s wall-clock, inside grace
        self.assertFalse(r_g2.distraction_alert)
        r_done = tracker.update(res_fwd, neutral, 640, 480, 51.91)
        self.assertFalse(r_done.distraction_alert)
        self.assertEqual(r_done.state, "FORWARD")


class TestCalibrationWrapAndRequirements(unittest.TestCase):
    """Task 4: Circular-safe pose outlier filter & insufficient-sample rejection."""

    def test_calibrator_pose_outliers_wrap_safe_across_180(self):
        cal = StartupCalibrator(duration_seconds=8.0, outlier_pose_dev_deg=10.0, min_clean_samples=30)
        # Half samples at +178 deg, half at -178 deg (only 4 deg apart across +/-180)
        for i in range(40):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((178.0 if i % 2 == 0 else -178.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)

        # Must fail min_required=120 total frames first
        ok_short, msg_short = cal._finalize_calibration()
        self.assertFalse(ok_short)
        self.assertIn("lost frames", msg_short.lower())

        # Re-seed with 120 valid wrap-around frames + 10 genuine 25-deg outliers
        for i in range(120):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((178.0 if i % 2 == 0 else -178.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)
        for _ in range(10):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((150.0, 0.0, 0.0))  # 30 deg away from +/-180
            cal.raw_iris.append(0.50)

        ok, _ = cal._finalize_calibration()
        self.assertTrue(ok)
        self.assertEqual(cal.baselines.clean_sample_count, 120)


if __name__ == "__main__":
    unittest.main()
