"""
tests/test_batch2_stabilization.py
Regression tests for Phase 2.7 Batch 2:
  - Fix 1: Calibration history contamination prevention (verify_phase2 pipeline)
  - Fix 2: YAML configuration consistency and wiring
  - Fix 3: Bilateral iris ratio sharing and sub-pixel float32 landmark precision
"""

import os
import sys
import unittest
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.calibrator import (
    StartupCalibrator,
    calculate_ear,
    calculate_mar,
    calculate_iris_ratio,
)
from modules.face_mesh import (
    FaceLandmarksResult,
    FaceMeshDetector,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
    MOUTH_MAR_INDICES,
    LEFT_IRIS_CENTER,
    RIGHT_IRIS_CENTER,
    calculate_bilateral_iris_ratio,
)
from modules.eye_tracker import EyeTracker
from modules.perclos import PERCLOSCalculator
from modules.mouth_tracker import MouthTracker
from modules.head_pose import HeadPoseTracker
from modules.iris_tracker import IrisGazeTracker
from verify_phase2 import step_phase2_pipeline, draw_phase2_hud


def make_full_face_landmarks(
    ear_open: bool = True,
    mar_wide: bool = False,
    left_iris_v: float = 0.50,
    right_iris_v: float = 0.50,
    left_lid_opening: float = 20.0,
    right_lid_opening: float = 20.0,
    dtype=np.float32,
) -> np.ndarray:
    px = np.zeros((478, 2), dtype=dtype)

    # Eyes (horizontal width = 40px)
    px[33] = [100.0, 200.0]; px[133] = [140.0, 200.0]
    px[362] = [200.0, 200.0]; px[263] = [240.0, 200.0]
    dy = 7.0 if ear_open else 2.0
    px[160] = [115.0, 200.0 - dy]; px[158] = [125.0, 200.0 - dy]
    px[144] = [115.0, 200.0 + dy]; px[153] = [125.0, 200.0 + dy]
    px[385] = [215.0, 200.0 - dy]; px[387] = [225.0, 200.0 - dy]
    px[380] = [215.0, 200.0 + dy]; px[373] = [225.0, 200.0 + dy]

    # Mouth (width = 60px)
    px[61] = [150.0, 300.0]; px[291] = [210.0, 300.0]
    gap = 36.0 if mar_wide else 12.0
    px[13] = [180.0, 300.0 - gap / 2.0]; px[14] = [180.0, 300.0 + gap / 2.0]
    px[81] = [165.0, 300.0 - gap / 2.0]; px[178] = [165.0, 300.0 + gap / 2.0]
    px[311] = [195.0, 300.0 - gap / 2.0]; px[402] = [195.0, 300.0 + gap / 2.0]

    # Head pose canonical landmarks
    px[1] = [180.0, 230.0]
    px[199] = [180.0, 350.0]

    # Bilateral iris + eyelid anchors
    px[159] = [120.0, 200.0 - left_lid_opening / 2.0]
    px[145] = [120.0, 200.0 + left_lid_opening / 2.0]
    px[LEFT_IRIS_CENTER] = [120.0, (200.0 + left_lid_opening / 2.0) - left_iris_v * left_lid_opening]

    px[386] = [220.0, 200.0 - right_lid_opening / 2.0]
    px[374] = [220.0, 200.0 + right_lid_opening / 2.0]
    px[RIGHT_IRIS_CENTER] = [220.0, (200.0 + right_lid_opening / 2.0) - right_iris_v * right_lid_opening]
    return px


class TestCalibrationIsolation(unittest.TestCase):
    """Fix 1: Prevent behavioural history contamination during startup calibration."""

    def _make_trackers(self):
        return (
            EyeTracker(),
            PERCLOSCalculator(),
            MouthTracker(),
            HeadPoseTracker(),
            IrisGazeTracker(),
        )

    def test_trackers_not_updated_during_calibration_or_missing_face(self):
        calibrator = StartupCalibrator(duration_seconds=5.0)
        calibrator.start()
        eye, perclos, mouth, pose, iris = self._make_trackers()

        res_closed_wide = FaceLandmarksResult(
            True, None, make_full_face_landmarks(ear_open=False, mar_wide=True), None, {}
        )
        res_lost = FaceLandmarksResult(False, None, None, None, {})

        for i in range(5):
            out = step_phase2_pipeline(
                calibrator, res_closed_wide, 640, 480, 100.0 + i * 0.5,
                eye, perclos, mouth, pose, iris
            )
            self.assertFalse(out[0])
            self.assertTrue(all(x is None for x in out[3:]))

        out_lost = step_phase2_pipeline(
            calibrator, res_lost, 640, 480, 103.0,
            eye, perclos, mouth, pose, iris
        )
        self.assertFalse(out_lost[0])
        self.assertIn("unavailable", out_lost[1].lower())

        # All behavioural states must remain untouched/empty
        self.assertEqual(eye.blink_count, 0)
        self.assertFalse(eye.is_closed)
        self.assertEqual(len(perclos.history), 0)
        self.assertEqual(mouth.yawn_count, 0)
        self.assertFalse(mouth.is_open)
        self.assertFalse(pose.is_looking_away)
        self.assertFalse(iris.is_looking_down)

    def test_trackers_reset_on_calibration_completion_transition(self):
        calibrator = StartupCalibrator(duration_seconds=0.05, min_clean_samples=1)
        calibrator.start()
        eye, perclos, mouth, pose, iris = self._make_trackers()

        # Pre-seed dirty state to prove transition resets all trackers cleanly
        eye.blink_count = 7
        eye.is_closed = True
        eye.closure_start_time = 10.0
        perclos.update("CLOSED", 10.0)
        mouth.yawn_count = 3
        mouth.is_open = True
        pose.is_looking_away = True
        iris.is_looking_down = True

        res_ok = FaceLandmarksResult(True, None, make_full_face_landmarks(), None, {})
        # Push enough clean samples and simulate elapsed >= duration
        for _ in range(20):
            calibrator.raw_ear.append(0.35)
            calibrator.raw_mar.append(0.30)
            calibrator.raw_pose.append((155.0, 0.0, 0.0))
            calibrator.raw_iris.append(0.50)
        calibrator.start_time = 0.0  # force elapsed >= duration on monotonic clock

        out = step_phase2_pipeline(
            calibrator, res_ok, 640, 480, 200.0,
            eye, perclos, mouth, pose, iris
        )
        self.assertTrue(out[0])
        self.assertTrue(calibrator.is_calibrated)
        self.assertEqual(eye.blink_count, 0)
        self.assertFalse(eye.is_closed)
        self.assertEqual(len(perclos.history), 0)
        self.assertEqual(mouth.yawn_count, 0)
        self.assertFalse(mouth.is_open)
        self.assertFalse(pose.is_looking_away)
        self.assertFalse(iris.is_looking_down)

    def test_hud_handles_none_results_on_transition_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = draw_phase2_hud(
            frame=frame,
            status_msg="Calibration Complete. System Armed.",
            progress=1.0,
            is_calibrated=True,
            eye_res=None,
            perclos_res=None,
            mouth_res=None,
            pose_res=None,
            iris_res=None,
            fps=30.0,
        )
        self.assertEqual(rendered.shape, frame.shape)


class TestYamlConfigConsistency(unittest.TestCase):
    """Fix 2: Verify YAML configuration keys match and wire cleanly into modules."""

    def setUp(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

    def test_settings_yaml_has_explicit_speech_max_sec(self):
        thresh = self.cfg["thresholds"]
        self.assertIn("speech_max_sec", thresh)
        self.assertAlmostEqual(thresh["speech_max_sec"], 1.50)

    def test_iris_default_matches_yaml_threshold(self):
        tracker = IrisGazeTracker()
        self.assertAlmostEqual(
            tracker.downward_drop_thresh,
            self.cfg["thresholds"]["iris_downward_ratio_drop"],
            places=3,
        )

    def test_calibrator_respects_configured_outlier_thresholds(self):
        calib_cfg = self.cfg["calibration"]
        cal = StartupCalibrator(
            duration_seconds=1.0,
            target_clean_frames=calib_cfg["target_clean_frames"],
            ear_factor=calib_cfg["ear_factor"],
            mar_factor=calib_cfg["mar_factor"],
            outlier_ear_drop_percent=calib_cfg["outlier_ear_drop_percent"],
            outlier_mar_rise_percent=calib_cfg["outlier_mar_rise_percent"],
            outlier_pose_dev_deg=calib_cfg["outlier_pose_dev_deg"],
            min_clean_samples=30,
        )
        # 40 clean baseline frames + 5 frames with 11 deg yaw shift (rejected under 10 deg, kept under old 12 deg)
        for _ in range(40):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.50)
        for _ in range(5):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((155.0, 11.0, 0.0))
            cal.raw_iris.append(0.50)

        ok, _ = cal._finalize_calibration()
        self.assertTrue(ok)
        self.assertEqual(cal.baselines.clean_sample_count, 40)

    def test_verify_phase2_wires_speech_max_sec_not_glance_max_sec(self):
        with open("verify_phase2.py", "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('speech_max_sec=thresh_cfg.get("speech_max_sec"', src)
        self.assertNotIn('speech_max_sec=thresh_cfg.get("glance_max_sec"', src)


class TestBilateralIrisAndPrecision(unittest.TestCase):
    """Fix 3: Shared bilateral iris calculation and sub-pixel float32 landmarks."""

    def test_bilateral_iris_ratio_matches_across_calibrator_and_tracker(self):
        px = make_full_face_landmarks(left_iris_v=0.40, right_iris_v=0.60, dtype=np.float32)
        ratio_shared, ok = calculate_bilateral_iris_ratio(px)
        self.assertTrue(ok)
        self.assertAlmostEqual(ratio_shared, 0.50, places=3)

        ratio_calib = calculate_iris_ratio(px)
        self.assertAlmostEqual(ratio_calib, ratio_shared, places=3)

        tracker = IrisGazeTracker()
        res = tracker.update(FaceLandmarksResult(True, None, px, None, {}), 0.50, 0.0, 0.0, 100.0)
        self.assertTrue(res.is_available)
        self.assertAlmostEqual(res.vertical_ratio, ratio_shared, places=3)

    def test_invalid_iris_observation_excluded_from_calibration_baseline(self):
        # Right eye nearly closed (< 4px opening) -> invalid iris observation
        px_bad = make_full_face_landmarks(left_iris_v=0.20, right_iris_v=0.20, right_lid_opening=2.0)
        ratio, ok = calculate_bilateral_iris_ratio(px_bad)
        self.assertFalse(ok)
        self.assertIsNone(ratio)

        # Short landmark array missing iris indices
        short_px = np.zeros((468, 2), dtype=np.float32)
        ratio_short, ok_short = calculate_bilateral_iris_ratio(short_px)
        self.assertFalse(ok_short)
        self.assertIsNone(ratio_short)

        # Calibrator must ignore None iris samples instead of averaging fake 0.5s
        cal = StartupCalibrator(duration_seconds=1.0, min_clean_samples=30)
        for i in range(40):
            cal.raw_ear.append(0.30)
            cal.raw_mar.append(0.30)
            cal.raw_pose.append((155.0, 0.0, 0.0))
            cal.raw_iris.append(0.62 if i < 20 else None)
        ok_cal, _ = cal._finalize_calibration()
        self.assertTrue(ok_cal)
        self.assertAlmostEqual(cal.baselines.iris_v_baseline, 0.62, places=3)

    def test_subpixel_float32_preserves_precision_over_int32(self):
        px_f = make_full_face_landmarks(ear_open=True, dtype=np.float32)
        # Shift upper/lower eyelids by fractional sub-pixels
        px_f[160, 1] += 0.45
        px_f[144, 1] -= 0.45
        px_i = px_f.astype(np.int32)

        ear_float = calculate_ear(px_f, LEFT_EYE_EAR_INDICES)
        ear_int = calculate_ear(px_i, LEFT_EYE_EAR_INDICES)
        self.assertNotAlmostEqual(ear_float, ear_int, places=3)

        # Sub-pixel iris shift preserved cleanly
        px_iris_f = make_full_face_landmarks(left_iris_v=0.47, right_iris_v=0.47, left_lid_opening=10.0, right_lid_opening=10.0, dtype=np.float32)
        r_f, ok_f = calculate_bilateral_iris_ratio(px_iris_f)
        self.assertTrue(ok_f)
        self.assertAlmostEqual(r_f, 0.47, places=3)

        # OpenCV drawing handles float32 landmarks safely
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_det = FaceMeshDetector.__new__(FaceMeshDetector)
        drawn = dummy_det.draw_landmarks(canvas, FaceLandmarksResult(True, None, px_f, None, {}))
        self.assertEqual(drawn.shape, canvas.shape)


if __name__ == "__main__":
    unittest.main()
