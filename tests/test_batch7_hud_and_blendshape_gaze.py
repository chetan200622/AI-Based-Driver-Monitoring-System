"""
tests/test_batch7_hud_and_blendshape_gaze.py
Regression tests for Phase 2.7 Batch 7:
  - Task 1: Independent tracking-loss and PERCLOS/concurrent warning HUD display
  - Task 2: Blendshape-primary hybrid downward gaze using real observed webcam ranges
  - Task 3: Head-orientation deviation alert preserved independently of iris gaze
"""

import os
import sys
import unittest
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTrackingResult
from modules.perclos import PERCLOSCalculator, PERCLOSResult
from modules.mouth_tracker import MouthTrackingResult
from modules.head_pose import HeadPoseTracker, HeadPoseResult
from modules.iris_tracker import IrisGazeTracker, IrisTrackingResult
from verify_phase2 import draw_phase2_hud
from tests.test_batch2_stabilization import make_full_face_landmarks
from tests.test_head_pose import make_pose_landmarks


class TestIndependentWarningDisplay(unittest.TestCase):
    """Task 1: Tracking loss and behavioural warnings never mask each other."""

    def _make_results(
        self,
        eye_state="OPEN",
        microsleep=False,
        yawn=False,
        head_dist=False,
        perclos_pct=0.0,
        perclos_alert=False,
        mouth_state="NORMAL",
        pose_state="FORWARD",
        iris_avail=True,
        iris_state="CENTER",
    ):
        eye_r = EyeTrackingResult(0.30, 0.30, 0.30, eye_state, 2.0 if microsleep else 0.0, microsleep, False, 0.0, 1, 10.0)
        per_r = PERCLOSResult(perclos_pct, perclos_alert, 30.0, perclos_pct * 0.3, True, 300)
        m_r = MouthTrackingResult(0.75 if yawn else 0.2, mouth_state, 2.7 if yawn else 0.0, yawn, 1 if yawn else 0, 0.0, False)
        p_r = HeadPoseResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "LEFT" if head_dist else "FORWARD", pose_state, 2.1 if head_dist else 0.0, head_dist, False, None, None)
        i_r = IrisTrackingResult(0.5, 0.0, "CENTER", iris_state, 0.0, False, iris_avail)
        return eye_r, per_r, m_r, p_r, i_r

    def test_full_tracking_loss_not_masked_by_perclos_55(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self._make_results(
            eye_state="NOT_VISIBLE", mouth_state="NOT_VISIBLE", pose_state="NOT_VISIBLE",
            perclos_pct=55.5, perclos_alert=True, iris_avail=False, iris_state="UNAVAILABLE"
        )
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, *res, 20.0)
        # Primary banner must be orange-red tracking-loss (0, 90, 200) -> R >> G
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(g) + 40)
        # Secondary line extends banner down to y=98 (pixel row 92 must be shaded, not pure black)
        self.assertGreater(int(out[92, 320, 2]), 100)

    def test_yawn_warning_not_masked_by_historical_perclos(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self._make_results(yawn=True, mouth_state="YAWNING", perclos_pct=55.5, perclos_alert=True)
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, *res, 20.0)
        # Yawn magenta banner (180, 0, 180) -> B and R high, G near 0
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(g) + 80)
        self.assertGreater(int(b), int(g) + 80)
        # Secondary line rendered for PERCLOS
        self.assertGreater(int(out[92, 320, 2]), 100)

    def test_concurrent_critical_microsleep_and_head_deviation_show_secondary(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self._make_results(microsleep=True, eye_state="CLOSED", head_dist=True, pose_state="DISTRACTED", perclos_pct=30.0, perclos_alert=True)
        out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, *res, 20.0)
        # Critical red banner (0, 0, 180)
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(g) + 80)
        self.assertGreater(int(out[92, 320, 2]), 100)

    def test_perclos_samples_expire_naturally_during_tracking_loss(self):
        calc = PERCLOSCalculator(window_seconds=60.0, fatigue_threshold_percent=15.0, min_primed_seconds=10.0)
        t = 0.0
        for _ in range(100):  # 10s closed
            t += 0.1
            calc.update("CLOSED", t)
        for _ in range(100):  # 10s open -> 50% PERCLOS
            t += 0.1
            r = calc.update("OPEN", t)
        self.assertTrue(r.fatigue_alert)

        # Lose face for 55s -> closed samples expire past 60s window
        for _ in range(550):
            t += 0.1
            r_lost = calc.update("NOT_VISIBLE", t)
        self.assertEqual(r_lost.closed_observation_sec, 0.0)
        self.assertFalse(r_lost.fatigue_alert)

        # Resume open tracking cleanly
        r_res = calc.update("OPEN", t + 0.1)
        self.assertEqual(r_res.perclos_percent, 0.0)


class TestBlendshapePrimaryGaze(unittest.TestCase):
    """Task 2: Blendshape-primary hybrid downward gaze using observed live ranges."""

    def test_yaml_defines_provisional_blendshape_threshold(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertAlmostEqual(cfg["thresholds"]["iris_blendshape_down_thresh"], 0.45)

    def test_observed_webcam_ranges_forward_downward_and_return(self):
        tracker = IrisGazeTracker(
            downward_drop_thresh=0.22,
            blendshape_down_thresh=0.45,
            gaze_duration_sec=1.50,
            max_frame_gap_sec=0.50,
        )
        baseline = 0.562
        # Geometric delta_v is only ~0.072 (never reaches 0.22)
        px_fwd = make_full_face_landmarks(left_iris_v=0.550, right_iris_v=0.550)
        px_down = make_full_face_landmarks(left_iris_v=0.490, right_iris_v=0.490)

        # Forward observed values: left=0.198, right=0.214
        r_fwd = tracker.update(
            FaceLandmarksResult(True, None, px_fwd, None, {"eyeLookDownLeft": 0.198, "eyeLookDownRight": 0.214}),
            baseline, 0.0, 0.0, 100.0
        )
        self.assertEqual(r_fwd.state, "CENTER")
        self.assertFalse(r_fwd.gaze_alert)
        self.assertEqual(tracker.last_diagnostics["detection_method"], "BLENDSHAPE")
        self.assertEqual(tracker.last_diagnostics["gaze_reason"], "CENTERED")

        # Sustained downward observed values: left=0.560, right=0.530 (delta_v=0.072 < 0.22!)
        t = 100.2
        for _ in range(9):  # ~1.6s at 0.2s step (within max_frame_gap_sec=0.50)
            r_dn = tracker.update(
                FaceLandmarksResult(True, None, px_down, None, {"eyeLookDownLeft": 0.560, "eyeLookDownRight": 0.530}),
                baseline, 0.0, 0.0, t
            )
            t += 0.2
        self.assertEqual(r_dn.state, "DOWNWARD_GAZE")
        self.assertTrue(r_dn.gaze_alert)
        self.assertEqual(tracker.last_diagnostics["detection_method"], "BLENDSHAPE")
        self.assertGreater(tracker.last_diagnostics["blendshape_avg"], 0.45)

        # Returning forward: 0.28 / 0.29 clears cleanly
        r_back = tracker.update(
            FaceLandmarksResult(True, None, px_fwd, None, {"eyeLookDownLeft": 0.280, "eyeLookDownRight": 0.290}),
            baseline, 0.0, 0.0, t
        )
        self.assertEqual(r_back.state, "CENTER")
        self.assertFalse(r_back.gaze_alert)

    def test_closed_eyes_rejected_even_with_high_blendshapes(self):
        tracker = IrisGazeTracker(blendshape_down_thresh=0.45)
        px_closed = make_full_face_landmarks(left_lid_opening=2.0, right_lid_opening=2.0)
        res = tracker.update(
            FaceLandmarksResult(True, None, px_closed, None, {"eyeLookDownLeft": 0.80, "eyeLookDownRight": 0.85}),
            0.562, 0.0, 0.0, 10.0
        )
        self.assertEqual(res.state, "UNAVAILABLE")
        self.assertFalse(res.is_available)
        self.assertFalse(res.gaze_alert)

    def test_malformed_blendshapes_fallback_to_geometric(self):
        tracker = IrisGazeTracker(downward_drop_thresh=0.22, blendshape_down_thresh=0.45)
        px_down = make_full_face_landmarks(left_iris_v=0.20, right_iris_v=0.20)
        res = tracker.update(
            FaceLandmarksResult(True, None, px_down, None, {"eyeLookDownLeft": float("nan"), "eyeLookDownRight": "bad"}),
            0.562, 0.0, 0.0, 10.0
        )
        self.assertEqual(res.state, "DOWNWARD_GAZE")
        self.assertEqual(tracker.last_diagnostics["detection_method"], "GEOMETRIC_FALLBACK")

    def test_head_pose_suppression_and_timestamp_gap_reset(self):
        tracker = IrisGazeTracker(blendshape_down_thresh=0.45, gaze_duration_sec=1.50, max_frame_gap_sec=0.50)
        px_down = make_full_face_landmarks(left_iris_v=0.49, right_iris_v=0.49)
        bs_down = {"eyeLookDownLeft": 0.58, "eyeLookDownRight": 0.55}

        # Suppressed when head turned > 12 deg
        r_sup = tracker.update(FaceLandmarksResult(True, None, px_down, None, bs_down), 0.562, 22.0, 0.0, 10.0)
        self.assertEqual(r_sup.state, "CENTER")
        self.assertFalse(r_sup.gaze_alert)
        self.assertEqual(tracker.last_diagnostics["gaze_reason"], "HEAD_TURNED_SUPPRESSED")

        # Timestamp gap resets gaze timer
        tracker.update(FaceLandmarksResult(True, None, px_down, None, bs_down), 0.562, 0.0, 0.0, 20.0)
        r_gap = tracker.update(FaceLandmarksResult(True, None, px_down, None, bs_down), 0.562, 0.0, 0.0, 23.0)
        self.assertFalse(r_gap.gaze_alert)
        self.assertEqual(r_gap.gaze_duration, 0.0)


class TestHeadDeviationSemantics(unittest.TestCase):
    """Task 3: Head pose alert remains independent of iris gaze."""

    def test_head_deviation_fires_regardless_of_iris(self):
        hp = HeadPoseTracker(yaw_thresh_deg=26.0, glance_max_sec=1.50, distraction_sec=1.80)
        res_fwd = FaceLandmarksResult(True, None, make_pose_landmarks(0, 0), None, {})
        r0 = hp.update(res_fwd, (0.0, 0.0, 0.0), 640, 480, 0.0)
        neutral = (r0.pitch, r0.yaw, r0.roll)
        hp.reset()
        res_turn = FaceLandmarksResult(True, None, make_pose_landmarks(70, 0), None, {})
        hp.update(res_turn, neutral, 640, 480, 10.0)
        r = hp.update(res_turn, neutral, 640, 480, 12.0)
        self.assertTrue(r.distraction_alert)
        self.assertEqual(r.state, "DISTRACTED")


if __name__ == "__main__":
    unittest.main()
