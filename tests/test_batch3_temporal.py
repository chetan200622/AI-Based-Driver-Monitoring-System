"""
tests/test_batch3_temporal.py
Regression tests for Phase 2.7 Batch 3:
  - Fix 1: Duplicate-frame timestamp filtering (core.capture.is_new_frame)
  - Fix 2: Prolonged-blink HUD advisory hold timer and priority precedence
  - Fix 3: Bounded monotonic temporal noise hysteresis and camera-stall protection
"""

import os
import sys
import unittest
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.capture import is_new_frame
from modules.face_mesh import FaceLandmarksResult
from modules.eye_tracker import EyeTracker
from modules.perclos import PERCLOSCalculator
from modules.mouth_tracker import MouthTracker, MouthTrackingResult
from modules.head_pose import HeadPoseTracker, HeadPoseResult
from modules.iris_tracker import IrisTrackingResult
from verify_phase2 import AlertHoldTimer, draw_phase2_hud
from tests.test_eye_tracker import make_dummy_landmarks
from tests.test_mouth_tracker import make_synthetic_mouth
from tests.test_head_pose import make_pose_landmarks


class TestDuplicateFrameGuard(unittest.TestCase):
    """Fix 1: Unique frame timestamp validation."""

    def test_duplicate_and_non_increasing_timestamps_rejected(self):
        self.assertFalse(is_new_frame(0.0, None))
        self.assertFalse(is_new_frame(-1.0, None))
        self.assertTrue(is_new_frame(10.0, None))
        self.assertFalse(is_new_frame(10.0, 10.0))   # duplicate
        self.assertFalse(is_new_frame(9.95, 10.0))   # backwards
        self.assertTrue(is_new_frame(10.033, 10.0))  # next ~30 FPS frame
        self.assertTrue(is_new_frame(12.50, 10.033)) # valid frame after gap


class TestProlongedBlinkAlertHold(unittest.TestCase):
    """Fix 2: Separate HUD advisory hold without double-counting events."""

    def test_yaml_defines_prolonged_blink_alert_hold_sec(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertAlmostEqual(cfg["thresholds"]["prolonged_blink_alert_hold_sec"], 1.50)

    def test_hold_persists_and_expires_without_recounting(self):
        tracker = EyeTracker(microsleep_duration_sec=1.80, blink_normal_max_sec=0.40)
        hold = AlertHoldTimer(hold_sec=1.50)
        res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        res_closed = FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {})

        tracker.update(res_open, 0.22, 100.0)
        tracker.update(res_closed, 0.22, 100.1)
        tracker.update(res_closed, 0.22, 100.6)
        r_event = tracker.update(res_open, 0.22, 100.9)  # 0.8s prolonged blink
        self.assertTrue(r_event.prolonged_blink_alert)
        self.assertEqual(r_event.blink_count, 1)
        self.assertTrue(hold.update(r_event.prolonged_blink_alert, 100.9))

        # Subsequent normal frames: tracker event is False, HUD hold remains True
        r_next = tracker.update(res_open, 0.22, 101.8)
        self.assertFalse(r_next.prolonged_blink_alert)
        self.assertEqual(r_next.blink_count, 1)
        self.assertTrue(hold.update(r_next.prolonged_blink_alert, 101.8))

        # At expiry (>= 102.4), hold clears cleanly
        self.assertFalse(hold.update(False, 102.4))

    def test_hold_clears_on_interruption_and_reset(self):
        hold = AlertHoldTimer(hold_sec=1.50)
        self.assertTrue(hold.update(True, 50.0))
        self.assertFalse(hold.update(False, 50.2, clear=True))
        self.assertFalse(hold.update(False, 50.3))

    def test_higher_priority_alerts_not_masked_by_held_advisory(self):
        tracker = EyeTracker(microsleep_duration_sec=1.80)
        res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        eye_res = tracker.update(res_open, 0.22, 100.0)._replace(microsleep_alert=True, closure_duration=2.1)
        perclos_res = PERCLOSCalculator().update("OPEN", 100.0)
        mouth_res = MouthTrackingResult(0.2, "NORMAL", 0.0, False, 0, 0.0, False)
        pose_res = HeadPoseResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "FORWARD", "FORWARD", 0.0, False, False, None, None)
        iris_res = IrisTrackingResult(0.5, 0.0, "CENTER", "CENTER", 0.0, False, True)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw_phase2_hud(
            frame=frame,
            status_msg="ACTIVE",
            progress=1.0,
            is_calibrated=True,
            eye_res=eye_res,
            perclos_res=perclos_res,
            mouth_res=mouth_res,
            pose_res=pose_res,
            iris_res=iris_res,
            fps=30.0,
            prolonged_blink_held=True,
        )
        # Top banner must be critical red (BGR: 0, 0, 180 blended with black -> dominant R channel)
        b, g, r = out[10, 320]
        self.assertGreater(int(r), int(b) + 50)
        self.assertGreater(int(r), int(g) + 50)


class TestTemporalNoiseHysteresis(unittest.TestCase):
    """Fix 3: Monotonic noise tolerance, genuine recovery, stalls, and PERCLOS consistency."""

    def test_eye_tracker_tolerates_isolated_noisy_frame_then_recovers(self):
        tracker = EyeTracker(microsleep_duration_sec=1.80, recovery_grace_sec=0.10, max_frame_gap_sec=0.50)
        res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        res_closed = FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {})

        t = 100.0
        tracker.update(res_closed, 0.22, t)
        for step in range(1, 30):  # ~1.0s closed at 30 FPS
            t += 0.033
            tracker.update(res_closed, 0.22, t)

        # Isolated noisy OPEN frame: closure timer must NOT reset
        t_glitch = t + 0.033
        r_glitch = tracker.update(res_open, 0.22, t_glitch)
        self.assertEqual(r_glitch.state, "CLOSED")
        self.assertEqual(r_glitch.blink_count, 0)

        # Returns CLOSED immediately on next frame -> continuous closure continues
        t_back = t_glitch + 0.033
        r_back = tracker.update(res_closed, 0.22, t_back)
        self.assertEqual(r_back.state, "CLOSED")
        self.assertGreater(r_back.closure_duration, 1.0)

        # Genuine sustained reopening >= 0.10s completes exactly 1 blink without inflating duration
        t_open = t_back + 0.033
        self.assertEqual(tracker.update(res_open, 0.22, t_open).state, "CLOSED")
        r_done = tracker.update(res_open, 0.22, t_open + 0.11)
        self.assertEqual(r_done.state, "OPEN")
        self.assertEqual(r_done.blink_count, 1)
        self.assertAlmostEqual(r_done.last_blink_duration, t_open - 100.0, delta=0.02)

    def test_eye_tracker_missing_and_stall_reset_closure(self):
        tracker = EyeTracker(microsleep_duration_sec=1.80, recovery_grace_sec=0.10, max_frame_gap_sec=0.50)
        res_closed = FaceLandmarksResult(True, None, make_dummy_landmarks(False), None, {})
        res_lost = FaceLandmarksResult(False, None, None, None, {})

        # Missing observation resets immediately
        tracker.update(res_closed, 0.22, 10.0)
        r_lost = tracker.update(res_lost, 0.22, 10.05)
        self.assertEqual(r_lost.state, "NOT_VISIBLE")
        self.assertFalse(tracker.is_closed)

        # Camera stall (> 0.50s gap) resets instead of fabricating micro-sleep
        tracker.update(res_closed, 0.22, 20.0)
        tracker.update(res_closed, 0.22, 20.2)
        r_stall = tracker.update(res_closed, 0.22, 22.5)
        self.assertFalse(r_stall.microsleep_alert)
        self.assertEqual(r_stall.closure_duration, 0.0)

    def test_mouth_tracker_noise_grace_and_stall_guard(self):
        tracker = MouthTracker(yawn_sustain_sec=2.50, recovery_grace_sec=0.15, max_frame_gap_sec=0.50)
        res_closed = FaceLandmarksResult(True, None, make_synthetic_mouth(0.30), None, {})
        res_wide = FaceLandmarksResult(True, None, make_synthetic_mouth(0.85), None, {})

        t = 10.0
        for _ in range(10):
            tracker.update(res_wide, 0.65, t)
            t += 0.20
        # Brief noisy mouth-close frame (< 0.15s) keeps OPENING active
        r_glitch = tracker.update(res_closed, 0.65, t)
        self.assertEqual(r_glitch.state, "OPENING")
        # Sustained close >= 0.15s recovers to NORMAL
        r_rec = tracker.update(res_closed, 0.65, t + 0.16)
        self.assertEqual(r_rec.state, "NORMAL")

        # Large timestamp stall resets opening instead of triggering false yawn
        tracker.update(res_wide, 0.65, 30.0)
        r_stall = tracker.update(res_wide, 0.65, 33.0)
        self.assertFalse(r_stall.yawn_alert)
        self.assertEqual(r_stall.current_open_duration, 0.0)

    def test_head_pose_noise_grace_stall_and_variable_fps(self):
        tracker = HeadPoseTracker(
            yaw_thresh_deg=26.0, glance_max_sec=1.50, distraction_sec=1.80,
            recovery_grace_sec=0.15, max_frame_gap_sec=0.50
        )
        res_fwd = FaceLandmarksResult(True, None, make_pose_landmarks(0, 0), None, {})
        r0 = tracker.update(res_fwd, (0.0, 0.0, 0.0), 640, 480, 0.0)
        neutral = (r0.pitch, r0.yaw, r0.roll)
        tracker.reset()
        res_turn = FaceLandmarksResult(True, None, make_pose_landmarks(70, 0), None, {})

        # Variable 15 FPS steps (~0.067s) reaching distraction >= 1.8s
        t = 50.0
        for _ in range(28):
            r = tracker.update(res_turn, neutral, 640, 480, t)
            t += 0.07
        self.assertTrue(r.distraction_alert)

        # Single noisy FORWARD frame inside 0.15s grace preserves DISTRACTED
        r_glitch = tracker.update(res_fwd, neutral, 640, 480, t)
        self.assertEqual(r_glitch.state, "DISTRACTED")
        self.assertTrue(r_glitch.distraction_alert)

        # Genuine recovery past 0.15s resets cleanly to FORWARD
        r_ok = tracker.update(res_fwd, neutral, 640, 480, t + 0.16)
        self.assertEqual(r_ok.state, "FORWARD")
        self.assertFalse(r_ok.distraction_alert)

        # Camera stall resets timer instead of creating fake distraction
        tracker.update(res_turn, neutral, 640, 480, 80.0)
        r_stall = tracker.update(res_turn, neutral, 640, 480, 83.0)
        self.assertFalse(r_stall.distraction_alert)
        self.assertEqual(r_stall.distraction_duration, 0.0)

    def test_perclos_excludes_not_visible_with_eye_tracker_hysteresis(self):
        eye = EyeTracker(recovery_grace_sec=0.10, max_frame_gap_sec=0.50)
        perclos = PERCLOSCalculator(window_seconds=60.0, fatigue_threshold_percent=15.0, min_primed_seconds=5.0)
        res_open = FaceLandmarksResult(True, None, make_dummy_landmarks(True), None, {})
        res_lost = FaceLandmarksResult(False, None, None, None, {})

        t = 100.0
        for _ in range(60):
            t += 0.1
            er = eye.update(res_open, 0.22, t)
            pr = perclos.update(er.state, t)
        valid_before = pr.valid_observation_sec

        for _ in range(20):
            t += 0.1
            er = eye.update(res_lost, 0.22, t)
            self.assertEqual(er.state, "NOT_VISIBLE")
            pr = perclos.update(er.state, t)
        self.assertAlmostEqual(pr.valid_observation_sec, valid_before, delta=0.1)
        self.assertEqual(pr.perclos_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
