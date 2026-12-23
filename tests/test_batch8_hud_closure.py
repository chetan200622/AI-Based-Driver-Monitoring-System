"""
tests/test_batch8_hud_closure.py
Regression tests for Phase 2.7 Batch 8:
  - Separate current behaviour observations from cumulative PERCLOS fatigue
  - Verify Scenarios A, B, C, partial tracking loss, and PERCLOS recovery
  - Ensure no misleading ATTENTIVE/SAFE banner when fatigue is elevated or tracking is lost
"""

import os
import sys
import unittest
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.eye_tracker import EyeTrackingResult
from modules.perclos import PERCLOSResult
from modules.mouth_tracker import MouthTrackingResult
from modules.head_pose import HeadPoseResult
from modules.iris_tracker import IrisTrackingResult
from verify_phase2 import build_hud_status_lines, draw_phase2_hud


def make_results(
    eye_state="OPEN",
    microsleep=False,
    head_dist=False,
    mouth_state="NORMAL",
    pose_state="FORWARD",
    perclos_pct=0.0,
    perclos_alert=False,
    iris_avail=True,
    iris_state="CENTER",
):
    eye_r = EyeTrackingResult(0.30, 0.30, 0.30, eye_state, 2.0 if microsleep else 0.0, microsleep, False, 0.0, 1, 10.0)
    per_r = PERCLOSResult(perclos_pct, perclos_alert, 30.0, perclos_pct * 0.3, True, 300)
    m_r = MouthTrackingResult(0.20, mouth_state, 0.0, False, 0, 0.0, False)
    p_r = HeadPoseResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "LEFT" if head_dist else "FORWARD", pose_state, 2.1 if head_dist else 0.0, head_dist, False, None, None)
    i_r = IrisTrackingResult(0.50, 0.0, "CENTER", iris_state, 0.0, False, iris_avail)
    return eye_r, per_r, m_r, p_r, i_r


class TestHudSeparationClosure(unittest.TestCase):

    def test_scenario_a_normal_current_with_elevated_perclos(self):
        res = make_results(eye_state="OPEN", pose_state="FORWARD", perclos_pct=32.5, perclos_alert=True)
        bg, primary, p_col, secondary, s_col = build_hud_status_lines(True, "ACTIVE", *res)
        self.assertEqual(primary, "CURRENT: Eyes open | Head forward")
        self.assertIn("ELEVATED FATIGUE INDICATORS: PERCLOS 32.5%", secondary)
        self.assertNotIn("ATTENTIVE", primary.upper())
        self.assertNotIn("SAFE", primary.upper())
        # Amber banner (not dark green safe)
        self.assertEqual(bg, (0, 110, 200))

    def test_scenario_b_active_critical_warning_with_elevated_perclos(self):
        res = make_results(eye_state="OPEN", head_dist=True, pose_state="DISTRACTED", perclos_pct=32.5, perclos_alert=True)
        bg, primary, p_col, secondary, s_col = build_hud_status_lines(True, "ACTIVE", *res)
        self.assertTrue(primary.startswith("CRITICAL: SUSTAINED HEAD DEVIATION"))
        self.assertIn("ELEVATED FATIGUE INDICATORS: PERCLOS 32.5%", secondary)
        self.assertEqual(bg, (0, 0, 180))

    def test_scenario_c_tracking_loss_with_historical_perclos(self):
        res = make_results(
            eye_state="NOT_VISIBLE", mouth_state="NOT_VISIBLE", pose_state="NOT_VISIBLE",
            perclos_pct=55.5, perclos_alert=True, iris_avail=False, iris_state="UNAVAILABLE"
        )
        bg, primary, p_col, secondary, s_col = build_hud_status_lines(True, "ACTIVE", *res)
        self.assertEqual(primary, "WARNING: MONITORING UNAVAILABLE / TRACKING LOST")
        self.assertEqual(secondary, "ELEVATED FATIGUE INDICATORS: PERCLOS 55.5% (PAUSED)")
        self.assertNotIn("ATTENTIVE", primary.upper())
        self.assertEqual(bg, (0, 90, 200))

    def test_partial_tracking_loss_with_elevated_perclos(self):
        res = make_results(eye_state="NOT_VISIBLE", mouth_state="NORMAL", pose_state="FORWARD", perclos_pct=28.0, perclos_alert=True)
        bg, primary, p_col, secondary, s_col = build_hud_status_lines(True, "ACTIVE", *res)
        self.assertEqual(primary, "STATUS: PARTIAL TRACKING LOSS")
        self.assertIn("ELEVATED FATIGUE INDICATORS: PERCLOS 28.0% (PAUSED)", secondary)
        self.assertNotIn("ATTENTIVE", primary.upper())

    def test_perclos_below_threshold_returns_green_attentive(self):
        res = make_results(eye_state="OPEN", pose_state="FORWARD", perclos_pct=10.0, perclos_alert=False)
        bg, primary, p_col, secondary, s_col = build_hud_status_lines(True, "ACTIVE", *res)
        self.assertEqual(primary, "STATUS: NO DETECTED BEHAVIOURAL WARNING")
        self.assertEqual(p_col, (0, 255, 0))
        self.assertEqual(secondary, "")

        # Verify HUD renders cleanly on 1280x720 and 640x480 without errors
        for h, w in ((720, 1280), (480, 640)):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            out = draw_phase2_hud(frame, "ACTIVE", 1.0, True, *res, 20.0)
            self.assertEqual(out.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
