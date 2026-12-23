"""
tests/test_preprocessor.py
Unit tests for Phase 2.8 Task 1: Conditional low-light CLAHE preprocessing.
"""

import os
import sys
import unittest
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.preprocessor import ConditionalCLAHEPreprocessor


def make_bgr_frame(base_val: int, h: int = 240, w: int = 320, textured: bool = True) -> np.ndarray:
    frame = np.full((h, w, 3), base_val, dtype=np.uint8)
    if textured:
        hi = min(255, base_val + 25)
        frame[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = hi
    return frame


class TestConditionalCLAHEPreprocessor(unittest.TestCase):

    def test_yaml_defaults_disabled(self):
        with open("config/settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prep_cfg = cfg["preprocessing"]
        self.assertFalse(prep_cfg["enabled"])
        self.assertGreater(prep_cfg["normal_light_threshold"], prep_cfg["low_light_threshold"])

    def test_normal_light_frame_bypassed(self):
        prep = ConditionalCLAHEPreprocessor(enabled=True, low_light_threshold=75.0, normal_light_threshold=95.0)
        frame = make_bgr_frame(140)
        res = prep.process(frame, timestamp=12.34)
        self.assertTrue(res.is_valid)
        self.assertFalse(res.enhanced)
        self.assertFalse(res.is_too_dark)
        self.assertEqual(res.reason, "NORMAL_LIGHT_BYPASS")
        self.assertEqual(res.timestamp, 12.34)
        self.assertIs(res.frame, frame)

    def test_low_light_enhanced_preserves_shape_dtype_and_original(self):
        prep = ConditionalCLAHEPreprocessor(enabled=True, low_light_threshold=75.0, normal_light_threshold=95.0)
        frame = make_bgr_frame(35)
        snapshot = frame.copy()
        res = prep.process(frame, timestamp=25.5)
        self.assertTrue(res.is_valid)
        self.assertTrue(res.enhanced)
        self.assertFalse(res.is_too_dark)
        self.assertEqual(res.reason, "LOW_LIGHT_ENHANCED")
        self.assertEqual(res.frame.shape, frame.shape)
        self.assertEqual(res.frame.dtype, np.uint8)
        self.assertEqual(res.timestamp, 25.5)
        # Original frame must remain untouched
        self.assertTrue(np.array_equal(frame, snapshot))
        self.assertIsNot(res.frame, frame)

    def test_brightness_transition_hysteresis_and_smoothing(self):
        prep = ConditionalCLAHEPreprocessor(
            enabled=True,
            low_light_threshold=75.0,
            normal_light_threshold=95.0,
            brightness_smoothing_alpha=1.0,  # isolate hysteresis band directly
        )
        # Activate enhancement in low light
        r1 = prep.process(make_bgr_frame(40), timestamp=1.0)
        self.assertTrue(r1.enhanced)
        # In hysteresis band (between 75 and 95): must stay active (no flicker)
        r2 = prep.process(make_bgr_frame(80), timestamp=2.0)
        self.assertTrue(r2.enhanced)
        # Above recovery threshold (> 95): deactivates cleanly
        r3 = prep.process(make_bgr_frame(140), timestamp=3.0)
        self.assertFalse(r3.enhanced)
        # Back into hysteresis band: must stay bypassed
        r4 = prep.process(make_bgr_frame(80), timestamp=4.0)
        self.assertFalse(r4.enhanced)

    def test_disabled_preprocessing_returns_original(self):
        prep = ConditionalCLAHEPreprocessor(enabled=False)
        frame = make_bgr_frame(30)
        res = prep.process(frame, timestamp=5.0)
        self.assertTrue(res.is_valid)
        self.assertFalse(res.enhanced)
        self.assertEqual(res.reason, "DISABLED")
        self.assertIs(res.frame, frame)

    def test_invalid_frame_handling(self):
        prep = ConditionalCLAHEPreprocessor(enabled=True)
        for bad in (None, np.zeros((10, 10), dtype=np.uint8), np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32)):
            res = prep.process(bad, timestamp=9.0)
            self.assertFalse(res.is_valid)
            self.assertFalse(res.enhanced)
            self.assertEqual(res.reason, "INVALID_FRAME")
            self.assertEqual(res.timestamp, 9.0)

    def test_completely_dark_frame_flagged_too_dark(self):
        prep = ConditionalCLAHEPreprocessor(enabled=True, dark_frame_threshold=10.0)
        black = np.zeros((240, 320, 3), dtype=np.uint8)
        res = prep.process(black, timestamp=7.0)
        self.assertTrue(res.is_valid)
        self.assertFalse(res.enhanced)
        self.assertTrue(res.is_too_dark)
        self.assertEqual(res.reason, "TOO_DARK")


if __name__ == "__main__":
    unittest.main()
