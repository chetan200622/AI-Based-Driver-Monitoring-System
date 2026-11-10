"""
tests/test_perclos.py
Unit test suite for Subpart 2.2: PERCLOS Rolling Window Calculator.
Verifies:
  - Rolling window eviction over 60 seconds
  - Window priming requirement
  - Accurate cumulative closure percentage
  - Tracking loss (NOT_VISIBLE) exclusion from closure tally
"""

import os
import sys
import unittest

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.perclos import PERCLOSCalculator, PERCLOSResult


class TestPERCLOSCalculator(unittest.TestCase):

    def setUp(self):
        self.calc = PERCLOSCalculator(
            window_seconds=60.0,
            fatigue_threshold_percent=15.0,
            min_primed_seconds=10.0
        )

    def test_window_not_primed_initially(self):
        """Should not trigger fatigue alert during the first few seconds of driving."""
        t = 100.0
        # 5 seconds of closed eyes (< min_primed_seconds of 10s)
        for _ in range(50):
            t += 0.1
            res = self.calc.update("CLOSED", t)

        self.assertFalse(res.is_window_primed)
        self.assertFalse(res.fatigue_alert)
        self.assertGreater(res.perclos_percent, 15.0)  # High %, but suppressed until primed

    def test_alert_awake_driver(self):
        """Awake driver (all OPEN) maintains 0% PERCLOS."""
        t = 100.0
        for _ in range(150):  # 15s of open eyes
            t += 0.1
            res = self.calc.update("OPEN", t)

        self.assertTrue(res.is_window_primed)
        self.assertEqual(res.perclos_percent, 0.0)
        self.assertFalse(res.fatigue_alert)

    def test_fatigue_alert_triggered(self):
        """Driver with ~25% cumulative closure triggers fatigue alert once primed."""
        t = 100.0
        # 20 seconds: 1 out of 4 frames closed = 25% closure
        for i in range(200):
            t += 0.1
            state = "CLOSED" if (i % 4 == 0) else "OPEN"
            res = self.calc.update(state, t)

        self.assertTrue(res.is_window_primed)
        self.assertAlmostEqual(res.perclos_percent, 25.0, delta=1.5)
        self.assertTrue(res.fatigue_alert)

    def test_not_visible_excluded_from_closure(self):
        """NOT_VISIBLE (lost tracking, sunglasses) must not inflate PERCLOS."""
        t = 100.0
        # 15 seconds awake
        for _ in range(150):
            t += 0.1
            self.calc.update("OPEN", t)

        # 10 seconds tracking lost
        for _ in range(100):
            t += 0.1
            res = self.calc.update("NOT_VISIBLE", t)

        # Cumulative closure must still be zero
        self.assertEqual(res.closed_observation_sec, 0.0)
        self.assertEqual(res.perclos_percent, 0.0)
        self.assertFalse(res.fatigue_alert)

    def test_window_eviction(self):
        """Old samples older than 60s are evicted from history."""
        t = 100.0
        # 10s closed
        for _ in range(100):
            t += 0.1
            self.calc.update("CLOSED", t)

        # Advance clock by 65 seconds of open eyes
        for _ in range(650):
            t += 0.1
            res = self.calc.update("OPEN", t)

        # The initial closed frames from >60s ago must have fallen out
        self.assertEqual(res.perclos_percent, 0.0)
        self.assertFalse(res.fatigue_alert)


if __name__ == "__main__":
    unittest.main()
