"""
core/preprocessor.py
Conditional low-light luminance preprocessing using OpenCV CLAHE.
Applies enhancement solely to the LAB L-channel when smoothed frame luminance
falls below a configurable low-light threshold (with hysteresis to prevent flicker).
Leaves normal-light frames and the caller's original frame untouched.
"""

from typing import NamedTuple, Optional, Tuple
import cv2
import numpy as np


class PreprocessingResult(NamedTuple):
    """Output frame and luminance diagnostics for a single frame."""
    frame: Optional[np.ndarray]
    enhanced: bool
    is_valid: bool
    is_too_dark: bool
    raw_brightness: float
    smoothed_brightness: float
    timestamp: float
    reason: str


class ConditionalCLAHEPreprocessor:
    """
    Lightweight, conditional CLAHE preprocessor operating on the LAB L-channel.
    Safe to keep disabled by default until comparative benchmarking proves benefit.
    """

    def __init__(
        self,
        enabled: bool = False,
        low_light_threshold: float = 75.0,
        normal_light_threshold: float = 95.0,
        dark_frame_threshold: float = 10.0,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        brightness_smoothing_alpha: float = 0.25,
    ):
        if normal_light_threshold < low_light_threshold:
            raise ValueError("normal_light_threshold must be >= low_light_threshold")
        if not (0.0 < brightness_smoothing_alpha <= 1.0):
            raise ValueError("brightness_smoothing_alpha must be in (0.0, 1.0]")

        self.enabled = bool(enabled)
        self.low_light_threshold = float(low_light_threshold)
        self.normal_light_threshold = float(normal_light_threshold)
        self.dark_frame_threshold = float(dark_frame_threshold)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = (int(clahe_tile_grid_size[0]), int(clahe_tile_grid_size[1]))
        self.brightness_smoothing_alpha = float(brightness_smoothing_alpha)

        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )
        self.smoothed_brightness: Optional[float] = None
        self.enhancement_active: bool = False

    def _is_valid_bgr_frame(self, frame: Optional[np.ndarray]) -> bool:
        if frame is None or not isinstance(frame, np.ndarray):
            return False
        if frame.ndim != 3 or frame.shape[2] != 3:
            return False
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            return False
        if frame.dtype != np.uint8:
            return False
        return True

    def _estimate_luminance(self, lab_frame: np.ndarray) -> float:
        """Estimates mean luminance from the LAB L-channel (0..255)."""
        return float(cv2.mean(lab_frame[:, :, 0])[0])

    def process(self, bgr_frame: Optional[np.ndarray], timestamp: float = 0.0) -> PreprocessingResult:
        """
        Conditionally enhances a BGR frame for facial landmark inference without
        mutating the input frame or altering its dimensions, dtype, or timestamp.
        """
        if not self._is_valid_bgr_frame(bgr_frame):
            return PreprocessingResult(
                frame=bgr_frame,
                enhanced=False,
                is_valid=False,
                is_too_dark=False,
                raw_brightness=0.0,
                smoothed_brightness=self.smoothed_brightness or 0.0,
                timestamp=timestamp,
                reason="INVALID_FRAME",
            )

        if not self.enabled:
            return PreprocessingResult(
                frame=bgr_frame,
                enhanced=False,
                is_valid=True,
                is_too_dark=False,
                raw_brightness=0.0,
                smoothed_brightness=self.smoothed_brightness or 0.0,
                timestamp=timestamp,
                reason="DISABLED",
            )

        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        raw_l = self._estimate_luminance(lab)

        if self.smoothed_brightness is None:
            self.smoothed_brightness = raw_l
        else:
            a = self.brightness_smoothing_alpha
            self.smoothed_brightness = a * raw_l + (1.0 - a) * self.smoothed_brightness

        smooth_l = self.smoothed_brightness

        # Do not amplify near-black sensor noise into false contrast
        if smooth_l < self.dark_frame_threshold:
            self.enhancement_active = False
            return PreprocessingResult(
                frame=bgr_frame,
                enhanced=False,
                is_valid=True,
                is_too_dark=True,
                raw_brightness=round(raw_l, 2),
                smoothed_brightness=round(smooth_l, 2),
                timestamp=timestamp,
                reason="TOO_DARK",
            )

        # Hysteresis switching between original and CLAHE-enhanced frame
        if not self.enhancement_active and smooth_l < self.low_light_threshold:
            self.enhancement_active = True
        elif self.enhancement_active and smooth_l > self.normal_light_threshold:
            self.enhancement_active = False

        if not self.enhancement_active:
            return PreprocessingResult(
                frame=bgr_frame,
                enhanced=False,
                is_valid=True,
                is_too_dark=False,
                raw_brightness=round(raw_l, 2),
                smoothed_brightness=round(smooth_l, 2),
                timestamp=timestamp,
                reason="NORMAL_LIGHT_BYPASS",
            )

        # Enhance L-channel only, returning a new BGR frame (original untouched)
        enhanced_lab = lab.copy()
        enhanced_lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        return PreprocessingResult(
            frame=enhanced_bgr,
            enhanced=True,
            is_valid=True,
            is_too_dark=False,
            raw_brightness=round(raw_l, 2),
            smoothed_brightness=round(smooth_l, 2),
            timestamp=timestamp,
            reason="LOW_LIGHT_ENHANCED",
        )

    def reset(self) -> None:
        """Resets temporal brightness smoothing and hysteresis state."""
        self.smoothed_brightness = None
        self.enhancement_active = False


if __name__ == "__main__":
    print("[TEST] Running ConditionalCLAHEPreprocessor standalone verification...")
    prep = ConditionalCLAHEPreprocessor(enabled=True)
    dark_img = np.full((240, 320, 3), 35, dtype=np.uint8)
    dark_img[60:180, 100:220] = 55
    bright_img = np.full((240, 320, 3), 150, dtype=np.uint8)
    orig_copy = dark_img.copy()

    r_dark = prep.process(dark_img, timestamp=1.0)
    assert r_dark.is_valid and r_dark.enhanced and np.array_equal(dark_img, orig_copy)
    prep.reset()
    r_bright = prep.process(bright_img, timestamp=2.0)
    assert r_bright.is_valid and not r_bright.enhanced
    print("[TEST] Preprocessor standalone verification SUCCESS!")
