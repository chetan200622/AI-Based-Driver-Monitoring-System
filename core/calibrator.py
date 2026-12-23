"""
core/calibrator.py
Personalized startup calibration engine for Driver Monitoring System (DMS).
Collects 8-10 seconds of driver observation, performs robust outlier rejection,
and computes customized EAR, MAR, neutral head pose, and iris baselines.
Includes runtime adaptive calibration freeze safeguards.
"""

import os
import sys
import time
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Optional, Tuple, NamedTuple
from modules.face_mesh import (
    FaceLandmarksResult,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
    MOUTH_MAR_INDICES,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_IRIS_CENTER,
    RIGHT_IRIS_CENTER,
    are_landmarks_valid,
    calculate_bilateral_iris_ratio
)


# Canonical 3D model feature points for solvePnP (in millimeters)
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # Nose tip (index 1)
    (0.0, -330.0, -65.0),      # Chin (index 199)
    (-225.0, 170.0, -135.0),   # Left eye outer corner (index 33)
    (225.0, 170.0, -135.0),    # Right eye outer corner (index 263)
    (-150.0, -150.0, -125.0),  # Left mouth corner (index 61)
    (150.0, -150.0, -125.0)    # Right mouth corner (index 291)
], dtype=np.float64)


def normalize_angle_diff(angle_deg: float, reference_deg: float) -> float:
    """
    Computes the shortest signed angular difference (angle_deg - reference_deg)
    normalized to the [-180.0, 180.0) degree interval to prevent wrap-around jumps.
    """
    return ((angle_deg - reference_deg + 180.0) % 360.0) - 180.0


def _circular_median_deg(angles: np.ndarray) -> float:
    """Computes a wrap-safe median angle in [-180.0, 180.0) degrees."""
    ref = float(angles[0])
    unwrapped = np.array([ref + normalize_angle_diff(float(a), ref) for a in angles], dtype=np.float64)
    med = float(np.median(unwrapped))
    return normalize_angle_diff(med, 0.0)


class CalibrationBaselines(NamedTuple):
    """Personalized baselines and thresholds calculated for a specific driver."""
    ear_baseline: float
    ear_threshold: float
    mar_baseline: float
    mar_threshold: float
    neutral_pitch: float
    neutral_yaw: float
    neutral_roll: float
    iris_v_baseline: float
    clean_sample_count: int
    iris_baseline_valid: bool = True


def calculate_ear(landmarks_px: np.ndarray, indices: List[int]) -> float:
    """Calculates Eye Aspect Ratio (EAR) for a 6-landmark eye contour."""
    p1 = landmarks_px[indices[0]]
    p2 = landmarks_px[indices[1]]
    p3 = landmarks_px[indices[2]]
    p4 = landmarks_px[indices[3]]
    p5 = landmarks_px[indices[4]]
    p6 = landmarks_px[indices[5]]

    # Vertical distances
    dist_v1 = np.linalg.norm(p2 - p6)
    dist_v2 = np.linalg.norm(p3 - p5)
    # Horizontal distance
    dist_h = np.linalg.norm(p1 - p4)

    if dist_h < 1e-6:
        return 0.0
    return float((dist_v1 + dist_v2) / (2.0 * dist_h))


def calculate_mar(landmarks_px: np.ndarray, indices: List[int]) -> float:
    """Calculates Mouth Aspect Ratio (MAR) using 8 mouth contour points."""
    p1 = landmarks_px[indices[0]]  # 61 Left corner
    p2 = landmarks_px[indices[1]]  # 81
    p3 = landmarks_px[indices[2]]  # 13 Top center
    p4 = landmarks_px[indices[3]]  # 311
    p5 = landmarks_px[indices[4]]  # 291 Right corner
    p6 = landmarks_px[indices[5]]  # 402
    p7 = landmarks_px[indices[6]]  # 14 Bottom center
    p8 = landmarks_px[indices[7]]  # 178

    dist_v1 = np.linalg.norm(p2 - p8)
    dist_v2 = np.linalg.norm(p3 - p7)
    dist_v3 = np.linalg.norm(p4 - p6)
    dist_h = np.linalg.norm(p1 - p5)

    if dist_h < 1e-6:
        return 0.0
    return float((dist_v1 + dist_v2 + dist_v3) / (2.0 * dist_h))


def estimate_head_pose(
    landmarks_px: np.ndarray,
    img_w: int,
    img_h: int
) -> Tuple[float, float, float]:
    """
    Computes Euler angles (Pitch, Yaw, Roll) in degrees using OpenCV solvePnP.
    """
    image_points = np.array([
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[0]],  # Nose
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[1]],  # Chin
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[2]],  # Left eye outer
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[3]],  # Right eye outer
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[4]],  # Left mouth
        landmarks_px[HEAD_POSE_LANDMARK_INDICES[5]]   # Right mouth
    ], dtype=np.float64)

    # Approximate focal length and principal center
    focal_length = img_w
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0.0, center[0]],
        [0.0, focal_length, center[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0

    rot_matrix, _ = cv2.Rodrigues(rotation_vector)
    # Extract Euler angles from rotation matrix
    proj_matrix = np.hstack((rot_matrix, np.zeros((3, 1))))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

    pitch = float(euler_angles[0, 0])
    yaw = float(euler_angles[1, 0])
    roll = float(euler_angles[2, 0])

    return pitch, yaw, roll


def calculate_iris_ratio(landmarks_px: np.ndarray) -> float:
    """
    Calculates bilateral vertical iris position ratio across both eyelids.
    Uses the shared calculate_bilateral_iris_ratio helper and returns 0.5 only
    as a neutral display fallback when eyes/iris are unavailable.
    """
    ratio, is_available = calculate_bilateral_iris_ratio(landmarks_px)
    if not is_available or ratio is None:
        return 0.5
    return ratio


class StartupCalibrator:
    """
    Manages the 8-10 second driver calibration session.
    Filters out noise, blinks, and talking before finalizing thresholds.
    """

    def __init__(
        self,
        duration_seconds: float = 8.0,
        target_clean_frames: int = 180,
        ear_factor: float = 0.72,
        mar_factor: float = 1.95,
        outlier_ear_drop_percent: float = 25.0,
        outlier_mar_rise_percent: float = 40.0,
        outlier_pose_dev_deg: float = 10.0,
        min_clean_samples: int = 30,
        min_mar_threshold: float = 0.0,
        min_valid_ear_baseline: float = 0.12,
        max_valid_ear_baseline: float = 0.65,
        min_valid_mar_baseline: float = 0.0,
        max_valid_mar_baseline: float = 0.60,
        max_duration_seconds: float = 20.0
    ):
        self.duration_seconds = float(duration_seconds)
        self.max_duration_seconds = max(self.duration_seconds, float(max_duration_seconds))
        self.required_samples: int = max(15, int(self.duration_seconds * 15))
        # target_clean_frames represents the ideal sample goal; min_clean_samples
        # is the hard lower bound required to finalize calibration on low-FPS cameras.
        self.target_clean_frames = target_clean_frames
        self.min_clean_samples = min_clean_samples
        self.ear_factor = ear_factor
        self.mar_factor = mar_factor
        self.min_mar_threshold = max(0.0, min_mar_threshold)
        self.outlier_ear_drop_percent = outlier_ear_drop_percent
        self.outlier_mar_rise_percent = outlier_mar_rise_percent
        self.outlier_pose_dev_deg = outlier_pose_dev_deg
        self.min_valid_ear_baseline = float(min_valid_ear_baseline)
        self.max_valid_ear_baseline = float(max_valid_ear_baseline)
        self.min_valid_mar_baseline = float(min_valid_mar_baseline)
        self.max_valid_mar_baseline = float(max_valid_mar_baseline)

        self.start_time: Optional[float] = None
        self.is_calibrated: bool = False
        self.failed: bool = False
        self.is_extending: bool = False
        self.elapsed_seconds: float = 0.0
        self.last_total_samples: int = 0
        self.last_accepted_samples: int = 0
        self.last_rejected_samples: int = 0
        self.baselines: Optional[CalibrationBaselines] = None
        self.last_failure_reason: Optional[str] = None

        # Sample buffers
        self.raw_ear: List[float] = []
        self.raw_mar: List[float] = []
        self.raw_pose: List[Tuple[float, float, float]] = []
        self.raw_iris: List[Optional[float]] = []

    def start(self, timestamp: Optional[float] = None) -> None:
        """Begins or resets calibration timing."""
        self.start_time = time.monotonic() if timestamp is None else float(timestamp)
        self.is_calibrated = False
        self.failed = False
        self.is_extending = False
        self.elapsed_seconds = 0.0
        self.last_failure_reason = None
        self.baselines = None
        self.raw_ear.clear()
        self.raw_mar.clear()
        self.raw_pose.clear()
        self.raw_iris.clear()

    def get_progress(self) -> float:
        """Returns progress fraction from 0.0 to 1.0 (tracks elapsed & sample readiness)."""
        if self.start_time is None:
            return 0.0
        if self.is_calibrated:
            return 1.0
        time_frac = min(1.0, self.elapsed_seconds / max(1e-6, self.duration_seconds))
        sample_frac = min(1.0, len(self.raw_ear) / max(1, self.required_samples))
        return min(time_frac, sample_frac) if self.is_extending else time_frac

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        img_w: int,
        img_h: int,
        timestamp: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Ingests a frame's face telemetry during calibration.
        Extends smoothly up to max_duration_seconds when low FPS prevents meeting
        required_samples within duration_seconds, without discarding valid samples
        or triggering indefinite automatic restart loops.

        Returns:
            (is_complete: bool, status_message: str)
        """
        if self.is_calibrated:
            return True, "Calibration Complete"

        now = time.monotonic() if timestamp is None else float(timestamp)
        if self.start_time is None:
            self.start(timestamp=now)

        if self.failed:
            return False, f"CALIBRATION FAILED: {self.last_failure_reason}"

        elapsed = max(0.0, now - self.start_time)
        self.elapsed_seconds = elapsed

        required_indices = LEFT_EYE_EAR_INDICES + RIGHT_EYE_EAR_INDICES + MOUTH_MAR_INDICES + HEAD_POSE_LANDMARK_INDICES
        if not mesh_result.detected or not are_landmarks_valid(mesh_result.landmarks_px, required_indices):
            if elapsed >= self.max_duration_seconds:
                self.failed = True
                self.is_extending = False
                self.last_failure_reason = (
                    f"Insufficient valid samples ({len(self.raw_ear)}/{self.required_samples}) "
                    f"within {self.max_duration_seconds:.0f}s."
                )
                return False, f"CALIBRATION FAILED: {self.last_failure_reason}"
            return False, f"Monitoring unavailable ({len(self.raw_ear)}/{self.required_samples}, {elapsed:.1f}s)"

        px = mesh_result.landmarks_px
        ear_l = calculate_ear(px, LEFT_EYE_EAR_INDICES)
        ear_r = calculate_ear(px, RIGHT_EYE_EAR_INDICES)
        ear = (ear_l + ear_r) / 2.0
        mar = calculate_mar(px, MOUTH_MAR_INDICES)
        pitch, yaw, roll = estimate_head_pose(px, img_w, img_h)
        if not (
            np.isfinite(ear)
            and np.isfinite(mar)
            and np.isfinite(pitch)
            and np.isfinite(yaw)
            and np.isfinite(roll)
        ):
            return False, f"Invalid landmark sample ({len(self.raw_ear)}/{self.required_samples}, {elapsed:.1f}s)"

        iris_v, iris_ok = calculate_bilateral_iris_ratio(px)

        self.raw_ear.append(ear)
        self.raw_mar.append(mar)
        self.raw_pose.append((pitch, yaw, roll))
        self.raw_iris.append(iris_v if iris_ok else None)

        progress = int(min(1.0, elapsed / max(1e-6, self.duration_seconds)) * 100)

        if elapsed >= self.duration_seconds:
            if len(self.raw_ear) < self.required_samples:
                if elapsed < self.max_duration_seconds:
                    self.is_extending = True
                    return False, (
                        f"Collecting additional samples "
                        f"({len(self.raw_ear)}/{self.required_samples}, {elapsed:.1f}/{self.max_duration_seconds:.0f}s)"
                    )
                self.failed = True
                self.is_extending = False
                self.last_failure_reason = (
                    f"Insufficient valid samples ({len(self.raw_ear)}/{self.required_samples}) "
                    f"within {self.max_duration_seconds:.0f}s."
                )
                return False, f"CALIBRATION FAILED: {self.last_failure_reason}"

            ok, msg = self._finalize_calibration(allow_extend=(elapsed < self.max_duration_seconds))
            if ok:
                self.is_extending = False
                return True, msg
            if self.is_extending and not self.failed:
                return False, (
                    f"Collecting additional clean samples "
                    f"({len(self.raw_ear)}/{self.required_samples}, {elapsed:.1f}/{self.max_duration_seconds:.0f}s)"
                )
            return False, msg

        return False, f"Relaxed face, neutral forward... {progress}% ({len(self.raw_ear)}/{self.required_samples})"

    def _finalize_calibration(self, allow_extend: bool = False) -> Tuple[bool, str]:
        """Filters out blinks, talking, and head shifts, then calculates baselines."""
        min_required = self.required_samples
        if len(self.raw_ear) < min_required:
            # Direct call fallback preserves legacy behaviour without infinite loop in update()
            self.start()
            return False, "Too many lost frames. Restarting calibration..."

        # Compute wrap-safe running medians for outlier rejection
        med_ear = float(np.median(self.raw_ear))
        med_mar = float(np.median(self.raw_mar))
        pitch_arr = np.array([p[0] for p in self.raw_pose])
        yaw_arr = np.array([p[1] for p in self.raw_pose])
        roll_arr = np.array([p[2] for p in self.raw_pose])
        med_pitch = _circular_median_deg(pitch_arr)
        med_yaw = _circular_median_deg(yaw_arr)
        med_roll = _circular_median_deg(roll_arr)

        clean_ear: List[float] = []
        clean_mar: List[float] = []
        clean_pitch: List[float] = []
        clean_yaw: List[float] = []
        clean_roll: List[float] = []
        clean_iris: List[float] = []

        ear_min_factor = 1.0 - (self.outlier_ear_drop_percent / 100.0)
        mar_max_factor = 1.0 + (self.outlier_mar_rise_percent / 100.0)

        # Outlier filtering loop
        for idx in range(len(self.raw_ear)):
            ear_val = self.raw_ear[idx]
            mar_val = self.raw_mar[idx]
            p, y, r = self.raw_pose[idx]

            # Reject blink frames (EAR dropped > outlier_ear_drop_percent below median)
            if ear_val < (med_ear * ear_min_factor):
                continue

            # Reject talking/mouth movements (MAR rose > outlier_mar_rise_percent above median)
            if mar_val > (med_mar * mar_max_factor):
                continue

            # Reject head shifts (> outlier_pose_dev_deg wrap-safe deviation from median pose)
            if (
                abs(normalize_angle_diff(y, med_yaw)) > self.outlier_pose_dev_deg
                or abs(normalize_angle_diff(p, med_pitch)) > self.outlier_pose_dev_deg
            ):
                continue

            clean_ear.append(ear_val)
            clean_mar.append(mar_val)
            clean_pitch.append(p)
            clean_yaw.append(y)
            clean_roll.append(r)
            if self.raw_iris[idx] is not None:
                clean_iris.append(self.raw_iris[idx])

        self.last_total_samples = len(self.raw_ear)
        self.last_accepted_samples = len(clean_ear)
        self.last_rejected_samples = len(self.raw_ear) - len(clean_ear)

        if len(clean_ear) < self.min_clean_samples:
            if allow_extend:
                self.is_extending = True
                return False, "Collecting additional clean samples..."
            # Driver moved or talked too much during calibration — fail explicitly, no auto-restart loop
            self.is_extending = False
            self.failed = True
            self.last_failure_reason = (
                f"Insufficient clean samples ({len(clean_ear)}/{self.min_clean_samples}). "
                "Hold still and look forward."
            )
            return False, f"CALIBRATION FAILED: {self.last_failure_reason}"

        final_ear_base = float(np.median(clean_ear))
        final_mar_base = float(np.median(clean_mar))
        final_pitch_0 = _circular_median_deg(np.array(clean_pitch))
        final_yaw_0 = _circular_median_deg(np.array(clean_yaw))
        final_roll_0 = _circular_median_deg(np.array(clean_roll))

        # Validate baseline plausibility — never silently accept unrealistic baselines
        if not (
            np.isfinite(final_ear_base)
            and np.isfinite(final_mar_base)
            and np.isfinite(final_pitch_0)
            and np.isfinite(final_yaw_0)
            and np.isfinite(final_roll_0)
        ):
            self.failed = True
            self.is_extending = False
            self.last_failure_reason = "Non-finite baseline measurements."
            return False, f"CALIBRATION FAILED: {self.last_failure_reason} Retry with relaxed posture."

        if not (self.min_valid_ear_baseline <= final_ear_base <= self.max_valid_ear_baseline):
            self.failed = True
            self.is_extending = False
            self.last_failure_reason = f"Unrealistic EAR baseline ({final_ear_base:.3f}). Keep eyes open."
            return False, f"CALIBRATION FAILED: {self.last_failure_reason}"

        if not (self.min_valid_mar_baseline <= final_mar_base <= self.max_valid_mar_baseline):
            self.failed = True
            self.is_extending = False
            self.last_failure_reason = f"Unrealistic MAR baseline ({final_mar_base:.3f}). Keep mouth relaxed."
            return False, f"CALIBRATION FAILED: {self.last_failure_reason}"

        valid_iris_vals = [v for v in clean_iris if v is not None and np.isfinite(v) and 0.05 <= v <= 0.95]
        iris_baseline_valid = len(valid_iris_vals) > 0
        final_iris_base = float(np.median(valid_iris_vals)) if iris_baseline_valid else 0.5
        final_mar_thresh = max(self.min_mar_threshold, final_mar_base * self.mar_factor)
        self.last_failure_reason = None

        self.baselines = CalibrationBaselines(
            ear_baseline=round(final_ear_base, 3),
            ear_threshold=round(final_ear_base * self.ear_factor, 3),
            mar_baseline=round(final_mar_base, 3),
            mar_threshold=round(final_mar_thresh, 3),
            neutral_pitch=round(final_pitch_0, 1),
            neutral_yaw=round(final_yaw_0, 1),
            neutral_roll=round(final_roll_0, 1),
            iris_v_baseline=round(final_iris_base, 3),
            clean_sample_count=len(clean_ear),
            iris_baseline_valid=iris_baseline_valid
        )
        self.is_calibrated = True
        return True, "Calibration Complete. System Armed."


if __name__ == "__main__":
    print("[TEST] Running calibrator unit test with synthetic frame sequence...")
    calibrator = StartupCalibrator(duration_seconds=1.0)
    calibrator.start()

    # Create dummy landmarks simulating an open-eye driver with one blink
    done = False
    msg = ""
    start_t = time.monotonic()
    while not done and (time.monotonic() - start_t < 2.0):
        dummy_px = np.zeros((478, 2), dtype=np.int32)
        # Eye landmarks (default open ~ 0.30 EAR)
        dummy_px[33] = [100, 200]
        dummy_px[133] = [140, 200]
        dummy_px[160] = [115, 190]
        dummy_px[158] = [125, 190]
        dummy_px[144] = [115, 210]
        dummy_px[153] = [125, 210]

        # Right eye
        dummy_px[362] = [200, 200]
        dummy_px[263] = [240, 200]
        dummy_px[385] = [215, 190]
        dummy_px[387] = [225, 190]
        dummy_px[380] = [215, 210]
        dummy_px[373] = [225, 210]

        # Mouth landmarks
        dummy_px[61] = [150, 300]
        dummy_px[291] = [210, 300]
        dummy_px[13] = [180, 290]
        dummy_px[14] = [180, 310]
        dummy_px[81] = [165, 292]
        dummy_px[178] = [165, 308]
        dummy_px[311] = [195, 292]
        dummy_px[402] = [195, 308]

        # Head pose landmarks
        dummy_px[1] = [180, 230]    # Nose
        dummy_px[199] = [180, 350]  # Chin

        # Iris
        dummy_px[468] = [120, 200]
        dummy_px[159] = [120, 190]
        dummy_px[145] = [120, 210]

        res = FaceLandmarksResult(
            detected=True,
            landmarks_norm=None,
            landmarks_px=dummy_px,
            transformation_matrix=None,
            blendshapes={}
        )
        time.sleep(0.02)
        done, msg = calibrator.update(res, 640, 480)

    print(f"[TEST] Final Status: {msg}")
    if calibrator.baselines:
        print(f"[TEST] Computed Baselines:")
        print(f"  EAR Baseline:  {calibrator.baselines.ear_baseline}")
        print(f"  EAR Threshold: {calibrator.baselines.ear_threshold}")
        print(f"  MAR Baseline:  {calibrator.baselines.mar_baseline}")
        print(f"  MAR Threshold: {calibrator.baselines.mar_threshold}")
        print(f"  Clean Samples: {calibrator.baselines.clean_sample_count}")
        print("[TEST] Calibrator unit test SUCCESS!")
