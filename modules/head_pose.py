"""
modules/head_pose.py
3D Head Pose estimation via OpenCV solvePnP with relative neutral posture calibration
and natural glance (mirror checks < 1.5s) vs sustained distraction (> 1.8s) filtering.
"""

import os
import sys
import cv2
import numpy as np
from typing import Optional, Tuple, NamedTuple

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_mesh import FaceLandmarksResult, HEAD_POSE_LANDMARK_INDICES, are_landmarks_valid
from core.calibrator import MODEL_POINTS_3D, estimate_head_pose, normalize_angle_diff


class HeadPoseResult(NamedTuple):
    """Encapsulates 3D head orientation telemetry and distraction event states."""
    pitch: float                   # Raw Euler pitch in degrees
    yaw: float                     # Raw Euler yaw in degrees
    roll: float                    # Raw Euler roll in degrees
    delta_pitch: float             # Deviation from calibrated neutral pitch
    delta_yaw: float               # Deviation from calibrated neutral yaw
    delta_roll: float              # Deviation from calibrated neutral roll
    direction: str                 # "FORWARD", "LEFT", "RIGHT", "DOWN", "UP"
    state: str                     # "FORWARD", "NATURAL_GLANCE", "DISTRACTED", "NOT_VISIBLE"
    distraction_duration: float    # Elapsed seconds continuously looking away
    distraction_alert: bool        # True if sustained distraction >= 1.8s
    is_glance: bool                # True during brief glance (< 1.5s)
    rvec: Optional[np.ndarray]     # Rotation vector for 3D axis projection
    tvec: Optional[np.ndarray]     # Translation vector for 3D axis projection


class HeadPoseTracker:
    """
    Computes 3D head pose and filters out natural driving glances from real distractions.
    """

    def __init__(
        self,
        yaw_thresh_deg: float = 26.0,
        pitch_down_thresh_deg: float = -20.0,
        pitch_up_thresh_deg: float = 25.0,
        glance_max_sec: float = 1.50,
        distraction_sec: float = 1.80,
        recovery_grace_sec: float = 0.0,
        max_frame_gap_sec: Optional[float] = None
    ):
        self.yaw_thresh_deg = yaw_thresh_deg
        self.pitch_down_thresh_deg = pitch_down_thresh_deg
        self.pitch_up_thresh_deg = pitch_up_thresh_deg
        self.glance_max_sec = glance_max_sec
        self.distraction_sec = distraction_sec
        self.recovery_grace_sec = max(0.0, recovery_grace_sec)
        self.max_frame_gap_sec = max_frame_gap_sec

        # State variables
        self.is_looking_away: bool = False
        self.away_start_time: Optional[float] = None
        self.recovery_start_time: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.last_direction: str = "FORWARD"

    def _clear_active_distraction(self) -> None:
        self.is_looking_away = False
        self.away_start_time = None
        self.recovery_start_time = None
        self.last_direction = "FORWARD"

    def update(
        self,
        mesh_result: FaceLandmarksResult,
        neutral_pose: Tuple[float, float, float],
        img_w: int,
        img_h: int,
        timestamp: float
    ) -> HeadPoseResult:
        """
        Calculates head orientation relative to neutral posture and evaluates distraction.

        Args:
            mesh_result: Detection result from FaceMeshDetector
            neutral_pose: (neutral_pitch, neutral_yaw, neutral_roll) from calibration
            img_w: Width of video frame in pixels
            img_h: Height of video frame in pixels
            timestamp: Monotonic timestamp in seconds

        Returns:
            HeadPoseResult with Euler angles, deviations, and distraction status.
        """
        if self.last_timestamp is not None:
            gap = timestamp - self.last_timestamp
            if gap < 0.0 or (self.max_frame_gap_sec is not None and gap > self.max_frame_gap_sec):
                self._clear_active_distraction()
        self.last_timestamp = timestamp

        # If face is lost or pose landmarks are malformed/non-finite
        if not mesh_result.detected or not are_landmarks_valid(mesh_result.landmarks_px, HEAD_POSE_LANDMARK_INDICES):
            if self.is_looking_away or self.recovery_start_time is not None:
                self._clear_active_distraction()

            return HeadPoseResult(
                pitch=0.0, yaw=0.0, roll=0.0,
                delta_pitch=0.0, delta_yaw=0.0, delta_roll=0.0,
                direction="UNKNOWN",
                state="NOT_VISIBLE",
                distraction_duration=0.0,
                distraction_alert=False,
                is_glance=False,
                rvec=None, tvec=None
            )

        px = mesh_result.landmarks_px

        # Construct 2D image points from canonical indices
        image_points = np.array([
            px[HEAD_POSE_LANDMARK_INDICES[0]],  # Nose
            px[HEAD_POSE_LANDMARK_INDICES[1]],  # Chin
            px[HEAD_POSE_LANDMARK_INDICES[2]],  # Left eye outer
            px[HEAD_POSE_LANDMARK_INDICES[3]],  # Right eye outer
            px[HEAD_POSE_LANDMARK_INDICES[4]],  # Left mouth
            px[HEAD_POSE_LANDMARK_INDICES[5]]   # Right mouth
        ], dtype=np.float64)

        focal_length = img_w
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return HeadPoseResult(
                pitch=0.0, yaw=0.0, roll=0.0,
                delta_pitch=0.0, delta_yaw=0.0, delta_roll=0.0,
                direction="UNKNOWN",
                state="NOT_VISIBLE",
                distraction_duration=0.0,
                distraction_alert=False,
                is_glance=False,
                rvec=None, tvec=None
            )

        rot_matrix, _ = cv2.Rodrigues(rvec)
        proj_matrix = np.hstack((rot_matrix, np.zeros((3, 1))))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

        pitch = float(euler_angles[0, 0])
        yaw = float(euler_angles[1, 0])
        roll = float(euler_angles[2, 0])

        if not (np.isfinite(pitch) and np.isfinite(yaw) and np.isfinite(roll)):
            self._clear_active_distraction()
            return HeadPoseResult(
                pitch=0.0, yaw=0.0, roll=0.0,
                delta_pitch=0.0, delta_yaw=0.0, delta_roll=0.0,
                direction="UNKNOWN",
                state="NOT_VISIBLE",
                distraction_duration=0.0,
                distraction_alert=False,
                is_glance=False,
                rvec=None, tvec=None
            )

        neutral_p, neutral_y, neutral_r = neutral_pose
        # Normalize shortest signed angular difference across the +/-180 deg boundary.
        # Negate pitch delta so looking DOWN is negative (< pitch_down_thresh_deg)
        # and looking UP is positive (> pitch_up_thresh_deg) with MODEL_POINTS_3D (+Y up).
        delta_p = -normalize_angle_diff(pitch, neutral_p)
        delta_y = normalize_angle_diff(yaw, neutral_y)
        delta_r = normalize_angle_diff(roll, neutral_r)

        # Determine gaze direction
        direction = "FORWARD"
        is_deviated = False

        if delta_y > self.yaw_thresh_deg:
            direction = "RIGHT"
            is_deviated = True
        elif delta_y < -self.yaw_thresh_deg:
            direction = "LEFT"
            is_deviated = True
        elif delta_p < self.pitch_down_thresh_deg:
            direction = "DOWN"
            is_deviated = True
        elif delta_p > self.pitch_up_thresh_deg:
            direction = "UP"
            is_deviated = True

        away_duration = 0.0
        distraction_alert = False
        is_glance = False
        state = "FORWARD"

        if is_deviated:
            self.recovery_start_time = None
            self.last_direction = direction
            if not self.is_looking_away:
                self.is_looking_away = True
                self.away_start_time = timestamp

            away_duration = timestamp - self.away_start_time

            if away_duration < self.glance_max_sec:
                # Brief check: normal mirror/scanning glance
                state = "NATURAL_GLANCE"
                is_glance = True
            elif away_duration < self.distraction_sec:
                # Transitioning into distraction
                state = "NATURAL_GLANCE"
                is_glance = True
            else:
                # Sustained past distraction threshold (>= 1.8s)
                state = "DISTRACTED"
                distraction_alert = True
        else:
            if self.is_looking_away and self.recovery_grace_sec > 0.0:
                if self.recovery_start_time is None:
                    self.recovery_start_time = timestamp
                if (timestamp - self.recovery_start_time) < self.recovery_grace_sec:
                    away_duration = max(0.0, self.recovery_start_time - self.away_start_time)
                    direction = self.last_direction
                    if away_duration < self.distraction_sec:
                        state = "NATURAL_GLANCE"
                        is_glance = True
                    else:
                        state = "DISTRACTED"
                        distraction_alert = True
                else:
                    self._clear_active_distraction()
                    state = "FORWARD"
            else:
                # Head has returned to forward posture
                self._clear_active_distraction()
                state = "FORWARD"

        return HeadPoseResult(
            pitch=round(pitch, 1),
            yaw=round(yaw, 1),
            roll=round(roll, 1),
            delta_pitch=round(delta_p, 1),
            delta_yaw=round(delta_y, 1),
            delta_roll=round(delta_r, 1),
            direction=direction,
            state=state,
            distraction_duration=round(away_duration, 2),
            distraction_alert=distraction_alert,
            is_glance=is_glance,
            rvec=rvec,
            tvec=tvec
        )

    def draw_pose_axis(
        self,
        frame: np.ndarray,
        pose_res: HeadPoseResult,
        mesh_result: FaceLandmarksResult,
        axis_length: float = 60.0
    ) -> np.ndarray:
        """Draws 3D orientation axes (XYZ: RGB) projecting from driver's nose."""
        if pose_res.rvec is None or pose_res.tvec is None or mesh_result.landmarks_px is None:
            return frame

        canvas = frame.copy()
        h, w, _ = frame.shape
        focal_length = w
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # 3D axis points extending from origin
        axis_3d = np.array([
            [0.0, 0.0, 0.0],
            [axis_length, 0.0, 0.0],     # X axis (Right - Red)
            [0.0, -axis_length, 0.0],    # Y axis (Up - Green)
            [0.0, 0.0, -axis_length]     # Z axis (Forward/Out - Blue)
        ], dtype=np.float64)

        proj_2d, _ = cv2.projectPoints(axis_3d, pose_res.rvec, pose_res.tvec, camera_matrix, dist_coeffs)
        p0 = tuple(proj_2d[0].ravel().astype(int))
        px = tuple(proj_2d[1].ravel().astype(int))
        py = tuple(proj_2d[2].ravel().astype(int))
        pz = tuple(proj_2d[3].ravel().astype(int))

        # Draw 3D axis lines: X=Red, Y=Green, Z=Blue
        cv2.line(canvas, p0, px, (0, 0, 255), 2)  # X: Red
        cv2.line(canvas, p0, py, (0, 255, 0), 2)  # Y: Green
        cv2.line(canvas, p0, pz, (255, 0, 0), 2)  # Z: Blue
        return canvas

    def reset(self) -> None:
        """Reset internal state."""
        self._clear_active_distraction()
        self.last_timestamp = None


if __name__ == "__main__":
    print("[TEST] Running HeadPoseTracker standalone verification...")
    tracker = HeadPoseTracker(yaw_thresh_deg=26.0, glance_max_sec=1.5, distraction_sec=1.8)

    # Synthetic frontal face landmarks
    def make_face_pose(yaw_offset_px: int = 0, pitch_offset_px: int = 0):
        px = np.zeros((478, 2), dtype=np.int32)
        cx, cy = 320, 240
        px[1] = [cx + yaw_offset_px, cy - 20 + pitch_offset_px]   # Nose
        px[199] = [cx, cy + 90]                                  # Chin
        px[33] = [cx - 60, cy - 40]                              # Left eye outer
        px[263] = [cx + 60, cy - 40]                             # Right eye outer
        px[61] = [cx - 40, cy + 50]                              # Left mouth
        px[291] = [cx + 40, cy + 50]                             # Right mouth
        return px

    res_fwd = FaceLandmarksResult(True, None, make_face_pose(0, 0), None, {})
    # In practice, neutral pose is calibrated from the forward-facing driver
    r_initial = tracker.update(res_fwd, (0.0, 0.0, 0.0), 640, 480, 0.0)
    calibrated_neutral = (r_initial.pitch, r_initial.yaw, r_initial.roll)
    print(f"[TEST] Calibrated neutral baseline: P={calibrated_neutral[0]}, Y={calibrated_neutral[1]}, R={calibrated_neutral[2]}")

    # Shift nose right (+70px) to simulate looking away
    res_turned = FaceLandmarksResult(True, None, make_face_pose(70, 0), None, {})

    t0 = 100.0
    # 1. Forward facing test (should have delta ~ 0 and state FORWARD)
    r_fwd = tracker.update(res_fwd, calibrated_neutral, 640, 480, t0)
    print(f"[TEST] Forward facing: Delta(P/Y)={r_fwd.delta_pitch}/{r_fwd.delta_yaw}, State={r_fwd.state} - OK")
    assert r_fwd.state == "FORWARD" and not r_fwd.distraction_alert

    # 2. Natural glance test (1.0s mirror check)
    tracker.update(res_turned, calibrated_neutral, 640, 480, t0 + 0.5)
    r_glance = tracker.update(res_turned, calibrated_neutral, 640, 480, t0 + 1.0)
    print(f"[TEST] Quick mirror check (1.0s): State={r_glance.state}, Direction={r_glance.direction}, Alert={r_glance.distraction_alert} - OK")
    assert r_glance.is_glance and not r_glance.distraction_alert

    # 3. Sustained distraction test (2.5s head turn >= 1.8s)
    r_dist = tracker.update(res_turned, calibrated_neutral, 640, 480, t0 + 2.6)
    print(f"[TEST] Sustained head turn (2.6s): State={r_dist.state}, Alert={r_dist.distraction_alert} - OK")
    assert r_dist.distraction_alert and r_dist.state == "DISTRACTED"

    # 4. Return to forward
    r_back = tracker.update(res_fwd, calibrated_neutral, 640, 480, t0 + 3.0)
    assert r_back.state == "FORWARD" and not r_back.distraction_alert
    print("[TEST] HeadPoseTracker tests passed successfully!")
