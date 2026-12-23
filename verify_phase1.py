"""
verify_phase1.py
Interactive live verification script for Phase 1: Facial Foundation.
Tests:
  1. Threaded Video Capture (core/capture.py)
  2. MediaPipe FaceLandmarker with Iris Refinement (modules/face_mesh.py)
  3. 8-Second Startup Auto-Calibration & Baseline Calculation (core/calibrator.py)

Press 'q' in the video window to exit.
"""

import os
import sys
import time
import yaml
import cv2
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.capture import VideoCaptureThread, is_new_frame
from core.preprocessor import ConditionalCLAHEPreprocessor
from modules.face_mesh import FaceMeshDetector
from core.calibrator import StartupCalibrator, calculate_ear, calculate_mar, estimate_head_pose, calculate_iris_ratio, LEFT_EYE_EAR_INDICES, RIGHT_EYE_EAR_INDICES, MOUTH_MAR_INDICES


def load_config(config_path: str = "config/settings.yaml") -> dict:
    """Loads configuration settings from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_hud(
    frame: np.ndarray,
    status_msg: str,
    progress: float,
    ear: float,
    mar: float,
    pose: tuple,
    iris: float,
    baselines=None,
    fps: float = 0.0
) -> np.ndarray:
    """Draws real-time Phase 1 telemetry HUD on the frame."""
    h, w, _ = frame.shape
    overlay = frame.copy()

    # Top banner background
    cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 20), -1)
    # Bottom banner background
    cv2.rectangle(overlay, (0, h - 70), (w, h), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

    # Title & FPS
    cv2.putText(frame, "AI DRIVER MONITORING SYSTEM (DMS) - PHASE 1 VERIFICATION", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    # Status / Calibration message
    status_color = (0, 255, 0) if "Armed" in status_msg else (0, 200, 255)
    cv2.putText(frame, f"STATUS: {status_msg}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2)

    # Progress bar during calibration
    if progress < 1.0:
        bar_x, bar_y, bar_w, bar_h = 20, 75, 400, 8
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        fill_w = int(bar_w * progress)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 255), -1)

    # Real-time metrics in bottom banner
    pitch, yaw, roll = pose
    telemetry_line1 = f"EAR: {ear:.3f}   MAR: {mar:.3f}   Iris-V: {iris:.3f}   Pose(P/Y/R): {pitch:+.1f}/{yaw:+.1f}/{roll:+.1f}"
    cv2.putText(frame, telemetry_line1, (20, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if baselines:
        baseline_line = (
            f"BASELINE -> EAR Base: {baselines.ear_baseline:.3f} (Thresh: {baselines.ear_threshold:.3f}) | "
            f"MAR Base: {baselines.mar_baseline:.3f} (Thresh: {baselines.mar_threshold:.3f}) | "
            f"Neutral Pose: ({baselines.neutral_pitch:+.1f}, {baselines.neutral_yaw:+.1f})"
        )
        cv2.putText(frame, baseline_line, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1)
    else:
        cv2.putText(frame, "Relaxed face, neutral lips & open eyes, look straight forward...",
                    (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)

    return frame


def main():
    print("=" * 65)
    print("  AI Driver Monitoring System - Phase 1 Live Verification")
    print("=" * 65)

    config = load_config()
    cam_cfg = config.get("system", {})
    prep_cfg = config.get("preprocessing", {})
    calib_cfg = config.get("calibration", {})

    cam_id = cam_cfg.get("camera_id", 0)
    width = cam_cfg.get("frame_width", 1280)
    height = cam_cfg.get("frame_height", 720)
    fps_target = cam_cfg.get("target_fps", 30)

    calib_duration = calib_cfg.get("duration_seconds", 8.0)
    target_clean_frames = calib_cfg.get("target_clean_frames", 180)
    ear_factor = calib_cfg.get("ear_factor", 0.72)
    mar_factor = calib_cfg.get("mar_factor", 1.95)
    outlier_ear_drop_percent = calib_cfg.get("outlier_ear_drop_percent", 25.0)
    outlier_mar_rise_percent = calib_cfg.get("outlier_mar_rise_percent", 40.0)
    outlier_pose_dev_deg = calib_cfg.get("outlier_pose_dev_deg", 10.0)
    min_mar_threshold = calib_cfg.get("min_mar_threshold", 0.35)

    print(f"[INIT] Opening camera {cam_id} ({width}x{height} @ {fps_target} FPS)...")
    try:
        reader = VideoCaptureThread(camera_id=cam_id, width=width, height=height, target_fps=fps_target).start()
    except Exception as e:
        print(f"[ERROR] Failed to start camera: {e}")
        return

    print("[INIT] Loading MediaPipe FaceLandmarker...")
    detector = FaceMeshDetector()

    tile_grid = tuple(prep_cfg.get("clahe_tile_grid_size", [8, 8]))
    preprocessor = ConditionalCLAHEPreprocessor(
        enabled=prep_cfg.get("enabled", False),
        low_light_threshold=prep_cfg.get("low_light_threshold", 75.0),
        normal_light_threshold=prep_cfg.get("normal_light_threshold", 95.0),
        dark_frame_threshold=prep_cfg.get("dark_frame_threshold", 10.0),
        clahe_clip_limit=prep_cfg.get("clahe_clip_limit", 2.0),
        clahe_tile_grid_size=tile_grid,
        brightness_smoothing_alpha=prep_cfg.get("brightness_smoothing_alpha", 0.25),
    )

    print(f"[INIT] Configuring {calib_duration}s startup auto-calibrator...")
    calibrator = StartupCalibrator(
        duration_seconds=calib_duration,
        max_duration_seconds=calib_cfg.get("max_duration_seconds", 20.0),
        target_clean_frames=target_clean_frames,
        ear_factor=ear_factor,
        mar_factor=mar_factor,
        outlier_ear_drop_percent=outlier_ear_drop_percent,
        outlier_mar_rise_percent=outlier_mar_rise_percent,
        outlier_pose_dev_deg=outlier_pose_dev_deg,
        min_mar_threshold=min_mar_threshold,
        min_valid_ear_baseline=calib_cfg.get("min_valid_ear_baseline", 0.12),
        max_valid_ear_baseline=calib_cfg.get("max_valid_ear_baseline", 0.65),
        min_valid_mar_baseline=calib_cfg.get("min_valid_mar_baseline", 0.0),
        max_valid_mar_baseline=calib_cfg.get("max_valid_mar_baseline", 0.60),
    )
    calibrator.start()

    print("\n>>> System running. Press 'q' in the video window to quit. <<<\n")

    prev_timestamp = None
    last_timestamp = None
    fps = 0.0

    try:
        while True:
            ok, frame, timestamp = reader.read()
            if not ok or frame is None or not is_new_frame(timestamp, last_timestamp):
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n[INFO] User requested exit.")
                    break
                time.sleep(0.005)
                continue

            last_timestamp = timestamp

            # Calculate FPS from unique capture timestamps
            if prev_timestamp is not None:
                dt = timestamp - prev_timestamp
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_timestamp = timestamp

            h_f, w_f, _ = frame.shape

            # Run conditional low-light preprocessing for inference only (keep original frame for display)
            prep_res = preprocessor.process(frame, timestamp=timestamp)
            infer_frame = prep_res.frame if (prep_res.is_valid and prep_res.frame is not None) else frame
            mesh_res = detector.process_frame(infer_frame)

            ear_val = 0.0
            mar_val = 0.0
            iris_val = 0.5
            pose_val = (0.0, 0.0, 0.0)

            if mesh_res.detected and mesh_res.landmarks_px is not None:
                px = mesh_res.landmarks_px
                ear_l = calculate_ear(px, LEFT_EYE_EAR_INDICES)
                ear_r = calculate_ear(px, RIGHT_EYE_EAR_INDICES)
                ear_val = (ear_l + ear_r) / 2.0
                mar_val = calculate_mar(px, MOUTH_MAR_INDICES)
                iris_val = calculate_iris_ratio(px)
                pose_val = estimate_head_pose(px, w_f, h_f)

                # Draw landmarks on frame
                frame = detector.draw_landmarks(frame, mesh_res)

            # Update Calibrator using unique capture timestamp
            done, status_msg = calibrator.update(mesh_res, w_f, h_f, timestamp=timestamp)
            progress = calibrator.get_progress()

            # Allow manual retry on calibration failure
            if calibrator.failed:
                status_msg = f"{status_msg} [R: Retry]"

            # Render HUD
            display_frame = draw_hud(
                frame=frame,
                status_msg=status_msg,
                progress=progress,
                ear=ear_val,
                mar=mar_val,
                pose=pose_val,
                iris=iris_val,
                baselines=calibrator.baselines,
                fps=fps
            )

            cv2.imshow("DMS - Phase 1 Live Verification", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] User requested exit.")
                break
            elif key in (ord('r'), ord('R')):
                print("\n[RECALIBRATE] Restarting Phase 1 calibration...")
                calibrator.start(timestamp=timestamp)

    finally:
        print("[CLEANUP] Stopping camera and closing detector...")
        reader.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("[CLEANUP] Done.")


if __name__ == "__main__":
    main()

