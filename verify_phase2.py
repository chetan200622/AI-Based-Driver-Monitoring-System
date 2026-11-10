"""
verify_phase2.py
Integrated Live Visual Verification Script for Phase 2: Behavior Monitoring.
Runs all 5 Phase 2 behavioral perception engines in real time:
  1. Eye Closure & Blink Duration Tracker (modules/eye_tracker.py)
  2. Rolling 60s Timestamp-Based PERCLOS (modules/perclos.py)
  3. Mouth Aspect Ratio & Yawn Envelope Filter (modules/mouth_tracker.py)
  4. 3D Head Pose & Natural Glance Filter (modules/head_pose.py)
  5. Iris Gaze Downward Distraction Tracker (modules/iris_tracker.py)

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

from core.capture import VideoCaptureThread
from modules.face_mesh import FaceMeshDetector
from core.calibrator import StartupCalibrator
from modules.eye_tracker import EyeTracker
from modules.perclos import PERCLOSCalculator
from modules.mouth_tracker import MouthTracker
from modules.head_pose import HeadPoseTracker
from modules.iris_tracker import IrisGazeTracker


def load_config(config_path: str = "config/settings.yaml") -> dict:
    """Loads configuration settings from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_phase2_hud(
    frame: np.ndarray,
    status_msg: str,
    progress: float,
    is_calibrated: bool,
    eye_res,
    perclos_res,
    mouth_res,
    pose_res,
    iris_res,
    fps: float
) -> np.ndarray:
    """Renders comprehensive Phase 2 telemetry and multi-hazard alert HUD."""
    h, w, _ = frame.shape
    canvas = frame.copy()

    # Determine highest priority active alert for top banner
    banner_color = (25, 25, 25)
    alert_text = status_msg
    text_color = (0, 255, 0) if is_calibrated else (0, 220, 255)

    if is_calibrated:
        if eye_res.microsleep_alert:
            banner_color = (0, 0, 180)   # Red
            alert_text = f"CRITICAL: MICRO-SLEEP DETECTED! ({eye_res.closure_duration:.1f}s)"
            text_color = (255, 255, 255)
        elif pose_res.distraction_alert:
            banner_color = (0, 0, 180)   # Red
            alert_text = f"CRITICAL: HEAD DISTRACTION ({pose_res.direction} {pose_res.distraction_duration:.1f}s)"
            text_color = (255, 255, 255)
        elif iris_res.gaze_alert:
            banner_color = (0, 140, 255) # Amber
            alert_text = f"WARNING: DOWNWARD GAZE DISTRACTION ({iris_res.gaze_duration:.1f}s)"
            text_color = (255, 255, 255)
        elif mouth_res.yawn_alert:
            banner_color = (180, 0, 180) # Magenta
            alert_text = f"WARNING: YAWN DETECTED (Mouth Open {mouth_res.current_open_duration:.1f}s)"
            text_color = (255, 255, 255)
        elif perclos_res.fatigue_alert:
            banner_color = (0, 140, 255) # Amber
            alert_text = f"WARNING: HIGH CUMULATIVE FATIGUE (PERCLOS {perclos_res.perclos_percent}%)"
            text_color = (255, 255, 255)
        elif eye_res.prolonged_blink_alert:
            banner_color = (0, 100, 160) # Ochre
            alert_text = f"ADVISORY: PROLONGED BLINK ({eye_res.last_blink_duration:.2f}s)"
            text_color = (255, 255, 255)
        elif pose_res.is_glance:
            alert_text = f"STATUS: Mirror / Glance Check ({pose_res.direction})"
            text_color = (0, 220, 255)
        else:
            alert_text = "STATUS: DRIVER ALERT & ATTENTIVE"
            text_color = (0, 255, 0)

    # Top banner background
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), banner_color, -1)
    # Bottom telemetry panel background
    cv2.rectangle(overlay, (0, h - 100), (w, h), (15, 15, 15), -1)
    canvas = cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0)

    # Header
    cv2.putText(canvas, "AI DMS - PHASE 2: BEHAVIOR MONITORING", (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (w - 140, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    # Active Alert Message
    cv2.putText(canvas, alert_text, (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, text_color, 2)

    # Calibration Progress Bar
    if not is_calibrated and progress < 1.0:
        bar_x, bar_y, bar_w, bar_h = 20, 72, 380, 6
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 255), -1)

    # Bottom Telemetry Panel (3 Columns)
    if is_calibrated:
        # Col 1: Eyes & Fatigue
        c1_line1 = f"EAR: {eye_res.ear_combined:.3f} [{eye_res.state}]"
        c1_line2 = f"Blinks: {eye_res.blink_count} ({eye_res.blinks_per_minute:.0f}/min)"
        c1_line3 = f"PERCLOS: {perclos_res.perclos_percent:.1f}%"
        cv2.putText(canvas, c1_line1, (20, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(canvas, c1_line2, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        perclos_col = (0, 100, 255) if perclos_res.fatigue_alert else (0, 255, 0)
        cv2.putText(canvas, c1_line3, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, perclos_col, 1)

        # Col 2: Mouth & Yawning
        c2_x = int(w * 0.36)
        c2_line1 = f"MAR: {mouth_res.mar:.3f} [{mouth_res.state}]"
        c2_line2 = f"Yawns: {mouth_res.yawn_count} (Last: {mouth_res.last_yawn_duration:.1f}s)"
        c2_line3 = f"Speech Rejection: {'Active' if mouth_res.is_speech_movement else 'None'}"
        cv2.putText(canvas, c2_line1, (c2_x, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(canvas, c2_line2, (c2_x, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        cv2.putText(canvas, c2_line3, (c2_x, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1)

        # Col 3: Pose & Gaze
        c3_x = int(w * 0.70)
        c3_line1 = f"Pose(P/Y): {pose_res.delta_pitch:+.0f}/{pose_res.delta_yaw:+.0f} [{pose_res.direction}]"
        c3_line2 = f"Head State: {pose_res.state}"
        c3_line3 = f"Iris Gaze: {iris_res.direction} [{iris_res.state}]"
        cv2.putText(canvas, c3_line1, (c3_x, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        pose_col = (0, 0, 255) if pose_res.distraction_alert else ((0, 220, 255) if pose_res.is_glance else (0, 255, 0))
        cv2.putText(canvas, c3_line2, (c3_x, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, pose_col, 1)
        iris_col = (0, 140, 255) if iris_res.gaze_alert else (0, 255, 0)
        cv2.putText(canvas, c3_line3, (c3_x, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, iris_col, 1)

    return canvas


def main():
    print("=" * 65)
    print("  AI Driver Monitoring System - Phase 2 Live Verification")
    print("=" * 65)

    config = load_config()
    cam_cfg = config.get("system", {})
    calib_cfg = config.get("calibration", {})
    thresh_cfg = config.get("thresholds", {})

    cam_id = cam_cfg.get("camera_id", 0)
    width = cam_cfg.get("frame_width", 1280)
    height = cam_cfg.get("frame_height", 720)
    fps_target = cam_cfg.get("target_fps", 30)

    print(f"[INIT] Starting camera {cam_id} ({width}x{height} @ {fps_target} FPS)...")
    try:
        reader = VideoCaptureThread(camera_id=cam_id, width=width, height=height, target_fps=fps_target).start()
    except Exception as e:
        print(f"[ERROR] Failed to start camera: {e}")
        return

    print("[INIT] Loading MediaPipe FaceLandmarker...")
    detector = FaceMeshDetector()

    print("[INIT] Initializing 8-second Startup Calibrator...")
    calibrator = StartupCalibrator(
        duration_seconds=calib_cfg.get("duration_seconds", 8.0),
        ear_factor=calib_cfg.get("ear_factor", 0.72),
        mar_factor=calib_cfg.get("mar_factor", 1.95)
    )
    calibrator.start()

    print("[INIT] Initializing Behavioral Perception Engines...")
    eye_tracker = EyeTracker(
        microsleep_duration_sec=thresh_cfg.get("microsleep_duration_sec", 1.80),
        blink_normal_max_sec=thresh_cfg.get("blink_normal_max_sec", 0.40),
        blink_prolonged_max_sec=thresh_cfg.get("blink_prolonged_max_sec", 1.50)
    )

    perclos_calc = PERCLOSCalculator(
        window_seconds=thresh_cfg.get("perclos_window_sec", 60.0),
        fatigue_threshold_percent=thresh_cfg.get("perclos_fatigue_threshold", 15.0),
        min_primed_seconds=15.0
    )

    mouth_tracker = MouthTracker(
        yawn_sustain_sec=thresh_cfg.get("yawn_sustain_duration_sec", 2.50),
        yawn_attack_max_sec=thresh_cfg.get("yawn_attack_max_sec", 1.00),
        speech_max_sec=thresh_cfg.get("glance_max_sec", 1.50)
    )

    head_pose_tracker = HeadPoseTracker(
        yaw_thresh_deg=thresh_cfg.get("head_yaw_deg", 26.0),
        pitch_down_thresh_deg=thresh_cfg.get("head_pitch_down_deg", -20.0),
        glance_max_sec=thresh_cfg.get("glance_max_sec", 1.50),
        distraction_sec=thresh_cfg.get("head_distraction_sec", 1.80)
    )

    iris_tracker = IrisGazeTracker(
        downward_drop_thresh=thresh_cfg.get("iris_downward_ratio_drop", 0.22),
        gaze_duration_sec=thresh_cfg.get("iris_gaze_sec", 1.50)
    )

    print("\n>>> System running. Press 'q' in the video window to quit. <<<\n")

    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame, timestamp = reader.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            now = time.monotonic()
            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_time = now

            h_f, w_f, _ = frame.shape
            mesh_res = detector.process_frame(frame)

            # Draw facial landmarks on feed
            if mesh_res.detected:
                frame = detector.draw_landmarks(frame, mesh_res)

            # 1. Calibration phase
            is_calibrated = calibrator.is_calibrated
            if not is_calibrated:
                done, status_msg = calibrator.update(mesh_res, w_f, h_f)
                progress = calibrator.get_progress()

                # Blank dummy results during calibration
                eye_res = eye_tracker.update(mesh_res, 0.20, timestamp)
                perclos_res = perclos_calc.update(eye_res.state, timestamp)
                mouth_res = mouth_tracker.update(mesh_res, 0.65, timestamp)
                pose_res = head_pose_tracker.update(mesh_res, (0.0, 0.0, 0.0), w_f, h_f, timestamp)
                iris_res = iris_tracker.update(mesh_res, 0.50, 0.0, 0.0, timestamp)
            else:
                progress = 1.0
                status_msg = "SYSTEM ARMED & ACTIVE"
                baselines = calibrator.baselines

                neutral_pose = (baselines.neutral_pitch, baselines.neutral_yaw, baselines.neutral_roll)

                # 2. Run all behavioral engines
                eye_res = eye_tracker.update(mesh_res, baselines.ear_threshold, timestamp)
                perclos_res = perclos_calc.update(eye_res.state, timestamp)
                mouth_res = mouth_tracker.update(mesh_res, baselines.mar_threshold, timestamp)
                pose_res = head_pose_tracker.update(mesh_res, neutral_pose, w_f, h_f, timestamp)
                iris_res = iris_tracker.update(
                    mesh_res,
                    baselines.iris_v_baseline,
                    pose_res.delta_yaw,
                    pose_res.delta_pitch,
                    timestamp
                )

                # Draw 3D nose orientation axes
                frame = head_pose_tracker.draw_pose_axis(frame, pose_res, mesh_res)

            # Render comprehensive HUD
            display_frame = draw_phase2_hud(
                frame=frame,
                status_msg=status_msg,
                progress=progress,
                is_calibrated=is_calibrated,
                eye_res=eye_res,
                perclos_res=perclos_res,
                mouth_res=mouth_res,
                pose_res=pose_res,
                iris_res=iris_res,
                fps=fps
            )

            cv2.imshow("DMS - Phase 2 Live Verification", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] User requested exit.")
                break

    finally:
        print("[CLEANUP] Stopping capture and releasing resources...")
        reader.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("[CLEANUP] Done.")


if __name__ == "__main__":
    main()
