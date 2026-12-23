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
from typing import Optional
import yaml
import cv2
import numpy as np

# Ensure root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.capture import VideoCaptureThread, is_new_frame
from core.preprocessor import ConditionalCLAHEPreprocessor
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


class AlertHoldTimer:
    """
    Timestamp-based HUD advisory hold timer.
    Keeps a single-frame behavioural event visible for hold_sec without
    altering event counting or incident logging semantics.
    """

    def __init__(self, hold_sec: float = 1.50):
        self.hold_sec = max(0.0, hold_sec)
        self.active_until = None
        self.last_timestamp = None

    def update(self, triggered: bool, timestamp: float, clear: bool = False) -> bool:
        if clear or (self.last_timestamp is not None and timestamp < self.last_timestamp):
            self.reset()
            self.last_timestamp = timestamp
            return False

        self.last_timestamp = timestamp
        if triggered and self.hold_sec > 0.0:
            self.active_until = timestamp + self.hold_sec
            return True
        if self.active_until is not None and timestamp < self.active_until:
            return True
        self.active_until = None
        return False

    def reset(self) -> None:
        self.active_until = None
        self.last_timestamp = None


def build_hud_status_lines(
    is_calibrated: bool,
    status_msg: str,
    eye_res,
    perclos_res,
    mouth_res,
    pose_res,
    iris_res,
    prolonged_blink_held: bool = False
) -> tuple:
    """
    Computes independent HUD banner fields separating:
      1. Current behavioural observations & active warnings
      2. Cumulative / historical PERCLOS fatigue status
      3. Tracking availability
    Returns (banner_color, primary_text, primary_color, secondary_text, secondary_color).
    """
    banner_color = (25, 25, 25)
    alert_text = status_msg
    secondary_text = ""
    text_color = (0, 255, 0) if is_calibrated else (0, 220, 255)
    secondary_color = (0, 200, 255)

    if not (is_calibrated and all(r is not None for r in (eye_res, perclos_res, mouth_res, pose_res, iris_res))):
        return banner_color, alert_text, text_color, secondary_text, secondary_color

    all_not_visible = (
        eye_res.state == "NOT_VISIBLE"
        and pose_res.state == "NOT_VISIBLE"
        and mouth_res.state == "NOT_VISIBLE"
    )
    any_not_visible = (
        eye_res.state == "NOT_VISIBLE"
        or pose_res.state == "NOT_VISIBLE"
        or mouth_res.state == "NOT_VISIBLE"
    )
    prolonged_active = bool(eye_res.prolonged_blink_alert or prolonged_blink_held)
    secondary_items = []
    primary_key = None

    if all_not_visible:
        primary_key = "tracking_lost"
        banner_color = (0, 90, 200)  # Orange-red warning: never claim safe/no warning
        alert_text = "WARNING: MONITORING UNAVAILABLE / TRACKING LOST"
        text_color = (255, 255, 255)
    elif eye_res.microsleep_alert:
        primary_key = "microsleep"
        banner_color = (0, 0, 180)
        alert_text = f"CRITICAL: POSSIBLE MICRO-SLEEP ({eye_res.closure_duration:.1f}s)"
        text_color = (255, 255, 255)
    elif pose_res.distraction_alert:
        primary_key = "head_deviation"
        banner_color = (0, 0, 180)
        alert_text = f"CRITICAL: SUSTAINED HEAD DEVIATION ({pose_res.direction} {pose_res.distraction_duration:.1f}s)"
        text_color = (255, 255, 255)
    elif iris_res.gaze_alert:
        primary_key = "gaze"
        banner_color = (0, 140, 255)
        alert_text = f"WARNING: POSSIBLE VISUAL DISTRACTION ({iris_res.gaze_duration:.1f}s)"
        text_color = (255, 255, 255)
    elif mouth_res.yawn_alert:
        primary_key = "yawn"
        banner_color = (180, 0, 180)
        alert_text = f"WARNING: YAWN DETECTED (Mouth Open {mouth_res.current_open_duration:.1f}s)"
        text_color = (255, 255, 255)
    elif prolonged_active:
        primary_key = "prolonged_blink"
        banner_color = (0, 100, 160)
        alert_text = f"ADVISORY: PROLONGED EYE CLOSURE ({eye_res.last_blink_duration:.2f}s)"
        text_color = (255, 255, 255)
    elif any_not_visible:
        primary_key = "partial_loss"
        banner_color = (45, 45, 45)
        alert_text = "STATUS: PARTIAL TRACKING LOSS"
        text_color = (0, 220, 255)
    elif pose_res.is_glance:
        primary_key = "glance"
        alert_text = f"STATUS: Mirror / Glance Check ({pose_res.direction})"
        text_color = (0, 220, 255)
    elif perclos_res.fatigue_alert:
        # Scenario A: current observations normal, fatigue indicators elevated
        primary_key = "current_normal_elevated_fatigue"
        banner_color = (0, 110, 200)  # Amber — never show unconditional SAFE/NO WARNING
        eye_lbl = "Eyes open" if eye_res.state == "OPEN" else f"Eyes {eye_res.state.lower()}"
        head_lbl = "Head forward" if pose_res.state == "FORWARD" else f"Head {pose_res.direction.lower()}"
        alert_text = f"CURRENT: {eye_lbl} | {head_lbl}"
        text_color = (255, 255, 255)
    else:
        primary_key = "normal"
        alert_text = "STATUS: NO DETECTED BEHAVIOURAL WARNING"
        text_color = (0, 255, 0)

    # Independent concurrent behavioural warnings & tracking loss
    if not all_not_visible:
        if pose_res.distraction_alert and primary_key != "head_deviation":
            secondary_items.append(f"HEAD DEVIATION ({pose_res.direction})")
        if iris_res.gaze_alert and primary_key != "gaze":
            secondary_items.append("ESTIMATED DOWNWARD GAZE")
        if mouth_res.yawn_alert and primary_key != "yawn":
            secondary_items.append("YAWN")
        if prolonged_active and primary_key != "prolonged_blink":
            secondary_items.append("PROLONGED EYE CLOSURE")

    # Independent cumulative / historical PERCLOS fatigue indicator
    if perclos_res.fatigue_alert:
        if all_not_visible:
            secondary_items.append(f"ELEVATED FATIGUE INDICATORS: PERCLOS {perclos_res.perclos_percent:.1f}% (PAUSED)")
        elif eye_res.state == "NOT_VISIBLE":
            secondary_items.append(f"ELEVATED FATIGUE INDICATORS: PERCLOS {perclos_res.perclos_percent:.1f}% (PAUSED)")
        else:
            secondary_items.append(f"ELEVATED FATIGUE INDICATORS: PERCLOS {perclos_res.perclos_percent:.1f}%")

    if not all_not_visible and any_not_visible and primary_key != "partial_loss":
        secondary_items.append("PARTIAL TRACKING LOSS")

    if secondary_items:
        secondary_text = " | ".join(secondary_items)

    return banner_color, alert_text, text_color, secondary_text, secondary_color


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
    fps: float,
    prolonged_blink_held: bool = False,
    iris_gaze_reason: str = ""
) -> np.ndarray:
    """Renders comprehensive Phase 2 telemetry and independent tracking/warning HUD."""
    h, w, _ = frame.shape
    canvas = frame.copy()

    banner_color, alert_text, text_color, secondary_text, secondary_color = build_hud_status_lines(
        is_calibrated=is_calibrated,
        status_msg=status_msg,
        eye_res=eye_res,
        perclos_res=perclos_res,
        mouth_res=mouth_res,
        pose_res=pose_res,
        iris_res=iris_res,
        prolonged_blink_held=prolonged_blink_held,
    )

    # Top banner background
    banner_h = 98 if secondary_text else 85
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), banner_color, -1)
    # Bottom telemetry panel background
    cv2.rectangle(overlay, (0, h - 100), (w, h), (15, 15, 15), -1)
    canvas = cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0)

    # Header
    cv2.putText(canvas, "AI DMS - PHASE 2: BEHAVIOR MONITORING", (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (w - 140, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    # Active Alert Message
    cv2.putText(canvas, alert_text, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, text_color, 2)

    # Independent Secondary Warnings / Historical PERCLOS Line
    if secondary_text:
        cv2.putText(canvas, secondary_text, (20, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, secondary_color, 1)

    # Calibration Progress Bar
    if not is_calibrated and progress < 1.0:
        bar_x, bar_y, bar_w, bar_h = 20, 72, 380, 6
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 255), -1)

    # Bottom Telemetry Panel (3 Columns)
    if is_calibrated and all(r is not None for r in (eye_res, perclos_res, mouth_res, pose_res, iris_res)):
        # Col 1: Eyes & Fatigue
        c1_line1 = f"EAR: {eye_res.ear_combined:.3f} [{eye_res.state}]"
        c1_line2 = f"Blinks: {eye_res.blink_count} ({eye_res.blinks_per_minute:.0f}/min)"
        if eye_res.state == "NOT_VISIBLE" and not perclos_res.is_window_primed:
            c1_line3 = "PERCLOS: UNAVAILABLE"
            perclos_col = (160, 160, 160)
        elif not perclos_res.is_window_primed:
            c1_line3 = f"PERCLOS: PRIMING ({perclos_res.valid_observation_sec:.0f}/15s)"
            perclos_col = (0, 220, 255)
        elif eye_res.state == "NOT_VISIBLE":
            c1_line3 = f"PERCLOS: {perclos_res.perclos_percent:.1f}% (PAUSED)"
            perclos_col = (160, 160, 160)
        else:
            c1_line3 = f"PERCLOS: {perclos_res.perclos_percent:.1f}%"
            perclos_col = (0, 100, 255) if perclos_res.fatigue_alert else (0, 255, 0)
        cv2.putText(canvas, c1_line1, (20, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(canvas, c1_line2, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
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
        if not iris_res.is_available or iris_res.state == "UNAVAILABLE":
            iris_state_label = "UNAVAILABLE"
            iris_col = (160, 160, 160)
        elif iris_gaze_reason == "HEAD_TURNED_SUPPRESSED":
            iris_state_label = "SUPPRESSED"
            iris_col = (0, 200, 255)
        elif iris_res.gaze_alert:
            iris_state_label = iris_res.state
            iris_col = (0, 140, 255)
        elif iris_res.state == "DOWNWARD_GAZE":
            iris_state_label = iris_res.state
            iris_col = (0, 220, 255)
        else:
            iris_state_label = iris_res.state
            iris_col = (0, 255, 0)
        c3_line3 = f"Iris Gaze: {iris_res.direction} [{iris_state_label}]"
        cv2.putText(canvas, c3_line1, (c3_x, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        if pose_res.state == "NOT_VISIBLE":
            pose_col = (160, 160, 160)
        elif pose_res.distraction_alert:
            pose_col = (0, 0, 255)
        elif pose_res.is_glance:
            pose_col = (0, 220, 255)
        else:
            pose_col = (0, 255, 0)
        cv2.putText(canvas, c3_line2, (c3_x, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, pose_col, 1)
        cv2.putText(canvas, c3_line3, (c3_x, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, iris_col, 1)

    return canvas


def reset_behavioral_trackers(
    eye_tracker: EyeTracker,
    perclos_calc: PERCLOSCalculator,
    mouth_tracker: MouthTracker,
    head_pose_tracker: HeadPoseTracker,
    iris_tracker: IrisGazeTracker
) -> None:
    """Clears all behavioural tracker histories and timers before arming."""
    eye_tracker.reset()
    perclos_calc.reset()
    mouth_tracker.reset()
    head_pose_tracker.reset()
    iris_tracker.reset()


def reset_transient_tracker_timers(
    eye_tracker: EyeTracker,
    mouth_tracker: MouthTracker,
    head_pose_tracker: HeadPoseTracker,
    iris_tracker: IrisGazeTracker
) -> None:
    """
    Resets transient event timers while preserving incident counts
    (blink_count, yawn_count) and historical rolling PERCLOS samples.
    Used during manual runtime recalibration.
    """
    eye_tracker._clear_active_closure()
    eye_tracker.last_timestamp = None
    mouth_tracker._clear_active_opening()
    mouth_tracker.last_timestamp = None
    head_pose_tracker._clear_active_distraction()
    head_pose_tracker.last_timestamp = None
    iris_tracker._reset_timer()
    iris_tracker.last_timestamp = None


def begin_manual_recalibration(
    calibrator: StartupCalibrator,
    eye_tracker: EyeTracker,
    mouth_tracker: MouthTracker,
    head_pose_tracker: HeadPoseTracker,
    iris_tracker: IrisGazeTracker,
    alert_hold: Optional[AlertHoldTimer] = None
):
    """
    Initiates manual runtime recalibration, returning the previous valid
    CalibrationBaselines (if any) so it can be restored deliberately on failure.
    Preserves incident counts and historical PERCLOS samples.
    """
    prev_baselines = calibrator.baselines if calibrator.is_calibrated else None
    reset_transient_tracker_timers(eye_tracker, mouth_tracker, head_pose_tracker, iris_tracker)
    if alert_hold is not None:
        alert_hold.reset()
    calibrator.start()
    return prev_baselines


def step_phase2_pipeline(
    calibrator: StartupCalibrator,
    mesh_res,
    img_w: int,
    img_h: int,
    timestamp: float,
    eye_tracker: EyeTracker,
    perclos_calc: PERCLOSCalculator,
    mouth_tracker: MouthTracker,
    head_pose_tracker: HeadPoseTracker,
    iris_tracker: IrisGazeTracker,
    preserve_history: bool = False
) -> tuple:
    """
    Runs one pipeline step while guaranteeing behavioural trackers never
    accumulate history or evaluate dummy thresholds during calibration.
    Initial calibration resets all trackers; manual recalibration
    (preserve_history=True) resets only transient timers and preserves
    incident counts and rolling PERCLOS history.
    """
    if not calibrator.is_calibrated:
        done, status_msg = calibrator.update(mesh_res, img_w, img_h, timestamp=timestamp)
        progress = calibrator.get_progress()

        if done and calibrator.baselines is not None:
            if preserve_history:
                reset_transient_tracker_timers(
                    eye_tracker, mouth_tracker, head_pose_tracker, iris_tracker
                )
            else:
                reset_behavioral_trackers(
                    eye_tracker, perclos_calc, mouth_tracker, head_pose_tracker, iris_tracker
                )
            return True, status_msg, progress, None, None, None, None, None

        return False, status_msg, progress, None, None, None, None, None

    baselines = calibrator.baselines
    neutral_pose = (baselines.neutral_pitch, baselines.neutral_yaw, baselines.neutral_roll)

    eye_res = eye_tracker.update(mesh_res, baselines.ear_threshold, timestamp)
    perclos_res = perclos_calc.update(eye_res.state, timestamp)
    mouth_res = mouth_tracker.update(mesh_res, baselines.mar_threshold, timestamp)
    pose_res = head_pose_tracker.update(mesh_res, neutral_pose, img_w, img_h, timestamp)
    iris_res = iris_tracker.update(
        mesh_res,
        baselines.iris_v_baseline,
        pose_res.delta_yaw,
        pose_res.delta_pitch,
        timestamp,
        baseline_valid=baselines.iris_baseline_valid
    )
    return True, "SYSTEM ARMED & ACTIVE", 1.0, eye_res, perclos_res, mouth_res, pose_res, iris_res


def main():
    print("=" * 65)
    print("  AI Driver Monitoring System - Phase 2 Live Verification")
    print("=" * 65)

    config = load_config()
    cam_cfg = config.get("system", {})
    prep_cfg = config.get("preprocessing", {})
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

    print("[INIT] Initializing 8-second Startup Calibrator...")
    calibrator = StartupCalibrator(
        duration_seconds=calib_cfg.get("duration_seconds", 8.0),
        max_duration_seconds=calib_cfg.get("max_duration_seconds", 20.0),
        target_clean_frames=calib_cfg.get("target_clean_frames", 180),
        ear_factor=calib_cfg.get("ear_factor", 0.72),
        mar_factor=calib_cfg.get("mar_factor", 1.95),
        outlier_ear_drop_percent=calib_cfg.get("outlier_ear_drop_percent", 25.0),
        outlier_mar_rise_percent=calib_cfg.get("outlier_mar_rise_percent", 40.0),
        outlier_pose_dev_deg=calib_cfg.get("outlier_pose_dev_deg", 10.0),
        min_mar_threshold=calib_cfg.get("min_mar_threshold", 0.35),
        min_valid_ear_baseline=calib_cfg.get("min_valid_ear_baseline", 0.12),
        max_valid_ear_baseline=calib_cfg.get("max_valid_ear_baseline", 0.65),
        min_valid_mar_baseline=calib_cfg.get("min_valid_mar_baseline", 0.0),
        max_valid_mar_baseline=calib_cfg.get("max_valid_mar_baseline", 0.60),
    )
    calibrator.start()

    print("[INIT] Initializing Behavioral Perception Engines...")
    max_frame_gap_sec = thresh_cfg.get("max_frame_gap_sec", 0.50)

    eye_tracker = EyeTracker(
        microsleep_duration_sec=thresh_cfg.get("microsleep_duration_sec", 1.80),
        blink_normal_max_sec=thresh_cfg.get("blink_normal_max_sec", 0.40),
        blink_prolonged_max_sec=thresh_cfg.get("blink_prolonged_max_sec", 1.50),
        recovery_grace_sec=thresh_cfg.get("eye_recovery_grace_sec", 0.10),
        max_frame_gap_sec=max_frame_gap_sec
    )

    perclos_calc = PERCLOSCalculator(
        window_seconds=thresh_cfg.get("perclos_window_sec", 60.0),
        fatigue_threshold_percent=thresh_cfg.get("perclos_fatigue_threshold", 15.0),
        min_primed_seconds=15.0,
        max_frame_gap_sec=max_frame_gap_sec
    )

    mouth_tracker = MouthTracker(
        yawn_sustain_sec=thresh_cfg.get("yawn_sustain_duration_sec", 2.50),
        yawn_attack_max_sec=thresh_cfg.get("yawn_attack_max_sec", 1.00),
        speech_max_sec=thresh_cfg.get("speech_max_sec", 1.50),
        recovery_grace_sec=thresh_cfg.get("mouth_recovery_grace_sec", 0.15),
        max_frame_gap_sec=max_frame_gap_sec
    )

    head_pose_tracker = HeadPoseTracker(
        yaw_thresh_deg=thresh_cfg.get("head_yaw_deg", 26.0),
        pitch_down_thresh_deg=thresh_cfg.get("head_pitch_down_deg", -20.0),
        pitch_up_thresh_deg=thresh_cfg.get("head_pitch_up_deg", 25.0),
        glance_max_sec=thresh_cfg.get("glance_max_sec", 1.50),
        distraction_sec=thresh_cfg.get("head_distraction_sec", 1.80),
        recovery_grace_sec=thresh_cfg.get("head_recovery_grace_sec", 0.15),
        max_frame_gap_sec=max_frame_gap_sec
    )

    iris_tracker = IrisGazeTracker(
        downward_drop_thresh=thresh_cfg.get("iris_downward_ratio_drop", 0.22),
        gaze_duration_sec=thresh_cfg.get("iris_gaze_sec", 1.50),
        blendshape_down_thresh=thresh_cfg.get("iris_blendshape_down_thresh", 0.45),
        max_frame_gap_sec=max_frame_gap_sec
    )

    prolonged_blink_hold = AlertHoldTimer(
        hold_sec=thresh_cfg.get("prolonged_blink_alert_hold_sec", 1.50)
    )

    print("\n>>> System running. Keys: 'R' recalibrate | 'K' restore prev baseline | 'Q' quit. <<<\n")
    reported_fps = reader.cap.get(cv2.CAP_PROP_FPS) if reader.cap is not None else 0.0
    print(f"[INFO] Camera requested FPS: {fps_target} | Camera reported FPS: {reported_fps:.1f}")
    iris_debug = "--iris-debug" in sys.argv
    perf_debug = "--perf-debug" in sys.argv
    last_iris_debug_ts = 0.0
    last_perf_debug_ts = 0.0
    session_start_ts = time.monotonic()
    unique_frames = 0
    valid_face_frames = 0
    recalibration_active = False
    recalibration_failed = False
    previous_baselines = None
    last_calib_error = ""

    prev_timestamp = None
    last_timestamp = None
    fps = 0.0

    try:
        while True:
            ok, frame, timestamp = reader.read()
            if not ok or frame is None or not is_new_frame(timestamp, last_timestamp):
                key_idle = cv2.waitKey(1) & 0xFF
                if key_idle == ord('q'):
                    print("\n[INFO] User requested exit.")
                    break
                time.sleep(0.005)
                continue

            last_timestamp = timestamp
            unique_frames += 1

            if prev_timestamp is not None:
                dt = timestamp - prev_timestamp
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_timestamp = timestamp

            h_f, w_f, _ = frame.shape
            # Conditional CLAHE on L-channel for facial inference only; original frame preserved for display
            t_prep0 = time.perf_counter()
            prep_res = preprocessor.process(frame, timestamp=timestamp)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            infer_frame = prep_res.frame if (prep_res.is_valid and prep_res.frame is not None) else frame

            t_mp0 = time.perf_counter()
            mesh_res = detector.process_frame(infer_frame)
            mp_ms = (time.perf_counter() - t_mp0) * 1000.0

            if mesh_res.detected:
                valid_face_frames += 1
                frame = detector.draw_landmarks(frame, mesh_res)

            if perf_debug and (timestamp - last_perf_debug_ts >= 2.0):
                last_perf_debug_ts = timestamp
                elapsed_s = max(1e-3, time.monotonic() - session_start_ts)
                cap_fps = reader.frame_count / elapsed_s
                proc_fps = unique_frames / elapsed_s
                valid_pct = (valid_face_frames / max(1, unique_frames)) * 100.0
                print(
                    f"[PERF] cap_fps={cap_fps:.1f} proc_fps={proc_fps:.1f} "
                    f"mp_ms={mp_ms:.1f} clahe={prep_res.enhanced} ({prep_res.reason}) "
                    f"prep_ms={prep_ms:.1f} valid_face={valid_pct:.1f}% "
                    f"calib_ok={calibrator.last_accepted_samples} calib_rej={calibrator.last_rejected_samples}"
                )

            # Handle explicit recalibration failure state without claiming normal monitoring
            if recalibration_failed:
                is_calibrated = False
                progress = 0.0
                status_msg = f"RECALIBRATION FAILED: {last_calib_error} [R: Retry | K: Restore]"
                eye_res = perclos_res = mouth_res = pose_res = iris_res = None
            else:
                # Run one pipeline step (trackers are bypassed until calibration succeeds)
                (
                    is_calibrated,
                    status_msg,
                    progress,
                    eye_res,
                    perclos_res,
                    mouth_res,
                    pose_res,
                    iris_res,
                ) = step_phase2_pipeline(
                    calibrator=calibrator,
                    mesh_res=mesh_res,
                    img_w=w_f,
                    img_h=h_f,
                    timestamp=timestamp,
                    eye_tracker=eye_tracker,
                    perclos_calc=perclos_calc,
                    mouth_tracker=mouth_tracker,
                    head_pose_tracker=head_pose_tracker,
                    iris_tracker=iris_tracker,
                    preserve_history=recalibration_active,
                )
                if not is_calibrated and calibrator.failed:
                    if recalibration_active:
                        recalibration_failed = True
                        last_calib_error = calibrator.last_failure_reason or "Calibration failed"
                        status_msg = f"RECALIBRATION FAILED: {last_calib_error} [R: Retry | K: Restore]"
                    else:
                        status_msg = f"CALIBRATION FAILED: {calibrator.last_failure_reason} [R: Retry]"
                elif not is_calibrated and recalibration_active:
                    status_msg = f"CALIBRATING: {status_msg}"
                elif is_calibrated and recalibration_active:
                    recalibration_active = False
                    previous_baselines = calibrator.baselines
                    print(
                        f"[RECALIBRATE] New baselines applied "
                        f"(accepted={calibrator.last_accepted_samples}, rejected={calibrator.last_rejected_samples}): "
                        f"{calibrator.baselines}"
                    )

            if prep_res.is_too_dark and (not is_calibrated or eye_res is None):
                status_msg = "MONITORING UNAVAILABLE: Frame too dark"

            if not is_calibrated or eye_res is None:
                prolonged_blink_hold.reset()
                prolonged_blink_held = False
            else:
                interrupted = eye_res.state == "NOT_VISIBLE"
                prolonged_blink_held = prolonged_blink_hold.update(
                    triggered=eye_res.prolonged_blink_alert,
                    timestamp=timestamp,
                    clear=interrupted
                )
                if iris_debug and (timestamp - last_iris_debug_ts >= 1.0):
                    last_iris_debug_ts = timestamp
                    print(f"[IRIS-DEBUG] {iris_tracker.last_diagnostics}")

            # Draw 3D nose orientation axes only when calibrated and tracking
            if is_calibrated and pose_res is not None:
                frame = head_pose_tracker.draw_pose_axis(frame, pose_res, mesh_res)

            # Render comprehensive HUD
            hud_calibrated = is_calibrated and eye_res is not None
            display_frame = draw_phase2_hud(
                frame=frame,
                status_msg=status_msg,
                progress=progress,
                is_calibrated=hud_calibrated,
                eye_res=eye_res,
                perclos_res=perclos_res,
                mouth_res=mouth_res,
                pose_res=pose_res,
                iris_res=iris_res,
                fps=fps,
                prolonged_blink_held=prolonged_blink_held,
                iris_gaze_reason=iris_tracker.last_diagnostics.get("gaze_reason", "")
            )

            cv2.imshow("DMS - Phase 2 Live Verification", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] User requested exit.")
                break
            elif key in (ord('r'), ord('R')):
                print("\n[RECALIBRATE] Manual recalibration requested. Hold relaxed forward posture...")
                saved = begin_manual_recalibration(
                    calibrator, eye_tracker, mouth_tracker, head_pose_tracker, iris_tracker, prolonged_blink_hold
                )
                if saved is not None:
                    previous_baselines = saved
                recalibration_active = True
                recalibration_failed = False
                last_calib_error = ""
            elif key in (ord('k'), ord('K')) and recalibration_failed and previous_baselines is not None:
                print("\n[RECALIBRATE] Restoring previous valid calibration baselines.")
                calibrator.baselines = previous_baselines
                calibrator.is_calibrated = True
                calibrator.last_failure_reason = None
                reset_transient_tracker_timers(eye_tracker, mouth_tracker, head_pose_tracker, iris_tracker)
                prolonged_blink_hold.reset()
                recalibration_active = False
                recalibration_failed = False
                last_calib_error = ""

    finally:
        print("[CLEANUP] Stopping capture and releasing resources...")
        reader.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("[CLEANUP] Done.")


if __name__ == "__main__":
    main()

