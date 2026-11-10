# AI-Based Driver Monitoring and Behaviour System (DMS)
# Implementation Plan — Final Baseline

---

## Part A: System Overview

### What This System Does
A real-time computer vision system that monitors a driver through a cabin-facing webcam and detects:
1. **Drowsiness** — prolonged eye closure, micro-sleep, increasing blink duration, cumulative fatigue (PERCLOS).
2. **Yawning** — sustained wide mouth opening with temporal pattern verification.
3. **Visual Distraction** — head turned away from road or eyes glancing downward.
4. **Phone Usage** — mobile phone held in hand near face or steering area.
5. **Seatbelt Compliance** — whether the driver's seatbelt is fastened or unfastened.
6. **Camera/Tracking Integrity** — driver missing, camera blocked, or eyes not visible.

### How It Works (The Hybrid Architecture)
```
Webcam (30 FPS)
    │
    ├── Every Frame ──► MediaPipe Face Landmarker (478 landmarks + 10 iris)
    │                       │
    │                       ├── EAR (Eye Aspect Ratio) ──► Blink Duration Tracker
    │                       ├── MAR (Mouth Aspect Ratio) ──► Yawn Envelope Filter
    │                       ├── solvePnP Head Pose ──► Glance vs Distraction
    │                       ├── Iris Position ──► Downward Gaze [Experimental]
    │                       └── PERCLOS (60s Rolling Window)
    │
    ├── Every 4th Frame ──► YOLOv8n (Background Thread)
    │                           ├── Phone Detection (Pretrained COCO)
    │                           └── Seatbelt Detection (Custom Fine-Tuned)
    │
    └── All Signals ──► Risk Fusion Engine
                            ├── Independent Safety Overrides (Immediate Alerts)
                            ├── Composite Risk Score (0–100)
                            ├── Alert Hysteresis (Temporal Confirmation)
                            └── 4-Level State Machine ──► HUD + Audio + Logger
```

### Why This Architecture
- **MediaPipe is already a deep neural network.** We use Google's pretrained model for perception and our own algorithms for behaviour interpretation.
- **Geometric methods (EAR, MAR, solvePnP) are fast and interpretable.** They run in < 1 ms per frame, leaving headroom for YOLO.
- **Personalized calibration eliminates the fixed-threshold problem.** Each driver gets individual baselines instead of one hardcoded number that fails for different eye shapes.
- **Temporal filtering eliminates false alarms.** Normal blinks, speech, mirror checks, and brief glances are filtered out by duration and pattern requirements.

---

## Part B: Core Technologies (Frozen)

| Component | Technology | Role |
|---|---|---|
| Language | Python 3.10+ | Runtime |
| Video Capture | OpenCV (threaded) | Zero-buffer frame reading at 30 FPS |
| Face & Iris Perception | MediaPipe Face Landmarker | 478 3D landmarks + 10 iris points, ~14 ms on CPU |
| Head Pose Projection | OpenCV `solvePnP` | 3D Euler angles from 6 canonical facial points |
| Cabin Object Detection | Ultralytics YOLOv8n | Phone (pretrained COCO) + Seatbelt (fine-tuned) |
| Audio Alerts | Pygame Mixer | Asynchronous, low-latency, multi-channel |
| Incident Logging | SQLite3 | Lightweight transactional blackbox record |
| Dashboard | Streamlit | Post-drive session analytics |

These are final. No further technology changes.

---

## Part C: Detection Modules — What Each One Does

### C1. Eye Closure & Drowsiness Detection (`eye_tracker.py`)

**Input:** 6 eye landmarks per eye from MediaPipe.

**Calculation:**
$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$
$$\text{EAR}_{\text{combined}} = \frac{\text{EAR}_{\text{left}} + \text{EAR}_{\text{right}}}{2}$$

**Personalized threshold:**
$$\text{EAR}_{\text{threshold}} = \text{EAR}_{\text{baseline}} \times 0.72$$

**Blink duration classification:**

| Duration | Classification | System Response |
|---|---|---|
| 100–400 ms | Normal blink | Ignored (no alert) |
| 400–1500 ms | Prolonged blink | Soft early drowsiness advisory |
| > 1800 ms | Micro-sleep | Immediate Level 3 critical alarm |

**What makes this robust:**
- Personalized EAR baseline eliminates eye-shape bias.
- Individual blink duration tracking catches early drowsiness before PERCLOS rises.
- Normal blinks are never misclassified as drowsiness.

---

### C2. PERCLOS — Cumulative Fatigue (`perclos.py`)

**What it measures:** The percentage of time the driver's eyes are closed over a rolling 60-second window.

**Implementation: Timestamp-based deque (not frame-count).**
- Each entry: `(timestamp, eye_state)` where `eye_state` is `OPEN`, `CLOSED`, or `NOT_VISIBLE`.
- On each frame, evict entries older than `t_now - 60.0 seconds`.
- Calculate over valid observations only:
$$\text{PERCLOS} = \frac{\text{CLOSED count}}{\text{CLOSED count} + \text{OPEN count}} \times 100$$
- Trigger fatigue warning if $\text{PERCLOS} \ge 15\%$.

**Critical rules:**
- `NOT_VISIBLE` entries (sunglasses, glare, face lost) are **excluded** from the calculation, never counted as closed.
- Uses real timestamps, so the window is always exactly 60 seconds regardless of FPS fluctuations.

**Documentation note:** This is an EAR-based PERCLOS approximation, not a true P80 pupil occlusion measurement. Document this distinction in the project report.

---

### C3. Yawning Detection (`mouth_tracker.py`)

**Input:** Mouth landmarks from MediaPipe.

**Calculation:**
$$\text{MAR} = \frac{\|m_2 - m_8\| + \|m_3 - m_7\| + \|m_4 - m_6\|}{2 \cdot \|m_1 - m_5\|}$$

**Personalized threshold:**
$$\text{MAR}_{\text{threshold}} = \text{MAR}_{\text{baseline}} \times 1.95$$

**Yawn verification — Temporal Envelope Filter:**

A real yawn follows a specific pattern. Speech and laughter do not.

| Phase | Description | Duration |
|---|---|---|
| Attack | Mouth opens smoothly from baseline to above threshold | 0.4–1.0 s |
| **Sustain** | **Mouth stays continuously open above threshold** | **≥ 2.5 s (required)** |
| Decay | Mouth closes back to baseline | 0.5–1.2 s |

- If mouth opening lasts $< 1.5\text{ s}$: classified as speech/laughter → **no yawn alert**.
- If mouth opening sustains $\ge 2.5\text{ s}$ continuously: classified as **yawn detected**.

---

### C4. Head Pose & Distraction Detection (`head_pose.py`)

**Method:** OpenCV `solvePnP` using 6 canonical 3D facial points mapped to detected 2D landmarks.

**Output:** Euler angles (Yaw, Pitch, Roll).

**Distraction is measured relative to the driver's calibrated neutral posture:**
$$\Delta\text{Yaw} = |\text{Yaw}_t - \text{Yaw}_0|$$
$$\Delta\text{Pitch} = \text{Pitch}_t - \text{Pitch}_0$$

**Alert conditions:**
- Horizontal distraction: $\Delta\text{Yaw} > 26°$ sustained for $> 1.8\text{ s}$.
- Downward distraction: $\Delta\text{Pitch} < -20°$ sustained for $> 1.5\text{ s}$.

**Natural glance distinction:**
- Quick head turns $< 1.5\text{ s}$ (mirror checks, intersection scans) are treated as **normal driving behaviour** — no alert.

---

### C5. Iris Gaze Tracking (`iris_tracker.py`) — Experimental

**Purpose:** Detect when the driver's head faces forward but eyes glance down at a phone in their lap.

**Method:** MediaPipe iris landmarks (Left: 468–472, Right: 473–477).
$$\text{Iris Vertical Ratio} = \frac{\|p_{\text{iris\_center}} - p_{\text{lower\_lid}}\|}{\|p_{\text{upper\_lid}} - p_{\text{lower\_lid}}\|}$$

**Alert condition:** Vertical ratio drops below calibrated center for $> 1.5\text{ s}$ while head is forward ($|\Delta\text{Yaw}| < 10°$).

**Rules:**
- When eye visibility is poor (sunglasses, glare): gaze is marked `UNAVAILABLE`, not guessed.
- Labeled **experimental** until validated with multiple participants.
- Can also explore MediaPipe blendshapes (`eyeLookDownLeft`, `eyeLookDownRight`) as a complement.

---

### C6. Phone Detection (`cabin_detector.py` — Phone Path)

**Method:** Pretrained YOLOv8n, COCO class 67 (`cell phone`), confidence > 0.45.

**Spatial filter:** Only trigger when the phone bounding box overlaps the driver's upper body / steering / head zone. Phones on dashboard mounts are ignored.

**Evaluation:** If pretrained COCO performance is poor in the cabin context, fine-tune with cabin-specific images.

---

### C7. Seatbelt Detection (`cabin_detector.py` — Seatbelt Path)

**Method:** Custom fine-tuned YOLOv8n.

**Classes:** `seatbelt_fastened`, `seatbelt_unfastened`.

**Dataset:** Roboflow Universe public seatbelt dataset (~800–1200 images). Fine-tune on Google Colab (free GPU, ~15 minutes, ~35 epochs).

**Important note:** Seatbelt detection reliability depends on camera angle and belt visibility. Evaluate this module independently and document its limitations.

---

## Part D: Calibration System (`calibrator.py`)

### Startup Auto-Calibration (8–10 Seconds)

When the system starts, the driver looks forward naturally for 8–10 seconds (~240–300 frames).

**What is captured:**
- Eye Aspect Ratio → `EAR_baseline`
- Mouth Aspect Ratio → `MAR_baseline`
- Head Pose → `Pitch_0, Yaw_0, Roll_0` (neutral posture)
- Iris Position → `Iris_vertical_0` (neutral gaze center)

**Outlier rejection during calibration:**
- Discard frames where EAR drops $> 25\%$ below running median (blink detected).
- Discard frames where MAR exceeds running median by $> 40\%$ (talking detected).
- Discard frames where head yaw/pitch deviates $> 10°$ from running median (head movement).
- Discard frames where MediaPipe landmark confidence is below acceptable threshold.

**Final baselines:** Computed as the **median** of remaining clean samples.

### Adaptive Calibration Safeguards (Runtime)

Baselines may need slow adjustment over long sessions (posture shift, seat adjustment).

- **When driver is clearly alert** (PERCLOS < 5%, no recent drowsiness events): Allow very slow, bounded exponential moving average adaptation.
- **When drowsiness is suspected** (elevated PERCLOS, recent prolonged blinks, or any active alert): **Immediately freeze all adaptation.** This prevents the system from silently raising thresholds as the driver becomes drowsy.

---

## Part E: Risk Fusion Engine (`risk_engine.py` + `state_machine.py`)

### Layer 1: Independent Safety Overrides (Always Checked First)

These fire immediately regardless of composite score:

| Condition | System Response |
|---|---|
| Eyes closed $\ge 1.8\text{ s}$ | **CRITICAL:** Micro-Sleep Siren (Level 3) |
| Phone detected in hand | **WARNING:** Phone Distraction Alert (Level 2) |
| Seatbelt unfastened | **WARNING:** Seatbelt Reminder (Level 2) |
| Face lost $\ge 3.0\text{ s}$ | **SYSTEM:** `MONITORING_UNAVAILABLE` state |
| Eyes not visible (sunglasses/glare) | **SYSTEM:** `EYES_NOT_VISIBLE` advisory; eye metrics suspended |

### Layer 2: Composite Risk Score (When No Overrides Are Active)

$$R_t = \min\left(100,\; w_e \cdot E_t + w_m \cdot M_t + w_h \cdot H_t + w_p \cdot P_t + w_s \cdot S_t + w_{pc} \cdot PC_t\right)$$

| Weight | Signal | Value |
|---|---|---|
| $w_e$ | Eye closure / prolonged blinks | 0.30 |
| $w_m$ | Active yawning | 0.15 |
| $w_h$ | Head distraction | 0.15 |
| $w_p$ | Phone usage | 0.20 |
| $w_s$ | Seatbelt unbuckled | 0.10 |
| $w_{pc}$ | PERCLOS cumulative fatigue | 0.10 |

### Layer 3: 4-Tier State Machine with Hysteresis

| Level | Score Range | HUD | Audio |
|---|---|---|---|
| **Level 0 (Normal)** | 0–24 | Green status | Silent |
| **Level 1 (Advisory)** | 25–54 | Yellow banner | Soft chime |
| **Level 2 (Warning)** | 55–79 | Amber flashing | Voice: "Attention Required" |
| **Level 3 (Critical)** | 80–100 | Red flashing + snapshot | Continuous alarm |

**Alert hysteresis:**
- **Entry:** Alert triggers only after the violation persists for a confirmation period (multiple consecutive frames).
- **Exit:** Alert clears only after recovery persists for a longer confirmation period.
- **Purpose:** Prevents rapid flickering between alert states at threshold boundaries.

---

## Part F: Tracking States & Edge Cases

| State | Trigger | System Behaviour |
|---|---|---|
| `CALIBRATING` | System startup (first 8–10 s) | "Calibrating... look forward naturally" on screen |
| `ACTIVE` | Calibration complete, face tracked | All modules running, alerts enabled |
| `TRACKING_LOST` | Face not detected for $> 0.5\text{ s}$ | Eye/mouth metrics paused, head pose unavailable |
| `MONITORING_UNAVAILABLE` | Face not detected for $> 3.0\text{ s}$ | System-level alarm, incident logged |
| `EYES_NOT_VISIBLE` | Eyes occluded (sunglasses, glare) | Eye metrics (EAR, PERCLOS, blink) suspended, visual advisory shown, other modules continue |

---

## Part G: Asynchronous Processing Architecture

```
Main Thread (30 FPS)                    Background Thread
┌─────────────────────┐                 ┌────────────────────────┐
│ Frame Capture       │                 │ CabinDetectorWorker    │
│ ↓                   │   Every 4th     │                        │
│ MediaPipe Inference │ ──── frame ───► │ YOLOv8n Inference      │
│ ↓                   │                 │ ↓                      │
│ EAR, MAR, Pose,     │   ◄── result ── │ Phone + Seatbelt       │
│ Iris, PERCLOS       │   (thread-safe) │ + Timestamp            │
│ ↓                   │                 └────────────────────────┘
│ Risk Fusion Engine  │
│ ↓                   │   Staleness check:
│ HUD + Audio + Log   │   If result age > 500 ms → mark STALE
└─────────────────────┘
```

- MediaPipe never waits for YOLO. YOLO never blocks MediaPipe.
- Stale YOLO results (> 500 ms old) are discarded, not used for alerts.

---

## Part H: Project Directory Structure

```
Driver_Drowsiness_System/
│
├── config/
│   └── settings.yaml               # All thresholds, durations, weights, camera settings
│
├── core/
│   ├── __init__.py
│   ├── capture.py                   # Threaded OpenCV capture + monotonic timestamps
│   ├── preprocessor.py              # CLAHE contrast enhancement
│   └── calibrator.py                # 8–10 s startup calibration + adaptive safeguards
│
├── modules/
│   ├── __init__.py
│   ├── face_mesh.py                 # MediaPipe FaceLandmarker wrapper (478 + 10 iris)
│   ├── eye_tracker.py               # EAR, blink duration tracking, micro-sleep detection
│   ├── mouth_tracker.py             # MAR, yawn envelope (attack-sustain-decay)
│   ├── head_pose.py                 # solvePnP Euler angles, glance vs distraction
│   ├── iris_tracker.py              # [Experimental] Iris gaze, downward glance detection
│   ├── perclos.py                   # Timestamp-based 60 s rolling PERCLOS (EAR approx.)
│   └── cabin_detector.py            # Async YOLOv8n thread (phone + seatbelt)
│
├── fusion/
│   ├── __init__.py
│   ├── risk_engine.py               # Composite score + independent overrides + hysteresis
│   └── state_machine.py             # NORMAL, ADVISORY, WARNING, CRITICAL, UNAVAILABLE
│
├── alerts/
│   ├── __init__.py
│   ├── sound_engine.py              # Pygame non-blocking multi-channel audio
│   └── audio_assets/                # Chime, voice prompt, siren WAV files
│
├── ui/
│   ├── __init__.py
│   ├── hud_overlay.py               # Live telemetry, risk gauge, tracking-state indicators
│   └── dashboard.py                 # Streamlit post-drive analytics
│
├── logging_system/
│   ├── __init__.py
│   ├── blackbox_logger.py           # SQLite incident log + JPG snapshot saves
│   └── logs/                        # DB files and incident images
│
├── models/
│   ├── yolov8n.pt                   # Pretrained COCO (phone detection)
│   └── seatbelt_yolov8n.pt          # Fine-tuned seatbelt model
│
├── datasets/
│   └── seatbelt/                    # Seatbelt training & evaluation images
│
├── tests/
│   ├── test_eye_tracker.py
│   ├── test_mouth_tracker.py
│   └── test_risk_engine.py
│
├── main.py                          # Application entry point
└── requirements.txt                 # Dependencies
```

---

## Part I: Evaluation Strategy

### What We Will NOT Do
- Run large-scale dataset evaluation on every module (laptop cannot support it).
- Claim specific accuracy numbers without experimental evidence.

### What We Will Do

**1. Seatbelt Model — Dataset-Based (Required)**
- Only module requiring custom training.
- Dataset: Roboflow (~800–1200 images), fine-tune YOLOv8n on Google Colab.
- Metrics: mAP@50, Precision, Recall on held-out validation split.
- Document camera angle and lighting limitations.

**2. Phone Detection — Small Test Set (Recommended)**
- Collect ~50–100 cabin images/clips from the actual webcam.
- Manually label ground truth (phone / no phone).
- Measure Precision and Recall of pretrained COCO model in cabin context.

**3. All Facial Modules — Live Volunteer Testing (Required)**
- Test with 5–10 volunteers performing structured scenarios:

| # | Scenario | Expected Result |
|---|---|---|
| 1 | Normal posture, natural blinking (1 min) | No false alarms |
| 2 | Deliberate eye closure, 2 seconds (5 times) | Micro-sleep alert |
| 3 | Prolonged blinks, ~1 second (repeated) | Early drowsiness advisory |
| 4 | Normal talking, 30 seconds | No yawn alert |
| 5 | Full yawn, 3–4 seconds (3 times) | Yawn detected |
| 6 | Head turn $> 30°$, sustained 3 seconds | Distraction alert |
| 7 | Quick mirror check, $< 1.5$ seconds | No alert |
| 8 | Looking down at lap, head straight | Gaze alert (if iris active) |
| 9 | Phone held near face | Phone detected |
| 10 | Wearing sunglasses | `EYES_NOT_VISIBLE` state |

- Record true positives, false positives, true negatives, false negatives.
- Calculate per-module: Precision, Recall, F1-Score.
- Calculate system-level: False alarms/hour, detection latency, FPS.

**4. Optional Public Dataset Cross-Validation**
If time permits: YawDD (yawning), UTA-RLDD (drowsiness), NTHU-DDD (eye closure). Check access terms first.

---

## Part J: Future Enhancements (Not in First Version)

| Enhancement | Why Deferred |
|---|---|
| Near-infrared camera | Requires special hardware |
| LSTM / 1D-CNN temporal classifier | Needs labeled temporal data + validation vs. rule baseline |
| Vehicle speed integration | Needs OBD-II / CAN bus hardware |
| Gradient Boosting on features | Experiment after rule-based system is validated |
| Advanced camera-obstruction detection | After basic tracking states work reliably |

---

## Part K: Build Order

| Phase | What To Build | Key Files |
|---|---|---|
| **Phase 1** | Camera capture, MediaPipe landmarks, 8–10 s calibration | `capture.py`, `face_mesh.py`, `calibrator.py` |
| **Phase 2** | EAR + blink duration, MAR + yawn envelope, head pose, iris gaze, PERCLOS | `eye_tracker.py`, `mouth_tracker.py`, `head_pose.py`, `iris_tracker.py`, `perclos.py` |
| **Phase 3** | Async YOLOv8n for phone + fine-tuned seatbelt | `cabin_detector.py`, `seatbelt_yolov8n.pt` |
| **Phase 4** | Risk engine with overrides + hysteresis, state machine | `risk_engine.py`, `state_machine.py` |
| **Phase 5** | HUD overlay, audio alerts, SQLite logger, dashboard | `hud_overlay.py`, `sound_engine.py`, `blackbox_logger.py`, `dashboard.py` |
| **Phase 6** | Seatbelt mAP eval, phone test set, volunteer testing, FPS benchmark | `tests/`, evaluation reports |
