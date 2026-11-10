# AI-Based Driver Monitoring and Behaviour System (DMS)
## Complete Final Year Project Blueprint & Engineering Specification

> **Project Type:** Real-Time Computer Vision & Edge AI Prototype  
> **Domain:** Artificial Intelligence, Computer Vision, Deep Learning, Intelligent Transportation Systems (ITS / ADAS)  
> **Target Platform:** Standard Laptop / Edge Device (NVIDIA Jetson / Raspberry Pi 5 ready)  
> **Core Stack:** Python 3.10+, OpenCV, Google MediaPipe, Ultralytics YOLOv8/v11, NumPy, Pygame, Streamlit  

---

## Table of Contents
1. [Executive Summary & Concept Evaluation](#1-executive-summary--concept-evaluation)
2. [Critical Missing Features & Value Additions](#2-critical-missing-features--value-additions)
3. [System Architecture & Dataflow](#3-system-architecture--dataflow)
4. [Detection Modules & Mathematical Formulations](#4-detection-modules--mathematical-formulations)
5. [Central Decision & Temporal Risk Fusion Engine](#5-central-decision--temporal-risk-fusion-engine)
6. [Dataset Sourcing & Fine-Tuning Strategy](#6-dataset-sourcing--fine-tuning-strategy)
7. [Engineering Implementation & Optimization Plan](#7-engineering-implementation--optimization-plan)
8. [Recommended Technology Stack](#8-recommended-technology-stack)
9. [Viva Defense, Review Q&A, and Examiner Scoring Strategy](#9-viva-defense-review-qa-and-examiner-scoring-strategy)

---

## 1. Executive Summary & Concept Evaluation

### 1.1 Project Score & Industry Viability
* **Overall Concept Score:** `9.2 / 10` (High Industry Relevance & Feasibility)
* **Academic Standing:** Significantly outperforms conventional single-metric "Drowsiness Detection" projects by adopting the **Euro NCAP Driver Monitoring System (DMS) 2026 Standards**.
* **Core Value Proposition:** Rather than treating driver safety as an isolated eye-blink metric, this system monitors a **360-degree behavioral profile**:
  1. Physiological fatigue (Eye closure, micro-sleeps, repeated yawning).
  2. Visual distraction (Head pose yaw/pitch away from forward road cone).
  3. Manual distraction (Mobile phone interaction).
  4. Restraint compliance (Seatbelt usage across the clavicle/torso).
  5. Operational integrity (Camera tampering or driver absence).

### 1.2 Comparison: Existing Academic Projects vs. Proposed System

| Dimension | Typical College Project | Proposed Multi-Feature DMS Prototype |
|---|---|---|
| **Primary Scope** | Only eye closure (Haar Cascade / dlib) | Multi-modal: Eyes, Mouth, Head, Phone, Seatbelt, Tamper |
| **False-Positive Handling** | Triggers immediately on single-frame blinks | Temporal persistence buffers & PERCLOS rolling metrics |
| **Model Efficiency** | Unoptimized, high CPU lag | Asynchronous frequency-staggered pipeline (30 FPS) |
| **Risk Scoring** | Binary output (Drowsy / Awake) | Multi-tier quantitative risk index ($R_t \in [0, 100]$) |
| **Alert Escalation** | Annoying continuous loop tone | 3-tier escalation (Visual HUD $\to$ Chime $\to$ Urgent Voice Alarm) |
| **Auditability** | No record of past violations | Blackbox event logger (Saves incident image & metadata) |

---

## 2. Critical Missing Features & Value Additions

To elevate this project to an "A+ / Best Project Award" standard, the following 5 high-impact features are integrated into this blueprint:

```
                      ┌────────────────────────────────────────┐
                      │    CABIN CAMERA FEED (RGB / IR)        │
                      └───────────────────┬────────────────────┘
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
     ┌─────────────────────────┐                     ┌─────────────────────────┐
     │  FACIAL & HEAD MODULE   │                     │  CABIN & OBJECT MODULE  │
     │  (Every Frame @ 30 FPS) │                     │ (Every 4th Frame @ 7FPS)│
     ├─────────────────────────┤                     ├─────────────────────────┤
     │ • Eye Closure (EAR)     │                     │ • Mobile Phone (YOLO)   │
     │ • Yawning (MAR)         │                     │ • Seatbelt Latch/Strap  │
     │ • Head Pose (Pitch/Yaw) │                     │ • Camera Tamper/Cover   │
     │ • PERCLOS & Micro-sleep │                     │ • Hands-Off-Wheel ROI   │
     └────────────┬────────────┘                     └────────────┬────────────┘
                  │                                               │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                      ┌────────────────────────────────────────┐
                      │   INTELLIGENT FUSION & RISK ENGINE     │
                      │  (Temporal Smoothing + State Machine)  │
                      └───────────────────┬────────────────────┘
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
     ┌─────────────────────────┐                     ┌─────────────────────────┐
     │  TIERED ALERT SYSTEM    │                     │  INCIDENT BLACKBOX LOG  │
     │ • L1: Subtle Audio Chime│                     │ • Snapshot + Timestamp  │
     │ • L2: Loud Voice Prompt │                     │ • CSV / SQLite History  │
     │ • L3: Urgent Hazard Beep│                     │ • Session Safety Score  │
     └─────────────────────────┘                     └─────────────────────────┘
```

### Detailed Additions:
1. **PERCLOS (Percentage of Eye Closure Over Time):**
   * *Industry Standard:* Measures the percentage of time that the eyes are at least 80% closed over a rolling 60-second window.
   * *Benefit:* Eliminates false alarms caused by fast blinks, dry eyes, or momentary downward glances.
2. **Camera Tampering / Driver Absence Detection:**
   * *Mechanism:* If `results.face_landmarks` returns `None` for $> 5$ seconds while driving mode is active, the system triggers `"Driver Missing / Camera Obstructed"`.
3. **Adaptive Low-Light Pre-processing (CLAHE):**
   * *Mechanism:* Applies Contrast Limited Adaptive Histogram Equalization on the luminance ($Y$ or $V$) channel.
   * *Benefit:* Enables accurate facial landmark detection during twilight, night driving, or under harsh sun glare.
4. **Multi-Tier Escalation Alerting:**
   * Avoids immediately buzzing the driver for every transient event.
   * **Level 1 (Notice):** Soft visual badge (Yellow).
   * **Level 2 (Warning):** Audio chime / voice prompt ("Attention Required").
   * **Level 3 (Emergency):** Pulsed high-frequency alert + Emergency hazard warning.
5. **Blackbox Incident Logger & Session Safety Score:**
   * Automatically exports a timestamped JPEG snapshot of violations to an `incidents/` folder and records telemetry in SQLite/CSV.
   * Calculates an overall **Trip Safety Score (0–100%)** displayed on trip completion.

---

## 3. System Architecture & Dataflow

```
[ Camera Stream: Laptop Webcam or USB Sensor (640x480 @ 30 FPS) ]
                         │
                         ▼
        [ Frame Capture & CLAHE Preprocessing ]
                         │
        ┌────────────────┴────────────────┐
        ▼ (Every Frame)                   ▼ (Every 4th Frame)
[ MediaPipe FaceMesh ]            [ Ultralytics YOLOv8n (ONNX) ]
  • Left/Right Eye (EAR)            • Class: cell_phone
  • Inner Lips (MAR)                • Class: seatbelt_worn
  • 6 Reference Points (solvePnP)   • Class: seatbelt_absent
        │                                 │
        ▼                                 ▼
   [ Feature Vector ]               [ Object Bounding Boxes ]
   - EAR: Float (e.g. 0.18)         - Phone Conf: Float (e.g. 0.88)
   - MAR: Float (e.g. 0.72)         - Belt Status: Worn / Absent
   - Pitch: Deg (e.g. -24°)
   - Yaw: Deg (e.g. +32°)
        │                                 │
        └────────────────┬────────────────┘
                         ▼
        [ Central Temporal Fusion Engine ]
          • Rolling Buffer (Last 90 Frames)
          • PERCLOS Calculation
          • Weighted Composite Risk Score ($R_t$)
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
[ Multi-Tier Alert Engine ]       [ Telemetry & Incident Logger ]
  • Pygame Audio Channels           • SQLite Database / CSV
  • Visual HUD Overlay              • Violation Image Snapshots
  • Screen Hazard Border            • Streamlit Dashboard Webhook
```

---

## 4. Detection Modules & Mathematical Formulations

### 4.1 Eye Aspect Ratio (EAR) & Micro-Sleep Detection
MediaPipe provides 468 3D facial landmarks. The 6 critical coordinates for each eye are extracted:
* **Left Eye Indices:** $[362, 385, 387, 263, 373, 380]$
* **Right Eye Indices:** $[33, 160, 158, 133, 153, 144]$

$$\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \|P_1 - P_4\|}$$

$$\text{EAR}_{\text{avg}} = \frac{\text{EAR}_{\text{left}} + \text{EAR}_{\text{right}}}{2}$$

* **Normal Blink Duration:** $100\text{ ms} - 400\text{ ms}$ (approx. 3–12 frames).
* **Drowsiness Condition:** $\text{EAR}_{\text{avg}} < 0.21$ for $\ge 45\text{ consecutive frames}$ ($\approx 1.5\text{ seconds}$).

### 4.2 Mouth Aspect Ratio (MAR) & Yawning Detection
Using the inner and outer boundary coordinates of the mouth:
* **Mouth Landmark Indices:** Upper lip, lower lip, and corners $[61, 291, 0, 17, 78, 308, 13, 14]$.

$$\text{MAR} = \frac{\|M_2 - M_8\| + \|M_3 - M_7\| + \|M_4 - M_6\|}{2 \|M_1 - M_5\|}$$

* **Normal Speech / Breathing:** $\text{MAR} \in [0.15, 0.40]$
* **Yawn Condition:** $\text{MAR} > 0.65$ sustained for $\ge 60\text{ consecutive frames}$ ($\approx 2.0\text{ seconds}$).

### 4.3 Head Pose Estimation (Perspective-n-Point)
Instead of arbitrary 2D heuristic angles, 3D facial landmarks are mapped to a standardized anthropometric 3D facial model using OpenCV `cv2.solvePnP`:
* **Selected Landmarks:**
  1. Nose tip: Landmark `1`
  2. Chin: Landmark `152`
  3. Left eye outer corner: Landmark `263`
  4. Right eye outer corner: Landmark `33`
  5. Left mouth corner: Landmark `291`
  6. Right mouth corner: Landmark `61`

```python
# solvePnP generates Rotation Vector (rvec) and Translation Vector (tvec)
success, rvec, tvec = cv2.solvePnP(face_3d_model, face_2d_points, cam_matrix, dist_coeffs)
rot_matrix, _ = cv2.Rodrigues(rvec)
angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_matrix)
pitch = angles[0] * 360  # Nodding (Up/Down)
yaw   = angles[1] * 360  # Turning (Left/Right)
roll  = angles[2] * 360  # Tilting (Lateral)
```

* **Distraction Thresholds:**
  * $|\text{Yaw}| > 25^\circ$ for $> 2.0\text{ seconds} \implies$ Looking away at side mirrors / windows.
  * $\text{Pitch} < -20^\circ$ for $> 1.5\text{ seconds} \implies$ Nodding off (Micro-sleep) or looking down at lap.

### 4.4 Mobile Phone & Seatbelt Detection (YOLOv8 Nano)
* **Single Model Deployment:** Rather than loading multiple models, train a single **YOLOv8n** model on 3 custom classes:
  1. `phone_in_hand` (or `cell phone` from standard COCO)
  2. `seatbelt_fastened`
  3. `seatbelt_unfastened`
* **Region of Interest (ROI) Heuristic for Phone:**
  * Detection confidence $> 0.50$.
  * Proximity validation: The phone bounding box must intersect or reside within 150 pixels of the facial landmark bounding box or driver torso ROI to prevent triggering on phones mounted in passenger seats or dashboard holders.

---

## 5. Central Decision & Temporal Risk Fusion Engine

The decision engine avoids naive boolean flags. It maintains an event buffer over the last $N = 90$ frames ($\approx 3$ seconds) and computes a continuous **Composite Risk Score ($R_t \in [0, 100]$)**.

### 5.1 Mathematical Score Formulation

$$R_t = \min\left(100, \; w_e \cdot f_e(t) + w_h \cdot f_h(t) + w_p \cdot f_p(t) + w_s \cdot f_s(t) + w_y \cdot f_y(t)\right)$$

| Component | Variable | Weight ($w_i$) | Temporal Logic Function ($f_i$) |
|---|---|---|---|
| **Eye Closure** | $f_e(t)$ | $0.35$ | $100 \times \min(1.0, \text{frames\_closed} / 45)$ |
| **Head Distraction** | $f_h(t)$ | $0.20$ | $100 \times \min(1.0, \text{frames\_distracted} / 60)$ |
| **Phone Usage** | $f_p(t)$ | $0.25$ | $100 \times \min(1.0, \text{frames\_phone} / 30)$ |
| **Seatbelt Absence** | $f_s(t)$ | $0.10$ | $100$ if unfastened $> 150\text{ frames}$, else $0$ |
| **Yawning / Fatigue** | $f_y(t)$ | $0.10$ | $100 \times \min(1.0, \text{frames\_yawn} / 60)$ |

### 5.2 State Machine Matrix

```
   [ Current Risk Score: R_t ]
                │
         ───────┴───────
        │               │               │
    R_t < 30        30 <= R_t < 65      R_t >= 65
        │               │               │
        ▼               ▼               ▼
    [ SAFE ]        [ WARNING ]     [ CRITICAL ]
  Green Border     Yellow Border     Red Strobe Border
  No Sound         Soft Beep Chime   Loud Voice / Tone Alert
  Status: Nominal  Log Warning       Log Snapshot + Blackbox
```

---

## 6. Dataset Sourcing & Fine-Tuning Strategy

### 6.1 Dataset Matrix

| Feature | Primary Dataset | Format | How It Is Used |
|---|---|---|---|
| **Eyes (Open/Close)** | **MRL Eye Dataset** (University of South Bohemia) | 84,000 cropped $64 \times 64$ eye images | Validates EAR baseline or trains optional 2-layer MobileNetV2 eye verifier. |
| **Yawning** | **YawDD (Yawning Detection Dataset)** | Video sequences with varying lighting & facial hair | Used to benchmark and calibrate the optimal MAR threshold ($0.65$). |
| **Head Pose** | **BIWI Kinect Head Pose Dataset** | 3D annotated facial orientations | Calibrates coordinate rotation matrices in `cv2.solvePnP`. |
| **Phone & Seatbelt** | **Roboflow Universe** (Driver Distraction / Seatbelt YOLOv8) | 2,500 annotated driving cabin images | Fine-tuning a single `yolov8n.pt` model for 50 epochs. |

### 6.2 Efficient Training Workflow in Google Colab (Free T4 GPU)
```python
# Fine-tuning YOLOv8n on Cabin Objects
from ultralytics import YOLO

# 1. Load pretrained nano model
model = YOLO('yolov8n.pt')

# 2. Train on combined Roboflow dataset
results = model.train(
    data='cabin_data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    project='DriverMonitoring',
    name='dms_yolo_v1'
)

# 3. Export to ONNX for 2.5x faster CPU inference
model.export(format='onnx', opset=12)
```

---

## 7. Engineering Implementation & Optimization Plan

### 7.1 Clean Modular Project Repository Layout

```
driver_monitoring_system/
│
├── core/
│   ├── __init__.py
│   ├── camera.py             # Threaded video capture for zero latency
│   ├── face_mesh.py          # MediaPipe EAR, MAR, and solvePnP Head Pose
│   ├── object_detector.py    # YOLOv8 ONNX detector (Phone & Seatbelt)
│   ├── risk_engine.py        # Temporal rolling fusion & state machine
│   └── alert_manager.py      # Non-blocking audio (pygame) & visual HUD
│
├── models/
│   ├── yolov8n_cabin.onnx    # Compact custom model (approx. 12 MB)
│   └── eye_classifier.tflite # Optional lightweight secondary verifier
│
├── assets/
│   ├── sounds/
│   │   ├── chime.wav         # Level 1/2 warning
│   │   └── emergency.wav     # Level 3 critical alarm
│   └── reference_3d_face.npy # Anthropometric 3D facial coordinates
│
├── storage/
│   ├── incidents/            # Auto-saved violation snapshots (.jpg)
│   └── trip_logs.db          # SQLite persistent record
│
├── dashboard.py              # Streamlit management and replay portal
├── main.py                   # High-speed live OpenCV executable
├── requirements.txt
└── README.md
```

### 7.2 Frequency Staggering & Threading Pipeline

```python
# Pseudocode of Asynchronous Optimized Loop
class DriverMonitor:
    def __init__(self):
        self.cap = ThreadedCamera(src=0)
        self.face_tracker = FaceMeshTracker()
        self.object_detector = YoloONNXDetector('models/yolov8n_cabin.onnx')
        self.risk_engine = RiskFusionEngine()
        self.alert_system = AlertManager()
        self.frame_count = 0

    def run(self):
        while self.cap.is_running():
            frame = self.cap.read()
            self.frame_count += 1

            # 1. High-frequency Facial & Gaze Tracking (Every Frame: 30 FPS)
            face_data = self.face_tracker.process(frame)

            # 2. Low-frequency Cabin Object Detection (Every 4th Frame: 7.5 FPS)
            if self.frame_count % 4 == 0:
                object_data = self.object_detector.process(frame)

            # 3. Central Fusion & Temporal Persistence
            risk_state = self.risk_engine.evaluate(face_data, object_data)

            # 4. Trigger Alerts & HUD Rendering
            self.alert_system.render_hud(frame, risk_state)
            self.alert_system.dispatch_audio(risk_state)
```

---

## 8. Recommended Technology Stack

| Layer | Selection | Justification |
|---|---|---|
| **Language** | Python 3.10 or 3.11 | High library stability with MediaPipe, OpenCV, and Torch. |
| **Vision Framework** | OpenCV (`cv2`) 4.8+ | Frame operations, solvePnP, drawing overlays, and CLAHE. |
| **Facial Telemetry** | Google MediaPipe 0.10+ | 468 3D landmarks at > 60 FPS on standard laptop CPU. |
| **Object Detection** | Ultralytics YOLOv8n (ONNX) | Fast detection (~15ms on CPU) for phone and seatbelt. |
| **Audio Alerting** | `pygame.mixer` | Thread-safe, non-blocking asynchronous audio playback. |
| **Data Logging** | SQLite3 + CSV | Zero-configuration relational storage for trip violation records. |
| **Post-Trip Dashboard** | Streamlit | Clean, modern UI for vehicle fleet analytics and event playback. |

---

## 9. Viva Defense, Review Q&A, and Examiner Scoring Strategy

### Question 1: *"Why use MediaPipe landmarks instead of training a deep CNN for everything?"*
* **Strong Answer:**  
  *"A single end-to-end deep network acts as a black box requiring high-end GPU power and massive labeled driving datasets. MediaPipe uses an ultra-lightweight pipeline that tracks 468 geometric landmarks at over 60 FPS on a basic CPU. By combining geometric heuristics (EAR/MAR/solvePnP) with a lightweight YOLO object detector, we achieve explainability, zero latency, and the ability to run on low-cost automotive edge hardware."*

### Question 2: *"How does the system distinguish a normal blink from a microsleep?"*
* **Strong Answer:**  
  *"Involuntary physiological blinks typically last between 100 to 400 milliseconds (3 to 12 frames at 30 FPS). Our system employs a temporal persistence queue: an eye closure must sustain below the calibrated threshold for at least 45 consecutive frames (1.5 seconds) to register as a drowsy event, completely eliminating false alarms from normal blinking."*

### Question 3: *"What happens if the driver wears sunglasses or driving glasses?"*
* **Strong Answer:**  
  *"While thick dark sunglasses can occlude eye landmarks, our multi-modal system relies on complementary behavioral indicators: head nodding via 3D solvePnP (pitch), repeated yawning (MAR), phone detection, and seatbelt monitoring. In commercial automotive setups, near-infrared (NIR) illuminated cameras are used to see through tinted lenses, which can be directly fed into our existing processing pipeline."*

### Question 4: *"What is your personal contribution beyond standard open-source tutorials?"*
* **Strong Answer:**  
  *"Standard tutorials present isolated scripts for eye blinks that freeze easily. Our primary contributions are:  
  1. **System Integration:** Developing a multi-threaded, frequency-staggered pipeline running facial geometry and object detection in parallel at 30 FPS.  
  2. **Central Risk Fusion Engine:** Formulating a mathematical composite risk score with temporal persistence rather than raw frame toggles.  
  3. **Blackbox Incident Logging:** Creating an auditable logging system with automated snapshot capture for fleet safety verification."*

---

### Suggested Next Action
This complete specification is now saved directly in your project folder as:
`file:///c:/Users/mamid/Desktop/Driver%20drowsiness/AI_Driver_Monitoring_Executive_Blueprint.md`

We can immediately begin building the first component: **Phase 1 (Threaded Camera Acquisition + MediaPipe EAR/MAR + Head Pose HUD)**. Would you like to proceed with writing that code?
