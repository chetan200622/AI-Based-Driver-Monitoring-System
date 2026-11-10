"""
modules/face_mesh.py
MediaPipe FaceLandmarker wrapper extracting 478 3D facial landmarks and 10 iris landmarks.
Optimized for real-time video processing (30 FPS) with normalized and pixel coordinate helpers.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Dict, Tuple, NamedTuple

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Canonical Landmark Indices for DMS
# Eyes (6 landmarks each for EAR)
LEFT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]

# Iris points
LEFT_IRIS_CENTER = 468
LEFT_IRIS_POINTS = [468, 469, 470, 471, 472]
RIGHT_IRIS_CENTER = 473
RIGHT_IRIS_POINTS = [473, 474, 475, 476, 477]

# Mouth (8 landmarks for MAR)
MOUTH_MAR_INDICES = [61, 81, 13, 311, 291, 402, 14, 178]

# 3D Head Pose Canonical Points
# Nose tip, Chin, Left eye corner, Right eye corner, Left mouth corner, Right mouth corner
HEAD_POSE_LANDMARK_INDICES = [1, 199, 33, 263, 61, 291]


class FaceLandmarksResult(NamedTuple):
    """Encapsulates detected facial telemetry for downstream behavioral modules."""
    detected: bool
    landmarks_norm: Optional[List[Tuple[float, float, float]]]  # (x, y, z) in [0, 1]
    landmarks_px: Optional[np.ndarray]                          # (N, 2) in integer pixels
    transformation_matrix: Optional[np.ndarray]                 # 4x4 matrix if available
    blendshapes: Dict[str, float]                               # Blendshape name -> score


class FaceMeshDetector:
    """
    Wraps Google MediaPipe FaceLandmarker task.
    Takes OpenCV BGR frames and outputs structured facial landmark telemetry.
    """

    def __init__(
        self,
        model_path: str = "models/face_landmarker.task",
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        output_blendshapes: bool = True
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found at {model_path}. "
                "Ensure models/face_landmarker.task is present."
            )

        self.model_path = model_path
        self.options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=output_blendshapes,
            output_facial_transformation_matrixes=True
        )
        self.detector = FaceLandmarker.create_from_options(self.options)

    def process_frame(self, bgr_frame: np.ndarray) -> FaceLandmarksResult:
        """
        Executes facial landmark detection on a single BGR OpenCV frame.

        Args:
            bgr_frame: Input image as numpy uint8 array (H, W, 3)

        Returns:
            FaceLandmarksResult with normalized coordinates, pixel coordinates, and blendshapes.
        """
        h, w, _ = bgr_frame.shape

        # Convert OpenCV BGR to RGB format required by MediaPipe
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run inference
        result = self.detector.detect(mp_image)

        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return FaceLandmarksResult(
                detected=False,
                landmarks_norm=None,
                landmarks_px=None,
                transformation_matrix=None,
                blendshapes={}
            )

        # Extract primary face (single driver cabin)
        raw_landmarks = result.face_landmarks[0]
        norm_coords: List[Tuple[float, float, float]] = []
        px_coords = np.zeros((len(raw_landmarks), 2), dtype=np.int32)

        for idx, lm in enumerate(raw_landmarks):
            norm_coords.append((lm.x, lm.y, lm.z))
            px_coords[idx, 0] = int(lm.x * w)
            px_coords[idx, 1] = int(lm.y * h)

        # Extract transformation matrix if returned
        trans_matrix = None
        if result.facial_transformation_matrixes and len(result.facial_transformation_matrixes) > 0:
            trans_matrix = np.array(result.facial_transformation_matrixes[0])

        # Extract blendshapes
        blendshape_dict: Dict[str, float] = {}
        if result.face_blendshapes and len(result.face_blendshapes) > 0:
            for category in result.face_blendshapes[0]:
                blendshape_dict[category.category_name] = category.score

        return FaceLandmarksResult(
            detected=True,
            landmarks_norm=norm_coords,
            landmarks_px=px_coords,
            transformation_matrix=trans_matrix,
            blendshapes=blendshape_dict
        )

    def draw_landmarks(
        self,
        frame: np.ndarray,
        result: FaceLandmarksResult,
        draw_iris: bool = True,
        draw_eyes: bool = True,
        draw_mouth: bool = True
    ) -> np.ndarray:
        """Draws key DMS facial landmarks on the display frame for visualization."""
        if not result.detected or result.landmarks_px is None:
            return frame

        canvas = frame.copy()
        px = result.landmarks_px

        # Draw eyes (Green)
        if draw_eyes:
            for idx in LEFT_EYE_EAR_INDICES + RIGHT_EYE_EAR_INDICES:
                cv2.circle(canvas, (px[idx, 0], px[idx, 1]), 2, (0, 255, 0), -1)

        # Draw iris centers (Cyan)
        if draw_iris and len(px) > 473:
            cv2.circle(canvas, (px[LEFT_IRIS_CENTER, 0], px[LEFT_IRIS_CENTER, 1]), 3, (255, 255, 0), -1)
            cv2.circle(canvas, (px[RIGHT_IRIS_CENTER, 0], px[RIGHT_IRIS_CENTER, 1]), 3, (255, 255, 0), -1)

        # Draw mouth contour (Magenta)
        if draw_mouth:
            for idx in MOUTH_MAR_INDICES:
                cv2.circle(canvas, (px[idx, 0], px[idx, 1]), 2, (255, 0, 255), -1)

        return canvas

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.detector:
            self.detector.close()


if __name__ == "__main__":
    print("[TEST] Initializing FaceMeshDetector...")
    detector = FaceMeshDetector()
    test_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = detector.process_frame(test_img)
    print(f"[TEST] FaceMesh initialized. Detection on blank canvas: {res.detected}")
    detector.close()
    print("[TEST] FaceMeshDetector test completed successfully.")
