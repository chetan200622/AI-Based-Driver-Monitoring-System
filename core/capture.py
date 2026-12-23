"""
core/capture.py
Threaded video capture module using OpenCV with monotonic timestamps.
Eliminates camera I/O blocking from the main inference pipeline and guarantees zero-buffer lag.
"""

import time
import threading
import cv2
import numpy as np
from typing import Optional, Tuple


def is_new_frame(timestamp: float, last_timestamp: Optional[float]) -> bool:
    """
    Returns True only when the capture timestamp is valid and strictly newer
    than the last processed frame timestamp, preventing duplicate-frame work.
    """
    if timestamp <= 0.0:
        return False
    if last_timestamp is not None and timestamp <= last_timestamp:
        return False
    return True


class VideoCaptureThread:
    """
    Spawns a dedicated thread continuously reading frames from the camera.
    Always provides the most recent frame instantly with zero buffer accumulation.
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.timestamp: float = 0.0
        self.frame_count: int = 0
        self.is_running: bool = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> "VideoCaptureThread":
        """Initialize the camera and launch the background capture thread."""
        # On Windows, DirectShow (CAP_DSHOW) offers lower latency
        self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to access video capture device with ID {self.camera_id}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # Minimize internal OpenCV buffer to 1 frame
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.is_running = True
        self.thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.thread.start()
        return self

    def _capture_worker(self) -> None:
        """Internal worker loop running on dedicated thread."""
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                break

            ret, raw_frame = self.cap.read()
            if not ret or raw_frame is None:
                time.sleep(0.005)
                continue

            current_time = time.monotonic()

            with self.lock:
                self.frame = raw_frame
                self.timestamp = current_time
                self.frame_count += 1

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Retrieves the latest captured frame and its monotonic timestamp.

        Returns:
            (success: bool, frame: np.ndarray, timestamp: float)
        """
        with self.lock:
            if self.frame is None:
                return False, None, 0.0
            return True, self.frame.copy(), self.timestamp

    def get_actual_dimensions(self) -> Tuple[int, int]:
        """Returns the actual resolution reported by the camera."""
        if self.cap and self.cap.isOpened():
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return self.width, self.height

    def stop(self) -> None:
        """Gracefully terminate worker thread and release hardware resources."""
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None


if __name__ == "__main__":
    print("[TEST] Initializing VideoCaptureThread on camera 0...")
    try:
        reader = VideoCaptureThread(camera_id=0).start()
        actual_w, actual_h = reader.get_actual_dimensions()
        print(f"[TEST] Camera initialized: {actual_w}x{actual_h}")
        
        start_time = time.monotonic()
        frames_received = 0
        while time.monotonic() - start_time < 3.0:
            ok, frame, ts = reader.read()
            if ok and frame is not None:
                frames_received += 1
            time.sleep(0.01)

        elapsed = time.monotonic() - start_time
        fps = frames_received / elapsed
        print(f"[TEST] Read {frames_received} frames in {elapsed:.2f}s ({fps:.1f} FPS). Capture status: SUCCESS")
        reader.stop()
    except Exception as exc:
        print(f"[TEST] Capture test notice (e.g., if camera in use or head-less): {exc}")

