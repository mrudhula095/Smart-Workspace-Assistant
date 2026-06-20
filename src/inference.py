"""
Real-time eye-state inference engine.
- Webcam capture at target 24 FPS
- Sub-100ms inference latency per frame
- 2-second sustained closure alert
- Session attention report export
"""

import cv2
import numpy as np
import time
import json
import os
from collections import deque
from datetime import datetime
from typing import Optional
import tensorflow as tf

from preprocessing import preprocess_frame, draw_eye_overlay


# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH        = "models/eye_classifier_final.keras"
TARGET_FPS        = 24
FRAME_INTERVAL    = 1.0 / TARGET_FPS          # ~41.7ms
CLOSURE_THRESHOLD = 2.0                        # seconds
CONFIDENCE_THRESH = 0.5                        # sigmoid threshold
SMOOTHING_WINDOW  = 5                          # frames for temporal smoothing
REPORT_DIR        = "outputs/reports"


class EyeStateMonitor:
    """
    End-to-end real-time workspace attention monitor.

    Workflow:
        frame → preprocess → ResNet50 inference → temporal smoothing
        → alert logic → overlay render → display
    """

    def __init__(self, model_path: str = MODEL_PATH, camera_id: int = 0):
        print(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        # Warm-up pass to JIT-compile
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        self.model.predict(dummy, verbose=0)
        print("Model loaded and warmed up.")

        self.camera_id        = camera_id
        self.cap: Optional[cv2.VideoCapture] = None

        # Temporal smoothing buffer
        self._prob_buffer     = deque(maxlen=SMOOTHING_WINDOW)

        # Alert state
        self._closed_since: Optional[float] = None
        self._alert_active  = False

        # Session stats
        self._session_start = None
        self._frame_count   = 0
        self._open_frames   = 0
        self._closed_frames = 0
        self._alert_events  = []
        self._latencies     = []

    # ── Public API ────────────────────────────────────────────────────────
    def run(self):
        """Main loop. Press 'q' to quit, 's' to save report."""
        self._init_capture()
        self._session_start = time.time()
        print(f"Monitoring started. Press 'q' to quit, 's' for report.")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Camera read failed — retrying...")
                    time.sleep(0.1)
                    continue

                t0 = time.perf_counter()
                result = self._process_frame(frame)
                latency_ms = (time.perf_counter() - t0) * 1000
                self._latencies.append(latency_ms)

                annotated = draw_eye_overlay(
                    frame.copy(),
                    eye_state  = result["state"],
                    confidence = result["confidence"],
                    alert      = self._alert_active,
                )
                self._draw_stats(annotated, latency_ms)

                cv2.imshow("Smart Workspace Monitor", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    self.save_report()

                # FPS throttle
                elapsed = time.perf_counter() - t0
                if elapsed < FRAME_INTERVAL:
                    time.sleep(FRAME_INTERVAL - elapsed)

        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.save_report()

    def predict_single(self, frame: np.ndarray) -> dict:
        """Single-frame inference (for unit tests / API use)."""
        return self._process_frame(frame)

    def save_report(self, path: Optional[str] = None) -> str:
        os.makedirs(REPORT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = path or os.path.join(REPORT_DIR, f"session_{ts}.json")

        duration = time.time() - self._session_start if self._session_start else 0
        report = {
            "session_duration_s": round(duration, 2),
            "total_frames":        self._frame_count,
            "open_frames":         self._open_frames,
            "closed_frames":       self._closed_frames,
            "attention_pct":       round(
                self._open_frames / max(self._frame_count, 1) * 100, 1
            ),
            "alert_events":        len(self._alert_events),
            "alert_log":           self._alert_events,
            "avg_latency_ms":      round(
                np.mean(self._latencies) if self._latencies else 0, 2
            ),
            "p95_latency_ms":      round(
                np.percentile(self._latencies, 95) if self._latencies else 0, 2
            ),
        }
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSession report saved → {path}")
        print(f"Attention rate: {report['attention_pct']}%  |  Alerts: {report['alert_events']}")
        return path

    # ── Internal ──────────────────────────────────────────────────────────
    def _init_capture(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")

    def _process_frame(self, frame: np.ndarray) -> dict:
        processed = preprocess_frame(frame)
        inp       = np.expand_dims(processed, axis=0)        # (1, 224, 224, 3)
        prob      = float(self.model.predict(inp, verbose=0)[0][0])   # open prob

        # Temporal smoothing
        self._prob_buffer.append(prob)
        smooth_prob = float(np.mean(self._prob_buffer))

        state = "open" if smooth_prob >= CONFIDENCE_THRESH else "closed"

        # Stats
        self._frame_count += 1
        if state == "open":
            self._open_frames += 1
            self._closed_since = None
            self._alert_active = False
        else:
            self._closed_frames += 1
            if self._closed_since is None:
                self._closed_since = time.time()
            elif time.time() - self._closed_since >= CLOSURE_THRESHOLD:
                if not self._alert_active:
                    self._alert_active = True
                    self._trigger_alert()

        return {"state": state, "confidence": smooth_prob, "raw_prob": prob}

    def _trigger_alert(self):
        """Fire alert (sound / log). Extend here for OS notifications."""
        ts = datetime.now().isoformat()
        self._alert_events.append(ts)
        print(f"\n⚠  ALERT [{ts}]: Eyes closed for ≥ {CLOSURE_THRESHOLD}s")
        # OS beep (cross-platform best-effort)
        try:
            import winsound
            winsound.Beep(1000, 500)
        except ImportError:
            print("\a", end="", flush=True)   # terminal bell on Unix

    def _draw_stats(self, frame: np.ndarray, latency_ms: float):
        fps_actual = self._frame_count / max(
            time.time() - self._session_start, 0.001
        ) if self._session_start else 0
        attn = self._open_frames / max(self._frame_count, 1) * 100

        lines = [
            f"FPS: {fps_actual:.1f}",
            f"Latency: {latency_ms:.1f}ms",
            f"Attention: {attn:.0f}%",
            f"Alerts: {len(self._alert_events)}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                frame, line, (frame.shape[1] - 220, 30 + i * 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1
            )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    monitor = EyeStateMonitor()
    monitor.run()
