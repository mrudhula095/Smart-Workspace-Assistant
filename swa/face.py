"""Find the face and crop BOTH eyes using OpenCV's YuNet detector.

YuNet returns, for each face: box, 5 landmarks (both eye centres, nose, mouth corners)
and a confidence. We only need the two eye centres. We size each eye crop relative to
the distance between the eyes (so it scales with how close you sit to the camera) and
cut a square around each centre.

Known limits (also listed in the README): crops are axis-aligned, so a strongly tilted
head gives looser crops; very small faces (eye distance < 20 px) are ignored.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EYE_BOX_SCALE = 0.7      # crop side = 0.7 x inter-eye distance (approximates MRL framing)
MIN_EYE_DISTANCE = 20    # pixels in the (possibly downscaled) frame
MIN_CROP = 12


@dataclass
class Observation:
    crops: list            # list of 2-D uint8 grayscale eye crops
    boxes: list            # (x, y, w, h) per crop, in full-frame pixels
    frame_size: tuple      # (width, height) of the frame that was analysed


class FaceEyeCropper:
    def __init__(self, model_path, score_threshold: float = 0.7, max_width: int = 480):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: python -m swa.fetch_yunet")
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold, 0.3, 5000)
        self._lock = threading.Lock()   # setInputSize + detect mutate shared state
        self.max_width = max_width

    def detect(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        scale = min(1.0, self.max_width / w)   # detect on a smaller copy for speed
        small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
        with self._lock:
            self._det.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self._det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        face = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]   # largest face = the user
        centres = face[4:8].reshape(2, 2) / scale                 # two eye centres, full-frame px
        iod = float(np.linalg.norm(centres[0] - centres[1]))
        if iod * scale < MIN_EYE_DISTANCE:
            return None
        side = int(round(EYE_BOX_SCALE * iod))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        crops, boxes = [], []
        for cx, cy in centres:
            x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
            x1, y1 = min(w, int(cx + side / 2)), min(h, int(cy + side / 2))
            if x1 - x0 >= MIN_CROP and y1 - y0 >= MIN_CROP:
                crops.append(gray[y0:y1, x0:x1])
                boxes.append((x0, y0, x1 - x0, y1 - y0))
        return Observation(crops, boxes, (w, h)) if crops else None
