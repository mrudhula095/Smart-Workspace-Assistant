"""Image preprocessing shared by training AND serving.

Why this file exists: if training and the live app preprocess images even slightly
differently ("train/serve skew"), accuracy measured in the notebook will not hold in
the demo. Both sides import `preprocess_gray` from here, so they cannot drift apart.

Pipeline: grayscale eye crop -> resize 64x64 -> CLAHE (local contrast equalisation)
-> scale to [0,1] -> copy into 3 channels (ImageNet-pretrained nets expect RGB)
-> ImageNet mean/std normalisation. Output is a float32 array shaped (3, 64, 64).
"""
from __future__ import annotations

import cv2
import numpy as np

IMG_SIZE = 64
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_gray(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    g = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    # CLAHE reduces the gap between the infrared-style MRL images and webcam crops
    # taken in different lighting. Created per call because OpenCV's CLAHE object
    # is not thread-safe and the web server handles requests in a thread pool.
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    x = g.astype(np.float32) / 255.0
    x = np.repeat(x[None, :, :], 3, axis=0)
    return ((x - _MEAN) / _STD).astype(np.float32)


def preprocess_batch(crops: list[np.ndarray]) -> np.ndarray:
    if not crops:
        return np.zeros((0, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    return np.stack([preprocess_gray(c) for c in crops])
