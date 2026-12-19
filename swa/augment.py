"""Training-time augmentation, written with plain OpenCV/NumPy.

The MRL Eye dataset is captured with infrared sensors under controlled conditions,
but the deployed app sees webcam frames. The last block of augmentations
(downscale, blur, noise, JPEG) deliberately imitates cheap-webcam degradation to
narrow that "domain gap". Mentioning this trade-off in an interview is a good sign.
"""
from __future__ import annotations

import cv2
import numpy as np


def random_augment(gray: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    h, w = gray.shape
    img = gray[:, ::-1] if rng.random() < 0.5 else gray  # left/right eye are mirror images

    # Small rotation / zoom / shift: eye boxes from a detector are never pixel-perfect.
    angle, scale = rng.uniform(-10, 10), rng.uniform(0.9, 1.1)
    shift = rng.uniform(-0.06, 0.06, size=2) * np.array([w, h])
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += shift
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Lighting: contrast/brightness and gamma.
    img = np.clip(img.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30), 0, 255)
    img = 255.0 * (img / 255.0) ** rng.uniform(0.7, 1.4)
    img = img.astype(np.uint8)

    # Webcam-like degradation.
    if rng.random() < 0.5:
        s = int(rng.integers(18, 40))
        img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    if rng.random() < 0.3:
        noise = rng.normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 80))])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return img
