"""Unit tests for preprocessing pipeline."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from preprocessing import preprocess_frame, _preprocess_eye_image, IMG_SIZE


def _dummy_frame(h=480, w=640):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def test_preprocess_frame_shape():
    frame = _dummy_frame()
    out = preprocess_frame(frame)
    assert out.shape == (*IMG_SIZE, 3), f"Expected {(*IMG_SIZE, 3)}, got {out.shape}"


def test_preprocess_frame_normalized():
    frame = _dummy_frame()
    out = preprocess_frame(frame)
    assert out.min() >= 0.0 and out.max() <= 1.0, "Output not in [0, 1]"


def test_preprocess_frame_dtype():
    frame = _dummy_frame()
    out = preprocess_frame(frame)
    assert out.dtype == np.float32


def test_preprocess_eye_image():
    img = _dummy_frame(100, 100)
    out = _preprocess_eye_image(img)
    assert out.shape == (*IMG_SIZE, 3)
    assert out.dtype == np.float32


def test_preprocess_small_frame():
    """Should not crash on very small frames."""
    frame = _dummy_frame(64, 64)
    out = preprocess_frame(frame)
    assert out.shape == (*IMG_SIZE, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
