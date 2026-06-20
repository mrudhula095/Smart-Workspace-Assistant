"""
Tests for EyeStateMonitor inference logic (mocked model).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def monitor():
    """Create monitor with a mocked TF model."""
    with patch("inference.tf.keras.models.load_model") as mock_load:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.85]])  # default: open
        mock_load.return_value = mock_model
        from inference import EyeStateMonitor
        m = EyeStateMonitor.__new__(EyeStateMonitor)
        m.model          = mock_model
        m.camera_id      = 0
        m._prob_buffer   = __import__("collections").deque(maxlen=5)
        m._closed_since  = None
        m._alert_active  = False
        m._frame_count   = 0
        m._open_frames   = 0
        m._closed_frames = 0
        m._alert_events  = []
        m._latencies     = []
        m._session_start = __import__("time").time()
        return m


def _frame():
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


def test_open_eye_prediction(monitor):
    monitor.model.predict.return_value = np.array([[0.9]])
    result = monitor.predict_single(_frame())
    assert result["state"] == "open"
    assert result["confidence"] >= 0.5


def test_closed_eye_prediction(monitor):
    monitor.model.predict.return_value = np.array([[0.1]])
    # Fill smoothing buffer with closed predictions
    for _ in range(5):
        result = monitor.predict_single(_frame())
    assert result["state"] == "closed"


def test_frame_counts(monitor):
    monitor.model.predict.return_value = np.array([[0.9]])
    for _ in range(10):
        monitor.predict_single(_frame())
    assert monitor._frame_count == 10
    assert monitor._open_frames == 10
    assert monitor._closed_frames == 0


def test_alert_triggered_after_threshold(monitor):
    """Alert should fire after sustained closed frames exceeding 2s."""
    import time
    monitor.model.predict.return_value = np.array([[0.1]])

    # Fill smoothing buffer
    for _ in range(5):
        monitor._prob_buffer.append(0.1)

    # Simulate time passing
    monitor._closed_since = time.time() - 3.0   # 3s ago
    monitor._alert_active = False

    # Process one more frame
    result = monitor.predict_single(_frame())
    assert monitor._alert_active is True
    assert len(monitor._alert_events) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
