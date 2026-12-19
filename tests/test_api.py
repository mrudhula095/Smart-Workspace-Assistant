import cv2
import numpy as np
from fastapi.testclient import TestClient

from swa.app import create_app
from swa.face import Observation


class StubCropper:
    def detect(self, bgr):
        h, w = bgr.shape[:2]
        crop = np.full((30, 30), 128, np.uint8)
        return Observation([crop, crop], [(10, 10, 30, 30), (60, 10, 30, 30)], (w, h))


class NoFaceCropper:
    def detect(self, bgr):
        return None


class StubClassifier:
    def predict_open(self, crops):
        return np.full(len(crops), 0.9, np.float32)


def jpeg():
    img = np.random.randint(0, 255, (120, 160, 3), np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


SID = {"X-Session-Id": "test-session-1234"}


def test_predict_happy_path():
    c = TestClient(create_app(StubClassifier(), StubCropper()))
    r = c.post("/api/predict", content=jpeg(), headers=SID)
    assert r.status_code == 200
    body = r.json()
    assert body["face"] and abs(body["p_open"] - 0.9) < 1e-6 and len(body["eyes"]) == 2
    assert body["status"]["eyes_closed"] is False
    assert 0 <= body["eyes"][0]["x"] <= 1


def test_no_face_reports_not_present():
    c = TestClient(create_app(StubClassifier(), NoFaceCropper()))
    body = c.post("/api/predict", content=jpeg(), headers=SID).json()
    assert body["face"] is False and body["status"]["present"] is False


def test_validation_errors():
    c = TestClient(create_app(StubClassifier(), StubCropper()))
    assert c.post("/api/predict", content=jpeg()).status_code == 400            # no session id
    assert c.post("/api/predict", content=b"not an image", headers=SID).status_code == 400
    assert c.post("/api/predict", content=b"x" * 1_100_000, headers=SID).status_code == 413


def test_503_when_models_missing_and_health_degraded():
    c = TestClient(create_app())             # no models, lifespan not started
    assert c.post("/api/predict", content=jpeg(), headers=SID).status_code == 503
    assert c.get("/health").json()["status"] == "degraded"
