"""FastAPI server: serves the demo page and classifies webcam frames.

Flow per frame:  browser JPEG -> POST /api/predict -> YuNet finds eyes -> ONNX model
says open/closed -> FatigueMonitor (one per browser session) updates -> JSON back.

Privacy: frames are decoded in memory, analysed and discarded. Nothing is written to
disk or logged. Per-session fatigue state lives in RAM and expires after 10 minutes.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from .fatigue import FatigueMonitor

log = logging.getLogger("swa")
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("SWA_MODEL_PATH", ROOT / "models" / "eye_state.onnx"))
YUNET_PATH = Path(os.getenv("SWA_YUNET_PATH", ROOT / "models" / "face_detection_yunet_2023mar.onnx"))
MAX_BYTES = 1_000_000          # one 320x240 JPEG is ~15 KB; reject anything absurd
SESSION_TTL_S, MAX_SESSIONS = 600, 200
_SID = re.compile(r"[A-Za-z0-9-]{8,64}")


class SessionStore:
    """In-memory map session_id -> (FatigueMonitor, lock, last_seen) with expiry."""

    def __init__(self):
        self._data, self._lock = {}, threading.Lock()

    def get(self, sid: str):
        now = time.monotonic()
        with self._lock:
            for k in [k for k, v in self._data.items() if now - v[2] > SESSION_TTL_S]:
                del self._data[k]
            if sid not in self._data and len(self._data) >= MAX_SESSIONS:
                raise HTTPException(503, "server is busy, try again later")
            mon, lock, _ = self._data.get(sid, (FatigueMonitor(), threading.Lock(), now))
            self._data[sid] = (mon, lock, now)
            return mon, lock


def create_app(classifier=None, cropper=None) -> FastAPI:
    holder = {"classifier": classifier, "cropper": cropper}
    sessions = SessionStore()

    @asynccontextmanager
    async def lifespan(_app):
        if holder["cropper"] is None:
            try:
                from .face import FaceEyeCropper
                holder["cropper"] = FaceEyeCropper(YUNET_PATH)
            except Exception as exc:  # noqa: BLE001
                log.error("face detector not loaded: %s", exc)
        if holder["classifier"] is None:
            try:
                from .classifier import EyeStateClassifier
                holder["classifier"] = EyeStateClassifier(MODEL_PATH)
            except Exception as exc:  # noqa: BLE001
                log.error("eye-state model not loaded: %s", exc)
        yield

    app = FastAPI(title="Smart Workspace Assistant", lifespan=lifespan)

    def process(sid: str, body: bytes) -> dict:
        t0 = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "could not decode image (send a JPEG or PNG)")
        monitor, lock = sessions.get(sid)
        obs = holder["cropper"].detect(frame)
        eyes, p_open = [], None
        if obs is not None:
            probs = holder["classifier"].predict_open(obs.crops)
            p_open = float(np.mean(probs))      # average both eyes: robust to one bad crop
            fw, fh = obs.frame_size
            eyes = [{"x": x / fw, "y": y / fh, "w": bw / fw, "h": bh / fh, "p_open": float(p)}
                    for (x, y, bw, bh), p in zip(obs.boxes, probs)]
        with lock:   # one client's frames are sequential, but never trust that
            status = monitor.update(time.monotonic(), p_open)
        return {"face": obs is not None, "p_open": p_open, "eyes": eyes,
                "status": status.to_dict(), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    @app.post("/api/predict")
    async def predict(request: Request):
        sid = request.headers.get("x-session-id", "")
        if not _SID.fullmatch(sid):
            raise HTTPException(400, "missing or invalid X-Session-Id header")
        if int(request.headers.get("content-length", 0) or 0) > MAX_BYTES:
            raise HTTPException(413, "image too large")
        body = await request.body()
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "image too large")
        if holder["cropper"] is None or holder["classifier"] is None:
            raise HTTPException(503, "model not loaded on the server (see server logs / README)")
        result = await run_in_threadpool(process, sid, body)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/health")
    def health():
        ready = holder["cropper"] is not None and holder["classifier"] is not None
        return {"status": "ok" if ready else "degraded", "model_loaded": ready}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    return app


app = create_app()
