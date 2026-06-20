"""
OpenCV preprocessing pipeline for eye images.
Handles face detection → eye ROI extraction → normalization.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


IMG_SIZE = (224, 224)

# Haarcascade paths (bundled with OpenCV)
FACE_CASCADE  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE_CASCADE   = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


# ── Single-frame preprocessing ───────────────────────────────────────────────
def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Full pipeline: BGR → grayscale detection → RGB crop → resize → normalize.
    Returns float32 array of shape (224, 224, 3) ready for ResNet50.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)                          # contrast normalisation

    # Try to isolate an eye ROI; fall back to centre crop of full frame
    eye_roi = _extract_eye_roi(frame, gray)
    if eye_roi is None:
        h, w = frame.shape[:2]
        m = min(h, w)
        y0, x0 = (h - m) // 2, (w - m) // 2
        eye_roi = frame[y0:y0+m, x0:x0+m]

    rgb   = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    normed  = resized.astype(np.float32) / 255.0
    return normed


def _extract_eye_roi(
    frame: np.ndarray,
    gray:  np.ndarray,
) -> Optional[np.ndarray]:
    """
    Detect face → detect eyes inside face ROI → return first eye crop.
    """
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    if not len(faces):
        return None

    # Pick largest face
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    face_gray  = gray[y:y+h, x:x+w]
    face_color = frame[y:y+h, x:x+w]

    eyes = EYE_CASCADE.detectMultiScale(
        face_gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
    )
    if not len(eyes):
        return None

    ex, ey, ew, eh = eyes[0]
    return face_color[ey:ey+eh, ex:ex+ew]


# ── Dataset preprocessing (MRL Eye Dataset) ─────────────────────────────────
def process_mrl_dataset(
    src_dir:  str,
    dest_dir: str,
    max_per_class: int = 6000,
) -> dict:
    """
    Walk the MRL Eye Dataset directory, classify images into open/closed
    based on directory naming conventions, apply preprocessing and save.

    MRL structure:
        s1/  s2/  ...  sN/
            open_eye/   or  1/   (open)
            close_eye/  or  0/   (closed)

    dest_dir/
        open/
        closed/

    Returns counts per class.
    """
    src  = Path(src_dir)
    dest = Path(dest_dir)
    (dest / "open").mkdir(parents=True, exist_ok=True)
    (dest / "closed").mkdir(parents=True, exist_ok=True)

    counts = {"open": 0, "closed": 0}

    for subject_dir in sorted(src.iterdir()):
        if not subject_dir.is_dir():
            continue
        for img_path in subject_dir.rglob("*.png"):
            label = _mrl_label(img_path)
            if label is None:
                continue
            if counts[label] >= max_per_class:
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            processed = _preprocess_eye_image(img)
            out_name  = f"{subject_dir.name}_{img_path.stem}.png"
            out_path  = dest / label / out_name
            cv2.imwrite(str(out_path), cv2.cvtColor(
                (processed * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            ))
            counts[label] += 1

    print(f"Processed: {counts}")
    return counts


def _mrl_label(path: Path) -> Optional[str]:
    """
    MRL Eye Dataset encodes state in the filename:
    Filename format: s{subject}_{img_id}_{state}_...
    state = 1 → open, state = 0 → closed
    Also handles folder-based layout (open_eye / close_eye).
    """
    parts = path.parts
    for part in parts:
        if "open" in part.lower():
            return "open"
        if "close" in part.lower() or "closed" in part.lower():
            return "closed"

    # Try filename convention: e.g. s1_001_1_... (4th token = state)
    stem_parts = path.stem.split("_")
    for tok in stem_parts:
        if tok == "1":
            return "open"
        if tok == "0":
            return "closed"
    return None


def _preprocess_eye_image(img: np.ndarray) -> np.ndarray:
    """Preprocess a single eye crop for dataset building."""
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray   = cv2.equalizeHist(gray)
    rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


# ── Visualisation helper ─────────────────────────────────────────────────────
def draw_eye_overlay(
    frame:      np.ndarray,
    eye_state:  str,
    confidence: float,
    alert:      bool = False,
) -> np.ndarray:
    """Draw state overlay on the live frame."""
    color = (0, 255, 0) if eye_state == "open" else (0, 0, 255)
    if alert:
        color = (0, 165, 255)   # orange for alert

    label = f"{eye_state.upper()}  {confidence*100:.1f}%"
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    if alert:
        cv2.putText(frame, "⚠ ATTENTION ALERT", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

    # Mini status bar
    h, w = frame.shape[:2]
    bar_color = color
    cv2.rectangle(frame, (0, h - 8), (int(w * confidence), h), bar_color, -1)

    return frame
