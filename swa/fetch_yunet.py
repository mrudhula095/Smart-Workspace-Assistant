"""Download the YuNet face detector (about 230 KB) into models/.

Run once:  python -m swa.fetch_yunet     (the Dockerfile does this automatically)
YuNet is an OpenCV-Zoo model that returns the face box AND 5 landmarks, including both
eye centres. Eye centres are what let us crop the eyes even when they are CLOSED.
(OpenCV's old Haar eye cascade is trained on open eyes and often misses closed ones,
which would make "eyes closed" look like "no face". That is why we do not use it.)
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

NAME = "face_detection_yunet_2023mar.onnx"
URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + NAME,
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + NAME,
]
DEST = Path(__file__).resolve().parent.parent / "models" / NAME


def is_valid(path: Path) -> bool:
    # The repo stores this file with Git LFS; a failed fetch gives a tiny text pointer.
    return path.exists() and path.stat().st_size > 100_000 and not path.read_bytes()[:20].startswith(b"version https")


def main() -> int:
    if is_valid(DEST):
        print(f"already present: {DEST}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    for url in URLS:
        try:
            urllib.request.urlretrieve(url, DEST)
            if is_valid(DEST):
                print(f"downloaded {DEST} ({DEST.stat().st_size // 1024} KB)")
                return 0
        except Exception as exc:  # noqa: BLE001
            print(f"failed {url}: {exc}", file=sys.stderr)
    print("Could not download YuNet. Download it manually from opencv/opencv_zoo "
          f"and place it at {DEST}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
