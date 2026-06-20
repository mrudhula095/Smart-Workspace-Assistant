"""
MRL Eye Dataset preparation script.

MRL Eye Dataset: http://mrl.cs.vsb.cz/eyedataset
Total images: ~84,898 eye images (open + closed)

Usage:
    1. Download the dataset from http://mrl.cs.vsb.cz/eyedataset
    2. Extract to data/raw/mrl/
    3. Run: python scripts/prepare_mrl_dataset.py

The script will:
    - Walk subject directories (s1..sN)
    - Classify images as open (label=1) or closed (label=0)
    - Apply OpenCV preprocessing (resize, normalize, equalize)
    - Balance and split into data/processed/{open,closed}/
    - Print final counts and class balance
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm
import argparse

from preprocessing import process_mrl_dataset, IMG_SIZE


def verify_dataset(data_dir: str) -> dict:
    """Verify processed dataset counts and sample images."""
    data = Path(data_dir)
    counts = {}
    for cls in ["open", "closed"]:
        imgs = list((data / cls).glob("*.png"))
        counts[cls] = len(imgs)
        print(f"  {cls}: {len(imgs)} images")

    total = sum(counts.values())
    if total == 0:
        print("⚠  No images found. Check your data/raw/mrl/ path.")
    else:
        balance = min(counts.values()) / max(counts.values()) * 100
        print(f"  Total: {total} | Balance ratio: {balance:.1f}%")
        if balance < 80:
            print("  ⚠  Class imbalance detected — consider augmentation or resampling.")
        else:
            print("  ✓ Dataset is well-balanced.")
    return counts


def create_sample_grid(data_dir: str, output_path: str = "outputs/sample_grid.png"):
    """Create a visual grid of sample images for quick sanity-check."""
    data   = Path(data_dir)
    imgs   = []
    labels = []

    for cls, label in [("open", "OPEN"), ("closed", "CLOSED")]:
        paths = sorted((data / cls).glob("*.png"))[:8]
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                img = cv2.resize(img, (112, 112))
                cv2.putText(img, label, (4, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0) if cls == "open" else (0, 0, 255), 1)
                imgs.append(img)

    if not imgs:
        print("No sample images to display.")
        return

    row1 = np.hstack(imgs[:8])
    row2 = np.hstack(imgs[8:16]) if len(imgs) > 8 else row1
    grid = np.vstack([row1, row2])

    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite(output_path, grid)
    print(f"Sample grid saved → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare MRL Eye Dataset")
    parser.add_argument("--src",  default="data/raw/mrl",       help="Raw MRL dataset path")
    parser.add_argument("--dest", default="data/processed",     help="Output path")
    parser.add_argument("--max",  type=int, default=6000,        help="Max images per class")
    args = parser.parse_args()

    if not Path(args.src).exists():
        print(f"""
ERROR: Source directory not found: {args.src}

Download the MRL Eye Dataset:
  URL: http://mrl.cs.vsb.cz/eyedataset
  Mirror: https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset

Extract it so the structure is:
  data/raw/mrl/
    s1/
    s2/
    ...
    sN/

Then re-run this script.
""")
        sys.exit(1)

    print(f"Processing MRL Eye Dataset: {args.src} → {args.dest}")
    print(f"Max per class: {args.max}")

    counts = process_mrl_dataset(
        src_dir        = args.src,
        dest_dir       = args.dest,
        max_per_class  = args.max,
    )

    print("\n── Dataset Summary ──────────────────────────")
    verify_dataset(args.dest)
    create_sample_grid(args.dest)
    print("\nDone! Ready to train. Run:")
    print("  python src/model.py")


if __name__ == "__main__":
    main()
