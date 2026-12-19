"""PyTorch dataset over the MRL Eye images (used only for training/evaluation)."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import random_augment
from .preprocess import preprocess_gray
from .splits import parse_mrl_name, split_subjects

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def scan_mrl(root) -> list[dict]:
    """Walk `root`, keep files whose names parse as MRL names. label: open=1, closed=0."""
    items, skipped = [], 0
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        meta = parse_mrl_name(p)
        if meta is None:
            skipped += 1
            continue
        items.append({"path": str(p), "label": meta["eye_state"], "meta": meta})
    if not items:
        raise FileNotFoundError(
            f"No MRL-style images found under {root}. Files must be named like "
            "s0001_00123_0_1_1_0_1_02.png (original MRL Eye naming).")
    if skipped:
        print(f"[data] skipped {skipped} files with non-MRL names")
    return items


def build_splits(root, val_frac=0.15, test_frac=0.15, seed=42, max_per_split=None):
    items = scan_mrl(root)
    by_subject = split_subjects({it["meta"]["subject"] for it in items}, val_frac, test_frac, seed)
    subject_to_split = {s: name for name, subs in by_subject.items() for s in subs}
    out = {"train": [], "val": [], "test": []}
    for it in items:
        out[subject_to_split[it["meta"]["subject"]]].append(it)
    if max_per_split:  # quick smoke-test runs on a small random subset
        rng = random.Random(seed)
        out = {k: rng.sample(v, min(len(v), max_per_split)) for k, v in out.items()}
    subjects = {k: sorted(v) for k, v in by_subject.items()}
    return out, subjects


class MRLEyes(Dataset):
    def __init__(self, items: list[dict], train: bool):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"could not read {it['path']}")
        if self.train:
            img = random_augment(img)
        x = torch.from_numpy(preprocess_gray(img))
        return x, torch.tensor(float(it["label"]), dtype=torch.float32)
