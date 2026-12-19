"""Filename parsing and SUBJECT-WISE train/val/test splitting (pure Python).

MRL Eye files are named  s0001_00123_0_1_1_0_1_02.png  =
  subject_image_gender_glasses_eyeState_reflections_lighting_sensor
(eyeState: 0 = closed, 1 = open).

Why split by subject: the same person's eyes look alike across thousands of frames.
A random image-level split puts the same person in train AND test, so the test score
measures memorised faces instead of generalisation to new people. Splitting by
subject guarantees the model is tested on people it has never seen.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Optional

_SUBJECT = re.compile(r"s\d+")


def parse_mrl_name(path) -> Optional[dict]:
    parts = Path(path).stem.split("_")
    if len(parts) != 8 or not _SUBJECT.fullmatch(parts[0]):
        return None
    try:
        gender, glasses, eye_state, reflections, lighting = (int(p) for p in parts[2:7])
    except ValueError:
        return None
    if eye_state not in (0, 1):
        return None
    return {"subject": parts[0], "gender": gender, "glasses": glasses,
            "eye_state": eye_state, "reflections": reflections, "lighting": lighting}


def split_subjects(subjects, val_frac: float = 0.15, test_frac: float = 0.15,
                   seed: int = 42) -> dict[str, set]:
    subs = sorted(set(subjects))
    if len(subs) < 3:
        raise ValueError("need at least 3 subjects to make train/val/test splits")
    random.Random(seed).shuffle(subs)
    n_test = max(1, round(len(subs) * test_frac))
    n_val = max(1, round(len(subs) * val_frac))
    splits = {"test": set(subs[:n_test]),
              "val": set(subs[n_test:n_test + n_val]),
              "train": set(subs[n_test + n_val:])}
    assert_no_leakage(splits)
    return splits


def assert_no_leakage(splits: dict[str, set]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = splits[a] & splits[b]
            if overlap:
                raise AssertionError(f"subjects leak between {a} and {b}: {sorted(overlap)[:3]}")
