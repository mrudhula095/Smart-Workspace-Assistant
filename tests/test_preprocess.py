import numpy as np
import pytest

from swa.augment import random_augment
from swa.preprocess import IMG_SIZE, preprocess_batch, preprocess_gray


def test_preprocess_shape_dtype_and_range():
    x = preprocess_gray(np.random.randint(0, 255, (47, 80), np.uint8))
    assert x.shape == (3, IMG_SIZE, IMG_SIZE) and x.dtype == np.float32
    assert -3 < x.min() and x.max() < 3


def test_preprocess_rejects_color_input():
    with pytest.raises(ValueError):
        preprocess_gray(np.zeros((10, 10, 3), np.uint8))


def test_empty_batch_and_augment_keep_shape():
    assert preprocess_batch([]).shape == (0, 3, IMG_SIZE, IMG_SIZE)
    img = np.random.randint(0, 255, (80, 80), np.uint8)
    out = random_augment(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
