"""ONNX Runtime wrapper: eye crops in, P(open) out. No PyTorch needed at serve time."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from .preprocess import preprocess_batch


class EyeStateClassifier:
    def __init__(self, onnx_path, threads: int = 1):
        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Train + export a model (see README) and copy it to models/eye_state.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self._sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name

    def predict_open(self, crops: list) -> np.ndarray:
        if not crops:
            return np.zeros(0, dtype=np.float32)
        logits = self._sess.run(None, {self._input: preprocess_batch(crops)})[0].reshape(-1)
        return 1.0 / (1.0 + np.exp(-logits))   # sigmoid
