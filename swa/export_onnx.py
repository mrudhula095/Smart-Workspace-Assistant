"""Convert a trained PyTorch checkpoint to ONNX and prove the two agree.

    python -m swa.export_onnx --arch mobilenet_v3_small

ONNX Runtime is lighter and usually faster on CPU than PyTorch, and the deployed web
app then needs no PyTorch at all (a small Docker image, fast cold starts).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .models import ARCHS, build_model
from .preprocess import IMG_SIZE


def export(arch: str, ckpt: Path, out_path: Path) -> float:
    model = build_model(arch, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kwargs = dict(input_names=["input"], output_names=["logit"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}})
    try:  # newer PyTorch versions default to a different exporter; pin the classic one
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **kwargs)

    # Parity check on a batch of 4 (also proves the batch axis is really dynamic).
    x = torch.randn(4, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff}")
    return diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    d = Path(args.results_dir) / args.arch
    diff = export(args.arch, d / "best.pt", d / "model.onnx")
    print(f"exported {d / 'model.onnx'} (max |torch - onnx| = {diff:.2e})")


if __name__ == "__main__":
    main()
