"""CPU latency benchmark + comparison table across all trained models.

    python -m swa.benchmark --results-dir results --threads 1

Measures what the live app actually does per frame: classify 2 eye crops (batch of 2)
with ONNX Runtime on CPU. Joins that with test accuracy from metrics.json and writes
results/comparison.md, a ready-made table for the README and your resume.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .preprocess import IMG_SIZE


def bench(path: Path, threads: int, batch: int, warmup: int = 50, iters: int = 300) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.randn(batch, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95)), "fps": float(1000 / t.mean()),
            "size_mb": path.stat().st_size / 1e6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2, help="2 = both eyes of one frame")
    args = ap.parse_args()

    rows = []
    for d in sorted(Path(args.results_dir).iterdir()):
        onnx_path, metrics_path = d / "model.onnx", d / "metrics.json"
        if not (onnx_path.exists() and metrics_path.exists()):
            continue
        m = json.loads(metrics_path.read_text())
        rows.append({"arch": m["arch"], "params_m": m["num_params"] / 1e6,
                     "acc": m["test"]["accuracy"], "f1": m["test"]["f1"],
                     **bench(onnx_path, args.threads, args.batch)})
    if not rows:
        raise SystemExit("nothing to compare: train and export at least one model first")

    header = (f"CPU: {platform.processor() or platform.machine()}, onnxruntime {ort.__version__}, "
              f"{args.threads} thread(s), batch={args.batch} (both eyes of one frame)")
    lines = [header, "",
             "| Model | Params (M) | ONNX size (MB) | Test acc | Test F1 | p50 (ms) | p95 (ms) | Frames/s |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["p50_ms"]):
        lines.append(f"| {r['arch']} | {r['params_m']:.2f} | {r['size_mb']:.1f} | {r['acc']*100:.2f}% | "
                     f"{r['f1']:.3f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.0f} |")
    best = max(r["acc"] for r in rows)
    # Decision rule: the fastest model within 1 accuracy point of the best one.
    pick = min((r for r in rows if r["acc"] >= best - 0.01), key=lambda r: r["p50_ms"])
    lines += ["", f"Selected: **{pick['arch']}** (fastest model within 1 point of the best test accuracy)."]
    text = "\n".join(lines)
    (Path(args.results_dir) / "comparison.md").write_text(text + "\n")
    (Path(args.results_dir) / "benchmarks.json").write_text(json.dumps(rows, indent=2))
    print(text)
    print(f"\nDeploy it with:  cp {args.results_dir}/{pick['arch']}/model.onnx models/eye_state.onnx")


if __name__ == "__main__":
    main()
