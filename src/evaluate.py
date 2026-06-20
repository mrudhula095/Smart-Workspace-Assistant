"""
Evaluation script: confusion matrix, classification report,
ROC-AUC, and latency benchmark.
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator


MODEL_PATH = "models/eye_classifier_final.keras"
DATA_DIR   = "data/processed"
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
OUT_DIR    = "outputs"


def evaluate(model_path: str = MODEL_PATH, data_dir: str = DATA_DIR):
    os.makedirs(OUT_DIR, exist_ok=True)
    model = tf.keras.models.load_model(model_path)
    print("Model loaded.")

    gen = ImageDataGenerator(rescale=1.0/255).flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )

    # Predictions
    probs  = model.predict(gen, verbose=1).flatten()
    preds  = (probs >= 0.5).astype(int)
    labels = gen.classes
    class_names = list(gen.class_indices.keys())

    # Metrics
    print("\n── Classification Report ──────────────────")
    print(classification_report(labels, preds, target_names=class_names))
    auc = roc_auc_score(labels, probs)
    print(f"ROC-AUC: {auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
    print(f"Saved → {OUT_DIR}/confusion_matrix.png")

    # ROC curve
    fpr, tpr, _ = roc_curve(labels, probs)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax2.plot([0, 1], [0, 1], "k--")
    ax2.set(xlabel="FPR", ylabel="TPR", title="ROC Curve")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/roc_curve.png", dpi=150)
    print(f"Saved → {OUT_DIR}/roc_curve.png")

    # Latency benchmark (100 random single-frame inferences)
    dummy = np.random.rand(1, 224, 224, 3).astype(np.float32)
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        model.predict(dummy, verbose=0)
        times.append((time.perf_counter() - t0) * 1000)

    avg_ms = np.mean(times)
    p95_ms = np.percentile(times, 95)
    print(f"\nLatency (100 runs): avg={avg_ms:.1f}ms  p95={p95_ms:.1f}ms")
    sub100 = "✓" if p95_ms < 100 else "✗"
    print(f"Sub-100ms inference: {sub100} (p95={p95_ms:.1f}ms)")

    results = {
        "roc_auc":      round(auc, 4),
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
    }
    with open(f"{OUT_DIR}/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    evaluate()
