"""
ResNet50-based Eye State Classifier (Open / Closed)
Transfer learning with fine-tuning for binary classification.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import json
from datetime import datetime


# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 50
LR_BASE    = 1e-4
LR_FINETUNE = 1e-5
DROPOUT    = 0.5
NUM_CLASSES = 1          # sigmoid for binary
MODEL_DIR  = "models"
DATA_DIR   = "data/processed"
LOG_DIR    = "logs"


# ── Build model ─────────────────────────────────────────────────────────────
def build_model(freeze_base: bool = True) -> Model:
    """
    ResNet50 backbone + custom classification head.
    freeze_base=True  → only train head (phase 1)
    freeze_base=False → fine-tune last 30 layers (phase 2)
    """
    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )

    if freeze_base:
        base.trainable = False
    else:
        # Unfreeze last 30 layers for fine-tuning
        for layer in base.layers[:-30]:
            layer.trainable = False
        for layer in base.layers[-30:]:
            layer.trainable = True

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(DROPOUT)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(DROPOUT / 2)(x)
    output = Dense(NUM_CLASSES, activation="sigmoid", name="eye_state")(x)

    model = Model(inputs=base.input, outputs=output)
    return model


# ── Data generators ─────────────────────────────────────────────────────────
def get_generators(data_dir: str = DATA_DIR):
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2],
        validation_split=0.2,
    )
    val_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_aug.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True,
        seed=42,
    )
    val_gen = val_aug.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        seed=42,
    )
    return train_gen, val_gen


# ── Callbacks ────────────────────────────────────────────────────────────────
def get_callbacks(phase: int = 1):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
            min_delta=0.001,
        ),
        ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, f"eye_classifier_phase{phase}_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        TensorBoard(log_dir=os.path.join(LOG_DIR, f"phase{phase}_{ts}")),
    ]


# ── Training ─────────────────────────────────────────────────────────────────
def train():
    train_gen, val_gen = get_generators()
    print(f"Classes: {train_gen.class_indices}")   # {'closed': 0, 'open': 1}

    # ── Phase 1: train head only ──────────────────────────────────────────
    print("\n=== Phase 1: Training head (frozen backbone) ===")
    model = build_model(freeze_base=True)
    model.compile(
        optimizer=Adam(LR_BASE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=get_callbacks(phase=1),
    )
    best_p1 = max(h1.history["val_accuracy"])
    print(f"\nPhase 1 best val_accuracy: {best_p1:.4f}")

    # ── Phase 2: fine-tune last 30 layers ────────────────────────────────
    print("\n=== Phase 2: Fine-tuning last 30 layers ===")
    model = build_model(freeze_base=False)
    model.load_weights(os.path.join(MODEL_DIR, "eye_classifier_phase1_best.keras"))
    model.compile(
        optimizer=Adam(LR_FINETUNE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    h2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=get_callbacks(phase=2),
    )
    best_p2 = max(h2.history["val_accuracy"])
    print(f"\nPhase 2 best val_accuracy: {best_p2:.4f}")
    print(f"Improvement over phase 1 baseline: +{(best_p2 - best_p1)*100:.1f} pp")

    # Save final model + class map
    model.save(os.path.join(MODEL_DIR, "eye_classifier_final.keras"))
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump(train_gen.class_indices, f)

    _plot_history(h1, h2)
    return model


def _plot_history(h1, h2):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in zip(
        axes, ["accuracy", "loss"], ["Accuracy", "Loss"]
    ):
        for h, label in [(h1, "Phase 1"), (h2, "Phase 2")]:
            ax.plot(h.history[metric], label=f"{label} Train")
            ax.plot(h.history[f"val_{metric}"], linestyle="--", label=f"{label} Val")
        ax.set_title(title)
        ax.legend()
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/training_curves.png", dpi=150)
    print("Saved training curves → outputs/training_curves.png")


if __name__ == "__main__":
    train()
