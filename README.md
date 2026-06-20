# Smart Workspace Assistant

> Real-time computer vision system for face detection and binary eye-state classification (open/closed) to monitor workspace attention levels.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-93%25-brightgreen)

---

## Overview

| Metric | Value |
|--------|-------|
| Inference latency | < 100ms (p95) |
| Webcam FPS | 24 FPS |
| Validation accuracy | **93%** |
| Training dataset | 12,000+ labeled eye images (MRL) |
| Alert threshold | 2-second sustained eye closure |

The system processes a live webcam feed, detects faces using Haar Cascades, extracts eye ROIs, and classifies each eye as **open** or **closed** using a fine-tuned **ResNet50** backbone. An alert fires if eyes remain closed for ≥ 2 continuous seconds.

---

## Architecture

```
Webcam (24 FPS)
    │
    ▼
OpenCV Face Detection (Haar Cascade)
    │
    ▼
Eye ROI Extraction
    │
    ▼
Preprocessing (resize 224×224, normalize, equalize)
    │
    ▼
ResNet50 + Custom Head (Transfer Learning)
    │
    ▼
Temporal Smoothing (5-frame rolling average)
    │
    ▼
Binary Classification: OPEN / CLOSED
    │
    ▼
Alert Engine (2s closure threshold)
```

---

## Dataset — MRL Eye Dataset

**Download:** http://mrl.cs.vsb.cz/eyedataset  
**Kaggle mirror:** https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset

The MRL Eye Dataset contains ~84,898 infrared eye images across 37 subjects with binary open/closed labels. We use 12,000+ images (6,000 per class) for balanced training.

### Dataset Preparation

```bash
# 1. Download & extract to:
#    data/raw/mrl/s1/, data/raw/mrl/s2/, ..., data/raw/mrl/sN/

# 2. Run preparation script
python scripts/prepare_mrl_dataset.py --max 6000
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/smart-workspace-assistant.git
cd smart-workspace-assistant

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Prepare dataset (see above)

# 5. Train
python src/model.py

# 6. Evaluate
python src/evaluate.py

# 7. Run live monitor
python src/inference.py
```

---

## Model Details

### Transfer Learning Strategy

**Phase 1 — Head Training (frozen backbone)**
- Freeze all ResNet50 layers
- Train custom head: `GAP → BN → Dense(512) → Dropout(0.5) → Dense(256) → Sigmoid`
- Optimizer: Adam (lr=1e-4)
- Early Stopping on val_accuracy (patience=7)

**Phase 2 — Fine-tuning (last 30 layers unfrozen)**
- Unfreeze last 30 ResNet50 layers
- Optimizer: Adam (lr=1e-5)
- Model Checkpoint saves best val_accuracy weights

**Result:** +9 pp improvement over baseline (84% → 93% val accuracy)

### Callbacks Used
- `EarlyStopping` — prevents overfitting, restores best weights
- `ModelCheckpoint` — saves best model per phase
- `ReduceLROnPlateau` — halves LR when val_loss plateaus

---

## Project Structure

```
smart-workspace-assistant/
├── src/
│   ├── model.py           # ResNet50 training pipeline (Phase 1 + 2)
│   ├── preprocessing.py   # OpenCV face/eye detection + normalization
│   ├── inference.py       # Real-time webcam monitor + alert engine
│   └── evaluate.py        # Confusion matrix, ROC, latency benchmark
├── scripts/
│   └── prepare_mrl_dataset.py   # MRL dataset → open/closed splits
├── tests/
│   ├── test_preprocessing.py
│   └── test_inference.py
├── data/
│   ├── raw/mrl/           # ← place MRL dataset here
│   └── processed/
│       ├── open/
│       └── closed/
├── models/                # Saved .keras model files
├── outputs/               # Training curves, confusion matrix, reports
├── requirements.txt
└── README.md
```

---

## Controls (Live Monitor)

| Key | Action |
|-----|--------|
| `q` | Quit + auto-save session report |
| `s` | Save session JSON report immediately |

Session reports are saved to `outputs/reports/session_<timestamp>.json` and include attention percentage, alert count, FPS, and latency stats.

---

## Results

```
Validation Accuracy : 93%
ROC-AUC             : ~0.97
Avg Inference       : ~45ms
p95 Inference       : <100ms
Live FPS            : 24
```

Training curves and confusion matrix are saved to `outputs/` after training.

---

## Tech Stack

- **Python** 3.9+
- **TensorFlow / Keras** — ResNet50 transfer learning
- **OpenCV** — face detection, ROI extraction, preprocessing
- **NumPy / scikit-learn** — metrics and evaluation
- **Matplotlib** — training visualizations

---

## License

MIT
