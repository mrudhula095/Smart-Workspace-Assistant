# Smart Workspace Assistant

A webcam-based assistant that monitors your eyes while you work and reminds you when to take a break.

It classifies each eye as open or closed using a CNN, then converts the predictions into blink rate, PERCLOS (percentage of time eyes remain closed), a 0–100 fatigue score, and break reminders.

The application runs live in the browser and supports sound alarms, spoken voice alerts ("You are about to fall asleep, please take a break"), and desktop notifications.

**Live Demo:** https://smart-workspace-assistant.onrender.com

> **Note:** The Render free tier sleeps when idle, so allow about a minute for the first load.

The engineering focus is not just training a CNN. It is choosing the right model for the job and proving it through performance evaluation: ResNet50 (baseline) vs MobileNetV3 on accuracy and CPU latency, evaluated on people the model has never seen, exported to ONNX, and served through a lightweight FastAPI application without PyTorch.

## How It Works

```text
Browser webcam --JPEG (320 px, ~8 fps)--> POST /api/predict
    YuNet face detector -> 2 eye-centre landmarks -> 2 grayscale eye crops
    ONNX Runtime CNN -> P(open) per eye -> averaged
    FatigueMonitor (per browser session) -> blinks, PERCLOS, score, reminders
<-- JSON: eye boxes, P(open), fatigue status
```

## Project Structure

| Path | Description |
|---|---|
| `swa/splits.py` | Parses MRL filenames and splits data by subject to prevent data leakage. |
| `swa/data.py`, `swa/augment.py` | Dataset loading and augmentation, including webcam-like degradation. |
| `swa/preprocess.py` | Shared preprocessing function for training and serving. |
| `swa/models.py`, `swa/train.py` | ResNet50 and MobileNetV3 transfer learning, test metrics and condition-wise evaluation. |
| `swa/export_onnx.py`, `swa/benchmark.py` | PyTorch-to-ONNX conversion, parity checks and CPU latency benchmarking. |
| `swa/face.py`, `swa/classifier.py` | YuNet eye cropping and ONNX inference wrapper. |
| `swa/fatigue.py` | Blink detection, PERCLOS, fatigue scoring and reminder logic. |
| `swa/app.py`, `static/index.html` | FastAPI backend and browser-based application with alerts. |
| `tests/` | 22 unit and API tests, executed through CI. |

## Model Evaluation and Results

Evaluated on 6 subjects never seen during training, using 7,190 test images and a subject-wise split:

- Training: 25 subjects
- Validation: 6 subjects
- Testing: 6 subjects

CPU latency was measured using ONNX Runtime with 1 thread and a batch size of 2 (both eyes of one frame).

| Model | Params (M) | ONNX Size (MB) | Test Accuracy | Test F1 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 1.52 | 6.1 | 91.78% | 0.891 | 0.51 | 0.75 |
| MobileNetV3-Large | 4.20 | 16.8 | 93.45% | 0.914 | 1.59 | 2.22 |
| ResNet50 | 23.51 | 94.0 | 95.03% | 0.933 | 16.47 | 28.21 |

**Deployed Model: MobileNetV3-Large**

ResNet50 achieves 1.6 percentage points higher accuracy but is approximately 10 times slower on CPU and 5.6 times larger.

MobileNetV3-Large was selected because it provides a better balance between accuracy, inference speed, model size and deployment constraints on a free-tier hosting environment. ResNet50 remains the accuracy reference.

### Performance Across Different Conditions

| Condition | Images | Accuracy |
|---|---:|---:|
| No glasses | 3,873 | 98.1% |
| Glasses | 3,317 | 88.1% |
| No reflections | 5,482 | 96.7% |
| Small reflections | 1,073 | 78.3% |
| Large reflections | 635 | 91.3% |

These results are indicative because only six subjects were included in the test set, and glasses and reflections can overlap.

On the test set:
- 8.0% of closed eyes were incorrectly classified as open.
- 3.9% of open eyes were incorrectly classified as closed.

Full evaluation metrics are available in `results/<arch>/metrics.json`.

## Quick Start

Clone the repository:

```bash
git clone https://github.com/mrudhula095/Smart-Workspace-Assistant.git
cd Smart-Workspace-Assistant
```

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the test suite:

```bash
python -m pytest -q
```

Download the YuNet face detector:

```bash
python -m swa.fetch_yunet
```

Start the FastAPI application:

```bash
uvicorn swa.app:app --port 8000
```

The deployed ONNX model, `models/eye_state.onnx`, is already included, so the application can run without training the model again.

**Live Application:** https://smart-workspace-assistant.onrender.com

## Reproducing the Training

### 1. Download the Dataset

Download the MRL Eye Dataset from:

https://mrl.cs.vsb.cz/eyedataset/

It is also available through Kaggle.

Extract the dataset into the `data/` directory. Preserve the original filenames, for example:

```text
s0001_00123_0_1_1_0_1_02.png
```

The training script automatically searches subfolders and creates subject-wise splits.

### 2. Train the Models

GPU training is recommended. A free Google Colab T4 GPU can be used.

Install training dependencies:

```bash
pip install -r requirements.txt
```

Train each architecture:

```bash
python -m swa.train --data-root data --arch resnet50

python -m swa.train --data-root data --arch mobilenet_v3_small

python -m swa.train --data-root data --arch mobilenet_v3_large
```

For a quick smoke test:

```bash
python -m swa.train --data-root data --arch mobilenet_v3_large --epochs 1 --max-per-split 2000
```

### 3. Export Models to ONNX

```bash
for a in resnet50 mobilenet_v3_small mobilenet_v3_large; do
    python -m swa.export_onnx --arch $a
done
```

### 4. Benchmark Performance

```bash
python -m swa.benchmark --results-dir results --threads 1
```

This generates accuracy and CPU latency comparisons.

### 5. Select the Deployed Model

```bash
cp results/mobilenet_v3_large/model.onnx models/eye_state.onnx
```

## Alert and Reminder System

The application provides multiple alerts to help users maintain healthy working habits.

- **Sound Alarm:** Repeating beeps when the eyes remain closed for 1.5 seconds or longer.
- **Voice Alerts:** Uses browser-based text-to-speech to announce warnings when fatigue is detected.
- **20-20-20 Rule:** Reminds users to look at something 20 feet away for 20 seconds every 20 minutes.
- **Fatigue Reminders:** Displays a break reminder when the fatigue score remains high.
- **Desktop Notifications:** Optional notifications when the browser tab is running in the background.

Each alert can be independently enabled or disabled using the checkboxes below the camera view.

For the best experience, keep the application open in its own browser window.

## Deployment

The application is deployed on **Render**.

**Live URL:** https://smart-workspace-assistant.onrender.com

Deployment configuration:

- Platform: Render
- Runtime: Docker
- Instance Type: Free
- Health Check Endpoint: `/health`
- Backend: FastAPI
- Inference: ONNX Runtime

The browser requires HTTPS or a secure local context to access the webcam.

The Render free tier automatically sleeps after 15 minutes of inactivity. Initial loading can take approximately one minute.

Free-tier instances also have limited CPU and memory resources, so the application may process fewer frames per second than when running locally.

After deployment, the `/health` endpoint should return:

```json
{
    "model_loaded": true
}
```

## Key Design Decisions

**1. Subject-Wise Data Splitting**

Images from the same person can be highly similar. Random image splitting can cause data leakage and artificially inflate accuracy. Subject-wise splitting ensures that test subjects are completely unseen during training.

**2. Why YuNet Instead of Haar Eye Detection?**

Traditional Haar eye detectors are primarily trained on open-eye patterns and can fail when eyes are closed. YuNet facial landmarks help locate eye regions regardless of eye state.

**3. Hysteresis in Fatigue Detection**

Two different thresholds (0.4 and 0.6) prevent noisy predictions near 0.5 from generating false blink events and unstable fatigue measurements.

**4. Shared Preprocessing**

The same preprocessing function is used during training and inference to prevent training-serving inconsistencies.

**5. ONNX for Production Inference**

Models are exported from PyTorch to ONNX and served using ONNX Runtime. This removes the need for PyTorch in production and reduces deployment overhead.

**6. Choosing a Smaller Model**

MobileNetV3-Large was selected over ResNet50 after comparing accuracy, latency and model size. The approximately 10x improvement in CPU inference speed makes it more suitable for resource-constrained deployment.

## Limitations

- The MRL dataset contains near-infrared images, whereas ordinary webcams use visible light. Augmentation and CLAHE help reduce this domain gap but cannot eliminate it.
- The reported accuracy is based on unseen MRL test subjects, not a large-scale webcam evaluation.
- Glasses and reflections remain challenging conditions.
- Approximately 8% of closed eyes are classified as open, potentially underestimating eye-closure duration.
- At approximately 8 FPS, very fast blinks can be missed. PERCLOS is more reliable than blink count.
- The fatigue score is heuristic and is not a medically validated or safety-certified measurement.
- The system should not be used for driving or other safety-critical decisions.
- Eye crops are axis-aligned, so large head tilts can reduce accuracy.
- Only the largest detected face is tracked.
- Webcam frames are sent to the server for analysis. They are processed in memory and are never stored. For stricter privacy, run the application locally.

## License

This project is licensed under the MIT License.
