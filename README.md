# Smart Workspace Assistant

A webcam assistant that watches your eyes while you work and tells you when to rest.
It classifies every eye as open or closed with a CNN, then turns that stream into
blink rate, PERCLOS (time with eyes closed), a 0-100 fatigue score and break reminders
(20-20-20 rule, micro-sleep alert). It runs live in the browser.

The engineering focus is not "I trained a CNN". It is **choosing the right model for
the job and proving it**: ResNet50 (baseline) vs MobileNetV3 on accuracy *and* CPU
latency, evaluated on people the model has never seen, exported to ONNX, and served
by a small FastAPI app without PyTorch.

## How it works

```
browser webcam --JPEG (320 px, ~8 fps)--> POST /api/predict
   YuNet face detector -> 2 eye-centre landmarks -> 2 grayscale eye crops
   ONNX Runtime CNN -> P(open) per eye -> averaged
   FatigueMonitor (per browser session) -> blinks, PERCLOS, score, reminders
<-- JSON: eye boxes, P(open), fatigue status
```

| Path | What it does |
|---|---|
| `swa/splits.py` | Parses MRL filenames; splits by **subject** so test people are never seen in training |
| `swa/data.py`, `swa/augment.py` | Dataset + augmentation, including webcam-like degradation to narrow the domain gap |
| `swa/preprocess.py` | The single preprocessing function used by training and serving |
| `swa/models.py`, `swa/train.py` | ResNet50 / MobileNetV3 transfer learning; test metrics + per-condition breakdown |
| `swa/export_onnx.py`, `swa/benchmark.py` | PyTorch -> ONNX with a parity check; CPU latency table |
| `swa/face.py`, `swa/classifier.py` | YuNet eye cropping; ONNX inference wrapper |
| `swa/fatigue.py` | Blink/PERCLOS/score/reminder logic (pure Python, unit-tested) |
| `swa/app.py`, `static/index.html` | FastAPI server and the browser demo |
| `tests/` | 22 unit/API tests, run in CI |

## Results

Fill this in from your own run (see below). Do not publish numbers you did not measure.

<!-- paste results/comparison.md here -->

Per-condition accuracy (glasses, lighting, reflections) is in `results/<arch>/metrics.json`.

## Quick start

```bash
git clone <your repo url> && cd smart-workspace-assistant
pip install -r requirements.txt
python -m swa.fetch_yunet                       # face detector, ~230 KB
```

### 1. Get the data
Download the **MRL Eye Dataset** (mrl.cs.vsb.cz/eyedataset, also mirrored on Kaggle) and
unzip it to `data/`. Files must keep their original names, e.g. `s0001_00123_0_1_1_0_1_02.png`.

### 2. Train and compare (use a GPU: a free Colab T4 works)
```bash
python -m swa.train --data-root data/mrlEyes_2018_01 --arch resnet50
python -m swa.train --data-root data/mrlEyes_2018_01 --arch mobilenet_v3_small
python -m swa.train --data-root data/mrlEyes_2018_01 --arch mobilenet_v3_large
# quick smoke test first: add --epochs 1 --max-per-split 2000
for a in resnet50 mobilenet_v3_small mobilenet_v3_large; do python -m swa.export_onnx --arch $a; done
python -m swa.benchmark --results-dir results --threads 1   # prints the table + which model to deploy
cp results/<winner>/model.onnx models/eye_state.onnx
```

### 3. Run the app
```bash
pip install -r requirements-app.txt
uvicorn swa.app:app --port 8000      # open http://localhost:8000
```

### Tests
```bash
pip install -r requirements-dev.txt && python -m pytest -q
```

## Deploy

The browser only allows camera access on `https://` pages (or `localhost`).

**Render (simplest).** New Web Service -> connect the GitHub repo -> Runtime: Docker ->
Health check path `/health`. Free instances sleep when idle, so the first load is slow.

**Hugging Face Spaces.** Create a Space with the Docker SDK, then push this repo to it.
The Space's `README.md` must start with this header (keep it on a separate branch so it
does not clutter GitHub):
```
---
title: Smart Workspace Assistant
sdk: docker
app_port: 7860
---
```
Open the direct `https://<user>-<space>.hf.space` URL; the embedded view can block the camera.

## Design decisions (what to say in an interview)

- **Subject-wise split.** Same-person images in train and test inflate accuracy; splitting by subject measures generalisation to new people.
- **Why not Haar eye detection.** It is trained on open eyes and misses closed ones, which would turn "eyes closed" into "no face". YuNet landmarks locate the eyes regardless of state.
- **Hysteresis in the fatigue logic.** Thresholds at 0.4/0.6 stop a noisy classifier near 0.5 from creating fake blinks.
- **One preprocessing function.** Training and serving share it, avoiding train/serve skew.
- **ONNX at serve time.** No PyTorch in production: small image, faster cold start.

## Limitations

- MRL images are near-infrared; webcams are not. Augmentation and CLAHE narrow the gap but do not remove it, so expect lower accuracy than the MRL test score, especially with glasses, strong reflections or low light.
- At about 8 frames per second, very fast blinks can be missed; PERCLOS is more reliable than the blink count.
- The fatigue score is a heuristic, not a medical or safety-certified measure. Do not use it for driving or any safety-critical decision.
- Eye crops are axis-aligned, so large head tilt degrades them. Only the largest face is tracked.
- Frames are sent to the server for analysis (in memory, never stored). For stricter privacy, run it locally.

## Resume bullets (fill in the blanks from YOUR results)

- Built a real-time eye-state and fatigue monitor; compared ResNet50 with MobileNetV3 and shipped the model that was within 1 point of the best test accuracy at __x__ lower CPU latency (__ ms vs __ ms per frame).
- Evaluated on __ unseen subjects with a subject-wise split to avoid identity leakage; reached __% test accuracy, with a per-condition failure analysis (glasses, lighting, reflections).
- Exported to ONNX and deployed a FastAPI + Docker service with a browser demo, 22 automated tests and CI.

## License
MIT
