CPU: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, onnxruntime 1.32.0, 1 thread(s), batch=2 (both eyes of one frame)

| Model | Params (M) | ONNX size (MB) | Test acc | Test F1 | p50 (ms) | p95 (ms) | Frames/s |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_small | 1.52 | 6.1 | 91.78% | 0.891 | 0.51 | 0.75 | 1836 |
| mobilenet_v3_large | 4.20 | 16.8 | 93.45% | 0.914 | 1.59 | 2.22 | 580 |
| resnet50 | 23.51 | 94.0 | 95.03% | 0.933 | 16.47 | 28.21 | 56 |

Selected: **resnet50** (fastest model within 1 point of the best test accuracy).
