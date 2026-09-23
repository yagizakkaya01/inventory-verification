# Inventory / State Verification System (Edge AI)

A fixed camera watches a defined work area, detects a small set of objects, and
verifies the **state** of the scene against an expected configuration:

- **missing part** — an expected object is not present
- **wrong order** — objects present but in the wrong left-to-right sequence
- **wrong combination** — an unexpected / duplicate object

Output per confirmed frame window: `OK` or a typed error.

> Internship project at Heysem AI. All objects in the demo are **toy / replica
> models** (~10–15 cm plastic) — no real firearms are involved.

## Demo

▶️ **https://www.youtube.com/watch?v=sU56IWzHs5M**

![verdicts](docs/images/verdicts.jpg)

<sub>Detector output + verdict, one frame per scenario. Boxes are the fine-tuned
YOLO11s; the banner is the state layer's decision.</sub>

## Architecture

Two layers:

| Layer | Responsibility | Tech |
|-------|----------------|------|
| **Detection** | Per-frame object detection (+ a second same-class overlap pass on top of NMS) | YOLO11s, transfer-learning fine-tune (Ultralytics) |
| **State logic** | Temporal smoothing (N-frame consistency) → finite state machine → compare vs expected layout → `OK` / typed error | Plain Python |

```
OAK-D frame
  → YOLO11s detector          (tufek / tabanca / sarjor + boxes)
  → SceneReading              (left→right class sequence, same-class dedup)
  → TemporalSmoother          (reading must hold N of last W frames)
  → Verifier                  (vs expected [tufek, tabanca, sarjor])
  → StateMachine              (emits only confirmed OK↔ERROR transitions)
  → overlay + log
```

Two runtimes share this design:

| | Desktop (dev / demo) | Jetson Nano (edge) |
|---|---|---|
| Entry point | `src/pipeline/run.py` | `src/pipeline/run_jetson.py` |
| Detector | YOLO11s via Ultralytics (PyTorch) | YOLO11n **TensorRT FP16** engine via `src/detection/trt_detector.py` |
| Python | 3.11 | 3.6 (JetPack 4.6.4 system Python) |
| Dependencies | PyTorch, Ultralytics | TensorRT, PyCUDA, OpenCV, NumPy — no PyTorch / Ultralytics |

The Jetson path is self-contained: preprocessing (`cv2.dnn.blobFromImage`),
box decode and NMS (`cv2.dnn.NMSBoxes`) run without Ultralytics, and the state
layer is re-implemented Python-3.6-compatible inside `run_jetson.py`.

## Results

**Detection** — held-out test set (45 images, never seen in training):

| class | AP@50 | precision | recall |
|-------|------:|----------:|-------:|
| tabanca | 0.99 | 0.99 | 1.00 |
| sarjor  | 0.92 | 0.92 | 0.88 |
| tufek   | 0.90 | 0.93 | 0.63¹ |
| **all** | **0.94** | 0.95 | 0.84 |

¹ recall is measured at the F1-optimal threshold; at the pipeline's operating
confidence (0.30) the rifle is found in 38/38 test frames.

**Inference:** 3.5 ms/frame on an RTX 4070 Laptop GPU (~285 FPS raw model).

**Model variants** — same dataset and test split:

| model | used on | test mAP@50 | mAP@50-95 | tufek | tabanca | sarjor |
|-------|---------|------------:|----------:|------:|--------:|-------:|
| YOLO11s | desktop | **0.94** | 0.79 | 0.90 | 0.99 | 0.92 |
| YOLO11n | Jetson Nano (FP16) | 0.89 | 0.77 | 0.75 | 0.99 | 0.91 |

YOLO11n (`configs/train_nano.yaml`, 150 epochs) is the smaller variant sized
for the Nano's 128-core Maxwell GPU; the accuracy cost falls almost entirely on
the rifle class. Numbers are the PyTorch FP32 weights; FP16 engine accuracy and
on-device FPS are still to be recorded in `benchmarks/results/`.

**System level** (`scripts/eval_system.py`, detector + verifier on the raw
captures): **OK-vs-error 97.8%**, exact verdict type 85.9%. The gap is the
open-set case — a foreign object not in the class set is flagged as an anomaly
but not classified as `wrong_combination` specifically.

## Dataset

452 images captured with the OAK-D (`scripts/capture.py`), labelled in
**[Label Studio](https://github.com/HumanSignal/label-studio)** with a bootstrap
loop: ~50 frames by hand → train a small model → `scripts/ls_prelabel.py`
pre-annotates the rest in Label Studio → review the pre-filled boxes. Split per
scenario in capture-timestamp order so continuous-capture bursts don't leak
between train and test. Full workflow: [docs/labeling.md](docs/labeling.md).

Dataset + trained weights: **[dataset-v1 release][rel]**. Details:
[docs/dataset.md](docs/dataset.md).

[rel]: https://github.com/yagizakkaya01/inventory-verification/releases/tag/dataset-v1

## Run it

```powershell
# setup (once)
.\scripts\setup_env.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# download dataset-v1, unpack into data/datasets/inventory/, put the weights at
# models/checkpoints/inventory-yolo11s/weights/best.pt

# train (optional — weights are in the release)
python -m src.detection.train --config configs\train.yaml

# live, from an OAK-D
python -m src.pipeline.run --config configs\pipeline.yaml

# offline check on the captured images
python -m scripts.eval_system --split test
```

`configs/pipeline.yaml` sets the source, model, smoothing window and the
expected layout.

## Jetson Nano deployment (JetPack 4.6.4, TensorRT FP16)

Target: Jetson Nano Developer Kit (P3450) — JetPack 4.6.4 / L4T 32.7.4, CUDA
10.2, TensorRT 8.2, system Python 3.6. The model runs as a **TensorRT FP16**
engine; no PyTorch or Ultralytics is installed on the device. The OAK-D goes
into one of the Nano's USB 3.0 (Type-A) ports.

**On the PC** — export the YOLO11n weights to ONNX (engines are built on the
target, so only the `.onnx` is copied over):

```powershell
python -m src.detection.train --config configs\train_nano.yaml   # optional, trains YOLO11n
python -m src.edge.export_onnx --weights <yolo11n-run>\weights\best.pt --simplify
# copy the result to the repo root on the Jetson as best_nano.onnx
```

**On the Jetson:**

```bash
git clone https://github.com/yagizakkaya01/inventory-verification.git
cd inventory-verification
bash scripts/setup_jetson.sh      # apt deps, requirements-jetson.txt, OAK-D udev rule

# 1. build the FP16 engine on the Nano's GPU (5–15 min)
bash build_nano.sh                # = python3 scripts/build_engine.py best_nano.onnx best_nano.engine

# 2. run the live pipeline
python3 -m src.pipeline.run_jetson --config configs/jetson_nano.yaml
#   --no-window  for headless runs
```

| file | purpose |
|------|---------|
| `scripts/build_engine.py` | ONNX → TensorRT engine with the TRT 8.2 Python API, FP16 flag, 2 GB workspace |
| `configs/jetson_nano.yaml` | runtime config: YOLO11n engine, 640×640 OAK-D input, conf 0.35 |
| `configs/jetson.yaml` | same pipeline with the larger YOLO11s engine (1280×720 input) |
| `requirements-jetson.txt` | Python 3.6 runtime deps (OpenCV, NumPy, PyYAML, DepthAI, PyCUDA) |
| `install_pycuda.sh` | builds PyCUDA against JetPack's CUDA and persists the CUDA paths in `~/.bashrc` — use if `pip3 install pycuda` fails in the setup script |
| `fix_camera.sh` | reapplies the OAK-D udev rule and checks the camera is visible to DepthAI |

`trtexec --onnx=... --saveEngine=... --fp16` produces an equivalent engine if
you prefer the TensorRT CLI.

## Depth (OAK-D stereo) — explored, not used

`scripts/depth_probe.py` captures RGB + stereo depth aligned to RGB and samples
the median depth inside each detection box. Finding: passive stereo returns
**no depth on the small, dark, low-texture replica objects** — they show up as
holes in the depth map — while the white work surface is measured fine. Depth
is therefore useful for locating the surface plane / ROI, not for the objects
themselves, and the pipeline stays RGB-only.

## Repository layout

```
configs/     dataset / training / runtime YAML
src/
  detection/ YOLO wrapper + training entrypoint · trt_detector.py (Jetson, no Ultralytics)
  state/     temporal smoothing · verifier · state machine
  pipeline/  run.py (desktop) · run_jetson.py (Jetson, Python 3.6) · camera sources
  edge/      ONNX / TensorRT / OAK-D blob export
  utils/     typed config
scripts/     capture, Label Studio bootstrap loop, dataset build, system eval,
             build_engine.py + setup_jetson.sh (Jetson), depth_probe.py
benchmarks/  FPS / latency harness
tests/       state-logic unit tests
docs/        plan · setup · scenarios · metrics · dataset · labeling
build_nano.sh, install_pycuda.sh, fix_camera.sh   Jetson helpers
requirements-jetson.txt                           Jetson runtime deps
```

## Status / next

- [x] Data collection, labelling, detector (test mAP@50 0.94)
- [x] Temporal smoothing + state machine + verifier, real-time loop
- [x] Jetson Nano deployment path — YOLO11n, native TensorRT **FP16**, Python 3.6,
      no PyTorch / Ultralytics on the device
- [x] OAK-D stereo depth explored (not usable on the objects — see above)
- [ ] On-device FPS / latency and FP16-engine mAP in `benchmarks/results/`
- [ ] OAK-D `.blob` (inference on the camera's Myriad X)
- [ ] Open-set handling for unexpected objects

Timeline and design notes: [docs/plan.md](docs/plan.md),
[docs/scenarios.md](docs/scenarios.md), [docs/metrics.md](docs/metrics.md).

## Built with

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) — detector
- [Label Studio](https://github.com/HumanSignal/label-studio) (HumanSignal) —
  annotation; the bootstrap loop in [docs/labeling.md](docs/labeling.md) drives
  it from `scripts/`
- [DepthAI](https://github.com/luxonis/depthai) (Luxonis) — OAK-D camera
- NVIDIA TensorRT · PyCUDA — Jetson Nano FP16 inference
- OpenCV · PyTorch
