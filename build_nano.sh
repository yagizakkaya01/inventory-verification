#!/bin/bash
set -e

echo "=== 1. YOLO11n TensorRT FP16 Motoru Derleniyor ==="
python3 scripts/build_engine.py best_nano.onnx best_nano.engine

echo ""
echo "=== 2. Engine Basariyla Uretildi! ==="
ls -lh best_nano.engine
