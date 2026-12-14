#!/bin/bash
# Download the pretrained YOLOv5n (COCO, 80 classes) ONNX export from the
# official Ultralytics release into models/ and convert it so OpenCV 4.5/4.6
# can load it. The weights are not part of this repository (Ultralytics
# publishes them under AGPL-3.0).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
URL=https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx
if [ ! -f models/yolov5n_fp16.onnx ]; then
  curl -fL --retry 3 -o models/yolov5n_fp16.onnx.part "$URL"
  mv models/yolov5n_fp16.onnx.part models/yolov5n_fp16.onnx
fi
python3 scripts/prepare_yolov5_onnx.py models/yolov5n_fp16.onnx models/yolov5n.onnx
ls -l models/
