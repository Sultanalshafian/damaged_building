## Object Detection (YOLOv8) — Quick Start

This repo contains a small script to run object detection on an image using a pretrained YOLOv8 model and save both an annotated image and a JSON file with detections.

### 1) Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If you have a CUDA GPU and drivers installed, PyTorch will use it automatically; otherwise it will run on CPU.

### 2) Put your image

Save your image somewhere, e.g. `input.jpg` in the project root.

### 3) Run detection

```bash
python detect_objects.py --image input.jpg --out-dir outputs
```

Options:

- `--model` (default `yolov8n.pt`): choose another YOLOv8 weights file, e.g. `yolov8s.pt`.
- `--conf` (default `0.25`): confidence threshold.
- `--iou` (default `0.45`): NMS IoU threshold.
- `--device`: `cpu`, `cuda`, or GPU index like `0`.
- `--save-crops`: also save cropped detections.

### 4) Outputs

Files are written under `outputs/`:

- Annotated image: `<name>_detections.jpg`
- JSON with detections: `<name>_detections.json`

### Notes

- Models are downloaded automatically on first run by Ultralytics.
- To process multiple images, loop externally or extend the script to accept globs/directories.

