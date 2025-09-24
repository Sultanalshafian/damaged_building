#!/usr/bin/env python3
"""
Run object detection on an input image using a pretrained YOLOv8 model
and save the annotated image and a JSON file with detections.

Example:
  python detect_objects.py --image /path/to/image.jpg --out-dir outputs
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import List

import cv2
from ultralytics import YOLO


@dataclass
class Detection:
    class_name: str
    confidence: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 object detection on a single image")
    parser.add_argument("--image", required=True, help="Path to the input image file")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write results")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model weights path or name")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument(
        "--device",
        default=None,
        help="Device to run on, e.g. 'cpu', 'cuda', or '0'. Defaults to auto-detect",
    )
    parser.add_argument("--save-crops", action="store_true", help="Save cropped detections as images")
    return parser.parse_args()


def ensure_output_dir(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)


def save_json(detections: List[Detection], json_path: str) -> None:
    payload = {
        "num_detections": len(detections),
        "detections": [asdict(d) for d in detections],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()
    ensure_output_dir(args.out_dir)

    # Load model
    model = YOLO(args.model)

    # Run inference
    results = model.predict(
        source=args.image,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        verbose=False,
    )

    if len(results) == 0:
        raise RuntimeError("No results returned by the model.")

    result = results[0]
    names = result.names

    # Save annotated image
    annotated_bgr = result.plot()  # BGR format image
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    out_image_path = os.path.join(args.out_dir, f"{base_name}_detections.jpg")
    cv2.imwrite(out_image_path, annotated_bgr)

    # Optionally save crops
    if args.save_crops and result.boxes is not None:
        crops_dir = os.path.join(args.out_dir, f"{base_name}_crops")
        os.makedirs(crops_dir, exist_ok=True)
        for idx, box in enumerate(result.boxes):
            xyxy = box.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
            xmin, ymin, xmax, ymax = [int(v) for v in xyxy]
            img = cv2.imread(args.image)
            crop = img[ymin:ymax, xmin:xmax]
            cv2.imwrite(os.path.join(crops_dir, f"crop_{idx:03d}.jpg"), crop)

    # Build JSON detections
    detections: List[Detection] = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xmin, ymin, xmax, ymax = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(
                Detection(
                    class_name=names.get(cls_id, str(cls_id)),
                    confidence=conf,
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                )
            )

    json_path = os.path.join(args.out_dir, f"{base_name}_detections.json")
    save_json(detections, json_path)

    print(f"Saved annotated image to: {out_image_path}")
    print(f"Saved detections JSON to: {json_path}")


if __name__ == "__main__":
    main()

