#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from fashn_vton.dwpose import DWposeDetector


def json_array(value):
    array = np.asarray(value)
    if not np.isfinite(array).all():
        raise ValueError("DWPose returned non-finite keypoint values")
    return array.tolist()


def main():
    parser = argparse.ArgumentParser(description="Precompute DWPose data for rendered mannequin fronts.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--weights-dir", required=True, type=Path)
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Bank directory does not exist: {args.input_dir}")
    if not (args.weights_dir / "yolox_l.onnx").is_file() or not (args.weights_dir / "dw-ll_ucoco_384.onnx").is_file():
        raise FileNotFoundError(f"Expected YOLOX and DWPose ONNX weights in {args.weights_dir}")

    detector = DWposeDetector(checkpoints_dir=str(args.weights_dir), device="cpu")
    bucket_dirs = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not bucket_dirs:
        raise ValueError(f"No rendered bucket directories found in {args.input_dir}")

    for bucket_dir in bucket_dirs:
        image_path = bucket_dir / "front_rgb.png"
        if not image_path.is_file():
            continue
        image = Image.open(image_path).convert("RGB")
        image_rgb = np.asarray(image)
        pose = detector(image_rgb[:, :, ::-1].copy())
        body = pose["bodies"]
        candidate = np.asarray(body["candidate"])
        subset = np.asarray(body["subset"])
        visible = int(np.count_nonzero(subset[0, :18] >= 0)) if len(subset) else 0
        if candidate.ndim != 2 or candidate.shape[0] < 18 or not len(subset) or visible < 13:
            raise RuntimeError(f"DWPose detected only {visible}/18 body joints for {bucket_dir.name}")

        payload = {
            "schemaVersion": "dwpose-keypoints/v1",
            "bucketId": bucket_dir.name,
            "image": {"file": "front_rgb.png", "width": image.width, "height": image.height},
            "coordinateSpace": "normalized_image_xy_0_to_1",
            "visibleBodyKeypoints": visible,
            "pose": {
                "bodies": {
                    "candidate": json_array(body["candidate"]),
                    "subset": json_array(body["subset"]),
                },
                "hands": json_array(pose.get("hands", [])),
                "faces": json_array(pose.get("faces", [])),
            },
        }
        output_path = bucket_dir / "front_dwpose.json"
        output_path.write_text(f"{json.dumps(payload, separators=(',', ':'))}\n")
        print(f"{bucket_dir.name}: DWPose {visible}/18 → {output_path}")


if __name__ == "__main__":
    main()
