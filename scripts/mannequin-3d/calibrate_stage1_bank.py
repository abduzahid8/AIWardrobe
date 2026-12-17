#!/usr/bin/env python3
"""Calibrate Stage 1's observable feature vectors from the rendered 3D bank."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
STAGE1_DIR = ROOT / "backend" / "mannequin-stage1"
sys.path.insert(0, str(STAGE1_DIR))
from observable_ratios import FEATURE_KEYS, extract_observable_ratios  # noqa: E402


BODY_KEYPOINTS = {
    "shoulders": (2, 5),
    "elbows": (3, 6),
    "wrists": (4, 7),
    "hips": (8, 11),
    "knees": (9, 12),
    "ankles": (10, 13),
}


def mean_std(rows, key):
    values = np.asarray([row[key] for row in rows if row.get(key) is not None], dtype=float)
    if values.size == 0:
        return {"mean": None, "std": None}
    deviation = float(values.std())
    return {
        "mean": float(values.mean()),
        "std": max(deviation, 1e-6),
    }


def normalized_points(keypoints):
    if keypoints.get("schemaVersion") != "dwpose-keypoints/v1":
        raise ValueError("Unexpected DWPose keypoint schema")
    if keypoints.get("coordinateSpace") != "normalized_image_xy_0_to_1":
        raise ValueError("Unexpected DWPose coordinate space")
    candidate = keypoints["pose"]["bodies"]["candidate"]
    subset = keypoints["pose"]["bodies"]["subset"]
    if len(candidate) < 14 or not subset or len(subset[0]) < 14:
        raise ValueError("DWPose bank record is missing body joints")
    visibility = subset[0]
    return [
        candidate[index] if visibility[index] >= 0 else None
        for index in range(len(candidate))
    ]


def bucket_feature(bucket, bank_root):
    mask_path = (bank_root / bucket["id"] / "front_mask.png").resolve()
    pose_path = (bank_root / bucket["id"] / "front_dwpose.json").resolve()
    if bank_root.resolve() not in mask_path.parents or bank_root.resolve() not in pose_path.parents:
        raise ValueError(f"Bank asset path escaped the bank directory: {bucket['id']}")

    rgb = np.asarray(Image.open(mask_path).convert("RGB"))
    body_mask = (
        np.all(rgb == (0, 255, 0), axis=2) |
        np.all(rgb == (255, 255, 0), axis=2) |
        np.all(rgb == (0, 255, 255), axis=2)
    )
    keypoints = json.loads(pose_path.read_text())
    points = normalized_points(keypoints)
    features = extract_observable_ratios(
        body_mask,
        points,
        point_indices=BODY_KEYPOINTS,
        strip_arms=False,
    )
    return {key: features[key] for key in FEATURE_KEYS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-manifest", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.bank_manifest.resolve()
    bank_root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schemaVersion") != "mannequin-bank/v1" or manifest.get("complete") is not True:
        raise ValueError("Expected complete mannequin-bank/v1 source manifest")
    if len(manifest.get("buckets", [])) != 216:
        raise ValueError("Expected 216 rendered buckets for calibration")

    parameters = json.loads(args.parameters.read_text())
    records = {record["id"]: record for record in parameters.get("buckets", [])}
    if len(records) != 216:
        raise ValueError("Expected 216 exported bucket parameter records")

    calibrated = []
    for source_bucket in manifest["buckets"]:
        bucket_id = source_bucket.get("id") or source_bucket.get("bucketId")
        record = records.get(bucket_id)
        if not record or record["gender"] != source_bucket.get("gender"):
            raise ValueError(f"Missing or mismatched sanitized parameters for {bucket_id}")
        record["features"] = bucket_feature(source_bucket, bank_root)
        if any(not math.isfinite(record["features"][key]) for key in FEATURE_KEYS):
            raise ValueError(f"Non-finite bank calibration feature for {bucket_id}")
        calibrated.append(record)

    stats = {}
    for gender in ("male", "female"):
        gender_records = [record["features"] for record in calibrated if record["gender"] == gender]
        stats[gender] = {key: mean_std(gender_records, key) for key in FEATURE_KEYS}

    output = {
        "schemaVersion": "mannequin-bucket-parameters/v2",
        "sourceSchemaVersion": manifest["schemaVersion"],
        "sourceGeneratedAt": manifest.get("generatedAt"),
        "bucketCount": len(calibrated),
        "calibration": {
            "version": "bank-observable-ratios/v1",
            "byGender": stats,
        },
        "buckets": calibrated,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{json.dumps(output, indent=2)}\n")
    print(f"Calibrated {len(calibrated)} bank render feature vectors → {args.output}")


if __name__ == "__main__":
    main()
