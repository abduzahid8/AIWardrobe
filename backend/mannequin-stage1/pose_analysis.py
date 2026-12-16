#!/usr/bin/env python3
"""In-memory MediaPipe CPU pose/segmentation analysis; accepts image bytes on stdin."""

import argparse
import io
import json
import math
import sys
import warnings

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 20_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)


def clamp(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, float(value)))


def point_confidence(landmarks, indices):
    return sum(
        clamp(getattr(landmarks[index], "visibility", 0.0))
        for index in indices
    ) / len(indices)


def midpoint(landmarks, left, right, attribute="x"):
    return (getattr(landmarks[left], attribute) + getattr(landmarks[right], attribute)) / 2.0


def mask_bbox(mask):
    ys, xs = np.where(mask > 0.25)
    if len(xs) < 500:
        raise ValueError("Person segmentation mask is too small")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def row_width(mask, y, center_x):
    height = mask.shape[0]
    y = max(0, min(height - 1, int(round(y))))
    row = mask[y] > 0.25
    positions = np.flatnonzero(row)
    if positions.size == 0:
        return None

    splits = np.split(positions, np.where(np.diff(positions) > 1)[0] + 1)
    segment = min(
        (part for part in splits if part.size),
        key=lambda part: (abs(float(part.mean()) - center_x), -part.size),
    )
    return float(segment[-1] - segment[0] + 1)


def averaged_band_width(mask, y, center_x, bbox_height):
    widths = [
        row_width(mask, y + offset * bbox_height, center_x)
        for offset in (-0.018, 0.0, 0.018)
    ]
    valid = [width for width in widths if width is not None]
    return sum(valid) / len(valid) if valid else None


def world_distance(left, right):
    return math.sqrt(
        (left.x - right.x) ** 2 +
        (left.y - right.y) ** 2 +
        (left.z - right.z) ** 2
    )


def analyze(image_bytes, model_path):
    with Image.open(io.BytesIO(image_bytes)) as opened:
        if opened.width * opened.height > 20_000_000:
            raise ValueError("Image dimensions exceed the Stage 1 limit")
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb))

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
        output_segmentation_masks=True,
    )
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(image)

    if not result.pose_landmarks or not result.segmentation_masks:
        raise ValueError("No person pose and segmentation detected")

    landmarks = result.pose_landmarks[0]
    world = result.pose_world_landmarks[0]
    mask = result.segmentation_masks[0].numpy_view()
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = np.asarray(mask)

    x0, y0, x1, y1 = mask_bbox(mask)
    mask_height, mask_width = mask.shape
    bbox_height = max(1, y1 - y0)
    shoulder_center_x = midpoint(landmarks, 11, 12) * mask_width
    hip_center_x = midpoint(landmarks, 23, 24) * mask_width
    shoulder_y = midpoint(landmarks, 11, 12, "y") * mask_height
    hip_y = midpoint(landmarks, 23, 24, "y") * mask_height

    shoulder_width_px = averaged_band_width(mask, shoulder_y, shoulder_center_x, bbox_height)
    hip_visibility = point_confidence(landmarks, [23, 24])
    waist_y = hip_y - 0.12 * bbox_height
    waist_width_px = averaged_band_width(mask, waist_y, hip_center_x, bbox_height)
    hip_width_px = averaged_band_width(mask, hip_y, hip_center_x, bbox_height) if hip_visibility >= 0.45 else None
    shoulder_width = shoulder_width_px / bbox_height if shoulder_width_px else None
    waist_width = waist_width_px / bbox_height if waist_width_px else None
    hip_width = hip_width_px / bbox_height if hip_width_px else None

    knee_visibility = point_confidence(landmarks, [25, 26])
    ankle_visibility = point_confidence(landmarks, [27, 28])
    lower_body = (
        "high" if hip_visibility >= 0.65 and knee_visibility >= 0.65 and ankle_visibility >= 0.65
        else "medium" if hip_visibility >= 0.5 and knee_visibility >= 0.45
        else "low"
    )
    hip_y_ratio = hip_y / mask_height
    body_height_coverage = bbox_height / mask_height
    if hip_visibility < 0.45 or (lower_body == "low" and hip_y_ratio >= 0.85):
        framing = "upper_body"
    elif body_height_coverage > 0.78 and hip_y_ratio < 0.78:
        framing = "full_body"
    elif ankle_visibility >= 0.55 and body_height_coverage > 0.65:
        framing = "full_body"
    elif body_height_coverage > 0.65 and hip_y_ratio >= 0.78:
        framing = "three_quarter_body"
    else:
        framing = "three_quarter_body"

    shoulder_to_hip = shoulder_width_px / hip_width_px if shoulder_width_px and hip_width_px else None
    if waist_width_px and hip_width_px and waist_width_px <= hip_width_px * 1.5 and lower_body != "low":
        waist_to_hip = waist_width_px / hip_width_px
    else:
        waist_to_hip = None
    relative_mass = (
        clamp(((waist_width + hip_width) / 2.0 - 0.12) / 0.25)
        if waist_width is not None and hip_width is not None and lower_body != "low"
        else None
    )

    torso_to_leg = None
    if hip_visibility >= 0.45 and knee_visibility >= 0.45 and ankle_visibility >= 0.45:
        shoulder_world_y = midpoint(world, 11, 12, "y")
        hip_world_y = midpoint(world, 23, 24, "y")
        knee_world_y = (world[25].y + world[26].y) / 2.0
        ankle_world_y = (world[27].y + world[28].y) / 2.0
        torso_length = abs(hip_world_y - shoulder_world_y)
        leg_length = (abs(knee_world_y - hip_world_y) + abs(ankle_world_y - knee_world_y)) / 2.0
        if leg_length > 1e-4:
            torso_to_leg = torso_length / leg_length

    landmark_quality = point_confidence(landmarks, [11, 12, 23, 24])
    segmentation_quality = clamp(float(np.mean(mask[y0:y1, x0:x1])))
    overall = clamp(0.55 * landmark_quality + 0.45 * segmentation_quality)

    ratios = {
        "shoulderToHip": shoulder_to_hip,
        "waistToHip": waist_to_hip,
        "torsoToLeg": torso_to_leg,
        "relativeMassIndex": relative_mass,
    }
    return {
        "ratios": ratios,
        "framing": framing,
        "poseQuality": round(landmark_quality, 4),
        "segmentationQuality": round(segmentation_quality, 4),
        "lowerBody": lower_body,
        "maskWidthToHeight": round((x1 - x0) / bbox_height, 5),
        "silhouetteWidths": {
            "shoulder": round(shoulder_width, 5),
            "waist": round(waist_width, 5) if waist_width else None,
            "hip": round(hip_width, 5) if hip_width else None,
        },
        "imageSize": {"width": mask_width, "height": mask_height},
        "framingEvidence": {
            "hipYRatio": round(hip_y_ratio, 4),
            "bodyHeightCoverage": round(body_height_coverage, 4),
            "hipVisibility": round(hip_visibility, 4),
            "kneeVisibility": round(knee_visibility, 4),
            "ankleVisibility": round(ankle_visibility, 4),
        },
        "unknowns": [
            note for note, unavailable in [
                ("Lower-body proportions are uncertain because the legs are cropped or occluded.", lower_body == "low"),
                ("Relative mass index is a silhouette fit signal, not BMI or a medical measurement.", True),
                ("Clothing and pose can obscure the underlying body silhouette.", True),
                ("Single-photo body measurements are not calibrated for tailoring.", True),
            ] if unavailable
        ],
        "confidence": {"overall": round(overall, 4), "lowerBody": lower_body},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    try:
        image_bytes = sys.stdin.buffer.read()
        if not image_bytes:
            raise ValueError("No image bytes received")
        sys.stdout.write(json.dumps(analyze(image_bytes, args.model), separators=(",", ":")))
    except Exception as error:  # Fail explicitly without echoing image data or paths.
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
