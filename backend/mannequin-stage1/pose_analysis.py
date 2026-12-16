#!/usr/bin/env python3
"""In-memory MediaPipe CPU pose/segmentation analysis; accepts image bytes on stdin."""

import argparse
import io
import json

import sys
import warnings

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

from observable_ratios import extract_observable_ratios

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
    shoulder_y = midpoint(landmarks, 11, 12, "y") * mask_height
    hip_y = midpoint(landmarks, 23, 24, "y") * mask_height
    hip_visibility = point_confidence(landmarks, [23, 24])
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

    points = [
        (landmark.x, landmark.y)
        if landmark.visibility >= 0.2
        else None
        for landmark in landmarks
    ]
    world_points = [(point.x, point.y, point.z) for point in world]
    observable = extract_observable_ratios(
        mask > 0.25,
        points,
        point_indices={
            "shoulders": (11, 12),
            "elbows": (13, 14),
            "wrists": (15, 16),
            "arms": ((11, 13, 15), (12, 14, 16)),
            "hips": (23, 24),
            "knees": (25, 26),
            "ankles": (27, 28),
        },
        world=world_points,
        strip_arms=True,
    )

    landmark_quality = point_confidence(landmarks, [11, 12, 23, 24])
    segmentation_quality = clamp(float(np.mean(mask[y0:y1, x0:x1])))
    overall = clamp(0.55 * landmark_quality + 0.45 * segmentation_quality)

    ratios = {
        "shoulderToHip": observable["outerShoulderToHip"],
        "waistToHip": observable["outerWaistToHip"],
        "torsoToLeg": observable["torsoToLeg"],
        "relativeMassIndex": None,
    }
    features = {
        "torsoToLeg": observable["torsoToLeg"],
        "outerShoulderToHip": observable["outerShoulderToHip"],
        "outerWaistToHip": observable["outerWaistToHip"],
        "torsoMassIndex": observable["torsoMassIndex"],
    }
    return {
        "ratios": ratios,
        "features": features,
        "framing": framing,
        "poseQuality": round(landmark_quality, 4),
        "segmentationQuality": round(segmentation_quality, 4),
        "lowerBody": lower_body,
        "maskWidthToHeight": round((x1 - x0) / bbox_height, 5),
        "silhouetteWidths": {
            "shoulder": round(observable["shoulderWidthPx"] / observable["torsoLengthPx"], 5),
            "waist": round(observable["waistWidthPx"] / observable["torsoLengthPx"], 5)
                if observable["waistWidthPx"] is not None else None,
            "hip": round(observable["hipWidthPx"] / observable["torsoLengthPx"], 5),
            "thighToHip": round(observable["thighToHip"], 5) if observable["thighToHip"] else None,
        },
        "imageSize": {"width": mask_width, "height": mask_height},
        "framingEvidence": {
            "hipYRatio": round(hip_y_ratio, 4),
            "bodyHeightCoverage": round(body_height_coverage, 4),
            "hipVisibility": round(hip_visibility, 4),
            "kneeVisibility": round(knee_visibility, 4),
            "ankleVisibility": round(ankle_visibility, 4),
            "yawCorrection": observable["yawCorrection"],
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
