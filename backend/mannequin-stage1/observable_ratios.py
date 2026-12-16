"""Shared segmentation/keypoint measurements for people and the mannequin bank."""

import math

import numpy as np
from PIL import Image, ImageDraw


FEATURE_KEYS = (
    "torsoToLeg",
    "outerShoulderToHip",
    "outerWaistToHip",
    "torsoMassIndex",
)


def _point(points, index):
    if index >= len(points):
        return None
    point = points[index]
    if point is None or len(point) < 2:
        return None
    x, y = float(point[0]), float(point[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def _world_yaw_correction(world, left_index, right_index):
    if world is None or max(left_index, right_index) >= len(world):
        return 1.0
    left, right = world[left_index], world[right_index]
    dx = abs(float(left[0]) - float(right[0]))
    dz = abs(float(left[2]) - float(right[2]))
    if dx < 1e-5:
        return 1.25
    projected_fraction = dx / math.sqrt(dx * dx + dz * dz)
    return min(1.25, max(1.0, 1.0 / max(projected_fraction, 0.8)))


def _strip_arm_corridors(mask, points, arms, radius_px):
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    draw = ImageDraw.Draw(image)
    width = max(3, int(round(radius_px * 2)))
    for shoulder, elbow, wrist in arms:
        path = [_point(points, index) for index in (shoulder, elbow, wrist)]
        if any(point is None for point in path):
            continue
        pixel_path = [
            (int(round(x * mask.shape[1])), int(round(y * mask.shape[0])))
            for x, y in path
        ]
        draw.line(pixel_path, fill=0, width=width, joint="curve")
        for x, y in pixel_path:
            draw.ellipse((x - radius_px, y - radius_px, x + radius_px, y + radius_px), fill=0)
    return np.asarray(image) > 0


def _centered_width(mask, y_px, center_x_px):
    row_index = int(round(y_px))
    if row_index < 0 or row_index >= mask.shape[0]:
        return None
    xs = np.flatnonzero(mask[row_index])
    if xs.size == 0:
        return None
    groups = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
    center = int(round(center_x_px))
    group = min(
        (part for part in groups if part.size),
        key=lambda part: (
            0 if part[0] <= center <= part[-1] else min(abs(center - part[0]), abs(center - part[-1])),
            -part.size,
        ),
    )
    return float(group[-1] - group[0] + 1)


def _band_widths(mask, center_x, start_y, end_y, sample_count):
    if end_y <= start_y:
        return []
    values = []
    for y in np.linspace(start_y, end_y, sample_count):
        width = _centered_width(mask, y, center_x)
        if width is not None:
            values.append(width)
    return values


def extract_observable_ratios(
    person_mask,
    points,
    *,
    point_indices,
    world=None,
    strip_arms=False,
):
    """Measure arm-excluded silhouette ratios from normalized xy pose points."""
    mask = np.asarray(person_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("person_mask must be a two-dimensional array")
    height, width = mask.shape
    shoulders = [_point(points, index) for index in point_indices["shoulders"]]
    hips = [_point(points, index) for index in point_indices["hips"]]
    if any(point is None for point in shoulders + hips):
        raise ValueError("Shoulder and hip keypoints are required")

    shoulder_x = sum(point[0] for point in shoulders) / 2
    shoulder_y = sum(point[1] for point in shoulders) / 2
    hip_x = sum(point[0] for point in hips) / 2
    hip_y = sum(point[1] for point in hips) / 2
    torso_length_px = abs(hip_y - shoulder_y) * height
    if torso_length_px < 8:
        raise ValueError("Shoulder-to-hip pose span is too short")

    pixel_mask = mask.copy()
    if strip_arms and point_indices.get("arms"):
        pixel_mask = _strip_arm_corridors(
            pixel_mask,
            points,
            point_indices["arms"],
            radius_px=max(3, 0.035 * torso_length_px),
        )

    shoulder_rows = _band_widths(
        pixel_mask,
        shoulder_x * width,
        shoulder_y * height + 0.025 * torso_length_px,
        shoulder_y * height + 0.13 * torso_length_px,
        9,
    )
    waist_rows = _band_widths(
        pixel_mask,
        (shoulder_x + hip_x) * 0.5 * width,
        min(shoulder_y, hip_y) * height + 0.55 * torso_length_px,
        min(shoulder_y, hip_y) * height + 0.70 * torso_length_px,
        13,
    )
    hip_rows = _band_widths(
        pixel_mask,
        hip_x * width,
        hip_y * height + 0.05 * torso_length_px,
        hip_y * height + 0.15 * torso_length_px,
        9,
    )

    if not shoulder_rows or not hip_rows:
        raise ValueError("Shoulder or outer-hip silhouette band is not visible")
    shoulder_width = float(np.median(shoulder_rows))
    hip_width = float(max(hip_rows))
    waist_width = float(min(waist_rows)) if waist_rows else None

    shoulder_correction = _world_yaw_correction(
        world, *point_indices["shoulders"]
    )
    hip_correction = _world_yaw_correction(world, *point_indices["hips"])
    corrected_shoulder = shoulder_width * shoulder_correction
    corrected_hip = hip_width * hip_correction
    outer_shoulder_to_hip = corrected_shoulder / corrected_hip
    outer_waist_to_hip = (
        waist_width * hip_correction / corrected_hip if waist_width is not None else None
    )

    torso_top = int(max(0, min(height, round(min(shoulder_y, hip_y) * height))))
    torso_bottom = int(max(0, min(height, round(max(shoulder_y, hip_y) * height))))
    torso_area = int(np.count_nonzero(pixel_mask[torso_top:torso_bottom]))
    torso_mass_index = torso_area / max(torso_length_px * torso_length_px, 1.0)

    torso_to_leg = None
    knees = [_point(points, index) for index in point_indices.get("knees", [])]
    ankles = [_point(points, index) for index in point_indices.get("ankles", [])]
    if all(point is not None for point in knees + ankles):
        knee_y = sum(point[1] for point in knees) / len(knees)
        ankle_y = sum(point[1] for point in ankles) / len(ankles)
        upper_leg = abs(knee_y - hip_y)
        lower_leg = abs(ankle_y - knee_y)
        if upper_leg + lower_leg > 1e-4:
            torso_to_leg = abs(hip_y - shoulder_y) / ((upper_leg + lower_leg) / 2)

    thigh_rows = _band_widths(
        pixel_mask,
        hip_x * width,
        hip_y * height + 0.25 * torso_length_px,
        hip_y * height + 0.45 * torso_length_px,
        9,
    )
    thigh_to_hip = float(max(thigh_rows)) / hip_width if thigh_rows else None

    return {
        "torsoToLeg": torso_to_leg,
        "outerShoulderToHip": outer_shoulder_to_hip,
        "outerWaistToHip": outer_waist_to_hip,
        "torsoMassIndex": torso_mass_index,
        "shoulderWidthPx": shoulder_width,
        "waistWidthPx": waist_width,
        "hipWidthPx": hip_width,
        "thighToHip": thigh_to_hip,
        "torsoLengthPx": torso_length_px,
        "yawCorrection": {
            "shoulder": shoulder_correction,
            "hip": hip_correction,
        },
    }
