"""In-memory MediaPipe CPU pose extraction for Personal Photo mode, auto garment type, and /derive."""

import io
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

STAGE1_DIR = Path(os.environ.get("STAGE1_DIR", "/opt/aiwardrobe/stage1"))
if not STAGE1_DIR.is_dir():
    STAGE1_DIR = Path(__file__).resolve().parent.parent / "mannequin-stage1"

MEDIAPIPE_MODEL_PATH = os.environ.get(
    "MEDIAPIPE_MODEL_PATH",
    "/opt/aiwardrobe/models/pose_landmarker_heavy.task",
)
BUCKET_PARAMS_PATH = STAGE1_DIR / "bucket_parameters.json"

# MediaPipe Pose 33 -> OpenPose 18 mapping
# OpenPose 18: 0:Nose, 1:Neck, 2:RShoulder, 3:RElbow, 4:RWrist, 5:LShoulder, 6:LElbow, 7:LWrist,
#              8:RHip, 9:RKnee, 10:RAnkle, 11:LHip, 12:LKnee, 13:LAnkle, 14:REye, 15:LEye, 16:REar, 17:LEar
_MP_TO_OPENPOSE = {
    0: 0,
    2: 12,
    3: 14,
    4: 16,
    5: 11,
    6: 13,
    7: 15,
    8: 24,
    9: 26,
    10: 28,
    11: 23,
    12: 25,
    13: 27,
    14: 5,
    15: 2,
    16: 8,
    17: 7,
}


def _detect_landmarks(image_bytes: bytes, model_path: str = MEDIAPIPE_MODEL_PATH):
    import mediapipe as mp

    with Image.open(io.BytesIO(image_bytes)) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        if rgb.width > 1024 or rgb.height > 1024:
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        w, h = rgb.size
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb))

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
        output_segmentation_masks=False,
    )
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None, (w, h)
    return result.pose_landmarks[0], (w, h)


def extract_dwpose_from_image(
    image_bytes: bytes,
    bucket_id: str = "personal",
    model_path: str = MEDIAPIPE_MODEL_PATH,
    min_visible: int = 13,
) -> dict:
    """Extract dwpose-keypoints/v1 (OpenPose-18) from raw image bytes in memory."""
    landmarks, (w, h) = _detect_landmarks(image_bytes, model_path=model_path)
    if landmarks is None:
        raise ValueError("No person pose detected in photo")

    candidate = []
    subset_row = []
    visible_count = 0

    for op_idx in range(18):
        if op_idx == 1:
            l_sh, r_sh = landmarks[11], landmarks[12]
            vis = min(float(getattr(l_sh, "visibility", 0.0)), float(getattr(r_sh, "visibility", 0.0)))
            x = (float(l_sh.x) + float(r_sh.x)) * 0.5
            y = (float(l_sh.y) + float(r_sh.y)) * 0.5
        else:
            lm = landmarks[_MP_TO_OPENPOSE[op_idx]]
            vis = float(getattr(lm, "visibility", 0.0))
            x, y = float(lm.x), float(lm.y)

        if vis >= 0.25 and math.isfinite(x) and math.isfinite(y):
            candidate.append([max(0.0, min(1.0, x)), max(0.0, min(1.0, y)), round(vis, 4), op_idx])
            subset_row.append(float(op_idx))
            visible_count += 1
        else:
            candidate.append([0.0, 0.0, 0.0, op_idx])
            subset_row.append(-1.0)

    if visible_count < min_visible:
        raise ValueError(f"Only {visible_count}/18 body keypoints detected; full or 3/4 body photo required")

    return {
        "schemaVersion": "dwpose-keypoints/v1",
        "bucketId": bucket_id,
        "image": {"file": "front_rgb.png", "width": w, "height": h},
        "coordinateSpace": "normalized_image_xy_0_to_1",
        "visibleBodyKeypoints": visible_count,
        "pose": {
            "bodies": {"candidate": candidate, "subset": [subset_row]},
            "hands": [],
            "faces": [],
        },
    }


def classify_garment_photo_type(image_bytes: bytes, model_path: str = MEDIAPIPE_MODEL_PATH) -> tuple[str, dict | None]:
    """Detect whether a garment image shows a person ('model') or is a product shot ('flat-lay')."""
    landmarks, (w, h) = _detect_landmarks(image_bytes, model_path=model_path)
    if landmarks is None:
        return "flat-lay", None
    upper_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24]
    visible_upper = sum(
        1 for idx in upper_indices if float(getattr(landmarks[idx], "visibility", 0.0)) >= 0.45
    )
    if visible_upper < 6:
        return "flat-lay", None
    try:
        dwpose = extract_dwpose_from_image(image_bytes, bucket_id="garment", model_path=model_path, min_visible=6)
        return "model", dwpose["pose"]
    except ValueError:
        return "flat-lay", None


def _derive_body_type(relative_mass_index, shoulder_to_hip, waist_to_hip, gender_cal=None):
    sh_stats = (gender_cal or {}).get("outerShoulderToHip") or {}
    wa_stats = (gender_cal or {}).get("outerWaistToHip") or {}
    if (
        isinstance(shoulder_to_hip, (int, float))
        and math.isfinite(shoulder_to_hip)
        and isinstance(waist_to_hip, (int, float))
        and math.isfinite(waist_to_hip)
        and sh_stats.get("std", 0) > 0
        and wa_stats.get("std", 0) > 0
    ):
        sh_z = (shoulder_to_hip - sh_stats["mean"]) / sh_stats["std"]
        wa_z = (waist_to_hip - wa_stats["mean"]) / wa_stats["std"]
        if sh_z >= 0.5 and wa_z <= -0.5:
            return "hourglass"
        if sh_z <= -0.5 and wa_z <= -0.3:
            return "pear"
    if isinstance(relative_mass_index, (int, float)) and math.isfinite(relative_mass_index):
        if relative_mass_index < 0.24:
            return "ectomorph"
        if relative_mass_index < 0.48:
            return "average"
        if relative_mass_index < 0.72:
            return "mesomorph"
        return "endomorph"
    return "average"


def _choose_height_tier(framing: str, lower_body: str, height_cm, parameter_data: dict) -> tuple[int, bool]:
    if lower_body == "low" or framing != "full_body" or not isinstance(height_cm, (int, float)) or not math.isfinite(height_cm):
        return 1, True
    tiers = {}
    ref_heights = []
    for bucket in parameter_data["buckets"]:
        m = re.match(r"^[mf]_h([0-2])_", bucket["id"])
        scale = (bucket.get("deform") or {}).get("heightScale")
        if m and isinstance(scale, (int, float)) and math.isfinite(scale):
            tier = int(m.group(1))
            tiers.setdefault(tier, []).append(scale)
            bh = (bucket.get("bounds") or {}).get("height")
            if tier == 1 and isinstance(bh, (int, float)) and scale > 0:
                ref_heights.append(bh / scale * 100.0)
    if not ref_heights or not tiers:
        return 1, True
    ref_heights.sort()
    ref_height_cm = ref_heights[len(ref_heights) // 2]
    target_scale = height_cm / ref_height_cm
    best_tier = 1
    best_diff = float("inf")
    for tier, scales in tiers.items():
        scales.sort()
        med = scales[len(scales) // 2]
        diff = abs(med - target_scale)
        if diff < best_diff:
            best_diff = diff
            best_tier = tier
    return best_tier, False


def derive_body_spec(
    image_bytes: bytes,
    gender_model: str,
    height_cm: float | None = None,
    model_path: str = MEDIAPIPE_MODEL_PATH,
    params_path: Path = BUCKET_PARAMS_PATH,
) -> dict:
    """Run Stage 1 MediaPipe CPU analysis + bucket mapping in memory (retainSourcePhoto=False)."""
    if gender_model not in ("male", "female"):
        raise ValueError("genderModel must be male or female")

    if str(STAGE1_DIR) not in sys.path:
        sys.path.insert(0, str(STAGE1_DIR))
    from pose_analysis import analyze

    observation = analyze(image_bytes, model_path)
    parameter_data = json.loads(Path(params_path).read_text())

    features = {k: v for k, v in (observation.get("features") or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
    height_tier, height_fallback = _choose_height_tier(
        observation["framing"],
        observation["lowerBody"],
        height_cm,
        parameter_data,
    )
    prefix = f"{gender_model[0]}_h{height_tier}_"
    candidates = [b for b in parameter_data["buckets"] if b["id"].startswith(prefix)]
    cal_by_gender = parameter_data["calibration"]["byGender"][gender_model]

    ranked = []
    for bucket in candidates:
        sq_sum = 0.0
        total_w = 0
        for key in ("torsoToLeg", "outerShoulderToHip", "outerWaistToHip", "torsoMassIndex"):
            val = features.get(key)
            b_val = (bucket.get("features") or {}).get(key)
            std = (cal_by_gender.get(key) or {}).get("std", 0.0)
            if isinstance(val, (int, float)) and isinstance(b_val, (int, float)) and std > 1e-8:
                z = (val - b_val) / std
                sq_sum += z * z
                total_w += 1
        if total_w > 0:
            ranked.append((math.sqrt(sq_sum / total_w), bucket))
    ranked.sort(key=lambda item: (item[0], item[1]["id"]))
    if not ranked:
        raise ValueError("No comparable calibrated buckets for detected features")

    best_dist, best_bucket = ranked[0]
    mass_stats = cal_by_gender["torsoMassIndex"]
    mass_z = (features["torsoMassIndex"] - mass_stats["mean"]) / mass_stats["std"] if "torsoMassIndex" in features and mass_stats["std"] > 0 else 0.0
    relative_mass_index = round(1.0 / (1.0 + math.exp(-mass_z / 1.7)), 4)

    shape_reliable = observation["framing"] == "full_body" and observation["lowerBody"] != "low"
    body_type = _derive_body_type(
        relative_mass_index,
        features.get("outerShoulderToHip") if shape_reliable else None,
        features.get("outerWaistToHip") if shape_reliable else None,
        cal_by_gender,
    )
    unknowns = list(observation.get("unknowns") or [])
    if height_fallback and not any("height tier" in u for u in unknowns):
        unknowns.append("Height tier uses neutral h1 because physical height is unavailable or lower-body framing is incomplete")

    valid_height = float(height_cm) if isinstance(height_cm, (int, float)) and math.isfinite(height_cm) and 80 <= height_cm <= 250 else None

    return {
        "version": "3d_v1",
        "source": "mediapipe_cpu",
        "genderModel": gender_model,
        "bodyType": body_type,
        "ratios": {
            "shoulderToHip": observation["ratios"].get("shoulderToHip"),
            "waistToHip": observation["ratios"].get("waistToHip"),
            "torsoToLeg": observation["ratios"].get("torsoToLeg"),
            "relativeMassIndex": relative_mass_index,
        },
        "estimatedMeasurementsCm": {
            "heightCm": valid_height,
            "shoulderWidthCm": None,
            "chestCm": None,
            "waistCm": None,
            "hipsCm": None,
            "inseamCm": None,
        },
        "framing": observation["framing"],
        "confidence": observation["confidence"],
        "mannequinBucketId": best_bucket["id"],
        "retainSourcePhoto": False,
        "unknowns": unknowns,
        "mannequinViews": {
            "frontUrl": None,
            "left34Url": None,
            "right34Url": None,
        },
    }
