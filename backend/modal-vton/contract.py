from __future__ import annotations

import base64
import binascii
import io
import math
import re
import uuid

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

BUCKET_ID_RE = re.compile(r"^m_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
SUPPORTED_CATEGORIES = {"bottoms", "tops", "layer", "shoes", "one-pieces"}
SUPPORTED_PHOTO_TYPES = {"flat-lay", "model", "auto"}
SUPPORTED_ANGLES = {"front", "left34", "side", "back"}
SUPPORTED_FIT_INTENTS = {"auto", "slim", "regular", "relaxed", "oversized"}
SUPPORTED_TUCK_POLICIES = {"auto", "tucked", "untucked"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

MASK_BACKGROUND = 0
MASK_HEAD_LOCK = 1
MASK_TORSO = 2
MASK_ARMS = 3
MASK_PELVIS_BRIEFS = 4
MASK_LEGS = 5
MASK_FEET = 6


class ContractError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def decode_image(value, field, *, bg_color=(255, 255, 255), max_dim=None, pad_ratio=False, preserve_alpha=False):
    if not isinstance(value, str) or not value:
        raise ContractError(f"{field} must be a base64-encoded image")
    if value.startswith("data:"):
        comma = value.find(",")
        if comma == -1:
            raise ContractError(f"{field} is not valid base64")
        value = value[comma + 1 :]
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ContractError(f"{field} is not valid base64") from exc
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ContractError(f"{field} is empty or exceeds the 8 MiB limit")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in IMAGE_FORMATS:
                raise ContractError(f"{field} must be JPEG, PNG, or WebP")
            if image.width > MAX_IMAGE_DIMENSION or image.height > MAX_IMAGE_DIMENSION:
                raise ContractError(f"{field} dimensions exceed 4096 pixels")
            image.load()
            image = ImageOps.exif_transpose(image)
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if preserve_alpha and has_alpha:
                out = image.convert("RGBA")
            elif has_alpha:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, bg_color)
                background.paste(rgba, mask=rgba.getchannel("A"))
                out = background
            else:
                out = image.convert("RGB")
            if max_dim and (out.width > max_dim or out.height > max_dim):
                out.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            if pad_ratio:
                out = pad_garment_aspect(out)
            return out
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ContractError(f"{field} is not a readable image") from exc


def pad_garment_aspect(image: Image.Image, target_ratio=0.75, bg_color=(244, 245, 247)) -> Image.Image:
    """Pad extreme aspect-ratio garments onto a neutral #F4F5F7 studio canvas with 8% margin."""
    w, h = image.size
    ratio = w / max(1, h)
    if 0.62 <= ratio <= 0.88:
        return image
    if ratio > 0.88:
        # Wide garment: fit width with 8% margin, expand height to 3:4
        canvas_w = int(round(w / 0.84))
        canvas_h = int(round(canvas_w / target_ratio))
    else:
        # Tall garment: fit height with 8% margin, expand width to 3:4
        canvas_h = int(round(h / 0.84))
        canvas_w = int(round(canvas_h * target_ratio))
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    canvas.paste(image, ((canvas_w - w) // 2, (canvas_h - h) // 2))
    return canvas


def decode_mask(value, expected_size, field="personMaskBase64"):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ContractError(f"{field} must be a base64-encoded PNG")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ContractError(f"{field} is not valid base64") from exc
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ContractError(f"{field} is empty or exceeds the 8 MiB limit")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise ContractError(f"{field} must be a PNG")
            if img.size != expected_size:
                raise ContractError(f"{field} dimensions do not match personImageBase64")
            return np.asarray(img.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ContractError(f"{field} is not a readable PNG") from exc


def validate_dwpose(value, bucket_id):
    if not isinstance(value, dict) or value.get("schemaVersion") != "dwpose-keypoints/v1":
        raise ContractError("precomputedDwpose must use dwpose-keypoints/v1")
    if value.get("bucketId") != bucket_id:
        raise ContractError("precomputedDwpose bucketId does not match mannequinBucketId")
    if value.get("coordinateSpace") != "normalized_image_xy_0_to_1":
        raise ContractError("precomputedDwpose coordinateSpace is unsupported")
    image = value.get("image")
    if not isinstance(image, dict) or not isinstance(image.get("file"), str):
        raise ContractError("precomputedDwpose must describe the person image")
    width, height = image.get("width"), image.get("height")
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or isinstance(height, bool)
        or width <= 0
        or height <= 0
    ):
        raise ContractError("precomputedDwpose image dimensions are invalid")
    pose = value.get("pose")
    bodies = pose.get("bodies") if isinstance(pose, dict) else None
    candidate = bodies.get("candidate") if isinstance(bodies, dict) else None
    subset = bodies.get("subset") if isinstance(bodies, dict) else None
    if not isinstance(candidate, list) or len(candidate) < 18:
        raise ContractError("precomputedDwpose must contain at least 18 body candidates")
    if not isinstance(subset, list) or not subset or not isinstance(subset[0], list) or len(subset[0]) < 18:
        raise ContractError("precomputedDwpose must contain a body subset with at least 18 joints")
    if any(isinstance(j, bool) or not isinstance(j, (int, float)) or
           not -1 <= j < len(candidate) or int(j) != j for j in subset[0][:18]):
        raise ContractError("precomputedDwpose contains an invalid joint index")
    if sum(1 for joint in subset[0][:18] if isinstance(joint, (int, float)) and joint >= 0) < 13:
        raise ContractError("precomputedDwpose has fewer than 13 visible body joints")
    for point in candidate[:18]:
        if not isinstance(point, list) or len(point) < 2:
            raise ContractError("precomputedDwpose contains an invalid keypoint")
        if any(
            not isinstance(coord, (int, float)) or not math.isfinite(coord)
            for coord in point[:2]
        ):
            raise ContractError("precomputedDwpose contains a non-numeric keypoint")
    return value["pose"]


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ContractError("JSON request body must be an object")
    if payload.get("action") == "derive" or payload.get("mode") == "personal":
        raise ContractError("Personal mode and body derivation have been removed", status_code=410)
    try:
        uuid.UUID(payload.get("requestId", ""))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ContractError("requestId must be a UUID") from exc
    bucket_id = payload.get("mannequinBucketId")
    if isinstance(bucket_id, str) and (bucket_id.startswith("f_") or bucket_id == "personal"):
        raise ContractError("Female and personal mannequins have been removed", status_code=410)
    if not isinstance(bucket_id, str) or not BUCKET_ID_RE.fullmatch(bucket_id):
        raise ContractError("mannequinBucketId is invalid")
    if payload.get("photoProcessingConsent") is not True:
        raise ContractError("photoProcessingConsent must be true")
    steps = payload.get("numTimesteps", 4)
    if not isinstance(steps, int) or isinstance(steps, bool) or not 4 <= steps <= 20:
        raise ContractError("numTimesteps must be an integer from 4 to 20")

    raw_angle = payload.get("angle", "front")
    if raw_angle == "three_quarter":
        raw_angle = "left34"
    if not isinstance(raw_angle, str) or raw_angle not in SUPPORTED_ANGLES:
        raise ContractError("angle must be front, left34, three_quarter, side, or back")

    fit_intent = payload.get("fitIntent", "auto")
    if not isinstance(fit_intent, str) or fit_intent not in SUPPORTED_FIT_INTENTS:
        raise ContractError("fitIntent must be auto, slim, regular, relaxed, or oversized")

    tuck_policy = payload.get("tuckPolicy", "auto")
    if not isinstance(tuck_policy, str) or tuck_policy not in SUPPORTED_TUCK_POLICIES:
        raise ContractError("tuckPolicy must be auto, tucked, or untucked")

    person_prewarped = payload.get("personPrewarped", False)
    if not isinstance(person_prewarped, bool):
        raise ContractError("personPrewarped must be a boolean")

    front_dressed_image = None
    if raw_angle != "front":
        if not payload.get("frontDressedImageBase64"):
            raise ContractError("frontDressedImageBase64 is required when angle is not front")
        front_dressed_image = decode_image(
            payload.get("frontDressedImageBase64"),
            "frontDressedImageBase64",
            bg_color=(243, 244, 246),
            max_dim=1024,
        )
    elif payload.get("frontDressedImageBase64") is not None:
        front_dressed_image = decode_image(
            payload.get("frontDressedImageBase64"),
            "frontDressedImageBase64",
            bg_color=(243, 244, 246),
            max_dim=1024,
        )

    person = decode_image(payload.get("personImageBase64"), "personImageBase64", max_dim=1024)
    person_mask = decode_mask(payload.get("personMaskBase64"), person.size)
    pose_document = payload.get("precomputedDwpose")
    pose = validate_dwpose(pose_document, bucket_id)
    pose_size = (pose_document["image"]["width"], pose_document["image"]["height"])
    if person.size != pose_size:
        raise ContractError("personImageBase64 dimensions do not match precomputedDwpose")
    garments = payload.get("garments")
    if not isinstance(garments, list) or not 1 <= len(garments) <= 4:
        raise ContractError("garments must contain one to four items")
    normalized = []
    seen = set()
    for item in garments:
        if not isinstance(item, dict):
            raise ContractError("each garment must be an object")
        category = item.get("category")
        if not isinstance(category, str) or category not in SUPPORTED_CATEGORIES or category in seen:
            raise ContractError("garments must use unique bottoms, tops, layer, shoes, or one-pieces categories")
        photo_type = item.get("garmentPhotoType", "flat-lay")
        if photo_type not in SUPPORTED_PHOTO_TYPES:
            raise ContractError("garmentPhotoType must be flat-lay, model, or auto")
        is_shoes = category == "shoes"
        from body_warp import tight_crop_garment

        garment_img = decode_image(
            item.get("imageBase64"),
            "garment.imageBase64",
            bg_color=(243, 244, 246),
            max_dim=1024,
            pad_ratio=False,
            preserve_alpha=True,
        )
        garment_img = tight_crop_garment(
            garment_img,
            target_max_dim=512 if is_shoes else 640,
            margin_ratio=0.06,
            bg_color=(243, 244, 246),
        )
        raw_name = item.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            raise ContractError("garment.name must be a string")
        from prompt_builder import sanitize_garment_name

        garment_name = sanitize_garment_name(raw_name)
        garment_pose = item.get("garmentPose")
        normalized.append((category, garment_img, photo_type, garment_pose, garment_name))
        seen.add(category)
    if "one-pieces" in seen and ("tops" in seen or "bottoms" in seen):
        raise ContractError("one-pieces cannot be combined with separate tops or bottoms")
    seed = payload.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ContractError("seed must be an unsigned 32-bit integer")
    sort_order = {"bottoms": 0, "one-pieces": 0, "tops": 1, "layer": 2, "shoes": 3}
    normalized.sort(key=lambda item: sort_order[item[0]])
    return {
        "requestId": payload["requestId"],
        "mannequinBucketId": bucket_id,
        "personImage": person,
        "personMask": person_mask,
        "pose": pose,
        "garments": normalized,
        "numTimesteps": steps,
        "seed": seed,
        "angle": raw_angle,
        "fitIntent": fit_intent,
        "tuckPolicy": tuck_policy,
        "personPrewarped": person_prewarped,
        "frontDressedImage": front_dressed_image,
    }


def _feather_alpha(bool_mask: np.ndarray, radius: int = 4) -> np.ndarray:
    if not bool_mask.any():
        return np.zeros(bool_mask.shape, dtype=np.float32)
    pil_mask = Image.fromarray((bool_mask.astype(np.uint8) * 255), mode="L")
    blurred = pil_mask.filter(ImageFilter.GaussianBlur(radius=radius))
    return (np.asarray(blurred, dtype=np.float32) / 255.0)[..., None]


def _composite_regions(
    generated: Image.Image,
    reference: Image.Image,
    lock_mask: np.ndarray,
    radius: int = 4,
) -> Image.Image:
    if generated.size != reference.size:
        generated = generated.resize(reference.size, Image.Resampling.LANCZOS)
    if not lock_mask.any():
        return generated
    gen_arr = np.asarray(generated, dtype=np.float32)
    ref_arr = np.asarray(reference, dtype=np.float32)
    alpha = _feather_alpha(lock_mask, radius=radius)
    blended = np.clip(alpha * ref_arr + (1.0 - alpha) * gen_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _post_composite_pass(
    generated: Image.Image,
    base_person: Image.Image,
    prev_pass_image: Image.Image,
    person_mask: np.ndarray,
    category: str,
    all_categories: set[str],
) -> Image.Image:
    if person_mask is None:
        return generated

    # Always lock background, head_lock, and feet from the original studio mannequin
    always_lock = (
        (person_mask == MASK_BACKGROUND)
        | (person_mask == MASK_HEAD_LOCK)
        | (person_mask == MASK_FEET)
    )
    out = _composite_regions(generated, base_person, always_lock, radius=3)

    briefs_ys = np.where(person_mask == MASK_PELVIS_BRIEFS)[0]
    briefs_top = int(briefs_ys.min()) if briefs_ys.size else int(person_mask.shape[0] * 0.43)
    briefs_bot = int(briefs_ys.max()) if briefs_ys.size else int(person_mask.shape[0] * 0.52)
    yy = np.arange(person_mask.shape[0])[:, None]

    if category == "tops" and "bottoms" not in all_categories:
        # Tops-only: preserve lower briefs (below top waistband) + legs without clipping shirt hems
        lower_briefs_cut = int(round(briefs_top + 0.28 * (briefs_bot - briefs_top)))
        preserve_lower = (
            ((person_mask == MASK_PELVIS_BRIEFS) & (yy >= lower_briefs_cut))
            | (person_mask == MASK_LEGS)
        )
        out = _composite_regions(out, base_person, preserve_lower, radius=4)
    elif category in ("tops", "layer") and "bottoms" in all_categories:
        # Pass-2 tops/layer after pass-1 bottoms: preserve pass-1 trousers on legs & lower pelvis
        lower_cut = int(round(briefs_top + 0.35 * (briefs_bot - briefs_top)))
        preserve_bottoms = (
            ((person_mask == MASK_PELVIS_BRIEFS) & (yy >= lower_cut))
            | (person_mask == MASK_LEGS)
        )
        out = _composite_regions(out, prev_pass_image, preserve_bottoms, radius=4)

    return out


def _has_open_front_placket(layer_img: Image.Image) -> bool:
    """Detect whether a flat-lay jacket/cardigan has an open-front neckline/placket gap."""
    arr = np.asarray(layer_img.convert("RGB"), dtype=np.int16)
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return True
    # Sample studio background from top-left/top-right corners
    corners = np.stack([arr[0, 0], arr[0, -1], arr[2, 2], arr[2, -3]], axis=0)
    bg = np.median(corners, axis=0)
    center = arr[int(h * 0.14) : int(h * 0.45), int(w * 0.42) : int(w * 0.58)]
    dist = np.abs(center - bg).max(axis=2)
    # Also treat near-white/studio-grey (#F0F0F0+) in the upper center collar V as open
    near_studio = (dist <= 22) | ((center[:, :, 0] > 232) & (center[:, :, 1] > 232) & (center[:, :, 2] > 232))
    return float(near_studio.mean()) > 0.22


def _extract_dominant_jacket_colors(layer_garment: Image.Image) -> np.ndarray | None:
    """Compute dominant jacket fabric RGB centroids from the flat-lay garment image."""
    arr = np.asarray(layer_garment.convert("RGB"), dtype=np.int16)
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return None
    corners = np.stack([arr[0, 0], arr[0, -1], arr[2, 2], arr[2, -3]], axis=0)
    bg = np.median(corners, axis=0)
    crop = arr[int(h * 0.12) : int(h * 0.80), int(w * 0.15) : int(w * 0.85)]
    flat = crop.reshape(-1, 3)
    bg_dist = np.abs(flat - bg).max(axis=1)
    near_white = (flat[:, 0] > 232) & (flat[:, 1] > 232) & (flat[:, 2] > 232)
    fg = flat[(bg_dist > 25) & (~near_white)]
    if fg.shape[0] < 32:
        return None
    # Quantize to 16-unit RGB cubes to capture dominant fabric color(s) (handles patterns/lapels)
    quantized = (fg // 16).astype(np.int32)
    codes = (quantized[:, 0] << 8) | (quantized[:, 1] << 4) | quantized[:, 2]
    uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    top_idx = np.argsort(counts)[::-1][:8]
    centroids = []
    for idx in top_idx:
        if counts[idx] < max(8, fg.shape[0] * 0.02):
            continue
        centroids.append(fg[inv == idx].mean(axis=0))
    if not centroids:
        centroids.append(np.median(fg, axis=0))
    return np.asarray(centroids, dtype=np.float32)


def _preserve_inner_placket(
    layer_out: Image.Image,
    pass_shirt_img: Image.Image,
    person_mask: np.ndarray | None,
    pose: dict | None,
    layer_garment: Image.Image | None = None,
) -> Image.Image:
    """Organically restore inner shirt only where layer_out left bare mannequin/neutral filler."""
    w, h = layer_out.size
    if pass_shirt_img.size != (w, h):
        pass_shirt_img = pass_shirt_img.resize((w, h), Image.Resampling.LANCZOS)

    neck_x, neck_y = w * 0.5, h * 0.18
    shoulder_w = w * 0.28
    if isinstance(pose, dict):
        bodies = pose.get("bodies") or {}
        cand = bodies.get("candidate") or []
        subset = (bodies.get("subset") or [[]])[0]
        if len(subset) >= 6:
            n_idx, rs_idx, ls_idx = int(subset[1]), int(subset[2]), int(subset[5])
            if 0 <= n_idx < len(cand):
                neck_x = cand[n_idx][0] * w
                neck_y = cand[n_idx][1] * h
            if 0 <= rs_idx < len(cand) and 0 <= ls_idx < len(cand):
                shoulder_w = max(w * 0.18, abs(cand[ls_idx][0] - cand[rs_idx][0]) * w)

    chest_h = max(20.0, h * 0.14)
    y_top = max(0, int(round(neck_y)))
    y_bot = min(h, int(round(neck_y + chest_h)))
    x_half = max(12, int(round(shoulder_w * 0.22)))
    x_left = max(0, int(round(neck_x - x_half)))
    x_right = min(w, int(round(neck_x + x_half)))
    if y_bot <= y_top + 4 or x_right <= x_left + 4:
        return layer_out

    gen_arr = np.asarray(layer_out, dtype=np.float32)
    shirt_arr = np.asarray(pass_shirt_img, dtype=np.float32)

    roi = gen_arr[y_top:y_bot, x_left:x_right]
    roi_max = roi.max(axis=2)
    roi_min = roi.min(axis=2)
    roi_chroma = roi_max - roi_min
    roi_mean = roi.mean(axis=2)

    # Bare grey mannequin skin (neutral grey 85..215) or bright neutral filler (>=210)
    is_bare_grey = (roi_chroma <= 20.0) & (roi_mean >= 85.0) & (roi_mean <= 215.0)
    is_bright_filler = (roi_chroma <= 22.0) & (roi_min >= 210.0)
    open_gap = is_bare_grey | is_bright_filler

    # Exclude any pixel matching the dominant jacket fabric color(s) from layer_garment
    if layer_garment is not None:
        centroids = _extract_dominant_jacket_colors(layer_garment)
        if centroids is not None and centroids.shape[0] > 0:
            # Euclidean distance in RGB to nearest dominant jacket centroid
            diff = roi[:, :, None, :] - centroids[None, None, :, :]
            min_dist = np.sqrt((diff * diff).sum(axis=3)).min(axis=2)
            open_gap = open_gap & (min_dist > 34.0)

    if person_mask is not None:
        open_gap = open_gap & (person_mask[y_top:y_bot, x_left:x_right] == MASK_TORSO)

    if not open_gap.any():
        return layer_out

    restore_mask = np.zeros((h, w), dtype=np.uint8)
    restore_mask[y_top:y_bot, x_left:x_right] = open_gap.astype(np.uint8) * 255
    alpha = (
        np.asarray(
            Image.fromarray(restore_mask).filter(ImageFilter.GaussianBlur(radius=2)),
            dtype=np.float32,
        )
        / 255.0
    )[..., None]
    blended = np.clip(alpha * shirt_arr + (1.0 - alpha) * gen_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _single_drape(pipeline, person_img, pose, category, garment_img, photo_type, garment_pose, steps, seed):
    effective_type = "model" if photo_type == "model" else "flat-lay"
    if garment_pose is not None:
        pipeline.pose_model.set_pose(pose, garment_pose=garment_pose)
    else:
        pipeline.pose_model.set_pose(pose)
    fashn_cat = "tops" if category == "layer" else category
    result = pipeline(
        person_image=person_img,
        garment_image=garment_img,
        category=fashn_cat,
        garment_photo_type=effective_type,
        num_samples=1,
        num_timesteps=steps,
        seed=seed,
        segmentation_free=True,
    )
    if not getattr(result, "images", None) or len(result.images) != 1:
        raise RuntimeError("FASHN returned an invalid image batch")
    return result.images[0].convert("RGB")


def render_outfit(pipeline, validated):
    from flux2_runtime import render_flux2_outfit

    return render_flux2_outfit(pipeline, validated)

    base_person = validated["personImage"]
    person_mask = validated.get("personMask")
    pose = validated["pose"]
    steps = validated["numTimesteps"]
    seed = validated["seed"]
    garments = validated["garments"]
    all_categories = {g[0] for g in garments}

    image = base_person
    pass_bottoms_img = None
    pass_shirt_img = base_person
    timings = []

    by_cat = {g[0]: g for g in garments}

    # Pass 1: Batched B=2 (bottoms + tops) when both are present and pipeline supports _sample
    if "bottoms" in by_cat and "tops" in by_cat and hasattr(pipeline, "_sample"):
        started = time.perf_counter()
        batched_ok = False
        try:
            from fashn_runtime import batch_drape_pair

            gen_bottoms, gen_tops = batch_drape_pair(
                pipeline,
                base_person,
                pose,
                [by_cat["bottoms"], by_cat["tops"]],
                steps,
                seed,
            )
            pass_bottoms_img = _post_composite_pass(
                gen_bottoms, base_person, base_person, person_mask, "bottoms", all_categories,
            )
            image = _post_composite_pass(
                gen_tops, base_person, pass_bottoms_img, person_mask, "tops", all_categories,
            )
            pass_shirt_img = image
            elapsed_half = round(((time.perf_counter() - started) * 1000) / 2)
            timings.append({"category": "bottoms", "elapsedMs": elapsed_half, "batched": True})
            timings.append({"category": "tops", "elapsedMs": elapsed_half, "batched": True})
            batched_ok = True
        except Exception as exc:
            if hasattr(pipeline, "logger"):
                pipeline.logger.warning("batch_drape_pair failed: %s", exc, exc_info=True)
            batched_ok = False

        if batched_ok:
            remaining = [g for g in garments if g[0] not in ("bottoms", "tops")]
        else:
            remaining = garments
    else:
        remaining = garments

    for index, item in enumerate(remaining):
        category, garment, photo_type, garment_pose = item
        started = time.perf_counter()
        if category == "shoes":
            image = apply_shoes_pass(
                image=image,
                shoe_img=garment,
                base_person=base_person,
                pass_bottoms_img=pass_bottoms_img,
                person_mask=person_mask,
                pose=pose,
            )
        else:
            generated = _single_drape(
                pipeline,
                image,
                pose,
                category,
                garment,
                photo_type,
                garment_pose,
                steps,
                (seed + index) % 2**32,
            )
            prev_image = image
            image = _post_composite_pass(
                generated,
                base_person,
                pass_bottoms_img if (category in ("tops", "layer") and pass_bottoms_img is not None) else prev_image,
                person_mask,
                category,
                all_categories,
            )
            if category == "bottoms":
                pass_bottoms_img = image
            elif category == "tops":
                pass_shirt_img = image
            elif category == "layer" and "tops" in all_categories and _has_open_front_placket(garment):
                image = _preserve_inner_placket(image, pass_shirt_img, person_mask, pose, layer_garment=garment)

        timings.append({"category": category, "elapsedMs": round((time.perf_counter() - started) * 1000)})

    return image, timings
