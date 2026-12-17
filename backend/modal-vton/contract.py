import base64
import binascii
import io
import math
import re
import uuid

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

BUCKET_ID_RE = re.compile(r"^(?:[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]|personal)$")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
SUPPORTED_CATEGORIES = {"bottoms", "tops", "one-pieces"}
SUPPORTED_PHOTO_TYPES = {"flat-lay", "model", "auto"}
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


def decode_image(value, field, *, bg_color=(255, 255, 255), max_dim=None, pad_ratio=False):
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
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, bg_color)
                background.paste(rgba, mask=rgba.getchannel("A"))
                rgb = background
            else:
                rgb = image.convert("RGB")
            if max_dim and (rgb.width > max_dim or rgb.height > max_dim):
                rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            if pad_ratio:
                rgb = pad_garment_aspect(rgb)
            return rgb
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
    try:
        uuid.UUID(payload.get("requestId", ""))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ContractError("requestId must be a UUID") from exc
    bucket_id = payload.get("mannequinBucketId")
    if not isinstance(bucket_id, str) or not BUCKET_ID_RE.fullmatch(bucket_id):
        raise ContractError("mannequinBucketId is invalid")
    if payload.get("photoProcessingConsent") is not True:
        raise ContractError("photoProcessingConsent must be true")
    steps = payload.get("numTimesteps", 16)
    if not isinstance(steps, int) or isinstance(steps, bool) or not 12 <= steps <= 20:
        raise ContractError("numTimesteps must be an integer from 12 to 20")
    person = decode_image(payload.get("personImageBase64"), "personImageBase64", max_dim=1024)
    person_mask = decode_mask(payload.get("personMaskBase64"), person.size)
    pose_document = payload.get("precomputedDwpose")
    pose = validate_dwpose(pose_document, bucket_id)
    pose_size = (pose_document["image"]["width"], pose_document["image"]["height"])
    if person.size != pose_size:
        raise ContractError("personImageBase64 dimensions do not match precomputedDwpose")
    garments = payload.get("garments")
    if not isinstance(garments, list) or not 1 <= len(garments) <= 2:
        raise ContractError("garments must contain one or two items")
    normalized = []
    seen = set()
    for item in garments:
        if not isinstance(item, dict):
            raise ContractError("each garment must be an object")
        category = item.get("category")
        if not isinstance(category, str) or category not in SUPPORTED_CATEGORIES or category in seen:
            raise ContractError("garments must use unique bottoms, tops, or one-pieces categories")
        photo_type = item.get("garmentPhotoType", "flat-lay")
        if photo_type not in SUPPORTED_PHOTO_TYPES:
            raise ContractError("garmentPhotoType must be flat-lay, model, or auto")
        garment_img = decode_image(
            item.get("imageBase64"),
            "garment.imageBase64",
            bg_color=(248, 249, 250),
            max_dim=1024,
            pad_ratio=True,
        )
        garment_pose = item.get("garmentPose")
        normalized.append((category, garment_img, photo_type, garment_pose))
        seen.add(category)
    if "one-pieces" in seen and len(seen) != 1:
        raise ContractError("one-pieces cannot be combined with separate tops or bottoms")
    seed = payload.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ContractError("seed must be an unsigned 32-bit integer")
    normalized.sort(key=lambda item: {"bottoms": 0, "tops": 1, "one-pieces": 0}[item[0]])
    return {
        "requestId": payload["requestId"],
        "mannequinBucketId": bucket_id,
        "personImage": person,
        "personMask": person_mask,
        "pose": pose,
        "garments": normalized,
        "numTimesteps": steps,
        "seed": seed,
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
    elif category == "tops" and "bottoms" in all_categories:
        # Pass-2 tops after pass-1 bottoms: preserve pass-1 trousers on legs & lower pelvis
        lower_cut = int(round(briefs_top + 0.35 * (briefs_bot - briefs_top)))
        preserve_bottoms = (
            ((person_mask == MASK_PELVIS_BRIEFS) & (yy >= lower_cut))
            | (person_mask == MASK_LEGS)
        )
        out = _composite_regions(out, prev_pass_image, preserve_bottoms, radius=4)

    return out


def render_outfit(pipeline, validated):
    import time

    base_person = validated["personImage"]
    person_mask = validated.get("personMask")
    all_categories = {g[0] for g in validated["garments"]}
    image = base_person
    timings = []
    for index, item in enumerate(validated["garments"]):
        category, garment, photo_type, garment_pose = item
        effective_type = "model" if photo_type == "model" else "flat-lay"
        started = time.perf_counter()
        if garment_pose is not None:
            pipeline.pose_model.set_pose(validated["pose"], garment_pose=garment_pose)
        else:
            pipeline.pose_model.set_pose(validated["pose"])
        result = pipeline(
            person_image=image,
            garment_image=garment,
            category=category,
            garment_photo_type=effective_type,
            num_samples=1,
            num_timesteps=validated["numTimesteps"],
            seed=(validated["seed"] + index) % 2**32,
            segmentation_free=True,
        )
        if not getattr(result, "images", None) or len(result.images) != 1:
            raise RuntimeError("FASHN returned an invalid image batch")
        prev_image = image
        generated = result.images[0].convert("RGB")
        image = _post_composite_pass(
            generated,
            base_person,
            prev_image,
            person_mask,
            category,
            all_categories,
        )
        timings.append({"category": category, "elapsedMs": round((time.perf_counter() - started) * 1000)})
    return image, timings
