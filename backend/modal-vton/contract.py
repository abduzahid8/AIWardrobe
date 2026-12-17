import base64
import binascii
import io
import math
import re
import uuid

from PIL import Image, UnidentifiedImageError

BUCKET_ID_RE = re.compile(r"^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
SUPPORTED_CATEGORIES = {"bottoms", "tops", "one-pieces"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class ContractError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def decode_image(value, field):
    if not isinstance(value, str) or not value:
        raise ContractError(f"{field} must be a base64-encoded image")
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
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", image.size, "white")
                background.paste(rgba, mask=rgba.getchannel("A"))
                return background
            return image.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ContractError(f"{field} is not a readable image") from exc


def validate_dwpose(value, bucket_id):
    if not isinstance(value, dict) or value.get("schemaVersion") != "dwpose-keypoints/v1":
        raise ContractError("precomputedDwpose must use dwpose-keypoints/v1")
    if value.get("bucketId") != bucket_id:
        raise ContractError("precomputedDwpose bucketId does not match mannequinBucketId")
    if value.get("coordinateSpace") != "normalized_image_xy_0_to_1":
        raise ContractError("precomputedDwpose coordinateSpace is unsupported")
    image = value.get("image")
    if not isinstance(image, dict) or image.get("file") != "front_rgb.png":
        raise ContractError("precomputedDwpose must describe front_rgb.png")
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
    steps = payload.get("numTimesteps", 20)
    if not isinstance(steps, int) or isinstance(steps, bool) or not 16 <= steps <= 20:
        raise ContractError("numTimesteps must be an integer from 16 to 20")
    person = decode_image(payload.get("personImageBase64"), "personImageBase64")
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
        if item.get("garmentPhotoType") != "flat-lay":
            raise ContractError("garmentPhotoType must be flat-lay")
        normalized.append((category, decode_image(item.get("imageBase64"), "garment.imageBase64")))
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
        "pose": pose,
        "garments": normalized,
        "numTimesteps": steps,
        "seed": seed,
    }


def render_outfit(pipeline, validated):
    import time

    image = validated["personImage"]
    timings = []
    for index, (category, garment) in enumerate(validated["garments"]):
        started = time.perf_counter()
        pipeline.pose_model.set_pose(validated["pose"])
        result = pipeline(
            person_image=image,
            garment_image=garment,
            category=category,
            garment_photo_type="flat-lay",
            num_samples=1,
            num_timesteps=validated["numTimesteps"],
            seed=(validated["seed"] + index) % 2**32,
            segmentation_free=True,
        )
        if not getattr(result, "images", None) or len(result.images) != 1:
            raise RuntimeError("FASHN returned an invalid image batch")
        image = result.images[0].convert("RGB")
        timings.append({"category": category, "elapsedMs": round((time.perf_counter() - started) * 1000)})
    return image, timings
