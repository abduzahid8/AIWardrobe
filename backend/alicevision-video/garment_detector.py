"""
Multi-Garment Closet & Outfit Detector (Hybrid Cloud VLM + Zero-Cost Local CV/DL).

Supports two seamless execution paths:
1. Primary Cloud/Hybrid VLM Multi-Garment Grounding (when NVIDIA_API_KEY is present):
   Calls https://integrate.api.nvidia.com/v1/chat/completions with
   nvidia/nemotron-3.5-super-vl-120b-a12b (temperature=0, enable_thinking=False)
   to detect ALL distinct clearly visible clothing items (up to 10/frame) with
   normalized [x, y, w, h] bboxes and rich fashion metadata, plus optional
   nv-grounding-dino bbox refinement.
2. Local Zero-Cost CV/DL Standalone & Fallback Mode (mode="local" or no API key):
   Uses optional ultralytics YOLOv8 (if installed + local weights present) and/or
   deterministic OpenCV multi-cue foreground saliency + hanger-rod suppression +
   wide-window Lab seam / distance-transform watershed splitting for side-by-side
   hanging garments.

Every detection runs through segmenter + attribute_extractor to populate the
exact Frozen Contract for FrameGarmentDetection.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
import os
import re
import time
from typing import Any, Sequence

import cv2
import httpx
import numpy as np

try:
    from .models import ExtractedFrame, FrameGarmentDetection
except ImportError:
    try:
        from models import ExtractedFrame, FrameGarmentDetection
    except ImportError:
        @dataclass
        class ExtractedFrame:
            frame_index: int
            timestamp_ms: int
            image_rgb: np.ndarray
            jpeg_base64: str
            sharpness_score: float
            motion_blur_score: float
            brightness_score: float
            quality_score: float
            dhash: str
            scene_group_id: int = 0

        @dataclass
        class FrameGarmentDetection:
            frame_index: int
            timestamp_ms: int
            bbox: tuple[float, float, float, float]
            category: str
            section: str
            specific_type: str
            color: str
            color_hex: str
            pattern: str
            material: str | None
            style: str
            description: str
            confidence: float
            crop_rgb: np.ndarray | None
            crop_base64: str
            cutout_base64: str | None
            color_hist: list[float]
            crop_dhash: str
            detection_source: str

try:
    from . import attribute_extractor, segmenter
except ImportError:
    import attribute_extractor  # type: ignore
    import segmenter  # type: ignore

logger = logging.getLogger(__name__)

NVIDIA_CHAT_COMPLETIONS_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_VLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NVIDIA_GROUNDING_DINO_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nv-grounding-dino"
NVIDIA_STATUS_URL = "https://ai.api.nvidia.com/v1/status"

ALLOWED_SECTIONS: tuple[str, ...] = (
    "tops",
    "outerwear",
    "bottoms",
    "dresses",
    "shoes",
    "accessories",
)

ALLOWED_STYLES: tuple[str, ...] = (
    "casual",
    "formal",
    "sport",
    "semi_classic",
    "elegant",
    "minimalist",
    "other",
)

MULTI_GARMENT_VLM_PROMPT = """Analyze this closet, rack, or outfit image and detect ALL distinct clearly visible clothing items (up to 10 items).
Ignore hangers, closet rods, shelves, doors, walls, mirrors, skin/mannequins, UI badges, and tiny <20%-visible edge slivers.
Do NOT merge adjacent side-by-side hanging garments into one box; output one separate entry per garment.
Every item must have a tight bounding box "bbox_xyxy": [x1, y1, x2, y2] where (x1, y1) is top-left and (x2, y2) is bottom-right in 0..1000 integer coordinates (or 0.0..1.0 normalized).

Return ONLY valid JSON matching this exact schema (no prose or markdown):
{
  "items": [
    {
      "bbox_xyxy": [100, 120, 350, 650],
      "category": "t-shirt|shirt|blouse|sweater|hoodie|cardigan|jacket|coat|blazer|dress|skirt|pants|jeans|shorts|shoes|sneakers|boots|sandals|loafers|bag|hat|scarf|belt",
      "section": "tops|outerwear|bottoms|dresses|shoes|accessories",
      "specific_type": "concise garment name e.g. navy wool blazer",
      "color": "black|white|grey|beige|cream|brown|red|pink|orange|yellow|green|teal|blue|navy|purple|multicolor",
      "pattern": "solid|striped|checkered|plaid|printed|textured",
      "material": "fabric string or null",
      "style": "casual|formal|sport|semi_classic|elegant|minimalist|other",
      "description": "1 concise sentence describing the garment only",
      "confidence": 0.92
    }
  ]
}
If the frame shows only an empty wall, door, or no clear garments, return {"items": []}.
Return valid JSON only."""


def normalize_section(raw_section: str | None, raw_category: str | None = None) -> str:
    """Map category/section onto the strict 6-section taxonomy."""
    cat = (raw_category or "").strip().lower()
    sec = (raw_section or "").strip().lower()

    # Specific garment category wins over generic section labels.
    if any(k in cat for k in ("shoe", "sneaker", "boot", "sandal", "loafer", "oxford", "derby", "heel", "moccasin", "footwear")):
        return "shoes"
    if any(k in cat for k in ("dress", "gown", "jumpsuit", "romper")):
        return "dresses"
    if any(k in cat for k in ("jacket", "coat", "blazer", "parka", "puffer", "trench", "windbreaker", "overcoat", "peacoat", "vest", "outerwear")):
        return "outerwear"
    if any(k in cat for k in ("pant", "jean", "trouser", "chino", "slack", "skirt", "short", "jogger", "legging")):
        return "bottoms"
    if any(k in cat for k in ("bag", "backpack", "tote", "purse", "hat", "cap", "beanie", "scarf", "belt", "sunglass", "watch", "tie", "glove")):
        return "accessories"
    if any(k in cat for k in ("shirt", "t-shirt", "tee", "blouse", "sweater", "hoodie", "cardigan", "pullover", "polo", "top", "knit", "sweatshirt")):
        return "tops"

    alias_map = {
        "top": "tops",
        "tops": "tops",
        "upper": "tops",
        "upper_clothes": "tops",
        "outerwear": "outerwear",
        "coat": "outerwear",
        "coats": "outerwear",
        "jacket": "outerwear",
        "bottom": "bottoms",
        "bottoms": "bottoms",
        "lower": "bottoms",
        "pants": "bottoms",
        "dress": "dresses",
        "dresses": "dresses",
        "full": "dresses",
        "full-body": "dresses",
        "shoe": "shoes",
        "shoes": "shoes",
        "footwear": "shoes",
        "feet": "shoes",
        "accessory": "accessories",
        "accessories": "accessories",
    }
    if sec in ALLOWED_SECTIONS:
        return sec
    if sec in alias_map:
        return alias_map[sec]
    return "tops"


def normalize_category(raw_category: str | None, section: str) -> str:
    """Normalize category name cleanly while preserving specificity."""
    cat = (raw_category or "").strip().lower()
    if cat and cat not in {"unknown", "clothing", "garment", "item", "other"}:
        return cat
    default_by_section = {
        "tops": "shirt",
        "outerwear": "jacket",
        "bottoms": "pants",
        "dresses": "dress",
        "shoes": "shoes",
        "accessories": "bag",
    }
    return default_by_section.get(section, "shirt")


def normalize_style(raw_style: str | None) -> str:
    """Normalize style onto allowed style tags."""
    s = (raw_style or "").strip().lower()
    if s in ALLOWED_STYLES:
        return s
    if "business" in s or "tailor" in s or "classic" in s:
        return "semi_classic"
    if "athlet" in s or "gym" in s or "active" in s:
        return "sport"
    if "minimal" in s:
        return "minimalist"
    if "formal" in s or "suit" in s:
        return "formal"
    if "eleg" in s or "dressy" in s:
        return "elegant"
    return "casual"


def parse_vlm_bbox(
    raw_item: dict[str, Any],
    frame_w: int = 1,
    frame_h: int = 1,
    min_dim: float = 0.03,
    min_area: float = 0.002,
) -> tuple[float, float, float, float] | None:
    """
    Parse VLM bounding box unambiguously from either:
    - 'bbox_xyxy' / 'box_2d': [x1, y1, x2, y2] (0..1000 or 0..1 or pixel coords)
    - 'bbox': [x, y, w, h] (0..1), with automatic recovery if VLM emitted 0..1000 [x1, y1, x2, y2].
    """
    xyxy_raw = raw_item.get("bbox_xyxy") or raw_item.get("box_2d")
    if isinstance(xyxy_raw, (list, tuple)) and len(xyxy_raw) >= 4:
        try:
            x1, y1, x2, y2 = [float(xyxy_raw[i]) for i in range(4)]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        max_v = max(abs(x1), abs(y1), abs(x2), abs(y2))
        if max_v > 1.25:
            if max_v <= 1005.0:
                x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
            elif frame_w >= 10 and frame_h >= 10:
                x1, y1, x2, y2 = x1 / float(frame_w), y1 / float(frame_h), x2 / float(frame_w), y2 / float(frame_h)
            else:
                return None
        return validate_and_clamp_bbox([x1, y1, x2 - x1, y2 - y1], frame_w=frame_w, frame_h=frame_h, min_dim=min_dim, min_area=min_area)

    raw_bbox = raw_item.get("bbox")
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return None
    try:
        vals = [float(raw_bbox[i]) for i in range(4)]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None

    v0, v1, v2, v3 = vals
    max_v = max(abs(v0), abs(v1), abs(v2), abs(v3))
    # Handle 0..1000 [x1, y1, x2, y2] emitted inside 'bbox' by VLM models.
    if max_v > 1.25 and max_v <= 1005.0:
        if v2 > v0 and v3 > v1 and (v0 + v2 > 1000.0 or v1 + v3 > 1000.0):
            return validate_and_clamp_bbox(
                [v0 / 1000.0, v1 / 1000.0, (v2 - v0) / 1000.0, (v3 - v1) / 1000.0],
                frame_w=frame_w, frame_h=frame_h, min_dim=min_dim, min_area=min_area,
            )
        return validate_and_clamp_bbox(
            [v0 / 1000.0, v1 / 1000.0, v2 / 1000.0, v3 / 1000.0],
            frame_w=frame_w, frame_h=frame_h, min_dim=min_dim, min_area=min_area,
        )

    return validate_and_clamp_bbox(vals, frame_w=frame_w, frame_h=frame_h, min_dim=min_dim, min_area=min_area)


def validate_and_clamp_bbox(
    raw_bbox: Any,
    frame_w: int = 1,
    frame_h: int = 1,
    min_dim: float = 0.03,
    min_area: float = 0.002,
) -> tuple[float, float, float, float] | None:
    """Validate and clamp [x, y, w, h] into normalized 0..1 coordinates."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return None
    try:
        vals = [float(raw_bbox[i]) for i in range(4)]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None

    x, y, w, h = vals

    # Handle pixel coordinates if model outputs pixel values for frame_w/frame_h > 10.
    if max(x, y, w, h) > 1.25:
        if frame_w >= 10 and frame_h >= 10 and x <= frame_w and y <= frame_h and w <= frame_w * 1.1 and h <= frame_h * 1.1:
            x /= float(frame_w)
            y /= float(frame_h)
            w /= float(frame_w)
            h /= float(frame_h)
        else:
            return None

    if w <= 0.0 or h <= 0.0:
        return None

    x = max(0.0, min(0.99, x))
    y = max(0.0, min(0.99, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))

    if w < min_dim or h < min_dim or (w * h) < min_area:
        return None

    return (round(x, 4), round(y, 4), round(w, 4), round(h, 4))


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two normalized [x, y, w, h] bboxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-8 else 0.0


def _dedupe_raw_items(items: list[dict[str, Any]], iou_threshold: float = 0.72) -> list[dict[str, Any]]:
    """Remove duplicate intra-frame boxes with high IoU and compatible sections."""
    ordered = sorted(items, key=lambda d: float(d.get("confidence", 0.5)), reverse=True)
    kept: list[dict[str, Any]] = []
    for item in ordered:
        box = item["bbox"]
        sec = item["section"]
        is_dup = any(
            bbox_iou(box, prev["bbox"]) >= iou_threshold and (sec == prev["section"] or item["category"] == prev["category"])
            for prev in kept
        )
        if not is_dup:
            kept.append(item)
    return kept


def _parse_json_payload(text: str) -> Any:
    """Extract JSON dict or list from LLM response text, handling markdown fences and SSE."""
    if not isinstance(text, str) or not text.strip():
        return None

    stripped = text.strip()
    # Try direct JSON parse FIRST so outer HTTP JSON envelopes containing
    # escaped markdown fences inside message.content parse cleanly.
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Strip markdown ```json ... ``` blocks when parsing model content strings.
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    if fence:
        fenced = fence.group(1).strip()
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            stripped = fenced

    # SSE fallback
    sse = re.search(r"data:\s*(\{[\s\S]*\})", stripped)
    if sse:
        try:
            return json.loads(sse.group(1))
        except json.JSONDecodeError:
            pass

    obj_match = re.search(r"\{[\s\S]*\}", stripped)
    if obj_match:
        try:
            return json.loads(obj_match.group(0))
        except json.JSONDecodeError:
            pass

    arr_match = re.search(r"\[[\s\S]*\]", stripped)
    if arr_match:
        try:
            return json.loads(arr_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _prepare_vlm_data_url(image_rgb: np.ndarray, max_side: int = 1024) -> str:
    """Downscale frame to bounded max_side JPEG data URL for fast VLM grounding."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = image_rgb
    return segmenter.encode_jpeg_data_url(resized, quality=85)


def refine_bbox_with_grounding_dino(
    image_rgb: np.ndarray,
    coarse_bbox: tuple[float, float, float, float],
    category: str = "",
    section: str = "",
    api_key: str | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[float, float, float, float]:
    """
    Optional Grounding DINO bbox refinement helper.
    Calls NVIDIA nv-grounding-dino (supporting 202 async polling) and returns a tightened
    normalized [x, y, w, h] box if a well-aligned match (IoU >= 0.25) is found;
    otherwise returns coarse_bbox unchanged.
    """
    token = api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN")
    if not token:
        return coarse_bbox

    prompt_terms = [t for t in [category.strip(), section.strip(), "clothing item"] if t]
    prompt_text = ", ".join(dict.fromkeys(prompt_terms))
    data_url = _prepare_vlm_data_url(image_rgb, max_side=1024)
    h, w = image_rgb.shape[:2]

    payload = {
        "model": "Grounding-Dino",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "media_url", "media_url": {"url": data_url}},
                ],
            }
        ],
        "threshold": 0.22,
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.post(NVIDIA_GROUNDING_DINO_URL, json=payload, headers=headers)
            data = None
            if resp.status_code == 200:
                data = resp.json()
            elif resp.status_code == 202:
                req_id = resp.headers.get("NVCF-REQID")
                if req_id:
                    for _ in range(6):
                        time.sleep(1.0)
                        poll = client.get(f"{NVIDIA_STATUS_URL}/{req_id}", headers=headers)
                        if poll.status_code == 200:
                            data = poll.json()
                            break
                        if poll.status_code != 202:
                            break
            if not isinstance(data, dict):
                return coarse_bbox

        content = (data.get("choices") or [{}])[0].get("message", {}).get("content", {})
        if not isinstance(content, dict):
            return coarse_bbox

        frame_w = float(content.get("frameWidth") or w or 1)
        frame_h = float(content.get("frameHeight") or h or 1)
        groups = content.get("boundingBoxes") or []

        best_box = coarse_bbox
        best_score = 0.0
        for group in groups:
            bboxes = group.get("bboxes") or []
            confs = group.get("confidence") or []
            for idx, box in enumerate(bboxes):
                norm = validate_and_clamp_bbox(box, int(frame_w), int(frame_h))
                if norm is None:
                    continue
                iou = bbox_iou(coarse_bbox, norm)
                if iou < 0.25:
                    continue
                conf = float(confs[idx]) if idx < len(confs) else 0.5
                score = iou * 0.7 + conf * 0.3
                if score > best_score:
                    best_score = score
                    best_box = norm

        return best_box
    except Exception as exc:
        logger.debug("Grounding DINO refinement skipped (%s)", exc)
        return coarse_bbox


def _build_detection_from_candidate(
    image_rgb: np.ndarray,
    frame_index: int,
    timestamp_ms: int,
    bbox: tuple[float, float, float, float],
    category: str,
    section: str,
    specific_type: str,
    hint_color: str | None,
    hint_pattern: str | None,
    hint_material: str | None,
    style: str,
    description: str,
    confidence: float,
    detection_source: str,
    prefer_rembg: bool = True,
) -> FrameGarmentDetection:
    """Crop, segment, extract masked attributes, and assemble Frozen Contract FrameGarmentDetection."""
    seg = segmenter.segment_garment_crop(
        image_rgb,
        bbox,
        pad_ratio=0.08,
        normalize_crop_lighting=True,
        prefer_rembg=prefer_rembg,
    )
    attrs = attribute_extractor.extract_attributes(
        seg.raw_crop_rgb,
        cutout_rgba=seg.cutout_rgba,
        mask=seg.alpha_mask > 128,
        hint_color=hint_color,
        hint_pattern=hint_pattern,
        hint_material=hint_material,
        category_hint=specific_type or category,
    )

    clean_specific = (specific_type or "").strip()
    if not clean_specific:
        pat_prefix = f"{attrs.pattern} " if attrs.pattern != "solid" else ""
        clean_specific = f"{attrs.color} {pat_prefix}{category}".strip()

    clean_desc = (description or "").strip()
    if not clean_desc:
        mat_str = f" in {attrs.material}" if attrs.material else ""
        pat_str = f"{attrs.pattern} " if attrs.pattern != "solid" else ""
        clean_desc = f"A {attrs.color} {pat_str}{clean_specific}{mat_str}.".replace("  ", " ").strip()

    return FrameGarmentDetection(
        frame_index=int(frame_index),
        timestamp_ms=int(timestamp_ms),
        bbox=bbox,
        category=category,
        section=section,
        specific_type=clean_specific,
        color=attrs.color,
        color_hex=attrs.color_hex,
        pattern=attrs.pattern,
        material=attrs.material,
        style=style,
        description=clean_desc,
        confidence=float(round(max(0.0, min(1.0, confidence)), 4)),
        crop_rgb=seg.crop_rgb,
        crop_base64=seg.crop_base64,
        cutout_base64=seg.cutout_base64,
        color_hist=attrs.color_hist,
        crop_dhash=attrs.crop_dhash,
        detection_source=detection_source,
    )


def _split_wide_garment_region(
    proxy_rgb: np.ndarray,
    proxy_lab: np.ndarray,
    fg_mask: np.ndarray,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
) -> list[tuple[int, int, int, int]]:
    """
    Split a wide foreground blob containing side-by-side hanging garments using:
    1) Vertical foreground density valleys (air gaps / hem gaps)
    2) Wide-window horizontal CIE Lab color seam transitions (touching differently-colored garments)
    3) Distance-transform watershed verification
    Guards against over-splitting single striped/patterned garments by requiring a wide window
    (>= 5% of frame width) and minimum garment width (>= 10% of frame width).
    """
    min_garment_w = max(12, int(round(img_w * 0.10)))
    if bw < min_garment_w * 2:
        return [(bx, by, bw, bh)]

    sub_mask = fg_mask[by : by + bh, bx : bx + bw]
    sub_lab = proxy_lab[by : by + bh, bx : bx + bw]

    # Column foreground occupancy profile.
    col_occ = np.mean(sub_mask > 0, axis=0).astype(np.float32)
    kernel_1d = np.ones(5, dtype=np.float32) / 5.0
    col_occ_smooth = np.convolve(col_occ, kernel_1d, mode="same")

    # Wide-window column Lab color profile (ignores thin stripes, spikes at garment seams).
    col_lab = np.zeros((bw, 3), dtype=np.float32)
    for x in range(bw):
        fg_ys = np.where(sub_mask[:, x] > 0)[0]
        if len(fg_ys) > 0:
            col_lab[x] = np.median(sub_lab[fg_ys, x], axis=0)
        elif x > 0:
            col_lab[x] = col_lab[x - 1]

    win = max(6, int(round(img_w * 0.05)))
    seam_delta = np.zeros(bw, dtype=np.float32)
    for x in range(min_garment_w, bw - min_garment_w):
        l_start = max(0, x - win)
        r_end = min(bw, x + win)
        left_valid = col_occ[l_start:x] > 0.12
        right_valid = col_occ[x:r_end] > 0.12
        if np.any(left_valid) and np.any(right_valid):
            left_med = np.median(col_lab[l_start:x][left_valid], axis=0)
            right_med = np.median(col_lab[x:r_end][right_valid], axis=0)
            seam_delta[x] = float(np.linalg.norm(left_med - right_med))

    # Score candidate split positions combining air-gap valley + wide Lab color jump.
    split_points: list[int] = []
    search_x = min_garment_w
    while search_x <= bw - min_garment_w:
        is_valley = col_occ_smooth[search_x] <= 0.28 and (
            np.max(col_occ_smooth[max(0, search_x - win) : search_x]) >= 0.42
            and np.max(col_occ_smooth[search_x : min(bw, search_x + win)]) >= 0.42
        )
        is_color_seam = seam_delta[search_x] >= 22.0 and col_occ_smooth[search_x] <= 0.92
        if is_valley or is_color_seam:
            # Pick best local seam within [search_x, search_x + win].
            end_x = min(bw - min_garment_w, search_x + win)
            local_scores = (1.0 - col_occ_smooth[search_x : end_x + 1]) * 45.0 + seam_delta[search_x : end_x + 1]
            best_offset = int(np.argmax(local_scores))
            cut_x = search_x + best_offset
            split_points.append(cut_x)
            search_x = cut_x + min_garment_w
        else:
            search_x += 2

    # Fallback: Distance-transform watershed on very wide blobs (>= 38% frame width) if no 1D split found.
    if not split_points and bw >= int(round(img_w * 0.38)):
        dist = cv2.distanceTransform((sub_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        dist_col = np.max(dist, axis=0)
        peaks: list[int] = []
        for x in range(min_garment_w // 2, bw - min_garment_w // 2):
            val = dist_col[x]
            if val >= max(4.0, 0.35 * float(np.max(dist_col))):
                local_max = float(np.max(dist_col[max(0, x - win) : min(bw, x + win + 1)]))
                if val >= local_max - 1e-4:
                    if not peaks or (x - peaks[-1]) >= min_garment_w:
                        peaks.append(x)
        if len(peaks) >= 2:
            # Run watershed to locate boundary between peaks, then verify color/valley separation.
            markers = np.zeros((bh, bw), dtype=np.int32)
            markers[sub_mask == 0] = 1
            for pidx, px in enumerate(peaks, start=2):
                py_arr = np.where(sub_mask[:, px] > 0)[0]
                if len(py_arr) > 0:
                    py_mid = int(np.median(py_arr))
                    cv2.circle(markers, (px, py_mid), max(2, min_garment_w // 6), pidx, -1)
            ws_img = cv2.cvtColor(proxy_rgb[by : by + bh, bx : bx + bw], cv2.COLOR_RGB2BGR)
            cv2.watershed(ws_img, markers)
            for p_idx in range(len(peaks) - 1):
                mid_lo = peaks[p_idx] + min_garment_w // 4
                mid_hi = peaks[p_idx + 1] - min_garment_w // 4
                if mid_lo < mid_hi:
                    # Cut at minimum distance / max seam inside interval.
                    interval = (1.0 - col_occ_smooth[mid_lo:mid_hi]) * 40.0 + seam_delta[mid_lo:mid_hi]
                    cut_x = mid_lo + int(np.argmax(interval))
                    if seam_delta[cut_x] >= 16.0 or col_occ_smooth[cut_x] <= 0.45:
                        split_points.append(cut_x)

    if not split_points:
        return [(bx, by, bw, bh)]

    bounds = [0] + sorted(split_points) + [bw]
    sub_boxes: list[tuple[int, int, int, int]] = []
    for i in range(len(bounds) - 1):
        sx1, sx2 = bounds[i], bounds[i + 1]
        if (sx2 - sx1) < min_garment_w:
            continue
        slice_mask = sub_mask[:, sx1:sx2]
        ys, xs = np.where(slice_mask > 0)
        if len(ys) < max(24, int(0.012 * img_w * img_h)):
            continue
        ry1, ry2 = int(ys.min()), int(ys.max()) + 1
        rx1, rx2 = sx1 + int(xs.min()), sx1 + int(xs.max()) + 1
        sub_boxes.append((bx + rx1, by + ry1, rx2 - rx1, ry2 - ry1))

    return sub_boxes if sub_boxes else [(bx, by, bw, bh)]


def _heuristic_category_and_section(
    bbox: tuple[float, float, float, float],
    attrs: attribute_extractor.ExtractedAttributes,
) -> tuple[str, str, str]:
    """Infer fallback (category, section, style) from normalized geometry and visual attributes."""
    _, y, w, h = bbox
    area = w * h
    aspect = h / max(w, 1e-4)
    yc = y + h / 2.0

    if yc > 0.65 and area < 0.14 and aspect < 1.3:
        return ("shoes", "shoes", "casual")
    if area < 0.085 and 0.55 <= aspect <= 1.45 and yc > 0.52:
        return ("bag", "accessories", "casual")
    if aspect >= 2.05 and h >= 0.34:
        if attrs.material == "denim" or (w < 0.25 and attrs.color in ("blue", "navy", "black", "grey", "beige", "cream")):
            cat = "jeans" if attrs.material == "denim" else "pants"
            return (cat, "bottoms", "casual")
        if w >= 0.22 and yc < 0.60:
            return ("coat", "outerwear", "semi_classic")
        return ("dress", "dresses", "elegant")
    if 1.35 <= aspect < 2.05 and area >= 0.045:
        if h >= 0.34 and attrs.color in ("black", "navy", "grey", "brown", "beige", "green", "olive"):
            return ("jacket", "outerwear", "casual")
        return ("shirt", "tops", "casual")
    if attrs.pattern == "textured":
        return ("sweater", "tops", "casual")
    return ("t-shirt" if area < 0.12 else "shirt", "tops", "casual")


def _detect_local_cv(
    image_rgb: np.ndarray,
    frame_index: int,
    timestamp_ms: int,
    max_items: int = 10,
    prefer_rembg: bool = True,
) -> list[FrameGarmentDetection]:
    """
    Deterministic zero-cost OpenCV multi-garment detector:
    - Multi-cue background estimation + Lab saliency
    - Hanger-rod bridge suppression
    - Side-by-side hanging garment splitting (density valleys + wide Lab seam + watershed)
    - Masked cutout + attribute extraction
    """
    orig_h, orig_w = image_rgb.shape[:2]
    if orig_h < 16 or orig_w < 16:
        return []

    max_side = max(orig_h, orig_w)
    scale = min(1.0, 384.0 / float(max_side))
    pw = max(16, int(round(orig_w * scale)))
    ph = max(16, int(round(orig_h * scale)))
    proxy_rgb = cv2.resize(image_rgb, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb
    proxy_lab = cv2.cvtColor(proxy_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Estimate backdrop colors using border bands (top/bottom/left/right) with 2-mode k-means
    # so two-tone wall+floor backdrops don't register as false foreground.
    b = max(2, min(6, min(pw, ph) // 16))
    border_lab = np.concatenate([
        proxy_lab[:b, :, :].reshape(-1, 3),
        proxy_lab[-b:, :, :].reshape(-1, 3),
        proxy_lab[:, :b, :].reshape(-1, 3),
        proxy_lab[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_lab, axis=0)
    dist_single = np.linalg.norm(proxy_lab - bg_med[None, None, :], axis=2)

    cv2.setRNGSeed(42)
    k_bg = min(2, len(np.unique(border_lab.astype(np.uint8), axis=0)))
    if k_bg == 2:
        _, _, bg_centers = cv2.kmeans(
            border_lab.astype(np.float32),
            2,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5),
            2,
            cv2.KMEANS_PP_CENTERS,
        )
        d0 = np.linalg.norm(proxy_lab - bg_centers[0][None, None, :], axis=2)
        d1 = np.linalg.norm(proxy_lab - bg_centers[1][None, None, :], axis=2)
        dist_bg = np.minimum(d0, d1)
        border_spread = float(np.median(np.minimum(
            np.linalg.norm(border_lab - bg_centers[0][None, :], axis=1),
            np.linalg.norm(border_lab - bg_centers[1][None, :], axis=1),
        )))
    else:
        dist_bg = dist_single
        border_spread = float(np.median(np.linalg.norm(border_lab - bg_med[None, :], axis=1)))

    # Uniform empty frame guard.
    gray_proxy = cv2.cvtColor(proxy_rgb, cv2.COLOR_RGB2GRAY)
    edge_density = float(np.mean(cv2.Canny(gray_proxy, 40, 120) > 0))
    if float(np.percentile(dist_bg, 97)) < 16.0 and edge_density < 0.025:
        return []

    fg_thresh = float(np.clip(max(16.0, border_spread * 2.8), 16.0, 34.0))
    fg_mask = (dist_bg >= fg_thresh).astype(np.uint8) * 255

    # Suppress thin horizontal hanger-bar bridges across top 28% so hanging items split cleanly.
    top_band_h = int(round(ph * 0.28))
    if top_band_h > 6:
        horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, pw // 10), 1))
        thin_horiz = cv2.morphologyEx(fg_mask[:top_band_h, :], cv2.MORPH_OPEN, horiz_k)
        # Subtract horizontal bar only where vertical continuity underneath is weak.
        vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, ph // 24)))
        vertical_body = cv2.morphologyEx(fg_mask[:top_band_h, :], cv2.MORPH_OPEN, vert_k)
        bar_only = (thin_horiz > 0) & (vertical_body == 0)
        fg_mask[:top_band_h, :][bar_only] = 0

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Vertical-dominant close bridges horizontal stripes matching the wall color
    # without gluing side-by-side hanging garments together horizontally.
    vert_bridge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(9, ph // 24)))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, vert_bridge_k, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_k, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_k, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    proxy_area = float(pw * ph)
    min_blob_area = max(36.0, proxy_area * 0.015)

    candidate_boxes: list[tuple[int, int, int, int]] = []
    for lid in range(1, num_labels):
        area = float(stats[lid, cv2.CC_STAT_AREA])
        if area < min_blob_area:
            continue
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if bw < 8 or bh < 8:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 10.0:
            continue
        if (bw * bh) / proxy_area > 0.90 and bw > int(pw * 0.92) and bh > int(ph * 0.92):
            # Likely background mis-threshold; skip unless splitting yields garments.
            split = _split_wide_garment_region(proxy_rgb, proxy_lab, fg_mask, bx, by, bw, bh, pw, ph)
            candidate_boxes.extend(split)
            continue

        split = _split_wide_garment_region(proxy_rgb, proxy_lab, fg_mask, bx, by, bw, bh, pw, ph)
        candidate_boxes.extend(split)

    # Sort left-to-right then top-to-bottom for consistent rack ordering.
    candidate_boxes.sort(key=lambda b_item: (b_item[0], b_item[1]))

    detections: list[FrameGarmentDetection] = []
    for bx, by, bw, bh in candidate_boxes[:max_items]:
        norm_bbox = validate_and_clamp_bbox(
            [bx / float(pw), by / float(ph), bw / float(pw), bh / float(ph)],
            min_dim=0.04,
            min_area=0.004,
        )
        if norm_bbox is None:
            continue

        seg = segmenter.segment_garment_crop(
            image_rgb,
            norm_bbox,
            pad_ratio=0.08,
            normalize_crop_lighting=True,
            prefer_rembg=prefer_rembg,
        )
        attrs = attribute_extractor.extract_attributes(
            seg.raw_crop_rgb,
            cutout_rgba=seg.cutout_rgba,
            mask=seg.alpha_mask > 128,
        )
        category, section, style = _heuristic_category_and_section(norm_bbox, attrs)
        attrs = attribute_extractor.extract_attributes(
            seg.raw_crop_rgb,
            cutout_rgba=seg.cutout_rgba,
            mask=seg.alpha_mask > 128,
            hint_color=attrs.color,
            hint_pattern=attrs.pattern,
            category_hint=category,
        )

        pat_prefix = f"{attrs.pattern} " if attrs.pattern != "solid" else ""
        specific_type = f"{attrs.color} {pat_prefix}{category}".strip()
        mat_str = f" in {attrs.material}" if attrs.material else ""
        description = f"A {specific_type}{mat_str}.".strip()
        conf = float(round(max(0.45, min(0.88, 0.45 + 0.40 * seg.mask_confidence)), 4))

        detections.append(
            FrameGarmentDetection(
                frame_index=int(frame_index),
                timestamp_ms=int(timestamp_ms),
                bbox=norm_bbox,
                category=category,
                section=section,
                specific_type=specific_type,
                color=attrs.color,
                color_hex=attrs.color_hex,
                pattern=attrs.pattern,
                material=attrs.material,
                style=style,
                description=description,
                confidence=conf,
                crop_rgb=seg.crop_rgb,
                crop_base64=seg.crop_base64,
                cutout_base64=seg.cutout_base64,
                color_hist=attrs.color_hist,
                crop_dhash=attrs.crop_dhash,
                detection_source="local_cv",
            )
        )

    return detections


def _detect_with_optional_yolo(
    image_rgb: np.ndarray,
    frame_index: int,
    timestamp_ms: int,
    yolo_weights: str | None = None,
    max_items: int = 10,
    prefer_rembg: bool = True,
) -> list[FrameGarmentDetection]:
    """Optional ultralytics YOLOv8 clothing detection if package + local weights file exist."""
    weights_path = yolo_weights or os.environ.get("ALICEVISION_YOLO_WEIGHTS", "")
    if not weights_path or not os.path.exists(weights_path):
        return []
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception:
        return []

    try:
        model = YOLO(weights_path)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = model.predict(bgr, conf=0.25, iou=0.45, verbose=False)
        if not results or results[0].boxes is None:
            return []

        h, w = image_rgb.shape[:2]
        detections: list[FrameGarmentDetection] = []
        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            cls_name = str(results[0].names.get(cls_id, "clothing")).lower()
            if cls_name == "person":
                continue
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            norm = validate_and_clamp_bbox([x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h])
            if norm is None:
                continue
            sec = normalize_section(None, cls_name)
            cat = normalize_category(cls_name, sec)
            detections.append(
                _build_detection_from_candidate(
                    image_rgb=image_rgb,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    bbox=norm,
                    category=cat,
                    section=sec,
                    specific_type="",
                    hint_color=None,
                    hint_pattern=None,
                    hint_material=None,
                    style="casual",
                    description="",
                    confidence=conf,
                    detection_source="local_yolo",
                    prefer_rembg=prefer_rembg,
                )
            )
            if len(detections) >= max_items:
                break
        return detections
    except Exception as exc:
        logger.warning("Optional YOLO detection skipped (%s)", exc)
        return []


class GarmentDetector:
    """
    Multi-garment closet & outfit detector supporting Cloud VLM grounding
    (nvidia/nemotron-3.5-super-vl-120b-a12b) and deterministic local CV fallback.
    """

    def __init__(
        self,
        api_key: str | None = None,
        mode: str = "auto",
        use_grounding_dino: bool = False,
        prefer_rembg: bool = True,
        max_items_per_frame: int = 10,
        timeout_seconds: float = 45.0,
        yolo_weights: str | None = None,
        fallback_to_local: bool = True,
    ):
        self.api_key = api_key
        self.mode = (mode or "auto").strip().lower()
        self.use_grounding_dino = bool(use_grounding_dino)
        self.prefer_rembg = bool(prefer_rembg)
        self.max_items_per_frame = max(1, min(10, int(max_items_per_frame)))
        self.timeout_seconds = float(timeout_seconds)
        self.yolo_weights = yolo_weights
        self.fallback_to_local = bool(fallback_to_local)

    def _resolve_api_key(self, override_key: str | None = None) -> str | None:
        return override_key or self.api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN")

    def _detect_with_vlm(
        self,
        image_rgb: np.ndarray,
        frame_index: int,
        timestamp_ms: int,
        api_key: str,
        use_grounding_dino: bool,
    ) -> list[FrameGarmentDetection]:
        """Call NVIDIA Nemotron VL multi-garment grounding and convert to FrameGarmentDetection."""
        h, w = image_rgb.shape[:2]
        frame_data_url = _prepare_vlm_data_url(image_rgb, max_side=1024)

        payload = {
            "model": NVIDIA_VLM_MODEL,
            "temperature": 0,
            "max_tokens": 1800,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": frame_data_url}},
                        {"type": "text", "text": MULTI_GARMENT_VLM_PROMPT},
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(NVIDIA_CHAT_COMPLETIONS_URL, json=payload, headers=headers)
            if response.status_code >= 400:
                raise RuntimeError(f"NVIDIA VLM request failed with status {response.status_code}")
            envelope = _parse_json_payload(response.text)

        if not isinstance(envelope, dict):
            raise ValueError("Invalid JSON envelope from NVIDIA VLM")

        content = (envelope.get("choices") or [{}])[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise ValueError("Missing message content in NVIDIA VLM response")

        parsed = _parse_json_payload(content)
        if isinstance(parsed, dict):
            raw_items = parsed.get("items")
            if raw_items is None:
                raise ValueError("Missing 'items' list in NVIDIA VLM JSON")
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            raise ValueError("Could not parse structured items from NVIDIA VLM content")

        if not isinstance(raw_items, list):
            raise ValueError("VLM 'items' field is not a list")

        normalized_candidates: list[dict[str, Any]] = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            bbox = parse_vlm_bbox(raw, frame_w=w, frame_h=h)
            if bbox is None:
                continue

            raw_cat = str(raw.get("category") or "")
            raw_sec = str(raw.get("section") or "")
            section = normalize_section(raw_sec, raw_cat)
            category = normalize_category(raw_cat, section)

            try:
                conf = float(raw.get("confidence", 0.85))
            except (TypeError, ValueError):
                conf = 0.85
            if not math.isfinite(conf):
                conf = 0.85
            conf = max(0.0, min(1.0, conf))

            raw_mat = raw.get("material")
            mat_str = str(raw_mat).strip() if isinstance(raw_mat, str) and raw_mat.strip() else None

            normalized_candidates.append({
                "bbox": bbox,
                "category": category,
                "section": section,
                "specific_type": str(raw.get("specific_type") or raw.get("specificType") or "").strip(),
                "color": str(raw.get("color") or raw.get("primaryColor") or "").strip(),
                "pattern": str(raw.get("pattern") or "").strip(),
                "material": mat_str,
                "style": normalize_style(str(raw.get("style") or "casual")),
                "description": str(raw.get("description") or "").strip(),
                "confidence": conf,
            })

        deduped = _dedupe_raw_items(normalized_candidates)[: self.max_items_per_frame]

        results: list[FrameGarmentDetection] = []
        source_tag = "vlm_nemotron"
        for item in deduped:
            bbox = item["bbox"]
            if use_grounding_dino:
                refined = refine_bbox_with_grounding_dino(
                    image_rgb,
                    bbox,
                    category=item["category"],
                    section=item["section"],
                    api_key=api_key,
                )
                if refined != bbox:
                    source_tag = "vlm_nemotron+dino"
                bbox = refined

            results.append(
                _build_detection_from_candidate(
                    image_rgb=image_rgb,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    bbox=bbox,
                    category=item["category"],
                    section=item["section"],
                    specific_type=item["specific_type"],
                    hint_color=item["color"] or None,
                    hint_pattern=item["pattern"] or None,
                    hint_material=item["material"],
                    style=item["style"],
                    description=item["description"],
                    confidence=item["confidence"],
                    detection_source=source_tag,
                    prefer_rembg=self.prefer_rembg,
                )
            )

        return results

    def detect_frame(
        self,
        frame_or_rgb: ExtractedFrame | np.ndarray,
        frame_index: int = 0,
        timestamp_ms: int = 0,
        mode: str | None = None,
        api_key: str | None = None,
        use_grounding_dino: bool | None = None,
        fallback_to_local: bool | None = None,
    ) -> list[FrameGarmentDetection]:
        """
        Detect all garments in a single ExtractedFrame or RGB ndarray.
        Returns list[FrameGarmentDetection] matching the Frozen Contract.
        """
        if hasattr(frame_or_rgb, "image_rgb"):
            image_rgb = getattr(frame_or_rgb, "image_rgb")
            f_idx = int(getattr(frame_or_rgb, "frame_index", frame_index))
            ts_ms = int(getattr(frame_or_rgb, "timestamp_ms", timestamp_ms))
        else:
            image_rgb = frame_or_rgb
            f_idx = int(frame_index)
            ts_ms = int(timestamp_ms)

        if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
            return []
        if image_rgb.ndim == 2:
            image_rgb = np.stack([image_rgb] * 3, axis=-1)
        elif image_rgb.shape[2] == 4:
            image_rgb = image_rgb[:, :, :3]
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

        active_mode = (mode or self.mode or "auto").strip().lower()
        token = self._resolve_api_key(api_key)
        dino_flag = self.use_grounding_dino if use_grounding_dino is None else bool(use_grounding_dino)
        allow_fallback = self.fallback_to_local if fallback_to_local is None else bool(fallback_to_local)

        use_vlm = active_mode in ("vlm", "hybrid", "cloud") or (active_mode == "auto" and bool(token))
        if use_vlm:
            if not token:
                if active_mode == "vlm" and not allow_fallback:
                    raise RuntimeError("NVIDIA_API_KEY is required for mode='vlm'")
            else:
                try:
                    return self._detect_with_vlm(
                        image_rgb=image_rgb,
                        frame_index=f_idx,
                        timestamp_ms=ts_ms,
                        api_key=token,
                        use_grounding_dino=dino_flag,
                    )
                except Exception as exc:
                    if not allow_fallback and active_mode == "vlm":
                        raise
                    logger.warning("VLM detection failed on frame %s (%s); falling back to local CV", f_idx, exc)

        # Local zero-cost CV/DL path.
        yolo_items = _detect_with_optional_yolo(
            image_rgb=image_rgb,
            frame_index=f_idx,
            timestamp_ms=ts_ms,
            yolo_weights=self.yolo_weights,
            max_items=self.max_items_per_frame,
            prefer_rembg=self.prefer_rembg,
        )
        if yolo_items:
            return yolo_items

        return _detect_local_cv(
            image_rgb=image_rgb,
            frame_index=f_idx,
            timestamp_ms=ts_ms,
            max_items=self.max_items_per_frame,
            prefer_rembg=self.prefer_rembg,
        )

    def detect_frames(
        self,
        frames: Sequence[ExtractedFrame | np.ndarray],
        mode: str | None = None,
        api_key: str | None = None,
        max_concurrency: int = 3,
    ) -> list[list[FrameGarmentDetection]]:
        """Detect garments across a sequence of ExtractedFrames or RGB arrays with bounded concurrency."""
        if not frames:
            return []

        workers = max(1, min(int(max_concurrency), len(frames)))
        if workers == 1:
            return [
                self.detect_frame(frame, frame_index=idx, timestamp_ms=idx * 500, mode=mode, api_key=api_key)
                for idx, frame in enumerate(frames)
            ]

        def _run_one(pair: tuple[int, ExtractedFrame | np.ndarray]) -> list[FrameGarmentDetection]:
            idx, frame = pair
            return self.detect_frame(frame, frame_index=idx, timestamp_ms=idx * 500, mode=mode, api_key=api_key)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_run_one, enumerate(frames)))


def detect_garments_in_frame(
    frame_or_rgb: ExtractedFrame | np.ndarray,
    frame_index: int = 0,
    timestamp_ms: int = 0,
    mode: str = "auto",
    api_key: str | None = None,
    use_grounding_dino: bool = False,
    prefer_rembg: bool = True,
    max_items: int = 10,
    fallback_to_local: bool = True,
) -> list[FrameGarmentDetection]:
    """Convenience function to detect all garments in a single frame."""
    detector = GarmentDetector(
        api_key=api_key,
        mode=mode,
        use_grounding_dino=use_grounding_dino,
        prefer_rembg=prefer_rembg,
        max_items_per_frame=max_items,
        fallback_to_local=fallback_to_local,
    )
    return detector.detect_frame(frame_or_rgb, frame_index=frame_index, timestamp_ms=timestamp_ms)


def detect_garments_in_frames(
    frames: Sequence[ExtractedFrame | np.ndarray],
    mode: str = "auto",
    api_key: str | None = None,
    use_grounding_dino: bool = False,
    prefer_rembg: bool = True,
    max_items_per_frame: int = 10,
    max_concurrency: int = 3,
    fallback_to_local: bool = True,
) -> list[list[FrameGarmentDetection]]:
    """Convenience function to detect all garments across multiple frames with bounded concurrency."""
    detector = GarmentDetector(
        api_key=api_key,
        mode=mode,
        use_grounding_dino=use_grounding_dino,
        prefer_rembg=prefer_rembg,
        max_items_per_frame=max_items_per_frame,
        fallback_to_local=fallback_to_local,
    )
    return detector.detect_frames(frames, max_concurrency=max_concurrency)
