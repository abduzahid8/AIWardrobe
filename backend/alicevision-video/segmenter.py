"""
Garment Cropping, Background Removal & Studio Lighting Normalization.

Salvages & upgrades lighting.py + segmentation/cutout pipelines from AliceVision:
- Smart bbox cropping with asymmetric padding and minimum dimensions
- Optional rembg background removal (when installed and weights are locally available)
- Deterministic pure-OpenCV Border-Flood + GrabCut alpha-matting cutout fallback
  that ALWAYS succeeds offline with zero external model downloads
- Masked, color-safe lighting & white-balance normalization (RGB-native, no BGR swaps)
- Base64 data URL encoding for JPEG crops and transparent PNG cutouts
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import logging
import os
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_REMBG_SESSION: Any = None
_REMBG_CHECKED: bool = False


@dataclass
class LightingAnalysis:
    """Summary of image lighting conditions."""

    brightness: float  # 0..1
    contrast: float    # 0..1
    white_balance_temp: float  # Kelvin estimate
    exposure: float    # -1..1
    uniformity: float  # 0..1


@dataclass
class SegmentedGarment:
    """Result of cropping, background removal, and lighting normalization for one garment."""

    crop_rgb: np.ndarray
    raw_crop_rgb: np.ndarray
    cutout_rgba: np.ndarray
    alpha_mask: np.ndarray
    crop_base64: str
    cutout_base64: str
    pixel_bbox: tuple[int, int, int, int]
    mask_confidence: float
    method: str
    lighting_applied: dict[str, float] = field(default_factory=dict)


def decode_image_to_rgb(image_data: str | bytes | np.ndarray) -> np.ndarray:
    """Decode base64/data-URI/bytes/ndarray into uint8 RGB (H, W, 3)."""
    if isinstance(image_data, np.ndarray):
        arr = image_data
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        if arr.shape[2] == 4:
            return arr[:, :, :3].astype(np.uint8)
        return arr[:, :, :3].astype(np.uint8)

    if isinstance(image_data, bytes):
        raw = image_data
    elif isinstance(image_data, str):
        payload = image_data.split(",", 1)[1] if "," in image_data and image_data.lstrip().startswith("data:") else image_data
        raw = base64.b64decode(payload)
    else:
        raise ValueError("Unsupported image input type")

    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(pil_img, dtype=np.uint8)


def decode_image_to_rgba(image_data: str | bytes | np.ndarray) -> np.ndarray:
    """Decode base64/data-URI/bytes/ndarray into uint8 RGBA (H, W, 4)."""
    if isinstance(image_data, np.ndarray):
        arr = image_data
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            return np.concatenate([rgb, alpha], axis=-1)
        if arr.shape[2] == 4:
            return arr.astype(np.uint8)
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([arr[:, :, :3].astype(np.uint8), alpha], axis=-1)

    if isinstance(image_data, bytes):
        raw = image_data
    elif isinstance(image_data, str):
        payload = image_data.split(",", 1)[1] if "," in image_data and image_data.lstrip().startswith("data:") else image_data
        raw = base64.b64decode(payload)
    else:
        raise ValueError("Unsupported image input type")

    pil_img = Image.open(io.BytesIO(raw)).convert("RGBA")
    return np.array(pil_img, dtype=np.uint8)


def encode_jpeg_data_url(image_rgb: np.ndarray, quality: int = 88) -> str:
    """Encode an RGB uint8 numpy array into a data:image/jpeg;base64,... URI."""
    rgb = image_rgb[:, :, :3] if image_rgb.ndim == 3 and image_rgb.shape[2] >= 3 else np.stack([image_rgb] * 3, axis=-1)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(max(40, min(98, quality))))
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def encode_png_data_url(image_rgba_or_rgb: np.ndarray) -> str:
    """Encode an RGBA (or RGB) uint8 numpy array into a data:image/png;base64,... URI."""
    arr = image_rgba_or_rgb
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    pil_img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class LightingNormalizer:
    """
    Color-safe studio lighting & white-balance normalizer (RGB-native).

    Upgrades AliceVision lighting.py:
    - Estimates illuminant color temperature ONLY from near-neutral pixels so
      solid red/blue/green garments are never washed toward grey.
    - Applies bounded white-balance gain, gentle gamma/brightness alignment,
      and subtle blended CLAHE to reveal weave without blowing highlights.
    """

    def __init__(
        self,
        target_brightness: float = 0.55,
        target_contrast: float = 0.65,
        target_temperature: float = 6000.0,
        target_exposure: float = 0.06,
    ):
        self.target_brightness = float(target_brightness)
        self.target_contrast = float(target_contrast)
        self.target_temperature = float(target_temperature)
        self.target_exposure = float(target_exposure)

    def analyze(self, image_rgb: np.ndarray, mask: np.ndarray | None = None) -> LightingAnalysis:
        """Analyze brightness, contrast, exposure, uniformity, and illuminant temperature on RGB."""
        rgb = image_rgb[:, :, :3].astype(np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        if mask is not None and np.any(mask):
            fg = mask > 0
            l_vals = lab[:, :, 0][fg]
        else:
            fg = np.ones(rgb.shape[:2], dtype=bool)
            l_vals = lab[:, :, 0].reshape(-1)

        brightness = float(np.mean(l_vals)) / 255.0
        contrast = min(1.0, float(np.std(l_vals)) / 128.0)

        # Estimate illuminant temperature ONLY from low-saturation mid/bright pixels
        # (walls/neutrals/specular fabric) so saturated garment hues don't bias WB.
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]
        neutral_mask = (s_chan < 48) & (v_chan >= 95) & (v_chan <= 248)
        if int(np.count_nonzero(neutral_mask)) >= max(32, int(rgb.shape[0] * rgb.shape[1] * 0.03)):
            r_mean = float(np.mean(rgb[:, :, 0][neutral_mask]))
            b_mean = float(np.mean(rgb[:, :, 2][neutral_mask]))
            if r_mean > 1.0:
                br_ratio = b_mean / r_mean
                temperature = 5500.0 + (br_ratio - 1.0) * 2200.0
                temperature = float(max(3800.0, min(8200.0, temperature)))
            else:
                temperature = self.target_temperature
        else:
            temperature = self.target_temperature

        hist = cv2.calcHist([l_vals.astype(np.uint8)], [0], None, [256], [0, 256]).flatten()
        hist_sum = float(hist.sum()) or 1.0
        hist /= hist_sum
        weights = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        exposure = float(np.sum(hist * weights))
        uniformity = 1.0 - min(float(np.std(l_vals)) / 100.0, 1.0)

        return LightingAnalysis(
            brightness=brightness,
            contrast=contrast,
            white_balance_temp=temperature,
            exposure=exposure,
            uniformity=uniformity,
        )

    def normalize(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray | None = None,
        add_vignette: bool = False,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Apply scene-aware lighting and white-balance normalization without shifting true blacks/whites."""
        rgb = image_rgb[:, :, :3].astype(np.uint8)
        analysis = self.analyze(rgb, mask=None)
        fg_analysis = self.analyze(rgb, mask=mask) if (mask is not None and np.any(mask)) else analysis
        corrections: dict[str, float] = {
            "white_balance": 0.0,
            "exposure": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
        }

        work = rgb.astype(np.float32)

        # 1. Gentle white-balance correction (RGB channels: 0=R, 2=B)
        temp_diff = self.target_temperature - analysis.white_balance_temp
        if abs(temp_diff) >= 350.0:
            wb_factor = float(max(-0.12, min(0.12, temp_diff / 4200.0)))
            work[:, :, 0] *= 1.0 - wb_factor  # Red
            work[:, :, 2] *= 1.0 + wb_factor  # Blue
            work = np.clip(work, 0, 255)
            corrections["white_balance"] = round(wb_factor, 4)

        result = work.astype(np.uint8)

        # Compute scene percentiles to avoid brightening true black garments or darkening white shirts.
        full_l = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)[:, :, 0]
        p10 = float(np.percentile(full_l, 10)) / 255.0
        p90 = float(np.percentile(full_l, 90)) / 255.0

        # 2. Gentle gamma exposure lift ONLY when whole scene is genuinely under/over-exposed.
        if p90 < 0.58 and analysis.brightness < 0.34:
            exp_diff = self.target_exposure - analysis.exposure
            gamma = float(max(0.75, min(0.95, 1.0 - max(0.1, exp_diff) * 0.30)))
            inv_gamma = 1.0 / gamma
            lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
            result = cv2.LUT(result, lut)
            corrections["exposure"] = round(1.0 - gamma, 4)
        elif p10 > 0.62 and analysis.brightness > 0.84:
            gamma = 1.15
            inv_gamma = 1.0 / gamma
            lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
            result = cv2.LUT(result, lut)
            corrections["exposure"] = -0.15

        # 3. Bounded Lab L* lift only for dark underexposed frames (when highlights aren't already bright).
        scene_l_mean = float(np.mean(full_l)) / 255.0
        if scene_l_mean < 0.34 and p90 < 0.62:
            l_shift = float(min(24.0, (0.42 - scene_l_mean) * 140.0))
            lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + l_shift, 0, 255)
            result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
            corrections["brightness"] = round(l_shift, 2)

        # 4. Mild blended CLAHE when foreground contrast is flat without blowing whites/blacks.
        if fg_analysis.contrast < 0.22:
            lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
            clahe_l = clahe.apply(lab[:, :, 0])
            lab[:, :, 0] = np.clip(0.75 * lab[:, :, 0] + 0.25 * clahe_l, 0, 255).astype(np.uint8)
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            corrections["contrast"] = round(0.25, 4)

        if add_vignette:
            h, w = result.shape[:2]
            gx = cv2.getGaussianKernel(w, max(1.0, w * 0.7))
            gy = cv2.getGaussianKernel(h, max(1.0, h * 0.7))
            vig = gy * gx.T
            vig = vig / (float(vig.max()) or 1.0)
            vig = 1.0 - (1.0 - vig) * 0.15
            result = np.clip(result.astype(np.float32) * vig[:, :, None], 0, 255).astype(np.uint8)
            corrections["vignette"] = 0.15

        return result, corrections


def normalize_lighting(
    image_rgb: np.ndarray,
    target_brightness: float = 0.55,
    target_temperature: float = 6000.0,
    add_vignette: bool = False,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Normalize RGB image lighting and return (normalized_rgb, applied_corrections)."""
    normalizer = LightingNormalizer(
        target_brightness=target_brightness,
        target_temperature=target_temperature,
    )
    return normalizer.normalize(image_rgb, mask=mask, add_vignette=add_vignette)


def normalize_lighting_from_base64(
    image_base64: str,
    target_brightness: float = 0.55,
    target_temperature: float = 6000.0,
    add_vignette: bool = False,
) -> dict[str, Any]:
    """Backward-compatible helper for /lighting endpoint."""
    rgb = decode_image_to_rgb(image_base64)
    normalizer = LightingNormalizer(
        target_brightness=target_brightness,
        target_temperature=target_temperature,
    )
    original = normalizer.analyze(rgb)
    normalized, corrections = normalizer.normalize(rgb, add_vignette=add_vignette)
    return {
        "normalizedImage": encode_jpeg_data_url(normalized, quality=92),
        "originalAnalysis": {
            "brightness": round(original.brightness, 4),
            "contrast": round(original.contrast, 4),
            "colorTemperature": round(original.white_balance_temp),
            "exposure": round(original.exposure, 4),
            "uniformity": round(original.uniformity, 4),
        },
        "appliedCorrections": corrections,
    }


def smart_crop_bbox(
    image_rgb: np.ndarray,
    bbox: tuple[float, float, float, float],
    pad_ratio: float = 0.08,
    min_size: int = 32,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Crop an RGB image around a normalized bbox (x, y, w, h in 0..1) with smart padding
    and minimum output dimensions when the source image permits.
    Returns (crop_rgb, (x1, y1, x2, y2)).
    """
    h, w = image_rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Cannot crop from empty image")

    bx, by, bw, bh = [float(v) for v in bbox]
    # Defensive normalization if pixel coordinates (> 1.5) were accidentally supplied.
    if max(bx, by, bw, bh) > 1.5 and w > 2 and h > 2:
        bx /= float(w)
        bw /= float(w)
        by /= float(h)
        bh /= float(h)

    bx = max(0.0, min(1.0, bx))
    by = max(0.0, min(1.0, by))
    bw = max(0.01, min(1.0 - bx, bw))
    bh = max(0.01, min(1.0 - by, bh))

    px1 = int(round(bx * w))
    py1 = int(round(by * h))
    pw = max(1, int(round(bw * w)))
    ph = max(1, int(round(bh * h)))

    pad_x = max(4, int(round(pw * pad_ratio))) if pad_ratio > 0 else 0
    pad_top = max(4, int(round(ph * pad_ratio))) if pad_ratio > 0 else 0
    pad_bot = max(3, int(round(ph * pad_ratio * 0.75))) if pad_ratio > 0 else 0

    x1 = max(0, px1 - pad_x)
    y1 = max(0, py1 - pad_top)
    x2 = min(w, px1 + pw + pad_x)
    y2 = min(h, py1 + ph + pad_bot)

    # Enforce minimum crop size when image allows it.
    target_w = min(w, min_size)
    target_h = min(h, min_size)
    if (x2 - x1) < target_w:
        cx = (x1 + x2) // 2
        x1 = max(0, cx - target_w // 2)
        x2 = min(w, x1 + target_w)
        x1 = max(0, x2 - target_w)
    if (y2 - y1) < target_h:
        cy = (y1 + y2) // 2
        y1 = max(0, cy - target_h // 2)
        y2 = min(h, y1 + target_h)
        y1 = max(0, y2 - target_h)

    crop = image_rgb[y1:y2, x1:x2, :3].copy()
    return crop, (x1, y1, x2, y2)


def _get_rembg_session() -> Any:
    """Lazy-load rembg session ONLY when rembg is installed AND weights exist locally."""
    global _REMBG_SESSION, _REMBG_CHECKED
    if _REMBG_CHECKED:
        return _REMBG_SESSION
    _REMBG_CHECKED = True

    try:
        import rembg  # type: ignore
    except Exception:
        return None

    u2net_home = os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net"))
    model_name = os.environ.get("ALICEVISION_REMBG_MODEL", "u2net")
    weight_path = os.path.join(u2net_home, f"{model_name}.onnx")
    allow_download = os.environ.get("ALICEVISION_ALLOW_REMBG_DOWNLOAD") == "1"

    if not os.path.exists(weight_path) and not allow_download:
        logger.debug("rembg installed but %s not cached; using deterministic OpenCV matting", weight_path)
        return None

    try:
        _REMBG_SESSION = rembg.new_session(model_name)
    except Exception as exc:
        logger.warning("rembg session init failed (%s); falling back to OpenCV cutout", exc)
        _REMBG_SESSION = None
    return _REMBG_SESSION


def _remove_bg_with_rembg(crop_rgb: np.ndarray) -> np.ndarray | None:
    """Run optional rembg background removal if session is available or rembg.remove works."""
    session = _get_rembg_session()
    if session is None:
        return None
    try:
        import rembg  # type: ignore

        pil_in = Image.fromarray(crop_rgb, mode="RGB")
        buf = io.BytesIO()
        pil_in.save(buf, format="PNG")
        out_bytes = rembg.remove(buf.getvalue(), session=session)
        rgba = np.array(Image.open(io.BytesIO(out_bytes)).convert("RGBA"), dtype=np.uint8)
        return rgba
    except Exception as exc:
        logger.warning("rembg removal failed (%s); falling back to OpenCV cutout", exc)
        return None


def _keep_central_garment_components(fg_mask: np.ndarray) -> np.ndarray:
    """Retain the main central garment component and close supporting parts, dropping edge clutter."""
    h, w = fg_mask.shape
    binary = (fg_mask > 0).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return fg_mask

    total_area = float(h * w)
    min_area = max(32.0, total_area * 0.008)
    cx_img, cy_img = (w - 1) / 2.0, (h - 1) / 2.0
    max_dist = max(1.0, float(np.hypot(cx_img, cy_img)))

    candidates: list[tuple[int, float, float]] = []
    for lid in range(1, num_labels):
        area = float(stats[lid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = float(centroids[lid][0]), float(centroids[lid][1])
        dist_norm = float(np.hypot(cx - cx_img, cy - cy_img)) / max_dist
        proximity = max(0.05, 1.0 - dist_norm)
        score = area * (proximity ** 1.6)
        candidates.append((lid, area, score))

    if not candidates:
        return fg_mask

    candidates.sort(key=lambda item: item[2], reverse=True)
    main_id, main_area, _ = candidates[0]
    mx = int(stats[main_id, cv2.CC_STAT_LEFT])
    my = int(stats[main_id, cv2.CC_STAT_TOP])
    mw = int(stats[main_id, cv2.CC_STAT_WIDTH])
    mh = int(stats[main_id, cv2.CC_STAT_HEIGHT])
    margin = max(6, int(round(min(h, w) * 0.05)))

    keep_ids = {main_id}
    for lid, area, _ in candidates[1:]:
        lx = int(stats[lid, cv2.CC_STAT_LEFT])
        ly = int(stats[lid, cv2.CC_STAT_TOP])
        lw = int(stats[lid, cv2.CC_STAT_WIDTH])
        lh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lid][0]), float(centroids[lid][1])

        overlaps_main = not (
            lx + lw < mx - margin
            or lx > mx + mw + margin
            or ly + lh < my - margin
            or ly > my + mh + margin
        )
        is_central = (0.12 * w <= cx <= 0.88 * w) and (0.08 * h <= cy <= 0.92 * h)
        if area >= main_area * 0.30 or (overlaps_main and area >= main_area * 0.12) or (is_central and area >= main_area * 0.15):
            keep_ids.add(lid)

    return np.isin(labels, list(keep_ids))


def _opencv_border_flood_grabcut_alpha(crop_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Deterministic offline cutout combining border-Lab flood-fill + downscaled GrabCut.
    Always produces a valid uint8 alpha mask (0..255) and confidence score.
    """
    h, w = crop_rgb.shape[:2]
    if h < 8 or w < 8:
        return np.full((h, w), 255, dtype=np.uint8), 0.5

    # Work at capped resolution for fast (<25ms) deterministic GrabCut.
    max_side = max(h, w)
    scale = min(1.0, 260.0 / float(max_side))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    small_rgb = cv2.resize(crop_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else crop_rgb
    small_lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample border band (top/bottom + sides) to model background.
    b_thick = max(2, min(4, min(sh, sw) // 12))
    border_pixels = np.concatenate([
        small_lab[:b_thick, :, :].reshape(-1, 3),
        small_lab[-b_thick:, :, :].reshape(-1, 3),
        small_lab[:, :b_thick, :].reshape(-1, 3),
        small_lab[:, -b_thick:, :].reshape(-1, 3),
    ], axis=0)
    bg_lab = np.median(border_pixels, axis=0)
    border_dists = np.linalg.norm(border_pixels - bg_lab[None, :], axis=1)
    bg_spread = float(np.median(border_dists))

    dist_map = np.linalg.norm(small_lab - bg_lab[None, None, :], axis=2)
    thresh = float(np.clip(max(bg_spread * 2.5, 13.0), 13.0, 27.0))

    # Protect dark/contrasting foregrounds and edge-separated tone-on-tone garments against border flood.
    bg_l = float(bg_lab[0])
    l_chan = small_lab[:, :, 0]
    gray_small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    if bg_spread < 8.0:
        edge_barrier = edge_mag > 32.0
    else:
        edge_barrier = (edge_mag > 45.0) & (dist_map > thresh * 0.45)
    edge_barrier = cv2.dilate(edge_barrier.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    edge_barrier[:2, :] = False
    edge_barrier[-2:, :] = False
    edge_barrier[:, :2] = False
    edge_barrier[:, -2:] = False
    candidate_bg = (dist_map <= thresh) & (~edge_barrier)
    if bg_l > 175.0:
        candidate_bg = candidate_bg & (l_chan >= bg_l - 60.0)
    elif bg_l < 80.0:
        candidate_bg = candidate_bg & (l_chan <= bg_l + 60.0)

    # Fast C++ connected-component flood from outer image edges.
    num_cc, cc_labels = cv2.connectedComponents(candidate_bg.astype(np.uint8), connectivity=4)
    edge_labels = set(np.unique(cc_labels[0, :]).tolist())
    edge_labels.update(np.unique(cc_labels[-1, :]).tolist())
    edge_labels.update(np.unique(cc_labels[:, 0]).tolist())
    edge_labels.update(np.unique(cc_labels[:, -1]).tolist())
    edge_labels.discard(0)

    border_bg_mask = np.isin(cc_labels, list(edge_labels)) if edge_labels else np.zeros((sh, sw), dtype=bool)
    strong_bg = border_bg_mask & (dist_map <= thresh * 0.85)

    # Construct GrabCut mask.
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    pad_y = max(1, int(round(sh * 0.07)))
    pad_x = max(1, int(round(sw * 0.08)))
    gc_mask[pad_y : sh - pad_y, pad_x : sw - pad_x] = cv2.GC_PR_FGD

    # Mark high-confidence inner core foreground.
    core_y1, core_y2 = int(round(sh * 0.22)), max(int(round(sh * 0.78)), int(round(sh * 0.22)) + 1)
    core_x1, core_x2 = int(round(sw * 0.28)), max(int(round(sw * 0.72)), int(round(sw * 0.28)) + 1)
    core_fg = np.zeros((sh, sw), dtype=bool)
    core_fg[core_y1:core_y2, core_x1:core_x2] = True
    definite_fg = core_fg & (~border_bg_mask) & (dist_map >= thresh * 1.15)

    gc_mask[border_bg_mask] = cv2.GC_PR_BGD
    gc_mask[strong_bg] = cv2.GC_BGD
    gc_mask[definite_fg] = cv2.GC_FGD

    has_bg = bool(np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)))
    has_fg = bool(np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)))

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    fg_small = None
    if has_bg and has_fg:
        try:
            cv2.grabCut(
                small_rgb,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                3,
                cv2.GC_INIT_WITH_MASK,
            )
            fg_small = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        except cv2.error:
            fg_small = None

    if fg_small is None or float(np.mean(fg_small)) < 0.06:
        # Retry with safe inset rectangle initialization.
        rect_mask = np.zeros((sh, sw), dtype=np.uint8)
        rx1 = max(1, int(round(sw * 0.06)))
        ry1 = max(1, int(round(sh * 0.05)))
        rw = max(4, sw - 2 * rx1)
        rh = max(4, sh - 2 * ry1)
        try:
            cv2.grabCut(
                small_rgb,
                rect_mask,
                (rx1, ry1, rw, rh),
                np.zeros((1, 65), dtype=np.float64),
                np.zeros((1, 65), dtype=np.float64),
                3,
                cv2.GC_INIT_WITH_RECT,
            )
            fg_small = (rect_mask == cv2.GC_FGD) | (rect_mask == cv2.GC_PR_FGD)
        except cv2.error:
            fg_small = ~border_bg_mask

    # Guard against confident border flood leaking back into foreground.
    fg_small = fg_small & (~strong_bg)

    # If border-flood alone gives a clean central foreground while GrabCut collapsed, blend.
    flood_fg = ~border_bg_mask
    if float(np.mean(fg_small)) < 0.05 and float(np.mean(flood_fg)) >= 0.08:
        fg_small = flood_fg

    # Tone-on-tone guard (e.g., beige hat on beige wall): if GrabCut's color GMM collapsed
    # while the contour-blocked border flood enclosed a clean central silhouette, union them.
    flood_fg_eroded = cv2.erode(flood_fg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    flood_fg_central = _keep_central_garment_components(flood_fg_eroded)
    flood_ratio = float(np.mean(flood_fg_central))
    gc_ratio = float(np.mean(fg_small))
    if gc_ratio < 0.24 and 0.15 <= flood_ratio <= 0.78 and gc_ratio < flood_ratio * 0.55:
        fg_small = fg_small | flood_fg_central

    fg_small = _keep_central_garment_components(fg_small)
    fg_ratio = float(np.mean(fg_small))

    # Final fallback if foreground is still degenerate (< 4%).
    if fg_ratio < 0.04:
        yy, xx = np.ogrid[:sh, :sw]
        cy_e, cx_e = (sh - 1) / 2.0, (sw - 1) / 2.0
        ell = (((yy - cy_e) / max(1.0, sh * 0.42)) ** 2 + ((xx - cx_e) / max(1.0, sw * 0.40)) ** 2) <= 1.0
        fg_small = ell
        fg_ratio = float(np.mean(fg_small))

    # Morphological hole fill & smooth upsampling to full crop resolution.
    mask_u8 = fg_small.astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_k, iterations=1)

    if scale < 1.0:
        alpha = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        alpha = mask_u8

    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.75)
    # Crisp core while keeping 1px anti-aliased transition.
    alpha = np.where(alpha > 210, 255, np.where(alpha < 35, 0, alpha)).astype(np.uint8)

    # Confidence from separation & foreground ratio.
    fg_bool = alpha > 128
    if np.any(fg_bool) and np.any(~fg_bool):
        full_lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        fg_med = np.median(full_lab[fg_bool], axis=0)
        bg_med = np.median(full_lab[~fg_bool], axis=0)
        sep = float(np.linalg.norm(fg_med - bg_med))
        sep_score = min(1.0, sep / 45.0)
    else:
        sep_score = 0.4

    ratio_score = 1.0 if 0.12 <= fg_ratio <= 0.85 else 0.65
    confidence = float(round(max(0.35, min(0.95, 0.35 + 0.45 * sep_score + 0.15 * ratio_score)), 3))
    return alpha, confidence


def remove_background(
    crop_rgb: np.ndarray,
    prefer_rembg: bool = True,
    add_white_background: bool = False,
) -> tuple[np.ndarray, float, str]:
    """
    Remove background from an RGB garment crop.
    Uses rembg when installed and locally cached; otherwise runs deterministic
    OpenCV Border-Flood + GrabCut alpha matting.
    Returns (rgba_uint8, mask_confidence, method_name).
    """
    rgb = crop_rgb[:, :, :3].astype(np.uint8)
    h, w = rgb.shape[:2]

    if prefer_rembg:
        rembg_rgba = _remove_bg_with_rembg(rgb)
        if rembg_rgba is not None and rembg_rgba.shape[:2] == (h, w):
            alpha = rembg_rgba[:, :, 3]
            fg_ratio = float(np.mean(alpha > 128))
            if 0.03 <= fg_ratio <= 0.97:
                rgba = rembg_rgba
                if add_white_background:
                    rgba = _composite_on_white(rgba)
                return rgba, 0.94, "rembg"

    alpha, conf = _opencv_border_flood_grabcut_alpha(rgb)
    rgba = np.dstack([rgb, alpha]).astype(np.uint8)
    if add_white_background:
        rgba = _composite_on_white(rgba)
    return rgba, conf, "grabcut_border_flood"


def _composite_on_white(rgba: np.ndarray) -> np.ndarray:
    """Alpha-composite RGBA image onto pure white while preserving RGBA shape."""
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    white = np.full_like(rgb, 255.0)
    comp = np.clip(rgb * a + white * (1.0 - a), 0, 255).astype(np.uint8)
    alpha = np.full((rgba.shape[0], rgba.shape[1], 1), 255, dtype=np.uint8)
    return np.concatenate([comp, alpha], axis=-1)


def segment_garment_crop(
    frame_rgb: np.ndarray,
    bbox: tuple[float, float, float, float],
    pad_ratio: float = 0.08,
    normalize_crop_lighting: bool = True,
    prefer_rembg: bool = True,
) -> SegmentedGarment:
    """
    Full segmentation pipeline for one detected garment bbox:
    1. Smart padded crop from frame_rgb
    2. Background removal (rembg if available else OpenCV GrabCut + border-flood)
    3. Color-safe lighting & white-balance normalization
    4. Encode JPEG crop_base64 and PNG cutout_base64
    """
    raw_crop_rgb, pixel_bbox = smart_crop_bbox(frame_rgb, bbox, pad_ratio=pad_ratio)
    cutout_rgba, mask_conf, method = remove_background(raw_crop_rgb, prefer_rembg=prefer_rembg)
    alpha_mask = cutout_rgba[:, :, 3].copy()

    lighting_applied: dict[str, float] = {}
    if normalize_crop_lighting:
        norm_rgb, lighting_applied = normalize_lighting(
            raw_crop_rgb,
            mask=alpha_mask > 128,
            add_vignette=False,
        )
        crop_rgb = norm_rgb
        cutout_rgba = np.dstack([norm_rgb, alpha_mask]).astype(np.uint8)
    else:
        crop_rgb = raw_crop_rgb

    crop_base64 = encode_jpeg_data_url(crop_rgb, quality=88)
    cutout_base64 = encode_png_data_url(cutout_rgba)

    return SegmentedGarment(
        crop_rgb=crop_rgb,
        raw_crop_rgb=raw_crop_rgb,
        cutout_rgba=cutout_rgba,
        alpha_mask=alpha_mask,
        crop_base64=crop_base64,
        cutout_base64=cutout_base64,
        pixel_bbox=pixel_bbox,
        mask_confidence=mask_conf,
        method=method,
        lighting_applied=lighting_applied,
    )


def segment_full_image(
    image_data: str | bytes | np.ndarray,
    add_white_background: bool = False,
    prefer_rembg: bool = True,
) -> dict[str, Any]:
    """Backward-compatible helper for /segment endpoint."""
    rgb = decode_image_to_rgb(image_data)
    rgba, conf, method = remove_background(
        rgb,
        prefer_rembg=prefer_rembg,
        add_white_background=add_white_background,
    )
    out_b64 = encode_png_data_url(rgba)
    return {
        "success": True,
        "image": out_b64,
        "cutout": out_b64,
        "confidence": conf,
        "method": method,
        "transparent": not add_white_background,
        "dimensions": {"width": int(rgba.shape[1]), "height": int(rgba.shape[0])},
    }
