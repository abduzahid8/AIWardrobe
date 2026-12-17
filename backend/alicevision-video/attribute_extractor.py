"""
Foreground-Masked Garment Attribute Extractor.

Provides deterministic, dependency-clean (OpenCV + NumPy + Pillow only) extraction of:
- Dominant foreground color hex (#RRGGBB) and canonical color name via Lab clustering
- Pattern classification (solid | striped | checkered | plaid | printed | textured)
- 48-bin L2-normalized Lab/HSV color histogram for cross-frame Re-ID
- 64-bit perceptual dHash for crop similarity matching
- Optional category/texture-aware material cue estimation
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

CANONICAL_COLORS: tuple[str, ...] = (
    "black",
    "white",
    "grey",
    "beige",
    "cream",
    "brown",
    "red",
    "pink",
    "orange",
    "yellow",
    "green",
    "teal",
    "blue",
    "navy",
    "purple",
    "multicolor",
)

CANONICAL_COLOR_HEX: dict[str, str] = {
    "black": "#111111",
    "white": "#FFFFFF",
    "grey": "#808080",
    "beige": "#D6C5AD",
    "cream": "#F5F0E1",
    "brown": "#7B4B2A",
    "red": "#C62828",
    "pink": "#E989A5",
    "orange": "#E66C2C",
    "yellow": "#E6C229",
    "green": "#2E7D32",
    "teal": "#008080",
    "blue": "#2563EB",
    "navy": "#1B2A4A",
    "purple": "#7B2CBF",
    "multicolor": "#6B7280",
}

CANONICAL_PATTERNS: tuple[str, ...] = (
    "solid",
    "striped",
    "checkered",
    "plaid",
    "printed",
    "textured",
)

_COLOR_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("multicolor", "multi-color", "multi color", "rainbow", "patterned", "tie-dye", "camo"), "multicolor"),
    (("navy", "midnight blue", "dark blue", "marine"), "navy"),
    (("teal", "turquoise", "aqua", "cyan", "seafoam", "petrol"), "teal"),
    (("black", "jet black", "ebony", "obsidian", "onyx"), "black"),
    (("charcoal", "slate", "graphite", "dark grey", "dark gray", "grey", "gray", "silver", "ash", "heather gray", "heather grey"), "grey"),
    (("cream", "ecru", "vanilla", "champagne", "bone", "buttercream"), "cream"),
    (("white", "ivory", "off-white", "off white", "snow", "eggshell", "chalk"), "white"),
    (("beige", "tan", "khaki", "sand", "taupe", "oatmeal", "stone", "nude", "biscuit"), "beige"),
    (("brown", "camel", "chocolate", "espresso", "mocha", "cognac", "chestnut", "saddle", "umber", "walnut", "mahogany"), "brown"),
    (("pink", "rose", "blush", "coral", "salmon", "fuchsia", "magenta", "mauve", "dusty rose"), "pink"),
    (("red", "burgundy", "maroon", "wine", "crimson", "scarlet", "cherry", "garnet", "oxblood"), "red"),
    (("orange", "terracotta", "rust", "burnt orange", "amber", "apricot", "peach", "tangerine"), "orange"),
    (("yellow", "mustard", "gold", "lemon", "ochre", "canary", "saffron"), "yellow"),
    (("green", "olive", "sage", "mint", "forest", "emerald", "lime", "moss", "hunter", "khaki green", "army"), "green"),
    (("blue", "denim", "indigo", "cobalt", "royal blue", "sky blue", "light blue", "baby blue", "slate blue", "chambray"), "blue"),
    (("purple", "violet", "lavender", "lilac", "plum", "eggplant", "aubergine", "amethyst"), "purple"),
)

_PATTERN_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("plaid", "tartan", "madras", "glen check", "prince of wales"), "plaid"),
    (("checkered", "checked", "check", "gingham", "houndstooth", "windowpane", "argyle", "tattersall", "grid"), "checkered"),
    (("striped", "stripe", "pinstripe", "breton", "rugby"), "striped"),
    (("printed", "print", "floral", "polka", "dot", "graphic", "abstract", "geometric", "animal", "leopard", "zebra", "camo", "paisley", "tropical", "tie-dye", "motif", "logo"), "printed"),
    (("textured", "ribbed", "knit", "cable", "waffle", "quilted", "heathered", "marled", "melange", "corduroy", "boucle", "tweed", "herringbone", "fleece", "jacquard", "pleated"), "textured"),
    (("solid", "plain", "none", "uniform"), "solid"),
)


@dataclass
class ExtractedAttributes:
    """Visual and perceptual attributes extracted from a garment crop/cutout."""

    color: str
    color_hex: str
    pattern: str
    material: str | None
    color_hist: list[float]
    crop_dhash: str
    palette: list[dict[str, Any]]
    pattern_confidence: float = 0.0


def rgb_to_hex(rgb: Sequence[int | float]) -> str:
    """Convert an RGB triplet (0..255) into uppercase #RRGGBB hex string."""
    r = int(max(0, min(255, round(float(rgb[0])))))
    g = int(max(0, min(255, round(float(rgb[1])))))
    b = int(max(0, min(255, round(float(rgb[2])))))
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
    """Parse #RRGGBB hex string to an (R, G, B) tuple."""
    cleaned = (color_hex or "").strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return (128, 128, 128)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (128, 128, 128)


def normalize_hex(color_hex: str | None, fallback_color: str = "grey") -> str:
    """Validate and normalize a #RRGGBB string, falling back to canonical color hex."""
    if isinstance(color_hex, str):
        cleaned = color_hex.strip()
        if cleaned.startswith("#") and len(cleaned) == 7:
            try:
                int(cleaned[1:], 16)
                return f"#{cleaned[1:].upper()}"
            except ValueError:
                pass
        if len(cleaned) == 6:
            try:
                int(cleaned, 16)
                return f"#{cleaned.upper()}"
            except ValueError:
                pass
    return canonical_color_hex(fallback_color)


def normalize_color_name(raw_color: str | None) -> str:
    """Map any free-text color name onto the 16 canonical color names."""
    if not raw_color or not isinstance(raw_color, str):
        return "grey"
    cleaned = raw_color.strip().lower()
    if not cleaned:
        return "grey"
    if cleaned in CANONICAL_COLORS:
        return cleaned
    for tokens, canonical in _COLOR_SYNONYMS:
        if any(tok in cleaned for tok in tokens):
            return canonical
    return "grey"


def canonical_color_hex(color_name: str | None) -> str:
    """Return canonical #RRGGBB hex for a color name."""
    canonical = normalize_color_name(color_name)
    return CANONICAL_COLOR_HEX.get(canonical, "#808080")


def normalize_pattern_name(raw_pattern: str | None) -> str:
    """Map any free-text pattern string onto the 6 canonical pattern classes."""
    if not raw_pattern or not isinstance(raw_pattern, str):
        return "solid"
    cleaned = raw_pattern.strip().lower()
    if not cleaned:
        return "solid"
    if cleaned in CANONICAL_PATTERNS:
        return cleaned
    for tokens, canonical in _PATTERN_SYNONYMS:
        if any(tok in cleaned for tok in tokens):
            return canonical
    return "solid"


def _rgb_triplet_to_lab_star(rgb: Sequence[int | float]) -> tuple[float, float, float]:
    """Convert a single sRGB (0..255) triplet to CIE (L*, a*, b*)."""
    arr = np.uint8([[[
        int(max(0, min(255, round(float(rgb[0]))))),
        int(max(0, min(255, round(float(rgb[1]))))),
        int(max(0, min(255, round(float(rgb[2]))))),
    ]]])
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0]
    return (float(lab[0]) * (100.0 / 255.0), float(lab[1]) - 128.0, float(lab[2]) - 128.0)


def color_delta_e(hex_a: str, hex_b: str) -> float:
    """Compute perceptual CIE76 Delta-E distance between two #RRGGBB colors."""
    la, aa, ba = _rgb_triplet_to_lab_star(hex_to_rgb(hex_a))
    lb, ab, bb = _rgb_triplet_to_lab_star(hex_to_rgb(hex_b))
    return math.sqrt((la - lb) ** 2 + (aa - ab) ** 2 + (ba - bb) ** 2)


def classify_rgb_to_canonical(rgb: Sequence[int | float]) -> str:
    """Classify an RGB color into one of the canonical single colors using CIE Lab + HSV."""
    r = int(max(0, min(255, round(float(rgb[0])))))
    g = int(max(0, min(255, round(float(rgb[1])))))
    b = int(max(0, min(255, round(float(rgb[2])))))

    l_star, a_star, b_star = _rgb_triplet_to_lab_star((r, g, b))
    chroma = math.hypot(a_star, b_star)

    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0, 0]
    h_deg = float(hsv[0]) * 2.0  # 0..360
    s_norm = float(hsv[1]) / 255.0
    v_norm = float(hsv[2]) / 255.0

    # Deep dark shades: separate dark navy / dark brown from black.
    if l_star < 20.0 or (v_norm < 0.20 and s_norm < 0.45):
        if 195.0 <= h_deg <= 255.0 and b - r >= 12 and s_norm >= 0.30 and l_star >= 8.0:
            return "navy"
        if 10.0 <= h_deg <= 45.0 and r - b >= 14 and s_norm >= 0.35 and l_star >= 10.0:
            return "brown"
        return "black"

    # Bright neutral shades: white vs cream vs light grey.
    if l_star >= 88.0 and chroma < 11.0 and s_norm < 0.14:
        if b_star >= 5.5 and (r - b) >= 10:
            return "cream"
        return "white"

    # Warm cream / ivory / off-white.
    if l_star >= 82.0 and chroma < 24.0 and b_star >= 6.0 and r >= g - 4 and r - b >= 10:
        return "cream"

    # Low-chroma greys and warm beiges/tans.
    if chroma < 11.5 and s_norm < 0.18:
        if l_star < 24.0:
            return "black"
        if l_star > 90.0:
            return "white"
        if b_star >= 6.5 and l_star >= 58.0:
            return "beige"
        return "grey"

    # Warm beige / khaki / sand (moderate lightness, moderate warm chroma).
    if 52.0 <= l_star <= 85.0 and 10.0 <= chroma <= 34.0 and 22.0 <= h_deg <= 55.0 and b_star > 8.0 and a_star < 12.0:
        return "beige"

    # Chromatic classification by hue angle + lightness.
    if 195.0 <= h_deg <= 258.0:
        if l_star < 28.0 and v_norm < 0.50:
            return "navy"
        if v_norm < 0.42 and s_norm > 0.30:
            return "navy"
        return "blue"

    if 158.0 <= h_deg < 195.0:
        # Distinguish greenish-teal vs pure green vs cyan-blue.
        if h_deg >= 165.0 or (b >= g * 0.78 and s_norm >= 0.25):
            return "teal"
        return "green"

    if 72.0 <= h_deg < 158.0:
        # Low-saturation warm olive near 65-80 can still be green if a* < 0 or g >= r.
        if h_deg < 82.0 and r > g + 8 and l_star >= 55.0:
            return "yellow" if chroma >= 35.0 else "beige"
        return "green"

    if 46.0 <= h_deg < 72.0:
        if l_star < 42.0 and s_norm < 0.55:
            return "green" if a_star <= 0.0 else "brown"
        if chroma < 26.0 and l_star >= 55.0:
            return "beige"
        return "yellow"

    if 18.0 <= h_deg < 46.0:
        if l_star < 52.0 or (s_norm < 0.52 and l_star < 68.0):
            return "brown"
        if chroma < 30.0 and l_star >= 62.0:
            return "beige"
        return "orange"

    if 258.0 < h_deg < 320.0:
        if l_star > 66.0 and s_norm < 0.45 and h_deg > 295.0:
            return "pink"
        return "purple"

    # Red / Pink sector: 320..360 or 0..18
    if h_deg >= 320.0 or h_deg < 18.0:
        # High lightness / rose / blush / coral -> pink; deep saturated crimson/burgundy -> red.
        if (l_star >= 62.0 and (h_deg >= 320.0 or s_norm < 0.72)) or (h_deg >= 325.0 and l_star >= 52.0):
            return "pink"
        if l_star < 34.0 and 5.0 <= h_deg < 22.0 and s_norm < 0.55:
            return "brown"
        return "red"

    return "grey"


def _ensure_rgb_and_mask(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize input image to uint8 RGB (H, W, 3) and boolean foreground mask (H, W)."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")

    if image.ndim == 2:
        rgb = np.stack([image, image, image], axis=-1)
    elif image.shape[2] == 4:
        rgb = image[:, :, :3]
        if mask is None:
            mask = image[:, :, 3] > 128
    else:
        rgb = image[:, :, :3]

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    h, w = rgb.shape[:2]
    if mask is None:
        fg_mask = np.ones((h, w), dtype=bool)
    else:
        fg_mask = np.asarray(mask)
        if fg_mask.ndim == 3:
            fg_mask = fg_mask[:, :, 0]
        if fg_mask.shape[:2] != (h, w):
            fg_mask = cv2.resize(
                fg_mask.astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
        fg_mask = fg_mask > (127 if fg_mask.dtype == np.uint8 and fg_mask.max() > 1 else 0)

    return rgb, fg_mask


def extract_foreground_pixels(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    erode_interior: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract interior RGB foreground pixels (ignoring alpha=0 background and border halos).
    Returns (pixels_rgb_Nx3, effective_bool_mask).
    """
    rgb, fg_mask = _ensure_rgb_and_mask(image, mask)
    h, w = fg_mask.shape

    if int(np.count_nonzero(fg_mask)) < 16:
        # Fallback to central 60% crop when mask is empty/degenerate.
        y1, y2 = int(h * 0.2), max(int(h * 0.8), int(h * 0.2) + 1)
        x1, x2 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
        fg_mask = np.zeros((h, w), dtype=bool)
        fg_mask[y1:y2, x1:x2] = True

    effective_mask = fg_mask
    if erode_interior and int(np.count_nonzero(fg_mask)) > 200:
        k_size = 5 if min(h, w) >= 64 else 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        eroded = cv2.erode(fg_mask.astype(np.uint8) * 255, kernel, iterations=1) > 127
        if int(np.count_nonzero(eroded)) >= max(64, int(np.count_nonzero(fg_mask) * 0.25)):
            effective_mask = eroded

    pixels = rgb[effective_mask]
    if pixels.size == 0:
        pixels = rgb.reshape(-1, 3)
        effective_mask = np.ones((h, w), dtype=bool)
    return pixels, effective_mask


def extract_dominant_colors(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    k: int = 4,
    sample_limit: int = 12000,
) -> tuple[str, str, list[dict[str, Any]]]:
    """
    Cluster interior foreground pixels in CIE Lab space (deterministic) to obtain:
    - canonical color name (including 'multicolor' when genuinely multi-hued)
    - dominant #RRGGBB color_hex
    - sorted palette entries [{color, hex, rgb, ratio}]
    """
    pixels_rgb, _ = extract_foreground_pixels(image_rgb, mask=mask, erode_interior=True)
    n_pix = len(pixels_rgb)
    if n_pix == 0:
        return ("grey", "#808080", [])

    if n_pix > sample_limit:
        idx = np.linspace(0, n_pix - 1, sample_limit, dtype=np.int64)
        sampled_rgb = pixels_rgb[idx]
    else:
        sampled_rgb = pixels_rgb

    sampled_lab = cv2.cvtColor(sampled_rgb.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    unique_count = len(np.unique(sampled_lab, axis=0))
    n_clusters = max(1, min(k, unique_count, len(sampled_lab)))

    if n_clusters == 1:
        median_rgb = np.median(sampled_rgb, axis=0)
        hex_code = rgb_to_hex(median_rgb)
        cname = classify_rgb_to_canonical(median_rgb)
        palette = [{
            "color": cname,
            "hex": hex_code,
            "rgb": [int(round(v)) for v in median_rgb],
            "ratio": 1.0,
        }]
        return (cname, hex_code, palette)

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers_lab = cv2.kmeans(
        sampled_lab.astype(np.float32),
        n_clusters,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )

    counts = np.bincount(labels.flatten(), minlength=n_clusters)
    order = np.argsort(-counts)
    total = float(counts.sum()) or 1.0

    palette: list[dict[str, Any]] = []
    for cid in order:
        if counts[cid] == 0:
            continue
        lab_center = np.clip(np.round(centers_lab[cid]), 0, 255).astype(np.uint8).reshape(1, 1, 3)
        rgb_center = cv2.cvtColor(lab_center, cv2.COLOR_LAB2RGB)[0, 0]
        rgb_tuple = (int(rgb_center[0]), int(rgb_center[1]), int(rgb_center[2]))
        hex_code = rgb_to_hex(rgb_tuple)
        cname = classify_rgb_to_canonical(rgb_tuple)
        palette.append({
            "color": cname,
            "hex": hex_code,
            "rgb": list(rgb_tuple),
            "ratio": round(float(counts[cid]) / total, 4),
        })

    if not palette:
        return ("grey", "#808080", [])

    primary_hex = palette[0]["hex"]
    primary_color = palette[0]["color"]

    # Check whether the garment is genuinely multicolor rather than shaded solid fabric.
    significant = [p for p in palette if p["ratio"] >= 0.17]
    if len(significant) >= 2:
        c0_lab = _rgb_triplet_to_lab_star(significant[0]["rgb"])
        distinct_clusters = 0
        for item in significant[1:]:
            ci_lab = _rgb_triplet_to_lab_star(item["rgb"])
            chromatic_dist = math.hypot(c0_lab[1] - ci_lab[1], c0_lab[2] - ci_lab[2])
            full_delta = math.sqrt(
                (c0_lab[0] - ci_lab[0]) ** 2
                + (c0_lab[1] - ci_lab[1]) ** 2
                + (c0_lab[2] - ci_lab[2]) ** 2
            )
            name_differs = item["color"] != primary_color
            # High-contrast black+white/navy+white or genuinely distinct chromatic hues.
            high_contrast_achromatic = (
                name_differs
                and full_delta >= 52.0
                and item["ratio"] >= 0.22
                and not ({primary_color, item["color"]} <= {"cream", "beige", "white"})
            )
            strong_hue_contrast = (
                name_differs
                and chromatic_dist >= 26.0
                and full_delta >= 30.0
                and item["ratio"] >= 0.18
                and not ({primary_color, item["color"]} <= {"blue", "navy"})
                and not ({primary_color, item["color"]} <= {"cream", "beige"})
            )
            if high_contrast_achromatic or strong_hue_contrast:
                distinct_clusters += 1

        if distinct_clusters >= 1:
            primary_color = "multicolor"

    return (primary_color, primary_hex, palette)


def compute_color_histogram(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> list[float]:
    """
    Compute a 48-bin L2-normalized Lab/HSV color histogram on foreground pixels only:
    - 8 bins L*, 8 bins a*, 8 bins b* (24 Lab bins)
    - 12 bins H (weighted by S to suppress achromatic hue noise), 6 bins S, 6 bins V (24 HSV bins)
    Total length = 48.
    """
    rgb, fg_mask = _ensure_rgb_and_mask(image_rgb, mask)
    if int(np.count_nonzero(fg_mask)) == 0:
        fg_mask = np.ones(rgb.shape[:2], dtype=bool)

    fg_rgb = rgb[fg_mask].reshape(1, -1, 3)
    fg_lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    fg_hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3)

    n = float(len(fg_rgb[0])) or 1.0

    hist_l = np.histogram(fg_lab[:, 0], bins=8, range=(0, 256))[0].astype(np.float32) / n
    hist_a = np.histogram(fg_lab[:, 1], bins=8, range=(0, 256))[0].astype(np.float32) / n
    hist_b = np.histogram(fg_lab[:, 2], bins=8, range=(0, 256))[0].astype(np.float32) / n

    hue_weights = np.clip(fg_hsv[:, 1].astype(np.float32) / 32.0, 0.0, 1.0)
    hist_h = np.histogram(fg_hsv[:, 0], bins=12, range=(0, 180), weights=hue_weights)[0].astype(np.float32) / n
    hist_s = np.histogram(fg_hsv[:, 1], bins=6, range=(0, 256))[0].astype(np.float32) / n
    hist_v = np.histogram(fg_hsv[:, 2], bins=6, range=(0, 256))[0].astype(np.float32) / n

    vec = np.concatenate([hist_l, hist_a, hist_b, hist_h, hist_s, hist_v]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm

    return [round(float(x), 6) for x in vec.tolist()]


def compute_dhash(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    hash_size: int = 8,
) -> str:
    """Compute a 64-bit perceptual difference hash (16-char lowercase hex string)."""
    rgb, fg_mask = _ensure_rgb_and_mask(image_rgb, mask)
    work = rgb
    if mask is not None or image_rgb.ndim == 3 and image_rgb.shape[2] == 4:
        # Composite transparent pixels onto neutral grey so background doesn't dominate edges.
        if not np.all(fg_mask):
            work = rgb.copy()
            work[~fg_mask] = (128, 128, 128)

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]

    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return f"{value:0{hex_len}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute Hamming distance between two hex dHash strings."""
    if not hash_a or not hash_b:
        return 64
    try:
        xor = int(hash_a, 16) ^ int(hash_b, 16)
        return xor.bit_count()
    except ValueError:
        return 64


def dhash_similarity(hash_a: str, hash_b: str) -> float:
    """Normalized [0, 1] similarity between two 64-bit hex dHashes."""
    dist = hamming_distance(hash_a, hash_b)
    return max(0.0, 1.0 - dist / 64.0)


def _row_col_spectral_peaks(arr: np.ndarray) -> tuple[float, float]:
    """
    Measure horizontal and vertical periodic pattern strength WITHOUT row/column averaging
    cancellation (so alternating checkerboards retain full spectral peaks in both axes!).
    Zero-pads 4x before FFT so fractional cycle counts never drop peak prominence.
    Returns (horizontal_periodicity, vertical_periodicity).
    """
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        return (0.0, 0.0)

    h, w = arr.shape[:2]
    pad_w = max(256, 4 * w)
    pad_h = max(256, 4 * h)

    r_centered = arr.astype(np.float32) - np.mean(arr, axis=1, keepdims=True)
    r_std = float(np.mean(np.std(r_centered, axis=1)))
    r_win = r_centered * np.hanning(w)[None, :]
    r_spec = np.mean(np.abs(np.fft.rfft(r_win, n=pad_w, axis=1)), axis=0)

    c_centered = arr.astype(np.float32) - np.mean(arr, axis=0, keepdims=True)
    c_std = float(np.mean(np.std(c_centered, axis=0)))
    c_win = c_centered * np.hanning(h)[:, None]
    c_spec = np.mean(np.abs(np.fft.rfft(c_win, n=pad_h, axis=0)), axis=1)

    def _peak_prominence(spec: np.ndarray, std_val: float, pad_factor: int) -> float:
        min_k = max(2, int(round(1.6 * pad_factor)))
        if std_val < 5.5 or len(spec) <= min_k + 2:
            return 0.0
        med = float(np.median(spec[min_k:])) + 1e-6
        best = 0.0
        # Require an isolated harmonic peak (>= 1.6 cycles), rejecting smooth shading gradients.
        for k in range(min_k, len(spec) - 1):
            if spec[k] >= spec[k - 1] and spec[k] >= spec[k + 1]:
                prom = float(spec[k]) / med
                if prom > best:
                    best = prom
        return best

    return (
        _peak_prominence(r_spec, r_std, pad_w // max(1, w)),
        _peak_prominence(c_spec, c_std, pad_h // max(1, h)),
    )


def detect_pattern(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[str, float]:
    """
    Classify garment pattern into (solid|striped|checkered|plaid|printed|textured)
    using foreground-masked Lab variance, 2D FFT directional peaks, 1D periodicity,
    and interior gradient/blob analysis.
    """
    rgb, fg_mask = _ensure_rgb_and_mask(image_rgb, mask)
    ys, xs = np.where(fg_mask)
    if len(ys) < 32:
        return ("solid", 0.5)

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = rgb[y1:y2, x1:x2]
    crop_mask = fg_mask[y1:y2, x1:x2]

    work_size = 128
    rgb_128 = cv2.resize(crop_rgb, (work_size, work_size), interpolation=cv2.INTER_AREA)
    mask_128 = cv2.resize(
        crop_mask.astype(np.uint8) * 255,
        (work_size, work_size),
        interpolation=cv2.INTER_NEAREST,
    ) > 127

    # Erode slightly to ignore outer garment silhouette transitions.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    interior_mask = cv2.erode(mask_128.astype(np.uint8) * 255, kernel, iterations=1) > 127
    if int(np.count_nonzero(interior_mask)) < 150:
        interior_mask = mask_128

    lab_128 = cv2.cvtColor(rgb_128, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray_128 = cv2.cvtColor(rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)

    fg_gray_vals = gray_128[interior_mask]
    fg_lab_vals = lab_128[interior_mask]
    gray_mean = float(np.mean(fg_gray_vals))
    gray_std = float(np.std(fg_gray_vals))
    a_std = float(np.std(fg_lab_vals[:, 1]))
    b_std = float(np.std(fg_lab_vals[:, 2]))
    chroma_std = math.hypot(a_std, b_std)

    # Neutral-fill background with foreground mean to avoid boundary ringing in FFT.
    filled_gray = gray_128.copy()
    filled_gray[~mask_128] = gray_mean

    # Gradients & Laplacian strictly on interior pixels.
    sobel_x = cv2.Sobel(filled_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(filled_gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_abs = np.abs(sobel_x)[interior_mask]
    gy_abs = np.abs(sobel_y)[interior_mask]
    gx_mean = float(np.mean(gx_abs))
    gy_mean = float(np.mean(gy_abs))
    grad_energy = float(np.mean(np.hypot(gx_abs, gy_abs)))
    lap = cv2.Laplacian(filled_gray, cv2.CV_32F)
    lap_var = float(np.var(lap[interior_mask]))

    # Fast solid early exit when very uniform.
    if gray_std < 7.5 and chroma_std < 4.5 and grad_energy < 14.0 and lap_var < 120.0:
        return ("solid", 0.94)

    # Evaluate per-row & per-column 1D spectral peaks inside the inscribed foreground core
    # across luminance (L) and chromatic (a*, b*) channels so checkerboards & equiluminant
    # plaids never cancel out while smooth shading gradients produce zero spectral peaks.
    c_ys, c_xs = np.where(interior_mask)
    cy1, cy2 = int(np.percentile(c_ys, 15)), int(np.percentile(c_ys, 85)) + 1
    cx1, cx2 = int(np.percentile(c_xs, 15)), int(np.percentile(c_xs, 85)) + 1
    ry1, ry2 = cy1, max(cy2, cy1 + 16)
    rx1, rx2 = cx1, max(cx2, cx1 + 16)
    ry2 = min(ry2, work_size)
    rx2 = min(rx2, work_size)
    core_gray = filled_gray[ry1:ry2, rx1:rx2]

    filled_a = lab_128[:, :, 1].copy()
    filled_a[~mask_128] = float(np.mean(fg_lab_vals[:, 1]))
    filled_b = lab_128[:, :, 2].copy()
    filled_b[~mask_128] = float(np.mean(fg_lab_vals[:, 2]))
    core_a = filled_a[ry1:ry2, rx1:rx2]
    core_b = filled_b[ry1:ry2, rx1:rx2]

    h_per_l, v_per_l = _row_col_spectral_peaks(core_gray)
    h_per_a, v_per_a = _row_col_spectral_peaks(core_a)
    h_per_b, v_per_b = _row_col_spectral_peaks(core_b)

    # Note: h_per = periodicity along horizontal rows (vertical stripes/columns);
    #       v_per = periodicity along vertical columns (horizontal stripes/rows).
    horiz_per = max(h_per_l, 0.9 * max(h_per_a, h_per_b))
    vert_per = max(v_per_l, 0.9 * max(v_per_a, v_per_b))

    # Count distinct Lab color clusters inside interior_mask (for plaid vs checkered vs printed).
    _, _, palette = extract_dominant_colors(rgb_128, mask=interior_mask, k=5, sample_limit=6000)
    distinct_palette = [palette[0]] if palette else []
    for entry in palette[1:]:
        if entry["ratio"] < 0.08:
            continue
        if all(color_delta_e(entry["hex"], kept["hex"]) >= 20.0 for kept in distinct_palette):
            distinct_palette.append(entry)
    n_distinct_colors = len(distinct_palette)

    # 1. Checkered / Plaid: strong periodic harmonic peaks in BOTH horizontal & vertical axes.
    min_per = min(horiz_per, vert_per)
    max_per = max(horiz_per, vert_per)
    if min_per >= 11.0 and (min_per / (max_per + 1e-6)) >= 0.08:
        conf = min(0.95, 0.65 + 0.05 * math.log1p(min_per))
        if n_distinct_colors >= 3:
            return ("plaid", round(conf, 3))
        return ("checkered", round(conf, 3))

    # 2. Striped: strong dominant unidirectional periodicity (one axis harmonic, other absent/weak).
    if max_per >= 15.0 and (min_per < 11.0 or max_per / (min_per + 1e-6) >= 8.0) and (gray_std >= 6.0 or chroma_std >= 4.0):
        conf = min(0.95, 0.65 + 0.05 * math.log1p(max_per))
        return ("striped", round(conf, 3))

    # 3. Printed: distinct multi-color motifs / non-periodic blobs / high interior color spread.
    # Count distinct interior edges/blobs on Lab chromatic or luminance contrast.
    grad_mag = np.hypot(sobel_x, sobel_y)
    strong_edges = ((grad_mag > 38.0) & interior_mask).astype(np.uint8)
    num_comp, _, stats, _ = cv2.connectedComponentsWithStats(strong_edges, connectivity=8)
    motif_blobs = sum(
        1 for cid in range(1, num_comp)
        if 10 <= stats[cid, cv2.CC_STAT_AREA] <= 2500
    )

    if (n_distinct_colors >= 2 and chroma_std >= 13.0) or (
        n_distinct_colors >= 2 and motif_blobs >= 4 and gray_std >= 16.0
    ) or (chroma_std >= 18.0 and gray_std >= 14.0):
        conf = min(0.92, 0.55 + 0.015 * chroma_std)
        return ("printed", round(conf, 3))

    # 4. Textured: subtle tonal/weave relief (knit, tweed, corduroy, quilted) without bold color print.
    if (lap_var >= 165.0 or grad_energy >= 24.0) and chroma_std < 14.0:
        conf = min(0.88, 0.55 + min(lap_var / 1500.0, 0.30))
        return ("textured", round(conf, 3))

    # 5. Solid fallback.
    solid_conf = max(0.55, min(0.94, 0.94 - (gray_std / 120.0) - (chroma_std / 60.0)))
    return ("solid", round(solid_conf, 3))


def infer_material(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    category_hint: str | None = None,
) -> str | None:
    """
    Conservative category & texture-based material inference.
    Returns None when fabric cannot be reliably inferred (never invents fabric guesses).
    """
    cat = (category_hint or "").lower().strip()
    if not cat:
        return None

    explicit_map = {
        "jeans": "denim",
        "denim jacket": "denim",
        "denim skirt": "denim",
        "denim shorts": "denim",
        "leather jacket": "leather",
        "biker jacket": "leather",
        "chelsea boots": "leather",
        "loafers": "leather",
        "oxfords": "leather",
        "derby": "leather",
        "suede": "suede",
        "cashmere": "cashmere",
        "corduroy": "corduroy",
        "linen": "linen",
        "silk": "silk",
        "fleece": "fleece",
        "knit": "knit",
        "sweater": "wool",
        "pullover": "wool",
        "cardigan": "wool",
        "t-shirt": "cotton",
        "shirt": "cotton",
        "polo": "cotton",
        "hoodie": "cotton",
        "chinos": "cotton",
    }
    for token, mat in explicit_map.items():
        if token in cat:
            return mat

    # Visual texture cue for unmarked denim trousers/jackets.
    pixels_rgb, _ = extract_foreground_pixels(image_rgb, mask=mask, erode_interior=True)
    if len(pixels_rgb) > 0:
        mean_rgb = np.mean(pixels_rgb, axis=0)
        canonical = classify_rgb_to_canonical(mean_rgb)
        if any(tok in cat for tok in ("trouser", "pants", "jacket")) and canonical in ("blue", "navy"):
            rgb, fg_mask = _ensure_rgb_and_mask(image_rgb, mask)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[fg_mask])) if np.any(fg_mask) else 0.0
            if lap_var > 220.0:
                return "denim"

    return None


def extract_attributes(
    crop_rgb: np.ndarray,
    cutout_rgba: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    hint_color: str | None = None,
    hint_pattern: str | None = None,
    hint_material: str | None = None,
    category_hint: str | None = None,
) -> ExtractedAttributes:
    """
    Extract complete attributes from a garment crop and optional RGBA cutout:
    - color, color_hex, palette from foreground-masked Lab clustering
    - pattern from foreground-masked FFT/gradient periodicity
    - 48-bin L2-normalized Lab/HSV color_hist
    - 64-bit crop_dhash
    - material (preserving VLM hint if valid, else conservative cue)
    """
    effective_mask = mask
    if effective_mask is None and cutout_rgba is not None and cutout_rgba.ndim == 3 and cutout_rgba.shape[2] == 4:
        effective_mask = cutout_rgba[:, :, 3] > 128

    pixel_color, color_hex, palette = extract_dominant_colors(crop_rgb, mask=effective_mask)
    pixel_pattern, pattern_conf = detect_pattern(crop_rgb, mask=effective_mask)
    color_hist = compute_color_histogram(crop_rgb, mask=effective_mask)
    crop_dhash = compute_dhash(crop_rgb)

    if hint_color and isinstance(hint_color, str) and hint_color.strip():
        final_color = normalize_color_name(hint_color)
    else:
        final_color = pixel_color

    if hint_pattern and isinstance(hint_pattern, str) and hint_pattern.strip():
        final_pattern = normalize_pattern_name(hint_pattern)
    else:
        final_pattern = pixel_pattern

    cleaned_mat = hint_material.strip() if isinstance(hint_material, str) else None
    if cleaned_mat and cleaned_mat.lower() in {"null", "none", "unknown", "unspecified", "n/a", ""}:
        cleaned_mat = None
    final_material = cleaned_mat or infer_material(crop_rgb, mask=effective_mask, category_hint=category_hint)

    return ExtractedAttributes(
        color=final_color,
        color_hex=color_hex,
        pattern=final_pattern,
        material=final_material,
        color_hist=color_hist,
        crop_dhash=crop_dhash,
        palette=palette,
        pattern_confidence=pattern_conf,
    )
