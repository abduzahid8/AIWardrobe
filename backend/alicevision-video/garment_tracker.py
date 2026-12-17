"""Camera-pan motion-compensated multi-garment tracker for closet walkthroughs.

Upgrades the historical FeatureSORT / ByteTrack concepts from
abduzahid8/alicevision to handle stationary garments under continuous camera
panning:
  1. Estimates global inter-frame camera pan (dx, dy) via ORB median shift,
     Hanning-windowed phase correlation, and appearance-gated bbox constellation.
  2. Accumulates pan displacement across keyframes (even skipped frames) to
     predict expected garment positions before matching.
  3. Matches detections to tracks with optimal linear assignment over a weighted
     multi-cue cost combining motion-compensated IoU/center distance, hard
     section/category compatibility, 48-bin Lab/HSV color histogram similarity,
     64-bit crop dHash Hamming similarity, and CIE76 Delta-E color distance.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except Exception:  # pragma: no cover - scipy is optional
    _scipy_linear_sum_assignment = None

logger = logging.getLogger(__name__)

CANONICAL_SECTIONS = frozenset(
    {"tops", "outerwear", "bottoms", "dresses", "shoes", "accessories"}
)

_SECTION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "shoes",
        (
            "shoe",
            "shoes",
            "sneaker",
            "boot",
            "ankle boot",
            "loafer",
            "sandal",
            "heel",
            "oxford",
            "derby",
            "trainer",
            "footwear",
            "slipper",
            "flat",
        ),
    ),
    (
        "outerwear",
        (
            "outerwear",
            "coat",
            "overcoat",
            "trench",
            "jacket",
            "blazer",
            "parka",
            "puffer",
            "windbreaker",
            "bomber",
            "anorak",
            "raincoat",
            "peacoat",
            "vest",
            "gilet",
        ),
    ),
    (
        "dresses",
        (
            "dress",
            "dresses",
            "gown",
            "jumpsuit",
            "romper",
            "sundress",
            "maxi",
            "midi",
        ),
    ),
    (
        "bottoms",
        (
            "bottom",
            "bottoms",
            "lower",
            "pant",
            "pants",
            "trouser",
            "trousers",
            "jean",
            "jeans",
            "chino",
            "chinos",
            "slack",
            "slacks",
            "short",
            "shorts",
            "skirt",
            "legging",
            "jogger",
            "sweatpant",
        ),
    ),
    (
        "accessories",
        (
            "accessor",
            "bag",
            "handbag",
            "tote",
            "backpack",
            "purse",
            "clutch",
            "satchel",
            "crossbody",
            "hat",
            "cap",
            "beanie",
            "belt",
            "scarf",
            "sunglasses",
            "glasses",
            "watch",
            "tie",
            "glove",
        ),
    ),
    (
        "tops",
        (
            "top",
            "tops",
            "upper",
            "shirt",
            "t-shirt",
            "tee",
            "blouse",
            "sweater",
            "pullover",
            "knit",
            "cardigan",
            "hoodie",
            "sweatshirt",
            "polo",
            "henley",
            "tank",
            "camisole",
            "turtleneck",
        ),
    ),
]

_SUBFAMILY_GROUPS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "accessories": (
        ("bag", ("bag", "handbag", "tote", "backpack", "purse", "clutch", "satchel", "crossbody")),
        ("hat", ("hat", "cap", "beanie", "fedora", "beret")),
        ("belt", ("belt",)),
        ("scarf", ("scarf", "shawl", "wrap")),
        ("eyewear", ("sunglasses", "glasses", "eyewear")),
        ("watch", ("watch",)),
        ("tie", ("tie", "bowtie")),
    ),
    "shoes": (
        ("sneaker", ("sneaker", "trainer", "running shoe")),
        ("boot", ("boot", "ankle boot", "chelsea boot")),
        ("sandal", ("sandal", "slide", "flip flop")),
        ("heel", ("heel", "pump", "stiletto")),
        ("loafer", ("loafer", "oxford", "derby", "brogue", "moccasin")),
    ),
    "bottoms": (
        ("skirt", ("skirt",)),
        ("shorts", ("short", "shorts")),
        ("trousers", ("pant", "pants", "trouser", "trousers", "jean", "jeans", "chino", "slack", "jogger", "legging")),
    ),
    "tops": (
        ("tee", ("t-shirt", "tee", "tank", "camisole")),
        ("shirt", ("dress shirt", "oxford shirt", "button", "blouse", "polo", "flannel")),
        ("knit", ("sweater", "pullover", "cardigan", "knit", "turtleneck")),
        ("hoodie", ("hoodie", "sweatshirt")),
    ),
    "outerwear": (
        ("blazer", ("blazer", "suit jacket", "sport coat")),
        ("coat", ("coat", "overcoat", "trench", "peacoat", "parka")),
        ("jacket", ("jacket", "bomber", "denim jacket", "leather jacket", "puffer", "windbreaker")),
        ("vest", ("vest", "gilet")),
    ),
}

_COLOR_ALIASES: dict[str, str] = {
    "charcoal": "grey",
    "gray": "grey",
    "silver": "grey",
    "ash": "grey",
    "ivory": "cream",
    "off-white": "cream",
    "off white": "cream",
    "ecru": "cream",
    "tan": "beige",
    "khaki": "beige",
    "camel": "beige",
    "sand": "beige",
    "taupe": "beige",
    "chocolate": "brown",
    "espresso": "brown",
    "cognac": "brown",
    "burgundy": "red",
    "maroon": "red",
    "crimson": "red",
    "wine": "red",
    "coral": "orange",
    "rust": "orange",
    "olive": "green",
    "sage": "green",
    "emerald": "green",
    "forest": "green",
    "mint": "green",
    "aqua": "teal",
    "turquoise": "teal",
    "cyan": "teal",
    "cobalt": "blue",
    "denim": "blue",
    "sky": "blue",
    "light blue": "blue",
    "midnight": "navy",
    "dark blue": "navy",
    "lavender": "purple",
    "violet": "purple",
    "plum": "purple",
    "magenta": "pink",
    "rose": "pink",
    "blush": "pink",
}

_NEAR_COLOR_PAIRS: dict[frozenset[str], float] = {
    frozenset({"navy", "blue"}): 0.25,
    frozenset({"navy", "black"}): 0.42,
    frozenset({"black", "grey"}): 0.45,
    frozenset({"white", "cream"}): 0.22,
    frozenset({"cream", "beige"}): 0.24,
    frozenset({"beige", "brown"}): 0.36,
    frozenset({"grey", "white"}): 0.48,
    frozenset({"red", "pink"}): 0.40,
    frozenset({"red", "orange"}): 0.38,
    frozenset({"blue", "teal"}): 0.32,
    frozenset({"green", "teal"}): 0.34,
    frozenset({"pink", "purple"}): 0.40,
}

_NEUTRAL_COLORS = frozenset({"black", "white", "grey", "beige", "cream", "brown"})


def det_get(det: Any, key: str, default: Any = None) -> Any:
    """Read an attribute or dictionary key cleanly from duck-typed detections."""
    if isinstance(det, dict):
        return det.get(key, default)
    return getattr(det, key, default)


def clip_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    """Clamp normalized (x, y, w, h) bbox into [0, 1]."""
    if len(bbox) != 4:
        return (0.0, 0.0, 0.0, 0.0)
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    return (x, y, w, h)


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two normalized (x, y, w, h) bounding boxes."""
    ax, ay, aw, ah = clip_bbox(box_a)
    bx, by, bw, bh = clip_bbox(box_b)
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def normalize_section(
    section: Optional[str] = None,
    category: Optional[str] = None,
    specific_type: Optional[str] = None,
) -> str:
    """Normalize a garment section into the 6 canonical wardrobe sections."""
    sec_raw = (section or "").strip().lower()
    if sec_raw in CANONICAL_SECTIONS:
        return sec_raw

    combined = " ".join(
        p.strip().lower() for p in (sec_raw, specific_type or "", category or "") if p
    )
    for canonical, keywords in _SECTION_KEYWORDS:
        if any(kw in combined for kw in keywords):
            return canonical
    return "tops"


def extract_subfamily(
    section: str,
    category: Optional[str] = None,
    specific_type: Optional[str] = None,
) -> Optional[str]:
    """Identify fine-grained garment subfamily within a section when known."""
    text = f"{specific_type or ''} {category or ''}".strip().lower()
    if not text:
        return None
    for sub_name, keywords in _SUBFAMILY_GROUPS.get(section, ()):
        if any(kw in text for kw in keywords):
            return sub_name
    return None


def section_compatibility_cost(
    sec_a: str,
    cat_a: str,
    type_a: str,
    sec_b: str,
    cat_b: str,
    type_b: str,
) -> tuple[bool, float]:
    """Evaluate section/category compatibility.

    Returns (is_compatible, penalty_in_0_1). Hard-incompatible pairs (such as
    shoes vs jackets or tops vs bottoms) return (False, 1.0).
    """
    norm_a = normalize_section(sec_a, cat_a, type_a)
    norm_b = normalize_section(sec_b, cat_b, type_b)
    sub_a = extract_subfamily(norm_a, cat_a, type_a)
    sub_b = extract_subfamily(norm_b, cat_b, type_b)

    if norm_a != norm_b:
        # Allow soft boundary jitter only between tops and outerwear when not
        # strongly contradictory (e.g. a shirt-jacket or cardigan tagged top vs outerwear).
        pair = {norm_a, norm_b}
        if pair == {"tops", "outerwear"}:
            top_sub = sub_a if norm_a == "tops" else sub_b
            out_sub = sub_b if norm_a == "tops" else sub_a
            if top_sub == "tee" and out_sub in {"coat", "blazer"}:
                return (False, 1.0)
            return (True, 0.42)
        return (False, 1.0)

    if sub_a and sub_b:
        if sub_a == sub_b:
            return (True, 0.0)
        if norm_a in {"accessories", "shoes", "bottoms"}:
            return (False, 1.0)
        if norm_a == "tops":
            # A t-shirt should not merge with a heavy knit/hoodie, though shirt vs knit can soft-penalize.
            if {sub_a, sub_b} in ({"tee", "hoodie"}, {"tee", "knit"}):
                return (False, 1.0)
            return (True, 0.35)
        if norm_a == "outerwear":
            if {sub_a, sub_b} == {"vest", "coat"}:
                return (False, 1.0)
            return (True, 0.25)

    # Fallback check on specific_type strings when subfamily didn't match
    ta = (type_a or "").strip().lower()
    tb = (type_b or "").strip().lower()
    if ta and tb and ta != tb and ta not in tb and tb not in ta:
        return (True, 0.14)
    return (True, 0.0 if (not ta or not tb or ta == tb) else 0.08)


def normalize_color_name(color: Optional[str]) -> str:
    """Canonicalize color names across common fashion synonyms."""
    c = (color or "").strip().lower()
    if not c:
        return ""
    if c in _COLOR_ALIASES:
        return _COLOR_ALIASES[c]
    for alias, canon in _COLOR_ALIASES.items():
        if alias in c:
            return canon
    return c


def canonical_color_distance(color_a: Optional[str], color_b: Optional[str]) -> Optional[float]:
    """Semantic color distance in [0, 1] when both names are non-empty."""
    ca = normalize_color_name(color_a)
    cb = normalize_color_name(color_b)
    if not ca or not cb or ca == "unknown" or cb == "unknown":
        return None
    if ca == cb:
        return 0.0
    if "multicolor" in (ca, cb):
        return 0.5
    pair = frozenset({ca, cb})
    if pair in _NEAR_COLOR_PAIRS:
        return _NEAR_COLOR_PAIRS[pair]
    if ca in _NEUTRAL_COLORS and cb not in _NEUTRAL_COLORS:
        return 0.90
    if cb in _NEUTRAL_COLORS and ca not in _NEUTRAL_COLORS:
        return 0.90
    return 1.0


def hex_to_rgb(color_hex: Optional[str]) -> Optional[tuple[int, int, int]]:
    """Parse '#RRGGBB' or 'RRGGBB' hex string into (R, G, B)."""
    if not color_hex or not isinstance(color_hex, str):
        return None
    s = color_hex.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIE L*a*b* (D65)."""
    def _lin(channel: float) -> float:
        c = channel / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def delta_e_cie76(hex_a: Optional[str], hex_b: Optional[str]) -> Optional[float]:
    """Compute CIE76 Delta-E distance between two hex colors."""
    rgb_a = hex_to_rgb(hex_a)
    rgb_b = hex_to_rgb(hex_b)
    if rgb_a is None or rgb_b is None:
        return None
    l1, a1, b1 = rgb_to_lab(rgb_a)
    l2, a2, b2 = rgb_to_lab(rgb_b)
    return float(math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2))


def color_hist_similarity(
    hist_a: Optional[Sequence[float]],
    hist_b: Optional[Sequence[float]],
) -> Optional[float]:
    """Compute similarity in [0, 1] between two color histograms."""
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return None
    va = np.asarray(hist_a, dtype=np.float64)
    vb = np.asarray(hist_b, dtype=np.float64)
    va = np.maximum(va, 0.0)
    vb = np.maximum(vb, 0.0)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return None
    cosine = float(np.dot(va, vb) / (norm_a * norm_b))
    sum_a = float(va.sum())
    sum_b = float(vb.sum())
    bhatt = float(np.sum(np.sqrt((va / sum_a) * (vb / sum_b)))) if sum_a > 0 and sum_b > 0 else cosine
    return float(max(0.0, min(1.0, 0.5 * cosine + 0.5 * bhatt)))


def dhash_similarity(hash_a: Optional[str], hash_b: Optional[str]) -> Optional[float]:
    """Compute 64-bit perceptual dHash similarity in [0, 1]."""
    if not hash_a or not hash_b:
        return None
    sa = hash_a.strip().lower().removeprefix("0x")
    sb = hash_b.strip().lower().removeprefix("0x")
    if not sa or not sb or len(sa) != len(sb):
        return None
    try:
        bits = len(sa) * 4 if all(c in "0123456789abcdef" for c in sa + sb) else len(sa)
        if bits == len(sa) * 4 and not set(sa + sb).issubset({"0", "1"}):
            xor_val = int(sa, 16) ^ int(sb, 16)
        elif set(sa + sb).issubset({"0", "1"}) and len(sa) >= 32:
            xor_val = int(sa, 2) ^ int(sb, 2)
            bits = len(sa)
        else:
            xor_val = int(sa, 16) ^ int(sb, 16)
            bits = len(sa) * 4
    except ValueError:
        return None
    hamming = xor_val.bit_count() if hasattr(xor_val, "bit_count") else bin(xor_val).count("1")
    return float(max(0.0, min(1.0, 1.0 - (hamming / max(1, bits)))))


def _hungarian_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve linear sum assignment using SciPy when available or pure NumPy Munkres."""
    if _scipy_linear_sum_assignment is not None:
        return _scipy_linear_sum_assignment(cost_matrix)

    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = False
    mat = cost_matrix.astype(np.float64, copy=True)
    if n_rows > n_cols:
        mat = mat.T
        transposed = True

    r, c = mat.shape
    # Standard O(r^2 * c) Jonker-Volgenant / shortest-augmenting-path Hungarian solver
    u = np.zeros(r + 1, dtype=np.float64)
    v = np.zeros(c + 1, dtype=np.float64)
    p = np.zeros(c + 1, dtype=int)
    way = np.zeros(c + 1, dtype=int)

    for i in range(1, r + 1):
        p[0] = i
        j0 = 0
        minv = np.full(c + 1, np.inf, dtype=np.float64)
        used = np.zeros(c + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_vals = mat[i0 - 1]
            for j in range(1, c + 1):
                if not used[j]:
                    cur = row_vals[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(c + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(r, dtype=int)
    col_ind = np.empty(r, dtype=int)
    idx = 0
    for j in range(1, c + 1):
        if p[j] > 0:
            row_ind[idx] = p[j] - 1
            col_ind[idx] = j - 1
            idx += 1

    order = np.argsort(row_ind)
    row_ind = row_ind[order]
    col_ind = col_ind[order]
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


@dataclass
class PanEstimate:
    """Estimated normalized inter-frame camera pan shift (dx, dy)."""

    dx: float = 0.0
    dy: float = 0.0
    confidence: float = 0.0
    method: str = "zero"
    match_count: int = 0


@dataclass
class TrackSighting:
    """Single frame observation linked to a garment track."""

    detection: Any
    frame_index: int
    timestamp_ms: int
    bbox: tuple[float, float, float, float]
    section: str
    category: str
    specific_type: str
    color: str
    color_hex: str
    pattern: str
    material: Optional[str]
    style: str
    description: str
    confidence: float
    crop_base64: str
    cutout_base64: Optional[str]
    color_hist: list[float]
    crop_dhash: str
    detection_source: str
    sharpness_score: float = 0.75
    motion_blur_score: float = 0.0
    brightness_score: float = 0.80
    quality_score: float = 0.75


def compute_edge_margin_unclipped(
    bbox: Sequence[float],
    margin_threshold: float = 0.04,
    floor: float = 0.08,
) -> float:
    """Return unclipped framing factor in [floor, 1.0], heavily penalizing border clips."""
    x, y, w, h = clip_bbox(bbox)
    if w <= 0.0 or h <= 0.0:
        return floor
    left_m = x
    top_m = y
    right_m = max(0.0, 1.0 - (x + w))
    bottom_m = max(0.0, 1.0 - (y + h))
    min_m = min(left_m, top_m, right_m, bottom_m)
    clipped_sides = sum(1 for m in (left_m, top_m, right_m, bottom_m) if m < 0.008)
    if min_m >= margin_threshold:
        return 1.0
    if min_m <= 0.002:
        return floor * (0.6 if clipped_sides >= 2 else 1.0)
    ratio = min_m / max(1e-6, margin_threshold)
    score = floor + (1.0 - floor) * ratio
    if clipped_sides >= 2:
        score *= 0.65
    return float(max(floor * 0.5, min(1.0, score)))


def compute_sighting_score(sighting: "TrackSighting") -> float:
    """Score a sighting using sharpness * bbox_area * edge_margin_unclipped * confidence."""
    _, _, w, h = clip_bbox(sighting.bbox)
    bbox_area = max(1e-5, w * h)
    sharp = max(0.05, min(1.0, float(sighting.sharpness_score)))
    blur_factor = max(0.35, 1.0 - 0.45 * max(0.0, min(1.0, float(sighting.motion_blur_score))))
    margin_factor = compute_edge_margin_unclipped(sighting.bbox)
    conf = max(0.05, min(1.0, float(sighting.confidence)))
    crop_bonus = 1.0 if sighting.crop_base64 else 0.35
    return float((sharp * blur_factor) * bbox_area * margin_factor * conf * crop_bonus)


@dataclass
class GarmentTrack:
    """Tracked physical garment across one continuous camera-pan pass."""

    track_id: str
    numeric_id: int
    section: str
    category: str
    sightings: list[TrackSighting] = field(default_factory=list)
    last_frame_index: int = 0
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    pending_pan_dx: float = 0.0
    pending_pan_dy: float = 0.0
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    mean_hist: Optional[np.ndarray] = None
    active: bool = True

    @property
    def predicted_bbox(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.last_bbox
        px = max(-w * 0.5, min(1.0 - w * 0.5, x + self.pending_pan_dx))
        py = max(-h * 0.5, min(1.0 - h * 0.5, y + self.pending_pan_dy))
        return (px, py, w, h)

    @property
    def latest_sighting(self) -> TrackSighting:
        return self.sightings[-1]

    @property
    def exemplars(self) -> list[TrackSighting]:
        """Top-5 quality-ranked sightings (never letting blurry edge clips dominate)."""
        return sorted(self.sightings, key=compute_sighting_score, reverse=True)[:5]

    @property
    def first_seen_ms(self) -> int:
        return min(s.timestamp_ms for s in self.sightings) if self.sightings else 0

    @property
    def last_seen_ms(self) -> int:
        return max(s.timestamp_ms for s in self.sightings) if self.sightings else 0


def _to_gray_resized(image_rgb: np.ndarray, max_width: int) -> tuple[np.ndarray, int, int]:
    """Convert RGB/BGR image to resized grayscale while reporting target dims."""
    if image_rgb.ndim == 3:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_rgb
    h, w = gray.shape[:2]
    if w > max_width and w > 0:
        scale = max_width / float(w)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return gray, new_w, new_h
    return gray, w, h


def _estimate_orb_pan(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> Optional[PanEstimate]:
    """Estimate normalized global pan (dx, dy) using ORB feature matching + MAD inliers."""
    if prev_rgb is None or curr_rgb is None:
        return None
    if prev_rgb.size == 0 or curr_rgb.size == 0:
        return None

    g_prev, w_p, h_p = _to_gray_resized(prev_rgb, 480)
    g_curr, w_c, h_c = _to_gray_resized(curr_rgb, 480)
    if (w_p, h_p) != (w_c, h_c) or w_p < 16 or h_p < 16:
        return None

    orb = cv2.ORB_create(nfeatures=450)
    kp1, des1 = orb.detectAndCompute(g_prev, None)
    kp2, des2 = orb.detectAndCompute(g_curr, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
    good = [m for m in matches[:120] if m.distance <= 58]
    if len(good) < 8:
        return None

    shifts = np.array(
        [
            [
                (kp2[m.trainIdx].pt[0] - kp1[m.queryIdx].pt[0]) / float(w_p),
                (kp2[m.trainIdx].pt[1] - kp1[m.queryIdx].pt[1]) / float(h_p),
            ]
            for m in good
        ],
        dtype=np.float64,
    )
    med = np.median(shifts, axis=0)
    dists = np.linalg.norm(shifts - med, axis=1)
    mad = float(np.median(dists))
    thresh = max(0.025, 2.5 * mad)
    inliers = shifts[dists <= thresh]
    inlier_ratio = float(len(inliers) / len(shifts))
    if len(inliers) < 6 or inlier_ratio < 0.40:
        return None

    dx, dy = np.median(inliers, axis=0)
    if abs(dx) > 0.85 or abs(dy) > 0.85:
        return None
    return PanEstimate(
        dx=float(dx),
        dy=float(dy),
        confidence=min(1.0, inlier_ratio),
        method="orb_median",
        match_count=int(len(inliers)),
    )


def _estimate_phase_correlation_pan(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
) -> Optional[PanEstimate]:
    """Estimate normalized global pan (dx, dy) via Hanning-windowed phase correlation."""
    if prev_rgb is None or curr_rgb is None:
        return None
    if prev_rgb.size == 0 or curr_rgb.size == 0:
        return None

    g_prev, w_p, h_p = _to_gray_resized(prev_rgb, 320)
    g_curr, w_c, h_c = _to_gray_resized(curr_rgb, 320)
    if (w_p, h_p) != (w_c, h_c) or w_p < 16 or h_p < 16:
        return None

    win = cv2.createHanningWindow((w_p, h_p), cv2.CV_32F)
    prev_f = g_prev.astype(np.float32) * win
    curr_f = g_curr.astype(np.float32) * win
    if float(np.std(prev_f)) < 1e-3 or float(np.std(curr_f)) < 1e-3:
        return None

    (sx, sy), response = cv2.phaseCorrelate(prev_f, curr_f)
    dx = float(sx / float(w_p))
    dy = float(sy / float(h_p))
    if response < 0.15 or abs(dx) > 0.75 or abs(dy) > 0.75:
        return None
    return PanEstimate(
        dx=dx,
        dy=dy,
        confidence=float(min(1.0, response)),
        method="phase_correlation",
        match_count=0,
    )


def _estimate_constellation_pan(
    prev_detections: Sequence[Any],
    curr_detections: Sequence[Any],
) -> Optional[PanEstimate]:
    """Estimate global pan (dx, dy) from appearance-compatible detection constellations."""
    if not prev_detections or not curr_detections:
        return None

    candidates: list[tuple[float, float, float]] = []
    for p in prev_detections:
        p_box = clip_bbox(det_get(p, "bbox", (0, 0, 0, 0)))
        p_cx, p_cy = p_box[0] + p_box[2] * 0.5, p_box[1] + p_box[3] * 0.5
        p_sec = normalize_section(
            det_get(p, "section"), det_get(p, "category"), det_get(p, "specific_type")
        )
        p_cat = str(det_get(p, "category", ""))
        p_type = str(det_get(p, "specific_type", ""))
        p_hist = det_get(p, "color_hist")
        p_hash = det_get(p, "crop_dhash", "")
        p_hex = det_get(p, "color_hex", "")
        p_col = str(det_get(p, "color", ""))

        for c in curr_detections:
            c_box = clip_bbox(det_get(c, "bbox", (0, 0, 0, 0)))
            c_cx, c_cy = c_box[0] + c_box[2] * 0.5, c_box[1] + c_box[3] * 0.5
            c_sec = normalize_section(
                det_get(c, "section"), det_get(c, "category"), det_get(c, "specific_type")
            )
            c_cat = str(det_get(c, "category", ""))
            c_type = str(det_get(c, "specific_type", ""))

            compat, cat_pen = section_compatibility_cost(
                p_sec, p_cat, p_type, c_sec, c_cat, c_type
            )
            if not compat or cat_pen > 0.35:
                continue

            sims: list[tuple[float, float]] = []
            h_sim = color_hist_similarity(p_hist, det_get(c, "color_hist"))
            if h_sim is not None:
                sims.append((h_sim, 0.45))
            d_sim = dhash_similarity(p_hash, det_get(c, "crop_dhash", ""))
            if d_sim is not None:
                sims.append((d_sim, 0.25))
            de = delta_e_cie76(p_hex, det_get(c, "color_hex", ""))
            if de is not None:
                sims.append((max(0.0, 1.0 - de / 45.0), 0.30))
            elif p_col and det_get(c, "color"):
                cd = canonical_color_distance(p_col, str(det_get(c, "color")))
                if cd is not None:
                    sims.append((1.0 - cd, 0.30))

            if sims:
                w_sum = sum(w for _, w in sims)
                app_sim = sum(s * w for s, w in sims) / w_sum
                if app_sim < 0.65:
                    continue
            else:
                # Without appearance features, require matching specific_type/color
                if (p_type and c_type and p_type.lower() == c_type.lower()) or (
                    p_col and det_get(c, "color") and p_col.lower() == str(det_get(c, "color")).lower()
                ):
                    app_sim = 0.72
                else:
                    continue

            dx = c_cx - p_cx
            dy = c_cy - p_cy
            if abs(dx) <= 0.75 and abs(dy) <= 0.75:
                candidates.append((dx, dy, app_sim))

    if not candidates:
        return None

    # Find weighted consensus mode within radius 0.09 normalized units
    best_cluster: list[tuple[float, float, float]] = []
    best_weight = -1.0
    for dx0, dy0, _ in candidates:
        cluster = [
            item
            for item in candidates
            if math.hypot(item[0] - dx0, item[1] - dy0) <= 0.09
        ]
        total_w = sum(item[2] for item in cluster)
        if total_w > best_weight:
            best_weight = total_w
            best_cluster = cluster

    if not best_cluster:
        return None

    dx_vals = np.array([x[0] for x in best_cluster], dtype=np.float64)
    dy_vals = np.array([x[1] for x in best_cluster], dtype=np.float64)
    med_dx = float(np.median(dx_vals))
    med_dy = float(np.median(dy_vals))
    # A single uncorroborated box jumping >25% across the frame is likely a revisit or cut,
    # not a verified global camera pan.
    if len(best_cluster) < 2 and math.hypot(med_dx, med_dy) > 0.25:
        return None
    conf = min(0.95, 0.42 + 0.16 * len(best_cluster))
    return PanEstimate(
        dx=med_dx,
        dy=med_dy,
        confidence=float(conf),
        method="bbox_constellation",
        match_count=len(best_cluster),
    )


def estimate_pan_offset(
    prev_image_rgb: Optional[np.ndarray],
    curr_image_rgb: Optional[np.ndarray],
    prev_detections: Sequence[Any] = (),
    curr_detections: Sequence[Any] = (),
) -> PanEstimate:
    """Estimate global camera-pan shift (dx, dy) between consecutive keyframes."""
    orb_est = (
        _estimate_orb_pan(prev_image_rgb, curr_image_rgb)
        if prev_image_rgb is not None and curr_image_rgb is not None
        else None
    )
    phase_est = (
        _estimate_phase_correlation_pan(prev_image_rgb, curr_image_rgb)
        if prev_image_rgb is not None and curr_image_rgb is not None
        else None
    )
    const_est = _estimate_constellation_pan(prev_detections, curr_detections)

    # Prefer ORB if strong consensus; otherwise phase correlation; otherwise constellation.
    # Cross-check against constellation when visual features lock onto a uniform wall
    # while multiple garments shift consistently.
    visual_est = orb_est or phase_est
    if visual_est is not None:
        if (
            const_est is not None
            and const_est.match_count >= 2
            and math.hypot(visual_est.dx, visual_est.dy) < 0.015
            and math.hypot(const_est.dx, const_est.dy) > 0.06
        ):
            return const_est
        return visual_est

    if const_est is not None:
        return const_est
    return PanEstimate(dx=0.0, dy=0.0, confidence=0.0, method="zero", match_count=0)


class GarmentTracker:
    """Pan-compensated multi-garment tracker across adaptive video keyframes."""

    def __init__(
        self,
        max_age: int = 8,
        max_match_cost: float = 0.45,
        min_confidence: float = 0.25,
        intra_frame_nms_iou: float = 0.72,
    ) -> None:
        self.max_age = max(1, int(max_age))
        self.max_match_cost = float(max_match_cost)
        self.min_confidence = float(min_confidence)
        self.intra_frame_nms_iou = float(intra_frame_nms_iou)

        self._next_numeric_id = 1
        self.all_tracks: list[GarmentTrack] = []
        self.pan_history: list[PanEstimate] = []
        self.last_pan_estimate: PanEstimate = PanEstimate()

        self._prev_image_rgb: Optional[np.ndarray] = None
        self._prev_detections: list[Any] = []

    def reset(self) -> None:
        """Reset all tracking state for a fresh video."""
        self._next_numeric_id = 1
        self.all_tracks.clear()
        self.pan_history.clear()
        self.last_pan_estimate = PanEstimate()
        self._prev_image_rgb = None
        self._prev_detections = []

    def _dedup_intra_frame(self, detections: Sequence[Any]) -> list[Any]:
        """Suppress overlapping duplicate boxes on the same physical item in one frame."""
        filtered = [
            d
            for d in detections
            if float(det_get(d, "confidence", 0.5) or 0.0) >= self.min_confidence
        ]
        if len(filtered) <= 1:
            return filtered

        ordered = sorted(
            filtered,
            key=lambda d: float(det_get(d, "confidence", 0.5) or 0.0),
            reverse=True,
        )
        kept: list[Any] = []
        for det in ordered:
            box_d = clip_bbox(det_get(det, "bbox", (0, 0, 0, 0)))
            if box_d[2] * box_d[3] <= 1e-4:
                continue
            sec_d = normalize_section(
                det_get(det, "section"),
                det_get(det, "category"),
                det_get(det, "specific_type"),
            )
            cat_d = str(det_get(det, "category", ""))
            type_d = str(det_get(det, "specific_type", ""))
            is_dup = False
            for existing in kept:
                box_e = clip_bbox(det_get(existing, "bbox", (0, 0, 0, 0)))
                iou = bbox_iou(box_d, box_e)
                if iou >= self.intra_frame_nms_iou:
                    sec_e = normalize_section(
                        det_get(existing, "section"),
                        det_get(existing, "category"),
                        det_get(existing, "specific_type"),
                    )
                    compat, pen = section_compatibility_cost(
                        sec_d,
                        cat_d,
                        type_d,
                        sec_e,
                        str(det_get(existing, "category", "")),
                        str(det_get(existing, "specific_type", "")),
                    )
                    if compat and pen <= 0.30:
                        is_dup = True
                        break
            if not is_dup:
                kept.append(det)
        return kept

    def _build_sighting(
        self,
        det: Any,
        frame_index: int,
        timestamp_ms: int,
        frame_quality: Optional[dict[str, float]] = None,
    ) -> TrackSighting:
        bbox = clip_bbox(det_get(det, "bbox", (0.0, 0.0, 0.0, 0.0)))
        category = str(det_get(det, "category", "") or "clothing")
        specific_type = str(det_get(det, "specific_type", "") or category)
        section = normalize_section(det_get(det, "section"), category, specific_type)
        color = str(det_get(det, "color", "") or "unknown")
        color_hex = str(det_get(det, "color_hex", "") or "#000000")
        pattern = str(det_get(det, "pattern", "") or "solid").lower()
        material = det_get(det, "material", None)
        style = str(det_get(det, "style", "") or "casual")
        description = str(det_get(det, "description", "") or "")
        confidence = float(det_get(det, "confidence", 0.5) or 0.5)
        crop_base64 = str(det_get(det, "crop_base64", "") or det_get(det, "cropDataUrl", "") or "")
        cutout_base64 = det_get(det, "cutout_base64", None) or det_get(det, "cutoutDataUrl", None)
        color_hist = list(det_get(det, "color_hist", []) or [])
        crop_dhash = str(det_get(det, "crop_dhash", "") or "")
        detection_source = str(det_get(det, "detection_source", "") or "unknown")

        fq = frame_quality or {}
        sharpness = float(fq.get("sharpness_score", det_get(det, "sharpness_score", 0.75)) or 0.75)
        motion_blur = float(fq.get("motion_blur_score", det_get(det, "motion_blur_score", 0.0)) or 0.0)
        brightness = float(fq.get("brightness_score", det_get(det, "brightness_score", 0.80)) or 0.80)
        quality = float(fq.get("quality_score", det_get(det, "quality_score", sharpness)) or sharpness)

        return TrackSighting(
            detection=det,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            bbox=bbox,
            section=section,
            category=category,
            specific_type=specific_type,
            color=color,
            color_hex=color_hex,
            pattern=pattern,
            material=material,
            style=style,
            description=description,
            confidence=confidence,
            crop_base64=crop_base64,
            cutout_base64=cutout_base64,
            color_hist=color_hist,
            crop_dhash=crop_dhash,
            detection_source=detection_source,
            sharpness_score=sharpness,
            motion_blur_score=motion_blur,
            brightness_score=brightness,
            quality_score=quality,
        )

    def _pair_cost(self, sighting: TrackSighting, track: GarmentTrack) -> float:
        """Compute weighted matching cost between a detection sighting and an active track."""
        latest = track.latest_sighting
        compat, cat_pen = section_compatibility_cost(
            sighting.section,
            sighting.category,
            sighting.specific_type,
            latest.section,
            latest.category,
            latest.specific_type,
        )
        if not compat:
            return 1e6

        pred_x, pred_y, pred_w, pred_h = track.predicted_bbox
        det_x, det_y, det_w, det_h = sighting.bbox

        pred_cx, pred_cy = pred_x + pred_w * 0.5, pred_y + pred_h * 0.5
        det_cx, det_cy = det_x + det_w * 0.5, det_y + det_h * 0.5
        center_dist = math.hypot(pred_cx - det_cx, pred_cy - det_cy)

        # Clamp predicted bbox inside [0, 1] for IoU evaluation
        pred_clamped = clip_bbox((pred_x, pred_y, pred_w, pred_h))
        pred_iou = bbox_iou(pred_clamped, sighting.bbox)

        # Hard spatial gate: prevent cross-closet jumps within a short track gap
        max_allowed_jump = 0.36 + 0.04 * min(3, track.time_since_update)
        if center_dist > max_allowed_jump and pred_iou < 0.02:
            return 1e6

        diag = max(0.24, math.hypot(pred_w, pred_h))
        norm_cd = min(1.0, center_dist / (diag * 1.45))
        size_sim = 0.0
        if pred_w > 0 and pred_h > 0 and det_w > 0 and det_h > 0:
            w_ratio = min(pred_w, det_w) / max(pred_w, det_w)
            h_ratio = min(pred_h, det_h) / max(pred_h, det_h)
            size_sim = math.sqrt(w_ratio * h_ratio)
        geom_sim = 0.48 * pred_iou + 0.37 * (1.0 - norm_cd) + 0.15 * size_sim
        geom_dist = max(0.0, min(1.0, 1.0 - geom_sim))

        # Color histogram similarity (track running EMA vs current sighting)
        track_hist = track.mean_hist.tolist() if track.mean_hist is not None else latest.color_hist
        hist_sim = color_hist_similarity(track_hist, sighting.color_hist)

        # Crop dHash similarity (max over top quality-ranked exemplars + latest sighting)
        dhash_pool = list(track.exemplars[:3])
        if latest not in dhash_pool:
            dhash_pool.append(latest)
        dhash_sims = [
            s_val
            for s_val in (
                dhash_similarity(prev.crop_dhash, sighting.crop_dhash)
                for prev in dhash_pool
            )
            if s_val is not None
        ]
        dhash_sim = max(dhash_sims) if dhash_sims else None

        # Color Hex Delta-E + canonical color name distance against best exemplar
        ref_sighting = track.exemplars[0] if track.exemplars else latest
        de = delta_e_cie76(ref_sighting.color_hex, sighting.color_hex)
        cname_dist = canonical_color_distance(ref_sighting.color, sighting.color)
        color_dist: Optional[float] = None
        if de is not None and cname_dist is not None:
            color_dist = 0.72 * min(1.0, de / 42.0) + 0.28 * cname_dist
        elif de is not None:
            color_dist = min(1.0, de / 42.0)
        elif cname_dist is not None:
            color_dist = cname_dist

        # Hard appearance vetoes to avoid swapping adjacent dissimilar garments
        if de is not None and de > 36.0 and (hist_sim is None or hist_sim < 0.56):
            return 1e6
        if cname_dist is not None and cname_dist >= 0.85 and (de is None or de > 28.0):
            return 1e6
        if hist_sim is not None and hist_sim < 0.38 and (dhash_sim is None or dhash_sim < 0.58):
            return 1e6

        # Pattern clash check (e.g. solid vs striped/plaid)
        pat_pen = 0.0
        if (
            latest.pattern
            and sighting.pattern
            and latest.pattern != sighting.pattern
            and "solid" in (latest.pattern, sighting.pattern)
            and (dhash_sim is None or dhash_sim < 0.78)
        ):
            pat_pen = 0.28

        weighted_terms: list[tuple[float, float]] = [
            (geom_dist, 0.34),
            (min(1.0, cat_pen + pat_pen), 0.16),
        ]
        if hist_sim is not None:
            weighted_terms.append((1.0 - hist_sim, 0.25))
        if dhash_sim is not None:
            weighted_terms.append((1.0 - dhash_sim, 0.12))
        if color_dist is not None:
            weighted_terms.append((color_dist, 0.13))

        total_w = sum(w for _, w in weighted_terms)
        return sum(val * w for val, w in weighted_terms) / total_w

    def update(
        self,
        detections: Sequence[Any],
        frame_index: int,
        timestamp_ms: int = 0,
        frame_image_rgb: Optional[np.ndarray] = None,
        frame_quality: Optional[dict[str, float]] = None,
    ) -> list[GarmentTrack]:
        """Update active tracks with detections from the next keyframe."""
        clean_detections = self._dedup_intra_frame(detections)

        # 1. Estimate global pan offset relative to previous frame
        if self._prev_image_rgb is not None or self._prev_detections:
            pan = estimate_pan_offset(
                self._prev_image_rgb,
                frame_image_rgb,
                self._prev_detections,
                clean_detections,
            )
        else:
            pan = PanEstimate(dx=0.0, dy=0.0, confidence=1.0, method="initial", match_count=0)

        self.last_pan_estimate = pan
        self.pan_history.append(pan)

        # 2. Advance active tracks with accumulated pan compensation
        active_tracks = [t for t in self.all_tracks if t.active]
        for track in active_tracks:
            track.age += 1
            track.time_since_update += 1
            track.pending_pan_dx += pan.dx
            track.pending_pan_dy += pan.dy

        sightings = [
            self._build_sighting(det, frame_index, timestamp_ms, frame_quality)
            for det in clean_detections
        ]

        # 3. Hungarian matching on multi-cue cost matrix
        matched_det_indices: set[int] = set()
        if active_tracks and sightings:
            cost_mat = np.full(
                (len(sightings), len(active_tracks)), 1e6, dtype=np.float64
            )
            for i, s in enumerate(sightings):
                for j, t in enumerate(active_tracks):
                    cost_mat[i, j] = self._pair_cost(s, t)

            row_ind, col_ind = _hungarian_assignment(cost_mat)
            for r_i, c_j in zip(row_ind, col_ind):
                cost = float(cost_mat[r_i, c_j])
                if cost <= self.max_match_cost:
                    s = sightings[r_i]
                    track = active_tracks[c_j]
                    track.sightings.append(s)
                    track.last_frame_index = frame_index
                    track.last_bbox = s.bbox
                    track.pending_pan_dx = 0.0
                    track.pending_pan_dy = 0.0
                    track.hits += 1
                    track.time_since_update = 0
                    if s.color_hist:
                        arr = np.asarray(s.color_hist, dtype=np.float64)
                        norm = float(np.linalg.norm(arr))
                        if norm > 1e-12:
                            arr = arr / norm
                            if track.mean_hist is None or len(track.mean_hist) != len(arr):
                                track.mean_hist = arr
                            else:
                                blended = 0.65 * track.mean_hist + 0.35 * arr
                                b_norm = float(np.linalg.norm(blended))
                                track.mean_hist = blended / b_norm if b_norm > 1e-12 else arr
                    matched_det_indices.add(r_i)

        # 4. Create new tracks for unmatched detections
        for idx, s in enumerate(sightings):
            if idx in matched_det_indices:
                continue
            num_id = self._next_numeric_id
            self._next_numeric_id += 1
            mean_hist = None
            if s.color_hist:
                arr = np.asarray(s.color_hist, dtype=np.float64)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12:
                    mean_hist = arr / norm
            new_track = GarmentTrack(
                track_id=f"track_{num_id}",
                numeric_id=num_id,
                section=s.section,
                category=s.category,
                sightings=[s],
                last_frame_index=frame_index,
                last_bbox=s.bbox,
                mean_hist=mean_hist,
            )
            self.all_tracks.append(new_track)

        # 5. Retire stale tracks (kept in self.all_tracks for Stage-2 Re-ID)
        for track in active_tracks:
            if track.time_since_update > self.max_age:
                track.active = False

        self._prev_image_rgb = frame_image_rgb
        self._prev_detections = list(clean_detections)
        return [t for t in self.all_tracks if t.active]

    def track_sequence(
        self,
        frames_with_detections: Iterable[tuple[Any, Sequence[Any]]],
    ) -> list[GarmentTrack]:
        """Track detections across a sequence of (frame_meta, detections) pairs."""
        self.reset()
        for idx, (frame_meta, dets) in enumerate(frames_with_detections):
            if frame_meta is None:
                f_idx, ts_ms, img, fq = idx, idx * 1000, None, None
            elif isinstance(frame_meta, dict):
                f_idx = int(frame_meta.get("frame_index", idx))
                ts_ms = int(frame_meta.get("timestamp_ms", idx * 1000))
                img = frame_meta.get("image_rgb")
                fq = {
                    "sharpness_score": frame_meta.get("sharpness_score", 0.75),
                    "motion_blur_score": frame_meta.get("motion_blur_score", 0.0),
                    "brightness_score": frame_meta.get("brightness_score", 0.80),
                    "quality_score": frame_meta.get("quality_score", 0.75),
                }
            else:
                f_idx = int(getattr(frame_meta, "frame_index", idx))
                ts_ms = int(getattr(frame_meta, "timestamp_ms", idx * 1000))
                img = getattr(frame_meta, "image_rgb", None)
                fq = {
                    "sharpness_score": float(getattr(frame_meta, "sharpness_score", 0.75)),
                    "motion_blur_score": float(getattr(frame_meta, "motion_blur_score", 0.0)),
                    "brightness_score": float(getattr(frame_meta, "brightness_score", 0.80)),
                    "quality_score": float(getattr(frame_meta, "quality_score", 0.75)),
                }

            self.update(
                detections=dets,
                frame_index=f_idx,
                timestamp_ms=ts_ms,
                frame_image_rgb=img,
                frame_quality=fq,
            )
        return list(self.all_tracks)

    def get_tracks(self, min_hits: int = 1) -> list[GarmentTrack]:
        """Return all discovered garment tracks meeting min_hits."""
        return [t for t in self.all_tracks if t.hits >= min_hits]
