"""Data contracts and pipeline models for AliceVision video wardrobe digitization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

VALID_SECTIONS: Tuple[str, ...] = (
    "tops",
    "outerwear",
    "bottoms",
    "dresses",
    "shoes",
    "accessories",
)

VALID_PATTERNS: Tuple[str, ...] = (
    "solid",
    "striped",
    "checkered",
    "plaid",
    "printed",
    "textured",
)


@dataclass
class ExtractedFrame:
    """Single decoded and quality-scored video frame (frozen contract)."""

    frame_index: int
    timestamp_ms: int
    image_rgb: np.ndarray
    jpeg_base64: str = ""
    sharpness_score: float = 0.0
    motion_blur_score: float = 0.0
    brightness_score: float = 0.0
    quality_score: float = 0.0
    dhash: str = ""
    scene_group_id: int = 0


@dataclass
class FrameGarmentDetection:
    """Single garment detection within a video keyframe (frozen contract)."""

    frame_index: int
    timestamp_ms: int
    bbox: Tuple[float, float, float, float]
    category: str
    section: str
    specific_type: str
    color: str
    color_hex: str
    pattern: str
    material: Optional[str] = None
    style: str = "casual"
    description: str = ""
    confidence: float = 0.0
    crop_rgb: Optional[np.ndarray] = None
    crop_base64: str = ""
    cutout_base64: Optional[str] = None
    color_hist: List[float] = field(default_factory=list)
    crop_dhash: str = ""
    detection_source: str = "unknown"


@dataclass
class VideoInfo:
    """Probed metadata for a video input file."""

    path: str
    duration_ms: int
    width: int
    height: int
    fps: float
    total_frames: int
    codec: str = ""
    rotation: int = 0


@dataclass
class QualityMetrics:
    """Detailed frame quality assessment metrics."""

    laplacian_var: float
    tenengrad_score: float
    spectral_sharpness: float
    sharpness_score: float
    motion_blur_score: float
    directional_anisotropy: float
    brightness_mean: float
    exposure_clipping: float
    brightness_score: float
    quality_score: float
    dhash: str
    spatial_hsv_hist: List[float] = field(default_factory=list)


@dataclass
class SceneSegment:
    """Timeline segment representing one visual closet view."""

    scene_group_id: int
    start_frame_index: int
    end_frame_index: int
    start_timestamp_ms: int
    end_timestamp_ms: int
    candidate_count: int
    representative_frame_index: int
    mean_pan_shift: Tuple[float, float] = (0.0, 0.0)


@dataclass
class KeyframeSelectionResult:
    """Output of pan-aware adaptive keyframe extraction."""

    keyframes: List[ExtractedFrame]
    all_frames_count: int
    scene_segments: List[SceneSegment] = field(default_factory=list)
    dropped_blurred_count: int = 0
    adaptive_fps: float = 0.0
    duration_ms: int = 0


@dataclass
class GarmentTrack:
    """Temporal track of one garment across multiple keyframes."""

    track_id: int
    section: str
    detections: List[FrameGarmentDetection] = field(default_factory=list)
    frame_indices: List[int] = field(default_factory=list)
    first_seen_ms: int = 0
    last_seen_ms: int = 0


@dataclass
class DigitizedGarment:
    """Deduplicated canonical wardrobe garment produced from a video."""

    track_id: int
    category: str
    section: str
    specific_type: str
    color: str
    color_hex: str
    pattern: str
    material: Optional[str]
    style: str
    description: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    crop_base64: str
    cutout_base64: Optional[str]
    frames_detected: int
    first_seen_ms: int
    last_seen_ms: int
    representative_frame_index: int
    detection_sources: List[str] = field(default_factory=list)


@dataclass
class DigitizationStats:
    """Summary counters for a single-video wardrobe digitization run."""

    frames_sampled: int
    keyframes_analyzed: int
    raw_detections: int
    duplicates_merged: int
    scenes_detected: int = 0
    duration_ms: int = 0
    processing_ms: int = 0


@dataclass
class DigitizationResult:
    """Top-level response contract for full-video wardrobe digitization."""

    items: List[DigitizedGarment]
    stats: DigitizationStats
    keyframes: List[ExtractedFrame] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)
