"""AliceVision single-video wardrobe digitization package."""

from __future__ import annotations

try:
    from .keyframe_extractor import (
        PanAwareKeyframeExtractor,
        estimate_pan_shift,
        select_keyframes_from_base64,
        select_keyframes_from_base64_with_stats,
        select_optimal_keyframes,
        select_optimal_keyframes_with_stats,
    )
    from .models import (
        VALID_PATTERNS,
        VALID_SECTIONS,
        DigitizationResult,
        DigitizationStats,
        DigitizedGarment,
        ExtractedFrame,
        FrameGarmentDetection,
        GarmentTrack,
        KeyframeSelectionResult,
        QualityMetrics,
        SceneSegment,
        VideoInfo,
    )
    from .quality_assessor import (
        QualityAssessor,
        assess_extracted_frames,
        assess_image_quality,
        compute_dhash,
        compute_spatial_hsv_hist,
        hamming_distance,
        spatial_hist_cosine_similarity,
    )
    from .video_ingestor import (
        VideoIngestor,
        compute_adaptive_fps,
        decode_base64_to_rgb,
        encode_rgb_to_jpeg_base64,
        ingest_base64_frames,
        ingest_video,
        probe_video,
        resize_frame_max_side,
    )
except ImportError:
    from keyframe_extractor import (
        PanAwareKeyframeExtractor,
        estimate_pan_shift,
        select_keyframes_from_base64,
        select_keyframes_from_base64_with_stats,
        select_optimal_keyframes,
        select_optimal_keyframes_with_stats,
    )
    from models import (
        VALID_PATTERNS,
        VALID_SECTIONS,
        DigitizationResult,
        DigitizationStats,
        DigitizedGarment,
        ExtractedFrame,
        FrameGarmentDetection,
        GarmentTrack,
        KeyframeSelectionResult,
        QualityMetrics,
        SceneSegment,
        VideoInfo,
    )
    from quality_assessor import (
        QualityAssessor,
        assess_extracted_frames,
        assess_image_quality,
        compute_dhash,
        compute_spatial_hsv_hist,
        hamming_distance,
        spatial_hist_cosine_similarity,
    )
    from video_ingestor import (
        VideoIngestor,
        compute_adaptive_fps,
        decode_base64_to_rgb,
        encode_rgb_to_jpeg_base64,
        ingest_base64_frames,
        ingest_video,
        probe_video,
        resize_frame_max_side,
    )

__all__ = [
    "VALID_PATTERNS",
    "VALID_SECTIONS",
    "DigitizationResult",
    "DigitizationStats",
    "DigitizedGarment",
    "ExtractedFrame",
    "FrameGarmentDetection",
    "GarmentTrack",
    "KeyframeSelectionResult",
    "PanAwareKeyframeExtractor",
    "QualityAssessor",
    "QualityMetrics",
    "SceneSegment",
    "VideoInfo",
    "VideoIngestor",
    "assess_extracted_frames",
    "assess_image_quality",
    "compute_adaptive_fps",
    "compute_dhash",
    "compute_spatial_hsv_hist",
    "decode_base64_to_rgb",
    "encode_rgb_to_jpeg_base64",
    "estimate_pan_shift",
    "hamming_distance",
    "ingest_base64_frames",
    "ingest_video",
    "probe_video",
    "resize_frame_max_side",
    "select_keyframes_from_base64",
    "select_keyframes_from_base64_with_stats",
    "select_optimal_keyframes",
    "select_optimal_keyframes_with_stats",
    "spatial_hist_cosine_similarity",
]
