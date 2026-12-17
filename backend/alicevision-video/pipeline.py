"""End-to-end single-video wardrobe digitization pipeline.

Coordinates the 5 stages across the AliceVision video modules:
  1. Video / base64 ingestion & quality scoring (``video_ingestor``, ``quality_assessor``)
  2. Pan-aware adaptive keyframe extraction (``keyframe_extractor``)
  3. Multi-garment detection, cutout segmentation, and masked attributes
     (``garment_detector``, ``segmenter``, ``attribute_extractor``)
  4. Pan-compensated multi-garment tracking (``garment_tracker``)
  5. Global wardrobe Re-ID & temporal ensemble deduplication (``wardrobe_deduplicator``)
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

try:
    from .garment_tracker import GarmentTrack, GarmentTracker, det_get
    from .wardrobe_deduplicator import (
        DeduplicatedGarment,
        DeduplicationResult,
        WardrobeDeduplicator,
    )
except ImportError:
    from garment_tracker import GarmentTrack, GarmentTracker, det_get
    from wardrobe_deduplicator import (
        DeduplicatedGarment,
        DeduplicationResult,
        WardrobeDeduplicator,
    )

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent


def load_sibling_module(module_name: str) -> Any:
    """Import a sibling module whether loaded as a package or via sys.path."""
    pkg = __package__
    if pkg:
        try:
            return importlib.import_module(f".{module_name}", package=pkg)
        except ImportError:
            pass
    if str(_PACKAGE_DIR) not in sys.path:
        sys.path.insert(0, str(_PACKAGE_DIR))
    return importlib.import_module(module_name)


@dataclass
class PipelineStats:
    """Telemetry metrics produced by a single-video digitization run."""

    frames_sampled: int
    keyframes_analyzed: int
    raw_detections: int
    duplicates_merged: int
    tracks_before_reid: int
    unique_items: int
    scenes_detected: int = 0
    dropped_blurred_frames: int = 0
    duration_ms: int = 0
    processing_time_ms: int = 0
    mode: str = "local"

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "framesSampled": self.frames_sampled,
            "keyframesAnalyzed": self.keyframes_analyzed,
            "rawDetections": self.raw_detections,
            "duplicatesMerged": self.duplicates_merged,
            "tracksBeforeReId": self.tracks_before_reid,
            "uniqueItems": self.unique_items,
            "scenesDetected": self.scenes_detected,
            "droppedBlurredFrames": self.dropped_blurred_frames,
            "durationMs": self.duration_ms,
            "processingTimeMs": self.processing_time_ms,
            "mode": self.mode,
        }


@dataclass
class PipelineResult:
    """Complete output of WardrobeVideoPipeline."""

    items: list[DeduplicatedGarment]
    stats: PipelineStats
    keyframes: list[Any] = field(default_factory=list)
    tracks: list[GarmentTrack] = field(default_factory=list)

    def to_api_dict(self, include_keyframe_images: bool = False) -> dict[str, Any]:
        kf_entries: list[dict[str, Any]] = []
        for kf in self.keyframes:
            entry = {
                "frameIndex": int(det_get(kf, "frame_index", 0)),
                "timestampMs": int(det_get(kf, "timestamp_ms", 0)),
                "sharpnessScore": round(float(det_get(kf, "sharpness_score", 0.0)), 4),
                "motionBlurScore": round(float(det_get(kf, "motion_blur_score", 0.0)), 4),
                "brightnessScore": round(float(det_get(kf, "brightness_score", 0.0)), 4),
                "qualityScore": round(float(det_get(kf, "quality_score", 0.0)), 4),
                "sceneGroupId": int(det_get(kf, "scene_group_id", 0)),
            }
            if include_keyframe_images:
                b64 = det_get(kf, "jpeg_base64", "")
                if b64:
                    entry["jpegBase64"] = (
                        b64 if str(b64).startswith("data:") else f"data:image/jpeg;base64,{b64}"
                    )
            kf_entries.append(entry)

        return {
            "success": True,
            "items": [item.to_api_dict() for item in self.items],
            "stats": self.stats.to_api_dict(),
            "keyframes": kf_entries,
        }


def _resolve_effective_mode(requested_mode: str, api_key: Optional[str], per_frame_dets: Sequence[Sequence[Any]]) -> str:
    sources = {
        str(det_get(d, "detection_source", ""))
        for dets in per_frame_dets
        for d in dets
    }
    if any("vlm" in s for s in sources):
        return "hybrid"
    req = (requested_mode or "auto").strip().lower()
    if req in {"hybrid", "vlm"} and api_key:
        return "hybrid"
    return "local"


class WardrobeVideoPipeline:
    """Orchestrates keyframe extraction, garment detection, tracking, and Re-ID."""

    def __init__(
        self,
        mode: str = "auto",
        api_key: Optional[str] = None,
        max_keyframes: int = 24,
        max_items_per_frame: int = 10,
        use_grounding_dino: bool = False,
        prefer_rembg: bool = True,
        max_concurrency: int = 3,
        tracker: Optional[GarmentTracker] = None,
        deduplicator: Optional[WardrobeDeduplicator] = None,
        video_keyframe_selector: Optional[Callable[..., Any]] = None,
        base64_keyframe_selector: Optional[Callable[..., Any]] = None,
        detector_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.mode = (mode or "auto").strip().lower()
        self.api_key = api_key
        self.max_keyframes = max(1, min(36, int(max_keyframes)))
        self.max_items_per_frame = max(1, min(10, int(max_items_per_frame)))
        self.use_grounding_dino = bool(use_grounding_dino)
        self.prefer_rembg = bool(prefer_rembg)
        self.max_concurrency = max(1, min(6, int(max_concurrency)))
        self.tracker = tracker
        self.deduplicator = deduplicator
        self._video_keyframe_selector = video_keyframe_selector
        self._base64_keyframe_selector = base64_keyframe_selector
        self._detector_factory = detector_factory

    def _get_video_selector(self) -> Callable[..., Any]:
        if self._video_keyframe_selector is not None:
            return self._video_keyframe_selector
        mod = load_sibling_module("keyframe_extractor")
        return mod.select_optimal_keyframes_with_stats

    def _get_base64_selector(self) -> Callable[..., Any]:
        if self._base64_keyframe_selector is not None:
            return self._base64_keyframe_selector
        mod = load_sibling_module("keyframe_extractor")
        return mod.select_keyframes_from_base64_with_stats

    def _build_detector(self, active_mode: str, active_key: Optional[str]) -> Any:
        if self._detector_factory is not None:
            return self._detector_factory(
                api_key=active_key,
                mode=active_mode,
                use_grounding_dino=self.use_grounding_dino,
                prefer_rembg=self.prefer_rembg,
                max_items_per_frame=self.max_items_per_frame,
            )
        mod = load_sibling_module("garment_detector")
        return mod.GarmentDetector(
            api_key=active_key,
            mode=active_mode,
            use_grounding_dino=self.use_grounding_dino,
            prefer_rembg=self.prefer_rembg,
            max_items_per_frame=self.max_items_per_frame,
        )

    def _run_from_selection(
        self,
        kf_result: Any,
        active_mode: str,
        active_key: Optional[str],
        started_at: float,
        fallback_sampled: int = 0,
    ) -> PipelineResult:
        if isinstance(kf_result, list):
            keyframes = kf_result
            frames_sampled = max(fallback_sampled, len(keyframes))
            scenes_detected = 0
            dropped_blurred = 0
            duration_ms = 0
        else:
            keyframes = list(getattr(kf_result, "keyframes", []))
            frames_sampled = int(getattr(kf_result, "all_frames_count", len(keyframes)))
            scenes_detected = len(getattr(kf_result, "scene_segments", []) or [])
            dropped_blurred = int(getattr(kf_result, "dropped_blurred_count", 0))
            duration_ms = int(getattr(kf_result, "duration_ms", 0))

        if not keyframes:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            return PipelineResult(
                items=[],
                stats=PipelineStats(
                    frames_sampled=frames_sampled,
                    keyframes_analyzed=0,
                    raw_detections=0,
                    duplicates_merged=0,
                    tracks_before_reid=0,
                    unique_items=0,
                    scenes_detected=scenes_detected,
                    dropped_blurred_frames=dropped_blurred,
                    duration_ms=duration_ms,
                    processing_time_ms=elapsed_ms,
                    mode="local" if active_mode == "local" else ("hybrid" if active_key else "local"),
                ),
                keyframes=[],
                tracks=[],
            )

        detector = self._build_detector(active_mode, active_key)
        per_frame_dets = detector.detect_frames(
            keyframes,
            mode=active_mode,
            api_key=active_key,
            max_concurrency=self.max_concurrency,
        )

        tracker = self.tracker if self.tracker is not None else GarmentTracker()
        tracks = tracker.track_sequence(zip(keyframes, per_frame_dets))

        deduplicator = self.deduplicator if self.deduplicator is not None else WardrobeDeduplicator()
        dedup: DeduplicationResult = deduplicator.deduplicate(tracks)

        raw_detections = sum(len(d) for d in per_frame_dets)
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        eff_mode = _resolve_effective_mode(active_mode, active_key, per_frame_dets)

        stats = PipelineStats(
            frames_sampled=frames_sampled,
            keyframes_analyzed=len(keyframes),
            raw_detections=raw_detections,
            duplicates_merged=max(0, raw_detections - len(dedup.items)),
            tracks_before_reid=dedup.tracks_before_reid,
            unique_items=len(dedup.items),
            scenes_detected=scenes_detected,
            dropped_blurred_frames=dropped_blurred,
            duration_ms=duration_ms,
            processing_time_ms=elapsed_ms,
            mode=eff_mode,
        )
        return PipelineResult(
            items=dedup.items,
            stats=stats,
            keyframes=keyframes,
            tracks=tracks,
        )

    def digitize_video(
        self,
        video_path: str | Path,
        mode: Optional[str] = None,
        max_keyframes: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> PipelineResult:
        """Digitize all unique garments from a closet walkthrough video file."""
        started_at = time.perf_counter()
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        active_mode = (mode or self.mode or "auto").strip().lower()
        active_key = api_key or self.api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN")
        kf_limit = max(1, min(36, int(max_keyframes or self.max_keyframes)))

        selector = self._get_video_selector()
        kf_result = selector(str(path), max_keyframes=kf_limit)
        return self._run_from_selection(kf_result, active_mode, active_key, started_at)

    def digitize_frames(
        self,
        frames_base64: Sequence[str],
        timestamps_ms: Optional[Sequence[int]] = None,
        mode: Optional[str] = None,
        max_keyframes: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> PipelineResult:
        """Digitize all unique garments from an ordered sequence of base64 frames."""
        started_at = time.perf_counter()
        if not frames_base64:
            raise ValueError("frames_base64 must contain at least one frame")
        if timestamps_ms is not None and len(timestamps_ms) != len(frames_base64):
            raise ValueError("timestamps_ms length must match frames_base64 length")

        active_mode = (mode or self.mode or "auto").strip().lower()
        active_key = api_key or self.api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN")
        kf_limit = max(1, min(36, int(max_keyframes or self.max_keyframes)))

        selector = self._get_base64_selector()
        kf_result = selector(
            list(frames_base64),
            timestamps_ms=list(timestamps_ms) if timestamps_ms is not None else None,
            max_keyframes=kf_limit,
        )
        return self._run_from_selection(
            kf_result,
            active_mode,
            active_key,
            started_at,
            fallback_sampled=len(frames_base64),
        )


def digitize_video(
    video_path: str | Path,
    mode: str = "auto",
    max_keyframes: int = 24,
    api_key: Optional[str] = None,
    use_grounding_dino: bool = False,
    prefer_rembg: bool = True,
) -> PipelineResult:
    """Convenience entry point to digitize a video file."""
    pipeline = WardrobeVideoPipeline(
        mode=mode,
        api_key=api_key,
        max_keyframes=max_keyframes,
        use_grounding_dino=use_grounding_dino,
        prefer_rembg=prefer_rembg,
    )
    return pipeline.digitize_video(video_path)


def digitize_frames(
    frames_base64: Sequence[str],
    timestamps_ms: Optional[Sequence[int]] = None,
    mode: str = "auto",
    max_keyframes: int = 24,
    api_key: Optional[str] = None,
    use_grounding_dino: bool = False,
    prefer_rembg: bool = True,
) -> PipelineResult:
    """Convenience entry point to digitize a list of base64 frames."""
    pipeline = WardrobeVideoPipeline(
        mode=mode,
        api_key=api_key,
        max_keyframes=max_keyframes,
        use_grounding_dino=use_grounding_dino,
        prefer_rembg=prefer_rembg,
    )
    return pipeline.digitize_frames(frames_base64, timestamps_ms=timestamps_ms)
