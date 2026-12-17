"""Pan-aware adaptive keyframe extraction for single-video wardrobe digitization."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    from .models import ExtractedFrame, KeyframeSelectionResult, SceneSegment
    from .quality_assessor import (
        QualityAssessor,
        compute_spatial_hsv_hist,
        hamming_distance,
        spatial_hist_cosine_similarity,
    )
    from .video_ingestor import compute_adaptive_fps, ingest_base64_frames, ingest_video, probe_video
except ImportError:
    from models import ExtractedFrame, KeyframeSelectionResult, SceneSegment
    from quality_assessor import (
        QualityAssessor,
        compute_spatial_hsv_hist,
        hamming_distance,
        spatial_hist_cosine_similarity,
    )
    from video_ingestor import compute_adaptive_fps, ingest_base64_frames, ingest_video, probe_video


def _prepare_pan_proxy(image_rgb: np.ndarray, max_side: int = 160) -> Tuple[np.ndarray, np.ndarray]:
    """Build float32 grayscale thumbnail + matching Hann window for phase correlation."""
    if image_rgb.ndim == 2:
        gray = image_rgb
    else:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    scale = min(1.0, max_side / float(max(h, w, 1)))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hann = cv2.createHanningWindow((nw, nh), cv2.CV_32F)
    return small, hann


def estimate_pan_shift(
    prev_proxy: Tuple[np.ndarray, np.ndarray],
    curr_proxy: Tuple[np.ndarray, np.ndarray],
    min_response: float = 0.12,
) -> Tuple[float, float, float]:
    """Estimate normalized camera pan displacement (dx_norm, dy_norm, response) via phase correlation."""
    prev_gray, hann = prev_proxy
    curr_gray, _ = curr_proxy
    if prev_gray.shape != curr_gray.shape:
        curr_gray = cv2.resize(curr_gray, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_AREA)

    shift, response = cv2.phaseCorrelate(prev_gray, curr_gray, hann)
    if response < min_response:
        return 0.0, 0.0, float(response)

    h, w = prev_gray.shape[:2]
    dx_norm = float(np.clip(shift[0] / max(w, 1), -0.75, 0.75))
    dy_norm = float(np.clip(shift[1] / max(h, 1), -0.75, 0.75))
    return dx_norm, dy_norm, float(response)


def _selection_rank(frame: ExtractedFrame) -> float:
    """Rank keyframe candidates favoring overall quality, sharpness, and blur absence."""
    return (
        frame.quality_score
        + 0.15 * frame.sharpness_score
        - 0.15 * frame.motion_blur_score
    )


class PanAwareKeyframeExtractor:
    """Segment a closet walkthrough video into visual views and pick crisp keyframes."""

    def __init__(
        self,
        assessor: Optional[QualityAssessor] = None,
        blur_threshold: float = 0.52,
        pan_shift_threshold: float = 0.30,
        dhash_threshold: int = 12,
        hsv_similarity_threshold: float = 0.82,
        max_scene_span_ms: int = 4500,
    ) -> None:
        self.assessor = assessor or QualityAssessor()
        self.blur_threshold = blur_threshold
        self.pan_shift_threshold = pan_shift_threshold
        self.dhash_threshold = dhash_threshold
        self.hsv_similarity_threshold = hsv_similarity_threshold
        self.max_scene_span_ms = max_scene_span_ms

    def _ensure_scored(
        self, frames: Sequence[ExtractedFrame]
    ) -> Tuple[List[ExtractedFrame], Dict[int, List[float]], Dict[int, Tuple[np.ndarray, np.ndarray]]]:
        """Score any unscored frames and compute spatial HSV + phase-correlation proxies."""
        scored: List[ExtractedFrame] = []
        spatial_hists: Dict[int, List[float]] = {}
        proxies: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        for idx, frame in enumerate(frames):
            needs_scoring = (
                not frame.dhash
                or (frame.quality_score == 0.0 and frame.sharpness_score == 0.0 and frame.brightness_score == 0.0)
            )
            if needs_scoring:
                updated, metrics = self.assessor.assess_frame(frame)
                hist = metrics.spatial_hsv_hist
            else:
                updated = frame
                hist = compute_spatial_hsv_hist(frame.image_rgb)

            scored.append(updated)
            spatial_hists[id(updated)] = hist
            proxies[id(updated)] = _prepare_pan_proxy(updated.image_rgb)

        # Preserve chronological order
        paired = list(zip(scored, range(len(scored))))
        paired.sort(key=lambda item: (item[0].timestamp_ms, item[0].frame_index, item[1]))
        ordered = [item[0] for item in paired]
        return ordered, spatial_hists, proxies

    def _filter_blank_and_whip_blur(
        self,
        ordered: List[ExtractedFrame],
        blur_threshold: float,
    ) -> Tuple[List[ExtractedFrame], int, Dict[int, int]]:
        """Drop blank/transition frames and mid-whip blurred frames when sharp neighbors exist."""
        if len(ordered) <= 1:
            return list(ordered), 0, {}

        # 1. Remove blank / solid-black / solid-white transition frames unless all are blank
        non_blank = [
            f for f in ordered if f.brightness_score >= 0.08 and f.sharpness_score >= 0.02
        ]
        working = non_blank if non_blank else list(ordered)
        if len(working) <= 1:
            return working, len(ordered) - len(working), {}

        # 2. Check if sharp frames exist in the sequence at all
        sharp_mask = [f.motion_blur_score < blur_threshold for f in working]
        if not any(sharp_mask):
            # All frames are somewhat blurred; keep all so best available survive
            return working, len(ordered) - len(working), {}

        # Identify frames that are either globally blurred or severely blurred relative to neighbors
        keep_mask: List[bool] = [True] * len(working)
        for i, frame in enumerate(working):
            is_hard_blur = frame.motion_blur_score >= blur_threshold
            is_local_whip = False
            if not is_hard_blur and frame.motion_blur_score >= max(0.38, blur_threshold - 0.12):
                neighbors = working[max(0, i - 3) : min(len(working), i + 4)]
                sharp_neighbors = [
                    n for j, n in enumerate(neighbors, start=max(0, i - 3))
                    if j != i and n.motion_blur_score < 0.35
                ]
                if sharp_neighbors:
                    best_nb_sharp = max(n.sharpness_score for n in sharp_neighbors)
                    best_nb_qual = max(n.quality_score for n in sharp_neighbors)
                    if (
                        frame.sharpness_score <= 0.72 * best_nb_sharp
                        and frame.quality_score <= 0.80 * best_nb_qual
                    ):
                        is_local_whip = True

            if is_hard_blur or is_local_whip:
                keep_mask[i] = False

        # Never leave a huge blind gap (> max_scene_span_ms) if a long run was entirely blurred
        if any(keep_mask):
            run_start: Optional[int] = None
            for i, kept in enumerate(keep_mask):
                if not kept and run_start is None:
                    run_start = i
                elif kept and run_start is not None:
                    self._rescue_long_blurred_run(working, keep_mask, run_start, i - 1)
                    run_start = None
            if run_start is not None:
                self._rescue_long_blurred_run(working, keep_mask, run_start, len(working) - 1)

        surviving: List[ExtractedFrame] = []
        dropped_before: Dict[int, int] = {}
        dropped_since_last = 0
        for f, keep in zip(working, keep_mask):
            if keep:
                surviving.append(f)
                dropped_before[id(f)] = dropped_since_last
                dropped_since_last = 0
            else:
                dropped_since_last += 1

        if not surviving:
            surviving = [max(working, key=_selection_rank)]
            dropped_before = {id(surviving[0]): 0}

        dropped_blurred = len(working) - len(surviving)
        return surviving, dropped_blurred, dropped_before

    def _rescue_long_blurred_run(
        self,
        working: List[ExtractedFrame],
        keep_mask: List[bool],
        start_idx: int,
        end_idx: int,
    ) -> None:
        """Rescue the sharpest frame inside a blurred run if temporal gap exceeds max_scene_span_ms."""
        prev_ts = working[start_idx - 1].timestamp_ms if start_idx > 0 else working[start_idx].timestamp_ms
        next_ts = (
            working[end_idx + 1].timestamp_ms
            if end_idx + 1 < len(working)
            else working[end_idx].timestamp_ms
        )
        if next_ts - prev_ts > self.max_scene_span_ms:
            best_idx = max(range(start_idx, end_idx + 1), key=lambda k: _selection_rank(working[k]))
            keep_mask[best_idx] = True

    def _segment_into_views(
        self,
        frames: List[ExtractedFrame],
        spatial_hists: Dict[int, List[float]],
        proxies: Dict[int, Tuple[np.ndarray, np.ndarray]],
        dropped_before: Dict[int, int],
        pan_shift_threshold: float,
        dhash_threshold: int,
        hsv_similarity_threshold: float,
    ) -> Tuple[List[List[ExtractedFrame]], List[Tuple[float, float]]]:
        """Group chronologically ordered frames into overlapping visual closet views."""
        if not frames:
            return [], []

        thumbs: Dict[int, np.ndarray] = {
            id(f): cv2.resize(f.image_rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            for f in frames
        }

        groups: List[List[ExtractedFrame]] = [[replace(frames[0], scene_group_id=0)]]
        group_shifts: List[Tuple[float, float]] = [(0.0, 0.0)]

        scene_id = 0
        anchor = frames[0]
        anchor_hist = spatial_hists[id(anchor)]
        anchor_thumb = thumbs[id(anchor)]
        prev = frames[0]
        prev_hist = anchor_hist
        cum_dx = 0.0
        cum_dy = 0.0

        for curr in frames[1:]:
            curr_hist = spatial_hists[id(curr)]
            curr_thumb = thumbs[id(curr)]
            dx, dy, resp = estimate_pan_shift(proxies[id(prev)], proxies[id(curr)])
            if resp >= 0.12:
                cum_dx += dx
                cum_dy += dy
            cum_pan = math.hypot(cum_dx, cum_dy)

            anchor_dhash = hamming_distance(anchor.dhash, curr.dhash)
            anchor_hsv = spatial_hist_cosine_similarity(anchor_hist, curr_hist)
            anchor_mad = float(np.mean(np.abs(curr_thumb - anchor_thumb)))
            step_dhash = hamming_distance(prev.dhash, curr.dhash)
            step_hsv = spatial_hist_cosine_similarity(prev_hist, curr_hist)
            whip_gap = dropped_before.get(id(curr), 0) > 0 and (
                anchor_dhash >= max(6, dhash_threshold // 2) or anchor_mad >= 0.055
            )

            pan_boundary = cum_pan >= pan_shift_threshold
            dhash_boundary = anchor_dhash >= dhash_threshold and (
                anchor_hsv < 0.94 or anchor_mad >= 0.065 or anchor_dhash >= dhash_threshold + 4
            )
            hsv_boundary = anchor_hsv < hsv_similarity_threshold
            step_cut = step_dhash >= (dhash_threshold + 4) or step_hsv < (hsv_similarity_threshold - 0.08)
            long_drift = (
                (curr.timestamp_ms - anchor.timestamp_ms) >= self.max_scene_span_ms
                and (anchor_dhash >= 5 or anchor_hsv < 0.94 or anchor_mad >= 0.05)
            )

            if pan_boundary or dhash_boundary or hsv_boundary or step_cut or whip_gap or long_drift:
                scene_id += 1
                anchor = curr
                anchor_hist = curr_hist
                anchor_thumb = curr_thumb
                cum_dx = 0.0
                cum_dy = 0.0
                groups.append([replace(curr, scene_group_id=scene_id)])
                group_shifts.append((dx, dy))
            else:
                groups[-1].append(replace(curr, scene_group_id=scene_id))
                prev_sx, prev_sy = group_shifts[-1]
                group_shifts[-1] = (prev_sx + dx, prev_sy + dy)

            prev = curr
            prev_hist = curr_hist

        return groups, group_shifts

    def _select_with_budget(
        self,
        groups: List[List[ExtractedFrame]],
        all_clean_frames: List[ExtractedFrame],
        max_keyframes: int,
        min_keyframes: int,
    ) -> List[ExtractedFrame]:
        """Pick sharpest representative per view and reconcile against [min_keyframes, max_keyframes]."""
        representatives = [max(group, key=_selection_rank) for group in groups]

        if len(representatives) > max_keyframes:
            # Stratified timeline bucketing guarantees start-to-end closet coverage
            chosen: List[ExtractedFrame] = []
            n = len(representatives)
            for b in range(max_keyframes):
                lo = int(math.floor(b * n / max_keyframes))
                hi = int(math.floor((b + 1) * n / max_keyframes))
                hi = max(lo + 1, min(n, hi))
                bucket = representatives[lo:hi]
                chosen.append(max(bucket, key=_selection_rank))
            selected = chosen
        elif len(representatives) < min_keyframes and len(all_clean_frames) > len(representatives):
            selected = list(representatives)
            used_keys = {(f.timestamp_ms, f.frame_index) for f in selected}
            remaining = [
                f for f in all_clean_frames if (f.timestamp_ms, f.frame_index) not in used_keys
            ]
            target_total = min(min_keyframes, len(all_clean_frames))
            while len(selected) < target_total and remaining:
                # Prefer high quality plus temporal distance from already chosen keyframes
                def _spread_score(cand: ExtractedFrame) -> float:
                    min_dt = min(abs(cand.timestamp_ms - s.timestamp_ms) for s in selected)
                    return _selection_rank(cand) + 0.15 * min(1.0, min_dt / 1500.0)

                nxt = max(remaining, key=_spread_score)
                selected.append(nxt)
                remaining.remove(nxt)
        else:
            selected = representatives

        selected.sort(key=lambda f: (f.timestamp_ms, f.frame_index))
        return [replace(f, scene_group_id=i) for i, f in enumerate(selected)]

    def extract_from_frames(
        self,
        frames: Sequence[ExtractedFrame],
        max_keyframes: int = 18,
        min_keyframes: int = 1,
        blur_threshold: Optional[float] = None,
        pan_shift_threshold: Optional[float] = None,
        dhash_threshold: Optional[int] = None,
        hsv_similarity_threshold: Optional[float] = None,
    ) -> KeyframeSelectionResult:
        """Select optimal pan-aware keyframes from already-decoded ExtractedFrame items."""
        if max_keyframes < 1:
            raise ValueError("max_keyframes must be >= 1")
        if min_keyframes < 0:
            raise ValueError("min_keyframes must be >= 0")
        if not frames:
            return KeyframeSelectionResult(keyframes=[], all_frames_count=0)

        eff_blur = self.blur_threshold if blur_threshold is None else blur_threshold
        eff_pan = self.pan_shift_threshold if pan_shift_threshold is None else pan_shift_threshold
        eff_dhash = self.dhash_threshold if dhash_threshold is None else dhash_threshold
        eff_hsv = (
            self.hsv_similarity_threshold
            if hsv_similarity_threshold is None
            else hsv_similarity_threshold
        )

        ordered, spatial_hists, proxies = self._ensure_scored(frames)
        clean_frames, dropped_blurred, dropped_before = self._filter_blank_and_whip_blur(
            ordered, eff_blur
        )

        groups, group_shifts = self._segment_into_views(
            clean_frames,
            spatial_hists=spatial_hists,
            proxies=proxies,
            dropped_before=dropped_before,
            pan_shift_threshold=eff_pan,
            dhash_threshold=eff_dhash,
            hsv_similarity_threshold=eff_hsv,
        )

        scene_segments: List[SceneSegment] = []
        for idx, (grp, shift) in enumerate(zip(groups, group_shifts)):
            rep = max(grp, key=_selection_rank)
            scene_segments.append(
                SceneSegment(
                    scene_group_id=idx,
                    start_frame_index=grp[0].frame_index,
                    end_frame_index=grp[-1].frame_index,
                    start_timestamp_ms=grp[0].timestamp_ms,
                    end_timestamp_ms=grp[-1].timestamp_ms,
                    candidate_count=len(grp),
                    representative_frame_index=rep.frame_index,
                    mean_pan_shift=shift,
                )
            )

        selected = self._select_with_budget(
            groups=groups,
            all_clean_frames=clean_frames,
            max_keyframes=max_keyframes,
            min_keyframes=min(min_keyframes, max_keyframes),
        )
        duration_ms = max(0, ordered[-1].timestamp_ms - ordered[0].timestamp_ms)

        return KeyframeSelectionResult(
            keyframes=selected,
            all_frames_count=len(ordered),
            scene_segments=scene_segments,
            dropped_blurred_count=dropped_blurred,
            duration_ms=duration_ms,
        )

    def extract_from_video(
        self,
        video_path: Union[str, Path],
        max_keyframes: int = 18,
        min_keyframes: int = 1,
        max_raw_frames: int = 180,
        max_side: int = 1280,
        **kwargs,
    ) -> KeyframeSelectionResult:
        """Ingest a video file at adaptive FPS and select pan-aware optimal keyframes."""
        info = probe_video(video_path)
        duration_s = info.duration_ms / 1000.0 if info.duration_ms > 0 else 0.0
        adaptive_fps = compute_adaptive_fps(duration_s=duration_s, max_raw_frames=max_raw_frames)
        raw_frames = ingest_video(
            video_path=video_path,
            max_raw_frames=max_raw_frames,
            max_side=max_side,
        )
        result = self.extract_from_frames(
            raw_frames,
            max_keyframes=max_keyframes,
            min_keyframes=min_keyframes,
            **kwargs,
        )
        result.adaptive_fps = adaptive_fps
        if info.duration_ms > 0:
            result.duration_ms = info.duration_ms
        return result

    def extract_from_base64(
        self,
        frames_base64: Sequence[str],
        timestamps_ms: Optional[Sequence[int]] = None,
        max_keyframes: int = 18,
        min_keyframes: int = 1,
        max_raw_frames: int = 180,
        max_side: int = 1280,
        **kwargs,
    ) -> KeyframeSelectionResult:
        """Ingest base64-encoded frames and select pan-aware optimal keyframes."""
        raw_frames = ingest_base64_frames(
            frames_base64=frames_base64,
            timestamps_ms=timestamps_ms,
            max_raw_frames=max_raw_frames,
            max_side=max_side,
        )
        return self.extract_from_frames(
            raw_frames,
            max_keyframes=max_keyframes,
            min_keyframes=min_keyframes,
            **kwargs,
        )


def select_optimal_keyframes_with_stats(
    frames_or_video: Union[str, Path, Sequence[ExtractedFrame]],
    max_keyframes: int = 18,
    min_keyframes: int = 1,
    max_raw_frames: int = 180,
    max_side: int = 1280,
    blur_threshold: float = 0.52,
    pan_shift_threshold: float = 0.30,
    dhash_threshold: int = 12,
    hsv_similarity_threshold: float = 0.82,
) -> KeyframeSelectionResult:
    """Run pan-aware keyframe selection on ExtractedFrame items or a video file path."""
    extractor = PanAwareKeyframeExtractor(
        blur_threshold=blur_threshold,
        pan_shift_threshold=pan_shift_threshold,
        dhash_threshold=dhash_threshold,
        hsv_similarity_threshold=hsv_similarity_threshold,
    )
    if isinstance(frames_or_video, (str, Path)):
        return extractor.extract_from_video(
            video_path=frames_or_video,
            max_keyframes=max_keyframes,
            min_keyframes=min_keyframes,
            max_raw_frames=max_raw_frames,
            max_side=max_side,
        )
    return extractor.extract_from_frames(
        frames=frames_or_video,
        max_keyframes=max_keyframes,
        min_keyframes=min_keyframes,
    )


def select_optimal_keyframes(
    frames_or_video: Union[str, Path, Sequence[ExtractedFrame]],
    max_keyframes: int = 18,
    min_keyframes: int = 1,
    max_raw_frames: int = 180,
    max_side: int = 1280,
    blur_threshold: float = 0.52,
    pan_shift_threshold: float = 0.30,
    dhash_threshold: int = 12,
    hsv_similarity_threshold: float = 0.82,
) -> List[ExtractedFrame]:
    """Select pan-aware, blur-filtered representative keyframes (up to max_keyframes, 36+ supported)."""
    return select_optimal_keyframes_with_stats(
        frames_or_video=frames_or_video,
        max_keyframes=max_keyframes,
        min_keyframes=min_keyframes,
        max_raw_frames=max_raw_frames,
        max_side=max_side,
        blur_threshold=blur_threshold,
        pan_shift_threshold=pan_shift_threshold,
        dhash_threshold=dhash_threshold,
        hsv_similarity_threshold=hsv_similarity_threshold,
    ).keyframes


def select_keyframes_from_base64_with_stats(
    frames_base64: Sequence[str],
    timestamps_ms: Optional[Sequence[int]] = None,
    max_keyframes: int = 18,
    min_keyframes: int = 1,
    max_raw_frames: int = 180,
    max_side: int = 1280,
    blur_threshold: float = 0.52,
    pan_shift_threshold: float = 0.30,
    dhash_threshold: int = 12,
    hsv_similarity_threshold: float = 0.82,
) -> KeyframeSelectionResult:
    """Run pan-aware keyframe selection on base64 image strings with full stats."""
    extractor = PanAwareKeyframeExtractor(
        blur_threshold=blur_threshold,
        pan_shift_threshold=pan_shift_threshold,
        dhash_threshold=dhash_threshold,
        hsv_similarity_threshold=hsv_similarity_threshold,
    )
    return extractor.extract_from_base64(
        frames_base64=frames_base64,
        timestamps_ms=timestamps_ms,
        max_keyframes=max_keyframes,
        min_keyframes=min_keyframes,
        max_raw_frames=max_raw_frames,
        max_side=max_side,
    )


def select_keyframes_from_base64(
    frames_base64: Sequence[str],
    timestamps_ms: Optional[Sequence[int]] = None,
    max_keyframes: int = 18,
    min_keyframes: int = 1,
    max_raw_frames: int = 180,
    max_side: int = 1280,
    blur_threshold: float = 0.52,
    pan_shift_threshold: float = 0.30,
    dhash_threshold: int = 12,
    hsv_similarity_threshold: float = 0.82,
) -> List[ExtractedFrame]:
    """Select pan-aware, blur-filtered representative keyframes from base64 image frames."""
    return select_keyframes_from_base64_with_stats(
        frames_base64=frames_base64,
        timestamps_ms=timestamps_ms,
        max_keyframes=max_keyframes,
        min_keyframes=min_keyframes,
        max_raw_frames=max_raw_frames,
        max_side=max_side,
        blur_threshold=blur_threshold,
        pan_shift_threshold=pan_shift_threshold,
        dhash_threshold=dhash_threshold,
        hsv_similarity_threshold=hsv_similarity_threshold,
    ).keyframes
