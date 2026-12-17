"""Global wardrobe Re-ID & temporal ensemble deduplicator.

Stage 2 of the multi-garment video tracker:
  1. Re-identifies and clusters garment tracks across revisit gaps (e.g., when
     the camera pans right across a closet and later pans back over already-seen
     garments), while strictly forbidding merges between co-occurring tracks,
     incompatible sections, conflicting patterns, or distant colors.
  2. Selects the SINGLE BEST unclipped sighting per canonical item using
     ``sharpness * bbox_area * edge_margin_unclipped * confidence`` for canonical
     ``crop_base64`` and ``cutout_base64``.
  3. Aggregates ``category``, ``section``, ``specific_type``, ``color``,
     ``color_hex``, ``pattern``, ``material``, and ``style`` via
     confidence-and-quality-weighted majority voting.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .garment_tracker import (
        GarmentTrack,
        TrackSighting,
        canonical_color_distance,
        clip_bbox,
        color_hist_similarity,
        compute_edge_margin_unclipped,
        compute_sighting_score,
        delta_e_cie76,
        dhash_similarity,
        hex_to_rgb,
        normalize_color_name,
        normalize_section,
        rgb_to_lab,
        section_compatibility_cost,
    )
except ImportError:
    from garment_tracker import (
        GarmentTrack,
        TrackSighting,
        canonical_color_distance,
        clip_bbox,
        color_hist_similarity,
        compute_edge_margin_unclipped,
        compute_sighting_score,
        delta_e_cie76,
        dhash_similarity,
        hex_to_rgb,
        normalize_color_name,
        normalize_section,
        rgb_to_lab,
        section_compatibility_cost,
    )

logger = logging.getLogger(__name__)

_GENERIC_TYPES = frozenset({"", "unknown", "clothing", "garment", "item", "apparel", "other"})
_COLOR_HEX_DEFAULTS: dict[str, str] = {
    "black": "#141414",
    "white": "#F5F5F5",
    "grey": "#80848A",
    "beige": "#D6C5A9",
    "cream": "#F3ECD8",
    "brown": "#6F4E37",
    "red": "#B8292F",
    "pink": "#E49AB0",
    "orange": "#D96B27",
    "yellow": "#E0B63A",
    "green": "#3E6B48",
    "teal": "#2B7A78",
    "blue": "#3168A6",
    "navy": "#1B2A4A",
    "purple": "#6B4C8C",
    "multicolor": "#7A6A8A",
}


@dataclass
class DeduplicatedGarment:
    """Canonical deduplicated garment ready for API / client consumption."""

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
    bbox: tuple[float, float, float, float]
    crop_base64: str
    cutout_base64: Optional[str]
    frames_detected: int
    first_seen_ms: int
    last_seen_ms: int
    frame_indices: list[int] = field(default_factory=list)
    best_frame_index: int = 0
    best_timestamp_ms: int = 0
    detection_sources: list[str] = field(default_factory=list)
    best_sighting_score: float = 0.0
    merged_track_ids: list[str] = field(default_factory=list)

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize to the camelCase JSON contract shared with mobile/Edge clients."""
        return {
            "trackId": self.track_id,
            "category": self.category,
            "section": self.section,
            "specificType": self.specific_type,
            "color": self.color,
            "colorHex": self.color_hex,
            "pattern": self.pattern,
            "material": self.material,
            "style": self.style,
            "description": self.description,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 4) for v in self.bbox],
            "cropDataUrl": self.crop_base64,
            "cutoutDataUrl": self.cutout_base64,
            "framesDetected": self.frames_detected,
            "firstSeenMs": self.first_seen_ms,
            "lastSeenMs": self.last_seen_ms,
            "frameIndices": self.frame_indices,
            "bestFrameIndex": self.best_frame_index,
            "detectionSources": self.detection_sources,
        }


@dataclass
class DeduplicationResult:
    """Output bundle from global Re-ID deduplication."""

    items: list[DeduplicatedGarment]
    tracks_before_reid: int
    duplicates_merged: int
    raw_detections: int
    dropped_low_quality: int = 0


def _tokenize(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 2}


def _type_similarity(sightings_a: Sequence[TrackSighting], sightings_b: Sequence[TrackSighting]) -> float:
    best_a = max(sightings_a, key=compute_sighting_score)
    best_b = max(sightings_b, key=compute_sighting_score)
    ta = (best_a.specific_type or best_a.category or "").strip().lower()
    tb = (best_b.specific_type or best_b.category or "").strip().lower()
    if not ta or not tb or ta in _GENERIC_TYPES or tb in _GENERIC_TYPES:
        return 0.5
    if ta == tb:
        return 1.0
    if ta in tb or tb in ta:
        return 0.85
    tok_a = _tokenize(ta)
    tok_b = _tokenize(tb)
    if not tok_a or not tok_b:
        return 0.5
    union = tok_a | tok_b
    return len(tok_a & tok_b) / len(union) if union else 0.0


def _dominant_pattern(sightings: Sequence[TrackSighting]) -> str:
    scores: dict[str, float] = defaultdict(float)
    for s in sightings:
        p = (s.pattern or "solid").strip().lower()
        scores[p] += max(0.05, s.confidence) * compute_edge_margin_unclipped(s.bbox)
    return max(scores, key=scores.get) if scores else "solid"


def _dominant_color_and_hex(sightings: Sequence[TrackSighting]) -> tuple[str, str]:
    color_weights: dict[str, float] = defaultdict(float)
    for s in sightings:
        cname = normalize_color_name(s.color) or "unknown"
        if cname != "unknown":
            w = max(0.05, s.confidence) * compute_edge_margin_unclipped(s.bbox) * (0.6 + 0.4 * s.sharpness_score)
            color_weights[cname] += w

    best_color = max(color_weights, key=color_weights.get) if color_weights else "unknown"

    matching_hexes: list[tuple[str, float, tuple[float, float, float]]] = []
    fallback_hexes: list[tuple[str, float, tuple[float, float, float]]] = []
    for s in sightings:
        rgb = hex_to_rgb(s.color_hex)
        if rgb is None:
            continue
        w = max(0.05, s.confidence) * compute_edge_margin_unclipped(s.bbox) * (0.6 + 0.4 * s.sharpness_score)
        lab = rgb_to_lab(rgb)
        norm_hex = f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
        fallback_hexes.append((norm_hex, w, lab))
        if normalize_color_name(s.color) == best_color:
            matching_hexes.append((norm_hex, w, lab))

    pool = matching_hexes if matching_hexes else fallback_hexes
    if not pool:
        return best_color, _COLOR_HEX_DEFAULTS.get(best_color, "#1F2937")

    total_w = sum(w for _, w, _ in pool)
    centroid_lab = (
        sum(lab[0] * w for _, w, lab in pool) / total_w,
        sum(lab[1] * w for _, w, lab in pool) / total_w,
        sum(lab[2] * w for _, w, lab in pool) / total_w,
    )
    # Pick actual sighting hex closest to weighted Lab centroid so the shade stays crisp
    best_hex = min(
        pool,
        key=lambda item: (
            (item[2][0] - centroid_lab[0]) ** 2
            + (item[2][1] - centroid_lab[1]) ** 2
            + (item[2][2] - centroid_lab[2]) ** 2
        ),
    )[0]
    return best_color, best_hex


class WardrobeDeduplicator:
    """Global wardrobe Re-ID and confidence-weighted temporal ensemble."""

    def __init__(
        self,
        reid_merge_threshold: float = 0.76,
        max_reid_delta_e: float = 28.0,
        min_confidence: float = 0.28,
        min_single_frame_confidence: float = 0.36,
    ) -> None:
        self.reid_merge_threshold = float(reid_merge_threshold)
        self.max_reid_delta_e = float(max_reid_delta_e)
        self.min_confidence = float(min_confidence)
        self.min_single_frame_confidence = float(min_single_frame_confidence)

    def _pair_reid_similarity(self, track_a: GarmentTrack, track_b: GarmentTrack) -> float:
        """Compute Stage-2 revisit similarity in [0, 1], or -1.0 when forbidden."""
        if not track_a.sightings or not track_b.sightings:
            return -1.0

        # Critical Co-occurrence Guard: two items visible simultaneously in the same
        # frame are distinct physical garments and MUST NEVER merge.
        frames_a = {s.frame_index for s in track_a.sightings}
        frames_b = {s.frame_index for s in track_b.sightings}
        if frames_a & frames_b:
            return -1.0

        ex_a = track_a.exemplars[:3]
        ex_b = track_b.exemplars[:3]
        best_a = ex_a[0]
        best_b = ex_b[0]

        compat, cat_pen = section_compatibility_cost(
            best_a.section,
            best_a.category,
            best_a.specific_type,
            best_b.section,
            best_b.category,
            best_b.specific_type,
        )
        if not compat:
            return -1.0
        # Cross-section tops<->outerwear requires high type overlap in Stage-2 revisit
        type_sim = _type_similarity(ex_a, ex_b)
        if best_a.section != best_b.section and type_sim < 0.50:
            return -1.0

        # Pattern Guard: never merge solid vs striped/plaid/checkered/printed
        pat_a = _dominant_pattern(track_a.sightings)
        pat_b = _dominant_pattern(track_b.sightings)
        if pat_a != pat_b:
            if {"solid", pat_a, pat_b} <= {"solid", "striped", "plaid", "checkered", "printed"}:
                if "solid" in (pat_a, pat_b) or {pat_a, pat_b} in (
                    {"striped", "plaid"},
                    {"striped", "checkered"},
                ):
                    return -1.0

        # Color Guard: canonical color & CIE76 Delta-E
        cname_a, hex_a = _dominant_color_and_hex(track_a.sightings)
        cname_b, hex_b = _dominant_color_and_hex(track_b.sightings)
        cname_dist = canonical_color_distance(cname_a, cname_b)
        if cname_dist is not None and cname_dist >= 0.70:
            return -1.0
        de = delta_e_cie76(hex_a, hex_b)
        if de is not None and de > self.max_reid_delta_e:
            return -1.0

        # Specific-type contradiction guard when both have explicit distinct names
        if type_sim < 0.20 and cat_pen >= 0.14:
            return -1.0

        # Multi-exemplar color histogram similarity
        hist_sims: list[float] = []
        if track_a.mean_hist is not None and track_b.mean_hist is not None:
            m_sim = color_hist_similarity(track_a.mean_hist.tolist(), track_b.mean_hist.tolist())
            if m_sim is not None:
                hist_sims.append(m_sim)
        for sa in ex_a:
            for sb in ex_b:
                hs = color_hist_similarity(sa.color_hist, sb.color_hist)
                if hs is not None:
                    hist_sims.append(hs)
        max_hist_sim = max(hist_sims) if hist_sims else None

        # Multi-exemplar dHash similarity
        dhash_sims = [
            ds
            for sa in ex_a
            for sb in ex_b
            for ds in (dhash_similarity(sa.crop_dhash, sb.crop_dhash),)
            if ds is not None
        ]
        max_dhash_sim = max(dhash_sims) if dhash_sims else None

        # Hard visual gate when appearance features strongly disagree
        if max_hist_sim is not None and max_hist_sim < 0.62:
            return -1.0
        if max_dhash_sim is not None and max_dhash_sim < 0.56:
            return -1.0

        # Aspect ratio consistency
        _, _, wa, ha = clip_bbox(best_a.bbox)
        _, _, wb, hb = clip_bbox(best_b.bbox)
        aspect_sim = 1.0
        if wa > 0 and ha > 0 and wb > 0 and hb > 0:
            ar_a, ar_b = wa / ha, wb / hb
            aspect_sim = min(ar_a, ar_b) / max(ar_a, ar_b)

        hex_sim = max(0.0, 1.0 - (de / 40.0)) if de is not None else (
            (1.0 - cname_dist) if cname_dist is not None else 0.75
        )
        pat_sim = 1.0 if pat_a == pat_b else 0.65

        weighted: list[tuple[float, float]] = [
            (hex_sim, 0.18),
            (type_sim, 0.14),
            (pat_sim, 0.08),
            (aspect_sim, 0.05),
        ]
        if max_hist_sim is not None:
            weighted.append((max_hist_sim, 0.35))
        if max_dhash_sim is not None:
            weighted.append((max_dhash_sim, 0.20))

        total_w = sum(w for _, w in weighted)
        sim = sum(v * w for v, w in weighted) / total_w
        sim -= 0.15 * cat_pen
        return float(max(0.0, min(1.0, sim)))

    def _cluster_tracks(self, tracks: Sequence[GarmentTrack]) -> list[list[GarmentTrack]]:
        """Complete-linkage greedy clustering across tracks for revisit Re-ID."""
        n = len(tracks)
        if n == 0:
            return []
        if n == 1:
            return [[tracks[0]]]

        sim_mat = np.full((n, n), -1.0, dtype=np.float64)
        candidate_pairs: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = self._pair_reid_similarity(tracks[i], tracks[j])
                sim_mat[i, j] = sim_mat[j, i] = sim
                if sim >= self.reid_merge_threshold:
                    candidate_pairs.append((sim, i, j))

        candidate_pairs.sort(key=lambda x: x[0], reverse=True)
        clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
        owner = {i: i for i in range(n)}

        for _, i, j in candidate_pairs:
            ci, cj = owner[i], owner[j]
            if ci == cj:
                continue
            members_i = clusters[ci]
            members_j = clusters[cj]
            # Complete-linkage check prevents transitive drift chains (A~B~C)
            all_ok = all(
                sim_mat[a, b] >= self.reid_merge_threshold
                for a in members_i
                for b in members_j
            )
            if not all_ok:
                continue
            clusters[ci].extend(members_j)
            for m in members_j:
                owner[m] = ci
            del clusters[cj]

        return [[tracks[idx] for idx in member_idxs] for member_idxs in clusters.values()]

    def _weighted_vote(
        self,
        values_and_weights: Sequence[tuple[Optional[str], float]],
        ignore_values: frozenset[str] = frozenset(),
        default: Optional[str] = None,
    ) -> Optional[str]:
        totals: dict[str, float] = defaultdict(float)
        canonical_casing: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for val, weight in values_and_weights:
            if not val:
                continue
            cleaned = str(val).strip()
            key = cleaned.lower()
            if key in ignore_values:
                continue
            totals[key] += weight
            canonical_casing[key][cleaned] += weight
        if not totals:
            return default
        best_key = max(totals, key=totals.get)
        casing_map = canonical_casing[best_key]
        return max(casing_map, key=casing_map.get)

    def _aggregate_cluster(
        self,
        cluster: Sequence[GarmentTrack],
        assigned_id: int,
    ) -> Optional[DeduplicatedGarment]:
        sightings: list[TrackSighting] = [s for t in cluster for s in t.sightings]
        if not sightings:
            return None

        scored = [(s, compute_sighting_score(s)) for s in sightings]
        best_sighting, best_score = max(scored, key=lambda pair: pair[1])
        unique_frames = sorted({s.frame_index for s in sightings})

        # Union recall filter: drop weak/tiny border slivers appearing in only 1 frame
        _, _, bw, bh = clip_bbox(best_sighting.bbox)
        best_area = bw * bh
        best_margin = compute_edge_margin_unclipped(best_sighting.bbox)
        if best_sighting.confidence < self.min_confidence:
            return None
        if len(unique_frames) == 1:
            if best_sighting.confidence < self.min_single_frame_confidence:
                return None
            if best_area < 0.014 and best_margin < 0.25:
                return None

        # Canonical cutout falls back to the highest-scoring sighting that has a cutout
        best_cutout = best_sighting.cutout_base64
        if not best_cutout:
            with_cutout = [(s, sc) for s, sc in scored if s.cutout_base64]
            if with_cutout:
                best_cutout = max(with_cutout, key=lambda pair: pair[1])[0].cutout_base64

        best_crop = best_sighting.crop_base64
        if not best_crop:
            with_crop = [(s, sc) for s, sc in scored if s.crop_base64]
            if with_crop:
                best_crop = max(with_crop, key=lambda pair: pair[1])[0].crop_base64

        # Confidence & framing weights for attribute majority voting
        weights = [
            max(0.05, s.confidence)
            * (0.55 + 0.45 * max(0.05, s.sharpness_score))
            * compute_edge_margin_unclipped(s.bbox)
            for s in sightings
        ]

        section = self._weighted_vote(
            [(normalize_section(s.section, s.category, s.specific_type), w) for s, w in zip(sightings, weights)],
            default=best_sighting.section,
        ) or "tops"
        category = self._weighted_vote(
            [(s.category, w) for s, w in zip(sightings, weights)],
            ignore_values=frozenset({"", "unknown", "other"}),
            default=best_sighting.category,
        ) or best_sighting.category
        specific_type = self._weighted_vote(
            [(s.specific_type, w) for s, w in zip(sightings, weights)],
            ignore_values=_GENERIC_TYPES,
            default=category,
        ) or category
        pattern = (
            self._weighted_vote(
                [(s.pattern.lower() if s.pattern else None, w) for s, w in zip(sightings, weights)],
                ignore_values=frozenset({"", "unknown"}),
                default="solid",
            )
            or "solid"
        )
        material = self._weighted_vote(
            [(s.material, w) for s, w in zip(sightings, weights)],
            ignore_values=frozenset({"", "unknown", "none", "null"}),
            default=None,
        )
        style = (
            self._weighted_vote(
                [(s.style, w) for s, w in zip(sightings, weights)],
                ignore_values=frozenset({"", "unknown"}),
                default="casual",
            )
            or "casual"
        )
        color, color_hex = _dominant_color_and_hex(sightings)

        # Pick description from highest-scoring sighting that provides one
        description = best_sighting.description
        if not description:
            with_desc = [(s, sc) for s, sc in scored if s.description]
            if with_desc:
                description = max(with_desc, key=lambda pair: pair[1])[0].description
        if not description:
            description = f"{color} {specific_type}".strip()

        # Confidence aggregation: weighted mean + mild multi-frame confirmation boost
        total_w = sum(weights)
        weighted_conf = sum(s.confidence * w for s, w in zip(sightings, weights)) / max(1e-6, total_w)
        if len(unique_frames) > 1:
            final_conf = min(0.99, weighted_conf + min(0.12, 0.03 * (len(unique_frames) - 1)))
        else:
            final_conf = min(0.95, weighted_conf)

        sources = sorted({s.detection_source for s in sightings if s.detection_source})
        return DeduplicatedGarment(
            track_id=assigned_id,
            category=category,
            section=section,
            specific_type=specific_type,
            color=color,
            color_hex=color_hex,
            pattern=pattern,
            material=material,
            style=style,
            description=description,
            confidence=float(final_conf),
            bbox=best_sighting.bbox,
            crop_base64=best_crop,
            cutout_base64=best_cutout,
            frames_detected=len(unique_frames),
            first_seen_ms=min(s.timestamp_ms for s in sightings),
            last_seen_ms=max(s.timestamp_ms for s in sightings),
            frame_indices=unique_frames,
            best_frame_index=best_sighting.frame_index,
            best_timestamp_ms=best_sighting.timestamp_ms,
            detection_sources=sources,
            best_sighting_score=float(best_score),
            merged_track_ids=[t.track_id for t in cluster],
        )

    def deduplicate(self, tracks: Sequence[GarmentTrack]) -> DeduplicationResult:
        """Merge revisited tracks and synthesize canonical wardrobe items."""
        valid_tracks = [t for t in tracks if t.sightings]
        raw_detections = sum(len(t.sightings) for t in valid_tracks)
        tracks_before = len(valid_tracks)

        clusters = self._cluster_tracks(valid_tracks)
        # Sort clusters chronologically by earliest sighting so track IDs are deterministic
        clusters.sort(key=lambda c: min(t.first_seen_ms for t in c))

        items: list[DeduplicatedGarment] = []
        dropped = 0
        next_id = 1
        for cluster in clusters:
            item = self._aggregate_cluster(cluster, assigned_id=next_id)
            if item is None:
                dropped += 1
                continue
            items.append(item)
            next_id += 1

        duplicates_merged = max(0, raw_detections - len(items))
        return DeduplicationResult(
            items=items,
            tracks_before_reid=tracks_before,
            duplicates_merged=duplicates_merged,
            raw_detections=raw_detections,
            dropped_low_quality=dropped,
        )
