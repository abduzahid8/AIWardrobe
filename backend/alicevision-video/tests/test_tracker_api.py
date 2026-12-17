"""Tests for garment_tracker, wardrobe_deduplicator, pipeline, FastAPI app, and CLI."""

from __future__ import annotations

import base64
import itertools
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app import create_app
import cli
from garment_tracker import (
    GarmentTracker,
    _hungarian_assignment,
    bbox_iou,
    delta_e_cie76,
    estimate_pan_offset,
)
from pipeline import WardrobeVideoPipeline
from wardrobe_deduplicator import (
    WardrobeDeduplicator,
    compute_edge_margin_unclipped,
    compute_sighting_score,
)


@dataclass
class DummyExtractedFrame:
    frame_index: int
    timestamp_ms: int
    image_rgb: np.ndarray
    jpeg_base64: str = ""
    sharpness_score: float = 0.88
    motion_blur_score: float = 0.05
    brightness_score: float = 0.85
    quality_score: float = 0.88
    dhash: str = "0123456789abcdef"
    scene_group_id: int = 0


@dataclass
class DummyDetection:
    frame_index: int
    timestamp_ms: int
    bbox: tuple[float, float, float, float]
    category: str
    section: str
    specific_type: str
    color: str
    color_hex: str
    pattern: str = "solid"
    material: Optional[str] = "cotton"
    style: str = "casual"
    description: str = ""
    confidence: float = 0.90
    crop_rgb: Optional[np.ndarray] = None
    crop_base64: str = "data:image/jpeg;base64,MOCKCROP"
    cutout_base64: Optional[str] = "data:image/png;base64,MOCKCUTOUT"
    color_hist: list[float] = field(default_factory=list)
    crop_dhash: str = "0000000000000000"
    detection_source: str = "mock_vlm"


def _make_hist(peak_bin: int, n_bins: int = 48) -> list[float]:
    vec = np.full(n_bins, 0.01, dtype=np.float64)
    vec[peak_bin % n_bins] = 1.0
    vec /= np.linalg.norm(vec)
    return vec.tolist()


def _make_jpeg_data_url(width: int = 64, height: int = 64, color: tuple[int, int, int] = (40, 80, 140)) -> str:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _make_textured_closet_scene(width: int = 640, height: int = 360) -> np.ndarray:
    rng = np.random.default_rng(42)
    canvas = rng.integers(200, 240, size=(height, width, 3), dtype=np.uint8)
    # Draw distinct textured blocks so ORB and phase correlation have strong anchor features
    cv2.rectangle(canvas, (80, 40), (220, 290), (25, 45, 105), -1)
    for y in range(50, 285, 16):
        cv2.line(canvas, (90, y), (210, y), (220, 220, 235), 2)
    cv2.rectangle(canvas, (260, 50), (390, 280), (175, 45, 50), -1)
    for x in range(270, 385, 14):
        cv2.line(canvas, (x, 60), (x, 270), (245, 220, 190), 2)
    cv2.rectangle(canvas, (430, 60), (560, 290), (45, 110, 65), -1)
    cv2.circle(canvas, (495, 175), 36, (235, 235, 235), 3)
    return canvas


def _shift_image(img: np.ndarray, dx_px: int, dy_px: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    mat = np.float32([[1, 0, dx_px], [0, 1, dy_px]])
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------
# 1. GarmentTracker Tests
# ----------------------------------------------------------------------


def test_hungarian_assignment_matches_bruteforce_optimum() -> None:
    rng = np.random.default_rng(7)
    for rows, cols in [(3, 3), (3, 5), (5, 3), (4, 4)]:
        mat = rng.uniform(0.05, 0.95, size=(rows, cols))
        mat[0, 0] = 1e6  # forbidden edge
        r_ind, c_ind = _hungarian_assignment(mat)
        assert len(r_ind) == min(rows, cols)
        assert len(set(r_ind)) == len(r_ind)
        assert len(set(c_ind)) == len(c_ind)
        got_cost = sum(mat[r, c] for r, c in zip(r_ind, c_ind))

        # Brute-force reference for small matrices
        best_cost = float("inf")
        if rows <= cols:
            for perm in itertools.permutations(range(cols), rows):
                best_cost = min(best_cost, sum(mat[i, perm[i]] for i in range(rows)))
        else:
            for perm in itertools.permutations(range(rows), cols):
                best_cost = min(best_cost, sum(mat[perm[j], j] for j in range(cols)))
        assert abs(got_cost - best_cost) < 1e-9


def test_estimate_pan_offset_recovers_pixel_and_constellation_shifts() -> None:
    scene1 = _make_textured_closet_scene(640, 360)
    dx_px, dy_px = -128, 18  # camera panned right -> scene shifted left by 20% width
    scene2 = _shift_image(scene1, dx_px=dx_px, dy_px=dy_px)

    est = estimate_pan_offset(scene1, scene2)
    assert est.method in {"orb_median", "phase_correlation"}
    assert abs(est.dx - (-0.20)) < 0.03
    assert abs(est.dy - (18.0 / 360.0)) < 0.03

    # Constellation fallback when raw images are absent
    prev_dets = [
        DummyDetection(0, 0, (0.45, 0.20, 0.16, 0.50), "Shirt", "tops", "oxford shirt", "white", "#F5F5F5", color_hist=_make_hist(2), crop_dhash="aaaaaaaaaaaaaaaa"),
        DummyDetection(0, 0, (0.70, 0.20, 0.18, 0.55), "Blazer", "outerwear", "blazer", "navy", "#1B2A4A", color_hist=_make_hist(28), crop_dhash="5555555555555555"),
    ]
    curr_dets = [
        DummyDetection(1, 500, (0.21, 0.20, 0.16, 0.50), "Shirt", "tops", "oxford shirt", "white", "#F5F5F5", color_hist=_make_hist(2), crop_dhash="aaaaaaaaaaaaaaaa"),
        DummyDetection(1, 500, (0.46, 0.20, 0.18, 0.55), "Blazer", "outerwear", "blazer", "navy", "#1B2A4A", color_hist=_make_hist(28), crop_dhash="5555555555555555"),
    ]
    const_est = estimate_pan_offset(None, None, prev_dets, curr_dets)
    assert const_est.method == "bbox_constellation"
    assert abs(const_est.dx - (-0.24)) < 0.02
    assert abs(const_est.dy) < 0.02


def test_pan_compensated_tracker_tracks_fast_horizontal_pan_without_fragmentation() -> None:
    """Garments panning -0.22/frame (0 raw IoU!) must stay on single continuous tracks."""
    tracker = GarmentTracker(max_age=6)
    base_items = [
        ("Shirt", "tops", "oxford shirt", "white", "#F4F4F4", _make_hist(1), "1111111111111111", 0.72),
        ("Blazer", "outerwear", "wool blazer", "navy", "#1B2A4A", _make_hist(26), "2222222222222222", 0.90),
    ]

    for step in range(4):
        shift = -0.22 * step
        frame_dets = []
        for idx, (cat, sec, stype, col, chex, hist, dh, start_x) in enumerate(base_items):
            x = start_x + shift
            # Confirm consecutive raw IoU is 0 for narrow shirt
            if step > 0 and idx == 0:
                prev_x = start_x + (-0.22 * (step - 1))
                assert bbox_iou((prev_x, 0.15, 0.15, 0.55), (x, 0.15, 0.15, 0.55)) == 0.0
            frame_dets.append(
                DummyDetection(
                    frame_index=step,
                    timestamp_ms=step * 700,
                    bbox=(x, 0.15, 0.15, 0.55),
                    category=cat,
                    section=sec,
                    specific_type=stype,
                    color=col,
                    color_hex=chex,
                    color_hist=hist,
                    crop_dhash=dh,
                )
            )
        tracker.update(frame_dets, frame_index=step, timestamp_ms=step * 700)

    tracks = tracker.get_tracks()
    assert len(tracks) == 2
    assert all(t.hits == 4 for t in tracks)


def test_tracker_never_merges_incompatible_sections_or_distinct_colors() -> None:
    tracker = GarmentTracker(max_age=5)
    # Frame 0: Sneaker at (0.3, 0.3, 0.2, 0.3) and White Shirt at (0.6, 0.2, 0.2, 0.5)
    f0 = [
        DummyDetection(0, 0, (0.30, 0.30, 0.20, 0.30), "Sneaker", "shoes", "leather sneaker", "black", "#151515", color_hist=_make_hist(5), crop_dhash="aaaaaaaaaaaaaaaa"),
        DummyDetection(0, 0, (0.60, 0.20, 0.20, 0.50), "Shirt", "tops", "cotton shirt", "white", "#F5F5F5", color_hist=_make_hist(1), crop_dhash="bbbbbbbbbbbbbbbb"),
    ]
    tracker.update(f0, frame_index=0, timestamp_ms=0)

    # Frame 1: Jacket appears in exact same bbox as sneaker; Striped Blue Shirt replaces White Shirt
    f1 = [
        DummyDetection(1, 500, (0.30, 0.30, 0.20, 0.30), "Jacket", "outerwear", "leather jacket", "black", "#151515", color_hist=_make_hist(5), crop_dhash="aaaaaaaaaaaaaaaa"),
        DummyDetection(1, 500, (0.60, 0.20, 0.20, 0.50), "Shirt", "tops", "striped shirt", "blue", "#2B5B9E", pattern="striped", color_hist=_make_hist(30), crop_dhash="cccccccccccccccc"),
    ]
    tracker.update(f1, frame_index=1, timestamp_ms=500)

    tracks = tracker.get_tracks()
    assert len(tracks) == 4


# ----------------------------------------------------------------------
# 2. WardrobeDeduplicator Tests
# ----------------------------------------------------------------------


def test_deduplicator_merges_camera_revisit_tracks_and_blocks_cooccurring_items() -> None:
    tracker = GarmentTracker(max_age=2)

    shirt_white = dict(category="Shirt", section="tops", specific_type="oxford shirt", color="white", color_hex="#F4F4F4", pattern="solid", color_hist=_make_hist(2), crop_dhash="0f0f0f0f0f0f0f0f")
    shirt_blue_striped = dict(category="Shirt", section="tops", specific_type="striped shirt", color="blue", color_hex="#2F62A4", pattern="striped", color_hist=_make_hist(25), crop_dhash="f0f0f0f0f0f0f0f0")
    blazer_navy = dict(category="Blazer", section="outerwear", specific_type="wool blazer", color="navy", color_hex="#1B2A4A", pattern="solid", color_hist=_make_hist(34), crop_dhash="123456789abcdef0")
    pants_navy = dict(category="Trouser", section="bottoms", specific_type="dress pants", color="navy", color_hex="#1B2A4A", pattern="solid", color_hist=_make_hist(34), crop_dhash="123456789abcdef0")

    # Frames 0-1: See white shirt & blue striped shirt together
    for f in (0, 1):
        tracker.update(
            [
                DummyDetection(f, f * 1000, (0.20, 0.15, 0.20, 0.55), **shirt_white),
                DummyDetection(f, f * 1000, (0.55, 0.15, 0.20, 0.55), **shirt_blue_striped),
            ],
            frame_index=f,
            timestamp_ms=f * 1000,
        )

    # Frames 2-5: Camera pans away to navy blazer + navy pants (white & blue shirts go stale > max_age=2)
    for f in (2, 3, 4, 5):
        tracker.update(
            [
                DummyDetection(f, f * 1000, (0.15, 0.12, 0.22, 0.60), **blazer_navy),
                DummyDetection(f, f * 1000, (0.55, 0.20, 0.20, 0.65), **pants_navy),
            ],
            frame_index=f,
            timestamp_ms=f * 1000,
        )

    # Frames 6-7: Camera pans BACK over white shirt & navy blazer -> spawns new Stage-1 tracks
    for f in (6, 7):
        tracker.update(
            [
                DummyDetection(f, f * 1000, (0.25, 0.15, 0.20, 0.55), **shirt_white),
                DummyDetection(f, f * 1000, (0.60, 0.12, 0.22, 0.60), **blazer_navy),
            ],
            frame_index=f,
            timestamp_ms=f * 1000,
        )

    assert len(tracker.get_tracks()) == 6  # 4 initial + 2 revisited

    dedup = WardrobeDeduplicator()
    result = dedup.deduplicate(tracker.get_tracks())
    # Must collapse back to the exact 4 unique garments!
    assert len(result.items) == 4
    assert result.tracks_before_reid == 6
    assert result.duplicates_merged == result.raw_detections - 4
    # Navy blazer and navy pants NEVER merged despite identical hex/hist because of section gate & co-occurrence
    sections = sorted(item.section for item in result.items)
    assert sections == ["bottoms", "outerwear", "tops", "tops"]


def test_deduplicator_never_merges_two_identical_looking_shirts_in_same_frame() -> None:
    tracker = GarmentTracker(max_age=4)
    identical_attrs = dict(
        category="T-shirt",
        section="tops",
        specific_type="crewneck tee",
        color="white",
        color_hex="#F5F5F5",
        pattern="solid",
        color_hist=_make_hist(0),
        crop_dhash="aaaaaaaaaaaaaaaa",
    )
    tracker.update(
        [
            DummyDetection(0, 0, (0.15, 0.20, 0.20, 0.50), **identical_attrs),
            DummyDetection(0, 0, (0.55, 0.20, 0.20, 0.50), **identical_attrs),
        ],
        frame_index=0,
        timestamp_ms=0,
    )
    res = WardrobeDeduplicator().deduplicate(tracker.get_tracks())
    assert len(res.items) == 2


def test_best_sighting_penalizes_edge_clipping_and_majority_votes_attributes() -> None:
    tracker = GarmentTracker(max_age=6)
    frames_seq = [
        # Frame 0: Edge-clipped at left border (x=0.0) with high area & high conf, noisy label
        (
            DummyExtractedFrame(0, 0, np.zeros((32, 32, 3), np.uint8), sharpness_score=0.95, motion_blur_score=0.0),
            [
                DummyDetection(
                    0, 0, (0.0, 0.15, 0.35, 0.65),
                    category="Top", section="tops", specific_type="t-shirt",
                    color="black", color_hex="#050505", pattern="solid", material="polyester", style="sport",
                    confidence=0.95,
                    crop_base64="data:image/jpeg;base64,CLIPPED",
                    cutout_base64="data:image/png;base64,CLIPPED_PNG",
                    color_hist=_make_hist(12), crop_dhash="1111111111111111",
                )
            ],
        ),
        # Frame 1: Well-centered unclipped sharp sighting — MUST win canonical crop/cutout
        (
            DummyExtractedFrame(1, 600, np.zeros((32, 32, 3), np.uint8), sharpness_score=0.92, motion_blur_score=0.02),
            [
                DummyDetection(
                    1, 600, (0.32, 0.14, 0.28, 0.60),
                    category="Shirt", section="tops", specific_type="oxford shirt",
                    color="navy", color_hex="#1B2A4A", pattern="striped", material="cotton", style="smart casual",
                    confidence=0.90,
                    crop_base64="data:image/jpeg;base64,BEST_CENTER",
                    cutout_base64="data:image/png;base64,BEST_CENTER_PNG",
                    color_hist=_make_hist(12), crop_dhash="1111111111111111",
                )
            ],
        ),
        # Frame 2: Unclipped, confirms majority attributes
        (
            DummyExtractedFrame(2, 1200, np.zeros((32, 32, 3), np.uint8), sharpness_score=0.80, motion_blur_score=0.08),
            [
                DummyDetection(
                    2, 1200, (0.28, 0.14, 0.26, 0.58),
                    category="Shirt", section="tops", specific_type="oxford shirt",
                    color="navy", color_hex="#1E3054", pattern="striped", material="cotton", style="smart casual",
                    confidence=0.88,
                    crop_base64="data:image/jpeg;base64,FRAME2",
                    cutout_base64="data:image/png;base64,FRAME2_PNG",
                    color_hist=_make_hist(12), crop_dhash="1111111111111111",
                )
            ],
        ),
    ]
    tracks = tracker.track_sequence(frames_seq)
    assert len(tracks) == 1

    # Verify explicit edge penalty math
    assert compute_edge_margin_unclipped((0.0, 0.15, 0.35, 0.65)) < 0.15
    assert compute_edge_margin_unclipped((0.32, 0.14, 0.28, 0.60)) == 1.0
    s_clipped = compute_sighting_score(tracks[0].sightings[0])
    s_center = compute_sighting_score(tracks[0].sightings[1])
    assert s_center > s_clipped * 4.0

    res = WardrobeDeduplicator().deduplicate(tracks)
    assert len(res.items) == 1
    item = res.items[0]
    assert item.crop_base64 == "data:image/jpeg;base64,BEST_CENTER"
    assert item.cutout_base64 == "data:image/png;base64,BEST_CENTER_PNG"
    assert item.best_frame_index == 1
    assert item.category == "Shirt"
    assert item.specific_type == "oxford shirt"
    assert item.color == "navy"
    assert delta_e_cie76(item.color_hex, "#1B2A4A") < 6.0
    assert item.pattern == "striped"
    assert item.material == "cotton"
    assert item.style == "smart casual"
    assert item.frames_detected == 3
    assert item.first_seen_ms == 0
    assert item.last_seen_ms == 1200


# ----------------------------------------------------------------------
# 3. Pipeline, FastAPI App & CLI Tests
# ----------------------------------------------------------------------


def _build_mock_pipeline(mode: str = "local", max_keyframes: int = 24, **_kwargs: Any) -> WardrobeVideoPipeline:
    frame_img = np.full((64, 64, 3), 210, dtype=np.uint8)
    kf0 = DummyExtractedFrame(0, 0, frame_img, jpeg_base64=_make_jpeg_data_url(), sharpness_score=0.9, quality_score=0.9)
    kf1 = DummyExtractedFrame(1, 800, frame_img, jpeg_base64=_make_jpeg_data_url(), sharpness_score=0.85, quality_score=0.85)

    @dataclass
    class _KFResult:
        keyframes: list[Any]
        all_frames_count: int = 4
        scene_segments: list[Any] = field(default_factory=lambda: [object(), object()])
        dropped_blurred_count: int = 1
        duration_ms: int = 1600

    class _FakeDetector:
        def detect_frames(self, keyframes: Sequence[Any], **_kw: Any) -> list[list[DummyDetection]]:
            out = []
            for kf in keyframes:
                out.append(
                    [
                        DummyDetection(
                            frame_index=kf.frame_index,
                            timestamp_ms=kf.timestamp_ms,
                            bbox=(0.25, 0.15, 0.30, 0.55),
                            category="Coat",
                            section="outerwear",
                            specific_type="wool overcoat",
                            color="beige",
                            color_hex="#D6C5A9",
                            pattern="solid",
                            material="wool",
                            style="smart casual",
                            confidence=0.91,
                            color_hist=_make_hist(8),
                            crop_dhash="0123456789abcdef",
                            detection_source="vlm_nemotron" if mode in {"hybrid", "vlm"} else "local_cv",
                        )
                    ]
                )
            return out

    return WardrobeVideoPipeline(
        mode=mode,
        max_keyframes=max_keyframes,
        video_keyframe_selector=lambda _path, max_keyframes=24: _KFResult([kf0, kf1]),
        base64_keyframe_selector=lambda frames, timestamps_ms=None, max_keyframes=24: _KFResult([kf0, kf1], all_frames_count=len(frames)),
        detector_factory=lambda **_kw: _FakeDetector(),
    )


def test_pipeline_digitizes_video_and_frames_end_to_end(tmp_path: Path) -> None:
    vid = tmp_path / "closet.mp4"
    vid.write_bytes(b"fake-video")

    pipe = _build_mock_pipeline(mode="local")
    res = pipe.digitize_video(vid)
    payload = res.to_api_dict()

    assert payload["success"] is True
    assert len(payload["items"]) == 1
    item = payload["items"][0]
    assert isinstance(item["trackId"], int)
    assert item["trackId"] == 1
    assert item["section"] == "outerwear"
    assert item["specificType"] == "wool overcoat"
    assert item["cropDataUrl"].startswith("data:image/jpeg;base64,")
    assert item["framesDetected"] == 2
    assert payload["stats"]["framesSampled"] == 4
    assert payload["stats"]["keyframesAnalyzed"] == 2
    assert payload["stats"]["rawDetections"] == 2
    assert payload["stats"]["duplicatesMerged"] == 1
    assert payload["stats"]["uniqueItems"] == 1
    assert payload["stats"]["mode"] == "local"


def test_fastapi_endpoints_digitize_and_backward_compatible_routes(tmp_path: Path) -> None:
    test_app = create_app(pipeline_factory=_build_mock_pipeline)
    client = TestClient(test_app)

    # 1. /health
    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "ok"
    assert "/digitize-video" in h_json["endpoints"]
    assert "/digitize-frames" in h_json["endpoints"]

    # 2. /digitize-frames
    sample_b64 = _make_jpeg_data_url()
    bad_ts = client.post(
        "/digitize-frames",
        json={"frames": [sample_b64], "timestampsMs": [0, 500]},
    )
    assert bad_ts.status_code == 400

    ok_frames = client.post(
        "/digitize-frames",
        json={"frames": [sample_b64, sample_b64], "timestampsMs": [0, 800], "mode": "local"},
    )
    assert ok_frames.status_code == 200
    f_json = ok_frames.json()
    assert f_json["success"] is True
    assert f_json["stats"]["uniqueItems"] == 1
    assert f_json["items"][0]["specificType"] == "wool overcoat"

    # 3. /digitize-video JSON & Multipart
    missing_vid = client.post("/digitize-video", json={"videoPath": str(tmp_path / "missing.mp4")})
    assert missing_vid.status_code == 404

    vid = tmp_path / "sample.mov"
    vid.write_bytes(b"fake-mov-data")
    ok_json_vid = client.post("/digitize-video", json={"videoPath": str(vid), "mode": "hybrid"})
    assert ok_json_vid.status_code == 200
    assert ok_json_vid.json()["stats"]["mode"] == "hybrid"

    ok_multipart = client.post(
        "/digitize-video",
        files={"video": ("closet.mp4", b"fake-mp4-bytes", "video/mp4")},
        data={"mode": "local", "maxKeyframes": "12"},
    )
    assert ok_multipart.status_code == 200
    assert ok_multipart.json()["items"][0]["trackId"] == 1

    # 4. Backward-compatible /keyframe, /segment, /lighting, /process
    sharp_img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.putText(sharp_img, "SHIRT", (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    _, buf1 = cv2.imencode(".jpg", sharp_img)
    sharp_b64 = "data:image/jpeg;base64," + base64.b64encode(buf1.tobytes()).decode("ascii")
    blur_b64 = _make_jpeg_data_url()

    kf_resp = client.post("/keyframe", json={"frames": [blur_b64, sharp_b64]})
    assert kf_resp.status_code == 200
    assert kf_resp.json()["bestFrameIndex"] == 1

    class _FakeSegmenter:
        @staticmethod
        def segment_full_image(image_data: str, add_white_background: bool = True) -> dict[str, Any]:
            return {
                "success": True,
                "image": "data:image/png;base64,SEG",
                "cutout": "data:image/png;base64,SEG",
                "confidence": 0.88,
                "transparent": not add_white_background,
                "dimensions": {"width": 64, "height": 64},
            }

        @staticmethod
        def normalize_lighting_from_base64(image_base64: str, **_kw: Any) -> dict[str, Any]:
            return {
                "normalizedImage": "data:image/jpeg;base64,LIT",
                "originalAnalysis": {"brightness": 0.52},
                "appliedCorrections": {"brightness": 0.03},
            }

    class _FakeDetectorMod:
        class GarmentDetector:
            def __init__(self, **_kw: Any) -> None:
                pass

            def detect_frame(self, *_args: Any, **_kw: Any) -> list[DummyDetection]:
                return [
                    DummyDetection(
                        0, 0, (0.2, 0.2, 0.5, 0.6),
                        "Shirt", "tops", "shirt", "blue", "#3168A6",
                    )
                ]

    def _mock_sibling(name: str) -> Any:
        if name == "segmenter":
            return _FakeSegmenter
        if name == "garment_detector":
            return _FakeDetectorMod
        raise ImportError(name)

    with patch("app.load_sibling_module", side_effect=_mock_sibling):
        seg_resp = client.post("/segment", json={"image": sharp_b64, "use_advanced": True})
        assert seg_resp.status_code == 200
        assert seg_resp.json()["itemCount"] == 1
        assert seg_resp.json()["items"][0]["category"] == "Shirt"

        light_resp = client.post("/lighting", json={"image": sharp_b64})
        assert light_resp.status_code == 200
        assert light_resp.json()["normalizedImage"] == "data:image/jpeg;base64,LIT"

        proc_resp = client.post("/process", json={"frames": [blur_b64, sharp_b64]})
        assert proc_resp.status_code == 200
        proc_json = proc_resp.json()
        assert proc_json["bestFrameIndex"] == 1
        assert "lighting_normalization" in proc_json["processingSteps"]
        assert len(proc_json["detectedItems"]) == 1


def test_cli_outputs_structured_json_and_handles_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing_code = cli.main([str(tmp_path / "does_not_exist.mp4")])
    assert missing_code == 2
    _ = capsys.readouterr()

    vid = tmp_path / "wardrobe.mp4"
    vid.write_bytes(b"dummy")
    out_json = tmp_path / "result.json"

    exit_code = cli.main(
        [str(vid), "--mode", "local", "--max-keyframes", "12", "--pretty", "-o", str(out_json)],
        pipeline_factory=_build_mock_pipeline,
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    parsed_stdout = json.loads(captured.out)
    parsed_file = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_stdout == parsed_file
    assert parsed_stdout["success"] is True
    assert parsed_stdout["stats"]["uniqueItems"] == 1
    assert parsed_stdout["items"][0]["specificType"] == "wool overcoat"
