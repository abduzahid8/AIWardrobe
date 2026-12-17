"""Unit and real-video tests for AliceVision video ingestion, quality, and keyframe engine."""

from __future__ import annotations

import base64
import dataclasses
import shutil
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from keyframe_extractor import (  # noqa: E402
    PanAwareKeyframeExtractor,
    select_keyframes_from_base64,
    select_optimal_keyframes,
    select_optimal_keyframes_with_stats,
)
from models import ExtractedFrame, FrameGarmentDetection  # noqa: E402
from quality_assessor import (  # noqa: E402
    QualityAssessor,
    compute_dhash,
    compute_spatial_hsv_hist,
    hamming_distance,
    spatial_hist_cosine_similarity,
)
from video_ingestor import (  # noqa: E402
    compute_adaptive_fps,
    decode_base64_to_rgb,
    encode_rgb_to_jpeg_base64,
    ingest_base64_frames,
    ingest_video,
    probe_video,
    resize_frame_max_side,
)

CLOSET_MOV = REPO_ROOT / "assets" / "videos" / "closet.mov"
NUX_MP4 = REPO_ROOT / "assets" / "videos" / "nux_men_o.mp4"


def _make_garment_card(
    bg: tuple[int, int, int] = (232, 228, 224),
    primary: tuple[int, int, int] = (35, 75, 155),
    secondary: tuple[int, int, int] = (175, 55, 65),
    label: str = "LOOK",
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """Create a synthetic high-detail RGB frame simulating hanging garments."""
    img = np.full((height, width, 3), bg, dtype=np.uint8)
    # Closet rod
    cv2.line(img, (0, 32), (width, 32), (110, 95, 80), 6)
    # Left garment with crisp stripes
    cv2.rectangle(img, (70, 50), (width // 2 - 30, height - 45), primary, -1)
    for x in range(82, width // 2 - 40, 14):
        cv2.line(img, (x, 60), (x, height - 55), (240, 240, 245), 2)
    # Right garment with crisp collar/pocket details
    cv2.rectangle(img, (width // 2 + 25, 65), (width - 65, height - 35), secondary, -1)
    cv2.rectangle(img, (width // 2 + 65, 140), (width // 2 + 135, 210), (245, 245, 245), 3)
    cv2.putText(
        img,
        label,
        (width // 2 + 40, height - 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (248, 248, 248),
        3,
    )
    return img


def _apply_horizontal_motion_blur(image_rgb: np.ndarray, kernel_size: int = 21) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / float(kernel_size)
    return cv2.filter2D(image_rgb, -1, kernel)


def _make_wide_closet_panorama(num_garments: int = 12, panel_w: int = 320, height: int = 480) -> np.ndarray:
    """Build a wide horizontal RGB closet panorama with distinct colored/patterned garments."""
    rng = np.random.default_rng(42)
    width = num_garments * panel_w
    pano = np.full((height, width, 3), (225, 220, 215), dtype=np.uint8)
    cv2.line(pano, (0, 36), (width, 36), (95, 80, 70), 8)

    palette = [
        (30, 60, 140),
        (170, 45, 55),
        (45, 130, 85),
        (215, 175, 60),
        (110, 65, 145),
        (35, 35, 42),
        (240, 238, 232),
        (145, 90, 50),
        (40, 140, 155),
        (195, 95, 130),
        (85, 105, 55),
        (65, 95, 175),
    ]
    for i in range(num_garments):
        x0 = i * panel_w + 30
        x1 = (i + 1) * panel_w - 30
        color = palette[i % len(palette)]
        # Hanger triangle
        cx = (x0 + x1) // 2
        cv2.line(pano, (cx, 36), (cx - 45, 72), (160, 145, 125), 4)
        cv2.line(pano, (cx, 36), (cx + 45, 72), (160, 145, 125), 4)
        # Garment silhouette
        top_y = 72
        bot_y = height - 40 - int(rng.integers(0, 60))
        cv2.rectangle(pano, (x0, top_y), (x1, bot_y), color, -1)
        # Crisp distinct pattern / pocket / tag per garment so dHash & spatial HSV differ strongly
        contrast = (245, 245, 245) if sum(color) < 420 else (30, 30, 35)
        if i % 3 == 0:
            for y in range(top_y + 20, bot_y - 20, 22):
                cv2.line(pano, (x0 + 10, y), (x1 - 10, y), contrast, 3)
        elif i % 3 == 1:
            for x in range(x0 + 20, x1 - 20, 24):
                cv2.line(pano, (x, top_y + 15), (x, bot_y - 15), contrast, 3)
        else:
            cv2.circle(pano, (cx, (top_y + bot_y) // 2), 36, contrast, 4)
        cv2.putText(
            pano,
            f"G{i+1}",
            (x0 + 25, top_y + 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            contrast,
            3,
        )
    return pano


# ---------------------------------------------------------------------------
# 1. Frozen Contract Tests
# ---------------------------------------------------------------------------


def test_frozen_dataclasses_exact_fields() -> None:
    ef_fields = [f.name for f in dataclasses.fields(ExtractedFrame)]
    assert ef_fields == [
        "frame_index",
        "timestamp_ms",
        "image_rgb",
        "jpeg_base64",
        "sharpness_score",
        "motion_blur_score",
        "brightness_score",
        "quality_score",
        "dhash",
        "scene_group_id",
    ]
    assert dataclasses.fields(ExtractedFrame)[-1].default == 0

    fg_fields = [f.name for f in dataclasses.fields(FrameGarmentDetection)]
    assert fg_fields == [
        "frame_index",
        "timestamp_ms",
        "bbox",
        "category",
        "section",
        "specific_type",
        "color",
        "color_hex",
        "pattern",
        "material",
        "style",
        "description",
        "confidence",
        "crop_rgb",
        "crop_base64",
        "cutout_base64",
        "color_hist",
        "crop_dhash",
        "detection_source",
    ]

    det = FrameGarmentDetection(
        frame_index=1,
        timestamp_ms=333,
        bbox=(0.1, 0.2, 0.3, 0.5),
        category="shirt",
        section="tops",
        specific_type="oxford_shirt",
        color="navy",
        color_hex="#1B2A4A",
        pattern="striped",
        material="cotton",
        style="smart casual",
        description="Navy striped cotton oxford shirt",
        confidence=0.92,
        crop_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        crop_base64="data:image/jpeg;base64,/9j/4AAQ",
        cutout_base64="data:image/png;base64,iVBORw0KGgo=",
        color_hist=[0.5, 0.5],
        crop_dhash="0123456789abcdef",
        detection_source="nvidia_vlm",
    )
    assert det.section == "tops"
    assert det.bbox == (0.1, 0.2, 0.3, 0.5)


# ---------------------------------------------------------------------------
# 2. Video Ingestion Tests
# ---------------------------------------------------------------------------


def test_compute_adaptive_fps_scaling_and_cap() -> None:
    assert compute_adaptive_fps(4.0) == pytest.approx(3.0)
    assert compute_adaptive_fps(15.0) == pytest.approx(3.0)
    mid_fps = compute_adaptive_fps(60.0)
    assert 1.5 < mid_fps < 3.0
    assert 60.0 * mid_fps <= 180.0
    assert compute_adaptive_fps(120.0) == pytest.approx(1.5)
    long_fps = compute_adaptive_fps(240.0, max_raw_frames=180)
    assert 240.0 * long_fps <= 180.01


def test_ingest_real_closet_mov_and_nux_mp4() -> None:
    assert CLOSET_MOV.is_file(), f"Missing {CLOSET_MOV}"
    assert NUX_MP4.is_file(), f"Missing {NUX_MP4}"

    info_mov = probe_video(CLOSET_MOV)
    assert info_mov.width == 250 and info_mov.height == 250
    assert info_mov.duration_ms >= 3500

    mov_frames = ingest_video(CLOSET_MOV)
    assert 6 <= len(mov_frames) <= 180
    for f in mov_frames:
        assert f.image_rgb.dtype == np.uint8
        assert f.image_rgb.shape == (250, 250, 3)  # never upscaled
        assert f.jpeg_base64 and not f.jpeg_base64.startswith("data:")
        decoded = decode_base64_to_rgb(f.jpeg_base64)
        assert decoded.shape == (250, 250, 3)

    mp4_frames = ingest_video(NUX_MP4)
    assert 10 <= len(mp4_frames) <= 180
    assert [f.timestamp_ms for f in mp4_frames] == sorted(f.timestamp_ms for f in mp4_frames)
    for f in mp4_frames:
        assert max(f.image_rgb.shape[:2]) <= 1280


def test_ingest_resizes_1080p_and_supports_cv2_fallback_and_webm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mp4_path = tmp_path / "hd_walkthrough.mp4"
    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (1920, 1080),
    )
    assert writer.isOpened()
    base = _make_garment_card(width=1920, height=1080, label="HD")
    for idx in range(25):
        frame = np.roll(base, shift=idx * 20, axis=1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    # Primary ffmpeg decode resizes 1920x1080 -> 1280x720
    frames_ffmpeg = ingest_video(mp4_path, max_side=1280)
    assert len(frames_ffmpeg) >= 4
    for f in frames_ffmpeg:
        assert f.image_rgb.shape[:2] == (720, 1280)

    # Forced cv2 fallback when ffmpeg/ffprobe missing
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    info_cv2 = probe_video(mp4_path)
    assert info_cv2.width == 1920 and info_cv2.height == 1080
    frames_cv2 = ingest_video(mp4_path, max_side=1280)
    assert len(frames_cv2) >= 4
    for f in frames_cv2:
        assert max(f.image_rgb.shape[:2]) == 1280


def test_ingest_webm_if_ffmpeg_available(tmp_path: Path) -> None:
    webm_path = tmp_path / "sample.webm"
    # Encode a short webm from closet.mov using ffmpeg if libvpx/libvpx-vp9 is available
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed")
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(CLOSET_MOV),
            "-t",
            "2",
            "-c:v",
            "libvpx",
            str(webm_path),
        ],
        capture_output=True,
    )
    if res.returncode != 0 or not webm_path.is_file():
        pytest.skip("ffmpeg libvpx encoder unavailable in environment")

    frames = ingest_video(webm_path)
    assert len(frames) >= 3
    assert frames[0].image_rgb.shape[2] == 3


def test_ingest_base64_frames_and_validation() -> None:
    img_a = _make_garment_card(width=1600, height=1200, label="A")
    img_b = _make_garment_card(primary=(180, 60, 40), width=800, height=600, label="B")
    b64_a = "data:image/jpeg;base64," + encode_rgb_to_jpeg_base64(img_a)
    b64_b = encode_rgb_to_jpeg_base64(img_b)

    frames = ingest_base64_frames([b64_a, b64_b], timestamps_ms=[100, 900], max_side=1280)
    assert len(frames) == 2
    assert frames[0].timestamp_ms == 100
    assert frames[1].timestamp_ms == 900
    assert max(frames[0].image_rgb.shape[:2]) == 1280
    assert frames[1].image_rgb.shape[:2] == (600, 800)

    # Subsampling when exceeding max_raw_frames
    many = [b64_b] * 12
    sub = ingest_base64_frames(many, max_raw_frames=5)
    assert len(sub) == 5

    with pytest.raises(ValueError):
        ingest_base64_frames([b64_a, b64_b], timestamps_ms=[100])
    with pytest.raises(ValueError):
        ingest_base64_frames(["not_valid_image_bytes!!!"])


# ---------------------------------------------------------------------------
# 3. Quality Assessment Tests
# ---------------------------------------------------------------------------


def test_quality_assessor_sharpness_blur_stripes_exposure_and_spatial_hsv() -> None:
    assessor = QualityAssessor()
    sharp = _make_garment_card()
    h_blur = _apply_horizontal_motion_blur(sharp, kernel_size=19)
    g_blur = cv2.GaussianBlur(sharp, (15, 15), 4.0)
    dark = (sharp * 0.12).astype(np.uint8)
    blank = np.zeros_like(sharp)

    # Crisp vertically striped garment (must NOT trigger false motion-blur!)
    stripes = np.full((480, 640, 3), 240, dtype=np.uint8)
    for x in range(120, 520, 12):
        cv2.rectangle(stripes, (x, 60), (x + 5, 420), (30, 60, 120), -1)

    m_sharp = assessor.score_image(sharp)
    m_hblur = assessor.score_image(h_blur)
    m_gblur = assessor.score_image(g_blur)
    m_dark = assessor.score_image(dark)
    m_blank = assessor.score_image(blank)
    m_stripes = assessor.score_image(stripes)

    assert m_sharp.sharpness_score > m_hblur.sharpness_score + 0.20
    assert m_sharp.sharpness_score > m_gblur.sharpness_score + 0.30
    assert m_sharp.laplacian_var > m_gblur.laplacian_var * 3.0
    assert m_sharp.tenengrad_score > m_gblur.tenengrad_score * 2.0

    assert m_hblur.motion_blur_score > 0.45
    assert m_hblur.directional_anisotropy > 0.25
    assert m_gblur.motion_blur_score > 0.55
    assert m_sharp.motion_blur_score < 0.20
    assert m_stripes.motion_blur_score < 0.20

    assert m_sharp.brightness_score > m_dark.brightness_score + 0.40
    assert m_blank.quality_score == pytest.approx(0.0, abs=1e-4)
    assert m_sharp.quality_score > m_hblur.quality_score + 0.20

    # 64-bit dHash
    assert len(m_sharp.dhash) == 16
    assert hamming_distance(m_sharp.dhash, compute_dhash(sharp)) == 0

    # Spatial zone HSV detects left-vs-right color swap even when global colors match
    left_blue_right_red = np.zeros((240, 360, 3), dtype=np.uint8)
    left_blue_right_red[:, :180] = (30, 70, 210)
    left_blue_right_red[:, 180:] = (210, 45, 50)
    swapped = np.hstack([left_blue_right_red[:, 180:], left_blue_right_red[:, :180]])
    h1 = compute_spatial_hsv_hist(left_blue_right_red)
    h2 = compute_spatial_hsv_hist(swapped)
    assert np.isclose(np.linalg.norm(h1), 1.0, atol=1e-4)
    assert spatial_hist_cosine_similarity(h1, h1) == pytest.approx(1.0)
    assert spatial_hist_cosine_similarity(h1, h2) < 0.55


# ---------------------------------------------------------------------------
# 4. Pan-Aware Keyframe Extraction Tests
# ---------------------------------------------------------------------------


def test_pan_aware_selection_drops_whip_blur_and_covers_all_sections() -> None:
    # Simulate 4-section pause-and-whip closet walkthrough:
    # For each of 4 sections: 4 crisp pause frames + 2 severely whip-blurred transition frames
    pano = _make_wide_closet_panorama(num_garments=8, panel_w=320, height=480)
    view_w = 640
    frames: List[ExtractedFrame] = []
    whip_indices = set()
    idx = 0
    for sec in range(4):
        x_start = sec * 640
        # Stationary crisp pause (with tiny hand tremor)
        for k in range(4):
            dx = (k % 2) * 4
            crop = pano[:, x_start + dx : x_start + dx + view_w].copy()
            frames.append(
                ExtractedFrame(
                    frame_index=idx,
                    timestamp_ms=idx * 400,
                    image_rgb=crop,
                    jpeg_base64=encode_rgb_to_jpeg_base64(crop),
                )
            )
            idx += 1
        # Fast whip-pan between sections (except after last section)
        if sec < 3:
            for w in range(2):
                mid_x = x_start + (w + 1) * 210
                blurred = _apply_horizontal_motion_blur(
                    pano[:, mid_x : mid_x + view_w].copy(), kernel_size=23
                )
                frames.append(
                    ExtractedFrame(
                        frame_index=idx,
                        timestamp_ms=idx * 400,
                        image_rgb=blurred,
                        jpeg_base64=encode_rgb_to_jpeg_base64(blurred),
                    )
                )
                whip_indices.add(idx)
                idx += 1

    res = select_optimal_keyframes_with_stats(frames, max_keyframes=12)
    selected_ids = {f.frame_index for f in res.keyframes}

    # Whip-blur frames dropped; all 4 closet sections represented
    assert res.dropped_blurred_count >= 5
    assert selected_ids.isdisjoint(whip_indices)
    assert len(res.keyframes) == 4
    assert [f.scene_group_id for f in res.keyframes] == [0, 1, 2, 3]
    for kf in res.keyframes:
        assert kf.motion_blur_score < 0.30
        assert kf.sharpness_score > 0.65


def test_continuous_pan_supports_max_keyframes_36_plus_and_timeline_bucketing() -> None:
    # Wide 18-garment closet pan sampled across 48 overlapping positions
    pano = _make_wide_closet_panorama(num_garments=18, panel_w=260, height=420)
    view_w = 480
    max_x = pano.shape[1] - view_w
    xs = np.linspace(0, max_x, num=48, dtype=int)

    raw_frames = [
        ExtractedFrame(
            frame_index=i,
            timestamp_ms=i * 350,
            image_rgb=pano[:, x : x + view_w].copy(),
        )
        for i, x in enumerate(xs)
    ]

    # High budget (36) yields > 20 keyframes without artificial 16-frame ceiling
    kf_36 = select_optimal_keyframes(
        raw_frames,
        max_keyframes=36,
        pan_shift_threshold=0.22,
        dhash_threshold=8,
    )
    assert 20 <= len(kf_36) <= 36
    assert [f.timestamp_ms for f in kf_36] == sorted(f.timestamp_ms for f in kf_36)

    # Tighter budget (6) spreads selection across start, middle, and end of closet
    kf_6 = select_optimal_keyframes(raw_frames, max_keyframes=6)
    assert len(kf_6) == 6
    assert kf_6[0].timestamp_ms <= 2000
    assert kf_6[-1].timestamp_ms >= raw_frames[-1].timestamp_ms - 3000


def test_all_blurred_frames_fallback_never_returns_empty() -> None:
    base = _make_garment_card()
    blurred_frames = [
        ExtractedFrame(
            frame_index=i,
            timestamp_ms=i * 500,
            image_rgb=_apply_horizontal_motion_blur(np.roll(base, i * 40, axis=1), kernel_size=21),
        )
        for i in range(5)
    ]
    selected = select_optimal_keyframes(blurred_frames, max_keyframes=3)
    assert len(selected) >= 1


def test_select_keyframes_from_base64_and_real_videos() -> None:
    # Real videos
    closet_kfs = select_optimal_keyframes(CLOSET_MOV, max_keyframes=18)
    assert len(closet_kfs) >= 2
    assert all(kf.quality_score >= 0.70 for kf in closet_kfs)
    assert all(kf.frame_index > 0 for kf in closet_kfs)  # skips near-black frame 0

    nux_res = select_optimal_keyframes_with_stats(NUX_MP4, max_keyframes=18)
    assert nux_res.dropped_blurred_count >= 2
    assert len(nux_res.keyframes) >= 6
    assert all(kf.motion_blur_score < 0.45 for kf in nux_res.keyframes)
    assert all(kf.brightness_score > 0.15 for kf in nux_res.keyframes)

    # Base64 pathway with blurred frame + duplicate + distinct sharp views
    pano = _make_wide_closet_panorama(num_garments=6, panel_w=300, height=400)
    f0 = pano[:, 0:480]
    f1 = f0.copy()  # static duplicate
    f2 = _apply_horizontal_motion_blur(pano[:, 320:800], kernel_size=21)  # whip blur
    f3 = pano[:, 600:1080]
    f4 = pano[:, 1200:1680]
    b64_list = [
        "data:image/jpeg;base64," + encode_rgb_to_jpeg_base64(img)
        for img in (f0, f1, f2, f3, f4)
    ]
    kfs = select_keyframes_from_base64(b64_list, timestamps_ms=[0, 300, 600, 1000, 1800], max_keyframes=8)
    selected_indices = [kf.frame_index for kf in kfs]
    assert 2 not in selected_indices  # blurred frame dropped
    assert len(selected_indices) == 3
    assert 3 in selected_indices and 4 in selected_indices
