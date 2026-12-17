"""
Comprehensive test suite for attribute_extractor.py, segmenter.py, and garment_detector.py.
Runs standalone before or after merge with models.py.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import attribute_extractor as ae
import garment_detector as gd
import segmenter as seg


def _make_solid_garment_rgba(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (0, 255, 0),
    size: tuple[int, int] = (140, 120),
) -> np.ndarray:
    """Create an RGBA image with a central garment silhouette and alpha=0 background."""
    h, w = size
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = bg_rgb
    rgba[:, :, 3] = 0
    # T-shirt / garment polygon in center
    pts = np.array([
        [int(w * 0.28), int(h * 0.14)],
        [int(w * 0.72), int(h * 0.14)],
        [int(w * 0.88), int(h * 0.34)],
        [int(w * 0.76), int(h * 0.42)],
        [int(w * 0.74), int(h * 0.88)],
        [int(w * 0.26), int(h * 0.88)],
        [int(w * 0.24), int(h * 0.42)],
        [int(w * 0.12), int(h * 0.34)],
    ], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    rgba[mask > 0, :3] = fg_rgb
    rgba[mask > 0, 3] = 255
    return rgba


def _make_closet_rack_scene(
    garment_specs: list[dict],
    size: tuple[int, int] = (320, 480),
    wall_rgb: tuple[int, int, int] = (232, 230, 224),
    touching_sleeves: bool = False,
) -> np.ndarray:
    """Render a synthetic closet rack RGB scene with side-by-side hanging garments and a top rod."""
    h, w = size
    img = np.full((h, w, 3), wall_rgb, dtype=np.uint8)
    # Subtle wall shading gradient
    grad = np.linspace(-6, 6, h, dtype=np.float32)[:, None, None]
    img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)

    # Top closet hanging rod
    rod_y = int(h * 0.10)
    cv2.rectangle(img, (0, rod_y - 3), (w, rod_y + 3), (120, 115, 110), -1)

    n = len(garment_specs)
    slot_w = w / (n + 0.4)
    start_x = slot_w * 0.2

    for i, spec in enumerate(garment_specs):
        cx = int(round(start_x + (i + 0.5) * slot_w))
        gw = int(round(slot_w * (1.02 if touching_sleeves else 0.72)))
        top_y = int(round(h * spec.get("top_frac", 0.14)))
        bot_y = int(round(h * spec.get("bot_frac", 0.78)))
        x1 = max(4, cx - gw // 2)
        x2 = min(w - 4, cx + gw // 2)
        color = spec["rgb"]

        # Hanger triangle hook
        cv2.line(img, (cx, rod_y + 2), (cx - gw // 4, top_y), (140, 120, 95), 2)
        cv2.line(img, (cx, rod_y + 2), (cx + gw // 4, top_y), (140, 120, 95), 2)

        # Garment body
        cv2.rectangle(img, (x1, top_y), (x2, bot_y), color, -1)

        if spec.get("pattern") == "striped":
            alt = spec.get("alt_rgb", (245, 245, 245))
            for sy in range(top_y + 6, bot_y - 4, 12):
                cv2.rectangle(img, (x1 + 2, sy), (x2 - 2, min(bot_y, sy + 5)), alt, -1)
        elif spec.get("pattern") == "printed":
            rng = np.random.default_rng(100 + i)
            for _ in range(18):
                px = int(rng.integers(x1 + 8, max(x1 + 9, x2 - 8)))
                py = int(rng.integers(top_y + 8, max(top_y + 9, bot_y - 8)))
                cv2.circle(img, (px, py), 5, spec.get("alt_rgb", (250, 220, 60)), -1)

    return img


# ---------------------------------------------------------------------------
# 1. Attribute Extractor Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rgb,expected_color",
    [
        ((15, 15, 18), "black"),
        ((248, 248, 248), "white"),
        ((128, 130, 132), "grey"),
        ((212, 194, 165), "beige"),
        ((248, 242, 215), "cream"),
        ((120, 72, 42), "brown"),
        ((195, 28, 36), "red"),
        ((236, 150, 175), "pink"),
        ((235, 115, 32), "orange"),
        ((235, 200, 40), "yellow"),
        ((42, 125, 58), "green"),
        ((15, 135, 135), "teal"),
        ((40, 105, 220), "blue"),
        ((22, 34, 88), "navy"),
        ((128, 45, 165), "purple"),
    ],
)
def test_canonical_color_classification_ignores_alpha_zero_background(rgb, expected_color):
    # Put glaring magenta/lime background in alpha=0 pixels to prove alpha=0 is ignored!
    bg = (0, 255, 0) if expected_color != "green" else (255, 0, 255)
    rgba = _make_solid_garment_rgba(fg_rgb=rgb, bg_rgb=bg)
    attrs = ae.extract_attributes(rgba[:, :, :3], cutout_rgba=rgba)

    assert attrs.color == expected_color
    assert attrs.color in ae.CANONICAL_COLORS
    assert len(attrs.color_hex) == 7 and attrs.color_hex.startswith("#")
    assert len(attrs.color_hist) == 48
    assert pytest.approx(float(np.linalg.norm(attrs.color_hist)), abs=1e-3) == 1.0
    assert len(attrs.crop_dhash) == 16


def test_rgb_vs_bgr_channel_order_never_swapped():
    red_rgba = _make_solid_garment_rgba((210, 20, 25), bg_rgb=(255, 255, 255))
    blue_rgba = _make_solid_garment_rgba((25, 45, 215), bg_rgb=(255, 255, 255))

    red_attrs = ae.extract_attributes(red_rgba[:, :, :3], cutout_rgba=red_rgba)
    blue_attrs = ae.extract_attributes(blue_rgba[:, :, :3], cutout_rgba=blue_rgba)

    assert red_attrs.color == "red"
    assert blue_attrs.color == "blue"
    rr, rg, rb = ae.hex_to_rgb(red_attrs.color_hex)
    br, bg, bb = ae.hex_to_rgb(blue_attrs.color_hex)
    assert rr > rb + 100
    assert bb > br + 100


def test_multicolor_and_pattern_classification():
    # 1. Striped (horizontal navy & white stripes on green alpha=0 background)
    striped = _make_solid_garment_rgba((25, 40, 95), bg_rgb=(0, 255, 0), size=(160, 140))
    fg = striped[:, :, 3] > 0
    for y in range(0, 160, 16):
        band = np.zeros_like(fg)
        band[y : y + 8, :] = True
        striped[fg & band, :3] = (242, 244, 248)
    pat_striped, _ = ae.detect_pattern(striped[:, :, :3], mask=fg)
    assert pat_striped == "striped"
    col_striped, _, _ = ae.extract_dominant_colors(striped[:, :, :3], mask=fg)
    assert col_striped == "multicolor"

    # 2. Checkered (2-color grid)
    checkered = _make_solid_garment_rgba((240, 240, 240), bg_rgb=(0, 255, 0), size=(160, 140))
    fg_c = checkered[:, :, 3] > 0
    yy, xx = np.mgrid[:160, :140]
    squares = ((yy // 14) + (xx // 14)) % 2 == 0
    checkered[fg_c & squares, :3] = (25, 25, 30)
    pat_check, _ = ae.detect_pattern(checkered[:, :, :3], mask=fg_c)
    assert pat_check == "checkered"

    # 3. Plaid (3-color intersecting tartan)
    plaid = _make_solid_garment_rgba((165, 32, 36), bg_rgb=(0, 255, 0), size=(160, 140))
    fg_p = plaid[:, :, 3] > 0
    h_band = (yy % 24) < 6
    v_band = (xx % 24) < 6
    plaid[fg_p & h_band, :3] = (22, 34, 78)
    plaid[fg_p & v_band, :3] = (230, 195, 65)
    pat_plaid, _ = ae.detect_pattern(plaid[:, :, :3], mask=fg_p)
    assert pat_plaid in ("plaid", "checkered")

    # 4. Printed (scattered colorful polka/floral circles)
    printed = _make_solid_garment_rgba((35, 55, 110), bg_rgb=(0, 255, 0), size=(160, 140))
    fg_pr = printed[:, :, 3] > 0
    rng = np.random.default_rng(7)
    canvas = printed[:, :, :3].copy()
    for _ in range(28):
        px = int(rng.integers(36, 104))
        py = int(rng.integers(30, 130))
        col = (240, 195, 55) if rng.random() > 0.5 else (235, 95, 135)
        cv2.circle(canvas, (px, py), 6, col, -1)
    printed[fg_pr, :3] = canvas[fg_pr]
    pat_printed, _ = ae.detect_pattern(printed[:, :, :3], mask=fg_pr)
    assert pat_printed == "printed"

    # 5. Textured (monochrome ribbed/knit relief)
    textured = _make_solid_garment_rgba((110, 115, 120), bg_rgb=(0, 255, 0), size=(160, 140))
    fg_t = textured[:, :, 3] > 0
    noise = (rng.normal(0, 18, (160, 140)) + 115).clip(65, 165).astype(np.uint8)
    tex_rgb = np.stack([noise, noise, noise], axis=-1)
    textured[fg_t, :3] = tex_rgb[fg_t]
    pat_tex, _ = ae.detect_pattern(textured[:, :, :3], mask=fg_t)
    assert pat_tex in ("textured", "solid")


def test_color_histogram_similarity_and_dhash_stability():
    navy1 = _make_solid_garment_rgba((24, 38, 92), bg_rgb=(250, 250, 250))
    navy2 = _make_solid_garment_rgba((28, 42, 96), bg_rgb=(30, 220, 40))  # different alpha=0 bg!
    red1 = _make_solid_garment_rgba((200, 30, 35), bg_rgb=(250, 250, 250))

    h_n1 = np.array(ae.compute_color_histogram(navy1[:, :, :3], mask=navy1[:, :, 3] > 128))
    h_n2 = np.array(ae.compute_color_histogram(navy2[:, :, :3], mask=navy2[:, :, 3] > 128))
    h_r1 = np.array(ae.compute_color_histogram(red1[:, :, :3], mask=red1[:, :, 3] > 128))

    assert len(h_n1) == 48
    sim_same = float(np.dot(h_n1, h_n2))
    sim_diff = float(np.dot(h_n1, h_r1))
    assert sim_same > 0.95
    assert sim_same > sim_diff + 0.35

    dh1 = ae.compute_dhash(navy1[:, :, :3])
    shifted = np.roll(navy1[:, :, :3], shift=2, axis=1)
    dh_shift = ae.compute_dhash(shifted)
    assert len(dh1) == 16
    assert ae.hamming_distance(dh1, dh_shift) <= 12


# ---------------------------------------------------------------------------
# 2. Segmenter Tests
# ---------------------------------------------------------------------------


def test_smart_crop_and_deterministic_grabcut_cutout():
    scene = _make_closet_rack_scene(
        [
            {"rgb": (24, 36, 84)},
            {"rgb": (190, 40, 45)},
            {"rgb": (200, 180, 145)},
        ],
        size=(300, 450),
    )

    # Crop central red sweater
    segmented = seg.segment_garment_crop(
        scene,
        bbox=(0.35, 0.14, 0.28, 0.64),
        prefer_rembg=False,  # Force deterministic OpenCV fallback
    )

    assert segmented.method == "grabcut_border_flood"
    assert segmented.crop_base64.startswith("data:image/jpeg;base64,")
    assert segmented.cutout_base64.startswith("data:image/png;base64,")
    assert segmented.crop_rgb.shape[:2] == segmented.cutout_rgba.shape[:2]
    assert segmented.cutout_rgba.shape[2] == 4

    # Outer top-left corner should be transparent, center should be opaque foreground
    assert segmented.alpha_mask[0, 0] == 0
    ch, cw = segmented.alpha_mask.shape
    assert segmented.alpha_mask[ch // 2, cw // 2] > 200

    # Verify PNG & JPEG decode cleanly
    raw_png = base64.b64decode(segmented.cutout_base64.split(",", 1)[1])
    pil_cutout = Image.open(io.BytesIO(raw_png))
    assert pil_cutout.mode == "RGBA"


def test_lighting_normalizer_preserves_true_blacks_and_whites_and_lifts_dark():
    # 1. Black coat on normal light wall must remain black (NOT washed to grey!)
    black_scene = np.full((120, 120, 3), (225, 225, 225), dtype=np.uint8)
    black_scene[20:100, 30:90] = (18, 18, 22)
    fg_mask = np.zeros((120, 120), dtype=bool)
    fg_mask[20:100, 30:90] = True
    norm_black, _ = seg.normalize_lighting(black_scene, mask=fg_mask)
    assert float(np.mean(norm_black[fg_mask])) < 40.0

    # 2. Genuinely underexposed dark frame gets brightened safely
    dim_frame = np.full((120, 120, 3), (45, 42, 38), dtype=np.uint8)
    dim_frame[25:95, 30:90] = (65, 50, 45)
    norm_dim, corr = seg.normalize_lighting(dim_frame)
    assert float(np.mean(norm_dim)) > float(np.mean(dim_frame))
    assert corr["brightness"] > 0 or corr["exposure"] > 0

    # 3. Red garment must stay red under lighting normalization
    red_crop = np.full((100, 100, 3), (195, 30, 35), dtype=np.uint8)
    norm_red, _ = seg.normalize_lighting(red_crop)
    assert ae.classify_rgb_to_canonical(np.mean(norm_red, axis=(0, 1))) == "red"


def test_rembg_optional_path_and_graceful_fallback(monkeypatch):
    scene = np.full((120, 120, 3), 240, dtype=np.uint8)
    scene[20:100, 25:95] = (30, 50, 130)

    # Simulate rembg installed + locally cached, returning valid cutout
    fake_rgba = np.zeros((120, 120, 4), dtype=np.uint8)
    fake_rgba[20:100, 25:95] = (30, 50, 130, 255)
    buf = io.BytesIO()
    Image.fromarray(fake_rgba, mode="RGBA").save(buf, format="PNG")
    fake_png_bytes = buf.getvalue()

    fake_rembg = SimpleNamespace(
        new_session=lambda name: "fake-session",
        remove=lambda data, session=None: fake_png_bytes,
    )
    monkeypatch.setitem(sys.modules, "rembg", fake_rembg)
    monkeypatch.setattr(seg, "_REMBG_CHECKED", False)
    monkeypatch.setattr(seg, "_REMBG_SESSION", None)
    monkeypatch.setenv("ALICEVISION_ALLOW_REMBG_DOWNLOAD", "1")

    rgba, conf, method = seg.remove_background(scene, prefer_rembg=True)
    assert method == "rembg"
    assert conf >= 0.9
    assert rgba[60, 60, 3] == 255

    # Now make rembg raise -> must fall back cleanly to OpenCV GrabCut without error
    fake_rembg_broken = SimpleNamespace(
        new_session=lambda name: "fake-session",
        remove=lambda data, session=None: (_ for _ in ()).throw(RuntimeError("model err")),
    )
    monkeypatch.setitem(sys.modules, "rembg", fake_rembg_broken)
    rgba2, conf2, method2 = seg.remove_background(scene, prefer_rembg=True)
    assert method2 == "grabcut_border_flood"
    assert rgba2.shape == (120, 120, 4)
    assert conf2 > 0.3

    # Reset singleton state
    monkeypatch.setattr(seg, "_REMBG_CHECKED", False)
    monkeypatch.setattr(seg, "_REMBG_SESSION", None)


def test_legacy_segment_and_lighting_base64_helpers():
    img = np.full((100, 100, 3), 240, dtype=np.uint8)
    img[20:80, 25:75] = (20, 40, 110)
    b64 = seg.encode_jpeg_data_url(img)

    seg_res = seg.segment_full_image(b64, add_white_background=False, prefer_rembg=False)
    assert seg_res["success"] is True
    assert seg_res["image"].startswith("data:image/png;base64,")

    light_res = seg.normalize_lighting_from_base64(b64)
    assert light_res["normalizedImage"].startswith("data:image/jpeg;base64,")
    assert "brightness" in light_res["originalAnalysis"]


# ---------------------------------------------------------------------------
# 3. Garment Detector Tests (Cloud VLM + Grounding DINO + Local CV Mode)
# ---------------------------------------------------------------------------


def test_local_cv_splits_side_by_side_hanging_garments():
    # Three side-by-side hanging garments with touching sleeves under a rack bar!
    scene = _make_closet_rack_scene(
        [
            {"rgb": (25, 38, 88)},                          # Navy jacket
            {"rgb": (195, 32, 38)},                         # Red sweater
            {"rgb": (212, 194, 160), "bot_frac": 0.90},     # Beige trousers
        ],
        size=(320, 480),
        touching_sleeves=True,
    )

    detections = gd.detect_garments_in_frame(
        scene,
        frame_index=3,
        timestamp_ms=1500,
        mode="local",
        prefer_rembg=False,
    )

    assert len(detections) == 3
    colors = {d.color for d in detections}
    assert {"navy", "red", "beige"} <= colors

    for det in detections:
        assert isinstance(det, gd.FrameGarmentDetection)
        assert det.frame_index == 3
        assert det.timestamp_ms == 1500
        x, y, w, h = det.bbox
        assert 0.0 <= x < 1.0 and 0.0 <= y < 1.0
        assert 0.03 <= w <= 1.0 and 0.03 <= h <= 1.0
        assert det.section in gd.ALLOWED_SECTIONS
        assert det.pattern in ae.CANONICAL_PATTERNS
        assert det.color in ae.CANONICAL_COLORS
        assert len(det.color_hex) == 7 and det.color_hex.startswith("#")
        assert det.crop_rgb is not None
        assert det.crop_base64.startswith("data:image/jpeg;base64,")
        assert det.cutout_base64 is not None and det.cutout_base64.startswith("data:image/png;base64,")
        assert len(det.color_hist) == 48
        assert len(det.crop_dhash) == 16
        assert det.detection_source == "local_cv"


def test_local_cv_does_not_oversplit_single_striped_shirt_and_skips_empty_wall():
    # Single wide striped shirt should stay 1 item and detect pattern='striped'
    single_striped = _make_closet_rack_scene(
        [{"rgb": (22, 35, 85), "pattern": "striped", "alt_rgb": (245, 245, 245)}],
        size=(280, 320),
    )
    dets = gd.detect_garments_in_frame(single_striped, mode="local", prefer_rembg=False)
    assert len(dets) == 1
    assert dets[0].pattern == "striped"

    # Empty uniform wall should return []
    empty_wall = np.full((240, 320, 3), (235, 232, 226), dtype=np.uint8)
    assert gd.detect_garments_in_frame(empty_wall, mode="local", prefer_rembg=False) == []


def test_vlm_multi_garment_grounding_and_grounding_dino_refinement(monkeypatch):
    scene = _make_closet_rack_scene(
        [
            {"rgb": (25, 38, 88)},
            {"rgb": (244, 244, 246), "pattern": "striped", "alt_rgb": (45, 95, 195)},
            {"rgb": (130, 82, 46)},
        ],
        size=(320, 480),
    )

    captured_requests: list[dict] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict, headers: dict | None = None):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)
            self.headers = headers or {}

        def json(self):
            return self._payload

    vlm_items_json = {
        "items": [
            {
                "bbox": [0.05, 0.12, 0.27, 0.68],
                "category": "blazer",
                "section": "outerwear",
                "specific_type": "navy wool blazer",
                "color": "navy",
                "pattern": "solid",
                "material": "wool",
                "style": "semi_classic",
                "description": "A tailored navy wool blazer.",
                "confidence": 0.94,
            },
            # Intentional near-duplicate box (high IoU, same section) -> should dedupe to 1
            {
                "bbox": [0.055, 0.125, 0.26, 0.67],
                "category": "blazer",
                "section": "outerwear",
                "specific_type": "navy jacket",
                "color": "navy",
                "pattern": "solid",
                "material": "wool",
                "style": "semi_classic",
                "description": "Duplicate detection.",
                "confidence": 0.65,
            },
            {
                "bbox": [0.36, 0.12, 0.27, 0.68],
                "category": "shirt",
                "section": "tops",
                "specific_type": "blue striped oxford shirt",
                "color": "blue",
                "pattern": "striped",
                "material": "cotton",
                "style": "casual",
                "description": "A crisp blue and white striped cotton shirt.",
                "confidence": 0.91,
            },
            {
                "bbox": [0.68, 0.12, 0.27, 0.68],
                "category": "loafers",
                "section": "shoes",
                "specific_type": "brown leather loafers",
                "color": "brown",
                "pattern": "solid",
                "material": "leather",
                "style": "semi_classic",
                "description": "Brown leather penny loafers.",
                "confidence": 0.89,
            },
            # Tiny noise sliver -> must be filtered out
            {
                "bbox": [0.01, 0.01, 0.015, 0.02],
                "category": "belt",
                "section": "accessories",
                "specific_type": "sliver",
                "color": "black",
                "pattern": "solid",
                "material": None,
                "style": "casual",
                "description": "Tiny edge noise",
                "confidence": 0.40,
            },
        ]
    }

    class FakeClient:
        def __init__(self, timeout=45.0):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json=None, headers=None):
            captured_requests.append({"url": url, "json": json, "headers": headers})
            if "chat/completions" in url:
                return FakeResponse(
                    200,
                    {"choices": [{"message": {"content": f"```json\n{__import__('json').dumps(vlm_items_json)}\n```"}}]},
                )
            if "nv-grounding-dino" in url:
                return FakeResponse(202, {"status": "pending"}, headers={"NVCF-REQID": "req-123"})
            return FakeResponse(404, {})

        def get(self, url, headers=None):
            if "req-123" in url:
                return FakeResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": {
                                        "frameWidth": 480,
                                        "frameHeight": 320,
                                        "boundingBoxes": [
                                            {
                                                "phrase": "clothing item",
                                                "bboxes": [[30, 42, 120, 210]],
                                                "confidence": [0.95],
                                            }
                                        ],
                                    }
                                }
                            }
                        ]
                    },
                )
            return FakeResponse(404, {})

    monkeypatch.setattr(gd.httpx, "Client", FakeClient)

    frame_obj = gd.ExtractedFrame(
        frame_index=5,
        timestamp_ms=2500,
        image_rgb=scene,
        jpeg_base64="",
        sharpness_score=0.9,
        motion_blur_score=0.05,
        brightness_score=0.8,
        quality_score=0.9,
        dhash="0000000000000000",
    )

    dets = gd.detect_garments_in_frame(
        frame_obj,
        mode="auto",
        api_key="nvapi-test-secret",
        use_grounding_dino=True,
        prefer_rembg=False,
    )

    # 3 valid distinct items (1 duplicate and 1 noise sliver filtered out)
    assert len(dets) == 3
    assert captured_requests[0]["url"] == gd.NVIDIA_CHAT_COMPLETIONS_URL
    assert captured_requests[0]["json"]["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert captured_requests[0]["json"]["temperature"] == 0
    assert captured_requests[0]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_requests[0]["headers"]["Authorization"] == "Bearer nvapi-test-secret"

    assert [d.section for d in dets] == ["outerwear", "tops", "shoes"]
    assert all(d.frame_index == 5 and d.timestamp_ms == 2500 for d in dets)
    assert all(d.detection_source == "vlm_nemotron+dino" for d in dets)
    assert all(d.cutout_base64.startswith("data:image/png;base64,") for d in dets)


def test_vlm_empty_wall_does_not_hallucinate_and_http_error_falls_back(monkeypatch):
    scene = _make_closet_rack_scene([{"rgb": (25, 38, 88)}], size=(240, 320))

    class EmptyResponse:
        status_code = 200
        text = json.dumps({"choices": [{"message": {"content": '{"items": []}'}}]})

    class ErrorResponse:
        status_code = 503
        text = "service unavailable"

    # 1. Valid empty wall response from VLM stays []
    class EmptyClient:
        def __init__(self, timeout=45.0): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def post(self, url, json=None, headers=None): return EmptyResponse()

    monkeypatch.setattr(gd.httpx, "Client", EmptyClient)
    assert gd.detect_garments_in_frame(scene, mode="auto", api_key="nvapi-test", prefer_rembg=False) == []

    # 2. HTTP 503 falls back cleanly to local_cv in auto mode
    class ErrorClient:
        def __init__(self, timeout=45.0): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def post(self, url, json=None, headers=None): return ErrorResponse()

    monkeypatch.setattr(gd.httpx, "Client", ErrorClient)
    fallback_dets = gd.detect_garments_in_frame(scene, mode="auto", api_key="nvapi-test", prefer_rembg=False)
    assert len(fallback_dets) >= 1
    assert fallback_dets[0].detection_source == "local_cv"

    # 3. Strict mode='vlm' with fallback_to_local=False raises on HTTP 503
    with pytest.raises(RuntimeError):
        gd.detect_garments_in_frame(
            scene,
            mode="vlm",
            api_key="nvapi-test",
            fallback_to_local=False,
            prefer_rembg=False,
        )


def test_detect_frames_batch_and_real_repo_video_smoke():
    video_path = REPO_ROOT / "assets" / "videos" / "nux_men_o.mp4"
    if not video_path.exists():
        pytest.skip("Real sample video not present")

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for idx in (10, 90):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
    cap.release()
    assert len(frames) >= 1

    batch_results = gd.detect_garments_in_frames(
        frames,
        mode="local",
        prefer_rembg=False,
        max_concurrency=2,
    )
    assert len(batch_results) == len(frames)
    for frame_dets in batch_results:
        for det in frame_dets:
            assert det.crop_base64.startswith("data:image/jpeg;base64,")
            assert det.cutout_base64.startswith("data:image/png;base64,")
            assert len(det.color_hist) == 48
            assert len(det.crop_dhash) == 16


def test_parse_vlm_bbox_handles_xyxy_and_1000_scale():
    # 0..1000 bbox_xyxy converts strictly to normalized [x, y, w, h]
    assert gd.parse_vlm_bbox({"bbox_xyxy": [508, 132, 710, 532]}, frame_w=1280, frame_h=720) == (0.508, 0.132, 0.202, 0.4)
    # 0..1 bbox_xyxy converts cleanly without multiplying or clipping
    assert gd.parse_vlm_bbox({"bbox_xyxy": [0.25, 0.14, 0.48, 0.56]}, frame_w=1280, frame_h=720) == (0.25, 0.14, 0.23, 0.42)
    # Legacy 0..1000 [x1, y1, x2, y2] inside 'bbox' where x1+x2 > 1000 recovers [x, y, w, h]
    assert gd.parse_vlm_bbox({"bbox": [735, 132, 941, 602]}, frame_w=1280, frame_h=720) == (0.735, 0.132, 0.206, 0.47)
    # Normal 0..1 [x, y, w, h] remains unchanged
    assert gd.parse_vlm_bbox({"bbox": [0.10, 0.20, 0.30, 0.50]}, frame_w=1280, frame_h=720) == (0.1, 0.2, 0.3, 0.5)


def test_tone_on_tone_beige_garment_cutout_preserves_center_dome():
    # Low-contrast beige garment resting on a beige background with subtle seam/silhouette edge.
    bg_rgb = np.full((180, 180, 3), (178, 152, 128), dtype=np.uint8)
    scene = bg_rgb.copy()
    # Hat silhouette contour border + matching beige dome + narrow plaid trim near bottom
    cv2.ellipse(scene, (90, 88), (48, 44), 0, 180, 360, (176, 150, 127), -1)
    cv2.rectangle(scene, (42, 88), (138, 120), (176, 150, 127), -1)
    cv2.ellipse(scene, (90, 88), (48, 44), 0, 180, 360, (92, 74, 58), 2)
    cv2.line(scene, (42, 88), (42, 120), (92, 74, 58), 2)
    cv2.line(scene, (138, 88), (138, 120), (92, 74, 58), 2)
    cv2.rectangle(scene, (38, 118), (142, 132), (82, 62, 48), -1)

    alpha, _ = seg._opencv_border_flood_grabcut_alpha(scene)
    assert alpha[0, 0] == 0
    assert float(np.mean(alpha > 128)) >= 0.20
    # Upper beige dome center (around y=68, x=90) must stay opaque rather than collapsing.
    assert alpha[68, 90] > 128
