#!/usr/bin/env python3
"""Slice a 4-view studio mannequin sheet into 768x1024 views + DWPose + mask."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from generate_studio_mask import generate_studio_mask, render_preview


def _extract_view_box(panel: np.ndarray) -> tuple[int, int, int, int]:
    """Find the mannequin bounding box in a panel, ignoring bottom caption text."""
    h, w = panel.shape[:2]
    gray = cv2.cvtColor(panel, cv2.COLOR_RGB2GRAY)
    # Caption text is in the bottom ~5% separated by white space; keep largest component above 94.5%
    upper = gray[: int(h * 0.945), :]
    fg = upper < 245
    # Connected components: keep the largest component (the mannequin)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        raise RuntimeError("No mannequin silhouette found in panel")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, _ = stats[largest]
    return int(x), int(y), int(x + bw), int(y + bh)


def _place_on_canvas(panel: np.ndarray, box: tuple[int, int, int, int], target_w=768, target_h=1024, bg_rgb=(247, 247, 247)) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = panel[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    # Match Studio Male framing: mannequin spans y=6.8% to 92.6% (~85.8% of 1024 = 879 px)
    target_bh = int(round(target_h * 0.858))
    scale = target_bh / max(1, ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    if new_w > target_w - 40:
        scale = (target_w - 40) / max(1, cw)
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
    resized = np.asarray(Image.fromarray(crop).resize((new_w, new_h), Image.Resampling.LANCZOS))
    canvas = np.full((target_h, target_w, 3), bg_rgb, dtype=np.uint8)
    top_y = int(round(target_h * 0.068))
    left_x = (target_w - new_w) // 2
    # Blend near-white pixels smoothly onto canvas background
    gray_r = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    alpha = np.clip((252.0 - gray_r.astype(np.float32)) / 12.0, 0.0, 1.0)[..., None]
    roi = canvas[top_y : top_y + new_h, left_x : left_x + new_w].astype(np.float32)
    blended = (alpha * resized.astype(np.float32) + (1.0 - alpha) * roi).astype(np.uint8)
    canvas[top_y : top_y + new_h, left_x : left_x + new_w] = blended
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dwpose-weights", type=Path, required=True)
    parser.add_argument("--bucket-id", default="studio_female")
    parser.add_argument("--ref-rgb", type=Path, default=None, help="Optional reference RGB to sample bg color")
    args = parser.parse_args()

    sheet = np.asarray(Image.open(args.sheet).convert("RGB"))
    sh, sw = sheet.shape[:2]
    bg_rgb = (247, 247, 247)
    if args.ref_rgb and args.ref_rgb.is_file():
        ref = np.asarray(Image.open(args.ref_rgb).convert("RGB"))
        bg_rgb = tuple(int(c) for c in ref[5, 5])

    # Split sheet into 4 equal-width panels
    pw = sw // 4
    panels = [sheet[:, i * pw : (i + 1) * pw] for i in range(4)]
    views = {}
    for name, panel in zip(["front", "right34", "side", "back"], panels):
        box = _extract_view_box(panel)
        views[name] = _place_on_canvas(panel, box, bg_rgb=bg_rgb)
    views["left34"] = views["right34"][:, ::-1, :].copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in views.items():
        Image.fromarray(arr, mode="RGB").save(args.out_dir / f"{name}_rgb.png", format="PNG")

    # Compute 18/18 DWPose on front_rgb.png
    from fashn_vton.dwpose import DWposeDetector

    detector = DWposeDetector(checkpoints_dir=str(args.dwpose_weights), device="cpu")
    front_arr = views["front"]
    pose = detector(front_arr[:, :, ::-1].copy())
    body = pose["bodies"]
    candidate = np.asarray(body["candidate"])
    subset = np.asarray(body["subset"])
    visible = int(np.count_nonzero(subset[0, :18] >= 0)) if len(subset) else 0
    if candidate.ndim != 2 or candidate.shape[0] < 18 or not len(subset) or visible < 13:
        raise RuntimeError(f"DWPose detected only {visible}/18 body joints")

    dwpose_payload = {
        "schemaVersion": "dwpose-keypoints/v1",
        "bucketId": args.bucket_id,
        "image": {"file": "front_rgb.png", "width": 768, "height": 1024},
        "coordinateSpace": "normalized_image_xy_0_to_1",
        "visibleBodyKeypoints": visible,
        "pose": {
            "bodies": {
                "candidate": np.asarray(body["candidate"]).tolist(),
                "subset": np.asarray(body["subset"]).tolist(),
            },
            "hands": np.asarray(pose.get("hands", [])).tolist(),
            "faces": np.asarray(pose.get("faces", [])).tolist(),
        },
    }
    (args.out_dir / "dwpose.json").write_text(f"{json.dumps(dwpose_payload, separators=(',', ':'))}\n")

    # Generate deterministic front_mask.png
    mask = generate_studio_mask(front_arr, dwpose_payload)
    Image.fromarray(mask, mode="L").save(args.out_dir / "front_mask.png", format="PNG")
    Image.fromarray(render_preview(front_arr, mask), mode="RGB").save(args.out_dir / "front_mask_preview.png", format="PNG")

    counts = {str(k): int((mask == k).sum()) for k in range(7)}
    print(f"Studio female ready in {args.out_dir}: DWPose {visible}/18, mask counts={counts}")


if __name__ == "__main__":
    main()
