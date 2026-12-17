#!/usr/bin/env python3
"""Deterministic OpenCV + DWPose segmentation for Studio v2 mannequin front_rgb.png.

Outputs an 8-bit single-channel PNG (`front_mask.png`) with region IDs:
  0 = background
  1 = head_lock
  2 = torso
  3 = arms
  4 = pelvis_briefs
  5 = legs
  6 = feet
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MASK_LABELS = {
    "background": 0,
    "head_lock": 1,
    "torso": 2,
    "arms": 3,
    "pelvis_briefs": 4,
    "legs": 5,
    "feet": 6,
}

VIS_PALETTE = {
    0: (255, 255, 255),  # background: white
    1: (230, 80, 80),    # head_lock: red
    2: (80, 160, 230),   # torso: blue
    3: (240, 180, 60),   # arms: orange
    4: (40, 40, 50),     # pelvis_briefs: dark charcoal
    5: (90, 200, 120),   # legs: green
    6: (170, 90, 220),   # feet: purple
}


def _find_armpit_y(fg: np.ndarray, start_y: int, end_y: int, center_x: int) -> int:
    """Find the highest row where left/right arms separate from the torso."""
    for y in range(start_y, end_y):
        row = fg[y]
        xs = np.flatnonzero(row)
        if xs.size == 0:
            continue
        splits = np.where(np.diff(xs) > 2)[0] + 1
        groups = np.split(xs, splits)
        # Filter tiny noise groups
        groups = [g for g in groups if g.size >= 4]
        if len(groups) >= 3:
            return y
    return int(round(start_y + 0.25 * (end_y - start_y)))


def generate_studio_mask(rgb_img: np.ndarray, dwpose: dict) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    # 1. Foreground silhouette via border-connected background floodfill + threshold
    # Studio backdrop is pure/near-white (#FFFFFF / #F7F7F7).
    bg_seed_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = gray.copy()
    # Flood-fill from all 4 corners with fixed-range tolerance relative to white studio backdrop
    for sy, sx in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]:
        cv2.floodFill(
            work,
            bg_seed_mask,
            (sx, sy),
            255,
            loDiff=10,
            upDiff=10,
            flags=4 | (255 << 8) | cv2.FLOODFILL_FIXED_RANGE,
        )
    flooded_bg = bg_seed_mask[1:-1, 1:-1] > 0
    fg = (~flooded_bg) & (gray < 246)

    # Keep only largest connected component to remove any stray specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = labels == largest

    # Smooth silhouette slightly
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

    # Extract OpenPose-18 keypoints (normalized 0..1)
    cand = dwpose["pose"]["bodies"]["candidate"]
    nose_x, nose_y = cand[0][0] * w, cand[0][1] * h
    neck_x, neck_y = cand[1][0] * w, cand[1][1] * h
    r_sh_x, r_sh_y = cand[2][0] * w, cand[2][1] * h
    r_wr_x, r_wr_y = cand[4][0] * w, cand[4][1] * h
    l_sh_x, l_sh_y = cand[5][0] * w, cand[5][1] * h
    l_wr_x, l_wr_y = cand[7][0] * w, cand[7][1] * h
    r_hip_x, r_hip_y = cand[8][0] * w, cand[8][1] * h
    r_ank_x, r_ank_y = cand[10][0] * w, cand[10][1] * h
    l_hip_x, l_hip_y = cand[11][0] * w, cand[11][1] * h
    l_ank_x, l_ank_y = cand[13][0] * w, cand[13][1] * h

    shoulder_y = 0.5 * (r_sh_y + l_sh_y)
    hip_y = 0.5 * (r_hip_y + l_hip_y)
    ankle_y = 0.5 * (r_ank_y + l_ank_y)
    center_x = int(round(neck_x))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[fg] = MASK_LABELS["torso"]

    # 2. Head lock: everything above chin/upper-neck line
    head_cut_y = int(round(nose_y + 0.56 * (neck_y - nose_y)))
    mask[fg & (np.arange(h)[:, None] <= head_cut_y)] = MASK_LABELS["head_lock"]

    # 3. Feet: everything below ankle line (slightly below ankle keypoint so trouser hems aren't clipped)
    feet_cut_y = int(round(ankle_y + 0.03 * h))
    mask[fg & (np.arange(h)[:, None] >= feet_cut_y)] = MASK_LABELS["feet"]

    # 4. Pelvis briefs: dark charcoal pixels in pelvis band
    pelvis_y0 = max(0, int(round(hip_y - 0.08 * h)))
    pelvis_y1 = min(h, int(round(hip_y + 0.10 * h)))
    dark_pelvis = np.zeros_like(fg)
    dark_pelvis[pelvis_y0:pelvis_y1, :] = fg[pelvis_y0:pelvis_y1, :] & (gray[pelvis_y0:pelvis_y1, :] < 75)
    # Open slightly to break any shadow bridges on thighs, keep largest component, then close
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_pelvis = cv2.morphologyEx(dark_pelvis.astype(np.uint8), cv2.MORPH_OPEN, open_kernel) > 0
    num_b, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(dark_pelvis.astype(np.uint8), connectivity=8)
    briefs_mask = np.zeros_like(fg)
    if num_b > 1:
        b_largest = 1 + int(np.argmax(b_stats[1:, cv2.CC_STAT_AREA]))
        briefs_mask = b_labels == b_largest
        brief_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        briefs_mask = (cv2.morphologyEx(briefs_mask.astype(np.uint8), cv2.MORPH_CLOSE, brief_kernel) > 0) & fg
        mask[briefs_mask] = MASK_LABELS["pelvis_briefs"]
        briefs_ys = np.where(briefs_mask)[0]
        briefs_top_y = int(briefs_ys.min())
        briefs_bot_y = int(briefs_ys.max())
    else:
        briefs_top_y = int(round(hip_y - 0.04 * h))
        briefs_bot_y = int(round(hip_y + 0.05 * h))

    # 5. Legs: below briefs (per-column below briefs, or below hip_y for columns without briefs) and above feet_cut_y
    yy = np.arange(h)[:, None]
    col_has_briefs = briefs_mask.any(axis=0)
    col_briefs_bot = np.where(
        col_has_briefs,
        h - 1 - np.argmax(briefs_mask[::-1, :], axis=0),
        int(round(hip_y + 0.01 * h)),
    )
    leg_zone = fg & (yy > col_briefs_bot[None, :]) & (yy < feet_cut_y) & (~briefs_mask)
    mask[leg_zone] = MASK_LABELS["legs"]

    # 6. Arms:
    # From shoulder_y down to max(wrist_y) + 0.08*h, any outer segments (when 3+ segments exist) are arms.
    armpit_y = _find_armpit_y(fg, int(round(shoulder_y)), int(round(hip_y)), center_x)
    hand_end_y = min(feet_cut_y, int(round(max(r_wr_y, l_wr_y) + 0.09 * h)))
    for y in range(armpit_y, hand_end_y):
        xs = np.flatnonzero(fg[y])
        if xs.size == 0:
            continue
        splits = np.where(np.diff(xs) > 2)[0] + 1
        groups = [g for g in np.split(xs, splits) if g.size >= 3]
        if len(groups) >= 3:
            # Leftmost and rightmost groups are arms/hands
            for g in (groups[0], groups[-1]):
                if g[-1] < center_x or g[0] > center_x:
                    # Do not overwrite pelvis_briefs
                    cols = g[mask[y, g] != MASK_LABELS["pelvis_briefs"]]
                    mask[y, cols] = MASK_LABELS["arms"]
        elif len(groups) == 2 and y > briefs_bot_y:
            # Below crotch, 2 groups are left leg and right leg; check if a hand is still present (3+ groups handled above)
            pass

    # Also mark upper-arm shoulder cap between shoulder_y and armpit_y
    # using linear boundary from shoulder keypoint outward-downward to armpit inner edge
    xs_armpit = np.flatnonzero(fg[armpit_y])
    armpit_splits = np.where(np.diff(xs_armpit) > 2)[0] + 1
    armpit_groups = [g for g in np.split(xs_armpit, armpit_splits) if g.size >= 3]
    if len(armpit_groups) >= 3:
        # Center group is torso at armpit_y
        torso_left_armpit = int(armpit_groups[1][0])
        torso_right_armpit = int(armpit_groups[1][-1])
        sh_top_y = int(round(shoulder_y - 0.02 * h))
        for y in range(max(head_cut_y + 1, sh_top_y), armpit_y):
            t = (y - sh_top_y) / max(1, armpit_y - sh_top_y)
            # Interpolate from slightly outside shoulder keypoint to armpit torso edge
            left_x = int(round((r_sh_x - 0.015 * w) * (1 - t) + torso_left_armpit * t))
            right_x = int(round((l_sh_x + 0.015 * w) * (1 - t) + torso_right_armpit * t))
            row_fg = fg[y]
            mask[y, row_fg & (np.arange(w) <= left_x)] = MASK_LABELS["arms"]
            mask[y, row_fg & (np.arange(w) >= right_x)] = MASK_LABELS["arms"]

    return mask


def render_preview(rgb_img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    color = np.zeros_like(rgb_img)
    for label_id, rgb in VIS_PALETTE.items():
        color[mask == label_id] = rgb
    blend = (0.45 * rgb_img.astype(np.float32) + 0.55 * color.astype(np.float32)).astype(np.uint8)
    return blend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--dwpose", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()

    rgb_img = np.asarray(Image.open(args.rgb).convert("RGB"))
    dwpose = json.loads(args.dwpose.read_text())
    mask = generate_studio_mask(rgb_img, dwpose)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(args.out, format="PNG")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(render_preview(rgb_img, mask), mode="RGB").save(args.preview, format="PNG")

    counts = {k: int((mask == v).sum()) for k, v in MASK_LABELS.items()}
    print("Generated mask:", args.out, "counts:", json.dumps(counts))


if __name__ == "__main__":
    main()
