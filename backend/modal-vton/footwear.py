from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MASK_BACKGROUND = 0
MASK_LEGS = 5
MASK_FEET = 6


def _extract_shoe_rgba(shoe_img: Image.Image) -> Image.Image:
    """Extract clean RGBA foreground from a studio/flat-lay shoe image."""
    rgba = shoe_img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]

    # If the image already has a meaningful transparent background, clean up edges and return.
    if (alpha < 20).mean() > 0.08:
        return rgba

    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]
    try:
        import cv2

        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if flood_mask[seed[1] + 1, seed[0] + 1] == 0:
                cv2.floodFill(
                    bgr,
                    flood_mask,
                    seed,
                    (255, 255, 255),
                    loDiff=(6, 6, 6),
                    upDiff=(6, 6, 6),
                    flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE,
                )
        bg = flood_mask[1:-1, 1:-1] > 0
    except ImportError:
        corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], axis=0).astype(np.int16)
        bg_color = np.median(corners, axis=0)
        dist = np.abs(rgb.astype(np.int16) - bg_color).max(axis=2)
        bg = dist <= 18

    fg_alpha = np.where(bg, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(fg_alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    arr[:, :, 3] = np.asarray(alpha_img, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def _crop_tight(rgba: Image.Image) -> Image.Image:
    alpha = np.asarray(rgba.getchannel("A"))
    ys, xs = np.where(alpha > 20)
    if not ys.size or not xs.size:
        return rgba
    return rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _split_pair_or_single(rgba: Image.Image) -> tuple[Image.Image, Image.Image, bool]:
    """Return (viewer_left_shoe, viewer_right_shoe, is_pair)."""
    cropped = _crop_tight(rgba)
    alpha = np.asarray(cropped.getchannel("A")) > 25
    h, w = alpha.shape
    if w < 8 or h < 8:
        return cropped, cropped.transpose(Image.Transpose.FLIP_LEFT_RIGHT), False

    col_mass = alpha.sum(axis=0)
    mid_start = max(1, int(w * 0.35))
    mid_end = min(w - 1, int(w * 0.65))
    if mid_end > mid_start:
        valley_rel = int(np.argmin(col_mass[mid_start:mid_end]))
        valley_x = mid_start + valley_rel
        valley_density = col_mass[valley_x] / max(1, h)
        left_mass = alpha[:, :valley_x].sum()
        right_mass = alpha[:, valley_x:].sum()
        total_mass = max(1, left_mass + right_mass)
        if valley_density < 0.04 and left_mass / total_mass > 0.22 and right_mass / total_mass > 0.22:
            left_crop = _crop_tight(cropped.crop((0, 0, valley_x, h)))
            right_crop = _crop_tight(cropped.crop((valley_x, 0, w, h)))
            return left_crop, right_crop, True
        # Overlapping 3/4 pair (e.g. sneakers): isolate front-left shoe and mirror cleanly
        if 1.2 < (w / max(1, h)) <= 2.25:
            front_shoe = _crop_tight(cropped.crop((0, int(h * 0.12), int(w * 0.64), h)))
            return front_shoe, front_shoe.transpose(Image.Transpose.FLIP_LEFT_RIGHT), False

    # Single shoe: orient left shoe facing slightly left/outward, mirror for right.
    left_half_mass = alpha[:, : w // 2].sum()
    right_half_mass = alpha[:, w // 2 :].sum()
    base = cropped
    # If toe/bulk points right, flip so viewer_left points left/outward
    if right_half_mass > left_half_mass * 1.05:
        viewer_left = base
        viewer_right = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    else:
        viewer_left = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        viewer_right = base
    return viewer_left, viewer_right, False


def _perspective_stance(shoe: Image.Image, direction: int) -> Image.Image:
    """Apply subtle 2.5D foreshortening + toe-out stance for side-profile single shoes.
    direction: -1 for viewer-left (person's right foot), +1 for viewer-right (person's left foot).
    """
    w, h = shoe.size
    if w / max(1, h) <= 1.25:
        return shoe
    target_w = max(16, int(round(w * 0.65)))
    foreshortened = shoe.resize((target_w, h), Image.Resampling.LANCZOS)
    angle = 10.0 * (-direction)
    return foreshortened.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)


def _foot_bboxes(person_mask: np.ndarray | None, pose: dict | None, img_size: tuple[int, int]):
    w, h = img_size
    x_mid = w // 2
    ankle_y = int(h * 0.86)
    if isinstance(pose, dict):
        bodies = pose.get("bodies") or {}
        cand = bodies.get("candidate") or []
        subset = (bodies.get("subset") or [[]])[0]
        if len(subset) >= 14:
            r_idx, l_idx = int(subset[10]), int(subset[13])
            xs, ys = [], []
            for idx in (r_idx, l_idx):
                if 0 <= idx < len(cand):
                    px, py = cand[idx][:2]
                    xs.append(px * w)
                    ys.append(py * h)
            if len(xs) == 2:
                x_mid = int(round(sum(xs) / 2.0))
                ankle_y = int(round(min(ys)))

    if person_mask is not None:
        feet = person_mask == MASK_FEET
        left_mask = feet[:, :x_mid]
        right_mask = feet[:, x_mid:]
        bboxes = []
        for mask_slice, x_offset in [(left_mask, 0), (right_mask, x_mid)]:
            ys, xs = np.where(mask_slice)
            if ys.size and xs.size:
                bboxes.append((int(xs.min()) + x_offset, int(ys.min()), int(xs.max()) + x_offset, int(ys.max())))
            else:
                bboxes.append(None)
        if bboxes[0] is not None and bboxes[1] is not None:
            return bboxes[0], bboxes[1], ankle_y

    # Fallback bboxes around ankles
    foot_w = max(24, int(w * 0.09))
    foot_h = max(16, int(h * 0.055))
    y0 = min(h - foot_h - 4, max(0, ankle_y))
    y1 = min(h - 2, y0 + foot_h)
    left_cx = int(w * 0.43)
    right_cx = int(w * 0.57)
    return (
        (left_cx - foot_w // 2, y0, left_cx + foot_w // 2, y1),
        (right_cx - foot_w // 2, y0, right_cx + foot_w // 2, y1),
        ankle_y,
    )


def apply_shoes_pass(
    image: Image.Image,
    shoe_img: Image.Image,
    base_person: Image.Image,
    pass_bottoms_img: Image.Image | None,
    person_mask: np.ndarray | None,
    pose: dict | None,
) -> Image.Image:
    """Composite footwear onto studio mannequin feet with floor shadow and trouser-hem occlusion."""
    w, h = image.size
    rgba_shoe = _extract_shoe_rgba(shoe_img)
    left_shoe, right_shoe, is_pair = _split_pair_or_single(rgba_shoe)
    if not is_pair:
        left_shoe = _perspective_stance(left_shoe, -1)
        right_shoe = _perspective_stance(right_shoe, 1)

    left_bbox, right_bbox, ankle_y = _foot_bboxes(person_mask, pose, (w, h))

    canvas = image.convert("RGBA")
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)

    placed = []
    for shoe_piece, bbox in [(left_shoe, left_bbox), (right_shoe, right_bbox)]:
        bx0, by0, bx1, by1 = bbox
        foot_w = max(8, bx1 - bx0)
        foot_h = max(8, by1 - by0)
        target_w = max(8, int(round(foot_w * 1.28)))
        sw, sh = shoe_piece.size
        scale = target_w / max(1, sw)
        target_h = max(8, int(round(sh * scale)))
        if target_h > int(foot_h * 1.65):
            target_h = max(8, int(round(foot_h * 1.65)))
            target_w = max(8, int(round(sw * (target_h / max(1, sh)))))
        resized = shoe_piece.resize((target_w, target_h), Image.Resampling.LANCZOS)
        paste_x = int(round((bx0 + bx1) / 2.0 - target_w / 2.0))
        paste_y = int(round(by1 - target_h + 4))
        paste_x = max(0, min(w - target_w, paste_x))
        paste_y = max(0, min(h - target_h, paste_y))
        placed.append((resized, paste_x, paste_y, target_w, target_h))

        # Soft elliptical studio contact shadow under sole
        sx0 = max(0, paste_x - 2)
        sx1 = min(w, paste_x + target_w + 2)
        sy0 = max(0, by1 - 3)
        sy1 = min(h, by1 + 6)
        if sx1 > sx0 and sy1 > sy0:
            shadow_draw.ellipse([sx0, sy0, sx1, sy1], fill=(0, 0, 0, 56))

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=3.5))
    canvas = Image.alpha_composite(canvas, shadow_layer)

    for resized, px, py, _, _ in placed:
        shoe_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shoe_layer.paste(resized, (px, py), resized)
        canvas = Image.alpha_composite(canvas, shoe_layer)

    out_rgb = canvas.convert("RGB")

    # Re-composite Pass-1 trouser hem pixels on top of shoe collar
    if pass_bottoms_img is not None:
        if pass_bottoms_img.size != (w, h):
            pass_bottoms_img = pass_bottoms_img.resize((w, h), Image.Resampling.LANCZOS)
        base_cmp = base_person
        if base_cmp.size != (w, h):
            base_cmp = base_cmp.resize((w, h), Image.Resampling.LANCZOS)
        bot_arr = np.asarray(pass_bottoms_img, dtype=np.int16)
        base_arr = np.asarray(base_cmp, dtype=np.int16)
        trouser_diff = np.abs(bot_arr - base_arr).max(axis=2) > 14

        yy = np.arange(h)[:, None]
        y_top = max(0, ankle_y - int(0.05 * h))
        y_bot = min(h, max(left_bbox[3], right_bbox[3]))
        hem_band = (yy >= y_top) & (yy <= y_bot)
        if person_mask is not None:
            hem_band = hem_band & (person_mask != MASK_BACKGROUND)
        hem_mask = trouser_diff & hem_band
        if hem_mask.any():
            alpha = Image.fromarray((hem_mask.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.GaussianBlur(radius=1.5)
            )
            a = (np.asarray(alpha, dtype=np.float32) / 255.0)[..., None]
            out_arr = np.asarray(out_rgb, dtype=np.float32)
            blended = np.clip(a * bot_arr.astype(np.float32) + (1.0 - a) * out_arr, 0, 255).astype(np.uint8)
            out_rgb = Image.fromarray(blended, mode="RGB")

    return out_rgb
