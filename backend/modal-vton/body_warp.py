"""Self-contained mannequin body warp, tight garment crop, and #F3F4F6 harmonization."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import map_coordinates as _scipy_map_coordinates

    HAS_SCIPY = True
except ImportError:
    _scipy_map_coordinates = None
    HAS_SCIPY = False


DEFAULT_BG_COLOR: Tuple[int, int, int] = (243, 244, 246)
_BUCKET_RE = re.compile(r"^m_h([0-2])_sh([0-2])_wt([0-2])_b([0-3])$")


def _default_params_path() -> str:
    local = Path(__file__).resolve().with_name("bucket_parameters.json")
    if local.is_file():
        return str(local)
    stage1 = Path(__file__).resolve().parent.parent / "mannequin-stage1" / "bucket_parameters.json"
    if stage1.is_file():
        return str(stage1)
    return str(local)


DEFAULT_BUCKET_PARAMS_PATH = _default_params_path()


@lru_cache(maxsize=4)
def _load_bucket_table(params_path: str = DEFAULT_BUCKET_PARAMS_PATH) -> Dict[str, dict]:
    with open(params_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {b["id"]: b["deform"] for b in data["buckets"]}


def describe_bucket_frame(bucket_id: str) -> str:
    """Return natural English frame cue for a male mannequin bucket, or '' for average."""
    if not isinstance(bucket_id, str):
        return ""
    match = _BUCKET_RE.fullmatch(bucket_id)
    if not match:
        return ""
    h_idx, sh_idx, wt_idx, b_idx = (int(g) for g in match.groups())
    parts: list[str] = []
    height_cue = {0: "short", 1: None, 2: "tall"}.get(h_idx)
    shoulder_cue = {0: "narrow-shouldered", 1: None, 2: "broad-shouldered"}.get(sh_idx)
    waist_cue = {0: "tapered-waist", 1: None, 2: "fuller-waist"}.get(wt_idx)
    build_cue = {0: "slim-build", 1: None, 2: "athletic-build", 3: "solid-build"}.get(b_idx)
    for cue in (height_cue, shoulder_cue, waist_cue, build_cue):
        if cue:
            parts.append(cue)
    return ", ".join(parts)


def _smoothstep(edge0: Union[float, np.ndarray], edge1: Union[float, np.ndarray], x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss_band(y: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((y - center) / sigma) ** 2)


def _bilinear_sample_numpy(arr: np.ndarray, y_src: np.ndarray, x_src: np.ndarray) -> np.ndarray:
    """Pure NumPy vectorized bilinear sampler with edge clamping."""
    h, w, _ = arr.shape
    y_clamped = np.clip(y_src, 0.0, h - 1.0001)
    x_clamped = np.clip(x_src, 0.0, w - 1.0001)

    y0 = np.floor(y_clamped).astype(np.int32)
    x0 = np.floor(x_clamped).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)

    wy = (y_clamped - y0)[..., None]
    wx = (x_clamped - x0)[..., None]

    v00 = arr[y0, x0]
    v01 = arr[y0, x1]
    v10 = arr[y1, x0]
    v11 = arr[y1, x1]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def _harmonize_studio_bg(
    rgb_u8: np.ndarray,
    bg_color: Tuple[int, int, int] = DEFAULT_BG_COLOR,
    tol: float = 12.0,
) -> np.ndarray:
    """Cleanly harmonizes uniform studio background to target #F3F4F6 with soft edge AA."""
    arr = rgb_u8.astype(np.float32)
    border = np.concatenate([arr[2, :], arr[-3, :], arr[:, 2], arr[:, -3]], axis=0)
    src_bg = np.median(border, axis=0)
    dist = np.abs(arr - src_bg).max(axis=2)
    alpha = np.clip((dist - 4.0) / max(tol - 4.0, 1.0), 0.0, 1.0)[..., None]
    target = np.array(bg_color, dtype=np.float32)[None, None, :]
    out = arr * alpha + target * (1.0 - alpha)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def harmonize_bg_f3f4f6(
    image: Union[Image.Image, np.ndarray],
    target_bg: Tuple[int, int, int] = DEFAULT_BG_COLOR,
) -> Image.Image:
    """Blend outer studio background cleanly to #F3F4F6 while preserving shoe floor shadows."""
    pil_in = image if isinstance(image, Image.Image) else Image.fromarray(image)
    arr = np.asarray(pil_in.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    border = np.concatenate(
        [arr[:16, :, :].reshape(-1, 3), arr[:, :16, :].reshape(-1, 3), arr[:, -16:, :].reshape(-1, 3)],
        axis=0,
    )
    est_bg = np.median(border, axis=0)
    dist = np.max(np.abs(arr - est_bg[None, None, :]), axis=-1)
    chroma = np.max(arr, axis=-1) - np.min(arr, axis=-1)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    w_dist = np.clip((18.0 - dist) / 10.0, 0.0, 1.0)
    w_chroma = np.clip((10.0 - chroma) / 6.0, 0.0, 1.0)
    w_lum = np.clip((lum - 230.0) / 8.0, 0.0, 1.0)
    alpha = w_dist * w_chroma * w_lum

    yy, xx = np.mgrid[0:h, 0:w]
    edge_dist = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx))
    outer_mask = (edge_dist < 12) & (chroma <= 12.0) & (lum >= 224.0)
    alpha = np.where(outer_mask, 1.0, alpha)

    target = np.array(target_bg, dtype=np.float32)[None, None, :]
    out = arr * (1.0 - alpha[..., None]) + target * alpha[..., None]
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), mode="RGB")


def _damped(val: float, alpha: float) -> float:
    return 1.0 + alpha * (float(val) - 1.0)


def _view_centerline_x(view: str, y_norm: np.ndarray, w: int) -> np.ndarray:
    """Smooth horizontal centerline cx(y) in pixels for each studio view."""
    if view in ("front", "back"):
        return np.full_like(y_norm, 0.50 * w, dtype=np.float32)
    if view in ("left34", "three_quarter"):
        cx_norm = np.interp(
            y_norm,
            [0.0, 0.18, 0.25, 0.36, 0.47, 0.65, 0.92, 1.0],
            [0.500, 0.500, 0.483, 0.486, 0.499, 0.507, 0.513, 0.513],
        )
        return (cx_norm * w).astype(np.float32)
    if view == "right34":
        cx_norm = np.interp(
            y_norm,
            [0.0, 0.18, 0.25, 0.36, 0.47, 0.65, 0.92, 1.0],
            [0.500, 0.500, 0.517, 0.514, 0.501, 0.493, 0.487, 0.487],
        )
        return (cx_norm * w).astype(np.float32)
    if view == "side":
        cx_norm = np.interp(
            y_norm,
            [0.0, 0.18, 0.26, 0.39, 0.47, 0.65, 0.92, 1.0],
            [0.510, 0.505, 0.485, 0.502, 0.496, 0.495, 0.484, 0.484],
        )
        return (cx_norm * w).astype(np.float32)
    return np.full_like(y_norm, 0.50 * w, dtype=np.float32)


def warp_mannequin_for_bucket(
    image: Union[Image.Image, np.ndarray],
    bucket_id: str,
    view: str = "front",
    params_path: str = DEFAULT_BUCKET_PARAMS_PATH,
    bg_color: Tuple[int, int, int] = DEFAULT_BG_COLOR,
    use_scipy: bool = False,
) -> Image.Image:
    """Anatomically-calibrated, head-preserving piecewise warp for studio mannequin views."""
    pil_in = image if isinstance(image, Image.Image) else Image.fromarray(image)
    if pil_in.mode != "RGB":
        pil_in = pil_in.convert("RGB")

    table = _load_bucket_table(params_path)
    if bucket_id not in table:
        raise ValueError(f"Unknown bucket_id: {bucket_id}")
    deform = table[bucket_id]

    arr = np.asarray(pil_in, dtype=np.float32)
    h, w, _ = arr.shape

    raw_h = float(deform["heightScale"])
    h_scale = _damped(raw_h, 0.85 if raw_h <= 1.0 else 0.65)
    sh_x = _damped(deform["shoulderX"], 0.70)
    ch_x = _damped(deform["chestX"], 0.70)
    wa_x = _damped(deform["waistX"], 0.65)
    hi_x = _damped(deform["hipX"], 0.70)
    th_x = _damped(deform["thighX"], 0.65)
    arm_s = _damped(deform["armScale"], 0.60)

    ch_z = _damped(deform["chestZ"], 0.65)
    wa_z = _damped(deform["waistZ"], 0.65)
    hi_z = _damped(deform["hipZ"], 0.65)

    # 1. Head-preserving, feet-grounded vertical mapping
    y_feet_src = 0.925 * h
    y_feet_out = 0.935 * h
    y_neck_src = 0.205 * h
    y_head_top_src = 0.066 * h
    min_headroom = max(38.0, 0.0371 * h)

    max_body_h = y_feet_out - (min_headroom + (y_neck_src - y_head_top_src))
    max_h_scale = max_body_h / max(y_feet_src - y_neck_src, 1.0)
    h_scale = min(h_scale, max_h_scale)

    y_neck_out = y_feet_out - h_scale * (y_feet_src - y_neck_src)

    y_out_1d = np.arange(h, dtype=np.float32)
    y_src_body = y_feet_src - (y_feet_out - y_out_1d) / h_scale
    y_src_head = y_out_1d - (y_neck_out - y_neck_src)
    y_src_floor = y_out_1d + (y_feet_src - y_feet_out)

    w_body = _smoothstep(y_neck_out - 0.025 * h, y_neck_out + 0.025 * h, y_out_1d)
    y_src_1d = y_src_head * (1.0 - w_body) + y_src_body * w_body

    w_floor = _smoothstep(y_feet_out - 0.005 * h, y_feet_out + 0.020 * h, y_out_1d)
    y_src_1d = y_src_1d * (1.0 - w_floor) + y_src_floor * w_floor

    yn = y_src_1d / float(h)

    # 2. Smooth Gaussian vertical bands for horizontal scale
    b_sh = _gauss_band(yn, 0.242, 0.042)
    b_ch = _gauss_band(yn, 0.305, 0.048)
    b_wa = _gauss_band(yn, 0.392, 0.052)
    b_hi = _gauss_band(yn, 0.472, 0.055)
    b_th = _gauss_band(yn, 0.575, 0.075)
    b_kn = _gauss_band(yn, 0.690, 0.075)

    body_mask = _smoothstep(0.185, 0.228, yn)
    foot_taper = 1.0 - _smoothstep(0.740, 0.880, yn)
    active_mask = body_mask * foot_taper

    if view == "side":
        band_w = np.stack([b_sh, b_ch, b_wa, b_hi, b_th, b_kn], axis=0)
        vals = np.array(
            [
                1.0 + 0.55 * (ch_z - 1.0),
                ch_z,
                wa_z,
                hi_z,
                1.0 + 0.55 * (hi_z - 1.0),
                1.0 + 0.20 * (hi_z - 1.0),
            ],
            dtype=np.float32,
        )[:, None]
        w_sum = np.maximum(band_w.sum(axis=0), 1e-4)
        raw_sx = (band_w * vals).sum(axis=0) / np.maximum(w_sum, 1.0) + (
            1.0 - np.minimum(w_sum, 1.0)
        ) * 1.0
        sx_torso_1d = 1.0 + active_mask * (raw_sx - 1.0)

        cx_1d = _view_centerline_x(view, yn, w)
        x_out_2d = np.arange(w, dtype=np.float32)[None, :]
        u = x_out_2d - cx_1d[:, None]
        falloff = np.exp(-((np.abs(u) / (0.28 * w)) ** 4))
        sx_eff = 1.0 + falloff * (sx_torso_1d[:, None] - 1.0)
        x_src_2d = cx_1d[:, None] + u / sx_eff
    else:
        if view in ("left34", "right34", "three_quarter"):
            eff_ch = 0.70 * ch_x + 0.30 * ch_z
            eff_wa = 0.70 * wa_x + 0.30 * wa_z
            eff_hi = 0.70 * hi_x + 0.30 * hi_z
        else:
            eff_ch, eff_wa, eff_hi = ch_x, wa_x, hi_x

        band_w = np.stack([b_sh, b_ch, b_wa, b_hi, b_th, b_kn], axis=0)
        vals_torso = np.array(
            [
                sh_x,
                eff_ch,
                eff_wa,
                eff_hi,
                th_x,
                1.0 + 0.35 * (th_x - 1.0),
            ],
            dtype=np.float32,
        )[:, None]
        w_sum = np.maximum(band_w.sum(axis=0), 1e-4)
        raw_torso = (band_w * vals_torso).sum(axis=0) / np.maximum(w_sum, 1.0) + (
            1.0 - np.minimum(w_sum, 1.0)
        ) * 1.0
        sx_torso_1d = 1.0 + active_mask * (raw_torso - 1.0)

        arm_zone = _smoothstep(0.285, 0.335, yn) * (1.0 - _smoothstep(0.545, 0.595, yn))
        arm_pos_scale = np.maximum(sh_x, 1.0 + 0.65 * (sx_torso_1d - 1.0))
        arm_pos_scale = 1.0 + active_mask * (arm_pos_scale - 1.0)

        cx_1d = _view_centerline_x(view, yn, w)
        x_out_2d = np.arange(w, dtype=np.float32)[None, :]
        u = x_out_2d - cx_1d[:, None]
        abs_u = np.abs(u)

        r_torso = 0.095 * w * sx_torso_1d[:, None]
        r_arm_in = 0.118 * w * arm_pos_scale[:, None]
        r_arm_center = 0.145 * w

        w_arm = arm_zone[:, None] * _smoothstep(r_torso, np.maximum(r_arm_in, r_torso + 8.0), abs_u)
        u_src_torso = u / sx_torso_1d[:, None]

        sign_u = np.sign(u)
        arm_center_out = r_arm_center * arm_pos_scale[:, None]
        arm_s_eff = 1.0 + active_mask[:, None] * (arm_s - 1.0)
        u_src_arm = sign_u * (r_arm_center + (abs_u - arm_center_out) / arm_s_eff)

        u_src = u_src_torso * (1.0 - w_arm) + u_src_arm * w_arm
        x_src_2d = cx_1d[:, None] + u_src

    y_src_2d = np.broadcast_to(y_src_1d[:, None], (h, w))

    if use_scipy and HAS_SCIPY:
        out_ch = [
            _scipy_map_coordinates(arr[:, :, ch], [y_src_2d, x_src_2d], order=1, mode="nearest")
            for ch in range(3)
        ]
        warped = np.stack(out_ch, axis=2)
    else:
        warped = _bilinear_sample_numpy(arr, y_src_2d, x_src_2d)

    warped_u8 = np.clip(np.rint(warped), 0, 255).astype(np.uint8)
    warped_u8 = _harmonize_studio_bg(warped_u8, bg_color=bg_color)
    return Image.fromarray(warped_u8, mode="RGB")


def tight_crop_garment(
    image: Union[Image.Image, np.ndarray],
    target_max_dim: int = 640,
    margin_ratio: float = 0.06,
    bg_color: Tuple[int, int, int] = DEFAULT_BG_COLOR,
) -> Image.Image:
    """Trims empty studio margins around flat-lay garments and shoes, guarding cluttered photos."""
    pil_in = image if isinstance(image, Image.Image) else Image.fromarray(image)
    w, h = pil_in.size
    arr = np.asarray(pil_in)

    has_alpha = pil_in.mode in ("RGBA", "LA") and arr.ndim == 3 and arr.shape[-1] == 4 and int(arr[..., 3].min()) < 240
    if has_alpha:
        fg_mask = arr[..., 3] > 18
        rgb = arr[..., :3].astype(np.float32)
        alpha_f = (arr[..., 3:4].astype(np.float32)) / 255.0
        target = np.array(bg_color, dtype=np.float32)[None, None, :]
        rgb = rgb * alpha_f + target * (1.0 - alpha_f)
        pil_work = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")
    else:
        pil_work = pil_in.convert("RGB")
        rgb = np.asarray(pil_work, dtype=np.float32)

        bw_strip = max(4, min(10, min(w, h) // 40))
        border_px = np.concatenate(
            [
                rgb[:bw_strip, :, :].reshape(-1, 3),
                rgb[-bw_strip:, :, :].reshape(-1, 3),
                rgb[:, :bw_strip, :].reshape(-1, 3),
                rgb[:, -bw_strip:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(border_px, axis=0)
        border_dist = np.abs(border_px - bg_med).max(axis=1)
        p85_border = float(np.percentile(border_dist, 85))

        if p85_border > 26.0:
            scale = target_max_dim / float(max(w, h))
            if scale != 1.0:
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                return pil_work.resize(new_size, Image.Resampling.LANCZOS)
            return pil_work

        left_med = np.median(rgb[:, :bw_strip, :], axis=1, keepdims=True)
        right_med = np.median(rgb[:, -bw_strip:, :], axis=1, keepdims=True)
        row_bg = 0.5 * (left_med + right_med)

        dist_global = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)
        dist_row = np.linalg.norm(rgb - row_bg, axis=2)
        dist = np.minimum(dist_global, dist_row)

        thr = max(16.0, 2.5 * p85_border + 12.0)
        fg_mask = dist > thr

    ys_all, xs_all = np.where(fg_mask)
    if len(ys_all) == 0:
        scale = target_max_dim / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return pil_work.resize(new_size, Image.Resampling.LANCZOS)

    row_counts = fg_mask.sum(axis=1)
    col_counts = fg_mask.sum(axis=0)
    valid_rows = np.where(row_counts >= 3)[0]
    valid_cols = np.where(col_counts >= 3)[0]
    if len(valid_rows) == 0 or len(valid_cols) == 0:
        valid_rows, valid_cols = ys_all, xs_all

    y0, y1 = int(valid_rows.min()), int(valid_rows.max()) + 1
    x0, x1 = int(valid_cols.min()), int(valid_cols.max()) + 1

    box_max = max(x1 - x0, y1 - y0)
    pad = int(round(box_max * margin_ratio))

    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(w, x1 + pad)
    cy1 = min(h, y1 + pad)

    cropped = pil_work.crop((cx0, cy0, cx1, cy1))

    if not has_alpha:
        cropped_u8 = _harmonize_studio_bg(np.asarray(cropped, dtype=np.uint8), bg_color=bg_color, tol=14.0)
        cropped = Image.fromarray(cropped_u8, mode="RGB")

    cw, ch = cropped.size
    scale = target_max_dim / float(max(cw, ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    return cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
