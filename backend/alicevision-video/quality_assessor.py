"""Image quality, sharpness, directional blur, dHash, and spatial HSV assessment."""

from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence, Tuple

import cv2
import numpy as np

try:
    from .models import ExtractedFrame, QualityMetrics
except ImportError:
    from models import ExtractedFrame, QualityMetrics


def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Ensure image is HxWx3 uint8 RGB."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = image
    else:
        raise ValueError(f"Expected 2D or 3/4-channel image, got shape {image.shape}")

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _to_gray(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB/RGBA/gray image array to uint8 grayscale."""
    if image_rgb.ndim == 2:
        gray = image_rgb
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return gray
    rgb = _to_rgb_uint8(image_rgb)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _resize_proxy_gray(gray: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Downscale grayscale image proportionally to max_side for resolution-invariant scoring."""
    h, w = gray.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return gray
    scale = max_side / float(longest)
    new_w = max(8, int(round(w * scale)))
    new_h = max(8, int(round(h * scale)))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit (when hash_size=8) perceptual difference hash as hex string."""
    if hash_size <= 0:
        raise ValueError("hash_size must be >= 1")
    gray = _to_gray(image_rgb)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]

    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    hex_digits = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_digits}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute Hamming distance between two hex perceptual hashes."""
    if not hash_a or not hash_b:
        return 64
    xor_val = int(hash_a, 16) ^ int(hash_b, 16)
    return bin(xor_val).count("1")


def compute_spatial_hsv_hist(
    image_rgb: np.ndarray,
    grid: Tuple[int, int] = (2, 3),
    h_bins: int = 12,
    s_bins: int = 4,
    v_bins: int = 8,
) -> List[float]:
    """Compute an L2-normalized spatial-zone HS+V histogram (default 2 rows x 3 pan cols)."""
    rgb = _to_rgb_uint8(image_rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_img, w_img = hsv.shape[:2]
    rows, cols = grid
    if rows < 1 or cols < 1:
        raise ValueError("grid dimensions must be >= 1")

    zone_hists: List[np.ndarray] = []
    for r in range(rows):
        y0 = (r * h_img) // rows
        y1 = ((r + 1) * h_img) // rows
        for c in range(cols):
            x0 = (c * w_img) // cols
            x1 = ((c + 1) * w_img) // cols
            patch = hsv[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
            hs_hist = cv2.calcHist(
                [patch],
                [0, 1],
                None,
                [h_bins, s_bins],
                [0, 180, 0, 256],
            ).flatten()
            hs_sum = float(np.sum(hs_hist))
            if hs_sum > 0:
                hs_hist = hs_hist / hs_sum

            v_hist = cv2.calcHist(
                [patch],
                [2],
                None,
                [v_bins],
                [0, 256],
            ).flatten()
            v_sum = float(np.sum(v_hist))
            if v_sum > 0:
                v_hist = v_hist / v_sum

            zone_hists.append(hs_hist * 0.85)
            zone_hists.append(v_hist * 0.45)

    combined = np.concatenate(zone_hists).astype(np.float64)
    norm = float(np.linalg.norm(combined))
    if norm > 1e-12:
        combined = combined / norm
    return [float(x) for x in combined]


def spatial_hist_cosine_similarity(hist_a: Sequence[float], hist_b: Sequence[float]) -> float:
    """Compute cosine similarity in [0, 1] between two normalized spatial HSV histograms."""
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return 0.0
    a = np.asarray(hist_a, dtype=np.float64)
    b = np.asarray(hist_b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


class QualityAssessor:
    """Assess frame sharpness, directional motion blur, exposure, dHash, and spatial HSV."""

    def __init__(
        self,
        sharpness_weight: float = 0.45,
        blur_weight: float = 0.35,
        brightness_weight: float = 0.20,
        reblur_kernel: int = 7,
        proxy_max_side: int = 640,
    ) -> None:
        self.sharpness_weight = sharpness_weight
        self.blur_weight = blur_weight
        self.brightness_weight = brightness_weight
        self.reblur_kernel = reblur_kernel
        self.proxy_max_side = proxy_max_side

    def compute_sharpness(self, image_rgb: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute normalized sharpness score plus raw Laplacian, Tenengrad, and FFT metrics.

        Returns:
            (sharpness_score, laplacian_var, tenengrad_score, spectral_sharpness)
        """
        gray = _to_gray(image_rgb)
        if gray.size < 16 or float(np.std(gray)) < 1.5:
            return 0.0, 0.0, 0.0, 0.0

        proxy = _resize_proxy_gray(gray, self.proxy_max_side)
        proxy_f = proxy.astype(np.float64)
        lap_var = float(cv2.Laplacian(proxy_f, cv2.CV_64F).var())

        gx = cv2.Sobel(proxy_f, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(proxy_f, cv2.CV_64F, 0, 1, ksize=3)
        grad_sq = gx * gx + gy * gy
        tenengrad_mean = float(np.mean(grad_sq))
        tenengrad_p95 = float(np.percentile(grad_sq, 95))

        spectral = self._compute_spectral_sharpness(proxy)

        lap_norm = lap_var / (lap_var + 180.0)
        ten_mean_norm = tenengrad_mean / (tenengrad_mean + 900.0)
        ten_p95_norm = tenengrad_p95 / (tenengrad_p95 + 4500.0)
        ten_norm = 0.45 * ten_mean_norm + 0.55 * ten_p95_norm

        sharpness_score = float(np.clip(0.50 * lap_norm + 0.50 * ten_norm, 0.0, 1.0))
        return sharpness_score, lap_var, tenengrad_mean, spectral

    def _compute_spectral_sharpness(self, gray: np.ndarray) -> float:
        """Compute radial high-frequency FFT energy ratio on resized 256x256 grayscale."""
        small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        fft = np.fft.fft2(small)
        mag = np.log1p(np.abs(np.fft.fftshift(fft)))

        h, w = mag.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        r_max = float(np.sqrt(cx * cx + cy * cy))
        weights = r / max(r_max, 1.0)
        total_mag = float(np.sum(mag)) + 1e-10
        ratio = float(np.sum(mag * weights)) / total_mag
        return float(np.clip(ratio / 0.55, 0.0, 1.0))

    def _compute_fft_blur(self, gray: np.ndarray) -> float:
        """Estimate blur via directional & radial FFT high-frequency rolloff."""
        small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        fft = np.fft.fft2(small)
        mag = np.log1p(np.abs(np.fft.fftshift(fft)))
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        r_max = float(np.sqrt(cx * cx + cy * cy))

        high = float(np.mean(mag[r > 0.78 * r_max]))
        mid = float(np.mean(mag[(r > 0.28 * r_max) & (r < 0.68 * r_max)]))
        low = float(np.mean(mag[r < 0.18 * r_max]))

        texture = mid / (low + 1e-8)
        ratio = high / (mid + 1e-8)
        adaptive_thresh = max(0.14, 0.08 * texture)
        radial_blur = float(np.clip(1.0 - ratio / adaptive_thresh, 0.0, 1.0))

        # Directional frequency band rolloff catches 1D whip blur along fx or fy
        h_outer = float(np.mean(mag[cy - 32 : cy + 32, np.r_[0:45, 211:256]]))
        v_outer = float(np.mean(mag[np.r_[0:45, 211:256], cx - 32 : cx + 32]))
        mid_box = float(np.mean(mag[cy - 64 : cy + 64, cx - 64 : cx + 64])) + 1e-8
        dir_ratio = min(h_outer, v_outer) / mid_box
        dir_blur = float(np.clip((0.86 - dir_ratio) / 0.30, 0.0, 1.0))

        return float(np.clip(max(radial_blur, 0.65 * dir_blur), 0.0, 1.0))

    def compute_motion_blur(self, image_rgb: np.ndarray) -> Tuple[float, float]:
        """Estimate directional motion blur in [0, 1] and directional anisotropy.

        Combines directional Crete re-blur variation decay (on active gradient axes)
        with FFT radial frequency rolloff so horizontal/vertical whip-pan frames
        score high blur while sharp striped or solid fabrics remain low blur.
        """
        gray = _to_gray(image_rgb)
        if gray.size < 64 or float(np.std(gray)) < 2.0:
            return 1.0, 0.0

        proxy = _resize_proxy_gray(gray, self.proxy_max_side)
        h, w = proxy.shape[:2]
        g = proxy.astype(np.float32)
        k = max(5, min(self.reblur_kernel, min(h, w) // 4 | 1))

        # Horizontal variation decay under horizontal 1D motion re-blur
        bh = cv2.blur(g, (k, 1))
        dh_orig = np.abs(g[:, 1:] - g[:, :-1])
        dh_blur = np.abs(bh[:, 1:] - bh[:, :-1])
        vh = np.maximum(0.0, dh_orig - dh_blur)
        sum_dh = float(np.sum(dh_orig))

        # Vertical variation decay under vertical 1D motion re-blur
        bv = cv2.blur(g, (1, k))
        dv_orig = np.abs(g[1:, :] - g[:-1, :])
        dv_blur = np.abs(bv[1:, :] - bv[:-1, :])
        vv = np.maximum(0.0, dv_orig - dv_blur)
        sum_dv = float(np.sum(dv_orig))

        min_edge_energy = 0.35 * float(g.size)
        if sum_dh < min_edge_energy and sum_dv < min_edge_energy:
            return 1.0, 0.0

        norm_cap = 0.72
        blur_h = float(np.clip(1.0 - (float(np.sum(vh)) / max(sum_dh, 1e-6)) / norm_cap, 0.0, 1.0))
        blur_v = float(np.clip(1.0 - (float(np.sum(vv)) / max(sum_dv, 1e-6)) / norm_cap, 0.0, 1.0))

        # Only treat an axis as active if it carries non-trivial absolute edge energy
        # (use an absolute floor rather than 20% of the orthogonal axis, because strong
        # directional whip blur reduces edge energy along the smear direction)
        max_sum = max(sum_dh, sum_dv, 1e-6)
        axis_floor = max(min_edge_energy, 0.02 * max_sum)
        active_blurs = []
        if sum_dh >= axis_floor:
            active_blurs.append(blur_h)
        if sum_dv >= axis_floor:
            active_blurs.append(blur_v)

        dominant_blur = max(active_blurs) if active_blurs else min(blur_h, blur_v)
        mean_active = float(np.mean(active_blurs)) if active_blurs else dominant_blur
        anisotropy = (
            abs(blur_h - blur_v)
            if (sum_dh >= axis_floor and sum_dv >= axis_floor)
            else 0.0
        )

        crete_score = 0.90 * dominant_blur + 0.10 * mean_active
        fft_blur = self._compute_fft_blur(proxy)
        directional_boost = 0.35 * anisotropy if dominant_blur >= 0.25 else 0.0
        motion_blur_score = float(
            np.clip(0.82 * crete_score + 0.18 * fft_blur + directional_boost, 0.0, 1.0)
        )
        return motion_blur_score, float(anisotropy)

    def compute_brightness_balance(self, image_rgb: np.ndarray) -> Tuple[float, float, float]:
        """Assess exposure/brightness balance in [0, 1] using LAB lightness.

        Distinguishes well-lit garments on dark/white backdrops (high contrast `std_l`)
        from truly dead, blank, or washed-out frames.
        """
        rgb = _to_rgb_uint8(image_rgb)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_norm = lab[:, :, 0].astype(np.float32) / 255.0

        mean_l = float(np.mean(l_norm))
        std_l = float(np.std(l_norm))

        overexposed = float(np.mean(l_norm > 0.97))
        underexposed = float(np.mean(l_norm < 0.04))
        clip_fraction = overexposed + underexposed

        if 0.28 <= mean_l <= 0.72:
            exposure_target = 1.0
        elif mean_l < 0.28:
            exposure_target = max(0.0, mean_l / 0.28)
        else:
            exposure_target = max(0.0, (1.0 - mean_l) / 0.28)

        # Contrast / information factor suppresses flat black/white transition frames
        dynamic_range_ok = min(1.0, std_l / 0.12)
        contrast_richness = min(1.0, std_l / 0.24)

        # Allow dark/white backdrops when subject foreground contrast is rich
        exposure_mix = 0.60 * exposure_target + 0.40 * contrast_richness
        extreme_clip_penalty = 1.0 if clip_fraction <= 0.88 else max(0.0, (0.99 - clip_fraction) / 0.11)

        brightness_score = float(
            np.clip(exposure_mix * dynamic_range_ok * extreme_clip_penalty, 0.0, 1.0)
        )
        return brightness_score, mean_l, clip_fraction

    def compute_centering(self, image_rgb: np.ndarray) -> float:
        """Estimate subject centering in [0, 1] for optional legacy compatibility."""
        gray = _resize_proxy_gray(_to_gray(image_rgb), 320)
        edges = cv2.Canny(gray, 50, 150)
        ys, xs = np.where(edges > 0)
        if len(xs) == 0:
            return 0.5
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        h, w = gray.shape[:2]
        dist = float(np.hypot(cx - w / 2.0, cy - h / 2.0))
        max_dist = float(np.hypot(w / 2.0, h / 2.0))
        return float(np.clip(1.0 - dist / max(max_dist, 1.0), 0.0, 1.0))

    def score_image(self, image_rgb: np.ndarray) -> QualityMetrics:
        """Compute full quality assessment metrics for a single RGB image."""
        rgb = _to_rgb_uint8(image_rgb)
        sharpness_score, lap_var, tenengrad_score, spectral = self.compute_sharpness(rgb)
        motion_blur_score, anisotropy = self.compute_motion_blur(rgb)
        brightness_score, brightness_mean, exposure_clipping = self.compute_brightness_balance(rgb)
        dhash = compute_dhash(rgb)
        spatial_hist = compute_spatial_hsv_hist(rgb)

        raw_quality = (
            self.sharpness_weight * sharpness_score
            + self.blur_weight * (1.0 - motion_blur_score)
            + self.brightness_weight * brightness_score
        )
        if brightness_score < 0.08:
            raw_quality *= brightness_score / 0.08

        quality_score = float(np.clip(raw_quality, 0.0, 1.0))

        return QualityMetrics(
            laplacian_var=lap_var,
            tenengrad_score=tenengrad_score,
            spectral_sharpness=spectral,
            sharpness_score=sharpness_score,
            motion_blur_score=motion_blur_score,
            directional_anisotropy=anisotropy,
            brightness_mean=brightness_mean,
            exposure_clipping=exposure_clipping,
            brightness_score=brightness_score,
            quality_score=quality_score,
            dhash=dhash,
            spatial_hsv_hist=spatial_hist,
        )

    def assess_frame(self, frame: ExtractedFrame) -> Tuple[ExtractedFrame, QualityMetrics]:
        """Score an ExtractedFrame and return an updated ExtractedFrame + QualityMetrics."""
        metrics = self.score_image(frame.image_rgb)
        updated = replace(
            frame,
            sharpness_score=metrics.sharpness_score,
            motion_blur_score=metrics.motion_blur_score,
            brightness_score=metrics.brightness_score,
            quality_score=metrics.quality_score,
            dhash=metrics.dhash,
        )
        return updated, metrics

    def score_frames(self, frames: Sequence[ExtractedFrame]) -> List[ExtractedFrame]:
        """Populate quality scores and dHash across a sequence of ExtractedFrame objects."""
        return [self.assess_frame(frame)[0] for frame in frames]


def assess_image_quality(image_rgb: np.ndarray) -> QualityMetrics:
    """Assess image quality metrics using default QualityAssessor settings."""
    return QualityAssessor().score_image(image_rgb)


def assess_extracted_frames(frames: Sequence[ExtractedFrame]) -> List[ExtractedFrame]:
    """Score a sequence of ExtractedFrame instances and return updated copies."""
    return QualityAssessor().score_frames(frames)
