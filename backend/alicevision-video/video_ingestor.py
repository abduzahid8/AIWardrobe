"""Adaptive video and base64 frame ingestion for AliceVision."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .models import ExtractedFrame, VideoInfo
except ImportError:
    from models import ExtractedFrame, VideoInfo

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".m4v", ".mkv", ".avi"}
_PTS_TIME_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")


def compute_adaptive_fps(
    duration_s: float,
    max_raw_frames: int = 180,
    min_fps: float = 1.5,
    max_fps: float = 3.0,
) -> float:
    """Compute adaptive sampling FPS in [min_fps, max_fps] scaled by duration.

    Short clips (<= 15s) sample at `max_fps` (3.0 fps) so rapid pans still yield
    dense frames; medium clips (15s..120s) taper smoothly toward `min_fps` (1.5 fps);
    and total expected frames are bounded by `max_raw_frames`.
    """
    if max_raw_frames < 1:
        raise ValueError("max_raw_frames must be >= 1")
    if duration_s <= 0.0:
        return float(max_fps)

    taper = min(1.0, max(0.0, (duration_s - 15.0) / 105.0))
    scaled_fps = max_fps - (max_fps - min_fps) * taper

    max_allowed_fps = max_raw_frames / duration_s
    if duration_s * scaled_fps > max_raw_frames:
        return max(0.1, min(scaled_fps, max_allowed_fps))
    return float(max(min_fps, min(max_fps, scaled_fps)))


def resize_frame_max_side(image_rgb: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """Downscale an RGB frame proportionally so max(height, width) <= max_side."""
    if image_rgb.ndim < 2:
        raise ValueError("Expected at least a 2D image array")
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return image_rgb

    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize image array to contiguous uint8 HxWx3 RGB."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = image
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def encode_rgb_to_jpeg_base64(image_rgb: np.ndarray, quality: int = 88) -> str:
    """Encode an HxWx3 RGB numpy array to a raw base64 JPEG string."""
    rgb = _ensure_rgb_uint8(image_rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to encode frame to JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_base64_to_rgb(b64_str: str) -> np.ndarray:
    """Decode a base64 or data-URI image string into an HxWx3 uint8 RGB array."""
    if not isinstance(b64_str, str) or not b64_str.strip():
        raise ValueError("Empty image base64 string")

    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    if not raw_bytes:
        raise ValueError("Decoded base64 image payload is empty")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # Fallback via Pillow (e.g., WebP/EXIF-oriented/HEIC builds)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            return np.ascontiguousarray(np.array(oriented, dtype=np.uint8))
    except Exception as exc:
        raise ValueError(f"Could not decode image bytes: {exc}") from exc


def _parse_fraction(value: Optional[str]) -> float:
    """Parse an ffprobe rational frame-rate string like '60000/1001'."""
    if not value:
        return 0.0
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _probe_with_ffprobe(path: Path) -> Optional[VideoInfo]:
    """Probe video stream metadata using ffprobe subprocess."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True)
        meta = json.loads(res.stdout or "{}")
    except Exception as exc:
        logger.debug("ffprobe failed for %s: %s", path, exc)
        return None

    streams = meta.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        return None

    fmt = meta.get("format") or {}
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = _parse_fraction(video_stream.get("avg_frame_rate")) or _parse_fraction(
        video_stream.get("r_frame_rate")
    )

    duration_s = 0.0
    for candidate in (video_stream.get("duration"), fmt.get("duration")):
        if candidate is not None:
            try:
                val = float(candidate)
                if val > 0:
                    duration_s = val
                    break
            except (TypeError, ValueError):
                pass

    nb_frames = 0
    if video_stream.get("nb_frames") is not None:
        try:
            nb_frames = int(video_stream["nb_frames"])
        except (TypeError, ValueError):
            nb_frames = 0

    if duration_s <= 0 and nb_frames > 0 and fps > 0:
        duration_s = nb_frames / fps
    if nb_frames <= 0 and duration_s > 0 and fps > 0:
        nb_frames = int(round(duration_s * fps))

    rotation = 0
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(tags["rotate"])
        except (TypeError, ValueError):
            rotation = 0
    for side in video_stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(side["rotation"])
                break
            except (TypeError, ValueError):
                pass

    if abs(rotation) in (90, 270) and width > 0 and height > 0:
        width, height = height, width

    return VideoInfo(
        path=str(path),
        duration_ms=max(0, int(round(duration_s * 1000.0))),
        width=width,
        height=height,
        fps=fps,
        total_frames=nb_frames,
        codec=str(video_stream.get("codec_name") or ""),
        rotation=rotation,
    )


def _probe_with_cv2(path: Path) -> VideoInfo:
    """Fallback metadata probe using cv2.VideoCapture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0:
            fps = 30.0
        duration_ms = int(round((total_frames / fps) * 1000.0)) if total_frames > 0 else 0
        return VideoInfo(
            path=str(path),
            duration_ms=max(0, duration_ms),
            width=width,
            height=height,
            fps=fps,
            total_frames=max(0, total_frames),
            codec="",
            rotation=0,
        )
    finally:
        cap.release()


def probe_video(video_path: Union[str, Path]) -> VideoInfo:
    """Inspect a video file via ffprobe subprocess with cv2.VideoCapture fallback."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Video file is empty: {path}")

    info = _probe_with_ffprobe(path)
    if info is not None and info.width > 0 and info.height > 0:
        return info
    return _probe_with_cv2(path)


def _parse_ppm_stream(buf: bytes) -> List[np.ndarray]:
    """Parse concatenated binary Netpbm P6 PPM frames into RGB uint8 arrays."""
    frames: List[np.ndarray] = []
    pos = 0
    total = len(buf)

    while pos < total:
        if buf[pos : pos + 2] != b"P6":
            raise ValueError(f"Unexpected PPM header at byte {pos}")
        pos += 2

        tokens: List[int] = []
        while len(tokens) < 3:
            while pos < total and buf[pos : pos + 1] in (b" ", b"\t", b"\r", b"\n"):
                pos += 1
            if pos < total and buf[pos : pos + 1] == b"#":
                nl = buf.find(b"\n", pos)
                if nl == -1:
                    raise ValueError("Unterminated PPM comment")
                pos = nl + 1
                continue
            start = pos
            while pos < total and buf[pos : pos + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
                pos += 1
            if start == pos:
                raise ValueError("Truncated PPM header")
            tokens.append(int(buf[start:pos]))

        width, height, maxval = tokens
        if maxval != 255 or width <= 0 or height <= 0:
            raise ValueError(f"Unsupported PPM geometry/maxval: {width}x{height} max={maxval}")

        # Single whitespace delimiter after maxval before raw RGB bytes
        if pos >= total:
            raise ValueError("Truncated PPM header before pixel data")
        pos += 1

        byte_len = width * height * 3
        if pos + byte_len > total:
            raise ValueError("Truncated PPM frame pixel buffer")

        arr = np.frombuffer(buf, dtype=np.uint8, count=byte_len, offset=pos).reshape(
            (height, width, 3)
        )
        frames.append(arr.copy())
        pos += byte_len

    return frames


def _decode_with_ffmpeg(
    path: Path,
    target_fps: Optional[float],
    max_raw_frames: int,
    max_side: int,
    encode_jpeg: bool,
) -> List[ExtractedFrame]:
    """Decode video frames via ffmpeg PPM pipe and parse exact showinfo timestamps."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not available")

    filters = []
    if target_fps is not None and target_fps > 0:
        filters.append(f"fps={target_fps:.6f}")
    if max_side > 0:
        filters.append(
            f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"
        )
    filters.append("showinfo")
    vf_arg = ",".join(filters)

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "info",
        "-nostdin",
        "-i",
        str(path),
        "-vf",
        vf_arg,
        "-frames:v",
        str(max_raw_frames),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-",
    ]

    proc = subprocess.run(cmd, capture_output=True, timeout=90, check=True)
    stderr_text = proc.stderr.decode("utf-8", errors="ignore")
    pts_times = [float(m.group(1)) for m in _PTS_TIME_RE.finditer(stderr_text)]
    rgb_frames = _parse_ppm_stream(proc.stdout)

    # Retry once without fps filter for ultra-short clips that yielded 0 frames
    if not rgb_frames and target_fps is not None:
        return _decode_with_ffmpeg(path, None, max_raw_frames, max_side, encode_jpeg)

    extracted: List[ExtractedFrame] = []
    fallback_step_ms = 1000.0 / (target_fps if target_fps and target_fps > 0 else 2.0)

    for idx, rgb in enumerate(rgb_frames):
        if idx < len(pts_times):
            ts_ms = max(0, int(round(pts_times[idx] * 1000.0)))
        else:
            ts_ms = int(round(idx * fallback_step_ms))

        # Safety guard if ffmpeg aspect filter still slightly exceeded max_side
        rgb_sized = resize_frame_max_side(rgb, max_side=max_side)
        b64 = encode_rgb_to_jpeg_base64(rgb_sized) if encode_jpeg else ""
        extracted.append(
            ExtractedFrame(
                frame_index=idx,
                timestamp_ms=ts_ms,
                image_rgb=rgb_sized,
                jpeg_base64=b64,
            )
        )

    return extracted


def _decode_with_cv2(
    path: Path,
    target_fps: float,
    max_raw_frames: int,
    max_side: int,
    encode_jpeg: bool,
) -> List[ExtractedFrame]:
    """Fallback sequential video decoder using cv2.VideoCapture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cv2.VideoCapture could not open video: {path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0:
            src_fps = 30.0

        step_s = 1.0 / max(0.1, target_fps)
        next_target_s = 0.0
        last_ts_ms = -1
        raw_idx = 0
        out_idx = 0
        extracted: List[ExtractedFrame] = []

        while len(extracted) < max_raw_frames:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            est_msec = (raw_idx / src_fps) * 1000.0
            ts_ms = int(round(pos_msec)) if pos_msec > last_ts_ms and pos_msec >= 0 else int(round(est_msec))
            if ts_ms <= last_ts_ms and raw_idx > 0:
                ts_ms = int(round(est_msec))
            last_ts_ms = max(last_ts_ms, ts_ms)

            if (ts_ms / 1000.0) + 1e-4 >= next_target_s or raw_idx == 0:
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                rgb = resize_frame_max_side(rgb, max_side=max_side)
                b64 = encode_rgb_to_jpeg_base64(rgb) if encode_jpeg else ""
                extracted.append(
                    ExtractedFrame(
                        frame_index=out_idx,
                        timestamp_ms=max(0, ts_ms),
                        image_rgb=rgb,
                        jpeg_base64=b64,
                    )
                )
                out_idx += 1
                while next_target_s <= (ts_ms / 1000.0) + 1e-4:
                    next_target_s += step_s

            raw_idx += 1

        return extracted
    finally:
        cap.release()


def ingest_video(
    video_path: Union[str, Path],
    max_raw_frames: int = 180,
    max_side: int = 1280,
    min_fps: float = 1.5,
    max_fps: float = 3.0,
    encode_jpeg: bool = True,
    prefer_ffmpeg: bool = True,
) -> List[ExtractedFrame]:
    """Decode a video file (.mp4, .mov HEVC/H.264, .webm) into ExtractedFrame objects."""
    if max_raw_frames < 1:
        raise ValueError("max_raw_frames must be >= 1")

    info = probe_video(video_path)
    duration_s = info.duration_ms / 1000.0 if info.duration_ms > 0 else 0.0
    target_fps = compute_adaptive_fps(
        duration_s=duration_s,
        max_raw_frames=max_raw_frames,
        min_fps=min_fps,
        max_fps=max_fps,
    )

    path = Path(video_path)
    if prefer_ffmpeg and shutil.which("ffmpeg"):
        try:
            frames = _decode_with_ffmpeg(
                path=path,
                target_fps=target_fps,
                max_raw_frames=max_raw_frames,
                max_side=max_side,
                encode_jpeg=encode_jpeg,
            )
            if frames:
                return frames
        except Exception as exc:
            logger.warning("ffmpeg decode failed for %s (%s); falling back to cv2", path, exc)

    frames = _decode_with_cv2(
        path=path,
        target_fps=target_fps,
        max_raw_frames=max_raw_frames,
        max_side=max_side,
        encode_jpeg=encode_jpeg,
    )
    if not frames:
        raise ValueError(f"Decoded 0 frames from video: {path}")
    return frames


def ingest_base64_frames(
    frames_base64: Sequence[str],
    timestamps_ms: Optional[Sequence[int]] = None,
    max_raw_frames: int = 180,
    max_side: int = 1280,
    reencode_jpeg: bool = True,
) -> List[ExtractedFrame]:
    """Decode base64 image frames and optional timestamps into ExtractedFrame objects."""
    if max_raw_frames < 1:
        raise ValueError("max_raw_frames must be >= 1")
    if not frames_base64:
        return []
    if timestamps_ms is not None and len(timestamps_ms) != len(frames_base64):
        raise ValueError(
            f"timestamps_ms length ({len(timestamps_ms)}) must match frames_base64 length ({len(frames_base64)})"
        )

    total = len(frames_base64)
    if total > max_raw_frames:
        indices = np.linspace(0, total - 1, num=max_raw_frames, dtype=int).tolist()
    else:
        indices = list(range(total))

    extracted: List[ExtractedFrame] = []
    for out_idx, src_idx in enumerate(indices):
        raw_b64 = frames_base64[src_idx]
        rgb = decode_base64_to_rgb(raw_b64)
        resized = resize_frame_max_side(rgb, max_side=max_side)

        if reencode_jpeg or resized is not rgb:
            jpeg_b64 = encode_rgb_to_jpeg_base64(resized)
        else:
            stripped = raw_b64.strip()
            jpeg_b64 = stripped.split(",", 1)[1] if stripped.startswith("data:") and "," in stripped else stripped

        ts_ms = int(timestamps_ms[src_idx]) if timestamps_ms is not None else out_idx * 500
        if ts_ms < 0:
            raise ValueError(f"Timestamp must be non-negative, got {ts_ms}")

        extracted.append(
            ExtractedFrame(
                frame_index=src_idx,
                timestamp_ms=ts_ms,
                image_rgb=resized,
                jpeg_base64=jpeg_b64,
            )
        )

    return extracted


class VideoIngestor:
    """Configurable wrapper around video and base64 frame ingestion."""

    def __init__(
        self,
        max_raw_frames: int = 180,
        max_side: int = 1280,
        min_fps: float = 1.5,
        max_fps: float = 3.0,
        prefer_ffmpeg: bool = True,
    ) -> None:
        self.max_raw_frames = max_raw_frames
        self.max_side = max_side
        self.min_fps = min_fps
        self.max_fps = max_fps
        self.prefer_ffmpeg = prefer_ffmpeg

    def probe(self, video_path: Union[str, Path]) -> VideoInfo:
        return probe_video(video_path)

    def ingest_file(self, video_path: Union[str, Path], encode_jpeg: bool = True) -> List[ExtractedFrame]:
        return ingest_video(
            video_path=video_path,
            max_raw_frames=self.max_raw_frames,
            max_side=self.max_side,
            min_fps=self.min_fps,
            max_fps=self.max_fps,
            encode_jpeg=encode_jpeg,
            prefer_ffmpeg=self.prefer_ffmpeg,
        )

    def ingest_base64(
        self,
        frames_base64: Sequence[str],
        timestamps_ms: Optional[Sequence[int]] = None,
        reencode_jpeg: bool = True,
    ) -> List[ExtractedFrame]:
        return ingest_base64_frames(
            frames_base64=frames_base64,
            timestamps_ms=timestamps_ms,
            max_raw_frames=self.max_raw_frames,
            max_side=self.max_side,
            reencode_jpeg=reencode_jpeg,
        )
