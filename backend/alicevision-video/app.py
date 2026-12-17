"""FastAPI microservice for single-video wardrobe digitization and legacy CV routes.

Exposes:
  - GET  /health
  - POST /digitize-video    (multipart upload OR JSON {"videoPath": ...})
  - POST /digitize-frames   (JSON {"frames": [...], "timestampsMs": [...]})
  - POST /keyframe          (backward-compatible for backend/api/routes/alicevision.js)
  - POST /segment           (backward-compatible for backend/api/routes/alicevision.js)
  - POST /lighting          (backward-compatible for backend/api/routes/alicevision.js)
  - POST /process           (backward-compatible for both frames[] and single image)
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

try:
    from .pipeline import WardrobeVideoPipeline, load_sibling_module
except ImportError:
    from pipeline import WardrobeVideoPipeline, load_sibling_module

logger = logging.getLogger("alicevision-video")

ALLOWED_MODES = {"auto", "hybrid", "vlm", "local"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}


class DigitizeFramesRequest(BaseModel):
    frames: list[str] = Field(..., min_length=1, max_length=180)
    timestampsMs: Optional[list[int]] = Field(default=None)
    mode: str = Field(default="auto")
    maxKeyframes: int = Field(default=24, ge=1, le=36)
    useGroundingDino: bool = Field(default=False)
    preferRembg: bool = Field(default=True)
    includeKeyframeImages: bool = Field(default=False)

    @field_validator("frames")
    @classmethod
    def _validate_frames(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("frames must be non-empty")
        for idx, frame in enumerate(value):
            if not isinstance(frame, str) or not frame.strip():
                raise ValueError(f"frames[{idx}] must be a non-empty base64 string")
        return value

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        norm = (value or "auto").strip().lower()
        if norm not in ALLOWED_MODES:
            raise ValueError(f"mode must be one of {sorted(ALLOWED_MODES)}")
        return norm


class KeyframeRequest(BaseModel):
    frames: list[str] = Field(..., min_length=1)
    sharpness_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    blur_penalty: float = Field(default=0.3, ge=0.0, le=1.0)
    centering_weight: float = Field(default=0.2, ge=0.0, le=1.0)


class SegmentationRequest(BaseModel):
    image: str = Field(..., min_length=1)
    add_white_background: bool = Field(default=True)
    use_advanced: bool = Field(default=False)


class LightingRequest(BaseModel):
    image: str = Field(..., min_length=1)
    target_brightness: float = Field(default=0.55, ge=0.05, le=0.95)
    target_temperature: float = Field(default=6000.0, ge=3000.0, le=10000.0)
    add_vignette: bool = Field(default=False)


class ProcessRequest(BaseModel):
    frames: Optional[list[str]] = Field(default=None)
    image: Optional[str] = Field(default=None)
    mode: str = Field(default="clean")
    add_white_background: bool = Field(default=True)
    normalize_lighting: bool = Field(default=True)
    target_brightness: float = Field(default=0.55, ge=0.05, le=0.95)
    target_temperature: float = Field(default=6000.0, ge=3000.0, le=10000.0)
    use_advanced_segmentation: bool = Field(default=True)
    generate_description: bool = Field(default=False)


def _decode_b64_rgb_fallback(b64_str: str) -> np.ndarray:
    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image data")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_rgb_b64_fallback(rgb: np.ndarray, fmt: str = "jpeg") -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ext = ".png" if fmt == "png" else ".jpg"
    params = [] if fmt == "png" else [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise ValueError("Failed to encode image")
    mime = "image/png" if fmt == "png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _decode_rgb(b64_str: str) -> np.ndarray:
    try:
        mod = load_sibling_module("video_ingestor")
        return mod.decode_base64_to_rgb(b64_str)
    except Exception:
        return _decode_b64_rgb_fallback(b64_str)


def _get_pipeline(
    app_instance: FastAPI,
    *,
    mode: str = "auto",
    max_keyframes: int = 24,
    use_grounding_dino: bool = False,
    prefer_rembg: bool = True,
) -> WardrobeVideoPipeline:
    factory = getattr(app_instance.state, "pipeline_factory", None)
    if callable(factory):
        return factory(
            mode=mode,
            max_keyframes=max_keyframes,
            use_grounding_dino=use_grounding_dino,
            prefer_rembg=prefer_rembg,
        )
    return WardrobeVideoPipeline(
        mode=mode,
        max_keyframes=max_keyframes,
        use_grounding_dino=use_grounding_dino,
        prefer_rembg=prefer_rembg,
    )


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def create_app(pipeline_factory: Optional[Any] = None) -> FastAPI:
    """Create the FastAPI application with optional test pipeline injection."""
    application = FastAPI(
        title="AliceVision Video Digitizer",
        description="Single-video closet digitization, pan-aware tracking, and garment cutout microservice",
        version="4.0.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.pipeline_factory = pipeline_factory

    @application.get("/health")
    async def health() -> dict[str, Any]:
        has_vlm = bool(os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN"))
        return {
            "status": "ok",
            "service": "alicevision-video",
            "version": "4.0.0",
            "mode": "hybrid" if has_vlm else "local",
            "capabilities": {
                "vlmConfigured": has_vlm,
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "ffprobe": shutil.which("ffprobe") is not None,
                "rembg": importlib.util.find_spec("rembg") is not None,
                "ultralytics": importlib.util.find_spec("ultralytics") is not None,
            },
            "endpoints": [
                "/health",
                "/digitize-video",
                "/digitize-frames",
                "/keyframe",
                "/segment",
                "/lighting",
                "/process",
            ],
        }

    @application.post("/digitize-frames")
    async def digitize_frames_endpoint(payload: DigitizeFramesRequest) -> dict[str, Any]:
        if payload.timestampsMs is not None and len(payload.timestampsMs) != len(payload.frames):
            raise HTTPException(
                status_code=400,
                detail="timestampsMs length must match frames length",
            )
        if payload.timestampsMs is not None and any(t < 0 for t in payload.timestampsMs):
            raise HTTPException(status_code=400, detail="timestampsMs values must be non-negative")

        pipe = _get_pipeline(
            application,
            mode=payload.mode,
            max_keyframes=payload.maxKeyframes,
            use_grounding_dino=payload.useGroundingDino,
            prefer_rembg=payload.preferRembg,
        )
        try:
            result = await run_in_threadpool(
                pipe.digitize_frames,
                payload.frames,
                payload.timestampsMs,
                payload.mode,
                payload.maxKeyframes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("digitize-frames failed")
            raise HTTPException(status_code=500, detail=f"Digitization failed: {exc}") from exc

        return result.to_api_dict(include_keyframe_images=payload.includeKeyframeImages)

    @application.post("/digitize-video")
    async def digitize_video_endpoint(request: Request) -> dict[str, Any]:
        content_type = (request.headers.get("content-type") or "").lower()
        temp_path: Optional[Path] = None

        try:
            if "multipart/form-data" in content_type:
                form = await request.form()
                upload = form.get("video") or form.get("file")
                if upload is None or not hasattr(upload, "read"):
                    raise HTTPException(status_code=400, detail="Multipart upload requires a 'video' or 'file' field")

                mode = str(form.get("mode") or "auto").strip().lower()
                if mode not in ALLOWED_MODES:
                    raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'")

                raw_max_kf = form.get("maxKeyframes") or form.get("max_keyframes") or 24
                try:
                    max_kf = max(1, min(36, int(raw_max_kf)))
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="Invalid maxKeyframes integer") from exc

                use_dino = _parse_bool(form.get("useGroundingDino") or form.get("use_grounding_dino"), False)
                prefer_rembg = _parse_bool(form.get("preferRembg") or form.get("prefer_rembg"), True)
                include_kf = _parse_bool(form.get("includeKeyframeImages"), False)

                filename = getattr(upload, "filename", None) or "upload.mp4"
                suffix = Path(filename).suffix.lower()
                if suffix not in ALLOWED_VIDEO_EXTS:
                    suffix = ".mp4"

                content = await upload.read()
                if not content:
                    raise HTTPException(status_code=400, detail="Uploaded video file is empty")

                fd, tmp_name = tempfile.mkstemp(prefix="alicevision_", suffix=suffix)
                os.close(fd)
                temp_path = Path(tmp_name)
                temp_path.write_bytes(content)
                video_target = str(temp_path)
            else:
                try:
                    body = await request.json()
                except Exception as exc:
                    raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

                if not isinstance(body, dict):
                    raise HTTPException(status_code=400, detail="JSON body must be an object")

                video_path = body.get("videoPath") or body.get("video_path")
                if not isinstance(video_path, str) or not video_path.strip():
                    raise HTTPException(status_code=400, detail="videoPath is required for JSON requests")
                if "\x00" in video_path:
                    raise HTTPException(status_code=400, detail="Invalid videoPath")

                candidate = Path(video_path.strip())
                if not candidate.is_file():
                    raise HTTPException(status_code=404, detail=f"Video file not found: {video_path}")

                mode = str(body.get("mode") or "auto").strip().lower()
                if mode not in ALLOWED_MODES:
                    raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'")

                raw_max_kf = body.get("maxKeyframes") or body.get("max_keyframes") or 24
                try:
                    max_kf = max(1, min(36, int(raw_max_kf)))
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="Invalid maxKeyframes integer") from exc

                use_dino = _parse_bool(body.get("useGroundingDino") or body.get("use_grounding_dino"), False)
                prefer_rembg = _parse_bool(body.get("preferRembg") or body.get("prefer_rembg"), True)
                include_kf = _parse_bool(body.get("includeKeyframeImages"), False)
                video_target = str(candidate)

            pipe = _get_pipeline(
                application,
                mode=mode,
                max_keyframes=max_kf,
                use_grounding_dino=use_dino,
                prefer_rembg=prefer_rembg,
            )
            result = await run_in_threadpool(pipe.digitize_video, video_target, mode, max_kf)
            return result.to_api_dict(include_keyframe_images=include_kf)
        except HTTPException:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("digitize-video failed")
            raise HTTPException(status_code=500, detail=f"Video digitization failed: {exc}") from exc
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Backward-compatible endpoints for backend/api/routes/alicevision.js
    # ------------------------------------------------------------------

    @application.post("/keyframe")
    async def keyframe_endpoint(payload: KeyframeRequest) -> dict[str, Any]:
        def _score_frames() -> dict[str, Any]:
            qa_mod = None
            try:
                qa_mod = load_sibling_module("quality_assessor")
            except Exception:
                qa_mod = None

            scored: list[dict[str, float | int]] = []
            for idx, frame_b64 in enumerate(payload.frames):
                try:
                    rgb = _decode_rgb(frame_b64)
                except Exception:
                    continue
                if qa_mod is not None and hasattr(qa_mod, "assess_image_quality"):
                    qm = qa_mod.assess_image_quality(rgb)
                    sharp = float(qm.sharpness_score)
                    bright = float(qm.brightness_score)
                    blur = float(qm.motion_blur_score)
                else:
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    sharp = float(min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 600.0))
                    mean_l = float(gray.mean()) / 255.0
                    bright = 1.0 if 0.35 <= mean_l <= 0.65 else max(0.0, 1.0 - abs(mean_l - 0.5) * 2.0)
                    blur = max(0.0, 1.0 - sharp)
                total = (
                    sharp * payload.sharpness_weight
                    + bright * max(0.0, 1.0 - payload.sharpness_weight - payload.blur_penalty)
                    - blur * payload.blur_penalty
                )
                scored.append(
                    {
                        "index": idx,
                        "sharpness": sharp,
                        "brightness": bright,
                        "motionBlur": blur,
                        "total": total,
                    }
                )

            if not scored:
                raise HTTPException(status_code=400, detail="No valid frames decoded")

            best = max(scored, key=lambda s: float(s["total"]))
            return {
                "success": True,
                "bestFrameIndex": int(best["index"]),
                "scores": {
                    "sharpness": round(float(best["sharpness"]), 4),
                    "brightness": round(float(best["brightness"]), 4),
                    "motionBlur": round(float(best["motionBlur"]), 4),
                    "totalScore": round(float(best["total"]), 4),
                },
                "totalFramesAnalyzed": len(scored),
            }

        return await run_in_threadpool(_score_frames)

    @application.post("/segment")
    async def segment_endpoint(payload: SegmentationRequest) -> dict[str, Any]:
        def _run_segment() -> dict[str, Any]:
            t0 = time.perf_counter()
            seg_mod = load_sibling_module("segmenter")
            seg = seg_mod.segment_full_image(
                payload.image,
                add_white_background=payload.add_white_background,
            )

            items: list[dict[str, Any]] = []
            if payload.use_advanced:
                try:
                    det_mod = load_sibling_module("garment_detector")
                    rgb = _decode_rgb(payload.image)
                    dets = det_mod.GarmentDetector(mode="local").detect_frame(rgb, frame_index=0)
                    for d in dets:
                        items.append(
                            {
                                "category": d.category,
                                "section": d.section,
                                "specificType": d.specific_type,
                                "color": d.color,
                                "colorHex": d.color_hex,
                                "confidence": round(float(d.confidence), 4),
                                "bbox": [round(float(v), 4) for v in d.bbox],
                            }
                        )
                except Exception as exc:
                    logger.warning("Local garment item detection skipped in /segment: %s", exc)

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            img_out = seg.get("image") or seg.get("cutout") or ""
            return {
                "success": True,
                "image": img_out,
                "segmentedImage": img_out,
                "cutout": seg.get("cutout") or img_out,
                "confidence": float(seg.get("confidence", 0.8)),
                "items": items,
                "itemCount": len(items),
                "hasTransparency": bool(seg.get("transparent", not payload.add_white_background)),
                "dimensions": seg.get("dimensions", {}),
                "processingTimeMs": elapsed_ms,
            }

        try:
            return await run_in_threadpool(_run_segment)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/lighting")
    async def lighting_endpoint(payload: LightingRequest) -> dict[str, Any]:
        def _run_lighting() -> dict[str, Any]:
            seg_mod = load_sibling_module("segmenter")
            res = seg_mod.normalize_lighting_from_base64(
                payload.image,
                target_brightness=payload.target_brightness,
                target_temperature=payload.target_temperature,
                add_vignette=payload.add_vignette,
            )
            return {"success": True, **res}

        try:
            return await run_in_threadpool(_run_lighting)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/process")
    async def process_endpoint(payload: ProcessRequest) -> dict[str, Any]:
        def _run_process() -> dict[str, Any]:
            t0 = time.perf_counter()
            steps: list[str] = []

            if payload.frames:
                kf_out = _score_frames_sync(payload.frames)
                best_idx = int(kf_out["bestFrameIndex"])
                target_image = payload.frames[best_idx]
                steps.append("quality_keyframe_selection")
            elif payload.image:
                best_idx = 0
                target_image = payload.image
                steps.append("single_image_input")
            else:
                raise HTTPException(status_code=400, detail="Either frames[] or image is required")

            seg_mod = load_sibling_module("segmenter")
            seg = seg_mod.segment_full_image(
                target_image,
                add_white_background=payload.add_white_background,
            )
            current_img = seg.get("image") or seg.get("cutout") or target_image
            steps.append("foreground_segmentation")

            detected_items: list[dict[str, Any]] = []
            try:
                det_mod = load_sibling_module("garment_detector")
                rgb = _decode_rgb(target_image)
                dets = det_mod.GarmentDetector(mode="local").detect_frame(rgb, frame_index=best_idx)
                for d in dets:
                    detected_items.append(
                        {
                            "category": d.category,
                            "section": d.section,
                            "specificType": d.specific_type,
                            "color": d.color,
                            "colorHex": d.color_hex,
                            "confidence": round(float(d.confidence), 4),
                            "bbox": [round(float(v), 4) for v in d.bbox],
                        }
                    )
                steps.append("garment_detection")
            except Exception:
                pass

            if payload.normalize_lighting:
                light_res = seg_mod.normalize_lighting_from_base64(
                    current_img,
                    target_brightness=payload.target_brightness,
                    target_temperature=payload.target_temperature,
                )
                current_img = light_res.get("normalizedImage") or current_img
                steps.append("lighting_normalization")

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "success": True,
                "finalImage": current_img,
                "image": current_img,
                "cutout": seg.get("cutout"),
                "bestFrameIndex": best_idx,
                "segmentationConfidence": float(seg.get("confidence", 0.8)),
                "detectedItems": detected_items,
                "classification": detected_items[0] if detected_items else None,
                "processingSteps": steps,
                "totalProcessingTimeMs": elapsed_ms,
                "totalProcessingMs": elapsed_ms,
            }

        def _score_frames_sync(frames_list: list[str]) -> dict[str, Any]:
            best_i = 0
            best_score = -1.0
            for idx, b64 in enumerate(frames_list):
                try:
                    rgb = _decode_rgb(b64)
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if score > best_score:
                        best_score = score
                        best_i = idx
                except Exception:
                    continue
            return {"bestFrameIndex": best_i}

        try:
            return await run_in_threadpool(_run_process)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 5050))
    uvicorn.run(app, host="0.0.0.0", port=port)
