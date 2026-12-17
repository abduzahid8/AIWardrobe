# AliceVision Video Wardrobe Digitizer

Single-video closet walkthrough digitization microservice and CLI for **AIWardrobe**.
Extracts pan-aware keyframes across full closet walkthroughs, detects up to 10 distinct garments per frame, isolates transparent cutouts, extracts foreground-masked attributes, tracks items across camera panning, and deduplicates revisits into unique shoppable/wardrobe entries.

## Architecture

1. **Video Ingestion & Quality (`video_ingestor.py`, `quality_assessor.py`)**
   - Decodes `.mp4`, `.mov` (HEVC/H.264), and `.webm` via `ffmpeg`/`ffprobe` (with OpenCV fallback) at adaptive FPS (`1.5–3.0 fps`, capped at 180 frames, max side `1280px`).
   - Scores Laplacian + Sobel Tenengrad sharpness, FFT + directional whip motion blur, CIELAB exposure balance, 64-bit `dHash`, and `3x2` spatial-zone HSV histograms.
2. **Pan-Aware Keyframes (`keyframe_extractor.py`)**
   - Chronologically segments closet walkthroughs into visual views, drops whip-pan motion-blurred transition frames when sharper neighbors exist, and samples up to `36` keyframes covering the entire rack/closet.
3. **Multi-Garment Detection, Cutout & Attributes (`garment_detector.py`, `segmenter.py`, `attribute_extractor.py`)**
   - **Hybrid / VLM mode (`NVIDIA_API_KEY`)**: Multi-object grounding with `nvidia/nemotron-3.5-super-vl-120b-a12b` (`temperature=0`, `enable_thinking=false`) and optional Grounding DINO bbox refinement.
   - **Local zero-API mode (`--mode local`)**: OpenCV CIELAB foreground saliency + vertical projection/watershed rack splitting (and optional `ultralytics` / `rembg` when installed).
   - **Cutouts & Attributes**: Two-pass `rembg` (when installed) with deterministic OpenCV GrabCut + border-flood fallback, foreground-masked lighting normalization, CIELAB K-means color & `#RRGGBB` hex, 48-bin Lab/HSV `color_hist`, FFT/Hough pattern detection, and `crop_dhash`.
4. **Pan-Compensated Tracking (`garment_tracker.py`)**
   - Estimates global pan `(dx, dy)` between keyframes via ORB median shift, Hanning-windowed `cv2.phaseCorrelate`, and appearance-gated bbox constellation shift.
   - Solves 1-to-1 optimal assignment with weighted costs over predicted IoU/center distance, hard section/category compatibility, 48-bin color histogram similarity, `crop_dhash`, and CIE76 Delta-E.
5. **Global Revisit Re-ID & Deduplication (`wardrobe_deduplicator.py`)**
   - Merges tracks across revisit pans using complete-linkage appearance clustering with a strict same-frame co-occurrence block.
   - Picks the **single best unclipped sighting** (`sharpness * bbox_area * edge_margin_unclipped * confidence`) for canonical `cropDataUrl` & `cutoutDataUrl`, and aggregates attributes via confidence-weighted majority voting.

## Setup (macOS arm64 / Linux CPU)

Use an external virtual environment (never commit `.venv` inside the git repository):

```bash
uv venv /tmp/aiw-alicevision-venv --python 3.12
uv pip install --python /tmp/aiw-alicevision-venv/bin/python -r backend/alicevision-video/requirements.txt
```

Optional runtime extras:
- Install `ffmpeg` / `ffprobe` (`brew install ffmpeg`) for fast HEVC `.mov` orientation-aware decoding.
- Set `NVIDIA_API_KEY` for `hybrid` / `vlm` multi-garment grounding; omit or use `--mode local` for zero-cost offline execution.
- Optionally install `rembg` (`pip install rembg`) for U2Net cutout matting (OpenCV GrabCut runs automatically when `rembg` is absent).

## Running the FastAPI Service

```bash
PYTHONPATH=backend/alicevision-video /tmp/aiw-alicevision-venv/bin/uvicorn app:app --host 0.0.0.0 --port 5050
```

### Key Endpoints

- `GET /health` — Readiness & capability probe (`mode`, `vlmConfigured`, `ffmpeg`, `rembg`, `ultralytics`).
- `POST /digitize-video` — Digitize a video via `multipart/form-data` (`video` file field) OR JSON `{"videoPath": "/abs/path/video.mp4", "mode": "auto|hybrid|vlm|local", "maxKeyframes": 24}`.
- `POST /digitize-frames` — Digitize ordered base64 frames `{"frames": [...], "timestampsMs": [...], "mode": "auto", "maxKeyframes": 24}`.
- Backward-compatible routes for `backend/api/routes/alicevision.js`: `POST /keyframe`, `POST /segment`, `POST /lighting`, `POST /process`.

## Running the CLI

```bash
# Zero-API local mode
PYTHONPATH=backend/alicevision-video /tmp/aiw-alicevision-venv/bin/python backend/alicevision-video/cli.py assets/videos/closet.mov --mode local --pretty

# Hybrid VLM mode (uses NVIDIA_API_KEY from environment)
NVIDIA_API_KEY=... PYTHONPATH=backend/alicevision-video /tmp/aiw-alicevision-venv/bin/python backend/alicevision-video/cli.py assets/videos/closet.mov --mode hybrid --max-keyframes 24 -o /tmp/wardrobe_out.json
```

## Running Tests

```bash
PYTHONPATH=backend/alicevision-video /tmp/aiw-alicevision-venv/bin/pytest backend/alicevision-video/tests/ -v
```
