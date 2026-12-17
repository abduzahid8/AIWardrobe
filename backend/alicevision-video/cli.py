"""CLI runner for single-video wardrobe digitization.

Examples:
    python cli.py /path/to/closet.mov --mode local --pretty
    python cli.py /path/to/closet.mp4 --mode hybrid --max-keyframes 24 -o out.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

try:
    from .pipeline import WardrobeVideoPipeline
except ImportError:
    from pipeline import WardrobeVideoPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alicevision-video",
        description="Digitize all unique garments from a closet walkthrough video into structured JSON.",
    )
    parser.add_argument(
        "video_path",
        help="Path to the input video file (.mp4, .mov, .webm, etc.).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "hybrid", "vlm", "local"],
        default="auto",
        help="Detection mode: 'hybrid'/'vlm' uses NVIDIA VLM + local CV fallback, 'local' uses zero-API CV/DL, 'auto' picks hybrid when NVIDIA_API_KEY is set.",
    )
    parser.add_argument(
        "--max-keyframes",
        type=int,
        default=24,
        help="Maximum pan-aware keyframes to analyze across the video (1..36, default: 24).",
    )
    parser.add_argument(
        "--max-items-per-frame",
        type=int,
        default=10,
        help="Maximum distinct garment detections per keyframe (1..10, default: 10).",
    )
    parser.add_argument(
        "--grounding-dino",
        action="store_true",
        help="Enable optional Grounding DINO bbox refinement in VLM/hybrid mode.",
    )
    parser.add_argument(
        "--no-rembg",
        action="store_true",
        help="Disable rembg and force deterministic OpenCV GrabCut cutout matting.",
    )
    parser.add_argument(
        "--include-keyframe-images",
        action="store_true",
        help="Include base64 JPEG images for selected keyframes in the JSON output.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional file path to write JSON output (still prints to stdout unless --quiet is passed).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON with 2-space indentation.",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress stdout JSON when --output is given; log only errors to stderr.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable INFO progress logs on stderr.",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    pipeline_factory: Optional[object] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    log_level = logging.INFO if args.verbose else (logging.ERROR if args.quiet else logging.WARNING)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    video_path = Path(args.video_path)
    if not video_path.is_file():
        err_payload = {"success": False, "error": f"Video file not found: {args.video_path}"}
        print(json.dumps(err_payload), file=sys.stderr)
        return 2

    api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_TOKEN")
    if callable(pipeline_factory):
        pipeline = pipeline_factory(
            mode=args.mode,
            api_key=api_key,
            max_keyframes=args.max_keyframes,
            max_items_per_frame=args.max_items_per_frame,
            use_grounding_dino=args.grounding_dino,
            prefer_rembg=not args.no_rembg,
        )
    else:
        pipeline = WardrobeVideoPipeline(
            mode=args.mode,
            api_key=api_key,
            max_keyframes=args.max_keyframes,
            max_items_per_frame=args.max_items_per_frame,
            use_grounding_dino=args.grounding_dino,
            prefer_rembg=not args.no_rembg,
        )

    try:
        result = pipeline.digitize_video(
            str(video_path),
            mode=args.mode,
            max_keyframes=args.max_keyframes,
            api_key=api_key,
        )
        payload = result.to_api_dict(include_keyframe_images=args.include_keyframe_images)
    except Exception as exc:
        err_payload = {"success": False, "error": str(exc)}
        print(json.dumps(err_payload), file=sys.stderr)
        return 1

    rendered = json.dumps(payload, indent=2 if args.pretty else None)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")

    if not (args.quiet and args.output):
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
