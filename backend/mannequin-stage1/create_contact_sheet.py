#!/usr/bin/env python3
"""Create a local-only real-photo / mannequin mapping sheet from stdin JSON."""

import json
import os
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps


CARD_WIDTH = 960
CARD_HEIGHT = 440
IMAGE_WIDTH = 290
IMAGE_HEIGHT = 350
GAP = 12


def load_font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def paste_contained(canvas, source_path, box):
    image = Image.open(source_path).convert("RGB")
    image = ImageOps.contain(image, (box[2] - box[0], box[3] - box[1]))
    x = box[0] + (box[2] - box[0] - image.width) // 2
    y = box[1] + (box[3] - box[1] - image.height) // 2
    canvas.paste(image, (x, y))


def main():
    payload = json.load(sys.stdin)
    rows = payload["subjects"]
    cols = 2
    row_count = (len(rows) + cols - 1) // cols
    output = Image.new("RGB", (CARD_WIDTH * cols, CARD_HEIGHT * row_count), "#f2f4f7")
    title_font = load_font(20)
    body_font = load_font(15)

    for index, row in enumerate(rows):
        x = (index % cols) * CARD_WIDTH
        y = (index // cols) * CARD_HEIGHT
        draw = ImageDraw.Draw(output)
        draw.rounded_rectangle(
            (x + 8, y + 8, x + CARD_WIDTH - 8, y + CARD_HEIGHT - 8),
            radius=12,
            fill="white",
            outline="#d0d7de",
        )
        draw.text((x + 22, y + 18), row["id"], fill="#1f2328", font=title_font)

        top = y + 54
        image_box = (x + 22, top, x + 22 + IMAGE_WIDTH, top + IMAGE_HEIGHT)
        mannequin_box = (x + 22 + IMAGE_WIDTH + GAP, top,
                         x + 22 + 2 * IMAGE_WIDTH + GAP, top + IMAGE_HEIGHT)
        draw.rectangle(image_box, fill="#eaeef2", outline="#d0d7de")
        draw.rectangle(mannequin_box, fill="#eaeef2", outline="#d0d7de")
        paste_contained(output, row["photoPath"], image_box)
        paste_contained(output, row["mannequinPath"], mannequin_box)
        draw.text((image_box[0], image_box[3] + 4), "Licensed input", fill="#57606a", font=body_font)
        draw.text((mannequin_box[0], mannequin_box[3] + 4), "Selected 3D bucket", fill="#57606a", font=body_font)

        details_x = mannequin_box[2] + 20
        details = [
            f"Bucket: {row['bucketId']}",
            f"Type: {row['bodyType']} (expected {row['expectedBodyType']})",
            f"Frame: {row['framing']} (expected {row['expectedFraming']})",
            f"Confidence: {row['overallConfidence']:.2f} / lower: {row['lowerBodyConfidence']}",
            f"Shoulder/hip: {row['shoulderToHip']}",
            f"Waist/hip: {row['waistToHip']}",
            f"Torso/leg: {row['torsoToLeg']}",
            f"Mass index: {row['relativeMassIndex']}",
            f"Latency: {row['elapsedMs']} ms",
        ]
        line_y = top + 8
        for line in details:
            for wrapped in textwrap.wrap(line, width=36):
                draw.text((details_x, line_y), wrapped, fill="#24292f", font=body_font)
                line_y += 23

    os.makedirs(os.path.dirname(payload["outputPath"]), exist_ok=True)
    output.save(payload["outputPath"], format="PNG", optimize=True)


if __name__ == "__main__":
    main()
