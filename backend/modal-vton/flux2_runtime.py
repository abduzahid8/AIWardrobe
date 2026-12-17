from __future__ import annotations

import time
from typing import Any

from PIL import Image

from prompt_builder import build_f1_prompt, build_f2_prompts

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 1024
DEFAULT_GUIDANCE_SCALE = 1.0


def _to_rgb(image: Image.Image, bg_color=(245, 246, 248)) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg_color)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def create_flux2_pipeline(weights_dir: str, model_id: str | None = None, model_revision: str | None = None):
    import torch
    from diffusers import Flux2KleinPipeline

    load_source = weights_dir if weights_dir else model_id
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if weights_dir:
        kwargs["local_files_only"] = True
    elif model_revision:
        kwargs["revision"] = model_revision

    pipeline = Flux2KleinPipeline.from_pretrained(load_source, **kwargs)
    pipeline.to("cuda")
    if hasattr(pipeline, "set_progress_bar_config"):
        pipeline.set_progress_bar_config(disable=True)
    return pipeline


def _make_generator(seed: int):
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.Generator(device=device).manual_seed(seed)
    except Exception:
        return None


def _run_pipe(pipeline, images: list[Image.Image], prompt: str, steps: int, seed: int) -> Image.Image:
    kwargs: dict[str, Any] = {
        "image": images,
        "prompt": prompt,
        "height": DEFAULT_HEIGHT,
        "width": DEFAULT_WIDTH,
        "num_inference_steps": steps,
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
    }
    generator = _make_generator(seed)
    if generator is not None:
        kwargs["generator"] = generator

    result = pipeline(**kwargs)
    images_out = getattr(result, "images", None)
    if not images_out:
        raise RuntimeError("FLUX.2-klein-4B returned no images")
    return _to_rgb(images_out[0])


def render_flux2_outfit(pipeline, validated: dict[str, Any]) -> tuple[Image.Image, list[dict[str, Any]]]:
    base_person = _to_rgb(validated["personImage"])
    steps = validated["numTimesteps"]
    seed = validated["seed"]
    garments = validated["garments"]
    by_cat = {item[0]: item for item in garments}

    use_two_pass = (
        len(garments) == 4
        and all(cat in by_cat for cat in ("layer", "tops", "bottoms", "shoes"))
    )

    if use_two_pass:
        pass1_prompt, pass2_prompt = build_f2_prompts(garments)
        pass1_images = [
            base_person,
            _to_rgb(by_cat["layer"][1]),
            _to_rgb(by_cat["tops"][1]),
            _to_rgb(by_cat["bottoms"][1]),
        ]
        p1_start = time.perf_counter()
        pass1_img = _run_pipe(pipeline, pass1_images, pass1_prompt, steps, seed)
        p1_ms = round((time.perf_counter() - p1_start) * 1000)

        pass2_images = [pass1_img, _to_rgb(by_cat["shoes"][1])]
        p2_start = time.perf_counter()
        final_img = _run_pipe(pipeline, pass2_images, pass2_prompt, steps, (seed + 1) % 2**32)
        p2_ms = round((time.perf_counter() - p2_start) * 1000)

        p1_per_item = max(0, round(p1_ms / 3))
        timings = [
            {
                "category": item[0],
                "elapsedMs": p2_ms if item[0] == "shoes" else p1_per_item,
                "pass": 2 if item[0] == "shoes" else 1,
            }
            for item in garments
        ]
        return final_img, timings

    f1_prompt = build_f1_prompt(garments)
    f1_images = [base_person] + [_to_rgb(item[1]) for item in garments]
    f1_start = time.perf_counter()
    final_img = _run_pipe(pipeline, f1_images, f1_prompt, steps, seed)
    f1_ms = round((time.perf_counter() - f1_start) * 1000)

    per_item = max(0, round(f1_ms / max(1, len(garments))))
    timings = [
        {"category": item[0], "elapsedMs": per_item, "pass": 1}
        for item in garments
    ]
    return final_img, timings
