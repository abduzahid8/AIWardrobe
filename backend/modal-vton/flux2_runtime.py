from __future__ import annotations

import time
from typing import Any

from PIL import Image

from body_warp import harmonize_bg_f3f4f6, warp_mannequin_for_bucket
from prompt_builder import build_f1_prompt, build_f2_prompts, build_multiview_prompt

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 1024
DEFAULT_GUIDANCE_SCALE = 1.0
BG_RGB = (243, 244, 246)


def _to_rgb(image: Image.Image, bg_color=BG_RGB) -> Image.Image:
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


def _select_multiview_refs(by_cat: dict[str, tuple]) -> list[str]:
    """Select up to 3 reference garment categories for M3: outer/top/one-piece, bottoms, shoes."""
    selected: list[str] = []
    if "layer" in by_cat:
        selected.append("layer")
    elif "tops" in by_cat:
        selected.append("tops")
    elif "one-pieces" in by_cat:
        selected.append("one-pieces")
    if "bottoms" in by_cat:
        selected.append("bottoms")
    if "shoes" in by_cat:
        selected.append("shoes")
    if len(selected) < 3:
        for cat in ("tops", "one-pieces", "layer", "bottoms", "shoes"):
            if cat in by_cat and cat not in selected:
                selected.append(cat)
                if len(selected) == 3:
                    break
    return selected[:3]


def render_flux2_outfit(pipeline, validated: dict[str, Any]) -> tuple[Image.Image, list[dict[str, Any]]]:
    base_person = _to_rgb(validated["personImage"])
    bucket_id = validated.get("mannequinBucketId", "m_h1_sh1_wt1_b1")
    angle = validated.get("angle", "front")
    fit_intent = validated.get("fitIntent", "auto")
    tuck_policy = validated.get("tuckPolicy", "auto")
    person_prewarped = bool(validated.get("personPrewarped", False))

    if not person_prewarped:
        base_person = warp_mannequin_for_bucket(base_person, bucket_id, view=angle, bg_color=BG_RGB)

    steps = validated["numTimesteps"]
    seed = validated["seed"]
    garments = validated["garments"]
    by_cat = {item[0]: item for item in garments}

    if angle != "front":
        front_dressed = validated.get("frontDressedImage")
        if front_dressed is None:
            raise RuntimeError("frontDressedImage is required for non-front multi-angle render")
        front_dressed_rgb = _to_rgb(front_dressed)
        selected_cats = _select_multiview_refs(by_cat)
        m3_prompt = build_multiview_prompt(
            angle=angle,
            garments=garments,
            bucket_id=bucket_id,
            selected_ref_categories=selected_cats,
        )
        m3_images = [base_person, front_dressed_rgb] + [_to_rgb(by_cat[cat][1]) for cat in selected_cats]
        m3_start = time.perf_counter()
        raw_img = _run_pipe(pipeline, m3_images, m3_prompt, steps, seed)
        m3_ms = round((time.perf_counter() - m3_start) * 1000)
        final_img = harmonize_bg_f3f4f6(raw_img, target_bg=BG_RGB)
        per_item = max(0, round(m3_ms / max(1, len(garments))))
        timings = [
            {"category": item[0], "elapsedMs": per_item, "pass": 1}
            for item in garments
        ]
        return final_img, timings

    use_two_pass = (
        len(garments) == 4
        and all(cat in by_cat for cat in ("layer", "tops", "bottoms", "shoes"))
    )

    if use_two_pass:
        pass1_prompt, pass2_prompt = build_f2_prompts(
            garments,
            bucket_id=bucket_id,
            fit_intent=fit_intent,
            tuck_policy=tuck_policy,
        )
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
        raw_final = _run_pipe(pipeline, pass2_images, pass2_prompt, steps, (seed + 1) % 2**32)
        p2_ms = round((time.perf_counter() - p2_start) * 1000)
        final_img = harmonize_bg_f3f4f6(raw_final, target_bg=BG_RGB)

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

    f1_prompt = build_f1_prompt(
        garments,
        bucket_id=bucket_id,
        fit_intent=fit_intent,
        tuck_policy=tuck_policy,
    )
    f1_images = [base_person] + [_to_rgb(item[1]) for item in garments]
    f1_start = time.perf_counter()
    raw_final = _run_pipe(pipeline, f1_images, f1_prompt, steps, seed)
    f1_ms = round((time.perf_counter() - f1_start) * 1000)
    final_img = harmonize_bg_f3f4f6(raw_final, target_bg=BG_RGB)

    per_item = max(0, round(f1_ms / max(1, len(garments))))
    timings = [
        {"category": item[0], "elapsedMs": per_item, "pass": 1}
        for item in garments
    ]
    return final_img, timings
