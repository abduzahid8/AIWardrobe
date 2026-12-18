from __future__ import annotations

import re

from body_warp import describe_bucket_frame

GARMENT_NAME_RE = re.compile(r"^[a-zA-Z0-9\s-]{0,48}$")
_DISALLOWED_NAME_CHARS = re.compile(r"[^a-zA-Z0-9\s-]+")

_SLOT_DESCRIPTIONS = {
    "layer": "outerwear layer",
    "tops": "top",
    "bottoms": "trousers",
    "one-pieces": "one-piece garment",
    "shoes": "shoes",
}

_FIT_CLAUSES = {
    "auto": (
        "Preserve the authentic cut and natural drape of each garment from its reference photo "
        "with subtle air-gap ease so fabric hangs naturally."
    ),
    "slim": (
        "Tailor every garment with a sharp, slim, close-to-body silhouette and clean structured shoulders."
    ),
    "regular": (
        "Tailor every garment with a balanced, classic regular fit and natural clean-hanging ease."
    ),
    "relaxed": (
        "Tailor every garment with a relaxed, easy-draping silhouette with comfortable room through chest, torso, and legs."
    ),
    "oversized": (
        "Tailor every garment with a relaxed, oversized, boxy silhouette with generous volume and dropped-shoulder ease."
    ),
}

_TUCK_CLAUSES = {
    "auto": "Ensure the inner top reaches cleanly to or over the trouser waistband with complete torso coverage.",
    "tucked": "Tuck the inner top neatly inside the trouser waistband so the trouser rise and waistband are cleanly visible.",
    "untucked": "Wear the inner top untucked so its hem drapes naturally over the trouser waistband.",
}

_ANGLE_DESCRIPTIONS = {
    "left34": "left three-quarter view",
    "side": "left side profile view",
    "back": "rear back view",
}


def sanitize_garment_name(name: object) -> str:
    """Strictly sanitize an optional garment name hint to [a-zA-Z0-9 -] <= 48 chars."""
    if not isinstance(name, str):
        return ""
    cleaned = _DISALLOWED_NAME_CHARS.sub(" ", name)
    collapsed = " ".join(cleaned.split())
    return collapsed[:48].strip()


def _describe_garment(category: str, name: str, image_index: int) -> str:
    slot_label = _SLOT_DESCRIPTIONS.get(category, "garment")
    safe_name = sanitize_garment_name(name)
    if safe_name:
        return f"the {safe_name} ({slot_label}) from image {image_index}"
    return f"the {slot_label} from image {image_index}"


def _mannequin_subject(bucket_id: str) -> str:
    frame = describe_bucket_frame(bucket_id)
    if frame:
        return f"the {frame} matte-grey mannequin"
    return "the matte-grey mannequin"


def build_f1_prompt(
    garments: list[tuple],
    bucket_id: str = "",
    fit_intent: str = "auto",
    tuck_policy: str = "auto",
) -> str:
    """Build a single-pass FLUX.2-klein-4B studio try-on prompt for 1..3 garments."""
    categories = {item[0] for item in garments}
    parts = [
        _describe_garment(
            item[0],
            item[4] if len(item) > 4 else "",
            index + 2,
        )
        for index, item in enumerate(garments)
    ]
    if len(parts) == 1:
        garment_list = parts[0]
    elif len(parts) == 2:
        garment_list = f"{parts[0]} and {parts[1]}"
    else:
        garment_list = ", ".join(parts[:-1]) + f", and {parts[-1]}"

    fit_clause = _FIT_CLAUSES.get(fit_intent, _FIT_CLAUSES["auto"])
    tuck_clause = _TUCK_CLAUSES.get(tuck_policy, _TUCK_CLAUSES["auto"])
    subject = _mannequin_subject(bucket_id)

    instructions = [
        f"Studio fashion photograph of {subject} from image 1 dressed in {garment_list}.",
        "Preserve the exact matte-grey mannequin head, neck, hands, neutral standing pose, body proportions, and clean #F3F4F6 light studio backdrop.",
        fit_clause,
    ]

    if "tops" in categories and "bottoms" in categories:
        instructions.append(tuck_clause)
    if "layer" in categories:
        instructions.append(
            "Drape the outerwear layer naturally over the torso and shoulders with clean collar, lapel, or placket separation, "
            "maintaining strict color separation between the inner top and outerwear sleeves."
        )
    if "bottoms" in categories and "shoes" in categories:
        instructions.append(
            "Give the trousers a full-length leg whose hem breaks cleanly over both 3D shoes with continuous fabric down to the shoe collars."
        )
    elif "bottoms" in categories:
        instructions.append(
            "Give the trousers a full-length natural leg drape down to the ankles with a clean continuous waistband."
        )
    if "shoes" in categories:
        instructions.append(
            "Render BOTH 3D shoes on BOTH feet with realistic sole thickness, laces or hardware, and soft grounded studio floor contact shadows beneath both soles."
        )
    else:
        instructions.append(
            "Keep soft grounded studio floor contact shadows beneath the feet."
        )

    instructions.append(
        "Preserve exact garment colors, fabric weave, pinstripes, pockets, pleats, zippers, buttons, and stitching with crisp editorial sharpness."
    )
    return " ".join(instructions)


def build_f2_prompts(
    garments: list[tuple],
    bucket_id: str = "",
    fit_intent: str = "auto",
    tuck_policy: str = "auto",
) -> tuple[str, str]:
    """Build two-pass FLUX.2-klein-4B prompts for a 4-garment (layer + tops + bottoms + shoes) outfit."""
    by_cat = {item[0]: item for item in garments}
    layer_name = by_cat["layer"][4] if len(by_cat["layer"]) > 4 else ""
    tops_name = by_cat["tops"][4] if len(by_cat["tops"]) > 4 else ""
    bottoms_name = by_cat["bottoms"][4] if len(by_cat["bottoms"]) > 4 else ""
    shoes_name = by_cat["shoes"][4] if len(by_cat["shoes"]) > 4 else ""

    layer_desc = _describe_garment("layer", layer_name, 2)
    tops_desc = _describe_garment("tops", tops_name, 3)
    bottoms_desc = _describe_garment("bottoms", bottoms_name, 4)
    shoes_desc = _describe_garment("shoes", shoes_name, 2)

    fit_clause = _FIT_CLAUSES.get(fit_intent, _FIT_CLAUSES["auto"])
    tuck_clause = _TUCK_CLAUSES.get(tuck_policy, _TUCK_CLAUSES["auto"])
    subject = _mannequin_subject(bucket_id)

    pass1_prompt = (
        f"Studio fashion photograph of {subject} from image 1 dressed in "
        f"{layer_desc}, {tops_desc}, and {bottoms_desc}. "
        "Preserve the exact matte-grey mannequin head, neck, hands, neutral standing pose, body proportions, and clean #F3F4F6 light studio backdrop. "
        f"{fit_clause} {tuck_clause} "
        "Drape the outerwear layer naturally with clean collar, lapel, or placket separation, maintaining strict color separation between the inner top and outerwear sleeves, and a clean continuous trouser waistband. "
        "Give the trousers a full-length leg extending cleanly to the feet. "
        "Preserve exact garment colors, fabric weave, pinstripes, pockets, pleats, zippers, buttons, and stitching with crisp editorial sharpness."
    )

    pass2_prompt = (
        f"Edit image 1 to dress BOTH of the mannequin's feet in {shoes_desc}. "
        "Keep the entire outfit, outerwear layer, inner top, trousers, fabric textures, pinstripes, pockets, mannequin head, hands, pose, and #F3F4F6 studio backdrop from image 1 completely unchanged. "
        "Ensure the full-length trouser hems drape and break cleanly over both 3D shoe collars with realistic sole thickness, crisp shoe stitching or laces, and soft grounded studio floor contact shadows beneath both shoes."
    )

    return pass1_prompt, pass2_prompt


def build_multiview_prompt(
    angle: str,
    garments: list[tuple],
    bucket_id: str = "",
    selected_ref_categories: list[str] | None = None,
) -> str:
    """Build M3 single-pass multi-angle prompt.

    Image 1: target-angle bare mannequin.
    Image 2: front dressed outfit image.
    Images 3..5: selected garment reference images in `selected_ref_categories` order.
    """
    angle_desc = _ANGLE_DESCRIPTIONS.get(angle, "three-quarter view")
    subject = _mannequin_subject(bucket_id)
    by_cat = {item[0]: item for item in garments}
    ref_cats = selected_ref_categories or []

    ref_clauses: list[str] = []
    detail_clauses: list[str] = []
    for idx, cat in enumerate(ref_cats):
        img_num = idx + 3
        item = by_cat.get(cat)
        name = item[4] if item and len(item) > 4 else ""
        desc = _describe_garment(cat, name, img_num)
        if cat == "shoes":
            ref_clauses.append(f"BOTH 3D {desc.removeprefix('the ')} on BOTH feet")
            detail_clauses.append(
                f"Render BOTH 3D shoes on BOTH feet matching image {img_num} with realistic sole thickness and soft grounded floor contact shadows."
            )
        elif cat in ("layer", "tops", "one-pieces"):
            ref_clauses.append(desc)
            detail_clauses.append(
                f"Explicitly preserve the exact back and side fabric color, weave, and sleeve color matching image {img_num}."
            )
        elif cat == "bottoms":
            ref_clauses.append(desc)
            detail_clauses.append(
                f"Explicitly preserve the exact trouser color, weave, and full-length leg matching image {img_num}."
            )
        else:
            ref_clauses.append(desc)

    refs_text = ", ".join(ref_clauses) if ref_clauses else "the garments shown in image 2"
    details_text = " ".join(detail_clauses)

    return (
        f"Studio fashion photograph of {subject} in the exact {angle_desc} pose from image 1, "
        f"wearing the exact same complete outfit shown in image 2: {refs_text}. "
        "Preserve the exact matte-grey mannequin head, neck, hands, body proportions, and camera angle from image 1, and clean #F3F4F6 light studio backdrop. "
        f"{details_text}"
    ).strip()
