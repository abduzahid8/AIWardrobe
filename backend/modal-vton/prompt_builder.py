from __future__ import annotations

import re

GARMENT_NAME_RE = re.compile(r"^[a-zA-Z0-9\s-]{0,48}$")
_DISALLOWED_NAME_CHARS = re.compile(r"[^a-zA-Z0-9\s-]+")

_SLOT_DESCRIPTIONS = {
    "layer": "outerwear layer",
    "tops": "top",
    "bottoms": "trousers",
    "one-pieces": "one-piece garment",
    "shoes": "shoes",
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


def build_f1_prompt(garments: list[tuple]) -> str:
    """Build a single-pass FLUX.2-klein-4B studio try-on prompt for 1..3 garments.

    `garments` is a list of tuples whose first element is category and optional fifth element is name.
    Image 1 is the studio mannequin; images 2..N are the garments in order.
    """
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

    instructions = [
        f"Studio fashion photograph of the matte-grey mannequin from image 1 dressed in {garment_list}.",
        "Preserve the exact matte-grey mannequin head, neck, hands, neutral standing pose, body proportions, and clean #F5F6F8 light studio backdrop.",
        "Tailor every garment with a natural relaxed drape and subtle air-gap ease at the shoulders, chest, sleeves, thighs, and calves so fabric hangs naturally rather than clinging like compression wear.",
    ]

    if "tops" in categories and "bottoms" in categories:
        instructions.append(
            "Ensure the inner top reaches cleanly to or over the trouser waistband with zero exposed midriff."
        )
    if "layer" in categories:
        instructions.append(
            "Drape the outerwear layer naturally over the torso and shoulders with clean collar, lapel, or placket separation."
        )
    if "bottoms" in categories and "shoes" in categories:
        instructions.append(
            "Give the trousers a full-length leg whose hem breaks cleanly over the 3D shoes with zero ankle gap or shin-chop."
        )
    elif "bottoms" in categories:
        instructions.append(
            "Give the trousers a full-length natural leg drape down to the ankles."
        )
    if "shoes" in categories:
        instructions.append(
            "Render realistic 3D shoe volume, sole thickness, laces or hardware, and soft grounded studio floor contact shadows beneath both soles."
        )
    else:
        instructions.append(
            "Keep soft grounded studio floor contact shadows beneath the feet."
        )

    instructions.append(
        "Preserve exact garment colors, fabric weave, pinstripes, pockets, pleats, zippers, buttons, and stitching with crisp editorial sharpness."
    )
    return " ".join(instructions)


def build_f2_prompts(garments: list[tuple]) -> tuple[str, str]:
    """Build two-pass FLUX.2-klein-4B prompts for a 4-garment (layer + tops + bottoms + shoes) outfit.

    Pass 1 image order: [mannequin, layer, tops, bottoms].
    Pass 2 image order: [pass1_image, shoes].
    """
    by_cat = {item[0]: item for item in garments}
    layer_name = by_cat["layer"][4] if len(by_cat["layer"]) > 4 else ""
    tops_name = by_cat["tops"][4] if len(by_cat["tops"]) > 4 else ""
    bottoms_name = by_cat["bottoms"][4] if len(by_cat["bottoms"]) > 4 else ""
    shoes_name = by_cat["shoes"][4] if len(by_cat["shoes"]) > 4 else ""

    layer_desc = _describe_garment("layer", layer_name, 2)
    tops_desc = _describe_garment("tops", tops_name, 3)
    bottoms_desc = _describe_garment("bottoms", bottoms_name, 4)
    shoes_desc = _describe_garment("shoes", shoes_name, 2)

    pass1_prompt = (
        f"Studio fashion photograph of the matte-grey mannequin from image 1 dressed in "
        f"{layer_desc}, {tops_desc}, and {bottoms_desc}. "
        "Preserve the exact matte-grey mannequin head, neck, hands, neutral standing pose, body proportions, and clean #F5F6F8 light studio backdrop. "
        "Tailor every garment with a natural relaxed drape and subtle air-gap ease at the shoulders, chest, sleeves, thighs, and calves so fabric hangs naturally rather than clinging. "
        "Ensure the inner top reaches cleanly to or over the trouser waistband with zero exposed midriff, while the outer layer hangs naturally with clean collar and placket separation. "
        "Give the trousers a full-length leg extending cleanly to the feet with zero shin-chop. "
        "Preserve exact garment colors, fabric weave, pinstripes, pockets, pleats, zippers, buttons, and stitching with crisp editorial sharpness."
    )

    pass2_prompt = (
        f"Edit image 1 to dress the mannequin's feet in {shoes_desc}. "
        "Keep the entire outfit, outerwear layer, inner top, trousers, fabric textures, pinstripes, pockets, mannequin head, hands, pose, and #F5F6F8 studio backdrop from image 1 completely unchanged. "
        "Ensure the full-length trouser hems drape and break cleanly over the 3D shoe collars with zero exposed ankles, realistic sole thickness, crisp shoe stitching or laces, and soft grounded studio floor contact shadows beneath both shoes."
    )

    return pass1_prompt, pass2_prompt
