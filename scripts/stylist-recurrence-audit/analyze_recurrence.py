#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def safe_slug(text: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return (cleaned[:max_len].strip("_")) or "item"


def compute_dhash_and_dims(image_path: Path):
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        width, height = img.size
        gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}", width, height


def hamming_distance_hex(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def load_manifest(manifest_path: Path):
    records = []
    if not manifest_path.exists():
        return records
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_runs(runs_dir: Path):
    runs = {}
    if not runs_dir.exists():
        return runs
    for p in sorted(runs_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        run_id = data.get("run_id") or p.stem
        runs[run_id] = data
    return runs


def build_dhash_clusters(hash_items, max_dist: int = 6):
    # hash_items: list of dicts with keys sha256, dhash, count, sample_name, sample_brand, runs
    n = len(hash_items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        hi = hash_items[i]["dhash"]
        if not hi:
            continue
        for j in range(i + 1, n):
            hj = hash_items[j]["dhash"]
            if not hj:
                continue
            if hamming_distance_hex(hi, hj) <= max_dist:
                union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(hash_items[i])

    clusters = []
    for members in groups.values():
        if len(members) > 1:
            clusters.append({
                "cluster_size_distinct_sha256": len(members),
                "total_occurrences": sum(m["count"] for m in members),
                "members": [
                    {
                        "sha256": m["sha256"],
                        "dhash": m["dhash"],
                        "count": m["count"],
                        "name": m["sample_name"],
                        "brand": m["sample_brand"],
                        "runs": m["runs"],
                    }
                    for m in members
                ],
            })
    clusters.sort(key=lambda c: (-c["total_occurrences"], -c["cluster_size_distinct_sha256"]))
    return clusters


def compute_pairwise_matrices(run_ids, run_sets):
    overlap_matrix = {}
    jaccard_matrix = {}
    for r1 in run_ids:
        overlap_matrix[r1] = {}
        jaccard_matrix[r1] = {}
        s1 = run_sets[r1]
        for r2 in run_ids:
            s2 = run_sets[r2]
            inter = len(s1 & s2)
            union = len(s1 | s2)
            overlap_matrix[r1][r2] = inter
            jaccard_matrix[r1][r2] = round(inter / union, 4) if union else 0.0
    return overlap_matrix, jaccard_matrix


def compute_lag_stats(ordered_runs, run_sku_sets, run_sha_sets):
    results = []
    by_lag = defaultdict(list)
    n = len(ordered_runs)
    for lag in (1, 2, 3):
        for i in range(n - lag):
            r_a = ordered_runs[i]
            r_b = ordered_runs[i + lag]
            if r_a not in run_sku_sets or r_b not in run_sku_sets:
                continue
            sku_a, sku_b = run_sku_sets[r_a], run_sku_sets[r_b]
            sha_a, sha_b = run_sha_sets[r_a], run_sha_sets[r_b]
            sku_inter = len(sku_a & sku_b)
            sku_union = len(sku_a | sku_b)
            sha_inter = len(sha_a & sha_b)
            sha_union = len(sha_a | sha_b)
            entry = {
                "lag": lag,
                "from_run": r_a,
                "to_run": r_b,
                "sku_overlap": sku_inter,
                "sku_jaccard": round(sku_inter / sku_union, 4) if sku_union else 0.0,
                "sha256_overlap": sha_inter,
                "sha256_jaccard": round(sha_inter / sha_union, 4) if sha_union else 0.0,
            }
            results.append(entry)
            by_lag[lag].append(entry)

    summary = {}
    for lag, entries in sorted(by_lag.items()):
        summary[f"lag_{lag}"] = {
            "pairs": len(entries),
            "avg_sku_overlap": round(sum(e["sku_overlap"] for e in entries) / len(entries), 3),
            "avg_sku_jaccard": round(sum(e["sku_jaccard"] for e in entries) / len(entries), 4),
            "avg_sha256_overlap": round(sum(e["sha256_overlap"] for e in entries) / len(entries), 3),
            "avg_sha256_jaccard": round(sum(e["sha256_jaccard"] for e in entries) / len(entries), 4),
        }
    return {"pairs": results, "summary": summary}


def get_font(size: int = 14):
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_thumb(path: Path, box_w: int, box_h: int):
    if not path or not path.exists():
        im = Image.new("RGB", (box_w, box_h), (235, 235, 240))
        d = ImageDraw.Draw(im)
        d.text((10, box_h // 2 - 8), "NO IMAGE", fill=(120, 120, 130))
        return im
    try:
        with Image.open(path) as src:
            src = ImageOps.exif_transpose(src).convert("RGB")
            return ImageOps.pad(src, (box_w, box_h), color=(248, 248, 250))
    except Exception:
        im = Image.new("RGB", (box_w, box_h), (245, 225, 225))
        d = ImageDraw.Draw(im)
        d.text((10, box_h // 2 - 8), "CORRUPT", fill=(160, 40, 40))
        return im


def truncate(text: str, n: int) -> str:
    s = str(text or "").strip()
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


def render_deck_sheet(run_id: str, run_meta: dict, items: list, archive_dir: Path, out_path: Path):
    outfits_map = defaultdict(list)
    for it in items:
        outfits_map[int(it.get("outfit_index", 0))].append(it)
    outfit_indices = sorted(outfits_map.keys())
    cols = max([len(outfits_map[idx]) for idx in outfit_indices] or [4])
    rows = max(len(outfit_indices), 1)

    cell_w, cell_h = 240, 310
    img_w, img_h = 220, 220
    pad = 16
    header_h = 64
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = get_font(20)
    font_sm = get_font(13)
    font_xs = get_font(11)

    title = (
        f"{run_id} | Group {run_meta.get('group', '?')} | "
        f"{run_meta.get('style', '')} / {run_meta.get('occasion', '')} | "
        f"{len(outfit_indices)} outfits, {len(items)} items"
    )
    draw.rectangle([0, 0, canvas_w, header_h], fill=(23, 58, 101))
    draw.text((pad, 18), title, fill=(255, 255, 255), font=font_title)

    for r_idx, o_idx in enumerate(outfit_indices):
        row_items = outfits_map[o_idx]
        for c_idx, it in enumerate(row_items):
            x = pad + c_idx * (cell_w + pad)
            y = header_h + pad + r_idx * (cell_h + pad)
            draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(215, 220, 228), width=1)
            local_rel = it.get("local_image_path")
            thumb = load_thumb(archive_dir / local_rel if local_rel else None, img_w, img_h)
            canvas.paste(thumb, (x + 10, y + 8))
            ty = y + img_h + 14
            draw.text(
                (x + 10, ty),
                f"Look {o_idx + 1} · {it.get('slot', '')}",
                fill=(23, 58, 101),
                font=font_sm,
            )
            draw.text(
                (x + 10, ty + 18),
                truncate(f"{it.get('brand', '')} - {it.get('name', '')}", 32),
                fill=(30, 30, 35),
                font=font_xs,
            )
            draw.text(
                (x + 10, ty + 34),
                truncate(f"SKU: {it.get('item_id', '')}", 32),
                fill=(100, 105, 115),
                font=font_xs,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)


def render_master_sheet(run_ids: list, runs_meta: dict, by_run_items: dict, archive_dir: Path, out_path: Path):
    max_items = max([len(by_run_items[r]) for r in run_ids] or [1])
    cell_w, cell_h = 132, 175
    img_w, img_h = 118, 118
    label_w = 190
    pad = 10
    header_h = 56
    canvas_w = label_w + pad + max_items * (cell_w + pad)
    canvas_h = header_h + pad + max(len(run_ids), 1) * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = get_font(20)
    font_sm = get_font(12)
    font_xs = get_font(10)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(23, 58, 101))
    draw.text(
        (16, 16),
        f"All Runs Master Contact Sheet ({len(run_ids)} runs)",
        fill=(255, 255, 255),
        font=font_title,
    )

    for r_idx, r_id in enumerate(run_ids):
        y = header_h + pad + r_idx * (cell_h + pad)
        meta = runs_meta.get(r_id, {})
        draw.rectangle([8, y, label_w - 4, y + cell_h], fill=(244, 246, 250), outline=(220, 224, 230))
        draw.text((16, y + 14), f"{r_id} (Grp {meta.get('group', '?')})", fill=(23, 58, 101), font=font_sm)
        draw.text((16, y + 36), truncate(f"{meta.get('style', '')}", 22), fill=(40, 40, 45), font=font_xs)
        draw.text((16, y + 52), truncate(f"{meta.get('occasion', '')}", 22), fill=(90, 95, 105), font=font_xs)
        draw.text((16, y + 72), f"{len(by_run_items[r_id])} items", fill=(90, 95, 105), font=font_xs)

        for c_idx, it in enumerate(by_run_items[r_id]):
            x = label_w + pad + c_idx * (cell_w + pad)
            draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(220, 224, 230))
            local_rel = it.get("local_image_path")
            thumb = load_thumb(archive_dir / local_rel if local_rel else None, img_w, img_h)
            canvas.paste(thumb, (x + 7, y + 6))
            draw.text((x + 7, y + img_h + 10), truncate(it.get("slot", ""), 18), fill=(23, 58, 101), font=font_xs)
            draw.text((x + 7, y + img_h + 24), truncate(it.get("brand", ""), 18), fill=(40, 40, 45), font=font_xs)
            draw.text((x + 7, y + img_h + 38), truncate(it.get("item_id", ""), 18), fill=(110, 115, 125), font=font_xs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88)


def render_recurring_sheet(recurring_entries: list, archive_dir: Path, out_path: Path):
    font_title = get_font(20)
    font_badge = get_font(15)
    font_sm = get_font(12)
    font_xs = get_font(11)

    if not recurring_entries:
        canvas = Image.new("RGB", (900, 220), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, 900, 56], fill=(23, 58, 101))
        draw.text((16, 16), "Recurring Clothing Images (>= 2x)", fill=(255, 255, 255), font=font_title)
        draw.text((24, 100), "0 recurring clothing images detected across runs.", fill=(60, 65, 75), font=font_badge)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="JPEG", quality=90)
        return

    cols = 4
    rows = math.ceil(len(recurring_entries) / cols)
    cell_w, cell_h = 270, 345
    img_w, img_h = 240, 220
    pad = 16
    header_h = 60
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(23, 58, 101))
    draw.text(
        (pad, 17),
        f"Recurring Clothing Images (>= 2x) — {len(recurring_entries)} unique images",
        fill=(255, 255, 255),
        font=font_title,
    )

    for idx, entry in enumerate(recurring_entries):
        r_idx = idx // cols
        c_idx = idx % cols
        x = pad + c_idx * (cell_w + pad)
        y = header_h + pad + r_idx * (cell_h + pad)
        draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(210, 215, 225), width=1)

        local_rel = entry.get("sample_local_path")
        thumb = load_thumb(archive_dir / local_rel if local_rel else None, img_w, img_h)
        canvas.paste(thumb, (x + 15, y + 10))

        # Red frequency badge
        badge_text = f"{entry['count']}x"
        bx0, by0, bx1, by1 = x + 18, y + 14, x + 70, y + 40
        draw.rectangle([bx0, by0, bx1, by1], fill=(205, 35, 45))
        draw.text((bx0 + 10, by0 + 4), badge_text, fill=(255, 255, 255), font=font_badge)

        ty = y + img_h + 16
        draw.text(
            (x + 12, ty),
            truncate(f"{entry['slot']} · {entry['sample_brand']}", 34),
            fill=(23, 58, 101),
            font=font_sm,
        )
        draw.text(
            (x + 12, ty + 18),
            truncate(entry["sample_name"], 36),
            fill=(30, 30, 35),
            font=font_xs,
        )
        draw.text(
            (x + 12, ty + 36),
            truncate(f"Runs: {', '.join(entry['runs'])}", 36),
            fill=(70, 75, 85),
            font=font_xs,
        )
        draw.text(
            (x + 12, ty + 54),
            f"Distinct SKUs: {entry['distinct_sku_count']} | sha10: {entry['key'][:10]}",
            fill=(110, 115, 125),
            font=font_xs,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)


def main():
    parser = argparse.ArgumentParser(description="Analyze Stylist 6 generated clothing recurrence")
    parser.add_argument("--archive", required=True, help="Archive directory containing manifest.jsonl and runs/")
    parser.add_argument("--artifact-dir", required=True, help="Directory to copy key contact sheets into")
    args = parser.parse_args()

    archive_dir = Path(args.archive).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(archive_dir / "manifest.jsonl")
    runs_meta = load_runs(archive_dir / "runs")

    # Compute dHash and dimensions for every downloaded image
    for rec in records:
        local_rel = rec.get("local_image_path")
        if local_rel and (archive_dir / local_rel).exists():
            try:
                dhash, w, h = compute_dhash_and_dims(archive_dir / local_rel)
                rec["dhash"] = dhash
                rec["image_width"] = w
                rec["image_height"] = h
            except Exception as exc:
                rec["dhash"] = None
                rec["image_width"] = None
                rec["image_height"] = None
                rec["dhash_error"] = str(exc)
        else:
            rec["dhash"] = None
            rec["image_width"] = None
            rec["image_height"] = None

    by_run_items = defaultdict(list)
    for rec in records:
        by_run_items[rec.get("run_id") or "unknown"].append(rec)

    run_ids = sorted(set(list(runs_meta.keys()) + list(by_run_items.keys())))

    total_slots = len(records)
    total_outfits = sum(
        int(runs_meta[r].get("outfit_count", 0)) if r in runs_meta else len({it.get("outfit_id") for it in by_run_items[r]})
        for r in run_ids
    )
    downloaded_count = sum(1 for r in records if r.get("image_sha256"))

    sku_set = {r["item_id"] for r in records if r.get("item_id")}
    url_set = {r["image_url"] for r in records if r.get("image_url")}
    sha_set = {r["image_sha256"] for r in records if r.get("image_sha256")}

    # Cross-SKU identical image_url
    url_to_skus = defaultdict(set)
    url_to_count = Counter()
    for r in records:
        if r.get("image_url"):
            url_to_count[r["image_url"]] += 1
            if r.get("item_id"):
                url_to_skus[r["image_url"]].add(r["item_id"])
    cross_sku_identical_urls = [
        {"image_url": u, "distinct_sku_ids": sorted(skus), "occurrences": url_to_count[u]}
        for u, skus in sorted(url_to_skus.items())
        if len(skus) > 1
    ]

    # Different URLs with byte-identical sha256
    sha_to_urls = defaultdict(set)
    sha_to_records = defaultdict(list)
    for r in records:
        sha = r.get("image_sha256")
        if sha:
            if r.get("image_url"):
                sha_to_urls[sha].add(r["image_url"])
            sha_to_records[sha].append(r)
    different_urls_identical_bytes = [
        {"image_sha256": sha, "urls": sorted(urls), "occurrences": len(sha_to_records[sha])}
        for sha, urls in sorted(sha_to_urls.items())
        if len(urls) > 1
    ]

    # Perceptual dHash near-duplicate clusters
    hash_items = []
    for sha, recs in sha_to_records.items():
        dhash = next((x.get("dhash") for x in recs if x.get("dhash")), None)
        hash_items.append({
            "sha256": sha,
            "dhash": dhash,
            "count": len(recs),
            "sample_name": recs[0].get("name", ""),
            "sample_brand": recs[0].get("brand", ""),
            "runs": sorted({x.get("run_id", "") for x in recs}),
        })
    dhash_clusters = build_dhash_clusters(hash_items, max_dist=6)

    # Within-deck repetition
    within_deck_repetition = []
    for r_id in run_ids:
        r_items = by_run_items[r_id]
        sku_counts = Counter(x["item_id"] for x in r_items if x.get("item_id"))
        sha_counts = Counter(x["image_sha256"] for x in r_items if x.get("image_sha256"))
        dup_skus = {k: v for k, v in sku_counts.items() if v > 1}
        dup_shas = {k: v for k, v in sha_counts.items() if v > 1}
        if dup_skus or dup_shas:
            within_deck_repetition.append({
                "run_id": r_id,
                "duplicate_skus": dup_skus,
                "duplicate_sha256": dup_shas,
            })

    # Pairwise matrices
    run_sku_sets = {r_id: {x["item_id"] for x in by_run_items[r_id] if x.get("item_id")} for r_id in run_ids}
    run_sha_sets = {r_id: {x["image_sha256"] for x in by_run_items[r_id] if x.get("image_sha256")} for r_id in run_ids}
    sku_overlap_matrix, sku_jaccard_matrix = compute_pairwise_matrices(run_ids, run_sku_sets)
    sha_overlap_matrix, sha_jaccard_matrix = compute_pairwise_matrices(run_ids, run_sha_sets)

    # Group A (run01..run04) & Group B (run05..run07) lag analysis
    group_a_runs = [r for r in ["run01", "run02", "run03", "run04"] if r in run_sku_sets]
    if not group_a_runs:
        group_a_runs = sorted([r for r in run_ids if runs_meta.get(r, {}).get("group") == "A"])
    group_b_runs = [r for r in ["run05", "run06", "run07"] if r in run_sku_sets]
    if not group_b_runs:
        group_b_runs = sorted([r for r in run_ids if runs_meta.get(r, {}).get("group") == "B"])
    group_c_runs = sorted([r for r in run_ids if runs_meta.get(r, {}).get("group") == "C"])

    lag_group_a = compute_lag_stats(group_a_runs, run_sku_sets, run_sha_sets)
    lag_group_b = compute_lag_stats(group_b_runs, run_sku_sets, run_sha_sets)

    # Cross-style & cross-occasion overlap (Group C vs A/B)
    cross_group_pairs = []
    ab_runs = group_a_runs + group_b_runs
    for rc in group_c_runs:
        for rab in ab_runs:
            sku_inter = len(run_sku_sets[rc] & run_sku_sets[rab])
            sha_inter = len(run_sha_sets[rc] & run_sha_sets[rab])
            if sku_inter > 0 or sha_inter > 0:
                cross_group_pairs.append({
                    "group_c_run": rc,
                    "group_c_style": runs_meta.get(rc, {}).get("style"),
                    "group_c_occasion": runs_meta.get(rc, {}).get("occasion"),
                    "ab_run": rab,
                    "ab_style": runs_meta.get(rab, {}).get("style"),
                    "ab_occasion": runs_meta.get(rab, {}).get("occasion"),
                    "sku_overlap": sku_inter,
                    "sha256_overlap": sha_inter,
                })

    # Per-slot breakdown
    per_slot = {}
    for slot_name in ("top", "outerwear", "bottom", "shoes"):
        s_recs = [r for r in records if r.get("slot") == slot_name]
        s_skus = {r["item_id"] for r in s_recs if r.get("item_id")}
        s_urls = {r["image_url"] for r in s_recs if r.get("image_url")}
        s_shas = {r["image_sha256"] for r in s_recs if r.get("image_sha256")}
        total = len(s_recs)
        per_slot[slot_name] = {
            "total_slots": total,
            "unique_skus": len(s_skus),
            "unique_image_urls": len(s_urls),
            "unique_image_sha256": len(s_shas),
            "sha256_repeat_rate": round(1.0 - (len(s_shas) / total), 4) if total else 0.0,
        }

    # Frequency table & deduplicated gallery (grouped by image_sha256, fallback image_url/item_id)
    freq_groups = defaultdict(list)
    for r in records:
        key = r.get("image_sha256") or r.get("image_url") or r.get("item_id") or "unknown"
        freq_groups[key].append(r)

    unique_gallery_dir = archive_dir / "clothing_images" / "unique_by_hash"
    unique_gallery_dir.mkdir(parents=True, exist_ok=True)

    frequency_table = []
    for key, recs in freq_groups.items():
        first = recs[0]
        distinct_skus = sorted({x["item_id"] for x in recs if x.get("item_id")})
        distinct_urls = sorted({x["image_url"] for x in recs if x.get("image_url")})
        runs_list = sorted({x.get("run_id", "") for x in recs})
        sample_local = next((x.get("local_image_path") for x in recs if x.get("local_image_path") and (archive_dir / x["local_image_path"]).exists()), None)

        if sample_local and first.get("image_sha256"):
            src_file = archive_dir / sample_local
            ext = src_file.suffix.lstrip(".") or "jpg"
            gal_name = f"{len(recs)}x_{first['image_sha256'][:10]}_{safe_slug(first.get('slot', ''), 12)}_{safe_slug(first.get('name', ''), 28)}.{ext}"
            shutil.copy2(src_file, unique_gallery_dir / gal_name)

        frequency_table.append({
            "key": key,
            "image_sha256": first.get("image_sha256"),
            "count": len(recs),
            "slot": first.get("slot", ""),
            "sample_brand": first.get("brand", ""),
            "sample_name": first.get("name", ""),
            "distinct_sku_count": len(distinct_skus),
            "sku_ids": distinct_skus,
            "image_urls": distinct_urls,
            "runs": runs_list,
            "sample_local_path": sample_local,
        })

    frequency_table.sort(key=lambda e: (-e["count"], e["slot"], e["sample_name"]))
    recurring_entries = [e for e in frequency_table if e["count"] >= 2]

    # Render contact sheets
    sheets_dir = archive_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for r_id in run_ids:
        render_deck_sheet(
            r_id,
            runs_meta.get(r_id, {}),
            by_run_items[r_id],
            archive_dir,
            sheets_dir / f"{r_id}_deck_sheet.jpg",
        )
    render_master_sheet(
        run_ids,
        runs_meta,
        by_run_items,
        archive_dir,
        sheets_dir / "all_runs_master_sheet.jpg",
    )
    render_recurring_sheet(
        recurring_entries,
        archive_dir,
        sheets_dir / "recurring_images_sheet.jpg",
    )

    # Copy key sheets to artifact-dir
    for name in ("recurring_images_sheet.jpg", "all_runs_master_sheet.jpg"):
        src = sheets_dir / name
        if src.exists():
            shutil.copy2(src, artifact_dir / name)
    for r_id in run_ids[:6]:
        src = sheets_dir / f"{r_id}_deck_sheet.jpg"
        if src.exists():
            shutil.copy2(src, artifact_dir / src.name)

    # Write CSV
    csv_path = archive_dir / "generated_items.csv"
    csv_fields = [
        "run_id", "group", "style", "occasion", "comment", "request_id",
        "outfit_index", "outfit_id", "direction", "slot", "item_id",
        "brand", "name", "price", "currency", "image_url", "image_sha256",
        "image_bytes", "image_width", "image_height", "dhash", "local_image_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in csv_fields})

    summary = {
        "totals": {
            "total_runs": len(run_ids),
            "total_outfits": total_outfits,
            "total_slots": total_slots,
            "downloaded_images": downloaded_count,
            "unique_sku_ids": len(sku_set),
            "unique_image_urls": len(url_set),
            "unique_image_sha256": len(sha_set),
            "recurring_image_groups_count": len(recurring_entries),
            "sku_repetition_rate": round(1.0 - (len(sku_set) / total_slots), 4) if total_slots else 0.0,
            "sha256_repetition_rate": round(1.0 - (len(sha_set) / downloaded_count), 4) if downloaded_count else 0.0,
        },
        "cross_sku_identical_image_urls": cross_sku_identical_urls,
        "different_urls_identical_bytes": different_urls_identical_bytes,
        "dhash_near_duplicate_clusters": dhash_clusters,
        "within_deck_repetition": within_deck_repetition,
        "pairwise_sku_overlap_matrix": sku_overlap_matrix,
        "pairwise_sku_jaccard_matrix": sku_jaccard_matrix,
        "pairwise_sha256_overlap_matrix": sha_overlap_matrix,
        "pairwise_sha256_jaccard_matrix": sha_jaccard_matrix,
        "lag_analysis": {
            "group_a": lag_group_a,
            "group_b": lag_group_b,
        },
        "cross_style_occasion_overlap": cross_group_pairs,
        "per_slot_breakdown": per_slot,
        "frequency_table": frequency_table,
    }

    (archive_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"ok": True, "totals": summary["totals"]}, indent=2))


if __name__ == "__main__":
    main()
