# AIWardrobe Product-Only Vision Filter → Cloudflare R2 → Supabase Pipeline

> **Scope:** Automated product-only / clean-background image filtering (`scripts/catalog-hub/apple-vision-filter.swift`, `vision-filter.mjs`), zero-dependency Cloudflare R2 object hosting (`r2-storage.mjs`), and idempotent `public.shop_catalog` publishing (`filter-and-publish-r2.mjs`).
> **Related Docs:** [`ZERO_BUDGET_BRAND_CATALOG_HUB.md`](./ZERO_BUDGET_BRAND_CATALOG_HUB.md), [`TEN_BRAND_ACTIVATION_CHECKLIST.md`](./TEN_BRAND_ACTIVATION_CHECKLIST.md), [`../STYLIST6_LICENSED_IMAGE_CACHE.md`](../STYLIST6_LICENSED_IMAGE_CACHE.md).

---

## 1. Architecture Overview

AIWardrobe's outfit composer and visual catalog require **product-only garment photographs on clean neutral studio backgrounds** (no on-body models, faces, hands, or cluttered outdoor backdrops). The pipeline filters candidate images locally before hosting optimized JPEGs on Cloudflare R2 and upserting verified rows into `public.shop_catalog`:

```
Local image dir or Catalog JSON (with alt/candidate Shopify images)
   │
   ▼
1. Apple Vision + Sharp Studio Gate (`apple-vision-filter.swift` + `vision-filter.mjs`)
   ├─ Rejects faces, full/upper-body humans, and 3+ body-pose keypoints (headless models, limbs, torsos)
   ├─ Rejects dark, cluttered, or outdoor backgrounds (outer 8% frame + 4-corner luma/stdDev/edge gate)
   └─ Picks the best clean product-only photo from up to 5 candidate images (`pickBestProductOnlyImage`)
   │
   ▼
2. Cloudflare R2 Optimization & Idempotent Upload (`r2-storage.mjs`)
   ├─ Sharp MozJPEG resize (`maxDimension=800`, `quality=78`, auto-rotate)
   ├─ Content-addressed SHA-256 object key: `<r2Prefix>/<key>-<sha256[0..12]>.jpg`
   ├─ `r2HeadObject` pre-check skips already-uploaded immutable objects (zero duplicate writes)
   └─ Public CDN: `https://pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev` (bucket `aiwardrobe-catalog`)
   │
   ▼
3. Supabase `public.shop_catalog` Upsert (`filter-and-publish-r2.mjs --apply-supabase`)
   ├─ Exact 17-column `shop_catalog` schema + Gate F currency honesty
   ├─ `source` ends with `-r2-product-only-no-model` + `description` tags `product-only · clean background`
   └─ Satisfies `hasProductOnlyCatalogProvenance`, `HOST_ALLOWLIST`, and `isCloudflareR2Url`
```

---

## 2. Two-Stage Product-Only Vision Filter

### Stage A: Native macOS Apple Vision (`scripts/catalog-hub/apple-vision-filter.swift`)

On macOS, `vision-filter.mjs` compiles `apple-vision-filter.swift` once via `swiftc -O` into `os.tmpdir()/aiwardrobe-apple-vision-filter-v1` (**never** inside the git repository) and runs `--jsonl-stdin` batch inference using three Vision framework detectors:

- **`VNDetectFaceRectanglesRequest`** → `faceCount`, `maxFaceConfidence`
- **`VNDetectHumanRectanglesRequest`** (both `upperBodyOnly = false` full-body and `upperBodyOnly = true` upper-body passes) → `humanCount`, `maxHumanConfidence`
- **`VNDetectHumanBodyPoseRequest`** → `poseCount`, `poseKeypointsCount` (counting keypoints with confidence `>= 0.2` to catch headless/cropped models, hands, legs, and torsos)

**Person/Model Rejection Rule (`reject_person_or_model`):**
- Rejected if `faceCount > 0`, OR `(humanCount > 0 && maxHumanConfidence >= 0.35)`, OR `poseKeypointsCount >= 3`.
- On non-macOS runners (e.g., Linux GitHub Actions), `vision-filter.mjs` applies an additional upper-frame skin-tone guard (`skinToneRatioUpper`) alongside the `sharp` background gate.

### Stage B: `sharp` Clean-Background Studio Gate (`analyzeBackgroundCleanliness`)

Samples the outer 8% perimeter frame (top, left, right, and adjusted bottom strips so standing shoes/trousers aren't penalized) plus the 4 corners, rejecting dark/cluttered/outdoor backdrops (`reject_busy_background`):

| Metric | Default Pass Threshold (`DEFAULT_BG_THRESHOLDS`) | Purpose |
| --- | --- | --- |
| `borderMeanLuma` | `>= 175` (0–255) | Ensures white, off-white, or light neutral studio backdrop |
| `borderStdDev` | `<= 32` | Rejects textured walls, foliage, or patterned backgrounds |
| `borderEdgeRatio` | `<= 0.14` (adjacent delta > 22 luma) | Rejects busy edges/lines around the perimeter |
| `cornerDelta` | `<= 55` | Rejects uneven outdoor/shadow lighting across corners |

When filtering multi-image Shopify catalogs (`extractShopifyCandidateImages(product, max = 6)`), `pickBestProductOnlyImage` politely fetches up to 5 candidate URLs (`AIWardrobeCatalogBot/1.0 (+https://aiwardrobe.app)`) and selects the first/best clean product-only photo instead of blindly failing when slot `[0]` is an on-body model shot.

---

## 3. Cloudflare R2 Storage, App & Stylist 6 Integration

### First-Party Bucket & Immutable SHA-256 Paths

- **Bucket:** `aiwardrobe-catalog`
- **Public CDN:** `https://pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev`
- **Client:** `scripts/catalog-hub/r2-storage.mjs` uses native `node:crypto` AWS SigV4 signing + `fetch` + `sharp` (zero extra npm dependencies).
- **Optimization:** `optimizeCatalogImageJpeg` outputs progressive MozJPEG (`maxDimension = 800`, `quality = 78`), uploaded with `cache-control: public, max-age=2592000, immutable`.
- **Idempotency (`r2HeadObject`):** Every object key embeds a 12-char SHA-256 prefix of the optimized JPEG bytes (`<r2Prefix>/<key>-<sha256.slice(0, 12)>.jpg`). Before uploading, `r2HeadObject` checks whether the object already exists (`HTTP 200` → skips upload; `HTTP 404` → uploads via `r2PutObject`).

### App, Provenance & Stylist 6 Wiring

1. **`hasProductOnlyCatalogProvenance`:** `filter-and-publish-r2.mjs` appends `-r2-product-only-no-model` to `source` and `product-only · clean background` to `description`, matching AIWardrobe's strict product-only catalog provenance checks.
2. **Stylist 6 Image Access (`scripts/stylist6/image_access.mjs`):** `pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev` (plus optional validated `process.env.R2_PUBLIC_HOST`) is registered in both `HOST_ALLOWLIST` and `FIRST_PARTY_INFERENCE_HOSTS` alongside `fyqpifmrsftsfqibhwhy.supabase.co` (`IMAGE_ACCESS_VERSION = 'image-access-v1'`).
3. **Mobile Client (`src/utils/imageUrl.ts`):** `isCloudflareR2Url(url)` detects `https://*.r2.dev` (and optional `EXPO_PUBLIC_R2_PUBLIC_URL` host), and `getOptimizedImageUrl` returns pre-optimized R2 JPEG URLs untouched without query-parameter mangling.

---

## 4. Environment Variables, CLI Usage & Visual QA

### Local `.env` / GitHub Actions Secrets (Never Commit Real Keys)

Add these to local `.env` (gitignored; placeholders exist in `.env.example`) or GitHub Repository Secrets:

```bash
# Cloudflare R2 (local scripts / GitHub Actions only — never EXPO_PUBLIC_*)
R2_ACCOUNT_ID=
R2_BUCKET=aiwardrobe-catalog
R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
R2_PUBLIC_URL=https://pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev
R2_ACCESS_KEY_ID=
R2_SECRET_ACCESS_KEY=

# Supabase write credentials (required ONLY for --apply-supabase)
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=
```

### NPM Scripts & CLI Commands

Default mode is always `--dry-run` (no R2 uploads and no Supabase writes unless `--upload-r2` or `--apply-supabase` is explicitly passed; an explicit `--dry-run` always wins):

```bash
# 1. Dry-run visual QA on a local image directory with contact sheets (written outside repo)
npm run shop:hub:filter-r2:dry -- \
  --input-dir /path/to/raw_photos \
  --max-items 60 \
  --contact-sheet \
  --out-dir /tmp/aiwardrobe-r2-qa

# 2. Filter catalog JSON files, generate QA contact sheets, and upload clean images to R2 (no DB write yet)
npm run shop:hub:filter-r2 -- \
  --catalog-json data/shop_catalog_cos.json,data/shop_catalog_massimo_dutti.json \
  --max-items 50 \
  --concurrency 4 \
  --r2-prefix catalog/product-only \
  --contact-sheet \
  --upload-r2 \
  --out-dir /tmp/aiwardrobe-r2-catalog

# 3. Inspect /tmp/aiwardrobe-r2-catalog/qa_passed_sheet.jpg and qa_rejected_sheet.jpg before publishing!

# 4. Apply filtered R2-backed rows to Supabase public.shop_catalog (once SUPABASE_SERVICE_KEY is set in .env):
npm run shop:hub:filter-r2 -- \
  --catalog-json data/shop_catalog_cos.json,data/shop_catalog_massimo_dutti.json \
  --max-items 50 \
  --upload-r2 \
  --apply-supabase \
  --out-dir /tmp/aiwardrobe-r2-apply
```

#### Exact `filter-and-publish-r2.mjs` CLI Flags

- `--input-dir <dir>` — recursively scan a local directory of `.jpg/.jpeg/.png/.webp/.avif` images
- `--catalog-json <file1,file2,...>` — filter catalog JSON files (checking `image_url` + `alt_images` / `candidate_images`)
- `--max-items <N>` (default: `100`) / `--concurrency <N>` (default: `4`)
- `--r2-prefix <prefix>` (default: `catalog/product-only`)
- `--upload-r2` — optimize JPEG, check `r2HeadObject`, upload missing objects to R2
- `--apply-supabase` — batch upsert (`100`/batch on `id`) filtered R2-backed rows to `public.shop_catalog` using `SUPABASE_URL` + `SUPABASE_SERVICE_KEY`
- `--out-dir <dir>` — writes `filter_report.json`, `passed_catalog_r2.json`, `rejected_items.json`
- `--contact-sheet` — generates `qa_passed_sheet.jpg` and `qa_rejected_sheet.jpg` via `sharp` inside `--out-dir`
- `--dry-run` — default safety mode (overrides `--upload-r2` and `--apply-supabase`)

#### GitHub Actions Integration

[`.github/workflows/catalog-hub-sync.yml`](../../.github/workflows/catalog-hub-sync.yml) includes a guarded optional R2 step triggered only when `workflow_dispatch` input `upload_r2` is `true` and `R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY` / `R2_ENDPOINT` / `R2_BUCKET` secrets are configured. It uploads `filter_report.json` alongside `sync_report.json` and never commits images or secrets.

---

## 5. AIWardrobe Compliance & Hard Gates (`AGENTS.md` & `docs/STYLIST6_NORTH_STAR.md`)

- **Technical Allowlisting ≠ Merchant Licensing:** Allowing `pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev` in `HOST_ALLOWLIST` / `FIRST_PARTY_INFERENCE_HOSTS` reflects ownership of the first-party R2 bucket (`aiwardrobe-catalog`), **not** third-party merchant image-hosting or external AI-inference rights. Populating `public.catalog_photo_cache_v1` still requires explicit documented `rights_basis`, `hostingPermission`, and `externalAiInferencePermission` via `scripts/stylist6/ingest_licensed_product_photos.mjs` (see [`../STYLIST6_LICENSED_IMAGE_CACHE.md`](../STYLIST6_LICENSED_IMAGE_CACHE.md)).
- **Visual QA Before Publishing:** Always inspect `qa_passed_sheet.jpg` and `qa_rejected_sheet.jpg` in a scratch/tmp directory before running `--apply-supabase`. Never commit downloaded merchant imagery, contact sheets, or compiled Swift binaries into the repository.
- **Gate F Currency & Availability Honesty:** Every upserted row enforces a verified 3-letter ISO currency (never defaulted), positive finite price, HTTPS URLs, non-apparel filtering, and honest `Check at store` availability (never fabricating `live_in_stock`).
- **Stylist 5 & Production Isolation:** Only `public.shop_catalog` is written when `--apply-supabase` is explicitly passed. Production Stylist 5 (`generate-outfits`), RLS/JWT/HMAC boundaries, quota accounting, and Stylist 6 human blind-evaluation release gates remain untouched.
