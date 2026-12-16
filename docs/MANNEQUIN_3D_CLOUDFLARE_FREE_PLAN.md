# AIWardrobe — Rebuilt Master Plan: 3D Mannequin & Neural Multi-Garment Try-On (Stage A: Cloudflare Free Tier, $0/mo)

> **Status:** Rebuilt & Verified Blueprint (Stage A — $0 Free Usage on Cloudflare Free)  
> **Worktree / Base SHA:** `mannequin_try_on_system` (`00663a2220dd67dd82d4cbd7b6978bc08e5e0932`)  
> **Target Budget:** **$0 / month** (Cloudflare Free Tier + local Apple M4 + existing Supabase/OpenRouter instruments)  
> **Client Display Mode:** Pre-rendered Three.js multi-angle 3D studio renders (`Front` / `3/4 L` / `3/4 R`) — **zero new native iOS dependencies**, works immediately in Expo Go and existing builds  
> **Non-Negotiable Guards:** Preserve Stylist 5/6 production & staging contracts, Supabase JWT/RLS/auth, `retainSourcePhoto: false`, honest asset rights (no unlicensed merchant inference), and real-photo visual inspection before claiming success.

---

## 1. Core Architectural Decisions (Rebuilt From Verified Findings)

1. **Scrap 2D SVG / Cutout Pasting Completely:**
   - Remove the uncommitted 2D SVG puppet and `sharp` cutout-pasting experiment (`mannequinDeriver.js`, `mannequinRenderer.js`, 2D SVG `MannequinCanvas.tsx`). Keep only the reusable DB migration (`20261215000001_body_profiles_mannequin_spec.sql`), auth/subscription guards (`subscriptionGuard.js`), SSRF protections, and navigation entry points.
2. **Smooth Sculpted 3D Mannequin Bank in Cloudflare R2 (Zero Runtime WebGL Needed):**
   - **Why one smooth sculpted base mesh beats mismatched third-party rigs:** Visually testing `free-3d-pose-reference-pack/mannequins/female.glb` showed segmented wooden ball-joint gaps, and Quaternius `Casual.glb` is a clothed low-poly character—neither matches the smooth studio look of [assets/images/mannequin_front.jpg](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/mannequin_try_on_system/assets/images/mannequin_front.jpg).
   - Instead, deform your existing sculpted studio 3D mannequin ([assets/models/mannequin_male.glb](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/mannequin_try_on_system/assets/models/mannequin_male.glb)) smoothly in vertex space across **both male and female anthropometric builds** (shoulders, chest/bust contour, waist taper, hips/pelvis, thighs, calves, arm thickness, and height—with the faceless head shell strictly locked and undeformed in skinned world space).
   - **Why pre-rendering solves Cloudflare's WebGL limit:** Cloudflare Browser Rendering's standard headless Chromium has no GPU (`webgl` returns `null`). Pre-rendering **216 canonical 3D body buckets** once locally on your Apple M4 (~90 seconds total at ~400 ms/bucket via local Chrome + Three.js) and uploading to **Cloudflare R2** (~80 MB, 0.8% of the free 10 GB tier, **$0 egress forever**) gives **< 15 ms edge lookups** and unlocks **cross-user catalog outfit caching**.
   - Every bucket stores **Two Synchronized 3D Passes**:
     - **Pass A — Studio RGB (`768×1024`):** `front_rgb.png`, `left34_rgb.png`, `right34_rgb.png` (smooth matte-grey studio lighting).
     - **Pass B — Exact 3D Semantic Body-Part Mask (`768×1024`):** `front_mask.png` color-coded by true 3D vertex region (`background`, `head_lock`, `neck`, `torso`, `arms`, `pelvis`, `legs`, `feet`) — completely eliminates noisy 2D DensePose/SCHP parsing models and locks the mannequin's head & studio backdrop against drift.
3. **Stage 2 Neural Garment Draping on Cloudflare Workers AI Free Tier (`@cf/black-forest-labs/flux-2-klein-4b`):**
   - **Verified Official Cloudflare API Constraints (`developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/`):**
     - Request format: **`multipart/form-data` only** (never JSON).
     - Steps: **Fixed at `4`** (distilled rectified-flow transformer, **Apache 2.0** commercial license).
     - Input image limit: **At most 4 input images (`input_image_0`..`input_image_3`)**, each strictly **`< 512×512`** (we resize inputs cleanly to `<= 480px`).
     - Output format: Base64 JSON (`{ image }` in Workers AI binding / `{ result: { image } }` in REST v4), output size `256–1920` (we render `768×1024`).
   - **Exact 1-Pass vs. 2-Pass Routing (Driven by the 4-Image Cap):**
     - **1–3 garments** (`mannequin` + up to 3 items = `<= 4` inputs): **1 single pass** → `~126 Neurons` (**~79 free uncached outfits/day** inside Cloudflare's `10,000 Neurons/day` free cap).
     - **4 garments** (`mannequin` + `top` + `bottom` + `layer` + `shoes` = `5` images): **2 passes** — Pass 1 (`[mannequin, top, bottom, shoes]`) → Pass 2 (`[pass1_under_512, layer]`) → `~241 Neurons` (**~41 free uncached 4-piece outfits/day**).
   - **Auth Choice:** Use a scoped **`CLOUDFLARE_API_TOKEN`** (`Account · Workers AI · Read + Run`) + **`CLOUDFLARE_ACCOUNT_ID`** for scripts/CI and native `env.AI.run(...)` binding inside the deployed Worker—avoiding interactive `cf` OAuth token-refresh issues.

---

## 2. Verified Cloudflare Free Tier Budget & Hard Limits (Stage A: $0/mo)

| Cloudflare Service | Free Tier Limit (Permanent) | Stage A Role & Guardrails |
|---|---|---|
| **Workers AI (`@cf/black-forest-labs/flux-2-klein-4b`)** | **10,000 Neurons / day** (resets 00:00 UTC; hard stops at 10K with **$0 overage**) | 1-pass (≤3 items): `~126 Neurons` (~79/day free). 2-pass (4 items): `~241 Neurons` (~41/day free). Hard safety cap at `9,500 Neurons/day` + per-user daily quota (3–5 uncached renders/user/day). |
| **R2 Object Storage** | **10 GB storage**, **1M writes/mo**, **10M reads/mo**, **$0.00 egress forever** | Hosts 216 pre-rendered 3D mannequins (~80 MB) + cached dressed outfit WebP renders. Repeat catalog try-ons cost **0 Neurons** and resolve in **< 50 ms**. |
| **Workers** | **100,000 requests / day**, 10 ms CPU/req (I/O wait excluded) | Verifies Supabase JWT, enforces SSRF + per-user quotas, checks R2 cache, invokes `env.AI.run(...)`, writes R2 cache. |
| **AI Gateway** | **Free** | Caching, Neuron/latency analytics, retries, circuit-breaker visibility. |
| **D1 Database** | **5M reads/day, 100K writes/day** free | Atomic daily Neuron counter (global + per-user) protecting the shared 10K free pool. |

---

## 3. End-to-End Architecture

```mermaid
flowchart TD
  U["User Uploads 1 Real Photo"] --> S1["Stage 1: Zero-GPU 3D Body Derivation ($0)<br/>MediaPipe Pose Landmarker Heavy (33 3D Landmarks)<br/>+ OpenRouter :free VLM Build Verification<br/>(Raw photo discarded immediately)"]
  S1 --> BUCKET["Quantize to Nearest 3D Bucket<br/>(2 genders x 3 height x 3 S/H x 3 waist x 4 mass = 216 buckets)"]
  BUCKET --> DB["Save BodySpec3D + mannequinBucketId<br/>in Supabase body_profiles"]

  BUCKET --> R2M["Cloudflare R2: Pre-Rendered 3D Mannequin Bank<br/>(mannequin_male.glb deformed smoothly for male & female;<br/>front + 3/4 L/R RGB + Pass B 3D Semantic Mask)"]
  R2M -->|"Instant < 15 ms edge fetch"| APP_BARE["Mobile App: Multi-Angle 3D Studio Viewer<br/>(Front / 3/4 L / 3/4 R via MediaImage; Zero WebView Dep)"]

  GAR["User Selects 1 to 4 Garments<br/>(Top, Bottom, Outerwear, Dress, Shoes)"] --> CFW["Cloudflare Worker: POST /v1/tryon/render<br/>(Supabase JWT + Tier + SSRF Check)"]
  CFW --> R2C{"Cloudflare R2 Outfit Cache<br/>Catalog: catalog/v1/{bucketId}/{outfitHash}.webp<br/>Private: private/v1/{userId}/{bucketId}/{outfitHash}.webp"}
  R2C -->|"Cache HIT (< 50 ms, 0 Neurons, $0)"| APP_DRESSED["Mobile App: Dressed 3D Mannequin<br/>(Bare 3D / Dressed Compare Toggle)"]
  R2C -->|"Cache MISS"| QUOTA{"D1 Quota Gate<br/>Per-user <= 5/day & Global <= 9,500 Neurons/day"}
  QUOTA -->|"Exhausted"| LIMIT["Honest HTTP 429 (Resets 00:00 UTC)<br/>Never falls back to fake 2D cutouts"]
  QUOTA -->|"Allowed"| AIGW["Cloudflare AI Gateway (Free)"]
  AIGW -->|"1-3 garments: 1 pass (~126 Neurons)<br/>4 garments: 2 passes (~241 Neurons)"| FLUX["Cloudflare Workers AI<br/>@cf/black-forest-labs/flux-2-klein-4b<br/>multipart/form-data, <=4 inputs, each <512x512"]
  FLUX --> LOCK["3D-Mask Head/BG Lock & Drift Guard<br/>Verify BG drift < threshold + lock Pass A head via Pass B Mask<br/>Save WebP to R2 Cache"]
  LOCK --> APP_DRESSED
```

---

## 4. Data Contracts & R2 Cache Isolation

### A. `BodySpec3D` (`src/types/mannequin.ts`)
```ts
export type MannequinGenderModel = 'male' | 'female';
export type BodyBuildType = 'ectomorph' | 'average' | 'mesomorph' | 'endomorph' | 'hourglass' | 'pear';

export interface BodySpec3D {
  version: '3d_v1';
  source: 'mediapipe_vlm_free' | 'sam_3d_body_modal';
  genderModel: MannequinGenderModel;
  mannequinBucketId: string; // e.g. "m_h2_sh2_wt0_b2" or "f_h1_sh0_wt1_b3"
  bodyType: BodyBuildType;
  ratios: {
    shoulderToHip: number;
    waistToHip: number;
    torsoToLeg: number;
    relativeMassIndex: number; // 0.0 (lean) -> 1.0 (heavy)
  };
  estimatedMeasurementsCm: {
    heightCm: number | null;
    shoulderWidthCm: number;
    chestCm: number;
    waistCm: number;
    hipsCm: number;
    inseamCm: number;
  };
  framing: 'full_body' | 'three_quarter_body' | 'upper_body';
  confidence: { overall: number; lowerBody: 'high' | 'medium' | 'low' };
  unknowns: string[];
  mannequinViews: { frontUrl: string; left34Url: string; right34Url: string };
  retainSourcePhoto: false;
  derivedAt: string;
}
```

### B. R2 Object Keys & Privacy Separation
- **3D Mannequin Bank (Public CDN):** `mannequins/v1/{bucketId}/{front_rgb.png, left34_rgb.png, right34_rgb.png, front_mask.png, meta.json}`
- **Catalog Outfit Cache (Shared across users in same bucket ONLY when 100% of items are verified public catalog SKUs):** `tryon-cache/catalog/v1/{bucketId}/{sha256(sortedSkuIds + tuckPolicy)}.webp`
- **Private Wardrobe Cache (Strictly user-scoped & authenticated whenever ANY item is user-uploaded):** `tryon-cache/private/v1/{userId}/{bucketId}/{sha256(sortedGarmentHashes + tuckPolicy)}.webp`

---

## 5. Phased Execution Plan (With Exact Current Status)

### Phase 0 — 3D Mannequin Quality Fix + Live Cloudflare Free Bake-Off *(Hard Go/No-Go Gate)*
1. **Fix 1 remaining mesh defect in [render_3d_samples.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/mannequin_try_on_system/scripts/mannequin-v2-bakeoff/render_3d_samples.mjs):**
   - Tighten the head-lock deformation cutoff (stop deformation below neck base `yn <= 0.78` and exclude head-bone vertices via `skinIndex` bone IDs for `spine.005`/`spine.006`/`face` rather than raw Y height alone) so the faceless studio head shell stays 100% smooth and invariant across all 5 builds.
   - Re-verify [mannequins_3d_overview.png](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/mannequin_try_on_system/scripts/mannequin-v2-bakeoff/output/mannequins_3d/mannequins_3d_overview.png) visually.
2. **Run Live Cloudflare Free Bake-Off via [run_cloudflare_bakeoff.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/mannequin_try_on_system/scripts/mannequin-v2-bakeoff/run_cloudflare_bakeoff.mjs):**
   - **Licensed/First-Party Inputs ONLY:** 5 open-license real people (`person_01_slim_m`, `person_02_slim_f`, `person_05_ath_m1`, `person_08_curvy_f2`, `person_09_endo_m1` — `CC BY` / `CC BY-SA`) × 3 first-party bundled outfits (`assets/images/basic_*.png` — zero third-party merchant photos):
     - **Outfit A (1-Pass Control, 3 garments):** `basic_white_tshirt` + `basic_brown_pants` + `basic_brown_loafers` (`~126 Neurons`).
     - **Outfit B (2-Pass, 4 garments):** Pass 1 (Outfit A) → Pass 2 (`+ basic_cardigan`) (`~241 Neurons`).
     - **Outfit C (2-Pass, 4 garments):** Pass 1 (`basic_polo_navy` + `basic_white_trousers` + `basic_grey_loafers`) → Pass 2 (`+ basic_zip_hoodie`) (`~241 Neurons`).
   - Run `--limit=3` first (~607 Neurons, 6% of 1 free day), inspect `cf_01_sheet.png`–`cf_03_sheet.png` visually, refine prompt/guidance if needed, then run all 15 cases (~3,035 Neurons, 30% of 1 free day, hard-capped at `3,500 Neurons`).
   - **Hard Exit Gate:** Real fabric folds, accurate garment color/cut, visible body-proportion differences across the 5 subjects, clean 2-pass outerwear layering, and low background/head drift (`bgDriftPct < 15%` outside garment silhouette). If `flux-2-klein-4b` fails visual inspection even after prompt tuning, stop and evaluate `flux-2-klein-9b` or local/Modal `OmniTry` before touching app integration.

---

### Phase 1 — Cleanup 2D Cutout Code + Build & Upload 216-Bucket 3D Bank to Cloudflare R2
- #### [DELETE] Old 2D SVG / Cutout-Pasting Files
  - `backend/api/services/mannequinDeriver.js`, `backend/api/services/mannequinRenderer.js`, `__tests__/backend/mannequinDeriver.test.js`, `__tests__/backend/mannequinRenderer.test.js`.
- #### [NEW] `scripts/mannequin-3d/build_mannequin_bank.mjs` & `upload_bank_to_r2.mjs`
  - Pre-renders all **216 canonical 3D mannequins** (`Pass A` front + 3/4 L/R + `Pass B` 3D semantic mask + `meta.json`) locally on Apple M4 (~90 s total, $0) and uploads to Cloudflare R2 bucket `aiwardrobe-mannequin-v2` via `cf r2` / S3 API.

---

### Phase 2 — Stage 1: Zero-GPU Photo → 3D Body Spec Derivation ($0)
- #### [NEW] `backend/mannequin-stage1/deriveBodySpec3d.mjs` (or Python MediaPipe worker)
  - Extracts 33 true 3D world landmarks + person segmentation mask via **Google MediaPipe Pose Landmarker Heavy** (Apache 2.0, CPU ~60 ms, $0).
  - Verifies build mass, waist taper, and male/female mannequin selection via existing **OpenRouter `:free` VLM** (`nvidia/nemotron-3.5-super-vl:free` → fallback `google/gemma-4-31b-it:free` using existing `OPENROUTER_API_KEY`).
  - Maps the resulting continuous 3D vector to the closest `mannequinBucketId` in `manifest.json`, stores `BodySpec3D` in Supabase `body_profiles`, and discards the raw photo immediately (`retainSourcePhoto: false`).
  - *(Optional future drop-in: Meta `SAM 3D Body` on Modal's $30/mo free L4 tier.)*

---

### Phase 3 — Cloudflare Worker + AI Gateway + D1 Quota + R2 Cache
- #### [NEW] `backend/cloudflare-tryon/` (`cloudflare.config.ts` via `cf` CLI, `src/index.ts`, `src/quota.ts`, `src/ssrf.ts`, `src/driftLock.ts`, `migrations/0001_quota.sql`)
  - Uses Cloudflare's `cf` CLI (per project `cf-cli` skill, since no Wrangler config exists yet).
  - `POST /v1/mannequin/resolve`: Verifies Supabase JWT → returns R2 `frontUrl`, `left34Url`, `right34Url` for the user's `mannequinBucketId`.
  - `POST /v1/tryon/render`:
    1. Verifies Supabase JWT, subscription/trial status, and SSRF-safe garment URLs.
    2. Checks R2 cache (`catalog/v1/...` or `private/v1/{userId}/...`) → returns `< 50 ms` hit at `0 Neurons`.
    3. Enforces D1 per-user daily cap (`<= 5` uncached renders/user/day) and global Stage A ceiling (`<= 9,500 Neurons/day`).
    4. Resizes inputs strictly `< 512×512`, builds `multipart/form-data`, calls `env.AI.run('@cf/black-forest-labs/flux-2-klein-4b', { multipart: { body, contentType } })` (1 pass for 1–3 items, 2 passes for 4 items) via Cloudflare AI Gateway.
    5. Runs 3D-mask head/background lock & drift guard, writes final WebP to R2, returns URL + telemetry.
- #### [MODIFY] `backend/api/routes/mannequinTryon.js` & `backend/supabase/functions/mannequin-tryon/index.ts`
  - Delegate try-on calls cleanly to the Cloudflare Worker (with shared HMAC secret + forwarded JWT), maintaining backward-compatible client contracts.

---

### Phase 4 — Mobile App Integration (Zero New Native Dependencies)
- #### [REPLACE] `src/components/MannequinCanvas.tsx`
  - Removes 2D SVG puppet. Displays the user's 3D studio mannequin (`Front` / `3/4 L` / `3/4 R` switcher pills via `MediaImage`) and smoothly crossfades into the neural-draped dressed outfit with a `Bare 3D / Dressed` compare toggle.
- #### [MODIFY] `screens/MannequinTryOnScreen.tsx`, `src/services/mannequinService.ts`, `src/types/mannequin.ts`, `screens/BodyProfileScreen.tsx`
  - Wire `BodySpec3D`, clear stage progress (`Analyzing 3D proportions…` → `Loading 3D mannequin…` → `Draping outfit…`), single-item & multi-item toggles, honest daily-free-limit messaging (`HTTP 429`), and fix `BodyProfileScreen.tsx` so `derivedSpec` refreshes on spec updates for the same profile ID.
  - Keep Stylist 5 / Stylist 6 untouched.

---

## 6. Verification & Scaling Matrix

### Verification Checklist (Before Declaring Production Ready)
- **Phase 0 Visual Gate:** Independent inspection of all 15 `cf_01_sheet.png`–`cf_15_sheet.png` contact sheets (real people × first-party 3-item 1-pass & 4-item 2-pass outfits).
- **Worker & Backend Automated Suites:** Cloudflare Worker Vitest suite (JWT, SSRF, R2 catalog vs. private cache isolation, D1 9,500-Neuron cap, `<512×512` enforcement), `cd backend/api && npm test`, root `npx jest`, `npm run typecheck`, `npm run lint` (0 errors), `test:navigation-links`, `test:media-rendering`, `test:asset-formats`, `secret-scan.mjs`.
- **Full Real-Photo Evaluation + Live iOS Simulator E2E:** Re-run 22-case real-photo evaluation + `cross_body_comparison.png` + `layering_progression.png`, plus live iOS Simulator upload → 3D mannequin → multi-item try-on smoke test with real screenshots.

### Scaling Path (Zero Rewrite When Outgrowing Stage A)
| Stage | Volume | Change Required | Est. Monthly Cost |
|---|---|---|---|
| **Stage A (Current Target)** | ≤79 3-item or ≤41 4-item uncached outfits/day + unlimited R2 cache hits | Cloudflare Free (`10K Neurons/day` + R2 10 GB + Workers 100K/day + D1 + AI Gateway) | **$0 / mo** |
| **Stage B (Early Growth)** | 2,500–50,000 uncached outfits/mo | Flip Cloudflare Workers Paid ($5/mo); `flux-2-klein-4b` at `$0.0014` (1-pass) / `$0.0027` (2-pass) + R2 cross-user cache | **$5–$65 / mo** |
| **Stage C (Scale + Pro Tier)** | 50,000–500,000+ outfits/mo | Same edge stack + optional Pro-tier `flux-2-klein-9b` (`~$0.022`/outfit) + Cloudflare Queues + optional Modal `SAM 3D Body` | **$65–$300+ / mo** |

---

## 7. Exact Command to Start Phase 0 Live Bake-Off
Create a scoped Cloudflare API Token (**Profile → API Tokens → Create Token** with `Account · Workers AI · Read` and `Run`) and run:

```bash
export CLOUDFLARE_ACCOUNT_ID="<your-account-id>"
export CLOUDFLARE_API_TOKEN="<your-workers-ai-token>"

# Test 3 cases first (~607 Neurons = ~6% of free daily tier)
node scripts/mannequin-v2-bakeoff/run_cloudflare_bakeoff.mjs --limit=3
```
