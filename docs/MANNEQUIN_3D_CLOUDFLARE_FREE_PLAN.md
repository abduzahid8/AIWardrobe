# AIWardrobe — Master Plan: 3D Mannequin & Neural Multi-Garment Try-On (Stage A: Cloudflare + Modal Starter)

**Status:** Phase 0 passed for core sequential bottoms + tops draping. Phase 1 built, validated, and uploaded the complete 216-bucket mannequin bank to Cloudflare R2. Stage 1 commit `15dab943` is accepted as the v1 engineering baseline with its known clothed-silhouette accuracy limitation. Phase 3 backend implementation and local automated checks are complete; live deployment and mobile UI wiring remain pending.

**Implementation Base:** `feat/mannequin-3d-cloudflare-plan` (`10dc35961e9584facb6ecc84b02344c5a1df530b`)

**Target Budget:** $0 effective monthly spend within Cloudflare Free usage and Modal Starter's stated $30/month compute credits. Confirm the current Modal credit, billing, and overage behavior before enabling production traffic; stop or reject inference when the available budget is exhausted.

**Client Display Mode:** Pre-rendered Three.js multi-angle 3D studio renders (Front / 3/4 L / 3/4 R) — zero new native iOS dependencies, works immediately in Expo Go and existing builds

**Non-Negotiable Guards:** Preserve Stylist 5/6 production & staging contracts, Supabase JWT/RLS/auth, `retainSourcePhoto: false`, explicit user consent before processing a personal body photo, honest asset rights (no unlicensed third-party merchant inference), and real-photo visual inspection before claiming success.

---

## 0. Agent Execution Guardrails (Read Before Running Phase 0)

1. **Workspace & Base:** Work from `feat/mannequin-3d-cloudflare-plan`, starting at commit `10dc35961e9584facb6ecc84b02344c5a1df530b`. Do not switch back to `main` or `mannequin_try_on_system`.
2. **No Interactive Cloudflare OAuth:** Cloudflare Worker/R2/D1 automation must use scoped environment credentials; do not launch interactive `cf auth login` or `wrangler login`. Workers AI credentials are no longer part of this architecture.
3. **Gitignored Evaluation Assets:** `scripts/mannequin-eval/dataset/` and bake-off outputs are intentionally excluded via `.gitignore`. The six-bucket builder does not need real-person photos; never fabricate evaluation data or copy personal photos into a fresh checkout without a legitimate need and rights.
4. **Phase 0 Asset Rights:** The completed FASHN evaluation used local 3D mannequin renders and first-party garment assets. Any later third-party or personal-photo processing requires verified source/license metadata and, for personal photos, explicit informed opt-in.
5. **Personal Photo Consent & Data Minimization:** Any user's own body photo requires explicit, informed opt-in before upload or third-party processing. Never infer gender identity or other sensitive attributes; mannequin model selection must be user-controlled. Process only the body measurements needed for the chosen feature, do not persist the source photo, and verify `retainSourcePhoto: false` through the actual implementation and storage path.
6. **Stylist Quality & Release Claims:** Keep Stylist 5/6 contracts and production untouched. Do not equate a successful model call, `NVIDIA_APPLIED`, green CI, or a full set of renders with fashion quality. Inspect actual output photos and follow the Stylist North Star's human-evaluation and release gates before making quality or production claims.

---

## 1. Core Architectural Decisions (Verified Findings)

* **Retire the v1 2D SVG / Cutout-Pasting Backend:**
  * Phase 1 removes `backend/api/services/mannequinDeriver.js`, `backend/api/services/mannequinRenderer.js`, and their obsolete backend unit tests. Authenticated API routes remain registered and return an explicit unavailable response until the new Modal path is integrated; preserve `subscriptionGuard.js`, extracted SSRF-safe image loading, the reusable DB migration (`20261215000001_body_profiles_mannequin_spec.sql`), and navigation entry points.

* **Smooth Sculpted 3D Mannequin Bank in Cloudflare R2 (Zero Runtime WebGL Needed):**
  * **Why one smooth sculpted base mesh beats mismatched third-party rigs:** Testing `free-3d-pose-reference-pack/mannequins/female.glb` showed segmented wooden ball-joint gaps, and Quaternius `Casual.glb` is a clothed low-poly character — neither matches the smooth studio aesthetic of `assets/images/mannequin_front.jpg`.
  * Instead, deform the existing sculpted studio 3D mannequin (`assets/models/mannequin_male.glb`) smoothly in vertex space across anthropometric builds (shoulders, chest/bust contour, waist taper, hips/pelvis, thighs, calves, arm thickness, and height — with the faceless head shell locked and undeformed via bone-ID skin weights). The user selects the mannequin model; do not infer gender identity.
  * **Every bucket stores synchronized 3D renders and pose data:**
    * **Pass A — Studio RGB (768×1024):** `front_rgb.png`, `left34_rgb.png`, `right34_rgb.png` (smooth matte-grey studio lighting).
    * **Pass B — Exact 3D Semantic Body-Part Mask (768×1024):** `front_mask.png` color-coded by true 3D vertex region (`background`, `head_lock`, `neck`, `torso`, `arms`, `pelvis`, `legs`, `feet`) — eliminates noisy 2D DensePose/SCHP parsing and locks the mannequin head and studio backdrop against drift.
    * **DWPose cache:** `front_dwpose.json` stores precomputed normalized whole-body keypoints from the same front render, avoiding a repeated person-pose detection pass. Validate the JSON against the selected FASHN wrapper before using it as runtime conditioning.

* **Stage 2 Neural Garment Draping on Modal Starter (NVIDIA L4):**
  * Run Apache-2.0 FASHN VTON v1.5 with bf16 inference on the Modal L4 endpoint. Keep its non-commercial NVIDIA SegFormer-derived Human Parser out of the runtime path: use the verified compatible parser stub/adapter with `segmentation_free=True` and `garment_photo_type="flat-lay"`. These settings bypass segmentation masks but upstream still imports, initializes, and calls the parser unless the wrapper is adapted; the tested stub is required until that adapter is made explicit.
  * In CI, audit the locked runtime dependency environment with `pip-licenses` against a reviewed allowlist. FASHN code/model licensing is not a blanket claim that every Python dependency is Apache-2.0; record and approve each dependency license, and fail CI if the restricted parser package/model is present.
  * **Locked v1 outfit behavior:** Run sequential `bottoms` → `tops` or `one-pieces` passes over the 3D body. A chosen cardigan, jacket, or hoodie is the active `tops` garment; do not promise an open-front layer will preserve a visible inner shirt. Keep the mannequin's neutral studio footwear. Open-front layering and custom/shoppable shoes are Stage B/C enhancements.
  * **Credit guard:** Modal Starter is targeted to the stated $30/month free compute-credit allocation. D1 tracks per-user quotas and a global spend/credit ceiling; reserve before dispatch, settle actual usage after completion, and fail closed at the configured ceiling. Never assume credits imply unlimited or permanently free inference.

---

## 2. Stage A Budget, Limits & Service Boundaries

| Service | Budget / limit | Stage A role & guardrails |
| --- | --- | --- |
| **Cloudflare R2** | Free-tier storage/operations subject to current account limits; no egress fees | Stores 216 mannequin bundles (renders, semantic mask, DWPose JSON, metadata) and private/shared cached outfit renders with strict namespace isolation. |
| **Cloudflare Workers** | Free-tier request/CPU limits apply | Verifies Supabase JWT, validates inputs and image provenance, performs SSRF-safe media handling, checks R2 cache, consults D1 quotas, and calls the authenticated Modal endpoint. |
| **Cloudflare D1** | Free-tier read/write limits apply | Atomic per-user daily quota and global monthly credit budget/reservation ledger. Reject before dispatch at either configured cap. |
| **Modal Starter L4** | Target: $30/month compute credits; current applicability and overage behavior must be confirmed | Hosts FASHN VTON v1.5 in bf16. Use only within confirmed credit/budget caps; no Cloudflare Workers AI or FLUX.2 Klein calls. |
| **Catalog cache** | R2 object operation limits apply | Repeat verified public-SKU compositions can share a cache entry; any private/user-uploaded item forces user-scoped keys. |

---

## 3. End-to-End Architecture

1. **Photo Upload & Stage 1 Derivation (Runs once per user profile):** With explicit user opt-in, the backend runs Apache-2.0 MediaPipe Pose Landmarker Heavy on CPU to obtain 33 3D world landmarks and an in-memory person segmentation mask, derives only visible proportions, and deterministically maps them against the checked-in parameters exported from the actual Phase 1 manifest. OpenRouter VLM refinement requires both a server-side `STAGE1_ENABLE_OPENROUTER_VLM=true` flag and an explicit per-request opt-in; default processing stays local. Persist `BodySpec3D` only when an authenticated owned `bodyProfileId` is supplied. Image bytes stay in memory and are discarded (`retainSourcePhoto: false`). Mannequin model selection remains user-controlled; do not infer gender identity or other sensitive attributes.
2. **Instant 3D Mannequin Display (under 15 ms):** Client calls `POST /v1/mannequin/resolve` → Cloudflare Worker verifies Supabase JWT and returns R2 public CDN URLs (`front_rgb.png`, `left34_rgb.png`, `right34_rgb.png`) for the user's bucket.
3. **Multi-Item Try-On Request (`POST /v1/tryon/render`):**
   * Worker verifies Supabase JWT, subscription/trial tier, user consent, source/provenance, and SSRF-safe garment URLs. Do not fetch arbitrary URLs from Modal; the trusted edge path validates/downloads inputs and forwards bounded content or short-lived object references.
   * Worker checks the versioned R2 outfit cache. Public catalog-only keys may be shared; any private/user-uploaded item must use `private/v1/{userId}/...`.
   * On cache miss, Worker atomically reserves the per-user daily allowance and global Modal-credit budget in D1 before dispatch. Reject if either ceiling is reached; settle measured usage or release the reservation on terminal failure.
   * Resolve the mannequin's front render and cached DWPose JSON from R2. Run sequential FASHN passes: `bottoms` then `tops` or `one-pieces`. For v1, a selected outerwear item is the active top garment; no hidden inner-shirt layering claim. Do not synthesize custom shoes: retain the neutral studio footwear.
   * Call the authenticated Modal Starter L4 endpoint, persist the returned render to R2 under a model/versioned key, and return the URL plus latency/credit telemetry. Cache hits bypass Modal and consume no inference credits.
4. **Mobile Display:** `MannequinCanvas.tsx` displays the 3D mannequin with Front / 3/4 L / 3/4 R angle pills and crossfades smoothly into the draped WebP with a Bare 3D / Dressed compare toggle.

---

## 4. Data Contracts & R2 Cache Isolation

### A. `BodySpec3D` (`src/types/mannequin.ts`)

```ts
export type MannequinGenderModel = 'male' | 'female';
export type BodyBuildType = 'ectomorph' | 'average' | 'mesomorph' | 'endomorph' | 'hourglass' | 'pear';

export interface BodySpec3D {
  version: '3d_v1';
  source: 'mediapipe_cpu' | 'mediapipe_openrouter_vlm' | 'sam_3d_body_modal';
  genderModel: MannequinGenderModel;
  mannequinBucketId: string; // e.g. "m_h2_sh2_wt0_b2" or "f_h1_sh0_wt1_b3"
  bodyType: BodyBuildType;
  ratios: {
    shoulderToHip: number | null;
    waistToHip: number | null;
    torsoToLeg: number | null;
    relativeMassIndex: number | null; // visual silhouette fit signal, not BMI
  };
  estimatedMeasurementsCm: {
    heightCm: number | null;
    shoulderWidthCm: number | null;
    chestCm: number | null;
    waistCm: number | null;
    hipsCm: number | null;
    inseamCm: number | null;
  };
  framing: 'full_body' | 'three_quarter_body' | 'upper_body';
  confidence: { overall: number; lowerBody: 'high' | 'medium' | 'low' };
  unknowns: string[];
  mannequinViews: { frontUrl: string | null; left34Url: string | null; right34Url: string | null };
  retainSourcePhoto: false;
  derivedAt: string;
}
```

`genderModel` is a mannequin-model selection controlled by the user, not an inferred gender identity.

### B. R2 Object Keys & Privacy Separation

* **3D Mannequin Bank (public mannequin assets):** `mannequins/v1/{bucketId}/{front_rgb.png, left34_rgb.png, right34_rgb.png, front_mask.png, front_dwpose.json, meta.json}`
* **Catalog Outfit Cache (shared ONLY when every source is a verified public catalog SKU):** `tryon-cache/catalog/v1/{bucketId}/{fashnVersion}/{sha256(orderedSkuIds + garmentPolicy)}.webp`
* **Private Wardrobe Cache (strictly user-scoped whenever ANY item is user-uploaded):** `tryon-cache/private/v1/{userId}/{bucketId}/{fashnVersion}/{sha256(orderedGarmentHashes + garmentPolicy)}.webp`

---

## 5. Phased Execution Plan

### Phase 0 — 3D Head-Lock Fix + Try-On Model Bake-Off (PASSED for core v1 draping)

* **Step 0.1 — Fix remaining mesh defect in `scripts/mannequin-v2-bakeoff/render_3d_samples.mjs` (completed locally 2026-12-16):**
  * Stop vertex deformation below neck base (`yn` at or below `0.78`) and exclude head-bone vertices via `skinIndex` bone IDs (`spine.005`, `spine.006`, `face`) rather than raw Y height alone so the faceless studio head shell stays 100% smooth and invariant across all 5 builds.
  * Re-render and visually inspect `mannequins_3d_overview.png`.

* **Step 0.2 — Verify local gitignored dataset & manifest (verified locally 2026-12-16):**
  * Confirm `scripts/mannequin-eval/dataset/people/` contains the 5 CC BY / CC BY-SA subjects (`person_01_slim_m`, `person_02_slim_f`, `person_05_ath_m1`, `person_08_curvy_f2`, `person_09_endo_m1`) plus `manifest.json` with source/license metadata.
  * Confirm all bundled first-party outfits exist in `assets/images/basic_*.png`.

* **Step 0.3 — Cloudflare FLUX.2 Klein control (failed; 0-Neuron output audit):** Saved 4B/9B images materially changed the studio background and shifted/regenerated the subject. Background mean/median RGB deltas ranged from 28.845/23.667 to 54.819/51.333 (0–255); parser-derived silhouette IoU ranged 0.605–0.760. Do not use Cloudflare Workers AI FLUX.2 Klein for this product path.
* **Step 0.4 — FASHN VTON v1.5 core draping (PASSED on Apple M4 MPS, 2026-12-16):** Three deformed mannequin builds (slim male, curvy female, endomorph male) each completed a sequential brown-pants (`bottoms`) then white-T-shirt (`tops`) pass with `segmentation_free=True`, flat-lay garments, 20 steps, and no output-mask restoration. Background drift was 1.05%, 0.60%, and 0.72% respectively; source-defined head RGB mean deltas were 1.90, 1.36, and 1.72/255. All three kept visually distinct body proportions and DWPose found 18/18 body keypoints in all three.
  * **Scope of pass:** This is a three-case local feasibility result, not production quality, Modal latency, commercial legal clearance, or human fashion acceptance. The parser-based head IoU was unreliable on the faceless model; direct source-mask RGB drift and visual inspection were used.
  * **Outerwear boundary:** A one-pass cardigan test replaced/covered the existing white tee rather than preserving visible inner-shirt layering. Lock v1 Option A: the selected cardigan/jacket/hoodie is the active `tops` garment. Open-front layering and custom/shoppable footwear remain Stage B/C; use neutral mannequin studio footwear for v1.
  * **Parser/license boundary:** Upstream still imports, initializes and calls FashnHumanParser on this mode even though its masks are unused. A full 20-step run passed with an in-memory compatible stub and no parser weights. Keep the restricted parser package/model excluded from production; implement the tested adapter and enforce a reviewed dependency license allowlist with `pip-licenses` in CI. FASHN repository licensing alone does not establish that every runtime dependency is Apache-2.0.

#### Phase 0 Run Log (2026-12-16)

* Saved Cloudflare FLUX.2 Klein control outputs and detailed pixel/parser metrics remain under the local gitignored `scripts/mannequin-v2-bakeoff/output/` directory. They are the reason for the model pivot, not an accepted Stage A alternative.
* FASHN per-pass MPS time in this feasibility run was approximately 406.71–507.78 seconds at 20 steps. Do not extrapolate this local performance to Modal L4; benchmark Modal cold/warm latency, concurrency, and cost independently before release.
* Contact sheets and raw measurements are in the local gitignored `scripts/mannequin-v2-bakeoff/output/fashn_vton_15/`. First-party cardigan feasibility output is `person_01_slim_m_cardigan_stub_contact.png`.

### Phase 1 — Cleanup v1 2D Cutout Code + Build & Upload 216-Bucket 3D Bank to R2

* **Completed locally:** Added `scripts/mannequin-3d/build_mannequin_bank.mjs` and `precompute_dwpose.py`. The builder defines 216 unique buckets (2 mannequin-model choices × 3 heights × 3 shoulder widths × 3 waist widths × 4 builds), renders front/left34/right34 RGB plus front semantic masks, and computes matching `front_dwpose.json` files. Default is a six-bucket representative sample; `--all` explicitly generates the full bank.
* **Six-bucket validation (passed locally 2026-12-16):** `--limit 6` rendered six unique buckets across user-selected male/female presentation profiles, height/build extremes and neutral cases. Both profiles currently deform the available male GLB base; there is no separate female GLB asset in this repository. All RGB views and semantic masks are 768×1024; all six DWPose outputs include 18/18 body joints; the manifest correctly reports `6/216` and `complete:false`. Inspected `sample_contact_sheet.png`: the body width/height changes are visible and the foreground/background semantic colors track the model.
* **Full bank validation (passed locally):** After the six-bucket contact-sheet and keypoint checks passed, `node scripts/mannequin-3d/build_mannequin_bank.mjs --all` produced 216/216 unique buckets across the two user-selected presentation profiles, all based on the available male GLB. Every front/left34/right34 render and front semantic mask is 768×1024; all 216 DWPose files parse and detect 18/18 body joints. The ignored local output is about 124 MB under `scripts/mannequin-3d/output/bank/`; no R2 upload or public exposure has occurred.
* **R2 bank upload (verified):** `scripts/mannequin-3d/upload_bank_to_r2.mjs` uploaded the allowlisted bank to `aiwardrobe-mannequin-v2` under `mannequins/v1/`. Final listing confirmed exactly 1,297 objects (216 buckets × 6 files + manifest), totaling 127,654,668 source bytes. `HEAD` checks and downloaded SHA-256 round trips passed for five diverse slim/curvy/athletic/endomorph presentation buckets. This contains only mannequin-bank assets and generated metadata; no personal photos or private try-on renders were uploaded.
* **Remaining Phase 1 work:** Verify the public-read policy for mannequin assets is intentional, confirm account limits, and add release-time upload/deployment checks. Private try-on outputs must remain user-scoped and must not be made public.

### Phase 2 — Stage 1: Zero-GPU Photo → 3D Body Spec Derivation ($0)

* Use the Apache-2.0 MediaPipe Pose Landmarker Heavy model locally on CPU (33 world landmarks plus segmentation) and read the privacy-safe 216-bucket parameter export derived from the Phase 1 manifest. Keep model assets and Python environment local/ignored.
* Require explicit photo-processing consent and a user-selected `genderModel`; no gender inference. Without a supplied height, keep `heightCm` and absolute centimeter measurements null. Cropped/occluded lower bodies must produce `upper_body` or `three_quarter_body`, lower-body confidence `low`/`medium`, and explanatory `unknowns`.
* Optional OpenRouter vision refinement is off by default and requires both `STAGE1_ENABLE_OPENROUTER_VLM=true` and request opt-in. The local path must not invoke a network provider.
* Persist the versioned spec only to an authenticated body profile owned by the caller. Validate `retainSourcePhoto: false`; never store or log source image bytes. Verify runtime consent, deletion, and data-retention behavior before release.
* **Owner acceptance for v1 (2026-12-16; commit `15dab943`):** Accept the Stage 1 CPU derivation and bank-calibrated mapper as the v1 engineering baseline. The final 11-subject run measured p50 614 ms / p95 877 ms, matched framing 11/11, and matched body-type labels 3/11. With no supplied heights, all subjects use neutral `h1`; `person_02_slim_f` and `person_08_curvy_f2` still select the same bucket. The known clothed-silhouette vs. bare-mannequin variance will be mitigated in Phase 4 with instant 3D bucket-adjustment sliders and optional VLM refinement.
* **Quality gate NOT PASSED:** Owner acceptance is not evidence of fit accuracy or a visual-quality pass. Keep the low body-type match rate and bucket collapse visible; do not claim anatomically faithful fit or release readiness. A larger, consented, independently labeled calibration set and human visual review remain separate quality gates.

### Phase 3 — Cloudflare Edge + Modal FASHN + D1 Quota + R2 Cache

* **Locally implemented:** `backend/modal-vton/` provides the Modal L4/bf16 endpoint, pinned FASHN code and weights, persistent model volume, parser stub, precomputed DWPose input, sequential bottoms → tops/one-pieces processing, HMAC timestamp/nonce replay protection, WebP output, telemetry, and runtime license-policy check. `backend/cloudflare-tryon/` provides authenticated Worker routes, private R2 asset/result proxying, strict garment host/provenance checks, user-isolated cache keys, atomic D1 quota/budget reservations, and signed Modal requests. `backend/api/` forwards the caller JWT and signs requests to the Worker while retaining API authentication and subscription gates.
* **Local verification (2026-12-16):** Modal unit tests 9/9; Worker Vitest 6/6; Worker Wrangler type generation and TypeScript check passed; backend API tests 47/47; secret scan passed (6,317 text files, zero findings). These checks do not establish L4 output quality, real provider billing, live D1/R2 behavior, or production readiness.
* **Not deployed:** No Modal or Cloudflare credentials were used, no remote resource was created or changed, and no live inference was run. Before enabling traffic, verify Modal's current credit/overage terms and the **total** billable USD/second, then configure a positive `MODAL_ESTIMATED_USD_PER_SECOND`; the checked-in `0` intentionally makes the Worker reject renders. Replace the placeholder D1 `database_id` in `wrangler.jsonc` with the actual database ID. Keep mobile UI wiring out of this phase.
* **One-time operator deployment sequence (only after credentials, account/region, rights, and billing are confirmed):**
  1. Run `cd backend/modal-vton && python3 -m pip install -r requirements-dev.txt`, load `MODAL_SHARED_SECRET` from a secure local secret manager (never a checked-in file), then run `modal secret create aiwardrobe-modal MODAL_SHARED_SECRET="$MODAL_SHARED_SECRET"` and `modal deploy app.py`. Record the deployed `fashn-vton` endpoint URL as the Worker `MODAL_RENDER_URL`.
  2. In `backend/cloudflare-tryon/`, create `aiwardrobe-mannequin-v2` with `npx wrangler r2 bucket create aiwardrobe-mannequin-v2` only if it does not already exist. Create `aiwardrobe-tryon-quota` with `npx wrangler d1 create aiwardrobe-tryon-quota` only if absent, copy its returned ID into `wrangler.jsonc`, then apply `npx wrangler d1 migrations apply aiwardrobe-tryon-quota --remote`.
  3. Set the non-secret Worker vars in `wrangler.jsonc`, add the secrets with `npx wrangler secret put API_PROXY_SHARED_SECRET` and `npx wrangler secret put MODAL_SHARED_SECRET` (the respective values must match the API proxy and Modal secret), then deploy with `npx wrangler deploy`.
  4. Set the API service's `CLOUDFLARE_TRYON_URL` to the deployed Worker URL and `CLOUDFLARE_TRYON_PROXY_SECRET` to the same value as Worker `API_PROXY_SHARED_SECRET`; restart/redeploy the API service using its normal release process.
* **Required configuration:** Modal secret `MODAL_SHARED_SECRET`; Worker vars `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `MODAL_RENDER_URL`, `GARMENT_URL_HOST_ALLOWLIST`, `MODAL_MONTHLY_CREDIT_CAP_USD`, verified positive `MODAL_ESTIMATED_USD_PER_SECOND`, `MODAL_MAX_RENDER_SECONDS` (900), `MODAL_STARTUP_RESERVE_SECONDS`, and `TRYON_USER_DAILY_CAP` (1–5); Worker secrets `API_PROXY_SHARED_SECRET` and `MODAL_SHARED_SECRET`; API environment `CLOUDFLARE_TRYON_URL` and `CLOUDFLARE_TRYON_PROXY_SECRET`. The API proxy secret must match the Worker API secret; the Modal secret must match between Worker and Modal. Never commit or print secret values.

### Phase 4 — Mobile App Integration (Zero New Native Dependencies)

* **Replace `src/components/MannequinCanvas.tsx`:** Remove 2D SVG puppet. Display the user's 3D studio mannequin (Front / 3/4 L / 3/4 R switcher pills via `MediaImage`) and smoothly crossfade into the neural-draped dressed outfit with a Bare 3D / Dressed compare toggle.
* **Modify `screens/MannequinTryOnScreen.tsx`, `src/services/mannequinService.ts`, `src/types/mannequin.ts`, `screens/BodyProfileScreen.tsx`:**
  * Wire `BodySpec3D`, stage progress labels (*Analyzing 3D proportions…* → *Loading 3D mannequin…* → *Draping outfit…*), single-item & multi-item toggles, and honest daily-free-limit messaging (`HTTP 429`).
  * Fix `BodyProfileScreen.tsx` so `derivedSpec` refreshes on spec updates for the same profile ID.
  * Add instant 3D bucket-adjustment sliders and optional, explicitly opted-in VLM refinement to mitigate the accepted Stage 1 clothed-silhouette variance; do not treat either control as measured fit or an accuracy claim.
  * Keep Stylist 5 / Stylist 6 untouched.

---

## 6. Verification & Scaling Matrix

### Verification Checklist (Before Declaring Production Ready)

* **Phase 1 Bank Gate:** Build all 216 unique buckets; verify three 768×1024 RGB views, semantic front mask, matching DWPose keypoint JSON and metadata for every bucket. Checksum manifest objects and inspect representative builds/contact sheets before upload.
* **Modal/Worker & Backend Automated Suites:** Test authenticated Worker↔Modal calls, consent/provenance, SSRF, R2 catalog-vs-private cache isolation, D1 reservation/settlement and hard credit cap, Modal timeout/concurrency, `pip-licenses` allowlist, and parser package exclusion. Run focused `cd backend/api && npm test`, root `npx jest`, `npm run typecheck`, `npm run lint`, `test:navigation-links`, `test:media-rendering`, `test:asset-formats`, and `node scripts/security/secret-scan.mjs` as affected.
* **Modal Inference Acceptance:** Benchmark cold/warm L4 latency and actual credit consumption; recheck background/head drift and body-shape preservation on held-out mannequin buckets. Evaluate multi-item bottoms→tops/one-piece output separately from open-front layering and custom shoes.
* **Live iOS Simulator E2E:** After a separately approved mobile integration phase, verify consent → mannequin → multi-item try-on with real screenshots and honest daily-limit errors.
* **Privacy & Quality Gate:** Verify explicit opt-in and photo deletion behavior, inspect actual generated product photos, and distinguish engineering/model success from independent human fashion-quality evidence. Follow the Stylist North Star for any Stylist 5/6 quality or production claims.

### Scaling Path

| Stage | Volume | Change Required | Est. Monthly Cost |
| --- | --- | --- | --- |
| **Stage A (Current target)** | Bounded by Modal credit, Worker/D1/R2 account limits, and configured user quotas; R2 cache hits avoid inference | Cloudflare Workers + R2 + D1 free allowances, plus Modal Starter L4 within stated $30/month compute credits | **$0 effective spend only while confirmed credits cover use** |
| **Stage B (Early growth)** | Increase only after measured workload and cost | Expand/upgrade Modal compute as warranted; retain edge auth, D1 budget gate, and R2 cache; add open-front layering/custom shoes only after independent quality evidence | **Re-estimate from measured usage** |
| **Stage C (Scale)** | High concurrency and sustained inference | Modal/Cloudflare paid capacity, queueing, regional and privacy review, expanded quality/license gates | **Re-estimate from provider rates** |

---

## 7. Local Build & R2 Upload Commands

The Cloudflare Workers AI token and live FLUX bake-off commands are obsolete. To reproduce the mannequin-bank sample, provide a local Python 3.11 environment with FASHN v1.5 and CPU `onnxruntime`, the FASHN/DWPose weights, and the repository's Playwright/Sharp dependencies. Set `FASHN_PYTHON`, `FASHN_VTON_SOURCE`, and `FASHN_DWPOSE_WEIGHTS` if using paths other than the local evaluation setup. For R2 upload, place `R2_ENDPOINT`, `R2_BUCKET_NAME`, `R2_ACCESS_KEY_ID`, and `R2_SECRET_ACCESS_KEY` in the ignored root `.env.local`; never commit or print credentials.

For the local Stage 1 CPU feasibility run, use Python 3.11 and run `node scripts/mannequin-3d/setup_stage1_runtime.mjs` to install the pinned MediaPipe environment and checksum-verify its Apache-2.0 pose model. The real-photo evaluation reads only the CC-licensed ignored dataset, passes each subject's declared mannequin presentation model explicitly, and writes its contact sheet only to ignored output:

```bash
node scripts/mannequin-3d/export_bucket_parameters.mjs
node scripts/mannequin-3d/setup_stage1_runtime.mjs
node scripts/mannequin-3d/run_stage1_evaluation.mjs
```

```bash
# Deterministic representative validation (default is six, not the full bank)
node scripts/mannequin-3d/build_mannequin_bank.mjs --limit 6

# After visual and keypoint validation, explicit full generation:
node scripts/mannequin-3d/build_mannequin_bank.mjs --all

# Inventory all allowlisted objects and bytes without network access:
node scripts/mannequin-3d/upload_bank_to_r2.mjs --dry-run

# Upload idempotently and verify remote inventory plus sample SHA-256 round trips:
node scripts/mannequin-3d/upload_bank_to_r2.mjs
```
