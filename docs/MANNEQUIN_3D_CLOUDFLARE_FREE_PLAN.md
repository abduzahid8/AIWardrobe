# AIWardrobe — Master Plan: 3D Mannequin & Neural Multi-Garment Try-On (Stage A: Cloudflare + Modal Starter)

**Status on 2026-12-17** — Phases 3 and 4 implemented on `abduzahid8-rebuild-mannequin-cloudflare-plan`, following accepted Stage 1 commit `15dab943`. The isolated Worker and Modal app are live. The iOS Simulator exercised Expo Go, the local Express proxy, real Supabase trial credentials and cloud inference. No production app, hosted Express, Supabase function, schema or Stylist release was made. The Phase 2 fit limitations still apply. **Close-out (2026-12-17):** private-cache isolation re-verified live against the deployed Worker, a D1 reservation reaper was added and deployed (`b5df1da0`, Worker version `ae84aedc-3b1e-4713-8cc7-4aca1c35af61`), the stale test reservation was terminally settled, and the full automated suites were re-run. See the Phase 3 quota, Phase 4 isolation and automated-evidence notes below.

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
  * Phase 1 removes `backend/api/services/mannequinDeriver.js`, `backend/api/services/mannequinRenderer.js`, and their obsolete backend unit tests. The authenticated API routes now delegate to the signed Worker path; preserve `subscriptionGuard.js`, extracted SSRF-safe image loading, the reusable DB migration (`20261215000001_body_profiles_mannequin_spec.sql`), and navigation entry points.

* **Smooth Sculpted 3D Mannequin Bank in Cloudflare R2 (Zero Runtime WebGL Needed):**
  * **Why one smooth sculpted base mesh beats mismatched third-party rigs:** Testing `free-3d-pose-reference-pack/mannequins/female.glb` showed segmented wooden ball-joint gaps, and Quaternius `Casual.glb` is a clothed low-poly character — neither matches the smooth studio aesthetic of `assets/images/mannequin_front.jpg`.
  * Instead, deform the existing sculpted studio 3D mannequin (`assets/models/mannequin_male.glb`) smoothly in vertex space across anthropometric builds (shoulders, chest/bust contour, waist taper, hips/pelvis, thighs, calves, arm thickness, and height — with the faceless head shell locked and undeformed via bone-ID skin weights). The user selects the mannequin model; do not infer gender identity.
  * **Every bucket stores synchronized 3D renders and pose data:**
    * **Pass A — Studio RGB (768×1024):** `front_rgb.png`, `left34_rgb.png`, `right34_rgb.png` (smooth matte-grey studio lighting).
    * **Pass B — Exact 3D Semantic Body-Part Mask (768×1024):** `front_mask.png` color-coded by true 3D vertex region (`background`, `head_lock`, `neck`, `torso`, `arms`, `pelvis`, `legs`, `feet`) — eliminates noisy 2D DensePose/SCHP parsing and locks the mannequin head and studio backdrop against drift.
    * **DWPose cache:** The uploader maps local `front_dwpose.json` to R2 `dwpose.json`. This file stores precomputed normalized whole-body keypoints from the same front render, avoiding a repeated person-pose detection pass. Validate the JSON against the selected FASHN wrapper before using it as runtime conditioning.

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
2. **Display and fit** — The client calls `POST /v1/mannequin/resolve` with a Supabase JWT. The three returned URLs point to authenticated Worker image routes. Fit changes select a canonical bucket synchronously and prefetch adjacent views in memory. The target for local selection is under 50 ms. Uncached image delivery also depends on the network.
3. **Multi-Item Try-On Request (`POST /v1/tryon/render`):**
   * Worker verifies Supabase JWT, subscription/trial tier, user consent, source/provenance, and SSRF-safe garment URLs. Do not fetch arbitrary URLs from Modal; the trusted edge path validates/downloads inputs and forwards bounded content or short-lived object references.
   * Worker checks the versioned R2 outfit cache. Public catalog-only keys may be shared; any private/user-uploaded item must use `private/v1/{userId}/...`.
   * On cache miss, Worker atomically reserves the per-user daily allowance and global Modal-credit budget in D1 before dispatch. Reject if either ceiling is reached; settle the conservative time-based estimate after success, release a proven pre-dispatch rejection and retain an uncertain dispatch at its full reservation.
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
  source: 'manual' | 'mediapipe_cpu' | 'mediapipe_openrouter_vlm' | 'sam_3d_body_modal';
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
  adjustedAt?: string;
}
```

`genderModel` is a mannequin-model selection controlled by the user, not an inferred gender identity.

### B. R2 Object Keys & Privacy Separation

* Private 3D bank — `mannequins/v1/{bucketId}/{front_rgb.png, left34_rgb.png, right34_rgb.png, front_mask.png, dwpose.json, meta.json}`.
* Verified catalog renders — `tryon-cache/catalog/v1/{bucketId}/{sha256}.webp`. The first-party `basics.json` manifest pins nine asset hashes and categories. Other SKUs require an exact-URL, category, digest and explicit public inference grant in `catalog-tryon/approved/v1/{sku}.json`. No merchant grants were created.
* Mixed or user-owned renders — `tryon-cache/private/v1/{userId}/{bucketId}/{sha256}.webp`. The Worker derives the owner from the JWT. It accepts bounded private bytes or this owner's wardrobe object through Storage RLS and never follows a garment redirect.
* The hash covers model revision, bucket, 16–20 steps, ordered categories, provenance, verified catalog IDs and image digests. Only verified catalog results can populate the five-minute Worker cache. GET responses still require authentication and return `private, no-store` for dressed images.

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
* **Phase 3 delivery** — The Worker reads the existing private bucket through its binding. The authenticated asset route exposes only the three allowed RGB views. There is no public R2 URL in the app.

### Phase 2 — Stage 1: Zero-GPU Photo → 3D Body Spec Derivation ($0)

* Use the Apache-2.0 MediaPipe Pose Landmarker Heavy model locally on CPU (33 world landmarks plus segmentation) and read the privacy-safe 216-bucket parameter export derived from the Phase 1 manifest. Keep model assets and Python environment local/ignored.
* Require explicit photo-processing consent and a user-selected `genderModel`; no gender inference. Without a supplied height, keep `heightCm` and absolute centimeter measurements null. Cropped/occluded lower bodies must produce `upper_body` or `three_quarter_body`, lower-body confidence `low`/`medium`, and explanatory `unknowns`.
* Optional OpenRouter vision refinement is off by default and requires both `STAGE1_ENABLE_OPENROUTER_VLM=true` and request opt-in. The local path must not invoke a network provider.
* Persist the versioned spec only to an authenticated body profile owned by the caller. Validate `retainSourcePhoto: false`; never store or log source image bytes. Verify runtime consent, deletion, and data-retention behavior before release.
* **Owner acceptance for v1 (2026-12-16; commit `15dab943`):** Accept the Stage 1 CPU derivation and bank-calibrated mapper as the v1 engineering baseline. The final 11-subject run measured p50 614 ms / p95 877 ms, matched framing 11/11, and matched body-type labels 3/11. With no supplied heights, all subjects use neutral `h1`; `person_02_slim_f` and `person_08_curvy_f2` still select the same bucket. The known clothed-silhouette vs. bare-mannequin variance will be mitigated in Phase 4 with instant 3D bucket-adjustment sliders and optional VLM refinement.
* **Quality gate NOT PASSED:** Owner acceptance is not evidence of fit accuracy or a visual-quality pass. Keep the low body-type match rate and bucket collapse visible; do not claim anatomically faithful fit or release readiness. A larger, consented, independently labeled calibration set and human visual review remain separate quality gates.

### Phase 3 — Isolated live deployment and verification

The existing branch already had a partial backend. Local mocks missed a D1 settlement error, private wardrobe authorization, API route normalization, and the difference between local and uploaded pose filenames. The Worker suite was also ignored by Git. The checked-in suite now drives a signed request through workerd, local R2 and actual D1 migration triggers. D1 settlement checks `UPDATE ... RETURNING request_id` because an update can also fire a monthly accounting trigger.

* **Deployed Worker** — originally commit `af72503573d60931bef2e0767b622ba9da42d7b2`, version `01443f21-c8ca-44ca-bddc-24f5581e4fc0`; superseded 2026-12-17 by commit `b5df1da0` (D1 reservation reaper + hourly cron), version `ae84aedc-3b1e-4713-8cc7-4aca1c35af61`, at [the isolated Worker](https://aiwardrobe-cloudflare-tryon.vzahid-aiwardrobe.workers.dev). Wrangler reported 100% on that version and no pending migrations for `aiwardrobe-tryon-quota`. The bank is in WEUR and D1 in EEUR. The Worker uses a London placement hint after checking origin and edge latency separately.
* **Deployed Modal** — `aiwardrobe-fashn-vton` v3, tag `tryon-584ea01b`. Modal retained its deployment when subsequent Worker-only revisions were deployed. The Modal directory has the same Git tree `da03a2f822d21aafaedb53420005880ca98f422b` at both revisions. A CPU endpoint validates the exact HMAC body, timestamp and nonce before GPU allocation. A slow job returns HTTP 202 and the Worker signs a continuation for the same call. It never resubmits the garments on timeout. One L4 runs bf16 with pinned weights on the private Volume, an in-memory parser stub, precomputed pose and flat-lay, segmentation-free passes. The actual image passed `pip-licenses` and the stubbed import check. NVIDIA CUDA platform exceptions remain visible in the policy.
* **API path** — The Supabase function enforces auth and the existing paid-work controls before forwarding the JWT and idempotency key to Express. Resolve is a read. Express enforces auth, render entitlement and rate limits, then signs the minimal Worker request. Legacy `/try-on` callers must supply consent and a model or bucket. Responses preserve `image`, `resultImage` and `resultUrl`. No source photo or measurement record goes to the GPU. The live run used local Express with the deployed Worker. The Supabase proxy source was updated but its hosted version was not changed.
* **Quota and cost** — D1 charges at most five uncached jobs per user per UTC day. The global cap is $25 per UTC month, below the stated $30 Starter allocation. At $0.0005/s the 900 s maximum plus 180 s reserve holds 54 cents per dispatch. Successful settlement includes elapsed wall time and the safety allowance. An early proxy timeout left one 54-cent reservation held as `uncertain`. A reaper was added at close-out (migration `0002_reap_expired_reservations.sql`, `reapExpiredReservations` in `src/quota.ts`, lazy reap before each reservation plus an hourly cron): `reserved` rows older than 3600s — safely beyond the 900s Modal deadline including continuation polls — are rejected and released, and expired `uncertain` rows settle terminally at their full reserved amount, so budget consumption is unchanged but no row holds funds indefinitely. The stale test row was settled with the same SQL on 2026-12-17. Final D1 ledger for 2026-12: 8 measured successes totalling 99 cents, 1 rejected, 1 expired-uncertain settled at 54 cents — `reserved_cents` 0, `spent_cents` 153 of the 2500-cent cap. D1 figures remain conservative time-based estimates, not the Modal invoice. Provider bills, other apps, non-inference work and any workspace overage remain separate. Check [Modal pricing](https://modal.com/pricing) and the workspace balance before opening production traffic.

### Phase 4 — Mobile integration and verification

The 2D puppet has been removed. `MediaImage` loads the authenticated views and the dressed front WebP. Compare fades after image load. A side angle always shows the bare studio model. Changing the model, fit, active garment or user invalidates the dressed view. One-pieces replace separates, and jackets, cardigans and hoodies replace the active shirt. Neither a visible underlayer nor custom footwear is promised.

The model and four controls address all 216 bank entries. The bank stores waist width, so the taper axis is reversed. A local Node check read, mapped and matched all 216 exported IDs in 0.67 ms total. Only local selection is measured here. The controls never write personal gender or create centimeter measurements. Unknown height remains null in the spec. The existing database requires a height on new profile rows, so the app keeps drafts local until the user saves a height. The RLS client uses the active owned row and serializes version-checked updates. The connected project predates `mannequin_spec`, so `mesh.mannequinSpec` holds the spec alongside existing metadata. On migrated projects the dedicated column takes precedence. Both paths store `retainSourcePhoto: false` and clear transient image URLs.

**Live iOS check** — Expo Go 57, iPhone 17 Simulator, iOS 26.5. A temporary trial user entered from Home, selected the model and a licensed photo, reviewed the three angles, tried on two pieces, toggled Bare 3D and Dressed, and saved the profile. A same-row model change advanced version 1 to 2 and cleared the stale dressed image. Changing all four controls advanced the same row to version 6, bucket `m_h2_sh1_wt2_b1`, with both retention flags false and no source image fields. A fresh two-pass request on that adjusted model took 62.6 s at the provider, and the simulator displayed the returned WebP. The first photo-picker attempt returned `POSE_NOT_DETECTED`, which surfaced in the UI. The curvy fixture succeeded. Only explicit consent enables processing, and optional OpenRouter refinement remains off by default.

#### Real-photo acceptance checks on 2026-12-17

The harness verifies the CC manifest and file checksums, analyzes each photo locally, signs in a temporary trial user, fetches the bare R2 front, renders the outfit and byte-compares repeated WebPs. All three primary cases used the same brown trousers and white tee. The first live attempt used an incorrect local pose filename and failed before dispatch. The smoke harness now verifies WebP identity and independently records ordinary result-cache hits and authenticated revalidation times. The corrected GPU path completed the following cases. Cache times below were measured again on the final Worker, with three forced raw R2 reads after the initial read and a separate ordinary repeat after the edge cache was warm.

| Fixture | Derived bucket | Bottom / top pass | Warm R2 reads (ms) | Median (ms) | Warm edge lookup (ms) | Full repeat (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Slim male | `m_h1_sh2_wt1_b3` | 18.40 / 17.55 s | 72, 49, 47 | 49 | 4 | 2,576 |
| Curvy female | `f_h1_sh0_wt0_b3` | 18.88 / 18.25 s | 44, 48, 64 | 48 | 6 | 989 |
| Endomorph male | `m_h1_sh0_wt0_b3` | 18.05 / 18.09 s | 49, 42, 45 | 45 | 4 | 1,711 |

Every primary repeat reported zero inference cents. The median warm R2 target passed on this three-case run. Individual reads and full authenticated requests can exceed 50 ms. The test distinguishes those measures. CPU analysis remains the accepted `15dab943` mapper. All three clothed subjects mapped to build 3. Visual inspection found preserved studio context and recognizable garments, but the curvy and endomorph previews are visually similar. The existing bank shows neutral bare mannequin feet. No footwear pass was added.

**Second outfit on the final Worker** — Three fresh navy polo and ivory trouser jobs completed. End-to-end times were 62.59, 39.79 and 64.21 s. The warmed result-cache lookups took 9, 5 and 4 ms with no repeat charge. Forced direct R2 reads bypassed the edge cache and had medians of 53, 57 and 57 ms, so the extra timing check exited 2. The service cannot promise sub-50 ms origin reads in every run or sub-50 ms HTTP round trips. Visually the polo acquired a split or irregular hem, the trousers became too narrow and the latter two bodies still looked very similar. These renders establish working draping and also show why visual fit accuracy remains unproven.

**Private-cache isolation (live re-verification, 2026-12-17 close-out)** — The interrupted two-account check was completed without another Modal dispatch: a synthetic WebP object was placed directly in R2 under `tryon-cache/private/v1/{userA}/m_h1_sh1_wt1_b1/{sha256}.webp`, then the deployed Worker was queried with real Supabase trial JWTs. Owner A received HTTP 200 with byte-identical content; user B received HTTP 404 `RESULT_NOT_FOUND` on the same URL (twice, no edge-cache leak); unauthenticated received 401; and a forged URL containing A's userId segment received 404. This matches the design — the Worker derives the private key from the authenticated JWT, never from the URL — and the Worker test suite covers the same owner/other-user paths in miniflare. The synthetic object and both temporary accounts were deleted immediately after, verified by re-listing Auth (142 users, zero isolation accounts) and R2 (zero `tryon-cache/private/v1/` objects; the seven shared catalog renders remain intentionally). All six December D1 user IDs from the smoke/iOS runs are absent from Supabase Auth. Two older October test-pattern accounts were left untouched: `e2e.stylist@aiwardrobe.club` is the shared Maestro fixture referenced by the `.maestro` flows, not an orphan, and the October payment fixture predates this work.

**Automated evidence** — 12 Modal unit tests, an actual Modal runtime license and stub import check, 16 Worker Vitest cases (including 3 reservation-reaper tests against real D1 migrations in miniflare), 50 backend API tests, 46 focused root Jest cases across 6 mannequin suites, 12 navigation checks, one media boundary check and one asset-format check. Root and Worker TypeScript checks passed; root lint reported 0 errors (pre-existing warnings only); `secret-scan.mjs` reported 0 findings. The full root Jest run completed 3611/3612 tests across 332 suites; the only failure is the known pre-existing, unrelated date-sensitive fixture in `__tests__/styleOS/evidence.test.ts` (`layers.baseline` length), which predates this work and was left untouched. The navigation check covers 11 calls across Home, Inspo, Profile, Body Profile, Create Avatar, purchase intelligence, outfit results and the unchanged AI outfit maker. Media and renders remain in ignored storage. The next release review should measure raw R2 tail latency and assess silhouette and garment fidelity with real users. **Next highest-leverage step:** replace the placeholder male GLB base mesh (both presentation profiles currently deform it) with dedicated male and female boutique studio mannequins, then re-render/re-upload the 216-bucket bank with matching semantic masks and DWPose, and repeat the visual inspection — the split polo hem, narrowed trousers and near-identical silhouettes in the live renders are mesh/fit limitations, not serving failures.

#### Reproduce from the repository root

Use the existing ignored Python environments or create them from the pinned requirements. The app and database must already exist. Supply Cloudflare token and account ID, the two shared secrets, Supabase URL and publishable key, and the smoke-only Supabase admin credential through the environment. The server-only names are `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `MODAL_SHARED_SECRET`, `API_PROXY_SHARED_SECRET` and `SUPABASE_SERVICE_KEY`. The public names are `EXPO_PUBLIC_SUPABASE_URL` and `EXPO_PUBLIC_SUPABASE_ANON_KEY`. The deployment helper sends only four allowlisted bindings to the Worker. Modal uses the matching `aiwardrobe-modal` secret. Avoid interactive sign-in.

```sh
(cd backend/modal-vton && .venv/bin/python -m pytest -q && .venv/bin/modal run app.py::verify)
(cd backend/cloudflare-tryon && npm ci && npm run typecheck && npm test)
(cd backend/api && npm test -- --runInBand)
npm test -- --runInBand mannequin
npm run typecheck && npm run lint
npm run test:navigation-links && npm run test:media-rendering && npm run test:asset-formats
node scripts/security/secret-scan.mjs

(cd backend/modal-vton && .venv/bin/modal deploy --tag "tryon-$(git rev-parse --short HEAD)" app.py)
node backend/cloudflare-tryon/deploy.mjs
export CLOUDFLARE_TRYON_URL=https://aiwardrobe-cloudflare-tryon.vzahid-aiwardrobe.workers.dev
node backend/api/scripts/tryonSmoke.mjs
node backend/api/scripts/tryonSmoke.mjs --alternate
```

The smoke script creates and deletes its own trial account, runs the actual Express routes on loopback, and saves private comparison pairs under ignored `scripts/mannequin-3d/output/tryon*`. Exit 2 means the timing gate was missed. To serve a hosted mobile build, configure the Express service with `CLOUDFLARE_TRYON_URL` and `CLOUDFLARE_TRYON_PROXY_SECRET` matching Worker `API_PROXY_SHARED_SECRET`, install the Stage 1 CPU runtime there and point the Supabase function's `RENDER_API_URL` at that server. Mobile uses `EXPO_PUBLIC_API_URL` for Express and `EXPO_PUBLIC_TRYON_WORKER_URL` for the authenticated bank. Keep the service role and proxy signing keys off the device.

---

## 6. Verification & Scaling Matrix

### Verification Checklist (Before Declaring Production Ready)

* **Phase 1 Bank Gate:** Build all 216 unique buckets; verify three 768×1024 RGB views, semantic front mask, matching DWPose keypoint JSON and metadata for every bucket. Checksum manifest objects and inspect representative builds/contact sheets before upload.
* **Modal/Worker & Backend Automated Suites:** Test authenticated Worker↔Modal calls, consent/provenance, SSRF, R2 catalog-vs-private cache isolation, D1 reservation/settlement and hard credit cap, Modal timeout/concurrency, `pip-licenses` allowlist, and parser package exclusion. Run focused `cd backend/api && npm test`, root `npx jest`, `npm run typecheck`, `npm run lint`, `test:navigation-links`, `test:media-rendering`, `test:asset-formats`, and `node scripts/security/secret-scan.mjs` as affected.
* **Modal Inference Acceptance:** Benchmark cold/warm L4 latency and actual credit consumption; recheck background/head drift and body-shape preservation on held-out mannequin buckets. Evaluate multi-item bottoms→tops/one-piece output separately from open-front layering and custom shoes.
* **Live iOS Simulator E2E:** Repeat consent → mannequin → multi-item try-on on the intended hosted build. The isolated iOS smoke above used the local proxy. HTTP 429 cases are covered by D1 and mobile tests.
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
