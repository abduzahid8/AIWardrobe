# Stylist 6 Staging Readiness & Production Gate Report (2026-12-07)

- **Branch:** `import_brand_collections_catalog`
- **Unified Feature & Fix Commits:**
  - `201e7abe` — Merged `optimize_stylist_speed` (Rounds 1–5b sub-20s Stylist 6 engine)
  - `f77b1677` — Merged `supabase_database_migration` (greenfield `sxzdnsondpdofvupohhd` cutover + RevenueCat `appl_sNWkmEFkNjykpgMMTFPqdjeCNSg` + DB advisor cleanup) on top of `5d889019` (zero-budget catalog hub + Apple Vision Cloudflare R2 pipeline)
  - `5949f2d2` — Fixed editorial copy defects in [deck_editorial_copy.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist6/deck_editorial_copy.mjs) (`none` colorStory token leak, `over <color> Oxford` / `merino knit` color reconciliation, ungrounded `tee` tip filter)
  - `048da38c` — Fixed P0 `sourceMode: 'mixed'` + budgeted swap crash (`TypeError: Cannot read properties of undefined (reading 'trim')`) in [budgetFx.ts](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/src/domain/budgetFx.ts), [cloud_handler.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist6/cloud_handler.mjs), [surgical_refiner.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist6/surgical_refiner.mjs), and [fashion_deck.mjs](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist6/fashion_deck.mjs)
- **Live Vercel Fluid Compute Staging Preview (`048da38c`):**
  - URL: `https://aiwardrobe-stylist-compute-jn8zjd24i-abduzahid8s-projects.vercel.app`
  - Deployment ID: `dpl_DQrAExF9FT5euCiByisoPkFtUwXZ` (`hnd1`, `maxDuration: 300`, `● Ready`, `computeConfigured: true`)
  - Updated Vercel Preview environment keys (`SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`) from revoked HS256 legacy keys to active `sxzdnsondpdofvupohhd` `sb_publishable_...` / `sb_secret_...` credentials.
- **Live Supabase Staging Project (`sxzdnsondpdofvupohhd.supabase.co`):**
  - Status: `ACTIVE_HEALTHY` (Postgres 17, `ES256` ECC signing key active, legacy HS256 signing key revoked and legacy API keys disabled)
  - Edge Proxy: `aiw-stylist6-node-staging` secret `STYLIST6_NODE_ORIGIN` updated to `https://aiwardrobe-stylist-compute-jn8zjd24i-abduzahid8s-projects.vercel.app` (also pinned in [stylist6-staging.ts](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist-proxy/stylist6-staging.ts))
  - Live Catalog & Tables: `9,906` total `shop_catalog` rows (`7,102` active, including `263` R2 product-only clean items across 8 brands), `8,448` `catalog_visual_fashion`, `9,090` `embedding_vec`, `0` `catalog_photo_cache_v1` `ready` rows, and refreshed `budget_exchange_rates` (`CBU:2026-12-05:12084.47:13059.69:15644.55` verified via live `budget-rates` edge function).
- **Production Stylist 5 Guard:**
  - `git diff 00663a22..HEAD -- backend/supabase/functions/generate-outfits/ backend/stylist-node/api/generate-outfits.ts` = **`0` lines** (completely untouched).

---

## 1. Live Staging Cloud QA Results (`sxzdnsondpdofvupohhd`)

### A. Admission, Auth (`ES256`), HMAC, Quota & Pre-Flight Gates
- `GET /api/health` (Vercel `jn8zjd24i`): **HTTP `200`** (`{"status":"ok","computeConfigured":true}`)
- `GET /api/stylist6-generate-outfits` (Vercel Preview): **HTTP `405`** (`method_not_allowed`); unsigned `POST`: **HTTP `401`** (`unauthorized`)
- Anonymous `POST` (`aiw-stylist6-node-staging`): **HTTP `401`** (`unauthorized`)
- Authenticated unknown-anchor `POST` (`ES256` user JWT, `requiredIds: ["s6-nonexistent-admission-probe"]`): **HTTP `422`** (`anchor_not_found`, `generationVersion: stylist-6-cloud-staging-1`, `aiw_node_wall=4,576.6ms`, `quotaDelta: 0`)
- Unpaid `free`-tier `POST` (`aiw-s6-probe-20261120@aiwardrobe.test`): **HTTP `403`** (`feature_limit_reached`, `quotaDelta: 0`)

### B. Full End-to-End Live Generations, Swap, Appearance, Locales, Idempotency & Mixed Mode
(Executed on dedicated probe bot with temporary `trial_started_at` restored to `null` and temporary wardrobe/R2 test assets deleted afterward.)

| Scenario / Flow | Target Preview | HTTP | Latency / Node Wall | Result / Visual Status | Quota Delta |
| --- | --- | ---: | ---: | --- | ---: |
| **S1: Old Money · Work** (`14°C`, `$1,800 USD`) | `aqv8bcke9` | `200` | `20,727ms` / `18,919.4ms` | `complete` · `NVIDIA_APPLIED` · **3/3 looks (12 SKUs)** (`$713.99`, `$561.90`, `$927.96`) | `1` |
| **S2: Classic · Date Night** (`15°C`, `$1,200 USD`) | `aqv8bcke9` | `200` | `14,155ms` / `13,110.3ms` | `partial` · `NVIDIA_APPLIED` · **2/2 looks (8 SKUs)** (`$848.27`, `$496.23`, honest non-padding) | `1` |
| **S3: Smart Casual · Weekend** (`22°C`, `15M UZS`) | `aqv8bcke9` | `200` | `17,267ms` / `15,960.9ms` | `complete` · `NVIDIA_APPLIED` · **3/3 looks (12 SKUs)** (`9.66M`, `5.63M`, `7.86M UZS`) | `1` |
| **S4: Live Cloud 1-Tap Shoes Swap** (`S1 Look 1`) | `aqv8bcke9` | `200` | `5,272ms` | `swapped` (`lockedIntact: true`, ECCO Black -> Brown Derby) | `0` |
| **Check A: Copy-Fixed Smart Casual (UZS)** | `5no1lxo6n` | `200` | `12,894ms` | `complete` · `NVIDIA_APPLIED` · **3/3 looks**, `hasNoneLeak: false`, grounded tips | `1` |
| **Check B: Idempotency Replay & Owner RLS Recovery** | `5no1lxo6n` | `409` | — | `duplicate_request`; authenticated RLS `stylist6_completed_results` recovered **3** outfits | `0` |
| **Check C: `action: analyze_appearance`** | `5no1lxo6n` | `200` | — | `consentGranted:false` -> `consent_required`; `true` -> `analyzed` (`cached:false` then `cached:true`, SHA-256 `6347682d59f8`) | `0` |
| **Check D (RU): Localized Old Money · Work** | `5no1lxo6n` | `200` | `14,181ms` | `complete` · `NVIDIA_APPLIED` · **3/3 looks**, Russian titles/notes/colorStories | `1` |
| **Check D (UZ): Localized Smart Casual** | `5no1lxo6n` | `200` | `13,925ms` | `complete` · `NVIDIA_APPLIED` · **3/3 looks**, Uzbek notes/colorStories | `1` |
| **Check E: `sourceMode: mixed` (Pinned Owned R2 Jumper + `$1,500`)** | `jn8zjd24i` | `200` | `22,867ms` / `20,695.0ms` | `complete` · `NVIDIA_APPLIED` · `full_three_verified` · **3/3 looks**, `allIncludePinnedOwnedItem: true` | `1` |

### C. Direct Visual Inspection of Live Product Photo Contact Sheets
Rendered private scratch contact sheets (`qa_s1.jpg`, `qa_s2.jpg`, `qa_s3.jpg`, `qa_swap.jpg`, `qa_mixed.jpg`, stored outside git) were visually inspected:
- Clean full-garment studio photos across all shop and R2-hosted items, zero broken/cropped/infographic tiles, clean color/seasonal pairing, honest `Check at store` offer verification (`merchantReportedLive: 0`, `imageInferencePermitted: 0`), and `sourceMode: mixed` cleanly pairs owned R2 garments (`isShopItem: false`) with budget-verified shop SKUs (`isShopItem: true`).

---

## 2. Automated Verification Matrix (Current Tree)

| Check | Command | Result |
| --- | --- | --- |
| Full Mobile/App Jest Suite (verified at `e1d24f49`) | `npx jest --silent` | **326 / 326 suites · 3,566 / 3,566 tests PASS** |
| Targeted Post-Fix Jest Suites (`stylist6Dev`, `budgetFx`, `stylist6CloudPublication`, `stylist6OfferTruth`, `stylist6ConceptTitle`) | `npx jest --silent ...` | **5 / 5 suites · 103 / 103 tests PASS** |
| Stylist Node Bundle & Tests (re-pinned `jn8zjd24i`) | `npm --prefix backend/stylist-node run build && npm --prefix backend/stylist-node test` | **PASS · 44 / 44 tests PASS** |
| Stylist 6 Backend Tests (post-FX fix) | `node --import tsx --test backend/stylist6/*.test.mjs` | **755 / 755 tests PASS** |
| Stylist 6 Script Tests | `node --import tsx --test scripts/stylist6/*.test.mjs` | **74 / 74 tests PASS** |
| Catalog Hub & R2 Tests | `npm run shop:hub:test` | **45 / 45 tests PASS** |
| Edge Typecheck (Deno) | `npm run typecheck:edge` | **PASS (`0` errors)** |
| Root TypeScript Typecheck | `npx tsc --noEmit` | **PASS (`0` errors)** |
| TestFlight iOS Export (.git-less) | `GIT_DIR=/nonexistent-git-dir EXPO_PUBLIC_STYLIST6_BETA=true EXPO_PUBLIC_APP_STAGE=testflight npx expo export --platform ios` | **PASS (1,962 modules, 9,066ms, 13MB `.hbc`)** |
| Repository Secret Scan | `node scripts/security/secret-scan.mjs` | **PASS (`3,462` files, `0` findings)** |

---

## 3. Mandatory Owner Release Gates Still Open Before App Store Cutover

Per [AGENTS.md](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/AGENTS.md) and [STYLIST6_NORTH_STAR.md](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/docs/STYLIST6_NORTH_STAR.md), public App Store `production` remains safely on **Stylist 5** until these non-automatable owner gates are satisfied:

1. **Independent Human Blind Panel vs Stylist 5:** `>=70%` Stylist 6 preference across `>=30` diverse held-out scenarios scored blindly by `>=3` independent human reviewers with `0` hard-rule violations.
2. **Commercial Merchant Image Rights & Live Inventory Feeds:** Formal hosting and third-party AI-inference rights recorded in `catalog_photo_cache_v1` (currently `0` `ready` rows) plus live size-specific seller availability before moving off honest `Check at store` labels.
3. **Physical iOS TestFlight QA & Explicit Owner Promotion:** Run `eas build --profile stylist6-testflight --platform ios` for owner physical-device verification, then promote Stylist 6 only on explicit owner approval.
