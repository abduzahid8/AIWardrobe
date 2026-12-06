# Stylist 6 Staging Readiness & Production Gate Report (2026-12-07)

- **Branch:** `import_brand_collections_catalog`
- **Unified Feature Merge Commits:**
  - `201e7abe` — Merged `optimize_stylist_speed` (Rounds 1–5b sub-20s Stylist 6 engine)
  - `f77b1677` — Merged `supabase_database_migration` (greenfield `sxzdnsondpdofvupohhd` cutover + RevenueCat `appl_sNWkmEFkNjykpgMMTFPqdjeCNSg` + DB advisor cleanup) on top of `5d889019` (zero-budget catalog hub + Apple Vision Cloudflare R2 pipeline)
- **Live Vercel Fluid Compute Staging Preview (`f77b1677`):**
  - URL: `https://aiwardrobe-stylist-compute-aqv8bcke9-abduzahid8s-projects.vercel.app`
  - Deployment ID: `dpl_9tqJdyTW5GFRyEFoE5MPzo8JZhvS` (`hnd1`, `maxDuration: 300`, `21s` build, `● Ready`, `computeConfigured: true`)
  - Updated Vercel Preview environment keys (`SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`) from revoked HS256 legacy keys to active `sxzdnsondpdofvupohhd` `sb_publishable_...` / `sb_secret_...` credentials.
- **Live Supabase Staging Project (`sxzdnsondpdofvupohhd.supabase.co`):**
  - Status: `ACTIVE_HEALTHY` (Postgres 17, `ES256` ECC signing key active, legacy HS256 signing key revoked and legacy API keys disabled)
  - Edge Proxy: `aiw-stylist6-node-staging` secret `STYLIST6_NODE_ORIGIN` set to `https://aiwardrobe-stylist-compute-aqv8bcke9-abduzahid8s-projects.vercel.app` (also pinned in [stylist6-staging.ts](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/backend/stylist-proxy/stylist6-staging.ts))
  - Live Catalog & Tables: `9,906` total `shop_catalog` rows (`7,102` active, including `263` R2 product-only clean items across 8 brands), `8,448` `catalog_visual_fashion`, `9,090` `embedding_vec`, `0` `catalog_photo_cache_v1` `ready` rows, and refreshed `budget_exchange_rates` (`CBU:2026-12-05:12084.47:13059.69:15644.55` verified via live `budget-rates` edge function).
- **Production Stylist 5 Guard:**
  - `git diff 00663a22..HEAD -- backend/supabase/functions/generate-outfits/ backend/stylist-node/api/generate-outfits.ts` = **`0` lines** (completely untouched).

---

## 1. Live Staging Cloud QA Results (`sxzdnsondpdofvupohhd` -> `aqv8bcke9`)

### A. Admission, Auth (`ES256`), HMAC, Quota & Pre-Flight Gates
- `GET /api/health` (Vercel direct): **HTTP `200`** (`{"status":"ok","computeConfigured":true}`)
- `GET /api/stylist6-generate-outfits` (Vercel direct): **HTTP `405`** (`method_not_allowed`)
- Unsigned `POST /api/stylist6-generate-outfits` (Vercel direct): **HTTP `401`** (`unauthorized`)
- Anonymous `POST` (`aiw-stylist6-node-staging`): **HTTP `401`** (`unauthorized`)
- Authenticated unknown-anchor `POST` (`ES256` user JWT, `requiredIds: ["s6-nonexistent-admission-probe"]`): **HTTP `422`** (`anchor_not_found`, `generationVersion: stylist-6-cloud-staging-1`, `aiw_node_wall=4,576.6ms`, `quotaDelta: 0`)
- Unpaid `free`-tier `POST` (`aiw-s6-probe-20261120@aiwardrobe.test`): **HTTP `403`** (`feature_limit_reached`, `quotaDelta: 0`)

### B. Full End-to-End Live Visual Generations & Swap (Dedicated Probe Bot With Restored Trial State)

| Scenario | HTTP | Total / Node Wall | Status / Visual | Looks / Unique SKUs | CBU FX (`2026-12-05`) Totals vs Budget | Quota Delta |
| --- | ---: | ---: | --- | :---: | --- | ---: |
| **S1: Old Money · Work** (`14°C`, `$1,800 USD`) | `200` | `20,727ms` / `18,919.4ms` | `complete` · `NVIDIA_APPLIED` (`full_three_verified`, 5 VLM calls) | **3 / 3** (`12` SKUs) | `$713.99`, `$561.90`, `$927.96` (`<= $1,800`) | `1` |
| **S2: Classic · Date Night** (`15°C`, `$1,200 USD`) | `200` | `14,155ms` / `13,110.3ms` | `partial` · `NVIDIA_APPLIED` (`verified_partial`, 4 VLM calls) | **2 / 2** (`8` SKUs, honest non-padding) | `$848.27`, `$496.23` (`<= $1,200`) | `1` |
| **S3: Smart Casual · Weekend** (`22°C`, `15,000,000 UZS`) | `200` | `17,267ms` / `15,960.9ms` | `complete` · `NVIDIA_APPLIED` (`full_three_verified`, 5 VLM calls) | **3 / 3** (`12` SKUs) | `9,663,378`, `5,632,601`, `7,860,780 UZS` (`<= 15M`) | `1` |
| **S4: Live Cloud 1-Tap Shoes Swap** (`S1 Look 1`) | `200` | `5,272ms` | `swapped` (`lockedIntact: true`) | Replaced Black ECCO Derby with Brown ECCO Metropole London Derby | `Check at store` | `0` |

### C. Direct Visual Inspection of Live Product Photo Contact Sheets & Copy
Rendered private scratch contact sheets (`qa_s1.jpg`, `qa_s2.jpg`, `qa_s3.jpg`, `qa_swap.jpg`, stored outside git) were visually inspected:
- **Photos & Composition:** 100% clean studio garment photographs with zero broken tiles, zero cropping/infographic artifacts, strong color & seasonal coherence across all 8 verified looks and the 1-tap shoe swap, and honest `offerVerification` (`merchantReportedLive: 0`, `imageInferencePermitted: 0`, `checkoutGuaranteed: false`).
- **Observed Non-Blocking Editorial Copy Follow-Up (`next highest-leverage fix`):**
  - `S3 Look 1` emitted `"Olive Green, None, Beige, and Black..."` in `colorStory` (`Aurélien Shortsleeve Buttonless Polo Ivory` / `unknown` bottom color token mapping), and `S1 Look 1` / `S2 Look 1` editorial note strings mentioned `"black Oxford"` / `"Navy merino knit"` where the selected items were Vintage Blue Oxford / Burgundy merino knit. Tightening `deck_editorial_copy.mjs` color-token sanitization will eliminate `"None"` and tighten note-color alignment.

---

## 2. Verification Matrix (Post-Merge / Post-Pin)

| Check | Command | Result |
| --- | --- | --- |
| Full Mobile/App Jest Suite | `npx jest --silent` | **326 / 326 suites · 3,566 / 3,566 tests PASS** |
| Stylist Node Bundle & Tests | `npm --prefix backend/stylist-node run build && npm --prefix backend/stylist-node test` | **PASS · 44 / 44 tests PASS** |
| Stylist 6 Backend Tests | `node --import tsx --test backend/stylist6/*.test.mjs` | **754 / 754 tests PASS** |
| Stylist 6 Script Tests | `node --import tsx --test scripts/stylist6/*.test.mjs` | **74 / 74 tests PASS** |
| Catalog Hub & R2 Tests | `npm run shop:hub:test` | **45 / 45 tests PASS** |
| Edge Typecheck (Deno) | `npm run typecheck:edge` | **PASS (0 errors)** |
| Root TypeScript Typecheck | `npx tsc --noEmit` | **PASS (0 errors)** |
| TestFlight iOS Export (.git-less) | `GIT_DIR=/nonexistent-git-dir EXPO_PUBLIC_STYLIST6_BETA=true EXPO_PUBLIC_APP_STAGE=testflight npx expo export --platform ios` | **PASS (1,962 modules, 9,066ms, 13MB `.hbc`)** |
| Repository Secret Scan | `node scripts/security/secret-scan.mjs` | **PASS (0 findings)** |

---

## 3. Mandatory Owner Release Gates Still Open Before App Store Cutover

Per [AGENTS.md](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/AGENTS.md) and [STYLIST6_NORTH_STAR.md](file:///Users/v.zahid/.gemini/antigravity/worktrees/AIWardrobe/import_brand_collections_catalog/docs/STYLIST6_NORTH_STAR.md), public App Store `production` remains safely on **Stylist 5** until these non-automatable owner gates are satisfied:

1. **Independent Human Blind Panel vs Stylist 5:** `>=70%` Stylist 6 win rate across `>=30` diverse held-out scenarios scored blindly by `>=3` independent human reviewers with `0` hard-rule violations.
2. **Commercial Merchant Image Rights & Live Inventory Feeds:** Formal hosting and third-party AI-inference rights recorded in `catalog_photo_cache_v1` (currently `0` `ready` rows) plus live size-specific seller availability before moving off honest `Check at store` labels.
3. **Physical iOS TestFlight QA & Explicit Owner Promotion:** Run `eas build --profile stylist6-testflight --platform ios` for owner physical-device verification, then promote Stylist 6 only on explicit owner approval.
