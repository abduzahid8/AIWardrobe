# Personal Stylist 6 — Recurrence, Uzbekistan Footwear & Timeout Fixes Verification (2026-12-18)

**Status:** Complete (all 4 ranked issues from [stylist-generated-clothing-recurrence-audit-20261218.md](./stylist-generated-clothing-recurrence-audit-20261218.md) fixed, staged cleanly on isolated Stylist 6 staging, and verified via a 12-scenario live iOS Simulator BEFORE vs AFTER audit; production Stylist 5 `generate-outfits` untouched)  
**Target North Star:** [docs/STYLIST6_NORTH_STAR.md](../STYLIST6_NORTH_STAR.md)  
**Code & Deployment SHAs / Versions:**
- **Code Commit 1 (client, backend, UZ footwear importer, initial migration):** `a138a6792bed9af9c0e8f88d6af680993c06a7fe` (`a138a679`)
- **Code Commit 2 (`stylist6-staging.ts` Preview pin):** `0c6b929ccbe1a0053f84c6f3eab4416f12ff39a8` (`0c6b929c`)
- **Vercel Preview (`aiwardrobe-stylist-compute`, `target: preview`):** `dpl_HFEE8qwPkQ69Z18DbYnCNn1boSxA` (`https://aiwardrobe-stylist-compute-m034nbg0q-abduzahid8s-projects.vercel.app`, `READY`)
- **Supabase Edge Proxy (`sxzdnsondpdofvupohhd`, `aiw-stylist6-node-staging`):** **v12** (`ACTIVE`, `verify_jwt=true`, `import_map=true`)
- **Supabase Migrations Applied (`sxzdnsondpdofvupohhd`):**
  - `20261218160000_stylist6_footwear_expansion_and_dedup.sql`
  - `20261218173000_stylist6_catalog_discovery_perf.sql`

---

## 1. Root Causes Fixed

1. **Frozen `variationSeed` & deterministic Act 2 swap (`P0`):**
   - `backend/stylist6/cloud_handler.mjs`: Forwarded `generationRequestId`, `seed: discoverySeed || requestId`, `excludedImageUrls`, and `excludedProductNames` into `handleStylist6CloudGenerate` and `handleSwapSlotAction`.
   - `backend/stylist6/autonomous_stylist.mjs`: Added `jitter * 2.4` exploration diversity, `-3.5` soft-recency penalty, `variationSeed` tie-breaking in `selectSwapCandidates`, and `recentSignatures` repeat diagnostics.
2. **1-deck client recency window & exact-ID-only backend gate (`P0`):**
   - `src/services/stylist6Dev.ts` & `screens/AIOutfitmaker.tsx`: Expanded `stylist6CloudRecentExclusions` from 1 deck (`previousDeckProductKeys`) to **4 decks / up to 48 item IDs** (`rotationDecks.slice(-4)`), added `stylist6CloudRecentImageUrls` (`i:`) and `stylist6CloudRecentProductNames` (`n:`) with anchor guards, and forwarded `excludeImageUrls` + `excludeProductNames` on both cloud and bridge paths.
   - `backend/stylist6/cloud_handler.mjs` & `backend/stylist6/autonomous_stylist.mjs`: Added `normalizeImageKey`, `normalizeProductNameKey`, and `normalizeBrandNameKey` sibling-SKU deduplication across `filterAutonomousHardGates`, `curateShowroomSelection`, and `selectSwapCandidates` (preventing identical products under different SKU IDs from bypassing exclusions).
3. **Catalog duplicates, R2 image allowlist & Uzbekistan footwear expansion (`P1`):**
   - `scripts/stylist6/image_access.mjs`: Allowlisted `pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev` (unlocking R2 product-only footwear).
   - `public.shop_catalog` deduplication: Deactivated (`is_active = false`, zero deletions) 50 duplicate rows (`37` duplicate `image_url` extras across 19 groups + `13` duplicate `(brand, name)` shoe extras across 12 groups).
   - **Uzbekistan Footwear Expansion (`scripts/stylist6/import_uz_footwear.mjs`):** Using live `/browser`-verified Uzbekistan men's footwear catalogs from **Zara Uzbekistan (`zara.com/uz/en`, UZS)** and **Massimo Dutti Uzbekistan (`massimodutti.com/uz/en`, UZS)** plus visually-verified unique `zara-uz-white-bg` / `massimo-uz-white-bg` rows:
     - Active `shoes`: **`126 -> 227`**
     - Active `shoes` passing `catalog_discovery_candidates`: **`114 -> 227` (`+113` net)**
     - `dup_img_urls`: **`19` groups -> `0`**; `dup_shoe_names`: **`12` groups -> `0`**
     - Missing `catalog_garment_intelligence` (`version = 1, slot = 'shoes'`): **`11 -> 0`** (`125` rows populated via `fashionIntelligence`; zero `catalog_visual_fashion` rows fabricated)
     - 5-seed overlap (`test_seed_1`..`test_seed_5`, `p_limit = 100`): **`90.4% -> 69.9%`**
4. **`504 stylist6_timeout` on Group C & `catalog_discovery` Postgres `57014` statement timeout (`P1`):**
   - `backend/stylist6/autonomous_stylist.mjs` & `backend/stylist6/cloud_handler.mjs`: Bounded Act 1 VLM failover budgets (`showroomBoard <= 8500ms`, `act1TotalBudget <= 28000ms`, `primaryTimeoutMs <= 11000ms`, `providerTimeoutMs <= 12000ms`) and fallback phase budgets (`remainingMs()` guards for `creativeDirectorEnabled`, `rawVisualCritic`, and `selectCatalogCompositions`).
   - `backend/supabase/migrations/20261218173000_stylist6_catalog_discovery_perf.sql`: Added partial indexes `catalog_intelligence_v1_product_idx` / `catalog_intelligence_v1_slot_product_idx` and narrowed `enriched` / `unenriched` / `ranked` CTEs so `catalog_discovery_candidates` (`top`, `casual`) dropped from **`1,850 ms` + `33,339` buffer hits + `1,125` temp disk spill blocks** to **`638 ms` + `5,237` hits + `0` temp spills** (`shoes`: **`56.9 ms`**), eliminating the `10s` Postgres `57014` statement timeout observed on `run08` (`casual | casual`).

---

## 2. BEFORE vs AFTER 12-Scenario Live iOS Simulator Comparison

| Metric | BEFORE (`fdcf7573`, Staging `dpl_4c35tjMVC1Ad2h3VJ3ZjkDoXFsFz`) | AFTER (`0c6b929c` + perf migration, Preview `dpl_HFEE8qwPkQ69Z18DbYnCNn1boSxA`, Edge **v12**) | Change |
| :--- | :--- | :--- | :--- |
| Completed live scenarios | **9 / 11** (`run09` & `run10` `504` timeout; `run12` skipped) | **12 / 12 (100%)** (`0` `504` timeouts) | **+3 scenarios (100%)** |
| Archived outfits / items | 31 outfits / 123 items (`123/123` verified) | **32 outfits / 128 items (`128/128` verified, `0` unknown slots)** | Complete 12-run coverage |
| Overall item repeat rate | **19.51%** (`99` unique / `123`) | **11.72%** (`113` unique / `128`; `114` unique SHA-256 / `10.94%`) | **-7.79 pp (-40% relative)** |
| **Group A (`classic \| work`) Lag-1** | `0/12`, `0/12`, `0/12` | **`0/8`, `0/12`, `0/8`** | `0` repeats |
| **Group A (`classic \| work`) Lag-2** | **`5/12` (41.7%), `3/12` (25.0%)** | **`0/12` (0%), `0/8` (0%)** | **Ping-ponging eliminated** |
| **Group A (`classic \| work`) Lag-3** | — | **`0/8` (0%)** | `0` repeats |
| **Group B (`old_money \| date`) Lag-1** | `0/12`, `0/12` | **`0/12`, `0/8`** | `0` repeats |
| **Group B (`old_money \| date`) Lag-2** | **`4/12` (33.3%)** | **`0/8` (0%)** | **Ping-ponging eliminated** |
| Sibling-SKU repeats | **Present** (`Geox Bexford` twin SKUs in Group B) | **0** | **Eliminated** |
| `shoes` repeat rate across all runs | **29.03%** (`9` repeats / `31` shoes, incl. Group A/B lag-2) | **21.88%** (`7` repeats / `32` shoes; **`0` within Group A or B**, all 7 occur 4–9 runs apart across separate `stopApp` sessions) | **-7.15 pp & `0` within-session repeats** |
| Active `shoes` pool (`catalog_discovery_candidates`) | `114` active passing (`90.4%` 5-seed overlap) | **`227` active passing (`69.9%` 5-seed overlap)** | **+113 UZ/curated shoes (-20.5 pp overlap)** |

---

## 3. Per-Run AFTER Audit Table (`iPhone 17 Pro` Simulator `60B92CCE-C4AB-4067-8B12-E14A35322B27`)

| Run | Group | Style / Occasion | Request ID | Outfits / Items | Download Errors | Observed Zara UZ / Massimo Dutti UZ Shoes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `run01` | A | `classic` / `work` | `mxswyl06-1` | 3 / 12 | 0 | — |
| `run02` | A | `classic` / `work` | `mxsx2lcy-2` | 2 / 8 | 0 | `Massimo Dutti: Oxford shoes` |
| `run03` | A | `classic` / `work` | `mxsx4gur-3` | 3 / 12 | 0 | — |
| `run04` | A | `classic` / `work` | `mxsx7fb7-4` | 2 / 8 | 0 | `Massimo Dutti: Leather tassel loafer` |
| `run05` | B | `old_money` / `date` | `mxsxbdsx-1` | 3 / 12 | 0 | — |
| `run06` | B | `old_money` / `date` | `mxsxd000-2` | 3 / 12 | 0 | `Massimo Dutti: Oxford dress shoe`, `Massimo Dutti: Antique leather penny loafer` |
| `run07` | B | `old_money` / `date` | `mxsxek5p-3` | 2 / 8 | 0 | — |
| `run08` | C | `casual` / `casual` | `mxsyr2wh-1` | 3 / 12 | 0 | `Zara: LEATHER DOUBLE MONK STRAP SHOES`, `Massimo Dutti: Leather penny loafer` |
| `run09` | C | `minimalist` / `work` | `mxsya45j-1` | 3 / 12 | 0 | `Massimo Dutti: Oxford dress shoe`, `Zara: LEATHER DERBY SHOES` |
| `run10` | C | `semi_classic` / `travel` | `mxsyc1vv-1` | 2 / 8 | 0 | — *(honest 2-outfit banner shown)* |
| `run11` | C | `classic` / `formal` | `mxsyecl2-1` | 3 / 12 | 0 | `Massimo Dutti: Oxford shoes` |
| `run12` | C | `old_money` / `casual` (`"weekend coffee, light layers"`) | `mxsyh2sm-1` | 3 / 12 | 0 | `Zara: TUMBLED LEATHER LOAFERS`, `Massimo Dutti: chelsea boots leather` |

---

## 4. Automated Test Verification

- `npx jest __tests__/services/stylist6Dev.test.ts __tests__/features/stylist6CloudPublication.test.js`: **2 suites, 60/60 passed**
- `npx tsc --noEmit`: **0 errors**
- `node --test backend/stylist6/autonomous_stylist.test.mjs backend/stylist6/cloud_handler.test.mjs scripts/stylist6/image_access.test.mjs scripts/stylist6/import_uz_footwear.test.mjs scripts/stylist-recurrence-audit/__tests__/audit.test.mjs`: **114/115 passed** (`1` pre-existing Node ESM extensionless TS import failure at `cloud_handler.test.mjs:616`)
- `cd backend/stylist-node && npm run build && npm test`: build succeeded; **42/43 passed** (`1` pre-existing assertion at `test/stylist6-staging.test.mjs:47`)

---

## 5. Honest Release-Gate Status & Next Step

- **Staging Only:** All changes live on isolated Stylist 6 staging (`aiw-stylist6-node-staging` **v12** + Vercel Preview `dpl_HFEE8qwPkQ69Z18DbYnCNn1boSxA`). Production Stylist 5 (`generate-outfits`) was NOT modified.
- **Merchant Rights & Live Stock:** Zara UZ and Massimo Dutti UZ entries were extracted directly from live Uzbekistan storefronts with real `UZS` prices and Uzbekistan PDP URLs during this session, but **explicit merchant image licensing/rights** and **live real-time size/stock verification** remain open release gates before production promotion (per [STYLIST6_NORTH_STAR.md](../STYLIST6_NORTH_STAR.md)).
- **Human Blind Panel:** Independent 3-reviewer human blind taste comparison (`>=30` S6 vs S5 comparisons, `>=70%` win rate) remains required before promoting Stylist 6 to production.
- **Next Highest-Leverage Change:** Persist recent Stylist 6 deck history across app restarts (`AsyncStorage` hydration for `rotationDecks`) so cross-session launches also retain the 4-deck exclusion window, and run the 30-comparison blind human taste evaluation against S5.
