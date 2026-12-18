# Personal Stylist 6 — Generated Clothing Image Recurrence Audit (2026-12-18)

**Status:** Complete (read-only audit + reusable archiving/verification tooling; no app runtime code modified; production Stylist 5 untouched)  
**Target North Star:** [docs/STYLIST6_NORTH_STAR.md](../STYLIST6_NORTH_STAR.md)  
**Git SHA (worktree & `/Users/v.zahid/AIWardrobe` `main`):** `fdcf7573`  
**Live Staging Deployments:**
- **Supabase Edge Proxy:** project `sxzdnsondpdofvupohhd`, function `aiw-stylist6-node-staging` **v11** (`verify_jwt=true`)
- **Vercel Compute:** project `aiwardrobe-stylist-compute`, deployment `dpl_4c35tjMVC1Ad2h3VJ3ZjkDoXFsFz` on `fdcf7573`
- **VLM Models Observed:** `nvidia/nemotron-3.5-super-vl-120b-a12b` (composer & editor, `visualStatus: "NVIDIA_APPLIED"`)

---

## 1. Executive Verdict

**Empirical Verdict: CONFIRMED — Systematic Lag-2 Ping-Ponging, Shoe/Bottom Inventory Bottleneck, and Cross-SKU Sibling-Product Recurrence.**

Across **11 captured runs** (**31 outfits**, **123 generated garment slots**, 123/123 downloaded images verified on disk with 0 download errors) — comprising **9 controlled Group A/B/C Simulator runs** (`run01..run08`, `run11` = 27 outfits / 108 slots) plus **2 pre-test orientation probes** (`probe01`, `probe02` = 4 outfits / 15 slots):
- **Overall Archive Totals (`analysis_summary.json`):** `11` runs, `31` outfits, `123` total slots, `123` downloaded images, **`99` unique SKUs / `99` unique image URLs / `99` unique image SHA-256 hashes**, **`20` recurring image groups (`>= 2x`)**, **`19.51%` repetition rate (`0.1951`)**.
- **Per-Slot Concentration (`per_slot_breakdown`, 0 `unknown` slots):**
  - `shoes`: `31` slots, `22` unique SKUs/SHA-256, **9 repeats (`29.03%` repeat rate)**
  - `bottom`: `31` slots, `23` unique SKUs/SHA-256, **8 repeats (`25.81%` repeat rate)**
  - `outerwear`: `30` slots, `26` unique SKUs/SHA-256, **4 repeats (`13.33%` repeat rate)**
  - `top`: `31` slots, `28` unique SKUs/SHA-256, **3 repeats (`9.68%` repeat rate)**
- **Lag-1 vs. Lag-2 Ping-Ponging (Controlled Group A & B):**
  - **100% of consecutive (lag-1) runs** had **0/12 overlap** (`run01→run02`, `run02→run03`, `run03→run04`, `run05→run06`, `run06→run07`).
  - **Lag-2 runs jumped to 3–5/12 overlap (25.0%–41.7% of an entire deck)**: Group A `run01→run03` = **5/12** (`Jaccard 0.2632`), `run02→run04` = **3/12** (`Jaccard 0.1429`), `run01→run04` (lag-3) = **1/12**; Group B `run05→run07` = **4/12** (`Jaccard 0.2000`).
- **Cross-SKU Identical-Product-Name Recurrence (Visual Contact Sheet Finding):**
  - Even when exact-SKU exclusion blocked a shoe at lag-1, sibling SKUs of the **exact same product model & name** bypassed exclusion on consecutive runs:
    - `Geox · Bexford Leather Oxfords - Black` appeared in **all 4 consecutive Group A runs (`run01..run04`)** via two sibling SKUs (`geox-u66nxd00043c9999` in `run01, run03` and `geox-u66nxb00043c9999` in `run02, run04`).
    - `Geox · Thalos Leather Oxfords - Cognac` appeared in **3 of 4 consecutive Group A runs (`run01, run02, run04`)** via two sibling SKUs (`geox-u66nya00043c6001` in `run01, run04` and another Thalos Cognac SKU in `run02`).

---

## 2. Simulator Execution & Probe Table

Executed sequentially on iPhone 17 Pro Simulator (`UDID 60B92CCE-C4AB-4067-8B12-E14A35322B27`, Expo Go `exp://127.0.0.1:8084`) with `sourceMode = shop` (`stylistSource-shop`).

### Controlled 12-Scenario Matrix (Group A, B, C)

| Run | Grp | Style | Occasion | Comment | Request ID | Status | Outfits / Items | Latency | Editor Scores |
|---|---|---|---|---|---|---|---|---|---|
| `run01` | A | `classic` | `work` | — | `mxsty6z2-1` | PASS | 3 / 12 | 41,563 ms | `[8.2, 8.5, 8.2]` |
| `run02` | A | `classic` | `work` (New Looks 2/4) | — | `mxsu03ah-2` | PASS | 3 / 12 | 16,402 ms | `[8.2, 8.0, 8.5]` |
| `run03` | A | `classic` | `work` (New Looks 3/4) | — | `mxsu1ihj-3` | PASS | 3 / 12 | 16,247 ms | `[8.2, 8.5, 8.1]` |
| `run04` | A | `classic` | `work` (New Looks 4/4) | — | `mxsu2tbm-4` | PASS | 3 / 12 | 28,814 ms | `[8.5, 8.5, 8.0]` |
| `run05` | B | `old_money` | `date` | — | `mxsu549x-1` | PASS | 3 / 12 | 18,122 ms | `[8.5, 8.1, 8.2]` |
| `run06` | B | `old_money` | `date` (New Looks 2/3) | — | `mxsu6hja-2` | PASS | 3 / 12 | 21,281 ms | `[8.7, 8.4, 8.1]` |
| `run07` | B | `old_money` | `date` (New Looks 3/3) | — | `mxsu7sjq-3` | PASS | 3 / 12 | 20,280 ms | `[8.7, 8.2, 8.4]` |
| `run08` | C | `casual` | `casual` | — | `mxsuc8tv-1` | PASS | 3 / 12 | — | — |
| `run09` | C | `minimalist` | `work` | — | `mxsuf42h-1`, `mxsui93t-1` | FAIL (`504 stylist6_timeout`) | 0 / 0 | ~72–73 s | — |
| `run10` | C | `semi_classic` | `travel` | — | `mxsulg3v-1` | FAIL (`504 stylist6_timeout`) | 0 / 0 | ~72–73 s | — |
| `run11` | C | `classic`→`old_money` | `formal` | — | `mxsurssv-1` (recovered); `mxsuonj9-1`, `mxsuq2cy-1` (`504`) | PASS (`mxsurssv-1`) | 3 / 12 | — | — |
| `run12` | C | `old_money` | `casual` | `weekend coffee, light layers` | `mxsutz22-1`, `mxsuxkxm-1` | FAIL (`504 stylist6_timeout`) | 0 / 0 | ~72–73 s | — |

### Pre-Test Orientation Probes (Captured Separately in Archive)

| Run | Grp | Style | Occasion | Request ID | Status | Outfits / Items | Latency | Editor Scores |
|---|---|---|---|---|---|---|---|---|
| `probe01` | Probe | `old_money` | `work` | `mxstuqlp-2` | PASS | 1 / 3 | — | — |
| `probe02` | Probe | `old_money` | `work` | `mxstv4re-3` | PASS | 3 / 12 | 17,321 ms | `[8.2, 8.7, 8.4]` |

**Backend Failure Receipt (`public.stylist6_request_claims`):** All 7 failed Group C attempts (`mxsuf42h-1`, `mxsui93t-1`, `mxsulg3v-1`, `mxsuonj9-1`, `mxsuq2cy-1`, `mxsutz22-1`, `mxsuxkxm-1`) recorded **HTTP `504` `outcome_code: "stylist6_timeout"`** (~72–73s server deadline exceeded, `quota_debited: true, quota_refunded: true`). `mxsurssv-1` succeeded (`200 complete`, 3 outfits / 12 items) and was recovered into `run11`.

---

## 3. Proven Root Causes (Empirical Numbers Tied to Code & SQL)

### Root Cause 1: Client Recency Window Caps at 1 Deck (12 IDs) and Drops Image & Name Keys
- **Code:** `stylist6CloudRecentExclusions` in [src/services/stylist6Dev.ts](../../src/services/stylist6Dev.ts#L50-L62) (called at [screens/AIOutfitmaker.tsx](../../screens/AIOutfitmaker.tsx#L2719) and [L2827](../../screens/AIOutfitmaker.tsx#L2827)) reads **only** `history?.previousDeckProductKeys`, ignoring `olderRecentProductKeys`, `rotationDecks` (stored up to 12 decks in [src/services/recentOutfitIds.ts](../../src/services/recentOutfitIds.ts#L201-L229)), and `previousShoeProductKeys`. It filters strictly `x.startsWith('id:')` (discarding `i:` image URL keys and `n:` product name keys) and slices to `.slice(-12)`.
- **Empirical Proof:** Explains why **lag-1 overlap is 0/12** across all 5 consecutive pairs, while **lag-2 overlap immediately rebounds to 5/12, 3/12, and 4/12** as soon as items from deck `N-2` fall out of the 12-ID exclusion window.

### Root Cause 2: `cloud_handler.mjs` Drops `generationRequestId` & `seed`, Freezing `variationSeed` at `"32"`
- **Code:** In [backend/stylist6/cloud_handler.mjs](../../backend/stylist6/cloud_handler.mjs#L2453-L2476), the `input` object passed to `runAutonomousVisualStylist` (`:2568-2591`) omits both `generationRequestId` and `seed`. Consequently, [backend/stylist6/autonomous_stylist.mjs](../../backend/stylist6/autonomous_stylist.mjs#L1266) falls back to `(request.recentSignatures || []).length`. Because `recentSignatures` is capped at 32 server-side (`cloud_handler.mjs:2457`), `variationSeed` plateaus at `"32"` once a user's history fills.
- **Empirical Proof:** `scoreForRack` (`autonomous_stylist.mjs:440-470`) uses `variationSeed` as its only per-run jitter (`0..1.3986`) and `maxPerSlot = 8` (`displayCap = 8`, `:420`). With `variationSeed` frozen at `"32"`, the top-8 showroom board for any `(style, occasion)` is static across runs. Once an item from `run01` exits the 12-ID `excludeItemIds` list on `run03`, it re-wins the exact same top-8 slot and `temperature: 0.3` VLM selection.

### Root Cause 3: Severe `shoes` Inventory Bottleneck in Live Supabase Catalog (`114` Total Candidates)
- **Live SQL (`sxzdnsondpdofvupohhd`):** Out of **7,102** active `shop_catalog` rows (**8,448** active `catalog_visual_fashion` `version=1` profiles), the `catalog_discovery_candidates` RPC yields:
  - `top`: **2,930** passing discovery (**2,804** w/ visual profile, 95.7%)
  - `outerwear`: **1,869** passing discovery (**1,835** w/ visual profile, 98.2%)
  - `bottom`: **1,577** passing discovery (**1,561** w/ visual profile, 99.0%)
  - `shoes`: **114** passing discovery (**103** w/ visual profile, **90.4%**)
- **5-Seed Discovery Overlap (`test_seed_1`..`test_seed_5`, `p_limit=100`):** While `top`, `outerwear`, and `bottom` average **36.1–39.5%** top-100 overlap across seeds, `shoes` averages **90.4%** top-100 overlap (**75/114** shoes appear in all 5 seeds).
- **Empirical Proof:** `shoes` has the highest repeat rate in the archive (**29.03%**, 9/31 slots), led by `ecco-525604-01482` (4x across `run01, run03, run06, run11`) and sibling-SKU Geox oxfords/loafers.

### Root Cause 4: Exact-ID-Only Exclusion & Duplicate/Sibling SKUs in `shop_catalog`
- **Code & SQL:** `filterAutonomousHardGates` (`autonomous_stylist.mjs:217-218, 260`) checks only `id` and `baseProductId(id)` — not `image_url` or normalized `(brand, name)`. Live `shop_catalog` contains **19 duplicate `image_url` groups totaling 56 rows (37 extra duplicate rows)** across UNIQLO (21 rows), Massimo Dutti (27 rows), and Tommy Hilfiger cross-feed pairs (`fr-tommy-*` vs `tommy-*`, 8 rows), plus sibling-SKU product pairs like `geox-u66nxd00043c9999` / `geox-u66nxb00043c9999` (`Bexford Leather Oxfords - Black`).

### Root Cause 5: `recentSignatures` Unused Inside `runAutonomousVisualStylist` & Deterministic Act 2 Swap
- `recentSignatures` is passed to `runAutonomousVisualStylist` (`cloud_handler.mjs:2457`) but is **never read** for outfit/item diversity inside `autonomous_stylist.mjs` (only its `.length` is used in the `:1266` fallback).
- Act 2 `selectSwapCandidates` (`autonomous_stylist.mjs:1089-1160`) uses `stableHashNum('swap|' + look.id + '|' + it.id)` with no `variationSeed` and `temperature: 0.2` (`:1653`).

---

## 4. Archive Structure & Independent Verification Receipts

Private gitignored archive: `.private/generated_clothing_archive/` (confirmed gitignored via `.gitignore` entry `.private/`; `git ls-files .private` returned 0 files).
- `raw_responses/*.json` (`11` files), `runs/*.json` (`11` files), `manifest.jsonl` (`123` records)
- `clothing_images/by_run/` (`123` downloaded images) & `clothing_images/unique_by_hash/` (`99` deduplicated images)
- `contact_sheets/` (`all_runs_master_sheet.jpg`, `recurring_images_sheet.jpg`, and per-run deck sheets)
- `simulator_screenshots/` (PNGs for `run01`–`run08` + `run10_error.png`, `run11_error.png`, `run12_error.png`)
- `analysis_summary.json`, `generated_items.csv`, `captured_request_ids.json`

**Verification Checks Run After Final Tooling Polish:**
1. **Archive Integrity (123/123):** Independently walked all 11 `raw_responses/*.json` → **123/123** items present in `manifest.jsonl` (0 missing), **0 `unknown` slots**, **123/123** non-empty image files on disk, **123/123** exact `image_sha256` match, **123/123** valid images via Pillow (`72` JPEG, `50` WEBP, `1` AVIF).
2. **Independent Math:** Recomputed unique SKUs (`99`), unique URLs (`99`), unique SHA-256 (`99`), and `per_slot_breakdown` (`top` 9.68%, `outerwear` 13.33%, `bottom` 25.81%, `shoes` 29.03%) — exact 100% match with `analysis_summary.json`.
3. **Unit & Integration Tests:** `node --test scripts/stylist-recurrence-audit/__tests__/audit.test.mjs` — **7/7 passed, 0 failed** (487.01 ms).
4. **North Star Compliance Note:** Merchant public image URLs are archived locally in `.private/` solely for QA/verification and are **never** committed; `live_in_stock` / merchant inference rights and `>=70%` blind human evaluation over `>=30` scenarios remain separate release gates before promoting Stylist 6 to production. Production Stylist 5 (`generate-outfits`) was not modified.

---

## 5. Ranked Next Fixes

1. **[P0 — High Impact, Low Risk] Pass `generationRequestId` / `seed` into `runAutonomousVisualStylist` (`cloud_handler.mjs:2453-2476`):** Stops `variationSeed` from freezing at `"32"` so `scoreForRack` (`autonomous_stylist.mjs:440-470`) rotates the top-8 showroom board across runs.
2. **[P0 — High Impact, Low Risk] Expand Client Recency Exclusion Window & Enforce Image/Name Deduplication (`src/services/stylist6Dev.ts:50-62`, `autonomous_stylist.mjs:217-260`):** Include `olderRecentProductKeys` (e.g., last 3–5 decks / 36–60 IDs), `i:` image URL keys, and `n:` product name keys in `stylist6CloudRecentExclusions`, and enforce `image_url` + normalized `(brand, name)` exclusion inside `filterAutonomousHardGates` to eliminate lag-2 ping-ponging and sibling-SKU bypasses (like `Bexford Leather Oxfords - Black`).
3. **[P1 — High Impact, Medium Effort] Expand `shoes` Catalog Inventory & Visual Profiles (`shop_catalog` / `catalog_visual_fashion`):** Only 114 active shoes pass `catalog_discovery_candidates` (vs. 1,577–2,930 for garment slots), causing a 29.03% shoe repeat rate and 90.4% cross-seed overlap.
4. **[P1 — Reliability] Investigate 72–73s `504 stylist6_timeout` Failures on Group C:** 7 attempts across `minimalist|work`, `semi_classic|travel`, `classic|formal`, and `old_money|casual` exceeded the server deadline (with quota cleanly refunded).
