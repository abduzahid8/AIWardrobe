# Supabase Greenfield Migration Report — `sxzdnsondpdofvupohhd`

**Date:** 2026-12-01  
**Branch:** `supabase_database_migration`  
**Config Cutover Commit:** `7b74feba07fc160396260cd711f63bee7bd5f46f`

---

## 1. Source & Target Projects

| Property | Legacy Source | New Greenfield Target |
|---|---|---|
| Project Ref | `fyqpifmrsftsfqibhwhy` | `sxzdnsondpdofvupohhd` |
| Name / Org | `abduzahid8's Project` (`whcubyussorjwrdghvrq`) | `AIWardrobe` (`wjazjbaxetyqqakvpelz` / `vahijanovzahid1@gmail.com's Org`) |
| Region | — | `ap-northeast-1` |
| Status / Engine | Billing-blocked (`HTTP 402` on REST endpoints) | `ACTIVE_HEALTHY`, Postgres `17.12.0.002` |
| Supabase URL | `https://fyqpifmrsftsfqibhwhy.supabase.co` | `https://sxzdnsondpdofvupohhd.supabase.co` |
| Publishable Key | — | `sb_publishable_Ux6PlRaFTDV8GlKewMvUeg_kVpIGVXE` |
| Legacy Anon Key | Replaced | `eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InN4emRuc29uZHBkb2Z2dXBvaGhkIiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTYwOTczMDksImV4cCI6MjExMTY3MzMwOX0.GL5Ybugm7R1pnspKymgu4Wfwp8bJwMnwMw6nDw6iFFs` |

Because `fyqpifmrsftsfqibhwhy` returned `HTTP 402` and could not be exported from, the repository migrations, edge functions, and clean catalog JSON feeds served as the authoritative greenfield source.

---

## 2. Filtered Greenfield Schema (`m00`, `g01`–`g10`)

### Applied Migrations (11)

| Order | Migration Name | Version |
|---|---|---|
| 0 | `m00_extensions_and_security_schema` | `20261201064849` |
| 1 | `g01_core_tables_and_helpers` | `20261201065624` |
| 2 | `g02_catalog_content_and_storage` | `20261201065711` |
| 3 | `g03_billing_usage_and_rates` | `20261201065730` |
| 4 | `g04_stylist5_and_6_tables` | `20261201065810` |
| 5 | `g05_stylist_retrieval_rpcs` | `20261201065903` |
| 6 | `g06_content_seeds` | `20261201065956` |
| 7 | `g07_triggers_and_dml_functions` | `20261201070111` |
| 8 | `g08_pg17_revokes` | `20261201070135` |
| 9 | `g09_cron_helpers_and_jobs` | `20261201070453` |
| 10 | `g10_advisor_hardening` | `20261201070510` |

### Verified Database State

- **Public Tables:** `39` tables in `public`, `0` without Row Level Security (`ENABLE ROW LEVEL SECURITY` enforced on all 39).
- **Storage Buckets (4):**
  - `avatars` (private)
  - `wardrobe-images` (private)
  - `shop-catalog` (public)
  - `guide-images` (public, with public `SELECT` and `public.is_admin()` write policies)
- **Extensions:** `pg_cron`, `pg_stat_statements`, `pg_trgm`, `pgcrypto`, `uuid-ossp`, `vector`, `plpgsql`, `supabase_vault`.
- **Active `pg_cron` Jobs (3):**
  - `aiwardrobe-usage-retention` (`* * * * *`)
  - `aiw-s6-expired-delivery-results` (`*/15 * * * *`)
  - `aiw-s6-expired-cache-entries` (`*/15 * * * *`)

### Filtered / Excluded Legacy Objects

- **Skipped 9 Legacy/Unused Migrations:**
  - `025_repair_featured_capsule_images` (hardcoded `fyqpifmrsftsfqibhwhy` URLs; superseded by `20261030173400_refresh_featured_capsule_images`)
  - `20261021131227_budget_catalog_candidates`
  - `20261103120000_phase3_style_os`
  - `20261104120000_phase4_visual_os`
  - `20261105120000_phase5_platform`
  - `20261106120000_phase6_growth`
  - `20261108121000_stylist5_source_taxonomy`
  - `20261108130000_stylist5_cloud_rollback`
  - `add_admin_management`
- **Excluded Tables / Views / Buckets / Overloads:**
  - `brand_click_stats` view (from `017` / `030`)
  - `purchase_fit_evidence`, `purchase_fit_profiles`, `purchase_price_watches` (partial filter on `20261102173109`; kept `shop_merchants`, `shop_offers`, `shop_price_history`, `record_shop_offer_price`)
  - Unused buckets `AIWARDROBE` and `user_uploads` (from `001`)
  - Legacy 8-argument `catalog_discovery_candidates` overload (dropped)
- **Security & PG17 Fixes:**
  - Replaced email-based `guide_page` admin policy with `public.is_admin()`
  - Installed `pgcrypto` in `extensions` schema and added explicit PG17 least-privilege `REVOKE`/`GRANT` statements (`g08_pg17_revokes`)

### Advisor Status

- `0` `ERROR`s
- `0` `rls_enabled_no_policy`
- `0` `auth_rls_initplan`
- `0` `unindexed_foreign_keys`
- `0` missing `search_path`
- Remaining `INFO`/`WARN` lints are expected:
  - `1` `anon_security_definer_function_executable` (`is_username_available`)
  - `6` `authenticated_security_definer_function_executable`
  - `6` `multiple_permissive_policies` (admin vs. authenticated `SELECT`)
  - `8` `duplicate_index`
  - `62` `unused_index` (empty user tables on greenfield cutover)

---

## 3. Clean Catalog & Content Seed

- **`shop_catalog`:** `7,391` total rows across `96` brands (`6,694` `is_active = true` + `697` `is_active = false`; `7,388` catalog feed rows + `3` active inspo rows from `g06`).
  - `0` legacy `fyqpifmrsftsfqibhwhy.supabase.co` URLs.
  - `111` synthetic `/cdn/*_flat.jpg` / underscore-host feeds excluded during seed generation.
  - `144` rows matching `%_flat.jpg%` in the live table are verified merchant CDN URLs (`138` Barbour `_02flat.jpg` + `6` Everlane Shopify `_flat.jpg`).
- **Content & Config Tables:**
  - `featured_capsules`: `3`
  - `promo_codes`: `1`
  - `guide_page`: `1`
  - `home_occasions`: `2`
  - `inspo_looks`: `12`
  - `inspo_look_products`: `50`
  - `catalog_visual_worker_config`: `1`
  - `app_config`: `0` (secrets/tokens intentionally not seeded in migrations; see §6)
- **Greenfield Cutover Scope:** User accounts, `profiles`, `wardrobe_items`, `saved_outfits`, `catalog_garment_intelligence`, and binary storage objects were **not** copied from the blocked legacy project `fyqpifmrsftsfqibhwhy`.

---

## 4. Edge Functions (12 Deployed, 8 Skipped)

### Deployed (`status: ACTIVE`, `version: 1`)

| Slug | Function ID | `verify_jwt` | `OPTIONS` | `POST` (anon key) | Observed Behavior |
|---|---|---:|---:|---:|---|
| `body-profiles` | `0637ea0b-ce88-4cf4-8ee7-2f84a1a1ba73` | `true` | `200` | `401` | `INVALID_TOKEN` |
| `delete-account` | `25ffe69d-e624-439d-8e22-e249d5eaf8c6` | `true` | `200` | `401` | `Invalid or expired token` |
| `redeem-promo` | `2ddf329e-3563-4d2b-944b-8b49e8322545` | `true` | `200` | `410` | App Store 3.1.1 guard active (`401` unauth) |
| `analytics` | `1dfc30e5-bba7-48f5-9ccc-8b995a43f3fb` | `false` | `200` | `400` | Auth optional; validates `events` array |
| `revenuecat-webhook` | `8b9cf77e-583c-4901-a6aa-5ebfdd987682` | `false` | `200` | `503` | Fails closed until `REVENUECAT_WEBHOOK_SECRET` is set |
| `aiw-stylist6-node-staging` | `33ee5d06-b765-469c-9acf-6a4cb52fc0ea` | `true` | `200` | `503` | `import_map=true`; fails closed (`staging_transport_unconfigured`) until `STYLIST6_NODE_SHARED_SECRET` is set |
| `budget-rates` | `7f81a889-96e4-43af-a8b8-ef9ccf495d7b` | `true` | `200` | `401` | Auth gate active |
| `sync-subscription` | `b12dbacb-3344-47de-a569-f1297e389922` | `true` | `200` | `401` | Gateway + `enforceRateLimit` active |
| `ai-chat` | `5c05308d-1c6f-47c6-ae5a-1ec7f37ebc09` | `true` | `200` | `401` | Gateway + `enforceRateLimit` active |
| `analyze-outfit` | `88c37ebb-ce5c-445d-9e45-940669986c34` | `true` | `200` | `401` | Gateway + `enforceRateLimit` active |
| `ai-process` | `844dbf58-4ef9-4f00-a5dc-dab3430da6d9` | `true` | `200` | `400` / `401` | `{}` returns `400 Image is required`; `{"operation":"classify","image":"abc"}` returns `401` |
| `generate-outfits` | `f4d98887-f4d2-4c9d-8971-5f574d44d53f` | `false` | `200` | `401` | Internal JWT check (`stage: admission`) |

Zero boot, import, `404`, or `502` errors were observed across all 12 functions.

### Skipped Legacy / Unused Functions (8)

`add-clothing-batch`, `aiw-stylist6-node-render-staging`, `catalog-visual-worker`, `create-trip-plan`, `mannequin-tryon`, `save-wardrobe-items`, `try-on`, `weather`.

---

## 5. Repository Config & Verification

### Config & Test Cutover (`7b74feba07fc160396260cd711f63bee7bd5f46f`)

Updated `22` files (`29 insertions(+), 29 deletions(-)`) across Groups A, B, and C:

- **Group A — Active Runtime, App, Stylist 6 & CLI Config (8):**
  - `eas.json` (`EXPO_PUBLIC_SUPABASE_URL` and legacy `EXPO_PUBLIC_SUPABASE_ANON_KEY`)
  - `supabase/.temp/linked-project.json` (`ref: "sxzdnsondpdofvupohhd"`, `name: "AIWardrobe"`, `organization_id`/`organization_slug: "wjazjbaxetyqqakvpelz"`)
  - `backend/supabase/supabase/.temp/linked-project.json`
  - `backend/stylist6/catalog_photo_cache.mjs` (`FIRST_PARTY_HOST`)
  - `scripts/stylist6/image_access.mjs` (`HOST_ALLOWLIST` and `FIRST_PARTY_INFERENCE_HOSTS`)
  - `scripts/stylist6/edge_package.mjs` (`project_id`)
  - `backend/stylist-proxy/stylist6-staging.ts` (deploy/secrets CLI ref comments)
  - `scripts/add-massimo-dutti-2026.js` (fallback `SUPABASE_URL`)
- **Group B — Coupled Unit Tests (5):**
  - `backend/stylist6/catalog_photo_cache.test.mjs`
  - `backend/stylist6/cloud_handler.test.mjs`
  - `backend/stylist6/e2e_world_class_pipeline.test.mjs`
  - `scripts/stylist6/ingest_licensed_product_photos.test.mjs`
  - `backend/stylist-node/test/stylist6-single-smoke.test.mjs`
- **Group C — Staging / Ops / Visual / E2E Scripts (9):**
  - `backend/stylist-node/scripts/stylist6-staging-smoke.mjs`
  - `backend/stylist-node/scripts/authorized-staging-smoke.mjs`
  - `scripts/stylist6/staging_e2e_acceptance.mjs`
  - `scripts/stylist6/staging_authenticated_probe.mjs`
  - `scripts/stylist6/frozen_catalog.mjs`
  - `scripts/visual/cloud/configure.mjs`
  - `scripts/visual/cloud/release.mjs`
  - `scripts/visual/export_catalog.mjs`
  - `scripts/visual/import_catalog.mjs`

Groups D (`__tests__/utils/shopCatalogOrder.test.ts`, `__tests__/hooks/featuredCapsulesRepair.test.ts`), E (historical migration `025`, `scripts/stylist5/*`, `scripts/load/*`, `scripts/validation/*`), and F (`work/stylist-fix/*`) were intentionally left untouched. Active-config scans confirm `0` remaining `fyqpifmrsftsfqibhwhy` references in active app, config, or Stylist 6 files.

### Live PostgREST & RPC Verification (Anon Key)

- **Public `Prefer: count=exact` checks:** `shop_catalog` = `6694` (active rows via RLS `is_active = TRUE`), `featured_capsules` = `3`, `guide_page` = `1`, `home_occasions` = `2`, `inspo_looks` = `12`, `inspo_look_products` = `50`, `promo_codes` = `1`.
- **RPC checks:** `catalog_discovery_candidates` (`HTTP 200`, returns live rows), `catalog_stylist_candidates_compact` (`HTTP 200`), `is_username_available` (`HTTP 200`, `true` for probe handle).
- **Private table isolation:** `profiles`, `app_config`, `subscriptions`, `usage_counters`, and `stylist6_request_claims` all return `HTTP 401` (`42501 permission denied`) to `anon`.

### Automated Test & Typecheck Results

*(Executed in the worktree with a temporary symlink to `/Users/v.zahid/AIWardrobe/node_modules`, removed cleanly prior to committing.)*

- `npx tsc --noEmit`: **PASS** (exit `0`).
- `npx jest` / `npx jest --no-cache`: **PASS** — `326/326` test suites, `3,566/3,566` tests passed (exit `0`).
- `node --test` on the 5 test files modified in `7b74feba`: **`106/107` passed**; `1` pre-existing failure (`backend/stylist6/cloud_handler.test.mjs:616` — `ERR_MODULE_NOT_FOUND` for extensionless `./outfitGenerationFailure` imported by `src/services/stylist6Dev.ts` under raw Node ESM).
- Broader `node --test` sweep (`backend/stylist6/*.test.mjs`, `scripts/stylist6/*.test.mjs`, `backend/stylist-node/test/*.test.mjs`): **`841/845` passed**; `4` pre-existing failures verified identically on unmodified `HEAD` (`00663a22`): `backend/stylist-node/test/handler.test.mjs:19` & `:66`, `backend/stylist-node/test/render-server.test.mjs:1` (missing unbuilt `backend/stylist-node/dist/stylist6-http-route.mjs`), and `backend/stylist6/cloud_handler.test.mjs:616`.

---

## 6. Manual Dashboard, Secret & Infrastructure Cutover Checklist

All secret values below must be configured manually in the respective dashboards / host environments (never committed to git).

### A. Supabase Edge Function Secrets (`sxzdnsondpdofvupohhd`)

*(Auto-injected by Supabase runtime: `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`.)*

- **Billing / RevenueCat (`revenuecat-webhook`, `sync-subscription`):**
  - `REVENUECAT_WEBHOOK_SECRET` (must differ from the API key and not start with `appl_`, `goog_`, or `test_`)
  - `REVENUECAT_SECRET_API_KEY` (or `REVENUECAT_API_KEY`)
  - `REVENUECAT_ENVIRONMENT` (`PRODUCTION` or `SANDBOX`)
  - `REVENUECAT_SANDBOX_USER_IDS` (optional comma-separated UUID list)
- **Stylist 6 Staging Proxy (`aiw-stylist6-node-staging`):**
  - `STYLIST6_NODE_SHARED_SECRET` (>=32 chars, matching the Vercel Preview compute deployment)
  - `STYLIST_VERCEL_BYPASS_SECRET` (optional Vercel protection bypass token)
  - `STYLIST6_NODE_ORIGIN` (optional HTTPS `.vercel.app` origin override)
- **AI Providers (`generate-outfits`, `ai-chat`):**
  - `NVIDIA_API_KEY` (required by `generate-outfits` unless `nvidia_token` is populated in `app_config`)
  - Optional `generate-outfits` / `ai-chat` overrides: `NVIDIA_OUTFIT_MODEL`, `NVIDIA_TEXT_MODEL`, `NVIDIA_MODEL`, `STYLIST_OPTIONAL_LAYER_V1`
  - Optional `ai-chat` failover keys/models: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `AIONLABS_API_KEY`, `AIONLABS_MODEL`, `COHERE_API_KEY`, `OLLAMA_API_KEY`, `OLLAMA_MODEL`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`
- **Operational Kill Switches / Feature Gates (`_shared/rateLimit.ts`, `redeem-promo`):**
  - `AIWARDROBE_PAID_WORK_DISABLED` (optional emergency kill switch)
  - `AIWARDROBE_DISABLED_PAID_FEATURES` (optional comma-separated feature list, e.g. `try-on`)
  - `PROMO_CODES_ENABLED` (keep unset/`false` for App Store 3.1.1 compliance)

### B. `public.app_config` Table (`0` rows currently)

- **`nvidia_token` (REQUIRED):** Both `analyze-outfit` and `ai-process` read `nvidia_token` exclusively from `public.app_config` (no `Deno.env` fallback).
- **Optional `app_config` keys read by Edge Functions:** `replicate_token` (`ai-process`), `gemini_token` (`ai-chat`), `gemma` (`generate-outfits` fallback token), `nvidia_model`, `nvidia_text_model` (`generate-outfits`).

### C. Supabase Auth Settings (`sxzdnsondpdofvupohhd`)

- Configure **Site URL** and **Redirect URLs** (app deep-link scheme `aiwardrobe://...`, Expo/dev callback URLs).
- Configure **Apple Sign-In** and **Google OAuth** provider client IDs and secrets.

### D. RevenueCat Dashboard

- Update the webhook endpoint URL to `https://sxzdnsondpdofvupohhd.supabase.co/functions/v1/revenuecat-webhook` with authorization header `Bearer <REVENUECAT_WEBHOOK_SECRET>`.

### E. External Hosting, CI & Local Environment Variables

- **Vercel (`backend/stylist-node`):** Update `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` to `sxzdnsondpdofvupohhd` (keep `STYLIST6_NODE_SHARED_SECRET`, `STYLIST_NODE_SHARED_SECRET`, `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, and Stylist 6 feature flags aligned).
- **Render / Express API (`backend/api/`):** Update `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` to `sxzdnsondpdofvupohhd`.
- **GitHub Actions (`.github/workflows/shop-sync-zara-men.yml`):** Update `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` repository secrets to `sxzdnsondpdofvupohhd` (keep `APIFY_API_TOKEN`).
- **Local `.env` / `.env.local`:** Update `EXPO_PUBLIC_SUPABASE_URL`, `EXPO_PUBLIC_SUPABASE_ANON_KEY`, `SUPABASE_URL`, and `SUPABASE_SERVICE_KEY` (plus `SUPABASE_ANON_KEY` / `AIW_TEST_SERVICE_ROLE_KEY` where staging smoke scripts are run).

### F. Optional Data & Storage Follow-ups

- Populate `catalog_garment_intelligence` (and visual embeddings/profiles if used by retrieval/ranking).
- Upload or mirror any owner-managed public storage assets into `guide-images` / `shop-catalog` if not served from external merchant CDNs.
