# AIWardrobe 10-Brand 3-Tier Activation Checklist

> **Target Brands (10):** `Massimo Dutti`, `Zara`, `COS`, `Mango`, `UNIQLO`, `H&M`, `HUGO BOSS`, `Louis Vuitton`, `Chanel`, `Hermès`
> **Source of Truth:** `data/catalog_hub/brands.registry.json` (`262` entries) & `data/catalog_hub/probe_evidence.json` (`240` probed at `2026-12-05T15:12:36.653Z`)
> **Related Guide:** [`ZERO_BUDGET_BRAND_CATALOG_HUB.md`](./ZERO_BUDGET_BRAND_CATALOG_HUB.md)

---

## 1. 10-Brand 3-Tier Coverage Matrix

All 10 target brands are covered across AIWardrobe's **3-Tier Catalog Pipeline** (`Tier A Live Zero-Auth` → `Tier B Local Repo / --import-file` → `Tier C Free Affiliate Hub Presets`), with zero WAF/CAPTCHA bypass and strict Gate F currency honesty:

| # | Brand (`slug`) | Tier / Region | Direct Probe Result | **Tier A** — Live Zero-Auth Open Hubs (`openZeroAuthHubs`) | **Tier B** — Repo `localCatalogFiles` & `--import-file` | **Tier C** — Affiliate Hub Presets (`--hub-preset`) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Louis Vuitton** (`louis-vuitton`) | `ultra_luxury` / `france` | Closed D2C maison (no open D2C API) | **7 open consignment hubs:** `qoo-online` (`/louis-vuitton-clothing` 10/10 apparel, `44,820 JPY`), `fashionphile` (`/louis-vuitton-shoes`, `$760.00 USD`), `anns-fabulous-finds` (`/louis-vuitton`, `$2,800.00 USD`), `labellov` (`/louis-vuitton`, `360.00 EUR`), `amore-vintage-japan` (`/lv-marc-jacobs-era`, `634,546 JPY`), `redeluxe` (`/louis-vuitton`, `12,202,000 UZS` geo), `hardly-ever-worn-it` (`/edit-lv-essentials`, `$880.00`) | `[]` *(use `--import-file` for saved JSON/CSV exports)* | `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal` |
| 2 | **Chanel** (`chanel`) | `ultra_luxury` / `france` | Closed D2C maison (no open D2C API) | **8 open consignment hubs:** `anns-fabulous-finds` (`/chanel`, `$3,500.00 USD`), `fashionphile` (`/chanel-belt-bags`, `$1,185.00 USD`), `madison-avenue-couture` (`/chanel-22-bags`, `$4,500.00 USD`), `boutique-patina` (`/chanel-1990s-vintage-briefcase`, `$4,750.00 USD`), `luxedh` (`/chanel-lambskin-handbags`, `$4,180.00 USD`), `amore-vintage-japan` (`/chanel-bags-under-1500`, `243,637 JPY`), `qoo-online` (`/chanel-cambon-line`, `598,000 JPY`), `hardly-ever-worn-it` (`/chanel-bags`, `$4,357.00`) | `[]` *(use `--import-file` for saved JSON/CSV exports)* | `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal` |
| 3 | **Hermès** (`hermes`) | `ultra_luxury` / `france` | Closed D2C maison (no open D2C API) | **8 open consignment hubs:** `anns-fabulous-finds` (`/2026-hermes-preview`, `$28,000.00 USD`), `qoo-online` (`/hermes-clothing` 10/10 apparel, `160,200 JPY`), `fashionphile` (`/hermes-oran-sandals`, `$550.00 USD`), `madison-avenue-couture` (`/hermes-sandals`, `$3,250.00 USD`), `rebag` (`/hermes`, `$2,525.00 USD`), `labellov` (`/hermes-birkin`, `22,250.00 EUR`), `luxedh` (`/hermes`, `$2,645.00 USD`), `jane-finds` (`/hermes-birkin-30`, `300,477,000 UZS` geo) | `[]` *(use `--import-file` for saved JSON/CSV exports)* | `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal` |
| 4 | **HUGO BOSS** (`hugo-boss`) | `menswear_tailoring` / `germany` | `HTTP 403` (Akamai) | **1 open retail hub (`robert-goddard`):** `/mens-boss-business` (`64.00 GBP`, vendor `Boss Business`) & `/mens-boss-bodywear-trainers` (`50.70 GBP`, vendor `Boss Bodywear`) | `data/shop_catalog_boss.json` (**120 rows**: `0` active, `120` `is_active: false` staged in `UZS`; auto-activated cleanly by `local.mjs`) | `zalando`, `lamoda`, `asos`, `nordstrom` |
| 5 | **Massimo Dutti** (`massimo-dutti`) | `high_street` / `spain` | `HTTP 403` (Akamai) | None *(never bypassed)* | `data/shop_catalog_massimo_dutti.json` (**397 active rows**, `UZS`) | `zalando`, `lamoda`, `asos` |
| 6 | **Zara** (`zara`) | `high_street` / `spain` | `HTTP 403` (Akamai) | None *(never bypassed)* | `data/shop_catalog_zara_downloader.json` (**1,000 active rows**), `data/shop_catalog_zara_new_2026.json` (**120 active rows**, `UZS`) | `lamoda`, `zalando`, `asos` |
| 7 | **COS** (`cos`) | `high_street` / `nordics` | `HTTP 403` (Akamai) | None *(never bypassed)* | `data/shop_catalog_cos.json` (**120 active rows**), `data/shop_catalog_cos_affordable.json` (**120 active rows**, `USD`/`EUR`) | `asos`, `zalando`, `lamoda` |
| 8 | **Mango** (`mango`) | `high_street` / `spain` | `HTTP 429` | None *(never bypassed)* | `data/shop_catalog_mango.json` (**189 active**), `data/shop_catalog_mango_20261030.json` (**120 active**), `data/shop_catalog_mango_additional.json` (**118 active**, `GBP`/`UZS`) | `asos`, `zalando`, `lamoda`, `nordstrom` |
| 9 | **UNIQLO** (`uniqlo`) | `high_street` / `japan` | Network timeout | None *(never bypassed)* | `data/shop_catalog_uniqlo.json` (**120 active**), `data/shop_catalog_uniqlo_u.json` (**120 active**, `USD`) | `nordstrom` *(plus Rakuten/Impact/Admitad direct feeds)* |
| 10 | **H&M** (`hm`) | `high_street` / `nordics` | `HTTP 403` (Akamai) | None *(never bypassed)* | `data/shop_catalog_hm.json` (**251 active**), `data/shop_catalog_hm_premium.json` (**120 active**, `USD`) | `asos`, `zalando`, `lamoda` |

> **Important Note on Non-Apparel Filtering:** `scripts/catalog-hub/normalizer.mjs` filters out non-apparel items (handbags/leather goods/perfume/candles/etc. where configured, or `skips.non_apparel`) and keeps clothing, outerwear, dresses, and footwear. On consignment hubs (`qoo-online` `/louis-vuitton-clothing`, `/hermes-clothing`; `fashionphile` `/louis-vuitton-shoes`, `/hermes-oran-sandals`; `madison-avenue-couture` `/hermes-sandals`), apparel and footwear items normalize directly into `shop_catalog`!

---

## 2. Run Tier A & Tier B Today (Zero Signup Required)

```bash
# 1. Run the unified 3-Tier pipeline across all 10 brands (Tier A -> Tier B fallback -> Tier C guide):
npm run shop:hub:ten-brands

# 2. Sync ALL 7 Tier B local_repo brands (Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS):
npm run shop:hub:local
# Apply to Supabase (requires SUPABASE_URL + SUPABASE_SERVICE_KEY):
node scripts/catalog-hub/sync.mjs --channel local_repo --max-per-brand 100 --apply

# 3. Pull Tier A ONLY (disables Tier B fallback via --strict-zero-auth):
node scripts/catalog-hub/sync.mjs --pull-brands "Louis Vuitton,Chanel,Hermès,HUGO BOSS" --strict-zero-auth --max-per-brand 15 --dry-run

# 4. Import any saved browser capture, CSV, TSV, JSON, or XML file (Tier B --import-file):
node scripts/catalog-hub/sync.mjs \
  --import-file ./exports/zara-saved.json \
  --brand zara \
  --currency USD \
  --source local_zara_export \
  --max-per-brand 100 \
  --dry-run

# Include is_active=false staged rows when importing a standalone file directly:
node scripts/catalog-hub/sync.mjs \
  --import-file data/shop_catalog_boss.json \
  --brand hugo-boss \
  --include-inactive \
  --dry-run
```

---

## 3. Tier C Free Activation Checklist (Live Daily Feeds for All 10 Brands at $0/Month)

Joining just **4 free publisher networks** ($0/month upfront, commission-only) unlocks live automated daily feeds for **all 10 brands**:

### Step 1: Join the Minimum 4 Free Publisher Networks

- [ ] **Awin** — Sign up at <https://www.awin.com/gb/publishers>
  - **Unlocks:** **Zalando** (`zalando`), **ASOS** (`asos`), **Vestiaire Collective** (`vestiaire-collective`) → covers `Massimo Dutti`, `Zara`, `COS`, `Mango`, `UNIQLO`, `H&M`, `HUGO BOSS`, `Louis Vuitton`, `Chanel`, `Hermès`
  - **Env / GitHub Secret:** `AWIN_FEED_URLS` (`awin_csv`)
- [ ] **Admitad** — Sign up at <https://www.admitad.com/publishers/>
  - **Unlocks:** **Lamoda** (`lamoda`, CIS/`UZS`/`RUB`) → covers `Massimo Dutti`, `Zara`, `Mango`, `UNIQLO`, `HUGO BOSS`
  - **Env / GitHub Secret:** `ADMITAD_FEED_URLS` (`admitad_yml_xml`)
- [ ] **Rakuten Advertising** — Sign up at <https://rakutenadvertising.com/publishers/>
  - **Unlocks:** **Nordstrom** (`nordstrom`), **FASHIONPHILE** (`fashionphile`) → covers `UNIQLO`, `Mango`, `HUGO BOSS`, `Louis Vuitton`, `Chanel`, `Hermès`
  - **Env / GitHub Secret:** `RAKUTEN_FEED_URLS` (`rakuten_tsv_xml`)
- [ ] **Impact** *(plus optional Partnerize)* — Sign up at <https://impact.com/publishers/> (and <https://partnerize.com/partners>)
  - **Unlocks:** **Farfetch Pre-Owned** (`farfetch-pre-owned`), **The RealReal** (`the-realreal`) → covers `Louis Vuitton`, `Chanel`, `Hermès`
  - **Env / GitHub Secrets:** `IMPACT_ACCOUNT_SID`, `IMPACT_AUTH_TOKEN`, `IMPACT_CATALOG_ID` (optional)

### Step 2: Copy-Paste `--hub-preset` Sync Commands (All 8 Presets)

Once your free network env vars are set in `.env` or GitHub Actions Secrets, run any preset directly (append `--apply` to upsert to `public.shop_catalog`):

```bash
# Mass-Market / High-Street Presets:
node scripts/catalog-hub/sync.mjs --hub-preset zalando --brand-filter "Massimo Dutti,Zara,COS,Mango,UNIQLO,H&M,HUGO BOSS" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset lamoda --brand-filter "Massimo Dutti,Zara,Mango,UNIQLO,HUGO BOSS" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset asos --brand-filter "Mango,HUGO BOSS" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset nordstrom --brand-filter "HUGO BOSS,Mango,UNIQLO" --max-per-brand 250 --dry-run

# Ultra-Luxury Resale Presets (Louis Vuitton, Chanel, Hermès):
node scripts/catalog-hub/sync.mjs --hub-preset farfetch-pre-owned --brand-filter "Louis Vuitton,Chanel,Hermes" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset fashionphile --brand-filter "Louis Vuitton,Chanel,Hermes" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset vestiaire-collective --brand-filter "Louis Vuitton,Chanel,Hermes" --max-per-brand 250 --dry-run
node scripts/catalog-hub/sync.mjs --hub-preset the-realreal --brand-filter "Louis Vuitton,Chanel,Hermes" --max-per-brand 250 --dry-run
```

> **Tip:** You can also trigger any preset or `local_repo` sync directly from GitHub Actions (`Actions -> Catalog Hub Sync -> Run workflow`) via the `channel` (`local_repo`) and `hub_preset` inputs in [`.github/workflows/catalog-hub-sync.yml`](../../.github/workflows/catalog-hub-sync.yml).
