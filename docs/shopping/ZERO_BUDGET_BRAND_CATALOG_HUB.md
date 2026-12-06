# AIWardrobe Zero-Budget Multi-Brand Catalog Hub

> **Scope:** $0/month, **zero-registration & 3-tier** multi-brand fashion catalog ingestion into `public.shop_catalog` (`scripts/catalog-hub/`, `data/catalog_hub/`, `.github/workflows/catalog-hub-sync.yml`).
> **Status:** Live-probed (`2026-12-05T15:12:36.653Z`, **262** registry entries / **240** probed domains in `data/catalog_hub/brands.registry.json` & `probe_evidence.json`). **98 `live_verified` zero-auth sources** (`95` `shopify_json` + `3` `jsonld_sitemap`), including **56 open multi-brand luxury/consignment/retail hubs**, **41 iconic designer & global brands** in `openZeroAuthHubs` (now including **Louis Vuitton, Chanel, Hermès, and HUGO BOSS**), and **7 mass-market brands** backed by verified `localCatalogFiles`.
> **10-Brand Checklist:** See [`TEN_BRAND_ACTIVATION_CHECKLIST.md`](./TEN_BRAND_ACTIVATION_CHECKLIST.md) for the step-by-step **3-Tier** activation guide covering `Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS, Louis Vuitton, Chanel, Hermès`.

---

## 1. Zero-Registration Live Now: Pull World Luxury & Popular Brands Today (No Signup, No API Keys, $0)

You do **not** need to register for any affiliate network or buy any API key to start pulling live collections from **Loro Piana, Brunello Cucinelli, ZEGNA, Kiton, Ralph Lauren, Gucci, Prada, Saint Laurent, Bottega Veneta, Moncler, Stone Island, Burberry, Giorgio Armani, Balenciaga, LOEWE, Valentino, CELINE, TOM FORD, The Row, Versace, Dolce & Gabbana, Maison Margiela, Rick Owens, Thom Browne, Acne Studios, Jacquemus, Comme des Garçons, Louis Vuitton, Chanel, Hermès, HUGO BOSS, Nike, adidas, New Balance, Lacoste, Calvin Klein, Carhartt WIP, Arc'teryx, Salomon, ASICS, Barbour**, plus 40+ direct D2C & contemporary brands.

**How the 3-Tier Catalog Pipeline works (`sync.mjs`):**
1. **Tier A (`live_zero_auth`):** Open Shopify Plus multi-brand luxury, consignment, and retail hubs + open JSON-LD sitemaps (`98` `live_verified` sources). No signup, no API keys.
2. **Tier B (`local_repo` & `--import-file`):** Verified local repository catalogs (`data/shop_catalog_*.json` for **Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS**) and user-supplied `--import-file` exports (JSON/CSV/TSV/XML, with `--include-inactive` for staged `is_active: false` rows).
3. **Tier C (`--hub-preset`):** Ready-to-activate free affiliate hub presets (`zalando`, `lamoda`, `asos`, `nordstrom`, `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal`). When `--pull-brands` runs without `--strict-zero-auth`, `sync.mjs` automatically cascades `Tier A -> Tier B -> Tier C`.

```bash
# 1. Pull ALL live-verified direct brands + open multi-brand hubs (Tier A dry-run preview, $0, 0 signup)
npm run shop:hub:zero-auth

# 2. Run the 3-Tier Pipeline across all 10 target mass-market + ultra-luxury brands:
npm run shop:hub:ten-brands

# 3. Sync all 7 Tier B local_repo catalogs (Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS):
npm run shop:hub:local

# 2. Pull specific luxury & global brands right now with zero registration:
node scripts/catalog-hub/sync.mjs --zero-auth \
  --pull-brands "Loro Piana,Brunello Cucinelli,ZEGNA,Ralph Lauren,Gucci,Prada,Saint Laurent,Bottega Veneta,Moncler,Stone Island,Burberry" \
  --max-per-brand 25 \
  --out-dir tmp/zero-auth-luxury \
  --dry-run

# 3. Pull a specific designer collection handle directly from an open hub:
node scripts/catalog-hub/sync.mjs \
  --brand base-blu \
  --collection loro-piana-man,prada-man,moncler \
  --brand-filter "Loro Piana,Prada,Moncler" \
  --max-per-brand 50 \
  --dry-run

# 4. Look up any brand's zero-auth hubs, local fallbacks, and exact commands:
node scripts/catalog-hub/sync.mjs --find-brand "Loro Piana"
node scripts/catalog-hub/sync.mjs --find-brand "Massimo Dutti"
node scripts/catalog-hub/sync.mjs --find-brand "Ralph Lauren"

# 5. Write directly to Supabase public.shop_catalog (only SUPABASE_URL + SUPABASE_SERVICE_KEY needed):
node scripts/catalog-hub/sync.mjs --zero-auth \
  --pull-brands "Loro Piana,Brunello Cucinelli,ZEGNA,Ralph Lauren,Gucci,Prada,Burberry" \
  --max-per-brand 50 \
  --apply
```

---

## 2. Verified Zero-Auth Designer Coverage Matrix (41 Iconic Brands Pullable Today)

Every brand below was live-verified (`2026-12-05T15:12:36.653Z`) via HTTP 200 `/collections/<handle>/products.json` with matching `vendor`, HTTPS product images, and Gate F ISO currency verification (`data/catalog_hub/brands.registry.json` & `probe_evidence.json`).

| # | Slug | Brand | Region | Direct Status | Open Zero-Auth Hub(s) & Verified Collection Handle(s) | Verified Currency & Sample Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `loro-piana` | **Loro Piana** | `italy` | `blocked_direct_use_affiliate` | `base-blu` (`/loro-piana-man`), `luxgentleman` (`/brand-loro-piana`) | `EUR` (e.g. `400.00 EUR` on Base Blu), `UZS` (`12,324,000 UZS` geo on LuxGentleman) |
| 2 | `brunello-cucinelli` | **Brunello Cucinelli** | `italy` | `blocked_direct_use_affiliate` | `boyds-philadelphia` (`/brunello-cucinelli`), `base-blu` (`/brunello-cucinelli-lifestyle`) | `USD` (`928.00 USD` on Boyds), `EUR` (`1350.00 EUR` on Base Blu) |
| 3 | `zegna` | **ZEGNA** | `italy` | `blocked_direct_use_affiliate` | `boyds-philadelphia` (`/zegna`), `base-blu` (`/zegna-man`) | `USD` (`1690.00 USD` on Boyds), `EUR` (`2750.00 EUR` on Base Blu) |
| 4 | `kiton` | **Kiton** | `italy` | `affiliate_ready` | `shop-the-finest` (`/kiton`) | `USD` (`249.00 USD` on Shop The Finest) |
| 5 | `ralph-lauren` | **Ralph Lauren** | `us` | `blocked_direct_use_affiliate` | `end-clothing` (`/mens-polo-ralph-lauren`), `atelier-new-york` (`/polo-ralph-lauren`), `sartoriale` (`/ralph-lauren`) | `GBP` (`81.00 GBP` on END.), `USD` (`69.50 USD` on Atelier NY; `420.00 USD` on Sartoriale) |
| 6 | `gucci` | **Gucci** | `italy` | `blocked_direct_use_affiliate` | `sartoriale` (`/gucci`), `kith` (`/gucci`) | `USD` (`150.00 USD` on Sartoriale), `UZS` (`5,148,000 UZS` geo on Kith) |
| 7 | `prada` | **Prada** | `italy` | `blocked_direct_use_affiliate` | `base-blu` (`/prada-man`) | `EUR` (`970.00 EUR` on Base Blu) |
| 8 | `saint-laurent` | **Saint Laurent** | `france` | `blocked_direct_use_affiliate` | `base-blu` (`/saint-laurent`), `end-clothing` (`/mens-saint-laurent`), `elysewalker` (`/saint-laurent`), `sartoriale` (`/saint-laurent-paris`) | `EUR` (`890.00 EUR`), `GBP` (`220.00 GBP`), `USD` (`890.00 USD` / `1750.00 USD`) |
| 9 | `bottega-veneta` | **Bottega Veneta** | `italy` | `blocked_direct_use_affiliate` | `base-blu` (`/bottega-veneta`), `antonioli` (`/designer-bottega-veneta-woman`), `atelier-new-york` (`/bottega-veneta`), `kirna-zabete` (`/bottega-veneta`), `sartoriale` (`/bottega-veneta`) | `EUR` (`350.00`–`2100.00 EUR`), `USD` (`290.00`–`1440.00 USD`) |
| 10 | `moncler` | **Moncler** | `italy` | `blocked_direct_use_affiliate` | `base-blu` (`/moncler`) | `EUR` (`480.00 EUR` on Base Blu) |
| 11 | `stone-island` | **Stone Island** | `italy` | `blocked_direct_use_affiliate` | `atelier-new-york` (`/stone-island`), `canoe-club` (`/stone-island`) | `USD` (`720.00 USD` on Atelier NY), `UZS` (`35,564,000 UZS` geo on Canoe Club) |
| 12 | `burberry` | **Burberry** | `uk` | **`live_verified`** (`jsonld_sitemap`) | Direct `jsonld_sitemap` + `end-clothing` (`/burberry`), `antonioli` (`/accessories-burberry-man`), `luxgentleman` (`/brand-burberry`) | `USD` (direct), `GBP` (`949.00 GBP` on END.), `EUR` (`390.00 EUR` on Antonioli), `UZS` (`10,476,000 UZS` geo) |
| 13 | `giorgio-armani` | **Giorgio Armani** | `italy` | `affiliate_ready` | `kith` (`/giorgio-armani-kith`) | `UZS` (`42,111,000 UZS` geo on Kith) |
| 14 | `balenciaga` | **Balenciaga** | `france` | `affiliate_ready` | `the-webster` (`/balenciaga-america`), `atelier-new-york` (`/balenciaga`), `kirna-zabete` (`/balenciaga`) | `USD` (3 verified collections) |
| 15 | `loewe` | **LOEWE** | `spain` | `affiliate_ready` | `end-clothing` (`/loewe`), `the-webster` (`/loewe`), `kirna-zabete` (`/loewe`) | `GBP`, `USD` (3 verified collections) |
| 16 | `valentino` | **Valentino** | `italy` | `affiliate_ready` | `base-blu` (`/valentino`), `the-webster` (`/valentino`), `elysewalker` (`/valentino-garavani`) | `EUR`, `USD` (3 verified collections) |
| 17 | `celine` | **CELINE** | `france` | `affiliate_ready` | `the-webster` (`/celine`) | `USD` (`verifiedSampleCount: 3`) |
| 18 | `tom-ford` | **TOM FORD** | `us` | `affiliate_ready` | `the-webster` (`/tom-ford`) | `USD` (`verifiedSampleCount: 3`) |
| 19 | `the-row` | **The Row** | `us` | `affiliate_ready` | `atelier-new-york` (`/the-row`), `sartoriale` (`/the-row`) | `USD` (2 verified collections) |
| 20 | `versace` | **Versace** | `italy` | `affiliate_ready` | `marissa-collections` (`/marissa-match-very-versace`) | `USD` (`verifiedSampleCount: 3`) |
| 21 | `dolce-gabbana` | **Dolce & Gabbana** | `italy` | `affiliate_ready` | `marissa-collections` (`/designers-dolce-gabbana`), `sartoriale` (`/dolce-gabbana`) | `USD` (2 verified collections) |
| 22 | `maison-margiela` | **Maison Margiela** | `france` | `affiliate_ready` | `base-blu` (`/mm6-x-salomon`), `end-clothing` (`/maison-margiela`), `the-webster` (`/maison-margiela`), `slam-jam` (`/maison-margiela`), `feature` (`/maison-margiela`) | `EUR`, `GBP`, `USD`, `UZS` (5 verified collections) |
| 23 | `rick-owens` | **Rick Owens** | `france` | `affiliate_ready` | `base-blu` (`/adidas-x-rick-owens`), `antonioli` (`/moncler-rick-owens`), `atelier-new-york` (`/rick-owens`) | `EUR`, `USD` (3 verified collections) |
| 24 | `thom-browne` | **Thom Browne** | `us` | `affiliate_ready` | `the-webster` (`/thom-browne`), `antonioli` (`/designer-thom-browne-woman`) | `USD`, `EUR` (2 verified collections) |
| 25 | `acne-studios` | **Acne Studios** | `nordics` | `blocked_direct_use_affiliate` | `antonioli` (`/designer-acne-studios-woman`) | `EUR` (`verifiedSampleCount: 3`) |
| 26 | `jacquemus` | **Jacquemus** | `france` | `blocked_direct_use_affiliate` | `base-blu` (`/jacquemus-man`), `end-clothing` (`/jacquemus`) | `EUR`, `GBP` (2 verified collections) |
| 27 | `comme-des-garcons` | **Comme des Garçons** | `japan` | `affiliate_ready` | `antonioli` (`/designer-comme-des-garcons`), `goodhood` (`/comme-des-garcons`), `kith` (`/comme-des-garcons-play-womens`) | `EUR`, `UZS` (3 verified collections) |
| 28 | `nike` | **Nike** | `us` | `blocked_direct_use_affiliate` | `antonioli` (`/designer-nike-man`), `union-los-angeles` (`/nike`) | `EUR`, `USD` (2 verified collections) |
| 29 | `adidas` | **adidas** | `germany` | `blocked_direct_use_affiliate` | `end-clothing` (`/adidas`), `the-webster` (`/adidas`), `antonioli` (`/designer-adidas-woman`), `slam-jam` (`/adidas`), `goodhood` (`/adidas`) | `GBP`, `USD`, `EUR`, `UZS` (5 verified collections) |
| 30 | `new-balance` | **New Balance** | `us` | `blocked_direct_use_affiliate` | `base-blu` (`/new-balance-man`), `antonioli` (`/designer-new-balance-woman`), `slam-jam` (`/new-balance`), `lapstone-and-hammer` (`/new-balance`), `kith` (`/kids-new-balance`) | `EUR`, `USD`, `UZS` (5 verified collections) |
| 31 | `lacoste` | **Lacoste** | `france` | `blocked_direct_use_affiliate` | `end-clothing` (`/lacoste`) | `GBP` (`verifiedSampleCount: 2`) |
| 32 | `calvin-klein` | **Calvin Klein** | `us` | `blocked_direct_use_affiliate` | `base-blu` (`/calvin-klein-woman`) | `EUR` (`verifiedSampleCount: 3`) |
| 33 | `carhartt-wip` | **Carhartt WIP** | `us` | `affiliate_ready` | `atelier-new-york` (`/carhartt`), `extra-butter` (`/carhartt-wip`), `concepts` (`/carhartt-wip`), `kith` (`/carhartt-wip`) | `USD`, `UZS` (4 verified collections) |
| 34 | `arcteryx` | **Arc'teryx** | `global` | `affiliate_ready` | `end-clothing` (`/arcteryx`), `extra-butter` (`/arcteryx`), `notre` (`/arcteryx`) | `GBP`, `USD`, `UZS` (3 verified collections) |
| 35 | `salomon` | **Salomon** | `france` | `affiliate_ready` | `base-blu` (`/mm6-x-salomon`), `atelier-new-york` (`/salomon`), `mohawk-general-store` (`/salomon`), `couverture-garbstore` (`/salomon`), `feature` (`/salomon`) | `EUR`, `USD`, `UZS` (5 verified collections) |
| 36 | `asics` | **ASICS** | `japan` | `affiliate_ready` | `mohawk-general-store` (`/asics`), `tres-bien` (`/asics`), `goodhood` (`/asics`) | `UZS`, `SEK` (3 verified collections) |
| 37 | `barbour` | **Barbour** | `uk` | `affiliate_ready` | `base-blu` (`/barbour`), `atelier-new-york` (`/barbour`), `sartoriale` (`/barbour`) | `EUR`, `USD` (3 verified collections) |
| 38 | `louis-vuitton` | **Louis Vuitton** | `france` | `blocked_direct_use_affiliate` | `qoo-online` (`/louis-vuitton-clothing`), `fashionphile` (`/louis-vuitton-shoes`), `anns-fabulous-finds` (`/louis-vuitton`), `labellov` (`/louis-vuitton`), `amore-vintage-japan` (`/lv-marc-jacobs-era`), `redeluxe` (`/louis-vuitton`), `hardly-ever-worn-it` (`/edit-lv-essentials`) | `JPY` (`44,820 JPY` apparel on Qoo), `USD` (`$760.00 USD` shoes on FASHIONPHILE), `EUR` (`360.00 EUR`), `UZS` (7 consignment hubs) |
| 39 | `chanel` | **Chanel** | `france` | `blocked_direct_use_affiliate` | `anns-fabulous-finds` (`/chanel`), `fashionphile` (`/chanel-belt-bags`), `madison-avenue-couture` (`/chanel-22-bags`), `boutique-patina` (`/chanel-1990s-vintage-briefcase`), `luxedh` (`/chanel-lambskin-handbags`), `amore-vintage-japan` (`/chanel-bags-under-1500`), `qoo-online` (`/chanel-cambon-line`), `hardly-ever-worn-it` (`/chanel-bags`) | `USD` (`$1,185`–`$4,750 USD`), `JPY` (`243,637`–`598,000 JPY`) (8 consignment hubs) |
| 40 | `hermes` | **Hermès** | `france` | `blocked_direct_use_affiliate` | `anns-fabulous-finds` (`/2026-hermes-preview`), `qoo-online` (`/hermes-clothing`), `fashionphile` (`/hermes-oran-sandals`), `madison-avenue-couture` (`/hermes-sandals`), `rebag` (`/hermes`), `labellov` (`/hermes-birkin`), `luxedh` (`/hermes`), `jane-finds` (`/hermes-birkin-30`) | `JPY` (`160,200 JPY` apparel on Qoo), `USD` (`$550`–`$28,000 USD`), `EUR` (`22,250 EUR`), `UZS` (8 consignment hubs) |
| 41 | `hugo-boss` | **HUGO BOSS** | `germany` | `blocked_direct_use_affiliate` | `robert-goddard` (`/mens-boss-business`, `/mens-boss-bodywear-trainers`) | `GBP` (`64.00 GBP` Boss Business; `50.70 GBP` Boss Bodywear) |

---

## 3. All 56 Open Multi-Brand Luxury, Consignment & Retail Hubs (`isMultiBrandHub: true`, `status: "live_verified"`)

All **56** hubs below are open Shopify Plus storefronts (`shopify_json`, HTTP 200 `/products.json` & `/collections.json`, HTTPS product images, Gate-F clean: **38 fixed-currency** + **18 Shopify Markets geo-localized** with `currency: null` so `sync.mjs` calls `detectShopifyCurrency()` per run). Note: `michael-jondral` was excluded from `live_verified` because HTML geo-localized to `UZS` while `/products.json` returned `EUR` (Gate F safety).

| # | Hub Slug | Hub Name | Tier | Region | Currency Mode | Verified Designer Collections | Domain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `base-blu` | Base Blu | `luxury_hub` | `italy` | `EUR` | 15 | `https://www.baseblu.com` |
| 2 | `end-clothing` | END. Clothing | `luxury_hub` | `uk` | `GBP` | 9 | `https://www.endclothing.com` |
| 3 | `antonioli` | Antonioli | `luxury_hub` | `italy` | `EUR` | 9 | `https://antonioli.eu` |
| 4 | `atelier-new-york` | Atelier New York | `luxury_hub` | `us` | `USD` | 9 | `https://ateliernewyork.com` |
| 5 | `the-webster` | The Webster | `luxury_hub` | `us` | `USD` | 8 | `https://thewebster.com` |
| 6 | `sartoriale` | Sartoriale | `menswear_tailoring` | `us` | `USD` | 7 | `https://www.sartoriale.com` |
| 7 | `kith` | Kith | `streetwear` | `us` | `null` *(geo: UZS)* | 5 | `https://kith.com` |
| 8 | `slam-jam` | Slam Jam | `streetwear` | `italy` | `EUR` | 3 | `https://slamjam.com` |
| 9 | `kirna-zabete` | Kirna Zabête | `luxury_hub` | `us` | `USD` | 3 | `https://www.kirnazabete.com` |
| 10 | `goodhood` | Goodhood | `contemporary` | `uk` | `null` *(geo: UZS)* | 3 | `https://goodhoodstore.com` |
| 11 | `marissa-collections` | Marissa Collections | `luxury_hub` | `us` | `USD` | 2 | `https://marissacollections.com` |
| 12 | `feature` | FEATURE | `streetwear` | `us` | `null` *(geo: UZS)* | 2 | `https://feature.com` |
| 13 | `luxgentleman` | LuxGentleman | `menswear_tailoring` | `italy` | `null` *(geo: UZS)* | 2 | `https://luxgentleman.com` |
| 14 | `elysewalker` | elysewalker | `luxury_hub` | `us` | `USD` | 2 | `https://elysewalker.com` |
| 15 | `boyds-philadelphia` | Boyds Philadelphia | `luxury_hub` | `us` | `USD` | 2 | `https://www.boydsphila.com` |
| 16 | `mohawk-general-store` | Mohawk General Store | `contemporary` | `us` | `null` *(geo: UZS)* | 2 | `https://www.mohawkgeneralstore.com` |
| 17 | `extra-butter` | Extra Butter | `streetwear` | `us` | `USD` | 2 | `https://extrabutterny.com` |
| 18 | `notre` | Notre | `streetwear` | `us` | `null` *(geo: UZS)* | 1 | `https://www.notre-shop.com` |
| 19 | `shop-the-finest` | Shop The Finest | `menswear_tailoring` | `us` | `USD` | 1 | `https://www.shopthefinest.com` |
| 20 | `union-los-angeles` | Union Los Angeles | `streetwear` | `us` | `USD` | 1 | `https://store.unionlosangeles.com` |
| 21 | `concepts` | Concepts | `streetwear` | `us` | `USD` | 1 | `https://cncpts.com` |
| 22 | `lapstone-and-hammer` | Lapstone & Hammer | `streetwear` | `us` | `USD` | 1 | `https://www.lapstoneandhammer.com` |
| 23 | `canoe-club` | Canoe Club | `contemporary` | `us` | `null` *(geo: UZS)* | 1 | `https://shopcanoeclub.com` |
| 24 | `tres-bien` | Très Bien | `contemporary` | `nordics` | `null` *(geo: SEK)* | 1 | `https://tres-bien.com` |
| 25 | `couverture-garbstore` | Couverture & The Garbstore | `contemporary` | `uk` | `null` *(geo: UZS)* | 1 | `https://www.couvertureandthegarbstore.com` |
| 26 | `frans-boone` | Frans Boone Store | `menswear_tailoring` | `global` | `EUR` | 0 | `https://www.fransboonestore.com` |
| 27 | `bodega` | Bodega | `streetwear` | `us` | `null` *(geo: UZS)* | 0 | `https://bdgastore.com` |
| 28 | `trunk-clothiers` | Trunk Clothiers | `menswear_tailoring` | `uk` | `GBP` | 0 | `https://www.trunkclothiers.com` |
| 29 | `no-man-walks-alone` | No Man Walks Alone | `menswear_tailoring` | `us` | `null` *(geo: UZS)* | 0 | `https://nomanwalksalone.com` |
| 30 | `hampden-clothing` | Hampden Clothing | `luxury_hub` | `us` | `USD` | 0 | `https://hampdenclothing.com` |
| 31 | `assembly-new-york` | Assembly New York | `contemporary` | `us` | `null` *(geo: UZS)* | 0 | `https://www.assemblynewyork.com` |
| 32 | `sneaker-politics` | Sneaker Politics | `streetwear` | `us` | `USD` | 0 | `https://sneakerpolitics.com` |
| 33 | `neighbour` | Neighbour | `contemporary` | `global` | `CAD` | 0 | `https://www.shopneighbour.com` |
| 34 | `division-road` | Division Road | `menswear_tailoring` | `us` | `USD` | 0 | `https://divisionroadinc.com` |
| 35 | `blue-owl` | Blue Owl Workshop | `contemporary` | `us` | `USD` | 0 | `https://www.blueowl.us` |
| 36 | `standard-and-strange` | Standard & Strange | `contemporary` | `us` | `USD` | 0 | `https://standardandstrange.com` |
| 37 | `clutch-cafe` | Clutch Cafe | `contemporary` | `uk` | `null` *(geo: UZS)* | 0 | `https://clutch-cafe.com` |
| 38 | `berg-and-berg` | Berg & Berg | `menswear_tailoring` | `nordics` | `EUR` | 0 | `https://bergbergstore.com` |
| 39 | `shibumi-firenze` | Shibumi Firenze | `menswear_tailoring` | `italy` | `null` *(geo: UZS)* | 0 | `https://shibumi-firenze.com` |
| 40 | `roden-gray` | Roden Gray | `contemporary` | `global` | `CAD` | 0 | `https://rodengray.com` |
| 41 | `stuarts-london` | Stuarts London | `contemporary` | `uk` | `null` *(geo: UZS)* | 0 | `https://www.stuartslondon.com` |
| 42 | `dover-street-market` | Dover Street Market | `luxury_hub` | `uk` | `GBP` | 0 | `https://shop.doverstreetmarket.com` |
| 43 | `madison-avenue-couture` | Madison Avenue Couture | `ultra_luxury` | `us` | `USD` | 2 | `https://madisonavenuecouture.com` |
| 44 | `boutique-patina` | Boutique Patina | `luxury_hub` | `us` | `USD` | 1 | `https://boutiquepatina.com` |
| 45 | `redeluxe` | ReDeluxe | `luxury_hub` | `us` | `null` *(geo: UZS)* | 1 | `https://www.redeluxe.com` |
| 46 | `anns-fabulous-finds` | Ann's Fabulous Finds | `luxury_hub` | `us` | `USD` | 3 | `https://www.annsfabulousfinds.com` |
| 47 | `luxedh` | LuxeDH | `luxury_hub` | `us` | `USD` | 2 | `https://www.luxedh.com` |
| 48 | `sellier-knightsbridge` | Sellier Knightsbridge | `luxury_hub` | `uk` | `GBP` | 0 | `https://www.sellierknightsbridge.com` |
| 49 | `labellov` | Labellov | `luxury_hub` | `global` | `EUR` | 2 | `https://labellov.com` |
| 50 | `amore-vintage-japan` | AMORE Vintage Tokyo | `luxury_hub` | `japan` | `JPY` | 2 | `https://amorevintagejapan.com` |
| 51 | `qoo-online` | VINTAGE QOO TOKYO | `luxury_hub` | `japan` | `JPY` | 3 | `https://qoo-online.com` |
| 52 | `jane-finds` | JaneFinds | `ultra_luxury` | `us` | `null` *(geo: UZS)* | 1 | `https://janefinds.com` |
| 53 | `hardly-ever-worn-it` | Hardly Ever Worn It | `luxury_hub` | `uk` | `null` *(geo: USD)* | 2 | `https://hardlyeverwornit.com` |
| 54 | `fashionphile` | FASHIONPHILE | `luxury_hub` | `us` | `USD` | 3 | `https://www.fashionphile.com` |
| 55 | `rebag` | Rebag | `luxury_hub` | `us` | `USD` | 1 | `https://shop.rebag.com` |
| 56 | `robert-goddard` | Robert Goddard | `contemporary` | `uk` | `GBP` | 1 | `https://www.robertgoddard.co.uk` |

---

## 4. 3-Tier Coverage for Walled-Garden & Closed Ultra-Luxury Brands

Per `AGENTS.md` and `docs/STYLIST6_NORTH_STAR.md`, AIWardrobe **never bypasses** WAFs, CAPTCHAs, or HTTP `403`/`429` blocks and **never fabricates** availability. For the 10 high-priority walled-garden / closed brands (`Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS, Louis Vuitton, Chanel, Hermès`), see [`TEN_BRAND_ACTIVATION_CHECKLIST.md`](./TEN_BRAND_ACTIVATION_CHECKLIST.md) for the complete Tier A / Tier B / Tier C matrix:

- **Tier A (`live_zero_auth`):** **Louis Vuitton** (7 open consignment hubs), **Chanel** (8 open consignment hubs), **Hermès** (8 open consignment hubs), and **HUGO BOSS** (`robert-goddard`) pull live today with zero registration.
- **Tier B (`local_repo` & `--import-file`):** **Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS** each have verified `localCatalogFiles` in `brands.registry.json` (`data/shop_catalog_boss.json` has 120 staged `is_active: false` rows activated cleanly by `connectors/local.mjs`), plus `--import-file` supports saved JSON/CSV/TSV/XML exports.
- **Tier C (`--hub-preset`):** 8 ready-to-activate free affiliate presets (`zalando`, `lamoda`, `asos`, `nordstrom`, `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal`). Running `--pull-brands` with `--strict-zero-auth` disables Tier B fallback and reports `status: "no_zero_auth_source"` (with `localFallbackFiles` and Tier C commands) when no open live feed exists.

---

## 5. Direct Standalone `live_verified` Brands (`42` Brands: `39` `shopify_json` + `3` `jsonld_sitemap`)

Combined with the **56 open multi-brand hubs**, AIWardrobe has **98 `live_verified` zero-auth storefronts** (`95` `shopify_json` + `3` `jsonld_sitemap`) out of `262` registry entries (`240` probed).

### A. 32 Fixed-Currency Direct Brands (`29` `shopify_json` + `3` `jsonld_sitemap`)

| # | Slug | Brand | Tier | Region | Channel | Currency | Gender | Domain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `aime-leon-dore` | Aimé Leon Dore | `streetwear` | `us` | `shopify_json` | `USD` | `menswear` | `https://www.aimeleondore.com` |
| 2 | `stussy` | Stüssy | `streetwear` | `us` | `shopify_json` | `USD` | `unisex` | `https://www.stussy.com` |
| 3 | `represent` | Represent | `streetwear` | `uk` | `shopify_json` | `USD` | `menswear` | `https://representclo.com` |
| 4 | `oh-polly` | Oh Polly | `contemporary` | `uk` | `shopify_json` | `GBP` | `womenswear` | `https://www.ohpolly.com` |
| 5 | `princess-polly` | Princess Polly | `contemporary` | `us` | `shopify_json` | `USD` | `womenswear` | `https://us.princesspolly.com` |
| 6 | `reigning-champ` | Reigning Champ | `athleisure` | `global` | `shopify_json` | `USD` | `menswear` | `https://reigningchamp.com` |
| 7 | `outdoor-voices` | Outdoor Voices | `athleisure` | `us` | `shopify_json` | `USD` | `unisex` | `https://www.outdoorvoices.com` |
| 8 | `taylor-stitch` | Taylor Stitch | `contemporary` | `us` | `shopify_json` | `USD` | `menswear` | `https://www.taylorstitch.com` |
| 9 | `aurelien` | Aurélien | `menswear_tailoring` | `global` | `shopify_json` | `EUR` | `menswear` | `https://aurelien-online.com` |
| 10 | `rains` | RAINS | `contemporary` | `nordics` | `shopify_json` | `EUR` | `unisex` | `https://rains.com` |
| 11 | `faherty` | Faherty Brand | `contemporary` | `us` | `shopify_json` | `USD` | `unisex` | `https://fahertybrand.com` |
| 12 | `sunspel` | Sunspel | `contemporary` | `uk` | `shopify_json` | `GBP` | `unisex` | `https://www.sunspel.com` |
| 13 | `drakes` | Drake's | `menswear_tailoring` | `uk` | `shopify_json` | `USD` | `menswear` | `https://us.drakes.com` |
| 14 | `marine-layer` | Marine Layer | `contemporary` | `us` | `shopify_json` | `USD` | `unisex` | `https://www.marinelayer.com` |
| 15 | `untuckit` | UNTUCKit | `contemporary` | `us` | `shopify_json` | `USD` | `menswear` | `https://www.untuckit.com` |
| 16 | `bonobos` | Bonobos | `menswear_tailoring` | `us` | `shopify_json` | `USD` | `menswear` | `https://bonobos.com` |
| 17 | `kotn` | Kotn | `contemporary` | `global` | `shopify_json` | `CAD` | `unisex` | `https://kotn.com` |
| 18 | `roark` | Roark | `contemporary` | `us` | `shopify_json` | `USD` | `menswear` | `https://roark.com` |
| 19 | `tentree` | tentree | `contemporary` | `global` | `shopify_json` | `USD` | `unisex` | `https://www.tentree.com` |
| 20 | `allbirds` | Allbirds | `footwear` | `us` | `shopify_json` | `USD` | `unisex` | `https://www.allbirds.com` |
| 21 | `greats` | GREATS | `footwear` | `us` | `shopify_json` | `USD` | `unisex` | `https://www.greats.com` |
| 22 | `beckett-simonon` | Beckett Simonon | `footwear` | `us` | `shopify_json` | `USD` | `menswear` | `https://www.beckettsimonon.com` |
| 23 | `velasca` | Velasca | `footwear` | `italy` | `shopify_json` | `USD` | `menswear` | `https://www.velasca.com` |
| 24 | `taft` | TAFT | `footwear` | `us` | `shopify_json` | `USD` | `menswear` | `https://taftclothing.com` |
| 25 | `meermin` | Meermin | `footwear` | `spain` | `shopify_json` | `USD` | `menswear` | `https://meermin.com` |
| 26 | `nisolo` | Nisolo | `footwear` | `us` | `shopify_json` | `USD` | `unisex` | `https://nisolo.com` |
| 27 | `ami-paris` | AMI Paris | `contemporary` | `france` | `shopify_json` | `EUR` | `unisex` | `https://www.amiparis.com` |
| 28 | `apc` | A.P.C. | `contemporary` | `france` | `shopify_json` | `USD` | `unisex` | `https://www.apc-us.com` |
| 29 | `crockett-and-jones` | Crockett & Jones | `footwear` | `uk` | `shopify_json` | `GBP` | `menswear` | `https://www.crockettandjones.com` |
| 30 | `burberry` | Burberry | `luxury_hub` | `uk` | `jsonld_sitemap` | `USD` | `unisex` | `https://us.burberry.com` |
| 31 | `sandro` | Sandro | `contemporary` | `france` | `jsonld_sitemap` | `USD` | `unisex` | `https://us.sandro-paris.com` |
| 32 | `maje` | Maje | `contemporary` | `france` | `jsonld_sitemap` | `USD` | `womenswear` | `https://us.maje.com` |

### B. 10 Geo-Localized Direct Standalone Brands (`shopify_json`, `currency: null` → live `detectShopifyCurrency()`)

| # | Slug | Brand | Tier | Region | Observed Probe Currency | Gender | Domain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | `noah-ny` | Noah NY | `streetwear` | `us` | `UZS` *(geo-localized)* | `menswear` | `https://noahny.com` |
| 34 | `corridor-nyc` | Corridor | `contemporary` | `us` | `UZS` *(geo-localized)* | `menswear` | `https://corridornyc.com` |
| 35 | `wax-london` | Wax London | `contemporary` | `uk` | `UZS` *(geo-localized)* | `menswear` | `https://waxlondon.com` |
| 36 | `percival` | Percival | `contemporary` | `uk` | `UZS` *(geo-localized)* | `menswear` | `https://www.percivalclo.com` |
| 37 | `mack-weldon` | Mack Weldon | `contemporary` | `us` | `UZS` *(geo-localized)* | `menswear` | `https://mackweldon.com` |
| 38 | `everlane` | Everlane | `contemporary` | `us` | `UZS` *(geo-localized)* | `unisex` | `https://www.everlane.com` |
| 39 | `thursday-boots` | Thursday Boot Co. | `footwear` | `us` | `UZS` *(geo-localized)* | `unisex` | `https://thursdayboots.com` |
| 40 | `koio` | KOIO | `footwear` | `us` | `UZS` *(geo-localized)* | `unisex` | `https://www.koio.co` |
| 41 | `oliver-cabell` | Oliver Cabell | `footwear` | `us` | `UZS` *(geo-localized)* | `unisex` | `https://olivercabell.com` |
| 42 | `officine-generale` | Officine Générale | `contemporary` | `france` | `UZS` *(geo-localized)* | `unisex` | `https://www.officinegenerale.com` |

---

## 6. CLI Flags, NPM Scripts & Automated GitHub Actions Workflow

### NPM Scripts (`package.json`)

```bash
npm run shop:hub:zero-auth   # node scripts/catalog-hub/sync.mjs --zero-auth --max-per-brand 25 --dry-run
npm run shop:hub:local       # node scripts/catalog-hub/sync.mjs --channel local_repo --max-per-brand 50 --dry-run
npm run shop:hub:ten-brands  # 3-Tier pull for Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, HUGO BOSS, Louis Vuitton, Chanel, Hermès
npm run shop:hub:probe       # node scripts/catalog-hub/probe.mjs
npm run shop:hub:dry         # node scripts/catalog-hub/sync.mjs --channel shopify_json --max-per-brand 50 --dry-run
npm run shop:hub:sync        # node scripts/catalog-hub/sync.mjs (defaults to --dry-run unless --apply)
npm run shop:hub:test        # node --test scripts/catalog-hub/__tests__/*.test.mjs
```

### Exact `sync.mjs` CLI Flags Reference

- `--registry <path>` (default: `data/catalog_hub/brands.registry.json`)
- `--zero-auth` — zero-registration mode: syncs direct `live_verified` storefronts and open multi-brand hubs (`isMultiBrandHub: true`) with zero affiliate credentials
- `--strict-zero-auth` — Tier A only: disables Tier B `local_repo` fallback during `--pull-brands` (honestly records `status: "no_zero_auth_source"`)
- `--pull-brands <Brand1,Brand2,...>` — 3-Tier resolver: Tier A (`live_verified` direct or `openZeroAuthHubs` with brand aliases) → Tier B (`localCatalogFiles`) → Tier C (`tier_c_affiliate_or_import_required` with `--hub-preset` / `--import-file` guidance)
- `--collection <handle1,handle2>` — paginate `/collections/<handle>/products.json` on Shopify hubs instead of generic `/products.json`
- `--brand-filter <Brand1,Brand2,...>` — NFKD diacritic-folded, case-insensitive filter on `brand`/`vendor` across Shopify hubs, JSON-LD, local files, and affiliate feeds (increments `skips.brand_filtered`)
- `--find-brand <query>` — inspects `data/catalog_hub/brands.registry.json` and prints structured `tierA`, `tierB`, and `tierC` coverage + copy-paste commands
- `--import-file <path>` — Tier B local/browser-capture JSON/CSV/TSV/XML import (with `--brand`, `--currency`, `--source`, `--include-inactive`)
- `--include-inactive` — include `is_active: false` rows when importing a standalone file via `--import-file` (`loadLocalRepoBrandCatalog` auto-activates all-inactive staged files like `data/shop_catalog_boss.json`)
- `--hub-preset <slug>` — Tier C preset runner (`zalando`, `lamoda`, `asos`, `nordstrom`, `farfetch-pre-owned`, `fashionphile`, `vestiaire-collective`, `the-realreal`)
- `--brand <slug[,slug2]>` / `--channel <channel>` (supports `shopify_json`, `jsonld_sitemap`, `local_repo`, `affiliate_impact`, `affiliate_cj`) / `--tier <tier>` — filter registry entries
- `--network <awin|rakuten|impact|cj|partnerize|google_xml|admitad>` + `--feed-file <path>` / `--feed-url <url>` / `--source <label>` / `--currency <ISO>` — optional affiliate feed ingestion (supports `.gz`)
- `--max-per-brand <n>` (default: `250`) / `--out-dir <dir>` (writes `<slug>.json` + `sync_report.json`)
- `--dry-run` (default) / `--apply` (batch upserts of 100 on `id` into `public.shop_catalog`) / `--deactivate-stale` (only active with `--apply` and `rows.length >= MIN_SAFETY_FLOOR` = `5`)

### Automated Daily GitHub Actions Sync ([`.github/workflows/catalog-hub-sync.yml`](../../.github/workflows/catalog-hub-sync.yml))

- **Default Zero-Registration Mode:** Runs daily (`cron: '23 3 * * *'`) and via `workflow_dispatch` (`channel: auto`) using `--zero-auth` by default — **no affiliate secrets required**.
- **Manual `workflow_dispatch` Inputs:** `pull_brands` (3-tier resolution), `channel` (`auto`, `shopify_json`, `jsonld_sitemap`, `local_repo`, `affiliate_impact`, `affiliate_cj`), `brand`, `brand_filter`, `hub_preset` (any of the 8 Tier C presets), `max_per_brand`, and `dry_run`. Also honors repository variables `vars.PULL_BRANDS`, `vars.BRAND_FILTER`, and `vars.HUB_PRESET`.
- **Supabase Safety:** Uses `--apply` only when `SUPABASE_URL` + `SUPABASE_SERVICE_KEY` are configured and `dry_run != true`; otherwise falls back cleanly to `--dry-run`.
- **Optional Affiliate Backup:** Loops over `AWIN_FEED_URLS`, `RAKUTEN_FEED_URLS`, `PARTNERIZE_FEED_URLS`, `ADMITAD_FEED_URLS`, `IMPACT_ACCOUNT_SID`+`IMPACT_AUTH_TOKEN`[+`IMPACT_CATALOG_ID`], and `CJ_API_TOKEN`+`CJ_PUBLISHER_ID` only if set, skipping unset secrets with exit code 0.
- **Artifact Hygiene:** Uploads only `sync-output/**/sync_report.json` (`catalog-hub-sync-report`); never commits raw catalog dumps or secrets.

---

## 7. Optional Backup: 17 Affiliate Mega-Hubs & Publisher Onboarding ($0 Upfront)

If you ever decide later to add **Massimo Dutti, Zara, COS, Mango, UNIQLO, H&M, or HUGO BOSS** live feeds via free affiliate publisher accounts (still **$0/month** upfront, commission-only):

- **How Farfetch, Alta Daily, Lyst & ModeSens scale to 3,000+ brands:** Free publisher accounts on **Awin** (`AWIN_FEED_URLS`), **Rakuten Advertising** (`RAKUTEN_FEED_URLS`), **Impact** (`IMPACT_ACCOUNT_SID`/`IMPACT_AUTH_TOKEN`), **CJ Affiliate** (`CJ_API_TOKEN`/`CJ_PUBLISHER_ID`), **Partnerize** (`PARTNERIZE_FEED_URLS`), and **Admitad** (`ADMITAD_FEED_URLS`, best for CIS/`UZS`/`RUB` via Lamoda) expose 150–2,000+ brands per mega-retailer feed (`Zalando ~2,000`, `Farfetch ~1,300`, `YOOX ~1,200`, `Nordstrom ~1,000`, `Harrods ~1,000`, `Selfridges ~1,000`, `Lamoda ~1,000`, `ASOS ~850`, `NET-A-PORTER ~800`, `MR PORTER ~600`, `Saks Fifth Avenue ~600`, `LUISAVIAROMA ~600`, `SSENSE ~500`, `Bloomingdale's ~500`, `END. Clothing ~400` [already live via Shopify], `Mytheresa ~250`, `Huckberry ~150`).
- **Exact `.env` / GitHub Secrets:**

```bash
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-service-role-key
# Optional affiliate secrets (leave blank in zero-registration mode):
AWIN_FEED_URLS=
RAKUTEN_FEED_URLS=
PARTNERIZE_FEED_URLS=
ADMITAD_FEED_URLS=
IMPACT_ACCOUNT_SID=
IMPACT_AUTH_TOKEN=
IMPACT_CATALOG_ID=
CJ_API_TOKEN=
CJ_PUBLISHER_ID=
```

---

## 8. Cost Breakdown ($0/Month vs. Paid Apify Scrapers) & Adding New Brands

| Component | Legacy Paid Scraper Approach (`sync-zara-men.js`, `sync-massimo-dutti.js`) | Zero-Budget Catalog Hub (`scripts/catalog-hub/`) |
| --- | --- | --- |
| **Brand Discovery & Collection Fetch** | Paid Apify actors (`shahidirfan~zara-product-scraper`, `datasaurus~massimodutti`) + residential proxies (`APIFY_API_TOKEN`) | **$0/month** — Native Node 20 `fetch` across 98 live zero-auth brands/hubs (56 multi-brand hubs + 41 iconic designer collections + 42 direct storefronts) + 7 `local_repo` brands |
| **Scheduled Daily Sync Compute** | GitHub Actions + paid Apify run credits | **$0/month** — GitHub Actions (`ubuntu-latest`, Node 20, `cron: '23 3 * * *'`) |
| **Catalog Storage (`public.shop_catalog`)** | Existing Supabase project | **$0 incremental** — Idempotent upsert on `id` in batches of 100 |

### Add a New Brand or Open Hub in 5 Lines

```bash
node scripts/catalog-hub/probe.mjs --domain exampleboutique.com
```
Add a compact entry in `data/catalog_hub/brands.registry.json`:
```json
{
  "slug": "example-boutique", "name": "Example Boutique", "tier": "luxury_hub", "region": "italy",
  "isMultiBrandHub": true, "channel": "shopify_json", "status": "live_verified",
  "baseUrl": "https://exampleboutique.com", "currency": "EUR", "defaultGender": "unisex",
  "verifiedDesignerCollections": { "loro-piana": "loro-piana-man" }
}
```
Verify immediately:
```bash
node scripts/catalog-hub/sync.mjs --brand example-boutique --collection loro-piana-man --max-per-brand 10 --dry-run
```

---

## 9. AIWardrobe Compliance & Hard Gates

Every connector and sync script in `scripts/catalog-hub/` strictly enforces `AGENTS.md` and `docs/STYLIST6_NORTH_STAR.md`:

- **Gate F — Currency Honesty (Zero Guessing):** `normalizer.mjs` requires a valid 3-letter ISO 4217 code observed directly in the feed row, verified storefront metadata (`Shopify.currency.active` / JSON-LD `priceCurrency`), or explicit `--currency`. It **never** defaults missing currencies to `USD`; rows without a trustworthy currency increment `skips.currency_unknown` and are dropped. Cross-currency mismatches (`michael-jondral`, `fear-of-god`, `alo-yoga`) are excluded from `live_verified`.
- **Honest Offer Availability (`Check at store`):** Ingestion never fabricates `live_in_stock`, size-specific stock, or Uzbekistan landed delivery/checkout claims. Without real size-specific merchant inventory evidence, the UI and stylist surface `Check at store`.
- **Merchant Image-Hosting & AI-Inference Rights Separation (`catalog_photo_cache_v1`):** `shop_catalog.image_url` stores only the merchant's original HTTPS URL (repaired solely for broken query syntax via `scripts/lib/catalogImageUrl.js`). Public CDN HTTP 200 reachability does **not** grant first-party re-hosting or external AI-inference rights. Populating `public.catalog_photo_cache_v1` requires explicit documented `rights_basis`, `hostingPermission`, and `externalAiInferencePermission` through `scripts/stylist6/ingest_licensed_product_photos.mjs` (see [`docs/STYLIST6_LICENSED_IMAGE_CACHE.md`](../STYLIST6_LICENSED_IMAGE_CACHE.md)).
- **Polite Bot Rules & Non-Bypass:** All HTTP requests send `AIWardrobeCatalogBot/1.0 (+https://aiwardrobe.app)`, enforce `>= 1200ms` per-host Shopify delay (`15s` timeout), obey `/robots.txt` `Allow`/`Disallow` rules on JSON-LD sitemap crawls, allow at most ONE polite backoff on HTTP `429` only when `Retry-After <= 5s`, and halt immediately on HTTP `403`, repeat `429`, Cloudflare/Akamai/DataDome/PerimeterX, or CAPTCHAs without any bypass.
- **Non-Apparel Filtering & Stale Cleanup Floor:** Gift cards, fragrances, candles, shoe polish/trees, towels, mugs, phone cases, and books/magazines are filtered (`skips.non_apparel`). Rows require positive finite price (`> 0`) and valid HTTPS `image_url` + `source_url`. `--deactivate-stale` runs only with `--apply` when `rows.length >= MIN_SAFETY_FLOOR` (`5`).
- **Stylist 5 & Production Isolation:** Catalog Hub syncs only into `public.shop_catalog`. Production Stylist 5 (`generate-outfits`), JWT/HMAC/RLS boundaries, at-most-once quota accounting, and Stylist 6 human blind-evaluation release gates remain completely untouched.
