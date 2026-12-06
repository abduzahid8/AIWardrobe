import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createClient } from '@supabase/supabase-js';
import {
  deduplicateRows,
  matchesBrandFilter,
  normalizeBrandToken,
  parseBrandFilterList,
} from './normalizer.mjs';
import { fetchShopifyBrand } from './connectors/shopify.mjs';
import { fetchJsonLdBrand } from './connectors/jsonld.mjs';
import {
  AFFILIATE_HUB_PRESETS,
  fetchAffiliateFeedUrl,
  fetchCjCatalog,
  fetchImpactCatalog,
  getAffiliateHubPreset,
  listAffiliateHubPresets,
  parseAffiliateFeed,
} from './connectors/affiliate.mjs';
import {
  loadLocalRepoBrandCatalog,
  parseLocalCatalogFile,
} from './connectors/local.mjs';

export const MIN_SAFETY_FLOOR = 5;
const UPSERT_BATCH_SIZE = 100;

export function parseCliArgs(argv = []) {
  const args = {
    registry: 'data/catalog_hub/brands.registry.json',
    brands: [],
    brandFilter: [],
    collections: [],
    pullBrands: [],
    zeroAuth: false,
    strictZeroAuth: false,
    includeInactive: false,
    importFile: '',
    hubPreset: '',
    findBrand: '',
    channel: '',
    tier: '',
    network: '',
    feedFile: '',
    feedUrl: '',
    source: '',
    currency: null,
    maxPerBrand: 250,
    outDir: '',
    dryRun: true,
    apply: false,
    deactivateStale: false,
  };

  let explicitDryRun = false;

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--registry' && argv[i + 1]) {
      args.registry = argv[++i];
    } else if (token === '--brand' && argv[i + 1]) {
      args.brands.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--brand-filter' && argv[i + 1]) {
      args.brandFilter.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--collection' && argv[i + 1]) {
      args.collections.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--pull-brands' && argv[i + 1]) {
      args.pullBrands.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--zero-auth') {
      args.zeroAuth = true;
    } else if (token === '--strict-zero-auth') {
      args.strictZeroAuth = true;
    } else if (token === '--include-inactive') {
      args.includeInactive = true;
    } else if (token === '--import-file' && argv[i + 1]) {
      args.importFile = argv[++i];
    } else if (token === '--hub-preset' && argv[i + 1]) {
      args.hubPreset = argv[++i].trim().toLowerCase();
    } else if (token === '--find-brand' && argv[i + 1]) {
      args.findBrand = argv[++i].trim();
    } else if (token === '--channel' && argv[i + 1]) {
      args.channel = argv[++i].trim();
    } else if (token === '--tier' && argv[i + 1]) {
      args.tier = argv[++i].trim();
    } else if (token === '--network' && argv[i + 1]) {
      args.network = argv[++i].trim().toLowerCase();
    } else if (token === '--feed-file' && argv[i + 1]) {
      args.feedFile = argv[++i];
    } else if (token === '--feed-url' && argv[i + 1]) {
      args.feedUrl = argv[++i];
    } else if (token === '--source' && argv[i + 1]) {
      args.source = argv[++i].trim();
    } else if (token === '--currency' && argv[i + 1]) {
      args.currency = argv[++i].trim().toUpperCase();
    } else if (token === '--max-per-brand' && argv[i + 1]) {
      args.maxPerBrand = Math.max(1, Number.parseInt(argv[++i], 10) || 250);
    } else if (token === '--out-dir' && argv[i + 1]) {
      args.outDir = argv[++i];
    } else if (token === '--dry-run') {
      explicitDryRun = true;
      args.dryRun = true;
    } else if (token === '--apply') {
      args.apply = true;
    } else if (token === '--deactivate-stale') {
      args.deactivateStale = true;
    }
  }

  // Safe default: dryRun is true unless --apply is passed (and explicit --dry-run overrides --apply)
  args.dryRun = explicitDryRun ? true : !args.apply;
  return args;
}

/**
 * Upserts rows into `public.shop_catalog` in batches of 100 on `id`.
 */
export async function upsertCatalogBatches(client, rows, batchSize = UPSERT_BATCH_SIZE) {
  if (!client) throw new Error('Supabase client is required for upsert.');
  let upserted = 0;
  for (let i = 0; i < rows.length; i += batchSize) {
    const batch = rows.slice(i, i + batchSize);
    const { error } = await client.from('shop_catalog').upsert(batch, { onConflict: 'id' });
    if (error) {
      throw new Error(`Supabase upsert failed on batch ${Math.floor(i / batchSize) + 1}: ${error.message}`);
    }
    upserted += batch.length;
  }
  return upserted;
}

/**
 * Deactivates stale rows for a single `source` only when `--apply` is active
 * and `rowCount >= MIN_SAFETY_FLOOR`.
 */
export async function deactivateStaleForSource(
  client,
  source,
  rowCount,
  syncStartedAt,
  minSafetyFloor = MIN_SAFETY_FLOOR
) {
  if (!client || !source || rowCount < minSafetyFloor) {
    return { deactivated: 0, skipped: true, reason: rowCount < minSafetyFloor ? 'below_safety_floor' : 'no_client' };
  }
  const now = new Date().toISOString();
  const { data, error } = await client
    .from('shop_catalog')
    .update({ is_active: false, updated_at: now })
    .eq('source', source)
    .eq('is_active', true)
    .lt('last_seen_at', syncStartedAt)
    .select('id');

  if (error) {
    throw new Error(`Failed deactivating stale rows for ${source}: ${error.message}`);
  }
  return { deactivated: data?.length ?? 0, skipped: false };
}

function writeOutJson(outDir, filename, payload) {
  if (!outDir) return;
  const absDir = path.resolve(process.cwd(), outDir);
  fs.mkdirSync(absDir, { recursive: true });
  fs.writeFileSync(path.join(absDir, filename), `${JSON.stringify(payload, null, 2)}\n`);
}

function createSupabaseClientIfNeeded(opts) {
  if (opts.dryRun) return null;
  if (opts.supabaseClient) return opts.supabaseClient;
  const url = process.env.SUPABASE_URL || process.env.EXPO_PUBLIC_SUPABASE_URL;
  const key = process.env.SUPABASE_SERVICE_KEY;
  if (!url || !key) {
    throw new Error('SUPABASE_URL and SUPABASE_SERVICE_KEY are required when running with --apply.');
  }
  return createClient(url, key);
}

function filterRegistryBrands(brands, opts) {
  return brands.filter((b) => {
    if (!b || !b.slug) return false;
    if (opts.brands.length > 0 && !opts.brands.includes(b.slug)) return false;
    if (opts.channel === 'local_repo') {
      if (!Array.isArray(b.localCatalogFiles) || b.localCatalogFiles.length === 0) return false;
    } else if (opts.channel && b.channel !== opts.channel) {
      return false;
    }
    if (opts.tier && b.tier !== opts.tier) return false;
    if (opts.network) {
      const netMatch =
        b.channel === `affiliate_${opts.network}` ||
        (Array.isArray(b.affiliateNetworks) &&
          b.affiliateNetworks.some((n) => String(n.network || '').toLowerCase() === opts.network));
      if (!netMatch) return false;
    }
    // Without explicit --brand or --channel, run active zero-auth storefront connectors
    if (!opts.channel && opts.brands.length === 0 && !opts.network) {
      if (b.status === 'blocked_direct_use_affiliate') return false;
      if (b.channel !== 'shopify_json' && b.channel !== 'jsonld_sitemap') return false;
    }
    return true;
  });
}

async function runDirectFeedSync(opts, syncStartedAt) {
  const source = opts.source || `affiliate_${opts.network || 'feed'}`;
  const slug = source.replace(/[^a-z0-9_-]+/gi, '_');
  let feedResult;

  if (opts.feedFile) {
    const abs = path.resolve(process.cwd(), opts.feedFile);
    if (!fs.existsSync(abs)) {
      throw new Error(`Feed file not found: ${abs}`);
    }
    const content = fs.readFileSync(abs);
    const parsed = parseAffiliateFeed({
      format: opts.network || 'auto',
      content,
      url: abs,
      source,
      declaredCurrency: opts.currency,
      brandFilter: opts.brandFilter,
      maxItems: opts.maxPerBrand,
      now: syncStartedAt,
    });
    feedResult = { status: 'ok', ...parsed };
  } else if (opts.feedUrl) {
    const fetched = await fetchAffiliateFeedUrl(opts.feedUrl, opts.fetchOptions);
    if (fetched.status !== 'ok') {
      feedResult = {
        status: fetched.status,
        httpStatus: fetched.httpStatus,
        rows: [],
        skips: {},
        error: fetched.error,
      };
    } else {
      const parsed = parseAffiliateFeed({
        format: opts.network || 'auto',
        content: fetched.content,
        url: opts.feedUrl,
        source,
        declaredCurrency: opts.currency,
        brandFilter: opts.brandFilter,
        maxItems: opts.maxPerBrand,
        now: syncStartedAt,
      });
      feedResult = { status: 'ok', httpStatus: fetched.httpStatus, ...parsed };
    }
  } else if (opts.network === 'impact') {
    feedResult = await fetchImpactCatalog(
      { source, declaredCurrency: opts.currency, brandFilter: opts.brandFilter, maxItems: opts.maxPerBrand },
      opts.fetchOptions
    );
  } else if (opts.network === 'cj') {
    feedResult = await fetchCjCatalog(
      { source, declaredCurrency: opts.currency, brandFilter: opts.brandFilter, maxItems: opts.maxPerBrand },
      opts.fetchOptions
    );
  } else {
    throw new Error('Provide --feed-file, --feed-url, or --network impact|cj.');
  }

  return [
    {
      slug,
      name: source,
      channel: opts.network ? `affiliate_${opts.network}` : 'affiliate_feed',
      source,
      status: feedResult.status,
      httpStatus: feedResult.httpStatus || null,
      rows: feedResult.rows || [],
      skips: feedResult.skips || {},
      error: feedResult.error || null,
    },
  ];
}

const BUILTIN_BRAND_ALIASES = {
  'hugo-boss': ['HUGO BOSS', 'BOSS', 'Boss Business', 'Boss Bodywear', 'HUGO'],
  hm: ['H&M', 'HM'],
  hermes: ['Hermes', 'Hermès'],
  'ralph-lauren': ['Ralph Lauren', 'Polo Ralph Lauren', 'RRL'],
  zegna: ['ZEGNA', 'Ermenegildo Zegna'],
  'saint-laurent': ['Saint Laurent', 'Yves Saint Laurent', 'YSL'],
};

function getBrandFilterAliases(brand, fallbackName = '') {
  const names = [];
  if (brand?.name) names.push(brand.name);
  if (fallbackName) names.push(fallbackName);
  if (Array.isArray(brand?.brandAliases)) {
    names.push(...brand.brandAliases);
  }
  const slugKey = String(brand?.slug || '').toLowerCase();
  if (BUILTIN_BRAND_ALIASES[slugKey]) {
    names.push(...BUILTIN_BRAND_ALIASES[slugKey]);
  }
  return [...new Set(names.map((s) => String(s || '').trim()).filter(Boolean))];
}

function getRegistryBrands(registry) {
  return Array.isArray(registry)
    ? registry
    : Array.isArray(registry?.brands)
      ? registry.brands
      : [];
}

function findMatchingRegistryBrands(brands, query) {
  const normQuery = normalizeBrandToken(query);
  if (!normQuery) return [];
  const exactMatches = [];
  const partialMatches = [];
  const rawLower = String(query || '').trim().toLowerCase();

  for (const b of brands) {
    if (!b) continue;
    const normName = normalizeBrandToken(b.name);
    const normSlug = normalizeBrandToken(String(b.slug || '').replace(/-/g, ' '));
    const slugExact = String(b.slug || '').toLowerCase() === rawLower;

    if (slugExact || normName === normQuery || normSlug === normQuery) {
      exactMatches.push(b);
    } else if (normName.includes(normQuery) || normSlug.includes(normQuery)) {
      partialMatches.push(b);
    }
  }
  return exactMatches.length > 0 ? exactMatches : partialMatches;
}

function findOpenZeroAuthHubsForBrand(brand, brands, bySlug, fallbackQuery = '') {
  const results = [];
  const seen = new Set();
  const brandSlug = brand?.slug || '';
  const brandDisplayName = brand?.name || fallbackQuery || brandSlug;
  const normBrand = normalizeBrandToken(brandDisplayName);
  const normSlug = normalizeBrandToken(brandSlug.replace(/-/g, ' '));

  const addHubEntry = (hub, collectionHandle, extra = {}) => {
    if (!hub || hub.status !== 'live_verified') return;
    if (hub.channel !== 'shopify_json' && hub.channel !== 'jsonld_sitemap') return;
    if (!collectionHandle) return;
    const key = `${hub.slug}::${collectionHandle}`;
    if (seen.has(key)) return;
    seen.add(key);
    results.push({
      hubSlug: hub.slug,
      hubName: hub.name || hub.slug,
      hub,
      collectionHandle,
      verifiedSampleCount: extra.verifiedSampleCount ?? null,
      sampleCurrency: extra.sampleCurrency ?? hub.currency ?? null,
      syncCommand: `node scripts/catalog-hub/sync.mjs --brand ${hub.slug} --collection ${collectionHandle} --brand-filter "${brandDisplayName}" --dry-run`,
    });
  };

  if (Array.isArray(brand?.openZeroAuthHubs)) {
    for (const entry of brand.openZeroAuthHubs) {
      if (!entry?.hubSlug || !entry?.collectionHandle) continue;
      addHubEntry(bySlug.get(entry.hubSlug), entry.collectionHandle, entry);
    }
  }

  for (const b of brands) {
    if (!b || !b.isMultiBrandHub || !b.verifiedDesignerCollections) continue;
    for (const [k, handle] of Object.entries(b.verifiedDesignerCollections)) {
      const normKey = normalizeBrandToken(String(k).replace(/-/g, ' '));
      if (
        (brandSlug && k === brandSlug) ||
        (normBrand && normKey === normBrand) ||
        (normSlug && normKey === normSlug)
      ) {
        addHubEntry(b, handle);
      }
    }
  }

  return results;
}

function findLocalRepoFallbacks(brand, queryName = '') {
  try {
    const dataDir = path.resolve(process.cwd(), 'data');
    if (!fs.existsSync(dataDir)) return [];
    const files = fs.readdirSync(dataDir).filter((f) => /^shop_catalog_.+\.json$/i.test(f));
    const candidates = [brand?.slug, brand?.name, queryName]
      .map(normalizeBrandToken)
      .filter((t) => t.length >= 3);
    if (candidates.length === 0) return [];

    return files
      .filter((f) => {
        const stem = normalizeBrandToken(f.replace(/^shop_catalog_/i, '').replace(/\.json$/i, '').replace(/_/g, ' '));
        return candidates.some((c) => stem === c || stem.startsWith(`${c} `) || c.startsWith(`${stem} `));
      })
      .map((f) => `data/${f}`);
  } catch {
    return [];
  }
}

/**
 * Resolves a list of requested brand names/slugs into zero-registration pull targets:
 * direct `live_verified` storefronts, open multi-brand Shopify hub designer collections,
 * or honest `no_zero_auth_source` entries (noting any local repo fallback files).
 */
export function resolveZeroAuthTargets(registry, requestedBrands = []) {
  const brands = getRegistryBrands(registry);
  const bySlug = new Map();
  for (const b of brands) {
    if (b?.slug) bySlug.set(b.slug, b);
  }

  const reqList = Array.isArray(requestedBrands)
    ? requestedBrands.map((s) => String(s || '').trim()).filter(Boolean)
    : String(requestedBrands || '').split(',').map((s) => s.trim()).filter(Boolean);

  if (reqList.length === 0) {
    const directTargets = brands
      .filter(
        (b) =>
          b?.status === 'live_verified' &&
          (b.channel === 'shopify_json' || b.channel === 'jsonld_sitemap')
      )
      .map((b) => ({
        requested: b.slug,
        mode: 'direct',
        brand: b,
        hubTargets: [],
        brandFilter: [],
        localFallbackFiles: [],
      }));
    return {
      targets: directTargets,
      directCount: directTargets.length,
      hubCount: 0,
      unavailableCount: 0,
    };
  }

  const targets = [];
  let directCount = 0;
  let hubCount = 0;
  let unavailableCount = 0;

  for (const requested of reqList) {
    const brand = findMatchingRegistryBrands(brands, requested)[0] || null;

    if (
      brand &&
      brand.status === 'live_verified' &&
      (brand.channel === 'shopify_json' || brand.channel === 'jsonld_sitemap')
    ) {
      directCount += 1;
      targets.push({
        requested,
        mode: 'direct',
        brand,
        hubTargets: [],
        brandFilter: [],
        localFallbackFiles: [],
      });
      continue;
    }

    const openHubs = findOpenZeroAuthHubsForBrand(brand, brands, bySlug, requested);
    if (openHubs.length > 0) {
      hubCount += 1;
      const brandName = brand?.name || requested;
      targets.push({
        requested,
        mode: 'zero_auth_hub',
        brand: brand || {
          slug: normalizeBrandToken(requested).replace(/\s+/g, '-'),
          name: brandName,
        },
        hubTargets: openHubs,
        brandFilter: getBrandFilterAliases(brand, requested),
        localFallbackFiles: [],
      });
      continue;
    }

    unavailableCount += 1;
    targets.push({
      requested,
      mode: 'no_zero_auth_source',
      brand,
      hubTargets: [],
      brandFilter: [],
      localFallbackFiles: findLocalRepoFallbacks(brand, requested),
    });
  }

  return { targets, directCount, hubCount, unavailableCount };
}

function findMatchingPresetsForBrand(brand, queryName = '') {
  const brandSlug = String(brand?.slug || '').toLowerCase();
  const normQuery = normalizeBrandToken(brand?.name || queryName);
  const carried = new Set(Array.isArray(brand?.carriedByHubs) ? brand.carriedByHubs : []);

  return listAffiliateHubPresets().filter((preset) => {
    if (carried.has(preset.slug)) return true;
    return (preset.coversBrands || []).some((covered) => {
      const covSlug = String(covered).toLowerCase();
      return (
        (brandSlug && covSlug === brandSlug) ||
        (normQuery && normalizeBrandToken(covSlug.replace(/-/g, ' ')) === normQuery)
      );
    });
  });
}

function buildTierCCommands(brand, queryName, hubPresets) {
  const displayName = brand?.name || queryName;
  const cmds = [];
  for (const preset of hubPresets) {
    cmds.push(
      `node scripts/catalog-hub/sync.mjs --hub-preset ${preset.slug} --brand-filter "${displayName}" --dry-run`
    );
  }
  const slug = brand?.slug || normalizeBrandToken(displayName).replace(/\s+/g, '-') || 'brand';
  cmds.push(
    `node scripts/catalog-hub/sync.mjs --import-file ./path/to/${slug}.json --brand "${displayName}" --currency USD --dry-run`
  );
  return [...new Set(cmds)];
}

/**
 * Resolves requested brand names/slugs across the 3-Tier pipeline:
 * - Tier A (live_zero_auth): direct live_verified or open multi-brand Shopify hubs
 * - Tier B (local_repo): repository `data/shop_catalog_*.json` files
 * - Tier C (affiliate_or_import_ready): affiliate hub presets + manual/browser import commands
 */
export function resolveThreeTierTargets(registry, requestedBrands = [], options = {}) {
  const brands = getRegistryBrands(registry);
  const bySlug = new Map();
  for (const b of brands) {
    if (b?.slug) bySlug.set(b.slug, b);
  }

  const reqList = Array.isArray(requestedBrands)
    ? requestedBrands.map((s) => String(s || '').trim()).filter(Boolean)
    : String(requestedBrands || '').split(',').map((s) => s.trim()).filter(Boolean);

  if (reqList.length === 0) {
    const directTargets = brands
      .filter(
        (b) =>
          b?.status === 'live_verified' &&
          (b.channel === 'shopify_json' || b.channel === 'jsonld_sitemap')
      )
      .map((b) => ({
        requested: b.slug,
        mode: 'tier_a_direct',
        brand: b,
        tierA: { available: true, mode: 'direct', hubTargets: [] },
        tierB: { available: false, localCatalogFiles: [] },
        tierC: { hubPresets: [], affiliateNetworks: [], commands: [] },
      }));
    return {
      targets: directTargets,
      tierACount: directTargets.length,
      tierBCount: 0,
      tierCCount: 0,
    };
  }

  const targets = [];
  let tierACount = 0;
  let tierBCount = 0;
  let tierCCount = 0;

  for (const requested of reqList) {
    const brand = findMatchingRegistryBrands(brands, requested)[0] || null;
    const brandName = brand?.name || requested;
    const isDirectLive = Boolean(
      brand &&
        brand.status === 'live_verified' &&
        (brand.channel === 'shopify_json' || brand.channel === 'jsonld_sitemap')
    );
    const openHubs = isDirectLive
      ? []
      : findOpenZeroAuthHubsForBrand(brand, brands, bySlug, brandName);

    const tierAAvailable = isDirectLive || openHubs.length > 0;
    const localCatalogFiles = Array.isArray(brand?.localCatalogFiles)
      ? [...new Set(brand.localCatalogFiles.filter(Boolean))]
      : [];
    const tierBAvailable = localCatalogFiles.length > 0;

    const hubPresets = findMatchingPresetsForBrand(brand, brandName);
    const affiliateNetworks = Array.isArray(brand?.affiliateNetworks) ? brand.affiliateNetworks : [];
    const tierCCommands = buildTierCCommands(brand, brandName, hubPresets);

    let mode = 'tier_c_affiliate_or_import';
    if (isDirectLive) {
      mode = 'tier_a_direct';
      tierACount += 1;
    } else if (openHubs.length > 0) {
      mode = 'tier_a_hub';
      tierACount += 1;
    } else if (!options.strictZeroAuth && tierBAvailable) {
      mode = 'tier_b_local_repo';
      tierBCount += 1;
    } else {
      tierCCount += 1;
    }

    targets.push({
      requested,
      mode,
      brand: brand || {
        slug: normalizeBrandToken(requested).replace(/\s+/g, '-'),
        name: brandName,
      },
      tierA: {
        available: tierAAvailable,
        mode: isDirectLive ? 'direct' : openHubs.length > 0 ? 'zero_auth_hub' : 'none',
        hubTargets: openHubs,
        brandFilter: openHubs.length > 0 ? getBrandFilterAliases(brand, requested) : [],
      },
      tierB: {
        available: tierBAvailable,
        localCatalogFiles,
      },
      tierC: {
        hubPresets,
        affiliateNetworks,
        commands: tierCCommands,
      },
    });
  }

  return { targets, tierACount, tierBCount, tierCCount };
}

/**
 * Looks up a brand in the registry by name or slug and returns its 3-Tier coverage:
 * Tier A (zero-auth live), Tier B (local repo JSON), and Tier C (affiliate hub presets & import),
 * along with copy-paste `sync.mjs` commands.
 */
export function findBrandCoverage(registry, query) {
  const brands = getRegistryBrands(registry);
  const normQuery = normalizeBrandToken(query);
  if (!normQuery) {
    return { query: String(query || ''), matchCount: 0, matches: [] };
  }

  const bySlug = new Map();
  for (const b of brands) {
    if (b?.slug) bySlug.set(b.slug, b);
  }

  const matched = findMatchingRegistryBrands(brands, query);

  const buildAffiliateCommand = (networkObj, sourceSlug, brandFilterName = null) => {
    const net = String(networkObj?.network || '').toLowerCase();
    const filterArg = brandFilterName ? ` --brand-filter "${brandFilterName}"` : '';
    if (net === 'impact' || net === 'cj') {
      return `node scripts/catalog-hub/sync.mjs --network ${net} --source affiliate_${sourceSlug}${filterArg} --dry-run`;
    }
    const envKey = networkObj?.envUrlKey || `${net.toUpperCase()}_FEED_URLS`;
    return `node scripts/catalog-hub/sync.mjs --network ${net || 'auto'} --feed-url "$${envKey}" --source affiliate_${sourceSlug}${filterArg} --dry-run`;
  };

  const matches = matched.map((brand) => {
    const affiliateNetworks = Array.isArray(brand.affiliateNetworks) ? brand.affiliateNetworks : [];
    const zeroAuthCommands = [];
    const affiliateCommands = [];

    let directCommand = null;
    if (
      brand.status === 'live_verified' &&
      (brand.channel === 'shopify_json' || brand.channel === 'jsonld_sitemap')
    ) {
      directCommand = `node scripts/catalog-hub/sync.mjs --brand ${brand.slug} --dry-run`;
      zeroAuthCommands.push(directCommand);
    }

    const openZeroAuthHubs = findOpenZeroAuthHubsForBrand(brand, brands, bySlug, brand.name).map((h) => ({
      hubSlug: h.hubSlug,
      hubName: h.hubName,
      collectionHandle: h.collectionHandle,
      verifiedSampleCount: h.verifiedSampleCount,
      sampleCurrency: h.sampleCurrency,
      syncCommand: h.syncCommand,
    }));

    if (openZeroAuthHubs.length > 0 || directCommand) {
      zeroAuthCommands.push(`node scripts/catalog-hub/sync.mjs --zero-auth --pull-brands "${brand.name}" --dry-run`);
      for (const h of openZeroAuthHubs) {
        zeroAuthCommands.push(h.syncCommand);
      }
    }

    for (const net of affiliateNetworks) {
      affiliateCommands.push(buildAffiliateCommand(net, brand.slug));
    }

    const hubSlugs = Array.isArray(brand.carriedByHubs) ? brand.carriedByHubs : [];
    const carriedByHubs = hubSlugs.map((hubSlug) => {
      const hub = bySlug.get(hubSlug);
      const hubNets = Array.isArray(hub?.affiliateNetworks) ? hub.affiliateNetworks : [];
      let syncCommand = null;
      if (hub?.status === 'live_verified' && (hub.channel === 'shopify_json' || hub.channel === 'jsonld_sitemap')) {
        syncCommand = `node scripts/catalog-hub/sync.mjs --brand ${hub.slug} --brand-filter "${brand.name}" --dry-run`;
      } else if (hubNets.length > 0) {
        syncCommand = buildAffiliateCommand(hubNets[0], hub.slug, brand.name);
      } else {
        syncCommand = `node scripts/catalog-hub/sync.mjs --network auto --feed-url "$FEED_URL" --source affiliate_${hubSlug} --brand-filter "${brand.name}" --dry-run`;
      }
      if (syncCommand) affiliateCommands.push(syncCommand);

      return {
        slug: hubSlug,
        name: hub?.name || hubSlug,
        channel: hub?.channel || null,
        status: hub?.status || 'unknown',
        affiliateNetworks: hubNets,
        syncCommand,
      };
    });

    const zeroAuthReady = Boolean(directCommand || openZeroAuthHubs.length > 0);
    const configuredLocal = Array.isArray(brand.localCatalogFiles) ? brand.localCatalogFiles : [];
    const localFallbackFiles = [...new Set([...configuredLocal, ...findLocalRepoFallbacks(brand, brand.name)])];
    const localRepoCommand = localFallbackFiles.length > 0
      ? `node scripts/catalog-hub/sync.mjs --channel local_repo --brand ${brand.slug} --dry-run`
      : null;

    const hubPresets = findMatchingPresetsForBrand(brand, brand.name);
    const tierCCommands = buildTierCCommands(brand, brand.name, hubPresets);

    const tierA = {
      ready: zeroAuthReady,
      directCommand,
      openZeroAuthHubs,
      commands: [...new Set(zeroAuthCommands)],
    };
    const tierB = {
      ready: localFallbackFiles.length > 0,
      localCatalogFiles: localFallbackFiles,
      command: localRepoCommand,
    };
    const tierC = {
      ready: affiliateNetworks.length > 0 || hubPresets.length > 0,
      hubPresets,
      affiliateNetworks,
      commands: [...new Set([...tierCCommands, ...affiliateCommands])],
    };

    return {
      slug: brand.slug,
      name: brand.name,
      tier: brand.tier || null,
      region: brand.region || null,
      channel: brand.channel || null,
      directStatus: brand.status || null,
      zeroAuthReady,
      openZeroAuthHubs,
      localFallbackFiles,
      baseUrl: brand.baseUrl || null,
      currency: brand.currency || null,
      directCommand,
      affiliateNetworks,
      carriedByHubs,
      tierA,
      tierB,
      tierC,
      recommendedCommands: [
        ...new Set([
          ...tierA.commands,
          ...(tierB.command ? [tierB.command] : []),
          ...tierC.commands,
        ]),
      ],
    };
  });

  return {
    query: String(query || ''),
    matchCount: matches.length,
    matches,
  };
}

async function runImportFileSync(opts, syncStartedAt) {
  const defaultBrand = opts.brands[0] || '';
  const source =
    opts.source ||
    `local_${path.basename(opts.importFile).replace(/\.(json|csv|tsv|xml)(\.gz)?$/i, '').replace(/[^a-z0-9_-]+/gi, '_')}`;
  const slug = source.replace(/[^a-z0-9_-]+/gi, '_');

  const parsed = parseLocalCatalogFile({
    filePath: opts.importFile,
    source,
    defaultBrand,
    declaredCurrency: opts.currency,
    brandFilter: opts.brandFilter,
    maxItems: opts.maxPerBrand,
    includeInactive: opts.includeInactive,
    now: syncStartedAt,
  });

  return [
    {
      slug,
      name: defaultBrand || source,
      channel: 'local_import',
      source,
      status: parsed.rows.length > 0 ? 'ok' : 'empty',
      httpStatus: null,
      rows: parsed.rows,
      skips: parsed.skips,
      includedInactiveCount: parsed.includedInactiveCount,
      error: null,
    },
  ];
}

async function runHubPresetSync(opts, syncStartedAt) {
  const preset = getAffiliateHubPreset(opts.hubPreset);
  if (!preset) {
    throw new Error(
      `Unknown --hub-preset "${opts.hubPreset}". Valid presets: ${Object.keys(AFFILIATE_HUB_PRESETS).join(', ')}`
    );
  }

  const source = opts.source || preset.defaultSource;
  const filterLabel = opts.brandFilter.length > 0 ? ` (${opts.brandFilter.join(', ')})` : '';

  if (preset.network === 'impact') {
    const res = await fetchImpactCatalog(
      {
        source,
        declaredCurrency: opts.currency,
        brandFilter: opts.brandFilter,
        maxItems: opts.maxPerBrand,
      },
      opts.fetchOptions
    );
    return [
      {
        slug: preset.slug,
        name: `${preset.name}${filterLabel}`,
        channel: `affiliate_${preset.network}`,
        source,
        status: res.status,
        httpStatus: res.httpStatus || null,
        rows: res.rows || [],
        skips: res.skips || {},
        error: res.error || null,
      },
    ];
  }

  if (preset.network === 'cj') {
    const res = await fetchCjCatalog(
      {
        source,
        declaredCurrency: opts.currency,
        brandFilter: opts.brandFilter,
        maxItems: opts.maxPerBrand,
      },
      opts.fetchOptions
    );
    return [
      {
        slug: preset.slug,
        name: `${preset.name}${filterLabel}`,
        channel: `affiliate_${preset.network}`,
        source,
        status: res.status,
        httpStatus: res.httpStatus || null,
        rows: res.rows || [],
        skips: res.skips || {},
        error: res.error || null,
      },
    ];
  }

  const rawEnvUrls = opts.feedUrl || process.env[preset.envUrlKey] || '';
  const urls = String(rawEnvUrls)
    .split(/[\n,]+/)
    .map((u) => u.trim())
    .filter((u) => /^https?:\/\//i.test(u));

  if (urls.length === 0) {
    return [
      {
        slug: preset.slug,
        name: `${preset.name}${filterLabel}`,
        channel: `affiliate_${preset.network}`,
        source,
        status: 'skipped_missing_credentials_or_feed_url',
        httpStatus: null,
        rows: [],
        skips: {},
        error: `Set ${preset.envUrlKey} or pass --feed-url <url> (signup: ${preset.signupUrl})`,
      },
    ];
  }

  const combinedRows = [];
  const combinedSkips = {};
  let lastStatus = 'ok';
  let lastHttp = 200;
  let lastErr = null;

  for (const url of urls) {
    if (combinedRows.length >= opts.maxPerBrand) break;
    const fetched = await fetchAffiliateFeedUrl(url, opts.fetchOptions);
    lastHttp = fetched.httpStatus || lastHttp;
    if (fetched.status !== 'ok') {
      lastStatus = fetched.status;
      lastErr = fetched.error;
      continue;
    }
    const parsed = parseAffiliateFeed({
      format: preset.network,
      content: fetched.content,
      url,
      source,
      declaredCurrency: opts.currency,
      brandFilter: opts.brandFilter,
      maxItems: opts.maxPerBrand - combinedRows.length,
      now: syncStartedAt,
      skips: combinedSkips,
    });
    combinedRows.push(...parsed.rows);
  }

  return [
    {
      slug: preset.slug,
      name: `${preset.name}${filterLabel}`,
      channel: `affiliate_${preset.network}`,
      source,
      status: combinedRows.length > 0 ? 'ok' : lastStatus,
      httpStatus: lastHttp,
      rows: deduplicateRows(combinedRows).slice(0, opts.maxPerBrand),
      skips: combinedSkips,
      error: combinedRows.length > 0 ? null : lastErr,
    },
  ];
}

/**
 * Executes a catalog hub sync run (dry-run by default).
 */
export async function runSync(rawOptions = {}) {
  const opts = {
    registry: 'data/catalog_hub/brands.registry.json',
    brands: [],
    brandFilter: [],
    collections: [],
    pullBrands: [],
    zeroAuth: false,
    strictZeroAuth: false,
    includeInactive: false,
    importFile: '',
    hubPreset: '',
    channel: '',
    tier: '',
    network: '',
    feedFile: '',
    feedUrl: '',
    source: '',
    currency: null,
    maxPerBrand: 250,
    outDir: '',
    dryRun: true,
    apply: false,
    deactivateStale: false,
    ...rawOptions,
  };

  // Enforce dry-run safety unless explicitly apply and not dryRun
  if (rawOptions.apply === true && rawOptions.dryRun !== true) {
    opts.dryRun = false;
  } else if (rawOptions.dryRun !== false) {
    opts.dryRun = true;
  }

  if (opts.currency && !/^[A-Z]{3}$/.test(opts.currency)) {
    throw new Error('--currency must be a 3-letter ISO 4217 code (e.g. USD, EUR, UZS).');
  }

  const syncStartedAt = new Date().toISOString();
  const client = createSupabaseClientIfNeeded(opts);

  let brandResults = [];

  if (opts.importFile) {
    brandResults = await runImportFileSync(opts, syncStartedAt);
  } else if (opts.hubPreset) {
    brandResults = await runHubPresetSync(opts, syncStartedAt);
  } else if (opts.feedFile || opts.feedUrl || (opts.network && (opts.network === 'impact' || opts.network === 'cj') && !opts.brands.length)) {
    brandResults = await runDirectFeedSync(opts, syncStartedAt);
  } else {
    const absReg = path.resolve(process.cwd(), opts.registry);
    if (!fs.existsSync(absReg)) {
      throw new Error(`Registry file not found: ${absReg}`);
    }
    const registry = JSON.parse(fs.readFileSync(absReg, 'utf8'));

    if (opts.zeroAuth || opts.pullBrands.length > 0) {
      const threeTier = resolveThreeTierTargets(registry, opts.pullBrands, {
        strictZeroAuth: opts.strictZeroAuth,
      });

      for (const target of threeTier.targets) {
        const brand = target.brand;
        const slug =
          brand?.slug ||
          normalizeBrandToken(target.requested).replace(/\s+/g, '-') ||
          'unknown';

        let tierAResult = null;

        // Tier A: Live Zero-Auth Direct or Open Multi-Brand Hub
        if (target.tierA.available) {
          if (target.tierA.mode === 'direct') {
            const declaredCurrency = opts.currency || brand.currency || null;
            const source = opts.source || `${brand.channel === 'jsonld_sitemap' ? 'jsonld' : 'shopify'}_${brand.slug}`;
            const res =
              brand.channel === 'jsonld_sitemap'
                ? await fetchJsonLdBrand(
                    { ...brand, currency: declaredCurrency },
                    { ...(opts.fetchOptions || {}), maxItems: opts.maxPerBrand, source, now: syncStartedAt }
                  )
                : await fetchShopifyBrand(
                    { ...brand, currency: declaredCurrency },
                    {
                      ...(opts.fetchOptions || {}),
                      maxItems: opts.maxPerBrand,
                      collectionHandles: opts.collections,
                      brandFilter: opts.brandFilter,
                      source,
                      now: syncStartedAt,
                    }
                  );

            tierAResult = {
              slug: brand.slug,
              name: brand.name,
              channel: brand.channel,
              source,
              tierUsed: 'tier_a_zero_auth',
              status: res.status,
              httpStatus: res.httpStatus || null,
              rows: res.rows || [],
              skips: res.skips || {},
              error: res.error || null,
            };
          } else {
            const combinedRows = [];
            const combinedSkips = {};
            const hubsUsed = [];
            let lastHttpStatus = null;
            let allBlocked = true;

            for (const ht of target.tierA.hubTargets) {
              if (combinedRows.length >= opts.maxPerBrand) break;
              const hub = ht.hub;
              const hubSource = opts.source || `shopify_${hub.slug}_${ht.collectionHandle}`;
              const res = await fetchShopifyBrand(
                { ...hub, currency: opts.currency || hub.currency || null },
                {
                  ...(opts.fetchOptions || {}),
                  maxItems: opts.maxPerBrand - combinedRows.length,
                  collectionHandles: [ht.collectionHandle],
                  brandFilter: opts.brandFilter.length > 0 ? opts.brandFilter : target.tierA.brandFilter,
                  source: hubSource,
                  now: syncStartedAt,
                }
              );

              lastHttpStatus = res.httpStatus || lastHttpStatus;
              if (res.status !== 'blocked') allBlocked = false;
              for (const [k, v] of Object.entries(res.skips || {})) {
                combinedSkips[k] = (combinedSkips[k] || 0) + v;
              }
              if (Array.isArray(res.rows) && res.rows.length > 0) {
                combinedRows.push(...res.rows);
                hubsUsed.push({ hub: hub.slug, collection: ht.collectionHandle, rows: res.rows.length });
              }
            }

            const deduped = deduplicateRows(combinedRows).slice(0, opts.maxPerBrand);
            tierAResult = {
              slug: brand.slug,
              name: brand.name,
              channel: 'zero_auth_hub',
              source: hubsUsed[0] ? `shopify_${hubsUsed[0].hub}_${hubsUsed[0].collection}` : 'zero_auth_hub',
              tierUsed: 'tier_a_zero_auth',
              status: deduped.length > 0 ? 'ok' : allBlocked ? 'blocked' : 'ok',
              httpStatus: lastHttpStatus,
              rows: deduped,
              skips: combinedSkips,
              hubsUsed,
              error: null,
            };
          }

          if (tierAResult.rows.length > 0 || opts.pullBrands.length === 0 || opts.strictZeroAuth || !target.tierB.available) {
            brandResults.push(tierAResult);
            continue;
          }
        }

        // Tier B: Local Repo Fallback (when Tier A unavailable or returned 0 rows and --strict-zero-auth is false)
        if (!opts.strictZeroAuth && opts.pullBrands.length > 0 && target.tierB.available) {
          const source = opts.source || `local_repo_${slug}`;
          const localRes = loadLocalRepoBrandCatalog(
            { ...brand, slug, name: brand?.name || target.requested, localCatalogFiles: target.tierB.localCatalogFiles },
            {
              maxItems: opts.maxPerBrand,
              declaredCurrency: opts.currency ?? brand?.currency ?? null,
              defaultGender: brand?.defaultGender ?? null,
              brandFilter: opts.brandFilter,
              includeInactive: opts.includeInactive ? true : undefined,
              source,
              now: syncStartedAt,
            }
          );

          if (localRes.rows.length > 0) {
            brandResults.push({
              slug,
              name: brand?.name || target.requested,
              channel: 'local_repo',
              source,
              tierUsed: 'tier_b_local_repo',
              status: localRes.status,
              httpStatus: null,
              rows: localRes.rows,
              skips: localRes.skips,
              filesLoaded: localRes.filesLoaded,
              includedInactiveCount: localRes.includedInactiveCount,
              localFallbackFiles: target.tierB.localCatalogFiles,
              error: null,
            });
            continue;
          }
        }

        // Strict zero-auth or zeroAuth without Tier B fallback: preserve honest `no_zero_auth_source`
        if (opts.strictZeroAuth || opts.zeroAuth) {
          const fallbackFiles = [...new Set([
            ...target.tierB.localCatalogFiles,
            ...findLocalRepoFallbacks(brand, target.requested),
          ])];
          const fallbackNote = fallbackFiles.length
            ? ` Local repo fallback exists: ${fallbackFiles.join(', ')}`
            : '';
          brandResults.push({
            slug,
            name: brand?.name || target.requested,
            channel: brand?.channel || 'none',
            source: 'none',
            tierUsed: target.tierC.hubPresets.length > 0 ? 'tier_c_affiliate_or_import' : 'none',
            status: 'no_zero_auth_source',
            httpStatus: null,
            rows: [],
            skips: {},
            localFallbackFiles: fallbackFiles,
            ...(target.tierC.hubPresets.length ? { hubPresets: target.tierC.hubPresets.map((p) => p.slug) } : {}),
            ...(target.tierC.commands.length ? { recommendedCommands: target.tierC.commands } : {}),
            error: `No live zero-auth storefront or open hub available (WAF/blocked).${fallbackNote}`.trim(),
          });
          continue;
        }

        // Tier C: Actionable Affiliate / Manual Import required
        brandResults.push({
          slug,
          name: brand?.name || target.requested,
          channel: brand?.channel || 'none',
          source: 'none',
          tierUsed: 'tier_c_affiliate_or_import',
          status: 'tier_c_affiliate_or_import_required',
          httpStatus: null,
          rows: [],
          skips: {},
          localFallbackFiles: target.tierB.localCatalogFiles,
          hubPresets: target.tierC.hubPresets.map((p) => p.slug),
          affiliateNetworks: target.tierC.affiliateNetworks,
          recommendedCommands: target.tierC.commands,
          error: `No Tier A zero-auth source or Tier B local file yielded rows; use Tier C affiliate hub preset (${target.tierC.hubPresets.map((p) => p.slug).join(', ') || 'none'}) or --import-file.`,
        });
      }
    } else {
      const selected = filterRegistryBrands(registry.brands || [], opts);

      for (const brand of selected) {
        const declaredCurrency = opts.currency || brand.currency || null;
        const isLocalChannel = opts.channel === 'local_repo';
        const source =
          opts.source ||
          (isLocalChannel
            ? `local_repo_${brand.slug}`
            : `${brand.channel === 'jsonld_sitemap' ? 'jsonld' : 'shopify'}_${brand.slug}`);
        let res;

        if (isLocalChannel) {
          res = loadLocalRepoBrandCatalog(brand, {
            maxItems: opts.maxPerBrand,
            declaredCurrency,
            defaultGender: brand.defaultGender ?? null,
            brandFilter: opts.brandFilter,
            includeInactive: opts.includeInactive ? true : undefined,
            source,
            now: syncStartedAt,
          });
        } else if (brand.status === 'blocked_direct_use_affiliate') {
          res = { status: 'skipped_blocked', rows: [], skips: {}, error: 'Use affiliate feed for this domain' };
        } else if (brand.channel === 'shopify_json') {
          res = await fetchShopifyBrand(
            { ...brand, currency: declaredCurrency },
            {
              ...(opts.fetchOptions || {}),
              maxItems: opts.maxPerBrand,
              collectionHandles: opts.collections,
              brandFilter: opts.brandFilter,
              source,
              now: syncStartedAt,
            }
          );
        } else if (brand.channel === 'jsonld_sitemap') {
          res = await fetchJsonLdBrand(
            { ...brand, currency: declaredCurrency },
            { ...(opts.fetchOptions || {}), maxItems: opts.maxPerBrand, source, now: syncStartedAt }
          );
        } else if (brand.channel === 'affiliate_impact') {
          res = await fetchImpactCatalog(
            { defaultBrand: brand.name, declaredCurrency, defaultGender: brand.defaultGender, brandFilter: opts.brandFilter, maxItems: opts.maxPerBrand, source: `affiliate_${brand.slug}` },
            opts.fetchOptions
          );
        } else if (brand.channel === 'affiliate_cj') {
          res = await fetchCjCatalog(
            { defaultBrand: brand.name, declaredCurrency, defaultGender: brand.defaultGender, brandFilter: opts.brandFilter, maxItems: opts.maxPerBrand, source: `affiliate_${brand.slug}` },
            opts.fetchOptions
          );
        } else {
          res = {
            status: 'skipped_affiliate_requires_feed',
            rows: [],
            skips: {},
            error: `Channel ${brand.channel} requires --feed-url or --feed-file`,
          };
        }

        const brandFilterTokens = parseBrandFilterList(opts.brandFilter);
        if (brandFilterTokens.length > 0 && Array.isArray(res.rows) && brand.channel === 'jsonld_sitemap') {
          const kept = [];
          for (const row of res.rows) {
            if (matchesBrandFilter(row.brand, brandFilterTokens)) {
              kept.push(row);
            } else {
              res.skips = res.skips || {};
              res.skips.brand_filtered = (res.skips.brand_filtered || 0) + 1;
            }
          }
          res.rows = kept;
        }

        brandResults.push({
          slug: brand.slug,
          name: brand.name,
          channel: isLocalChannel ? 'local_repo' : brand.channel,
          source,
          ...(isLocalChannel ? { tierUsed: 'tier_b_local_repo', filesLoaded: res.filesLoaded, includedInactiveCount: res.includedInactiveCount } : {}),
          status: res.status,
          httpStatus: res.httpStatus || null,
          rows: res.rows || [],
          skips: res.skips || {},
          error: res.error || null,
        });
      }
    }
  }

  let totalRows = 0;
  let totalUpserted = 0;
  let totalDeactivated = 0;
  const brandSummaries = [];

  for (const br of brandResults) {
    const rows = deduplicateRows(br.rows || []);
    totalRows += rows.length;

    if (opts.outDir) {
      writeOutJson(opts.outDir, `${br.slug}.json`, rows);
    }

    let upserted = 0;
    let staleResult = { deactivated: 0, skipped: true };

    if (!opts.dryRun && client && rows.length > 0) {
      upserted = await upsertCatalogBatches(client, rows, UPSERT_BATCH_SIZE);
      totalUpserted += upserted;

      if (opts.deactivateStale) {
        staleResult = await deactivateStaleForSource(
          client,
          br.source,
          rows.length,
          syncStartedAt,
          MIN_SAFETY_FLOOR
        );
        totalDeactivated += staleResult.deactivated;
      }
    }

    brandSummaries.push({
      slug: br.slug,
      name: br.name,
      channel: br.channel,
      source: br.source,
      status: br.status,
      httpStatus: br.httpStatus,
      rowCount: rows.length,
      upserted,
      deactivated: staleResult.deactivated,
      skips: br.skips,
      ...(br.tierUsed ? { tierUsed: br.tierUsed } : {}),
      ...(br.hubsUsed ? { hubsUsed: br.hubsUsed } : {}),
      ...(br.filesLoaded ? { filesLoaded: br.filesLoaded } : {}),
      ...(br.includedInactiveCount !== undefined ? { includedInactiveCount: br.includedInactiveCount } : {}),
      ...(br.localFallbackFiles?.length ? { localFallbackFiles: br.localFallbackFiles } : {}),
      ...(br.hubPresets?.length ? { hubPresets: br.hubPresets } : {}),
      ...(br.recommendedCommands?.length ? { recommendedCommands: br.recommendedCommands } : {}),
      error: br.error,
    });
  }

  const report = {
    startedAt: syncStartedAt,
    finishedAt: new Date().toISOString(),
    dryRun: opts.dryRun,
    apply: !opts.dryRun,
    deactivateStale: Boolean(opts.deactivateStale && !opts.dryRun),
    minSafetyFloor: MIN_SAFETY_FLOOR,
    brandsProcessed: brandSummaries.length,
    totalRows,
    totalUpserted,
    totalDeactivated,
    brands: brandSummaries,
  };

  if (opts.outDir) {
    writeOutJson(opts.outDir, 'sync_report.json', report);
  }

  return report;
}

function printBrandCoverage(coverage) {
  if (!coverage || coverage.matchCount === 0) {
    console.log(`No matching brand found in registry for "${coverage?.query || ''}".`);
    return;
  }
  for (const m of coverage.matches) {
    console.log(`\nBrand: ${m.name} (${m.slug})`);
    console.log(`  Tier / Region  : ${m.tier || 'unknown'} / ${m.region || 'global'}`);
    console.log(`  Direct Status  : ${m.directStatus} (${m.channel || 'unknown'}) — ${m.baseUrl || ''}`);
    console.log(`  Currency       : ${m.currency ?? 'null (detected or feed-declared)'}`);
    console.log(`  Tier A (Zero-Auth Live) : ${m.tierA?.ready ? 'READY (no registration required)' : 'NONE'}`);
    if (m.tierA?.commands?.length) {
      for (const cmd of m.tierA.commands) console.log(`    -> ${cmd}`);
    }
    if (m.openZeroAuthHubs.length > 0) {
      console.log(`  Open Zero-Auth Hubs (${m.openZeroAuthHubs.length}):`);
      for (const h of m.openZeroAuthHubs) {
        const sampleInfo = h.verifiedSampleCount != null ? ` (~${h.verifiedSampleCount} sampled, ${h.sampleCurrency || 'ISO'})` : '';
        console.log(`    - ${h.hubName} (${h.hubSlug}) collection=${h.collectionHandle}${sampleInfo} -> ${h.syncCommand}`);
      }
    }
    console.log(`  Tier B (Local Repo)     : ${m.tierB?.ready ? m.tierB.localCatalogFiles.join(', ') : 'NONE'}`);
    if (m.tierB?.command) console.log(`    -> ${m.tierB.command}`);
    console.log(`  Tier C (Affiliate/Import): ${m.tierC?.ready ? 'READY' : 'Manual import supported'}`);
    if (m.tierC?.hubPresets?.length) {
      console.log(`    Presets: ${m.tierC.hubPresets.map((p) => `${p.slug} [${p.network}]`).join(', ')}`);
    }
    if (m.tierC?.commands?.length) {
      for (const cmd of m.tierC.commands) console.log(`    -> ${cmd}`);
    }
  }
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2));
  if (args.findBrand) {
    const absReg = path.resolve(process.cwd(), args.registry);
    if (!fs.existsSync(absReg)) {
      console.error(`Registry file not found: ${absReg}`);
      process.exit(1);
    }
    const registry = JSON.parse(fs.readFileSync(absReg, 'utf8'));
    const coverage = findBrandCoverage(registry, args.findBrand);
    printBrandCoverage(coverage);
    return;
  }
  const report = await runSync(args);
  console.log(
    `Catalog Hub Sync (${report.dryRun ? 'DRY-RUN' : 'APPLY'}): brands=${report.brandsProcessed} rows=${report.totalRows} upserted=${report.totalUpserted} deactivated=${report.totalDeactivated}`
  );
  for (const b of report.brands) {
    console.log(
      `  - ${b.slug} [${b.channel}] status=${b.status} rows=${b.rowCount} skips=${JSON.stringify(b.skips)}`
    );
  }
}

const isMain = (() => {
  try {
    return Boolean(process.argv[1]) && import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href;
  } catch {
    return false;
  }
})();

if (isMain) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
